// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electron–phonon coupling: the vertex `g_{mn}^{ν}(k, q)`, the Eliashberg
//! spectral function `α²F(ω)`, the coupling constant `λ`, the logarithmic
//! average `ω_log` and the Allen–Dynes / McMillan `T_c` FIT FORMULA
//! (design §18.4, route electron-phonon coupling).
//!
//! # What g-xTB can and cannot say about `λ` — read this first
//!
//! g-xTB is a semiempirical, MINIMAL-VALENCE-BASIS, tight-binding-like model
//! whose parameters were fitted to energies, geometries and a handful of
//! response properties — not to deformation potentials. `g` is a deformation
//! potential: the derivative of the self-consistent potential with respect to
//! an ionic displacement, projected between two band states. Three specific
//! consequences, none of which a convergence study fixes:
//!
//! * **The valence basis cannot relax the way an all-electron one does.** The
//!   `∂V/∂u` of a minimal basis is dominated by the two-centre Hamiltonian and
//!   overlap derivatives, which the model DOES fit (they set the band
//!   structure and the phonons); the on-site polarization channels that a
//!   larger basis would supply are absent, and they do not cancel from `g`.
//! * **Nothing in the parameterization saw `λ`.** A model can reproduce
//!   `ε(k)` and `ω_qν` well and still misplace their derivative coupling,
//!   because that coupling was never a target.
//! * **The screening in `g` is the model's own kernel.** `K_q` here is the
//!   g-xTB SCC kernel, not a first-principles `δV_xc + δV_H`, so the SCREENED
//!   vertex inherits whatever the SCC kernel gets wrong about long-wavelength
//!   dielectric screening.
//!
//! So: a `λ` from this route is INTERNALLY CONSISTENT — it is the coupling of
//! the model whose bands and phonons the rest of the crate reports, and
//! relative trends between similar systems computed the same way may be
//! meaningful — but it is NOT a predicted material `λ`, and a `T_c` built on
//! it is a number about the model. Every surface says so.
//!
//! # The vertex, and the convention that is NOT optional
//!
//! ```text
//!   g^b_{mn}(k, q) = 𝔉^b_q(k)_{mn} − ½(ε_m(k+q) + ε_n(k)) 𝔰^b_q(k)_{mn}
//! ```
//!
//! `𝔉^b` is the FULL self-consistent first-order Fock that
//! [`super::solve_q`] already produces (frozen `F^{(b)}` plus the kernel on
//! the converged `P^b`), and `𝔰^b = C(k+q)ᴴ S^{(b)} C(k)` the first-order
//! overlap in the same band basis. The second term is NOT decoration: in a
//! NON-ORTHOGONAL basis the eigenvalue perturbation is
//! `δε_n = 𝔉_nn − ε_n 𝔰_nn`, and dropping the Pulay piece leaves a vertex
//! that does not reduce to the deformation potential on the band diagonal.
//!
//! The `½(ε_m + ε_n)` is the symmetric (Löwdin) choice. It is a CHOICE — the
//! alternatives `ε_n 𝔰` and `ε_m 𝔰` differ off-diagonal at first order in
//! `(ε_m − ε_n)` — and it is the one that (a) makes `g` Hermitian under
//! `(m, k+q) ↔ (n, k)` with `q → −q`, and (b) reduces on the band diagonal to
//! EXACTLY the `δε_n` that `solve_q`'s metallic path already computes from
//! theory (17.5). `tests/elph.rs` asserts (b) as an EXACT equality, not to a
//! tolerance: the two expressions are the same arithmetic and must agree bit
//! for bit.
//!
//! # The mode vertex and its normalization
//!
//! ```text
//!   g^ν_{mn}(k, q) = Σ_b  e^ν_b(q) g^b_{mn}(k, q) / √(2 M_b ω_qν)
//! ```
//!
//! with `e^ν` the MASS-WEIGHTED eigenvector (so `M_b` is already inside it and
//! the explicit mass is the one that turns the displacement into the
//! zero-point amplitude). This is the convention in which
//! `|g^ν|²` has dimensions of energy² and `α²F` below is dimensionless times
//! energy. A mode with `ω → 0` makes `1/√(2Mω)` diverge, which is why the
//! acoustic branches and any imaginary branch are REFUSED rather than damped.
//!
//! # `α²F`, `λ`, `ω_log`
//!
//! ```text
//!   α²F(ω) = (1/N(E_F)) Σ_{q ν} w_q Σ_{k m n} w_k |g^ν_{mn}(k,q)|²
//!            δ_σF(ε_n(k) − E_F) δ_σF(ε_m(k+q) − E_F) δ_σph(ω − ω_qν)
//!   λ      = 2 ∫ α²F(ω)/ω dω
//!   ω_log  = exp[ (2/λ) ∫ (α²F(ω)/ω) ln ω dω ]
//! ```
//!
//! For collinear unrestricted references the spin-conserving vertices are
//! evaluated in both channels. The Fermi-surface products use that channel's
//! chemical potential and the combined spectrum uses `N_α + N_β`. This is
//! the DOS-weighted mean of the two spin spectra and has the restricted
//! limit when both spin channels coincide. The isotropic Allen–Dynes fit is
//! used only with a restricted reference.
//!
//! **There are TWO smearings and they are not the same number.** `σ_F` is the
//! ELECTRONIC width of the Fermi-surface double delta (an electronic energy
//! scale — the SCF's own `kT` is a reasonable starting point); `σ_ph` is the
//! PHONON width of `δ(ω − ω_qν)` and lives on the phonon scale, four orders
//! of magnitude below. Using one number for both silently convolves a
//! 260 cm⁻¹ branch with a 2000 cm⁻¹ Gaussian and returns an `ω_log` that is a
//! property of the Gaussian; this module therefore takes them SEPARATELY,
//! reports both, and reports `σ_ph / ω_max` so the second failure mode is
//! visible without arithmetic.
//!
//! **The Fermi-surface double delta is where this calculation is usually
//! wrong**, so `σ_F` is an INPUT, it is reported, and
//! [`lambda_smearing_sweep`] evaluates `λ` over a ladder of `σ_F` at fixed
//! `σ_ph` so the convergence can be SEEN rather than asserted. A `λ` quoted
//! without its smearing sweep is a number, not a result — and this module will
//! not print one without the sweep beside it.
//!
//! # `T_c` is a FIT FORMULA
//!
//! [`allen_dynes_tc`] evaluates the Allen–Dynes modification of the McMillan
//! equation. **It is a fit to numerical solutions of the isotropic Eliashberg
//! equations, not a solution of them**, and every surface prints those words.
//! `μ*` is an INPUT: it is never modelled, never defaulted, and the value used
//! is printed beside the `T_c` it produced. The full isotropic Eliashberg
//! equations on the imaginary axis are a typed refusal
//! ([`imaginary_axis_eliashberg_refusal`]) naming what is missing.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::response::perturbation::Provenance;

use super::ground_state::ReferenceChannel;

mod unrestricted;

/// The Boltzmann constant in Hartree per Kelvin — the same constant the SCF
/// smearing uses, so a `T_c` here is on the crate's one temperature scale.
pub const KT_PER_KELVIN: f64 = crate::scf::KT_PER_KELVIN;

/// One `(k, m, n)` matrix element of the mode vertex at one `(q, ν)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexElement {
    /// Index into the k grid.
    pub k: usize,
    /// Band at `k + q`.
    pub m: usize,
    /// Band at `k`.
    pub n: usize,
    /// `|g^ν_{mn}(k, q)|²`, Eh².
    pub magnitude_squared: f64,
    /// `ε_m(k+q) − E_F`, Eh.
    pub energy_left: f64,
    /// `ε_n(k) − E_F`, Eh.
    pub energy_right: f64,
}

/// One phonon branch at one `q`, with every vertex element it carries.
#[derive(Debug, Clone)]
pub struct BranchCoupling {
    /// Fractional `q`.
    pub q_fractional: [f64; 3],
    /// Weight of this `q` in the Brillouin-zone sum (the weights sum to 1).
    pub q_weight: f64,
    /// Branch index.
    pub branch: usize,
    /// `ω_qν` in Eh.
    pub frequency: f64,
    /// The elements.
    pub elements: Vec<VertexElement>,
}

/// `α²F` on a frequency grid, with everything a reader needs to judge it.
#[derive(Debug, Clone)]
pub struct EliashbergFunction {
    /// Frequency grid, Eh.
    pub frequencies: Vec<f64>,
    /// `α²F(ω)`, dimensionless.
    pub alpha2f: Vec<f64>,
    /// `λ = 2∫α²F/ω dω`.
    pub lambda: f64,
    /// `ω_log`, Eh.
    pub omega_log: f64,
    /// `σ_F`, the ELECTRONIC width of the Fermi-surface double delta, Eh —
    /// an INPUT.
    pub fermi_smearing: f64,
    /// `σ_ph`, the PHONON width of `δ(ω − ω_qν)`, Eh — a different INPUT on a
    /// different energy scale.
    pub phonon_smearing: f64,
    /// Display broadening relative to the highest branch frequency.
    pub phonon_resolution: f64,
    /// `N(E_F)` per primitive cell, Eh⁻¹, in the reported spin normalization.
    pub fermi_dos: f64,
    /// `∫α²F dω` — the first moment check a reader can do by eye.
    pub area: f64,
}

/// `λ` at one ELECTRONIC smearing, for the convergence sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmearingPoint {
    /// `σ_F`, Eh.
    pub fermi_smearing: f64,
    /// Fermi-level DOS per primitive cell at this width, Eh⁻¹.
    pub fermi_dos: f64,
    /// `λ` there.
    pub lambda: f64,
    /// `ω_log` there, Eh.
    pub omega_log: f64,
}

/// The Allen–Dynes / McMillan result, with the inputs that produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AllenDynesTc {
    /// `λ` used.
    pub lambda: f64,
    /// `ω_log` used, Eh.
    pub omega_log: f64,
    /// `μ*` used — an INPUT, echoed so no one has to guess which was taken.
    pub mu_star: f64,
    /// `T_c` in Kelvin.
    pub tc_kelvin: f64,
}

/// A normalized Gaussian of width `sigma`.
#[inline]
fn gaussian(x: f64, sigma: f64) -> f64 {
    let z = x / sigma;
    (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
}

/// DOS per spin per cell from the energies relative to the same Fermi level
/// as the double delta in the numerator.
fn electronic_dos(offsets: &[f64], k_weight: f64, width: f64) -> f64 {
    offsets.iter().map(|e| k_weight * gaussian(*e, width)).sum()
}

/// `α²F(ω)` on `frequencies`, from the branch couplings.
///
/// `k_weight` is the uniform weight of one k point (the weights sum to one
/// over the k grid), `fermi_dos` is `N(E_F)` per spin per cell in Eh⁻¹,
/// `fermi_smearing` is `σ_F` (the ELECTRONIC width of the two Fermi-surface
/// deltas) and `phonon_smearing` is `σ_ph` (the width of `δ(ω − ω_qν)`). They
/// are separate arguments because they are separate physical scales; see the
/// module documentation.
///
/// The sum is accumulated in the order the branches and elements are given, so
/// the result is reproducible; nothing is reduced in parallel.
///
/// # Errors
/// A non-positive smearing (either one), k weight or DOS; an empty frequency
/// grid; a non-finite or non-positive branch frequency (an acoustic or
/// imaginary branch has no `1/√(2Mω)` and must be excluded by the caller, not
/// damped here).
pub fn eliashberg_function(
    branches: &[BranchCoupling],
    frequencies: &[f64],
    k_weight: f64,
    fermi_dos: f64,
    fermi_smearing: f64,
    phonon_smearing: f64,
) -> Result<EliashbergFunction> {
    if !(fermi_smearing > 0.0) || !fermi_smearing.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the Fermi-surface smearing sigma_F must be positive and finite, got \
             {fermi_smearing}. It is an INPUT, and the double delta at the Fermi surface is \
             where this calculation is usually wrong: quote it with its convergence sweep"
        )));
    }
    if !(phonon_smearing > 0.0) || !phonon_smearing.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the phonon smearing sigma_ph must be positive and finite, got {phonon_smearing}. \
             It is a SEPARATE input from the Fermi-surface width and lives on the phonon energy \
             scale; reusing the electronic width here convolves the spectrum with a Gaussian \
             orders of magnitude wider than it"
        )));
    }
    if !k_weight.is_finite()
        || k_weight <= 0.0
        || k_weight > 1.0
        || !fermi_dos.is_finite()
        || fermi_dos <= 0.0
    {
        return Err(GxtbError::InvalidInput(format!(
            "the k weight ({k_weight}) and the Fermi-level DOS ({fermi_dos}) must be positive"
        )));
    }
    if frequencies.len() < 2
        || frequencies.iter().any(|w| !w.is_finite() || *w < 0.)
        || frequencies.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(GxtbError::InvalidInput(
            "alpha^2 F needs at least two strictly increasing finite nonnegative frequencies"
                .to_string(),
        ));
    }
    for branch in branches {
        if !(branch.frequency > 0.0) || !branch.frequency.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "branch {} at q = {:?} has frequency {} Eh. The mode vertex carries \
                 1/sqrt(2 M omega), so an acoustic or imaginary branch has no coupling to \
                 report and must be EXCLUDED by the caller rather than damped here",
                branch.branch, branch.q_fractional, branch.frequency
            )));
        }
        if !(branch.q_weight >= 0.0) || !branch.q_weight.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "branch {} has a non-finite or negative q weight {}",
                branch.branch, branch.q_weight
            )));
        }
    }

    // The per-branch Fermi-surface sum, once: it does not depend on omega.
    let mut branch_weight = Vec::with_capacity(branches.len());
    let mut highest = 0.0f64;
    for branch in branches {
        let mut sum = 0.0;
        for element in &branch.elements {
            if !element.magnitude_squared.is_finite()
                || element.magnitude_squared < 0.
                || !element.energy_left.is_finite()
                || !element.energy_right.is_finite()
            {
                return Err(GxtbError::InvalidInput(format!(
                    "elph branch {} needs finite electronic energies and finite nonnegative squared vertices",
                    branch.branch
                )));
            }
            sum += element.magnitude_squared
                * gaussian(element.energy_left, fermi_smearing)
                * gaussian(element.energy_right, fermi_smearing);
        }
        branch_weight.push(branch.q_weight * k_weight * sum / fermi_dos);
        highest = highest.max(branch.frequency);
    }

    let mut alpha2f = Vec::with_capacity(frequencies.len());
    for frequency in frequencies {
        let mut value = 0.0;
        for (branch, weight) in branches.iter().zip(branch_weight.iter()) {
            value += weight * gaussian(frequency - branch.frequency, phonon_smearing);
        }
        alpha2f.push(value);
    }

    // Each branch contributes its spectral weight at its physical frequency.
    // A broadened peak has a tail at zero, so inverse-frequency moments of the
    // display curve depend on the lower cutoff and do not define the coupling.
    let mut lambda = 0.;
    let mut logarithmic_moment = 0.;
    for (branch, weight) in branches.iter().zip(&branch_weight) {
        let contribution = 2. * weight / branch.frequency;
        lambda += contribution;
        logarithmic_moment += contribution * branch.frequency.ln();
    }
    let area: f64 = frequencies
        .windows(2)
        .zip(alpha2f.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (0.5 * y[0] + 0.5 * y[1]))
        .sum();
    if !area.is_finite() || !lambda.is_finite() || !logarithmic_moment.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite electron-phonon spectral weight or moment".into(),
        ));
    }
    let omega_log = if lambda > 0. {
        (logarithmic_moment / lambda).exp()
    } else {
        f64::NAN
    };
    Ok(EliashbergFunction {
        frequencies: frequencies.to_vec(),
        alpha2f,
        lambda,
        omega_log,
        fermi_smearing,
        phonon_smearing,
        phonon_resolution: if highest > 0.0 {
            phonon_smearing / highest
        } else {
            f64::NAN
        },
        fermi_dos,
        area,
    })
}

/// `λ` and `ω_log` over a ladder of ELECTRONIC smearings `σ_F`, at fixed
/// `σ_ph` — the convergence the module docs require to be SEEN.
///
/// The phonon width is held fixed on purpose: moving both at once would mix
/// two different convergences into one curve, and it is the Fermi-surface
/// double delta whose width the result is sensitive to.
///
/// The supplied Fermi-level DOS is held fixed on this low-level route.
/// The physical report evaluates the electronic DOS at each ladder width.
///
/// # Errors
/// An empty ladder, or anything [`eliashberg_function`] refuses.
pub fn lambda_smearing_sweep(
    branches: &[BranchCoupling],
    frequencies: &[f64],
    k_weight: f64,
    fermi_dos: f64,
    fermi_smearings: &[f64],
    phonon_smearing: f64,
) -> Result<Vec<SmearingPoint>> {
    sweep_with_dos(
        branches,
        frequencies,
        k_weight,
        |_| fermi_dos,
        fermi_smearings,
        phonon_smearing,
    )
}

fn sweep_with_dos(
    branches: &[BranchCoupling],
    frequencies: &[f64],
    k_weight: f64,
    dos_at_width: impl Fn(f64) -> f64,
    fermi_smearings: &[f64],
    phonon_smearing: f64,
) -> Result<Vec<SmearingPoint>> {
    if fermi_smearings.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the smearing sweep needs at least one width: a lambda without one is a number, \
             not a result"
                .to_string(),
        ));
    }
    let mut out = Vec::with_capacity(fermi_smearings.len());
    for smearing in fermi_smearings {
        let fermi_dos = dos_at_width(*smearing);
        let result = eliashberg_function(
            branches,
            frequencies,
            k_weight,
            fermi_dos,
            *smearing,
            phonon_smearing,
        )?;
        out.push(SmearingPoint {
            fermi_smearing: *smearing,
            fermi_dos,
            lambda: result.lambda,
            omega_log: result.omega_log,
        });
    }
    Ok(out)
}

/// The Allen–Dynes modification of the McMillan equation.
///
/// ```text
///   T_c = (ω_log / 1.2) exp[ −1.04(1 + λ) / (λ − μ*(1 + 0.62λ)) ]
/// ```
///
/// **This is a FIT FORMULA**: Allen and Dynes fitted it to numerical solutions
/// of the isotropic Eliashberg equations. It is not a solution of them, it
/// carries their assumptions (a single `ω_log`, no strong-coupling shape
/// information beyond `λ`), and it is known to underestimate `T_c` for
/// `λ ≳ 1.5`. [`imaginary_axis_eliashberg_refusal`] names what solving the
/// equations would need.
///
/// `mu_star` is an INPUT. It is echoed on the result so the `T_c` can never be
/// quoted without the `μ*` that produced it.
///
/// # Errors
/// A non-positive `ω_log` or `λ`; a negative `μ*`; a denominator
/// `λ − μ*(1 + 0.62λ) ≤ 0`, where the formula has no superconducting solution
/// and returning a number would be inventing one.
pub fn allen_dynes_tc(lambda: f64, omega_log: f64, mu_star: f64) -> Result<AllenDynesTc> {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the Allen-Dynes formula needs a positive finite lambda, got {lambda}"
        )));
    }
    if !(omega_log > 0.0) || !omega_log.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the Allen-Dynes formula needs a positive finite omega_log, got {omega_log}"
        )));
    }
    if !(mu_star >= 0.0) || !mu_star.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "mu* must be non-negative and finite, got {mu_star}. It is an INPUT and is never \
             modelled: pass the value you intend to quote"
        )));
    }
    let denominator = lambda - mu_star * (1.0 + 0.62 * lambda);
    if !(denominator > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the Allen-Dynes denominator lambda - mu*(1 + 0.62 lambda) = {denominator:.6e} is \
             not positive at lambda = {lambda:.6}, mu* = {mu_star:.6}: the formula has no \
             superconducting solution there, and a T_c from it would be invented rather than \
             computed"
        )));
    }
    let exponent = -1.04 * (1.0 + lambda) / denominator;
    let tc_hartree = omega_log / 1.2 * exponent.exp();
    Ok(AllenDynesTc {
        lambda,
        omega_log,
        mu_star,
        tc_kelvin: tc_hartree / KT_PER_KELVIN,
    })
}

/// `g^b_{mn}(k, q)` for every Cartesian degree of freedom `b`, at one `q`.
#[derive(Debug, Clone)]
pub struct CartesianVertexAtQ {
    /// Fractional `q`.
    pub q_fractional: [f64; 3],
    /// The k grid the pairs live on.
    pub kpoints: Vec<[f64; 3]>,
    /// `vertex[b][k]` = the `(bands at k+q) × (bands at k)` matrix of
    /// `g^b_{mn}`, Eh/bohr (a Cartesian displacement derivative).
    pub vertex: Vec<Vec<Mat<c64>>>,
    /// `energies_left[k][m] = ε_m(k+q)`, Eh.
    pub energies_left: Vec<Vec<f64>>,
    /// `energies_right[k][n] = ε_n(k)`, Eh.
    pub energies_right: Vec<Vec<f64>>,
    /// The band-diagonal deformation potential `𝔉_nn − ε_n 𝔰_nn` that
    /// `solve_q`'s own metallic path computes from theory (17.5), per `(b, k,
    /// n)` — carried so the gate can compare the two EXACTLY rather than to a
    /// tolerance. Only filled at `q = 0`, where the band diagonal joins a
    /// band to itself.
    pub deformation_potential: Vec<Vec<Vec<f64>>>,
    /// Every per-`(κ, β)` solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative residual over those solves.
    pub residual: f64,
}

/// A spin-conserving electron-phonon vertex and its band gauge at one q.
#[derive(Debug, Clone)]
pub struct CartesianSpinVertexAtQ {
    /// Restricted spatial bands, or a single unrestricted spin channel.
    pub channel: ReferenceChannel,
    /// Vertices and band energies in the units of `CartesianVertexAtQ`.
    pub data: CartesianVertexAtQ,
}

/// Spin-conserving electron-phonon vertices at a commensurate wavevector.
///
/// A restricted reference has one spatial vertex. A collinear reference
/// returns the alpha and beta vertices from the same coupled SCC response,
/// with their own band energies and a shared overlap derivative.
pub fn cartesian_spin_vertices_at_q(
    inputs: &mut super::dynmat_q::DynmatQInputs,
    q_fractional: [f64; 3],
    config: &crate::response::ResponseSolverConfig,
) -> Result<Vec<CartesianSpinVertexAtQ>> {
    if inputs.ground.channel == ReferenceChannel::Restricted {
        return Ok(vec![CartesianSpinVertexAtQ {
            channel: ReferenceChannel::Restricted,
            data: cartesian_vertex_at_q(inputs, q_fractional, config)?,
        }]);
    }
    let calculator = inputs.unrestricted_calculator.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "collinear electron-phonon response needs the underlying calculator".into(),
        )
    })?;
    unrestricted::cartesian_vertices(
        calculator,
        &inputs.supercell.molecule,
        &mut inputs.state,
        &inputs.ground,
        q_fractional,
        config,
    )
}

/// The two collinear Cartesian vertices directly from a prepared BvK SCF.
///
/// The reference must carry the analytic Fock and overlap derivative
/// buffers, as obtained with `include_derivative_buffers=true`. This
/// entrance does not construct the frozen nuclear Hessian when only
/// electronic vertices are requested.
pub fn cartesian_collinear_vertices_from_state(
    calculator: &crate::calculator::GxtbCalculator,
    supercell: &crate::Molecule,
    state: &mut crate::integrals::GeneratedScfState,
    replication: [usize; 3],
    q_fractional: [f64; 3],
    config: &crate::response::ResponseSolverConfig,
) -> Result<Vec<CartesianSpinVertexAtQ>> {
    let ground = super::ground_state::BlochGroundState::from_supercell_state_for_spin(
        state,
        supercell,
        replication,
        ReferenceChannel::Alpha,
    )?;
    unrestricted::cartesian_vertices(calculator, supercell, state, &ground, q_fractional, config)
}

fn mo_vertex(
    fock: &Mat<c64>,
    overlap: &Mat<c64>,
    left: &[f64],
    right: &[f64],
    at_gamma: bool,
) -> (Mat<c64>, Vec<f64>) {
    // The symmetric Löwdin Pulay term, including for different spin bands.
    let block = Mat::from_fn(fock.nrows(), fock.ncols(), |m, n| {
        fock[(m, n)] - 0.5 * (left[m] + right[n]) * overlap[(m, n)]
    });
    let mut diagonal = vec![0.0; fock.ncols().min(fock.nrows())];
    if at_gamma {
        for (n, slot) in diagonal.iter_mut().enumerate() {
            *slot = (fock[(n, n)] - right[n] * overlap[(n, n)]).re;
        }
    }
    (block, diagonal)
}

/// `g^b_{mn}(k, q)` at one `q`, from the same DFPT solves `D(q)` runs.
///
/// The vertex is the module header's expression, with the symmetric Löwdin
/// Pulay term; nothing here is symmetrized or projected.
///
/// # Cost
/// One `RouteBKernel` build and `3N` response solves at this `q`. MEASURED on
/// a dimerized Li chain: the `DynmatQInputs::build` that precedes it is
/// 48.3 s at `[2,1,1]` and 239.0 s at `[4,1,1]`, while each `q` after it is
/// 0.02–0.16 s. The mesh is therefore limited by the BUILD and by how many
/// commensurate `q` the replication has — not by the per-`q` work (design §12
/// The heavy-gate backlog entry 4).
///
/// # Errors
/// This entrance accepts a restricted reference. For either reference use
/// [`cartesian_spin_vertices_at_q`]. Kernel and response errors propagate.
pub fn cartesian_vertex_at_q(
    inputs: &mut crate::dfpt::dynmat_q::DynmatQInputs,
    q_fractional: [f64; 3],
    config: &crate::response::ResponseSolverConfig,
) -> Result<CartesianVertexAtQ> {
    use crate::dfpt::kernel_q::RouteBKernel;
    use crate::dfpt::solve_q::QResponseSolver;

    if inputs.ground.channel != ReferenceChannel::Restricted {
        return Err(GxtbError::InvalidInput(
            "use cartesian_spin_vertices_at_q to obtain both collinear vertices".into(),
        ));
    }
    let replication = inputs.replication();
    let nat = inputs.primitive_atoms();
    let ndof = 3 * nat;
    let kernel = RouteBKernel::build(
        &mut inputs.state,
        &inputs.supercell.molecule,
        replication,
        &inputs.options,
        &inputs.ground,
        q_fractional,
    )?;
    let solver = QResponseSolver::new(&inputs.ground, &kernel, q_fractional)?;
    let kpoints = solver.kpoints().to_vec();
    let spins = &solver.pairs().system().pairs;
    let pairs = &spins[0];
    let energies_left: Vec<Vec<f64>> = pairs.iter().map(|p| p.left.energies().to_vec()).collect();
    let energies_right: Vec<Vec<f64>> = pairs.iter().map(|p| p.right.energies().to_vec()).collect();
    let at_gamma = q_fractional
        .iter()
        .all(|component| (component - component.round()).abs() < 1.0e-12);

    let mut vertex = Vec::with_capacity(ndof);
    let mut deformation_potential = Vec::with_capacity(ndof);
    let mut converged = true;
    let mut residual = 0.0f64;
    for coordinate in 0..ndof {
        let perturbation = inputs.perturbation(coordinate / 3, coordinate % 3, q_fractional)?;
        let response = solver.solve(&perturbation, config)?;
        converged &= response.solution.converged;
        residual = residual.max(response.solution.residual);
        let mut per_k = Vec::with_capacity(kpoints.len());
        let mut per_k_diagonal = Vec::with_capacity(kpoints.len());
        for index in 0..kpoints.len() {
            let fock = &response.fock_mo[index];
            let overlap = &response.overlap_mo[index];
            let left = &energies_left[index];
            let right = &energies_right[index];
            let (block, diagonal) = mo_vertex(fock, overlap, left, right, at_gamma);
            per_k.push(block);
            per_k_diagonal.push(diagonal);
        }
        vertex.push(per_k);
        deformation_potential.push(per_k_diagonal);
    }
    Ok(CartesianVertexAtQ {
        q_fractional,
        kpoints,
        vertex,
        energies_left,
        energies_right,
        deformation_potential,
        converged,
        residual,
    })
}

/// `g^ν_{mn}(k, q) = Σ_b e^ν_b g^b_{mn} / √(2 M_b ω_qν)` — the mode vertex.
///
/// `eigenvector[b]` is the MASS-WEIGHTED polarization (so `Σ_b |e_b|² = 1`),
/// `masses[b]` the mass in ELECTRON MASSES of the atom that `b` belongs to,
/// and `frequency` is `ω_qν` in Eh.
///
/// # Errors
/// A non-positive frequency (an acoustic or imaginary branch has no zero-point
/// amplitude and is REFUSED, never damped); a length mismatch.
pub fn mode_vertex(
    cartesian: &CartesianVertexAtQ,
    eigenvector: &[[f64; 2]],
    masses: &[f64],
    frequency: f64,
) -> Result<Vec<Mat<c64>>> {
    let ndof = cartesian.vertex.len();
    if eigenvector.len() != ndof || masses.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "electron-phonon mode vertex".to_string(),
            expected: format!("{ndof} degrees of freedom"),
            actual: format!(
                "{} eigenvector components, {} masses",
                eigenvector.len(),
                masses.len()
            ),
        });
    }
    if !(frequency > 0.0) || !frequency.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the mode vertex carries 1/sqrt(2 M omega) and omega = {frequency} Eh has no \
             zero-point amplitude. An acoustic or imaginary branch is EXCLUDED, never damped: \
             a finite coupling there would be an artefact of whatever floor produced it"
        )));
    }
    let nk = cartesian.kpoints.len();
    let mut out = Vec::with_capacity(nk);
    for index in 0..nk {
        let shape = &cartesian.vertex[0][index];
        let mut block = Mat::<c64>::zeros(shape.nrows(), shape.ncols());
        for b in 0..ndof {
            let amplitude = 1.0 / (2.0 * masses[b] * frequency).sqrt();
            let coefficient =
                c64::new(eigenvector[b][0] * amplitude, eigenvector[b][1] * amplitude);
            let source = &cartesian.vertex[b][index];
            for m in 0..shape.nrows() {
                for n in 0..shape.ncols() {
                    block[(m, n)] += coefficient * source[(m, n)];
                }
            }
        }
        out.push(block);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The Brillouin-zone driver
// ---------------------------------------------------------------------------

/// Inputs of the whole `α²F` route. Every number here is an INPUT; none of
/// them is defaulted from the system.
#[derive(Debug, Clone)]
pub struct ElectronPhononOptions {
    /// The BvK replication the DFPT inputs are built on.
    pub replication: [usize; 3],
    /// The `q` mesh. Each factor must DIVIDE the BvK replication, because an
    /// off-torus `q` has no commensurate `k+q` and is refused rather than
    /// interpolated.
    pub q_mesh: [usize; 3],
    /// `σ_F`, the ELECTRONIC width of the Fermi-surface double delta, Eh.
    pub fermi_smearing: f64,
    /// `σ_ph`, the width of `δ(ω − ω_qν)`, Eh — on the PHONON scale, not the
    /// electronic one.
    pub phonon_smearing: f64,
    /// The ladder of `σ_F` the convergence sweep reports, at fixed `σ_ph`. A
    /// `λ` is never printed without it.
    pub smearing_ladder: Vec<f64>,
    /// `μ*` — an INPUT of the Allen–Dynes fit formula.
    pub mu_star: f64,
    /// Points on the `ω` grid `α²F` is reported on.
    pub frequency_points: usize,
    /// Branches with `ω < ` this (cm⁻¹) are EXCLUDED from the sum and
    /// COUNTED, because `1/√(2Mω)` has no finite limit there. An imaginary
    /// branch (reported negative) is excluded by the same test and named.
    pub acoustic_cutoff_cm: f64,
    /// Response-solver policy for the `3N` CPHF solves at each `q`.
    pub solver: crate::response::ResponseSolverConfig,
}

/// What happened at one `q`.
#[derive(Debug, Clone)]
pub struct QPointOutcome {
    /// Fractional `q`.
    pub q_fractional: [f64; 3],
    /// Its weight in the BZ sum.
    pub weight: f64,
    /// Branch frequencies in cm⁻¹ (imaginary reported NEGATIVE), or empty if
    /// this `q` was refused.
    pub frequencies_cm: Vec<f64>,
    /// Branches excluded by [`ElectronPhononOptions::acoustic_cutoff_cm`],
    /// as `(branch, ω cm⁻¹)` — named, never silently dropped.
    pub excluded: Vec<(usize, f64)>,
    /// Why this `q` produced nothing, if it did not.
    pub refusal: Option<String>,
}

/// The electron-phonon result: the per-`q` record, and — only when the mesh is
/// COMPLETE — the spectral function and the fit-formula `T_c`.
#[derive(Debug, Clone)]
pub struct ElectronPhononReport {
    /// The BvK replication the `q` live on.
    pub replication: [usize; 3],
    /// The requested mesh.
    pub q_mesh: [usize; 3],
    /// Per-`q` record, in mesh order, including the refused ones.
    pub q_points: Vec<QPointOutcome>,
    /// Restricted Fermi level, or the first partially filled spin channel's
    /// Fermi level for source compatibility. Use `channels` for collinear levels.
    pub fermi_level: f64,
    /// DOS per primitive cell, Eh⁻¹. Per spin on the restricted path,
    /// summed over both spin channels on the collinear path.
    pub fermi_dos: f64,
    /// Per-channel chemical potentials, DOS, and spectral functions.
    pub channels: Vec<ElectronPhononChannel>,
    /// `min_{k,n} |ε_n(k) − E_F| / σ_F` — how far the NEAREST band on the grid
    /// is from the Fermi level, in units of the smearing.
    ///
    /// This is the number that says whether there is a Fermi surface at all.
    /// A metal has bands crossing `E_F`, so it is ≲ 1. Much above ~3 and
    /// `N(E_F)` is the TAIL of the Gaussian rather than a density of states:
    /// the sum still returns a positive number, `α²F` still divides by it, and
    /// every `λ` that comes out is a statement about the smearing function. It
    /// is reported rather than turned into a refusal, because on a coarse k
    /// grid a real metal can look gapped, and because the threshold would be
    /// a number nobody chose.
    pub nearest_band_offset: f64,
    /// `α²F` — `None` when any `q` of the mesh was refused. A BZ average with
    /// a hole in it is not a smaller average, it is a wrong one.
    pub spectrum: Option<EliashbergFunction>,
    /// The smearing sweep, `None` for the same reason.
    pub sweep: Option<Vec<SmearingPoint>>,
    /// The Allen–Dynes FIT `T_c`, `None` for the same reason, or when the fit
    /// has no superconducting solution at this `(λ, μ*)`.
    pub tc: Option<AllenDynesTc>,
    /// Why there is no spectrum, when there is none.
    pub blocked: Option<String>,
    /// Every CPHF solve at every accepted `q` converged.
    pub converged: bool,
    /// Worst relative residual over those solves.
    pub residual: f64,
    /// Worst actual ingredient provenance over the `D(q)` supplying the
    /// frequencies, including any explicitly selected difference fallback.
    pub provenance: Provenance,
    /// The human-readable report the CLI and Python surfaces print verbatim —
    /// including [`SEMIEMPIRICAL_CAVEAT`], both smearings, the sweep and the
    /// "`T_c` is a fit formula" sentence. Built once here so the three
    /// surfaces cannot drift apart.
    pub messages: Vec<String>,
}

/// The Fermi-surface normalization and spectrum of one electronic channel.
#[derive(Debug, Clone)]
pub struct ElectronPhononChannel {
    /// Restricted spatial bands, alpha, or beta.
    pub channel: ReferenceChannel,
    /// Chemical potential, Eh. Empty and full channels have no Fermi surface.
    pub fermi_level: Option<f64>,
    /// DOS per spin per primitive cell, Eh⁻¹.
    pub fermi_dos: f64,
    /// Spin-conserving spectral function. Absent for an inactive channel or incomplete mesh.
    pub spectrum: Option<EliashbergFunction>,
}

fn fermi_offsets(
    ground: &super::ground_state::BlochGroundState,
    kt: f64,
) -> Result<(Option<f64>, Vec<f64>)> {
    let nk = ground.kpoints().len();
    let mut energies = Vec::new();
    for index in 0..nk {
        energies.extend_from_slice(&ground.eigen_at(index)?.values);
    }
    let level = if ground.channel == ReferenceChannel::Restricted {
        ground.smearing().map(|filling| filling.fermi_level())
    } else {
        let electrons = ground.electrons_per_cell * nk;
        if electrons == 0 || electrons == energies.len() {
            return Ok((None, Vec::new()));
        }
        // The collinear SCF uses the spin-specific fixed particle number in
        // the full supercell spectrum, equivalent to the uniform BvK weights.
        let (_, level) = crate::scf::fermi_occupations_with_level(&energies, electrons as f64, kt);
        if !level.is_finite() {
            return Err(GxtbError::InvalidInput(
                "non-finite spin chemical potential".into(),
            ));
        }
        Some(level)
    };
    if let Some(level) = level {
        for energy in &mut energies {
            *energy -= level;
        }
    }
    Ok((level, energies))
}

/// The one sentence every surface prints beside a `λ` from this route.
pub const SEMIEMPIRICAL_CAVEAT: &str = "g-xTB is a semiempirical minimal-valence model whose parameters never saw a deformation \
     potential, and the screening inside g is its own SCC kernel: this lambda is INTERNALLY \
     CONSISTENT with the bands and phonons this crate reports, not a predicted material lambda, \
     and the Allen-Dynes T_c built on it is a number about the model";

/// The `q` of `mesh` that are commensurate with the BvK torus `replication`.
///
/// # Errors
/// A zero factor, or a mesh factor that does not divide the replication.
fn mesh_q_points(mesh: [usize; 3], replication: [usize; 3]) -> Result<Vec<[f64; 3]>> {
    for axis in 0..3 {
        if mesh[axis] == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "the q mesh factor on axis {axis} is zero"
            )));
        }
        if !replication[axis].is_multiple_of(mesh[axis]) {
            return Err(GxtbError::InvalidInput(format!(
                "q mesh {:?} is not commensurate with the BvK replication {:?}: axis {axis} \
                 needs {} to divide {}. An off-torus q has no k+q on the grid, and the \
                 alternative -- interpolating D(q) between grid points -- silently distorts \
                 the branches the coupling is summed over",
                mesh, replication, mesh[axis], replication[axis]
            )));
        }
    }
    let mut out = crate::periodic::kpoints::reserve_points(crate::periodic::kpoints::grid_points(mesh)?)?;
    for i in 0..mesh[0] {
        for j in 0..mesh[1] {
            for k in 0..mesh[2] {
                out.push([
                    i as f64 / mesh[0] as f64,
                    j as f64 / mesh[1] as f64,
                    k as f64 / mesh[2] as f64,
                ]);
            }
        }
    }
    Ok(out)
}

/// The worse of two provenances: an UNCONVERGED solve anywhere dominates a
/// finite-difference ingredient anywhere, which dominates `Analytic`. Within a
/// kind the larger residual (or step) wins, so what the report carries is the
/// worst thing that happened at any `q`, not the last one.
fn worse_provenance(current: Provenance, next: Provenance) -> Provenance {
    /// `0` analytic, `1` finite difference, `2` unconverged; and the number
    /// that ranks two of the same kind.
    fn rank(value: Provenance) -> (u8, f64) {
        match value {
            Provenance::Analytic => (0, 0.0),
            Provenance::FiniteDifference { step } => (1, step),
            Provenance::Unconverged { residual, .. } => (2, residual),
        }
    }
    if rank(next) > rank(current) {
        next
    } else {
        current
    }
}

/// `α²F(ω)`, `λ`, `ω_log` and the Allen–Dynes `T_c` over a `q` mesh.
///
/// `primitive` is the primitive-cell molecule the BvK replication was built
/// from (it supplies the masses).
///
/// # What this costs, MEASURED
/// The `DynmatQInputs::build` that precedes this call dominates: 48.3 s at
/// `[2,1,1]` and 239.0 s at `[4,1,1]` on a dimerized Li chain, against
/// 0.02–0.16 s for all `3N` solves at one `q`. This driver runs the `3N`
/// solves TWICE per `q` — once inside
/// [`dynamical_matrix_q`](crate::dfpt::dynmat_q::dynamical_matrix_q) for the
/// frequencies and eigenvectors, once inside [`cartesian_vertex_at_q`] for the
/// vertex — which is a deliberate 2× on a term measured to be 0.05 % of the
/// total. Fusing them would mean a second assembly path for `D(q)`, i.e.
/// somewhere for the two to disagree. Registered in design §12 (the heavy-gate backlog).
///
/// # Errors
/// An integer-filled (insulating) ground state — there is no Fermi surface for
/// the double delta to live on and a `λ` there would be a number about a
/// Gaussian, not about a metal; a non-commensurate mesh; a non-positive
/// smearing, `μ*` or frequency-point count.
pub fn electron_phonon_report(
    inputs: &mut crate::dfpt::dynmat_q::DynmatQInputs,
    primitive: &crate::molecule::Molecule,
    options: &ElectronPhononOptions,
) -> Result<ElectronPhononReport> {
    use crate::dfpt::dynmat_q::dynamical_matrix_q;

    let kt = inputs
        .state
        .electronic_state
        .electronic_kt
        .filter(|kt| kt.is_finite() && *kt > 0.0)
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the electron-phonon route needs a SMEARED (metallic) ground state: on an \
             integer-filled state there is no Fermi surface, the double delta \
             delta(eps_n - E_F) delta(eps_m - E_F) has nothing to sit on, and any lambda it \
             produced would describe the Gaussian rather than the crystal. Set an electronic \
             temperature (GeneratedScfOptions::scf::electronic_kt) if the system really is a \
             metal"
                    .to_string(),
            )
        })?;
    if options.frequency_points < 2 {
        return Err(GxtbError::InvalidInput(format!(
            "alpha^2 F needs at least two frequency points, got {}",
            options.frequency_points
        )));
    }
    if !(options.fermi_smearing > 0.0) || !options.fermi_smearing.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the Fermi-surface smearing sigma_F must be positive and finite, got {}",
            options.fermi_smearing
        )));
    }
    if !(options.phonon_smearing > 0.0) || !options.phonon_smearing.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the phonon smearing sigma_ph must be positive and finite, got {}",
            options.phonon_smearing
        )));
    }
    let replication = inputs.replication();
    if replication != options.replication {
        return Err(GxtbError::InvalidInput(format!(
            "the DFPT inputs were built on the BvK replication {replication:?} but the options \
             ask for {:?}: the q mesh is validated against the torus the inputs actually live \
             on, so the two must agree rather than one of them silently winning",
            options.replication
        )));
    }
    let q_points = mesh_q_points(options.q_mesh, replication)?;
    let q_weight = 1.0 / q_points.len() as f64;
    let nat = inputs.primitive_atoms();
    if primitive.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "electron-phonon primitive cell".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} atoms", primitive.len()),
        });
    }
    let masses = {
        let mut out = Vec::with_capacity(3 * nat);
        for atom in primitive.atoms() {
            let amu = crate::hessian::atomic_mass(atom.atomic_number)?;
            for _ in 0..3 {
                out.push(amu * crate::anharmonic::vpt2::AMU_TO_ELECTRON_MASS);
            }
        }
        out
    };

    let k_weight = inputs.ground.kpoint_weight();
    let beta = (inputs.ground.channel != ReferenceChannel::Restricted)
        .then(|| unrestricted::beta_ground(inputs))
        .transpose()?;
    let mut channels = Vec::new();
    let mut offsets = Vec::new();
    for ground in std::iter::once(&inputs.ground).chain(beta.as_ref()) {
        let (fermi_level, channel_offsets) = fermi_offsets(ground, kt)?;
        let fermi_dos = electronic_dos(&channel_offsets, k_weight, options.fermi_smearing);
        offsets.extend(channel_offsets);
        channels.push(ElectronPhononChannel {
            channel: ground.channel,
            fermi_level,
            fermi_dos,
            spectrum: None,
        });
    }
    let fermi_level = channels
        .iter()
        .find_map(|channel| channel.fermi_level)
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "no partially filled electronic spin channel for the Fermi-surface sum".into(),
            )
        })?;
    let dos_at_width = |width| electronic_dos(&offsets, k_weight, width);
    let fermi_dos = dos_at_width(options.fermi_smearing);
    let nearest = offsets
        .iter()
        .map(|e| e.abs())
        .fold(f64::INFINITY, f64::min);
    let nearest_band_offset = nearest / options.fermi_smearing;
    if !(fermi_dos > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "N(E_F) came out {fermi_dos:.3e} Eh^-1 at sigma_F = {:.3e} Eh: no band on the k \
             grid is within reach of the Fermi level, so this state has no Fermi surface at \
             this smearing and alpha^2 F would divide by it",
            options.fermi_smearing
        )));
    }

    let mut outcomes = Vec::with_capacity(q_points.len());
    let mut channel_branches = vec![Vec::new(); channels.len()];
    let mut converged = true;
    let mut residual = 0.0f64;
    let mut provenance = Provenance::Analytic;
    let mut blocked: Option<String> = None;
    let mut highest = 0.0f64;
    for &q in &q_points {
        let dynamical = match dynamical_matrix_q(inputs, q, &options.solver) {
            Ok(value) => value,
            Err(error) => {
                let why = format!("D(q) at q = {q:?}: {error}");
                blocked.get_or_insert_with(|| why.clone());
                outcomes.push(QPointOutcome {
                    q_fractional: q,
                    weight: q_weight,
                    frequencies_cm: Vec::new(),
                    excluded: Vec::new(),
                    refusal: Some(why),
                });
                continue;
            }
        };
        converged &= dynamical.converged;
        residual = residual.max(dynamical.residual);
        provenance = worse_provenance(provenance, dynamical.provenance);
        let modes = crate::phonon::dynmat::modes(&dynamical.mass_weighted(primitive)?)?;
        let vertices = match cartesian_spin_vertices_at_q(inputs, q, &options.solver) {
            Ok(value) => value,
            Err(error) => {
                let why = format!("the vertex at q = {q:?}: {error}");
                blocked.get_or_insert_with(|| why.clone());
                outcomes.push(QPointOutcome {
                    q_fractional: q,
                    weight: q_weight,
                    frequencies_cm: modes.iter().map(|mode| mode.frequency_cm).collect(),
                    excluded: Vec::new(),
                    refusal: Some(why),
                });
                continue;
            }
        };
        for vertex in &vertices {
            converged &= vertex.data.converged;
            residual = residual.max(vertex.data.residual);
        }

        let mut excluded = Vec::new();
        for (branch, mode) in modes.iter().enumerate() {
            if !(mode.frequency_cm > options.acoustic_cutoff_cm) {
                excluded.push((branch, mode.frequency_cm));
                continue;
            }
            let frequency = mode.frequency_cm / crate::anharmonic::vpt2::HARTREE_TO_CM;
            highest = highest.max(frequency);
            for ((vertex, channel), branches) in
                vertices.iter().zip(&channels).zip(&mut channel_branches)
            {
                let Some(level) = channel.fermi_level else {
                    continue;
                };
                let blocks = mode_vertex(&vertex.data, &mode.eigenvector, &masses, frequency)?;
                let mut elements = Vec::new();
                for (index, block) in blocks.iter().enumerate() {
                    let left = &vertex.data.energies_left[index];
                    let right = &vertex.data.energies_right[index];
                    for m in 0..block.nrows() {
                        for n in 0..block.ncols() {
                            let value = block[(m, n)];
                            elements.push(VertexElement {
                                k: index,
                                m,
                                n,
                                magnitude_squared: value.re * value.re + value.im * value.im,
                                energy_left: left[m] - level,
                                energy_right: right[n] - level,
                            });
                        }
                    }
                }
                branches.push(BranchCoupling {
                    q_fractional: q,
                    q_weight,
                    branch,
                    frequency,
                    elements,
                });
            }
        }
        outcomes.push(QPointOutcome {
            q_fractional: q,
            weight: q_weight,
            frequencies_cm: modes.iter().map(|mode| mode.frequency_cm).collect(),
            excluded,
            refusal: None,
        });
    }

    if channel_branches.iter().all(Vec::is_empty) && blocked.is_none() {
        blocked = Some(format!(
            "every branch at every q was below the acoustic cutoff {:.3} cm^-1, so there is no \
             coupling left to sum",
            options.acoustic_cutoff_cm
        ));
    }
    let (spectrum, sweep, tc) = if blocked.is_some() {
        (None, None, None)
    } else {
        // The display grid covers the broadened lines and includes zero.
        let top = highest + 8.0 * options.phonon_smearing;
        let step = top / (options.frequency_points - 1) as f64;
        let grid: Vec<f64> = (0..options.frequency_points)
            .map(|index| index as f64 * step)
            .collect();
        for (channel, branches) in channels.iter_mut().zip(&channel_branches) {
            if channel.channel != ReferenceChannel::Restricted && channel.fermi_dos > 0.0 {
                channel.spectrum = Some(eliashberg_function(
                    branches,
                    &grid,
                    k_weight,
                    channel.fermi_dos,
                    options.fermi_smearing,
                    options.phonon_smearing,
                )?);
            }
        }
        let branches: Vec<_> = channel_branches.into_iter().flatten().collect();
        let spectrum = eliashberg_function(
            &branches,
            &grid,
            k_weight,
            fermi_dos,
            options.fermi_smearing,
            options.phonon_smearing,
        )?;
        let sweep = sweep_with_dos(
            &branches,
            &grid,
            k_weight,
            dos_at_width,
            &options.smearing_ladder,
            options.phonon_smearing,
        )?;
        let tc = if channels.len() == 1 {
            channels[0].spectrum = Some(spectrum.clone());
            allen_dynes_tc(spectrum.lambda, spectrum.omega_log, options.mu_star).ok()
        } else {
            None
        };
        (Some(spectrum), Some(sweep), tc)
    };

    let mut report = ElectronPhononReport {
        replication,
        q_mesh: options.q_mesh,
        q_points: outcomes,
        fermi_level,
        fermi_dos,
        channels,
        nearest_band_offset,
        spectrum,
        sweep,
        tc,
        blocked,
        converged,
        residual,
        provenance,
        messages: Vec::new(),
    };
    report.messages = report_lines(&report, options);
    Ok(report)
}

impl ElectronPhononReport {
    /// DOS convention used in the aggregate spectrum and smearing sweep.
    pub fn dos_normalization(&self) -> &'static str {
        if self.channels.len() == 1 {
            "per spin per primitive cell"
        } else {
            "both spins per primitive cell"
        }
    }
}

fn fermi_summary(report: &ElectronPhononReport) -> String {
    if report.channels.len() == 1 {
        return format!("E_F = {:.8} Eh", report.fermi_level);
    }
    report
        .channels
        .iter()
        .map(|channel| {
            let name = channel.channel.label();
            match channel.fermi_level {
                Some(level) => format!(
                    "mu_{name} = {level:.8} Eh, DOS_{name} = {:.6} Eh^-1",
                    channel.fermi_dos
                ),
                None => format!("{name} channel has no Fermi surface"),
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// The report every surface prints, written once.
fn report_lines(report: &ElectronPhononReport, options: &ElectronPhononOptions) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!(
        "elph: BvK replication {:?}, q mesh {:?} ({} q point(s)), {}, \
         N(E_F) = {:.6} Eh^-1 ({}) at sigma_F = {:.4e} Eh",
        report.replication,
        report.q_mesh,
        report.q_points.len(),
        fermi_summary(report),
        report.fermi_dos,
        report.dos_normalization(),
        options.fermi_smearing
    ));
    out.push(format!(
        "elph: sigma_F = {:.4e} Eh (electronic, Fermi-surface double delta) and \
         sigma_ph = {:.4e} Eh (phonon delta) are INPUTS on DIFFERENT scales; mu* = {:.4} is an \
         INPUT and is never modelled",
        options.fermi_smearing, options.phonon_smearing, options.mu_star
    ));
    out.push(format!(
        "elph: the nearest band on the k grid is {:.3} sigma_F from E_F",
        report.nearest_band_offset
    ));
    if !(report.nearest_band_offset < 3.0) {
        out.push(format!(
            "elph: WARNING no band on the k grid is within 3 sigma_F of E_F (nearest {:.3}), so \
             N(E_F) = {:.6e} Eh^-1 is the TAIL of the smearing Gaussian and not a density of \
             states. Everything below divides by it and is a statement about the smearing. \
             Either this cell is gapped at this filling, or the k grid is too coarse to \
             resolve its Fermi surface",
            report.nearest_band_offset, report.fermi_dos
        ));
    }
    for point in &report.q_points {
        match &point.refusal {
            Some(why) => out.push(format!(
                "elph: q = [{:.4}, {:.4}, {:.4}] REFUSED: {why}",
                point.q_fractional[0], point.q_fractional[1], point.q_fractional[2]
            )),
            None => {
                out.push(format!(
                    "elph: q = [{:.4}, {:.4}, {:.4}] w = {:.6}  omega = {} cm^-1",
                    point.q_fractional[0],
                    point.q_fractional[1],
                    point.q_fractional[2],
                    point.weight,
                    point
                        .frequencies_cm
                        .iter()
                        .map(|value| format!("{value:.2}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
                if !point.excluded.is_empty() {
                    out.push(format!(
                        "elph:   EXCLUDED below the {:.3} cm^-1 cutoff (1/sqrt(2 M omega) has no \
                         limit there, so they are named rather than damped): {}",
                        options.acoustic_cutoff_cm,
                        point
                            .excluded
                            .iter()
                            .map(|(branch, value)| format!("branch {branch} at {value:.3} cm^-1"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
        }
    }
    out.push(format!(
        "elph: every solve converged {} (worst relative residual {:.3e}); provenance {:?}",
        report.converged, report.residual, report.provenance
    ));
    match (&report.spectrum, &report.blocked) {
        (_, Some(why)) => {
            out.push(format!(
                "elph: NO alpha^2 F, lambda, omega_log or T_c -- {why}"
            ));
            out.push(
                "elph: a Brillouin-zone average with a hole in it is not a smaller average, it \
                 is a wrong one, so nothing is reported in place of it"
                    .to_string(),
            );
        }
        (Some(spectrum), None) => {
            out.push(format!(
                "elph: lambda = {:.6}, omega_log = {:.6e} Eh ({:.2} cm^-1), \
                 int alpha^2 F dw = {:.6e} Eh, sigma_ph/omega_max = {:.4}",
                spectrum.lambda,
                spectrum.omega_log,
                spectrum.omega_log * crate::anharmonic::vpt2::HARTREE_TO_CM,
                spectrum.area,
                spectrum.phonon_resolution
            ));
            if !(spectrum.phonon_resolution < 0.1) {
                out.push(format!(
                    "elph: WARNING sigma_ph/omega_max = {:.4} >= 0.1; individual broadened spectral peaks may overlap",
                    spectrum.phonon_resolution
                ));
            }
            if let Some(sweep) = &report.sweep {
                for point in sweep {
                    out.push(format!(
                        "elph: sigma_F = {:.4e} Eh, N(E_F) = {:.6e} Eh^-1 ({}) -> lambda = {:.6}, omega_log = {:.6e} Eh",
                        point.fermi_smearing, point.fermi_dos, report.dos_normalization(), point.lambda, point.omega_log
                    ));
                }
            }
            if report.channels.len() > 1 {
                for channel in &report.channels {
                    if let Some(spin_spectrum) = &channel.spectrum {
                        out.push(format!(
                            "elph: {} lambda = {:.6}, omega_log = {:.6e} Eh",
                            channel.channel.label(),
                            spin_spectrum.lambda,
                            spin_spectrum.omega_log
                        ));
                    }
                }
            }
            match &report.tc {
                Some(tc) => out.push(format!(
                    "elph: T_c = {:.4} K from the ALLEN-DYNES FIT FORMULA at mu* = {:.4} -- a fit \
                     to numerical solutions of the isotropic Eliashberg equations, NOT a \
                     solution of them",
                    tc.tc_kelvin, tc.mu_star
                )),
                None if report.channels.len() > 1 => out.push(
                    "elph: the collinear DOS-weighted spectrum does not define an Allen-Dynes pairing temperature".to_string()
                ),
                None => out.push(format!(
                    "elph: NO T_c -- the Allen-Dynes denominator lambda - mu*(1 + 0.62 lambda) is \
                     not positive at lambda = {:.6}, mu* = {:.4}, where the fit has no \
                     superconducting solution",
                    spectrum.lambda, options.mu_star
                )),
            }
        }
        (None, None) => unreachable!("no spectrum and no reason for it"),
    }
    out.push(format!("elph: {SEMIEMPIRICAL_CAVEAT}"));
    out.push(format!("elph: {}", imaginary_axis_eliashberg_refusal()));
    out
}

/// The `α²F(ω)` spectrum file, in the crate's house style: a header that
/// states what the curve is, what it is NOT, and every input it depends on,
/// then two columns.
///
/// Returns `None` when the mesh was incomplete and there is no spectrum — the
/// caller gets nothing to write rather than a file that looks like a result.
pub fn spectrum_text(report: &ElectronPhononReport) -> Option<String> {
    let spectrum = report.spectrum.as_ref()?;
    let mut out = String::new();
    out.push_str("# g-xTB electron-phonon: the Eliashberg spectral function alpha^2 F(omega)\n");
    out.push_str(&format!(
        "# source: BvK replication {:?}, q mesh {:?}, {} q point(s), {}, \
         N(E_F) = {:.6} Eh^-1 ({})\n",
        report.replication,
        report.q_mesh,
        report.q_points.len(),
        fermi_summary(report),
        spectrum.fermi_dos,
        report.dos_normalization(),
    ));
    out.push_str(&format!(
        "# smearings: sigma_F = {:.6e} Eh (ELECTRONIC, both Fermi-surface deltas) and\n\
         #   sigma_ph = {:.6e} Eh (PHONON, delta(w - w_qv)). They are separate INPUTS on\n\
         #   separate energy scales. The display broadening ratio sigma_ph/omega_max is {:.4}.\n",
        spectrum.fermi_smearing, spectrum.phonon_smearing, spectrum.phonon_resolution
    ));
    out.push_str(&format!(
        "# discrete branch moments: lambda = {:.8}, omega_log = {:.8e} Eh.\n\
         # Trapezoidal area of the displayed alpha^2 F on this grid = {:.8e} Eh.\n",
        spectrum.lambda, spectrum.omega_log, spectrum.area
    ));
    out.push_str(&format!(
        "# provenance: {:?}; every solve converged {} (worst relative residual {:.3e})\n",
        report.provenance, report.converged, report.residual
    ));
    out.push_str(&format!("# caveat: {SEMIEMPIRICAL_CAVEAT}\n"));
    let spin_spectra: Vec<_> = report
        .channels
        .iter()
        .filter_map(|channel| {
            if channel.channel == ReferenceChannel::Restricted {
                return None;
            }
            channel
                .spectrum
                .as_ref()
                .map(|spectrum| (channel.channel.label(), spectrum))
        })
        .collect();
    out.push_str("# columns: omega/Eh  omega/cm^-1  alpha^2 F(omega)");
    for (label, _) in &spin_spectra {
        out.push_str(&format!("  alpha^2 F_{label}(omega)"));
    }
    out.push('\n');
    for (index, (&frequency, value)) in spectrum
        .frequencies
        .iter()
        .zip(&spectrum.alpha2f)
        .enumerate()
    {
        out.push_str(&format!(
            "{frequency:.10e} {:.6} {value:.10e}",
            frequency * crate::anharmonic::vpt2::HARTREE_TO_CM
        ));
        for (_, spin_spectrum) in &spin_spectra {
            out.push_str(&format!(" {:.10e}", spin_spectrum.alpha2f[index]));
        }
        out.push('\n');
    }
    Some(out)
}

/// [`electron_phonon_report`] from a molecule: builds the DFPT inputs on
/// [`ElectronPhononOptions::replication`] first.
///
/// This is the entry point the CLI and Python surfaces use, so all three
/// surfaces run the same code on the same inputs.
///
/// # Errors
/// Anything the supercell SCF, the DFPT input build or
/// [`electron_phonon_report`] refuses.
pub fn electron_phonon_report_for(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &ElectronPhononOptions,
) -> Result<ElectronPhononReport> {
    let mut inputs = crate::dfpt::dynmat_q::DynmatQInputs::build(
        calculator,
        molecule,
        options.replication,
        scf_options,
    )?;
    electron_phonon_report(&mut inputs, molecule, options)
}

/// The full isotropic Eliashberg equations on the imaginary axis are not
/// implemented, and Allen–Dynes does not stand in for them silently.
pub fn imaginary_axis_eliashberg_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "the full isotropic Eliashberg equations on the imaginary axis (the coupled \
                  Matsubara equations for Z(i w_n) and Delta(i w_n) with the kernel \
                  lambda(n - n') = 2 int alpha^2 F(w) w / (w^2 + (w_n - w_n')^2) dw, iterated \
                  to the temperature at which Delta -> 0). Missing: the Matsubara grid and its \
                  cutoff, the self-consistent Z/Delta iteration and its convergence contract, \
                  and the T_c bisection on top of them. allen_dynes_tc is a FIT to numerical \
                  solutions of these equations and is not a solution of them"
            .to_string(),
        stage: "the Eliashberg solver (design §18.4: the imaginary-axis Eliashberg solver)"
            .to_string(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_nonorthogonal_vertex_is_covariant_and_matches_band_energy_derivatives() {
        use crate::matrix::Matrix;
        use crate::scf::generalized_symmetric_eigen;

        let matrix = |a, b, c| Matrix::from_vec(2, 2, vec![a, b, b, c]).unwrap();
        let h = matrix(0.8, 0.2, 1.4);
        let s = matrix(1.3, 0.12, 0.9);
        let dh = matrix(0.21, 0.065, -0.04);
        let ds = matrix(0.2, 0.03, -0.1);
        let mut values = Vec::new();
        let mut maximum_error = 0.0_f64;
        for basis in [
            Matrix::identity(2),
            Matrix::from_vec(2, 2, vec![1.1, 0.27, -0.2, 0.8]).unwrap(),
        ] {
            let congruence = |m: &Matrix| basis.transpose().mul(m).unwrap().mul(&basis).unwrap();
            let (h, s, dh, ds) = (congruence(&h), congruence(&s), congruence(&dh), congruence(&ds));
            let eigen = generalized_symmetric_eigen(&h, &s).unwrap();
            let to_mo = |m: &Matrix| {
                let real = eigen.vectors.transpose().mul(m).unwrap().mul(&eigen.vectors).unwrap();
                Mat::from_fn(2, 2, |a, b| c64::new(real[(a, b)], 0.0))
            };
            let (vertex, diagonal) = mo_vertex(
                &to_mo(&dh), &to_mo(&ds), &eigen.values, &eigen.values, true,
            );
            for n in 0..2 {
                assert_eq!(diagonal[n], vertex[(n, n)].re);
            }
            let shifted = |step: f64| {
                let (mut h, mut s) = (h.clone(), s.clone());
                h.add_scaled_assign(&dh, step).unwrap();
                s.add_scaled_assign(&ds, step).unwrap();
                generalized_symmetric_eigen(&h, &s).unwrap().values
            };
            let mut previous: Option<Vec<f64>> = None;
            for step in [0.01, 0.005, 0.0025, 0.00125] {
                let plus = shifted(step);
                let minus = shifted(-step);
                let finite: Vec<f64> = plus.iter().zip(minus).map(|(p, m)| (p - m) / (2.0 * step)).collect();
                if let Some(old) = &previous {
                    for n in 0..2 {
                        let error = (diagonal[n] - finite[n]).abs();
                        let old_error = (diagonal[n] - old[n]).abs();
                        assert!((3.95..4.05).contains(&(old_error / error)));
                        if step == 0.00125 {
                            let richardson = (4.0 * finite[n] - old[n]) / 3.0;
                            maximum_error = maximum_error.max((diagonal[n] - richardson).abs());
                        }
                    }
                }
                previous = Some(finite);
            }
            let incomplete = to_mo(&dh);
            assert!((incomplete[(0, 0)].re - diagonal[0]).abs() > 0.05);
            values.push(diagonal);
        }
        assert!(maximum_error < 1.0e-10, "band derivative error {maximum_error:e}");
        for n in 0..2 {
            assert!((values[0][n] - values[1][n]).abs() < 1.0e-13);
        }
        println!("nonorthogonal deformation potential: Richardson error {maximum_error:.3e}");
    }


    use super::*;

    /// The mesh must divide the BvK torus, and the refusal must say why an
    /// off-torus `q` is not merely inconvenient.
    #[test]
    fn the_q_mesh_must_divide_the_bvk_replication() {
        let points = mesh_q_points([2, 1, 1], [4, 1, 1]).expect("2 divides 4");
        assert_eq!(points, vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]);
        let error = mesh_q_points([3, 1, 1], [4, 1, 1]).expect_err("3 does not divide 4");
        let text = format!("{error}");
        assert!(text.contains("no k+q on the grid"), "got: {text}");
        assert!(
            mesh_q_points([0, 1, 1], [4, 1, 1]).is_err(),
            "a zero factor"
        );
        assert_eq!(
            mesh_q_points([2, 2, 1], [2, 2, 1])
                .expect("full mesh")
                .len(),
            4
        );
    }

    /// The worst thing that happened at any `q` is what the report carries.
    #[test]
    fn the_worst_provenance_wins() {
        let analytic = Provenance::Analytic;
        let fd = Provenance::FiniteDifference { step: 1.0e-3 };
        let bigger_fd = Provenance::FiniteDifference { step: 4.0e-3 };
        let bad = Provenance::Unconverged {
            residual: 1.0e-4,
            iterations: 7,
        };
        let worse = Provenance::Unconverged {
            residual: 1.0e-2,
            iterations: 9,
        };
        assert_eq!(worse_provenance(analytic, analytic), analytic);
        assert_eq!(worse_provenance(analytic, fd), fd);
        assert_eq!(worse_provenance(fd, analytic), fd);
        assert_eq!(worse_provenance(fd, bigger_fd), bigger_fd);
        assert_eq!(worse_provenance(bigger_fd, bad), bad);
        assert_eq!(worse_provenance(bad, worse), worse);
        assert_eq!(worse_provenance(worse, bad), worse);
        assert_eq!(worse_provenance(worse, analytic), worse);
    }
}

#[cfg(test)]
mod smearing_tests {
    use super::*;

    #[test]
    fn each_physical_sweep_point_uses_its_own_density_of_states() {
        let k_weight = 0.5;
        let offsets = [0., 0.02];
        let branch = BranchCoupling {
            q_fractional: [0.; 3],
            q_weight: 1.,
            frequency: 0.01,
            branch: 0,
            elements: vec![VertexElement {
                k: 0,
                m: 0,
                n: 0,
                magnitude_squared: 0.003,
                energy_left: 0.,
                energy_right: 0.02,
            }],
        };
        let widths = [0.005, 0.01, 0.02];
        let rows = sweep_with_dos(
            &[branch],
            &[0., 0.02],
            k_weight,
            |w| electronic_dos(&offsets, k_weight, w),
            &widths,
            0.002,
        )
        .unwrap();
        for (row, w) in rows.iter().zip(widths) {
            let delta0 = 1. / (std::f64::consts::TAU.sqrt() * w);
            let delta1 = delta0 * (-0.5 * (0.02 / w).powi(2)).exp();
            let dos = (delta0 + delta1) / 2.;
            let coupling = 2. * 0.5 * 0.003 * delta0 * delta1 / (0.01 * dos);
            assert!((row.fermi_dos / dos - 1.).abs() < 1e-14);
            assert!((row.lambda / coupling - 1.).abs() < 1e-14);
            assert!((row.omega_log / 0.01 - 1.).abs() < 1e-14);
        }
    }
}
