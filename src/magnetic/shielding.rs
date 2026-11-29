// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! NMR shielding `σ` (design §8.3, plan NMR integral families) and the spin-dipole sign
//! decomposition shared with `J` and the hyperfine dipolar tensor.
//!
//! # Where the integrals live
//!
//! The whole `1/r_N` family — `⟨μ|1/r_N|ν⟩`, the nuclear field
//! `⟨μ|r_N/r_N³|ν⟩`, the field gradient `⟨μ|∂_α∂_β(1/r_N)|ν⟩`, PSO and DSO —
//! is [`crate::formula::coulomb`] (McMurchie–Davidson over the Boys function,
//! gated in `tests/coulomb_integrals.rs`). This module used to carry typed
//! deferrals for those objects; they are now thin forwarders
//! ([`nuclear_attraction_matrix`], [`nuclear_field_matrices`],
//! [`nuclear_field_gradient_matrices`]) that evaluate the family in the AO
//! basis a converged state ACTUALLY lives in.
//!
//! # The shielding, and the Hamiltonian it differentiates
//!
//! The orbital shielding follows [Ramsey](https://doi.org/10.1103/PhysRev.78.699)
//! and the field-dependent AO response follows
//! [Ditchfield](https://doi.org/10.1080/00268977400100711). The pair-midpoint
//! phase and `T^mag` below define the g-xTB approximation to that response.
//!
//! `σ_{N,αβ} = ∂²E/∂B_α∂m_{N,β}` of the SAME finite-`B` Hamiltonian the
//! magnetizability differentiates ([`crate::magnetic::susceptibility`]) — the
//! pair-midpoint (Peierls) London phase plus the declared model extension
//! `T^mag = ⟨μ_B|½(p + A/c)²|ν_B⟩ − ⟨μ|½p²|ν⟩` — with the nuclear vector
//! potential `A_N = m_N × r_N / r_N³` added to `A` (Gaussian atomic units, the
//! convention of [`crate::magnetic::field::BOHR_MAGNETON_AU`]). g-xTB's
//! parameterized `H0` never couples to a nuclear moment, so without `T^mag` a
//! nucleus is unshielded identically and the request is refused rather than
//! answered with zeros.
//!
//! Under the pair-midpoint phase the moment part of `T^mag` is
//! `Θ ∘ [(1/c) A_N·p + (1/c²) A_mid·A_N]` with `A_mid = ½ B × (r − R_mid)`, so
//!
//! ```text
//!   h^{(m_β)}         = −(i/c) PSO_β                         (PSO = ⟨μ|(r_N×∇)/r_N³|ν⟩)
//!   h^{(B_α m_β)}     =  (1/c) θ^{(α)} ∘ PSO_β               (the GIAO cross term)
//!                     + (1/2c²) DSO^mid_αβ                    (the diamagnetic term)
//! ```
//!
//! with `θ^{(α)}_μν = (1/2c)(R_μ × R_ν)_α` the unit-field pair phase and
//! `DSO^mid` the pair-midpoint-referenced DSO operator
//! ([`crate::formula::coulomb::dso_pair_midpoint_matrices`]). A nuclear moment
//! does not move the basis (no `S^{(m)}`), so the non-stationary 2n+1 needs
//! the field response `U^B` alone:
//!
//! ```text
//!   σ_αβ = Tr[P₀ h^{(B_α m_β)}] + Tr[P^{(B_α)} h^{(m_β)}]
//!        = ⟨P₀, (1/2c²)DSO^mid_αβ⟩ + ⟨P₀, (1/c)θ^{(α)}∘PSO_β⟩ − (1/c)⟨A^{(α)}, PSO_β⟩ ,
//! ```
//!
//! `P^{(B_α)} = iA^{(α)}` being exactly the response the magnetizability solves.
//! For a collinear UHF reference at fixed spin populations, both moment
//! operators are spin independent, so `P₀ = P₀^α + P₀^β` and
//! `A^{(α)} = A^{α(B_α)} + A^{β(B_α)}`. Each spin channel uses its own
//! Fock, occupations and metric response, with the UHF exchange weight.
//! The separate temperature-dependent spin contribution to paramagnetic NMR
//! shielding is discussed by [Bruder et al.](https://doi.org/10.1021/acs.jpca.2c03579).
//! The three pieces are reported separately ([`AtomShielding`]); only their
//! sum is gauge-invariant.
//!
//! # Gates (the module tests)
//!
//! - **N1** — translating the molecule leaves `σ` invariant (≤1e-8 relative);
//! - **the interchange route** — the same `σ` from the MOMENT responses
//!   `U^{m}` instead of `U^B`:
//!   `σ_αβ = Tr[P₀h^{(B_α m_β)}] + Tr[F^{(B_α)}|_P P^{(m_β)}] − Tr[W^{(m_β)} S^{(B_α)}]`,
//!   which exercises `Φ^{(B)}`, the phased metric and `W` that route 1 never
//!   touches (≤1e-8 relative);
//! - **the one-centre closed form** `σ_iso = (α²/3)⟨1/r⟩` (Lamb);
//! - **the finite-`B` complex-SCF oracle** ([`finite_field_shielding_oracle`]):
//!   `σ_αβ = d/dB_α Tr[P(B) h^{(m_β)}(B)]` with `P(B)` converged by
//!   [`crate::magnetic::field::magnetic_field_scf`] — the only end-to-end check
//!   of the London-phase conventions, with Richardson arbitration;
//! - `[experimental]` H₂ against 26.3 ppm and ¹H shifts relative to TMS,
//!   printed, not gated.
//!
//! # The SD sign decomposition (design §8.3, settled item the spin-dipolar sign decomposition)
//!
//! One thing in §8.3 is settled by pure analysis: the **sign decomposition of
//! the spin-dipole operator**, shared by `J`'s SD term AND by the hyperfine
//! dipolar tensor.
//!
//! The second derivative of the Coulomb kernel is NOT the naive point form
//! everywhere: the point form is traceless, while the Laplacian of `1/r` is a
//! delta function. Writing the two pieces out,
//!
//! ```text
//!   ∂_α ∂_β (1/r_N) = (3 r_{N,α} r_{N,β} − r_N² δ_αβ)/r_N⁵ − (4π/3) δ_αβ δ(r_N)
//! ```
//!
//! and the TRACELESS spin-dipole operator is that plus the compensating
//! contact term,
//!
//! ```text
//!   SD_αβ = ∂_α ∂_β (1/r_N) + (4π/3) δ_αβ δ(r_N)
//!         = (3 r_{N,α} r_{N,β} − r_N² δ_αβ)/r_N⁵     (away from the nucleus).
//! ```
//!
//! **The sign is nailed down by the Laplace identity**, not chosen:
//!
//! ```text
//!   Σ_α ∂²_α (1/r_N) = −4π δ(r_N)
//! ```
//!
//! Taking the trace of the decomposition gives `0 − 3·(4π/3)δ = −4πδ` ✓, and
//! the trace of `SD` is then `−4πδ + 4πδ = 0` — traceless, as an operator,
//! delta function included. Reversing the sign of the contact term would make
//! `Tr(SD) = −8πδ`, i.e. an operator that is traceless only away from the
//! nucleus and carries a spurious Fermi-contact admixture at it. That is
//! precisely the error the identity forbids, and
//! [`traceless_spin_dipole_operator`] plus its tests encode it.
//!
//! In an AO basis the delta becomes a point value,
//! `⟨μ|δ(r_N)|ν⟩ = χ_μ(R_N) χ_ν(R_N)`, so the AO form of the Laplace identity —
//! `Σ_α⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N) χ_ν(R_N)` — is an EXACT gate on the
//! `1/r_N` family, and it is run on [`crate::formula::coulomb`]'s field
//! gradient in `tests/coulomb_integrals.rs` (gate 4).
//!
//! # Honesty note
//!
//! See [`crate::magnetic`]. Additionally: g-xTB has no core shells, so the
//! diamagnetic shielding of a heavy nucleus is missing its dominant core
//! contribution by construction, and `σ` depends on the DECLARED extension
//! `T^mag` exactly as `χ` does. `σ` is reported `[experimental]` in absolute
//! terms and gated on identities (translation invariance, the interchange
//! route, the one-centre closed form, the finite-field oracle).

use crate::error::{GxtbError, Result};
use crate::formula::coulomb::{
    CoulombShell, coulomb_basis_from_potential, dso_pair_midpoint_matrices,
    field_gradient_matrices, nuclear_attraction_matrix as coulomb_nuclear_attraction_matrix,
    nuclear_field_matrices as coulomb_nuclear_field_matrices, pso_matrices,
};
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::field::{
    LondonPhase, LondonPhaseModel, MagneticFieldOptions, magnetic_field_scf,
};
use crate::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::susceptibility::{
    ImaginaryResponse, ImaginarySector, MagneticOperators, ReferenceDensities,
    UnrestrictedImaginarySector, assert_imaginary_sector_is_exchange_only,
};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::perturbation::Provenance;
use crate::response::solver_config::ResponseSolverConfig;

/// `−4π` — the coefficient in the Laplace identity `∇²(1/r) = −4π δ(r)`.
///
/// Named because it is the anchor of the whole SD sign argument: every other
/// sign in this module is derived from it.
pub const LAPLACE_DELTA_COEFFICIENT: f64 = -4.0 * std::f64::consts::PI;

/// `4π/3` — the compensating contact weight that makes the spin-dipole
/// operator traceless as an OPERATOR (delta function included).
pub const SPIN_DIPOLE_CONTACT_WEIGHT: f64 = -LAPLACE_DELTA_COEFFICIENT / 3.0;

/// `∂_α ∂_β (1/r)` away from the origin: `(3 r_α r_β − r² δ_αβ)/r⁵`.
///
/// This is the POINT-MULTIPOLE part of the decomposition in the module docs —
/// exactly traceless, by construction and by test.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] at `r = 0`, where the delta term is required,
/// for non-finite coordinates, or when the point tensor exceeds the
/// representable range.
pub fn inverse_distance_hessian(r: [f64; 3]) -> Result<[[f64; 3]; 3]> {
    let scale = r.iter().fold(0.0_f64, |largest, &value| largest.max(value.abs()));
    if scale == 0.0 || r.iter().any(|v| !v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the point form of d_a d_b (1/r) requires a finite non-zero separation; \
             at the origin the delta term is necessary".into(),
        ));
    }
    let scaled = r.map(|v| v / scale);
    let length = scaled.iter().map(|v| v * v).sum::<f64>().sqrt();
    let direction = scaled.map(|v| v / length);
    let inverse_cube = length.recip().powi(3);
    let tensor = std::array::from_fn(|a| std::array::from_fn(|b| {
        let delta = if a == b { 1.0 } else { 0.0 };
        let angular = 3.0_f64.mul_add(direction[a] * direction[b], -delta);
        ((angular * inverse_cube / scale) / scale) / scale
    }));
    if tensor.iter().flatten().any(|v| !v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the point dipole tensor exceeds the finite range at this separation".into(),
        ));
    }
    Ok(tensor)
}

/// The FULL distributional second derivative
/// `∂_α∂_β(1/r_N) = [point]_αβ − (4π/3) δ_αβ δ(r_N)`.
///
/// This is what the ANALYTIC `1/r_N` family returns: differentiating the
/// (perfectly smooth) Gaussian matrix element `⟨μ|1/r_N|ν⟩` twice with
/// respect to the nuclear position captures the delta term automatically, so
/// the object a McMurchie–Davidson index shift hands back is this one, not
/// the point part. `contact` is `⟨μ|δ(r_N)|ν⟩ = χ_μ(R_N)χ_ν(R_N)`.
///
/// Provided here so the DECOMPOSITION is executable — the round trip
/// `traceless_spin_dipole_operator(full_second_derivative(point, c), c) == point`
/// is exactly the statement design §8.3 settles, and it is tested.
pub fn full_second_derivative(point: [[f64; 3]; 3], contact: f64) -> [[f64; 3]; 3] {
    let mut out = point;
    for a in 0..3 {
        out[a][a] -= SPIN_DIPOLE_CONTACT_WEIGHT * contact;
    }
    out
}

/// The TRACELESS spin-dipole operator, assembled exactly as the module docs
/// derive it:
///
/// ```text
///   SD_αβ = ∂_α∂_β(1/r_N) + (4π/3) δ_αβ δ(r_N) .
/// ```
///
/// `second_derivative` is the FULL object (see [`full_second_derivative`] —
/// what the analytic family returns) and `contact` is
/// `⟨μ|δ(r_N)|ν⟩ = χ_μ(R_N)χ_ν(R_N)`, which the crate already computes
/// [`crate::magnetic::hyperfine::spin_density_at_nuclei`] runs on the same
/// point values).
///
/// Taking the two pieces separately rather than a pre-summed operator is
/// deliberate: it is the only shape in which the trace identity is CHECKABLE,
/// and the check is what pins the sign. The `+` in front of `4π/3` is not a
/// convention — reversing it leaves `Tr(SD) = −8π δ`, an operator with a
/// spurious Fermi-contact admixture.
pub fn traceless_spin_dipole_operator(
    second_derivative: [[f64; 3]; 3],
    contact: f64,
) -> [[f64; 3]; 3] {
    let mut out = second_derivative;
    for a in 0..3 {
        out[a][a] += SPIN_DIPOLE_CONTACT_WEIGHT * contact;
    }
    out
}

/// `Σ_α ∂²_α(1/r_N)` — the trace of the FULL second derivative.
///
/// The Laplace identity says this is `−4π·contact` and nothing else, because
/// the point part is traceless. In an AO basis that is
/// `Σ_α⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N)χ_ν(R_N)`, the §8.3 gate that doubles
/// as the SD sign gate.
pub fn inverse_distance_laplacian(second_derivative: [[f64; 3]; 3]) -> f64 {
    second_derivative[0][0] + second_derivative[1][1] + second_derivative[2][2]
}

/// `σ` in ppm per atomic unit (the tensor itself is dimensionless).
pub const SHIELDING_PPM_PER_AU: f64 = 1.0e6;

/// The three pieces of the analytic shielding, in ppm.
///
/// Reported because it is what a reader checks first, but NOT gauge-invariant:
/// only their sum is. The GIAO cross term is the piece a common-gauge-origin
/// calculation does not have.
#[derive(Clone, Debug, PartialEq)]
pub struct ShieldingBreakdown {
    /// `⟨P₀, (1/2c²) DSO^mid_αβ⟩`.
    pub diamagnetic_ppm: [[f64; 3]; 3],
    /// `⟨P₀, (1/c) θ^{(α)} ∘ PSO_β⟩`.
    pub giao_cross_ppm: [[f64; 3]; 3],
    /// `−(1/c) ⟨A^{(α)}, PSO_β⟩` (the response term).
    pub paramagnetic_ppm: [[f64; 3]; 3],
}

/// One nucleus's shielding tensor, `σ_αβ = ∂²E/∂B_α∂m_β` (field index first,
/// moment index second).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomShielding {
    /// Atom index in the molecule (0-based).
    pub atom_index: usize,
    /// Element.
    pub atomic_number: u8,
    /// `σ_αβ` in ppm.
    pub sigma_ppm: [[f64; 3]; 3],
    /// The analytic three-piece split, `None` from a route that differentiates
    /// the total only (the finite-field oracle) — a typed absence, not zeros.
    pub breakdown: Option<ShieldingBreakdown>,
}

impl AtomShielding {
    /// Isotropic shielding `⅓ tr σ` in ppm.
    pub fn isotropic_ppm(&self) -> f64 {
        (self.sigma_ppm[0][0] + self.sigma_ppm[1][1] + self.sigma_ppm[2][2]) / 3.0
    }

    /// The anisotropy `σ_33 − ½(σ_11 + σ_22)` of the SYMMETRIC part, with the
    /// principal values ordered `σ_11 ≤ σ_22 ≤ σ_33`, in ppm.
    pub fn anisotropy_ppm(&self) -> f64 {
        symmetric_anisotropy(self.sigma_ppm)
    }
}

/// Ascending-principal anisotropy of the symmetric tensor, in its input
/// units. Removing a common diagonal before scaling preserves off-diagonal
/// structure even when its absolute principal values round to the same value.
pub(crate) fn symmetric_anisotropy(t: [[f64; 3]; 3]) -> f64 {
    let diagonal = [t[0][0], t[1][1], t[2][2]];
    let low = diagonal.into_iter().fold(f64::INFINITY, f64::min);
    let high = diagonal.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let origin = low.midpoint(high);
    let centered: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            if a == b { t[a][a] - origin } else { t[a][b].midpoint(t[b][a]) }
        })
    });
    if centered.iter().flatten().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let scale = centered.iter().flatten().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let values = symmetric_eigenvalues(centered.map(|row| row.map(|v| v / scale)));
    (values[2] - 0.5 * (values[0] + values[1])) * scale
}

/// Eigenvalues of a scaled, symmetric 3×3 tensor in ascending order.
fn symmetric_eigenvalues(s: [[f64; 3]; 3]) -> [f64; 3] {
    let p1 = s[0][1] * s[0][1] + s[0][2] * s[0][2] + s[1][2] * s[1][2];
    let q = (s[0][0] + s[1][1] + s[2][2]) / 3.0;
    if p1 == 0.0 {
        let mut d = [s[0][0], s[1][1], s[2][2]];
        d.sort_by(|a, b| a.total_cmp(b));
        return d;
    }
    let p2 = (s[0][0] - q).powi(2) + (s[1][1] - q).powi(2) + (s[2][2] - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let mut b = s;
    for (a, row) in b.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            *value = (*value - if a == c { q } else { 0.0 }) / p;
        }
    }
    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let r = (0.5 * det).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let largest = q + 2.0 * p * phi.cos();
    let smallest = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
    let middle = 3.0 * q - largest - smallest;
    [smallest, middle, largest]
}

/// NMR shieldings for every nucleus, with the design §2.2 reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct ShieldingResult {
    /// Per-atom tensors.
    pub atoms: Vec<AtomShielding>,
    /// Which magnetic Hamiltonian produced them.
    pub model: MagneticModel,
    /// Gauge origin of the London phases (bohr): the coordinate origin, as for
    /// `χ` — gate N1 is a statement about translating the molecule relative to
    /// it.
    pub gauge_origin: [f64; 3],
    /// Whether every `U^B` solve converged.
    pub converged: bool,
    /// Solver and model warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// `⟨μ| 1/r_N |ν⟩` in the AO basis of a converged state's SCC potential.
///
/// A forwarder to [`crate::formula::coulomb::nuclear_attraction_matrix`]
/// (McMurchie–Davidson over the Boys function, NMR integral families — landed), evaluated
/// in the basis the state ACTUALLY lives in rather than a reconstruction of
/// it, so the result contracts directly with the state's density.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a periodic state or a shell above the §8.3
/// ceilings.
pub fn nuclear_attraction_matrix(
    potential: &GeneratedSccPotential,
    nucleus: [f64; 3],
) -> Result<Matrix> {
    let shells = coulomb_basis_from_potential(potential)?;
    coulomb_nuclear_attraction_matrix(&shells, nucleus)
}

/// `⟨μ| (r − R_N)_α / r_N³ |ν⟩` (the nuclear field) in the state's AO basis —
/// a forwarder to [`crate::formula::coulomb::nuclear_field_matrices`].
///
/// # Errors
///
/// As [`nuclear_attraction_matrix`].
pub fn nuclear_field_matrices(
    potential: &GeneratedSccPotential,
    nucleus: [f64; 3],
) -> Result<[Matrix; 3]> {
    let shells = coulomb_basis_from_potential(potential)?;
    coulomb_nuclear_field_matrices(&shells, nucleus)
}

/// `⟨μ| ∂_α∂_β(1/r_N) |ν⟩` (the field gradient, delta term included) in the
/// state's AO basis — a forwarder to
/// [`crate::formula::coulomb::field_gradient_matrices`].
///
/// Its SIGN is the one this module's decomposition settles: the trace is
/// `−4π χ_μ(R_N)χ_ν(R_N)`, gated as the AO Laplace identity in
/// `tests/coulomb_integrals.rs`.
///
/// # Errors
///
/// As [`nuclear_attraction_matrix`].
pub fn nuclear_field_gradient_matrices(
    potential: &GeneratedSccPotential,
    nucleus: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let shells = coulomb_basis_from_potential(potential)?;
    field_gradient_matrices(&shells, nucleus)
}

/// The two moment operators of one nucleus the shielding contracts.
struct NuclearMomentOperators {
    /// `PSO_β = ⟨μ|(r_N × ∇)_β / r_N³|ν⟩`, real ANTISYMMETRIC.
    pso: [Matrix; 3],
    /// `DSO^mid_αβ`, real SYMMETRIC, `[α = field][β = moment]`.
    dso_mid: [[Matrix; 3]; 3],
}

impl NuclearMomentOperators {
    fn build(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<Self> {
        Ok(Self {
            pso: pso_matrices(shells, nucleus)?,
            dso_mid: dso_pair_midpoint_matrices(shells, nucleus)?,
        })
    }
}

/// `Σ_μν X_μν Y_μν`.
fn frobenius(x: &Matrix, y: &Matrix) -> Result<f64> {
    x.trace_product(y)
}

/// `Σ_μν X_μν Y_μν Z_μν` (the Hadamard-weighted contraction of the GIAO cross
/// term).
fn frobenius_weighted(x: &Matrix, weight: &Matrix, y: &Matrix) -> Result<f64> {
    if x.nrows() != weight.nrows()
        || x.ncols() != weight.ncols()
        || x.nrows() != y.nrows()
        || x.ncols() != y.ncols()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "shielding GIAO cross term".to_string(),
            expected: format!("{}x{}", x.nrows(), x.ncols()),
            actual: format!(
                "{}x{} and {}x{}",
                weight.nrows(),
                weight.ncols(),
                y.nrows(),
                y.ncols()
            ),
        });
    }
    let mut acc = 0.0;
    for r in 0..x.nrows() {
        for c in 0..x.ncols() {
            acc += x[(r, c)] * weight[(r, c)] * y[(r, c)];
        }
    }
    Ok(acc)
}

/// The periodic-input deferral every shielding entry point shares.
///
/// `pub(crate)` so the CLI can front it beside its other periodic cross-flag
/// refusals ([`crate::magnetic::ecd::periodic_refusal`] is the precedent):
/// a periodic input must fail BEFORE the periodic SCF it would otherwise pay
/// for first.
///
/// This is a `NotImplemented` naming converse NMR under PBC rather than a molecular-only
/// `InvalidInput` because periodic NMR shielding is specified deferred work
/// (design §8.5 converse NMR, `σ_{N,αβ} = −V ∂M_α/∂m_{N,β}`), not a category
/// error — the same upgrade the periodic hyperpolarizability got (periodic third-order response).
/// The molecular integrals underneath would otherwise happily build
/// molecular-style operators on a Γ-point periodic state and return a
/// plausible but meaningless number.
pub(crate) fn periodic_nmr_deferral() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "--nmr-shielding is molecular-only; periodic NMR shielding is the converse \
                  NMR (sigma = -V dM/dm_N), which needs the design §8.4 orbital magnetization \
                  evaluator AND the mixed second-order response U^(k,m_N): see \
                  magnetic::periodic::converse_nmr_shieldings"
            .to_string(),
        stage: "converse NMR under PBC (design §8.5)".to_string(),
    }
}

/// The refusals every shielding entry point shares.
fn refuse_unsupported_shielding(state: &GeneratedScfState, model: MagneticModel) -> Result<()> {
    if state.scc_potential.molecule.cell().is_some() {
        return Err(periodic_nmr_deferral());
    }
    if model == MagneticModel::LondonPhaseInheritance {
        return Err(GxtbError::InvalidInput(
            "NMR shielding under London phase inheritance alone: g-xTB's parameterized H0 never \
             couples to a nuclear magnetic moment, so every nucleus would be unshielded \
             IDENTICALLY — a zero that is a property of the chosen model, not a shielding. The \
             nuclear moment enters only through the declared T^mag extension; request \
             MagneticModel::LondonPhasePlusTmag"
                .to_string(),
        ));
    }
    refuse_smeared_reference(&state.electronic_state, "orbital NMR shielding")
}

/// Analytic orbital NMR shielding tensors for a restricted or collinear UHF molecule
/// (design §8.3 (NMR integral families)) — see the module docs for the Hamiltonian and the
/// assembly.
///
/// `options` must be the options `state` was converged with. Three imaginary
/// CPSCF solves (the field response `U^B`, shared with the magnetizability),
/// then one contraction per nucleus.
///
/// # Errors
///
/// - [`GxtbError::NotImplemented`] (converse NMR under PBC) for a periodic state (the
///   converse NMR, not a molecular assembly), [`GxtbError::InvalidInput`]
///   for [`MagneticModel::LondonPhaseInheritance`]
///   (the moment does not couple; see `refuse_unsupported_shielding`'s
///   message) or a state without a converged density;
/// - [`GxtbError::NotImplemented`] for a finite-electronic-temperature reference.
///
/// An unconverged CPSCF is not an error: the tensors come back with
/// `converged = false`, the solver warnings and a
/// [`Provenance::Unconverged`] stamp (design §2.2).
pub fn nmr_shieldings(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
) -> Result<ShieldingResult> {
    nmr_shieldings_with_config(state, options, model, &ResponseSolverConfig::default())
}

/// [`nmr_shieldings`] with explicit solver controls.
pub fn nmr_shieldings_with_config(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    solver_config: &ResponseSolverConfig,
) -> Result<ShieldingResult> {
    refuse_unsupported_shielding(state, model)?;
    assert_imaginary_sector_is_exchange_only()?;
    let potential = &state.scc_potential;
    let shells = coulomb_basis_from_potential(potential)?;
    let reference = if let Some(scf) = &state.unrestricted_scf {
        ReferenceDensities::Unrestricted {
            alpha: &scf.alpha_density,
            beta: &scf.beta_density,
        }
    } else {
        let density = state.electronic_state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("NMR shielding needs the converged density".to_string())
        })?;
        ReferenceDensities::Restricted(density)
    };
    let density = reference.total()?;
    let operators = MagneticOperators::build(state, options, model, &reference)?;
    let mut responses: Vec<Matrix> = Vec::with_capacity(3);
    let mut warnings: Vec<String> = Vec::new();
    let mut converged = true;
    let mut worst_residual = 0.0_f64;
    let mut worst_iterations = 0usize;
    let mut record = |response: ImaginaryResponse| {
        converged &= response.converged;
        worst_residual = worst_residual.max(response.residual);
        worst_iterations = worst_iterations.max(response.iterations);
        warnings.extend(response.warnings);
        responses.push(response.density);
    };
    if state.unrestricted_scf.is_some() {
        let ucphf = unrestricted_system(state)?;
        let sector = UnrestrictedImaginarySector::new(
            state,
            &ucphf,
            operators.shell_charges.clone(),
            *solver_config,
        )?;
        for axis in 0..3 {
            let [mut alpha, beta] = sector.solve(
                [&operators.phi[0][axis], &operators.phi[1][axis]],
                Some(&operators.sigma[axis]),
                &format!("B{{{axis}}} (UHF orbital shielding)"),
            )?;
            alpha.density.add_assign(&beta.density)?;
            record(alpha);
        }
        warnings.push(
            "MODEL [sigma] collinear UHF orbital shielding at fixed spin populations. \
             The temperature-dependent spin shift requires a separate paramagnetic NMR model"
                .to_string(),
        );
    } else {
        let sector = ImaginarySector::new(state, operators.shell_charges.clone(), *solver_config)?;
        for axis in 0..3 {
            record(sector.solve(
                &operators.phi[0][axis],
                Some(&operators.sigma[axis]),
                &format!("B{{{axis}}} (shielding)"),
            )?);
        }
    }

    let inverse_c = 1.0 / SPEED_OF_LIGHT_AU;
    let diamagnetic_scale = 0.5 * inverse_c * inverse_c;
    let mut atoms = Vec::with_capacity(potential.molecule.len());
    for (atom_index, atom) in potential.molecule.atoms().iter().enumerate() {
        let moment = NuclearMomentOperators::build(&shells, atom.position)?;
        let mut diamagnetic = [[0.0_f64; 3]; 3];
        let mut cross = [[0.0_f64; 3]; 3];
        let mut paramagnetic = [[0.0_f64; 3]; 3];
        let mut sigma = [[0.0_f64; 3]; 3];
        for alpha in 0..3 {
            for beta in 0..3 {
                let d = diamagnetic_scale * frobenius(&density, &moment.dso_mid[alpha][beta])?;
                let x = inverse_c
                    * frobenius_weighted(&density, &operators.theta[alpha], &moment.pso[beta])?;
                let p = -inverse_c * frobenius(&responses[alpha], &moment.pso[beta])?;
                diamagnetic[alpha][beta] = SHIELDING_PPM_PER_AU * d;
                cross[alpha][beta] = SHIELDING_PPM_PER_AU * x;
                paramagnetic[alpha][beta] = SHIELDING_PPM_PER_AU * p;
                sigma[alpha][beta] = SHIELDING_PPM_PER_AU * (d + x + p);
            }
        }
        atoms.push(AtomShielding {
            atom_index,
            atomic_number: atom.atomic_number,
            sigma_ppm: sigma,
            breakdown: Some(ShieldingBreakdown {
                diamagnetic_ppm: diamagnetic,
                giao_cross_ppm: cross,
                paramagnetic_ppm: paramagnetic,
            }),
        });
    }

    warnings.push(format!("MODEL [sigma] {}", model.declaration()));
    warnings.push(
        "MODEL [sigma] the nuclear moment enters ONLY through the declared T^mag extension, as \
         A_N = m x r_N / r_N^3 added to A in (p + A/c)^2/2 with the pair-midpoint London phase \
         (the Hamiltonian the magnetizability and the finite-B SCF use). g-xTB has no core \
         shells, so absolute shieldings of heavy nuclei miss their core contribution \
         [experimental]"
            .to_string(),
    );
    Ok(ShieldingResult {
        atoms,
        model,
        gauge_origin: [0.0; 3],
        converged,
        warnings,
        provenance: Provenance::from_convergence(converged, worst_residual, worst_iterations),
    })
}

/// The FINITE-`B` COMPLEX-SCF ORACLE for the shielding (the §8.2 gate (iii)
/// machinery, applied to `σ`).
///
/// For a stationary finite-`B` state the moment derivative is exact
/// Hellmann–Feynman — a nuclear moment enters only the one-electron `T^mag`
/// block and does not move the basis — so
///
/// ```text
///   ∂E/∂m_β |_B = Tr[P(B) h^{(m_β)}(B)] ,
///   h^{(m_β)}(B) = Θ(B) ∘ [ −(i/c) PSO_β + (1/2c²) Σ_γ B_γ DSO^mid_γβ ] ,
/// ```
///
/// and `σ_αβ` is its central difference in `B_α`, with every `P(±h e_α)`
/// converged by [`crate::magnetic::field::magnetic_field_scf`]. `E^{(m)}(B)` is
/// ODD in `B` (`P(−B) = P(B)*`, `h(−B) = −h(B)*`), so the error is `O(h²)` and
/// a caller arbitrates with the step pair `h`, `h/2`.
///
/// It checks, end to end, everything the analytic route could get wrong
/// consistently with itself: the sign and scale of the field response `A`, the
/// GIAO cross term's phase convention, and the DSO reference point.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-positive or non-finite step, for an
/// SCF that did not converge, or for a `H(B)` with a Hermiticity defect above
/// `1e-10` (design §8.1 N3); plus the refusals of [`nmr_shieldings`].
pub fn finite_field_shielding_oracle(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    field_step: f64,
) -> Result<ShieldingResult> {
    refuse_unsupported_shielding(state, model)?;
    if !(field_step > 0.0) || !field_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-B shielding oracle needs a positive finite step, got {field_step}"
        )));
    }
    let potential = &state.scc_potential;
    let shells = coulomb_basis_from_potential(potential)?;
    let mut moments = Vec::with_capacity(potential.molecule.len());
    for atom in potential.molecule.atoms() {
        moments.push(NuclearMomentOperators::build(&shells, atom.position)?);
    }
    let mut config = MagneticFieldOptions {
        phase_model: LondonPhaseModel::PairMidpoint,
        model,
        include_zero_field_reference: false,
        ..MagneticFieldOptions::default()
    };
    // This is the orbital response at fixed spin populations.
    config.include_spin_zeeman = false;
    // The moment derivative is LINEAR in the density error (unlike the
    // energy), so the oracle's SCF is converged well past the production stop.
    config.scf.energy_tolerance = 1.0e-14;
    config.scf.residual_tolerance = 1.0e-11;
    config.scf.max_cycles = 1000;
    let inverse_c = 1.0 / SPEED_OF_LIGHT_AU;
    let diamagnetic_scale = 0.5 * inverse_c * inverse_c;

    // `E^{(m_β)}(B)` for every atom and moment axis at one field.
    let moment_derivatives = |field: [f64; 3]| -> Result<Vec<[f64; 3]>> {
        let run = magnetic_field_scf(state, options, field, &config)?;
        if !run.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the finite-B shielding oracle SCF at B = {field:?} did not converge (residual \
                 {:.3e} after {} cycles)",
                run.residual, run.cycles
            )));
        }
        if !(run.hermiticity_defect <= 1.0e-10) {
            return Err(GxtbError::InvalidInput(format!(
                "the finite-B shielding oracle Hamiltonian at B = {field:?} has a Hermiticity \
                 defect of {:.3e} (tolerance 1e-10)",
                run.hermiticity_defect
            )));
        }
        let phase = LondonPhase::new(potential, field, LondonPhaseModel::PairMidpoint)?;
        let n = run.density.nrows();
        let mut out = Vec::with_capacity(moments.len());
        for moment in &moments {
            let mut values = [0.0_f64; 3];
            for (beta, value) in values.iter_mut().enumerate() {
                let mut core = ComplexMatrix::zeros(n, n);
                core.im = moment.pso[beta].scaled(-inverse_c);
                for (gamma, &b) in field.iter().enumerate() {
                    if b != 0.0 {
                        core.re.add_scaled_assign(
                            &moment.dso_mid[gamma][beta],
                            diamagnetic_scale * b,
                        )?;
                    }
                }
                let operator = phase.apply_complex(&core);
                // Tr(P h) = Σ_μν Re(P_μν · conj h_μν) for Hermitian P and h —
                // the pairing every finite-B energy of the track uses.
                let mut acc = 0.0;
                for r in 0..n {
                    for c in 0..n {
                        acc += run.density.re[(r, c)] * operator.re[(r, c)]
                            + run.density.im[(r, c)] * operator.im[(r, c)];
                    }
                }
                *value = acc;
            }
            out.push(values);
        }
        Ok(out)
    };

    let mut sigma = vec![[[0.0_f64; 3]; 3]; moments.len()];
    for alpha in 0..3 {
        let mut plus = [0.0; 3];
        let mut minus = [0.0; 3];
        plus[alpha] = field_step;
        minus[alpha] = -field_step;
        let up = moment_derivatives(plus)?;
        let down = moment_derivatives(minus)?;
        for (atom, tensor) in sigma.iter_mut().enumerate() {
            for beta in 0..3 {
                tensor[alpha][beta] =
                    SHIELDING_PPM_PER_AU * (up[atom][beta] - down[atom][beta]) / (2.0 * field_step);
            }
        }
    }
    let atoms = potential
        .molecule
        .atoms()
        .iter()
        .enumerate()
        .map(|(atom_index, atom)| AtomShielding {
            atom_index,
            atomic_number: atom.atomic_number,
            sigma_ppm: sigma[atom_index],
            // The oracle differentiates the TOTAL moment derivative; it has no
            // split, and zeros here would be a fabricated one.
            breakdown: None,
        })
        .collect();
    Ok(ShieldingResult {
        atoms,
        model,
        gauge_origin: [0.0; 3],
        converged: true,
        warnings: vec![format!("MODEL [sigma oracle] {}", model.declaration())],
        provenance: Provenance::FiniteDifference { step: field_step },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The point-multipole part is EXACTLY traceless, everywhere off the
    /// nucleus. This is half of the sign argument: it is why the delta term
    /// must carry the whole `−4π`.
    #[test]
    fn the_point_field_gradient_is_traceless() {
        for r in [
            [1.0, 0.0, 0.0],
            [0.3, -1.7, 2.4],
            [1.0e-3, 1.0e-3, 1.0e-3],
            [-5.0, 0.25, 0.0],
        ] {
            let g = inverse_distance_hessian(r).expect("r != 0");
            let trace = g[0][0] + g[1][1] + g[2][2];
            let scale = g
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            // Threshold: 1e-14 RELATIVE to the largest element — the trace is
            // an exact algebraic cancellation, so anything above f64 rounding
            // means the formula is wrong.
            assert!(
                trace.abs() / scale <= 1.0e-14,
                "r = {r:?}: trace {trace:e} (scale {scale:e})"
            );
        }
    }

    /// The point form is really the second derivative of `1/r`: a central
    /// finite difference of `1/|r|` reproduces it. This is what stops a
    /// transcription slip (a `3` for a `5`, a swapped index) from hiding
    /// behind the tracelessness test, which several wrong formulas also pass.
    #[test]
    fn the_point_field_gradient_matches_a_finite_difference_of_one_over_r() {
        let base = [0.7, -1.1, 0.4];
        let h = 1.0e-4;
        let inverse = |p: [f64; 3]| 1.0 / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let analytic = inverse_distance_hessian(base).expect("r != 0");
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                let mut pp = base;
                let mut pm = base;
                let mut mp = base;
                let mut mm = base;
                pp[a] += h;
                pp[b] += h;
                pm[a] += h;
                pm[b] -= h;
                mp[a] -= h;
                mp[b] += h;
                mm[a] -= h;
                mm[b] -= h;
                let fd = (inverse(pp) - inverse(pm) - inverse(mp) + inverse(mm)) / (4.0 * h * h);
                worst = worst.max((fd - analytic[a][b]).abs());
            }
        }
        // Threshold: 1e-6 absolute — central-difference truncation at
        // h = 1e-4 on a quantity of order 1 (measured well inside).
        assert!(worst <= 1.0e-6, "worst |FD - analytic| = {worst:e}");
    }

    /// THE identity: the trace of the full second derivative is `−4π` times
    /// the contact density (Laplace), and the traceless spin-dipole operator
    /// built with `+4π/3` is then EXACTLY traceless — delta included.
    ///
    /// The second half of the test is the falsifier: flipping the sign of the
    /// contact weight gives `−8π·contact`, i.e. a "traceless" SD operator
    /// that carries a spurious Fermi-contact admixture. That is the mistake
    /// design §8.3 is about, and it is caught here without any two-electron
    /// machinery.
    #[test]
    fn the_laplace_identity_fixes_the_spin_dipole_sign() {
        let r = [0.9, 0.2, -1.4];
        let contact = 0.375;
        let point = inverse_distance_hessian(r).expect("r != 0");
        let full = full_second_derivative(point, contact);
        let scale = LAPLACE_DELTA_COEFFICIENT.abs() * contact;

        // (1) The Laplace identity, as an equation between numbers.
        let laplacian = inverse_distance_laplacian(full);
        let expected = LAPLACE_DELTA_COEFFICIENT * contact;
        assert!(
            (laplacian - expected).abs() / scale <= 1.0e-14,
            "Laplace identity: {laplacian:e} vs {expected:e}"
        );

        // (2) The SD operator built with +4 pi/3 is EXACTLY traceless (delta
        //     included) and reproduces the point form — the round trip.
        let sd = traceless_spin_dipole_operator(full, contact);
        let sd_trace = inverse_distance_laplacian(sd);
        assert!(
            sd_trace.abs() / scale <= 1.0e-14,
            "the spin-dipole operator is not traceless: {sd_trace:e}"
        );
        let mut round_trip = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                round_trip = round_trip.max((sd[a][b] - point[a][b]).abs());
            }
        }
        assert!(
            round_trip / scale <= 1.0e-14,
            "SD did not return the point form off the nucleus ({round_trip:e})"
        );

        // (3) Falsifier: the opposite contact sign leaves -8 pi * contact.
        let mut wrong = full;
        for a in 0..3 {
            wrong[a][a] -= SPIN_DIPOLE_CONTACT_WEIGHT * contact;
        }
        let wrong_trace = inverse_distance_laplacian(wrong);
        assert!(
            (wrong_trace - 2.0 * LAPLACE_DELTA_COEFFICIENT * contact).abs() / scale <= 1.0e-14,
            "the falsifier did not reproduce -8 pi * contact ({wrong_trace:e})"
        );
        println!(
            "SD sign gate: traceless with +4pi/3 (residual {:.2e}); the flipped sign leaves \
             {:.4} = -8 pi * contact",
            sd_trace.abs(),
            wrong_trace
        );
    }

    /// `r = 0` is a statement about the caller's input, so it is
    /// `InvalidInput` — NOT a roadmap deferral (design §15(h2)).
    #[test]
    fn the_point_form_refuses_the_origin_as_invalid_input() {
        let error = inverse_distance_hessian([0.0; 3]).unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }

    /// The two named constants are consistent with each other and with the
    /// identity they encode.
    #[test]
    fn the_laplace_constants_are_consistent() {
        assert!((LAPLACE_DELTA_COEFFICIENT + 4.0 * std::f64::consts::PI).abs() < 1.0e-15);
        assert!(
            (3.0 * SPIN_DIPOLE_CONTACT_WEIGHT + LAPLACE_DELTA_COEFFICIENT).abs() < 1.0e-15,
            "the contact weight must cancel the Laplace delta exactly"
        );
    }

    // -----------------------------------------------------------------------
    // NMR shielding gates
    // -----------------------------------------------------------------------

    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    const ANGSTROM: f64 = 1.889_726_125_453_5;

    /// A converged closed-shell state with TIGHTENED SCF thresholds: `σ` is
    /// linear in the reference density, so a 1e-7 density residual would put
    /// a floor under every 1e-8 gate below.
    fn converged(molecule: &Molecule) -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        (state, options)
    }

    fn water_molecule() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// Solver controls for the identity gates: the 2n+1 route is linear in the
    /// CPSCF residual, so it is converged two decades past the design §2.2
    /// default before two routes are compared at 1e-8.
    fn tight_solver() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    fn tensor_scale(t: &[[f64; 3]; 3]) -> f64 {
        t.iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    fn max_tensor_difference(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..3 {
            for c in 0..3 {
                worst = worst.max((a[r][c] - b[r][c]).abs());
            }
        }
        worst
    }

    fn format_tensor(t: &[[f64; 3]; 3]) -> String {
        t.iter()
            .map(|row| format!("[{:+.6e} {:+.6e} {:+.6e}]", row[0], row[1], row[2]))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The ONE-CENTRE closed form (Lamb): for a single centre every pair phase
    /// vanishes (`R_μ × R_ν = 0`), `L` does not connect the occupied `s` shell
    /// to anything, so the cross and response terms are identically zero and
    ///
    /// ```text
    ///   Tr σ / 3 = (1/2c²)(1/3) Σ_α ⟨(r² − r_α²)/r³⟩ = (α²/3) ⟨1/r⟩ ,
    /// ```
    ///
    /// with `⟨1/r⟩ = Tr[P₀ ⟨μ|1/r_N|ν⟩]` summed over the electrons. It is an
    /// exact identity between contracted integrals of one family — a check on
    /// the NORMALIZATION of the diamagnetic operator (`1/2c²`) and of the
    /// pair-midpoint DSO reference, the pieces a two-centre gate could get
    /// consistently wrong. Helium is the closed-shell one-centre system (a
    /// hydrogen atom is a doublet, refused by name here).
    #[test]
    fn the_one_centre_shielding_is_the_lamb_closed_form() {
        let helium = Molecule::new(
            vec![Atom {
                atomic_number: 2,
                position: [0.3, -0.2, 0.1],
            }],
            0,
        )
        .expect("He");
        let (state, options) = converged(&helium);
        let result = nmr_shieldings_with_config(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            &tight_solver(),
        )
        .expect("sigma(He)");
        assert!(result.converged, "the He field response did not converge");
        let atom = &result.atoms[0];
        let density = state.electronic_state.density.as_ref().expect("density");
        let attraction =
            nuclear_attraction_matrix(&state.scc_potential, helium.atoms()[0].position)
                .expect("<1/r>");
        let inverse_r = density.trace_product(&attraction).expect("contraction");
        let closed_form =
            SHIELDING_PPM_PER_AU * inverse_r / (3.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
        let isotropic = atom.isotropic_ppm();
        let relative = (isotropic - closed_form).abs() / closed_form.abs();
        let breakdown = atom.breakdown.as_ref().expect("analytic breakdown");
        let cross = tensor_scale(&breakdown.giao_cross_ppm);
        let para = tensor_scale(&breakdown.paramagnetic_ppm);
        let mut off_diagonal = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                if a != b {
                    off_diagonal = off_diagonal.max(atom.sigma_ppm[a][b].abs());
                }
            }
        }
        println!(
            "GATE one-centre: He sigma = {} ppm | isotropic {isotropic:.12} ppm vs \
             (alpha^2/3)<1/r> = {closed_form:.12} ppm (<1/r> = {inverse_r:.9} bohr^-1), relative \
             {relative:.3e}; |cross| {cross:.3e}, |paramagnetic| {para:.3e}, |off-diagonal| \
             {off_diagonal:.3e} ppm",
            format_tensor(&atom.sigma_ppm)
        );
        assert!(inverse_r > 1.0, "an implausible He <1/r> = {inverse_r}");
        // Threshold: 1e-12 relative. Both sides are closed forms of the same
        // contracted integrals; only f64 rounding separates them.
        assert!(
            relative <= 1.0e-12,
            "the one-centre shielding misses (alpha^2/3)<1/r> by {relative:e}"
        );
        // Exactly zero pieces: the pair phase vanishes identically and the
        // field response of an s-occupied atom does not couple. Threshold
        // 1e-12 of the isotropic value.
        assert!(
            cross <= 1.0e-12 * closed_form && para <= 1.0e-12 * closed_form,
            "one centre must have no GIAO cross ({cross:e}) or response ({para:e}) term"
        );
        // A spherical density makes the tensor isotropic.
        assert!(
            off_diagonal <= 1.0e-10 * closed_form,
            "the He shielding tensor is not isotropic ({off_diagonal:e} ppm off-diagonal)"
        );
    }

    /// The INTERCHANGE route — the same `σ` from the NUCLEAR-MOMENT responses
    /// `U^{m_β}` instead of the field response `U^B` (design §8.3):
    ///
    /// ```text
    ///   σ_αβ = Tr[P₀h^{(B_α m_β)}] + Tr[F^{(B_α)}|_P P^{(m_β)}] − Tr[W^{(m_β)} S^{(B_α)}] .
    /// ```
    ///
    /// Derived from `dE/dB_α = E^{(α)}|_P − Tr(W S^{(α)})` (the Pulay identity
    /// at every `m`) differentiated in `m`: `S` does not depend on the moment,
    /// so the only response is `P^{(m)} = iA^m` and, through the closed-shell
    /// identity `W = ½ P F P`,
    ///
    /// ```text
    ///   W^{(m)} = i ω,   ω = ½ (A^m F P + P Φ^m_tot P + P F A^m) .
    /// ```
    ///
    /// Route 1 never touches `Φ^{(B)}`, the phased metric `Σ^{(B)}` or `W`;
    /// this route never touches `U^B`. Agreement is therefore a statement about
    /// all of them at once (the design notes: ≤1e-8). Measured on water:
    /// worst relative 8.4e-13 (O), 3.9e-13 (H); PSO antisymmetry 1.5e-15,
    /// `DSO^mid` symmetry 6.3e-16.
    #[test]
    fn the_shielding_interchange_route_through_the_moment_response_agrees() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let (state, options) = converged(&water_molecule());
        let solver = tight_solver();
        let route1 =
            nmr_shieldings_with_config(&state, &options, model, &solver).expect("sigma (U^B)");
        assert!(route1.converged, "the field response did not converge");

        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let fock = state.electronic_state.fock.as_ref().expect("Fock").clone();
        let operators = MagneticOperators::build(
            &state,
            &options,
            model,
            &ReferenceDensities::Restricted(&density),
        )
        .expect("B operators");
        let sector =
            ImaginarySector::new(&state, operators.shell_charges.clone(), solver).expect("sector");
        let shells = coulomb_basis_from_potential(&state.scc_potential).expect("basis");
        let inverse_c = 1.0 / SPEED_OF_LIGHT_AU;
        let mut worst_relative = 0.0_f64;
        let mut worst_pso_antisymmetry = 0.0_f64;
        let mut worst_dso_symmetry = 0.0_f64;
        for (atom_index, atom) in state.scc_potential.molecule.atoms().iter().enumerate() {
            let moment = NuclearMomentOperators::build(&shells, atom.position).expect("moments");
            let mut sigma = [[0.0_f64; 3]; 3];
            for beta in 0..3 {
                worst_pso_antisymmetry = worst_pso_antisymmetry.max(
                    crate::formula::coulomb::antisymmetry_defect(&moment.pso[beta])
                        / moment.pso[beta].max_abs(),
                );
                let phi_moment = moment.pso[beta].scaled(-inverse_c);
                let response = sector
                    .solve(&phi_moment, None, &format!("m{{{atom_index},{beta}}}"))
                    .expect("moment response");
                assert!(response.converged, "moment response {atom_index}/{beta}");
                let a = &response.density;
                let mut total_fock = phi_moment.clone();
                total_fock
                    .add_assign(&sector.kernel(a).expect("K_anti[A^m]"))
                    .expect("Phi_tot");
                let mut omega = a.mul(&fock).expect("AF").mul(&density).expect("AFP");
                omega
                    .add_assign(
                        &density
                            .mul(&total_fock)
                            .expect("P Phi")
                            .mul(&density)
                            .expect("P Phi P"),
                    )
                    .expect("sum");
                omega
                    .add_assign(&density.mul(&fock).expect("PF").mul(a).expect("PFA"))
                    .expect("sum");
                let omega = omega.scaled(0.5);
                for alpha in 0..3 {
                    worst_dso_symmetry = worst_dso_symmetry.max(
                        crate::formula::coulomb::hermiticity_defect(&moment.dso_mid[alpha][beta])
                            / moment.dso_mid[alpha][beta].max_abs(),
                    );
                    let frozen = 0.5
                        * inverse_c
                        * inverse_c
                        * frobenius(&density, &moment.dso_mid[alpha][beta]).expect("DSO")
                        + inverse_c
                            * frobenius_weighted(
                                &density,
                                &operators.theta[alpha],
                                &moment.pso[beta],
                            )
                            .expect("cross");
                    let explicit = frobenius(&operators.phi[0][alpha], a).expect("Phi A");
                    let pulay = frobenius(&omega, &operators.sigma[alpha]).expect("omega Sigma");
                    sigma[alpha][beta] = SHIELDING_PPM_PER_AU * (frozen + explicit - pulay);
                }
            }
            let reference = &route1.atoms[atom_index].sigma_ppm;
            let relative = max_tensor_difference(reference, &sigma) / tensor_scale(reference);
            worst_relative = worst_relative.max(relative);
            println!(
                "GATE interchange: atom {atom_index} (Z = {}) sigma(U^B) = {} | sigma(U^m) = {} \
                 | relative {relative:.3e}",
                atom.atomic_number,
                format_tensor(reference),
                format_tensor(&sigma)
            );
        }
        println!(
            "GATE interchange: worst relative {worst_relative:.3e}; PSO antisymmetry defect \
             {worst_pso_antisymmetry:.3e}, DSO^mid symmetry defect {worst_dso_symmetry:.3e} \
             (relative to the block)"
        );
        // Measured structure, never imposed: PSO anti-Hermitian, DSO^mid
        // symmetric (the midpoint is symmetric in the pair). 1e-12 relative.
        assert!(
            worst_pso_antisymmetry <= 1.0e-12,
            "PSO is not antisymmetric"
        );
        assert!(worst_dso_symmetry <= 1.0e-12, "DSO^mid is not symmetric");
        // design §8.3: the interchange route ≤1e-8.
        assert!(
            worst_relative <= 1.0e-8,
            "the interchange route disagrees with the 2n+1 route by {worst_relative:e}"
        );
    }

    /// A periodic cell is a TYPED converse-NMR deferral (converse NMR under PBC), never a
    /// plausible number: the molecular operators below would happily build on
    /// a Γ-point periodic state, so the guard lives at the entry, and the
    /// CLI fronts the same error before any SCF is paid for.
    #[test]
    fn a_periodic_cell_is_a_typed_converse_nmr_deferral() {
        let cell =
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell");
        let molecule = water_molecule().with_cell(cell);
        let (state, options) = converged(&molecule);
        let error = nmr_shieldings_with_config(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            &tight_solver(),
        )
        .expect_err("a periodic cell must refuse, not return shieldings");
        let crate::GxtbError::NotImplemented { stage, feature } = &error else {
            panic!("expected a typed deferral, got {error:?}");
        };
        assert!(
            stage.starts_with("converse NMR under PBC "),
            "unexpected stage {stage:?}"
        );
        assert!(
            feature.contains("converse"),
            "the refusal must name the converse NMR: {feature}"
        );
        // The oracle shares the entry guard.
        let oracle_error = finite_field_shielding_oracle(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            1.0e-3,
        )
        .expect_err("the oracle must refuse a periodic cell too");
        assert!(
            matches!(oracle_error, crate::GxtbError::NotImplemented { .. }),
            "oracle refusal is not a typed deferral: {oracle_error:?}"
        );
    }

    /// design §8.1 N1 for `σ`: translating the molecule acts on every phased
    /// block as a diagonal gauge, the moment operators move with the nuclei,
    /// so every shielding tensor is INVARIANT (≤1e-8 relative). Non-vacuous:
    /// the pair phase table itself moves, and so does the GIAO cross term.
    /// Measured on water: worst relative change 1.0e-13 while the
    /// cross term alone moves by 1.0e-2 of `|σ|`.
    #[test]
    fn shielding_is_invariant_under_a_rigid_translation() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let reference = water_molecule();
        let (state, options) = converged(&reference);
        let solver = tight_solver();
        let base = nmr_shieldings_with_config(&state, &options, model, &solver).expect("sigma");
        let displacement = [0.37, -1.21, 0.83];
        let translated = Molecule::new(
            reference
                .atoms()
                .iter()
                .map(|atom| Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        atom.position[0] + displacement[0],
                        atom.position[1] + displacement[1],
                        atom.position[2] + displacement[2],
                    ],
                })
                .collect(),
            0,
        )
        .expect("translated water");
        let (moved_state, moved_options) = converged(&translated);
        let moved = nmr_shieldings_with_config(&moved_state, &moved_options, model, &solver)
            .expect("moved");
        let mut worst = 0.0_f64;
        let mut cross_moves = 0.0_f64;
        for (a, b) in base.atoms.iter().zip(moved.atoms.iter()) {
            let relative =
                max_tensor_difference(&a.sigma_ppm, &b.sigma_ppm) / tensor_scale(&a.sigma_ppm);
            worst = worst.max(relative);
            let (ba, bb) = (
                a.breakdown.as_ref().expect("breakdown"),
                b.breakdown.as_ref().expect("breakdown"),
            );
            cross_moves = cross_moves.max(
                max_tensor_difference(&ba.giao_cross_ppm, &bb.giao_cross_ppm)
                    / tensor_scale(&a.sigma_ppm),
            );
            println!(
                "GATE N1: atom {} sigma_iso {:.6} ppm -> {:.6} ppm, relative tensor change \
                 {relative:.3e}",
                a.atom_index,
                a.isotropic_ppm(),
                b.isotropic_ppm()
            );
        }
        println!(
            "GATE N1: worst relative change {worst:.3e}; the GIAO cross term alone moves by \
             {cross_moves:.3e} of |sigma| (non-vacuity)"
        );
        assert!(
            cross_moves > 1.0e-4,
            "the translation barely moves the gauge-dependent pieces ({cross_moves:e}); the \
             invariance gate would be vacuous"
        );
        assert!(
            worst <= 1.0e-8,
            "sigma is not invariant under a rigid translation: {worst:e}"
        );
    }

    /// The finite-`B` complex-SCF ORACLE against the analytic shielding, with a
    /// step scan and a Richardson arbitration (the same shape as the `χ`
    /// oracle gate).
    ///
    /// Measured on water, worst atom, `|analytic − oracle|/|σ|`:
    ///
    /// ```text
    ///   h = 1e-2: 2.5e-7   h = 5e-2: 5.2e-8   h = 1e-1: 2.1e-7
    ///   h = 2e-1: 8.2e-7   h = 4e-1: 3.3e-6
    ///   Richardson (4e-1, 2e-1): ratio 4.0003, extrapolated residual 1.6e-8
    /// ```
    ///
    /// Below `h ≈ 5e-2` the error GROWS as `h` shrinks (the SCF's residual
    /// divided by `h`); above it the error grows as `h²` (the genuine
    /// truncation), which is where the ratio is taken. The extrapolation gate
    /// is set at `1e-6`, 60× above the measured residual, which is the
    /// round-off floor of the scan (`5e-8` at its best step) plus margin —
    /// not a tolerance on the truncation, which the ratio window arbitrates.
    #[test]
    fn the_analytic_shielding_matches_the_finite_field_oracle() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let (state, options) = converged(&water_molecule());
        let analytic =
            nmr_shieldings_with_config(&state, &options, model, &tight_solver()).expect("sigma");
        let steps = [1.0e-2_f64, 5.0e-2, 1.0e-1, 2.0e-1, 4.0e-1];
        let mut oracles = Vec::with_capacity(steps.len());
        let relative_error = |oracle: &ShieldingResult| -> f64 {
            analytic
                .atoms
                .iter()
                .zip(oracle.atoms.iter())
                .map(|(a, o)| {
                    max_tensor_difference(&a.sigma_ppm, &o.sigma_ppm) / tensor_scale(&a.sigma_ppm)
                })
                .fold(0.0_f64, f64::max)
        };
        let mut scan = String::new();
        for step in steps {
            let oracle =
                finite_field_shielding_oracle(&state, &options, model, step).expect("oracle");
            scan.push_str(&format!(
                "h = {step:.1e}: rel {:.3e}; ",
                relative_error(&oracle)
            ));
            oracles.push(oracle);
        }
        println!("GATE oracle: step scan (|analytic - oracle| / |sigma|, worst atom) — {scan}");
        for atom in &analytic.atoms {
            println!(
                "GATE oracle: atom {} analytic sigma = {} ppm",
                atom.atom_index,
                format_tensor(&atom.sigma_ppm)
            );
        }
        let coarse = relative_error(&oracles[4]);
        let fine = relative_error(&oracles[3]);
        let ratio = coarse / fine.max(f64::MIN_POSITIVE);
        let mut extrapolated_error = 0.0_f64;
        for (atom_index, a) in analytic.atoms.iter().enumerate() {
            let mut rich = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    rich[r][c] = (4.0 * oracles[3].atoms[atom_index].sigma_ppm[r][c]
                        - oracles[4].atoms[atom_index].sigma_ppm[r][c])
                        / 3.0;
                }
            }
            extrapolated_error = extrapolated_error
                .max(max_tensor_difference(&a.sigma_ppm, &rich) / tensor_scale(&a.sigma_ppm));
        }
        println!(
            "GATE oracle: Richardson errors {coarse:.3e} (h = 4e-1) / {fine:.3e} (h = 2e-1), \
             ratio {ratio:.4}; extrapolated residual {extrapolated_error:.3e}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the oracle does not converge to the analytic sigma at the O(h^2) rate: ratio {ratio}"
        );
        assert!(
            coarse > 10.0 * relative_error(&oracles[1]),
            "the arbitration step is not truncation-dominated ({coarse:e} vs a floor of {:e})",
            relative_error(&oracles[1])
        );
        assert!(
            extrapolated_error <= 1.0e-6,
            "the Richardson-extrapolated oracle differs from the analytic sigma by \
             {extrapolated_error:e}"
        );
    }

    /// Every shielding refusal is named: finite electronic temperature,
    /// the phase-inheritance-only model, and a non-positive oracle step.
    #[test]
    fn the_refused_shielding_routes_are_named() {
        let (mut state, options) = converged(&water_molecule());
        let error =
            nmr_shieldings(&state, &options, MagneticModel::LondonPhaseInheritance).unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(ref message) if message.contains("T^mag")),
            "{error:?}"
        );
        let error = finite_field_shielding_oracle(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");

        state.electronic_state.electronic_kt = Some(0.01);
        let model = MagneticModel::LondonPhasePlusTmag;
        for error in [
            nmr_shieldings(&state, &options, model).unwrap_err(),
            finite_field_shielding_oracle(&state, &options, model, 0.1).unwrap_err(),
        ] {
            assert!(
                matches!(error, GxtbError::NotImplemented { ref stage, .. }
                    if stage.contains("fractional occupation")),
                "{error:?}"
            );
        }
    }

    /// Tetrahedral unit vectors.
    fn tetrahedral_directions() -> [[f64; 3]; 4] {
        let s = 1.0 / 3.0_f64.sqrt();
        [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]]
    }

    fn methane() -> Molecule {
        let r = 1.087 * ANGSTROM;
        let mut atoms = vec![Atom {
            atomic_number: 6,
            position: [0.0; 3],
        }];
        for d in tetrahedral_directions() {
            atoms.push(Atom {
                atomic_number: 1,
                position: [r * d[0], r * d[1], r * d[2]],
            });
        }
        Molecule::new(atoms, 0).expect("CH4")
    }

    fn ethylene() -> Molecule {
        let cc = 1.339 * ANGSTROM;
        let ch = 1.087 * ANGSTROM;
        let half_angle = (117.4_f64 / 2.0).to_radians();
        let mut atoms = Vec::new();
        for sign in [1.0_f64, -1.0] {
            let cx = sign * cc / 2.0;
            atoms.push(Atom {
                atomic_number: 6,
                position: [cx, 0.0, 0.0],
            });
            for side in [1.0_f64, -1.0] {
                atoms.push(Atom {
                    atomic_number: 1,
                    position: [
                        cx + sign * ch * half_angle.cos(),
                        side * ch * half_angle.sin(),
                        0.0,
                    ],
                });
            }
        }
        Molecule::new(atoms, 0).expect("C2H4")
    }

    /// Tetramethylsilane: Si at the origin, four staggered methyls.
    fn tetramethylsilane() -> Molecule {
        let si_c = 1.875 * ANGSTROM;
        let c_h = 1.093 * ANGSTROM;
        let mut atoms = vec![Atom {
            atomic_number: 14,
            position: [0.0; 3],
        }];
        let directions = tetrahedral_directions();
        for (index, d) in directions.iter().enumerate() {
            let carbon = [si_c * d[0], si_c * d[1], si_c * d[2]];
            atoms.push(Atom {
                atomic_number: 6,
                position: carbon,
            });
            // The carbon's own tetrahedron is the INVERSION of silicon's: with
            // the C→Si bond along −d, the three C–H bonds along −o_k make the
            // ideal 109.47° with it (−o_k·(−d) = o_k·d = −1/3) and project
            // onto the Newman plane opposite the Si–C(other) bonds — a
            // STAGGERED methyl.
            for (other_index, o) in directions.iter().enumerate() {
                if other_index == index {
                    continue;
                }
                atoms.push(Atom {
                    atomic_number: 1,
                    position: [
                        carbon[0] - c_h * o[0],
                        carbon[1] - c_h * o[1],
                        carbon[2] - c_h * o[2],
                    ],
                });
            }
        }
        Molecule::new(atoms, 0).expect("TMS")
    }

    /// `[experimental]` diagnostics, PRINTED and not gated (the track-wide
    /// honesty note): H₂'s absolute shielding against 26.3 ppm, and ¹H shifts
    /// relative to TMS against approximate literature values. Unoptimized,
    /// idealized geometries; g-xTB is not parameterized for this. What is
    /// asserted is only that every number is finite and that H₂ is shielded.
    #[test]
    fn shielding_diagnostics_h2_and_tms_relative_proton_shifts() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let proton_average = |molecule: &Molecule| -> f64 {
            let (state, options) = converged(molecule);
            let result = nmr_shieldings(&state, &options, model).expect("sigma");
            assert!(result.converged, "unconverged field response");
            let values: Vec<f64> = result
                .atoms
                .iter()
                .filter(|atom| atom.atomic_number == 1)
                .map(AtomShielding::isotropic_ppm)
                .collect();
            assert!(values.iter().all(|value| value.is_finite()));
            values.iter().sum::<f64>() / values.len() as f64
        };
        let h2 = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, -0.7005],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.7005],
                },
            ],
            0,
        )
        .expect("H2");
        let sigma_h2 = proton_average(&h2);
        println!(
            "DIAGNOSTIC [experimental] H2: sigma_iso(1H) = {sigma_h2:.3} ppm (literature 26.3 ppm; \
             ratio {:.3})",
            sigma_h2 / 26.3
        );
        assert!(sigma_h2 > 0.0, "H2 must come out shielded");

        let sigma_tms = proton_average(&tetramethylsilane());
        println!("DIAGNOSTIC [experimental] TMS: sigma_iso(1H) = {sigma_tms:.3} ppm (reference)");
        for (label, molecule, literature) in [
            ("CH4", methane(), 0.2),
            ("H2O", water_molecule(), 0.8),
            ("C2H4", ethylene(), 5.3),
            ("C6H6", crate::validation_cases::benzene(), 7.3),
        ] {
            let sigma = proton_average(&molecule);
            println!(
                "DIAGNOSTIC [experimental] {label}: sigma_iso(1H) = {sigma:.3} ppm, delta vs TMS \
                 = {:+.3} ppm (approximate gas-phase literature {literature:+.1} ppm)",
                sigma_tms - sigma
            );
        }
    }
}
