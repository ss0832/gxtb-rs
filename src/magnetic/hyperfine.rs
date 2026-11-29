// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Hyperfine coupling A tensors from the converged UHF spin density.
//!
//! # What is computed
//!
//! The ISOTROPIC (Fermi-contact) coupling for every atom `N` whose most
//! common magnetic isotope is tabulated ([`default_isotope`]):
//!
//! ```text
//! A_iso(N) = (2 μ0 / 3) · g_e μ_B · g_N μ_N · ρ_spin(R_N) / (2⟨S_z⟩)      (SI)
//! ```
//!
//! with the spin density at the nucleus evaluated from the converged spin
//! density matrix in the production q-vSZP AO basis,
//!
//! ```text
//! ρ_spin(R_N) = Σ_{μν} (Pα − Pβ)_{μν} · χ_μ(R_N) · χ_ν(R_N)   [e / bohr³].
//! ```
//!
//! The division by `2⟨S_z⟩ = N_α − N_β` is the standard EPR spin-Hamiltonian
//! convention (`H = S·A·I` with `S` the EFFECTIVE spin): it makes `A`
//! independent of which `M_S` component the SCF converged. For a doublet the
//! factor is 1.
//!
//! # Unit chain (documented because this is where a 4π silently disappears)
//!
//! Everything is computed in Hartree atomic units and converted to MHz once,
//! at the end. Substituting the a.u. values `μ0 = 4π α²` (from
//! `μ0 ε0 = 1/c²`, `ε0 = 1/4π`, `c = 1/α`), `μ_B = 1/2` (= eħ/2mₑ) and
//! `μ_N = (mₑ/m_p)/2` into the SI form above:
//!
//! ```text
//! A_iso [Eh]  = (2/3)·(4π α²) · g_e·(1/2) · g_N·(mₑ/m_p)·(1/2) · ρ / (2⟨S_z⟩)
//!             = (2π/3) · α² · g_e · g_N · (mₑ/m_p) · ρ_spin(R_N) / (2⟨S_z⟩)
//! A_iso [MHz] = A_iso [Eh] · (E_h/h in MHz)
//! ```
//!
//! Equivalently `(8π/3) · (g_e μ_B) · (g_N μ_N) · (μ0/4π) · ρ / (2⟨S_z⟩)` —
//! the familiar “(8π/3) g_e γ_N |ψ(0)|²” form with every constant written out.
//! Anchor for the whole chain (lib gate): a hydrogen 1s point-nucleus density
//! `ρ = 1/π a₀⁻³` gives `A_iso = 1422.81 MHz`, the textbook non-relativistic
//! Fermi-contact value (the experimental 1420.405751768 MHz differs by QED,
//! recoil and finite-nucleus corrections of about 0.17%).
//!
//! # How to read a hyperfine report (what `--hyperfine` / `hyperfine()` print)
//!
//! Every surface reports the same [`HyperfineResult`], and each line of it
//! answers one of four questions, so a reader never has to guess what a
//! number is:
//!
//! 1. **What quantity.** `A_iso` is the ISOTROPIC (Fermi-contact) hyperfine
//!    coupling of one nucleus, in MHz, `(8π/3)·g_e μ_B·g_N μ_N·ρ_spin(R_N) /
//!    (2⟨S_z⟩)` — the UHF spin density `ρ_α − ρ_β` evaluated AT the nucleus
//!    (this module's point evaluation), divided by `2⟨S_z⟩ = N_α − N_β`. A
//!    closed shell has `ρ_spin ≡ 0` and prints exact zeros.
//! 2. **Which isotope and nuclear g-factor.** Every element's number refers
//!    to ONE tabulated isotope, [`default_isotope`]: the most abundant
//!    magnetic isotope, except C/O/Si/S whose abundant isotope has `I = 0`,
//!    where the conventional NMR/EPR-active minor isotope (`13C`, `17O`,
//!    `29Si`, `33S`) is used. The label and `g_N = μ/(I μ_N)` (sign included)
//!    are printed NEXT TO each `A_iso` and `A_dip`, and are returned as
//!    [`AtomHyperfine::isotope`]. An element without a tabulated isotope is
//!    a typed skip (`None`), never a zero.
//! 3. **What the dipolar part is.** [`DipolarPart::Computed`] carries the
//!    traceless spin-dipole tensor `A_dip` per nucleus (MHz, same isotope
//!    and `g_N`, NMR integral families) for molecular input; [`DipolarPart::Deferred`]
//!    with its reason is what a periodic cell gets (no image-folded
//!    spin-dipole integrals exist). The report says which of the two it is.
//! 4. **How much to trust the number.** The known systematic bias is stated
//!    on the report itself and is NOT corrected: the valence-only q-vSZP
//!    basis has no cusp, its tight `s` primitives OVERSHOOT the contact
//!    density by about 1.5× (H atom: 2162 MHz vs 1420.4 MHz exact, next
//!    section), and there is no core polarization and no relativistic
//!    correction. The unit chain and the point evaluation are what the gates
//!    verify; the absolute accuracy is `[experimental]`.
//!
//! # AO values at a point
//!
//! The basis is the SAME converged production q-vSZP basis every other
//! consumer uses (rebuilt via `crate::output::molden::production_shells`):
//! contraction coefficients over NORMALIZED cartesian primitives
//! ([`crate::formula::overlap::cartesian_primitive_normalization`] is the
//! factor the production integrals multiply in), combined into metric-
//! normalized real pure-spherical AOs by
//! [`crate::formula::diatomic::cartesian_to_spherical_transform`]
//! (m ascending `-l..=l` within a shell). This module evaluates exactly that
//! composition at a point: normalized primitive values × contraction, then
//! the SAME transform matrix applied to the cartesian value vector — so the
//! point values live in exactly the AO basis the density matrix refers to.
//!
//! # Known systematic deficiencies (documented, not gated)
//!
//! - Gaussian basis functions have NO CUSP at the nucleus, so the contact
//!   density is wrong in an uncontrolled way. For a basis variationally
//!   matched to the atom that classically means an UNDERSHOOT; the q-vSZP
//!   tight-binding contraction is NOT variationally tied to the isolated
//!   atom, and the H-atom diagnostic measures the opposite: its dominant
//!   tight s primitives OVERSHOOT the exact `|ψ(0)|² = 1/π` by ~1.5×
//!   (2162 MHz vs the exact 1420.4 MHz). The point evaluation itself is
//!   verified: quadrature of these AO values reproduces the production
//!   overlap matrix, so the overshoot is the basis, not the plumbing.
//! - g-xTB is a valence method with no core polarization (no spin density
//!   from core s shells), no relativistic corrections, and it is not
//!   parameterized for magnetic properties. The gates verify identities and
//!   units; absolute accuracy is experimental.
//!
//! # Dipolar part: computed (NMR integral families)
//!
//! The anisotropic (dipolar) part
//! `A_dip(N)_ab ∝ Σ_{μν} ΔP_{μν} ⟨χ_μ| (3 r_a r_b − r² δ_ab)/r⁵ |χ_ν⟩`
//! is the spin density contracted with the TRACELESS spin-dipole operator
//! of theory §13 (`∂_a∂_b(1/r_N) + (4π/3)δ_ab δ(r_N)`, the contact term from
//! the same point values the Fermi-contact part uses), built from the
//! McMurchie–Davidson field-gradient integrals of [`crate::formula::coulomb`]
//! ([`dipolar_hyperfine_tensors`]). It is gated in `tests/coulomb_integrals.rs`:
//! traceless to 3.0e-15, exactly symmetric, rotationally covariant to
//! 2.3e-15 against a rotated-geometry SCF, and 1.5e-9 from a Becke-grid
//! quadrature of the same operator. [`hyperfine_couplings`] reports it as
//! [`DipolarPart::Computed`] for molecular input; a periodic cell keeps the
//! typed [`DipolarPart::Deferred`] (no image-folded variant of the integrals
//! exists) — never a silent zero tensor.

use crate::calculator::{ElectronicState, OrbitalSet};
use crate::error::{GxtbError, Result};
use crate::formula::diatomic::{cartesian_angular_tuples, cartesian_to_spherical_transform};
use crate::formula::overlap::cartesian_primitive_normalization;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ShellBasis};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

// ---------------------------------------------------------------------------
// Physical constants. Every value is CODATA 2022 (https://physics.nist.gov/cuu)
// unless stated otherwise; the quoted uncertainty is in the trailing digits.
// ---------------------------------------------------------------------------

/// Fine-structure constant α = 7.297 352 5643(11) × 10⁻³ (CODATA 2022).
pub(crate) const FINE_STRUCTURE_CONSTANT: f64 = 7.297_352_564_3e-3;

/// Electron g-factor MAGNITUDE |g_e| = 2.002 319 304 360 92(36) (CODATA 2022;
/// CODATA tabulates g_e as negative, the magnitude enters the coupling
/// magnitude convention used here).
const ELECTRON_G_FACTOR: f64 = 2.002_319_304_360_92;

/// Proton–electron mass ratio m_p/mₑ = 1836.152 673 426(32) (CODATA 2022).
/// Converts μ_B → μ_N in atomic units: μ_N = μ_B · (mₑ/m_p).
pub(crate) const PROTON_ELECTRON_MASS_RATIO: f64 = 1_836.152_673_426;

/// Hartree ↔ frequency: E_h/h = 6.579 683 920 4999(15) × 10¹⁵ Hz
/// (CODATA 2022 "hartree-hertz relationship"), expressed in MHz.
pub(crate) const HARTREE_TO_MHZ: f64 = 6.579_683_920_499_9e9;

/// The full Fermi-contact prefactor in the a.u. form derived in the module
/// docs: `A_iso [MHz] = FC_PREFACTOR · g_N · ρ_spin [a.u.] / (2⟨S_z⟩)`.
fn fermi_contact_prefactor_mhz() -> f64 {
    (2.0 * std::f64::consts::PI / 3.0)
        * FINE_STRUCTURE_CONSTANT
        * FINE_STRUCTURE_CONSTANT
        * ELECTRON_G_FACTOR
        / PROTON_ELECTRON_MASS_RATIO
        * HARTREE_TO_MHZ
}

// ---------------------------------------------------------------------------
// Nuclear g-factors
// ---------------------------------------------------------------------------

/// One tabulated magnetic isotope: mass-number label and nuclear g-factor
/// `g_N = μ/(I·μ_N)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Isotope {
    /// Conventional isotope label, e.g. `"1H"`, `"13C"`.
    pub label: &'static str,
    /// Nuclear g-factor (dimensionless, sign included).
    pub g_factor: f64,
}

/// The conventional EPR reporting isotope for element `z`, or `None` when no
/// magnetic isotope is tabulated (the caller then reports a typed skip, never
/// a silent zero).
///
/// g-factors are `g = μ/(I·μ_N)` with magnetic moments from N. J. Stone,
/// "Table of Recommended Nuclear Magnetic Dipole Moments", IAEA
/// INDC(NDS)-0794 (2019) — except ¹H, which is the CODATA 2022 proton
/// g-factor directly. For elements whose most abundant isotope has I = 0
/// (C, O, Si, S) the tabulated entry is the conventional NMR/EPR-active minor
/// isotope; for the others it is the most abundant isotope.
pub fn default_isotope(atomic_number: u8) -> Option<Isotope> {
    // label,  g_N       source moment (μ/μ_N, I)
    let (label, g_factor) = match atomic_number {
        // CODATA 2022 proton g-factor g_p = 5.585 694 6893(16).
        1 => ("1H", 5.585_694_689_3),
        // μ(7Li)  = +3.256427(2),   I = 3/2  → g = +2.170951
        3 => ("7Li", 2.170_951),
        // μ(11B)  = +2.688649(5),   I = 3/2  → g = +1.792433
        5 => ("11B", 1.792_433),
        // μ(13C)  = +0.702412(1),   I = 1/2  → g = +1.404824
        6 => ("13C", 1.404_824),
        // μ(14N)  = +0.4037610(6),  I = 1    → g = +0.403761
        7 => ("14N", 0.403_761),
        // μ(17O)  = −1.893790(9),   I = 5/2  → g = −0.757516
        8 => ("17O", -0.757_516),
        // μ(19F)  = +2.628868(8),   I = 1/2  → g = +5.257736
        9 => ("19F", 5.257_736),
        // μ(23Na) = +2.217522(2),   I = 3/2  → g = +1.478348
        11 => ("23Na", 1.478_348),
        // μ(27Al) = +3.641507(2),   I = 5/2  → g = +1.456603
        13 => ("27Al", 1.456_603),
        // μ(29Si) = −0.555290(3),   I = 1/2  → g = −1.110580
        14 => ("29Si", -1.110_580),
        // μ(31P)  = +1.131600(3),   I = 1/2  → g = +2.263200
        15 => ("31P", 2.263_200),
        // μ(33S)  = +0.6438212(14), I = 3/2  → g = +0.429214
        16 => ("33S", 0.429_214),
        // μ(35Cl) = +0.8218743(4),  I = 3/2  → g = +0.547916
        17 => ("35Cl", 0.547_916),
        _ => return None,
    };
    Some(Isotope { label, g_factor })
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// The anisotropic (dipolar) part of the A tensor.
///
/// Two states, and every surface says which one it is reporting: `Computed`
/// (molecular input, since NMR integral families — the traceless spin-dipole tensor per
/// nucleus) or `Deferred` with the reason (periodic input, whose image-folded
/// spin-dipole integrals do not exist). The enum exists so that no caller can
/// mistake "not computed" for "zero".
#[derive(Clone, Debug, PartialEq)]
pub enum DipolarPart {
    /// Not computed; `reason` says why. Since NMR integral families this is only the
    /// periodic case (the spin-dipole integrals have no image-folded form).
    Deferred {
        /// Why the dipolar term is absent.
        reason: &'static str,
    },
    /// The anisotropic tensors of [`dipolar_hyperfine_tensors`], one entry
    /// per atom (isotope or not; `a_dip_mhz` is `None` without an isotope).
    Computed {
        /// Per-atom traceless spin-dipole tensors and their `A_dip` in MHz.
        tensors: Vec<AtomDipolarHyperfine>,
    },
}

/// The reason string of [`DipolarPart::Deferred`] on periodic input.
pub const DIPOLAR_PERIODIC_DEFERRED_REASON: &str = "the dipolar hyperfine tensor needs the \
     spin-dipole integrals image-folded over the lattice, which formula::coulomb does not \
     provide (NMR integral families is molecular); only the Fermi-contact part is computed for a cell";

/// Per-atom hyperfine result.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomHyperfine {
    /// Atom index in the molecule (0-based).
    pub atom_index: usize,
    /// Element.
    pub atomic_number: u8,
    /// The tabulated magnetic isotope the coupling refers to; `None` when the
    /// element has no entry in [`default_isotope`] — then `a_iso_mhz` is also
    /// `None` (typed skip, not zero).
    pub isotope: Option<Isotope>,
    /// Spin density at the nucleus, `ρ_α(R_N) − ρ_β(R_N)` in e/bohr³ (a.u.).
    /// Reported for every atom, isotope or not.
    pub spin_density: f64,
    /// Isotropic (Fermi-contact) coupling in MHz, per the module-docs
    /// convention (divided by `2⟨S_z⟩`). `None` iff `isotope` is `None`.
    pub a_iso_mhz: Option<f64>,
}

/// Hyperfine couplings for a converged state.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperfineResult {
    /// One entry per atom, in molecule order.
    pub atoms: Vec<AtomHyperfine>,
    /// `N_α − N_β = 2⟨S_z⟩` used in the per-spin normalization (0.0 for a
    /// restricted closed-shell state, where every coupling is exactly zero).
    pub two_s_z: f64,
    /// The anisotropic part — deferred in this revision (see the module docs).
    pub dipolar: DipolarPart,
}

// ---------------------------------------------------------------------------
// AO values at a point (production basis convention)
// ---------------------------------------------------------------------------

/// Contracted CARTESIAN component values of one shell at `point`:
/// `Σ_i c_i · N(α_i, tuple) · dx^lx dy^ly dz^lz · exp(−α_i |Δr|²)` for every
/// cartesian tuple of `l` in [`cartesian_angular_tuples`] order. This is the
/// pointwise value of exactly the functions the production integrals contract
/// (`primitive_overlap` multiplies the same normalization in).
fn contracted_cartesian_values(
    angular_momentum: usize,
    center: [f64; 3],
    exponents: &[f64],
    coefficients: &[f64],
    point: [f64; 3],
) -> Result<Vec<f64>> {
    if exponents.len() != coefficients.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "hyperfine AO point evaluation".to_string(),
            expected: format!("{} contraction coefficients", exponents.len()),
            actual: format!("{}", coefficients.len()),
        });
    }
    let delta = [
        point[0] - center[0],
        point[1] - center[1],
        point[2] - center[2],
    ];
    let r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let tuples = cartesian_angular_tuples(angular_momentum);
    let mut values = vec![0.0; tuples.len()];
    for (&exponent, &coefficient) in exponents.iter().zip(coefficients.iter()) {
        let radial = coefficient * (-exponent * r2).exp();
        if radial == 0.0 {
            continue;
        }
        for (value, tuple) in values.iter_mut().zip(tuples.iter()) {
            let mut polynomial = 1.0;
            for axis in 0..3 {
                for _ in 0..tuple[axis] {
                    polynomial *= delta[axis];
                }
            }
            *value += radial * cartesian_primitive_normalization(exponent, *tuple) * polynomial;
        }
    }
    Ok(values)
}

/// Apply the production metric-normalized cartesian→spherical transform to a
/// cartesian value vector: `χ_sph[m] = Σ_cart T[cart, m] · χ_cart` with the
/// column order m ascending `-l..=l` — the SAME matrix
/// [`cartesian_to_spherical_transform`] the overlap build sandwiches, so the
/// point values are in exactly the production AO convention.
fn spherical_values(angular_momentum: usize, cartesian: &[f64]) -> Result<Vec<f64>> {
    let transform = cartesian_to_spherical_transform(angular_momentum)?;
    if transform.nrows() != cartesian.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "hyperfine spherical transform".to_string(),
            expected: format!("{} cartesian components", transform.nrows()),
            actual: format!("{}", cartesian.len()),
        });
    }
    let mut spherical = vec![0.0; transform.ncols()];
    for (column, value) in spherical.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (row, &cart) in cartesian.iter().enumerate() {
            sum += transform[(row, column)] * cart;
        }
        *value = sum;
    }
    Ok(spherical)
}

/// Values of every production AO at `point`, indexed like the AO axes of the
/// overlap/density matrices (shell `ao_offset` + m ascending).
pub(crate) fn ao_values_at_point(shells: &[ShellBasis], point: [f64; 3]) -> Result<Vec<f64>> {
    let nao = shells
        .iter()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .max()
        .unwrap_or(0);
    let mut values = vec![0.0; nao];
    for shell in shells {
        let cartesian = contracted_cartesian_values(
            shell.angular_momentum,
            shell.center,
            &shell.exponents,
            &shell.coefficients,
            point,
        )?;
        let spherical = spherical_values(shell.angular_momentum, &cartesian)?;
        if spherical.len() != shell.ao_count {
            return Err(GxtbError::DimensionMismatch {
                context: "hyperfine AO shell size".to_string(),
                expected: format!("{} spherical AOs", shell.ao_count),
                actual: format!("{}", spherical.len()),
            });
        }
        values[shell.ao_offset..shell.ao_offset + shell.ao_count].copy_from_slice(&spherical);
    }
    Ok(values)
}

// ---------------------------------------------------------------------------
// Spin density at the nuclei — the two C-9 code paths
// ---------------------------------------------------------------------------

/// Operator-pipeline path: `ρ_spin(r) = Σ_{μν} ΔP_{μν} χ_μ(r) χ_ν(r)`.
fn contract_delta_density(delta: &Matrix, ao_values: &[f64]) -> Result<f64> {
    let nao = ao_values.len();
    if delta.nrows() != nao || delta.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "hyperfine spin-density contraction".to_string(),
            expected: format!("{nao} x {nao} spin density matrix"),
            actual: format!("{} x {}", delta.nrows(), delta.ncols()),
        });
    }
    let mut rho = 0.0;
    for (mu, &chi_mu) in ao_values.iter().enumerate() {
        if chi_mu == 0.0 {
            continue;
        }
        let mut row = 0.0;
        for (nu, &chi_nu) in ao_values.iter().enumerate() {
            row += delta[(mu, nu)] * chi_nu;
        }
        rho += chi_mu * row;
    }
    Ok(rho)
}

/// Direct-MO path: `Σ_p occ_p |Σ_μ C_μp χ_μ(r)|²` for one spin channel.
fn channel_density_from_orbitals(set: &OrbitalSet, ao_values: &[f64]) -> Result<f64> {
    let nao = ao_values.len();
    if set.coefficients.nrows() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "hyperfine direct-MO density".to_string(),
            expected: format!("{nao} AO coefficient rows"),
            actual: format!("{}", set.coefficients.nrows()),
        });
    }
    if set.occupations.len() != set.coefficients.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "hyperfine direct-MO occupations".to_string(),
            expected: format!("{} occupations", set.coefficients.ncols()),
            actual: format!("{}", set.occupations.len()),
        });
    }
    let mut rho = 0.0;
    for (p, &occupation) in set.occupations.iter().enumerate() {
        if occupation == 0.0 {
            continue;
        }
        let mut psi = 0.0;
        for (mu, &chi) in ao_values.iter().enumerate() {
            psi += set.coefficients[(mu, p)] * chi;
        }
        rho += occupation * psi * psi;
    }
    Ok(rho)
}

fn refuse_periodic(molecule: &Molecule) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "hyperfine couplings are molecular only (the AO point evaluation carries no \
             periodic images)"
                .to_string(),
        ));
    }
    Ok(())
}

fn production_shells(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<ShellBasis>> {
    if options.iterate_qvszp_basis_charges
        || crate::diagnostics::env_flag("DIAG_FORCE_BASIS_CHARGES")
    {
        return Err(GxtbError::InvalidInput(
            "hyperfine requires the generated SCF state when the q-vSZP basis charges \
             are iterated or overridden".into(),
        ));
    }
    crate::output::molden::production_shells(parameters, molecule, options)
}

fn spin_density_difference(state: &ElectronicState) -> Result<Option<Matrix>> {
    match (&state.alpha_density, &state.beta_density) {
        (Some(alpha), Some(beta)) => Ok(Some(alpha.sub(beta)?)),
        (None, None) => Ok(None),
        _ => Err(GxtbError::InvalidInput(
            "hyperfine: alpha and beta spin densities must both be present or both absent"
                .to_string(),
        )),
    }
}

fn spin_density_from_basis(
    molecule: &Molecule,
    shells: &[ShellBasis],
    delta: Option<&Matrix>,
) -> Result<Vec<f64>> {
    let Some(delta) = delta else {
        return Ok(vec![0.0; molecule.len()]);
    };
    molecule
        .atoms()
        .iter()
        .map(|atom| {
            let ao_values = ao_values_at_point(shells, atom.position)?;
            contract_delta_density(delta, &ao_values)
        })
        .collect()
}

/// Spin density `ρ_α − ρ_β` at every nucleus in e/bohr³, with a basis
/// determined by the supplied options. A restricted state has zero spin
/// density. For a basis that changed during SCF, use
/// [`hyperfine_couplings_from_state`] and read each atom's spin density.
pub fn spin_density_at_nuclei(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &ElectronicState,
) -> Result<Vec<f64>> {
    refuse_periodic(molecule)?;
    let delta = spin_density_difference(state)?;
    if delta.is_none() {
        return Ok(vec![0.0; molecule.len()]);
    }
    let shells = production_shells(parameters, molecule, options)?;
    spin_density_from_basis(molecule, &shells, delta.as_ref())
}

/// Spin density at every nucleus by DIRECT MO summation
/// `Σ_p occ_p |ψ_p(R_N)|²` per spin channel — the second leg of the C-9
/// internal identity. Fed the orbital sets that generated a spin density
/// matrix, it must agree with [`spin_density_at_nuclei`] to machine precision
/// (the lib and integration gates measure ≤ 1e-10 relative).
pub fn spin_density_at_nuclei_from_orbital_sets(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    alpha: &OrbitalSet,
    beta: &OrbitalSet,
) -> Result<Vec<f64>> {
    refuse_periodic(molecule)?;
    let shells = production_shells(parameters, molecule, options)?;
    let mut densities = Vec::with_capacity(molecule.len());
    for atom in molecule.atoms() {
        let ao_values = ao_values_at_point(&shells, atom.position)?;
        let rho = channel_density_from_orbitals(alpha, &ao_values)?
            - channel_density_from_orbitals(beta, &ao_values)?;
        densities.push(rho);
    }
    Ok(densities)
}

// ---------------------------------------------------------------------------
// A_iso assembly
// ---------------------------------------------------------------------------

/// Convert a spin density at one nucleus into `A_iso` in MHz for element
/// `atomic_number`'s tabulated isotope (module-docs formula and convention).
///
/// - Unknown isotope → `Ok(None)` (typed skip; the reason is "no tabulated
///   magnetic isotope for this element", see [`default_isotope`]).
/// - `two_s_z == 0` with an exactly zero spin density (restricted closed
///   shell) → `Ok(Some(0.0))`.
/// - `two_s_z == 0` with a NONZERO spin density has no per-spin normalization
///   and is a typed error rather than a made-up number.
pub fn a_iso_mhz(atomic_number: u8, spin_density: f64, two_s_z: f64) -> Result<Option<f64>> {
    let Some(isotope) = default_isotope(atomic_number) else {
        return Ok(None);
    };
    if !spin_density.is_finite() || !two_s_z.is_finite() {
        return Err(GxtbError::InvalidInput(
            "hyperfine A_iso requires finite spin density and spin normalization".into(),
        ));
    }
    if two_s_z == 0.0 {
        if spin_density == 0.0 {
            return Ok(Some(0.0));
        }
        return Err(GxtbError::InvalidInput(format!(
            "hyperfine A_iso uses the per-spin normalization 1/(N_alpha - N_beta); a state \
             with N_alpha == N_beta but nonzero spin density ({spin_density:e} a.u.) has no \
             such normalization"
        )));
    }
    let per_spin = spin_density / two_s_z;
    let coupling = (fermi_contact_prefactor_mhz() * isotope.g_factor) * per_spin;
    if !coupling.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the per-spin hyperfine A_iso exceeds the finite range".into(),
        ));
    }
    Ok(Some(coupling))
}

/// Molecular Fermi-contact and anisotropic hyperfine couplings from the
/// basis and spin density retained by the same SCF calculation.
pub fn hyperfine_couplings_from_state(state: &GeneratedScfState) -> Result<HyperfineResult> {
    let potential = &state.scc_potential;
    refuse_periodic(&potential.molecule)?;
    hyperfine_from_basis(&potential.molecule, &potential.shells, &state.electronic_state)
}

/// Molecular hyperfine couplings for a density in the basis specified by the
/// supplied options. If q-vSZP charges were iterated or overridden during
/// SCF, pass the complete state to [`hyperfine_couplings_from_state`].
pub fn hyperfine_couplings(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &ElectronicState,
) -> Result<HyperfineResult> {
    refuse_periodic(molecule)?;
    let shells = production_shells(parameters, molecule, options)?;
    hyperfine_from_basis(molecule, &shells, state)
}

fn spin_population_difference(state: &ElectronicState) -> f64 {
    match (state.alpha_electron_count, state.beta_electron_count) {
        (Some(alpha), Some(beta)) => alpha as f64 - beta as f64,
        _ => 0.0,
    }
}

fn hyperfine_from_basis(
    molecule: &Molecule,
    shells: &[ShellBasis],
    state: &ElectronicState,
) -> Result<HyperfineResult> {
    let delta = spin_density_difference(state)?;
    let spin_densities = spin_density_from_basis(molecule, shells, delta.as_ref())?;
    let two_s_z = spin_population_difference(state);
    let mut atoms = Vec::with_capacity(molecule.len());
    for (atom_index, (atom, spin_density)) in molecule.atoms().iter().zip(spin_densities).enumerate() {
        atoms.push(AtomHyperfine {
            atom_index,
            atomic_number: atom.atomic_number,
            isotope: default_isotope(atom.atomic_number),
            spin_density,
            a_iso_mhz: a_iso_mhz(atom.atomic_number, spin_density, two_s_z)?,
        });
    }
    let tensors = dipolar_tensors_from_basis(molecule, shells, delta.as_ref(), two_s_z)?;
    Ok(HyperfineResult {
        atoms,
        two_s_z,
        dipolar: DipolarPart::Computed { tensors },
    })
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, CoordinateUnit};

    fn parameters() -> ParameterStore {
        ParameterStore::from_path("data/parameters").expect("parameter fixture")
    }

    fn scf_options() -> GeneratedScfOptions {
        GeneratedScfOptions {
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        }
    }

    /// Tight options for the rotation gate: the default SCC charge tolerance
    /// (1e-5) leaves orientation-dependent convergence noise far above the
    /// 1e-8 identity threshold.
    fn tight_scf_options() -> GeneratedScfOptions {
        let mut options = scf_options();
        options.scc_charge_tolerance = 1.0e-11;
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        options
    }

    fn water_cation() -> Molecule {
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("fixture");
        Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet")
    }

    fn relative_difference(a: f64, b: f64) -> f64 {
        let scale = a.abs().max(b.abs()).max(1.0e-300);
        (a - b).abs() / scale
    }

    /// GATE (b), unit part-gate: a single normalized s primitive evaluated at
    /// its own center is (2α/π)^{3/4}, so a one-orbital "density" there is
    /// (2α/π)^{3/2} — closed form, machine precision.
    #[test]
    fn hyperfine_unit_gate_s_primitive_value_at_center() {
        for &alpha in &[0.15_f64, 1.0, 7.3, 42.0] {
            let values =
                contracted_cartesian_values(0, [0.0; 3], &[alpha], &[1.0], [0.0; 3]).expect("s");
            assert_eq!(values.len(), 1);
            let expected = (2.0 * alpha / std::f64::consts::PI).powf(0.75);
            let diff = relative_difference(values[0], expected);
            // Threshold: pure closed-form arithmetic — 1e-14 relative (f64).
            assert!(
                diff <= 1.0e-14,
                "alpha={alpha}: {} vs {expected}",
                values[0]
            );
            let spherical = spherical_values(0, &values).expect("transform");
            let rho = spherical[0] * spherical[0];
            let rho_expected = (2.0 * alpha / std::f64::consts::PI).powf(1.5);
            assert!(relative_difference(rho, rho_expected) <= 1.0e-14);
        }
    }

    /// The l=1 spherical column order is m = −1, 0, +1 ↔ (y, z, x): closed
    /// form for a single primitive at a general point.
    #[test]
    fn hyperfine_p_shell_point_values_match_closed_form() {
        let alpha = 0.8;
        let point = [0.31, -0.17, 0.52];
        let cart =
            contracted_cartesian_values(1, [0.0; 3], &[alpha], &[1.0], point).expect("p cart");
        let sph = spherical_values(1, &cart).expect("p sph");
        let r2 = point.iter().map(|x| x * x).sum::<f64>();
        let norm = cartesian_primitive_normalization(alpha, [1, 0, 0]);
        let radial = (-alpha * r2).exp();
        let expected = [
            norm * point[1] * radial, // m = -1 ~ y
            norm * point[2] * radial, // m =  0 ~ z
            norm * point[0] * radial, // m = +1 ~ x
        ];
        for (value, expected) in sph.iter().zip(expected.iter()) {
            // Threshold: closed form vs the same arithmetic through the
            // transform — 1e-13 relative leaves room for the transform's
            // normalization products.
            assert!(
                relative_difference(*value, *expected) <= 1.0e-13,
                "{sph:?} vs expected (y,z,x) ordering"
            );
        }
    }

    /// Σ_m χ_m(r)² of one shell depends only on |r − R| (real-harmonic
    /// addition theorem) — checks normalization consistency of the spherical
    /// transform for every supported l at the point-evaluation level.
    #[test]
    fn hyperfine_shell_value_sum_is_rotation_invariant() {
        // A rotation by 0.7 rad about the (1,2,3)/|..| axis (Rodrigues).
        let axis = {
            let n = (14.0_f64).sqrt();
            [1.0 / n, 2.0 / n, 3.0 / n]
        };
        let (sin, cos) = 0.7_f64.sin_cos();
        let rotate = |v: [f64; 3]| -> [f64; 3] {
            let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
            let cross = [
                axis[1] * v[2] - axis[2] * v[1],
                axis[2] * v[0] - axis[0] * v[2],
                axis[0] * v[1] - axis[1] * v[0],
            ];
            [
                v[0] * cos + cross[0] * sin + axis[0] * dot * (1.0 - cos),
                v[1] * cos + cross[1] * sin + axis[1] * dot * (1.0 - cos),
                v[2] * cos + cross[2] * sin + axis[2] * dot * (1.0 - cos),
            ]
        };
        let point = [0.41, -0.23, 0.66];
        let rotated = rotate(point);
        for l in 0..=4 {
            let sum_sq = |p: [f64; 3]| -> f64 {
                let cart =
                    contracted_cartesian_values(l, [0.0; 3], &[0.9], &[1.0], p).expect("cart");
                spherical_values(l, &cart)
                    .expect("sph")
                    .iter()
                    .map(|v| v * v)
                    .sum()
            };
            let diff = relative_difference(sum_sq(point), sum_sq(rotated));
            // Threshold: exact algebraic identity — 1e-12 relative absorbs
            // the rotation arithmetic.
            assert!(diff <= 1.0e-12, "l={l}: {diff:e}");
        }
    }

    /// Anchor for the whole constant chain: hydrogenic ρ(0) = 1/π a.u. and
    /// 2S_z = 1 must give the textbook non-relativistic Fermi-contact value
    /// 1422.81 MHz (NOT the experimental 1420.406 MHz — that differs by QED /
    /// recoil / finite-nucleus corrections the non-relativistic point-nucleus
    /// formula does not contain).
    #[test]
    fn hyperfine_constant_chain_reproduces_hydrogenic_reference() {
        let a = a_iso_mhz(1, 1.0 / std::f64::consts::PI, 1.0)
            .expect("valid input")
            .expect("1H tabulated");
        // Threshold: 0.05 MHz (~4e-5 relative) — the literature value is
        // quoted to 1422.8 and our CODATA-2022 chain gives 1422.8076.
        assert!((a - 1422.81).abs() <= 0.05, "A_iso(1H, 1/pi) = {a} MHz");
    }

    /// GATE (a), the C-9 internal identity: A_iso through the density-matrix
    /// operator pipeline vs direct |ψ(R_N)|² summation from the SAME MO
    /// coefficients — two independent code paths, ≤ 1e-10 relative.
    #[test]
    fn hyperfine_c9_identity_operator_pipeline_vs_direct_mo_summation() {
        let parameters = parameters();
        let calculator = GxtbCalculator::new(parameters);
        let molecule = water_cation();
        let options = scf_options();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2O+ SCF");
        let analysis = state
            .electronic_state
            .orbital_analysis()
            .expect("orbital analysis");
        let alpha = analysis.alpha.as_ref().expect("alpha set");
        let beta = analysis.beta.as_ref().expect("beta set");

        // Build ΔP from the SAME coefficients the direct path uses, and push
        // it through the production operator pipeline.
        let nao = alpha.coefficients.nrows();
        let mut delta = Matrix::zeros(nao, nao);
        for (set, sign) in [(alpha, 1.0), (beta, -1.0)] {
            for (p, &occ) in set.occupations.iter().enumerate() {
                if occ == 0.0 {
                    continue;
                }
                for mu in 0..nao {
                    let c_mu = set.coefficients[(mu, p)];
                    for nu in 0..nao {
                        delta[(mu, nu)] += sign * occ * c_mu * set.coefficients[(nu, p)];
                    }
                }
            }
        }
        let mut mo_state = state.electronic_state.clone();
        mo_state.alpha_density = Some(delta);
        mo_state.beta_density = Some(Matrix::zeros(nao, nao));

        let pipeline =
            spin_density_at_nuclei(calculator.parameters(), &molecule, &options, &mo_state)
                .expect("pipeline path");
        let direct = spin_density_at_nuclei_from_orbital_sets(
            calculator.parameters(),
            &molecule,
            &options,
            alpha,
            beta,
        )
        .expect("direct path");
        assert_eq!(pipeline.len(), molecule.len());
        for (atom, (a, b)) in pipeline.iter().zip(direct.iter()).enumerate() {
            let diff = relative_difference(*a, *b);
            // Threshold: gate C-9 requires ≤ 1e-10 relative; the two paths
            // are the same algebra in different order, measured ~1e-15.
            assert!(diff <= 1.0e-10, "atom {atom}: {a:e} vs {b:e} ({diff:e})");
            assert!(
                a.abs() > 0.0,
                "atom {atom}: vacuous identity (zero density)"
            );
        }

        // Cross-link: the production ΔP (converged SCF density) agrees with
        // the rediagonalized-MO density at SCF-convergence level.
        let production = spin_density_at_nuclei(
            calculator.parameters(),
            &molecule,
            &options,
            &state.electronic_state,
        )
        .expect("production path");
        for (atom, (a, b)) in production.iter().zip(direct.iter()).enumerate() {
            let diff = relative_difference(*a, *b);
            // Threshold: SCF converges charges to 1e-5 (default); measured
            // agreement is far tighter but only convergence-level is promised.
            assert!(diff <= 1.0e-4, "atom {atom}: {a:e} vs {b:e} ({diff:e})");
        }
    }

    /// GATE (c): closed-shell molecule → ALL couplings exactly zero; the same
    /// molecule as a radical cation gives nonzero (non-vacuity).
    #[test]
    fn hyperfine_closed_shell_is_exactly_zero_and_radical_is_not() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("fixture");
        let closed = calculator
            .generate_scf_state(&water, options.clone())
            .expect("H2O SCF");
        let result = hyperfine_couplings(
            calculator.parameters(),
            &water,
            &options,
            &closed.electronic_state,
        )
        .expect("closed-shell hyperfine");
        assert_eq!(result.two_s_z, 0.0);
        for atom in &result.atoms {
            assert_eq!(atom.spin_density, 0.0, "atom {}", atom.atom_index);
            assert_eq!(atom.a_iso_mhz, Some(0.0), "atom {}", atom.atom_index);
        }
        // Closed shell: the dipolar tensors exist and are exactly zero (no
        // spin density), never a deferral.
        match &result.dipolar {
            DipolarPart::Computed { tensors } => {
                assert_eq!(tensors.len(), result.atoms.len());
                for tensor in tensors {
                    for row in tensor.spin_dipole_tensor {
                        for value in row {
                            assert_eq!(value, 0.0, "atom {}", tensor.atom_index);
                        }
                    }
                }
            }
            DipolarPart::Deferred { reason } => panic!("molecular input must compute: {reason}"),
        }

        let cation = water_cation();
        let open = calculator
            .generate_scf_state(&cation, options.clone())
            .expect("H2O+ SCF");
        let radical = hyperfine_couplings(
            calculator.parameters(),
            &cation,
            &options,
            &open.electronic_state,
        )
        .expect("radical hyperfine");
        assert_eq!(radical.two_s_z, 1.0);
        assert!(
            radical
                .atoms
                .iter()
                .all(|atom| atom.a_iso_mhz.expect("H/O tabulated").abs() > 0.0),
            "radical couplings must be nonzero: {radical:?}"
        );
    }

    /// GATE (d): A_iso is invariant under a rigid rotation of the molecule
    /// (full re-SCF on the rotated geometry).
    #[test]
    fn hyperfine_a_iso_is_rotation_invariant() {
        let calculator = GxtbCalculator::new(parameters());
        let options = tight_scf_options();
        let cation = water_cation();
        let axis = {
            let n = (3.0_f64).sqrt();
            [1.0 / n, 1.0 / n, 1.0 / n]
        };
        let (sin, cos) = 0.9_f64.sin_cos();
        let rotated_atoms: Vec<Atom> = cation
            .atoms()
            .iter()
            .map(|atom| {
                let v = atom.position;
                let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
                let cross = [
                    axis[1] * v[2] - axis[2] * v[1],
                    axis[2] * v[0] - axis[0] * v[2],
                    axis[0] * v[1] - axis[1] * v[0],
                ];
                Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        v[0] * cos + cross[0] * sin + axis[0] * dot * (1.0 - cos),
                        v[1] * cos + cross[1] * sin + axis[1] * dot * (1.0 - cos),
                        v[2] * cos + cross[2] * sin + axis[2] * dot * (1.0 - cos),
                    ],
                }
            })
            .collect();
        let rotated =
            Molecule::with_charge_and_multiplicity(rotated_atoms, 1, 2).expect("rotated doublet");

        let couple = |molecule: &Molecule| -> Vec<f64> {
            let state = calculator
                .generate_scf_state(molecule, options.clone())
                .expect("SCF");
            hyperfine_couplings(
                calculator.parameters(),
                molecule,
                &options,
                &state.electronic_state,
            )
            .expect("hyperfine")
            .atoms
            .iter()
            .map(|atom| atom.a_iso_mhz.expect("tabulated"))
            .collect()
        };
        let original = couple(&cation);
        let turned = couple(&rotated);
        let mut worst = 0.0_f64;
        for (atom, (a, b)) in original.iter().zip(turned.iter()).enumerate() {
            let diff = relative_difference(*a, *b);
            worst = worst.max(diff);
            // Threshold: gate (d) requires ≤ 1e-8 relative; with the SCC
            // charge tolerance tightened to 1e-11 the residual is SCF
            // convergence noise, measured well below the gate.
            assert!(diff <= 1.0e-8, "atom {atom}: {a} vs {b} MHz ({diff:e})");
        }
        println!("rotation gate: max relative A_iso difference {worst:.3e} (gate 1e-8)");
    }

    /// GATE (e), diagnostic PRINT (not a numeric gate): the hydrogen atom
    /// against the exact 1420.4 MHz. Only the sign and order of magnitude are
    /// asserted — the measured value is an ~1.5× OVERSHOOT (see the module
    /// docs; the plan's cusp argument predicts an undershoot for a
    /// variationally matched basis, but the q-vSZP H s-contraction is
    /// dominated by tight primitives).
    #[test]
    fn hyperfine_hydrogen_atom_diagnostic() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let hydrogen = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: 1,
                position: [0.0; 3],
            }],
            0,
            2,
        )
        .expect("H atom");
        let state = calculator
            .generate_scf_state(&hydrogen, options.clone())
            .expect("H SCF");
        let result = hyperfine_couplings(
            calculator.parameters(),
            &hydrogen,
            &options,
            &state.electronic_state,
        )
        .expect("H hyperfine");
        let a = result.atoms[0].a_iso_mhz.expect("1H tabulated");
        println!(
            "H-atom diagnostic: A_iso(1H) = {a:.1} MHz vs exact 1420.4 MHz \
             (ratio {:.3}); Gaussian bases have no nuclear cusp, so the \
             contact density is uncontrolled — the q-vSZP H s-contraction is \
             dominated by tight primitives and OVERSHOOTS the exact \
             |psi(0)|^2 = 1/pi (the classical cusp argument would predict an \
             undershoot for a variationally matched basis). Diagnostic only, \
             not a gate; the unit chain is anchored separately at 1422.81 MHz.",
            a / 1_420.405_751_768
        );
        assert!(a.is_finite());
        // Sign is physics (positive spin density, positive g_N), the window is
        // only a sanity bracket for the diagnostic (measured: 2162.1 MHz).
        assert!(a > 0.0 && a < 4000.0, "A_iso(H) = {a} MHz");
    }

    /// Absolute normalization of the point values against the PRODUCTION
    /// integrals: quadrature of `χ(r)²` over a grid must reproduce the
    /// production overlap matrix (H atom: one contracted s AO, S = 1). This
    /// is the gate that pins the whole normalization chain (primitive norm ×
    /// contraction × spherical transform) to the same convention the density
    /// matrix lives in — it is what certifies the H-atom diagnostic's
    /// 1.5× overshoot as a property of the basis, not of the plumbing.
    #[test]
    fn hyperfine_point_values_integrate_to_production_overlap() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let hydrogen = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: 1,
                position: [0.0; 3],
            }],
            0,
            2,
        )
        .expect("H atom");
        let state = calculator
            .generate_scf_state(&hydrogen, options.clone())
            .expect("H SCF");
        let shells = production_shells(calculator.parameters(), &hydrogen, &options)
            .expect("production shells");
        assert_eq!(state.ao_count, 1, "q-vSZP H carries one contracted s AO");
        // Midpoint grid: n³ cells over [−L, L]³ (bohr). Discretization error
        // measured 1.0e-4 at n = 120 (2.6e-5 at n = 180) — inside the gate.
        let n = 120usize;
        let half_box = 12.0_f64;
        let step = 2.0 * half_box / (n as f64);
        let mut accumulated = 0.0;
        for i in 0..n {
            let x = -half_box + (i as f64 + 0.5) * step;
            for j in 0..n {
                let y = -half_box + (j as f64 + 0.5) * step;
                for k in 0..n {
                    let z = -half_box + (k as f64 + 0.5) * step;
                    let ao = ao_values_at_point(&shells, [x, y, z]).expect("AO values");
                    accumulated += ao[0] * ao[0];
                }
            }
        }
        let quadrature = accumulated * step * step * step;
        let production = state.overlap[(0, 0)];
        let diff = (quadrature - production).abs();
        // Threshold: 5e-4 absolute — pure midpoint-rule discretization
        // (measured 1.0e-4 at n = 120); a lost 4π or a wrong normalization
        // would miss by orders of magnitude.
        assert!(
            diff <= 5.0e-4,
            "quadrature {quadrature} vs production overlap {production}"
        );
    }

    /// Unknown isotopes are a typed skip, never a silent zero.
    #[test]
    fn hyperfine_unknown_isotope_is_typed_none() {
        assert_eq!(default_isotope(2), None, "He has no tabulated isotope");
        assert_eq!(a_iso_mhz(2, 0.1, 1.0).expect("valid input"), None);
        // And the per-spin normalization refuses the undefined case.
        assert!(a_iso_mhz(1, 0.1, 0.0).is_err());
        assert_eq!(a_iso_mhz(1, 0.0, 0.0).expect("closed shell"), Some(0.0));
    }
}

// ---------------------------------------------------------------------------
// Anisotropic (dipolar) hyperfine tensor — NMR integral families's `1/r_N` family, wired
// ---------------------------------------------------------------------------
//
// Appended after the test module by the crate's stated convention (Cargo.toml
// `items_after_test_module = "allow"`): a new public section, with the
// Fermi-contact code above it untouched.

/// Per-atom anisotropic (dipolar) hyperfine tensor.
///
/// The companion of [`AtomHyperfine`] for the anisotropic term. It is a
/// SEPARATE entry point rather than a new [`DipolarPart`] variant, because
/// adding a variant would break every caller that destructures the enum
/// irrefutably; flipping `HyperfineResult::dipolar` over to a `Computed`
/// variant is a deliberate API change left to whoever owns that decision.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomDipolarHyperfine {
    /// Atom index in the molecule (0-based).
    pub atom_index: usize,
    /// Element.
    pub atomic_number: u8,
    /// The tabulated magnetic isotope, or `None` (then `a_dip_mhz` is `None`
    /// too — a typed skip, never a zero tensor).
    pub isotope: Option<Isotope>,
    /// `Σ_{μν} ΔP_{μν} ⟨χ_μ| (3 r_a r_b − r² δ_ab)/r⁵ |χ_ν⟩` in atomic units,
    /// i.e. the spin density contracted with the TRACELESS spin-dipole
    /// operator of theory §13 (delta term included, which is what makes the
    /// trace vanish identically). Reported for every atom, isotope or not.
    pub spin_dipole_tensor: [[f64; 3]; 3],
    /// `A_dip` in MHz, divided by `2⟨S_z⟩` exactly as `a_iso_mhz` is. `None`
    /// iff `isotope` is `None`.
    pub a_dip_mhz: Option<[[f64; 3]; 3]>,
}

/// The dipolar prefactor `(μ0/4π)·g_e μ_B·g_N μ_N` in the SAME MHz chain the
/// module docs derive for the Fermi contact term.
///
/// `A_iso = (μ0/4π)(8π/3) g_e μ_B g_N μ_N ρ` and
/// `A_dip,ab = (μ0/4π) g_e μ_B g_N μ_N ⟨(3 r_a r_b − r² δ_ab)/r⁵⟩`, so the two
/// prefactors differ by exactly `3/(8π)`. Both terms come from the same
/// `μ_e = −g_e μ_B S` convention (this module carries `|g_e|`), so the
/// RELATIVE sign of `A_iso` and `A_dip` is the physical one.
pub fn dipolar_prefactor_mhz() -> f64 {
    fermi_contact_prefactor_mhz() * 3.0 / (8.0 * std::f64::consts::PI)
}

/// The anisotropic (dipolar) hyperfine tensors for a converged state.
///
/// Built from the design §8.3 spin-dipole integrals
/// ([`crate::formula::coulomb::spin_dipole_matrices`]) contracted with the
/// spin density matrix `ΔP = P^α − P^β`, in the SAME production q-vSZP AO
/// basis [`spin_density_at_nuclei`] evaluates the contact density in.
///
/// `options` must be the options the state was generated with. A restricted
/// state returns exact zero tensors (its spin density is identically zero); a
/// state with only one spin channel is a typed error.
///
/// Properties the gates in `tests/coulomb_integrals.rs` assert (never enforced
/// here by symmetrization): the tensor is traceless and symmetric, it is
/// rotationally covariant, and it agrees with a Becke-grid quadrature of the
/// same operator.
pub fn dipolar_hyperfine_tensors(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &ElectronicState,
) -> Result<Vec<AtomDipolarHyperfine>> {
    refuse_periodic(molecule)?;
    let delta = spin_density_difference(state)?;
    let shells = production_shells(parameters, molecule, options)?;
    dipolar_tensors_from_basis(molecule, &shells, delta.as_ref(), spin_population_difference(state))
}

fn dipolar_tensors_from_basis(
    molecule: &Molecule,
    shells: &[ShellBasis],
    delta: Option<&Matrix>,
    two_s_z: f64,
) -> Result<Vec<AtomDipolarHyperfine>> {
    let shells = crate::formula::coulomb::coulomb_basis_from_shells(shells)?;
    let mut out = Vec::with_capacity(molecule.len());
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let mut tensor = [[0.0_f64; 3]; 3];
        if let Some(delta) = delta {
            let integrals = crate::formula::coulomb::spin_dipole_matrices(&shells, atom.position)?;
            for a in 0..3 {
                for b in 0..3 {
                    tensor[a][b] = delta.trace_product(&integrals[a][b])?;
                }
            }
        }
        let isotope = default_isotope(atom.atomic_number);
        let a_dip_mhz = match isotope {
            None => None,
            Some(isotope) => {
                if two_s_z == 0.0 {
                    let largest = tensor
                        .iter()
                        .flat_map(|row| row.iter())
                        .fold(0.0_f64, |accumulated, value| accumulated.max(value.abs()));
                    if largest != 0.0 {
                        return Err(GxtbError::InvalidInput(format!(
                            "hyperfine dipolar: 2<S_z> = 0 but the spin-dipole tensor of atom \
                             {atom_index} is non-zero (max |T| = {largest:e}); that state has \
                             no per-spin normalization"
                        )));
                    }
                    Some([[0.0; 3]; 3])
                } else {
                    let scale = dipolar_prefactor_mhz() * isotope.g_factor / two_s_z;
                    let mut scaled = [[0.0_f64; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            scaled[a][b] = scale * tensor[a][b];
                        }
                    }
                    Some(scaled)
                }
            }
        };
        out.push(AtomDipolarHyperfine {
            atom_index,
            atomic_number: atom.atomic_number,
            isotope,
            spin_dipole_tensor: tensor,
            a_dip_mhz,
        });
    }
    Ok(out)
}
