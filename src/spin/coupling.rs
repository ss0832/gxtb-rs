// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear magnetic moment perturbations and the indirect spin–spin coupling
//! `J_{NN'}` (design §9.2).
//!
//! The orbital and spin contributions follow [Ramsey](https://doi.org/10.1103/PhysRev.91.303).
//!
//! # The four channels, and why they are four DIFFERENT perturbations
//!
//! `J` is a sum over channels that do not share a row in design §2.1's table.
//! Collapsing them into one "nuclear moment" perturbation is the mistake this
//! module is shaped to prevent, because the solver DISPATCHES on those rows:
//!
//! | channel | operator | parity | spin | response |
//! |---|---|---|---|---|
//! | FC | `(8π/3)α² χ_μ(R_N)χ_ν(R_N)(±½)` | Hermitian | Triplet | yes (`U^N`) |
//! | SD | `⟨μ|∂_α∂_β(1/r_N)|ν⟩ + (4π/3)δ_αβ⟨μ|δ(r_N)|ν⟩` | Hermitian | Triplet | yes |
//! | PSO | `α²(r_N×p)_β/r_N³` | **AntiHermitian** | **Singlet** | yes (the imaginary solver) |
//! | DSO | `α⁴[δ(r_N·r_N') − r_{N',α}r_{N,β}]/(r_N³r_N'³)` | — | — | **no**: a frozen `Tr(P₀h)` |
//!
//! The PSO row is the one that matters: it is anti-Hermitian and singlet, so
//! it goes through the SAME imaginary solver as the magnetic field
//! ([`crate::magnetic::susceptibility`]) with an EXCHANGE-ONLY kernel — and
//! therefore inherits the exchange-sign correction derived there. Treating it
//! as a Hermitian triplet perturbation, as a single undifferentiated
//! `NuclearMoment` row would, sends it through the wrong kernel.
//!
//! DSO is not a perturbation at all: it contributes `Tr[P₀ h^DSO]` with no
//! response, and its two-centre `1/r_N³·1/r_N'³` integral is done by Becke
//! quadrature with its own grid-convergence report.
//!
//! # What is implemented here
//!
//! - [`fermi_contact_ao_operator`] — genuinely reachable today, because the point-value machinery
//!   already evaluates the production AOs at a point
//!   (`crate::magnetic::hyperfine`). It is cross-gated against
//!   [`crate::magnetic::hyperfine::spin_density_at_nuclei`], so the two
//!   consumers of the contact density cannot drift apart.
//! - [`reduced_coupling_to_hz`] — the unit chain, written out constant by
//!   constant in the style of the hyperfine module, because this is exactly
//!   where a `2π` disappears silently.
//!
//! - [`spin_spin_couplings`] computes FC, SD, PSO and DSO for restricted and
//!   collinear UHF molecules as isotropic channels and 3×3 tensors. For UHF
//!   the spin populations and the Cartesian z direction of the total spin are
//!   fixed. The FC–SD cross term is traceless for a restricted reference and
//!   can contribute to the isotropic UHF result.
//!
//! # The Fermi-contact audit, and what its verdict is
//!
//! The question a Fermi-contact number raises is which of two things is wrong
//! when it disagrees with experiment: the NORMALIZATION of the implemented
//! operator, or the CONTACT-DENSITY REPRESENTATION of the model. Those are
//! separable, and here they have been separated by a finite-FC-field oracle —
//! a real UHF SCF with `±c·½h^FC_{N'}` mirrored between the spin channels,
//! converged, the induced contact spin density read at `N` with the SAME
//! operator, and the quotient Richardson-arbitrated
//! (`the_fermi_contact_coupling_matches_a_finite_fc_field_uhf_calculation`,
//! whose doc comment carries the measured ladder), plus an INDEPENDENT
//! mixed-second-energy-difference oracle that also exercises the energy
//! prefactor (`the_fc_coupling_matches_the_mixed_second_energy_difference`).
//!
//! **Verdict: the two AGREE.** The analytic `K^FC` is the limit of the
//! difference quotient, on a closed-shell (H₂) and a genuinely unrestricted
//! (H₂O⁺) reference alike — `9.40e-9` and `2.69e-8` relative after Richardson
//! extrapolation, with the arbitrating ratios `3.9900` and `3.8521`. The
//! `(8π/3)`, the `α²`, the `±½` spin factor and the `g_N²μ_N²·E_h/h` unit
//! chain are therefore all arbitrated, and the residual disagreement with
//! experiment (H₂: 1.16e3 Hz computed against ≈280 Hz measured, 4.2×) is a
//! MODEL limitation — the minimal q-vSZP valence basis has no core `s` shell
//! and no nuclear cusp, so `χ_μ(R_N)χ_ν(R_N)` is a model surrogate for
//! `|ψ(0)|²`, not that quantity.
//!
//! The clearest symptom is on water, and it is not a size error but a
//! RANKING error: `|K^FC(O,H)| = 3.53e-10` is 16× SMALLER than
//! `|K^FC(H,H)| = 5.63e-9`, so the ONE-bond O–H coupling comes out
//! PSO-dominated (95.5%) with FC the smallest of the four channels, while the
//! two-bond H–H coupling behaves as expected (FC 97.9%, 13.9× the next
//! channel). A valence-only contact density is suppressed exactly on the
//! heavy atom where it should dominate.
//!
//! That statement travels with every reported number as
//! [`FERMI_CONTACT_MODEL_CAVEAT`], pushed into
//! [`SpinSpinCoupling::warnings`] by both entry points so that no surface can
//! print an FC coupling without it.
//!
//! # Honesty note
//!
//! See [`crate::spin`]. `J` additionally inherits every deficiency of the
//! contact density (no cusp, no core polarization) that
//! `crate::magnetic::hyperfine` documents; the ≈43 Hz of H₂/HD is an ORDER OF
//! MAGNITUDE check, marked `[experimental]`, and the shipping gates are the
//! identities: `J_{NN'} = J_{N'N}` in both its scalar and its transposed
//! tensor form, the FC, SD and FC–SD-cross finite-field UHF cross-checks, the
//! PSO finite-field complex-SCF cross-check, the rotational covariance of
//! every channel's tensor, and the PSO/σ interchange.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::compensated_sum;
use crate::magnetic::hyperfine::{
    HARTREE_TO_MHZ, Isotope, PROTON_ELECTRON_MASS_RATIO, default_isotope,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::response::perturbation::{
    AoBlocks, FirstOrderOperator, KCoupling, OperatorParity, Perturbation, PerturbationId,
    PerturbationSpin, Provenance, ResponseContext, ScalarKind,
};
use crate::response::solver_config::ResponseSolverConfig;
use crate::spin::collinear::{SpinReference, spin_mirrored_response};

/// Nuclear magneton in atomic units, `μ_N = μ_B·(mₑ/m_p) = ½·(mₑ/m_p)`.
///
/// The Bohr magneton is `μ_B = ½` in Hartree atomic units, and the nuclear one
/// follows by the mass ratio — the same substitution
/// `crate::magnetic::hyperfine`'s unit chain makes.
pub const NUCLEAR_MAGNETON_AU: f64 = 0.5 / PROTON_ELECTRON_MASS_RATIO;

/// `E_h/h` in Hz (CODATA 2022 hartree–hertz relationship).
pub const HARTREE_TO_HZ: f64 = HARTREE_TO_MHZ * 1.0e6;

/// The Fermi-contact AO prefactor `(8π/3)α²` (design §9.2).
/// It multiplies the spin operator, whose collinear eigenvalues are ±1/2;
/// see FHI-aims magnetic-response manual, Eq. (3.240d):
/// <https://fhi-aims.org/uploads/manual/Ch3/S46.html>.
pub const FERMI_CONTACT_PREFACTOR: f64 = (8.0 * std::f64::consts::PI / 3.0)
    * crate::magnetic::giao::FINE_STRUCTURE_CONSTANT
    * crate::magnetic::giao::FINE_STRUCTURE_CONSTANT;

/// Which channel of the nuclear-moment perturbation (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NuclearMomentChannel {
    /// Fermi contact — Hermitian, Triplet, `(8π/3)α²χ_μ(R_N)χ_ν(R_N)(±½)`.
    FermiContact,
    /// Spin dipole — Hermitian, Triplet; the traceless field-gradient family
    /// of design §8.3, whose SIGN is already settled in
    /// [`crate::magnetic::shielding`].
    ///
    /// For a closed-shell reference the triplet degeneracy means the `s_z`
    /// response supplies every Cartesian component; for an OPEN shell only
    /// `z` is collinear and the transverse components are a SPIN-FLIP problem
    /// belonging to [`crate::spin::noncollinear`].
    SpinDipole,
    /// Paramagnetic spin–orbit — **anti-Hermitian and SINGLET**, `α²(r_N×p)_β/r_N³`.
    /// Goes through the imaginary solver with an exchange-only kernel, and so
    /// inherits the exchange-sign correction of
    /// [`crate::magnetic::susceptibility`].
    ParamagneticSpinOrbit,
}

impl NuclearMomentChannel {
    /// The design §2.1 parity row.
    pub fn parity(self) -> OperatorParity {
        match self {
            Self::FermiContact | Self::SpinDipole => OperatorParity::Hermitian,
            Self::ParamagneticSpinOrbit => OperatorParity::AntiHermitian,
        }
    }

    /// The design §2.1 spin row.
    pub fn spin(self) -> PerturbationSpin {
        match self {
            Self::FermiContact | Self::SpinDipole => PerturbationSpin::Triplet,
            Self::ParamagneticSpinOrbit => PerturbationSpin::Singlet,
        }
    }
}

/// One nuclear-moment component, as a [`Perturbation`] (design §2.1).
///
/// The CHANNEL is part of the type, which is the whole point: `parity` and
/// `spin` are read from it, so the solver cannot send a PSO perturbation
/// through the triplet kernel. `kernel_sectors` then follows from the parity
/// automatically — `ExchangeOnly` for PSO, `Full` for FC/SD (where the spin
/// channel, not the parity, cancels the charge legs).
///
/// `has_overlap_response` is `false` for every channel: a nuclear moment does
/// not move the basis (design §9.2, "no `S^(m)`").
///
/// `fock_density_partner` is `Ok(None)` for every channel: all four operators
/// are FIXED one-electron operators, linear in the moment and constant in `P`,
/// so `∂F^(m)/∂P ≡ 0`. That is a structural zero, not a deferral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NuclearMomentPerturbation {
    /// Atom carrying the moment.
    pub atom: usize,
    /// Cartesian component of the moment, 0..3.
    pub axis: usize,
    /// Which channel.
    pub channel: NuclearMomentChannel,
}

impl Perturbation for NuclearMomentPerturbation {
    fn id(&self) -> PerturbationId {
        PerturbationId::NuclearMoment {
            atom: self.atom,
            axis: self.axis,
        }
    }

    fn parity(&self) -> OperatorParity {
        self.channel.parity()
    }

    /// Real for every channel — PSO is real once the `i` is factored out, the
    /// same convention `B{α}` uses (design §2.1).
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }

    fn spin(&self) -> PerturbationSpin {
        self.channel.spin()
    }

    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }

    fn has_overlap_response(&self) -> bool {
        false
    }

    /// DEFERRED per channel AS A TRAIT SEAM — the physics of every channel is
    /// computed ([`spin_spin_couplings`], closed shell), and what each refusal
    /// names is the part of the generic `Perturbation` seam that is not
    /// settled.
    ///
    /// For the two TRIPLET channels (FC, SD) that is the convention question
    /// [`crate::spin::collinear::LocalSpinField`] records — whether a `Triplet`
    /// `FirstOrderOperator` carries the α-channel operator or the spin-summed
    /// one. For the imaginary PSO channel it is the `B{α}` question: the seam
    /// has no settled representation of an operator that is `i` times a real
    /// antisymmetric block (the magnetic track carries such operators as
    /// `(Φ, Σ)` pairs through its own sector, not through `FirstOrderOperator`).
    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        match self.channel {
            NuclearMomentChannel::FermiContact => Err(GxtbError::NotImplemented {
                feature: "the Fermi-contact first-order operator AS A FirstOrderOperator: the AO \
                          matrix is built and cross-gated by \
                          spin::coupling::fermi_contact_ao_operator, but design §2.1 does not fix \
                          whether a Triplet perturbation's `fock` block is the alpha-channel \
                          operator or the spin-summed one"
                    .to_string(),
                stage: "nuclear-moment perturbations and J coupling (design §9.2 nuclear magnetic moment perturbations)".to_string(),
            }),
            NuclearMomentChannel::SpinDipole => Err(GxtbError::NotImplemented {
                feature: "the spin-dipole first-order operator AS A FirstOrderOperator: the \
                          operator (formula::coulomb::spin_dipole_matrices) and its triplet \
                          response are computed inside spin::coupling::spin_spin_couplings, but \
                          the Triplet `fock` convention of design §2.1 is unsettled, exactly as for \
                          the Fermi contact"
                    .to_string(),
                stage: "nuclear-moment perturbations and J coupling (design §9.2 nuclear magnetic moment perturbations)".to_string(),
            }),
            NuclearMomentChannel::ParamagneticSpinOrbit => Err(GxtbError::NotImplemented {
                feature: "the paramagnetic spin-orbit first-order operator AS A \
                          FirstOrderOperator: the operator (formula::coulomb::pso_matrices) and \
                          its imaginary response are computed inside \
                          spin::coupling::spin_spin_couplings through the magnetic track's \
                          anti-Hermitian sector, but the generic seam has no settled \
                          representation of an i-times-antisymmetric operator"
                    .to_string(),
                stage: "nuclear-moment perturbations and J coupling (design §9.2 nuclear magnetic moment perturbations)".to_string(),
            }),
        }
    }

    /// Identically zero for every channel — see the type docs.
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Ok(None)
    }
}

/// The Fermi-contact AO operator factor for nucleus `atom`:
/// `h^FC_{μν} = (8π/3) α² χ_μ(R_N) χ_ν(R_N)`.
///
/// The `(±½)` spin factor of design §9.2 is NOT folded in: the α channel takes
/// `+½` and the β channel `−½`, exactly as
/// [`crate::spin::collinear::shell_spin_field_ao_operator`] leaves the channel
/// sign to its caller. Keeping it out is what makes the cross-gate below
/// possible — with the raw factor, `Tr(ΔP·h)/[(8π/3)α²]` is the spin density
/// at the nucleus that already computes by an independent route.
///
/// The AO values use the initial q-vSZP basis built from geometry and options
/// (`crate::magnetic::hyperfine`'s point-value machinery). For contractions
/// with a converged density, use [`fermi_contact_ao_operator_from_state`],
/// which also preserves an iterated basis.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a periodic cell (the contact operator here
/// is molecular: the periodic form needs an image sum) or an out-of-range
/// atom index — statements about the caller's arguments, not deferrals.
pub fn fermi_contact_ao_operator(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    atom: usize,
) -> Result<Matrix> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the Fermi-contact operator built here is molecular; the periodic form needs the \
             lattice image sum of the AO point values"
                .to_string(),
        ));
    }
    let atoms = molecule.atoms();
    let Some(nucleus) = atoms.get(atom) else {
        return Err(GxtbError::InvalidInput(format!(
            "Fermi-contact operator: atom {atom} is outside the molecule ({} atoms)",
            atoms.len()
        )));
    };
    let shells = crate::output::molden::production_shells(parameters, molecule, options)?;
    let values = crate::magnetic::hyperfine::ao_values_at_point(&shells, nucleus.position)?;
    let n = values.len();
    let mut operator = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            operator[(mu, nu)] = FERMI_CONTACT_PREFACTOR * values[mu] * values[nu];
        }
    }
    Ok(operator)
}

/// Fermi-contact operator in the converged state's actual AO basis.
///
/// Unlike the geometry/options convenience constructor, this also handles
/// an iterated q-vSZP basis: regenerating the first-guess basis would silently
/// contract contact values with a density represented in different orbitals.
pub fn fermi_contact_ao_operator_from_state(
    generated: &GeneratedScfState,
    atom: usize,
) -> Result<Matrix> {
    let molecule = &generated.scc_potential.molecule;
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the molecular Fermi-contact operator needs a lattice image sum for periodic input"
                .to_string(),
        ));
    }
    let nucleus = molecule.atoms().get(atom).ok_or_else(|| {
        GxtbError::InvalidInput(format!("Fermi-contact atom {atom} is outside the molecule"))
    })?;
    let shells = crate::formula::coulomb::coulomb_basis_from_potential(&generated.scc_potential)?;
    let values = crate::formula::coulomb::AoPointEvaluator::new(&shells)?.values(nucleus.position);
    let mut operator = Matrix::zeros(values.len(), values.len());
    for (mu, &left) in values.iter().enumerate() {
        for (nu, &right) in values.iter().enumerate() {
            operator[(mu, nu)] = FERMI_CONTACT_PREFACTOR * left * right;
        }
    }
    Ok(operator)
}

/// The unit chain from the reduced coupling to `J` in hertz.
///
/// # Derivation (written out because this is where a `2π` disappears)
///
/// Let `𝒦 := ∂²E/∂m_N∂m_{N'}` in ATOMIC UNITS (`E` in `E_h`, the moments in
/// a.u. of magnetic moment) — that is `k_reduced_au`, i.e. design §9.2's
/// `K_{NN'} = Tr[P^{(N)} h_{N'}]`. A nuclear moment is `m_N = g_N μ_N I_N`
/// with `μ_N = μ_B(mₑ/m_p) = ½(mₑ/m_p)` in a.u.
/// ([`NUCLEAR_MAGNETON_AU`]), so
///
/// ```text
///   E = I_N · [ g_N g_{N'} μ_N² 𝒦 ] · I_{N'}   [E_h]
/// ```
///
/// and comparing with the spin Hamiltonian `H = h J I_N·I_{N'}` (`J` in Hz),
///
/// ```text
///   J [Hz] = g_N g_{N'} · μ_N² · 𝒦 · (E_h/h) .
/// ```
///
/// Equivalently `J = (γ_Nγ_{N'}ħ/2π)K` with every constant substituted — the
/// form design §9.2 quotes. `g_N` comes from
/// [`crate::magnetic::hyperfine::default_isotope`], so the isotope table has
/// exactly one home in the crate.
pub fn reduced_coupling_to_hz(k_reduced_au: f64, g_n: f64, g_n_prime: f64) -> f64 {
    g_n * g_n_prime * NUCLEAR_MAGNETON_AU * NUCLEAR_MAGNETON_AU * k_reduced_au * HARTREE_TO_HZ
}

/// The MODEL caveat that must travel with EVERY reported Fermi-contact
/// number, on every surface.
///
/// # Why it is a constant rather than a sentence in a doc comment
///
/// The FC channel's arithmetic is not in doubt: it is arbitrated against a
/// finite-FC-field UHF oracle on two references, closed shell and genuinely
/// unrestricted, with a Richardson ladder
/// (`the_fermi_contact_coupling_matches_a_finite_fc_field_uhf_calculation`,
/// whose measured numbers are quoted in that test's doc comment), and against
/// an independent mixed-second-energy-difference oracle
/// (`the_fc_coupling_matches_the_mixed_second_energy_difference`). What IS in
/// doubt is the physical content of `χ_μ(R_N)χ_ν(R_N)`: the q-vSZP basis is a
/// MINIMAL VALENCE basis with no core `s` shell and no nuclear cusp, so the
/// contact density it evaluates at the nucleus is a smooth valence amplitude —
/// a model surrogate for `|ψ(0)|²`, not that quantity. The consequence is
/// systematic and measured: on H₂ at `r = 0.741 Å` the FC-only
/// `J(¹H,¹H) = 1.1625e3 Hz` against an experimental ≈280 Hz, i.e. 4.2× too
/// large.
///
/// A caller that sees only the number cannot tell those two statements apart,
/// so the statement is attached to the RESULT (every entry point pushes it
/// into [`SpinSpinCoupling::warnings`]) rather than left in prose that a CLI or
/// a Python dict would drop.
pub const FERMI_CONTACT_MODEL_CAVEAT: &str = "MODEL [j fc] the Fermi-contact channel is evaluated on the q-vSZP MINIMAL VALENCE basis, \
     which has no core s shell and no nuclear cusp: chi_mu(R_N)chi_nu(R_N) is a smooth valence \
     amplitude, a model surrogate for |psi(0)|^2 and not that quantity. The operator \
     normalization ((8pi/3)alpha^2, the +-1/2 spin factor, and the g_N^2 mu_N^2 E_h/h unit \
     chain) is arbitrated against a finite-FC-field UHF oracle with a Richardson ladder, so a \
     disagreement with experiment or with an all-electron reference is a LIMITATION OF THE \
     CONTACT DENSITY IN THIS MODEL, not an implementation error. Measured: H2 at r = 0.741 A \
     gives an FC-only J(1H,1H) of 1.16e3 Hz against an experimental ~280 Hz (4.2x); on water the \
     ONE-bond O-H contact coupling comes out 16x SMALLER than the TWO-bond H-H one, so the O-H \
     coupling is PSO-dominated in this model - the contact density is suppressed on the heavy \
     atom, where a valence 2s amplitude stands in for a core-containing |psi(0)|^2. \
     [experimental]";

/// One channel's contribution — a value or a TYPED absence, never a zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChannelValue {
    /// The channel was computed.
    Computed(f64),
    /// The channel is deferred; `stage` owns it and `reason` says what is
    /// missing. A `J` containing one of these is INCOMPLETE and must say so
    /// ([`AtomPairCoupling::is_complete`]).
    Deferred {
        /// The roadmap stage that owns the channel.
        stage: &'static str,
        /// What is missing.
        reason: &'static str,
    },
}

impl ChannelValue {
    /// The value, or `None` for a deferred channel. Deliberately NOT a
    /// `unwrap_or(0.0)`: summing a deferred channel as zero is the failure
    /// mode this enum exists to make impossible.
    pub fn value(self) -> Option<f64> {
        match self {
            Self::Computed(value) => Some(value),
            Self::Deferred { .. } => None,
        }
    }
}

/// The per-channel 3×3 REDUCED coupling tensors of one ordered pair, in
/// atomic units.
///
/// # Index order
///
/// `k[α][β] = ∂²E/∂m_{N,α}∂m_{N',β}` — the FIRST index belongs to the PROBE
/// nucleus `N` ([`AtomPairCoupling::atoms`]`.0`), the second to the SOURCE
/// `N'` (`.1`). The tensor is NOT symmetric in `(α, β)` in general: the PSO
/// channel carries a genuine antisymmetric part, which
/// [`Self::antisymmetry`] reports rather than averaging away.
///
/// # Why the cross term is a field of its own
///
/// FC and SD are the SAME triplet perturbation family (both are `S·(…)·m`), so
/// the second derivative of the energy contains the two CROSS terms
/// `⟨⟨FC_N; SD_{N'}⟩⟩ + ⟨⟨SD_N; FC_{N'}⟩⟩` as well as the two diagonal ones.
/// In a closed shell the same spin response acts on all three spin
/// components. Its contraction with the traceless SD operator gives a
/// traceless cross term. For a polarized reference the longitudinal and
/// transverse responses differ, and the cross term can contribute to
/// both the isotropic coupling and the anisotropy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingTensors {
    /// Fermi contact. Exactly `δ_αβ K^FC` for a closed-shell reference: the
    /// triplet degeneracy makes the `s_z` response supply every Cartesian
    /// component, so the FC–FC tensor has no anisotropy at all.
    pub fc: [[f64; 3]; 3],
    /// The FC–SD cross term, `⟨⟨FC_{N,α}; SD_{N',β}⟩⟩ + ⟨⟨SD_{N,α}; FC_{N',β}⟩⟩`
    /// Traceless in the closed-shell limit.
    pub fc_sd_cross: [[f64; 3]; 3],
    /// Spin dipole, `Σ_c ⟨⟨SD^N_{cα}; SD^{N'}_{cβ}⟩⟩`.
    pub sd: [[f64; 3]; 3],
    /// Paramagnetic spin–orbit, `⟨Φ^{N,α}, A^{N',β}⟩`.
    pub pso: [[f64; 3]; 3],
    /// Diamagnetic spin–orbit,
    /// `α⁴ ∫ρ [δ_αβ(r_N·r_{N'}) − r_{N',α} r_{N,β}]/(r_N³ r_{N'}³)`.
    pub dso: [[f64; 3]; 3],
}

impl CouplingTensors {
    /// `K^FC + K^{FC–SD} + K^SD + K^PSO + K^DSO`, component by component.
    pub fn total(&self) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for (alpha, row) in out.iter_mut().enumerate() {
            for (beta, value) in row.iter_mut().enumerate() {
                *value = compensated_sum([
                    self.fc[alpha][beta],
                    self.fc_sd_cross[alpha][beta],
                    self.sd[alpha][beta],
                    self.pso[alpha][beta],
                    self.dso[alpha][beta],
                ]);
            }
        }
        out
    }

    /// `⅓ tr K_total` in a.u. — the same isotropic number
    /// [`AtomPairCoupling::reduced_total_au`] sums channel by channel,
    /// including the FC–SD cross term.
    pub fn isotropic(&self) -> f64 {
        tensor_trace_third(&self.total())
    }

    /// The anisotropy `K_33 − ½(K_11 + K_22)` of the SYMMETRIC part of
    /// `K_total`, with the principal values ordered `K_11 ≤ K_22 ≤ K_33`, in
    /// a.u. — the same convention
    /// [`crate::magnetic::AtomShielding::anisotropy_ppm`] uses for `σ`, so the
    /// two magnetic observables of this crate are read the same way.
    pub fn anisotropy(&self) -> f64 {
        crate::magnetic::shielding::symmetric_anisotropy(self.total())
    }

    /// `max_{αβ} |K_total,αβ − K_total,βα|` in a.u. — the size of the
    /// antisymmetric part. Exchange of the two nuclei transposes the tensor.
    pub fn antisymmetry(&self) -> f64 {
        let total = self.total();
        let mut worst = 0.0_f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                worst = worst.max((total[alpha][beta] - total[beta][alpha]).abs());
            }
        }
        worst
    }

    /// `max_{αβ} |K_αβ|` over every channel and component — the SCALE a gate
    /// compares a residual against, so no comparison can pass on two zeros.
    pub fn scale(&self) -> f64 {
        [&self.fc, &self.fc_sd_cross, &self.sd, &self.pso, &self.dso]
            .iter()
            .flat_map(|tensor| tensor.iter())
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |best, value| best.max(value.abs()))
    }
}

/// `⅓ tr t`.
fn tensor_trace_third(t: &[[f64; 3]; 3]) -> f64 {
    compensated_sum([t[0][0], t[1][1], t[2][2]]) / 3.0
}

/// The four-channel breakdown of one nucleus pair's coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomPairCoupling {
    /// The two atom indices, `(N, N')`.
    pub atoms: (usize, usize),
    /// The tabulated isotopes used for the unit chain, `None` when the
    /// element has no magnetic isotope in [`default_isotope`] (then `j_hz` is
    /// `None` too — a typed skip, never a zero).
    pub isotopes: (Option<Isotope>, Option<Isotope>),
    /// Fermi contact.
    pub fc: ChannelValue,
    /// Spin dipole.
    pub sd: ChannelValue,
    /// Paramagnetic spin–orbit.
    pub pso: ChannelValue,
    /// Diamagnetic spin–orbit (a frozen expectation value, no response).
    pub dso: ChannelValue,
    /// The isotropic coupling in Hz, `Some` only when EVERY channel is
    /// computed and both isotopes are tabulated.
    pub j_hz: Option<f64>,
    /// The per-channel 3×3 tensors, `None` from a route that has no tensor to
    /// report — a TYPED absence, never a matrix of zeros.
    ///
    /// [`fermi_contact_couplings`] returns `None`: it runs on OPEN shells too,
    /// where only the collinear `z` component of the triplet response exists
    /// (the transverse ones are a spin-flip problem,
    /// [`crate::spin::noncollinear`]), so a full Cartesian tensor would be a
    /// claim that route cannot make. [`spin_spin_couplings`] returns `Some`.
    pub tensors: Option<CouplingTensors>,
}

impl AtomPairCoupling {
    /// `true` when all four channels are computed.
    pub fn is_complete(&self) -> bool {
        [self.fc, self.sd, self.pso, self.dso]
            .iter()
            .all(|channel| channel.value().is_some())
    }

    /// The reduced coupling in a.u., `Some` only when the pair is complete.
    pub fn reduced_total_au(&self) -> Option<f64> {
        if !self.is_complete() {
            return None;
        }
        if let Some(tensors) = self.tensors {
            return Some(tensors.isotropic());
        }
        Some(compensated_sum([self.fc.value()?, self.sd.value()?, self.pso.value()?, self.dso.value()?]))
    }

    /// The FULL coupling TENSOR in hertz, `J_αβ`, `Some` only when the pair
    /// carries [`Self::tensors`] and both isotopes are tabulated.
    ///
    /// The unit chain is [`reduced_coupling_to_hz`] applied component by
    /// component — it is linear in `K`, so there is nothing tensorial about
    /// it, and writing it out here keeps the Hz conversion in one place.
    pub fn j_tensor_hz(&self) -> Option<[[f64; 3]; 3]> {
        let tensors = self.tensors?;
        let (Some(first), Some(second)) = self.isotopes else {
            return None;
        };
        let reduced = tensors.total();
        let mut out = [[0.0_f64; 3]; 3];
        for (alpha, row) in out.iter_mut().enumerate() {
            for (beta, value) in row.iter_mut().enumerate() {
                *value =
                    reduced_coupling_to_hz(reduced[alpha][beta], first.g_factor, second.g_factor);
            }
        }
        Some(out)
    }

    /// The ANISOTROPY `ΔJ = J_33 − ½(J_11 + J_22)` in hertz (the symmetric
    /// part's principal values, ascending — [`CouplingTensors::anisotropy`]).
    pub fn j_anisotropy_hz(&self) -> Option<f64> {
        Some(crate::magnetic::shielding::symmetric_anisotropy(self.j_tensor_hz()?))
    }
}

/// Indirect nuclear spin–spin couplings, with the design §2.2 reporting
/// contract.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinSpinCoupling {
    /// One entry per nucleus pair.
    pub pairs: Vec<AtomPairCoupling>,
    /// Whether every `U^N` solve converged.
    pub converged: bool,
    /// Solver warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
    /// The DSO channel's grid-convergence report — `Some` exactly when the
    /// DSO channel was computed (it is a quadrature, and design §8.3 requires
    /// its convergence to travel with it).
    pub dso_grid: Option<DsoGridReport>,
}

impl SpinSpinCoupling {
    /// `max |K^FC_{NN'} − K^FC_{N'N}|` over the pairs present in both orders,
    /// in ATOMIC UNITS — the design §9.2 symmetry gate on the one channel this
    /// module computes.
    ///
    /// [`Self::symmetry_residual`] is about `J` and therefore only sees
    /// COMPLETE pairs; while three of the four channels are deferred there is
    /// no `J`, and a symmetry residual that silently skipped every pair would
    /// be the vacuous gate design §15 warns about. This one reads the FC
    /// channel directly.
    ///
    /// Returns `None` when fewer than two ordered pairs carry a computed FC
    /// value, so "nothing to compare" is a typed absence rather than a `0.0`.
    pub fn fermi_contact_symmetry_residual(&self) -> Option<f64> {
        let mut worst: Option<f64> = None;
        for pair in &self.pairs {
            let (n, m) = pair.atoms;
            if n == m {
                continue;
            }
            let Some(forward) = pair.fc.value() else {
                continue;
            };
            for other in &self.pairs {
                if other.atoms == (m, n)
                    && let Some(backward) = other.fc.value()
                {
                    let diff = (forward - backward).abs();
                    worst = Some(worst.map_or(diff, |w: f64| w.max(diff)));
                }
            }
        }
        worst
    }

    /// `max |K^FC|` over the computed pairs — the SCALE, so a gate can assert
    /// that the FC channel is RESOLVABLY nonzero before comparing residuals
    /// against it (design §15). `None` when nothing was computed.
    pub fn fermi_contact_scale(&self) -> Option<f64> {
        self.pairs
            .iter()
            .filter_map(|pair| pair.fc.value())
            .map(f64::abs)
            .fold(None, |best: Option<f64>, v| {
                Some(best.map_or(v, |b| b.max(v)))
            })
    }
}

impl AtomPairCoupling {
    /// The FERMI-CONTACT CHANNEL ALONE in hertz — deliberately NOT `j_hz`.
    ///
    /// `j_hz` stays `None` while SD, PSO and DSO are deferred, because a
    /// three-channels-missing number reported as `J` is exactly the failure
    /// [`ChannelValue`] exists to prevent. This accessor is the honest partial
    /// quantity: it says FERMI CONTACT in its name, and it is `None` unless
    /// the FC channel was computed AND both isotopes are tabulated.
    ///
    /// For a one-bond H–H coupling FC dominates, so the value is an
    /// order-of-magnitude anchor — `[experimental]`, like every physical
    /// number this track reports.
    pub fn fermi_contact_only_j_hz(&self) -> Option<f64> {
        let k = self.fc.value()?;
        let (Some(first), Some(second)) = self.isotopes else {
            return None;
        };
        Some(reduced_coupling_to_hz(k, first.g_factor, second.g_factor))
    }
}

impl SpinSpinCoupling {
    /// `max |J_{NN'} − J_{N'N}|` over the pairs present in both orders —
    /// design §9.2's exact symmetry gate, computable from the result rather
    /// than re-derived by a test.
    ///
    /// Pairs whose coupling is incomplete are skipped: an incomplete `J` has
    /// no value to compare, and treating it as zero would make the residual
    /// look better the less was computed.
    pub fn symmetry_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for pair in &self.pairs {
            let (n, m) = pair.atoms;
            let Some(forward) = pair.j_hz else { continue };
            for other in &self.pairs {
                if other.atoms == (m, n)
                    && let Some(backward) = other.j_hz
                {
                    worst = worst.max((forward - backward).abs());
                }
            }
        }
        worst
    }
}

/// `α²` — the SPIN-DIPOLE AO prefactor, in the SAME convention as
/// [`FERMI_CONTACT_PREFACTOR`] (SI-based atomic units with `μ₀/4π = α²`,
/// `g_e = 2` folded in exactly as the contact term folds it):
///
/// ```text
///   H_FC = (8π/3) α² δ(r_N) S·m_N ,     H_SD = α² Σ_{c,a} S_c SD^N_{ca} m_{N,a} ,
/// ```
///
/// with `SD^N` the TRACELESS spin-dipole operator of
/// [`crate::formula::coulomb::spin_dipole_matrices`] (the principal-value
/// point dipole: the contact part lives in `H_FC` only, so nothing is counted
/// twice — the decomposition [`crate::magnetic::shielding`] pins).
pub const SPIN_DIPOLE_PREFACTOR: f64 =
    crate::magnetic::giao::FINE_STRUCTURE_CONSTANT * crate::magnetic::giao::FINE_STRUCTURE_CONSTANT;

/// `α²` — the PARAMAGNETIC SPIN–ORBIT prefactor: with `A_N = α² m_N × r_N / r_N³`
/// in `½(p + A)²` (the same units), `H_PSO = α² m_N·(r_N × p)/r_N³
/// = −i α² m_N·PSO^N` with `PSO^N = ⟨μ|(r_N × ∇)/r_N³|ν⟩`.
pub const PARAMAGNETIC_SPIN_ORBIT_PREFACTOR: f64 = SPIN_DIPOLE_PREFACTOR;

/// `α⁴` — the DIAMAGNETIC SPIN–ORBIT prefactor: the cross term `A_N·A_N'` of
/// `½(p + A_N + A_N')²` is
/// `α⁴ Σ_αβ m_{N,α} m_{N',β} [δ_αβ (r_N·r_N') − r_{N',α} r_{N,β}] / (r_N³ r_N'³)`.
pub const DIAMAGNETIC_SPIN_ORBIT_PREFACTOR: f64 = SPIN_DIPOLE_PREFACTOR * SPIN_DIPOLE_PREFACTOR;

/// The grid-convergence report of the two-centre DSO channel (design §8.3: the
/// quadrature is reported with its own convergence, never as if it were
/// exact).
#[derive(Clone, Debug, PartialEq)]
pub struct DsoGridReport {
    /// One entry per ladder level, coarse to fine.
    pub levels: Vec<DsoGridLevelValue>,
    /// `max_{N≠N'} |K^DSO_iso(finest) − K^DSO_iso(previous level)|` in a.u.
    pub max_change_au: f64,
    /// `max_{N≠N'} |K^DSO_iso|` at the finest level, in a.u. — the scale the
    /// change is to be read against.
    pub scale_au: f64,
}

/// One ladder level of [`DsoGridReport`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsoGridLevelValue {
    /// The resolution.
    pub level: crate::magnetic::quadrature::GridLevel,
    /// Non-zero-weight points.
    pub points: usize,
    /// `|∫ρ − N_el| / N_el` on this grid — the quadrature's own sanity check
    /// against the state it integrates.
    pub electron_count_error: f64,
    /// `max_{N≠N'} |K^DSO_iso|` on this grid, a.u.
    pub max_abs_au: f64,
}

/// Index of the unordered Cartesian pair `(c, a)` in the six-component
/// symmetric storage `(xx, xy, xz, yy, yz, zz)`.
fn symmetric_pair_index(c: usize, a: usize) -> usize {
    let (lo, hi) = if c <= a { (c, a) } else { (a, c) };
    match (lo, hi) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

/// Indirect molecular nuclear spin–spin coupling in the four Ramsey channels.
/// The zero-frequency linear-response decomposition follows
/// [Vahtras et al.](https://doi.org/10.1063/1.462654).
///
/// | channel | operator | route |
/// |---|---|---|
/// | FC | `½·(8π/3)α² χ_μ(R_N)χ_ν(R_N)` (±½ per spin) | triplet response ([`fermi_contact_couplings_with_config`]) |
/// | SD | `½·α² SD^N_{ca}` (±½ per spin), six components per nucleus | triplet response, `K = (1/3) Σ_{α,c} Tr[ΔP^{(N',cα)} ½α² SD^N_{cα}]` |
/// | PSO | `−iα² PSO^N_β` | the IMAGINARY (anti-Hermitian) response, exchange-only kernel — the sector [`crate::magnetic::susceptibility`] arbitrated against the finite-`B` oracle; `K = (1/3) Σ_α ⟨Φ^{Nα}, A^{N'α}⟩` |
/// | DSO | `α⁴[δ(r_N·r_N') − r_{N',α} r_{N,β}]/(r_N³ r_N'³)` | frozen `Tr[P₀h]`, Becke quadrature ([`crate::magnetic::quadrature`]) on the finest level of [`crate::magnetic::quadrature::GridLevel::LADDER`], with the ladder's convergence in [`SpinSpinCoupling::dso_grid`] |
///
/// Only ORDERED DISTINCT pairs are returned (`N ≠ N'`): the DSO operator of a
/// nucleus with itself is not integrable (`∝ 1/r⁴`), and `J_NN` is not an
/// observable. Both orders are computed from independent arithmetic and
/// [`SpinSpinCoupling::symmetry_residual`] reads the Maxwell relation off the
/// result, never imposed.
///
/// The closed-shell triplet degeneracy is what makes the collinear `s_z`
/// response supply every Cartesian component of SD (design §9.2). The FC–SD cross
/// term is traceless and does not enter the isotropic `J` — but it does enter
/// the TENSOR, where on water it is the largest single component, so
/// [`CouplingTensors`] keeps it.
///
/// For collinear UHF, FC and SD along the spin axis use the coupled
/// longitudinal response at fixed spin occupations. FC and SD in the two
/// perpendicular spin directions use the spin-flip Hessian with the total
/// spin direction held along Cartesian z. The constraint removes the
/// uniform spin rotation, which has zero restoring force. The nuclear
/// moment probes and tensor indices remain Cartesian in both cases. PSO
/// uses the sum of the two imaginary exchange responses and DSO the total
/// density. This is an electronic response within a fixed reference.
/// The thermal spin-multiplet enhancement is a separate contribution
/// described by [Cherry et al.](https://doi.org/10.1021/acs.jctc.6b01080).
///
/// # How each channel is gated, and why DSO is gated differently
///
/// FC, SD and PSO each have a RESPONSE leg, so each has a finite-field oracle
/// with a Richardson ladder: a mirrored real field for FC and SD
/// (`the_fermi_contact_coupling_matches_a_finite_fc_field_uhf_calculation`,
/// `the_spin_dipole_coupling_matches_a_finite_sd_field_uhf_calculation`) and a
/// finite IMAGINARY field converged through the complex SCF for PSO
/// (`the_pso_coupling_matches_a_finite_imaginary_field_complex_scf`). The
/// FC–SD CROSS term has one too, through both fields at once
/// (`the_fc_sd_cross_term_matches_a_finite_field_calculation`), because its
/// structural gates constrain its shape and not its scale.
///
/// DSO has NO response leg: it is `Tr[P₀ h^DSO]` at the frozen ground-state
/// density, and `h^DSO` is exactly bilinear in the two moments. Differencing
/// the energy with respect to those moments would therefore re-evaluate the
/// same product of the same quadrature — an FD oracle for it would be the
/// analytic expression with extra rounding, not an independent check, and this
/// module does not ship one pretending otherwise. What DSO is gated by
/// instead, all measured: the three-level grid ladder with its own
/// electron-count check ([`DsoGridReport`]), the rotational COVARIANCE of all
/// nine components
/// (`the_full_j_coupling_tensors_are_rotationally_covariant`), the TRANSPOSED
/// Maxwell relation `K_{NN',αβ} = K_{N'N,βα}` computed from independent
/// accumulators, and rigid-translation invariance.
///
/// # Errors
///
/// - [`GxtbError::NotImplemented`] for a broken-symmetry zero-net-spin
///   reference, whose rotation requires a local moment constraint;
/// - the periodic / `kT > 0` refusals of the spin response, and any solver
///   failure.
pub fn spin_spin_couplings(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<SpinSpinCoupling> {
    spin_spin_couplings_with_config(
        parameters,
        generated,
        options,
        &ResponseSolverConfig::default(),
    )
}

/// [`spin_spin_couplings`] with explicit solver controls.
pub fn spin_spin_couplings_with_config(
    _parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<SpinSpinCoupling> {
    use crate::magnetic::quadrature::{GridLevel, MolecularGrid};
    use crate::magnetic::susceptibility::{
        ImaginaryResponse, ImaginarySector, UnrestrictedImaginarySector,
        assert_imaginary_sector_is_exchange_only, imaginary_sector_shell_charges,
    };
    use crate::response::assembly_2np1::unrestricted_system;
    use crate::spin::magnon::MagnonOperator;

    let unrestricted = generated.unrestricted_scf.is_some();
    let molecule = generated.scc_potential.molecule.clone();
    let natoms = molecule.len();

    // (1) Fermi contact — the existing, gated channel. The LEG (operators plus
    //     the spin response to each of them) is kept, not just the contracted
    //     scalars: the FC–SD cross term of the tensor contracts the FC response
    //     against the SD operators and vice versa, and re-solving for it would
    //     be a second answer to the same question.
    let fc_leg = fermi_contact_leg(generated, options, solver_config)?;
    let mut converged = fc_leg.report.converged;
    let mut warnings = fc_leg.report.warnings.clone();
    warnings.push(FERMI_CONTACT_MODEL_CAVEAT.to_string());
    let mut worst_residual = fc_leg.report.max_residual;
    let mut worst_iterations = fc_leg.report.iterations;

    // The integrals live in the AO basis the state ACTUALLY lives in.
    let shells = crate::formula::coulomb::coulomb_basis_from_potential(&generated.scc_potential)?;
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("J needs the converged density".to_string()))?
        .clone();

    // (2) Spin dipole — six symmetric components per nucleus, one triplet
    //     solve each.
    let mut sd_operators: Vec<Matrix> = Vec::with_capacity(6 * natoms);
    for atom in molecule.atoms() {
        let tensor = crate::formula::coulomb::spin_dipole_matrices(&shells, atom.position)?;
        for c in 0..3 {
            for a in c..3 {
                sd_operators
                    .push(tensor[c][a].scaled(FERMI_CONTACT_SPIN_FACTOR * SPIN_DIPOLE_PREFACTOR));
            }
        }
    }
    let sd_response = spin_mirrored_response(
        generated,
        options,
        &sd_operators,
        &|index| {
            format!(
                "spin-dipole moment on atom {} component {}",
                index / 6,
                index % 6
            )
        },
        solver_config,
    )?;
    converged &= sd_response.report.converged;
    worst_residual = worst_residual.max(sd_response.report.max_residual);
    worst_iterations = worst_iterations.max(sd_response.report.iterations);
    warnings.extend(sd_response.report.warnings.iter().cloned());
    let mut sd_spin_response: Vec<Matrix> = Vec::with_capacity(sd_operators.len());
    for index in 0..sd_operators.len() {
        let mut delta = sd_response.dp_alpha[index].clone();
        delta.add_scaled_assign(&sd_response.dp_beta[index], -1.0)?;
        sd_spin_response.push(delta);
    }
    let transverse = if unrestricted {
        let operator = MagnonOperator::from_converged_uhf(generated)?;
        let moment_operators: Vec<&Matrix> = fc_leg.operators.iter().chain(&sd_operators).collect();
        let (mut response, report) = operator.fixed_direction_ao_responses(
            &generated.scc_potential,
            &moment_operators,
            solver_config,
        )?;
        converged &= operator.reference_converged && report.converged;
        worst_residual = worst_residual.max(report.max_residual);
        if !operator.reference_converged {
            worst_residual = worst_residual.max(operator.stationarity_residual);
            warnings.push(format!(
                "WARNING [scf] UHF reference for J did not converge, residual {:.3e}",
                operator.stationarity_residual
            ));
        }
        worst_iterations = worst_iterations.max(report.iterations);
        warnings.extend(report.warnings);
        warnings.push(
            "MODEL [J] collinear UHF electronic response at fixed spin populations and total \
             spin direction along Cartesian z. The transverse spin-flip solve constrains \
             the integrated x and y spin response to zero. Thermal spin-multiplet \
             enhancement requires a separate paramagnetic model"
                .to_string(),
        );
        let sd = response.split_off(natoms);
        Some((response, sd))
    } else {
        None
    };

    // (3) Paramagnetic spin–orbit — three imaginary solves per nucleus.
    assert_imaginary_sector_is_exchange_only()?;
    let charges = imaginary_sector_shell_charges(generated, options, &density)?;
    let mut pso_phi: Vec<Matrix> = Vec::with_capacity(3 * natoms);
    let mut pso_response: Vec<Matrix> = Vec::with_capacity(3 * natoms);
    for atom in molecule.atoms() {
        let pso = crate::formula::coulomb::pso_matrices(&shells, atom.position)?;
        for block in &pso {
            pso_phi.push(block.scaled(-PARAMAGNETIC_SPIN_ORBIT_PREFACTOR));
        }
    }
    let mut record_pso = |response: ImaginaryResponse| {
        converged &= response.converged;
        worst_residual = worst_residual.max(response.residual);
        worst_iterations = worst_iterations.max(response.iterations);
        warnings.extend(response.warnings);
        pso_response.push(response.density);
    };
    let pso_label = |index| format!("PSO moment on atom {} axis {}", index / 3, index % 3);
    if unrestricted {
        let ucphf = unrestricted_system(generated)?;
        let sector = UnrestrictedImaginarySector::new(generated, &ucphf, charges, *solver_config)?;
        for (index, phi) in pso_phi.iter().enumerate() {
            let [mut alpha, beta] = sector.solve([phi, phi], None, &pso_label(index))?;
            alpha.density.add_assign(&beta.density)?;
            record_pso(alpha);
        }
    } else {
        let sector = ImaginarySector::new(generated, charges, *solver_config)?;
        for (index, phi) in pso_phi.iter().enumerate() {
            record_pso(sector.solve(phi, None, &pso_label(index))?);
        }
    }

    // (4) Diamagnetic spin–orbit — the frozen expectation value, by
    //     quadrature on the whole ladder so its convergence is REPORTED.
    let electrons = generated
        .electronic_state
        .electron_count
        .ok_or_else(|| GxtbError::InvalidInput("J needs the electron count".to_string()))?
        as f64;
    let evaluator = crate::formula::coulomb::AoPointEvaluator::new(&shells)?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut ladder: Vec<DsoGridLevelValue> = Vec::with_capacity(GridLevel::LADDER.len());
    let mut dso_levels: Vec<Vec<f64>> = Vec::with_capacity(GridLevel::LADDER.len());
    let mut dso_tensors: Vec<[[f64; 3]; 3]> = Vec::new();
    for level in GridLevel::LADDER {
        let grid = MolecularGrid::becke(&molecule, level)?;
        // [0] = ∫ρ; [1 + 9(N·nat + N') + 3α + β] = ∫ρ b_α a_β/(|a|³|b|³) with
        // `a = r − R_N` and `b = r − R_N'`. The isotropic piece is the TRACE of
        // that block (`Σ_γ M_γγ = ∫ρ (a·b)/(|a|³|b|³)`), so nine accumulators
        // per ordered pair carry both the tensor and the scalar — there is no
        // second, independently rounded, scalar integral to drift from it.
        let integral = grid.integrate(1 + 9 * natoms * natoms, |point, weight, acc| {
            let values = evaluator.values(point);
            let mut rho = 0.0;
            for (mu, &v_mu) in values.iter().enumerate() {
                if v_mu == 0.0 {
                    continue;
                }
                let mut row = 0.0;
                for (nu, &v_nu) in values.iter().enumerate() {
                    row += density[(mu, nu)] * v_nu;
                }
                rho += v_mu * row;
            }
            if rho == 0.0 {
                return;
            }
            let wr = weight * rho;
            acc[0] += wr;
            let mut vectors = Vec::with_capacity(natoms);
            for center in &positions {
                let d = [
                    point[0] - center[0],
                    point[1] - center[1],
                    point[2] - center[2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let inverse_r3 = 1.0 / (r2 * r2.sqrt());
                vectors.push((d, inverse_r3));
            }
            for n in 0..natoms {
                for m in 0..natoms {
                    if n == m {
                        continue;
                    }
                    let (a, ia) = vectors[n];
                    let (b, ib) = vectors[m];
                    let weightr3 = wr * ia * ib;
                    let base = 1 + 9 * (n * natoms + m);
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            acc[base + 3 * alpha + beta] += weightr3 * b[alpha] * a[beta];
                        }
                    }
                }
            }
        });
        let mut iso = vec![0.0_f64; natoms * natoms];
        let mut tensors = vec![[[0.0_f64; 3]; 3]; natoms * natoms];
        let mut max_abs = 0.0_f64;
        for n in 0..natoms {
            for m in 0..natoms {
                if n != m {
                    let base = 1 + 9 * (n * natoms + m);
                    let contraction = integral[base] + integral[base + 4] + integral[base + 8];
                    let mut tensor = [[0.0_f64; 3]; 3];
                    for (alpha, row) in tensor.iter_mut().enumerate() {
                        for (beta, value) in row.iter_mut().enumerate() {
                            let delta = if alpha == beta { contraction } else { 0.0 };
                            *value = DIAMAGNETIC_SPIN_ORBIT_PREFACTOR
                                * (delta - integral[base + 3 * alpha + beta]);
                        }
                    }
                    let value = tensor_trace_third(&tensor);
                    iso[n * natoms + m] = value;
                    tensors[n * natoms + m] = tensor;
                    max_abs = max_abs.max(value.abs());
                }
            }
        }
        dso_tensors = tensors;
        ladder.push(DsoGridLevelValue {
            level,
            points: grid.len(),
            electron_count_error: (integral[0] - electrons).abs() / electrons,
            max_abs_au: max_abs,
        });
        dso_levels.push(iso);
    }
    let finest = dso_levels.last().cloned().unwrap_or_default();
    let mut max_change = 0.0_f64;
    if dso_levels.len() >= 2 {
        let previous = &dso_levels[dso_levels.len() - 2];
        for (a, b) in finest.iter().zip(previous.iter()) {
            max_change = max_change.max((a - b).abs());
        }
    }
    let dso_grid = DsoGridReport {
        max_change_au: max_change,
        scale_au: ladder.last().map(|entry| entry.max_abs_au).unwrap_or(0.0),
        levels: ladder,
    };
    warnings.push(format!(
        "QUADRATURE [J dso] the diamagnetic spin-orbit channel is a Becke-grid integral on the \
         finest ladder level: max |K_DSO| = {:.3e} a.u., change from the previous level {:.3e} \
         a.u.",
        dso_grid.scale_au, dso_grid.max_change_au
    ));

    // (5) Assembly over ordered distinct pairs.
    let fc_response = |spin: usize| -> &[Matrix] {
        match (&transverse, spin) {
            (Some((transverse, _)), 0 | 1) => transverse,
            _ => &fc_leg.spin_response,
        }
    };
    let sd_response = |spin: usize| -> &[Matrix] {
        match (&transverse, spin) {
            (Some((_, transverse)), 0 | 1) => transverse,
            _ => &sd_spin_response,
        }
    };
    let mut pairs = Vec::with_capacity(natoms * natoms.saturating_sub(1));
    for probe in 0..natoms {
        for source in 0..natoms {
            if probe == source {
                continue;
            }
            // The spin response is diagonal in the spin components. In
            // UHF the two transverse components share a response and the
            // longitudinal component can differ.
            let longitudinal =
                fc_leg.spin_response[source].trace_product(&fc_leg.operators[probe])?;
            let transverse_fc = if let Some((response, _)) = &transverse {
                response[source].trace_product(&fc_leg.operators[probe])?
            } else {
                longitudinal
            };
            let mut fc_tensor = [[0.0_f64; 3]; 3];
            fc_tensor[0][0] = transverse_fc;
            fc_tensor[1][1] = transverse_fc;
            fc_tensor[2][2] = longitudinal;
            let k_fc = if unrestricted {
                tensor_trace_third(&fc_tensor)
            } else {
                longitudinal
            };

            // SD: `K^SD_αβ = Σ_c χ[SD^N_{cα}, SD^{N'}_{cβ}]`.
            let mut sd_tensor = [[0.0_f64; 3]; 3];
            for (alpha, row) in sd_tensor.iter_mut().enumerate() {
                for (beta, value) in row.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for c in 0..3 {
                        sum += sd_response(c)[source * 6 + symmetric_pair_index(c, beta)]
                            .trace_product(
                                &sd_operators[probe * 6 + symmetric_pair_index(c, alpha)],
                            )?;
                    }
                    *value = sum;
                }
            }
            let k_sd = tensor_trace_third(&sd_tensor);

            // FC–SD: the two cross terms of the SAME triplet family. Each side
            // contracts one channel's response with the other channel's probe,
            // so neither is the transpose of the other by construction.
            let mut cross_tensor = [[0.0_f64; 3]; 3];
            for (alpha, row) in cross_tensor.iter_mut().enumerate() {
                for (beta, value) in row.iter_mut().enumerate() {
                    let index = symmetric_pair_index(alpha, beta);
                    *value = sd_response(alpha)[source * 6 + index]
                        .trace_product(&fc_leg.operators[probe])?
                        + fc_response(beta)[source]
                            .trace_product(&sd_operators[probe * 6 + index])?;
                }
            }

            // PSO: `K^PSO_αβ = ⟨Φ^{N,α}, A^{N',β}⟩` — the imaginary sector's
            // real antisymmetric pair, which is why the tensor is NOT symmetric.
            let mut pso_tensor = [[0.0_f64; 3]; 3];
            for (alpha, row) in pso_tensor.iter_mut().enumerate() {
                for (beta, value) in row.iter_mut().enumerate() {
                    *value = pso_phi[probe * 3 + alpha]
                        .trace_product(&pso_response[source * 3 + beta])?;
                }
            }
            let k_pso = tensor_trace_third(&pso_tensor);

            let dso_tensor = dso_tensors[probe * natoms + source];
            let k_dso = finest[probe * natoms + source];
            let tensors = CouplingTensors {
                fc: fc_tensor,
                fc_sd_cross: cross_tensor,
                sd: sd_tensor,
                pso: pso_tensor,
                dso: dso_tensor,
            };
            let isotopes = (
                default_isotope(molecule.atoms()[probe].atomic_number),
                default_isotope(molecule.atoms()[source].atomic_number),
            );
            let total = tensors.isotropic();
            let j_hz = match isotopes {
                (Some(first), Some(second)) => Some(reduced_coupling_to_hz(
                    total,
                    first.g_factor,
                    second.g_factor,
                )),
                _ => None,
            };
            pairs.push(AtomPairCoupling {
                atoms: (probe, source),
                isotopes,
                fc: ChannelValue::Computed(k_fc),
                sd: ChannelValue::Computed(k_sd),
                pso: ChannelValue::Computed(k_pso),
                dso: ChannelValue::Computed(k_dso),
                j_hz,
                tensors: Some(tensors),
            });
        }
    }
    Ok(SpinSpinCoupling {
        pairs,
        converged,
        warnings,
        provenance: Provenance::from_convergence(converged, worst_residual, worst_iterations),
        dso_grid: Some(dso_grid),
    })
}

/// The `±½` spin factor design §9.2 attaches to the Fermi-contact operator.
///
/// [`fermi_contact_ao_operator`] deliberately leaves it out (see its docs), so
/// the perturbation the SOLVER sees is `½·h^FC` on the α channel and `−½·h^FC`
/// on β. Written as a named constant because it is the one factor that decides
/// whether the reduced coupling is right or four times too large.
pub const FERMI_CONTACT_SPIN_FACTOR: f64 = 0.5;

/// The Fermi-contact reduced couplings `K^FC_{NN'} = ∂²E/∂m_N∂m_{N'}` in
/// atomic units, for every ordered nucleus pair.
///
/// # What this is, and what it is NOT
///
/// It is the FC CHANNEL of design §9.2, computed the way §9.2 prescribes:
/// a real, Hermitian, Triplet perturbation `(±½)(8π/3)α²χ_μ(R_N)χ_ν(R_N)`
/// through the collinear spin response
/// ([`crate::spin::collinear::spin_mirrored_response`]), then
/// `K_{NN'} = Tr[P^{(N')}·(±½)h^FC_N]` as a 2n+1 contraction (`U^N` only, no
/// second-order amplitudes).
///
/// It is NOT `J`. SD, PSO and DSO stay [`ChannelValue::Deferred`], so every
/// returned pair has `is_complete() == false` and `j_hz == None`; the honest
/// partial number is [`AtomPairCoupling::fermi_contact_only_j_hz`].
/// [`spin_spin_couplings`] adds the remaining channels and the UHF transverse response.
///
/// # The matrix is built ASYMMETRICALLY
///
/// `K` is a mixed second derivative, so `K_{NN'} = K_{N'N}` is a Maxwell
/// relation. Both orders are computed independently (row `N` from the FC
/// probe, column `N'` from the response solve) and the equality is ASSERTED
/// by [`SpinSpinCoupling::fermi_contact_symmetry_residual`], never imposed.
///
/// # Errors
///
/// A periodic cell or `kT > 0` (typed, stage-named — see
/// [`crate::spin::collinear::spin_mirrored_response`]), and any solver
/// failure.
pub fn fermi_contact_couplings(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<SpinSpinCoupling> {
    fermi_contact_couplings_with_config(
        parameters,
        generated,
        options,
        &ResponseSolverConfig::default(),
    )
}

/// The Fermi-contact RESPONSE LEG: the spin-mirrored operators `½h^FC_N` and
/// the spin response `δP^α − δP^β` to each of them.
///
/// Split out of [`fermi_contact_couplings_with_config`] because
/// [`spin_spin_couplings_with_config`] needs BOTH halves, not the contracted
/// scalars: the FC–SD cross term of [`CouplingTensors`] contracts the FC
/// response against the SD operators and the SD response against the FC
/// operator. Solving the FC system twice — once for the scalar channel and
/// once for the cross term — would be two answers to the same question, so
/// there is one leg and both consumers read it.
struct FermiContactLeg {
    /// `½h^FC_N`, one per nucleus (the `±½` of design §9.2 with the α sign; the
    /// solver mirrors it onto β).
    operators: Vec<Matrix>,
    /// `δP^α − δP^β` for the perturbation on each nucleus.
    spin_response: Vec<Matrix>,
    /// The design §2.2 convergence report of the solve.
    report: crate::response::solver::ResponseReport,
}

fn fermi_contact_leg(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<FermiContactLeg> {
    let natoms = generated.scc_potential.molecule.len();
    let mut operators = Vec::with_capacity(natoms);
    for atom in 0..natoms {
        let raw = fermi_contact_ao_operator_from_state(generated, atom)?;
        if raw.nrows() != generated.ao_count {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Fermi-contact operator of atom {atom}"),
                expected: format!("{} AOs", generated.ao_count),
                actual: format!("{} AOs", raw.nrows()),
            });
        }
        operators.push(raw.scaled(FERMI_CONTACT_SPIN_FACTOR));
    }
    let response = spin_mirrored_response(
        generated,
        options,
        &operators,
        &|index| format!("Fermi-contact moment on atom {index}"),
        solver_config,
    )?;
    let mut spin_response = Vec::with_capacity(natoms);
    for index in 0..natoms {
        let mut delta = response.dp_alpha[index].clone();
        delta.add_scaled_assign(&response.dp_beta[index], -1.0)?;
        spin_response.push(delta);
    }
    Ok(FermiContactLeg {
        operators,
        spin_response,
        report: response.report,
    })
}

/// [`fermi_contact_couplings`] with explicit solver controls.
pub fn fermi_contact_couplings_with_config(
    _parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<SpinSpinCoupling> {
    let molecule = generated.scc_potential.molecule.clone();
    let natoms = molecule.len();
    let leg = fermi_contact_leg(generated, options, solver_config)?;
    let mut pairs = Vec::with_capacity(natoms * natoms);
    for probe in 0..natoms {
        for source in 0..natoms {
            // K_{probe,source} = Tr[(δP_α − δP_β)^{(source)} · ½ h^FC_probe].
            let k = leg.spin_response[source].trace_product(&leg.operators[probe])?;
            pairs.push(AtomPairCoupling {
                atoms: (probe, source),
                isotopes: (
                    default_isotope(molecule.atoms()[probe].atomic_number),
                    default_isotope(molecule.atoms()[source].atomic_number),
                ),
                fc: ChannelValue::Computed(k),
                sd: ChannelValue::Deferred {
                    stage: "nuclear-moment perturbations and J coupling (design §9.2)",
                    reason: "spin::coupling::spin_spin_couplings computes the SD response",
                },
                pso: ChannelValue::Deferred {
                    stage: "nuclear-moment perturbations and J coupling (design §9.2)",
                    reason: "spin::coupling::spin_spin_couplings computes the PSO response",
                },
                dso: ChannelValue::Deferred {
                    stage: "nuclear-moment perturbations and J coupling (design §9.2)",
                    reason: "the two-centre Becke quadrature is assembled together with the \
                             response channels in spin::coupling::spin_spin_couplings",
                },
                // Three channels are missing, so there is no J. This `None`
                // is the whole reason `ChannelValue` exists.
                j_hz: None,
                // No tensor: this route also serves OPEN shells, where only
                // the collinear z component exists (see the field docs).
                tensors: None,
            });
        }
    }
    let mut warnings = leg.report.warnings.clone();
    warnings.push(FERMI_CONTACT_MODEL_CAVEAT.to_string());
    Ok(SpinSpinCoupling {
        pairs,
        converged: leg.report.converged,
        warnings,
        provenance: leg.report.provenance(),
        dso_grid: None,
    })
}

/// Which reference the FC response was taken around — forwarded so a caller
/// can report it without re-deriving the closed-/open-shell test.
pub fn coupling_reference(generated: &GeneratedScfState) -> SpinReference {
    if generated.electronic_state.alpha_density.is_some() {
        SpinReference::Unrestricted
    } else {
        SpinReference::ClosedShell
    }
}

/// The tabulated isotope for an element, forwarded so callers of this module
/// do not reach into the hyperfine module for the same table.
pub fn coupling_isotope(atomic_number: u8) -> Option<Isotope> {
    default_isotope(atomic_number)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::CoordinateUnit;

    fn parameters() -> ParameterStore {
        ParameterStore::from_path("data/parameters").expect("parameter fixture")
    }

    fn scf_options() -> GeneratedScfOptions {
        GeneratedScfOptions {
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        }
    }

    fn water_cation() -> Molecule {
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("fixture");
        Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet")
    }

    #[test]
    fn the_fc_operator_uses_the_converged_basis() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        for iterate in [false, true] {
            let options = GeneratedScfOptions {
                iterate_qvszp_basis_charges: iterate,
                ..scf_options()
            };
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let exact = fermi_contact_ao_operator_from_state(&state, 0).expect("state FC");
            let first_guess =
                fermi_contact_ao_operator(calculator.parameters(), &molecule, &options, 0)
                    .expect("first-guess FC");
            let deviation = exact.sub(&first_guess).expect("shape").max_abs();
            if iterate {
                assert!(
                    deviation > 1.0e-9 * exact.max_abs(),
                    "iterated basis must differ from its first guess: {deviation:e}"
                );
            } else {
                assert!(
                    deviation < 1.0e-12 * exact.max_abs(),
                    "state/initial basis conventions differ: {deviation:e}"
                );
            }
        }
    }

    /// Independent energy oracle for K_AB: four fully converged SCFs with
    /// both nuclear FC moments applied. Unlike the density-response oracle,
    /// this exercises E_pert = Tr[(P_alpha-P_beta) O] and the energy prefactor.
    /// An agreement only validates the implemented Hamiltonian, not the
    /// minimal-basis contact density against experiment.
    #[test]
    fn the_fc_coupling_matches_the_mixed_second_energy_difference() {
        use crate::spin::collinear::fd_reference::{displaced_spin_state, tight_scf_options};
        let calculator = GxtbCalculator::new(parameters());
        // Both restricted and genuinely unrestricted reference branches.
        for molecule in [dihydrogen(), water_cation()] {
            let options = GeneratedScfOptions {
                scf: tight_scf_options(&scf_options().scf),
                ..scf_options()
            };
            let mut state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let coupling = fermi_contact_couplings(calculator.parameters(), &mut state, &options)
                .expect("analytic FC");
            let analytic = coupling
                .pairs
                .iter()
                .find(|pair| pair.atoms == (0, 1))
                .and_then(|pair| pair.fc.value())
                .expect("pair");
            assert!(
                analytic.abs() > 1.0e-11,
                "nonzero pair required: {analytic:e}"
            );
            let left = fermi_contact_ao_operator_from_state(&state, 0)
                .expect("left")
                .scaled(FERMI_CONTACT_SPIN_FACTOR);
            let right = fermi_contact_ao_operator_from_state(&state, 1)
                .expect("right")
                .scaled(FERMI_CONTACT_SPIN_FACTOR);
            let mut differences = Vec::new();
            for amplitude in [2.0e-3, 1.0e-3] {
                let a = amplitude / left.max_abs();
                let b = amplitude / right.max_abs();
                let mut mixed = 0.0;
                for sa in [-1.0, 1.0] {
                    for sb in [-1.0, 1.0] {
                        let mut operator = left.scaled(sa * a);
                        operator.add_scaled_assign(&right, sb * b).expect("shape");
                        let energy = displaced_spin_state(&mut state, &options.scf, &operator)
                            .energy_electronic;
                        mixed += sa * sb * energy;
                    }
                }
                differences.push(mixed / (4.0 * a * b));
            }
            let extrapolated = (4.0 * differences[1] - differences[0]) / 3.0;
            let relative = (analytic - extrapolated).abs() / analytic.abs();
            println!(
                "FC energy oracle: analytic {analytic:.12e}, steps {differences:?}, \
                Richardson {extrapolated:.12e}, relative error {relative:.3e}"
            );
            assert!(
                relative < 1.0e-6,
                "mixed energy derivative disagrees: {relative:e}"
            );
            let ratio = (analytic - differences[0]).abs() / (analytic - differences[1]).abs();
            assert!(
                (3.5..4.5).contains(&ratio),
                "energy difference must approach the analytic value quadratically: {ratio}"
            );
        }
    }

    /// The FC operator is exactly rank one and symmetric — it is an outer
    /// product `v vᵀ` by construction, and any deviation means the point
    /// values were not shared between the two indices.
    #[test]
    fn the_fermi_contact_operator_is_a_symmetric_rank_one_outer_product() {
        let molecule = water_cation();
        let options = scf_options();
        let operator =
            fermi_contact_ao_operator(&parameters(), &molecule, &options, 0).expect("FC operator");
        let n = operator.nrows();
        assert!(n > 1);
        for r in 0..n {
            for c in 0..n {
                assert_eq!(
                    operator[(r, c)].to_bits(),
                    operator[(c, r)].to_bits(),
                    "the FC operator must be exactly symmetric"
                );
            }
        }
        // Rank one: every 2x2 minor vanishes.
        let scale = operator.max_abs();
        assert!(scale > 0.0, "the FC operator vanished entirely");
        let mut worst = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                let minor =
                    operator[(0, 0)] * operator[(r, c)] - operator[(0, c)] * operator[(r, 0)];
                worst = worst.max(minor.abs());
            }
        }
        // Threshold: 1e-12 relative to scale^2 — an exact algebraic identity
        // for an outer product, so this is pure f64 rounding.
        assert!(
            worst / (scale * scale) <= 1.0e-12,
            "the FC operator is not rank one (worst 2x2 minor {worst:e})"
        );
    }

    /// The CROSS-GATE that keeps the two consumers of the contact density
    /// together: `Tr(ΔP·h^FC)/(8π/3 α²)` must be the spin density at the
    /// nucleus that computes by its own route.
    ///
    /// This is what makes the FC operator trustworthy without a J-coupling
    /// reference number: it is the same physical quantity the landed
    /// hyperfine module already gates against a quadrature of the AO values.
    #[test]
    fn the_fermi_contact_operator_reproduces_the_point_value_spin_density() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = water_cation();
        let options = scf_options();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water cation SCF");
        let densities = (
            state.electronic_state.alpha_density.as_ref(),
            state.electronic_state.beta_density.as_ref(),
        );
        let (Some(alpha), Some(beta)) = densities else {
            panic!("the doublet fixture must carry alpha/beta densities");
        };
        let spin_density = alpha.sub(beta).expect("same shape");
        let reference = crate::magnetic::hyperfine::spin_density_at_nuclei(
            calculator.parameters(),
            &molecule,
            &options,
            &state.electronic_state,
        )
        .expect("spin densities");
        // NON-VACUITY (design §15 / audit), asserted BEFORE the loop: the
        // `expected.abs().max(1.0e-12)` denominator below turns a zero contact
        // density from a NaN into a pass, so an all-zero `reference` would let
        // this gate agree with anything. Measured on the doublet water cation:
        // max |ρ_spin(R_N)| = 7.050918e-2 a.u.
        let contact_scale = reference
            .iter()
            .fold(0.0_f64, |best, value| best.max(value.abs()));
        println!("contact spin density: max |ρ| = {contact_scale:.6e} a.u.");
        assert!(
            contact_scale > 1.0e-4,
            "the reference contact spin density is not resolvably nonzero ({contact_scale:e}) — \
             the relative comparison below would pass on two zeros"
        );
        for atom in 0..molecule.len() {
            let operator =
                fermi_contact_ao_operator(calculator.parameters(), &molecule, &options, atom)
                    .expect("FC operator");
            let from_operator =
                spin_density.trace_product(&operator).expect("trace") / FERMI_CONTACT_PREFACTOR;
            let expected = reference[atom];
            let scale = expected.abs().max(1.0e-12);
            // Threshold: 1e-10 relative. The two routes differ only in the
            // summation ORDER of the same products, so this is far above the
            // observed drift and far below any structural mistake.
            assert!(
                (from_operator - expected).abs() / scale <= 1.0e-10,
                "atom {atom}: FC operator gives rho = {from_operator:e}, gives {expected:e}"
            );
        }
    }

    /// The unit chain, against an independently written expression and a
    /// hand-checkable magnitude.
    #[test]
    fn the_j_coupling_unit_chain_is_explicit() {
        // mu_N in a.u. = 0.5 / 1836.152673426 = 2.72313e-4.
        assert!(
            (NUCLEAR_MAGNETON_AU - 2.723_090_0e-4).abs() < 1.0e-8,
            "nuclear magneton drift: {NUCLEAR_MAGNETON_AU:e}"
        );
        // Unit reduced coupling with unit g-factors.
        let unit = reduced_coupling_to_hz(1.0, 1.0, 1.0);
        let independent = (0.5 / 1_836.152_673_426_f64).powi(2) * 6.579_683_920_499_9e15;
        assert!(
            (unit - independent).abs() / independent <= 1.0e-12,
            "{unit:e} vs {independent:e}"
        );
        // Bilinearity in the two g-factors, and the sign.
        let proton = default_isotope(1).expect("1H is tabulated").g_factor;
        let scaled = reduced_coupling_to_hz(1.0, proton, proton);
        assert!((scaled - unit * proton * proton).abs() / scaled.abs() <= 1.0e-14);
        assert!(reduced_coupling_to_hz(-1.0, proton, proton) < 0.0);
        println!(
            "J unit chain: K = 1 a.u. with g = g(1H) gives {scaled:.4e} Hz; the ~43 Hz of H2 \
             therefore corresponds to K ~ {:.2e} a.u.",
            43.0 / scaled
        );
    }

    /// Each channel fills its own design §2.1 row, and PSO is the one that
    /// differs — anti-Hermitian, singlet, exchange-only kernel.
    #[test]
    fn the_nuclear_moment_channels_fill_different_spec_rows() {
        use crate::response::perturbation::KernelSectors;
        let cases = [
            (
                NuclearMomentChannel::FermiContact,
                OperatorParity::Hermitian,
                PerturbationSpin::Triplet,
                KernelSectors::Full,
            ),
            (
                NuclearMomentChannel::SpinDipole,
                OperatorParity::Hermitian,
                PerturbationSpin::Triplet,
                KernelSectors::Full,
            ),
            (
                NuclearMomentChannel::ParamagneticSpinOrbit,
                OperatorParity::AntiHermitian,
                PerturbationSpin::Singlet,
                KernelSectors::ExchangeOnly,
            ),
        ];
        for (channel, parity, spin, sectors) in cases {
            let perturbation = NuclearMomentPerturbation {
                atom: 1,
                axis: 2,
                channel,
            };
            assert_eq!(perturbation.parity(), parity, "{channel:?} parity");
            assert_eq!(perturbation.spin(), spin, "{channel:?} spin");
            assert_eq!(perturbation.scalar(), ScalarKind::Real);
            assert_eq!(perturbation.k_coupling(), KCoupling::Molecular);
            assert!(!perturbation.has_overlap_response(), "{channel:?} S^(m)");
            assert_eq!(
                perturbation.kernel_sectors(),
                sectors,
                "{channel:?}: the kernel sector must follow from the PARITY"
            );
            assert_eq!(
                perturbation.id(),
                PerturbationId::NuclearMoment { atom: 1, axis: 2 }
            );
        }
    }

    /// Every channel's `first_order` refuses with a typed, stage-named
    /// deferral, and the density partner is a STRUCTURAL zero rather than a
    /// refusal (the operators are density-independent).
    #[test]
    fn the_channels_refuse_with_named_stages_and_have_a_zero_density_partner() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = scf_options();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("converged density");
        let ctx = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &state,
            density,
        };
        for channel in [
            NuclearMomentChannel::FermiContact,
            NuclearMomentChannel::SpinDipole,
            NuclearMomentChannel::ParamagneticSpinOrbit,
        ] {
            let perturbation = NuclearMomentPerturbation {
                atom: 0,
                axis: 0,
                channel,
            };
            let error = perturbation.first_order(&ctx).unwrap_err();
            let GxtbError::NotImplemented { stage, .. } = &error else {
                panic!("{channel:?}: expected a typed deferral, got {error:?}");
            };
            assert!(
                stage.starts_with("NMR integral families ")
                    || stage.starts_with("nuclear-moment perturbations and J coupling "),
                "{channel:?}: unexpected stage {stage:?}"
            );
            let partner = perturbation
                .fock_density_partner(&ctx, &AoBlocks::Molecular(density.clone()))
                .expect("the density partner is structurally zero, not deferred");
            assert!(
                partner.is_none(),
                "{channel:?}: a fixed one-electron operator has dF/dP = 0 exactly"
            );
        }
    }

    /// A deferred channel can never be summed as zero, and an incomplete pair
    /// refuses to produce a total.
    #[test]
    fn a_deferred_channel_cannot_be_summed_as_zero() {
        let pair = AtomPairCoupling {
            atoms: (0, 1),
            isotopes: (default_isotope(1), default_isotope(1)),
            fc: ChannelValue::Computed(1.25e-9),
            sd: ChannelValue::Deferred {
                stage: "NMR integral families",
                reason: "field-gradient integrals",
            },
            pso: ChannelValue::Deferred {
                stage: "NMR integral families",
                reason: "nuclear field integrals",
            },
            dso: ChannelValue::Deferred {
                stage: "nuclear-moment perturbations and J coupling",
                reason: "two-centre Becke quadrature",
            },
            j_hz: None,
            tensors: None,
        };
        assert!(!pair.is_complete());
        assert_eq!(pair.j_tensor_hz(), None, "no tensor, so no J tensor");
        assert_eq!(pair.j_anisotropy_hz(), None);
        assert_eq!(pair.reduced_total_au(), None);
        assert_eq!(pair.sd.value(), None);
        assert_eq!(pair.fc.value(), Some(1.25e-9));
    }

    /// The symmetry gate is a property of the result type, and it ignores
    /// incomplete pairs rather than scoring them as agreeing.
    #[test]
    fn the_coupling_symmetry_residual_skips_incomplete_pairs() {
        let complete = |atoms: (usize, usize), j: f64| AtomPairCoupling {
            atoms,
            isotopes: (default_isotope(1), default_isotope(1)),
            fc: ChannelValue::Computed(0.0),
            sd: ChannelValue::Computed(0.0),
            pso: ChannelValue::Computed(0.0),
            dso: ChannelValue::Computed(0.0),
            j_hz: Some(j),
            tensors: None,
        };
        let result = SpinSpinCoupling {
            pairs: vec![complete((0, 1), 43.0), complete((1, 0), 43.25)],
            converged: true,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
            dso_grid: None,
        };
        assert!((result.symmetry_residual() - 0.25).abs() < 1.0e-12);
    }

    #[test]
    fn opposite_isotope_signs_reorder_the_principal_couplings() {
        let zero = [[0.0; 3]; 3];
        let pair = AtomPairCoupling {
            atoms: (0, 1),
            isotopes: (default_isotope(1), default_isotope(8)),
            fc: ChannelValue::Computed(0.0),
            sd: ChannelValue::Computed(0.0),
            pso: ChannelValue::Computed(0.0),
            dso: ChannelValue::Computed(0.0),
            tensors: Some(CouplingTensors {
                fc: zero,
                fc_sd_cross: zero,
                pso: zero,
                dso: zero,
                sd: [[-2e-6, 0., 0.], [0., 0., 0.], [0., 0., 5e-6]],
            }),
            j_hz: None,
        };
        let j = pair.j_tensor_hz().expect("magnetic oxygen isotope");
        assert!(j[0][0] > 0.0 && j[2][2] < 0.0);
        let expected = j[0][0] - j[2][2] * 0.5;
        assert!((pair.j_anisotropy_hz().unwrap() - expected).abs() < 1e-9);
    }

    /// The isotope table has one home in the crate.
    #[test]
    fn the_isotope_table_is_forwarded_not_duplicated() {
        assert_eq!(
            coupling_isotope(1).map(|i| i.label),
            default_isotope(1).map(|i| i.label)
        );
        assert_eq!(coupling_isotope(0), None);
    }

    /// The H₂ fixture design §9.2 names for the order-of-magnitude check
    /// (`r(HH) = 0.741 Å`, the experimental bond length).
    fn dihydrogen() -> Molecule {
        use crate::molecule::Atom;
        // 0.741 Å in bohr (the experimental H₂ bond length).
        let r = 0.741 * 1.8897261254535_f64;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [r, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("H2")
    }

    /// design §9.2's symmetry gate on the channel this module computes:
    /// `K^FC_{NN'} = K^FC_{N'N}`, computed BOTH ways and ASSERTED.
    ///
    /// The two orders are genuinely different arithmetic — `K(N,N')` contracts
    /// the response to `N'` with the probe on `N`, `K(N',N)` the response to
    /// `N` with the probe on `N'` — so the equality is a Maxwell relation the
    /// implementation has to earn, not a symmetrization.
    ///
    /// Measured on the doublet water cation (3 nuclei, default physics):
    ///
    /// ```text
    ///   max |K^FC|                     = 5.587425e-8 a.u.  (non-vacuity)
    ///   max |K^FC(N,N') − K^FC(N',N)|  = 5.582e-20 a.u.     (gate ≤ 1e-8)
    /// ```
    ///
    /// (re-measured; the residual line previously read `1.391e-20`)
    ///
    /// The `1e-8 a.u.` SCALE is the physics, not a small number: the operator
    /// carries `α² = 5.3e-5` and the unit chain multiplies by
    /// `g_N²μ_N²·E_h/h = 1.52e10 Hz` per a.u., so `5.6e-8 a.u.` is ~850 Hz.
    /// The non-vacuity floor below is therefore `1e-10 a.u.` — two orders
    /// under the measurement and ten orders above the symmetry residual.
    #[test]
    fn the_fermi_contact_coupling_is_symmetric_computed_both_ways() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = water_cation();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water cation SCF");
        let coupling =
            fermi_contact_couplings(calculator.parameters(), &mut state, &options).expect("K^FC");
        assert!(coupling.converged);
        assert_eq!(coupling.provenance, Provenance::Analytic);
        assert_eq!(coupling.pairs.len(), molecule.len() * molecule.len());
        let scale = coupling
            .fermi_contact_scale()
            .expect("the FC channel was computed");
        let residual = coupling
            .fermi_contact_symmetry_residual()
            .expect("there are off-diagonal ordered pairs to compare");
        println!("water cation K^FC: scale {scale:.6e} a.u., symmetry residual {residual:.3e}");
        // NON-VACUITY first (design §15 / audit): a zero FC channel would
        // make the symmetry residual zero too.
        assert!(
            scale > 1.0e-10,
            "the FC reduced coupling is not resolvably nonzero ({scale:e} a.u.) — the symmetry \
             gate below would pass vacuously"
        );
        assert!(
            residual <= 1.0e-8,
            "K^FC_NN' vs K^FC_N'N: {residual:e} a.u. (design §9.2 gate 1e-8)"
        );
        // Every pair is INCOMPLETE: three of the four channels are deferred,
        // so no `J` may be reported.
        for pair in &coupling.pairs {
            assert!(
                !pair.is_complete(),
                "{:?} must not claim a total",
                pair.atoms
            );
            assert_eq!(pair.j_hz, None, "{:?} must not report a J", pair.atoms);
            assert!(pair.reduced_total_au().is_none());
            assert!(matches!(pair.sd, ChannelValue::Deferred { .. }));
            assert!(matches!(pair.pso, ChannelValue::Deferred { .. }));
            assert!(matches!(pair.dso, ChannelValue::Deferred { .. }));
        }
        // …and the deferral-only symmetry residual (which reads `j_hz`)
        // therefore has nothing to compare, rather than reporting a
        // flattering zero.
        assert_eq!(coupling.symmetry_residual(), 0.0);
    }

    /// **The Fermi-contact AUDIT** (design §9.2's FC gate): the analytic
    /// `K^FC_{NN'}` against a REAL finite-FC-field UHF calculation, on a
    /// factor-two Richardson ladder, on BOTH references.
    ///
    /// # What it separates
    ///
    /// An FC coupling that disagrees with experiment has two possible causes,
    /// and only one of them is a bug: the NORMALIZATION of the implemented
    /// operator (the `(8π/3)`, the `α²`, the `±½` spin factor, the unit chain)
    /// or the CONTACT-DENSITY REPRESENTATION of the model. This oracle isolates
    /// the first: a full SCF is converged with `±c·½h^FC_{N'}` mirrored between
    /// the spin channels, the induced contact spin density at `N` is read with
    /// the SAME operator and the SAME normalization the analytic route uses,
    /// and the two-sided quotient is compared with the analytic `K^FC`. The
    /// model cancels out of that comparison entirely — whatever the contact
    /// density means physically, both sides mean the same thing by it.
    ///
    /// # Measured
    ///
    /// `D(c)` is the two-sided quotient at a step whose AMPLITUDE `c` is the
    /// largest entry of the ADDED Fock operator (not the coefficient of
    /// `h^FC`: the contact operator carries `α² = 5.3e-5`, so a raw
    /// coefficient of 1 would be an imperceptible perturbation). `|K − D(c)|`
    /// is the worst over ALL ordered pairs; the Richardson ratios are read on
    /// the single pair carrying the largest `|K|`.
    ///
    /// ```text
    ///   H2 (closed shell, r = 0.741 Å), max |K^FC| = 7.636632e-8 a.u.
    ///     |K − D(c)|  c = 6.4e-3   8.2938e-11   (1.0861e-3 rel)
    ///                 c = 3.2e-3   2.0776e-11   (2.7205e-4 rel)
    ///                 c = 1.6e-3   5.1967e-12   (6.8050e-5 rel)
    ///                 c = 8.0e-4   1.2997e-12   (1.7020e-5 rel)
    ///                 c = 2.0e-4   8.3108e-14   (1.0883e-6 rel)
    ///     ratio coarse (6.4e-3, 3.2e-3, 1.6e-3) = 3.9900   (gate [3.5, 4.5])
    ///     ratio fine   (3.2e-3, 1.6e-3, 8.0e-4) = 3.9977
    ///     |K − Richardson(1.6e-3, 8.0e-4)| = 7.1805e-16     (9.4027e-9 rel)
    ///
    ///   H2O+ (unrestricted doublet), max |K^FC| = 5.587450e-8 a.u.
    ///     |K − D(c)|  c = 6.4e-3   1.9490e-13   (3.4883e-6 rel)
    ///                 c = 3.2e-3   4.8999e-14   (8.7695e-7 rel)
    ///                 c = 1.6e-3   1.2749e-14   (2.2817e-7 rel)
    ///                 c = 8.0e-4   4.2559e-15   (7.6168e-8 rel)
    ///                 c = 2.0e-4   5.2982e-15   (9.4822e-8 rel)  ← noise floor
    ///     ratio coarse = 3.8521   (gate [3.5, 4.5])
    ///     ratio fine   = 2.9600   ← read INSIDE the noise floor, see below
    ///     |K − Richardson(1.6e-3, 8.0e-4)| = 1.5051e-15     (2.6937e-8 rel)
    /// ```
    ///
    /// The H₂O⁺ ladder stops improving between `c = 8.0e-4` and `c = 2.0e-4`
    /// (4.26e-15 → 5.30e-15): that is the SCF noise floor of the displaced
    /// solves, ≈4e-15 in `K`. The fine Richardson ratio of 2.96 is read on
    /// differences of 6.9e-15 and 2.3e-15, i.e. inside that floor, and is
    /// therefore reported and not gated; the coarse ratio, whose differences
    /// are 2.7e-14 and 6.9e-15, is the arbiter. On H₂, where the truncation is
    /// two orders larger, BOTH ratios are 3.99.
    ///
    /// # Verdict
    ///
    /// The FD oracle and the analytic route AGREE, to the truncation error of
    /// the difference quotient and no further. The analytic implementation is
    /// therefore RIGHT, and the 4.2× overshoot of the H₂ coupling against
    /// experiment is a MODEL limitation of the contact density
    /// ([`FERMI_CONTACT_MODEL_CAVEAT`]), not a missing or extra factor.
    #[test]
    fn the_fermi_contact_coupling_matches_a_finite_fc_field_uhf_calculation() {
        use crate::spin::collinear::fd_reference::{displaced_spin_densities, tight_scf_options};
        let calculator = GxtbCalculator::new(parameters());
        // BOTH reference branches: H2 exercises the closed-shell triplet
        // `(P/2, P/2)` route, H2O+ the genuinely unrestricted one. The third
        // entry is the RAW-STEP bound at the finest step, per fixture and
        // measured — see the doc comment for why they differ (H2's quotient at
        // c = 2.0e-4 is still O(c²) truncation, which the Richardson ratio
        // proves and the extrapolated comparison removes).
        for (name, molecule, raw_bound) in [
            ("H2", dihydrogen(), 3.0e-6_f64),
            ("H2O+", water_cation(), 1.0e-6_f64),
        ] {
            let base = scf_options();
            let options = GeneratedScfOptions {
                scf: tight_scf_options(&base.scf),
                ..base
            };
            let mut state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let natoms = molecule.len();
            let operators: Vec<Matrix> = (0..natoms)
                .map(|atom| {
                    fermi_contact_ao_operator_from_state(&state, atom)
                        .expect("FC operator")
                        .scaled(FERMI_CONTACT_SPIN_FACTOR)
                })
                .collect();
            let coupling = fermi_contact_couplings(calculator.parameters(), &mut state, &options)
                .expect("K^FC");
            let scale = coupling.fermi_contact_scale().expect("computed");
            // NON-VACUITY first (design §15 / audit): every comparison below
            // is relative to this scale.
            assert!(
                scale > 1.0e-10,
                "{name}: K^FC is not resolvably nonzero ({scale:e}) — the gate would compare two \
                 zeros"
            );
            // The caveat rides on the RESULT, not only in the docs.
            assert!(
                coupling
                    .warnings
                    .iter()
                    .any(|line| line.as_str() == FERMI_CONTACT_MODEL_CAVEAT),
                "{name}: the FC result must carry the model caveat in its warnings"
            );
            let analytic = |probe: usize, source: usize| -> f64 {
                coupling
                    .pairs
                    .iter()
                    .find(|p| p.atoms == (probe, source))
                    .and_then(|p| p.fc.value())
                    .expect("computed FC pair")
            };

            let scf_options = tight_scf_options(&options.scf);
            // A strict factor-two ladder, so the Richardson ratio is the one
            // design §15 names. Normalizing by `max|½h^FC_N|` makes the displaced
            // Fock the same size as the shell-field gate's, where the
            // truncation/noise trade-off was measured.
            // Four factor-two steps for the two Richardson triples, plus a
            // fifth at 2.0e-4 where design §9.2's own `≤1e-6 relative` gate is
            // read (it is the step the water-cation gate was originally
            // measured at).
            let amplitudes = [6.4e-3_f64, 3.2e-3_f64, 1.6e-3_f64, 8.0e-4_f64, 2.0e-4_f64];
            let operator_scale: Vec<f64> = operators.iter().map(|o| o.max_abs()).collect();
            for (atom, s) in operator_scale.iter().enumerate() {
                assert!(
                    *s > 0.0,
                    "{name}: the FC operator of atom {atom} vanished — the FD gate would be \
                     vacuous"
                );
            }
            // The quotient per (probe, source) at each step, kept so the
            // Richardson arbitration below is done on ONE quantity rather than
            // on a maximum of unrelated ones.
            let mut quotients = vec![vec![0.0_f64; natoms * natoms]; amplitudes.len()];
            for (slot, &amplitude) in amplitudes.iter().enumerate() {
                for source in 0..natoms {
                    let c = amplitude / operator_scale[source];
                    let plus = operators[source].scaled(c);
                    let minus = operators[source].scaled(-c);
                    let (pa_plus, pb_plus) =
                        displaced_spin_densities(&mut state, &scf_options, &plus);
                    let (pa_minus, pb_minus) =
                        displaced_spin_densities(&mut state, &scf_options, &minus);
                    let mut spin_plus = pa_plus;
                    spin_plus.add_scaled_assign(&pb_plus, -1.0).expect("shape");
                    let mut spin_minus = pa_minus;
                    spin_minus
                        .add_scaled_assign(&pb_minus, -1.0)
                        .expect("shape");
                    for probe in 0..natoms {
                        let d_plus = spin_plus.trace_product(&operators[probe]).expect("trace");
                        let d_minus = spin_minus.trace_product(&operators[probe]).expect("trace");
                        quotients[slot][probe * natoms + source] = (d_plus - d_minus) / (2.0 * c);
                    }
                }
            }
            // The pair the ladder is arbitrated ON: the one carrying the
            // largest analytic coupling, so the ratio is not read off noise.
            let mut dominant = 0usize;
            for probe in 0..natoms {
                for source in 0..natoms {
                    if analytic(probe, source).abs()
                        > analytic(dominant / natoms, dominant % natoms).abs()
                    {
                        dominant = probe * natoms + source;
                    }
                }
            }
            let mut worst = vec![0.0_f64; amplitudes.len()];
            for (slot, w) in worst.iter_mut().enumerate() {
                for probe in 0..natoms {
                    for source in 0..natoms {
                        *w = w.max(
                            (analytic(probe, source) - quotients[slot][probe * natoms + source])
                                .abs(),
                        );
                    }
                }
                println!(
                    "AUDIT K^FC {name}: analytic vs finite-FC-field UHF at c = {:.1e} → \
                     {:.4e} abs, {:.4e} rel",
                    amplitudes[slot],
                    *w,
                    *w / scale
                );
            }
            let d: Vec<f64> = (0..amplitudes.len())
                .map(|slot| quotients[slot][dominant])
                .collect();
            let coarse = (d[0] - d[1]) / (d[1] - d[2]);
            let fine = (d[1] - d[2]) / (d[2] - d[3]);
            let richardson = (4.0 * d[3] - d[2]) / 3.0;
            let reference = analytic(dominant / natoms, dominant % natoms);
            let extrapolated_relative = (reference - richardson).abs() / scale;
            println!(
                "AUDIT K^FC {name}: dominant pair ({}, {}) K = {reference:+.9e} a.u.; \
                 D = [{:.9e}, {:.9e}, {:.9e}, {:.9e}]",
                dominant / natoms,
                dominant % natoms,
                d[0],
                d[1],
                d[2],
                d[3]
            );
            println!(
                "AUDIT K^FC {name}: Richardson ratio coarse (6.4e-3, 3.2e-3, 1.6e-3) = \
                 {coarse:.4}, fine (3.2e-3, 1.6e-3, 8.0e-4) = {fine:.4}; \
                 |K_analytic − Richardson| = {:.4e} ({extrapolated_relative:.4e} rel)",
                (reference - richardson).abs()
            );
            // design §15: without a quadratic approach the comparison below would
            // not be a statement about a LIMIT, so this is arbitration, not
            // decoration.
            //
            // The COARSE triple is the one gated, and the reason is measured
            // rather than assumed: on H2O+ the fine triple's two differences
            // are 6.9e-15 and 2.3e-15, which is the SCF noise floor of these
            // displaced solves — visible directly in the ladder above, where
            // the residual stops falling between c = 8.0e-4 (4.26e-15) and
            // c = 2.0e-4 (5.30e-15). A Richardson ratio read inside a noise
            // floor is not a statement about truncation, so the fine ratio is
            // REPORTED and the coarse one, whose differences are 4-12x above
            // that floor, is the arbiter.
            assert!(
                (3.5..=4.5).contains(&coarse),
                "{name}: the FD quotient does not converge as c² (coarse Richardson ratio \
                 {coarse:.4}) — the comparison is REJECTED"
            );
            // design §9.2's own gate, on the raw finest step (c = 2.0e-4). The
            // bound is per fixture and MEASURED, because a raw quotient at a
            // fixed step is a truncation measurement, not an agreement test.
            assert!(
                worst[4] / scale <= raw_bound,
                "{name}: analytic K^FC vs displaced-FC-field UHF: {:e} relative at c = 2.0e-4 \
                 (bound {raw_bound:e})",
                worst[4] / scale
            );
            // …and the Richardson-extrapolated quotient, where the O(c²)
            // truncation is removed and only the SCF noise floor is left. THIS
            // is the agreement test: a wrong prefactor moves it by O(1), a
            // wrong step does not move it at all.
            assert!(
                extrapolated_relative <= 1.0e-7,
                "{name}: the Richardson-extrapolated FD misses the analytic K^FC by \
                 {extrapolated_relative:e} relative — that is a NORMALIZATION disagreement, not a \
                 truncation"
            );
        }
    }

    /// design §9.2's `[experimental]` order-of-magnitude anchor: the ≈43 Hz of
    /// HD (≈280 Hz for the H₂ isotopologue, `J(HH) = J(HD)·γ_H/γ_D`).
    ///
    /// Measured on H₂ at `r = 0.741 Å` with the FC channel ALONE (re-measured
    ///; the previous block quoted `9.389877e-8` / `1.4294e3` Hz,
    /// which the live code has not produced for some time):
    ///
    /// ```text
    ///   K^FC(0,1)                = 7.636632e-8 a.u.
    ///   FC-only J(¹H,¹H)         = 1.1625e+3 Hz   [experimental]
    ///   symmetry residual        = 0.000e0 a.u.   (H₂'s two orders are the
    ///                                              same arithmetic; water and
    ///                                              the water cation are where
    ///                                              this gate has teeth)
    /// ```
    ///
    /// The band asserted below is 1e1 … 1e5 Hz: it is an ORDER-OF-MAGNITUDE
    /// statement about the unit chain (`g_N²μ_N²·E_h/h = 1.5222e10 Hz` per
    /// a.u., which the unit-chain test prints), which is what the design notes asks for,
    /// not an accuracy claim. The measured 1162.5 Hz is 4.15× the experimental
    /// 280 Hz for ¹H₂ (43 Hz for HD, scaled by `γ_H/γ_D = 6.51`) — expected,
    /// because FC is only one of four channels and the minimal q-vSZP basis
    /// has no nuclear cusp (`magnetic::hyperfine` documents the same
    /// deficiency for the hyperfine coupling).
    #[test]
    fn the_h2_fermi_contact_coupling_has_the_experimental_order_of_magnitude() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = dihydrogen();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        assert!(
            state.electronic_state.alpha_density.is_none(),
            "H2 is closed shell, so this exercises the TRIPLET (P/2, P/2) route"
        );
        let coupling =
            fermi_contact_couplings(calculator.parameters(), &mut state, &options).expect("K^FC");
        assert_eq!(coupling_reference(&state), SpinReference::ClosedShell);
        let pair = coupling
            .pairs
            .iter()
            .find(|p| p.atoms == (0, 1))
            .expect("the H–H pair");
        let k = pair.fc.value().expect("computed");
        let j = pair
            .fermi_contact_only_j_hz()
            .expect("1H is tabulated, so the unit chain closes");
        let residual = coupling.fermi_contact_symmetry_residual().expect("pairs");
        println!(
            "H2 (r = 0.741 Å): K^FC(0,1) = {k:.6e} a.u., FC-only J(1H,1H) = {j:.4e} Hz, \
             symmetry {residual:.3e}"
        );
        assert!(
            k.abs() > 1.0e-10,
            "the H2 FC coupling is not resolvably nonzero ({k:e})"
        );
        assert!(
            residual <= 1.0e-8,
            "K^FC symmetry on H2: {residual:e} (gate 1e-8)"
        );
        assert!(
            (1.0e1..=1.0e5).contains(&j.abs()),
            "the FC-only J of H2 is {j:e} Hz, outside the 1e1..1e5 order-of-magnitude band the \
             experimental 280 Hz sits in — a unit-chain error, not a model error"
        );
        assert!(
            j > 0.0,
            "the one-bond H–H Fermi-contact coupling is positive; got {j:e} Hz"
        );
        // The FC-only result never carries a `J`: the other three channels are
        // not in it (the four-channel `J` is `spin_spin_couplings`).
        assert_eq!(pair.j_hz, None);
    }

    // -----------------------------------------------------------------------
    // The full four-channel J
    // -----------------------------------------------------------------------

    /// `g(²H) = +0.8574382338` (CODATA 2022 deuteron g-factor) — only for the
    /// HD isotopologue print; the production isotope table holds one
    /// conventional isotope per element.
    const DEUTERON_G_FACTOR: f64 = 0.857_438_233_8;

    /// Closed-shell state with tightened SCF thresholds (every channel is
    /// linear in the reference density).
    fn tight_state(
        molecule: &Molecule,
    ) -> (GxtbCalculator, GeneratedScfState, GeneratedScfOptions) {
        let calculator = GxtbCalculator::new(parameters());
        let mut options = scf_options();
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        (calculator, state, options)
    }

    fn tight_solver() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    fn channel_values(pair: &AtomPairCoupling) -> [f64; 4] {
        [
            pair.fc.value().expect("FC computed"),
            pair.sd.value().expect("SD computed"),
            pair.pso.value().expect("PSO computed"),
            pair.dso.value().expect("DSO computed"),
        ]
    }

    /// design §9.2 on water: every channel COMPUTED for every ordered distinct
    /// pair, the Maxwell relation `K_NN' = K_N'N` asserted per channel AND on
    /// the total (≤1e-8 relative to the channel's own scale — each channel's
    /// two orders come from different solves), every channel resolvably
    /// non-zero, and the DSO quadrature's grid report printed with its
    /// electron-count check.
    ///
    /// It then asserts the TENSOR form of the same relation,
    /// `K_{NN',αβ} = K_{N'N,βα}` — transposed in the Cartesian indices, which
    /// the scalar (trace) statement cannot see.
    ///
    /// Measured on water, `max |K_NN',αβ − K_N'N,βα|` and the
    /// scale it is read against:
    ///
    /// ```text
    ///   FC           5.552e-21 on 5.625e-9   (9.869e-13 rel)
    ///   FC–SD cross  1.640e-20 on 2.401e-8   (6.828e-13 rel)
    ///   SD           3.447e-20 on 9.019e-10  (3.822e-11 rel)
    ///   PSO          4.963e-24 on 9.283e-9   (5.346e-16 rel)
    ///   DSO          4.136e-25 on 1.918e-9   (2.156e-16 rel)
    ///   TOTAL (scalar J)                      8.602e-13 rel
    ///   DSO grid: change 1.737e-18 on 4.448e-10 (3.906e-9 rel),
    ///             electron-count error 8.478e-9 at the finest level
    /// ```
    #[test]
    fn the_full_j_couplings_are_maxwell_symmetric_in_every_channel() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let (calculator, mut state, options) = tight_state(&molecule);
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J");
        assert!(result.converged, "a J response did not converge");
        assert_eq!(result.pairs.len(), molecule.len() * (molecule.len() - 1));
        let names = ["FC", "SD", "PSO", "DSO"];
        let mut scale = [0.0_f64; 4];
        let mut worst = [0.0_f64; 4];
        let mut total_scale = 0.0_f64;
        let mut total_worst = 0.0_f64;
        for pair in &result.pairs {
            assert!(pair.is_complete(), "pair {:?} is incomplete", pair.atoms);
            let values = channel_values(pair);
            let partner = result
                .pairs
                .iter()
                .find(|other| other.atoms == (pair.atoms.1, pair.atoms.0))
                .expect("both orders");
            let partner_values = channel_values(partner);
            for channel in 0..4 {
                scale[channel] = scale[channel].max(values[channel].abs());
                worst[channel] =
                    worst[channel].max((values[channel] - partner_values[channel]).abs());
            }
            let total = pair.reduced_total_au().expect("complete");
            total_scale = total_scale.max(total.abs());
            total_worst =
                total_worst.max((total - partner.reduced_total_au().expect("complete")).abs());
            println!(
                "J water {:?}: K FC {:+.6e} SD {:+.6e} PSO {:+.6e} DSO {:+.6e} a.u.; J = {} Hz",
                pair.atoms,
                values[0],
                values[1],
                values[2],
                values[3],
                pair.j_hz
                    .map(|value| format!("{value:+.4}"))
                    .unwrap_or_else(|| "untabulated".to_string())
            );
        }
        let grid = result.dso_grid.as_ref().expect("the DSO grid report");
        for level in &grid.levels {
            println!(
                "J water DSO grid {:?}: {} points, electron-count error {:.3e}, max |K_DSO| {:.9e} \
                 a.u.",
                level.level, level.points, level.electron_count_error, level.max_abs_au
            );
        }
        println!(
            "J water DSO grid convergence: max change {:.3e} a.u. on a scale of {:.3e} a.u. \
             (relative {:.3e})",
            grid.max_change_au,
            grid.scale_au,
            grid.max_change_au / grid.scale_au
        );
        for channel in 0..4 {
            let relative = worst[channel] / scale[channel];
            println!(
                "J water symmetry {}: max |K_NN' - K_N'N| = {:.3e} on a scale of {:.3e} (relative \
                 {relative:.3e})",
                names[channel], worst[channel], scale[channel]
            );
            assert!(
                scale[channel] > 0.0,
                "the {} channel is identically zero on water — the gate would be vacuous",
                names[channel]
            );
            // design §9.2: J_NN' = J_N'N computed both ways, ≤1e-8.
            assert!(
                relative <= 1.0e-8,
                "{} channel breaks the Maxwell relation: {relative:e}",
                names[channel]
            );
        }
        assert!(total_worst / total_scale <= 1.0e-8, "total K symmetry");

        // The TENSOR form of the same Maxwell relation, which the scalar one
        // cannot see: `K_{NN',αβ} = K_{N'N,βα}` — TRANSPOSED in the Cartesian
        // indices, because `α` belongs to the first nucleus and `β` to the
        // second. An implementation that wrote `a_α b_β` where the operator
        // says `b_α a_β` passes the scalar (trace) gate and fails here.
        let tensor_names = ["FC", "FC-SD cross", "SD", "PSO", "DSO"];
        let mut tensor_scale = [0.0_f64; 5];
        let mut tensor_worst = [0.0_f64; 5];
        for pair in &result.pairs {
            let here = pair.tensors.expect("closed-shell tensors");
            let partner = result
                .pairs
                .iter()
                .find(|other| other.atoms == (pair.atoms.1, pair.atoms.0))
                .and_then(|other| other.tensors)
                .expect("both orders");
            let channels = [
                (here.fc, partner.fc),
                (here.fc_sd_cross, partner.fc_sd_cross),
                (here.sd, partner.sd),
                (here.pso, partner.pso),
                (here.dso, partner.dso),
            ];
            for (channel, (forward, backward)) in channels.iter().enumerate() {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        tensor_scale[channel] =
                            tensor_scale[channel].max(forward[alpha][beta].abs());
                        tensor_worst[channel] = tensor_worst[channel]
                            .max((forward[alpha][beta] - backward[beta][alpha]).abs());
                    }
                }
            }
        }
        for channel in 0..5 {
            assert!(
                tensor_scale[channel] > 0.0,
                "the {} TENSOR is identically zero on water",
                tensor_names[channel]
            );
            let relative = tensor_worst[channel] / tensor_scale[channel];
            println!(
                "J water TENSOR Maxwell {}: max |K_NN',ab - K_N'N,ba| = {:.3e} on a scale of \
                 {:.3e} (relative {relative:.3e})",
                tensor_names[channel], tensor_worst[channel], tensor_scale[channel]
            );
            assert!(
                relative <= 1.0e-8,
                "{} breaks the TRANSPOSED Maxwell relation: {relative:e}",
                tensor_names[channel]
            );
        }
        // The quadrature integrates the state's own density: the electron
        // count is its independent check (1e-8 relative at the finest level).
        let finest = grid.levels.last().expect("levels");
        assert!(
            finest.electron_count_error <= 1.0e-8,
            "the DSO grid misses the electron count by {:e}",
            finest.electron_count_error
        );
        println!(
            "J water symmetry TOTAL: {:.3e} relative",
            total_worst / total_scale
        );
    }

    /// Translating the molecule leaves every channel of `J` invariant — the
    /// integrals, the responses and the Becke grid (whose atomic spheres move
    /// with the atoms) are all translation-covariant (≤1e-8 relative per
    /// channel).
    #[test]
    fn the_full_j_couplings_are_invariant_under_a_rigid_translation() {
        let reference =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let displacement = [0.37, -1.21, 0.83];
        let translated = Molecule::new(
            reference
                .atoms()
                .iter()
                .map(|atom| crate::molecule::Atom {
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
        .expect("translated");
        let run = |molecule: &Molecule| -> SpinSpinCoupling {
            let (calculator, mut state, options) = tight_state(molecule);
            spin_spin_couplings_with_config(
                calculator.parameters(),
                &mut state,
                &options,
                &tight_solver(),
            )
            .expect("J")
        };
        let base = run(&reference);
        let moved = run(&translated);
        let mut scale = [0.0_f64; 4];
        let mut worst = [0.0_f64; 4];
        for (a, b) in base.pairs.iter().zip(moved.pairs.iter()) {
            assert_eq!(a.atoms, b.atoms);
            let (va, vb) = (channel_values(a), channel_values(b));
            for channel in 0..4 {
                scale[channel] = scale[channel].max(va[channel].abs());
                worst[channel] = worst[channel].max((va[channel] - vb[channel]).abs());
            }
        }
        for channel in 0..4 {
            let relative = worst[channel] / scale[channel];
            println!("J translation invariance channel {channel}: relative {relative:.3e}");
            assert!(
                relative <= 1.0e-8,
                "channel {channel} moved by {relative:e}"
            );
        }
    }

    /// `[experimental]` design §9.2's order of magnitude: `J(HD) ≈ 43 Hz`
    /// (`J(¹H¹H) = 280 Hz` by the gyromagnetic ratio). The reduced coupling
    /// is an electronic quantity, so HD is H₂'s `K` with the deuteron `g` on
    /// one side. Printed per channel; asserted only to be a finite, positive,
    /// right-order number (the unit chain, not the model accuracy).
    #[test]
    fn the_h2_and_hd_full_couplings_have_the_experimental_order_of_magnitude() {
        let molecule = dihydrogen();
        let (calculator, mut state, options) = tight_state(&molecule);
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J(H2)");
        let pair = result
            .pairs
            .iter()
            .find(|pair| pair.atoms == (0, 1))
            .expect("the H-H pair");
        let values = channel_values(pair);
        let total = pair.reduced_total_au().expect("complete");
        let g_h = default_isotope(1).expect("1H").g_factor;
        let j_hh = pair.j_hz.expect("1H tabulated");
        let j_hd = reduced_coupling_to_hz(total, g_h, DEUTERON_G_FACTOR);
        println!(
            "DIAGNOSTIC [experimental] H2 (r = 0.741 A): K FC {:+.6e} SD {:+.6e} PSO {:+.6e} DSO \
             {:+.6e} a.u.; J(1H,1H) = {j_hh:+.2} Hz (literature 280 Hz), J(HD) = {j_hd:+.2} Hz \
             (literature 43 Hz; ratio {:.2})",
            values[0],
            values[1],
            values[2],
            values[3],
            j_hd / 43.0
        );
        assert!(j_hd.is_finite() && j_hd > 0.0, "J(HD) = {j_hd}");
        assert!(
            (4.3..=430.0).contains(&j_hd),
            "J(HD) = {j_hd:e} Hz is not within an order of magnitude of 43 Hz — a unit-chain error"
        );
    }

    /// An open-shell reference gives four nonzero Ramsey channels and two
    /// independently assembled orderings of the same Cartesian coupling.
    #[test]
    fn the_open_shell_full_j_has_four_channels_and_obeys_reciprocity() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = water_cation();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2O+ SCF");
        let report = spin_spin_couplings(calculator.parameters(), &mut state, &options)
            .expect("open-shell water cation coupling");
        assert!(report.converged, "{:?}", report.warnings);
        assert_eq!(report.provenance, Provenance::Analytic);
        let forward = report.pairs.iter().find(|pair| pair.atoms == (0, 1)).unwrap();
        let reverse = report.pairs.iter().find(|pair| pair.atoms == (1, 0)).unwrap();
        assert!(channel_values(forward).iter().all(|&value| value.abs() > 1.0e-12));
        let tensor = forward.j_tensor_hz().expect("magnetic isotope pair");
        let reverse_tensor = reverse.j_tensor_hz().expect("reverse magnetic isotope pair");
        assert!(tensor_trace_third(&tensor).abs() > 1.0);
        assert!((tensor_trace_third(&tensor) - forward.j_hz.unwrap()).abs() < 1.0e-10);
        for axis in 0..3 {
            for other in 0..3 {
                assert!((tensor[axis][other] - reverse_tensor[other][axis]).abs() < 1.0e-7);
            }
        }
        assert!(report.dso_grid.is_some());
    }

    /// design §9.2 gate for the SD channel: `K^SD` against the displaced-UHF
    /// observable quotient, Richardson-arbitrated — the same oracle shape as
    /// the FC channel, catching an operator-normalization error the Maxwell
    /// symmetry (which both sides share) cannot see.
    ///
    /// H2 closed shell (the triplet `(P/2, P/2)` route): six symmetric SD
    /// components per nucleus, combined EXACTLY as production does
    /// (`(1/3) Σ Tr[ΔP^{(source)} · O_{probe}]` over matching components).
    /// Steps are Fock-shift amplitudes normalized by `max|O|`, as in the FC
    /// gate where the truncation/noise trade-off was measured.
    #[test]
    fn the_spin_dipole_coupling_matches_a_finite_sd_field_uhf_calculation() {
        use crate::spin::collinear::fd_reference::{displaced_spin_densities, tight_scf_options};
        let calculator = GxtbCalculator::new(parameters());
        let molecule = dihydrogen();
        let base = scf_options();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        let natoms = molecule.len();
        let shells = crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)
            .expect("Coulomb basis");
        let mut operators = Vec::with_capacity(6 * natoms);
        for atom in molecule.atoms() {
            let tensor = crate::formula::coulomb::spin_dipole_matrices(&shells, atom.position)
                .expect("SD operators");
            for c in 0..3 {
                for a in c..3 {
                    operators.push(
                        tensor[c][a].scaled(FERMI_CONTACT_SPIN_FACTOR * SPIN_DIPOLE_PREFACTOR),
                    );
                }
            }
        }
        let coupling =
            spin_spin_couplings(calculator.parameters(), &mut state, &options).expect("full J");
        let analytic = |probe: usize, source: usize| -> f64 {
            coupling
                .pairs
                .iter()
                .find(|p| p.atoms == (probe, source))
                .and_then(|p| p.sd.value())
                .expect("computed SD pair")
        };
        let scale = coupling
            .pairs
            .iter()
            .filter_map(|p| p.sd.value())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 1.0e-12, "K^SD is vacuous ({scale:e})");
        let scf_options = tight_scf_options(&options.scf);
        let amplitudes = [3.2e-3_f64, 1.6e-3_f64];
        let operator_scale: Vec<f64> = operators.iter().map(|o| o.max_abs()).collect();
        // Second pass done PROPERLY below (kept separate for clarity): the
        // combined per-pair quotients at two amplitudes + Richardson.
        let mut quotients: Vec<Vec<f64>> = vec![vec![0.0; natoms * natoms]; 2];
        for (slot, &amplitude) in amplitudes.iter().enumerate() {
            for source in 0..natoms {
                for component in 0..6 {
                    let operator = &operators[source * 6 + component];
                    let norm = operator_scale[source * 6 + component];
                    // A component that vanishes by symmetry (H2 on the x-axis kills
                    // every tensor element with an odd count of y/z) has an exactly
                    // zero response AND an exactly zero probe contraction, so it
                    // contributes nothing on either side; skipping it keeps the
                    // displaced SCF away from a 0/0 amplitude.
                    if norm == 0.0 {
                        continue;
                    }
                    let c = amplitude / norm;
                    let (pa_plus, pb_plus) =
                        displaced_spin_densities(&mut state, &scf_options, &operator.scaled(c));
                    let (pa_minus, pb_minus) =
                        displaced_spin_densities(&mut state, &scf_options, &operator.scaled(-c));
                    let mut spin_plus = pa_plus;
                    spin_plus.add_scaled_assign(&pb_plus, -1.0).expect("shape");
                    let mut spin_minus = pa_minus;
                    spin_minus
                        .add_scaled_assign(&pb_minus, -1.0)
                        .expect("shape");
                    for probe in 0..natoms {
                        if probe == source {
                            continue;
                        }
                        let d_plus = spin_plus
                            .trace_product(&operators[probe * 6 + component])
                            .expect("trace");
                        let d_minus = spin_minus
                            .trace_product(&operators[probe * 6 + component])
                            .expect("trace");
                        quotients[slot][probe * natoms + source] +=
                            (d_plus - d_minus) / (2.0 * c) / 3.0;
                    }
                }
            }
        }
        let mut worst_combined = [0.0_f64; 2];
        for (slot, _) in amplitudes.iter().enumerate() {
            for probe in 0..natoms {
                for source in 0..natoms {
                    if probe == source {
                        continue;
                    }
                    worst_combined[slot] = worst_combined[slot].max(
                        (analytic(probe, source) - quotients[slot][probe * natoms + source]).abs(),
                    );
                }
            }
        }
        let relative: Vec<f64> = worst_combined.iter().map(|w| w / scale).collect();
        let ratio = worst_combined[0] / worst_combined[1].max(1.0e-300);
        for (slot, &amplitude) in amplitudes.iter().enumerate() {
            println!(
                "K^SD analytic vs finite-SD-field UHF: amplitude = {:e} -> {:.4e} abs, {:.4e} rel",
                amplitude, worst_combined[slot], relative[slot]
            );
        }
        println!("Richardson ratio (3.2e-3 / 1.6e-3): {ratio:.3}");
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the FD residual does not fall as c^2 (ratio {ratio:.3})"
        );
        let mut extrapolated = 0.0_f64;
        for probe in 0..natoms {
            for source in 0..natoms {
                if probe == source {
                    continue;
                }
                let slot = probe * natoms + source;
                let fd = (4.0 * quotients[1][slot] - quotients[0][slot]) / 3.0;
                extrapolated = extrapolated.max((analytic(probe, source) - fd).abs());
            }
        }
        let extrapolated_relative = extrapolated / scale;
        println!(
            "H2 K^SD analytic vs RICHARDSON-extrapolated FD: {extrapolated:.4e} abs, \
             {extrapolated_relative:.4e} rel (gate 1e-6)"
        );
        assert!(
            extrapolated_relative <= 1.0e-6,
            "analytic K^SD vs displaced-SD-field UHF: {extrapolated_relative:e} relative"
        );
    }

    // -----------------------------------------------------------------------
    // The OPERATOR gates: each channel's operator, as production scales it,
    // has the design §2.1 symmetry its row claims — MEASURED, not imposed.
    // -----------------------------------------------------------------------

    /// FC and SD are real SYMMETRIC (Hermitian, triplet); PSO is real
    /// ANTISYMMETRIC (the `Φ` of the anti-Hermitian `iΦ`, singlet). SD is
    /// additionally TRACELESS — the contact part of the point dipole lives in
    /// the FC channel only, so a non-zero trace here would double-count it.
    ///
    /// The matrices tested are the ones the assembly contracts, prefactors and
    /// all (`½h^FC`, `½α²SD`, `−α²PSO`), because a symmetry that holds for the
    /// bare integral and not for the scaled operator is not the symmetry the
    /// solver dispatches on.
    ///
    /// Measured on water:
    ///
    /// ```text
    ///   FC   max |O − Oᵀ|        = 3.388132e-21 on max |O| = 1.586622e-4
    ///   SD   max |O − Oᵀ|        = 4.076346e-21 on max |O| = 1.038179e-4
    ///   SD   max_μν |Σ_α O_αα|   = 7.759615e-20 on the same scale (traceless)
    ///   PSO  max |Φ + Φᵀ|        = 1.185846e-20 on max |Φ| = 2.595448e-4
    /// ```
    ///
    /// i.e. every symmetry holds to ~1e-17 RELATIVE, which is f64 rounding on
    /// the integral sums and not a structural residue.
    #[test]
    fn the_j_coupling_operators_have_their_declared_symmetry() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = scf_options();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let shells = crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)
            .expect("Coulomb basis");

        let defect = |m: &Matrix, sign: f64| -> f64 {
            let mut worst = 0.0_f64;
            for r in 0..m.nrows() {
                for c in 0..m.ncols() {
                    worst = worst.max((m[(r, c)] - sign * m[(c, r)]).abs());
                }
            }
            worst
        };

        let mut fc_scale = 0.0_f64;
        let mut fc_defect = 0.0_f64;
        let mut sd_scale = 0.0_f64;
        let mut sd_defect = 0.0_f64;
        let mut sd_trace = 0.0_f64;
        let mut pso_scale = 0.0_f64;
        let mut pso_defect = 0.0_f64;
        for (index, atom) in molecule.atoms().iter().enumerate() {
            let fc = fermi_contact_ao_operator_from_state(&state, index)
                .expect("FC operator")
                .scaled(FERMI_CONTACT_SPIN_FACTOR);
            fc_scale = fc_scale.max(fc.max_abs());
            fc_defect = fc_defect.max(defect(&fc, 1.0));

            let tensor = crate::formula::coulomb::spin_dipole_matrices(&shells, atom.position)
                .expect("SD operators");
            let scaled: Vec<Vec<Matrix>> = (0..3)
                .map(|c| {
                    (0..3)
                        .map(|a| {
                            tensor[c][a].scaled(FERMI_CONTACT_SPIN_FACTOR * SPIN_DIPOLE_PREFACTOR)
                        })
                        .collect()
                })
                .collect();
            for row in &scaled {
                for component in row {
                    sd_scale = sd_scale.max(component.max_abs());
                    sd_defect = sd_defect.max(defect(component, 1.0));
                }
            }
            // Tracelessness, entry by entry: `Σ_α SD_αα = 0` as a MATRIX.
            for mu in 0..scaled[0][0].nrows() {
                for nu in 0..scaled[0][0].ncols() {
                    let trace =
                        scaled[0][0][(mu, nu)] + scaled[1][1][(mu, nu)] + scaled[2][2][(mu, nu)];
                    sd_trace = sd_trace.max(trace.abs());
                }
            }

            let pso = crate::formula::coulomb::pso_matrices(&shells, atom.position)
                .expect("PSO operators");
            for block in pso.iter() {
                let phi = block.scaled(-PARAMAGNETIC_SPIN_ORBIT_PREFACTOR);
                pso_scale = pso_scale.max(phi.max_abs());
                // ANTIsymmetric: `Φ + Φᵀ = 0`.
                pso_defect = pso_defect.max(defect(&phi, -1.0));
            }
        }
        println!(
            "GATE operators: FC symmetry defect {fc_defect:.6e} on scale {fc_scale:.6e}; \
             SD symmetry defect {sd_defect:.6e} and trace {sd_trace:.6e} on scale {sd_scale:.6e}; \
             PSO antisymmetry defect {pso_defect:.6e} on scale {pso_scale:.6e}"
        );
        // NON-VACUITY (design §15 / audit) before any residual comparison.
        for (name, scale) in [("FC", fc_scale), ("SD", sd_scale), ("PSO", pso_scale)] {
            assert!(
                scale > 1.0e-12,
                "the {name} operator family is not resolvably nonzero ({scale:e}) — every \
                 symmetry below would hold vacuously"
            );
        }
        assert!(
            fc_defect <= 1.0e-14 * fc_scale,
            "the FC operator is not symmetric: {fc_defect:e}"
        );
        assert!(
            sd_defect <= 1.0e-14 * sd_scale,
            "the SD operator is not symmetric: {sd_defect:e}"
        );
        assert!(
            sd_trace <= 1.0e-12 * sd_scale,
            "the SD operator is not traceless: {sd_trace:e} — the contact part would be counted \
             in both the FC and the SD channel"
        );
        assert!(
            pso_defect <= 1.0e-14 * pso_scale,
            "the PSO operator is not ANTIsymmetric: {pso_defect:e} — it would not be the Φ of an \
             anti-Hermitian iΦ, and the imaginary solver's whole dispatch would be wrong"
        );
    }

    // -----------------------------------------------------------------------
    // The TENSOR gates.
    // -----------------------------------------------------------------------

    /// A deliberately generic rotation (`R_z(0.7)·R_y(−1.1)·R_z(0.35)`), with
    /// its orthogonality asserted where it is used rather than assumed.
    fn generic_rotation() -> [[f64; 3]; 3] {
        let rz = |t: f64| {
            [
                [t.cos(), -t.sin(), 0.0],
                [t.sin(), t.cos(), 0.0],
                [0.0, 0.0, 1.0],
            ]
        };
        let ry = |t: f64| {
            [
                [t.cos(), 0.0, t.sin()],
                [0.0, 1.0, 0.0],
                [-t.sin(), 0.0, t.cos()],
            ]
        };
        let mul = |x: [[f64; 3]; 3], y: [[f64; 3]; 3]| {
            let mut out = [[0.0_f64; 3]; 3];
            for (i, row) in out.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    *value = (0..3).map(|k| x[i][k] * y[k][j]).sum();
                }
            }
            out
        };
        mul(mul(rz(0.7), ry(-1.1)), rz(0.35))
    }

    /// design §9.2's tensor covariance: rotating the molecule rotates every
    /// channel's `K` as a rank-2 Cartesian tensor, `K' = R K Rᵀ`.
    ///
    /// This is the gate that a nine-component assembly earns or fails: an
    /// index swapped between the probe and the source leg, or a `b_α a_β`
    /// written `a_α b_β`, survives the Maxwell relation (which compares two
    /// orders of the SAME mistake) and survives the isotropic value (which is
    /// a trace), but not this.
    ///
    /// Measured on water, `max |K'(R) − R K Rᵀ|` and the scale it
    /// is read against, per channel:
    ///
    /// ```text
    ///   FC           9.709e-20 on 5.625e-9   (1.726e-11 rel)
    ///   FC–SD cross  1.956e-19 on 2.401e-8   (8.144e-12 rel)
    ///   SD           4.567e-20 on 9.019e-10  (5.064e-11 rel)
    ///   PSO          6.991e-20 on 9.283e-9   (7.531e-12 rel)
    ///   DSO          4.391e-19 on 1.918e-9   (2.289e-10 rel)
    /// ```
    ///
    /// DSO is the loosest, by a factor of ~5, because it is the only channel
    /// that goes through a QUADRATURE: the Lebedev angular grid keeps its
    /// lab-frame orientation while the molecule turns, so its residual error
    /// does not rotate with the integrand. Its bound below is therefore the
    /// grid ladder's own convergence scale rather than the response channels'.
    #[test]
    fn the_full_j_coupling_tensors_are_rotationally_covariant() {
        let rotation = generic_rotation();
        // The rotation is only a rotation if it is orthogonal — measured.
        let mut orthogonality = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| rotation[i][k] * rotation[j][k]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                orthogonality = orthogonality.max((dot - expected).abs());
            }
        }
        assert!(
            orthogonality <= 1.0e-14,
            "the test rotation is not orthogonal ({orthogonality:e})"
        );

        let reference =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let rotated = Molecule::new(
            reference
                .atoms()
                .iter()
                .map(|atom| crate::molecule::Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        (0..3).map(|k| rotation[0][k] * atom.position[k]).sum(),
                        (0..3).map(|k| rotation[1][k] * atom.position[k]).sum(),
                        (0..3).map(|k| rotation[2][k] * atom.position[k]).sum(),
                    ],
                })
                .collect(),
            0,
        )
        .expect("rotated water");
        let run = |molecule: &Molecule| -> SpinSpinCoupling {
            let (calculator, mut state, options) = tight_state(molecule);
            spin_spin_couplings_with_config(
                calculator.parameters(),
                &mut state,
                &options,
                &tight_solver(),
            )
            .expect("J")
        };
        let base = run(&reference);
        let moved = run(&rotated);
        let names = ["FC", "FC-SD cross", "SD", "PSO", "DSO"];
        let mut scale = [0.0_f64; 5];
        let mut worst = [0.0_f64; 5];
        for (a, b) in base.pairs.iter().zip(moved.pairs.iter()) {
            assert_eq!(a.atoms, b.atoms);
            let ta = a.tensors.expect("the closed-shell route carries tensors");
            let tb = b.tensors.expect("tensors");
            let channels = [
                (ta.fc, tb.fc),
                (ta.fc_sd_cross, tb.fc_sd_cross),
                (ta.sd, tb.sd),
                (ta.pso, tb.pso),
                (ta.dso, tb.dso),
            ];
            for (channel, (before, after)) in channels.iter().enumerate() {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let mut expected = 0.0;
                        for gamma in 0..3 {
                            for delta in 0..3 {
                                expected += rotation[alpha][gamma]
                                    * rotation[beta][delta]
                                    * before[gamma][delta];
                            }
                        }
                        scale[channel] = scale[channel].max(before[alpha][beta].abs());
                        worst[channel] = worst[channel].max((after[alpha][beta] - expected).abs());
                    }
                }
            }
        }
        for channel in 0..5 {
            assert!(
                scale[channel] > 0.0,
                "the {} tensor is identically zero on water — the covariance gate would be \
                 vacuous",
                names[channel]
            );
            let relative = worst[channel] / scale[channel];
            println!(
                "GATE tensor rotation {}: max |K'(R) - R K R^T| = {:.3e} on a scale of {:.3e} \
                 (relative {relative:.3e})",
                names[channel], worst[channel], scale[channel]
            );
            // The quadrature channel is held to the grid ladder's own
            // convergence (3.9e-9 relative); the response channels to 1e-9.
            let bound = if names[channel] == "DSO" {
                1.0e-8
            } else {
                1.0e-9
            };
            assert!(
                relative <= bound,
                "the {} tensor is not rotationally covariant: {relative:e} (bound {bound:e})",
                names[channel]
            );
        }
    }

    /// The FC–SD cross term is TRACELESS, so the four scalar channels remain
    /// the complete isotropic story even though the tensor has five pieces —
    /// and that is ASSERTED by comparing two independently computed numbers
    /// (`⅓ tr K_total` against `K^FC + K^SD + K^PSO + K^DSO`), never by
    /// dropping the cross term from the trace.
    ///
    /// The same test reports the ANTISYMMETRIC part, which is carried by PSO
    /// alone, and the ANISOTROPY, which the isotropic `J` cannot see.
    ///
    /// Measured on water:
    ///
    /// ```text
    ///   max |⅓ tr K_total − Σ_channels K| = 5.119e-21 a.u. on a tensor scale
    ///                                       of 2.401e-8 a.u. (2.132e-13 rel)
    ///   max |K^(FC–SD cross)|             = 2.401e-8 a.u. — the LARGEST
    ///                                       single component of the tensor,
    ///                                       2.6× the PSO channel and 4.3× FC
    ///   max |K_αβ − K_βα| (PSO's part)    = 1.147e-9 a.u.
    /// ```
    ///
    /// The cross term being the largest component is the reason it is a field
    /// and not a comment: it is invisible in `J` (it is traceless) and it
    /// DOMINATES `ΔJ`, so an implementation that dropped it would report an
    /// anisotropy that is wrong by more than it is right.
    #[test]
    fn the_fc_sd_cross_term_is_traceless_and_carries_anisotropy() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let (calculator, mut state, options) = tight_state(&molecule);
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J");
        let mut scale = 0.0_f64;
        let mut trace_defect = 0.0_f64;
        let mut cross_scale = 0.0_f64;
        let mut antisymmetry = 0.0_f64;
        for pair in &result.pairs {
            let tensors = pair.tensors.expect("closed-shell tensors");
            let channel_sum = pair.reduced_total_au().expect("complete");
            scale = scale.max(tensors.scale());
            trace_defect = trace_defect.max((tensors.isotropic() - channel_sum).abs());
            cross_scale = cross_scale.max(
                tensors
                    .fc_sd_cross
                    .iter()
                    .flat_map(|row| row.iter())
                    .fold(0.0_f64, |best, v| best.max(v.abs())),
            );
            antisymmetry = antisymmetry.max(tensors.antisymmetry());
            println!(
                "J water tensor {:?}: iso {:+.6e} a.u., anisotropy {:+.6e} a.u., \
                 J = {} Hz, dJ = {} Hz",
                pair.atoms,
                tensors.isotropic(),
                tensors.anisotropy(),
                pair.j_hz
                    .map(|v| format!("{v:+.4}"))
                    .unwrap_or_else(|| "untabulated".to_string()),
                pair.j_anisotropy_hz()
                    .map(|v| format!("{v:+.4}"))
                    .unwrap_or_else(|| "untabulated".to_string())
            );
        }
        println!(
            "GATE tensor trace: max |1/3 tr K_total - sum of channels| = {trace_defect:.3e} a.u. \
             on a scale of {scale:.3e} (relative {:.3e}); max |K^(FC-SD cross)| = \
             {cross_scale:.3e} a.u.; max |K_ab - K_ba| = {antisymmetry:.3e} a.u.",
            trace_defect / scale
        );
        assert!(scale > 1.0e-12, "the J tensors are vacuous ({scale:e})");
        // The cross term must be resolvably NON-ZERO, or "we kept it" would be
        // an empty claim.
        assert!(
            cross_scale > 1.0e-3 * scale,
            "the FC-SD cross term is not resolvably nonzero ({cross_scale:e} on a scale of \
             {scale:e}) — this gate would then say nothing about keeping it"
        );
        assert!(
            trace_defect <= 1.0e-12 * scale,
            "the FC-SD cross term is not traceless: the tensor isotropic and the channel sum \
             differ by {trace_defect:e} (scale {scale:e})"
        );
        // The antisymmetric part is PSO's and must not have been averaged away.
        assert!(
            antisymmetry > 1.0e-3 * scale,
            "the J tensor has no antisymmetric part ({antisymmetry:e}) — the PSO channel is \
             generally non-symmetric in (alpha, beta), so a zero here means it was symmetrized"
        );
    }

    /// The FC–SD CROSS term against a finite-field oracle — BOTH halves of it,
    /// each through the field of the other channel.
    ///
    /// The structural gates on the cross term (tracelessness, rotational
    /// covariance, the transposed Maxwell relation) constrain its SHAPE and
    /// say nothing about its SCALE: a cross term built with `α²` instead of
    /// `½α²`, or with the two halves added once instead of twice, passes every
    /// one of them. This gate fixes the scale, and it does so without
    /// privileging either half:
    ///
    /// ```text
    ///   term 1 = χ[h̄^FC_N, S̄D^{N'}_{αβ}]   ← a finite SD field on (N', αβ),
    ///                                          read with the FC probe on N
    ///   term 2 = χ[S̄D^N_{αβ}, h̄^FC_{N'}]   ← a finite FC field on N',
    ///                                          read with the SD probe on N
    ///   K^{FC–SD}_{αβ} = term 1 + term 2
    /// ```
    ///
    /// Both are differenced and summed, and the sum is compared with the
    /// production tensor on a factor-two Richardson ladder. Water, closed
    /// shell — the same reference the tensor is reported on.
    ///
    /// # Measured on water
    ///
    /// The ladder is read on the tensor component carrying the largest
    /// analytic `|K^{FC–SD}_αβ|`; `|K − D(c)|` is the worst over all
    /// components of all ordered distinct pairs, on a scale of
    /// `2.401e-8 a.u.`
    ///
    /// ```text
    ///   K^{FC–SD} (dominant component)    = +2.401317122e-8 a.u.
    ///   |K − D(c)|  c = 6.4e-3   3.3910e-12   (1.4121e-4 rel)
    ///               c = 3.2e-3   8.4799e-13   (3.5313e-5 rel)
    ///               c = 1.6e-3   2.1217e-13   (8.8357e-6 rel)
    ///   D = [2.401131792e-8, 2.401270783e-8, 2.401305537e-8]
    ///   Richardson ratio                  = 3.9993        (gate [3.5, 4.5])
    ///   Richardson extrapolation          = 2.401317121e-8
    ///   |K_analytic − Richardson| = 9.0325e-18            (3.7615e-10 rel)
    /// ```
    ///
    /// The cross term is the LARGEST single component of the water coupling
    /// tensor — 2.6× the PSO channel and 4.3× the FC one — so this is not a
    /// gate on a correction.
    #[test]
    fn the_fc_sd_cross_term_matches_a_finite_field_calculation() {
        use crate::spin::collinear::fd_reference::{displaced_spin_densities, tight_scf_options};
        let calculator = GxtbCalculator::new(parameters());
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let base = scf_options();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let natoms = molecule.len();
        let shells = crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)
            .expect("Coulomb basis");
        // Exactly the operators production contracts.
        let fc_operators: Vec<Matrix> = (0..natoms)
            .map(|atom| {
                fermi_contact_ao_operator_from_state(&state, atom)
                    .expect("FC operator")
                    .scaled(FERMI_CONTACT_SPIN_FACTOR)
            })
            .collect();
        let mut sd_operators: Vec<Matrix> = Vec::with_capacity(6 * natoms);
        for atom in molecule.atoms() {
            let tensor = crate::formula::coulomb::spin_dipole_matrices(&shells, atom.position)
                .expect("SD operators");
            for c in 0..3 {
                for a in c..3 {
                    sd_operators.push(
                        tensor[c][a].scaled(FERMI_CONTACT_SPIN_FACTOR * SPIN_DIPOLE_PREFACTOR),
                    );
                }
            }
        }
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J");
        let analytic = |probe: usize, source: usize| -> [[f64; 3]; 3] {
            result
                .pairs
                .iter()
                .find(|p| p.atoms == (probe, source))
                .and_then(|p| p.tensors)
                .expect("computed pair")
                .fc_sd_cross
        };
        let mut scale = 0.0_f64;
        for probe in 0..natoms {
            for source in 0..natoms {
                if probe != source {
                    for row in &analytic(probe, source) {
                        for value in row {
                            scale = scale.max(value.abs());
                        }
                    }
                }
            }
        }
        assert!(
            scale > 1.0e-12,
            "the FC-SD cross tensor is not resolvably nonzero ({scale:e}) — the gate would \
             compare two zeros"
        );

        let scf = tight_scf_options(&options.scf);
        let amplitudes = [6.4e-3_f64, 3.2e-3_f64, 1.6e-3_f64];
        let spin_response = |state: &mut GeneratedScfState, operator: &Matrix| -> Matrix {
            let (pa, pb) = displaced_spin_densities(state, &scf, operator);
            let mut delta = pa;
            delta.add_scaled_assign(&pb, -1.0).expect("shape");
            delta
        };
        // `quotients[slot][((probe, α, β), source)]`, flattened as
        // `(probe * 9 + 3α + β) * natoms + source`.
        let width = 9 * natoms;
        let mut quotients = vec![vec![0.0_f64; width * natoms]; amplitudes.len()];
        for (slot, &amplitude) in amplitudes.iter().enumerate() {
            for source in 0..natoms {
                // --- term 2: a finite FC field on the source, SD probes ---
                let norm = fc_operators[source].max_abs();
                assert!(norm > 0.0, "the FC operator of atom {source} vanished");
                let c = amplitude / norm;
                let plus = spin_response(&mut state, &fc_operators[source].scaled(c));
                let minus = spin_response(&mut state, &fc_operators[source].scaled(-c));
                for probe in 0..natoms {
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            let operator =
                                &sd_operators[probe * 6 + symmetric_pair_index(alpha, beta)];
                            let d = (plus.trace_product(operator).expect("trace")
                                - minus.trace_product(operator).expect("trace"))
                                / (2.0 * c);
                            quotients[slot][(probe * 9 + 3 * alpha + beta) * natoms + source] += d;
                        }
                    }
                }
                // --- term 1: a finite SD field on the source, FC probes ---
                for component in 0..6 {
                    let operator = &sd_operators[source * 6 + component];
                    let norm = operator.max_abs();
                    // A component killed by the molecular symmetry has an
                    // exactly zero field and an exactly zero probe, so it
                    // contributes nothing on either side.
                    if norm == 0.0 {
                        continue;
                    }
                    let c = amplitude / norm;
                    let plus = spin_response(&mut state, &operator.scaled(c));
                    let minus = spin_response(&mut state, &operator.scaled(-c));
                    for probe in 0..natoms {
                        let d = (plus.trace_product(&fc_operators[probe]).expect("trace")
                            - minus.trace_product(&fc_operators[probe]).expect("trace"))
                            / (2.0 * c);
                        // The same six-component storage production uses: the
                        // symmetric (α, β) pair this component stands for.
                        for alpha in 0..3 {
                            for beta in 0..3 {
                                if symmetric_pair_index(alpha, beta) == component {
                                    quotients[slot]
                                        [(probe * 9 + 3 * alpha + beta) * natoms + source] += d;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut worst = [0.0_f64; 3];
        let mut dominant = None::<(usize, f64, f64)>;
        for probe in 0..natoms {
            for source in 0..natoms {
                if probe == source {
                    continue;
                }
                let tensor = analytic(probe, source);
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let index = (probe * 9 + 3 * alpha + beta) * natoms + source;
                        let reference = tensor[alpha][beta];
                        for (slot, w) in worst.iter_mut().enumerate() {
                            *w = w.max((reference - quotients[slot][index]).abs());
                        }
                        if dominant.is_none_or(|(_, _, best)| reference.abs() > best) {
                            dominant = Some((index, reference, reference.abs()));
                        }
                    }
                }
            }
        }
        let (index, reference, _) = dominant.expect("a nonzero cross component");
        for (slot, w) in worst.iter().enumerate() {
            println!(
                "K^(FC-SD cross) analytic vs finite-field: amplitude = {:.1e} -> {:.4e} abs, \
                 {:.4e} rel",
                amplitudes[slot],
                w,
                w / scale
            );
        }
        let d: Vec<f64> = (0..amplitudes.len())
            .map(|slot| quotients[slot][index])
            .collect();
        let ratio = (d[0] - d[1]) / (d[1] - d[2]);
        let richardson = (4.0 * d[2] - d[1]) / 3.0;
        let extrapolated_relative = (reference - richardson).abs() / scale;
        println!(
            "K^(FC-SD cross) dominant component: analytic {reference:+.9e} a.u., D = [{:.9e}, \
             {:.9e}, {:.9e}]; Richardson ratio {ratio:.4}; extrapolated {richardson:.9e}; \
             |K_analytic - Richardson| = {:.4e} ({extrapolated_relative:.4e} rel)",
            d[0],
            d[1],
            d[2],
            (reference - richardson).abs()
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the FC-SD cross FD quotient does not converge as c^2 (Richardson ratio {ratio:.4}) \
             — the comparison is REJECTED"
        );
        assert!(
            extrapolated_relative <= 1.0e-6,
            "analytic K^(FC-SD cross) vs the finite-field oracle: {extrapolated_relative:e} \
             relative after Richardson extrapolation — that is a NORMALIZATION disagreement, not \
             a truncation"
        );
    }

    /// design §9.2 gate for the PSO channel: `K^PSO` against a REAL finite
    /// IMAGINARY-field calculation — a full COMPLEX SCF with `c·iΦ^{N',β}`
    /// added to the Hamiltonian, Richardson-arbitrated.
    ///
    /// # Why this gate is the one PSO needed
    ///
    /// PSO is the only channel that leaves the collinear real solver: it is
    /// anti-Hermitian and singlet, so it goes through
    /// [`crate::magnetic::susceptibility::ImaginarySector`] with an
    /// EXCHANGE-ONLY kernel — the charge legs are asserted silent by
    /// `assert_imaginary_sector_is_exchange_only`, which is a statement about
    /// a registry, not about a converged density. This oracle tests the
    /// statement itself: the displaced SCF uses the FULL Hamiltonian, charge
    /// terms and all, and if any of them contributed to the imaginary sector
    /// the quotient would not converge to the analytic value.
    ///
    /// H₂ cannot be the fixture: with only `s` functions on a line every PSO
    /// integral vanishes by symmetry (`K^PSO(H₂) = 0` exactly, which the
    /// order-of-magnitude test prints), so the gate would be vacuous. Water is.
    ///
    /// # Measured on water
    ///
    /// The ladder is read on the tensor component carrying the largest
    /// analytic `|K^PSO_αβ|`; `|K − D(c)|` is the worst over all components of
    /// all ordered distinct pairs, on a tensor scale of `9.283e-9 a.u.`
    ///
    /// ```text
    ///   K^PSO (dominant component)        = −9.283259976e-9 a.u.
    ///   |K − D(c)|  c = 6.4e-3   2.5754e-12   (2.7742e-4 rel)
    ///               c = 3.2e-3   6.4410e-13   (6.9383e-5 rel)
    ///               c = 1.6e-3   1.6102e-13   (1.7345e-5 rel)
    ///   D = [−9.282781890e-9, −9.283140446e-9, −9.283230091e-9]
    ///   Richardson ratio (D_h − D_h/2)/(D_h/2 − D_h/4) = 3.9997  [3.5, 4.5]
    ///   Richardson extrapolation                       = −9.283259973e-9
    ///   |K_analytic − Richardson| = 3.4183e-18            (3.6823e-10 rel)
    /// ```
    ///
    /// The raw step is truncation-limited (`1.7e-5` at `c = 1.6e-3`, falling
    /// as `c²` with a ratio of 4.000), so the AGREEMENT is read off the
    /// extrapolated quotient: `3.7e-10` relative. That number also arbitrates
    /// the sector claim — a charge-leg contribution leaking into the imaginary
    /// response would appear here as an O(1) discrepancy, because the
    /// displaced SCF carries the full Hamiltonian while the analytic route
    /// carries the exchange-only kernel.
    #[test]
    fn the_pso_coupling_matches_a_finite_imaginary_field_complex_scf() {
        use crate::magnetic::field::imaginary_fd_reference::{
            displaced_imaginary_density, tight_complex_scf_options,
        };
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let (calculator, mut state, options) = tight_state(&molecule);
        let natoms = molecule.len();
        let shells = crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)
            .expect("Coulomb basis");
        let mut phi: Vec<Matrix> = Vec::with_capacity(3 * natoms);
        for atom in molecule.atoms() {
            let pso = crate::formula::coulomb::pso_matrices(&shells, atom.position)
                .expect("PSO operators");
            for block in pso.iter() {
                phi.push(block.scaled(-PARAMAGNETIC_SPIN_ORBIT_PREFACTOR));
            }
        }
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J");
        let analytic = |probe: usize, source: usize| -> [[f64; 3]; 3] {
            result
                .pairs
                .iter()
                .find(|p| p.atoms == (probe, source))
                .and_then(|p| p.tensors)
                .expect("computed pair")
                .pso
        };
        let mut scale = 0.0_f64;
        for probe in 0..natoms {
            for source in 0..natoms {
                if probe == source {
                    continue;
                }
                let tensor = analytic(probe, source);
                for row in &tensor {
                    for value in row {
                        scale = scale.max(value.abs());
                    }
                }
            }
        }
        assert!(
            scale > 1.0e-12,
            "K^PSO is not resolvably nonzero on water ({scale:e}) — the FD gate would compare two \
             zeros"
        );

        let scf = tight_complex_scf_options();
        // A strict factor-two ladder in the AMPLITUDE of the added Fock block,
        // the same normalization the FC and SD gates use.
        let amplitudes = [6.4e-3_f64, 3.2e-3_f64, 1.6e-3_f64];
        // `quotients[slot][((probe, alpha), (source, beta))]`, flattened.
        let stride = 3 * natoms;
        let mut quotients = vec![vec![0.0_f64; stride * stride]; amplitudes.len()];
        let mut reached = vec![false; stride * stride];
        for (slot, &amplitude) in amplitudes.iter().enumerate() {
            for source in 0..natoms {
                for beta in 0..3 {
                    let operator = &phi[source * 3 + beta];
                    let norm = operator.max_abs();
                    // A component that vanishes by symmetry has an exactly zero
                    // perturbation AND an exactly zero probe contraction, so it
                    // contributes nothing on either side; skipping it keeps the
                    // displaced SCF away from a 0/0 amplitude.
                    if norm == 0.0 {
                        continue;
                    }
                    let c = amplitude / norm;
                    let plus =
                        displaced_imaginary_density(&state, &options, &scf, &operator.scaled(c))
                            .expect("displaced complex SCF (+)");
                    let minus =
                        displaced_imaginary_density(&state, &options, &scf, &operator.scaled(-c))
                            .expect("displaced complex SCF (-)");
                    for probe in 0..natoms {
                        for alpha in 0..3 {
                            let d_plus =
                                phi[probe * 3 + alpha].trace_product(&plus).expect("trace");
                            let d_minus =
                                phi[probe * 3 + alpha].trace_product(&minus).expect("trace");
                            let index = (probe * 3 + alpha) * stride + (source * 3 + beta);
                            quotients[slot][index] = (d_plus - d_minus) / (2.0 * c);
                            reached[index] = probe != source;
                        }
                    }
                }
            }
        }
        // Arbitrate on the component carrying the largest analytic value.
        let mut dominant = None::<(usize, f64, f64)>;
        let mut worst = vec![0.0_f64; amplitudes.len()];
        for probe in 0..natoms {
            for source in 0..natoms {
                if probe == source {
                    continue;
                }
                let tensor = analytic(probe, source);
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let index = (probe * 3 + alpha) * stride + (source * 3 + beta);
                        if !reached[index] {
                            continue;
                        }
                        let reference = tensor[alpha][beta];
                        for (slot, w) in worst.iter_mut().enumerate() {
                            *w = w.max((reference - quotients[slot][index]).abs());
                        }
                        if dominant.is_none_or(|(_, _, best)| reference.abs() > best) {
                            dominant = Some((index, reference, reference.abs()));
                        }
                    }
                }
            }
        }
        let (dominant_index, reference, _) =
            dominant.expect("at least one PSO component survives symmetry");
        for (slot, w) in worst.iter().enumerate() {
            println!(
                "K^PSO analytic vs finite-imaginary-field complex SCF: amplitude = {:.1e} -> \
                 {:.4e} abs, {:.4e} rel",
                amplitudes[slot],
                w,
                w / scale
            );
        }
        let d: Vec<f64> = (0..amplitudes.len())
            .map(|slot| quotients[slot][dominant_index])
            .collect();
        let ratio = (d[0] - d[1]) / (d[1] - d[2]);
        let richardson = (4.0 * d[2] - d[1]) / 3.0;
        let extrapolated_relative = (reference - richardson).abs() / scale;
        println!(
            "K^PSO dominant component: analytic {reference:+.9e} a.u., D = [{:.9e}, {:.9e}, \
             {:.9e}]; Richardson ratio {ratio:.4}; extrapolated {richardson:.9e}; \
             |K_analytic - Richardson| = {:.4e} ({extrapolated_relative:.4e} rel)",
            d[0],
            d[1],
            d[2],
            (reference - richardson).abs()
        );
        // design §15: the arbitration comes FIRST — without a quadratic approach
        // the comparison below is not a statement about a limit.
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the PSO FD quotient does not converge as c^2 (Richardson ratio {ratio:.4}) — the \
             comparison is REJECTED"
        );
        println!(
            "K^PSO finest raw step (c = 1.6e-3) relative deviation {:.4e} — O(c^2) truncation, \
             which the ratio above certifies and the extrapolation removes",
            worst[2] / scale
        );
        // The AGREEMENT test is on the extrapolated quotient: a wrong
        // prefactor (α², the sign of Φ, the 1/3 of the isotropic average)
        // moves this by O(1); a wrong step does not move it at all.
        assert!(
            extrapolated_relative <= 1.0e-6,
            "analytic K^PSO vs the finite-imaginary-field complex SCF: {extrapolated_relative:e} \
             relative after Richardson extrapolation — that is a NORMALIZATION disagreement, not \
             a truncation"
        );
    }

    #[test]
    fn open_shell_pso_matches_finite_imaginary_nuclear_moment_scf() {
        use crate::magnetic::field::imaginary_fd_reference::{
            displaced_imaginary_density, tight_complex_scf_options,
        };
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let cation =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("cation");
        let (calculator, mut state, options) = tight_state(&cation);
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J of the water cation");
        assert!(result.converged);
        let mut largest = (0, 0, 0, 0, 0.0_f64);
        for pair in &result.pairs {
            let tensor = pair.tensors.expect("coupling tensors").pso;
            for (a, row) in tensor.into_iter().enumerate() {
                for (b, element) in row.into_iter().enumerate() {
                    if element.abs() > largest.4.abs() {
                        largest = (pair.atoms.0, pair.atoms.1, a, b, element);
                    }
                }
            }
        }
        let (probe, source, a, b, analytic) = largest;
        assert!(analytic.abs() > 1.0e-12);
        let shells = crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)
            .expect("Coulomb basis");
        let pso = |atom: usize, axis: usize| {
            crate::formula::coulomb::pso_matrices(&shells, cation.atoms()[atom].position)
                .expect("PSO")[axis]
                .scaled(-PARAMAGNETIC_SPIN_ORBIT_PREFACTOR)
        };
        let probe_operator = pso(probe, a);
        let source_operator = pso(source, b);
        let scf = tight_complex_scf_options();
        let amplitudes = [6.4e-3, 3.2e-3, 1.6e-3, 8.0e-4];
        let differences = amplitudes.map(|amplitude| {
            let h = amplitude / source_operator.max_abs();
            let moment = |step| {
                let density = displaced_imaginary_density(
                    &state,
                    &options,
                    &scf,
                    &source_operator.scaled(step),
                )
                .expect("complex UHF PSO field");
                probe_operator
                    .trace_product(&density)
                    .expect("moment derivative")
            };
            (moment(h) - moment(-h)) / (2.0 * h)
        });
        let ratios = [
            (differences[0] - differences[1]) / (differences[1] - differences[2]),
            (differences[1] - differences[2]) / (differences[2] - differences[3]),
        ];
        let richardson = (4.0 * differences[3] - differences[2]) / 3.0;
        let relative = ((richardson - analytic) / analytic).abs();
        println!(
            "Water cation PSO K[{probe},{source}][{a},{b}], analytic {analytic:.9e}, \
             amplitudes {amplitudes:?} Eh, differences {differences:?}, \
             Richardson ratios {ratios:?}, error {relative:.3e}"
        );
        assert!(ratios.iter().all(|ratio| (3.5..=4.5).contains(ratio)));
        assert!(relative < 1.0e-6);
    }

    /// **The channel ORDERING on a real molecule**, reported per channel with
    /// the qualitative expectation stated and then checked against the
    /// measurement — including where it FAILS.
    ///
    /// The textbook expectations for light elements are (i) FC dominates
    /// one-bond X–H couplings, and (ii) PSO and DSO largely cancel. This test
    /// prints what the model actually gives, per pair, as a fraction of the
    /// total.
    ///
    /// # Measured on water, and where the expectation FAILS
    ///
    /// ```text
    ///   O–H (one bond)  total +4.0494e-9 a.u.  J = −8.360 Hz  ΔJ = −80.803 Hz
    ///     PSO +3.8653e-9 (+95.5%) > SD −6.1377e-10 (−15.2%)
    ///       > DSO +4.4475e-10 (+11.0%) > FC +3.5318e-10 (+8.7%)
    ///     PSO + DSO = +4.3100e-9; |PSO| + |DSO| = 4.3100e-9 (NO cancellation)
    ///
    ///   H–H (two bonds) total −5.7445e-9 a.u.  J = −87.445 Hz ΔJ = +54.929 Hz
    ///     FC −5.6253e-9 (+97.9%) > DSO −4.0406e-10 (+7.0%)
    ///       > PSO +2.5564e-10 (−4.5%) > SD +2.9195e-11 (−0.5%)
    ///     PSO + DSO = −1.4842e-10; |PSO| + |DSO| = 6.5970e-10 (78% cancels)
    /// ```
    ///
    /// **H–H behaves as expected**: Fermi-contact dominated (13.9× the next
    /// channel), with PSO and DSO opposite in sign and 78% cancelling.
    ///
    /// **O–H does NOT**: the one-bond O–H coupling is PSO-dominated (95.5% of
    /// the total), FC is the SMALLEST of the four channels, and PSO and DSO
    /// have the SAME sign and do not cancel at all. This is a statement about
    /// the model, and it is the FC channel that is anomalous rather than PSO:
    /// `|K^FC(O,H)| = 3.53e-10` is 16× SMALLER than `|K^FC(H,H)| = 5.63e-9`,
    /// although a one-bond coupling should be much the larger of the two. The
    /// cause is the one [`FERMI_CONTACT_MODEL_CAVEAT`] names — the contact
    /// density at oxygen is carried by a valence `2s` amplitude with no core
    /// `s` shell beneath it and no cusp, so it is suppressed exactly where it
    /// should dominate. The PSO channel is not suspect by association: its own
    /// normalization is arbitrated to `3.7e-10` relative against a finite
    /// imaginary field
    /// (`the_pso_coupling_matches_a_finite_imaginary_field_complex_scf`).
    #[test]
    fn the_water_j_channel_ordering_is_reported_against_the_expectation() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let (calculator, mut state, options) = tight_state(&molecule);
        let result = spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut state,
            &options,
            &tight_solver(),
        )
        .expect("J");
        println!(
            "DIAGNOSTIC [experimental] water J channel ordering (reduced K, a.u.; J and dJ in Hz):"
        );
        for pair in &result.pairs {
            let values = channel_values(pair);
            let total = pair.reduced_total_au().expect("complete");
            let names = ["FC", "SD", "PSO", "DSO"];
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|a, b| values[*b].abs().total_cmp(&values[*a].abs()));
            let ranking: Vec<String> = order
                .iter()
                .map(|channel| {
                    format!(
                        "{} {:+.4e} ({:+.1}%)",
                        names[*channel],
                        values[*channel],
                        100.0 * values[*channel] / total
                    )
                })
                .collect();
            let elements = (
                crate::molecule::element_symbol(molecule.atoms()[pair.atoms.0].atomic_number)
                    .unwrap_or("X"),
                crate::molecule::element_symbol(molecule.atoms()[pair.atoms.1].atomic_number)
                    .unwrap_or("X"),
            );
            println!(
                "  {:?} {}-{}: total {:+.4e} a.u., J = {} Hz, dJ = {} Hz; {}",
                pair.atoms,
                elements.0,
                elements.1,
                total,
                pair.j_hz
                    .map(|v| format!("{v:+.3}"))
                    .unwrap_or_else(|| "untabulated".to_string()),
                pair.j_anisotropy_hz()
                    .map(|v| format!("{v:+.3}"))
                    .unwrap_or_else(|| "untabulated".to_string()),
                ranking.join(" > ")
            );
            // PSO vs DSO: the expectation is a partial cancellation. Printed as
            // a measured ratio, asserted only to be finite — an expectation
            // that is checked by an assertion it cannot fail is not a check.
            let cancellation = (values[2] + values[3]).abs()
                / (values[2].abs() + values[3].abs()).max(f64::MIN_POSITIVE);
            println!(
                "      PSO + DSO = {:+.4e} a.u., |PSO| + |DSO| = {:.4e} a.u.; residual fraction \
                 {cancellation:.3} (0 = complete cancellation, 1 = none)",
                values[2] + values[3],
                values[2].abs() + values[3].abs()
            );
            for (channel, value) in values.iter().enumerate() {
                assert!(value.is_finite(), "{} is not finite", names[channel]);
            }
        }
        // The one statement that DOES hold robustly in this model and is worth
        // gating: the H–H pair of water is Fermi-contact dominated.
        let hh = result
            .pairs
            .iter()
            .find(|pair| pair.atoms == (1, 2))
            .expect("the H-H pair");
        let values = channel_values(hh);
        let fc = values[0].abs();
        let rest = values[1].abs().max(values[2].abs()).max(values[3].abs());
        println!("water H-H: |K^FC| / max |other channel| = {:.2}", fc / rest);
        assert!(
            fc > 5.0 * rest,
            "the water H-H coupling is not Fermi-contact dominated (|FC| = {fc:e}, largest other \
             channel {rest:e}) — if this ever fires it is a finding about the model, not a \
             tolerance to relax"
        );
    }
}
