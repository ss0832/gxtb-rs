// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin response: collinear susceptibilities, nuclear spin–spin coupling, and
//! the non-collinear / spin-spiral / magnon layer (plan track spin response = design §9).
//!
//! HONESTY NOTE (track-wide, the same rule [`crate::magnetic`] sets): g-xTB's
//! spin term is a mean-field quadratic form `E_spin = ½ Σ W_{ll'} m⃗_l·m⃗_{l'}`
//! in the shell magnetizations. Everything here verifies FUNCTIONAL FORM
//! exactly — sum rules, symmetries, the collinear limit, units — and any
//! mapping onto a Heisenberg model or a magnon spectrum is an INTERPRETATION
//! of that quadratic form, reported `[experimental]`.
//!
//! And the same refusal rule: a quantity this track cannot compute yet is a
//! typed, stage-named [`crate::error::GxtbError::NotImplemented`], never a
//! zero. The one place a zero IS returned is where it is an exact theorem
//! (the uniform Zeeman occ–virt block, below), and there it is returned as a
//! REFUSAL of the wrong question rather than as an answer.
//!
//! # Layout
//!
//! | module | design | item | state |
//! |---|---|---|---|
//! | [`collinear`] | §9.1 | collinear spin response | the local (shell-resolved) spin susceptibility `χ_spin(A,A') = ∂m_A/∂h_{A'}` — **computed** for a molecular / Γ state, closed or open shell; a PERIODIC state is refused by name (the periodic open-shell response) |
//! | [`coupling`] | §9.2 | nuclear-moment perturbations and hyperfine terms | nuclear-moment perturbations; the **Fermi-contact channel** `K^FC_{NN'}` is computed and gated, SD/PSO/DSO are deferred, so `J` itself is still refused |
//! | [`noncollinear`] | §9.3 | The molecular noncollinear SCF / the commensurate lab-frame spin spiral | the 2×2 spin-block density, the SU(2)-covariant exchange (direct AND the dynamic-`λ(q)` level shift) and spin terms, the full spinor Fock of a genuinely non-collinear density, the **spinor SCF** (the `2n` complex pencil against `S ⊗ 1₂`, with a constant spinor field operator when a finite-field oracle needs one), and — the **commensurate LAB-FRAME spin spiral** on the Born–von-Kármán torus (`lab_frame_spiral_energy`, the commensurate lab-frame spin spiral) — all **computed** and gated. The SYMMETRY-PROJECTED spinor SCF of The symmetry-projected spinor SCF is computed too (`SpiralSector`, `run_noncollinear_scf_projected`, `projected_lab_frame_spiral_energy`): the generalized-translation Reynolds projector constrains the SCF to the spiral's own sector, so a commensurate `q_s` that is a SADDLE outside that sector — where the unconstrained SCF left the sector with a residual of `9.488e-1` — now converges inside it at `3.916e-16` and `require_spiral_preserved` passes. The ROTATING frame (the rotating-frame spin spiral) is still refused, blocked on design §12 (the primitive-cell Fock) |
//! | [`magnon`] | §9.3 | noncollinear g-xTB (the molecular magnon steps landed; MRSF-TDA refused — see the note below the table) | the spin-flip operator `D + K̃`, its **Goldstone gate**, its `LinearKernel` conformance (self-adjoint in `⟨,⟩_g`, positive on the Goldstone complement, R-linear — MEASURED), and `χ⁺⁻` as a shell×shell Hermitian matrix — **computed** at `q = 0` on a molecular reference (closed shell = the triplet spin-flip response, or UHF), deflated against the Goldstone mode, with the uniform-field sum rule, the singlet identity `χ⁺⁻ = −χ_spin` and a finite-transverse-field non-collinear SCF oracle (Zeeman-gapped) as gates; on all three surfaces (`--magnon`, `gxtb_native.magnon`, `GxTB.get_magnon`). A periodic / finite-`q` magnon is refused by name |
//!
//! # The lab-frame spiral versus the spinor band structure
//!
//! Two different objects are easily conflated here, and the magnon row once
//! named the wrong one in its refusal. Read them as:
//!
//! * **the commensurate lab-frame spiral** (`noncollinear`), COMPUTED, and
//!   its symmetry-projected SCF (the symmetry-projected spinor SCF) with it;
//! * **the spinor BAND structure** — a per-spin `k` stack — which the
//!   finite-`q` magnon needs and which does NOT exist. `integrals::kscf`
//!   ships the solver half (`SpinorImageOperator`, the `2n` complex pencil
//!   against `S ⊗ 1₂`); the other half, a spin-polarized PERIODIC reference
//!   to fold, is blocked because the k-point SCF refuses open shells
//!   ("k-point SCF (kpoint_grid) supports closed-shell systems only").
//!
//! So the commensurate-q magnon step is not unblocked by the spiral work, and `spin::magnon`'s refusal
//! names the band structure rather than the spiral for that reason.
//!
//! # What "computed" means here (the measured gates)
//!
//! ```text
//!   χ_spin, water              max |χ| = 3.635459e0
//!                              Σ_A' χ(A,A') = 1.332e-15   (gate 1e-10)
//!                              χ(A,A') − χ(A',A) = 2.498e-16
//!   χ_spin, water cation       vs displaced-field UHF 4.3157e-7 (gate 1e-6),
//!                              Richardson ratio 3.990
//!   K^FC, water cation         max |K| = 5.587425e-8 a.u.
//!                              K(N,N') − K(N',N) = 5.582e-20 (gate 1e-8)
//!                              vs finite-FC-field UHF 9.4822e-8 rel (gate 1e-6)
//!   J^FC (magnetic::j_coupling) water  rel symmetry 2.436e-13 (gate 1e-8)
//!                              water  rigid-motion 2.740e-12 (gate 1e-10)
//!                              H2     K = 7.636632e-8 a.u.,
//!                                     J(1H,1H) = 1.1625e3 Hz [experimental],
//!                                     J(1H,2H) = 1.7845e2 Hz [experimental]
//!                              H2     vs Richardson-extrapolated FC-field UHF
//!                                     4.8430e-8 rel (ratio 3.998, gate 1e-6)
//!   non-collinear              E_spin, E_x SU(2) invariant to 2.1e-17 / 2.2e-16
//!                              (gate 1e-10); the Frobenius mis-pairing drifts
//!                              4.8717e-3 Eh on the same rotation
//!   spinor SCF, water cation   collinear limit BIT-IDENTICAL to the UHF
//!                              driver (145 f64 words, E = -6.60082013e0 Eh
//!                              in 57 cycles); E SU(2) invariant to 3.553e-15
//!                              with max |P^ab| = 2.3485e-1
//!   magnon, water cation       Goldstone (D+K)[U_rot] = 3.477e-13 (gate 1e-8)
//!                              with both legs 3.2656e-1; chi+- Hermitian to
//!                              8.105e-15 at max |chi| = 3.4449e0
//!   The commensurate lab-frame spin spiral lab-frame spiral,     E(q_s + G) - E(q_s) = 0.000e0 Eh/cell,
//!   H4 chain (4.8 bohr)        E(+q_s) - E(-q_s) = 0.000e0,
//!                              global SU(2) 1.110e-16 Eh/cell (gate 1e-10),
//!                              at max |m_A| = 9.492e-1, max |P^ab| = 4.740e-1;
//!                              q_s = 0 on production's collinear branch with
//!                              max |P^ab| = 0.0 EXACTLY; generalized
//!                              translation residual 4.580e-16 (q_s = 0) and
//!                              1.138e-15 (q_s = b1/2), against 9.488e-1 at
//!                              q_s = b1/4 where the unconstrained SCF LEAVES
//!                              the spiral sector and the energy is refused
//! ```
//!
//! # The scope statement that has to come first (design §9.1)
//!
//! A UNIFORM Zeeman term `±(g/4)B_z S` is proportional to the METRIC within
//! each spin channel. Its occupied–virtual block therefore vanishes
//! identically, `U = 0`, and for a gapped system at fixed `(N_α, N_β)`
//!
//! ```text
//!   χ_spin(uniform) = 0     exactly.
//! ```
//!
//! The uniform spin susceptibility is a FERMI-LEVEL / OCCUPATION response, and
//! it goes on the same deferral ledger as the metallic response — it is not
//! something this track is failing to converge. The deliverable is the LOCAL
//! (shell-resolved) susceptibility `χ_spin(A,A') = ∂m_A/∂h_{A'}`, whose exact
//! `Σ_{A'} χ(A,A') = 0` sum rule is precisely the uniform statement above and
//! is enforced here at operator level
//! ([`collinear::shell_spin_field_ao_operator`]).

pub mod angular;
pub mod broken_symmetry;
pub mod collinear;
pub mod coupling;
pub mod g_tensor;
pub mod generalized_ks;
pub mod magneto_optical;
pub mod magnetoelectric;
pub mod magnon;
pub mod noncollinear;
pub mod slater;
pub mod spin_orbit;
pub mod spin_orbit_scf;

pub use angular::{AngularMomentum, MAX_ANGULAR_MOMENTUM, SpinOrbitShell, lande_eigenvalue};
pub use broken_symmetry::{
    BROKEN_SYMMETRY_CONVENTION, BROKEN_SYMMETRY_HARTREE_TO_CM, BrokenSymmetryExchange,
    BrokenSymmetryRequest, SpinDeterminant, broken_symmetry_exchange, spin_squared,
};
pub use collinear::{
    LocalSpinField, LocalSpinSusceptibility, SpinMirroredResponse, SpinReference,
    local_spin_susceptibility, local_spin_susceptibility_with_config, shell_spin_field_ao_operator,
    spin_mirrored_response, uniform_spin_magnetizability,
};
pub use coupling::{
    AtomPairCoupling, ChannelValue, CouplingTensors, DIAMAGNETIC_SPIN_ORBIT_PREFACTOR,
    DsoGridLevelValue, DsoGridReport, FERMI_CONTACT_MODEL_CAVEAT, NuclearMomentChannel,
    NuclearMomentPerturbation, PARAMAGNETIC_SPIN_ORBIT_PREFACTOR, SPIN_DIPOLE_PREFACTOR,
    SpinSpinCoupling, coupling_reference, fermi_contact_ao_operator, fermi_contact_couplings,
    fermi_contact_couplings_with_config, reduced_coupling_to_hz, spin_spin_couplings,
    spin_spin_couplings_with_config,
};
pub use g_tensor::{GTensor, g_tensor};
pub use magneto_optical::{MagnetoOptical, MagnetoOpticalAtFrequency, magneto_optical_response};
pub use magnetoelectric::{Magnetoelectric, magnetoelectric_response};
pub use magnon::{
    MagnonOperator, MagnonOptions, MagnonSusceptibility, magnon_susceptibility,
    magnon_susceptibility_with_options,
};
pub use noncollinear::{
    ComplexBlock, ExchangePairing, LabFrameSpiral, MagnonPerturbation, NoncollinearExchange,
    NoncollinearExchangeRoute, NoncollinearFockTerms, NoncollinearKernelAdjoints,
    NoncollinearScfInput, NoncollinearScfResult, NoncollinearSpinTerm, RotatingFrameOverlap,
    SpinBlockDensity, SpinBlockOperator, SpinRotation, SpinSpiral, SpinorOccupation, SpiralEnergy,
    SpiralSector, extract_core_hamiltonian, frozen_magnon_frequency, heisenberg_exchange,
    lab_frame_spiral_energy, noncollinear_energy_and_focks, noncollinear_exchange,
    noncollinear_scf, noncollinear_spin_energy_and_fock, noncollinear_spinor_focks,
    projected_lab_frame_spiral_energy, run_noncollinear_scf, run_noncollinear_scf_projected,
    spinor_operator_energy, spiral_energy, spiral_site_rotations,
};
pub use slater::{
    SLATER_ZETA_REJECTION, period, rejected_slater_zeta, slater_effective_charge,
    valence_principal_number,
};
pub use spin_orbit::{
    SpinOrbitParameters, ZetaModel, ZetaSource, parse_zeta_table, zeta_model_by_name,
};
pub use spin_orbit_scf::{
    AnisotropyAxis, DzyaloshinskiiMoriya, MagneticAnisotropy, SpinOrbitOperator, SpinOrbitScf,
    SpinOrbitScfOptions, SpinOrbitShellEntry, dzyaloshinskii_moriya, magnetic_anisotropy,
    spin_orbit_operator, spin_orbit_scf,
};
