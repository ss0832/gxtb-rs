// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SCF options, run-state containers, and per-cycle data.

use super::*;

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedScfOptions {
    pub scf: ScfOptions,
    /// Uniform external electric field (a.u.); enters the SCF Fock through the
    /// Mulliken-charge and atomic-dipole channels (E = -F . mu).
    pub electric_field: Option<[f64; 3]>,
    /// Uniform external MAGNETIC field (a.u.), plus the controls of the
    /// finite-`B` Hamiltonian it selects
    /// ([`crate::magnetic::MagneticFieldRequest`]).
    ///
    /// Structurally UNLIKE `electric_field`: a finite `B` makes every
    /// two-centre block complex (the London pair phase), so the state cannot be
    /// represented in the real-symmetric production driver at all. The field
    /// therefore does not enter the driver's own Fock; the real SCF converges
    /// first — its converged geometry/basis is the zero-field reference the
    /// finite-`B` Hamiltonian is built on, and the q-vSZP basis response to `B`
    /// is zero at this order because its drivers (charges, coordination
    /// numbers) are real and `B`-even — and a `c64` Hermitian SCF then
    /// converges IN the field
    /// ([`crate::magnetic::magnetic_field_scf`]), landing on
    /// [`GeneratedScfState::magnetic_field`].
    ///
    /// `None` (the default) is a literal no-op: the driver's branch is a match
    /// on this `Option`, so every existing path is arithmetically untouched and
    /// bit-identical. `Some` with `field = [0,0,0]` is a DIFFERENT request — it
    /// runs the complex SCF at zero field, which reaches the same fixed point
    /// through a different iteration.
    pub magnetic_field: Option<crate::magnetic::MagneticFieldRequest>,
    /// ALPB implicit solvation. `None` (default) is gas phase, and the whole
    /// solvation path is then ABSENT rather than merely zero — no Born radii,
    /// no surface quadrature, and arithmetic bit-identical to a build without
    /// the feature.
    ///
    /// MOLECULAR ONLY: the Born radii and the SASA are cluster constructions,
    /// so a periodic input is refused rather than silently treated as a
    /// molecule — the failure mode would be a plausible solvation free energy
    /// for a crystal, which is meaningless.
    pub solvation: Option<crate::solvation::SolvationRequest>,
    pub initial_charges: Option<Vec<f64>>,
    /// Warm-start DENSITY for the SCC loop (`None` = the default EEQ-BC
    /// charge guess path, bit-identical when unset). A rotated post-SCF
    /// density — e.g. after following a stability-analysis instability
    /// eigenvector — steers the SCF into a different basin; the converged
    /// result is still verified by the usual tolerances, so a guess can only
    /// change WHICH fixed point is found, never whether it is one. Shape must
    /// be `nao × nao`; a shape mismatch falls back to the default guess
    /// rather than erroring (a guess is a hint, not input data).
    pub initial_density: Option<crate::matrix::Matrix>,
    /// Spin-resolved warm-start densities for the unrestricted path (same
    /// contract as `initial_density`; the total-density guess cannot
    /// warm-start an open-shell SCF without discarding the magnetization).
    /// When `Some`, both channels seed the UHF loop; `initial_density` is
    /// then ignored on the unrestricted path.
    pub initial_spin_density: Option<(crate::matrix::Matrix, crate::matrix::Matrix)>,
    /// Run the SCF unrestricted on a multiplicity-1 closed-shell molecule
    /// (`Nα = Nβ = N/2`). `false` (default) keeps the historical routing:
    /// multiplicity 1 always runs restricted, so every existing path is
    /// arithmetically untouched. `true` is the escape hatch for following an
    /// RHF → UHF stability instability into its broken-symmetry basin (the
    /// rotated spin guess in `initial_spin_density` would otherwise be
    /// symmetrized away by a restricted loop). Refused with any multiplicity
    /// other than 1 (those already run unrestricted) and with an odd electron
    /// count.
    pub force_unrestricted: bool,
    /// Return the state even when the SCF did not converge.
    ///
    /// `false` (the default) keeps the hard guard: an unconverged density that
    /// reaches an energy report is worse than an error, because it looks like a
    /// result. DC sets this, and ONLY DC: it deliberately asks for a one-cycle
    /// SCF as a way to obtain the one-electron setup (overlap, `H0`, the SCC
    /// potential builder) without paying for a full molecular solve, then
    /// converges the density itself. The state's density is a seed there, never
    /// an answer.
    pub permit_unconverged_scf: bool,
    /// Settle an open-shell state that filled one component of a shell that
    /// is degenerate in the symmetry of its geometry, after the SCF: the π
    /// shell of a nearly linear molecule is put on the lower of its two
    /// symmetric orientations ([`crate::response::pi_orientation`]), and a
    /// state that breaks a discrete symmetry (CH₃O, C₅H₅, CH₄⁺, …) is
    /// converged tightly, followed down from a saddle in the orbital
    /// rotations and compared with its neighbouring minima
    /// ([`crate::response::degenerate_shell`]). `true` (the default) makes
    /// the energy, gradient, Hessian and responses of such a molecule the
    /// lowest state's whatever density the SCF started from; it runs extra
    /// SCFs (and, for the discrete case, orbital-Hessian eigenvalues) for
    /// those molecules and does nothing for every other one. `false` keeps
    /// the state where the SCF stopped (a state chosen on purpose, and the
    /// step's own SCFs).
    pub settle_degenerate_shell: bool,
    /// Which molecules are probed for a reference left on a saddle of the
    /// energy in the orbital rotations
    /// ([`crate::response::saddle_reference`]); periodic Γ cells always are.
    /// The default probes molecules with a d- or f-block element and only
    /// warns: the state stays the reference program's.
    pub saddle_check: crate::response::saddle_reference::SaddleCheck,
    /// Follow a molecule's saddle down to a minimum (`false` by default,
    /// which keeps the reference program's state and warns).
    pub descend_saddle: bool,
    /// NN-xTB per-atom parameter shifts for THIS geometry.
    ///
    /// `None` (default) is baseline g-xTB, arithmetic bit-identical. `Some` is
    /// installed by the `--nn` driver after the network has seen the molecule;
    /// it is geometry-specific, so it is recomputed whenever the geometry
    /// changes rather than cached on the calculator.
    pub nn_shifts: Option<std::sync::Arc<crate::nn::NnParameterShifts>>,
    pub basis_qeff_override: Option<Vec<f64>>,
    pub h0_shell_coordination_override: Option<Vec<f64>>,
    pub initial_charge_derivatives: Option<Vec<Vec<[f64; 3]>>>,
    pub coordination_steepness: f64,
    /// Diagonal regularizer added to the AO overlap before the SCF
    /// (`S = S_raw + shift · I`, default `1e-8`). It is part of the metric
    /// the density is converged against, so it leaks — at `O(shift · Tr P)` —
    /// into every Mulliken-partitioned quantity, while a RAW moment integral
    /// at rank 0 does not carry it. `multipole::MolecularMultipole` measures
    /// that leak (`metric_regularizer_leak`) rather than hiding it.
    pub overlap_diagonal_shift: f64,
    pub max_angular_momentum: usize,
    pub diatomic_scales: DiatomicChannelScales,
    /// INERT legacy knob: validated and settable via `DIAG_DERIVATIVE_STEP`,
    /// but no production code consumes it (every derivative that once used it
    /// is analytic). Kept for interface stability.
    pub derivative_step: f64,
    /// Request the Cartesian derivative families used by the analytic gradient.
    /// With this disabled, a single-point result has no Cartesian gradient.
    pub include_derivative_buffers: bool,
    /// design §12 (response caching and streaming (iv)): with `include_derivative_buffers`, tell the final
    /// SCC pass NOT to materialize the `3N`-long derivative families (`∂S`,
    /// `∂S̃`, periodic `∂H0_Γ`, the kernel families) nor the Mulliken `dq/dR` —
    /// the streamed gradient driver (`calculator::streamed_gradient`)
    /// contracts them itself, after the assembly has registered its adjoints.
    /// The state is then marked `ElectronicState::derivative_families_streamed`
    /// and `calculate` refuses it; `calculate_with_generated_state` takes the
    /// streamed driver when this is set.
    ///
    /// Off by default on the OPTIONS. The result-only
    /// `calculate_with_generated_scf`, the CLI single point and
    /// `gxtb_rs.calculate` turn it on for an eligible MOLECULE (decision
    ///; `calculator::streamed_gradient` module docs); a state that
    /// other code reads its families from keeps the materialized route.
    pub derivative_streaming: bool,
    /// Keep the ACP projector–overlap derivative in the PIECES it is generated
    /// in rather than expanding it to `3N` matrices (design §12 (the scaling survey)).
    ///
    /// The expansion is the largest `3N`-long family the state carries — MEASURED
    /// at 40 % of a 96-atom default run's peak — and it is an outer product of
    /// rank two in the component index, so the pieces are `5·nproj·nao` against
    /// its `3N·nproj·nao`. Whoever needs a trace against `∂B/∂R` gets it from
    /// `AcpProjectorDerivativePieces::contract`, which replays the SAME scatter
    /// the expansion does and is therefore bit-identical, not merely close.
    ///
    /// Off by default: the Hessian, the magnetic gradient and the strain
    /// response read the expanded family directly, so only a route that is
    /// known to want nothing but the gradient may turn this on.
    pub acp_projector_derivative_pieces: bool,
    /// Build the charge-scaled zeff repulsion feedback (the `charge.repulsion`
    /// energy term and its per-atom charge potential in the SCC Fock). ON by
    /// default — it is part of the production g-xTB SCC functional. The
    /// calculator forces it OFF when `CalculationOptions::include_repulsion` is
    /// off (the single-convention ownership work): the SCC energy/Fock and the assembly's repulsion legs must
    /// ride the SAME switch, otherwise the converged density is not a
    /// stationary point of the assembled (repulsion-less) energy and analytic
    /// forces disagree with FD by ~1e-3 Eh/bohr (sector-independent) — exactly
    /// what the per-sector force gates measured before this flag existed.
    pub include_repulsion_scc_feedback: bool,
    /// Real-space cutoff (bohr) for the zeff repulsion feedback kernel — the
    /// SAME value as `CalculationOptions::repulsion_cutoff_bohr` (the
    /// calculator copies it in, the single-convention ownership work). Historically the SCC side pinned a
    /// literal 50.0 while the assembly followed the calculator option, so a
    /// custom cutoff silently split the SCC functional from the assembled
    /// energy. Default 50.0 (the production value — bit-identical).
    pub repulsion_scc_cutoff_bohr: f64,
    /// Build the q-vSZP coefficient SECOND-derivative responses on each shell
    /// (`ShellBasis::second_response`) for the analytic overlap Hessian. Off by
    /// default so the hot gradient path does no extra work.
    pub need_hessian: bool,
    pub scc_max_cycles: usize,
    pub scc_charge_tolerance: f64,
    pub scc_charge_damping: f64,
    /// Use the legacy Rust SCC-variable iteration.
    ///
    /// The current reference mixes the AO density matrix with a simple
    /// warm-up and DIIS. This SCC-variable Broyden loop is retained only as a
    /// diagnostic path while comparing older reconstruction attempts.
    pub use_scc_variable_mixer: bool,
    /// k-point sampling for periodic systems (PBC Phase 5b). When set, the
    /// molecule handed to the SCF MUST be an `N₁×N₂×N₃` Born–von-Kármán
    /// supercell in cell-major replica order (as produced by
    /// [`crate::periodic::supercell`]); the diagonalization runs k-split over
    /// the Γ-centered folding grid while every Fock channel is assembled by
    /// the unchanged supercell machinery. Closed shell only. `None` (default)
    /// keeps the real Γ-point path.
    pub kpoint_grid: Option<[usize; 3]>,
    /// Fold the k grid onto its TIME-REVERSAL irreducible set (`H(−k) = H(k)*`,
    /// so `k` and `−k` contribute identically to the real-space density).
    ///
    /// OPT-IN, default `false`. Not because the reduction is doubtful — it is
    /// gated to agree with the full grid to solver precision — but because it
    /// routes the filling through the WEIGHTED Fermi solver instead of the
    /// count-conserving one, and those two are not bit-identical even where
    /// they are mathematically equal. Keeping the default on the unweighted
    /// path is what makes the bit-parity fixtures unaffected by this feature.
    ///
    /// Saves roughly half the eigensolves on a grid with genuine ±k pairs; a
    /// grid of only TRIM points (e.g. `[2,1,1]`, which is Γ plus the zone
    /// boundary) reduces to itself and saves nothing.
    pub reduce_kpoints_by_time_reversal: bool,
    /// design §12 (the Ewald structure-factor route): run the PERIODIC second-order charge kernel matrix-free —
    /// the reciprocal Ewald sum through the structure factor `|S(G)|²` and the
    /// shell potential through
    /// [`crate::integrals::PeriodicGamma2Operator`] — instead of materialising
    /// the dense `nshell × nshell` `γ_per`.
    ///
    /// OPT-IN, default `false`, and for the same reason the k-point reduction
    /// is: the reduction is gated (the operator agrees with the dense matrix to
    /// rounding), but the summation ORDER changes, so the two are not
    /// bit-identical. Keeping the default on the dense path is what leaves the
    /// bit-parity fixtures untouched.
    ///
    /// Molecular systems ignore this flag entirely — there is no Ewald sum to
    /// refactor. A periodic run that also asks for DERIVATIVE BUFFERS
    /// (`include_derivative_buffers`) still needs the dense matrix and its
    /// `∂γ₂/∂R` tables, so the flag is REFUSED there with a typed
    /// [`crate::error::GxtbError::NotImplemented`] naming the stage rather than
    /// silently falling back: a silent fallback would report a speed-up that
    /// did not happen.
    pub periodic_matrix_free_ewald: bool,
    /// Reduced periodicity (slab / chain) electrostatics gate, in Eh per cell.
    ///
    /// A slab or chain is computed with the 3D Ewald sum over its
    /// vacuum-padded cell, i.e. as an infinite stack of copies. After the SCF
    /// converges, [`crate::periodic::reduced::stack_electrostatics`] evaluates
    /// (a) for a chain the tin-foil depolarization energy `2π M_⊥²/V` the 3D
    /// sum lacks relative to the isolated system (the sum of a slab contains
    /// it) and (b) a rigorous bound on the remaining replica interaction
    /// (exponential in the vacuum for slabs, `1/L⁴` for chains). If either
    /// exceeds this tolerance the run is REFUSED with a typed error — (a) as
    /// `NotImplemented`, (b) as `InvalidInput` (thicken the vacuum). Default [`crate::periodic::reduced::DEFAULT_STACK_TOLERANCE`].
    /// Irrelevant for the 3D bulk and for molecules. Raise it only to MEASURE
    /// the stack interaction (the vacuum-convergence gates do exactly that);
    /// the energy then knowingly includes the quoted spurious term.
    pub reduced_periodicity_stack_tolerance: f64,
    /// Analysis gate for Rust's legacy outer q-vSZP basis loop.
    ///
    /// Reference water keeps a fixed 6x6 B matrix throughout SCF. Rebuilding
    /// the active basis from converged Mulliken charges therefore cannot be
    /// the production path for that matrix. Keep the legacy Rust loop as an
    /// analysis-only option.
    pub iterate_qvszp_basis_charges: bool,
    /// Analysis gate for the legacy Rust basis-coefficient response.
    ///
    /// The reference overlap (B) metric is built from the unscaled q-vSZP
    /// coefficient response: the active-basis path uses raw `p_k0/p_k2/p_k3`,
    /// while the H0-specific `pa_h0_qvszp_*_scal` factors belong to a separate
    /// H0 path. Keep the legacy H0-scaled response as an analysis-only overlap
    /// regression option.
    pub use_h0_scaled_qvszp_basis_response: bool,
    /// Production q-vSZP basis CN source.
    ///
    /// The q-vSZP basis CN uses an erf coordination count with the q-vSZP
    /// covalent-radius table, which is the source for the active coefficient
    /// response CN. Keep the legacy global and filtered logistic CN paths as
    /// analysis-only options.
    pub use_mctc_erf_coordination_for_qvszp_basis_cn: bool,
    /// Analysis-only q-vSZP basis-CN pair filter threshold.
    ///
    /// This cutoff can make the water H q-vSZP CN closer in isolation, but it
    /// worsens the reference overlap (B) metric. Since the reference model does
    /// not define this numeric cutoff, keep it analysis-only.
    pub qvszp_basis_cn_pair_cutoff: f64,
    /// Analysis gate for the filtered q-vSZP CN variant.
    ///
    /// Production uses the same coordination vector as the other
    /// reference-validated active-basis inputs until the exact q-vSZP CN source
    /// is mapped. Set this false only for the filtered-CN analysis variant.
    pub use_global_coordination_for_qvszp_basis_cn: bool,
    pub trace_charge_iterations: bool,
    pub include_first_order_charge: bool,
    pub include_first_order_onsite_charge: bool,
    pub include_first_order_offsite_charge: bool,
    /// Analysis gate for the atom-charge derivative of the first-order onsite
    /// switch.  The reference potential path may treat the switch scalar as a
    /// frozen factor during Fock construction; this option isolates that
    /// question without changing the default production path.
    pub include_first_order_onsite_switch_derivative: bool,
    /// Analysis gate for mapping only the first-order onsite potential through
    /// population sign while leaving second-order/effective Coulomb and other
    /// charge-coupled terms on the ordinary q-sign mapping.
    pub use_population_sign_for_first_order_onsite_potential_ao_mapping: bool,
    /// Analysis gate for mapping only the effective second-order Coulomb
    /// potential through population sign. This isolates the term that currently
    /// depolarizes water once it is enabled.
    pub use_population_sign_for_second_order_charge_potential_ao_mapping: bool,
    /// Analysis gate for removing all same-atom blocks from the effective
    /// second-order Coulomb shell matrix. Production keeps the full operator.
    pub exclude_second_order_same_atom_pairs: bool,
    /// Analysis gate for removing only i == j shell diagonal entries from the
    /// effective second-order Coulomb shell matrix. Production keeps them.
    pub exclude_second_order_diagonal_pairs: bool,
    /// Analysis gate for the legacy Rust first-order IPEA CN scaling,
    /// `sqrt(1 + CN) - 1`. The Reference onsite first-order path uses
    /// `sqrt(CN + 1e-12) - 1e-6`, so production keeps this disabled.
    pub include_first_order_ipea_legacy_cn_scaling: bool,
    /// Analysis gate for q-vSZP shells that have basis primitives but zero reference occupation.
    ///
    /// Keep the production active SCF/MO basis on the reference-aligned water path:
    /// the active population/MO space is O(s,p)+H(s)+H(s), i.e. 4 shells / 6 AO.
    /// The q-vSZP shell metadata still lists zero-reference polarization shells,
    /// but metadata presence does not make those shells part of the active
    /// eigenproblem.
    pub include_zero_reference_basis_shells: bool,
    pub first_order_switch: FirstOrderSwitchParameters,
    pub include_second_order_charge: bool,
    pub include_second_order_hubbard_cn_scaling: bool,
    /// Analysis gate for the AO mapping sign of charge shell potentials.
    ///
    /// Production uses the `q = q_ref - population` sign convention when
    /// mapping `dE/dq` shell potentials to the AO Fock.  The reference water SCC
    /// update is a large negative operator update, while the current Rust
    /// charge-potential update is positive. This option bypasses the q-sign flip
    /// so the sign hypothesis can be tested without changing production behavior.
    pub use_population_sign_for_charge_potential_ao_mapping: bool,
    /// Include the effective-Coulomb reference-shell branch.
    ///
    /// The reference implementation's `coulomb_charge_type` worker carries this
    /// reference vector alongside the live shell charges and gamma matrix. It
    /// does not close the full SCC-Fock residual by itself, but it is a real
    /// second-order charge term and should remain part of the production model.
    pub include_second_order_reference: bool,
    pub include_third_order_charge: bool,
    pub include_third_order_onsite_charge: bool,
    pub include_fourth_order_charge: bool,
    pub include_acp: bool,
    pub include_aes: bool,
    pub include_mfx: bool,
    /// Analysis gate for the MFX bond-order correction kernel.
    ///
    /// The reference exchange-Fock build contains several atom/shell/onsite
    /// Hadamard stages. This flag lets analysis runs isolate the BOCORR-like kernel
    /// without changing the production default.
    pub include_mfx_bocorr: bool,
    /// Conservative fallback gate for the legacy Rust MFX overlap scaling.
    ///
    /// The reference exchange-Fock build consumes the ordinary AO overlap first
    /// and applies exchange shell/atom scaling later through Hadamard-add stages.
    /// Therefore this pre-scaled overlap is not the final target implementation.
    /// It remains the production fallback while the exact post-contraction
    /// add-buffer algebra is still unmapped, because raw-overlap plus a final
    /// Fock-wide scale is not reference-equivalent and badly overbinds water.
    pub include_mfx_legacy_overlap_scaling: bool,
    /// Analysis gate for the crude final-Fock post scale.
    ///
    /// The exchange-Fock build stores the charge-exchange fraction scaling and
    /// applies it through a shell-pair Hadamard-add stage after the overlap
    /// contraction. Multiplying the already assembled final MFX Fock by a
    /// shell-pair scale is not equivalent to that add-buffer stage, which is not
    /// a final matrix multiplication.  Keep this branch analysis-only until the
    /// individual shell- and atom-pair Hadamard add source and target buffers
    /// are mapped.
    pub include_mfx_post_hadamard_scaling: bool,
    pub include_ofx: bool,
    pub include_d4: bool,
    /// Optional dispersion-model override. `None` (default) loads the
    /// D4-S-rev damping parameters from the parameter store when `include_d4`
    /// is set; `Some(DispersionSpec::D4SRev(bundle))` overrides the damping
    /// parameters with `bundle.parameters` (the bundle's reference data is
    /// still built from the store). DFT-D5 readiness: a D5 spec here selects
    /// the D5 model.
    pub dispersion: Option<DispersionSpec>,
    pub include_h0_anisotropy: bool,
    pub h0_anisotropy: Option<GeneratedH0AnisotropyInput>,
}

impl Default for GeneratedScfOptions {
    fn default() -> Self {
        let mut scf = ScfOptions::default();
        scf.max_cycles = 500;
        // Match the reference SCC convergence thresholds (xtb --gxtb reports
        // "energy convergence 1.0e-6 Eh" and "density convergence 2.0e-5 e").
        // A tighter density threshold caused spurious "did not converge" on
        // open-shell metallocenes whose spin density plateaus at ~1e-6 while
        // the energy is already stationary; the reference stops at 2e-5.
        scf.energy_tolerance = 1.0e-6;
        scf.density_tolerance = 2.0e-5;
        scf.residual_tolerance = 1.0e-5;
        scf.damping = 0.20;
        scf.adaptive_damping = false;
        scf.damping_min = 0.20;
        scf.damping_max = 0.20;
        scf.diis_start_cycle = 4;
        scf.diis_size = 7;
        scf.diis_reset_factor = 2.5;
        scf.level_shift = 0.0;
        Self {
            scf,
            electric_field: None,
            magnetic_field: None,
            solvation: None,
            initial_charges: None,
            initial_density: None,
            initial_spin_density: None,
            force_unrestricted: false,
            permit_unconverged_scf: false,
            settle_degenerate_shell: true,
            saddle_check: crate::response::saddle_reference::SaddleCheck::TransitionMetals,
            descend_saddle: false,
            nn_shifts: None,
            basis_qeff_override: None,
            h0_shell_coordination_override: None,
            initial_charge_derivatives: None,
            coordination_steepness: DEFAULT_COORDINATION_STEEPNESS,
            overlap_diagonal_shift: DEFAULT_OVERLAP_SHIFT,
            max_angular_momentum: MAX_SUPPORTED_ANGULAR_MOMENTUM,
            diatomic_scales: DiatomicChannelScales::default(),
            derivative_step: DEFAULT_DERIVATIVE_STEP,
            include_derivative_buffers: true,
            derivative_streaming: false,
            acp_projector_derivative_pieces: false,
            include_repulsion_scc_feedback: true,
            repulsion_scc_cutoff_bohr: 50.0,
            need_hessian: false,
            scc_max_cycles: 200,
            scc_charge_tolerance: 1.0e-5,
            scc_charge_damping: 0.5,
            use_scc_variable_mixer: false,
            kpoint_grid: None,
            reduce_kpoints_by_time_reversal: false,
            periodic_matrix_free_ewald: false,
            reduced_periodicity_stack_tolerance: crate::periodic::reduced::DEFAULT_STACK_TOLERANCE,
            iterate_qvszp_basis_charges: false,
            use_h0_scaled_qvszp_basis_response: false,
            use_mctc_erf_coordination_for_qvszp_basis_cn: true,
            qvszp_basis_cn_pair_cutoff: DEFAULT_QVSZP_BASIS_CN_PAIR_CUTOFF,
            use_global_coordination_for_qvszp_basis_cn: true,
            trace_charge_iterations: false,
            include_first_order_charge: true,
            include_first_order_onsite_charge: true,
            include_first_order_offsite_charge: false,
            include_first_order_onsite_switch_derivative: true,
            // First-order onsite potential AO mapping sign. The population-sign
            // variant was tested and REJECTED: it drives water's O charge to
            // -1.09 (reference -0.655), destroying the density even though the energy
            // coincidentally lands near 0. The q-sign mapping keeps O at -0.668
            // (reference -0.655), so it is correct. See [[eht-offdiag-covrad-fix]].
            use_population_sign_for_first_order_onsite_potential_ao_mapping: false,
            use_population_sign_for_second_order_charge_potential_ao_mapping: false,
            exclude_second_order_same_atom_pairs: false,
            exclude_second_order_diagonal_pairs: false,
            include_first_order_ipea_legacy_cn_scaling: false,
            include_zero_reference_basis_shells: false,
            first_order_switch: FirstOrderSwitchParameters::default(),
            include_second_order_charge: true,
            include_second_order_hubbard_cn_scaling: false,
            use_population_sign_for_charge_potential_ao_mapping: false,
            include_second_order_reference: true,
            include_third_order_charge: true,
            include_third_order_onsite_charge: false,
            include_fourth_order_charge: true,
            include_acp: true,
            include_aes: true,
            include_mfx: true,
            include_mfx_bocorr: true,
            // The reference exchange-Fock build feeds the plain AO overlap and
            // folds the offdiagonal-l / hardness weights into the exchange gamma
            // instead. Pre-scaling S by sqrt(cscale) (legacy path) crushed MFX
            // to ~1e-4 Eh.
            include_mfx_legacy_overlap_scaling: false,
            include_mfx_post_hadamard_scaling: false,
            include_ofx: true,
            include_d4: true,
            dispersion: None,
            include_h0_anisotropy: true,
            h0_anisotropy: None,
        }
    }
}

impl GeneratedScfOptions {
    /// The electronic temperature this run should use, in HARTREE.
    ///
    /// Forwards to [`crate::scf::ScfOptions::resolved_electronic_kt`], which
    /// owns the field. It lives on the inner `ScfOptions` rather than here
    /// because the filling sites are the low-level drivers, which only ever see
    /// that struct — putting a second copy at this level would leave them
    /// reading the environment while the caller believed it had set `etemp`.
    pub fn resolved_electronic_kt(&self) -> f64 {
        self.scf.resolved_electronic_kt()
    }

    /// The [`ReferenceClass`] the generated SCF WILL produce for `molecule`
    /// under these options — for the screens that must refuse BEFORE any
    /// SCF. It is the driver's own routing (`cycle_build`): a multiplicity
    /// above 1 runs unrestricted, and so does `force_unrestricted` on a
    /// multiplicity-1 molecule (whose odd electron count the SCF refuses, so
    /// a forced request never comes back restricted). After an SCF, read
    /// [`GeneratedScfState::reference_class`] instead.
    pub fn reference_class_for(&self, molecule: &Molecule) -> ReferenceClass {
        if molecule.spin_multiplicity() != 1 {
            ReferenceClass::Unrestricted { forced: false }
        } else if self.force_unrestricted {
            ReferenceClass::Unrestricted { forced: true }
        } else {
            ReferenceClass::Restricted
        }
    }
}

/// The CLASS of SCF reference a run produces — what a route that has an
/// engine for some references but not others must screen. The molecule's
/// multiplicity does not tell it: `force_unrestricted` runs the UHF loop on a
/// multiplicity-1 molecule (the broken-symmetry `M_s = 0` basin), and a guard
/// written as `spin_multiplicity() != 1` lets exactly that state through a
/// closed-shell-only route.
///
/// Routes ALLOW-LIST the classes they serve
/// (`matches!(class, ReferenceClass::Restricted)`) and refuse every other
/// one by [`ReferenceClass::label`], so a class added later (a restricted
/// open-shell reference, say) is refused by every such route until that
/// route is taught otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceClass {
    /// One closed-shell density, no spin densities.
    Restricted,
    /// Two spin densities. `forced` is the `force_unrestricted` `M_s = 0` loop
    /// on a multiplicity-1 molecule; otherwise the multiplicity is above 1.
    Unrestricted { forced: bool },
}

impl ReferenceClass {
    /// `true` for [`ReferenceClass::Restricted`] only.
    pub fn is_restricted(self) -> bool {
        matches!(self, Self::Restricted)
    }

    /// `true` for [`ReferenceClass::Unrestricted`] only (forced or not).
    /// With [`Self::is_restricted`] it spells a two-class allow-list without
    /// a pattern that covers every variant, so a class added later falls out
    /// of both.
    pub fn is_unrestricted(self) -> bool {
        matches!(self, Self::Unrestricted { .. })
    }

    /// The name a refusal prints.
    pub fn label(self) -> &'static str {
        match self {
            Self::Restricted => "restricted closed-shell",
            Self::Unrestricted { forced: false } => {
                "unrestricted open-shell (spin multiplicity above 1)"
            }
            Self::Unrestricted { forced: true } => {
                "unrestricted M_s = 0 (force_unrestricted on a multiplicity-1 molecule)"
            }
        }
    }
}

impl GeneratedScfState {
    /// The [`ReferenceClass`] of the CONVERGED state, read off what it
    /// carries — the two spin densities — and the options it ran with,
    /// never off the molecule's multiplicity.
    pub fn reference_class(&self) -> ReferenceClass {
        let state = &self.electronic_state;
        if state.alpha_density.is_some() && state.beta_density.is_some() {
            ReferenceClass::Unrestricted {
                forced: self.scc_options.force_unrestricted,
            }
        } else {
            ReferenceClass::Restricted
        }
    }
}

/// The coordination numbers a generated cycle was built with.
///
/// `values`/`derivatives` are the GENERAL g-xTB erf CN (the H0 self-energy CN
/// shift and the second-order hardness); `basis_*` are the q-vSZP basis CN,
/// which is a DIFFERENT count and is what `shell.response.dcoeff_dcn` is the
/// response to. Both are needed by any consumer that folds the coefficient
/// chain into a new derivative family.
#[derive(Clone, Debug, Default)]
pub struct CoordinationSnapshot {
    /// General g-xTB erf CN per atom.
    pub values: Vec<f64>,
    /// `dCN_A/dR_{κ,a}`, indexed `[A][κ][axis]`.
    pub derivatives: Vec<Vec<[f64; 3]>>,
    /// q-vSZP basis CN per atom.
    pub basis_values: Vec<f64>,
    /// `dCN^basis_A/dR_{κ,a}`, indexed `[A][κ][axis]`.
    pub basis_derivatives: Vec<Vec<[f64; 3]>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedChargeTraceFrame {
    pub evaluation: usize,
    pub shell_charges: Vec<f64>,
    pub atomic_charges: Vec<f64>,
    pub first_order_energy: f64,
    pub second_order_energy: f64,
    pub third_order_energy: f64,
    pub fourth_order_energy: f64,
}

#[derive(Clone, Debug)]
pub struct GeneratedScfState {
    /// The converged state, INCLUDING the `3N` derivative-buffer families.
    ///
    /// design §12 (response caching and streaming (iv)): this struct used to publish a second, byte-identical
    /// `overlap_derivatives: Vec<Matrix>` alongside
    /// `electronic_state.overlap_derivatives`. Nothing outside one unit test
    /// ever read it — `ResponseContext::overlap_derivative`, the DFPT/phonon
    /// callers and the Hessian rows all go through `electronic_state` — so it
    /// was a whole `3N·nao²` family (23 MiB at 63 atoms / nao 126, 1.59 GiB at
    /// 255 atoms / nao 510) of pure duplication, plus the memcpy that filled
    /// it. Read `electronic_state.overlap_derivatives`.
    pub electronic_state: ElectronicState,
    /// Snapshot of the converged-basis SCC potential builder, so diagnostics can
    /// re-evaluate the nonlinear (SCC + ACP) Fock at an externally supplied
    /// density (e.g. the reference implementation's converged `p_conv`).
    pub scc_potential: GeneratedSccPotential,
    pub scf: ScfResult,
    pub unrestricted_scf: Option<UnrestrictedScfResult>,
    pub overlap: Matrix,
    pub scaled_overlap: Matrix,
    pub h0: Matrix,
    pub ao_count: usize,
    pub shell_count: usize,
    pub shell_charges: Vec<f64>,
    pub atomic_charges: Vec<f64>,
    pub basis_qeff: Vec<f64>,
    pub basis_q_input: Vec<f64>,
    pub basis_cn_input: Vec<f64>,
    pub charge_trace: Vec<GeneratedChargeTraceFrame>,
    pub shell_atoms: Vec<usize>,
    pub reference_shell_populations: Vec<f64>,
    pub first_order_mu: Option<Vec<f64>>,
    pub scc_cycles: usize,
    pub scc_converged: bool,
    /// Per-k band energies, occupations and Fermi level of the converged Fock —
    /// `Some` only for a k-point run. They used to be computed by the final
    /// `kpoint_density_step` and DROPPED at the call site, which left the k
    /// identity of every eigenvalue unrecoverable, since
    /// `ScfResult::orbital_energies` is the flattened and sorted list.
    ///
    /// For an unrestricted state these are the ALPHA channel's, filled at one
    /// electron per orbital; the beta channel's are [`Self::kpoint_bands_beta`].
    pub kpoint_bands: Option<crate::integrals::KscfBands>,
    /// The beta channel of an unrestricted k-point run, with its own Fermi
    /// level: `N_α` and `N_β` are conserved separately. `None` on every other
    /// state.
    pub kpoint_bands_beta: Option<crate::integrals::KscfBands>,
    /// The two COORDINATION NUMBER families the cycle was built with, and
    /// their Cartesian derivatives.
    ///
    /// Carried on the state, not recomputed by consumers: they are inputs to
    /// every derivative family that folds the q-vSZP coefficient response
    /// (`integrals::response_scalar_dcn`), and a consumer that rebuilt them
    /// from the molecule would be free to pick a different CN variant than the
    /// one the density was converged under. The finite-`B` geometry gradient
    /// reads them for exactly that reason.
    pub coordination: CoordinationSnapshot,
    /// The options the cycle ACTUALLY ran with.
    ///
    /// Not the caller's: `generate_qvszp_scf_state` derives
    /// `initial_charge_derivatives` (the analytic EEQ-BC input-charge response)
    /// internally when the caller did not supply one, and that array is what
    /// drives the q-vSZP coefficient chain in EVERY derivative family
    /// (`integrals::response_scalar_dq`). A consumer that re-entered a
    /// derivative family with the caller's options would silently omit that
    /// channel — measured on water as an 8.7e-2 discrepancy in the AES
    /// atomic-multipole derivative blocks, which is how this field came to
    /// exist.
    pub scc_options: GeneratedScfOptions,
    /// The finite-`B` self-consistent state, when
    /// [`GeneratedScfOptions::magnetic_field`] asked for one.
    ///
    /// It carries its own energy breakdown — including
    /// `MagneticFieldBreakdown::magnetic`, the FIELD'S CONTRIBUTION
    /// `E(B) − E(0)` — its own `converged` / `residual` / `warnings`
    /// (design §2.2), the asserted Hermiticity defect and the Full-minus-Peierls
    /// diagnostic. `None` on every run that did not ask for a field, which is
    /// every existing path.
    pub magnetic_field: Option<crate::magnetic::MagneticFieldScf>,
    /// The π-orientation step's report, when it ran on this state
    /// ([`crate::response::pi_orientation`]: a nearly linear open-shell
    /// molecule put on the lower of its two symmetric orientations by
    /// [`crate::GxtbCalculator::generate_scf_state`]). `None` on every other
    /// state.
    pub pi_orientation: Option<crate::response::pi_orientation::PiOrientation>,
    /// What [`crate::response::degenerate_shell::settle_degenerate_shell`]
    /// did, when the state broke a discrete symmetry of its geometry on a
    /// degenerate shell. `None` on every other state.
    pub degenerate_shell: Option<crate::response::degenerate_shell::DegenerateShellSettling>,
    /// What [`crate::response::saddle_reference::settle_saddle_reference`]
    /// did, when a periodic Gamma reference was a saddle of its energy or its
    /// stability could not be measured. `None` on every other state.
    pub saddle_reference: Option<crate::response::saddle_reference::SaddleSettling>,
}

#[derive(Clone, Debug)]
pub(crate) struct ShellBasis {
    pub(crate) atom_index: usize,
    pub(crate) atomic_number: u8,
    pub(crate) shell0: usize,
    pub(crate) angular_momentum: usize,
    pub(crate) center: [f64; 3],
    pub(crate) exponents: Vec<f64>,
    pub(crate) coefficients: Vec<f64>,
    pub(crate) response: QvszpCoefficientResponse,
    /// q-vSZP coefficient SECOND derivatives w.r.t. the drivers `(q, CN)`, for
    /// the analytic overlap Hessian (Phase 5 PC/CC). Built only when
    /// `GeneratedScfOptions::need_hessian` is set; `None` on the hot gradient path.
    // Read by the PC/CC overlap-Hessian channels and the analytic ACP / AES
    // moment / H0-anisotropy assemblers, all of which have landed.
    pub(crate) second_response: Option<crate::formula::qvszp::QvszpCoefficientSecondResponse>,
    /// H0-specific q-vSZP primitives: the raw exponents scaled by
    /// `ps_h0_qvszp_exp_scal(Z, shell)`. The EHT (scaled) overlap contracts
    /// these instead of the raw basis.
    pub(crate) h0_exponents: Vec<f64>,
    /// H0-specific dynamic contraction built with the `pa_h0_qvszp_*_scal`
    /// charge-response factors and the H0-exponent metric.
    pub(crate) h0_response: QvszpCoefficientResponse,
    /// H0-basis coefficient second derivatives (scaled path); see `second_response`.
    pub(crate) h0_second_response: Option<crate::formula::qvszp::QvszpCoefficientSecondResponse>,
    pub(crate) ao_offset: usize,
    pub(crate) ao_count: usize,
    pub(crate) h0_shell: EhtShell,
    pub(crate) shell_level_derivative_factor: f64,
    pub(crate) reference_occupation: f64,
    /// Per-element diatomic kdiat for the three interaction channels
    /// [sigma, pi, delta]. SI Eq. 31 scales each diatomic-frame component by the
    /// harmonic mean of BOTH elements' kdiat for THAT channel.
    pub(crate) diatomic_channels: [f64; 3],
}

pub(crate) struct GeneratedCycleData {
    pub(crate) electronic_state: ElectronicState,
    pub(crate) scf: ScfResult,
    pub(crate) unrestricted_scf: Option<UnrestrictedScfResult>,
    pub(crate) overlap: Matrix,
    pub(crate) scaled_overlap: Matrix,
    pub(crate) h0: Matrix,
    pub(crate) ao_count: usize,
    pub(crate) shell_count: usize,
    pub(crate) shell_charges: Vec<f64>,
    pub(crate) atomic_charges: Vec<f64>,
    pub(crate) basis_qeff: Vec<f64>,
    pub(crate) basis_q_input: Vec<f64>,
    pub(crate) basis_cn_input: Vec<f64>,
    pub(crate) charge_trace: Vec<GeneratedChargeTraceFrame>,
    pub(crate) shell_atoms: Vec<usize>,
    pub(crate) reference_shell_populations: Vec<f64>,
    pub(crate) first_order_mu: Option<Vec<f64>>,
    pub(crate) scc_potential: GeneratedSccPotential,
    pub(crate) kpoint_bands: Option<crate::integrals::KscfBands>,
    pub(crate) kpoint_bands_beta: Option<crate::integrals::KscfBands>,
    pub(crate) coordination: CoordinationSnapshot,
    pub(crate) scc_options: GeneratedScfOptions,
}

impl GeneratedCycleData {
    pub(crate) fn into_state(self, scc_cycles: usize, scc_converged: bool) -> GeneratedScfState {
        GeneratedScfState {
            electronic_state: self.electronic_state,
            scf: self.scf,
            unrestricted_scf: self.unrestricted_scf,
            overlap: self.overlap,
            scaled_overlap: self.scaled_overlap,
            h0: self.h0,
            ao_count: self.ao_count,
            shell_count: self.shell_count,
            shell_charges: self.shell_charges,
            atomic_charges: self.atomic_charges,
            basis_qeff: self.basis_qeff,
            basis_q_input: self.basis_q_input,
            basis_cn_input: self.basis_cn_input,
            charge_trace: self.charge_trace,
            shell_atoms: self.shell_atoms,
            reference_shell_populations: self.reference_shell_populations,
            first_order_mu: self.first_order_mu,
            scc_potential: self.scc_potential,
            scc_cycles,
            scc_converged,
            kpoint_bands: self.kpoint_bands,
            kpoint_bands_beta: self.kpoint_bands_beta,
            coordination: self.coordination,
            scc_options: self.scc_options,
            // Filled by `integrals::attach_magnetic_field` after the state is
            // assembled: the finite-`B` Hamiltonian is built ON the converged
            // zero-field state, so it cannot exist before this point.
            magnetic_field: None,
            // Filled by `GxtbCalculator::generate_scf_state` after the SCF.
            pi_orientation: None,
            degenerate_shell: None,
            saddle_reference: None,
        }
    }
}

impl GeneratedScfOptions {
    /// A borrowed view of the NN shifts, or the inert one.
    ///
    /// Every parameter-lookup site that can be shifted goes through a view
    /// built from this, so "is a model installed" is answered in exactly one
    /// place. A site that builds its view from `ParameterStore::gxtb()` instead
    /// silently reads baseline parameters — which is why the NN injection
    /// coverage test enumerates them.
    pub fn nn_shift_view(&self) -> crate::nn::ShiftView<'_> {
        match self.nn_shifts.as_deref() {
            Some(shifts) => crate::nn::ShiftView::new(shifts),
            None => crate::nn::ShiftView::none(),
        }
    }

    /// How the installed NN shifts move with the structure, when they follow it
    /// ([`crate::nn::NnParameterShifts::following`]).
    pub(crate) fn nn_path(&self) -> Option<&std::sync::Arc<crate::nn::NnPath>> {
        self.nn_shifts.as_ref().and_then(|shifts| shifts.path())
    }

    /// Refuse NN shifts that follow the structure in a geometry derivative
    /// that would leave their motion out: `what` names it.
    pub(crate) fn refuse_moving_shifts(&self, what: &str) -> crate::error::Result<()> {
        crate::nn::path::refuse_moving(self.nn_shifts.as_deref(), what)
    }
}
