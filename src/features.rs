// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Feature registry — the single source of truth for the THREE-SURFACE wiring
//! policy (design §11c (the surface-wiring backlog)).
//!
//! The policy: a feature is *done* only when it is reachable from
//!
//! 1. the **Rust library API** (a `pub fn` / result type with rustdoc; the CLI
//!    is a thin wrapper over it, so the decision logic — thresholds, withheld
//!    terms, quality warnings — lives in the library's `…Report` types and is
//!    handed identically to every surface),
//! 2. the **Python native module** (`src/python.rs`, a `#[pyfunction]`), and
//! 3. the **ASE calculator** (`python/gxtb_rs/gxtb_ase.py`: an ASE standard
//!    property name in `implemented_properties` where one exists, otherwise a
//!    `get_<feature>()` method).
//!
//! This module makes that machine-checkable rather than a review convention.
//! [`feature_registry`] lists every implemented feature with its entry point on
//! each surface; the `#[cfg(test)]` suite below reads `src/python.rs` and
//! `python/gxtb_rs/gxtb_ase.py` as compiled-in TEXT (the same technique as
//! `src/integrals/registry.rs`) and asserts that every declared name actually
//! exists there. A feature that regressed to CLI-only therefore fails
//! `cargo test`, not a code review.
//!
//! **Nothing is silently CLI-only.** A feature that cannot be wired in a given
//! delivery is registered with [`WiringStatus::NotWired`] and a concrete
//! reason; the test prints the count and the reasons, and design §11c makes zero
//! `NotWired` the final acceptance condition.
//!
//! ## Reading `python_name` / `ase_name`
//!
//! - `python_name = Some("f")` — `gxtb_rs.f(...)` exists in `src/python.rs`.
//!   Several feature rows may name the SAME function when the feature is a
//!   keyword of a general entry point (`efield` rides on `calculate`).
//! - `ase_name = Some("x")` — `x` is either an ASE property in
//!   `GxTB.implemented_properties` (reached through `atoms.get_x()` /
//!   `calc.get_property("x")`) or a `def x(...)` method on `GxTB`.
//! - `ase_name = None` with [`WiringStatus::Wired`] — the feature is a *model
//!   or SCF option* rather than an observable, and ASE reaches it through a
//!   `GxTB(...)` CONSTRUCTOR KEYWORD of the same name as `id`
//!   (`GxTB(efield=…)`, `GxTB(solvent=…)`, `GxTB(nn_model=…)`). There is no
//!   method or property to name, so inventing one would be worse than saying
//!   so; [`constructor_option_features`] lists them and a dedicated test
//!   checks each really is an `__init__` keyword.

/// The ordered diagnostic log every `…Report` result type carries.
///
/// This is the mechanism behind the §11c rule that the three surfaces receive
/// the SAME diagnostics. A report builder pushes through [`ReportLog::say`]
/// and [`ReportLog::warn`]; the CLI prints [`ReportLog::messages`] verbatim
/// (so its text is exactly what it always was), while Python and ASE read the
/// structured values plus [`ReportLog::warnings`]. Because `warn` writes to
/// BOTH lists, a warning cannot exist on one surface and not the other — the
/// drift that made `--phonons-band`'s withheld-LO–TO decision invisible to
/// every non-CLI caller.
#[derive(Clone, Debug, Default)]
pub struct ReportLog {
    messages: Vec<String>,
    warnings: Vec<String>,
}

impl ReportLog {
    /// An empty log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an informational line.
    pub fn say(&mut self, line: impl Into<String>) {
        self.messages.push(line.into());
    }

    /// Record a line that crossed a threshold: it lands in BOTH lists.
    pub fn warn(&mut self, line: impl Into<String>) {
        let line = line.into();
        self.warnings.push(line.clone());
        self.messages.push(line);
    }

    /// Every recorded line, in order — what the CLI prints.
    pub fn messages(&self) -> &[String] {
        &self.messages
    }

    /// The warning subset, in order.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Consume the log into `(messages, warnings)` for a result type's fields.
    pub fn into_parts(self) -> (Vec<String>, Vec<String>) {
        (self.messages, self.warnings)
    }
}

/// Whether a feature has reached all three surfaces (design §11c DoD).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WiringStatus {
    /// Reachable from the Rust API, the Python native module and ASE.
    Wired,
    /// Not (yet) reachable from every surface. The reason is CONCRETE and
    /// says what is missing and why — a placeholder such as "TODO" defeats
    /// the purpose of registering it.
    NotWired {
        /// Why the feature is not on all three surfaces yet.
        reason: &'static str,
    },
}

impl WiringStatus {
    /// `true` for [`WiringStatus::Wired`].
    pub fn is_wired(&self) -> bool {
        matches!(self, WiringStatus::Wired)
    }
}

/// One feature and its entry point on each of the three surfaces.
#[derive(Clone, Copy, Debug)]
pub struct FeatureSpec {
    /// Stable identifier. Kebab-case, matching the CLI flag where one exists
    /// (`beta` for `--beta`, `phonons-band` for `--phonons-band`) — EXCEPT for
    /// the constructor-option rows, whose id must equal the Python/ASE keyword
    /// verbatim (`nn_model`, not `nn-model`) because
    /// [`constructor_option_features`] looks it up in the `GxTB.__init__`
    /// signature.
    pub id: &'static str,
    /// The Rust library entry point — a path a caller can type. This is the
    /// surface the other two wrap; if it names a `report` function, that
    /// function returns the `…Report` carrying the diagnostics and warnings.
    pub rust_entry: &'static str,
    /// The `#[pyfunction]` in `src/python.rs` (`gxtb_rs.<name>`), or `None`.
    pub python_name: Option<&'static str>,
    /// The ASE property or `GxTB` method in `python/gxtb_rs/gxtb_ase.py`, or
    /// `None` for constructor-keyword options (see the module docs).
    pub ase_name: Option<&'static str>,
    /// Three-surface status.
    pub status: WiringStatus,
}

/// Every implemented feature, with its Rust / Python / ASE entry points.
///
/// Ordered by theme (single point → derivatives → spectroscopy → periodic
/// response → output/model options) rather than alphabetically, so a reader
/// can see which families are complete.
pub fn feature_registry() -> &'static [FeatureSpec] {
    const WIRED: WiringStatus = WiringStatus::Wired;
    &[
        // ---- single point -------------------------------------------------
        FeatureSpec {
            id: "energy",
            rust_entry: "calculator::GxtbCalculator::calculate",
            python_name: Some("calculate"),
            ase_name: Some("energy"),
            status: WIRED,
        },
        FeatureSpec {
            id: "free-energy",
            rust_entry: "calculator::EnergyBreakdown::free_energy",
            python_name: Some("calculate"),
            ase_name: Some("free_energy"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gradient",
            rust_entry: "calculator::GxtbCalculator::calculate",
            python_name: Some("calculate"),
            ase_name: Some("forces"),
            status: WIRED,
        },
        FeatureSpec {
            id: "charges",
            rust_entry: "scf::mulliken_atomic_charges",
            python_name: Some("calculate"),
            ase_name: Some("charges"),
            status: WIRED,
        },
        FeatureSpec {
            id: "dipole",
            rust_entry: "calculator::CalculationResult::dipole",
            python_name: Some("calculate"),
            ase_name: Some("dipole"),
            status: WIRED,
        },
        FeatureSpec {
            id: "orbitals",
            // NOT `ElectronicState::orbital_analysis`: that method fills an
            // AUFBAU occupation column whatever the electronic temperature, so
            // on a Fermi-smeared run it describes a different density than the
            // one the SCF converged (the electron count still matches to
            // ~1e-14, which is why no count check caught it). Every surface —
            // the CLI, `gxtb_rs.calculate(orbitals=True)` and ASE's
            // `get_orbitals` — now goes through the REPORT route, which refills
            // at the run's own kt and judges the column against the run's own
            // SCF density tolerance.
            rust_entry: "output::orbitals::orbital_report_for_run",
            python_name: Some("calculate"),
            ase_name: Some("get_orbitals"),
            status: WIRED,
        },
        FeatureSpec {
            id: "periodic-energy",
            rust_entry: "calculator::GxtbCalculator::calculate",
            python_name: Some("periodic_calculate"),
            ase_name: Some("energy"),
            status: WIRED,
        },
        FeatureSpec {
            id: "stress",
            rust_entry: "calculator::periodic_stress",
            python_name: Some("periodic_calculate"),
            ase_name: Some("stress"),
            status: WIRED,
        },
        FeatureSpec {
            // Per-axis periodicity: `pbc="T T F"` slabs and `T F F` chains.
            // The mask is carried by the `Lattice` (this constructor), read
            // by every real-space image enumeration, and the 3D-Ewald stack
            // it leaves is gated post-SCF (`periodic::reduced`). CLI `--pbc`
            // / extended-XYZ `pbc=`, `periodic_calculate(pbc=)`, and ASE's own
            // `atoms.pbc` on the `energy`/`forces`/`stress` batch.
            id: "periodicity-mask",
            rust_entry: "periodic::Lattice::with_periodicity",
            python_name: Some("periodic_calculate"),
            ase_name: Some("energy"),
            status: WIRED,
        },
        // ---- second derivatives -------------------------------------------
        FeatureSpec {
            id: "hessian",
            // The VERDICT-DROPPING wrapper, deliberately: `rust_entry` names
            // "the surface the other two wrap", and the CLI still reaches the
            // matrix through `hessian::harmonic_analysis`, which wraps this
            // one. `gxtb_rs.hessian` keeps its bare-array RETURN but has, as
            //, moved to the report route internally (it merges
            // `report.warnings` with the sink lines, which is the only way the
            // NUMERICAL engine's verdict — emitted on rayon workers — reaches
            // Python at all); `GxTB.get_hessian()` goes through
            // `gxtb_rs.hessian_report`. Those two surfaces are the
            // `hessian-report` row below, which names
            // `hessian::analytic_hessian_report`. This row stays on the
            // bare-`Matrix` wrapper because that is still what the CLI's
            // `--hessian` and `anharmonic`/`raman`/`phonon` consume, and
            // pointing it elsewhere would make the registry claim a wiring
            // that does not exist. Checked twice.
            rust_entry: "hessian::analytic_hessian",
            python_name: Some("hessian"),
            ase_name: Some("get_hessian"),
            status: WIRED,
        },
        FeatureSpec {
            id: "frequencies",
            rust_entry: "hessian::harmonic_analysis",
            python_name: Some("frequencies"),
            ase_name: Some("get_frequencies"),
            status: WIRED,
        },
        // The REPORTED siblings of the two rows above. `hessian`
        // and `frequencies` return bare arrays on every surface — published
        // API, unchanged — and a bare array has nowhere to put design §2.2's
        // verdict. These rows are the same computation returning a DICT, so
        // `converged` / `max_residual` / `warnings` / `antisymmetry` /
        // `provenance` travel with the numbers. They are separate rows rather
        // than a keyword because the RETURN TYPE differs, and the ASE getters
        // `get_hessian` / `get_frequencies` now route through them internally
        // (which is what makes `calc.converged` correct after a Hessian: the
        // calculator's `_record` only reads dicts, so the array-returning
        // native call left the flag stale).
        FeatureSpec {
            id: "hessian-report",
            rust_entry: "hessian::analytic_hessian_report",
            python_name: Some("hessian_report"),
            ase_name: Some("get_hessian_report"),
            status: WIRED,
        },
        FeatureSpec {
            id: "periodic-hessian",
            rust_entry: "hessian::analytic_hessian",
            python_name: Some("hessian_report"),
            ase_name: Some("get_hessian_report"),
            status: WIRED,
        },
        FeatureSpec {
            id: "frequencies-report",
            rust_entry: "hessian::harmonic_analysis_report",
            python_name: Some("frequencies_report"),
            ase_name: Some("get_frequencies_report"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ir-raman",
            rust_entry: "vibrational::vibrational_analysis",
            python_name: Some("vibrational_spectra"),
            ase_name: Some("get_vibrational_spectra"),
            status: WIRED,
        },
        FeatureSpec {
            id: "polarizability",
            rust_entry: "response::static_polarizability",
            python_name: Some("polarizability"),
            ase_name: Some("polarizability"),
            status: WIRED,
        },
        // ---- excited states -----------------------------------------------
        FeatureSpec {
            id: "excitations",
            rust_entry: "response::excitations",
            python_name: Some("excitations"),
            ase_name: Some("get_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "td-state-gradient",
            rust_entry: "response::excited_state_gradient",
            python_name: Some("excitations"),
            ase_name: Some("get_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "td-hessian",
            rust_entry: "response::excited_hessian::excited_state_hessian",
            python_name: Some("excitations"),
            ase_name: Some("get_excitations"),
            status: WIRED,
        },
        // MRSF-g-xTB (theory §31): the ROKS reference with its analytic
        // gradient, the MRSF-TDA states, and the analytic state gradient and
        // Hessian.
        FeatureSpec {
            id: "roks",
            rust_entry: "integrals::restricted_open_shell_gradient",
            python_name: Some("roks"),
            ase_name: Some("get_roks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "roks-hessian",
            rust_entry: "response::mrsf::hessian::restricted_open_shell_hessian",
            python_name: Some("roks"),
            ase_name: Some("get_roks"),
            status: WIRED,
        },
        // The Born–von Kármán torus of a k mesh, with stress and Hessian.
        FeatureSpec {
            id: "periodic-roks",
            rust_entry: "integrals::periodic_roks",
            python_name: Some("roks"),
            ase_name: Some("get_roks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gks",
            rust_entry: "spin::generalized_ks::molecular_gks",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gks-gradient",
            rust_entry: "spin::generalized_ks::molecular_gks",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gks-hessian",
            rust_entry: "spin::generalized_ks::molecular_gks_hessian",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gks-spin-weights",
            rust_entry: "spin::generalized_ks::MolecularGksResult::spin_weights",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        // Explicit on-site SOC, exercised with finite-temperature HCl.
        FeatureSpec {
            id: "gks-soc",
            rust_entry: "spin::generalized_ks::molecular_gks_with_soc",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        // Primitive-cell energy and complex Bloch bands on a hydrogen chain.
        FeatureSpec {
            id: "periodic-gks",
            rust_entry: "spin::generalized_ks::periodic_gks",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gks-stress",
            rust_entry: "spin::generalized_ks::periodic_gks_with_stress",
            python_name: Some("gks"),
            ase_name: Some("get_gks"),
            status: WIRED,
        },
        FeatureSpec {
            id: "periodic-gks-orbital-magnetization",
            rust_entry: "spin::generalized_ks::periodic_gks_orbital_magnetization",
            python_name: Some("gks_orbital_magnetization"),
            ase_name: Some("get_gks_orbital_magnetization"),
            status: WIRED,
        },
        FeatureSpec {
            id: "mrsf",
            rust_entry: "response::mrsf::tda::mrsf_states",
            python_name: Some("mrsf"),
            ase_name: Some("get_mrsf"),
            status: WIRED,
        },
        FeatureSpec {
            id: "mrsf-state",
            rust_entry: "response::mrsf::gradient::mrsf_gradient",
            python_name: Some("mrsf"),
            ase_name: Some("get_mrsf"),
            status: WIRED,
        },
        FeatureSpec {
            id: "mrsf-hessian",
            rust_entry: "response::mrsf::hessian::mrsf_hessian",
            python_name: Some("mrsf"),
            ase_name: Some("get_mrsf"),
            status: WIRED,
        },
        FeatureSpec {
            id: "td-ecd",
            rust_entry: "magnetic::ecd::td_ecd",
            python_name: Some("td_ecd"),
            ase_name: Some("get_td_ecd"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ecd-spectrum",
            rust_entry: "magnetic::cd_spectrum::broaden_ecd",
            python_name: Some("ecd_spectrum"),
            ase_name: Some("get_ecd_spectrum"),
            status: WIRED,
        },
        FeatureSpec {
            id: "nmr-spectrum",
            rust_entry: "magnetic::nmr_spectrum::broaden_nmr",
            python_name: Some("nmr_spectrum"),
            ase_name: Some("get_nmr_spectrum"),
            status: WIRED,
        },
        FeatureSpec {
            id: "vcd",
            rust_entry: "magnetic::vcd::vibrational_circular_dichroism",
            python_name: Some("vcd"),
            ase_name: Some("get_vcd"),
            status: WIRED,
        },
        // ---- higher-order molecular response -------------------------------
        FeatureSpec {
            id: "beta",
            rust_entry: "response::static_hyperpolarizability",
            python_name: Some("hyperpolarizability"),
            ase_name: Some("get_hyperpolarizability"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gamma",
            rust_entry: "response::dynamic_hyperpolarizability::dynamic_second_hyperpolarizability",
            python_name: Some("second_hyperpolarizability"),
            ase_name: Some("get_second_hyperpolarizability"),
            status: WIRED,
        },
        FeatureSpec {
            id: "anharm",
            rust_entry: "anharmonic::anharmonic_report",
            python_name: Some("anharmonic"),
            ase_name: Some("get_anharmonic"),
            status: WIRED,
        },
        FeatureSpec {
            id: "response-save",
            rust_entry: "response::derivatives::response_derivatives",
            python_name: Some("response_derivatives"),
            ase_name: Some("get_response_derivatives"),
            status: WIRED,
        },
        FeatureSpec {
            id: "hyperfine",
            rust_entry: "magnetic::hyperfine_couplings",
            python_name: Some("hyperfine"),
            ase_name: Some("get_hyperfine"),
            status: WIRED,
        },
        FeatureSpec {
            // `alpha(omega)`, the PAIRED CPSCF route (design §10 (dynamic polarizability)). A row of
            // its own rather than a keyword of `polarizability`, because the
            // result type is different (one entry per frequency, each carrying
            // `lowest_excitation` and its own solve report) and the refusals
            // are different (a frequency at or above `omega_1`, and the
            // near-resonance window). At `omega = 0` it reduces to the static
            // solve operation for operation, which the parity tests assert with
            // `==` on both surfaces.
            id: "dynamic-polarizability",
            rust_entry: "response::dynamic_polarizability::dynamic_polarizability",
            python_name: Some("dynamic_polarizability"),
            ase_name: Some("get_dynamic_polarizability"),
            status: WIRED,
        },
        FeatureSpec {
            // The same response at every frequency from one Krylov space.
            id: "lanczos-spectrum",
            rust_entry: "response::lanczos_spectrum::lanczos_spectrum",
            python_name: Some("lanczos_spectrum"),
            ase_name: Some("get_lanczos_spectrum"),
            status: WIRED,
        },
        // ---- design §9 spin response ------------------------------------------
        FeatureSpec {
            // `chi_spin(A,A') = d m_A / d h_A'`, shell-resolved, with the
            // atom-resolved contraction beside it. The row names the DEFAULT
            // entry point; `local_spin_susceptibility_with_config` is the same
            // function with explicit solver controls and is what the
            // artificial-non-convergence gate drives.
            id: "spin-susceptibility",
            rust_entry: "spin::collinear::local_spin_susceptibility",
            python_name: Some("spin_susceptibility"),
            ase_name: Some("get_spin_susceptibility"),
            status: WIRED,
        },
        FeatureSpec {
            // Spin-orbit coupling IN the spinor Fock (spin-orbit coupling in the spinor Fock, design §8.7 /
            // §9.3): H_SO = Σ ζ(Z, l) L·S on the AO ⊗ spin basis, carried by
            // the spinor SCF as a constant operator; the spin-orbit energy is
            // the difference of two spinor SCFs on one code path. ζ is a
            // REQUIRED input (a table with a provenance, or the unscreened
            // hydrogenic model by name); a missing element refuses per
            // element. Gated on the production SCF: a full shell is inert
            // and its levels obey the Landé rule, the energy of a real
            // reference is second order in ζ, ζ ≡ 0 is the zero-field spinor
            // SCF bit for bit, a rigid rotation leaves E(ζ) invariant.
            id: "spin-orbit",
            rust_entry: "spin::spin_orbit_scf::spin_orbit_scf",
            python_name: Some("spin_orbit"),
            ase_name: Some("get_spin_orbit"),
            status: WIRED,
        },
        FeatureSpec {
            // the g-tensor: the coupled orbital-Zeeman / spin-orbit
            // cross term, one contraction of the per-spin London first-order
            // density with Im(zeta L/2). Gated on NH against the finite-B
            // derivative of <H_SO>, the Sigma-state selection rule, rotation
            // covariance and translation invariance.
            id: "g-tensor",
            rust_entry: "spin::g_tensor::g_tensor",
            python_name: Some("g_tensor"),
            ase_name: Some("get_g_tensor"),
            status: WIRED,
        },
        FeatureSpec {
            // the magnetoelectric response: the linear magnetoelectric response
            // alpha^ME_ab,k = -E^(F_a, B_b, lambda_k) of a collinear open
            // shell, first order in zeta -- the per-spin MIXED magnetic x
            // electric second-order density of the open-shell Cotton-Mouton
            // assembly (open-shell Cotton-Mouton) contracted with Im(zeta L/2). Gated on the water
            // cation against the electric-field derivative of the g-tensor
            // contraction, on O2 (structural zero), linearity and covariance.
            id: "magnetoelectric",
            rust_entry: "spin::magnetoelectric::magnetoelectric_response",
            python_name: Some("magnetoelectric"),
            ase_name: Some("get_magnetoelectric"),
            status: WIRED,
        },
        FeatureSpec {
            // the magneto-optical response: the magneto-optical (Faraday / Kerr) response, the
            // a<->b-odd part of d alpha(omega)/d lambda on a collinear open
            // shell -- the antisymmetric DC second-order density of the two
            // fields at -omega/+omega (bilinear in Z and the odd half
            // D = omega Delta^-1 Z of the Casida response) contracted with
            // Im(zeta L/2). Structurally gated (zero at omega = 0, odd in
            // a<->b, zero on a closed shell, linear in zeta, covariant, the
            // O(omega) law); oracle-gated by the spinor dynamic polarizability (the zeta-difference of
            // the spinor state's antisymmetric alpha(omega)).
            id: "magneto-optical",
            rust_entry: "spin::magneto_optical::magneto_optical_response",
            python_name: Some("magneto_optical"),
            ase_name: Some("get_magneto_optical"),
            status: WIRED,
        },
        FeatureSpec {
            // the spinor dynamic polarizability (theory 32): the dynamic polarizability of the
            // spin-orbit SPINOR state -- the spinor SCF of the TD-convention
            // functional E[Pi_s P] + H_SO, then the linear response of its 2N
            // spinors (complex X, Y; MINRES on the Hermitian, on a magnetized
            // state indefinite, Lambda - omega Delta_m; an inertia certificate
            // in place of the lowest-root test). Its antisymmetric part is the
            // Faraday / Kerr tensor at finite zeta, and its zeta-difference is
            // the oracle of the magneto-optical response.
            id: "spinor-polarizability",
            rust_entry: "response::spinor_polarizability::spin_orbit_dynamic_polarizability",
            python_name: Some("spinor_dynamic_polarizability"),
            ase_name: Some("get_spinor_dynamic_polarizability"),
            status: WIRED,
        },
        FeatureSpec {
            // broken-symmetry exchange coupling (theory 28): the broken-symmetry exchange coupling J
            // between two spin sites, H = -2 J S_A.S_B -- the HIGH-SPIN and
            // the flipped BROKEN-SYMMETRY unrestricted determinants at one
            // geometry, the Yamaguchi mapping (headline) beside Noodleman and
            // Bencini, the site spin populations verifying the flip. Gated on
            // H...H (localized limit, decay), H2 (the collapse identity against
            // an independent restricted singlet), site-swap invariance and the
            // typed refusals; molecules only (periodic broken-symmetry exchange refuses a cell).
            id: "broken-symmetry-exchange",
            rust_entry: "spin::broken_symmetry::broken_symmetry_exchange",
            python_name: Some("broken_symmetry_exchange"),
            ase_name: Some("get_broken_symmetry_exchange"),
            status: WIRED,
        },
        FeatureSpec {
            // optical activity: the optical-activity tensor G'(omega) from the paired
            // Casida response, cross-gated against the complete sum over
            // states; length gauge about an explicit origin for restricted
            // and collinear UHF molecules. The electric-
            // dipole-quadrupole tensor A(omega) rides with it; ROA intensities
            // are the `roa` row.
            id: "optical-activity",
            rust_entry: "magnetic::optical_activity::optical_activity",
            python_name: Some("optical_activity"),
            ase_name: Some("get_optical_activity"),
            status: WIRED,
        },
        FeatureSpec {
            // Raman optical activity (theory 27): Raman optical activity -- dalpha/dR,
            // dG'/dR and dA/dR at the laser frequency from the (R, F(omega))
            // second order WITH its odd sector (the closed-form sin equation
            // and the O(omega^2) source line the frequency-shifted static route
            // lacks), contracted with the exact r, the traceless quadrupole and
            // L about the gauge origin, projected on the analytic Hessian's
            // modes; per mode Barron's invariants and the four CIDs. Gated by
            // Richardson differences of optical_activity along nuclear
            // coordinates of H2O2 (every component), the achiral zero on water,
            // the AO-contraction identity; origin dependence measured.
            id: "roa",
            rust_entry: "magnetic::roa::raman_optical_activity",
            python_name: Some("roa"),
            ase_name: Some("get_roa"),
            status: WIRED,
        },
        FeatureSpec {
            // the Dzyaloshinskii-Moriya interaction: the Dzyaloshinskii-Moriya energy as the ODD-in-q_s
            // part of the spin-orbit energy of a commensurate spiral -- first
            // order as <H_SO> on the projected spiral states (exactly linear
            // in zeta, the deliverable) and self-consistently from the
            // unconstrained spinor SCF with H_SO, which reports whether it
            // stayed in the spiral sector. Gated: the odd part without H_SO
            // is a structural zero, a centrosymmetric chain has no first-order
            // DMI while its spin-orbit energy is not zero, the first-order
            // route is exactly linear in zeta.
            id: "dmi",
            rust_entry: "spin::spin_orbit_scf::dzyaloshinskii_moriya",
            python_name: Some("dmi"),
            ase_name: Some("get_dmi"),
            status: WIRED,
        },
        FeatureSpec {
            // magnetic anisotropy: the magnetic anisotropy energy -- the force
            // theorem (the collinear reference rotated to each axis, one
            // spinor diagonalization with H_SO, second order in zeta) beside
            // the unconstrained self-consistent spinor SCF whose moment is
            // free to turn and is reported. Gated: the reference band energy
            // is axis-independent (SU(2)), a linear triplet's perpendicular
            // axes are degenerate and its parallel axis is not, the
            // anisotropy is second order in zeta.
            id: "magnetic-anisotropy",
            rust_entry: "spin::spin_orbit_scf::magnetic_anisotropy",
            python_name: Some("magnetic_anisotropy"),
            ase_name: Some("get_magnetic_anisotropy"),
            status: WIRED,
        },
        FeatureSpec {
            // The transverse (spin-flip) magnon susceptibility chi+-(q = 0)
            // of a MOLECULAR reference (design §9.3 magnon DFPT, the molecular magnon steps
            // of the magnetic wave): the shell x shell response
            // deflated against the Goldstone mode, with the Goldstone,
            // Hermiticity and sum-rule residuals measured. A periodic cell is
            // a typed commensurate lab-frame spin spiral refusal on every surface (MRSF-TDA).
            id: "magnon",
            rust_entry: "spin::magnon::magnon_susceptibility",
            python_name: Some("magnon"),
            ase_name: Some("get_magnon"),
            status: WIRED,
        },
        FeatureSpec {
            // The FERMI-CONTACT CHANNEL of the indirect nuclear spin-spin
            // coupling, NOT `J`: the result type carries the FC channel only
            // (the other three are typed `Deferred` there), so every returned
            // pair has `j_hz = None` and the honest partial number is
            // `fermi_contact_only_j_hz`. It stays a row of its own because it
            // also runs on an OPEN shell, where the full `J` refuses.
            id: "fermi-contact-couplings",
            rust_entry: "spin::coupling::fermi_contact_couplings",
            python_name: Some("fermi_contact_couplings"),
            ase_name: Some("get_fermi_contact_couplings"),
            status: WIRED,
        },
        FeatureSpec {
            // The FULL four-channel `J` (design §9.2 (nuclear-moment perturbations and J coupling)): FC + SD (triplet
            // responses), PSO (the imaginary response) and DSO (Becke
            // quadrature, with its grid-convergence report). Every channel is
            // reported as an isotropic scalar and as a 3x3 tensor. Supports
            // restricted molecules and collinear UHF molecules at fixed spin
            // direction. The tensors include the FC–SD cross term.
            id: "spin-spin-couplings",
            rust_entry: "spin::coupling::spin_spin_couplings",
            python_name: Some("spin_spin_couplings"),
            ase_name: Some("get_spin_spin_couplings"),
            status: WIRED,
        },
        FeatureSpec {
            // NMR shielding tensors (design §8.3 (NMR integral families)): the non-stationary
            // 2n+1 on the field response U^B with PSO / pair-midpoint DSO / the
            // GIAO cross term, with a restricted or a collinear unrestricted
            // reference. A bulk insulator gives the nuclei of one primitive cell.
            id: "nmr-shielding",
            rust_entry: "magnetic::nmr_shieldings",
            python_name: Some("nmr_shieldings"),
            ase_name: Some("get_nmr_shieldings"),
            status: WIRED,
        },
        FeatureSpec {
            // Wavefunction stability analysis (design §17 STAB): the lowest
            // electronic-Hessian eigenvalues per channel with verdicts, plus
            // the opt-in follow-into-the-basin mechanism (`follow_unstable` /
            // `--stab-follow`; report-only by default) and the spinor SCF
            // of an external instability (`follow_external` /
            // `--stab-follow-external`). Molecular and Γ-point cells.
            id: "stability",
            rust_entry: "response::stability::stabilize",
            python_name: Some("stability"),
            ase_name: Some("get_stability"),
            status: WIRED,
        },
        FeatureSpec {
            id: "hall-conductivity",
            rust_entry: "dfpt::hall_crystal::crystal_hall_conductivity",
            python_name: Some("hall_conductivity"),
            ase_name: Some("get_hall_conductivity"),
            status: WIRED,
        },
        FeatureSpec {
            // The per-band equilibrium response of a supplied weighted spectrum.
            id: "occupation-response",
            rust_entry: "dfpt::thermodynamic::occupation_response_from_bands",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // The UNIFORM (Pauli) spin susceptibility chi = dM/dh at finite
            // electronic temperature — design §9.1's deferred item, in §19.3's
            // `B^spin_z`, q = 0, Fermi-smeared cell. A DIFFERENT object from
            // `spin-susceptibility` above, which is the atom-resolved LOCAL
            // chi(A,A'): the two differ by the particle constraint, not by
            // resolution. Recovered from a contributor worktree whose
            // merge had taken its two siblings and dropped its file, then
            // wired across all three surfaces.
            id: "pauli-spin-susceptibility",
            rust_entry: "response::pauli::pauli_spin_susceptibility",
            python_name: Some("pauli_susceptibility"),
            ase_name: Some("get_pauli_susceptibility"),
            status: WIRED,
        },
        FeatureSpec {
            // Bare spectral response in a supplied uniform orthonormal band basis.
            id: "generalized-spectral-propagator",
            rust_entry: "dfpt::generalized::spectral::SpectralPropagator::thermal",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // Bare spectral response between supplied k+q and k band windows.
            id: "generalized-spectral-finite-q",
            rust_entry: "dfpt::generalized::spectral::SpectralPropagator::thermal_pair",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // Density response screened by a supplied complex-linear one-electron kernel.
            id: "generalized-screened-response",
            rust_entry: "dfpt::generalized::screened::solve_source",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // design section 9.3 the commensurate lab-frame spin spiral, WIRED: E(q_s) of a
            // COMMENSURATE lab-frame spin spiral on the Born-von-Karman
            // torus, through the symmetry-projected spinor SCF (the symmetry-projected spinor SCF). The
            // surfaces take the PRIMITIVE cell, the replication factors and
            // q_s as fractions of the primitive reciprocal lattice, build the
            // torus themselves and converge it at Gamma; the unprojected SCF
            // is reachable by request and reports whether it left the sector.
            id: "lab-frame-spin-spiral",
            rust_entry: "spin::noncollinear::lab_frame_spiral_energy",
            python_name: Some("spin_spiral"),
            ase_name: Some("get_spin_spiral"),
            status: WIRED,
        },
        // ---- the design notes sections 8.4-8.6 PBC magnetism: the §8.6 step 1 certificate --
        FeatureSpec {
            // The Haldane tight-binding verification model has a separate input schema from g-xTB.
            id: "pbc-magnetism-verification",
            rust_entry: "magnetic::synthetic_tb::orbital_magnetization_tb",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // Converse shielding uses the mixed Bloch response of the orbital
            // magnetization to a periodic array of nuclear dipoles.
            id: "converse-nmr-shielding",
            rust_entry: "magnetic::periodic::converse_nmr_shieldings_with_options",
            python_name: Some("converse_nmr_shieldings"),
            ase_name: Some("get_converse_nmr_shieldings"),
            status: WIRED,
        },
        FeatureSpec {
            id: "commensurate-magnetic-gamma-scf",
            rust_entry: "magnetic::commensurate::periodic_magnetic_scf",
            python_name: Some("periodic_magnetic_gamma_scf"),
            ase_name: Some("get_periodic_magnetic_gamma_scf"),
            status: WIRED,
        },
        FeatureSpec {
            id: "projected-direct-nmr-shielding",
            rust_entry: "magnetic::periodic::projected_direct_nmr_shieldings",
            python_name: Some("projected_direct_nmr_shieldings"),
            ase_name: Some("get_projected_direct_nmr_shieldings"),
            status: WIRED,
        },
        // ---- periodic structure optimization (design §11c) --------------------
        // The two modes are separate rows because they are separate Rust entry
        // points consuming different analytic quantities: `cell-opt` needs the
        // analytic stress, `opt-fixed-cell` does not. One row with a flag would
        // hide that a surface can expose one and not the other.
        FeatureSpec {
            id: "opt-fixed-cell",
            rust_entry: "optimizer::optimize_periodic_fixed_cell",
            python_name: Some("optimize_periodic"),
            ase_name: Some("optimize_periodic"),
            status: WIRED,
        },
        FeatureSpec {
            id: "cell-opt",
            rust_entry: "optimizer::optimize_periodic_variable_cell",
            python_name: Some("optimize_periodic"),
            ase_name: Some("optimize_periodic"),
            status: WIRED,
        },
        // ---- elastic --------------------------------------------------------
        FeatureSpec {
            // design §7 (strain response): the ANALYTIC 2n+1 tensor is the production route
            // (`--elastic`, `elastic_constants(finite_difference=False)`);
            // `elastic::elastic_constants` stays the finite-difference cross
            // gate design §15(a) forbids deleting and the only route for the
            // configurations the analytic one refuses by name.
            id: "elastic",
            rust_entry: "elastic::analytic_elastic_constants",
            python_name: Some("elastic_constants"),
            ase_name: Some("get_elastic_constants"),
            status: WIRED,
        },
        FeatureSpec {
            // The finite-difference cross gate the production row above
            // names: same CLI/Python/ASE surface selected by `--elastic-fd`
            // / `finite_difference=True`, recorded as its own row because
            // the wiring gate resolves every `crate::` reference against
            // exactly one `rust_entry`.
            id: "elastic-fd",
            rust_entry: "elastic::elastic_constants",
            python_name: Some("elastic_constants"),
            ase_name: Some("get_elastic_constants"),
            status: WIRED,
        },
        FeatureSpec {
            id: "toec",
            rust_entry: "elastic::third_order::third_order_elastic_report",
            python_name: Some("third_order_elastic_constants"),
            ase_name: Some("get_third_order_elastic_constants"),
            status: WIRED,
        },
        FeatureSpec {
            // The ANALYTIC third-order route, recorded as its own row for the
            // reason `elastic-fd` is: the wiring gate resolves every `crate::`
            // reference against exactly one `rust_entry`, and the two routes
            // are two entry points behind one CLI/Python/ASE surface selected
            // by `--toec-route` / `route=`.
            id: "toec-analytic",
            rust_entry: "elastic::third_order::analytic_third_order_elastic_constants",
            python_name: Some("third_order_elastic_constants"),
            ase_name: Some("get_third_order_elastic_constants"),
            status: WIRED,
        },
        FeatureSpec {
            id: "foec",
            rust_entry: "elastic::third_order::fourth_order_elastic_report",
            python_name: Some("fourth_order_elastic_constants"),
            ase_name: Some("get_fourth_order_elastic_constants"),
            status: WIRED,
        },
        FeatureSpec {
            // The piezoelectric response: the PROPER piezoelectric tensor `e_{alpha,I}` as the
            // strain derivative of the REDUCED Berry phase, plus the AES
            // atomic-dipole leg, with the relaxed-ion correction and the
            // strain-charge tensor `d = e·C^-1` on request. There is no ASE
            // standard property name for it (`piezoelectric_tensor` is not in
            // `all_properties`), so the ASE surface is a `get_*` method — and a
            // method is the right shape anyway: the result carries
            // `column_determined`, which says WHICH Voigt entries the torus
            // could determine, and dropping that beside a 3x6 array would hand
            // a caller zeros it cannot distinguish from a symmetry zero.
            id: "piezoelectric-tensor",
            rust_entry: "elastic::piezo::piezoelectric_tensor",
            python_name: Some("piezoelectric_tensor"),
            ase_name: Some("get_piezoelectric_tensor"),
            status: WIRED,
        },
        // ---- phonons ---------------------------------------------------------
        FeatureSpec {
            id: "phonons",
            rust_entry: "phonon::band::phonon_grid_report",
            python_name: Some("phonons"),
            ase_name: Some("get_phonons"),
            status: WIRED,
        },
        FeatureSpec {
            id: "phonons-band",
            rust_entry: "phonon::band::phonon_band_report",
            python_name: Some("phonon_band"),
            ase_name: Some("get_phonon_band"),
            status: WIRED,
        },
        FeatureSpec {
            id: "born-charges",
            // The MODEL Z* (a charge-partitioning estimate driven by the SCF
            // Mulliken charges), which is what `--born-charges` (whose
            // `--born-charges-source` DEFAULTS to `model`),
            // `gxtb_rs.born_charges` (default `source="model"`) and ASE's
            // `born_effective_charges` PROPERTY return, and what `--nac`
            // consumes. The FIRST-PRINCIPLES d/dk-DFPT Z* is the SEPARATE
            // `born-charges-dfpt` row below, reached by asking for it
            // (`source="dfpt"`); the two are different objects, so this row
            // stays pointed at the model and its default is unchanged.
            rust_entry: "phonon::nac::model_born_charges",
            python_name: Some("born_charges"),
            ase_name: Some("born_effective_charges"),
            status: WIRED,
        },
        FeatureSpec {
            id: "cubic-fc",
            rust_entry: "phonon::cubic::periodic_cubic_force_constant_report",
            python_name: Some("cubic_force_constants"),
            ase_name: Some("get_cubic_force_constants"),
            status: WIRED,
        },
        FeatureSpec {
            id: "bfield",
            rust_entry: "magnetic::magnetic_field_scf",
            python_name: Some("magnetic_field"),
            ase_name: Some("get_magnetic_field_state"),
            status: WIRED,
        },
        FeatureSpec {
            // The GEOMETRY GRADIENT at finite `B` (design §8.2 (the imaginary response and magnetizability)) — a
            // separate row from `bfield` because it is a different observable
            // and a different entry point, not a keyword of the SCF one. The
            // Rust entry names the RESTRICTED function; the open-shell sibling
            // `magnetic::magnetic_field_unrestricted_gradient` is reached from
            // the same Python and ASE surface, which selects on what the SCF
            // converged.
            id: "bfield-gradient",
            rust_entry: "magnetic::magnetic_field_gradient",
            python_name: Some("magnetic_field_gradient"),
            ase_name: Some("get_magnetic_field_gradient"),
            status: WIRED,
        },
        FeatureSpec {
            // The static magnetizability (design §8.2 (the imaginary response and magnetizability)): a row of its
            // own rather than a keyword of `bfield`, because it is a
            // SECOND-derivative observable through the imaginary CPSCF, not a
            // finite-field SCF - a caller can want either without the other.
            id: "magnetizability",
            rust_entry: "magnetic::magnetizability",
            python_name: Some("magnetizability"),
            ase_name: Some("get_magnetizability"),
            status: WIRED,
        },
        FeatureSpec {
            id: "magnetizability-gradient",
            rust_entry: "magnetic::magnetizability_geometry_gradient",
            python_name: Some("magnetizability_gradient"),
            ase_name: Some("get_magnetizability_gradient"),
            status: WIRED,
        },
        FeatureSpec {
            // Pure orbital B^4 response; distinct from the B^2 F^2 row below.
            id: "hypermagnetizability",
            rust_entry: "magnetic::hypermagnetizability",
            python_name: Some("hypermagnetizability"),
            ase_name: Some("get_hypermagnetizability"),
            status: WIRED,
        },
        FeatureSpec {
            // The Cotton-Mouton hypermagnetizability eta(B,B,F,F) (design §13,
            // theory §33): REFUSAL-ONLY at the Cotton-Mouton hypermagnetizability on every surface. The
            // The Cotton–Mouton hypermagnetizability (design §13, theory §33).
            // Refusal-only on all three surfaces, when the
            // The Cotton-Mouton hypermagnetizability assembly landed; it is a NUMBER now, gated against the
            // second field difference of the analytic chi, and the parity
            // `test_cotton_mouton_parity` compares values, on a closed shell
            // AND on a doublet (the per-spin assembly, open-shell Cotton-Mouton, landed the same
            // day).
            id: "cotton-mouton",
            rust_entry: "magnetic::cotton_mouton_hypermagnetizability",
            python_name: Some("cotton_mouton"),
            ase_name: Some("get_cotton_mouton"),
            status: WIRED,
        },
        FeatureSpec {
            // Isotropic Faraday A and B for molecular pair-midpoint London
            // singlet TDA. C vanishes for a nondegenerate closed shell.
            id: "mcd",
            rust_entry: "magnetic::faraday_terms",
            python_name: Some("mcd"),
            ase_name: Some("get_mcd"),
            status: WIRED,
        },
        FeatureSpec {
            // Molecular spin-conserving RPA with either London phase model.
            id: "td-ecd-giao",
            rust_entry: "magnetic::td_ecd_giao",
            python_name: Some("td_ecd_giao"),
            ase_name: Some("get_td_ecd_giao"),
            status: WIRED,
        },
        FeatureSpec {
            id: "conceptual-dft",
            rust_entry: "conceptual::conceptual_dft_report",
            python_name: Some("conceptual_dft"),
            ase_name: Some("get_conceptual_dft"),
            status: WIRED,
        },
        FeatureSpec {
            id: "spin-conceptual-dft",
            rust_entry: "conceptual::spin::spin_conceptual_report",
            python_name: Some("spin_conceptual_dft"),
            ase_name: Some("get_spin_conceptual_dft"),
            status: WIRED,
        },
        FeatureSpec {
            id: "cubic-fc-along",
            rust_entry: "phonon::cubic::periodic_cubic_force_constants_for",
            python_name: Some("cubic_force_constants_along"),
            ase_name: Some("get_cubic_force_constants_along"),
            status: WIRED,
        },
        FeatureSpec {
            id: "quartic-fc-along",
            rust_entry: "phonon::quartic::periodic_quartic_force_constants_for",
            python_name: Some("quartic_force_constants_along"),
            ase_name: Some("get_quartic_force_constants_along"),
            status: WIRED,
        },
        FeatureSpec {
            id: "gruneisen",
            rust_entry: "phonon::gruneisen::gruneisen_report",
            python_name: Some("gruneisen"),
            ase_name: Some("get_gruneisen"),
            status: WIRED,
        },
        FeatureSpec {
            id: "phonon-thermo",
            rust_entry: "phonon::thermo::phonon_thermodynamics_report",
            python_name: Some("phonon_thermodynamics"),
            ase_name: Some("get_phonon_thermodynamics"),
            status: WIRED,
        },
        FeatureSpec {
            id: "elastic-moduli",
            rust_entry: "elastic::moduli::elastic_moduli_report",
            python_name: Some("elastic_moduli"),
            ase_name: Some("get_elastic_moduli"),
            status: WIRED,
        },
        FeatureSpec {
            // Crystal lattice IR: eps(omega) and the reflectivity, on top of the static
            // tensor that `static-dielectric` already reports.
            id: "crystal-ir",
            rust_entry: "phonon::crystal_ir::crystal_ir_report",
            python_name: Some("crystal_ir"),
            ase_name: Some("get_crystal_ir"),
            status: WIRED,
        },
        FeatureSpec {
            // Electron-phonon coupling: the electron-phonon vertex, alpha^2 F, lambda and the
            // Allen-Dynes FIT T_c. The Eliashberg solver (the imaginary-axis Eliashberg
            // solver) is a typed deferral, not a row here.
            id: "electron-phonon",
            rust_entry: "dfpt::elph::electron_phonon_report_for",
            python_name: Some("electron_phonon"),
            ase_name: Some("get_electron_phonon"),
            status: WIRED,
        },
        FeatureSpec {
            // The (eps, F, F) third derivative, as a LABELLED difference of
            // the analytic eps_inf. The analytic assembly is a typed refusal
            // naming the periodic field leg, not a missing row here.
            id: "electrostriction",
            rust_entry: "dfpt::electrostriction::electrostriction",
            python_name: Some("electrostriction"),
            ase_name: Some("get_electrostriction"),
            status: WIRED,
        },
        FeatureSpec {
            // The (F, eps, eps) third derivative, plus (F, F, eps) carried
            // from the electrostriction route under its other name.
            id: "piezo-higher",
            rust_entry: "elastic::piezo_higher::piezo_strain_derivative",
            python_name: Some("piezo_higher"),
            ase_name: Some("get_piezo_higher"),
            status: WIRED,
        },
        FeatureSpec {
            // Quasi-harmonic expansion and thermal transport: the V(T) minimization the harmonic thermodynamics
            // (`phonon-thermo`) and the mode Gruneisen parameters were the
            // ingredients of.
            id: "quasi-harmonic",
            rust_entry: "phonon::qha::quasi_harmonic_report",
            python_name: Some("quasi_harmonic"),
            ase_name: Some("get_quasi_harmonic"),
            status: WIRED,
        },
        FeatureSpec {
            // The direction-resolved half of derived elastic quantities: `elastic-moduli` is the
            // isotropic average, this is the anisotropy it averages over, and
            // the two share nothing but the `C` they are handed.
            id: "christoffel",
            rust_entry: "elastic::christoffel::christoffel_report",
            python_name: Some("christoffel_velocities"),
            ase_name: Some("get_christoffel_velocities"),
            status: WIRED,
        },
        FeatureSpec {
            id: "equation-of-state",
            rust_entry: "elastic::eos::equation_of_state",
            python_name: Some("equation_of_state"),
            ase_name: Some("get_equation_of_state"),
            status: WIRED,
        },
        FeatureSpec {
            id: "quartic-fc",
            rust_entry: "phonon::quartic::periodic_quartic_force_constant_report",
            python_name: Some("quartic_force_constants"),
            ase_name: Some("get_quartic_force_constants"),
            status: WIRED,
        },
        FeatureSpec {
            id: "static-dielectric",
            rust_entry: "phonon::dielectric::static_dielectric_tensor",
            python_name: Some("static_dielectric"),
            ase_name: Some("get_static_dielectric"),
            status: WIRED,
        },
        // ---- design §16 OBS tracks: the 69-item list ------------------
        FeatureSpec {
            id: "electronic-structure",
            rust_entry: "calculator::properties::electronic_structure_report",
            python_name: Some("electronic_structure"),
            ase_name: Some("get_electronic_structure"),
            status: WIRED,
        },
        FeatureSpec {
            id: "molecular-multipole",
            rust_entry: "multipole::molecular_multipole",
            python_name: Some("molecular_multipole"),
            ase_name: Some("get_molecular_multipole"),
            status: WIRED,
        },
        FeatureSpec {
            id: "multipole-gradient",
            rust_entry: "multipole::molecular_multipole_gradient",
            python_name: Some("multipole_gradient"),
            ase_name: Some("get_multipole_gradient"),
            status: WIRED,
        },
        FeatureSpec {
            id: "orbital-energy-gradients",
            rust_entry: "response::orbital_response::orbital_energy_gradients",
            python_name: Some("orbital_energy_gradients"),
            ase_name: Some("get_orbital_energy_gradients"),
            status: WIRED,
        },
        FeatureSpec {
            id: "frontier-gap-gradient",
            rust_entry: "response::orbital_response::frontier_gap_gradient",
            python_name: Some("frontier_gap_gradient"),
            ase_name: Some("get_frontier_gap_gradient"),
            status: WIRED,
        },
        // ---- band structure / DOS --------------------------------------------
        FeatureSpec {
            id: "bands",
            rust_entry: "periodic::band_report::bands_and_dos",
            python_name: Some("bands"),
            ase_name: Some("get_bands"),
            status: WIRED,
        },
        FeatureSpec {
            id: "dos",
            rust_entry: "periodic::band_report::bands_and_dos",
            python_name: Some("dos"),
            ase_name: Some("get_dos"),
            status: WIRED,
        },
        // ---- output ------------------------------------------------------------
        FeatureSpec {
            id: "molden",
            rust_entry: "output::molden::write_molden_wavefunction",
            python_name: Some("write_molden"),
            ase_name: Some("write_molden"),
            status: WIRED,
        },
        // ---- linear-scaling / model options -------------------------------------
        FeatureSpec {
            id: "dc",
            rust_entry: "dc::dc_report",
            python_name: Some("divide_conquer"),
            ase_name: Some("get_divide_conquer"),
            status: WIRED,
        },
        FeatureSpec {
            id: "efield",
            rust_entry: "integrals::GeneratedScfOptions::electric_field",
            python_name: Some("calculate"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "solvent",
            rust_entry: "solvation::SolvationRequest::from_solvent_name",
            python_name: Some("calculate"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "cpcmx",
            rust_entry: "solvation::SolvationRequest::cpcmx_from_spec",
            python_name: Some("calculate"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "nn_model",
            rust_entry: "nn::consistent_calculate",
            python_name: Some("calculate"),
            ase_name: None,
            status: WIRED,
        },
        // The analytic NN-xTB Hessian (design §11 (the remaining force-adjoint classes)): `--nn --hessian`,
        // `gxtb_rs.hessian_report(nn_model=)` and `GxTB(nn_model=…).get_hessian()`.
        FeatureSpec {
            id: "nn-hessian",
            rust_entry: "nn::consistent_analytic_hessian",
            python_name: Some("hessian_report"),
            ase_name: Some("get_hessian"),
            status: WIRED,
        },
        // Forces, stress and relaxation of a cell on the NN-xTB energy:
        // `--nn`, also with `--stress` / `--opt` / `--cell-opt`,
        // `gxtb_rs.periodic_calculate(nn_model=)`, ASE energy/forces/stress.
        FeatureSpec {
            id: "nn-periodic",
            rust_entry: "nn::consistent_periodic_calculate",
            python_name: Some("periodic_calculate"),
            ase_name: Some("optimize_periodic"),
            status: WIRED,
        },
        // IR and Raman spectra on the NN-xTB energy.
        FeatureSpec {
            id: "nn-spectra",
            rust_entry: "nn::consistent_vibrational_analysis",
            python_name: Some("vibrational_spectra"),
            ase_name: Some("get_vibrational_spectra"),
            status: WIRED,
        },
        // Forced UHF on a multiplicity-1 closed shell (broken-symmetry
        // M_s = 0). Registered: it was reachable from the CLI
        // (`--unrestricted`) and from `gxtb_rs.calculate(unrestricted=True)`
        // but had NO row at all, so the §11c census did not know it existed
        // and nothing noticed that ASE could not reach it —
        // `GxTB(unrestricted=True)` was swallowed by `**kwargs` into
        // `calc.parameters` and changed nothing. Measured before the fix: the
        // native call flips `orbitals` from one `restricted` set to `alpha`
        // and `beta` sets, and the ASE energy was bit-identical with and
        // without the keyword.
        FeatureSpec {
            id: "unrestricted",
            rust_entry: "integrals::GeneratedScfOptions::force_unrestricted",
            python_name: Some("calculate"),
            ase_name: None,
            status: WIRED,
        },
        // The six design §2.2 response-solver controls. Each is a
        // KEYWORD of every response-running `#[pyfunction]` and a
        // `GxTB(...)` CONSTRUCTOR option, so the calculator is configured once
        // and every response getter inherits it — hence `ase_name: None` and a
        // row in `constructor_option_features()`, exactly like `efield` /
        // `solvent`. Each `rust_entry` names the FIELD of
        // `response::ResponseSolverConfig` the keyword writes (resolved by the
        // closure in `rust_entries_resolve` and listed in `FIELD_ENTRIES`),
        // because that field IS the library surface: there is no function to
        // point at, and pointing at the struct would not say which control.
        //
        // The ids are snake_case, not the registry's usual kebab-case:
        // `constructor_option_features()` looks the id up VERBATIM in the
        // `GxTB.__init__` signature, so `response-tolerance` would fail that
        // test for a reason that has nothing to do with the wiring.
        FeatureSpec {
            id: "response_max_iterations",
            rust_entry: "response::ResponseSolverConfig::max_iterations",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "response_tolerance",
            rust_entry: "response::ResponseSolverConfig::tolerance",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "response_accept_residual",
            rust_entry: "response::ResponseSolverConfig::accept_residual",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "response_divergence_factor",
            rust_entry: "response::ResponseSolverConfig::divergence_factor",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "response_min_denominator",
            rust_entry: "response::ResponseSolverConfig::min_denominator",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "response_preconditioner_floor",
            rust_entry: "response::ResponseSolverConfig::preconditioner_floor",
            python_name: Some("polarizability"),
            ase_name: None,
            status: WIRED,
        },
        FeatureSpec {
            id: "analytic-raman",
            rust_entry: "response::raman::analytic_raman_tensor",
            python_name: Some("vibrational_spectra"),
            ase_name: Some("get_vibrational_spectra"),
            status: WIRED,
        },
        // ---- the API surface itself -----------------------------------------------
        FeatureSpec {
            id: "feature-registry",
            rust_entry: "features::feature_registry",
            python_name: Some("feature_registry"),
            ase_name: Some("feature_registry"),
            status: WIRED,
        },
        FeatureSpec {
            id: "cli",
            rust_entry: "cli::run_cli",
            python_name: Some("cli_main"),
            ase_name: None,
            status: WIRED,
        },
        // ---- Higher-order response ---------------------------------------
        FeatureSpec {
            // The Taylor coefficient ladder of the g-xTB energy for supported field and nuclear directions.
            id: "taylor-response",
            rust_entry: "response::taylor_response::taylor_response",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // The FREQUENCY-DEPENDENT first hyperpolarizability
            // beta(-omega_sigma; omega_1, omega_2): SHG, the electro-optic
            // (Pockels) effect, optical rectification, sum- and
            // difference-frequency generation and the static tensor as ONE
            // object at six sets of arguments, exactly as `gamma` treats THG /
            // the optical Kerr effect / dc-Kerr / the static gamma as one
            // object at four. Registered as NotWired because the
            // surface question was `how does a flag spell a frequency
            // TRIPLE`, and wired the way `gamma` answered it one
            // order up: the STATIC entry points (`--beta`, `hyperpolarizability`,
            // `get_hyperpolarizability`) gain `process=` and the frequency
            // MAGNITUDES, the process fixes the signs, and the static
            // arguments ARE the static route — so one row, one function name
            // per surface, and no second flag that picks a process from the
            // signs of two numbers.
            id: "dynamic-beta",
            rust_entry: "response::dynamic_beta::dynamic_first_hyperpolarizability",
            python_name: Some("hyperpolarizability"),
            ase_name: Some("get_hyperpolarizability"),
            status: WIRED,
        },
        FeatureSpec {
            // The complete restricted molecular field tensor from the symmetric 2n+1 assembly.
            id: "third-derivative-2n1",
            rust_entry: "response::assembly_2np1::third_derivative",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        // The periodic electric-field response family (design §6). Each row
        // names the REPORT-LEVEL driver in `dfpt::report`, not the raw
        // `dfpt::field` / `dfpt::berry` entry point: those take a converged
        // BvK SUPERCELL state plus its replication factors, which is not a
        // shape a surface can wrap, and having three surfaces build that
        // themselves is the drift §11c forbids.
        FeatureSpec {
            id: "dielectric-tensor",
            rust_entry: "dfpt::report::dielectric_tensor_report",
            python_name: Some("dielectric_tensor"),
            // `dielectric_tensor` IS in `ase.calculators.calculator.
            // all_properties` (checked in python/tests/test_ase_wiring.py,
            // not assumed), so it is a real ASE property here rather than a
            // `get_*` method. NOTE the property is the FIRST-PRINCIPLES ε∞;
            // the phonon band path's ε∞ is still an INPUT (`--nac-epsilon` /
            // `get_phonon_band(epsilon=…)`) and does NOT consume this tensor.
            ase_name: Some("dielectric_tensor"),
            status: WIRED,
        },
        FeatureSpec {
            id: "quantum-metric",
            rust_entry: "dfpt::quantum_metric::quantum_metric_report",
            python_name: Some("quantum_metric"),
            ase_name: Some("get_quantum_metric"),
            status: WIRED,
        },
        FeatureSpec {
            // periodic β on the surfaces: the symmetric 2n+1
            // periodic beta with the covariant d/dk leg, the interchange
            // residue of theory (23.15) reported as its grid-convergence
            // diagnostic. The reference decides the route: a collinear
            // open-shell cell runs the per-spin assembly on the periodic open-shell response k stack
            // (open-shell periodic β), a closed-shell one the restricted assembly.
            id: "periodic-beta",
            rust_entry: "dfpt::report::periodic_beta_report",
            python_name: Some("periodic_hyperpolarizability"),
            ase_name: Some("get_periodic_hyperpolarizability"),
            status: WIRED,
        },
        FeatureSpec {
            // periodic Raman on the surfaces: the periodic Raman
            // tensor dalpha^cell/du with the displacement as the
            // Hellmann-Feynman index of the d/dk field response (theory
            // §30) — Analytic — and, on request, its Gamma-mode activities
            // through the folded supercell Hessian (FiniteDifference, ledger
            // the periodic finite-difference rows). Closed or collinear open shell, routed on the
            // reference; the grid residue (30.6*) travels with the tensor.
            id: "periodic-raman",
            rust_entry: "dfpt::field_raman::periodic_raman_report",
            python_name: Some("periodic_raman"),
            ase_name: Some("get_periodic_raman"),
            status: WIRED,
        },
        FeatureSpec {
            // the finite-q dielectric response: the finite-q longitudinal
            // dielectric function, the plane wave as a q-modulated shell
            // potential on the (k+q, k) layout with the q-phased kernel;
            // gated on the q -> 0 limit against the d/dk eps_inf.
            id: "dielectric-q",
            rust_entry: "dfpt::report::dielectric_at_q_report",
            python_name: Some("dielectric_at_q"),
            ase_name: Some("get_dielectric_at_q"),
            status: WIRED,
        },
        FeatureSpec {
            id: "born-charges-dfpt",
            rust_entry: "dfpt::report::born_charges_dfpt_report",
            // The FIRST-PRINCIPLES route is a SELECTABLE SOURCE on the
            // existing names rather than a second set of them:
            // `born_charges(source="dfpt")`, `--born-charges-source dfpt`,
            // `GxTB.get_born_charges(source="dfpt")`. The DEFAULT of every
            // existing name is still `source="model"` — the `born-charges`
            // row's `Z_model`, which `--nac` consumes — and every result says
            // which route produced it in its `source` field.
            python_name: Some("born_charges"),
            ase_name: Some("get_born_charges"),
            status: WIRED,
        },
        FeatureSpec {
            id: "berry-polarization",
            rust_entry: "dfpt::report::berry_polarization_report",
            python_name: Some("berry_polarization"),
            // `polarization` IS an ASE standard property name in the ASE this
            // is tested against, and it is DELIBERATELY NOT implemented as
            // one: P is defined only MODULO the polarization quantum a/V, so
            // a bare 3-vector in `calc.results` hands a caller one branch of
            // a multivalued quantity with nowhere to put `quantum`,
            // `sampled` and `determined`. The surface is a method returning
            // the whole dict, and `test_ase_wiring.py` asserts BOTH halves
            // (the name is standard; we do not claim it) so a future ASE
            // version cannot silently invalidate the decision.
            ase_name: Some("get_polarization"),
            status: WIRED,
        },
        FeatureSpec {
            // design §8.8 (the commensurate-flux magnetic supercell) + §8.9 the Hall conductance. A METHOD on the
            // ASE side, not a property: the answer is a STAIRCASE (one
            // quantized plateau per filling of the magnetic supercell, with
            // the fillings that carry no isolated manifold marked as such),
            // and a single number in `calc.results` would have to pick one
            // filling silently. There is no ASE standard property for a Hall
            // conductance in any case.
            id: "quantum-hall",
            rust_entry: "dfpt::report::quantum_hall_report",
            python_name: Some("quantum_hall"),
            ase_name: Some("get_quantum_hall"),
            status: WIRED,
        },
        FeatureSpec {
            // design §18.2 (band-derived quantities). A METHOD on the ASE side, not a property: the
            // answer is per BAND MULTIPLET at ONE k, and a degenerate
            // multiplet has no 3x3 mass tensor at all, so there is nothing a
            // single `calc.results` entry could hold without choosing a band
            // and a k silently. ASE has no standard effective-mass property.
            id: "effective-mass",
            rust_entry: "dfpt::report::effective_mass_report",
            python_name: Some("effective_mass"),
            ase_name: Some("get_effective_mass"),
            status: WIRED,
        },
        FeatureSpec {
            // electronic Boltzmann transport. A METHOD on the ASE side: the answer is a
            // LADDER of temperatures, each carrying four tensors, and `sigma`
            // is divided by a relaxation time the caller supplies. There is
            // no ASE standard property for any of it, and a single
            // `calc.results` entry would have to pick one temperature
            // silently.
            id: "boltzmann-transport",
            rust_entry: "dfpt::report::transport_report",
            python_name: Some("boltzmann_transport"),
            ase_name: Some("get_boltzmann_transport"),
            status: WIRED,
        },
        FeatureSpec {
            // Wannier charge centres. A METHOD on the ASE side: the answer is a CURVE
            // (one set of charge centres per flow point) plus two integers
            // from two different algorithms, and there is no ASE standard
            // property for a Wannier charge centre or a Chern number.
            id: "wannier-flow",
            rust_entry: "dfpt::report::wannier_flow_report",
            python_name: Some("wannier_flow"),
            ase_name: Some("get_wannier_flow"),
            status: WIRED,
        },
        FeatureSpec {
            // the Berry curvature dipole. A METHOD on the ASE side: the answer
            // is a pseudotensor at a named temperature and filling, and
            // there is no ASE standard property for it.
            id: "berry-dipole",
            rust_entry: "dfpt::berry_dipole::berry_dipole_report",
            python_name: Some("berry_curvature_dipole"),
            ase_name: Some("get_berry_curvature_dipole"),
            status: WIRED,
        },
        FeatureSpec {
            // An explicit streamed analytic gradient with adjoint and derivative-family reporting.
            id: "streamed-gradient",
            rust_entry: "calculator::streamed_gradient",
            python_name: Some("response_diagnostic"),
            ase_name: Some("get_response_diagnostic"),
            status: WIRED,
        },
        FeatureSpec {
            // WIRED. The JSON export is now ONE WRITER reached from
            // three surfaces: the CLI's `--orbitals-save`,
            // `gxtb_rs.save_orbitals(path, …)` and `GxTB.save_orbitals(path)`
            // all build the temperature-aware report with
            // `orbital_report_for_run` and hand it to
            // `output::orbitals::write_orbital_report_json`, so every surface
            // gets the Fermi levels, the kt, the measured report-vs-SCF density
            // deviation AND the refusal to write a mismatched column. The
            // parity gate compares the two files BYTE FOR BYTE, which is the
            // right bar for one writer fed the same converged state.
            id: "orbitals-save",
            rust_entry: "output::orbitals::write_orbital_report_json",
            python_name: Some("save_orbitals"),
            ase_name: Some("save_orbitals"),
            status: WIRED,
        },
        // ---- surface wiring -------------------------------------
        // Five routes that existed in the library with a CLI flag or with no
        // surface at all. Two naming decisions are recorded here because they
        // are the kind of thing a later reader would otherwise "fix":
        //
        //  * `dc` (molecular) and `periodic-dc` are SEPARATE rows on separate
        //    entry points, not one keyword. The molecular route reports no
        //    cell and refuses a k-point grid nowhere; the periodic one is at Γ
        //    on the torus partition and refuses an explicit grid toward the
        //    BvK supercell. Answering a periodic request with molecular
        //    numbers under one name is the drift §11c exists to stop.
        //  * `analytic-cubic-fc` / `analytic-quartic-fc` carry the
        //    `analytic_` PREFIX on every surface because `cubic-fc` /
        //    `quartic-fc` above are the PERIODIC PHONON tensors (finite
        //    differences of the analytic supercell Hessian on a BvK torus).
        //    Same words, different objects: these are molecular, fully
        //    analytic (2n+1 / 2n+2), and refuse a cell.
        FeatureSpec {
            id: "periodic-dc",
            rust_entry: "dc::periodic_dc_report",
            python_name: Some("periodic_dc"),
            ase_name: Some("get_periodic_dc"),
            status: WIRED,
        },
        FeatureSpec {
            id: "dc-stress",
            rust_entry: "dc::dc_stress_report",
            python_name: Some("dc_stress"),
            // NOT the `stress` ASE property: that name is the PRODUCTION
            // periodic stress and belongs to the `stress` row above. A DC
            // stress under it would silently replace the production tensor
            // for every `atoms.get_stress()` caller, and it is a different —
            // EXPERIMENTAL, Yang–Lee-residual-carrying — object.
            ase_name: Some("get_dc_stress"),
            status: WIRED,
        },
        FeatureSpec {
            id: "hyper-raman",
            rust_entry: "response::hyper_raman::hyper_raman_report",
            python_name: Some("hyper_raman"),
            ase_name: Some("get_hyper_raman"),
            status: WIRED,
        },
        FeatureSpec {
            // The report dispatches to BOTH library entry points:
            // `analytic_quartic_force_constants` (Cartesian coordinates) and
            // `analytic_quartic_force_constants_along` (caller patterns),
            // selected by the `patterns` argument. One row, because they are
            // one observable in two coordinate systems and the result says
            // which one it is in (`along_patterns`).
            id: "analytic-quartic-fc",
            rust_entry: "response::quartic_force::analytic_quartic_force_constants_report",
            python_name: Some("analytic_quartic_force_constants"),
            ase_name: Some("get_analytic_quartic_force_constants"),
            status: WIRED,
        },
        FeatureSpec {
            id: "mixed-derivatives",
            rust_entry: "response::slot_spec::mixed_derivatives",
            python_name: Some("analytic_mixed_derivatives"),
            ase_name: Some("get_analytic_mixed_derivatives"),
            status: WIRED,
        },
        FeatureSpec {
            // Closed AND open shell: the open-shell frozen-kernel engine branch (per-spin legs on the
            // coupled UCPHF) is selected inside the library from the converged
            // reference, so the surfaces need no second name for it — `uhf=`
            // is the whole interface, and the result says `open_shell`.
            id: "analytic-cubic-fc",
            rust_entry: "response::cubic_force::analytic_cubic_force_constants_report",
            python_name: Some("analytic_cubic_force_constants"),
            ase_name: Some("get_analytic_cubic_force_constants"),
            status: WIRED,
        },
        FeatureSpec {
            // The directional and block forms of the same 2n+1 engine
            // (`analytic_cubic_force_constants_along` on caller patterns,
            // `analytic_cubic_force_constants_block` on coordinate subsets):
            // selective evaluation without the full `(3N)^3` tensor, on all
            // three surfaces like the full tensor.
            id: "analytic-cubic-fc-along",
            rust_entry: "response::cubic_force::analytic_cubic_force_constants_along",
            python_name: Some("analytic_cubic_force_constants_along"),
            ase_name: Some("get_analytic_cubic_force_constants_along"),
            status: WIRED,
        },
        FeatureSpec {
            id: "analytic-cubic-fc-block",
            rust_entry: "response::cubic_force::analytic_cubic_force_constants_block",
            python_name: Some("analytic_cubic_force_constants_block"),
            ase_name: Some("get_analytic_cubic_force_constants_block"),
            status: WIRED,
        },
        FeatureSpec {
            // The BLOCK form of the 2n+2 engine — the quartic sibling of
            // `analytic-cubic-fc-block`. The DIRECTIONAL form needs no row
            // of its own: `analytic_quartic_force_constants(patterns=…)` is
            // the same observable in the pattern coordinate system, which is
            // why the `analytic-quartic-fc` row above covers both entry
            // points. A coordinate SUBSET is a third thing (the caller names
            // coordinates and gets coordinates back), so it is its own row
            // on all three surfaces.
            id: "analytic-quartic-fc-block",
            rust_entry: "response::quartic_force::analytic_quartic_force_constants_block",
            python_name: Some("analytic_quartic_force_constants_block"),
            ase_name: Some("get_analytic_quartic_force_constants_block"),
            status: WIRED,
        },
        FeatureSpec {
            // The FULL Cartesian tensor (0.4.1, CLI --quartic-tensor): every
            // unordered quadruple once, filled into the dense (3N)^4 array,
            // with the measured asymmetry and the translational sum rule. A
            // row of its own because the caller names NOTHING and gets the
            // whole tensor back, the quartic sibling of `analytic-cubic-fc`.
            id: "analytic-quartic-fc-tensor",
            rust_entry: "response::quartic_force::analytic_quartic_force_constants_tensor_report",
            python_name: Some("analytic_quartic_force_constants_tensor"),
            ase_name: Some("get_analytic_quartic_force_constants_tensor"),
            status: WIRED,
        },
        FeatureSpec {
            // IR/Raman intensities beyond the double-harmonic approximation,
            // with the mechanical and electrical anharmonicities separable
            // and NAMED on every band.
            id: "anharmonic-intensities",
            rust_entry: "anharmonic::intensities::anharmonic_intensities",
            python_name: Some("anharmonic_intensities"),
            ase_name: Some("get_anharmonic_intensities"),
            status: WIRED,
        },
        FeatureSpec {
            // Excited-state geometry optimization with the root followed by
            // its amplitude vector rather than by its index.
            id: "excited-optimization",
            rust_entry: "response::excited_optimize::optimize_excited_state",
            python_name: Some("optimize_excited_state"),
            ase_name: Some("get_optimized_excited_state"),
            status: WIRED,
        },
        FeatureSpec {
            // The vibronic band: Duschinsky + multidimensional Franck-Condon
            // factors, reachable because the analytic excited-state Hessian
            // exists.
            id: "franck-condon",
            rust_entry: "vibronic::franck_condon_spectrum",
            python_name: Some("franck_condon"),
            ase_name: Some("get_franck_condon"),
            status: WIRED,
        },
        FeatureSpec {
            id: "vibronic-absorption",
            rust_entry: "vibronic::molecular_vibronic_absorption",
            python_name: Some("vibronic_absorption"),
            ase_name: Some("get_vibronic_absorption"),
            status: WIRED,
        },
        FeatureSpec {
            id: "floquet-spectrum",
            rust_entry: "floquet::FrozenFloquetModel::solve",
            python_name: Some("floquet_spectrum"),
            ase_name: Some("get_floquet_spectrum"),
            status: WIRED,
        },
        FeatureSpec {
            id: "floquet-multitone",
            rust_entry: "floquet::FrozenFloquetModel::solve_periodic",
            python_name: Some("floquet_multitone"),
            ase_name: Some("get_floquet_multitone"),
            status: WIRED,
        },
        FeatureSpec {
            id: "floquet-dynamics",
            rust_entry: "floquet::FrozenFloquetModel::propagate_with_bath",
            python_name: Some("floquet_dynamics"),
            ase_name: Some("get_floquet_dynamics"),
            status: WIRED,
        },
        FeatureSpec {
            id: "floquet-geometry",
            rust_entry: "floquet::geometry::along_pattern",
            python_name: Some("floquet_geometry"),
            ase_name: Some("get_floquet_geometry"),
            status: WIRED,
        },
        FeatureSpec {
            id: "floquet-scc",
            rust_entry: "floquet::scc::periodic_scc",
            python_name: Some("floquet_scc"),
            ase_name: Some("get_floquet_scc"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-virtual-orbitals",
            rust_entry: "virtual_orbitals::ionic_virtual_orbitals",
            python_name: Some("ionic_virtual_orbitals"),
            ase_name: Some("get_ionic_virtual_orbitals"),
            status: WIRED,
        },
        FeatureSpec {
            id: "extended-excitations",
            rust_entry: "virtual_orbitals::extended::extended_excitations",
            python_name: Some("extended_excitations"),
            ase_name: Some("get_extended_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "extended-energy-gradient",
            rust_entry: "virtual_orbitals::extended::extended_excited_gradient",
            python_name: Some("extended_energy_gradient"),
            ase_name: Some("get_extended_energy_gradient"),
            status: WIRED,
        },
        FeatureSpec {
            id: "extended-energy-hessian",
            rust_entry: "virtual_orbitals::extended::extended_excited_hessian",
            python_name: Some("extended_energy_hessian"),
            ase_name: Some("get_extended_energy_hessian"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-spin-orbit-excitations",
            rust_entry: "virtual_orbitals::ionic_spin_orbit_excitations",
            python_name: Some("ionic_spin_orbit_excitations"),
            ase_name: Some("get_ionic_spin_orbit_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-two-component-excitations",
            rust_entry: "virtual_orbitals::ionic_two_component_excitations",
            python_name: Some("ionic_two_component_excitations"),
            ase_name: Some("get_ionic_two_component_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-mcd-curie",
            rust_entry: "magnetic::faraday_curie_with_options",
            python_name: Some("ionic_mcd_curie"),
            ase_name: Some("get_ionic_mcd_curie"),
            status: WIRED,
        },
        FeatureSpec {
            id: "molecular-mcd-curie",
            rust_entry: "magnetic::molecular_faraday_curie",
            python_name: Some("molecular_mcd_curie"),
            ase_name: Some("get_molecular_mcd_curie"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-attachment-excitations",
            rust_entry: "virtual_orbitals::IonicVirtualOrbitals::optical_excitations",
            python_name: Some("ionic_attachment_excitations"),
            ase_name: Some("get_ionic_attachment_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-parent-excitations",
            rust_entry: "virtual_orbitals::ionic_parent_excitations",
            python_name: Some("ionic_parent_excitations"),
            ase_name: Some("get_ionic_parent_excitations"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-energy-gradient",
            rust_entry: "virtual_orbitals::derivatives::ionic_energy_gradient",
            python_name: Some("ionic_energy_gradient"),
            ase_name: Some("get_ionic_energy_gradient"),
            status: WIRED,
        },
        FeatureSpec {
            id: "ionic-energy-hessian",
            rust_entry: "virtual_orbitals::derivatives::ionic_energy_hessian",
            python_name: Some("ionic_energy_hessian"),
            ase_name: Some("get_ionic_energy_hessian"),
            status: WIRED,
        },
        FeatureSpec {
            id: "nexafs",
            rust_entry: "nexafs::nexafs_spectrum",
            python_name: Some("nexafs"),
            ase_name: Some("get_nexafs"),
            status: WIRED,
        },
        FeatureSpec {
            // EXAFS chi(k) and its R-space transform. The Debye-Waller
            // factor comes from this crate's OWN vibrations, which is the
            // part a standalone EXAFS code cannot do: the molecular Hessian,
            // or a crystal's phonons on a q grid.
            id: "exafs",
            rust_entry: "xafs::exafs_spectrum",
            python_name: Some("exafs"),
            ase_name: Some("get_exafs"),
            status: WIRED,
        },
        FeatureSpec {
            // XANES is a REFUSAL on every surface, and it is registered
            // here for exactly that reason: g-xTB is valence-only and has
            // no core shells, so the initial state of a core-level
            // transition does not exist. Registering the refusal makes the
            // MODEL LIMITATION reachable and quotable from all three
            // surfaces instead of leaving a hole someone fills with a
            // valence orbital relabelled as a core one.
            id: "xanes-refusal",
            rust_entry: "xafs::xanes_refusal",
            python_name: Some("xanes"),
            ase_name: Some("get_xanes"),
            status: WIRED,
        },
    ]
}

/// The feature ids whose ASE surface is a `GxTB(...)` CONSTRUCTOR KEYWORD
/// rather than a property or method (see the module docs and
/// [`FeatureSpec::ase_name`]). Each name here must be an `__init__` keyword of
/// `GxTB`; the test below asserts it.
pub fn constructor_option_features() -> &'static [&'static str] {
    &[
        "efield",
        "solvent",
        "cpcmx",
        "nn_model",
        "unrestricted",
        // The six design §2.2 response-solver controls. Set once on the
        // calculator, inherited by every response getter; the getters that
        // already took a per-call `response_max_iterations` keep it, and it
        // overrides the constructor value for that one call.
        "response_max_iterations",
        "response_tolerance",
        "response_accept_residual",
        "response_divergence_factor",
        "response_min_denominator",
        "response_preconditioner_floor",
    ]
}

/// The feature ids that are [`WiringStatus::Wired`] with `ase_name: None`
/// because they have NO ASE surface by construction — they are not
/// observables of an `Atoms` object at all — paired with the reason.
///
/// This is the second (and only other) legitimate reading of an absent
/// `ase_name`; the first is [`constructor_option_features`]. Everything else
/// with no ASE name is a gap, and the test below says so. Keeping the reason
/// beside the id is the same discipline as [`WiringStatus::NotWired`]: an
/// empty column must never be able to mean "forgotten".
pub fn non_ase_features() -> &'static [(&'static str, &'static str)] {
    &[(
        "cli",
        "the pip-installed `gxtb-rs` console script (`gxtb_rs.cli_main`): it \
         takes an argv vector and returns a process exit code, so ASE — whose \
         surface is properties OF an Atoms object — has nothing to attach it \
         to. `python -m gxtb_rs` and the console script are the callers",
    )]
}

/// The number of registered features that have NOT reached all three surfaces.
/// design §11c makes zero the final acceptance condition.
pub fn not_wired_count() -> usize {
    feature_registry()
        .iter()
        .filter(|feature| !feature.status.is_wired())
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    /// `src/python.rs` as TEXT. Compiled in unconditionally so the gate runs
    /// on a default (no `python` feature) `cargo test` too — the wiring must
    /// not silently go out of date in builds that do not compile the extension.
    const PYTHON_SOURCE: &str = include_str!("python.rs");
    /// The ASE calculator as TEXT (it is Python, so the Rust build never sees
    /// it otherwise).
    const ASE_SOURCE: &str = include_str!("../python/gxtb_rs/gxtb_ase.py");

    /// Ignore line comments so examples cannot satisfy a binding assertion.
    ///
    /// The scrapers below look for `wrap_pyfunction!(` and `#[pyfunction]` as
    /// plain text, so without this a commented-out registration — or one
    /// quoted in a doc comment — would still satisfy the wiring gate while
    /// `gxtb_rs.<name>` did not exist. The gate is about the CODE being there.
    fn uncomment(source: &str) -> String {
        source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn without_visibility(line: &str) -> &str {
        let line = line.trim_start();
        if let Some((_, rest)) = line.strip_prefix("pub(").and_then(|s| s.split_once(") ")) {
            rest
        } else {
            line.strip_prefix("pub ").unwrap_or(line)
        }
    }

    fn function_name(line: &str) -> Option<&str> {
        let function = without_visibility(line).strip_prefix("fn ")?;
        function
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .next()
    }

    /// Follow the out-of-line `mod` declarations in the Python binding tree.
    /// A source file in the directory is only relevant if the module declares it.
    fn python_code() -> String {
        fn visit(path: &Path, seen: &mut BTreeSet<PathBuf>, code: &mut String) {
            if !seen.insert(path.to_owned()) {
                return;
            }
            let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
                panic!("cannot read Python binding {}: {error}", path.display())
            });
            let source = uncomment(&source);
            code.push_str(&source);
            code.push('\n');
            let directory = path.parent().expect("binding module parent");
            let module_directory = if path.file_name().is_some_and(|name| name == "mod.rs") {
                directory.to_owned()
            } else {
                path.with_extension("")
            };
            let mut module_path = None;
            for line in source
                .lines()
                .filter(|line| !line.starts_with(char::is_whitespace))
            {
                if let Some(target) = line
                    .strip_prefix("#[path = \"")
                    .and_then(|s| s.strip_suffix("\"]"))
                {
                    module_path = Some(directory.join(target));
                }
                if let Some(name) = without_visibility(line)
                    .strip_prefix("mod ")
                    .and_then(|s| s.strip_suffix(';'))
                {
                    let child = module_path.take().unwrap_or_else(|| {
                        let file = module_directory.join(name).with_extension("rs");
                        if file.is_file() {
                            file
                        } else {
                            module_directory.join(name).join("mod.rs")
                        }
                    });
                    visit(&child, seen, code);
                }
            }
        }
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/python.rs");
        let mut code = String::new();
        visit(&source, &mut BTreeSet::new(), &mut code);
        code
    }

    /// Names exported by the PyO3 module: the `#[pyo3(name = "…")]` overrides
    /// plus the `wrap_pyfunction!(name, …)` registrations, which is what
    /// actually decides the Python-visible attribute set.
    fn python_exported_names() -> BTreeSet<String> {
        let source = uncomment(PYTHON_SOURCE);
        let mut names = BTreeSet::new();
        for chunk in source.split("wrap_pyfunction!(").skip(1) {
            if let Some(name) = chunk
                .split_once(',')
                .and_then(|(path, _)| path.trim().rsplit("::").next())
                && !name.is_empty()
                && name.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                names.insert(name.to_owned());
            }
        }
        for chunk in source.split("#[pyo3(name = \"").skip(1) {
            if let Some(close) = chunk.find('"') {
                names.insert(chunk[..close].to_string());
            }
        }
        names
    }

    /// `fn NAME` immediately after a `#[pyfunction]` attribute — the other
    /// half of clause (a): a registered name must also BE a `#[pyfunction]`,
    /// not merely wrapped.
    fn python_pyfunction_names() -> BTreeSet<String> {
        let source = python_code();
        let mut names = BTreeSet::new();
        for chunk in source.split("#[pyfunction]").skip(1) {
            if let Some(name) = chunk.lines().find_map(function_name) {
                names.insert(name.to_owned());
            }
        }
        names
    }

    /// Methods declared on the ASE class and its local imported mixins.
    fn ase_def_names() -> BTreeSet<String> {
        fn visit(directory: &Path, source: &str, class: &str, names: &mut BTreeSet<String>) {
            let marker = format!("\nclass {class}");
            let head = source.find(&marker).expect("ASE class declaration") + marker.len();
            let (bases, body) = if source[head..].starts_with('(') {
                balanced_parens(source, head).expect("ASE class bases")
            } else {
                assert!(source[head..].starts_with(':'));
                (String::new(), head)
            };
            for line in source[body..]
                .lines()
                .skip(1)
                .take_while(|line| line.is_empty() || line.starts_with(char::is_whitespace))
            {
                if let Some((name, _)) = line
                    .strip_prefix("    def ")
                    .and_then(|s| s.split_once('('))
                {
                    names.insert(name.to_owned());
                }
            }
            let bases: BTreeSet<_> = split_top_level(&bases)
                .iter()
                .map(|base| base.trim().to_owned())
                .collect();
            let mut lines = source.lines();
            while let Some(line) = lines.next() {
                let Some((module, imports)) = line
                    .strip_prefix("from .")
                    .and_then(|s| s.split_once(" import "))
                else {
                    continue;
                };
                if module.split('.').any(|part| {
                    part.is_empty() || !part.chars().all(|c| c.is_alphanumeric() || c == '_')
                }) {
                    continue;
                }
                let mut imports = imports.trim_start().to_owned();
                if imports.starts_with('(') {
                    while !imports.contains(')') {
                        imports.push(' ');
                        imports.push_str(lines.next().expect("ASE base-class import list").trim());
                    }
                    imports = balanced_parens(&imports, 0)
                        .expect("ASE base-class imports")
                        .0;
                }
                for item in imports.split(',').map(str::trim) {
                    let (definition, local) = item.split_once(" as ").unwrap_or((item, item));
                    if bases.contains(local) {
                        let path = directory
                            .join(module.replace('.', "/"))
                            .with_extension("py");
                        let mixin = std::fs::read_to_string(&path).unwrap_or_else(|error| {
                            panic!("cannot read ASE mixin {}: {error}", path.display())
                        });
                        visit(
                            path.parent().expect("ASE mixin parent"),
                            &mixin,
                            definition,
                            names,
                        );
                    }
                }
            }
        }
        let mut names = BTreeSet::new();
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("python/gxtb_rs");
        visit(&directory, ASE_SOURCE, "GxTB", &mut names);
        names
    }

    /// The string entries of the `implemented_properties = [ … ]` list.
    fn ase_implemented_properties() -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let Some(start) = ASE_SOURCE.find("implemented_properties = [") else {
            panic!("gxtb_ase.py has no `implemented_properties = [` list");
        };
        let rest = &ASE_SOURCE[start..];
        let close = rest
            .find(']')
            .expect("unterminated implemented_properties list in gxtb_ase.py");
        for chunk in rest[..close].split('"').skip(1).step_by(2) {
            names.insert(chunk.to_string());
        }
        names
    }

    /// The type stub as TEXT (Python, so the Rust build never sees it).
    const PYI_SOURCE: &str = include_str!("../python/gxtb_rs/gxtb_rs.pyi");
    /// The API reference as TEXT — the third place the feature table is written down.
    const API_SOURCE: &str = include_str!("../docs/interfaces.md");

    /// Split a parameter list on the commas that are at BRACKET DEPTH ZERO.
    ///
    /// A naive `split(',')` breaks `replication = [1, 1, 1]` (pyo3) and
    /// `Sequence[int] | None = ...` (the stub) into fragments, which would
    /// make the two lists "differ" for a reason that has nothing to do with
    /// the API.
    fn split_top_level(list: &str) -> Vec<String> {
        let mut items = Vec::new();
        let mut depth = 0i32;
        let mut current = String::new();
        for ch in list.chars() {
            match ch {
                '(' | '[' | '{' => {
                    depth += 1;
                    current.push(ch);
                }
                ')' | ']' | '}' => {
                    depth -= 1;
                    current.push(ch);
                }
                ',' if depth == 0 => {
                    items.push(std::mem::take(&mut current));
                }
                _ => current.push(ch),
            }
        }
        if !current.trim().is_empty() {
            items.push(current);
        }
        items
    }

    /// The PARAMETER NAMES of one parameter list, in order.
    ///
    /// Everything after the first `=` (a default) or `:` (a stub annotation)
    /// is dropped, and the bare `*` / `/` markers are skipped — this compares
    /// the names and their ORDER, which is what a keyword caller depends on.
    fn parameter_names(list: &str) -> Vec<String> {
        split_top_level(list)
            .iter()
            .filter_map(|item| {
                let item = item.trim();
                let head = item.split(['=', ':']).next().unwrap_or("").trim();
                if head.is_empty() || head == "*" || head == "/" {
                    return None;
                }
                Some(head.to_string())
            })
            .collect()
    }

    /// Take the text between the parenthesis that FOLLOWS `after` in `source`
    /// and its match, plus the byte offset just past the closing parenthesis.
    fn balanced_parens(source: &str, open_at: usize) -> Option<(String, usize)> {
        if source.as_bytes().get(open_at) != Some(&b'(') {
            return None;
        }
        let mut depth = 0i32;
        for (offset, ch) in source[open_at..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        let close = open_at + offset;
                        return Some((source[open_at + 1..close].to_string(), close + 1));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// `fn NAME` → the parameter names of its `#[pyo3(signature = (…))]`.
    ///
    /// The attribute is the AUTHORITY on the Python-visible signature (pyo3
    /// takes the names and defaults from it, not from the Rust parameter
    /// list), so it is what the stub has to agree with.
    fn python_signatures() -> std::collections::BTreeMap<String, Vec<String>> {
        let source = python_code();
        let mut signatures = std::collections::BTreeMap::new();
        const MARKER: &str = "#[pyo3(signature";
        let mut cursor = 0usize;
        while let Some(found) = source[cursor..].find(MARKER) {
            let declaration = source[cursor + found + MARKER.len()..].trim_start();
            let arguments = declaration
                .strip_prefix('=')
                .expect("missing assignment in a PyO3 signature")
                .trim_start();
            let open_at = source.len() - arguments.len();
            let Some((list, after)) = balanced_parens(&source, open_at) else {
                panic!("unterminated #[pyo3(signature = (…))] in src/python.rs");
            };
            // The `fn NAME` this attribute decorates is the next one.
            let name = source[after..]
                .lines()
                .find_map(function_name)
                .expect("a #[pyo3(signature)] attribute with no following `fn`")
                .to_owned();
            // A duplicate must FAIL here rather than overwrite. A merge that
            // keeps both sides' copy of a pyfunction duplicates the `.pyi`
            // entry the same way, and then the parity test below compares the
            // last of each and sees no disagreement -- the two duplicates
            // cancel. The build does not save us either: this module is behind
            // `#[cfg(feature = "python")]`, so a `check --all-targets` without
            // that feature never reaches the duplicate-definition error.
            if let Some(previous) = signatures.insert(name.clone(), parameter_names(&list)) {
                panic!(
                    "src/python.rs defines `{name}` TWICE (first {previous:?}); \
                     one of them is dead, and a duplicated `.pyi` entry would \
                     hide it from the signature parity check"
                );
            }
            cursor = after;
        }
        signatures
    }

    /// `def NAME(…)` → its parameter names, from the type stub.
    fn pyi_signatures() -> std::collections::BTreeMap<String, Vec<String>> {
        let mut signatures = std::collections::BTreeMap::new();
        let mut cursor = 0usize;
        while let Some(found) = PYI_SOURCE[cursor..].find("\ndef ") {
            let start = cursor + found + "\ndef ".len();
            let rest = &PYI_SOURCE[start..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let open_at = start + name.len();
            let Some((list, after)) = balanced_parens(PYI_SOURCE, open_at) else {
                panic!("unterminated `def {name}(` in gxtb_rs.pyi");
            };
            // The other half of the cancellation described in
            // `python_signatures`: a stub entry kept twice by a merge silently
            // shadowed the first, so only the surviving pair was compared.
            if let Some(previous) = signatures.insert(name.clone(), parameter_names(&list)) {
                panic!(
                    "gxtb_rs.pyi declares `def {name}(` TWICE (first {previous:?}); \
                     a type checker resolves the LAST one, so the earlier entry \
                     misstates the surface"
                );
            }
            cursor = after;
        }
        signatures
    }

    /// The `id` column of the API reference's three-surface feature table.
    fn readme_table_ids() -> BTreeSet<String> {
        const HEADING: &str = "Every feature, on all three surfaces";
        let start = API_SOURCE
            .lines()
            .position(|line| {
                let line = line.trim_start();
                line.starts_with('#') && line.trim_start_matches('#').trim() == HEADING
            })
            .expect("docs/interfaces.md is missing the three-surface feature heading");
        let mut ids = BTreeSet::new();
        let mut seen_table = false;
        for line in API_SOURCE.lines().skip(start + 1) {
            let line = line.trim();
            if !line.starts_with('|') {
                if seen_table {
                    break; // the table ended
                }
                continue;
            }
            seen_table = true;
            let first = line.trim_start_matches('|').split('|').next().unwrap_or("");
            let first = first.trim();
            if let Some(id) = first.strip_prefix('`').and_then(|s| s.strip_suffix('`')) {
                ids.insert(id.to_string());
            }
        }
        assert!(
            seen_table,
            "no markdown table follows the API reference feature heading"
        );
        ids
    }

    /// The keyword parameters of `GxTB.__init__`.
    fn ase_constructor_keywords() -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        // `def __init__(\n` — the MULTI-LINE signature, which is `GxTB`'s.
        // A bare `find("def __init__(")` lands on the no-ASE placeholder
        // `Calculator.__init__(self, *_args, **_kwargs)` defined earlier in
        // the file, whose signature has no keywords at all.
        let Some(start) = ASE_SOURCE.find("def __init__(\n") else {
            panic!("gxtb_ase.py has no multi-line `def __init__(`");
        };
        let rest = &ASE_SOURCE[start..];
        let close = rest
            .find("):")
            .expect("unterminated __init__ signature in gxtb_ase.py");
        for line in rest[..close].lines().skip(1) {
            let line = line.trim();
            let name: String = line
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                names.insert(name);
            }
        }
        names
    }

    /// Every warning must also be in `messages`, and in the same wording —
    /// the CLI prints `messages`, Python reads `warnings`, and a warning that
    /// exists in only one of them is exactly the drift `ReportLog` removes.
    #[test]
    fn report_log_warnings_are_a_subset_of_messages() {
        let mut log = ReportLog::new();
        log.say("plain");
        log.warn("WARNING something");
        log.say("more");
        assert_eq!(log.warnings(), ["WARNING something".to_string()]);
        for warning in log.warnings() {
            assert!(
                log.messages().contains(warning),
                "warning {warning:?} is not in the message log"
            );
        }
        assert_eq!(log.messages().len(), 3);
        let (messages, warnings) = log.into_parts();
        assert_eq!(messages.len(), 3);
        assert_eq!(warnings.len(), 1);
    }

    /// The `rust_entry` paths resolve AND are the ones the registry names.
    ///
    /// A string field naming a `pub fn` is a promise a test can keep only by
    /// making the compiler check it: naming each item here fails to BUILD if
    /// the path is wrong, was renamed, or lost its visibility — which is what
    /// happened to `output::molden::write_molden` (`pub(crate)`, so it was
    /// never a library API) and is why the registry now names the public
    /// wrapper. Methods, fields and associated items that cannot be written as
    /// a value expression are covered by the surface tests above instead.
    ///
    /// Resolvability alone is not enough, though. This list was a HAND-KEPT
    /// parallel copy, and it drifted exactly as such lists do: the `dc` row
    /// said `dc::run_dc` while both surfaces call `dc::dc_report`, and the
    /// test passed because it referenced both. So
    /// [`rust_entry_references_match_the_registry`] scrapes the `let _ =
    /// crate::…;` paths back out of this function's own source and asserts
    /// every one of them is a registry `rust_entry` — a reference to something
    /// the registry does not name now fails.
    #[test]
    fn rust_entries_resolve() {
        let _ = crate::scf::mulliken_atomic_charges;
        let _ = crate::calculator::periodic_stress;
        let _ = crate::periodic::Lattice::with_periodicity;
        let _ = crate::hessian::analytic_hessian;
        let _ = crate::hessian::harmonic_analysis;
        let _ = crate::vibrational::vibrational_analysis;
        let _ = crate::response::static_polarizability;
        let _ = crate::response::pauli::pauli_spin_susceptibility;
        let _ = crate::spin::spin_orbit_scf::spin_orbit_scf;
        let _ = crate::spin::g_tensor::g_tensor;
        let _ = crate::spin::magnetoelectric::magnetoelectric_response;
        let _ = crate::spin::magneto_optical::magneto_optical_response;
        let _ = crate::response::spinor_polarizability::spin_orbit_dynamic_polarizability;
        let _ = crate::spin::broken_symmetry::broken_symmetry_exchange;
        let _ = crate::magnetic::optical_activity::optical_activity;
        let _ = crate::magnetic::roa::raman_optical_activity;
        let _ = crate::spin::spin_orbit_scf::dzyaloshinskii_moriya;
        let _ = crate::spin::spin_orbit_scf::magnetic_anisotropy;
        let _ = crate::response::dynamic_beta::dynamic_first_hyperpolarizability;
        let _ = crate::response::excitations;
        let _ = crate::response::excited_state_gradient;
        let _ = crate::response::excited_hessian::excited_state_hessian;
        let _ = crate::integrals::restricted_open_shell_gradient;
        let _ = crate::response::mrsf::tda::mrsf_states;
        let _ = crate::response::mrsf::gradient::mrsf_gradient;
        let _ = crate::response::mrsf::hessian::mrsf_hessian;
        let _ = crate::response::mrsf::hessian::restricted_open_shell_hessian;
        let _ = crate::spin::generalized_ks::molecular_gks;
        let _ = crate::spin::generalized_ks::molecular_gks_hessian;
        let _ = crate::spin::generalized_ks::MolecularGksResult::spin_weights;
        let _ = crate::response::stability::stabilize;
        let _ = crate::magnetic::ecd::td_ecd;
        let _ = crate::magnetic::cd_spectrum::broaden_ecd;
        let _ = crate::magnetic::nmr_spectrum::broaden_nmr;
        let _ = crate::magnetic::vcd::vibrational_circular_dichroism;
        let _ = crate::response::static_hyperpolarizability;
        let _ = crate::response::dynamic_hyperpolarizability::dynamic_second_hyperpolarizability;
        let _ = crate::response::derivatives::response_derivatives;
        let _ = crate::anharmonic::anharmonic_report;
        let _ = crate::magnetic::hyperfine_couplings;
        let _ = crate::optimizer::optimize_periodic_fixed_cell::<
            fn(&crate::molecule::Molecule) -> crate::error::Result<(f64, Vec<[f64; 3]>)>,
        >;
        let _ = crate::optimizer::optimize_periodic_variable_cell::<
            fn(
                &crate::molecule::Molecule,
            ) -> crate::error::Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
        >;
        let _ = crate::elastic::analytic_elastic_constants;
        let _ = crate::elastic::elastic_constants;
        let _ = crate::elastic::third_order::third_order_elastic_report;
        let _ = crate::elastic::third_order::analytic_third_order_elastic_constants;
        let _ = crate::elastic::third_order::fourth_order_elastic_report;
        let _ = crate::phonon::band::phonon_grid_report;
        let _ = crate::phonon::band::phonon_band_report;
        let _ = crate::phonon::nac::model_born_charges;
        let _ = crate::phonon::cubic::periodic_cubic_force_constant_report;
        let _ = crate::phonon::gruneisen::gruneisen_report;
        let _ = crate::periodic::band_report::bands_and_dos;
        let _ = crate::output::molden::write_molden_wavefunction;
        let _ = crate::output::orbitals::orbital_report_for_run;
        let _ = crate::output::orbitals::write_orbital_report_json;
        let _ = crate::dfpt::report::dielectric_tensor_report;
        let _ = crate::dfpt::quantum_metric::quantum_metric_report;
        let _ = crate::dfpt::report::periodic_beta_report;
        let _ = crate::dfpt::field_raman::periodic_raman_report;
        let _ = crate::dfpt::report::dielectric_at_q_report;
        let _ = crate::dfpt::report::born_charges_dfpt_report;
        let _ = crate::dfpt::report::berry_polarization_report;
        let _ = crate::dfpt::report::quantum_hall_report;
        let _ = crate::dfpt::report::effective_mass_report;
        let _ = crate::dfpt::report::transport_report;
        let _ = crate::dfpt::berry_dipole::berry_dipole_report;
        let _ = crate::dfpt::report::wannier_flow_report;
        let _ = crate::dc::dc_report;
        // These two take `impl AsRef<Path>`, so their bare paths are neither
        // turbofishable nor coercible to one fn pointer. A never-called
        // closure still forces the compiler to resolve and typecheck them,
        // which is all this test is after.
        let _solvation_entries = |dir: &str, name: &str| {
            let _ = crate::solvation::SolvationRequest::from_solvent_name(dir, name);
            let _ = crate::solvation::SolvationRequest::cpcmx_from_spec(dir, name, None);
        };
        let _ = crate::nn::consistent_calculate;
        let _ = crate::nn::consistent_analytic_hessian;
        let _ = crate::nn::consistent_periodic_calculate;
        let _ = crate::nn::consistent_vibrational_analysis;
        let _ = crate::features::feature_registry;
        let _ = crate::cli::run_cli;
        let _ = crate::response::raman::analytic_raman_tensor;
        let _ = crate::response::assembly_2np1::third_derivative;
        let _ = crate::dfpt::thermodynamic::occupation_response_from_bands;
        let _ = crate::dfpt::generalized::spectral::SpectralPropagator::thermal;
        let _ = crate::dfpt::generalized::spectral::SpectralPropagator::thermal_pair;
        let _ = crate::dfpt::generalized::screened::solve_source;
        // An audit: the cross-check below only proved `referenced ⊆ declared`,
        // so a registry row naming a function that does not exist passed both
        // registry tests — nothing forced the row into this list. Twenty rows
        // were in exactly that state, including all four wired.
        // The reverse inclusion is now asserted, so a new row must appear here
        // and therefore must compile.
        let _ = crate::calculator::properties::electronic_structure_report;
        let _ = crate::calculator::EnergyBreakdown::free_energy;
        let _ = crate::calculator::GxtbCalculator::calculate;
        let _ = crate::conceptual::conceptual_dft_report;
        let _ = crate::conceptual::spin::spin_conceptual_report;
        let _ = crate::elastic::eos::equation_of_state;
        let _ = crate::elastic::moduli::elastic_moduli_report;
        let _ = crate::elastic::christoffel::christoffel_report;
        let _ = crate::phonon::qha::quasi_harmonic_report;
        let _ = crate::phonon::crystal_ir::crystal_ir_report;
        let _ = crate::dfpt::elph::electron_phonon_report_for;
        let _ = crate::dfpt::electrostriction::electrostriction;
        let _ = crate::elastic::piezo_higher::piezo_strain_derivative;
        let _ = crate::magnetic::magnetic_field_scf;
        let _ = crate::magnetic::magnetic_field_gradient;
        let _ = crate::multipole::molecular_multipole;
        let _ = crate::multipole::molecular_multipole_gradient;
        let _ = crate::phonon::cubic::periodic_cubic_force_constants_for;
        let _ = crate::phonon::dielectric::static_dielectric_tensor;
        let _ = crate::phonon::quartic::periodic_quartic_force_constant_report;
        let _ = crate::phonon::quartic::periodic_quartic_force_constants_for;
        let _ = crate::phonon::thermo::phonon_thermodynamics_report;
        let _ = crate::response::orbital_response::frontier_gap_gradient;
        let _ = crate::response::orbital_response::orbital_energy_gradients;
        let _ = crate::response::taylor_response::taylor_response;
        let _ = crate::calculator::streamed_gradient;
        let _ = crate::response::quartic_force::analytic_quartic_force_constants_tensor_report;
        // Wired (the three surface-wiring tracks of this delivery).
        let _ = crate::elastic::piezo::piezoelectric_tensor;
        let _ = crate::magnetic::magnetizability;
        let _ = crate::magnetic::magnetizability_geometry_gradient;
        let _ = crate::magnetic::hypermagnetizability;
        let _ = crate::magnetic::cotton_mouton_hypermagnetizability;
        let _ = crate::magnetic::faraday_terms;
        let _ = crate::magnetic::td_ecd_giao;
        let _ = crate::spin::magnon::magnon_susceptibility;
        let _ = crate::spin::collinear::local_spin_susceptibility;
        let _ = crate::spin::coupling::fermi_contact_couplings;
        // Wired (design §8.3 and §9.2).
        let _ = crate::spin::coupling::spin_spin_couplings;
        let _ = crate::magnetic::nmr_shieldings;
        let _ = crate::magnetic::periodic::converse_nmr_shieldings_with_options;
        let _ = crate::response::dynamic_polarizability::dynamic_polarizability;
        let _ = crate::response::lanczos_spectrum::lanczos_spectrum;
        // Wired (periodic DC, the DC stress, and the three
        // molecular ANALYTIC response tensors).
        let _ = crate::dc::periodic_dc_report;
        let _ = crate::dc::dc_stress_report;
        let _ = crate::response::hyper_raman::hyper_raman_report;
        let _ = crate::response::quartic_force::analytic_quartic_force_constants_report;
        let _ = crate::response::slot_spec::mixed_derivatives;
        let _ = crate::response::cubic_force::analytic_cubic_force_constants_report;
        let _ = crate::response::cubic_force::analytic_cubic_force_constants_along;
        let _ = crate::response::cubic_force::analytic_cubic_force_constants_block;
        // Wired in the high-order nuclear-derivative wave: the quartic BLOCK
        // route on all three surfaces.
        let _ = crate::response::quartic_force::analytic_quartic_force_constants_block;
        // Wired in the vibronic wave: anharmonic intensities, excited-state
        // optimization, Franck-Condon.
        let _ = crate::anharmonic::intensities::anharmonic_intensities;
        let _ = crate::response::excited_optimize::optimize_excited_state;
        let _ = crate::vibronic::franck_condon_spectrum;
        let _ = crate::vibronic::molecular_vibronic_absorption;
        let _ = crate::dfpt::hall_crystal::crystal_hall_conductivity;
        // Wired in the X-ray wave: EXAFS, and the XANES refusal that is the
        // honest deliverable of a valence-only model.
        let _ = crate::xafs::exafs_spectrum;
        let _ = crate::floquet::FrozenFloquetModel::solve;
        let _ = crate::floquet::FrozenFloquetModel::solve_periodic;
        let _ = crate::floquet::FrozenFloquetModel::propagate_with_bath;
        let _ = crate::floquet::geometry::along_pattern;
        let _ = crate::floquet::scc::periodic_scc;
        let _ = crate::nexafs::nexafs_spectrum;
        let _ = crate::virtual_orbitals::ionic_virtual_orbitals;
        let _ = crate::virtual_orbitals::extended::extended_excitations;
        let _ = crate::virtual_orbitals::extended::extended_excited_gradient;
        let _ = crate::virtual_orbitals::extended::extended_excited_hessian;
        let _ = crate::virtual_orbitals::ionic_spin_orbit_excitations;
        let _ = crate::virtual_orbitals::ionic_two_component_excitations;
        let _ = crate::magnetic::faraday_curie_with_options;
        let _ = crate::magnetic::molecular_faraday_curie;
        let _ = crate::virtual_orbitals::ionic_parent_excitations;
        let _ = crate::virtual_orbitals::derivatives::ionic_energy_gradient;
        let _ = crate::virtual_orbitals::derivatives::ionic_energy_hessian;
        let _ = crate::virtual_orbitals::IonicVirtualOrbitals::optical_excitations;
        let _ = crate::xafs::xanes_refusal;
        // Wired (the reported Hessian / frequency entries).
        let _ = crate::hessian::analytic_hessian_report;
        let _ = crate::hessian::harmonic_analysis_report;
        // Registered NotWired (design §9.3 (the commensurate lab-frame spin spiral) and §8.6 §8.6 step 1).
        let _ = crate::spin::noncollinear::lab_frame_spiral_energy;
        let _ = crate::magnetic::synthetic_tb::orbital_magnetization_tb;
        let _ = crate::magnetic::commensurate::periodic_magnetic_scf;
        let _ = crate::magnetic::periodic::projected_direct_nmr_shieldings;
        type FixedCellObjective = fn(&crate::Molecule) -> crate::Result<(f64, Vec<[f64; 3]>)>;
        type VariableCellObjective =
            fn(&crate::Molecule) -> crate::Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>;
        let _ = crate::optimizer::optimize_periodic_fixed_cell::<FixedCellObjective>;
        let _ = crate::optimizer::optimize_periodic_variable_cell::<VariableCellObjective>;
        type CpcmxConstructor = fn(
            crate::parameters::ParameterSource,
            &str,
            Option<&str>,
        ) -> crate::Result<crate::solvation::SolvationRequest>;
        type AlpbConstructor = fn(
            crate::parameters::ParameterSource,
            &str,
        ) -> crate::Result<crate::solvation::SolvationRequest>;
        let _ = crate::solvation::SolvationRequest::cpcmx_from_spec as CpcmxConstructor;
        let _ = crate::solvation::SolvationRequest::from_solvent_name as AlpbConstructor;
        let _ = crate::spin::generalized_ks::molecular_gks_with_soc;
        let _ = crate::spin::generalized_ks::periodic_gks;
        let _ = crate::spin::generalized_ks::periodic_gks_with_stress;
        let _ = crate::integrals::periodic_roks;
        let _ = crate::spin::generalized_ks::periodic_gks_orbital_magnetization;
        // Two rows name a FIELD rather than a function, so there is no path to
        // take. A never-called closure that touches the field still forces the
        // compiler to resolve it, which is all this test wants; they are named
        // in `FIELD_ENTRIES` below so the reverse inclusion knows about them.
        let _field_entries =
            |result: &crate::calculator::CalculationResult,
             options: &crate::integrals::GeneratedScfOptions| {
                let _ = &result.dipole;
                let _ = &options.electric_field;
                let _ = &options.force_unrestricted;
            };
        // The six design §2.2 response-solver controls are FIELDS of one struct
        // (same reason as above: a field has no path to take). Touching each
        // by name makes a renamed field a COMPILE error here rather than a
        // silently stale registry row.
        let _solver_control_entries = |config: &crate::response::ResponseSolverConfig| {
            let _ = &config.max_iterations;
            let _ = &config.tolerance;
            let _ = &config.accept_residual;
            let _ = &config.divergence_factor;
            let _ = &config.min_denominator;
            let _ = &config.preconditioner_floor;
        };
    }

    /// Every `let _ = crate::X;` in [`rust_entries_resolve`] is a registry
    /// `rust_entry`. Closes the gap that let the `dc` row name `run_dc` while
    /// the surfaces called `dc_report`: the compiler checks that the paths
    /// EXIST, and this checks that they are the RIGHT ones.
    #[test]
    fn rust_entry_references_match_the_registry() {
        const SELF_SOURCE: &str = include_str!("features.rs");
        let body = SELF_SOURCE
            .split("fn rust_entries_resolve() {")
            .nth(1)
            .expect("rust_entries_resolve is defined in this file");
        let body = &body[..body
            .find(
                "
    }",
            )
            .expect("unterminated test body")];
        let declared: BTreeSet<&str> = feature_registry()
            .iter()
            .map(|feature| feature.rust_entry)
            .collect();
        let mut referenced = 0usize;
        // Owned, because `path` below borrows a loop-local `String`.
        let mut scraped: BTreeSet<String> = BTreeSet::new();
        for chunk in body.split("let _ = crate::").skip(1) {
            let path: String = chunk
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == ':')
                .collect();
            let path = path.trim_end_matches(':');
            assert!(
                declared.contains(path),
                "rust_entries_resolve references crate::{path}, which no \
                 FeatureSpec names as its rust_entry (registry: {declared:?})"
            );
            scraped.insert(path.to_string());
            referenced += 1;
        }
        // THE REVERSE INCLUSION. Without it the test proved only
        // that every path written here is a registry entry — not that every
        // registry entry is written here — so a row could name a function
        // that does not exist and never be compiled. Twenty rows were in that
        // state. `FIELD_ENTRIES` are the rows naming a struct FIELD, which has
        // no path to take and is resolved by the closure in
        // `rust_entries_resolve` instead.
        const FIELD_ENTRIES: &[&str] = &[
            "calculator::CalculationResult::dipole",
            "integrals::GeneratedScfOptions::electric_field",
            "integrals::GeneratedScfOptions::force_unrestricted",
            // The six design §2.2 response-solver controls, resolved by
            // `_solver_control_entries` in `rust_entries_resolve`.
            "response::ResponseSolverConfig::max_iterations",
            "response::ResponseSolverConfig::tolerance",
            "response::ResponseSolverConfig::accept_residual",
            "response::ResponseSolverConfig::divergence_factor",
            "response::ResponseSolverConfig::min_denominator",
            "response::ResponseSolverConfig::preconditioner_floor",
        ];
        let mut unchecked: Vec<&str> = declared
            .iter()
            .copied()
            .filter(|entry| !scraped.contains(*entry) && !FIELD_ENTRIES.contains(entry))
            .collect();
        unchecked.sort_unstable();
        assert!(
            unchecked.is_empty(),
            "these registry rust_entry values are never compile-checked, so a row naming a \
             function that does not exist would pass this suite: {unchecked:?}. Add a \
             `let _ = crate::<path>;` to rust_entries_resolve (or, for a struct field, extend \
             the closure there and list it in FIELD_ENTRIES)"
        );
        for entry in FIELD_ENTRIES {
            assert!(
                declared.contains(entry),
                "FIELD_ENTRIES names {entry:?}, which is no longer a registry rust_entry; a \
                 stale exemption hides a real gap"
            );
        }

        // A floor, so the scrape cannot silently match nothing.
        assert!(
            referenced >= 20,
            "only {referenced} rust_entry references scraped; the parser or the \
             test body changed shape"
        );
    }

    #[test]
    fn feature_ids_are_unique() {
        let mut seen = BTreeSet::new();
        for feature in feature_registry() {
            assert!(
                seen.insert(feature.id),
                "duplicate feature id {:?} in the registry",
                feature.id
            );
        }
    }

    /// design §11c (the surface-parity gate) (a): every declared `python_name` really is a
    /// `#[pyfunction]` AND is registered on the module.
    #[test]
    fn every_python_name_is_a_pyfunction() {
        let exported = python_exported_names();
        let defined = python_pyfunction_names();
        // NON-VACUITY: a scraper that stops matching (a renamed macro, a
        // reformatted attribute) would otherwise turn every assertion below
        // into a loud failure only if the registry is non-empty. Say the
        // floor out loud so the FAILURE names the scraper, not the feature.
        assert!(
            defined.len() >= 20 && exported.len() >= 20,
            "the src/python.rs scrapers collapsed ({} #[pyfunction], {} exported) \
             — the marker text no longer matches the source",
            defined.len(),
            exported.len()
        );
        for feature in feature_registry() {
            let Some(name) = feature.python_name else {
                continue;
            };
            assert!(
                defined.contains(name),
                "feature {:?} declares python_name {name:?}, but src/python.rs has no \
                 `#[pyfunction] fn {name}` (defined: {defined:?})",
                feature.id
            );
            assert!(
                exported.contains(name),
                "feature {:?} declares python_name {name:?}, but src/python.rs never \
                 calls `wrap_pyfunction!({name}, …)`, so `gxtb_rs.{name}` does not exist",
                feature.id
            );
        }
    }

    /// design §11c (the surface-parity gate) (b): every declared `ase_name` is either an ASE
    /// property the calculator implements or a `GxTB` method.
    #[test]
    fn every_ase_name_is_a_method_or_property() {
        let defs = ase_def_names();
        let properties = ase_implemented_properties();
        assert!(
            defs.len() >= 20 && !properties.is_empty(),
            "the gxtb_ase.py scrapers collapsed ({} defs, {} properties)",
            defs.len(),
            properties.len()
        );
        for feature in feature_registry() {
            let Some(name) = feature.ase_name else {
                continue;
            };
            assert!(
                defs.contains(name) || properties.contains(name),
                "feature {:?} declares ase_name {name:?}, but gxtb_ase.py has neither \
                 `def {name}` nor {name:?} in implemented_properties",
                feature.id
            );
        }
    }

    /// The type stub's parameter lists match `src/python.rs`, name for name
    /// and in order (surface completion / an audit).
    ///
    /// `python/gxtb_rs/gxtb_rs.pyi` is what every downstream type checker
    /// reads, and it is a hand-kept parallel copy of the `#[pyo3(signature =
    /// (…))]` attributes — the exact shape of thing that drifts. It already
    /// had: five entry points typed `(*args: Any, **kwargs: Any)`, which is a
    /// stub that type-checks every call including the wrong ones. This test
    /// makes the copy machine-checked, so the stub cannot silently fall behind
    /// a renamed or reordered keyword again.
    /// Every REGISTERED `#[pyfunction]` has a stub, signature or not.
    ///
    /// [`pyi_signatures_match_the_pyo3_signatures`] compares only the
    /// functions carrying a `#[pyo3(signature = (…))]` attribute, so an export
    /// with none is invisible to it: `train_cli_main` was registered, exported
    /// and absent from the stub the whole time (a review,
    /// F8). This scrapes the REGISTRATION list instead, which is what the
    /// module actually exposes.
    #[test]
    fn every_registered_pyfunction_has_a_stub() {
        let registered = python_exported_names();
        assert!(
            registered.len() >= 40,
            "the registration scraper collapsed ({} found)",
            registered.len()
        );
        let missing: Vec<&str> = registered
            .iter()
            .map(String::as_str)
            // A name with an underscore is a hook of the module, not an export.
            .filter(|name| !name.starts_with('_'))
            .filter(|name| !PYI_SOURCE.contains(&format!("def {name}(")))
            .collect();
        assert!(
            missing.is_empty(),
            "these functions are registered on the Python module but have no `def …(` in \
                gxtb_rs.pyi, so a caller gets an untyped export and the signature gate cannot \
                see them: {missing:?}"
        );
    }

    #[test]
    fn split_binding_definitions_signatures_and_registrations_are_all_visible() {
        let definitions = python_pyfunction_names();
        let exported = python_exported_names();
        let signatures = python_signatures();
        // An imported module, an explicit nested path, and a qualified macro.
        for name in [
            "ionic_energy_gradient",
            "floquet_scc",
            "molecular_mcd_curie",
        ] {
            assert!(definitions.contains(name), "module definition {name}");
            assert!(exported.contains(name), "module export {name}");
            assert!(
                signatures.get(name).is_some_and(|args| !args.is_empty()),
                "module signature {name}"
            );
        }
        let methods = ase_def_names();
        // Direct class, imported mixin, and a method inherited through two mixins.
        for name in ["get_hessian_report", "get_gks", "get_floquet_surface"] {
            assert!(methods.contains(name), "ASE method {name}");
        }
    }

    #[test]
    fn pyi_signatures_match_the_pyo3_signatures() {
        let rust = python_signatures();
        let stub = pyi_signatures();
        assert!(
            rust.len() >= 20,
            "the #[pyo3(signature)] scraper collapsed ({} found)",
            rust.len()
        );
        assert!(
            stub.len() >= 20,
            "the gxtb_rs.pyi `def` scraper collapsed ({} found)",
            stub.len()
        );
        let mut compared = 0usize;
        for (name, expected) in &rust {
            let Some(actual) = stub.get(name) else {
                panic!(
                    "src/python.rs exports `{name}` with a pyo3 signature, but \
                     gxtb_rs.pyi has no `def {name}(`"
                );
            };
            assert_eq!(
                expected, actual,
                "gxtb_rs.pyi and src/python.rs disagree on the parameters of \
                 `{name}`:\n  src/python.rs: {expected:?}\n  gxtb_rs.pyi:   {actual:?}"
            );
            compared += 1;
        }
        assert!(
            compared >= 20,
            "only {compared} signatures were compared; the scrapers no longer \
             agree on what a function is"
        );
        // The stub must also COVER the registry: a feature reachable from
        // Python with no stub entry reads as "unknown attribute" to a type
        // checker, which is worse than an untyped stub.
        for feature in feature_registry() {
            let Some(name) = feature.python_name else {
                continue;
            };
            assert!(
                stub.contains_key(name),
                "feature {:?} declares python_name {name:?}, but gxtb_rs.pyi has \
                 no `def {name}(`",
                feature.id
            );
        }
        // And nothing typed `*args`/`**kwargs` may come back: those parse to
        // parameter names `*args`/`**kwargs` here, which no pyo3 signature can
        // produce, so a regression would surface as a mismatch — except for a
        // function with no pyo3 signature at all, which this catches.
        for (name, parameters) in &stub {
            assert!(
                !parameters.iter().any(|p| p.starts_with('*')),
                "gxtb_rs.pyi types `{name}` as (*args, **kwargs); write the \
                 parameters out, they are in the #[pyo3(signature)] attribute"
            );
        }
    }

    /// The API reference's three-surface table lists every Wired feature id.
    ///
    /// The table is the first place a user looks for "is X reachable from
    /// Python?", and it was hand-written: a feature added to the registry
    /// would not appear there, and one removed would linger. The `id` column
    /// exists so this can be checked rather than reviewed.
    #[test]
    fn readme_table_lists_every_wired_feature() {
        let listed = readme_table_ids();
        let wired: BTreeSet<String> = feature_registry()
            .iter()
            .filter(|feature| feature.status.is_wired())
            .map(|feature| feature.id.to_string())
            .collect();
        let missing: Vec<&String> = wired.difference(&listed).collect();
        assert!(
            missing.is_empty(),
            "docs/interfaces.md's three-surface table does not list these Wired \
             features: {missing:?}"
        );
        let stale: Vec<&String> = listed.difference(&wired).collect();
        // A NotWired id may appear (the table says so explicitly); anything
        // else in the table is not a registered feature at all.
        let registered: BTreeSet<String> = feature_registry()
            .iter()
            .map(|feature| feature.id.to_string())
            .collect();
        for id in stale {
            assert!(
                registered.contains(id),
                "docs/interfaces.md's table lists {id:?}, which is not a registered feature"
            );
        }
    }

    /// The `ase_name: None` rows are the constructor-keyword options, and each
    /// really is a `GxTB(...)` keyword — so "None" never means "forgotten".
    #[test]
    fn constructor_option_features_are_init_keywords() {
        let keywords = ase_constructor_keywords();
        for id in constructor_option_features() {
            let feature = feature_registry()
                .iter()
                .find(|feature| feature.id == *id)
                .unwrap_or_else(|| panic!("constructor option {id:?} is not registered"));
            assert!(
                feature.ase_name.is_none(),
                "constructor option {id:?} also declares ase_name {:?}; pick one",
                feature.ase_name
            );
            assert!(
                keywords.contains(*id),
                "constructor option {id:?} is not a `GxTB.__init__` keyword in \
                 gxtb_ase.py (keywords: {keywords:?})"
            );
        }
        // The converse: a Wired row with no ase_name MUST be either a
        // constructor keyword or a declared non-ASE feature. Anything else is
        // an ASE gap wearing an empty column.
        for feature in feature_registry() {
            if feature.status.is_wired() && feature.ase_name.is_none() {
                let declared = constructor_option_features().contains(&feature.id)
                    || non_ase_features().iter().any(|(id, _)| *id == feature.id);
                assert!(
                    declared,
                    "feature {:?} is Wired with no ase_name but appears in neither \
                     constructor_option_features() nor non_ase_features()",
                    feature.id
                );
            }
        }
    }

    /// Every [`non_ase_features`] row names a registered feature, states a
    /// real reason, and is NOT also a constructor option — the two escape
    /// hatches for an absent `ase_name` must stay disjoint, or "which one is
    /// it" becomes unanswerable.
    #[test]
    fn non_ase_features_are_registered_and_justified() {
        for (id, reason) in non_ase_features() {
            let feature = feature_registry()
                .iter()
                .find(|feature| feature.id == *id)
                .unwrap_or_else(|| panic!("non-ASE feature {id:?} is not registered"));
            assert!(
                feature.ase_name.is_none(),
                "non-ASE feature {id:?} also declares ase_name {:?}",
                feature.ase_name
            );
            assert!(
                reason.len() > 40 && !reason.to_ascii_lowercase().contains("todo"),
                "non-ASE feature {id:?} has a stub reason {reason:?}"
            );
            assert!(
                !constructor_option_features().contains(id),
                "feature {id:?} is listed as BOTH a constructor option and a \
                 non-ASE feature"
            );
        }
    }

    /// A `NotWired` row must say WHY, and must not claim surfaces it lacks.
    #[test]
    fn not_wired_entries_carry_a_concrete_reason() {
        for feature in feature_registry() {
            let WiringStatus::NotWired { reason } = feature.status else {
                continue;
            };
            assert!(
                reason.len() > 40,
                "feature {:?} is NotWired with a stub reason {reason:?}; say what is \
                 missing and why",
                feature.id
            );
            assert!(
                !reason.to_ascii_lowercase().contains("todo"),
                "feature {:?}: 'TODO' is not a reason",
                feature.id
            );
        }
    }

    /// design §11c: the `NotWired` census, PRINTED. Zero is the final
    /// acceptance condition, so the number is visible on every run rather
    /// than buried in a review.
    #[test]
    fn report_not_wired_census() {
        let total = feature_registry().len();
        let not_wired: Vec<&FeatureSpec> = feature_registry()
            .iter()
            .filter(|feature| !feature.status.is_wired())
            .collect();
        println!(
            "feature registry: {total} features, {} NotWired",
            not_wired.len()
        );
        for feature in &not_wired {
            let WiringStatus::NotWired { reason } = feature.status else {
                unreachable!("filtered above");
            };
            println!("  NotWired {:<20} — {reason}", feature.id);
        }
        // `not_wired_count()` runs the SAME filter over the SAME registry, so
        // on its own this comparison can never fail — it pins the accessor,
        // not the census. Pin the NUMBER too (the `silent.len() == 13`
        // pattern in `response::perturbation`): the design notes 11c's acceptance
        // condition is ZERO, so this count may only ever move deliberately,
        // and a feature that quietly regressed to `NotWired` must fail here.
        assert_eq!(not_wired.len(), not_wired_count());
        assert!(
            not_wired.is_empty(),
            "the feature registry contains an unverified public route"
        );
    }
}
