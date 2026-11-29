// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §9.1 (collinear spin response) — the LOCAL static spin susceptibility
//! `χ_spin(A,A') = ∂m_A/∂h_{A'}`, gated through the **public** API.
//!
//! # What this file adds, and what it deliberately does not repeat
//!
//! The implementation is [`gxtb_rs::spin::collinear`] (landed in the design an earlier change).
//! Its unit gates live next to it and cover the closed-shell and open-shell
//! identities, the operator-level sum rule (bit-identical to the overlap), the
//! `Perturbation` seam and two of the three refusals. This file is the
//! integration layer, and it carries the four statements those gates cannot
//! make:
//!
//! * **the public surface itself** — `gxtb_rs::spin::local_spin_susceptibility`
//!   reached the way a caller reaches it, returning the shell-resolved matrix
//!   AND the `nat × nat` atom contraction design §9.1 asks for;
//! * **an open-shell RADICAL fixture** (planar CH₃, doublet) beside the water
//!   cation the unit gates use — a different spin structure (one unpaired
//!   electron on a π orbital, three equivalent H) exercising the `PerSpin`
//!   route;
//! * **the `kT > 0` typed refusal**, which design §9.1 names explicitly and
//!   which nothing in the tree asserted before;
//! * **the finite-field UHF gate re-derived through a public
//!   [`LocalSpinFieldPotential`]** — the spin-sign-mirrored twin of
//!   `gxtb_rs::FixedShellPotential` (`F^α += h·popmap`, `F^β −= h·popmap`)
//!   written here, in test code, because design §15 forbids a production finite
//!   difference. It is an INDEPENDENT transcription of the mirrored potential
//!   from the crate-internal one, so the two cannot agree by sharing a bug.
//!
//! # The kernel, and why the charge legs cancel
//!
//! The response runs through the crate's unified solver
//! (`response::solver::solve`) on the coupled UCPHF system, whose kernel action
//! is `hessian::cpscf_uhf::ucphf_analytic_kernel_apply`. For a CLOSED-SHELL
//! reference that system is built at `(P/2, P/2)` with equal spin Focks — the
//! design §9.1 triplet route. The right-hand side is mirrored, `R^α = +[Cᵀ h C]`,
//! `R^β = −[Cᵀ h C]`, so the density image entering the kernel is
//! `(δP^α, δP^β) = (+ΔP, −ΔP)`: every channel that sees only the TOTAL density
//! (the Mulliken charge legs, AES, D4, the shell λ level shift) receives
//! `δP^α + δP^β = 0` and drops out algebraically, leaving the `W`-spin
//! magnetization channel and the same-spin exchange. That is design §9.1's
//! "the charge legs cancel", and the falsifier for a leak is the sum rule
//! below: a surviving charge leg would not respect `Σ_{A'} χ(A,A') = 0`.
//!
//! # Measured (release, `data/parameters`) — see each test for its gate
//!
//! ```text
//!   water (RHF triplet)   max|χ| 3.635459e0   Σ 1.332e-15   sym 2.498e-16
//!   CH3 (UHF per-spin)    printed by the test, gates below
//! ```

use gxtb_rs::error::GxtbError;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::spin::collinear::{
    SpinReference, local_spin_susceptibility, local_spin_susceptibility_with_config,
    shell_spin_field_ao_operator, uniform_spin_magnetizability,
};
use gxtb_rs::spin::noncollinear::{NoncollinearExchangeRoute, extract_core_hamiltonian};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState,
    GxtbCalculator, KT_PER_KELVIN, Molecule, ParameterStore, ScfOptions, UnrestrictedScfInput,
    UnrestrictedScfPotential, mulliken_shell_populations, run_unrestricted_scf_with_potential,
};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

/// Slightly distorted planar CH₃ radical (bohr), doublet — design §9.1 gate (a)'s
/// "small open-shell radical". The same fixture
/// `response::polarizability`'s open-shell gate uses, so the two response
/// observables are exercised on ONE geometry.
fn ch3() -> Molecule {
    let atom = |atomic_number: u8, position: [f64; 3]| Atom {
        atomic_number,
        position,
    };
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(6, [0.02, -0.01, 0.06]),
            atom(1, [2.05, 0.11, -0.04]),
            atom(1, [-1.00, 1.76, 0.02]),
            atom(1, [-1.06, -1.73, -0.01]),
        ],
        0,
        2,
    )
    .expect("CH3 radical")
}

fn scf_options() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_derivative_buffers: false,
        ..GeneratedScfOptions::default()
    }
}

/// The SCF stop rules the finite-field reference runs, on BOTH the fixture and
/// the displaced states.
///
/// Justification is a measurement, not a preference: the two-sided difference
/// quotient of the magnetization carries `a·h² + b/h`, where `b` is the SCF
/// noise of the displaced states. With the production stop rules `b` is large
/// enough to dominate at the steps design §9.1 names (`1e-4`, `5e-5`); tightened
/// to `1e-12 / 1e-10` it is ~1e-10, which is what makes those steps usable at
/// all. The fixture is generated with the same options, or the analytic
/// derivative would be taken at a different point from the difference.
fn tight_scf(base: &ScfOptions) -> ScfOptions {
    ScfOptions {
        max_cycles: 400,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-12,
        residual_tolerance: 1.0e-10,
        ..base.clone()
    }
}

fn tight_options() -> GeneratedScfOptions {
    let base = scf_options();
    GeneratedScfOptions {
        scf: tight_scf(&base.scf),
        ..base
    }
}

fn state_for(molecule: &Molecule, options: &GeneratedScfOptions) -> GeneratedScfState {
    calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("SCF")
}

/// The AO→shell map, from the public `ElectronicState` field the SCC potential
/// is built from (`cycle_build` fills both from the same vector).
fn ao_shell(state: &GeneratedScfState) -> Vec<usize> {
    state
        .electronic_state
        .h0_ao_shell
        .clone()
        .expect("the AO→shell map is filled by every molecular SCF")
}

// ---------------------------------------------------------------------------
// design §9.1 gate (a): the finite-field UHF reference
// ---------------------------------------------------------------------------

/// design §9.1 gate (a)'s potential: the production SCC potential with a
/// SPIN-SIGN-MIRRORED shell potential on top,
///
/// ```text
///   F^α += Σ_s h_s · popmap_s,      F^β −= Σ_s h_s · popmap_s,
///   E   += Tr[(P^α − P^β)·Σ_s h_s popmap_s] = Σ_s h_s m_s,
/// ```
///
/// i.e. the spin-antisymmetric mirror of `gxtb_rs::FixedShellPotential`, which
/// adds the SAME shell potential to both spin Focks. `popmap_s` is the spin
/// term's own AO map (`add_shell_population_potential_to_ao`, reached here
/// through the public [`shell_spin_field_ao_operator`]), so the perturbation
/// this SCF runs under is operator-for-operator the one the analytic response
/// differentiates.
///
/// The energy is updated along with the Focks so the SCF converges the
/// functional whose gradient those Focks are; a mirrored potential that fed
/// back only through the Fock would converge to the right density with a wrong
/// energy, and the SCF's own energy stop rule would then be measuring nothing.
///
/// Test-only by policy: design §15 forbids a production finite difference, so
/// this type exists in test code and `Provenance::FiniteDifference` never
/// reaches a production result.
struct LocalSpinFieldPotential<'a> {
    inner: &'a mut GeneratedSccPotential,
    operator: Matrix,
}

impl UnrestrictedScfPotential for LocalSpinFieldPotential<'_> {
    fn energy_and_focks(
        &mut self,
        alpha_density: &Matrix,
        beta_density: &Matrix,
        alpha_fock: &mut Matrix,
        beta_fock: &mut Matrix,
    ) -> Result<f64, GxtbError> {
        let mut energy =
            self.inner
                .energy_and_focks(alpha_density, beta_density, alpha_fock, beta_fock)?;
        alpha_fock.add_assign(&self.operator)?;
        beta_fock.add_scaled_assign(&self.operator, -1.0)?;
        energy += alpha_density.trace_product(&self.operator)?
            - beta_density.trace_product(&self.operator)?;
        Ok(energy)
    }
}

/// Everything the displaced SCFs share, built ONCE.
///
/// `h_core = F^α_conv − G^α[P_conv]` comes from the public
/// [`extract_core_hamiltonian`] on the route that reproduces the UHF f64
/// operation order, so the displaced calculation is the SAME functional the
/// analytic response differentiates — differing only by the added operator.
/// Hoisting it out of the per-step loop is not just speed: rebuilding it per
/// SCF would re-derive the reference from a state the previous SCF may have
/// touched, and the `h = 0` gate below would then be checking a moving target.
struct FiniteFieldReference {
    h_core: Matrix,
    overlap: Matrix,
    ao_shell: Vec<usize>,
    alpha_seed: Matrix,
    beta_seed: Matrix,
    alpha_electrons: usize,
    beta_electrons: usize,
    shells: usize,
}

impl FiniteFieldReference {
    fn build(state: &mut GeneratedScfState) -> Self {
        let overlap = state.overlap.clone();
        let map = ao_shell(state);
        let shells = state.shell_count;
        let h_core = extract_core_hamiltonian(
            state,
            NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
        )
        .expect("h_core");
        let electronic = &state.electronic_state;
        let (alpha_seed, beta_seed, alpha_electrons, beta_electrons) = match (
            electronic.alpha_density.as_ref(),
            electronic.beta_density.as_ref(),
        ) {
            (Some(alpha), Some(beta)) => (
                alpha.clone(),
                beta.clone(),
                electronic.alpha_electron_count.expect("α count"),
                electronic.beta_electron_count.expect("β count"),
            ),
            _ => {
                let half = electronic
                    .density
                    .as_ref()
                    .expect("converged density")
                    .scaled(0.5);
                let electrons = electronic.electron_count.expect("electron count");
                (half.clone(), half, electrons / 2, electrons / 2)
            }
        };
        Self {
            h_core,
            overlap,
            ao_shell: map,
            alpha_seed,
            beta_seed,
            alpha_electrons,
            beta_electrons,
            shells,
        }
    }

    /// The shell magnetization `m_s = pop_s(P^α) − pop_s(P^β)` of a FULL UHF
    /// SCF run under the mirrored shell field `field`.
    fn magnetization(
        &self,
        potential: &mut GeneratedSccPotential,
        scf_options: &ScfOptions,
        field: &[f64],
    ) -> Vec<f64> {
        let operator = shell_spin_field_ao_operator(&self.overlap, &self.ao_shell, field)
            .expect("mirrored shell operator");
        let input = UnrestrictedScfInput {
            h_core: self.h_core.clone(),
            overlap: self.overlap.clone(),
            alpha_electrons: self.alpha_electrons,
            beta_electrons: self.beta_electrons,
            initial_alpha_density: Some(self.alpha_seed.clone()),
            initial_beta_density: Some(self.beta_seed.clone()),
        };
        let mut mirrored = LocalSpinFieldPotential {
            inner: potential,
            operator,
        };
        let result = run_unrestricted_scf_with_potential(&input, &mut mirrored, scf_options)
            .expect("displaced-field UHF SCF");
        assert!(
            result.converged,
            "the finite-field UHF reference did not converge in {} cycles — an unconverged FD \
             reference makes the gate meaningless",
            result.cycles
        );
        let alpha = mulliken_shell_populations(
            &result.alpha_density,
            &self.overlap,
            &self.ao_shell,
            self.shells,
        )
        .expect("α shell populations");
        let beta = mulliken_shell_populations(
            &result.beta_density,
            &self.overlap,
            &self.ao_shell,
            self.shells,
        )
        .expect("β shell populations");
        (0..self.shells).map(|s| alpha[s] - beta[s]).collect()
    }

    /// `max |χ_analytic − χ_FD|` over the whole matrix at one step, plus the
    /// index where it is attained.
    fn defect(
        &self,
        potential: &mut GeneratedSccPotential,
        scf_options: &ScfOptions,
        chi: &Matrix,
        h: f64,
    ) -> (f64, (usize, usize)) {
        let mut worst = 0.0_f64;
        let mut at = (0usize, 0usize);
        for source in 0..self.shells {
            let mut plus = vec![0.0; self.shells];
            plus[source] = h;
            let mut minus = vec![0.0; self.shells];
            minus[source] = -h;
            let m_plus = self.magnetization(potential, scf_options, &plus);
            let m_minus = self.magnetization(potential, scf_options, &minus);
            for probe in 0..self.shells {
                let fd = (m_plus[probe] - m_minus[probe]) / (2.0 * h);
                let defect = (chi[(probe, source)] - fd).abs();
                if defect > worst {
                    worst = defect;
                    at = (probe, source);
                }
            }
        }
        (worst, at)
    }
}

// ---------------------------------------------------------------------------
// Gates (b), (c), (e): the identities, on both references, at the public API
// ---------------------------------------------------------------------------

/// The shared body of the identity gates: non-vacuity FIRST (design §15 — every threshold below passes on an identically-zero matrix), then the
/// sum rule, then the symmetry ON THE UNSYMMETRIZED matrix, then the atom
/// contraction design §9.1 asks for.
fn assert_the_identities(label: &str, molecule: &Molecule, expected: SpinReference) {
    let options = scf_options();
    let mut state = state_for(molecule, &options);
    let shells = state.shell_count;
    let atoms = molecule.len();
    let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");

    assert_eq!(chi.reference, expected, "{label}: reference");
    assert!(
        chi.converged && chi.warnings.is_empty(),
        "{label}: the response solves must converge cleanly, warnings {:?}",
        chi.warnings
    );
    assert_eq!(chi.provenance, Provenance::Analytic, "{label}: provenance");
    assert_eq!(chi.chi.nrows(), shells, "{label}: χ is nshell × nshell");
    assert_eq!(chi.chi.ncols(), shells, "{label}: χ is nshell × nshell");

    // (e) NON-VACUITY, asserted before anything it could make vacuous.
    let scale = chi.max_abs();
    let sum_rule = chi.sum_rule_residual();
    let symmetry = chi.symmetry_residual();
    println!(
        "{label} χ_spin ({expected:?}): {shells} shells / {atoms} atoms, max|χ| = {scale:.6e}, \
         Σ_A' χ(A,A') = {sum_rule:.3e}, |χ(A,A') − χ(A',A)| = {symmetry:.3e}, χ(0,0) = {:+.6e}",
        chi.chi[(0, 0)]
    );
    assert!(
        scale > 1.0e-3,
        "{label}: χ_spin is not resolvably nonzero (max|χ| = {scale:e}); every gate below would \
         pass vacuously (design §9.1 gate (e))"
    );

    // (b) The uniform sum rule. EXACT at fixed (N_α, N_β): summing the local
    // perturbations rebuilds the uniform Zeeman operator, which is the metric,
    // whose occ–virt block vanishes. A surviving charge leg is what this
    // falsifies.
    let sum_tolerance = 1.0e-10 * scale;
    assert!(
        sum_rule <= sum_tolerance,
        "{label}: Σ_A' χ(A,A') = {sum_rule:e} (gate {sum_tolerance:e} = 1e-10·max|χ|) — the \
         charge legs did not cancel"
    );

    // (c) Symmetry, asserted on the UNSYMMETRIZED matrix: row A comes from the
    // density response, column A' from the solve, and their equality is a
    // Maxwell relation. Never imposed.
    let symmetry_tolerance = 1.0e-10 * scale;
    assert!(
        symmetry <= symmetry_tolerance,
        "{label}: |χ(A,A') − χ(A',A)| = {symmetry:e} (gate {symmetry_tolerance:e})"
    );

    // The nat × nat contraction design §9.1 names, and its inherited sum rule.
    let per_atom = chi.atom_resolved(atoms).expect("atom contraction");
    assert_eq!(per_atom.nrows(), atoms);
    assert_eq!(per_atom.ncols(), atoms);
    let mut atom_sum = 0.0_f64;
    let mut atom_symmetry = 0.0_f64;
    for a in 0..atoms {
        let row: f64 = (0..atoms).map(|b| per_atom[(a, b)]).sum();
        atom_sum = atom_sum.max(row.abs());
        for b in 0..atoms {
            atom_symmetry = atom_symmetry.max((per_atom[(a, b)] - per_atom[(b, a)]).abs());
        }
    }
    println!(
        "{label} χ_spin atom-resolved ({atoms}×{atoms}): max|χ| = {:.6e}, Σ = {atom_sum:.3e}, \
         symmetry = {atom_symmetry:.3e}",
        per_atom.max_abs()
    );
    assert!(
        per_atom.max_abs() > 1.0e-3,
        "{label}: the atom contraction is not resolvably nonzero ({:e})",
        per_atom.max_abs()
    );
    assert!(
        atom_sum <= sum_tolerance,
        "{label}: atom-resolved Σ_a' χ(a,a') = {atom_sum:e} (gate {sum_tolerance:e})"
    );
    assert!(
        atom_symmetry <= symmetry_tolerance,
        "{label}: atom-resolved asymmetry {atom_symmetry:e} (gate {symmetry_tolerance:e})"
    );

    // The sign is physics, not plumbing: the field raises the α levels where it
    // is positive, so the local moment responds negatively.
    for shell in 0..shells {
        assert!(
            chi.chi[(shell, shell)] < 0.0,
            "{label}: shell {shell} diagonal ∂m_A/∂h_A must be negative, got {}",
            chi.chi[(shell, shell)]
        );
    }
}

/// design §9.1 gates (b), (c) and (e) on the CLOSED-SHELL (RHF triplet) route,
/// through the public API.
#[test]
fn the_closed_shell_route_obeys_the_sum_rule_and_the_symmetry() {
    assert_the_identities("water", &water(), SpinReference::ClosedShell);
}

/// The same three gates on an open-shell RADICAL — the `PerSpin` route, where
/// the two spin channels are genuinely independent and the coupled UCPHF
/// kernel does the work rather than the triplet shortcut.
#[test]
fn the_ch3_radical_obeys_the_sum_rule_and_the_symmetry() {
    assert_the_identities("CH3", &ch3(), SpinReference::Unrestricted);
}

// ---------------------------------------------------------------------------
// design §9.1 gate (a): analytic χ vs a finite-field UHF calculation
// ---------------------------------------------------------------------------

/// design §9.1 gate (a) on the CH₃ radical, through the public
/// [`LocalSpinFieldPotential`]: the analytic `∂m_A/∂h_{A'}` against the central
/// difference of the magnetization of a FULL UHF SCF run at `h = ±1e-4` and
/// `±5e-5`, with the Richardson arbitration of design §1.6(d)/§15(b).
///
/// # Why four steps and not two
///
/// The two-sided defect is `a·h² + b/h`: the `h²` truncation of the quotient
/// plus the SCF noise `b` of the displaced states divided by the step. At the
/// tolerances above `b ≈ 1e-10`, so at the two steps design §9.1 names the
/// NOISE term (`5e-7` at `1e-4`, `1e-6` at `5e-5`) is comparable to the
/// truncation term — exactly the "increment below the SCF noise floor" case the
/// gate anticipates. Those two steps therefore carry the ABSOLUTE agreement,
/// and the Richardson RATIO is read off the truncation-dominated pair
/// `3.2e-3 / 1.6e-3`, where it is a statement about the `h²` law and not about
/// the noise. Both numbers are printed; only the ones that mean something are
/// asserted.
#[test]
fn the_finite_field_uhf_derivative_matches_the_analytic_chi_on_the_ch3_radical() {
    let options = tight_options();
    let molecule = ch3();
    let mut state = state_for(&molecule, &options);
    let shells = state.shell_count;
    let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");
    assert_eq!(chi.reference, SpinReference::Unrestricted);
    assert!(chi.converged, "the analytic solves must converge");
    let scale = chi.max_abs();
    assert!(
        scale > 1.0e-3,
        "CH3: χ_spin is not resolvably nonzero ({scale:e})"
    );

    let scf = tight_scf(&options.scf);

    // The production magnetization, read before the reference is built.
    let map = ao_shell(&state);
    let alpha = state
        .electronic_state
        .alpha_density
        .clone()
        .expect("α density");
    let beta = state
        .electronic_state
        .beta_density
        .clone()
        .expect("β density");
    let production_alpha =
        mulliken_shell_populations(&alpha, &state.overlap, &map, shells).expect("α populations");
    let production_beta =
        mulliken_shell_populations(&beta, &state.overlap, &map, shells).expect("β populations");

    let reference = FiniteFieldReference::build(&mut state);
    let potential = &mut state.scc_potential;

    // The zero-field reference must reproduce the production magnetization, or
    // the difference quotient is differentiating a different SCF solution.
    let zero = reference.magnetization(potential, &scf, &vec![0.0; shells]);
    let mut drift = 0.0_f64;
    for shell in 0..shells {
        drift = drift.max((zero[shell] - (production_alpha[shell] - production_beta[shell])).abs());
    }
    println!("CH3: FD reference at h = 0 vs the production magnetization: {drift:.3e}");
    assert!(
        drift <= 1.0e-9,
        "CH3: the finite-field SCF at h = 0 does not reproduce the production state ({drift:e}) \
         — the gate would then compare two different solutions"
    );

    // Truncation-dominated pair: the Richardson ratio.
    let (large, large_at) = reference.defect(potential, &scf, &chi.chi, 3.2e-3);
    let (half, half_at) = reference.defect(potential, &scf, &chi.chi, 1.6e-3);
    let ratio = large / half;
    // The two steps design §9.1 names: the absolute agreement.
    let (fine, fine_at) = reference.defect(potential, &scf, &chi.chi, 1.0e-4);
    let (finer, finer_at) = reference.defect(potential, &scf, &chi.chi, 5.0e-5);
    let noise_ratio = fine / finer;

    println!(
        "CH3 χ_spin (max|χ| = {scale:.6e}) vs finite-field UHF:\n  h = 3.2e-3 → {large:.4e} at \
         {large_at:?}\n  h = 1.6e-3 → {half:.4e} at {half_at:?}\n  Richardson ratio = \
         {ratio:.3} (gate [3.5, 4.5])\n  h = 1.0e-4 → {fine:.4e} at {fine_at:?}\n  h = 5.0e-5 → \
         {finer:.4e} at {finer_at:?}\n  ratio over the NOISE-floor pair = {noise_ratio:.3} \
         (measured, not gated)"
    );

    // (a) Agreement at the steps design §9.1 names, relative to the scale of the
    // object (a bound on an absolute defect of a matrix whose entries reach
    // `scale` is only meaningful relative to it).
    let tolerance = 1.0e-6 * scale;
    for (h, defect, at) in [(1.0e-4, fine, fine_at), (5.0e-5, finer, finer_at)] {
        assert!(
            defect <= tolerance,
            "CH3: analytic χ_spin vs finite-field UHF at h = {h:e}: {defect:e} at {at:?} (gate \
             {tolerance:e} = 1e-6·max|χ|)"
        );
    }
    // Richardson arbitration (design §1.6(d), §15(b)) on the pair where the
    // truncation dominates: a ratio away from 4 would mean the residual does
    // NOT vanish with the step, i.e. the analytic value is not the limit of the
    // difference quotient.
    assert!(
        (3.5..=4.5).contains(&ratio),
        "CH3: the FD defect does not fall as h² (ratio {ratio:.3} from {large:e} / {half:e}) — \
         the analytic χ_spin is then not the limit of the difference quotient"
    );
}

// ---------------------------------------------------------------------------
// design §9.1 gate (f): the typed refusals
// ---------------------------------------------------------------------------

/// `kT > 0` is refused BY NAME, naming the occupation-response ledger item.
///
/// design §9.1 states this refusal and nothing in the tree asserted it before.
/// The trap it closes is specific and stated in the refusal text: the per-spin
/// particle numbers stay FIXED under this perturbation (the unrestricted SCF
/// fills each channel against its own count), so the missing piece is the
/// occupation channel at fixed `(N_α, N_β)` — `∂f/∂ε` — and NOT electrons
/// moving between the channels. A reader who assumes the latter would conclude
/// the refusal is unnecessary.
#[test]
fn a_finite_electronic_temperature_is_refused_by_name() {
    let mut options = scf_options();
    options.scf.electronic_kt = Some(3000.0 * KT_PER_KELVIN);
    let molecule = ch3();
    let mut state = state_for(&molecule, &options);
    assert!(
        state
            .electronic_state
            .electronic_kt
            .is_some_and(|kt| kt > 0.0),
        "the fixture must actually be smeared, or the refusal is untested"
    );
    let error = local_spin_susceptibility(&mut state, &options).unwrap_err();
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("kT > 0 must be a TYPED deferral, got {error:?}");
    };
    println!("kT > 0 refusal: stage {stage:?}\n  {feature}");
    assert!(
        stage.starts_with("open-shell metallic DFPT"),
        "the refusal must name the stage that owns the occupation response, got {stage:?}"
    );
    assert!(
        feature.contains("OCCUPATION response"),
        "the refusal must say WHICH object is missing: {feature}"
    );
    assert!(
        feature.contains("FIXED"),
        "the refusal must say that the per-spin particle numbers stay fixed, or a reader \
         concludes it is about electrons moving between the channels: {feature}"
    );
}

/// A PERIODIC cell is refused by name (periodic open-shell response), rather than routing a
/// periodic density through the molecular UCPHF.
#[test]
fn a_periodic_cell_is_refused_by_name() {
    use gxtb_rs::periodic::Lattice;
    let edge = 8.5;
    let molecule = water().with_cell(
        Lattice::new([[edge, 0.0, 0.0], [0.4, edge, 0.0], [-0.2, 0.3, edge]]).expect("cell"),
    );
    let options = scf_options();
    let mut state = state_for(&molecule, &options);
    let error = local_spin_susceptibility(&mut state, &options).unwrap_err();
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("a periodic cell must be a TYPED deferral, got {error:?}");
    };
    println!("periodic refusal: stage {stage:?}");
    assert!(
        stage.starts_with("periodic open-shell response "),
        "the periodic refusal must name the stage that owns the per-spin Bloch stack, got \
         {stage:?}"
    );
    assert!(
        feature.contains("PER-SPIN") && feature.contains("MOLECULAR UCPHF"),
        "the refusal must say what is missing AND what the wrong alternative would be: {feature}"
    );
}

/// The UNIFORM spin magnetizability refuses instead of returning its exact
/// zero — the zero is a true statement about the wrong object.
#[test]
fn the_uniform_spin_magnetizability_refuses_rather_than_returning_zero() {
    let options = scf_options();
    let state = state_for(&water(), &options);
    let error = uniform_spin_magnetizability(&state).unwrap_err();
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("expected a typed deferral, got {error:?}");
    };
    assert!(
        stage.starts_with("collinear spin response "),
        "unexpected stage {stage:?}"
    );
    assert!(
        feature.contains("EXACTLY zero"),
        "the refusal must say the quantity is exactly zero, so the caller learns the physics \
         rather than assuming a missing integral: {feature}"
    );
}

// ---------------------------------------------------------------------------
// design §2.2: the convergence-report policy, end to end
// ---------------------------------------------------------------------------

/// An artificially capped solve is RETURNED with `converged = false`, its
/// `WARNING [cpscf]` lines and `Provenance::Unconverged` — never as a converged
/// number, and never as an error.
#[test]
fn an_unconverged_solve_reaches_the_public_result() {
    let options = scf_options();
    let mut state = state_for(&water(), &options);
    let capped = ResponseSolverConfig {
        max_iterations: 1,
        ..ResponseSolverConfig::default()
    };
    let chi = local_spin_susceptibility_with_config(&mut state, &options, &capped)
        .expect("a capped solve still RETURNS, it just says so");
    assert!(
        !chi.converged,
        "a one-iteration solve cannot have converged"
    );
    assert!(
        matches!(chi.provenance, Provenance::Unconverged { .. }),
        "provenance {:?}",
        chi.provenance
    );
    assert!(
        !chi.warnings.is_empty(),
        "an unconverged solve must carry its WARNING lines to the result"
    );
    for line in &chi.warnings {
        assert!(
            line.starts_with("WARNING [cpscf]"),
            "the searchable prefix is part of the contract: {line}"
        );
    }
    println!("capped solve: {}", chi.warnings[0]);
}

// ---------------------------------------------------------------------------
// The kernel's W-spin leg: where it exists, and where it does not
// ---------------------------------------------------------------------------

/// design §9.1's kernel is "W-spin plus same-spin exchange". This gate records,
/// at the public surface, WHICH of the two references actually carries the
/// `W`-spin table — because the answer is not the same for both, and nothing
/// downstream of the response can tell.
///
/// `integrals::cycle_build` builds the spin coupling `W` only when
/// `molecule.spin_multiplicity() != 1` (it is irrelevant to a closed-shell
/// ENERGY, where `m = 0`). The response kernel
/// (`hessian::cpscf_uhf::ucphf_analytic_kernel_apply`, and equally
/// `response::kernel::apply_triplet_kernel`) adds its spin-polarization leg
/// under `if let Some(coupling) = potential.spin_coupling`, so on a
/// CLOSED-SHELL reference that leg is absent and the triplet kernel is the
/// same-spin exchange alone.
///
/// The finite-field gate cannot see this: its SCF runs through the SAME
/// potential, so the reference and the analytic route agree on the incomplete
/// functional. The statement asserted here is therefore the only falsifiable
/// one available at this surface — that `W` is resolvably nonzero exactly where
/// it is built — and it is recorded so the omission is a measured fact rather
/// than an inference from reading the branch.
#[test]
fn the_spin_coupling_table_is_built_only_for_an_open_shell_reference() {
    let options = scf_options();

    let closed = state_for(&water(), &options);
    assert!(
        closed.electronic_state.spin_coupling.is_none(),
        "a multiplicity-1 molecule carries no W table; if this ever becomes Some, the \
         closed-shell triplet kernel gained its W-spin leg and design §9.1's kernel line is then \
         fully realized on both references — update this gate rather than deleting it"
    );

    let open = state_for(&ch3(), &options);
    let coupling = open
        .electronic_state
        .spin_coupling
        .as_ref()
        .expect("an open-shell molecule carries the W table");
    let shells = open.shell_count;
    assert_eq!(
        coupling.len(),
        shells * shells,
        "W is a shell × shell table"
    );
    let max_w = coupling.iter().fold(0.0_f64, |acc, w| acc.max(w.abs()));
    println!("CH3: max |W_spin| = {max_w:.6e} Eh over {shells}×{shells} shell pairs");
    assert!(
        max_w > 1.0e-3,
        "the W-spin table is not resolvably nonzero ({max_w:e}) — the statement that the \
         closed-shell route omits it would then be vacuous"
    );
    // W is ATOM-DIAGONAL by construction (`build_spin_coupling` skips shell
    // pairs on different atoms), which is what makes the spin kernel local.
    let atoms = &open.shell_atoms;
    let mut offsite = 0.0_f64;
    for i in 0..shells {
        for j in 0..shells {
            if atoms[i] != atoms[j] {
                offsite = offsite.max(coupling[i * shells + j].abs());
            }
        }
    }
    assert!(
        offsite == 0.0,
        "W must vanish between shells on different atoms, got {offsite:e}"
    );
}
