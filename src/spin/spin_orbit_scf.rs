// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin–orbit coupling IN THE FOCK MATRIX: `H_SO` on the AO ⊗ spin basis and
//! the spinor SCF that carries it (spin-orbit coupling in the spinor Fock, design §8.7 / §9.3).
//!
//! # What this module adds to the angular spin-orbit operator
//!
//! [`super::angular`] built `L⃗·S⃗` on ONE shell and gated it without any `ζ`;
//! [`super::spin_orbit`] made `ζ_{Z,l}` a required input with a provenance.
//! What neither did is put the operator into a Hamiltonian. This module does
//! exactly that and nothing more clever:
//!
//! ```text
//!   H_SO = Σ_A Σ_{l ≥ 1} ζ_{Z_A,l} · ( L⃗_{A,l} · S⃗ )        one block per shell,
//!                                                            zero between shells
//! ```
//!
//! scattered into the four spin blocks of a [`SpinBlockOperator`] at the
//! shell's AO offset — `αα = +½ζ L_z`, `ββ = −½ζ L_z`, `αβ = ½ζ (L_x − i L_y)`,
//! `βα = ½ζ (L_x + i L_y)` — and handed to the spinor SCF as a CONSTANT
//! spinor operator through the seam the magnon finite-field oracle already
//! uses ([`run_noncollinear_scf_with_field`]): added to the spinor Fock at
//! every cycle, its energy `Σ_{στ} Re Tr(P^{στ} H_SO^{τσ})` added to the
//! electronic energy. `H_SO` is one-electron and density-independent, so that
//! seam is not an approximation of the Fock wiring; it IS the Fock wiring.
//!
//! # Conventions, and where each was pinned
//!
//! * The AO order inside a shell is `m = −l … +l` in the crate's real
//!   harmonics — read off the production overlap for `p` and gated for `d`
//!   by the rotation-generator test of `tests/spin_orbit_angular.rs` (a rotated
//!   molecule's overlap equals `Dᴴ S D` with `D` from
//!   [`crate::spin::AngularMomentum`]). `SpinOrbitShell::new(l)` is laid out
//!   `[α(m = −l…l), β(m = −l…l)]`, which is the order this module scatters
//!   from.
//! * `S⃗ = σ⃗/2`, `ζ > 0` puts the `j = l − ½` level BELOW `j = l + ½`
//!   (`⟨L⃗·S⃗⟩ = −(l+1)/2` against `+l/2`): a `p¹` electron has `j = ½` lowest,
//!   and the Aufbau over the merged spinor spectrum then fills a `p⁵` shell
//!   with its hole in `j = 3/2` — the `²P_{3/2}` ground term of the halogens,
//!   which is the sign check no gate has to run because the energy bookkeeping
//!   of the SCF does it.
//! * The spin-block energy convention is theory §15.2's
//!   `δE = Σ_{στ} tr(F^{στ} δP^{τσ})`, so the one-electron energy pairs
//!   `P^{αβ}` with `H^{βα}` — [`spinor_operator_energy`] is the SAME routine
//!   the spinor SCF adds to its energy, so the number reported as `⟨H_SO⟩` and
//!   the number inside `E` cannot disagree.
//!
//! # What the gates measure (`tests/spin_orbit_fock.rs`)
//!
//! 1. `H_SO` is Hermitian to round-off and lives entirely inside `l ≥ 1`
//!    shell blocks (every `s` row and every inter-shell entry is exactly zero).
//! 2. **A full shell is inert, and its levels obey the Landé rule.** On a
//!    closed-shell atom the `p⁶` density is invariant under any unitary inside
//!    the shell ⊗ spin, so the self-consistent energy does not move at all
//!    (`|E(ζ) − E(0)|` at the SCF floor) while the six `p` spinor levels split
//!    into four at `+ζ/2` and two at `−ζ` — a closed form on the PRODUCTION
//!    SCF, not on an isolated block.
//! 3. **The energy of a real reference is second order in `ζ`.** For a real
//!    collinear density the first-order term `Tr(H_SO P₀)` vanishes
//!    structurally (`L_z` is imaginary, `P₀` real, the transverse blocks of
//!    `P₀` zero) and is asserted EXACTLY zero; the shift then obeys
//!    `[E(2ζ) − E₀] / [E(ζ) − E₀] → 4` and `⟨H_SO⟩ / [E(ζ) − E₀] → 2`
//!    (the relaxed expectation value of a second-order perturbation).
//! 4. `ζ ≡ 0` reproduces the zero-field spinor SCF BIT FOR BIT — the same
//!    code path with zeros added — and a missing `ζ` refuses per element
//!    before any SCF.
//! 5. A rigid rotation of the molecule leaves `E(ζ)` invariant: the spinor
//!    SCF is unconstrained, so the joint rotation of space and spin that
//!    `L⃗·S⃗` respects is found by the SCF rather than imposed.
//!
//! # Scope
//!
//! Molecular, or a Γ-point periodic cell (the operator is on-site and the
//! spinor SCF has no periodicity guard). A `k`-point stack and a smeared
//! reference are refused by name.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::matrix::Matrix;
use crate::scf::ScfOptions;

use super::angular::SpinOrbitShell;
use super::noncollinear::{
    LabFrameSpiral, NoncollinearExchangeRoute, NoncollinearScfInput, NoncollinearScfResult,
    SpinBlockDensity, SpinBlockOperator, SpinRotation, SpinSpiral, SpinorOccupation, SpiralEnergy,
    add_spinor_operator, extract_core_hamiltonian, lab_frame_spiral_run,
    noncollinear_focks_with_core, run_noncollinear_scf_with_field, spinor_aufbau,
    spinor_operator_energy,
};
use super::spin_orbit::{SpinOrbitParameters, ZetaModel};

/// One `l ≥ 1` shell of the operator: where it sits and what multiplies it.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinOrbitShellEntry {
    /// Atom index in the molecule.
    pub atom: usize,
    /// Nuclear charge.
    pub atomic_number: usize,
    /// Angular momentum of the shell.
    pub l: usize,
    /// First AO of the shell; the block spans `2l + 1` AOs.
    pub ao_offset: usize,
    /// `ζ_{Z,l}` in Hartree.
    pub zeta: f64,
}

/// `H_SO` on the AO ⊗ spin basis, with the shells it was built from and the
/// `ζ` table (and its provenance) that scaled them.
#[derive(Clone, Debug)]
pub struct SpinOrbitOperator {
    /// The operator, Hartree.
    pub operator: SpinBlockOperator,
    /// The `l ≥ 1` shells, in AO order.
    pub shells: Vec<SpinOrbitShellEntry>,
    /// The resolved `ζ` table; `provenance()` is printed on every surface.
    pub parameters: SpinOrbitParameters,
    /// `max |H − H†|` over the four blocks — measured, never symmetrized.
    pub hermiticity_residual: f64,
    /// Largest absolute entry, Hartree.
    pub max_abs: f64,
}

impl SpinOrbitOperator {
    /// AO dimension.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.operator.aa.re.nrows()
    }
}

/// Build `H_SO` for the shells of a converged SCC potential.
///
/// The shell list handed to [`SpinOrbitParameters::resolve`] carries every
/// shell's `(Z, l, reference occupation)`, so a supplied table missing an
/// element that IS present refuses per element, and the hydrogenic model
/// reads its principal quantum number off the same reference occupation the
/// production Hamiltonian uses.
///
/// # Errors
/// Everything [`SpinOrbitParameters::resolve`] and [`SpinOrbitShell::new`]
/// refuse; a shell whose AO count is not `2l + 1` (the operator is written in
/// real spherical harmonics and a Cartesian `d` set would silently misplace
/// it) is `InvalidInput`.
pub fn spin_orbit_operator(
    potential: &GeneratedSccPotential,
    model: &ZetaModel,
) -> Result<SpinOrbitOperator> {
    let n = potential.overlap_matrix().nrows();
    let mut for_zeta: Vec<(usize, usize, f64)> = Vec::with_capacity(potential.shells.len());
    // The reference occupation is a structural quantity of the basis (no NN
    // class shifts it), so the plain parameter view is the right one.
    let view = potential.parameters.gxtb();
    for shell in &potential.shells {
        let occupation = view.reference_occ(shell.atomic_number, shell.shell0)?;
        for_zeta.push((
            shell.atomic_number as usize,
            shell.angular_momentum,
            occupation,
        ));
    }
    let parameters = SpinOrbitParameters::resolve(model, &for_zeta)?;
    let mut operator = SpinBlockOperator::zeros(n);
    let mut shells = Vec::new();
    for shell in &potential.shells {
        let l = shell.angular_momentum;
        if l == 0 {
            continue;
        }
        let m = 2 * l + 1;
        if shell.ao_count != m {
            return Err(GxtbError::InvalidInput(format!(
                "spin-orbit: the l = {l} shell of atom {} carries {} AOs, not {m}: H_SO is \
                 written in real spherical harmonics ordered m = -l..l and cannot be placed on \
                 a shell of another size",
                shell.atom_index, shell.ao_count
            )));
        }
        let zeta = parameters.zeta(shell.atomic_number as usize, l)?;
        let block = SpinOrbitShell::new(l)?;
        let o = shell.ao_offset;
        for r in 0..m {
            for c in 0..m {
                let aa = block.matrix[(r, c)];
                let ab = block.matrix[(r, m + c)];
                let ba = block.matrix[(m + r, c)];
                let bb = block.matrix[(m + r, m + c)];
                operator.aa.re[(o + r, o + c)] += zeta * aa.re;
                operator.aa.im[(o + r, o + c)] += zeta * aa.im;
                operator.ab.re[(o + r, o + c)] += zeta * ab.re;
                operator.ab.im[(o + r, o + c)] += zeta * ab.im;
                operator.ba.re[(o + r, o + c)] += zeta * ba.re;
                operator.ba.im[(o + r, o + c)] += zeta * ba.im;
                operator.bb.re[(o + r, o + c)] += zeta * bb.re;
                operator.bb.im[(o + r, o + c)] += zeta * bb.im;
            }
        }
        shells.push(SpinOrbitShellEntry {
            atom: shell.atom_index,
            atomic_number: shell.atomic_number as usize,
            l,
            ao_offset: o,
            zeta,
        });
    }
    let hermiticity_residual = operator.hermiticity_residual();
    let max_abs = operator.max_abs();
    Ok(SpinOrbitOperator {
        operator,
        shells,
        parameters,
        hermiticity_residual,
        max_abs,
    })
}

/// Settings of the spin–orbit spinor SCF.
#[derive(Clone, Debug)]
pub struct SpinOrbitScfOptions {
    /// The SCF controls. The spinor SCF declines a DIIS window and a level
    /// shift by name, so the default is damping-only with a long budget.
    pub scf: ScfOptions,
    /// Which side of trap (a) the spinor Fock is built on.
    pub route: NoncollinearExchangeRoute,
}

impl Default for SpinOrbitScfOptions {
    fn default() -> Self {
        let mut scf = ScfOptions::default();
        scf.diis_size = 1;
        scf.level_shift = 0.0;
        scf.max_cycles = 3000;
        scf.energy_tolerance = 1.0e-11;
        scf.density_tolerance = 1.0e-8;
        Self {
            scf,
            route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
        }
    }
}

/// The spinor SCF with `H_SO`, beside the SAME SCF without it.
#[derive(Clone, Debug)]
pub struct SpinOrbitScf {
    /// The operator that was added.
    pub operator: SpinOrbitOperator,
    /// The zero-`ζ` spinor SCF on the identical code path (the reference the
    /// shift below is taken against — NOT the production restricted or
    /// unrestricted energy, whose driver differs in the last bits).
    pub reference: NoncollinearScfResult,
    /// The spinor SCF with `H_SO`.
    pub result: NoncollinearScfResult,
    /// `E_el(ζ) − E_el(0)`, Hartree: the spin–orbit energy, relaxed.
    pub energy_shift: f64,
    /// `⟨H_SO⟩` at the REFERENCE density: the first-order (Hellmann–Feynman)
    /// term. Structurally zero for a real collinear reference and reported
    /// so that a complex or non-collinear reference shows its first order.
    pub first_order: f64,
    /// `⟨H_SO⟩` at the converged spinor density.
    pub expectation: f64,
    /// `energy_shift − first_order`: the relaxation part.
    pub relaxation: f64,
    /// Both SCFs converged.
    pub converged: bool,
    /// design §2.2: the solver lines of both runs, plus the model statements.
    pub warnings: Vec<String>,
}

/// The spinor SCF of a converged state with `H_SO` in its Fock.
///
/// The reference density and filling come from the state (`α`/`β` blocks of
/// an unrestricted state, half the density of a restricted one; Aufbau over
/// the merged `2n` spinor spectrum in both runs, because `S_z` stops being a
/// good quantum number once `H_SO ≠ 0` and the two runs must share one rule).
///
/// # Errors
/// A `k`-point stack (k-point spin-orbit coupling: the spinor SCF is a Γ / molecular object),
/// a smeared reference, a state without a converged density and Fock, and
/// everything [`spin_orbit_operator`] and the spinor SCF refuse.
pub fn spin_orbit_scf(
    state: &mut GeneratedScfState,
    model: &ZetaModel,
    options: &SpinOrbitScfOptions,
) -> Result<SpinOrbitScf> {
    if state.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "spin-orbit coupling on a k-point stack. H_SO is on-site and the spinor SCF \
                      exists, but only as the Gamma / molecular 2n pencil; a k-resolved spinor \
                      SCF would need the complex per-k spin-block Fock of design §12 (the primitive-cell Fock). A \
                      Gamma-point (Born-von-Karman) cell is accepted"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    crate::hessian::cpscf::refuse_smeared_reference(
        &state.electronic_state,
        "the spin-orbit spinor SCF (integer Aufbau over the merged spinor spectrum)",
    )?;
    let operator = spin_orbit_operator(&state.scc_potential, model)?;
    let h_core = extract_core_hamiltonian(state, options.route)?;
    let overlap = state.overlap.clone();
    let (alpha, beta) = match (
        state.electronic_state.alpha_density.as_ref(),
        state.electronic_state.beta_density.as_ref(),
    ) {
        (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
        _ => {
            let density = state
                .electronic_state
                .density
                .as_ref()
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "spin-orbit: the state carries no converged density".to_string(),
                    )
                })?
                .scaled(0.5);
            (density.clone(), density)
        }
    };
    let electrons = electron_count(&alpha, &beta, &overlap)?;
    let initial = SpinBlockDensity::from_collinear(&alpha, &beta)?;
    let input = NoncollinearScfInput {
        h_core,
        overlap,
        occupation: SpinorOccupation::Aufbau { electrons },
        initial,
        route: options.route,
    };
    let zero = SpinBlockOperator::zeros(operator.nao());
    let reference =
        run_noncollinear_scf_with_field(&input, &mut state.scc_potential, &options.scf, &zero)?;
    let result = run_noncollinear_scf_with_field(
        &input,
        &mut state.scc_potential,
        &options.scf,
        &operator.operator,
    )?;
    let first_order = spinor_operator_energy(&reference.density, &operator.operator)?;
    let expectation = spinor_operator_energy(&result.density, &operator.operator)?;
    let energy_shift = result.energy_electronic - reference.energy_electronic;
    let mut warnings = Vec::new();
    warnings.push(format!(
        "MODEL [soc] H_SO = sum_A sum_l zeta(Z_A, l) L.S on {} shell(s) with l >= 1; zeta \
         provenance: {}. {}",
        operator.shells.len(),
        operator.parameters.provenance(),
        operator.parameters.limitation()
    ));
    warnings.push(format!(
        "MODEL [soc] one-electron operator, Hermiticity residual {:.3e}, max |H_SO| = {:.6e} \
         Eh; the spin-orbit energy is E_el(zeta) - E_el(0) on the SAME spinor SCF path \
         ({} / {} cycles), first order {:+.6e} Eh, relaxation {:+.6e} Eh",
        operator.hermiticity_residual,
        operator.max_abs,
        reference.cycles,
        result.cycles,
        first_order,
        energy_shift - first_order
    ));
    for line in reference.warnings.iter().chain(result.warnings.iter()) {
        if !warnings.contains(line) {
            warnings.push(line.clone());
        }
    }
    let converged = reference.converged && result.converged;
    if !converged {
        warnings.push(
            "WARNING [soc] a spinor SCF did not converge; the spin-orbit energy is reported \
             with converged = false"
                .to_string(),
        );
    }
    Ok(SpinOrbitScf {
        operator,
        reference,
        result,
        energy_shift,
        first_order,
        expectation,
        relaxation: energy_shift - first_order,
        converged,
        warnings,
    })
}

/// `round(Tr(P_α S) + Tr(P_β S))`, refusing a non-integer count.
fn electron_count(alpha: &Matrix, beta: &Matrix, overlap: &Matrix) -> Result<usize> {
    let total = alpha.trace_product(overlap)? + beta.trace_product(overlap)?;
    let rounded = total.round();
    if (total - rounded).abs() > 1.0e-6 || rounded < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "spin-orbit: the reference density carries {total:.6} electrons, not an integer; \
             the spinor Aufbau needs an integer count"
        )));
    }
    Ok(rounded as usize)
}

// ---------------------------------------------------------------------------
// The Dzyaloshinskii-Moriya interaction: the Dzyaloshinskii–Moriya (antisymmetric exchange) energy
// ---------------------------------------------------------------------------

/// The odd-in-`q_s` part of the spin–orbit energy of a commensurate lab-frame
/// spiral — the Dzyaloshinskii–Moriya energy (the Dzyaloshinskii-Moriya interaction, design §9.3).
///
/// # What is computed, and in which order of `ζ`
///
/// Without spin–orbit coupling the spiral energy is EVEN in `q_s` (the
/// generalized translation `{T | R_z(q_s·T)}` and its inverse are both
/// symmetries, and the Hamiltonian is invariant under a global spin rotation
/// on its own), so the antisymmetric part of the exchange tensor vanishes
/// identically — `reference_odd_part` measures that and is a gate. `L⃗·S⃗`
/// breaks the spin-only rotation, and the odd part it admits is
///
/// ```text
///   E_DM(q_s) = ½ [ E(+q_s) − E(−q_s) ]            per cell, Hartree
/// ```
///
/// evaluated in two ways that must agree as `ζ → 0`:
///
/// * **first order** (the deliverable): `⟨H_SO⟩` on the PROJECTED spiral
///   state converged WITHOUT `H_SO` — the spiral is an exact symmetry sector
///   there, the projection is exact, and the result is exactly linear in `ζ`
///   (the standard first-order treatment of spin–orbit coupling on a spin
///   spiral);
/// * **self-consistent** (a measurement beside it): the UNCONSTRAINED spinor
///   SCF with `H_SO` in its Fock. `H_SO` breaks the spiral's symmetry, so a
///   projection would impose a symmetry the Hamiltonian no longer has; the
///   unconstrained SCF is the honest self-consistent object, and whether it
///   stayed near the spiral is MEASURED by `SpiralEnergy::spiral_residual`
///   and reported as `self_consistent_in_sector`. On a fixture where the
///   spiral is a saddle it escapes, and `d_self_consistent` is then the odd
///   part of whatever it relaxed into — the flag says so, the number is not
///   hidden.
///
/// The mapping of `E_DM` onto a `D⃗` vector is a MODEL statement (for one
/// magnetic atom per cell and a planar spiral advancing by `q_s·a` per cell,
/// `E_DM = D_z m² sin(q_s·a)`), so it is left to the caller with the moment
/// magnitude reported beside the energy.
#[derive(Clone, Debug)]
pub struct DzyaloshinskiiMoriya {
    /// The spiral wavevector of the `+` run.
    pub q_s: [f64; 3],
    /// Cells of the Born–von-Kármán torus.
    pub cells: usize,
    /// `H_SO` on the supercell.
    pub operator: SpinOrbitOperator,
    /// The projected spiral WITHOUT `H_SO`, at `+q_s` and `−q_s`.
    pub reference_plus: SpiralEnergy,
    pub reference_minus: SpiralEnergy,
    /// `½[E₀(+q) − E₀(−q)]` per cell: a structural zero, measured.
    pub reference_odd_part: f64,
    /// `⟨H_SO⟩` per cell on the two reference states.
    pub first_order_plus: f64,
    pub first_order_minus: f64,
    /// `½[E₁(+q) − E₁(−q)]` per cell — the first-order Dzyaloshinskii–Moriya
    /// energy, exactly linear in `ζ`.
    pub d_first_order: f64,
    /// `½[E₁(+q) + E₁(−q)]` per cell — the even (anisotropy-like) first order.
    pub symmetric_first_order: f64,
    /// The unconstrained spinor SCF WITH `H_SO`, at `+q_s` and `−q_s`.
    pub self_consistent_plus: SpiralEnergy,
    pub self_consistent_minus: SpiralEnergy,
    /// `½[E(+q, ζ) − E(−q, ζ)]` per cell from the self-consistent runs.
    pub d_self_consistent: f64,
    /// Both self-consistent runs kept `spiral_residual ≤ 1e-6 · max|m_A|`.
    pub self_consistent_in_sector: bool,
    /// Every SCF converged.
    pub converged: bool,
    /// design §2.2: the model statements and every solver line.
    pub warnings: Vec<String>,
}

/// `E_DM(q_s)` of a converged Γ-point Born–von-Kármán supercell state.
///
/// `request` names the `+q_s` spiral (the `−q_s` run is derived from it);
/// `state` must be the converged supercell state `lab_frame_spiral_energy`
/// takes. Four spinor SCFs: the projected reference at `±q_s` and the
/// unconstrained self-consistent run at `±q_s`.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for the collinear limit `q_s = 0`, which has
/// no odd part; everything [`spin_orbit_operator`] and
/// [`super::noncollinear::lab_frame_spiral_energy`] refuse.
pub fn dzyaloshinskii_moriya(
    state: &mut GeneratedScfState,
    request: &LabFrameSpiral,
    model: &ZetaModel,
    options: &ScfOptions,
) -> Result<DzyaloshinskiiMoriya> {
    if request.spiral.is_collinear() {
        return Err(GxtbError::InvalidInput(
            "the Dzyaloshinskii-Moriya energy is the ODD-in-q_s part of the spiral energy, and \
             q_s = 0 has no odd part: E(+0) = E(-0) identically. Request a commensurate spiral \
             with q_s != 0 (a planar spiral, cone_angle = pi/2, is the texture whose \
             S_i x S_j is largest)"
                .to_string(),
        ));
    }
    let operator = spin_orbit_operator(&state.scc_potential, model)?;
    let q = request.spiral.q_s;
    let mut minus = request.clone();
    minus.spiral = SpinSpiral {
        q_s: [-q[0], -q[1], -q[2]],
    };
    let (reference_plus, state_plus) = lab_frame_spiral_run(state, request, options, true, None)?;
    let (reference_minus, state_minus) = lab_frame_spiral_run(state, &minus, options, true, None)?;
    let cells = reference_plus.cells;
    let per_cell = cells as f64;
    let first_order_plus =
        spinor_operator_energy(&state_plus.density, &operator.operator)? / per_cell;
    let first_order_minus =
        spinor_operator_energy(&state_minus.density, &operator.operator)? / per_cell;
    let (self_consistent_plus, _) =
        lab_frame_spiral_run(state, request, options, false, Some(&operator.operator))?;
    let (self_consistent_minus, _) =
        lab_frame_spiral_run(state, &minus, options, false, Some(&operator.operator))?;
    let reference_odd_part =
        0.5 * (reference_plus.energy_per_cell - reference_minus.energy_per_cell);
    let d_first_order = 0.5 * (first_order_plus - first_order_minus);
    let symmetric_first_order = 0.5 * (first_order_plus + first_order_minus);
    let d_self_consistent =
        0.5 * (self_consistent_plus.energy_per_cell - self_consistent_minus.energy_per_cell);
    let in_sector = |run: &SpiralEnergy| {
        run.moment_magnitude > 1.0e-6 && run.spiral_residual <= 1.0e-6 * run.moment_magnitude
    };
    let self_consistent_in_sector =
        in_sector(&self_consistent_plus) && in_sector(&self_consistent_minus);
    let converged = reference_plus.converged
        && reference_minus.converged
        && self_consistent_plus.converged
        && self_consistent_minus.converged;
    let mut warnings = vec![
        format!(
            "MODEL [dmi] E_DM(q_s) = (E(+q_s) - E(-q_s))/2 per cell with q_s = {q:?} on {cells} \
             cells; zeta provenance: {}. {}",
            operator.parameters.provenance(),
            operator.parameters.limitation()
        ),
        format!(
            "MODEL [dmi] first order: <H_SO> on the PROJECTED spiral states converged without \
             H_SO, exactly linear in zeta; E1(+q) = {first_order_plus:+.6e}, E1(-q) = \
             {first_order_minus:+.6e} Eh/cell, odd part {d_first_order:+.6e}, even part \
             {symmetric_first_order:+.6e}. The reference odd part without H_SO is \
             {reference_odd_part:+.3e} (a structural zero, measured). Mapping onto a D vector \
             is a model statement: for one magnetic atom per cell and a planar spiral \
             advancing by q_s.a per cell, E_DM = D_z m^2 sin(q_s.a) with m the moment reported \
             beside it (max |m_A| = {:.6e}) [experimental]",
            reference_plus.moment_magnitude
        ),
        format!(
            "MODEL [dmi] self-consistent: the UNCONSTRAINED spinor SCF with H_SO in the Fock, \
             E(+q) = {:+.10} / E(-q) = {:+.10} Eh/cell, odd part {d_self_consistent:+.6e}; \
             spiral residuals {:.3e} / {:.3e} at max |m_A| {:.3e} / {:.3e} -> {}",
            self_consistent_plus.energy_per_cell,
            self_consistent_minus.energy_per_cell,
            self_consistent_plus.spiral_residual,
            self_consistent_minus.spiral_residual,
            self_consistent_plus.moment_magnitude,
            self_consistent_minus.moment_magnitude,
            if self_consistent_in_sector {
                "both runs stayed in the spiral sector, so this odd part is E_DM to all orders \
                 in zeta at this q_s"
            } else {
                "a run LEFT the spiral sector: this odd part belongs to whatever state it \
                 relaxed into, not to E_DM(q_s); the first-order number is the deliverable"
            }
        ),
    ];
    for run in [
        &reference_plus,
        &reference_minus,
        &self_consistent_plus,
        &self_consistent_minus,
    ] {
        for line in &run.warnings {
            if !warnings.contains(line) {
                warnings.push(line.clone());
            }
        }
    }
    if !converged {
        warnings.push(
            "WARNING [dmi] a spinor SCF did not converge; the energies are reported with \
             converged = false"
                .to_string(),
        );
    }
    Ok(DzyaloshinskiiMoriya {
        q_s: q,
        cells,
        operator,
        reference_plus,
        reference_minus,
        reference_odd_part,
        first_order_plus,
        first_order_minus,
        d_first_order,
        symmetric_first_order,
        self_consistent_plus,
        self_consistent_minus,
        d_self_consistent,
        self_consistent_in_sector,
        converged,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Magnetic anisotropy: the magnetic anisotropy energy on the same operator
// ---------------------------------------------------------------------------

/// One moment direction of [`MagneticAnisotropy`].
#[derive(Clone, Debug)]
pub struct AnisotropyAxis {
    /// The requested moment direction (unit vector).
    pub axis: [f64; 3],
    /// `Σ_occ ε` of the collinear reference rotated to `axis`, WITHOUT `H_SO`:
    /// axis-independent by SU(2) covariance, which `reference_band_spread`
    /// measures.
    pub band_energy_reference: f64,
    /// `Σ_occ ε` of the same Fock WITH `H_SO`, one diagonalization.
    pub band_energy: f64,
    /// `band_energy − band_energy_reference`: the force-theorem spin–orbit
    /// energy of this orientation (second order in `ζ` for a real reference).
    pub force_theorem_shift: f64,
    /// `E_el` of the UNCONSTRAINED spinor SCF with `H_SO`, started from the
    /// rotated collinear density.
    pub self_consistent_energy: f64,
    /// `self_consistent_energy − reference_energy`.
    pub self_consistent_shift: f64,
    /// The net moment `Σ_A m⃗_A` of the self-consistent state.
    pub moment: [f64; 3],
    /// Angle (radians) between `moment` and `axis`; the SCF is unconstrained,
    /// so a moment that turned away from the requested axis is REPORTED here,
    /// not corrected. `None` when the relaxed moment collapsed (`|m| ≤ 1e-8`),
    /// where no direction exists.
    pub moment_deviation: Option<f64>,
    /// The self-consistent SCF converged.
    pub converged: bool,
    /// Its cycle count.
    pub cycles: usize,
}

/// The magnetic anisotropy energy of a collinear open-shell reference under
/// `H_SO` (magnetic anisotropy, design §8.7).
///
/// # Two routes, one operator
///
/// * **Force theorem**: the collinear reference density is rotated to each
///   requested axis (`P → (U ⊗ 1) P (U ⊗ 1)†`), its spinor Fock is built,
///   `H_SO` is added, and the Aufbau sum of the lowest `N` spinor levels is
///   taken — ONE diagonalization per axis, no SCF. The difference between
///   axes is the NON-self-consistent second-order anisotropy (the order the
///   anisotropy of a real reference starts at; its first order vanishes
///   exactly, as `spin_orbit_scf` measures).
/// * **Self-consistent** (the deliverable where the moment stayed on the
///   axis): the unconstrained spinor SCF with `H_SO` from the same rotated
///   guess. Nothing holds the moment on the requested axis, so where it
///   turned is reported as `moment_deviation`, and the energy is that of the
///   state it relaxed into.
///
/// MEASURED on the NH `³Σ⁻` triplet (`tests/spin_orbit_mae.rs`): both are
/// second order in `ζ` (ratios 3.99 / 3.97 on doubling), and the
/// self-consistent anisotropy is **3.0 times** the force-theorem one — the
/// relaxation of the spin density under `H_SO` is not a small correction
/// in this model, so the force theorem is reported as the estimate it is
/// and never substituted for the self-consistent number.
///
/// # Gates (`tests/spin_orbit_mae.rs`)
///
/// The reference band energy is axis-independent (SU(2)); on a linear
/// molecule the two perpendicular axes are degenerate while the parallel axis
/// is not (the zero-field splitting of a `³Σ⁻` state); both anisotropies are
/// second order in `ζ`; their ratio is a measured constant of the system.
#[derive(Clone, Debug)]
pub struct MagneticAnisotropy {
    /// `H_SO`.
    pub operator: SpinOrbitOperator,
    /// The zero-`ζ` spinor SCF on the same path (the reference the
    /// self-consistent shifts are taken against).
    pub reference_energy: f64,
    /// One entry per requested axis, in order.
    pub axes: Vec<AnisotropyAxis>,
    /// `max − min` of `band_energy_reference` over the axes: a structural zero.
    pub reference_band_spread: f64,
    /// `force_theorem_shift[i] − force_theorem_shift[0]`.
    pub force_theorem_anisotropy: Vec<f64>,
    /// `self_consistent_shift[i] − self_consistent_shift[0]`.
    pub self_consistent_anisotropy: Vec<f64>,
    /// Every SCF converged.
    pub converged: bool,
    /// design §2.2.
    pub warnings: Vec<String>,
}

/// The anisotropy energy over `axes` (any non-zero vectors; normalized here).
///
/// # Errors
/// An empty axis list or a zero axis (`InvalidInput`); a `k`-point stack or a
/// smeared reference; everything [`spin_orbit_operator`] refuses.
pub fn magnetic_anisotropy(
    state: &mut GeneratedScfState,
    model: &ZetaModel,
    axes: &[[f64; 3]],
    options: &SpinOrbitScfOptions,
) -> Result<MagneticAnisotropy> {
    if axes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "magnetic anisotropy: give at least one moment direction".to_string(),
        ));
    }
    if state.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the magnetic anisotropy on a k-point stack (the spinor SCF and the \
                      force-theorem diagonalization are Gamma / molecular objects)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    crate::hessian::cpscf::refuse_smeared_reference(
        &state.electronic_state,
        "the magnetic anisotropy (integer Aufbau over the merged spinor spectrum)",
    )?;
    let operator = spin_orbit_operator(&state.scc_potential, model)?;
    let route = options.route;
    let h_core = extract_core_hamiltonian(state, route)?;
    let overlap = state.overlap.clone();
    let (alpha, beta) = match (
        state.electronic_state.alpha_density.as_ref(),
        state.electronic_state.beta_density.as_ref(),
    ) {
        (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
        _ => {
            // A closed shell has nothing to orient: the rotated reference is
            // the same density on every axis, every shift is a structural
            // zero and the moment direction is undefined (the CLI matrix
            // caught this as a NaN in the moment deviation on H2).
            return Err(GxtbError::InvalidInput(
                "the magnetic anisotropy needs a SPIN-POLARIZED reference (a collinear open \
                 shell): a closed-shell singlet carries no moment to orient, so its energy is \
                 the same on every axis and every entry would be a structural zero with an \
                 undefined moment direction. Converge the state with a spin multiplicity above \
                 1 (--uhf N) and ask again"
                    .to_string(),
            ));
        }
    };
    let electrons = electron_count(&alpha, &beta, &overlap)?;
    let occupation = SpinorOccupation::Aufbau { electrons };
    let collinear = SpinBlockDensity::from_collinear(&alpha, &beta)?;
    let zero = SpinBlockOperator::zeros(operator.nao());
    let reference_input = NoncollinearScfInput {
        h_core: h_core.clone(),
        overlap: overlap.clone(),
        occupation,
        initial: collinear,
        route,
    };
    let reference = run_noncollinear_scf_with_field(
        &reference_input,
        &mut state.scc_potential,
        &options.scf,
        &zero,
    )?;
    let mut entries = Vec::with_capacity(axes.len());
    let mut warnings = Vec::new();
    let mut converged = reference.converged;
    for raw in axes {
        let axis = super::noncollinear::unit_spin_axis(*raw)?;
        let rotation = rotation_taking_z_to(axis)?;
        let rotated = reference.density.rotated(&rotation)?;
        // The force theorem: one spinor Fock at the rotated reference density,
        // diagonalized without and with H_SO.
        let terms =
            noncollinear_focks_with_core(&mut state.scc_potential, &rotated, Some(&h_core), route)?;
        let (levels_reference, _) = spinor_aufbau(&terms.fock, &overlap, occupation)?;
        let mut with_soc = terms.fock.clone();
        add_spinor_operator(&mut with_soc, &operator.operator)?;
        let (levels, _) = spinor_aufbau(&with_soc, &overlap, occupation)?;
        let band_energy_reference: f64 = levels_reference.iter().take(electrons).sum();
        let band_energy: f64 = levels.iter().take(electrons).sum();
        // The self-consistent companion, from the same rotated guess.
        let input = NoncollinearScfInput {
            h_core: h_core.clone(),
            overlap: overlap.clone(),
            occupation,
            initial: rotated,
            route,
        };
        let relaxed = run_noncollinear_scf_with_field(
            &input,
            &mut state.scc_potential,
            &options.scf,
            &operator.operator,
        )?;
        converged &= relaxed.converged;
        let mut moment = [0.0_f64; 3];
        for shell in &relaxed.magnetization {
            for component in 0..3 {
                moment[component] += shell[component];
            }
        }
        let magnitude =
            (moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2]).sqrt();
        let moment_deviation = if magnitude > 1.0e-8 {
            let cos = (moment[0] * axis[0] + moment[1] * axis[1] + moment[2] * axis[2]) / magnitude;
            Some(cos.clamp(-1.0, 1.0).acos())
        } else {
            // A moment that collapsed has no direction; `None` is the typed
            // absence, never a NaN on a surface.
            None
        };
        for line in &relaxed.warnings {
            if !warnings.contains(line) {
                warnings.push(line.clone());
            }
        }
        entries.push(AnisotropyAxis {
            axis,
            band_energy_reference,
            band_energy,
            force_theorem_shift: band_energy - band_energy_reference,
            self_consistent_energy: relaxed.energy_electronic,
            self_consistent_shift: relaxed.energy_electronic - reference.energy_electronic,
            moment,
            moment_deviation,
            converged: relaxed.converged,
            cycles: relaxed.cycles,
        });
    }
    let (min, max) = entries
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), e| {
            (
                lo.min(e.band_energy_reference),
                hi.max(e.band_energy_reference),
            )
        });
    let reference_band_spread = max - min;
    let force_theorem_anisotropy: Vec<f64> = entries
        .iter()
        .map(|e| e.force_theorem_shift - entries[0].force_theorem_shift)
        .collect();
    let self_consistent_anisotropy: Vec<f64> = entries
        .iter()
        .map(|e| e.self_consistent_shift - entries[0].self_consistent_shift)
        .collect();
    warnings.insert(
        0,
        format!(
            "MODEL [mae] force theorem: the collinear reference rotated to each axis, one spinor \
             diagonalization with H_SO, the Aufbau sum of the lowest {electrons} spinor levels; \
             the difference between axes is the NON-self-consistent second-order anisotropy \
             (measured on NH: a third of the self-consistent value, both scaling as zeta^2). \
             Reference band-energy spread over the axes {reference_band_spread:.3e} Eh (a \
             structural zero by SU(2) covariance). zeta provenance: {}. {}",
            operator.parameters.provenance(),
            operator.parameters.limitation()
        ),
    );
    warnings.insert(
        1,
        "MODEL [mae] self-consistent (the deliverable where moment_deviation is small): the \
         UNCONSTRAINED spinor SCF with H_SO from the same rotated guess; nothing holds the \
         moment on the requested axis, so each entry reports where its moment ended up \
         (moment_deviation, radians) and its energy is that of the state it relaxed into \
         [experimental]"
            .to_string(),
    );
    if !converged {
        warnings.push(
            "WARNING [mae] a spinor SCF did not converge; the self-consistent energies are \
             reported with converged = false"
                .to_string(),
        );
    }
    Ok(MagneticAnisotropy {
        operator,
        reference_energy: reference.energy_electronic,
        axes: entries,
        reference_band_spread,
        force_theorem_anisotropy,
        self_consistent_anisotropy,
        converged,
        warnings,
    })
}

/// The `SU(2)` rotation taking `ẑ` to `axis` (unit), about `ẑ × axis`.
fn rotation_taking_z_to(axis: [f64; 3]) -> Result<SpinRotation> {
    let [x, y, z] = super::noncollinear::unit_spin_axis(axis)?;
    let transverse = x.hypot(y);
    // Use the large spinor component to compute the small one. Near the
    // south pole an angle in radians can round to pi while the transverse
    // component of the requested spin is still representable.
    let (north, re, im) = if z >= 0.0 {
        let north = (0.5 * (1.0 + z)).sqrt();
        (north, x / (2.0 * north), y / (2.0 * north))
    } else if transverse == 0.0 {
        // A half turn about x is one valid gauge at the pole.
        (0.0, 0.0, -1.0)
    } else {
        let south = (0.5 * (1.0 - z)).sqrt();
        (transverse / (2.0 * south), south * (x / transverse), south * (y / transverse))
    };
    Ok(SpinRotation {
        u: [[[north, 0.0], [-re, im]], [[re, im], [north, 0.0]]],
    })
}

#[cfg(test)]
mod rotation_tests {
    #[test]
    fn spin_projector_preserves_the_requested_transverse_direction_at_both_poles() {
        let mut worst = 0.0_f64;
        for sign in [1.0, -1.0] {
            for d in [0.0, 2.0_f64.powi(-18), 2.0_f64.powi(-24), 2.0_f64.powi(-30),
                      2.0_f64.powi(-70), 2.0_f64.powi(-500)] {
                let axis = [0.6*d, 0.8*d, sign*(1.0-d*d).sqrt()];
                let rotation = super::rotation_taking_z_to(axis).unwrap();
                let so3 = rotation.so3();
                // U |up><up| U^dagger gives explicit Pauli components.
                let [a,b] = rotation.u[0][0];
                let [c,d_im] = rotation.u[1][0];
                let projected = [2.0*(a*c+b*d_im),2.0*(a*d_im-b*c),a*a+b*b-c*c-d_im*d_im];
                let norm = a*a + b*b + c*c + d_im*d_im;
                assert!(rotation.u.iter().flatten().flatten().all(|v| v.is_finite()));
                assert!((norm - 1.0).abs() < 2.0e-15);
                for i in 0..3 {
                    assert!((so3[i][2] - axis[i]).abs() < 4e-16);
                    if axis[i] != 0.0 {
                        worst = worst.max((projected[i]/axis[i]-1.0).abs());
                        assert!(projected[i] != 0.0);
                    } else {
                        assert_eq!(projected[i],0.0);
                    }
                }
            }
        }
        println!("spin projector relative error near both poles {worst:.3e}");
        assert!(worst < 2.0e-14);
    }
}
