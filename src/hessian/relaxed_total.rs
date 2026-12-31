// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! **Tier-2 relaxed analytic Hessian** (closed shell, Scheme A of the earlier plan).
//!
//! The Hessian is the Jacobian of the fully-relaxed gradient (what the
//! FD-reference route in [`super::numerical`] differences). Analytically
//! that splits into the Tier-1 frozen-(P,W) Hessian
//! `L_ab` ([`super::frozen_total::frozen_density_hessian`]) plus the density
//! relaxation, which Scheme A decomposes into
//!
//! ```text
//!   H_ab = L_ab
//!        + 2 sum_ai f_i R^a_ai U^b_ai                        (i)  occ-virt response
//!        + [ Tr(F_R,a P_b^S) - Tr(S_a W_b^{S,known}) ]        (ii) KNOWN occ-occ metric
//!        (+ post-SCF G_a^post : P_b -- empty for g-xTB: every density-dependent
//!           term's potential is in the SCC Fock, verified by the kernel audits)
//! ```
//!
//! where per coordinate `a`:
//! - `R^a` is the CPHF geometry RHS ([`super::cpscf::cphf_geometry_rhs`]),
//! - `U^a` solves `(D + K_U) U^a = -R^a` ([`crate::response::solver::solve`],
//!   the unified Jacobi-PCG solver of design §2.2; the retired `solve_cphf` loop
//!   is its `#[cfg(test)]` bit-identity reference),
//! - `P_a^S` is the KNOWN metric density response and `W_a^{S,known}` the KNOWN
//!   metric energy-weighted-density response (both on
//!   [`super::cpscf::OccVirtResponsePropagator`]; the latter is the review's
//!   deepest catch -- `g_a` carries the Pulay `-Tr(W S_a)`, so the metric piece
//!   needs BOTH the density AND the `W` response),
//! - `G_a^{var} : X = Tr(F_R,a X)` by Maxwell symmetry (the density derivative of
//!   the variational fixed-density gradient row IS the mixed derivative
//!   `dF/dR_a|_P`, because the SCC Fock is the energy's density derivative).
//!
//! `F_R,a = dF/dR_a|_P` comes from the ANALYTIC per-term columns
//! ([`super::fock_geometry`]); the historical FD bootstrap is gone and the
//! threaded `fd_step` no longer enters the `F_R` path (kept in the signature
//! for interface stability; `let _ = fd_step` marks it). The remaining
//! production FD rows live one level down and are ledger-recorded there:
//! `charge.alpb` and the periodic `aes_mult`/`charge.aes` response rows
//! (fock_geometry header), plus the periodic frozen AES/ACP/H0-anisotropy
//! `FdRow` blocks (frozen_total). The MOLECULAR default path carries no
//! production FD anywhere in this assembly.
//!
//! This assembly IS the production default
//! ([`super::HessianMethod::Analytic`]) for closed- and open-shell input,
//! molecular and periodic (Γ point); [`super::numerical`] remains the
//! independent FD reference.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;

use crate::response::geometry_density::GeometryResponseCache;
use crate::response::perturbation::{PerturbationId, Provenance};
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};

#[cfg(test)]
use super::cpscf::frozen_density_fock_at;
use super::cpscf::{OccVirtResponsePropagator, cphf_geometry_rhs};
use super::cpscf_uhf::{SpinPair, UcphfSystem};
#[cfg(test)]
use super::frozen_total::frozen_density_hessian;

/// The assembled relaxed Hessian together with its diagnostics.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct RelaxedDensityHessian {
    /// Symmetrized relaxed Hessian `L_ab + (i) + (ii)` (3N x 3N).
    pub matrix: Matrix,
    /// The Tier-1 frozen-(P,W) part alone (for diagnostics / term isolation).
    pub frozen: Matrix,
    /// Max |H - H^T| element BEFORE the final symmetrization (reported, not
    /// hidden -- a large value localizes a missing relaxation piece).
    ///
    /// Carried out of the crate on [`super::HessianReport::antisymmetry`] and
    /// ASSERTED on a smeared fixture (`super::tests::
    /// a_smeared_analytic_hessian_runs_closed_and_open_shell`,
    /// `tests/electronic_temperature.rs`), which is the point of measuring it:
    /// `matrix` below is symmetric by construction, so this is the only
    /// surviving evidence about the assembly that produced it -- and the
    /// metallic branch above is a DIFFERENT assembly (theory (17.16) written
    /// out) from the Scheme-A one below, so the integer path's gate does not
    /// cover it.
    pub antisymmetry: f64,
    /// Every CPHF/UCPHF solve converged (design §2.2 convergence-report policy).
    /// `false` means the matrix was built from RETURNED-but-unconverged
    /// amplitudes and `warnings` says which coordinates and how far off.
    pub converged: bool,
    /// The `WARNING [cpscf]` lines of the solves, verbatim (also forwarded to
    /// the warning sink at assembly time; nothing is swallowed).
    pub warnings: Vec<String>,
    /// Largest relative CG residual `‖r‖_g / ‖b‖_g` over the `ndof` coordinate
    /// solves ([`ResponseReport::max_residual`]; `0.0` when every solve
    /// nailed its tolerance immediately).
    pub max_cg_residual: f64,
    /// Total response-operator applications over all Cartesian coordinates.
    pub iterations: usize,
    /// [`Provenance::Analytic`] when every coordinate solve converged,
    /// [`Provenance::Unconverged`] (worst residual + total iterations)
    /// otherwise — [`ResponseReport::provenance`], the single design §2.2
    /// mapping site ([`Provenance::from_convergence`]), so this struct and
    /// `converged`/`warnings` never disagree about what happened.
    pub provenance: Provenance,
}

/// The perturbation name a CPHF warning carries for Cartesian coordinate
/// `a = 3·atom + axis` (the [`PerturbationId`] rendering, e.g. `R(atom 0, x)`).
fn geometry_label(coordinate: usize) -> String {
    PerturbationId::NuclearDisplacement {
        atom: coordinate / 3,
        axis: coordinate % 3,
        q: [0.0; 3],
    }
    .to_string()
}

/// The default budget (MiB) for the transient workspaces of the closed-shell
/// CPHF columns that run at once; `GXTB_CPHF_PARALLEL_BUDGET_MIB` overrides it.
const CPHF_PARALLEL_BUDGET_MIB: usize = 2048;

/// An upper estimate of the dense `nao × nao` matrices one CPHF column holds
/// at once: the RHS and its negative, the solver's amplitude vectors, the
/// kernel's per-sector matrices, `P_a^S`, the known Fock, `W_a^S` and the
/// cached density response.
const CPHF_COLUMN_WORK_MATRICES: usize = 16;

/// The per-spin sibling of [`CPHF_COLUMN_WORK_MATRICES`] for one open-shell
/// UCPHF column: every object twice.
const UCPHF_COLUMN_WORK_MATRICES: usize = 32;

/// How many closed-shell CPHF columns run at once: the budget over one
/// column's work matrices, at least one, at most the pool's thread count.
fn cphf_parallel_concurrency(nao: usize) -> usize {
    response_column_concurrency(nao, CPHF_COLUMN_WORK_MATRICES)
}

/// How many independent response columns (CPHF / UCPHF columns, first-order
/// legs) that each hold about `work_matrices` dense `nao × nao` matrices run
/// at once: the `GXTB_CPHF_PARALLEL_BUDGET_MIB` budget (default
/// [`CPHF_PARALLEL_BUDGET_MIB`]) over one column's work matrices, at least
/// one, at most the pool's thread count.
pub(crate) fn response_column_concurrency(nao: usize, work_matrices: usize) -> usize {
    let budget =
        crate::diagnostics::env_parse_or("GXTB_CPHF_PARALLEL_BUDGET_MIB", CPHF_PARALLEL_BUDGET_MIB)
            .saturating_mul(1024 * 1024);
    let per_column = nao
        .saturating_mul(nao)
        .saturating_mul(std::mem::size_of::<f64>() * work_matrices);
    (budget / per_column.max(1)).clamp(1, rayon::current_num_threads().max(1))
}

/// The read-only inputs every closed-shell CPHF column shares.
struct CphfColumnInputs<'a> {
    propagator: &'a OccVirtResponsePropagator,
    system: &'a ResponseSystem<f64>,
    kernel: &'a (dyn Fn(&Matrix) -> Result<Matrix> + Sync),
    fock_geometry_derivatives: &'a [Matrix],
    overlap_derivatives: &'a [Matrix],
    solver_config: &'a ResponseSolverConfig,
    /// Whether the caller caches `dP/dR_a` (design §12 (response caching and streaming (ii))).
    keep_density_response: bool,
}

/// One solved closed-shell CPHF column, before it is folded into the
/// Hessian (in coordinate order, by the caller).
struct CphfColumn {
    coordinate: usize,
    rhs: Matrix,
    solution: crate::response::solver::ResponseSolution<f64>,
    u: Matrix,
    /// `dP(U^a) + P_a^S`, when the caller caches it.
    density_response: Option<Matrix>,
    /// `Tr(F_R,a' P_a^S) − Tr(S_a' W_a^S)` for every row `a'`.
    column: Vec<f64>,
}

/// One solved open-shell UCPHF column, before it is folded into the Hessian
/// (in coordinate order, by the caller).
struct UcphfColumn {
    rhs: SpinPair,
    solution: crate::response::solver::ResponseSolution<f64>,
    u: SpinPair,
    /// `Σ_s Tr(F_R,a'^s P_a^{S,s}) − Tr(S_a' W_a^{S,s})` for every row `a'`.
    column: Vec<f64>,
}

/// Coordinate `coordinate`'s CPHF column: the RHS, the solve, `U^a`, and the
/// memory-fused metric column — the body of the former serial loop, which
/// read nothing any other coordinate writes.
fn cphf_column(inputs: &CphfColumnInputs<'_>, coordinate: usize) -> Result<CphfColumn> {
    let propagator = inputs.propagator;
    let system = inputs.system;
    let mut kernel = |dp: &Matrix| (inputs.kernel)(dp);
    let ndof = inputs.fock_geometry_derivatives.len();
    let f_r = &inputs.fock_geometry_derivatives[coordinate];
    let s_a = &inputs.overlap_derivatives[coordinate];
    let rhs = cphf_geometry_rhs(propagator, &mut kernel, f_r, s_a)?;
    let neg_rhs = rhs.scaled(-1.0);
    // Convergence-report policy (design §2.2): an unconverged-but-finite
    // solve is RETURNED with `converged = false` and a warning naming the
    // coordinate; only a non-finite / diverging solve is an error.
    let solution = {
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(kernel(dp.single()?)?))
        };
        solver::solve(
            system,
            &mut solver_kernel,
            &Amplitude::from_ov_matrices(system, &[&neg_rhs])?,
            &geometry_label(coordinate),
            inputs.solver_config,
        )?
    };
    let u = solution.amplitudes.to_ov_matrices(system)?.remove(0);
    let p_s = propagator.metric_density_response(s_a)?;
    let density_response = if inputs.keep_density_response {
        let mut density_response = propagator.amplitudes_to_ao_density(&u)?;
        density_response.add_assign(&p_s)?;
        Some(density_response)
    } else {
        None
    };
    // Lambda's known Fock part = F_R,a + K[P_a^S] (EXCLUDES K[dP(U)]).
    let mut fock_known = f_r.clone();
    fock_known.add_assign(&kernel(&p_s)?)?;
    let w_s = propagator.metric_energy_weighted_response(&fock_known, s_a)?;
    // Fold column `a` against every row now, then drop p_s / w_s.
    let column: Vec<f64> = {
        use rayon::prelude::*;
        (0..ndof)
            .into_par_iter()
            .map(|a| {
                trace_product_symmetric(&inputs.fock_geometry_derivatives[a], &p_s)
                    - trace_product_symmetric(&inputs.overlap_derivatives[a], &w_s)
            })
            .collect()
    };
    Ok(CphfColumn {
        coordinate,
        rhs,
        solution,
        u,
        density_response,
        column,
    })
}

/// `Tr(A B)` for symmetric `B` (elementwise sum; all contracted pairs here are
/// symmetric AO matrices).
fn trace_product_symmetric(a: &Matrix, b: &Matrix) -> f64 {
    // `Tr(A B)` for symmetric A,B is `Σ_ij A_ij B_ij` — the flat slice dot of the
    // (row-major, equal-shape) backing arrays (SIMD auto-vectorizable, no bounds
    // checks). This is the O(ndof²·nao²) CPHF metric-column contraction kernel.
    let (a, b) = (a.data(), b.data());
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let mut acc = 0.0;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

/// The molecule with one Cartesian coordinate displaced by `delta` (bohr),
/// preserving the total charge (closed-shell restricted path: multiplicity 1).
/// Test-side helper (the production pipeline displaces inside shared_fd).
#[cfg(test)]
fn displaced_molecule(molecule: &Molecule, coordinate: usize, delta: f64) -> Result<Molecule> {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += delta;
    Molecule::new(atoms, molecule.total_charge())
}

/// The closed-shell (restricted) **relaxed analytic Hessian** with the frozen-P
/// Fock-FD bootstrap for `F_R,a`. See the module docs for the math. Errors on an
/// open-shell state (UCPHF is the Phase-B extension).
///
/// `fd_step` is the geometry step (bohr) for the `F_R,a` central difference;
/// `solver` carries the design §2.2 CPHF solve controls, whole.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_fd_fr(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
) -> Result<RelaxedDensityHessian> {
    relaxed_density_hessian_fd_fr_with_occupation_response(
        calculator,
        molecule,
        options,
        generated,
        frozen_step,
        fd_step,
        solver,
        true,
        None,
    )
}

/// [`relaxed_density_hessian_fd_fr`] that also FILLS a shared
/// [`GeometryResponseCache`] (design §12 (response caching and streaming (ii))) as its `U^{(R)}` loop runs.
///
/// The loop itself is untouched: each column is inserted into the cache after
/// it has been solved and assembled, from the `U^a` and `P_a^S` the Hessian
/// already holds. A later consumer of the same state (the analytic APT of an
/// `--ir` run) then reads those columns instead of solving `3N` more times.
/// Only the CLOSED-SHELL integer-filling branch fills the cache — the
/// Fermi-smeared branch's unknown is `δρ`, not `U`, and the open-shell branch
/// is a different (per-spin) response, so neither can hand the APT a column it
/// could use.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_fd_fr_caching(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
    cache: &mut GeometryResponseCache,
) -> Result<RelaxedDensityHessian> {
    relaxed_density_hessian_fd_fr_with_occupation_response(
        calculator,
        molecule,
        options,
        generated,
        frozen_step,
        fd_step,
        solver,
        true,
        Some(cache),
    )
}

/// [`relaxed_density_hessian_fd_fr`] with the metallic DFPT occupation response
/// switchable — the FALSIFIER seam of theory §17.6, and nothing else.
///
/// `occupation_response: false` on a Fermi-smeared state returns a matrix
/// that is WRONG ON PURPOSE: the variational space is restricted to the
/// off-diagonal `δρ` and the `δN = 0` constraint is dropped. It exists so a
/// gate can show that `d²A/dR²` MOVES by a measurable amount when `δf` is
/// present; if it did not, the fixture would not be metallic enough for the
/// enabled numbers to prove anything. The structural identities (the acoustic
/// sum rule, symmetry) do NOT move — a consistently restricted variational
/// minimum is still a symmetric second derivative — so their survival is not
/// evidence, which is exactly why the falsifier has to be the VALUE.
///
/// On the integer path the flag is a no-op: there are no diagonal unknowns to
/// drop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_fd_fr_with_occupation_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
    occupation_response: bool,
    mut cache: Option<&mut GeometryResponseCache>,
) -> Result<RelaxedDensityHessian> {
    // The caller's design §2.2 solver config, WHOLE. It used to arrive as the
    // two scalars `(cg_max_iterations, cg_tolerance)` and the other four
    // controls were re-defaulted here, which silently dropped an
    // `accept_residual` / `divergence_factor` / `min_denominator` /
    // `preconditioner_floor` a caller had set.
    let solver_config = *solver;
    if let Some(cache) = cache.as_deref() {
        // Refuse a mismatched cache BEFORE any work: a column solved to a
        // different tolerance, or around a different state, is a different
        // column (design §12 (response caching and streaming (ii))).
        cache.require_solver_config(&solver_config)?;
        cache.require_response_inputs(calculator, molecule, options, generated)?;
    }
    let state = &generated.electronic_state;
    if state.alpha_density.is_some() {
        return Err(GxtbError::InvalidInput(
            "relaxed_density_hessian_fd_fr is closed-shell (restricted) only; \
             the coupled UCPHF is the Phase-B extension"
                .to_string(),
        ));
    }
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("converged density required".to_string()))?
        .clone();
    let fock = state
        .fock
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("converged Fock required".to_string()))?
        .clone();
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("overlap required".to_string()))?
        .clone();
    // design §12 (response caching and streaming (iv)): BORROWED, never cloned. `∂S/∂R` is the full
    // `3N × nao²` buffer the state already owns for the whole call
    // (1.59 GiB at 255 atoms / nao 510, 192 MiB at 126 atoms / nao 252), so
    // the clone was a second copy of the single largest object on this path.
    // `state` is `&generated.electronic_state` and outlives every use below
    // (the CPHF kernel closure only takes `&mut generated.scc_potential`), so
    // the borrow is exactly as long-lived as the copy was.
    let overlap_derivatives: &[Matrix] = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("overlap derivatives required".to_string()))?;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let timing = crate::diagnostics::env_flag("DIAG_HESSIAN_TIMING");
    let t0 = std::time::Instant::now();

    // NO displaced-state pass on the closed-shell path: every frozen block
    // (AES / lambda+ri / H0-anisotropy) and F_R is FULLY ANALYTIC now.
    let shared = super::shared_fd::SemiAnalyticFdBlocks::default();
    // FULLY-ANALYTIC F_R columns (no displaced-state rebuilds -- the FD
    // bootstrap was O((3N)^2) derivative-buffer work; the analytic column is
    // O(pairs) each). `fd_step` no longer enters the F_R path.
    let _ = fd_step;
    // ALL 3N F_R columns with the coordinate-independent AES ingredients built
    // ONCE (removes the O(N) qvszp_moment_response_drivers redundancy that
    // dominated large-system F_R); internally rayon-parallel over coordinates.
    let fock_geometry_derivatives: Vec<Matrix> = {
        let fr_scope = crate::profiler::profile_scope("hessian.relaxed.fr");
        let columns = super::fock_geometry::analytic_fock_geometry_derivatives_all(
            calculator, molecule, options, generated, &density,
        )?;
        drop(fr_scope);
        columns
    };

    if timing {
        eprintln!("HESSIAN TIMING: shared FD pass = {:.2?}", t0.elapsed());
    }
    let t_frozen = std::time::Instant::now();

    // --- Tier-1 frozen-(P,W) part (consumes the shared blocks) ---------------
    let frozen = {
        let frozen_scope = crate::profiler::profile_scope("hessian.relaxed.frozen");
        let frozen = super::frozen_total::frozen_density_hessian_with_shared(
            calculator,
            molecule,
            options,
            state,
            frozen_step,
            Some(&shared),
        )?;
        drop(frozen_scope);
        frozen
    };
    if timing {
        eprintln!("HESSIAN TIMING: frozen L = {:.2?}", t_frozen.elapsed());
    }
    let t_cphf = std::time::Instant::now();

    // --- Propagator (valence electron count = round(Tr(P S))) ----------------
    let electrons = trace_product_symmetric(&density, &overlap).round() as usize;

    // ---- metallic DFPT: the Fermi-smeared route (theory §17) --------------------
    //
    // At `kT > 0` the frozen `(P, W)` leg is built from the Fermi–Dirac
    // filling the SCF converged, so the response leg must be too — and it must
    // additionally carry the OCCUPATION response `δf` and the Fermi-level
    // shift `δμ`, which the integer propagator has no representation for. The
    // unknown here is the band-pair density `δρ`, not the orbital rotation
    // `U`: at a partially occupied pair `g = f_n − f_m → 0` together with
    // `Δε → 0`, so `U = δρ/g` diverges while `δρ` stays finite (theory §17.5).
    //
    // The assembly is (17.16) directly — `Tr(F^{(a)}_frozen P^b) −
    // Tr(S^{(a)} W^b)` with the FULL first derivatives — rather than the
    // Scheme-A reorganisation the integer branch below uses. The two are the
    // same number (theory §5); writing the metallic one in the form the theory
    // states keeps the `δf` legs of `P^b` and `W^b` visible instead of folded
    // into an inner product.
    if let Some(kt) = state.electronic_kt.filter(|value| *value > 0.0) {
        let smeared = super::metallic::MolecularSmearedState::from_converged_restricted(
            &fock, &overlap, electrons, kt,
        )?;
        let smeared = if occupation_response {
            smeared
        } else {
            smeared.without_occupation_response()
        };
        let mut kernel = |dp: &Matrix| {
            super::cpscf::cpscf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                options,
                dp,
            )
        };
        let mut report = ResponseReport::new();
        let mut raw = frozen.matrix.clone();
        let mut worst_electron_defect = 0.0f64;
        let mut largest_delta_f = 0.0f64;
        for b in 0..ndof {
            let label = geometry_label(b);
            let response = smeared.solve(
                &fock_geometry_derivatives[b],
                overlap_derivatives
                    .get(b)
                    .ok_or_else(|| GxtbError::InvalidInput("overlap derivative".to_string()))?,
                &mut kernel,
                &label,
                &solver_config,
            )?;
            report.absorb_summary(
                crate::response::solver::SolveSummary {
                    perturbation: label,
                    residual: response.residual,
                    iterations: response.iterations,
                    converged: response.converged,
                },
                &response.warnings,
            );
            worst_electron_defect =
                worst_electron_defect.max(response.occupation.electron_defect.abs());
            largest_delta_f = largest_delta_f.max(response.occupation.max_delta_f);
            // Fold column `b` against every row `a` now, then drop `P^b` /
            // `W^b`: peak residency stays at O(nao²), not O(ndof · nao²).
            let column: Vec<f64> = {
                use rayon::prelude::*;
                (0..ndof)
                    .into_par_iter()
                    .map(|a| {
                        trace_product_symmetric(&fock_geometry_derivatives[a], &response.density)
                            - trace_product_symmetric(
                                &overlap_derivatives[a],
                                &response.energy_weighted,
                            )
                    })
                    .collect()
            };
            for (a, value) in column.into_iter().enumerate() {
                raw[(a, b)] += value;
            }
        }
        if timing {
            eprintln!(
                "HESSIAN TIMING: metallic CPHF loop = {:.2?}",
                t_cphf.elapsed()
            );
        }
        // The `δN = 0` constraint is imposed by the projector, so this is a
        // MEASUREMENT of what the solve actually did, not a check that can be
        // satisfied by construction elsewhere (theory §17.4, gate 3).
        if !(worst_electron_defect <= 1.0e-9 * largest_delta_f.max(1.0)) {
            report.warnings.push(format!(
                "{} the occupation response does not conserve the electron count: worst \
                 |Σ_n δf_n| = {worst_electron_defect:.3e} against max |δf| = \
                 {largest_delta_f:.3e}. δμ is the multiplier of exactly that constraint, so a \
                 defect means the projected solve left the constraint surface",
                crate::response::solver::WARNING_PREFIX
            ));
            report.converged = false;
        }
        let mut antisymmetry = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                antisymmetry = antisymmetry.max((raw[(a, b)] - raw[(b, a)]).abs());
            }
        }
        let mut matrix = raw;
        matrix.symmetrize();
        let provenance = report.provenance();
        report.emit();
        // The FD-ingredient rule (design §15(e)), as at the two integer-path
        // returns below. This SMEARED branch returns before them, so it needs
        // the rule of its own — which is how a periodic smeared Hessian went
        // on reporting `Analytic` after the other two were fixed (measured
        // by the gate, not by reading).
        let mut warnings = report.warnings;
        let provenance = inherit_finite_difference_rows(
            molecule,
            &*generated,
            &frozen,
            provenance,
            &mut warnings,
        );
        return Ok(RelaxedDensityHessian {
            matrix,
            frozen: frozen.matrix,
            antisymmetry,
            converged: report.converged,
            max_cg_residual: report.max_residual,
            iterations: report.iterations,
            warnings,
            provenance,
        });
    }
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)?;
    // The unified response system over the propagator (design §2.2 (the unified response solver):
    // the same Jacobi-PCG loop as the retired `solve_cphf`, bit-identical).
    let system = crate::response::axial_null::molecular_restricted_with_axial_modes(
        molecule, generated, &propagator,
    )?;
    let soft_mode =
        crate::response::soft_reference::near_axial_mode(molecule, generated, &[&propagator], &system)?;
    let mut report = ResponseReport::new();

    // --- Per-coordinate response ingredients ---------------------------------
    // FULLY-ANALYTIC CPHF kernel K = dF/dP (charge sector + D4 charge + AES +
    // unified exchange -- machine-precision per-term responses; the FD
    // `SccFockKernelAction` remains as the test reference only). Prepared
    // HERE, once: the AES moment-block cache and the exchange sector's two
    // state-constant terms, so the kernel reads shared data only and the
    // coordinates can share it (`cpscf::PreparedCpscfKernel`, the same matrix
    // per application bit for bit).
    let prepared =
        super::cpscf::PreparedCpscfKernel::new(state, &mut generated.scc_potential, options)?;
    let kernel = |dp: &Matrix| prepared.apply(dp);
    // A nearly linear molecule whose π-shell turn the reference does not
    // resolve: solve in its complement so a value comes out, and flag it.
    let mut unresolved_soft: Option<f64> = None;
    let system = {
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(kernel(dp.single()?)?))
        };
        match crate::response::soft_reference::unresolved_soft_mode(
            soft_mode.as_ref(),
            &system,
            &mut solver_kernel,
        )? {
            Some((mode, curvature)) => {
                unresolved_soft = Some(curvature);
                system.with_soft_space(vec![mode])?
            }
            None => system,
        }
    };
    let mut rhs_all = Vec::with_capacity(ndof);
    let mut amplitudes_all = Vec::with_capacity(ndof);
    // (ii) metric term, MEMORY-FUSED: instead of storing the ndof AO-sized
    // metric density / energy-weighted responses (`p_s` / `w_s`, each nao x nao
    // -> O(ndof * nao^2) peak), contract each against ALL `F_R,a` / `S_a`
    // immediately and keep only the ndof x ndof scalar column
    // `metric_trace[a][b] = Tr(F_R,a p_s^b) - Tr(S_a w_s^b)`. Peak drops to
    // O(ndof^2); value-identical to the two-pass form.
    let mut metric_trace = Matrix::zeros(ndof, ndof);
    // The `3N` coordinates are INDEPENDENT solves over read-only inputs, so
    // they run in parallel (design §12 PERF), a bounded number at a time (each
    // holds a handful of `nao × nao` work matrices, see
    // `cphf_parallel_concurrency`), and are folded below strictly in
    // coordinate order: the report, the cache and the error that surfaces
    // first are those of the serial loop, and every column is computed by the
    // same code on the same inputs.
    let inputs = CphfColumnInputs {
        propagator: &propagator,
        system: &system,
        kernel: &kernel,
        fock_geometry_derivatives: &fock_geometry_derivatives,
        overlap_derivatives,
        solver_config: &solver_config,
        keep_density_response: cache.is_some(),
    };
    let coordinates: Vec<usize> = (0..ndof).collect();
    let cphf_scope = crate::profiler::profile_scope("hessian.relaxed.cphf");
    for chunk in coordinates.chunks(cphf_parallel_concurrency(density.nrows())) {
        use rayon::prelude::*;
        let solved: Vec<Result<CphfColumn>> = chunk
            .par_iter()
            .map(|&coordinate| cphf_column(&inputs, coordinate))
            .collect();
        for solved in solved {
            let CphfColumn {
                coordinate,
                rhs,
                solution,
                u,
                density_response,
                column,
            } = solved?;
            let b = coordinate;
            report.absorb(&solution);
            // design §12 (response caching and streaming (ii)): hand this column to the shared cache. `dP/dR_a
            // = dP(U^a) + P_a^S` is assembled (in `cphf_column`) from exactly
            // the two objects `response::geometry_density` assembles it from,
            // in the same order, so a consumer reading it gets the
            // bit-identical column. Nothing above changed: the solve happened
            // either way.
            if let (Some(cache), Some(density_response)) = (cache.as_deref_mut(), density_response)
            {
                let summary = crate::response::solver::SolveSummary {
                    perturbation: solution.perturbation.clone(),
                    residual: solution.residual,
                    iterations: solution.iterations,
                    converged: solution.converged,
                };
                cache.insert_solved(
                    coordinate,
                    crate::response::geometry_density::GeometryResponseColumn {
                        density: density_response,
                        amplitude: Some(u.clone()),
                        spin: None,
                    },
                    &summary,
                    &solution.warnings,
                )?;
            }
            for (a, value) in column.into_iter().enumerate() {
                metric_trace[(a, b)] = value;
            }
            rhs_all.push(rhs);
            amplitudes_all.push(u);
        }
    }
    if timing {
        eprintln!(
            "HESSIAN TIMING: CPHF RHS+solve loop = {:.2?}",
            t_cphf.elapsed()
        );
    }
    if soft_mode.is_some() {
        let rhs_amplitudes: Vec<Amplitude<f64>> = rhs_all
            .iter()
            .map(|rhs| Amplitude::from_ov_matrices(&system, &[rhs]))
            .collect::<Result<_>>()?;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(kernel(dp.single()?)?))
        };
        if let Some(warning) = crate::response::soft_reference::check_unresolved_soft_response(
            molecule,
            soft_mode,
            &system,
            &mut solver_kernel,
            &rhs_amplitudes,
        )? {
            if unresolved_soft.is_none() {
                report.warnings.push(warning);
                report.converged = false;
            }
        }
    }
    if let Some(curvature) = unresolved_soft {
        report.warnings.push(crate::response::soft_reference::unresolved_orientation_warning(curvature));
        report.converged = false;
    }

    // --- Assembly: H_raw = L + (i) + (ii), report antisymmetry, symmetrize ---
    drop(cphf_scope);
    let assemble_scope = crate::profiler::profile_scope("hessian.relaxed.assemble");
    let mut raw = frozen.matrix.clone();
    for a in 0..ndof {
        for b in 0..ndof {
            // (i) 2 sum_ai f_i R^a_ai U^b_ai  == <R^a, U^b>_f.
            let orbital = propagator.inner_product_f(&rhs_all[a], &amplitudes_all[b]);
            // (ii) Tr(F_R,a P_b^S) - Tr(S_a W_b^{S,known}) (memory-fused above).
            raw[(a, b)] += orbital + metric_trace[(a, b)];
        }
    }
    let mut antisymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            antisymmetry = antisymmetry.max((raw[(a, b)] - raw[(b, a)]).abs());
        }
    }
    let mut matrix = raw;
    matrix.symmetrize();
    drop(assemble_scope);
    // Convergence-report policy: `provenance()` is read from `report` BEFORE
    // any field of it is moved out (it borrows the whole struct). The
    // warnings go to the sink NOW (the production `analytic_hessian_report`
    // entry carries this same `converged`/`warnings`/`provenance` triple
    // onward, but callers of the bare-`Matrix` `analytic_hessian` wrapper
    // never see them any other way) AND travel with the result.
    let provenance = report.provenance();
    report.emit();
    // design §15(e): a second derivative standing on a finite-difference
    // ingredient is not an analytic second derivative. Under PBC the frozen
    // part sums the periodic finite-difference rows, and under the DIAG_PERIODIC_AES_FR_FD
    // switch the `F_R` columns carry the retired the periodic AES F_R AES rows; the 2n+1
    // assembly is exact on whatever it is handed, and the label names what
    // it was handed — the rule `response::cubic_force` and `dfpt::dynmat_q`
    // apply too. Until this route reported `Analytic` with no
    // warning, which is what an audit measured.
    let mut warnings = report.warnings;
    let provenance =
        inherit_finite_difference_rows(molecule, &*generated, &frozen, provenance, &mut warnings);
    Ok(RelaxedDensityHessian {
        matrix,
        frozen: frozen.matrix,
        antisymmetry,
        converged: report.converged,
        max_cg_residual: report.max_residual,
        iterations: report.iterations,
        warnings,
        provenance,
    })
}

/// The UNRESTRICTED (UHF-UCPHF) **relaxed analytic Hessian** -- Phase B. The
/// per-spin Scheme-A decomposition with `f = 1` occupations:
///
/// ```text
///   H_ab = L_ab
///        + sum_s <R^{a,s}, U^{b,s}>_f                     (i)  occ-virt response
///        + sum_s [ Tr(F_R,a^s P_b^{S,s}) - Tr(S_a W_b^{S,known,s}) ]   (ii)
/// ```
///
/// where `(U^{a,alpha}, U^{a,beta})` solves the ONE COUPLED UCPHF system
/// `(D^s + K^s[dP^alpha, dP^beta]) U^{a,s} = -R^{a,s}` (the kernel couples the
/// spins: charge channels on the total response, `W_spin` on the magnetization,
/// exchange per spin -- realized exactly by the coupled FD kernel
/// [`SpinFockKernelAction`] over the production per-spin Fock builder), and per
/// spin `s`:
///
/// - `R^{a,s}_ai = [C^sT (F_R,a^s + K^s[P_a^{S,alpha}, P_a^{S,beta}]) C^s]_ai
///                 - eps_i^s [C^sT S_a C^s]_ai`,
/// - `P_a^{S,s} = -C_o^s S_oo,a C_o^sT` (the `f = 1` KNOWN metric response),
/// - `W_a^{S,known,s}` is the per-spin metric energy-weighted response
///   ([`OccVirtResponsePropagator::metric_energy_weighted_response`] with the
///   per-spin `C, eps` and the per-spin known Fock).
///
/// The per-spin `F_R,a^s` comes from the frozen-density spin Fock oracle
/// ([`super::cpscf_uhf::frozen_density_spin_focks_at`]) by central differences
/// inside the shared displaced-state pass, which also feeds the open-shell
/// frozen blocks (AES + the all-channel UHF unified exchange row). Works on a
/// RESTRICTED state too (exact `(P/2, P/2)` split -- the collapse-to-RHF test),
/// but the closed-shell pipeline [`relaxed_density_hessian_fd_fr`] remains the
/// production-shape entry point there.
///
/// Periodic (Γ point) input takes this same assembly unchanged: every
/// ingredient dispatches on the cell (the per-spin `F_R` through the
/// closed-shell periodic term list plus the per-spin exchange swap over the
/// state's periodic kernel buffers, the coupled kernel through the periodic
/// closed-shell kernel plus the production per-spin exchange builder, the
/// frozen blocks through `frozen_total`'s periodic siblings). Each is measured
/// against its own cell-preserving FD reference in
/// `hessian::periodic::open_shell`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_fd_fr_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
) -> Result<RelaxedDensityHessian> {
    relaxed_density_hessian_fd_fr_unrestricted_with_occupation_response(
        calculator,
        molecule,
        options,
        generated,
        frozen_step,
        fd_step,
        solver,
        true,
    )
}

/// [`relaxed_density_hessian_fd_fr_unrestricted`] with the metallic DFPT
/// occupation response switchable — the open-shell FALSIFIER seam of theory
/// §17.6, and nothing else.
///
/// `occupation_response: false` on a Fermi-smeared state returns a matrix that
/// is WRONG ON PURPOSE, for the same reason and with the same caveat as the
/// closed-shell seam: the structural identities survive a consistently
/// restricted variational space, so only the VALUE can falsify. A no-op on
/// the integer path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_fd_fr_unrestricted_with_occupation_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
    occupation_response: bool,
) -> Result<RelaxedDensityHessian> {
    relaxed_density_hessian_unrestricted_with_frozen(
        calculator,
        molecule,
        options,
        generated,
        frozen_step,
        fd_step,
        solver,
        occupation_response,
        None,
    )
}

/// Assemble the unrestricted response using an optional frozen Hessian of
/// the same stationary reference, geometry and derivative settings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_density_hessian_unrestricted_with_frozen(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    frozen_step: f64,
    fd_step: f64,
    solver: &ResponseSolverConfig,
    occupation_response: bool,
    frozen: Option<&super::frozen_total::FrozenDensityHessian>,
) -> Result<RelaxedDensityHessian> {
    use std::borrow::Cow;
    let solver_config = *solver;
    let state = &generated.electronic_state;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "relaxed_density_hessian_fd_fr_unrestricted: missing {what}"
        ))
    };
    // Converged per-spin densities/Focks; exact (P/2, P/2) split on a
    // restricted state (quadratic homogeneity of the unified exchange).
    let (p_alpha, p_beta, alpha_fock, beta_fock) = match (
        state.alpha_density.as_ref(),
        state.beta_density.as_ref(),
        state.alpha_fock.as_ref(),
        state.beta_fock.as_ref(),
    ) {
        (Some(pa), Some(pb), Some(fa), Some(fb)) => {
            (pa.clone(), pb.clone(), fa.clone(), fb.clone())
        }
        _ => {
            let density = state.density.as_ref().ok_or_else(|| missing("density"))?;
            let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?;
            let half = density.scaled(0.5);
            (half.clone(), half, fock.clone(), fock.clone())
        }
    };
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("overlap"))?
        .clone();
    // design §12 (response caching and streaming (iv)): BORROWED, never cloned — see the closed-shell sibling.
    let overlap_derivatives: &[Matrix] = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    // Per-spin VALENCE electron counts: the stored counts, or round(Tr(P^s S)).
    let alpha_electrons = state
        .alpha_electron_count
        .unwrap_or_else(|| trace_product_symmetric(&p_alpha, &overlap).round() as usize);
    let beta_electrons = state
        .beta_electron_count
        .unwrap_or_else(|| trace_product_symmetric(&p_beta, &overlap).round() as usize);
    let nat = molecule.len();
    let ndof = 3 * nat;

    // EVERY frozen block is FULLY ANALYTIC in frozen_total now (the UHF unified
    // exchange included) -- NO displaced-state row-FD pass remains; the shared
    // FD machinery is a gate reference only.
    let shared = super::shared_fd::SemiAnalyticFdBlocks::default();
    // FULLY-ANALYTIC per-spin F_R columns (see the closed-shell path).
    let _ = fd_step;
    let spin_fock_derivatives: Vec<(Matrix, Matrix)> = {
        use rayon::prelude::*;
        (0..ndof)
            .into_par_iter()
            .map(|coordinate| {
                super::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator, molecule, options, generated, &p_alpha, &p_beta, coordinate,
                )
            })
            .collect::<Result<_>>()?
    };

    // --- Tier-1 frozen-(P,W) part (open-shell routed) --------------------------
    let frozen = match frozen {
        Some(frozen) => Cow::Borrowed(frozen),
        None => Cow::Owned(super::frozen_total::frozen_density_hessian_with_shared(
            calculator, molecule, options, state, frozen_step, Some(&shared),
        )?),
    };

    // --- Per-spin propagators (f = 1) + the coupled kernel ---------------------
    let system = UcphfSystem::from_converged(
        &alpha_fock,
        &beta_fock,
        &overlap,
        alpha_electrons,
        beta_electrons,
    )?;
    // A linear open-shell molecule carries the axial rotation zero mode
    // (`response::axial_null`); the solves run in its complement.
    let response_system = crate::response::axial_null::molecular_unrestricted_with_axial_modes(
        molecule, generated, &system,
    )?;
    let soft_mode = crate::response::soft_reference::near_axial_mode(
        molecule,
        generated,
        &[&system.alpha, &system.beta],
        &response_system,
    )?;
    let mut report = ResponseReport::new();
    // FULLY-ANALYTIC coupled UCPHF kernel (spin-free channels at dP_tot +
    // per-spin exchange swap + W_spin; the FD `SpinFockKernelAction` remains
    // as the test reference only), prepared once for the whole loop: the AES
    // cache and the exchange swap's state-constant inputs
    // (`cpscf_uhf::PreparedUcphfKernel`, the same pair of matrices per
    // application bit for bit).
    let prepared = super::cpscf_uhf::PreparedUcphfKernel::new(
        state,
        &mut generated.scc_potential,
        options,
        &p_alpha,
        &p_beta,
    )?;
    let mut kernel = |dpa: &Matrix, dpb: &Matrix| prepared.apply(dpa, dpb);
    // The π-shell turn of a nearly linear molecule, too soft for the CG
    // (curvature below `NULL_MODE_CURVATURE`). On a reference the SCF entry
    // put on a symmetric orientation (converged to a residual of 1e-9) its
    // curvature is resolved down to about 1e-13 Eh, and it is solved exactly
    // by block elimination; otherwise, or below `RESOLVED_SOFT_CURVATURE`,
    // it is solved around and the result is flagged as below.
    let oriented_reference = crate::response::soft_reference::is_oriented(generated.pi_orientation.as_ref());
    let mut unresolved_soft: Option<f64> = None;
    let response_system = {
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (da, db) = dp.pair()?;
            let (ka, kb) = kernel(da, db)?;
            Ok(Density::unrestricted(ka, kb))
        };
        match crate::response::soft_reference::unresolved_soft_mode(
            soft_mode.as_ref(),
            &response_system,
            &mut solver_kernel,
        )? {
            Some((mode, curvature)) => {
                let deflated = if oriented_reference {
                    let (system, schur) =
                        response_system.clone().with_deflated_mode(&mut solver_kernel, &mode, solver)?;
                    crate::response::orientation_rules::soft_mode_is_resolved(
                        schur,
                        crate::response::soft_reference::RESOLVED_SOFT_CURVATURE,
                    )
                    .then_some(system)
                } else {
                    None
                };
                match deflated {
                    Some(system) => system,
                    None => {
                        unresolved_soft = Some(curvature);
                        response_system.with_soft_space(vec![mode])?
                    }
                }
            }
            None => response_system,
        }
    };

    // ---- open-shell metallic DFPT: the Fermi-smeared OPEN-SHELL route (theory §17) -----
    //
    // Two channels, two chemical potentials. The crate's unrestricted SCF
    // fills each spin with its own Fermi level against its own electron count
    // (the multiplicity fixes both), so `N_α` and `N_β` are separately
    // conserved and there are TWO particle-number constraints with TWO
    // multipliers. A single shared `δμ` would impose a constraint the
    // reference state does not, and would let spin flow between the channels
    // at first order.
    //
    // The channels share the KERNEL and nothing else, so the conjugate
    // gradients runs on the pair while every per-spin object — the unknown
    // mask, `Θ`, the projector, the closed density — is that channel's own.
    if let Some(kt) = state.electronic_kt.filter(|value| *value > 0.0) {
        let smeared = super::metallic::UnrestrictedSmearedState::from_converged(
            &alpha_fock,
            &beta_fock,
            &overlap,
            alpha_electrons,
            beta_electrons,
            kt,
        )?;
        let smeared = if occupation_response {
            smeared
        } else {
            smeared.without_occupation_response()
        };
        let mut report = ResponseReport::new();
        let mut raw = frozen.matrix.clone();
        let mut worst_electron_defect = 0.0f64;
        let mut largest_delta_f = 0.0f64;
        for b in 0..ndof {
            let (f_r_alpha, f_r_beta) = &spin_fock_derivatives[b];
            let label = geometry_label(b);
            let response = smeared.solve(
                f_r_alpha,
                f_r_beta,
                &overlap_derivatives[b],
                &mut kernel,
                &label,
                &solver_config,
            )?;
            report.absorb_summary(
                crate::response::solver::SolveSummary {
                    perturbation: label,
                    residual: response.residual,
                    iterations: response.iterations,
                    converged: response.converged,
                },
                &response.warnings,
            );
            for occupation in [&response.occupation_alpha, &response.occupation_beta] {
                worst_electron_defect = worst_electron_defect.max(occupation.electron_defect.abs());
                largest_delta_f = largest_delta_f.max(occupation.max_delta_f);
            }
            // Fold column `b` against every row `a` now, then drop the four
            // per-spin AO responses: peak residency stays at O(nao²).
            let column: Vec<f64> = {
                use rayon::prelude::*;
                (0..ndof)
                    .into_par_iter()
                    .map(|a| {
                        let (f_r_alpha_a, f_r_beta_a) = &spin_fock_derivatives[a];
                        let s_a_row = &overlap_derivatives[a];
                        trace_product_symmetric(f_r_alpha_a, &response.density_alpha)
                            + trace_product_symmetric(f_r_beta_a, &response.density_beta)
                            - trace_product_symmetric(s_a_row, &response.energy_weighted_alpha)
                            - trace_product_symmetric(s_a_row, &response.energy_weighted_beta)
                    })
                    .collect()
            };
            for (a, value) in column.into_iter().enumerate() {
                raw[(a, b)] += value;
            }
        }
        // Each channel's constraint is imposed by its own projector, so this
        // is a MEASUREMENT of what the solve did rather than a check that is
        // satisfied by construction elsewhere (theory §17.4, gate 3).
        if !(worst_electron_defect <= 1.0e-9 * largest_delta_f.max(1.0)) {
            report.warnings.push(format!(
                "{} the open-shell occupation response does not conserve the per-spin electron \
                 count: worst |Σ_n δf_n| = {worst_electron_defect:.3e} against max |δf| = \
                 {largest_delta_f:.3e}. Each δμ_σ is the multiplier of exactly that channel's \
                 constraint, so a defect means a projected solve left its constraint surface",
                crate::response::solver::WARNING_PREFIX
            ));
            report.converged = false;
        }
        let mut antisymmetry = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                antisymmetry = antisymmetry.max((raw[(a, b)] - raw[(b, a)]).abs());
            }
        }
        let mut matrix = raw;
        matrix.symmetrize();
        let provenance = report.provenance();
        report.emit();
        // The FD-ingredient rule (design §15(e)), as at the two integer-path
        // returns below. This SMEARED branch returns before them, so it needs
        // the rule of its own — which is how a periodic smeared Hessian went
        // on reporting `Analytic` after the other two were fixed (measured
        // by the gate, not by reading).
        let mut warnings = report.warnings;
        let provenance = inherit_finite_difference_rows(
            molecule,
            &*generated,
            &frozen,
            provenance,
            &mut warnings,
        );
        return Ok(RelaxedDensityHessian {
            matrix,
            frozen: frozen.into_owned().matrix,
            antisymmetry,
            converged: report.converged,
            max_cg_residual: report.max_residual,
            iterations: report.iterations,
            warnings,
            provenance,
        });
    }

    // --- Per-coordinate response ingredients -----------------------------------
    let mut rhs_all: Vec<SpinPair> = Vec::with_capacity(ndof);
    let mut amplitudes_all: Vec<SpinPair> = Vec::with_capacity(ndof);
    // (ii) metric term, MEMORY-FUSED (see the closed-shell path): fold each
    // per-spin AO response against all F_R,a^s / S_a into the ndof x ndof scalar
    // column immediately, so the big nao x nao spin responses are never all held
    // at once (peak O(ndof^2) not O(ndof * nao^2)).
    let mut metric_trace = Matrix::zeros(ndof, ndof);
    // One coordinate's UCPHF column — the body of the former serial loop,
    // which read nothing another coordinate writes (the prepared kernel is
    // read through a shared reference).
    let ucphf_column = |coordinate: usize| -> Result<UcphfColumn> {
        let (f_r_alpha, f_r_beta) = &spin_fock_derivatives[coordinate];
        let s_a = &overlap_derivatives[coordinate];
        // KNOWN metric densities (per spin, f = 1) + ONE coupled kernel apply.
        let p_s_alpha = system.alpha.metric_density_response(s_a)?;
        let p_s_beta = system.beta.metric_density_response(s_a)?;
        let (k_alpha, k_beta) = kernel(&p_s_alpha, &p_s_beta)?;
        // Lambda's known Fock part = F_R,a^s + K^s[P_a^S] (EXCLUDES K[dP(U)]).
        let mut fock_known_alpha = f_r_alpha.clone();
        fock_known_alpha.add_assign(&k_alpha)?;
        let mut fock_known_beta = f_r_beta.clone();
        fock_known_beta.add_assign(&k_beta)?;
        let rhs = system.geometry_rhs_from_fock_known(&fock_known_alpha, &fock_known_beta, s_a)?;
        let neg_rhs = rhs.scaled(-1.0);
        // Unified solver, identity preconditioner (the retired unpreconditioned
        // `UcphfSystem::solve` loop, bit-identical); convergence-report policy
        // as on the closed-shell path.
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (ka, kb) = kernel(da, db)?;
                Ok(Density::unrestricted(ka, kb))
            };
            solver::solve(
                &response_system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&response_system, &[&neg_rhs.alpha, &neg_rhs.beta])?,
                &geometry_label(coordinate),
                &solver_config,
            )?
        };
        let [u_alpha, u_beta]: [Matrix; 2] = solution
            .amplitudes
            .to_ov_matrices(&response_system)?
            .try_into()
            .map_err(|_| missing("two spin amplitude blocks"))?;
        let u = SpinPair {
            alpha: u_alpha,
            beta: u_beta,
        };
        let w_s_alpha = system
            .alpha
            .metric_energy_weighted_response(&fock_known_alpha, s_a)?;
        let w_s_beta = system
            .beta
            .metric_energy_weighted_response(&fock_known_beta, s_a)?;
        // Fold the metric column `b` against every row `a` now, then drop the
        // per-spin AO responses.
        let column: Vec<f64> = {
            use rayon::prelude::*;
            (0..ndof)
                .into_par_iter()
                .map(|a| {
                    let (f_r_alpha_a, f_r_beta_a) = &spin_fock_derivatives[a];
                    let s_a_row = &overlap_derivatives[a];
                    trace_product_symmetric(f_r_alpha_a, &p_s_alpha)
                        + trace_product_symmetric(f_r_beta_a, &p_s_beta)
                        - trace_product_symmetric(s_a_row, &w_s_alpha)
                        - trace_product_symmetric(s_a_row, &w_s_beta)
                })
                .collect()
        };
        Ok(UcphfColumn {
            rhs,
            solution,
            u,
            column,
        })
    };
    // The `3N` columns are independent solves over read-only inputs, so they
    // run in parallel, a bounded number at a time, and are folded strictly in
    // coordinate order — the report, the metric column, the RHS/amplitude
    // lists and the first error are those of the serial loop, and every
    // column is computed by the same code on the same inputs (the
    // closed-shell rule, `cphf_column`).
    let coordinates: Vec<usize> = (0..ndof).collect();
    let concurrency = response_column_concurrency(overlap.nrows(), UCPHF_COLUMN_WORK_MATRICES);
    for chunk in coordinates.chunks(concurrency) {
        use rayon::prelude::*;
        let solved: Vec<Result<UcphfColumn>> = chunk
            .par_iter()
            .map(|&coordinate| ucphf_column(coordinate))
            .collect();
        for (&b, solved) in chunk.iter().zip(solved) {
            let UcphfColumn {
                rhs,
                solution,
                u,
                column,
            } = solved?;
            report.absorb(&solution);
            for (a, value) in column.into_iter().enumerate() {
                metric_trace[(a, b)] = value;
            }
            rhs_all.push(rhs);
            amplitudes_all.push(u);
        }
    }

    if soft_mode.is_some() {
        let rhs_amplitudes: Vec<Amplitude<f64>> = rhs_all
            .iter()
            .map(|rhs| Amplitude::from_ov_matrices(&response_system, &[&rhs.alpha, &rhs.beta]))
            .collect::<Result<_>>()?;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (da, db) = dp.pair()?;
            let (ka, kb) = kernel(da, db)?;
            Ok(Density::unrestricted(ka, kb))
        };
        let contribution = crate::response::soft_reference::check_unresolved_soft_response(
            molecule,
            soft_mode,
            &response_system,
            &mut solver_kernel,
            &rhs_amplitudes,
        )?;
        let flags = crate::response::orientation_rules::soft_mode_flags(
            unresolved_soft.is_some(),
            oriented_reference,
            contribution.is_some(),
        );
        if flags.contribution
            && let Some(warning) = contribution
        {
            report.warnings.push(warning);
            report.converged = false;
        }
        if flags.unresolved_orientation
            && let Some(curvature) = unresolved_soft
        {
            report.warnings.push(crate::response::soft_reference::unresolved_orientation_warning(curvature));
            report.converged = false;
        }
    }

    // --- Assembly: H_raw = L + (i) + (ii) per spin, report antisym, symmetrize --
    let mut raw = frozen.matrix.clone();
    for a in 0..ndof {
        for b in 0..ndof {
            // (i) sum_s <R^{a,s}, U^{b,s}>_f (f = 1 inner product per spin).
            let orbital = system
                .alpha
                .inner_product_f(&rhs_all[a].alpha, &amplitudes_all[b].alpha)
                + system
                    .beta
                    .inner_product_f(&rhs_all[a].beta, &amplitudes_all[b].beta);
            // (ii) sum_s Tr(F_R,a^s P_b^{S,s}) - Tr(S_a W_b^{S,known,s}) (fused above).
            raw[(a, b)] += orbital + metric_trace[(a, b)];
        }
    }
    let mut antisymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            antisymmetry = antisymmetry.max((raw[(a, b)] - raw[(b, a)]).abs());
        }
    }
    let mut matrix = raw;
    matrix.symmetrize();
    // Convergence-report policy: `provenance()` is read from `report` BEFORE
    // any field of it is moved out (it borrows the whole struct). The
    // warnings go to the sink NOW (the production `analytic_hessian_report`
    // entry carries this same `converged`/`warnings`/`provenance` triple
    // onward, but callers of the bare-`Matrix` `analytic_hessian` wrapper
    // never see them any other way) AND travel with the result.
    let provenance = report.provenance();
    report.emit();
    // design §15(e): a second derivative standing on a finite-difference
    // ingredient is not an analytic second derivative. Under PBC the frozen
    // part sums the periodic finite-difference rows, and under the DIAG_PERIODIC_AES_FR_FD
    // switch the `F_R` columns carry the retired the periodic AES F_R AES rows; the 2n+1
    // assembly is exact on whatever it is handed, and the label names what
    // it was handed — the rule `response::cubic_force` and `dfpt::dynmat_q`
    // apply too. Until this route reported `Analytic` with no
    // warning, which is what an audit measured.
    let mut warnings = report.warnings;
    let provenance =
        inherit_finite_difference_rows(molecule, &*generated, &frozen, provenance, &mut warnings);
    Ok(RelaxedDensityHessian {
        matrix,
        frozen: frozen.into_owned().matrix,
        antisymmetry,
        converged: report.converged,
        max_cg_residual: report.max_residual,
        iterations: report.iterations,
        warnings,
        provenance,
    })
}

/// The finite-difference ingredients of a periodic analytic Hessian (the design notes
/// §15(e)), each NAMED in a warning: the frozen-density FdRows (ledger
/// the periodic finite-difference rows: the periodic AES multipole, ACP projector and H0-anisotropy rows
/// that [`super::frozen_total::frozen_density_hessian`] sums on a cell), and
/// the retired ledger-row AES rows of the `F_R` columns when the
/// `DIAG_PERIODIC_AES_FR_FD` switch put them back. An `Analytic` verdict
/// becomes `FiniteDifference` with the largest step when either is present;
/// an unconverged verdict stays the dominant one.
///
/// Until only the periodic AES F_R rule was merged here, so a cell with the AES
/// sector OFF reported `Analytic` while its frozen part still summed the ACP
/// and H0-anisotropy FdRows — and closing the periodic AES F_R (the same day) would have
/// relabelled every periodic Hessian `Analytic` over those rows.
fn inherit_finite_difference_rows(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    frozen: &super::frozen_total::FrozenDensityHessian,
    provenance: Provenance,
    warnings: &mut Vec<String>,
) -> Provenance {
    let mut step: Option<f64> = None;
    if let Some(a4) = crate::response::cubic_force::periodic_aes_fd_rows(molecule, generated) {
        warnings.push(crate::response::cubic_force::periodic_aes_warning(a4));
        step = Some(a4);
    }
    if let Some((row_step, names)) = frozen.finite_difference_rows() {
        warnings.push(format!(
            "WARNING [provenance] periodic frozen rows: the frozen-density Hessian sums {} as \
             cell-preserving finite-difference rows (FdRow, step {row_step:.1e} bohr, \
             the periodic finite-difference rows); the Hessian, and everything projected on its modes, \
             reports Provenance::FiniteDifference",
            names.join(", ")
        ));
        step = Some(step.map_or(row_step, |s| s.max(row_step)));
    }
    match (provenance, step) {
        (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
        (other, _) => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::{HessianOptions, numerical_hessian};

    /// With default EEQ basis, ACP and H0 periodic frozen rows are analytic.
    #[test]
    fn a_periodic_hessian_without_aes_has_analytic_frozen_rows() {
        use crate::molecule::Atom;
        let calculator = GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.05, h, h - 0.03],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        let mut options = GeneratedScfOptions::default();
        options.include_aes = false;
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        let report = crate::hessian::analytic_hessian_report(&calculator, &crystal, &options)
            .expect("periodic analytic Hessian without AES");
        assert!(report.converged, "{:?}", report.warnings);
        assert!(
            matches!(report.provenance, Provenance::Analytic),
            "{:?}",
            report.provenance
        );
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    }
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr), matching the cpscf reference geometry.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Options for the DECISIVE comparison: tight SCF tolerances (so both sides
    /// are converged well past the comparison tolerance).
    ///
    /// v5 step 2/4/5 COMPLETE: the FULL PRODUCTION DEFAULT term set is ON --
    /// unified exchange (mfx + ofx + bocorr; BOCORR block FD-exact 5.3e-9,
    /// lambda+ri channel 2.6e-8), AES (semi-analytic row-FD, 2.5e-7), and H0
    /// anisotropy (semi-analytic row-FD). Only the SCF tolerances differ from
    /// the production default (tightened so neither side is SCF-noise-limited).
    fn comparison_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    /// Compact FD-response identity residual for one (options, h, frozen_step,
    /// ref_step) combination: returns (max|L+relax - H_num|, max|L - H_num|,
    /// antisymmetry of the raw identity sum). Shares the exact assembly of the
    /// verbose diagnostic below, without the dumps -- the Stage-3 sweep driver.
    fn identity_residual_for(
        calc: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        h: f64,
        frozen_step: f64,
        ref_step: f64,
    ) -> (f64, f64, f64) {
        use crate::scf::energy_weighted_density;
        let generated = calc
            .generate_scf_state(molecule, options.clone())
            .expect("scf state");
        let density = generated.electronic_state.density.as_ref().unwrap().clone();
        let overlap = generated.electronic_state.overlap.as_ref().unwrap().clone();
        let s_derivs = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .unwrap()
            .clone();
        let electrons = trace_product_symmetric(&density, &overlap).round() as usize;
        let ndof = 3 * molecule.len();
        let frozen = frozen_density_hessian(
            calc,
            molecule,
            options,
            &generated.electronic_state,
            frozen_step,
        )
        .expect("frozen hessian")
        .matrix;
        let mut f_r_all: Vec<Matrix> = Vec::with_capacity(ndof);
        let mut p_b_all: Vec<Matrix> = Vec::with_capacity(ndof);
        let mut w_b_all: Vec<Matrix> = Vec::with_capacity(ndof);
        for b in 0..ndof {
            let mut plus = calc
                .generate_scf_state(
                    &displaced_molecule(molecule, b, h).unwrap(),
                    options.clone(),
                )
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(
                    &displaced_molecule(molecule, b, -h).unwrap(),
                    options.clone(),
                )
                .expect("minus state");
            let f_plus = frozen_density_fock_at(&mut plus, &density).unwrap();
            let f_minus = frozen_density_fock_at(&mut minus, &density).unwrap();
            f_r_all.push(f_plus.sub(&f_minus).unwrap().scaled(1.0 / (2.0 * h)));
            p_b_all.push(
                plus.electronic_state
                    .density
                    .as_ref()
                    .unwrap()
                    .sub(minus.electronic_state.density.as_ref().unwrap())
                    .unwrap()
                    .scaled(1.0 / (2.0 * h)),
            );
            let w_plus = energy_weighted_density(
                plus.electronic_state.fock.as_ref().unwrap(),
                plus.electronic_state.overlap.as_ref().unwrap(),
                electrons,
            )
            .unwrap();
            let w_minus = energy_weighted_density(
                minus.electronic_state.fock.as_ref().unwrap(),
                minus.electronic_state.overlap.as_ref().unwrap(),
                electrons,
            )
            .unwrap();
            w_b_all.push(w_plus.sub(&w_minus).unwrap().scaled(1.0 / (2.0 * h)));
        }
        let mut h_identity = frozen.clone();
        for a in 0..ndof {
            for b in 0..ndof {
                h_identity[(a, b)] += trace_product_symmetric(&f_r_all[a], &p_b_all[b])
                    - trace_product_symmetric(&w_b_all[b], &s_derivs[a]);
            }
        }
        let mut antisym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                antisym = antisym.max((h_identity[(a, b)] - h_identity[(b, a)]).abs());
            }
        }
        h_identity.symmetrize();
        let reference = numerical_hessian(
            calc,
            molecule,
            options,
            &HessianOptions {
                step_bohr: ref_step,
                ..Default::default()
            },
        )
        .expect("numerical hessian");
        let mut max_diff = 0.0_f64;
        let mut max_frozen_diff = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((h_identity[(a, b)] - reference[(a, b)]).abs());
                max_frozen_diff = max_frozen_diff.max((frozen[(a, b)] - reference[(a, b)]).abs());
            }
        }
        (max_diff, max_frozen_diff, antisym)
    }

    /// step 6 -- THE STRICT 1e-6 DIAGNOSTIC (expensive; run explicitly with
    /// `cargo test --release --lib relaxed_hessian_strict_target_diagnostic -- --nocapture`).
    ///
    /// Richardson-extrapolates the numerical reference with the THREE-step
    /// regime check `|D(h)-D(h/2)| / |D(h/2)-D(h/4)| ~ 4` (any TWO-step
    /// Richardson ratio is identically 3 by algebra and proves nothing),
    /// compares successive extrapolants `R(h,h/2)` vs `R(h/2,h/4)` (their
    /// difference estimates the post-extrapolation noise floor -- Richardson
    /// removes O(h^2) truncation but AMPLIFIES SCF/roundoff noise), then
    /// measures `max|H_relaxed - H_num^Richardson|` against the 1e-6 target on
    /// the FULL production default term set, and compares harmonic frequencies.
    #[test]
    fn relaxed_hessian_strict_target_diagnostic() {
        use crate::hessian::mass_weighted_frequencies;
        let calc = calculator();
        let molecule = water();
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let relaxed = relaxed_density_hessian_fd_fr(
            &calc,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("relaxed hessian");

        let reference_at = |step: f64| -> Matrix {
            numerical_hessian(
                &calc,
                &molecule,
                &options,
                &HessianOptions {
                    step_bohr: step,
                    ..Default::default()
                },
            )
            .expect("numerical hessian")
        };
        let d_h = reference_at(5.0e-3);
        let d_h2 = reference_at(2.5e-3);
        let d_h4 = reference_at(1.25e-3);
        let max_diff = |x: &Matrix, y: &Matrix| -> f64 {
            let mut worst = 0.0_f64;
            for a in 0..x.nrows() {
                for b in 0..x.ncols() {
                    worst = worst.max((x[(a, b)] - y[(a, b)]).abs());
                }
            }
            worst
        };
        // THREE-step regime check (O(h^2) requires the successive-difference
        // ratio ~ 4; a two-step Richardson self-ratio is vacuously 3).
        let n12 = max_diff(&d_h, &d_h2);
        let n24 = max_diff(&d_h2, &d_h4);
        let regime_ratio = n12 / n24;
        let richardson = |fine: &Matrix, coarse: &Matrix| -> Matrix {
            let mut r = fine.scaled(4.0 / 3.0);
            r.add_scaled_assign(coarse, -1.0 / 3.0).expect("richardson");
            r
        };
        let r12 = richardson(&d_h2, &d_h);
        let r24 = richardson(&d_h4, &d_h2);
        let richardson_floor = max_diff(&r12, &r24);
        let strict = max_diff(&relaxed.matrix, &r24);
        eprintln!(
            "RICHARDSON TABLE: |D(h)-D(h/2)| = {n12:.3e}, |D(h/2)-D(h/4)| = {n24:.3e}, \
             regime ratio = {regime_ratio:.2} (O(h^2) => ~4)"
        );
        eprintln!(
            "RICHARDSON: |R(h,h/2)-R(h/2,h/4)| = {richardson_floor:.3e} (post-extrapolation floor)"
        );
        eprintln!(
            "STRICT TARGET: max|H_relaxed - H_num^Richardson| = {strict:.3e} (goal 1e-6; \
             raw-vs-D(h) was {:.3e})",
            max_diff(&relaxed.matrix, &d_h)
        );
        // Frequencies (cm^-1): the physically meaningful comparison.
        let freq_analytic =
            mass_weighted_frequencies(&relaxed.matrix, &molecule).expect("analytic frequencies");
        let freq_numerical =
            mass_weighted_frequencies(&r24, &molecule).expect("numerical frequencies");
        let mut worst_freq = 0.0_f64;
        for (fa, fn_) in freq_analytic.iter().zip(freq_numerical.iter()) {
            worst_freq = worst_freq.max((fa - fn_).abs());
        }
        eprintln!(
            "FREQUENCIES: analytic {:?}",
            freq_analytic
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
        );
        eprintln!("FREQUENCIES: max |analytic - numerical(Richardson)| = {worst_freq:.4} cm^-1");
        // Regime sanity: the reference must actually be in its O(h^2) regime
        // for the extrapolation to mean anything.
        assert!(
            (2.5..8.0).contains(&regime_ratio),
            "numerical reference not in the O(h^2) regime (ratio {regime_ratio:.2})"
        );
        // THE STRICT GOAL. If this ever fails while the permanent acceptance
        // passes, report the measured value + the Richardson floor honestly.
        assert!(
            strict < 1.0e-6,
            "strict 1e-6 target missed: {strict:.3e} (Richardson floor {richardson_floor:.3e})"
        );
    }

    /// Wall-clock benchmark (run with `-- --ignored --nocapture`): methanol
    /// (6 atoms, 18 DOF), the relaxed analytic Hessian vs the production
    /// numerical Hessian. The shared rayon pass builds the 6N displaced states
    /// ONCE for the three semi-analytic blocks + the FD-F_R oracle (was 4
    /// independent sequential 6N passes).
    #[test]
    fn relaxed_hessian_benchmark_methanol() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                atom(6, [-0.89, 0.11, 0.00]),
                atom(8, [1.75, -0.14, 0.00]),
                atom(1, [-1.62, 1.98, 0.20]),
                atom(1, [-1.52, -1.18, 1.53]),
                atom(1, [-1.55, -0.71, -1.81]),
                atom(1, [2.39, 1.53, 0.16]),
            ],
            0,
        )
        .expect("methanol");
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let t0 = std::time::Instant::now();
        let relaxed = relaxed_density_hessian_fd_fr(
            &calc,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("relaxed hessian");
        let t_relaxed = t0.elapsed();
        let t1 = std::time::Instant::now();
        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical hessian");
        let t_numerical = t1.elapsed();
        let ndof = reference.nrows();
        let mut max_diff = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
            }
        }
        eprintln!(
            "BENCH methanol ({ndof} dof): relaxed analytic {t_relaxed:.2?} | numerical \
             reference {t_numerical:.2?} | max diff {max_diff:.3e} | antisym {:.3e}",
            relaxed.antisymmetry
        );
        // Loose sanity vs the 5e-3-step reference (its own truncation dominates).
        assert!(
            max_diff < 1.0e-4,
            "benchmark agreement regression: {max_diff:.3e}"
        );
    }

    /// Stage-3 probe: the two offsite reference-coupled charge terms (first-order
    /// offsite, sign -1; second-order reference, sign +1) use the SAME constant
    /// vector and mask -- print their converged-state energies to establish
    /// whether they cancel (which decides what the frozen L must add).
    #[test]
    fn offsite_reference_terms_probe() {
        let calc = calculator();
        let molecule = water();
        let options = comparison_options();
        let generated = calc
            .generate_scf_state(&molecule, options)
            .expect("scf state");
        let st = &generated.electronic_state;
        let q = st.charge_shell_charges.as_ref().unwrap();
        let atoms = st.charge_shell_atoms.as_ref().unwrap();
        let dref = st.charge_first_order_delta_reference.as_ref().unwrap();
        let gamma2 = st.charge_gamma2.as_ref().unwrap();
        let e1 = crate::formula::first_order_offsite_energy_potential_gradient_with_atoms(
            q,
            atoms,
            dref,
            gamma2,
            &[],
        )
        .expect("first offsite");
        let er = crate::formula::reference_offsite_energy_potential_gradient_with_atoms(
            q,
            atoms,
            dref,
            gamma2,
            &[],
        )
        .expect("reference offsite");
        eprintln!(
            "E_1off = {:+.10e}, E_ref = {:+.10e}, sum = {:+.10e}",
            e1.energy,
            er.energy,
            e1.energy + er.energy
        );
        eprintln!(
            "offsite enabled: {:?}, reference enabled: {:?}, dref = {dref:?}",
            st.charge_first_order_offsite_enabled, st.charge_second_order_reference_enabled
        );
    }

    /// step 3 localization sweep (expensive; run explicitly with
    /// `cargo test --release --lib identity_subset_bisection_sweep -- --nocapture`).
    /// Part 1 bisects the identity residual over term subsets: if removing one
    /// term collapses the residual, that term's frozen block is the bug. Part 2
    /// sweeps the identity FD step h (residual ~ h^2 => truncation floor, flat =>
    /// real error / other floor). Part 3 sweeps the frozen-Hessian internal step
    /// and the numerical-reference step.
    #[test]
    fn identity_subset_bisection_sweep() {
        let calc = calculator();
        let molecule = water();
        type Mutator = Box<dyn Fn(&mut GeneratedScfOptions)>;
        let variants: Vec<(&str, Mutator)> = vec![
            ("base subset", Box::new(|_| {})),
            ("- ACP", Box::new(|o| o.include_acp = false)),
            ("- D4", Box::new(|o| o.include_d4 = false)),
            (
                "- third order",
                Box::new(|o| o.include_third_order_charge = false),
            ),
            (
                "- fourth order",
                Box::new(|o| o.include_fourth_order_charge = false),
            ),
            (
                "- first order",
                Box::new(|o| o.include_first_order_charge = false),
            ),
            (
                "- second order",
                Box::new(|o| o.include_second_order_charge = false),
            ),
            (
                "minimal (H0+rep+Pulay)",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_second_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            // Part 1b -- ADDITIVE bisection on top of minimal (single removals do
            // not collapse the residual => term errors partially cancel; adding
            // one term at a time isolates each term's own frozen-block error).
            (
                "min + ACP",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_second_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 1st",
                Box::new(|o| {
                    o.include_second_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 2nd",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 2nd + 3rd",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 2nd + 4th",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 2nd + 1st",
                Box::new(|o| {
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_acp = false;
                    o.include_d4 = false;
                }),
            ),
            (
                "min + 2nd + ACP",
                Box::new(|o| {
                    o.include_first_order_charge = false;
                    o.include_third_order_charge = false;
                    o.include_fourth_order_charge = false;
                    o.include_d4 = false;
                }),
            ),
        ];
        for (label, mutate) in &variants {
            let mut options = comparison_options();
            mutate(&mut options);
            let (diff, frozen_diff, antisym) =
                identity_residual_for(&calc, &molecule, &options, 1.0e-3, 1.0e-3, 5.0e-3);
            eprintln!(
                "VARIANT {label:<24}: identity {diff:.3e} | frozen-only {frozen_diff:.3e} | \
                 antisym {antisym:.3e}"
            );
        }
        for &h in &[2.0e-3, 1.0e-3, 5.0e-4] {
            let (diff, _, _) =
                identity_residual_for(&calc, &molecule, &comparison_options(), h, 1.0e-3, 5.0e-3);
            eprintln!("H-SWEEP h={h:.1e}: identity {diff:.3e}");
        }
        for &fs in &[2.0e-3, 1.0e-3, 5.0e-4] {
            let (diff, frozen_diff, _) =
                identity_residual_for(&calc, &molecule, &comparison_options(), 1.0e-3, fs, 5.0e-3);
            eprintln!(
                "FROZEN-STEP SWEEP fs={fs:.1e}: identity {diff:.3e} | frozen-only {frozen_diff:.3e}"
            );
        }
        for &rs in &[5.0e-3, 2.5e-3, 1.25e-3] {
            let (diff, _, _) =
                identity_residual_for(&calc, &molecule, &comparison_options(), 1.0e-3, 1.0e-3, rs);
            eprintln!("REF-STEP SWEEP ref={rs:.1e}: identity {diff:.3e}");
        }
    }

    /// DIAGNOSTIC decomposition: the exact relaxation identity is
    /// `H_ab = L_ab + Tr(F_R,a P_b) - Tr(W_b S_a)` (Maxwell: dg_a/dP = F_R,a; the
    /// Pulay row gives -Tr(W_b S_a)). Computing it with ALL-FD responses (P_b, W_b
    /// from re-SCF at displaced geometries) isolates the Tier-1 `L_ab` and the
    /// identity itself from the Scheme-A contraction pieces. Prints the residual
    /// layer by layer so a failure localizes.
    #[test]
    fn relaxed_hessian_fd_response_identity_diagnostic() {
        use crate::scf::energy_weighted_density;
        let calc = calculator();
        let molecule = water();
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated.electronic_state.density.as_ref().unwrap().clone();
        let overlap = generated.electronic_state.overlap.as_ref().unwrap().clone();
        let s_derivs = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .unwrap()
            .clone();
        let electrons = trace_product_symmetric(&density, &overlap).round() as usize;
        let w0 = energy_weighted_density(
            generated.electronic_state.fock.as_ref().unwrap(),
            &overlap,
            electrons,
        )
        .unwrap();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let h = 1.0e-3;

        let frozen_full = frozen_density_hessian(
            &calc,
            &molecule,
            &options,
            &generated.electronic_state,
            1.0e-3,
        )
        .expect("frozen hessian");
        let frozen = frozen_full.matrix.clone();

        // Per coordinate: F_R,b (frozen-P Fock FD), P_b^FD, W_b^FD from ONE +-h pair.
        let _ = &w0;
        // Frozen-P ELECTRONIC energy PIECES at a displaced state:
        // (Tr(P0 h_core(R')), E_nl(P0,R')), h_core = fock' - G'[P'_conv].
        let frozen_energy_pieces =
            |generated: &mut crate::integrals::GeneratedScfState, p0: &Matrix| -> (f64, f64) {
                let p_conv = generated.electronic_state.density.as_ref().unwrap().clone();
                let (_ec, g_conv) = generated
                    .scc_potential
                    .nonlinear_energy_and_fock(&p_conv)
                    .unwrap();
                let (e_frozen_nl, _gf) = generated
                    .scc_potential
                    .nonlinear_energy_and_fock(p0)
                    .unwrap();
                let mut h_core = generated.electronic_state.fock.as_ref().unwrap().clone();
                h_core.add_scaled_assign(&g_conv, -1.0).unwrap();
                (trace_product_symmetric(p0, &h_core), e_frozen_nl)
            };
        let frozen_energy =
            |generated: &mut crate::integrals::GeneratedScfState, p0: &Matrix| -> f64 {
                let (tr_ph, e_nl) = frozen_energy_pieces(generated, p0);
                tr_ph + e_nl
            };
        let pieces_0 = frozen_energy_pieces(&mut generated, &density);
        let e_frozen_0 = pieces_0.0 + pieces_0.1;
        let mut pieces_diag: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(ndof);
        let mut e_frozen_diag: Vec<(f64, f64)> = Vec::with_capacity(ndof);
        let mut f_r_all: Vec<Matrix> = Vec::with_capacity(ndof);
        let mut p_b_all: Vec<Matrix> = Vec::with_capacity(ndof);
        let mut w_b_all: Vec<Matrix> = Vec::with_capacity(ndof);
        for b in 0..ndof {
            let mut plus = calc
                .generate_scf_state(
                    &displaced_molecule(&molecule, b, h).unwrap(),
                    options.clone(),
                )
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(
                    &displaced_molecule(&molecule, b, -h).unwrap(),
                    options.clone(),
                )
                .expect("minus state");
            let plus_pieces = frozen_energy_pieces(&mut plus, &density);
            let minus_pieces = frozen_energy_pieces(&mut minus, &density);
            pieces_diag.push((plus_pieces, minus_pieces));
            e_frozen_diag.push((
                plus_pieces.0 + plus_pieces.1,
                minus_pieces.0 + minus_pieces.1,
            ));
            let _ = &frozen_energy;
            let f_plus = frozen_density_fock_at(&mut plus, &density).unwrap();
            let f_minus = frozen_density_fock_at(&mut minus, &density).unwrap();
            f_r_all.push(f_plus.sub(&f_minus).unwrap().scaled(1.0 / (2.0 * h)));
            p_b_all.push(
                plus.electronic_state
                    .density
                    .as_ref()
                    .unwrap()
                    .sub(minus.electronic_state.density.as_ref().unwrap())
                    .unwrap()
                    .scaled(1.0 / (2.0 * h)),
            );
            let w_plus = energy_weighted_density(
                plus.electronic_state.fock.as_ref().unwrap(),
                plus.electronic_state.overlap.as_ref().unwrap(),
                electrons,
            )
            .unwrap();
            let w_minus = energy_weighted_density(
                minus.electronic_state.fock.as_ref().unwrap(),
                minus.electronic_state.overlap.as_ref().unwrap(),
                electrons,
            )
            .unwrap();
            w_b_all.push(w_plus.sub(&w_minus).unwrap().scaled(1.0 / (2.0 * h)));
        }
        // Assemble H_ab = L + Tr(F_R,a P_b) - Tr(W_b S_a).
        let mut h_identity = frozen.clone();
        for a in 0..ndof {
            for b in 0..ndof {
                h_identity[(a, b)] += trace_product_symmetric(&f_r_all[a], &p_b_all[b])
                    - trace_product_symmetric(&w_b_all[b], &s_derivs[a]);
            }
        }
        let mut antisym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                antisym = antisym.max((h_identity[(a, b)] - h_identity[(b, a)]).abs());
            }
        }
        h_identity.symmetrize();

        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical hessian");
        let mut max_diff = 0.0_f64;
        let mut max_frozen_diff = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((h_identity[(a, b)] - reference[(a, b)]).abs());
                max_frozen_diff = max_frozen_diff.max((frozen[(a, b)] - reference[(a, b)]).abs());
            }
        }
        eprintln!(
            "IDENTITY DIAG: |L-only - H_num| = {max_frozen_diff:.6e}; \
             |L + Tr(F_R P_b) - Tr(W_b S_a) - H_num| = {max_diff:.6e}; antisym = {antisym:.3e}"
        );
        // Element-level localization: residual, frozen-residual, and the two
        // relaxation channels separately.
        let dump = |label: &str, get: &dyn Fn(usize, usize) -> f64| {
            eprintln!("--- {label} ---");
            for a in 0..ndof {
                let row: Vec<String> = (0..ndof).map(|b| format!("{:>9.4}", get(a, b))).collect();
                eprintln!("{}", row.join(" "));
            }
        };
        dump("H_num", &|a, b| reference[(a, b)]);
        dump("L - H_num", &|a, b| frozen[(a, b)] - reference[(a, b)]);
        dump("(L+relax) - H_num", &|a, b| {
            h_identity[(a, b)] - reference[(a, b)]
        });
        dump("relax: Tr(F_R,a P_b)", &|a, b| {
            trace_product_symmetric(&f_r_all[a], &p_b_all[b])
        });
        dump("relax: -Tr(W_b S_a)", &|a, b| {
            -trace_product_symmetric(&w_b_all[b], &s_derivs[a])
        });
        // Pulay-multiple scan: if the residual is c * contract(W0) for some c, the
        // Pulay factor in L is off by exactly c.
        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
            calc.parameters(),
            &molecule,
            &options,
            1.0e-3,
        )
        .expect("context");
        let pulay = context.contract(&w0).expect("pulay contract");
        for &c in &[-2.0, -1.0, -0.5, 0.5, 1.0, 2.0] {
            let mut worst = 0.0_f64;
            for a in 0..ndof {
                for b in 0..ndof {
                    worst = worst
                        .max((h_identity[(a, b)] - reference[(a, b)] - c * pulay[(a, b)]).abs());
                }
            }
            eprintln!("PULAY SCAN c={c:+.1}: max|residual - c*contract(W)| = {worst:.6e}");
        }
        dump("contract(W0)", &|a, b| pulay[(a, b)]);
        // Diagonal frozen-P energy FD: L^FD_aa = 3pt(E_frozen)/h^2 - Tr(W S_aa),
        // split PER BLOCK: the H0 block must match 3pt(Tr(P0 h_core)), the
        // repulsion block must match 3pt(E_nl) under the reduced options (only the
        // repulsion channel is left in G), the Pulay block is -contract(W).
        let block = |name: &str| -> &Matrix {
            &frozen_full
                .term_matrices
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("missing term matrix {name}"))
                .1
        };
        let h0_offdiag = block("H0 (EHT f*S_tilde)");
        let h0_diag = block("H0 diagonal level (CN)");
        let mut h0_block = h0_offdiag.clone();
        h0_block.add_assign(h0_diag).unwrap();
        let h0_block = &h0_block;
        let rep_block = block("repulsion");
        // Exchange isolation (present only when mfx/ofx are ON): the exchange
        // blocks must match fd_nl - rep (E_nl = exchange + repulsion-charge when
        // the charge orders / D4 / ACP are toggled off).
        let exch_block: Option<Matrix> = {
            let names = [
                "MFX exchange",
                "OFX exchange (two-electron)",
                "onsite VSH (OFX level-shift, split path)",
                "MFX bond-order correction (BOCORR)",
                "unified exchange lambda+ri channel",
            ];
            let mut sum: Option<Matrix> = None;
            for (n, m) in &frozen_full.term_matrices {
                if names.contains(n) {
                    match &mut sum {
                        Some(s) => s.add_assign(m).unwrap(),
                        None => sum = Some(m.clone()),
                    }
                }
            }
            sum
        };
        eprintln!("--- diag per block: [analytic vs 3pt-FD] ---");
        for a in 0..ndof {
            let ((trp_p, enl_p), (trp_m, enl_m)) = pieces_diag[a];
            let fd_h0 = (trp_p - 2.0 * pieces_0.0 + trp_m) / (h * h);
            let fd_nl = (enl_p - 2.0 * pieces_0.1 + enl_m) / (h * h);
            let (ep, em) = e_frozen_diag[a];
            let fd_total = (ep - 2.0 * e_frozen_0 + em) / (h * h) - pulay[(a, a)];
            let exch_line = exch_block
                .as_ref()
                .map(|exch| {
                    let fd_exch = fd_nl - rep_block[(a, a)];
                    format!(
                        " | exch {:+.6} vs {fd_exch:+.6} (d {:+.6})",
                        exch[(a, a)],
                        exch[(a, a)] - fd_exch
                    )
                })
                .unwrap_or_default();
            eprintln!(
                "a={a}: H0 {:+.6} vs {fd_h0:+.6} (d {:+.6}) | rep {:+.6} vs {fd_nl:+.6} \
                 (d {:+.6}) | pulay {:+.6} | L {:+.6} vs {fd_total:+.6} (d {:+.6}){exch_line}",
                h0_block[(a, a)],
                h0_block[(a, a)] - fd_h0,
                rep_block[(a, a)],
                rep_block[(a, a)] - fd_nl,
                -pulay[(a, a)],
                frozen[(a, a)],
                frozen[(a, a)] - fd_total
            );
        }
        // step 3: with the offsite second-order-reference block wired the
        // residual is 8.1e-6 at ref_step 5e-3 and scales O(step^2) with the
        // NUMERICAL REFERENCE (6.5e-7 at 1.25e-3, sweep ratios ~4) -- the subset
        // identity is at the reference truncation floor, not an L error.
        assert!(
            max_diff < 5.0e-5,
            "FD-response identity failed: {max_diff:.3e} (frozen-only {max_frozen_diff:.3e}) -- \
             L_ab or the Maxwell identity premise is at fault"
        );
    }

    /// THE Tier-2 acceptance test: the relaxed analytic Hessian (frozen L_ab +
    /// occ-virt 2n+1 + the KNOWN metric piece) must reproduce the production
    /// NUMERICAL Hessian (central FD of the fully-relaxed analytic gradient) on
    /// water. This validates the complete decomposition -- and in particular the
    /// review's metric `W_b^{S,known}` piece, whose omission would leave an O(1e-2)
    /// Pulay-response error.
    #[test]
    fn relaxed_hessian_matches_numerical_hessian_water() {
        let calc = calculator();
        let molecule = water();
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");

        let relaxed = relaxed_density_hessian_fd_fr(
            &calc,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("relaxed hessian");

        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical hessian");

        let ndof = reference.nrows();
        let mut max_diff = 0.0_f64;
        let mut max_frozen_diff = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
                max_frozen_diff =
                    max_frozen_diff.max((relaxed.frozen[(a, b)] - reference[(a, b)]).abs());
                max_ref = max_ref.max(reference[(a, b)].abs());
            }
        }
        // The relaxation must be doing real work: the frozen part alone deviates
        // far more than the relaxed total.
        assert!(max_ref > 0.1, "reference Hessian ~zero (vacuous)");
        assert!(
            max_frozen_diff > 10.0 * max_diff,
            "relaxation not improving: frozen diff {max_frozen_diff:.3e} vs relaxed diff {max_diff:.3e}"
        );
        // Antisymmetry before symmetrization must be small (a variational total).
        assert!(
            relaxed.antisymmetry < 1.0e-3,
            "raw relaxed Hessian antisymmetry {:.3e}",
            relaxed.antisymmetry
        );
        eprintln!(
            "ACCEPTANCE: relaxed vs numerical max diff {max_diff:.3e} (frozen-only \
             {max_frozen_diff:.3e}, max |H_ref| {max_ref:.3e}, antisym {:.3e})",
            relaxed.antisymmetry
        );
        // PROVEN-FLOOR permanent regression (step 6): measured 7.3e-6,
        // which IS the reference's own O(step^2) truncation at 5e-3 -- the
        // strict diagnostic (Richardson reference, three-step regime ratio
        // 4.00) measures the true analytic-vs-numerical agreement at 2.4e-7,
        // BELOW the 1e-6 target on the FULL default term set. ~3x margin over
        // the floor here.
        assert!(
            max_diff < 2.0e-5,
            "relaxed vs numerical Hessian: max diff {max_diff:.3e} (frozen-only diff \
             {max_frozen_diff:.3e}, max |H_ref| {max_ref:.3e}, antisymmetry {:.3e})",
            relaxed.antisymmetry
        );
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet -- the Phase-B
    /// open-shell acceptance system.
    fn ch3() -> Molecule {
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

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    /// Phase-B COLLAPSE-TO-RHF gate: on closed-shell water, the UHF pipeline
    /// run at the exact spin split `(P/2, P/2)` with `F^s = F_restricted` must
    /// reproduce the closed-shell relaxed Hessian. The RELAXATION pieces
    /// `(H - L)` must agree essentially exactly (same orbitals, `f = 1` twice
    /// vs `f = 2` once -- a pure factor-bookkeeping identity, limited only by
    /// CG/kernel-FD noise); the totals additionally differ by the frozen
    /// exchange blocks' representation (closed shell: analytic MFX/BOCORR +
    /// semi-analytic lambda+ri row; UHF: ONE all-channel semi-analytic row) --
    /// an O(outer-FD h^2) representation difference, reported honestly.
    #[test]
    fn relaxed_uhf_pipeline_collapses_to_rhf_on_water() {
        let calc = calculator();
        let molecule = water();
        let options = comparison_options();

        let mut generated_rhf = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state (rhf)");
        let relaxed_rhf = relaxed_density_hessian_fd_fr(
            &calc,
            &molecule,
            &options,
            &mut generated_rhf,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("closed-shell relaxed hessian");

        // Synthesize the exact spin split on a fresh state and run the UHF
        // pipeline (an unrestricted-routed frozen L + the coupled UCPHF).
        let mut generated_uhf = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state (uhf-synth)");
        {
            let state = &mut generated_uhf.electronic_state;
            let density = state.density.as_ref().expect("density").clone();
            let fock = state.fock.as_ref().expect("fock").clone();
            let electrons = state.electron_count.expect("electron count");
            assert_eq!(
                electrons % 2,
                0,
                "water valence electron count must be even"
            );
            state.alpha_density = Some(density.scaled(0.5));
            state.beta_density = Some(density.scaled(0.5));
            state.alpha_fock = Some(fock.clone());
            state.beta_fock = Some(fock);
            state.alpha_electron_count = Some(electrons / 2);
            state.beta_electron_count = Some(electrons / 2);
        }
        let relaxed_uhf = relaxed_density_hessian_fd_fr_unrestricted(
            &calc,
            &molecule,
            &options,
            &mut generated_uhf,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("uhf relaxed hessian on the exact spin split");

        // Relaxation pieces (H - L) must collapse exactly.
        let mut relax_rhf = relaxed_rhf.matrix.clone();
        relax_rhf
            .add_scaled_assign(&relaxed_rhf.frozen, -1.0)
            .unwrap();
        let mut relax_uhf = relaxed_uhf.matrix.clone();
        relax_uhf
            .add_scaled_assign(&relaxed_uhf.frozen, -1.0)
            .unwrap();
        let relax_diff = max_abs_diff(&relax_rhf, &relax_uhf);
        let frozen_diff = max_abs_diff(&relaxed_rhf.frozen, &relaxed_uhf.frozen);
        let total_diff = max_abs_diff(&relaxed_rhf.matrix, &relaxed_uhf.matrix);
        eprintln!(
            "COLLAPSE-TO-RHF: relaxation-piece diff {relax_diff:.3e} | frozen-L diff \
             {frozen_diff:.3e} (exchange-block representation) | total diff {total_diff:.3e} | \
             antisym rhf {:.3e} uhf {:.3e}",
            relaxed_rhf.antisymmetry, relaxed_uhf.antisymmetry
        );
        // Measured: relaxation pieces 4.9e-13 (exact collapse of the f=1
        // per-spin bookkeeping), frozen/total 5.5e-8 (the exchange-block
        // representation O(h^2)). Locked with ~10x margin.
        assert!(
            relax_diff < 1.0e-10,
            "UHF relaxation pieces do not collapse to RHF: {relax_diff:.3e}"
        );
        assert!(
            total_diff < 1.0e-6,
            "UHF total does not collapse to RHF: {total_diff:.3e} (frozen diff {frozen_diff:.3e})"
        );
    }

    /// THE Phase-B acceptance test: the UNRESTRICTED relaxed analytic Hessian
    /// (open-shell frozen L + coupled UCPHF + per-spin metric pieces) must
    /// reproduce the production NUMERICAL Hessian on the CH3 radical (doublet).
    #[test]
    fn relaxed_uhf_hessian_matches_numerical_hessian_ch3() {
        let calc = calculator();
        let molecule = ch3();
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 scf state");
        assert!(
            generated.electronic_state.alpha_density.is_some(),
            "CH3 doublet must take the unrestricted path"
        );

        let relaxed = relaxed_density_hessian_fd_fr_unrestricted(
            &calc,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("uhf relaxed hessian");

        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical hessian");

        let ndof = reference.nrows();
        let mut max_diff = 0.0_f64;
        let mut max_frozen_diff = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
                max_frozen_diff =
                    max_frozen_diff.max((relaxed.frozen[(a, b)] - reference[(a, b)]).abs());
                max_ref = max_ref.max(reference[(a, b)].abs());
            }
        }
        eprintln!(
            "UHF ACCEPTANCE (CH3): relaxed vs numerical max diff {max_diff:.3e} (frozen-only \
             {max_frozen_diff:.3e}, max |H_ref| {max_ref:.3e}, antisym {:.3e})",
            relaxed.antisymmetry
        );
        assert!(max_ref > 0.1, "reference Hessian ~zero (vacuous)");
        assert!(
            max_frozen_diff > 10.0 * max_diff,
            "relaxation not improving: frozen diff {max_frozen_diff:.3e} vs relaxed diff {max_diff:.3e}"
        );
        // Antisymmetry BEFORE symmetrization (reported, not hidden).
        assert!(
            relaxed.antisymmetry < 1.0e-3,
            "raw UHF relaxed Hessian antisymmetry {:.3e}",
            relaxed.antisymmetry
        );
        // Numerical-reference truncation floor at step 5e-3 (~1e-5 scale, as
        // for the closed shell); report the honest measured value above. The
        // ignored Richardson diagnostic below measures the true agreement.
        assert!(
            max_diff < 2.0e-5,
            "UHF relaxed vs numerical Hessian: max diff {max_diff:.3e} (frozen-only diff \
             {max_frozen_diff:.3e}, antisymmetry {:.3e})",
            relaxed.antisymmetry
        );
    }

    /// Phase-B strict diagnostic (expensive; run with `-- --ignored --nocapture`):
    /// Richardson-extrapolate the CH3 numerical reference (three-step regime
    /// check) and measure the TRUE UHF analytic-vs-numerical agreement below
    /// the single-step truncation floor -- the open-shell sibling of
    /// `relaxed_hessian_strict_target_diagnostic`.
    #[test]
    fn relaxed_uhf_hessian_strict_target_diagnostic_ch3() {
        let calc = calculator();
        let molecule = ch3();
        let options = comparison_options();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 scf state");
        let relaxed = relaxed_density_hessian_fd_fr_unrestricted(
            &calc,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
        )
        .expect("uhf relaxed hessian");
        let reference_at = |step: f64| -> Matrix {
            numerical_hessian(
                &calc,
                &molecule,
                &options,
                &HessianOptions {
                    step_bohr: step,
                    ..Default::default()
                },
            )
            .expect("numerical hessian")
        };
        let d_h = reference_at(5.0e-3);
        let d_h2 = reference_at(2.5e-3);
        let d_h4 = reference_at(1.25e-3);
        let n12 = max_abs_diff(&d_h, &d_h2);
        let n24 = max_abs_diff(&d_h2, &d_h4);
        let regime_ratio = n12 / n24;
        let richardson = |fine: &Matrix, coarse: &Matrix| -> Matrix {
            let mut r = fine.scaled(4.0 / 3.0);
            r.add_scaled_assign(coarse, -1.0 / 3.0).expect("richardson");
            r
        };
        let r12 = richardson(&d_h2, &d_h);
        let r24 = richardson(&d_h4, &d_h2);
        let richardson_floor = max_abs_diff(&r12, &r24);
        let strict = max_abs_diff(&relaxed.matrix, &r24);
        eprintln!(
            "UHF RICHARDSON (CH3): |D(h)-D(h/2)| = {n12:.3e}, |D(h/2)-D(h/4)| = {n24:.3e}, \
             regime ratio = {regime_ratio:.2} (O(h^2) => ~4)"
        );
        eprintln!(
            "UHF RICHARDSON (CH3): post-extrapolation floor {richardson_floor:.3e}; \
             max|H_uhf - H_num^Richardson| = {strict:.3e} (raw-vs-D(h) {:.3e})",
            max_abs_diff(&relaxed.matrix, &d_h)
        );
        assert!(
            (2.5..8.0).contains(&regime_ratio),
            "numerical reference not in the O(h^2) regime (ratio {regime_ratio:.2})"
        );
        assert!(
            strict < 1.0e-5,
            "UHF strict target missed: {strict:.3e} (Richardson floor {richardson_floor:.3e})"
        );
    }
}

/// design §2.2 convergence-report policy, end to end on the Hessian assembly:
/// an artificially capped CPHF (one iteration) is RETURNED with
/// `converged = false`, one `WARNING [cpscf]` line per coordinate in the
/// result AND in the warning sink — never a silent matrix, never an error
/// that hides a finite result.
#[cfg(test)]
mod convergence_policy_tests {
    use super::*;
    use crate::diagnostics::warning_sink;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::solver::WARNING_PREFIX;

    fn water() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom {
            atomic_number: z,
            position,
        };
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water")
    }

    #[test]
    fn artificial_non_convergence_reaches_the_hessian_result_and_the_sink() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = water();
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        let mut generated = calc
            .generate_scf_state(&molecule, scf.clone())
            .expect("water SCF");

        let (relaxed, lines) = warning_sink::capture(|| {
            relaxed_density_hessian_fd_fr(
                &calc,
                &molecule,
                &scf,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &ResponseSolverConfig {
                    max_iterations: 1,
                    ..ResponseSolverConfig::default()
                },
            )
        });
        let relaxed = relaxed.expect("an unconverged-but-finite solve is returned, not an error");
        assert!(!relaxed.converged);
        assert_eq!(relaxed.warnings.len(), 9, "{:?}", relaxed.warnings);
        for (coordinate, line) in relaxed.warnings.iter().enumerate() {
            assert!(line.starts_with(WARNING_PREFIX), "{line}");
            assert!(line.contains(&geometry_label(coordinate)), "{line}");
            assert!(line.contains("after 1 iteration"), "{line}");
            assert!(line.contains("converged = false"), "{line}");
        }
        assert_eq!(
            lines, relaxed.warnings,
            "the sink received exactly the result's warnings"
        );
        assert!(relaxed.matrix.data().iter().all(|v| v.is_finite()));
        eprintln!(
            "the unified response solver Hessian non-convergence line: {}",
            relaxed.warnings[0]
        );

        // The converged assembly is clean on both channels.
        let (clean, lines) = warning_sink::capture(|| {
            relaxed_density_hessian_fd_fr(
                &calc,
                &molecule,
                &scf,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &ResponseSolverConfig::default(),
            )
        });
        let clean = clean.expect("relaxed Hessian");
        assert!(clean.converged && clean.warnings.is_empty());
        assert!(lines.is_empty());
    }
}
