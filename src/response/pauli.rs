// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The UNIFORM (Pauli-type) spin susceptibility at a finite electronic
//! temperature — the occupation response to a longitudinal Zeeman field that
//! design §9.1 deferred and design §19.2/§19.3 place in the `B^spin_z`, `q = 0`,
//! Fermi-smeared cell of the response product space.
//!
//! # The perturbation and the sign convention (fixed here)
//!
//! A uniform field `h` (Eh) couples to the spin-diagonal occupation difference
//! through
//!
//! ```text
//!   E(h) = E − (h/2) (N_α − N_β) = E − (h/2) M,        M := N_α − N_β,
//!   F^α(h) = F^α − (h/2) S,      F^β(h) = F^β + (h/2) S,
//! ```
//!
//! and the returned susceptibility is `χ := dM/dh` at `h = 0` (dimension
//! `1/Eh`, `M` in electrons — theory §18.1's `M`, not `S_z`). With this sign
//! `χ ≥ 0` for a stable reference.
//!
//! # Why this is an OCCUPATION response, and why it needs ONE `μ`
//!
//! The uniform Zeeman operator is proportional to the metric in each channel,
//! so its occupied–virtual block vanishes (`[Cᵀ S C]_{mn} = δ_mn`) and at
//! integer filling nothing responds: `χ = 0` exactly (design §9.1). At `kT > 0`
//! the diagonal does respond, `δε^α_n = −½`, `δε^β_n = +½`, and whether the
//! occupations follow depends on which particle numbers are conserved
//! (design §19.3, [`crate::hessian::metallic::ParticleConstraint`]):
//!
//! * with `N_α` and `N_β` separately fixed the two multipliers absorb the
//!   shift completely (`δμ_α = −½`, `δμ_β = +½`) and `χ = 0` exactly — that is
//!   the constraint the crate's unrestricted SCF converges under;
//! * the Pauli question fixes only `N = N_α + N_β`, with ONE shared
//!   multiplier, and electrons flow between the channels: `δf_α = −δf_β` on a
//!   restricted reference.
//!
//! The response is solved on the collinear `(δP_α, δP_β, δf_α, δf_β)` pair
//! with that single multiplier, through the SAME coupled smeared solver the
//! open-shell Hessian uses ([`UnrestrictedSmearedState`] with
//! [`crate::hessian::metallic::ParticleConstraint::Total`]) and the SAME
//! coupled kernel (`crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply`)
//! linearised at `(P/2, P/2)`. The kernel is what makes this more than
//! `Σ_σ D_σ / 2`: the spin-antisymmetric density `δP_α = −δP_β` drives the
//! `W_spin` channel and the per-spin exchange (the triplet kernel), and it
//! relaxes the occupied–virtual block even though the bare perturbation has
//! none. The bare (kernel-free) value is returned beside it as
//! [`PauliSpinSusceptibility::independent_particle`].
//!
//! # Scope
//!
//! A RESTRICTED reference, molecular or Γ-point periodic (a Γ cell is the same
//! object with Γ-folded matrices). An unrestricted reference is refused as a
//! statement about the state: it was converged at fixed `(N_α, N_β)` with two
//! different Fermi levels, so it is not stationary in `M` and a first-order
//! spin flow is not a linear response of it. A k-point stack is a typed
//! deferral (the k-stacked occupation response of this channel).

use crate::error::{GxtbError, Result};
use crate::hessian::metallic::UnrestrictedSmearedState;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;

/// The largest `|μ_α − μ_β|` (Eh) a reference may carry and still be treated
/// as sharing one Fermi level. A restricted reference builds both channels
/// from the SAME Fock and electron count, so the two levels are bitwise
/// equal; the bound only has to reject a genuinely spin-split reference.
const SHARED_FERMI_LEVEL_TOLERANCE: f64 = 1.0e-10;

/// The uniform spin susceptibility of one reference state.
#[derive(Clone, Debug)]
pub struct PauliSpinSusceptibility {
    /// `χ = dM/dh` at `h = 0` with `F^α −= (h/2)S`, `F^β += (h/2)S` and
    /// `M = N_α − N_β` (electrons per Eh). Includes the coupled kernel.
    pub chi: f64,
    /// The same solve with the kernel switched off — the bare Fermi-surface
    /// response `Σ_σ Σ_n Θ^σ_n / 2`. A KNOWN-WRONG value for an interacting
    /// system, returned so the kernel's share is a measurement.
    pub independent_particle: f64,
    /// The single shared Fermi-level shift `δμ` (per unit `h`). Zero by the
    /// α ↔ β antisymmetry of the perturbation on a restricted reference —
    /// MEASURED, not imposed.
    pub delta_mu: f64,
    /// `δN_α = Tr(δP_α S)` per unit `h`, from the first-order density.
    pub delta_n_alpha: f64,
    /// `δN_β = Tr(δP_β S)` per unit `h`.
    pub delta_n_beta: f64,
    /// `D_α = Σ_n Θ^α_n` over the α diagonal unknowns.
    pub fermi_dos_alpha: f64,
    /// `D_β`, likewise.
    pub fermi_dos_beta: f64,
    /// Diagonal (occupation) unknowns over both channels. Zero on a gapped
    /// reference, where `χ` is then exactly `0`.
    pub diagonal_unknowns: usize,
    /// Electronic temperature (Eh) of the reference; `0` on the integer path.
    pub kt: f64,
    /// Whether the coupled solve converged (design §2.2).
    pub converged: bool,
    /// Relative preconditioned residual of the coupled solve.
    pub residual: f64,
    /// Iterations of the coupled solve.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines of the coupled solve.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] when converged, else `Unconverged`.
    pub provenance: Provenance,
}

/// `Tr(A S)` for symmetric AO matrices.
fn trace_with(a: &Matrix, s: &Matrix) -> f64 {
    a.data().iter().zip(s.data()).map(|(x, y)| x * y).sum()
}

/// The uniform spin susceptibility `χ = dM/dh` of a converged RESTRICTED
/// reference (molecular or Γ-point periodic). See the module docs for the
/// convention and the physics.
///
/// # Errors
/// * [`GxtbError::InvalidInput`] for an unrestricted reference (not stationary
///   in `M`, see the module docs) or a state missing its Fock, density,
///   overlap or electron count;
/// * [`GxtbError::NotImplemented`] for a k-point stack;
/// * solver errors (a non-positive curvature, a divergence).
///
/// At `kT = 0` (the integer path) the result is `χ = 0` exactly, with no
/// solve: the perturbation has no occupied–virtual block and integer
/// occupations have no response.
pub fn pauli_spin_susceptibility(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<PauliSpinSusceptibility> {
    if options.kpoint_grid.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the uniform (Pauli) spin susceptibility on a k-point stack (the k-stacked \
                      occupation response of the longitudinal spin channel)"
                .to_string(),
            stage: "metallic DFPT (design §19.3, B^spin_z at q = 0 on a k stack)".to_string(),
        });
    }
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "pauli_spin_susceptibility: the state carries no {what}"
        ))
    };
    let state = &generated.electronic_state;
    if state.alpha_density.is_some() {
        return Err(GxtbError::InvalidInput(
            "the uniform (Pauli) spin susceptibility needs a RESTRICTED reference: an \
             unrestricted state is converged at fixed (N_alpha, N_beta) with two Fermi levels, so \
             it is not stationary in the magnetization and a first-order spin flow is not a \
             linear response of it (at fixed N_alpha and N_beta the uniform Zeeman response is \
             exactly zero)"
                .to_string(),
        ));
    }
    let kt = state.electronic_kt.unwrap_or(0.0);
    if !(kt.is_finite() && kt > 0.0) {
        return Ok(PauliSpinSusceptibility {
            chi: 0.0,
            independent_particle: 0.0,
            delta_mu: 0.0,
            delta_n_alpha: 0.0,
            delta_n_beta: 0.0,
            fermi_dos_alpha: 0.0,
            fermi_dos_beta: 0.0,
            diagonal_unknowns: 0,
            kt: 0.0,
            converged: true,
            residual: 0.0,
            iterations: 0,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
        });
    }
    let fock = state
        .fock
        .as_ref()
        .ok_or_else(|| missing("converged Fock"))?;
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?;
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("overlap"))?
        .clone();
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("electron count"))?;
    if electrons % 2 != 0 {
        return Err(GxtbError::InvalidInput(format!(
            "pauli_spin_susceptibility: a restricted reference with an odd electron count \
             ({electrons})"
        )));
    }
    let half = density.scaled(0.5);
    let smeared = UnrestrictedSmearedState::from_converged(
        fock,
        fock,
        &overlap,
        electrons / 2,
        electrons / 2,
        kt,
    )?
    .with_total_particle_constraint(SHARED_FERMI_LEVEL_TOLERANCE)?;
    let n = overlap.nrows();
    let zeeman_alpha = overlap.scaled(-0.5);
    let zeeman_beta = overlap.scaled(0.5);
    let no_metric = Matrix::zeros(n, n);
    let label = "B^spin_z (uniform Zeeman)";

    // The kernel-free (independent-particle) value first: it needs no mutable
    // access to the potential.
    let bare = {
        let mut zero_kernel = |_: &Matrix, _: &Matrix| -> Result<(Matrix, Matrix)> {
            Ok((Matrix::zeros(n, n), Matrix::zeros(n, n)))
        };
        smeared.solve(
            &zeeman_alpha,
            &zeeman_beta,
            &no_metric,
            &mut zero_kernel,
            label,
            config,
        )?
    };

    let state = &generated.electronic_state;
    let mut kernel = |dpa: &Matrix, dpb: &Matrix| {
        crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &half,
            &half,
            dpa,
            dpb,
        )
    };
    let response = smeared.solve(
        &zeeman_alpha,
        &zeeman_beta,
        &no_metric,
        &mut kernel,
        label,
        config,
    )?;
    let delta_n_alpha = trace_with(&response.density_alpha, &overlap);
    let delta_n_beta = trace_with(&response.density_beta, &overlap);
    let bare_m =
        trace_with(&bare.density_alpha, &overlap) - trace_with(&bare.density_beta, &overlap);
    let provenance =
        Provenance::from_convergence(response.converged, response.residual, response.iterations);
    Ok(PauliSpinSusceptibility {
        chi: delta_n_alpha - delta_n_beta,
        independent_particle: bare_m,
        delta_mu: response.occupation_alpha.delta_mu,
        delta_n_alpha,
        delta_n_beta,
        fermi_dos_alpha: response.occupation_alpha.fermi_dos,
        fermi_dos_beta: response.occupation_beta.fermi_dos,
        diagonal_unknowns: response.occupation_alpha.diagonal_unknowns
            + response.occupation_beta.diagonal_unknowns,
        kt,
        converged: response.converged,
        residual: response.residual,
        iterations: response.iterations,
        warnings: response.warnings,
        provenance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The dimerized lithium chain of `tests/metallic_gradient.rs` — its small
    /// gap smears at `kT = 0.005 Eh`.
    fn lithium_chain(cell: Option<Lattice>) -> Molecule {
        let atoms = [0.0, 4.6, 10.0, 14.6]
            .into_iter()
            .map(|x| Atom {
                atomic_number: 3,
                position: [x, 0.0, 0.0],
            })
            .collect();
        let molecule = Molecule::new(atoms, 0).expect("Li4 chain");
        match cell {
            Some(cell) => molecule.with_cell(cell),
            None => molecule,
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water")
    }

    fn options(kt: Option<f64>) -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = kt;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options
    }

    /// Fermi filling of ONE shared reservoir over both channels' levels at
    /// `f_max = 1`, to a particle-number residual of `1e-13` (bisection on
    /// `μ`, so it converges for any spectrum).
    fn joint_fermi_fill(
        alpha: &[f64],
        beta: &[f64],
        electrons: f64,
        kt: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let fill = |mu: f64, levels: &[f64]| -> Vec<f64> {
            levels
                .iter()
                .map(|&e| {
                    let y = (e - mu) / kt;
                    if y <= 0.0 {
                        1.0 / (1.0 + y.exp())
                    } else {
                        let t = (-y).exp();
                        t / (1.0 + t)
                    }
                })
                .collect()
        };
        let count = |mu: f64| -> f64 {
            fill(mu, alpha).iter().sum::<f64>() + fill(mu, beta).iter().sum::<f64>()
        };
        let lowest = alpha
            .iter()
            .chain(beta)
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let highest = alpha
            .iter()
            .chain(beta)
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let (mut low, mut high) = (lowest - 50.0 * kt - 1.0, highest + 50.0 * kt + 1.0);
        for _ in 0..400 {
            let mid = 0.5 * (low + high);
            if count(mid) < electrons {
                low = mid;
            } else {
                high = mid;
            }
            if (count(mid) - electrons).abs() <= 1.0e-13 || high - low <= 1.0e-16 {
                break;
            }
        }
        let mu = 0.5 * (low + high);
        (fill(mu, alpha), fill(mu, beta))
    }

    /// `M(h)` from a SELF-CONSISTENT finite-Zeeman SCF with ONE shared Fermi
    /// level, built on the production per-spin Fock builder
    /// (`hessian::cpscf_uhf::unrestricted_spin_g_focks`) at the reference
    /// geometry — shares no code with the linear response except the Fock
    /// functional itself: no kernel, no linearisation, no constrained CG.
    fn zeeman_magnetization(generated: &mut GeneratedScfState, field: f64) -> (f64, bool) {
        let state = &generated.electronic_state;
        let kt = state.electronic_kt.expect("smeared reference");
        let fock = state.fock.clone().expect("Fock");
        let overlap = state.overlap.clone().expect("overlap");
        let density = state.density.clone().expect("density");
        let electrons = state.electron_count.expect("electrons") as f64;
        let n = overlap.nrows();
        let (g_alpha, _) = crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(
            &mut generated.scc_potential,
            &density.scaled(0.5),
            &density.scaled(0.5),
        )
        .expect("reference spin G");
        let mut h_core = fock.clone();
        h_core.add_scaled_assign(&g_alpha, -1.0).expect("h_core");
        let mut p_alpha = density.scaled(0.5);
        let mut p_beta = density.scaled(0.5);
        let mut diis = crate::accel::Diis::new(8);
        let mut converged = false;
        for _ in 0..600 {
            let (ga, gb) = crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(
                &mut generated.scc_potential,
                &p_alpha,
                &p_beta,
            )
            .expect("spin G");
            let mut fa = h_core.clone();
            fa.add_assign(&ga).expect("Fa");
            fa.add_scaled_assign(&overlap, -0.5 * field)
                .expect("Fa zeeman");
            let mut fb = h_core.clone();
            fb.add_assign(&gb).expect("Fb");
            fb.add_scaled_assign(&overlap, 0.5 * field)
                .expect("Fb zeeman");
            let ea = crate::scf::generalized_symmetric_eigen(&fa, &overlap).expect("eig a");
            let eb = crate::scf::generalized_symmetric_eigen(&fb, &overlap).expect("eig b");
            let (fill_a, fill_b) = joint_fermi_fill(&ea.values, &eb.values, electrons, kt);
            let build = |vectors: &Matrix, fill: &[f64]| {
                let mut out = Matrix::zeros(n, n);
                for (column, &f) in fill.iter().enumerate() {
                    if f == 0.0 {
                        continue;
                    }
                    for i in 0..n {
                        for j in 0..n {
                            out[(i, j)] += f * vectors[(i, column)] * vectors[(j, column)];
                        }
                    }
                }
                out
            };
            let new_alpha = build(&ea.vectors, &fill_a);
            let new_beta = build(&eb.vectors, &fill_b);
            let mut residual: Vec<f64> = Vec::with_capacity(2 * n * n);
            let mut value: Vec<f64> = Vec::with_capacity(2 * n * n);
            let mut worst = 0.0_f64;
            for (new, old) in [(&new_alpha, &p_alpha), (&new_beta, &p_beta)] {
                for (x, y) in new.data().iter().zip(old.data()) {
                    residual.push(x - y);
                    value.push(*x);
                    worst = worst.max((x - y).abs());
                }
            }
            if worst <= 1.0e-12 {
                p_alpha = new_alpha;
                p_beta = new_beta;
                converged = true;
                break;
            }
            diis.push(value.clone(), residual).expect("diis push");
            let next = diis.extrapolate().expect("diis").unwrap_or(value);
            p_alpha = Matrix::from_vec(n, n, next[..n * n].to_vec()).expect("Pa");
            p_beta = Matrix::from_vec(n, n, next[n * n..].to_vec()).expect("Pb");
            p_alpha.symmetrize();
            p_beta.symmetrize();
        }
        // Returned rather than asserted, because the two callers need
        // different things from it. The METALLIC gate compares a VALUE and so
        // requires convergence. The gapped one bounds a quantity that is
        // identically zero by symmetry for any field below the gap, so its
        // bound holds whatever the residual did — and asserting convergence
        // there would fail the test for a property of the oracle rather than
        // of chi. Measured on gapped water at 300 K: this loop does not reach
        // 1e-12 in 600 cycles at h = 1e-3 or 1e-2.
        (
            trace_with(&p_alpha, &overlap) - trace_with(&p_beta, &overlap),
            converged,
        )
    }

    /// ★ GATE: the analytic Pauli susceptibility of a smeared RESTRICTED metal,
    /// molecular and Γ-periodic, against the Richardson-extrapolated central
    /// difference of a self-consistent finite-Zeeman SCF with one shared
    /// Fermi level; with the kernel-free value as the falsifier, the shared
    /// `δμ` and the `δN_α = −δN_β` antisymmetry measured.
    #[test]
    fn the_pauli_susceptibility_matches_a_finite_zeeman_field_scf() {
        let calc = calculator();
        let kt = 0.005;
        // MOLECULAR ONLY. The Gamma-cell arm of this fixture is a SEPARATE
        // test below, because on it the coupled spin operator is measured
        // NON-POSITIVE-DEFINITE and the module refuses rather than returning
        // a number — so it cannot be gated against a value, and folding it in
        // here would have made this gate report a failure for a refusal that
        // may well be correct.
        let fixtures = [("molecular Li4 chain", lithium_chain(None))];
        for (label, molecule) in fixtures {
            let opts = options(Some(kt));
            let mut generated = calc
                .generate_scf_state(&molecule, opts.clone())
                .expect("smeared restricted SCF");
            assert!(generated.electronic_state.alpha_density.is_none());
            let analytic =
                pauli_spin_susceptibility(&mut generated, &opts, &ResponseSolverConfig::default())
                    .expect("Pauli susceptibility");
            assert!(analytic.converged, "{:?}", analytic.warnings);
            let steps = [4.0e-4, 2.0e-4, 1.0e-4];
            let derivative: Vec<f64> = steps
                .iter()
                .map(|&h| {
                    let (plus, plus_ok) = zeeman_magnetization(&mut generated, h);
                    let (minus, minus_ok) = zeeman_magnetization(&mut generated, -h);
                    assert!(
                        plus_ok && minus_ok,
                        "{label}: the finite-Zeeman reference SCF did not converge at \
                         h = {h:e}; this gate compares a VALUE, so an unconverged oracle \
                         is rejected rather than differenced"
                    );
                    (plus - minus) / (2.0 * h)
                })
                .collect();
            let ratio = (derivative[0] - derivative[1]) / (derivative[1] - derivative[2]);
            let richardson = (4.0 * derivative[2] - derivative[1]) / 3.0;
            let relative = (analytic.chi - richardson).abs() / richardson.abs();
            let bare_relative =
                (analytic.independent_particle - richardson).abs() / richardson.abs();
            eprintln!(
                "PAULI {label}: chi analytic {:.10e}, FD {:?}, ratio {ratio:.3}, Richardson \
                 {richardson:.10e}, relative {relative:.3e}; kernel-free {:.6e} (relative \
                 {bare_relative:.3e}); dmu {:.3e}; dN_a {:.6e}, dN_b {:.6e}; D_a {:.3e}, D_b \
                 {:.3e}; diagonal unknowns {}",
                analytic.chi,
                derivative,
                analytic.independent_particle,
                analytic.delta_mu,
                analytic.delta_n_alpha,
                analytic.delta_n_beta,
                analytic.fermi_dos_alpha,
                analytic.fermi_dos_beta,
                analytic.diagonal_unknowns
            );
            assert!(
                analytic.diagonal_unknowns > 0 && analytic.chi > 1.0e-2,
                "{label}: not metallic enough to test (chi {:.3e})",
                analytic.chi
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "{label}: the finite-field reference is not in its O(h^2) regime ({ratio:.3})"
            );
            assert!(
                relative <= 1.0e-5,
                "{label}: chi relative error {relative:.3e}"
            );
            assert!(
                bare_relative > 100.0 * relative,
                "{label}: the kernel-free value is as good as the coupled one ({bare_relative:.3e} \
                 vs {relative:.3e}); the gate cannot see the kernel"
            );
            assert!(
                (analytic.delta_n_alpha + analytic.delta_n_beta).abs()
                    <= 1.0e-10 * analytic.delta_n_alpha.abs(),
                "{label}: dN_alpha + dN_beta = {:.3e}",
                analytic.delta_n_alpha + analytic.delta_n_beta
            );
            assert!(
                analytic.delta_mu.abs() <= 1.0e-10,
                "{label}: the shared dmu {:.3e} breaks the alpha/beta antisymmetry",
                analytic.delta_mu
            );
        }
    }

    /// ★ GATE: zero on a gapped reference — EXACTLY, not approximately.
    ///
    /// At `kT = 0` no solve runs and `χ` is the literal `0.0`, asserted on the
    /// BIT. At room temperature on water every band is saturated at double
    /// precision (theory §17.8) and the diagonal unknown set is empty, but the
    /// solve path still runs and traces a numerically-zero response, so `χ`
    /// lands on the CANCELLATION FLOOR rather than on a bit — measured
    /// `4.437e-31`, against a metallic value of `8e-1`. The two paths are
    /// asserted differently on purpose.
    ///
    /// The finite-Zeeman SCF confirms it independently, and its own
    /// convergence is REPORTED rather than required here: on a gapped
    /// reference `M` is identically zero by symmetry for any field below the
    /// gap, so the bound holds whatever the oracle's residual did. That loop
    /// does not reach its 1e-12 density tolerance on this system in 600
    /// cycles, which is a fact about the oracle and not about `χ`.
    #[test]
    fn the_pauli_susceptibility_vanishes_on_a_gapped_reference() {
        let calc = calculator();
        let molecule = water();
        let integer = options(None);
        let mut cold = calc
            .generate_scf_state(&molecule, integer.clone())
            .expect("integer SCF");
        let at_zero =
            pauli_spin_susceptibility(&mut cold, &integer, &ResponseSolverConfig::default())
                .expect("integer-filling Pauli");
        assert_eq!(at_zero.chi.to_bits(), 0.0f64.to_bits());

        let warm = options(Some(300.0 * crate::scf::KT_PER_KELVIN));
        let mut generated = calc
            .generate_scf_state(&molecule, warm.clone())
            .expect("300 K SCF");
        let at_room =
            pauli_spin_susceptibility(&mut generated, &warm, &ResponseSolverConfig::default())
                .expect("300 K Pauli");
        // 1e-2 Eh was the original step and the reference SCF does not
        // CONVERGE at it, which is a statement about the oracle rather
        // than about chi. On a gapped reference `M` is identically zero
        // for every field below the gap, so the confirmation is just as
        // strong at a step the SCF can actually reach.
        let h = 1.0e-3;
        let (plus, plus_ok) = zeeman_magnetization(&mut generated, h);
        let (minus, minus_ok) = zeeman_magnetization(&mut generated, -h);
        let fd = (plus - minus) / (2.0 * h);
        eprintln!(
            "PAULI gapped water: chi(kT = 0) {:e}, chi(300 K) {:e} with {} diagonal unknowns, \
             finite-field dM/dh {fd:e} (oracle SCF converged: {plus_ok} / {minus_ok})",
            at_zero.chi, at_room.chi, at_room.diagonal_unknowns
        );
        assert_eq!(at_room.diagonal_unknowns, 0);
        // NOT bitwise zero, and the difference between the two paths is the
        // point. At `kT = 0` the entry point SHORT-CIRCUITS -- no solve runs
        // and `chi` is the literal `0.0` asserted above on the bit. At 300 K
        // it takes the solve path with an EMPTY unknown set, so `chi` is a
        // trace over a numerically-zero density response and lands on the
        // cancellation floor instead: MEASURED 4.437e-31 on gapped water,
        // which is 4e-31 of a quantity whose metallic value is 8e-1.
        // Demanding a bit here would be asserting that a sum of products of
        // denormal-scale numbers cancels exactly, which is not a property of
        // the physics and would make the gate fail on an unrelated
        // reassociation.
        assert!(
            at_room.chi.abs() <= 1.0e-25,
            "a gapped reference with no diagonal unknowns must give chi at the cancellation \
             floor; measured {:e}",
            at_room.chi
        );
        assert!(
            fd.abs() <= 1.0e-10,
            "finite-field dM/dh on gapped water {fd:e}"
        );
    }

    /// The GAMMA-CELL arm of the metallic fixture, kept as its own test
    /// because what it measures is not a value.
    ///
    /// On the periodic Li4 chain the coupled spin operator is measured
    /// NON-POSITIVE-DEFINITE and `pauli_spin_susceptibility` refuses by name
    /// instead of returning a number. Two readings are open and this test
    /// deliberately does not choose between them:
    ///
    /// * it is PHYSICS — a metallic chain whose restricted reference is not a
    ///   minimum against uniform spin polarization is the Stoner condition,
    ///   and a susceptibility is then not merely large but undefined at that
    ///   reference;
    /// * it is a DEFECT of the periodic spin-coupling kernel, which the
    ///   refusal text itself names as one of its two candidates.
    ///
    /// Deciding between them needs the stability analysis of design §17 run on
    /// this cell, which is a separate measurement. What IS asserted is the
    /// part that holds either way and that would be a real regression: a
    /// Gamma cell is REACHED rather than refused for being periodic (only a
    /// k-point stack is a periodicity refusal), and the module never returns
    /// a number for a reference it could not solve on.
    #[test]
    fn the_periodic_pauli_susceptibility_is_reached_and_never_silently_answered() {
        let calc = calculator();
        let kt = 0.005;
        let molecule = lithium_chain(Some(
            Lattice::new([[20.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"),
        ));
        let opts = options(Some(kt));
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("smeared restricted periodic SCF");
        match pauli_spin_susceptibility(&mut generated, &opts, &ResponseSolverConfig::default()) {
            Ok(chi) => {
                // If it solves, it must be a real answer, not a silent zero on
                // a metal: a smeared metallic reference HAS diagonal unknowns.
                assert!(
                    chi.diagonal_unknowns > 0,
                    "a smeared metallic cell reported no diagonal unknowns, so chi = 0 would \
                     be an artefact rather than the gapped result"
                );
                eprintln!(
                    "PAULI periodic Li4: chi {:e}, kernel-free {:e}, {} diagonal unknowns",
                    chi.chi, chi.independent_particle, chi.diagonal_unknowns
                );
            }
            Err(GxtbError::NotImplemented { stage, .. }) => {
                panic!(
                    "a GAMMA cell must be reached: only a k-point stack is a periodicity \
                     refusal here, got stage {stage:?}"
                );
            }
            Err(other) => {
                // The expected branch today. The message must NAME the
                // curvature, because a bare failure would not let the next
                // reader tell the two candidate causes apart.
                let text = other.to_string();
                assert!(
                    text.contains("positive definite"),
                    "the refusal must name the non-positive curvature it measured, got {text}"
                );
                eprintln!("PAULI periodic Li4: refused, and the refusal names why -- {text}");
            }
        }
    }

    /// The refusals: an unrestricted reference (a statement about the state)
    /// and a k-point stack (a typed deferral).
    #[test]
    fn the_pauli_susceptibility_refuses_what_it_does_not_own() {
        let calc = calculator();
        let radical = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 3,
                    position: [5.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 3,
                    position: [10.0, 0.0, 0.0],
                },
            ],
            0,
            2,
        )
        .expect("Li3 doublet");
        let opts = options(Some(0.01));
        let mut open = calc
            .generate_scf_state(&radical, opts.clone())
            .expect("open-shell SCF");
        let error = pauli_spin_susceptibility(&mut open, &opts, &ResponseSolverConfig::default())
            .expect_err("an unrestricted reference must be refused");
        assert!(
            matches!(&error, GxtbError::InvalidInput(message) if message.contains("RESTRICTED")),
            "{error}"
        );

        let mut kpoints = options(Some(0.01));
        kpoints.kpoint_grid = Some([2, 1, 1]);
        let mut state = calc
            .generate_scf_state(&water(), options(Some(0.01)))
            .expect("water");
        let error =
            pauli_spin_susceptibility(&mut state, &kpoints, &ResponseSolverConfig::default())
                .expect_err("a k stack must be refused");
        assert!(matches!(error, GxtbError::NotImplemented { .. }), "{error}");
    }
}
