// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collinear spin response (design §9.1, plan collinear spin response).
//!
//! # The honest scope statement, first
//!
//! A uniform Zeeman term is proportional to the metric within each spin
//! channel, `h^σ = ±(g/4)B_z S`. In the MO basis its occupied–virtual block is
//! `±(g/4)B_z C_v†SC_o = 0` by orthogonality, so `U = 0` and, for a gapped
//! system at fixed `(N_α, N_β)`,
//!
//! ```text
//!   χ_spin(uniform) = 0     exactly — not approximately, not "small".
//! ```
//!
//! The physical uniform susceptibility is an OCCUPATION response (electrons
//! move between the spin channels, changing `N_α − N_β`), which is the same
//! machinery the metallic response needs. [`uniform_spin_magnetizability`]
//! therefore REFUSES rather than returning that exact zero: the zero is a true
//! statement about the wrong object, and returning it as "the spin
//! magnetizability" would be the most convincing wrong number in the module.
//!
//! # The deliverable: the LOCAL susceptibility
//!
//! `χ_spin(A,A') = ∂m_A/∂h_{A'}` — the response of shell `A`'s magnetization
//! to a spin field applied on shell `A'`. Its perturbation is real, Hermitian,
//! Triplet (or per-spin for a UHF reference), at Γ, with no `S^(a)`; the
//! kernel is the W-spin term plus same-spin exchange, because the charge legs
//! cancel between the spin channels. `kT > 0` is refused (fractional
//! occupations are not representable in the response system).
//!
//! # The sum rule is enforced at OPERATOR level
//!
//! Summing the local perturbation over every shell rebuilds the uniform one,
//! so `Σ_{A'} χ(A,A') = 0` is the uniform statement again. That identity is
//! not left to the solve: the AO operator built by
//! [`shell_spin_field_ao_operator`] with a UNIT field on every shell is
//! exactly the overlap matrix, BIT for BIT
//! (`the_uniform_spin_field_is_exactly_the_overlap`), which is the algebraic
//! content of the sum rule. The solved object then carries it to 1.332e-15 on
//! water and 4.096e-12 on the water cation (gate 1e-10).
//!
//! # The two refusals
//!
//! * a PERIODIC state — [`local_spin_susceptibility`] needs a PER-SPIN band
//!   stack and the k-point SCF of this crate is closed-shell only, so the
//!   refusal names periodic open-shell response rather than routing a periodic density through the
//!   molecular UCPHF (the mistake `hessian::analytic_hessian_report` already
//!   guards against);
//! * `kT > 0` — a fractional filling makes `∂m_A/∂h_{A'}` an occupation
//!   response (theory §17), which metallic DFPT landed for the charge channel only.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::perturbation::{
    AoBlocks, FirstOrderOperator, KCoupling, OperatorParity, Perturbation, PerturbationId,
    PerturbationSpin, Provenance, ResponseContext, ScalarKind,
};
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;
use crate::scf::{add_shell_population_potential_to_ao, mulliken_shell_populations};

/// Which reference the spin response is taken around.
///
/// This is what selects the spin row of design §2.1's table for a spin field:
/// a closed-shell reference has a degenerate triplet, so one `s_z` solve
/// supplies the whole response ([`PerturbationSpin::Triplet`]); an open-shell
/// reference does not, and the two spin channels must be solved independently
/// ([`PerturbationSpin::PerSpin`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinReference {
    /// RHF: the triplet kernel (`crate::hessian::cpscf_uhf`'s UCPHF kernel
    /// evaluated at `P/2, P/2` with `±ΔP`).
    ClosedShell,
    /// UHF: independent α and β channels.
    Unrestricted,
}

impl SpinReference {
    /// The design §2.1 spin row this reference implies.
    pub fn perturbation_spin(self) -> PerturbationSpin {
        match self {
            Self::ClosedShell => PerturbationSpin::Triplet,
            Self::Unrestricted => PerturbationSpin::PerSpin,
        }
    }
}

/// The AO operator of a shell-resolved spin field, for the α channel.
///
/// `h^α_{μν} = ½ Σ_s (h_{s(μ)} + h_{s(ν)}) S_{μν}` — the spin term's own AO
/// map ([`crate::scf::add_shell_population_potential_to_ao`], the TRUE
/// population adjoint with no `q = reference − population` sign flip). The β
/// channel is the NEGATION of this matrix: that is what "Triplet" means for
/// this perturbation.
///
/// # The exact identity this routine carries
///
/// With `h_s = 1` on every shell the result is EXACTLY the overlap matrix
/// (`½(1+1)·S = S`, and a multiplication by one is exact in IEEE-754). That is
/// the uniform Zeeman operator, whose occ–virt block vanishes — so
/// `Σ_{A'} χ(A,A') = 0` is not an approximate sum rule to be checked after a
/// solve but an algebraic property of the operator family, testable now.
///
/// # Errors
///
/// Dimension mismatches between `overlap`, `ao_shell` and `shell_field`
/// (statements about the caller's arguments, so `DimensionMismatch` /
/// `InvalidInput`, never a deferral).
pub fn shell_spin_field_ao_operator(
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_field: &[f64],
) -> Result<Matrix> {
    let mut operator = Matrix::zeros(overlap.nrows(), overlap.ncols());
    add_shell_population_potential_to_ao(&mut operator, overlap, ao_shell, shell_field)?;
    Ok(operator)
}

/// `χ_spin(A,A') = ∂m_A/∂h_{A'}`, shell-resolved, with the design §2.2
/// reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalSpinSusceptibility {
    /// `χ[(A, A')]`, shells × shells, atomic units.
    pub chi: Matrix,
    /// Which atom each shell belongs to, so a caller can contract to atoms
    /// without re-deriving the map.
    pub shell_atoms: Vec<usize>,
    /// Which reference the response was taken around.
    pub reference: SpinReference,
    /// Whether every response solve converged.
    pub converged: bool,
    /// Solver warnings, propagated verbatim (design §2.2).
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

impl LocalSpinSusceptibility {
    /// `max_A |Σ_{A'} χ(A, A')|` — the design §9.1 gate (b) sum rule, as a
    /// number the result can be asked for rather than a comment.
    ///
    /// It is exactly zero in exact arithmetic, because summing the local
    /// perturbations rebuilds the uniform one
    /// ([`shell_spin_field_ao_operator`]).
    pub fn sum_rule_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for row in 0..self.chi.nrows() {
            let mut sum = 0.0;
            for col in 0..self.chi.ncols() {
                sum += self.chi[(row, col)];
            }
            worst = worst.max(sum.abs());
        }
        worst
    }

    /// `max_{AA'} |χ(A,A')|` — the SCALE of the object, so every gate above
    /// can assert that the quantity under test is RESOLVABLY nonzero instead
    /// of passing on an identically-zero matrix (design §15).
    pub fn max_abs(&self) -> f64 {
        self.chi.max_abs()
    }

    /// The atom-resolved contraction `χ(a,a') = Σ_{A∈a} Σ_{A'∈a'} χ(A,A')`.
    ///
    /// Both sum rules survive the contraction (row sums of a row-summed matrix
    /// are row sums), so the atom-resolved object carries the same identities.
    pub fn atom_resolved(&self, atoms: usize) -> Result<Matrix> {
        let mut out = Matrix::zeros(atoms, atoms);
        for (probe, &probe_atom) in self.shell_atoms.iter().enumerate() {
            for (source, &source_atom) in self.shell_atoms.iter().enumerate() {
                if probe_atom >= atoms || source_atom >= atoms {
                    return Err(GxtbError::InvalidInput(format!(
                        "shell→atom map references atom {}, but only {atoms} atoms were given",
                        probe_atom.max(source_atom)
                    )));
                }
                out[(probe_atom, source_atom)] += self.chi[(probe, source)];
            }
        }
        Ok(out)
    }

    /// `max_{AA'} |χ(A,A') − χ(A',A)|` — design §9.1 gate (c).
    pub fn symmetry_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for row in 0..self.chi.nrows() {
            for col in 0..self.chi.ncols() {
                worst = worst.max((self.chi[(row, col)] - self.chi[(col, row)]).abs());
            }
        }
        worst
    }
}

/// A local spin field on one shell, as a [`Perturbation`] (design §2.1).
///
/// | row | value | why |
/// |---|---|---|
/// | parity | `Hermitian` | the AO operator `½(h_μ+h_ν)S_{μν}` is real symmetric |
/// | scalar | `Real` | molecular / Γ, no phase |
/// | spin | `Triplet` or `PerSpin` | see [`SpinReference`] |
/// | k | `Molecular` | design §9.1 is Γ only |
/// | `S^(a)` | none | the field does not move the basis |
/// | kernel | `Full` (the SPIN channel does the selecting) | the charge legs cancel between σ, which is a property of `PerturbationSpin::Triplet`, not of the parity |
///
/// `fock_density_partner` is `Ok(None)`: the perturbing operator is a FIXED
/// one-electron operator (linear in `h`, constant in `P`), exactly like the
/// electric field, so `∂F^(h)/∂P ≡ 0`. That is a structural zero, not a
/// deferral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalSpinField {
    /// Shell index the field acts on.
    pub shell: usize,
    /// Atom the shell belongs to — carried so the perturbation can answer
    /// [`PerturbationId::SpinField`], which is atom-resolved.
    pub atom: usize,
    /// Reference the response is taken around.
    pub reference: SpinReference,
}

impl Perturbation for LocalSpinField {
    fn id(&self) -> PerturbationId {
        PerturbationId::SpinField { atom: self.atom }
    }

    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }

    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }

    fn spin(&self) -> PerturbationSpin {
        self.reference.perturbation_spin()
    }

    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }

    fn has_overlap_response(&self) -> bool {
        false
    }

    /// The α-CHANNEL operator `h^α = ½(h_{s(μ)}+h_{s(ν)})S_{μν}` with a unit
    /// field on [`LocalSpinField::shell`].
    ///
    /// # The Triplet convention this fixes (it used to be the refusal here)
    ///
    /// design §2.1 does not say what a `FirstOrderOperator` means for a
    /// `Triplet` perturbation: whether `fock` carries the α-channel operator
    /// with the β channel implied to be its NEGATION, or the spin-summed
    /// object. This implementation fixes the first reading, and
    /// [`spin_mirrored_response`] — the solve that produces
    /// [`local_spin_susceptibility`] — consumes exactly this matrix with
    /// `+h` on α and `−h` on β (asserted bit for bit by
    /// `the_perturbation_seam_returns_the_operator_the_solve_uses`). A caller
    /// that reads `fock` as the spin-SUMMED operator would be off by a factor
    /// of two and would see no structural gate fail, which is why the
    /// convention is written here rather than left implicit.
    fn first_order(&self, ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        let potential = &ctx.state.scc_potential;
        let shells = ctx.state.shell_count;
        if self.shell >= shells {
            return Err(GxtbError::InvalidInput(format!(
                "local spin field: shell {} is outside the state ({shells} shells)",
                self.shell
            )));
        }
        let mut field = vec![0.0; shells];
        field[self.shell] = 1.0;
        let operator =
            shell_spin_field_ao_operator(&potential.overlap, &potential.ao_shell, &field)?;
        Ok(FirstOrderOperator {
            fock: AoBlocks::Molecular(operator),
            overlap: None,
            provenance: Provenance::Analytic,
        })
    }

    /// Identically zero — see the type docs. `Ok(None)` is the framework's
    /// word for "this is structurally zero", and it is a different statement
    /// from a deferral.
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Ok(None)
    }
}

/// The UNIFORM spin magnetizability — REFUSED on purpose (collinear spin response).
///
/// It is exactly zero for a gapped system at fixed `(N_α, N_β)` (module docs),
/// and that zero is a true statement about a quantity nobody wants: the
/// physical uniform susceptibility is an occupation / Fermi-level response and
/// belongs with the metallic deferral. Returning `0.0` here would be the
/// single most convincing wrong number this track could produce, so the seam
/// refuses and says which object the caller actually wants
/// ([`local_spin_susceptibility`]).
pub fn uniform_spin_magnetizability(_state: &GeneratedScfState) -> Result<f64> {
    Err(GxtbError::NotImplemented {
        feature: "the UNIFORM spin magnetizability. For a gapped system at fixed (N_alpha, \
                  N_beta) it is EXACTLY zero, because a uniform Zeeman term is proportional to \
                  the metric and its occupied-virtual block vanishes; the physical uniform \
                  susceptibility is an occupation / Fermi-level response and is on the metallic \
                  deferral ledger. Use spin::collinear::local_spin_susceptibility for the \
                  shell-resolved object, whose row sums reproduce this exact zero"
            .to_string(),
        stage: "collinear spin response (design §9.1, the occupation-response deferral)"
            .to_string(),
    })
}

/// The per-spin density response to a family of SPIN-MIRRORED one-electron
/// operators (`F^α += h`, `F^β −= h`) — the one solve design §9.1's local
/// susceptibility and design §9.2's Fermi-contact coupling both run through.
///
/// This is the shared body so the two observables cannot drift apart in the
/// convention that matters: the α channel takes `+h` and the β channel `−h`,
/// which is what "Triplet" means for a real Hermitian spin operator.
#[derive(Clone, Debug)]
pub struct SpinMirroredResponse {
    /// Which reference the response was taken around.
    pub reference: SpinReference,
    /// `δP^α` per operator, in the order the operators were given.
    pub dp_alpha: Vec<Matrix>,
    /// `δP^β` per operator.
    pub dp_beta: Vec<Matrix>,
    /// The occ–virt amplitudes `U^α` per operator (kept so a 2n+1 assembly can
    /// reuse them without re-solving).
    pub u_alpha: Vec<Matrix>,
    /// `U^β` per operator.
    pub u_beta: Vec<Matrix>,
    /// The design §2.2 convergence report over every solve.
    pub report: ResponseReport,
}

/// The occ–virt block of an AO operator in the MO basis of one spin channel.
fn operator_ov_rhs(propagator: &OccVirtResponsePropagator, operator: &Matrix) -> Result<Matrix> {
    let mo = propagator.fock_to_mo(operator)?;
    let norb = propagator.num_orbitals();
    let mut rhs = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            rhs[(a, i)] = mo[(a, i)];
        }
    }
    Ok(rhs)
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the collinear spin response requires the {what} on the converged state"
    ))
}

/// The two refusals design §9.1 fixes, in one place so no entry point can skip
/// one of them.
///
/// * a PERIODIC cell — the per-spin Bloch/k stack does not exist (the k-point
///   SCF is closed-shell only, `integrals::cycle_build`), so there is no
///   periodic per-spin propagator to solve on. Routing a periodic density
///   through the molecular UCPHF is exactly the mistake
///   `hessian::analytic_hessian_report` already guards against;
/// * `kT > 0` — a fractional filling makes the response an OCCUPATION
///   response (theory §17), which metallic DFPT landed for the CHARGE channel only.
fn refuse_unsupported_reference(generated: &GeneratedScfState) -> Result<()> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the collinear spin response of a PERIODIC state. The deliverable needs a \
                      PER-SPIN band stack, and the k-point SCF of this crate is closed-shell \
                      only, so no periodic per-spin propagator exists to solve on; the response \
                      would have to route a periodic density through the MOLECULAR UCPHF, which \
                      is the silently-wrong answer this refusal exists to prevent"
                .to_string(),
            stage: "periodic open-shell response (design §0.3 open-shell policy; design §15 'periodic open-shell DFPT')"
                .to_string(),
        });
    }
    if let Some(kt) = generated
        .electronic_state
        .electronic_kt
        .filter(|kt| *kt > 0.0)
    {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the collinear spin response at a finite electronic temperature (kt = \
                 {kt:.6e} Eh). A fractional filling makes d m_A / d h_A' an OCCUPATION response \
                 (theory §17): the field shifts the levels, the FILLING of those levels responds \
                 through d f / d eps, and the occ-virt amplitudes are therefore not the whole \
                 answer. Note what is NOT the reason: the per-spin particle numbers stay FIXED, \
                 because the unrestricted SCF fills each channel against its own electron count \
                 - so the missing piece is the occupation channel at fixed N_alpha and N_beta, \
                 not electrons moving between the channels"
            ),
            stage: "open-shell metallic DFPT (design §9.1 'kt>0 is refused'; design §15 occupation-response deferral)"
                .to_string(),
        });
    }
    Ok(())
}

/// Solve the per-spin response to every operator in `operators`, with the α
/// channel taking `+h` and the β channel `−h`.
///
/// The reference is READ from the state, never taken from the caller: a
/// restricted state gives [`SpinReference::ClosedShell`] (the design §9.1
/// triplet route — the UCPHF system built at `P/2, P/2` with equal spin
/// Focks, so the kernel is `ucphf_analytic_kernel_apply` at `P/2, P/2` and the
/// `±ΔP` mirroring comes from the right-hand side), an unrestricted state
/// gives [`SpinReference::Unrestricted`].
///
/// # Errors
///
/// The two refusals of `refuse_unsupported_reference`, a state missing the
/// converged Fock/overlap/electron counts, an odd electron count on a
/// restricted state, and any solver failure (a diverged or indefinite
/// operator is an error, never a returned number).
pub fn spin_mirrored_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    operators: &[Matrix],
    label: &dyn Fn(usize) -> String,
    solver_config: &ResponseSolverConfig,
) -> Result<SpinMirroredResponse> {
    refuse_unsupported_reference(generated)?;
    let (reference, alpha_fock, beta_fock, overlap, alpha_electrons, beta_electrons, base) = {
        let state = &generated.electronic_state;
        let overlap = state
            .overlap
            .as_ref()
            .ok_or_else(|| missing("overlap"))?
            .clone();
        if let Some(alpha_density) = state.alpha_density.as_ref() {
            let beta_density = state
                .beta_density
                .as_ref()
                .ok_or_else(|| missing("β density"))?;
            (
                SpinReference::Unrestricted,
                state
                    .alpha_fock
                    .as_ref()
                    .ok_or_else(|| missing("α Fock"))?
                    .clone(),
                state
                    .beta_fock
                    .as_ref()
                    .ok_or_else(|| missing("β Fock"))?
                    .clone(),
                overlap,
                state
                    .alpha_electron_count
                    .ok_or_else(|| missing("α electron count"))?,
                state
                    .beta_electron_count
                    .ok_or_else(|| missing("β electron count"))?,
                (alpha_density.clone(), beta_density.clone()),
            )
        } else {
            let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?.clone();
            let density = state
                .density
                .as_ref()
                .ok_or_else(|| missing("converged density"))?;
            let electrons = state
                .electron_count
                .ok_or_else(|| missing("electron count"))?;
            if !electrons.is_multiple_of(2) {
                return Err(GxtbError::InvalidInput(format!(
                    "a restricted state with {electrons} electrons cannot be split into equal \
                     spin channels; the collinear spin response of an open shell needs the \
                     UNRESTRICTED state"
                )));
            }
            let half = density.scaled(0.5);
            (
                SpinReference::ClosedShell,
                fock.clone(),
                fock,
                overlap,
                electrons / 2,
                electrons / 2,
                (half.clone(), half),
            )
        }
    };
    let (base_alpha, base_beta) = base;
    let system = UcphfSystem::from_converged(
        &alpha_fock,
        &beta_fock,
        &overlap,
        alpha_electrons,
        beta_electrons,
    )?;
    // Unified solver, identity preconditioner — the same configuration
    // `response::polarizability`'s open-shell branch runs (design §2.2).
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;

    let mut report = ResponseReport::new();
    let mut dp_alpha = Vec::with_capacity(operators.len());
    let mut dp_beta = Vec::with_capacity(operators.len());
    let mut u_alpha = Vec::with_capacity(operators.len());
    let mut u_beta = Vec::with_capacity(operators.len());
    for (index, operator) in operators.iter().enumerate() {
        // `(D + K̃) U = −R` with `R^α = +[Cᵀ h C]_ov`, `R^β = −[Cᵀ h C]_ov`.
        let rhs_alpha = operator_ov_rhs(&system.alpha, operator)?.scaled(-1.0);
        let rhs_beta = operator_ov_rhs(&system.beta, operator)?;
        let solution = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (ka, kb) = ucphf_analytic_kernel_apply(
                    state,
                    potential,
                    options,
                    &base_alpha,
                    &base_beta,
                    da,
                    db,
                )?;
                Ok(Density::unrestricted(ka, kb))
            };
            solver::solve(
                &response_system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&response_system, &[&rhs_alpha, &rhs_beta])?,
                &label(index),
                solver_config,
            )?
        };
        report.absorb(&solution);
        let mut blocks = solution.amplitudes.to_ov_matrices(&response_system)?;
        if blocks.len() != 2 {
            return Err(GxtbError::DimensionMismatch {
                context: "spin-mirrored response amplitudes".to_string(),
                expected: "2 spin blocks".to_string(),
                actual: format!("{} blocks", blocks.len()),
            });
        }
        let u_b = blocks.remove(1);
        let u_a = blocks.remove(0);
        dp_alpha.push(system.alpha.amplitudes_to_ao_density(&u_a)?);
        dp_beta.push(system.beta.amplitudes_to_ao_density(&u_b)?);
        u_alpha.push(u_a);
        u_beta.push(u_b);
    }
    report.emit();
    Ok(SpinMirroredResponse {
        reference,
        dp_alpha,
        dp_beta,
        u_alpha,
        u_beta,
        report,
    })
}

/// The local (shell-resolved) static spin susceptibility
/// `χ_spin(A,A') = ∂m_A/∂h_{A'}` (design §9.1), with the design §2.2 reporting
/// contract.
///
/// # Sign and normalization (stated, because nothing else pins them)
///
/// The perturbation adds `Σ_s h_s m_s` to the energy, realized as
/// `F^α += Σ_s h_s popmap_s` and `F^β −= Σ_s h_s popmap_s`
/// ([`shell_spin_field_ao_operator`]); `m_A = pop_A(P_α) − pop_A(P_β)` is the
/// production Mulliken magnetization. So `∂E/∂h_A = m_A` and
/// `χ(A,A') = ∂²E/∂h_A∂h_{A'}`, whose symmetry is a Maxwell relation — which
/// is why the matrix below is built ASYMMETRICALLY (row `A` from the density
/// response, column `A'` from the solve) and its symmetry ASSERTED
/// ([`LocalSpinSusceptibility::symmetry_residual`]) rather than imposed.
///
/// Because the perturbation RAISES the α levels where `h > 0`, the diagonal
/// is negative: `χ(A,A) < 0`.
///
/// # Errors
///
/// See [`spin_mirrored_response`] — a periodic cell and `kT > 0` are typed,
/// stage-named refusals.
pub fn local_spin_susceptibility(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<LocalSpinSusceptibility> {
    local_spin_susceptibility_with_config(generated, options, &ResponseSolverConfig::default())
}

/// [`local_spin_susceptibility`] with explicit solver controls (the design §2.2
/// artificial-non-convergence gate drives this seam with
/// `max_iterations = 1`).
pub fn local_spin_susceptibility_with_config(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<LocalSpinSusceptibility> {
    let shells = generated.shell_count;
    let shell_atoms: Vec<usize> = generated.shell_atoms.clone();
    if shell_atoms.len() != shells {
        return Err(GxtbError::DimensionMismatch {
            context: "spin susceptibility shell→atom map".to_string(),
            expected: format!("{shells} shells"),
            actual: format!("{} shells", shell_atoms.len()),
        });
    }
    let (overlap, ao_shell) = {
        let potential = &generated.scc_potential;
        (potential.overlap.clone(), potential.ao_shell.clone())
    };
    let mut operators = Vec::with_capacity(shells);
    for shell in 0..shells {
        let mut field = vec![0.0; shells];
        field[shell] = 1.0;
        operators.push(shell_spin_field_ao_operator(&overlap, &ao_shell, &field)?);
    }
    let response = spin_mirrored_response(
        generated,
        options,
        &operators,
        &|index| format!("spin field on shell {index}"),
        solver_config,
    )?;
    let mut chi = Matrix::zeros(shells, shells);
    for source in 0..shells {
        let alpha =
            mulliken_shell_populations(&response.dp_alpha[source], &overlap, &ao_shell, shells)?;
        let beta =
            mulliken_shell_populations(&response.dp_beta[source], &overlap, &ao_shell, shells)?;
        for probe in 0..shells {
            chi[(probe, source)] = alpha[probe] - beta[probe];
        }
    }
    Ok(LocalSpinSusceptibility {
        chi,
        shell_atoms,
        reference: response.reference,
        converged: response.report.converged,
        warnings: response.report.warnings.clone(),
        provenance: response.report.provenance(),
    })
}

/// The FINITE-FIELD UHF reference the spin track's gates are cross-checked
/// against (design §9.1 gate (a), design §9.2's FC gate).
///
/// `#[cfg(test)]` on purpose: design §15 forbids production finite differences,
/// so this whole module vanishes from a release build. It is `pub(crate)`
/// rather than buried inside `mod tests` because [`crate::spin::coupling`]
/// needs the SAME displaced-field SCF for the Fermi-contact gate, and two
/// hand-synchronized copies of a finite-difference reference is precisely how
/// two gates end up measuring different things.
#[cfg(test)]
pub(crate) mod fd_reference {
    use super::*;
    use crate::hessian::cpscf_uhf::unrestricted_spin_g_focks;
    use crate::integrals::GeneratedSccPotential;
    use crate::scf::{
        ScfOptions, UnrestrictedScfInput, UnrestrictedScfPotential,
        run_unrestricted_scf_with_potential,
    };

    /// design §9.1 gate (a)'s `LocalSpinFieldPotential`, generalized from a
    /// shell field to an arbitrary AO operator: the production SCC potential
    /// with a SPIN-SIGN-MIRRORED one-electron operator added on top,
    /// `F^α += O`, `F^β −= O`.
    ///
    /// With `O = ½Σ_s h_s (popmap_s)` it is the spin-sign-mirrored
    /// `FixedShellPotential` design §9.1 names; with `O = c·½h^FC_N` it is the
    /// finite-FC-field potential design §9.2 names. One type, so the two gates
    /// cannot disagree about what "mirrored" means.
    pub(crate) struct MirroredAoPotential<'a> {
        pub(crate) inner: &'a mut GeneratedSccPotential,
        pub(crate) operator: Matrix,
    }

    impl UnrestrictedScfPotential for MirroredAoPotential<'_> {
        fn energy_and_focks(
            &mut self,
            alpha_density: &Matrix,
            beta_density: &Matrix,
            alpha_fock: &mut Matrix,
            beta_fock: &mut Matrix,
        ) -> Result<f64> {
            let mut energy =
                self.inner
                    .energy_and_focks(alpha_density, beta_density, alpha_fock, beta_fock)?;
            alpha_fock.add_assign(&self.operator)?;
            beta_fock.add_scaled_assign(&self.operator, -1.0)?;
            // E_pert = Tr[(P_α − P_β)·O], so the reported energy stays the one
            // whose gradient the Fock above is.
            energy += alpha_density.trace_product(&self.operator)?
                - beta_density.trace_product(&self.operator)?;
            Ok(energy)
        }
    }

    /// The SCF controls of the FD reference: the production mixer with the
    /// stop rules tightened.
    ///
    /// Threshold justification (measured, see
    /// `the_local_spin_susceptibility_matches_a_finite_field_uhf_calculation`):
    /// the two-sided FD residual fits `4.45·h² + 5.2e-11/h`, i.e. the
    /// displaced magnetizations carry ~1.0e-10 of SCF noise at these
    /// tolerances. With the PRODUCTION stop rules the generic driver and the
    /// production driver settle 6.97e-7 apart in `m`, which is 1600× that
    /// noise and would dominate the gate — so the fixtures of the FD tests are
    /// generated with these options too, after which the two agree to 6.9e-13.
    pub(crate) fn tight_scf_options(base: &ScfOptions) -> ScfOptions {
        ScfOptions {
            max_cycles: 400,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-12,
            residual_tolerance: 1.0e-10,
            ..base.clone()
        }
    }

    /// The converged per-spin densities, Focks and electron counts of a
    /// generated state (the restricted case takes the exact `(P/2, P/2)`
    /// split, which is exact by the quadratic homogeneity of the unified
    /// exchange — `hessian::cpscf_uhf` module docs).
    pub(crate) fn converged_spin_pair(
        generated: &GeneratedScfState,
    ) -> (Matrix, Matrix, Matrix, usize, usize) {
        let state = &generated.electronic_state;
        match (state.alpha_density.as_ref(), state.beta_density.as_ref()) {
            (Some(pa), Some(pb)) => (
                pa.clone(),
                pb.clone(),
                state.alpha_fock.clone().expect("α Fock"),
                state.alpha_electron_count.expect("α count"),
                state.beta_electron_count.expect("β count"),
            ),
            _ => {
                let density = state.density.clone().expect("density");
                let fock = state.fock.clone().expect("Fock");
                let electrons = state.electron_count.expect("electron count");
                let half = density.scaled(0.5);
                (half.clone(), half, fock, electrons / 2, electrons / 2)
            }
        }
    }

    /// Run a FULL frozen-basis UHF SCF with the mirrored operator switched on
    /// and return the converged `(P_α, P_β)`.
    ///
    /// `h_core = F^s_conv − G^s[conv]` is the same exact extraction
    /// `hessian::cpscf_uhf::frozen_density_spin_focks_at` uses, so the
    /// displaced calculation is the SAME functional the analytic response
    /// differentiates — differing only in the added operator.
    pub(crate) fn displaced_spin_densities(
        generated: &mut GeneratedScfState,
        scf_options: &ScfOptions,
        operator: &Matrix,
    ) -> (Matrix, Matrix) {
        let result = displaced_spin_state(generated, scf_options, operator);
        (result.alpha_density, result.beta_density)
    }

    /// Retain the variational energy as an independent second-derivative
    /// oracle; density differences alone cannot check its normalization.
    pub(crate) fn displaced_spin_state(
        generated: &mut GeneratedScfState,
        scf_options: &ScfOptions,
        operator: &Matrix,
    ) -> crate::scf::UnrestrictedScfResult {
        let (pa, pb, fa, na, nb) = converged_spin_pair(generated);
        let (ga, _gb) =
            unrestricted_spin_g_focks(&mut generated.scc_potential, &pa, &pb).expect("G^s[conv]");
        let mut h_core = fa;
        h_core.add_scaled_assign(&ga, -1.0).expect("h_core");
        let input = UnrestrictedScfInput {
            h_core,
            overlap: generated.scc_potential.overlap.clone(),
            alpha_electrons: na,
            beta_electrons: nb,
            initial_alpha_density: Some(pa),
            initial_beta_density: Some(pb),
        };
        let mut potential = MirroredAoPotential {
            inner: &mut generated.scc_potential,
            operator: operator.clone(),
        };
        let result = run_unrestricted_scf_with_potential(&input, &mut potential, scf_options)
            .expect("displaced-field UHF SCF");
        assert!(
            result.converged,
            "the displaced-field UHF reference did not converge in {} cycles — an unconverged \
             FD reference would make the gate meaningless",
            result.cycles
        );
        result
    }
}

#[cfg(test)]
mod tests {
    use super::fd_reference::{displaced_spin_densities, tight_scf_options};
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;
    use crate::scf::ScfOptions;

    /// The shell magnetization of a displaced-field UHF run (design §9.1's FD
    /// observable).
    fn frozen_basis_uhf_magnetization(
        generated: &mut GeneratedScfState,
        scf_options: &ScfOptions,
        field: &[f64],
    ) -> Vec<f64> {
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let shells = field.len();
        let operator =
            shell_spin_field_ao_operator(&overlap, &ao_shell, field).expect("spin-field operator");
        let (alpha_density, beta_density) =
            displaced_spin_densities(generated, scf_options, &operator);
        let alpha = mulliken_shell_populations(&alpha_density, &overlap, &ao_shell, shells)
            .expect("α populations");
        let beta = mulliken_shell_populations(&beta_density, &overlap, &ao_shell, shells)
            .expect("β populations");
        (0..shells).map(|s| alpha[s] - beta[s]).collect()
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> GeneratedScfState {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        calculator()
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water SCF")
    }

    /// The doublet water cation — the UNRESTRICTED (`PerSpin`) reference.
    fn water_cation() -> GeneratedScfState {
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let molecule =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet");
        calculator()
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water cation SCF")
    }

    /// THE sum rule, at operator level and BIT for BIT.
    ///
    /// Summing the local spin perturbations over every shell gives the uniform
    /// Zeeman operator, and the uniform Zeeman operator is proportional to the
    /// METRIC — here, exactly equal to it. Since a uniform operator's occ–virt
    /// block vanishes by orthogonality, `Σ_{A'} χ(A,A') = 0` follows
    /// algebraically, before any solver runs. The equality is asserted on
    /// `to_bits`, not to a tolerance: `½(1+1)·S = S` is exact in IEEE-754, and
    /// anything else means the AO map is not the one the spin term uses.
    #[test]
    fn the_uniform_spin_field_is_exactly_the_overlap() {
        let state = water();
        let potential = &state.scc_potential;
        let unit_field = vec![1.0; state.shell_count];
        let operator =
            shell_spin_field_ao_operator(&potential.overlap, &potential.ao_shell, &unit_field)
                .expect("uniform spin field");
        assert_eq!(operator.nrows(), potential.overlap.nrows());
        let mut compared = 0usize;
        for (a, b) in operator.data().iter().zip(potential.overlap.data().iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "the uniform shell spin field is not bit-identical to the overlap ({a:e} vs \
                 {b:e}) — the sum rule Sum_A' chi(A,A') = 0 rests on this equality"
            );
            compared += 1;
        }
        assert_eq!(compared, operator.nrows() * operator.ncols());
    }

    /// A single-shell field is symmetric, supported on the shell it names, and
    /// the family is LINEAR — so the uniform operator really is the sum of the
    /// local ones and not merely equal to the overlap by coincidence.
    #[test]
    fn the_local_spin_fields_are_symmetric_and_sum_to_the_uniform_one() {
        let state = water();
        let potential = &state.scc_potential;
        let n = potential.overlap.nrows();
        let shells = state.shell_count;
        let mut accumulated = Matrix::zeros(n, n);
        for shell in 0..shells {
            let mut field = vec![0.0; shells];
            field[shell] = 1.0;
            let operator =
                shell_spin_field_ao_operator(&potential.overlap, &potential.ao_shell, &field)
                    .expect("local spin field");
            for r in 0..n {
                for c in 0..n {
                    assert!(
                        (operator[(r, c)] - operator[(c, r)]).abs() <= 1.0e-15,
                        "shell {shell}: the spin-field operator must be symmetric"
                    );
                }
            }
            accumulated.add_assign(&operator).expect("same shape");
        }
        let drift = accumulated
            .sub(&potential.overlap)
            .expect("same shape")
            .max_abs();
        // Threshold: 1e-14 absolute — a sum of `shells` exact halves; the
        // bit-identical statement is the previous test, this one is about
        // LINEARITY of the family.
        assert!(
            drift <= 1.0e-14,
            "the local spin fields do not add up to the uniform one ({drift:e})"
        );
    }

    /// The uniform magnetizability refuses instead of returning its exact
    /// zero, and the refusal names the occupation-response deferral.
    #[test]
    fn the_uniform_spin_magnetizability_refuses_rather_than_returning_zero() {
        let state = water();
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
            "the refusal must SAY that the quantity is exactly zero, so the caller learns the \
             physics rather than assuming an unimplemented integral: {feature}"
        );
    }

    /// THE deliverable, on a closed-shell reference: the local susceptibility
    /// exists, is RESOLVABLY nonzero, obeys the uniform sum rule and is
    /// symmetric — the three statements design §9.1 gates (b) and (c) make.
    ///
    /// Measured on water (`data/water.xyz`, 4 shells, default physics):
    ///
    /// ```text
    ///   max |χ|                  = 3.635459e0   (the scale: non-vacuity)
    ///   χ(0,0)                   = -1.165911e0  (the sign)
    ///   max_A |Σ_A' χ(A,A')|     = 1.332e-15    (gate ≤ 1e-10)
    ///   max |χ(A,A') − χ(A',A)|  = 2.498e-16    (gate ≤ 1e-10)
    /// ```
    ///
    /// The sum rule is the uniform statement of the module docs: summing the
    /// local perturbations rebuilds the metric, whose occ–virt block vanishes.
    /// The symmetry is a MAXWELL relation — the matrix is built
    /// asymmetrically (row from the density response, column from the solve)
    /// and the equality asserted, never imposed.
    #[test]
    fn the_local_spin_susceptibility_obeys_the_sum_rule_and_is_symmetric() {
        let mut state = water();
        let options = GeneratedScfOptions::default();
        let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");
        assert_eq!(chi.reference, SpinReference::ClosedShell);
        assert!(chi.converged, "the response solves must converge");
        assert_eq!(chi.provenance, Provenance::Analytic);
        assert_eq!(chi.chi.nrows(), state.shell_count);
        let scale = chi.max_abs();
        println!(
            "water χ_spin: scale {scale:.6e}, sum rule {:.3e}, symmetry {:.3e}, diagonal \
             {:.6e}",
            chi.sum_rule_residual(),
            chi.symmetry_residual(),
            chi.chi[(0, 0)]
        );
        // NON-VACUITY (design §15 / audit): every threshold below would pass
        // on an identically-zero matrix, so the scale is asserted FIRST.
        // 1e-3 is three orders below the measured 3.635459e0 and twelve
        // orders above the sum-rule residual (1.332e-15), so it separates
        // "computed" from "rounding".
        assert!(
            scale > 1.0e-3,
            "χ_spin is not resolvably nonzero (max |χ| = {scale:e}) — every gate below would \
             pass vacuously"
        );
        assert!(
            chi.sum_rule_residual() <= 1.0e-10,
            "Σ_A' χ(A,A') = {:e} (gate 1e-10)",
            chi.sum_rule_residual()
        );
        assert!(
            chi.symmetry_residual() <= 1.0e-10,
            "χ(A,A') − χ(A',A) = {:e} (gate 1e-10)",
            chi.symmetry_residual()
        );
        // The sign is a statement about the physics, not about the plumbing:
        // the field RAISES the α levels where it is positive, so the local
        // moment responds NEGATIVELY.
        for shell in 0..state.shell_count {
            assert!(
                chi.chi[(shell, shell)] < 0.0,
                "shell {shell}: the diagonal of ∂m_A/∂h_A must be negative, got {}",
                chi.chi[(shell, shell)]
            );
        }
        // The atom contraction inherits the sum rule.
        let atoms = state.scc_potential.molecule.len();
        let per_atom = chi.atom_resolved(atoms).expect("atom contraction");
        let mut worst = 0.0_f64;
        for a in 0..atoms {
            let row: f64 = (0..atoms).map(|b| per_atom[(a, b)]).sum();
            worst = worst.max(row.abs());
        }
        assert!(worst <= 1.0e-10, "atom-resolved sum rule {worst:e}");
    }

    /// The same three statements on an UNRESTRICTED (`PerSpin`) reference —
    /// the doublet water cation. Measured:
    ///
    /// ```text
    ///   max |χ|                  = 3.339160e0
    ///   max_A |Σ_A' χ(A,A')|     = 4.096e-12   (gate ≤ 1e-10)
    ///   max |χ(A,A') − χ(A',A)|  = 2.048e-12   (gate ≤ 1e-10)
    /// ```
    ///
    /// This is the branch where the two spin channels are genuinely
    /// independent, so it exercises the coupled UCPHF kernel rather than the
    /// triplet shortcut.
    #[test]
    fn the_unrestricted_spin_susceptibility_obeys_the_same_identities() {
        let mut state = water_cation();
        let options = GeneratedScfOptions::default();
        let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");
        assert_eq!(chi.reference, SpinReference::Unrestricted);
        assert!(chi.converged);
        let scale = chi.max_abs();
        println!(
            "water cation χ_spin: scale {scale:.6e}, sum rule {:.3e}, symmetry {:.3e}",
            chi.sum_rule_residual(),
            chi.symmetry_residual()
        );
        assert!(
            scale > 1.0e-3,
            "χ_spin is not resolvably nonzero ({scale:e})"
        );
        assert!(
            chi.sum_rule_residual() <= 1.0e-10,
            "Σ_A' χ(A,A') = {:e}",
            chi.sum_rule_residual()
        );
        assert!(
            chi.symmetry_residual() <= 1.0e-10,
            "χ(A,A') − χ(A',A) = {:e}",
            chi.symmetry_residual()
        );
    }

    /// How much of `χ_spin` the kernel's **W-spin leg** carries — measured on
    /// the reference where that leg EXISTS, because it does not exist on both.
    ///
    /// design §9.1 fixes the kernel as "W-spin plus same-spin exchange".
    /// `integrals::cycle_build` (`:231`) builds the spin coupling `W` only when
    /// `molecule.spin_multiplicity() != 1` — it is irrelevant to a closed-shell
    /// ENERGY, where `m = 0` — and the kernel action
    /// [`crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply`] adds its
    /// spin-polarization block under `if let Some(coupling) =
    /// potential.spin_coupling`. So on a CLOSED-SHELL reference the triplet
    /// kernel of [`local_spin_susceptibility`] is the same-spin exchange ALONE,
    /// and the same is true of `response::kernel::apply_triplet_kernel` (the TD
    /// triplet route), which carries the identical guard.
    ///
    /// Neither finite-field gate in this module can see that: their SCF runs
    /// through the SAME `GeneratedSccPotential`, so the reference and the
    /// analytic route agree on whichever functional the potential carries. The
    /// falsifiable statement available here is the SIZE of the leg, measured by
    /// switching it off on a reference that has it — the SCF is untouched
    /// (the state is already converged), so this isolates the KERNEL's W block
    /// and nothing else.
    ///
    /// Measured on the doublet water cation (printed by the test); the gate is
    /// that the leg is a leading-order contribution and not a rounding
    /// correction, so "the closed-shell route omits it" is a statement with
    /// consequences rather than a technicality.
    #[test]
    fn the_w_spin_leg_of_the_kernel_is_a_leading_order_contribution() {
        let mut state = water_cation();
        let options = GeneratedScfOptions::default();
        let coupling = state
            .scc_potential
            .spin_coupling
            .clone()
            .expect("an open-shell reference carries the W table");
        let max_w = coupling.iter().fold(0.0_f64, |acc, w| acc.max(w.abs()));
        let with_w = local_spin_susceptibility(&mut state, &options).expect("χ with W");
        // Only the KERNEL changes: the state stays the one the SCF converged.
        state.scc_potential.spin_coupling = None;
        let without_w = local_spin_susceptibility(&mut state, &options).expect("χ without W");
        state.scc_potential.spin_coupling = Some(coupling);

        let scale = with_w.max_abs();
        let drift = with_w
            .chi
            .sub(&without_w.chi)
            .expect("same shape")
            .max_abs();
        println!(
            "W-spin kernel leg (water cation): max |W| = {max_w:.6e} Eh, max |χ| = {scale:.6e}, \
             max |χ_with_W − χ_without_W| = {drift:.6e} ({:.2}% of the scale)",
            100.0 * drift / scale
        );
        assert!(
            with_w.converged && without_w.converged,
            "both solves must converge, or the difference is a solver artefact"
        );
        // Both objects still obey the sum rule — the leg is a genuine kernel
        // channel, not a symmetry-breaking term.
        for (label, chi) in [("with W", &with_w), ("without W", &without_w)] {
            assert!(
                chi.sum_rule_residual() <= 1.0e-10 * chi.max_abs(),
                "{label}: Σ_A' χ(A,A') = {:e}",
                chi.sum_rule_residual()
            );
        }
        assert!(
            drift > 1.0e-2 * scale,
            "the W-spin leg moves χ by only {drift:e} out of {scale:e}; if it really is \
             negligible then the closed-shell route's missing leg is harmless and this gate \
             should say so — but the measurement is what decides, not the reading"
        );
    }

    /// design §9.1 gate (a): the analytic `∂m_A/∂h_{A'}` against a REAL
    /// displaced-field UHF calculation — a full SCF at `±h` with the
    /// spin-sign-mirrored shell potential switched on.
    ///
    /// Measured on the doublet water cation, two-sided, three steps:
    ///
    /// ```text
    ///   |m(0)_FD − m_production|  = 6.932e-13  (the FD reference sits on the
    ///                                           SAME SCF solution)
    ///   max |χ_analytic − χ_FD|   = 4.5664e-5  at h = 3.2e-3
    ///                             = 1.1444e-5  at h = 1.6e-3
    ///                             = 4.3157e-7  at h = 2.0e-4  (gate ≤ 1e-6)
    ///   Richardson ratio          = 3.990      (gate [3.5, 4.5])
    /// ```
    ///
    /// The ratio 3.990 is the statement that matters: the residual is the
    /// `O(h²)` truncation of the FD reference, so the analytic value IS the
    /// limit of the difference quotient. The gate stays at the design notes's 1e-6 rather
    /// than being tightened to 4.3e-7, because 4.3e-7 is a property of the
    /// step, not of the analytic route.
    #[test]
    fn the_local_spin_susceptibility_matches_a_finite_field_uhf_calculation() {
        // The fixture is generated with the SAME tightened stop rules the
        // displaced-field runs use. With the production defaults the two
        // drivers settle 7.0e-7 apart in `m` (measured), and the analytic
        // derivative would then be taken at a different point from the FD.
        let base = GeneratedScfOptions::default();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let molecule =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet");
        let mut state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("water cation SCF");
        let shells = state.shell_count;
        let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");
        let scale = chi.max_abs();
        assert!(
            scale > 1.0e-3,
            "χ_spin is not resolvably nonzero ({scale:e})"
        );

        let scf_options = tight_scf_options(&options.scf);
        // The zero-field reference must be the production state, or the FD is
        // differentiating a different SCF solution.
        let zero = frozen_basis_uhf_magnetization(&mut state, &scf_options, &vec![0.0; shells]);
        let production = state
            .scc_potential
            .shell_magnetization(
                state.electronic_state.alpha_density.as_ref().expect("α"),
                state.electronic_state.beta_density.as_ref().expect("β"),
            )
            .expect("production magnetization");
        let mut drift = 0.0_f64;
        for shell in 0..shells {
            drift = drift.max((zero[shell] - production[shell]).abs());
        }
        println!("FD reference at h = 0 vs production magnetization: {drift:.3e}");
        assert!(
            drift <= 1.0e-9,
            "the displaced-field SCF at h = 0 does not reproduce the production state \
             ({drift:e}) — the finite-field gate would then compare two different solutions"
        );

        // THREE steps, because the FD residual is `a·h² + b/h`: the `h²`
        // truncation of the two-sided quotient plus the SCF noise `b` of the
        // displaced states divided by the step. Fitting the two measured
        // points at 8e-4 and 4e-4 gives `a = 4.45`, `b = 5.2e-11` (i.e. the
        // displaced magnetizations carry ~1e-10 of noise, which is what a
        // 1e-12 density tolerance buys). So:
        //
        //   * the two LARGE steps (3.2e-3, 1.6e-3) are truncation-dominated
        //     and give the Richardson ratio;
        //   * the SMALL step (2e-4) sits near the minimum of `a·h² + b/h`
        //     (`h_opt = (b/2a)^{1/3} ≈ 1.8e-4`) and carries the absolute gate.
        let mut worst = [0.0_f64; 3];
        let mut worst_at = [(0usize, 0usize); 3];
        let steps = [3.2e-3_f64, 1.6e-3_f64, 2.0e-4_f64];
        for (slot, &h) in steps.iter().enumerate() {
            for source in 0..shells {
                let mut plus = vec![0.0; shells];
                plus[source] = h;
                let mut minus = vec![0.0; shells];
                minus[source] = -h;
                let m_plus = frozen_basis_uhf_magnetization(&mut state, &scf_options, &plus);
                let m_minus = frozen_basis_uhf_magnetization(&mut state, &scf_options, &minus);
                for probe in 0..shells {
                    let fd = (m_plus[probe] - m_minus[probe]) / (2.0 * h);
                    let diff = (chi.chi[(probe, source)] - fd).abs();
                    if diff > worst[slot] {
                        worst[slot] = diff;
                        worst_at[slot] = (probe, source);
                    }
                }
            }
        }
        let ratio = worst[0] / worst[1];
        for slot in 0..3 {
            println!(
                "χ_spin analytic vs finite-field UHF: h = {:e} → {:.4e} at {:?}",
                steps[slot], worst[slot], worst_at[slot]
            );
        }
        println!("Richardson ratio (h = 3.2e-3 / 1.6e-3): {ratio:.3}");
        assert!(
            worst[2] <= 1.0e-6,
            "analytic χ_spin vs displaced-field UHF: {:e} at {:?} (design §9.1 gate 1e-6)",
            worst[2],
            worst_at[2]
        );
        // Richardson arbitration (design §15(b)): the residual must be the
        // O(h²) truncation of the FD reference, not a disagreement with the
        // analytic route. A ratio far from 4 would mean the two objects
        // differ by something that does NOT vanish with the step.
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the FD residual does not fall as h² (ratio {ratio:.3}) — the analytic χ_spin is \
             then not the limit of the difference quotient"
        );
    }

    /// design §9.1 gate (d): the RHF TRIPLET route against UHF-from-RHF as
    /// `h → 0`.
    ///
    /// On a closed-shell reference the response is taken through the UCPHF
    /// system built at `(P/2, P/2)` with equal spin Focks — the triplet
    /// shortcut. The FD reference is a genuine UNRESTRICTED SCF started from
    /// `(P/2, P/2)` with the mirrored field on, i.e. exactly "UHF-from-RHF",
    /// so the agreement as `h → 0` is gate (d) and gate (a) at once.
    ///
    /// Measured on water, two-sided, three steps:
    ///
    /// ```text
    ///   max |χ_analytic − χ_FD| = 5.6676e-5 at h = 3.2e-3
    ///                           = 1.4194e-5 at h = 1.6e-3
    ///                           = 4.6454e-7 at h = 2.0e-4  (gate ≤ 1e-6)
    ///   Richardson ratio        = 3.993     (gate [3.5, 4.5])
    ///   max |χ|                 = 3.635459e0
    ///   max |m| at h = 0        = 0.0 exactly (no broken symmetry)
    /// ```
    #[test]
    fn the_closed_shell_triplet_route_matches_uhf_from_rhf() {
        let base = GeneratedScfOptions::default();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        assert!(
            state.electronic_state.alpha_density.is_none(),
            "the fixture must be RESTRICTED, or this is not the triplet route"
        );
        let shells = state.shell_count;
        let chi = local_spin_susceptibility(&mut state, &options).expect("χ_spin");
        assert_eq!(chi.reference, SpinReference::ClosedShell);
        let scale = chi.max_abs();
        assert!(
            scale > 1.0e-3,
            "χ_spin is not resolvably nonzero ({scale:e})"
        );

        let scf_options = tight_scf_options(&options.scf);
        let zero = frozen_basis_uhf_magnetization(&mut state, &scf_options, &vec![0.0; shells]);
        let zero_field_moment = zero.iter().fold(0.0_f64, |acc, m| acc.max(m.abs()));
        println!("UHF-from-RHF at h = 0: max |m| = {zero_field_moment:.3e}");
        assert!(
            zero_field_moment <= 1.0e-9,
            "a closed-shell reference must stay unpolarized at h = 0 ({zero_field_moment:e}) — a \
             broken-symmetry solution would make the FD measure a different state"
        );

        let steps = [3.2e-3_f64, 1.6e-3_f64, 2.0e-4_f64];
        let mut worst = [0.0_f64; 3];
        for (slot, &h) in steps.iter().enumerate() {
            for source in 0..shells {
                let mut plus = vec![0.0; shells];
                plus[source] = h;
                let mut minus = vec![0.0; shells];
                minus[source] = -h;
                let m_plus = frozen_basis_uhf_magnetization(&mut state, &scf_options, &plus);
                let m_minus = frozen_basis_uhf_magnetization(&mut state, &scf_options, &minus);
                for probe in 0..shells {
                    let fd = (m_plus[probe] - m_minus[probe]) / (2.0 * h);
                    worst[slot] = worst[slot].max((chi.chi[(probe, source)] - fd).abs());
                }
            }
        }
        let ratio = worst[0] / worst[1];
        println!(
            "RHF triplet vs UHF-from-RHF: {:.4e} (h = 3.2e-3), {:.4e} (h = 1.6e-3), {:.4e} \
             (h = 2e-4), ratio {ratio:.3}, scale {scale:.6e}",
            worst[0], worst[1], worst[2]
        );
        assert!(
            worst[2] <= 1.0e-6,
            "the RHF triplet route and UHF-from-RHF disagree by {:e} (gate 1e-6)",
            worst[2]
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the residual does not fall as h² (ratio {ratio:.3}) — the triplet route is then not \
             the h → 0 limit of the unrestricted one"
        );
    }

    /// A PERIODIC state is refused BY NAME, and the refusal says which stage
    /// owns the missing object rather than routing a periodic density through
    /// the molecular UCPHF.
    #[test]
    fn a_periodic_state_is_refused_by_name() {
        use crate::periodic::Lattice;
        let l = 8.5;
        let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
            .expect("water")
            .with_cell(Lattice::new([[l, 0.0, 0.0], [0.4, l, 0.0], [-0.2, 0.3, l]]).expect("cell"));
        let options = GeneratedScfOptions::default();
        let mut state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic Γ SCF");
        let error = local_spin_susceptibility(&mut state, &options).unwrap_err();
        let GxtbError::NotImplemented { feature, stage } = &error else {
            panic!("expected a typed deferral, got {error:?}");
        };
        assert!(
            stage.starts_with("periodic open-shell response "),
            "the periodic refusal must name the stage that owns the per-spin Bloch stack, got \
             {stage:?}"
        );
        assert!(
            feature.contains("PER-SPIN") && feature.contains("MOLECULAR UCPHF"),
            "the refusal must say WHAT is missing and what the wrong alternative would be: \
             {feature}"
        );
    }

    /// The `Perturbation` seam returns exactly the matrix the solve consumes,
    /// BIT for BIT — so the Triplet convention recorded on
    /// [`LocalSpinField::first_order`] (α-channel operator, β the negation)
    /// cannot drift away from what [`local_spin_susceptibility`] does.
    #[test]
    fn the_perturbation_seam_returns_the_operator_the_solve_uses() {
        let state = water();
        let options = GeneratedScfOptions::default();
        let calculator = calculator();
        let molecule = state.scc_potential.molecule.clone();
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
        for shell in 0..state.shell_count {
            let perturbation = LocalSpinField {
                shell,
                atom: state.shell_atoms[shell],
                reference: SpinReference::ClosedShell,
            };
            let first = perturbation
                .first_order(&ctx)
                .expect("first-order operator");
            assert!(
                first.overlap.is_none(),
                "a spin field does not move the basis"
            );
            assert_eq!(first.provenance, Provenance::Analytic);
            let AoBlocks::Molecular(from_seam) = &first.fock else {
                panic!("the molecular spin field must be a single AO block");
            };
            let mut field = vec![0.0; state.shell_count];
            field[shell] = 1.0;
            let direct = shell_spin_field_ao_operator(
                &state.scc_potential.overlap,
                &state.scc_potential.ao_shell,
                &field,
            )
            .expect("direct operator");
            for (a, b) in from_seam.data().iter().zip(direct.data().iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "shell {shell}: the Perturbation seam and the solve must use the SAME \
                     operator"
                );
            }
        }
    }

    /// design §2.2: an artificially capped solve reaches the RESULT as
    /// `converged = false` plus a warning plus `Provenance::Unconverged` —
    /// never as a converged number.
    #[test]
    fn an_unconverged_spin_solve_is_reported_not_swallowed() {
        let mut state = water();
        let options = GeneratedScfOptions::default();
        let capped = ResponseSolverConfig {
            max_iterations: 1,
            ..ResponseSolverConfig::default()
        };
        let chi = local_spin_susceptibility_with_config(&mut state, &options, &capped)
            .expect("a capped solve still returns, it just says so");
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
    }

    /// The design §2.1 rows, asserted rather than commented — including the
    /// reference-dependent spin row, which is the one thing the existing
    /// `response::perturbation::SpinField` hard-codes.
    #[test]
    fn the_local_spin_field_fills_the_spec_table_rows() {
        for (reference, expected_spin) in [
            (SpinReference::ClosedShell, PerturbationSpin::Triplet),
            (SpinReference::Unrestricted, PerturbationSpin::PerSpin),
        ] {
            let perturbation = LocalSpinField {
                shell: 0,
                atom: 0,
                reference,
            };
            assert_eq!(perturbation.parity(), OperatorParity::Hermitian);
            assert_eq!(perturbation.scalar(), ScalarKind::Real);
            assert_eq!(perturbation.spin(), expected_spin);
            assert_eq!(perturbation.k_coupling(), KCoupling::Molecular);
            assert!(!perturbation.has_overlap_response());
            // The charge legs cancel because the perturbation is TRIPLET, not
            // because of its parity: a Hermitian perturbation keeps the full
            // kernel and the spin channel does the selecting.
            assert_eq!(
                perturbation.kernel_sectors(),
                crate::response::perturbation::KernelSectors::Full
            );
            assert_eq!(perturbation.id(), PerturbationId::SpinField { atom: 0 });
        }
    }

    /// The reporting contract: both residuals are computable from the result
    /// type, and an unconverged solve is representable.
    #[test]
    fn the_susceptibility_result_exposes_the_sum_rule_and_the_symmetry() {
        let chi = Matrix::from_vec(2, 2, vec![1.0, -1.0, -0.5, 0.5]).expect("2x2");
        let result = LocalSpinSusceptibility {
            chi,
            shell_atoms: vec![0, 1],
            reference: SpinReference::ClosedShell,
            converged: false,
            warnings: vec!["WARNING [cpscf] iteration limit".to_string()],
            provenance: Provenance::Unconverged {
                residual: 1.0e-5,
                iterations: 500,
            },
        };
        assert!(result.sum_rule_residual() < 1.0e-15, "rows sum to zero");
        assert!((result.symmetry_residual() - 0.5).abs() < 1.0e-15);
        assert!(!result.converged && !result.warnings.is_empty());
    }
}
