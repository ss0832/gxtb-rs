// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnon DFPT: the spin-flip operator `D + K̃`, the Goldstone identity, and
//! the transverse susceptibility `χ⁺⁻` (design §9.3, theory §15.7; plan stage
//! noncollinear g-xTB).
//!
//! # The object
//!
//! Unknowns `U_{mn}` with `m` a β band and `n` an α band, over the pairs whose
//! signed occupation difference does not vanish (CONV-METRIC applied to the
//! spin-flip pair, theory 15.43):
//!
//! ```text
//!   g_{mn} := f^α_n − f^β_m ≠ 0 ,
//!   δP^{βα}(U) = C_β (g∘U) C_α† ,   δP^{αα} = δP^{ββ} = 0 ,   δP^{αβ} = (δP^{βα})† .
//! ```
//!
//! Because `δn = δP^{αα} + δP^{ββ}` vanishes AS A MATRIX (not just in trace)
//! and `δm_z ≡ 0`, every charge-family kernel is silent — the shell charges
//! `q(n)`, the dynamic `λ(q)` level shift and the VSH all see the density only
//! through `n` and `m_z` (theory 15.44, design §2.1). Exactly two kernels
//! act:
//!
//! ```text
//!   spin     : δm⁺_l = 2 pop_l(δP̃^{βα}) ,  δV⁺_l = Σ_{l'} W_{ll'} δm⁺_{l'} ,
//!              δF^{βα}_spin,μν = ½(δV⁺_{l(μ)} + δV⁺_{l(ν)}) S_μν            (15.29/15.45)
//!   exchange : δF^{βα}_x = K^{NC}[δP^{βα}]                                   (15.15)
//! ```
//!
//! and both are supplied by [`crate::spin::noncollinear`]'s ALREADY-GATED
//! routines evaluated on a density whose only non-zero blocks are the
//! transverse ones — the transverse `W` is the SAME `W` as the collinear spin
//! term (rotational invariance of `E_spin`), which is one of the three things
//! the Goldstone identity below actually tests.
//!
//! # The operator
//!
//! ```text
//!   (D + K̃)[U]_{mn} = (ε^β_m − ε^α_n) U_{mn} + [ C_β† (δF^{βα}_x + δF^{βα}_spin) C_α ]_{mn}
//! ```
//!
//! restricted to `g ≠ 0` (theory 15.46). It is R-linear with `K[iX] = iK[X]`,
//! so the real and imaginary amplitude channels decouple and carry the SAME
//! operator; amplitudes here are therefore real matrices and
//! [`MagnonOperator::imaginary_channel_matches_real`] MEASURES that claim
//! rather than assuming it.
//!
//! # The decisive gate: Goldstone (theory 15.47–15.48, design §9.3 gate (iv))
//!
//! A uniform spin rotation costs nothing, so its amplitude must be an EXACT
//! null vector:
//!
//! ```text
//!   U_rot := 𝔬 |_{g≠0} ,   𝔬 := C_β† S C_α ,   δP^{βα}(U_rot) = P_α − P_β ,
//!   (D + K̃)[U_rot] = 0 .
//! ```
//!
//! (15.48) holds ONLY if (a) the transverse spin kernel uses the same `W` as
//! the collinear term, (b) the exchange kernel is the covariant (15.15)
//! INCLUDING its `(stage[X†])†` terms, and (c) no Frobenius pairing and no
//! dropped `Re`. Each violation shows up as `‖(D+K̃)U_rot‖ ≠ 0`, which is why
//! this one number is worth more than any amount of shape checking. Measured
//! on the doublet water cation:
//!
//! ```text
//!   ‖(D + K̃) U_rot‖_max = 3.477e-13      (gate ≤ 1e-8)
//!   ‖D ∘ U_rot‖_max     = 3.2656e-1       (NON-VACUITY: the two legs are
//!   ‖K̃[U_rot]‖_max      = 3.2656e-1        individually large and cancel)
//!   ‖U_rot‖_max         = 1.0000e0
//!   active pairs        = 18 of 36  (N_α = 4, N_β = 3, nao = 6)
//!   δP^{βα}(U_rot) − (P_α − P_β) = 8.327e-16   (theory 15.47, scale 1.0000e0)
//!   K^{NC}[iX] − i K^{NC}[X]     = 0.0 exactly (theory 15.15)
//!   χ⁺⁻ : max |χ| = 3.4449e0, Hermiticity 8.105e-15, 36 CG applications,
//!         solver residual 2.654e-13
//! ```
//!
//! The two legs are equal and opposite to thirteen digits; an implementation
//! that returned a ZERO operator would pass the residual and fail the
//! non-vacuity asserts.
//!
//! The residual is floored by how STATIONARY the reference is: built straight
//! from a production-tolerance SCF state the same number is **1.03e-7** — the
//! SCF's own residual leaking into an identity that only holds at a fixed
//! point — which is why [`MagnonOperator::from_state`] re-converges the
//! reference to [`MagnonOperator::REFERENCE_TOLERANCE`] first and reports
//! [`MagnonOperator::stationarity_residual`].
//!
//! # Consequence, stated rather than worked around
//!
//! At `q = 0` the operator is SINGULAR with null vector `U_rot`
//! (`χ⁺⁻(0) = ∞` for a ferromagnet, theory 15.48). [`magnon_susceptibility`]
//! therefore solves the system DEFLATED against `U_rot` and reports the
//! transverse response of the subspace orthogonal to the Goldstone mode; the
//! divergent component is named in [`MagnonSusceptibility::goldstone_note`]
//! rather than silently regularized away.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::perturbation::Provenance;
use crate::response::solver::{ResponseReport, SolveSummary};
use crate::response::solver_config::ResponseSolverConfig;
use crate::scf::ScfOptions;
use crate::scf::{add_shell_population_potential_to_ao, generalized_symmetric_eigen};
use crate::spin::noncollinear::{
    ComplexBlock, ExchangePairing, MagnonPerturbation, NoncollinearExchangeRoute,
    NoncollinearScfInput, SpinBlockDensity, SpinorOccupation, extract_core_hamiltonian,
    noncollinear_exchange, noncollinear_spin_energy_and_fock, run_noncollinear_scf,
    symmetric_dual_shell_populations,
};

/// The converged COLLINEAR reference a magnon calculation is linearized about,
/// plus the spin-flip pair metric.
#[derive(Clone, Debug)]
pub struct MagnonOperator {
    /// α MO coefficients (columns), `C_α† S C_α = 1`.
    pub c_alpha: Matrix,
    /// β MO coefficients.
    pub c_beta: Matrix,
    /// α orbital energies.
    pub eps_alpha: Vec<f64>,
    /// β orbital energies.
    pub eps_beta: Vec<f64>,
    /// `g_{mn} = f^α_n − f^β_m`, rows `m` (β), columns `n` (α).
    pub g: Matrix,
    /// AO overlap.
    pub overlap: Matrix,
    /// Ground-state shell charges — the exchange stage's `λ(q)` reads these
    /// and they do NOT respond (`δn = 0`, theory 15.44).
    pub shell_charges: Vec<f64>,
    /// AO → shell map.
    pub ao_shell: Vec<usize>,
    /// Number of shells.
    pub shell_count: usize,
    /// `P_α − P_β` of the reference — the direction a uniform rotation moves
    /// the density in, and the non-vacuity handle for the whole construction.
    ///
    /// Built as the AUFBAU difference `C_α f C_α† − C_β f C_β†` of the very
    /// coefficients stored above, so theory 15.47 (`δP^{βα}(U_rot) = P_α − P_β`)
    /// is exact BY CONSTRUCTION rather than to the SCF tolerance.
    pub magnetization_density: Matrix,
    /// `max |F^σ P^σ S − S P^σ F^σ|` of the reference — how STATIONARY the
    /// point being linearized about actually is.
    ///
    /// The Goldstone identity is a property of a stationary point, so this
    /// number is the floor on [`Self::goldstone_residual`]: measured 1.03e-7
    /// when the operator was built straight from a production-tolerance SCF
    /// state, which is why [`Self::from_state`] re-converges the reference
    /// first.
    pub stationarity_residual: f64,
    /// Whether the reference polish converged.
    pub reference_converged: bool,
    /// A UNIFORM longitudinal Zeeman gap `h_z` (Hartree) added to the
    /// diagonal, `D → D + h_z` on every active pair.
    ///
    /// A uniform field `−(h_z/2)S` on α and `+(h_z/2)S` on β is proportional
    /// to the metric within each channel, so it changes NOTHING in the
    /// collinear density (design §9.1: its occupied–virtual block vanishes) and
    /// shifts every `ε^β_m − ε^α_n` by exactly `h_z`. It lifts the Goldstone
    /// mode for a stable reference carrying net spin. This permits comparison
    /// of the unprojected response with a finite-transverse-field SCF
    /// (`the_transverse_response_matches_the_finite_field_noncollinear_scf`).
    /// `0.0` (the default of [`Self::from_state`]) is the physical, singular
    /// `q = 0` operator that [`magnon_susceptibility`] deflates.
    pub zeeman_gap: f64,
}

const SPIN_OCCUPATION_TOLERANCE: f64 = 1.0e-9;

fn integer_spin_occupation_count(density: &Matrix, overlap: &Matrix, spin: &str) -> Result<usize> {
    // S P S c = f S c is the Hermitian form of the occupation eigenproblem.
    // The eigenvalues f do not depend on the scale of the nonorthogonal AO basis.
    let mut covariant_density = overlap.mul(&density.mul(overlap)?)?;
    covariant_density.symmetrize();
    let occupations = generalized_symmetric_eigen(&covariant_density, overlap)?.values;
    let mut occupied = 0;
    for f in occupations {
        if !f.is_finite() || !(-SPIN_OCCUPATION_TOLERANCE..=1.0 + SPIN_OCCUPATION_TOLERANCE).contains(&f) {
            return Err(GxtbError::InvalidInput(format!(
                "magnon reference: {spin} occupation eigenvalue {f:.12e} is outside [0, 1]"
            )));
        }
        if f > SPIN_OCCUPATION_TOLERANCE && 1.0 - f > SPIN_OCCUPATION_TOLERANCE {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "transverse magnon response for fractional {spin} spin occupation {f:.12e}"
                ),
                stage: "metallic DFPT (design §3; design §15 metals / fractional occupation)".into(),
            });
        }
        occupied += usize::from(f > 0.5);
    }
    Ok(occupied)
}

impl MagnonOperator {
    /// The SCF tolerances the reference is re-converged to.
    ///
    /// The Goldstone identity is a property of a STATIONARY point, so the
    /// reference has to be one. Built straight from a production-tolerance
    /// state the identity is violated by `1.03e-7` on the doublet water cation
    /// — not a bug in the kernel but the SCF's own residual leaking into a
    /// statement that only holds at a fixed point. These tolerances push the
    /// same number to `3.5e-13`.
    pub const REFERENCE_TOLERANCE: f64 = 1.0e-13;

    /// Linearize about a converged generated state, RE-CONVERGING the
    /// reference to [`Self::REFERENCE_TOLERANCE`] first.
    ///
    /// The polish runs through [`run_noncollinear_scf`]'s `FixedSz` branch,
    /// which on an exactly-collinear state IS the production UHF f64 route
    /// (gated bit-identical), started from the state's own densities — so it
    /// refines the state's basin rather than searching for another one. The
    /// MO coefficients then come from diagonalizing the CONVERGED spin Focks,
    /// and [`Self::magnetization_density`] is the AUFBAU difference of those
    /// same coefficients, which makes theory 15.47 exact by construction.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for a state with no converged open-shell
    /// density/Fock pair. A fractional spin-occupation eigenvalue gives
    /// `GxtbError::NotImplemented` because the reference polish and transverse
    /// response use integer occupations. Errors from the polish propagate.
    pub fn from_state(state: &mut GeneratedScfState) -> Result<Self> {
        Self::with_reference_limit(state, DEFAULT_POLISH_CYCLES).map(|(operator, _)| operator)
    }

    fn with_reference_limit(
        state: &mut GeneratedScfState,
        max_cycles: usize,
    ) -> Result<(Self, usize)> {
        let electronic = &state.electronic_state;
        let missing = |what: &str| {
            GxtbError::InvalidInput(format!(
                "the magnon operator needs a converged open-shell reference: missing {what}"
            ))
        };
        // A RESTRICTED (closed-shell) reference carries no spin blocks: its
        // transverse response is the TRIPLET spin-flip response about
        // `P^α = P^β = P/2`, the same reading `spin::collinear` takes for
        // `χ_spin` on a singlet — and rotational invariance makes the two
        // equal (`the_closed_shell_transverse_response_equals_the_collinear_one_by_rotational_invariance`).
        let (alpha_density, beta_density) =
            match (&electronic.alpha_density, &electronic.beta_density) {
                (Some(alpha), Some(beta)) => {
                    electronic
                        .alpha_fock
                        .as_ref()
                        .ok_or_else(|| missing("the alpha Fock"))?;
                    (alpha.clone(), beta.clone())
                }
                _ => {
                    let total = electronic
                        .density
                        .as_ref()
                        .ok_or_else(|| missing("a converged density (restricted or per spin)"))?;
                    electronic
                        .fock
                        .as_ref()
                        .ok_or_else(|| missing("the converged Fock"))?;
                    (total.scaled(0.5), total.scaled(0.5))
                }
            };
        let overlap = state.scc_potential.overlap.clone();
        let n_alpha = integer_spin_occupation_count(&alpha_density, &overlap, "alpha")?;
        let n_beta = if electronic.alpha_density.is_some() && electronic.beta_density.is_some() {
            integer_spin_occupation_count(&beta_density, &overlap, "beta")?
        } else {
            n_alpha
        };

        // Polish the reference to a genuine fixed point.
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let h_core = extract_core_hamiltonian(state, route)?;
        let options = ScfOptions {
            energy_tolerance: Self::REFERENCE_TOLERANCE,
            density_tolerance: Self::REFERENCE_TOLERANCE,
            residual_tolerance: Self::REFERENCE_TOLERANCE * 1.0e2,
            diis_size: 1,
            level_shift: 0.0,
            max_cycles,
            verbose: false,
            ..ScfOptions::default()
        };
        let input = NoncollinearScfInput {
            h_core,
            overlap: overlap.clone(),
            occupation: SpinorOccupation::FixedSz {
                alpha_electrons: n_alpha,
                beta_electrons: n_beta,
            },
            initial: SpinBlockDensity::from_collinear(&alpha_density, &beta_density)?,
            route,
        };
        let polished = run_noncollinear_scf(&input, &mut state.scc_potential, &options)?;
        let stationarity_residual = polished
            .history
            .last()
            .map_or(f64::INFINITY, |cycle| cycle.residual_rms);

        let operator = Self::from_collinear_channels(
            &state.scc_potential,
            [
                (&polished.fock.aa.re, &polished.density.aa.re, n_alpha),
                (&polished.fock.bb.re, &polished.density.bb.re, n_beta),
            ],
            stationarity_residual,
            polished.converged,
        )?;
        Ok((operator, polished.cycles))
    }

    /// Keep the same reference as the longitudinal and orbital response
    /// channels of the indirect nuclear coupling.
    pub(crate) fn from_converged_uhf(state: &GeneratedScfState) -> Result<Self> {
        let electronic = &state.electronic_state;
        let (Some(scf), Some(n_alpha), Some(n_beta)) = (
            &state.unrestricted_scf,
            electronic.alpha_electron_count,
            electronic.beta_electron_count,
        ) else {
            return Err(GxtbError::InvalidInput(
                "transverse nuclear response requires a converged UHF state with spin populations"
                    .to_string(),
            ));
        };
        let overlap = &state.scc_potential.overlap;
        let actual_alpha = integer_spin_occupation_count(&scf.alpha_density, overlap, "alpha")?;
        let actual_beta = integer_spin_occupation_count(&scf.beta_density, overlap, "beta")?;
        if (actual_alpha, actual_beta) != (n_alpha, n_beta) {
            return Err(GxtbError::InvalidInput(
                "transverse nuclear response: the density occupations disagree with the reference spin populations".into(),
            ));
        }
        let residual = scf
            .history
            .last()
            .map_or(f64::INFINITY, |cycle| cycle.residual_rms);
        Self::from_collinear_channels(
            &state.scc_potential,
            [
                (&scf.alpha_fock, &scf.alpha_density, n_alpha),
                (&scf.beta_fock, &scf.beta_density, n_beta),
            ],
            residual,
            scf.converged,
        )
    }

    fn from_collinear_channels(
        potential: &GeneratedSccPotential,
        [
            (alpha_fock, alpha_density, n_alpha),
            (beta_fock, beta_density, n_beta),
        ]: [(&Matrix, &Matrix, usize); 2],
        stationarity_residual: f64,
        reference_converged: bool,
    ) -> Result<Self> {
        let overlap = potential.overlap.clone();
        let alpha_eigen = generalized_symmetric_eigen(alpha_fock, &overlap)?;
        let beta_eigen = generalized_symmetric_eigen(beta_fock, &overlap)?;
        let norb = overlap.nrows();
        let mut g = Matrix::zeros(norb, norb);
        for m in 0..norb {
            let f_beta = if m < n_beta { 1.0 } else { 0.0 };
            for n in 0..norb {
                let f_alpha = if n < n_alpha { 1.0 } else { 0.0 };
                g[(m, n)] = f_alpha - f_beta;
            }
        }
        let mut total = alpha_density.clone();
        total.add_assign(beta_density)?;
        let shell_charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &overlap,
            &potential.ao_shell,
        )?;
        // The AUFBAU magnetization density of the SAME coefficients — this is
        // what `U_rot` generates exactly (theory 15.47).
        let mut magnetization_density =
            crate::scf::spin_density_from_orbitals(&alpha_eigen.vectors, n_alpha)?;
        magnetization_density.add_scaled_assign(
            &crate::scf::spin_density_from_orbitals(&beta_eigen.vectors, n_beta)?,
            -1.0,
        )?;
        Ok(Self {
            c_alpha: alpha_eigen.vectors,
            c_beta: beta_eigen.vectors,
            eps_alpha: alpha_eigen.values,
            eps_beta: beta_eigen.values,
            g,
            overlap,
            shell_charges,
            ao_shell: potential.ao_shell.clone(),
            shell_count: potential.reference_shell_populations.len(),
            magnetization_density,
            stationarity_residual,
            reference_converged,
            zeeman_gap: 0.0,
        })
    }

    /// Number of amplitude pairs with `g ≠ 0`.
    pub fn active_pairs(&self) -> usize {
        self.g.data().iter().filter(|v| **v != 0.0).count()
    }

    /// `δP^{βα}(U) = C_β (g∘U) C_α†` (theory 15.44).
    pub fn transition_density(&self, amplitudes: &Matrix) -> Result<Matrix> {
        let norb = self.g.nrows();
        if amplitudes.nrows() != norb || amplitudes.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: "magnon amplitudes".to_string(),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", amplitudes.nrows(), amplitudes.ncols()),
            });
        }
        let mut weighted = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                weighted[(m, n)] = self.g[(m, n)] * amplitudes[(m, n)];
            }
        }
        self.c_beta.mul(&weighted)?.mul(&self.c_alpha.transpose())
    }

    /// The spin-flip density perturbation as a spinor density whose ONLY
    /// non-zero blocks are transverse (`δP^{αα} = δP^{ββ} = 0`, theory 15.44).
    fn transverse_density(&self, b: &Matrix, imaginary: bool) -> SpinBlockDensity {
        let norb = b.nrows();
        let (ba, ab) = if imaginary {
            (
                ComplexBlock {
                    re: Matrix::zeros(norb, norb),
                    im: b.clone(),
                },
                // (i B)† = −i Bᵀ
                ComplexBlock {
                    re: Matrix::zeros(norb, norb),
                    im: b.transpose().scaled(-1.0),
                },
            )
        } else {
            (
                ComplexBlock::real(b.clone()),
                ComplexBlock::real(b.transpose()),
            )
        };
        SpinBlockDensity {
            aa: ComplexBlock::zeros(norb),
            ab,
            ba,
            bb: ComplexBlock::zeros(norb),
        }
    }

    /// The AO spin-flip Fock response `δF^{βα} = K^{NC}[δP^{βα}] + δF_spin^{βα}`.
    ///
    /// Both legs come from the gated non-collinear routines; the charge legs
    /// are not skipped by hand but VANISH because the density handed to them
    /// has `δn = 0` and `δm_z = 0` (theory 15.44) — which is also why passing
    /// the ground-state `shell_charges` is exact rather than an approximation.
    ///
    /// # Errors
    ///
    /// Anything the exchange or spin routines return.
    pub fn fock_response(
        &self,
        potential: &GeneratedSccPotential,
        b: &Matrix,
        imaginary: bool,
    ) -> Result<(Matrix, Matrix)> {
        let density = self.transverse_density(b, imaginary);
        let norb = b.nrows();
        let mut re = Matrix::zeros(norb, norb);
        let mut im = Matrix::zeros(norb, norb);
        if let Some(exchange) = noncollinear_exchange(
            potential,
            &self.shell_charges,
            &density,
            ExchangePairing::ChainTrace,
        )? {
            re.add_assign(&exchange.fock.ba.re)?;
            im.add_assign(&exchange.fock.ba.im)?;
        }
        if let Some(spin) = noncollinear_spin_energy_and_fock(potential, &density)? {
            re.add_assign(&spin.fock.ba.re)?;
            im.add_assign(&spin.fock.ba.im)?;
        }
        Ok((re, im))
    }

    /// `(D + K̃)[U]`, masked to the `g ≠ 0` pairs (theory 15.46).
    ///
    /// # Errors
    ///
    /// Shape mismatches; anything the kernel legs return.
    pub fn apply(&self, potential: &GeneratedSccPotential, amplitudes: &Matrix) -> Result<Matrix> {
        let b = self.transition_density(amplitudes)?;
        let (df_re, _df_im) = self.fock_response(potential, &b, false)?;
        let projected = self.c_beta.transpose().mul(&df_re)?.mul(&self.c_alpha)?;
        Ok(self.combine_static_legs(amplitudes, &projected))
    }

    fn combine_static_legs(&self, amplitudes: &Matrix, kernel: &Matrix) -> Matrix {
        let norb = self.g.nrows();
        let mut out = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if self.g[(m, n)] == 0.0 {
                    continue;
                }
                let amplitude = amplitudes[(m, n)];
                let unshifted = (self.eps_beta[m] - self.eps_alpha[n]) * amplitude + kernel[(m, n)];
                // The kernel and the orbital gap can cancel on the uniform
                // rotation. Add the Zeeman lift after that cancellation.
                out[(m, n)] = self.zeeman_gap.mul_add(amplitude, unshifted);
            }
        }
        out
    }

    /// The DIAGONAL leg `D∘U` alone (Zeeman gap included), masked — reported
    /// separately so the Goldstone gate can show that the cancellation is
    /// between two LARGE terms rather than between two zeros.
    pub fn apply_diagonal(&self, amplitudes: &Matrix) -> Matrix {
        let norb = self.g.nrows();
        let mut out = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if self.g[(m, n)] == 0.0 {
                    continue;
                }
                out[(m, n)] =
                    (self.eps_beta[m] - self.eps_alpha[n] + self.zeeman_gap) * amplitudes[(m, n)];
            }
        }
        out
    }

    /// `⟨X, (D + K̃)Y⟩_g − ⟨(D + K̃)X, Y⟩_g` against the scale
    /// `|⟨X, (D + K̃)Y⟩_g|` — the SELF-ADJOINTNESS of the operator in the
    /// signed-occupation metric (theory 15.46; the `LinearKernel` conformance
    /// property of design §2.2), measured on two arbitrary amplitudes.
    ///
    /// # Errors
    ///
    /// Anything [`Self::apply`] returns.
    pub fn self_adjointness_residual(
        &self,
        potential: &GeneratedSccPotential,
        x: &Matrix,
        y: &Matrix,
    ) -> Result<(f64, f64)> {
        let ay = self.apply(potential, y)?;
        let ax = self.apply(potential, x)?;
        let left = self.metric(x, &ay);
        let right = self.metric(&ax, y);
        Ok(((left - right).abs(), left.abs()))
    }

    /// `⟨X, (D + K̃)X⟩_g / ⟨X, X⟩_g` — the Rayleigh quotient in the signed
    /// metric, POSITIVE on the complement of the Goldstone mode for a stable
    /// reference (theory 15.46: `g Δε > 0` pairwise plus a positive kernel
    /// Hessian on a minimum).
    ///
    /// # Errors
    ///
    /// Anything [`Self::apply`] returns; a zero-norm `x` is
    /// [`GxtbError::InvalidInput`].
    pub fn rayleigh_quotient(&self, potential: &GeneratedSccPotential, x: &Matrix) -> Result<f64> {
        let norm = self.metric(x, x);
        if !(norm > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the Rayleigh quotient needs an amplitude with positive signed norm, got {norm}"
            )));
        }
        let ax = self.apply(potential, x)?;
        Ok(self.metric(x, &ax) / norm)
    }

    /// The magnetization below which the reference is treated as UNPOLARIZED
    /// for the Goldstone-mode rank decision, `max |P_α − P_β|`.
    ///
    /// A uniform rotation moves the density by `P_α − P_β` (theory 15.47), so
    /// that difference IS the weight of the Goldstone mode. On a restricted
    /// reference it is exactly zero, but `U_rot = (C_β† S C_α)|_{g≠0}` is then
    /// the masked off-diagonal of an overlap and comes out at round-off
    /// (measured `4.65e-16` on water), with a signed norm near `1e-32`.
    /// Deflating against THAT divides round-off by round-off: it was the
    /// dominant defect behind the singlet `χ⁺⁻` missing `χ_spin` by 5.5e-1
    /// (and by 2.7e2 once the iteration itself was repaired). `√ε` is the
    /// standard numerical-rank cut for a vector built from `O(1)` overlaps: a
    /// genuine Goldstone mode has `max |P_α − P_β| = O(1)` (1.0 on the water
    /// cation).
    pub const GOLDSTONE_MAGNETIZATION_FLOOR: f64 = 1.0e-8;

    /// The Goldstone null vector `U_rot` when the reference carries a
    /// magnetization, `None` when it does not (see
    /// [`Self::GOLDSTONE_MAGNETIZATION_FLOOR`]).
    ///
    /// # Errors
    ///
    /// Shape mismatches.
    pub fn goldstone_mode(&self) -> Result<Option<Matrix>> {
        if !(self.magnetization_density.max_abs() > Self::GOLDSTONE_MAGNETIZATION_FLOOR) {
            return Ok(None);
        }
        Ok(Some(self.uniform_rotation_amplitude()?))
    }

    /// Remove the component along `U_rot`. The signed-occupation pairing
    /// fixes the gauge when its norm is resolved. A compensated rotation
    /// uses the Euclidean gauge, which also fixes the orientation of the
    /// local moments. An unpolarized reference has no rotation to remove.
    ///
    /// # Errors
    ///
    /// The amplitude shape differs from the spin-flip space.
    pub fn deflated(&self, x: &Matrix) -> Result<Matrix> {
        if (x.nrows(), x.ncols()) != (self.g.nrows(), self.g.ncols()) {
            return Err(GxtbError::DimensionMismatch {
                context: "magnon amplitudes".into(),
                expected: format!("{}x{}", self.g.nrows(), self.g.ncols()),
                actual: format!("{}x{}", x.nrows(), x.ncols()),
            });
        }
        let Some(null_vector) = self.goldstone_mode()? else {
            return Ok(x.clone());
        };
        GoldstoneProjection::new(self, &null_vector).representative(self, x)
    }

    /// The AO operator of a unit transverse field pattern `h_l` on the shells:
    /// `h^{βα}_{μν} = −½(h_{l(μ)} + h_{l(ν)}) S_μν` (theory 15.42 at `q = 0`),
    /// the SAME block a finite-field non-collinear SCF adds to `F^{βα}`.
    ///
    /// # Errors
    ///
    /// A pattern whose length is not the shell count; shape mismatches in
    /// the AO map.
    pub fn field_ao_operator(&self, pattern: &[f64]) -> Result<Matrix> {
        if pattern.len() != self.shell_count {
            return Err(GxtbError::InvalidInput(format!(
                "a transverse field pattern over {} shells was given for a system with {} shells",
                pattern.len(),
                self.shell_count
            )));
        }
        let norb = self.overlap.nrows();
        let negated: Vec<f64> = pattern.iter().map(|h| -h).collect();
        let mut ao = Matrix::zeros(norb, norb);
        add_shell_population_potential_to_ao(&mut ao, &self.overlap, &self.ao_shell, &negated)?;
        Ok(ao)
    }

    /// The RHS of an arbitrary REAL transverse field pattern, projected onto
    /// the amplitude basis and masked.
    ///
    /// # Errors
    ///
    /// As [`Self::field_ao_operator`].
    pub fn pattern_rhs(&self, pattern: &[f64]) -> Result<Matrix> {
        let ao = self.field_ao_operator(pattern)?;
        self.ao_rhs(&ao)
    }

    fn ao_rhs(&self, operator: &Matrix) -> Result<Matrix> {
        let mut projected = self.c_beta.transpose().mul(operator)?.mul(&self.c_alpha)?;
        let norb = self.g.nrows();
        for m in 0..norb {
            for n in 0..norb {
                if self.g[(m, n)] == 0.0 {
                    projected[(m, n)] = 0.0;
                }
            }
        }
        Ok(projected)
    }

    /// Static response to the symmetric AO blocks multiplying a transverse
    /// Pauli matrix. For a polarized reference, hold the integrated
    /// transverse spin fixed. With A = C_beta^T S C_alpha and occupation
    /// difference g, the constraint is (g .* A) · U = 0. Projecting the
    /// symmetric spin-flip Hessian onto this tangent space gives the
    /// constrained stationary response, including when the SCF root has a
    /// small nonzero commutator residual.
    pub(crate) fn fixed_direction_ao_responses(
        &self,
        potential: &GeneratedSccPotential,
        operators: &[&Matrix],
        config: &ResponseSolverConfig,
    ) -> Result<(Vec<Matrix>, ResponseReport)> {
        config.validate()?;
        let normal = match self.goldstone_mode()? {
            Some(rotation) => {
                // A nonzero local spin density with zero net spin has an
                // orientation mode tangent to the total-spin constraint.
                // An independent constraint on the local moments is needed.
                if self.metric(&rotation, &rotation).abs() < 0.5 {
                    return Err(GxtbError::NotImplemented {
                        feature: "full J for a broken-symmetry zero-net-spin state requires a \
                                  constraint on the orientation of its local moments"
                            .to_string(),
                        stage: "nuclear-moment perturbations and J coupling (design §9.2)"
                            .to_string(),
                    });
                }
                signed(self, &rotation)
            }
            None => Matrix::zeros(self.g.nrows(), self.g.ncols()),
        };
        let normal_norm = euclidean(&normal, &normal);
        let project = |matrix: &Matrix| -> Result<Matrix> {
            let mut out = matrix.clone();
            if normal_norm > 0.0 {
                out.add_scaled_assign(&normal, -euclidean(matrix, &normal) / normal_norm)?;
            }
            Ok(out)
        };
        let mut responses = Vec::with_capacity(operators.len());
        let mut report = ResponseReport::new();
        for (index, operator) in operators.iter().enumerate() {
            let rhs = project(&signed(self, &self.ao_rhs(operator)?.scaled(-1.0)))?;
            let (amplitudes, residual, iterations, converged) = projected_static_cg(
                &|x| Ok(signed(self, &self.apply(potential, x)?)),
                &rhs,
                &project,
                config.tolerance,
                config.max_iterations,
            )?;
            let perturbation = format!("transverse nuclear moment operator {index}");
            if !(residual <= config.accept_residual.min(config.divergence_factor)) {
                return Err(GxtbError::InvalidInput(format!(
                    "{perturbation}: projected CPSCF residual {residual:.3e} exceeds \
                     the acceptance threshold"
                )));
            }
            let warnings = if converged {
                Vec::new()
            } else {
                vec![format!(
                    "WARNING [cpscf] {perturbation}: projected residual {residual:.3e} \
                     after {iterations} operator applications"
                )]
            };
            report.absorb_summary(
                SolveSummary {
                    perturbation,
                    residual,
                    iterations,
                    converged,
                },
                &warnings,
            );
            let mut block = self.transition_density(&amplitudes)?;
            // The real (x) Pauli density is P^{βα} + P^{αβ}. The imaginary
            // (y) Pauli density has the same response by spin-axis symmetry.
            block.add_assign(&block.transpose())?;
            responses.push(block);
        }
        Ok((responses, report))
    }

    /// The UNIFORM-ROTATION amplitude `U_rot = (C_β† S C_α)|_{g≠0}`
    /// (theory 15.47).
    pub fn uniform_rotation_amplitude(&self) -> Result<Matrix> {
        let mut overlap_mo = self
            .c_beta
            .transpose()
            .mul(&self.overlap)?
            .mul(&self.c_alpha)?;
        let norb = self.g.nrows();
        for m in 0..norb {
            for n in 0..norb {
                if self.g[(m, n)] == 0.0 {
                    overlap_mo[(m, n)] = 0.0;
                }
            }
        }
        Ok(overlap_mo)
    }

    /// `max |(D + K̃)[U_rot]|` — the design §9.3 gate (iv) number, together with
    /// the two legs whose cancellation produces it and the amplitude scale.
    ///
    /// Returns `(residual, ‖D∘U_rot‖_max, ‖K̃[U_rot]‖_max, ‖U_rot‖_max)`.
    ///
    /// # Errors
    ///
    /// Anything [`Self::apply`] returns.
    pub fn goldstone_residual(
        &self,
        potential: &GeneratedSccPotential,
    ) -> Result<(f64, f64, f64, f64)> {
        let rotation = self.uniform_rotation_amplitude()?;
        let total = self.apply(potential, &rotation)?;
        let diagonal = self.apply_diagonal(&rotation);
        let kernel = total.sub(&diagonal)?;
        Ok((
            total.max_abs(),
            diagonal.max_abs(),
            kernel.max_abs(),
            rotation.max_abs(),
        ))
    }

    /// `max |(D + K̃)[iU] − i(D + K̃)[U]|` on the uniform-rotation amplitude —
    /// theory 15.15's `K^{NC}[iX] = iK^{NC}[X]`, MEASURED.
    ///
    /// The imaginary amplitude channel is what makes `χ⁺⁻` a complex response;
    /// asserting the two channels carry the same operator (rather than
    /// assuming it) is what licenses the real-matrix amplitude layout used
    /// throughout this module.
    ///
    /// # Errors
    ///
    /// Anything the kernel legs return.
    pub fn imaginary_channel_matches_real(
        &self,
        potential: &GeneratedSccPotential,
        amplitudes: &Matrix,
    ) -> Result<(f64, f64)> {
        let b = self.transition_density(amplitudes)?;
        let (real_re, real_im) = self.fock_response(potential, &b, false)?;
        let (imag_re, imag_im) = self.fock_response(potential, &b, true)?;
        // K[iX] = iK[X]  ⇔  Re K[iX] = 0  and  Im K[iX] = Re K[X].
        let drift = imag_re
            .max_abs()
            .max(imag_im.sub(&real_re)?.max_abs())
            .max(real_im.max_abs());
        Ok((drift, real_re.max_abs()))
    }

    /// `δm⁺_l = 2 pop_l(δP̃^{βα})` in the symmetric dual (theory 15.26/15.45),
    /// as `(re, im)` per shell.
    ///
    /// # Errors
    ///
    /// Shape mismatches in the population map.
    pub fn transverse_magnetization(&self, b_re: &Matrix, b_im: &Matrix) -> Result<Vec<[f64; 2]>> {
        let re = symmetric_dual_shell_populations(
            b_re,
            &self.overlap,
            &self.ao_shell,
            self.shell_count,
        )?;
        let im = symmetric_dual_shell_populations(
            b_im,
            &self.overlap,
            &self.ao_shell,
            self.shell_count,
        )?;
        Ok((0..self.shell_count)
            .map(|shell| [2.0 * re[shell], 2.0 * im[shell]])
            .collect())
    }

    /// The RHS of a unit shell-resolved transverse field on shell `l`:
    /// `h^{βα}_{μν} = −½(δ_{l(μ),l} + δ_{l(ν),l}) S_μν` (theory 15.42 at
    /// `q = 0`), projected onto the amplitude basis and masked.
    ///
    /// # Errors
    ///
    /// Shape mismatches in the AO map.
    pub fn field_rhs(&self, shell: usize) -> Result<Matrix> {
        if shell >= self.shell_count {
            return Err(GxtbError::InvalidInput(format!(
                "transverse field on shell {shell}, but the system has {} shells",
                self.shell_count
            )));
        }
        let mut pattern = vec![0.0; self.shell_count];
        pattern[shell] = 1.0;
        self.pattern_rhs(&pattern)
    }

    /// `⟨X, Y⟩_g = Σ_{mn} g_{mn} X_{mn} Y_{mn}` (CONV-METRIC on the spin-flip
    /// pair, theory 15.46).
    pub fn metric(&self, left: &Matrix, right: &Matrix) -> f64 {
        let norb = self.g.nrows();
        let mut sum = 0.0;
        for m in 0..norb {
            for n in 0..norb {
                sum += self.g[(m, n)] * left[(m, n)] * right[(m, n)];
            }
        }
        sum
    }
}

/// The transverse (magnon) susceptibility, shell × shell.
///
/// `[experimental]`: at `q = 0` the magnon operator is SINGULAR with null
/// vector `U_rot` (theory 15.48), so what is reported is the response of the
/// subspace ORTHOGONAL to the Goldstone mode; the divergent component is named
/// in [`Self::goldstone_note`] rather than regularized away.
#[derive(Clone, Debug, PartialEq)]
pub struct MagnonSusceptibility {
    /// The magnon wavevector this was computed at.
    pub q: [f64; 3],
    /// `χ⁺⁻_{ll'}` real part, shell × shell.
    pub re: Matrix,
    /// `χ⁺⁻_{ll'}` imaginary part — **identically zero on this route, as a
    /// STRUCTURAL fact rather than a measurement.** At `q = 0` the reference is
    /// real and `deflated_cg` returns real amplitudes, so the transition
    /// density has no imaginary part and `transverse_magnetization` is handed
    /// an explicit zero matrix for it.
    ///
    /// The field is kept, rather than dropped, for two reasons: `χ⁺⁻` is a
    /// complex object in the theory and the shape should say so, and
    /// [`Self::hermiticity_residual`] re-arms on it automatically the moment a
    /// complex channel (a `q ≠ 0` spiral, or a genuinely non-collinear
    /// reference) writes into it. Until then, do not read a passing
    /// Hermiticity gate as evidence about an imaginary channel — there is
    /// none to be evidence about.
    pub im: Matrix,
    /// `max |χ_{ll'} − conj(χ_{l'l})|` — ASSERTED by the caller, never
    /// symmetrized (theory §15.7).
    ///
    /// **What it actually measures today**: the symmetry of the REAL part.
    /// The imaginary term `|im[a,b] + im[b,a]|` in the maximum is structurally
    /// `0 + 0` (see [`Self::im`]), so it contributes nothing and cannot fail.
    /// That is stated here rather than left for a reader to discover, because
    /// a residual named for the full complex object invites being read as one.
    pub hermiticity_residual: f64,
    /// `max |(D + K̃)[U_rot]|` measured on the same operator: the gate that
    /// says the kernel is the covariant one.
    pub goldstone_residual: f64,
    /// What the deflation removed, in words.
    pub goldstone_note: String,
    /// Largest relative solver residual over the shell solves.
    pub solver_residual: f64,
    /// Operator applications spent.
    pub iterations: usize,
    /// Whether the reference polish converged.
    pub reference_converged: bool,
    /// Final RMS stationarity residual of the reference polish.
    pub reference_residual: f64,
    /// Cycles spent on the reference polish.
    pub reference_cycles: usize,
    /// Whether every transverse response solve converged.
    pub response_converged: bool,
    /// Whether the reference polish and every response solve converged.
    pub converged: bool,
    /// design §2.2 warnings, verbatim.
    pub warnings: Vec<String>,
    /// Where the numbers came from.
    pub provenance: Provenance,
    /// Which atom each shell belongs to, so a caller can contract to atoms
    /// without re-deriving the map.
    pub shell_atoms: Vec<usize>,
    /// The uniform longitudinal Zeeman gap the operator carried (Hartree);
    /// `0.0` is the physical singular `q = 0` operator, deflated.
    pub zeeman_gap: f64,
}

impl MagnonSusceptibility {
    /// Largest absolute entry — the non-vacuity handle.
    pub fn max_abs(&self) -> f64 {
        self.re.max_abs().max(self.im.max_abs())
    }

    /// `max_l |Σ_{l'} χ⁺⁻_{ll'}|` over the real and imaginary parts — the
    /// SUM RULE (design §9.3 gate, the transverse analogue of §9.1 gate (b)).
    ///
    /// A UNIFORM transverse field is a rigid rotation of the collinear
    /// moment: its right-hand side is `±𝔬|_{g≠0} = ±U_rot` EXACTLY (theory
    /// 15.47; the sign is the shell-potential map's convention, measured `+`
    /// in `the_transverse_response_obeys_the_uniform_field_sum_rule`), the
    /// Goldstone vector the deflation removes. So the deflated response to
    /// `Σ_{l'} h_{l'} = 1` vanishes identically — and it vanishes for a
    /// closed shell too, where `U_rot = 0` and the uniform field has no
    /// occupied–virtual block at all. A non-zero residual means a kernel leg
    /// broke the rotational invariance the whole construction rests on.
    pub fn sum_rule_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for row in 0..self.re.nrows() {
            let mut re = 0.0;
            let mut im = 0.0;
            for col in 0..self.re.ncols() {
                re += self.re[(row, col)];
                im += self.im[(row, col)];
            }
            worst = worst.max(re.abs()).max(im.abs());
        }
        worst
    }

    /// The atom-resolved contraction `χ⁺⁻(A,A') = Σ_{l∈A, l'∈A'} χ⁺⁻_{ll'}` of
    /// the REAL part (the imaginary part is structurally zero on the
    /// molecular route, see [`Self::im`]).
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] when the shell→atom map references an atom
    /// beyond `atoms`.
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
                out[(probe_atom, source_atom)] += self.re[(probe, source)];
            }
        }
        Ok(out)
    }
}

/// Caller-visible controls of [`magnon_susceptibility_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagnonOptions {
    /// A uniform longitudinal Zeeman gap `h_z` (Hartree) on the operator
    /// ([`MagnonOperator::zeeman_gap`]). `0.0` — the production value — is the
    /// physical operator, singular at `q = 0` and DEFLATED against the
    /// Goldstone mode; a positive gap lifts that mode and is what the
    /// finite-field oracle compares against.
    pub zeeman_gap: f64,
    /// Relative residual the deflated CG stops at (design §2.2: 1e-10).
    pub tolerance: f64,
}

impl Default for MagnonOptions {
    fn default() -> Self {
        Self {
            zeeman_gap: 0.0,
            tolerance: 1.0e-10,
        }
    }
}

impl MagnonOptions {
    /// Reject a non-finite or negative gap or a non-positive tolerance.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`].
    pub fn validate(&self) -> Result<()> {
        if !self.zeeman_gap.is_finite() || self.zeeman_gap < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "the magnon Zeeman gap must be finite and non-negative, got {}",
                self.zeeman_gap
            )));
        }
        if !self.tolerance.is_finite() || !(self.tolerance > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the magnon solver tolerance must be finite and positive, got {}",
                self.tolerance
            )));
        }
        Ok(())
    }
}

/// `Σ_{mn} X_{mn} Y_{mn}` — the EUCLIDEAN pairing of two amplitude matrices.
fn euclidean(left: &Matrix, right: &Matrix) -> f64 {
    let mut sum = 0.0;
    for (a, b) in left.data().iter().zip(right.data().iter()) {
        sum += a * b;
    }
    sum
}

/// `g∘X` (zero outside the active pairs, where `g` is zero).
fn signed(operator: &MagnonOperator, x: &Matrix) -> Matrix {
    let norb = operator.g.nrows();
    let mut out = Matrix::zeros(norb, norb);
    for m in 0..norb {
        for n in 0..norb {
            out[(m, n)] = operator.g[(m, n)] * x[(m, n)];
        }
    }
    out
}

struct GoldstoneProjection<'a> {
    direction: &'a Matrix,
    euclidean_norm: f64,
    signed_norm: Option<f64>,
}

impl<'a> GoldstoneProjection<'a> {
    fn new(operator: &MagnonOperator, direction: &'a Matrix) -> Self {
        let euclidean_norm = euclidean(direction, direction);
        let signed_norm = operator.metric(direction, direction);
        // Scale the cancellation test by the sum of the absolute terms in
        // the signed norm (|g| = 1 on the rotation's active pairs).
        let resolved = signed_norm.abs() > f64::EPSILON.sqrt() * euclidean_norm;
        Self {
            direction,
            euclidean_norm,
            signed_norm: resolved.then_some(signed_norm),
        }
    }

    fn euclidean(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        if self.euclidean_norm > 0.0 {
            let coefficient = euclidean(self.direction, x) / self.euclidean_norm;
            out.add_scaled_assign(self.direction, -coefficient)?;
        }
        Ok(out)
    }

    fn representative(&self, operator: &MagnonOperator, x: &Matrix) -> Result<Matrix> {
        let Some(norm) = self.signed_norm else {
            return self.euclidean(x);
        };
        let mut out = x.clone();
        let coefficient = operator.metric(self.direction, x) / norm;
        out.add_scaled_assign(self.direction, -coefficient)?;
        Ok(out)
    }
}

/// Conjugate gradients for `(D + K̃) U = b`, DEFLATED against the Goldstone
/// mode.
///
/// # Why the iteration runs on `g∘(D + K̃)` in the EUCLIDEAN product
///
/// The operator is self-adjoint in the signed metric `⟨,⟩_g` (theory 15.46:
/// `⟨X, K̃Y⟩_g = Tr[δP(X)† K[δP(Y)]]`, symmetric because `K` is the Hessian of
/// (15.13)+(15.27)). But `⟨,⟩_g` is INDEFINITE — `g = +1` on the (β virtual,
/// α occupied) pairs and `−1` on the (β occupied, α virtual) ones — and
/// conjugate gradients needs a POSITIVE-definite product, for its minimization
/// property and for its stopping test. Until this routine ran CG in
/// `⟨,⟩_g` and stopped on `√|⟨r,r⟩_g| / √|⟨b,b⟩_g|`, a ratio of two
/// CANCELLATIONS. On a closed shell the reference polish gives `C_α = C_β`
/// and the field operator is symmetric, so every right-hand side has
/// `b_{ai} = b_{ia}` and `⟨b,b⟩_g = Σ b_ai² − Σ b_ia² = 0` identically: the test
/// compared round-off with round-off. Measured symptom: the singlet `χ⁺⁻` of
/// water missed the collinear triplet `χ_spin` by 5.5e-1 on a scale of 4.2
/// and broke the molecule's own H ↔ H symmetry (diagonal −2.438 vs −2.296),
/// while reporting convergence.
///
/// The system is solved instead in its symmetric form
/// `B U := g∘(D + K̃)[U] = g∘b`. `B` is symmetric in the Euclidean product
/// (`⟨X, BY⟩₂ = ⟨X, (D + K̃)Y⟩_g`), positive on the complement of `U_rot` for a
/// stable reference (`g Δε > 0` pairwise plus a positive kernel Hessian — a
/// non-positive curvature stops the iteration and reports `converged = false`),
/// and `‖g∘r‖₂ = ‖r‖₂` because `|g| = 1` on the active pairs, so the stopping
/// test is on a genuine norm.
///
/// # Goldstone deflation
///
/// The symmetric operator B has null vector u. For finite net spin,
/// ⟨u, G u⟩ is resolvable, and the signed-occupation representative
/// fixes the integrated transverse spin. At compensation that constraint
/// has zero overlap with the orientation mode. Project both G b and the
/// solution with Q = I - u uᵀ / (uᵀu) instead. This fixes the local moment
/// orientation, and Q B Q with forcing Q G b gives the regular static
/// response in that gauge. It remains well defined when uᵀG u vanishes.
///
/// Returns the solution with the relative residual in the projected
/// equation, the number of operator applications and the convergence flag.
fn deflated_cg(
    operator: &MagnonOperator,
    apply: &impl Fn(&Matrix) -> Result<Matrix>,
    rhs: &Matrix,
    projection: &GoldstoneProjection<'_>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Matrix, f64, usize, bool)> {
    let signed_rhs = match projection.signed_norm {
        Some(_) => signed(operator, &projection.representative(operator, rhs)?),
        None => projection.euclidean(&signed(operator, rhs))?,
    };
    let (x, relative, applications, converged) = projected_static_cg(
        apply,
        &signed_rhs,
        &|x| projection.euclidean(x),
        tolerance,
        max_iterations,
    )?;
    Ok((
        projection.representative(operator, &x)?,
        relative,
        applications,
        converged,
    ))
}

fn projected_static_cg(
    apply: &impl Fn(&Matrix) -> Result<Matrix>,
    signed_rhs: &Matrix,
    project: &impl Fn(&Matrix) -> Result<Matrix>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Matrix, f64, usize, bool)> {
    let b_norm = euclidean(signed_rhs, signed_rhs).sqrt();
    let norb = signed_rhs.nrows();
    let mut x = Matrix::zeros(norb, norb);
    if !(b_norm > 0.0) {
        return Ok((x, 0.0, 0, true));
    }
    // The TRUE residual `g∘b − B x`, deflated: `‖·‖₂ = ‖b − (D + K̃)x‖₂`.
    let true_residual = |x: &Matrix| -> Result<Matrix> {
        let mut r = signed_rhs.clone();
        r.add_scaled_assign(&apply(x)?, -1.0)?;
        project(&r)
    };
    let mut applications = 0usize;
    // A restart re-seeds the recurrence from the true residual, so a
    // recurrence that has drifted from it by round-off cannot report a
    // convergence the solution does not have.
    for _restart in 0..4 {
        let mut r = true_residual(&x)?;
        applications += 1;
        let mut rr = euclidean(&r, &r);
        if rr.sqrt() <= tolerance * b_norm || applications >= max_iterations {
            break;
        }
        let mut p = r.clone();
        while applications < max_iterations {
            let ap = project(&apply(&p)?)?;
            applications += 1;
            let curvature = euclidean(&p, &ap);
            if !(curvature > 0.0) || !curvature.is_finite() {
                break;
            }
            let alpha = rr / curvature;
            x.add_scaled_assign(&p, alpha)?;
            r.add_scaled_assign(&ap, -alpha)?;
            let rr_next = euclidean(&r, &r);
            if !rr_next.is_finite() || rr_next.sqrt() <= tolerance * b_norm {
                break;
            }
            let beta = rr_next / rr;
            let mut next_p = r.clone();
            next_p.add_scaled_assign(&p, beta)?;
            p = next_p;
            rr = rr_next;
        }
    }
    let final_residual = true_residual(&x)?;
    applications += 1;
    let relative = euclidean(&final_residual, &final_residual).sqrt() / b_norm;
    Ok((x, relative, applications, relative <= tolerance))
}

/// The magnon susceptibility `χ⁺⁻(q)` as a shell × shell HERMITIAN matrix
/// (theory §15.7, design §9.3).
///
/// Definition used, so the numbers are attributable: column `l'` is the
/// transverse magnetization response `δm⁺_l` to a UNIT shell-resolved
/// transverse field on shell `l'` (theory 15.41's pattern with `h = e_{l'}`),
/// i.e. `δm⁺_l = Σ_{l'} χ⁺⁻_{ll'} h_{l'}` read off directly rather than
/// assembled from a 2n+1 bilinear — the two agree, but the direct route can be
/// checked against its own definition.
///
/// # Errors
///
/// * a MOLECULAR state with `q ≠ 0` — [`GxtbError::InvalidInput`]: a molecule
///   has no Bloch wavevector, so the request is malformed rather than
///   deferred;
/// * a PERIODIC state — a typed, stage-named [`GxtbError::NotImplemented`]:
///   the finite-`q` spin-flip stack needs the spinor band structure of the commensurate lab-frame spin spiral
///   and, for the rotating frame, design §12 (the primitive-cell Fock);
/// * anything [`MagnonOperator::from_state`] refuses.
pub fn magnon_susceptibility(
    state: &mut GeneratedScfState,
    perturbation: MagnonPerturbation,
) -> Result<MagnonSusceptibility> {
    magnon_susceptibility_with_options(state, perturbation, &MagnonOptions::default())
}

/// [`magnon_susceptibility`] with explicit controls: the Zeeman gap the
/// operator carries and the solver tolerance ([`MagnonOptions`]).
///
/// # Errors
///
/// As [`magnon_susceptibility`], plus [`GxtbError::InvalidInput`] for an
/// invalid [`MagnonOptions`].
pub fn magnon_susceptibility_with_options(
    state: &mut GeneratedScfState,
    perturbation: MagnonPerturbation,
    options: &MagnonOptions,
) -> Result<MagnonSusceptibility> {
    magnon_susceptibility_with_limits(state, perturbation, options, None, None)
}

fn static_null_vector(operator: &MagnonOperator) -> Result<Matrix> {
    if operator.zeeman_gap == 0.0 {
        if let Some(mode) = operator.goldstone_mode()? {
            return Ok(mode);
        }
    }
    Ok(Matrix::zeros(operator.g.nrows(), operator.g.ncols()))
}

const DEFAULT_POLISH_CYCLES: usize = 500;

/// Solve with optional independent caps on reference SCF cycles and the
/// Krylov iterations per response column. The final residual evaluation
/// can add one operator application per column.
pub fn magnon_susceptibility_with_limits(
    state: &mut GeneratedScfState,
    perturbation: MagnonPerturbation,
    options: &MagnonOptions,
    polish_max_cycles: Option<usize>,
    response_max_iterations: Option<usize>,
) -> Result<MagnonSusceptibility> {
    options.validate()?;
    if polish_max_cycles == Some(0) || response_max_iterations == Some(0) {
        return Err(GxtbError::InvalidInput(
            "magnon reference and response iteration limits must be positive".into(),
        ));
    }
    if state.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the magnon susceptibility of a PERIODIC state. The molecular / Gamma spin \
                      flip operator D + K_tilde and its Goldstone gate ARE implemented here \
                      (spin::magnon::MagnonOperator); the finite-q stack needs the spinor band \
                      structure (the commensurate lab-frame spin spiral) and, at arbitrary q_s, the primitive-cell spinor Fock of \
                      design §12 (the primitive-cell Fock)"
                .to_string(),
            stage: "noncollinear g-xTB (design §9.3 magnon DFPT, the commensurate lab-frame spin spiral/the rotating-frame spin spiral)".to_string(),
        });
    }
    if perturbation.q != [0.0; 3] {
        return Err(GxtbError::InvalidInput(format!(
            "a molecular state has no Bloch wavevector, so the magnon susceptibility is only \
             defined at q = 0; got q = {:?}",
            perturbation.q
        )));
    }
    let shell_atoms = state.shell_atoms.clone();
    let (mut operator, reference_cycles) = MagnonOperator::with_reference_limit(
        state,
        polish_max_cycles.unwrap_or(DEFAULT_POLISH_CYCLES),
    )?;
    let potential = &state.scc_potential;
    // The Goldstone gate is a statement about the PHYSICAL operator (gap
    // zero); it is measured before the gap is applied, and the gapped solve
    // is not deflated — the gap lifts the null vector, so there is nothing
    // to deflate and deflating would remove a genuine response.
    let (goldstone_residual, _, _, _) = operator.goldstone_residual(potential)?;
    operator.zeeman_gap = options.zeeman_gap;
    // No deflation when the gap lifts the mode, or when the reference carries
    // no magnetization and the "mode" is round-off (`goldstone_mode`).
    let null_vector = static_null_vector(&operator)?;
    let projection = GoldstoneProjection::new(&operator, &null_vector);
    let shells = operator.shell_count;
    let mut re = Matrix::zeros(shells, shells);
    let im = Matrix::zeros(shells, shells);
    let mut solver_residual: f64 = 0.0;
    let mut iterations = 0usize;
    let mut response_converged = true;
    let response_limit =
        response_max_iterations.unwrap_or_else(|| 200 * operator.active_pairs().max(1));
    for column in 0..shells {
        let rhs = operator.field_rhs(column)?;
        let negated = rhs.scaled(-1.0);
        let (amplitudes, residual, applications, ok) = deflated_cg(
            &operator,
            &|x| Ok(signed(&operator, &operator.apply(potential, x)?)),
            &negated,
            &projection,
            options.tolerance,
            response_limit,
        )?;
        solver_residual = solver_residual.max(residual);
        iterations += applications;
        response_converged &= ok;
        let b = operator.transition_density(&amplitudes)?;
        let zeros = Matrix::zeros(b.nrows(), b.ncols());
        let magnetization = operator.transverse_magnetization(&b, &zeros)?;
        for (row, value) in magnetization.iter().enumerate() {
            re[(row, column)] = value[0];
        }
    }
    let mut hermiticity_residual = 0.0_f64;
    for a in 0..shells {
        for b in 0..shells {
            hermiticity_residual = hermiticity_residual.max((re[(a, b)] - re[(b, a)]).abs());
            hermiticity_residual = hermiticity_residual.max((im[(a, b)] + im[(b, a)]).abs());
        }
    }
    let mut warnings = Vec::new();
    if !response_converged {
        warnings.push(format!(
            "WARNING [magnon] the transverse response CG returned a relative residual of {solver_residual:.3e} \
             (tolerance {:.1e}) after {iterations} operator applications",
            options.tolerance
        ));
    }
    if !operator.reference_converged {
        warnings.push(format!(
            "WARNING [magnon] the reference polish did not reach {:.1e} (stationarity residual \
             {:.3e}); the Goldstone identity is floored by it",
            MagnonOperator::REFERENCE_TOLERANCE,
            operator.stationarity_residual
        ));
    }
    let reference_converged = operator.reference_converged;
    let reference_residual = operator.stationarity_residual;
    let converged = reference_converged && response_converged;
    let (failed_residual, failed_iterations) =
        if !reference_converged && (response_converged || reference_residual >= solver_residual) {
            (reference_residual, reference_cycles)
        } else {
            (solver_residual, iterations)
        };
    let provenance = Provenance::from_convergence(converged, failed_residual, failed_iterations);
    let goldstone_note = if options.zeeman_gap > 0.0 {
        format!(
            "q = 0 with a uniform longitudinal Zeeman gap h_z = {:.3e} Eh on the operator: the \
             response is computed with the Zeeman term and all spin-flip amplitudes retained",
            options.zeeman_gap
        )
    } else if projection.euclidean_norm == 0.0 {
        "q = 0: the unpolarized reference has no spin-rotation mode to deflate.".to_string()
    } else if projection.signed_norm.is_some() {
        "q = 0: the magnon operator is singular along U_rot. The reported response is \
         orthogonal to U_rot in the signed-occupation metric and excludes the singular component."
            .to_string()
    } else {
        "q = 0: local spin densities carry a compensated rotation mode. The reported \
         response holds their orientation fixed in the Euclidean amplitude metric and excludes \
         the singular component."
            .to_string()
    };
    Ok(MagnonSusceptibility {
        q: perturbation.q,
        re,
        im,
        hermiticity_residual,
        goldstone_residual,
        goldstone_note,
        solver_residual,
        iterations,
        reference_converged,
        reference_residual,
        reference_cycles,
        response_converged,
        converged,
        warnings,
        provenance,
        shell_atoms,
        zeeman_gap: options.zeeman_gap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    #[test]
    fn zeeman_lift_preserves_the_pole_and_regular_transverse_components() {
        let coefficients = Matrix::from_vec(2, 2, vec![0.6, -0.8, 0.8, 0.6]).unwrap();
        let mut operator = MagnonOperator {
            c_alpha: coefficients.clone(),
            c_beta: coefficients,
            eps_alpha: vec![-0.25, 0.25],
            eps_beta: vec![-0.25, 0.25],
            g: Matrix::from_vec(2, 2, vec![1.0, 0.0, 1.0, 0.0]).unwrap(),
            overlap: Matrix::identity(2),
            shell_charges: vec![0.0; 2],
            ao_shell: vec![0, 1],
            shell_count: 2,
            magnetization_density: Matrix::from_vec(2, 2, vec![0.36, 0.48, 0.48, 0.64]).unwrap(),
            stationarity_residual: 0.0,
            reference_converged: true,
            zeeman_gap: 0.0,
        };
        let probe = Matrix::from_vec(2, 2, vec![1.0 / 3.0, 0.0, 0.0, 4.5]).unwrap();
        let rhs = operator.ao_rhs(&probe).unwrap();
        assert!((rhs[(0, 0)] - 3.0).abs() < 2.0e-15);
        assert!((rhs[(1, 0)] - 2.0).abs() < 2.0e-15);
        let mut max_pole = 0.0_f64;
        let mut max_regular = 0.0_f64;
        let mut max_residual = 0.0_f64;
        for cancelled_gap in [0.0, 1.0] {
            operator.eps_beta[0] = operator.eps_alpha[0] + cancelled_gap;
            for h in [
                0.0,
                2.0_f64.powi(-4),
                2.0_f64.powi(-20),
                2.0_f64.powi(-40),
                2.0_f64.powi(-60),
            ] {
                operator.zeeman_gap = h;
                let null = static_null_vector(&operator).unwrap();
                let projection = GoldstoneProjection::new(&operator, &null);
                assert_eq!(projection.signed_norm.is_some(), h == 0.0);
                let apply = |x: &Matrix| {
                    let mut kernel = Matrix::zeros(2, 2);
                    kernel[(0, 0)] = -cancelled_gap * x[(0, 0)];
                    Ok(signed(&operator, &operator.combine_static_legs(x, &kernel)))
                };
                let (x, residual, _, converged) =
                    deflated_cg(&operator, &apply, &rhs, &projection, 1.0e-12, 50).unwrap();
                assert!(converged && residual.is_finite());
                let pole = if h == 0.0 {
                    x[(0, 0)].abs()
                } else {
                    (h * x[(0, 0)] - 3.0).abs()
                };
                let regular = (x[(1, 0)] - 2.0 / (0.5 + h)).abs();
                let true_residual = if h == 0.0 {
                    ((0.5 + h) * x[(1, 0)] - rhs[(1, 0)]).abs() / rhs[(1, 0)].abs()
                } else {
                    (h * x[(0, 0)] - rhs[(0, 0)]).hypot((0.5 + h) * x[(1, 0)] - rhs[(1, 0)])
                        / rhs[(0, 0)].hypot(rhs[(1, 0)])
                };
                max_pole = max_pole.max(pole);
                max_regular = max_regular.max(regular);
                max_residual = max_residual.max(true_residual);
                assert!((residual - true_residual).abs() < 1.0e-13);
            }
        }
        assert!(max_pole < 2.0e-10 && max_regular < 2.0e-10 && max_residual < 1.0e-11);
        // Fusing h into the bare gap rounds it out before the cancellation.
        assert_eq!((1.0 + 2.0_f64.powi(-60)) - 1.0, 0.0);
        println!(
            "magnon pole {max_pole:.3e}, regular {max_regular:.3e}, true residual {max_residual:.3e}"
        );
    }

    fn water_cation_state() -> GeneratedScfState {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let molecule =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet");
        calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water cation SCF")
    }

    #[test]
    fn compensated_moments_use_the_regular_transverse_response() {
        use crate::molecule::Atom;
        use crate::spin::noncollinear::noncollinear_energy_and_focks;

        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 7.0],
                },
            ],
            0,
        )
        .unwrap();
        let mut state = calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .unwrap();
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let core = extract_core_hamiltonian(&mut state, route).unwrap();
        let overlap = &state.scc_potential.overlap;
        let mut alpha = Matrix::zeros(2, 2);
        let mut beta = Matrix::zeros(2, 2);
        alpha[(0, 0)] = overlap[(0, 0)].recip();
        beta[(1, 1)] = overlap[(1, 1)].recip();
        let seed = SpinBlockDensity::from_collinear(&alpha, &beta).unwrap();
        let mut focks =
            noncollinear_energy_and_focks(&mut state.scc_potential, &seed, route).unwrap().fock;
        focks.aa.re.add_assign(&core).unwrap();
        focks.bb.re.add_assign(&core).unwrap();
        state.electronic_state.alpha_density = Some(alpha);
        state.electronic_state.beta_density = Some(beta);
        state.electronic_state.alpha_fock = Some(focks.aa.re);
        state.electronic_state.beta_fock = Some(focks.bb.re);

        let operator = MagnonOperator::from_state(&mut state).unwrap();
        let mode = operator.goldstone_mode().unwrap().expect("local spin polarization");
        let signed_norm = operator.metric(&mode, &mode);
        assert!(operator.reference_converged);
        assert_eq!(operator.active_pairs(), 2);
        assert!(operator.magnetization_density.max_abs() > 0.8);
        assert!(signed_norm.abs() < 1.0e-12);
        let (null_residual, ..) = operator.goldstone_residual(&state.scc_potential).unwrap();
        assert!(null_residual < 1.0e-10);

        // The normalized perpendicular in the two-dimensional active space
        // yields an independent scalar inverse of the projected Hessian.
        let mut tangent = Matrix::zeros(2, 2);
        let length = mode[(0, 1)].hypot(mode[(1, 0)]);
        tangent[(0, 1)] = -mode[(1, 0)] / length;
        tangent[(1, 0)] = mode[(0, 1)] / length;
        let mut input = tangent.clone();
        input.add_scaled_assign(&mode, 0.5).unwrap();
        let actual = operator.deflated(&input).unwrap();
        assert!((actual[(0, 1)] - tangent[(0, 1)]).abs() < 4.0 * f64::EPSILON);
        assert!((actual[(1, 0)] - tangent[(1, 0)]).abs() < 4.0 * f64::EPSILON);

        // Force both an exact cancellation and a nonzero cancellation at
        // the round-off scale. The signed projection would be undefined
        // in the first case and amplify the input in the second.
        let mut near_mode = Matrix::zeros(2, 2);
        near_mode[(1, 0)] = 1.0;
        for imbalance in [0.0, 2.0 * f64::EPSILON] {
            near_mode[(0, 1)] = 1.0 + imbalance;
            let projection = GoldstoneProjection::new(&operator, &near_mode);
            assert!(projection.signed_norm.is_none());
            let projected = projection.representative(&operator, &tangent).unwrap();
            assert!(projected.max_abs() <= 1.0);
            assert!(euclidean(&near_mode, &projected).abs() < 4.0 * f64::EPSILON);
        }

        let curvature = operator.metric(
            &tangent,
            &operator.apply(&state.scc_potential, &tangent).unwrap(),
        );
        assert!(curvature > 1.0e-6);
        let mut drive = [0.0; 2];
        for (shell, value) in drive.iter_mut().enumerate() {
            let mut field = Matrix::zeros(2, 2);
            for row in 0..2 {
                for column in 0..2 {
                    let weight = f64::from(u8::from(row == shell) + u8::from(column == shell));
                    field[(row, column)] = -0.5 * weight * operator.overlap[(row, column)];
                }
            }
            let mut pattern = [0.0; 2];
            pattern[shell] = 1.0;
            let actual = operator.field_ao_operator(&pattern).unwrap();
            assert_eq!(actual, field);
            let rhs = operator.c_beta.transpose().mul(&field).unwrap().mul(&operator.c_alpha).unwrap();
            *value = -operator.metric(&tangent, &rhs);
        }
        let response = magnon_susceptibility(&mut state, MagnonPerturbation { q: [0.0; 3] }).unwrap();
        assert!(response.converged, "{:?}", response.warnings);
        assert!(response.goldstone_note.contains("compensated"));
        assert!(response.max_abs() > 1.0e-3);
        let mut max_error: f64 = 0.0;
        for row in 0..2 {
            for column in 0..2 {
                let expected = 2.0 * drive[row] * drive[column] / curvature;
                max_error = max_error.max((response.re[(row, column)] - expected).abs());
            }
        }
        assert!(max_error < 1.0e-8, "transverse response error {max_error:e}");
        assert!(response.hermiticity_residual < 1.0e-10);
        println!(
            "compensated H2: signed norm {signed_norm:.3e}, null residual {null_residual:.3e}, \
             curvature {curvature:.6e}, response residual {:.3e}, max tensor error {max_error:.3e}",
            response.solver_residual,
        );
    }

    /// design §9.3 GATE (iv), theory 15.48: THE GOLDSTONE IDENTITY.
    ///
    /// A uniform spin rotation costs nothing, so its amplitude must be an
    /// exact null vector of the magnon operator. This one number tests three
    /// separate modelling decisions at once (theory 15.48): that the
    /// transverse spin kernel uses the SAME `W` as the collinear term, that
    /// the exchange kernel is the covariant (15.15) INCLUDING its
    /// `(stage[X†])†` terms, and that no Frobenius pairing or dropped `Re`
    /// crept in.
    ///
    /// Measured on the doublet water cation — see the module docs for the
    /// table; the two legs are individually O(1) and cancel, which is what the
    /// non-vacuity asserts below protect.
    #[test]
    fn the_goldstone_identity_holds_for_the_uniform_rotation_amplitude() {
        let mut state = water_cation_state();
        let operator = MagnonOperator::from_state(&mut state).expect("magnon operator");
        let (residual, diagonal, kernel, amplitude) = operator
            .goldstone_residual(&state.scc_potential)
            .expect("Goldstone residual");
        let pairs = operator.active_pairs();
        println!(
            "Goldstone: |(D+K)U_rot| = {residual:.3e}; |D.U_rot| = {diagonal:.4e}, |K U_rot| = \
             {kernel:.4e}, |U_rot| = {amplitude:.4e}; {pairs} active pairs of {}",
            operator.g.data().len()
        );
        // NON-VACUITY, three ways. Without these the residual gate would pass
        // on: an operator that is identically zero, an amplitude that is
        // identically zero, or an empty active set.
        assert!(
            pairs > 0,
            "there are no spin-flip pairs with g != 0 — the Goldstone gate would be about an \
             empty operator"
        );
        assert!(
            amplitude > 1.0e-3,
            "U_rot is not resolvably nonzero ({amplitude:e})"
        );
        assert!(
            diagonal > 1.0e-3,
            "the DIAGONAL leg D∘U_rot is not resolvably nonzero ({diagonal:e}) — the identity \
             would then be 0 = 0"
        );
        assert!(
            kernel > 1.0e-3,
            "the KERNEL leg K[U_rot] is not resolvably nonzero ({kernel:e}) — an implementation \
             that returned a zero kernel would pass the residual below"
        );
        // Threshold: design §9.3 gate (iv), 1e-8.
        assert!(
            residual <= 1.0e-8,
            "the Goldstone identity (D+K)[U_rot] = 0 is violated ({residual:e}); the legs were \
             D {diagonal:e} and K {kernel:e}"
        );
    }

    /// Theory 15.47: the uniform-rotation amplitude generates exactly the
    /// magnetization density, `δP^{βα}(U_rot) = P_α − P_β`.
    ///
    /// This is the structural half of the Goldstone proof — if it fails, the
    /// residual above is testing a different vector than the one the identity
    /// is about.
    #[test]
    fn the_uniform_rotation_amplitude_generates_the_magnetization_density() {
        let mut state = water_cation_state();
        let operator = MagnonOperator::from_state(&mut state).expect("magnon operator");
        let rotation = operator.uniform_rotation_amplitude().expect("U_rot");
        let generated = operator
            .transition_density(&rotation)
            .expect("transition density");
        let scale = operator.magnetization_density.max_abs();
        let gap = generated
            .sub(&operator.magnetization_density)
            .expect("shape")
            .max_abs();
        println!("dP^ba(U_rot) vs P_a - P_b: {gap:.3e} (scale {scale:.4e})");
        assert!(
            scale > 1.0e-3,
            "the reference carries no magnetization ({scale:e}) — 15.47 would be 0 = 0"
        );
        // Threshold: 1e-10 absolute. The identity is exact in exact arithmetic
        // (`C C† = S⁻¹`), so anything above f64 rounding is a bug.
        assert!(
            gap <= 1.0e-10,
            "theory 15.47 fails: dP^ba(U_rot) is not P_a - P_b ({gap:e})"
        );
    }

    /// Theory 15.15: `K^{NC}[iX] = i K^{NC}[X]`, so the imaginary amplitude
    /// channel carries the SAME operator — the claim that licenses the
    /// real-matrix amplitude layout.
    #[test]
    fn the_imaginary_amplitude_channel_carries_the_same_operator() {
        let mut state = water_cation_state();
        let operator = MagnonOperator::from_state(&mut state).expect("magnon operator");
        let rotation = operator.uniform_rotation_amplitude().expect("U_rot");
        let (drift, scale) = operator
            .imaginary_channel_matches_real(&state.scc_potential, &rotation)
            .expect("channel comparison");
        println!("K[iX] vs iK[X]: drift {drift:.3e}, scale {scale:.4e}");
        assert!(
            scale > 1.0e-3,
            "the kernel response is not resolvably nonzero ({scale:e}) — the comparison would \
             pass on a zero kernel"
        );
        assert!(
            drift <= 1.0e-10,
            "K^NC[iX] != i K^NC[X] ({drift:e}) — the real amplitude layout is then not valid"
        );
    }

    /// The observable: `χ⁺⁻` is a shell × shell HERMITIAN matrix (the
    /// signature change theory §15.7 forces), the Goldstone mode is REPORTED
    /// rather than regularized away, and the solve carries design §2.2
    /// convergence reporting.
    #[test]
    fn the_magnon_susceptibility_is_a_hermitian_shell_matrix() {
        let mut state = water_cation_state();
        let susceptibility = magnon_susceptibility(&mut state, MagnonPerturbation { q: [0.0; 3] })
            .expect("chi+-(0)");
        println!(
            "chi+-: max |chi| = {:.4e}, Hermiticity {:.3e}, Goldstone {:.3e}, {} applications, \
             residual {:.3e}, converged {}",
            susceptibility.max_abs(),
            susceptibility.hermiticity_residual,
            susceptibility.goldstone_residual,
            susceptibility.iterations,
            susceptibility.solver_residual,
            susceptibility.converged
        );
        assert_eq!(susceptibility.re.nrows(), state.shell_count);
        assert_eq!(susceptibility.re.ncols(), state.shell_count);
        // NON-VACUITY: a `χ` of all zeros is Hermitian and would satisfy every
        // symmetry assertion below.
        assert!(
            susceptibility.max_abs() > 1.0e-3,
            "chi+- is not resolvably nonzero ({:e}) — the Hermiticity gate would be vacuous",
            susceptibility.max_abs()
        );
        assert!(
            susceptibility.converged,
            "the deflated CG did not converge: {:?}",
            susceptibility.warnings
        );
        assert!(susceptibility.iterations > 0);
        // Threshold: 1e-8 absolute. Theory §15.7: asserted Hermitian, NEVER
        // symmetrized.
        assert!(
            susceptibility.hermiticity_residual <= 1.0e-8,
            "chi+- is not Hermitian in (l, l') ({:e})",
            susceptibility.hermiticity_residual
        );
        assert!(
            susceptibility.goldstone_residual <= 1.0e-8,
            "the operator chi was built from fails its own Goldstone gate ({:e})",
            susceptibility.goldstone_residual
        );
        assert!(
            susceptibility.goldstone_note.contains("singular"),
            "the divergent uniform component must be NAMED: {}",
            susceptibility.goldstone_note
        );
        assert_eq!(susceptibility.provenance, Provenance::Analytic);
        assert!(susceptibility.warnings.is_empty());
    }

    /// A molecular state has no Bloch wavevector, so a `q ≠ 0` magnon is a
    /// malformed REQUEST (`InvalidInput`), not a deferral — design §15(h2).
    #[test]
    fn a_finite_q_magnon_on_a_molecule_is_an_input_error() {
        let mut state = water_cation_state();
        let error = magnon_susceptibility(
            &mut state,
            MagnonPerturbation {
                q: [0.25, 0.0, 0.0],
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }

    /// A deterministic pseudo-random masked amplitude (a small LCG; no crate
    /// dependency), so the conformance gates are about GENERAL vectors and not
    /// about the one structured vector the Goldstone gate uses.
    fn random_masked_amplitude(operator: &MagnonOperator, seed: u64) -> Matrix {
        let norb = operator.g.nrows();
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut out = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let uniform = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                if operator.g[(m, n)] != 0.0 {
                    out[(m, n)] = 2.0 * uniform - 1.0;
                }
            }
        }
        out
    }

    /// the ROKS reference conformance (design §2.2's `LinearKernel` properties, on the
    /// spin-flip operator): SELF-ADJOINT in the signed-occupation metric on
    /// arbitrary amplitudes, and POSITIVE on the complement of the Goldstone
    /// mode for a stable reference. R-linearity (`K[iX] = iK[X]`) is the
    /// existing gate above. A wrong pairing in the exchange kernel (Frobenius
    /// instead of trace, a dropped `†`) breaks the first; a wrong sign on a
    /// kernel leg breaks the second.
    #[test]
    fn the_magnon_operator_is_self_adjoint_and_positive_on_the_goldstone_complement() {
        let mut state = water_cation_state();
        let operator = MagnonOperator::from_state(&mut state).expect("magnon operator");
        let potential = &state.scc_potential;
        let x = operator
            .deflated(&random_masked_amplitude(&operator, 7))
            .expect("deflate");
        let y = operator
            .deflated(&random_masked_amplitude(&operator, 13))
            .expect("deflate");
        let (residual, scale) = operator
            .self_adjointness_residual(potential, &x, &y)
            .expect("self-adjointness");
        println!("magnon self-adjointness: |<x,Ay> - <Ax,y>| = {residual:.3e} on {scale:.4e}");
        assert!(scale > 1.0e-6, "the bilinear form collapsed ({scale:e})");
        assert!(
            residual <= 1.0e-10 * scale,
            "(D + K) is not self-adjoint in the signed metric: {residual:e} on {scale:e}"
        );
        for seed in [7u64, 13, 29] {
            let z = operator
                .deflated(&random_masked_amplitude(&operator, seed))
                .expect("deflate");
            let quotient = operator
                .rayleigh_quotient(potential, &z)
                .expect("Rayleigh quotient");
            println!("magnon Rayleigh quotient (seed {seed}) = {quotient:+.6e}");
            assert!(
                quotient > 0.0,
                "(D + K) is not positive on the Goldstone complement (seed {seed}: {quotient:e}); \
                 the reference would then not be a minimum in the spin-flip channel"
            );
        }
    }

    /// the spin-flip kernel gate (d), the SUM RULE: a uniform transverse field is a rigid
    /// rotation, its right-hand side is EXACTLY the Goldstone vector, and the
    /// deflated response to it vanishes — so every row of `χ⁺⁻` sums to zero.
    #[test]
    fn the_transverse_response_obeys_the_uniform_field_sum_rule() {
        let mut state = water_cation_state();
        let chi = magnon_susceptibility(&mut state, MagnonPerturbation { q: [0.0; 3] })
            .expect("chi+-(0)");
        let scale = chi.max_abs();
        let residual = chi.sum_rule_residual();
        println!(
            "magnon sum rule: max_l |sum_l' chi(l,l')| = {residual:.3e} on max |chi| = {scale:.4e}"
        );
        assert!(scale > 1.0e-3, "chi+- collapsed ({scale:e})");
        // Each column is solved to 1e-10 relative; the row sum accumulates
        // `n_shell` such residuals, so the gate sits at 1e-8 of the scale.
        assert!(
            residual <= 1.0e-8 * scale,
            "the uniform-field sum rule fails ({residual:e} on {scale:e}): a kernel leg broke \
             the rotational invariance"
        );
        // A uniform physical field has the AO block -S (eq. 15.42).
        let operator = MagnonOperator::from_state(&mut state).expect("operator");
        let uniform = operator
            .pattern_rhs(&vec![1.0; operator.shell_count])
            .expect("uniform rhs");
        let rotation = operator.uniform_rotation_amplitude().expect("U_rot");
        let mut mismatch = uniform;
        mismatch.add_assign(&rotation).expect("shape");
        let parallel = mismatch.max_abs();
        println!(
            "uniform-field rhs = -U_rot to {parallel:.3e} on |U_rot| = {:.4e}",
            rotation.max_abs()
        );
        assert!(rotation.max_abs() > 1.0e-3, "U_rot collapsed");
        assert!(parallel <= 1.0e-12, "uniform-field sign or magnitude differs by {parallel:e}");
    }

    /// PROBE (temporary): the explicit spectrum of `B = g∘(D + K̃)` on the
    /// closed-shell water reference.
    #[test]
    fn probe_closed_shell_operator_spectrum() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        let mut state = calculator
            .generate_scf_state(&water, options.clone())
            .expect("water SCF");
        let operator = MagnonOperator::from_state(&mut state).expect("operator");
        let potential = &state.scc_potential;
        let norb = operator.g.nrows();
        let mut active = Vec::new();
        for m in 0..norb {
            for n in 0..norb {
                if operator.g[(m, n)] != 0.0 {
                    active.push((m, n));
                }
            }
        }
        let dim = active.len();
        let mut b = Matrix::zeros(dim, dim);
        for (col, &(m, n)) in active.iter().enumerate() {
            let mut unit = Matrix::zeros(norb, norb);
            unit[(m, n)] = 1.0;
            let applied = operator.apply(potential, &unit).expect("apply");
            for (row, &(mm, nn)) in active.iter().enumerate() {
                b[(row, col)] = operator.g[(mm, nn)] * applied[(mm, nn)];
            }
        }
        let mut asym = 0.0_f64;
        for i in 0..dim {
            for j in 0..dim {
                asym = asym.max((b[(i, j)] - b[(j, i)]).abs());
            }
        }
        let mut sym = b.clone();
        sym.symmetrize();
        let eigen =
            crate::scf::generalized_symmetric_eigen(&sym, &Matrix::identity(dim)).expect("eigen");
        println!(
            "PROBE closed shell: nao {norb}, eps_alpha {:?}, eps_beta {:?}",
            operator.eps_alpha, operator.eps_beta
        );
        println!(
            "PROBE active pairs {dim}, asymmetry {asym:.3e}, B eigenvalues {:?}",
            eigen.values
        );
        println!(
            "PROBE C_alpha == C_beta max diff {:.3e}, stationarity {:.3e}, U_rot max {:.3e}",
            operator
                .c_alpha
                .sub(&operator.c_beta)
                .expect("diff")
                .max_abs(),
            operator.stationarity_residual,
            operator
                .uniform_rotation_amplitude()
                .expect("urot")
                .max_abs()
        );
        let mut d_only = Matrix::zeros(dim, dim);
        for (i, &(m, n)) in active.iter().enumerate() {
            d_only[(i, i)] = operator.g[(m, n)] * (operator.eps_beta[m] - operator.eps_alpha[n]);
        }
        println!(
            "PROBE g*D diagonal {:?}",
            (0..dim).map(|i| d_only[(i, i)]).collect::<Vec<_>>()
        );
    }

    /// the spin-flip kernel gate (b), the SINGLET half: on a closed shell the transverse
    /// response is the TRIPLET response of `spin::collinear` rotated by 90°,
    /// so `χ⁺⁻_{ll'} = −χ_spin,ll'` — the minus sign being the sign
    /// convention of the two fields (`E = −h·m_x` here, `E = +h·m_z` in the
    /// collinear operator `shell_spin_field_ao_operator`). Two independent
    /// codes (the non-collinear spinor kernels on a transverse density, the
    /// UCPHF triplet kernel on `±ΔP`) must agree to the solver tolerance; SU(2)
    /// invariance of the functional is what makes them one number.
    #[test]
    fn the_closed_shell_transverse_response_equals_the_collinear_one_by_rotational_invariance() {
        use crate::response::solver_config::ResponseSolverConfig;
        use crate::spin::collinear::local_spin_susceptibility_with_config;
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        let mut state = calculator
            .generate_scf_state(&water, options.clone())
            .expect("water SCF");
        assert!(state.unrestricted_scf.is_none(), "a closed-shell fixture");
        let tight = ResponseSolverConfig {
            tolerance: 1.0e-12,
            accept_residual: 1.0e-10,
            ..ResponseSolverConfig::default()
        };
        let collinear = local_spin_susceptibility_with_config(&mut state, &options, &tight)
            .expect("chi_spin (triplet)");
        let transverse = magnon_susceptibility_with_options(
            &mut state,
            MagnonPerturbation { q: [0.0; 3] },
            &MagnonOptions {
                zeeman_gap: 0.0,
                tolerance: 1.0e-12,
            },
        )
        .expect("chi+- (singlet)");
        assert!(collinear.converged && transverse.converged);
        let shells = collinear.chi.nrows();
        assert_eq!(transverse.re.nrows(), shells);
        let mut worst_plus = 0.0_f64;
        let mut worst_minus = 0.0_f64;
        let mut scale = 0.0_f64;
        for a in 0..shells {
            let mut row_t = String::new();
            let mut row_c = String::new();
            for b in 0..shells {
                worst_plus = worst_plus.max((transverse.re[(a, b)] + collinear.chi[(a, b)]).abs());
                worst_minus =
                    worst_minus.max((transverse.re[(a, b)] - collinear.chi[(a, b)]).abs());
                scale = scale.max(collinear.chi[(a, b)].abs());
                row_t.push_str(&format!("{:+.6e} ", transverse.re[(a, b)]));
                row_c.push_str(&format!("{:+.6e} ", collinear.chi[(a, b)]));
            }
            println!("  chi+- row {a}: {row_t}");
            println!("  chi_z  row {a}: {row_c}");
        }
        println!(
            "singlet rotational invariance: |chi+- + chi_spin| {worst_plus:.3e} on scale \
             {scale:.4e}; |chi+- - chi_spin| {worst_minus:.3e}; Goldstone residual {:.3e}, \
             Hermiticity {:.3e}",
            transverse.goldstone_residual, transverse.hermiticity_residual
        );
        assert!(scale > 1.0e-1, "chi_spin collapsed ({scale:e})");
        // data/water.xyz is exactly C2v (H at (±0.758602, 0, 0.504284)), so the
        // exchange of the two hydrogens is a symmetry of the linear system and
        // its EXACT solution inherits it. Asserting that on chi+- directly is
        // what localized the indefinite-metric stopping test of `deflated_cg`
        // (before the fix: diagonal −2.438348 vs −2.295523 on the two H shells).
        let shells_of = |atom: usize| -> Vec<usize> {
            (0..shells)
                .filter(|&shell| transverse.shell_atoms[shell] == atom)
                .collect()
        };
        let (first_h, second_h) = (shells_of(1), shells_of(2));
        assert_eq!(
            first_h.len(),
            second_h.len(),
            "equivalent atoms carry equal shells"
        );
        let mut mirror = 0.0_f64;
        for (i, (&a1, &a2)) in first_h.iter().zip(second_h.iter()).enumerate() {
            for (&b1, &b2) in first_h.iter().zip(second_h.iter()).skip(i) {
                mirror = mirror.max((transverse.re[(a1, b1)] - transverse.re[(a2, b2)]).abs());
            }
            for oxygen in shells_of(0) {
                mirror =
                    mirror.max((transverse.re[(oxygen, a1)] - transverse.re[(oxygen, a2)]).abs());
            }
        }
        println!("singlet chi+- H<->H mirror residual {mirror:.3e}");
        assert!(
            mirror <= 1.0e-8 * scale,
            "chi+- breaks the H <-> H symmetry of the C2v fixture by {mirror:e}: the solver \
             returned something other than the solution of a symmetric system"
        );
        assert!(
            worst_plus <= 1.0e-8 * scale,
            "the transverse and longitudinal responses of a singlet differ ({worst_plus:e} on \
             {scale:e}); SU(2) invariance is broken between the two kernels"
        );
    }

    /// the spin-flip kernel gate (b), the RADICAL half — the finite-field NON-COLLINEAR
    /// SCF as the oracle. A uniform longitudinal Zeeman gap `h_z` on the
    /// diagonal blocks (which leaves the collinear density untouched, the design notes
    /// §9.1, and shifts `D` by exactly `h_z`) lifts the Goldstone mode, so
    /// the response to a transverse shell field is well-posed on BOTH sides
    /// and no deflation enters the comparison: the analytic column of
    /// `χ⁺⁻(h_z)` against the central difference of `m⁺_l` from spinor SCFs at
    /// `±h_t`, with Richardson arbitration on the `h_t` ladder.
    #[test]
    fn the_transverse_response_matches_the_finite_field_noncollinear_scf() {
        use crate::spin::noncollinear::{SpinBlockOperator, run_noncollinear_scf_with_field};
        let mut state = water_cation_state();
        // The gap sets the response scale: near the Goldstone pole the
        // transverse response goes like 1/h_z, and the tilt of the moment
        // under a finite h_t is strongly NONLINEAR (measured at h_z = 0.05:
        // scale 57, errors 1.6e-2 / 4.1e-3 / 1.0e-3 relative at h_t = 4e-3 /
        // 2e-3 / 1e-3 — a clean h² law, ratios 3.92 and 3.98, but a
        // truncation coefficient of ~1e3). A larger gap and smaller steps put
        // the truncation where the arbitration can read it.
        let gap = 2.0e-1;
        let chi = magnon_susceptibility_with_options(
            &mut state,
            MagnonPerturbation { q: [0.0; 3] },
            &MagnonOptions {
                zeeman_gap: gap,
                tolerance: 1.0e-12,
            },
        )
        .expect("chi+-(h_z)");
        assert!(chi.converged, "{:?}", chi.warnings);
        // The probe column: the shell whose response is largest, so the
        // comparison is on resolvable numbers.
        let shells = chi.re.nrows();
        let column = (0..shells)
            .max_by(|&a, &b| {
                let na: f64 = (0..shells).map(|l| chi.re[(l, a)].abs()).sum();
                let nb: f64 = (0..shells).map(|l| chi.re[(l, b)].abs()).sum();
                na.partial_cmp(&nb).expect("finite")
            })
            .expect("at least one shell");
        let analytic: Vec<f64> = (0..shells).map(|l| chi.re[(l, column)]).collect();
        let scale = analytic.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(scale > 1.0e-3, "the probe column collapsed ({scale:e})");

        // Build the physical transverse field independently of the response's
        // shell-potential mapping. Use the same magnetization read-out.
        let operator = MagnonOperator::from_state(&mut state).expect("operator");
        let overlap = state.scc_potential.overlap.clone();
        let n = overlap.nrows();
        let mut transverse_ao = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let count = u8::from(operator.ao_shell[row] == column)
                    + u8::from(operator.ao_shell[col] == column);
                transverse_ao[(row, col)] = -0.5 * f64::from(count) * overlap[(row, col)];
            }
        }
        let electronic = &state.electronic_state;
        let alpha = electronic.alpha_density.clone().expect("alpha density");
        let beta = electronic.beta_density.clone().expect("beta density");
        let n_alpha = electronic.alpha_electron_count.expect("N_alpha");
        let n_beta = electronic.beta_electron_count.expect("N_beta");
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let h_core = extract_core_hamiltonian(&mut state, route).expect("h_core");
        let scf = ScfOptions {
            energy_tolerance: 1.0e-14,
            density_tolerance: 1.0e-12,
            residual_tolerance: 1.0e-11,
            diis_size: 1,
            level_shift: 0.0,
            max_cycles: 800,
            verbose: false,
            ..ScfOptions::default()
        };
        let mut transverse_moment = |h_t: f64| -> Vec<f64> {
            let mut field = SpinBlockOperator::zeros(n);
            field.aa.re = overlap.scaled(-0.5 * gap);
            field.bb.re = overlap.scaled(0.5 * gap);
            field.ba.re = transverse_ao.scaled(h_t);
            field.ab.re = transverse_ao.transpose().scaled(h_t);
            let input = NoncollinearScfInput {
                h_core: h_core.clone(),
                overlap: overlap.clone(),
                occupation: SpinorOccupation::Aufbau {
                    electrons: n_alpha + n_beta,
                },
                initial: SpinBlockDensity::from_collinear(&alpha, &beta).expect("initial"),
                route,
            };
            let result =
                run_noncollinear_scf_with_field(&input, &mut state.scc_potential, &scf, &field)
                    .expect("finite-field spinor SCF");
            assert!(
                result.converged,
                "the finite-field spinor SCF at h_t = {h_t:e} did not converge: {:?}",
                result.warnings
            );
            // The state must have stayed in the (N_α, N_β) basin: the gap
            // orders the merged spectrum, and a tilt of order h_t moves the
            // α count only at second order.
            let alpha_count = result.density.aa.re.trace_product(&overlap).expect("trace");
            assert!(
                (alpha_count - n_alpha as f64).abs() < 1.0e-2,
                "the finite-field SCF left the (N_alpha, N_beta) basin: tr(P_aa S) = {alpha_count}"
            );
            operator
                .transverse_magnetization(&result.density.ba.re, &result.density.ba.im)
                .expect("m+")
                .iter()
                .map(|pair| pair[0])
                .collect()
        };
        let steps = [2.0e-3_f64, 1.0e-3, 5.0e-4, 2.5e-4];
        let mut derivatives: Vec<Vec<f64>> = Vec::with_capacity(steps.len());
        let mut errors = Vec::with_capacity(steps.len());
        for &h_t in &steps {
            let plus = transverse_moment(h_t);
            let minus = transverse_moment(-h_t);
            let derivative: Vec<f64> = (0..shells)
                .map(|l| (plus[l] - minus[l]) / (2.0 * h_t))
                .collect();
            let worst = (0..shells)
                .map(|l| (derivative[l] - analytic[l]).abs())
                .fold(0.0_f64, f64::max);
            println!(
                "finite-field oracle (h_z = {gap:.2e}, column {column}): h_t = {h_t:.1e}, \
                 max |FD - analytic| = {worst:.3e} on a scale of {scale:.4e} ({:.3e} relative)",
                worst / scale
            );
            errors.push(worst / scale);
            derivatives.push(derivative);
        }
        // design §15(b) Richardson arbitration: the two successive ratios of the
        // truncation-dominated ladder in [3.5, 4.5], and the absolute gate on
        // the extrapolate `(4·FD(h/2) − FD(h))/3` of the two smallest steps —
        // the number the ladder converges to, freed of its leading h² term.
        let ratio_a = errors[0] / errors[1].max(f64::MIN_POSITIVE);
        let ratio_b = errors[1] / errors[2].max(f64::MIN_POSITIVE);
        let extrapolated_error = (0..shells)
            .map(|l| {
                let value = (4.0 * derivatives[3][l] - derivatives[2][l]) / 3.0;
                (value - analytic[l]).abs()
            })
            .fold(0.0_f64, f64::max)
            / scale;
        println!(
            "finite-field oracle Richardson ratios: {ratio_a:.4} (2e-3 -> 1e-3), {ratio_b:.4} \
             (1e-3 -> 5e-4); extrapolated (5e-4, 2.5e-4) residual {extrapolated_error:.3e} \
             relative"
        );
        for (label, ratio) in [("2e-3 -> 1e-3", ratio_a), ("1e-3 -> 5e-4", ratio_b)] {
            assert!(
                (3.5..=4.5).contains(&ratio),
                "the finite-field oracle does not converge to the analytic chi+- at the O(h^2) \
                 rate on {label}: ratio {ratio} outside [3.5, 4.5] (errors {:?})",
                errors
            );
        }
        assert!(
            extrapolated_error <= 1.0e-6,
            "the Richardson-extrapolated finite-field response differs from the analytic chi+- \
             by {extrapolated_error:e} relative (threshold 1e-6)"
        );
    }
}
