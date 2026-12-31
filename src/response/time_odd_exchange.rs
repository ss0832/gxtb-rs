// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The optional TIME-ODD exchange kernel of the frequency-dependent response.
//!
//! # What the default leaves out
//!
//! The perturbative response of this crate extends the real g-xTB functional
//! to a non-symmetric density by `Ê(P) = E(Sym P)` (`response::kernel`,
//! `THEORY.md` §2). The antisymmetric sector of the kernel then vanishes and
//! the Casida difference matrix is diagonal, `(A−B) = Δ`. A field that
//! oscillates in time also creates an IMAGINARY (antisymmetric) density
//! response `iA`, proportional to `X−Y`. The complex g-xTB Hamiltonian that
//! the finite-field magnetic SCF and the self-consistent Floquet solver
//! (`DensityKernel::FullComplex`) use answers it through the unified exchange,
//!
//! ```text
//!   F_x(S, R + iA) = F_x(S, R) + i K_x[A],
//!   K_x[A] = Im F_x(S, iA)     (magnetic::susceptibility::imaginary_sector_exchange_kernel)
//! ```
//!
//! which is odd under time reversal. With it the difference matrix gains the
//! antisymmetric-sector kernel,
//!
//! ```text
//!   (A−B)_{ai,bj} = Δ_ai δ_ab δ_ij + K_x[E_bj − E_jb]_ai      (one spin channel)
//! ```
//!
//! (the Wirtinger derivatives of `F_ai` with respect to `P_bj` and `P_jb` give
//! `A = ½(K_s + K_x)` and `B = ½(K_s − K_x)`). This module applies `G = A−B`
//! in the amplitude normalization of the CPSCF solver, inverts it, and finds
//! the lowest excitation of the paired problem that `G` defines.
//!
//! # Normalization
//!
//! The solver applies `(A+B)U = Δ∘U + P_ov[K[δP(U)]]` with `δP(U) = C M Cᵀ`,
//! `M_ai = M_ia = f U_ai` (`response::dynamic_polarizability`). The odd
//! sector takes the same density normalization with the antisymmetric
//! placement:
//!
//! ```text
//!   G W = Δ∘W + w_σ · [Cᵀ K_x[C M⁻ Cᵀ] C]_ai,   M⁻_ai = −M⁻_ia = f W_ai,
//! ```
//!
//! where `w_σ = 1` for the closed shell (the kernel acts on the TOTAL density,
//! exactly as the restricted complex Fock does) and `w_σ = 2` per spin channel
//! for the collinear open shell (the unrestricted complex Fock adds
//! `2 K_x[P^σ]` to `F^σ`; exchange couples no opposite spins). `G` is
//! symmetric in the plain amplitude inner product of each channel.
//!
//! # The paired operator
//!
//! With `(A−B) = G` the contracted pair equation of the dynamic polarizability
//! becomes `[(A+B) − ω² G⁻¹] Z = −V` and the odd half of a leg is
//! `D = ω G⁻¹ Z`. The operator is positive definite exactly when `ω` is below
//! the lowest root of `(A+B) z = ω² G⁻¹ z`. That root is found here from the
//! symmetric pencil `H x = λ G x`, `H = G (A+B) G`, `λ = ω²`, by a Davidson
//! iteration that needs only applications of `(A+B)` and `G`.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState, UnifiedExchangeKernelInputs};
use crate::magnetic::scf_complex::{ComplexMatrix, complex_unified_exchange};
use crate::matrix::Matrix;

/// Relative residual at which the inner `G` solves stop. Tight, because the
/// outer conjugate-gradient solve needs `G⁻¹` to be applied as a symmetric
/// operator.
const INNER_TOLERANCE: f64 = 1.0e-13;
const INNER_MAX_ITERATIONS: usize = 400;

/// One channel of the odd sector: the closed-shell orbitals, or one spin of a
/// collinear open shell.
#[derive(Clone, Debug)]
pub(crate) struct OddChannel {
    /// `C`.
    pub(crate) coefficients: Matrix,
    /// `S C`.
    pub(crate) sc: Matrix,
    pub(crate) occupied: Vec<usize>,
    pub(crate) virtuals: Vec<usize>,
    /// Occupation of every occupied orbital (2 closed shell, 1 per spin).
    pub(crate) occupation: f64,
    /// `Δ_ai` at `(a, i)`, zero elsewhere (square MO layout).
    pub(crate) gaps: Matrix,
    /// `w_σ` of the module docs.
    pub(crate) weight: f64,
}

impl OddChannel {
    fn new(
        propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
        overlap: &Matrix,
        weight: f64,
    ) -> Result<Self> {
        let coefficients = &propagator.orbital_coefficients;
        let energies = &propagator.orbital_energies;
        let occupied = propagator.occupied();
        let virtuals = propagator.virtuals();
        let norb = energies.len();
        let mut occupation = None;
        for &i in occupied {
            let f = propagator.occupations[i];
            match occupation {
                None => occupation = Some(f),
                Some(g) if (g - f).abs() > 1.0e-12 => {
                    return Err(GxtbError::NotImplemented {
                        feature: "time-odd exchange in the dynamic response".into(),
                        stage: format!(
                            "a reference with unequal occupations ({g} and {f}); the odd \
                             kernel is set up for integer aufbau occupations only"
                        ),
                    });
                }
                _ => {}
            }
        }
        let occupation = occupation.ok_or_else(|| {
            GxtbError::InvalidInput("time-odd exchange: a channel without occupied orbitals".into())
        })?;
        let mut gaps = Matrix::zeros(norb, norb);
        for &i in occupied {
            for &a in virtuals {
                let gap = energies[a] - energies[i];
                if !gap.is_finite() || !(gap > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "time-odd exchange: the orbital-energy gap of the pair {i} → {a} is {gap} \
                         Eh; the paired form needs a gapped aufbau reference"
                    )));
                }
                gaps[(a, i)] = gap;
            }
        }
        Ok(Self {
            coefficients: coefficients.clone(),
            sc: overlap.mul(coefficients)?,
            occupied: occupied.to_vec(),
            virtuals: virtuals.to_vec(),
            occupation,
            gaps,
            weight,
        })
    }

    fn zeros(&self) -> Matrix {
        Matrix::zeros(self.gaps.nrows(), self.gaps.ncols())
    }

    /// Keep only the `(a, i)` entries.
    fn mask(&self, m: &Matrix) -> Matrix {
        let mut out = self.zeros();
        for &i in &self.occupied {
            for &a in &self.virtuals {
                out[(a, i)] = m[(a, i)];
            }
        }
        out
    }

    /// The antisymmetric AO density `C(W f − f Wᵀ)Cᵀ` of a rotation `W` (any
    /// blocks; a first-order amplitude has only its `vo` block, where this
    /// is `C M⁻ Cᵀ` with `M⁻_ai = −M⁻_ia = f W_ai`).
    pub(crate) fn antisymmetric_density(&self, w: &Matrix) -> Result<Matrix> {
        let core = self.antisymmetric_core(w);
        let c = &self.coefficients;
        let mut density = c.mul(&core)?.mul_transpose(c)?;
        antisymmetrize(&mut density);
        Ok(density)
    }

    /// `W f − f Wᵀ` (MO).
    pub(crate) fn antisymmetric_core(&self, w: &Matrix) -> Matrix {
        let norb = self.gaps.nrows();
        let f = self.occupations();
        let mut m = Matrix::zeros(norb, norb);
        for r in 0..norb {
            for c in 0..norb {
                m[(r, c)] = w[(r, c)] * f[c] - f[r] * w[(c, r)];
            }
        }
        m
    }

    /// The occupation vector (`f` on occupied orbitals, zero elsewhere).
    pub(crate) fn occupations(&self) -> Vec<f64> {
        let mut f = vec![0.0; self.gaps.nrows()];
        for &i in &self.occupied {
            f[i] = self.occupation;
        }
        f
    }

    /// An AO matrix from an MO core: `C M Cᵀ`, antisymmetrized.
    pub(crate) fn core_to_antisymmetric_ao(&self, core: &Matrix) -> Result<Matrix> {
        let c = &self.coefficients;
        let mut density = c.mul(core)?.mul_transpose(c)?;
        antisymmetrize(&mut density);
        Ok(density)
    }

    /// `U_ai = M_ai / f` with `M = (SC)ᵀ δP (SC)`: the amplitude behind a
    /// symmetric AO density of the solver.
    pub(crate) fn amplitude_of_density(&self, density: &Matrix) -> Result<Matrix> {
        let mo = self.sc.transpose_mul(density)?.mul(&self.sc)?;
        let mut u = self.mask(&mo);
        let inv = 1.0 / self.occupation;
        for &i in &self.occupied {
            for &a in &self.virtuals {
                u[(a, i)] *= inv;
            }
        }
        Ok(u)
    }

    /// `(S C) N (S C)ᵀ` with `N_ai = N_ia = n_ai`: the AO operator whose MO
    /// image is the symmetric placement of `n`.
    pub(crate) fn embed_symmetric(&self, n: &Matrix) -> Result<Matrix> {
        let norb = self.gaps.nrows();
        let mut m = Matrix::zeros(norb, norb);
        for &i in &self.occupied {
            for &a in &self.virtuals {
                m[(a, i)] = n[(a, i)];
                m[(i, a)] = n[(a, i)];
            }
        }
        self.sc.mul(&m)?.mul_transpose(&self.sc)
    }
}

fn antisymmetrize(m: &mut Matrix) {
    let n = m.nrows();
    for r in 0..n {
        for c in r + 1..n {
            let value = 0.5 * (m[(r, c)] - m[(c, r)]);
            m[(r, c)] = value;
            m[(c, r)] = -value;
        }
        m[(r, r)] = 0.0;
    }
}

/// The odd-sector operator `G = A−B` of a converged reference.
pub(crate) struct TimeOddExchange {
    inputs: Option<UnifiedExchangeKernelInputs>,
    metric: ComplexMatrix,
    ao_shell: Vec<usize>,
    pub(crate) channels: Vec<OddChannel>,
}

impl TimeOddExchange {
    fn with_channels(generated: &GeneratedScfState, channels: Vec<OddChannel>) -> Self {
        Self::from_potential(&generated.scc_potential, &generated.shell_charges, channels)
    }

    pub(crate) fn from_potential(
        potential: &GeneratedSccPotential,
        shell_charges: &[f64],
        channels: Vec<OddChannel>,
    ) -> Self {
        Self {
            inputs: potential.unified_exchange_kernel_inputs(shell_charges),
            metric: ComplexMatrix::from_real(potential.overlap.clone()),
            ao_shell: potential.ao_shell.clone(),
            channels,
        }
    }

    /// The closed-shell operator about the propagator's orbitals.
    pub(crate) fn restricted(
        generated: &GeneratedScfState,
        propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    ) -> Result<Self> {
        let overlap = generated
            .electronic_state
            .overlap
            .as_ref()
            .unwrap_or(&generated.overlap);
        let channel = OddChannel::new(propagator, overlap, 1.0)?;
        Ok(Self::with_channels(generated, vec![channel]))
    }

    /// The collinear open-shell operator, `[α, β]`.
    pub(crate) fn unrestricted(
        generated: &GeneratedScfState,
        system: &crate::hessian::cpscf_uhf::UcphfSystem,
    ) -> Result<Self> {
        let overlap = generated
            .electronic_state
            .overlap
            .as_ref()
            .unwrap_or(&generated.overlap);
        let mut channels = Vec::with_capacity(2);
        for propagator in [&system.alpha, &system.beta] {
            channels.push(OddChannel::new(propagator, overlap, 2.0)?);
        }
        Ok(Self::with_channels(generated, channels))
    }

    /// `true` when the model has a unified exchange, i.e. when the odd kernel
    /// is not identically zero.
    pub(crate) fn is_active(&self) -> bool {
        self.inputs.is_some()
    }

    /// `K_x[A]` for one real antisymmetric AO matrix (zero without a unified
    /// exchange).
    pub(crate) fn kernel_ao(&self, a: &Matrix) -> Result<Matrix> {
        let Some(inputs) = &self.inputs else {
            return Ok(Matrix::zeros(a.nrows(), a.ncols()));
        };
        let n = a.nrows();
        let mut density = ComplexMatrix::zeros(n, n);
        density.im = a.clone();
        let exchange = complex_unified_exchange(
            &density,
            &self.metric,
            &inputs.g_shell,
            &inputs.k_atom,
            &inputs.shell_lambda,
            &inputs.ri,
            &self.ao_shell,
            &inputs.ao_atom,
        )?;
        let mut image = exchange.fock.im;
        antisymmetrize(&mut image);
        Ok(image)
    }

    /// `K⁻ W` per channel, without the `Δ` diagonal: the MO `(a, i)` block of
    /// `w_σ Cᵀ K_x[C M⁻ Cᵀ] C`.
    pub(crate) fn kernel_apply(&self, w: &[Matrix]) -> Result<Vec<Matrix>> {
        self.check(w)?;
        let mut out = Vec::with_capacity(w.len());
        for (channel, w) in self.channels.iter().zip(w) {
            if !self.is_active() {
                out.push(channel.zeros());
                continue;
            }
            let density = channel.antisymmetric_density(w)?;
            let k = self.kernel_ao(&density)?;
            let c = &channel.coefficients;
            let mo = c.transpose_mul(&k)?.mul(c)?;
            out.push(channel.mask(&mo).scaled(channel.weight));
        }
        Ok(out)
    }

    /// `G W = Δ∘W + K⁻ W`.
    pub(crate) fn apply(&self, w: &[Matrix]) -> Result<Vec<Matrix>> {
        let mut out = self.kernel_apply(w)?;
        for ((channel, w), out) in self.channels.iter().zip(w).zip(out.iter_mut()) {
            for &i in &channel.occupied {
                for &a in &channel.virtuals {
                    out[(a, i)] += channel.gaps[(a, i)] * w[(a, i)];
                }
            }
        }
        Ok(out)
    }

    /// `G⁻¹ U` by Jacobi-preconditioned conjugate gradients (the channels are
    /// independent, so each is solved alone).
    pub(crate) fn solve(&self, u: &[Matrix]) -> Result<Vec<Matrix>> {
        self.check(u)?;
        let mut out = Vec::with_capacity(u.len());
        for (index, (channel, u)) in self.channels.iter().zip(u).enumerate() {
            let rhs = channel.mask(u);
            let rhs_norm = dot(&rhs, &rhs).sqrt();
            let precondition = |r: &Matrix| -> Matrix {
                let mut z = channel.zeros();
                for &i in &channel.occupied {
                    for &a in &channel.virtuals {
                        z[(a, i)] = r[(a, i)] / channel.gaps[(a, i)];
                    }
                }
                z
            };
            if rhs_norm == 0.0 {
                out.push(channel.zeros());
                continue;
            }
            let mut x = precondition(&rhs);
            if !self.is_active() {
                out.push(x);
                continue;
            }
            let apply_one = |v: &Matrix| -> Result<Matrix> {
                let mut probe: Vec<Matrix> = self.channels.iter().map(OddChannel::zeros).collect();
                probe[index] = v.clone();
                Ok(self.apply(&probe)?.swap_remove(index))
            };
            let mut r = rhs.sub(&apply_one(&x)?)?;
            let mut z = precondition(&r);
            let mut p = z.clone();
            let mut rz = dot(&r, &z);
            let mut converged = dot(&r, &r).sqrt() <= INNER_TOLERANCE * rhs_norm;
            let mut iterations = 0;
            while !converged && iterations < INNER_MAX_ITERATIONS {
                iterations += 1;
                let gp = apply_one(&p)?;
                let curvature = dot(&p, &gp);
                if !(curvature > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "time-odd exchange: (A−B) = Δ + K⁻ is not positive definite (curvature \
                         {curvature:e} in channel {index}); the reference is unstable against \
                         time-odd perturbations and the paired response is undefined"
                    )));
                }
                let step = rz / curvature;
                x.add_scaled_assign(&p, step)?;
                r.add_scaled_assign(&gp, -step)?;
                converged = dot(&r, &r).sqrt() <= INNER_TOLERANCE * rhs_norm;
                if converged {
                    break;
                }
                z = precondition(&r);
                let rz_next = dot(&r, &z);
                let beta = rz_next / rz;
                rz = rz_next;
                let mut next = z.clone();
                next.add_scaled_assign(&p, beta)?;
                p = next;
            }
            if !converged {
                return Err(GxtbError::InvalidInput(format!(
                    "time-odd exchange: the (A−B) solve of channel {index} did not reach the \
                     relative residual {INNER_TOLERANCE:e} in {INNER_MAX_ITERATIONS} iterations"
                )));
            }
            out.push(x);
        }
        Ok(out)
    }

    /// `G⁻¹ U` in one channel alone.
    pub(crate) fn solve_channel(&self, channel: usize, u: &Matrix) -> Result<Matrix> {
        let mut all: Vec<Matrix> = self.channels.iter().map(OddChannel::zeros).collect();
        all[channel] = u.clone();
        Ok(self.solve(&all)?.swap_remove(channel))
    }

    /// The AO operator whose MO image is `−ω² G⁻¹ U(δP)` placed symmetrically,
    /// for each channel's symmetric AO density `δP` of the solver: the odd
    /// replacement of `dynamic_polarizability::frequency_shift_ao`.
    pub(crate) fn frequency_shift_ao(
        &self,
        omega_squared: f64,
        densities: &[&Matrix],
    ) -> Result<Vec<Matrix>> {
        if densities.len() != self.channels.len() {
            return Err(GxtbError::InvalidInput(format!(
                "time-odd exchange: {} densities for {} channels",
                densities.len(),
                self.channels.len()
            )));
        }
        let u: Vec<Matrix> = self
            .channels
            .iter()
            .zip(densities)
            .map(|(channel, density)| channel.amplitude_of_density(density))
            .collect::<Result<_>>()?;
        let w = self.solve(&u)?;
        self.channels
            .iter()
            .zip(&w)
            .map(|(channel, w)| channel.embed_symmetric(&w.scaled(-omega_squared)))
            .collect()
    }

    /// The odd halves `D = ω G⁻¹ Z` of a leg.
    pub(crate) fn odd_half(&self, omega: f64, z: &[Matrix]) -> Result<Vec<Matrix>> {
        if omega == 0.0 {
            return Ok(self.channels.iter().map(OddChannel::zeros).collect());
        }
        Ok(self
            .solve(z)?
            .into_iter()
            .map(|w| w.scaled(omega))
            .collect())
    }

    /// The lowest root `ω₁` of `(A+B) z = ω² G⁻¹ z`, from the pencil
    /// `G(A+B)G x = λ G x`. `even` applies `(A+B)` to the amplitudes of every
    /// channel (square MO layout, `(a, i)` entries).
    pub(crate) fn lowest_excitation(
        &self,
        even: &mut dyn FnMut(&[Matrix]) -> Result<Vec<Matrix>>,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<f64> {
        let pairs: Vec<(usize, usize, usize, f64)> = self
            .channels
            .iter()
            .enumerate()
            .flat_map(|(s, channel)| {
                channel.occupied.iter().flat_map(move |&i| {
                    channel
                        .virtuals
                        .iter()
                        .map(move |&a| (s, a, i, channel.gaps[(a, i)]))
                })
            })
            .collect();
        if pairs.is_empty() {
            return Err(GxtbError::InvalidInput(
                "time-odd exchange: the occupied–virtual space is empty".into(),
            ));
        }
        let mut sorted = pairs.clone();
        sorted.sort_by(|x, y| x.3.total_cmp(&y.3));
        let zeros = || -> Vec<Matrix> { self.channels.iter().map(OddChannel::zeros).collect() };
        // Several roots are followed at once, from many starting pairs, so
        // that a near-degenerate lowest root is not missed.
        let roots = sorted.len().min(4);
        let block = sorted.len().min(16);
        let max_subspace = (roots * 16).max(48).min(sorted.len());
        let mut basis: Vec<Vec<Matrix>> = Vec::new();
        let mut g_basis: Vec<Vec<Matrix>> = Vec::new();
        let mut h_basis: Vec<Vec<Matrix>> = Vec::new();
        let mut pending: Vec<Vec<Matrix>> = sorted[..block]
            .iter()
            .map(|&(s, a, i, _)| {
                let mut v = zeros();
                v[s][(a, i)] = 1.0;
                v
            })
            .collect();
        let mut last = f64::NAN;
        for _ in 0..max_iterations {
            for mut v in pending.drain(..) {
                for _ in 0..2 {
                    for (b, gb) in basis.iter().zip(&g_basis) {
                        let overlap = dot_all(gb, &v);
                        for (vs, bs) in v.iter_mut().zip(b) {
                            vs.add_scaled_assign(bs, -overlap)?;
                        }
                    }
                }
                let gv = self.apply(&v)?;
                let norm2 = dot_all(&v, &gv);
                if !(norm2 > 0.0) {
                    if norm2 < -1.0e-12 * dot_all(&v, &v) {
                        return Err(GxtbError::InvalidInput(format!(
                            "time-odd exchange: (A−B) = Δ + K⁻ has a non-positive direction \
                             (vᵀGv = {norm2:e}); the reference is unstable against time-odd \
                             perturbations"
                        )));
                    }
                    continue;
                }
                let scale = 1.0 / norm2.sqrt();
                if scale * dot_all(&v, &v).sqrt() > 1.0e8 {
                    continue;
                }
                let v: Vec<Matrix> = v.iter().map(|m| m.scaled(scale)).collect();
                let gv: Vec<Matrix> = gv.iter().map(|m| m.scaled(scale)).collect();
                let hv = self.apply(&even(&gv)?)?;
                basis.push(v);
                g_basis.push(gv);
                h_basis.push(hv);
            }
            let k = basis.len();
            if k == 0 {
                return Err(GxtbError::InvalidInput(
                    "time-odd exchange: the excitation search lost its subspace".into(),
                ));
            }
            let mut small = Matrix::zeros(k, k);
            for r in 0..k {
                for c in r..k {
                    let value =
                        0.5 * (dot_all(&basis[r], &h_basis[c]) + dot_all(&basis[c], &h_basis[r]));
                    small[(r, c)] = value;
                    small[(c, r)] = value;
                }
            }
            let eigen = crate::scf::generalized_symmetric_eigen(&small, &Matrix::identity(k))?;
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&x, &y| eigen.values[x].total_cmp(&eigen.values[y]));
            let combine = |set: &[Vec<Matrix>], column: usize| -> Result<Vec<Matrix>> {
                let mut out = zeros();
                for (j, v) in set.iter().enumerate() {
                    let y = eigen.vectors[(j, column)];
                    for (o, m) in out.iter_mut().zip(v) {
                        o.add_scaled_assign(m, y)?;
                    }
                }
                Ok(out)
            };
            let lambda = eigen.values[order[0]];
            if !(lambda > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "time-odd exchange: the paired problem has a non-positive root λ = {lambda:e}; \
                     the reference is unstable"
                )));
            }
            let tracked = roots.min(k);
            let mut ritz = Vec::with_capacity(tracked);
            let mut lowest_converged = false;
            for (rank, &column) in order.iter().take(tracked).enumerate() {
                let value = eigen.values[column];
                let x = combine(&basis, column)?;
                let gx = combine(&g_basis, column)?;
                let hx = combine(&h_basis, column)?;
                let mut residual = hx.clone();
                for (r, g) in residual.iter_mut().zip(&gx) {
                    r.add_scaled_assign(g, -value)?;
                }
                let residual_norm = dot_all(&residual, &residual).sqrt();
                let scale = dot_all(&hx, &hx).sqrt().max(1.0e-300);
                let converged = residual_norm <= tolerance * scale;
                if rank == 0 {
                    lowest_converged = converged && (value - last).abs() <= tolerance * value;
                }
                ritz.push((value, x, gx, hx, residual, converged));
            }
            if lowest_converged && k >= tracked {
                return Ok(lambda.sqrt());
            }
            last = lambda;
            let restart = basis.len() + tracked > max_subspace;
            let mut kept = (Vec::new(), Vec::new(), Vec::new());
            for (value, x, gx, hx, residual, converged) in ritz {
                if restart {
                    kept.0.push(x);
                    kept.1.push(gx);
                    kept.2.push(hx);
                }
                if converged {
                    continue;
                }
                // Davidson correction with the diagonal approximation
                // H ≈ Δ³, G ≈ Δ.
                let mut t = zeros();
                for &(s, a, i, gap) in &pairs {
                    let mut denominator = gap * gap * gap - value * gap;
                    if denominator.abs() < 1.0e-8 {
                        denominator = 1.0e-8_f64.copysign(denominator);
                    }
                    t[s][(a, i)] = residual[s][(a, i)] / denominator;
                }
                pending.push(t);
            }
            if restart {
                basis = kept.0;
                g_basis = kept.1;
                h_basis = kept.2;
            }
            if pending.is_empty() {
                // Every tracked root is converged but the lowest moved: one
                // more pass with the same subspace settles it.
                return Ok(lambda.sqrt());
            }
        }
        Err(GxtbError::InvalidInput(format!(
            "time-odd exchange: the lowest paired excitation did not converge to {tolerance:e} in \
             {max_iterations} iterations"
        )))
    }

    fn check(&self, w: &[Matrix]) -> Result<()> {
        if w.len() != self.channels.len() {
            return Err(GxtbError::InvalidInput(format!(
                "time-odd exchange: {} amplitude blocks for {} channels",
                w.len(),
                self.channels.len()
            )));
        }
        Ok(())
    }
}

fn dot(a: &Matrix, b: &Matrix) -> f64 {
    a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
}

fn dot_all(a: &[Matrix], b: &[Matrix]) -> f64 {
    a.iter().zip(b).map(|(x, y)| dot(x, y)).sum()
}

/// Refuse every combination the time-odd kernel does not support, with the
/// reason. `what` names the property for the message.
pub(crate) fn refuse_unsupported(
    generated: &GeneratedScfState,
    what: &str,
    iterated_basis: bool,
    post_scf_solvent: bool,
    damping: Option<f64>,
) -> Result<()> {
    let refuse = |stage: &str| -> Result<()> {
        Err(GxtbError::NotImplemented {
            feature: format!("{what} with the time-odd exchange kernel"),
            stage: stage.to_string(),
        })
    };
    if generated
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
    {
        return refuse(
            "a smeared (finite electronic temperature) reference: the odd sector is set up for \
             integer aufbau occupations, and the ensemble route keeps (A−B) diagonal",
        );
    }
    if damping.is_some() {
        return refuse(
            "the damped (retarded) response: the complex-frequency solver works with the \
             diagonal (A−B) of the real-symmetric extension and has no odd-sector operator",
        );
    }
    if iterated_basis {
        return refuse(
            "iterated q-vSZP basis charges: the basis-charge fixed point has no \
             frequency-dependent response",
        );
    }
    if post_scf_solvent {
        return refuse(
            "post-SCF CPCM-X: that route supplies only the static conductor response, and a \
             static field creates no time-odd density",
        );
    }
    Ok(())
}

/// `(A+B)` of a closed-shell reference on square-MO amplitudes: the solver's
/// operator `Δ∘U + P_ov[K[δP(U)]]`.
fn restricted_even(
    generated: &mut GeneratedScfState,
    scf_options: &crate::integrals::GeneratedScfOptions,
    propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    u: &Matrix,
) -> Result<Matrix> {
    let density = propagator.amplitudes_to_ao_density(u)?;
    let k = crate::hessian::cpscf::cpscf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        scf_options,
        &density,
    )?;
    let mo = propagator.fock_to_mo(&k)?;
    let mut out = Matrix::zeros(mo.nrows(), mo.ncols());
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            let gap = propagator.orbital_energies[a] - propagator.orbital_energies[i];
            out[(a, i)] = gap * u[(a, i)] + mo[(a, i)];
        }
    }
    Ok(out)
}

/// The lowest root of the closed-shell paired problem with `(A−B) = G`.
pub(crate) fn restricted_lowest_excitation(
    generated: &mut GeneratedScfState,
    scf_options: &crate::integrals::GeneratedScfOptions,
    propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    odd: &TimeOddExchange,
    dynamic: &super::dynamic_polarizability::DynamicPolarizabilityOptions,
) -> Result<f64> {
    let mut even = |u: &[Matrix]| -> Result<Vec<Matrix>> {
        Ok(vec![restricted_even(
            generated,
            scf_options,
            propagator,
            &u[0],
        )?])
    };
    odd.lowest_excitation(
        &mut even,
        dynamic.excitation_tolerance,
        dynamic.excitation_max_iterations,
    )
}

/// The lowest root of the open-shell paired problem with `(A−B) = G`.
pub(crate) fn unrestricted_lowest_excitation(
    generated: &mut GeneratedScfState,
    scf_options: &crate::integrals::GeneratedScfOptions,
    paired: &super::dynamic_polarizability::UnrestrictedPaired,
    odd: &TimeOddExchange,
    dynamic: &super::dynamic_polarizability::DynamicPolarizabilityOptions,
) -> Result<f64> {
    let mut even = |u: &[Matrix]| -> Result<Vec<Matrix>> {
        let densities =
            paired
                .system
                .amplitudes_to_ao_densities(&crate::hessian::cpscf_uhf::SpinPair {
                    alpha: u[0].clone(),
                    beta: u[1].clone(),
                })?;
        let (ka, kb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            scf_options,
            &paired.base[0],
            &paired.base[1],
            &densities.alpha,
            &densities.beta,
        )?;
        let mut out = Vec::with_capacity(2);
        for ((propagator, k), u) in [&paired.system.alpha, &paired.system.beta]
            .into_iter()
            .zip([ka, kb])
            .zip(u)
        {
            let mo = propagator.fock_to_mo(&k)?;
            let mut image = Matrix::zeros(mo.nrows(), mo.ncols());
            for &i in propagator.occupied() {
                for &a in propagator.virtuals() {
                    let gap = propagator.orbital_energies[a] - propagator.orbital_energies[i];
                    image[(a, i)] = gap * u[(a, i)] + mo[(a, i)];
                }
            }
            out.push(image);
        }
        Ok(out)
    };
    odd.lowest_excitation(
        &mut even,
        dynamic.excitation_tolerance,
        dynamic.excitation_max_iterations,
    )
}

/// One first-order leg's odd-sector objects in one channel.
#[derive(Clone, Debug)]
pub(crate) struct OddLeg {
    /// `Z` (square MO, `vo` block).
    pub(crate) even: Matrix,
    /// `D = ω G⁻¹ Z` (square MO, `vo` block).
    pub(crate) odd: Matrix,
    /// `A = C(Df − fDᵀ)Cᵀ`, the antisymmetric AO density of the leg.
    pub(crate) density: Matrix,
    /// `𝔉_A = w Cᵀ K_x[A] C`, the antisymmetric first-order Fock (MO).
    pub(crate) fock_mo: Matrix,
}

impl TimeOddExchange {
    /// The odd objects of one leg in channel `channel`.
    pub(crate) fn leg(&self, channel: usize, even: &Matrix, odd: &Matrix) -> Result<OddLeg> {
        let c = &self.channels[channel];
        let density = c.antisymmetric_density(odd)?;
        let fock_ao = self.kernel_ao(&density)?.scaled(c.weight);
        let fock_mo = c
            .coefficients
            .transpose_mul(&fock_ao)?
            .mul(&c.coefficients)?;
        Ok(OddLeg {
            even: even.clone(),
            odd: odd.clone(),
            density,
            fock_mo,
        })
    }

    /// The first-order SHELL CHARGES of a symmetric AO density (the total
    /// density of the leg; the unified exchange depends on the total charges).
    pub(crate) fn shell_charge_response(
        &self,
        potential: &GeneratedSccPotential,
        density: &Matrix,
    ) -> Result<Vec<f64>> {
        let populations = crate::scf::mulliken_shell_populations(
            density,
            &potential.overlap,
            &potential.ao_shell,
            potential.shells.len(),
        )?;
        Ok(populations.into_iter().map(|p| -p).collect())
    }

    /// `δK_x[A] = ∂K_x/∂q · q¹ [A]`: the unified exchange is affine in the
    /// shell charges (through the dynamic on-site λ and its RI diagonal), so
    /// the difference of two kernels is exact.
    pub(crate) fn kernel_charge_derivative(
        &self,
        potential: &GeneratedSccPotential,
        base_charges: &[f64],
        charge_response: &[f64],
        a: &Matrix,
    ) -> Result<Matrix> {
        if !self.is_active() {
            return Ok(Matrix::zeros(a.nrows(), a.ncols()));
        }
        let shifted: Vec<f64> = base_charges
            .iter()
            .zip(charge_response)
            .map(|(q, dq)| q + dq)
            .collect();
        let moved = Self::from_potential(potential, &shifted, Vec::new());
        moved.kernel_ao(a)?.sub(&self.kernel_ao(a)?)
    }
}

/// The odd-sector part of `E^{(3)}` for one channel and one slot ordering:
/// for every slot `i` with complement `(j, k)`,
///
/// ```text
///   Tr(𝔉_A^i P_A^{(jk)}) − Tr(f ε_A^i T_A^{(jk)}) + w Tr(A^j δ_iK_x[A^k]),
///   P_A^{(jk)} = D_j f Z_kᵀ − Z_k f D_jᵀ + D_k f Z_jᵀ − Z_j f D_kᵀ,
///   T_A^{(jk)} = Z_jᵀD_k − D_jᵀZ_k + Z_kᵀD_j − D_kᵀZ_j,
///   ε_A^i = [𝔉_A^i]_oo,
/// ```
///
/// the antisymmetric halves of the rotation products and of the constraint
/// cross that the symmetric Fock does not see, and the charge dependence of
/// the odd energy `E_A = Σ_c (w_c/2) Tr(P_A^c K_x(q) P_A^c)`.
/// `kernel_derivative[i]` is `δ_iK_x[·]` of slot `i`'s charge response.
pub(crate) fn beta_correction(
    odd: &TimeOddExchange,
    channel: usize,
    legs: [&OddLeg; 3],
    kernel_derivative: &mut dyn FnMut(usize, &Matrix) -> Result<Matrix>,
) -> Result<f64> {
    odd_trilinear(odd, channel, legs, [true; 3], kernel_derivative)
}

/// [`beta_correction`] with the constraint term of slot `i` kept only where
/// `multiplier_slots[i]`: the `2n+2` pairing term `ρ^{(kl)}(δx)` takes the
/// multiplier of a second-order variation `δ` as its own variable (the
/// antisymmetric half of `δΛ`, which the even assembly already contracts), so
/// its slot carries no `[𝔉_A^δ]_oo` term.
pub(crate) fn odd_trilinear(
    odd: &TimeOddExchange,
    channel: usize,
    legs: [&OddLeg; 3],
    multiplier_slots: [bool; 3],
    kernel_derivative: &mut dyn FnMut(usize, &Matrix) -> Result<Matrix>,
) -> Result<f64> {
    use super::assembly_2np1::{ASSEMBLY_2NP1, scale_columns, scale_rows, trace_ab};
    let c = &odd.channels[channel];
    let norb = c.gaps.nrows();
    let mut f = vec![0.0; norb];
    for &i in &c.occupied {
        f[i] = c.occupation;
    }
    let mut total = 0.0;
    for i in 0..3 {
        let (j, k) = match i {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let (li, lj, lk) = (legs[i], legs[j], legs[k]);
        let mut p = scale_columns(&lj.odd, &f).mul_transpose(&lk.even)?;
        p.add_assign(&scale_columns(&lk.odd, &f).mul_transpose(&lj.even)?)?;
        let antisym = p.sub(&p.transpose())?;
        total += trace_ab(&li.fock_mo, &antisym, ASSEMBLY_2NP1)?;
        if multiplier_slots[i] {
            let mut t = lj.even.transpose_mul(&lk.odd)?;
            t.add_assign(&lk.even.transpose_mul(&lj.odd)?)?;
            let t = t.sub(&t.transpose())?;
            let mut multiplier = Matrix::zeros(norb, norb);
            for &p in &c.occupied {
                for &q in &c.occupied {
                    multiplier[(p, q)] = li.fock_mo[(p, q)];
                }
            }
            total -= trace_ab(&scale_rows(&multiplier, &f), &t, ASSEMBLY_2NP1)?;
        }
        if odd.is_active() {
            let image = kernel_derivative(i, &lk.density)?;
            total += c.weight * trace_ab(&lj.density, &image, ASSEMBLY_2NP1)?;
        }
    }
    Ok(total)
}

/// The lowest root of the paired problem with `(A−B) = Δ + K⁻` for a
/// converged closed-shell or collinear open-shell state: the resonance gate
/// of every time-odd dynamic property.
pub(crate) fn lowest_excitation_of_state(
    generated: &mut GeneratedScfState,
    scf_options: &crate::integrals::GeneratedScfOptions,
    dynamic: &super::dynamic_polarizability::DynamicPolarizabilityOptions,
) -> Result<f64> {
    if generated.electronic_state.alpha_density.is_some() {
        let paired = super::dynamic_polarizability::UnrestrictedPaired::from_state(generated)?;
        let odd = TimeOddExchange::unrestricted(generated, &paired.system)?;
        unrestricted_lowest_excitation(generated, scf_options, &paired, &odd, dynamic)
    } else {
        let (propagator, _) = super::assembly_2np1::restricted_system(generated)?;
        let odd = TimeOddExchange::restricted(generated, &propagator)?;
        restricted_lowest_excitation(generated, scf_options, &propagator, &odd, dynamic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::dynamic_polarizability::{
        DynamicPolarizabilityOptions, UnrestrictedPaired, rpa_field_spectrum,
    };

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn state(force_unrestricted: bool) -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.electronic_kt = Some(0.0);
        options.scf.residual_tolerance = 1e-10;
        options.scf.density_tolerance = 1e-10;
        options.force_unrestricted = force_unrestricted;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        (generated, options)
    }

    /// Every `(channel, a, i)` pair of the odd operator.
    fn pairs(odd: &TimeOddExchange) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (s, channel) in odd.channels.iter().enumerate() {
            for &i in &channel.occupied {
                for &a in &channel.virtuals {
                    out.push((s, a, i));
                }
            }
        }
        out
    }

    /// Dense matrix of an operator on the pair space.
    fn dense(
        odd: &TimeOddExchange,
        apply: &mut dyn FnMut(&[Matrix]) -> Result<Vec<Matrix>>,
    ) -> Matrix {
        let list = pairs(odd);
        let n = list.len();
        let mut m = Matrix::zeros(n, n);
        for (col, &(s, a, i)) in list.iter().enumerate() {
            let mut v: Vec<Matrix> = odd.channels.iter().map(OddChannel::zeros).collect();
            v[s][(a, i)] = 1.0;
            let image = apply(&v).expect("apply");
            for (row, &(t, b, j)) in list.iter().enumerate() {
                m[(row, col)] = image[t][(b, j)];
            }
        }
        m
    }

    fn lowest_dense(even: &Matrix, g: &Matrix) -> f64 {
        let h = g.mul(even).unwrap().mul(g).unwrap();
        let mut hs = h.clone();
        hs.symmetrize();
        let mut gs = g.clone();
        gs.symmetrize();
        let eigen = crate::scf::generalized_symmetric_eigen(&hs, &gs).expect("pencil");
        eigen
            .values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .sqrt()
    }

    /// `G` is symmetric and positive definite, `G⁻¹` inverts it, and the
    /// Davidson root of the paired pencil equals the dense one — with the odd
    /// kernel and without it (where it must equal the RPA `ω₁`), closed shell
    /// and forced-unrestricted singlet.
    #[test]
    fn the_odd_operator_and_its_lowest_root_agree_with_dense_algebra() {
        let dynamic = DynamicPolarizabilityOptions::default();
        for force in [false, true] {
            let (mut generated, options) = state(force);
            let (odd, mut even_apply): (
                TimeOddExchange,
                Box<dyn FnMut(&mut GeneratedScfState, &[Matrix]) -> Result<Vec<Matrix>>>,
            ) = if force {
                let paired = UnrestrictedPaired::from_state(&generated).unwrap();
                let odd = TimeOddExchange::unrestricted(&generated, &paired.system).unwrap();
                let options = options.clone();
                (
                    odd,
                    Box::new(move |g: &mut GeneratedScfState, u: &[Matrix]| {
                        let densities = paired.system.amplitudes_to_ao_densities(
                            &crate::hessian::cpscf_uhf::SpinPair {
                                alpha: u[0].clone(),
                                beta: u[1].clone(),
                            },
                        )?;
                        let (ka, kb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                            &g.electronic_state,
                            &mut g.scc_potential,
                            &options,
                            &paired.base[0],
                            &paired.base[1],
                            &densities.alpha,
                            &densities.beta,
                        )?;
                        let mut out = Vec::new();
                        for ((p, k), u) in [&paired.system.alpha, &paired.system.beta]
                            .into_iter()
                            .zip([ka, kb])
                            .zip(u)
                        {
                            let mo = p.fock_to_mo(&k)?;
                            let mut image = Matrix::zeros(mo.nrows(), mo.ncols());
                            for &i in p.occupied() {
                                for &a in p.virtuals() {
                                    image[(a, i)] = (p.orbital_energies[a] - p.orbital_energies[i])
                                        * u[(a, i)]
                                        + mo[(a, i)];
                                }
                            }
                            out.push(image);
                        }
                        Ok(out)
                    }),
                )
            } else {
                let (propagator, _) =
                    crate::response::assembly_2np1::restricted_system(&generated).unwrap();
                let odd = TimeOddExchange::restricted(&generated, &propagator).unwrap();
                let options = options.clone();
                (
                    odd,
                    Box::new(move |g: &mut GeneratedScfState, u: &[Matrix]| {
                        Ok(vec![restricted_even(g, &options, &propagator, &u[0])?])
                    }),
                )
            };
            assert!(odd.is_active());
            let even = dense(&odd, &mut |u| even_apply(&mut generated, u));
            let g = dense(&odd, &mut |u| odd.apply(u));
            let n = g.nrows();
            let asym = (0..n)
                .flat_map(|r| (0..n).map(move |c| (r, c)))
                .map(|(r, c)| (g[(r, c)] - g[(c, r)]).abs())
                .fold(0.0, f64::max);
            assert!(asym < 1e-12 * g.max_abs(), "G asymmetry {asym:e}");
            let mut diagonal = Matrix::zeros(n, n);
            for (k, &(s, a, i)) in pairs(&odd).iter().enumerate() {
                diagonal[(k, k)] = odd.channels[s].gaps[(a, i)];
            }
            let dense_odd = lowest_dense(&even, &g);
            let dense_even = lowest_dense(&even, &diagonal);
            let mut apply_even = |u: &[Matrix]| even_apply(&mut generated, u);
            let davidson = odd.lowest_excitation(&mut apply_even, 1e-10, 300).unwrap();
            // G⁻¹ inverts G.
            let mut probe: Vec<Matrix> = odd.channels.iter().map(OddChannel::zeros).collect();
            for (k, &(s, a, i)) in pairs(&odd).iter().enumerate() {
                probe[s][(a, i)] = ((k * 37 % 11) as f64 - 5.0) / 7.0;
            }
            let back = odd.apply(&odd.solve(&probe).unwrap()).unwrap();
            let inverse_error = back
                .iter()
                .zip(&probe)
                .map(|(x, y)| x.sub(y).unwrap().max_abs())
                .fold(0.0, f64::max);
            eprintln!(
                "force_unrestricted={force}: ω₁ dense odd {dense_odd:.10} Davidson {davidson:.10}, dense even {dense_even:.10}, G⁻¹G−1 {inverse_error:.2e}"
            );
            assert!(inverse_error < 1e-10);
            assert!(
                (dense_odd - davidson).abs() < 1e-8,
                "{dense_odd} vs {davidson}"
            );
            if !force {
                let rpa = rpa_field_spectrum(&mut generated, &options, 1, &dynamic).unwrap();
                eprintln!("RPA ω₁ {:.10}", rpa.omegas[0]);
                assert!((rpa.omegas[0] - dense_even).abs() < 1e-7);
            }
        }
    }
}

/// `D_a f Z_bᵀ − Z_b f D_aᵀ + D_b f Z_aᵀ − Z_a f D_bᵀ` (MO): the antisymmetric
/// half of the rotation product `X_a f Y_bᵀ + X_b f Y_aᵀ` of two signed legs.
pub(crate) fn pair_cross_core(
    z_a: &Matrix,
    d_a: &Matrix,
    z_b: &Matrix,
    d_b: &Matrix,
    f: &[f64],
) -> Result<Matrix> {
    use super::assembly_2np1::scale_columns;
    let mut p = scale_columns(d_a, f).mul_transpose(z_b)?;
    p.add_assign(&scale_columns(d_b, f).mul_transpose(z_a)?)?;
    p.sub(&p.transpose())
}

/// The antisymmetric half `Z_aᵀD_b − D_bᵀZ_a + Z_bᵀD_a − D_aᵀZ_b` of the
/// constraint cross `Y_aᵀX_b + Y_bᵀX_a`.
pub(crate) fn constraint_cross(
    z_a: &Matrix,
    d_a: &Matrix,
    z_b: &Matrix,
    d_b: &Matrix,
) -> Result<Matrix> {
    let mut t = z_a.transpose_mul(d_b)?;
    t.add_assign(&z_b.transpose_mul(d_a)?)?;
    t.sub(&t.transpose())
}

impl TimeOddExchange {
    /// The shell potential `∂E_x(iA)/∂q` of the unified exchange at the
    /// purely imaginary density `iA` (zero without a unified exchange).
    fn odd_shell_potential(
        &self,
        potential: &GeneratedSccPotential,
        shell_charges: &[f64],
        a: &Matrix,
    ) -> Result<Vec<f64>> {
        let Some(inputs) = crate::magnetic::scf_complex::exchange_inputs(potential, shell_charges)
        else {
            return Ok(vec![0.0; potential.shells.len()]);
        };
        let n = a.nrows();
        let mut density = ComplexMatrix::zeros(n, n);
        density.im = a.clone();
        let exchange = complex_unified_exchange(
            &density,
            &self.metric,
            &inputs.kernel.g_shell,
            &inputs.kernel.k_atom,
            &inputs.kernel.shell_lambda,
            &inputs.kernel.ri,
            &self.ao_shell,
            &inputs.kernel.ao_atom,
        )?;
        Ok(crate::magnetic::scf_complex::exchange_lambda_response_potential(&inputs, &exchange))
    }

    /// The SYMMETRIC second-order Fock that the odd energy adds through the
    /// charge dependence of the exchange, for the antisymmetric first-order
    /// densities `a`, `b` of one channel (AO, weight included):
    /// `∂²/∂ε_a∂ε_b [∂E_A/∂P_sym]`. The ket/bra continuation `A → −iA` of a
    /// term quadratic in the imaginary density flips its sign, so this is
    /// MINUS the production shell potential of the cross term.
    pub(crate) fn symmetric_cross_fock(
        &self,
        channel: usize,
        potential: &GeneratedSccPotential,
        shell_charges: &[f64],
        a: &Matrix,
        b: &Matrix,
    ) -> Result<Matrix> {
        let n = a.nrows();
        let mut out = Matrix::zeros(n, n);
        if !self.is_active() {
            return Ok(out);
        }
        let mut sum = a.clone();
        sum.add_assign(b)?;
        let v_sum = self.odd_shell_potential(potential, shell_charges, &sum)?;
        let v_a = self.odd_shell_potential(potential, shell_charges, a)?;
        let v_b = self.odd_shell_potential(potential, shell_charges, b)?;
        let weight = self.channels[channel].weight;
        let cross: Vec<f64> = v_sum
            .iter()
            .zip(&v_a)
            .zip(&v_b)
            .map(|((s, x), y)| -weight * (s - x - y))
            .collect();
        crate::scf::add_shell_potential_to_ao(
            &mut out,
            &potential.overlap,
            &potential.ao_shell,
            &cross,
        )?;
        Ok(out)
    }
}

/// The time-odd objects of one second-order pair `(a, b)` of two dynamic
/// legs in one channel (`response::second_order` consumes them).
pub(crate) struct OddPair<'a> {
    pub(crate) odd: &'a TimeOddExchange,
    pub(crate) channel: usize,
    pub(crate) leg_a: &'a OddLeg,
    pub(crate) leg_b: &'a OddLeg,
    /// [`TimeOddExchange::symmetric_cross_fock`] of the two legs (AO).
    pub(crate) symmetric_fock_ao: Matrix,
    /// `δ_aK_x[A^b] + δ_bK_x[A^a]` (AO, unweighted).
    pub(crate) kernel_derivative_ao: Matrix,
}

impl OddPair<'_> {
    fn f(&self) -> Vec<f64> {
        self.odd.channels[self.channel].occupations()
    }

    fn occupied_block(&self, m: &Matrix) -> Matrix {
        let c = &self.odd.channels[self.channel];
        let mut out = Matrix::zeros(m.nrows(), m.ncols());
        for &i in &c.occupied {
            for &j in &c.occupied {
                out[(i, j)] = m[(i, j)];
            }
        }
        out
    }

    fn vo_block(&self, m: &Matrix) -> Matrix {
        self.odd.channels[self.channel].mask(m)
    }

    /// What the antisymmetric first-order Focks add to the EVEN (half-sum)
    /// right-hand side: `−(𝔉_A^a D_b + 𝔉_A^b D_a) + D_a [𝔉_A^b]_oo + D_b [𝔉_A^a]_oo`
    /// on the `vo` block (the half-sum of the ket and bra equations, whose
    /// bra row carries `𝔉ᵀ = 𝔉_S − 𝔉_A`).
    pub(crate) fn even_source(
        &self,
        _propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    ) -> Result<Matrix> {
        let (a, b) = (self.leg_a, self.leg_b);
        let mut m = a.fock_mo.mul(&b.odd)?;
        m.add_assign(&b.fock_mo.mul(&a.odd)?)?;
        let mut out = m.scaled(-1.0);
        out.add_assign(&a.odd.mul(&self.occupied_block(&b.fock_mo))?)?;
        out.add_assign(&b.odd.mul(&self.occupied_block(&a.fock_mo))?)?;
        Ok(self.vo_block(&out))
    }

    /// The antisymmetric core of the KNOWN part of `P_A^{(ab)}` (MO): the
    /// cross of the legs plus the closed-form odd `oo` block
    /// `D^{(ab)}_oo = −½ (Z_aᵀD_b − D_bᵀZ_a + Z_bᵀD_a − D_aᵀZ_b)`.
    fn known_core(&self) -> Result<Matrix> {
        let (a, b) = (self.leg_a, self.leg_b);
        let f = self.f();
        let mut core = pair_cross_core(&a.even, &a.odd, &b.even, &b.odd, &f)?;
        let t = constraint_cross(&a.even, &a.odd, &b.even, &b.odd)?;
        let d_oo = self.occupied_block(&t).scaled(-0.5);
        core.add_assign(&self.odd.channels[self.channel].antisymmetric_core(&d_oo))?;
        Ok(core)
    }

    /// `w Cᵀ(K_x[C core Cᵀ] + δK)C` (MO).
    fn fock_of_core(&self, core: &Matrix) -> Result<Matrix> {
        let channel = &self.odd.channels[self.channel];
        let density = channel.core_to_antisymmetric_ao(core)?;
        let mut k = self.odd.kernel_ao(&density)?;
        k.add_assign(&self.kernel_derivative_ao)?;
        let c = &channel.coefficients;
        Ok(c.transpose_mul(&k)?.mul(c)?.scaled(channel.weight))
    }

    /// What the antisymmetric Focks add to the ODD (half-difference) source:
    /// `y_A − a_known` with
    /// `y_A = −(𝔉_A^a Z_b + 𝔉_A^b Z_a) + Z_a [𝔉_A^b]_oo + Z_b [𝔉_A^a]_oo` and
    /// `a_known` the `vo` block of the antisymmetric second-order Fock of the
    /// known part of `P_A^{(ab)}` (the unknown `D^{(ab)}_vo` part is `K⁻`,
    /// inside `(A−B)`).
    pub(crate) fn odd_source(
        &self,
        _propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    ) -> Result<Matrix> {
        let (a, b) = (self.leg_a, self.leg_b);
        let mut m = a.fock_mo.mul(&b.even)?;
        m.add_assign(&b.fock_mo.mul(&a.even)?)?;
        let mut out = m.scaled(-1.0);
        out.add_assign(&a.even.mul(&self.occupied_block(&b.fock_mo))?)?;
        out.add_assign(&b.even.mul(&self.occupied_block(&a.fock_mo))?)?;
        out.add_scaled_assign(&self.fock_of_core(&self.known_core()?)?, -1.0)?;
        Ok(self.vo_block(&out))
    }

    /// The full antisymmetric second-order Fock `𝔉_A^{(ab)}` (MO) once the odd
    /// rotation `D^{(ab)}` (vo and oo) is known.
    pub(crate) fn second_order_fock_mo(&self, odd_rotation: &Matrix) -> Result<Matrix> {
        let (a, b) = (self.leg_a, self.leg_b);
        let f = self.f();
        let mut core = pair_cross_core(&a.even, &a.odd, &b.even, &b.odd, &f)?;
        core.add_assign(&self.odd.channels[self.channel].antisymmetric_core(odd_rotation))?;
        self.fock_of_core(&core)
    }
}

/// The antisymmetric `UU` block of two slot legs: `A_UU^{(ij)}` (AO) and its
/// image `w K_x[A_UU^{(ij)}]`.
pub(crate) struct OddUuBlock {
    pub(crate) density: Matrix,
    pub(crate) image: Matrix,
}

impl TimeOddExchange {
    /// [`OddUuBlock`] of two legs of channel `channel`.
    pub(crate) fn uu_block(&self, channel: usize, i: &OddLeg, j: &OddLeg) -> Result<OddUuBlock> {
        let c = &self.channels[channel];
        let core = pair_cross_core(&i.even, &i.odd, &j.even, &j.odd, &c.occupations())?;
        let density = c.core_to_antisymmetric_ao(&core)?;
        let image = self.kernel_ao(&density)?.scaled(c.weight);
        Ok(OddUuBlock { density, image })
    }
}

/// What the odd energy `E_A` adds to `E^{(abcd)}` in one channel (the `2n+2`
/// theorem of `assembly_2np2` applied to `E_A`, which is linear in the
/// Lagrangian):
///
/// ```text
///   L_A,xxxx = Σ_3 Tr(A_UU^{(ij)} wK[A_UU^{(kl)}])
///            + Σ_12 w Tr(A^y δ_xK[A_UU^{(zw)}]) + Σ_6 w Tr(A^z δK[q_UU^{(xy)}] A^w),
///   Σ_3 ρ_A^{(kl)}(x^{(ij)})  (odd_trilinear on (k, l, δ) without the δ
///                              constraint term, which δΛ carries),
/// ```
///
/// with `A^x` the antisymmetric density of leg `x`, `q^x` its charge
/// response, `A_UU`/`q_UU` the antisymmetric / charge parts of the
/// first-order rotation products, and `δ` the variation of each pairing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gamma_correction(
    odd: &TimeOddExchange,
    channel: usize,
    potential: &GeneratedSccPotential,
    base_charges: &[f64],
    legs: [&OddLeg; 4],
    leg_charges: [&[f64]; 4],
    uu: [&OddUuBlock; 6],
    uu_charges: [&[f64]; 6],
    variations: [(&OddLeg, &[f64]); 3],
) -> Result<f64> {
    use super::assembly_2np1::{ASSEMBLY_2NP2, trace_ab};
    use super::assembly_2np2::{PAIRINGS, SLOT_PAIRS};
    if !odd.is_active() {
        // Without a unified exchange E_A vanishes identically.
        return Ok(0.0);
    }
    let weight = odd.channels[channel].weight;
    let position = |i: usize, j: usize| -> usize {
        SLOT_PAIRS
            .iter()
            .position(|((a, b), _)| (*a, *b) == (i.min(j), i.max(j)))
            .expect("a slot pair")
    };
    let delta = |q: &[f64], a: &Matrix| -> Result<Matrix> {
        odd.kernel_charge_derivative(potential, base_charges, q, a)
    };
    let mut total = 0.0;
    // L_A,xxxx: the three pairings of the antisymmetric UU blocks.
    for pairing in &PAIRINGS {
        let (i, j) = pairing[0];
        let (k, l) = pairing[1];
        total += trace_ab(
            &uu[position(i, j)].density,
            &uu[position(k, l)].image,
            ASSEMBLY_2NP2,
        )?;
    }
    // One leg's charge response, one leg's density, the complementary UU.
    for x in 0..4 {
        for y in 0..4 {
            if y == x {
                continue;
            }
            let rest: Vec<usize> = (0..4).filter(|s| *s != x && *s != y).collect();
            let image = delta(leg_charges[x], &uu[position(rest[0], rest[1])].density)?;
            total += weight * trace_ab(&legs[y].density, &image, ASSEMBLY_2NP2)?;
        }
    }
    // A UU charge response between the two complementary leg densities.
    for (p, ((x, y), (z, w))) in SLOT_PAIRS.iter().enumerate() {
        let _ = (x, y);
        let image = delta(uu_charges[p], &legs[*w].density)?;
        total += weight * trace_ab(&legs[*z].density, &image, ASSEMBLY_2NP2)?;
    }
    // The three pairing terms ρ_A^{(kl)}(x^{(ij)}).
    for (p, pairing) in PAIRINGS.iter().enumerate() {
        let (k, l) = pairing[1];
        let (variation, variation_charges) = variations[p];
        let charges = [leg_charges[k], leg_charges[l], variation_charges];
        let mut derivative =
            |slot: usize, density: &Matrix| -> Result<Matrix> { delta(charges[slot], density) };
        total += odd_trilinear(
            odd,
            channel,
            [legs[k], legs[l], variation],
            [true, true, false],
            &mut derivative,
        )?;
    }
    Ok(total)
}
