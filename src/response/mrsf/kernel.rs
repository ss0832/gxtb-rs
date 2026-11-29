// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The spin-flip kernel `K_SF` of MRSF-g-xTB (theory §31.3, the spin-flip kernel).
//!
//! An α→β flip is carried by a real transverse AO density `T = δP^{βα}`
//! (row β, column α; `δP^{αβ} = Tᵀ`, `δP^{αα} = δP^{ββ} = 0`). Because
//! `δn = 0` and `δm_z = 0` as matrices, every charge-family kernel is silent
//! and exactly two legs act (theory 15.44):
//!
//! ```text
//!   K_SF[T] = K^{NC}[T] + δF_spin^{βα}[T]     (covariant, the default)
//!   K_SF[T] = K^{NC}[T]                       (exchange-only)
//! ```
//!
//! both from the gated non-collinear routines of [`crate::spin::noncollinear`]
//! with the Mulliken shell charges of the REFERENCE (ROKS) density — the
//! `λ(q)`, `ri(q)` of the exchange stage are evaluated there, which is exact
//! rather than an approximation because the flip does not move `q`.
//!
//! The collinear reading (theory §31.3) is the independent second route the
//! gates compare against: `K_SF[T_s] = ½(δF^α − δF^β)` of the collinear UCPHF
//! kernel at `(δP^α, δP^β) = (T_s, −T_s)` (minus the spin-polarization
//! channel `W[2T_s]` in the exchange-only mode), and `K^{NC}[T_a] = −2
//! anti(K₁[T_a])` with `K₁` the trace-pairing exchange of the crate's
//! `response::kernel` module. The projection matters: `K₁` keeps the symmetric
//! part the stage's one plain transpose read produces from an antisymmetric
//! input, `K^{NC}` (transpose-covariant) drops it; the quadratic forms agree,
//! `⟨A, K^{NC}[A]⟩ = −2⟨A, K₁[A]⟩`.
//!
//! **Four-index reading.** `𝒦(a,b;c,d) := C_aᵀ K_SF[C_c C_dᵀ] C_b`. The
//! kernel is self-adjoint in the Frobenius pairing and transpose-covariant
//! (`K_SF[Tᵀ] = K_SF[T]ᵀ`), which gives `𝒦(a,b;c,d) = 𝒦(c,d;a,b) =
//! 𝒦(b,a;d,c)` and nothing more (both gated). MRSF reads every two-electron
//! quantity through `(ac|db)_eff := −𝒦(a,b;c,d)`.

use crate::error::Result;
use crate::integrals::GeneratedSccPotential;
use crate::matrix::Matrix;
use crate::scf::mulliken_shell_charges;
use crate::spin::noncollinear::{
    ComplexBlock, ExchangePairing, SpinBlockDensity, noncollinear_exchange,
    noncollinear_spin_energy_and_fock,
};

/// Which spin-flip kernel (theory §31).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SfKernelMode {
    /// `K^{NC}` plus the transverse spin-polarization kernel `W`: the
    /// SU(2)-covariant response, with the exact Goldstone identity (§31.6).
    #[default]
    Covariant,
    /// `K^{NC}` alone. The Goldstone identity fails by design (the transverse
    /// `W` is absent); §31.13 gates the exact statement that replaces it.
    ExchangeOnly,
}

/// `K_SF` at one reference density.
pub struct SfKernel<'a> {
    potential: &'a GeneratedSccPotential,
    shell_charges: Vec<f64>,
    mode: SfKernelMode,
}

impl<'a> SfKernel<'a> {
    /// The kernel at the reference spin densities `(P^α, P^β)` — for MRSF the
    /// ROKS ones; `potential` is the generated state's (geometry-only tables).
    ///
    /// # Errors
    /// Shape mismatches in the Mulliken charges.
    pub fn new(
        potential: &'a GeneratedSccPotential,
        reference_alpha: &Matrix,
        reference_beta: &Matrix,
        mode: SfKernelMode,
    ) -> Result<Self> {
        let mut total = reference_alpha.clone();
        total.add_assign(reference_beta)?;
        let shell_charges = mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        Ok(Self {
            potential,
            shell_charges,
            mode,
        })
    }

    /// The mode the kernel was built in.
    pub fn mode(&self) -> SfKernelMode {
        self.mode
    }

    /// `K_SF[T]` for a real transverse AO density `T = δP^{βα}`.
    ///
    /// # Errors
    /// Anything the non-collinear exchange or spin routines return.
    pub fn apply(&self, t: &Matrix) -> Result<Matrix> {
        let n = t.nrows();
        let density = SpinBlockDensity {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::real(t.transpose()),
            ba: ComplexBlock::real(t.clone()),
            bb: ComplexBlock::zeros(n),
        };
        let mut out = Matrix::zeros(n, n);
        if let Some(exchange) = noncollinear_exchange(
            self.potential,
            &self.shell_charges,
            &density,
            ExchangePairing::ChainTrace,
        )? {
            out.add_assign(&exchange.fock.ba.re)?;
        }
        if self.mode == SfKernelMode::Covariant
            && let Some(spin) = noncollinear_spin_energy_and_fock(self.potential, &density)?
        {
            out.add_assign(&spin.fock.ba.re)?;
        }
        Ok(out)
    }

    /// The Mulliken shell charges of the reference (the `q` of `λ(q)`,
    /// `ri(q)`); read by the gradient's stage-formula gate.
    #[cfg(test)]
    pub(crate) fn shell_charges(&self) -> &[f64] {
        &self.shell_charges
    }

    /// `∂⟨T, K_SF[T]⟩/∂P_ref` (AO, the same for both spins; theory §31.9's
    /// `g_SF`). `K_SF` depends on the reference only through `λ(q)` and
    /// `ri(q)` of the exchange stage (the transverse `W` is a parameter
    /// table), and the exchange energy of the transverse density is
    /// `E_x^{NC} = ⟨T, K^{NC}[T]⟩`, so this is the non-collinear exchange's
    /// own level-shift Fock `Σ_s (∂E_x/∂λ)(∂λ/∂q_s)(∂q_s/∂P)` at that density.
    /// The bilinear `∂⟨L, K_SF[B]⟩/∂P_ref` is the polarization
    /// `¼(g(L + B) − g(L − B))`.
    ///
    /// # Errors
    /// Anything the non-collinear exchange returns.
    pub(crate) fn reference_response(&self, t: &Matrix) -> Result<Matrix> {
        let n = t.nrows();
        let density = SpinBlockDensity {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::real(t.transpose()),
            ba: ComplexBlock::real(t.clone()),
            bb: ComplexBlock::zeros(n),
        };
        Ok(noncollinear_exchange(
            self.potential,
            &self.shell_charges,
            &density,
            ExchangePairing::ChainTrace,
        )?
        .map(|exchange| exchange.lambda_response_fock)
        .unwrap_or_else(|| Matrix::zeros(n, n)))
    }

    /// `E_x^{NC}` of the transverse density `T` (a gate of the identity
    /// `E_x^{NC} = ⟨T, K^{NC}[T]⟩` that [`Self::reference_response`] rests on).
    ///
    /// # Errors
    /// Anything the non-collinear exchange returns.
    #[cfg(test)]
    pub(crate) fn transverse_exchange_energy(&self, t: &Matrix) -> Result<f64> {
        let n = t.nrows();
        let density = SpinBlockDensity {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::real(t.transpose()),
            ba: ComplexBlock::real(t.clone()),
            bb: ComplexBlock::zeros(n),
        };
        Ok(noncollinear_exchange(
            self.potential,
            &self.shell_charges,
            &density,
            ExchangePairing::ChainTrace,
        )?
        .map_or(0.0, |exchange| exchange.energy))
    }

    /// `𝒦(a,b;c,d) = C_aᵀ K_SF[C_c C_dᵀ] C_b` for AO column vectors.
    ///
    /// # Errors
    /// As [`Self::apply`].
    pub fn four_index(&self, a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Result<f64> {
        let n = c.len();
        let mut t = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                t[(mu, nu)] = c[mu] * d[nu];
            }
        }
        let k = self.apply(&t)?;
        let kb = k.mul_vec(b)?;
        Ok(a.iter().zip(kb.iter()).map(|(x, y)| x * y).sum())
    }
}

/// `K_x[T] = −⅛(stage[T] + stage^⋆[T] + stage[Tᵀ]ᵀ + stage^⋆[Tᵀ]ᵀ)`: the
/// non-collinear exchange action on a real transverse density (theory
/// 15.15, the `P^{βα}` block with `P^{αβ} = Tᵀ`), on explicit stage tables.
/// With the production tables this is `K^{NC}[T]`; with Taylor-coefficient
/// tables it is a term of the kernel's exact derivative expansion.
///
/// # Errors
/// Shape mismatches in the stage map.
pub(crate) fn stage_action(
    t: &Matrix,
    tables: &crate::response::strain_frozen::StageTables,
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    let stage = |x: &Matrix| -> Result<Matrix> {
        crate::formula::fock::kfock_stage(
            x,
            &tables.overlap,
            &tables.g_shell,
            &tables.k_atom,
            &tables.lambda,
            &tables.ri,
            ao_shell,
            ao_atom,
        )
    };
    let adjoint = |x: &Matrix| -> Result<Matrix> {
        Ok(crate::formula::fock::kfock_stage_density_adjoint(
            x,
            &tables.overlap,
            &tables.g_shell,
            &tables.k_atom,
            &tables.lambda,
            &tables.ri,
            ao_shell,
            ao_atom,
        )?
        .transpose())
    };
    let transposed = t.transpose();
    let mut out = stage(t)?;
    out.add_assign(&adjoint(t)?)?;
    out.add_assign(&stage(&transposed)?.transpose())?;
    out.add_assign(&adjoint(&transposed)?.transpose())?;
    Ok(out.scaled(-0.125))
}

/// The transverse spin-polarization action `(v_μ + v_ν) S_μν`, `v = W m(T_s)`
/// on the metric `overlap` (the covariant half of `K_SF`, symmetric part only).
fn spin_action(
    t: &Matrix,
    overlap: &Matrix,
    coupling: &[f64],
    ao_shell: &[usize],
    nshell: usize,
) -> Result<Matrix> {
    let (t_s, _) = crate::response::kernel::split_symmetric_antisymmetric(t);
    let m = crate::scf::mulliken_shell_populations(&t_s, overlap, ao_shell, nshell)?;
    let mut v = vec![0.0; nshell];
    for l in 0..nshell {
        for lp in 0..nshell {
            v[l] += coupling[l * nshell + lp] * m[lp];
        }
    }
    let n = t.nrows();
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            out[(mu, nu)] = (v[ao_shell[mu]] + v[ao_shell[nu]]) * overlap[(mu, nu)];
        }
    }
    Ok(out)
}

/// The maps a kernel-table expansion needs besides the tables.
pub(crate) struct StageMaps<'a> {
    pub(crate) ao_shell: &'a [usize],
    pub(crate) ao_atom: &'a [usize],
    pub(crate) nshell: usize,
    pub(crate) coupling: Option<&'a [f64]>,
    pub(crate) covariant: bool,
}

/// `K_SF[T]` on the value tables (the frame's expansion point).
///
/// # Errors
/// As [`stage_action`].
pub(crate) fn kernel_from_tables(
    t: &Matrix,
    base: &crate::response::strain_frozen::StageTables,
    maps: &StageMaps<'_>,
) -> Result<Matrix> {
    let mut out = stage_action(t, base, maps.ao_shell, maps.ao_atom)?;
    if maps.covariant
        && let Some(coupling) = maps.coupling
    {
        out.add_assign(&spin_action(
            t,
            &base.overlap,
            coupling,
            maps.ao_shell,
            maps.nshell,
        )?)?;
    }
    Ok(out)
}

/// The first derivative of `K_SF[T]` at fixed `T` along one Jet direction,
/// from the value tables `base` and the first-order tables `first`: the
/// stage is a homogeneous quadratic in `S` and linear in `(γ, κ, λ, ri)`, so
///
/// ```text
///   ∂K_x[T] = ½(K_x[T; S+S¹, Λ] − K_x[T; S−S¹, Λ]) + K_x[T; S, Λ¹]
/// ```
///
/// exactly (the polarization of a quadratic, not a difference quotient),
/// plus the spin part `(v¹_μ + v¹_ν)S + (v_μ + v_ν)S¹` (`v¹ = W m(T_s; S¹)`).
///
/// # Errors
/// As [`stage_action`].
pub(crate) fn kernel_leg_derivative(
    t: &Matrix,
    base: &crate::response::strain_frozen::StageTables,
    first: &crate::response::strain_frozen::StageTables,
    maps: &StageMaps<'_>,
) -> Result<Matrix> {
    let with_overlap = |overlap: Matrix| crate::response::strain_frozen::StageTables {
        overlap,
        g_shell: base.g_shell.clone(),
        k_atom: base.k_atom.clone(),
        lambda: base.lambda.clone(),
        ri: base.ri.clone(),
    };
    let mut plus = base.overlap.clone();
    plus.add_assign(&first.overlap)?;
    let mut minus = base.overlap.clone();
    minus.add_scaled_assign(&first.overlap, -1.0)?;
    let mut out = stage_action(t, &with_overlap(plus), maps.ao_shell, maps.ao_atom)?;
    out.add_scaled_assign(
        &stage_action(t, &with_overlap(minus), maps.ao_shell, maps.ao_atom)?,
        -1.0,
    )?;
    let mut out = out.scaled(0.5);
    let kernel_first = crate::response::strain_frozen::StageTables {
        overlap: base.overlap.clone(),
        g_shell: first.g_shell.clone(),
        k_atom: first.k_atom.clone(),
        lambda: first.lambda.clone(),
        ri: first.ri.clone(),
    };
    out.add_assign(&stage_action(
        t,
        &kernel_first,
        maps.ao_shell,
        maps.ao_atom,
    )?)?;
    if maps.covariant
        && let Some(coupling) = maps.coupling
    {
        let (t_s, _) = crate::response::kernel::split_symmetric_antisymmetric(t);
        let nshell = maps.nshell;
        let m0 =
            crate::scf::mulliken_shell_populations(&t_s, &base.overlap, maps.ao_shell, nshell)?;
        let m1 =
            crate::scf::mulliken_shell_populations(&t_s, &first.overlap, maps.ao_shell, nshell)?;
        let mut v0 = vec![0.0; nshell];
        let mut v1 = vec![0.0; nshell];
        for l in 0..nshell {
            for lp in 0..nshell {
                v0[l] += coupling[l * nshell + lp] * m0[lp];
                v1[l] += coupling[l * nshell + lp] * m1[lp];
            }
        }
        let n = t.nrows();
        for mu in 0..n {
            for nu in 0..n {
                let (s0, s1) = (base.overlap[(mu, nu)], first.overlap[(mu, nu)]);
                out[(mu, nu)] += (v1[maps.ao_shell[mu]] + v1[maps.ao_shell[nu]]) * s0
                    + (v0[maps.ao_shell[mu]] + v0[maps.ao_shell[nu]]) * s1;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_reference};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn twisted_ethylene() -> Molecule {
        let a = 1.8897261246257702;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 1.40 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.92 * a, 1.96 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -0.92 * a, 1.96 * a],
                },
            ],
            0,
            3,
        )
        .expect("ethylene")
    }

    fn noise_matrix(n: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                m[(r, c)] = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            }
        }
        m
    }

    fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
        a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
    }

    fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
        a.data()
            .iter()
            .zip(b.data())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// Gates of theory §31.13 (kernel), on the ROKS reference of twisted
    /// ethylene, both modes:
    ///
    /// - (a) the non-collinear route equals the collinear one,
    ///   `½(δF^α − δF^β)[(T_s, −T_s)] (− W[2T_s]) − 2 anti(K₁[T_a])`;
    /// - (b) `K^{NC}[T_a] = −2 anti(K₁[T_a])` on a purely antisymmetric `T`
    ///   (`K₁` itself keeps a symmetric part: it is not transpose-covariant);
    /// - (c) self-adjointness `⟨A, K[B]⟩ = ⟨K[A], B⟩`;
    /// - (d) transpose covariance `K[Tᵀ] = K[T]ᵀ`, and the four-index
    ///   symmetries it implies.
    ///
    /// The collinear SUM `½(δF^α + δF^β)` against `G(m_ref, T_s)` (the
    /// independent `g_SF` gate of review point 1) belongs to the MRSF gradient, where `g_SF`
    /// is built.
    #[test]
    fn the_spin_flip_kernel_is_the_collinear_kernel_read_transversally() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        let (mut generated, reference) = restricted_open_shell_reference(
            &calculator,
            &twisted_ethylene(),
            &options,
            1.0e-8,
            RoksDriver::Both,
        )
        .expect("ROKS");
        let n = reference.coefficients.nrows();
        let t = noise_matrix(n, 5);
        let (t_s, t_a) = crate::response::kernel::split_symmetric_antisymmetric(&t);
        let minus_t_s = t_s.scaled(-1.0);
        let (k_alpha, k_beta) = crate::integrals::roks::collinear_kernel_at_reference(
            &mut generated,
            &reference,
            &t_s,
            &minus_t_s,
        )
        .expect("collinear kernel");
        let mut collinear_symmetric = k_alpha.clone();
        collinear_symmetric
            .add_scaled_assign(&k_beta, -1.0)
            .expect("difference");
        let collinear_symmetric = collinear_symmetric.scaled(0.5);
        let potential = &generated.scc_potential;
        let mut total = reference.alpha_density.clone();
        total.add_assign(&reference.beta_density).expect("total");
        let q = mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("charges");
        // K₁ is NOT transpose-covariant: `stage` has one plain transpose read,
        // so `(stage + stage^⋆)[T_a]` keeps a symmetric part, which K^{NC}
        // drops. The identity is on the antisymmetric projection.
        let k1_full = crate::response::kernel::exchange_direct_kernel_general(potential, &q, &t_a)
            .expect("K1")
            .expect("the unified exchange is on");
        let (_, k1_a) = crate::response::kernel::split_symmetric_antisymmetric(&k1_full);
        let spin_2ts = match potential.spin_coupling.as_ref() {
            Some(coupling) => crate::hessian::cpscf_kernel_misc::spin_polarization_kernel(
                coupling,
                &potential.overlap,
                &potential.ao_shell,
                potential.reference_shell_populations.len(),
                &t_s.scaled(2.0),
            )
            .expect("W"),
            None => Matrix::zeros(n, n),
        };
        for mode in [SfKernelMode::Covariant, SfKernelMode::ExchangeOnly] {
            let kernel = SfKernel::new(
                potential,
                &reference.alpha_density,
                &reference.beta_density,
                mode,
            )
            .expect("kernel");
            // (a) the two routes.
            let noncollinear = kernel.apply(&t).expect("K_SF");
            let mut collinear = collinear_symmetric.clone();
            if mode == SfKernelMode::ExchangeOnly {
                collinear
                    .add_scaled_assign(&spin_2ts, -1.0)
                    .expect("minus W");
            }
            collinear
                .add_scaled_assign(&k1_a, -2.0)
                .expect("antisymmetric");
            let scale = noncollinear.max_abs();
            let routes = max_diff(&noncollinear, &collinear);
            // (b) the antisymmetric half alone.
            let antisymmetric = kernel.apply(&t_a).expect("K_SF[T_a]");
            let k1_route = k1_a.scaled(-2.0);
            let anti = max_diff(&antisymmetric, &k1_route);
            // (c) self-adjointness, (d) transpose covariance.
            let b = noise_matrix(n, 9);
            let kb = kernel.apply(&b).expect("K[B]");
            let adjoint = (frobenius(&t, &kb) - frobenius(&noncollinear, &b)).abs();
            let transposed = kernel.apply(&t.transpose()).expect("K[Tᵀ]");
            let covariance = max_diff(&transposed, &noncollinear.transpose());
            eprintln!(
                "MRSF the spin-flip kernel {mode:?}: |NC - collinear| {routes:.3e} (scale {scale:.3e}); \
                 |K[T_a] + 2 anti K1[T_a]| {anti:.3e} (scale {:.3e}); self-adjointness {adjoint:.3e} \
                 (scale {:.3e}); |K[T^T] - K[T]^T| {covariance:.3e}",
                antisymmetric.max_abs(),
                frobenius(&t, &kb).abs()
            );
            assert!(scale > 1.0e-3, "{mode:?}: vacuous kernel");
            assert!(
                antisymmetric.max_abs() > 1.0e-4,
                "{mode:?}: vacuous antisymmetric half"
            );
            assert!(routes <= 1.0e-10 * scale, "{mode:?}: the two routes differ");
            assert!(
                anti <= 1.0e-10 * antisymmetric.max_abs(),
                "{mode:?}: K_NC[T_a] = -2 anti K1[T_a]"
            );
            assert!(
                adjoint <= 1.0e-10 * frobenius(&t, &kb).abs().max(1.0e-3),
                "{mode:?}: adjoint"
            );
            assert!(
                covariance <= 1.0e-10 * scale,
                "{mode:?}: transpose covariance"
            );
            // The four-index symmetries on orbital vectors.
            let c = &reference.coefficients;
            let column = |p: usize| -> Vec<f64> { (0..n).map(|mu| c[(mu, p)]).collect() };
            let (i, x, y, a) = (0, reference.n_closed, reference.n_closed + 1, n - 1);
            let abcd = kernel
                .four_index(&column(i), &column(x), &column(y), &column(a))
                .expect("abcd");
            let cdab = kernel
                .four_index(&column(y), &column(a), &column(i), &column(x))
                .expect("cdab");
            let badc = kernel
                .four_index(&column(x), &column(i), &column(a), &column(y))
                .expect("badc");
            eprintln!(
                "  K(i,x;y,a) {abcd:+.12e}, K(y,a;i,x) {cdab:+.12e}, K(x,i;a,y) {badc:+.12e}"
            );
            assert!((abcd - cdab).abs() <= 1.0e-12 * abcd.abs().max(1.0e-6));
            assert!((abcd - badc).abs() <= 1.0e-12 * abcd.abs().max(1.0e-6));
        }
    }
}
