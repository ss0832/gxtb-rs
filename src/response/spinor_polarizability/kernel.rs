// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The TD kernel `K_TD` of the magneto-optical model functional at a spinor
//! reference, by exact algebra (theory (32.15)–(32.16)).
//!
//! ```text
//!   K_TD[δ] = Π_s K(P_b)[Π_s δ],     P_b = Π_s P,
//!   K(P_b)[δ] = δ_στ K_ch(n_b)[δn] + DF_x(P_b)[δ] + F_spin[δ]
//! ```
//!
//! * `K_ch`: every family of the non-exchange charge Fock, through the
//!   production closed-shell analytic kernel with its exchange sector OFF (the
//!   `−K[n] − resp[n]` of the covariant Fock cancels the restricted exchange
//!   inside `F^charge[n]`, exactly as in step (1) of the UCPHF kernel), at the
//!   REFERENCE's shell and atomic charges;
//! * `DF_x`: the covariant exchange is linear (the stage Fock) and quadratic
//!   (the `λ(q)` response) in `P` at fixed `q`, and affine in `q`, so its
//!   derivative is the polarization identity plus the affine charge slot —
//!   three exchange evaluations beside the cached base one;
//! * `F_spin`: linear and homogeneous in `P` (theory 15.4).

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{cpscf_analytic_kernel_apply_prepared, prepare_cpscf_analytic_kernel};
use crate::hessian::cpscf_kernel_exchange::{polarization_scale, shell_charge_response};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::spin::noncollinear::{
    ComplexBlock, ExchangePairing, NoncollinearExchange, SpinBlockDensity, SpinBlockOperator,
    noncollinear_exchange, noncollinear_spin_energy_and_fock,
};

/// `K_TD` at one reference, with everything the reference fixes prepared.
pub(crate) struct SpinorKernel {
    /// The template state with the REFERENCE's charges and density in the
    /// slots the charge families read.
    state: ElectronicState,
    /// The SCF options with the exchange sector switched off.
    options: GeneratedScfOptions,
    /// `P_b = Π_s P`.
    base: SpinBlockDensity,
    /// `q(n_b)`.
    q_base: Vec<f64>,
    /// The covariant exchange at `(q_b, P_b)`; `None` when the potential
    /// carries no unified exchange (the Fock builds then have none either).
    base_exchange: Option<NoncollinearExchange>,
    project_ao: bool,
}

fn add_operator(
    target: &mut SpinBlockOperator,
    source: &SpinBlockOperator,
    scale: f64,
) -> Result<()> {
    for (mine, add) in [
        (&mut target.aa, &source.aa),
        (&mut target.ab, &source.ab),
        (&mut target.ba, &source.ba),
        (&mut target.bb, &source.bb),
    ] {
        mine.re.add_scaled_assign(&add.re, scale)?;
        mine.im.add_scaled_assign(&add.im, scale)?;
    }
    Ok(())
}

fn sum_densities(a: &SpinBlockDensity, b: &SpinBlockDensity) -> Result<SpinBlockDensity> {
    let add = |x: &ComplexBlock, y: &ComplexBlock| -> Result<ComplexBlock> {
        let mut re = x.re.clone();
        re.add_assign(&y.re)?;
        let mut im = x.im.clone();
        im.add_assign(&y.im)?;
        Ok(ComplexBlock { re, im })
    };
    Ok(SpinBlockDensity {
        aa: add(&a.aa, &b.aa)?,
        ab: add(&a.ab, &b.ab)?,
        ba: add(&a.ba, &b.ba)?,
        bb: add(&a.bb, &b.bb)?,
    })
}

impl SpinorKernel {
    /// Prepare `K_TD` at the reference density `reference` (the density of
    /// the stored orbitals). `template` supplies every reference-independent
    /// slot of the charge families (the kernels `γ2`, `γ3`, `τ3`, `γ4`, the
    /// first-order parameters); the charges are rebuilt from `n_b` here.
    ///
    /// # Errors
    /// Mis-shaped densities; anything the potential's charge map, the kernel
    /// preparation or the exchange refuses.
    pub(crate) fn new(
        potential: &mut GeneratedSccPotential,
        options: &GeneratedScfOptions,
        template: &ElectronicState,
        reference: &SpinBlockDensity,
    ) -> Result<Self> {
        Self::prepare(potential, options, template, reference, true)
    }

    /// Full Hermitian density response of the covariant ground-state functional.
    pub(crate) fn covariant(
        potential: &mut GeneratedSccPotential,
        options: &GeneratedScfOptions,
        template: &ElectronicState,
        reference: &SpinBlockDensity,
    ) -> Result<Self> {
        Self::prepare(potential, options, template, reference, false)
    }

    fn prepare(
        potential: &mut GeneratedSccPotential,
        options: &GeneratedScfOptions,
        template: &ElectronicState,
        reference: &SpinBlockDensity,
        project_ao: bool,
    ) -> Result<Self> {
        reference.validate_shapes()?;
        let base = if project_ao {
            reference.symmetric_part()
        } else {
            reference.clone()
        };
        let charge_density = base.charge_density()?;
        let variables = potential.scc_variables_from_density(&charge_density)?;
        let mut state = template.clone();
        state.density = Some(charge_density);
        state.charge_shell_charges = Some(variables.shell_charges.clone());
        state.atomic_charges = Some(variables.atomic_charges.clone());
        let mut options = options.clone();
        options.include_ofx = false;
        prepare_cpscf_analytic_kernel(potential, &options)?;
        let base_exchange = noncollinear_exchange(
            potential,
            &variables.shell_charges,
            &base,
            ExchangePairing::ChainTrace,
        )?;
        Ok(Self {
            state,
            options,
            base,
            q_base: variables.shell_charges,
            base_exchange,
            project_ao,
        })
    }

    /// `K_TD[δ]` for a HERMITIAN spinor `δ` (theory (32.15)–(32.16)); the
    /// result is Hermitian and AO-transpose symmetric in every spin block.
    ///
    /// # Errors
    /// Mis-shaped input; anything the charge kernel or the exchange refuses.
    pub(crate) fn apply(
        &self,
        potential: &GeneratedSccPotential,
        delta: &SpinBlockDensity,
    ) -> Result<SpinBlockOperator> {
        delta.validate_shapes()?;
        let projected;
        let delta = if self.project_ao {
            projected = delta.symmetric_part();
            &projected
        } else {
            delta
        };
        let n = delta.nao();
        let delta_n = delta.charge_density()?;
        let mut out = SpinBlockOperator::zeros(n);
        // (i) the non-exchange charge families at the reference charges.
        let charge =
            cpscf_analytic_kernel_apply_prepared(&self.state, potential, &self.options, &delta_n)?;
        out.aa.re.add_assign(&charge)?;
        out.bb.re.add_assign(&charge)?;
        // (ii) the covariant exchange: linear slot + affine charge slot +
        // polarization of the quadratic λ(q) response.
        if let Some(base) = &self.base_exchange {
            let nshell = potential.reference_shell_populations.len();
            // The exchange polarization is homogeneous in the direction.
            // Normalize before adding it to the reference so weak fields
            // survive the affine and quadratic differences at full precision.
            let magnitude = [&delta.aa, &delta.ab, &delta.ba, &delta.bb]
                .into_iter()
                .map(ComplexBlock::max_abs)
                .fold(0.0_f64, f64::max);
            let scale = polarization_scale(magnitude);
            let normalized;
            let direction = if scale == 1.0 {
                delta
            } else {
                let normalize = |block: &ComplexBlock| ComplexBlock {
                    re: block.re.scaled(scale.recip()),
                    im: block.im.scaled(scale.recip()),
                };
                normalized = SpinBlockDensity {
                    aa: normalize(&delta.aa),
                    ab: normalize(&delta.ab),
                    ba: normalize(&delta.ba),
                    bb: normalize(&delta.bb),
                };
                &normalized
            };
            let delta_q = shell_charge_response(
                &potential.overlap,
                &potential.ao_shell,
                nshell,
                &direction.charge_density()?,
            )?;
            let q_plus: Vec<f64> = self
                .q_base
                .iter()
                .zip(delta_q.iter())
                .map(|(q, d)| q + d)
                .collect();
            let evaluate =
                |q: &[f64], density: &SpinBlockDensity| -> Result<NoncollinearExchange> {
                    noncollinear_exchange(potential, q, density, ExchangePairing::ChainTrace)?
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "spinor kernel: the unified exchange vanished between two \
                             evaluations on the same potential"
                                    .to_string(),
                            )
                        })
                };
            let at_delta = evaluate(&self.q_base, direction)?;
            let at_sum = evaluate(&self.q_base, &sum_densities(&self.base, direction)?)?;
            let at_charge = evaluate(&q_plus, &self.base)?;
            let mut direct = at_charge.fock;
            add_operator(&mut direct, &base.fock, -1.0)?;
            add_operator(&mut direct, &at_delta.fock, 1.0)?;
            add_operator(&mut out, &direct, scale)?;
            let mut response = at_sum.lambda_response_fock.clone();
            response.add_scaled_assign(&base.lambda_response_fock, -2.0)?;
            response.add_scaled_assign(&at_delta.lambda_response_fock, -1.0)?;
            response.add_assign(&at_charge.lambda_response_fock)?;
            out.aa.re.add_scaled_assign(&response, scale)?;
            out.bb.re.add_scaled_assign(&response, scale)?;
        }
        // (iii) the spin term, linear and homogeneous.
        if let Some(spin) = noncollinear_spin_energy_and_fock(potential, delta)? {
            add_operator(&mut out, &spin.fock, 1.0)?;
        }
        Ok(if self.project_ao {
            out.symmetric_part()
        } else {
            out
        })
    }
}
