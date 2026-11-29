// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collinear finite-field Fock with the complex London operator factors.

use super::*;

impl MagneticUnrestrictedFock<'_> {
    pub(super) fn operator_energy_and_focks(
        &mut self,
        alpha: &ComplexMatrix,
        beta: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix, ComplexMatrix)> {
        let n = alpha.nrows();
        let mut total = alpha.clone();
        total.add_assign(beta)?;
        let imaginary_channel = self
            .pair_local_imaginary
            .as_mut()
            .expect("full London imaginary channel");
        let (charge, mut shared, variables) = MagneticFock::full_operator_charge_stage(
            &mut self.pair_local,
            imaginary_channel,
            &self.phase,
            &self.phase.effective_real_density(&total),
            &self.phase.effective_imaginary_density(&total),
        )?;
        let core = &self
            .full_operator
            .as_ref()
            .expect("full London operators")
            .h_core;
        let core = self.phase.apply_complex(core);
        let h0 = total.trace_product_real(&core)?;
        shared.add_assign(&core)?;
        let acp = match &self.acp {
            Some(projectors) => {
                let operator = projectors.hamiltonian();
                let energy = total.trace_product_real(&operator)?;
                shared.add_assign(&operator)?;
                energy
            }
            None => 0.0,
        };
        let tmag = total.trace_product_real(&self.tmag)?;
        shared.add_assign(&self.tmag)?;
        let mut focks = [shared.clone(), shared];
        let mut exchange_energy = 0.0;
        if let Some(inputs) = exchange_inputs(self.full, &variables.shell_charges) {
            let kernel = &inputs.kernel;
            let mut vsh = vec![0.0; variables.shell_charges.len()];
            for (fock, density) in focks.iter_mut().zip([alpha, beta]) {
                let exchange = complex_unified_exchange(
                    density,
                    &self.metric,
                    &kernel.g_shell,
                    &kernel.k_atom,
                    &kernel.shell_lambda,
                    &kernel.ri,
                    &self.full.ao_shell,
                    &kernel.ao_atom,
                )?;
                exchange_energy += 2.0 * exchange.energy;
                fock.add_assign(&exchange.fock.scaled(2.0))?;
                for (target, value) in vsh
                    .iter_mut()
                    .zip(exchange_lambda_response_potential(&inputs, &exchange))
                {
                    *target += 2.0 * value;
                }
            }
            let mut v_re = Matrix::zeros(n, n);
            let mut v_im = Matrix::zeros(n, n);
            for (target, channel) in [
                (&mut v_re, &self.pair_local),
                (&mut v_im, &*imaginary_channel),
            ] {
                crate::scf::add_shell_potential_to_ao(
                    target,
                    &channel.overlap,
                    &self.full.ao_shell,
                    &vsh,
                )?;
            }
            let potential = self.phase.apply_pair(&v_re, &v_im);
            for fock in &mut focks {
                fock.add_assign(&potential)?;
            }
        }
        let mut magnetization = Vec::new();
        let mut spin_energy = 0.0;
        if self.pair_local.spin_coupling.is_some() {
            magnetization = self.pair_local.shell_magnetization(
                &self.phase.effective_real_density(alpha),
                &self.phase.effective_real_density(beta),
            )?;
            let imag_magnetization = imaginary_channel.shell_magnetization(
                &self.phase.effective_imaginary_density(alpha),
                &self.phase.effective_imaginary_density(beta),
            )?;
            for (target, value) in magnetization.iter_mut().zip(imag_magnetization) {
                *target += value;
            }
            let real = self
                .pair_local
                .spin_fock_for_magnetization(&magnetization)?
                .expect("enabled spin-coupling operator");
            let imag = imaginary_channel
                .spin_fock_for_magnetization(&magnetization)?
                .expect("enabled spin-coupling operator");
            spin_energy = real.0;
            focks[0].add_assign(&self.phase.apply_pair(&real.1, &imag.1))?;
            focks[1].add_assign(&self.phase.apply_pair(&real.2, &imag.2))?;
        }
        let mut zeeman = 0.0;
        if let Some(operator) = &self.zeeman {
            zeeman = alpha.trace_product_real(operator)? - beta.trace_product_real(operator)?;
            focks[0].add_assign(operator)?;
            focks[1].add_assign(&operator.scaled(-1.0))?;
        }
        self.last = Some(UnrestrictedTermEnergies {
            h0,
            acp,
            exchange: exchange_energy,
            tmag,
            spin: spin_energy,
            zeeman,
            magnetization,
        });
        self.last_variables = Some(variables);
        let [alpha, beta] = focks;
        Ok((
            h0 + charge + acp + exchange_energy + tmag + spin_energy + zeeman,
            alpha,
            beta,
        ))
    }
}
