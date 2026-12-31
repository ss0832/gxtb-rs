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
        let effective = self.phase.effective_real_density(&total);
        let effective_imaginary = self.phase.effective_imaginary_density(&total);
        let (charge, mut slots, variables) = MagneticFock::full_operator_charge_stage(
            &mut self.pair_local,
            imaginary_channel,
            &effective,
            &effective_imaginary,
        )?;
        let mut shared = self.phase.apply_pair(&slots[0], &slots[1]);
        let mut maps = if self.collect_geometry {
            Some(charge_stage_maps(&mut self.pair_local, &variables)?)
        } else {
            None
        };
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
        let mut channel_exchange = [0.0; 2];
        let mut exchange_seeds: Option<MagneticExchangeSeeds> = None;
        if let Some(inputs) = exchange_inputs(self.full, &variables.shell_charges) {
            let kernel = &inputs.kernel;
            let mut vsh = vec![0.0; variables.shell_charges.len()];
            let evaluate = if self.collect_geometry {
                crate::magnetic::scf_complex::complex_unified_exchange_with_geometry_adjoints
            } else {
                complex_unified_exchange
            };
            for ((fock, density), channel_energy) in
                focks.iter_mut().zip([alpha, beta]).zip(&mut channel_exchange)
            {
                let exchange = evaluate(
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
                *channel_energy = exchange.energy;
                if let Some(geometry) = &exchange.geometry {
                    // E_x = 2(E_x[P^α] + E_x[P^β]), so every adjoint combines
                    // with the same weight.
                    let seeds = exchange_seeds.get_or_insert_with(|| MagneticExchangeSeeds {
                        overlap: ComplexMatrix::zeros(n, n),
                        gamma: Matrix::zeros(geometry.gamma.nrows(), geometry.gamma.ncols()),
                        bocorr: Matrix::zeros(geometry.bocorr.nrows(), geometry.bocorr.ncols()),
                        lambda_total: Matrix::zeros(vsh.len(), vsh.len()),
                        shell_response: Vec::new(),
                        energy: 0.0,
                    });
                    seeds.overlap.add_assign(&geometry.overlap.scaled(2.0))?;
                    seeds.gamma.add_scaled_assign(&geometry.gamma, 2.0)?;
                    seeds.bocorr.add_scaled_assign(&geometry.bocorr, 2.0)?;
                    seeds
                        .lambda_total
                        .add_scaled_assign(&folded_lambda_adjoint(&inputs, &exchange), 2.0)?;
                }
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
            if let (Some((map, _)), Some(seeds)) = (maps.as_mut(), exchange_seeds.as_mut()) {
                slots[0].add_assign(&v_re)?;
                slots[1].add_assign(&v_im)?;
                add_shell_map(map, &self.full.ao_shell, &vsh)?;
                seeds.shell_response = vsh;
                seeds.energy = exchange_energy;
            }
        }
        let mut spin_slots = None;
        let mut spin_shell_maps = None;
        let mut magnetization = Vec::new();
        let mut spin_energy = 0.0;
        if self.pair_local.reads_magnetization() {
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
                .spin_terms(&variables.shell_charges, &magnetization)?
                .expect("enabled spin-coupling operator");
            let imag = imaginary_channel
                .spin_terms(&variables.shell_charges, &magnetization)?
                .expect("enabled spin-coupling operator");
            spin_energy = real.0;
            focks[0].add_assign(&self.phase.apply_pair(&real.1, &imag.1))?;
            focks[1].add_assign(&self.phase.apply_pair(&real.2, &imag.2))?;
            if self.collect_geometry {
                // The same production map on a metric of ones is its
                // Hadamard coefficient.
                let metric = std::mem::replace(
                    &mut self.pair_local.overlap,
                    Matrix::from_vec(n, n, vec![1.0; n * n])?,
                );
                let map = self
                    .pair_local
                    .spin_terms(&variables.shell_charges, &magnetization);
                self.pair_local.overlap = metric;
                let (_, map_alpha, map_beta) = map?.expect("enabled spin-coupling operator");
                spin_shell_maps = Some([map_alpha, map_beta]);
                spin_slots = Some([[real.1, imag.1], [real.2, imag.2]]);
            }
        }
        let mut zeeman = 0.0;
        if let Some(operator) = &self.zeeman {
            zeeman = alpha.trace_product_real(operator)? - beta.trace_product_real(operator)?;
            focks[0].add_assign(operator)?;
            focks[1].add_assign(&operator.scaled(-1.0))?;
        }
        let total_energy = h0 + charge + acp + exchange_energy + tmag + spin_energy + zeeman;
        if let Some((shell_map, aes_potentials)) = maps {
            let blocks = self.full_operator.clone().expect("full London operators");
            slots[0].add_assign(&blocks.h_core.re)?;
            slots[1].add_assign(&blocks.h_core.im)?;
            let mut channels = [slots.clone(), slots.clone()];
            for (channel, sign) in channels.iter_mut().zip([1.0, -1.0]) {
                if let Some(shift) = self.zeeman_shift {
                    channel[0].add_scaled_assign(&blocks.overlap.re, sign * shift)?;
                    channel[1].add_scaled_assign(&blocks.overlap.im, sign * shift)?;
                }
            }
            if let Some(spin) = &spin_slots {
                for (channel, extra) in channels.iter_mut().zip(spin) {
                    channel[0].add_assign(&extra[0])?;
                    channel[1].add_assign(&extra[1])?;
                }
            }
            let [[alpha_real, alpha_imaginary], [beta_real, beta_imaginary]] = channels;
            let [real, imaginary_fock] = slots;
            self.geometry = Some(MagneticGeometrySeeds {
                pair_local_fock: real,
                effective_density: effective,
                effective_imaginary_density: effective_imaginary,
                phase: self.phase.clone(),
                variables: variables.clone(),
                exchange: exchange_seeds,
                tmag: self.tmag_blocks.clone(),
                acp: self.acp.clone(),
                acp_energy: acp,
                energy: total_energy,
                spin: Some(MagneticSpinSeeds {
                    alpha_pair_local_fock: alpha_real,
                    beta_pair_local_fock: beta_real,
                    alpha_effective_density: self.phase.effective_real_density(alpha),
                    beta_effective_density: self.phase.effective_real_density(beta),
                    alpha_effective_imaginary_density: self
                        .phase
                        .effective_imaginary_density(alpha),
                    beta_effective_imaginary_density: self.phase.effective_imaginary_density(beta),
                    zeeman_shift: self.zeeman_shift,
                    spin_energy,
                    zeeman_energy: zeeman,
                    alpha_exchange_energy: channel_exchange[0],
                    beta_exchange_energy: channel_exchange[1],
                }),
                full_operator: Some(MagneticOperatorSeeds {
                    imaginary_fock,
                    spin_imaginary_focks: Some([alpha_imaginary, beta_imaginary]),
                    blocks,
                    shell_map,
                    spin_shell_maps,
                    aes_potentials,
                    shell_magnetization: (!magnetization.is_empty())
                        .then(|| magnetization.clone()),
                }),
            });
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
        Ok((total_energy, alpha, beta))
    }
}
