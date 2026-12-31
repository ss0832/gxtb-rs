// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The SCC-variable ("charge") stage of the per-cycle Fock build.
//!
//! Everything here depends ONLY on the mixed SCC variables (shell charges,
//! atomic charges, atomic dipoles/quadrupoles) — never on the density
//! matrix. The stage produces pure data: the accumulated isotropic shell
//! potential, an ordered list of direct-Fock operations (the terms that
//! historically wrote the AO Fock before the shell map), the running energy,
//! and the per-term records the diagnostics replay.
//!
//! Contract (bit-parity): the term evaluation order, every accumulator
//! (`add_vec_assign` sequence, energy prefix sum), and the relative order of
//! the direct-Fock operations are EXACTLY the historical order of
//! `nonlinear_energy_and_fock_inner_with_variables`. The orchestrator in
//! `potential.rs` applies [`ChargeFockOp`]s in sequence and then maps the
//! shell potential, reproducing the identical element-wise floating-point
//! operation order. The DC-SCC driver consumes the same stage and performs
//! the mapping on subsystem-local blocks instead.

use super::*;

/// Where the SCC stage reads the second-order charge kernel from (design §12
/// The Ewald structure-factor route). `Dense` is every default path; `MatrixFree` is the periodic opt-in.
enum Gamma2Source<'a> {
    Dense(&'a Matrix),
    MatrixFree(&'a super::PeriodicGamma2Operator),
}

/// One replayable diagnostic record, in historical emission order.
#[derive(Clone, Debug)]
pub(crate) enum ChargeRecord {
    Energy {
        name: &'static str,
        energy: f64,
    },
    ShellTf {
        name: &'static str,
        potential: Vec<f64>,
        population_sign: bool,
    },
}

/// A direct AO-Fock operation the charge stage emits, applied by the
/// orchestrator at its historical sequence position.
#[derive(Clone, Debug)]
pub(crate) enum ChargeFockOp {
    /// `add_shell_population_potential_to_ao` (the population-sign mapping
    /// branches of the first-onsite / second-order terms).
    ShellPopulationPotential { potential: Vec<f64> },
    /// The AES multipole Fock built from the moment-block cache
    /// (`aes_multipole_fock_from_potential`), followed by `dump_tf!(label)`.
    AesMultipoleFock {
        potential: crate::formula::AesAtomicMultipolePotential,
        dump_label: &'static str,
    },
    /// A `dump_tf!` boundary with no Fock write (external field without AES).
    DumpOnly { dump_label: &'static str },
}

/// The charge-stage result: pure data, no AO-sized Fock.
#[derive(Clone, Debug)]
pub(crate) struct ChargeStage {
    /// Energy prefix sum over the charge-family terms, in historical order.
    pub energy: f64,
    pub first_order_energy: f64,
    pub second_order_energy: f64,
    pub third_order_energy: f64,
    pub fourth_order_energy: f64,
    /// The accumulated isotropic shell potential (historical
    /// `add_vec_assign` order preserved).
    pub shell_potential: Vec<f64>,
    /// Direct-Fock operations in historical sequence order; the shell-map of
    /// `shell_potential` follows AFTER the last op.
    pub ops: Vec<ChargeFockOp>,
    /// AES total energy (reported separately in the breakdown).
    pub aes_energy: f64,
    /// The AES Fock potential (diagnostic passthrough when collecting terms).
    pub aes_fock_potential: Option<crate::formula::AesAtomicMultipolePotential>,
    /// Replayable per-term diagnostic records (empty unless collecting).
    pub records: Vec<ChargeRecord>,
}

impl GeneratedSccPotential {
    /// Evaluate every SCC-variable-only term. See the module docs for the
    /// bit-parity contract; the bodies below are moved verbatim from the
    /// historical if-chain, with Fock writes replaced by [`ChargeFockOp`]s.
    pub(crate) fn charge_stage(
        &mut self,
        variables: &GeneratedSccVariables,
        collect_records: bool,
    ) -> Result<ChargeStage> {
        let shell_charges = variables.shell_charges.clone();
        let nat = self
            .shell_atoms
            .iter()
            .copied()
            .max()
            .map(|value| value + 1)
            .unwrap_or(0);
        if variables.atomic_charges.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "generated SCC atomic variable count".to_string(),
                expected: format!("{nat} atomic charges"),
                actual: format!("{} atomic charges", variables.atomic_charges.len()),
            });
        }
        let atomic_charges = variables.atomic_charges.clone();
        let mut energy = 0.0;
        let mut first_order_energy = 0.0;
        let mut second_order_energy = 0.0;
        let mut third_order_energy = 0.0;
        let mut fourth_order_energy = 0.0;
        let mut aes_energy_total = 0.0;
        let mut shell_potential = vec![0.0; shell_charges.len()];
        let mut ops = Vec::new();
        let mut records = Vec::new();
        let mut aes_fock_potential_diagnostic = None;

        macro_rules! record_energy {
            ($name:expr, $value:expr) => {
                if collect_records {
                    records.push(ChargeRecord::Energy {
                        name: $name,
                        energy: $value,
                    });
                }
            };
        }
        macro_rules! record_shell_tf {
            ($name:expr, $potential:expr, $population_sign:expr) => {
                if collect_records {
                    records.push(ChargeRecord::ShellTf {
                        name: $name,
                        potential: $potential.to_vec(),
                        population_sign: $population_sign,
                    });
                }
            };
        }

        if self.include_first_order_onsite
            && let Some(mu_shell) = &self.first_order_mu
        {
            let (kdis, kx, ks) = first_order_switch_values(
                self.first_order_kdis,
                self.first_order_kx,
                self.first_order_ks,
            )?;
            let first = first_order_onsite_energy_potential(
                &shell_charges,
                &atomic_charges,
                &self.shell_atoms,
                mu_shell,
                kdis,
                kx,
                ks,
            )?;
            energy += first.energy;
            record_energy!("charge.first_onsite", first.energy);
            first_order_energy += first.energy;
            let mut first_order_shell_potential = first.shell_potential;
            if self.include_first_order_onsite_switch_derivative {
                for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                    first_order_shell_potential[shell] += first.atom_charge_adjoint[atom];
                }
            }
            record_shell_tf!(
                "charge.first_onsite",
                &first_order_shell_potential,
                self.use_population_sign_for_first_order_onsite_potential_ao_mapping
            );
            if crate::diagnostics::flag("DIAG_DUMP_VSH_ORDER") {
                eprintln!(
                    "VSHORD first Os={:.8} Op={:.8}",
                    first_order_shell_potential[0], first_order_shell_potential[1]
                );
            }
            if self.use_population_sign_for_first_order_onsite_potential_ao_mapping {
                ops.push(ChargeFockOp::ShellPopulationPotential {
                    potential: first_order_shell_potential,
                });
            } else {
                add_vec_assign(&mut shell_potential, &first_order_shell_potential)?;
            }
        }

        // design §12 (the Ewald structure-factor route): the second-order kernel reaches this stage either as
        // the dense matrix (every default path) or, under
        // `periodic_matrix_free_ewald`, as the operator. The DENSE arms below
        // are the historical bodies unchanged — that is what keeps the bit
        // parity of every default run.
        let gamma2_source = match (&self.gamma2, &self.gamma2_operator) {
            (Some(matrix), _) => Some(Gamma2Source::Dense(matrix)),
            (None, Some(operator)) => Some(Gamma2Source::MatrixFree(operator.as_ref())),
            (None, None) => None,
        };

        if self.include_first_order_offsite
            && let (Some(delta_reference), Some(source)) =
                (&self.first_order_delta_reference, gamma2_source.as_ref())
        {
            let first_offsite = match source {
                Gamma2Source::Dense(gamma2) => {
                    first_order_offsite_energy_potential_gradient_with_atoms(
                        &shell_charges,
                        &self.shell_atoms,
                        delta_reference,
                        gamma2,
                        &[],
                    )?
                }
                Gamma2Source::MatrixFree(operator) => {
                    // `γ_per` is symmetric, so the dense body's `gamma[(j, i)]`
                    // row sum over offsite partners is the operator's offsite
                    // application of the reference vector, negated.
                    let offsite = operator.offsite_apply_reference(delta_reference)?;
                    let shell_potential: Vec<f64> = offsite.iter().map(|value| -value).collect();
                    let energy = shell_charges
                        .iter()
                        .zip(shell_potential.iter())
                        .map(|(q, v)| q * v)
                        .sum::<f64>();
                    crate::formula::FirstOrderOffsiteResult {
                        energy,
                        shell_potential,
                        gradient_components: Vec::new(),
                    }
                }
            };
            energy += first_offsite.energy;
            record_energy!("charge.first_offsite", first_offsite.energy);
            first_order_energy += first_offsite.energy;
            record_shell_tf!(
                "charge.first_offsite",
                &first_offsite.shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &first_offsite.shell_potential)?;
        }

        if let Some(source) = gamma2_source.as_ref() {
            let mut second_order_shell_potential = vec![0.0; shell_charges.len()];
            let second = match source {
                Gamma2Source::Dense(gamma2) => {
                    if self.exclude_second_order_same_atom_pairs
                        || self.exclude_second_order_diagonal_pairs
                    {
                        masked_second_order_charge_energy_potential(
                            &shell_charges,
                            &self.shell_atoms,
                            gamma2,
                            self.exclude_second_order_same_atom_pairs,
                            self.exclude_second_order_diagonal_pairs,
                        )?
                    } else {
                        crate::formula::second_order_charge_energy_potential(
                            &shell_charges,
                            gamma2,
                        )?
                    }
                }
                Gamma2Source::MatrixFree(operator) => {
                    let shell_potential = operator.masked_apply(
                        &shell_charges,
                        self.exclude_second_order_same_atom_pairs,
                        self.exclude_second_order_diagonal_pairs,
                    )?;
                    let energy = 0.5
                        * shell_charges
                            .iter()
                            .zip(shell_potential.iter())
                            .map(|(q, v)| q * v)
                            .sum::<f64>();
                    crate::formula::SecondOrderChargeResult {
                        energy,
                        shell_potential,
                    }
                }
            };
            energy += second.energy;
            record_energy!("charge.second", second.energy);
            second_order_energy += second.energy;
            let s2: f64 = crate::diagnostics::env_parse_or("DIAG_2ND_SCALE", 1.0);
            if (s2 - 1.0).abs() > 1.0e-12 {
                let scaled: Vec<f64> = second.shell_potential.iter().map(|v| v * s2).collect();
                add_vec_assign(&mut second_order_shell_potential, &scaled)?;
            } else {
                add_vec_assign(&mut second_order_shell_potential, &second.shell_potential)?;
            }

            if self.include_second_order_reference
                && let Some(reference_shell_charge) = &self.first_order_delta_reference
            {
                let reference = match source {
                    Gamma2Source::Dense(gamma2) => {
                        reference_offsite_energy_potential_gradient_with_atoms(
                            &shell_charges,
                            &self.shell_atoms,
                            reference_shell_charge,
                            gamma2,
                            &[],
                        )?
                    }
                    Gamma2Source::MatrixFree(operator) => {
                        // Same identity as `charge.first_offsite`, opposite
                        // sign: `+Σ_{A(j)≠A(i)} ref_j γ[j][i]`.
                        let shell_potential =
                            operator.offsite_apply_reference(reference_shell_charge)?;
                        let energy = shell_charges
                            .iter()
                            .zip(shell_potential.iter())
                            .map(|(q, v)| q * v)
                            .sum::<f64>();
                        crate::formula::FirstOrderOffsiteResult {
                            energy,
                            shell_potential,
                            gradient_components: Vec::new(),
                        }
                    }
                };
                let reference_scale =
                    crate::diagnostics::env_parse_or("DIAG_SECOND_REFERENCE_SCALE", 1.0);
                energy += reference_scale * reference.energy;
                second_order_energy += reference_scale * reference.energy;
                record_energy!(
                    "charge.second_reference",
                    reference_scale * reference.energy
                );
                let reference_shell_potential = if (reference_scale - 1.0).abs() > 1.0e-14 {
                    reference
                        .shell_potential
                        .iter()
                        .map(|value| reference_scale * value)
                        .collect::<Vec<_>>()
                } else {
                    reference.shell_potential
                };
                add_vec_assign(
                    &mut second_order_shell_potential,
                    &reference_shell_potential,
                )?;
                if crate::diagnostics::flag("DIAG_DUMP_ES2REF") {
                    for (shell, value) in reference_shell_potential.iter().enumerate() {
                        eprintln!(
                            "ES2REF shell={shell} qref={:+.6} v={value:+.10}",
                            reference_shell_charge[shell]
                        );
                    }
                }
            }
            record_shell_tf!(
                "charge.second",
                &second_order_shell_potential,
                self.use_population_sign_for_second_order_charge_potential_ao_mapping
            );
            if crate::diagnostics::flag("DIAG_DUMP_VSH_ORDER") {
                eprintln!(
                    "VSHORD second Os={:.8} Op={:.8}",
                    second_order_shell_potential[0], second_order_shell_potential[1]
                );
            }
            if self.use_population_sign_for_second_order_charge_potential_ao_mapping {
                ops.push(ChargeFockOp::ShellPopulationPotential {
                    potential: second_order_shell_potential,
                });
            } else {
                add_vec_assign(&mut shell_potential, &second_order_shell_potential)?;
            }
        }

        if self.include_third_order_onsite
            && let Some(gamma3_shell) = &self.gamma3_shell
        {
            let third = third_order_onsite_shell_energy_potential(
                &shell_charges,
                &atomic_charges,
                &self.shell_atoms,
                gamma3_shell,
            )?;
            energy += third.energy;
            record_energy!("charge.third_onsite", third.energy);
            third_order_energy += third.energy;
            record_shell_tf!(
                "charge.third_onsite",
                &third.shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &third.shell_potential)?;
        }

        if let (Some(gamma3_shell), Some(tau3)) = (&self.gamma3_shell, &self.tau3) {
            if crate::diagnostics::flag("DIAG_DUMP_TAU3") {
                eprintln!("GAMMA3 {gamma3_shell:?}");
                eprintln!("SHELLQ {shell_charges:?}");
                eprintln!("ATOMQ {atomic_charges:?}");
                eprintln!("SHELLATOM {:?}", self.shell_atoms);
                for i in 0..tau3.nrows() {
                    let row: Vec<String> = (0..tau3.ncols())
                        .map(|j| format!("{:.5}", tau3[(i, j)]))
                        .collect();
                    eprintln!("TAU3 {i} [{}]", row.join(","));
                }
            }
            let third_twobody = third_order_twobody_energy_potential(
                &shell_charges,
                &atomic_charges,
                &self.shell_atoms,
                gamma3_shell,
                tau3,
            )?;
            energy += third_twobody.energy;
            record_energy!("charge.third_twobody", third_twobody.energy);
            third_order_energy += third_twobody.energy;
            record_shell_tf!(
                "charge.third_twobody",
                &third_twobody.shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &third_twobody.shell_potential)?;
        }

        if let Some(gamma4) = &self.gamma4_shell {
            // Shell-resolved fourth order: E4 = sum_sh gamma4_sh q_sh^4 / 24,
            // with the shell potential applied directly.
            let fourth = fourth_order_charge_energy_potential(&shell_charges, gamma4)?;
            energy += fourth.energy;
            record_energy!("charge.fourth", fourth.energy);
            fourth_order_energy += fourth.energy;
            record_shell_tf!(
                "charge.fourth",
                &fourth.atom_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &fourth.atom_potential)?;
        }

        if crate::diagnostics::flag("DIAG_DUMP_VSH_ORDER") {
            eprintln!(
                "VSHORD total Os={:.8} Op={:.8} (first+foff+second+third+fourth)",
                shell_potential[0], shell_potential[1]
            );
            eprintln!(
                "ORDER_ENERGY first={:.8} second={:.8} third={:.8} fourth={:.8}",
                first_order_energy, second_order_energy, third_order_energy, fourth_order_energy
            );
            let g = |i: usize| shell_potential.get(i).copied().unwrap_or(0.0);
            eprintln!(
                "VSH_SHELL0_3 [{:.6},{:.6},{:.6},{:.6}]",
                g(0),
                g(1),
                g(2),
                g(3)
            );
        }

        if self.aes_enabled && self.aes_multipole_parameters.is_some() {
            let _scope = profiler::profile_scope("generated_scf.potential.aes");
            {
                let _scope = profiler::profile_scope("generated_scf.potential.aes.cache_ensure");
                self.ensure_aes_moment_block_cache()?;
            }
            let aes_parameters = self
                .aes_multipole_parameters
                .as_ref()
                .expect("AES multipole parameters present above");
            if variables.dipoles.len() != self.molecule.len()
                || variables.quadrupoles.len() != self.molecule.len()
            {
                return Err(GxtbError::DimensionMismatch {
                    context: "generated SCC AES multipole variable count".to_string(),
                    expected: format!("{} atomic multipoles", self.molecule.len()),
                    actual: format!(
                        "{} dipoles and {} quadrupoles",
                        variables.dipoles.len(),
                        variables.quadrupoles.len()
                    ),
                });
            }
            let multipoles = {
                let _scope = profiler::profile_scope("generated_scf.potential.aes.mult_struct");
                crate::formula::AesAtomicMultipoles {
                    charges: atomic_charges.clone(),
                    dipoles: variables.dipoles.clone(),
                    quadrupoles: variables.quadrupoles.clone(),
                    damping: aes_parameters.damping,
                    radii: aes_parameters.radii.clone(),
                    pair_radii: Some(aes_parameters.pair_radii.clone()),
                    dipole_kernel_scale: Some(aes_parameters.dipole_kernel_scale.clone()),
                }
            };
            if crate::diagnostics::flag("DIAG_DUMP_AES_MOM") {
                for (a, d) in multipoles.dipoles.iter().enumerate() {
                    eprintln!("AESDIP atom={a} ({:.8},{:.8},{:.8})", d[0], d[1], d[2]);
                }
            }
            let positions: Vec<_> = self
                .molecule
                .atoms()
                .iter()
                .map(|atom| atom.position)
                .collect();
            let aes = {
                let _scope =
                    profiler::profile_scope("generated_scf.potential.aes.energy_potential");
                if let Some(cell) = self.molecule.cell() {
                    // PBC Phase 6: Nymand–Linse multipole Ewald + short-range
                    // damped images (periodic/THEORY.md §8).
                    self.periodic_aes_potential(cell, &multipoles, false)?
                } else {
                    aes_atomic_multipole_energy_potential(&positions, &multipoles)
                }
            };
            aes_energy_total = aes.energy;
            if crate::diagnostics::flag("DIAG_DUMP_AES_POT") {
                eprintln!("AESENERGY {:.10}", aes.energy);
                for (atom, value) in aes.charge_potential.iter().enumerate() {
                    eprintln!("AESVAT {} {:.10}", atom, value);
                }
            }
            energy += aes.energy;
            record_energy!("aes", aes.energy);
            let mut aes_charge_shell_potential = vec![0.0; self.shell_atoms.len()];
            for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                aes_charge_shell_potential[shell] = aes.charge_potential[atom];
            }
            record_shell_tf!(
                "charge.aes",
                &aes_charge_shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &aes_charge_shell_potential)?;
            // Reference-validated V132 path: high-order dipole-quadrupole and
            // quadrupole-quadrupole channels enter the AES Fock potential by default.
            // AES_FOCK_FULL preserves the older direct full-potential path for A/B
            // testing; DIAG_AES_FOCK_2ND_ONLY gates the higher-order channels inside
            // aes_atomic_multipole_energy_potential_fock.
            let aes_fock_potential = if crate::diagnostics::env_flag("AES_FOCK_FULL") {
                aes
            } else {
                let _scope = profiler::profile_scope("generated_scf.potential.aes.fock_potential");
                if let Some(cell) = self.molecule.cell() {
                    self.periodic_aes_potential(cell, &multipoles, true)?
                } else {
                    aes_atomic_multipole_energy_potential_fock(&positions, &multipoles)
                }
            };
            if collect_records {
                aes_fock_potential_diagnostic = Some(aes_fock_potential.clone());
            }
            if crate::diagnostics::flag("DIAG_DUMP_AES_POT") {
                for atom in 0..aes_fock_potential.dipole_potential.len() {
                    let d = aes_fock_potential.dipole_potential[atom];
                    let q = aes_fock_potential.quadrupole_potential[atom];
                    eprintln!("AESVDP {} {:.10} {:.10} {:.10}", atom, d[0], d[1], d[2]);
                    eprintln!(
                        "AESVQP {} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8}",
                        atom, q[0][0], q[0][1], q[1][1], q[0][2], q[1][2], q[2][2]
                    );
                }
            }
            ops.push(ChargeFockOp::AesMultipoleFock {
                potential: aes_fock_potential,
                dump_label: "aes_mult",
            });
        }

        // Uniform external electric field: E = -F . (sum_A q_A R_A + sum_A mu_A).
        // The Mulliken-charge channel enters like every other charge potential
        // (shell potential -F.R_A); the atomic-dipole channel reuses the AES
        // dipole-moment AO blocks with dE/dmu_A = -F, so the SCF density
        // polarizes in the field.
        if let Some(field) = self.electric_field {
            let mut field_energy = 0.0;
            let mut field_shell_potential = vec![0.0; self.shell_atoms.len()];
            for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                let position = self.molecule.atoms()[atom].position;
                field_shell_potential[shell] =
                    -(field[0] * position[0] + field[1] * position[1] + field[2] * position[2]);
            }
            for (atom, charge) in atomic_charges.iter().enumerate() {
                let position = self.molecule.atoms()[atom].position;
                field_energy -= charge
                    * (field[0] * position[0] + field[1] * position[1] + field[2] * position[2]);
            }
            record_shell_tf!(
                "charge.efield",
                &field_shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &field_shell_potential)?;
            if self.aes_enabled && self.aes_multipole_parameters.is_some() {
                self.ensure_aes_moment_block_cache()?;
                let nat = self.molecule.len();
                for dipole in variables.dipoles.iter() {
                    field_energy -=
                        field[0] * dipole[0] + field[1] * dipole[1] + field[2] * dipole[2];
                }
                let field_potential = crate::formula::AesAtomicMultipolePotential {
                    energy: 0.0,
                    charge_potential: vec![0.0; nat],
                    dipole_potential: vec![[-field[0], -field[1], -field[2]]; nat],
                    quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                };
                ops.push(ChargeFockOp::AesMultipoleFock {
                    potential: field_potential,
                    dump_label: "external_field",
                });
            } else {
                ops.push(ChargeFockOp::DumpOnly {
                    dump_label: "external_field",
                });
            }
            energy += field_energy;
            record_energy!("external_field", field_energy);
        }

        // Implicit solvation. For ALPB and the CPCM core the operator is
        // geometry-only, so the whole charge dependence is one matrix-vector
        // product: the atomic potential `v_A = ∂G/∂q_A = (A q)_A` maps onto
        // shells exactly like the external-field channel above, since both are
        // per-ATOM potentials on the Mulliken charge. The self-consistent
        // CPCM-X state adds the restoring free energy, which is NOT quadratic
        // in the charges — its potential is evaluated at `q` and its kernel is
        // supplied separately to the response equations.
        //
        // Energy and potential are two INDEPENDENT calls on purpose: the energy
        // is `½ qᵀAq` (plus charge-independent terms) for the quadratic models
        // and `G(q)` for CPCM-X, never `½ q·v` — that identity holds only for a
        // quadratic form, and reconstructing the energy from the potential
        // would be wrong for the restoring term and double the electrostatic
        // part everywhere else.
        if let Some(solvation) = &self.solvation_state {
            let solvation_potential = solvation.charge_potential(&atomic_charges);
            let mut solvation_shell_potential = vec![0.0; self.shell_atoms.len()];
            for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                solvation_shell_potential[shell] = solvation_potential[atom];
            }
            record_shell_tf!(
                "charge.alpb",
                &solvation_shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &solvation_shell_potential)?;
            let solvation_energy = solvation.energy(&atomic_charges);
            energy += solvation_energy;
            record_energy!("solvation", solvation_energy);
        }

        // The charge-reading correction of an NN model, at zero spin; an
        // unrestricted Fock adds the spin part (`density_head_spin_fock`).
        if let Some(density) = &self.density_head {
            let correction = density.evaluate(&atomic_charges, &vec![0.0; atomic_charges.len()])?;
            let correction_shells: Vec<f64> = self
                .shell_atoms
                .iter()
                .map(|&atom| correction.charge_potential[atom])
                .collect();
            record_shell_tf!(
                "charge.nn_density",
                &correction_shells,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &correction_shells)?;
            energy += correction.energy;
            record_energy!("nn_density", correction.energy);
        }

        if let (Some(elements), Some(rep_matrix), Some(_pair)) = (
            &self.repulsion_elements,
            &self.repulsion_matrix,
            &self.repulsion_pair,
        ) {
            let mut zeff = vec![0.0; nat];
            let mut dzeff_dq = vec![0.0; nat];
            for atom in 0..nat {
                let scaled_zeff =
                    crate::formula::repulsion_scaled_zeff(elements[atom], atomic_charges[atom]);
                zeff[atom] = scaled_zeff.zeff;
                dzeff_dq[atom] = scaled_zeff.dzeff_dq;
            }
            let rep_energy_potential =
                crate::formula::repulsion_matrix_energy_potential(&zeff, &dzeff_dq, rep_matrix)?;
            energy += rep_energy_potential.energy;
            record_energy!("charge.repulsion", rep_energy_potential.energy);
            if crate::diagnostics::flag("DIAG_DUMP_REP_POT") {
                for (atom, value) in rep_energy_potential.charge_potential.iter().enumerate() {
                    eprintln!(
                        "REPPOT atom={atom} q={:+.6} v={value:+.10}",
                        atomic_charges[atom]
                    );
                }
            }
            let mut rep_shell_potential = vec![0.0; self.shell_atoms.len()];
            for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                rep_shell_potential[shell] = rep_energy_potential.charge_potential[atom];
            }
            record_shell_tf!(
                "charge.repulsion",
                &rep_shell_potential,
                self.use_population_sign_for_charge_potential_ao_mapping
            );
            add_vec_assign(&mut shell_potential, &rep_shell_potential)?;
        }

        if let Some(DispersionSpec::D4SRev(bundle)) = self.dispersion.as_mut() {
            let _scope = profiler::profile_scope("generated_scf.potential.d4");
            if bundle.frequencies.is_some() && bundle.reference_tables.is_some() {
                // The SCF (charge-dependent) D4 reference weights use the plain erf
                // CN with the mctc ncoord defaults (steepness 7.5, cutoff 40 bohr),
                // NOT the d4srev post-dispersion CN (kcn 16, cutoff 7.5): reference
                // silane CN(Si)=3.8663/CN(H)=0.9666 reproduced only by 7.5/40.
                // Geometry-fixed within this potential — computed once, reused
                // every cycle (bit-identical values).
                if bundle.scf_coordination_cache.is_none() {
                    let _scope = crate::profiler::profile_scope("scf.d4.coordination_values");
                    bundle.scf_coordination_cache = Some(
                        crate::coordination::d4_erf_coordination_values(
                            &self.parameters, &self.molecule, 7.5, 40.0,
                        )?,
                    );
                }
                let d4_coordination_values = bundle
                    .scf_coordination_cache
                    .as_ref()
                    .expect("D4 SCF CN cache filled above");
                // The dispersion model's Fock feedback (energy + per-atom
                // charge potential); the pair sums are formed once per
                // geometry, over the images under PBC.
                let d4_scf = if self.molecule.cell().is_some()
                    || super::image_folds::molecules_on_kernels()
                {
                    let images = match self.d4_pair_images.get() {
                        Some(images) => images,
                        None => {
                            let built = bundle.scf_pair_images(&self.molecule)?;
                            self.d4_pair_images
                                .get_or_init(|| std::sync::Arc::new(built))
                        }
                    };
                    bundle.summed_scf_contribution(
                        images,
                        &self.molecule,
                        &atomic_charges,
                        d4_coordination_values,
                    )?
                } else {
                    bundle.scf_contribution(
                        &self.molecule,
                        &atomic_charges,
                        d4_coordination_values,
                    )?
                };
                energy += d4_scf.energy;
                record_energy!("charge.d4", d4_scf.energy);
                if crate::diagnostics::flag("DIAG_DUMP_D4_POT") {
                    for (atom, value) in d4_scf.charge_potential.iter().enumerate() {
                        eprintln!(
                            "D4POT atom={atom} q={:+.6} v={value:+.10}",
                            atomic_charges[atom]
                        );
                    }
                }
                let mut d4_shell_potential = vec![0.0; self.shell_atoms.len()];
                for (shell, &atom) in self.shell_atoms.iter().enumerate() {
                    d4_shell_potential[shell] = d4_scf.charge_potential[atom];
                }
                record_shell_tf!(
                    "charge.d4",
                    &d4_shell_potential,
                    self.use_population_sign_for_charge_potential_ao_mapping
                );
                add_vec_assign(&mut shell_potential, &d4_shell_potential)?;
            }
        }

        Ok(ChargeStage {
            energy,
            first_order_energy,
            second_order_energy,
            third_order_energy,
            fourth_order_energy,
            shell_potential,
            ops,
            aes_energy: aes_energy_total,
            aes_fock_potential: aes_fock_potential_diagnostic,
            records,
        })
    }
}
