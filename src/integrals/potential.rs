// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! GeneratedSccPotential: the per-cycle SCC energy/Fock evaluation and its term breakdown.

use super::*;

#[derive(Clone, Debug)]
pub struct GeneratedSccPotential {
    pub(crate) overlap: Matrix,
    pub(crate) molecule: Molecule,
    pub(crate) shells: Vec<ShellBasis>,
    pub(crate) ao_shell: Vec<usize>,
    pub(crate) reference_shell_populations: Vec<f64>,
    pub(crate) shell_atoms: Vec<usize>,
    pub(crate) aes_enabled: bool,
    pub(crate) aes_multipole_parameters: Option<GeneratedAesMultipoleParameters>,
    pub(crate) first_order_mu: Option<Vec<f64>>,
    pub(crate) first_order_delta_reference: Option<Vec<f64>>,
    pub(crate) include_first_order_onsite: bool,
    pub(crate) include_first_order_offsite: bool,
    pub(crate) include_first_order_onsite_switch_derivative: bool,
    pub(crate) use_population_sign_for_first_order_onsite_potential_ao_mapping: bool,
    pub(crate) use_population_sign_for_second_order_charge_potential_ao_mapping: bool,
    pub(crate) exclude_second_order_same_atom_pairs: bool,
    pub(crate) exclude_second_order_diagonal_pairs: bool,
    pub(crate) include_second_order_reference: bool,
    pub(crate) use_population_sign_for_charge_potential_ao_mapping: bool,
    pub(crate) first_order_kdis: Option<f64>,
    pub(crate) first_order_kx: Option<f64>,
    pub(crate) first_order_ks: Option<f64>,
    pub(crate) gamma2: Option<Matrix>,
    /// design §12 (the Ewald structure-factor route): the matrix-free periodic second-order kernel, present
    /// INSTEAD of `gamma2` when
    /// [`GeneratedScfOptions::periodic_matrix_free_ewald`](crate::GeneratedScfOptions::periodic_matrix_free_ewald)
    /// is set on a periodic system. Shared (`Arc`) because the potential is
    /// cloned per SCF cycle while the operator is geometry-fixed.
    pub(crate) gamma2_operator: Option<std::sync::Arc<super::PeriodicGamma2Operator>>,
    pub(crate) gamma3_shell: Option<Vec<f64>>,
    pub(crate) include_third_order_onsite: bool,
    pub(crate) tau3: Option<Matrix>,
    pub(crate) gamma4_shell: Option<Vec<f64>>,
    pub(crate) mfx_overlap: Option<Matrix>,
    pub(crate) mfx_gamma: Option<Matrix>,
    pub(crate) mfx_bocorr: Option<Matrix>,
    pub(crate) mfx_post_scale: Option<Matrix>,
    pub(crate) ofx_angular_momenta: Option<Vec<usize>>,
    pub(crate) ofx_lambda: Option<Matrix>,
    pub(crate) ofx_kq: Option<Vec<f64>>,
    pub(crate) acp_projector_overlap: Option<Matrix>,
    pub(crate) acp_projector_weights: Option<Vec<f64>>,
    /// `H^ACP = Prᵀ W Pr` (or `Prᵀ Pr` when there are no weights), built ONCE
    /// per potential and reused for every SCC cycle.
    ///
    /// Both of its inputs are fixed for the life of this potential, and
    /// rebuilding it per cycle was the single largest term of a large single
    /// point: MEASURED 137.07 s over 10 calls — 35 % — of a 648-atom
    /// energy-only run, scaling as `N^2.94`, which makes THIS and not the
    /// diagonalization the real `O(N³)` term of a g-xTB single point (the
    /// diagonalization was 13.2 s of 193.5 s at `nao^1.68`). Survey of
    ///; design §12 (the scaling survey).
    ///
    /// Cleared wherever either input is written. Today that is exactly one
    /// place, `magnetic::field::strip_complex_channels`, which sets both to
    /// `None`; a `grep` for `acp_projector_overlap =` is the check, and the
    /// unit test `the_acp_memo_is_cleared_wherever_its_inputs_are` pins it.
    pub(crate) acp_hamiltonian_memo: Option<Matrix>,
    pub(crate) spin_coupling: Option<Vec<f64>>,
    /// The exact-kernel template of the direct-minimization mixers (theory
    /// §29.3): the geometry-only charge tables in their `ElectronicState` form
    /// and the generated options, so `∂F/∂P` can be applied analytically at
    /// any density mid-SCF. `None` unless a direct-minimization mixer runs.
    pub(crate) kernel_template: Option<std::sync::Arc<super::direct_minimization::KernelTemplate>>,
    pub(crate) parameters: ParameterStore,
    pub(crate) repulsion_elements: Option<Vec<crate::formula::RepulsionElement>>,
    pub(crate) repulsion_matrix: Option<Matrix>,
    pub(crate) repulsion_pair: Option<crate::formula::RepulsionPair>,
    /// The dispersion model of this SCC potential (parameters, reference
    /// data, and the per-potential SCF CN cache — see
    /// [`crate::formula::D4SRevBundle`]). `None` when D4 is disabled.
    pub(crate) dispersion: Option<DispersionSpec>,
    pub(crate) trace_charge_iterations: bool,
    pub(crate) print_charge_trace: bool,
    pub(crate) charge_trace: Vec<GeneratedChargeTraceFrame>,
    pub(crate) charge_evaluation: usize,
    /// Lazily-built per-shell-pair AES moment-integral cache (geometry/basis-fixed
    /// within this q-vSZP cycle; reused across inner SCF iterations to avoid the
    /// dominant SCF hot spot of re-evaluating the integrals every cycle).
    pub(crate) aes_moment_block_cache: Option<AesMomentBlockCache>,
    /// The image sums of the periodic two-body D4 energy, formed at the first
    /// evaluation.
    pub(crate) d4_pair_images:
        std::sync::OnceLock<std::sync::Arc<crate::formula::dispersion_model::ScfPairImages>>,
    /// The lattice sums of the periodic AES interaction, formed at the first
    /// evaluation ([`Self::periodic_aes_potential`]).
    pub(crate) aes_lattice: std::sync::OnceLock<
        std::sync::Arc<crate::formula::multipole::lattice_tensors::AesLatticeInteraction>,
    >,
    /// Set while a k-point SCF runs: every matrix of its cycles is
    /// translation-invariant on this torus. A response to a perturbation of
    /// one cell is not, so the driver removes it at its end.
    pub(crate) torus: Option<std::sync::Arc<crate::periodic::torus::TorusAlgebra>>,
    /// Uniform external electric field (a.u.), interaction E = -F . mu.
    pub(crate) electric_field: Option<[f64; 3]>,
    /// ALPB solvation state for THIS geometry (Born radii, surface areas, the
    /// interaction operator). Geometry-only, so it is built once per q-vSZP
    /// cycle and reused across every SCF iteration — the charges enter only
    /// through the contraction.
    pub(crate) solvation_state: Option<crate::solvation::SolvationState>,
    /// The correction of an NN model that reads the atomic charges and spin
    /// moments ([`crate::nn::density`]), at THIS geometry. The charge stage
    /// adds `E(q, 0)`, the spin stage of an unrestricted Fock the rest.
    pub(crate) density_head: Option<std::sync::Arc<crate::nn::DensityFunctional>>,
}

#[derive(Clone, Debug)]
pub struct GeneratedSccFockTerm {
    pub name: String,
    pub fock: Matrix,
}

#[derive(Clone, Debug)]
pub struct GeneratedSccShellPotentialTerm {
    pub name: String,
    pub shell_potential: Vec<f64>,
    pub fock: Matrix,
}

#[derive(Clone, Debug)]
pub struct GeneratedSccEnergyTerm {
    pub name: String,
    pub energy: f64,
}

#[derive(Clone, Debug)]
pub struct GeneratedSccFockBreakdown {
    pub energy: f64,
    pub fock: Matrix,
    pub energy_terms: Vec<GeneratedSccEnergyTerm>,
    pub terms: Vec<GeneratedSccFockTerm>,
    pub shell_terms: Vec<GeneratedSccShellPotentialTerm>,
    pub aes_fock_potential: Option<AesAtomicMultipolePotential>,
    pub aes_energy: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct GeneratedUnifiedExchangeComponents {
    pub(crate) energy: f64,
    pub(crate) direct_fock: Matrix,
    pub(crate) lambda_response_fock: Matrix,
}

/// The shell/atom-resolved kernel matrices the unified exchange stage runs on
/// (see [`GeneratedSccPotential::unified_exchange_kernel_inputs`]).
#[derive(Clone, Debug)]
pub(crate) struct UnifiedExchangeKernelInputs {
    pub(crate) g_shell: Matrix,
    pub(crate) k_atom: Matrix,
    pub(crate) shell_lambda: Matrix,
    pub(crate) ri: Vec<f64>,
    pub(crate) ao_atom: Vec<usize>,
    /// First AO index of each shell (the representative-AO map).
    pub(crate) rep: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GeneratedSccVariables {
    pub(crate) shell_charges: Vec<f64>,
    pub(crate) atomic_charges: Vec<f64>,
    pub(crate) dipoles: Vec<[f64; 3]>,
    pub(crate) quadrupoles: Vec<[[f64; 3]; 3]>,
}

impl GeneratedSccVariables {
    pub(crate) fn pack(&self) -> Vec<f64> {
        let mut packed = Vec::with_capacity(self.shell_charges.len() + 9 * self.dipoles.len());
        packed.extend_from_slice(&self.shell_charges);
        for dipole in &self.dipoles {
            packed.extend_from_slice(dipole);
        }
        for quadrupole in &self.quadrupoles {
            for &(row, col) in AES_QUAD_ROWCOL.iter() {
                packed.push(quadrupole[row][col]);
            }
        }
        packed
    }

    pub(crate) fn unpack(
        packed: &[f64],
        shell_count: usize,
        atom_count: usize,
        shell_atoms: &[usize],
    ) -> Result<GeneratedSccVariables> {
        let expected = shell_count + 9 * atom_count;
        if packed.len() != expected {
            return Err(GxtbError::DimensionMismatch {
                context: "generated SCC packed variables".to_string(),
                expected: format!("{expected} values"),
                actual: format!("{} values", packed.len()),
            });
        }
        let dipole_offset = shell_count;
        let quadrupole_offset = dipole_offset + 3 * atom_count;
        let shell_charges = packed[..shell_count].to_vec();
        let atomic_charges = mulliken_atomic_charges(&shell_charges, shell_atoms, atom_count)?;
        let mut dipoles = vec![[0.0; 3]; atom_count];
        for atom in 0..atom_count {
            for axis in 0..3 {
                dipoles[atom][axis] = packed[dipole_offset + 3 * atom + axis];
            }
        }
        let mut quadrupoles = vec![[[0.0; 3]; 3]; atom_count];
        for atom in 0..atom_count {
            for (component, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                let value = packed[quadrupole_offset + 6 * atom + component];
                quadrupoles[atom][row][col] = value;
                quadrupoles[atom][col][row] = value;
            }
        }
        Ok(GeneratedSccVariables {
            shell_charges,
            atomic_charges,
            dipoles,
            quadrupoles,
        })
    }
}

pub(crate) fn generated_scc_variable_component_rms(
    lhs: &GeneratedSccVariables,
    rhs: &GeneratedSccVariables,
) -> Result<(f64, f64, f64, f64)> {
    if lhs.shell_charges.len() != rhs.shell_charges.len()
        || lhs.atomic_charges.len() != rhs.atomic_charges.len()
        || lhs.dipoles.len() != rhs.dipoles.len()
        || lhs.quadrupoles.len() != rhs.quadrupoles.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "generated SCC variable component residual".to_string(),
            expected: format!(
                "{} shells, {} atoms, {} dipoles, {} quadrupoles",
                lhs.shell_charges.len(),
                lhs.atomic_charges.len(),
                lhs.dipoles.len(),
                lhs.quadrupoles.len()
            ),
            actual: format!(
                "{} shells, {} atoms, {} dipoles, {} quadrupoles",
                rhs.shell_charges.len(),
                rhs.atomic_charges.len(),
                rhs.dipoles.len(),
                rhs.quadrupoles.len()
            ),
        });
    }

    let shell_rms = slice_delta_rms(&lhs.shell_charges, &rhs.shell_charges);
    let atomic_rms = slice_delta_rms(&lhs.atomic_charges, &rhs.atomic_charges);

    let mut dipole_sum = 0.0;
    let mut dipole_count = 0usize;
    for (left, right) in lhs.dipoles.iter().zip(rhs.dipoles.iter()) {
        for axis in 0..3 {
            dipole_sum += (right[axis] - left[axis]).powi(2);
            dipole_count += 1;
        }
    }

    let mut quadrupole_sum = 0.0;
    let mut quadrupole_count = 0usize;
    for (left, right) in lhs.quadrupoles.iter().zip(rhs.quadrupoles.iter()) {
        for &(row, col) in AES_QUAD_ROWCOL.iter() {
            quadrupole_sum += (right[row][col] - left[row][col]).powi(2);
            quadrupole_count += 1;
        }
    }

    Ok((
        shell_rms,
        atomic_rms,
        if dipole_count == 0 {
            0.0
        } else {
            (dipole_sum / dipole_count as f64).sqrt()
        },
        if quadrupole_count == 0 {
            0.0
        } else {
            (quadrupole_sum / quadrupole_count as f64).sqrt()
        },
    ))
}

pub(crate) fn should_print_generated_scc_variables(cycle: usize) -> bool {
    let Some(spec) = crate::diagnostics::env_value("DIAG_PRINT_SCC_VARIABLES") else {
        return false;
    };
    let spec = spec.trim();
    if spec.eq_ignore_ascii_case("all") {
        return true;
    }
    spec.split(',').any(|item| {
        item.trim()
            .parse::<usize>()
            .is_ok_and(|requested| requested == cycle)
    })
}

pub(crate) fn print_generated_scc_variables(
    label: &str,
    cycle: usize,
    variables: &GeneratedSccVariables,
) {
    if !should_print_generated_scc_variables(cycle) {
        return;
    }
    eprintln!("RUST_SCCVAR label={label} cycle={cycle}");
    for (idx, value) in variables.shell_charges.iter().enumerate() {
        eprintln!("RUST_QSH label={label} cycle={cycle} idx={idx} value={value:.17e}");
    }
    for (idx, value) in variables.atomic_charges.iter().enumerate() {
        eprintln!("RUST_QAT label={label} cycle={cycle} idx={idx} value={value:.17e}");
    }
    for (atom, dipole) in variables.dipoles.iter().enumerate() {
        for (axis, value) in dipole.iter().enumerate() {
            eprintln!(
                "RUST_DPAT label={label} cycle={cycle} atom={atom} axis={axis} value={value:.17e}"
            );
        }
    }
    for (atom, quadrupole) in variables.quadrupoles.iter().enumerate() {
        for (component, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
            eprintln!(
                "RUST_QPAT label={label} cycle={cycle} atom={atom} comp={component} value={:.17e}",
                quadrupole[row][col]
            );
        }
    }
}

pub(crate) fn slice_delta_rms(lhs: &[f64], rhs: &[f64]) -> f64 {
    if lhs.is_empty() {
        0.0
    } else {
        let sum = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(left, right)| (right - left).powi(2))
            .sum::<f64>();
        (sum / lhs.len() as f64).sqrt()
    }
}

pub(crate) fn masked_second_order_charge_energy_potential(
    q_shell: &[f64],
    shell_atoms: &[usize],
    gamma: &Matrix,
    exclude_same_atom: bool,
    exclude_diagonal: bool,
) -> Result<crate::formula::SecondOrderChargeResult> {
    let nshell = q_shell.len();
    if shell_atoms.len() != nshell || gamma.nrows() != nshell || gamma.ncols() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "masked second-order charge kernel".to_string(),
            expected: format!("{nshell} shell atoms and {nshell}x{nshell} gamma"),
            actual: format!(
                "{} shell atoms and {}x{} gamma",
                shell_atoms.len(),
                gamma.nrows(),
                gamma.ncols()
            ),
        });
    }

    let mut shell_potential = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if exclude_diagonal && i == j {
                continue;
            }
            if exclude_same_atom && shell_atoms[i] == shell_atoms[j] {
                continue;
            }
            shell_potential[i] += gamma[(i, j)] * q_shell[j];
        }
    }
    let energy = 0.5
        * q_shell
            .iter()
            .zip(shell_potential.iter())
            .map(|(q, v)| q * v)
            .sum::<f64>();
    Ok(crate::formula::SecondOrderChargeResult {
        energy,
        shell_potential,
    })
}

impl GeneratedSccPotential {
    /// AES uses the same parameter version as the other terms in this Fock.
    pub(crate) fn aes_parameters(&self) -> Option<&ParameterStore> {
        self.aes_enabled.then_some(&self.parameters)
    }

    /// Whether this potential's SCF exchange is the UNIFIED stage
    /// (`formula::fock::kfock_unified_scf`) rather than the split MFX /
    /// BOCORR / OFX legs: the default (`DIAG_SPLIT_KFOCK` selects the split
    /// path), and only when every kernel it reads is present.
    pub(crate) fn uses_unified_kfock(&self) -> bool {
        let requested_unified_kfock = crate::diagnostics::flag("DIAG_UNIFIED_KFOCK")
            || !crate::diagnostics::env_flag("DIAG_SPLIT_KFOCK");
        requested_unified_kfock
            && self.mfx_gamma.is_some()
            && self.mfx_bocorr.is_some()
            && self.ofx_lambda.is_some()
            && self.ofx_kq.is_some()
    }

    /// Whether the exchange stage may read its adjoint products from the
    /// forward ones, which changes the last digits.
    fn shares_exchange_products(&self) -> bool {
        self.molecule.cell().is_some() || super::image_folds::molecules_on_kernels()
    }

    /// `F P S − S P F`. For symmetric matrices the second term is the transpose
    /// of the first, up to the last digits.
    pub(super) fn fock_commutator_residual(
        &self,
        fock: &Matrix,
        density: &Matrix,
        overlap: &Matrix,
    ) -> Result<Matrix> {
        if !self.shares_exchange_products() {
            return generated_fock_commutator_residual(fock, density, overlap);
        }
        let torus = self.torus.as_deref();
        let product = crate::periodic::torus::product;
        let mut residual = product(torus, fock, &product(torus, density, overlap)?)?;
        crate::matrix::antisymmetrize(&mut residual);
        Ok(residual)
    }

    /// The D4-S-rev dispersion bundle, when this potential carries one.
    /// The ALPB solvation state for this geometry, if a solvent was requested.
    pub(crate) fn solvation_state(&self) -> Option<&crate::solvation::SolvationState> {
        self.solvation_state.as_ref()
    }

    /// Drop the solvation state — TEST ONLY, so a gate can isolate the ALPB
    /// channel by differencing the production Fock with and without it.
    #[cfg(test)]
    pub(crate) fn clear_solvation_state_for_test(&mut self) {
        self.solvation_state = None;
    }

    pub(crate) fn d4srev(&self) -> Option<&crate::formula::D4SRevBundle> {
        self.dispersion
            .as_ref()
            .and_then(crate::formula::DispersionSpec::as_d4srev)
    }

    pub(crate) fn charge_shell_charges_for_density(&self, density: &Matrix) -> Result<Vec<f64>> {
        mulliken_shell_charges(
            &self.reference_shell_populations,
            density,
            &self.overlap,
            &self.ao_shell,
        )
    }

    /// Energy and potentials of `multipoles` in the periodic AES interaction
    /// of this molecule (`fock_second_order_only` as in
    /// [`crate::formula::aes_atomic_multipole_energy_potential_periodic`]).
    pub(crate) fn periodic_aes_potential(
        &self,
        cell: &crate::periodic::Lattice,
        multipoles: &crate::formula::AesAtomicMultipoles,
        fock_second_order_only: bool,
    ) -> Result<crate::formula::AesAtomicMultipolePotential> {
        use crate::formula::multipole::lattice_tensors::{AesLatticeInteraction, supports};
        let positions: Vec<_> = self
            .molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .collect();
        if supports(multipoles) {
            let interaction = match self.aes_lattice.get() {
                Some(interaction) => interaction,
                None => {
                    let built = AesLatticeInteraction::new(&positions, multipoles, cell)?;
                    self.aes_lattice.get_or_init(|| std::sync::Arc::new(built))
                }
            };
            // A copy of this potential may have been given another geometry.
            if interaction.serves(&positions, multipoles, cell) {
                return interaction.potential(multipoles);
            }
        }
        crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions,
            multipoles,
            cell,
            fock_second_order_only,
        )
    }

    pub(crate) fn ensure_aes_moment_block_cache(&mut self) -> Result<()> {
        if self.aes_enabled
            && self.aes_multipole_parameters.is_some()
            && self.aes_moment_block_cache.is_none()
        {
            let _scope = profiler::profile_scope("generated_scf.potential.aes.cache_build");
            self.aes_moment_block_cache = Some(build_aes_moment_block_cache(
                &self.shells,
                self.molecule.cell(),
            )?);
        }
        Ok(())
    }

    pub(crate) fn scc_variables_from_density(
        &mut self,
        density: &Matrix,
    ) -> Result<GeneratedSccVariables> {
        let shell_charges = self.charge_shell_charges_for_density(density)?;
        let nat = self.molecule.len();
        let atomic_charges = mulliken_atomic_charges(&shell_charges, &self.shell_atoms, nat)?;
        let (dipoles, quadrupoles) = if self.aes_enabled && self.aes_multipole_parameters.is_some()
        {
            self.ensure_aes_moment_block_cache()?;
            let aes_parameters = self
                .aes_multipole_parameters
                .as_ref()
                .expect("AES multipole parameters present above");
            let aes_cache = self
                .aes_moment_block_cache
                .as_ref()
                .expect("AES moment-block cache built above");
            let multipoles = build_aes_atomic_multipoles(
                aes_parameters,
                &self.molecule,
                &self.shells,
                aes_cache,
                density,
                &atomic_charges,
            )?;
            (multipoles.dipoles, multipoles.quadrupoles)
        } else {
            (vec![[0.0; 3]; nat], vec![[[0.0; 3]; 3]; nat])
        };
        Ok(GeneratedSccVariables {
            shell_charges,
            atomic_charges,
            dipoles,
            quadrupoles,
        })
    }

    pub(crate) fn initial_scc_variables_from_atomic_charges(
        &self,
        atomic_charges: &[f64],
    ) -> Result<GeneratedSccVariables> {
        let nat = self.molecule.len();
        if atomic_charges.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "initial SCC atomic charges".to_string(),
                expected: format!("{nat} atomic charges"),
                actual: format!("{} atomic charges", atomic_charges.len()),
            });
        }
        let mut atom_reference = vec![0.0; nat];
        let mut atom_shell_count = vec![0usize; nat];
        for (shell, &atom) in self.shell_atoms.iter().enumerate() {
            atom_reference[atom] += self.reference_shell_populations[shell];
            atom_shell_count[atom] += 1;
        }
        let mut shell_charges = vec![0.0; self.shell_atoms.len()];
        for (shell, &atom) in self.shell_atoms.iter().enumerate() {
            let denom = atom_reference[atom];
            shell_charges[shell] = if denom.abs() > 1.0e-14 {
                self.reference_shell_populations[shell] / denom * atomic_charges[atom]
            } else {
                atomic_charges[atom] / atom_shell_count[atom].max(1) as f64
            };
        }
        Ok(GeneratedSccVariables {
            shell_charges,
            atomic_charges: atomic_charges.to_vec(),
            dipoles: vec![[0.0; 3]; nat],
            quadrupoles: vec![[[0.0; 3]; 3]; nat],
        })
    }

    /// The AO overlap matrix `S`.
    ///
    /// Exposed for the same reason as [`Self::ao_angular_momenta`]: the one
    /// gate that ties `spin::angular`'s `L⃗` to this crate's real-harmonic
    /// convention measures the production overlap of a ROTATED molecule
    /// against `D(R)ᴴ S D(R)`, and that comparison has to be made from
    /// outside the crate or it is not measuring the integral code at all.
    #[must_use]
    pub fn overlap_matrix(&self) -> &Matrix {
        &self.overlap
    }

    /// The angular momentum `l` of the shell each AO belongs to.
    ///
    /// The spin-orbit operator (`spin::spin_orbit`) is built shell by shell —
    /// `L⃗·S⃗` acts INSIDE one shell and is zero between shells — and its gates
    /// live outside the crate, so the shell structure has to be reachable from
    /// there. Returned per AO rather than per shell because that is the index
    /// every consumer of it walks.
    #[must_use]
    pub fn ao_angular_momenta(&self) -> Vec<usize> {
        self.ao_shell
            .iter()
            .map(|&shell| self.shells[shell].angular_momentum)
            .collect()
    }

    /// The shell index of each AO.
    #[must_use]
    pub fn ao_shell_indices(&self) -> &[usize] {
        &self.ao_shell
    }

    pub fn nonlinear_energy_fock_breakdown(
        &mut self,
        density: &Matrix,
    ) -> Result<GeneratedSccFockBreakdown> {
        self.nonlinear_energy_and_fock_inner(density, true)
    }

    /// Per-term SCC breakdown at the NEUTRAL sad state (all shell charges,
    /// dipoles, and quadrupoles zero; zero density for the density-driven
    /// terms). This is the state of the reference implementation's first SCF cycle, so
    /// the per-term shell potentials expose each term's constant (reference)
    /// part for direct comparison against the reference-derived cycle-1 vsh waterfall.
    pub fn nonlinear_energy_fock_breakdown_at_neutral(
        &mut self,
    ) -> Result<GeneratedSccFockBreakdown> {
        let zero_density = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        let neutral_charges = vec![0.0; self.molecule.len()];
        let variables = self.initial_scc_variables_from_atomic_charges(&neutral_charges)?;
        self.nonlinear_energy_and_fock_inner_with_variables(&zero_density, &variables, true)
    }

    pub fn nonlinear_energy_and_fock(&mut self, density: &Matrix) -> Result<(f64, Matrix)> {
        let breakdown = self.nonlinear_energy_and_fock_inner(density, false)?;
        Ok((breakdown.energy, breakdown.fock))
    }

    /// The ANALYTIC field-coupling operator `H'^κ = ∂F/∂F_κ|_P` for a UNIT
    /// field along `direction` — exactly the (density-independent) Fock the
    /// production external-field block adds per unit field strength: the
    /// Mulliken-charge channel (`−direction·R_A` shell potential through the
    /// production AO map) plus the AES atomic-dipole channel
    /// (`dipole_potential = −direction`). Consumed by the response module
    /// (polarizability RHS/observable); replaces the field-direction finite
    /// difference (both channels are linear in the field, so this IS the
    /// derivative).
    ///
    /// Takes `&mut self` only to fill the lazy AES moment-block memo; see
    /// [`GeneratedSccPotential::field_coupling_fock_shared`] for the
    /// shared-borrow form, which returns the SAME matrix.
    pub(crate) fn field_coupling_fock(&mut self, direction: [f64; 3]) -> Result<Matrix> {
        self.ensure_aes_moment_block_cache()?;
        self.field_coupling_fock_shared(direction)
    }

    /// [`GeneratedSccPotential::field_coupling_fock`] through a SHARED
    /// borrow.
    ///
    /// The only reason the `&mut` form needs `&mut` is the lazy AES
    /// moment-block memo, which is a pure function of `shells` and the cell —
    /// so a caller that holds the potential immutably (the `Perturbation`
    /// surface, whose `ResponseContext` is shared by contract, design §2.1) can
    /// reuse the memo when it is there and build a throwaway one when it is
    /// not. On any converged SCF state with AES active the memo IS there, so
    /// nothing is built.
    ///
    /// This exists so `crate::response::perturbation::ElectricField` does not
    /// have to deep-clone the whole potential — every SCC matrix, every
    /// parameter block — to obtain a `&mut`. The result is
    /// bit-identical to the `&mut` form by construction: same inputs, same
    /// operations, same order.
    pub(crate) fn field_coupling_fock_shared(&self, direction: [f64; 3]) -> Result<Matrix> {
        self.field_coupling_fock_with_parity(direction, AesMomentParity::Symmetric)
    }

    pub(crate) fn field_coupling_fock_with_parity(
        &self, direction: [f64; 3], parity: AesMomentParity,
    ) -> Result<Matrix> {
        let mut fock = self.electric_field_population_fock(direction)?;
        // Both parameter sets, or no AES channel at all — the same condition
        // `ensure_aes_moment_block_cache` builds the memo under.
        let aes = match (
            self.aes_parameters(),
            self.aes_multipole_parameters.as_ref(),
        ) {
            (Some(aes), Some(_)) => Some(aes),
            _ => None,
        };
        if let Some(aes) = aes {
            let nat = self.molecule.len();
            let field_potential = crate::formula::AesAtomicMultipolePotential {
                energy: 0.0,
                charge_potential: vec![0.0; nat],
                dipole_potential: vec![[-direction[0], -direction[1], -direction[2]]; nat],
                quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
            };
            let view = aes.gxtb();
            // The memo when it exists (the converged-state case), a local
            // build otherwise — never a clone of the potential.
            let built;
            let cache = match self.aes_moment_block_cache.as_ref() {
                Some(cache) => cache,
                None => {
                    built = build_aes_moment_block_cache(&self.shells, self.molecule.cell())?;
                    &built
                }
            };
            let field_fock = aes_multipole_fock_with_parity(
                &view, &self.shells, cache, &field_potential, parity,
            )?;
            fock.add_assign(&field_fock)?;
        }
        if parity == AesMomentParity::Symmetric {
            fock.symmetrize();
        }
        Ok(fock)
    }

    /// The electric field's shell-population operator on this metric.
    /// The full London phase also uses it on the antisymmetric imaginary
    /// metric channel, before Hermitian recombination.
    fn electric_field_population_fock(&self, direction: [f64; 3]) -> Result<Matrix> {
        let n = self.overlap.nrows();
        let mut fock = Matrix::zeros(n, n);
        let mut field_shell_potential = vec![0.0; self.shell_atoms.len()];
        for (shell, &atom) in self.shell_atoms.iter().enumerate() {
            let position = self.molecule.atoms()[atom].position;
            field_shell_potential[shell] = -(direction[0] * position[0]
                + direction[1] * position[1]
                + direction[2] * position[2]);
        }
        if self.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(
                &mut fock,
                &self.overlap,
                &self.ao_shell,
                &field_shell_potential,
            )?;
        } else {
            add_shell_potential_to_ao(
                &mut fock,
                &self.overlap,
                &self.ao_shell,
                &field_shell_potential,
            )?;
        }
        Ok(fock)
    }

    pub(crate) fn nonlinear_energy_and_fock_inner(
        &mut self,
        density: &Matrix,
        collect_terms: bool,
    ) -> Result<GeneratedSccFockBreakdown> {
        let variables = self.scc_variables_from_density(density)?;
        if crate::diagnostics::flag("DIAG_PRINT_DENSITY_SCC_VARIABLES") {
            self.charge_evaluation += 1;
            print_generated_scc_variables("density", self.charge_evaluation, &variables);
        }
        self.nonlinear_energy_and_fock_inner_with_variables(density, &variables, collect_terms)
    }

    pub(crate) fn nonlinear_energy_and_fock_inner_with_variables(
        &mut self,
        density: &Matrix,
        variables: &GeneratedSccVariables,
        collect_terms: bool,
    ) -> Result<GeneratedSccFockBreakdown> {
        self.nonlinear_energy_and_fock_with_aes_parity(
            density,
            variables,
            collect_terms,
            AesMomentParity::Symmetric,
        )
    }

    pub(crate) fn nonlinear_energy_and_fock_with_aes_parity(
        &mut self,
        density: &Matrix,
        variables: &GeneratedSccVariables,
        collect_terms: bool,
        parity: AesMomentParity,
    ) -> Result<GeneratedSccFockBreakdown> {
        let _scope = profiler::profile_scope("generated_scf.potential");
        let mut fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        // Diagnostic: env-gated per-term Fock decomposition (deltas printed to
        // stderr as `TF <term> <i> <j> <value>`). Used to attribute the
        // converged-Fock residual vs the reference implementation to individual SCC terms.
        let dump_term_fock = crate::diagnostics::flag("DIAG_DUMP_TERM_FOCK");
        let mut energy_terms = Vec::new();
        let mut terms = Vec::new();
        let mut shell_terms = Vec::new();
        let mut aes_fock_potential_diagnostic = None;
        let mut prev_tf = if dump_term_fock || collect_terms {
            fock.clone()
        } else {
            Matrix::zeros(0, 0)
        };
        macro_rules! dump_tf {
            ($name:expr) => {
                if dump_term_fock || collect_terms {
                    let mut delta = Matrix::zeros(fock.nrows(), fock.ncols());
                    for i in 0..fock.nrows() {
                        for j in 0..fock.ncols() {
                            let d = fock[(i, j)] - prev_tf[(i, j)];
                            delta[(i, j)] = d;
                            if d.abs() > 1e-10 {
                                if dump_term_fock {
                                    eprintln!("TF {} {} {} {:.10}", $name, i, j, d);
                                }
                            }
                        }
                    }
                    if collect_terms {
                        terms.push(GeneratedSccFockTerm {
                            name: $name.to_string(),
                            fock: delta,
                        });
                    }
                    // `clone_from` and not `prev_tf = fock.clone()`: the write
                    // goes through the existing buffer, so the last term's
                    // update (which nothing reads afterwards) is a store rather
                    // than a dead local assignment, and no matrix is allocated
                    // per term.
                    prev_tf.clone_from(&fock);
                }
            };
        }
        macro_rules! record_energy {
            ($name:expr, $value:expr) => {
                if collect_terms {
                    energy_terms.push(GeneratedSccEnergyTerm {
                        name: $name.to_string(),
                        energy: $value,
                    });
                }
            };
        }
        macro_rules! record_shell_tf {
            ($name:expr, $potential:expr, $population_sign:expr) => {
                if collect_terms {
                    if crate::diagnostics::flag("DIAG_DUMP_SHELLTF") {
                        let pv = $potential;
                        let body = pv
                            .iter()
                            .map(|v| format!("{v:.12}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        eprintln!("SHELLTF {} [{}]", $name, body);
                    }
                    let mut shell_fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
                    if $population_sign {
                        add_shell_population_potential_to_ao(
                            &mut shell_fock,
                            &self.overlap,
                            &self.ao_shell,
                            $potential,
                        )?;
                    } else {
                        add_shell_potential_to_ao(
                            &mut shell_fock,
                            &self.overlap,
                            &self.ao_shell,
                            $potential,
                        )?;
                    }
                    shell_terms.push(GeneratedSccShellPotentialTerm {
                        name: $name.to_string(),
                        shell_potential: $potential.to_vec(),
                        fock: shell_fock,
                    });
                }
            };
        }
        let shell_charges = variables.shell_charges.clone();
        let atomic_charges = variables.atomic_charges.clone();

        // the foundation work (SCC variables only): every charge-family term evaluated as
        // pure data in the historical order (see charge_stage.rs for the
        // bit-parity contract). The DC-SCC driver reuses the same stage.
        let stage = self.charge_stage(variables, collect_terms)?;
        let mut energy = stage.energy;
        let first_order_energy = stage.first_order_energy;
        let second_order_energy = stage.second_order_energy;
        let third_order_energy = stage.third_order_energy;
        let fourth_order_energy = stage.fourth_order_energy;
        let aes_energy_total = stage.aes_energy;
        if collect_terms {
            aes_fock_potential_diagnostic = stage.aes_fock_potential.clone();
        }

        // Replay the per-term diagnostic records through the historical
        // record_energy!/record_shell_tf! bodies (vec order preserved; only
        // the stderr interleaving with the TF dumps differs).
        if collect_terms {
            for record in &stage.records {
                match record {
                    ChargeRecord::Energy { name, energy } => {
                        energy_terms.push(GeneratedSccEnergyTerm {
                            name: name.to_string(),
                            energy: *energy,
                        });
                    }
                    ChargeRecord::ShellTf {
                        name,
                        potential,
                        population_sign,
                    } => {
                        if crate::diagnostics::flag("DIAG_DUMP_SHELLTF") {
                            let body = potential
                                .iter()
                                .map(|v| format!("{v:.12}"))
                                .collect::<Vec<_>>()
                                .join(",");
                            eprintln!("SHELLTF {} [{}]", name, body);
                        }
                        let mut shell_fock =
                            Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
                        if *population_sign {
                            add_shell_population_potential_to_ao(
                                &mut shell_fock,
                                &self.overlap,
                                &self.ao_shell,
                                potential,
                            )?;
                        } else {
                            add_shell_potential_to_ao(
                                &mut shell_fock,
                                &self.overlap,
                                &self.ao_shell,
                                potential,
                            )?;
                        }
                        shell_terms.push(GeneratedSccShellPotentialTerm {
                            name: name.to_string(),
                            shell_potential: potential.clone(),
                            fock: shell_fock,
                        });
                    }
                }
            }
        }

        // the foundation work apply: the direct-Fock operations at their historical
        // sequence positions, then the accumulated isotropic shell map.
        for op in &stage.ops {
            match op {
                ChargeFockOp::ShellPopulationPotential { potential } => {
                    add_shell_population_potential_to_ao(
                        &mut fock,
                        &self.overlap,
                        &self.ao_shell,
                        potential,
                    )?;
                }
                ChargeFockOp::AesMultipoleFock {
                    potential,
                    dump_label,
                } => {
                    let view = self
                        .aes_parameters()
                        .expect("AES parameters present for an AES Fock op")
                        .gxtb();
                    let aes_fock = {
                        let _scope =
                            profiler::profile_scope("generated_scf.potential.aes.fock_assemble");
                        aes_multipole_fock_with_parity(
                            &view,
                            &self.shells,
                            self.aes_moment_block_cache
                                .as_ref()
                                .expect("AES moment-block cache built by the charge stage"),
                            potential,
                            parity,
                        )?
                    };
                    fock.add_assign(&aes_fock)?;
                    dump_tf!(*dump_label);
                }
                ChargeFockOp::DumpOnly { dump_label } => {
                    dump_tf!(*dump_label);
                }
            }
        }
        let shell_potential = &stage.shell_potential;
        if self.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(
                &mut fock,
                &self.overlap,
                &self.ao_shell,
                shell_potential,
            )?;
        } else {
            add_shell_potential_to_ao(&mut fock, &self.overlap, &self.ao_shell, shell_potential)?;
            dump_tf!("charge_shell");
        }

        // `H^ACP` is built ONCE per potential, not once per SCC cycle: both of
        // its inputs are fixed for the life of this potential, and the build
        // was 35 % of a 648-atom single point (see `acp_hamiltonian_memo`).
        if self.acp_hamiltonian_memo.is_none()
            && let Some(projector_overlap) = &self.acp_projector_overlap
        {
            // Instrumented so the memo's effect is a COUNT and not an
            // inference from wall time on a shared box: under
            // `RUST_GXTB_PROFILE` this scope reports `calls = 1` beside
            // `scc.acp.contract`'s one call per SCC cycle, and its `total_ms`
            // is the work the memo removes from every cycle after the first.
            let _scope = crate::profiler::profile_scope("scc.acp.hamiltonian_build");
            self.acp_hamiltonian_memo = Some(match &self.acp_projector_weights {
                Some(weights) => acp_hamiltonian_weighted(projector_overlap, weights)?,
                None => acp_hamiltonian(projector_overlap)?,
            });
        }
        if let Some(acp_hamiltonian) = &self.acp_hamiltonian_memo {
            let _scope = crate::profiler::profile_scope("scc.acp.contract");
            // Only the ENERGY and the Hamiltonian are wanted here. The
            // `projector_overlap_adjoint` that `acp_energy_fock{,_weighted}`
            // also builds — two products and a density transpose — belongs to
            // the gradient assembly and was being discarded every cycle.
            let acp_energy = acp_energy_with_hamiltonian(acp_hamiltonian, density)?;
            energy += acp_energy;
            record_energy!("acp", acp_energy);
            match crate::diagnostics::env_value("DIAG_ACP_SCALE")
                .and_then(|s| s.parse::<f64>().ok())
            {
                Some(f) => fock.add_assign(&acp_hamiltonian.scaled(f))?,
                None => fock.add_assign(acp_hamiltonian)?,
            }
            dump_tf!("acp");
        }

        // V161 UNIFIED get_kfock: the reference implementation's single-stage exchange
        // Fock, replacing the four SPLIT adds below (MFX + BOCORR + OFX-onsite + VSH
        // level-shift). The split path independently S-transforms + finalizes each term and
        // drops the MFX×OFX cross terms on the same off-diagonal block — the under-polarization
        // bug. Kernels map exactly to the reference implementation's reference-derived ones (verified): g_shell =
        // self.mfx_gamma, k_atom = self.mfx_bocorr, S = self.overlap (plain AO overlap, == the
        // reference-derived W2), lambda = shell-reduced build_dynamic_ofx_lambda, RI = lambda_ll/(2(2l+1)).
        // The full recipe is validated to 1e-16 (fock.rs::kfock_unified + its test).
        // Default to the reference implementation-matched unified path. DIAG_SPLIT_KFOCK restores
        // the older split path for diagnostics.
        let unified_kfock = self.uses_unified_kfock();
        if unified_kfock
            && let (Some(gamma), Some(bocorr), Some(base_lambda), Some(kq)) = (
                &self.mfx_gamma,
                &self.mfx_bocorr,
                &self.ofx_lambda,
                &self.ofx_kq,
            )
        {
            let lambda_ao =
                build_dynamic_ofx_lambda(base_lambda, kq, &self.ao_shell, &shell_charges);
            let nsh = self.shells.len();
            // Representative AO per shell (lambda is block-constant within a shell).
            let mut rep = vec![usize::MAX; nsh];
            for (ao, &sh) in self.ao_shell.iter().enumerate() {
                if rep[sh] == usize::MAX {
                    rep[sh] = ao;
                }
            }
            let mut shell_lambda = Matrix::zeros(nsh, nsh);
            for a in 0..nsh {
                for b in 0..nsh {
                    shell_lambda[(a, b)] = lambda_ao[(rep[a], rep[b])];
                }
            }
            // self.mfx_gamma is ALSO AO-expanded (nao×nao, shell-block-constant); reduce
            // it to nshell×nshell the same way (indexing by ao_shell would read the wrong
            // AO rows and break molecular symmetry, e.g. CH4 H atoms reading C_p rows).
            let mut g_shell = Matrix::zeros(nsh, nsh);
            for a in 0..nsh {
                for b in 0..nsh {
                    g_shell[(a, b)] = gamma[(rep[a], rep[b])];
                }
            }
            // RI (onsite diagonal self-exchange) is derived from the onsite lambda:
            // RI_l = lambda_ll / (2*(2l+1)) (water-verified: O_p 0.0077775/6 = 0.0012963).
            let mut ri = vec![0.0; nsh];
            for (l, shell) in self.shells.iter().enumerate() {
                let lang = shell.angular_momentum as f64;
                ri[l] = shell_lambda[(l, l)] / (2.0 * (2.0 * lang + 1.0));
            }
            let ao_atom: Vec<usize> = self
                .ao_shell
                .iter()
                .map(|&sh| self.shell_atoms[sh])
                .collect();
            // self.mfx_bocorr is AO-EXPANDED (nao×nao, atom-block-constant; see
            // build_bocorr_kernel -> expand_atom_matrix_to_ao). kfock_unified's
            // atom_hadamard_add expects an ATOM-indexed (nat×nat) kernel, so reduce it
            // back via a representative AO per atom (indexing the nao×nao matrix with atom
            // indices would read the wrong rows and break molecular symmetry).
            let nat = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
            let mut rep_atom = vec![usize::MAX; nat];
            for (ao, &at) in ao_atom.iter().enumerate() {
                if rep_atom[at] == usize::MAX {
                    rep_atom[at] = ao;
                }
            }
            let mut k_atom = Matrix::zeros(nat, nat);
            for a in 0..nat {
                for b in 0..nat {
                    k_atom[(a, b)] = bocorr[(rep_atom[a], rep_atom[b])];
                }
            }
            let unified = crate::formula::fock::kfock_unified_scf(
                density,
                &self.overlap,
                &g_shell,
                &k_atom,
                &shell_lambda,
                &ri,
                &self.ao_shell,
                &ao_atom,
                self.torus.as_deref(),
                self.shares_exchange_products(),
            )?;
            let k = &unified.fock;
            if crate::diagnostics::flag("DIAG_UNIFIED_SYM") {
                // Is lambda_ao block-constant per shell? (rep-AO reduction is lossy if not.)
                let mut bc = 0.0_f64;
                for u in 0..lambda_ao.nrows() {
                    for v in 0..lambda_ao.ncols() {
                        let d = (lambda_ao[(u, v)]
                            - shell_lambda[(self.ao_shell[u], self.ao_shell[v])])
                            .abs();
                        bc = bc.max(d);
                    }
                }
                eprintln!("lambda_ao block-constancy dev = {bc:.3e}  (0 => shell-resolved)");
                let fmt = |m: &Matrix| -> String {
                    (0..m.nrows())
                        .map(|i| {
                            (0..m.ncols())
                                .map(|j| format!("{:.17e}", m[(i, j)]))
                                .collect::<Vec<_>>()
                                .join(",")
                        })
                        .collect::<Vec<_>>()
                        .join(" | ")
                };
                eprintln!(
                    "g_shell({}x{}): {}",
                    gamma.nrows(),
                    gamma.ncols(),
                    fmt(gamma)
                );
                eprintln!(
                    "k_atom({}x{}): {}",
                    k_atom.nrows(),
                    k_atom.ncols(),
                    fmt(&k_atom)
                );
                eprintln!(
                    "shell_charges=[{}]",
                    shell_charges
                        .iter()
                        .map(|q| format!("{q:.17e}"))
                        .collect::<Vec<_>>()
                        .join(",")
                );
                eprintln!(
                    "shell_lambda({}x{}): {}",
                    shell_lambda.nrows(),
                    shell_lambda.ncols(),
                    fmt(&shell_lambda)
                );
                eprintln!(
                    "ri=[{}]",
                    ri.iter()
                        .map(|value| format!("{value:.17e}"))
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }
            if crate::diagnostics::flag("DIAG_UNIFIED_SYM") {
                let asym = |m: &Matrix| -> f64 {
                    let mut a = 0.0;
                    for i in 0..m.nrows() {
                        for j in 0..m.ncols() {
                            a = f64::max(a, (m[(i, j)] - m[(j, i)]).abs());
                        }
                    }
                    a
                };
                eprintln!(
                    "SYM: gamma={:.2e} bocorr={:.2e} S={:.2e} shell_lambda={:.2e} K={:.2e} P={:.2e}",
                    asym(gamma),
                    asym(bocorr),
                    asym(&self.overlap),
                    asym(&shell_lambda),
                    asym(k),
                    asym(density)
                );
            }
            let e_unified = unified.energy;
            if crate::diagnostics::flag("DIAG_UNIFIED_DEBUG") {
                let kd: Vec<String> = (0..k.nrows())
                    .map(|i| format!("{:.5}", k[(i, i)]))
                    .collect();
                let pd: Vec<String> = (0..density.nrows())
                    .map(|i| format!("{:.5}", density[(i, i)]))
                    .collect();
                eprintln!(
                    "unified_kfock: E={e_unified:.8}\n  Kdiag=[{}]\n  Pdiag=[{}]",
                    kd.join(", "),
                    pd.join(", ")
                );
            }
            energy += e_unified;
            record_energy!("unified_kfock", e_unified);
            fock.add_assign(k)?;
            dump_tf!("unified_kfock");
            // The diagonal onsite-FX symv terms are now part of unified_kfock.  The
            // remaining VSH value is the separate shell field consumed by add_pot_to_h1.
            if !crate::diagnostics::env_flag("DIAG_UNIFIED_NO_VSH") {
                let mut lambda_total_adjoint = unified.lambda_adjoint.clone();
                for (sh, shell) in self.shells.iter().enumerate() {
                    let lang = shell.angular_momentum as f64;
                    lambda_total_adjoint[(sh, sh)] +=
                        unified.ri_adjoint[sh] / (2.0 * (2.0 * lang + 1.0));
                }
                let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
                for a in 0..nsh {
                    for b in 0..nsh {
                        base_shell_lambda[(a, b)] = base_lambda[(rep[a], rep[b])];
                    }
                }
                let kq_shell: Vec<f64> = rep.iter().map(|&ao| kq[ao]).collect();
                let lambda_response = dynamic_ofx_lambda_response_potential(
                    &lambda_total_adjoint,
                    &base_shell_lambda,
                    &kq_shell,
                );
                record_shell_tf!("ofx.lambda_response", &lambda_response, false);
                let vsh = lambda_response;
                record_shell_tf!("ofx.level_shift_vsh", &vsh, false);
                crate::scf::add_shell_potential_to_ao(
                    &mut fock,
                    &self.overlap,
                    &self.ao_shell,
                    &vsh,
                )?;
                dump_tf!("unified_vsh_potential");
            }
        }

        // The MFX overlap is built only for a potential that runs this split
        // path (design §12 (the scaling survey)); one that would reach it without the overlap is
        // refused, never silently left without its MFX term.
        if !unified_kfock && self.mfx_gamma.is_some() && self.mfx_overlap.is_none() {
            return Err(GxtbError::InvalidInput(
                "the split exchange path needs the MFX overlap, which is built only for a \
                 potential that does not run the unified exchange stage"
                    .to_string(),
            ));
        }
        if let (false, Some(overlap), Some(gamma)) =
            (unified_kfock, &self.mfx_overlap, &self.mfx_gamma)
        {
            let _scope = profiler::profile_scope("generated_scf.potential.mfx");
            // The SCF cycle only needs energy + Fock; the lean path skips the
            // gradient adjoints and uses the GEMM factorization above the
            // faer threshold.
            let no_post_scale = crate::diagnostics::flag("DIAG_NO_POST_SCALE");
            let (mfx_energy, mfx_fock) = if let (false, Some(post_scale)) =
                (no_post_scale, &self.mfx_post_scale)
            {
                if crate::diagnostics::flag("DIAG_DUMP_POST_SCALE") {
                    let n = post_scale.nrows();
                    let d: Vec<String> = (0..n)
                        .map(|i| format!("{:.4}", post_scale[(i, i)]))
                        .collect();
                    let off: Vec<String> = (0..n)
                        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
                        .take(6)
                        .map(|(i, j)| format!("[{i},{j}]={:.4}", post_scale[(i, j)]))
                        .collect();
                    eprintln!(
                        "post_scale diag=[{}]  some_offdiag: {}",
                        d.join(", "),
                        off.join(" ")
                    );
                }
                let mfx = mfx_energy_fock_overlap_post_scaled(density, overlap, gamma, post_scale)?;
                (mfx.energy, mfx.fock)
            } else {
                mfx_energy_fock(density, overlap, gamma)?
            };
            energy += mfx_energy;
            record_energy!("mfx", mfx_energy);
            fock.add_assign(&mfx_fock)?;
            dump_tf!("mfx");
            if let Some(bocorr_kernel) = &self.mfx_bocorr {
                // BOCORR is a separate exchange path using the ordinary AO overlap.
                // reference analysis V128 (reference atom_hadamard_add): the reference applies the
                // atom-pair kat ELEMENT-WISE on the dual density P̃=½(PS+SP) and maps
                // back to AO via the symmetric dual transform K=½(S·V+V·S), V=kat∘P̃.
                // The legacy `_overlap` form 1/2([kat∘SP]·S + S·[(PS)∘kat]) instead
                // SPREADS the O-H kat into the same-atom O s-O p block via the extra
                // ·S product (cross_eval: O s-O p2 -0.0039 vs the reference -0.0016; trace
                // -1.2330 vs -1.2376). The dual-mapped form matches the reference implementation's
                // diagonal (K00 contribution -0.0069 vs the reference -0.0088, overlap
                // only -0.0026). DIAG_BOCORR_OVERLAP restores the legacy build.
                let (bocorr_energy, bocorr_fock) =
                    if crate::diagnostics::flag("DIAG_BOCORR_OVERLAP") {
                        bocorr_energy_fock_overlap(density, &self.overlap, bocorr_kernel)?
                    } else {
                        let pdual = symmetric_dual_density(density, &self.overlap)?;
                        let bres = bocorr_energy_fock_dual(&pdual, bocorr_kernel)?;
                        let ao = ofx_symmetric_dual_fock_to_ao(&bres.dual_fock, &self.overlap)?;
                        (bres.energy, ao)
                    };
                energy += bocorr_energy;
                record_energy!("bocorr", bocorr_energy);
                fock.add_assign(&bocorr_fock)?;
                dump_tf!("bocorr");
            }
        }

        if let (false, Some(angular), Some(base_lambda), Some(kq)) = (
            unified_kfock,
            &self.ofx_angular_momenta,
            &self.ofx_lambda,
            &self.ofx_kq,
        ) {
            let _scope = profiler::profile_scope("generated_scf.potential.ofx");
            // Recover the per-cycle OFX coupling from the current shell charges:
            //   lambda_ij = alpha*onecx_ij * (1 - 1/2 (q_i kq_i + q_j kq_j)).
            let lambda = build_dynamic_ofx_lambda(base_lambda, kq, &self.ao_shell, &shell_charges);
            // SI Eq. 155/156: the OFX uses the SYMMETRIC dual P̃ = ½(P·S + S·P),
            // not the S·P·S sandwich. The dual-space Fock V = ∂E/∂P̃ is mapped
            // back to the AO basis by the chain rule of P̃ (Eq. 157):
            //   K_μν = ½ (S·V + V·S)_μν.
            let pdual = symmetric_dual_density(density, &self.overlap)?;
            let ofx = onsite_ofx_energy_fock_adjoint(angular, &pdual, &lambda)?;
            if !crate::diagnostics::env_flag("DIAG_NO_ONSITE_OFX") {
                energy += ofx.energy;
                record_energy!("ofx", ofx.energy);
                let ao_fock = ofx_symmetric_dual_fock_to_ao(&ofx.dual_fock, &self.overlap)?;
                fock.add_assign(&ao_fock)?;
            }
            dump_tf!("ofx");

            // Onsite exchange LEVEL-SHIFT — the dominant reference onsite term (NOT in
            // the SI; determined empirically by matching the reference program
            // on H2O/HF). A per-shell potential
            //   vsh_l = VSH_K * sum_l'  c_ll' * (alpha*onecx_ll') * pop_l'
            // (c_{l!=l'}=1, c_ll = 2*l_ang; pop_l' = Mulliken shell pop = diag(S·P);
            // base_lambda already holds alpha*onecx), applied through the overlap as
            // the xTB H0 form  K = -1/2 (S·vsh_AO + vsh_AO·S)  (add_shell_potential_to_ao
            // carries the -1/2). Energy E = -1/2 sum_l vsh_l * pop_l.
            let shell_angular: Vec<usize> =
                self.shells.iter().map(|s| s.angular_momentum).collect();
            let vsh_coupling = if crate::diagnostics::flag("DIAG_OFX_VSH_DYNAMIC") {
                &lambda
            } else {
                base_lambda
            };
            let (vsh, e_vsh) = onsite_vsh_shell_potential(
                &self.overlap,
                density,
                &self.ao_shell,
                &self.shell_atoms,
                &shell_angular,
                vsh_coupling,
            )?;
            // DIAG_NO_VSH disables the non-SI empirical onsite
            // level-shift, to test whether the faithful SI Eq.155 OFX above (now
            // on the metric-normalized d/f basis) reproduces the reference implementation onsite
            // term on its own.
            if !crate::diagnostics::env_flag("DIAG_NO_VSH") {
                energy += e_vsh;
                record_energy!("ofx_vsh_exchange", e_vsh);
                // The reference exchange matrix contains this VSH contribution as part of exchange.
                crate::scf::add_shell_potential_to_ao(
                    &mut fock,
                    &self.overlap,
                    &self.ao_shell,
                    &vsh,
                )?;
                dump_tf!("ofx_vsh_exchange");
                // The same VSH value is also present in the shell-potential field
                // used by add_pot_to_h1; record it there separately.
                record_shell_tf!("ofx.level_shift_vsh", &vsh, false);
                if !crate::diagnostics::env_flag("DIAG_OFX_VSH_SINGLE_ADD") {
                    crate::scf::add_shell_potential_to_ao(
                        &mut fock,
                        &self.overlap,
                        &self.ao_shell,
                        &vsh,
                    )?;
                }
            }
            dump_tf!("ofx_level_shift");
        }

        if self.trace_charge_iterations {
            self.charge_evaluation += 1;
            let frame = GeneratedChargeTraceFrame {
                evaluation: self.charge_evaluation,
                shell_charges,
                atomic_charges,
                first_order_energy,
                second_order_energy,
                third_order_energy,
                fourth_order_energy,
            };
            if self.print_charge_trace {
                println!(
                    concat!(
                        "gxtb_charge_trace eval={} e1={:.16e} e2={:.16e} ",
                        "e3={:.16e} e4={:.16e} atomic={:?} shell={:?}"
                    ),
                    frame.evaluation,
                    frame.first_order_energy,
                    frame.second_order_energy,
                    frame.third_order_energy,
                    frame.fourth_order_energy,
                    frame.atomic_charges,
                    frame.shell_charges
                );
            }
            self.charge_trace.push(frame);
        }

        dump_tf!("vsh_etc");
        Ok(GeneratedSccFockBreakdown {
            energy,
            fock,
            energy_terms,
            terms,
            shell_terms,
            aes_fock_potential: aes_fock_potential_diagnostic,
            aes_energy: aes_energy_total,
        })
    }

    /// Shell magnetization (α − β shell populations) for a spin density pair.
    pub(crate) fn shell_magnetization(
        &self,
        alpha_density: &Matrix,
        beta_density: &Matrix,
    ) -> Result<Vec<f64>> {
        let alpha_population = mulliken_shell_populations(
            alpha_density,
            &self.overlap,
            &self.ao_shell,
            self.reference_shell_populations.len(),
        )?;
        let beta_population = mulliken_shell_populations(
            beta_density,
            &self.overlap,
            &self.ao_shell,
            self.reference_shell_populations.len(),
        )?;
        let (_, magnetization) =
            updown_to_total_magnet_values(&alpha_population, &beta_population)?;
        Ok(magnetization)
    }

    /// Spin energy and α/β Fock contribution for an explicit shell magnetization.
    /// This is the core of [`Self::spin_energy_and_fock`] factored out so the
    /// Broyden variable-mixing SCF can drive the spin potential from the *mixed*
    /// magnetization (a self-consistent quantity the reference mixer damps), not
    /// the raw current density.
    pub(crate) fn spin_fock_for_magnetization(
        &self,
        magnetization: &[f64],
    ) -> Result<Option<(f64, Matrix, Matrix)>> {
        let Some(coupling) = &self.spin_coupling else {
            return Ok(None);
        };
        let nat = self.molecule.len();
        let spin = spin_energy_potential_gradient(magnetization, coupling, nat, None)?;
        let mut alpha_fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        let mut beta_fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        add_shell_population_potential_to_ao(
            &mut alpha_fock,
            &self.overlap,
            &self.ao_shell,
            &spin.alpha_shell_potential,
        )?;
        add_shell_population_potential_to_ao(
            &mut beta_fock,
            &self.overlap,
            &self.ao_shell,
            &spin.beta_shell_potential,
        )?;
        // Diagnostic-only lever (default 1.0 = no-op) to localize whether the
        // open-shell metallocene charge/energy residual is driven by the spin
        // channel. NEVER landed as a fix; used to read the direction only.
        let spin_scale: f64 = crate::diagnostics::env_parse_or("DIAG_SPIN_SCALE", 1.0);
        if (spin_scale - 1.0).abs() > f64::EPSILON {
            return Ok(Some((
                spin.energy * spin_scale,
                alpha_fock.scaled(spin_scale),
                beta_fock.scaled(spin_scale),
            )));
        }
        Ok(Some((spin.energy, alpha_fock, beta_fock)))
    }

    /// The part of the NN density correction that an unrestricted Fock adds to
    /// the charge stage: the energy `E(q, m) − E(q, 0)` and its α and β Fock
    /// matrices. `m` acts on both spins through `∂E/∂q` as well.
    pub(crate) fn density_head_spin_fock(
        &self,
        shell_charges: &[f64],
        magnetization: &[f64],
    ) -> Result<Option<(f64, Matrix, Matrix)>> {
        let Some(density) = &self.density_head else {
            return Ok(None);
        };
        let nat = self.molecule.len();
        let charges = mulliken_atomic_charges(shell_charges, &self.shell_atoms, nat)?;
        let moments = mulliken_atomic_charges(magnetization, &self.shell_atoms, nat)?;
        let full = density.evaluate(&charges, &moments)?;
        let closed = density.evaluate(&charges, &vec![0.0; nat])?;
        let charge_shells: Vec<f64> = self
            .shell_atoms
            .iter()
            .map(|&atom| full.charge_potential[atom] - closed.charge_potential[atom])
            .collect();
        let spin_shells: Vec<f64> = self
            .shell_atoms
            .iter()
            .map(|&atom| full.spin_potential[atom])
            .collect();
        let mut common = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        if self.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(
                &mut common,
                &self.overlap,
                &self.ao_shell,
                &charge_shells,
            )?;
        } else {
            add_shell_potential_to_ao(
                &mut common,
                &self.overlap,
                &self.ao_shell,
                &charge_shells,
            )?;
        }
        let mut spin = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        add_shell_population_potential_to_ao(
            &mut spin,
            &self.overlap,
            &self.ao_shell,
            &spin_shells,
        )?;
        let mut alpha = common.clone();
        alpha.add_assign(&spin)?;
        common.add_scaled_assign(&spin, -1.0)?;
        Ok(Some((full.energy - closed.energy, alpha, common)))
    }

    /// [`Self::spin_fock_for_magnetization`] and
    /// [`Self::density_head_spin_fock`] together: everything an unrestricted
    /// Fock adds for the magnetization.
    pub(crate) fn spin_terms(
        &self,
        shell_charges: &[f64],
        magnetization: &[f64],
    ) -> Result<Option<(f64, Matrix, Matrix)>> {
        let spin = self.spin_fock_for_magnetization(magnetization)?;
        let head = self.density_head_spin_fock(shell_charges, magnetization)?;
        Ok(match (spin, head) {
            (Some((energy, mut alpha, mut beta)), Some(head)) => {
                alpha.add_assign(&head.1)?;
                beta.add_assign(&head.2)?;
                Some((energy + head.0, alpha, beta))
            }
            (spin, head) => spin.or(head),
        })
    }

    /// Whether [`Self::spin_terms`] has any.
    pub(crate) fn reads_magnetization(&self) -> bool {
        self.spin_coupling.is_some() || self.density_head.is_some()
    }

    /// Refuse a model with a density head where its charge and spin response
    /// is not implemented.
    pub(crate) fn refuse_density_head(&self, feature: &str) -> Result<()> {
        if self.density_head.is_some() {
            return Err(crate::nn::density::refusal(feature));
        }
        Ok(())
    }

    pub(crate) fn spin_energy_and_fock(
        &self,
        alpha_density: &Matrix,
        beta_density: &Matrix,
    ) -> Result<Option<(f64, Matrix, Matrix, Vec<f64>)>> {
        if self.spin_coupling.is_none() {
            return Ok(None);
        }
        let magnetization = self.shell_magnetization(alpha_density, beta_density)?;
        match self.spin_fock_for_magnetization(&magnetization)? {
            Some((energy, alpha_fock, beta_fock)) => {
                Ok(Some((energy, alpha_fock, beta_fock, magnetization)))
            }
            None => Ok(None),
        }
    }

    /// The staged-exchange kernel inputs (`g_shell`, `k_atom`, dynamic
    /// `shell_lambda(q)`, `ri`, AO→atom map) at the given shell charges —
    /// exactly the matrices [`unified_exchange_components`] feeds to
    /// `kfock_unified`, extracted so the TD response module can drive the
    /// stage map on transition densities with the identical wiring.
    /// `None` when the unified exchange is disabled or its parameters are absent.
    pub(crate) fn unified_exchange_kernel_inputs(
        &self,
        shell_charges: &[f64],
    ) -> Option<UnifiedExchangeKernelInputs> {
        let requested_unified_kfock = crate::diagnostics::flag("DIAG_UNIFIED_KFOCK")
            || !crate::diagnostics::env_flag("DIAG_SPLIT_KFOCK");
        if !requested_unified_kfock {
            return None;
        }
        let (Some(gamma), Some(bocorr), Some(base_lambda), Some(kq)) = (
            &self.mfx_gamma,
            &self.mfx_bocorr,
            &self.ofx_lambda,
            &self.ofx_kq,
        ) else {
            return None;
        };

        let lambda_ao = build_dynamic_ofx_lambda(base_lambda, kq, &self.ao_shell, shell_charges);
        let nsh = self.shells.len();
        let mut rep = vec![usize::MAX; nsh];
        for (ao, &shell) in self.ao_shell.iter().enumerate() {
            if rep[shell] == usize::MAX {
                rep[shell] = ao;
            }
        }

        let mut shell_lambda = Matrix::zeros(nsh, nsh);
        let mut g_shell = Matrix::zeros(nsh, nsh);
        for a in 0..nsh {
            for b in 0..nsh {
                shell_lambda[(a, b)] = lambda_ao[(rep[a], rep[b])];
                g_shell[(a, b)] = gamma[(rep[a], rep[b])];
            }
        }

        let mut ri = vec![0.0; nsh];
        for (shell_index, shell) in self.shells.iter().enumerate() {
            let lang = shell.angular_momentum as f64;
            ri[shell_index] = shell_lambda[(shell_index, shell_index)] / (2.0 * (2.0 * lang + 1.0));
        }
        // Open-shell fix (DIAG_UHF_OFX_TOTAL): move the OFX onsite correction to the total-density
        // breakdown (same mechanism as DIAG_UHF_BOCORR_TOTAL) to test whether the OFX couples spins.
        if crate::diagnostics::flag("DIAG_UHF_OFX_TOTAL") {
            shell_lambda = Matrix::zeros(nsh, nsh);
            for r in ri.iter_mut() {
                *r = 0.0;
            }
        }

        let ao_atom: Vec<usize> = self
            .ao_shell
            .iter()
            .map(|&shell| self.shell_atoms[shell])
            .collect();
        let nat = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
        let mut rep_atom = vec![usize::MAX; nat];
        for (ao, &atom) in ao_atom.iter().enumerate() {
            if rep_atom[atom] == usize::MAX {
                rep_atom[atom] = ao;
            }
        }
        // Open-shell fix (DIAG_UHF_BOCORR_TOTAL): the bond-order correction (BOCORR / k_atom)
        // is a TOTAL-density property. The reference's get_kfock receives the density as P(:,:,2)
        // and applies the bocorr to the total density; rust computes this exchange SEPARATELY
        // per spin, so for the spin-resolved correction terms (this method is only called on the
        // open-shell path) we zero the bocorr here and let the total-density breakdown carry it,
        // giving F_sigma = bocorr[P_total] + 2*(MFX+OFX)[P_sigma]. See the CH3 reference-behavior analysis
        // (get_kfock density input = P(:,:,2)).
        let mut k_atom = Matrix::zeros(nat, nat);
        if !crate::diagnostics::env_flag("DIAG_UHF_BOCORR_TOTAL") {
            for a in 0..nat {
                for b in 0..nat {
                    k_atom[(a, b)] = bocorr[(rep_atom[a], rep_atom[b])];
                }
            }
        }
        Some(UnifiedExchangeKernelInputs {
            g_shell,
            k_atom,
            shell_lambda,
            ri,
            ao_atom,
            rep,
        })
    }

    pub(crate) fn unified_exchange_components(
        &self,
        density: &Matrix,
        shell_charges: &[f64],
    ) -> Result<Option<GeneratedUnifiedExchangeComponents>> {
        let Some(inputs) = self.unified_exchange_kernel_inputs(shell_charges) else {
            return Ok(None);
        };
        let (Some(base_lambda), Some(kq)) = (&self.ofx_lambda, &self.ofx_kq) else {
            return Ok(None);
        };
        let UnifiedExchangeKernelInputs {
            g_shell,
            k_atom,
            shell_lambda,
            ri,
            ao_atom,
            rep,
        } = inputs;
        let nsh = self.shells.len();

        let unified = crate::formula::fock::kfock_unified_scf(
            density,
            &self.overlap,
            &g_shell,
            &k_atom,
            &shell_lambda,
            &ri,
            &self.ao_shell,
            &ao_atom,
                self.torus.as_deref(),
                self.shares_exchange_products(),
        )?;
        let mut lambda_response_fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());

        if !crate::diagnostics::env_flag("DIAG_UNIFIED_NO_VSH") {
            let mut lambda_total_adjoint = unified.lambda_adjoint.clone();
            for (shell_index, shell) in self.shells.iter().enumerate() {
                let lang = shell.angular_momentum as f64;
                lambda_total_adjoint[(shell_index, shell_index)] +=
                    unified.ri_adjoint[shell_index] / (2.0 * (2.0 * lang + 1.0));
            }
            let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
            for a in 0..nsh {
                for b in 0..nsh {
                    base_shell_lambda[(a, b)] = base_lambda[(rep[a], rep[b])];
                }
            }
            let kq_shell: Vec<f64> = rep.iter().map(|&ao| kq[ao]).collect();
            let lambda_response = dynamic_ofx_lambda_response_potential(
                &lambda_total_adjoint,
                &base_shell_lambda,
                &kq_shell,
            );
            crate::scf::add_shell_potential_to_ao(
                &mut lambda_response_fock,
                &self.overlap,
                &self.ao_shell,
                &lambda_response,
            )?;
        }

        Ok(Some(GeneratedUnifiedExchangeComponents {
            energy: unified.energy,
            direct_fock: unified.fock,
            lambda_response_fock,
        }))
    }
}

impl ScfPotential for GeneratedSccPotential {
    fn energy_and_fock(&mut self, density: &Matrix, fock: &mut Matrix) -> Result<f64> {
        let (energy, nonlinear_fock) = self.nonlinear_energy_and_fock(density)?;
        fock.add_assign(&nonlinear_fock)?;
        Ok(energy)
    }
}

impl UnrestrictedScfPotential for GeneratedSccPotential {
    fn energy_and_focks(
        &mut self,
        alpha_density: &Matrix,
        beta_density: &Matrix,
        alpha_fock: &mut Matrix,
        beta_fock: &mut Matrix,
    ) -> Result<f64> {
        let mut total_density = alpha_density.clone();
        total_density.add_assign(beta_density)?;
        let (mut energy, nonlinear_fock) = self.nonlinear_energy_and_fock(&total_density)?;
        alpha_fock.add_assign(&nonlinear_fock)?;
        beta_fock.add_assign(&nonlinear_fock)?;
        let variables = self.scc_variables_from_density(&total_density)?;
        if let (Some(total_exchange), Some(alpha_exchange), Some(beta_exchange)) = (
            self.unified_exchange_components(&total_density, &variables.shell_charges)?,
            self.unified_exchange_components(alpha_density, &variables.shell_charges)?,
            self.unified_exchange_components(beta_density, &variables.shell_charges)?,
        ) {
            energy += 2.0 * (alpha_exchange.energy + beta_exchange.energy) - total_exchange.energy;
            alpha_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
            beta_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
            alpha_fock.add_scaled_assign(&alpha_exchange.direct_fock, 2.0)?;
            beta_fock.add_scaled_assign(&beta_exchange.direct_fock, 2.0)?;

            let mut common_lambda_response = alpha_exchange.lambda_response_fock.clone();
            common_lambda_response.add_assign(&beta_exchange.lambda_response_fock)?;
            alpha_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
            beta_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
            alpha_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
            beta_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
        }
        if let Some((spin_energy, spin_alpha_fock, spin_beta_fock, _)) =
            self.spin_energy_and_fock(alpha_density, beta_density)?
        {
            energy += spin_energy;
            alpha_fock.add_assign(&spin_alpha_fock)?;
            beta_fock.add_assign(&spin_beta_fock)?;
        }
        if self.density_head.is_some() {
            let magnetization = self.shell_magnetization(alpha_density, beta_density)?;
            if let Some((correction, alpha, beta)) =
                self.density_head_spin_fock(&variables.shell_charges, &magnetization)?
            {
                energy += correction;
                alpha_fock.add_assign(&alpha)?;
                beta_fock.add_assign(&beta)?;
            }
        }
        Ok(energy)
    }
}

#[cfg(test)]
mod acp_memo_tests {
    //! The ACP Hamiltonian memo is a CACHE, and a cache is only as good as its
    //! invalidation. These two gates are what keep it honest.

    /// Every write to either memo INPUT must clear the memo.
    ///
    /// Textual, and deliberately so: the hazard is not today's code (there is
    /// exactly one such place) but the second one someone adds. An assignment
    /// to `acp_projector_overlap` or `acp_projector_weights` outside the
    /// struct literal that does not also clear `acp_hamiltonian_memo` leaves
    /// the SCC path reading a Hamiltonian built from inputs that no longer
    /// exist, and no numerical test would catch it, because the stale matrix
    /// is a perfectly valid matrix.
    #[test]
    fn the_acp_memo_is_cleared_wherever_its_inputs_are() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders = Vec::new();
        let mut assignments = 0usize;
        let mut pending = vec![root];
        while let Some(path) = pending.pop() {
            let entries = std::fs::read_dir(&path).expect("src is readable");
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).expect("source is readable");
                let lines: Vec<&str> = text.lines().collect();
                for (index, line) in lines.iter().enumerate() {
                    // The RECEIVER matters: `GeneratedScfState` and
                    // `ElectronicState` carry their own copies of these two
                    // fields and have no memo, so a write to `state.acp_*` is
                    // not a write to a memo input. Only a receiver that is a
                    // `GeneratedSccPotential` is in scope, and textually the
                    // reliable discriminator is that the state family's
                    // bindings are all named `*state`.
                    let Some(receiver) = ["acp_projector_overlap =", "acp_projector_weights ="]
                        .iter()
                        .find_map(|needle| {
                            let at = line.find(needle)?;
                            let before = line[..at].trim_end();
                            before.strip_suffix('.').map(|owner| {
                                owner
                                    .rsplit(|c: char| !(c.is_alphanumeric() || c == '_'))
                                    .next()
                                    .unwrap_or("")
                                    .to_string()
                            })
                        })
                    else {
                        // No receiver at all: a struct-literal field, a
                        // pattern, or this scanner's own predicate above.
                        continue;
                    };
                    if receiver.ends_with("state") {
                        continue;
                    }
                    assignments += 1;
                    // The clear may sit anywhere in the same short block; a
                    // ten-line window is generous and still local.
                    let lo = index.saturating_sub(10);
                    let hi = (index + 10).min(lines.len());
                    if lines[lo..hi]
                        .iter()
                        .any(|near| near.contains("acp_hamiltonian_memo"))
                    {
                        continue;
                    }
                    offenders.push(format!("{}:{}: {}", path.display(), index + 1, line.trim()));
                }
            }
        }
        assert!(
            assignments > 0,
            "the scan found no assignment to acp_projector_overlap/_weights at all, so it is \
             looking at the wrong thing and would pass on any code"
        );
        assert!(
            offenders.is_empty(),
            "{} assignment(s) to an ACP memo INPUT do not clear acp_hamiltonian_memo within ten \
             lines. A stale memo is a valid matrix built from inputs that no longer exist, which \
             no numerical gate would catch: {}",
            offenders.len(),
            offenders.join(" | ")
        );
    }

    /// The memo caches the HAMILTONIAN, never the energy.
    ///
    /// The energy is `Tr(P H)` and moves with the density every cycle; only
    /// `H` is fixed. A memo that accidentally froze the energy would still
    /// converge an SCF — to the wrong number — so this asserts that two
    /// densities against one cached `H` give two energies, and that the
    /// memoized contraction is BITWISE the full route's.
    #[test]
    fn the_memo_caches_the_hamiltonian_and_not_the_energy() {
        use crate::formula::{
            acp_energy_fock_weighted, acp_energy_with_hamiltonian, acp_hamiltonian_weighted,
        };
        use crate::matrix::Matrix;

        let mut projector_overlap = Matrix::zeros(2, 3);
        for (index, value) in [0.3, -0.2, 0.5, 0.1, 0.4, -0.6].into_iter().enumerate() {
            projector_overlap[(index / 3, index % 3)] = value;
        }
        let weights = [-0.5, 0.25];
        let hamiltonian = acp_hamiltonian_weighted(&projector_overlap, &weights).expect("H");

        let mut first = Matrix::zeros(3, 3);
        let mut second = Matrix::zeros(3, 3);
        for i in 0..3 {
            first[(i, i)] = 1.0 + i as f64;
            second[(i, i)] = 2.0 - 0.5 * i as f64;
        }
        let energy_first = acp_energy_with_hamiltonian(&hamiltonian, &first).expect("E1");
        let energy_second = acp_energy_with_hamiltonian(&hamiltonian, &second).expect("E2");
        assert!(
            (energy_first - energy_second).abs() > 1.0e-6,
            "two densities against one cached Hamiltonian gave the same energy \
             ({energy_first:.17e}); the memo would be freezing Tr(P H) rather than H"
        );
        let full = acp_energy_fock_weighted(&projector_overlap, &weights, &first).expect("full");
        assert_eq!(
            energy_first.to_bits(),
            full.energy.to_bits(),
            "the memoized contraction must be BITWISE the full route's energy: both are \
             density.trace_product(H) over the same H"
        );
        // A shape mismatch is a refusal, not a silent zero.
        assert!(acp_energy_with_hamiltonian(&hamiltonian, &Matrix::zeros(2, 2)).is_err());
    }
}
