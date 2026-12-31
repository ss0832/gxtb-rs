// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::coordination::{CoordinationResult, d4_erf_coordination_numbers};
use crate::error::{GxtbError, Result};
use crate::formula::{AesAtomicMultipoles, OfxSymvWorkVectors};
use crate::formula::{
    D4SRevBundle, DispersionModel, DispersionSpec, EhtShell, RepulsionElement, RepulsionPair,
    acp_cartesian_gradient_from_derivatives, acp_energy_fock, acp_energy_fock_weighted,
    acp_hamiltonian_potential_gradient, acp_hamiltonian_potential_gradient_weighted,
    aes_atomic_multipole_dipole_scale_adjoint, aes_atomic_multipole_energy_gradient,
    aes_atomic_multipole_energy_potential, aes_multipole_energy_cartesian_gradient,
    aes_multipole_energy_potential_gradient, bocorr_energy_cartesian_gradient,
    bocorr_energy_fock_overlap, d4_cut_coordination_to_reference_max,
    d4_update_model_from_references, d4srev_energy_potential_gradient, e_increment_per_atom,
    eht_energy_cartesian_gradient, eht_energy_gradient_components,
    first_order_offsite_energy_potential_gradient_with_atoms, first_order_onsite_energy_potential,
    first_order_onsite_energy_potential_gradient_with_mu_derivatives,
    fourth_order_charge_energy_potential, h0_energy, h0_matrix_energy_cartesian_gradient,
    kfock_unified_with_adjoint, mfx_energy_fock_cartesian_gradient,
    mfx_energy_fock_cartesian_gradient_post_scaled, mfx_energy_fock_overlap,
    mfx_energy_fock_overlap_post_scaled, ofx_dual_density_overlap_derivatives,
    onsite_ofx_energy_cartesian_gradient, onsite_ofx_energy_fock,
    reference_offsite_energy_potential_gradient_with_atoms, repulsion_energy_potential_gradient,
    second_order_charge_energy_potential, second_order_charge_energy_potential_gradient,
    spin_energy_potential_gradient, third_order_onsite_shell_energy_potential,
    third_order_onsite_shell_gradient, third_order_twobody_energy_potential,
    third_order_twobody_energy_potential_gradient,
};
use crate::integrals::{
    GeneratedScfOptions, GeneratedScfState, dynamic_ofx_lambda_response_potential,
    generate_qvszp_scf_state,
};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, zero_gradient};
use crate::parameters::ParameterStore;
use crate::profiler;

#[derive(Clone, Debug)]
pub struct CalculationOptions {
    pub include_increment: bool,
    pub include_repulsion: bool,
    pub coordination_steepness: f64,
    pub repulsion_cutoff_bohr: f64,
    pub repulsion_pair: Option<RepulsionPair>,
    /// Uniform external electric field (a.u., Eh/(e*bohr)); couples to the
    /// Mulliken monopoles and cumulative atomic dipoles, E = -F . mu.
    pub electric_field: Option<[f64; 3]>,
    /// Per-term correction factors applied to the post-SCF energy terms AND
    /// their gradient contributions (the converged density is unchanged).
    /// Keys: increment, repulsion, eht_h0, charge (1st..4th together), acp,
    /// aes_multipole, external_field, spin, exchange (MFX+OFX+vsh),
    /// dispersion (SCF-D4 + ATM). Intended for model-correction experiments
    /// and fitting; an absent key means a factor of 1.
    pub term_scales: std::collections::BTreeMap<String, f64>,
}

impl Default for CalculationOptions {
    fn default() -> Self {
        Self {
            include_increment: true,
            include_repulsion: true,
            coordination_steepness: 16.0,
            repulsion_cutoff_bohr: 50.0,
            repulsion_pair: None,
            electric_field: None,
            term_scales: std::collections::BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ElectronicState {
    pub atomic_charges: Option<Vec<f64>>,
    /// Uniform external electric field (a.u.) the state was converged in.
    pub electric_field: Option<[f64; 3]>,
    /// The ALPB solvation request this state was converged with, so the energy
    /// assembler can rebuild the geometry gradient. Mirrors `electric_field`:
    /// `calculate` takes only an `ElectronicState`, so anything its gradient
    /// needs has to travel on the state rather than in the options.
    pub solvation: Option<crate::solvation::SolvationRequest>,
    pub h0_hamiltonian: Option<Matrix>,
    pub h0_scaled_overlap: Option<Matrix>,
    /// The AO overlap the SCF converged against — the RAW overlap plus the
    /// diagonal regularizer `overlap_diagonal_shift · I`
    /// (`GeneratedScfOptions`, `1e-8` by default). Every Mulliken partition
    /// in the crate (charges, the production dipole, the AES cumulative
    /// moments) uses THIS matrix, so `Tr(PS) = N` holds against it exactly;
    /// a raw moment integral at rank 0 differs from it by exactly the shift.
    pub overlap: Option<Matrix>,
    pub h0_ao_shell: Option<Vec<usize>>,
    pub h0_shells: Option<Vec<EhtShell>>,
    pub h0_interatomic_distances: Option<Matrix>,
    pub h0_scaled_overlap_derivatives: Option<Vec<Matrix>>,
    /// Full 3·nat derivatives of the FOLDED periodic `H0_Γ` (PBC Phase 7):
    /// distance + CN-level prefactor channels + `prefactor·dS̃(T)`. Consumed
    /// by the generic `tr(P·dM)` gradient route; `None` for molecules (the
    /// molecular path reconstructs dH0 from the EHT distance machinery).
    pub h0_hamiltonian_derivatives: Option<Vec<Matrix>>,
    pub overlap_derivatives: Option<Vec<Matrix>>,
    /// The state was converged for the STREAMED gradient (design §12 (response caching and streaming (iv)),
    /// `GeneratedScfOptions::derivative_streaming`): its `3N`-long derivative
    /// families (`∂S`, `∂S̃`, the kernels, the Mulliken `dq/dR`) were never
    /// built, and its gradient exists only as the output of
    /// `calculator::streamed_gradient`, whose contraction pass supplies them.
    /// [`GxtbCalculator::calculate`] refuses such a state, because every leg
    /// that reads a missing family would otherwise drop out silently.
    pub derivative_families_streamed: bool,
    /// The generated SCF state omitted the Cartesian derivative buffers.
    /// Energy and shell potentials can still be assembled from this state.
    pub cartesian_gradient_omitted: bool,
    /// `∂r_AB/∂R_c` for the molecular EHT distance chain: one unit vector per
    /// atom pair (`O(nat²)`, design §12 (response caching and streaming (iv)) increment 3), `None` for a
    /// periodic state (its `h0_hamiltonian_derivatives` carry the chain) and
    /// when no derivative buffers were requested.
    pub h0_pair_distance_derivatives: Option<crate::formula::PairDistanceDerivatives>,
    pub h0_shell_level_derivatives: Option<Vec<Vec<f64>>>,
    pub h0_anisotropy: Option<Matrix>,
    pub h0_anisotropy_derivatives: Option<Vec<Matrix>>,
    pub density: Option<Matrix>,
    pub alpha_density: Option<Matrix>,
    pub beta_density: Option<Matrix>,
    pub fock: Option<Matrix>,
    pub alpha_fock: Option<Matrix>,
    pub beta_fock: Option<Matrix>,
    /// A precomputed energy-weighted density `W`, used INSTEAD of rebuilding it
    /// from the converged Fock.
    ///
    /// `None` (default) keeps the molecular route:
    /// [`crate::hessian::hessian_energy_weighted_density`] diagonalizes the Fock
    /// and fills it. That route is only valid when the density came from a
    /// global eigenproblem. Under divide-and-conquer it did not — there is no
    /// global spectrum to recover `W` from — so the DC solver supplies it here,
    /// assembled with the same subsystem weights as `P`. Rebuilding it from the
    /// DC Fock instead would produce the `W` of a density that was never
    /// computed, and the Pulay force `−Tr(W ∂S/∂R)` would be silently wrong.
    pub energy_weighted_density_override: Option<Matrix>,
    /// The electronic temperature (Hartree) the SCF converged this state at,
    /// as `GeneratedScfOptions::resolved_electronic_kt` reported it.
    ///
    /// It is carried on the state because the occupations are not recoverable
    /// from the Fock alone: rediagonalizing gives the spectrum but not the fill,
    /// and at `kT > 0` the density came from `fermi_occupations` while the
    /// energy-weighted density `W` was rebuilt by the aufbau filler. A `W` and a
    /// `P` with different occupation vectors make the Pulay force
    /// `−Tr(W ∂S/∂R)` the derivative of no functional — measured at 7.0e-3 of a
    /// 7.4e-3 Eh/bohr force on a dimerized Li chain at `kT = 5e-3 Eh`. Every
    /// consumer of `W` takes only an `ElectronicState`, so, like
    /// `electric_field` and `solvation`, the temperature has to travel here.
    ///
    /// `None` (default) and `Some(0.0)` both mean the integer aufbau fill; that
    /// path is untouched and stays bit-identical.
    pub electronic_kt: Option<f64>,
    /// The NN-xTB shifts the SCF ran with, carried so the post-SCF assembly
    /// uses the SAME parameters the density was converged under.
    ///
    /// Without this the classical terms would be evaluated at baseline g-xTB
    /// while the electronic ones used shifted parameters — an energy that is
    /// not the energy of any single model, and a gradient that is not its
    /// derivative.
    pub nn_shifts: Option<std::sync::Arc<crate::nn::NnParameterShifts>>,
    pub electron_count: Option<usize>,
    pub alpha_electron_count: Option<usize>,
    pub beta_electron_count: Option<usize>,
    pub charge_shell_charges: Option<Vec<f64>>,
    pub charge_shell_atoms: Option<Vec<usize>>,
    pub charge_first_order_mu: Option<Vec<f64>>,
    pub charge_first_order_mu_derivatives: Option<Vec<Vec<f64>>>,
    pub charge_first_order_delta_reference: Option<Vec<f64>>,
    pub charge_first_order_offsite_enabled: Option<bool>,
    pub charge_second_order_reference_enabled: Option<bool>,
    pub charge_first_order_kdis: Option<f64>,
    pub charge_first_order_kx: Option<f64>,
    pub charge_first_order_ks: Option<f64>,
    pub charge_gamma2: Option<Matrix>,
    pub charge_gamma2_derivatives: Option<Vec<Matrix>>,
    pub charge_gamma3_shell: Option<Vec<f64>>,
    pub charge_gamma3_shell_derivatives: Option<Vec<Vec<f64>>>,
    pub charge_third_order_onsite_enabled: Option<bool>,
    pub charge_tau3: Option<Matrix>,
    pub charge_tau3_derivatives: Option<Vec<Matrix>>,
    pub charge_gamma4_shells: Option<Vec<f64>>,
    pub charge_atom_derivatives: Option<Vec<Vec<[f64; 3]>>>,
    pub acp_projector_overlap: Option<Matrix>,
    pub acp_projector_weights: Option<Vec<f64>>,
    pub acp_projector_overlap_derivatives: Option<Vec<Matrix>>,
    /// `∂B/∂R` in its GENERATED form, when
    /// [`crate::integrals::GeneratedScfOptions::acp_projector_derivative_pieces`]
    /// asked for it. `Some` here and an EMPTY
    /// `acp_projector_overlap_derivatives` are the same statement: the family
    /// exists, it is simply not expanded. A consumer that needs the expansion
    /// and finds the empty vector fails its own length check loudly rather than
    /// contributing a silent zero.
    pub acp_projector_derivative_pieces: Option<crate::integrals::AcpProjectorDerivativePieces>,
    pub acp_hamiltonian_adjoint: Option<Matrix>,
    pub aes_atomic_multipoles: Option<AesAtomicMultipoles>,
    /// The `3N` Cartesian-derivative blocks `∂y/∂R_c` of `aes_atomic_multipoles`
    /// — moments only (design §12 (response caching and streaming (iv)) increment 3: no per-block geometry
    /// clone; the base set above carries `damping`/`radii`/`pair_radii`).
    pub aes_atomic_multipole_derivatives: Option<Vec<crate::formula::AesMultipoleDerivative>>,
    /// The AES moments' q-vSZP basis response, aggregated per (driver,
    /// target) atom pair while the derivative blocks above were built
    /// (molecular state with derivative buffers only).
    pub aes_basis_response: Option<crate::integrals::AesBasisResponse>,
    pub aes_multipoles: Option<Vec<f64>>,
    pub aes_kernel: Option<Matrix>,
    pub aes_kernel_derivatives: Option<Vec<Matrix>>,
    pub aes_multipole_derivatives: Option<Vec<Vec<f64>>>,
    pub spin_moments: Option<Vec<f64>>,
    pub spin_coupling: Option<Vec<f64>>,
    pub spin_moment_derivatives: Option<Vec<Vec<[f64; 3]>>>,
    pub mfx_overlap: Option<Matrix>,
    pub mfx_gamma: Option<Matrix>,
    pub mfx_bocorr: Option<Matrix>,
    pub mfx_post_scale: Option<Matrix>,
    pub mfx_overlap_derivatives: Option<Vec<Matrix>>,
    pub mfx_gamma_derivatives: Option<Vec<Matrix>>,
    pub mfx_bocorr_derivatives: Option<Vec<Matrix>>,
    pub ofx_angular_momenta: Option<Vec<usize>>,
    pub ofx_dual_density: Option<Matrix>,
    pub ofx_symv_work_vectors: Option<OfxSymvWorkVectors>,
    pub ofx_lambda: Option<Matrix>,
    /// Base `alpha*onecx` (charge-INdependent) for the onsite-exchange vsh
    /// level-shift. `ofx_lambda` holds the post-SCF dynamic (charge-scaled)
    /// coupling, so the base is preserved separately for the vsh energy.
    pub ofx_lambda_base: Option<Matrix>,
    /// Per-AO exchange charge-coupling scale `pg_fock_kq(l)` used to rebuild the
    /// dynamic OFX coupling from shell charges each SCF cycle.
    pub ofx_kq: Option<Vec<f64>>,
    pub ofx_dual_density_derivatives: Option<Vec<Matrix>>,
    pub ofx_lambda_derivatives: Option<Vec<Matrix>>,
    /// The dispersion model this state was converged with (parameters,
    /// reference data, cached model quantities — the consolidated former
    /// `d4_*` fields). `None` when dispersion is disabled. v0.4.0 carries only
    /// the D4-S-rev variant; a DFT-D5 adds a [`DispersionSpec`] variant.
    pub dispersion: Option<DispersionSpec>,
}

impl ElectronicState {
    pub fn neutral(molecule: &Molecule) -> Self {
        Self {
            atomic_charges: Some(vec![0.0; molecule.len()]),
            ..Self::default()
        }
    }

    /// The D4-S-rev dispersion bundle, when the state carries one.
    pub fn d4srev(&self) -> Option<&D4SRevBundle> {
        self.dispersion.as_ref().and_then(DispersionSpec::as_d4srev)
    }

    /// The UNIFIED exchange input set, or `None` when the post-SCF assembly
    /// has to fall back to the split MFX / OFX / vsh legs.
    ///
    /// This is the ONE place in the crate that answers "which exchange route
    /// does this state take?". [`assembly`] destructures the borrows to run
    /// `kfock_unified_with_adjoint`; [`crate::integrals`] asks the same
    /// question through [`Self::uses_unified_exchange`] to decide whether the
    /// two derivative families that ONLY the split legs read are worth
    /// building (design §12 (response caching and streaming (iv))). Deriving the predicate twice would let the
    /// two drift, and a drift in the direction "skipped for unified, assembled
    /// as split" is a silently missing gradient leg.
    pub(crate) fn unified_exchange_inputs(&self) -> Option<UnifiedExchangeInputs<'_>> {
        Some(UnifiedExchangeInputs {
            density: self.density.as_ref()?,
            overlap: self.overlap.as_ref()?,
            gamma: self.mfx_gamma.as_ref()?,
            bocorr: self.mfx_bocorr.as_ref()?,
            lambda: self.ofx_lambda.as_ref()?,
            ao_shell: self.h0_ao_shell.as_deref()?,
            h0_shells: self.h0_shells.as_deref()?,
        })
    }

    /// Whether the post-SCF assembly will take the unified exchange route.
    pub(crate) fn uses_unified_exchange(&self) -> bool {
        self.unified_exchange_inputs().is_some()
    }
}

/// The seven state objects `kfock_unified_with_adjoint` needs, borrowed
/// together so the route predicate and the route body cannot disagree. See
/// [`ElectronicState::unified_exchange_inputs`].
pub(crate) struct UnifiedExchangeInputs<'a> {
    pub(crate) density: &'a Matrix,
    pub(crate) overlap: &'a Matrix,
    pub(crate) gamma: &'a Matrix,
    pub(crate) bocorr: &'a Matrix,
    pub(crate) lambda: &'a Matrix,
    pub(crate) ao_shell: &'a [usize],
    pub(crate) h0_shells: &'a [EhtShell],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnergyBreakdown {
    pub increment: f64,
    pub repulsion: f64,
    pub eht_h0: f64,
    pub acp: f64,
    pub first_order_charge: f64,
    pub second_order_charge: f64,
    pub aes_multipole: f64,
    pub spin: f64,
    pub third_order_charge: f64,
    pub fourth_order_charge: f64,
    pub fock_mfx: f64,
    pub onsite_ofx: f64,
    pub onsite_vsh: f64,
    pub d4srev: f64,
    pub dispersion: f64,
    /// Interaction with a uniform external electric field, -F . mu.
    pub external_field: f64,
    /// Orbital magnetic model extension `T^mag` (Hartree), separate from
    /// the electric-field interaction and the spin-Zeeman energy.
    pub magnetic_orbital: f64,
    /// The SPIN-ZEEMAN coupling `g_e μ_B B·S` of a finite-`B` OPEN-SHELL run
    /// (`magnetic::magnetic_field_unrestricted_gradient`), in Hartree.
    ///
    /// It has its own slot rather than sharing [`Self::external_field`] with
    /// the declared `T^mag` extension, because they are DIFFERENT PHYSICAL
    /// TERMS and two of those summed into one number is a quiet hybrid: a
    /// caller asking "how much of this is the spin coupling?" would have no
    /// way to answer. Exactly `0.0` on every other route — a restricted
    /// reference has `N_α = N_β`, so the term is a structural zero rather than
    /// an omitted one.
    pub spin_zeeman: f64,
    /// ALPB implicit-solvation free energy (Eh): the Born electrostatic term,
    /// the CDS surface term and the constant shift. Zero unless a solvent was
    /// requested.
    pub solvation: f64,
    /// The correction of an NN-xTB model that reads the atomic charges and
    /// spin moments ([`crate::nn::density`]); zero without such a model.
    pub nn_density: f64,
    /// The Mermin entropy term `kT · Σ [f ln f + (1−f) ln(1−f)]` in HARTREE —
    /// already energy-dimensioned and NON-POSITIVE, i.e. it holds `−T·S_el`
    /// rather than `S_el`. Zero at the default `kt = 0` (integer filling).
    ///
    /// Deliberately NOT part of [`Self::total`]: `total()` stays the internal
    /// energy `E`, and [`Self::free_energy`] is `E − T·S_el`. Keeping them
    /// separate means the field can be added without perturbing a single
    /// existing number, and it makes the two quantities impossible to confuse
    /// at a call site — which matters because at finite `kt` the variational
    /// quantity, and hence the one whose gradient is the force, is the FREE
    /// energy, not `total()`.
    pub electronic_entropy: f64,
}

impl EnergyBreakdown {
    pub fn total(&self) -> f64 {
        self.increment
            + self.repulsion
            + self.eht_h0
            + self.acp
            + self.first_order_charge
            + self.second_order_charge
            + self.aes_multipole
            + self.spin
            + self.third_order_charge
            + self.fourth_order_charge
            + self.fock_mfx
            + self.onsite_ofx
            + self.onsite_vsh
            + self.d4srev
            + self.dispersion
            + self.external_field
            + self.magnetic_orbital
            + self.spin_zeeman
            + self.solvation
            + self.nn_density
    }

    /// The Mermin FREE energy `A = E − T·S_el` (Hartree).
    ///
    /// At the default `kt = 0` this equals [`Self::total`] exactly (the entropy
    /// term is identically zero), so nothing that reports `total()` changes.
    /// At finite `kt` this is the variational quantity: `A` is stationary with
    /// respect to the density AND the occupations, so Hellmann–Feynman holds
    /// for `dA/dR` and NOT for `dE/dR`. Anything differentiating a smeared run
    /// — forces, stress, the DC subsystem energies of the divide-and-conquer track — must use this.
    ///
    /// [`Self::electronic_entropy`] already carries `−T·S_el`, hence the `+`.
    pub fn free_energy(&self) -> f64 {
        self.total() + self.electronic_entropy
    }

    /// (label, value) pairs of every energy term, in the report order. This is
    /// the single source for the per-term decompositions exposed by the CLI,
    /// Python, and ASE interfaces.
    pub fn components(&self) -> Vec<(&'static str, f64)> {
        let mut terms = vec![
            ("increment", self.increment),
            ("repulsion", self.repulsion),
            ("eht_h0", self.eht_h0),
            ("acp", self.acp),
            ("first_order_charge", self.first_order_charge),
            ("second_order_charge", self.second_order_charge),
            ("aes_multipole", self.aes_multipole),
            ("spin", self.spin),
            ("third_order_charge", self.third_order_charge),
            ("fourth_order_charge", self.fourth_order_charge),
            ("fock_mfx", self.fock_mfx),
            ("onsite_ofx", self.onsite_ofx),
            ("onsite_vsh", self.onsite_vsh),
            ("d4srev", self.d4srev),
            ("dispersion", self.dispersion),
            ("external_field", self.external_field),
            ("magnetic_orbital", self.magnetic_orbital),
            ("spin_zeeman", self.spin_zeeman),
            ("solvation", self.solvation),
        ];
        // Listed only by a model that has it.
        if self.nn_density != 0.0 {
            terms.push(("nn_density", self.nn_density));
        }
        terms
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalculationResult {
    pub energy: EnergyBreakdown,
    /// Cartesian energy gradient in hartree/bohr, one vector per atom.
    /// An empty vector means the calculation did not provide a gradient.
    pub gradient: Vec<[f64; 3]>,
    pub coordination_numbers: Vec<f64>,
    /// MOLECULAR dipole moment (a.u.), Mulliken monopoles + cumulative atomic
    /// dipoles; zero when the converged state carries no charge information.
    /// With post-SCF CPCM-X it is `−dE/dF` of the total energy, which adds the
    /// restoring free energy's response to the moment of the conductor density.
    ///
    /// `None` for ANY cell, and that is a statement about the operator, not a
    /// missing feature: `Σ q_A r_A` is built from the position operator, which
    /// on the Born–von-Kármán torus is `i ∂/∂k` and not a multiplication by
    /// `r`. Translating one basis atom by a lattice vector maps the crystal to
    /// itself and changes the sum, so the number depends on how the cell was
    /// WRITTEN. Measured on rock-salt NaCl at `a = 5.6 Å`: with Cl at
    /// `a/2(1,1,1)` the sum is `8.460008` a.u. and with Cl translated by
    /// `−a₁` it is `4.884388` a.u., while the total energy agrees to all
    /// twelve printed digits (`−622.499456566967` Eh) and the stress to every
    /// digit of `25.480301` GPa. The rest of the crate already takes this
    /// position (`crate::response` zeroes the length-gauge transition moments
    /// under PBC and reports the velocity gauge; `--multipole-gradient` and
    /// `crate::magnetic::ecd` refuse a cell by name), and this field was the
    /// one place that still filled it with home-cell values.
    ///
    /// The periodic objects that DO exist are `crate::dfpt::berry`
    /// (macroscopic polarization, modulo its quantum) and
    /// `crate::dfpt::field::born_effective_charges`. For a slab or a chain the
    /// component along the vacuum axis is well defined and is reported, with
    /// the tin-foil term it feeds, by `crate::periodic::reduced`
    /// (`stack.cell_dipole` / `stack.transverse_dipole`, `--scf-verbose`) —
    /// this field does not second-guess that projection.
    pub dipole: Option<[f64; 3]>,
    /// Assembled per-shell charge potential `V^total_s = ∂E/∂q_s` (the summed
    /// first/second/third/fourth-order shell adjoints, γ4 included). `None` when
    /// the state carries no shell-charge information. Consumed by the analytic
    /// periodic stress' charge-response (Pulay) channel.
    pub shell_potential: Option<Vec<f64>>,
}

impl CalculationResult {
    /// The complete Cartesian gradient, when the single point provided it.
    pub fn cartesian_gradient(&self) -> Option<&[[f64; 3]]> {
        (!self.gradient.is_empty()).then_some(self.gradient.as_slice())
    }
}

/// One spin channel of the CONVERGED molecular orbitals, from the SCC
/// Fock/overlap generalized eigenproblem `F C = S C eps`. ATOMIC UNITS.
#[derive(Clone, Debug)]
pub struct OrbitalSet {
    /// Orbital energies (Eh), ascending.
    pub energies: Vec<f64>,
    /// MO coefficients (`nao x nmo`; column `i` belongs to `energies[i]`).
    pub coefficients: Matrix,
    /// Occupation numbers (aufbau valence filling: 2/0 restricted, 1/0 per
    /// spin unrestricted; the production SCF runs at kT = 0).
    pub occupations: Vec<f64>,
    /// Highest occupied MO index (`None` with zero electrons in the channel).
    pub homo: Option<usize>,
    /// Lowest unoccupied MO index (`None` when every MO is occupied).
    pub lumo: Option<usize>,
}

impl OrbitalSet {
    fn from_fock_overlap(
        fock: &Matrix,
        overlap: &Matrix,
        occupied: usize,
        occupancy: f64,
    ) -> Result<Self> {
        let eigen = crate::scf::generalized_symmetric_eigen(fock, overlap)?;
        let nmo = eigen.values.len();
        let filled = occupied.min(nmo);
        let mut occupations = vec![0.0; nmo];
        for value in occupations.iter_mut().take(filled) {
            *value = occupancy;
        }
        Ok(Self {
            energies: eigen.values,
            coefficients: eigen.vectors,
            occupations,
            homo: filled.checked_sub(1),
            lumo: (filled < nmo).then_some(filled),
        })
    }

    pub fn homo_energy(&self) -> Option<f64> {
        self.homo.map(|index| self.energies[index])
    }

    pub fn lumo_energy(&self) -> Option<f64> {
        self.lumo.map(|index| self.energies[index])
    }

    pub fn homo_lumo_gap(&self) -> Option<f64> {
        Some(self.lumo_energy()? - self.homo_energy()?)
    }
}

/// Converged molecular-orbital analysis of an [`ElectronicState`]:
/// `restricted` for a closed-shell state, `alpha` + `beta` for open shell.
#[derive(Clone, Debug)]
pub struct OrbitalAnalysis {
    pub restricted: Option<OrbitalSet>,
    pub alpha: Option<OrbitalSet>,
    pub beta: Option<OrbitalSet>,
}

impl OrbitalAnalysis {
    /// The HOMO-LUMO gap (Eh): the restricted gap, or for an open-shell state
    /// `min(lumo_alpha, lumo_beta) - max(homo_alpha, homo_beta)`.
    pub fn homo_lumo_gap(&self) -> Option<f64> {
        if let Some(set) = &self.restricted {
            return set.homo_lumo_gap();
        }
        let alpha = self.alpha.as_ref()?;
        let beta = self.beta.as_ref()?;
        let homo = [alpha.homo_energy(), beta.homo_energy()]
            .into_iter()
            .flatten()
            .fold(f64::NEG_INFINITY, f64::max);
        let lumo = [alpha.lumo_energy(), beta.lumo_energy()]
            .into_iter()
            .flatten()
            .fold(f64::INFINITY, f64::min);
        (homo.is_finite() && lumo.is_finite()).then_some(lumo - homo)
    }
}

impl ElectronicState {
    /// Molecular-orbital analysis of the CONVERGED state (orbital energies,
    /// MO coefficients, occupations, HOMO/LUMO/gap) by re-diagonalizing the
    /// stored Fock/overlap -- identical to the SCF's final diagonalization.
    /// Routes restricted / unrestricted automatically from the stored spin
    /// Focks. ATOMIC UNITS (Eh).
    pub fn orbital_analysis(&self) -> Result<OrbitalAnalysis> {
        let missing =
            |what: &str| GxtbError::InvalidInput(format!("orbital analysis: missing {what}"));
        let overlap = self.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
        if let (Some(alpha_fock), Some(beta_fock)) =
            (self.alpha_fock.as_ref(), self.beta_fock.as_ref())
        {
            let alpha_electrons = self
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?;
            let beta_electrons = self
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?;
            Ok(OrbitalAnalysis {
                restricted: None,
                alpha: Some(OrbitalSet::from_fock_overlap(
                    alpha_fock,
                    overlap,
                    alpha_electrons,
                    1.0,
                )?),
                beta: Some(OrbitalSet::from_fock_overlap(
                    beta_fock,
                    overlap,
                    beta_electrons,
                    1.0,
                )?),
            })
        } else {
            let fock = self.fock.as_ref().ok_or_else(|| missing("Fock"))?;
            let electrons = self
                .electron_count
                .ok_or_else(|| missing("electron count"))?;
            if electrons % 2 != 0 {
                return Err(GxtbError::InvalidInput(format!(
                    "orbital analysis: odd electron count {electrons} on a restricted state"
                )));
            }
            Ok(OrbitalAnalysis {
                restricted: Some(OrbitalSet::from_fock_overlap(
                    fock,
                    overlap,
                    electrons / 2,
                    2.0,
                )?),
                alpha: None,
                beta: None,
            })
        }
    }
}

#[derive(Clone, Debug)]
pub struct GxtbCalculator {
    pub(crate) parameters: ParameterStore,
    pub(crate) options: CalculationOptions,
}

mod assembly;
mod gradient_response;
mod periodic_fd;
pub mod periodic_optimizer;
pub(crate) mod periodic_stress;
pub mod properties;
mod streamed_gradient;
pub(crate) use streamed_gradient::{
    CapturedAdjoints, GradientStream, streamed_gradient_captured, streaming_refusal,
    streams_by_default,
};
pub use streamed_gradient::{
    StreamedGradientReport, streamed_gradient, streamed_periodic_gradient,
};

pub(crate) use gradient_response::*;
pub use periodic_fd::{periodic_numerical_forces, periodic_numerical_stress};
pub(crate) use periodic_fd::{
    energy_only_options, probe_error, require_converged_probe, stress_of_energy,
    unconverged_probe,
};
#[cfg(test)]
pub(crate) use periodic_fd::periodic_total_energy;
pub(crate) use periodic_stress::{
    exchange_strain_tables, periodic_analytic_stress_from_state, periodic_deformation_stress,
};
pub use periodic_stress::{periodic_analytic_stress, periodic_stress};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::{D4RevParameters, D4SRevParameters, D4ThreeBodyTriple, D4TwoBodyPair};
    use crate::molecule::{Atom, Molecule};

    fn synthetic_parameters() -> ParameterStore {
        let mut params = ParameterStore::new();
        params.insert_float_array("pa_increment", vec![0.1, 0.0]);
        params.insert_float_array("pa_cn_rcov", vec![0.8, 0.9]);
        params.insert_float_array("pa_rvdw_scale", vec![1.0, 1.0]);
        params.insert_float_array("pa_rep_alpha", vec![1.2, 1.4]);
        params.insert_float_array("pa_rep_cn", vec![0.05, 0.04]);
        params.insert_float_array("pa_rep_k1", vec![0.02, 0.03]);
        params.insert_float_array("pa_rep_zeff", vec![1.0, 2.0]);
        params.insert_float_array("pa_rep_q", vec![0.1, 0.2]);
        params.insert_float_array("pa_rep_roffset", vec![0.05, 0.08]);
        params
    }

    fn h2(distance: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [distance, 0.0, 0.0],
                },
            ],
            0,
        )
        .unwrap()
    }

    #[test]
    fn h2_repulsion_gradient_matches_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                repulsion_pair: Some(RepulsionPair::default()),
                ..CalculationOptions::default()
            },
        );
        let state = ElectronicState::neutral(&h2(1.5));
        let h = 1.0e-6;
        let e_plus = calc.calculate(&h2(1.5 + h), &state).unwrap().energy.total();
        let e_minus = calc.calculate(&h2(1.5 - h), &state).unwrap().energy.total();
        let fd = (e_plus - e_minus) / (2.0 * h);
        let result = calc.calculate(&h2(1.5), &state).unwrap();
        let analytic = result.gradient[1][0];
        assert!((fd - analytic).abs() < 1.0e-6);
    }

    fn bent_h2o(oxygen_x: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 2,
                    position: [oxygen_x, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.96, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.24, 0.93, 0.0],
                },
            ],
            0,
        )
        .unwrap()
    }

    #[test]
    fn h2o_repulsion_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                repulsion_pair: Some(RepulsionPair::default()),
                ..CalculationOptions::default()
            },
        );
        let molecule = bent_h2o(0.0);
        let state = ElectronicState::neutral(&molecule);
        let h = 1.0e-6;
        let e_plus = calc
            .calculate(&bent_h2o(h), &state)
            .unwrap()
            .energy
            .repulsion;
        let e_minus = calc
            .calculate(&bent_h2o(-h), &state)
            .unwrap()
            .energy
            .repulsion;
        let fd = (e_plus - e_minus) / (2.0 * h);
        let result = calc.calculate(&molecule, &state).unwrap();
        println!(
            "repulsion_test energy={:.12} grad_o_x={:.12} fd_o_x={:.12}",
            result.energy.repulsion, result.gradient[0][0], fd
        );
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-6);
    }

    fn acp_state_with_overlap(spv: Matrix, derivative: Matrix) -> ElectronicState {
        let mut state = ElectronicState::default();
        state.density = Some(Matrix::from_vec(2, 2, vec![2.0, 0.4, 0.4, 1.0]).unwrap());
        state.acp_projector_overlap = Some(spv);
        let zero = Matrix::zeros(2, 2);
        state.acp_projector_overlap_derivatives = Some(vec![
            derivative,
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ]);
        state
    }

    #[test]
    fn calculator_acp_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let derivative = Matrix::from_vec(2, 2, vec![0.0, 0.2, -0.1, 0.0]).unwrap();
        let h = 1.0e-6;
        let plus_spv = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s + h * ds)
                .collect(),
        )
        .unwrap();
        let minus_spv = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s - h * ds)
                .collect(),
        )
        .unwrap();

        let result = calc
            .calculate(&molecule, &acp_state_with_overlap(spv, derivative.clone()))
            .unwrap();
        let e_plus = calc
            .calculate(
                &molecule,
                &acp_state_with_overlap(plus_spv, derivative.clone()),
            )
            .unwrap()
            .energy
            .acp;
        let e_minus = calc
            .calculate(&molecule, &acp_state_with_overlap(minus_spv, derivative))
            .unwrap()
            .energy
            .acp;
        let fd = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_acp_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy.acp, result.gradient[0][0], fd
        );
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-7);
    }

    #[test]
    fn calculator_acp_hamiltonian_adjoint_gradient_is_wired() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let derivative = Matrix::from_vec(2, 2, vec![0.0, 0.2, -0.1, 0.0]).unwrap();
        let upstream = Matrix::from_vec(2, 2, vec![0.5, -0.2, 0.1, 0.7]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let derivatives = vec![
            derivative.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ];
        let mut state = ElectronicState::default();
        state.acp_projector_overlap = Some(spv.clone());
        state.acp_hamiltonian_adjoint = Some(upstream.clone());
        state.acp_projector_overlap_derivatives = Some(derivatives.clone());

        let result = calc.calculate(&molecule, &state).unwrap();
        let expected = acp_hamiltonian_potential_gradient(&spv, &upstream, &derivatives)
            .unwrap()
            .gradient_components[0];
        assert!((result.gradient[0][0] - expected).abs() < 1.0e-12);
    }

    fn h0_shells(level_shift: &[f64]) -> Vec<EhtShell> {
        vec![
            EhtShell {
                atom: 0,
                angular_momentum: 0,
                level: -0.55 + level_shift[0],
                wolfsberg: 1.2,
                shpoly_element: 0.1,
                shpoly_shell: 1.1,
                covalent_radius: 0.7,
                hamiltonian_scale: 1.0,
            },
            EhtShell {
                atom: 1,
                angular_momentum: 0,
                level: -0.35 + level_shift[1],
                wolfsberg: 1.4,
                shpoly_element: 0.2,
                shpoly_shell: 0.8,
                covalent_radius: 0.8,
                hamiltonian_scale: 1.0,
            },
        ]
    }

    fn h0_state(
        overlap: Matrix,
        distances: Matrix,
        shells: Vec<EhtShell>,
        overlap_derivative: Matrix,
        distance_derivatives: crate::formula::PairDistanceDerivatives,
        level_derivative: Vec<f64>,
    ) -> ElectronicState {
        let zero_overlap = Matrix::zeros(2, 2);
        let mut overlap_derivatives = vec![zero_overlap; 6];
        let mut level_derivatives = vec![vec![0.0; 2]; 6];
        overlap_derivatives[3] = overlap_derivative;
        level_derivatives[3] = level_derivative;

        ElectronicState {
            density: Some(Matrix::from_vec(2, 2, vec![1.6, 0.25, 0.3, 0.8]).unwrap()),
            h0_scaled_overlap: Some(overlap),
            h0_ao_shell: Some(vec![0, 1]),
            h0_shells: Some(shells),
            h0_interatomic_distances: Some(distances),
            h0_scaled_overlap_derivatives: Some(overlap_derivatives),
            h0_pair_distance_derivatives: Some(distance_derivatives),
            h0_shell_level_derivatives: Some(level_derivatives),
            ..ElectronicState::default()
        }
    }

    fn perturb_matrix(base: &Matrix, derivative: &Matrix, scale: f64) -> Matrix {
        Matrix::from_vec(
            base.nrows(),
            base.ncols(),
            base.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(value, dvalue)| value + scale * dvalue)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn calculator_h0_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.22, 0.22, 1.0]).unwrap();
        let distances = Matrix::from_vec(2, 2, vec![0.0, 2.1, 2.1, 0.0]).unwrap();
        let overlap_derivative = Matrix::from_vec(2, 2, vec![0.0, 0.07, 0.07, 0.0]).unwrap();
        // Atom 1 at +x of atom 0: `∂r_01/∂R_1x = +1`, i.e. the former component-3
        // table `[[0, 1], [1, 0]]`, kept as a matrix for the FD displacement.
        let pair_distance_derivatives = crate::formula::PairDistanceDerivatives::from_unit_vectors(
            2,
            vec![[0.0; 3], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]],
        );
        let distance_derivative = pair_distance_derivatives.component_matrix(3);
        let level_derivative = vec![0.02, -0.03];
        let h = 1.0e-6;

        let result = calc
            .calculate(
                &molecule,
                &h0_state(
                    overlap.clone(),
                    distances.clone(),
                    h0_shells(&[0.0, 0.0]),
                    overlap_derivative.clone(),
                    pair_distance_derivatives.clone(),
                    level_derivative.clone(),
                ),
            )
            .unwrap();
        let e_plus = calc
            .calculate(
                &molecule,
                &h0_state(
                    perturb_matrix(&overlap, &overlap_derivative, h),
                    perturb_matrix(&distances, &distance_derivative, h),
                    h0_shells(&[h * level_derivative[0], h * level_derivative[1]]),
                    overlap_derivative.clone(),
                    pair_distance_derivatives.clone(),
                    level_derivative.clone(),
                ),
            )
            .unwrap()
            .energy
            .total();
        let e_minus = calc
            .calculate(
                &molecule,
                &h0_state(
                    perturb_matrix(&overlap, &overlap_derivative, -h),
                    perturb_matrix(&distances, &distance_derivative, -h),
                    h0_shells(&[-h * level_derivative[0], -h * level_derivative[1]]),
                    overlap_derivative,
                    pair_distance_derivatives,
                    level_derivative,
                ),
            )
            .unwrap()
            .energy
            .total();
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_h0_test energy={:.12} grad_atom1_x={:.12} fd_atom1_x={:.12}",
            result.energy.eht_h0, result.gradient[1][0], finite_difference
        );
        assert!((finite_difference - result.gradient[1][0]).abs() < 1.0e-10);
    }

    fn aes_spin_state(
        multipoles: Vec<f64>,
        kernel: Matrix,
        spin_moments: Vec<f64>,
        dkernel: Matrix,
        dmultipole: Vec<f64>,
        dspin: Vec<f64>,
    ) -> ElectronicState {
        let zero_kernel = Matrix::zeros(3, 3);
        let zero_multipole = vec![0.0; 3];
        let mut aes_kernel_derivatives = vec![zero_kernel; 6];
        let mut aes_multipole_derivatives = vec![zero_multipole; 6];
        aes_kernel_derivatives[0] = dkernel;
        aes_multipole_derivatives[0] = dmultipole;

        let mut spin_derivatives = vec![vec![[0.0; 3]; 2]; 2];
        spin_derivatives[0][0][0] = dspin[0];
        spin_derivatives[1][0][0] = dspin[1];

        ElectronicState {
            aes_multipoles: Some(multipoles),
            aes_kernel: Some(kernel),
            aes_kernel_derivatives: Some(aes_kernel_derivatives),
            aes_multipole_derivatives: Some(aes_multipole_derivatives),
            spin_moments: Some(spin_moments),
            spin_coupling: Some(vec![1.4, 0.2, 0.2, 0.8]),
            spin_moment_derivatives: Some(spin_derivatives),
            ..ElectronicState::default()
        }
    }

    #[test]
    fn spin_overlap_response_falls_back_to_unrestricted_densities() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = Molecule::new(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .unwrap();
        let mut state = ElectronicState::neutral(&molecule);
        state.spin_moments = Some(vec![0.5]);
        state.spin_coupling = Some(vec![0.8]);
        state.alpha_density = Some(Matrix::from_vec(1, 1, vec![0.7]).unwrap());
        state.beta_density = Some(Matrix::from_vec(1, 1, vec![0.2]).unwrap());
        state.h0_ao_shell = Some(vec![0]);
        state.overlap_derivatives = Some(vec![
            Matrix::from_vec(1, 1, vec![0.3]).unwrap(),
            Matrix::zeros(1, 1),
            Matrix::zeros(1, 1),
        ]);

        let result = calc.calculate(&molecule, &state).unwrap();
        let expected = (0.8 * 0.5) * ((0.7 - 0.2) * 0.3);
        assert!((result.gradient[0][0] - expected).abs() < 1.0e-12);
    }

    #[test]
    fn calculator_aes_spin_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let multipoles = vec![0.2, -0.1, 0.3];
        let kernel =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 0.8, -0.3, 0.1, -0.3, 0.7]).unwrap();
        let dkernel =
            Matrix::from_vec(3, 3, vec![0.1, -0.2, 0.0, -0.2, 0.05, 0.2, 0.0, 0.2, -0.1]).unwrap();
        let dmultipole = vec![0.05, -0.02, 0.04];
        let spin_moments = vec![0.2, -0.1];
        let dspin = vec![0.3, -0.2];

        let h = 1.0e-6;
        let plus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m + h * dm)
            .collect();
        let minus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m - h * dm)
            .collect();
        let plus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k + h * dk)
                .collect(),
        )
        .unwrap();
        let minus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k - h * dk)
                .collect(),
        )
        .unwrap();
        let plus_spin: Vec<_> = spin_moments
            .iter()
            .zip(dspin.iter())
            .map(|(m, dm)| m + h * dm)
            .collect();
        let minus_spin: Vec<_> = spin_moments
            .iter()
            .zip(dspin.iter())
            .map(|(m, dm)| m - h * dm)
            .collect();

        let result = calc
            .calculate(
                &molecule,
                &aes_spin_state(
                    multipoles.clone(),
                    kernel.clone(),
                    spin_moments.clone(),
                    dkernel.clone(),
                    dmultipole.clone(),
                    dspin.clone(),
                ),
            )
            .unwrap();
        let e_plus = calc
            .calculate(
                &molecule,
                &aes_spin_state(
                    plus_multipoles,
                    plus_kernel,
                    plus_spin,
                    dkernel.clone(),
                    dmultipole.clone(),
                    dspin.clone(),
                ),
            )
            .unwrap()
            .energy
            .total();
        let e_minus = calc
            .calculate(
                &molecule,
                &aes_spin_state(
                    minus_multipoles,
                    minus_kernel,
                    minus_spin,
                    dkernel,
                    dmultipole,
                    dspin,
                ),
            )
            .unwrap()
            .energy
            .total();
        let fd = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_aes_spin_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy.total(),
            result.gradient[0][0],
            fd
        );
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-10);
    }

    fn mfx_ofx_state(
        mfx_overlap: Matrix,
        mfx_gamma: Matrix,
        ofx_pdual: Matrix,
        ofx_lambda: Matrix,
        dmfx_overlap: Matrix,
        dmfx_gamma: Matrix,
        dofx_pdual: Matrix,
        dofx_lambda: Matrix,
    ) -> ElectronicState {
        let zero_mfx = Matrix::zeros(2, 2);
        let zero_ofx = Matrix::zeros(2, 2);
        let mut mfx_overlap_derivatives = vec![zero_mfx.clone(); 6];
        let mut mfx_gamma_derivatives = vec![zero_mfx; 6];
        let mut ofx_pdual_derivatives = vec![zero_ofx.clone(); 6];
        let mut ofx_lambda_derivatives = vec![zero_ofx; 6];
        mfx_overlap_derivatives[0] = dmfx_overlap;
        mfx_gamma_derivatives[0] = dmfx_gamma;
        ofx_pdual_derivatives[0] = dofx_pdual;
        ofx_lambda_derivatives[0] = dofx_lambda;

        ElectronicState {
            density: Some(Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.2, 0.7]).unwrap()),
            mfx_overlap: Some(mfx_overlap),
            mfx_gamma: Some(mfx_gamma),
            mfx_overlap_derivatives: Some(mfx_overlap_derivatives),
            mfx_gamma_derivatives: Some(mfx_gamma_derivatives),
            ofx_angular_momenta: Some(vec![1, 1]),
            ofx_dual_density: Some(ofx_pdual),
            ofx_lambda: Some(ofx_lambda),
            ofx_dual_density_derivatives: Some(ofx_pdual_derivatives),
            ofx_lambda_derivatives: Some(ofx_lambda_derivatives),
            ..ElectronicState::default()
        }
    }

    fn dynamic_lambda_for_test(
        base: &Matrix,
        kq: &[f64],
        ao_shell: &[usize],
        shell_charges: &[f64],
    ) -> Matrix {
        let mut lambda = Matrix::zeros(base.nrows(), base.ncols());
        for i in 0..base.nrows() {
            let qi = shell_charges[ao_shell[i]];
            for j in 0..base.ncols() {
                let qj = shell_charges[ao_shell[j]];
                let factor = 1.0 - 0.5 * (qi * kq[i] + qj * kq[j]);
                lambda[(i, j)] = base[(i, j)] * factor;
            }
        }
        lambda
    }

    #[allow(clippy::too_many_arguments)]
    fn unified_open_shell_exchange_state(
        overlap: Matrix,
        gamma: Matrix,
        bocorr: Matrix,
        base_lambda: Matrix,
        doverlap: Matrix,
        dgamma: Matrix,
        dbocorr: Matrix,
        alpha: Matrix,
        beta: Matrix,
        reference_shell_populations: &[f64],
    ) -> ElectronicState {
        let ao_shell = vec![0, 1];
        let kq = vec![0.3, -0.2];
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let shell_charges = crate::scf::mulliken_shell_charges(
            reference_shell_populations,
            &total,
            &overlap,
            &ao_shell,
        )
        .unwrap();
        let lambda = dynamic_lambda_for_test(&base_lambda, &kq, &ao_shell, &shell_charges);
        let mut overlap_derivatives = vec![Matrix::zeros(2, 2); 6];
        let mut gamma_derivatives = vec![Matrix::zeros(2, 2); 6];
        let mut bocorr_derivatives = vec![Matrix::zeros(2, 2); 6];
        overlap_derivatives[0] = doverlap;
        gamma_derivatives[0] = dgamma;
        bocorr_derivatives[0] = dbocorr;

        ElectronicState {
            density: Some(total),
            alpha_density: Some(alpha),
            beta_density: Some(beta),
            overlap: Some(overlap),
            overlap_derivatives: Some(overlap_derivatives),
            h0_ao_shell: Some(ao_shell),
            h0_shells: Some(h0_shells(&[0.0, 0.0])),
            mfx_gamma: Some(gamma),
            mfx_gamma_derivatives: Some(gamma_derivatives),
            mfx_bocorr: Some(bocorr),
            mfx_bocorr_derivatives: Some(bocorr_derivatives),
            ofx_lambda: Some(lambda),
            ofx_lambda_base: Some(base_lambda),
            ofx_kq: Some(kq),
            ofx_lambda_derivatives: Some(Vec::new()),
            ..ElectronicState::default()
        }
    }

    #[test]
    fn calculator_mfx_open_shell_path_uses_total_density() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule =
            Molecule::with_charge_and_multiplicity(h2(1.5).atoms().to_vec(), 0, 3).unwrap();
        let alpha = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 0.3]).unwrap();
        let beta = Matrix::from_vec(2, 2, vec![0.2, -0.1, -0.1, 0.4]).unwrap();
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let mut state = ElectronicState::neutral(&molecule);
        state.density = Some(total.clone());
        state.alpha_density = Some(alpha);
        state.beta_density = Some(beta);
        state.alpha_electron_count = Some(2);
        state.beta_electron_count = Some(1);
        state.mfx_overlap = Some(overlap.clone());
        state.mfx_gamma = Some(gamma.clone());

        let result = calc.calculate(&molecule, &state).unwrap();
        let expected = mfx_energy_fock_overlap(&total, &overlap, &gamma)
            .unwrap()
            .energy;
        assert!((result.energy.fock_mfx - expected).abs() < 1.0e-12);
    }

    #[test]
    fn calculator_unified_open_shell_exchange_gradient_matches_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule =
            Molecule::with_charge_and_multiplicity(h2(1.5).atoms().to_vec(), 0, 2).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.17, 0.17, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![0.9, 0.42, 0.42, 0.7]).unwrap();
        let bocorr = Matrix::from_vec(2, 2, vec![0.0, 0.08, 0.08, 0.0]).unwrap();
        let base_lambda = Matrix::from_vec(2, 2, vec![0.55, 0.03, 0.03, 0.38]).unwrap();
        let doverlap = Matrix::from_vec(2, 2, vec![0.04, -0.03, -0.03, -0.02]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.06, -0.01, -0.01, 0.05]).unwrap();
        let dbocorr = Matrix::from_vec(2, 2, vec![0.0, 0.02, 0.02, 0.0]).unwrap();
        let alpha = Matrix::from_vec(2, 2, vec![0.8, 0.18, 0.18, 0.35]).unwrap();
        let beta = Matrix::from_vec(2, 2, vec![0.25, -0.07, -0.07, 0.42]).unwrap();
        let reference_shell_populations = [1.2, 1.1];
        let h = 1.0e-6;

        let result = calc
            .calculate(
                &molecule,
                &unified_open_shell_exchange_state(
                    overlap.clone(),
                    gamma.clone(),
                    bocorr.clone(),
                    base_lambda.clone(),
                    doverlap.clone(),
                    dgamma.clone(),
                    dbocorr.clone(),
                    alpha.clone(),
                    beta.clone(),
                    &reference_shell_populations,
                ),
            )
            .unwrap();
        let e_plus = calc
            .calculate(
                &molecule,
                &unified_open_shell_exchange_state(
                    perturb_matrix(&overlap, &doverlap, h),
                    perturb_matrix(&gamma, &dgamma, h),
                    perturb_matrix(&bocorr, &dbocorr, h),
                    base_lambda.clone(),
                    doverlap.clone(),
                    dgamma.clone(),
                    dbocorr.clone(),
                    alpha.clone(),
                    beta.clone(),
                    &reference_shell_populations,
                ),
            )
            .unwrap()
            .energy
            .fock_mfx;
        let e_minus = calc
            .calculate(
                &molecule,
                &unified_open_shell_exchange_state(
                    perturb_matrix(&overlap, &doverlap, -h),
                    perturb_matrix(&gamma, &dgamma, -h),
                    perturb_matrix(&bocorr, &dbocorr, -h),
                    base_lambda,
                    doverlap,
                    dgamma,
                    dbocorr,
                    alpha,
                    beta,
                    &reference_shell_populations,
                ),
            )
            .unwrap()
            .energy
            .fock_mfx;
        let fd = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_unified_open_shell_exchange_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy.fock_mfx, result.gradient[0][0], fd
        );
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-9);
    }

    #[test]
    fn calculator_mfx_ofx_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let mfx_overlap = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let mfx_gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let ofx_pdual = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let ofx_lambda = Matrix::from_vec(2, 2, vec![0.8, 0.15, 0.15, 0.7]).unwrap();
        let dmfx_overlap = Matrix::from_vec(2, 2, vec![0.0, 0.04, 0.04, 0.0]).unwrap();
        let dmfx_gamma = Matrix::from_vec(2, 2, vec![0.1, -0.03, -0.03, 0.2]).unwrap();
        let dofx_pdual = Matrix::from_vec(2, 2, vec![0.03, -0.02, -0.02, 0.05]).unwrap();
        let dofx_lambda = Matrix::from_vec(2, 2, vec![0.02, 0.04, 0.04, -0.01]).unwrap();
        let h = 1.0e-6;

        let result = calc
            .calculate(
                &molecule,
                &mfx_ofx_state(
                    mfx_overlap.clone(),
                    mfx_gamma.clone(),
                    ofx_pdual.clone(),
                    ofx_lambda.clone(),
                    dmfx_overlap.clone(),
                    dmfx_gamma.clone(),
                    dofx_pdual.clone(),
                    dofx_lambda.clone(),
                ),
            )
            .unwrap();
        let e_plus = calc
            .calculate(
                &molecule,
                &mfx_ofx_state(
                    perturb_matrix(&mfx_overlap, &dmfx_overlap, h),
                    perturb_matrix(&mfx_gamma, &dmfx_gamma, h),
                    perturb_matrix(&ofx_pdual, &dofx_pdual, h),
                    perturb_matrix(&ofx_lambda, &dofx_lambda, h),
                    dmfx_overlap.clone(),
                    dmfx_gamma.clone(),
                    dofx_pdual.clone(),
                    dofx_lambda.clone(),
                ),
            )
            .unwrap()
            .energy
            .total();
        let e_minus = calc
            .calculate(
                &molecule,
                &mfx_ofx_state(
                    perturb_matrix(&mfx_overlap, &dmfx_overlap, -h),
                    perturb_matrix(&mfx_gamma, &dmfx_gamma, -h),
                    perturb_matrix(&ofx_pdual, &dofx_pdual, -h),
                    perturb_matrix(&ofx_lambda, &dofx_lambda, -h),
                    dmfx_overlap,
                    dmfx_gamma,
                    dofx_pdual,
                    dofx_lambda,
                ),
            )
            .unwrap()
            .energy
            .total();
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_mfx_ofx_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy.total(),
            result.gradient[0][0],
            finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-9);
    }

    fn d4_triangle(atom0_x: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [atom0_x, 0.1, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [3.0, -0.2, 0.1],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.6, 2.5, -0.3],
                },
            ],
            0,
        )
        .unwrap()
    }

    fn d4_params() -> D4RevParameters {
        D4RevParameters {
            s6: 1.0,
            s8: 0.7,
            s9: 0.5,
            a1: 0.4,
            a2: 5.0,
        }
    }

    fn d4_dcn() -> Vec<Vec<[f64; 3]>> {
        let mut dcn = vec![vec![[0.0; 3]; 3]; 3];
        dcn[0][0][0] = 0.15;
        dcn[1][0][0] = -0.10;
        dcn[2][0][0] = 0.04;
        dcn
    }

    fn d4_pair() -> D4TwoBodyPair {
        D4TwoBodyPair {
            atom_i: 0,
            atom_j: 1,
            c6: 12.0,
            c8: 140.0,
            rdamp: 2.1,
            dc6_dq: [0.3, -0.2],
            dc8_dq: [0.4, 0.1],
            drdamp_dq: [0.02, -0.01],
            dc6_dcn: [0.8, -0.3],
            dc8_dcn: [-1.1, 0.5],
            drdamp_dcn: [0.05, -0.02],
        }
    }

    fn d4_triple(c9_shift: f64, damping_shift: f64) -> D4ThreeBodyTriple {
        D4ThreeBodyTriple {
            atom_i: 0,
            atom_j: 1,
            atom_k: 2,
            c9: -6.0 + c9_shift,
            damping: 0.85 + damping_shift,
            ddamping_dr: [0.03, -0.02, 0.01],
            dc9_dq: [0.11, -0.07, 0.05],
            dc9_dcn: [0.7, -0.4, 0.2],
        }
    }

    fn d4_state(
        pair: D4TwoBodyPair,
        triple: D4ThreeBodyTriple,
        dcn: Vec<Vec<[f64; 3]>>,
    ) -> ElectronicState {
        ElectronicState {
            dispersion: Some(DispersionSpec::D4SRev(D4SRevBundle {
                two_body_pairs: Some(vec![pair]),
                three_body_triples: Some(vec![triple]),
                cn_derivatives: Some(dcn),
                ..D4SRevBundle::from_parameters(D4SRevParameters {
                    base: d4_params(),
                    ..D4SRevParameters::default()
                })
            })),
            ..ElectronicState::default()
        }
    }

    fn d4_distance(molecule: &Molecule, i: usize, j: usize) -> f64 {
        molecule.distance(i, j)
    }

    fn d4_triple_damping_shift(
        base: &Molecule,
        shifted: &Molecule,
        triple: D4ThreeBodyTriple,
    ) -> f64 {
        let base_r = [
            d4_distance(base, triple.atom_i, triple.atom_j),
            d4_distance(base, triple.atom_i, triple.atom_k),
            d4_distance(base, triple.atom_j, triple.atom_k),
        ];
        let shifted_r = [
            d4_distance(shifted, triple.atom_i, triple.atom_j),
            d4_distance(shifted, triple.atom_i, triple.atom_k),
            d4_distance(shifted, triple.atom_j, triple.atom_k),
        ];
        (0..3)
            .map(|edge| triple.ddamping_dr[edge] * (shifted_r[edge] - base_r[edge]))
            .sum()
    }

    #[test]
    fn calculator_d4_revd4_energy_and_gradient_match_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = d4_triangle(0.0);
        let dcn = d4_dcn();
        let pair = d4_pair();
        let triple = d4_triple(0.0, 0.0);
        let result = calc
            .calculate(&molecule, &d4_state(pair, triple, dcn.clone()))
            .unwrap();

        let h = 1.0e-6;
        let plus_molecule = d4_triangle(h);
        let minus_molecule = d4_triangle(-h);
        let dc6_dx = pair.dc6_dcn[0] * dcn[0][0][0] + pair.dc6_dcn[1] * dcn[1][0][0];
        let dc8_dx = pair.dc8_dcn[0] * dcn[0][0][0] + pair.dc8_dcn[1] * dcn[1][0][0];
        let drdamp_dx = pair.drdamp_dcn[0] * dcn[0][0][0] + pair.drdamp_dcn[1] * dcn[1][0][0];
        let dc9_dx = triple.dc9_dcn[0] * dcn[0][0][0]
            + triple.dc9_dcn[1] * dcn[1][0][0]
            + triple.dc9_dcn[2] * dcn[2][0][0];
        let mut plus_pair = pair;
        let mut minus_pair = pair;
        plus_pair.c6 += h * dc6_dx;
        plus_pair.c8 += h * dc8_dx;
        plus_pair.rdamp += h * drdamp_dx;
        minus_pair.c6 -= h * dc6_dx;
        minus_pair.c8 -= h * dc8_dx;
        minus_pair.rdamp -= h * drdamp_dx;
        let plus_triple = d4_triple(
            h * dc9_dx,
            d4_triple_damping_shift(&molecule, &plus_molecule, triple),
        );
        let minus_triple = d4_triple(
            -h * dc9_dx,
            d4_triple_damping_shift(&molecule, &minus_molecule, triple),
        );
        let e_plus = calc
            .calculate(
                &plus_molecule,
                &d4_state(plus_pair, plus_triple, dcn.clone()),
            )
            .unwrap()
            .energy
            .total();
        let e_minus = calc
            .calculate(&minus_molecule, &d4_state(minus_pair, minus_triple, dcn))
            .unwrap()
            .energy
            .total();
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "calculator_d4_revd4_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy.d4srev, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-8);
    }

    #[test]
    fn calculator_first_order_ipea_cn_gradient_uses_mu_derivatives() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.4);
        let mut state = ElectronicState::neutral(&molecule);
        state.atomic_charges = Some(vec![0.15, -0.05]);
        state.charge_shell_charges = Some(vec![0.3, -0.2]);
        state.charge_shell_atoms = Some(vec![0, 1]);
        state.charge_first_order_mu = Some(vec![0.7, -0.5]);
        let mut dmu = vec![vec![0.0; 2]; 6];
        dmu[0] = vec![0.11, -0.07];
        state.charge_first_order_mu_derivatives = Some(dmu);
        state.charge_first_order_kdis = Some(0.4);
        state.charge_first_order_kx = Some(1.2);
        state.charge_first_order_ks = Some(0.3);
        let result = calc.calculate(&molecule, &state).unwrap();
        let h = 1.0e-6;
        let mut plus = state.clone();
        plus.charge_first_order_mu = Some(vec![0.7 + h * 0.11, -0.5 - h * 0.07]);
        plus.charge_first_order_mu_derivatives = None;
        let mut minus = state.clone();
        minus.charge_first_order_mu = Some(vec![0.7 - h * 0.11, -0.5 + h * 0.07]);
        minus.charge_first_order_mu_derivatives = None;
        let e_plus = calc
            .calculate(&molecule, &plus)
            .unwrap()
            .energy
            .first_order_charge;
        let e_minus = calc
            .calculate(&molecule, &minus)
            .unwrap()
            .energy
            .first_order_charge;
        let fd = (e_plus - e_minus) / (2.0 * h);
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn calculator_h0_anisotropy_matrix_gradient_matches_finite_difference() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.4);
        let mut state = ElectronicState::neutral(&molecule);
        state.density = Some(Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.3, 0.7]).unwrap());
        state.h0_anisotropy = Some(Matrix::from_vec(2, 2, vec![0.4, -0.1, -0.1, 0.2]).unwrap());
        let derivative = Matrix::from_vec(2, 2, vec![0.03, 0.08, -0.04, -0.02]).unwrap();
        let mut derivatives = vec![Matrix::zeros(2, 2); 6];
        derivatives[0] = derivative.clone();
        state.h0_anisotropy_derivatives = Some(derivatives);
        let result = calc.calculate(&molecule, &state).unwrap();
        let h = 1.0e-6;
        let mut plus = state.clone();
        plus.h0_anisotropy = Some(perturb_matrix(
            state.h0_anisotropy.as_ref().unwrap(),
            &derivative,
            h,
        ));
        plus.h0_anisotropy_derivatives = None;
        let mut minus = state.clone();
        minus.h0_anisotropy = Some(perturb_matrix(
            state.h0_anisotropy.as_ref().unwrap(),
            &derivative,
            -h,
        ));
        minus.h0_anisotropy_derivatives = None;
        let e_plus = calc.calculate(&molecule, &plus).unwrap().energy.eht_h0;
        let e_minus = calc.calculate(&molecule, &minus).unwrap().energy.eht_h0;
        let fd = (e_plus - e_minus) / (2.0 * h);
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn fourth_order_charge_atom_potential_feeds_mulliken_overlap_response() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let mut state = ElectronicState::neutral(&molecule);
        state.atomic_charges = Some(vec![0.2, -0.1]);
        state.density = Some(Matrix::identity(2));
        state.h0_ao_shell = Some(vec![0, 1]);
        state.charge_shell_charges = Some(vec![0.2, -0.1]);
        state.charge_shell_atoms = Some(vec![0, 1]);
        state.charge_gamma4_shells = Some(vec![1.5, 0.8]);
        let mut overlap_derivatives = vec![Matrix::zeros(2, 2); 6];
        overlap_derivatives[0] = Matrix::from_vec(2, 2, vec![0.4, 0.0, 0.0, 0.0]).unwrap();
        state.overlap_derivatives = Some(overlap_derivatives);

        let result = calc.calculate(&molecule, &state).unwrap();
        let expected_atom0_potential = 1.5_f64 * 0.2_f64.powi(3) / 6.0;
        let expected_gradient = -expected_atom0_potential * 0.4;
        assert!((result.gradient[0][0] - expected_gradient).abs() < 1.0e-12);
    }

    #[test]
    fn d4_charge_potential_does_not_duplicate_mulliken_overlap_response() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let mut state = ElectronicState::neutral(&molecule);
        let mut pair = d4_pair();
        pair.c6 = 0.0;
        pair.c8 = 0.0;
        pair.dc6_dq = [0.3, 0.0];
        pair.dc8_dq = [0.0, 0.0];
        pair.drdamp_dq = [0.0, 0.0];
        pair.dc6_dcn = [0.0, 0.0];
        pair.dc8_dcn = [0.0, 0.0];
        pair.drdamp_dcn = [0.0, 0.0];
        state.dispersion = Some(DispersionSpec::D4SRev(D4SRevBundle {
            two_body_pairs: Some(vec![pair]),
            three_body_triples: Some(Vec::new()),
            ..D4SRevBundle::from_parameters(D4SRevParameters {
                base: d4_params(),
                ..D4SRevParameters::default()
            })
        }));
        state.density = Some(Matrix::identity(2));
        state.h0_ao_shell = Some(vec![0, 1]);
        state.charge_shell_atoms = Some(vec![0, 1]);
        let mut overlap_derivatives = vec![Matrix::zeros(2, 2); 6];
        overlap_derivatives[0] = Matrix::from_vec(2, 2, vec![0.4, 0.0, 0.0, 0.0]).unwrap();
        state.overlap_derivatives = Some(overlap_derivatives);
        let mut charge_derivatives = vec![vec![[0.0; 3]; 2]; 2];
        charge_derivatives[0][0][0] = -0.4;
        state.charge_atom_derivatives = Some(charge_derivatives);

        let result = calc.calculate(&molecule, &state).unwrap();
        let r = d4_distance(&molecule, pair.atom_i, pair.atom_j);
        let pair_energy = crate::formula::d4_two_body_screened_energy(
            r,
            pair.c6,
            pair.c8,
            pair.rdamp,
            D4SRevParameters {
                base: d4_params(),
                ..D4SRevParameters::default()
            },
        );
        let atom0_potential = pair_energy.d_c6 * pair.dc6_dq[0];
        let expected_gradient = -atom0_potential * 0.4;
        assert!((result.gradient[0][0] - expected_gradient).abs() < 1.0e-12);
    }

    #[test]
    fn d4_charge_potential_feeds_atomic_charge_response_gradient() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let mut state = ElectronicState::neutral(&molecule);
        let mut pair = d4_pair();
        pair.c6 = 0.0;
        pair.c8 = 0.0;
        pair.dc6_dq = [0.3, 0.0];
        pair.dc8_dq = [0.0, 0.0];
        pair.drdamp_dq = [0.0, 0.0];
        pair.dc6_dcn = [0.0, 0.0];
        pair.dc8_dcn = [0.0, 0.0];
        pair.drdamp_dcn = [0.0, 0.0];
        state.dispersion = Some(DispersionSpec::D4SRev(D4SRevBundle {
            two_body_pairs: Some(vec![pair]),
            three_body_triples: Some(Vec::new()),
            ..D4SRevBundle::from_parameters(D4SRevParameters {
                base: d4_params(),
                ..D4SRevParameters::default()
            })
        }));
        let mut charge_derivatives = vec![vec![[0.0; 3]; 2]; 2];
        charge_derivatives[0][0][0] = 0.7;
        state.charge_atom_derivatives = Some(charge_derivatives);

        let result = calc.calculate(&molecule, &state).unwrap();
        let r = d4_distance(&molecule, pair.atom_i, pair.atom_j);
        let pair_energy = crate::formula::d4_two_body_screened_energy(
            r,
            pair.c6,
            pair.c8,
            pair.rdamp,
            D4SRevParameters {
                base: d4_params(),
                ..D4SRevParameters::default()
            },
        );
        let atom0_potential = pair_energy.d_c6 * pair.dc6_dq[0];
        let expected_gradient = atom0_potential * 0.7;
        assert!((result.gradient[0][0] - expected_gradient).abs() < 1.0e-12);
    }

    #[test]
    fn ofx_overlap_gradient_falls_back_to_density_overlap_derivatives() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let density = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let lambda = Matrix::from_vec(2, 2, vec![0.8, 0.15, 0.15, 0.7]).unwrap();
        let pdual = crate::formula::symmetric_dual_density(&density, &overlap).unwrap();
        let ds = Matrix::from_vec(2, 2, vec![0.0, 0.03, 0.03, -0.02]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let mut overlap_derivatives = vec![zero.clone(); 6];
        overlap_derivatives[0] = ds;

        let expected_pdual_derivatives = crate::formula::ofx_dual_density_overlap_derivatives(
            &density,
            &overlap,
            &overlap_derivatives,
        )
        .unwrap();
        let expected = crate::formula::onsite_ofx_energy_cartesian_gradient(
            &[1, 1],
            &pdual,
            &lambda,
            2,
            &expected_pdual_derivatives,
            &[],
        )
        .unwrap();

        let mut state = ElectronicState::neutral(&molecule);
        state.density = Some(density);
        state.overlap = Some(overlap);
        state.overlap_derivatives = Some(overlap_derivatives);
        state.ofx_angular_momenta = Some(vec![1, 1]);
        state.ofx_dual_density = Some(pdual);
        state.ofx_lambda = Some(lambda);
        state.ofx_dual_density_derivatives = Some(Vec::new());
        state.ofx_lambda_derivatives = Some(Vec::new());

        let result = calc.calculate(&molecule, &state).unwrap();
        assert!((result.energy.onsite_ofx - expected.energy).abs() < 1.0e-12);
        assert!((result.gradient[0][0] - expected.gradient[0][0]).abs() < 1.0e-12);
    }

    #[test]
    fn optional_electronic_state_terms_are_added_to_breakdown() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let mut state = ElectronicState::neutral(&h2(1.5));
        state.atomic_charges = Some(vec![0.1, -0.1]);
        state.density = Some(Matrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 0.0]).unwrap());
        state.h0_hamiltonian = Some(Matrix::from_vec(2, 2, vec![-0.5, 0.0, 0.0, -0.1]).unwrap());
        state.charge_shell_charges = Some(vec![0.2, -0.1]);
        state.charge_shell_atoms = Some(vec![0, 1]);
        state.charge_first_order_mu = Some(vec![0.7, -0.4]);
        state.charge_first_order_delta_reference = Some(vec![0.05, -0.03]);
        state.charge_first_order_kdis = Some(0.4);
        state.charge_first_order_kx = Some(1.3);
        state.charge_first_order_ks = Some(0.2);
        state.charge_gamma2 = Some(Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 0.8]).unwrap());
        state.charge_gamma3_shell = Some(vec![0.6, -0.5]);
        state.charge_tau3 = Some(Matrix::from_vec(2, 2, vec![0.0, 0.2, 0.2, 0.0]).unwrap());
        state.charge_gamma4_shells = Some(vec![1.2, 0.9]);
        state.acp_projector_overlap = Some(Matrix::from_vec(1, 2, vec![0.2, 0.0]).unwrap());
        state.spin_moments = Some(vec![0.5]);
        state.spin_coupling = Some(vec![0.4]);
        state.mfx_overlap = Some(Matrix::identity(2));
        state.mfx_gamma = Some(Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap());
        state.ofx_angular_momenta = Some(vec![1]);
        state.ofx_dual_density = Some(Matrix::from_vec(1, 1, vec![0.2]).unwrap());
        state.ofx_lambda = Some(Matrix::from_vec(1, 1, vec![0.7]).unwrap());

        let result = calc.calculate(&h2(1.5), &state).unwrap();
        assert!(result.energy.eht_h0 < 0.0);
        assert!(result.energy.first_order_charge.abs() > 0.0);
        assert!(result.energy.second_order_charge > 0.0);
        assert!(result.energy.third_order_charge.abs() > 0.0);
        assert!(result.energy.fourth_order_charge > 0.0);
        assert!(result.energy.acp > 0.0);
        assert!(result.energy.spin > 0.0);
        assert!(result.energy.fock_mfx < 0.0);
        assert!(result.energy.onsite_ofx > 0.0);
    }

    #[test]
    fn charge_second_order_reference_adds_offsite_reference_branch() {
        let calc = GxtbCalculator::with_options(
            synthetic_parameters(),
            CalculationOptions {
                include_increment: false,
                include_repulsion: false,
                ..CalculationOptions::default()
            },
        );
        let molecule = h2(1.5);
        let mut state = ElectronicState::neutral(&molecule);
        let q_shell = vec![0.2, -0.1];
        let shell_atoms = vec![0, 1];
        let q_atom = vec![0.2, -0.1];
        let reference_shell_charge = vec![0.4, -0.25];
        state.charge_shell_charges = Some(q_shell.clone());
        state.charge_shell_atoms = Some(shell_atoms.clone());
        state.atomic_charges = Some(q_atom.clone());
        state.charge_first_order_delta_reference = Some(reference_shell_charge.clone());
        state.charge_second_order_reference_enabled = Some(true);
        let gamma2 = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 0.8]).unwrap();
        state.charge_gamma2 = Some(gamma2.clone());
        let gamma3 = vec![0.6, -0.5];
        state.charge_gamma3_shell = Some(gamma3.clone());
        state.charge_third_order_onsite_enabled = Some(true);
        let tau3 = Matrix::from_vec(2, 2, vec![0.0, 0.2, 0.2, 0.0]).unwrap();
        state.charge_tau3 = Some(tau3.clone());
        let gamma4 = vec![1.2, 0.9];
        state.charge_gamma4_shells = Some(gamma4.clone());

        let second = second_order_charge_energy_potential(&q_shell, &gamma2).unwrap();
        let second_reference = reference_offsite_energy_potential_gradient_with_atoms(
            &q_shell,
            &shell_atoms,
            &reference_shell_charge,
            &gamma2,
            &[],
        )
        .unwrap();
        let third_onsite =
            third_order_onsite_shell_energy_potential(&q_shell, &q_atom, &shell_atoms, &gamma3)
                .unwrap();
        let third_twobody =
            third_order_twobody_energy_potential(&q_shell, &q_atom, &shell_atoms, &gamma3, &tau3)
                .unwrap();
        let fourth = fourth_order_charge_energy_potential(&q_shell, &gamma4).unwrap();

        let result = calc.calculate(&molecule, &state).unwrap();
        assert!(
            (result.energy.second_order_charge - second.energy - second_reference.energy).abs()
                < 1.0e-14
        );
        assert!(
            (result.energy.third_order_charge - third_onsite.energy - third_twobody.energy).abs()
                < 1.0e-14
        );
        assert!((result.energy.fourth_order_charge - fourth.energy).abs() < 1.0e-14);
    }
}

impl ElectronicState {
    /// A borrowed view of the NN shifts this state was converged with, or the
    /// inert one.
    pub fn nn_shift_view(&self) -> crate::nn::ShiftView<'_> {
        match self.nn_shifts.as_deref() {
            Some(shifts) => crate::nn::ShiftView::new(shifts),
            None => crate::nn::ShiftView::none(),
        }
    }
}
