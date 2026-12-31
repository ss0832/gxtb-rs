// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 3 (the q-phased kernel, design §3): the q-phased self-consistent response
//! kernel `K_q[δP]` on the BvK k stack — **Route B**, the phase-folded
//! supercell kernel of a converged BvK state.
//!
//! # What this module is
//!
//! Given the `(k+q, k)` density image `δP_q(k)` of a q-modulated perturbation
//! at every `k` of the SCF's own grid (design §2.2, trap 6), it returns the
//! `(k+q, k)` Fock response `δF_q(k) = K_q[δP_q](k)` — the self-consistent
//! coupling the unified response solver closes with. Every sector of the
//! production Γ kernel (`hessian::cpscf::cpscf_analytic_kernel_apply`) is
//! present: the charge sector (γ2, γ3 two-body/onsite, γ4, the first-order
//! onsite switch, the repulsion charge feedback) and the D4 SCF charge channel,
//! the periodic AES multipole sector, and the unified exchange (MFX/BOCORR
//! direct channel, the OFX λ charge-response channel, and the VSH level-shift
//! channel). Nothing is a silent zero: a sector that is on in the SCF options
//! is on here, and a configuration the stage does not own is a typed refusal.
//!
//! # The pipeline (design §3, followed literally)
//!
//! ```text
//!   δP_q(k) ∀k  →  b(T) = Σ_k e^{−ik·T} δP_q(k)                    [PhasedHomeRow::from_bloch_stack]
//!   δpop_s = Σ_{μ∈s} Σ_T Σ_ν ½[b(T)_{μν} + e^{+iq·T} b(−T)_{νμ}] S(T)_{μν}   [dual_population, the phase sign of the dual population]
//!   δq_s = −δpop_s ;  δv = H̃_q δq ,  H̃_q = Σ_T e^{+iq·T} H(T)              [the phased sector kernel]
//!   δF(T)_{μν} = −½(δv_{s(μ)} + e^{+iq·T} δv_{s(ν)}) S(T)_{μν}              [shell_potential_map, CONV-COLPHASE]
//!   AES: δμ_A, δΘ_A by the same dual form → phased supercell moments →
//!        the production periodic multipole Ewald → column-phased assembly
//!   exchange (§3.1): S-products in Bloch space, S(k+q)·X_q(k)·S(k);
//!        Hadamards / onsite helpers in real space (real weights);
//!        finalize −⅛(stage + e^{+iq·T} stage(−T)ᵀ)
//!   δF_q(k) = Σ_T δF(T) e^{ik·T}                                     [PhasedHomeRow::fold]
//! ```
//!
//! and the solver projects `C(k+q)ᴴ δF_q(k) C(k)` ([`QPairSystem::operator_apply`]).
//!
//! # Route B, and what "phase-folding the supercell machinery" means here
//!
//! The descriptor-space kernels are the production supercell ones. The
//! charge-sector Hessian `H = ∂²E/∂q_s ∂q_t` at the converged charges is
//! EXTRACTED from the production charge + D4 kernels by unit-shell-charge
//! probes ([`RouteBKernel::build`] — the production kernels are shell-potential
//! maps of linear functionals of `δq`, so `nshell` probes recover the matrix
//! exactly, and a self-check against the production kernel on a random
//! density is a typed error if it does not), then phase-folded to `H̃_q`. The
//! AES descriptor map is the production periodic multipole Ewald applied to
//! the phased supercell moment vector (real-linear, so real and imaginary
//! parts separately — legitimate at the SUPERCELL level; the phase sits in
//! the row cell of the moment vector). The exchange kernel matrices (`g_shell`
//! softmin blend, BOCORR `k_atom`, the dynamic OFX `λ(q)` and `RI`) are the
//! production `unified_exchange_kernel_inputs` at the converged charges, read
//! as home-row blocks; the intricate onsite rules (cross-`l` transpose,
//! same-shell RI antisymmetry, symv diagonal, DIAG probe scales) are the
//! production helpers themselves, called on the home-cell block.
//!
//! Route B is exact at COMMENSURATE q (an incommensurate q is a typed
//! refusal: `k+q` off the grid needs its own Bloch solve — Route A, stage
//! Incommensurate q) and is the bootstrap the decisive `D(q)` cross gate rests on.
//!
//! # The gates (design §3, all four; tests at the bottom)
//!
//! - (i) at `q = 0`, [`RouteBKernel::apply_home_row`] equals the production
//!   `cpscf_analytic_kernel_apply` on the supercell to `1e-12`;
//! - (ii) the **phase-twist supercell identity** at `q = ¼` on `[4,1,1]`:
//!   applying the real supercell kernel to the real and imaginary parts of the
//!   MODULATED supercell density separately and recombining — legitimate only
//!   at the supercell level, where the phase is already in the matrix —
//!   reproduces `K_q` to `1e-9`;
//! - (iii) self-adjointness of `D + K̃_q` in the signed-occupation metric
//!   ([`QPairSystem::conformance`]);
//! - (iv) real-linearity `K_q[iX] = i K_q[X]`;
//!
//! plus the inverse-transform identity on the phased block type at a complex
//! q (`phased.rs`). Every gate asserts its own non-vacuity (imaginary content,
//! active sectors) and nothing is symmetrized or Hermitized.
//!
//! # The domain of `K_q` (trap 1 and the q-symmetric sector)
//!
//! The response of a Hermitian perturbation to a q-modulated probe lives in
//! the sector where the supercell density image is complex SYMMETRIC,
//! `b(−T)ᵀ = e^{−iq·T} b(T)`: the solution `U` of `(D + K̃)U = R` satisfies
//! `U_nm(−k−q) = −U_mn(k)` (the antiresonant block at `−k−q` mirrors the
//! resonant one at `k`), the right-hand side is the opposite parity, and
//! `D`, the Jacobi preconditioner and `K̃` all swap the two parities, so the
//! conjugate-gradient iterates stay in the physical sector to round-off. The
//! production kernels are defined on symmetric densities, so `K_q` measures
//! the q-symmetry defect of its input and REFUSES an input outside the sector
//! (design §2.2/§15: no perturbation of this framework produces an
//! anti-Hermitian `q ≠ 0` response). The gates therefore probe with
//! `X = D⁻¹ Ψ(W)` for a synthetic complex-symmetric q-modulated `W`
//! ([`QPairSystem::synthetic_symmetric_amplitude`]) — the first conjugate-
//! gradient direction of a Hermitian perturbation.
//!
//! # Deferrals (typed)
//!
//! Incommensurate q / Route A (incommensurate q), the metallic
//! occupation response (`kT > 0`, fractional filling), the ALPB kernel under
//! PBC (the generic solvation value paths), and the per-q solve / `D(q)` assembly (the periodic open-shell response) which consume this
//! kernel. The unified solver's `delta_density` / `operator_apply` still gate
//! `KCoupling::Bloch { q }` behind a q-phased kernel refusal; this module carries the
//! `(k+q, k)` density image and operator application ([`QPairSystem`]) the
//! per-q solve will use.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::formula::fock::{
    atom_hadamard_add, onsite_fx_hadamard_add, onsite_fx_hadamard_lambda_adjoint_add,
    onsite_fx_symv, onsite_fx_symv_lambda_adjoint_add, onsite_ri_hadamard_add,
    onsite_ri_hadamard_adjoint_add,
};
use crate::formula::multipole::{
    AesAtomicMultipolePotential, AesAtomicMultipoles, MultipoleDamping,
    aes_atomic_multipole_energy_potential_periodic,
};
use crate::hessian::cpscf::cpscf_analytic_charge_sector_kernel;
use crate::hessian::cpscf_kernel_misc::PreparedD4Charge;
#[cfg(test)]
use crate::hessian::cpscf_kernel_misc::d4_scf_charge_kernel_analytic;
use crate::integrals::{
    AES_QUAD_ROWCOL, GeneratedScfOptions, GeneratedScfState, dynamic_ofx_lambda_response_potential,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::Lattice;
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::{KCoupling, OperatorParity};
use crate::response::scalar::ResponseScalar;
use crate::response::solver::{
    AmpBlock, Amplitude, BandBlock, ConformanceReport, Density, FermiDiracSmearing, KPair,
    ResponseSystem, SignedOccupationMetric, SolverPolicy, SpinLayout,
};
use crate::scf::{add_shell_potential_to_ao, mulliken_shell_charges};

use super::ground_state::{BlochGroundState, ReferenceChannel};
use super::phased::{PhasedHomeRow, PhasedLayout, Torus};

/// Largest relative q-symmetry defect `max|b − q_partner(b)| / max|b|` of a
/// density image [`RouteBKernel::apply`] accepts. The physical sector is exact
/// (the defect of the gate probes measures `~1e-14`, round-off of the Bloch
/// solves); a violation means the caller left the Hermitian-perturbation
/// sector, where the production kernels are not defined.
pub const Q_SYMMETRY_TOLERANCE: f64 = 1.0e-8;

/// Round-off (relative to the perturbation behind a density image) that its
/// q-symmetry defect may show, however small the image has become.
const Q_SYMMETRY_NOISE: f64 = 1.0e-14;

/// Largest relative deviation the probe-extracted charge Hessian may show
/// against the production charge + D4 kernel on a random symmetric supercell
/// density (the construction self-check; the same linear algebra, so
/// round-off).
pub const CHARGE_HESSIAN_SELF_CHECK_TOLERANCE: f64 = 1.0e-10;

/// Largest relative violation of the block-circulant (translation-covariance)
/// symmetry the supercell kernel matrices may show, read against their own
/// scale. A converged BvK state satisfies it to the SCF's convergence (the
/// converged charges enter the γ3/γ4/switch/D4 curvatures); a state that is
/// not a clean replication fails it by O(1).
pub const KERNEL_COVARIANCE_TOLERANCE: f64 = 1.0e-7;

/// The AO-map sign of the g-xTB charge convention (`add_shell_potential_to_ao`):
/// `F_{μν} += −½ (v_{s(μ)} + v_{s(ν)}) S_{μν}`. The probe-extracted charge
/// Hessian is defined RELATIVE to this map, so a sector that maps with the
/// population sign (`+1`) is absorbed with its sign flipped — the assembly
/// always applies this one sign.
pub const CHARGE_MAP_SIGN: f64 = -1.0;

/// Which sectors a built kernel carries (for non-vacuity assertions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectorSummary {
    /// The charge sector (γ2/γ3/γ4/switch/repulsion) — always on.
    pub charge: bool,
    /// The D4 SCF charge channel folded into the charge Hessian.
    pub d4: bool,
    /// The periodic AES multipole sector.
    pub aes: bool,
    /// The MFX/BOCORR/OFX/RI direct exchange channel.
    pub exchange_direct: bool,
    /// The OFX λ charge-response channel.
    pub exchange_lambda: bool,
    /// The OFX level-shift (VSH) channel.
    pub exchange_vsh: bool,
    /// The spin-polarization channel of an open shell.
    pub spin: bool,
}

// ---------------------------------------------------------------------------
// Sector data
// ---------------------------------------------------------------------------

/// `H̃_q = Σ_T e^{+iq·T} H(T)` of the charge sector, on the home-cell shells.
pub(super) struct ChargeSector {
    h_re: Matrix,
    h_im: Matrix,
}

/// One supercell AES shell pair with its left shell in the home cell.
struct AesPair {
    left_atom: usize,
    left_offset: usize,
    left_count: usize,
    right_cell: usize,
    right_atom: usize,
    right_offset: usize,
    right_count: usize,
    same_shell: bool,
    same_atom: bool,
    left_gauge: Vec<Matrix>,
    right_gauge: Option<Vec<Matrix>>,
}

struct AesSector {
    pairs: Vec<AesPair>,
    positions: Vec<[f64; 3]>,
    cell: Lattice,
    damping: MultipoleDamping,
    radii: Vec<f64>,
    pair_radii: Vec<f64>,
    dipole_kernel_scale: Vec<f64>,
    /// `Some` only under `DIAG_AES_MOMENT_DIPSCALE` (production mirror).
    moment_dipole_scales: Option<Vec<f64>>,
    /// Per home atom: 1 unless `DIAG_AES_FOCK_DIPSCALE` (production mirror).
    fock_dipole_scale: Vec<f64>,
    population_sign: bool,
    nat_super: usize,
}

/// Home-atom AES moments of a phased density (complex).
struct AesMoments {
    charges: Vec<c64>,
    dipoles: Vec<[c64; 3]>,
    quadrupoles: Vec<[[c64; 3]; 3]>,
}

/// Home-atom AES potentials of phased moments (complex).
struct AesPotentials {
    charge: Vec<c64>,
    dipole: Vec<[c64; 3]>,
    quadrupole: Vec<[[c64; 3]; 3]>,
}

/// The onsite exchange coefficients `(λ, RI)` — real for the base kernel,
/// complex for the OFX λ response `δλ(δq)`.
struct OnsiteCoefficients {
    lambda_re: Matrix,
    lambda_im: Matrix,
    ri_re: Vec<f64>,
    ri_im: Vec<f64>,
    complex: bool,
}

/// The Γ (converged, unmodulated) exchange buffers the λ and VSH channels
/// contract against — home-cell `(0,0)` blocks and their diagonals.
struct GammaExchange {
    p: Matrix,
    t1: Matrix,
    k1: Matrix,
    p2_adj: Matrix,
    kbase_adj: Matrix,
    p3_adj: Matrix,
}

struct ExchangeSector {
    g: Vec<Matrix>,
    k_atom: Vec<Matrix>,
    base: OnsiteCoefficients,
    atom_scale: f64,
    base_lambda: Matrix,
    kq: Vec<f64>,
    angular: Vec<usize>,
    lambda_channel: bool,
    vsh: bool,
    /// One set of buffers at `P` for a closed shell; one per spin at `2 P_σ`
    /// for an open shell, where the exchange of channel `σ` is that of the
    /// closed-shell functional at twice its density.
    gamma: Vec<GammaExchange>,
}

// ---------------------------------------------------------------------------
// The kernel
// ---------------------------------------------------------------------------

/// The Route B q-phased kernel of one converged BvK state at one
/// commensurate `q`: closed shell, or collinear open shell with the two spin
/// channels coupled ([`Self::apply_spin_home_rows`]).
pub struct RouteBKernel {
    layout: PhasedLayout,
    nshell: usize,
    nat: usize,
    ao_shell: Vec<usize>,
    ao_atom: Vec<usize>,
    shell_atoms: Vec<usize>,
    overlap: Vec<Matrix>,
    kpoints: Vec<[f64; 3]>,
    weight: f64,
    s_k: Vec<Mat<c64>>,
    s_kq: Vec<Mat<c64>>,
    charge: ChargeSector,
    aes: Option<AesSector>,
    exchange: Option<ExchangeSector>,
    /// Whether the reference is a collinear open shell.
    spin_resolved: bool,
    /// The spin-polarization coupling `W_q(s,t) = Σ_T e^{+iq·T} W(T)`, which
    /// acts on the shell magnetizations.
    spin: Option<ChargeSector>,
    summary: SectorSummary,
    covariance_defect: f64,
    self_check_defect: f64,
}

impl std::fmt::Debug for RouteBKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouteBKernel")
            .field("q_fractional", &self.layout.q_fractional())
            .field("cells", &self.layout.cells())
            .field("nao", &self.layout.nao())
            .field("nshell", &self.nshell)
            .field("nat", &self.nat)
            .field("sectors", &self.summary)
            .field("covariance_defect", &self.covariance_defect)
            .field("self_check_defect", &self.self_check_defect)
            .finish_non_exhaustive()
    }
}

impl RouteBKernel {
    /// Build the kernel of the converged supercell state
    /// `generated` (the SCF ran on `molecule`, the BvK replication
    /// `replication` of a primitive cell) at fractional `q_fractional`
    /// (primitive reciprocal units), on the stage-1 Bloch ground state
    /// `ground` of the same state (either spin channel of an open shell: only
    /// its grid and overlap are read).
    ///
    /// Refuses, with a typed error: a smeared
    /// filling (the occupation response), an ALPB-solvated potential (the generic solvation value paths),
    /// an incommensurate `q` (Route A, incommensurate q), and a supercell whose AO layout
    /// is not the cell-major replication the phases assume.
    pub fn build(
        generated: &mut GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
        options: &GeneratedScfOptions,
        ground: &BlochGroundState,
        q_fractional: [f64; 3],
    ) -> Result<Self> {
        let spin_resolved = generated.electronic_state.alpha_density.is_some();
        // metallic DFPT (theory §17.6) WITHDREW the finite-temperature refusal that
        // stood here, and it is worth recording why it could be withdrawn
        // without touching one line of this kernel. `K_q` is the second
        // derivative of the energy functional with respect to the DENSITY; it
        // knows nothing about how that density was filled. The occupation
        // response enters as the extra `Σ_k w_k C diag(δf) Cᴴ` term INSIDE
        // `δP` (17.17), i.e. through this kernel's argument, never through its
        // coefficients. What was missing in the periodic open-shell response/incommensurate q was the caller — the `δρ`
        // loop and the `δf` legs of `P^b`/`W^b` — and that is what metallic DFPT built.
        //
        // The refusal that stays is the state's, not the kernel's: an
        // integer-filled `BlochGroundState` at `kt > 0` would be inconsistent
        // with its own SCF, and `BlochGroundState::with_electronic_temperature`
        // is what a metallic caller must have installed. That is checked where
        // the filling lives (`QPairSystem::build` → `BandBlock::smeared`), with
        // the worst occupation deviation named, rather than re-derived here
        // from an option flag.
        if options.resolved_electronic_kt() > 0.0 && ground.smearing().is_none() {
            return Err(GxtbError::InvalidInput(format!(
                "the SCF ran at a finite electronic temperature (kt = {:.6e} Eh) but the Bloch \
                 ground state carries the INTEGER (aufbau) filling. The q-phased response of a \
                 smeared state needs the occupation response of theory §17, which is built from \
                 the state's own Fermi–Dirac filling: install it with \
                 `BlochGroundState::with_electronic_temperature(kt)` before building the kernel, \
                 or run the SCF cold",
                options.resolved_electronic_kt()
            )));
        }
        generated
            .scc_potential
            .refuse_density_head("the finite-q response kernel")?;
        if options.solvation.is_some() || generated.scc_potential.solvation_state().is_some() {
            return Err(GxtbError::NotImplemented {
                feature: "the ALPB solvation kernel inside the q-phased response kernel under \
                          PBC"
                .to_string(),
                stage: "the generic solvation value paths (design §11b)".to_string(),
            });
        }
        if ground.replication != replication {
            return Err(GxtbError::InvalidInput(format!(
                "the Bloch ground state was built on replication {:?}, the kernel is asked for \
                 {replication:?}",
                ground.replication
            )));
        }
        let torus = Torus::new(replication)?;
        let cells = torus.cells();
        let nao = ground.nao_primitive;
        let potential_nao = generated.scc_potential.overlap.nrows();
        if potential_nao != nao * cells {
            return Err(GxtbError::DimensionMismatch {
                context: "q-phased kernel: supercell AO count".to_string(),
                expected: format!("{} ({nao} per cell x {cells})", nao * cells),
                actual: format!("{potential_nao}"),
            });
        }
        let nat_super = molecule.len();
        if generated.scc_potential.molecule.len() != nat_super || !nat_super.is_multiple_of(cells) {
            return Err(GxtbError::InvalidInput(format!(
                "the supercell carries {nat_super} atoms, the potential {}; {cells} cells \
                 need an integral multiple",
                generated.scc_potential.molecule.len()
            )));
        }
        let nat = nat_super / cells;
        let nshell_super = generated.scc_potential.shell_atoms.len();
        if !nshell_super.is_multiple_of(cells) {
            return Err(GxtbError::InvalidInput(format!(
                "{nshell_super} supercell shells do not divide over {cells} cells"
            )));
        }
        let nshell = nshell_super / cells;
        let ao_shell_super = generated.scc_potential.ao_shell.clone();
        let shell_atoms_super = generated.scc_potential.shell_atoms.clone();
        // Cell-major layout: the phases are assigned by cell index, so a
        // permuted supercell would silently attach them to the wrong AOs.
        for cell in 0..cells {
            for mu in 0..nao {
                if ao_shell_super[cell * nao + mu] != cell * nshell + ao_shell_super[mu] {
                    return Err(GxtbError::InvalidInput(format!(
                        "the supercell AO→shell map is not cell-major at AO {} (cell {cell})",
                        cell * nao + mu
                    )));
                }
            }
            for shell in 0..nshell {
                if shell_atoms_super[cell * nshell + shell] != cell * nat + shell_atoms_super[shell]
                {
                    return Err(GxtbError::InvalidInput(format!(
                        "the supercell shell→atom map is not cell-major at shell {} (cell \
                         {cell})",
                        cell * nshell + shell
                    )));
                }
            }
        }
        let ao_shell: Vec<usize> = ao_shell_super[..nao].to_vec();
        let shell_atoms: Vec<usize> = shell_atoms_super[..nshell].to_vec();
        let ao_atom: Vec<usize> = ao_shell.iter().map(|&s| shell_atoms[s]).collect();

        // Commensurability and the k grid (the SCF's own grid, trap 6).
        let kpoints: Vec<[f64; 3]> = ground
            .kpoints()
            .iter()
            .map(|&k| ground.cartesian_q(k))
            .collect();
        if kpoints.len() != cells {
            return Err(GxtbError::InvalidInput(format!(
                "the q-phased kernel needs the full BvK grid ({cells} points), got {}",
                kpoints.len()
            )));
        }
        for index in 0..cells {
            ground.k_plus_q_index(index, q_fractional)?;
        }
        let q_cartesian = ground.cartesian_q(q_fractional);
        let layout = PhasedLayout::new(
            torus,
            ground.translations().to_vec(),
            q_fractional,
            q_cartesian,
            nao,
        )?;
        let overlap = ground.overlap_blocks().to_vec();
        let weight = ground.kpoint_weight();
        let mut s_k = Vec::with_capacity(cells);
        let mut s_kq = Vec::with_capacity(cells);
        for &k in &kpoints {
            s_k.push(bloch_matrix(&overlap, layout.translations(), k)?);
            let shifted = [
                k[0] + q_cartesian[0],
                k[1] + q_cartesian[1],
                k[2] + q_cartesian[2],
            ];
            s_kq.push(bloch_matrix(&overlap, layout.translations(), shifted)?);
        }

        // AES needs the (lazily built) moment-integral cache: do the one
        // mutable step first.
        let aes_active = options.include_aes
            && generated.scc_potential.aes_enabled
            && generated.scc_potential.aes_multipole_parameters.is_some();
        if aes_active {
            generated.scc_potential.ensure_aes_moment_block_cache()?;
        }
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let density_super = state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the q-phased kernel needs the converged density".to_string())
        })?;

        let (charge, self_check_defect, mut covariance_defect, d4_active) =
            ChargeSector::build(state, potential, options, &layout)?;

        // ----- AES sector.
        let aes = if aes_active {
            Some(AesSector::build(
                potential, molecule, &layout, nat, nshell, nao,
            )?)
        } else {
            None
        };

        // ----- exchange sector (the production kernel adds it under OFX only).
        let exchange = if options.include_ofx {
            let doubled = match (&state.alpha_density, &state.beta_density) {
                (Some(alpha), Some(beta)) => vec![alpha.scaled(2.0), beta.scaled(2.0)],
                _ => Vec::new(),
            };
            let channels: Vec<&Matrix> = if doubled.is_empty() {
                vec![density_super]
            } else {
                doubled.iter().collect()
            };
            let (sector, defect) = ExchangeSector::build(
                potential, density_super, &channels, &layout, torus, nshell, nat, nao,
            )?;
            covariance_defect = covariance_defect.max(defect);
            Some(sector)
        } else {
            None
        };

        // ----- spin polarization (an open shell only).
        let spin = match potential.spin_coupling.as_ref().filter(|_| spin_resolved) {
            Some(coupling) => {
                let raw = Matrix::from_vec(nshell_super, nshell_super, coupling.clone())?;
                let mut coupling = raw.scaled(0.5);
                coupling.add_scaled_assign(&raw.transpose(), 0.5)?;
                covariance_defect = covariance_defect.max(block_circulant_defect(
                    &coupling, torus, nshell, "the spin-polarization coupling",
                )?);
                Some(ChargeSector::fold(&coupling, &layout, nshell)?)
            }
            None => None,
        };

        let summary = SectorSummary {
            charge: true,
            d4: d4_active,
            aes: aes.is_some(),
            exchange_direct: exchange.is_some(),
            exchange_lambda: exchange.as_ref().is_some_and(|x| x.lambda_channel),
            exchange_vsh: exchange.as_ref().is_some_and(|x| x.vsh),
            spin: spin.is_some(),
        };
        Ok(Self {
            layout,
            nshell,
            nat,
            ao_shell,
            ao_atom,
            shell_atoms,
            overlap,
            kpoints,
            weight,
            s_k,
            s_kq,
            charge,
            aes,
            exchange,
            spin_resolved,
            spin,
            summary,
            covariance_defect,
            self_check_defect,
        })
    }

    /// The phased layout (torus, translations, `q`).
    /// Primitive shells (the length of a shell-potential vector).
    pub fn nshell(&self) -> usize {
        self.nshell
    }

    /// The q-phased CHARGE-SECTOR potential `δv_s = Σ_t H_q(s,t) δq_t` the
    /// model's shell charges feel from a q-modulated shell-charge vector —
    /// the same object the kernel maps onto the AOs inside [`Self::apply`],
    /// exposed for the finite-`q` dielectric function (`dfpt::field_q`),
    /// whose macroscopic head is THIS interaction and not the bare
    /// `4π/|q|²`.
    pub fn charge_potential(&self, dq: &[c64]) -> Result<Vec<c64>> {
        if dq.len() != self.nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "q-phased charge potential".to_string(),
                expected: format!("{} shells", self.nshell),
                actual: format!("{}", dq.len()),
            });
        }
        Ok(self.charge.potential(dq))
    }

    /// The home-row AO → primitive-shell map.
    pub fn ao_shell(&self) -> &[usize] {
        &self.ao_shell
    }

    pub fn layout(&self) -> &PhasedLayout {
        &self.layout
    }
    /// Cartesian k grid, cell-major (the SCF's grid).
    pub fn kpoints(&self) -> &[[f64; 3]] {
        &self.kpoints
    }
    /// Home-row overlap blocks `S(T)`.
    pub fn overlap_blocks(&self) -> &[Matrix] {
        &self.overlap
    }
    /// Which sectors are active.
    pub fn summary(&self) -> SectorSummary {
        self.summary
    }
    /// Measured block-circulant defect of the supercell kernel matrices.
    pub fn covariance_defect(&self) -> f64 {
        self.covariance_defect
    }
    /// Measured deviation of the probe-extracted charge Hessian from the
    /// production charge kernel on a random density.
    pub fn self_check_defect(&self) -> f64 {
        self.self_check_defect
    }

    /// Whether the kernel couples two spin channels.
    pub fn spin_resolved(&self) -> bool {
        self.spin_resolved
    }

    /// `K_q` on the solver's k stack: `density` holds one `(k+q, k)` block per
    /// grid point WITH the Brillouin-zone weight inside (the convention of
    /// `response::solver::delta_density` / [`QPairSystem::delta_density`]);
    /// the result holds the unweighted `δF_q(k)`. An open shell stacks the
    /// alpha grid and then the beta grid, in and out.
    pub fn apply(&self, density: &Density<c64>) -> Result<Density<c64>> {
        self.apply_from(density, 0.0)
    }

    /// [`Self::apply`] on a density image derived from a perturbation of
    /// magnitude `reference`. The symmetry defect of the input is round-off of
    /// that magnitude ([`Q_SYMMETRY_NOISE`]), which stays where it is while the
    /// residuals of a converging solve shrink towards it.
    pub(super) fn apply_from(&self, density: &Density<c64>, reference: f64) -> Result<Density<c64>> {
        if density.spin.len() != 1 {
            return Err(GxtbError::InvalidInput(format!(
                "the q-phased kernel takes one k stack, not {} (an open shell stacks its two \
                 channels along k)",
                density.spin.len()
            )));
        }
        let blocks = density.k_blocks(0)?;
        if self.spin_resolved {
            let grid = self.kpoints.len();
            if blocks.len() != 2 * grid {
                return Err(GxtbError::DimensionMismatch {
                    context: "open-shell q-phased kernel input".to_string(),
                    expected: format!("{} blocks (alpha grid, beta grid)", 2 * grid),
                    actual: format!("{}", blocks.len()),
                });
            }
            let row = |part: &[Mat<c64>]| {
                PhasedHomeRow::from_bloch_stack(&self.layout, part, &self.kpoints)
            };
            let image =
                self.spin_image(&row(&blocks[..grid])?, &row(&blocks[grid..])?, reference)?;
            let out: Vec<Mat<c64>> = image
                .iter()
                .flat_map(|channel| self.kpoints.iter().map(|&k| channel.fold(k)))
                .collect();
            return Ok(Density::k_stacked(out));
        }
        let b = PhasedHomeRow::from_bloch_stack(&self.layout, blocks, &self.kpoints)?;
        let image = self.total_image(&b, reference)?;
        let out: Vec<Mat<c64>> = self.kpoints.iter().map(|&k| image.fold(k)).collect();
        Ok(Density::k_stacked(out))
    }

    /// `K_q` in real space: home-row density blocks `b(T)` in, home-row Fock
    /// response `δF(T)` out. Refuses an input outside the q-symmetric sector
    /// (module docs).
    pub fn apply_home_row(&self, b: &PhasedHomeRow) -> Result<PhasedHomeRow> {
        self.total_image(b, 0.0)
    }

    fn total_image(&self, b: &PhasedHomeRow, reference: f64) -> Result<PhasedHomeRow> {
        if self.spin_resolved {
            return Err(GxtbError::InvalidInput(
                "this q-phased kernel belongs to an open shell: it takes both spin densities"
                    .to_string(),
            ));
        }
        self.check_input(b, b.q_symmetry_defect().1, reference)?;

        // Mulliken shell-charge descriptor: δq = −δpop.
        let population = b.dual_population(&self.overlap, &self.ao_shell, self.nshell)?;
        let dq: Vec<c64> = population.iter().map(|p| -*p).collect();

        let mut total = self
            .charge
            .apply(&self.layout, &self.overlap, &self.ao_shell, &dq)?;
        if let Some(aes) = &self.aes {
            let image = self.apply_aes(aes, b, &dq)?;
            total.add_scaled_assign(&image, c64::new(1.0, 0.0))?;
        }
        if let Some(exchange) = &self.exchange {
            let image = self.apply_exchange(exchange, b, &dq)?;
            total.add_scaled_assign(&image, c64::new(1.0, 0.0))?;
        }
        if total.has_non_finite() {
            return Err(GxtbError::InvalidInput(
                "the q-phased kernel produced a non-finite Fock response".to_string(),
            ));
        }
        Ok(total)
    }

    /// `K_q` of an open shell in real space: `(δP_α, δP_β)` in,
    /// `(δF_α, δF_β)` out. The charge, multipole and D4 channels act on the
    /// sum; the spin polarization `±W_q δm` on the shell magnetizations of the
    /// difference; the exchange of channel `σ` on `2 δP_σ` at the buffers of
    /// `2 P_σ`, with a level-shift potential that both channels share.
    pub fn apply_spin_home_rows(
        &self,
        alpha: &PhasedHomeRow,
        beta: &PhasedHomeRow,
    ) -> Result<[PhasedHomeRow; 2]> {
        self.spin_image(alpha, beta, 0.0)
    }

    fn spin_image(
        &self,
        alpha: &PhasedHomeRow,
        beta: &PhasedHomeRow,
        reference: f64,
    ) -> Result<[PhasedHomeRow; 2]> {
        if !self.spin_resolved {
            return Err(GxtbError::InvalidInput(
                "this q-phased kernel belongs to a closed shell: it takes the total density"
                    .to_string(),
            ));
        }
        let one = c64::new(1.0, 0.0);
        let mut total = alpha.clone();
        total.add_scaled_assign(beta, one)?;
        let mut difference = alpha.clone();
        difference.add_scaled_assign(beta, -one)?;
        // The symmetry test is relative, and a channel (or the sum) can vanish
        // by symmetry: all are measured against the larger channel.
        let scale = alpha.q_symmetry_defect().1.max(beta.q_symmetry_defect().1);
        for b in [alpha, beta, &total] {
            self.check_input(b, scale, reference)?;
        }
        let shell_response = |b: &PhasedHomeRow| {
            b.dual_population(&self.overlap, &self.ao_shell, self.nshell)
        };
        let dq: Vec<c64> = shell_response(&total)?.iter().map(|p| -*p).collect();
        let mut common =
            self.charge
                .apply(&self.layout, &self.overlap, &self.ao_shell, &dq)?;
        if let Some(aes) = &self.aes {
            common.add_scaled_assign(&self.apply_aes(aes, &total, &dq)?, one)?;
        }
        let mut image = [common.clone(), common];
        if let Some(spin) = &self.spin {
            let potential = spin.potential(&shell_response(&difference)?);
            // The population sign of the map (`+1`), unlike the charge sector.
            let map = PhasedHomeRow::shell_potential_map(
                &self.layout, &self.overlap, &self.ao_shell, &potential, 1.0,
            )?;
            image[0].add_scaled_assign(&map, one)?;
            image[1].add_scaled_assign(&map, -one)?;
        }
        if let Some(exchange) = &self.exchange {
            for (channel, b) in [alpha, beta].into_iter().enumerate() {
                let mut doubled = b.clone();
                doubled.scale_assign(c64::new(2.0, 0.0));
                let [direct, lambda, vsh] =
                    self.exchange_channels(exchange, &exchange.gamma[channel], &doubled, &dq)?;
                image[channel].add_scaled_assign(&direct, one)?;
                image[channel].add_scaled_assign(&lambda, one)?;
                for target in &mut image {
                    target.add_scaled_assign(&vsh, c64::new(0.5, 0.0))?;
                }
            }
        }
        if image.iter().any(PhasedHomeRow::has_non_finite) {
            return Err(GxtbError::InvalidInput(
                "the open-shell q-phased kernel produced a non-finite Fock response".to_string(),
            ));
        }
        Ok(image)
    }

    /// Refuse a density image outside the domain of the kernel, its symmetry
    /// defect measured against `scale` and the round-off of `reference`.
    fn check_input(&self, b: &PhasedHomeRow, scale: f64, reference: f64) -> Result<()> {
        if b.cells() != self.layout.cells() || b.nao() != self.layout.nao() {
            return Err(GxtbError::DimensionMismatch {
                context: "q-phased kernel input".to_string(),
                expected: format!("{} blocks of {}", self.layout.cells(), self.layout.nao()),
                actual: format!("{} blocks of {}", b.cells(), b.nao()),
            });
        }
        if b.layout().q_cartesian() != self.layout.q_cartesian() {
            return Err(GxtbError::InvalidInput(format!(
                "the density image carries q = {:?}, the kernel q = {:?}",
                b.layout().q_fractional(),
                self.layout.q_fractional()
            )));
        }
        if b.has_non_finite() {
            return Err(GxtbError::InvalidInput(
                "non-finite density image handed to the q-phased kernel".to_string(),
            ));
        }
        let (defect, _) = b.q_symmetry_defect();
        let relative = defect / scale.max(f64::MIN_POSITIVE);
        if !(relative <= Q_SYMMETRY_TOLERANCE || defect <= Q_SYMMETRY_NOISE * reference) {
            return Err(GxtbError::InvalidInput(format!(
                "the density image is not q-symmetric (relative defect {relative:.3e}, scale \
                 {scale:.3e}): the q-phased kernel is defined on the Hermitian-perturbation \
                 sector b(−T)ᵀ = e^{{−iq·T}} b(T), and no perturbation of this framework \
                 produces an anti-Hermitian q ≠ 0 response (design §2.2/§15)"
            )));
        }
        Ok(())
    }

    // ----- Bloch-space products (design §3.1) -------------------------------

    /// `Y(T)` with `Y_q(k) = f(k, X_q(k))` for every grid k.
    fn bloch_map(
        &self,
        x: &PhasedHomeRow,
        f: impl Fn(usize, &Mat<c64>) -> Result<Mat<c64>>,
    ) -> Result<PhasedHomeRow> {
        let mut stack = Vec::with_capacity(self.kpoints.len());
        for (index, &k) in self.kpoints.iter().enumerate() {
            let xk = x.fold(k);
            let mut yk = f(index, &xk)?;
            for i in 0..yk.nrows() {
                for j in 0..yk.ncols() {
                    yk[(i, j)] *= self.weight;
                }
            }
            stack.push(yk);
        }
        PhasedHomeRow::from_bloch_stack(&self.layout, &stack, &self.kpoints)
    }

    /// `(S·X)_q(k) = S(k+q) X_q(k)`.
    fn left_overlap(&self, x: &PhasedHomeRow) -> Result<PhasedHomeRow> {
        self.bloch_map(x, |index, xk| complex_mul(&self.s_kq[index], xk))
    }

    /// `(X·S)_q(k) = X_q(k) S(k)`.
    fn right_overlap(&self, x: &PhasedHomeRow) -> Result<PhasedHomeRow> {
        self.bloch_map(x, |index, xk| complex_mul(xk, &self.s_k[index]))
    }

    // ----- AES ------------------------------------------------------------

    fn apply_aes(&self, aes: &AesSector, b: &PhasedHomeRow, dq: &[c64]) -> Result<PhasedHomeRow> {
        let moments = self.aes_moments(aes, b, dq);
        let potentials = self.aes_potentials(aes, &moments)?;
        self.aes_fock(aes, &potentials)
    }

    /// Linearized home-cell moments `δq_A, δμ_A, δΘ_A` of the phased density
    /// (the dual form, the phase sign of the dual population): every supercell shell pair with its left shell in
    /// the home cell, the left gauge into the home atom, the right gauge into
    /// the right atom when that is a home atom too (an image atom's moment
    /// is the home one times its cell phase).
    fn aes_moments(&self, aes: &AesSector, b: &PhasedHomeRow, dq: &[c64]) -> AesMoments {
        let nat = self.nat;
        let zero = c64::new(0.0, 0.0);
        let partner = b.q_partner();
        let mut dq_atom = vec![zero; nat];
        for (shell, &atom) in self.shell_atoms.iter().enumerate() {
            dq_atom[atom] += dq[shell];
        }
        let mut dipoles = vec![[zero; 3]; nat];
        let mut second = vec![[[zero; 3]; 3]; nat];
        for pair in &aes.pairs {
            let contract = |block: &Matrix| -> c64 {
                let mut value = zero;
                for r in 0..pair.left_count {
                    let mu = pair.left_offset + r;
                    for c in 0..pair.right_count {
                        let nu = pair.right_offset + c;
                        let mut weight = b.get(pair.right_cell, mu, nu);
                        if !pair.same_shell {
                            weight += partner.get(pair.right_cell, mu, nu);
                        }
                        value += weight * block[(r, c)];
                    }
                }
                value
            };
            let mut accumulate = |target: usize, blocks: &[Matrix], partition: f64| {
                let signed = -partition;
                for axis in 0..3 {
                    dipoles[target][axis] += contract(&blocks[axis]) * signed;
                }
                for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                    let value = contract(&blocks[3 + k]) * signed;
                    second[target][row][col] += value;
                    if row != col {
                        second[target][col][row] += value;
                    }
                }
            };
            if pair.same_atom {
                accumulate(pair.left_atom, &pair.left_gauge, 1.0);
            } else {
                accumulate(pair.left_atom, &pair.left_gauge, 0.5);
                if pair.right_cell == 0
                    && let Some(right_gauge) = &pair.right_gauge
                {
                    accumulate(pair.right_atom, right_gauge, 0.5);
                }
            }
        }
        let mut quadrupoles = vec![[[zero; 3]; 3]; nat];
        for atom in 0..nat {
            let trace = second[atom][0][0] + second[atom][1][1] + second[atom][2][2];
            for row in 0..3 {
                for col in 0..3 {
                    quadrupoles[atom][row][col] = second[atom][row][col] * 1.5;
                    if row == col {
                        quadrupoles[atom][row][col] -= trace * 0.5;
                    }
                }
            }
            if let Some(scales) = &aes.moment_dipole_scales {
                for axis in 0..3 {
                    dipoles[atom][axis] *= scales[atom];
                }
            }
        }
        AesMoments {
            charges: dq_atom,
            dipoles,
            quadrupoles,
        }
    }

    /// The home-atom AES potentials of phased moments: the phased supercell
    /// moment vector through the production periodic multipole Ewald, real
    /// and imaginary parts separately (the descriptor map is real-linear).
    fn aes_potentials(&self, aes: &AesSector, moments: &AesMoments) -> Result<AesPotentials> {
        let nat = self.nat;
        let zero = c64::new(0.0, 0.0);
        let cells = self.layout.cells();
        let mut potentials: Vec<AesAtomicMultipolePotential> = Vec::with_capacity(2);
        for part in 0..2 {
            let pick = |z: c64| if part == 0 { z.re } else { z.im };
            let mut charges = vec![0.0; aes.nat_super];
            let mut dip = vec![[0.0; 3]; aes.nat_super];
            let mut quad = vec![[[0.0; 3]; 3]; aes.nat_super];
            for cell in 0..cells {
                let phase = self.layout.phase(cell);
                for atom in 0..nat {
                    let target = cell * nat + atom;
                    charges[target] = pick(phase * moments.charges[atom]);
                    for axis in 0..3 {
                        dip[target][axis] = pick(phase * moments.dipoles[atom][axis]);
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            quad[target][row][col] =
                                pick(phase * moments.quadrupoles[atom][row][col]);
                        }
                    }
                }
            }
            let multipoles = AesAtomicMultipoles {
                charges,
                dipoles: dip,
                quadrupoles: quad,
                damping: aes.damping,
                radii: aes.radii.clone(),
                pair_radii: Some(aes.pair_radii.clone()),
                dipole_kernel_scale: Some(aes.dipole_kernel_scale.clone()),
            };
            potentials.push(aes_atomic_multipole_energy_potential_periodic(
                &aes.positions,
                &multipoles,
                &aes.cell,
                true,
            )?);
        }
        let (pot_re, pot_im) = (&potentials[0], &potentials[1]);
        let charge_pot: Vec<c64> = (0..nat)
            .map(|a| c64::new(pot_re.charge_potential[a], pot_im.charge_potential[a]))
            .collect();
        let dipole_pot: Vec<[c64; 3]> = (0..nat)
            .map(|a| {
                let mut out = [zero; 3];
                for axis in 0..3 {
                    out[axis] = c64::new(
                        pot_re.dipole_potential[a][axis],
                        pot_im.dipole_potential[a][axis],
                    );
                }
                out
            })
            .collect();
        let quad_pot: Vec<[[c64; 3]; 3]> = (0..nat)
            .map(|a| {
                let mut out = [[zero; 3]; 3];
                for row in 0..3 {
                    for col in 0..3 {
                        out[row][col] = c64::new(
                            pot_re.quadrupole_potential[a][row][col],
                            pot_im.quadrupole_potential[a][row][col],
                        );
                    }
                }
                out
            })
            .collect();
        Ok(AesPotentials {
            charge: charge_pot,
            dipole: dipole_pot,
            quadrupole: quad_pot,
        })
    }

    /// The AES Fock response of home-atom potentials: the charge channel
    /// through the column-phased shell map, the dipole/quadrupole channels
    /// through the cached moment blocks with the column atom's potential
    /// carrying the column-cell phase (CONV-COLPHASE).
    fn aes_fock(&self, aes: &AesSector, potentials: &AesPotentials) -> Result<PhasedHomeRow> {
        let zero = c64::new(0.0, 0.0);
        let charge_pot = &potentials.charge;
        let dipole_pot = &potentials.dipole;
        let quad_pot = &potentials.quadrupole;

        // Charge channel: atomic potential broadcast to shells, the charge AO
        // map with the production sign convention.
        let shell_potential: Vec<c64> = self
            .shell_atoms
            .iter()
            .map(|&atom| charge_pot[atom])
            .collect();
        let sign = if aes.population_sign {
            1.0
        } else {
            CHARGE_MAP_SIGN
        };
        let mut fock = PhasedHomeRow::shell_potential_map(
            &self.layout,
            &self.overlap,
            &self.ao_shell,
            &shell_potential,
            sign,
        )?;

        // Dipole + quadrupole channels: the column atom's potential carries the
        // column-cell phase (CONV-COLPHASE). The production assembler also
        // writes the transposed supercell entry `(ao_col, ao_row)`; that is a
        // HOME-ROW entry only for a home-cell pair (`T = 0`). For `T ≠ 0` it
        // sits in row cell `T`, and its home-row image is the DIRECT write of
        // the partner pair `(J in cell 0, I in cell −T)`, which this loop
        // enumerates itself — adding the mirror there would count it twice
        // (measured 52% on the LiH chain before this was fixed).
        let mut dipquad = PhasedHomeRow::zeros(&self.layout);
        let quad_adjoint = |potential: &[[c64; 3]; 3], row: usize, col: usize| -> c64 {
            if row == col {
                let trace = potential[0][0] + potential[1][1] + potential[2][2];
                potential[row][row] * 1.5 - trace * 0.5
            } else {
                (potential[row][col] + potential[col][row]) * 1.5
            }
        };
        for pair in &aes.pairs {
            let weight_left = if pair.same_atom { 1.0 } else { 0.5 };
            let mut left_coefficients = [zero; 9];
            for axis in 0..3 {
                left_coefficients[axis] = dipole_pot[pair.left_atom][axis]
                    * (-weight_left * aes.fock_dipole_scale[pair.left_atom]);
            }
            for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                left_coefficients[3 + k] =
                    quad_adjoint(&quad_pot[pair.left_atom], row, col) * (-weight_left);
            }
            let phase = self.layout.phase(pair.right_cell);
            let mut right_coefficients = [zero; 9];
            if !pair.same_atom {
                for axis in 0..3 {
                    right_coefficients[axis] = phase
                        * dipole_pot[pair.right_atom][axis]
                        * (-0.5 * aes.fock_dipole_scale[pair.right_atom]);
                }
                for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                    right_coefficients[3 + k] =
                        phase * quad_adjoint(&quad_pot[pair.right_atom], row, col) * (-0.5);
                }
            }
            let mirror = !pair.same_shell && pair.right_cell == 0;
            for r in 0..pair.left_count {
                let mu = pair.left_offset + r;
                for c in 0..pair.right_count {
                    let nu = pair.right_offset + c;
                    let mut value = zero;
                    for k in 0..9 {
                        value += left_coefficients[k] * pair.left_gauge[k][(r, c)];
                    }
                    if let Some(right_gauge) = &pair.right_gauge {
                        for k in 0..9 {
                            value += right_coefficients[k] * right_gauge[k][(r, c)];
                        }
                    }
                    dipquad.add_at(pair.right_cell, mu, nu, value);
                    if mirror {
                        dipquad.add_at(0, nu, mu, value);
                    }
                }
            }
        }
        // The production assembler ends with `fock.symmetrize()`; on the
        // modulated supercell that is `½(F + Fᵀ)` = `½(F + q_partner(F))` in
        // home-row form. It is part of the production DEFINITION of the AES
        // Fock (the same-shell periodic moment blocks are not symmetric), not
        // a repair of this kernel.
        let mirrored = dipquad.q_partner();
        dipquad.add_scaled_assign(&mirrored, c64::new(1.0, 0.0))?;
        dipquad.scale_assign(c64::new(0.5, 0.0));
        fock.add_scaled_assign(&dipquad, c64::new(1.0, 0.0))?;
        Ok(fock)
    }

    // ----- exchange (design §3.1) -------------------------------------------

    fn apply_exchange(
        &self,
        ex: &ExchangeSector,
        b: &PhasedHomeRow,
        dq: &[c64],
    ) -> Result<PhasedHomeRow> {
        let [direct, lambda, vsh] = self.exchange_channels(ex, &ex.gamma[0], b, dq)?;
        let mut total = direct;
        total.add_scaled_assign(&lambda, c64::new(1.0, 0.0))?;
        total.add_scaled_assign(&vsh, c64::new(1.0, 0.0))?;
        Ok(total)
    }

    /// The three exchange channels separately: `[direct, λ-response, VSH]`
    /// (each zero when its channel is off) — the per-channel gate reads them.
    fn exchange_channels(
        &self,
        ex: &ExchangeSector,
        gamma: &GammaExchange,
        b: &PhasedHomeRow,
        dq: &[c64],
    ) -> Result<[PhasedHomeRow; 3]> {
        // Direct channel: the staged unified exchange on the phased density.
        let t1 = self.left_overlap(b)?;
        let mut k1 = self.right_overlap(&t1)?;
        k1.scale_assign(c64::new(0.5, 0.0));
        let (p2, kbase, p3) = self.stage_passes(ex, b, &t1, &k1, true, &ex.base)?;
        let direct = self.stage_finalize(&p2, &kbase, &p3)?;

        // OFX λ charge-response channel: the same stage with (λ, RI) → (δλ, δRI)
        // on the converged Γ buffers — an onsite local complex shift.
        let lambda = if ex.lambda_channel {
            let delta = ex.delta_onsite(dq, self.nshell);
            let gamma_p = self.gamma_family(&gamma.p);
            let gamma_t1 = self.gamma_family(&gamma.t1);
            let gamma_k1 = self.gamma_family(&gamma.k1);
            let (p2, kbase, p3) =
                self.stage_passes(ex, &gamma_p, &gamma_t1, &gamma_k1, false, &delta)?;
            self.stage_finalize(&p2, &kbase, &p3)?
        } else {
            PhasedHomeRow::zeros(&self.layout)
        };

        // VSH level-shift channel: the λ-adjoint bilinear form Λ(P,δP) + Λ(δP,P).
        let vsh = if ex.vsh {
            self.vsh_channel(ex, gamma, b, &t1, &k1)?
        } else {
            PhasedHomeRow::zeros(&self.layout)
        };
        Ok([direct, lambda, vsh])
    }

    /// A Γ (real, unmodulated) home-cell block as a phased family whose only
    /// nonzero block is `T = 0` — the object the onsite passes read.
    fn gamma_family(&self, block: &Matrix) -> PhasedHomeRow {
        let mut family = PhasedHomeRow::zeros(&self.layout);
        for i in 0..self.layout.nao() {
            for j in 0..self.layout.nao() {
                family.set(0, i, j, c64::new(block[(i, j)], 0.0));
            }
        }
        family
    }

    /// The three Hadamard passes of the unified exchange stage in home-row
    /// form: `p2` from `T1 = S·P`, `kbase` from `K1 = ½ S·P·S`, `p3` from `P`
    /// (`kfock_stage`, pass for pass). Real weights act blockwise; the onsite
    /// helpers act on the home block through the production functions.
    /// `with_pair_kernels` switches the shell/atom Hadamards on (the direct
    /// channel) or off (the λ channel, where only the onsite coefficients move).
    fn stage_passes(
        &self,
        ex: &ExchangeSector,
        p1: &PhasedHomeRow,
        t1: &PhasedHomeRow,
        k1: &PhasedHomeRow,
        with_pair_kernels: bool,
        onsite: &OnsiteCoefficients,
    ) -> Result<(PhasedHomeRow, PhasedHomeRow, PhasedHomeRow)> {
        // Pass A → p2: shell + atom + fx + ri on T1, ½·diag(symv(diag T1)).
        let mut p2 = PhasedHomeRow::zeros(&self.layout);
        if with_pair_kernels {
            self.shell_hadamard(&mut p2, t1, &ex.g);
            self.atom_hadamard(&mut p2, t1, &ex.k_atom, ex.atom_scale);
        }
        self.onsite_hadamard(&mut p2, t1, onsite);
        self.symv_diagonal(&mut p2, t1, onsite, 1.0, 0.5);
        // Pass B → kbase: fx + ri + shell on K1 (no atom), ¼·diag(symv(2·diag K1)).
        let mut kbase = PhasedHomeRow::zeros(&self.layout);
        self.onsite_hadamard(&mut kbase, k1, onsite);
        if with_pair_kernels {
            self.shell_hadamard(&mut kbase, k1, &ex.g);
        }
        self.symv_diagonal(&mut kbase, k1, onsite, 2.0, 0.25);
        // Pass C → p3: shell + fx + ri on P (no atom), ½·diag(symv(diag P)).
        let mut p3 = PhasedHomeRow::zeros(&self.layout);
        if with_pair_kernels {
            self.shell_hadamard(&mut p3, p1, &ex.g);
        }
        self.onsite_hadamard(&mut p3, p1, onsite);
        self.symv_diagonal(&mut p3, p1, onsite, 1.0, 0.5);
        Ok((p2, kbase, p3))
    }

    /// `Kstage = Kbase + (P2 + ½ S·P3)·S` in Bloch space, then the phased
    /// `finalize_ktrue`: `K(T) = −⅛(Kstage(T) + e^{+iq·T} Kstage(−T)ᵀ)`.
    fn stage_finalize(
        &self,
        p2: &PhasedHomeRow,
        kbase: &PhasedHomeRow,
        p3: &PhasedHomeRow,
    ) -> Result<PhasedHomeRow> {
        let mut t = self.left_overlap(p3)?;
        t.scale_assign(c64::new(0.5, 0.0));
        t.add_scaled_assign(p2, c64::new(1.0, 0.0))?;
        let mut kstage = self.right_overlap(&t)?;
        kstage.add_scaled_assign(kbase, c64::new(1.0, 0.0))?;
        let partner = kstage.q_partner();
        kstage.add_scaled_assign(&partner, c64::new(1.0, 0.0))?;
        kstage.scale_assign(c64::new(-0.125, 0.0));
        Ok(kstage)
    }

    /// `Y(T) += G(T) ∘ X(T)` on every block (MFX shell kernel, real).
    fn shell_hadamard(&self, y: &mut PhasedHomeRow, x: &PhasedHomeRow, g: &[Matrix]) {
        let n = self.layout.nao();
        for cell in 0..self.layout.cells() {
            for u in 0..n {
                for v in 0..n {
                    let weight = g[cell][(self.ao_shell[u], self.ao_shell[v])];
                    y.add_at(cell, u, v, x.get(cell, u, v) * weight);
                }
            }
        }
    }

    /// `Y(T) += −4·scale·K(T) ∘ X(T)` off-atom (BOCORR): the home block through
    /// the production `atom_hadamard_add` (same-atom exclusion, probe scale),
    /// the other blocks — where every pair is off-atom — directly.
    fn atom_hadamard(&self, y: &mut PhasedHomeRow, x: &PhasedHomeRow, k: &[Matrix], scale: f64) {
        let n = self.layout.nao();
        for cell in 0..self.layout.cells() {
            if cell == 0 {
                let mut re = Matrix::zeros(n, n);
                let mut im = Matrix::zeros(n, n);
                atom_hadamard_add(&mut re, &x.real()[0], &k[0], &self.ao_atom);
                atom_hadamard_add(&mut im, &x.imag()[0], &k[0], &self.ao_atom);
                for u in 0..n {
                    for v in 0..n {
                        y.add_at(0, u, v, c64::new(re[(u, v)], im[(u, v)]));
                    }
                }
            } else {
                for u in 0..n {
                    for v in 0..n {
                        let weight = -4.0 * scale * k[cell][(self.ao_atom[u], self.ao_atom[v])];
                        y.add_at(cell, u, v, x.get(cell, u, v) * weight);
                    }
                }
            }
        }
    }

    /// The onsite fx + RI Hadamards on the home block — bilinear in the block
    /// and in `(λ, RI)`, so complex on either side splits into four real calls
    /// of the production helpers.
    fn onsite_hadamard(
        &self,
        y: &mut PhasedHomeRow,
        x: &PhasedHomeRow,
        onsite: &OnsiteCoefficients,
    ) {
        let n = self.layout.nao();
        let x_re = &x.real()[0];
        let x_im = &x.imag()[0];
        let mut out_re = Matrix::zeros(n, n);
        let mut out_im = Matrix::zeros(n, n);
        let apply = |target: &mut Matrix, block: &Matrix, lambda: &Matrix, ri: &[f64]| {
            onsite_fx_hadamard_add(target, block, lambda, ri, &self.ao_shell, &self.ao_atom);
            onsite_ri_hadamard_add(target, block, ri, &self.ao_shell);
        };
        apply(&mut out_re, x_re, &onsite.lambda_re, &onsite.ri_re);
        apply(&mut out_im, x_im, &onsite.lambda_re, &onsite.ri_re);
        if onsite.complex {
            let mut scratch = Matrix::zeros(n, n);
            apply(&mut scratch, x_im, &onsite.lambda_im, &onsite.ri_im);
            for u in 0..n {
                for v in 0..n {
                    out_re[(u, v)] -= scratch[(u, v)];
                }
            }
            apply(&mut out_im, x_re, &onsite.lambda_im, &onsite.ri_im);
        }
        for u in 0..n {
            for v in 0..n {
                y.add_at(0, u, v, c64::new(out_re[(u, v)], out_im[(u, v)]));
            }
        }
    }

    /// `Y(0)_{uu} += prefactor · symv(diag_multiplier · diag X(0))_u` — the onsite
    /// symv diagonal of a stage pass, bilinear like [`Self::onsite_hadamard`].
    fn symv_diagonal(
        &self,
        y: &mut PhasedHomeRow,
        x: &PhasedHomeRow,
        onsite: &OnsiteCoefficients,
        diag_multiplier: f64,
        prefactor: f64,
    ) {
        let n = self.layout.nao();
        let diag_re: Vec<f64> = (0..n)
            .map(|i| diag_multiplier * x.real()[0][(i, i)])
            .collect();
        let diag_im: Vec<f64> = (0..n)
            .map(|i| diag_multiplier * x.imag()[0][(i, i)])
            .collect();
        let symv =
            |d: &[f64], lambda: &Matrix| onsite_fx_symv(d, lambda, &self.ao_shell, &self.ao_atom);
        let mut out_re = symv(&diag_re, &onsite.lambda_re);
        let mut out_im = symv(&diag_im, &onsite.lambda_re);
        if onsite.complex {
            let cross_re = symv(&diag_im, &onsite.lambda_im);
            let cross_im = symv(&diag_re, &onsite.lambda_im);
            for i in 0..n {
                out_re[i] -= cross_re[i];
                out_im[i] += cross_im[i];
            }
        }
        for i in 0..n {
            y.add_at(
                0,
                i,
                i,
                c64::new(prefactor * out_re[i], prefactor * out_im[i]),
            );
        }
    }

    /// The VSH channel: `vsh(P+δP) − vsh(P) − vsh(δP)` of the production
    /// level-shift Fock, i.e. the λ-adjoint bilinear form `Λ(P,δP) + Λ(δP,P)`
    /// (seeds of one argument against the forward buffers of the other, pass
    /// for pass as in `kfock_unified_with_adjoint`), folded with the RI
    /// adjoint into `λ_total`, mapped through `dynamic_ofx_lambda_response_potential`
    /// and the charge AO map with the column phase.
    fn vsh_channel(
        &self,
        ex: &ExchangeSector,
        gamma: &GammaExchange,
        b: &PhasedHomeRow,
        t1: &PhasedHomeRow,
        k1: &PhasedHomeRow,
    ) -> Result<PhasedHomeRow> {
        let n = self.layout.nao();
        let nshell = self.nshell;
        // Seeds of the phased argument: stage_adj = −1/16 (b + q_partner(b)),
        // p2_adj = stage_adj·S, p3_adj = ½ S·p2_adj, kbase_adj = stage_adj.
        let mut stage_adj = b.q_partner();
        stage_adj.add_scaled_assign(b, c64::new(1.0, 0.0))?;
        stage_adj.scale_assign(c64::new(-1.0 / 16.0, 0.0));
        let p2_adj = self.right_overlap(&stage_adj)?;
        let mut p3_adj = self.left_overlap(&p2_adj)?;
        p3_adj.scale_assign(c64::new(0.5, 0.0));
        let kbase_adj = &stage_adj;

        let zero_block = Matrix::zeros(n, n);
        let mut lam_re = Matrix::zeros(nshell, nshell);
        let mut lam_im = Matrix::zeros(nshell, nshell);
        let mut ri_re = vec![0.0; nshell];
        let mut ri_im = vec![0.0; nshell];
        // Matrix passes: (forward, seed) = (Γ, δ) and (δ, Γ).
        let passes: [(&Matrix, &PhasedHomeRow, &PhasedHomeRow, &Matrix); 3] = [
            (&gamma.t1, t1, &p2_adj, &gamma.p2_adj),
            (&gamma.k1, k1, kbase_adj, &gamma.kbase_adj),
            (&gamma.p, b, &p3_adj, &gamma.p3_adj),
        ];
        for (gamma_forward, delta_forward, delta_seed, gamma_seed) in passes {
            self.lambda_adjoint_bilinear(
                &mut lam_re,
                &mut lam_im,
                &mut ri_re,
                &mut ri_im,
                gamma_forward,
                &zero_block,
                &delta_seed.real()[0],
                &delta_seed.imag()[0],
                &ex.base.ri_re,
            );
            self.lambda_adjoint_bilinear(
                &mut lam_re,
                &mut lam_im,
                &mut ri_re,
                &mut ri_im,
                &delta_forward.real()[0],
                &delta_forward.imag()[0],
                gamma_seed,
                &zero_block,
                &ex.base.ri_re,
            );
        }
        // Symv passes on the diagonals: (diag_sp, ½ diag p2_adj), (2·diag k1,
        // ¼ diag kbase_adj), (diag p, ½ diag p3_adj).
        let diag =
            |m: &Matrix, factor: f64| -> Vec<f64> { (0..n).map(|i| factor * m[(i, i)]).collect() };
        let zero_vec = vec![0.0; n];
        let symv_passes: [(&Matrix, f64, &PhasedHomeRow, &PhasedHomeRow, f64, &Matrix); 3] = [
            (&gamma.t1, 1.0, t1, &p2_adj, 0.5, &gamma.p2_adj),
            (&gamma.k1, 2.0, k1, kbase_adj, 0.25, &gamma.kbase_adj),
            (&gamma.p, 1.0, b, &p3_adj, 0.5, &gamma.p3_adj),
        ];
        for (gamma_forward, multiplier, delta_forward, delta_seed, seed_factor, gamma_seed) in
            symv_passes
        {
            let gf = diag(gamma_forward, multiplier);
            let df_re = diag(&delta_forward.real()[0], multiplier);
            let df_im = diag(&delta_forward.imag()[0], multiplier);
            let ds_re = diag(&delta_seed.real()[0], seed_factor);
            let ds_im = diag(&delta_seed.imag()[0], seed_factor);
            let gs = diag(gamma_seed, seed_factor);
            self.symv_lambda_adjoint_bilinear(
                &mut lam_re,
                &mut lam_im,
                &gf,
                &zero_vec,
                &ds_re,
                &ds_im,
            );
            self.symv_lambda_adjoint_bilinear(
                &mut lam_re,
                &mut lam_im,
                &df_re,
                &df_im,
                &gs,
                &zero_vec,
            );
        }
        // λ_total = λ_adj + diag(ri_adj / (2(2l+1))).
        for shell in 0..nshell {
            let denominator = 2.0 * (2.0 * ex.angular[shell] as f64 + 1.0);
            lam_re[(shell, shell)] += ri_re[shell] / denominator;
            lam_im[(shell, shell)] += ri_im[shell] / denominator;
        }
        let v_re = dynamic_ofx_lambda_response_potential(&lam_re, &ex.base_lambda, &ex.kq);
        let v_im = dynamic_ofx_lambda_response_potential(&lam_im, &ex.base_lambda, &ex.kq);
        let potential: Vec<c64> = (0..nshell).map(|s| c64::new(v_re[s], v_im[s])).collect();
        PhasedHomeRow::shell_potential_map(
            &self.layout,
            &self.overlap,
            &self.ao_shell,
            &potential,
            CHARGE_MAP_SIGN,
        )
    }

    /// `λ_adj += Λ_pass(x, y)` for complex `x` (forward buffer) and `y` (seed),
    /// through the production fx / RI λ-adjoint helpers, bilinear split.
    #[allow(clippy::too_many_arguments)]
    fn lambda_adjoint_bilinear(
        &self,
        lam_re: &mut Matrix,
        lam_im: &mut Matrix,
        ri_re: &mut [f64],
        ri_im: &mut [f64],
        x_re: &Matrix,
        x_im: &Matrix,
        y_re: &Matrix,
        y_im: &Matrix,
        ri_base: &[f64],
    ) {
        let n = self.layout.nao();
        let nshell = self.nshell;
        let helper = |x: &Matrix, y: &Matrix| -> (Matrix, Vec<f64>) {
            let mut lam = Matrix::zeros(nshell, nshell);
            let mut ri = vec![0.0; nshell];
            let mut scratch = Matrix::zeros(n, n);
            onsite_fx_hadamard_lambda_adjoint_add(
                &mut lam,
                &mut ri,
                x,
                y,
                &self.ao_shell,
                &self.ao_atom,
            );
            onsite_ri_hadamard_adjoint_add(&mut scratch, &mut ri, x, y, ri_base, &self.ao_shell);
            (lam, ri)
        };
        let (rr_l, rr_r) = helper(x_re, y_re);
        let (ii_l, ii_r) = helper(x_im, y_im);
        let (ri_l, ri_r) = helper(x_re, y_im);
        let (ir_l, ir_r) = helper(x_im, y_re);
        for a in 0..nshell {
            for b in 0..nshell {
                lam_re[(a, b)] += rr_l[(a, b)] - ii_l[(a, b)];
                lam_im[(a, b)] += ri_l[(a, b)] + ir_l[(a, b)];
            }
            ri_re[a] += rr_r[a] - ii_r[a];
            ri_im[a] += ri_r[a] + ir_r[a];
        }
    }

    /// The symv λ-adjoint `λ_adj[(s_u,s_v)] += y_u x_v` (same atom), bilinear split.
    fn symv_lambda_adjoint_bilinear(
        &self,
        lam_re: &mut Matrix,
        lam_im: &mut Matrix,
        x_re: &[f64],
        x_im: &[f64],
        y_re: &[f64],
        y_im: &[f64],
    ) {
        let nshell = self.nshell;
        let helper = |x: &[f64], y: &[f64]| -> Matrix {
            let mut lam = Matrix::zeros(nshell, nshell);
            onsite_fx_symv_lambda_adjoint_add(&mut lam, x, y, &self.ao_shell, &self.ao_atom);
            lam
        };
        let rr = helper(x_re, y_re);
        let ii = helper(x_im, y_im);
        let ri = helper(x_re, y_im);
        let ir = helper(x_im, y_re);
        for a in 0..nshell {
            for b in 0..nshell {
                lam_re[(a, b)] += rr[(a, b)] - ii[(a, b)];
                lam_im[(a, b)] += ri[(a, b)] + ir[(a, b)];
            }
        }
    }
}

impl ChargeSector {
    /// Fold the spin-independent shell charge Hessian of the actual reference.
    pub(super) fn build(
        state: &crate::calculator::ElectronicState,
        potential: &crate::integrals::GeneratedSccPotential,
        options: &GeneratedScfOptions,
        layout: &PhasedLayout,
    ) -> Result<(Self, f64, f64, bool)> {
        let nshell_super = potential.shell_atoms.len();
        let nshell = nshell_super / layout.cells();
        let d4_active = options.include_d4 && potential.d4srev().is_some();
        let d4_charge = if options.include_d4 {
            let charges = state.atomic_charges.as_deref().ok_or_else(|| {
                GxtbError::InvalidInput("the D4 charge kernel requires the converged atomic charges".into())
            })?;
            PreparedD4Charge::build(potential, charges)?
        } else {
            None
        };
        let mut charge_kernel = |dp: &Matrix| -> Result<Matrix> {
            let mut kernel = cpscf_analytic_charge_sector_kernel(state, potential, options, dp)?;
            if let Some(d4) = &d4_charge {
                kernel.add_assign(&d4.apply(potential, dp)?)?;
            }
            Ok(kernel)
        };
        let h_super = probe_shell_hessian(
            &mut charge_kernel, &potential.overlap, &potential.ao_shell, nshell_super,
        )?;
        let self_check = charge_hessian_self_check(
            &mut charge_kernel, &h_super, &potential.overlap, &potential.ao_shell,
        )?;
        let covariance = block_circulant_defect(
            &h_super, layout.torus(), nshell, "the charge Hessian",
        )?;
        Ok((Self::fold(&h_super, layout, nshell)?, self_check, covariance, d4_active))
    }

    fn fold(h_super: &Matrix, layout: &PhasedLayout, nshell: usize) -> Result<Self> {
        let cells = layout.cells();
        let mut h_re = Matrix::zeros(nshell, nshell);
        let mut h_im = Matrix::zeros(nshell, nshell);
        for cell in 0..cells {
            let phase = layout.phase(cell);
            for s in 0..nshell {
                for t in 0..nshell {
                    let value = phase * h_super[(s, cell * nshell + t)];
                    h_re[(s, t)] += value.re;
                    h_im[(s, t)] += value.im;
                }
            }
        }
        // Hermiticity of the fold follows from the symmetry and block
        // circulance of H; a violation means the probe read a broken matrix.
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for s in 0..nshell {
            for t in 0..nshell {
                let a = c64::new(h_re[(s, t)], h_im[(s, t)]);
                let b = c64::new(h_re[(t, s)], h_im[(t, s)]).conj();
                worst = worst.max((a - b).norm());
                scale = scale.max(a.norm());
            }
        }
        if !(worst <= 1.0e-10 * scale.max(f64::MIN_POSITIVE)) {
            return Err(GxtbError::InvalidInput(format!(
                "the phased charge Hessian is not Hermitian ({worst:.3e} against {scale:.3e})"
            )));
        }
        Ok(Self { h_re, h_im })
    }

    /// The q-phased shell potential `δv = H_q δq` of a shell-charge vector.
    pub(super) fn potential(&self, dq: &[c64]) -> Vec<c64> {
        let nshell = dq.len();
        let mut dv = vec![c64::new(0.0, 0.0); nshell];
        for s in 0..nshell {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..nshell {
                acc += c64::new(self.h_re[(s, t)], self.h_im[(s, t)]) * dq[t];
            }
            dv[s] = acc;
        }
        dv
    }

    fn apply(
        &self,
        layout: &PhasedLayout,
        overlap: &[Matrix],
        ao_shell: &[usize],
        dq: &[c64],
    ) -> Result<PhasedHomeRow> {
        let dv = self.potential(dq);
        PhasedHomeRow::shell_potential_map(layout, overlap, ao_shell, &dv, CHARGE_MAP_SIGN)
    }
}

impl AesSector {
    fn build(
        potential: &crate::integrals::GeneratedSccPotential,
        molecule: &Molecule,
        layout: &PhasedLayout,
        nat: usize,
        nshell: usize,
        nao: usize,
    ) -> Result<Self> {
        let cells = layout.cells();
        let cache = potential.aes_moment_block_cache.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the AES moment-block cache was not built".to_string())
        })?;
        let params = potential.aes_multipole_parameters.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("AES multipole parameters absent".to_string())
        })?;
        let view = potential
            .aes_parameters()
            .ok_or_else(|| GxtbError::InvalidInput("AES parameters absent".to_string()))?
            .gxtb();
        let shells = &potential.shells;
        let nshell_super = shells.len();
        if nshell_super != nshell * cells {
            return Err(GxtbError::DimensionMismatch {
                context: "AES supercell shells".to_string(),
                expected: format!("{}", nshell * cells),
                actual: format!("{nshell_super}"),
            });
        }
        for cell in 0..cells {
            for s in 0..nshell {
                let shell = &shells[cell * nshell + s];
                let home = &shells[s];
                if shell.atom_index != cell * nat + home.atom_index
                    || shell.ao_offset != cell * nao + home.ao_offset
                    || shell.ao_count != home.ao_count
                {
                    return Err(GxtbError::InvalidInput(format!(
                        "the supercell shell basis is not cell-major at shell {} (cell {cell})",
                        cell * nshell + s
                    )));
                }
            }
        }
        let mut pairs = Vec::new();
        for left in 0..nshell {
            for right in left..nshell_super {
                let blocks = cache.get(&(left, right)).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "missing AES moment-block cache entry for shell pair ({left}, {right})"
                    ))
                })?;
                let right_cell = right / nshell;
                let right_prim = right % nshell;
                let same_atom = shells[left].atom_index == shells[right].atom_index;
                if !same_atom && blocks.right_gauge.is_none() {
                    return Err(GxtbError::InvalidInput(format!(
                        "offsite AES shell pair ({left}, {right}) lacks right-gauge blocks"
                    )));
                }
                pairs.push(AesPair {
                    left_atom: shells[left].atom_index,
                    left_offset: shells[left].ao_offset,
                    left_count: shells[left].ao_count,
                    right_cell,
                    right_atom: shells[right_prim].atom_index,
                    right_offset: shells[right_prim].ao_offset,
                    right_count: shells[right].ao_count,
                    same_shell: left == right,
                    same_atom,
                    left_gauge: blocks.left_gauge.clone(),
                    right_gauge: blocks.right_gauge.clone(),
                });
            }
        }
        let numbers = molecule.atomic_numbers();
        let mut fock_dipole_scale = vec![1.0; nat];
        if crate::diagnostics::flag("DIAG_AES_FOCK_DIPSCALE") {
            for (atom, scale) in fock_dipole_scale.iter_mut().enumerate() {
                *scale = view.aes_dip_scale_for_atom(numbers[atom], atom)?;
            }
        }
        let moment_dipole_scales = if crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE") {
            Some(params.dipole_scales[..nat].to_vec())
        } else {
            None
        };
        let cell = molecule
            .cell()
            .ok_or_else(|| GxtbError::InvalidInput("the AES sector needs a cell".to_string()))?
            .clone();
        Ok(Self {
            pairs,
            positions: molecule.atoms().iter().map(|atom| atom.position).collect(),
            cell,
            damping: params.damping,
            radii: params.radii.clone(),
            pair_radii: params.pair_radii.clone(),
            dipole_kernel_scale: params.dipole_kernel_scale.clone(),
            moment_dipole_scales,
            fock_dipole_scale,
            population_sign: potential.use_population_sign_for_charge_potential_ao_mapping,
            nat_super: molecule.len(),
        })
    }
}

impl ExchangeSector {
    #[allow(clippy::too_many_arguments)]
    fn build(
        potential: &crate::integrals::GeneratedSccPotential,
        density_super: &Matrix,
        channels: &[&Matrix],
        layout: &PhasedLayout,
        torus: Torus,
        nshell: usize,
        nat: usize,
        nao: usize,
    ) -> Result<(Self, f64)> {
        let cells = layout.cells();
        let base_q = mulliken_shell_charges(
            &potential.reference_shell_populations,
            density_super,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let inputs = potential
            .unified_exchange_kernel_inputs(&base_q)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the unified exchange kernel inputs are absent under OFX options (a split \
                 exchange build cannot be phase-folded)"
                        .to_string(),
                )
            })?;
        let base_lambda_ao = potential.ofx_lambda.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the OFX base coupling is absent".to_string())
        })?;
        let kq_ao = potential
            .ofx_kq
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("the OFX kq scale is absent".to_string()))?;
        if inputs.g_shell.nrows() != nshell * cells || inputs.k_atom.nrows() != nat * cells {
            return Err(GxtbError::DimensionMismatch {
                context: "unified exchange kernel inputs".to_string(),
                expected: format!("{} shells / {} atoms", nshell * cells, nat * cells),
                actual: format!("{} / {}", inputs.g_shell.nrows(), inputs.k_atom.nrows()),
            });
        }
        for (mu, &atom) in inputs.ao_atom.iter().take(nao).enumerate() {
            let expected = potential.shell_atoms[potential.ao_shell[mu]];
            if atom != expected {
                return Err(GxtbError::InvalidInput(format!(
                    "exchange AO→atom map disagrees with the shell map at AO {mu}"
                )));
            }
        }
        let defect =
            block_circulant_defect(&inputs.g_shell, torus, nshell, "the MFX shell kernel")?.max(
                block_circulant_defect(&inputs.k_atom, torus, nat, "the BOCORR atom kernel")?,
            );
        let mut g = Vec::with_capacity(cells);
        let mut k_atom = Vec::with_capacity(cells);
        for cell in 0..cells {
            let mut gt = Matrix::zeros(nshell, nshell);
            for s in 0..nshell {
                for t in 0..nshell {
                    gt[(s, t)] = inputs.g_shell[(s, cell * nshell + t)];
                }
            }
            g.push(gt);
            let mut kt = Matrix::zeros(nat, nat);
            for a in 0..nat {
                for b in 0..nat {
                    kt[(a, b)] = inputs.k_atom[(a, cell * nat + b)];
                }
            }
            k_atom.push(kt);
        }
        let mut lambda = Matrix::zeros(nshell, nshell);
        let mut base_lambda = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                lambda[(a, b)] = inputs.shell_lambda[(a, b)];
                base_lambda[(a, b)] = base_lambda_ao[(inputs.rep[a], inputs.rep[b])];
            }
        }
        let ri: Vec<f64> = inputs.ri[..nshell].to_vec();
        let kq: Vec<f64> = (0..nshell).map(|a| kq_ao[inputs.rep[a]]).collect();
        let angular: Vec<usize> = potential.shells[..nshell]
            .iter()
            .map(|shell| shell.angular_momentum)
            .collect();
        let atom_scale = crate::diagnostics::env_parse_or("DIAG_KFOCK_ATOM_SCALE", 1.0);
        // Production mirrors: under DIAG_UHF_OFX_TOTAL the onsite coupling is
        // zeroed in the inputs, so its charge response vanishes too; under
        // DIAG_UNIFIED_NO_VSH the level shift is dropped.
        let lambda_channel = !crate::diagnostics::flag("DIAG_UHF_OFX_TOTAL");
        let vsh = !crate::diagnostics::env_flag("DIAG_UNIFIED_NO_VSH");

        // Γ buffers on the supercell, home block, for each exchange density.
        let s = &potential.overlap;
        let home = |m: &Matrix| -> Matrix {
            let mut out = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..nao {
                    out[(i, j)] = m[(i, j)];
                }
            }
            out
        };
        let gamma = channels
            .iter()
            .map(|&density| {
                let t1 = s.mul(density)?;
                let k1 = t1.mul(s)?.scaled(0.5);
                let mut stage_adj = density.transpose();
                stage_adj.add_assign(density)?;
                let stage_adj = stage_adj.scaled(-1.0 / 16.0);
                let p2_adj = stage_adj.mul(s)?;
                let p3_adj = s.mul(&p2_adj)?.scaled(0.5);
                Ok(GammaExchange {
                    p: home(density),
                    t1: home(&t1),
                    k1: home(&k1),
                    p2_adj: home(&p2_adj),
                    kbase_adj: home(&stage_adj),
                    p3_adj: home(&p3_adj),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            Self {
                g,
                k_atom,
                base: OnsiteCoefficients {
                    lambda_re: lambda,
                    lambda_im: Matrix::zeros(nshell, nshell),
                    ri_re: ri,
                    ri_im: vec![0.0; nshell],
                    complex: false,
                },
                atom_scale,
                base_lambda,
                kq,
                angular,
                lambda_channel,
                vsh,
                gamma,
            },
            defect,
        ))
    }

    /// `δλ_ab = λ⁰_ab · (−½)(δq_a kq_a + δq_b kq_b)`, `δRI_s = δλ_ss / (2(2l_s+1))`
    /// — the OFX coupling's exact (affine) charge response, complex for a
    /// complex `δq`.
    fn delta_onsite(&self, dq: &[c64], nshell: usize) -> OnsiteCoefficients {
        let mut lambda_re = Matrix::zeros(nshell, nshell);
        let mut lambda_im = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                let value =
                    (dq[a] * self.kq[a] + dq[b] * self.kq[b]) * (-0.5 * self.base_lambda[(a, b)]);
                lambda_re[(a, b)] = value.re;
                lambda_im[(a, b)] = value.im;
            }
        }
        let mut ri_re = vec![0.0; nshell];
        let mut ri_im = vec![0.0; nshell];
        for s in 0..nshell {
            let denominator = 2.0 * (2.0 * self.angular[s] as f64 + 1.0);
            ri_re[s] = lambda_re[(s, s)] / denominator;
            ri_im[s] = lambda_im[(s, s)] / denominator;
        }
        OnsiteCoefficients {
            lambda_re,
            lambda_im,
            ri_re,
            ri_im,
            complex: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Probe extraction of the supercell charge Hessian
// ---------------------------------------------------------------------------

/// The shell-charge Hessian `H_st = ∂v_s/∂q_t` of a shell-potential kernel
/// `dP ↦ AO_map(H · δq(dP))` by unit-charge probes: the diagonal density
/// `dP_μμ = −δ_{s(μ),t} / (n_t S_μμ)` carries `δq = e_t`, and the kernel's
/// diagonal reads back `v_s = −F_μμ / S_μμ` (relative to [`CHARGE_MAP_SIGN`]).
pub fn probe_shell_hessian(
    kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
) -> Result<Matrix> {
    let nao = overlap.nrows();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "charge Hessian probe: AO→shell map".to_string(),
            expected: format!("{nao} entries"),
            actual: format!("{}", ao_shell.len()),
        });
    }
    let mut representative = vec![usize::MAX; nshell];
    let mut count = vec![0usize; nshell];
    for (mu, &shell) in ao_shell.iter().enumerate() {
        if shell >= nshell {
            return Err(GxtbError::InvalidInput(format!(
                "AO {mu} references shell {shell} of {nshell}"
            )));
        }
        if representative[shell] == usize::MAX {
            representative[shell] = mu;
        }
        count[shell] += 1;
        if !(overlap[(mu, mu)].abs() > 1.0e-12) {
            return Err(GxtbError::InvalidInput(format!(
                "AO {mu} has a vanishing diagonal overlap; the charge probe cannot normalize"
            )));
        }
    }
    if let Some(empty) = count.iter().position(|&c| c == 0) {
        return Err(GxtbError::InvalidInput(format!(
            "shell {empty} carries no AO; the charge probe cannot address it"
        )));
    }
    let mut hessian = Matrix::zeros(nshell, nshell);
    for t in 0..nshell {
        let mut probe = Matrix::zeros(nao, nao);
        for (mu, &shell) in ao_shell.iter().enumerate() {
            if shell == t {
                probe[(mu, mu)] = -1.0 / (count[t] as f64 * overlap[(mu, mu)]);
            }
        }
        let fock = kernel(&probe)?;
        for s in 0..nshell {
            let mu = representative[s];
            let value = -fock[(mu, mu)] / overlap[(mu, mu)];
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite charge Hessian entry ({s}, {t})"
                )));
            }
            hessian[(s, t)] = value;
        }
    }
    Ok(hessian)
}

/// The probe's self-check: the kernel on a random symmetric density must
/// equal `AO_map(H · δq)` (relative deviation returned; a typed error above
/// [`CHARGE_HESSIAN_SELF_CHECK_TOLERANCE`]).
fn charge_hessian_self_check(
    kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    hessian: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
) -> Result<f64> {
    let nao = overlap.nrows();
    let nshell = hessian.nrows();
    let mut trial = Matrix::zeros(nao, nao);
    for i in 0..nao {
        for j in i..nao {
            let value = (((i * 7 + j * 13 + 3) % 17) as f64 - 8.0) * 1.0e-2;
            trial[(i, j)] = value;
            trial[(j, i)] = value;
        }
    }
    let production = kernel(&trial)?;
    let zero_reference = vec![0.0; nshell];
    let dq = mulliken_shell_charges(&zero_reference, &trial, overlap, ao_shell)?;
    let dv = hessian.mul_vec(&dq)?;
    let mut reconstructed = Matrix::zeros(nao, nao);
    add_shell_potential_to_ao(&mut reconstructed, overlap, ao_shell, &dv)?;
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for i in 0..nao {
        for j in 0..nao {
            let deviation = (production[(i, j)] - reconstructed[(i, j)]).abs();
            if deviation.total_cmp(&worst).is_gt() {
                worst = deviation;
            }
            let magnitude = production[(i, j)].abs();
            if magnitude.total_cmp(&scale).is_gt() {
                scale = magnitude;
            }
        }
    }
    let relative = worst / scale.max(f64::MIN_POSITIVE);
    if !(relative <= CHARGE_HESSIAN_SELF_CHECK_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "the probe-extracted charge Hessian does not reproduce the production charge kernel \
             (relative deviation {relative:.3e}, scale {scale:.3e}): a charge sector is not a \
             shell-potential map of the Mulliken response"
        )));
    }
    Ok(relative)
}

/// Relative block-circulant defect `max|M[(L,i),(L',j)] − M[(0,i),(L'−L,j)]| /
/// max|M|` of a supercell descriptor matrix with `block` descriptors per
/// cell; a typed error above [`KERNEL_COVARIANCE_TOLERANCE`].
fn block_circulant_defect(matrix: &Matrix, torus: Torus, block: usize, what: &str) -> Result<f64> {
    let cells = torus.cells();
    if matrix.nrows() != block * cells || matrix.ncols() != block * cells {
        return Err(GxtbError::DimensionMismatch {
            context: format!("{what}: supercell descriptor matrix"),
            expected: format!("{0}x{0}", block * cells),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
        });
    }
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for row_cell in 0..cells {
        for col_cell in 0..cells {
            let home_col = torus.sub(col_cell, row_cell);
            for i in 0..block {
                for j in 0..block {
                    let value = matrix[(row_cell * block + i, col_cell * block + j)];
                    let home = matrix[(i, home_col * block + j)];
                    let deviation = (value - home).abs();
                    if deviation.total_cmp(&worst).is_gt() {
                        worst = deviation;
                    }
                    if value.abs().total_cmp(&scale).is_gt() {
                        scale = value.abs();
                    }
                }
            }
        }
    }
    let relative = worst / scale.max(f64::MIN_POSITIVE);
    if !(relative <= KERNEL_COVARIANCE_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "{what} is not block-circulant on the BvK torus (relative defect {relative:.3e}, \
             scale {scale:.3e}): the supercell state is not a clean replication, and a phased \
             fold of its home rows would describe a different crystal"
        )));
    }
    Ok(relative)
}

// ---------------------------------------------------------------------------
// Complex dense helpers
// ---------------------------------------------------------------------------

/// Hermitian congruence for the Gamma response's band-density coordinates.
/// Compute the independent AO triangle once, as in a Hermitian matrix
/// product. Independent full products lose the defining adjoint relation
/// when large intermediate terms cancel to a small density response.
/// The band matrix is validated before contraction; this is not a repair
/// or averaging of an already constructed non-Hermitian AO density.
pub(crate) fn hermitian_band_density(c: &Mat<c64>, band: &Mat<c64>, weight: f64) -> Result<Mat<c64>> {
    let nb = c.ncols();
    if band.nrows() != nb || band.ncols() != nb {
        return Err(GxtbError::InvalidInput(
            "Hermitian band density has inconsistent dimensions".into(),
        ));
    }
    let mut scale = 0.0_f64;
    let mut defect = 0.0_f64;
    for i in 0..nb {
        for j in 0..nb {
            let value = band[(i, j)];
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "Hermitian band density must be finite".into(),
                ));
            }
            scale = scale.max(value.re.abs()).max(value.im.abs());
            let delta = value - band[(j, i)].conj();
            defect = defect.max(delta.re.abs()).max(delta.im.abs());
        }
    }
    if defect > 64.0 * f64::EPSILON * scale {
        return Err(GxtbError::InvalidInput(format!(
            "Hermitian congruence input is not Hermitian: defect {defect:e}, scale {scale:e}"
        )));
    }
    let cm = complex_mul(c, band)?;
    let nao = c.nrows();
    let mut out = Mat::<c64>::zeros(nao, nao);
    for i in 0..nao {
        for j in i..nao {
            let mut value = c64::new(0.0, 0.0);
            for m in 0..nb {
                value += cm[(i, m)] * c[(j, m)].conj();
            }
            value *= weight;
            if i == j {
                out[(i, i)] = c64::new(value.re, 0.0);
            } else {
                out[(i, j)] = value;
                out[(j, i)] = value.conj();
            }
        }
    }
    Ok(out)
}

fn complex_mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    if a.ncols() != b.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "complex matrix product".to_string(),
            expected: format!("{} rows on the right", a.ncols()),
            actual: format!("{}", b.nrows()),
        });
    }
    let inner = a.ncols();
    Ok(Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        let mut acc = c64::new(0.0, 0.0);
        for k in 0..inner {
            acc += a[(i, k)] * b[(k, j)];
        }
        acc
    }))
}

/// `Aᴴ B`.
fn adjoint_mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    if a.nrows() != b.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "complex adjoint product".to_string(),
            expected: format!("{} rows on the right", a.nrows()),
            actual: format!("{}", b.nrows()),
        });
    }
    let inner = a.nrows();
    Ok(Mat::from_fn(a.ncols(), b.ncols(), |i, j| {
        let mut acc = c64::new(0.0, 0.0);
        for k in 0..inner {
            acc += a[(k, i)].conj() * b[(k, j)];
        }
        acc
    }))
}

/// `A Bᴴ`.
fn mul_adjoint(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    if a.ncols() != b.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "complex product with an adjoint".to_string(),
            expected: format!("{} columns on the right", a.ncols()),
            actual: format!("{}", b.ncols()),
        });
    }
    let inner = a.ncols();
    Ok(Mat::from_fn(a.nrows(), b.nrows(), |i, j| {
        let mut acc = c64::new(0.0, 0.0);
        for k in 0..inner {
            acc += a[(i, k)] * b[(j, k)].conj();
        }
        acc
    }))
}

// ---------------------------------------------------------------------------
// The (k+q, k) band-pair system
// ---------------------------------------------------------------------------

/// The `(k+q, k)` response system of a Bloch ground state (closed shell, or
/// both channels of an open shell in one list) at a commensurate `q`: one [`KPair`] per grid point with `left = C(k+q)`,
/// `right = C(k)`, the density image over BOTH amplitude blocks (trap 1) and
/// the operator application the per-q solve (the periodic open-shell response) will iterate. The unified
/// solver's own `delta_density` / `operator_apply` refuse `Bloch { q }`
/// today; the layout, metric and conformance report are the solver's.
pub struct QPairSystem {
    system: ResponseSystem<c64>,
    kpoints: Vec<[f64; 3]>,
    k_plus_q: Vec<usize>,
    q_fractional: [f64; 3],
    q_cartesian: [f64; 3],
    /// The one Fermi–Dirac filling of the crystal (metallic DFPT, theory §17), or
    /// `None` on the integer path. Cached at build time because every metallic
    /// inner loop asks for it.
    smearing: Option<FermiDiracSmearing>,
    /// Per grid point, the bands that carry a DIAGONAL unknown of theory
    /// (17.15) — the partially occupied ones. Empty everywhere unless the
    /// system is smeared AND `q = 0` (theory (17.6): a `q ≠ 0` perturbation
    /// has no diagonal, so `δf = 0` there and there is nothing to solve for).
    diagonal_bands: Vec<Vec<usize>>,
    /// `⟨1_diag, 1_diag⟩_w = Σ_k w_k · |partial(k)|` — the normalisation of the
    /// `δN = 0` projector `Π`. Exactly `0` when the constraint is vacuous, in
    /// which case `Π` is the identity (theory §17.5: an empty constraint has
    /// no multiplier).
    diagonal_norm2: f64,
    /// Whether the occupation response is live. `false` ONLY through
    /// [`QPairSystem::without_occupation_response`], the gate-6 falsifier.
    occupation_response: bool,
}

impl QPairSystem {
    /// Build from the stage-1 ground state; runs the degeneracy screen.
    pub fn build(ground: &BlochGroundState, q_fractional: [f64; 3]) -> Result<Self> {
        if ground.channel != ReferenceChannel::Restricted {
            return Err(GxtbError::InvalidInput(format!(
                "the {} channel alone does not make a response system: the kernel couples both \
                 (QPairSystem::build_open_shell)",
                ground.channel.label()
            )));
        }
        let (pairs, k_plus_q) = Self::channel_pairs(ground, q_fractional)?;
        Self::assemble(ground, q_fractional, pairs, k_plus_q, SpinLayout::Restricted)
    }

    /// The system of a collinear open shell at integer filling, from its two
    /// spin channels: the alpha grid and then the beta grid in one list
    /// ([`SpinLayout::SpinStacked`]), with [`Self::kpoints`] and
    /// [`Self::k_plus_q`] running over both.
    pub fn build_open_shell(
        alpha: &BlochGroundState,
        beta: &BlochGroundState,
        q_fractional: [f64; 3],
    ) -> Result<Self> {
        if alpha.channel != ReferenceChannel::Alpha || beta.channel != ReferenceChannel::Beta {
            return Err(GxtbError::InvalidInput(format!(
                "an open-shell response system needs the alpha and the beta channel, got {} and {}",
                alpha.channel.label(),
                beta.channel.label()
            )));
        }
        if alpha.replication != beta.replication {
            return Err(GxtbError::InvalidInput(format!(
                "the two spin channels carry different meshes ({:?} and {:?})",
                alpha.replication, beta.replication
            )));
        }
        if alpha.smearing().is_some() || beta.smearing().is_some() {
            // `δN = 0` holds for each channel on its own, with its own `δμ`;
            // the occupation response of this system carries one.
            return Err(GxtbError::NotImplemented {
                feature: "the per-q response of a smeared open shell (the folded supercell \
                          response of dfpt::dynmat_q serves it)"
                    .to_string(),
                stage: "periodic open-shell response".to_string(),
            });
        }
        let (mut pairs, mut k_plus_q) = Self::channel_pairs(alpha, q_fractional)?;
        let (beta_pairs, beta_partners) = Self::channel_pairs(beta, q_fractional)?;
        let grid = pairs.len();
        pairs.extend(beta_pairs);
        k_plus_q.extend(beta_partners.into_iter().map(|k| k + grid));
        Self::assemble(alpha, q_fractional, pairs, k_plus_q, SpinLayout::SpinStacked)
    }

    /// The `(k+q, k)` pairs of one channel and the grid index of each `k+q`.
    fn channel_pairs(
        ground: &BlochGroundState,
        q_fractional: [f64; 3],
    ) -> Result<(Vec<KPair<c64>>, Vec<usize>)> {
        ground.refuse_small_denominators(q_fractional)?;
        let weight = ground.kpoint_weight();
        let mut pairs = Vec::with_capacity(ground.kpoints().len());
        let mut k_plus_q = Vec::with_capacity(ground.kpoints().len());
        // metallic DFPT (theory §17): a state that carries a Fermi–Dirac filling
        // builds SMEARED band blocks, whose occupations come from the state's
        // own single chemical potential. Without one the aufbau step is
        // synthesized exactly as before — `occupations_at` is the one place
        // that choice is made, so the two paths cannot drift apart.
        let smearing = ground.smearing();
        let block = |index: usize| -> Result<BandBlock<c64>> {
            let eigen = ground.eigen_at(index)?;
            let occupations = ground.occupations_at(index)?;
            match smearing {
                Some(smearing) => BandBlock::smeared(
                    eigen.vectors.clone(),
                    eigen.values.clone(),
                    occupations,
                    smearing,
                ),
                None => BandBlock::new(
                    eigen.vectors.clone(),
                    eigen.values.clone(),
                    occupations,
                    ground.f_max(),
                ),
            }
        };
        for index in 0..ground.kpoints().len() {
            let target = ground.k_plus_q_index(index, q_fractional)?;
            k_plus_q.push(target);
            pairs.push(KPair {
                left: block(target)?,
                right: block(index)?,
                weight,
            });
        }
        Ok((pairs, k_plus_q))
    }

    fn assemble(
        ground: &BlochGroundState,
        q_fractional: [f64; 3],
        pairs: Vec<KPair<c64>>,
        k_plus_q: Vec<usize>,
        layout: SpinLayout,
    ) -> Result<Self> {
        let q_cartesian = ground.cartesian_q(q_fractional);
        let system = ResponseSystem::new(
            vec![pairs],
            layout,
            KCoupling::Bloch { q: q_cartesian },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )?;
        // The diagonal unknowns of theory (17.15). They exist only at `q = 0`
        // (17.6) and only on partially occupied bands (§17.8): a band that is
        // saturated at double precision has `∂f/∂ε` below the resolution of
        // every sum it could enter, so there is nothing for `δf` to be.
        let smearing = system.smearing()?;
        let gamma = q_cartesian.iter().all(|component| *component == 0.0);
        let mut diagonal_bands = Vec::with_capacity(system.pairs[0].len());
        let mut diagonal_norm2 = 0.0f64;
        for pair in system.pairs[0].iter() {
            let bands = if smearing.is_some() && gamma {
                pair.right.partial()
            } else {
                Vec::new()
            };
            diagonal_norm2 += pair.weight * bands.len() as f64;
            diagonal_bands.push(bands);
        }
        Ok(Self {
            system,
            kpoints: ground
                .kpoints()
                .iter()
                .map(|&k| ground.cartesian_q(k))
                .cycle()
                .take(k_plus_q.len())
                .collect(),
            k_plus_q,
            q_fractional,
            q_cartesian,
            smearing,
            diagonal_bands,
            diagonal_norm2,
            occupation_response: true,
        })
    }

    /// The crystal's Fermi–Dirac filling (metallic DFPT), or `None` on the integer
    /// path.
    pub fn smearing(&self) -> Option<FermiDiracSmearing> {
        self.smearing
    }

    /// The bands carrying a diagonal (occupation) unknown at grid point
    /// `index` — theory (17.15). Empty off `q = 0` and on the integer path.
    pub fn diagonal_bands(&self, index: usize) -> &[usize] {
        &self.diagonal_bands[index]
    }

    /// `⟨1_diag, 1_diag⟩_w`; `0` when the `δN = 0` constraint is vacuous.
    pub fn diagonal_norm2(&self) -> f64 {
        self.diagonal_norm2
    }

    /// The solver system.
    pub fn system(&self) -> &ResponseSystem<c64> {
        &self.system
    }
    /// Cartesian grid points, cell-major (the grid twice for an open shell).
    pub fn kpoints(&self) -> &[[f64; 3]] {
        &self.kpoints
    }
    /// Grid index of `k + q` per grid point.
    pub fn k_plus_q(&self) -> &[usize] {
        &self.k_plus_q
    }
    /// Fractional `q`.
    pub fn q_fractional(&self) -> [f64; 3] {
        self.q_fractional
    }
    /// Cartesian `q`.
    pub fn q_cartesian(&self) -> [f64; 3] {
        self.q_cartesian
    }
    /// Whether the amplitudes carry the antiresonant block (`q ≠ 0`).
    pub fn stores_antiresonant(&self) -> bool {
        self.system.stores_antiresonant()
    }
    /// Zero amplitudes in this layout.
    pub fn zeros(&self) -> Amplitude<c64> {
        Amplitude::zeros(&self.system)
    }

    fn pairs(&self) -> &[KPair<c64>] {
        &self.system.pairs[0]
    }

    /// `δP_q(k) = w_k C(k+q) M C(k)ᴴ`, `M_mn = g_mn U_mn` over the resonant AND
    /// antiresonant blocks (design §2.2); at `q = 0` (no stored antiresonant
    /// block) the Hermitian embedding of the unified solver.
    pub fn delta_density(&self, amplitudes: &Amplitude<c64>) -> Result<Density<c64>> {
        amplitudes.check_layout(&self.system, "kernel_q::delta_density")?;
        let mut blocks = Vec::with_capacity(self.pairs().len());
        for (pair, amp) in self.pairs().iter().zip(amplitudes.blocks[0].iter()) {
            let nb_left = pair.left.bands();
            let nb_right = pair.right.bands();
            let mut m = Mat::<c64>::zeros(nb_left, nb_right);
            // `resonant_weight` / `antiresonant_weight`, not `weight`: under a
            // Fermi filling the occ and virt index sets overlap on partially
            // occupied bands, so the two rectangles share pairs and the plain
            // weight would count them twice. Ownership by the sign of `g`
            // (theory §17.5) partitions them, and at integer filling every
            // entry keeps the same bits it had.
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &mm) in pair.left.virtuals().iter().enumerate() {
                    let value = amp.resonant[(m_pos, n_pos)]
                        * SignedOccupationMetric::<c64>::resonant_weight(pair, mm, n);
                    m[(mm, n)] += value;
                    if amp.antiresonant.is_none() {
                        m[(n, mm)] += value.conj();
                    }
                }
            }
            if let Some(anti) = &amp.antiresonant {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &mm) in pair.left.occupied().iter().enumerate() {
                        m[(mm, n)] += anti[(m_pos, n_pos)]
                            * SignedOccupationMetric::<c64>::antiresonant_weight(pair, mm, n);
                    }
                }
            }
            let dp = if amp.antiresonant.is_none() {
                hermitian_band_density(pair.left.coefficients(), &m, pair.weight)?
            } else {
                let cm = complex_mul(pair.left.coefficients(), &m)?;
                let mut dp = mul_adjoint(&cm, pair.right.coefficients())?;
                for i in 0..dp.nrows() {
                    for j in 0..dp.ncols() {
                        dp[(i, j)] *= pair.weight;
                    }
                }
                dp
            };
            blocks.push(dp);
        }
        Ok(Density::k_stacked(blocks))
    }

    /// The home-row density image `b(T) = Σ_k e^{−ik·T} δP_q(k)` of amplitudes.
    pub fn home_row_density(
        &self,
        layout: &PhasedLayout,
        amplitudes: &Amplitude<c64>,
    ) -> Result<PhasedHomeRow> {
        let density = self.delta_density(amplitudes)?;
        PhasedHomeRow::from_bloch_stack(layout, density.k_blocks(0)?, &self.kpoints)
    }

    /// `scale · [C(k+q)ᴴ W_k C(k)]` on the stored blocks — an operator's
    /// amplitude image (the right-hand side of a solve, the kernel term of
    /// the operator).
    pub fn project(&self, per_k: &[Mat<c64>], scale: c64) -> Result<Amplitude<c64>> {
        if per_k.len() != self.pairs().len() {
            return Err(GxtbError::DimensionMismatch {
                context: "operator k stack".to_string(),
                expected: format!("{} blocks", self.pairs().len()),
                actual: format!("{}", per_k.len()),
            });
        }
        let anti = self.stores_antiresonant();
        let mut blocks = Vec::with_capacity(self.pairs().len());
        for (index, (pair, w)) in self.pairs().iter().zip(per_k.iter()).enumerate() {
            let nao = pair.left.coefficients().nrows();
            if w.nrows() != nao || w.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: "operator block".to_string(),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", w.nrows(), w.ncols()),
                });
            }
            let mo = complex_mul(
                &adjoint_mul(pair.left.coefficients(), w)?,
                pair.right.coefficients(),
            )?;
            let (nv, no) = pair.resonant_shape();
            let mut resonant = Mat::<c64>::zeros(nv, no);
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let value = scale * mo[(m, n)];
                    // Fermi occupations are real coordinates. Their dual
                    // operator is the real diagonal expectation, rather than
                    // an unconstrained complex diagonal amplitude.
                    resonant[(m_pos, n_pos)] = if self.is_diagonal_unknown(index,m,n) {
                        c64::new(value.re,0.0)
                    } else {value};
                }
            }
            let antiresonant = anti.then(|| {
                let (na_o, na_v) = pair.antiresonant_shape();
                let mut block = Mat::<c64>::zeros(na_o, na_v);
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        block[(m_pos, n_pos)] = scale * mo[(m, n)];
                    }
                }
                block
            });
            blocks.push(AmpBlock {
                resonant,
                antiresonant,
            });
        }
        Ok(Amplitude {
            blocks: vec![blocks],
        })
    }

    /// `(D + K̃) U`: `(ε_m(k+q) − ε_n(k)) U_mn + [C(k+q)ᴴ K_q[δP(U)](k) C(k)]_mn`
    /// on both blocks — the unified solver's `operator_apply` in the
    /// `(k+q, k)` layout.
    pub fn operator_apply(
        &self,
        kernel: &mut dyn FnMut(&Density<c64>) -> Result<Density<c64>>,
        amplitudes: &Amplitude<c64>,
    ) -> Result<Amplitude<c64>> {
        let density = self.delta_density(amplitudes)?;
        let image = kernel(&density)?;
        let blocks = image.k_blocks(0)?;
        let mut out = self.project(blocks, c64::new(1.0, 0.0))?;
        for ((pair, amp), o) in self
            .pairs()
            .iter()
            .zip(amplitudes.blocks[0].iter())
            .zip(out.blocks[0].iter_mut())
        {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let gap = pair.left.energies()[m] - pair.right.energies()[n];
                    o.resonant[(m_pos, n_pos)] += amp.resonant[(m_pos, n_pos)] * gap;
                }
            }
            if let (Some(oa), Some(aa)) = (o.antiresonant.as_mut(), amp.antiresonant.as_ref()) {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        let gap = pair.left.energies()[m] - pair.right.energies()[n];
                        oa[(m_pos, n_pos)] += aa[(m_pos, n_pos)] * gap;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The Jacobi step `z = r / (sign(Δε)·max(|Δε|, floor))` on both blocks
    /// (the unified solver's preconditioner).
    pub fn divide_by_denominators(
        &self,
        amplitudes: &Amplitude<c64>,
        floor: f64,
    ) -> Result<Amplitude<c64>> {
        amplitudes.check_layout(&self.system, "kernel_q::divide_by_denominators")?;
        let floored = |delta: f64| -> f64 {
            let magnitude = delta.abs().max(floor);
            if delta < 0.0 { -magnitude } else { magnitude }
        };
        let mut out = amplitudes.clone();
        for (pair, block) in self.pairs().iter().zip(out.blocks[0].iter_mut()) {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let d = floored(pair.left.energies()[m] - pair.right.energies()[n]);
                    block.resonant[(m_pos, n_pos)] /= d;
                }
            }
            if let Some(anti) = block.antiresonant.as_mut() {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        let d = floored(pair.left.energies()[m] - pair.right.energies()[n]);
                        anti[(m_pos, n_pos)] /= d;
                    }
                }
            }
        }
        Ok(out)
    }

    /// `scale · X` (complex scale).
    pub fn scaled(&self, amplitudes: &Amplitude<c64>, scale: c64) -> Result<Amplitude<c64>> {
        amplitudes.check_layout(&self.system, "kernel_q::scaled")?;
        let mut out = amplitudes.clone();
        for block in out.blocks[0].iter_mut() {
            for i in 0..block.resonant.nrows() {
                for j in 0..block.resonant.ncols() {
                    block.resonant[(i, j)] *= scale;
                }
            }
            if let Some(anti) = block.antiresonant.as_mut() {
                for i in 0..anti.nrows() {
                    for j in 0..anti.ncols() {
                        anti[(i, j)] *= scale;
                    }
                }
            }
        }
        Ok(out)
    }

    /// `max |X_mn − Y_mn|` over both blocks.
    pub fn max_abs_difference(&self, x: &Amplitude<c64>, y: &Amplitude<c64>) -> Result<f64> {
        x.check_layout(&self.system, "kernel_q::max_abs_difference")?;
        y.check_layout(&self.system, "kernel_q::max_abs_difference")?;
        let mut worst = 0.0f64;
        for (xb, yb) in x.blocks[0].iter().zip(y.blocks[0].iter()) {
            for i in 0..xb.resonant.nrows() {
                for j in 0..xb.resonant.ncols() {
                    let d = (xb.resonant[(i, j)] - yb.resonant[(i, j)]).norm();
                    if d.total_cmp(&worst).is_gt() {
                        worst = d;
                    }
                }
            }
            if let (Some(xa), Some(ya)) = (xb.antiresonant.as_ref(), yb.antiresonant.as_ref()) {
                for i in 0..xa.nrows() {
                    for j in 0..xa.ncols() {
                        let d = (xa[(i, j)] - ya[(i, j)]).norm();
                        if d.total_cmp(&worst).is_gt() {
                            worst = d;
                        }
                    }
                }
            }
        }
        Ok(worst)
    }

    /// `max |X_mn|` over both blocks.
    pub fn max_abs(&self, x: &Amplitude<c64>) -> Result<f64> {
        let zero = self.zeros();
        self.max_abs_difference(x, &zero)
    }

    /// `sqrt(Σ_k w_k Σ_mn |g_mn| |X_mn|²)` — the |g|-weighted Euclidean norm
    /// (the signed metric is indefinite across the two blocks).
    pub fn weighted_norm(&self, x: &Amplitude<c64>) -> Result<f64> {
        x.check_layout(&self.system, "kernel_q::weighted_norm")?;
        let mut acc = 0.0;
        for (pair, block) in self.pairs().iter().zip(x.blocks[0].iter()) {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let g = SignedOccupationMetric::<c64>::weight(pair, m, n).abs();
                    acc += pair.weight * g * block.resonant[(m_pos, n_pos)].norm_sqr();
                }
            }
            if let Some(anti) = &block.antiresonant {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        let g = SignedOccupationMetric::<c64>::weight(pair, m, n).abs();
                        acc += pair.weight * g * anti[(m_pos, n_pos)].norm_sqr();
                    }
                }
            }
        }
        Ok(acc.sqrt())
    }

    // -----------------------------------------------------------------------
    // metallic DFPT (theory §17.5): the same layout in the BAND-PAIR DENSITY
    // `δρ = g∘U`, which is the variable a metal can be solved in
    // -----------------------------------------------------------------------

    /// The smearing, or a typed error naming the caller — the metallic
    /// operators below are meaningless on an integer-filled system, and
    /// silently treating `Θ = f_max/Δε` there would hide the very refusal
    /// `BandBlock::new` exists to make.
    fn require_smearing(&self, what: &str) -> Result<FermiDiracSmearing> {
        self.smearing.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{what}: the band-pair density (δρ) operators of theory §17.5 need a Fermi–Dirac \
                 filling; this system carries integer occupations, whose loop is the amplitude (U) \
                 one"
            ))
        })
    }

    /// Does the `(m, n)` entry of the RESONANT rectangle carry an unknown of
    /// the metallic problem (17.15)?
    ///
    /// Unequally occupied pairs are split by the sign of `g_mn`. An equal
    /// fractional pair can carry a finite Fermi divided difference, including
    /// the derivative at coincident energies. Order it by the two `(k, band)`
    /// indices to represent it exactly once, with partner ownership exchanged
    /// under reversal of the pair. A partially occupied diagonal at Γ carries
    /// the separate occupation unknown subject to electron conservation.
    ///
    /// At integer filling `occ` and `virt` are disjoint and every entry of both
    /// rectangles has `|g| = f_max ≠ 0`, so nothing is ever masked and the
    /// unknown set is bitwise §2's.
    pub fn owns_resonant(&self, index: usize, m: usize, n: usize) -> bool {
        let pair = &self.pairs()[index];
        SignedOccupationMetric::<c64>::resonant_weight(pair, m, n) != 0.0
            || self.is_diagonal_unknown(index, m, n)
            || ((self.k_plus_q[index], m) > (index, n)
                && self.equal_fractional_pair(pair, m, n))
    }

    /// Is this slot the OCCUPATION unknown `δf_n` of theory (17.13)?
    ///
    /// **`m == n` is not the question.** At `q ≠ 0` the slot `(n, n)` joins
    /// band `n` at `k+q` to band `n` at `k` — two different states — and is an
    /// entirely ordinary pair with its own `g`, `Θ` and occupation-weighted
    /// multiplier. Only at `q = 0`, and only on a partially occupied band, is
    /// `(n, n)` a diagonal element of `δρ`, i.e. an occupation. Reading
    /// `m == n` as "diagonal" cost a `6%` violation of the `q ≠ 0` density
    /// image's Hermitian sector — the pair `(band 0 at k+q, band 0 at k)` took
    /// the occupation rule on one side of the `−q` partner map and the
    /// pair rule on the other, and the kernel refused the image mid-CG. This
    /// predicate is the single place that question is answered.
    ///
    /// [`Self::diagonal_bands`] is empty off `Γ` (theory (17.6)) and on the
    /// integer path, so this is `false` there by construction.
    pub fn is_diagonal_unknown(&self, index: usize, m: usize, n: usize) -> bool {
        m == n && self.diagonal_bands[index].binary_search(&n).is_ok()
    }

    /// The antiresonant rectangle owns `g_mn < 0` and the complementary
    /// ordering of equal fractional pairs at nonzero `q`.
    pub fn owns_antiresonant(&self, index: usize, m: usize, n: usize) -> bool {
        let pair = &self.pairs()[index];
        SignedOccupationMetric::<c64>::antiresonant_weight(pair, m, n) != 0.0
            || (self.stores_antiresonant()
                && (self.k_plus_q[index], m) < (index, n)
                && self.equal_fractional_pair(pair, m, n))
    }

    fn equal_fractional_pair(&self, pair: &KPair<c64>, m: usize, n: usize) -> bool {
        self.smearing.is_some_and(|smearing| {
            smearing
                .equal_fractional_ratio(
                    pair.left.energies()[m],
                    pair.left.occupations()[m],
                    pair.right.energies()[n],
                    pair.right.occupations()[n],
                )
                .is_some()
        })
    }

    /// `1/Θ_mn` for one slot (theory (17.12)); on the diagonal `(n, n)` this is
    /// `1/Θ_nn = −1/(∂f/∂ε)` by the smooth limit (17.10), reached through the
    /// SAME expression, so no branch is needed here.
    fn slot_inverse_ratio(
        smearing: &FermiDiracSmearing,
        pair: &KPair<c64>,
        m: usize,
        n: usize,
    ) -> f64 {
        smearing.inverse_ratio(
            pair.left.energies()[m],
            pair.left.occupations()[m],
            pair.right.energies()[n],
            pair.right.occupations()[n],
        )
    }

    /// `slot_inverse_ratio` (private, so named rather than linked) against
    /// this system's own smearing — the
    /// stiffness `1/Θ` the `D(q)` assembly needs for the energy-weighted
    /// density (17.18).
    pub fn inverse_ratio_at(&self, index: usize, m: usize, n: usize) -> Result<f64> {
        let smearing = self.require_smearing("kernel_q::inverse_ratio_at")?;
        Ok(Self::slot_inverse_ratio(
            &smearing,
            &self.pairs()[index],
            m,
            n,
        ))
    }

    /// FALSIFIER SWITCH (gate 6, theory §17.6): drop the occupation response
    /// from the problem — no diagonal unknowns, hence `δf ≡ 0`, hence no `δf`
    /// term in `P^b` or `W^b` and no `δN = 0` constraint.
    ///
    /// **This produces a WRONG `D(q)` for a metal, on purpose.** It exists so
    /// the gates can show that `D(0)` MOVES by a measurable amount and misses
    /// the finite-difference `d²A/dR²` without it: if it did not, the fixture
    /// would not be metallic enough for the enabled numbers to prove anything.
    /// The ASR and the Hermiticity of `D(q)` do NOT move — the restricted
    /// problem is still a consistent variational one (theory §17.6, corrected
    ///), and the gate asserts that they stay at round-off rather
    /// than reading their survival as evidence. Every solve run through a
    /// system in this state carries a `WARNING [cpscf]` line saying so.
    #[must_use]
    pub fn without_occupation_response(mut self) -> Self {
        self.occupation_response = false;
        for bands in self.diagonal_bands.iter_mut() {
            bands.clear();
        }
        self.diagonal_norm2 = 0.0;
        self
    }

    /// Whether the occupation response is live (`false` only after
    /// [`Self::without_occupation_response`]).
    pub fn occupation_response_enabled(&self) -> bool {
        self.occupation_response
    }

    /// `δP_q(k) = w_k C(k+q) δρ C(k)ᴴ` — the density image of the BAND-PAIR
    /// DENSITY, with NO occupation weight (theory (17.12): `δρ` already carries
    /// the `g` that [`Self::delta_density`] multiplies in).
    ///
    /// At `q = 0` the unstored antiresonant half is the Hermitian partner, so
    /// each off-diagonal unknown is placed twice (`δρ_mn` and its conjugate)
    /// and each DIAGONAL unknown exactly once — placing `δf_n` twice would
    /// double the occupation response, which is the one place this differs
    /// structurally from the integer image.
    pub fn metal_delta_density(&self, rho: &Amplitude<c64>) -> Result<Density<c64>> {
        rho.check_layout(&self.system, "kernel_q::metal_delta_density")?;
        let embed = !self.stores_antiresonant();
        let mut blocks = Vec::with_capacity(self.pairs().len());
        for (index, (pair, amp)) in self.pairs().iter().zip(rho.blocks[0].iter()).enumerate() {
            let mut band = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &mm) in pair.left.virtuals().iter().enumerate() {
                    if !self.owns_resonant(index, mm, n) {
                        continue;
                    }
                    let value = amp.resonant[(m_pos, n_pos)];
                    band[(mm, n)] += value;
                    if embed && !self.is_diagonal_unknown(index, mm, n) {
                        band[(n, mm)] += value.conj();
                    }
                }
            }
            if let Some(anti) = &amp.antiresonant {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &mm) in pair.left.occupied().iter().enumerate() {
                        if !self.owns_antiresonant(index, mm, n) {
                            continue;
                        }
                        band[(mm, n)] += anti[(m_pos, n_pos)];
                    }
                }
            }
            let dp = if embed {
                hermitian_band_density(pair.left.coefficients(), &band, pair.weight)?
            } else {
                let cm = complex_mul(pair.left.coefficients(), &band)?;
                let mut dp = mul_adjoint(&cm, pair.right.coefficients())?;
                for i in 0..dp.nrows() {
                    for j in 0..dp.ncols() {
                        dp[(i, j)] *= pair.weight;
                    }
                }
                dp
            };
            blocks.push(dp);
        }
        Ok(Density::k_stacked(blocks))
    }

    /// `(A δρ)_mn = (1/Θ_mn) δρ_mn + [C(k+q)ᴴ K_q[δP(δρ)](k) C(k)]_mn`, with
    /// every slot that is not an unknown SET TO ZERO — theory (17.12)/(17.15).
    ///
    /// The masking is what makes `A` the operator of the SUBSPACE the unknowns
    /// live in: a pair with `Θ = 0` is infinitely stiff, so its equation is
    /// `δρ = 0` and not something CG should chase, and the `g < 0` half of the
    /// resonant rectangle at `q = 0` is the Hermitian partner of a slot that is
    /// already an unknown. At integer filling no slot is ever masked.
    pub fn metal_operator_apply(
        &self,
        kernel: &mut dyn FnMut(&Density<c64>) -> Result<Density<c64>>,
        rho: &Amplitude<c64>,
    ) -> Result<Amplitude<c64>> {
        let smearing = self.require_smearing("kernel_q::metal_operator_apply")?;
        let density = self.metal_delta_density(rho)?;
        let image = kernel(&density)?;
        let mut out = self.project(image.k_blocks(0)?, c64::new(1.0, 0.0))?;
        for (index, ((pair, amp), o)) in self
            .pairs()
            .iter()
            .zip(rho.blocks[0].iter())
            .zip(out.blocks[0].iter_mut())
            .enumerate()
        {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    if self.owns_resonant(index, m, n) {
                        let inverse = Self::slot_inverse_ratio(&smearing, pair, m, n);
                        o.resonant[(m_pos, n_pos)] += amp.resonant[(m_pos, n_pos)] * inverse;
                    } else {
                        o.resonant[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                    }
                }
            }
            if let (Some(oa), Some(aa)) = (o.antiresonant.as_mut(), amp.antiresonant.as_ref()) {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        if self.owns_antiresonant(index, m, n) {
                            let inverse = Self::slot_inverse_ratio(&smearing, pair, m, n);
                            oa[(m_pos, n_pos)] += aa[(m_pos, n_pos)] * inverse;
                        } else {
                            oa[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// The metallic Jacobi step `z = Θ ∘ r`, evaluated as a DIVISION by
    /// `1/Θ` (theory §17.5, and [`FermiDiracSmearing::inverse_ratio`] for why
    /// the division rather than the multiplication the prose names): at integer
    /// filling `1/Θ = Δε/f_max` and `r/(Δε/f_max)` is bitwise `f_max·(r/Δε)`,
    /// the §2 step scaled by the power of two of theory §17.7.
    ///
    /// No floor: `1/Θ ≥ 4kT/f_max > 0` on every unknown by the bound (17.11),
    /// which is exactly the statement that the metallic path has no
    /// ill-conditioned denominator to protect against. Slots that are not
    /// unknowns are zeroed, so the search directions stay in the subspace.
    ///
    /// # The `δN = 0` constraint is eliminated HERE, not by `Π` afterwards
    ///
    /// The preconditioned direction must satisfy the constraint, and there are
    /// two ways to make it: apply the `⟨,⟩_w`-orthogonal projector `Π` to
    /// `Θ∘r`, or eliminate the constraint IN the preconditioner,
    ///
    /// ```text
    ///     z = Θ∘r − (Θ∘1_diag)·λ,   λ = ⟨1_diag, Θ∘r⟩_w / ⟨1_diag, Θ∘1_diag⟩_w.
    /// ```
    ///
    /// Both give `⟨1_diag, z⟩_w = 0`, and both are symmetric and positive
    /// definite on the subspace (the second is the Schur complement
    /// `Θ − Θ1(1ᵀΘ1)⁻¹1ᵀΘ`, whose only null direction is `1_diag` itself,
    /// which the subspace excludes). They are NOT equally usable. `Π` subtracts
    /// the SAME shift from every diagonal slot, and the diagonal slots of a
    /// metal span an enormous range of stiffness: a band `20 kT` above `μ` has
    /// `Θ_nn` ten orders below a Fermi-surface band's, so a shift sized for the
    /// soft slots multiplies by `1/Θ = 5e7` in the operator image. Measured on
    /// the dimerized-Li fixture: the first CG curvature came out `6.3e5` with
    /// `α = 1.7e-8` — an entire iteration spent undoing the projector — and the
    /// solve then failed on a negative curvature at step 12.
    ///
    /// The elimination form shifts each slot by `Θ_nn·λ`, i.e. in proportion to
    /// its own softness, and the stiff slots are untouched. Its normalisation
    /// `⟨1_diag, Θ∘1_diag⟩_w = Σ_nk w_k Θ_nk` is exactly `D_F`, the smeared
    /// Fermi-level density of states of (17.7), and `λ` is the `δμ` of
    /// (17.7)–(17.8): de Gironcoli's closed-form Fermi-level shift IS the right
    /// preconditioner for the constrained problem, which is the same
    /// unification theory §17.5 makes between the occupation response and the
    /// first-order equation.
    pub fn metal_precondition(&self, residual: &Amplitude<c64>) -> Result<Amplitude<c64>> {
        let smearing = self.require_smearing("kernel_q::metal_precondition")?;
        residual.check_layout(&self.system, "kernel_q::metal_precondition")?;
        let mut out = residual.clone();
        for (index, (pair, block)) in self
            .pairs()
            .iter()
            .zip(out.blocks[0].iter_mut())
            .enumerate()
        {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    if self.owns_resonant(index, m, n) {
                        block.resonant[(m_pos, n_pos)] /=
                            Self::slot_inverse_ratio(&smearing, pair, m, n);
                    } else {
                        block.resonant[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                    }
                }
            }
            if let Some(anti) = block.antiresonant.as_mut() {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        if self.owns_antiresonant(index, m, n) {
                            anti[(m_pos, n_pos)] /= Self::slot_inverse_ratio(&smearing, pair, m, n);
                        } else {
                            anti[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                        }
                    }
                }
            }
        }
        if self.diagonal_norm2 == 0.0 {
            // No constraint, hence no elimination — and, at integer filling,
            // no departure from the §2 Jacobi step at all.
            return Ok(out);
        }
        let mut numerator = 0.0f64;
        let mut fermi_dos = 0.0f64;
        for (index, pair) in self.pairs().iter().enumerate() {
            for &n in self.diagonal_bands[index].iter() {
                let (m_pos, n_pos) = self.diagonal_slot(pair, n)?;
                numerator += pair.weight * out.blocks[0][index].resonant[(m_pos, n_pos)].re;
                fermi_dos += pair.weight * smearing.diagonal_ratio(pair.right.energies()[n]);
            }
        }
        if !(fermi_dos > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "kernel_q::metal_precondition: the Fermi-level density of states is {fermi_dos} \
                 Eh⁻¹ although {} diagonal (occupation) unknowns are live. Θ_nn > 0 on every \
                 partially occupied band by theory (17.10), so this means the band's occupation \
                 and the smearing model have come apart",
                self.diagonal_bands.iter().map(Vec::len).sum::<usize>()
            )));
        }
        let lambda = numerator / fermi_dos;
        for (index, pair) in self.pairs().iter().enumerate() {
            for &n in self.diagonal_bands[index].iter() {
                let (m_pos, n_pos) = self.diagonal_slot(pair, n)?;
                let theta = smearing.diagonal_ratio(pair.right.energies()[n]);
                out.blocks[0][index].resonant[(m_pos, n_pos)] -= c64::new(theta * lambda, 0.0);
            }
        }
        Ok(out)
    }

    /// Zero every slot that is not an unknown — the RHS's projection onto the
    /// subspace [`Self::metal_operator_apply`] works in.
    pub fn metal_mask(&self, x: &mut Amplitude<c64>) -> Result<()> {
        x.check_layout(&self.system, "kernel_q::metal_mask")?;
        for (index, (pair, block)) in self.pairs().iter().zip(x.blocks[0].iter_mut()).enumerate() {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    if !self.owns_resonant(index, m, n) {
                        block.resonant[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                    }
                }
            }
            if let Some(anti) = block.antiresonant.as_mut() {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                        if !self.owns_antiresonant(index, m, n) {
                            anti[(m_pos, n_pos)] = c64::new(0.0, 0.0);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `⟨1_diag, x⟩_w = Σ_k w_k Σ_{n partial} Re(x_nn)` — the electron-count
    /// functional of theory (17.15). `Σ_nk w_k δf_nk` when `x` is a solution.
    pub fn metal_electron_count(&self, x: &Amplitude<c64>) -> Result<f64> {
        x.check_layout(&self.system, "kernel_q::metal_electron_count")?;
        let mut total = 0.0f64;
        for (index, (pair, block)) in self.pairs().iter().zip(x.blocks[0].iter()).enumerate() {
            for &n in self.diagonal_bands[index].iter() {
                let (m_pos, n_pos) = self.diagonal_slot(pair, n)?;
                total += pair.weight * block.resonant[(m_pos, n_pos)].re;
            }
        }
        Ok(total)
    }

    /// The `δN = 0` projector `Π x = x − 1_diag ⟨1_diag, x⟩_w/⟨1_diag,1_diag⟩_w`
    /// of theory (17.15), applied in place; returns the removed component.
    ///
    /// The IDENTITY when there are no diagonal unknowns — a gapped system, an
    /// integer-filled one, or any `q ≠ 0` — which is what keeps the reduction
    /// of §17.7 bit-exact: an empty constraint has no multiplier and no
    /// projector.
    pub fn metal_project(&self, x: &mut Amplitude<c64>) -> Result<f64> {
        if self.diagonal_norm2 == 0.0 {
            return Ok(0.0);
        }
        x.check_layout(&self.system,"metallic real occupation projection")?;
        for (index,(pair,block)) in self.pairs().iter().zip(x.blocks[0].iter_mut()).enumerate() {
            for &n in &self.diagonal_bands[index] {
                let (m_pos,n_pos)=self.diagonal_slot(pair,n)?;
                block.resonant[(m_pos,n_pos)].im=0.0;
            }
        }
        let shift = self.metal_electron_count(x)? / self.diagonal_norm2;
        for (index, (pair, block)) in self.pairs().iter().zip(x.blocks[0].iter_mut()).enumerate() {
            for &n in self.diagonal_bands[index].iter() {
                let (m_pos, n_pos) = self.diagonal_slot(pair, n)?;
                block.resonant[(m_pos, n_pos)] -= c64::new(shift, 0.0);
            }
        }
        Ok(shift)
    }

    /// Position of band `n`'s diagonal slot inside the resonant rectangle.
    /// A partial band is in BOTH index lists by construction, so this cannot
    /// fail on a well-formed system; it is a typed error rather than a panic
    /// because the lists are public and a caller could hand in a band that is
    /// not partial.
    fn diagonal_slot(&self, pair: &KPair<c64>, n: usize) -> Result<(usize, usize)> {
        let m_pos = pair.left.virtuals().iter().position(|&b| b == n);
        let n_pos = pair.right.occupied().iter().position(|&b| b == n);
        match (m_pos, n_pos) {
            (Some(m_pos), Some(n_pos)) => Ok((m_pos, n_pos)),
            _ => Err(GxtbError::InvalidInput(format!(
                "kernel_q: band {n} carries a diagonal (occupation) unknown but is not in both \
                 the occupied and the virtual index list; a partially occupied band is in both by \
                 construction (theory §17.5)"
            ))),
        }
    }

    /// `⟨X,Y⟩_w = Σ_k w_k Σ_mn Re(conj(X_mn) Y_mn)` — the PLAIN Brillouin-zone
    /// weighted inner product, which is the metric of the `δρ` variable
    /// (theory §17.5).
    ///
    /// No `g`. §2's caveat that the signed metric is indefinite once the
    /// antiresonant block exists is a property of the `U` parametrisation: in
    /// `δρ` the operator `Θ⁻¹ + K̃` is symmetric POSITIVE DEFINITE here, with a
    /// spectrum bounded below by `4kT/f_max`, so `√⟨r,r⟩_w` is a real number
    /// and PCG applies unchanged.
    ///
    /// The loop order is [`SignedOccupationMetric::inner`]'s, term for term:
    /// with `δρ = g∘U` the products `(g·x_U)·y` and `x_δρ·y` are the same
    /// floating-point number, so at integer filling every CG scalar is bitwise
    /// the amplitude loop's (theory §17.7).
    ///
    /// # The multiplicity factor, and the gate that forced it
    ///
    /// The sum runs over MATRIX ELEMENTS of `δρ`, not over storage slots, and
    /// at `q = 0` those are not the same thing: the antiresonant half is not
    /// stored, so an OFF-DIAGONAL slot stands for the two elements `(m,n)` and
    /// `(n,m)` (the Hermitian partner [`Self::metal_delta_density`] places),
    /// while a DIAGONAL slot — the occupation unknown — stands for exactly one.
    /// The slot therefore carries the weight `2` off the diagonal and `1` on
    /// it.
    ///
    /// **This is not bookkeeping: without it the operator is not self-adjoint.**
    /// The kernel term of `⟨x, Ay⟩` is `Tr[δP(x)ᴴ K[δP(y)]]`, in which every
    /// off-diagonal element appears twice and every diagonal one once. Weighting
    /// all slots equally makes the `diagonal→off-diagonal` and
    /// `off-diagonal→diagonal` couplings differ by a factor of two, `A` is then
    /// not symmetric in `⟨,⟩_w`, and PCG does not converge — measured on the
    /// gapped LiH control the moment its `μ` came within `30 kT` of a band
    /// edge and the first diagonal unknowns appeared: the relative residual ran
    /// `2.5 → 2.8e2 → 9.9e3` instead of decreasing. At integer filling there
    /// are no diagonal slots, the factor is a UNIFORM `2`, and every CG scalar
    /// is a ratio — which is why the amplitude loop never saw this.
    pub fn plain_inner(&self, x: &Amplitude<c64>, y: &Amplitude<c64>) -> Result<f64> {
        x.check_layout(&self.system, "kernel_q::plain_inner")?;
        y.check_layout(&self.system, "kernel_q::plain_inner")?;
        // At `q ≠ 0` both halves are stored, so every slot is one element.
        let embed = !self.stores_antiresonant();
        let mut total: Option<f64> = None;
        for (index, (pair, (xb, yb))) in self
            .pairs()
            .iter()
            .zip(x.blocks[0].iter().zip(y.blocks[0].iter()))
            .enumerate()
        {
            let mut acc = 0.0f64;
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let multiplicity = if embed && !self.is_diagonal_unknown(index, m, n) {
                        2.0
                    } else {
                        1.0
                    };
                    acc += multiplicity
                        * <c64 as ResponseScalar>::real_product(
                            xb.resonant[(m_pos, n_pos)],
                            yb.resonant[(m_pos, n_pos)],
                        );
                }
            }
            if let (Some(xa), Some(ya)) = (xb.antiresonant.as_ref(), yb.antiresonant.as_ref()) {
                for n_pos in 0..pair.right.virtuals().len() {
                    for m_pos in 0..pair.left.occupied().len() {
                        acc += <c64 as ResponseScalar>::real_product(
                            xa[(m_pos, n_pos)],
                            ya[(m_pos, n_pos)],
                        );
                    }
                }
            }
            let value = pair.weight * acc;
            total = Some(match total {
                None => value,
                Some(previous) => previous + value,
            });
        }
        Ok(total.unwrap_or(0.0))
    }

    /// `√⟨X,X⟩_w` — the residual measure of the metallic loop.
    pub fn plain_norm(&self, x: &Amplitude<c64>) -> Result<f64> {
        Ok(self.plain_inner(x, x)?.sqrt())
    }

    /// The self-adjointness / curvature probe of `D + K̃` in the signed
    /// metric — the unified solver's `conformance`, in the `(k+q, k)` layout.
    pub fn conformance(
        &self,
        kernel: &mut dyn FnMut(&Density<c64>) -> Result<Density<c64>>,
        x: &Amplitude<c64>,
        y: &Amplitude<c64>,
    ) -> Result<ConformanceReport> {
        let metric = self.system.metric();
        let ax = self.operator_apply(kernel, x)?;
        let ay = self.operator_apply(kernel, y)?;
        let x_ay = metric.inner(x, &ay)?;
        let ax_y = metric.inner(&ax, y)?;
        let scale = x_ay.abs().max(ax_y.abs()).max(f64::MIN_POSITIVE);
        Ok(ConformanceReport {
            x_ay,
            ax_y,
            relative_asymmetry: (x_ay - ax_y).abs() / scale,
            curvature_x: metric.inner(x, &ax)?,
            curvature_y: metric.inner(y, &ay)?,
        })
    }

    /// A probe amplitude in the physical (q-symmetric) sector: the first
    /// conjugate-gradient direction `X = D⁻¹ Ψ(W)` of a synthetic
    /// complex-symmetric q-modulated operator `W(T) = A(T) + e^{+iq·T} A(−T)ᵀ`
    /// with deterministic pseudo-random complex blocks `A` (`seed`), `Ψ` the
    /// projection [`Self::project`]. Its density image satisfies
    /// `b(−T)ᵀ = e^{−iq·T} b(T)` to round-off (module docs).
    /// The METALLIC sibling of [`Self::synthetic_symmetric_amplitude`]: the
    /// same q-symmetric probe, preconditioned with `Θ∘` instead of `1/Δε`,
    /// restricted to the unknown set and projected onto the `δN = 0` subspace
    /// — so it is an element of the space `Θ⁻¹ + K̃` acts on, and its density
    /// image is in the Hermitian sector the kernel is defined on.
    ///
    /// The imaginary part of the DIAGONAL slots is dropped: those unknowns are
    /// occupations, which are real by construction. That is a statement about
    /// the space the probe is drawn from, not a projection applied to a
    /// computed answer — the solver never does this, and reports
    /// `max |Im δρ_nn|` instead.
    pub fn synthetic_metal_amplitude(
        &self,
        layout: &PhasedLayout,
        seed: u64,
    ) -> Result<Amplitude<c64>> {
        let projected = self.synthetic_projection(layout, seed)?;
        let mut probe = self.metal_precondition(&projected)?;
        for (index, (pair, block)) in self
            .pairs()
            .iter()
            .zip(probe.blocks[0].iter_mut())
            .enumerate()
        {
            for &n in self.diagonal_bands[index].iter() {
                let (m_pos, n_pos) = self.diagonal_slot(pair, n)?;
                block.resonant[(m_pos, n_pos)] = c64::new(block.resonant[(m_pos, n_pos)].re, 0.0);
            }
        }
        self.metal_mask(&mut probe)?;
        self.metal_project(&mut probe)?;
        Ok(probe)
    }

    pub fn synthetic_symmetric_amplitude(
        &self,
        layout: &PhasedLayout,
        seed: u64,
    ) -> Result<Amplitude<c64>> {
        let projected = self.synthetic_projection(layout, seed)?;
        self.divide_by_denominators(
            &projected,
            ResponseSolverConfig::DEFAULT.preconditioner_floor,
        )
    }

    /// The shared construction of the two synthetic probes: `Ψ(W)` for the
    /// q-symmetric operator `W(T) = A(T) + e^{+iq·T}A(−T)ᵀ` with deterministic
    /// pseudo-random blocks `A`.
    fn synthetic_projection(&self, layout: &PhasedLayout, seed: u64) -> Result<Amplitude<c64>> {
        let n = layout.nao();
        let mut state = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x2545_F491_4F6C_DD1D);
        let mut next = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut a = PhasedHomeRow::zeros(layout);
        for cell in 0..layout.cells() {
            for i in 0..n {
                for j in 0..n {
                    a.set(cell, i, j, c64::new(next(), next()));
                }
            }
        }
        let mut w = a.q_partner();
        w.add_scaled_assign(&a, c64::new(1.0, 0.0))?;
        let stack: Vec<Mat<c64>> = self.kpoints.iter().map(|&k| w.fold(k)).collect();
        self.project(&stack, c64::new(1.0, 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The polar LiH chain of the field module (lattice constant 8 bohr along
    /// x, vacuum in y/z): two atoms, an insulator, nonzero atomic dipoles and
    /// quadrupoles, every production sector active.
    fn lithium_hydride_chain() -> Molecule {
        let a = 8.0_f64;
        let vacuum = 16.0_f64;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [3.0, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("LiH chain")
        .with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    }

    struct Fixture {
        options: GeneratedScfOptions,
        state: GeneratedScfState,
        supercell: Molecule,
        replication: [usize; 3],
        ground: BlochGroundState,
    }

    fn fixture(replication: [usize; 3]) -> Fixture {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(&lithium_hydride_chain(), replication)
                .expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");
        Fixture {
            options,
            state,
            supercell: supercell.molecule,
            replication,
            ground,
        }
    }

    fn kernel(fx: &mut Fixture, q: [f64; 3]) -> RouteBKernel {
        RouteBKernel::build(
            &mut fx.state,
            &fx.supercell,
            fx.replication,
            &fx.options,
            &fx.ground,
            q,
        )
        .expect("Route B kernel")
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    fn random_family(layout: &PhasedLayout, seed: u64, complex: bool, scale: f64) -> PhasedHomeRow {
        let mut rng = Lcg(seed);
        let mut family = PhasedHomeRow::zeros(layout);
        for cell in 0..layout.cells() {
            for i in 0..layout.nao() {
                for j in 0..layout.nao() {
                    let re = scale * rng.next();
                    let im = if complex { scale * rng.next() } else { 0.0 };
                    family.set(cell, i, j, c64::new(re, im));
                }
            }
        }
        family
    }

    /// `½(A + q_partner(A))` — a family in the physical sector.
    fn q_symmetrized(a: &PhasedHomeRow) -> PhasedHomeRow {
        let mut x = a.q_partner();
        x.add_scaled_assign(a, c64::new(1.0, 0.0)).unwrap();
        x.scale_assign(c64::new(0.5, 0.0));
        x
    }

    fn max_block_difference(a: &PhasedHomeRow, b: &PhasedHomeRow) -> f64 {
        let mut worst = 0.0f64;
        for cell in 0..a.cells() {
            for i in 0..a.nao() {
                for j in 0..a.nao() {
                    let d = (a.get(cell, i, j) - b.get(cell, i, j)).norm();
                    if d.total_cmp(&worst).is_gt() {
                        worst = d;
                    }
                }
            }
        }
        worst
    }

    /// THE REFERENCE of gate (ii): the production supercell kernel on the real
    /// and imaginary parts of the MODULATED density, recombined, home rows.
    fn supercell_reference(fx: &mut Fixture, b: &PhasedHomeRow) -> PhasedHomeRow {
        let (re, im) = b.to_supercell();
        let n = re.nrows();
        let mut asym = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                asym = asym.max((re[(i, j)] - re[(j, i)]).abs());
                asym = asym.max((im[(i, j)] - im[(j, i)]).abs());
            }
        }
        assert!(
            asym <= 1.0e-12 * b.max_abs().max(1.0e-300),
            "the reference needs a symmetric modulated density (asymmetry {asym:.3e}): the \
             Re/Im split is legitimate only there"
        );
        let state = &fx.state.electronic_state;
        let k_re =
            cpscf_analytic_kernel_apply(state, &mut fx.state.scc_potential, &fx.options, &re)
                .expect("production kernel (Re)");
        let k_im =
            cpscf_analytic_kernel_apply(state, &mut fx.state.scc_potential, &fx.options, &im)
                .expect("production kernel (Im)");
        PhasedHomeRow::from_supercell_home_rows(b.layout(), &k_re, &k_im).expect("home rows")
    }

    fn assert_all_sectors(summary: SectorSummary) {
        eprintln!("q-phased kernel sectors: {summary:?}");
        assert!(
            summary.charge && summary.d4 && summary.aes,
            "a Coulomb sector is missing: {summary:?}"
        );
        assert!(
            summary.exchange_direct && summary.exchange_lambda && summary.exchange_vsh,
            "an exchange channel is missing: {summary:?}"
        );
    }

    /// GATE (i): at `q = 0` the phased pipeline IS the production kernel. Run
    /// on a `[3,1,1]` torus so the fold / inverse fold pass through a complex
    /// `k = ⅓` even though every `e^{iq·T}` is 1 — a real, symmetric,
    /// translation-covariant density image, compared to the production
    /// supercell kernel's home rows to `1e-12` of its scale, both in real
    /// space and through the k-stack entry point.
    #[test]
    fn gate_i_the_gamma_point_reproduces_the_production_kernel() {
        let mut fx = fixture([3, 1, 1]);
        let kq = kernel(&mut fx, [0.0, 0.0, 0.0]);
        assert_all_sectors(kq.summary());
        eprintln!(
            "q=0 build: charge-Hessian self check {:.3e}, block-circulant defect {:.3e}",
            kq.self_check_defect(),
            kq.covariance_defect()
        );
        let layout = kq.layout().clone();
        let b = q_symmetrized(&random_family(&layout, 5, false, 1.0e-2));
        assert!(b.max_imag() == 0.0);
        let mine = kq.apply_home_row(&b).expect("K_q at q = 0");
        let reference = supercell_reference(&mut fx, &b);
        let scale = reference.max_abs();
        let worst = max_block_difference(&mine, &reference);
        // Through the k stack: δP(k) = w_k b_q(k); the output is δF_q(k).
        let stack: Vec<Mat<c64>> = kq
            .kpoints()
            .iter()
            .map(|&k| {
                let mut block = b.fold(k);
                for i in 0..block.nrows() {
                    for j in 0..block.ncols() {
                        block[(i, j)] *= 1.0 / kq.kpoints().len() as f64;
                    }
                }
                block
            })
            .collect();
        let image = kq.apply(&Density::k_stacked(stack)).expect("k-stack apply");
        let back =
            PhasedHomeRow::from_bloch_stack(&layout, image.k_blocks(0).unwrap(), kq.kpoints())
                .expect("inverse fold");
        // `from_bloch_stack` sums without weights, so divide by N here.
        let mut back_scaled = back;
        back_scaled.scale_assign(c64::new(1.0 / kq.kpoints().len() as f64, 0.0));
        let worst_stack = max_block_difference(&back_scaled, &reference);
        eprintln!(
            "GATE (i) q=0: worst |K_q − production| = {worst:.3e} (real space), {worst_stack:.3e} \
             (k stack), scale {scale:.3e}, imaginary residue {:.3e}",
            mine.max_imag()
        );
        assert!(scale > 1.0e-6, "vacuous: the kernel image vanished");
        assert!(
            worst <= 1.0e-12 * scale,
            "q = 0 disagrees with production: {worst:.3e}"
        );
        assert!(
            worst_stack <= 1.0e-12 * scale,
            "k-stack path: {worst_stack:.3e}"
        );
        assert!(mine.max_imag() <= 1.0e-13 * scale);
    }

    /// GATE (i) PER SECTOR at `q = 0` on `[2,1,1]`: every sector of the phased
    /// pipeline against the production sector function it phase-folds —
    /// charge + D4, AES, and the three exchange channels (direct, OFX λ
    /// response, VSH) — so a disagreement names its sector.
    #[test]
    fn gate_i_each_sector_reproduces_its_production_counterpart_at_gamma() {
        use crate::hessian::cpscf_kernel_aes::analytic_aes_charge_dipole_quadrupole_kernel;
        let mut fx = fixture([2, 1, 1]);
        let kq = kernel(&mut fx, [0.0, 0.0, 0.0]);
        assert_all_sectors(kq.summary());
        let layout = kq.layout().clone();
        let b = q_symmetrized(&random_family(&layout, 9, false, 1.0e-2));
        let (dp, _) = b.to_supercell();
        let population = b
            .dual_population(kq.overlap_blocks(), &kq.ao_shell, kq.nshell)
            .unwrap();
        let dq: Vec<c64> = population.iter().map(|p| -*p).collect();
        let options = fx.options.clone();
        let home = |m: &Matrix| -> PhasedHomeRow {
            let zero = Matrix::zeros(m.nrows(), m.ncols());
            PhasedHomeRow::from_supercell_home_rows(&layout, m, &zero).unwrap()
        };
        // Absolute deviations are read against the KERNEL's scale (the largest
        // sector): the production reference of the OFX λ channel is a
        // difference of two O(1) exchange builds, so its own scale (`3e-6`) is
        // round-off-limited and no yardstick.
        let mut worst_absolute = 0.0f64;
        let mut kernel_scale = 0.0f64;
        let mut report = |label: &str, mine: &PhasedHomeRow, reference: &PhasedHomeRow| {
            let scale = reference.max_abs();
            let worst = max_block_difference(mine, reference);
            eprintln!(
                "sector {label:<10}: worst |mine − production| = {worst:.3e}, sector scale \
                 {scale:.3e} (rel {:.3e})",
                worst / scale.max(1.0e-300)
            );
            assert!(scale > 1.0e-9, "sector {label} is vacuous");
            worst_absolute = worst_absolute.max(worst);
            kernel_scale = kernel_scale.max(scale);
        };
        let state = &fx.state.electronic_state;
        let potential = &mut fx.state.scc_potential;

        // AES (needs the mutable cache handle), step by step: moments,
        // potentials, Fock.
        let aes_reference = analytic_aes_charge_dipole_quadrupole_kernel(potential, &dp).unwrap();
        let aes = kq.aes.as_ref().unwrap();
        let mine_aes = kq.apply_aes(aes, &b, &dq).unwrap();
        report("aes", &mine_aes, &home(&aes_reference));
        {
            let nat_super = potential.molecule.len();
            let nshell_super = potential.shell_atoms.len();
            let dq_super = mulliken_shell_charges(
                &vec![0.0; nshell_super],
                &dp,
                &potential.overlap,
                &potential.ao_shell,
            )
            .unwrap();
            let dq_atom_super =
                crate::scf::mulliken_atomic_charges(&dq_super, &potential.shell_atoms, nat_super)
                    .unwrap();
            let production_moments = crate::integrals::build_aes_atomic_multipoles(
                potential.aes_multipole_parameters.as_ref().unwrap(),
                &potential.molecule,
                &potential.shells,
                potential.aes_moment_block_cache.as_ref().unwrap(),
                &dp,
                &dq_atom_super,
            )
            .unwrap();
            let mine_moments = kq.aes_moments(aes, &b, &dq);
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for atom in 0..kq.nat {
                worst = worst
                    .max((mine_moments.charges[atom].re - production_moments.charges[atom]).abs());
                for axis in 0..3 {
                    let d = (mine_moments.dipoles[atom][axis].re
                        - production_moments.dipoles[atom][axis])
                        .abs();
                    worst = worst.max(d);
                    scale = scale.max(production_moments.dipoles[atom][axis].abs());
                    for col in 0..3 {
                        let d = (mine_moments.quadrupoles[atom][axis][col].re
                            - production_moments.quadrupoles[atom][axis][col])
                            .abs();
                        worst = worst.max(d);
                        scale = scale.max(production_moments.quadrupoles[atom][axis][col].abs());
                    }
                }
            }
            eprintln!("  aes moments: worst {worst:.3e}, scale {scale:.3e}");
            assert!(
                scale > 1.0e-6 && worst <= 1.0e-13 * scale,
                "AES moments: {worst:.3e}"
            );
            // Potentials from the PRODUCTION moments through my map vs production.
            let positions: Vec<[f64; 3]> = potential
                .molecule
                .atoms()
                .iter()
                .map(|a| a.position)
                .collect();
            let production_potential =
                crate::formula::multipole::aes_atomic_multipole_energy_potential_periodic(
                    &positions,
                    &production_moments,
                    potential.molecule.cell().unwrap(),
                    true,
                )
                .unwrap();
            let zero = c64::new(0.0, 0.0);
            let moments_from_production = AesMoments {
                charges: (0..kq.nat)
                    .map(|a| c64::new(production_moments.charges[a], 0.0))
                    .collect(),
                dipoles: (0..kq.nat)
                    .map(|a| {
                        let mut out = [zero; 3];
                        for axis in 0..3 {
                            out[axis] = c64::new(production_moments.dipoles[a][axis], 0.0);
                        }
                        out
                    })
                    .collect(),
                quadrupoles: (0..kq.nat)
                    .map(|a| {
                        let mut out = [[zero; 3]; 3];
                        for r in 0..3 {
                            for c in 0..3 {
                                out[r][c] = c64::new(production_moments.quadrupoles[a][r][c], 0.0);
                            }
                        }
                        out
                    })
                    .collect(),
            };
            let mine_potentials = kq.aes_potentials(aes, &moments_from_production).unwrap();
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for atom in 0..kq.nat {
                worst = worst.max(
                    (mine_potentials.charge[atom].re - production_potential.charge_potential[atom])
                        .abs(),
                );
                scale = scale.max(production_potential.charge_potential[atom].abs());
                for axis in 0..3 {
                    worst = worst.max(
                        (mine_potentials.dipole[atom][axis].re
                            - production_potential.dipole_potential[atom][axis])
                            .abs(),
                    );
                    scale = scale.max(production_potential.dipole_potential[atom][axis].abs());
                    for col in 0..3 {
                        worst = worst.max(
                            (mine_potentials.quadrupole[atom][axis][col].re
                                - production_potential.quadrupole_potential[atom][axis][col])
                                .abs(),
                        );
                        scale = scale
                            .max(production_potential.quadrupole_potential[atom][axis][col].abs());
                    }
                }
            }
            eprintln!(
                "  aes potentials (from production moments): worst {worst:.3e}, scale {scale:.3e}"
            );
            // Fock from the PRODUCTION potentials through my assembler vs production.
            let view = potential.aes_parameters().unwrap().gxtb();
            let production_fock = crate::integrals::aes_multipole_fock_from_potential(
                &view,
                &potential.shells,
                potential.aes_moment_block_cache.as_ref().unwrap(),
                &production_potential,
            )
            .unwrap();
            let potentials_from_production = AesPotentials {
                charge: (0..kq.nat)
                    .map(|a| c64::new(production_potential.charge_potential[a], 0.0))
                    .collect(),
                dipole: (0..kq.nat)
                    .map(|a| {
                        let mut out = [zero; 3];
                        for axis in 0..3 {
                            out[axis] =
                                c64::new(production_potential.dipole_potential[a][axis], 0.0);
                        }
                        out
                    })
                    .collect(),
                quadrupole: (0..kq.nat)
                    .map(|a| {
                        let mut out = [[zero; 3]; 3];
                        for r in 0..3 {
                            for c in 0..3 {
                                out[r][c] = c64::new(
                                    production_potential.quadrupole_potential[a][r][c],
                                    0.0,
                                );
                            }
                        }
                        out
                    })
                    .collect(),
            };
            let mine_fock = kq.aes_fock(aes, &potentials_from_production).unwrap();
            // Production's dipole/quadrupole Fock only (charge channel excluded):
            // remove my charge channel by comparing against production + my charge map.
            let shell_potential: Vec<c64> = kq
                .shell_atoms
                .iter()
                .map(|&atom| potentials_from_production.charge[atom])
                .collect();
            let sign = if aes.population_sign {
                1.0
            } else {
                CHARGE_MAP_SIGN
            };
            let mut reference = PhasedHomeRow::shell_potential_map(
                &layout,
                kq.overlap_blocks(),
                &kq.ao_shell,
                &shell_potential,
                sign,
            )
            .unwrap();
            reference
                .add_scaled_assign(&home(&production_fock), c64::new(1.0, 0.0))
                .unwrap();
            eprintln!(
                "  aes fock (from production potentials): worst {:.3e}, scale {:.3e}",
                max_block_difference(&mine_fock, &reference),
                reference.max_abs()
            );
        }

        let potential = &*potential;
        // Charge + D4.
        let mut charge_reference =
            cpscf_analytic_charge_sector_kernel(state, potential, &options, &dp).unwrap();
        if let Some(d4) =
            d4_scf_charge_kernel_analytic(potential, state.atomic_charges.as_ref().unwrap(), &dp)
                .unwrap()
        {
            charge_reference.add_assign(&d4).unwrap();
        }
        let mine_charge = kq
            .charge
            .apply(&layout, kq.overlap_blocks(), &kq.ao_shell, &dq)
            .unwrap();
        report("charge+d4", &mine_charge, &home(&charge_reference));

        // Exchange, channel by channel (the production closures of
        // `cpscf_analytic_kernel_apply`).
        let base_density = state.density.as_ref().unwrap();
        let reference_populations = &potential.reference_shell_populations;
        let base_q = mulliken_shell_charges(
            reference_populations,
            base_density,
            &potential.overlap,
            &potential.ao_shell,
        )
        .unwrap();
        let direct = |p: &Matrix, q: &[f64]| -> Matrix {
            potential
                .unified_exchange_components(p, q)
                .unwrap()
                .expect("unified exchange")
                .direct_fock
        };
        let vsh = |p: &Matrix| -> Matrix {
            let q = mulliken_shell_charges(
                reference_populations,
                p,
                &potential.overlap,
                &potential.ao_shell,
            )
            .unwrap();
            potential
                .unified_exchange_components(p, &q)
                .unwrap()
                .expect("unified exchange")
                .lambda_response_fock
        };
        let direct_reference = direct(&dp, &base_q);
        let dq_super = mulliken_shell_charges(
            &vec![0.0; base_q.len()],
            &dp,
            &potential.overlap,
            &potential.ao_shell,
        )
        .unwrap();
        let q_plus: Vec<f64> = base_q
            .iter()
            .zip(dq_super.iter())
            .map(|(a, b)| a + b)
            .collect();
        let mut lambda_reference = direct(base_density, &q_plus);
        lambda_reference
            .add_scaled_assign(&direct(base_density, &base_q), -1.0)
            .unwrap();
        let mut p_plus = base_density.clone();
        p_plus.add_assign(&dp).unwrap();
        let mut vsh_reference = vsh(&p_plus);
        vsh_reference
            .add_scaled_assign(&vsh(base_density), -1.0)
            .unwrap();
        vsh_reference.add_scaled_assign(&vsh(&dp), -1.0).unwrap();
        let [mine_direct, mine_lambda, mine_vsh] = kq
            .exchange_channels(kq.exchange.as_ref().unwrap(), &kq.exchange.as_ref().unwrap().gamma[0], &b, &dq)
            .unwrap();
        report("x-direct", &mine_direct, &home(&direct_reference));
        report("x-lambda", &mine_lambda, &home(&lambda_reference));
        report("x-vsh", &mine_vsh, &home(&vsh_reference));
        eprintln!(
            "per-sector gate: worst absolute {worst_absolute:.3e} against the kernel scale \
             {kernel_scale:.3e} (rel {:.3e})",
            worst_absolute / kernel_scale
        );
        assert!(
            worst_absolute <= 1.0e-12 * kernel_scale,
            "a sector disagrees with production at q = 0: {worst_absolute:.3e} against \
             {kernel_scale:.3e}"
        );
    }

    /// GATE (ii): THE PHASE-TWIST SUPERCELL IDENTITY at `q = ¼` on `[4,1,1]`.
    /// The modulated supercell density of a q-symmetric image is complex
    /// symmetric, so the real production kernel may be applied to its real and
    /// imaginary parts separately AT THE SUPERCELL LEVEL and recombined; the
    /// home rows of that must equal the phased pipeline — which never forms
    /// the supercell density — to `1e-9` of its scale. A conjugated partner,
    /// a phase on the row instead of the column cell, `S(k−q)` instead of
    /// `S(k+q)` in an exchange product, or a missing `e^{iq·T}` on the finalize
    /// transpose each move this by O(1). Non-vacuity: the image is
    /// substantially imaginary and every sector is active.
    #[test]
    fn gate_ii_the_phase_twist_supercell_identity_at_a_quarter_zone_q() {
        let mut fx = fixture([4, 1, 1]);
        let kq = kernel(&mut fx, [0.25, 0.0, 0.0]);
        assert_all_sectors(kq.summary());
        let layout = kq.layout().clone();
        let b = q_symmetrized(&random_family(&layout, 17, true, 1.0e-2));
        let (defect, scale_b) = b.q_symmetry_defect();
        assert!(defect <= 1.0e-15 * scale_b);
        assert!(b.max_imag() > 1.0e-3, "the probe is real — vacuous");
        let mine = kq.apply_home_row(&b).expect("K_q at q = ¼");
        let reference = supercell_reference(&mut fx, &b);
        let scale = reference.max_abs();
        let worst = max_block_difference(&mine, &reference);
        let imaginary_fraction = reference.max_imag() / scale;
        eprintln!(
            "GATE (ii) q=¼ [4,1,1]: worst |K_q − supercell Re/Im| = {worst:.3e}, scale \
             {scale:.3e} (rel {:.3e}), imaginary fraction of the image {imaginary_fraction:.3}; \
             build: self check {:.3e}, block-circulant defect {:.3e}",
            worst / scale,
            kq.self_check_defect(),
            kq.covariance_defect()
        );
        assert!(scale > 1.0e-6, "vacuous: the kernel image vanished");
        assert!(
            imaginary_fraction > 0.1,
            "the kernel image is essentially real ({imaginary_fraction:.3}) — the complex phase \
             never entered"
        );
        assert!(
            worst <= 1.0e-9 * scale,
            "the phased pipeline disagrees with the supercell Re/Im identity: {worst:.3e} \
             against {scale:.3e}"
        );
    }

    /// GATES (iii) and (iv) at `q = ¼` on `[4,1,1]`, through the `(k+q, k)`
    /// system: (iii) `|⟨X,(D+K̃)Y⟩_g − ⟨(D+K̃)X,Y⟩_g| ≤ 1e-9 ‖X‖ ‖Y‖` for two
    /// probes of the physical sector (their density images are checked to be
    /// q-symmetric AND genuinely complex), with positive curvature on both;
    /// (iv) `K_q[iX] = i K_q[X]` to `1e-13`. Also the trap-1 layout: the
    /// antiresonant block is stored and nonzero.
    #[test]
    fn gates_iii_and_iv_self_adjointness_and_real_linearity_at_a_quarter_zone_q() {
        let mut fx = fixture([4, 1, 1]);
        let q = [0.25, 0.0, 0.0];
        let kq = kernel(&mut fx, q);
        assert_all_sectors(kq.summary());
        let pairs = QPairSystem::build(&fx.ground, q).expect("(k+q, k) system");
        assert!(
            pairs.stores_antiresonant(),
            "trap 1: the antiresonant block must be stored"
        );
        let layout = kq.layout().clone();
        let x = pairs
            .synthetic_symmetric_amplitude(&layout, 1)
            .expect("probe X");
        let y = pairs
            .synthetic_symmetric_amplitude(&layout, 2)
            .expect("probe Y");
        let anti_norm: f64 = x.blocks[0]
            .iter()
            .map(|block| {
                let a = block.antiresonant.as_ref().expect("stored");
                (0..a.nrows())
                    .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
                    .map(|(i, j)| a[(i, j)].norm_sqr())
                    .sum::<f64>()
            })
            .sum::<f64>()
            .sqrt();
        assert!(
            anti_norm > 1.0e-6,
            "the antiresonant block of the probe vanished"
        );
        for (label, probe) in [("X", &x), ("Y", &y)] {
            let b = pairs
                .home_row_density(&layout, probe)
                .expect("density image");
            let (defect, scale) = b.q_symmetry_defect();
            eprintln!(
                "probe {label}: q-symmetry defect {:.3e}, |Im|/|b| {:.3}",
                defect / scale,
                b.max_imag() / scale
            );
            assert!(scale > 1.0e-6);
            assert!(
                defect <= 1.0e-12 * scale,
                "probe {label} left the physical sector"
            );
            assert!(
                b.max_imag() > 0.1 * scale,
                "probe {label} is real — vacuous"
            );
        }
        let mut closure = |density: &Density<c64>| kq.apply(density);
        let report = pairs
            .conformance(&mut closure, &x, &y)
            .expect("conformance");
        let norm_x = pairs.weighted_norm(&x).unwrap();
        let norm_y = pairs.weighted_norm(&y).unwrap();
        let asymmetry = (report.x_ay - report.ax_y).abs();
        eprintln!(
            "GATE (iii) q=¼: ⟨X,AY⟩ = {:.12e}, ⟨AX,Y⟩ = {:.12e}, |Δ| = {asymmetry:.3e} against \
             ‖X‖‖Y‖ = {:.3e} (rel {:.3e}); curvatures {:.6e}, {:.6e}",
            report.x_ay,
            report.ax_y,
            norm_x * norm_y,
            asymmetry / (norm_x * norm_y),
            report.curvature_x,
            report.curvature_y
        );
        assert!(report.x_ay.abs() > 1.0e-8, "vacuous pairing");
        assert!(
            asymmetry <= 1.0e-9 * norm_x * norm_y,
            "D + K̃_q is not self-adjoint in the signed metric: {asymmetry:.3e}"
        );
        assert!(
            report.curvature_x > 0.0 && report.curvature_y > 0.0,
            "indefinite curvature"
        );

        // (iv) real-linearity.
        let ix = pairs.scaled(&x, c64::new(0.0, 1.0)).unwrap();
        let kx = kq.apply(&pairs.delta_density(&x).unwrap()).unwrap();
        let kix = kq.apply(&pairs.delta_density(&ix).unwrap()).unwrap();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for (a, b) in kx
            .k_blocks(0)
            .unwrap()
            .iter()
            .zip(kix.k_blocks(0).unwrap().iter())
        {
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    let expected = c64::new(0.0, 1.0) * a[(i, j)];
                    worst = worst.max((b[(i, j)] - expected).norm());
                    scale = scale.max(a[(i, j)].norm());
                }
            }
        }
        eprintln!("GATE (iv) q=¼: worst |K[iX] − iK[X]| = {worst:.3e} against {scale:.3e}");
        assert!(scale > 1.0e-8);
        assert!(
            worst <= 1.0e-13 * scale,
            "K_q is not real-linear: {worst:.3e}"
        );
    }

    /// The typed refusals: an incommensurate q, a density image outside the
    /// q-symmetric sector, and a smeared filling.
    #[test]
    fn incommensurate_asymmetric_and_smeared_inputs_are_refused() {
        let mut fx = fixture([2, 1, 1]);
        let error = RouteBKernel::build(
            &mut fx.state,
            &fx.supercell,
            fx.replication,
            &fx.options,
            &fx.ground,
            [0.25, 0.0, 0.0],
        )
        .expect_err("q = ¼ on [2,1,1] is incommensurate");
        eprintln!("incommensurate refusal: {error}");
        assert!(matches!(error, GxtbError::InvalidInput(_)));

        let kq = kernel(&mut fx, [0.5, 0.0, 0.0]);
        let layout = kq.layout().clone();
        let raw = random_family(&layout, 3, true, 1.0e-2);
        assert!(raw.q_symmetry_defect().0 > 1.0e-3);
        let error = kq
            .apply_home_row(&raw)
            .expect_err("an asymmetric image must be refused");
        eprintln!("asymmetric refusal: {error}");
        assert!(error.to_string().contains("q-symmetric"));
        // And the symmetrized image at q = ½ (phases ±1) yields a REAL response
        // for a real probe — the structurally blind sanity, stated as such.
        let real = q_symmetrized(&random_family(&layout, 4, false, 1.0e-2));
        let image = kq.apply_home_row(&real).expect("K_q at q = ½");
        eprintln!(
            "q=½ real probe: imaginary residue {:.3e} against {:.3e} (blind to conjugation)",
            image.max_imag(),
            image.max_abs()
        );
        assert!(image.max_abs() > 1.0e-6);
        assert!(image.max_imag() <= 1.0e-13 * image.max_abs());

        // A smeared SCF whose Bloch state was left on the INTEGER filling.
        //
        // metallic DFPT replaced the blanket `kt > 0` deferral that used to stand
        // here: the kernel is the second derivative with respect to the
        // DENSITY and never saw the occupations, so what is refused now is the
        // INCONSISTENT state — an SCF at `kt > 0` whose Bloch ground state
        // still carries the aufbau step — and the refusal names the
        // constructor that fixes it. A properly filled state is accepted, and
        // that is asserted here too, so the withdrawal cannot be read as the
        // refusal having merely been deleted.
        let calc = calculator();
        let mut options = fx.options.clone();
        options.scf.electronic_kt = Some(0.01);
        let mut smeared = calc
            .generate_scf_state(&fx.supercell, options.clone())
            .expect("smeared SCF");
        let cold = BlochGroundState::from_supercell_state(&smeared, &fx.supercell, fx.replication)
            .expect("ground state");
        let error = RouteBKernel::build(
            &mut smeared,
            &fx.supercell,
            fx.replication,
            &options,
            &cold,
            [0.5, 0.0, 0.0],
        )
        .expect_err("an integer-filled state under a smeared SCF must be refused");
        eprintln!("inconsistent-filling refusal: {error}");
        assert!(
            error.to_string().contains("with_electronic_temperature"),
            "the refusal must name the constructor that fixes it: {error}"
        );

        let hot = BlochGroundState::from_supercell_state(&smeared, &fx.supercell, fx.replication)
            .expect("ground state")
            .with_electronic_temperature(0.01)
            .expect("Fermi filling");
        RouteBKernel::build(
            &mut smeared,
            &fx.supercell,
            fx.replication,
            &options,
            &hot,
            [0.5, 0.0, 0.0],
        )
        .expect("a consistently smeared state is accepted (metallic DFPT)");
        eprintln!(
            "metallic DFPT: the q-phased kernel accepts a Fermi-filled state (μ = {:.6} Eh, kT = {:.4} Eh)",
            hot.smearing().expect("smearing").fermi_level(),
            hot.smearing().expect("smearing").kt()
        );
    }

    /// The METALLIC fixture of `tests/dfpt_metallic.rs`: a dimerized lithium
    /// chain (two atoms per primitive cell at `4.6`/`5.4` bohr) at
    /// `kT = 0.01 Eh`, whose zone-boundary bands sit inside the smearing
    /// window (`f ≈ 1.07 / 0.94`).
    #[test]
    fn degenerate_finite_q_density_is_invariant_under_independent_band_rotations() -> Result<()> {
        let temperature = 0.07;
        let energy = -0.19;
        let weight = 1.0 / 3.0;
        let smearing = FermiDiracSmearing::new(temperature, energy, 2.0)?;
        let kpoints = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let rotation = |angle: f64, phase: f64| {
            let (s, c) = angle.sin_cos();
            let phase = c64::new(phase.cos(), phase.sin());
            Mat::from_fn(2, 2, |i, j| match (i, j) {
                (0, 1) => -s * phase.conj(),
                (1, 0) => s * phase,
                _ => c64::new(c, 0.0),
            })
        };
        let canonical = std::array::from_fn(|_| Mat::<c64>::identity(2, 2));
        let rotated = [rotation(0.46, 0.31), rotation(-0.95, 0.8), rotation(0.27, -1.3)];
        let operators: Vec<_> = (0..3)
            .map(|k| {
                Mat::from_fn(2, 2, |i, j| {
                    c64::new(0.07 * (1 + i + 3 * j + k) as f64, -0.03 * (2 * i + j + k) as f64)
                })
            })
            .collect();
        let negative: Vec<_> = [2, 0, 1]
            .into_iter()
            .map(|k| Mat::from_fn(2, 2, |i, j| operators[k][(j, i)].conj()))
            .collect();
        let derivative = 1.0 / (2.0 * temperature);
        let mut worst = 0.0_f64;
        for vectors in [&canonical, &rotated] {
            for (direction, permutation, source) in [
                (1.0, [1, 2, 0], &operators),
                (-1.0, [2, 0, 1], &negative),
            ] {
                let q = [direction, 0.0, 0.0];
                let block = |k: usize| {
                    BandBlock::smeared(vectors[k].clone(), vec![energy; 2], vec![1.0; 2], smearing)
                };
                let pairs = permutation
                    .iter()
                    .enumerate()
                    .map(|(right, &left)| {
                        Ok(KPair {
                            left: block(left)?,
                            right: block(right)?,
                            weight,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let pair_system = QPairSystem {
                    system: ResponseSystem::new(
                        vec![pairs],
                        SpinLayout::Restricted,
                        KCoupling::Bloch { q },
                        OperatorParity::Hermitian,
                        SolverPolicy::default(),
                    )?,
                    kpoints: kpoints.clone(),
                    k_plus_q: permutation.to_vec(),
                    q_fractional: [direction / 3.0, 0.0, 0.0],
                    q_cartesian: q,
                    smearing: Some(smearing),
                    diagonal_bands: vec![Vec::new(); 3],
                    diagonal_norm2: 0.0,
                    occupation_response: true,
                };
                let rhs = pair_system.project(source, c64::new(-1.0, 0.0))?;
                let solved = pair_system.metal_precondition(&rhs)?;
                let density = pair_system.metal_delta_density(&solved)?;
                for (k, actual) in density.k_blocks(0)?.iter().enumerate() {
                    for i in 0..2 {
                        for j in 0..2 {
                            assert_ne!(
                                pair_system.owns_resonant(k, i, j),
                                pair_system.owns_antiresonant(k, i, j)
                            );
                            let expected = -weight * derivative * source[k][(i, j)];
                            assert!(actual[(i, j)].norm() > 0.05);
                            worst = worst.max((actual[(i, j)] - expected).norm());
                        }
                    }
                }
            }
        }
        println!("Degenerate finite-q density error under independent rotations: {worst:.9e}");
        assert!(worst < 2e-14);
        Ok(())
    }

    fn metallic_ground_state(replication: [usize; 3]) -> BlochGroundState {
        let calc = calculator();
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 3,
                    position: [4.6, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("Li2 chain")
        .with_cell(
            Lattice::new([[10.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"),
        );
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.electronic_kt = Some(0.01);
        let state = calc
            .generate_scf_state(&supercell.molecule, options)
            .expect("metallic SCF");
        BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
            .expect("Bloch ground state")
            .with_electronic_temperature(0.01)
            .expect("Fermi filling")
    }

    /// metallic DFPT (theory §17.5, "which pairs are unknowns"): the slot `(n, n)`
    /// of the resonant rectangle is the OCCUPATION unknown `δf_n` only at
    /// `q = 0` and only on a partially occupied band. At `q ≠ 0` the same slot
    /// joins band `n` at `k+q` to band `n` at `k` — two different Bloch states
    /// — and is an ordinary pair with the PAIR ratio `Θ_mn`, not the diagonal
    /// `Θ_nn`.
    ///
    /// This is the distinction the second metallic DFPT session found mid-fix: reading
    /// `m == n` as "diagonal" applied the occupation rule to a `q = ½` pair on
    /// one side of the `−q` partner map and the pair rule on the other, and
    /// the kernel refused the density image (6% out of the Hermitian sector)
    /// mid-CG. Every predicate the metallic loop consults is checked here on
    /// the real fixture, at both `q`, with the pair/diagonal ratios measured
    /// against each other so the test cannot pass on an empty index set.
    #[test]
    fn m_equals_n_off_gamma_is_an_ordinary_pair_and_only_the_gamma_diagonal_is_an_occupation() {
        let ground = metallic_ground_state([2, 1, 1]);
        let smearing = ground.smearing().expect("smearing");

        // ---- q = ½: NO diagonal unknowns, (n, n) is a pair -------------------
        let half = QPairSystem::build(&ground, [0.5, 0.0, 0.0]).expect("q = ½ system");
        assert!(half.stores_antiresonant());
        assert_eq!(
            half.diagonal_norm2(),
            0.0,
            "q ≠ 0 has no δN = 0 constraint (17.6)"
        );
        let mut same_band_slots = 0usize;
        let mut owned_same_band_slots = 0usize;
        let mut worst_pair_vs_diagonal = 0.0f64;
        for index in 0..half.kpoints().len() {
            assert!(
                half.diagonal_bands(index).is_empty(),
                "q = ½, k {index}: diagonal unknowns {:?} — theory (17.6) forbids them",
                half.diagonal_bands(index)
            );
            let pair = &half.system().pairs[0][index];
            for &n in pair.right.occupied() {
                if !pair.left.virtuals().contains(&n) {
                    continue;
                }
                same_band_slots += 1;
                assert!(
                    !half.is_diagonal_unknown(index, n, n),
                    "q = ½, k {index}: (n, n) = ({n}, {n}) was read as an occupation unknown"
                );
                // This is a pair between different momenta. For equal
                // fractional occupations the momentum ordering decides
                // ownership without creating a diagonal number constraint.
                let fl = pair.left.occupations()[n];
                let fr = pair.right.occupations()[n];
                let pair_inverse = smearing.inverse_ratio(
                    pair.left.energies()[n],
                    fl,
                    pair.right.energies()[n],
                    fr,
                );
                let owned = fr > fl
                    || (fr == fl && pair_inverse.is_finite() && half.k_plus_q()[index] > index);
                assert_eq!(half.owns_resonant(index, n, n), owned);
                if !owned {
                    continue;
                }
                owned_same_band_slots += 1;
                let have = half.inverse_ratio_at(index, n, n).expect("1/Θ");
                assert_eq!(
                    have.to_bits(),
                    pair_inverse.to_bits(),
                    "q = ½, k {index}, band {n}: the (n, n) slot must carry the PAIR ratio"
                );
                let diagonal_inverse = smearing.diagonal_inverse_ratio(pair.right.energies()[n]);
                worst_pair_vs_diagonal = worst_pair_vs_diagonal
                    .max((have - diagonal_inverse).abs() / diagonal_inverse.abs());
            }
        }
        assert!(
            owned_same_band_slots > 0,
            "NON-VACUITY: no owned (n, n) slot at q = ½ ({same_band_slots} candidates) — the \
             fixture cannot tell the pair rule from the occupation rule"
        );
        assert!(
            worst_pair_vs_diagonal > 1.0e-3,
            "NON-VACUITY: the pair ratio and the diagonal ratio agree to {worst_pair_vs_diagonal:.3e} \
             on every (n, n) slot at q = ½, so applying the wrong rule would be invisible here"
        );
        eprintln!(
            "metallic DFPT (m == n off Γ): {owned_same_band_slots} owned (n, n) slots at q = ½ take the \
             pair ratio; it differs from the diagonal ratio by up to {worst_pair_vs_diagonal:.3e} \
             (relative)"
        );

        // ---- q = 0: the diagonal unknowns are EXACTLY the partial bands ------
        let gamma = QPairSystem::build(&ground, [0.0; 3]).expect("q = 0 system");
        assert!(!gamma.stores_antiresonant());
        let mut diagonal_unknowns = 0usize;
        let mut expected_norm2 = 0.0f64;
        for index in 0..gamma.kpoints().len() {
            let pair = &gamma.system().pairs[0][index];
            let partial = pair.right.partial();
            assert_eq!(gamma.diagonal_bands(index), partial.as_slice());
            expected_norm2 += pair.weight * partial.len() as f64;
            for n in 0..pair.right.bands() {
                let is_partial = partial.contains(&n);
                assert_eq!(
                    gamma.is_diagonal_unknown(index, n, n),
                    is_partial,
                    "q = 0, k {index}, band {n}: diagonal unknown iff partially occupied"
                );
                if !is_partial {
                    continue;
                }
                diagonal_unknowns += 1;
                assert!(gamma.owns_resonant(index, n, n));
                // At q = 0 the pair formula at (ε_n, f_n; ε_n, f_n) IS the
                // smooth limit (17.10), and reaches it bitwise (§17.8).
                let have = gamma.inverse_ratio_at(index, n, n).expect("1/Θ_nn");
                let diagonal = smearing.diagonal_inverse_ratio(pair.right.energies()[n]);
                assert_eq!(
                    have.to_bits(),
                    diagonal.to_bits(),
                    "q = 0, k {index}, band {n}: 1/Θ_nn must be the smooth limit, bitwise"
                );
            }
            // Off-diagonal slots are never occupation unknowns, at any q.
            for &n in pair.right.occupied() {
                for &m in pair.left.virtuals() {
                    if m != n {
                        assert!(!gamma.is_diagonal_unknown(index, m, n));
                    }
                }
            }
        }
        assert!(
            diagonal_unknowns >= 2,
            "NON-VACUITY: {diagonal_unknowns} diagonal unknowns at q = 0 — not a metal"
        );
        assert_eq!(gamma.diagonal_norm2().to_bits(), expected_norm2.to_bits());
        eprintln!(
            "metallic DFPT (the Γ diagonal): {diagonal_unknowns} occupation unknowns over {} k points, \
             ⟨1_diag, 1_diag⟩_w = {:.6}",
            gamma.kpoints().len(),
            gamma.diagonal_norm2()
        );
    }
}
