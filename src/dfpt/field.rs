// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT the periodic field perturbation: the PBC electric field (design §6 (the periodic electric-field response)) — the field
//! perturbation through the `d/dk` covariant derivative, its response, the
//! electronic dielectric tensor `ε∞` ([`dielectric_response`]) and the Born
//! effective charges `Z*` by the `3N` displacement route
//! ([`born_effective_charges`], whose docs carry the derivation).
//!
//! # The perturbation
//!
//! A uniform field is not lattice periodic, so `F·r` cannot be added to the
//! Hamiltonian. What IS well defined is its matrix element between Bloch
//! states at the same `k`, and that is what the coupled-perturbed right-hand
//! side needs:
//!
//! ```text
//!   ⟨ψ_mk| r_α |ψ_nk⟩ = [Cᴴ X_α(k) C]_mn + i [Cᴴ S ∂_{k_α}C]_mn
//!                     = [Cᴴ X_α(k) C]_mn + i U^{k_α}_mn  =:  Ω_α(k)_mn
//! ```
//!
//! with `X` the KET-cell position operator of `CONV-POS` and `U^{k}` the
//! rotation of [`super::dk_sternheimer`], whose module docs derive it from
//! `⟨ψ_m|r|ψ_n⟩ = i⟨u_m|∂_k u_n⟩` and give the table of which sign / adjoint
//! combinations the Hermiticity assert can and cannot exclude. The two
//! signs are pinned by two DIFFERENT gates: Hermiticity removes the mixed
//! combinations (a dropped ket-cell phase, a flipped covariant sign), and the
//! representative-independence gate below removes the remaining mirror.
//!
//! The full production right-hand side is
//!
//! ```text
//!   V^F_mn(k) = s_F F_α { [Cᴴ X_α C]_mn + i U^{k_α}_mn }
//!               + [Cᴴ F^{AES-dip}_α(k) C]_mn
//! ```
//!
//! ## `s_F` is READ OFF the production Fock, not chosen
//!
//! g-xTB couples a uniform field through two channels
//! (`GeneratedSccPotential::field_coupling_fock_shared`, crate-private):
//! the Mulliken-charge channel, shell potential `v_A = −F·R_A` mapped to AO as
//! `sign · ½(v_μ + v_ν) S_μν`, and the AES atomic-dipole channel. The first is
//! EXACTLY the symmetric-site position operator, so
//!
//! ```text
//!   [Mulliken channel](T) = −sign · F · ½(τ_μ + τ_ν + T) S(T) = s_F F·M(T),
//!   s_F = −sign,     M(T) = X(T) + T S(T)
//! ```
//!
//! `sign` is `−1` on the production path (the charge convention
//! `q = reference − population`) and `+1` under
//! `use_population_sign_for_charge_potential_ao_mapping`, so `s_F` is read
//! from that flag rather than hard-coded. The `T S(T)` piece is precisely what
//! the covariant term replaces: folding the molecular field Fock's home-row
//! blocks would give `M(k) = X(k) − i ∂_kS(k)`, which is `Xᴴ`-like and NOT the
//! operator whose MO projection is Hermitian. The
//! [`super::dk_sternheimer`] Hermiticity gate is what separates the two.
//!
//! The AES atomic-dipole channel is a genuine periodic (on-site) operator and
//! carries NO covariant term; it is taken verbatim from the production field
//! Fock, by subtracting the Mulliken channel from it, so its own sign is
//! inherited rather than re-derived.
//!
//! The large-box gate (`the_big_box_limit_reproduces_the_molecular_polarizability`)
//! is what makes this load-bearing rather than decorative: a scalar factor —
//! a missing 2, a units slip, a flipped `s_F` — passes symmetry,
//! positive-definiteness and representative-independence untouched, and only a
//! comparison against an independently gated number catches it.
//!
//! # Tin-foil, in three places (theory §12)
//!
//! Under PBC the Coulomb kernel of a neutral cell is defined only up to the
//! `G = 0` (macroscopic) term. This crate's Ewald objects are TIN-FOIL: the
//! `G = 0` reciprocal term is dropped ([`crate::periodic::EwaldSummation`]),
//! so a uniform polarization generates no depolarization field. The response
//! must use the same convention in three places or `ε∞` is wrong by exactly
//! the depolarization factor:
//!
//! 1. the SCF Fock — read off the SCC potential the SCF actually converged
//!    ([`crate::integrals::GeneratedSccPotential`] carries the molecule it was
//!    built on, so a state generated WITHOUT a cell carries the bare `1/r`
//!    kernel and is [`BoundaryCondition::Cluster`], whatever the caller now
//!    claims);
//! 2. the response kernel — the same potential re-applied by
//!    `cpscf_analytic_kernel_apply`, EXCEPT that an implicit-solvation
//!    request in `options` adds an ALPB/CPCM channel
//!    (`alpb_solvation_kernel_analytic`) whose Born radii and
//!    solvent-accessible surface are cluster constructions with no lattice sum
//!    at all — a genuinely different boundary condition in the middle of the
//!    solve;
//! 3. the field operator and the assembly `ε∞ = 1 + 4π α^cell/V`, whose volume
//!    divisor comes from the `molecule` this call was handed.
//!
//! [`TinFoilCertificate::certify`] READS each of the three off the object that
//! carries it and [`TinFoilCertificate::require_consistent`] refuses any
//! disagreement — a molecular state under a cell, or a solvated kernel under a
//! tin-foil observable, is a typed error rather than a plausible number. The
//! NUMERICAL check of the convention is the big-box gate — theory §12(i): a
//! depolarizing kernel converges to a different number there.
//!
//! # What the k stack is, and what it must not be
//!
//! The field is a `q = 0` perturbation but it couples every `k`: the response
//! at one `k` changes the density, which changes the Fock at all of them. The
//! solve therefore runs on the WHOLE BvK grid at once
//! ([`crate::response::perturbation::KCoupling::BlochDk`]), with the kernel closure
//! folding `δP(k)` to the real-space family `b(T) = Σ_k e^{−ik·T} δP(k)`,
//! applying the production Γ kernel on the supercell, and folding back.
//!
//! **No time-reversal reduction.** `Ω(k)` is ODD under `k → −k`
//! (`X(−k) = conj X(k)` but `U^{k}(−k) = −conj U^{k}(k)`), so folding the grid
//! onto an irreducible wedge would average the field operator against its own
//! negative. [`super::ground_state`] keeps the full grid; this module asserts
//! the count.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::{KCoupling, OperatorParity, Provenance};
use crate::response::solver::{
    self, AmpBlock, Amplitude, BandBlock, Density, KPair, ResponseReport, ResponseSystem,
    SolverPolicy, SpinLayout,
};

use super::dk_sternheimer::{
    BlochImages, KDerivative, hermiticity_defect, mo_project, position_operator_blocks,
};
use super::ground_state::BlochGroundState;

/// Largest `|Ω − Ωᴴ|` the field operator may show before the run is refused.
/// The operator is Hermitian by an exact algebraic identity (module docs of
/// [`super::dk_sternheimer`]), so anything above round-off means a broken
/// phase convention, not a tolerance.
pub const FIELD_OPERATOR_HERMITICITY_TOLERANCE: f64 = 1.0e-9;

/// Largest imaginary part the real-space density image `b(T)` may carry,
/// relative to its own scale. `δP(−k) = conj δP(k)` on a grid closed under
/// negation makes `b(T)` real EXACTLY; a violation means the k grid was
/// reduced (trap: time-reversal folding is invalid for a field) or the
/// operator lost its reality relation.
pub const REAL_SPACE_IMAGINARY_TOLERANCE: f64 = 1.0e-8;

/// Absolute floor on the real-space density image's scale below which the
/// reality check is vacuous: an image whose largest entry is under this is
/// zero by symmetry (see the check), and its imaginary residue is round-off
/// (`~1e-17` per k point) that must not be divided by round-off. The
/// violation the check exists to catch — a time-reversal-reduced grid — is
/// O(1) relative, so a floor at `1e-8` (density-response units; genuine
/// responses here are `1e-3 … 1`) costs nothing.
pub const REAL_SPACE_ABSOLUTE_FLOOR: f64 = 1.0e-8;

/// Boundary condition of the Coulomb kernel (theory §12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryCondition {
    /// `G = 0` dropped: no depolarization field, the applied field IS the
    /// macroscopic field inside the material. This crate's Ewald convention.
    TinFoil,
    /// No lattice sum at all: the bare molecular `1/r` γ2, and the cluster
    /// Born / solvent-accessible-surface operators built on top of it. It is
    /// not a *choice* of macroscopic boundary — there is no macroscopic
    /// field to choose one for — which is exactly why mixing it with
    /// [`Self::TinFoil`] in any of the three places of theory §12 gives a
    /// number that is neither `α` nor `α_ext`.
    Cluster,
}

impl BoundaryCondition {
    /// The boundary condition a Coulomb kernel built on `cell` carries: a
    /// lattice makes the crate's Ewald objects the evaluator (they drop
    /// `G = 0` by construction), and no lattice means the bare `1/r`.
    fn of_cell(cell: Option<&crate::periodic::Lattice>) -> Self {
        match cell {
            Some(_) => Self::TinFoil,
            None => Self::Cluster,
        }
    }
}

/// The three-place tin-foil certificate (theory §12): SCF Fock, response
/// kernel and field operator / observable all under one convention.
///
/// It is a value rather than a comment because the failure it prevents is
/// silent: mixing conventions gives neither `α` nor `α_ext`, and every
/// structural check (symmetry, positive-definiteness, origin independence)
/// still passes.
#[derive(Clone, Copy, Debug)]
pub struct TinFoilCertificate {
    /// The SCF ground state's Coulomb kernel.
    pub scf_fock: BoundaryCondition,
    /// The kernel the response solve applies.
    pub response_kernel: BoundaryCondition,
    /// The field operator and the `ε∞ = 1 + 4πα/V` assembly.
    pub observable: BoundaryCondition,
}

impl TinFoilCertificate {
    /// Certify a converged periodic state by READING each of the three places
    /// off the object that carries it (module docs, theory §12):
    ///
    /// * `scf_fock` from `generated.scc_potential`'s OWN molecule — the
    ///   geometry the γ2 matrix and the Ewald objects were built on, which is
    ///   not necessarily the `molecule` this call was handed;
    /// * `response_kernel` from the same potential, downgraded to
    ///   [`BoundaryCondition::Cluster`] when `options` carries an implicit
    ///   solvation request, because `cpscf_analytic_kernel_apply` then adds
    ///   the ALPB/CPCM channel — a Born-radius / SAS construction with no
    ///   lattice sum — to every kernel application of the solve;
    /// * `observable` from `molecule`, whose cell volume is what
    ///   `ε∞ = 1 + 4πα/V` divides by.
    ///
    /// So this is a real three-place read, not a restatement: a molecular
    /// state handed a periodic `molecule`, or a solvated kernel under a
    /// tin-foil observable, comes out INCONSISTENT and
    /// [`Self::require_consistent`] refuses it.
    ///
    /// # Errors
    /// A `molecule` without a cell — the observable then has no volume to
    /// divide by, so there is nothing to certify in the first place.
    pub fn certify(
        generated: &GeneratedScfState,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        if molecule.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "the PBC field response needs a periodic cell: without one the Coulomb kernel is \
                 the bare molecular 1/r, which carries no boundary condition at all, and \
                 `ε∞ = 1 + 4πα/V` has no volume to divide by"
                    .to_string(),
            ));
        }
        let scf_fock = BoundaryCondition::of_cell(generated.scc_potential.molecule.cell());
        let response_kernel = if options.solvation.is_some() {
            BoundaryCondition::Cluster
        } else {
            scf_fock
        };
        Ok(Self {
            scf_fock,
            response_kernel,
            observable: BoundaryCondition::of_cell(molecule.cell()),
        })
    }

    /// The agreed boundary condition, or a typed refusal naming all three
    /// places when they disagree.
    ///
    /// This can and does fail: [`Self::certify`] derives the three from three
    /// DIFFERENT objects (the converged SCC potential, the solver options and
    /// the caller's molecule), so a molecular state under a cell or a solvated
    /// kernel under a periodic observable lands here rather than in a
    /// plausible-looking `ε∞`.
    pub fn require_consistent(&self) -> Result<BoundaryCondition> {
        if self.scf_fock != self.response_kernel || self.scf_fock != self.observable {
            return Err(GxtbError::InvalidInput(format!(
                "tin-foil three-place check failed (theory §12): SCF Fock {:?}, response kernel \
                 {:?}, observable {:?}. Mixing conventions gives neither the macroscopic-field \
                 polarizability nor the external-field one, and every structural check still \
                 passes — so this is a refusal, not a warning",
                self.scf_fock, self.response_kernel, self.observable
            )));
        }
        Ok(self.scf_fock)
    }
}

/// A change of PERIODIC REPRESENTATIVE: AO `μ`'s atom is relabelled as sitting
/// in BvK cell `cell_shift[μ]` instead of the home cell.
///
/// The lattice-periodic part `½(τ_μ+τ_ν)S` and the covariant part `i U^k` are
/// EACH representative dependent; only their sum is invariant, because both
/// come from one functional of absolute AO positions. Shifting a
/// representative is therefore the sharpest available test that the two halves
/// are consistent — design §6's `≤1e-10` gate.
///
/// Under the shift the Bloch matrices are conjugated by
/// `D(k) = diag(e^{ik·δ_μ})` and `τ_μ → τ_μ + δ_μ`; then
/// `X̃ = D(X + SΔ)Dᴴ` and `i Ũ^k = i U^k − Cᴴ S Δ C`, whose sum is `Ω` again.
#[derive(Clone, Debug)]
pub struct RepresentativeShift {
    /// BvK cell index each primitive AO's representative moves to.
    pub cell_shift: Vec<usize>,
}

/// The dielectric response of one cell (design §6 outputs).
#[derive(Clone, Debug)]
pub struct DielectricResponse {
    /// `α^cell_{λκ} = −∂²E/∂F_λ∂F_κ` per PRIMITIVE cell, bohr³.
    pub polarizability: [[f64; 3]; 3],
    /// `ε∞ = 1 + (4π/V) α^cell`, dimensionless.
    pub epsilon_infinity: [[f64; 3]; 3],
    /// Primitive cell volume (bohr³).
    pub volume: f64,
    /// Boundary condition all three places agreed on.
    pub boundary: BoundaryCondition,
    /// Worst `|Ω − Ωᴴ|` over the k grid and the three axes.
    pub operator_hermiticity: f64,
    /// Worst relative imaginary part of the real-space density image.
    pub real_space_imaginary: f64,
    /// Every field solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative CG residual.
    pub residual: f64,
    /// Total operator applications.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] only when every solve converged.
    pub provenance: Provenance,
}

impl DielectricResponse {
    /// Largest `|ε_αβ − ε_βα|` — design §6 gate (iv), first half.
    pub fn epsilon_asymmetry(&self) -> f64 {
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                worst =
                    worst.max((self.epsilon_infinity[a][b] - self.epsilon_infinity[b][a]).abs());
            }
        }
        worst
    }

    /// Smallest eigenvalue of the symmetrized `ε∞` (positive definiteness,
    /// design §6 gate (iv), second half). Symmetric 3×3, closed form via the
    /// characteristic polynomial is overkill — one Jacobi sweep set is exact
    /// enough for a gate, so this uses the crate's symmetric eigensolver.
    pub fn epsilon_minimum_eigenvalue(&self) -> Result<f64> {
        let mut m = Matrix::zeros(3, 3);
        let mut identity = Matrix::zeros(3, 3);
        for a in 0..3 {
            identity[(a, a)] = 1.0;
            for b in 0..3 {
                m[(a, b)] = 0.5 * (self.epsilon_infinity[a][b] + self.epsilon_infinity[b][a]);
            }
        }
        let eigen = crate::scf::generalized_symmetric_eigen(&m, &identity)?;
        Ok(eigen.values.iter().copied().fold(f64::INFINITY, f64::min))
    }

    /// Refuse to be consumed when a solve did not converge (design §2.2).
    pub fn require_converged(&self) -> Result<()> {
        self.provenance.require_analytic("ε∞ / PBC field response")
    }
}

/// The HOME-CELL Cartesian centre of every primitive AO: `τ_μ`.
///
/// The first `nao_primitive` AOs of a cell-major BvK supercell are cell 0's,
/// and their shells' atoms are the primitive atoms — the layout
/// `crate::integrals::kpoint_realspace_blocks` already validates.
pub fn primitive_ao_positions(
    state: &GeneratedScfState,
    molecule: &Molecule,
    nao_primitive: usize,
) -> Result<Vec<[f64; 3]>> {
    let ao_shell = &state.scc_potential.ao_shell;
    let shell_atoms = &state.scc_potential.shell_atoms;
    if ao_shell.len() < nao_primitive {
        return Err(GxtbError::DimensionMismatch {
            context: "primitive AO centres".to_string(),
            expected: format!("at least {nao_primitive} AO→shell entries"),
            actual: format!("{}", ao_shell.len()),
        });
    }
    let mut out = Vec::with_capacity(nao_primitive);
    for ao in 0..nao_primitive {
        let shell = *ao_shell
            .get(ao)
            .ok_or_else(|| GxtbError::InvalidInput(format!("AO {ao} has no shell assignment")))?;
        let atom = *shell_atoms.get(shell).ok_or_else(|| {
            GxtbError::InvalidInput(format!("shell {shell} has no atom assignment"))
        })?;
        let position = molecule
            .atoms()
            .get(atom)
            .ok_or_else(|| GxtbError::InvalidInput(format!("atom {atom} out of range")))?
            .position;
        out.push(position);
    }
    Ok(out)
}

/// Primitive AO → primitive ATOM index (same layout rule as
/// [`primitive_ao_positions`]).
pub fn primitive_ao_atoms(state: &GeneratedScfState, nao_primitive: usize) -> Result<Vec<usize>> {
    let ao_shell = &state.scc_potential.ao_shell;
    let shell_atoms = &state.scc_potential.shell_atoms;
    let mut out = Vec::with_capacity(nao_primitive);
    for ao in 0..nao_primitive {
        let shell = *ao_shell
            .get(ao)
            .ok_or_else(|| GxtbError::InvalidInput(format!("AO {ao} has no shell assignment")))?;
        out.push(*shell_atoms.get(shell).ok_or_else(|| {
            GxtbError::InvalidInput(format!("shell {shell} has no atom assignment"))
        })?);
    }
    Ok(out)
}

/// Home-row image blocks `M(T_c) = M_super[rows of cell 0, cols of cell c]`
/// — the same extraction `crate::integrals::kpoint_realspace_blocks` performs
/// on `F` and `S`, applied here to the AES field channel and to the kernel
/// image. Kept local because the crate's copy is private to `integrals`.
pub(super) fn home_row_blocks(matrix: &Matrix, nao_primitive: usize, cells: usize) -> Vec<Matrix> {
    let mut blocks = Vec::with_capacity(cells);
    for cell in 0..cells {
        let mut block = Matrix::zeros(nao_primitive, nao_primitive);
        for row in 0..nao_primitive {
            for col in 0..nao_primitive {
                block[(row, col)] = matrix[(row, cell * nao_primitive + col)];
            }
        }
        blocks.push(block);
    }
    blocks
}

/// Cell-major index arithmetic on the BvK torus.
#[derive(Clone, Copy, Debug)]
pub(super) struct Torus {
    pub(super) factors: [usize; 3],
}

impl Torus {
    pub(super) fn indices(&self, cell: usize) -> [usize; 3] {
        let n3 = cell % self.factors[2];
        let n2 = (cell / self.factors[2]) % self.factors[1];
        let n1 = cell / (self.factors[1] * self.factors[2]);
        [n1, n2, n3]
    }

    pub(super) fn index(&self, components: [usize; 3]) -> usize {
        (components[0] * self.factors[1] + components[1]) * self.factors[2] + components[2]
    }

    /// `a + s·b` on the torus (`s = ±1`).
    pub(super) fn combine(&self, a: usize, b: usize, sign: i64) -> usize {
        let ia = self.indices(a);
        let ib = self.indices(b);
        let mut out = [0usize; 3];
        for axis in 0..3 {
            let n = self.factors[axis] as i64;
            let value = (ia[axis] as i64 + sign * ib[axis] as i64).rem_euclid(n);
            out[axis] = value as usize;
        }
        self.index(out)
    }

    /// The block index of `T_to − T_from`.
    pub(super) fn difference(&self, from: usize, to: usize) -> usize {
        self.combine(to, from, -1)
    }
}

/// Re-label a home-row block family under a change of representative:
/// `M̃(T)_μν = M(T + δ_ν − δ_μ)_μν` (`forward`), or its inverse
/// `M(T)_μν = M̃(T + δ_μ − δ_ν)_μν`.
pub(super) fn retranslate_blocks(
    blocks: &[Matrix],
    torus: Torus,
    cell_shift: &[usize],
    forward: bool,
) -> Result<Vec<Matrix>> {
    let n = blocks.first().map(Matrix::nrows).unwrap_or(0);
    if cell_shift.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "representative shift".to_string(),
            expected: format!("{n} AO cell shifts"),
            actual: format!("{}", cell_shift.len()),
        });
    }
    let mut out = Vec::with_capacity(blocks.len());
    for cell in 0..blocks.len() {
        let mut block = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let source = if forward {
                    torus.combine(torus.combine(cell, cell_shift[col], 1), cell_shift[row], -1)
                } else {
                    torus.combine(torus.combine(cell, cell_shift[row], 1), cell_shift[col], -1)
                };
                block[(row, col)] = blocks[source][(row, col)];
            }
        }
        out.push(block);
    }
    Ok(out)
}

/// The AO map sign of the Mulliken (charge) channel, and the field sign it
/// implies: `s_F = −sign` (module docs).
pub(super) fn field_sign(state: &GeneratedScfState) -> f64 {
    if state
        .scc_potential
        .use_population_sign_for_charge_potential_ao_mapping
    {
        // sign = +1 (population convention) ⇒ s_F = −1.
        -1.0
    } else {
        // sign = −1 (charge convention `q = ref − pop`, production) ⇒ s_F = +1.
        1.0
    }
}

/// The SUPERCELL Mulliken field channel per unit field along `axis`:
/// `sign · ½(v_μ + v_ν) S_μν` with `v_A = −R_{A,axis}`. Reproduces the first
/// half of `field_coupling_fock_shared` exactly, so subtracting it from the
/// full field Fock isolates the AES atomic-dipole channel.
fn supercell_mulliken_field_channel(
    state: &GeneratedScfState,
    molecule: &Molecule,
    axis: usize,
) -> Result<Matrix> {
    let potential = &state.scc_potential;
    let overlap = &potential.overlap;
    let n = overlap.nrows();
    let sign = -field_sign(state);
    let mut shell_potential = vec![0.0f64; potential.shell_atoms.len()];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        shell_potential[shell] = -molecule
            .atoms()
            .get(atom)
            .ok_or_else(|| GxtbError::InvalidInput(format!("atom {atom} out of range")))?
            .position[axis];
    }
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        let shell_mu = *potential
            .ao_shell
            .get(mu)
            .ok_or_else(|| GxtbError::InvalidInput(format!("AO {mu} has no shell")))?;
        for nu in 0..n {
            let shell_nu = potential.ao_shell[nu];
            out[(mu, nu)] = sign
                * 0.5
                * (shell_potential[shell_mu] + shell_potential[shell_nu])
                * overlap[(mu, nu)];
        }
    }
    Ok(out)
}

/// The SUPERCELL AES atomic-dipole field channel per unit field along each
/// Cartesian axis: the production field Fock MINUS the Mulliken-charge
/// channel this module rebuilds analytically.
///
/// This is the one place the AES half of the field coupling is isolated, and
/// both the response right-hand side ([`dielectric_response`]) and the
/// polarization ([`super::berry`]) read it from here, so the two routes cannot
/// disagree about which operator the field couples through.
///
/// # The subtrahend is gated, not assumed
///
/// The channel is obtained by SUBTRACTION — production field Fock minus the
/// analytically rebuilt Mulliken channel — so a wrong subtrahend would not
/// show up as a missing term but as a silently polluted "AES" operator. The
/// sharp gate is `tests::the_aes_field_channel_vanishes_without_aes`:
/// with the AES parameters absent the production Fock IS the Mulliken channel,
/// so the difference must be EXACTLY zero (measured `0.0`, gate `≤1e-14`),
/// and with AES on the same difference must be large (non-vacuity partner).
/// A rebuilt Mulliken channel that differed from production's by anything
/// would make the AES-off leg non-zero at the scale of the whole field Fock.
///
/// # Still owed (design §6)
///
/// design §6 also asks for the operator-level identity `V^F →
/// field_coupling_fock ≤ 1e-10` in the big box — i.e. that the k-stacked
/// `Ω_α(k)` assembled here folds back onto the production molecular field Fock
/// as the cell grows. That comparison is NOT implemented: `Ω` lives in the MO
/// band basis of the BvK stack while `field_coupling_fock_shared` is an AO
/// supercell matrix, and the map between them is the very covariant
/// construction under test, so a cheap element-wise comparison would be
/// circular. What IS gated today is the OBSERVABLE end of the same statement —
/// `the_big_box_limit_reproduces_the_molecular_polarizability` — which
/// catches every scalar defect of the operator (a flipped `s_F`, a missing
/// factor, a dropped AES half) at the price of not localizing it.
pub fn aes_field_channel(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
) -> Result<[Matrix; 3]> {
    generated.scc_potential.ensure_aes_moment_block_cache()?;
    let mut out = [
        Matrix::zeros(0, 0),
        Matrix::zeros(0, 0),
        Matrix::zeros(0, 0),
    ];
    for axis in 0..3 {
        let mut direction = [0.0f64; 3];
        direction[axis] = 1.0;
        let full = generated
            .scc_potential
            .field_coupling_fock_shared(direction)?;
        let mulliken = supercell_mulliken_field_channel(generated, molecule, axis)?;
        let mut aes = full;
        aes.add_scaled_assign(&mulliken, -1.0)?;
        out[axis] = aes;
    }
    Ok(out)
}

/// Everything the field response needs that is fixed before the solve.
pub(super) struct FieldOperators {
    /// Per axis, per k: `Ω_α(k)` (band × band, Hermitian).
    pub(super) omega: Vec<Vec<Mat<c64>>>,
    /// Per axis, per k: the parallel-transport rotation `U^{k_α}(k)` (all
    /// blocks) — the Born charges read it again in the covariant frozen term.
    pub(super) rotation: Vec<Vec<Mat<c64>>>,
    /// Worst `|Ω − Ωᴴ|` seen.
    pub(super) hermiticity: f64,
}

/// Build `Ω_α(k)` for the three axes over the whole BvK grid.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_field_operators(
    images: &BlochImages,
    cell_translations: &[[f64; 3]],
    ao_position: &[[f64; 3]],
    aes_blocks: &[Vec<Matrix>; 3],
    sign: f64,
    occupied: usize,
    derivatives: &[KDerivative],
) -> Result<FieldOperators> {
    let mut omega: Vec<Vec<Mat<c64>>> = (0..3)
        .map(|_| Vec::with_capacity(derivatives.len()))
        .collect();
    let mut rotations: Vec<Vec<Mat<c64>>> = (0..3)
        .map(|_| Vec::with_capacity(derivatives.len()))
        .collect();
    let mut hermiticity = 0.0f64;
    for axis in 0..3 {
        let position_blocks =
            position_operator_blocks(&images.overlap, &images.translations, ao_position, axis)?;
        for derivative in derivatives.iter() {
            let x = bloch_matrix(
                &position_blocks,
                &images.translations,
                derivative.k_cartesian,
            )?;
            // The AES channel is folded over the CELL translations: it is
            // evaluated only at grid k, where the two labellings agree
            // exactly, and it carries no k derivative.
            let aes = bloch_matrix(&aes_blocks[axis], cell_translations, derivative.k_cartesian)?;
            let x_mo = mo_project(&derivative.coefficients, &x)?;
            let aes_mo = mo_project(&derivative.coefficients, &aes)?;
            let rotation = derivative.response_rotation(axis, occupied)?;
            let bands = derivative.bands();
            let mut block = Mat::<c64>::zeros(bands, bands);
            for m in 0..bands {
                for n in 0..bands {
                    let covariant = rotation[(m, n)] * c64::new(0.0, 1.0);
                    block[(m, n)] = (x_mo[(m, n)] + covariant) * sign + aes_mo[(m, n)];
                }
            }
            let defect = hermiticity_defect(&block);
            if defect > hermiticity {
                hermiticity = defect;
            }
            omega[axis].push(block);
            rotations[axis].push(rotation);
        }
    }
    if !(hermiticity <= FIELD_OPERATOR_HERMITICITY_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "the PBC field operator Ω = s_F(CᴴXC + iU^k) + CᴴF^{{AES}}C is not Hermitian \
             ({hermiticity:.3e} > {FIELD_OPERATOR_HERMITICITY_TOLERANCE:.1e}). Ω is Hermitian by \
             an exact identity (∂_kS = i(Xᴴ−X) together with U + Uᴴ = −CᴴS_αC), and the two \
             MIXED conventions break it by 2|Cᴴ∂_kS C|: Xᴴ instead of X (a dropped ket-cell \
             phase, with the covariant sign left alone) or −i instead of +i on the covariant \
             term (with X left alone). This is a convention error, not a tolerance"
        )));
    }
    Ok(FieldOperators {
        omega,
        rotation: rotations,
        hermiticity,
    })
}

/// The k-stacked field machinery both observables run on: the (possibly
/// relabelled) Bloch state, its minimum-image family, the per-k `d/dk`
/// states, the field operators `Ω_α(k)` and the response system.
///
/// [`dielectric_response`] and [`born_effective_charges`] build exactly one
/// of these each, so the two observables cannot disagree about the operator,
/// the gauge, the grid or the boundary condition.
pub(super) struct FieldStack {
    pub(super) boundary: BoundaryCondition,
    pub(super) cells: usize,
    pub(super) nao_primitive: usize,
    pub(super) occupied: usize,
    pub(super) volume: f64,
    /// `s_F` (module docs).
    pub(super) sign: f64,
    pub(super) torus: Torus,
    pub(super) shifted: bool,
    pub(super) cell_shift: Vec<usize>,
    /// Home-cell AO centres, shifted by the representative change if any.
    pub(super) ao_position: Vec<[f64; 3]>,
    pub(super) working: BlochGroundState,
    pub(super) images: BlochImages,
    pub(super) cell_translations: Vec<[f64; 3]>,
    pub(super) kpoints_cartesian: Vec<[f64; 3]>,
    pub(super) derivatives: Vec<KDerivative>,
    pub(super) operators: FieldOperators,
    pub(super) system: ResponseSystem<c64>,
    /// The AES atomic-dipole channel per axis as CELL-MAJOR home-row blocks
    /// on the working (possibly relabelled) layout — `images.relabel` puts
    /// them on the minimum-image family a `k` derivative needs.
    pub(super) aes_blocks: [Vec<Matrix>; 3],
}

impl FieldStack {
    pub(super) fn prepare(
        generated: &mut GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
        options: &GeneratedScfOptions,
        shift: Option<&RepresentativeShift>,
    ) -> Result<Self> {
        let boundary =
            TinFoilCertificate::certify(generated, molecule, options)?.require_consistent()?;
        if generated.electronic_state.alpha_density.is_some() {
            // This stack is the RESTRICTED one and stays restricted: its
            // `KPair` blocks are one spin channel at `f_max = 2` and its
            // kernel is the closed-shell `cpscf_analytic_kernel_apply`.
            // periodic open-shell response built the open-shell stack beside it rather than
            // inside it, so this is a REDIRECT and no longer a deferral —
            // the report-level drivers route on the reference and a caller
            // reaching this entry point directly is told where to go.
            return Err(GxtbError::InvalidInput(
                "the RESTRICTED PBC electric-field stack was handed an OPEN-SHELL state. The \
                 open-shell route is `dfpt::field_unrestricted` (periodic open-shell response: per-spin KPair \
                 blocks on the k stack and the coupled per-spin UCPHF kernel); \
                 `dfpt::report::dielectric_tensor_report` and \
                 `dfpt::report::born_charges_dfpt_report` choose between the two on the \
                 REFERENCE, so every surface reaches it without a flag"
                    .to_string(),
            ));
        }
        // SMEARED FILLING. The band occupations this stack hands `BandBlock`
        // are SYNTHESISED below as `f = 2` up to `occupied` and `0` above, so
        // nothing downstream can notice that the converged state was filled at
        // a finite `kt`: the run would silently compute ε∞ / Z* against an
        // aufbau filling of a state whose energy, density and forces all came
        // from a Fermi–Dirac one. The missing physics is the OCCUPATION
        // RESPONSE `∂f/∂ε` of de Gironcoli — a second response channel, not a
        // tolerance — so this is a typed deferral at the entry, not a
        // downstream tolerance check that never fires.
        if options.resolved_electronic_kt() > 0.0 {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the PBC electric-field response at a finite electronic temperature \
                     (kt = {:.6e} Eh): a smeared filling makes the occupation response \
                     ∂f/∂ε a live leg of the perturbation, and this stack carries only the \
                     fixed-occupation Sternheimer sector",
                    options.resolved_electronic_kt()
                ),
                stage: "the q-phased kernel and incommensurate q (design §3: occupation response, de Gironcoli)".to_string(),
            });
        }
        let ground = BlochGroundState::from_supercell_state(generated, molecule, replication)?;
        // Metals / fractional filling: an odd electron count per cell is
        // refused by `occupied_bands` below. That, and the smeared-filling
        // refusal above, are the SAME deferral — the occupation response
        // `∂f/∂ε` of de Gironcoli, which this framework does not have.
        let cells: usize = replication.iter().product();
        if ground.kpoints().len() != cells {
            return Err(GxtbError::InvalidInput(format!(
                "the field response needs the FULL BvK k grid ({cells} points), got {}: the \
                 field operator is odd under k → −k, so a time-reversal-reduced grid averages \
                 it against its own negative",
                ground.kpoints().len()
            )));
        }
        let torus = Torus {
            factors: replication,
        };
        let nao_primitive = ground.nao_primitive;
        let occupied = ground.occupied_bands()?;
        let volume = molecule
            .cell()
            .ok_or_else(|| GxtbError::InvalidInput("the field response needs a cell".to_string()))?
            .volume()
            / cells as f64;
        if !(volume > 0.0) {
            return Err(GxtbError::InvalidInput(
                "the primitive cell volume is not positive".to_string(),
            ));
        }

        // AO centres and the optional change of representative.
        let mut ao_position = primitive_ao_positions(generated, molecule, nao_primitive)?;
        let cell_shift = match shift {
            None => vec![0usize; nao_primitive],
            Some(shift) => {
                if shift.cell_shift.len() != nao_primitive {
                    return Err(GxtbError::DimensionMismatch {
                        context: "representative shift".to_string(),
                        expected: format!("{nao_primitive} AO cell shifts"),
                        actual: format!("{}", shift.cell_shift.len()),
                    });
                }
                for (ao, &cell) in shift.cell_shift.iter().enumerate() {
                    if cell >= cells {
                        return Err(GxtbError::InvalidInput(format!(
                            "representative shift: AO {ao} asks for BvK cell {cell} of {cells}"
                        )));
                    }
                    let translation = ground.translations()[cell];
                    for axis in 0..3 {
                        ao_position[ao][axis] += translation[axis];
                    }
                }
                shift.cell_shift.clone()
            }
        };
        let shifted = shift.is_some();

        // The AES atomic-dipole channel, as home-row blocks: the production
        // field Fock minus the Mulliken channel this module rebuilds
        // analytically.
        let mut aes_blocks: [Vec<Matrix>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        {
            let channel = aes_field_channel(generated, molecule)?;
            for (axis, matrix) in channel.iter().enumerate() {
                let blocks = home_row_blocks(matrix, nao_primitive, cells);
                aes_blocks[axis] = if shifted {
                    retranslate_blocks(&blocks, torus, &cell_shift, true)?
                } else {
                    blocks
                };
            }
        }

        // The (possibly relabelled) Bloch state the whole solve runs on.
        let overlap_blocks: Vec<Matrix> = if shifted {
            retranslate_blocks(ground.overlap_blocks(), torus, &cell_shift, true)?
        } else {
            ground.overlap_blocks().to_vec()
        };
        let fock_blocks: Vec<Matrix> = if shifted {
            retranslate_blocks(ground.fock_blocks(), torus, &cell_shift, true)?
        } else {
            ground.fock_blocks().to_vec()
        };
        // `with_blocks` re-solves and asserts the SPECTRUM is unchanged: a
        // change of representative is a diagonal unitary at every k, so a
        // moved band energy means the torus permutation is wrong.
        let working = ground.with_blocks(fock_blocks, overlap_blocks)?;
        // The minimum image is chosen per AO PAIR from the SHIFTED centres —
        // that is what makes the whole construction commute with a change of
        // representative (see `BlochImages`).
        let images = BlochImages::of(&working, &ao_position)?;
        let cell_translations = working.translations().to_vec();
        let kpoints_cartesian: Vec<[f64; 3]> = working
            .kpoints()
            .iter()
            .map(|k| working.cartesian_q(*k))
            .collect();

        // Per-k `d/dk` states.
        let mut derivatives = Vec::with_capacity(cells);
        for &k in working.kpoints() {
            derivatives.push(KDerivative::at(&images, k)?);
        }

        let sign = field_sign(generated);
        let operators = build_field_operators(
            &images,
            &cell_translations,
            &ao_position,
            &aes_blocks,
            sign,
            occupied,
            &derivatives,
        )?;

        // The response system: one spin channel, one pair per k, `left = right`.
        let weight = working.kpoint_weight();
        let mut pairs = Vec::with_capacity(cells);
        for derivative in derivatives.iter() {
            let bands = derivative.bands();
            let occupations: Vec<f64> = (0..bands)
                .map(|band| if band < occupied { 2.0 } else { 0.0 })
                .collect();
            let block = BandBlock::<c64>::new(
                derivative.coefficients.clone(),
                derivative.energies.clone(),
                occupations,
                SpinLayout::Restricted.f_max(),
            )?;
            pairs.push(KPair {
                left: block.clone(),
                right: block,
                weight,
            });
        }
        // One system serves every right-hand side: the operator `D + K̃` does
        // not depend on the perturbation, only the right-hand side does. The
        // `axis` on the coupling is therefore a LAYOUT tag (k-stacked,
        // `q = 0`, `left = right`), and the perturbation a warning names
        // comes from the per-solve label.
        let system = ResponseSystem::<c64>::new(
            vec![pairs],
            SpinLayout::Restricted,
            KCoupling::BlochDk { axis: 0 },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )?;
        Ok(Self {
            boundary,
            cells,
            nao_primitive,
            occupied,
            volume,
            sign,
            torus,
            shifted,
            cell_shift,
            ao_position,
            working,
            images,
            cell_translations,
            kpoints_cartesian,
            derivatives,
            operators,
            system,
            aes_blocks,
        })
    }

    /// Uniform `w_k`.
    pub(super) fn weight(&self) -> f64 {
        self.working.kpoint_weight()
    }

    /// The kernel bridge: k stack → real space → supercell Γ kernel → back.
    /// `imaginary_probe` records the worst relative imaginary residue of the
    /// real-space image (a reality relation that must hold exactly on a grid
    /// closed under `k → −k`).
    pub(super) fn apply_kernel(
        &self,
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        density: &Density<c64>,
        imaginary_probe: &mut f64,
        what: &str,
    ) -> Result<Density<c64>> {
        Ok(self
            .apply_kernel_with_images(generated, options, density, imaginary_probe, what)?
            .0)
    }

    /// [`Self::apply_kernel`] that also returns the kernel image as
    /// CELL-MAJOR home-row blocks on the working layout (before the Bloch
    /// fold) — the real-space family a `k` DERIVATIVE of the response Fock is
    /// taken over, after `images.relabel` (theory §23.4).
    pub(super) fn apply_kernel_with_images(
        &self,
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        density: &Density<c64>,
        imaginary_probe: &mut f64,
        what: &str,
    ) -> Result<(Density<c64>, Vec<Matrix>)> {
        let super_density = self.supercell_density(density, imaginary_probe, what)?;
        let image = cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &super_density,
        )?;
        let image_blocks = self.working_image_blocks(&image);
        let image_blocks = image_blocks?;
        let mut out = Vec::with_capacity(self.kpoints_cartesian.len());
        for k in self.kpoints_cartesian.iter() {
            out.push(bloch_matrix(&image_blocks, &self.cell_translations, *k)?);
        }
        Ok((Density::k_stacked(out), image_blocks))
    }

    /// A block-circulant supercell AO matrix (TRUE layout) as cell-major
    /// home-row blocks on the working layout.
    fn working_image_blocks(&self, image: &Matrix) -> Result<Vec<Matrix>> {
        let blocks = home_row_blocks(image, self.nao_primitive, self.cells);
        if self.shifted {
            retranslate_blocks(&blocks, self.torus, &self.cell_shift, true)
        } else {
            Ok(blocks)
        }
    }

    /// The Bloch fold at every grid `k` of a block-circulant supercell AO
    /// matrix — how a supercell kernel image (`g[P^b, P^c]`, say) reaches
    /// the `k` stack.
    pub(super) fn fold_supercell_image(&self, image: &Matrix) -> Result<Vec<Mat<c64>>> {
        let blocks = self.working_image_blocks(image)?;
        let mut out = Vec::with_capacity(self.kpoints_cartesian.len());
        for k in self.kpoints_cartesian.iter() {
            out.push(bloch_matrix(&blocks, &self.cell_translations, *k)?);
        }
        Ok(out)
    }

    /// The real supercell density (TRUE layout) of a k-stacked density:
    /// `b(T) = Σ_k e^{−ik·T} δP(k)` with its reality measured, laid out
    /// block-circulant — what the supercell kernels (the response `K`, the
    /// third kernel `g`) consume.
    pub(super) fn supercell_density(
        &self,
        density: &Density<c64>,
        imaginary_probe: &mut f64,
        what: &str,
    ) -> Result<Matrix> {
        let nao_primitive = self.nao_primitive;
        let cells = self.cells;
        let blocks = density.k_blocks(0)?;
        if blocks.len() != self.kpoints_cartesian.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "field kernel: k stack".to_string(),
                expected: format!("{} k blocks", self.kpoints_cartesian.len()),
                actual: format!("{}", blocks.len()),
            });
        }
        // b(T) = Σ_k e^{−ik·T} δP(k)  (weights already inside δP).
        // `δP(−k) = conj δP(k)` on a grid closed under negation makes the
        // SUM exactly real; the residual imaginary part is measured
        // against the real scale rather than assumed away.
        let mut real_blocks = Vec::with_capacity(self.cell_translations.len());
        let mut scale = 0.0f64;
        let mut residual_imaginary = 0.0f64;
        for translation in self.cell_translations.iter() {
            let mut block = Matrix::zeros(nao_primitive, nao_primitive);
            let mut accumulated_imaginary = vec![0.0f64; nao_primitive * nao_primitive];
            for (index, k) in self.kpoints_cartesian.iter().enumerate() {
                let angle = -dot(*k, *translation);
                let phase = c64::new(angle.cos(), angle.sin());
                let source = &blocks[index];
                for row in 0..nao_primitive {
                    for col in 0..nao_primitive {
                        let value = phase * source[(row, col)];
                        block[(row, col)] += value.re;
                        accumulated_imaginary[row * nao_primitive + col] += value.im;
                    }
                }
            }
            for row in 0..nao_primitive {
                for col in 0..nao_primitive {
                    // `total_cmp`, not `f64::max`: the reality refusal
                    // below is written `!(relative <= tol)` so a NaN image
                    // refuses, and `f64::max` (which RETURNS THE OTHER
                    // ARGUMENT on NaN) would keep both accumulators finite and
                    // let a non-finite `δP(k)` through.
                    let magnitude = block[(row, col)].abs();
                    if magnitude.total_cmp(&scale).is_gt() {
                        scale = magnitude;
                    }
                    let imaginary = accumulated_imaginary[row * nao_primitive + col].abs();
                    if imaginary.total_cmp(&residual_imaginary).is_gt() {
                        residual_imaginary = imaginary;
                    }
                }
            }
            real_blocks.push(block);
        }
        // Relative to the image's own scale, with an absolute floor: a
        // density image that vanishes IDENTICALLY — the metric response to
        // a displacement perpendicular to a mirror plane of a σ-only
        // occupied manifold is one (`C_oᴴ(∂S/∂u_z)C_o = 0` by symmetry on a
        // chain) — is round-off over round-off, and dividing the two reads
        // `0.65`. Below the floor the relation is vacuous, not violated.
        let relative = residual_imaginary / scale.max(REAL_SPACE_ABSOLUTE_FLOOR);
        if relative > *imaginary_probe {
            *imaginary_probe = relative;
        }
        if !(relative <= REAL_SPACE_IMAGINARY_TOLERANCE) {
            return Err(GxtbError::InvalidInput(format!(
                "the real-space density image b(T) = Σ_k e^{{−ik·T}} δP(k) of {what} is not \
                 real (relative imaginary part {relative:.3e}). On a k grid closed under k → −k \
                 the reality relation δP(−k) = conj δP(k) makes it exact; a violation means \
                 the grid was reduced (time-reversal folding is invalid for a field \
                 operator, which is odd under k → −k) or the response lost the relation"
            )));
        }
        // Undo the relabelling before the kernel sees it: the kernel lives
        // on the TRUE supercell layout.
        let true_blocks = if self.shifted {
            retranslate_blocks(&real_blocks, self.torus, &self.cell_shift, false)?
        } else {
            real_blocks
        };
        // Block-circulant supercell density.
        let nao_super = nao_primitive * cells;
        let mut super_density = Matrix::zeros(nao_super, nao_super);
        for left in 0..cells {
            for right in 0..cells {
                let block = &true_blocks[self.torus.difference(left, right)];
                for row in 0..nao_primitive {
                    for col in 0..nao_primitive {
                        super_density[(left * nao_primitive + row, right * nao_primitive + col)] =
                            block[(row, col)];
                    }
                }
            }
        }
        Ok(super_density)
    }

    /// `Ω_α` as a solver amplitude (its virtual–occupied block), `scale`d.
    pub(super) fn operator_amplitude(&self, axis: usize, scale: f64) -> Result<Amplitude<c64>> {
        amplitude_from_operator(&self.system, &self.operators.omega[axis], scale)
    }
}

/// The full PBC field response and the dielectric tensor it gives (design §6).
///
/// `generated` is the converged CLOSED-SHELL BvK supercell state, `molecule`
/// the supercell it ran on, `replication` its BvK factors. `shift` optionally
/// relabels AO representatives — the design §6 invariance gate.
pub fn dielectric_response(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<DielectricResponse> {
    // design §12 PERF instrumentation: one scope per CALL, so each
    // periodic property has a total to attribute its children against.
    let _profile = crate::profiler::profile_scope("dfpt.dielectric_response");
    let stack = FieldStack::prepare(generated, molecule, replication, options, shift)?;

    // The right-hand sides: `−Ω_vo` per axis.
    let rhs: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, -1.0))
        .collect::<Result<_>>()?;
    let operator_amplitudes: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, 1.0))
        .collect::<Result<_>>()?;

    let mut worst_imaginary = 0.0f64;
    let mut report = ResponseReport::new();
    let mut solutions = Vec::with_capacity(3);
    {
        let imaginary_probe = &mut worst_imaginary;
        let mut kernel = |density: &Density<c64>| -> Result<Density<c64>> {
            stack.apply_kernel(
                generated,
                options,
                density,
                imaginary_probe,
                "the field response",
            )
        };
        for axis in 0..3 {
            let label = format!("F({}) [PBC d/dk]", ["x", "y", "z"][axis]);
            let solution = solver::solve(&stack.system, &mut kernel, &rhs[axis], &label, config)?;
            report.absorb(&solution);
            solutions.push(solution);
        }
    }
    report.emit();

    // α_{λκ} = −∂²E/∂F_λ∂F_κ = −2 ⟨Ω^λ, U^κ⟩_g.
    //
    // The factor 2 is the CONJUGATE MIRROR of the resonant block: at `q = 0`
    // the antiresonant (occupied→virtual) half of the density image is
    // `conj` of the resonant one and is not stored, so the MO-space trace
    // `Σ_mn δP^{MO}_nm Ω_mn = 2 Σ_{vo} g Re[conj(U) Ω]` counts both halves.
    // Dropping it halves α — and halves ε∞ − 1 — while leaving symmetry,
    // positive-definiteness and representative independence intact, which is
    // exactly why the big-box gate is the one that certifies this line.
    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for lambda in 0..3 {
        for kappa in 0..3 {
            polarizability[lambda][kappa] =
                -2.0 * metric.inner(&operator_amplitudes[lambda], &solutions[kappa].amplitudes)?;
        }
    }
    let mut epsilon_infinity = [[0.0f64; 3]; 3];
    let four_pi = 4.0 * std::f64::consts::PI;
    for a in 0..3 {
        for b in 0..3 {
            let identity = if a == b { 1.0 } else { 0.0 };
            epsilon_infinity[a][b] = identity + four_pi * polarizability[a][b] / stack.volume;
        }
    }
    for row in epsilon_infinity.iter() {
        for value in row.iter() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "the dielectric tensor is not finite".to_string(),
                ));
            }
        }
    }

    Ok(DielectricResponse {
        polarizability,
        epsilon_infinity,
        volume: stack.volume,
        boundary: stack.boundary,
        operator_hermiticity: stack.operators.hermiticity,
        real_space_imaginary: worst_imaginary,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings.clone(),
        provenance: report.provenance(),
    })
}

// ---------------------------------------------------------------------------
// Born effective charges — the 3N displacement route
// ---------------------------------------------------------------------------

/// The supercell displacement derivatives the Born charges consume: the
/// production `F_R` columns and `∂S/∂R` of every supercell coordinate.
///
/// Built once per state ([`DisplacementColumns::build`]) so that several
/// [`born_effective_charges_with_columns`] calls on the same state — the
/// representative-independence gate, say — pay for them once. The periodic
/// `aes_mult` / `charge.aes` channels are analytic since the periodic AES F_R ledger item
/// closed; [`Self::provenance`] reads `FiniteDifference` only under the
/// `DIAG_PERIODIC_AES_FR_FD` switch that puts the retired rows back.
pub struct DisplacementColumns {
    /// `F_R[(T, κ, β)]` per supercell coordinate (cell-major DOF layout).
    pub fock: Vec<Matrix>,
    /// `∂S/∂R` per supercell coordinate.
    pub overlap: Vec<Matrix>,
    /// `Σ_A ∂D_A/∂R` at the fixed density per supercell coordinate when NN
    /// shifts follow the structure; without them the state's own buffers
    /// hold it.
    pub(super) atomic_dipoles: Option<Vec<[f64; 3]>>,
    /// [`Provenance::Analytic`], or the retired the periodic AES F_R FD row's step under the
    /// `DIAG_PERIODIC_AES_FR_FD` switch
    /// (`response::cubic_force::periodic_aes_fd_rows`).
    pub provenance: Provenance,
}

impl DisplacementColumns {
    /// Build from a converged supercell state that carries its derivative
    /// buffers (`GeneratedScfOptions::include_derivative_buffers`).
    pub fn build(
        calculator: &GxtbCalculator,
        generated: &GeneratedScfState,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        let density = generated.electronic_state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("Born charges need the converged density".to_string())
        })?;
        let overlap = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "Born charges need the overlap derivative buffers: generate the supercell \
                     state with `include_derivative_buffers = true`"
                        .to_string(),
                )
            })?
            .clone();
        let fock = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            calculator, molecule, options, generated, density,
        )?;
        let ndof = 3 * molecule.len();
        if fock.len() != ndof || overlap.len() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: "displacement columns".to_string(),
                expected: format!("{ndof} columns"),
                actual: format!("{} Fock / {} overlap", fock.len(), overlap.len()),
            });
        }
        let provenance =
            match crate::response::cubic_force::periodic_aes_fd_rows(molecule, generated) {
                Some(step) => Provenance::FiniteDifference { step },
                None => Provenance::Analytic,
            };
        Ok(Self {
            fock,
            overlap,
            atomic_dipoles: following_atomic_dipoles(
                calculator, molecule, options, generated, density,
            )?,
            provenance,
        })
    }
}

/// [`DisplacementColumns::atomic_dipoles`].
pub(super) fn following_atomic_dipoles(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Option<Vec<[f64; 3]>>> {
    if options.nn_path().is_none() || !aes_channel_active(generated) {
        return Ok(None);
    }
    crate::nn::path_hessian::atomic_dipole_columns(
        calculator, molecule, options, generated, density,
    )
    .map(Some)
}

/// Whether the production field Fock carries the AES atomic-dipole channel
/// (the same condition `field_coupling_fock_shared` builds it under).
pub(super) fn aes_channel_active(generated: &GeneratedScfState) -> bool {
    generated.scc_potential.aes_enabled
        && generated.scc_potential.aes_multipole_parameters.is_some()
}

/// The AES half of the frozen Born-charge term,
/// `aes_frozen[3κ + β][α] = −Tr(P ∂F^{AES}_α/∂u_{κβ}) / N_cells`, in closed
/// form (the periodic AES F_R ledger item, the generic EEQ-BC value path).
///
/// [`aes_field_channel`] is the AES Fock map at the uniform atomic dipole
/// potential `V_A = −e_α` (`field_coupling_fock_shared`), i.e.
/// `F^{AES}_α = ∂/∂P [−Σ_A μ^{AES}_{A,α}(P)]`, and the AES atomic dipoles are
/// LINEAR and homogeneous in the density (a moment-block contraction,
/// `build_aes_atomic_multipoles`). At a FIXED density therefore
/// `Tr(P ∂_u F^{AES}_α) = −Σ_A ∂_u μ^{AES}_{A,α}|_P`, and the q = 0
/// displacement moves every image `c·n_p + κ` of `κ` together:
///
/// ```text
///   aes_frozen[3κ + β][α] = (1/N_cells) Σ_c Σ_A ∂μ^{AES}_{A,α}/∂R_{(c·n_p + κ),β} |_P
/// ```
///
/// The derivatives are the state's FROZEN AES multipole derivatives
/// (`aes_atomic_multipole_derivatives`): the moment positions over the
/// periodic work items plus the q-vSZP basis-charge and basis-CN chains —
/// the buffers the production gradient and the analytic APT consume, so
/// nothing is re-derived here. The value identity
/// `Tr(P F^{AES}_α) = −Σ_A μ^{AES}_{A,α}` and the limit of the retired
/// cell-preserving FD row are gated in the tests.
///
/// NN shifts that follow the structure move the moments as well; `following`
/// then holds the whole sum per supercell coordinate.
///
/// # Errors
/// AES active but the state carries no derivative buffers
/// (`include_derivative_buffers = false`), or a buffer of the wrong length.
pub(super) fn aes_field_frozen_derivative(
    generated: &GeneratedScfState,
    primitive_atoms: usize,
    cells: usize,
    following: Option<&[[f64; 3]]>,
) -> Result<Vec<[f64; 3]>> {
    let mut out = vec![[0.0f64; 3]; 3 * primitive_atoms];
    if let Some(columns) = following {
        for (coordinate, column) in columns.iter().enumerate() {
            for (value, x) in out[coordinate % (3 * primitive_atoms)].iter_mut().zip(column) {
                *value += x / cells as f64;
            }
        }
        return Ok(out);
    }
    if !aes_channel_active(generated) {
        return Ok(out);
    }
    let derivatives = generated
        .electronic_state
        .aes_atomic_multipole_derivatives
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the AES term of the Born charges needs the frozen AES multipole derivatives: \
                 generate the supercell state with `include_derivative_buffers = true`"
                    .to_string(),
            )
        })?;
    let ndof = 3 * primitive_atoms * cells;
    if derivatives.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "Born charges: frozen AES multipole derivatives".to_string(),
            expected: format!("{ndof} coordinates"),
            actual: format!("{} coordinates", derivatives.len()),
        });
    }
    for atom in 0..primitive_atoms {
        for beta in 0..3 {
            let entry = &mut out[3 * atom + beta];
            for cell in 0..cells {
                let coordinate = 3 * (cell * primitive_atoms + atom) + beta;
                for dipole in &derivatives[coordinate].dipoles {
                    for alpha in 0..3 {
                        entry[alpha] += dipole[alpha];
                    }
                }
            }
            for value in entry.iter_mut() {
                *value /= cells as f64;
            }
        }
    }
    Ok(out)
}

/// Born effective charges of one primitive cell (design §6 outputs), through
/// the `d/dk` route with the DISPLACEMENT carrying the self-consistency.
#[derive(Clone, Debug)]
pub struct BornCharges {
    /// `Z*_{κ,αβ} = ∂(V P_α)/∂u_{κβ}` per primitive atom, in electrons:
    /// `tensors[κ][α][β]`, `α` the polarization direction, `β` the
    /// displacement.
    pub tensors: Vec<[[f64; 3]; 3]>,
    /// The same tensors with the SOLVED orbital response `U^{(u)}` set to
    /// zero — rigid ions plus every closed-form term (basis motion, metric,
    /// covariant, AES frozen). The acoustic sum rule holds for this object
    /// too, which is exactly why it is exposed: the distance between
    /// `tensors` and `frozen` is what an implementation without a response
    /// would silently omit, and the falsifier gate asserts it is not small.
    pub frozen: Vec<[[f64; 3]; 3]>,
    /// The valence (reference) charge `Z_κ` of each primitive atom.
    pub ionic: Vec<f64>,
    /// Largest `|Σ_κ Z*_{κ,αβ}|` — the acoustic sum rule residual (design §6
    /// gate (iii)). Reported, never enforced.
    pub sum_rule_residual: f64,
    /// Worst `|Σ_k w_k Im Tr_occ Ω^{(u)}_α(k)|` over the displacements: the
    /// grid residue of `∮ ∂_k(·) dk = 0`, exact only in the dense-k limit.
    pub grid_residue: f64,
    /// Every displacement solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative CG residual.
    pub residual: f64,
    /// Total operator applications.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] only when every solve converged AND no
    /// ingredient was an FD row: it inherits the displacement columns'
    /// provenance (the AES field-channel derivative is closed-form).
    pub provenance: Provenance,
}

impl BornCharges {
    /// Refuse to be consumed when a solve did not converge or an ingredient
    /// was a finite difference (design §2.2, §15(e)).
    pub fn require_analytic(&self) -> Result<()> {
        self.provenance.require_analytic("Z* / PBC Born charges")
    }

    /// Largest `|Σ_κ Z*_{κ,αβ}|` over the nine components.
    pub fn acoustic_sum_rule_residual(tensors: &[[[f64; 3]; 3]]) -> f64 {
        let mut worst = 0.0f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                let total: f64 = tensors.iter().map(|z| z[alpha][beta]).sum();
                worst = worst.max(total.abs());
            }
        }
        worst
    }
}

/// Born effective charges through the `d/dk` route (design §6), the `3N`
/// DISPLACEMENT route: one response solve per primitive degree of freedom,
/// contracted with the field operator `Ω`. Builds the displacement columns
/// itself; see [`born_effective_charges_with_columns`] to share them.
#[allow(clippy::too_many_arguments)]
pub fn born_effective_charges(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<BornCharges> {
    let columns = DisplacementColumns::build(calculator, generated, molecule, options)?;
    born_effective_charges_with_columns(
        generated,
        molecule,
        replication,
        options,
        config,
        shift,
        &columns,
    )
}

/// [`born_effective_charges`] on precomputed [`DisplacementColumns`].
///
/// # The derivation, as implemented
///
/// `Z*_{κ,αβ} = ∂μ_α/∂u_{κβ}` with `μ = V·P` the dipole per primitive cell,
/// `μ = μ^{ion} + μ^{el} + μ^{AES}`:
///
/// * `μ^{ion}_α = Σ_κ Z_κ τ_{κα}` — the valence reference charges;
/// * `μ^{AES}_α = −Tr(P F^{AES}_α)/N_cells` — the AES atomic-dipole channel,
///   a genuine periodic operator;
/// * `μ^{el}_α` — the Mulliken-channel electrons, defined through the Berry
///   connection: in the continuum `V P^{el}_α = −f ∮ Σ_v Ω_α(k)_vv dk/|BZ|`
///   with `Ω = s_F(CᴴXC + iU^k)` and `f = 2`.
///
/// `Tr_occ Ω(k)` itself is NOT a polarization on any gauge (in the
/// parallel-transport gauge it collapses to `Re Tr_occ CᴴXC`, the ket-cell
/// Mulliken dipole, which differs from the Berry phase by the winding of
/// `Im[CᴴS∂_kC]_vv` in a periodic gauge — the SSH-type situation where a
/// bond-centred Wannier function carries half a quantum and the site charges
/// say zero). Its `u` DERIVATIVE is well defined, and that is the object
/// Born charges need. Differentiating `Ω_vv = [CᴴXC]_vv + i[CᴴS∂_kC]_vv`
/// with `∂_uC = C U^{(u)}`, `∂_kC = C U^k`, and using
/// `∂_k(∂_uC) = C(U^kU^{(u)} + ∂_kU^{(u)})` with `∮ ∂_k U^{(u)}_vv = 0`:
///
/// ```text
///   ∂_u Σ_v Ω_vv  =  Σ_v { 2 Re Σ_m conj(U^{(u)}_mv) Ω_mv                (a)
///                          + [Cᴴ X^{(u)} C]_vv + i [𝔰^{(u)} U^k]_vv }      (b)
///   X^{(u)}_α(T) = ½(τ_μ+τ_ν−T)_α ∂S(T)/∂u_κβ + ½ δ_αβ (δ_{μ∈κ}+δ_{ν∈κ}) S(T)
///   𝔰^{(u)}      = Cᴴ (∂S/∂u)(k) C
/// ```
///
/// The cross terms `i[U^{(u)ᴴ}U^k + U^kU^{(u)}]` from the two halves cancel
/// against the `−iU^k` hidden in `CᴴXC = Ω − iU^k` through the normalization
/// identity `U^k + U^{kᴴ} = −B` — which is why (a) carries the FULL `Ω` and
/// not `CᴴXC`. In (a) the occupied–occupied block, with
/// `U^{(u)}_oo = −½𝔰^{(u)}_oo` (+ an anti-Hermitian gauge part that drops
/// out against Hermitian `Ω_oo`), is the metric term `−Re Tr(𝔰_oo Ω_oo)`;
/// the virtual–occupied block is the solved response. (b) is the frozen
/// term. Gauge invariance of (a)+(b) under `C_o → C_o W(k)` was checked by
/// hand: the `W` terms cancel because `Z + Zᴴ = 𝔰^{(u)}` for the bra-side
/// half `Z` of the overlap derivative, and the anti-Hermitian part of any
/// `U_oo` choice is harmless for the same reason — so the parallel-transport
/// `U^k` of `KDerivative::response_rotation` is used on every block.
///
/// On the grid, `Σ_k w_k` replaces `∮`, and the piece that integrates to
/// zero is reported as [`BornCharges::grid_residue`] (its imaginary part)
/// rather than assumed away. Everything is REAL by the identity
/// `X^{(u)} − X^{(u)ᴴ} = i∂_kS^{(u)}` together with
/// `∮ Tr_occ B^{(u)} = −∮ 2Re Tr_occ(𝔰^{(u)}U^k)`.
///
/// The response `U^{(u)}` is the standard CPHF solve on the SAME k stack the
/// field uses, with the right-hand side
/// `−[Cᴴ(F^{(u)} + K[P^{S,u}])C − ε_n 𝔰^{(u)}]_vo`, `F^{(u)}(T)` the `q = 0`
/// phased sum of the production `F_R` columns
/// ([`super::perturbation_supercell::phased_perturbation`]) and
/// `P^{S,u} = −2 C_o 𝔰_oo C_oᴴ` the metric density response. Assembling:
///
/// ```text
///   Z*_{κ,αβ} = Z_κ δ_αβ
///               − f [ ⟨Ω_α, U^{(u)}⟩_g  −  Σ_k w_k Re Tr(𝔰_oo Ω_{α,oo})
///                     + Σ_k w_k Re Tr_occ( s_F [CᴴX^{(u)}_αC + i𝔰^{(u)}U^{k_α}] ) ]
///               − Tr(P · ∂F^{AES}_α/∂u_κβ) / N_cells
/// ```
///
/// with `⟨Ω, U⟩_g = Σ_k w_k Σ_vo g Re[conj(Ω)U]`, `g = f = 2` — the SAME
/// contraction and the same factor as `α = −2⟨Ω, U^F⟩_g`, so the big-box
/// gate that pins the scalar of `α` pins this one too. The AES frozen
/// derivative is closed-form (`aes_field_frozen_derivative`: the AES
/// dipoles are linear in `P`, so it is the frozen AES dipole derivative summed
/// over the images of `κ`); the AES response part is inside (a) through `Ω`'s
/// AES block.
///
/// # Why the field is NOT the Hellmann–Feynman index (3 solves)
///
/// Interchanging to `Z* = −[E^{(RF)}_frozen + Tr(P^F F^{(R)}) − Tr(W^F S^{(R)})]`
/// presumes `∂E/∂F = Tr(P h^F)` for a density-independent AO operator `h^F`.
/// There is none: `Ω` is defined in the MO basis and its trace is not the
/// polarization (above). An independent periodic-NDDO implementation of the
/// 3-solve route records that it "gave the wrong tensor"; it is treated here
/// as unproven, and the derivation above needs no field response at all.
///
/// # Sign
///
/// Pinned by the limit of an isolated neutral atom: `X^{(u)} = δ_αβ S` on
/// its own block, so (b) gives `−f N_occ δ_αβ = −Z_κ δ_αβ`, cancelling the
/// ionic term to `Z* = 0` exactly; and by the LiH chain, whose cation must
/// come out positive. The field sign `s_F` is the one the polarizability's
/// big-box gate fixed.
pub fn born_effective_charges_with_columns(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
    columns: &DisplacementColumns,
) -> Result<BornCharges> {
    let stack = FieldStack::prepare(generated, molecule, replication, options, shift)?;
    let cells = stack.cells;
    let nao_primitive = stack.nao_primitive;
    let occupied = stack.occupied;
    let weight = stack.weight();
    let occupancy = 2.0f64;
    if !molecule.len().is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "{} supercell atoms do not divide over {cells} cells",
            molecule.len()
        )));
    }
    let primitive_atoms = molecule.len() / cells;
    let ndof_super = 3 * molecule.len();
    if columns.fock.len() != ndof_super || columns.overlap.len() != ndof_super {
        return Err(GxtbError::DimensionMismatch {
            context: "Born charges: displacement columns".to_string(),
            expected: format!("{ndof_super} columns"),
            actual: format!(
                "{} Fock / {} overlap",
                columns.fock.len(),
                columns.overlap.len()
            ),
        });
    }
    let ao_atom = primitive_ao_atoms(generated, nao_primitive)?;

    // Valence reference charges of the primitive atoms (cell 0).
    let potential = &generated.scc_potential;
    let mut ionic = vec![0.0f64; primitive_atoms];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        if atom < primitive_atoms {
            ionic[atom] += *potential
                .reference_shell_populations
                .get(shell)
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!("shell {shell} has no reference population"))
                })?;
        }
    }

    // The AES atomic-dipole channel's frozen displacement derivative
    // `−Tr(P ∂F^{AES}_α/∂u_κβ) / N_cells` (all images of κ moved together),
    // in closed form from the frozen AES multipole derivatives. Zero when the
    // channel is absent.
    let aes_frozen = aes_field_frozen_derivative(
        generated,
        primitive_atoms,
        cells,
        columns.atomic_dipoles.as_deref(),
    )?;

    // `Ω_α` as amplitudes, for the ⟨Ω, U⟩_g contraction.
    let operator_amplitudes: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, 1.0))
        .collect::<Result<_>>()?;
    let metric = stack.system.metric();

    let mut tensors = vec![[[0.0f64; 3]; 3]; primitive_atoms];
    let mut frozen = vec![[[0.0f64; 3]; 3]; primitive_atoms];
    let mut worst_imaginary = 0.0f64;
    let mut grid_residue = 0.0f64;
    let mut report = ResponseReport::new();
    for atom in 0..primitive_atoms {
        for beta in 0..3 {
            // The q = 0 displacement perturbation: every image of `atom`
            // moves along `beta` together.
            let perturbation = crate::dfpt::perturbation_supercell::phased_perturbation(
                &columns.fock,
                &columns.overlap,
                stack.working.translations(),
                stack.working.reciprocal(),
                primitive_atoms,
                nao_primitive,
                atom,
                beta,
                [0.0, 0.0, 0.0],
            )?;
            let imaginary = perturbation.imaginary_magnitude();
            if imaginary != 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "the q = 0 displacement perturbation carries an imaginary part \
                     ({imaginary:.3e}); every phase is exactly 1 at q = 0"
                )));
            }
            let mut fock_cells = Vec::with_capacity(cells);
            let mut overlap_cells = Vec::with_capacity(cells);
            for cell in 0..cells {
                fock_cells.push(perturbation.fock_block(cell)?.0.clone());
                overlap_cells.push(perturbation.overlap_block(cell)?.0.clone());
            }
            if stack.shifted {
                fock_cells = retranslate_blocks(&fock_cells, stack.torus, &stack.cell_shift, true)?;
                overlap_cells =
                    retranslate_blocks(&overlap_cells, stack.torus, &stack.cell_shift, true)?;
            }
            // `∂S/∂u(T)` on the minimum-image family, for the ket-cell
            // `−T` factor of `X^{(u)}`.
            let overlap_images = stack.images.relabel(&overlap_cells)?;

            // Per-k MO projections of the perturbation.
            let mut fock_mo = Vec::with_capacity(cells);
            let mut overlap_mo = Vec::with_capacity(cells);
            let mut metric_density = Vec::with_capacity(cells);
            for (index, derivative) in stack.derivatives.iter().enumerate() {
                let k = stack.kpoints_cartesian[index];
                let f_k = bloch_matrix(&fock_cells, &stack.cell_translations, k)?;
                let s_k = bloch_matrix(&overlap_cells, &stack.cell_translations, k)?;
                let f_mo = mo_project(&derivative.coefficients, &f_k)?;
                let s_mo = mo_project(&derivative.coefficients, &s_k)?;
                // P^{S,u}(k) = w_k · C_o (−2 𝔰_oo) C_oᴴ.
                let c = &derivative.coefficients;
                let nao = c.nrows();
                let mut core = Mat::<c64>::zeros(nao, occupied);
                for mu in 0..nao {
                    for n in 0..occupied {
                        let mut acc = c64::new(0.0, 0.0);
                        for m in 0..occupied {
                            acc += c[(mu, m)] * s_mo[(m, n)];
                        }
                        core[(mu, n)] = acc * (-2.0 * weight);
                    }
                }
                let mut block = Mat::<c64>::zeros(nao, nao);
                for mu in 0..nao {
                    for nu in 0..nao {
                        let mut acc = c64::new(0.0, 0.0);
                        for n in 0..occupied {
                            acc += core[(mu, n)] * c[(nu, n)].conj();
                        }
                        block[(mu, nu)] = acc;
                    }
                }
                metric_density.push(block);
                fock_mo.push(f_mo);
                overlap_mo.push(s_mo);
            }
            // The kernel response of the known metric density, then the
            // right-hand side `−[𝔉 + 𝔎 − ε_n 𝔰]_vo`.
            let kernel_image = stack.apply_kernel(
                generated,
                options,
                &Density::k_stacked(metric_density),
                &mut worst_imaginary,
                "the metric density response P^{S,u}",
            )?;
            let kernel_blocks = kernel_image.k_blocks(0)?;
            let mut rhs_per_k = Vec::with_capacity(cells);
            for (index, derivative) in stack.derivatives.iter().enumerate() {
                let k_mo = mo_project(&derivative.coefficients, &kernel_blocks[index])?;
                let bands = derivative.bands();
                let mut block = Mat::<c64>::zeros(bands, bands);
                for m in 0..bands {
                    for n in 0..bands {
                        block[(m, n)] = fock_mo[index][(m, n)] + k_mo[(m, n)]
                            - overlap_mo[index][(m, n)] * derivative.energies[n];
                    }
                }
                rhs_per_k.push(block);
            }
            let rhs = amplitude_from_operator(&stack.system, &rhs_per_k, -1.0)?;
            let label = format!("u(atom {atom}, {}) [PBC d/dk Z*]", ["x", "y", "z"][beta]);
            let solution = {
                let imaginary_probe = &mut worst_imaginary;
                let mut kernel = |density: &Density<c64>| -> Result<Density<c64>> {
                    stack.apply_kernel(
                        generated,
                        options,
                        density,
                        imaginary_probe,
                        "the displacement response",
                    )
                };
                solver::solve(&stack.system, &mut kernel, &rhs, &label, config)?
            };
            report.absorb(&solution);

            for alpha in 0..3 {
                // (a), virtual–occupied: the solved response.
                let response =
                    -occupancy * metric.inner(&operator_amplitudes[alpha], &solution.amplitudes)?;
                // Frozen X^{(u)}_α blocks on the minimum-image family.
                let mut x_blocks = position_operator_blocks(
                    &overlap_images,
                    &stack.images.translations,
                    &stack.ao_position,
                    alpha,
                )?;
                if alpha == beta {
                    for (block, overlap) in x_blocks.iter_mut().zip(stack.images.overlap.iter()) {
                        for row in 0..nao_primitive {
                            for col in 0..nao_primitive {
                                let site = 0.5
                                    * ((ao_atom[row] == atom) as u8 as f64
                                        + (ao_atom[col] == atom) as u8 as f64);
                                if site != 0.0 {
                                    block[(row, col)] += site * overlap[(row, col)];
                                }
                            }
                        }
                    }
                }
                let mut frozen_sum = c64::new(0.0, 0.0);
                let mut metric_sum = 0.0f64;
                for (index, derivative) in stack.derivatives.iter().enumerate() {
                    let k = stack.kpoints_cartesian[index];
                    let x_k = bloch_matrix(&x_blocks, &stack.images.translations, k)?;
                    let x_mo = mo_project(&derivative.coefficients, &x_k)?;
                    let rotation = &stack.operators.rotation[alpha][index];
                    let omega = &stack.operators.omega[alpha][index];
                    let s_mo = &overlap_mo[index];
                    let bands = derivative.bands();
                    // (b): Tr_occ( s_F [CᴴX^{(u)}C + i 𝔰^{(u)} U^{k_α}] ).
                    let mut trace = c64::new(0.0, 0.0);
                    for v in 0..occupied {
                        trace += x_mo[(v, v)];
                        let mut covariant = c64::new(0.0, 0.0);
                        for m in 0..bands {
                            covariant += s_mo[(v, m)] * rotation[(m, v)];
                        }
                        trace += covariant * c64::new(0.0, 1.0);
                    }
                    frozen_sum += trace * (stack.sign * weight);
                    // (a), occupied–occupied: −Re Tr(𝔰_oo Ω_oo).
                    let mut oo = c64::new(0.0, 0.0);
                    for m in 0..occupied {
                        for n in 0..occupied {
                            oo += s_mo[(m, n)] * omega[(n, m)];
                        }
                    }
                    metric_sum -= oo.re * weight;
                }
                grid_residue = grid_residue.max(frozen_sum.im.abs());
                let closed_form = -occupancy * (frozen_sum.re + metric_sum);
                let ionic_term = if alpha == beta { ionic[atom] } else { 0.0 };
                let frozen_value = ionic_term + closed_form + aes_frozen[3 * atom + beta][alpha];
                let value = frozen_value + response;
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "a Born charge is not finite".to_string(),
                    ));
                }
                tensors[atom][alpha][beta] = value;
                frozen[atom][alpha][beta] = frozen_value;
            }
        }
    }
    report.emit();

    // The AES frozen term is closed-form, so the columns alone decide.
    let converged_provenance = columns.provenance;
    Ok(BornCharges {
        sum_rule_residual: BornCharges::acoustic_sum_rule_residual(&tensors),
        tensors,
        frozen,
        ionic,
        grid_residue,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings.clone(),
        provenance: Provenance::from_convergence_with(
            converged_provenance,
            report.converged,
            report.max_residual,
            report.iterations,
        ),
    })
}

// The field response at a FINITE wavevector `q` lives in
// `super::field_q::dielectric_response_at_q` (the finite-q dielectric response): the
// q-modulated shell potential on the `(k+q, k)` layout, solved with the
// q-phased kernel of Route B. The deferral this slot used to carry named two
// objects — the `(k+q, k)` matrix elements of the plane wave, which are the
// column-phased shell-potential map the kernel already owns, and the
// macroscopic `G = 0` member, which the phase-folded supercell kernel KEEPS at
// a commensurate `q ≠ 0` (a non-zero reciprocal vector of the BvK supercell
// is not the supercell's `G = 0`) — and both turned out to be present.

/// The virtual–occupied block of a band × band operator as a solver amplitude,
/// scaled (`-1` gives the right-hand side `−Ω_vo`).
pub(super) fn amplitude_from_operator(
    system: &ResponseSystem<c64>,
    per_k: &[Mat<c64>],
    scale: f64,
) -> Result<Amplitude<c64>> {
    let pairs = &system.pairs[0];
    if per_k.len() != pairs.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "field operator k stack".to_string(),
            expected: format!("{} k blocks", pairs.len()),
            actual: format!("{}", per_k.len()),
        });
    }
    let mut blocks = Vec::with_capacity(pairs.len());
    for (pair, operator) in pairs.iter().zip(per_k.iter()) {
        let (nv, no) = pair.resonant_shape();
        let mut resonant = Mat::<c64>::zeros(nv, no);
        for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                resonant[(m_pos, n_pos)] = operator[(m, n)] * scale;
            }
        }
        blocks.push(AmpBlock {
            resonant,
            antiresonant: None,
        });
    }
    Ok(Amplitude {
        blocks: vec![blocks],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water_atoms() -> Vec<Atom> {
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
        ]
    }

    /// NaCl rocksalt, fcc primitive cell.
    fn nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    /// A small water cell — the cheapest periodic fixture in this module,
    /// used by the certificate / channel gates that need a converged periodic
    /// state but no response solve at all.
    fn water_cell() -> Molecule {
        Molecule::new(water_atoms(), 0).expect("water").with_cell(
            Lattice::new([[9.0, 0.0, 0.0], [0.3, 9.0, 0.0], [-0.2, 0.4, 9.0]]).expect("cell"),
        )
    }

    /// GATE on the SUBTRAHEND of [`aes_field_channel`] (design §6, compliance
    /// a review finding).
    ///
    /// The channel is a DIFFERENCE — production field Fock minus the Mulliken
    /// channel this module rebuilds analytically — and nothing downstream can
    /// tell a polluted difference from a real AES operator. Switch the AES
    /// parameters off and the production Fock IS the Mulliken channel, so the
    /// difference must vanish EXACTLY; switch them on and the same difference
    /// must be large. The second half is what stops the first from being a
    /// statement about a zero field Fock.
    #[test]
    fn the_aes_field_channel_vanishes_without_aes() {
        let calc = calculator();
        let molecule = water_cell();

        let mut without = GeneratedScfOptions::default();
        without.include_aes = false;
        let mut state = calc
            .generate_scf_state(&molecule, without)
            .expect("AES-off periodic SCF");
        assert!(
            !aes_channel_active(&state),
            "the AES-off state still carries AES parameters — the fixture no longer isolates \
             the channel"
        );
        let channel = aes_field_channel(&mut state, &molecule).expect("AES-off channel");
        let mut worst_off = 0.0f64;
        for matrix in channel.iter() {
            worst_off = worst_off.max(matrix.max_abs());
        }
        eprintln!("AES-off field channel: max |F^AES| = {worst_off:.3e}");
        assert!(
            worst_off <= 1.0e-14,
            "with AES disabled the production field Fock IS the Mulliken channel, so their \
             difference must vanish; got {worst_off:.3e} — the analytically rebuilt subtrahend \
             does not reproduce production's charge channel"
        );

        // NON-VACUITY: the same subtraction with AES ON must leave a large
        // operator behind, otherwise the assert above would also pass on a
        // field Fock that was simply zero.
        let mut state = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("production periodic SCF");
        assert!(
            aes_channel_active(&state),
            "the production state carries AES"
        );
        let channel = aes_field_channel(&mut state, &molecule).expect("AES-on channel");
        let mut worst_on = 0.0f64;
        for matrix in channel.iter() {
            worst_on = worst_on.max(matrix.max_abs());
        }
        eprintln!("AES-on field channel: max |F^AES| = {worst_on:.3e}");
        assert!(
            worst_on > 1.0e-4,
            "the AES field channel is vacuous with AES ON ({worst_on:.3e}): the zero above \
             then says nothing"
        );
    }

    /// FALSIFIER for the three-place tin-foil certificate (theory §12,
    /// a compliance review).
    ///
    /// (a) `require_consistent` must reject each of the three places
    /// disagreeing, one at a time — the certificate used to be a single-variant
    /// tautology that could not fail at all. (b) `certify` must actually
    /// PRODUCE a disagreement from real objects: a state converged WITHOUT a
    /// cell carries the bare molecular `1/r` γ2, so handing it a periodic
    /// `molecule` is a cluster kernel under a tin-foil observable, and the
    /// whole field response is refused before it can return an ε∞.
    #[test]
    fn the_tin_foil_certificate_rejects_a_mixed_convention() {
        // (a) The pure algebra, all three positions.
        let good = TinFoilCertificate {
            scf_fock: BoundaryCondition::TinFoil,
            response_kernel: BoundaryCondition::TinFoil,
            observable: BoundaryCondition::TinFoil,
        };
        assert_eq!(
            good.require_consistent().expect("a consistent certificate"),
            BoundaryCondition::TinFoil
        );
        for (label, bad) in [
            (
                "scf_fock",
                TinFoilCertificate {
                    scf_fock: BoundaryCondition::Cluster,
                    ..good
                },
            ),
            (
                "response_kernel",
                TinFoilCertificate {
                    response_kernel: BoundaryCondition::Cluster,
                    ..good
                },
            ),
            (
                "observable",
                TinFoilCertificate {
                    observable: BoundaryCondition::Cluster,
                    ..good
                },
            ),
        ] {
            let error = bad
                .require_consistent()
                .expect_err("a mixed convention must be refused");
            assert!(
                error
                    .to_string()
                    .contains("tin-foil three-place check failed"),
                "{label}: unexpected message {error}"
            );
        }

        // (b) The same disagreement, produced from real objects rather than
        // written down: a MOLECULAR converged state under a periodic molecule.
        let calc = calculator();
        let molecular = Molecule::new(water_atoms(), 0).expect("water");
        let options = GeneratedScfOptions::default();
        let mut state = calc
            .generate_scf_state(&molecular, options.clone())
            .expect("molecular SCF");
        let crystal = water_cell();
        let certificate =
            TinFoilCertificate::certify(&state, &crystal, &options).expect("certificate");
        assert_eq!(certificate.scf_fock, BoundaryCondition::Cluster);
        assert_eq!(certificate.observable, BoundaryCondition::TinFoil);
        let error = dielectric_response(
            &mut state,
            &crystal,
            [1, 1, 1],
            &options,
            &ResponseSolverConfig::default(),
            None,
        )
        .expect_err("a molecular kernel under a cell must be refused");
        eprintln!("falsifier refusal: {error}");
        assert!(
            error
                .to_string()
                .contains("tin-foil three-place check failed"),
            "unexpected message: {error}"
        );

        // And the solvation arm: an ALPB request turns the RESPONSE kernel
        // into a cluster operator in the middle of a periodic solve.
        let mut solvated = options.clone();
        solvated.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .expect("ALPB water"),
        );
        let periodic_state = calc
            .generate_scf_state(&crystal, options.clone())
            .expect("periodic SCF");
        let certificate =
            TinFoilCertificate::certify(&periodic_state, &crystal, &solvated).expect("certificate");
        assert_eq!(certificate.scf_fock, BoundaryCondition::TinFoil);
        assert_eq!(certificate.response_kernel, BoundaryCondition::Cluster);
        assert!(
            certificate.require_consistent().is_err(),
            "a cluster response kernel under a tin-foil SCF must be refused"
        );
    }

    /// design §3 / a compliance review: a SMEARED periodic state is refused
    /// with a typed deferral naming the occupation-response stage.
    ///
    /// `FieldStack::prepare` synthesises integer band occupations, so without
    /// this refusal an `--etemp > 0` run would compute ε∞ against an aufbau
    /// filling of a Fermi–Dirac state and report it as a result.
    #[test]
    fn a_smeared_periodic_state_is_refused() {
        let calc = calculator();
        let molecule = water_cell();
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(0.01);
        assert!(
            options.resolved_electronic_kt() > 0.0,
            "the fixture did not actually switch smearing on"
        );
        let mut state = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("smeared periodic SCF");
        let error = dielectric_response(
            &mut state,
            &molecule,
            [1, 1, 1],
            &options,
            &ResponseSolverConfig::default(),
            None,
        )
        .expect_err("a smeared filling must be refused");
        eprintln!("H2 smeared-filling refusal: {error}");
        let GxtbError::NotImplemented { stage, .. } = &error else {
            panic!("expected a typed deferral, got {error:?}");
        };
        assert!(
            stage.contains("the q-phased kernel and incommensurate q"),
            "stage is {stage}"
        );
    }

    /// Silicon, diamond structure, fcc primitive cell — the NON-POLAR partner
    /// fixture (NaCl is the polar one).
    fn silicon() -> Molecule {
        let a = 5.431 * 1.889_726_124_626_1;
        let h = a / 2.0;
        let q = a / 4.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 14,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 14,
                    position: [q, q, q],
                },
            ],
            0,
        )
        .expect("Si")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    fn run(
        primitive: &Molecule,
        replication: [usize; 3],
        shift: Option<&RepresentativeShift>,
    ) -> (DielectricResponse, GeneratedScfState, Molecule) {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let options = GeneratedScfOptions::default();
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let response = dielectric_response(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            &ResponseSolverConfig::default(),
            shift,
        )
        .expect("dielectric response");
        (response, state, supercell.molecule)
    }

    /// THE LOAD-BEARING GATE (design §6 (i)): a molecule in a large box must
    /// reproduce its own molecular polarizability.
    ///
    /// Every other check here is structural — symmetry, positive definiteness,
    /// representative independence — and a WRONG SCALAR passes all of them. A
    /// missing factor 2 (the conjugate mirror of the resonant block), a
    /// flipped `s_F`, a depolarizing rather than tin-foil kernel: only a
    /// comparison against an independently gated number catches those, and
    /// this is it.
    #[test]
    fn the_big_box_limit_reproduces_the_molecular_polarizability() {
        let calc = calculator();
        let isolated = Molecule::new(water_atoms(), 0).expect("water");
        let molecular = crate::response::static_polarizability(
            &calc,
            &isolated,
            &GeneratedScfOptions::default(),
        )
        .expect("molecular polarizability");
        let reference = molecular.isotropic();
        assert!(
            reference > 1.0,
            "the molecular polarizability collapsed — vacuous probe"
        );

        // TWO box sizes, so the residual is shown to be a LIMIT rather than a
        // bias: a systematic error (a factor, a convention) would not shrink.
        let mut measured = Vec::new();
        for side in [18.0_f64, 28.0] {
            let cell = Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]])
                .expect("cubic box");
            let boxed = Molecule::new(water_atoms(), 0)
                .expect("water")
                .with_cell(cell);
            let (response, _, _) = run(&boxed, [2, 1, 1], None);
            response
                .require_converged()
                .expect("converged field response");
            let mut worst = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    worst = worst.max(
                        (response.polarizability[a][b] - molecular.tensor[a][b]).abs() / reference,
                    );
                }
            }
            let cell_isotropic = (response.polarizability[0][0]
                + response.polarizability[1][1]
                + response.polarizability[2][2])
                / 3.0;
            let isotropic_relative = (cell_isotropic - reference).abs() / reference;
            eprintln!(
                "the periodic electric-field response big-box gate [L = {side} bohr, V = {:.1} bohr^3]: alpha_cell(iso) = \
                 {cell_isotropic:.6} vs molecular {reference:.6} bohr^3 (relative \
                 {isotropic_relative:.3e}); worst relative element deviation {worst:.3e}; \
                 eps_inf diagonal = [{:.8}, {:.8}, {:.8}]",
                response.volume,
                response.epsilon_infinity[0][0],
                response.epsilon_infinity[1][1],
                response.epsilon_infinity[2][2]
            );
            assert!(
                cell_isotropic > 0.5 * reference,
                "the periodic polarizability is not even the right order of magnitude: \
                 {cell_isotropic} vs {reference}"
            );
            measured.push((side, worst, isotropic_relative));
        }
        let (_, small_worst, _) = measured[0];
        let (large_side, large_worst, large_isotropic) = measured[1];
        eprintln!(
            "the periodic electric-field response big-box convergence: worst element deviation {small_worst:.3e} -> \
             {large_worst:.3e} on going from 18 to {large_side} bohr"
        );
        assert!(
            large_worst < small_worst,
            "the deviation did not shrink with the box ({small_worst:.3e} -> {large_worst:.3e}): \
             it is a bias, not a finite-size effect"
        );
        assert!(
            large_isotropic <= 1.0e-3,
            "the big-box limit misses the molecular polarizability by {large_isotropic:.3e} \
             relative (isotropic)"
        );
        assert!(
            large_worst <= 2.0e-3,
            "the big-box limit misses a polarizability ELEMENT by {large_worst:.3e} relative to \
             the isotropic mean"
        );
    }

    /// GATE (design §6 (iv)): `ε∞` symmetric and positive definite, on BOTH a
    /// polar (NaCl) and a non-polar (Si) crystal, and NOT the identity — an
    /// all-zero response would pass symmetry and would be caught here.
    #[test]
    fn epsilon_infinity_is_symmetric_and_positive_definite() {
        for (name, primitive) in [("NaCl", nacl()), ("Si", silicon())] {
            let (response, _, _) = run(&primitive, [3, 1, 1], None);
            response
                .require_converged()
                .expect("converged field response");
            let asymmetry = response.epsilon_asymmetry();
            let smallest = response
                .epsilon_minimum_eigenvalue()
                .expect("eigenvalues of eps");
            let departure = (0..3)
                .map(|a| (response.epsilon_infinity[a][a] - 1.0).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "the periodic electric-field response gate [{name}]: eps_inf = {:?}, alpha_cell = {:?} bohr^3, V = {:.3} bohr^3, \
                 asymmetry {asymmetry:.3e}, min eigenvalue {smallest:.6}, |Omega - Omega^H| = \
                 {:.3e}, Im b(T)/scale = {:.3e}, residual {:.2e} in {} CG steps",
                response.epsilon_infinity,
                response.polarizability,
                response.volume,
                response.operator_hermiticity,
                response.real_space_imaginary,
                response.residual,
                response.iterations
            );
            assert!(
                departure > 1.0e-3,
                "[{name}] eps_inf is the identity — the response is vacuous"
            );
            assert!(
                asymmetry <= 1.0e-8,
                "[{name}] eps_inf is not symmetric: {asymmetry:.3e}"
            );
            assert!(
                smallest > 0.0,
                "[{name}] eps_inf is not positive definite: smallest eigenvalue {smallest}"
            );
        }
    }

    /// GATE (design §6): shifting ONE atom's periodic representative by a
    /// lattice vector leaves `ε∞` alone.
    ///
    /// This is the sharpest check in the module. The lattice-periodic part
    /// `½(τ_μ+τ_ν)S` and the covariant part `iU^k` are EACH representative
    /// dependent — under the relabelling they pick up `+CᴴSΔC` and `−CᴴSΔC` —
    /// so only a construction in which the two halves come from one functional
    /// survives it. An implementation that dropped the covariant term (the
    /// standard tight-binding on-site treatment) fails this and passes every
    /// other gate in the file.
    #[test]
    fn epsilon_is_independent_of_the_periodic_representative() {
        let primitive = nacl();
        let replication = [3usize, 1, 1];
        let (plain, state, molecule) = run(&primitive, replication, None);
        let nao = plain_nao(&state, &molecule, replication);
        let ao_atom = primitive_ao_atoms(&state, nao).expect("AO atoms");
        // Move every AO of primitive atom 1 (Cl) into BvK cell 1.
        let cell_shift: Vec<usize> = ao_atom
            .iter()
            .map(|&atom| if atom == 1 { 1 } else { 0 })
            .collect();
        assert!(
            cell_shift.iter().any(|&c| c != 0),
            "the shift is empty — vacuous probe"
        );
        let shift = RepresentativeShift { cell_shift };
        let (shifted, _, _) = run(&primitive, replication, Some(&shift));

        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst
                    .max((plain.epsilon_infinity[a][b] - shifted.epsilon_infinity[a][b]).abs());
                scale = scale
                    .max((plain.epsilon_infinity[a][b] - if a == b { 1.0 } else { 0.0 }).abs());
            }
        }
        eprintln!(
            "the periodic electric-field response representative gate: worst |eps(shifted) - eps(plain)| = {worst:.3e} \
             (|eps - I| scale {scale:.3e}); plain {:?}, shifted {:?}",
            plain.epsilon_infinity, shifted.epsilon_infinity
        );
        assert!(scale > 1.0e-3, "eps_inf is the identity — vacuous probe");
        assert!(
            worst <= 1.0e-10,
            "a change of periodic representative moved eps_inf by {worst:.3e}: the \
             lattice-periodic and covariant halves of the field operator are inconsistent"
        );
    }

    fn plain_nao(state: &GeneratedScfState, molecule: &Molecule, replication: [usize; 3]) -> usize {
        let cells: usize = replication.iter().product();
        let _ = molecule;
        state.overlap.nrows() / cells
    }

    // -----------------------------------------------------------------------
    // Born charges
    // -----------------------------------------------------------------------

    /// A POLAR LiH chain along `x` with vacuum in `y`/`z` (the Berry module's
    /// fixture: `P_x` is determined by the `x` string alone).
    fn lithium_hydride_chain(displacement: [f64; 3], atom_index: usize) -> Molecule {
        let a = 8.0_f64;
        let vacuum = 16.0_f64;
        let mut atoms = vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ];
        for axis in 0..3 {
            atoms[atom_index].position[axis] += displacement[axis];
        }
        Molecule::new(atoms, 0).expect("LiH chain").with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    }

    /// A HOMONUCLEAR H₄ chain along `x` with four DIFFERENT spacings, so
    /// there is no inversion centre and the atoms carry small but non-zero
    /// Mulliken charges. Four electrons, two occupied bands, dimerized —
    /// an insulator. The falsifier fixture.
    fn hydrogen_chain(displacement: [f64; 3], atom_index: usize) -> Molecule {
        let a = 8.7_f64;
        let vacuum = 16.0_f64;
        let mut atoms: Vec<Atom> = [0.0_f64, 1.45, 4.05, 5.6]
            .iter()
            .map(|&x| Atom {
                atomic_number: 1,
                position: [x, 0.0, 0.0],
            })
            .collect();
        for axis in 0..3 {
            atoms[atom_index].position[axis] += displacement[axis];
        }
        Molecule::new(atoms, 0).expect("H4 chain").with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    }

    /// `Z*` through the `d/dk` route on a primitive cell replicated
    /// `replication` times, with the derivative buffers the displacement
    /// columns need.
    fn born(
        primitive: &Molecule,
        replication: [usize; 3],
        shift: Option<&RepresentativeShift>,
    ) -> (BornCharges, GeneratedScfState, Molecule) {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let charges = born_effective_charges(
            &calc,
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            &ResponseSolverConfig::default(),
            shift,
        )
        .expect("Born charges");
        (charges, state, supercell.molecule)
    }

    /// The Berry-phase polarization of one displaced chain geometry — the
    /// REFERENCE route, sharing nothing with the response solve but the SCF.
    fn berry_polarization_of(
        primitive: &Molecule,
        replication: [usize; 3],
    ) -> (crate::dfpt::berry::BerryPolarization, f64) {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let options = GeneratedScfOptions::default();
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options)
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");
        let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)
            .expect("AO centres");
        let images = BlochImages::of(&ground, &ao_position).expect("minimum-image family");
        let aes = aes_field_channel(&mut state, &supercell.molecule).expect("AES field channel");
        let cells: usize = replication.iter().product();
        let volume = supercell.molecule.cell().expect("cell").volume() / cells as f64;
        let polarization = crate::dfpt::berry::berry_polarization(
            &images,
            &ground,
            &state,
            &supercell.molecule,
            &ao_position,
            &aes,
        )
        .expect("Berry polarization");
        (polarization, volume)
    }

    /// One Born-charge COLUMN `Z*_{κ,·x}` from a Richardson-extrapolated
    /// central difference of the Berry polarization — `(4 D_{h/2} − D_h)/3`,
    /// so the reference's own truncation is `O(h⁴)` and does not compete
    /// with the tolerance it arbitrates.
    fn berry_column(
        chain: &dyn Fn([f64; 3], usize) -> Molecule,
        atom: usize,
        replication: [usize; 3],
        step: f64,
    ) -> [f64; 3] {
        let column_at = |h: f64| -> [f64; 3] {
            let mut ends = Vec::new();
            let mut volume = 0.0;
            for sign in [-1.0f64, 1.0] {
                let (polarization, v) =
                    berry_polarization_of(&chain([sign * h, 0.0, 0.0], atom), replication);
                volume = v;
                ends.push(polarization);
            }
            let (column, determined) =
                crate::dfpt::berry::born_charge_column(&ends[0], &ends[1], h, volume)
                    .expect("Berry Born column");
            assert!(determined[0], "P_x is not determined on this chain");
            column
        };
        let coarse = column_at(step);
        let fine = column_at(0.5 * step);
        let mut out = [0.0f64; 3];
        for axis in 0..3 {
            out[axis] = (4.0 * fine[axis] - coarse[axis]) / 3.0;
        }
        out
    }

    /// Fit `v(N) = a + b/N² + c/N⁴` through three string lengths and return
    /// `a` — the `N → ∞` limit of a Wilson loop whose leading error is
    /// `O(Δk²)`. Three points, three unknowns: Cramer's rule on the 3×3.
    fn wilson_loop_limit(ns: [usize; 3], values: [f64; 3]) -> f64 {
        let rows: Vec<[f64; 3]> = ns
            .iter()
            .map(|&n| {
                let x = 1.0 / (n as f64 * n as f64);
                [1.0, x, x * x]
            })
            .collect();
        let det3 = |m: &[[f64; 3]; 3]| {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        };
        let matrix = [rows[0], rows[1], rows[2]];
        let mut replaced = matrix;
        for (row, &value) in replaced.iter_mut().zip(values.iter()) {
            row[0] = value;
        }
        det3(&replaced) / det3(&matrix)
    }

    /// The Berry-route Born charge `Z*_{κ,xx}` of a chain at three string
    /// lengths, its fitted `N → ∞` limit, and the `1/N²` ratio of the first
    /// two deviations from that limit.
    fn berry_limit(
        chain: &dyn Fn([f64; 3], usize) -> Molecule,
        atom: usize,
        ns: [usize; 3],
        label: &str,
    ) -> (f64, f64) {
        let mut values = [0.0f64; 3];
        for (slot, &n) in ns.iter().enumerate() {
            values[slot] = berry_column(chain, atom, [n, 1, 1], 0.02)[0];
        }
        let limit = wilson_loop_limit(ns, values);
        let ratio = (values[0] - limit) / (values[1] - limit);
        eprintln!(
            "the periodic electric-field response Berry route [{label}] atom {atom}: Z*_xx = {:.6} / {:.6} / {:.6} e at N = {:?}, \
             fitted limit {limit:.6} e, deviation ratio N{}→N{} = {ratio:.3} (1/N² would be {:.3})",
            values[0],
            values[1],
            values[2],
            ns,
            ns[0],
            ns[1],
            (ns[1] as f64 / ns[0] as f64).powi(2)
        );
        (limit, ratio)
    }

    /// GATE (design §6 (ii) + (iii)): `Z*` from the `d/dk` route against the
    /// Berry-phase finite difference on the polar LiH chain, plus the
    /// acoustic sum rule of the `d/dk` tensor and the sign (the cation is
    /// positive).
    ///
    /// # How the two routes are compared, and why not directly
    ///
    /// The `d/dk` route is a trapezoidal sum of a smooth periodic integrand
    /// and converges exponentially in the BvK length: measured `0.775290 →
    /// 0.775199 e` for `N = 4 → 6`. The Wilson loop converges as `O(Δk²)`:
    /// measured `0.8338 → 0.8014 e`, deviations in the ratio `2.24 = (6/4)²`.
    /// A direct comparison at any affordable `N` therefore measures the
    /// REFERENCE's discretization (`6e-2 e` at `N = 4`), not the derivative.
    /// The gate asserts the `1/N²` scaling of the Berry route (deviation ratio
    /// `N=4 → N=6` in `[1.9, 2.7]`), fits its `N → ∞` limit through three
    /// string lengths, and compares THAT to the `d/dk` value at the design notes
    /// tolerance. The `d/dk` drift between `N = 4` and `6` is asserted small
    /// separately, so the gate cannot be satisfied by two routes drifting
    /// together.
    ///
    /// # The acoustic sum rule
    ///
    /// Until the periodic AES F_R ledger item closed the residual was `1.4e-6 e` at
    /// `N = 4` and `5.6e-7` at `N = 6`: the cell-preserving FD rows of the AES
    /// channels in the `F_R` columns entered the solved response and the sum
    /// over atoms did not cancel their error (a truncation plus the jump
    /// noise of the periodic AES cutoffs, see
    /// `periodic::neighbors::hard_cutoff_crossing_margin`). With the analytic
    /// periodic AES `F_R`
    /// and the closed-form AES Born term the residual is `4.853e-11 e` at both
    /// `N`, all of it in the closed-form part (the response adds nothing
    /// measurable). Gated at `1e-9 e`.
    #[test]
    fn born_charges_match_the_berry_reference_on_a_polar_chain() {
        let chain = |displacement: [f64; 3], atom: usize| lithium_hydride_chain(displacement, atom);
        // d/dk at two string lengths.
        let mut analytic = Vec::new();
        for n in [4usize, 6] {
            let replication = [n, 1, 1];
            let (charges, _, _) = born(&lithium_hydride_chain([0.0; 3], 0), replication, None);
            assert!(
                charges.converged,
                "a displacement solve did not converge: {:?}",
                charges.warnings
            );
            let frozen_asr = BornCharges::acoustic_sum_rule_residual(&charges.frozen);
            eprintln!(
                "the periodic electric-field response Z* gate [LiH chain, [{n},1,1]]: Z*(Li) = {:?}, Z*(H) = {:?}, closed-form only \
                 Li {:?}; ASR residual {:.3e} e (closed-form part {frozen_asr:.3e}), grid residue \
                 {:.3e}, residual {:.2e} in {} CG steps, provenance {:?}",
                charges.tensors[0],
                charges.tensors[1],
                charges.frozen[0],
                charges.sum_rule_residual,
                charges.grid_residue,
                charges.residual,
                charges.iterations,
                charges.provenance
            );
            assert!(
                charges.tensors[0][0][0] > 0.3,
                "the lithium Born charge is not that of a cation: {}",
                charges.tensors[0][0][0]
            );
            assert!(
                charges.sum_rule_residual <= 1.0e-9,
                "the acoustic sum rule is violated by {:.3e} e",
                charges.sum_rule_residual
            );
            analytic.push(charges);
        }
        let drift = (0..2)
            .map(|atom| (analytic[1].tensors[atom][0][0] - analytic[0].tensors[atom][0][0]).abs())
            .fold(0.0f64, f64::max);
        // The Berry route at three string lengths, extrapolated.
        let ns = [4usize, 6, 8];
        let mut worst = 0.0f64;
        for atom in 0..2 {
            let (limit, ratio) = berry_limit(&chain, atom, ns, "LiH chain");
            let value = analytic[1].tensors[atom][0][0];
            eprintln!(
                "the periodic electric-field response Z* gate [LiH chain] atom {atom}: Z*_xx(d/dk, N=6) = {value:.6} e vs Berry \
                 limit {limit:.6} e (Δ = {:.3e})",
                value - limit
            );
            assert!(
                (1.9..=2.7).contains(&ratio),
                "the Berry route's deviations do not scale as 1/N^2 (ratio {ratio:.3}): the \
                 extrapolation would be meaningless"
            );
            worst = worst.max((value - limit).abs());
        }
        eprintln!(
            "the periodic electric-field response Z* gate [LiH chain]: d/dk drift N=4→6 {drift:.3e} e; worst |Z*(d/dk) - \
             Z*(Berry, N→∞)| = {worst:.3e} e"
        );
        assert!(
            drift <= 5.0e-4,
            "the d/dk Born charge is not converged in the string length: drift {drift:.3e} e"
        );
        assert!(
            worst <= 1.0e-4,
            "the d/dk Born charge misses the extrapolated Berry reference by {worst:.3e} e"
        );
    }

    /// THE LOAD-BEARING SCALAR GATE FOR `Z*` (the analogue of the big-box
    /// gate for `α`): a molecule in a large box must reproduce its own
    /// molecular atomic polar tensor `∂μ/∂R` — the production
    /// [`crate::response::apt::analytic_apt`], whose four closed-form pieces
    /// (static charge, Mulliken charge flow, frozen AES dipoles, AES density
    /// response) are gated independently against a field-difference route.
    ///
    /// In the box limit the covariant pieces vanish (`S(T ≠ 0) → 0`), so this
    /// pins the sign, the occupation factor, the metric term and the AES
    /// rows; the periodic pieces are pinned separately by the Berry
    /// cross-gate and the representative gate.
    #[test]
    fn the_big_box_limit_reproduces_the_molecular_atomic_polar_tensor() {
        let calc = calculator();
        let isolated = Molecule::new(water_atoms(), 0).expect("water");
        let apt =
            crate::response::apt::analytic_apt(&calc, &isolated, &GeneratedScfOptions::default())
                .expect("molecular APT");
        let mut measured = Vec::new();
        let mut tensors = Vec::new();
        for side in [14.0_f64, 20.0] {
            let cell = Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]])
                .expect("cubic box");
            let boxed = Molecule::new(water_atoms(), 0)
                .expect("water")
                .with_cell(cell);
            let (charges, _, _) = born(&boxed, [2, 1, 1], None);
            assert!(charges.converged, "a displacement solve did not converge");
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for atom in 0..3 {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let reference = apt[3 * atom + beta][alpha];
                        worst = worst.max((charges.tensors[atom][alpha][beta] - reference).abs());
                        scale = scale.max(reference.abs());
                    }
                }
            }
            tensors.push(charges.tensors.clone());
            eprintln!(
                "the periodic electric-field response Z* big-box gate [L = {side} bohr, [2,1,1]]: worst |Z* - APT| = {worst:.3e} e \
                 (|APT| scale {scale:.3}); Z*(O) = {:?}, APT(O) rows = {:?} {:?} {:?}; ASR residual \
                 {:.3e} e, grid residue {:.3e}",
                charges.tensors[0],
                apt[0],
                apt[1],
                apt[2],
                charges.sum_rule_residual,
                charges.grid_residue
            );
            assert!(scale > 0.3, "the APT vanished — vacuous probe");
            measured.push(worst);
        }
        // The residual is the field of the periodic images of the induced
        // dipoles, `∝ 1/L³`: measured `1.22e-2 → 4.31e-3 e` for `L = 14 →
        // 20` (ratio 2.83 against `(20/14)³ = 2.92`). So the gate asserts
        // that scaling and extrapolates in `1/L³` — the same Richardson
        // attribution the other gates use.
        let ratio = measured[0] / measured[1];
        let (small, large) = (14.0_f64.powi(3), 20.0_f64.powi(3));
        let mut extrapolated_worst = 0.0f64;
        for atom in 0..3 {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let (a, b) = (tensors[0][atom][alpha][beta], tensors[1][atom][alpha][beta]);
                    let limit = (large * b - small * a) / (large - small);
                    extrapolated_worst =
                        extrapolated_worst.max((limit - apt[3 * atom + beta][alpha]).abs());
                }
            }
        }
        eprintln!(
            "the periodic electric-field response Z* big-box convergence: worst |Z* - APT| {:.3e} -> {:.3e} e on going from 14 to \
             20 bohr (ratio {ratio:.2}, 1/L^3 would be {:.2}); 1/L^3-extrapolated worst \
             {extrapolated_worst:.3e} e",
            measured[0],
            measured[1],
            large / small
        );
        assert!(
            (2.0..=4.0).contains(&ratio),
            "the deviation from the molecular APT does not scale as 1/L^3 (ratio {ratio:.2}): a \
             bias, not a finite-size effect"
        );
        assert!(
            extrapolated_worst <= 5.0e-4,
            "the big-box limit misses the molecular APT by {extrapolated_worst:.3e} e"
        );
    }

    /// FALSIFIER (the acoustic sum rule cannot be one): a HOMONUCLEAR chain.
    ///
    /// `Σ_κ Z*_κ = 0` is satisfied EXACTLY by an implementation with no
    /// electronic response at all, because a neutral cell's net charges
    /// already sum to zero. What is asserted here is that on a chain of one
    /// element the SOLVED response is load-bearing — the full tensor and the
    /// closed-form-only tensor differ by far more than the gate tolerance
    /// (measured `0.20 e` against the `1e-2` floor) — while the full tensor
    /// still satisfies the sum rule and still agrees with the Berry
    /// reference.
    ///
    /// # String-length convergence, MEASURED — why `d/dk` is read at `N = 8`
    ///
    /// The `d/dk` route is a trapezoidal sum of a periodic analytic
    /// integrand: its error is geometric, `∝ ρ^{−N}` with `ρ = e^{a/ξ}` set
    /// by the real-space decay length `ξ` of the response — NOT by the gap,
    /// which is `0.371 Eh` here, wider than LiH's. On this chain the
    /// intercell H–H contacts are 2.6 and 3.1 bohr, where the 1s overlap is
    /// still large, so `ξ` is long and the convergence slow. Measured drifts
    /// of `Z*_xx` (worst atom): `3.3e-3 (N = 4→6)`, `1.8e-4 (6→8)`,
    /// `9.2e-6 (8→10)` e — ratios `18.4` and `19.6` per `ΔN = 2`, the same
    /// for every atom (18.4 / 19.0 / 18.4 / 18.7, then 19.6 / 20.0 / 19.6 /
    /// 19.8), against `≤ 2.9` for any algebraic tail (`1/N²` gives 2.86,
    /// `1/N` 2.0). The LiH chain of the sibling gate drifts `9e-5` at the
    /// same lengths. So `N = 6` is NOT converged on this fixture
    /// (`3.3e-3` against the `5e-4` gate), and `Z*(N = 6)` misses the Berry
    /// limit by `1.7e-4` — exactly the geometric tail, not a defect: a defect
    /// is size-independent and would survive as the SAME offset at every
    /// `N`, whereas here every atom's `d/dk` value walks toward the Berry
    /// limit at one common rate and the `N = 8` values sit within `1.0e-5`
    /// of it (`−3.5e-6 / +0.8e-6 / −7.7e-6 / +1.0e-5` e), which IS the
    /// predicted tail `drift/(ratio − 1) = 1.8e-4/17.4 = 1.0e-5`.
    ///
    /// The gate therefore keeps both tolerances (`5e-4` drift, `1e-4`
    /// agreement) and reads the `d/dk` route where it has converged, with
    /// the convergence itself asserted rather than assumed: (i) the drift
    /// ratio `(4→6)/(6→8)` must be `≥ 4` — geometric, unreachable by an
    /// algebraic tail, and the line a size-DEPENDENT defect (a `G = 0`
    /// member `∝ 1/N`, a minimum-image slip) would cross; (ii) the `6→8`
    /// drift must be under `5e-4`; (iii) `Z*(N = 8)`, whose remaining tail
    /// is `drift/(ratio − 1) ≈ 1e-5`, must agree with the extrapolated Berry
    /// limit to `1e-4`. The sweep behind these numbers is
    /// `falsifier_size_sweep` (`--ignored`).
    #[test]
    fn a_homonuclear_chain_falsifies_a_response_free_born_charge() {
        let chain = |displacement: [f64; 3], atom: usize| hydrogen_chain(displacement, atom);
        let mut analytic = Vec::new();
        let string_lengths = [4usize, 6, 8];
        for n in string_lengths {
            let (charges, _, _) = born(&hydrogen_chain([0.0; 3], 0), [n, 1, 1], None);
            assert!(
                charges.converged,
                "a displacement solve did not converge: {:?}",
                charges.warnings
            );
            let mut response_share = 0.0f64;
            let mut static_share = 0.0f64;
            for atom in 0..4 {
                let value = charges.tensors[atom][0][0];
                let frozen = charges.frozen[atom][0][0];
                eprintln!(
                    "the periodic electric-field response falsifier [H4 chain, [{n},1,1]] atom {atom}: Z*_xx(d/dk) = {value:.6} e, \
                     closed-form only {frozen:.6} e, ionic Z = {:.3}",
                    charges.ionic[atom]
                );
                response_share = response_share.max((value - frozen).abs());
                static_share = static_share.max(value.abs());
            }
            eprintln!(
                "the periodic electric-field response falsifier [H4 chain, [{n},1,1]]: ASR residual {:.3e} e, largest response \
                 contribution {response_share:.3e} e, largest |Z*| {static_share:.3e} e",
                charges.sum_rule_residual
            );
            assert!(
                charges.sum_rule_residual <= 1.0e-6,
                "the acoustic sum rule is violated by {:.3e} e",
                charges.sum_rule_residual
            );
            assert!(
                response_share > 1.0e-2,
                "the solved response changes no Born charge by more than 1e-2 e \
                 ({response_share:.3e}): a response-free implementation would pass every other \
                 assert here"
            );
            analytic.push(charges);
        }
        // The d/dk route's own convergence law: successive drifts and their
        // ratio (geometric ≫ algebraic).
        let drift_between = |first: usize, second: usize| -> f64 {
            (0..4)
                .map(|atom| {
                    (analytic[second].tensors[atom][0][0] - analytic[first].tensors[atom][0][0])
                        .abs()
                })
                .fold(0.0f64, f64::max)
        };
        let drift_coarse = drift_between(0, 1);
        let drift = drift_between(1, 2);
        // FLOOR under the numerator: `drift_ratio` is a
        // ratio of two drifts, and a ratio of two ROUND-OFF numbers can clear
        // any threshold by accident. The genuine N=4→6 drift is O(1e-2) e, so
        // a floor at 1e-6 costs nothing and turns "both drifts collapsed"
        // (a stack that stopped depending on the string length at all) from a
        // green pass into a failure.
        assert!(
            drift_coarse > 1.0e-6,
            "the N=4→6 Born-charge drift is {drift_coarse:.3e} e — at that size the ratio \
             below is a ratio of two round-off numbers and certifies nothing"
        );
        let drift_ratio = drift_coarse / drift;
        let tail = drift / (drift_ratio - 1.0).max(1.0);
        let ns = [4usize, 6, 8];
        let mut worst = 0.0f64;
        for atom in 0..4 {
            let (limit, ratio) = berry_limit(&chain, atom, ns, "H4 chain");
            let value = analytic[2].tensors[atom][0][0];
            eprintln!(
                "the periodic electric-field response falsifier [H4 chain] atom {atom}: Z*_xx(d/dk) = {:.6} / {:.6} / {value:.6} e \
                 at N = {string_lengths:?} vs Berry limit {limit:.6} e (Δ at N=8 = {:.3e})",
                analytic[0].tensors[atom][0][0],
                analytic[1].tensors[atom][0][0],
                value - limit
            );
            assert!(
                (1.9..=2.7).contains(&ratio),
                "the Berry route's deviations do not scale as 1/N^2 (ratio {ratio:.3})"
            );
            worst = worst.max((value - limit).abs());
        }
        eprintln!(
            "the periodic electric-field response falsifier [H4 chain]: d/dk drift N=4→6 {drift_coarse:.3e} e, N=6→8 {drift:.3e} \
             e (ratio {drift_ratio:.1}, geometric tail beyond N=8 ≈ {tail:.1e} e); worst \
             |Z*(d/dk, N=8) - Z*(Berry, N→∞)| = {worst:.3e} e"
        );
        assert!(
            drift_ratio >= 4.0,
            "the d/dk Born charge does not converge geometrically in the string length (drift \
             ratio {drift_ratio:.2}; an algebraic tail gives at most 2.9): a size-dependent \
             defect, not a trapezoidal tail"
        );
        assert!(
            drift <= 5.0e-4,
            "the d/dk Born charge is not converged in the string length: drift {drift:.3e} e"
        );
        assert!(
            worst <= 1.0e-4,
            "the d/dk Born charge misses the extrapolated Berry reference by {worst:.3e} e"
        );
    }

    /// SIZE SWEEP for the falsifier (diagnostic, `--ignored`): the `d/dk`
    /// Born charge of the H4 chain at string lengths 4…12 with the band
    /// gap, and the Berry route at the same lengths with the `1/N²` limit
    /// fitted through successive triples. A defect is size-independent; a
    /// convergence artefact scales — this prints the scaling.
    #[test]
    #[ignore = "diagnostic: the N = 4..12 Born-charge size sweep behind the H4 falsifier; \
                the permanent assertion built on its output is the gate above"]
    fn falsifier_size_sweep() {
        let chain = |displacement: [f64; 3], atom: usize| hydrogen_chain(displacement, atom);
        let ns = [4usize, 6, 8, 10, 12];
        let mut analytic: Vec<Vec<f64>> = Vec::new();
        for &n in ns.iter() {
            let (charges, state, supercell) = born(&hydrogen_chain([0.0; 3], 0), [n, 1, 1], None);
            let ground = BlochGroundState::from_supercell_state(&state, &supercell, [n, 1, 1])
                .expect("Bloch ground state");
            let gap = ground.minimum_denominator([0.0; 3]).expect("gap");
            let values: Vec<f64> = (0..4).map(|atom| charges.tensors[atom][0][0]).collect();
            let frozen: Vec<f64> = (0..4).map(|atom| charges.frozen[atom][0][0]).collect();
            eprintln!(
                "SWEEP d/dk [H4 chain, N={n}]: gap {gap:.6} Eh; Z*_xx = {values:?}; frozen = \
                 {frozen:?}; ASR {:.3e}; grid residue {:.3e}; converged {}; residual {:.2e}; \
                 iterations {}",
                charges.sum_rule_residual,
                charges.grid_residue,
                charges.converged,
                charges.residual,
                charges.iterations
            );
            analytic.push(values);
        }
        for window in 1..ns.len() {
            let drift = (0..4)
                .map(|atom| (analytic[window][atom] - analytic[window - 1][atom]).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "SWEEP d/dk drift N={}→{}: {drift:.3e} e",
                ns[window - 1],
                ns[window]
            );
        }
        let mut berry: Vec<Vec<f64>> = Vec::new();
        for &n in ns.iter() {
            let values: Vec<f64> = (0..4)
                .map(|atom| berry_column(&chain, atom, [n, 1, 1], 0.02)[0])
                .collect();
            eprintln!("SWEEP Berry [H4 chain, N={n}]: Z*_xx = {values:?}");
            berry.push(values);
        }
        for start in 0..(ns.len() - 2) {
            let triple = [ns[start], ns[start + 1], ns[start + 2]];
            for atom in 0..4 {
                let values = [
                    berry[start][atom],
                    berry[start + 1][atom],
                    berry[start + 2][atom],
                ];
                let limit = wilson_loop_limit(triple, values);
                let ratio = (values[0] - limit) / (values[1] - limit);
                eprintln!(
                    "SWEEP Berry limit triple {triple:?} atom {atom}: limit {limit:.6} e, ratio \
                     {ratio:.3} (1/N² would be {:.3}); d/dk at N={} is {:.6} (Δ {:.3e}), at N={} \
                     is {:.6} (Δ {:.3e})",
                    (triple[1] as f64 / triple[0] as f64).powi(2),
                    ns[ns.len() - 1],
                    analytic[ns.len() - 1][atom],
                    analytic[ns.len() - 1][atom] - limit,
                    ns[1],
                    analytic[1][atom],
                    analytic[1][atom] - limit
                );
            }
        }
    }

    /// GATE (design §6): a change of periodic representative leaves `Z*` alone
    /// — on the same displacement columns, so the residual is pure algebra.
    #[test]
    fn born_charges_are_independent_of_the_periodic_representative() {
        let replication = [3usize, 1, 1];
        let calc = calculator();
        let supercell = crate::phonon::supercell::build_supercell(
            &lithium_hydride_chain([0.0; 3], 0),
            replication,
        )
        .expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let columns = DisplacementColumns::build(&calc, &state, &supercell.molecule, &options)
            .expect("displacement columns");
        let nao = plain_nao(&state, &supercell.molecule, replication);
        let ao_atom = primitive_ao_atoms(&state, nao).expect("AO atoms");
        let cell_shift: Vec<usize> = ao_atom
            .iter()
            .map(|&atom| if atom == 1 { 1 } else { 0 })
            .collect();
        assert!(
            cell_shift.iter().any(|&c| c != 0),
            "the shift is empty — vacuous probe"
        );
        let shift = RepresentativeShift { cell_shift };
        let mut run = |shift: Option<&RepresentativeShift>| {
            born_effective_charges_with_columns(
                &mut state,
                &supercell.molecule,
                replication,
                &options,
                &ResponseSolverConfig::default(),
                shift,
                &columns,
            )
            .expect("Born charges")
        };
        let plain = run(None);
        let shifted = run(Some(&shift));
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for atom in 0..2 {
            for a in 0..3 {
                for b in 0..3 {
                    worst =
                        worst.max((plain.tensors[atom][a][b] - shifted.tensors[atom][a][b]).abs());
                    scale = scale.max(plain.tensors[atom][a][b].abs());
                }
            }
        }
        eprintln!(
            "the periodic electric-field response Z* representative gate [LiH chain, [3,1,1]]: worst |Z*(shifted) - Z*(plain)| = \
             {worst:.3e} e (|Z*| scale {scale:.3}); plain {:?}",
            plain.tensors
        );
        assert!(scale > 0.3, "Z* vanished — vacuous probe");
        assert!(
            worst <= 1.0e-9,
            "a change of periodic representative moved Z* by {worst:.3e} e"
        );
    }

    /// Origin independence, MEASURED rather than argued: every atom
    /// displaced by the same vector (a new SCF, new columns), `Z*` unchanged
    /// to the SCF's own noise.
    #[test]
    fn born_charges_are_invariant_under_a_rigid_translation() {
        let replication = [3usize, 1, 1];
        let (plain, _, _) = born(&lithium_hydride_chain([0.0; 3], 0), replication, None);
        let shift = [0.37_f64, -0.21, 0.11];
        let mut moved = lithium_hydride_chain([0.0; 3], 0);
        let mut atoms = moved.atoms().to_vec();
        for atom in atoms.iter_mut() {
            for axis in 0..3 {
                atom.position[axis] += shift[axis];
            }
        }
        let cell = moved.cell().cloned();
        moved = Molecule::new(atoms, 0).expect("translated chain");
        moved.set_cell(cell);
        let (translated, _, _) = born(&moved, replication, None);
        let mut worst = 0.0f64;
        for atom in 0..2 {
            for a in 0..3 {
                for b in 0..3 {
                    worst = worst
                        .max((plain.tensors[atom][a][b] - translated.tensors[atom][a][b]).abs());
                }
            }
        }
        eprintln!(
            "the periodic electric-field response Z* translation gate [LiH chain, [3,1,1]]: worst |Z*(translated) - Z*| = \
             {worst:.3e} e"
        );
        assert!(
            worst <= 1.0e-6,
            "a rigid translation of the crystal moved Z* by {worst:.3e} e"
        );
    }

    /// `−Tr(P ∂F^{AES}_α/∂u_{κβ}) / N_cells` by a cell-preserving central
    /// difference of [`aes_field_channel`] with every image of `κ` displaced
    /// — the FD row [`aes_field_frozen_derivative`] retired, kept here as its
    /// reference. The channel depends on the geometry only (the q-vSZP basis
    /// follows the EEQ-BC charges, not the SCF density), so the displaced
    /// SCFs add no noise to it.
    #[allow(clippy::too_many_arguments)]
    fn aes_frozen_fd_row(
        calc: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        density: &Matrix,
        primitive_atoms: usize,
        cells: usize,
        atom: usize,
        beta: usize,
        step: f64,
    ) -> [f64; 3] {
        let mut fd_options = options.clone();
        fd_options.include_derivative_buffers = false;
        let displaced = |delta: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            for cell in 0..cells {
                atoms[cell * primitive_atoms + atom].position[beta] += delta;
            }
            let mut shifted = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced cell");
            // Fixed-cell PES: dropping the lattice would differentiate the
            // MOLECULAR channel.
            shifted.set_cell(molecule.cell().cloned());
            shifted
        };
        let channel = |delta: f64| -> [Matrix; 3] {
            let shifted = displaced(delta);
            let mut state = calc
                .generate_scf_state(&shifted, fd_options.clone())
                .expect("displaced SCF");
            aes_field_channel(&mut state, &shifted).expect("displaced AES channel")
        };
        let plus = channel(step);
        let minus = channel(-step);
        let mut out = [0.0f64; 3];
        for alpha in 0..3 {
            let derivative = plus[alpha]
                .sub(&minus[alpha])
                .expect("difference")
                .scaled(1.0 / (2.0 * step));
            let mut trace = 0.0f64;
            for row in 0..density.nrows() {
                for col in 0..density.ncols() {
                    trace += density[(row, col)] * derivative[(col, row)];
                }
            }
            out[alpha] = -trace / cells as f64;
        }
        out
    }

    /// the periodic AES F_R GATE G5: the closed-form AES term of the frozen Born charges
    /// ([`aes_field_frozen_derivative`]) is the limit of the FD row it
    /// retired ([`aes_frozen_fd_row`] at `h, h/2, h/4`, Richardson-arbitrated,
    /// self-convergence ratio in `[3.5, 4.5]`), and the value identity it
    /// rests on, `Tr(P F^{AES}_α) = −Σ_A μ^{AES}_{A,α}`, holds to round-off.
    /// The steps sit inside the crossing-free window of
    /// `periodic::neighbors::hard_cutoff_crossing_margin` (the first run, with
    /// fixed steps 1e-2…2.5e-3, read a self-convergence ratio of 65 on the
    /// LiH chain: a Li–H pair at 25.004 bohr crosses the 25-bohr AES
    /// moment-image cutoff, where the diffuse Li blocks are not negligible).
    /// Fixtures: the triclinic water cell (one cell, every coordinate), the
    /// LiH chain on the `[3,1,1]` torus with the hydrogen pushed off-axis (the
    /// image sum over three cells) and an NH₂ doublet cell (the open-shell
    /// state's buffers, total density).
    #[test]
    fn the_aes_born_charge_term_is_the_limit_of_its_fd_row() {
        let calc = calculator();
        let nh2 = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.52, 0.0, 1.17],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.52, 0.1, 1.17],
                },
            ],
            0,
            2,
        )
        .expect("NH2")
        .with_cell(
            Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.2, 0.0], [0.3, 0.0, 7.9]]).expect("cell"),
        );
        let lih = crate::phonon::supercell::build_supercell(
            &lithium_hydride_chain([0.0, 0.35, -0.25], 1),
            [3, 1, 1],
        )
        .expect("supercell")
        .molecule;
        let all = |atoms: usize| -> Vec<(usize, usize)> {
            (0..atoms)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .collect()
        };
        let mut usable = 0usize;
        let mut total = 0usize;
        for (label, molecule, cells, coordinates) in [
            ("water cell", water_cell(), 1usize, all(3)),
            ("LiH chain [3,1,1]", lih, 3, all(2)),
            ("NH2 doublet cell", nh2, 1, vec![(0, 1), (1, 0), (2, 2)]),
        ] {
            let primitive_atoms = molecule.len() / cells;
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = true;
            let mut state = calc
                .generate_scf_state(&molecule, options.clone())
                .expect("periodic SCF");
            assert!(aes_channel_active(&state), "{label}: no AES channel");
            let density = state
                .electronic_state
                .density
                .as_ref()
                .expect("density")
                .clone();

            // The value identity the closed form rests on.
            let channel = aes_field_channel(&mut state, &molecule).expect("AES channel");
            let dipoles = &state
                .electronic_state
                .aes_atomic_multipoles
                .as_ref()
                .expect("AES multipoles")
                .dipoles;
            let mut worst_value = 0.0f64;
            let mut value_scale = 0.0f64;
            for (alpha, matrix) in channel.iter().enumerate() {
                let mut trace = 0.0f64;
                for row in 0..density.nrows() {
                    for col in 0..density.ncols() {
                        trace += density[(row, col)] * matrix[(col, row)];
                    }
                }
                let total: f64 = dipoles.iter().map(|d| d[alpha]).sum();
                worst_value = worst_value.max((trace + total).abs());
                value_scale = value_scale.max(total.abs());
            }

            let analytic =
                aes_field_frozen_derivative(&state, primitive_atoms, cells, None).expect("closed form");
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            let mut worst_ratio_miss = 0.0f64;
            for &(atom, beta) in &coordinates {
                total += 1;
                let moving: Vec<usize> = (0..cells)
                    .map(|cell| cell * primitive_atoms + atom)
                    .collect();
                let margin =
                    crate::periodic::neighbors::hard_cutoff_crossing_margin(&molecule, &moving);
                let largest = (0.9 * margin).min(1.0e-2);
                if largest < 4.0e-4 {
                    eprintln!(
                        "the periodic AES F_R G5 {label} ({atom}, {beta}): EXCLUDED, an image pair sits {margin:.3e} \
                         bohr from a hard cutoff (no crossing-free window)"
                    );
                    continue;
                }
                usable += 1;
                let steps = [largest, 0.5 * largest, 0.25 * largest];
                let fd: Vec<[f64; 3]> = steps
                    .iter()
                    .map(|&step| {
                        aes_frozen_fd_row(
                            &calc,
                            &molecule,
                            &options,
                            &density,
                            primitive_atoms,
                            cells,
                            atom,
                            beta,
                            step,
                        )
                    })
                    .collect();
                let mut coarse = 0.0f64;
                let mut fine = 0.0f64;
                for alpha in 0..3 {
                    coarse = coarse.max((fd[0][alpha] - fd[1][alpha]).abs());
                    fine = fine.max((fd[1][alpha] - fd[2][alpha]).abs());
                    let richardson = (4.0 * fd[2][alpha] - fd[1][alpha]) / 3.0;
                    scale = scale.max(richardson.abs());
                    worst = worst.max((analytic[3 * atom + beta][alpha] - richardson).abs());
                }
                if fine > 1.0e-12 {
                    let ratio = coarse / fine;
                    if !(3.5..=4.5).contains(&ratio) {
                        worst_ratio_miss = worst_ratio_miss.max((ratio - 4.0).abs());
                    }
                }
            }
            eprintln!(
                "the periodic AES F_R G5 {label}: |Tr(P F^AES) + sum mu| {worst_value:.3e} (scale \
                 {value_scale:.3e}); |closed form - Richardson| {worst:.3e} on scale \
                 {scale:.3e}; worst FD ratio miss {worst_ratio_miss:.3e}"
            );
            assert!(
                worst_value <= 1.0e-11 * (1.0 + value_scale),
                "{label}: Tr(P F^AES) != -sum mu ({worst_value:.3e})"
            );
            assert!(
                scale > 1.0e-4,
                "{label}: the AES Born-charge term is vacuous"
            );
            assert!(
                worst <= 1.0e-6 * scale,
                "{label}: closed form vs FD limit {worst:.3e} on {scale:.3e}"
            );
            assert!(
                worst_ratio_miss == 0.0,
                "{label}: an FD self-convergence ratio left [3.5, 4.5] by {worst_ratio_miss:.3e}"
            );
        }
        eprintln!(
            "the periodic AES F_R G5: {usable} of {total} coordinates had a crossing-free window"
        );
        assert!(
            3 * usable >= 2 * total,
            "only {usable} of {total} coordinates had a crossing-free window"
        );
    }

    /// The provenance the displacement columns carry under PBC with AES
    /// active: `Analytic` since the periodic AES F_R ledger item closed (the periodic AES `F_R`
    /// terms are analytic, gate G3), and a production consumer accepts it.
    /// The retired FD rows come back only under `DIAG_PERIODIC_AES_FR_FD`,
    /// which a test run must not set.
    #[test]
    fn displacement_columns_are_analytic_under_pbc_with_aes() {
        let calc = calculator();
        let replication = [3usize, 1, 1];
        let supercell = crate::phonon::supercell::build_supercell(
            &lithium_hydride_chain([0.0; 3], 0),
            replication,
        )
        .expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        assert!(
            aes_channel_active(&state),
            "the production parameters carry no AES channel — the gate would be vacuous"
        );
        assert!(
            !crate::diagnostics::flag("DIAG_PERIODIC_AES_FR_FD"),
            "DIAG_PERIODIC_AES_FR_FD is set: this gate reads the production columns"
        );
        let columns = DisplacementColumns::build(&calc, &state, &supercell.molecule, &options)
            .expect("displacement columns");
        assert_eq!(
            columns.provenance,
            Provenance::Analytic,
            "under PBC with AES active the F_R columns are analytic since the periodic AES F_R closed"
        );
        assert!(
            columns.provenance.require_analytic("Z*").is_ok(),
            "an analytic column set must be accepted by a production consumer"
        );
    }

    /// design §6 gate (iii) on the polar CRYSTAL: `Z*` of rocksalt NaCl on the
    /// `[3,1,1]` torus — acoustic sum rule, representative independence and
    /// the cation sign, with the tensors printed.
    ///
    /// Ignored in the default suite for runtime only: two NaCl `[3,1,1]`
    /// Born-charge runs on one set of analytic displacement columns (the periodic AES F_R
    /// gate G5-crystal; the columns cost 36 displaced supercell SCFs before
    /// the periodic AES F_R closed and none now).
    #[test]
    #[ignore = "runtime: two NaCl [3,1,1] supercell Born-charge runs; the periodic AES F_R G5-crystal gate, run explicitly"]
    fn born_charges_of_rocksalt_nacl() {
        let replication = [3usize, 1, 1];
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(&nacl(), replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let columns = DisplacementColumns::build(&calc, &state, &supercell.molecule, &options)
            .expect("displacement columns");
        let nao = plain_nao(&state, &supercell.molecule, replication);
        let ao_atom = primitive_ao_atoms(&state, nao).expect("AO atoms");
        let shift = RepresentativeShift {
            cell_shift: ao_atom
                .iter()
                .map(|&atom| if atom == 1 { 1 } else { 0 })
                .collect(),
        };
        let mut run = |shift: Option<&RepresentativeShift>| {
            born_effective_charges_with_columns(
                &mut state,
                &supercell.molecule,
                replication,
                &options,
                &ResponseSolverConfig::default(),
                shift,
                &columns,
            )
            .expect("Born charges")
        };
        let plain = run(None);
        let shifted = run(Some(&shift));
        let mut worst = 0.0f64;
        for atom in 0..2 {
            for a in 0..3 {
                for b in 0..3 {
                    worst =
                        worst.max((plain.tensors[atom][a][b] - shifted.tensors[atom][a][b]).abs());
                }
            }
        }
        eprintln!(
            "the periodic electric-field response Z* [NaCl, [3,1,1]]: Z*(Na) = {:?}, Z*(Cl) = {:?}, closed-form only Na {:?}; \
             ASR residual {:.3e} e, grid residue {:.3e}, representative shift moved Z* by \
             {worst:.3e} e, residual {:.2e} in {} CG steps, provenance {:?}",
            plain.tensors[0],
            plain.tensors[1],
            plain.frozen[0],
            plain.sum_rule_residual,
            plain.grid_residue,
            plain.residual,
            plain.iterations,
            plain.provenance
        );
        assert!(plain.converged, "a displacement solve did not converge");
        assert_eq!(
            plain.provenance,
            Provenance::Analytic,
            "the crystal Z* stands on analytic columns and a closed-form AES term"
        );
        assert!(
            plain.tensors[0][0][0] > 0.3,
            "the sodium Born charge is not that of a cation"
        );
        assert!(
            plain.sum_rule_residual <= 1.0e-6,
            "the acoustic sum rule is violated by {:.3e} e",
            plain.sum_rule_residual
        );
        assert!(
            worst <= 1.0e-9,
            "a change of representative moved Z* by {worst:.3e} e"
        );
    }
}
