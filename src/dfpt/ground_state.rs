// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 1: the Bloch-space ground state a per-q response solve stands
//! on (the DFPT work, added).
//!
//! # Why this track exists (a measurement, not a preference)
//!
//! The BvK supercell route ([`crate::phonon::dynmat`]) is EXACT on its commensurate
//! grid and says nothing between grid points; interpolating there is limited
//! by information the torus does not contain. The dipole–dipole split
//! ([`crate::phonon::dd_split`]) removes the one part of that gap which is analytic
//! — but only when the force constants' tail really is dipolar, and the
//! explained-fraction diagnostic measured **0.088 on g-xTB NaCl**, i.e. not
//! here. Solving the response AT each q removes the question: no
//! interpolation, no split parameters, no torus large enough to be argued
//! about. It is also the only route to analytic third and fourth derivatives
//! under PBC (the `2n+1` assembly lifts directly onto `U^{(κβ,q)}`), which
//! is why the no-production-FD ledger points its periodic B-class items
//! here.
//!
//! # Conventions, fixed once for the whole track
//!
//! - `M(k) = Σ_T M(T) e^{ik·T}` with `k` CARTESIAN and `T` the Cartesian
//!   primitive translations — [`crate::periodic::complex::bloch_matrix`]'s
//!   convention, which is `D(q) = Σ_T Φ(T) e^{iq·T}` ([`crate::phonon::dynmat`])
//!   with the same sign. Everything downstream inherits it.
//! - Real-space blocks are the HOME-ROW blocks `M(0κ; Tκ')` of a converged
//!   BvK supercell state ([`crate::integrals::kpoint_realspace_blocks`]),
//!   in the cell-major lexicographic order of
//!   [`crate::phonon::supercell::Supercell`].
//! - Fractional q are in primitive reciprocal units, as everywhere else in
//!   `phonon`; [`BlochGroundState::cartesian_q`] is the single conversion.
//!
//! # What step 1 gives, and what it deliberately does not
//!
//! It gives the per-k eigenpairs `(ε_n(k), C(k))` of the converged periodic
//! Hamiltonian, the `k → k+q` index map on the BvK grid, and the
//! minimum-denominator degeneracy screen that a response solve must pass
//! BEFORE it starts iterating (the plan's guard: metals and accidental
//! crossings are refused with a typed error, not solved badly). It does NOT
//! yet build perturbation matrices or solve anything — those are step 2
//! and 3, and each lands with its own gate.
//!
//! # Traps this track is built to avoid (every one is invisible at q = 0)
//!
//! Recorded here because the response stages inherit all of them, and because
//! a wrong phase leaves `D(q)` Hermitian with real frequencies — so nothing
//! weaker than an identity against an independent route catches it:
//!
//! 1. **The response runs over EVERY band pair, not occupied × virtual.**
//!    The occupation difference `f_n(k) − f_m(k+q)` selects them and is
//!    nonzero in BOTH directions; the empty→occupied half is the antiresonant
//!    response of the bra at `k+q`, and dropping it HALVES the
//!    orbital-relaxation term. [`BlochGroundState::minimum_denominator`]
//!    screens exactly the pairs the solver will use, for that reason.
//! 2. **The phase belongs to the BLOCK, not to the moving atom.** A
//!    contribution lands in a block whose ROW atom sits in cell 0 and carries
//!    `e^{iq·S}`, with `S` the displaced atom's cell measured FROM that row
//!    atom's cell — four cases per pair, not two. Where pairs get reordered
//!    (larger basis first, say), the phase is defined against the REORDERED
//!    translation or half of them silently take the conjugate.
//! 3. **The kernel carries phases too.** Running the real Fock builder on the
//!    real and imaginary parts separately is wrong: the Coulomb couplings
//!    pick up `e^{±iq·T}` and mix them. Exchange (which connects the `(0,T)`
//!    block) and one-centre terms do not.
//! 4. **The finite-q Ewald term must appear in all three places at once** —
//!    the fixed-charge second derivative, the bare perturbation's per-atom
//!    diagonal, and the `−V_a(q)` shift in the coupled-perturbed kernel — or
//!    the skeleton carries a long-range term the response cannot screen.
//! 5. **A missing translation is an error, never the origin block.**
//!    Substituting `P(0,0)` for `P(0,T)` is a different physical quantity, and
//!    the run completes with a plausible wrong number.
//! 6. **The k set is the SCF's k set.** The coupled-perturbed equations assume
//!    the zeroth-order state satisfies the SCF condition; eigenpairs of a
//!    coarse-mesh Fock at a finer k are exact for that matrix but are not a
//!    self-consistent state, and the frozen-phonon identity stops holding.
//! 7. **This route's `D(q)` already carries the long-range channel**, so it
//!    must NOT be combined with the supercell route's LO–TO restoration
//!    ([`crate::phonon::dd_split`]'s Γ non-analytic term) — that double-counts.
//!
//! The stage-1 gate is the FOLDING IDENTITY of the ground state: the union
//! of the Bloch spectra over the k grid must equal the supercell spectrum,
//! to solver precision. That single check pins the block extraction, the
//! phase convention, the k grid, and the generalized eigensolver together —
//! if any of them disagreed, nothing built on top could be trusted.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::complex::{
    ComplexEigenDecomposition, bloch_matrix, generalized_hermitian_eigen,
};
use crate::response::ResponseSolverConfig;
use crate::response::solver::FermiDiracSmearing;
use crate::scf::weighted_fermi_occupations_with_level;

/// Smallest `|ε_n(k) − ε_m(k+q)|` a response solve will accept (Eh), over
/// every band pair with a nonzero occupation difference (trap 1 — NOT an
/// occupied×virtual subset). Below it the perturbation expansion is not the
/// right object (degeneracy, metallic filling, accidental crossing) and the
/// plan's rule is a typed refusal rather than a badly converged solve. The
/// value is the single [`ResponseSolverConfig::min_denominator`] (design §2.2).
pub const MINIMUM_DENOMINATOR: f64 = ResponseSolverConfig::DEFAULT.min_denominator;

/// The SCF options of a Bloch reference on the BvK supercell of
/// `replication`: an open shell runs on the k-point mesh itself, so that both
/// spin densities carry the translations of the primitive cell. The Γ SCF of
/// the supercell can settle on a magnetic or orbital order that differs from
/// cell to cell, which has no Bloch states of the primitive cell. A closed
/// shell keeps the caller's options.
pub(crate) fn bloch_reference_options(
    supercell: &Molecule,
    replication: [usize; 3],
    mut options: GeneratedScfOptions,
) -> GeneratedScfOptions {
    let open_shell = supercell.spin_multiplicity() > 1 || options.force_unrestricted;
    if open_shell && replication.iter().product::<usize>() > 1 {
        options.kpoint_grid = Some(replication);
    }
    options
}

/// Which reference a [`BlochGroundState`] was built from.
///
/// The closed-shell state is [`Self::Restricted`] and fills each band with
/// `f_max = 2`. A collinear open-shell state supplies ONE channel per
/// instance, each with `f_max = 1` and its own Fock blocks, spectrum and
/// electron count — the σ-resolved object the unrestricted field response of
/// periodic open-shell response stacks two of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceChannel {
    /// One spatial band set, `f_max = 2`.
    Restricted,
    /// The `α` channel of a collinear open shell, `f_max = 1`.
    Alpha,
    /// The `β` channel of a collinear open shell, `f_max = 1`.
    Beta,
}

impl ReferenceChannel {
    /// Full occupation of one band in this channel.
    pub fn f_max(self) -> f64 {
        match self {
            Self::Restricted => 2.0,
            Self::Alpha | Self::Beta => 1.0,
        }
    }

    /// A short label for diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Self::Restricted => "restricted",
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        }
    }
}

/// The converged periodic ground state in Bloch form: real-space blocks plus
/// the per-k eigenpairs every later DFPT stage consumes.
pub struct BlochGroundState {
    /// BvK replication the blocks live on.
    pub replication: [usize; 3],
    /// AOs per primitive cell.
    pub nao_primitive: usize,
    /// Electrons per primitive cell IN THIS CHANNEL (closed shell: `2 ×`
    /// occupied bands; one spin channel of an open shell: `1 ×`).
    pub electrons_per_cell: usize,
    /// Which reference this state is a channel of.
    pub channel: ReferenceChannel,
    /// `F(T)` home-row blocks, cell-major order.
    fock_blocks: Vec<Matrix>,
    /// `S(T)` home-row blocks, same order.
    overlap_blocks: Vec<Matrix>,
    /// Cartesian primitive translations matching the blocks.
    translations: Vec<[f64; 3]>,
    /// Reciprocal lattice rows (fractional q → Cartesian).
    reciprocal: [[f64; 3]; 3],
    /// PRIMITIVE lattice vectors (the supercell's, divided by the
    /// replication) — the rows `a_i` conjugate to [`Self::reciprocal`]
    /// (`a_i · b_j = 2π δ_ij`). Needed to convert a CARTESIAN `k` step into
    /// the fractional step [`Self::solve_at`] takes (`δf_i = δk·a_i/2π`) and
    /// to close a Berry string on `k_0 + G`.
    primitive_vectors: [[f64; 3]; 3],
    /// Fractional k of the BvK grid, cell-major like the translations.
    kpoints: Vec<[f64; 3]>,
    /// Per-k eigenpairs of `F(k) C = S(k) C ε`.
    eigen: Vec<ComplexEigenDecomposition>,
    /// Fermi–Dirac filling of the BAND STRUCTURE (metallic DFPT, theory §17),
    /// installed by [`Self::with_electronic_temperature`].
    ///
    /// `None` (the default from either constructor) is the integer / aufbau
    /// filling every stage before metallic DFPT assumed, and every path that reads it
    /// keeps its old behaviour bit for bit. `Some` carries the ONE chemical
    /// potential of the crystal, solved on the k-resolved spectrum with the
    /// BZ weights — not the supercell SCF's flattened, unweighted fill, which
    /// conserves a plain count of states rather than `Σ_k w_k Σ_n f`.
    smearing: Option<FermiDiracSmearing>,
}

impl BlochGroundState {
    /// Build from a converged CLOSED-SHELL supercell state. `molecule` must
    /// be the supercell the SCF ran on and `replication` its BvK factors —
    /// the block extraction validates the AO layout against them, because a
    /// mismatched grid would silently read blocks at the wrong stride.
    pub fn from_supercell_state(
        state: &GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
    ) -> Result<Self> {
        if state.electronic_state.alpha_density.is_some() {
            return Err(GxtbError::InvalidInput(
                "DFPT is closed-shell only for now (the open-shell response is a \
                 recorded deferral)"
                    .to_string(),
            ));
        }
        Self::build(state, molecule, replication, ReferenceChannel::Restricted)
    }

    /// Build ONE SPIN CHANNEL of a converged collinear open-shell supercell
    /// state (periodic open-shell response).
    ///
    /// The channel's Fock blocks come from `alpha_fock` / `beta_fock`, its
    /// electron count from `Tr(P_σ S)`, and its filling from `f_max = 1`. The
    /// overlap, the translations, the reciprocal rows and the k grid are the
    /// SAME objects the restricted constructor builds, because they are
    /// spin-free — so an α stack and a β stack of the same state share a
    /// geometry exactly rather than by construction twice.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the state is not open-shell (the
    /// per-spin Fock is absent), when the electron count of the channel does
    /// not divide over the BvK cells, or whatever the block extraction
    /// refuses.
    pub fn from_supercell_state_for_spin(
        state: &GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
        channel: ReferenceChannel,
    ) -> Result<Self> {
        if channel == ReferenceChannel::Restricted {
            return Err(GxtbError::InvalidInput(
                "BlochGroundState::from_supercell_state_for_spin needs a SPIN channel \
                 (alpha or beta); the restricted reference is built by \
                 `from_supercell_state`"
                    .to_string(),
            ));
        }
        if state.electronic_state.alpha_density.is_none()
            || state.electronic_state.beta_density.is_none()
        {
            return Err(GxtbError::InvalidInput(format!(
                "the {} channel of a periodic state needs a converged UNRESTRICTED reference \
                 (alpha_density / beta_density on the state); this state carries only the \
                 spin-summed density. Converge it with \
                 `GeneratedScfOptions::force_unrestricted` or a spin multiplicity above 1",
                channel.label()
            )));
        }
        Self::build(state, molecule, replication, channel)
    }

    fn build(
        state: &GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
        channel: ReferenceChannel,
    ) -> Result<Self> {
        let cell = molecule.cell().ok_or_else(|| {
            GxtbError::InvalidInput("DFPT needs periodic input (a cell)".to_string())
        })?;
        let channel_fock = match channel {
            ReferenceChannel::Restricted => None,
            ReferenceChannel::Alpha => {
                Some(state.electronic_state.alpha_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "the alpha channel needs the converged alpha Fock".to_string(),
                    )
                })?)
            }
            ReferenceChannel::Beta => {
                Some(state.electronic_state.beta_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "the beta channel needs the converged beta Fock".to_string(),
                    )
                })?)
            }
        };
        let (fock_blocks, overlap_blocks, translations) = match channel_fock {
            None => crate::integrals::kpoint_realspace_blocks(state, molecule, replication)?,
            Some(fock) => {
                crate::integrals::kpoint_realspace_blocks_of(state, molecule, replication, fock)?
            }
        };
        let nao_primitive = fock_blocks
            .first()
            .map(Matrix::nrows)
            .ok_or_else(|| GxtbError::InvalidInput("empty Bloch block set".to_string()))?;
        let cells: usize = replication.iter().product();
        if fock_blocks.len() != cells || overlap_blocks.len() != cells {
            return Err(GxtbError::DimensionMismatch {
                context: "Bloch block count".to_string(),
                expected: format!("{cells} blocks"),
                actual: format!("{}", fock_blocks.len()),
            });
        }
        // Electron count per primitive cell from the supercell filling; a
        // non-integral share means the supercell is not a clean replication.
        // Electrons as Tr(P S) rounded — the valence count, not the sum of
        // atomic numbers (the production rule; see hessian::cpscf).
        let density = match channel {
            ReferenceChannel::Restricted => state.electronic_state.density.as_ref(),
            ReferenceChannel::Alpha => state.electronic_state.alpha_density.as_ref(),
            ReferenceChannel::Beta => state.electronic_state.beta_density.as_ref(),
        }
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "DFPT needs the converged {} density",
                channel.label()
            ))
        })?;
        let overlap_full = state
            .electronic_state
            .overlap
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("DFPT needs the overlap".to_string()))?;
        let mut trace = 0.0;
        for row in 0..density.nrows() {
            for column in 0..density.ncols() {
                trace += density[(row, column)] * overlap_full[(column, row)];
            }
        }
        if !trace.is_finite() {
            return Err(GxtbError::InvalidInput(
                "non-finite electron count".to_string(),
            ));
        }
        let electrons_super = trace.round() as usize;
        if !electrons_super.is_multiple_of(cells) {
            return Err(GxtbError::InvalidInput(format!(
                "{electrons_super} electrons do not divide evenly over {cells} cells — \
                 the state is not a clean BvK replication"
            )));
        }
        let electrons_per_cell = electrons_super / cells;

        // The BvK k grid in FRACTIONAL coordinates, cell-major to match the
        // translations (the same lexicographic order `build_supercell` uses).
        let [n1, n2, n3] = replication;
        let mut kpoints = Vec::with_capacity(cells);
        for c1 in 0..n1 {
            for c2 in 0..n2 {
                for c3 in 0..n3 {
                    kpoints.push([
                        c1 as f64 / n1 as f64,
                        c2 as f64 / n2 as f64,
                        c3 as f64 / n3 as f64,
                    ]);
                }
            }
        }
        // The PRIMITIVE reciprocal, not the supercell one: fractional q in
        // this track is in primitive reciprocal units (as everywhere else in
        // `phonon`), so folding with the supercell reciprocal would scale
        // every phase by 1/N and silently destroy Hermiticity — measured 1.78
        // Eh on the [2,1,1] fixture before this was fixed, which is what the
        // Hermiticity assert is for.
        let supercell_vectors = *cell.vectors();
        let mut primitive_vectors = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                primitive_vectors[axis][component] =
                    supercell_vectors[axis][component] / replication[axis] as f64;
            }
        }
        let reciprocal = *crate::periodic::Lattice::new(primitive_vectors)?.reciprocal();

        let mut state_out = Self {
            replication,
            nao_primitive,
            electrons_per_cell,
            channel,
            fock_blocks,
            overlap_blocks,
            translations,
            reciprocal,
            primitive_vectors,
            kpoints,
            eigen: Vec::new(),
            smearing: None,
        };
        state_out.eigen = state_out
            .kpoints
            .clone()
            .iter()
            .map(|k| state_out.solve_at(*k))
            .collect::<Result<_>>()?;
        Ok(state_out)
    }

    /// The same state over a RELABELLED block family — the change-of-periodic-
    /// representative transformation of design §6.
    ///
    /// Moving AO `μ`'s representative to BvK cell `δ_μ` maps every home-row
    /// family by `M̃(T)_μν = M(T + δ_ν − δ_μ)_μν`, which at the Bloch level is
    /// the diagonal unitary `M̃(k) = D(k) M(k) D(k)ᴴ`,
    /// `D(k) = diag(e^{ik·δ_μ})`. The SPECTRUM is therefore identical band by
    /// band — asserted here, because a permutation bug would otherwise show up
    /// only as a wrong `ε∞` much later.
    ///
    /// The caller supplies the already-permuted blocks; this constructor
    /// re-solves the per-k eigenproblems and checks the invariance.
    pub fn with_blocks(
        &self,
        fock_blocks: Vec<Matrix>,
        overlap_blocks: Vec<Matrix>,
    ) -> Result<Self> {
        if fock_blocks.len() != self.translations.len()
            || overlap_blocks.len() != self.translations.len()
        {
            return Err(GxtbError::DimensionMismatch {
                context: "relabelled Bloch blocks".to_string(),
                expected: format!("{} blocks", self.translations.len()),
                actual: format!(
                    "{} Fock / {} overlap",
                    fock_blocks.len(),
                    overlap_blocks.len()
                ),
            });
        }
        let mut state = Self {
            replication: self.replication,
            nao_primitive: self.nao_primitive,
            electrons_per_cell: self.electrons_per_cell,
            channel: self.channel,
            fock_blocks,
            overlap_blocks,
            translations: self.translations.clone(),
            reciprocal: self.reciprocal,
            primitive_vectors: self.primitive_vectors,
            kpoints: self.kpoints.clone(),
            eigen: Vec::new(),
            smearing: self.smearing,
        };
        state.eigen = state
            .kpoints
            .clone()
            .iter()
            .map(|k| state.solve_at(*k))
            .collect::<Result<_>>()?;
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        for (theirs, mine) in self.eigen.iter().zip(state.eigen.iter()) {
            if theirs.values.len() != mine.values.len() {
                return Err(GxtbError::InvalidInput(
                    "the relabelled state has a different band count".to_string(),
                ));
            }
            for (a, b) in theirs.values.iter().zip(mine.values.iter()) {
                worst = worst.max((a - b).abs());
                spread = spread.max(a.abs());
            }
        }
        if !(worst <= 1.0e-9) {
            return Err(GxtbError::InvalidInput(format!(
                "a change of periodic representative moved the band energies by {worst:.3e} Eh \
                 (spectrum spread {spread:.3} Eh). The relabelling is a diagonal unitary at every \
                 k, so the spectrum is invariant exactly; a shift means the torus permutation \
                 M̃(T) = M(T + δ_ν − δ_μ) was applied with the wrong sign or the wrong index"
            )));
        }
        Ok(state)
    }

    /// Cartesian `k` from fractional (primitive reciprocal units).
    pub fn cartesian_q(&self, fractional: [f64; 3]) -> [f64; 3] {
        let mut cartesian = [0.0f64; 3];
        for (index, row) in self.reciprocal.iter().enumerate() {
            for axis in 0..3 {
                cartesian[axis] += fractional[index] * row[axis];
            }
        }
        cartesian
    }

    /// `F(k) C = S(k) C ε` at an arbitrary fractional k — the object a
    /// per-q solve needs at both `k` and `k+q`, so it is NOT restricted to
    /// the stored grid.
    pub fn solve_at(&self, fractional: [f64; 3]) -> Result<ComplexEigenDecomposition> {
        if fractional.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "Bloch solve needs a finite fractional k, got {fractional:?}"
            )));
        }
        let cartesian = self.cartesian_q(fractional);
        let fock = bloch_matrix(&self.fock_blocks, &self.translations, cartesian)?;
        let overlap = bloch_matrix(&self.overlap_blocks, &self.translations, cartesian)?;
        assert_hermitian(&fock, "F(k)")?;
        assert_hermitian(&overlap, "S(k)")?;
        let eigen = generalized_hermitian_eigen(&fock, &overlap)?;
        for value in &eigen.values {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite band energy at k = {fractional:?}"
                )));
            }
        }
        Ok(eigen)
    }

    /// The stored grid's fractional k points.
    pub fn kpoints(&self) -> &[[f64; 3]] {
        &self.kpoints
    }

    /// `F(T)` home-row blocks, cell-major order (`CONV-BLOCH` real space).
    pub fn fock_blocks(&self) -> &[Matrix] {
        &self.fock_blocks
    }

    /// `S(T)` home-row blocks, same order.
    pub fn overlap_blocks(&self) -> &[Matrix] {
        &self.overlap_blocks
    }

    /// Cartesian primitive translations matching the blocks.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }

    /// Reciprocal lattice rows (fractional → Cartesian `k`).
    pub fn reciprocal(&self) -> &[[f64; 3]; 3] {
        &self.reciprocal
    }

    /// Primitive lattice vectors (rows `a_i`, `a_i · b_j = 2π δ_ij`).
    pub fn primitive_vectors(&self) -> &[[f64; 3]; 3] {
        &self.primitive_vectors
    }

    /// Uniform Brillouin-zone weight `w_k = 1/N_k` of the BvK grid.
    pub fn kpoint_weight(&self) -> f64 {
        1.0 / self.kpoints.len() as f64
    }

    /// The FRACTIONAL step whose Cartesian image is `delta` (`δf_i = δk·a_i/2π`).
    /// The inverse of [`Self::cartesian_q`], used wherever a derivative is
    /// taken along a CARTESIAN axis but [`Self::solve_at`] wants fractions.
    pub fn fractional_step(&self, delta: [f64; 3]) -> [f64; 3] {
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut out = [0.0f64; 3];
        for (index, vector) in self.primitive_vectors.iter().enumerate() {
            out[index] = crate::molecule::dot(*vector, delta) / two_pi;
        }
        out
    }

    /// Eigenpairs at grid index `index`.
    pub fn eigen_at(&self, index: usize) -> Result<&ComplexEigenDecomposition> {
        self.eigen.get(index).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "k index {index} out of range ({} grid points)",
                self.eigen.len()
            ))
        })
    }

    /// Occupied band count per k (closed shell, integer filling).
    ///
    /// An ODD electron count per cell is a half-filled band — exactly the
    /// metallic case the integer-filling response guard exists to refuse — so
    /// it is a typed error here rather than a silently truncating division.
    /// metallic DFPT does not loosen this: it routes around it, by carrying
    /// Fermi–Dirac occupations ([`Self::with_electronic_temperature`]) instead
    /// of an occupied-band COUNT, which is not the right object for a metal.
    pub fn occupied_bands(&self) -> Result<usize> {
        if self.channel != ReferenceChannel::Restricted {
            // One spin channel fills each band with `f_max = 1`, so the
            // occupied COUNT is the channel's electron count and there is no
            // parity condition to check: an odd number of α electrons per
            // cell is an ordinary integer filling of that channel, not a
            // half-filled band. The metallic case here is the one where the
            // channel's own gap closes, and the minimum-denominator screen
            // is what refuses it.
            return Ok(self.electrons_per_cell);
        }
        if !self.electrons_per_cell.is_multiple_of(2) {
            return Err(GxtbError::InvalidInput(format!(
                "{} electrons per cell is odd: the cell is half-filled (metallic), \
                 and the closed-shell INTEGER-filling first-order response is not defined \
                 there. Install a Fermi–Dirac filling with \
                 `BlochGroundState::with_electronic_temperature(kT)` (metallic DFPT, theory §17) \
                 to run the metallic path instead",
                self.electrons_per_cell
            )));
        }
        Ok(self.electrons_per_cell / 2)
    }

    /// Full occupation of one band in this state's reference channel.
    pub fn f_max(&self) -> f64 {
        self.channel.f_max()
    }

    /// Install the Fermi–Dirac filling of metallic DFPT (theory §17).
    ///
    /// `kt` is the electronic temperature in HARTREE — the SAME number the SCF
    /// ran with (`GeneratedScfOptions::resolved_electronic_kt`). `kt <= 0`
    /// leaves the state on the integer path and is a no-op, so a caller can
    /// forward the option unconditionally.
    ///
    /// The chemical potential is solved on the K-RESOLVED spectrum with the BZ
    /// weights `w_k = 1/N_k`, conserving `Σ_k w_k Σ_n f_nk = electrons/cell`.
    /// It is NOT read off the supercell SCF: that fill runs on the flattened,
    /// unweighted supercell spectrum and conserves a plain count of states,
    /// which coincides with the weighted condition only on a uniform grid AND
    /// only after the `f_max` scaling — near enough to look right and far
    /// enough to put `μ` in the wrong place.
    ///
    /// The recovered electron count is ASSERTED against the target, because a
    /// Newton solve that stalled would otherwise hand the response a state
    /// with the wrong number of electrons.
    pub fn with_electronic_temperature(mut self, kt: f64) -> Result<Self> {
        if !kt.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "electronic temperature must be finite, got {kt} Eh"
            )));
        }
        if kt <= 0.0 {
            self.smearing = None;
            return Ok(self);
        }
        if self.eigen.is_empty() {
            return Err(GxtbError::InvalidInput(
                "Fermi filling needs the per-k eigenpairs, which have not been solved".to_string(),
            ));
        }
        if self.channel != ReferenceChannel::Restricted {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "a Fermi-Dirac filling of the {} channel of a collinear open shell: the \
                     two channels share ONE chemical potential, so the level has to be \
                     solved on the union of the two spectra rather than per channel",
                    self.channel.label()
                ),
                stage: "open-shell metallic DFPT (design §3: occupation response, de Gironcoli)"
                    .to_string(),
            });
        }
        let f_max = 2.0f64; // closed shell; the open-shell metal is open-shell metallic DFPT.
        let weight = self.kpoint_weight();
        let mut energies = Vec::new();
        let mut weights = Vec::new();
        for eigen in &self.eigen {
            for &value in &eigen.values {
                energies.push(value);
                weights.push(weight);
            }
        }
        // `weighted_fermi_occupations_with_level` fills ONE spin channel to
        // occupations in [0,1], so the target is electrons/cell divided by
        // `f_max`.
        let target = self.electrons_per_cell as f64 / f_max;
        let (_, level) = weighted_fermi_occupations_with_level(&energies, &weights, target, kt)?;
        let smearing = FermiDiracSmearing::new(kt, level, f_max)?;
        // Re-evaluate the count through `FermiDiracSmearing::occupation`, which
        // is the SAME function `BandBlock::smeared` checks against, so the two
        // cannot drift apart.
        let mut count = 0.0f64;
        for (&energy, &w) in energies.iter().zip(weights.iter()) {
            count += w * smearing.occupation(energy);
        }
        let defect = (count - self.electrons_per_cell as f64).abs();
        if !(defect <= 1.0e-8) {
            return Err(GxtbError::InvalidInput(format!(
                "Fermi filling at kT = {kt} Eh recovered {count} electrons per cell against a \
                 target of {} (defect {defect:.3e}), Fermi level {level} Eh. The response's \
                 δN = 0 constraint (theory (17.7)) is meaningless on a state whose electron \
                 count is already wrong",
                self.electrons_per_cell
            )));
        }
        self.smearing = Some(smearing);
        Ok(self)
    }

    /// The installed Fermi–Dirac filling, or `None` on the integer path.
    pub fn smearing(&self) -> Option<FermiDiracSmearing> {
        self.smearing
    }

    /// Occupations `f_nk ∈ [0, f_max]` at grid index `index`.
    ///
    /// Smeared when [`Self::with_electronic_temperature`] has run, and the
    /// aufbau `{0, f_max}` step otherwise — so a caller that wants "the
    /// occupations of this state" never has to ask which path it is on.
    pub fn occupations_at(&self, index: usize) -> Result<Vec<f64>> {
        let eigen = self.eigen_at(index)?;
        match self.smearing {
            Some(smearing) => Ok(eigen
                .values
                .iter()
                .map(|&energy| smearing.occupation(energy))
                .collect()),
            None => {
                let occupied = self.occupied_bands()?;
                let f_max = self.f_max();
                Ok((0..eigen.values.len())
                    .map(|band| if band < occupied { f_max } else { 0.0 })
                    .collect())
            }
        }
    }

    /// Index of `k_grid[index] + q` on the grid, for a q COMMENSURATE with
    /// the replication — the `(k, k+q)` pairing every phonon perturbation
    /// couples. Refuses an incommensurate q here rather than silently
    /// rounding to a neighbour: an off-grid `k+q` needs its own solve
    /// ([`Self::solve_at`]), which is step 3's business.
    pub fn k_plus_q_index(&self, index: usize, q_fractional: [f64; 3]) -> Result<usize> {
        let [n1, n2, n3] = self.replication;
        let counts = [n1, n2, n3];
        let base = *self
            .kpoints
            .get(index)
            .ok_or_else(|| GxtbError::InvalidInput(format!("k index {index} out of range")))?;
        let mut shifted = [0usize; 3];
        for axis in 0..3 {
            let scaled = q_fractional[axis] * counts[axis] as f64;
            // Negated form: a NaN q must land here, not pass as commensurate.
            if !((scaled - scaled.round()).abs() <= 1.0e-9) {
                return Err(GxtbError::InvalidInput(format!(
                    "q = {q_fractional:?} is not commensurate with {:?} along axis \
                     {axis}; an off-grid k+q needs its own Bloch solve",
                    self.replication
                )));
            }
            // A |q| large enough to overflow i64 passes the commensurability
            // test trivially (any huge integer is "commensurate"), so the
            // range check is here rather than left to a debug panic / release
            // wrap. Real Brillouin-zone work never leaves a few zone widths.
            if !(scaled.abs() <= 1.0e12) {
                return Err(GxtbError::InvalidInput(format!(
                    "q = {q_fractional:?} is absurdly large along axis {axis} \
                     (q_i*N_i = {scaled:.3e}); fold it into the zone first"
                )));
            }
            let base_index = (base[axis] * counts[axis] as f64).round() as i64;
            let shift = scaled.round() as i64;
            let count = counts[axis] as i64;
            shifted[axis] = (((base_index + shift) % count + count) % count) as usize;
        }
        Ok((shifted[0] * n2 + shifted[1]) * n3 + shifted[2])
    }

    /// The smallest `|ε_n(k) − ε_m(k+q)|` over pairs of distinct states the
    /// response will actually use, including a resolvable thermal pair at
    /// equal occupation, in both directions (trap 1 in the module docs: the
    /// antiresonant empty→occupied half is half the orbital-relaxation term,
    /// so screening only the occ→virt half would leave the solver's worst
    /// denominator unmeasured). A purely diagonal occupation response has no
    /// finite inter-state denominator. Returns the value;
    /// [`Self::refuse_small_denominators`] turns it into the guard.
    pub fn minimum_denominator(&self, q_fractional: [f64; 3]) -> Result<f64> {
        Ok(self.denominator_report(q_fractional)?.0)
    }

    /// [`Self::minimum_denominator`] with the metallic DFPT companion: the smallest
    /// denominator AND the largest regularised occupation ratio
    /// `Θ = g/Δε` (theory (17.9)) over all responsive pairs, including the
    /// diagonal thermal response.
    ///
    /// `Θ` is `None` on the integer path, where it genuinely diverges as
    /// `Δε → 0` and the refusal is the right answer. On the smeared path it is
    /// bounded by `f_max/(4kT)` (theory (17.11)) and the two numbers are what
    /// gate 7 reports side by side: the pair that used to trip the floor, and
    /// the finite `Θ` the metallic path has there instead.
    pub fn denominator_report(&self, q_fractional: [f64; 3]) -> Result<(f64, Option<f64>)> {
        let occupations: Vec<Vec<f64>> = (0..self.kpoints.len())
            .map(|index| self.occupations_at(index))
            .collect::<Result<_>>()?;
        if occupations
            .iter()
            .all(|f| f.iter().all(|&value| value == 0.0))
        {
            return Err(GxtbError::InvalidInput(
                "no occupied bands: nothing to perturb".to_string(),
            ));
        }
        let smearing = self.smearing;
        let mut smallest = f64::INFINITY;
        let mut largest_ratio = 0.0f64;
        let mut any_pair = false;
        for index in 0..self.kpoints.len() {
            let target = self.k_plus_q_index(index, q_fractional)?;
            let here = self.eigen_at(index)?;
            let there = self.eigen_at(target)?;
            for (n, energy_here) in here.values.iter().enumerate() {
                for (m, energy_there) in there.values.iter().enumerate() {
                    let f_l = occupations[target][m];
                    let f_r = occupations[index][n];
                    let equal = f_l == f_r;
                    let ratio = smearing.and_then(|smearing| {
                        if equal {
                            smearing.equal_fractional_ratio(*energy_there, f_l, *energy_here, f_r)
                        } else {
                            Some(smearing.ratio(*energy_there, f_l, *energy_here, f_r))
                        }
                    });
                    if equal && ratio.is_none() {
                        continue;
                    }
                    any_pair = true;
                    if let Some(ratio) = ratio {
                        largest_ratio = largest_ratio.max(ratio);
                    }
                    if index == target && m == n {
                        continue;
                    }
                    let gap = (energy_here - energy_there).abs();
                    // A NaN gap must REFUSE, not be skipped. `total_cmp` does
                    // not do that on a MINIMUM: its total order puts +NaN
                    // above +∞, so `is_lt()` against the running minimum is
                    // false and the NaN would silently never latch (the
                    // mirror of the maximum case in `assert_hermitian` /
                    // `dd_split`, where +NaN IS the extremum and total_cmp
                    // does latch it). `solve_at` already refuses non-finite
                    // eigenvalues, so this is the defence-in-depth layer that
                    // keeps the guarantee if a future stage fills `eigen`
                    // by another route.
                    if !gap.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "non-finite band gap at k index {index} (bands {n}, {m}): \
                             the degeneracy screen cannot certify this q"
                        )));
                    }
                    if gap < smallest {
                        smallest = gap;
                    }
                }
            }
        }
        if !any_pair {
            return Err(GxtbError::InvalidInput(format!(
                "no responsive band pair at q = {q_fractional:?}: \
                 the basis has no active occupation differences or thermal divided differences"
            )));
        }
        Ok((smallest, smearing.map(|_| largest_ratio)))
    }

    /// Typed refusal when the perturbation expansion is not the right object
    /// at this q (near-degenerate denominators, metallic filling, accidental
    /// crossing). The plan's minimum-denominator rule, in one place.
    ///
    /// **metallic DFPT (theory §17.5).** On the SMEARED path the refusal is
    /// withdrawn — not loosened. A small denominator there comes with a small
    /// occupation difference, so the ratio `Θ = g/Δε` that actually enters the
    /// equations stays bounded by `f_max/(4kT)`; the returned value is still
    /// the measured smallest denominator, and [`Self::denominator_report`]
    /// carries the `Θ` that replaces it. The refusal is kept verbatim on the
    /// integer path, where `g` stays at `±f_max` while `Δε → 0` and the ratio
    /// genuinely diverges.
    pub fn refuse_small_denominators(&self, q_fractional: [f64; 3]) -> Result<f64> {
        let (smallest, ratio) = self.denominator_report(q_fractional)?;
        if let (Some(smearing), Some(ratio)) = (self.smearing, ratio) {
            let bound = smearing.ratio_bound();
            if !(ratio.is_finite() && ratio <= bound * (1.0 + 1.0e-9)) {
                return Err(GxtbError::InvalidInput(format!(
                    "the regularised occupation ratio at q = {q_fractional:?} is {ratio:.6e} Eh⁻¹, \
                     which is not within the analytic bound f_max/(4kT) = {bound:.6e} Eh⁻¹ of a \
                     Fermi–Dirac state (theory (17.11)). The smallest denominator there is \
                     {smallest:.3e} Eh — the bound, not that denominator, is what a metallic \
                     solve depends on"
                )));
            }
            return Ok(smallest);
        }
        if !(smallest >= MINIMUM_DENOMINATOR) {
            return Err(GxtbError::InvalidInput(format!(
                "smallest occupied-virtual denominator at q = {q_fractional:?} is \
                 {smallest:.3e} Eh, below the {MINIMUM_DENOMINATOR:.0e} Eh floor: the \
                 first-order response is not well defined there (degeneracy, metallic \
                 filling or an accidental crossing), and a solve would return a \
                 plausible wrong answer. If the state IS metallic, install its Fermi–Dirac \
                 filling with `with_electronic_temperature` (metallic DFPT, theory §17) — the \
                 occupation response replaces this refusal, it does not relax it"
            )));
        }
        Ok(smallest)
    }
}

/// Hermiticity of a Bloch fold, ASSERTED (never symmetrized): the block
/// symmetry `M(−T) = M(T)ᵀ` makes it exact, so a violation means the block
/// set is not a proper image family and nothing downstream is meaningful.
fn assert_hermitian(matrix: &Mat<c64>, label: &str) -> Result<()> {
    let n = matrix.nrows();
    let mut worst = 0.0f64;
    for row in 0..n {
        for column in 0..n {
            let difference = matrix[(row, column)] - matrix[(column, row)].conj();
            let deviation = (difference.re * difference.re + difference.im * difference.im).sqrt();
            if deviation.total_cmp(&worst).is_gt() {
                worst = deviation;
            }
        }
    }
    // The block-circulant symmetry of the CONVERGED supercell Fock holds to
    // the SCF's own convergence, not to machine precision: a 16-atom LiH
    // chain at the default thresholds measured `1.3e-9`. A broken image
    // family fails this by O(1), so `1e-8` loses nothing.
    if !(worst <= BLOCH_HERMITICITY_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "{label} is not Hermitian ({worst:.3e}): the real-space blocks are not a \
             closed image family"
        )));
    }
    Ok(())
}

/// Largest `|M(k) − M(k)ᴴ|` a Bloch fold of the converged blocks may show
/// (see [`BlochGroundState::solve_at`]): SCF-convergence noise of the
/// supercell Fock's block-circulant symmetry, measured `1.3e-9` on a 16-atom
/// chain; a family that is not closed under `T → −T` fails by O(1).
pub const BLOCH_HERMITICITY_TOLERANCE: f64 = 1.0e-8;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    #[test]
    fn commensurate_q_translations_form_the_mesh_group() {
        let replication = [3, 4, 2];
        let lattice = Lattice::new([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
        let cells: Vec<_> = (0..3).flat_map(|i| (0..4).flat_map(move |j| {
            (0..2).map(move |k| [i, j, k])
        })).collect();
        let count = cells.len();
        let mut overlap_blocks = vec![Matrix::zeros(1, 1); count];
        overlap_blocks[0][(0, 0)] = 1.0;
        let ground = BlochGroundState {
            replication,
            nao_primitive: 1,
            electrons_per_cell: 0,
            channel: ReferenceChannel::Restricted,
            fock_blocks: vec![Matrix::zeros(1, 1); count],
            overlap_blocks,
            translations: cells.iter().map(|c| [3.0*c[0] as f64, 4.0*c[1] as f64, 5.0*c[2] as f64]).collect(),
            reciprocal: *lattice.reciprocal(),
            primitive_vectors: [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
            kpoints: cells.iter().map(|c| {
                std::array::from_fn(|axis| c[axis] as f64 / replication[axis] as f64)
            }).collect(),
            eigen: (0..count).map(|_| ComplexEigenDecomposition {
                values: vec![0.0],
                vectors: Mat::identity(1, 1),
            }).collect(),
            smearing: None,
        };
        let q = [-2.0 / 3.0, 0.75, -0.5];
        let r = [1.0 / 3.0, -0.25, 0.5];
        let inverse = q.map(|x| -x);
        let combined = std::array::from_fn(|axis| q[axis] + r[axis]);
        let representative = [q[0] + 2.0, q[1] - 3.0, q[2] + 1.0];
        let mut seen = [false; 24];
        for (point, &[i, j, k]) in cells.iter().enumerate() {
            let shifted = ground.k_plus_q_index(point, q).unwrap();
            let oracle = cells.iter().position(|&x| x == [(i + 1)%3, (j + 3)%4, (k + 1)%2]).unwrap();
            assert_eq!(shifted, oracle);
            assert!(!seen[shifted]);
            seen[shifted] = true;
            assert_eq!(ground.k_plus_q_index(shifted, inverse).unwrap(), point);
            assert_eq!(ground.k_plus_q_index(point, representative).unwrap(), shifted);
            assert_eq!(ground.k_plus_q_index(shifted, r).unwrap(),
                       ground.k_plus_q_index(point, combined).unwrap());
            let mut next = shifted;
            for order in 1..12 {
                assert_ne!(next, point, "point {point} returned after {order} steps");
                next = ground.k_plus_q_index(next, q).unwrap();
            }
            assert_eq!(next, point);
        }
        assert!(seen.into_iter().all(|visited| visited));
        for (point, q) in [
            (0, [1.0/6.0, 0.0, 0.0]),
            (0, [f64::NAN, 0.0, 0.0]),
            (0, [1.0e13, 0.0, 0.0]),
            (24, [0.0; 3]),
        ] {
            assert!(matches!(ground.k_plus_q_index(point, q), Err(GxtbError::InvalidInput(_))));
        }
        println!("all {count} mesh points in two 12-step orbits, four invalid inputs refused");
    }

    fn calculator() -> crate::calculator::GxtbCalculator {
        crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        )
    }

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

    /// THE STAGE-1 GATE — the ground-state folding identity: the union of the
    /// Bloch spectra over the BvK k grid must equal the supercell spectrum.
    ///
    /// One comparison pins four things that a later response solve would
    /// otherwise fail on silently and inseparably: the home-row block
    /// extraction, the `e^{+ik·T}` phase convention shared with
    /// [`crate::phonon::dynmat`], the cell-major k grid, and the generalized
    /// eigensolver. The supercell eigenvalues come from an INDEPENDENT path
    /// (a real symmetric solve on the full supercell matrices), so nothing
    /// is compared against itself.
    ///
    /// Tolerance: both sides diagonalize the same converged Fock, so the only
    /// difference is linear algebra — 1e-9 Eh is ~1e-7 cm⁻¹ on a band energy
    /// and sits far below any convention error, which would land at O(0.1) Eh.
    #[test]
    fn the_bloch_spectrum_folds_onto_the_supercell_spectrum() {
        let calc = calculator();
        let primitive = nacl();
        let replication = [2usize, 1, 1];
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let options = GeneratedScfOptions::default();
        let state = calc
            .generate_scf_state(&supercell.molecule, options)
            .expect("supercell SCF");

        let bloch =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");

        // Reference: the supercell's own generalized eigenproblem.
        let fock = state
            .electronic_state
            .fock
            .as_ref()
            .expect("converged Fock");
        let overlap = state.electronic_state.overlap.as_ref().expect("overlap");
        let reference =
            crate::scf::generalized_symmetric_eigen(fock, overlap).expect("supercell eigen");
        let mut supercell_values = reference.values.clone();
        supercell_values.sort_by(f64::total_cmp);

        let mut bloch_values: Vec<f64> = Vec::new();
        for index in 0..bloch.kpoints().len() {
            bloch_values.extend(bloch.eigen_at(index).expect("eigen").values.iter().copied());
        }
        bloch_values.sort_by(f64::total_cmp);

        assert_eq!(
            bloch_values.len(),
            supercell_values.len(),
            "the Bloch spectra do not account for every supercell state"
        );
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        for (bloch_value, supercell_value) in bloch_values.iter().zip(supercell_values.iter()) {
            worst = worst.max((bloch_value - supercell_value).abs());
            spread = spread.max(supercell_value.abs());
        }
        eprintln!(
            "DFPT folding identity: worst |Δε| = {worst:.3e} Eh over {} states \
             (spectrum spread {spread:.3} Eh)",
            bloch_values.len()
        );
        assert!(spread > 0.1, "the spectrum collapsed — vacuous probe");
        assert!(
            worst < 1.0e-9,
            "Bloch spectrum does not fold onto the supercell spectrum: worst \
             |Δε| = {worst:.3e} Eh"
        );

        // The k+q map is a permutation of the grid, and the degeneracy screen
        // returns a real gap on this insulating fixture.
        let mut hit = vec![false; bloch.kpoints().len()];
        for index in 0..bloch.kpoints().len() {
            let target = bloch
                .k_plus_q_index(index, [0.5, 0.0, 0.0])
                .expect("commensurate k+q");
            assert!(!hit[target], "k+q is not injective");
            hit[target] = true;
        }
        assert!(hit.into_iter().all(|seen| seen), "k+q is not surjective");
        assert!(
            bloch.k_plus_q_index(0, [0.25, 0.0, 0.0]).is_err(),
            "an incommensurate q must be refused, not rounded"
        );
        let gap = bloch
            .refuse_small_denominators([0.5, 0.0, 0.0])
            .expect("insulating fixture passes the screen");
        eprintln!("DFPT minimum denominator at q = (1/2,0,0): {gap:.4} Eh");
        assert!(gap > MINIMUM_DENOMINATOR);
    }
}
