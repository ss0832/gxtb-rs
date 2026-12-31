// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 4 (the periodic open-shell response, design §3; theory `docs/theory.md`
//! §2/§3.2/§5): the per-`(q, κ, β)` first-order response solve on the Bloch
//! `(k+q, k)` stack, and the two AO objects the `D(q)` assembly
//! ([`super::dynmat_q`]) contracts — the first-order density `P^b_q(k)` and
//! the energy-weighted density `W^b_q(k)` WITH its metric term.
//!
//! # The equations, verbatim from theory §5
//!
//! ```text
//!   E^{(ab)} = E^{(ab)}_frozen + Tr(F^{(a)}_frozen P^b) − Tr(S^{(a)} W^b)
//!   P^b      = δP(U^b_vo) + P^{S,b}
//!   W^b_q(k) = C(k+q)[ U^b_q(k) f ε(k) + f ε(k+q) (U^{(−q)}(k+q))ᴴ
//!                      + f ε^b_q(k) ] C(k)ᴴ
//!   ε^b_q(k) = [ 𝔉^b_q(k) + (U^{(−q)}(k+q))ᴴ ε(k) + ε(k+q) U^b_q(k) ]_oo
//! ```
//!
//! with `𝔉^b` the FULL first-order Fock (frozen `F^{(b)}` plus the kernel on
//! the full `P^b`), evaluated AFTER the solve (theory §3.2, the post-solve multiplier), and the
//! first-order equation of theory §2 on BOTH amplitude blocks with no sign
//! flips:
//!
//! ```text
//!   (ε_m(k+q) − ε_n(k)) U_mn + [C(k+q)ᴴ K_q[δP(U)](k) C(k)]_mn = −R_mn
//!   R_mn = [C(k+q)ᴴ (F^{(b)} + K_q[P^{S,b}]) C(k)]_mn − 𝔰^b_q(k)_mn ε_n(k)
//!   𝔰^b_q(k) = C(k+q)ᴴ S^{(b)}_q(k) C(k),   U^b_oo(k) = −½ 𝔰^b_q(k)_oo
//!   P^{S,b}(k) = C_o(k+q)[−½(𝔰^b_oo f + f 𝔰^b_oo)]C_o(k)ᴴ = 4 C_o(k+q) U^b_oo C_o(k)ᴴ
//! ```
//!
//! # `(U^{(−q)}(k+q))ᴴ` IS the antiresonant block (up to a sign)
//!
//! The `−q` partner rule of theory §5 replaces every `Xᴴ` by
//! `X̄ = (X^{(−q)})ᴴ`. For the AMPLITUDE that object does not have to be
//! reconstructed from a second solve or from a `k → −k−q` gauge relation: the
//! solver already carries it as the antiresonant block, which is exactly why
//! trap 1 makes it an independent unknown at `q ≠ 0`.
//!
//! Write `V(k) := (U^{(−q)}(k+q))ᴴ` (rows: bands at `k+q`, columns: bands at
//! `k`). The first-order density is `P^{(1)}_q(k) = C(k+q)[U f + f V]C(k)ᴴ`,
//! whose `(occ, virt)` block is `2 V_ov`. The solver's own image
//! ([`QPairSystem::delta_density`]) fills that block with
//! `g_mn U^{anti}_mn = −2 U^{anti}_ov`. Hence
//!
//! ```text
//!   V_ov(k) = −U^{anti}(k),          V_oo(k) = U^b_oo(k).
//! ```
//!
//! The second identity is the parallel-transport gauge at finite `q`: the
//! first-order oo normalization is `V_oo + 𝔰^b_oo + U_oo = 0` and the
//! Hermitian choice splits it evenly, which is consistent because
//! `[𝔰^{(−q)}(k+q)]ᴴ = 𝔰^{(+q)}(k)` (the same adjoint rule applied to the
//! overlap perturbation). At `q = 0` the antiresonant block is not stored and
//! `V_ov = (U_vo)ᴴ` — the `−conj` relation of theory §2, and the same number.
//!
//! Both statements are gauge-safe: they are relations between objects at the
//! SAME grid point, so nothing depends on the eigensolver's phase choice at
//! `−k`. (The alternative — `V(k) = U^{(+q)}(−k−q)ᵀ` — is true only in the
//! gauge `C(−k) = conj(C(k))`, which LAPACK does not promise.)
//!
//! # Weight convention
//!
//! `P^b_q(k)` and `W^b_q(k)` are returned with the Brillouin-zone weight
//! `w_k = 1/N_k` INSIDE the block — the convention of
//! [`QPairSystem::delta_density`] and of [`RouteBKernel::apply`]'s input. The
//! theory's `Σ_k w_k tr[…]` is therefore written `Σ_k tr[…]` on these blocks;
//! `Σ_k tr[Xᴴ Y]` over the grid is `(1/N_k) Tr_super(X^{(−q)} Y)`, i.e. the
//! per-primitive-cell normalization `D(q)` needs.
//!
//! # Why the CG loop is written out here
//!
//! [`crate::response::solver::solve`] refuses `KCoupling::Bloch { q }` today
//! (its `delta_density` / `operator_apply` are the single-`k` and `BlochDk`
//! layouts). The loop below is that function operation for operation, with
//! [`QPairSystem::operator_apply`] and
//! [`QPairSystem::divide_by_denominators`] supplying `Ap` and `M⁻¹r` on the
//! `(k+q, k)` layout, and it returns the SAME
//! [`ResponseSolution`] so the design §2.2 convergence report
//! (`converged` + `warnings` + `Provenance`) propagates unchanged.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::response::ResponseSolverConfig;
use crate::response::solver::{
    AmpBlock, Amplitude, DenseField, Density, FermiDiracSmearing, ResponseSolution,
    SolverKind, UNRESOLVED_CURVATURE, WARNING_PREFIX, occupation_response,
};

use super::ground_state::BlochGroundState;
use super::kernel_q::{QPairSystem, RouteBKernel};
use super::perturbation_supercell::PhononPerturbation;

/// CG breakdown floor — the `response::solver` value (private there), kept
/// identical so the two loops stop on the same condition.
const BREAKDOWN: f64 = 1.0e-300;

/// Largest fractional-`q` mismatch tolerated between the kernel's layout and
/// the requested `q` (both come from the same commensurate grid, so this is a
/// representation check, not a physical tolerance).
const Q_MATCH_TOLERANCE: f64 = 1.0e-12;

/// A density stack whose largest entry is below this fraction of the
/// PERTURBATION that produced it is round-off around an exact zero, and its
/// kernel image is taken to be exactly zero (see `QResponseSolver::kernel_image`).
const ZERO_DENSITY_FLOOR: f64 = 1.0e-12;

// ---------------------------------------------------------------------------
// Small complex helpers (the `DenseField` primitives, named for readability)
// ---------------------------------------------------------------------------

/// `C_Lᴴ M C_R` — an AO operator in the mixed `(k+q, k)` band basis.
pub(super) fn mo_project(cl: &Mat<c64>, m: &Mat<c64>, cr: &Mat<c64>) -> Result<Mat<c64>> {
    if same_coefficients(cl,cr) && roundoff_hermitian(m) {
        return super::kernel_q::hermitian_band_density(&<c64 as DenseField>::dense_adjoint(cl),m,1.0);
    }
    let left = <c64 as DenseField>::dense_adjoint(cl);
    let half = <c64 as DenseField>::dense_mul(&left, m)?;
    <c64 as DenseField>::dense_mul(&half, cr)
}

/// `scale · C_L M C_Rᴴ` — a band-basis object back in AO space.
fn ao_sandwich(cl: &Mat<c64>, m: &Mat<c64>, cr: &Mat<c64>, scale: f64) -> Result<Mat<c64>> {
    if same_coefficients(cl,cr) && roundoff_hermitian(m) {
        return super::kernel_q::hermitian_band_density(cl,m,scale);
    }
    let half = <c64 as DenseField>::dense_mul(cl, m)?;
    let right = <c64 as DenseField>::dense_adjoint(cr);
    let mut out = <c64 as DenseField>::dense_mul(&half, &right)?;
    <c64 as DenseField>::dense_scale_assign(&mut out, scale);
    Ok(out)
}

fn same_coefficients(a: &Mat<c64>, b: &Mat<c64>) -> bool {
    a.nrows()==b.nrows()&&a.ncols()==b.ncols()
        &&(0..a.nrows()).all(|i|(0..a.ncols()).all(|j|a[(i,j)]==b[(i,j)]))
}

/// Select a Hermitian congruence only within its input's arithmetic error.
/// Other mixed-k operators retain the full non-Hermitian multiplication.
fn roundoff_hermitian(m:&Mat<c64>)->bool {
    if m.nrows()!=m.ncols(){return false;}
    let mut scale=0.0_f64;let mut defect=0.0_f64;
    for i in 0..m.nrows(){for j in 0..m.ncols(){
        let v=m[(i,j)];if !v.re.is_finite()||!v.im.is_finite(){return false;}
        scale=scale.max(v.re.abs()).max(v.im.abs());
        let d=v-m[(j,i)].conj();defect=defect.max(d.re.abs()).max(d.im.abs());
    }}
    defect<=64.0*f64::EPSILON*scale
}

// ---------------------------------------------------------------------------
// The result of one solve
// ---------------------------------------------------------------------------

/// Everything one `(q, κ, β)` first-order solve produces, in the layout the
/// `D(q)` assembly consumes.
#[derive(Clone)]
pub struct QResponse {
    /// Primitive atom displaced.
    pub atom: usize,
    /// Cartesian axis displaced.
    pub axis: usize,
    /// Fractional `q` (primitive reciprocal units).
    pub q_fractional: [f64; 3],
    /// The solved orbital amplitudes at integer filling, or the density
    /// response after removing the closed common-occupation metric term
    /// at finite temperature. The layout is `(k+q, k)`.
    pub amplitudes: Amplitude<c64>,
    /// `U^b_oo(k) = −½ 𝔰^b_q(k)_oo` per grid `k` (closed form, parallel
    /// transport) — `occupied × occupied`.
    pub occ_occ: Vec<Mat<c64>>,
    /// `𝔰^b_q(k) = C(k+q)ᴴ S^{(b)}_q(k) C(k)`, full band block, per grid `k`.
    pub overlap_mo: Vec<Mat<c64>>,
    /// `ε^b_q(k)` (the mixed `(k+q, k)` oo block of the first-order
    /// multiplier), per grid `k`.
    pub multiplier: Vec<Mat<c64>>,
    /// `𝔉^b_q(k) = C(k+q)ᴴ(F^{(b)}_frozen + K_q[P^b])C(k)` — the FULL
    /// first-order Fock on the `(k+q, k)` band block, per grid `k`, evaluated
    /// AFTER the solve (theory §3.2 the post-solve multiplier).
    ///
    /// The `D(q)` assembly needs only its occupied block, through
    /// [`Self::multiplier`]. The ELECTRON-PHONON vertex
    /// ([`crate::dfpt::elph`]) needs every block, because it joins a band at
    /// `k` to a different band at `k+q`. Carried rather than recomputed:
    /// rebuilding it means re-running the kernel on `P^b`, which is the
    /// expensive part of the solve.
    pub fock_mo: Vec<Mat<c64>>,
    /// `P^b_q(k) = δP(U^b) + P^{S,b}`, AO, Brillouin-zone weight INSIDE.
    pub density: Vec<Mat<c64>>,
    /// `W^b_q(k)`, AO, Brillouin-zone weight INSIDE.
    pub energy_weighted: Vec<Mat<c64>>,
    /// What the occupation response of metallic DFPT did (theory §17.4/§17.5), or
    /// `None` on the integer path where there is none.
    pub occupation: Option<OccupationDiagnostics>,
    /// The design §2.2 report of the solve behind all of the above.
    pub solution: ResponseSolution<c64>,
}

/// What one METALLIC solve measured about its occupation response
/// (theory §17.4/§17.5) — every number here is measured on the converged
/// solution and none of it is imposed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OccupationDiagnostics {
    /// `δμ` (Eh) — the Lagrange multiplier of the `δN = 0` constraint (17.15),
    /// read back from the converged `δε` through (17.7). Exactly `0` at
    /// `q ≠ 0` (17.6).
    pub delta_mu: f64,
    /// `max_n |δf_n/Θ_nn + δε_n − δμ|` (Eh). Theory (17.15) says that
    /// combination is the SAME number for every partially occupied band —
    /// `δμ` itself — so this is a per-band identity on the CG solution, not a
    /// convergence estimate.
    pub delta_mu_spread: f64,
    /// `Σ_nk w_k δf_nk` on the CG solution (gate 3): zero by the projector `Π`,
    /// measured rather than trusted.
    pub electron_defect: f64,
    /// `max |δf_nk|` — the non-vacuity number of gates 1 and 6.
    pub max_delta_f: f64,
    /// `max |Im δρ_nn|`. The diagonal unknown is an OCCUPATION and therefore
    /// real; this is the measured departure, reported rather than projected
    /// away.
    pub max_imaginary_diagonal: f64,
    /// Worst `|δf^CG − δf^(17.8)|`, the CG diagonal against the closed-form
    /// `δf = −Θ(δε − δμ)` evaluated on the converged `δε`. Two routes to the
    /// same equation: the self-consistent one and de Gironcoli's.
    pub closed_form_defect: f64,
    /// `D_F = Σ_nk w_k Θ_nk` (Eh⁻¹) — what makes the fixture metallic at all.
    pub fermi_dos: f64,
    /// Number of diagonal (occupation) unknowns, summed over the grid.
    pub diagonal_unknowns: usize,
    /// `false` only under the gate-6 falsifier
    /// ([`QResponseSolver::without_occupation_response`]).
    pub enabled: bool,
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// The `(q, κ, β)` solve driver: one [`QPairSystem`] and one
/// [`RouteBKernel`], reused across every displacement at this `q`.
pub struct QResponseSolver<'a> {
    kernel: &'a RouteBKernel,
    qpairs: QPairSystem,
    q_fractional: [f64; 3],
    kpoints: Vec<[f64; 3]>,
    weight: f64,
}

impl<'a> QResponseSolver<'a> {
    /// Build the `(k+q, k)` system of `ground` and bind it to `kernel`, which
    /// must have been built at the SAME `q` and on the same k grid.
    ///
    /// A closed shell; [`Self::new_open_shell`] takes a collinear open shell.
    pub fn new(
        ground: &BlochGroundState,
        kernel: &'a RouteBKernel,
        q_fractional: [f64; 3],
    ) -> Result<Self> {
        Self::check_kernel_q(kernel, q_fractional)?;
        let qpairs = QPairSystem::build(ground, q_fractional)?;
        if kernel.spin_resolved() {
            return Err(GxtbError::InvalidInput(
                "a closed-shell reference was paired with an open-shell q-phased kernel"
                    .to_string(),
            ));
        }
        // metallic DFPT (theory §17) — where the refusal used to be.
        //
        // A Fermi-filled state is now SOLVED, in the band-pair density
        // `δρ = g∘U` rather than in the amplitude `U` ([`Self::solve_metallic`]).
        // The distinction is the whole stage: at `kT > 0` a Fermi-surface pair
        // has `g → 0` and `Δε → 0` with a finite ratio `Θ = g/Δε`, so `δρ`
        // stays bounded while `U = δρ/g` diverges (theory §17.5). The `U` loop
        // below is kept verbatim for the integer path, and the two loops are
        // held together by a bit-identity gate rather than by a comment: on a
        // gapped state whose occupations saturate at double precision they
        // produce the same bits (§17.7/§17.8).
        //
        // Refused elsewhere, by name: the open-shell metal on this route
        // ([`QPairSystem::build_open_shell`]) and the metallic `d/dk` field
        // response ([`crate::response::solver::occupation_response`]). The
        // D(q) of an open-shell metal comes from the supercell Hessian, whose
        // two channels carry a level and a multiplier each
        // ([`crate::hessian::metallic::UnrestrictedSmearedState`]).
        Self::bind(ground, kernel, qpairs, q_fractional)
    }

    /// The solver of a collinear open shell at integer filling: both spin
    /// channels in one system, coupled by an open-shell `kernel`. Each solve
    /// takes a perturbation per channel ([`Self::solve_open_shell`]), and every
    /// k-indexed field of its result runs over the alpha grid and then over the
    /// beta grid.
    pub fn new_open_shell(
        alpha: &BlochGroundState,
        beta: &BlochGroundState,
        kernel: &'a RouteBKernel,
        q_fractional: [f64; 3],
    ) -> Result<Self> {
        Self::check_kernel_q(kernel, q_fractional)?;
        if !kernel.spin_resolved() {
            return Err(GxtbError::InvalidInput(
                "an open-shell reference was paired with a closed-shell q-phased kernel"
                    .to_string(),
            ));
        }
        let qpairs = QPairSystem::build_open_shell(alpha, beta, q_fractional)?;
        Self::bind(alpha, kernel, qpairs, q_fractional)
    }

    fn check_kernel_q(kernel: &RouteBKernel, q_fractional: [f64; 3]) -> Result<()> {
        let layout_q = kernel.layout().q_fractional();
        for axis in 0..3 {
            if !((layout_q[axis] - q_fractional[axis]).abs() <= Q_MATCH_TOLERANCE) {
                return Err(GxtbError::InvalidInput(format!(
                    "the q-phased kernel carries q = {layout_q:?}, the solve was asked for \
                     {q_fractional:?}"
                )));
            }
        }
        Ok(())
    }

    fn bind(
        ground: &BlochGroundState,
        kernel: &'a RouteBKernel,
        qpairs: QPairSystem,
        q_fractional: [f64; 3],
    ) -> Result<Self> {
        let kpoints = qpairs.kpoints().to_vec();
        let channels = 1 + usize::from(kernel.spin_resolved());
        if kpoints.len() != channels * kernel.kpoints().len() {
            return Err(GxtbError::DimensionMismatch {
                context: "q-phased kernel k grid".to_string(),
                expected: format!("{} points", kpoints.len()),
                actual: format!("{}", channels * kernel.kpoints().len()),
            });
        }
        for (mine, theirs) in kpoints.iter().zip(kernel.kpoints().iter().cycle()) {
            for axis in 0..3 {
                if !((mine[axis] - theirs[axis]).abs() <= 1.0e-9) {
                    return Err(GxtbError::InvalidInput(format!(
                        "the kernel's k grid does not match the response system's ({mine:?} vs \
                         {theirs:?}); both must come from the same Bloch ground state"
                    )));
                }
            }
        }
        let weight = ground.kpoint_weight();
        Ok(Self {
            kernel,
            qpairs,
            q_fractional,
            kpoints,
            weight,
        })
    }

    /// The `(k+q, k)` band-pair system behind this solver.
    pub fn pairs(&self) -> &QPairSystem {
        &self.qpairs
    }

    /// FALSIFIER SWITCH (gate 6, theory §17.6): solve this metal with the
    /// occupation response DISABLED — no diagonal unknowns, `δf ≡ 0`, and no
    /// `δf` leg in `P^b` or `W^b`.
    ///
    /// **The `D(q)` this produces is WRONG for a metal, deliberately.** It is
    /// the control the enabled numbers are measured against. What it breaks
    /// is the VALUE: with `δf` gone the assembly is the second derivative of
    /// the free energy restricted to the off-diagonal `δρ` — a restricted
    /// variational minimum, which is why it STAYS Hermitian and keeps the
    /// acoustic sum rule (both are structurally blind to the switch, theory
    /// §17.6 corrected) — and it misses the finite-difference
    /// `d²A/dR²` by the curvature the occupation channel carries. If the value
    /// does NOT move, the fixture has too small a `D_F` for gates 4–5 to be
    /// saying anything. Every solve run through it carries a
    /// [`WARNING_PREFIX`] line naming the switch.
    ///
    /// A no-op on the integer path, where there is no occupation response to
    /// disable.
    #[must_use]
    pub fn without_occupation_response(mut self) -> Self {
        self.qpairs = self.qpairs.without_occupation_response();
        self
    }

    /// Fractional `q`.
    pub fn q_fractional(&self) -> [f64; 3] {
        self.q_fractional
    }

    /// Cartesian grid points, cell-major.
    pub fn kpoints(&self) -> &[[f64; 3]] {
        &self.kpoints
    }

    /// Uniform Brillouin-zone weight `w_k = 1/N_k`.
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Solve the first-order equations for one phonon perturbation and build
    /// `P^b_q(k)` and `W^b_q(k)`.
    ///
    /// `perturbation` must carry the SAME fractional `q` as this solver (the
    /// `+q` object; the `−q` partner never has to be built — see the module
    /// docs).
    ///
    /// A Fermi-filled state takes `solve_metallic` (private, so named rather
    /// than linked — rustdoc refuses a link from a public item to a private
    /// one) (metallic DFPT, theory
    /// §17): the same equations in the band-pair density `δρ = g∘U`, which is
    /// the variable that stays bounded at the Fermi surface. The integer path
    /// below is untouched by that, bit for bit.
    pub fn solve(
        &self,
        perturbation: &PhononPerturbation,
        config: &ResponseSolverConfig,
    ) -> Result<QResponse> {
        if self.kernel.spin_resolved() {
            return Err(GxtbError::InvalidInput(
                "an open-shell q-response needs the perturbation of each spin channel \
                 (QResponseSolver::solve_open_shell)"
                    .to_string(),
            ));
        }
        self.solve_channels(&[perturbation], config)
    }

    /// [`Self::solve`] for a collinear open shell. The two perturbations are
    /// the same displacement with the derivative of each spin's Fock matrix.
    pub fn solve_open_shell(
        &self,
        alpha: &PhononPerturbation,
        beta: &PhononPerturbation,
        config: &ResponseSolverConfig,
    ) -> Result<QResponse> {
        if !self.kernel.spin_resolved() {
            return Err(GxtbError::InvalidInput(
                "a closed-shell q-response takes one perturbation (QResponseSolver::solve)"
                    .to_string(),
            ));
        }
        if (alpha.atom, alpha.axis) != (beta.atom, beta.axis) {
            return Err(GxtbError::InvalidInput(format!(
                "the two spin channels were given different displacements ({:?} and {:?})",
                (alpha.atom, alpha.axis),
                (beta.atom, beta.axis)
            )));
        }
        self.solve_channels(&[alpha, beta], config)
    }

    /// The first-order equations of [`Self::solve`], with one perturbation per
    /// spin channel of the k list.
    fn solve_channels(
        &self,
        perturbations: &[&PhononPerturbation],
        config: &ResponseSolverConfig,
    ) -> Result<QResponse> {
        config.validate()?;
        for perturbation in perturbations {
            for axis in 0..3 {
                if !((perturbation.q_fractional[axis] - self.q_fractional[axis]).abs()
                    <= Q_MATCH_TOLERANCE)
                {
                    return Err(GxtbError::InvalidInput(format!(
                        "the phonon perturbation carries q = {:?}, the solver q = {:?}",
                        perturbation.q_fractional, self.q_fractional
                    )));
                }
            }
        }
        let perturbation = perturbations[0];
        if let Some(smearing) = self.qpairs.smearing() {
            return self.solve_metallic(perturbation, config, smearing);
        }
        let nk = self.kpoints.len();
        let system = self.qpairs.system();
        let kpairs = &system.pairs[0];
        let grid = nk / perturbations.len();
        // Electrons in a filled band: 2 for a closed shell, 1 per channel.
        let full = system.layout.f_max();

        // --- (1) the perturbation in Bloch and band form ---------------------
        let mut fock_mo = Vec::with_capacity(nk);
        let mut overlap_mo = Vec::with_capacity(nk);
        let mut occ_occ = Vec::with_capacity(nk);
        let mut metric_density = Vec::with_capacity(nk);
        // The perturbation's own magnitude — the reference every downstream
        // density image is "numerically zero" against ([`Self::kernel_image`]).
        let mut reference = 0.0f64;
        for (index, &k) in self.kpoints.iter().enumerate() {
            let pair = &kpairs[index];
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let bands_l = pair.left.bands();
            let bands_r = pair.right.bands();
            let fock = perturbations[index / grid].fock_at(k);
            let overlap = perturbation.overlap_at(k);
            if fock.nrows() != cl.nrows() || overlap.nrows() != cl.nrows() {
                return Err(GxtbError::DimensionMismatch {
                    context: "phonon perturbation AO extent".to_string(),
                    expected: format!("{}", cl.nrows()),
                    actual: format!("{} Fock / {} overlap", fock.nrows(), overlap.nrows()),
                });
            }
            for source in [&fock, &overlap] {
                for i in 0..source.nrows() {
                    for j in 0..source.ncols() {
                        let value = source[(i, j)].norm();
                        if value.total_cmp(&reference).is_gt() {
                            reference = value;
                        }
                    }
                }
            }
            let s_mo = mo_project(cl, &overlap, cr)?;
            let f_mo = mo_project(cl, &fock, cr)?;
            // U^b_oo = −½ 𝔰^b_oo (theory §2, parallel-transport gauge).
            let occ_l = pair.left.occupied();
            let occ_r = pair.right.occupied();
            let mut u_oo = Mat::<c64>::zeros(occ_l.len(), occ_r.len());
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    u_oo[(row, column)] = -0.5 * s_mo[(m, n)];
                }
            }
            // P^{S,b} = C_o(k+q)[−½(𝔰_oo f + f 𝔰_oo)]C_o(k)ᴴ = 2f C_o U_oo C_oᴴ
            // (f = 2 on the occupied block of a closed shell), weight inside.
            let mut band_block = Mat::<c64>::zeros(bands_l, bands_r);
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    band_block[(m, n)] = 2.0 * full * u_oo[(row, column)];
                }
            }
            metric_density.push(ao_sandwich(cl, &band_block, cr, self.weight)?);
            fock_mo.push(f_mo);
            overlap_mo.push(s_mo);
            occ_occ.push(u_oo);
        }

        // --- (2) the RHS, with the kernel on the KNOWN metric density --------
        let metric_image = self.kernel_image(&metric_density, reference)?;
        let rhs = self.right_hand_side(&fock_mo, &overlap_mo, &metric_image)?;

        // --- (3) the solve: (D + K̃) U = −R -----------------------------------
        let label = perturbation.label(self.qpairs.q_cartesian());
        let negative = self.qpairs.scaled(&rhs, c64::new(-1.0, 0.0))?;
        let solution = self.conjugate_gradients(&negative, &label, config, reference)?;

        // --- (4) the full first-order density and its kernel image -----------
        let mut density = Vec::with_capacity(nk);
        for (index, pair) in kpairs.iter().enumerate() {
            let (u_full, v_full) = self.band_amplitudes(index, &solution.amplitudes, &occ_occ)?;
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let mut band_block = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
            // P^{(1)} = C(k+q)[U f + f V]C(k)ᴴ, f on the occupied block:
            // the `·o` columns of U and the `o·` rows of V.
            for &n in pair.right.occupied() {
                for m in 0..pair.left.bands() {
                    band_block[(m, n)] += full * u_full[(m, n)];
                }
            }
            for &m in pair.left.occupied() {
                for n in 0..pair.right.bands() {
                    band_block[(m, n)] += full * v_full[(m, n)];
                }
            }
            density.push(ao_sandwich(cl, &band_block, cr, self.weight)?);
        }
        let full_blocks = self.kernel_image(&density, reference)?;

        // --- (5) ε^b_q(k) and W^b_q(k) ---------------------------------------
        let mut multiplier = Vec::with_capacity(nk);
        // The FULL first-order Fock per k, kept for the electron-phonon
        // vertex (which needs every band block, not just the occupied one).
        let mut full_fock = Vec::with_capacity(nk);
        let mut energy_weighted = Vec::with_capacity(nk);
        for (index, pair) in kpairs.iter().enumerate() {
            let (u_full, v_full) = self.band_amplitudes(index, &solution.amplitudes, &occ_occ)?;
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let occ_l = pair.left.occupied();
            let occ_r = pair.right.occupied();
            let eps_l = pair.left.energies();
            let eps_r = pair.right.energies();
            // 𝔉^b_q(k) = C(k+q)ᴴ(F^{(b)}_frozen + K_q[P^b])C(k) — the FULL
            // first-order Fock (theory §3.2: evaluated AFTER the solve).
            let kernel_mo = mo_project(cl, &full_blocks[index], cr)?;
            let mut fock_full = fock_mo[index].clone();
            for row in 0..fock_full.nrows() {
                for column in 0..fock_full.ncols() {
                    fock_full[(row, column)] += kernel_mo[(row, column)];
                }
            }
            full_fock.push(fock_full.clone());
            // ε^b_q(k) = [𝔉^b + V ε(k) + ε(k+q) U]_oo, and V_oo = U_oo.
            let mut eps_b = Mat::<c64>::zeros(occ_l.len(), occ_r.len());
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    eps_b[(row, column)] = fock_full[(m, n)]
                        + occ_occ[index][(row, column)] * eps_r[n]
                        + eps_l[m] * occ_occ[index][(row, column)];
                }
            }
            // W^b = C(k+q)[U f ε(k) + f ε(k+q) V + f ε^b]C(k)ᴴ.
            let mut band_block = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
            for &n in occ_r {
                for m in 0..pair.left.bands() {
                    band_block[(m, n)] += full * eps_r[n] * u_full[(m, n)];
                }
            }
            for &m in occ_l {
                for n in 0..pair.right.bands() {
                    band_block[(m, n)] += full * eps_l[m] * v_full[(m, n)];
                }
            }
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    band_block[(m, n)] += full * eps_b[(row, column)];
                }
            }
            energy_weighted.push(ao_sandwich(cl, &band_block, cr, self.weight)?);
            multiplier.push(eps_b);
        }

        Ok(QResponse {
            atom: perturbation.atom,
            axis: perturbation.axis,
            q_fractional: self.q_fractional,
            amplitudes: solution.amplitudes.clone(),
            occ_occ,
            overlap_mo,
            multiplier,
            fock_mo: full_fock,
            density,
            energy_weighted,
            occupation: None,
            solution,
        })
    }

    // ======================================================================
    // metallic DFPT (theory §17): the metallic solve, in the band-pair density
    // ======================================================================

    /// The `δρ` solve of theory §17.5 — the same first-order equations as
    /// [`Self::solve`], in the variable that stays bounded at a Fermi surface.
    ///
    /// # What is different, and why each difference is forced
    ///
    /// 1. **The unknown is `δρ = g∘U`, not `U`.** At `kT > 0` a pair straddling
    ///    `μ` has `g → 0` and `Δε → 0` with a finite ratio, so `U = δρ/g`
    ///    diverges while `δρ` does not. The equation is (17.12),
    ///    `(1/Θ)δρ + K̃[δP(δρ)] = −R`, whose diagonal is `1/Θ ≥ 4kT/f_max > 0`
    ///    on every unknown by the bound (17.11).
    /// 2. **The metric is the PLAIN `w_k` one** ([`QPairSystem::plain_inner`]).
    ///    §2's caveat that the signed metric goes indefinite once the
    ///    antiresonant block exists is a property of the `U` parametrisation;
    ///    in `δρ` the operator is SPD in the plain metric and `√⟨r,r⟩_w` is a
    ///    real number.
    /// 3. **The Jacobi step is `Θ∘r`** — a division by `1/Θ`, never by a
    ///    denominator that can vanish, so there is no `preconditioner_floor`
    ///    on this path.
    /// 4. **`q = 0` carries diagonal unknowns** — the occupations themselves
    ///    (17.13) — under the single constraint `Σ w δf = 0`, imposed by the
    ///    orthogonal projector `Π` whose multiplier is `δμ` (17.15).
    /// 5. **`P^b` and `W^b` grow their `δf` legs** (17.17)/(17.18).
    ///
    /// # What is NOT different
    ///
    /// The right-hand side, the `−q` partner rule, the `W(q)` metric term, the
    /// kernel and the convergence report. And on a state whose occupations are
    /// saturated at double precision the whole loop is BITWISE the integer one
    /// (theory §17.7/§17.8): the unknown set is the same rectangles, `1/Θ` is
    /// exactly `Δε/f_max`, `δρ` is exactly `f_max·U`, and every CG scalar is
    /// the same `f64`.
    fn solve_metallic(
        &self,
        perturbation: &PhononPerturbation,
        config: &ResponseSolverConfig,
        smearing: FermiDiracSmearing,
    ) -> Result<QResponse> {
        let nk = self.kpoints.len();
        let kpairs = &self.qpairs.system().pairs[0];

        // --- (1) the perturbation in band form, and the CLOSED part of δρ ----
        let mut fock_mo = Vec::with_capacity(nk);
        let mut overlap_mo = Vec::with_capacity(nk);
        let mut occ_occ = Vec::with_capacity(nk);
        let mut metric_density = Vec::with_capacity(nk);
        let mut reference = 0.0f64;
        for (index, &k) in self.kpoints.iter().enumerate() {
            let pair = &kpairs[index];
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let fock = perturbation.fock_at(k);
            let overlap = perturbation.overlap_at(k);
            if fock.nrows() != cl.nrows() || overlap.nrows() != cl.nrows() {
                return Err(GxtbError::DimensionMismatch {
                    context: "phonon perturbation AO extent".to_string(),
                    expected: format!("{}", cl.nrows()),
                    actual: format!("{} Fock / {} overlap", fock.nrows(), overlap.nrows()),
                });
            }
            for source in [&fock, &overlap] {
                for i in 0..source.nrows() {
                    for j in 0..source.ncols() {
                        let value = source[(i, j)].norm();
                        if value.total_cmp(&reference).is_gt() {
                            reference = value;
                        }
                    }
                }
            }
            let s_mo = mo_project(cl, &overlap, cr)?;
            let f_mo = mo_project(cl, &fock, cr)?;
            let occ_l = pair.left.occupied();
            let occ_r = pair.right.occupied();
            let mut u_oo = Mat::<c64>::zeros(occ_l.len(), occ_r.len());
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    u_oo[(row, column)] = -0.5 * s_mo[(m, n)];
                }
            }
            let band = self.closed_density_block(index, &s_mo);
            metric_density.push(ao_sandwich(cl, &band, cr, self.weight)?);
            fock_mo.push(f_mo);
            overlap_mo.push(s_mo);
            occ_occ.push(u_oo);
        }

        // --- (2) the RHS, with the kernel on the KNOWN part of δρ ------------
        let metric_image = self.kernel_image(&metric_density, reference)?;
        let rhs = self.metal_right_hand_side(&fock_mo, &overlap_mo, &metric_image)?;

        // --- (3) the solve: (Θ⁻¹ + K̃) δρ = −R on the δN = 0 subspace ---------
        let label = perturbation.label(self.qpairs.q_cartesian());
        let negative = self.qpairs.scaled(&rhs, c64::new(-1.0, 0.0))?;
        let solution = self.metal_conjugate_gradients(&negative, &label, config, reference)?;
        let rho = &solution.amplitudes;

        // --- (4) the FULL first-order density (17.17) and its kernel image ---
        let mut density = Vec::with_capacity(nk);
        for (index, pair) in kpairs.iter().enumerate() {
            let mut band = self.closed_density_block(index, &overlap_mo[index]);
            self.add_solved_density(index, rho, &mut band)?;
            density.push(ao_sandwich(
                pair.left.coefficients(),
                &band,
                pair.right.coefficients(),
                self.weight,
            )?);
        }
        let full_blocks = self.kernel_image(&density, reference)?;

        // --- (5) ε^b_q(k), W^b_q(k) (17.18), and the occupation diagnostics --
        let mut multiplier = Vec::with_capacity(nk);
        // The FULL first-order Fock per k, kept for the electron-phonon
        // vertex (which needs every band block, not just the occupied one).
        let mut full_fock = Vec::with_capacity(nk);
        let mut energy_weighted = Vec::with_capacity(nk);
        let mut delta_eps: Vec<Vec<f64>> = Vec::with_capacity(nk);
        let mut max_imaginary_diagonal = 0.0f64;
        for (index, pair) in kpairs.iter().enumerate() {
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let occ_l = pair.left.occupied();
            let occ_r = pair.right.occupied();
            let eps_l = pair.left.energies();
            let eps_r = pair.right.energies();
            let f_l = pair.left.occupations();
            let f_r = pair.right.occupations();
            let s_mo = &overlap_mo[index];
            // 𝔉^b_q(k), the FULL first-order Fock (theory §3.2: after the solve).
            let kernel_mo = mo_project(cl, &full_blocks[index], cr)?;
            let mut fock_full = fock_mo[index].clone();
            for row in 0..fock_full.nrows() {
                for column in 0..fock_full.ncols() {
                    fock_full[(row, column)] += kernel_mo[(row, column)];
                }
            }
            full_fock.push(fock_full.clone());
            // δε_n = [Cᴴ(F⁽¹⁾ − ε_n S^(a))C]_nn (17.5) — the object the
            // occupation response is built from. At q ≠ 0 the (n, n) entry of
            // the MIXED block is not a diagonal element of anything (it joins
            // two different k), so it is not this; the diagonal unknown set is
            // empty there by (17.6) and this vector is unused.
            let mut per_band = vec![0.0f64; pair.right.bands()];
            for n in 0..pair.right.bands().min(pair.left.bands()) {
                let value = fock_full[(n, n)] - eps_r[n] * s_mo[(n, n)];
                per_band[n] = value.re;
            }
            delta_eps.push(per_band);
            // ε^b_q(k) on the occupied block — the multiplier the integer path
            // reports, kept for the record; the W assembly below re-forms it
            // in the (17.18) order.
            let mut eps_b = Mat::<c64>::zeros(occ_l.len(), occ_r.len());
            for (row, &m) in occ_l.iter().enumerate() {
                for (column, &n) in occ_r.iter().enumerate() {
                    eps_b[(row, column)] = fock_full[(m, n)]
                        + occ_occ[index][(row, column)] * eps_r[n]
                        + eps_l[m] * occ_occ[index][(row, column)];
                }
            }
            // The common occupancy contributes a closed metric part and its
            // Fock derivative. Keep the same three terms as the integer
            // expression so the saturated reduction preserves every bit.
            let mut band = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
            for m in 0..pair.left.bands() {
                for n in 0..pair.right.bands() {
                    let common = f_l[m].min(f_r[n]);
                    if common == 0.0 {
                        continue;
                    }
                    let u = -0.5 * s_mo[(m, n)];
                    let eb = fock_full[(m, n)] + u * eps_r[n] + eps_l[m] * u;
                    band[(m, n)] += common * eps_r[n] * u;
                    band[(m, n)] += common * eps_l[m] * u;
                    band[(m, n)] += common * eb;
                }
            }
            let embed = !self.qpairs.stores_antiresonant();
            let amp = &rho.blocks[0][index];
            for (n_pos, &n) in occ_r.iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    if !self.qpairs.owns_resonant(index, m, n) {
                        continue;
                    }
                    let value = amp.resonant[(m_pos, n_pos)];
                    let diagonal = self.qpairs.is_diagonal_unknown(index, m, n);
                    if diagonal {
                        max_imaginary_diagonal = max_imaginary_diagonal.max(value.im.abs());
                    }
                    let chi = self.metal_pair_energy(index, m, n, true) * value;
                    band[(m, n)] += chi;
                    if embed && !diagonal {
                        band[(n, m)] += chi.conj();
                    }
                }
            }
            if let Some(anti) = &amp.antiresonant {
                for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                    for (m_pos, &m) in occ_l.iter().enumerate() {
                        if !self.qpairs.owns_antiresonant(index, m, n) {
                            continue;
                        }
                        band[(m, n)] += self.metal_pair_energy(index, m, n, false)
                            * anti[(m_pos, n_pos)];
                    }
                }
            }
            energy_weighted.push(ao_sandwich(cl, &band, cr, self.weight)?);
            multiplier.push(eps_b);
        }

        let occupation =
            self.occupation_diagnostics(rho, &delta_eps, &smearing, max_imaginary_diagonal)?;
        Ok(QResponse {
            atom: perturbation.atom,
            axis: perturbation.axis,
            q_fractional: self.q_fractional,
            amplitudes: solution.amplitudes.clone(),
            occ_occ,
            overlap_mo,
            multiplier,
            fock_mo: full_fock,
            density,
            energy_weighted,
            occupation: Some(occupation),
            solution,
        })
    }

    /// `χ_mn = ε̄_mn δρ_mn − f_n f_m 𝔰_mn/Θ_mn` — the energy-weighted
    /// counterpart of one solved `δρ` entry (theory (17.18)).
    ///
    /// The more occupied energy multiplies the metric perturbation in the
    /// Sternheimer source and the solved density in W. Equal fractional
    /// occupations give the symmetric energy mean. The common-occupation
    /// metric term is evaluated separately, so no term of order `1/Θ`
    /// enters the source as two occupations approach saturation.
    /// See de Gironcoli, Phys. Rev. B 51, 6773 (1995),
    /// <https://doi.org/10.1103/PhysRevB.51.6773>.
    fn metal_pair_energy(&self, index: usize, m: usize, n: usize, resonant: bool) -> f64 {
        let pair = &self.qpairs.system().pairs[0][index];
        let el = pair.left.energies()[m];
        let er = pair.right.energies()[n];
        let fl = pair.left.occupations()[m];
        let fr = pair.right.occupations()[n];
        if fl == fr {
            0.5 * el + 0.5 * er
        } else if resonant {
            er
        } else {
            el
        }
    }

    /// The contribution `−min(f_m, f_n) S¹_mn` shared by both bands. The
    /// solved density describes the unequal part and the thermal derivative.
    /// At integer filling the closed part is the occupied–occupied block.
    fn closed_density_block(&self, index: usize, overlap_mo: &Mat<c64>) -> Mat<c64> {
        let pair = &self.qpairs.system().pairs[0][index];
        let f_l = pair.left.occupations();
        let f_r = pair.right.occupations();
        let mut band = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
        for m in 0..pair.left.bands() {
            for n in 0..pair.right.bands() {
                let coefficient = 2.0 * f_l[m].min(f_r[n]);
                if coefficient == 0.0 {
                    continue;
                }
                band[(m, n)] = coefficient * (-0.5 * overlap_mo[(m, n)]);
            }
        }
        band
    }

    /// Add the SOLVED `δρ` to a band block, with the `q = 0` Hermitian
    /// embedding — and the diagonal placed exactly ONCE (placing `δf_n` twice
    /// would double the occupation response).
    fn add_solved_density(
        &self,
        index: usize,
        rho: &Amplitude<c64>,
        band: &mut Mat<c64>,
    ) -> Result<()> {
        let pair = &self.qpairs.system().pairs[0][index];
        let amp = &rho.blocks[0][index];
        let embed = !self.qpairs.stores_antiresonant();
        for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                if !self.qpairs.owns_resonant(index, m, n) {
                    continue;
                }
                let value = amp.resonant[(m_pos, n_pos)];
                band[(m, n)] += value;
                if embed && !self.qpairs.is_diagonal_unknown(index, m, n) {
                    band[(n, m)] += value.conj();
                }
            }
        }
        if let Some(anti) = &amp.antiresonant {
            for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                    if !self.qpairs.owns_antiresonant(index, m, n) {
                        continue;
                    }
                    band[(m, n)] += anti[(m_pos, n_pos)];
                }
            }
        }
        Ok(())
    }

    /// `R^b` of theory §2 in the `δρ` variable — the same expression, with the
    /// `ε_occ` multiplier generalised to fractional filling.
    ///
    /// `R_mn = 𝔣^frozen_mn + K̃[δρ^closed]_mn − ε̄_mn 𝔰_mn` on the solved pairs,
    /// with the multiplier returned by [`Self::metal_pair_energy`].
    ///
    /// Every slot that is not an unknown is left at zero, which is what puts
    /// the right-hand side in the subspace the operator acts on.
    fn metal_right_hand_side(
        &self,
        fock_mo: &[Mat<c64>],
        overlap_mo: &[Mat<c64>],
        metric_image: &[Mat<c64>],
    ) -> Result<Amplitude<c64>> {
        let kpairs = &self.qpairs.system().pairs[0];
        let stores_antiresonant = self.qpairs.stores_antiresonant();
        let mut blocks: Vec<AmpBlock<c64>> = Vec::with_capacity(kpairs.len());
        for (index, pair) in kpairs.iter().enumerate() {
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let kernel_mo = mo_project(cl, &metric_image[index], cr)?;
            let element = |m: usize, n: usize, multiplier: f64| -> c64 {
                let value: c64 = fock_mo[index][(m, n)] + kernel_mo[(m, n)]
                    - overlap_mo[index][(m, n)] * multiplier;
                value
            };
            let (nv, no) = pair.resonant_shape();
            let mut resonant = Mat::<c64>::zeros(nv, no);
            for (column, &n) in pair.right.occupied().iter().enumerate() {
                for (row, &m) in pair.left.virtuals().iter().enumerate() {
                    if !self.qpairs.owns_resonant(index, m, n) {
                        continue;
                    }
                    let multiplier = self.metal_pair_energy(index, m, n, true);
                    resonant[(row, column)] = element(m, n, multiplier);
                }
            }
            let mut antiresonant = None;
            if stores_antiresonant {
                let (no_l, nv_r) = pair.antiresonant_shape();
                let mut anti = Mat::<c64>::zeros(no_l, nv_r);
                for (column, &n) in pair.right.virtuals().iter().enumerate() {
                    for (row, &m) in pair.left.occupied().iter().enumerate() {
                        if !self.qpairs.owns_antiresonant(index, m, n) {
                            continue;
                        }
                        let multiplier = self.metal_pair_energy(index, m, n, false);
                        anti[(row, column)] = element(m, n, multiplier);
                    }
                }
                antiresonant = Some(anti);
            }
            blocks.push(AmpBlock {
                resonant,
                antiresonant,
            });
        }
        Ok(Amplitude {
            blocks: vec![blocks],
        })
    }

    /// Jacobi-preconditioned conjugate gradients on the `δρ` system, in the
    /// PLAIN `w_k` metric and on the `δN = 0` subspace — theory (17.12)/(17.15).
    ///
    /// Operation for operation [`Self::conjugate_gradients`], with three
    /// substitutions and nothing else: `Θ⁻¹ + K̃` for `D + K̃`,
    /// [`QPairSystem::plain_inner`] for the signed metric, and the projector
    /// `Π` applied to every operator image so the iterates never leave the
    /// constraint surface (the preconditioner eliminates the constraint on its
    /// own — see [`QPairSystem::metal_precondition`]). With no diagonal
    /// unknowns `Π` is the identity and the substitutions collapse to the
    /// identity as well, which is what makes the reduction of theory §17.7
    /// exact rather than approximate.
    ///
    /// # The convergence measure is the PRECONDITIONED residual
    ///
    /// `relative := √(⟨r, Θ∘r⟩ / ⟨b, Θ∘b⟩)`, and not `‖r‖_w/‖b‖_w`. On a metal
    /// the two are not interchangeable, and only the first one is a statement
    /// about the ANSWER. The diagonal unknowns of a smeared state span a huge
    /// range of compliance — a band `23 kT` above `μ` has `Θ_nn ≈ 2e-8` against
    /// a Fermi-surface band's `50`, nine orders — and the plain residual on
    /// such a slot is `(1/Θ)` times the solution error it represents. Measured
    /// on the dimerized-Li fixture: `‖r‖_w/‖b‖_w` stalls at `3.6e-7` while
    /// `⟨r,Θr⟩` has fallen thirteen orders to round-off, and the `3.6e-7` is a
    /// solution error of `2e-15`. Stopping on the plain measure would run CG
    /// past the point where its directions are pure kernel round-off.
    ///
    /// `⟨r,Θr⟩` is also the natural quantity: with `Θ⁻¹` the dominant part of
    /// the operator it is the ENERGY norm of the error, which is what CG
    /// actually minimises. The plain measure is still computed and carried in
    /// the trace, so the two can be compared rather than one silently replacing
    /// the other. At integer filling both stop at the same iteration — the
    /// bit-identity gate asserts exactly that.
    fn metal_conjugate_gradients(
        &self,
        rhs: &Amplitude<c64>,
        label: &str,
        config: &ResponseSolverConfig,
        reference: f64,
    ) -> Result<ResponseSolution<c64>> {
        let apply = |x: &Amplitude<c64>| -> Result<Amplitude<c64>> {
            let mut closure = |density: &Density<c64>| -> Result<Density<c64>> {
                Ok(Density::k_stacked(
                    self.kernel_image(density.k_blocks(0)?, reference)?,
                ))
            };
            let mut image = self.qpairs.metal_operator_apply(&mut closure, x)?;
            self.qpairs.metal_project(&mut image)?;
            Ok(image)
        };

        let mut warnings = Vec::new();
        if !self.qpairs.occupation_response_enabled() {
            warnings.push(format!(
                "{WARNING_PREFIX} {label}: the OCCUPATION RESPONSE IS DISABLED \
                 (QResponseSolver::without_occupation_response). This is the gate-6 falsifier: on \
                 a metal the resulting D(q) is WRONG — δf ≡ 0 removes the (17.17)/(17.18) legs, so \
                 the assembly is the second derivative of A restricted to the off-diagonal δρ and \
                 misses d²A/dR² (theory §17.6). Never a production path"
            ));
        }
        let mut u = self.qpairs.zeros();
        let mut r = rhs.clone();
        self.qpairs.metal_project(&mut r)?;
        let mut z = self.qpairs.metal_precondition(&r)?;
        let mut p = z.clone();
        let mut rz_old = self.qpairs.plain_inner(&r, &z)?;
        // The convergence MEASURE is `√(⟨r, Θ∘r⟩ / ⟨b, Θ∘b⟩)`, not
        // `‖r‖_w/‖b‖_w`. See the doc comment: on a metal the two disagree by
        // orders of magnitude, and only the first one is a statement about the
        // ANSWER.
        let reference_rz = rz_old.abs().max(BREAKDOWN);
        let b_norm = self.qpairs.plain_norm(rhs)?.max(BREAKDOWN);
        let mut relative = (rz_old.max(0.0) / reference_rz).sqrt();
        let mut plain_relative = self.qpairs.plain_norm(&r)? / b_norm;
        let mut iterations = 0usize;
        for _ in 0..config.max_iterations {
            if !relative.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "metallic response solve ({label}) produced a non-finite relative residual \
                     after {iterations} iteration(s) (b-norm {b_norm:.3e}); the δρ operator is \
                     broken in this configuration — refusing to return amplitudes"
                )));
            }
            if relative > config.divergence_factor {
                return Err(GxtbError::InvalidInput(format!(
                    "metallic response solve ({label}) diverged: relative residual \
                     {relative:.3e} after {iterations} iteration(s) exceeds the divergence factor \
                     {:.1e}; Θ⁻¹ + K̃_q is not SPD here — refusing to return amplitudes",
                    config.divergence_factor
                )));
            }
            if relative < config.tolerance {
                break;
            }
            let ap = apply(&p)?;
            iterations += 1;
            let denom = self.qpairs.plain_inner(&p, &ap)?;
            if denom.abs() < BREAKDOWN {
                break;
            }
            if denom < 0.0 {
                // Theory §17.5 bounds the spectrum below by `4kT/f_max > 0`,
                // so a negative curvature is either a broken reference state
                // or a search direction that has shrunk into the round-off of
                // the KERNEL's own arithmetic — the density image of `p` is
                // then a few `1e-12` of the perturbation and `⟨p, K̃p⟩` is
                // noise of the same size as `Σ(1/Θ)|p|²`. The two are
                // distinguished by WHERE the residual already is: after it has
                // fallen inside `accept_residual` there is nothing left for a
                // further step to correct, and the measured curvature is
                // reported rather than either ignored or dressed up as an
                // instability.
                if relative <= config.accept_residual {
                    warnings.push(format!(
                        "{WARNING_PREFIX} {label}: the metallic CG stopped at iteration \
                         {iterations} on a curvature ⟨p, Ap⟩_w = {denom:.3e} ≤ 0, with the \
                         preconditioned relative residual already at {relative:.3e} (within \
                         accept_residual {:.1e}). Theory §17.5 makes Θ⁻¹ + K̃ positive definite, \
                         so this is the finite-precision exhaustion of the Krylov space — the \
                         search direction's density image has reached the kernel's round-off — \
                         and not an indefinite operator",
                        config.accept_residual
                    ));
                    break;
                }
                return Err(GxtbError::InvalidInput(format!(
                    "metallic response solve ({label}): the curvature ⟨p, Ap⟩_w = {denom:.3e} is \
                     negative at iteration {iterations}, with the relative residual still at \
                     {relative:.3e} — Θ⁻¹ + K̃_q is not positive definite in the plain BZ metric, \
                     though theory §17.5 bounds its spectrum below by 4kT/f_max > 0 (an unstable \
                     reference state, or occupations that are not the Fermi–Dirac ones of the \
                     stored level)"
                )));
            }
            let alpha = rz_old / denom;
            u.add_scaled_assign(&p, alpha)?;
            r.add_scaled_assign(&ap, -alpha)?;
            z = self.qpairs.metal_precondition(&r)?;
            let rz_new = self.qpairs.plain_inner(&r, &z)?;
            relative = (rz_new.max(0.0) / reference_rz).sqrt();
            plain_relative = self.qpairs.plain_norm(&r)? / b_norm;
            if rz_old.abs() < BREAKDOWN {
                break;
            }
            let beta = rz_new / rz_old;
            let mut next = z.clone();
            next.add_scaled_assign(&p, beta)?;
            p = next;
            rz_old = rz_new;
        }
        if !relative.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "metallic response solve ({label}) ended with a non-finite relative residual after \
                 {iterations} iteration(s); refusing to return amplitudes"
            )));
        }

        let converged = if relative <= config.tolerance {
            true
        } else if relative <= config.accept_residual {
            warnings.push(format!(
                "{WARNING_PREFIX} {label}: loose convergence — preconditioned relative residual \
                 {relative:.3e} (plain {plain_relative:.3e}) after {iterations} iteration(s) is \
                 above the tolerance {:.1e} but within accept_residual {:.1e}; the result is used",
                config.tolerance, config.accept_residual
            ));
            true
        } else {
            warnings.push(format!(
                "{WARNING_PREFIX} {label}: metallic response solve did NOT converge — \
                 preconditioned relative residual {relative:.3e} (plain {plain_relative:.3e}) \
                 after {iterations} iteration(s) (max_iterations {}, tolerance {:.1e}, \
                 accept_residual {:.1e}); the amplitudes are returned with converged = false and \
                 every quantity built from them is unconverged",
                config.max_iterations, config.tolerance, config.accept_residual
            ));
            false
        };
        Ok(ResponseSolution {
            perturbation: label.to_string(),
            amplitudes: u,
            residual: relative,
            iterations,
            converged,
            solver_used: SolverKind::PreconditionedConjugateGradient,
            warnings,
        })
    }

    /// Everything the occupation response of this solve can be MEASURED
    /// against, on the converged solution (theory §17.4/§17.5).
    ///
    /// The cross-check that matters: the CG diagonal `δf_n` is compared with
    /// the CLOSED FORM (17.8) `δf = −Θ(δε − δμ)` evaluated through
    /// [`occupation_response`] on the converged `δε` — the same equation
    /// reached by two independent routes (a self-consistent Krylov solve and
    /// de Gironcoli's algebraic one), so a sign or a weight wrong in either is
    /// visible as a number rather than as a plausible `D(q)`.
    fn occupation_diagnostics(
        &self,
        rho: &Amplitude<c64>,
        delta_eps: &[Vec<f64>],
        smearing: &FermiDiracSmearing,
        max_imaginary_diagonal: f64,
    ) -> Result<OccupationDiagnostics> {
        let kpairs = &self.qpairs.system().pairs[0];
        let mut fermi_dos = 0.0f64;
        let mut diagonal_unknowns = 0usize;
        let mut max_delta_f = 0.0f64;
        for (index, pair) in kpairs.iter().enumerate() {
            for &n in self.qpairs.diagonal_bands(index) {
                fermi_dos += pair.weight * smearing.diagonal_ratio(pair.right.energies()[n]);
                diagonal_unknowns += 1;
            }
        }
        let electron_defect = self.qpairs.metal_electron_count(rho)?;
        if diagonal_unknowns == 0 {
            return Ok(OccupationDiagnostics {
                delta_mu: 0.0,
                delta_mu_spread: 0.0,
                electron_defect,
                max_delta_f: 0.0,
                max_imaginary_diagonal,
                closed_form_defect: 0.0,
                fermi_dos,
                diagonal_unknowns,
                enabled: self.qpairs.occupation_response_enabled(),
            });
        }
        // (17.7)/(17.8) on the converged δε, through the gated implementation.
        let stacked = vec![delta_eps.to_vec()];
        let closed = occupation_response(self.qpairs.system(), &stacked, 0.0)?;
        let mut delta_mu_spread = 0.0f64;
        let mut closed_form_defect = 0.0f64;
        for (index, pair) in kpairs.iter().enumerate() {
            let amp = &rho.blocks[0][index];
            for &n in self.qpairs.diagonal_bands(index) {
                let m_pos = pair
                    .left
                    .virtuals()
                    .iter()
                    .position(|&b| b == n)
                    .expect("a partial band is virtual");
                let n_pos = pair
                    .right
                    .occupied()
                    .iter()
                    .position(|&b| b == n)
                    .expect("a partial band is occupied");
                let delta_f = amp.resonant[(m_pos, n_pos)].re;
                max_delta_f = max_delta_f.max(delta_f.abs());
                // (17.15): δf_n/Θ_nn + δε_n is δμ for EVERY partial band.
                let per_band = delta_f * smearing.diagonal_inverse_ratio(pair.right.energies()[n])
                    + delta_eps[index][n];
                delta_mu_spread = delta_mu_spread.max((per_band - closed.delta_mu).abs());
                closed_form_defect =
                    closed_form_defect.max((delta_f - closed.delta_f[0][index][n]).abs());
            }
        }
        Ok(OccupationDiagnostics {
            delta_mu: closed.delta_mu,
            delta_mu_spread,
            electron_defect,
            max_delta_f,
            max_imaginary_diagonal,
            closed_form_defect,
            fermi_dos,
            diagonal_unknowns,
            enabled: self.qpairs.occupation_response_enabled(),
        })
    }

    /// `K_q` on a density stack, with a NUMERICALLY ZERO stack short-circuited
    /// to the exact zero image.
    ///
    /// `reference` is the magnitude of the perturbation the stack was built
    /// from. [`RouteBKernel::apply_home_row`] tests the q-symmetric sector
    /// RELATIVELY (`max|b − q_partner(b)| / max|b|`), which is the right test
    /// for a physical density image and has no meaning at all for one that is
    /// zero by symmetry: the LiH-chain fixture has a symmetry-forbidden
    /// `𝔰^b_oo` on the transverse displacements, whose `P^{S,b}` comes out at
    /// `max|P| = 2.3e-17` against `max|S^b_q| = 2.8e-1` — a ratio of `8e-17`,
    /// f64 round-off — with an ABSOLUTE symmetry defect of `7e-22` that the
    /// relative test reports as `3.1e-5` and refuses.
    ///
    /// The floor is five orders above that ratio and far below anything a
    /// response can contribute: a stack at `1e-12` of the perturbation moves
    /// `D(q)` by `~1e-12` of a force constant, three orders under the
    /// `1e-6 Eh/bohr²` cross gate. Nothing is symmetrized or cleaned here —
    /// the alternative would be to relax the kernel's sector test, which is
    /// the one guard that catches a genuine sector violation.
    fn kernel_image(&self, blocks: &[Mat<c64>], reference: f64) -> Result<Vec<Mat<c64>>> {
        let mut scale = 0.0f64;
        for block in blocks {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    let value = block[(i, j)].norm();
                    if value.total_cmp(&scale).is_gt() {
                        scale = value;
                    }
                }
            }
        }
        // Negated form: a NaN scale must fall through to the kernel, which
        // refuses a non-finite density image, rather than be short-circuited.
        if !(scale > ZERO_DENSITY_FLOOR * reference) {
            return Ok(blocks
                .iter()
                .map(|block| Mat::<c64>::zeros(block.nrows(), block.ncols()))
                .collect());
        }
        let image = self.kernel.apply_from(&Density::k_stacked(blocks.to_vec()), reference)?;
        Ok(image.k_blocks(0)?.to_vec())
    }

    /// `U^b_{·o}(k)` and `V_{o·}(k) = (U^{(−q)}(k+q))ᴴ_{o·}`, both as full
    /// `bands(k+q) × bands(k)` blocks with the irrelevant sectors left at
    /// zero (module docs: `V_oo = U_oo`, `V_ov = −U^{anti}`, and at `q = 0`,
    /// where the antiresonant block is not stored, `V_ov = (U_vo)ᴴ`).
    fn band_amplitudes(
        &self,
        index: usize,
        amplitudes: &Amplitude<c64>,
        occ_occ: &[Mat<c64>],
    ) -> Result<(Mat<c64>, Mat<c64>)> {
        let pair = &self.qpairs.system().pairs[0][index];
        let block = &amplitudes.blocks[0][index];
        let occ_l = pair.left.occupied();
        let virt_l = pair.left.virtuals();
        let occ_r = pair.right.occupied();
        let virt_r = pair.right.virtuals();
        let mut u_full = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
        let mut v_full = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
        let u_oo = &occ_occ[index];
        for (row, &m) in occ_l.iter().enumerate() {
            for (column, &n) in occ_r.iter().enumerate() {
                u_full[(m, n)] = u_oo[(row, column)];
                v_full[(m, n)] = u_oo[(row, column)];
            }
        }
        for (column, &n) in occ_r.iter().enumerate() {
            for (row, &m) in virt_l.iter().enumerate() {
                u_full[(m, n)] = block.resonant[(row, column)];
            }
        }
        match block.antiresonant.as_ref() {
            Some(anti) => {
                for (row, &m) in occ_l.iter().enumerate() {
                    for (column, &n) in virt_r.iter().enumerate() {
                        v_full[(m, n)] = -anti[(row, column)];
                    }
                }
            }
            None => {
                // q = 0: the antiresonant block is `−conj` of the resonant
                // one and is not stored, so `V_ov = (U_vo)ᴴ`. The virtual /
                // occupied index lists coincide on both sides there.
                if occ_l.len() != occ_r.len() || virt_l.len() != virt_r.len() {
                    return Err(GxtbError::InvalidInput(
                        "a q = 0 pair with different band partitions on the two sides: the \
                         unstored antiresonant block cannot be reconstructed"
                            .to_string(),
                    ));
                }
                for (row, &m) in occ_l.iter().enumerate() {
                    for (column, &n) in virt_r.iter().enumerate() {
                        v_full[(m, n)] = block.resonant[(column, row)].conj();
                    }
                }
            }
        }
        Ok((u_full, v_full))
    }

    /// `R^b` of theory §2 on both amplitude blocks:
    /// `R_mn = [C(k+q)ᴴ(F^{(b)} + K_q[P^{S,b}])C(k)]_mn − 𝔰^b_q(k)_mn ε_occ`.
    ///
    /// **`ε_occ` is the energy of the OCCUPIED member of the band pair**:
    /// `ε_n(k)` on the resonant block (`m` virtual at `k+q`, `n` occupied at
    /// `k`) and `ε_m(k+q)` on the antiresonant one (`m` occupied at `k+q`,
    /// `n` virtual at `k`). Theory §2 writes `ε_n(k)` and adds "the SAME
    /// equation holds on both amplitude blocks with no sign flips"; that is
    /// exactly right for the OPERATOR, and the flat reading `ε_n(k)` is right
    /// for the block §2 derives (the free column index of
    /// `F(λ)C_o(λ) = S(λ)C_o(λ)ε_o(λ)` is occupied, i.e. the resonant block).
    /// The antiresonant block is the CONJUGATE of the `−q` equation for the
    /// occupied orbital `m` at `k+q`, so its multiplier is that orbital's own
    /// `ε_m(k+q)`.
    ///
    /// Two independent checks, both of which fail on the flat reading:
    ///
    /// - At `q = 0`, where `U^{anti} = −conj(U^{res})ᵀ`, conjugating the
    ///   antiresonant equation must reproduce the resonant one. It does with
    ///   `ε_m` (the occupied energy on both sides) and does not with `ε_n`.
    /// - The q-symmetric sector. `R` must satisfy `R(k)_{mn} = R(k″)_{nm}`
    ///   with `k″ = −k−q` (up to the eigenvector gauge), because `D⁻¹` maps
    ///   that "+" sector onto the amplitude sector
    ///   `U^{res}(k)ᵀ = −U^{anti}(k″)` — which is precisely the condition for
    ///   `δP(U)` to be complex-symmetric, i.e. for
    ///   [`RouteBKernel::apply_home_row`] to accept it at all. Under the flat
    ///   reading the two sides differ by `𝔰_mn(ε_m(k+q) − ε_n(k))`, the
    ///   amplitudes leave the sector, and the kernel refuses mid-CG — which
    ///   is exactly how this was found (relative defect `6.0e-1` at
    ///   `q = ½` on `[2,1,1]`, against `1.4e-17` for the metric density that
    ///   never sees the multiplier).
    fn right_hand_side(
        &self,
        fock_mo: &[Mat<c64>],
        overlap_mo: &[Mat<c64>],
        metric_image: &[Mat<c64>],
    ) -> Result<Amplitude<c64>> {
        let kpairs = &self.qpairs.system().pairs[0];
        let stores_antiresonant = self.qpairs.stores_antiresonant();
        let mut blocks = Vec::with_capacity(kpairs.len());
        for (index, pair) in kpairs.iter().enumerate() {
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let kernel_mo = mo_project(cl, &metric_image[index], cr)?;
            let eps_l = pair.left.energies();
            let eps_r = pair.right.energies();
            // `occupied_energy` is the multiplier of the pair: ε of whichever
            // of the two bands is the occupied one (see the doc comment).
            let element = |m: usize, n: usize, occupied_energy: f64| -> c64 {
                fock_mo[index][(m, n)] + kernel_mo[(m, n)]
                    - overlap_mo[index][(m, n)] * occupied_energy
            };
            let (nv, no) = pair.resonant_shape();
            let mut resonant = Mat::<c64>::zeros(nv, no);
            for (column, &n) in pair.right.occupied().iter().enumerate() {
                for (row, &m) in pair.left.virtuals().iter().enumerate() {
                    resonant[(row, column)] = element(m, n, eps_r[n]);
                }
            }
            let antiresonant = stores_antiresonant.then(|| {
                let (no_l, nv_r) = pair.antiresonant_shape();
                let mut anti = Mat::<c64>::zeros(no_l, nv_r);
                for (column, &n) in pair.right.virtuals().iter().enumerate() {
                    for (row, &m) in pair.left.occupied().iter().enumerate() {
                        anti[(row, column)] = element(m, n, eps_l[m]);
                    }
                }
                anti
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

    /// Jacobi-preconditioned conjugate gradients in `⟨,⟩_g` on the
    /// `(k+q, k)` layout — [`crate::response::solver::solve`], operation for
    /// operation, with the [`QPairSystem`] operators.
    ///
    /// **One deliberate difference, and it is not cosmetic.** The residual is
    /// measured in [`QPairSystem::weighted_norm`] (`√Σ_k w_k Σ |g_mn||X_mn|²`)
    /// rather than in `√⟨r,r⟩_g`. Once the antiresonant block is stored
    /// (`q ≠ 0`) the SIGNED metric is INDEFINITE as a bilinear form —
    /// `g = +f_max` on the resonant block and `−f_max` on the antiresonant one
    /// — so `⟨r,r⟩_g` is routinely negative and its square root is a NaN that
    /// the divergence guard would report as a broken operator. (It is exactly
    /// what this loop did on the first `q = ½` run: `b-norm 1.000e-300`,
    /// non-finite residual, zero iterations.) The single-`k` layouts of
    /// `response::solver` never see it because they do not store the block.
    ///
    /// The CG ALGEBRA still runs in the signed metric and must: `⟨p, Ap⟩_g`
    /// and `⟨r, z⟩_g` are the positive quantities of theory §2 (resonant
    /// `g > 0, Δε > 0`; antiresonant `g < 0, Δε < 0`, so every term is
    /// positive), which is what makes `D + K̃` self-adjoint and positive
    /// definite here. Only the stopping MEASURE changes.
    fn conjugate_gradients(
        &self,
        rhs: &Amplitude<c64>,
        label: &str,
        config: &ResponseSolverConfig,
        reference: f64,
    ) -> Result<ResponseSolution<c64>> {
        let metric = self.qpairs.system().metric();
        let floor = config.preconditioner_floor;
        let apply = |x: &Amplitude<c64>| -> Result<Amplitude<c64>> {
            let mut closure = |density: &Density<c64>| -> Result<Density<c64>> {
                Ok(Density::k_stacked(
                    self.kernel_image(density.k_blocks(0)?, reference)?,
                ))
            };
            self.qpairs.operator_apply(&mut closure, x)
        };

        let mut u = self.qpairs.zeros();
        let mut r = rhs.clone();
        let mut z = self.qpairs.divide_by_denominators(&r, floor)?;
        let mut p = z.clone();
        let mut rz_old = metric.inner(&r, &z)?;
        let b_norm = self.qpairs.weighted_norm(rhs)?.max(BREAKDOWN);
        let mut relative = self.qpairs.weighted_norm(&r)? / b_norm;
        let mut iterations = 0usize;
        for _ in 0..config.max_iterations {
            if !relative.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "response solve ({label}) produced a non-finite relative residual after \
                     {iterations} iteration(s) (b-norm {b_norm:.3e}); the q-phased response \
                     operator is broken in this configuration — refusing to return amplitudes"
                )));
            }
            if relative > config.divergence_factor {
                return Err(GxtbError::InvalidInput(format!(
                    "response solve ({label}) diverged: relative residual {relative:.3e} after \
                     {iterations} iteration(s) exceeds the divergence factor {:.1e}; D + K̃_q is \
                     not SPD here — refusing to return amplitudes",
                    config.divergence_factor
                )));
            }
            if relative < config.tolerance {
                break;
            }
            let ap = apply(&p)?;
            iterations += 1;
            let denom = metric.inner(&p, &ap)?;
            // The length of `p` in |g|: the signed one is zero on every direction
            // whose two blocks mirror each other, which at a zone-boundary `q`
            // is all of them.
            let norm = self.qpairs.weighted_norm(&p)?.powi(2);
            if norm < BREAKDOWN {
                break;
            }
            // A flat direction is refused whatever the sign it rounds to.
            if denom < UNRESOLVED_CURVATURE * norm || denom <= 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "response solve ({label}): the curvature ⟨p, Ap⟩_g = {denom:.3e} is not positive \
                     at iteration {iterations} — D + K̃_q is not positive definite in the \
                     signed-occupation metric (an unstable reference state)"
                )));
            }
            let alpha = rz_old / denom;
            u.add_scaled_assign(&p, alpha)?;
            r.add_scaled_assign(&ap, -alpha)?;
            relative = self.qpairs.weighted_norm(&r)? / b_norm;
            z = self.qpairs.divide_by_denominators(&r, floor)?;
            let rz_new = metric.inner(&r, &z)?;
            if rz_old.abs() < BREAKDOWN {
                break;
            }
            let beta = rz_new / rz_old;
            let mut next = z.clone();
            next.add_scaled_assign(&p, beta)?;
            p = next;
            rz_old = rz_new;
        }
        if !relative.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "response solve ({label}) ended with a non-finite relative residual after \
                 {iterations} iteration(s); refusing to return amplitudes"
            )));
        }

        let mut warnings = Vec::new();
        let converged = if relative <= config.tolerance {
            true
        } else if relative <= config.accept_residual {
            warnings.push(format!(
                "{WARNING_PREFIX} {label}: loose convergence — relative residual {relative:.3e} \
                 after {iterations} iteration(s) is above the tolerance {:.1e} but within \
                 accept_residual {:.1e}; the result is used",
                config.tolerance, config.accept_residual
            ));
            true
        } else {
            warnings.push(format!(
                "{WARNING_PREFIX} {label}: response solve did NOT converge — relative residual \
                 {relative:.3e} after {iterations} iteration(s) (max_iterations {}, tolerance \
                 {:.1e}, accept_residual {:.1e}); the amplitudes are returned with converged = \
                 false and every quantity built from them is unconverged",
                config.max_iterations, config.tolerance, config.accept_residual
            ));
            false
        };
        Ok(ResponseSolution {
            perturbation: label.to_string(),
            amplitudes: u,
            residual: relative,
            iterations,
            converged,
            solver_used: SolverKind::PreconditionedConjugateGradient,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Localize the q-symmetric sector: the raw `∂S/∂A(q)` home-row family,
    /// the occupied projectors' `ρ(k)ᵀ = ρ(−k)` and the metric density
    /// `P^{S,b}`, each measured against [`super::super::phased::PhasedHomeRow`]'s
    /// own `q_partner` involution.
    #[test]
    #[ignore = "diagnostic: localizes the q-symmetry sector of the metric density"]
    fn diagnose_the_q_symmetric_sector_of_the_metric_density() {
        use crate::dfpt::ground_state::BlochGroundState;
        use crate::dfpt::kernel_q::RouteBKernel;
        use crate::dfpt::phased::PhasedHomeRow;
        use crate::integrals::GeneratedScfOptions;
        use crate::molecule::{Atom, Molecule};
        use crate::parameters::ParameterStore;
        use crate::periodic::Lattice;

        let calculator = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let primitive = Molecule::new(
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
            Lattice::new([[8.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"),
        );
        let replication = [2usize, 1, 1];
        let q = [0.5, 0.0, 0.0];
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut state = calculator
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");
        let kernel = RouteBKernel::build(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            &ground,
            q,
        )
        .expect("kernel");
        let layout = kernel.layout().clone();

        let overlap_columns = state
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let fock_columns = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &calculator,
            &supercell.molecule,
            &options,
            &state,
            &density,
        )
        .expect("F_R columns");
        let (_, _, translations) =
            crate::integrals::kpoint_realspace_blocks(&state, &supercell.molecule, replication)
                .expect("blocks");
        let cells: usize = replication.iter().product();
        let nao_primitive = density.nrows() / cells;
        let supercell_vectors = *supercell.molecule.cell().expect("cell").vectors();
        let mut primitive_vectors = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                primitive_vectors[axis][component] =
                    supercell_vectors[axis][component] / replication[axis] as f64;
            }
        }
        let reciprocal = *Lattice::new(primitive_vectors)
            .expect("primitive")
            .reciprocal();
        let perturbation = crate::dfpt::perturbation_supercell::phased_perturbation(
            &fock_columns,
            &overlap_columns,
            &translations,
            &reciprocal,
            primitive.len(),
            nao_primitive,
            0,
            0,
            q,
        )
        .expect("phased perturbation");

        // (a) the raw ∂S/∂A(q) home-row family.
        let mut raw_re = Vec::with_capacity(cells);
        let mut raw_im = Vec::with_capacity(cells);
        for delta in 0..cells {
            let (re, im) = perturbation.overlap_block(delta).expect("overlap block");
            raw_re.push(re.clone());
            raw_im.push(im.clone());
        }
        let raw = PhasedHomeRow::from_parts(&layout, raw_re, raw_im).expect("home row");
        let (defect, scale) = raw.q_symmetry_defect();
        eprintln!("(a) raw ∂S/∂A(q): defect {defect:.3e} against {scale:.3e}");

        // (b) ρ(k)ᵀ vs ρ(−k−q), and the S-perturbation's own k-space sector.
        let solver = QResponseSolver::new(&ground, &kernel, q).expect("solver");
        let kpairs = &solver.qpairs.system().pairs[0];
        let torus = layout.torus();
        let k_plus_q = solver.qpairs.k_plus_q().to_vec();
        let mut projectors = Vec::with_capacity(cells);
        for index in 0..cells {
            let eigen = ground.eigen_at(index).expect("eigen");
            let occupied = ground.occupied_bands().expect("occupied");
            let nao = eigen.vectors.nrows();
            let mut rho = Mat::<c64>::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..nao {
                    let mut acc = c64::new(0.0, 0.0);
                    for band in 0..occupied {
                        acc += eigen.vectors[(i, band)] * eigen.vectors[(j, band)].conj();
                    }
                    rho[(i, j)] = acc;
                }
            }
            projectors.push(rho);
        }
        let mut worst = 0.0f64;
        for index in 0..cells {
            let partner = torus.negate(index);
            for i in 0..projectors[index].nrows() {
                for j in 0..projectors[index].ncols() {
                    worst =
                        worst.max((projectors[index][(j, i)] - projectors[partner][(i, j)]).norm());
                }
            }
        }
        eprintln!("(b) max |ρ(k)ᵀ − ρ(−k)| over the grid: {worst:.3e}");

        let mut worst = 0.0f64;
        let mut sscale = 0.0f64;
        for index in 0..cells {
            let here = perturbation.overlap_at(solver.kpoints()[index]);
            let partner_index = torus.negate(k_plus_q[index]);
            let there = perturbation.overlap_at(solver.kpoints()[partner_index]);
            for i in 0..here.nrows() {
                for j in 0..here.ncols() {
                    worst = worst.max((here[(j, i)] - there[(i, j)]).norm());
                    sscale = sscale.max(here[(i, j)].norm());
                }
            }
        }
        eprintln!("(c) max |S^b(k)ᵀ − S^b(−k−q)|: {worst:.3e} against {sscale:.3e}");

        // (d) the metric density itself.
        let mut metric = Vec::with_capacity(cells);
        for (index, pair) in kpairs.iter().enumerate() {
            let cl = pair.left.coefficients();
            let cr = pair.right.coefficients();
            let s_mo = mo_project(cl, &perturbation.overlap_at(solver.kpoints()[index]), cr)
                .expect("s_mo");
            let mut band_block = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
            for &m in pair.left.occupied() {
                for &n in pair.right.occupied() {
                    band_block[(m, n)] = -2.0 * s_mo[(m, n)];
                }
            }
            metric.push(ao_sandwich(cl, &band_block, cr, solver.weight).expect("metric density"));
        }
        let home = PhasedHomeRow::from_bloch_stack(&layout, &metric, solver.kpoints())
            .expect("inverse fold");
        let (defect, scale) = home.q_symmetry_defect();
        eprintln!("(d) P^{{S,b}}: defect {defect:.3e} against {scale:.3e}");
    }

    /// The first-order density this module builds (`C(k+q)[U f + f V]C(k)ᴴ`
    /// with `V` from the module docs' identity) must be, block for block, the
    /// solver's own [`QPairSystem::delta_density`] plus the closed-form
    /// metric part — at `q = 0` (where the antiresonant block is not stored
    /// and `V_ov` is reconstructed) and at `q = ½`.
    ///
    /// This is the one place the `V_ov = −U^{anti}` identity is checked
    /// against an INDEPENDENT implementation of the same object, so a sign
    /// slip there cannot hide behind the CG loop.
    #[test]
    fn the_first_order_density_matches_the_solver_image_plus_the_metric_part() {
        use crate::dfpt::ground_state::BlochGroundState;
        use crate::dfpt::kernel_q::RouteBKernel;
        use crate::integrals::GeneratedScfOptions;
        use crate::molecule::{Atom, Molecule};
        use crate::parameters::ParameterStore;
        use crate::periodic::Lattice;

        let calculator = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let primitive = Molecule::new(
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
            Lattice::new([[8.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"),
        );
        let replication = [2usize, 1, 1];
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut state = calculator
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");

        for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
            let kernel = RouteBKernel::build(
                &mut state,
                &supercell.molecule,
                replication,
                &options,
                &ground,
                q,
            )
            .expect("kernel");
            let solver = QResponseSolver::new(&ground, &kernel, q).expect("solver");
            // A deterministic amplitude in the layout (no physics needed —
            // the identity is algebraic).
            let mut amplitudes = solver.qpairs.zeros();
            let mut seed = 1u64;
            let mut next = || -> f64 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            for block in amplitudes.blocks[0].iter_mut() {
                for i in 0..block.resonant.nrows() {
                    for j in 0..block.resonant.ncols() {
                        block.resonant[(i, j)] = c64::new(next(), next());
                    }
                }
                if let Some(anti) = block.antiresonant.as_mut() {
                    for i in 0..anti.nrows() {
                        for j in 0..anti.ncols() {
                            anti[(i, j)] = c64::new(next(), next());
                        }
                    }
                }
            }
            // Zero the metric part: `occ_occ = 0` isolates `δP(U)`.
            let zeros: Vec<Mat<c64>> = solver.qpairs.system().pairs[0]
                .iter()
                .map(|pair| {
                    Mat::<c64>::zeros(pair.left.occupied().len(), pair.right.occupied().len())
                })
                .collect();
            let reference = solver
                .qpairs
                .delta_density(&amplitudes)
                .expect("solver density");
            let reference_blocks = reference.k_blocks(0).expect("k blocks");
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for (index, pair) in solver.qpairs.system().pairs[0].iter().enumerate() {
                let (u_full, v_full) = solver
                    .band_amplitudes(index, &amplitudes, &zeros)
                    .expect("band amplitudes");
                let mut band_block = Mat::<c64>::zeros(pair.left.bands(), pair.right.bands());
                for &n in pair.right.occupied() {
                    for m in 0..pair.left.bands() {
                        band_block[(m, n)] += 2.0 * u_full[(m, n)];
                    }
                }
                for &m in pair.left.occupied() {
                    for n in 0..pair.right.bands() {
                        band_block[(m, n)] += 2.0 * v_full[(m, n)];
                    }
                }
                let mine = ao_sandwich(
                    pair.left.coefficients(),
                    &band_block,
                    pair.right.coefficients(),
                    solver.weight,
                )
                .expect("sandwich");
                for i in 0..mine.nrows() {
                    for j in 0..mine.ncols() {
                        worst = worst.max((mine[(i, j)] - reference_blocks[index][(i, j)]).norm());
                        scale = scale.max(reference_blocks[index][(i, j)].norm());
                    }
                }
            }
            eprintln!("q = {q:?}: |δP(mine) − δP(solver)| = {worst:.3e} against {scale:.3e}");
            assert!(scale > 1.0e-6, "vacuous probe at q = {q:?}");
            assert!(
                worst <= 1.0e-14 * scale,
                "the V-block reconstruction disagrees with the solver's density image at \
                 q = {q:?}: {worst:.3e}"
            );
        }
    }
}
