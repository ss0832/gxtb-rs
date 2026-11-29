// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! metallic DFPT for the MOLECULAR analytic Hessian: the occupation response
//! `δf`, the Fermi-level shift `δμ`, and `d²A/dR²` of the Mermin free energy
//! `A = E − T·S_el` (theory `docs/theory.md` §17).
//!
//! # What was wrong before this module
//!
//! `hessian::analytic_hessian_report` builds its frozen `(P, W)` leg from the
//! Fermi–Dirac filling the SCF converged, but its CPHF leg went through
//! `super::cpscf::OccVirtResponsePropagator::from_converged_restricted`,
//! which SYNTHESISES an aufbau filling (`f = 2` below `⌊N/2⌋`, `0` above) at
//! every electronic temperature. At `kT > 0` the two legs therefore described
//! different states, and the result was the COLD second derivative wearing an
//! analytic label — silently, because every structural identity survives the
//! omission (theory §17.6, corrected: the acoustic sum rule and
//! Hermiticity are both blind to a consistently restricted variational space).
//!
//! # The physics, in the form this module implements it
//!
//! The variational object is `A`, and the unknown is the band-pair density
//! `δρ`, NOT the orbital rotation `U`. At `kT > 0` a pair straddling the Fermi
//! level has `g_mn = f_n − f_m → 0` together with `Δε_mn → 0`, so `U = δρ/g`
//! diverges while `δρ` stays finite: the singularity is in the
//! parametrisation (theory §17.5). In `δρ` the first-order equation is
//!
//! ```text
//!     (Θ⁻¹ + K̃) δρ + R = δμ · 1_diag,        Θ_mn = g_mn / Δε_mn > 0,   (17.15)
//! ```
//!
//! on the subspace `Σ_n δρ_nn = 0`, with `δμ` the Lagrange multiplier of that
//! constraint. The diagonal of (17.15) IS the occupation response:
//! `δρ_nn = δf_n = −Θ_nn(δε_n − δμ)`. There is no separate solver and no
//! separate smearing weight — de Gironcoli's `∂f/∂ε` is the smooth `Δε → 0`
//! limit of the very ratio the integer path refuses as "denominator too
//! small" (theory (17.10)).
//!
//! `Θ⁻¹ + K̃` is symmetric POSITIVE DEFINITE with spectrum bounded below by
//! `4kT/f_max` (theory (17.11)), so the plain Euclidean metric is correct here
//! and Jacobi preconditioning is a MULTIPLICATION by `Θ` — never a division by
//! a denominator that can vanish, hence no `preconditioner_floor` on this
//! path.
//!
//! # Storage: one entry per unordered pair, weighted 2 / 1
//!
//! `δρ` is real symmetric for a molecule, so an off-diagonal unordered pair is
//! ONE unknown standing for TWO entries of `δρ`. The stored slot is the one
//! with `g_mn > 0` (theory §17.5's sign-of-`g` ownership, which partitions the
//! overlapping `occ`/`virt` sets exactly once), the diagonal unknowns are the
//! partially occupied bands, and the inner product weighs an off-diagonal slot
//! by 2 and a diagonal slot by 1. That weighting is not cosmetic: it is what
//! makes `⟨x, K̃y⟩ = Tr[δP(x) K[δP(y)]]` and hence the operator self-adjoint.
//! With the plain unweighted sum the kernel term is `(T + D)/2` for a
//! non-symmetric `D`, and CG would converge to the wrong fixed point.
//!
//! # The assembly
//!
//! ```text
//!     A^{(ab)} = A^{(ab)}_frozen + Tr(F^{(a)}_frozen P^b) − Tr(S^{(a)} W^b)   (17.16)
//! ```
//!
//! with the FULL first derivatives, which is where `δf` enters:
//!
//! ```text
//!     P^b = C [ δρ^closed + δρ ] Cᵀ                                          (17.17)
//!     W^b = C [ W^closed + χ(δρ) + diag(δf_n ε_n) ] Cᵀ                       (17.18)
//! ```
//!
//! `δρ^closed_mn = −½(f_m + f_n) 𝔰_mn` on the pairs with `g_mn = 0` is the
//! metric part `P^{S,b}` generalised; at integer filling it is exactly the
//! occupied–occupied rectangle at `−f_max 𝔰`, the same bits the integer route
//! writes. There is NO separate entropy Hessian: `∂A/∂f = μ` is the same
//! constant for every band, so the second-order occupation change and the
//! `δμ^a δf^b` cross term both drop out by particle conservation (theory
//! §17.6).
//!
//! # Reduction to the integer path
//!
//! On a filling saturated at double precision this module's unknown set, `Θ⁻¹`
//! (`= Δε/f_max` exactly), `δρ` (`= f_max · U` exactly) and every CG scalar are
//! the integer route's, because IEEE-754 scaling by the power of two `f_max`
//! is exact (theory §17.7). What is ASSERTED is weaker than that, and the
//! difference is worth stating: `a_gapped_molecule_at_room_temperature_reproduces_the_integer_hessian`
//! compares the two Hessians at the CG tolerance, NOT with `to_bits`, because
//! the two ASSEMBLIES still differ in floating point even where the unknowns
//! agree exactly — the metallic branch writes (17.16) directly, the integer
//! branch the Scheme-A reorganisation.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{
    FERMI_DOS_FLOOR, FermiDiracSmearing, OCCUPATION_RESOLUTION, WARNING_PREFIX,
};

/// One molecular Fermi-smeared reference state: the converged orbitals, the
/// filling the SCF actually used, and the unknown layout theory §17.5 gives
/// them.
///
/// ONE channel at a time. [`Self::from_converged_restricted`] builds the
/// restricted channel (`f_max = 2`) and [`Self::from_converged_spin`] builds
/// one spin channel of an open shell (`f_max = 1`); the open-shell metal is
/// the PAIR of them under two separately conserved particle numbers, which is
/// [`UnrestrictedSmearedState`] — not a refusal. The routes that still have
/// no occupation channel at all are the ones behind
/// `super::cpscf::refuse_smeared_reference`.
#[derive(Clone, Debug)]
pub struct MolecularSmearedState {
    coefficients: Matrix,
    energies: Vec<f64>,
    occupations: Vec<f64>,
    smearing: FermiDiracSmearing,
    /// Bands that are neither full nor empty at [`OCCUPATION_RESOLUTION`] —
    /// the diagonal unknowns of (17.15), ascending.
    partial: Vec<usize>,
    /// FALSIFIER SWITCH: when `false` the diagonal unknowns are dropped, `δf`
    /// is identically zero and the constraint is vacuous. This produces a
    /// KNOWN-WRONG Hessian for a smeared state, on purpose, so a gate can show
    /// the enabled numbers move.
    occupation_response: bool,
}

/// What one metallic solve measured about its occupation channel.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularOccupationDiagnostics {
    /// The Fermi-level shift `δμ` (Eh per unit perturbation), the Lagrange
    /// multiplier of `Σ_n δf_n = 0`.
    pub delta_mu: f64,
    /// `D_F = Σ_n Θ_nn`, the smeared density of states at the Fermi level
    /// (times `f_max`); `0` on a gapped state, which is what makes `δμ`
    /// undetermined and unused there.
    pub fermi_dos: f64,
    /// `max_n |δf_n|`.
    pub max_delta_f: f64,
    /// `Σ_n δf_n`, which the constraint makes zero — measured, not trusted.
    pub electron_defect: f64,
    /// Number of diagonal unknowns.
    pub diagonal_unknowns: usize,
}

/// The first-order objects one coordinate's solve produces.
#[derive(Clone, Debug)]
pub struct MolecularSmearedResponse {
    /// `P^b` (17.17), AO basis.
    pub density: Matrix,
    /// `W^b` (17.18), AO basis.
    pub energy_weighted: Matrix,
    /// `δf_n`, one per band.
    pub delta_f: Vec<f64>,
    /// The occupation channel's diagnostics.
    pub occupation: MolecularOccupationDiagnostics,
    /// Whether the CG converged to `config.tolerance`.
    pub converged: bool,
    /// Relative preconditioned residual at the last iteration.
    pub residual: f64,
    /// Iterations taken.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines, if any.
    pub warnings: Vec<String>,
}

impl MolecularSmearedState {
    /// Rebuild the reference state from the converged restricted Fock and
    /// overlap at the electronic temperature the SCF ran at.
    ///
    /// The occupations come from the SCF's OWN filler
    /// ([`crate::scf::fermi_occupations_with_level`]) so that the metric
    /// weight `g = f_n − f_m` and the regularised ratio `Θ` are the same
    /// function of the same Fermi level (theory §17.9). Refilling them from a
    /// different `μ` here would silently change the reference state.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when `kt` is not finite and positive (that
    /// is the integer path and has no smearing object), when the electron
    /// count does not fit the orbital space, or when the diagonalisation
    /// fails.
    pub fn from_converged_restricted(
        fock: &Matrix,
        overlap: &Matrix,
        electrons: usize,
        kt: f64,
    ) -> Result<Self> {
        // The SAME fill the restricted SCF driver used: one spin channel to
        // occupations in [0, 1] against `N/2`, doubled to `f_max = 2`.
        Self::from_filling(fock, overlap, electrons as f64 / 2.0, 2.0, kt, false)
    }

    /// The shared builder behind the restricted and per-spin constructors:
    /// diagonalise, fill at `(channel_electrons, kt)` with the SCF's own
    /// filler, scale to `f_max`, and record which bands are partially
    /// occupied.
    ///
    /// One function so the two channels cannot drift apart in how they read
    /// the Fermi level — theory §17.9 needs the metric weight `g` and the
    /// regularised ratio `Θ` to be the same function of the same `μ`.
    fn from_filling(
        fock: &Matrix,
        overlap: &Matrix,
        channel_electrons: f64,
        f_max: f64,
        kt: f64,
        exact: bool,
    ) -> Result<Self> {
        if !(kt.is_finite() && kt > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "MolecularSmearedState: kT must be finite and strictly positive, got {kt} Eh \
                 (kT = 0 is the integer path, which has no occupation response)"
            )));
        }
        let eigen = crate::scf::generalized_symmetric_eigen(fock, overlap)?;
        let norb = eigen.values.len();
        if !(channel_electrons.is_finite() && channel_electrons >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "MolecularSmearedState: the channel electron count must be finite and \
                 non-negative, got {channel_electrons}"
            )));
        }
        if channel_electrons > norb as f64 {
            return Err(GxtbError::InvalidInput(format!(
                "MolecularSmearedState: {channel_electrons} electrons cannot fit into {norb} \
                 orbitals of one spin channel"
            )));
        }
        let (sigma, origin, mu) = if exact {
            let (sigma, mu) = crate::scf::weighted_fermi_occupations_with_level(
                &eigen.values,
                &vec![1.; norb],
                channel_electrons,
                kt,
            )?;
            (sigma, 0.0, mu)
        } else {
            // The compatibility Newton loop reports its last update. The
            // occupations still belong to the level before that update.
            let filling = crate::scf::fermi_filling_detail(&eigen.values, channel_electrons, kt);
            (
                filling.occupations,
                filling.evaluation_origin,
                filling.evaluation_level,
            )
        };
        let occupations: Vec<f64> = sigma.iter().map(|value| f_max * value).collect();
        let smearing = if channel_electrons == 0.0 {
            FermiDiracSmearing::empty_channel(kt, f_max)?
        } else {
            FermiDiracSmearing::with_origin(kt, origin, mu, f_max)?
        };
        let empty_floor = f_max * OCCUPATION_RESOLUTION;
        let partial: Vec<usize> = (0..norb)
            .filter(|&band| occupations[band] > empty_floor && occupations[band] < f_max)
            .collect();
        Ok(Self {
            coefficients: eigen.vectors,
            energies: eigen.values,
            occupations,
            smearing,
            partial,
            occupation_response: true,
        })
    }

    /// One SPIN channel of an unrestricted state (`f_max = 1`), from that
    /// channel's converged Fock and its own electron count.
    ///
    /// The crate's unrestricted SCF fills each channel with its OWN Fermi
    /// level (`scf.rs` calls the filler once per spin with that spin's count),
    /// so this reproduces the reference state rather than imposing a shared
    /// one — see [`UnrestrictedSmearedState`] on why that matters.
    ///
    /// # Errors
    /// As [`Self::from_converged_restricted`].
    pub fn from_converged_spin(
        fock: &Matrix,
        overlap: &Matrix,
        electrons: usize,
        kt: f64,
    ) -> Result<Self> {
        Self::from_filling(fock, overlap, electrons as f64, 1.0, kt, false)
    }

    /// Fixed-number Fermi equilibrium for an already converged spectrum.
    pub(crate) fn from_exact_filling(
        fock: &Matrix, overlap: &Matrix, electrons: usize, f_max: f64, kt: f64,
    ) -> Result<Self> {
        Self::from_filling(fock, overlap, electrons as f64 / f_max, f_max, kt, true)
    }

    /// `Θ⁻¹ ∘ x + image` on the stored slots — the operator's own action,
    /// shared by the restricted and open-shell drivers so the stiffness is
    /// written once.
    fn stiffness_plus_image(&self, x: &Matrix, image_mo: &Matrix) -> Matrix {
        let norb = self.orbitals();
        let mut out = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                out[(m, n)] = self.inverse_ratio(m, n) * x[(m, n)] + image_mo[(m, n)];
            }
        }
        out
    }

    /// `target += scale · source` on the stored slots.
    fn axpy_owned(&self, target: &mut Matrix, scale: f64, source: &Matrix) {
        let norb = self.orbitals();
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                target[(m, n)] += scale * source[(m, n)];
            }
        }
    }

    /// `direction = source + scale · direction` on the stored slots (the CG
    /// search-direction update).
    fn scale_add_owned(&self, direction: &mut Matrix, scale: f64, source: &Matrix) {
        let norb = self.orbitals();
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                direction[(m, n)] = source[(m, n)] + scale * direction[(m, n)];
            }
        }
    }

    /// `δμ`, the multiplier of `Σ_n δρ_nn = 0`, from the converged residual
    /// image `(Θ⁻¹ + K̃)δρ + R` (17.15).
    ///
    /// Below the Fermi-DOS floor the state has no Fermi surface, the
    /// constraint is vacuous and `δμ` is undetermined: the convention is `0`
    /// (theory §17.4, "an empty constraint has no multiplier").
    fn multiplier(&self, image: &Matrix, rhs: &Matrix) -> f64 {
        let norb = self.orbitals();
        let mut total = image.clone();
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                total[(m, n)] += rhs[(m, n)];
            }
        }
        if self.fermi_dos() > FERMI_DOS_FLOOR {
            self.diagonal_mean(&total)
        } else {
            0.0
        }
    }

    /// `D_F = Σ_n Θ_nn` over the diagonal unknowns — the smeared density of
    /// states at the Fermi level (times `f_max`).
    fn fermi_dos(&self) -> f64 {
        self.partial
            .iter()
            .map(|&n| self.smearing.diagonal_ratio(self.energies[n]))
            .sum()
    }

    /// `δρ^closed + δρ`, the full first-order band density (17.17).
    fn full_band_density(&self, closed: &Matrix, x: &Matrix) -> Matrix {
        let norb = self.orbitals();
        let mut band = closed.clone();
        let solved = self.embed(x);
        for m in 0..norb {
            for n in 0..norb {
                band[(m, n)] += solved[(m, n)];
            }
        }
        band
    }

    /// `δf_n = δρ_nn` on the diagonal unknowns (17.15), with the diagnostics
    /// that say whether the constraint held.
    fn occupation_from_solution(
        &self,
        x: &Matrix,
        delta_mu: f64,
    ) -> (Vec<f64>, MolecularOccupationDiagnostics) {
        let mut delta_f = vec![0.0f64; self.orbitals()];
        let mut max_delta_f = 0.0f64;
        let mut electron_defect = 0.0f64;
        for &n in &self.partial {
            delta_f[n] = x[(n, n)];
            max_delta_f = max_delta_f.max(delta_f[n].abs());
            electron_defect += delta_f[n];
        }
        (
            delta_f,
            MolecularOccupationDiagnostics {
                delta_mu,
                fermi_dos: self.fermi_dos(),
                max_delta_f,
                electron_defect,
                diagonal_unknowns: self.partial.len(),
            },
        )
    }

    /// FALSIFIER SWITCH (theory §17.6): drop the occupation channel.
    ///
    /// **This returns a state whose Hessian is WRONG for a metal, on
    /// purpose.** It exists so a gate can show that `d²A/dR²` MOVES by a
    /// measurable amount without `δf`; if it did not, the fixture would not be
    /// metallic enough for the enabled numbers to prove anything. The
    /// structural identities do NOT move — the restricted problem is still a
    /// consistent variational one — so their survival is not evidence.
    #[must_use]
    pub fn without_occupation_response(mut self) -> Self {
        self.occupation_response = false;
        self.partial.clear();
        self
    }

    /// Converged MO coefficients `C` (AO × MO).
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }
    /// Orbital energies (Eh, ascending).
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }
    /// The filling the SCF converged, in `[0, f_max]`.
    pub fn occupations(&self) -> &[f64] {
        &self.occupations
    }
    /// Smearing at the temperature and chemical potential that produced the
    /// reference occupations.
    pub fn smearing(&self) -> FermiDiracSmearing {
        self.smearing
    }
    /// Bands carrying a diagonal (occupation) unknown, ascending.
    pub fn partial(&self) -> &[usize] {
        &self.partial
    }
    /// Number of molecular orbitals.
    pub fn orbitals(&self) -> usize {
        self.energies.len()
    }

    /// `g_mn = f_n − f_m`.
    fn signed_weight(&self, m: usize, n: usize) -> f64 {
        self.occupations[n] - self.occupations[m]
    }

    /// Is slot `(m, n)` a stored unknown?
    ///
    /// Unequal populations use the sign of `g` to store each pair once.
    /// Equal fractional populations carry the occupation response of the
    /// entire degenerate block, including its lower triangle. The
    /// degenerate limit follows the smeared density derivative of
    /// [de Gironcoli](https://doi.org/10.1103/PhysRevB.51.6773).
    fn owns(&self, m: usize, n: usize) -> bool {
        if m == n {
            return self.partial.binary_search(&n).is_ok();
        }
        let weight = self.signed_weight(m, n);
        weight > 0.0 || (weight == 0.0 && m > n && self.partial.binary_search(&n).is_ok())
    }

    /// `1/Θ_mn`, through the same expression on and off the diagonal — the
    /// smooth limit (17.10) needs no branch.
    fn inverse_ratio(&self, m: usize, n: usize) -> f64 {
        self.smearing.inverse_ratio(
            self.energies[m],
            self.occupations[m],
            self.energies[n],
            self.occupations[n],
        )
    }

    /// `Θ_mn`, likewise.
    fn ratio(&self, m: usize, n: usize) -> f64 {
        self.smearing.ratio(
            self.energies[m],
            self.occupations[m],
            self.energies[n],
            self.occupations[n],
        )
    }

    /// The inner-product weight of one stored slot: 2 off the diagonal (it
    /// stands for two entries of the symmetric `δρ`), 1 on it.
    fn slot_weight(&self, m: usize, n: usize) -> f64 {
        if m == n { 1.0 } else { 2.0 }
    }

    /// `⟨x, y⟩_w` over the stored slots.
    fn inner(&self, x: &Matrix, y: &Matrix) -> f64 {
        let norb = self.orbitals();
        let mut total = 0.0;
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                total += self.slot_weight(m, n) * x[(m, n)] * y[(m, n)];
            }
        }
        total
    }

    /// Mirror the stored slots into the full symmetric `δρ` (the diagonal
    /// placed exactly ONCE — placing `δf_n` twice would double the occupation
    /// response).
    fn embed(&self, x: &Matrix) -> Matrix {
        let norb = self.orbitals();
        let mut full = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                full[(m, n)] += x[(m, n)];
                if m != n {
                    full[(n, m)] += x[(m, n)];
                }
            }
        }
        full
    }

    /// `A = C M Cᵀ`, the AO image of a band-basis matrix.
    fn ao_sandwich(&self, band: &Matrix) -> Result<Matrix> {
        let temp = self.coefficients.mul(band)?;
        temp.mul(&self.coefficients.transpose())
    }

    /// `M = Cᵀ A C`, the band-basis image of an AO matrix.
    fn mo_project(&self, ao: &Matrix) -> Result<Matrix> {
        let temp = self.coefficients.transpose().mul(ao)?;
        temp.mul(&self.coefficients)
    }

    /// The closed part of the first-order band density, `−min(f_m,f_n) 𝔰_mn`.
    ///
    /// Equal fractional populations have an additional occupation solution
    /// on top of this metric term. The divided difference has the
    /// `−f′(ε)` limit over the entire degenerate block.
    fn closed_density(&self, overlap_mo: &Matrix) -> Matrix {
        let norb = self.orbitals();
        let mut band = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                let common = self.occupations[m].min(self.occupations[n]);
                if common == 0.0 {
                    continue;
                }
                band[(m, n)] = -common * overlap_mo[(m, n)];
            }
        }
        band
    }

    /// Energy of the more occupied member and its degenerate limit.
    fn active_energy(&self, m: usize, n: usize) -> f64 {
        if self.occupations[m] == self.occupations[n] {
            0.5 * (self.energies[m] + self.energies[n])
        } else {
            // The stored unequal pair has f_n > f_m.
            self.energies[n]
        }
    }

    /// `R_mn` after separating the common-occupation metric density.
    ///
    /// `R_mn = 𝔣^frozen_mn + K̃[δρ^closed]_mn − ε_active 𝔰_mn`.
    /// Moving the whole common occupation outside the solve keeps the metric
    /// contribution finite even when the divided difference tends to zero.
    fn right_hand_side(
        &self,
        fock_mo: &Matrix,
        overlap_mo: &Matrix,
        closed_kernel_mo: &Matrix,
    ) -> Matrix {
        let norb = self.orbitals();
        let mut rhs = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                rhs[(m, n)] = fock_mo[(m, n)] + closed_kernel_mo[(m, n)]
                    - self.active_energy(m, n) * overlap_mo[(m, n)];
            }
        }
        rhs
    }

    /// `⟨1_diag, x⟩_w / ⟨1_diag, 1_diag⟩_w`, or `0` when the constraint is
    /// vacuous (no diagonal unknowns — a gapped state, theory §17.4's
    /// "an empty constraint has no multiplier").
    fn diagonal_mean(&self, x: &Matrix) -> f64 {
        if self.partial.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.partial.iter().map(|&n| x[(n, n)]).sum();
        sum / self.partial.len() as f64
    }

    /// The orthogonal projector `Π` onto `Σ_n δρ_nn = 0`, in place.
    fn project(&self, x: &mut Matrix) {
        if self.partial.is_empty() {
            return;
        }
        let mean = self.diagonal_mean(x);
        for &n in &self.partial {
            x[(n, n)] -= mean;
        }
    }

    /// `Θ ∘ r`, the Jacobi step — a MULTIPLICATION, so there is no floor.
    fn precondition(&self, r: &Matrix) -> Matrix {
        let norb = self.orbitals();
        let mut z = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                z[(m, n)] = self.ratio(m, n) * r[(m, n)];
            }
        }
        z
    }

    /// `(Θ⁻¹ + K̃) x` on the stored slots, with `K̃x = Cᵀ K[C E(x) Cᵀ] C`.
    fn apply(
        &self,
        x: &Matrix,
        kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    ) -> Result<Matrix> {
        let norb = self.orbitals();
        let delta_p = self.ao_sandwich(&self.embed(x))?;
        let image = self.mo_project(&kernel(&delta_p)?)?;
        let mut out = Matrix::zeros(norb, norb);
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                out[(m, n)] = self.inverse_ratio(m, n) * x[(m, n)] + image[(m, n)];
            }
        }
        Ok(out)
    }

    /// Solve one coordinate and assemble `P^b`, `W^b` and `δf`.
    ///
    /// `fock_frozen` is `F^{(b)}` with the density held fixed and
    /// `overlap_derivative` is `S^{(b)}`, both in the AO basis; `kernel` is the
    /// production `K = ∂F/∂P`.
    ///
    /// # Convergence reporting (design §2.2)
    /// An unconverged-but-finite solve is RETURNED with `converged = false`
    /// and a `WARNING [cpscf]` line naming the perturbation; only a
    /// non-finite or diverging one is an error.
    pub fn solve(
        &self,
        fock_frozen: &Matrix,
        overlap_derivative: &Matrix,
        kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
        perturbation: &str,
        config: &ResponseSolverConfig,
    ) -> Result<MolecularSmearedResponse> {
        config.validate()?;
        let norb = self.orbitals();
        let fock_mo = self.mo_project(fock_frozen)?;
        let overlap_mo = self.mo_project(overlap_derivative)?;

        // --- the closed part and its kernel image ---------------------------
        let closed = self.closed_density(&overlap_mo);
        let closed_ao = self.ao_sandwich(&closed)?;
        let closed_kernel_mo = self.mo_project(&kernel(&closed_ao)?)?;

        // --- the right-hand side, projected onto the constraint surface -----
        let rhs = self.right_hand_side(&fock_mo, &overlap_mo, &closed_kernel_mo);
        let mut b = rhs.scaled(-1.0);
        self.project(&mut b);

        // --- PCG on Π(Θ⁻¹ + K̃)Π -------------------------------------------
        let mut x = Matrix::zeros(norb, norb);
        let mut r = b.clone();
        let mut z = self.precondition(&r);
        self.project(&mut z);
        let mut p = z.clone();
        let mut rz_old = self.inner(&r, &z);
        let reference = {
            let zb = self.precondition(&b);
            self.inner(&b, &zb)
        };
        // A zero right-hand side has the zero solution; returning it here also
        // keeps the gapped case (empty diagonal set, tiny `Θ`) from dividing
        // by a reference that is legitimately zero.
        let mut warnings: Vec<String> = Vec::new();
        let mut iterations = 0usize;
        let mut residual = 0.0f64;
        let mut converged = true;
        if !(reference > 0.0) {
            if !reference.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "metallic CPHF ({perturbation}): non-finite right-hand side norm {reference}"
                )));
            }
        } else {
            converged = false;
            for iteration in 0..config.max_iterations {
                iterations = iteration + 1;
                let mut ap = self.apply(&p, kernel)?;
                self.project(&mut ap);
                let curvature = self.inner(&p, &ap);
                if !(curvature > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "metallic CPHF ({perturbation}): the operator Θ⁻¹ + K̃ is not positive \
                         definite (⟨p, Ap⟩ = {curvature:.6e}). Theory (17.11) bounds its \
                         spectrum below by 4kT/f_max > 0, so this is a broken kernel or a \
                         filling that is not the SCF's, not a tolerance"
                    )));
                }
                let alpha = rz_old / curvature;
                for m in 0..norb {
                    for n in 0..norb {
                        if !self.owns(m, n) {
                            continue;
                        }
                        x[(m, n)] += alpha * p[(m, n)];
                        r[(m, n)] -= alpha * ap[(m, n)];
                    }
                }
                z = self.precondition(&r);
                self.project(&mut z);
                let rz_new = self.inner(&r, &z);
                if !rz_new.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "metallic CPHF ({perturbation}): non-finite residual at iteration \
                         {iterations}"
                    )));
                }
                // The PRECONDITIONED residual is the convergence measure: the
                // diagonal unknowns of a smeared state span nine orders of
                // compliance, and the plain residual on a stiff slot is `1/Θ`
                // times the solution error it stands for (theory §17.5).
                residual = (rz_new / reference).abs().sqrt();
                if !(residual <= config.divergence_factor) {
                    return Err(GxtbError::InvalidInput(format!(
                        "metallic CPHF ({perturbation}): diverged to a relative residual of \
                         {residual:.3e} at iteration {iterations}"
                    )));
                }
                if residual <= config.tolerance {
                    converged = true;
                    break;
                }
                let beta = rz_new / rz_old;
                for m in 0..norb {
                    for n in 0..norb {
                        if !self.owns(m, n) {
                            continue;
                        }
                        p[(m, n)] = z[(m, n)] + beta * p[(m, n)];
                    }
                }
                rz_old = rz_new;
            }
            if !converged {
                if residual <= config.accept_residual {
                    converged = true;
                    warnings.push(format!(
                        "{WARNING_PREFIX} the metallic response for {perturbation} stopped at a \
                         relative residual of {residual:.3e} after {iterations} iterations, \
                         above the {:.0e} tolerance but within the {:.0e} acceptance bound",
                        config.tolerance, config.accept_residual
                    ));
                } else {
                    warnings.push(format!(
                        "{WARNING_PREFIX} the metallic response for {perturbation} did NOT \
                         converge: relative residual {residual:.3e} after {iterations} \
                         iterations, against a tolerance of {:.0e}. Every second derivative \
                         built from it inherits that verdict",
                        config.tolerance
                    ));
                }
            }
        }

        // --- δμ: the multiplier of the constraint (17.15) --------------------
        let residual_image = {
            let mut image = self.apply(&x, kernel)?;
            for m in 0..norb {
                for n in 0..norb {
                    if !self.owns(m, n) {
                        continue;
                    }
                    image[(m, n)] += rhs[(m, n)];
                }
            }
            image
        };
        let delta_mu = self.diagonal_mean(&residual_image);
        let fermi_dos: f64 = self
            .partial
            .iter()
            .map(|&n| self.smearing.diagonal_ratio(self.energies[n]))
            .sum();
        // Below the floor the state has no Fermi surface, `δμ` is undetermined
        // and unused, and the convention is `δμ := 0` (theory §17.4).
        let delta_mu = if fermi_dos > FERMI_DOS_FLOOR {
            delta_mu
        } else {
            0.0
        };

        // --- the FULL first-order density (17.17) ----------------------------
        let mut band_density = closed.clone();
        let solved = self.embed(&x);
        for m in 0..norb {
            for n in 0..norb {
                band_density[(m, n)] += solved[(m, n)];
            }
        }
        let density = self.ao_sandwich(&band_density)?;
        // The FULL first-order Fock: the frozen derivative plus the kernel on
        // the WHOLE first-order density. `W` needs this one, not the frozen
        // Fock — the closed block of (17.18) carries the multiplier of the
        // converged first-order problem.
        let mut fock_full = fock_mo.clone();
        fock_full.add_assign(&self.mo_project(&kernel(&density)?)?)?;

        // --- δf and its diagnostics -----------------------------------------
        let mut delta_f = vec![0.0f64; norb];
        let mut max_delta_f = 0.0f64;
        let mut electron_defect = 0.0f64;
        for &n in &self.partial {
            delta_f[n] = x[(n, n)];
            max_delta_f = max_delta_f.max(delta_f[n].abs());
            electron_defect += delta_f[n];
        }

        // --- W^b (17.18) -----------------------------------------------------
        let energy_weighted = self.energy_weighted_band(&overlap_mo, &fock_full, &x);
        let energy_weighted = self.ao_sandwich(&energy_weighted)?;

        Ok(MolecularSmearedResponse {
            density,
            energy_weighted,
            delta_f,
            occupation: MolecularOccupationDiagnostics {
                delta_mu,
                fermi_dos,
                max_delta_f,
                electron_defect,
                diagonal_unknowns: self.partial.len(),
            },
            converged,
            residual,
            iterations,
            warnings,
        })
    }

    /// Energy-weighted density in the same finite metric partition:
    ///
    /// ```text
    /// W^b_mn = ε_active δρ_mn + min(f_m,f_n) [F^b_mn − (ε_m+ε_n) S^b_mn].
    /// ```
    ///
    /// The second term carries the whole common occupation, including the
    /// physical diagonal multiplier. No subtraction of inverse differences
    /// of almost equal occupations is required.
    fn energy_weighted_band(
        &self,
        overlap_mo: &Matrix,
        fock_full: &Matrix,
        x: &Matrix,
    ) -> Matrix {
        let norb = self.orbitals();
        let mut band = Matrix::zeros(norb, norb);
        // (a) the closed pairs, in the integer path's three-term order so the
        //     reduction is bitwise.
        for m in 0..norb {
            for n in 0..norb {
                let common = self.occupations[m].min(self.occupations[n]);
                if common == 0.0 {
                    continue;
                }
                let u = -0.5 * overlap_mo[(m, n)];
                let eb = fock_full[(m, n)] + u * self.energies[n] + self.energies[m] * u;
                band[(m, n)] += common * self.energies[n] * u;
                band[(m, n)] += common * self.energies[m] * u;
                band[(m, n)] += common * eb;
            }
        }
        // (b) the solved pairs and (c) the occupation diagonal.
        for m in 0..norb {
            for n in 0..norb {
                if !self.owns(m, n) {
                    continue;
                }
                let chi = self.active_energy(m, n) * x[(m, n)];
                band[(m, n)] += chi;
                if m != n {
                    band[(n, m)] += chi;
                }
            }
        }
        band
    }
}

// ---------------------------------------------------------------------------
// Open shell: one chemical potential PER SPIN (open-shell metallic DFPT)
// ---------------------------------------------------------------------------

/// The open-shell Fermi-smeared reference state: two independent spin
/// channels, each with its OWN chemical potential.
///
/// # Why per-spin `μ`, and not one joint one
///
/// The crate's unrestricted SCF fills the two channels separately —
/// `scf.rs` calls the Fermi filler once per spin with that spin's own
/// electron count, which the multiplicity fixes. `N_α` and `N_β` are
/// therefore each conserved, so there are TWO particle-number constraints and
/// TWO Lagrange multipliers `δμ_α`, `δμ_β`. This is the structure the physics
/// of the reference state dictates; a single shared `δμ` would impose a
/// constraint the SCF does not, and would silently allow spin to flow between
/// the channels at first order.
///
/// (The PERIODIC open-shell case is a different question — there the two
/// channels can share one reservoir — and it is still refused by name in the
/// `k`-stack routes. This type is the molecular one.)
///
/// # What is shared and what is not
///
/// The two channels share the KERNEL and nothing else: `K^σ[δP_α, δP_β]`
/// couples them (spin-free channels on the total response, `W_spin` on the
/// magnetisation, exchange per spin), so the conjugate gradients runs on the
/// PAIR while every per-spin object — the unknown mask, `Θ`, the projector,
/// the closed density — is that channel's own.
#[derive(Clone, Debug)]
pub struct UnrestrictedSmearedState {
    /// The α channel at `f_max = 1`.
    pub alpha: MolecularSmearedState,
    /// The β channel at `f_max = 1`.
    pub beta: MolecularSmearedState,
    /// Which particle numbers the first-order response conserves.
    constraint: ParticleConstraint,
}

/// Which particle numbers a Fermi-smeared unrestricted response conserves,
/// and therefore how many chemical-potential multipliers it carries
/// (design §19.3).
///
/// The two cases are two DIFFERENT physical questions about the same pair of
/// channels, not two approximations of one:
///
/// * [`Self::PerSpin`] — `N_α` and `N_β` each fixed, two multipliers
///   `δμ_α`, `δμ_β`. This is the constraint the crate's unrestricted SCF
///   converges under, so it is the one every geometry derivative of an
///   unrestricted reference uses. A spin-diagonal perturbation proportional
///   to the metric in each channel (a uniform Zeeman field) is absorbed
///   ENTIRELY by the two multipliers here, and its occupation response is
///   exactly zero.
/// * [`Self::Total`] — only `N = N_α + N_β` fixed, ONE multiplier `δμ` shared
///   by both channels, so electrons may flow between the spins at first
///   order. This is the Pauli question (`δf_α = −δf_β` under an infinitesimal
///   Zeeman splitting of a restricted reference). It is only a linear
///   response of a reference that is STATIONARY in the magnetization, i.e.
///   whose two channels share one Fermi level; the constructor that selects it
///   ([`UnrestrictedSmearedState::with_total_particle_constraint`]) asserts
///   that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleConstraint {
    /// `N_α` and `N_β` separately conserved (two multipliers).
    PerSpin,
    /// Only `N_α + N_β` conserved (one shared multiplier).
    Total,
}

/// The per-spin first-order objects one coordinate's open-shell solve makes.
#[derive(Clone, Debug)]
pub struct UnrestrictedSmearedResponse {
    /// `P^{b,α}`, AO basis.
    pub density_alpha: Matrix,
    /// `P^{b,β}`, AO basis.
    pub density_beta: Matrix,
    /// `W^{b,α}`, AO basis.
    pub energy_weighted_alpha: Matrix,
    /// `W^{b,β}`, AO basis.
    pub energy_weighted_beta: Matrix,
    /// `δf^α_n`.
    pub delta_f_alpha: Vec<f64>,
    /// `δf^β_n`.
    pub delta_f_beta: Vec<f64>,
    /// The α channel's occupation diagnostics.
    pub occupation_alpha: MolecularOccupationDiagnostics,
    /// The β channel's occupation diagnostics.
    pub occupation_beta: MolecularOccupationDiagnostics,
    /// Whether the coupled solve converged to `config.tolerance`.
    pub converged: bool,
    /// Relative preconditioned residual at the last iteration.
    pub residual: f64,
    /// Iterations taken.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines, if any.
    pub warnings: Vec<String>,
}

impl UnrestrictedSmearedState {
    /// Match the magnetic SCF's independent exact fillings in both channels.
    pub(crate) fn from_exact_filling(
        alpha: &Matrix, beta: &Matrix, overlap: &Matrix,
        alpha_electrons: usize, beta_electrons: usize, kt: f64,
    ) -> Result<Self> {
        Ok(Self {
            alpha: MolecularSmearedState::from_exact_filling(alpha, overlap, alpha_electrons, 1., kt)?,
            beta: MolecularSmearedState::from_exact_filling(beta, overlap, beta_electrons, 1., kt)?,
            constraint: ParticleConstraint::PerSpin,
        })
    }

    /// Rebuild both channels from the converged spin Focks at the electronic
    /// temperature the SCF ran at.
    ///
    /// # Errors
    /// As [`MolecularSmearedState::from_converged_spin`], per channel.
    pub fn from_converged(
        alpha_fock: &Matrix,
        beta_fock: &Matrix,
        overlap: &Matrix,
        alpha_electrons: usize,
        beta_electrons: usize,
        kt: f64,
    ) -> Result<Self> {
        Ok(Self {
            alpha: MolecularSmearedState::from_converged_spin(
                alpha_fock,
                overlap,
                alpha_electrons,
                kt,
            )?,
            beta: MolecularSmearedState::from_converged_spin(
                beta_fock,
                overlap,
                beta_electrons,
                kt,
            )?,
            constraint: ParticleConstraint::PerSpin,
        })
    }

    /// FALSIFIER SWITCH: drop the occupation channel in BOTH spins.
    ///
    /// As [`MolecularSmearedState::without_occupation_response`], and for the
    /// same reason: the value is the only falsifier, because the structural
    /// identities survive a consistently restricted variational space.
    #[must_use]
    pub fn without_occupation_response(self) -> Self {
        Self {
            alpha: self.alpha.without_occupation_response(),
            beta: self.beta.without_occupation_response(),
            constraint: self.constraint,
        }
    }

    /// Switch to the ONE-multiplier constraint (only `N_α + N_β` conserved) —
    /// the Pauli question of [`ParticleConstraint::Total`].
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the two channels do not share a Fermi
    /// level to `fermi_level_tolerance` (Eh): such a reference is a
    /// constrained minimum at fixed `(N_α, N_β)`, not a stationary point in
    /// the magnetization, so a response in which electrons flow between the
    /// spins is not a linear response OF it. A statement about the reference
    /// state, hence `InvalidInput` (design §15(h2)).
    pub fn with_total_particle_constraint(mut self, fermi_level_tolerance: f64) -> Result<Self> {
        let mu_alpha = self.alpha.smearing.fermi_level();
        let mu_beta = self.beta.smearing.fermi_level();
        let both_empty = mu_alpha == f64::NEG_INFINITY && mu_beta == f64::NEG_INFINITY;
        if !both_empty && !((mu_alpha - mu_beta).abs() <= fermi_level_tolerance) {
            return Err(GxtbError::InvalidInput(format!(
                "a response conserving only N_alpha + N_beta needs a reference whose two spin \
                 channels share ONE Fermi level; this one has mu_alpha = {mu_alpha:.6e} and \
                 mu_beta = {mu_beta:.6e} Eh (|difference| above {fermi_level_tolerance:.1e}). It \
                 was converged at fixed (N_alpha, N_beta) and is not stationary in the \
                 magnetization, so a first-order spin flow is not a linear response of it"
            )));
        }
        self.constraint = ParticleConstraint::Total;
        Ok(self)
    }

    /// The particle constraint this state's responses obey.
    pub fn constraint(&self) -> ParticleConstraint {
        self.constraint
    }

    /// `⟨x, y⟩` over both channels' stored slots.
    fn inner(&self, x: &(Matrix, Matrix), y: &(Matrix, Matrix)) -> f64 {
        self.alpha.inner(&x.0, &y.0) + self.beta.inner(&x.1, &y.1)
    }

    /// The orthogonal projector onto the constraint surface, in place.
    ///
    /// [`ParticleConstraint::PerSpin`]: each channel's own
    /// `Σ_n δρ^σ_nn = 0` (the two calls the solve always made).
    /// [`ParticleConstraint::Total`]: the single `Σ_σ Σ_n δρ^σ_nn = 0` over the
    /// UNION of both channels' diagonal unknowns. Every diagonal slot carries
    /// inner-product weight one in both channels, so subtracting the joint mean
    /// is the orthogonal projector in `⟨,⟩_w`.
    fn project_pair(&self, x: &mut (Matrix, Matrix)) {
        match self.constraint {
            ParticleConstraint::PerSpin => {
                self.alpha.project(&mut x.0);
                self.beta.project(&mut x.1);
            }
            ParticleConstraint::Total => {
                let count = self.alpha.partial.len() + self.beta.partial.len();
                if count == 0 {
                    return;
                }
                let mean = self.joint_diagonal_mean(x);
                for &n in &self.alpha.partial {
                    x.0[(n, n)] -= mean;
                }
                for &n in &self.beta.partial {
                    x.1[(n, n)] -= mean;
                }
            }
        }
    }

    /// `Σ_σ Σ_{n ∈ partial_σ} x^σ_nn / (|partial_α| + |partial_β|)`.
    fn joint_diagonal_mean(&self, x: &(Matrix, Matrix)) -> f64 {
        let count = self.alpha.partial.len() + self.beta.partial.len();
        if count == 0 {
            return 0.0;
        }
        let sum: f64 = self.alpha.partial.iter().map(|&n| x.0[(n, n)]).sum::<f64>()
            + self.beta.partial.iter().map(|&n| x.1[(n, n)]).sum::<f64>();
        sum / count as f64
    }

    /// `Θ ∘ r` per channel, then the constraint projector.
    fn precondition(&self, r: &(Matrix, Matrix)) -> (Matrix, Matrix) {
        let mut out = (self.alpha.precondition(&r.0), self.beta.precondition(&r.1));
        self.project_pair(&mut out);
        out
    }

    /// `(Θ⁻¹ + K̃)` on the pair, with ONE coupled kernel application.
    fn apply(
        &self,
        x: &(Matrix, Matrix),
        kernel: &mut dyn FnMut(&Matrix, &Matrix) -> Result<(Matrix, Matrix)>,
    ) -> Result<(Matrix, Matrix)> {
        let delta_alpha = self.alpha.ao_sandwich(&self.alpha.embed(&x.0))?;
        let delta_beta = self.beta.ao_sandwich(&self.beta.embed(&x.1))?;
        let (image_alpha, image_beta) = kernel(&delta_alpha, &delta_beta)?;
        let alpha = self
            .alpha
            .stiffness_plus_image(&x.0, &self.alpha.mo_project(&image_alpha)?);
        let beta = self
            .beta
            .stiffness_plus_image(&x.1, &self.beta.mo_project(&image_beta)?);
        Ok((alpha, beta))
    }

    /// Solve one coordinate and assemble both channels' `P^b`, `W^b` and `δf`.
    ///
    /// # Convergence reporting (design §2.2)
    /// An unconverged-but-finite solve is RETURNED with `converged = false`
    /// and a warning naming the perturbation; only a non-finite or diverging
    /// one is an error.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &self,
        fock_frozen_alpha: &Matrix,
        fock_frozen_beta: &Matrix,
        overlap_derivative: &Matrix,
        kernel: &mut dyn FnMut(&Matrix, &Matrix) -> Result<(Matrix, Matrix)>,
        perturbation: &str,
        config: &ResponseSolverConfig,
    ) -> Result<UnrestrictedSmearedResponse> {
        config.validate()?;
        let fock_mo_alpha = self.alpha.mo_project(fock_frozen_alpha)?;
        let fock_mo_beta = self.beta.mo_project(fock_frozen_beta)?;
        let overlap_mo_alpha = self.alpha.mo_project(overlap_derivative)?;
        let overlap_mo_beta = self.beta.mo_project(overlap_derivative)?;

        // --- the closed part of both channels and ONE kernel application ----
        let closed_alpha = self.alpha.closed_density(&overlap_mo_alpha);
        let closed_beta = self.beta.closed_density(&overlap_mo_beta);
        let closed_ao_alpha = self.alpha.ao_sandwich(&closed_alpha)?;
        let closed_ao_beta = self.beta.ao_sandwich(&closed_beta)?;
        let (closed_image_alpha, closed_image_beta) = kernel(&closed_ao_alpha, &closed_ao_beta)?;
        let closed_kernel_alpha = self.alpha.mo_project(&closed_image_alpha)?;
        let closed_kernel_beta = self.beta.mo_project(&closed_image_beta)?;

        // --- the right-hand side, projected onto both constraint surfaces ---
        let rhs_alpha =
            self.alpha
                .right_hand_side(&fock_mo_alpha, &overlap_mo_alpha, &closed_kernel_alpha);
        let rhs_beta =
            self.beta
                .right_hand_side(&fock_mo_beta, &overlap_mo_beta, &closed_kernel_beta);
        let mut b = (rhs_alpha.scaled(-1.0), rhs_beta.scaled(-1.0));
        self.project_pair(&mut b);

        // --- PCG on the pair -------------------------------------------------
        let mut x = (
            Matrix::zeros(self.alpha.orbitals(), self.alpha.orbitals()),
            Matrix::zeros(self.beta.orbitals(), self.beta.orbitals()),
        );
        let mut r = b.clone();
        let mut z = self.precondition(&r);
        let mut p = z.clone();
        let mut rz_old = self.inner(&r, &z);
        let reference = {
            let zb = self.precondition(&b);
            self.inner(&b, &zb)
        };
        let mut warnings: Vec<String> = Vec::new();
        let mut iterations = 0usize;
        let mut residual = 0.0f64;
        let mut converged = true;
        if !(reference > 0.0) {
            if !reference.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "open-shell metallic CPHF ({perturbation}): non-finite right-hand side norm \
                     {reference}"
                )));
            }
        } else {
            converged = false;
            for iteration in 0..config.max_iterations {
                iterations = iteration + 1;
                let mut ap = self.apply(&p, kernel)?;
                self.project_pair(&mut ap);
                let curvature = self.inner(&p, &ap);
                if !(curvature > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "open-shell metallic CPHF ({perturbation}): the coupled operator is not \
                         positive definite (⟨p, Ap⟩ = {curvature:.6e}). The per-spin stiffness \
                         Θ⁻¹ is bounded below by 4kT/f_max > 0 (theory (17.11)), so a \
                         non-positive curvature is the spin-coupling kernel or a filling that \
                         is not the SCF's, not a tolerance"
                    )));
                }
                let alpha_step = rz_old / curvature;
                self.alpha.axpy_owned(&mut x.0, alpha_step, &p.0);
                self.beta.axpy_owned(&mut x.1, alpha_step, &p.1);
                self.alpha.axpy_owned(&mut r.0, -alpha_step, &ap.0);
                self.beta.axpy_owned(&mut r.1, -alpha_step, &ap.1);
                z = self.precondition(&r);
                let rz_new = self.inner(&r, &z);
                if !rz_new.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "open-shell metallic CPHF ({perturbation}): non-finite residual at \
                         iteration {iterations}"
                    )));
                }
                residual = (rz_new / reference).abs().sqrt();
                if !(residual <= config.divergence_factor) {
                    return Err(GxtbError::InvalidInput(format!(
                        "open-shell metallic CPHF ({perturbation}): diverged to a relative \
                         residual of {residual:.3e} at iteration {iterations}"
                    )));
                }
                if residual <= config.tolerance {
                    converged = true;
                    break;
                }
                let beta_step = rz_new / rz_old;
                self.alpha.scale_add_owned(&mut p.0, beta_step, &z.0);
                self.beta.scale_add_owned(&mut p.1, beta_step, &z.1);
                rz_old = rz_new;
            }
            if !converged {
                if residual <= config.accept_residual {
                    converged = true;
                    warnings.push(format!(
                        "{WARNING_PREFIX} the open-shell metallic response for {perturbation} \
                         stopped at a relative residual of {residual:.3e} after {iterations} \
                         iterations, above the {:.0e} tolerance but within the {:.0e} \
                         acceptance bound",
                        config.tolerance, config.accept_residual
                    ));
                } else {
                    warnings.push(format!(
                        "{WARNING_PREFIX} the open-shell metallic response for {perturbation} \
                         did NOT converge: relative residual {residual:.3e} after {iterations} \
                         iterations, against a tolerance of {:.0e}. Every second derivative \
                         built from it inherits that verdict",
                        config.tolerance
                    ));
                }
            }
        }

        // --- the multipliers (17.15): one per conserved particle number ----
        let image = self.apply(&x, kernel)?;
        let (delta_mu_alpha, delta_mu_beta) = match self.constraint {
            ParticleConstraint::PerSpin => (
                self.alpha.multiplier(&image.0, &rhs_alpha),
                self.beta.multiplier(&image.1, &rhs_beta),
            ),
            ParticleConstraint::Total => {
                // ONE multiplier: the joint diagonal mean of the residual
                // image over both channels' unknowns, below the joint Fermi-DOS
                // floor the constraint is vacuous (theory §17.4).
                let mut total = image;
                self.alpha.axpy_owned(&mut total.0, 1.0, &rhs_alpha);
                self.beta.axpy_owned(&mut total.1, 1.0, &rhs_beta);
                let shared = if self.alpha.fermi_dos() + self.beta.fermi_dos() > FERMI_DOS_FLOOR {
                    self.joint_diagonal_mean(&total)
                } else {
                    0.0
                };
                (shared, shared)
            }
        };

        // --- the full first-order densities and their kernel image ----------
        let band_alpha = self.alpha.full_band_density(&closed_alpha, &x.0);
        let band_beta = self.beta.full_band_density(&closed_beta, &x.1);
        let density_alpha = self.alpha.ao_sandwich(&band_alpha)?;
        let density_beta = self.beta.ao_sandwich(&band_beta)?;
        let (full_image_alpha, full_image_beta) = kernel(&density_alpha, &density_beta)?;
        let mut fock_full_alpha = fock_mo_alpha.clone();
        fock_full_alpha.add_assign(&self.alpha.mo_project(&full_image_alpha)?)?;
        let mut fock_full_beta = fock_mo_beta.clone();
        fock_full_beta.add_assign(&self.beta.mo_project(&full_image_beta)?)?;

        let (delta_f_alpha, occupation_alpha) =
            self.alpha.occupation_from_solution(&x.0, delta_mu_alpha);
        let (delta_f_beta, occupation_beta) =
            self.beta.occupation_from_solution(&x.1, delta_mu_beta);

        let energy_weighted_alpha = self.alpha.ao_sandwich(&self.alpha.energy_weighted_band(
            &overlap_mo_alpha,
            &fock_full_alpha,
            &x.0,
        ))?;
        let energy_weighted_beta = self.beta.ao_sandwich(&self.beta.energy_weighted_band(
            &overlap_mo_beta,
            &fock_full_beta,
            &x.1,
        ))?;

        Ok(UnrestrictedSmearedResponse {
            density_alpha,
            density_beta,
            energy_weighted_alpha,
            energy_weighted_beta,
            delta_f_alpha,
            delta_f_beta,
            occupation_alpha,
            occupation_beta,
            converged,
            residual,
            iterations,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// The tolerances every finite-difference leg here runs at. A central
    /// difference of the analytic GRADIENT divides an SCF-limited difference
    /// by `2h`, so a default-tolerance SCF would put a floor above the
    /// agreement being tested.
    fn tightened(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
        options
    }

    fn smeared_options(kelvin: f64) -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
        tightened(options)
    }

    /// The analytic Hessian through the production entry.
    fn hessian(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Matrix {
        crate::hessian::analytic_hessian_report(calculator, molecule, options)
            .expect("analytic Hessian")
            .cartesian
    }

    /// The analytic Hessian with the occupation channel switched OFF — the
    /// falsifier of theory §17.6.
    fn hessian_without_occupation_response(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Matrix {
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(molecule, scf.clone())
            .expect("SCF");
        let solver = crate::response::ResponseSolverConfig::default();
        crate::hessian::relaxed_total::relaxed_density_hessian_fd_fr_with_occupation_response(
            calculator,
            molecule,
            &scf,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &solver,
            false,
            None,
        )
        .expect("falsifier Hessian")
        .matrix
    }

    /// `dA/dR` of the converged state, flattened — the PRODUCTION gradient,
    /// which is the derivative of the Mermin free energy and
    /// not of `E` (theory §17.2).
    fn free_energy_gradient(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Vec<f64> {
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let (result, _state) = calculator
            .calculate_with_generated_state(molecule, scf)
            .expect("SCF with analytic gradient");
        result
            .gradient
            .iter()
            .flat_map(|atom| atom.iter().copied())
            .collect()
    }

    /// `molecule` with one coordinate moved, CHARGE, MULTIPLICITY AND CELL
    /// preserved.
    ///
    /// `Molecule::new` drops both the multiplicity and the lattice, and a
    /// displaced OPEN SHELL rebuilt through it is silently computed as a
    /// closed shell. That mistake produced a Richardson-clean finite
    /// difference (ratio 4.0000) disagreeing with the analytic force by 26-44 %
    /// on three separate open-shell fixtures while water passed at 1.2e-11 —
    /// i.e. it looked exactly like a production defect in the open-shell
    /// gradient, and was not one.
    fn displaced(molecule: &Molecule, coordinate: usize, delta: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        let moved = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced geometry");
        match molecule.cell() {
            Some(cell) => moved.with_cell(cell.clone()),
            None => moved,
        }
    }

    /// Row `a` of `d²A/dR²` by a central difference of the analytic gradient.
    fn finite_difference_row(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        h: f64,
    ) -> Vec<f64> {
        let plus = free_energy_gradient(calculator, &displaced(molecule, coordinate, h), options);
        let minus = free_energy_gradient(calculator, &displaced(molecule, coordinate, -h), options);
        plus.iter()
            .zip(minus.iter())
            .map(|(up, down)| (up - down) / (2.0 * h))
            .collect()
    }

    /// **design §3 (metallic DFPT) gate 1**, as the user stated it: a gapped molecule with a
    /// SMALL smearing IS the fixed-occupation result, and the smeared route
    /// must reproduce the integer one there rather than merely come close.
    ///
    /// At 300 K water's frontier gap is `~200 kT`, so every occupation
    /// saturates at double precision, the diagonal-unknown set is EMPTY, and
    /// `Θ_mn = g/Δε` is exactly `±f_max/Δε`. Theory §17.7 makes the two loops
    /// the same problem up to the uniform power-of-two factor `f_max`; the two
    /// ASSEMBLIES still differ in floating point (the metallic branch writes
    /// (17.16) directly, the integer branch the Scheme-A reorganisation), so
    /// what is asserted is agreement at the CG tolerance, not `to_bits`.
    ///
    /// Measured on water: the saturated filling is exact and the
    /// partial set is empty, so the two Hessians agree to ROUND-OFF on a
    /// matrix of scale 0.87 — 5.6e-17 Eh/bohr² on the box this was written on,
    /// 1.2e-16 when a compliance review re-ran it on another. Both are a few
    /// ulp at that scale, and THAT is the claim; neither figure is
    /// reproducible to its digits, because f64 round-off in the
    /// reorganisation depends on libm — the same reason strict bit-parity is
    /// judged in WSL only. The 1e-12 bound is set from f64 rounding on that
    /// scale, not from either measurement.
    #[test]
    fn a_gapped_molecule_at_room_temperature_reproduces_the_integer_hessian() {
        let calculator = calculator();
        let molecule = water();

        // The premise, measured rather than assumed: at 300 K there is nothing
        // for the occupation channel to do.
        let warm = smeared_options(300.0);
        let generated = calculator
            .generate_scf_state(&molecule, warm.clone())
            .expect("smeared SCF");
        let state = &generated.electronic_state;
        let smeared = MolecularSmearedState::from_converged_restricted(
            state.fock.as_ref().expect("Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.electron_count.expect("electron count"),
            warm.resolved_electronic_kt(),
        )
        .expect("smeared reference state");
        assert!(
            smeared.partial().is_empty(),
            "water at 300 K is expected to have NO partially occupied band, and the whole \
             premise of this gate is that there is nothing for δf to do: {:?}",
            smeared.partial()
        );
        for (band, &value) in smeared.occupations().iter().enumerate() {
            assert!(
                value == 0.0 || value == 2.0,
                "band {band} is filled to {value}, which is not saturated at double precision"
            );
        }
        // The reference state is the SCF's own: the same orbitals, the same
        // ascending spectrum, and the smearing model at the temperature the
        // driver filled at (theory §17.9 needs g and Θ to be one function of
        // one Fermi level).
        assert_eq!(
            smeared.coefficients().ncols(),
            smeared.energies().len(),
            "one orbital energy per coefficient column"
        );
        assert!(
            smeared.energies().windows(2).all(|pair| pair[0] <= pair[1]),
            "the reference spectrum must be ascending"
        );
        assert_eq!(
            smeared.smearing().kt(),
            warm.resolved_electronic_kt(),
            "the smearing must carry the temperature the SCF filled at"
        );

        let cold = hessian(
            &calculator,
            &molecule,
            &tightened(GeneratedScfOptions::default()),
        );
        let hot = hessian(&calculator, &molecule, &warm);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for row in 0..cold.nrows() {
            for column in 0..cold.ncols() {
                worst = worst.max((cold[(row, column)] - hot[(row, column)]).abs());
                scale = scale.max(cold[(row, column)].abs());
            }
        }
        eprintln!(
            "metallic DFPT gate 1: |H(300 K) − H(integer)| = {worst:.3e} Eh/bohr² on a matrix of scale \
             {scale:.3e}"
        );
        assert!(
            scale > 1.0e-2,
            "the Hessian is {scale:.3e} Eh/bohr² — too small for this comparison to say anything"
        );
        assert!(
            worst < 1.0e-12,
            "the smeared route does not reproduce the integer Hessian on a gapped molecule at \
             300 K (worst {worst:.3e} Eh/bohr²): with a saturated filling the two solve the \
             same problem (theory §17.7)"
        );
    }

    /// **The falsifiable gate (theory §17.6, design §3 (metallic DFPT) gate 6)**: on a
    /// filling with genuinely fractional occupations the analytic Hessian must
    /// reproduce a finite difference of the analytic FORCE — which is
    /// `−dA/dR`, so the comparison is a statement about `d²A/dR²` and about
    /// nothing else — and it must MISS that finite difference when the
    /// occupation channel is switched off.
    ///
    /// The falsifier half is the load-bearing one. Every structural identity
    /// survives the omission: dropping `δf` restricts the variational space
    /// consistently, and a restricted variational minimum still has a
    /// symmetric second derivative (theory §17.6, corrected). So
    /// symmetry and the acoustic sum rule cannot see the missing channel, and
    /// only the VALUE can.
    ///
    /// Water at 20000 K is a numerical fixture, not a physical claim: what is
    /// being tested is the identity `H = d(dA/dR)/dR`, which holds whatever
    /// the temperature means chemically. `kt = 6.3e-2 Eh` puts the frontier
    /// pair at `y ≈ 3`, giving occupations well inside `(0, f_max)`.
    ///
    /// Measured: six partially occupied bands, the outermost at
    /// `f = 4.3e-3` and `1.4e-3`; row 3 agrees with the finite difference to
    /// `2.17e-6 Eh/bohr²` on a row of scale `0.445`, and MISSES it by
    /// `1.00e-2` — 4600x worse — once the occupation channel is switched off.
    #[test]
    fn the_smeared_hessian_is_the_second_derivative_of_the_free_energy() {
        let calculator = calculator();
        let molecule = water();
        let options = smeared_options(20000.0);

        // NON-VACUITY: the fixture has to be genuinely fractional, or the
        // falsifier below would have nothing to remove.
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("smeared SCF");
        let state = &generated.electronic_state;
        let smeared = MolecularSmearedState::from_converged_restricted(
            state.fock.as_ref().expect("Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.electron_count.expect("electron count"),
            options.resolved_electronic_kt(),
        )
        .expect("smeared reference state");
        eprintln!(
            "metallic DFPT gate 6: {} partially occupied bands, occupations {:?}",
            smeared.partial().len(),
            smeared
                .partial()
                .iter()
                .map(|&band| smeared.occupations()[band])
                .collect::<Vec<_>>()
        );
        assert!(
            smeared.partial().len() >= 2,
            "the fixture has {} partially occupied bands; with fewer than two there is no \
             occupation channel to test",
            smeared.partial().len()
        );

        let analytic = hessian(&calculator, &molecule, &options);
        let restricted = hessian_without_occupation_response(&calculator, &molecule, &options);

        // One row is enough and costs four SCFs; the coordinate is the first
        // hydrogen's x, the stiffest direction of this fixture.
        let coordinate = 3usize;
        let step = 2.0e-3;
        let reference = finite_difference_row(&calculator, &molecule, &options, coordinate, step);

        let mut with_worst = 0.0f64;
        let mut without_worst = 0.0f64;
        let mut row_scale = 0.0f64;
        for (column, &want) in reference.iter().enumerate() {
            with_worst = with_worst.max((analytic[(coordinate, column)] - want).abs());
            without_worst = without_worst.max((restricted[(coordinate, column)] - want).abs());
            row_scale = row_scale.max(want.abs());
        }
        eprintln!(
            "metallic DFPT gate 6: row {coordinate} vs d(dA/dR)/dR — with δf {with_worst:.3e}, without \
             δf {without_worst:.3e}, row scale {row_scale:.3e} Eh/bohr²"
        );

        assert!(
            row_scale > 1.0e-2,
            "the finite-difference row is {row_scale:.3e} Eh/bohr² — too small to test against"
        );
        // The FD truncation at h = 2e-3 and the analytic-gradient floor
        // divided by 2h both sit in the 1e-6 DECADE on a row of this scale --
        // `(h²/6)·∂⁴A ≈ 6.7e-7·∂⁴A` and `~2.5e-7` respectively -- which is
        // also where the measurement sits (2.17e-6). An earlier version of
        // this comment said "the 1e-5 decade", one decade off from both the
        // derivation and the measurement; the SENTENCE was wrong, not the
        // bound. The bound stays two decades above the floor so a platform's
        // libm difference across the four displaced SCFs cannot turn a correct
        // Hessian red, and it is still 100x inside the falsifier's 1.00e-2
        // miss below -- which is what makes the pair a discrimination rather
        // than a coincidence. Tightening to 1e-5 to match the old sentence
        // would leave 4.6x on an FD across four SCFs, thinner than this
        // project's usual.
        assert!(
            with_worst < 1.0e-4,
            "the smeared analytic Hessian is not the second derivative of the free energy: \
             worst {with_worst:.3e} Eh/bohr² against a finite difference of the analytic \
             −dA/dR"
        );
        // THE FALSIFIER. If this does not fire, the fixture is not metallic
        // enough for the number above to prove anything.
        assert!(
            without_worst > 20.0 * with_worst,
            "switching the occupation response OFF changed the Hessian by less than the gate's \
             own agreement (without {without_worst:.3e} vs with {with_worst:.3e} Eh/bohr²): \
             either the fixture carries no occupation channel, or the channel is not reaching \
             the assembly, and in both cases the gate above is vacuous"
        );
    }

    /// The `δN = 0` constraint is imposed by a projector, so `Σ_n δf_n = 0` is
    /// a MEASUREMENT of what the solve did — and `δμ` is the multiplier of
    /// exactly that constraint, so it must be finite and the response must be
    /// non-zero on a fixture that has a Fermi surface at all.
    #[test]
    fn the_occupation_response_conserves_the_electron_count_and_shifts_the_fermi_level() {
        let calculator = calculator();
        let molecule = water();
        let options = smeared_options(20000.0);
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("smeared SCF");
        let state = &generated.electronic_state;
        let smeared = MolecularSmearedState::from_converged_restricted(
            state.fock.as_ref().expect("Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.electron_count.expect("electron count"),
            options.resolved_electronic_kt(),
        )
        .expect("smeared reference state");

        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let fock_geometry = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &calculator,
            &molecule,
            &scf,
            &generated,
            &density,
        )
        .expect("F_R columns");
        let state = &generated.electronic_state;
        let overlap_derivatives = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let options_for_kernel = scf.clone();
        let mut kernel = |dp: &Matrix| {
            crate::hessian::cpscf::cpscf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options_for_kernel,
                dp,
            )
        };
        let response = smeared
            .solve(
                &fock_geometry[3],
                &overlap_derivatives[3],
                &mut kernel,
                "dR(1,x)",
                &crate::response::ResponseSolverConfig::default(),
            )
            .expect("metallic solve");

        eprintln!(
            "metallic DFPT gate 3: δμ = {:.6e} Eh, D_F = {:.6e} 1/Eh, max|δf| = {:.6e}, Σδf = {:.3e}",
            response.occupation.delta_mu,
            response.occupation.fermi_dos,
            response.occupation.max_delta_f,
            response.occupation.electron_defect
        );
        assert!(
            response.converged,
            "the metallic solve did not converge: {:?}",
            response.warnings
        );
        assert!(
            response.occupation.max_delta_f > 1.0e-6,
            "the occupation response is {:.3e} — the constraint below would be satisfied by \
             δf ≡ 0",
            response.occupation.max_delta_f
        );
        assert!(
            response.occupation.electron_defect.abs() < 1.0e-10 * response.occupation.max_delta_f,
            "the occupation response does not conserve the electron count: Σ_n δf_n = {:.3e} \
             against max |δf| = {:.3e}",
            response.occupation.electron_defect,
            response.occupation.max_delta_f
        );
        assert!(
            response.occupation.delta_mu.is_finite() && response.occupation.fermi_dos > 0.0,
            "a fixture with partially occupied bands must have a positive smeared density of \
             states and a determined δμ"
        );
        // The per-band vector and the summary must be the same object: the
        // diagnostics are what a caller reads, the vector is what the `W`
        // assembly contracts through `δf_n ε_n`, and a mismatch would make the
        // reported occupation response a decoration rather than the thing that
        // entered the Hessian.
        let worst = response
            .delta_f
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert_eq!(
            worst, response.occupation.max_delta_f,
            "the reported max |δf| is not the maximum of the δf the assembly used"
        );
        for (band, value) in response.delta_f.iter().enumerate() {
            if smeared.partial().binary_search(&band).is_err() {
                assert_eq!(
                    *value, 0.0,
                    "band {band} carries no diagonal unknown, so its δf must be exactly zero"
                );
            }
        }
    }

    /// Three lithium atoms on a line, doublet — the fixture
    /// `tests/metallic_gradient.rs` already validates the OPEN-SHELL
    /// `−dA/dR` force on at `kT > 0`, so a finite difference of that force is
    /// a reference this gate may lean on.
    ///
    /// Two earlier fixtures were abandoned ON EVIDENCE, and the reason is
    /// worth keeping: OH and a distorted CH₃ both produced a
    /// Richardson-CLEAN finite difference (ratio 4.0000) that disagreed with
    /// the analytic force by 26–36 % at INTEGER filling, while water agreed to
    /// `1.2e-11`. A smooth finite difference on a different SCF solution than
    /// the reference geometry converged to is smooth, passes every step-size
    /// check, and is still not a derivative of the same function. Richardson
    /// arbitration does not detect a branch switch; only a fixture with one
    /// solution does.
    fn lithium_trimer_doublet() -> Molecule {
        let atoms = [0.0, 5.0, 10.0]
            .into_iter()
            .map(|x| crate::molecule::Atom {
                atomic_number: 3,
                position: [x, 0.0, 0.0],
            })
            .collect();
        Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("Li3 doublet")
    }

    /// The open-shell analytic Hessian with the occupation channel switched
    /// OFF — the open-shell metallic DFPT falsifier seam.
    fn unrestricted_hessian_without_occupation_response(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Matrix {
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(molecule, scf.clone())
            .expect("SCF");
        let solver = crate::response::ResponseSolverConfig::default();
        crate::hessian::relaxed_total::
            relaxed_density_hessian_fd_fr_unrestricted_with_occupation_response(
                calculator,
                molecule,
                &scf,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &solver,
                false,
            )
            .expect("open-shell falsifier Hessian")
            .matrix
    }

    /// **The open-shell falsifiable gate (theory §17.6, open-shell metallic DFPT).**
    ///
    /// Same statement as the closed-shell one — the analytic Hessian must be a
    /// finite difference of the analytic force, which is `−dA/dR` — with the
    /// piece that is specific to an open shell: TWO chemical potentials, one
    /// per separately conserved channel. A shared `δμ` would let spin flow
    /// between the channels at first order, and the per-spin electron-count
    /// measurement below is what would catch it.
    ///
    /// The falsifier half carries the weight, for the same reason as in the
    /// restricted case: dropping `δf` restricts the variational space
    /// consistently, so symmetry and the sum rules survive and only the VALUE
    /// can tell.
    ///
    /// Measured on Li₃ at 3000 K: 10 partial α bands and 8 β,
    /// `μ_α = −8.11e-2` against `μ_β = −1.16e-1 Eh`; row 6 agrees with the
    /// finite difference to `3.49e-8 Eh/bohr²` on a row of scale `3.06e-3`,
    /// and misses it by `1.27e-4` — 3600x worse — with the occupation channel
    /// switched off.
    #[test]
    fn the_open_shell_smeared_hessian_is_the_second_derivative_of_the_free_energy() {
        let calculator = calculator();
        let molecule = lithium_trimer_doublet();
        // 3000 K puts kT at 9.5e-3 Eh, the decade `tests/metallic_gradient.rs`
        // validated the open-shell −dA/dR force at on this fixture.
        let options = smeared_options(3000.0);

        // NON-VACUITY: both channels have to be genuinely fractional.
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("smeared UHF SCF");
        let state = &generated.electronic_state;
        let smeared = UnrestrictedSmearedState::from_converged(
            state.alpha_fock.as_ref().expect("alpha Fock"),
            state.beta_fock.as_ref().expect("beta Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.alpha_electron_count.expect("alpha electron count"),
            state.beta_electron_count.expect("beta electron count"),
            options.resolved_electronic_kt(),
        )
        .expect("open-shell smeared reference state");
        eprintln!(
            "open-shell metallic DFPT: partial bands alpha {} / beta {}, mu_alpha {:.6e} Eh, mu_beta {:.6e} Eh",
            smeared.alpha.partial().len(),
            smeared.beta.partial().len(),
            smeared.alpha.smearing().fermi_level(),
            smeared.beta.smearing().fermi_level()
        );
        assert!(
            !smeared.alpha.partial().is_empty() && !smeared.beta.partial().is_empty(),
            "both channels must carry partially occupied bands, or the per-spin constraint \
             structure is not being exercised"
        );
        // The two Fermi levels are the reference state's own and are in
        // general DIFFERENT; asserting that they are is what distinguishes
        // this from a shared-reservoir implementation.
        assert!(
            (smeared.alpha.smearing().fermi_level() - smeared.beta.smearing().fermi_level()).abs()
                > 1.0e-6,
            "the two channels came out with the same Fermi level, so this fixture cannot tell a \
             per-spin mu from a shared one"
        );

        let analytic = hessian(&calculator, &molecule, &options);
        let restricted =
            unrestricted_hessian_without_occupation_response(&calculator, &molecule, &options);

        // Atom 2 along the chain axis: these chains are effectively
        // one-dimensional, so a transverse coordinate would difference a force
        // that vanishes by symmetry and assert nothing.
        let coordinate = 6usize;
        let step = 2.0e-3;
        let reference = finite_difference_row(&calculator, &molecule, &options, coordinate, step);

        let mut with_worst = 0.0f64;
        let mut without_worst = 0.0f64;
        let mut row_scale = 0.0f64;
        for (column, &want) in reference.iter().enumerate() {
            with_worst = with_worst.max((analytic[(coordinate, column)] - want).abs());
            without_worst = without_worst.max((restricted[(coordinate, column)] - want).abs());
            row_scale = row_scale.max(want.abs());
        }
        eprintln!(
            "open-shell metallic DFPT: row {coordinate} vs d(dA/dR)/dR — with df {with_worst:.3e}, without df \
             {without_worst:.3e}, row scale {row_scale:.3e} Eh/bohr^2"
        );
        // The Li chain is SOFT, so its row sits two decades below water's; the
        // floor is set from that rather than carried over from the restricted
        // gate.
        assert!(
            row_scale > 1.0e-4,
            "the finite-difference row is {row_scale:.3e} Eh/bohr² — too small to test against"
        );
        assert!(
            with_worst < 1.0e-6,
            "the open-shell smeared analytic Hessian is not the second derivative of the free \
             energy: worst {with_worst:.3e} Eh/bohr² against a finite difference of the \
             analytic −dA/dR"
        );
        assert!(
            without_worst > 20.0 * with_worst,
            "switching the occupation response OFF changed the open-shell Hessian by less than \
             the gate's own agreement (without {without_worst:.3e} vs with {with_worst:.3e} \
             Eh/bohr²), so the gate above is vacuous"
        );
    }

    /// DIAGNOSTIC (not a contract): is the OPEN-SHELL analytic Hessian a
    /// finite difference of the analytic gradient at INTEGER filling?
    ///
    /// Run explicitly. This exists to separate a defect in the metallic
    /// occupation channel from a pre-existing open-shell inconsistency: if
    /// this fails, the smeared comparison cannot be read as a statement about
    /// `δf` at all.
    #[test]
    #[ignore = "diagnostic: open-shell Hessian vs gradient FD at integer filling"]
    fn diagnostic_open_shell_integer_hessian_against_the_gradient() {
        let calculator = calculator();
        let molecule = lithium_trimer_doublet();
        let options = tightened(GeneratedScfOptions::default());
        let analytic = hessian(&calculator, &molecule, &options);
        for coordinate in [2usize, 5usize] {
            let reference =
                finite_difference_row(&calculator, &molecule, &options, coordinate, 2.0e-3);
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for (column, &want) in reference.iter().enumerate() {
                worst = worst.max((analytic[(coordinate, column)] - want).abs());
                scale = scale.max(want.abs());
            }
            eprintln!(
                "DIAG UHF integer: row {coordinate} worst {worst:.3e}, scale {scale:.3e} \
                 Eh/bohr^2 (relative {:.3e})",
                worst / scale.max(f64::MIN_POSITIVE)
            );
        }
    }

    /// DIAGNOSTIC (not a contract): is the finite difference of the analytic
    /// OPEN-SHELL force in its asymptotic regime at a smeared filling?
    ///
    /// A central difference is only a valid reference where successive
    /// step-halved differences fall by ~4 (design §15(b)). At a smeared open
    /// shell the two displaced SCFs can land on different symmetry-broken
    /// branches — the failure mode already recorded for the hyperpolarizability
    /// on NO(²Π) — and then the "reference" measures the branch switch.
    #[test]
    #[ignore = "diagnostic: Richardson regime of the open-shell smeared gradient FD"]
    fn diagnostic_open_shell_smeared_gradient_fd_regime() {
        let calculator = calculator();
        let molecule = lithium_trimer_doublet();
        for kelvin in [3000.0, 10000.0, 20000.0] {
            let options = smeared_options(kelvin);
            let analytic = hessian(&calculator, &molecule, &options);
            let coordinate = 5usize;
            let rows: Vec<Vec<f64>> = [4.0e-3, 2.0e-3, 1.0e-3]
                .into_iter()
                .map(|h| finite_difference_row(&calculator, &molecule, &options, coordinate, h))
                .collect();
            let mut worst_ratio_gap = 0.0f64;
            let mut worst_deviation = 0.0f64;
            let mut scale = 0.0f64;
            for column in 0..rows[0].len() {
                let (coarse, medium, fine) = (rows[0][column], rows[1][column], rows[2][column]);
                let denominator = medium - fine;
                if denominator.abs() > 1.0e-9 {
                    let ratio = (coarse - medium) / denominator;
                    worst_ratio_gap = worst_ratio_gap.max((ratio - 4.0).abs());
                }
                let extrapolant = fine + (fine - medium) / 3.0;
                worst_deviation =
                    worst_deviation.max((analytic[(coordinate, column)] - extrapolant).abs());
                scale = scale.max(extrapolant.abs());
            }
            eprintln!(
                "DIAG UHF {kelvin:>6} K: worst |ratio - 4| = {worst_ratio_gap:.3}, analytic vs \
                 Richardson {worst_deviation:.3e} on scale {scale:.3e} (relative {:.3e})",
                worst_deviation / scale.max(f64::MIN_POSITIVE)
            );
        }
    }

    /// DIAGNOSTIC (not a contract): does the OPEN-SHELL metallic branch reduce
    /// to the integer one as `kT → 0`?
    ///
    /// At a temperature where every occupation saturates at double precision
    /// the two routes solve the same problem (theory §17.7), so a difference
    /// here is a defect in the metallic assembly and not physics.
    #[test]
    #[ignore = "diagnostic: open-shell metallic branch against the integer one at tiny kT"]
    fn diagnostic_open_shell_metallic_reduces_to_the_integer_route() {
        let calculator = calculator();
        let molecule = lithium_trimer_doublet();
        let cold = hessian(
            &calculator,
            &molecule,
            &tightened(GeneratedScfOptions::default()),
        );
        for kelvin in [1.0, 10.0, 100.0] {
            let options = smeared_options(kelvin);
            let generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("smeared UHF SCF");
            let state = &generated.electronic_state;
            let smeared = UnrestrictedSmearedState::from_converged(
                state.alpha_fock.as_ref().expect("alpha Fock"),
                state.beta_fock.as_ref().expect("beta Fock"),
                state.overlap.as_ref().expect("overlap"),
                state.alpha_electron_count.expect("alpha count"),
                state.beta_electron_count.expect("beta count"),
                options.resolved_electronic_kt(),
            )
            .expect("reference state");
            let hot = hessian(&calculator, &molecule, &options);
            let (worst, scale) = {
                let mut w = 0.0f64;
                let mut s = 0.0f64;
                for i in 0..cold.nrows() {
                    for j in 0..cold.ncols() {
                        w = w.max((cold[(i, j)] - hot[(i, j)]).abs());
                        s = s.max(cold[(i, j)].abs());
                    }
                }
                (w, s)
            };
            eprintln!(
                "DIAG UHF {kelvin:>5} K: partial alpha {} beta {}, |H_metallic − H_integer| = \
                 {worst:.3e} on scale {scale:.3e}",
                smeared.alpha.partial().len(),
                smeared.beta.partial().len()
            );
        }
    }

    /// DIAGNOSTIC (not a contract): is the OPEN-SHELL analytic force
    /// `−dA/dR` at a smeared filling, or is it `−dE/dR`?
    ///
    /// The Hessian this module builds is `d²A/dR²`, so a comparison against a
    /// finite difference of the FORCE only means what it says if the force is
    /// the derivative of the same functional. This probe differences `A` and
    /// `E` themselves and reports which one the analytic force reproduces.
    #[test]
    #[ignore = "diagnostic: which functional the open-shell smeared force differentiates"]
    fn diagnostic_open_shell_force_functional() {
        let calculator = calculator();
        for (label, molecule, coordinate) in [
            ("water   ", water(), 3usize),
            ("Li3     ", lithium_trimer_doublet(), 6usize),
        ] {
            for kelvin in [0.0, 300.0, 3000.0] {
                let options = if kelvin == 0.0 {
                    tightened(GeneratedScfOptions::default())
                } else {
                    smeared_options(kelvin)
                };
                let mut scf = options.clone();
                scf.include_derivative_buffers = true;
                let energies = |shift: f64| -> (f64, f64) {
                    let displaced = displaced(&molecule, coordinate, shift);
                    let (result, _state) = calculator
                        .calculate_with_generated_state(&displaced, scf.clone())
                        .expect("SCF");
                    (result.energy.free_energy(), result.energy.total())
                };
                let derivative = |h: f64| -> (f64, f64) {
                    let (a_plus, e_plus) = energies(h);
                    let (a_minus, e_minus) = energies(-h);
                    (
                        (a_plus - a_minus) / (2.0 * h),
                        (e_plus - e_minus) / (2.0 * h),
                    )
                };
                let (coarse, _) = derivative(4.0e-3);
                let (medium, _) = derivative(2.0e-3);
                let (fine, fine_e) = derivative(1.0e-3);
                let ratio = (coarse - medium) / (medium - fine);
                let fd_free = fine + (fine - medium) / 3.0;
                let fd_energy = fine_e;
                eprintln!("DIAG {label} {kelvin:>6} K: Richardson ratio {ratio:.4}");
                let mut probe = options.clone();
                probe.include_derivative_buffers = true;
                let (here, state) = calculator
                    .calculate_with_generated_state(&molecule, probe)
                    .expect("SCF");
                eprintln!(
                    "DIAG {label} {kelvin:>6} K: E = {:.12e}, A = {:.12e}, S_el = {:.6e}, kt on \n\
                 state = {:?}",
                    here.energy.total(),
                    here.energy.free_energy(),
                    here.energy.electronic_entropy,
                    state.electronic_state.electronic_kt
                );
                let analytic = free_energy_gradient(&calculator, &molecule, &options)[coordinate];
                eprintln!(
                    "DIAG {label} {kelvin:>6} K: analytic {analytic:.9e}, dA/dR {fd_free:.9e} \
                 (gap {:.3e}), dE/dR {fd_energy:.9e} (gap {:.3e})",
                    (analytic - fd_free).abs(),
                    (analytic - fd_energy).abs()
                );
            }
        }
    }
}
