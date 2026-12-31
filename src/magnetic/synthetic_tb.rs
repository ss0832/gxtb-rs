// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §8.4–§8.6 **§8.6 step 1**: the non-interacting (`K = 0`), Peierls,
//! ORTHOGONAL tight-binding certificate — the synthetic evaluator and the
//! Hofstadter/Harper reference (theory §16.4).
//!
//! # Why this module exists at all
//!
//! design §8.4 states the obstruction plainly: a real-orbital g-xTB state has
//! `M ≡ 0` by time reversal, so **no g-xTB fixture can test the modern-theory
//! orbital-magnetization evaluator** — it would pass with the body deleted.
//! §8.6 therefore stages the whole PBC magnetism programme behind a go/no-go
//! whose first rung (`8.1`) is a SYNTHETIC input `(H(T), S(T), X(T), occ, μ)`:
//! non-interacting (`K = 0`), orthogonal, point orbitals, Peierls phases. That
//! rung touches **no g-xTB physics and no production path**; it is a
//! verification instrument for the covariant `d/dk` machinery, and it is the
//! certificate design §8.6 demands before any k-space assembly ships.
//!
//! Theory §16.4 explains why the point-orbital restriction is the *point*
//! rather than a simplification: with `S(T) = δ_{T0}·1` and
//! `X(T) = δ_{T0}·diag(τ)` the CONV-POS identity `∂_kS = i(X† − X)` holds
//! trivially, `r̂ = S⁻¹X = X` exactly, and the Peierls representation of the
//! position operator is EXACT. §8.6 step 1 therefore isolates the covariant
//! machinery from the projected-position risk (theory OPEN 16.5(a)) that
//! dominates §8.6 step 2–8.3.
//!
//! # What landed here, and what did not
//!
//! | piece | state |
//! |---|---|
//! | the Peierls lattice → `(H(T), S(T), X(T))` builder, shared by both routes | [`PeierlsLattice`] |
//! | the modern-theory orbital magnetization `M` on a synthetic input | [`orbital_magnetization_tb`] |
//! | the lattice (Fukui–Hatsugai–Suzuki) Chern number, INDEPENDENT of `M` | [`chern_number_tb`] |
//! | the isolated-cluster closed form `V·M = m` | [`cluster_orbital_moment`] |
//! | the exact `E(φ = p/q)` on the `q × 1` magnetic supercell | [`harper_energy`] |
//! | `χ_φ = −∂²E/∂φ²` by a two-level Richardson sweep in `q` (the reference) | [`hofstadter_magnetizability`] |
//! | the covariant **k-space** `χ` and `M` from the exact star-product resolvent (theory (16.3)–(16.6)) | [`star_product_magnetizability`] |
//! | the general GZ-X assembly (16.17)–(16.18): exchange kernel, non-orthogonal metric star terms, projected position | **NOT implemented** (§8.6 step 2 onward) |
//!
//! # §8.6 step 1: CERTIFIED
//!
//! Theory §16.4's comparison is made and passes: the k-space star-product `χ_φ`
//! against the two-level Hofstadter reference agrees to **2.34e-9** relative on
//! the checkerboard with sublattice offset `0.5` and **6.28e-9** at offset `0`
//! (gate `1e-6`; the reference's own uncertainty is 1.5e-7 / 1.3e-7), is
//! `μ`-independent across the gap to 9e-15, and the FALSIFIER — the covariant
//! derivative without its intracell connection `(τ_μ − τ_ν)` — misses by
//! 4.66e-1 while reproducing the offset-0 model bit for bit. The FIRST-order
//! star term independently reproduces the modern-theory `M` of
//! [`orbital_magnetization_tb`] to 1.6e-14 (Haldane, `C = 1`) and 8.1e-14
//! (`C = 0`) and the Streda number `N₁ = C·A/π`.
//!
//! What that certifies is the covariant machinery at `K = 0`, `S = 1`, point
//! orbitals: the star product with the intracell connection, and `𝒟` on the
//! k stack. It certifies NOTHING about §8.6 step 2 — the exchange kernel
//! `K_x[δP(k)]`, which needs a complex real-space density (theory OPEN 16.5(i),
//! design §12 (the primitive-cell Fock)) — nor about the metric star terms of a non-orthogonal basis,
//! the projected position `r̂ = S⁻¹X` (OPEN 16.5(a)), or any g-xTB number
//! (8.3). [`crate::magnetic::periodic::periodic_susceptibility`] therefore
//! keeps its typed refusal: design §8.6 ships a periodic `χ` only at §8.6 step 3.
//!
//! # Units and conventions
//!
//! Atomic units throughout, `c` = [`SPEED_OF_LIGHT_AU`]. `M` is a
//! magnetization (moment per cell volume); a 2D model is embedded with
//! `a₃ = ẑ` so the cell "volume" is the cell AREA and `M` is a moment per
//! area. Bloch fold `M(k) = Σ_T e^{ik·T} M(T)` (CONV-BLOCH, the convention of
//! [`crate::periodic::complex::bloch_matrix`]) in the LATTICE gauge, where
//! `H(k)` is periodic under `k → k + G` and the cell-periodic basis functions
//! satisfy `⟨w_μ|∂_{k_α} w_ν⟩ = −i X^α(k)_{μν}` (design §8.4).

use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, Par, Side, c64};

use crate::error::{GxtbError, Result};
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::periodic::lattice::Lattice;
use crate::response::perturbation::Provenance;

// ---------------------------------------------------------------------------
// Small complex-matrix helpers.
//
// Explicit loops rather than faer's operator overloads, so the accumulation
// order is visible (the rule the rest of the crate's numeric kernels follow)
// and so no product can silently transpose.
// ---------------------------------------------------------------------------

/// `a · b`.
fn mul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let (rows, inner, cols) = (a.nrows(), a.ncols(), b.ncols());
    let mut out = Mat::<c64>::zeros(rows, cols);
    for i in 0..rows {
        for p in 0..inner {
            let left = a[(i, p)];
            for j in 0..cols {
                out[(i, j)] += left * b[(p, j)];
            }
        }
    }
    out
}

/// `aᴴ · b`.
fn adjoint_mul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let (inner, rows, cols) = (a.nrows(), a.ncols(), b.ncols());
    let mut out = Mat::<c64>::zeros(rows, cols);
    for i in 0..rows {
        for p in 0..inner {
            let left = a[(p, i)].conj();
            for j in 0..cols {
                out[(i, j)] += left * b[(p, j)];
            }
        }
    }
    out
}

/// `Tr(a · b)` without forming the product.
fn trace_product(a: &Mat<c64>, b: &Mat<c64>) -> c64 {
    let mut out = c64::new(0.0, 0.0);
    for i in 0..a.nrows() {
        for p in 0..a.ncols() {
            out += a[(i, p)] * b[(p, i)];
        }
    }
    out
}

/// `Tr(a)`.
fn trace(matrix: &Mat<c64>) -> c64 {
    let mut out = c64::new(0.0, 0.0);
    for index in 0..matrix.nrows().min(matrix.ncols()) {
        out += matrix[(index, index)];
    }
    out
}

/// The `n × n` identity.
fn identity(n: usize) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(n, n);
    for index in 0..n {
        out[(index, index)] = c64::new(1.0, 0.0);
    }
    out
}

/// Solve `S x = b` for a Hermitian positive-definite `S` (Cholesky).
fn solve_hermitian(overlap: &Mat<c64>, rhs: &Mat<c64>) -> Result<Mat<c64>> {
    let llt = overlap.llt(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "the synthetic tight-binding overlap S(k) must be positive definite: {err:?}"
        ))
    })?;
    let lower = llt.L();
    let mut x = rhs.to_owned();
    solve_lower_triangular_in_place(lower.as_ref(), x.as_mut(), Par::Seq);
    solve_upper_triangular_in_place(lower.adjoint(), x.as_mut(), Par::Seq);
    Ok(x)
}

/// `e^{i·angle}`.
fn phase(angle: f64) -> c64 {
    c64::new(angle.cos(), angle.sin())
}

fn modulus(value: c64) -> f64 {
    (value.re * value.re + value.im * value.im).sqrt()
}

// ---------------------------------------------------------------------------
// The Peierls lattice: ONE model description, TWO routes
// ---------------------------------------------------------------------------

/// One orbital in the unit cell: a POINT orbital at `position` with on-site
/// energy `onsite`.
///
/// Point orbitals are what makes §8.6 step 1 exact (theory §16.4): `S(T)`
/// reduces to `δ_{T0}·1` and `X(T)` to `δ_{T0}·diag(τ)`, so the Peierls phase
/// IS the position operator and no projection enters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeierlsSite {
    /// Cartesian position inside the home cell (bohr).
    pub position: [f64; 3],
    /// On-site energy.
    pub onsite: f64,
}

/// One DIRECTED hopping `⟨to, cell 0| H |from, cell T⟩ = amplitude`.
///
/// Only one direction is listed; the Hermitian partner
/// `⟨from, cell 0|H|to, cell −T⟩ = conj(amplitude)` is generated internally,
/// so a lattice cannot become non-Hermitian through a typo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeierlsBond {
    /// Site index of the bra (in the home cell).
    pub to: usize,
    /// Site index of the ket.
    pub from: usize,
    /// Lattice translation of the ket cell, in units of the lattice vectors.
    pub translation: [i64; 3],
    /// Zero-field hopping amplitude.
    pub amplitude: c64,
}

/// A directed hop with both endpoints resolved — the internal form both routes
/// consume.
#[derive(Clone, Copy, Debug)]
struct DirectedHop {
    to: usize,
    from: usize,
    translation: [i64; 3],
    amplitude: c64,
}

/// A tight-binding lattice with point orbitals, described ONCE and consumed by
/// both the k-space evaluator (at `B = 0`) and the magnetic-supercell
/// (Peierls) route.
///
/// Sharing the description is not a convenience: the Hofstadter gate compares
/// two routes, and a gate whose two sides read two hand-written copies of "the
/// same" model measures the copies.
#[derive(Clone, Debug)]
pub struct PeierlsLattice {
    lattice: Lattice,
    sites: Vec<PeierlsSite>,
    bonds: Vec<PeierlsBond>,
}

impl PeierlsLattice {
    /// Validate and build.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for an empty site list, an out-of-range
    /// site index, a non-finite amplitude or position, or an on-site "bond"
    /// (`to == from` at `T = 0`) — that one is an on-site energy, and listing
    /// it as a bond would add it twice through the Hermitian partner.
    pub fn new(lattice: Lattice, sites: Vec<PeierlsSite>, bonds: Vec<PeierlsBond>) -> Result<Self> {
        if sites.is_empty() {
            return Err(GxtbError::InvalidInput(
                "a Peierls lattice needs at least one site".to_string(),
            ));
        }
        for site in &sites {
            if !site.onsite.is_finite() || site.position.iter().any(|v| !v.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "Peierls site positions and on-site energies must be finite".to_string(),
                ));
            }
        }
        for bond in &bonds {
            if bond.to >= sites.len() || bond.from >= sites.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "Peierls bond {} -> {} is out of range for {} sites",
                    bond.from,
                    bond.to,
                    sites.len()
                )));
            }
            if !bond.amplitude.re.is_finite() || !bond.amplitude.im.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "Peierls hopping amplitudes must be finite".to_string(),
                ));
            }
            if bond.to == bond.from && bond.translation == [0, 0, 0] {
                return Err(GxtbError::InvalidInput(
                    "a T = 0 self-bond is an ON-SITE energy: put it in PeierlsSite::onsite, \
                     because listing it as a bond adds it twice (once through its Hermitian \
                     partner)"
                        .to_string(),
                ));
            }
        }
        Ok(Self {
            lattice,
            sites,
            bonds,
        })
    }

    /// The cell.
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }

    /// The sites.
    pub fn sites(&self) -> &[PeierlsSite] {
        &self.sites
    }

    /// The site positions, in the order [`TightBindingModel`] indexes them.
    pub fn site_positions(&self) -> Vec<[f64; 3]> {
        self.sites.iter().map(|site| site.position).collect()
    }

    /// Number of orbitals per primitive cell.
    pub fn site_count(&self) -> usize {
        self.sites.len()
    }

    /// Every hop in BOTH directions (the Hermitian closure of the bond list).
    fn directed_hops(&self) -> Vec<DirectedHop> {
        let mut hops = Vec::with_capacity(2 * self.bonds.len());
        for bond in &self.bonds {
            hops.push(DirectedHop {
                to: bond.to,
                from: bond.from,
                translation: bond.translation,
                amplitude: bond.amplitude,
            });
            hops.push(DirectedHop {
                to: bond.from,
                from: bond.to,
                translation: [
                    -bond.translation[0],
                    -bond.translation[1],
                    -bond.translation[2],
                ],
                amplitude: bond.amplitude.conj(),
            });
        }
        hops
    }

    /// Cartesian displacement of the integer cell translation `cell`.
    fn cell_vector(&self, cell: [i64; 3]) -> [f64; 3] {
        let vectors = self.lattice.vectors();
        let mut out = [0.0; 3];
        for axis in 0..3 {
            for component in 0..3 {
                out[component] += cell[axis] as f64 * vectors[axis][component];
            }
        }
        out
    }

    /// Cartesian position of site `index` displaced by `cell`.
    fn site_position(&self, index: usize, cell: [i64; 3]) -> [f64; 3] {
        let shift = self.cell_vector(cell);
        let base = self.sites[index].position;
        [base[0] + shift[0], base[1] + shift[1], base[2] + shift[2]]
    }

    /// The `B = 0` real-space blocks over INTEGER lattice translations:
    /// `(translations, H(T), S(T))`.
    ///
    /// This is the same family [`Self::zero_field_model`] folds, expressed the
    /// way the magnetic supercell of design §8.8
    /// ([`crate::magnetic::commensurate::MagneticCell`]) consumes it — integer
    /// cells, because the column arithmetic of a `q × 1` magnetic cell is
    /// integer arithmetic and a Cartesian translation would have to be rounded
    /// back. `S(T) = δ_{T0}·1` (point orbitals).
    ///
    /// Sharing ONE lattice description between the `B = 0` evaluator, the
    /// Harper reference and the magnetic supercell is the point: design §8.8
    /// gate 4 compares routes, and a gate whose sides read two hand-written
    /// copies of "the same" model measures the copies.
    pub fn integer_blocks(&self) -> (Vec<[i64; 3]>, Vec<Mat<c64>>, Vec<Mat<c64>>) {
        let n = self.sites.len();
        let hops = self.directed_hops();
        let mut cells: Vec<[i64; 3]> = vec![[0, 0, 0]];
        for hop in &hops {
            if !cells.contains(&hop.translation) {
                cells.push(hop.translation);
            }
        }
        let mut hamiltonian = vec![Mat::<c64>::zeros(n, n); cells.len()];
        let mut overlap = vec![Mat::<c64>::zeros(n, n); cells.len()];
        for index in 0..n {
            overlap[0][(index, index)] = c64::new(1.0, 0.0);
            hamiltonian[0][(index, index)] += c64::new(self.sites[index].onsite, 0.0);
        }
        for hop in &hops {
            let slot = cells
                .iter()
                .position(|cell| *cell == hop.translation)
                .expect("every hop translation was collected above");
            hamiltonian[slot][(hop.to, hop.from)] += hop.amplitude;
        }
        (cells, hamiltonian, overlap)
    }

    /// The `B = 0` synthetic input `(H(T), S(T), X(T))` of design §8.4.
    ///
    /// `S(T) = δ_{T0}·1` and `X^α(T) = δ_{T0}·diag(τ_α)` (point orbitals), so
    /// the CONV-POS identity `∂_kS(k) = i(X(k)ᴴ − X(k))` holds as `0 = 0` —
    /// asserted, not assumed, by
    /// [`TightBindingModel::position_identity_residual`].
    ///
    /// # Errors
    ///
    /// Propagated from [`TightBindingModel::new`].
    pub fn zero_field_model(&self) -> Result<TightBindingModel> {
        let n = self.sites.len();
        let hops = self.directed_hops();
        let mut cells: Vec<[i64; 3]> = vec![[0, 0, 0]];
        for hop in &hops {
            if !cells.contains(&hop.translation) {
                cells.push(hop.translation);
            }
        }
        let zero = || Mat::<c64>::zeros(n, n);
        let mut hamiltonian: Vec<Mat<c64>> = cells.iter().map(|_| zero()).collect();
        let mut overlap: Vec<Mat<c64>> = cells.iter().map(|_| zero()).collect();
        let mut position: Vec<[Mat<c64>; 3]> =
            cells.iter().map(|_| [zero(), zero(), zero()]).collect();
        for (index, site) in self.sites.iter().enumerate() {
            hamiltonian[0][(index, index)] += c64::new(site.onsite, 0.0);
            overlap[0][(index, index)] = c64::new(1.0, 0.0);
            for axis in 0..3 {
                position[0][axis][(index, index)] = c64::new(site.position[axis], 0.0);
            }
        }
        for hop in &hops {
            let slot = cells
                .iter()
                .position(|cell| *cell == hop.translation)
                .expect("every hop translation was collected above");
            hamiltonian[slot][(hop.to, hop.from)] += hop.amplitude;
        }
        let translations: Vec<[f64; 3]> =
            cells.iter().map(|cell| self.cell_vector(*cell)).collect();
        TightBindingModel::new(
            self.lattice.clone(),
            translations,
            hamiltonian,
            overlap,
            position,
        )
    }

    /// The Peierls phase of a hop in the Landau gauge `A = (0, B x, 0)`
    /// (theory (16.20)): `θ = 2πφ x̄ (y_to − y_from)`, `x̄ = ½(x_to + x_from)`,
    /// with `φ` the flux per primitive cell in units of `Φ₀ = 2πc`.
    fn peierls_phase(flux: f64, from: [f64; 3], to: [f64; 3]) -> f64 {
        let x_mid = 0.5 * (to[0] + from[0]);
        -std::f64::consts::TAU * flux * x_mid * (to[1] - from[1])
    }
}

// ---------------------------------------------------------------------------
// The synthetic input and its Bloch fold
// ---------------------------------------------------------------------------

/// The design §8.4 synthetic evaluator input: real-space blocks
/// `(H(T), S(T), X^α(T))` on a lattice.
///
/// A complex `H(T)` is the POINT: a real one gives `M ≡ 0` by time reversal
/// (that is [`crate::magnetic::periodic::OrbitalMagnetizationRoute::TimeReversalIdentity`]),
/// so a fixture that can test the evaluator has to break time reversal, which
/// no g-xTB state does.
#[derive(Clone)]
pub struct TightBindingModel {
    lattice: Lattice,
    translations: Vec<[f64; 3]>,
    hamiltonian: Vec<Mat<c64>>,
    overlap: Vec<Mat<c64>>,
    position: Vec<[Mat<c64>; 3]>,
}

/// The Bloch fold of a [`TightBindingModel`] at one `k`, with the `∂_k`
/// derivatives the covariant machinery needs.
#[derive(Clone)]
pub struct FoldedBlocks {
    /// `H(k)`.
    pub hamiltonian: Mat<c64>,
    /// `S(k)`.
    pub overlap: Mat<c64>,
    /// `X^α(k)`.
    pub position: [Mat<c64>; 3],
    /// `∂_{k_α} H(k) = Σ_T i T_α e^{ik·T} H(T)`.
    pub d_hamiltonian: [Mat<c64>; 3],
    /// `∂_{k_α} S(k)`.
    pub d_overlap: [Mat<c64>; 3],
}

impl TightBindingModel {
    /// Build and validate.
    ///
    /// # Errors
    ///
    /// [`GxtbError::DimensionMismatch`] when the block lists disagree in
    /// length or the blocks are not square and equal-sized;
    /// [`GxtbError::InvalidInput`] for an empty block list.
    pub fn new(
        lattice: Lattice,
        translations: Vec<[f64; 3]>,
        hamiltonian: Vec<Mat<c64>>,
        overlap: Vec<Mat<c64>>,
        position: Vec<[Mat<c64>; 3]>,
    ) -> Result<Self> {
        let count = translations.len();
        if hamiltonian.len() != count || overlap.len() != count || position.len() != count {
            return Err(GxtbError::DimensionMismatch {
                context: "synthetic tight-binding blocks".to_string(),
                expected: format!("{count} blocks per family"),
                actual: format!(
                    "{} H, {} S, {} X",
                    hamiltonian.len(),
                    overlap.len(),
                    position.len()
                ),
            });
        }
        if count == 0 {
            return Err(GxtbError::InvalidInput(
                "a synthetic tight-binding model needs at least the T = 0 block".to_string(),
            ));
        }
        let n = hamiltonian[0].nrows();
        for index in 0..count {
            let shapes = [
                (hamiltonian[index].nrows(), hamiltonian[index].ncols()),
                (overlap[index].nrows(), overlap[index].ncols()),
                (position[index][0].nrows(), position[index][0].ncols()),
                (position[index][1].nrows(), position[index][1].ncols()),
                (position[index][2].nrows(), position[index][2].ncols()),
            ];
            if shapes.iter().any(|(rows, cols)| *rows != n || *cols != n) {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("synthetic tight-binding block {index}"),
                    expected: format!("square {n}x{n}"),
                    actual: format!("{shapes:?}"),
                });
            }
        }
        Ok(Self {
            lattice,
            translations,
            hamiltonian,
            overlap,
            position,
        })
    }

    /// Orbitals per cell.
    pub fn dimension(&self) -> usize {
        self.hamiltonian[0].nrows()
    }

    /// The cell.
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }

    /// The cell volume (a 2D model embedded with `a₃ = ẑ` gives the AREA).
    pub fn cell_volume(&self) -> f64 {
        self.lattice.volume()
    }

    /// Bloch fold at `k` (Cartesian), with the first `k` derivatives.
    pub fn fold(&self, k: [f64; 3]) -> FoldedBlocks {
        let n = self.dimension();
        let zero = || Mat::<c64>::zeros(n, n);
        let mut hamiltonian = zero();
        let mut overlap = zero();
        let mut position = [zero(), zero(), zero()];
        let mut d_hamiltonian = [zero(), zero(), zero()];
        let mut d_overlap = [zero(), zero(), zero()];
        for (index, translation) in self.translations.iter().enumerate() {
            let angle = k[0] * translation[0] + k[1] * translation[1] + k[2] * translation[2];
            let factor = phase(angle);
            for row in 0..n {
                for col in 0..n {
                    let h = self.hamiltonian[index][(row, col)] * factor;
                    let s = self.overlap[index][(row, col)] * factor;
                    hamiltonian[(row, col)] += h;
                    overlap[(row, col)] += s;
                    for axis in 0..3 {
                        position[axis][(row, col)] +=
                            self.position[index][axis][(row, col)] * factor;
                        let weight = c64::new(0.0, translation[axis]);
                        d_hamiltonian[axis][(row, col)] += weight * h;
                        d_overlap[axis][(row, col)] += weight * s;
                    }
                }
            }
        }
        FoldedBlocks {
            hamiltonian,
            overlap,
            position,
            d_hamiltonian,
            d_overlap,
        }
    }

    /// The CONV-POS identity residual
    /// `max_α ‖∂_{k_α}S(k) − i(X^α(k)ᴴ − X^α(k))‖_max` at `k` (design §8.4
    /// asserts it at `≤ 1e-10`).
    ///
    /// The Peierls substitute `X = S·diag(R)` VIOLATES this identity, which is
    /// why the design notes adopts the full `X`; for point orbitals both sides are exactly
    /// zero, and the residual is then a structural check that the input was
    /// assembled with the documented convention.
    pub fn position_identity_residual(&self, k: [f64; 3]) -> f64 {
        let folded = self.fold(k);
        let n = self.dimension();
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for row in 0..n {
                for col in 0..n {
                    let x = folded.position[axis][(row, col)];
                    let x_adjoint = folded.position[axis][(col, row)].conj();
                    let predicted = c64::new(0.0, 1.0) * (x_adjoint - x);
                    worst = worst.max(modulus(folded.d_overlap[axis][(row, col)] - predicted));
                }
            }
        }
        worst
    }
}

// ---------------------------------------------------------------------------
// The occupied-space gauge (for the gauge-invariance gate)
// ---------------------------------------------------------------------------

/// A smooth `U(N_occ)` rotation of the occupied manifold, with its exact `k`
/// derivative.
///
/// design §8.4 lists "gauge invariance under an occupied unitary `U(k)` ≤1e-10"
/// as a fixture. The gate is only non-vacuous if the rotation enters BEFORE
/// the projector: [`orbital_magnetization_tb`] applies it to `C_occ` and to
/// `∂_k C_occ` and projects afterwards, so a missing `Q_k` (the `C_occ ∂_kU`
/// piece would survive) and an `ε_n`-weighted transcription written instead of
/// the `C_occᴴ H C_occ` MATRIX (which stops being diagonal after a non-abelian
/// rotation) both fail it.
pub trait OccupiedGauge {
    /// `U(k)` and `∂_{k_α}U(k)` for `α = x, y, z`, as `N_occ × N_occ` blocks.
    fn rotation(&self, k: [f64; 3], occupied: usize) -> (Mat<c64>, [Mat<c64>; 3]);
}

/// A concrete non-abelian gauge: a Givens rotation of the first two occupied
/// bands by `θ(k)` composed with per-band phases `φ_n(k)`, all trigonometric
/// in the Cartesian `k` so the derivative is closed-form.
#[derive(Clone, Copy, Debug)]
pub struct TrigonometricGauge {
    /// Amplitude of the two-band mixing angle (inactive at `N_occ = 1`, where
    /// `U(1)` is the whole gauge group).
    pub mixing: f64,
    /// Amplitude of the per-band phases.
    pub phase_amplitude: f64,
}

impl OccupiedGauge for TrigonometricGauge {
    fn rotation(&self, k: [f64; 3], occupied: usize) -> (Mat<c64>, [Mat<c64>; 3]) {
        let mut rotation = Mat::<c64>::zeros(occupied, occupied);
        let mut derivative = [
            Mat::<c64>::zeros(occupied, occupied),
            Mat::<c64>::zeros(occupied, occupied),
            Mat::<c64>::zeros(occupied, occupied),
        ];
        let theta = self.mixing * (k[0].sin() + 0.5 * k[1].cos());
        let d_theta = [
            self.mixing * k[0].cos(),
            -0.5 * self.mixing * k[1].sin(),
            0.0,
        ];
        let mut angles = vec![0.0; occupied];
        let mut d_angles = vec![[0.0; 3]; occupied];
        for band in 0..occupied {
            let scale = self.phase_amplitude * (1.0 + band as f64);
            angles[band] = scale * (k[1].sin() + 0.25 * k[0].cos());
            d_angles[band] = [-0.25 * scale * k[0].sin(), scale * k[1].cos(), 0.0];
        }
        let (cos, sin) = (theta.cos(), theta.sin());
        let givens = |i: usize, j: usize| -> f64 {
            if occupied >= 2 {
                match (i, j) {
                    (0, 0) | (1, 1) => return cos,
                    (0, 1) => return -sin,
                    (1, 0) => return sin,
                    _ => {}
                }
            }
            if i == j { 1.0 } else { 0.0 }
        };
        let d_givens = |i: usize, j: usize| -> f64 {
            if occupied >= 2 {
                match (i, j) {
                    (0, 0) | (1, 1) => return -sin,
                    (0, 1) => return -cos,
                    (1, 0) => return cos,
                    _ => {}
                }
            }
            0.0
        };
        for i in 0..occupied {
            for j in 0..occupied {
                let band_phase = phase(angles[j]);
                rotation[(i, j)] = c64::new(givens(i, j), 0.0) * band_phase;
                for axis in 0..3 {
                    let from_angle = c64::new(d_givens(i, j) * d_theta[axis], 0.0) * band_phase;
                    let from_phase =
                        c64::new(givens(i, j), 0.0) * c64::new(0.0, d_angles[j][axis]) * band_phase;
                    derivative[axis][(i, j)] = from_angle + from_phase;
                }
            }
        }
        (rotation, derivative)
    }
}

// ---------------------------------------------------------------------------
// The modern-theory orbital magnetization on a synthetic input
// ---------------------------------------------------------------------------

/// `M` and `∂M/∂μ` from the design §8.4 evaluator, with the reporting contract
/// of design §2.2.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticOrbitalMagnetization {
    /// `M` (moment per cell volume), atomic units.
    pub magnetization: [f64; 3],
    /// `∂M/∂μ` at fixed occupied manifold — the Berry-curvature (Streda) term
    /// design §8.4 gates against the Chern number as `C/(2πc)`.
    pub dm_dmu: [f64; 3],
    /// `min_k [ε_{N_occ+1}(k) − ε_{N_occ}(k)]` — the gap the construction
    /// presumes.
    pub minimum_gap: f64,
    /// How far `μ` sits from the nearest band edge over the mesh.
    pub chemical_potential_margin: f64,
    /// Occupied bands per `k`.
    pub occupied_bands: usize,
    /// Points in the Brillouin-zone mesh.
    pub k_points: usize,
    /// Every step is a direct diagonalization; nothing iterates.
    pub converged: bool,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the value came from.
    pub provenance: Provenance,
}

/// Γ-centred uniform Brillouin-zone mesh `k = Σ_i (n_i/N_i) b_i`.
fn mesh_points(lattice: &Lattice, mesh: [usize; 3]) -> Result<Vec<[f64; 3]>> {
    if mesh.contains(&0) {
        return Err(GxtbError::InvalidInput(
            "the Brillouin-zone mesh must have at least one point per axis".to_string(),
        ));
    }
    let reciprocal = lattice.reciprocal();
    let mut points = crate::periodic::kpoints::reserve_points(crate::periodic::kpoints::grid_points(mesh)?)?;
    for n0 in 0..mesh[0] {
        for n1 in 0..mesh[1] {
            for n2 in 0..mesh[2] {
                let fractions = [
                    n0 as f64 / mesh[0] as f64,
                    n1 as f64 / mesh[1] as f64,
                    n2 as f64 / mesh[2] as f64,
                ];
                let mut k = [0.0; 3];
                for axis in 0..3 {
                    for component in 0..3 {
                        k[component] += fractions[axis] * reciprocal[axis][component];
                    }
                }
                points.push(k);
            }
        }
    }
    Ok(points)
}

/// The occupied coefficients and their PLAIN `k` derivative in the eigen
/// gauge, at one `k`.
struct EigenGauge {
    occupied: Mat<c64>,
    derivative: [Mat<c64>; 3],
    gap: f64,
    margin: f64,
}

fn eigen_gauge(
    folded: &FoldedBlocks,
    occupied_bands: usize,
    chemical_potential: f64,
) -> Result<EigenGauge> {
    let n = folded.hamiltonian.nrows();
    if occupied_bands == 0 || occupied_bands >= n {
        return Err(GxtbError::InvalidInput(format!(
            "the synthetic evaluator needs 1 ≤ N_occ < {n} occupied bands; got {occupied_bands}"
        )));
    }
    let eigen = generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap)?;
    let energies = eigen.values;
    let vectors = eigen.vectors;
    let gap = energies[occupied_bands] - energies[occupied_bands - 1];
    let margin = (chemical_potential - energies[occupied_bands - 1])
        .min(energies[occupied_bands] - chemical_potential);

    let mut occupied = Mat::<c64>::zeros(n, occupied_bands);
    for row in 0..n {
        for band in 0..occupied_bands {
            occupied[(row, band)] = vectors[(row, band)];
        }
    }
    // First-order perturbation theory for the UNOCCUPIED components of ∂_αC:
    //   ⟨m|S ∂_α C_n⟩ = ⟨m|∂_αH − ε_n ∂_αS|n⟩ / (ε_n − ε_m).
    // The occupied block is left at zero: Q_k removes it, and stating that here
    // is honest where silently choosing parallel transport would not be.
    let mut derivative = [
        Mat::<c64>::zeros(n, occupied_bands),
        Mat::<c64>::zeros(n, occupied_bands),
        Mat::<c64>::zeros(n, occupied_bands),
    ];
    for axis in 0..3 {
        let d_h_occupied = adjoint_mul(&vectors, &mul(&folded.d_hamiltonian[axis], &occupied));
        let d_s_occupied = adjoint_mul(&vectors, &mul(&folded.d_overlap[axis], &occupied));
        for band in occupied_bands..n {
            for occupied_band in 0..occupied_bands {
                let epsilon = energies[occupied_band];
                let element = d_h_occupied[(band, occupied_band)]
                    - c64::new(epsilon, 0.0) * d_s_occupied[(band, occupied_band)];
                let coefficient = element * c64::new(1.0 / (epsilon - energies[band]), 0.0);
                for row in 0..n {
                    derivative[axis][(row, occupied_band)] += vectors[(row, band)] * coefficient;
                }
            }
        }
    }
    Ok(EigenGauge {
        occupied,
        derivative,
        gap,
        margin,
    })
}

/// The `M` and `∂M/∂μ` integrands at one `k`, before the `1/(N_k V)`
/// normalization.
fn magnetization_integrand(
    folded: &FoldedBlocks,
    occupied: &Mat<c64>,
    plain_derivative: &[Mat<c64>; 3],
    chemical_potential: f64,
) -> Result<([f64; 3], [f64; 3])> {
    let inverse_two_c = 0.5 / SPEED_OF_LIGHT_AU;
    // D̃^α = Q (∂_α C − i S⁻¹ X^α C),  Q v = v − C (Cᴴ S v).
    let mut covariant: Vec<Mat<c64>> = Vec::with_capacity(3);
    for axis in 0..3 {
        let projected = solve_hermitian(&folded.overlap, &mul(&folded.position[axis], occupied))?;
        let mut d = plain_derivative[axis].clone();
        for row in 0..d.nrows() {
            for col in 0..d.ncols() {
                d[(row, col)] -= c64::new(0.0, 1.0) * projected[(row, col)];
            }
        }
        let correction = mul(occupied, &adjoint_mul(occupied, &mul(&folded.overlap, &d)));
        for row in 0..d.nrows() {
            for col in 0..d.ncols() {
                d[(row, col)] -= correction[(row, col)];
            }
        }
        covariant.push(d);
    }
    // H_occ = Cᴴ H C — a MATRIX, not the diagonal ε_n: under a non-abelian
    // occupied rotation the two differ, and only the matrix form is invariant.
    let h_occupied = adjoint_mul(occupied, &mul(&folded.hamiltonian, occupied));

    let mut pair_m = [[0.0_f64; 3]; 3];
    let mut pair_dmu = [[0.0_f64; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let hamiltonian_block = adjoint_mul(
                &covariant[alpha],
                &mul(&folded.hamiltonian, &covariant[beta]),
            );
            let overlap_block =
                adjoint_mul(&covariant[alpha], &mul(&folded.overlap, &covariant[beta]));
            let metric = trace(&overlap_block);
            let total = trace(&hamiltonian_block) + trace_product(&overlap_block, &h_occupied)
                - c64::new(2.0 * chemical_potential, 0.0) * metric;
            pair_m[alpha][beta] = total.im;
            pair_dmu[alpha][beta] = -2.0 * metric.im;
        }
    }
    let mut magnetization = [0.0; 3];
    let mut dm_dmu = [0.0; 3];
    for gamma in 0..3 {
        let alpha = (gamma + 1) % 3;
        let beta = (gamma + 2) % 3;
        magnetization[gamma] = inverse_two_c * (pair_m[alpha][beta] - pair_m[beta][alpha]);
        dm_dmu[gamma] = inverse_two_c * (pair_dmu[alpha][beta] - pair_dmu[beta][alpha]);
    }
    Ok((magnetization, dm_dmu))
}

/// The design §8.4 orbital magnetization on a synthetic tight-binding input.
///
/// ```text
///   M = (1/2c) Im Σ_n^occ ∫[dk] ⟨∂̃_k u_n| × (H_k + ε_n − 2μ) |∂̃_k u_n⟩,
///   ∂̃ = Q_k ∂_k,        ⟨w|∂_k w⟩ = −i X(k).
/// ```
///
/// written in the gauge-covariant form
/// `Tr[D̃^{αᴴ}(H − 2μS)D̃^β] + Tr[D̃^{αᴴ} S D̃^β H_occ]`, so that an arbitrary
/// occupied rotation leaves it invariant (the `ε_n`-weighted transcription
/// does not).
///
/// `M_kin = −(1/2c)Σ_k w_k Tr[P L_mid]` is IDENTICALLY ZERO for point orbitals
/// (they carry no intrinsic angular momentum) and is therefore not added —
/// stated here rather than silently omitted.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when the mesh is empty, `N_occ` is out of range,
/// the CONV-POS identity is violated above `1e-10` (every line below presumes
/// it), the gap closes, or `μ` leaves the gap anywhere on the mesh — theory
/// §16.4 makes in-gap filling a typed rejection, never a warning.
pub fn orbital_magnetization_tb(
    model: &TightBindingModel,
    mesh: [usize; 3],
    occupied_bands: usize,
    chemical_potential: f64,
    gauge: Option<&dyn OccupiedGauge>,
) -> Result<SyntheticOrbitalMagnetization> {
    let points = mesh_points(model.lattice(), mesh)?;
    let residual = model.position_identity_residual(points[0]);
    if !(residual <= 1.0e-10) {
        return Err(GxtbError::InvalidInput(format!(
            "the synthetic input violates CONV-POS: ∂_k S(k) − i(X(k)ᴴ − X(k)) = {residual:.3e} \
             at the first mesh point (design §8.4 asserts ≤ 1e-10; the Peierls substitute \
             X = S·diag(R) is exactly what this catches)"
        )));
    }
    let mut magnetization = [0.0; 3];
    let mut dm_dmu = [0.0; 3];
    let mut minimum_gap = f64::INFINITY;
    let mut margin = f64::INFINITY;
    for k in &points {
        let folded = model.fold(*k);
        let state = eigen_gauge(&folded, occupied_bands, chemical_potential)?;
        minimum_gap = minimum_gap.min(state.gap);
        margin = margin.min(state.margin);
        let (occupied, derivative) = match gauge {
            None => (state.occupied, state.derivative),
            Some(gauge) => {
                let (rotation, d_rotation) = gauge.rotation(*k, occupied_bands);
                let rotated = mul(&state.occupied, &rotation);
                let mut rotated_derivative = [
                    Mat::<c64>::zeros(rotated.nrows(), occupied_bands),
                    Mat::<c64>::zeros(rotated.nrows(), occupied_bands),
                    Mat::<c64>::zeros(rotated.nrows(), occupied_bands),
                ];
                for axis in 0..3 {
                    let first = mul(&state.derivative[axis], &rotation);
                    let second = mul(&state.occupied, &d_rotation[axis]);
                    for row in 0..first.nrows() {
                        for col in 0..first.ncols() {
                            rotated_derivative[axis][(row, col)] =
                                first[(row, col)] + second[(row, col)];
                        }
                    }
                }
                (rotated, rotated_derivative)
            }
        };
        let (m, dmu) =
            magnetization_integrand(&folded, &occupied, &derivative, chemical_potential)?;
        for axis in 0..3 {
            magnetization[axis] += m[axis];
            dm_dmu[axis] += dmu[axis];
        }
    }
    if !(minimum_gap > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the synthetic band structure is not gapped at N_occ = {occupied_bands}: \
             min_k gap = {minimum_gap:.3e}. design §8.4/§8.6 restrict the construction to IN-GAP \
             filling, and a metallic filling is a typed rejection, not a warning"
        )));
    }
    if !(margin > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the chemical potential μ = {chemical_potential} leaves the gap somewhere on the \
             mesh (margin = {margin:.3e}); M's μ-independence only holds inside it"
        )));
    }
    let normalization = 1.0 / (points.len() as f64 * model.cell_volume());
    for axis in 0..3 {
        magnetization[axis] *= normalization;
        dm_dmu[axis] *= normalization;
    }
    let mut warnings = Vec::new();
    if margin < 0.05 * minimum_gap {
        warnings.push(format!(
            "mu sits within {margin:.3e} of a band edge while the gap is {minimum_gap:.3e}; the \
             in-gap statement is thin"
        ));
    }
    Ok(SyntheticOrbitalMagnetization {
        magnetization,
        dm_dmu,
        minimum_gap,
        chemical_potential_margin: margin,
        occupied_bands,
        k_points: points.len(),
        converged: true,
        warnings,
        provenance: Provenance::Analytic,
    })
}

/// The lattice (Fukui–Hatsugai–Suzuki) Chern number of the occupied manifold.
///
/// ```text
///   C = (1/2π) ∫ d²k Σ_n^occ Ω^n_{xy},   Ω_{xy} = ∂_x A_y − ∂_y A_x,
///                                       A_α = i⟨u|∂_α u⟩,
/// ```
/// evaluated from LINK VARIABLES `U_α(k) = det[C_occ(k)ᴴ M_α C_occ(k+δ_α)]`
/// rather than from derivatives — which is what makes it an INDEPENDENT check
/// on [`orbital_magnetization_tb`]: the two routes share the eigenvectors and
/// nothing else. `M_α = diag(e^{−i δ_α·τ_μ})` is the overlap of the LATTICE
/// gauge cell-periodic functions, `⟨w_{μk}|w_{νk′}⟩ = δ_{μν}e^{i(k−k′)·τ_μ}`;
/// omitting it would silently measure a different connection.
///
/// The plaquette expansion
/// `ln U_1(k) + ln U_2(k+δ_1) − ln U_1(k+δ_2) − ln U_2(k) ≈ −i δ_1δ_2 Ω_{12}`
/// fixes the sign, hence the leading `−` in the return; the value is an exact
/// integer for any mesh fine enough to keep every plaquette phase inside the
/// principal branch.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a degenerate link (a gap closing on the
/// mesh) or a mesh with fewer than two points in either in-plane direction;
/// [`GxtbError::DimensionMismatch`] when `sites` does not match the model.
pub fn chern_number_tb(
    model: &TightBindingModel,
    sites: &[[f64; 3]],
    mesh: [usize; 2],
    occupied_bands: usize,
) -> Result<f64> {
    if mesh[0] < 2 || mesh[1] < 2 {
        return Err(GxtbError::InvalidInput(
            "the Chern-number mesh needs at least 2 points per in-plane axis".to_string(),
        ));
    }
    let dimension = model.dimension();
    if sites.len() != dimension {
        return Err(GxtbError::DimensionMismatch {
            context: "Chern-number site list".to_string(),
            expected: format!("{dimension} sites"),
            actual: format!("{} sites", sites.len()),
        });
    }
    if occupied_bands == 0 || occupied_bands >= dimension {
        return Err(GxtbError::InvalidInput(format!(
            "the Chern number needs 1 ≤ N_occ < {dimension}; got {occupied_bands}"
        )));
    }
    let reciprocal = model.lattice().reciprocal();
    let mut occupied = Vec::with_capacity(mesh[0] * mesh[1]);
    for i in 0..mesh[0] {
        for j in 0..mesh[1] {
            let mut k = [0.0; 3];
            for component in 0..3 {
                k[component] = (i as f64 / mesh[0] as f64) * reciprocal[0][component]
                    + (j as f64 / mesh[1] as f64) * reciprocal[1][component];
            }
            let folded = model.fold(k);
            let eigen = generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap)?;
            let mut block = Mat::<c64>::zeros(dimension, occupied_bands);
            for row in 0..dimension {
                for band in 0..occupied_bands {
                    block[(row, band)] = eigen.vectors[(row, band)];
                }
            }
            occupied.push(block);
        }
    }
    let index = |i: usize, j: usize| (i % mesh[0]) * mesh[1] + (j % mesh[1]);
    let mut step = [[0.0; 3]; 2];
    for axis in 0..2 {
        for component in 0..3 {
            step[axis][component] = reciprocal[axis][component] / mesh[axis] as f64;
        }
    }
    let mut basis_overlap = [
        Mat::<c64>::zeros(dimension, dimension),
        Mat::<c64>::zeros(dimension, dimension),
    ];
    for axis in 0..2 {
        for site in 0..dimension {
            let angle = -(step[axis][0] * sites[site][0]
                + step[axis][1] * sites[site][1]
                + step[axis][2] * sites[site][2]);
            basis_overlap[axis][(site, site)] = phase(angle);
        }
    }
    let link = |axis: usize, i: usize, j: usize| -> Result<c64> {
        let (next_i, next_j) = if axis == 0 { (i + 1, j) } else { (i, j + 1) };
        let block = adjoint_mul(
            &occupied[index(i, j)],
            &mul(&basis_overlap[axis], &occupied[index(next_i, next_j)]),
        );
        let value = determinant(&block);
        let magnitude = modulus(value);
        if !(magnitude > 1.0e-10) {
            return Err(GxtbError::InvalidInput(format!(
                "a Fukui-Hatsugai-Suzuki link degenerated (|det| = {magnitude:.3e}) at mesh \
                 point ({i}, {j}), axis {axis}: the occupied manifold is not smoothly \
                 resolvable there - refine the mesh or check the gap"
            )));
        }
        Ok(value * c64::new(1.0 / magnitude, 0.0))
    };
    let mut total = 0.0;
    for i in 0..mesh[0] {
        for j in 0..mesh[1] {
            let product = link(0, i, j)?
                * link(1, i + 1, j)?
                * link(0, i, j + 1)?.conj()
                * link(1, i, j)?.conj();
            total += product.im.atan2(product.re);
        }
    }
    Ok(-total / std::f64::consts::TAU)
}

/// `det` of a small complex matrix by partially pivoted Gaussian elimination.
fn determinant(matrix: &Mat<c64>) -> c64 {
    let n = matrix.nrows();
    let mut work = matrix.to_owned();
    let mut result = c64::new(1.0, 0.0);
    for column in 0..n {
        let mut pivot = column;
        let mut best = 0.0_f64;
        for row in column..n {
            let magnitude = modulus(work[(row, column)]);
            if magnitude > best {
                best = magnitude;
                pivot = row;
            }
        }
        if best == 0.0 {
            return c64::new(0.0, 0.0);
        }
        if pivot != column {
            for col in 0..n {
                let temporary = work[(column, col)];
                work[(column, col)] = work[(pivot, col)];
                work[(pivot, col)] = temporary;
            }
            result = -result;
        }
        let diagonal = work[(column, column)];
        result *= diagonal;
        for row in (column + 1)..n {
            let factor = work[(row, column)] / diagonal;
            for col in column..n {
                let update = factor * work[(column, col)];
                work[(row, col)] -= update;
            }
        }
    }
    result
}

/// The closed-form orbital magnetic moment of an ISOLATED point-orbital
/// cluster, `m_γ = (1/c) Im Tr[P X^α H X^β]` with `(γ, α, β)` cyclic.
///
/// Derivation (the design §8.4 large-box fixture, here made exact): for point
/// orbitals the velocity is `v = i[H, r]` with `r = diag(τ)`, so
/// `(r × v)_z = i H_{μν}(τ_μ × τ_ν)_z` and `m = −(1/2c)⟨r × v⟩` gives
/// `m_z = −(i/2c)(Tr[P X^x H X^y] − Tr[P X^y H X^x]) = (1/c) Im Tr[P X^x H X^y]`.
///
/// With no inter-cell hopping, the k-space evaluator reproduces `V·M = m`
/// EXACTLY rather than in a `1/L` limit: the three extra terms the covariant
/// assembly carries (`−Tr[P X^αPHX^β]`, `+Tr[PHX^αX^β]`, `−Tr[PHX^αPX^β]`)
/// cancel pairwise under the `α ↔ β` antisymmetrization, the middle one
/// because `X^α` and `X^β` commute for point orbitals.
///
/// # Errors
///
/// [`GxtbError::DimensionMismatch`] when the blocks disagree in size.
pub fn cluster_orbital_moment(
    hamiltonian: &Mat<c64>,
    density: &Mat<c64>,
    positions: &[[f64; 3]],
) -> Result<[f64; 3]> {
    let n = hamiltonian.nrows();
    if density.nrows() != n || density.ncols() != n || positions.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "cluster orbital moment".to_string(),
            expected: format!("{n}x{n} blocks and {n} positions"),
            actual: format!(
                "{}x{} density, {} positions",
                density.nrows(),
                density.ncols(),
                positions.len()
            ),
        });
    }
    let mut moment = [0.0; 3];
    for gamma in 0..3 {
        let alpha = (gamma + 1) % 3;
        let beta = (gamma + 2) % 3;
        let mut total = c64::new(0.0, 0.0);
        for mu in 0..n {
            for nu in 0..n {
                total += density[(nu, mu)]
                    * c64::new(positions[mu][alpha], 0.0)
                    * hamiltonian[(mu, nu)]
                    * c64::new(positions[nu][beta], 0.0);
            }
        }
        moment[gamma] = total.im / SPEED_OF_LIGHT_AU;
    }
    Ok(moment)
}

/// The band energies at one `k`, ascending.
///
/// Exposed so a gate can place `μ` inside the gap from the spectrum itself
/// rather than from a hard-coded number that silently stops being in the gap
/// when a fixture parameter changes.
///
/// # Errors
///
/// Propagated from the eigensolver.
pub fn band_energies(model: &TightBindingModel, k: [f64; 3]) -> Result<Vec<f64>> {
    let folded = model.fold(k);
    let eigen = generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap)?;
    Ok(eigen.values)
}

/// The midpoint of the INDIRECT gap over a mesh:
/// `½(max_k ε_{N_occ} + min_k ε_{N_occ+1})`.
///
/// Every gate here needs a `μ` strictly inside the gap, and a hard-coded one
/// silently stops being inside it when a fixture parameter moves — which is
/// exactly how a model that is secretly a METAL (a wide DIRECT gap at a fixed
/// occupied count, bands overlapping in energy) gets mistaken for an
/// insulator.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when the indirect gap is closed (the filling is
/// metallic) or `N_occ` is out of range; propagated from the eigensolver.
pub fn in_gap_chemical_potential(
    model: &TightBindingModel,
    mesh: [usize; 3],
    occupied_bands: usize,
) -> Result<f64> {
    let dimension = model.dimension();
    if occupied_bands == 0 || occupied_bands >= dimension {
        return Err(GxtbError::InvalidInput(format!(
            "an in-gap chemical potential needs 1 ≤ N_occ < {dimension}; got {occupied_bands}"
        )));
    }
    let points = mesh_points(model.lattice(), mesh)?;
    let mut highest_occupied = f64::NEG_INFINITY;
    let mut lowest_unoccupied = f64::INFINITY;
    for k in &points {
        let energies = band_energies(model, *k)?;
        highest_occupied = highest_occupied.max(energies[occupied_bands - 1]);
        lowest_unoccupied = lowest_unoccupied.min(energies[occupied_bands]);
    }
    if !(lowest_unoccupied > highest_occupied) {
        return Err(GxtbError::InvalidInput(format!(
            "the INDIRECT gap at N_occ = {occupied_bands} is closed \
             (min_k eps_unocc = {lowest_unoccupied:.6e} <= max_k eps_occ = \
             {highest_occupied:.6e}): the filling is metallic and design §8.4/§8.6 restrict the \
             construction to in-gap filling"
        )));
    }
    Ok(0.5 * (highest_occupied + lowest_unoccupied))
}

/// The occupied density matrix `P = C_occ C_occᴴ` of an isolated cluster at
/// `k = 0` — the input [`cluster_orbital_moment`] pairs with.
///
/// # Errors
///
/// Propagated from the eigensolver; [`GxtbError::InvalidInput`] when
/// `occupied_bands` exceeds the basis.
pub fn cluster_density(model: &TightBindingModel, occupied_bands: usize) -> Result<Mat<c64>> {
    let n = model.dimension();
    if occupied_bands == 0 || occupied_bands > n {
        return Err(GxtbError::InvalidInput(format!(
            "the cluster density needs 1 ≤ N_occ ≤ {n}; got {occupied_bands}"
        )));
    }
    let folded = model.fold([0.0; 3]);
    let eigen = generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap)?;
    let mut density = Mat::<c64>::zeros(n, n);
    for band in 0..occupied_bands {
        for row in 0..n {
            for col in 0..n {
                density[(row, col)] +=
                    eigen.vectors[(row, band)] * eigen.vectors[(col, band)].conj();
            }
        }
    }
    Ok(density)
}

// ---------------------------------------------------------------------------
// The Hofstadter/Harper reference (theory §16.4)
// ---------------------------------------------------------------------------

/// The exact band energy of a Peierls lattice at rational flux `φ = p/q`.
#[derive(Clone, Debug, PartialEq)]
pub struct HarperEnergy {
    /// `φ = p/q`, flux per PRIMITIVE cell in units of `Φ₀ = 2πc`.
    pub flux: f64,
    /// `E(φ)` per SITE (theory (16.21)).
    pub energy_per_site: f64,
    /// `min_k ε_{N_occ+1}(k) − max_k ε_{N_occ}(k)` on the magnetic supercell —
    /// the PRINCIPAL gap, and deliberately the INDIRECT one.
    ///
    /// Each band splits into `q` Hofstadter subbands under the flux, but the
    /// occupied trace runs over all of them, so only this gap governs the
    /// filling and the analyticity of `E(φ)`. The direct gap
    /// `min_k [ε_{N_occ+1}(k) − ε_{N_occ}(k)]` is the WRONG quantity and its
    /// use is a real trap: a fixed occupied COUNT per `k` has a positive
    /// direct gap even when the bands overlap in energy, i.e. when the system
    /// is a metal and `∂²E/∂φ²|₀` is not defined at all.
    pub principal_gap: f64,
    /// Occupied states per supercell `k` point.
    pub occupied_states: usize,
    /// Supercell `k` points used.
    pub k_points: usize,
}

/// `E(φ = p/q)` on the `q × 1` magnetic supercell, in the Landau gauge.
///
/// Theory §16.4: the supercell is `q` columns × 1 row times
/// the site basis (`N_s = q · n_sites`), **not** `q × q` — the Landau-gauge
/// phase `−2πφ x̄ Δy` is periodic in the column index with period `q` and has no
/// `y` dependence at all. The `q × q` reading would be 16384 sites at `q = 128`
/// and unrunnable.
///
/// `mesh` is given in PRIMITIVE-cell k points: `mesh[0]` must be a multiple of
/// `q`, and the supercell mesh along the column direction is `mesh[0]/q`, so
/// the sampling density of the ORIGINAL Brillouin zone is what the caller
/// controls and is the same at every `q` in a sweep. That is what keeps the
/// `E(1/q) − E(0)` difference free of a `q`-dependent mesh bias.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when `q = 0`, `mesh[0]` is not a multiple of
/// `q`, the filling does not fit, the assembled supercell Hamiltonian is not
/// Hermitian (the Landau gauge is `q`-column periodic only when `p·Δy ∈ ℤ` for
/// every bond — half-integer `y` offsets break it at odd `p`), or the
/// principal gap closes.
pub fn harper_energy(
    lattice: &PeierlsLattice,
    numerator: i64,
    denominator: usize,
    occupied_per_cell: usize,
    mesh: [usize; 3],
) -> Result<HarperEnergy> {
    if denominator == 0 {
        return Err(GxtbError::InvalidInput(
            "the flux denominator q must be positive".to_string(),
        ));
    }
    if mesh.contains(&0) {
        return Err(GxtbError::InvalidInput(
            "the Harper mesh needs at least one point per axis".to_string(),
        ));
    }
    if !mesh[0].is_multiple_of(denominator) {
        return Err(GxtbError::InvalidInput(format!(
            "the primitive-cell k mesh along the column direction ({}) must be a multiple of \
             q = {denominator}, so every q in a sweep samples the SAME original Brillouin-zone \
             density",
            mesh[0]
        )));
    }
    let sites = lattice.site_count();
    let supercell_sites = sites * denominator;
    let occupied = occupied_per_cell * denominator;
    if occupied == 0 || occupied >= supercell_sites {
        return Err(GxtbError::InvalidInput(format!(
            "the Harper filling needs 1 ≤ N_occ < {supercell_sites}; got {occupied} from \
             {occupied_per_cell} per cell at q = {denominator}"
        )));
    }
    let flux = numerator as f64 / denominator as f64;
    let hops = lattice.directed_hops();
    let reciprocal = lattice.lattice().reciprocal();
    let vectors = *lattice.lattice().vectors();
    let metric = identity(supercell_sites);
    let column_points = mesh[0] / denominator;
    let mut energy = 0.0;
    let mut highest_occupied = f64::NEG_INFINITY;
    let mut lowest_unoccupied = f64::INFINITY;
    let mut k_points = 0usize;
    for n0 in 0..column_points {
        for n1 in 0..mesh[1] {
            for n2 in 0..mesh[2] {
                // Primitive fractional coordinates. The column fraction runs
                // over [0, 1/q) because the supercell zone is q times smaller.
                let fractions = [
                    n0 as f64 / mesh[0] as f64,
                    n1 as f64 / mesh[1] as f64,
                    n2 as f64 / mesh[2] as f64,
                ];
                let mut k = [0.0; 3];
                for axis in 0..3 {
                    for component in 0..3 {
                        k[component] += fractions[axis] * reciprocal[axis][component];
                    }
                }
                let mut matrix = Mat::<c64>::zeros(supercell_sites, supercell_sites);
                for column in 0..denominator {
                    for (site, description) in lattice.sites().iter().enumerate() {
                        let row = column * sites + site;
                        matrix[(row, row)] += c64::new(description.onsite, 0.0);
                    }
                }
                for hop in &hops {
                    for column in 0..denominator {
                        let to_cell = [column as i64, 0, 0];
                        let from_cell = [
                            column as i64 + hop.translation[0],
                            hop.translation[1],
                            hop.translation[2],
                        ];
                        let to_position = lattice.site_position(hop.to, to_cell);
                        let from_position = lattice.site_position(hop.from, from_cell);
                        let wrapped = from_cell[0].rem_euclid(denominator as i64);
                        let shift = (from_cell[0] - wrapped) / denominator as i64;
                        let row = column * sites + hop.to;
                        let col = wrapped as usize * sites + hop.from;
                        let peierls =
                            PeierlsLattice::peierls_phase(flux, from_position, to_position);
                        // Bloch phase of the SUPERCELL translation
                        // L = shift·(q a₁) + T₂ a₂ + T₃ a₃.
                        let mut bloch = 0.0;
                        for component in 0..3 {
                            let translation =
                                shift as f64 * denominator as f64 * vectors[0][component]
                                    + from_cell[1] as f64 * vectors[1][component]
                                    + from_cell[2] as f64 * vectors[2][component];
                            bloch += k[component] * translation;
                        }
                        matrix[(row, col)] += hop.amplitude * phase(peierls + bloch);
                    }
                }
                let defect = hermiticity_defect(&matrix);
                if !(defect <= 1.0e-10) {
                    return Err(GxtbError::InvalidInput(format!(
                        "the magnetic supercell Hamiltonian is not Hermitian (defect \
                         {defect:.3e}) at q = {denominator}, p = {numerator}: the Landau gauge \
                         is periodic under a q-column shift only when p*dy is an integer for \
                         every bond, which this lattice violates"
                    )));
                }
                let eigen = generalized_hermitian_eigen(&matrix, &metric)?;
                let mut sum = 0.0;
                for band in 0..occupied {
                    sum += eigen.values[band];
                }
                energy += sum;
                highest_occupied = highest_occupied.max(eigen.values[occupied - 1]);
                lowest_unoccupied = lowest_unoccupied.min(eigen.values[occupied]);
                k_points += 1;
            }
        }
    }
    if k_points == 0 {
        return Err(GxtbError::InvalidInput(
            "the Harper mesh produced no k points".to_string(),
        ));
    }
    let principal_gap = lowest_unoccupied - highest_occupied;
    if !(principal_gap > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the INDIRECT principal gap closed at q = {denominator}, p = {numerator} \
             (min_k eps_unocc - max_k eps_occ = {principal_gap:.3e}); theory §16.4 restricts the \
             Hofstadter gate to IN-GAP filling, and a closing is a typed rejection rather than a \
             warning. A positive DIRECT gap at a fixed occupied count per k does NOT make the \
             filling insulating"
        )));
    }
    Ok(HarperEnergy {
        flux,
        energy_per_site: energy / (k_points as f64 * supercell_sites as f64),
        principal_gap,
        occupied_states: occupied,
        k_points,
    })
}

fn hermiticity_defect(matrix: &Mat<c64>) -> f64 {
    let n = matrix.nrows();
    let mut worst = 0.0_f64;
    for row in 0..n {
        for col in 0..n {
            worst = worst.max(modulus(matrix[(row, col)] - matrix[(col, row)].conj()));
        }
    }
    worst
}

/// The Hofstadter/Harper magnetizability with the theory §16.4 Richardson
/// arbitration, on a DOUBLING ladder `q, 2q, 4q, …`.
#[derive(Clone, Debug, PartialEq)]
pub struct HofstadterMagnetizability {
    /// The `q` values swept (each twice the previous).
    pub denominators: Vec<usize>,
    /// `D_q = 2[E(1/q) − E(0)] q²`, the centred second difference in `φ`
    /// (theory (16.23)); `D_q = E″ + a/q² + b/q⁴ + O(q⁻⁶)`.
    pub second_differences: Vec<f64>,
    /// `ρ = (D_{q₀} − D_{q₁})/(D_{q₁} − D_{q₂})` on the LEADING triple; the
    /// asymptotic value is 4 and the design notes's arbitration window is `[3.5, 4.5]`.
    pub richardson_ratio: f64,
    /// The first-level ratio on every consecutive triple (length `n − 2`).
    pub first_level_ratios: Vec<f64>,
    /// The first-level extrapolants `R₁ⱼ = (4D_{j+1} − D_j)/3` (length
    /// `n − 1`); each removes the `a/q²` term and leaves `O(q⁻⁴)`.
    pub first_level_extrapolants: Vec<f64>,
    /// `(R₁₀ − R₁₁)/(R₁₁ − R₁₂)` when four or more `q` were swept — the ratio
    /// of the `q⁻⁴` term, asymptotically `16`, gated in design §13's endpoint
    /// window `[12.25, 20.25]`. `None` on a three-point ladder.
    pub second_level_ratio: Option<f64>,
    /// `χ_φ` per site: `−(16R₁_last − R₁_prev)/15` on a ladder of four or more
    /// (both leading error terms removed), `−R₁_last` on three (theory
    /// (16.24)).
    pub chi_phi: f64,
    /// The arbitration's own uncertainty: `|R₁_last − R₁_prev|/15` on four or
    /// more points (the size of the `q⁻⁴` correction the second level made —
    /// an UPPER bound on the residual `O(q⁻⁶)` error once the second-level
    /// ratio is in its window), `|D_last − D_prev|/3` on three.
    pub uncertainty: f64,
    /// `χ_site = (a²/2πc)² χ_φ` — the same number in `B` rather than in flux
    /// (theory (16.22)), with `a²` the cell AREA.
    pub chi_site: f64,
    /// The principal (indirect) gap at each `q` (theory asserts it at every
    /// one).
    pub principal_gaps: Vec<f64>,
    /// Whether every ratio landed inside its window: every first-level ratio
    /// in `[3.5, 4.5]` and, when present, the second-level one in
    /// `[12.25, 20.25]`.
    pub arbitrated: bool,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// A centred second difference in `φ` of EXACT energies: honest as a
    /// reference, and refused for production by the type.
    pub provenance: Provenance,
}

/// `χ_φ = −∂²E/∂φ²|₀` from the exact `E(φ = 1/q)` with a Richardson sweep in
/// `q` (theory §16.4, design §8.6 §8.6 step 1).
///
/// # The ladder
///
/// `D_q = E″ + a/q² + b/q⁴ + O(q⁻⁶)` because `E(φ)` is even and analytic on a
/// gapped filling. Three points on a doubling ladder remove `a` (theory
/// (16.24)); four remove `b` as well, and the second-level ratio `≈ 16` is
/// then the measurement that the `q⁻⁴` term really is the next one. design §8.6
/// states the target of the reference as `1e-6` relative, which the
/// three-point ladder does NOT reach on the checkerboard fixture (`1.2e-3`);
/// the four-point one is what the gate uses.
///
/// # What this certifies, and what it does NOT
///
/// This is the REFERENCE half of the §8.6 step-1 gate. It certifies that the
/// exact flux dependence of a gapped Peierls model is analytic and even in
/// `φ`, that the ladder converges at the documented ratios, and that the
/// principal gap stays open across the sweep — everything the arbiter needs in
/// order to be an arbiter. The k-space side it arbitrates is
/// [`star_product_magnetizability`]; the two agree to 2.3e-9 / 6.3e-9 relative
/// on two sublattice offsets (the module docs record the gate).
///
/// Neither of them certifies §8.6 step 2 or 8.3 (the exchange kernel, a
/// non-orthogonal basis, g-xTB), so design §8.6's rule for a periodic `χ` is
/// unchanged and [`crate::magnetic::periodic::periodic_susceptibility`] keeps
/// its typed refusal.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when fewer than three `q` values are given or a
/// value is not twice its predecessor (the ratio windows are the windows of a
/// DOUBLING ladder), or from any [`harper_energy`] call.
pub fn hofstadter_magnetizability(
    lattice: &PeierlsLattice,
    denominators: &[usize],
    occupied_per_cell: usize,
    mesh: [usize; 3],
) -> Result<HofstadterMagnetizability> {
    if denominators.len() < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "theory §16.4's arbitration needs at least a three-point ladder (q, 2q, 4q); got {} \
             values",
            denominators.len()
        )));
    }
    for window in denominators.windows(2) {
        if window[1] != 2 * window[0] {
            return Err(GxtbError::InvalidInput(format!(
                "the q sweep must DOUBLE at every step (the Richardson windows [3.5, 4.5] and \
                 [12.25, 20.25] are those of a ratio-2 ladder); got {} after {}",
                window[1], window[0]
            )));
        }
    }
    let mut second_differences = Vec::with_capacity(denominators.len());
    let mut principal_gaps = Vec::with_capacity(denominators.len());
    for value in denominators {
        let zero = harper_energy(lattice, 0, *value, occupied_per_cell, mesh)?;
        let unit = harper_energy(lattice, 1, *value, occupied_per_cell, mesh)?;
        let q = *value as f64;
        second_differences.push(2.0 * (unit.energy_per_site - zero.energy_per_site) * q * q);
        principal_gaps.push(unit.principal_gap.min(zero.principal_gap));
    }
    let points = second_differences.len();
    let first_level_ratios: Vec<f64> = (0..points - 2)
        .map(|j| {
            (second_differences[j] - second_differences[j + 1])
                / (second_differences[j + 1] - second_differences[j + 2])
        })
        .collect();
    let first_level_extrapolants: Vec<f64> = (0..points - 1)
        .map(|j| (4.0 * second_differences[j + 1] - second_differences[j]) / 3.0)
        .collect();
    let richardson_ratio = first_level_ratios[0];
    let (chi_phi, uncertainty, second_level_ratio) = if points >= 4 {
        let last = first_level_extrapolants[points - 2];
        let previous = first_level_extrapolants[points - 3];
        let second_ratio = (first_level_extrapolants[0] - first_level_extrapolants[1])
            / (first_level_extrapolants[1] - first_level_extrapolants[2]);
        (
            -(16.0 * last - previous) / 15.0,
            (last - previous).abs() / 15.0,
            Some(second_ratio),
        )
    } else {
        (
            -first_level_extrapolants[points - 2],
            (second_differences[points - 1] - second_differences[points - 2]).abs() / 3.0,
            None,
        )
    };
    let area = lattice.lattice().volume();
    let flux_to_field = area / (std::f64::consts::TAU * SPEED_OF_LIGHT_AU);
    let chi_site = flux_to_field * flux_to_field * chi_phi;
    let first_in_window = first_level_ratios
        .iter()
        .all(|ratio| (3.5..=4.5).contains(ratio));
    let second_in_window = second_level_ratio.is_none_or(|ratio| (12.25..=20.25).contains(&ratio));
    let arbitrated = first_in_window && second_in_window;
    let mut warnings = Vec::new();
    if !first_in_window {
        warnings.push(format!(
            "NO ARBITRATION: a first-level Richardson ratio is outside [3.5, 4.5] \
             ({first_level_ratios:?}). Theory §16.4 makes this a NO-GO (a closing gap, an \
             unconverged k mesh, or a non-analytic E(phi)), never a silently accepted number"
        ));
    }
    if !second_in_window {
        warnings.push(format!(
            "NO ARBITRATION: the second-level Richardson ratio {:?} is outside [12.25, 20.25], \
             so the q^-4 term is not the next term of the ladder at these q and the two-level \
             extrapolant is not trustworthy",
            second_level_ratio
        ));
    }
    if second_differences
        .windows(2)
        .any(|pair| !((pair[0] - pair[1]).abs() > 0.0))
    {
        warnings.push(
            "two consecutive second differences are identical: the ladder is vacuous and its \
             ratios carry no information"
                .to_string(),
        );
    }
    Ok(HofstadterMagnetizability {
        denominators: denominators.to_vec(),
        second_differences,
        richardson_ratio,
        first_level_ratios,
        first_level_extrapolants,
        second_level_ratio,
        chi_phi,
        uncertainty,
        chi_site,
        principal_gaps,
        arbitrated,
        warnings,
        provenance: Provenance::FiniteDifference {
            step: 1.0
                / *denominators
                    .last()
                    .expect("three or more values checked above") as f64,
        },
    })
}

// ---------------------------------------------------------------------------
// The covariant k-space route: the star-product resolvent (theory (16.3)–(16.6))
// ---------------------------------------------------------------------------

/// Gauss–Legendre nodes and weights on `(−1, 1)` (Newton on `P_n`).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for index in 0..n {
        let mut x = (std::f64::consts::PI * (index as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0_f64, x);
            for order in 2..=n {
                let p2 = ((2 * order - 1) as f64 * x * p1 - (order - 1) as f64 * p0) / order as f64;
                p0 = p1;
                p1 = p2;
            }
            derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / derivative;
            x -= step;
            if step.abs() <= 1.0e-15 {
                break;
            }
        }
        nodes[index] = x;
        weights[index] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    (nodes, weights)
}

/// The second-order star-product response of a non-interacting, ORTHOGONAL,
/// point-orbital tight-binding model to a uniform `B ∥ ẑ` — the covariant
/// k-space side of the theory §16.4 Hofstadter gate.
#[derive(Clone, Debug, PartialEq)]
pub struct StarProductMagnetizability {
    /// `χ_φ = −∂²Ω/∂φ²|₀` per SITE, in the units of
    /// [`HofstadterMagnetizability::chi_phi`] (flux per cell in `Φ₀ = 2πc`).
    pub chi_phi: f64,
    /// `χ_zz = −∂²Ω/∂B²|₀` per CELL (atomic units).
    pub chi_zz_per_cell: f64,
    /// `M_z = −(1/A) ∂Ω/∂B|₀` — the orbital magnetization from the FIRST-order
    /// star term, an independent route to [`orbital_magnetization_tb`].
    pub magnetization_z: f64,
    /// `Ω₁`, `Ω₂`: `Ω(B) = Ω₀ + bΩ₁ + b²Ω₂ + …` per cell, `b = B/2c`.
    pub omega_first: f64,
    /// See [`Self::omega_first`].
    pub omega_second: f64,
    /// `N₁ = −∂Ω₁/∂μ` per cell. Streda: `N₁ = C·A/π` (`C` the Chern number,
    /// `A` the cell area), so a Chern insulator's particle number moves at
    /// first order and a trivial one's does not.
    pub particle_number_first: f64,
    /// `N₂`, which must vanish on a gapped `C = 0` filling (the second-order
    /// change of the number of states below `μ`).
    pub particle_number_second: f64,
    /// Largest `|Im|` of the four contour integrals — each is real, so this is
    /// a residual, reported rather than discarded.
    pub imaginary_residual: f64,
    /// `min_k [ε_{N_occ+1}(k) − ε_{N_occ}(k)]` over the mesh.
    pub minimum_gap: f64,
    /// Brillouin-zone points.
    pub k_points: usize,
    /// Gauss–Legendre nodes on the contour.
    pub quadrature_nodes: usize,
    /// Whether the intracell connection `(τ_μ − τ_ν)` of `𝒟` was kept. `false`
    /// is the FALSIFIER only (it is the covariant derivative of a model whose
    /// orbitals all sit at the cell origin).
    pub intracell_connection: bool,
    /// Nothing iterates.
    pub converged: bool,
    /// Warnings.
    pub warnings: Vec<String>,
    /// Closed form in `B` (the contour quadrature is a converged numerical
    /// integral of an analytic function, gated by node doubling).
    pub provenance: Provenance,
}

/// `(τ_μ − τ_ν − T)` weighted Bloch folds of `H`: `𝒟_α H(k)` and
/// `𝒟_α𝒟_β H(k)` for `α, β ∈ {x, y}` (theory (16.5): the fold of the
/// commutator `[R_α, ·]`).
fn covariant_hamiltonian_derivatives(
    model: &TightBindingModel,
    sites: &[[f64; 3]],
    k: [f64; 3],
    intracell: bool,
) -> ([Mat<c64>; 2], [[Mat<c64>; 2]; 2]) {
    let n = model.dimension();
    let zero = || Mat::<c64>::zeros(n, n);
    let mut first = [zero(), zero()];
    let mut second = [[zero(), zero()], [zero(), zero()]];
    for (index, translation) in model.translations.iter().enumerate() {
        let factor = phase(k[0] * translation[0] + k[1] * translation[1] + k[2] * translation[2]);
        for row in 0..n {
            for col in 0..n {
                let value = model.hamiltonian[index][(row, col)];
                if value == c64::new(0.0, 0.0) {
                    continue;
                }
                let folded = value * factor;
                let mut lever = [0.0; 2];
                for axis in 0..2 {
                    let intracell_part = if intracell {
                        sites[row][axis] - sites[col][axis]
                    } else {
                        0.0
                    };
                    lever[axis] = intracell_part - translation[axis];
                }
                for alpha in 0..2 {
                    first[alpha][(row, col)] += c64::new(lever[alpha], 0.0) * folded;
                    for beta in 0..2 {
                        second[alpha][beta][(row, col)] +=
                            c64::new(lever[alpha] * lever[beta], 0.0) * folded;
                    }
                }
            }
        }
    }
    (first, second)
}

/// `Σ_i` of a list of equally shaped matrices with coefficients.
fn combine(terms: &[(c64, &Mat<c64>)]) -> Mat<c64> {
    let (rows, cols) = (terms[0].1.nrows(), terms[0].1.ncols());
    let mut out = Mat::<c64>::zeros(rows, cols);
    for (coefficient, matrix) in terms {
        for row in 0..rows {
            for col in 0..cols {
                out[(row, col)] += *coefficient * matrix[(row, col)];
            }
        }
    }
    out
}

/// `𝒟_α(G a G b G)` by Leibniz, given `𝒟_αG = G h_α G` and `𝒟_α a`, `𝒟_α b`.
fn leibniz_five(
    g: &Mat<c64>,
    d_g: &Mat<c64>,
    a: &Mat<c64>,
    d_a: &Mat<c64>,
    b: &Mat<c64>,
    d_b: &Mat<c64>,
) -> Mat<c64> {
    let one = c64::new(1.0, 0.0);
    let t1 = mul(&mul(&mul(&mul(d_g, a), g), b), g);
    let t2 = mul(&mul(&mul(&mul(g, d_a), g), b), g);
    let t3 = mul(&mul(&mul(&mul(g, a), d_g), b), g);
    let t4 = mul(&mul(&mul(&mul(g, a), g), d_b), g);
    let t5 = mul(&mul(&mul(&mul(g, a), g), b), d_g);
    combine(&[(one, &t1), (one, &t2), (one, &t3), (one, &t4), (one, &t5)])
}

/// `(Tr G₁, Tr G₂)` of the star resolvent at one `z`, in the band basis.
///
/// From `G_⋆ ⋆ (z − H) = 1` order by order in `b`, with the EXACT star product
/// `M ⋆ N = Σ_n (ib)ⁿ/n! Σ_k C(n,k)(−1)^k (𝒟_x^{n−k}𝒟_y^k M)(𝒟_y^{n−k}𝒟_x^k N)`
/// (the binomial expansion of theory (16.3)'s phase), `𝒟(z − H) = −h`, and
/// Leibniz `𝒟(MN) = (𝒟M)N + M(𝒟N)`:
///
/// ```text
///   𝒟_α G = G h_α G ,   𝒟_α𝒟_β G = G h_α G h_β G + G h_β G h_α G + G h_αβ G ,
///   G₁ = i (G h_x G h_y G − G h_y G h_x G) ,
///   G₂ = { i[(𝒟_x G₁) h_y − (𝒟_y G₁) h_x]
///          − ½[(𝒟_x𝒟_x G) h_yy − 2(𝒟_x𝒟_y G) h_xy + (𝒟_y𝒟_y G) h_xx] } G .
/// ```
pub(super) fn star_resolvent_traces(
    energies: &[f64],
    z: c64,
    h: &[Mat<c64>; 2],
    h2: &[[Mat<c64>; 2]; 2],
) -> (c64, c64) {
    let n = energies.len();
    let mut g = Mat::<c64>::zeros(n, n);
    for index in 0..n {
        let denominator = z - c64::new(energies[index], 0.0);
        g[(index, index)] = c64::new(1.0, 0.0) / denominator;
    }
    let i = c64::new(0.0, 1.0);
    let one = c64::new(1.0, 0.0);
    let (hx, hy) = (&h[0], &h[1]);
    let (hxx, hxy, hyy) = (&h2[0][0], &h2[0][1], &h2[1][1]);
    let dg = [mul(&mul(&g, hx), &g), mul(&mul(&g, hy), &g)];
    let gxgyg = mul(&mul(&mul(&mul(&g, hx), &g), hy), &g);
    let gygxg = mul(&mul(&mul(&mul(&g, hy), &g), hx), &g);
    let g1 = combine(&[(i, &gxgyg), (-i, &gygxg)]);
    // 𝒟_α G₁ = i[𝒟_α(G h_x G h_y G) − 𝒟_α(G h_y G h_x G)].
    let d_g1 = |alpha: usize| -> Mat<c64> {
        let d_hx = &h2[alpha][0];
        let d_hy = &h2[alpha][1];
        let forward = leibniz_five(&g, &dg[alpha], hx, d_hx, hy, d_hy);
        let backward = leibniz_five(&g, &dg[alpha], hy, d_hy, hx, d_hx);
        combine(&[(i, &forward), (-i, &backward)])
    };
    let dxg1 = d_g1(0);
    let dyg1 = d_g1(1);
    let gxgxg = mul(&mul(&mul(&mul(&g, hx), &g), hx), &g);
    let gygyg = mul(&mul(&mul(&mul(&g, hy), &g), hy), &g);
    let two = c64::new(2.0, 0.0);
    let dxx_g = combine(&[(two, &gxgxg), (one, &mul(&mul(&g, hxx), &g))]);
    let dyy_g = combine(&[(two, &gygyg), (one, &mul(&mul(&g, hyy), &g))]);
    let dxy_g = combine(&[(one, &gxgyg), (one, &gygxg), (one, &mul(&mul(&g, hxy), &g))]);
    let first_bracket = combine(&[(i, &mul(&dxg1, hy)), (-i, &mul(&dyg1, hx))]);
    let second_bracket = combine(&[
        (one, &mul(&dxx_g, hyy)),
        (c64::new(-2.0, 0.0), &mul(&dxy_g, hxy)),
        (one, &mul(&dyy_g, hxx)),
    ]);
    let inner = combine(&[
        (one, &first_bracket),
        (c64::new(-0.5, 0.0), &second_bracket),
    ]);
    let g2 = mul(&inner, &g);
    (trace(&g1), trace(&g2))
}

fn star_product_warnings(intracell_connection: bool) -> Vec<String> {
    if intracell_connection {
        return Vec::new();
    }
    vec![
        "FALSIFIER: the intracell connection (tau_mu - tau_nu) was DROPPED from the covariant \
         derivative, which is the response of a model with every orbital at the cell origin, not \
         of this one"
            .to_string(),
    ]
}

/// [`star_product_magnetizability`] of a model with an overlap matrix.
///
/// The resolvent of the pencil `zS − H` has `z`-dependent derivative slots
/// that do not decay on an open contour, so this uses the closed contour of
/// [`crate::magnetic::commensurate::MagneticCell::frozen_peierls_response`].
#[allow(clippy::too_many_arguments)]
fn generalized_star_product(
    model: &TightBindingModel,
    sites: &[[f64; 3]],
    mesh: [usize; 3],
    points: &[[f64; 3]],
    occupied_bands: usize,
    chemical_potential: f64,
    nodes: usize,
    intracell_connection: bool,
) -> Result<StarProductMagnetizability> {
    use crate::magnetic::commensurate::{FrozenPeierlsOptions, MagneticCell};

    let lattice = model.lattice();
    let vectors = lattice.vectors();
    if vectors[0][2] != 0.0 || vectors[1][2] != 0.0 {
        return Err(GxtbError::InvalidInput(
            "the star-product field is along z, so the first two lattice vectors of a model with \
             an overlap matrix must lie in the xy plane"
                .to_string(),
        ));
    }
    let mut cells = Vec::with_capacity(model.translations.len());
    for translation in &model.translations {
        let cell: [f64; 3] = std::array::from_fn(|axis| {
            crate::molecule::dot(*translation, lattice.reciprocal()[axis]) / std::f64::consts::TAU
        });
        if cell
            .iter()
            .any(|value| (value - value.round()).abs() > 1.0e-9)
        {
            return Err(GxtbError::InvalidInput(format!(
                "the block translation {translation:?} is not a lattice translation"
            )));
        }
        cells.push(cell.map(|value| value.round() as i64));
    }
    let centres = if intracell_connection {
        sites.to_vec()
    } else {
        vec![[0.0; 3]; sites.len()]
    };
    let response = MagneticCell::new(
        lattice.clone(),
        centres,
        cells,
        model.hamiltonian.clone(),
        model.overlap.clone(),
        (0, 1),
    )?
    .frozen_peierls_response(FrozenPeierlsOptions {
        mesh,
        occupied_bands,
        chemical_potential: Some(chemical_potential),
        contour_nodes: nodes,
        contour_tolerance: 1.0e-9,
    })?;
    let mut minimum_gap = f64::INFINITY;
    for k in points {
        let energies = band_energies(model, *k)?;
        minimum_gap = minimum_gap.min(energies[occupied_bands] - energies[occupied_bands - 1]);
    }
    let area = model.cell_volume();
    let [omega_first, omega_second] = response.grand_potential_coefficients;
    let [particle_number_first, particle_number_second] = response.particle_coefficients;
    Ok(StarProductMagnetizability {
        chi_phi: -2.0 * std::f64::consts::PI * std::f64::consts::PI * omega_second
            / (area * area * sites.len() as f64),
        chi_zz_per_cell: response.magnetizability,
        magnetization_z: response.magnetization,
        omega_first,
        omega_second,
        particle_number_first,
        particle_number_second,
        imaginary_residual: response.imaginary_residual,
        minimum_gap,
        k_points: points.len(),
        quadrature_nodes: 2 * nodes,
        intracell_connection,
        converged: response.contour_converged,
        warnings: star_product_warnings(intracell_connection),
        provenance: Provenance::Analytic,
    })
}

/// The magnetizability and orbital magnetization of a non-interacting
/// point-orbital model from the covariant k-space star-product
/// expansion — §8.6 step 1's k-space side (theory (16.3)–(16.6), §16.4).
///
/// # What is assembled
///
/// `Ω(B) = (1/2πi)∮ (z − μ) Tr G_⋆(z) dz` per cell, the contour enclosing the
/// occupied spectrum at every `k`, taken as the vertical line `Re z = μ` in the
/// gap closed on the left: `Ω_j = (1/2π)∫ (iy) Tr G_j(μ + iy) dy`, mapped to
/// `y = w t/(1 − t²)` and Gauss–Legendre in `t` (every `Ω_j` integrand with
/// `j ≥ 1` decays at least as `y⁻²`, which the map turns into a smooth
/// endpoint). The star resolvent `G_j` is the closed form below, obtained from
/// `G_⋆ ⋆ (z − H) = 1` order by order in `b` with the EXACT star product
/// `M ⋆ N = Σ_n (ib)ⁿ/n! Σ_k C(n,k)(−1)^k (𝒟_x^{n−k}𝒟_y^k M)(𝒟_y^{n−k}𝒟_x^k N)`
/// (the binomial expansion of theory (16.3)'s phase), `𝒟(z − H) = −h` and
/// Leibniz:
///
/// ```text
///   𝒟_α G = G h_α G ,   𝒟_α𝒟_β G = G h_α G h_β G + G h_β G h_α G + G h_αβ G ,
///   G₁ = i (G h_x G h_y G − G h_y G h_x G) ,
///   G₂ = { i[(𝒟_x G₁) h_y − (𝒟_y G₁) h_x]
///          − ½[(𝒟_x𝒟_x G) h_yy − 2(𝒟_x𝒟_y G) h_xy + (𝒟_y𝒟_y G) h_xx] } G .
/// ```
///
/// Then, with `b = B/2c` and `B = 2πcφ/A`,
///
/// ```text
///   M_z = −Ω₁/(2cA),   χ_zz = −Ω₂/(2c²),   χ_φ(site) = −2π²Ω₂/(A² n_sites),
///   N_j = (1/2π)∫ Tr G_j(μ + iy) dy     (N₁ = C·A/π by Streda; N₂ = 0 at C = 0).
/// ```
///
/// # Scope, and what this does and does not certify
///
/// This is the covariant machinery the GZ-X programme rests on — the exact
/// star product with the intracell connection `(τ_μ − τ_ν)` inside `𝒟`, on the
/// k stack — at `K = 0`, `S = 1`, point orbitals, where it is exact. It is the
/// resolvent form of the §16.2 star-product Lagrangian specialized to that
/// case, NOT a line-by-line transcription of (16.17)–(16.18) (whose general
/// terms stay OPEN 16.5(g)/(h)): the Hofstadter comparison certifies (16.3)–
/// (16.6) and the covariant `𝒟` on the k stack — §8.6 step 1 — and nothing about
/// the exchange kernel or g-xTB; those are gated on
/// [`crate::magnetic::periodic::periodic_susceptibility`].
///
/// A model with an overlap matrix uses the pencil `zS − H` and a closed
/// contour; `contour_scale` applies to the orthogonal case only. The field
/// enters through the phases of the site positions, so the position blocks
/// of the model are not used in either case.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for an empty mesh, fewer than 16 nodes, a
/// non-positive contour scale, `μ` outside the gap anywhere on the mesh, or an
/// overlap matrix on a lattice whose first two vectors leave the `xy` plane.
pub fn star_product_magnetizability(
    model: &TightBindingModel,
    sites: &[[f64; 3]],
    mesh: [usize; 3],
    occupied_bands: usize,
    chemical_potential: f64,
    quadrature_nodes: usize,
    contour_scale: f64,
    intracell_connection: bool,
) -> Result<StarProductMagnetizability> {
    let n = model.dimension();
    if sites.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "star-product magnetizability site list".to_string(),
            expected: format!("{n} sites"),
            actual: format!("{} sites", sites.len()),
        });
    }
    let orthogonal = model.translations.iter().enumerate().all(|(index, cell)| {
        let home = cell.iter().all(|v| *v == 0.0);
        (0..n).all(|row| {
            (0..n).all(|col| {
                let expected = if home && row == col { 1.0 } else { 0.0 };
                (model.overlap[index][(row, col)] - expected).norm() <= 1.0e-14
            })
        })
    });
    if quadrature_nodes < 16 {
        return Err(GxtbError::InvalidInput(format!(
            "the contour quadrature needs at least 16 nodes; got {quadrature_nodes}"
        )));
    }
    if !(contour_scale > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the contour scale must be positive; got {contour_scale}"
        )));
    }
    if occupied_bands == 0 || occupied_bands >= n {
        return Err(GxtbError::InvalidInput(format!(
            "the star-product magnetizability needs 1 ≤ N_occ < {n}; got {occupied_bands}"
        )));
    }
    let points = mesh_points(model.lattice(), mesh)?;
    if !orthogonal {
        return generalized_star_product(
            model,
            sites,
            mesh,
            &points,
            occupied_bands,
            chemical_potential,
            quadrature_nodes,
            intracell_connection,
        );
    }
    let (nodes, weights) = gauss_legendre(quadrature_nodes);
    let mut omega = [c64::new(0.0, 0.0); 2];
    let mut particles = [c64::new(0.0, 0.0); 2];
    let mut minimum_gap = f64::INFINITY;
    let mut margin = f64::INFINITY;
    for k in &points {
        let folded = model.fold(*k);
        let eigen = generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap)?;
        let energies = eigen.values;
        let vectors = eigen.vectors;
        minimum_gap = minimum_gap.min(energies[occupied_bands] - energies[occupied_bands - 1]);
        margin = margin
            .min(chemical_potential - energies[occupied_bands - 1])
            .min(energies[occupied_bands] - chemical_potential);
        let (first, second) =
            covariant_hamiltonian_derivatives(model, sites, *k, intracell_connection);
        let band = |matrix: &Mat<c64>| adjoint_mul(&vectors, &mul(matrix, &vectors));
        let h = [band(&first[0]), band(&first[1])];
        let h2 = [
            [band(&second[0][0]), band(&second[0][1])],
            [band(&second[1][0]), band(&second[1][1])],
        ];
        for (t, weight) in nodes.iter().zip(weights.iter()) {
            let denominator = 1.0 - t * t;
            let y = contour_scale * t / denominator;
            let jacobian = contour_scale * (1.0 + t * t) / (denominator * denominator);
            let z = c64::new(chemical_potential, y);
            let (trace_first, trace_second) = star_resolvent_traces(&energies, z, &h, &h2);
            let lever = c64::new(0.0, y);
            let scale = c64::new(weight * jacobian / std::f64::consts::TAU, 0.0);
            omega[0] += scale * lever * trace_first;
            omega[1] += scale * lever * trace_second;
            particles[0] += scale * trace_first;
            particles[1] += scale * trace_second;
        }
    }
    if !(margin > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the contour line Re z = mu = {chemical_potential} crosses the spectrum somewhere on \
             the mesh (margin {margin:.3e}): it must lie in the INDIRECT gap"
        )));
    }
    let count = points.len() as f64;
    for value in omega.iter_mut().chain(particles.iter_mut()) {
        *value /= c64::new(count, 0.0);
    }
    let imaginary_residual = omega
        .iter()
        .chain(particles.iter())
        .fold(0.0_f64, |acc, v| acc.max(v.im.abs()));
    let area = model.cell_volume();
    let sites_per_cell = n as f64;
    let c = SPEED_OF_LIGHT_AU;
    let chi_phi = -2.0 * std::f64::consts::PI * std::f64::consts::PI * omega[1].re
        / (area * area * sites_per_cell);
    let warnings = star_product_warnings(intracell_connection);
    Ok(StarProductMagnetizability {
        chi_phi,
        chi_zz_per_cell: -omega[1].re / (2.0 * c * c),
        magnetization_z: -omega[0].re / (2.0 * c * area),
        omega_first: omega[0].re,
        omega_second: omega[1].re,
        particle_number_first: particles[0].re,
        particle_number_second: particles[1].re,
        imaginary_residual,
        minimum_gap,
        k_points: points.len(),
        quadrature_nodes,
        intracell_connection,
        converged: true,
        warnings,
        provenance: Provenance::Analytic,
    })
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The Haldane model (honeycomb, complex next-nearest-neighbour hopping) — the
/// design §8.4 Chern fixture.
///
/// `t1` nearest-neighbour, `t2` next-nearest-neighbour carrying `±phase_angle`
/// (`+` for the A sublattice hopping along `+b_i`), staggered on-site `±mass`.
/// The closed form the gates use: the gap closes at `K`/`K′` when
/// `|mass| = 3√3 t2 |sin phase_angle|`, so `|C| = 1` below that and `C = 0`
/// above it.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] propagated from [`Lattice::new`] /
/// [`PeierlsLattice::new`].
pub fn haldane_lattice(t1: f64, t2: f64, phase_angle: f64, mass: f64) -> Result<PeierlsLattice> {
    let root3 = 3.0_f64.sqrt();
    // a₁ carries the NEGATIVE y component so that det A > 0: `Lattice::new`
    // rejects a left-handed cell, and the honeycomb's usual textbook ordering
    // is left-handed in this row convention.
    let lattice = Lattice::new([
        [1.5, -0.5 * root3, 0.0],
        [1.5, 0.5 * root3, 0.0],
        [0.0, 0.0, 1.0],
    ])?;
    let sites = vec![
        PeierlsSite {
            position: [0.0, 0.0, 0.0],
            onsite: mass,
        },
        PeierlsSite {
            position: [1.0, 0.0, 0.0],
            onsite: -mass,
        },
    ];
    let mut bonds = Vec::new();
    // Nearest neighbours: ⟨A,0|H|B,T⟩ for T ∈ {0, −a₂, −a₁}.
    for translation in [[0, 0, 0], [0, -1, 0], [-1, 0, 0]] {
        bonds.push(PeierlsBond {
            to: 0,
            from: 1,
            translation,
            amplitude: c64::new(t1, 0.0),
        });
    }
    // Next-nearest neighbours. With `b₁ = (0,√3)`, `b₂ = (−3/2,−√3/2)`,
    // `b₃ = (3/2,−√3/2)`, the A hop with DISPLACEMENT `+b_i` is `⟨A,0|H|A,T⟩`
    // at `T = −b_i`, i.e. `T ∈ {(1,−1), (0,1), (−1,0)}` in the a₁/a₂ basis
    // above; B carries the conjugate phase.
    let forward = c64::new(t2 * phase_angle.cos(), t2 * phase_angle.sin());
    for translation in [[1, -1, 0], [0, 1, 0], [-1, 0, 0]] {
        bonds.push(PeierlsBond {
            to: 0,
            from: 0,
            translation,
            amplitude: forward,
        });
        bonds.push(PeierlsBond {
            to: 1,
            from: 1,
            translation,
            amplitude: forward.conj(),
        });
    }
    PeierlsLattice::new(lattice, sites, bonds)
}

/// Two decoupled Haldane copies with different masses — the fixture with TWO
/// occupied bands, so the occupied-space gauge group is a genuine
/// non-abelian `U(2)` rather than a phase.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] propagated from the constructors.
pub fn doubled_haldane_lattice(
    t1: f64,
    t2: f64,
    phase_angle: f64,
    first_mass: f64,
    second_mass: f64,
) -> Result<PeierlsLattice> {
    let first = haldane_lattice(t1, t2, phase_angle, first_mass)?;
    let second = haldane_lattice(t1, t2, phase_angle, second_mass)?;
    let offset = first.site_count();
    let mut sites = first.sites.clone();
    for site in &second.sites {
        // A tiny in-plane displacement keeps the two copies distinguishable in
        // the position operator without coupling them (there is no bond
        // between the copies, so the spectrum is the direct sum exactly).
        sites.push(PeierlsSite {
            position: [site.position[0] + 0.21, site.position[1], site.position[2]],
            onsite: site.onsite,
        });
    }
    let mut bonds = first.bonds.clone();
    for bond in &second.bonds {
        bonds.push(PeierlsBond {
            to: bond.to + offset,
            from: bond.from + offset,
            translation: bond.translation,
            amplitude: bond.amplitude,
        });
    }
    PeierlsLattice::new(first.lattice.clone(), sites, bonds)
}

/// The gapped two-sublattice checkerboard of theory §16.4 — the Hofstadter
/// fixture.
///
/// A square Bravais cell with two POINT orbitals at `(0,0)` and `(offset,0)`,
/// staggered on-site `±delta`, `−t` between the sublattices along `x` (two
/// bonds per cell) and `−s` WITHIN each sublattice along `y`.
///
/// Three properties are deliberate, and each is a trap theory §16.4 names:
///
/// 1. **Gapped — INDIRECTLY.** `ε_±(k) = −2s cos k_y ± sqrt(Δ² + t²|1 + e^{−ik_x}|²)`,
///    so the DIRECT gap is `2 sqrt(Δ² + …) ≥ 2Δ` everywhere, but the indirect
///    gap is `2(Δ − 2s)` and the model is a METAL once `2s > Δ` — with a
///    perfectly healthy direct gap the whole time. Choose `Δ > 2s`;
///    [`harper_energy`] measures the indirect gap and refuses otherwise. A
///    single-band square lattice is excluded for a different reason: metallic
///    at partial filling (dHvA oscillations ⇒ `∂²E/∂φ²|₀` undefined) and
///    vacuous at full filling (`E = Tr H = 0`).
/// 2. **`s ≠ 0` is not optional.** In the Landau gauge the Peierls phase is
///    `2πφ x̄ Δy`; with no `Δy ≠ 0` bond there is NO phase anywhere,
///    `E(φ) ≡ E(0)`, and `χ_φ = 0` VACUOUSLY. The `y` hopping is what makes
///    the fixture measure anything at all.
/// 3. **Both sublattices sit at `y = 0`.** The `q`-column magnetic supercell
///    is periodic only when `p·Δy ∈ ℤ` for every bond; the half-integer `y`
///    offsets of the geometric checkerboard break that at odd `p`, and
///    [`harper_energy`] then refuses by name instead of absorbing it.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] propagated from the constructors.
pub fn checkerboard_lattice(t: f64, s: f64, delta: f64, offset: f64) -> Result<PeierlsLattice> {
    let lattice = Lattice::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])?;
    let sites = vec![
        PeierlsSite {
            position: [0.0, 0.0, 0.0],
            onsite: delta,
        },
        PeierlsSite {
            position: [offset, 0.0, 0.0],
            onsite: -delta,
        },
    ];
    let bonds = vec![
        PeierlsBond {
            to: 0,
            from: 1,
            translation: [0, 0, 0],
            amplitude: c64::new(-t, 0.0),
        },
        PeierlsBond {
            to: 0,
            from: 1,
            translation: [-1, 0, 0],
            amplitude: c64::new(-t, 0.0),
        },
        PeierlsBond {
            to: 0,
            from: 0,
            translation: [0, 1, 0],
            amplitude: c64::new(-s, 0.0),
        },
        PeierlsBond {
            to: 1,
            from: 1,
            translation: [0, 1, 0],
            amplitude: c64::new(-s, 0.0),
        },
    ];
    PeierlsLattice::new(lattice, sites, bonds)
}

/// A three-site flux triangle in a large box — the ISOLATED-cluster fixture
/// for [`cluster_orbital_moment`].
///
/// Three point orbitals on a triangle with hopping `t·e^{iθ/3}` around the
/// loop, so the enclosed phase is `θ`. Two sites cannot work: the phase of a
/// single bond is a site gauge and `m ≡ 0`. No inter-cell bond is listed, so
/// the k-space evaluator sees exactly the isolated cluster and the comparison
/// is an identity rather than a `1/L` limit.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] propagated from the constructors.
pub fn flux_triangle(box_length: f64, hopping: f64, loop_phase: f64) -> Result<PeierlsLattice> {
    let lattice = Lattice::new([
        [box_length, 0.0, 0.0],
        [0.0, box_length, 0.0],
        [0.0, 0.0, box_length],
    ])?;
    let radius = 1.3;
    let mut sites = Vec::with_capacity(3);
    for index in 0..3 {
        let angle = std::f64::consts::TAU * index as f64 / 3.0;
        sites.push(PeierlsSite {
            position: [radius * angle.cos(), radius * angle.sin(), 0.0],
            onsite: 0.15 * index as f64,
        });
    }
    let leg = c64::new(
        hopping * (loop_phase / 3.0).cos(),
        hopping * (loop_phase / 3.0).sin(),
    );
    let bonds = vec![
        PeierlsBond {
            to: 0,
            from: 2,
            translation: [0, 0, 0],
            amplitude: leg,
        },
        PeierlsBond {
            to: 1,
            from: 0,
            translation: [0, 0, 0],
            amplitude: leg,
        },
        PeierlsBond {
            to: 2,
            from: 1,
            translation: [0, 0, 0],
            amplitude: leg,
        },
    ];
    PeierlsLattice::new(lattice, sites, bonds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn haldane_topological() -> PeierlsLattice {
        haldane_lattice(1.0, 0.15, std::f64::consts::FRAC_PI_2, 0.3).expect("Haldane lattice")
    }

    /// `Δ = 1.2 > 2s = 0.6`: an INDIRECT insulator, which is what theory
    /// §16.4 needs, with `s ≠ 0` so the Landau-gauge phases exist at all.
    fn checkerboard_fixture() -> PeierlsLattice {
        checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard")
    }

    /// CONV-POS is an identity for point orbitals — checked, not assumed,
    /// because the whole evaluator presumes it.
    #[test]
    fn the_point_orbital_input_satisfies_conv_pos_exactly() {
        let lattice = haldane_topological();
        let model = lattice.zero_field_model().expect("model");
        for k in [[0.0, 0.0, 0.0], [0.37, -0.91, 0.13]] {
            let residual = model.position_identity_residual(k);
            assert!(
                residual <= 1.0e-14,
                "CONV-POS residual {residual:.3e} at {k:?}"
            );
        }
    }

    /// A REAL `H(T)` (time-reversal symmetric) gives `M = 0` — the identity
    /// `magnetic::periodic` asserts for every g-xTB state, measured here on an
    /// evaluator that could in principle return something else.
    #[test]
    fn a_time_reversal_symmetric_model_has_zero_orbital_magnetization() {
        let lattice = haldane_lattice(1.0, 0.15, 0.0, 0.3).expect("Haldane at zero phase");
        let model = lattice.zero_field_model().expect("model");
        // At phase 0 the next-nearest hopping is real, so `2t2 Σ cos(k·b_i)`
        // shifts BOTH bands and mid-gap is not zero: take mu from the spectrum.
        let chemical_potential =
            in_gap_chemical_potential(&model, [12, 12, 1], 1).expect("in-gap mu");
        let result = orbital_magnetization_tb(&model, [12, 12, 1], 1, chemical_potential, None)
            .expect("evaluator");
        let worst = result
            .magnetization
            .iter()
            .chain(result.dm_dmu.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            worst <= 1.0e-14,
            "a real H(T) must give M = 0 exactly; got {:?} / {:?}",
            result.magnetization,
            result.dm_dmu
        );
        assert!(result.minimum_gap > 0.5, "gap {}", result.minimum_gap);
    }

    /// The isolated-cluster closed form: `V·M = m` EXACTLY.
    #[test]
    fn the_isolated_cluster_reproduces_the_closed_form_moment() {
        let lattice = flux_triangle(30.0, 0.8, 1.1).expect("triangle");
        let model = lattice.zero_field_model().expect("model");
        let folded = model.fold([0.0; 3]);
        let eigen =
            generalized_hermitian_eigen(&folded.hamiltonian, &folded.overlap).expect("eigen");
        let chemical_potential = 0.5 * (eigen.values[0] + eigen.values[1]);
        let density = cluster_density(&model, 1).expect("density");
        let closed_form =
            cluster_orbital_moment(&folded.hamiltonian, &density, &lattice.site_positions())
                .expect("closed form");
        let evaluated = orbital_magnetization_tb(&model, [1, 1, 1], 1, chemical_potential, None)
            .expect("evaluator");
        let volume = model.cell_volume();
        assert!(
            closed_form[2].abs() > 1.0e-3,
            "the fixture must carry a resolvable moment; got {}",
            closed_form[2]
        );
        let difference = (evaluated.magnetization[2] * volume - closed_form[2]).abs();
        assert!(
            difference <= 1.0e-12 * closed_form[2].abs(),
            "V*M = {} vs closed form {} (difference {difference:.3e})",
            evaluated.magnetization[2] * volume,
            closed_form[2]
        );
    }

    /// The checkerboard fixture is gapped and `E(φ)` is even in `φ`.
    #[test]
    fn the_checkerboard_flux_energy_is_even() {
        let lattice = checkerboard_fixture();
        let plus = harper_energy(&lattice, 1, 8, 1, [16, 16, 1]).expect("E(+1/8)");
        let minus = harper_energy(&lattice, -1, 8, 1, [16, 16, 1]).expect("E(-1/8)");
        assert!(plus.principal_gap > 0.5, "gap {}", plus.principal_gap);
        let difference = (plus.energy_per_site - minus.energy_per_site).abs();
        assert!(
            difference <= 1.0e-13,
            "E(phi) must be even in phi; |E(+1/8) - E(-1/8)| = {difference:.3e}"
        );
    }

    /// A model with overlap against the band energy of the same crystal at
    /// finite commensurate flux, where metric and Hamiltonian carry phases.
    #[test]
    fn the_star_product_of_a_model_with_overlap_matches_finite_flux() {
        use crate::magnetic::commensurate::{
            CommensurateFlux, FluxRequest, MagneticCell, MagneticSupercell,
        };
        let lattice = checkerboard_fixture();
        let bare = lattice.zero_field_model().expect("model");
        // An overlap proportional to the hopping of each bond.
        let overlap: Vec<Mat<c64>> = bare
            .hamiltonian
            .iter()
            .zip(&bare.overlap)
            .map(|(h, s)| {
                Mat::from_fn(2, 2, |i, j| {
                    if s[(i, j)] == c64::new(1.0, 0.0) {
                        s[(i, j)]
                    } else {
                        h[(i, j)] * -0.06
                    }
                })
            })
            .collect();
        let model = TightBindingModel::new(
            bare.lattice.clone(),
            bare.translations.clone(),
            bare.hamiltonian.clone(),
            overlap,
            bare.position.clone(),
        )
        .expect("model with overlap");
        let sites = lattice.site_positions();
        let mu = in_gap_chemical_potential(&model, [24, 24, 1], 1).expect("gap");
        let star = star_product_magnetizability(&model, &sites, [24, 24, 1], 1, mu, 256, 1.0, true)
            .expect("star product");
        println!(
            "contour converged {}, N₂ {:.2e}, imaginary {:.2e}",
            star.converged, star.particle_number_second, star.imaginary_residual
        );
        assert!(star.converged && star.particle_number_second.abs() < 1e-9);

        let cells = lattice.integer_blocks().0;
        let magnetic = MagneticCell::new(
            model.lattice.clone(),
            sites,
            cells,
            model.hamiltonian.clone(),
            model.overlap.clone(),
            (0, 1),
        )
        .expect("magnetic cell");
        let energy = |q: usize| {
            let area = magnetic.cell_area();
            let flux = if q == 0 {
                CommensurateFlux::zero(area)
            } else {
                FluxRequest::Fraction {
                    numerator: 1,
                    denominator: q,
                }
                .resolve(area, q, 1e-12)
                .expect("flux")
            };
            let supercell = MagneticSupercell::new(&magnetic, flux);
            let columns = q.max(1);
            let mesh = [if q == 0 { 48 } else { 48 / columns }, 48];
            let mut total = 0.0;
            for a in 0..mesh[0] {
                for b in 0..mesh[1] {
                    let k = [a as f64 / mesh[0] as f64, b as f64 / mesh[1] as f64, 0.0];
                    let bands = supercell.solve_at(k).expect("bands").values;
                    total += bands[..columns].iter().sum::<f64>();
                }
            }
            total / (mesh[0] * mesh[1] * columns) as f64
        };
        let zero = energy(0);
        // `−2ΔE/φ²` at three fluxes, extrapolated in `φ²`.
        let raw = [8usize, 12, 16].map(|q| -2.0 * (energy(q) - zero) * (q * q) as f64);
        let x = [8.0f64, 12.0, 16.0].map(|q| 1.0 / (q * q));
        let mut extrapolated = 0.0;
        for i in 0..3 {
            let mut weight = 1.0;
            for j in 0..3 {
                if i != j {
                    weight *= x[j] / (x[j] - x[i]);
                }
            }
            extrapolated += weight * raw[i];
        }
        let per_site = extrapolated / 2.0;
        let error = (star.chi_phi - per_site).abs();
        println!(
            "checkerboard with overlap: star {:.10e}, flux {per_site:.10e} from {raw:?}, \
             error {error:.2e}",
            star.chi_phi
        );
        assert!(error < 1e-4 * star.chi_phi.abs());
    }

    /// A model whose indirect gap is closed while its DIRECT gap is wide open
    /// is refused: `2s > Δ` makes the checkerboard a metal at half filling.
    ///
    /// Checked at `p = 0`, because that is the flux the whole `D_q` ladder
    /// subtracts against — and because a FINITE flux can Landau-quantize the
    /// `y` dispersion enough to open a gap that `φ = 0` does not have, so a
    /// test at `p = 1` would measure the wrong thing (measured here: the same
    /// metallic model reports a 4.1e-1 gap at `φ = 1/4`).
    #[test]
    fn a_direct_gap_does_not_buy_an_insulating_filling() {
        let metal = checkerboard_lattice(1.0, 0.6, 0.6, 0.5).expect("checkerboard");
        let error = harper_energy(&metal, 0, 4, 1, [8, 8, 1]).unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected InvalidInput, got {error:?}");
        };
        assert!(message.contains("INDIRECT"), "unexpected message {message}");
        // And the k-space side refuses the same filling by the same criterion.
        let model = metal.zero_field_model().expect("model");
        let refusal = in_gap_chemical_potential(&model, [8, 8, 1], 1).unwrap_err();
        let GxtbError::InvalidInput(message) = &refusal else {
            panic!("expected InvalidInput, got {refusal:?}");
        };
        assert!(message.contains("metallic"), "unexpected message {message}");
    }

    /// A half-integer `y` offset on a bond that ALSO crosses a cell boundary
    /// makes the `q`-column Landau gauge non-periodic at odd `p`; the builder
    /// refuses by name instead of absorbing the `e^{iπp}` defect.
    #[test]
    fn a_non_periodic_landau_gauge_is_refused_by_name() {
        let lattice =
            Lattice::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).expect("lattice");
        let sites = vec![
            PeierlsSite {
                position: [0.0, 0.0, 0.0],
                onsite: 1.2,
            },
            PeierlsSite {
                position: [0.5, 0.5, 0.0],
                onsite: -1.2,
            },
        ];
        let bonds = vec![
            PeierlsBond {
                to: 0,
                from: 1,
                translation: [0, 0, 0],
                amplitude: c64::new(-1.0, 0.0),
            },
            // T₁ = −1 AND Δy = −½: the wrap and the half-integer y-offset have
            // to MEET for the defect to exist.
            PeierlsBond {
                to: 0,
                from: 1,
                translation: [-1, 0, 0],
                amplitude: c64::new(-1.0, 0.0),
            },
        ];
        let geometric = PeierlsLattice::new(lattice, sites, bonds).expect("lattice");
        let error = harper_energy(&geometric, 1, 4, 1, [8, 8, 1]).unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected InvalidInput, got {error:?}");
        };
        assert!(
            message.contains("Hermitian"),
            "unexpected message {message}"
        );
    }
}
