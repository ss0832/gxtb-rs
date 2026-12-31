// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The q-phased home-row block family (design §3): the ONE type that spells
//! `e^{±iq·T}`, so the convention cannot be written two ways.
//!
//! # The object
//!
//! A q-modulated supercell quantity `X` (a density image, a Fock response, a
//! perturbation) is determined by its HOME-ROW blocks `X(T) = X_{(0μ),(Tν)}`
//! together with the row-cell modulation of `CONV-ROWMOD`,
//!
//! ```text
//!   X_{(Lμ),(L+Tν)} = e^{iq·L} X(T)_{μν}                       (modulate)
//! ```
//!
//! Its Bloch block is the `(k+q, k)` matrix `X_q(k) = Σ_T X(T) e^{ik·T}`
//! (`CONV-BLOCH`, [`PhasedHomeRow::fold`]) with the inverse
//! `X(T) = Σ_k w_k e^{−ik·T} X_q(k)` ([`PhasedHomeRow::from_bloch_stack`]).
//! Every phase this type produces comes from [`PhasedLayout::phase`]
//! (`e^{+iq·T_cell}`) or [`PhasedLayout::bloch_phase`] (`e^{+ik·T_cell}`).
//!
//! # The two places the phase matters (design §3 traps 2 and 3, the phase sign of the dual population)
//!
//! - **The transposed partner.** The entry `X_{(Tν),(0μ)}` lives in row cell
//!   `T`, so it is `e^{+iq·T} X(−T)_{νμ}` — [`PhasedHomeRow::q_partner`]. The
//!   symmetrized dual population of design §3,
//!   `δpop_s = Σ_{μ∈s} Σ_T Σ_ν ½[X(T)_{μν} + e^{+iq·T} X(−T)_{νμ}] S(T)_{μν}`,
//!   is [`PhasedHomeRow::dual_population`]; a q-modulated supercell operator
//!   is complex SYMMETRIC (the sector every Hermitian perturbation's response
//!   lives in) exactly when `X = q_partner(X)`
//!   ([`PhasedHomeRow::q_symmetry_defect`]).
//! - **The column cell of the AO map.** A shell potential `δv_{(Lν)} =
//!   e^{iq·L} δv_ν` maps to `δF(T)_{μν} = ±½(δv_{s(μ)} + e^{+iq·T} δv_{s(ν)})
//!   S(T)_{μν}` (`CONV-COLPHASE`, [`PhasedHomeRow::shell_potential_map`]): the
//!   row AO sits in the home cell, the column AO in cell `T`.
//!
//! Both are invisible at `q = 0` and `q = ½` (every phase is `±1`), which is
//! why the tests below run on a `[4,1,1]` torus at `q = ¼` and tie each
//! operation to the corresponding PRODUCTION supercell operation on the
//! modulated matrix (design §15(d)); the inverse-transform identity over the q
//! grid is the one that would have caught the earlier conjugation bug.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::dot;

/// Cell-major index arithmetic on the BvK torus (the lexicographic order of
/// `crate::phonon::supercell::build_supercell`: `(c1·n2 + c2)·n3 + c3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Torus {
    factors: [usize; 3],
}

impl Torus {
    /// A torus with the given replication counts (each positive).
    pub fn new(factors: [usize; 3]) -> Result<Self> {
        if factors.contains(&0) {
            return Err(GxtbError::InvalidInput(format!(
                "a BvK torus needs positive replication counts, got {factors:?}"
            )));
        }
        Ok(Self { factors })
    }

    /// The replication counts.
    pub fn factors(&self) -> [usize; 3] {
        self.factors
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.factors.iter().product()
    }

    /// Integer cell coordinates of a linear index.
    pub fn indices(&self, cell: usize) -> [usize; 3] {
        let n3 = cell % self.factors[2];
        let n2 = (cell / self.factors[2]) % self.factors[1];
        let n1 = cell / (self.factors[1] * self.factors[2]);
        [n1, n2, n3]
    }

    /// Linear index of integer cell coordinates (already inside the torus).
    pub fn index(&self, components: [usize; 3]) -> usize {
        (components[0] * self.factors[1] + components[1]) * self.factors[2] + components[2]
    }

    fn combine(&self, a: usize, b: usize, sign: i64) -> usize {
        let ia = self.indices(a);
        let ib = self.indices(b);
        let mut out = [0usize; 3];
        for axis in 0..3 {
            let n = self.factors[axis] as i64;
            out[axis] = (ia[axis] as i64 + sign * ib[axis] as i64).rem_euclid(n) as usize;
        }
        self.index(out)
    }

    /// Index of `T_a + T_b`.
    pub fn add(&self, a: usize, b: usize) -> usize {
        self.combine(a, b, 1)
    }

    /// Index of `T_a − T_b`.
    pub fn sub(&self, a: usize, b: usize) -> usize {
        self.combine(a, b, -1)
    }

    /// Index of `−T_a`.
    pub fn negate(&self, a: usize) -> usize {
        self.sub(0, a)
    }
}

/// What every phased family on one torus shares: the torus, its Cartesian
/// translations (cell-major, `T_0 = 0`), the wavevector `q` and the block size.
#[derive(Clone, Debug)]
pub struct PhasedLayout {
    torus: Torus,
    translations: Vec<[f64; 3]>,
    q_fractional: [f64; 3],
    q_cartesian: [f64; 3],
    nao: usize,
}

impl PhasedLayout {
    /// Validate and build. `translations` must be the cell-major Cartesian
    /// translations of `torus` (one per cell, the first zero); `q_cartesian`
    /// must be the Cartesian image of `q_fractional` (the caller converts with
    /// the PRIMITIVE reciprocal — `BlochGroundState::cartesian_q`).
    pub fn new(
        torus: Torus,
        translations: Vec<[f64; 3]>,
        q_fractional: [f64; 3],
        q_cartesian: [f64; 3],
        nao: usize,
    ) -> Result<Self> {
        if translations.len() != torus.cells() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased layout translations".to_string(),
                expected: format!("{} cell translations", torus.cells()),
                actual: format!("{}", translations.len()),
            });
        }
        if translations
            .iter()
            .flatten()
            .chain(q_fractional.iter())
            .chain(q_cartesian.iter())
            .any(|value| !value.is_finite())
        {
            return Err(GxtbError::InvalidInput(
                "phased layout: non-finite translation or q".to_string(),
            ));
        }
        if translations[0] != [0.0, 0.0, 0.0] {
            return Err(GxtbError::InvalidInput(format!(
                "phased layout: the first translation must be the home cell, got {:?}",
                translations[0]
            )));
        }
        if nao == 0 {
            return Err(GxtbError::InvalidInput(
                "phased layout: empty AO block".to_string(),
            ));
        }
        Ok(Self {
            torus,
            translations,
            q_fractional,
            q_cartesian,
            nao,
        })
    }

    /// The torus.
    pub fn torus(&self) -> Torus {
        self.torus
    }
    /// Number of cells / blocks.
    pub fn cells(&self) -> usize {
        self.torus.cells()
    }
    /// Cartesian translations, cell-major.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }
    /// Fractional `q` (primitive reciprocal units).
    pub fn q_fractional(&self) -> [f64; 3] {
        self.q_fractional
    }
    /// Cartesian `q`.
    pub fn q_cartesian(&self) -> [f64; 3] {
        self.q_cartesian
    }
    /// Block size (AOs per primitive cell).
    pub fn nao(&self) -> usize {
        self.nao
    }
    /// Whether every phase is exactly 1 (`q = 0`).
    pub fn is_gamma(&self) -> bool {
        self.q_cartesian == [0.0, 0.0, 0.0]
    }

    /// **The phase.** `e^{+iq·T_cell}` — the row-cell modulation of
    /// `CONV-ROWMOD` and the column-cell phase of `CONV-COLPHASE` are the same
    /// number; this is the only function that forms it.
    pub fn phase(&self, cell: usize) -> c64 {
        let angle = dot(self.q_cartesian, self.translations[cell]);
        crate::periodic::complex::unit_phase(angle)
    }

    /// `e^{+ik·T_cell}` — the `CONV-BLOCH` fold phase.
    pub fn bloch_phase(&self, k_cartesian: [f64; 3], cell: usize) -> c64 {
        let angle = dot(k_cartesian, self.translations[cell]);
        crate::periodic::complex::unit_phase(angle)
    }
}

/// A q-modulated quantity by its home-row blocks `X(T)`, split into real and
/// imaginary parts, on a [`PhasedLayout`].
#[derive(Clone, Debug)]
pub struct PhasedHomeRow {
    layout: PhasedLayout,
    re: Vec<Matrix>,
    im: Vec<Matrix>,
}

impl PhasedHomeRow {
    /// All-zero family.
    pub fn zeros(layout: &PhasedLayout) -> Self {
        let n = layout.nao();
        Self {
            layout: layout.clone(),
            re: vec![Matrix::zeros(n, n); layout.cells()],
            im: vec![Matrix::zeros(n, n); layout.cells()],
        }
    }

    /// A REAL family (imaginary part zero).
    pub fn from_real_blocks(layout: &PhasedLayout, blocks: Vec<Matrix>) -> Result<Self> {
        let n = layout.nao();
        let im = vec![Matrix::zeros(n, n); layout.cells()];
        Self::from_parts(layout, blocks, im)
    }

    /// From real and imaginary block lists.
    pub fn from_parts(layout: &PhasedLayout, re: Vec<Matrix>, im: Vec<Matrix>) -> Result<Self> {
        let n = layout.nao();
        if re.len() != layout.cells() || im.len() != layout.cells() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased home-row blocks".to_string(),
                expected: format!("{} blocks", layout.cells()),
                actual: format!("{} real / {} imaginary", re.len(), im.len()),
            });
        }
        for block in re.iter().chain(im.iter()) {
            if block.nrows() != n || block.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: "phased home-row block".to_string(),
                    expected: format!("{n}x{n}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        Ok(Self {
            layout: layout.clone(),
            re,
            im,
        })
    }

    /// The layout.
    pub fn layout(&self) -> &PhasedLayout {
        &self.layout
    }
    /// Real parts, cell-major.
    pub fn real(&self) -> &[Matrix] {
        &self.re
    }
    /// Imaginary parts, cell-major.
    pub fn imag(&self) -> &[Matrix] {
        &self.im
    }
    /// Block size.
    pub fn nao(&self) -> usize {
        self.layout.nao()
    }
    /// Number of blocks.
    pub fn cells(&self) -> usize {
        self.layout.cells()
    }

    /// `X(T_cell)_{ij}`.
    pub fn get(&self, cell: usize, i: usize, j: usize) -> c64 {
        c64::new(self.re[cell][(i, j)], self.im[cell][(i, j)])
    }
    /// `X(T_cell)_{ij} = v`.
    pub fn set(&mut self, cell: usize, i: usize, j: usize, v: c64) {
        self.re[cell][(i, j)] = v.re;
        self.im[cell][(i, j)] = v.im;
    }
    /// `X(T_cell)_{ij} += v`.
    pub fn add_at(&mut self, cell: usize, i: usize, j: usize, v: c64) {
        self.re[cell][(i, j)] += v.re;
        self.im[cell][(i, j)] += v.im;
    }

    /// `self += scale · other` (complex scale), block by block.
    pub fn add_scaled_assign(&mut self, other: &Self, scale: c64) -> Result<()> {
        if other.cells() != self.cells() || other.nao() != self.nao() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased family addition".to_string(),
                expected: format!("{} blocks of {}", self.cells(), self.nao()),
                actual: format!("{} blocks of {}", other.cells(), other.nao()),
            });
        }
        let n = self.nao();
        for cell in 0..self.cells() {
            for i in 0..n {
                for j in 0..n {
                    let value = scale * other.get(cell, i, j);
                    self.re[cell][(i, j)] += value.re;
                    self.im[cell][(i, j)] += value.im;
                }
            }
        }
        Ok(())
    }

    /// `self *= scale` (complex).
    pub fn scale_assign(&mut self, scale: c64) {
        let n = self.nao();
        for cell in 0..self.cells() {
            for i in 0..n {
                for j in 0..n {
                    let value = scale * self.get(cell, i, j);
                    self.re[cell][(i, j)] = value.re;
                    self.im[cell][(i, j)] = value.im;
                }
            }
        }
    }

    /// Largest `|X(T)_{ij}|` (complex modulus) over all blocks; NaN-latching.
    pub fn max_abs(&self) -> f64 {
        let mut worst = 0.0f64;
        let n = self.nao();
        for cell in 0..self.cells() {
            for i in 0..n {
                for j in 0..n {
                    let value = self.get(cell, i, j).norm();
                    if value.total_cmp(&worst).is_gt() {
                        worst = value;
                    }
                }
            }
        }
        worst
    }

    /// Largest `|Im X(T)_{ij}|`; NaN-latching.
    pub fn max_imag(&self) -> f64 {
        let mut worst = 0.0f64;
        for block in &self.im {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    let value = block[(i, j)].abs();
                    if value.total_cmp(&worst).is_gt() {
                        worst = value;
                    }
                }
            }
        }
        worst
    }

    /// Whether any entry is non-finite.
    pub fn has_non_finite(&self) -> bool {
        self.re
            .iter()
            .chain(self.im.iter())
            .any(|block| block.data().iter().any(|value| !value.is_finite()))
    }

    /// Bloch fold `X_q(k) = Σ_T X(T) e^{+ik·T}` (`CONV-BLOCH`): the `(k+q, k)`
    /// block at Cartesian `k`.
    pub fn fold(&self, k_cartesian: [f64; 3]) -> Mat<c64> {
        let n = self.nao();
        let mut folded = Mat::<c64>::zeros(n, n);
        for cell in 0..self.cells() {
            let phase = self.layout.bloch_phase(k_cartesian, cell);
            let (re, im) = (&self.re[cell], &self.im[cell]);
            for i in 0..n {
                for j in 0..n {
                    folded[(i, j)] += phase * c64::new(re[(i, j)], im[(i, j)]);
                }
            }
        }
        folded
    }

    /// The inverse fold over a k stack, `X(T) = Σ_k e^{−ik·T} X_k`, with the
    /// Brillouin-zone weights ALREADY inside the blocks `X_k` (the solver's
    /// convention for a density image). On the full BvK grid this inverts
    /// [`Self::fold`] exactly when the `X_k` are `w_k X_q(k)`.
    pub fn from_bloch_stack(
        layout: &PhasedLayout,
        blocks: &[Mat<c64>],
        k_cartesian: &[[f64; 3]],
    ) -> Result<Self> {
        if blocks.len() != k_cartesian.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased inverse fold".to_string(),
                expected: format!("{} k points", k_cartesian.len()),
                actual: format!("{} blocks", blocks.len()),
            });
        }
        let n = layout.nao();
        for block in blocks {
            if block.nrows() != n || block.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: "phased inverse fold block".to_string(),
                    expected: format!("{n}x{n}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let mut out = Self::zeros(layout);
        for cell in 0..layout.cells() {
            for (block, &k) in blocks.iter().zip(k_cartesian.iter()) {
                let phase = layout.bloch_phase(k, cell).conj();
                for i in 0..n {
                    for j in 0..n {
                        let value = phase * block[(i, j)];
                        out.re[cell][(i, j)] += value.re;
                        out.im[cell][(i, j)] += value.im;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The transposed partner of a q-modulated operator, restricted to the
    /// home rows (design §3, `CONV-ROWMOD`): `Y(T)_{μν} = X_{(Tν),(0μ)} =
    /// e^{+iq·T} X(−T)_{νμ}`. An involution. `X` is complex SYMMETRIC as a
    /// supercell matrix iff `X = q_partner(X)`.
    pub fn q_partner(&self) -> Self {
        let n = self.nao();
        let torus = self.layout.torus();
        let mut out = Self::zeros(&self.layout);
        for cell in 0..self.cells() {
            let phase = self.layout.phase(cell);
            let source = torus.negate(cell);
            for i in 0..n {
                for j in 0..n {
                    let value = phase * self.get(source, j, i);
                    out.re[cell][(i, j)] = value.re;
                    out.im[cell][(i, j)] = value.im;
                }
            }
        }
        out
    }

    /// `(max|X − q_partner(X)|, max|X|)` — the q-symmetry defect and the
    /// scale it is to be read against.
    pub fn q_symmetry_defect(&self) -> (f64, f64) {
        let partner = self.q_partner();
        let n = self.nao();
        let mut defect = 0.0f64;
        for cell in 0..self.cells() {
            for i in 0..n {
                for j in 0..n {
                    let value = (self.get(cell, i, j) - partner.get(cell, i, j)).norm();
                    if value.total_cmp(&defect).is_gt() {
                        defect = value;
                    }
                }
            }
        }
        (defect, self.max_abs())
    }

    /// **Modulate**: the full supercell matrix `X_{(Lμ),(L'ν)} = e^{+iq·L}
    /// X(L'−L)_{μν}` (`CONV-ROWMOD`), as `(Re, Im)`.
    pub fn to_supercell(&self) -> (Matrix, Matrix) {
        let n = self.nao();
        let cells = self.cells();
        let torus = self.layout.torus();
        let mut re = Matrix::zeros(n * cells, n * cells);
        let mut im = Matrix::zeros(n * cells, n * cells);
        for row_cell in 0..cells {
            let phase = self.layout.phase(row_cell);
            for col_cell in 0..cells {
                let block = torus.sub(col_cell, row_cell);
                for i in 0..n {
                    for j in 0..n {
                        let value = phase * self.get(block, i, j);
                        re[(row_cell * n + i, col_cell * n + j)] = value.re;
                        im[(row_cell * n + i, col_cell * n + j)] = value.im;
                    }
                }
            }
        }
        (re, im)
    }

    /// The home rows of a supercell matrix (row cell 0, every column cell) —
    /// the inverse of [`Self::to_supercell`] on a q-modulated matrix (no
    /// phase: `e^{iq·0} = 1`).
    pub fn from_supercell_home_rows(
        layout: &PhasedLayout,
        re: &Matrix,
        im: &Matrix,
    ) -> Result<Self> {
        let n = layout.nao();
        let cells = layout.cells();
        let expected = n * cells;
        for (label, matrix) in [("real", re), ("imaginary", im)] {
            if matrix.nrows() != expected || matrix.ncols() != expected {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("supercell {label} matrix for the home-row extraction"),
                    expected: format!("{expected}x{expected}"),
                    actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                });
            }
        }
        let mut out = Self::zeros(layout);
        for cell in 0..cells {
            for i in 0..n {
                for j in 0..n {
                    out.re[cell][(i, j)] = re[(i, cell * n + j)];
                    out.im[cell][(i, j)] = im[(i, cell * n + j)];
                }
            }
        }
        Ok(out)
    }

    /// The symmetrized dual population of design §3 for the home-cell shells:
    /// `δpop_s = Σ_{μ∈s} Σ_T Σ_ν ½[X(T)_{μν} + e^{+iq·T} X(−T)_{νμ}] S(T)_{μν}`,
    /// i.e. the home-cell diagonal of `½(X·S + S·X)` on the modulated
    /// supercell. `overlap` are the real home-row blocks `S(T)`; `ao_shell`
    /// the primitive AO→shell map.
    pub fn dual_population(
        &self,
        overlap: &[Matrix],
        ao_shell: &[usize],
        nshell: usize,
    ) -> Result<Vec<c64>> {
        let n = self.nao();
        self.check_overlap_family(overlap, ao_shell, nshell)?;
        let partner = self.q_partner();
        let mut population = vec![c64::new(0.0, 0.0); nshell];
        for (mu, &shell) in ao_shell.iter().enumerate() {
            let mut acc = c64::new(0.0, 0.0);
            for cell in 0..self.cells() {
                let s = &overlap[cell];
                for nu in 0..n {
                    let weight = 0.5 * s[(mu, nu)];
                    acc += (self.get(cell, mu, nu) + partner.get(cell, mu, nu)) * weight;
                }
            }
            population[shell] += acc;
        }
        Ok(population)
    }

    /// The column-phased shell-potential AO map of `CONV-COLPHASE`:
    /// `δF(T)_{μν} = sign · ½ (δv_{s(μ)} + e^{+iq·T} δv_{s(ν)}) S(T)_{μν}`.
    /// `sign = −1` is the g-xTB charge convention (`add_shell_potential_to_ao`),
    /// `+1` the population convention.
    pub fn shell_potential_map(
        layout: &PhasedLayout,
        overlap: &[Matrix],
        ao_shell: &[usize],
        potential: &[c64],
        sign: f64,
    ) -> Result<Self> {
        let n = layout.nao();
        let mut out = Self::zeros(layout);
        out.check_overlap_family(overlap, ao_shell, potential.len())?;
        for cell in 0..layout.cells() {
            let phase = layout.phase(cell);
            let s = &overlap[cell];
            for mu in 0..n {
                let v_row = potential[ao_shell[mu]];
                for nu in 0..n {
                    let v_col = phase * potential[ao_shell[nu]];
                    let value = (v_row + v_col) * (sign * 0.5 * s[(mu, nu)]);
                    out.re[cell][(mu, nu)] = value.re;
                    out.im[cell][(mu, nu)] = value.im;
                }
            }
        }
        Ok(out)
    }

    /// Block-wise real Hadamard product `Y(T) = W(T) ∘ X(T)` (real weights:
    /// real and imaginary parts scale independently — design §3.1).
    pub fn hadamard_real(&self, weights: &[Matrix]) -> Result<Self> {
        let n = self.nao();
        if weights.len() != self.cells() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased Hadamard weights".to_string(),
                expected: format!("{} blocks", self.cells()),
                actual: format!("{}", weights.len()),
            });
        }
        let mut out = Self::zeros(&self.layout);
        for cell in 0..self.cells() {
            let w = &weights[cell];
            if w.nrows() != n || w.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: "phased Hadamard weight block".to_string(),
                    expected: format!("{n}x{n}"),
                    actual: format!("{}x{}", w.nrows(), w.ncols()),
                });
            }
            for i in 0..n {
                for j in 0..n {
                    out.re[cell][(i, j)] = w[(i, j)] * self.re[cell][(i, j)];
                    out.im[cell][(i, j)] = w[(i, j)] * self.im[cell][(i, j)];
                }
            }
        }
        Ok(out)
    }

    fn check_overlap_family(
        &self,
        overlap: &[Matrix],
        ao_shell: &[usize],
        nshell: usize,
    ) -> Result<()> {
        let n = self.nao();
        if overlap.len() != self.cells() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased overlap family".to_string(),
                expected: format!("{} blocks", self.cells()),
                actual: format!("{}", overlap.len()),
            });
        }
        for block in overlap {
            if block.nrows() != n || block.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: "phased overlap block".to_string(),
                    expected: format!("{n}x{n}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        if ao_shell.len() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "phased AO→shell map".to_string(),
                expected: format!("{n} entries"),
                actual: format!("{}", ao_shell.len()),
            });
        }
        if let Some(&bad) = ao_shell.iter().find(|&&shell| shell >= nshell) {
            return Err(GxtbError::InvalidInput(format!(
                "phased AO→shell map references shell {bad} of {nshell}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::complex::bloch_matrix;
    use crate::scf::{add_shell_potential_to_ao, mulliken_shell_charges};

    /// Deterministic pseudo-random numbers in `[−1, 1)` (no external crate).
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

    const NAO: usize = 5;
    const AO_SHELL: [usize; NAO] = [0, 0, 1, 1, 2];
    const NSHELL: usize = 3;
    const A1: f64 = 3.0;

    /// A `[4,1,1]` chain torus with lattice constant 3 along x; fractional
    /// `q = (j/4, 0, 0)` has Cartesian `2π j/12`.
    fn layout(j: usize) -> PhasedLayout {
        let torus = Torus::new([4, 1, 1]).unwrap();
        let translations: Vec<[f64; 3]> = (0..4).map(|c| [c as f64 * A1, 0.0, 0.0]).collect();
        let q_frac = [j as f64 / 4.0, 0.0, 0.0];
        let q_cart = [2.0 * std::f64::consts::PI * q_frac[0] / A1, 0.0, 0.0];
        PhasedLayout::new(torus, translations, q_frac, q_cart, NAO).unwrap()
    }

    fn k_cartesian(j: usize) -> [f64; 3] {
        [2.0 * std::f64::consts::PI * j as f64 / (4.0 * A1), 0.0, 0.0]
    }

    fn random_family(layout: &PhasedLayout, seed: u64, complex: bool) -> PhasedHomeRow {
        let mut rng = Lcg(seed);
        let mut re = Vec::new();
        let mut im = Vec::new();
        for _ in 0..layout.cells() {
            let mut r = Matrix::zeros(NAO, NAO);
            let mut i = Matrix::zeros(NAO, NAO);
            for a in 0..NAO {
                for b in 0..NAO {
                    r[(a, b)] = rng.next();
                    i[(a, b)] = if complex { rng.next() } else { 0.0 };
                }
            }
            re.push(r);
            im.push(i);
        }
        PhasedHomeRow::from_parts(layout, re, im).unwrap()
    }

    /// A real symmetric translation-covariant overlap family `S(−T) = S(T)ᵀ`,
    /// diagonally dominant.
    fn overlap_family(layout: &PhasedLayout) -> Vec<Matrix> {
        let mut rng = Lcg(99);
        let torus = layout.torus();
        let cells = layout.cells();
        let mut blocks = vec![Matrix::zeros(NAO, NAO); cells];
        for cell in 0..cells {
            for a in 0..NAO {
                for b in 0..NAO {
                    blocks[cell][(a, b)] = 0.2 * rng.next();
                }
            }
        }
        // Symmetrize the family: S(T) ← ½(S(T) + S(−T)ᵀ).
        let raw = blocks.clone();
        for cell in 0..cells {
            let neg = torus.negate(cell);
            for a in 0..NAO {
                for b in 0..NAO {
                    blocks[cell][(a, b)] = 0.5 * (raw[cell][(a, b)] + raw[neg][(b, a)]);
                }
            }
        }
        for a in 0..NAO {
            blocks[0][(a, a)] += 1.0;
        }
        blocks
    }

    fn supercell_ao_shell(cells: usize) -> Vec<usize> {
        (0..cells)
            .flat_map(|cell| AO_SHELL.iter().map(move |&s| cell * NSHELL + s))
            .collect()
    }

    fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    /// THE INVERSE-TRANSFORM IDENTITY at a complex phase (design §15(d)):
    /// modulating a real family with every `q` of the grid and averaging
    /// back with `e^{−iq·T_L}` on row cell `L` must return the family,
    /// `(1/N) Σ_q e^{−iq·T_L} X^{(q)}_{(Lμ),(L'ν)} = X(L'−L)_{μν}`.
    /// A conjugated modulation (`e^{−iq·L}`) leaves `(1/N) Σ_q e^{−2iq·L}`,
    /// which is 1 only for `2L ≡ 0` — invisible on a 2-cell torus, an O(1)
    /// failure on the 4-cell torus at `L = 1, 3`. Both halves are asserted.
    #[test]
    fn the_row_modulation_inverts_over_the_q_grid_at_complex_phases() {
        let cells = 4usize;
        let base = layout(0);
        let family = random_family(&base, 7, false);
        let supercells: Vec<(Matrix, Matrix)> = (0..cells)
            .map(|j| {
                let phased = PhasedHomeRow::from_parts(
                    &layout(j),
                    family.real().to_vec(),
                    family.imag().to_vec(),
                )
                .unwrap();
                phased.to_supercell()
            })
            .collect();
        let torus = base.torus();
        let mut worst = 0.0f64;
        let mut worst_conjugated = 0.0f64;
        let mut scale = 0.0f64;
        for row_cell in 0..cells {
            for col_cell in 0..cells {
                let block = torus.sub(col_cell, row_cell);
                for i in 0..NAO {
                    for j in 0..NAO {
                        let mut recovered = c64::new(0.0, 0.0);
                        let mut conjugated = c64::new(0.0, 0.0);
                        for (q_index, (re, im)) in supercells.iter().enumerate() {
                            let entry = c64::new(
                                re[(row_cell * NAO + i, col_cell * NAO + j)],
                                im[(row_cell * NAO + i, col_cell * NAO + j)],
                            );
                            let inverse = layout(q_index).phase(row_cell).conj();
                            recovered += inverse * entry / cells as f64;
                            conjugated += inverse.conj() * entry / cells as f64;
                        }
                        let reference = family.get(block, i, j);
                        worst = worst.max((recovered - reference).norm());
                        scale = scale.max(reference.norm());
                        if row_cell == 1 || row_cell == 3 {
                            worst_conjugated =
                                worst_conjugated.max((conjugated - reference).norm());
                        }
                    }
                }
            }
        }
        eprintln!(
            "phased inverse-transform identity: worst {worst:.3e} (scale {scale:.3e}); the \
             conjugated modulation misses by {worst_conjugated:.3e}"
        );
        assert!(scale > 0.5, "vacuous family");
        assert!(worst <= 1.0e-14, "modulation does not invert: {worst:.3e}");
        assert!(
            worst_conjugated > 0.5,
            "the conjugated modulation also inverts ({worst_conjugated:.3e}) — the probe \
             cannot see the sign of the phase"
        );
    }

    /// `fold` is the production `bloch_matrix` on real blocks, at a k with a
    /// genuinely complex phase, and `from_bloch_stack` inverts it on the grid
    /// for a COMPLEX family (weights inside the stack).
    #[test]
    fn fold_matches_bloch_matrix_and_the_stack_inverts_it() {
        let lay = layout(1);
        let real = random_family(&lay, 3, false);
        let k = k_cartesian(1);
        let mine = real.fold(k);
        let production = bloch_matrix(real.real(), lay.translations(), k).unwrap();
        let mut worst = 0.0f64;
        let mut imag = 0.0f64;
        for i in 0..NAO {
            for j in 0..NAO {
                worst = worst.max((mine[(i, j)] - production[(i, j)]).norm());
                imag = imag.max(mine[(i, j)].im.abs());
            }
        }
        assert!(imag > 0.1, "the fold at k = ¼ is real — vacuous");
        assert!(worst <= 1.0e-14, "fold != bloch_matrix: {worst:.3e}");

        let complex = random_family(&lay, 5, true);
        let ks: Vec<[f64; 3]> = (0..4).map(k_cartesian).collect();
        let stack: Vec<Mat<c64>> = ks
            .iter()
            .map(|&k| {
                let mut block = complex.fold(k);
                for i in 0..NAO {
                    for j in 0..NAO {
                        block[(i, j)] *= 0.25;
                    }
                }
                block
            })
            .collect();
        let back = PhasedHomeRow::from_bloch_stack(&lay, &stack, &ks).unwrap();
        let mut worst = 0.0f64;
        for cell in 0..4 {
            for i in 0..NAO {
                for j in 0..NAO {
                    worst = worst.max((back.get(cell, i, j) - complex.get(cell, i, j)).norm());
                }
            }
        }
        eprintln!("phased fold/stack round trip: worst {worst:.3e}");
        assert!(complex.max_imag() > 0.1);
        assert!(worst <= 1.0e-14, "stack does not invert fold: {worst:.3e}");
    }

    /// The phase sign of the dual population partner at `q = ¼`: `X = ½(A + q_partner(A))` must modulate to a
    /// SYMMETRIC supercell matrix (real and imaginary parts), its dual
    /// population must equal the production Mulliken contraction of that
    /// supercell matrix on the home-cell shells, and the dual population must
    /// not see the antisymmetric remainder.
    #[test]
    fn the_dual_population_is_the_supercell_mulliken_contraction_at_a_quarter_zone_q() {
        let lay = layout(1);
        let overlap = overlap_family(&lay);
        let a = random_family(&lay, 11, true);
        let mut x = a.clone();
        x.add_scaled_assign(&a.q_partner(), c64::new(1.0, 0.0))
            .unwrap();
        x.scale_assign(c64::new(0.5, 0.0));
        let (defect, scale) = x.q_symmetry_defect();
        assert!(scale > 0.1);
        assert!(
            defect <= 1.0e-15,
            "the symmetrized family is not q-symmetric: {defect:.3e}"
        );
        assert!(
            a.q_symmetry_defect().0 > 0.1,
            "the raw family happens to be q-symmetric — vacuous"
        );
        // Involution.
        let twice = a.q_partner().q_partner();
        let mut worst = 0.0f64;
        for cell in 0..4 {
            for i in 0..NAO {
                for j in 0..NAO {
                    worst = worst.max((twice.get(cell, i, j) - a.get(cell, i, j)).norm());
                }
            }
        }
        assert!(
            worst <= 1.0e-15,
            "q_partner is not an involution: {worst:.3e}"
        );

        // Modulated supercell: symmetric in both parts.
        let (re, im) = x.to_supercell();
        let n = NAO * 4;
        let mut asym = 0.0f64;
        let mut imag = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                asym = asym.max((re[(i, j)] - re[(j, i)]).abs());
                asym = asym.max((im[(i, j)] - im[(j, i)]).abs());
                imag = imag.max(im[(i, j)].abs());
            }
        }
        eprintln!("phased q-symmetric family: supercell asymmetry {asym:.3e}, |Im| {imag:.3e}");
        assert!(imag > 0.1, "the modulated matrix is real — vacuous");
        assert!(
            asym <= 1.0e-14,
            "a q-symmetric family does not modulate to a symmetric supercell matrix \
             ({asym:.3e}): the partner phase is conjugated"
        );

        // Production Mulliken on the supercell (real-linear: Re and Im).
        let s_zero = PhasedHomeRow::from_real_blocks(&layout(0), overlap.clone()).unwrap();
        let (s_super, _) = s_zero.to_supercell();
        let ao_shell_super = supercell_ao_shell(4);
        let zero_reference = vec![0.0; NSHELL * 4];
        let charges_re =
            mulliken_shell_charges(&zero_reference, &re, &s_super, &ao_shell_super).unwrap();
        let charges_im =
            mulliken_shell_charges(&zero_reference, &im, &s_super, &ao_shell_super).unwrap();
        let population = x.dual_population(&overlap, &AO_SHELL, NSHELL).unwrap();
        let population_raw = a.dual_population(&overlap, &AO_SHELL, NSHELL).unwrap();
        let mut worst = 0.0f64;
        let mut worst_raw = 0.0f64;
        let mut scale = 0.0f64;
        for s in 0..NSHELL {
            // Production charges are `−population`.
            let reference = c64::new(-charges_re[s], -charges_im[s]);
            worst = worst.max((population[s] - reference).norm());
            worst_raw = worst_raw.max((population_raw[s] - population[s]).norm());
            scale = scale.max(reference.norm());
        }
        eprintln!(
            "phased dual population vs production Mulliken: worst {worst:.3e} (scale {scale:.3e}), \
             antisymmetric remainder seen {worst_raw:.3e}"
        );
        assert!(scale > 0.1);
        assert!(
            worst <= 1.0e-13,
            "dual population != supercell Mulliken: {worst:.3e}"
        );
        assert!(
            worst_raw <= 1.0e-13,
            "the dual population depends on the antisymmetric part: {worst_raw:.3e}"
        );
    }

    /// The column-cell phase (`CONV-COLPHASE`) at `q = ¼`: the home rows of the
    /// production `add_shell_potential_to_ao` applied to the MODULATED
    /// supercell potential `δv_{(L,s)} = e^{iq·L} δv_s` must equal
    /// `shell_potential_map`. Putting the phase on the row cell instead
    /// changes the number (the doctest of `CONV-COLPHASE`); here the whole
    /// map is checked against production.
    #[test]
    fn the_shell_potential_map_matches_production_on_the_modulated_potential() {
        let lay = layout(1);
        let overlap = overlap_family(&lay);
        let mut rng = Lcg(21);
        let potential: Vec<c64> = (0..NSHELL)
            .map(|_| c64::new(rng.next(), rng.next()))
            .collect();
        let mine = PhasedHomeRow::shell_potential_map(&lay, &overlap, &AO_SHELL, &potential, -1.0)
            .unwrap();

        let s_zero = PhasedHomeRow::from_real_blocks(&layout(0), overlap.clone()).unwrap();
        let (s_super, _) = s_zero.to_supercell();
        let ao_shell_super = supercell_ao_shell(4);
        let n = NAO * 4;
        let mut v_re = vec![0.0; NSHELL * 4];
        let mut v_im = vec![0.0; NSHELL * 4];
        for cell in 0..4 {
            let phase = lay.phase(cell);
            for s in 0..NSHELL {
                let value = phase * potential[s];
                v_re[cell * NSHELL + s] = value.re;
                v_im[cell * NSHELL + s] = value.im;
            }
        }
        let mut f_re = Matrix::zeros(n, n);
        let mut f_im = Matrix::zeros(n, n);
        add_shell_potential_to_ao(&mut f_re, &s_super, &ao_shell_super, &v_re).unwrap();
        add_shell_potential_to_ao(&mut f_im, &s_super, &ao_shell_super, &v_im).unwrap();
        let production = PhasedHomeRow::from_supercell_home_rows(&lay, &f_re, &f_im).unwrap();
        let mut worst = 0.0f64;
        for cell in 0..4 {
            worst = worst.max(max_diff(&mine.real()[cell], &production.real()[cell]));
            worst = worst.max(max_diff(&mine.imag()[cell], &production.imag()[cell]));
        }
        eprintln!(
            "phased shell-potential map vs production: worst {worst:.3e} (|Im| {:.3e})",
            mine.max_imag()
        );
        assert!(mine.max_imag() > 1.0e-2, "the map is real — vacuous");
        assert!(
            worst <= 1.0e-15,
            "shell_potential_map != production: {worst:.3e}"
        );
        // The map is the adjoint of the dual population: ⟨map(v), X⟩ = Σ_s conj(v_s) pop_s(X)
        // in the Frobenius pairing over the home rows (self-adjointness of every
        // charge sector rests on this).
        let x = random_family(&lay, 31, true);
        let plus =
            PhasedHomeRow::shell_potential_map(&lay, &overlap, &AO_SHELL, &potential, 1.0).unwrap();
        let mut lhs = c64::new(0.0, 0.0);
        for cell in 0..4 {
            for i in 0..NAO {
                for j in 0..NAO {
                    lhs += plus.get(cell, i, j).conj() * x.get(cell, i, j);
                }
            }
        }
        let population = x.dual_population(&overlap, &AO_SHELL, NSHELL).unwrap();
        let mut rhs = c64::new(0.0, 0.0);
        for s in 0..NSHELL {
            rhs += potential[s].conj() * population[s];
        }
        eprintln!(
            "phased map/population adjointness: |Δ| = {:.3e}",
            (lhs - rhs).norm()
        );
        assert!((lhs - rhs).norm() <= 1.0e-13 * lhs.norm().max(1.0));
    }

    #[test]
    fn torus_arithmetic_is_consistent() {
        let torus = Torus::new([2, 3, 4]).unwrap();
        for a in 0..torus.cells() {
            assert_eq!(torus.index(torus.indices(a)), a);
            assert_eq!(torus.add(a, torus.negate(a)), 0);
            for b in 0..torus.cells() {
                assert_eq!(torus.sub(torus.add(a, b), b), a);
            }
        }
        assert!(Torus::new([0, 1, 1]).is_err());
    }
}
