// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gonze–Lee dipole–dipole split of the dynamical matrix (the phonon work,
//! items the Gonze-Lee split reading/the Gonze-Lee split reading/the q→0 smoothness gate/the Born-charge ASR projection) — the machinery that makes Fourier INTERPOLATION
//! between commensurate q honest for polar crystals.
//!
//! # Why a split at all
//!
//! Dipole–dipole force constants decay as `1/r³`, so the BvK torus truncates
//! them with only algebraic convergence and a naive Fourier interpolation of
//! `Φ(T)` silently distorts every branch near Γ — while passing every
//! on-grid gate, because those only ever look AT the grid points. The cure
//! is definitional: subtract the full dipole–dipole dynamical block
//! `D^DD(q; Z, ε, Λ)` on the grid, interpolate the short-ranged remainder
//! `D̄(q) := D(q) − D^DD(q)`, and re-add `D^DD` analytically at the target q.
//!
//! # The kernel (lattice gauge, matching `dynmat` and `ewald_q`)
//!
//! ```text
//!   C_{iα,jβ}(q) = (4π/V) Σ_{K = q+G, K≠0}
//!                  (K·Z_i)_α (K·Z_j)_β / (K·ε·K)
//!                  · e^{−(K·ε·K)/4Λ²} · e^{+iK·(τ_i − τ_j)}
//!   D^DD(q)_{iα,jβ} = C_{iα,jβ}(q) − δ_{ij} Σ_{j'} C_{iα,j'β}(q = 0)
//! ```
//!
//! with `(K·Z)_α = Σ_γ K_γ Z_{γα}` (`Z_{γα} = ∂P_γ/∂u_α`, the Born tensor).
//! The `e^{+iK·(τ_i−τ_j)}` phase makes this the SAME
//! `D(q) = Σ_T Φ(T) e^{iq·T}` gauge as [`super::dynmat`] (the Poisson
//! resummation of the real-space lattice sum carries the τ phase inside the
//! reciprocal factor — the `ewald_q` phase-convention lesson), so the blocks
//! subtract from the supercell route with no gauge conversion. The second
//! (on-site) term is the Gonze–Lee self-force correction: it makes the DD
//! part obey its own acoustic sum rule, so the subtraction cannot inject a
//! spurious acoustic shift at Γ. At a Γ-lattice q the `K = 0` channel is
//! EXCLUDED by construction — the same "regular kernel at Γ" convention the
//! supercell `D(0)` uses; the direction-dependent non-analytic limit is the
//! NAC stage's business, and its closed form `(4π/V)(q̂·Z)(q̂·Z)†/(q̂·ε·q̂)`
//! is exactly this kernel's `K = q` term as `q → 0`. The wave-vector
//! magnitude cancels from the tensor ratio for every nonzero `K`.
//! See Gonze and Lee (1997), <https://doi.org/10.1103/PhysRevB.55.10355>.
//!
//! # (Z, ε, Λ, scale) are SPLIT parameters, not physics
//!
//! `D̄ + D^DD` is an identity on the commensurate grid for ANY finite Z, ε,
//! damping Λ and overall amplitude — the choice affects only how
//! short-ranged `Φ̄(T)` is and therefore how well the interpolation
//! converges. Z is ASR-projected before use: a violated
//! `Σ_κ Z_κ = 0` would make the subtraction itself inject an artificial acoustic
//! non-analyticity at Γ; the projection is measured and recorded, never
//! silent.
//!
//! # Calibrating the amplitude instead of guessing it ([`fit_dd_scale`])
//!
//! Because every choice is exact on-grid, the parameters can be FITTED to do
//! their one job — shortening `Φ̄`. The kernel is linear in an overall
//! amplitude `α` (which absorbs errors in `Z²/ε` wholesale), so minimizing
//! the off-site remainder
//!
//! ```text
//!   min_α Σ_{Δ≠0} ‖Φ(Δ) − α Φ^DD(Δ)‖²
//!     ⇒  α* = Σ_{Δ≠0} ⟨Φ(Δ), Φ^DD(Δ)⟩ / Σ_{Δ≠0} ‖Φ^DD(Δ)‖²
//! ```
//!
//! is a CLOSED-FORM least squares over the force constants already in hand —
//! no SCF, no reference spectrum, no guessing at ε∞. The `Δ = 0` block is
//! excluded because its content is fixed by the Gonze–Lee acoustic sum rule,
//! not by the tail.
//!
//! [`fit_dd_scale_with_quality`] returns the fit's R² alongside it, and that
//! number decides whether splitting can help AT ALL on a given system before
//! any band path is computed: 1 means the off-site force constants ARE the
//! dipole tail, 0 means the kernel explains none of them. Measured on g-xTB
//! NaCl at the experimental lattice constant on a `[4,1,1]` torus: **0.088,
//! with a negative amplitude** — at that cell size the far shell is only
//! ~7.5 bohr out and overlap physics still dominates, so there is no
//! resolvable `1/r³` tail to subtract. Reporting that is the point: a low
//! value is a statement about the system (or the torus), not a defect, and
//! it tells the caller that interpolation error there is short-range
//! truncation which no split can repair.
//!
//! # Gate coverage, and the one gate that is DEFERRED (plan the q→0 smoothness gate)
//!
//! the q→0 smoothness gate — the decay acceleration of `Φ̄(T)` versus the raw `Φ(T)` — is
//! gated below on a synthetic pure-dipole lattice and on real folded force
//! constants in `tests/phonon.rs`. the q→0 smoothness gate — smoothness of `D̄(q)` as
//! `q → 0`, i.e. the extrapolation residual over a series of commensurate q
//! — is **NOT implemented yet**: it needs a converged Z on a torus deep
//! enough to give several small-|q| grid points, which is the same
//! prerequisite as promoting `Z_model` past its charge-flow range
//! convergence (see [`super::nac`]'s replication gate). It is tracked in the
//! phonon plan's residue, not silently dropped.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::periodic::lattice::Lattice;
use crate::periodic::neighbors::lattice_translations_within;
use crate::phonon::dynmat::{DynamicalMatrix, ForceConstants};

/// Born effective-charge tensors, ASR-projected at construction.
pub struct BornCharges {
    /// `Z_{γα} = ∂P_γ/∂u_α` per atom, AFTER the acoustic-sum-rule
    /// projection `Z_κ ← Z_κ − (1/nat) Σ_κ' Z_κ'`.
    tensors: Vec<[[f64; 3]; 3]>,
    /// Worst entry of the mean tensor the projection removed (e·bohr/bohr,
    /// i.e. e) — the measured size of the `Σ_κ Z_κ = 0` violation.
    asr_removed: f64,
}

impl BornCharges {
    /// Build from raw per-atom tensors; the ASR projection happens here and
    /// its removal is recorded, never silently applied.
    pub fn new(raw: Vec<[[f64; 3]; 3]>) -> Result<Self> {
        if raw.is_empty() {
            return Err(GxtbError::InvalidInput(
                "Born charges need at least one atom".to_string(),
            ));
        }
        for (atom, tensor) in raw.iter().enumerate() {
            for row in tensor {
                for &entry in row {
                    if !entry.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "Born tensor of atom {atom} has a non-finite entry ({entry})"
                        )));
                    }
                }
            }
        }
        let count = raw.len() as f64;
        let mut mean = [[0.0f64; 3]; 3];
        for tensor in &raw {
            for gamma in 0..3 {
                for alpha in 0..3 {
                    mean[gamma][alpha] += tensor[gamma][alpha] / count;
                }
            }
        }
        let mut asr_removed = 0.0f64;
        let mut tensors = raw;
        for tensor in &mut tensors {
            for gamma in 0..3 {
                for alpha in 0..3 {
                    asr_removed = asr_removed.max(mean[gamma][alpha].abs());
                    tensor[gamma][alpha] -= mean[gamma][alpha];
                }
            }
        }
        Ok(Self {
            tensors,
            asr_removed,
        })
    }

    /// Isotropic tensors `Z_κ = q_κ·I` from per-atom scalar charges — the
    /// Mulliken/EEQ-level Z source (`--nac approx-mulliken` grade).
    pub fn isotropic(charges: &[f64]) -> Result<Self> {
        let mut raw = Vec::with_capacity(charges.len());
        for &charge in charges {
            let mut tensor = [[0.0; 3]; 3];
            for axis in 0..3 {
                tensor[axis][axis] = charge;
            }
            raw.push(tensor);
        }
        Self::new(raw)
    }

    /// The ASR-projected tensors.
    pub fn tensors(&self) -> &[[[f64; 3]; 3]] {
        &self.tensors
    }

    /// Worst entry the ASR projection removed (e).
    pub fn asr_removed(&self) -> f64 {
        self.asr_removed
    }
}

/// Smallest eigenvalue of a symmetric 3×3 matrix, closed-form trigonometric
/// method (deterministic — no iteration to guard).
fn symmetric3_min_eigenvalue(m: &[[f64; 3]; 3]) -> f64 {
    let off = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
    let trace_third = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    if off == 0.0 {
        return m[0][0].min(m[1][1]).min(m[2][2]);
    }
    let mut p2 = 2.0 * off;
    for axis in 0..3 {
        let d = m[axis][axis] - trace_third;
        p2 += d * d;
    }
    let p = (p2 / 6.0).sqrt();
    let mut b = [[0.0f64; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            b[row][column] = (m[row][column] - if row == column { trace_third } else { 0.0 }) / p;
        }
    }
    let det_b = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let r = (det_b / 2.0).clamp(-1.0, 1.0);
    // φ ∈ [0, π/3]; the SMALLEST eigenvalue is q + 2p·cos(φ + 2π/3) (the
    // angle lands in [2π/3, π] where the cosine is most negative).
    let phi = r.acos() / 3.0;
    trace_third + 2.0 * p * (phi + 2.0 * std::f64::consts::FRAC_PI_3).cos()
}

pub(crate) fn is_gamma_lattice(q: [f64; 3]) -> bool {
    q.iter().all(|component| component.is_finite() && *component == component.round())
}

/// The dipole–dipole kernel evaluator for one (lattice, positions, Z, ε, Λ).
pub struct DipoleDipoleSplit {
    lattice: Lattice,
    /// Home-cell Cartesian positions (bohr), one per Born tensor.
    positions: Vec<[f64; 3]>,
    born: BornCharges,
    dielectric: [[f64; 3]; 3],
    /// Gaussian damping Λ (bohr⁻¹) — a split parameter (see module docs).
    damping: f64,
    /// Overall amplitude on the kernel — the fitted split parameter
    /// ([`fit_dd_scale`]); 1.0 leaves `(Z, ε)` as given.
    scale: f64,
    /// `x² = −ln(tolerance)`: reciprocal terms with
    /// `(K·ε·K)/4Λ² > x²` are dropped.
    weight_exponent_cap: f64,
    /// Lower bound on the ε spectrum, for the enumeration radius.
    epsilon_min: f64,
    /// Gonze–Lee self-force correction: `onsite[(3i+α, 3i+β)] =
    /// Σ_j C_raw(0)_{iα,jβ}`, subtracted from the diagonal blocks.
    onsite: Matrix,
}

impl DipoleDipoleSplit {
    /// Build the evaluator. `dielectric` must be symmetric positive
    /// definite (a scalar screening is `ε·I`); `damping` is Λ in bohr⁻¹
    /// (any positive value is CORRECT — smaller Λ means fewer reciprocal
    /// shells but a longer-ranged remainder; [`Self::default_damping`] is a
    /// balanced choice); `tolerance` bounds the dropped reciprocal weight.
    pub fn new(
        lattice: &Lattice,
        positions: Vec<[f64; 3]>,
        born: BornCharges,
        dielectric: [[f64; 3]; 3],
        damping: f64,
        tolerance: f64,
    ) -> Result<Self> {
        if positions.len() != born.tensors().len() {
            return Err(GxtbError::DimensionMismatch {
                context: "dipole-dipole split positions vs Born tensors".to_string(),
                expected: format!("{} positions", born.tensors().len()),
                actual: format!("{}", positions.len()),
            });
        }
        for (atom, position) in positions.iter().enumerate() {
            if position.iter().any(|component| !component.is_finite()) {
                return Err(GxtbError::InvalidInput(format!(
                    "position of atom {atom} has a non-finite component"
                )));
            }
        }
        if !(damping.is_finite() && damping > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dipole-dipole damping must be positive and finite, got {damping}"
            )));
        }
        if !(tolerance.is_finite() && tolerance > 0.0 && tolerance < 1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dipole-dipole tolerance must be in (0, 1), got {tolerance}"
            )));
        }
        for row in 0..3 {
            for column in 0..3 {
                let entry = dielectric[row][column];
                if !entry.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "dielectric tensor has a non-finite entry".to_string(),
                    ));
                }
                if (entry - dielectric[column][row]).abs() > 1.0e-12 {
                    return Err(GxtbError::InvalidInput(
                        "dielectric tensor must be symmetric".to_string(),
                    ));
                }
            }
        }
        let epsilon_min = symmetric3_min_eigenvalue(&dielectric);
        if !(epsilon_min > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dielectric tensor must be positive definite (smallest eigenvalue \
                 {epsilon_min:.3e})"
            )));
        }
        let mut split = Self {
            lattice: lattice.clone(),
            positions,
            born,
            dielectric,
            damping,
            scale: 1.0,
            weight_exponent_cap: -tolerance.ln(),
            epsilon_min,
            onsite: Matrix::zeros(0, 0),
        };
        // Self-force correction from the raw Γ kernel (K = 0 excluded). Its
        // imaginary part vanishes identically (±G pairing); measured, not
        // assumed.
        let (gamma_real, gamma_imag) = split.raw_kernel([0.0; 3])?;
        let dof = gamma_real.nrows();
        let mut worst_imag = 0.0f64;
        for row in 0..dof {
            for column in 0..dof {
                worst_imag = worst_imag.max(gamma_imag[(row, column)].abs());
            }
        }
        if !(worst_imag <= 1.0e-10) {
            return Err(GxtbError::InvalidInput(format!(
                "dipole-dipole Γ kernel came out complex ({worst_imag:.3e}): the \
                 reciprocal enumeration lost its ±G symmetry"
            )));
        }
        let nat = split.positions.len();
        let mut onsite = Matrix::zeros(dof, dof);
        for i in 0..nat {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut sum = 0.0;
                    for j in 0..nat {
                        sum += gamma_real[(3 * i + alpha, 3 * j + beta)];
                    }
                    onsite[(3 * i + alpha, 3 * i + beta)] = sum;
                }
            }
        }
        split.onsite = onsite;
        Ok(split)
    }

    /// `Φ^DD(Δ)` on a commensurate grid: `D^DD` at every grid q, inverse
    /// lattice Fourier transform, real part. Returns the blocks and the worst
    /// CANCELLED imaginary residue (the `q → −q` closure measure; a per-term
    /// max would sit at kernel magnitude and measure nothing).
    pub(crate) fn grid_force_constants(
        &self,
        replication: [usize; 3],
    ) -> Result<(Vec<Matrix>, f64)> {
        let [n1, n2, n3] = replication;
        if n1 == 0 || n2 == 0 || n3 == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "replication must be positive, got {replication:?}"
            )));
        }
        let cells = n1 * n2 * n3;
        let dof = 3 * self.positions.len();
        let mut grid = Vec::with_capacity(cells);
        for c1 in 0..n1 {
            for c2 in 0..n2 {
                for c3 in 0..n3 {
                    let q = [
                        c1 as f64 / n1 as f64,
                        c2 as f64 / n2 as f64,
                        c3 as f64 / n3 as f64,
                    ];
                    grid.push(self.force_constant_matrix(q)?);
                }
            }
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let weight = 1.0 / cells as f64;
        let mut blocks = Vec::with_capacity(cells);
        let mut imaginary_residue = 0.0f64;
        for d1 in 0..n1 {
            for d2 in 0..n2 {
                for d3 in 0..n3 {
                    let mut block = Matrix::zeros(dof, dof);
                    let mut block_imag = Matrix::zeros(dof, dof);
                    let mut index = 0usize;
                    for c1 in 0..n1 {
                        for c2 in 0..n2 {
                            for c3 in 0..n3 {
                                let phase = two_pi
                                    * (c1 as f64 * d1 as f64 / n1 as f64
                                        + c2 as f64 * d2 as f64 / n2 as f64
                                        + c3 as f64 * d3 as f64 / n3 as f64);
                                let (sin, cos) = phase.sin_cos();
                                let (real, imag) = &grid[index];
                                for row in 0..dof {
                                    for column in 0..dof {
                                        // e^{−iθ}(re + i·im).
                                        block[(row, column)] += weight
                                            * (real[(row, column)] * cos
                                                + imag[(row, column)] * sin);
                                        block_imag[(row, column)] += weight
                                            * (imag[(row, column)] * cos
                                                - real[(row, column)] * sin);
                                    }
                                }
                                index += 1;
                            }
                        }
                    }
                    // total_cmp, not f64::max: a NaN must carry through to the measure.
                    //
                    // The REAL part needs its own refusal: callers use the
                    // imaginary residue as the "did the arithmetic break"
                    // signal, but `block_imag` only picks up a NaN real entry
                    // through the `−real·sin` term, and `sin` is identically
                    // zero on a Γ-only ([1,1,1]) grid — so a NaN in the block
                    // that is actually SUBTRACTED could reach `short_range`
                    // with a perfectly finite residue reported.
                    for row in 0..dof {
                        for column in 0..dof {
                            if !block[(row, column)].is_finite() {
                                return Err(GxtbError::InvalidInput(format!(
                                    "non-finite dipole-dipole force constant at cell \
                                     ({d1}, {d2}, {d3}), entry ({row}, {column})"
                                )));
                            }
                            let residue = block_imag[(row, column)].abs();
                            if residue.total_cmp(&imaginary_residue).is_gt() {
                                imaginary_residue = residue;
                            }
                        }
                    }
                    blocks.push(block);
                }
            }
        }
        Ok((blocks, imaginary_residue))
    }

    /// The fitted overall amplitude currently in force (1.0 = as constructed).
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Replace the amplitude with a fitted one ([`fit_dd_scale`]). The
    /// on-site Gonze–Lee correction was built at construction from the
    /// unscaled kernel and scales with it linearly, so the DD acoustic sum
    /// rule survives — asserted by the Γ-ASR gate below at both amplitudes.
    ///
    /// Refuses to rescale a kernel that is ALREADY at amplitude zero: the
    /// on-site block is carried forward by the RATIO `scale/previous`, so a
    /// zero previous amplitude has erased the information the new one would
    /// be built from — `scale/0` would silently write `inf`/`NaN` into the
    /// Gonze–Lee correction and break the DD sum rule the doc above claims.
    /// A fitted amplitude of exactly zero (`fit_dd_scale` on a tail-free
    /// system) makes that reachable, so it is a typed refusal, not an assert.
    pub fn with_scale(mut self, scale: f64) -> Result<Self> {
        if !scale.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "dipole-dipole amplitude must be finite, got {scale}"
            )));
        }
        // The on-site block was accumulated from the scale-1.0 kernel, so it
        // has to follow the same factor to keep Σ_j D^DD(0) = 0.
        let previous = self.scale;
        if previous == 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "cannot rescale a dipole-dipole kernel already at amplitude zero \
                 (requested {scale}): the on-site Gonze-Lee block is carried by the \
                 ratio scale/previous and no longer determines the sum rule; rebuild \
                 the split instead"
            )));
        }
        let dof = self.onsite.nrows();
        for row in 0..dof {
            for column in 0..dof {
                self.onsite[(row, column)] *= scale / previous;
            }
        }
        self.scale = scale;
        Ok(self)
    }

    /// A balanced default Λ: `π / V^{1/3}` puts the crossover near one cell
    /// length, keeping both the reciprocal shell count and the real-space
    /// remainder range moderate. Correctness never depends on it.
    pub fn default_damping(lattice: &Lattice) -> f64 {
        std::f64::consts::PI / lattice.volume().cbrt()
    }

    /// The UNcorrected reciprocal sum `C(q)` as `(re, im)` `3nat × 3nat`
    /// matrices in Eh/bohr² (force-constant level — no masses).
    fn raw_kernel(&self, q_fractional: [f64; 3]) -> Result<(Matrix, Matrix)> {
        if q_fractional.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "dipole-dipole kernel needs a finite fractional q, got {q_fractional:?}"
            )));
        }
        // Folding in fractional coordinates identifies exact reciprocal
        // images of Γ. Normalize before the Cartesian conversion so the
        // direction survives even if the Cartesian q rounds to zero.
        let q_fractional = q_fractional.map(|component| component - component.round());
        let q_scale = q_fractional.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let reciprocal_rows = *self.lattice.reciprocal();
        let mut q_direction = [0.0; 3];
        if q_scale != 0.0 {
            for (component, row) in q_fractional.iter().zip(reciprocal_rows) {
                let fraction = component / q_scale;
                for axis in 0..3 {
                    q_direction[axis] += fraction * row[axis];
                }
            }
        }
        let q_cartesian = q_direction.map(|component| component * q_scale);
        let q_norm = q_cartesian[0].hypot(q_cartesian[1]).hypot(q_cartesian[2]);
        // |K| where the Gaussian weight reaches the tolerance, padded so the
        // G enumeration covers every surviving K = q + G.
        let k_max = 2.0 * self.damping * (self.weight_exponent_cap / self.epsilon_min).sqrt();
        let reciprocal_cell = Lattice::new(reciprocal_rows)?;
        let volume = self.lattice.volume();
        let nat = self.positions.len();
        let dof = 3 * nat;
        let mut real = Matrix::zeros(dof, dof);
        let mut imag = Matrix::zeros(dof, dof);
        let tensors = self.born.tensors();
        let mut kz = vec![[0.0; 3]; nat];
        for image in lattice_translations_within(&reciprocal_cell, k_max + q_norm, 0.0)? {
            let g = image.translation;
            let k = [
                q_cartesian[0] + g[0],
                q_cartesian[1] + g[1],
                q_cartesian[2] + g[2],
            ];
            let (direction, scale) = if g == [0.0; 3] {
                (q_direction, q_scale)
            } else {
                (k, 1.0)
            };
            let directional_scale = direction.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
            if directional_scale == 0.0 {
                continue;
            }
            let direction = direction.map(|value| value / directional_scale);
            let mut dielectric_projection = 0.0;
            for row in 0..3 {
                for column in 0..3 {
                    dielectric_projection += direction[row] * self.dielectric[row][column] * direction[column];
                }
            }
            let reduced_length = (scale * directional_scale) / (2.0 * self.damping);
            let exponent = dielectric_projection * reduced_length.powi(2);
            if exponent > self.weight_exponent_cap {
                continue;
            }
            let weight = self.scale * 4.0 * std::f64::consts::PI / volume
                * (-exponent).exp() / dielectric_projection;
            for (contracted, tensor) in kz.iter_mut().zip(tensors) {
                *contracted = [0.0; 3];
                for alpha in 0..3 {
                    for gamma in 0..3 {
                        contracted[alpha] += direction[gamma] * tensor[gamma][alpha];
                    }
                }
            }
            for i in 0..nat {
                for j in 0..nat {
                    let separation = [
                        self.positions[i][0] - self.positions[j][0],
                        self.positions[i][1] - self.positions[j][1],
                        self.positions[i][2] - self.positions[j][2],
                    ];
                    let phase = dot(k, separation);
                    let (sin, cos) = phase.sin_cos();
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            let amplitude = weight * kz[i][alpha] * kz[j][beta];
                            real[(3 * i + alpha, 3 * j + beta)] += amplitude * cos;
                            imag[(3 * i + alpha, 3 * j + beta)] += amplitude * sin;
                        }
                    }
                }
            }
        }
        Ok((real, imag))
    }

    /// The Gonze–Lee-corrected dipole–dipole block `D^DD(q)` at
    /// force-constant level (Eh/bohr², no masses), as `(re, im)`.
    pub fn force_constant_matrix(&self, q_fractional: [f64; 3]) -> Result<(Matrix, Matrix)> {
        let (mut real, imag) = self.raw_kernel(q_fractional)?;
        let dof = real.nrows();
        for row in 0..dof {
            for column in 0..dof {
                real[(row, column)] -= self.onsite[(row, column)];
            }
        }
        Ok((real, imag))
    }

    /// The direction-dependent NON-ANALYTIC Γ block at force-constant level
    /// (Eh/bohr², no masses).
    ///
    /// # It carries the SAME amplitude as the kernel, because it IS the
    /// kernel's limit
    ///
    /// This is not an independent model bolted on beside the split: it is
    /// exactly `lim_{q→0}` of the `K = q` term of `raw_kernel` (the
    /// small-q gate below asserts precisely that). Giving the two different
    /// amplitudes would make a band path show `α·(LO–TO)` on approach to Γ
    /// and `1·(LO–TO)` at Γ itself — a discontinuity that corresponds to no
    /// physics, only to the bookkeeping. So the amplitude is shared, and the
    /// gate `the_nonanalytic_term_tracks_the_scaled_kernel` keeps it that
    /// way.
    ///
    /// # What the amplitude then means, and when the term is unfounded
    ///
    /// The plan's the Gonze-Lee split reading statement — `(Z, ε, Λ, scale)` are split parameters —
    /// is exact for the ON-GRID identity `D̄ + D^DD = D`, where any amplitude
    /// cancels. It does NOT extend off the grid: there both the
    /// interpolation quality and this long-range limit depend on the
    /// amplitude, so the amplitude is a physical claim there. When the fit's
    /// R² is high it is a MEASUREMENT of the model's own dipole strength and
    /// is the best available value for both halves. When it is low —
    /// measured 0.088 with α = −1.50 on the documented NaCl fixture — the
    /// force constants show no dipole tail at that cell size, and then NO
    /// amplitude is justified: not the fitted one, and not 1.0 either, which
    /// would merely assert the guessed `Z` with no evidence. A negative α
    /// makes this block negative-semidefinite (LO below TO), which is the
    /// loudest possible symptom of that state. The caller's rule, applied in
    /// the CLI: do not ADD this term when the fit says the tail is not
    /// dipolar — the honest output is the analytic (transverse-side) limit
    /// plus a statement of why the splitting was withheld.
    ///
    /// ```text
    ///   D^NA_{iα,jβ}(q̂) = (4π/V) (q̂·Z_i)_α (q̂·Z_j)_β / (q̂·ε·q̂)
    /// ```
    ///
    /// — exactly the `K = q` term of this kernel as `q → 0` (the small-q
    /// limit gate uses THIS function as its closed-form reference, so the
    /// two stay verified against each other). `direction` is a Cartesian
    /// direction (bohr⁻¹); the expression is homogeneous of degree zero in
    /// it, so only the direction matters. This is what the NAC
    /// `replace`/`approx-mulliken` modes add back at an exact Γ point along
    /// the approach direction — the kernel itself EXCLUDES the K = 0
    /// channel at Γ (the regular convention), so without this term a band
    /// path through Γ shows the analytic (TO-side) limit.
    pub fn nonanalytic_gamma_matrix(&self, direction: [f64; 3]) -> Result<Matrix> {
        if direction.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "non-analytic direction must be finite, got {direction:?}"
            )));
        }
        let scale = direction.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale == 0.0 {
            return Err(GxtbError::InvalidInput(
                "non-analytic direction must be nonzero".to_string(),
            ));
        }
        let direction = direction.map(|c| c / scale);
        let mut qeq = 0.0;
        for row in 0..3 {
            for column in 0..3 {
                qeq += direction[row] * self.dielectric[row][column] * direction[column];
            }
        }
        let nat = self.positions.len();
        let tensors = self.born.tensors();
        let mut kz = Vec::with_capacity(nat);
        for tensor in tensors {
            let mut contracted = [0.0f64; 3];
            for alpha in 0..3 {
                for gamma in 0..3 {
                    contracted[alpha] += direction[gamma] * tensor[gamma][alpha];
                }
            }
            kz.push(contracted);
        }
        let prefactor = self.scale * 4.0 * std::f64::consts::PI / self.lattice.volume() / qeq;
        let dof = 3 * nat;
        let mut block = Matrix::zeros(dof, dof);
        for i in 0..nat {
            for j in 0..nat {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        block[(3 * i + alpha, 3 * j + beta)] =
                            prefactor * kz[i][alpha] * kz[j][beta];
                    }
                }
            }
        }
        Ok(block)
    }
}

/// Least-squares amplitude for the dipole–dipole subtraction: the `α` that
/// minimizes the OFF-SITE remainder `Σ_{Δ≠0} ‖Φ(Δ) − α Φ^DD(Δ)‖²` (module
/// docs). Closed form, no SCF, no reference — it reads the force constants
/// already computed and the kernel already built.
///
/// Returns `1.0` (with no error) when the kernel carries no off-site content
/// at all — a zero-Z split, where the amplitude is meaningless and the split
/// degenerates to plain Fourier interpolation by construction.
pub fn fit_dd_scale(fc: &ForceConstants, dd: &DipoleDipoleSplit) -> Result<f64> {
    Ok(fit_dd_amplitude(fc, dd)?.map_or(1.0, |(scale, _)| scale))
}

/// [`fit_dd_scale`] plus the EXPLAINED FRACTION `1 − ‖Φ̄_off‖²/‖Φ_off‖²` — the
/// R² of the dipole–dipole model against the real off-site force constants.
///
/// This is the number that decides whether splitting can help at all on a
/// given system, and it costs nothing beyond the fit: 1 means the off-site
/// force constants ARE the dipole tail (splitting removes everything), 0
/// means the model explains none of them (splitting can only add noise, and
/// the interpolation is limited by short-range truncation instead). It is
/// reported rather than hidden because a low value is a physics statement
/// about the system, not a defect: a torus too small for the short-range
/// part will show one no matter how good the kernel is.
pub fn fit_dd_scale_with_quality(
    fc: &ForceConstants,
    dd: &DipoleDipoleSplit,
) -> Result<(f64, f64)> {
    fit_dd_amplitude(fc, dd)?.ok_or_else(|| {
        GxtbError::InvalidInput(
            "dipole-dipole amplitude cannot be fitted: the off-site model has zero norm".into(),
        )
    })
}

/// The empty case denotes an unidentifiable amplitude in a zero off-site model.
pub(crate) fn fit_dd_amplitude(
    fc: &ForceConstants,
    dd: &DipoleDipoleSplit,
) -> Result<Option<(f64, f64)>> {
    let nat = fc.primitive_atoms;
    if dd.positions.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "dipole-dipole amplitude fit".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{}", dd.positions.len()),
        });
    }
    let dof = 3 * nat;
    let [n1, n2, n3] = fc.replication;
    // The SAME shape validation `split_force_constants` performs, because the
    // CLI calls this fit FIRST: without it an inconsistent `ForceConstants`
    // (whose fields are public) indexes `fc.blocks[delta]` out of range and
    // PANICS here instead of reaching the split's typed refusal.
    let cells = n1
        .checked_mul(n2)
        .and_then(|n| n.checked_mul(n3))
        .filter(|n| *n > 0)
        .ok_or_else(|| GxtbError::InvalidInput("invalid dipole fit replication".into()))?;
    if fc.blocks.len() != cells {
        return Err(GxtbError::DimensionMismatch {
            context: "dipole-dipole amplitude fit: force-constant blocks".to_string(),
            expected: format!("{cells} blocks"),
            actual: format!("{}", fc.blocks.len()),
        });
    }
    for (index, block) in fc.blocks.iter().enumerate() {
        if block.nrows() != dof || block.ncols() != dof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("dipole-dipole amplitude fit: block {index}"),
                expected: format!("{dof}x{dof}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }
    for (cell, block) in fc.blocks.iter().enumerate() {
        if let Some(index) = block.data().iter().position(|x| !x.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite observed force constant in cell {cell}, row {}, column {}",
                index / dof,
                index % dof
            )));
        }
    }
    let current = dd.scale();
    if current == 0. {
        return Ok(None);
    }
    let (model, _) = dd.grid_force_constants(fc.replication)?;
    // Exclude the home block fixed by the acoustic sum rule. Normalising both
    // operands keeps squared norms representable even for weak dipole tails.
    let max_offsite = |blocks: &[Matrix]| {
        blocks[1..]
            .iter()
            .flat_map(Matrix::data)
            .fold(0.0_f64, |a, b| a.max(b.abs()))
    };
    if model.iter().flat_map(Matrix::data).any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite dipole model force constant".into(),
        ));
    }
    let x_scale = max_offsite(&model);
    let y_scale = max_offsite(&fc.blocks);
    if x_scale == 0. {
        return Ok(None);
    }
    if y_scale == 0. {
        return Ok(Some((0., 0.)));
    }
    let mut cross = 0.;
    let mut norm = 0.;
    let mut target_norm = 0.;
    for (x, y) in model[1..]
        .iter()
        .flat_map(Matrix::data)
        .zip(fc.blocks[1..].iter().flat_map(Matrix::data))
    {
        let (x, y) = (x / x_scale, y / y_scale);
        cross += x * y;
        norm += x * x;
        target_norm += y * y;
    }
    let scale = (current * (cross / norm)) * (y_scale / x_scale);
    if !scale.is_finite() {
        return Err(GxtbError::InvalidInput(
            "dipole-dipole amplitude fit exceeds the representable range".into(),
        ));
    }
    let correlation = cross / norm.sqrt() / target_norm.sqrt();
    Ok(Some((scale, correlation.powi(2).clamp(0., 1.))))
}

/// Force constants split into a short-ranged interpolable remainder plus the
/// analytic dipole–dipole kernel.
///
/// The input force constants are expected to carry the torus pair symmetry
/// `Φ(Δ) = Φ(−Δ)ᵀ` (what [`super::dynmat::apply_acoustic_sum_rule`]'s
/// re-symmetrization pass guarantees): the Wigner–Seitz phase assignment in
/// [`Self::dynamical_matrix`] turns exactly that symmetry into Hermiticity of
/// the interpolated `D(q)`. A violation is not checked here — it lands,
/// loudly, in `frequencies_cm`'s Hermiticity assertion downstream.
pub struct InterpolableForceConstants {
    replication: [usize; 3],
    primitive_atoms: usize,
    /// `Φ̄(Δ) = Φ(Δ) − Φ^DD(Δ)` on the BvK grid (real; the imaginary residue
    /// of the DD back-transform is measured below, never dropped silently).
    short_range: Vec<Matrix>,
    /// Sum of the short-range blocks at Gamma.
    short_range_gamma: Matrix,
    dd: DipoleDipoleSplit,
    /// Per-`(Δ, κ, κ')` Wigner–Seitz images: the cell-unit offsets that
    /// realize the MINIMUM pair distance on the BvK torus, with tie weights
    /// summing to one. Index: `(delta·nat + κ)·nat + κ'`.
    ws_images: Vec<Vec<([i64; 3], f64)>>,
    /// Worst imaginary entry of the grid back-transform of `D^DD`
    /// (Eh/bohr²), AFTER the q-sum cancellation — nonzero only through
    /// rounding, since the grid is closed under `q → −q` (gated at ≤1e-12 by
    /// the pure-DD interpolation test).
    pub imaginary_residue: f64,
}

/// Wigner–Seitz images for every `(Δ, κ, κ')`: among the supercell-lattice
/// copies `Δ + N∘n` of the pair displacement, keep those of MINIMUM cartesian
/// length and share the weight equally.
///
/// # Why per-pair, and not per-cell-index
///
/// The cheap scheme — map the grid index `d` to the symmetric representative
/// `d − N·round(d/N)` and split an even-`N` Nyquist shell `±N/2` evenly — is
/// exactly right for a MONATOMIC lattice, where the two half-weighted images
/// are equidistant by symmetry. With a basis they are NOT: for a rock-salt
/// pair the displacement `r_κ' + T − r_κ` sits off-centre, one image can be
/// far shorter than the other, and splitting the weight evenly puts half of
/// the force constant at a distance the crystal never had. That is the
/// standard reason naive Fourier interpolation of force constants is poor and
/// WS ("q2r"-style) interpolation is not.
///
/// On a commensurate q the tie images all carry the SAME phase
/// (`e^{i2π q·N∘n} = 1` because every `q_i N_i` is an integer) and the
/// weights sum to one, so grid-point values are untouched — exactness on the
/// grid is preserved by construction, and only the values BETWEEN grid points
/// change. The gates assert both halves of that statement.
///
/// The reciprocal supercell bounds enclose all nearest images, including
/// ties in skewed or nonreduced cells. Vacuum directions retain zero shift.
fn wigner_seitz_images(
    lattice: &Lattice,
    positions: &[[f64; 3]],
    replication: [usize; 3],
    cells: &[[usize; 3]],
) -> Result<Vec<Vec<([i64; 3], f64)>>> {
    let vectors = *lattice.vectors();
    let nat = positions.len();
    let supercell = Lattice::with_periodicity(
        std::array::from_fn(|i| vectors[i].map(|x| x * replication[i] as f64)),
        lattice.periodicity(),
    )?;
    let mut images = Vec::with_capacity(cells.len() * nat * nat);
    for cell in cells {
        let base_translation = [
            cell[0] as f64 * vectors[0][0]
                + cell[1] as f64 * vectors[1][0]
                + cell[2] as f64 * vectors[2][0],
            cell[0] as f64 * vectors[0][1]
                + cell[1] as f64 * vectors[1][1]
                + cell[2] as f64 * vectors[2][1],
            cell[0] as f64 * vectors[0][2]
                + cell[1] as f64 * vectors[1][2]
                + cell[2] as f64 * vectors[2][2],
        ];
        for kappa in 0..nat {
            for kappa_prime in 0..nat {
                let base = [
                    positions[kappa_prime][0] + base_translation[0] - positions[kappa][0],
                    positions[kappa_prime][1] + base_translation[1] - positions[kappa][1],
                    positions[kappa_prime][2] + base_translation[2] - positions[kappa][2],
                ];
                let ties = supercell.nearest_shifts(base, |d| 1.0e-6 * (1.0 + d));
                if ties.is_empty() {
                    return Err(GxtbError::InvalidInput(
                        "Wigner-Seitz image search found no minimum".to_string(),
                    ));
                }
                let weight = 1.0 / ties.len() as f64;
                images.push(
                    ties.into_iter()
                        .map(|n| {
                            let offset = std::array::from_fn(|i| {
                                cell[i] as i64 + n[i] * replication[i] as i64
                            });
                            (offset, weight)
                        })
                        .collect(),
                );
            }
        }
    }
    Ok(images)
}

/// Subtract the dipole–dipole kernel from `fc` on its own commensurate grid.
/// This is an IDENTITY-preserving split: on every grid q,
/// `D̄(q) + D^DD(q) = D(q)` to rounding, whatever (Z, ε, Λ) were chosen —
/// the choice only moves weight between the two halves.
pub fn split_force_constants(
    fc: &ForceConstants,
    dd: DipoleDipoleSplit,
) -> Result<InterpolableForceConstants> {
    let nat = fc.primitive_atoms;
    if dd.positions.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "dipole-dipole split vs force constants".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{}", dd.positions.len()),
        });
    }
    let dof = 3 * nat;
    let [n1, n2, n3] = fc.replication;
    let cells = n1 * n2 * n3;
    if fc.blocks.len() != cells {
        return Err(GxtbError::DimensionMismatch {
            context: "force-constant blocks vs replication".to_string(),
            expected: format!("{cells} blocks"),
            actual: format!("{}", fc.blocks.len()),
        });
    }
    // Φ^DD(Δ) on this grid, then the subtraction.
    let (dd_blocks, imaginary_residue) = dd.grid_force_constants(fc.replication)?;
    let mut short_range = Vec::with_capacity(cells);
    let mut short_range_gamma = Matrix::zeros(dof, dof);
    let mut delta = 0usize;
    for d1 in 0..n1 {
        for d2 in 0..n2 {
            for d3 in 0..n3 {
                let _ = (d1, d2, d3);
                let dd_block = &dd_blocks[delta];
                let mut block = fc.blocks[delta].clone();
                for row in 0..dof {
                    for column in 0..dof {
                        block[(row, column)] -= dd_block[(row, column)];
                    }
                }
                short_range_gamma.add_assign(&block)?;
                short_range.push(block);
                delta += 1;
            }
        }
    }
    // Rounding-level for a grid closed under q → −q (the pure-DD gate pins
    // it at ≤1e-12); recorded on the result — never dropped silently — and
    // refused outright when the arithmetic itself broke. Negated form.
    if !(imaginary_residue.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "dipole-dipole grid back-transform produced non-finite entries".to_string(),
        ));
    }
    let cell_coordinates: Vec<[usize; 3]> = {
        let mut list = Vec::with_capacity(cells);
        for d1 in 0..n1 {
            for d2 in 0..n2 {
                for d3 in 0..n3 {
                    list.push([d1, d2, d3]);
                }
            }
        }
        list
    };
    let ws_images = wigner_seitz_images(
        &dd.lattice,
        &dd.positions,
        fc.replication,
        &cell_coordinates,
    )?;
    Ok(InterpolableForceConstants {
        replication: fc.replication,
        primitive_atoms: nat,
        short_range,
        short_range_gamma,
        dd,
        ws_images,
        imaginary_residue,
    })
}

/// The short-range Fourier series minus its Gamma value.
/// The real part of each phase difference is -2 sin²(phase/2).
fn short_range_fourier_difference(
    short_range: &[Matrix],
    ws_images: &[Vec<([i64; 3], f64)>],
    nat: usize,
    q_fractional: [f64; 3],
) -> (Matrix, Matrix) {
    let dof = 3 * nat;
    let half_phase_q = q_fractional.map(|q| std::f64::consts::PI * (q - q.round()));
    let mut real = Matrix::zeros(dof, dof);
    let mut imag = Matrix::zeros(dof, dof);
    // Per-PAIR Wigner–Seitz phases ([`wigner_seitz_images`]): each
    // (Δ, κ, κ') block is carried by the minimum-distance torus images of
    // that pair, tie-weighted. Exact on the commensurate grid (all ties
    // share the phase there), better between grid points.
    let cells = short_range.len();
    for delta in 0..cells {
        let block = &short_range[delta];
        for kappa in 0..nat {
            for kappa_prime in 0..nat {
                let images = &ws_images[(delta * nat + kappa) * nat + kappa_prime];
                let mut phase_real_difference = 0.0;
                let mut phase_sin = 0.0;
                for (offset, weight) in images {
                    let half_phase = half_phase_q[0] * offset[0] as f64
                        + half_phase_q[1] * offset[1] as f64
                        + half_phase_q[2] * offset[2] as f64;
                    let (sin, cos) = half_phase.sin_cos();
                    phase_real_difference -= 2.0 * weight * sin * sin;
                    phase_sin += 2.0 * weight * sin * cos;
                }
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let entry = block[(3 * kappa + alpha, 3 * kappa_prime + beta)];
                        real[(3 * kappa + alpha, 3 * kappa_prime + beta)] += entry * phase_real_difference;
                        imag[(3 * kappa + alpha, 3 * kappa_prime + beta)] += entry * phase_sin;
                    }
                }
            }
        }
    }
    (real, imag)
}

impl InterpolableForceConstants {
    /// `D(q)` at ANY fractional q: Fourier of the short-ranged remainder
    /// plus the analytic dipole–dipole kernel, mass-weighted. On the
    /// commensurate grid this reproduces [`super::dynmat::dynamical_matrix`]
    /// exactly (the split identity); between grid points it is the honest
    /// interpolation the raw route refuses to do.
    pub fn dynamical_matrix(
        &self,
        primitive: &Molecule,
        q_fractional: [f64; 3],
    ) -> Result<DynamicalMatrix> {
        let nat = self.primitive_atoms;
        if primitive.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "interpolated dynamical matrix primitive molecule".to_string(),
                expected: format!("{nat} atoms"),
                actual: format!("{} atoms", primitive.len()),
            });
        }
        if q_fractional.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "interpolation needs a finite fractional q, got {q_fractional:?}"
            )));
        }
        let dof = 3 * nat;
        let mut inverse_sqrt_mass = Vec::with_capacity(dof);
        for atom in primitive.atoms() {
            let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let (dd_real, dd_imag) = self.dd.force_constant_matrix(q_fractional)?;
        let (mut real, mut imag) = short_range_fourier_difference(
            &self.short_range,
            &self.ws_images,
            nat,
            q_fractional,
        );
        for row in 0..dof {
            for column in 0..dof {
                let weight = inverse_sqrt_mass[row] * inverse_sqrt_mass[column];
                real[(row, column)] = (self.short_range_gamma[(row, column)]
                    + dd_real[(row, column)] + real[(row, column)]) * weight;
                imag[(row, column)] = (imag[(row, column)] + dd_imag[(row, column)]) * weight;
            }
        }
        Ok(DynamicalMatrix { real, imag })
    }

    /// [`Self::dynamical_matrix`] plus the mass-weighted non-analytic term
    /// `D^NA(q̂)` — the NAC `replace`/`approx-mulliken` behaviour at an exact
    /// Γ point approached along `direction` (Cartesian; see
    /// [`DipoleDipoleSplit::nonanalytic_gamma_matrix`]). A nonintegral
    /// fractional wave vector is rejected because the full kernel already
    /// includes its `K = q` channel.
    pub fn dynamical_matrix_with_gamma_nonanalytic(
        &self,
        primitive: &Molecule,
        q_fractional: [f64; 3],
        direction: [f64; 3],
    ) -> Result<DynamicalMatrix> {
        if !is_gamma_lattice(q_fractional) {
            return Err(GxtbError::InvalidInput(format!(
                "a separate directional limit requires an exact reciprocal-lattice point, got {q_fractional:?}"
            )));
        }
        let mut dynamical = self.dynamical_matrix(primitive, q_fractional)?;
        let nonanalytic = self.dd.nonanalytic_gamma_matrix(direction)?;
        let dof = nonanalytic.nrows();
        let mut inverse_sqrt_mass = Vec::with_capacity(dof);
        for atom in primitive.atoms() {
            let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        for row in 0..dof {
            for column in 0..dof {
                dynamical.real[(row, column)] +=
                    nonanalytic[(row, column)] * inverse_sqrt_mass[row] * inverse_sqrt_mass[column];
            }
        }
        Ok(dynamical)
    }

    /// Worst far-shell entry of the short-ranged remainder vs the raw force
    /// constants `(remainder, raw)` — the q→0 smoothness gate decay-acceleration measure,
    /// taken over the blocks whose cell offset is maximally distant on the
    /// torus along each replicated axis.
    pub fn far_shell_norms(&self, fc: &ForceConstants) -> (f64, f64) {
        let [n1, n2, n3] = self.replication;
        let dof = 3 * self.primitive_atoms;
        // Maximal torus distance |offset| = ⌊count/2⌋ is reached at index
        // count/2 and — for ODD counts, where ±⌊count/2⌋ are two distinct
        // grid points rather than one Nyquist shell — at count − count/2 too.
        let far = |count: usize, index: usize| -> bool {
            count > 1 && (index == count / 2 || count - index == count / 2)
        };
        let mut remainder = 0.0f64;
        let mut raw = 0.0f64;
        let mut delta = 0usize;
        for d1 in 0..n1 {
            for d2 in 0..n2 {
                for d3 in 0..n3 {
                    let is_far = far(n1, d1) || far(n2, d2) || far(n3, d3);
                    if is_far {
                        for row in 0..dof {
                            for column in 0..dof {
                                remainder =
                                    remainder.max(self.short_range[delta][(row, column)].abs());
                                raw = raw.max(fc.blocks[delta][(row, column)].abs());
                            }
                        }
                    }
                    delta += 1;
                }
            }
        }
        (remainder, raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::phonon::dynmat::{dynamical_matrix, frequencies_cm};

    /// NaCl-like fcc fixture (the `ewald_q` test lattice): two atoms, ±1.1
    /// isotropic Z (already ASR-exact), scalar ε = 2.25.
    fn fcc_lattice() -> Lattice {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")
    }

    fn fcc_positions() -> Vec<[f64; 3]> {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        vec![[0.0, 0.0, 0.0], [h, h, h]]
    }

    fn scalar_dielectric(value: f64) -> [[f64; 3]; 3] {
        let mut tensor = [[0.0; 3]; 3];
        for axis in 0..3 {
            tensor[axis][axis] = value;
        }
        tensor
    }

    fn fcc_split(damping: f64) -> DipoleDipoleSplit {
        DipoleDipoleSplit::new(
            &fcc_lattice(),
            fcc_positions(),
            BornCharges::isotropic(&[1.1, -1.1]).expect("Z"),
            scalar_dielectric(2.25),
            damping,
            1.0e-14,
        )
        .expect("split")
    }

    /// Closed-form check on the ε-spectrum helper (it sizes the reciprocal
    /// enumeration radius, and only the ANISOTROPIC branch runs the
    /// trigonometric formula the kernel tests never touch):
    /// `[[2,1,0],[1,2,0],[0,0,5]]` has the exact spectrum {1, 3, 5}.
    #[test]
    fn gamma_nonanalytic_depends_only_on_direction() {
        let split = fcc_split(0.35);
        let direction = [1., -0.5, 0.25];
        let reference = split.nonanalytic_gamma_matrix(direction).unwrap();
        for factor in [1e200, -1e200, 1e-200, -1e-200] {
            let matrix = split
                .nonanalytic_gamma_matrix(direction.map(|v| v * factor))
                .unwrap();
            for (x, y) in matrix.data().iter().zip(reference.data()) {
                assert!((x - y).abs() < 1e-14);
            }
        }
        assert!(split.nonanalytic_gamma_matrix([0.; 3]).is_err());
    }

    #[test]
    fn interpolation_splits_nonreduced_supercell_ties_with_the_physical_mask() {
        use crate::periodic::Periodicity;
        let cell = [[1., 0., 0.], [13., 1., 0.], [0., 0., 1.]];
        let centers = [[0., 0., 0.], [7.5, 1., 0.]];
        for (mask, expected) in [
            ([true, true, true], [[5, -1, 0], [6, -1, 0]]),
            ([true, false, false], [[-8, 0, 0], [-7, 0, 0]]),
        ] {
            let lattice = Lattice::with_periodicity(cell, Periodicity::new(mask).unwrap()).unwrap();
            let sets = wigner_seitz_images(&lattice, &centers, [1; 3], &[[0; 3]]).unwrap();
            assert_eq!(sets[1], vec![(expected[0], 0.5), (expected[1], 0.5)]);
            assert_eq!(sets[0], vec![([0; 3], 1.0)]);
        }
    }

    #[test]
    fn the_min_eigenvalue_helper_matches_the_closed_form() {
        let anisotropic = [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]];
        let min = symmetric3_min_eigenvalue(&anisotropic);
        assert!(
            (min - 1.0).abs() < 1.0e-12,
            "smallest eigenvalue of the (1,3,5)-spectrum matrix came out {min}"
        );
        let diagonal = [[3.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 2.0]];
        assert!((symmetric3_min_eigenvalue(&diagonal) - 2.0).abs() < 1.0e-15);
    }

    /// Hermiticity and time reversal are asserted, never imposed (the D(q)
    /// lesson): `C(q) = C(q)†` and `C(−q) = C(q)*`. Both are exact
    /// analytically; 1e-12 abs (kernel entries are O(1e-2) Eh/bohr², so a
    /// convention slip shows up 10 orders louder).
    #[test]
    fn the_dd_kernel_is_hermitian_and_time_reversal_symmetric() {
        let split = fcc_split(0.35);
        let q = [0.3, 0.1, -0.2];
        let (real, imag) = split.force_constant_matrix(q).expect("C(q)");
        let minus = split
            .force_constant_matrix([-q[0], -q[1], -q[2]])
            .expect("C(-q)");
        let dof = real.nrows();
        let mut hermiticity = 0.0f64;
        let mut time_reversal = 0.0f64;
        let mut magnitude = 0.0f64;
        for row in 0..dof {
            for column in 0..dof {
                hermiticity = hermiticity
                    .max((real[(row, column)] - real[(column, row)]).abs())
                    .max((imag[(row, column)] + imag[(column, row)]).abs());
                time_reversal = time_reversal
                    .max((minus.0[(row, column)] - real[(row, column)]).abs())
                    .max((minus.1[(row, column)] + imag[(row, column)]).abs());
                magnitude = magnitude.max(real[(row, column)].abs());
            }
        }
        assert!(magnitude > 1.0e-4, "probe hit a zero kernel — not a test");
        assert!(
            hermiticity < 1.0e-12,
            "C(q) not Hermitian: {hermiticity:.3e}"
        );
        assert!(
            time_reversal < 1.0e-12,
            "C(−q) ≠ C(q)*: {time_reversal:.3e}"
        );
    }

    /// The phase-twist supercell identity for the RAW kernel: on a [2,1,1]
    /// torus with q = (½,0,0), `û† C_super(Γ) û = 2·u† C_prim(q) u` for the
    /// twisted vector `û_{(T,κ)} = u_κ e^{iq·T}` — two independent code
    /// paths (different lattices, different G sets) meeting at 1e-9
    /// relative. The supercell Γ sum keeps exactly the K that alias onto
    /// q + G_prim; every other supercell G is removed by the twist
    /// orthogonality, which is what this gate proves numerically.
    #[test]
    fn the_dd_kernel_satisfies_the_phase_twist_supercell_identity() {
        let damping = 0.4;
        let prim = fcc_split(damping);
        let q = [0.5, 0.0, 0.0];
        let (prim_real, prim_imag) = prim.raw_kernel(q).expect("C_prim(q)");

        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let a1 = [0.0, h, h];
        let super_lattice = Lattice::new([
            [2.0 * a1[0], 2.0 * a1[1], 2.0 * a1[2]],
            [h, 0.0, h],
            [h, h, 0.0],
        ])
        .expect("supercell");
        let mut super_positions = fcc_positions();
        for position in fcc_positions() {
            super_positions.push([
                position[0] + a1[0],
                position[1] + a1[1],
                position[2] + a1[2],
            ]);
        }
        let super_split = DipoleDipoleSplit::new(
            &super_lattice,
            super_positions,
            BornCharges::isotropic(&[1.1, -1.1, 1.1, -1.1]).expect("Z"),
            scalar_dielectric(2.25),
            damping,
            1.0e-14,
        )
        .expect("supercell split");
        let (super_real, super_imag) = super_split.raw_kernel([0.0; 3]).expect("C_super");

        // Twisted test vector: u on the primitive dof, e^{iq·T} = −1 on the
        // shifted copy. Real u keeps the arithmetic transparent; the
        // primitive side then reads u† C u = Σ real-part contraction.
        let u = [0.31, -0.12, 0.24, 0.08, -0.27, 0.19];
        let mut prim_quadratic_re = 0.0f64;
        let mut prim_quadratic_im = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                prim_quadratic_re += u[row] * prim_real[(row, column)] * u[column];
                prim_quadratic_im += u[row] * prim_imag[(row, column)] * u[column];
            }
        }
        let mut twisted = [0.0f64; 12];
        twisted[..6].copy_from_slice(&u);
        for (slot, &value) in twisted[6..].iter_mut().zip(u.iter()) {
            *slot = -value;
        }
        let mut super_quadratic_re = 0.0f64;
        let mut super_quadratic_im = 0.0f64;
        for row in 0..12 {
            for column in 0..12 {
                super_quadratic_re += twisted[row] * super_real[(row, column)] * twisted[column];
                super_quadratic_im += twisted[row] * super_imag[(row, column)] * twisted[column];
            }
        }
        let reference = 2.0 * prim_quadratic_re;
        assert!(
            reference.abs() > 1.0e-6,
            "probe contracted to zero — not a test"
        );
        let relative = ((super_quadratic_re - reference) / reference).abs();
        assert!(
            relative < 1.0e-9,
            "phase-twist identity broken: supercell {super_quadratic_re:.12e} vs \
             2×primitive {reference:.12e} (rel {relative:.3e})"
        );
        // Both quadratic forms are real for this Hermitian kernel with a
        // (twisted-)real vector; say so rather than assume so.
        assert!(super_quadratic_im.abs() < 1.0e-9);
        assert!(prim_quadratic_im.abs() < 1.0e-12);
    }

    /// The K = q term reproduces the non-analytic closed form
    /// `(4π/V)(q̂·Z_i)(q̂·Z_j)†/(q̂·ε·q̂)` as q → 0: at |q_frac| = 1e-6 the
    /// remaining terms differ from their Γ values by O(|q|), so
    /// `C_raw(q) − C_raw(0)` matches the closed form to ~1e-5 relative —
    /// gated at 1e-4. This pins the kernel's SIGN and normalization (an
    /// LO–TO split of the wrong sign would fail by 2, not 1e-4), and the
    /// closed-form side is `nonanalytic_gamma_matrix` ITSELF — so the
    /// production NAC term and the kernel limit stay verified against each
    /// other instead of the test hand-rolling a third formula.
    #[test]
    fn the_dd_kernel_recovers_the_nonanalytic_closed_form_at_small_q() {
        let split = fcc_split(0.35);
        let scale = 1.0e-6;
        let direction = [0.3, 0.2, 0.1];
        let q = [
            scale * direction[0],
            scale * direction[1],
            scale * direction[2],
        ];
        let (small_real, _) = split.raw_kernel(q).expect("C(q)");
        let (gamma_real, _) = split.raw_kernel([0.0; 3]).expect("C(0)");

        // The production closed form, fed the CARTESIAN direction.
        let reciprocal = *fcc_lattice().reciprocal();
        let mut q_cart = [0.0f64; 3];
        for (i, row) in reciprocal.iter().enumerate() {
            for axis in 0..3 {
                q_cart[axis] += direction[i] * row[axis];
            }
        }
        let closed = split.nonanalytic_gamma_matrix(q_cart).expect("closed form");
        let mut worst = 0.0f64;
        let mut magnitude = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                let measured = small_real[(row, column)] - gamma_real[(row, column)];
                worst = worst.max((measured - closed[(row, column)]).abs());
                magnitude = magnitude.max(closed[(row, column)].abs());
            }
        }
        assert!(magnitude > 1.0e-3, "closed form vanished — not a test");
        assert!(
            worst < 1.0e-4 * magnitude,
            "non-analytic limit missed: worst {worst:.3e} against magnitude \
             {magnitude:.3e}"
        );
    }

    #[test]
    fn finite_wave_vectors_keep_the_anisotropic_longitudinal_term_down_to_subnormals() {
        let lattice = Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
        let z = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let born = BornCharges::new(vec![z, z.map(|row| row.map(|value| -value))]).unwrap();
        let dielectric = [[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 7.0]];
        let split = DipoleDipoleSplit::new(
            &lattice,
            vec![[0.0; 3], [1.0, 2.0, 3.0]],
            born,
            dielectric,
            0.35,
            1.0e-14,
        ).unwrap();
        let (gamma, gamma_imag) = split.force_constant_matrix([0.0; 3]).unwrap();
        assert_eq!(
            split.force_constant_matrix([1.0, -2.0, 3.0]).unwrap(),
            (gamma.clone(), gamma_imag.clone())
        );
        let mut worst = 0.0_f64;
        let mut min_signal = f64::INFINITY;
        for (ray, polarization, epsilon) in [
            ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            ([0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 5.0),
            ([1.0, 1.0, 0.0], [1.0, 2.0, 0.0], 7.0),
        ] {
            let bz = [polarization, polarization.map(|value| -value)].concat();
            let prefactor = 4.0 * std::f64::consts::PI / (1000.0 * epsilon);
            let signal = bz.iter().map(|&value| prefactor * value * value).fold(0.0_f64, f64::max);
            min_signal = min_signal.min(signal);
            for amplitude in [2.0_f64.powi(-40), 2.0_f64.powi(-120), 2.0_f64.powi(-500), f64::from_bits(1)] {
                let q = ray.map(|component| component * amplitude);
                let (plus, plus_imag) = split.force_constant_matrix(q).unwrap();
                let (minus, minus_imag) = split.force_constant_matrix(q.map(|component| -component)).unwrap();
                for i in 0..6 {
                    for j in 0..6 {
                        let expected = prefactor * bz[i] * bz[j];
                        let difference = plus[(i, j)] - gamma[(i, j)];
                        worst = worst.max((difference - expected).abs());
                        assert!((difference - expected).abs() < 2.0e-13);
                        assert!((plus[(i, j)] - minus[(i, j)]).abs() < 5.0e-15);
                        assert!((plus_imag[(i, j)] + minus_imag[(i, j)]).abs() < 5.0e-15);
                    }
                }
            }
        }
        assert!(min_signal > 5.0e-3);
        eprintln!("nonanalytic signal at least {min_signal:.3e}, maximum independent block error {worst:.3e} Eh/bohr²");
    }

    /// The Gonze–Lee on-site correction makes the DD part obey its own
    /// acoustic sum rule at Γ: every row of `D^DD(0)` sums to zero over
    /// atoms. Without it the subtraction would shift the acoustic modes.
    #[test]
    fn the_onsite_correction_enforces_the_dd_acoustic_sum_rule() {
        let split = fcc_split(0.35);
        let (real, imag) = split.force_constant_matrix([0.0; 3]).expect("D^DD(0)");
        let mut worst = 0.0f64;
        for i in 0..2 {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut sum_re = 0.0;
                    let mut sum_im = 0.0;
                    for j in 0..2 {
                        sum_re += real[(3 * i + alpha, 3 * j + beta)];
                        sum_im += imag[(3 * i + alpha, 3 * j + beta)];
                    }
                    worst = worst.max(sum_re.abs()).max(sum_im.abs());
                }
            }
        }
        assert!(
            worst < 1.0e-12,
            "DD acoustic sum rule broken at Γ: {worst:.3e} Eh/bohr²"
        );
    }

    /// Two different damping choices agree on the LONG-RANGE content: force
    /// constants generated from the Λ = 0.5 kernel on a [4,1,1] grid, split
    /// with the Λ = 0.9 kernel, leave a far-shell remainder well below the
    /// raw far-shell blocks (the q→0 smoothness gate, the decay-acceleration gate) — because
    /// `C_{Λa}(q) − C_{Λb}(q)` is analytic in q, hence short-ranged in real
    /// space (range ~1/Λ_min ≈ 2 bohr against the ~15 bohr far shell), while
    /// each kernel alone carries the full folded 1/r³ tail. The Λ pair is
    /// deliberately scale-separated: at (0.25, 0.45) the difference kernel
    /// still reached ~4 bohr and the measured ratio was only 0.26; at
    /// (0.5, 0.9) the measured remainder is 1.6e-6 vs raw 1.9e-3 (ratio
    /// 8e-4), so the ≤0.2 bound has ~250× of margin and a split that leaves
    /// ANY long-range channel behind fails it outright.
    #[test]
    fn a_pure_dipole_lattice_splits_to_a_short_ranged_remainder() {
        let replication = [4usize, 1, 1];
        let cells = 4;
        let generator = fcc_split(0.5);
        // Synthesize Φ from the Λ = 0.25 kernel by the same inverse
        // transform the splitter uses (verified against the direct kernel by
        // the interpolation gate below, so this is not circular).
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        for (delta, block) in blocks.iter_mut().enumerate() {
            for grid in 0..cells {
                let q = [grid as f64 / cells as f64, 0.0, 0.0];
                let (real, imag) = generator.force_constant_matrix(q).expect("C");
                let phase = 2.0 * std::f64::consts::PI * grid as f64 * delta as f64 / cells as f64;
                let (sin, cos) = phase.sin_cos();
                for row in 0..6 {
                    for column in 0..6 {
                        block[(row, column)] +=
                            (real[(row, column)] * cos + imag[(row, column)] * sin) / cells as f64;
                    }
                }
            }
        }
        let fc = ForceConstants {
            replication,
            primitive_atoms: 2,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let ifc = split_force_constants(&fc, fcc_split(0.9)).expect("split");
        let (remainder, raw) = ifc.far_shell_norms(&fc);
        eprintln!(
            "DD_SPLIT decay acceleration: far-shell remainder {remainder:.3e} vs raw \
             {raw:.3e} Eh/bohr²"
        );
        assert!(
            raw > 1.0e-6,
            "raw far-shell blocks vanished ({raw:.3e}) — the dipole tail is not being \
             probed"
        );
        assert!(
            remainder < 0.2 * raw,
            "far-shell remainder {remainder:.3e} not accelerated vs raw {raw:.3e} — \
             the split left long-range content behind"
        );
    }

    /// Closed-form interpolation gate on a monatomic chain with first- AND
    /// second-neighbour springs on a `[4,1,1]` torus. The true dispersion is
    /// `D_xx(q) = (2k₁(1−cos 2πq) + 2k₂(1−cos 4πq))/m`, and its force
    /// constants have support `{0, ±1, ±2}` — exactly the N = 4
    /// Wigner–Seitz window with its ±2 Nyquist shell at half weight — so
    /// interpolation at ANY q must reproduce the closed form to rounding.
    /// This is the gate for the WS phase assignment: the naive `0..N−1`
    /// assignment hands the aliased −Δ content a +Δ phase, and both this
    /// closed form and Hermiticity fail at incommensurate q (the NaCl CLI
    /// smoke measured a 4.8e-4 Hermiticity break before the fix; the pure-DD
    /// interpolation gate above could not see it because its remainder is
    /// zero). Time reversal and the honest `frequencies_cm` pairing check
    /// ride along. The split uses Z = 0, so the DD half is inert and the WS
    /// Fourier machinery is tested in isolation.
    #[test]
    fn ws_interpolation_matches_the_two_neighbour_chain_closed_form() {
        let cells = 4usize;
        let (k1, k2) = (0.2f64, 0.05f64);
        let mut blocks = vec![Matrix::zeros(3, 3); cells];
        blocks[0][(0, 0)] = 2.0 * k1 + 2.0 * k2;
        blocks[1][(0, 0)] = -k1;
        blocks[3][(0, 0)] = -k1;
        // The ±2 neighbours alias onto ONE torus block: Φ∞(2) + Φ∞(−2).
        blocks[2][(0, 0)] = -2.0 * k2;
        let fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let cell = Lattice::new([[3.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
            .expect("chain cell");
        let primitive = Molecule::new(
            vec![Atom {
                atomic_number: 1,
                position: [0.0; 3],
            }],
            0,
        )
        .expect("chain")
        .with_cell(cell.clone());
        let dd = DipoleDipoleSplit::new(
            &cell,
            vec![[0.0; 3]],
            BornCharges::isotropic(&[0.0]).expect("zero Z"),
            scalar_dielectric(1.0),
            0.5,
            1.0e-14,
        )
        .expect("inert split");
        let ifc = split_force_constants(&fc, dd).expect("split");
        let mass = crate::hessian::atomic_mass(1).expect("mass");
        let two_pi = 2.0 * std::f64::consts::PI;
        for q in [0.1f64, 0.13, 0.25, 0.37, 0.5] {
            let dynamical = ifc
                .dynamical_matrix(&primitive, [q, 0.0, 0.0])
                .expect("interpolated D(q)");
            let expected = (2.0 * k1 * (1.0 - (two_pi * q).cos())
                + 2.0 * k2 * (1.0 - (2.0 * two_pi * q).cos()))
                / mass;
            assert!(
                expected > 1.0e-4,
                "closed form vanished at q={q} — not a test"
            );
            let deviation = (dynamical.real[(0, 0)] - expected).abs();
            assert!(
                deviation < 1.0e-14,
                "chain closed form missed at q={q}: D_xx {:.15e} vs {expected:.15e}",
                dynamical.real[(0, 0)]
            );
            // Honest Hermiticity via the pairing check inside frequencies_cm.
            frequencies_cm(&dynamical).expect("frequencies");
            // Time reversal D(−q) = D(q)*.
            let minus = ifc
                .dynamical_matrix(&primitive, [-q, 0.0, 0.0])
                .expect("interpolated D(−q)");
            for row in 0..3 {
                for column in 0..3 {
                    assert!(
                        (minus.real[(row, column)] - dynamical.real[(row, column)]).abs() < 1.0e-14
                            && (minus.imag[(row, column)] + dynamical.imag[(row, column)]).abs()
                                < 1.0e-14,
                        "time reversal broken at q={q}"
                    );
                }
            }
        }
    }

    /// THE PER-PAIR WIGNER–SEITZ GATE, on a basis where per-pair and the old
    /// cell-index scheme genuinely DISAGREE.
    ///
    /// The other interpolation gates cannot test this path: the chain gate is
    /// monatomic (one sublattice, so the two schemes coincide by
    /// construction), and the pure-DD gate's remainder is zero (so the WS
    /// phases multiply zero blocks). Here a two-sublattice fixture with an
    /// OFF-CENTRE second atom is given a remainder that lives entirely in one
    /// `(κ, κ')` block, and two exact statements are asserted:
    ///
    /// 1. **On-grid exactness survives the per-pair weights.** At every
    ///    commensurate q the tie images share a phase (`e^{i2πq·N∘n} = 1`) and
    ///    the weights sum to one, so the interpolated `D(q)` must equal the
    ///    raw transform to rounding — for EVERY block, including the ones
    ///    whose ties are unequal-weighted. This is the property that makes the
    ///    scheme safe to adopt at all.
    /// 2. **Off-grid, the schemes differ.** With the second sublattice pushed
    ///    off centre, at least one `(κ, κ')` pair has a unique minimum image
    ///    where the cell-index scheme would have split the weight evenly, so
    ///    the interpolated value at an incommensurate q must differ from the
    ///    naive symmetric-representative answer by far more than rounding.
    ///    Without this the gate would pass on an implementation that quietly
    ///    ignored the positions.
    #[test]
    fn per_pair_wigner_seitz_is_exact_on_grid_and_differs_off_grid() {
        let cells = 4usize;
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        // Orthorhombic so the a1 images along the chain are unambiguous, with
        // the second sublattice OFF centre (0.35 a1, not 0.5 a1) — that is
        // what makes some pair ties unique instead of degenerate.
        let cell = Lattice::new([[6.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
            .expect("chain cell");
        let positions = vec![[0.0, 0.0, 0.0], [0.35 * 6.0, 0.0, 0.0]];
        let _ = h;
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: positions[0],
                },
                Atom {
                    atomic_number: 9,
                    position: positions[1],
                },
            ],
            0,
        )
        .expect("diatomic chain")
        .with_cell(cell.clone());

        // A remainder that lives in ONE off-diagonal sublattice block at one
        // cell offset: the most sensitive possible probe of which image that
        // block is assigned to.
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        blocks[0][(0, 0)] = 0.30;
        blocks[0][(3, 3)] = 0.30;
        blocks[1][(0, 3)] = -0.11;
        blocks[1][(3, 0)] = -0.07;
        blocks[2][(0, 3)] = -0.05;
        blocks[3][(0, 3)] = -0.07;
        blocks[3][(3, 0)] = -0.11;
        let fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 2,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let inert = DipoleDipoleSplit::new(
            &cell,
            positions.clone(),
            BornCharges::isotropic(&[0.0, 0.0]).expect("zero Z"),
            scalar_dielectric(1.0),
            0.5,
            1.0e-14,
        )
        .expect("inert split");
        let ifc = split_force_constants(&fc, inert).expect("split");

        // 1. On-grid exactness, every grid point.
        let mut on_grid = 0.0f64;
        let mut magnitude = 0.0f64;
        for index in 0..cells {
            let q = [index as f64 / cells as f64, 0.0, 0.0];
            let raw = dynamical_matrix(&fc, &primitive, q).expect("raw D(q)");
            let interpolated = ifc.dynamical_matrix(&primitive, q).expect("WS D(q)");
            for row in 0..6 {
                for column in 0..6 {
                    on_grid = on_grid
                        .max((raw.real[(row, column)] - interpolated.real[(row, column)]).abs())
                        .max((raw.imag[(row, column)] - interpolated.imag[(row, column)]).abs());
                    magnitude = magnitude.max(raw.real[(row, column)].abs());
                }
            }
        }
        assert!(
            magnitude > 1.0e-3,
            "the model D(q) vanished — vacuous probe"
        );
        assert!(
            on_grid < 1.0e-13,
            "per-pair WS weights broke on-grid exactness: {on_grid:.3e}"
        );

        // 2. Off-grid, the per-pair assignment must actually matter. Reference:
        //    the symmetric-representative (cell-index) scheme, written out
        //    here so the comparison is against a DIFFERENT rule, not against
        //    a re-run of the same code.
        let q = 0.17f64;
        let interpolated = ifc
            .dynamical_matrix(&primitive, [q, 0.0, 0.0])
            .expect("WS D(q)");
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut naive_real = Matrix::zeros(6, 6);
        let mut naive_imag = Matrix::zeros(6, 6);
        for (delta, block) in fc.blocks.iter().enumerate() {
            // d − N·round(d/N), with the Nyquist shell split evenly.
            let representatives: Vec<(f64, f64)> = if 2 * delta == cells {
                vec![(cells as f64 / 2.0, 0.5), (-(cells as f64) / 2.0, 0.5)]
            } else if 2 * delta > cells {
                vec![(delta as f64 - cells as f64, 1.0)]
            } else {
                vec![(delta as f64, 1.0)]
            };
            for (offset, weight) in representatives {
                let (sin, cos) = (two_pi * q * offset).sin_cos();
                for row in 0..6 {
                    for column in 0..6 {
                        naive_real[(row, column)] += weight * block[(row, column)] * cos;
                        naive_imag[(row, column)] += weight * block[(row, column)] * sin;
                    }
                }
            }
        }
        let mut inverse_sqrt_mass = Vec::new();
        for atom in primitive.atoms() {
            let mass = crate::hessian::atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let mut difference = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                let weight = inverse_sqrt_mass[row] * inverse_sqrt_mass[column];
                difference = difference
                    .max(
                        (interpolated.real[(row, column)] - naive_real[(row, column)] * weight)
                            .abs(),
                    )
                    .max(
                        (interpolated.imag[(row, column)] - naive_imag[(row, column)] * weight)
                            .abs(),
                    );
            }
        }
        eprintln!(
            "DD_WS gate: on-grid deviation {on_grid:.3e}; off-grid per-pair vs \
             cell-index difference {difference:.3e}"
        );
        assert!(
            difference > 1.0e-6,
            "per-pair WS gives the SAME off-grid answer as the cell-index scheme \
             ({difference:.3e}) — the positions are not being read"
        );
    }

    /// The amplitude fit is exact on a model whose force constants ARE a
    /// known multiple of the kernel: build `Φ = α₀ Φ^DD` for `α₀ = 1` and
    /// `α₀ = 2.5` and require `fit_dd_scale` to return `α₀` to rounding.
    /// This pins the least-squares algebra, the `Δ = 0` exclusion (the
    /// on-site block is NOT proportional to the tail once the Gonze–Lee
    /// correction is in — including it would bias the fit) and the
    /// linear-in-amplitude claim the `with_scale` shortcut relies on.
    #[test]
    fn the_amplitude_fit_recovers_a_known_multiple() {
        let cells = 4usize;
        let generator = fcc_split(0.35);
        for target in [1.0f64, 2.5] {
            let mut blocks = vec![Matrix::zeros(6, 6); cells];
            for (delta, block) in blocks.iter_mut().enumerate() {
                for grid in 0..cells {
                    let q = [grid as f64 / cells as f64, 0.0, 0.0];
                    let (real, imag) = generator.force_constant_matrix(q).expect("C");
                    let phase =
                        2.0 * std::f64::consts::PI * grid as f64 * delta as f64 / cells as f64;
                    let (sin, cos) = phase.sin_cos();
                    for row in 0..6 {
                        for column in 0..6 {
                            block[(row, column)] += target
                                * (real[(row, column)] * cos + imag[(row, column)] * sin)
                                / cells as f64;
                        }
                    }
                }
            }
            let fc = ForceConstants {
                replication: [cells, 1, 1],
                primitive_atoms: 2,
                blocks,
                translation_invariance: None,
                symmetrization_residual: None,
                converged: true,
                warnings: Vec::new(),
            };
            let fitted = fit_dd_scale(&fc, &fcc_split(0.35)).expect("fit");
            eprintln!("DD_FIT synthetic α₀ = {target}: fitted {fitted:.12}");
            assert!(
                (fitted - target).abs() < 1.0e-10,
                "amplitude fit returned {fitted} for a model built at {target}"
            );
        }
        // A zero-Z kernel has no tail to fit: the fit must fall back to 1.0
        // rather than dividing by a zero norm.
        let zero = DipoleDipoleSplit::new(
            &fcc_lattice(),
            fcc_positions(),
            BornCharges::isotropic(&[0.0, 0.0]).expect("zero Z"),
            scalar_dielectric(2.25),
            0.35,
            1.0e-14,
        )
        .expect("zero split");
        let fc_zero = ForceConstants {
            replication: [2, 1, 1],
            primitive_atoms: 2,
            blocks: vec![Matrix::zeros(6, 6); 2],
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        assert!((fit_dd_scale(&fc_zero, &zero).expect("zero fit") - 1.0).abs() < 1.0e-15);
        assert!(
            fit_dd_scale_with_quality(&fc_zero, &zero)
                .unwrap_err()
                .to_string()
                .contains("zero norm")
        );
        let mut invalid = fc_zero;
        for (cell, row, col) in [(0, 0, 2), (1, 4, 3)] {
            invalid.blocks[cell][(row, col)] = f64::NAN;
            let error = fit_dd_scale_with_quality(&invalid, &zero)
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("cell {cell}, row {row}, column {col}")));
            invalid.blocks[cell][(row, col)] = 0.;
        }
    }

    /// `D^NA` tracks the SCALED kernel's small-q limit — the invariant that
    /// keeps a band path continuous into Γ.
    ///
    /// The pair is easy to desynchronize (they share a kernel and a
    /// prefactor, and it is tempting to "protect" `D^NA` from a fitted
    /// amplitude): doing so would make the dispersion show `α·(LO–TO)` on
    /// approach and `1·(LO–TO)` at Γ, a discontinuity of pure bookkeeping.
    /// This runs the small-q closed-form check at a NON-UNIT, NEGATIVE
    /// amplitude, so it fails if either half stops following the other.
    #[test]
    fn the_nonanalytic_term_tracks_the_scaled_kernel() {
        let scale = -1.5f64;
        let split = fcc_split(0.35).with_scale(scale).expect("scaled");
        let step = 1.0e-6;
        let direction = [0.3, 0.2, 0.1];
        let q = [
            step * direction[0],
            step * direction[1],
            step * direction[2],
        ];
        let (small_real, _) = split.raw_kernel(q).expect("C(q)");
        let (gamma_real, _) = split.raw_kernel([0.0; 3]).expect("C(0)");
        let reciprocal = *fcc_lattice().reciprocal();
        let mut q_cart = [0.0f64; 3];
        for (i, row) in reciprocal.iter().enumerate() {
            for axis in 0..3 {
                q_cart[axis] += direction[i] * row[axis];
            }
        }
        let closed = split.nonanalytic_gamma_matrix(q_cart).expect("D^NA");
        let mut worst = 0.0f64;
        let mut magnitude = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                let measured = small_real[(row, column)] - gamma_real[(row, column)];
                worst = worst.max((measured - closed[(row, column)]).abs());
                magnitude = magnitude.max(closed[(row, column)].abs());
            }
        }
        assert!(
            magnitude > 1.0e-3,
            "the scaled D^NA vanished — vacuous probe"
        );
        // A negative amplitude must make the block negative-semidefinite: the
        // sign really is carried, which is what makes the CLI's refusal to
        // ADD it in that state necessary rather than decorative.
        assert!(
            closed[(0, 0)] < 0.0,
            "a negative amplitude did not flip D^NA's sign ({:.3e})",
            closed[(0, 0)]
        );
        assert!(
            worst < 1.0e-4 * magnitude,
            "D^NA no longer tracks the scaled kernel's small-q limit: worst \
             {worst:.3e} against magnitude {magnitude:.3e}"
        );
    }

    /// `with_scale` keeps the DD acoustic sum rule (the on-site Gonze–Lee
    /// correction must follow the amplitude, or the subtraction shifts the
    /// acoustic modes at Γ) and really is linear in the amplitude.
    #[test]
    fn the_scaled_kernel_stays_acoustic_and_linear() {
        let base = fcc_split(0.35);
        let (base_real, _) = base.force_constant_matrix([0.0; 3]).expect("D^DD(0)");
        let scaled = fcc_split(0.35).with_scale(2.5).expect("scaled");
        let (scaled_real, scaled_imag) = scaled
            .force_constant_matrix([0.3, 0.1, -0.2])
            .expect("D^DD(q)");
        let (unit_real, unit_imag) = base
            .force_constant_matrix([0.3, 0.1, -0.2])
            .expect("D^DD(q)");
        let mut linearity = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                linearity = linearity
                    .max((scaled_real[(row, column)] - 2.5 * unit_real[(row, column)]).abs())
                    .max((scaled_imag[(row, column)] - 2.5 * unit_imag[(row, column)]).abs());
            }
        }
        assert!(
            linearity < 1.0e-14,
            "kernel is not linear in the amplitude: {linearity:.3e}"
        );
        let (gamma_real, _) = scaled
            .force_constant_matrix([0.0; 3])
            .expect("scaled D^DD(0)");
        let mut acoustic = 0.0f64;
        let mut base_magnitude = 0.0f64;
        for i in 0..2 {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut sum = 0.0;
                    for j in 0..2 {
                        sum += gamma_real[(3 * i + alpha, 3 * j + beta)];
                    }
                    acoustic = acoustic.max(sum.abs());
                    base_magnitude =
                        base_magnitude.max(base_real[(3 * i + alpha, 3 * i + beta)].abs());
                }
            }
        }
        assert!(
            base_magnitude > 1.0e-4,
            "probe hit a zero kernel — not a test"
        );
        assert!(
            acoustic < 1.0e-12,
            "scaling broke the DD acoustic sum rule: {acoustic:.3e} Eh/bohr²"
        );
    }

    /// End-to-end interpolation on an analytically-known model: force
    /// constants generated from the kernel itself (so `Φ̄ = 0` up to
    /// rounding) must interpolate at an INCOMMENSURATE q to exactly the
    /// directly-evaluated kernel, mass-weighted — and pass the Hermiticity
    /// pairing check inside `frequencies_cm`. This closes the loop between
    /// the grid back-transform, the remainder Fourier sum, the re-addition
    /// and the mass weighting; on the grid itself the split identity against
    /// `dynmat::dynamical_matrix` is asserted too.
    #[test]
    fn interpolation_reproduces_the_kernel_on_a_pure_dd_model() {
        let replication = [2usize, 1, 1];
        let cells = 2;
        let generator = fcc_split(0.3);
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        for (delta, block) in blocks.iter_mut().enumerate() {
            for grid in 0..cells {
                let q = [grid as f64 / cells as f64, 0.0, 0.0];
                let (real, imag) = generator.force_constant_matrix(q).expect("C");
                let phase = 2.0 * std::f64::consts::PI * grid as f64 * delta as f64 / cells as f64;
                let (sin, cos) = phase.sin_cos();
                for row in 0..6 {
                    for column in 0..6 {
                        block[(row, column)] +=
                            (real[(row, column)] * cos + imag[(row, column)] * sin) / cells as f64;
                    }
                }
            }
        }
        let fc = ForceConstants {
            replication,
            primitive_atoms: 2,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let primitive = Molecule::new(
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
        .with_cell(fcc_lattice());

        let ifc = split_force_constants(&fc, fcc_split(0.3)).expect("split");
        // The grid is closed under q → −q, so the recorded back-transform
        // closure residue must be rounding-level (this pins the CANCELLED
        // semantics of `imaginary_residue` — a per-term measure would sit at
        // kernel magnitude and fail by ~9 orders).
        assert!(
            ifc.imaginary_residue < 1.0e-12,
            "grid q → −q closure residue {:.3e} Eh/bohr²",
            ifc.imaginary_residue
        );
        // The remainder of a pure-DD model is rounding noise.
        let mut leftover = 0.0f64;
        for block in &ifc.short_range {
            for row in 0..6 {
                for column in 0..6 {
                    leftover = leftover.max(block[(row, column)].abs());
                }
            }
        }
        assert!(
            leftover < 1.0e-12,
            "pure-DD model left a remainder of {leftover:.3e} Eh/bohr²"
        );

        // On-grid: the split identity against the raw route.
        for grid in 0..cells {
            let q = [grid as f64 / cells as f64, 0.0, 0.0];
            let direct = dynamical_matrix(&fc, &primitive, q).expect("raw D(q)");
            let interpolated = ifc.dynamical_matrix(&primitive, q).expect("split D(q)");
            let mut worst = 0.0f64;
            for row in 0..6 {
                for column in 0..6 {
                    worst = worst
                        .max((direct.real[(row, column)] - interpolated.real[(row, column)]).abs())
                        .max((direct.imag[(row, column)] - interpolated.imag[(row, column)]).abs());
                }
            }
            assert!(
                worst < 1.0e-12,
                "split identity broken on-grid: {worst:.3e}"
            );
        }

        // Off-grid: interpolation = direct kernel evaluation, mass-weighted.
        let q = [0.23, 0.0, 0.0];
        let interpolated = ifc.dynamical_matrix(&primitive, q).expect("D(0.23)");
        let (dd_real, dd_imag) = generator.force_constant_matrix(q).expect("C(0.23)");
        let mut inverse_sqrt_mass = Vec::new();
        for atom in primitive.atoms() {
            let mass = crate::hessian::atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let mut worst = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                let weight = inverse_sqrt_mass[row] * inverse_sqrt_mass[column];
                worst = worst
                    .max((interpolated.real[(row, column)] - dd_real[(row, column)] * weight).abs())
                    .max(
                        (interpolated.imag[(row, column)] - dd_imag[(row, column)] * weight).abs(),
                    );
            }
        }
        assert!(
            worst < 1.0e-12,
            "incommensurate interpolation missed the analytic kernel by {worst:.3e}"
        );
        // And the result is an honest Hermitian dynamical matrix.
        frequencies_cm(&interpolated).expect("frequencies");
    }
}
