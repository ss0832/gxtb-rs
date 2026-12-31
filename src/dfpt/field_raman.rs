// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! periodic Raman: the PERIODIC Raman tensor `∂α^cell_ab/∂u_κγ` per primitive
//! cell on the Bloch `k` stack (theory §30; design §13 row "PBC Raman").
//!
//! # The route
//!
//! `u = u_κγ` (every image of sublattice `κ` moved along `γ`) is the
//! Hellmann–Feynman index of the Nunes–Vanderbilt functional (theory (30.3)):
//! the pair `(F_a, F_b)` is the one whose responses the `k` stack already
//! solves — the three field legs of the periodic electric-field response and the six second-order pair solves
//! (23.12) of periodic β — so the tensor costs `3 + 6 = 9` solves for any atom
//! count, and every displacement enters through FROZEN contractions only:
//!
//! ```text
//!   ∂α^cell_ab/∂u = −[ T^{(u)}_{a;b} + T^{(u)}_{b;a}
//!                     + Tr_cell(P^a F^{(u)}_P[P^b]) + Σ_k w_k (Tr 𝔣^{(u)}𝒫^{(ab)} − Tr 𝔰^{(u)}𝒲^{(ab)}) ]   (30.10)
//!   T^{(u)}_{a;b}  = 2 s_F f Re Σ_k w_k Tr[U^{bᴴ}(x^{(u)}_a + i𝔰^{(u)}U^{k_a})_vo]
//!                    + Tr_cell(P^b ∂_uD^{AES}_a)                                             (30.6)
//! ```
//!
//! with `x^{(u)}_a` the MO projection of the displacement derivative of the
//! ket-cell position operator (30.5) — the Born-charge object of
//! [`super::field`] — `𝒫^{(ab)}`, `𝒲^{(ab)}` the FULL second-order density and
//! energy-weighted density (30.8) with the multiplier (30.9), `F^{(u)}` the
//! `q = 0` fold of the production `F_R` columns, `F^{(u)}_P` the frozen-kernel
//! Jet along the displacement PATTERN, and `∂_uD^{AES}` the periodic AES map
//! derivative at the uniform dipole potential of the field channel.
//!
//! # What this is NOT: the exact derivative of the grid `α^cell`
//!
//! Theory §30.6: on a finite grid the exact displacement derivative of
//! `α^cell = −2⟨Ω, U⟩_g` differs from (30.10) by
//! `Δ = 2 s_F f Im Σ_k w_k [∂_a Tr(U^{(u)ᴴ}U^b) + ∂_b Tr(U^{(u)ᴴ}U^a)]`
//! (30.13), a grid sum of total `k` derivatives that needs the displacement
//! responses this route never solves. It vanishes in the dense-`k` limit.
//! The tensor therefore carries its GRID diagnostics — the metric companion
//! (30.6*) and the field legs' interchange residue (23.15) — and converges in
//! `replication`, exactly as `ε∞` and `β^cell` do.
//!
//! # Scope
//!
//! Closed shell here; the collinear open shell is
//! [`super::field_raman_unrestricted`] (theory §30.7), and
//! [`periodic_raman_tensor`] routes on the reference. Every refusal of the
//! the periodic electric-field response stack applies (smeared filling, a reduced grid, a boundary-condition
//! mismatch, an open shell on the restricted stack).

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::perturbation::Provenance;
use crate::response::solver::ResponseReport;

use super::dk_sternheimer::{
    BlochImages, KDerivative, bloch_derivative, mo_project, position_operator_blocks,
};
use super::field::{
    BoundaryCondition, DisplacementColumns, RepresentativeShift, Torus, aes_channel_active,
    primitive_ao_atoms, retranslate_blocks,
};
use super::field_beta::{
    KContext, PAIRS, PairResponses, add_scaled, block, cadj, cmul, interchange_residue_tensor,
    k_stack_data, leg_densities, max_abs_tensor, merge_report, pair_index, solve_legs,
    solve_pair_responses, trace_product,
};

type CMat = Mat<c64>;

/// The response solves the periodic Raman tensor spends, for any atom count:
/// the three field legs and the six second-order pair solves (23.12).
pub const PERIODIC_RAMAN_SOLVE_COUNT: usize = 9;

/// The periodic Raman tensor of one primitive cell (theory §30).
#[derive(Clone, Debug)]
pub struct PeriodicRamanTensor {
    /// `dalpha_du[3κ + γ][a][b] = ∂α^cell_ab/∂u_κγ` per PRIMITIVE cell
    /// (bohr²), `u_κγ` moving every image of primitive atom `κ` along `γ`.
    /// Every component is assembled on its own (theory (30.10)) and nothing is
    /// symmetrized: the `(a, b)` asymmetry is [`Self::asymmetry`].
    pub dalpha_du: Vec<[[f64; 3]; 3]>,
    /// The crystal-only covariant piece of (30.6) ALONE, with the tensor's
    /// sign and layout: `−[C_{a;b} + C_{b;a}]`,
    /// `C_{a;b} = 2 s_F f Re Σ_k w_k Tr[U^{bᴴ}(i𝔰^{(u)}U^{k_a})_vo]`. Zero in the
    /// big-box limit; it is one of the two crystal-only pieces (the other is
    /// the covariant right-hand side of the pair solves).
    pub covariant: Vec<[[f64; 3]; 3]>,
    /// `α^cell = −2⟨Ω, U⟩_g` of the same legs (bohr³).
    pub polarizability: [[f64; 3]; 3],
    /// Primitive cell volume (bohr³).
    pub volume: f64,
    /// Boundary condition the stack certified.
    pub boundary: BoundaryCondition,
    /// The BvK replication the legs were solved on. The tensor converges to
    /// its dense-`k` limit IN THIS NUMBER.
    pub replication: [usize; 3],
    /// The grid residue of (30.6*): `max |s_F f Σ_k w_k ∂_a Tr[𝔰^{(u)}_{ov}U^b]|`
    /// over coordinates and `(a, b)` (complex modulus) — the total-`k`
    /// derivative the literal first variation (30.4) carries and (30.6)
    /// drops. Zero in the dense-`k` limit; the companion of the exact grid
    /// difference (30.13), which needs the displacement responses.
    pub metric_grid_residue: f64,
    /// The field legs' interchange residue (theory (23.15)) — the grid
    /// residue of the SAME legs and `∂_kU` the pair solves are built from.
    pub interchange_residue: f64,
    /// `max |∂α_ab/∂u − ∂α_ba/∂u|`: the kernel-geometry term's alone (every
    /// other term is symmetric in `(a, b)` by construction). MEASURED.
    pub asymmetry: f64,
    /// `max_γab |Σ_κ ∂α_ab/∂u_κγ|` — the acoustic sum rule, EXACT on any grid
    /// (theory §30.10 gate 3); reported, never enforced.
    pub sum_rule_residual: f64,
    /// `max |ε^{(ab)}_o − ε^{(ab)ᴴ}_o|` relative to `max |ε^{(ab)}_o|`: the
    /// multiplier (30.9) is Hermitian by the first-order equation, so this is
    /// the solve's residual seen through it.
    pub multiplier_antihermiticity: f64,
    /// The largest `|Im|` of the second-order traces of (30.7), relative to
    /// the tensor's scale (real by the Hermiticity of every factor).
    pub imaginary_residue: f64,
    /// The same largest `|Im|`, absolute (bohr²): the meaningful number when
    /// the tensor itself vanishes by symmetry and the relative one divides by
    /// a rounding-level scale.
    pub imaginary_absolute: f64,
    /// `max |M − Mᴴ − i∂_a𝔰^{(u)}|` over `k`, axes and coordinates — the
    /// identity theory §30.3 rests on (`X^{(u)} − X^{(u)ᴴ} = i∂_kS^{(u)}`
    /// with the PT normalization), measured.
    pub operator_identity_defect: f64,
    /// Worst relative imaginary part of the real-space density images.
    pub real_space_imaginary: f64,
    /// Worst `|Ω − Ωᴴ|` over the grid.
    pub operator_hermiticity: f64,
    /// Largest `|U_solved − U_interpolant|` relative to `max |U|` (theory
    /// §23.4's interpolant, which `∂_kU` differentiates).
    pub interpolant_defect: f64,
    /// Whether the collinear OPEN-SHELL engine produced this (theory §30.7).
    pub open_shell: bool,
    /// [`PERIODIC_RAMAN_SOLVE_COUNT`].
    pub solve_count: usize,
    /// Every solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative CG residual.
    pub residual: f64,
    /// Total operator applications.
    pub iterations: usize,
    /// `WARNING [cpscf]` / `WARNING [provenance]` lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] for a converged run; `FiniteDifference` only
    /// under the `DIAG_PERIODIC_AES_FR_FD` switch (the retired the periodic AES F_R rows).
    pub provenance: Provenance,
}

impl PeriodicRamanTensor {
    /// The largest `|∂α_ab/∂u_κγ|`.
    pub fn max_abs(&self) -> f64 {
        max_abs_raman(&self.dalpha_du)
    }

    /// Refuse to be consumed when a solve did not converge or an ingredient
    /// was a finite difference (design §2.2, §15(e)).
    pub fn require_analytic(&self) -> Result<()> {
        self.provenance
            .require_analytic("the periodic Raman tensor dα^cell/du")
    }
}

pub(super) fn max_abs_raman(tensor: &[[[f64; 3]; 3]]) -> f64 {
    tensor
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

// ---------------------------------------------------------------------------
// The shared per-channel machinery (closed shell: one channel, f = 2; open
// shell: two channels, f = 1 each — theory §30.7)
// ---------------------------------------------------------------------------

/// The grid, layout and field-sign facts every channel shares.
pub(super) struct StackGeometry<'a> {
    pub(super) weight: f64,
    pub(super) sign: f64,
    pub(super) cells: usize,
    pub(super) nao_primitive: usize,
    pub(super) primitive_atoms: usize,
    pub(super) cell_translations: &'a [[f64; 3]],
    pub(super) kpoints_cartesian: &'a [[f64; 3]],
    pub(super) ao_position: &'a [[f64; 3]],
    pub(super) ao_atom: &'a [usize],
    pub(super) reciprocal: [[f64; 3]; 3],
    pub(super) torus: Torus,
    /// The representative relabelling, when the stack was built with one.
    pub(super) cell_shift: Option<&'a [usize]>,
}

/// One spin channel's solved field data.
pub(super) struct ChannelView<'a> {
    /// `f`: `2` closed shell, `1` per open-shell channel.
    pub(super) occupancy: f64,
    pub(super) images: &'a BlochImages,
    pub(super) derivatives: &'a [KDerivative],
    pub(super) contexts: &'a [KContext],
    /// `U^b_vo` per axis, per `k`.
    pub(super) amplitudes: &'a [Vec<CMat>; 3],
    /// `∂_aU^c` per `k`, indexed `[a][c]`.
    pub(super) leg_derivatives: &'a [[[CMat; 3]; 3]],
    pub(super) pairs: &'a PairResponses,
}

/// `𝒫^{(ab)}(k)` and `𝒲^{(ab)}(k)` of theory (30.8) in the MO basis of each
/// `k`, per unordered pair of [`PAIRS`] — independent of the displacement,
/// so built once.
pub(super) struct SecondOrderMatrices {
    pub(super) density: Vec<Vec<CMat>>,
    pub(super) energy_weighted: Vec<Vec<CMat>>,
    /// `max |ε^{(ab)}_o − ε^{(ab)ᴴ}_o| / max |ε^{(ab)}_o|`.
    pub(super) multiplier_antihermiticity: f64,
}

/// Embed a `rows × occupied` block into `bands × occupied` at the band rows.
fn embed(m: &CMat, rows: &[usize], bands: usize) -> CMat {
    let mut out = CMat::zeros(bands, m.ncols());
    for (r, &band) in rows.iter().enumerate() {
        for c in 0..m.ncols() {
            out[(band, c)] = m[(r, c)];
        }
    }
    out
}

fn scaled(m: &CMat, factor: c64) -> CMat {
    let mut out = m.clone();
    for i in 0..out.nrows() {
        for j in 0..out.ncols() {
            out[(i, j)] *= factor;
        }
    }
    out
}

fn max_modulus(m: &CMat) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            let z = m[(i, j)];
            worst = worst.max((z.re * z.re + z.im * z.im).sqrt());
        }
    }
    worst
}

impl SecondOrderMatrices {
    /// Theory (30.8)–(30.9) for one channel.
    pub(super) fn build(channel: &ChannelView) -> Result<Self> {
        let fock_oo = channel.pairs.fock_oo.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "periodic Raman: the pair responses were solved without the second-order Fock \
                 the multiplier (30.9) needs"
                    .to_string(),
            )
        })?;
        let f = c64::new(channel.occupancy, 0.0);
        let one = c64::new(1.0, 0.0);
        let mut density = Vec::with_capacity(PAIRS.len());
        let mut energy_weighted = Vec::with_capacity(PAIRS.len());
        let mut worst_anti = 0.0f64;
        let mut worst_scale = 0.0f64;
        for (p, &(a, b)) in PAIRS.iter().enumerate() {
            let mut density_k = Vec::with_capacity(channel.contexts.len());
            let mut weighted_k = Vec::with_capacity(channel.contexts.len());
            for (index, context) in channel.contexts.iter().enumerate() {
                let (v, o) = (&context.virtuals, &context.occupied);
                let bands = context.energies.len();
                let no = o.len();
                let ua = &channel.amplitudes[a][index];
                let ub = &channel.amplitudes[b][index];
                let oo2 = &channel.pairs.oo[p][index];
                let vo2 = &channel.pairs.vo[p][index];
                // V^a, V^b (vo only), V^{(ab)} (oo + vo), E = 1_{·o}.
                let va = embed(ua, v, bands);
                let vb = embed(ub, v, bands);
                let mut v2 = embed(oo2, o, bands);
                add_scaled(&mut v2, &embed(vo2, v, bands), one);
                let mut e = CMat::zeros(bands, no);
                for (col, &band) in o.iter().enumerate() {
                    e[(band, col)] = one;
                }
                let mut eps_o = CMat::zeros(no, no);
                for (col, &band) in o.iter().enumerate() {
                    eps_o[(col, col)] = c64::new(context.energies[band], 0.0);
                }
                let fa = context.first_order_fock(a);
                let fb = context.first_order_fock(b);
                let eps_a = block(&fa, o, o);
                let eps_b = block(&fb, o, o);
                // (30.9): ε^{(ab)} = 𝔉^{(ab)}_oo + 𝔉^a_ov U^b + 𝔉^b_ov U^a + [ε_o, U^{(ab)}_oo].
                let mut eps2 = fock_oo[p][index].clone();
                add_scaled(&mut eps2, &cmul(&block(&fa, o, v), ub)?, one);
                add_scaled(&mut eps2, &cmul(&block(&fb, o, v), ua)?, one);
                add_scaled(&mut eps2, &cmul(&eps_o, oo2)?, one);
                add_scaled(&mut eps2, &cmul(oo2, &eps_o)?, c64::new(-1.0, 0.0));
                let mut anti = eps2.clone();
                add_scaled(&mut anti, &cadj(&eps2), c64::new(-1.0, 0.0));
                worst_anti = worst_anti.max(max_modulus(&anti));
                worst_scale = worst_scale.max(max_modulus(&eps2));
                // 𝒫 = f[V2 Eᴴ + E V2ᴴ + Va Vbᴴ + Vb Vaᴴ].
                let mut pm = cmul(&v2, &cadj(&e))?;
                add_scaled(&mut pm, &cmul(&e, &cadj(&v2))?, one);
                add_scaled(&mut pm, &cmul(&va, &cadj(&vb))?, one);
                add_scaled(&mut pm, &cmul(&vb, &cadj(&va))?, one);
                // 𝒲 = f[V2 ε Eᴴ + E ε V2ᴴ + Va ε Vbᴴ + Vb ε Vaᴴ
                //       + Va ε^b Eᴴ + E ε^b Vaᴴ + Vb ε^a Eᴴ + E ε^a Vbᴴ + E ε^{(ab)} Eᴴ].
                let e_eps = cmul(&e, &eps_o)?;
                let mut wm = cmul(&cmul(&v2, &eps_o)?, &cadj(&e))?;
                add_scaled(&mut wm, &cmul(&e_eps, &cadj(&v2))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&va, &eps_o)?, &cadj(&vb))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&vb, &eps_o)?, &cadj(&va))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&va, &eps_b)?, &cadj(&e))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&e, &eps_b)?, &cadj(&va))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&vb, &eps_a)?, &cadj(&e))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&e, &eps_a)?, &cadj(&vb))?, one);
                add_scaled(&mut wm, &cmul(&cmul(&e, &eps2)?, &cadj(&e))?, one);
                density_k.push(scaled(&pm, f));
                weighted_k.push(scaled(&wm, f));
            }
            density.push(density_k);
            energy_weighted.push(weighted_k);
        }
        Ok(Self {
            density,
            energy_weighted,
            multiplier_antihermiticity: worst_anti / worst_scale.max(f64::MIN_POSITIVE),
        })
    }
}

/// Theory §30.2: the gauge invariance of (30.10) needs ONE connection in the
/// three places that read it — the field operator `Ω` / `𝔉^a` (hence
/// `ε^a_o`), the closed forms of `∂_aU^b`, and the pair right-hand side. The
/// contexts behind the last two must carry, bit for bit, the rotation the
/// field operators were built with (`rotation[axis][k]`).
pub(super) fn require_one_connection(contexts: &[KContext], rotation: &[Vec<CMat>]) -> Result<()> {
    for (index, context) in contexts.iter().enumerate() {
        for (axis, own) in context.rotation.iter().enumerate() {
            let reference = rotation
                .get(axis)
                .and_then(|per_k| per_k.get(index))
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "periodic Raman: no field-operator rotation for axis {axis} at k#{index}"
                    ))
                })?;
            let same = own.nrows() == reference.nrows()
                && own.ncols() == reference.ncols()
                && (0..own.nrows()).all(|i| {
                    (0..own.ncols()).all(|j| {
                        own[(i, j)].re.to_bits() == reference[(i, j)].re.to_bits()
                            && own[(i, j)].im.to_bits() == reference[(i, j)].im.to_bits()
                    })
                });
            if !same {
                return Err(GxtbError::InvalidInput(format!(
                    "periodic Raman (theory §30.2): the connection U^k of axis {axis} at k#{index} \
                     that ∂_kU and the pair solves read is not the one the field operator was \
                     built with; the tensor would not be gauge invariant"
                )));
            }
        }
    }
    Ok(())
}

/// The `q = 0` displacement blocks of primitive coordinate `(atom, axis)` —
/// the production `F_R` / `∂S/∂R` columns of every image of `atom` summed
/// into CELL-MAJOR home-row blocks — on the working (possibly relabelled)
/// layout.
pub(super) fn displacement_cells(
    geometry: &StackGeometry,
    fock_columns: &[Matrix],
    overlap_columns: &[Matrix],
    atom: usize,
    axis: usize,
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    let perturbation = super::perturbation_supercell::phased_perturbation(
        fock_columns,
        overlap_columns,
        geometry.cell_translations,
        &geometry.reciprocal,
        geometry.primitive_atoms,
        geometry.nao_primitive,
        atom,
        axis,
        [0.0, 0.0, 0.0],
    )?;
    let imaginary = perturbation.imaginary_magnitude();
    if imaginary != 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "the q = 0 displacement perturbation carries an imaginary part ({imaginary:.3e}); \
             every phase is exactly 1 at q = 0"
        )));
    }
    let mut fock_cells = Vec::with_capacity(geometry.cells);
    let mut overlap_cells = Vec::with_capacity(geometry.cells);
    for cell in 0..geometry.cells {
        fock_cells.push(perturbation.fock_block(cell)?.0.clone());
        overlap_cells.push(perturbation.overlap_block(cell)?.0.clone());
    }
    if let Some(shift) = geometry.cell_shift {
        fock_cells = retranslate_blocks(&fock_cells, geometry.torus, shift, true)?;
        overlap_cells = retranslate_blocks(&overlap_cells, geometry.torus, shift, true)?;
    }
    Ok((fock_cells, overlap_cells))
}

/// The displacement derivative of the ket-cell position operator,
/// theory (30.5), per field axis, on `images`' minimum-image family:
/// `½(τ_μ + τ_ν − T)_a ∂S(T)/∂u + ½δ_aγ(δ_{μ∈κ} + δ_{ν∈κ}) S(T)`.
pub(super) fn displacement_position_blocks(
    geometry: &StackGeometry,
    images: &BlochImages,
    overlap_images: &[Matrix],
    atom: usize,
    axis: usize,
) -> Result<[Vec<Matrix>; 3]> {
    let n = geometry.nao_primitive;
    let mut out: [Vec<Matrix>; 3] = Default::default();
    for (a, slot) in out.iter_mut().enumerate() {
        let mut blocks = position_operator_blocks(
            overlap_images,
            &images.translations,
            geometry.ao_position,
            a,
        )?;
        if a == axis {
            for (target, overlap) in blocks.iter_mut().zip(images.overlap.iter()) {
                for row in 0..n {
                    for col in 0..n {
                        let site = 0.5
                            * ((geometry.ao_atom[row] == atom) as u8 as f64
                                + (geometry.ao_atom[col] == atom) as u8 as f64);
                        if site != 0.0 {
                            target[(row, col)] += site * overlap[(row, col)];
                        }
                    }
                }
            }
        }
        *slot = blocks;
    }
    Ok(out)
}

/// What one channel contributes to one displacement coordinate.
pub(super) struct CoordinateTerms {
    /// `f Re Σ_k w_k Tr[U^{bᴴ} M^{(u)}_{a,vo}]`, `[a][b]` (times `2 s_F` in
    /// the assembly).
    pub(super) orbital: [[f64; 3]; 3],
    /// The `i𝔰^{(u)}U^{k_a}` part of `orbital` alone.
    pub(super) covariant: [[f64; 3]; 3],
    /// `f Σ_k w_k ∂_a Tr[𝔰^{(u)}_{ov} U^b]` (times `s_F` for (30.6*)).
    pub(super) metric_residue: [[c64; 3]; 3],
    /// `Σ_k w_k [Tr(𝔣^{(u)}𝒫^{(ab)}) − Tr(𝔰^{(u)}𝒲^{(ab)})]` per pair.
    pub(super) second_order: [c64; 6],
    /// `max |M − Mᴴ − i∂_a𝔰^{(u)}|`.
    pub(super) identity_defect: f64,
}

/// Theory (30.6), (30.6*) and the frozen traces of (30.7) for one channel
/// and one displacement coordinate.
#[allow(clippy::too_many_arguments)]
pub(super) fn coordinate_terms(
    geometry: &StackGeometry,
    channel: &ChannelView,
    second: &SecondOrderMatrices,
    fock_cells: &[Matrix],
    overlap_cells: &[Matrix],
    atom: usize,
    axis: usize,
) -> Result<CoordinateTerms> {
    let images = channel.images;
    let overlap_images = images.relabel(overlap_cells)?;
    let position = displacement_position_blocks(geometry, images, &overlap_images, atom, axis)?;
    let weight = geometry.weight;
    let f = channel.occupancy;
    let one = c64::new(1.0, 0.0);
    let i_unit = c64::new(0.0, 1.0);
    let mut terms = CoordinateTerms {
        orbital: [[0.0; 3]; 3],
        covariant: [[0.0; 3]; 3],
        metric_residue: [[c64::new(0.0, 0.0); 3]; 3],
        second_order: [c64::new(0.0, 0.0); 6],
        identity_defect: 0.0,
    };
    for (index, derivative) in channel.derivatives.iter().enumerate() {
        let k = geometry.kpoints_cartesian[index];
        let c = &derivative.coefficients;
        let context = &channel.contexts[index];
        let (v, o) = (&context.virtuals, &context.occupied);
        let f_mo = mo_project(c, &bloch_matrix(fock_cells, geometry.cell_translations, k)?)?;
        let s_mo = mo_project(
            c,
            &bloch_matrix(overlap_cells, geometry.cell_translations, k)?,
        )?;
        let s_ov = block(&s_mo, o, v);
        for a in 0..3 {
            let rotation = &context.rotation[a];
            let x_mo = mo_project(c, &bloch_matrix(&position[a], &images.translations, k)?)?;
            let s_rot = cmul(&s_mo, rotation)?;
            // M = x^{(u)} + i 𝔰^{(u)} U^{k_a}.
            let mut m = x_mo;
            add_scaled(&mut m, &s_rot, i_unit);
            let m_vo = block(&m, v, o);
            let covariant_vo = scaled(&block(&s_rot, v, o), i_unit);
            // ∂_a𝔰^{(u)} = U^{k_aᴴ}𝔰 + 𝔰U^{k_a} + Cᴴ∂_aS^{(u)}C.
            let ds_ao = bloch_derivative(&overlap_images, &images.translations, k, &[a])?;
            let mut ds = mo_project(c, &ds_ao)?;
            add_scaled(&mut ds, &cmul(&cadj(rotation), &s_mo)?, one);
            add_scaled(&mut ds, &s_rot, one);
            // The identity M − Mᴴ = i ∂_a𝔰^{(u)} (theory §30.3), measured.
            let mut identity = m.clone();
            add_scaled(&mut identity, &cadj(&m), c64::new(-1.0, 0.0));
            add_scaled(&mut identity, &ds, c64::new(0.0, -1.0));
            terms.identity_defect = terms.identity_defect.max(max_modulus(&identity));
            let ds_ov = block(&ds, o, v);
            for b in 0..3 {
                let ub = &channel.amplitudes[b][index];
                let dub = &channel.leg_derivatives[index][a][b];
                let ubh = cadj(ub);
                terms.orbital[a][b] += weight * f * trace_product(&ubh, &m_vo).re;
                terms.covariant[a][b] += weight * f * trace_product(&ubh, &covariant_vo).re;
                terms.metric_residue[a][b] +=
                    (trace_product(&ds_ov, ub) + trace_product(&s_ov, dub)) * (weight * f);
            }
        }
        for (p, total) in terms.second_order.iter_mut().enumerate() {
            let value = trace_product(&f_mo, &second.density[p][index])
                - trace_product(&s_mo, &second.energy_weighted[p][index]);
            *total += value * weight;
        }
    }
    Ok(terms)
}

/// The periodic AES field channel's displacement derivative (theory §30.3):
/// the AES Fock map at the uniform atomic dipole potential `V_A = −e_a`
/// (`field_coupling_fock_shared`'s AES half), differentiated at FIXED
/// potential through the periodic moment-block derivative of the periodic AES F_R ledger item.
pub(super) struct AesFieldGeometry<'a> {
    view: crate::parameters::GxtbParameterView<'a>,
    items: Vec<crate::integrals::AesDerivativeWorkItem>,
    options_local: GeneratedScfOptions,
    basis_cn_derivatives: Vec<Vec<[f64; 3]>>,
}

impl<'a> AesFieldGeometry<'a> {
    /// `None` when the state carries no AES channel (the field operator then
    /// has no AES half and nothing to differentiate).
    pub(super) fn build(
        calculator: &'a GxtbCalculator,
        molecule: &Molecule,
        options: &'a GeneratedScfOptions,
        generated: &GeneratedScfState,
    ) -> Result<Option<Self>> {
        if !aes_channel_active(generated) {
            return Ok(None);
        }
        let view = calculator
            .parameters()
            .gxtb_with_shifts(options.nn_shift_view());
        let items = crate::integrals::aes_moment_derivative_work_items(
            molecule,
            &generated.scc_potential.shells,
        )?;
        let (options_local, basis_cn_derivatives) =
            crate::hessian::fock_geometry::qvszp_moment_response_drivers(
                calculator, molecule, options,
            )?;
        Ok(Some(Self {
            view,
            items,
            options_local,
            basis_cn_derivatives,
        }))
    }

    /// `Σ_{images c of atom} ∂D^{AES}_a/∂R_{(c,atom),axis}` for `a = x, y, z`
    /// (supercell AO matrices, symmetric).
    pub(super) fn displacement_derivative(
        &self,
        generated: &GeneratedScfState,
        molecule: &Molecule,
        primitive_atoms: usize,
        cells: usize,
        atom: usize,
        axis: usize,
    ) -> Result<[Matrix; 3]> {
        let nat = molecule.len();
        let nao = generated.scc_potential.overlap.nrows();
        // The uniform field's three dipole potentials, one moment-block build
        // per (item, coordinate) for all three (`ad73db0`: every column is
        // bit-identical to the single-potential call).
        let potentials: [crate::formula::AesAtomicMultipolePotential; 3] =
            std::array::from_fn(|a| {
                let mut dipole = [0.0f64; 3];
                dipole[a] = -1.0;
                crate::formula::AesAtomicMultipolePotential {
                    energy: 0.0,
                    charge_potential: vec![0.0; nat],
                    dipole_potential: vec![dipole; nat],
                    quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                }
            });
        let potential_refs = [&potentials[0], &potentials[1], &potentials[2]];
        let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
        // Each target still accumulates its cells in the order 0..cells, so
        // the sums are the single-potential route's bit for bit.
        for cell in 0..cells {
            let coordinate = 3 * (cell * primitive_atoms + atom) + axis;
            let columns = crate::integrals::aes_fock_from_potentials_geometry_derivative_periodic(
                &self.view,
                molecule,
                &generated.scc_potential.shells,
                &self.items,
                &self.options_local,
                &self.basis_cn_derivatives,
                &potential_refs,
                coordinate,
            )?;
            if columns.len() != potential_refs.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "periodic AES map derivative: {} columns for {} potentials",
                    columns.len(),
                    potential_refs.len()
                )));
            }
            for (target, column) in out.iter_mut().zip(columns.iter()) {
                target.add_assign(column)?;
            }
        }
        Ok(out)
    }
}

/// The displacement PATTERN of primitive coordinate `(atom, axis)`: every
/// image of `atom` moves along `axis` (cell-major supercell layout).
pub(super) fn pattern(
    nat_super: usize,
    primitive_atoms: usize,
    atom: usize,
    axis: usize,
) -> Vec<[f64; 3]> {
    let mut direction = vec![[0.0f64; 3]; nat_super];
    let cells = nat_super / primitive_atoms;
    for cell in 0..cells {
        direction[cell * primitive_atoms + atom][axis] = 1.0;
    }
    direction
}

/// `Tr_cell(P^a F^{(u)}_P[P^b])` for every primitive coordinate, closed
/// shell: the frozen-kernel Jet along two patterns per evaluation, all nine
/// `(a, b)` orders built independently. Indexed `[coordinate][a][b]`.
#[allow(clippy::too_many_arguments)]
fn kernel_geometry_closed(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    legs: &[Matrix],
    primitive_atoms: usize,
    cells: usize,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let nat = molecule.len();
    let ndof = 3 * primitive_atoms;
    let engine = FrozenKernelJet::new(calculator, molecule, options, generated, density);
    let mut out = vec![[[0.0f64; 3]; 3]; ndof];
    let zero = vec![[0.0f64; 3]; nat];
    let mut first = 0;
    while first < ndof {
        let second = first + 1;
        let dir_a = pattern(nat, primitive_atoms, first / 3, first % 3);
        let dir_b = if second < ndof {
            pattern(nat, primitive_atoms, second / 3, second % 3)
        } else {
            zero.clone()
        };
        for b in 0..3 {
            let geometry = engine.fock_p_directions(&dir_a, &dir_b, &legs[b])?;
            geometry
                .provenance
                .require_analytic("the periodic Raman kernel-geometry term")?;
            for (slot, target) in [([1u8, 0u8], first), ([0u8, 1u8], second)] {
                if target >= ndof {
                    continue;
                }
                let partner = geometry.derivative(slot).ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "periodic Raman: the frozen-kernel Jet has no [1,0] / [0,1] slot"
                            .to_string(),
                    )
                })?;
                for a in 0..3 {
                    out[target][a][b] = legs[a].trace_product(partner)? / cells as f64;
                }
            }
        }
        first += 2;
    }
    Ok(out)
}

/// The per-coordinate assembly of theory (30.10) over the channels.
pub(super) struct Assembly {
    pub(super) dalpha_du: Vec<[[f64; 3]; 3]>,
    pub(super) covariant: Vec<[[f64; 3]; 3]>,
    pub(super) metric_grid_residue: f64,
    pub(super) imaginary: f64,
    pub(super) identity_defect: f64,
}

impl Assembly {
    pub(super) fn new(ndof: usize) -> Self {
        Self {
            dalpha_du: vec![[[0.0; 3]; 3]; ndof],
            covariant: vec![[[0.0; 3]; 3]; ndof],
            metric_grid_residue: 0.0,
            imaginary: 0.0,
            identity_defect: 0.0,
        }
    }

    pub(super) fn absorb(&mut self, coordinate: usize, assembled: AssembledCoordinate) {
        self.dalpha_du[coordinate] = assembled.dalpha;
        self.covariant[coordinate] = assembled.covariant;
        self.metric_grid_residue = self.metric_grid_residue.max(assembled.metric_residue);
        self.imaginary = self.imaginary.max(assembled.imaginary);
        self.identity_defect = self.identity_defect.max(assembled.identity_defect);
    }
}

/// One assembled coordinate of theory (30.10) with its diagnostics.
pub(super) struct AssembledCoordinate {
    pub(super) dalpha: [[f64; 3]; 3],
    pub(super) covariant: [[f64; 3]; 3],
    /// `max_ab |s_F Σ_σ f Σ_k w_k ∂_a Tr[𝔰_ov U^b]|` (30.6*).
    pub(super) metric_residue: f64,
    /// `max_p |Im Σ_σ second_order[p]|`.
    pub(super) imaginary: f64,
    pub(super) identity_defect: f64,
}

/// Every piece of one coordinate's assembly is finite; otherwise a refusal
/// that NAMES the piece and the coordinate (a non-finite tensor is never
/// returned, and "not finite" alone would not say where to look).
pub(super) fn require_finite_pieces(
    coordinate: usize,
    terms: &[CoordinateTerms],
    aes: &[[f64; 3]; 3],
    kernel_geometry: &[[f64; 3]; 3],
) -> Result<()> {
    let finite3 = |t: &[[f64; 3]; 3]| t.iter().flatten().all(|v| v.is_finite());
    let mut bad: Vec<&str> = Vec::new();
    for channel in terms {
        if !finite3(&channel.orbital) {
            bad.push("the orbital term (30.6)");
        }
        if !channel
            .second_order
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
        {
            bad.push("the frozen second-order traces (30.7)-(30.9)");
        }
    }
    if !finite3(aes) {
        bad.push("the AES field channel's displacement derivative");
    }
    if !finite3(kernel_geometry) {
        bad.push("the kernel geometry Tr(P^a F^(u)_P[P^b])");
    }
    if bad.is_empty() {
        Ok(())
    } else {
        bad.dedup();
        Err(GxtbError::InvalidInput(format!(
            "the periodic Raman tensor is not finite at primitive coordinate {coordinate} \
             (atom {}, axis {}): {}",
            coordinate / 3,
            coordinate % 3,
            bad.join(", ")
        )))
    }
}

/// `∂α_ab/∂u = −[T_{a;b} + T_{b;a} + KG_ab + Re Σ_σ second_order]` with
/// `T_{a;b} = 2 s_F Σ_σ orbital + AES_{a;b}`.
pub(super) fn assemble_coordinate(
    sign: f64,
    terms: &[CoordinateTerms],
    aes: &[[f64; 3]; 3],
    kernel_geometry: &[[f64; 3]; 3],
) -> AssembledCoordinate {
    let mut t = [[0.0f64; 3]; 3];
    let mut t_cov = [[0.0f64; 3]; 3];
    let mut residue = [[c64::new(0.0, 0.0); 3]; 3];
    let mut second = [c64::new(0.0, 0.0); 6];
    let mut identity = 0.0f64;
    for channel in terms {
        for a in 0..3 {
            for b in 0..3 {
                t[a][b] += 2.0 * sign * channel.orbital[a][b];
                t_cov[a][b] += 2.0 * sign * channel.covariant[a][b];
                residue[a][b] += channel.metric_residue[a][b] * sign;
            }
        }
        for (total, value) in second.iter_mut().zip(channel.second_order.iter()) {
            *total += *value;
        }
        identity = identity.max(channel.identity_defect);
    }
    let mut out = AssembledCoordinate {
        dalpha: [[0.0f64; 3]; 3],
        covariant: [[0.0f64; 3]; 3],
        metric_residue: 0.0,
        imaginary: 0.0,
        identity_defect: identity,
    };
    for a in 0..3 {
        for b in 0..3 {
            let p = pair_index(a, b);
            let energy =
                t[a][b] + aes[a][b] + t[b][a] + aes[b][a] + kernel_geometry[a][b] + second[p].re;
            out.dalpha[a][b] = -energy;
            out.covariant[a][b] = -(t_cov[a][b] + t_cov[b][a]);
            out.imaginary = out.imaginary.max(second[p].im.abs());
            let z = residue[a][b];
            out.metric_residue = out.metric_residue.max((z.re * z.re + z.im * z.im).sqrt());
        }
    }
    out
}

/// The ASR residual `max_γab |Σ_κ ∂α_ab/∂u_κγ|`.
pub(super) fn sum_rule_residual(tensor: &[[[f64; 3]; 3]], primitive_atoms: usize) -> f64 {
    let mut worst = 0.0f64;
    for gamma in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                let total: f64 = (0..primitive_atoms)
                    .map(|atom| tensor[3 * atom + gamma][a][b])
                    .sum();
                worst = worst.max(total.abs());
            }
        }
    }
    worst
}

/// `max |t_ab − t_ba|`.
pub(super) fn asymmetry(tensor: &[[[f64; 3]; 3]]) -> f64 {
    let mut worst = 0.0f64;
    for entry in tensor {
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((entry[a][b] - entry[b][a]).abs());
            }
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// The periodic Raman tensor of a converged BvK supercell state (theory §30),
/// routed on the REFERENCE: a closed shell through
/// [`restricted_periodic_raman_tensor`], a collinear open shell through
/// [`super::field_raman_unrestricted::unrestricted_periodic_raman_tensor`].
/// Both return the same type. `generated` must carry the derivative buffers
/// (`include_derivative_buffers = true`).
///
/// # Errors
/// Every refusal of the periodic electric-field response / the periodic open-shell response stacks, a metallic `k` point, a missing
/// derivative buffer, any solver, kernel or Jet failure. An unconverged solve
/// is NOT an error: the result carries `converged = false` and the
/// `Unconverged` provenance (design §2.2).
#[allow(clippy::too_many_arguments)]
pub fn periodic_raman_tensor(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicRamanTensor> {
    if generated.electronic_state.alpha_density.is_some() {
        super::field_raman_unrestricted::unrestricted_periodic_raman_tensor(
            calculator,
            generated,
            molecule,
            replication,
            options,
            config,
            shift,
        )
    } else {
        restricted_periodic_raman_tensor(
            calculator,
            generated,
            molecule,
            replication,
            options,
            config,
            shift,
        )
    }
}

/// The CLOSED-SHELL periodic Raman tensor (theory §30.1–§30.5): three field
/// legs, six pair solves with the second-order Fock, the frozen contractions
/// per primitive coordinate.
///
/// # Errors
/// As [`periodic_raman_tensor`].
#[allow(clippy::too_many_arguments)]
pub fn restricted_periodic_raman_tensor(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicRamanTensor> {
    restricted_periodic_raman_tensor_inner(
        calculator,
        generated,
        molecule,
        replication,
        options,
        config,
        shift,
        true,
    )
}

/// [`restricted_periodic_raman_tensor`] with the crystal-only covariant
/// pieces switchable: `covariant = false` drops the `i s_F ∂_kU` right-hand
/// side of the pair solves AND the `i𝔰^{(u)}U^{k_a}` piece of (30.6) — the
/// non-vacuity arm of theory §30.10 gate 6, nothing else.
#[allow(clippy::too_many_arguments)]
pub(super) fn restricted_periodic_raman_tensor_inner(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
    covariant: bool,
) -> Result<PeriodicRamanTensor> {
    options.refuse_moving_shifts("the Raman tensor of a cell")?;
    let _profile = crate::profiler::profile_scope("dfpt.periodic_raman");
    let columns = {
        let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.columns");
        DisplacementColumns::build(calculator, generated, molecule, options)?
    };
    let legs = {
        let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.legs");
        solve_legs(generated, molecule, replication, options, config, shift)?
    };
    let data = k_stack_data(&legs)?;
    require_one_connection(&data.contexts, &legs.stack.operators.rotation)?;
    let mut imaginary = legs.real_space_imaginary;
    let densities = leg_densities(&legs, &mut imaginary)?;
    let pairs = {
        let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.pairs");
        solve_pair_responses(
            &legs,
            &data,
            &densities,
            generated,
            options,
            config,
            covariant,
            true,
            &mut imaginary,
        )?
    };
    let stack = &legs.stack;
    let cells = stack.cells;
    if !molecule.len().is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "{} supercell atoms do not divide over {cells} cells",
            molecule.len()
        )));
    }
    let primitive_atoms = molecule.len() / cells;
    let ao_atom = primitive_ao_atoms(generated, stack.nao_primitive)?;
    let geometry = StackGeometry {
        weight: stack.weight(),
        sign: stack.sign,
        cells,
        nao_primitive: stack.nao_primitive,
        primitive_atoms,
        cell_translations: &stack.cell_translations,
        kpoints_cartesian: &stack.kpoints_cartesian,
        ao_position: &stack.ao_position,
        ao_atom: &ao_atom,
        reciprocal: *stack.working.reciprocal(),
        torus: stack.torus,
        cell_shift: stack.shifted.then_some(stack.cell_shift.as_slice()),
    };
    let channel = ChannelView {
        occupancy: 2.0,
        images: &stack.images,
        derivatives: &stack.derivatives,
        contexts: &data.contexts,
        amplitudes: &data.amplitudes,
        leg_derivatives: &data.derivatives,
        pairs: &pairs,
    };
    let second = SecondOrderMatrices::build(&channel)?;

    // Frozen objects of the displacement slot.
    let density = generated.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput("the periodic Raman tensor needs the converged density".into())
    })?;
    let kernel_geometry = {
        let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.kernel_geometry");
        kernel_geometry_closed(
            calculator,
            molecule,
            options,
            generated,
            &density,
            &densities,
            primitive_atoms,
            cells,
        )?
    };
    let aes = AesFieldGeometry::build(calculator, molecule, options, generated)?;

    let ndof = 3 * primitive_atoms;
    let mut assembly = Assembly::new(ndof);
    for coordinate in 0..ndof {
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        let (fock_cells, overlap_cells) =
            displacement_cells(&geometry, &columns.fock, &columns.overlap, atom, axis)?;
        let terms = {
            let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.coordinate_terms");
            coordinate_terms(
                &geometry,
                &channel,
                &second,
                &fock_cells,
                &overlap_cells,
                atom,
                axis,
            )?
        };
        let mut aes_term = [[0.0f64; 3]; 3];
        if let Some(aes) = aes.as_ref() {
            let _stage = crate::profiler::profile_scope("dfpt.periodic_raman.aes");
            let derivative = aes.displacement_derivative(
                generated,
                molecule,
                primitive_atoms,
                cells,
                atom,
                axis,
            )?;
            for a in 0..3 {
                for b in 0..3 {
                    aes_term[a][b] = densities[b].trace_product(&derivative[a])? / cells as f64;
                }
            }
        }
        require_finite_pieces(
            coordinate,
            std::slice::from_ref(&terms),
            &aes_term,
            &kernel_geometry[coordinate],
        )?;
        let mut assembled = assemble_coordinate(
            geometry.sign,
            std::slice::from_ref(&terms),
            &aes_term,
            &kernel_geometry[coordinate],
        );
        if !covariant {
            // Drop the i𝔰^{(u)}U^{k_a} piece of (30.6): `covariant` is exactly
            // its contribution to the tensor.
            for a in 0..3 {
                for b in 0..3 {
                    assembled.dalpha[a][b] -= assembled.covariant[a][b];
                }
            }
        }
        assembly.absorb(coordinate, assembled);
    }
    let mut report = ResponseReport::new();
    merge_report(&mut report, &legs.report);
    merge_report(&mut report, &pairs.report);
    // The legs' lines were emitted by `solve_legs`; only the pair solves'
    // are new here.
    pairs.report.emit();
    let interchange = max_abs_tensor(&interchange_residue_tensor(&legs, &data));
    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for a in 0..3 {
        let operator = stack.operator_amplitude(a, 1.0)?;
        for b in 0..3 {
            polarizability[a][b] = -2.0 * metric.inner(&operator, &legs.amplitudes[b])?;
        }
    }
    finish(
        assembly,
        second.multiplier_antihermiticity,
        FinishInputs {
            polarizability,
            volume: stack.volume,
            boundary: stack.boundary,
            replication,
            primitive_atoms,
            interchange_residue: interchange,
            real_space_imaginary: imaginary,
            operator_hermiticity: stack.operators.hermiticity,
            interpolant_defect: data.interpolant_defect,
            open_shell: false,
            columns_provenance: columns.provenance,
        },
        report,
    )
}

/// The scalar facts [`finish`] stamps on the result.
pub(super) struct FinishInputs {
    pub(super) polarizability: [[f64; 3]; 3],
    pub(super) volume: f64,
    pub(super) boundary: BoundaryCondition,
    pub(super) replication: [usize; 3],
    pub(super) primitive_atoms: usize,
    pub(super) interchange_residue: f64,
    pub(super) real_space_imaginary: f64,
    pub(super) operator_hermiticity: f64,
    pub(super) interpolant_defect: f64,
    pub(super) open_shell: bool,
    pub(super) columns_provenance: Provenance,
}

pub(super) fn finish(
    assembly: Assembly,
    multiplier_antihermiticity: f64,
    inputs: FinishInputs,
    report: ResponseReport,
) -> Result<PeriodicRamanTensor> {
    for value in assembly.dalpha_du.iter().flatten().flatten() {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the periodic Raman tensor is not finite".to_string(),
            ));
        }
    }
    let scale = max_abs_raman(&assembly.dalpha_du).max(f64::MIN_POSITIVE);
    let mut warnings = report.warnings.clone();
    if let Provenance::FiniteDifference { step } = inputs.columns_provenance {
        warnings.push(format!(
            "WARNING [provenance] periodic Raman: the F_R columns carry the retired the periodic AES F_R AES \
             finite-difference rows (step {step:.1e} bohr, DIAG_PERIODIC_AES_FR_FD); the tensor \
             reports Provenance::FiniteDifference"
        ));
    }
    Ok(PeriodicRamanTensor {
        sum_rule_residual: sum_rule_residual(&assembly.dalpha_du, inputs.primitive_atoms),
        asymmetry: asymmetry(&assembly.dalpha_du),
        covariant: assembly.covariant,
        dalpha_du: assembly.dalpha_du,
        polarizability: inputs.polarizability,
        volume: inputs.volume,
        boundary: inputs.boundary,
        replication: inputs.replication,
        metric_grid_residue: assembly.metric_grid_residue,
        interchange_residue: inputs.interchange_residue,
        multiplier_antihermiticity,
        imaginary_residue: assembly.imaginary / scale,
        imaginary_absolute: assembly.imaginary,
        operator_identity_defect: assembly.identity_defect,
        real_space_imaginary: inputs.real_space_imaginary,
        operator_hermiticity: inputs.operator_hermiticity,
        interpolant_defect: inputs.interpolant_defect,
        open_shell: inputs.open_shell,
        solve_count: PERIODIC_RAMAN_SOLVE_COUNT,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings,
        provenance: Provenance::from_convergence_with(
            inputs.columns_provenance,
            report.converged,
            report.max_residual,
            report.iterations,
        ),
    })
}

// ---------------------------------------------------------------------------
// The report-level driver (one function for the CLI, Python and ASE)
// ---------------------------------------------------------------------------

/// The grid residue (30.6*) above which the tensor is reported as NOT
/// converged in its replication, relative to `max |∂α/∂u|`.
pub const PERIODIC_RAMAN_GRID_RESIDUE_WARN: f64 = 1.0e-2;

/// The periodic Raman tensor of one primitive cell, its Γ modes with Raman
/// activities, the CLI lines and the design §2.2 report
/// ([`periodic_raman_report`]).
#[derive(Clone, Debug)]
pub struct PeriodicRamanReport {
    /// The library tensor, verbatim.
    pub tensor: PeriodicRamanTensor,
    /// The BvK replication the legs (and, when modes were asked for, the
    /// supercell Hessian) were built on.
    pub replication: [usize; 3],
    /// The Γ modes of the folded supercell Hessian with the per-primitive-cell
    /// Raman activities (`None` when not requested).
    pub modes: Option<Vec<crate::vibrational::VibrationalMode>>,
    /// The `q = 0` dynamical matrix the modes came from (Eh/bohr²,
    /// `3N_prim × 3N_prim`).
    pub dynamical_matrix: Option<Matrix>,
    /// `max |D − Dᵀ|` of that matrix BEFORE anything used it (the folded
    /// supercell Hessian is symmetric only through its translation
    /// invariance). MEASURED.
    pub dynamical_matrix_asymmetry: Option<f64>,
    /// The provenance of the MODE-PROJECTED activities: the periodic
    /// Hessian's, which sums the periodic finite-difference rows `FdRow` blocks
    /// (`FiniteDifference`), combined with the tensor's provenance.
    pub modes_provenance: Option<Provenance>,
    /// The SCC fixed point AND every solve behind the tensor converged.
    pub converged: bool,
    /// The Cartesian TENSOR's provenance ([`Provenance::Analytic`] for a
    /// converged run).
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Fold a BvK supercell Hessian (cell-major atoms) onto the `q = 0`
/// dynamical matrix of the primitive cell:
/// `D_{κγ,κ'γ'} = Σ_c H_{(0,κ,γ),(c,κ',γ')}`. Returns the matrix and
/// `max |D − Dᵀ|`.
pub(super) fn fold_gamma_dynamical_matrix(
    hessian: &Matrix,
    primitive_atoms: usize,
    cells: usize,
) -> Result<(Matrix, f64)> {
    let n = 3 * primitive_atoms;
    if hessian.nrows() != n * cells || hessian.ncols() != n * cells {
        return Err(GxtbError::DimensionMismatch {
            context: "Γ fold of the supercell Hessian".to_string(),
            expected: format!("{0}x{0}", n * cells),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for cell in 0..cells {
            for j in 0..n {
                out[(i, j)] += hessian[(i, cell * n + j)];
            }
        }
    }
    let mut asymmetry = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            asymmetry = asymmetry.max((out[(i, j)] - out[(j, i)]).abs());
        }
    }
    Ok((out, asymmetry))
}

/// The PERIODIC Raman tensor `∂α^cell/∂u` of one primitive cell on a BvK
/// `k` grid (theory §30, periodic Raman), and — when `with_modes` — its Γ modes
/// with Raman activities through the folded supercell Hessian.
///
/// The reference decides the engine (closed or collinear open shell). The
/// Cartesian tensor is ANALYTIC; the mode-projected activities carry the
/// periodic Hessian's `FiniteDifference` provenance (the periodic finite-difference rows) and the
/// line naming it. The tensor converges to its dense-`k` limit in
/// `replication`; the grid residue (30.6*) travels with it and raises a
/// WARNING above [`PERIODIC_RAMAN_GRID_RESIDUE_WARN`] of `max |∂α/∂u|`.
///
/// # Errors
/// A molecule or a reduced-dimensional cell, every refusal of the periodic electric-field response / the periodic open-shell response
/// stacks, any SCF, solver, kernel, Jet or Hessian failure.
pub fn periodic_raman_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    config: &ResponseSolverConfig,
    with_modes: bool,
) -> Result<PeriodicRamanReport> {
    let (supercell, mut state, options) = super::report::supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the periodic Raman tensor",
    )?;
    let tensor = periodic_raman_tensor(
        calculator,
        &mut state,
        &supercell.molecule,
        replication,
        &options,
        config,
        None,
    )?;
    let cells: usize = replication.iter().product();
    let primitive_atoms = supercell.primitive_atoms;
    let scale = tensor.max_abs();
    let axes = ["x", "y", "z"];
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Periodic Raman tensor dalpha^cell_ab/du_(atom,gamma) per PRIMITIVE cell (bohr^2; the \
         displacement as the Hellmann-Feynman index of the d/dk field response, theory 30) on a \
         {}x{}x{} BvK torus, {} reference, {} response solves",
        replication[0],
        replication[1],
        replication[2],
        if tensor.open_shell {
            "COLLINEAR OPEN-SHELL (per-spin k stack, coupled UCPHF kernels)"
        } else {
            "closed-shell"
        },
        tensor.solve_count
    ));
    log.say(format!(
        "  primitive cell volume {:.6} bohr^3, boundary {:?}; alpha^cell diag [{:.6}, {:.6}, \
         {:.6}] bohr^3",
        tensor.volume,
        tensor.boundary,
        tensor.polarizability[0][0],
        tensor.polarizability[1][1],
        tensor.polarizability[2][2]
    ));
    log.say(format!("  {}", super::report::TENSOR_HEADER.trim_start()));
    for (coordinate, entry) in tensor.dalpha_du.iter().enumerate() {
        let atom = coordinate / 3;
        let z = primitive.atoms()[atom].atomic_number;
        let mut line = format!("  u({atom:>3} Z={z:>3} {})", axes[coordinate % 3]);
        for row in entry {
            for value in row {
                line.push_str(&format!(" {value:11.6}"));
            }
        }
        log.say(line);
    }
    let residue_relative = if scale > 0.0 {
        tensor.metric_grid_residue / scale
    } else {
        0.0
    };
    log.say(format!(
        "  max |dalpha/du| {scale:.6e}; crystal-only covariant piece {:.3e}; asymmetry (a,b) \
         {:.3e}; acoustic sum rule {:.3e}",
        max_abs_raman(&tensor.covariant),
        tensor.asymmetry,
        tensor.sum_rule_residual
    ));
    log.say(format!(
        "  grid residue (theory 30.6*) {:.3e} (relative {residue_relative:.3e}); field-leg \
         interchange residue (23.15) {:.3e}. The tensor is the trapezoidal discretization of the \
         dense-k identity; it differs from the displacement derivative of alpha^cell on THIS grid \
         by a grid sum of total k derivatives (theory 30.13) and converges in N1 N2 N3",
        tensor.metric_grid_residue, tensor.interchange_residue
    ));
    log.say(format!(
        "  multiplier anti-Hermiticity {:.3e}, Im of the second-order traces {:.3e}, operator \
         identity defect {:.3e}, interpolant defect {:.3e}, |Omega - Omega^H| {:.3e}, Im b(T) \
         {:.3e}",
        tensor.multiplier_antihermiticity,
        tensor.imaginary_residue,
        tensor.operator_identity_defect,
        tensor.interpolant_defect,
        tensor.operator_hermiticity,
        tensor.real_space_imaginary
    ));
    for line in &tensor.warnings {
        log.warn(line.clone());
    }
    if !(residue_relative <= PERIODIC_RAMAN_GRID_RESIDUE_WARN) {
        log.warn(format!(
            "WARNING [periodic-raman] the grid residue is {residue_relative:.3e} of max \
             |dalpha/du| (threshold {PERIODIC_RAMAN_GRID_RESIDUE_WARN:.0e}): the tensor is NOT \
             converged in the {}x{}x{} replication; enlarge it until this number is small",
            replication[0], replication[1], replication[2]
        ));
    }
    let mut converged = tensor.converged && state.scc_converged;
    if !state.scc_converged {
        log.warn(format!(
            "WARNING [scf] the SCC fixed point was NOT reached in {} cycles; every number below \
             is a derivative of an unconverged density",
            state.scc_cycles
        ));
    }
    let provenance = Provenance::from_convergence_with(
        tensor.provenance,
        converged,
        tensor.residual,
        tensor.iterations,
    );
    let (mut modes, mut dynamical_matrix, mut dynamical_matrix_asymmetry, mut modes_provenance) =
        (None, None, None, None);
    if with_modes {
        let hessian =
            crate::hessian::analytic_hessian_report(calculator, &supercell.molecule, &options)?;
        let (folded, asymmetry) =
            fold_gamma_dynamical_matrix(&hessian.cartesian, primitive_atoms, cells)?;
        let (list, _projection, harmonic_warnings) =
            crate::vibrational::periodic_raman_modes(primitive, &folded, &tensor.dalpha_du)?;
        for line in hessian.warnings.iter().chain(harmonic_warnings.iter()) {
            log.warn(line.clone());
        }
        converged &= hessian.converged;
        // The activities stand on BOTH: a finite-difference Hessian row makes
        // them FiniteDifference, an unconverged solve anywhere Unconverged.
        let combined = match (hessian.provenance, provenance) {
            (Provenance::Unconverged { .. }, _) => hessian.provenance,
            (_, Provenance::Unconverged { .. }) => provenance,
            (Provenance::FiniteDifference { step }, _)
            | (_, Provenance::FiniteDifference { step }) => Provenance::FiniteDifference { step },
            (Provenance::Analytic, Provenance::Analytic) => Provenance::Analytic,
        };
        log.say(format!(
            "  Gamma modes of the folded {}x{}x{} supercell Hessian (|D - D^T| {asymmetry:.3e} \
             Eh/bohr^2), Raman activities per primitive cell, provenance {combined:?}:",
            replication[0], replication[1], replication[2]
        ));
        log.say("     mode   freq (cm^-1)   activity (A^4/amu)   depol   rigid".to_string());
        for (index, mode) in list.iter().enumerate() {
            log.say(format!(
                "    {index:>5} {:>14.4} {:>20.6} {:>7.4} {:>7}",
                mode.frequency_cm,
                mode.raman_activity_a4_amu.unwrap_or(0.0),
                mode.raman_depolarization.unwrap_or(0.0),
                mode.rigid_body
            ));
        }
        modes = Some(list);
        dynamical_matrix = Some(folded);
        dynamical_matrix_asymmetry = Some(asymmetry);
        modes_provenance = Some(combined);
    }
    log.say(format!(
        "  converged {converged}, worst relative CG residual {:.3e}, {} operator applications, \
         tensor provenance {provenance:?}",
        tensor.residual, tensor.iterations
    ));
    let (messages, warnings) = log.into_parts();
    Ok(PeriodicRamanReport {
        tensor,
        replication,
        modes,
        dynamical_matrix,
        dynamical_matrix_asymmetry,
        modes_provenance,
        converged,
        provenance,
        messages,
        warnings,
    })
}

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod validation;
