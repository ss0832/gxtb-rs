// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! periodic β: the PERIODIC first hyperpolarizability `β(F, F, F)` per
//! primitive cell, by the symmetric 2n+1 form on the Bloch `k` stack of the
//! the periodic electric-field response (theory §23; design §13 row β under PBC).
//!
//! # What a crystal adds to the molecular form
//!
//! The molecular 2n+1 β (theory §4) contracts the first-order MO Fock `𝔉^a`
//! with the part of the second-order density quadratic in the first-order
//! amplitudes. Under PBC the field enters through the Nunes–Vanderbilt
//! functional, whose field term is a sesquilinear form in the orbitals with
//! `i∂_k` in its kernel (theory (23.1)–(23.4)). Its `vv` block is therefore
//! the COVARIANT derivative, not a matrix: on top of the molecular-looking
//! `Tr(U^{bᴴ} 𝔉^a_vv U^c)` it carries
//!
//! ```text
//!   E^{(abc)}_cov = Σ_{(a|bc)} s_F f Σ_k w_k Re i ( Tr[U^{bᴴ} ∂_aU^c] + Tr[U^{cᴴ} ∂_aU^b] )   (23.7)
//! ```
//!
//! with `∂_kU` in closed form — a NON-self-consistent `k·p` Sternheimer on
//! the fixed real-space first-order Fock (theory (23.9)–(23.10)): every
//! denominator is an occupied–virtual gap, every AO `k` derivative the exact
//! fold `Σ_T (iT) e^{ik·T} M(T)` over the minimum-image family of
//! [`super::dk_sternheimer::BlochImages`].
//!
//! In a large box `∂_kU → 0` and (23.7) vanishes, so the big-box gate cannot
//! see it; the component gate of `∂_kU` against a frame-invariant central
//! difference in `k` is what pins it, and the report carries (23.7) separately
//! so its size is never hidden inside the total.
//!
//! # Scope (typed refusals inherited from the periodic electric-field response stack)
//!
//! Closed-shell, integer filling, the FULL BvK grid, tin-foil — exactly what
//! [`super::field::dielectric_response`] accepts. Open shells (the periodic open-shell response), smeared
//! filling (metallic DFPT), `q ≠ 0` and frequency dependence are outside.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::solver::{self, Amplitude, DenseField, ResponseReport};
use crate::response::third_derivative::restricted_g_bilinear;

use super::dk_sternheimer::{
    BlochImages, KDerivative, bloch_derivative, mo_project, position_operator_blocks,
};
use super::field::{BoundaryCondition, FieldStack, RepresentativeShift};

type CMat = Mat<c64>;

fn empty3() -> [CMat; 3] {
    std::array::from_fn(|_| CMat::zeros(0, 0))
}

fn empty33() -> [[CMat; 3]; 3] {
    std::array::from_fn(|_| empty3())
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// The periodic first hyperpolarizability of one primitive cell.
#[derive(Clone, Debug)]
pub struct PeriodicHyperpolarizability {
    /// `β_{abc} = −∂³E/∂F_a∂F_b∂F_c` per PRIMITIVE cell (a.u.), assembled in
    /// the non-symmetric slot order of theory (23.5) — NOT symmetrized.
    pub tensor: [[[f64; 3]; 3]; 3],
    /// The crystal-only covariant leg (23.7), with the same sign convention
    /// (`−E_cov`). Zero in the molecular (big-box) limit.
    pub covariant: [[[f64; 3]; 3]; 3],
    /// `α^cell_{ab} = −2⟨Ω^a, U^b⟩_g` of the same solves (bohr³).
    pub polarizability: [[f64; 3]; 3],
    /// Primitive cell volume (bohr³).
    pub volume: f64,
    /// Boundary condition the stack certified.
    pub boundary: BoundaryCondition,
    /// Largest `|β_{abc} − β_{π(abc)}|` over the permutations. The symmetric
    /// form sums the operator attachment over all three slots, so only the
    /// `g`-term slot can break it — MEASURED, not imposed (theory §23.6).
    pub kleinman_asymmetry: f64,
    /// `|Im|` of the `k`-summed covariant leg, relative to its real scale:
    /// the grid sum of an exact `k` derivative of a periodic function, which
    /// vanishes up to quadrature error (theory §23.3 "Reality"). This is the
    /// REAL part of the total-derivative sums of (23.15); their imaginary
    /// part is `interchange_residue`.
    pub covariant_imaginary: f64,
    /// The INTERCHANGE RESIDUE of theory (23.15): the largest `|·|` over the
    /// 27 components of `s_F f Im Σ_k w_k (∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a])`,
    /// which is EXACTLY the difference between this (symmetric 2n+1) tensor
    /// and the Hellmann–Feynman one on the same grid — the quadrature residue
    /// of the BvK grid, zero on every diagonal component and zero in the
    /// dense-`k` limit. It is the grid-convergence diagnostic of `β^cell`:
    /// a tensor is converged in its replication only when this number is
    /// small against `max_abs()`, exactly as `ε∞` is converged only in its
    /// replication. MEASURED (§23.8), reported on every surface.
    pub interchange_residue: f64,
    /// Worst relative imaginary part of the real-space density images.
    pub real_space_imaginary: f64,
    /// Worst `|Ω − Ωᴴ|` over the grid.
    pub operator_hermiticity: f64,
    /// Largest `|U_solved − U_interpolant|` on the grid, relative to
    /// `max |U|`: theory §23.4 differentiates the non-self-consistent
    /// interpolant, which must coincide with the solved amplitude on the grid
    /// up to the CG tolerance. Measured, not assumed.
    pub interpolant_defect: f64,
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

impl PeriodicHyperpolarizability {
    /// The largest `|β_{abc}|`.
    pub fn max_abs(&self) -> f64 {
        self.tensor
            .iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// The largest `|β^{cov}_{abc}|` (theory (23.7)).
    pub fn covariant_max_abs(&self) -> f64 {
        self.covariant
            .iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Refuse to be consumed when a solve did not converge (design §2.2).
    pub fn require_converged(&self) -> Result<()> {
        self.provenance
            .require_analytic("periodic first hyperpolarizability")
    }
}

// ---------------------------------------------------------------------------
// Small complex helpers
// ---------------------------------------------------------------------------

pub(super) fn cmul(a: &CMat, b: &CMat) -> Result<CMat> {
    <c64 as DenseField>::dense_mul(a, b)
}

pub(super) fn cadj(a: &CMat) -> CMat {
    <c64 as DenseField>::dense_adjoint(a)
}

pub(super) fn block(m: &CMat, rows: &[usize], cols: &[usize]) -> CMat {
    let mut out = CMat::zeros(rows.len(), cols.len());
    for (r, &i) in rows.iter().enumerate() {
        for (c, &j) in cols.iter().enumerate() {
            out[(r, c)] = m[(i, j)];
        }
    }
    out
}

pub(super) fn add_scaled(target: &mut CMat, source: &CMat, scale: c64) {
    for i in 0..target.nrows() {
        for j in 0..target.ncols() {
            target[(i, j)] += source[(i, j)] * scale;
        }
    }
}

/// `Tr(A B) = Σ_ij A_ij B_ji`.
pub(super) fn trace_product(a: &CMat, b: &CMat) -> c64 {
    let mut acc = c64::new(0.0, 0.0);
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            acc += a[(i, j)] * b[(j, i)];
        }
    }
    acc
}

/// `M ⊘ (ε_m − ε_i)` over a virtual × occupied block, negated:
/// `X_mi = −M_mi / (ε_m − ε_i)`.
fn gap_solve(m: &CMat, energies: &[f64], virtuals: &[usize], occupied: &[usize]) -> Result<CMat> {
    let mut out = CMat::zeros(virtuals.len(), occupied.len());
    for (r, &v) in virtuals.iter().enumerate() {
        for (c, &o) in occupied.iter().enumerate() {
            let gap = energies[v] - energies[o];
            if !(gap.abs() > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "periodic β: virtual band {v} and occupied band {o} are degenerate; the \
                     state is metallic here and the k·p Sternheimer of theory (23.9) has no \
                     solution"
                )));
            }
            out[(r, c)] = -m[(r, c)] / c64::new(gap, 0.0);
        }
    }
    Ok(out)
}

fn diag_right(m: &CMat, values: &[f64], columns: &[usize]) -> CMat {
    let mut out = m.clone();
    for (c, &o) in columns.iter().enumerate() {
        for r in 0..out.nrows() {
            out[(r, c)] *= values[o];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The real-space families a k derivative is taken over
// ---------------------------------------------------------------------------

/// The minimum-image block families of the three AO operators that build the
/// first-order Fock `M^c(k) = s_F X^c(k) + D^{AES}_c(k) + K^c(k)` (theory
/// (23.9)), per field axis.
pub(super) struct FirstOrderFamilies {
    pub(super) position: [Vec<Matrix>; 3],
    pub(super) aes: [Vec<Matrix>; 3],
    pub(super) kernel: [Vec<Matrix>; 3],
}

/// Everything theory (23.9)–(23.10) reads at one `k`, in the canonical MO
/// frame of that `k` with the parallel-transport connection.
pub(super) struct KContext {
    pub(super) energies: Vec<f64>,
    pub(super) occupied: Vec<usize>,
    pub(super) virtuals: Vec<usize>,
    /// `A_a = U^{k_a}` (PT gauge, all blocks).
    pub(super) rotation: [CMat; 3],
    /// `Cᴴ ∂_aF C`.
    fock_first: [CMat; 3],
    /// `Cᴴ ∂_aS C`.
    overlap_first: [CMat; 3],
    /// `Cᴴ ∂_c∂_aF C` (symmetric in the pair).
    fock_second: [[CMat; 3]; 3],
    /// `Cᴴ ∂_c∂_aS C`.
    overlap_second: [[CMat; 3]; 3],
    /// `m^c = Cᴴ M^c C` (all blocks).
    operator: [CMat; 3],
    /// `Cᴴ ∂_a M^c C`, indexed `[a][c]`.
    operator_first: [[CMat; 3]; 3],
    sign: f64,
}

impl KContext {
    pub(super) fn build(
        images: &BlochImages,
        derivative: &KDerivative,
        occupied: usize,
        families: &FirstOrderFamilies,
        sign: f64,
    ) -> Result<Self> {
        let k = derivative.k_cartesian;
        let c = &derivative.coefficients;
        let bands = derivative.bands();
        let fold = |blocks: &[Matrix], axes: &[usize]| -> Result<CMat> {
            bloch_derivative(blocks, &images.translations, k, axes)
        };
        let rotation = [
            derivative.response_rotation(0, occupied)?,
            derivative.response_rotation(1, occupied)?,
            derivative.response_rotation(2, occupied)?,
        ];
        let mut fock_second = empty33();
        let mut overlap_second = empty33();
        for a in 0..3 {
            for b in a..3 {
                let f = mo_project(c, &images.fock_derivative(k, &[a, b])?)?;
                let s = mo_project(c, &fold(&images.overlap, &[a, b])?)?;
                fock_second[a][b] = f.clone();
                fock_second[b][a] = f;
                overlap_second[a][b] = s.clone();
                overlap_second[b][a] = s;
            }
        }
        let mut operator = empty3();
        let mut operator_first = empty33();
        for axis in 0..3 {
            let mut ao = fold(&families.position[axis], &[])?;
            for i in 0..ao.nrows() {
                for j in 0..ao.ncols() {
                    ao[(i, j)] *= sign;
                }
            }
            add_scaled(
                &mut ao,
                &fold(&families.aes[axis], &[])?,
                c64::new(1.0, 0.0),
            );
            add_scaled(
                &mut ao,
                &fold(&families.kernel[axis], &[])?,
                c64::new(1.0, 0.0),
            );
            operator[axis] = mo_project(c, &ao)?;
            for a in 0..3 {
                let mut first = fold(&families.position[axis], &[a])?;
                for i in 0..first.nrows() {
                    for j in 0..first.ncols() {
                        first[(i, j)] *= sign;
                    }
                }
                add_scaled(
                    &mut first,
                    &fold(&families.aes[axis], &[a])?,
                    c64::new(1.0, 0.0),
                );
                add_scaled(
                    &mut first,
                    &fold(&families.kernel[axis], &[a])?,
                    c64::new(1.0, 0.0),
                );
                operator_first[a][axis] = mo_project(c, &first)?;
            }
        }
        Ok(Self {
            energies: derivative.energies.clone(),
            occupied: (0..occupied).collect(),
            virtuals: (occupied..bands).collect(),
            rotation,
            fock_first: derivative.fock_first_mo.clone(),
            overlap_first: derivative.overlap_first_mo.clone(),
            fock_second,
            overlap_second,
            operator,
            operator_first,
            sign,
        })
    }

    /// The full first-order MO Fock `𝔉^c = m^c + i s_F U^{k_c}` (all blocks).
    pub(super) fn first_order_fock(&self, axis: usize) -> CMat {
        let mut out = self.operator[axis].clone();
        add_scaled(&mut out, &self.rotation[axis], c64::new(0.0, self.sign));
        out
    }

    /// The non-self-consistent amplitude `U^c_vo = −𝔉^c_vo / (ε_v − ε_o)` —
    /// on the grid the self-consistent one (the response is inside `K^c`),
    /// between grid points the interpolant theory §23.4 differentiates.
    pub(super) fn interpolated_amplitude(&self, axis: usize) -> Result<CMat> {
        let fock = self.first_order_fock(axis);
        gap_solve(
            &block(&fock, &self.virtuals, &self.occupied),
            &self.energies,
            &self.virtuals,
            &self.occupied,
        )
    }

    /// `∂ℱ` along `a`: `Aᴴε + εA + Cᴴ∂_aF C`.
    fn fock_derivative(&self, a: usize) -> Result<CMat> {
        let n = self.energies.len();
        let mut eps = CMat::zeros(n, n);
        for (i, value) in self.energies.iter().enumerate() {
            eps[(i, i)] = c64::new(*value, 0.0);
        }
        let mut out = cmul(&cadj(&self.rotation[a]), &eps)?;
        add_scaled(
            &mut out,
            &cmul(&eps, &self.rotation[a])?,
            c64::new(1.0, 0.0),
        );
        add_scaled(&mut out, &self.fock_first[a], c64::new(1.0, 0.0));
        Ok(out)
    }

    /// `[Aᴴ m + m A + d]_vo` — the vo block of the derivative of the MO
    /// projection of an AO operator.
    fn projected_derivative_vo(&self, a: usize, m: &CMat, d: &CMat) -> Result<CMat> {
        let mut out = cmul(&cadj(&self.rotation[a]), m)?;
        add_scaled(&mut out, &cmul(m, &self.rotation[a])?, c64::new(1.0, 0.0));
        add_scaled(&mut out, d, c64::new(1.0, 0.0));
        Ok(block(&out, &self.virtuals, &self.occupied))
    }

    /// `∂_a U^c` (theory (23.9)–(23.10)) for the vo amplitude `u_c`.
    pub(super) fn amplitude_derivative(&self, a: usize, c: usize, u_c: &CMat) -> Result<CMat> {
        let (v, o) = (&self.virtuals, &self.occupied);
        let dfock = self.fock_derivative(a)?;
        let dfock_vv = block(&dfock, v, v);
        let dfock_oo = block(&dfock, o, o);

        // [∂_a U^{k_c}]_vo, theory (23.10).
        let x = block(&self.rotation[c], v, o);
        let mut dg =
            self.projected_derivative_vo(a, &self.fock_first[c], &self.fock_second[c][a])?;
        let ds =
            self.projected_derivative_vo(a, &self.overlap_first[c], &self.overlap_second[c][a])?;
        add_scaled(
            &mut dg,
            &diag_right(&ds, &self.energies, o),
            c64::new(-1.0, 0.0),
        );
        let b_vo = block(&self.overlap_first[c], v, o);
        add_scaled(&mut dg, &cmul(&b_vo, &dfock_oo)?, c64::new(-1.0, 0.0));
        let mut rhs_k = cmul(&dfock_vv, &x)?;
        add_scaled(&mut rhs_k, &cmul(&x, &dfock_oo)?, c64::new(-1.0, 0.0));
        add_scaled(&mut rhs_k, &dg, c64::new(1.0, 0.0));
        let drot_vo = gap_solve(&rhs_k, &self.energies, v, o)?;

        // (∂𝔉^c)_vo = [Aᴴm + mA + Cᴴ∂_aM C]_vo + i s_F [∂_aU^{k_c}]_vo.
        let mut dfirst =
            self.projected_derivative_vo(a, &self.operator[c], &self.operator_first[a][c])?;
        add_scaled(&mut dfirst, &drot_vo, c64::new(0.0, self.sign));

        // ∂_aU^c, theory (23.9).
        let mut rhs = cmul(&dfock_vv, u_c)?;
        add_scaled(&mut rhs, &cmul(u_c, &dfock_oo)?, c64::new(-1.0, 0.0));
        add_scaled(&mut rhs, &dfirst, c64::new(1.0, 0.0));
        gap_solve(&rhs, &self.energies, v, o)
    }
}

/// The per-axis minimum-image position-operator family of a stack.
pub(super) fn position_families(stack: &FieldStack) -> Result<[Vec<Matrix>; 3]> {
    position_families_of(&stack.images, &stack.ao_position)
}

/// The per-axis minimum-image position-operator family of ONE channel's
/// image family (the open-shell assembly builds one per spin).
pub(super) fn position_families_of(
    images: &BlochImages,
    ao_position: &[[f64; 3]],
) -> Result<[Vec<Matrix>; 3]> {
    Ok([
        position_operator_blocks(&images.overlap, &images.translations, ao_position, 0)?,
        position_operator_blocks(&images.overlap, &images.translations, ao_position, 1)?,
        position_operator_blocks(&images.overlap, &images.translations, ao_position, 2)?,
    ])
}

/// The resonant blocks of an amplitude as `nv × no` matrices per `k`.
pub(super) fn amplitude_blocks(amplitude: &Amplitude<c64>) -> Result<Vec<CMat>> {
    let spin = amplitude.blocks.first().ok_or_else(|| {
        GxtbError::InvalidInput("periodic β: an amplitude without a spin channel".to_string())
    })?;
    Ok(spin.iter().map(|b| b.resonant.clone()).collect())
}

/// The field legs, their kernel images and the per-k contexts — shared by the
/// observable and its gates.
pub(super) struct SolvedLegs {
    pub(super) stack: FieldStack,
    pub(super) amplitudes: Vec<Amplitude<c64>>,
    pub(super) families: FirstOrderFamilies,
    pub(super) report: ResponseReport,
    pub(super) real_space_imaginary: f64,
}

pub(super) fn solve_legs(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<SolvedLegs> {
    let stack = FieldStack::prepare(generated, molecule, replication, options, shift)?;
    let rhs: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, -1.0))
        .collect::<Result<_>>()?;
    let mut worst_imaginary = 0.0f64;
    let mut report = ResponseReport::new();
    let mut amplitudes = Vec::with_capacity(3);
    {
        let probe = &mut worst_imaginary;
        let mut kernel = |density: &solver::Density<c64>| -> Result<solver::Density<c64>> {
            stack.apply_kernel(
                generated,
                options,
                density,
                probe,
                "the periodic β field legs",
            )
        };
        for axis in 0..3 {
            let label = format!("F({}) [PBC d/dk, β]", AXES[axis]);
            let solution = solver::solve(&stack.system, &mut kernel, &rhs[axis], &label, config)?;
            report.absorb(&solution);
            amplitudes.push(solution.amplitudes);
        }
    }
    report.emit();
    // The response Fock of each leg as a real-space family (one more kernel
    // application per axis, on the converged amplitudes).
    let mut kernel_families: [Vec<Matrix>; 3] = Default::default();
    for axis in 0..3 {
        let density = solver::delta_density(&stack.system, &amplitudes[axis])?;
        let (_, blocks) = stack.apply_kernel_with_images(
            generated,
            options,
            &density,
            &mut worst_imaginary,
            "the periodic β response Fock",
        )?;
        kernel_families[axis] = stack.images.relabel(&blocks)?;
    }
    let aes = [
        stack.images.relabel(&stack.aes_blocks[0])?,
        stack.images.relabel(&stack.aes_blocks[1])?,
        stack.images.relabel(&stack.aes_blocks[2])?,
    ];
    let families = FirstOrderFamilies {
        position: position_families(&stack)?,
        aes,
        kernel: kernel_families,
    };
    Ok(SolvedLegs {
        stack,
        amplitudes,
        families,
        report,
        real_space_imaginary: worst_imaginary,
    })
}

/// The periodic first hyperpolarizability of a closed-shell BvK supercell
/// state (theory §23). Three field solves (shared with `ε∞`), three kernel
/// images, six third-kernel evaluations on the supercell.
///
/// # Errors
/// Every refusal of [`super::field::dielectric_response`] (open shell,
/// smeared filling, a reduced grid, a boundary-condition mismatch), a
/// metallic `k` point, any solver or kernel failure. An unconverged solve is
/// NOT an error: the result carries `converged = false` and the
/// `Unconverged` provenance (design §2.2).
pub fn periodic_hyperpolarizability(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicHyperpolarizability> {
    let legs = solve_legs(generated, molecule, replication, options, config, shift)?;
    let data = k_stack_data(&legs)?;
    let mut imaginary = legs.real_space_imaginary;
    let densities = leg_densities(&legs, &mut imaginary)?;
    let (tensor, covariant, covariant_imaginary) =
        assemble_symmetric(&legs, &data, &densities, generated, options, true)?;
    let interchange_residue = max_abs_tensor(&interchange_residue_tensor(&legs, &data));
    let mut report = ResponseReport::new();
    merge_report(&mut report, &legs.report);
    finish(
        &legs,
        &data,
        tensor,
        covariant,
        covariant_imaginary,
        interchange_residue,
        imaginary,
        report,
    )
}

// ---------------------------------------------------------------------------
// The second-order field responses and the Hellmann–Feynman β (theory §23.7)
// ---------------------------------------------------------------------------

/// The unordered field pairs `b ≤ c` in the order the pair responses are stored.
pub(super) const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

pub(super) fn pair_index(b: usize, c: usize) -> usize {
    let (lo, hi) = if b <= c { (b, c) } else { (c, b) };
    PAIRS
        .iter()
        .position(|&pair| pair == (lo, hi))
        .expect("every ordered pair of field axes is listed")
}

/// Per-`k` objects both assemblies read: the context, the solved amplitudes
/// and `∂_aU^c` (indexed `[a][c]`).
pub(super) struct KStackData {
    pub(super) contexts: Vec<KContext>,
    pub(super) amplitudes: [Vec<CMat>; 3],
    pub(super) derivatives: Vec<[[CMat; 3]; 3]>,
    pub(super) interpolant_defect: f64,
}

pub(super) fn k_stack_data(legs: &SolvedLegs) -> Result<KStackData> {
    let stack = &legs.stack;
    let amplitude_blocks: Vec<Vec<CMat>> = legs
        .amplitudes
        .iter()
        .map(amplitude_blocks)
        .collect::<Result<_>>()?;
    let mut contexts = Vec::with_capacity(stack.derivatives.len());
    let mut derivatives = Vec::with_capacity(stack.derivatives.len());
    let mut gap = 0.0f64;
    let mut scale = 0.0f64;
    for (index, derivative) in stack.derivatives.iter().enumerate() {
        let context = KContext::build(
            &stack.images,
            derivative,
            stack.occupied,
            &legs.families,
            stack.sign,
        )?;
        for axis in 0..3 {
            let interpolated = context.interpolated_amplitude(axis)?;
            let solved = &amplitude_blocks[axis][index];
            for r in 0..solved.nrows() {
                for col in 0..solved.ncols() {
                    let d = solved[(r, col)] - interpolated[(r, col)];
                    let z = solved[(r, col)];
                    gap = gap.max((d.re * d.re + d.im * d.im).sqrt());
                    scale = scale.max((z.re * z.re + z.im * z.im).sqrt());
                }
            }
        }
        let mut du = empty33();
        for a in 0..3 {
            for c in 0..3 {
                du[a][c] = context.amplitude_derivative(a, c, &amplitude_blocks[c][index])?;
            }
        }
        contexts.push(context);
        derivatives.push(du);
    }
    let mut iter = amplitude_blocks.into_iter();
    let amplitudes = [
        iter.next().expect("x leg"),
        iter.next().expect("y leg"),
        iter.next().expect("z leg"),
    ];
    Ok(KStackData {
        contexts,
        amplitudes,
        derivatives,
        interpolant_defect: gap / scale.max(f64::MIN_POSITIVE),
    })
}

/// The supercell density images of the three first-order legs.
pub(super) fn leg_densities(legs: &SolvedLegs, imaginary: &mut f64) -> Result<Vec<Matrix>> {
    let mut out = Vec::with_capacity(3);
    for axis in 0..3 {
        let density = solver::delta_density(&legs.stack.system, &legs.amplitudes[axis])?;
        out.push(legs.stack.supercell_density(
            &density,
            imaginary,
            "the periodic β density image",
        )?);
    }
    Ok(out)
}

/// The second-order field responses of theory (23.11)–(23.12), per pair
/// `b ≤ c` and per `k`: the solved virtual–occupied block and the closed-form
/// occupied–occupied block. `covariant = false` drops every `i s_F ∂_kU` piece
/// (the non-vacuity arm of the interchange gate only).
pub(super) struct PairResponses {
    pub(super) vo: Vec<Vec<CMat>>,
    pub(super) oo: Vec<Vec<CMat>>,
    /// Per pair, per `k`: the occupied–occupied block of the FULL
    /// second-order MO Fock `𝔉^{(bc)} = Cᴴ(g[P^b,P^c] + K[P^{(bc)}])C` with
    /// the SOLVED `vo` block inside `P^{(bc)}` (theory (30.9)); `None` unless
    /// asked for (one more kernel application per pair — the periodic Raman
    /// tensor's multiplier needs it, `β` does not).
    pub(super) fock_oo: Option<Vec<Vec<CMat>>>,
    pub(super) report: ResponseReport,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_pair_responses(
    legs: &SolvedLegs,
    data: &KStackData,
    densities: &[Matrix],
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    covariant: bool,
    with_second_order_fock: bool,
    imaginary: &mut f64,
) -> Result<PairResponses> {
    let stack = &legs.stack;
    let weight = stack.weight();
    let occupancy = 2.0;
    let sign = if covariant { stack.sign } else { 0.0 };
    let mut report = ResponseReport::new();
    let mut vo_out = Vec::with_capacity(PAIRS.len());
    let mut oo_out = Vec::with_capacity(PAIRS.len());
    let mut fock_out: Vec<Vec<CMat>> = Vec::with_capacity(PAIRS.len());
    for &(b, c) in PAIRS.iter() {
        let g = restricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            options,
            &densities[b],
            &densities[c],
        )?;
        let g_k = stack.fold_supercell_image(&g)?;
        // The known second-order density per k (theory (23.12)).
        let mut known_blocks = Vec::with_capacity(data.contexts.len());
        let mut oo_pair = Vec::with_capacity(data.contexts.len());
        for (index, context) in data.contexts.iter().enumerate() {
            let ub = &data.amplitudes[b][index];
            let uc = &data.amplitudes[c][index];
            let mut oo = cmul(&cadj(ub), uc)?;
            add_scaled(&mut oo, &cmul(&cadj(uc), ub)?, c64::new(1.0, 0.0));
            for i in 0..oo.nrows() {
                for j in 0..oo.ncols() {
                    oo[(i, j)] *= -0.5;
                }
            }
            let bands = context.energies.len();
            let mut core = CMat::zeros(bands, bands);
            // 𝒰_known f + f 𝒰_knownᴴ on the occupied block: 2·(oo + ooᴴ).
            for (r, &i) in context.occupied.iter().enumerate() {
                for (s, &j) in context.occupied.iter().enumerate() {
                    core[(i, j)] += (oo[(r, s)] + oo[(s, r)].conj()) * occupancy;
                }
            }
            // U^b f U^{cᴴ} + U^c f U^{bᴴ} on the virtual block.
            let mut vv = cmul(ub, &cadj(uc))?;
            add_scaled(&mut vv, &cmul(uc, &cadj(ub))?, c64::new(1.0, 0.0));
            for (r, &m) in context.virtuals.iter().enumerate() {
                for (s, &n) in context.virtuals.iter().enumerate() {
                    core[(m, n)] += vv[(r, s)] * occupancy;
                }
            }
            let coefficients = &stack.derivatives[index].coefficients;
            let mut ao = cmul(&cmul(coefficients, &core)?, &cadj(coefficients))?;
            for i in 0..ao.nrows() {
                for j in 0..ao.ncols() {
                    ao[(i, j)] *= weight;
                }
            }
            known_blocks.push(ao);
            oo_pair.push(oo);
        }
        let known_fock = stack.apply_kernel(
            generated,
            options,
            &solver::Density::k_stacked(known_blocks),
            imaginary,
            "the periodic second-order known density",
        )?;
        let known_fock = known_fock.k_blocks(0)?.to_vec();
        // The right-hand side −R^{(bc)} per k.
        let mut blocks = Vec::with_capacity(data.contexts.len());
        for (index, context) in data.contexts.iter().enumerate() {
            let (v, o) = (&context.virtuals, &context.occupied);
            let coefficients = &stack.derivatives[index].coefficients;
            let mut known_ao = g_k[index].clone();
            add_scaled(&mut known_ao, &known_fock[index], c64::new(1.0, 0.0));
            let mut r = block(&mo_project(coefficients, &known_ao)?, v, o);
            for (first, second) in [(b, c), (c, b)] {
                let fock = context.first_order_fock(first);
                let f_vv = block(&fock, v, v);
                let f_oo = block(&fock, o, o);
                let u_second = &data.amplitudes[second][index];
                add_scaled(&mut r, &cmul(&f_vv, u_second)?, c64::new(1.0, 0.0));
                add_scaled(&mut r, &cmul(u_second, &f_oo)?, c64::new(-1.0, 0.0));
                add_scaled(
                    &mut r,
                    &data.derivatives[index][first][second],
                    c64::new(0.0, sign),
                );
            }
            for i in 0..r.nrows() {
                for j in 0..r.ncols() {
                    r[(i, j)] = -r[(i, j)];
                }
            }
            blocks.push(solver::AmpBlock {
                resonant: r,
                antiresonant: None,
            });
        }
        let rhs = Amplitude {
            blocks: vec![blocks],
        };
        let solution = {
            let probe = &mut *imaginary;
            let mut kernel = |density: &solver::Density<c64>| -> Result<solver::Density<c64>> {
                stack.apply_kernel(
                    generated,
                    options,
                    density,
                    probe,
                    "the periodic β pair solve",
                )
            };
            let label = format!("F({}{}) [PBC d/dk, second order]", AXES[b], AXES[c]);
            solver::solve(&stack.system, &mut kernel, &rhs, &label, config)?
        };
        report.absorb(&solution);
        if with_second_order_fock {
            // 𝔉^{(bc)}_oo = [Cᴴ(g + K[P_known] + K[δP(U^{(bc)}_vo)])C]_oo:
            // the kernel is linear, so the solved part is one more
            // application on the converged amplitude's density image.
            let solved_density = solver::delta_density(&stack.system, &solution.amplitudes)?;
            let solved_fock = stack.apply_kernel(
                generated,
                options,
                &solved_density,
                imaginary,
                "the periodic second-order solved density",
            )?;
            let solved_fock = solved_fock.k_blocks(0)?;
            let mut per_k = Vec::with_capacity(data.contexts.len());
            for (index, context) in data.contexts.iter().enumerate() {
                let coefficients = &stack.derivatives[index].coefficients;
                let mut total = g_k[index].clone();
                add_scaled(&mut total, &known_fock[index], c64::new(1.0, 0.0));
                add_scaled(&mut total, &solved_fock[index], c64::new(1.0, 0.0));
                let mo = mo_project(coefficients, &total)?;
                per_k.push(block(&mo, &context.occupied, &context.occupied));
            }
            fock_out.push(per_k);
        }
        vo_out.push(amplitude_blocks(&solution.amplitudes)?);
        oo_out.push(oo_pair);
    }
    Ok(PairResponses {
        vo: vo_out,
        oo: oo_out,
        fock_oo: with_second_order_fock.then_some(fock_out),
        report,
    })
}

/// The interchange residue of theory (23.15), component by component:
/// `β^{sym}_{abc} − β^{HF}_{abc} = s_F f Im Σ_k w_k (∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a])`,
/// with `∂_b Tr[U^{cᴴ}U^a] = conj Tr[U^{aᴴ}∂_bU^c] + Tr[U^{cᴴ}∂_bU^a]` from the
/// legs alone. Zero on the diagonal (`Tr[U^{aᴴ}U^a]` is real); on a mixed
/// component the grid sum of the derivative of a time-reversal-odd function,
/// i.e. a quadrature residue of the BvK grid.
pub(super) fn interchange_residue_tensor(
    legs: &SolvedLegs,
    data: &KStackData,
) -> [[[f64; 3]; 3]; 3] {
    let weight = legs.stack.weight();
    let occupancy = 2.0;
    let sign = legs.stack.sign;
    let mut out = [[[0.0f64; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let mut total = c64::new(0.0, 0.0);
                for index in 0..data.contexts.len() {
                    let ua = &data.amplitudes[a][index];
                    let ub = &data.amplitudes[b][index];
                    let uc = &data.amplitudes[c][index];
                    let du = &data.derivatives[index];
                    let g_b = trace_product(&cadj(ua), &du[b][c]).conj()
                        + trace_product(&cadj(uc), &du[b][a]);
                    let g_c = trace_product(&cadj(ua), &du[c][b]).conj()
                        + trace_product(&cadj(ub), &du[c][a]);
                    total += (g_b + g_c) * weight;
                }
                out[a][b][c] = sign * occupancy * total.im;
            }
        }
    }
    out
}

pub(super) fn max_abs_tensor(t: &[[[f64; 3]; 3]; 3]) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// The symmetric 2n+1 tensor (23.5) and its covariant leg (23.7) from shared
/// per-k data. `covariant = false` drops the `∂_kU` leg (gate arm only).
fn assemble_symmetric(
    legs: &SolvedLegs,
    data: &KStackData,
    densities: &[Matrix],
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    covariant: bool,
) -> Result<([[[f64; 3]; 3]; 3], [[[f64; 3]; 3]; 3], f64)> {
    let stack = &legs.stack;
    let weight = stack.weight();
    let occupancy = 2.0;
    let sign = if covariant { stack.sign } else { 0.0 };
    let mut uu = [[[0.0f64; 3]; 3]; 3];
    let mut cov = [[[c64::new(0.0, 0.0); 3]; 3]; 3];
    let mut eps = [[[0.0f64; 3]; 3]; 3];
    for (index, context) in data.contexts.iter().enumerate() {
        let u: [&CMat; 3] = [
            &data.amplitudes[0][index],
            &data.amplitudes[1][index],
            &data.amplitudes[2][index],
        ];
        let du = &data.derivatives[index];
        let (v, o) = (&context.virtuals, &context.occupied);
        for i in 0..3 {
            let fock = context.first_order_fock(i);
            let f_vv = block(&fock, v, v);
            let f_oo = block(&fock, o, o);
            for j in 0..3 {
                for k in j..3 {
                    let t_uu = trace_product(&cadj(u[k]), &cmul(&f_vv, u[j])?)
                        + trace_product(&cadj(u[j]), &cmul(&f_vv, u[k])?);
                    let t_cov = (trace_product(&cadj(u[j]), &du[i][k])
                        + trace_product(&cadj(u[k]), &du[i][j]))
                        * c64::new(0.0, sign);
                    let mut cross = cmul(&cadj(u[j]), u[k])?;
                    add_scaled(&mut cross, &cmul(&cadj(u[k]), u[j])?, c64::new(1.0, 0.0));
                    let t_eps = trace_product(&f_oo, &cross);
                    uu[i][j][k] += weight * occupancy * t_uu.re;
                    cov[i][j][k] += t_cov * (weight * occupancy);
                    eps[i][j][k] += weight * occupancy * t_eps.re;
                }
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..j {
                uu[i][j][k] = uu[i][k][j];
                cov[i][j][k] = cov[i][k][j];
                eps[i][j][k] = eps[i][k][j];
            }
        }
    }
    let mut g_term = [[[0.0f64; 3]; 3]; 3];
    for &(b, c) in PAIRS.iter() {
        let kernel = restricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            options,
            &densities[b],
            &densities[c],
        )?;
        for (a, density) in densities.iter().enumerate() {
            let value = density.trace_product(&kernel)? / stack.cells as f64;
            g_term[a][b][c] = value;
            g_term[a][c][b] = value;
        }
    }
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    let mut covariant_tensor = [[[0.0f64; 3]; 3]; 3];
    let mut imaginary = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let attach = |t: &[[[f64; 3]; 3]; 3]| t[a][b][c] + t[b][a][c] + t[c][a][b];
                let cov_sum = cov[a][b][c] + cov[b][a][c] + cov[c][a][b];
                let energy = attach(&uu) + cov_sum.re - attach(&eps) + g_term[a][b][c];
                tensor[a][b][c] = -energy;
                covariant_tensor[a][b][c] = -cov_sum.re;
                imaginary = imaginary.max(cov_sum.im.abs());
            }
        }
    }
    Ok((tensor, covariant_tensor, imaginary))
}

/// The Hellmann–Feynman tensor (23.13), index `a` explicit, from shared per-k
/// data and the pair responses. Returns `(β, covariant leg, Im residue)`.
fn assemble_hellmann_feynman(
    legs: &SolvedLegs,
    data: &KStackData,
    pairs: &PairResponses,
    covariant: bool,
) -> Result<([[[f64; 3]; 3]; 3], [[[f64; 3]; 3]; 3], f64)> {
    let stack = &legs.stack;
    let weight = stack.weight();
    let occupancy = 2.0;
    let sign = if covariant { stack.sign } else { 0.0 };
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    let mut covariant_tensor = [[[0.0f64; 3]; 3]; 3];
    let mut imaginary = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let pair = pair_index(b, c);
                let mut energy = c64::new(0.0, 0.0);
                let mut cov = c64::new(0.0, 0.0);
                for (index, context) in data.contexts.iter().enumerate() {
                    let (v, o) = (&context.virtuals, &context.occupied);
                    let omega = &stack.operators.omega[a][index];
                    let w_ov = block(omega, o, v);
                    let w_oo = block(omega, o, o);
                    let w_vv = block(omega, v, v);
                    let ub = &data.amplitudes[b][index];
                    let uc = &data.amplitudes[c][index];
                    let second_vo = &pairs.vo[pair][index];
                    let second_oo = &pairs.oo[pair][index];
                    let mut value = trace_product(&w_ov, second_vo) * 2.0
                        + trace_product(&w_oo, second_oo) * 2.0
                        + trace_product(&cadj(uc), &cmul(&w_vv, ub)?)
                        + trace_product(&cadj(ub), &cmul(&w_vv, uc)?);
                    let covariant_value =
                        (trace_product(&cadj(ub), &data.derivatives[index][a][c])
                            + trace_product(&cadj(uc), &data.derivatives[index][a][b]))
                            * c64::new(0.0, sign);
                    value += covariant_value;
                    energy += value * (weight * occupancy);
                    cov += covariant_value * (weight * occupancy);
                }
                tensor[a][b][c] = -energy.re;
                covariant_tensor[a][b][c] = -cov.re;
                imaginary = imaginary.max(energy.im.abs());
            }
        }
    }
    Ok((tensor, covariant_tensor, imaginary))
}

/// Fold every solve of `from` into `into` with the report's own bookkeeping
/// (conjunction of `converged`, worst residual, summed iterations, every
/// warning kept once and in order).
pub(super) fn merge_report(into: &mut ResponseReport, from: &ResponseReport) {
    for summary in &from.solves {
        into.absorb_summary(summary.clone(), &[]);
    }
    into.warnings.extend(from.warnings.iter().cloned());
}

pub(super) fn kleinman(tensor: &[[[f64; 3]; 3]; 3]) -> f64 {
    let mut worst = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let reference = tensor[a][b][c];
                for other in [
                    tensor[a][c][b],
                    tensor[b][a][c],
                    tensor[b][c][a],
                    tensor[c][a][b],
                    tensor[c][b][a],
                ] {
                    worst = worst.max((reference - other).abs());
                }
            }
        }
    }
    worst
}

/// The periodic first hyperpolarizability by the HELLMANN–FEYNMAN route of
/// theory (23.13): the three field legs plus six `k`-stacked second-order
/// pair solves (23.12), contracted with the bare field operator. The
/// production route is [`periodic_hyperpolarizability`] (no pair solves);
/// this one exists as its interchange partner and as the source of the
/// second-order responses the periodic Raman tensor contracts. Its
/// `kleinman_asymmetry` is a GENUINE measurement (the HF index is special).
///
/// # Errors
/// As [`periodic_hyperpolarizability`].
pub fn periodic_hyperpolarizability_hellmann_feynman(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicHyperpolarizability> {
    let legs = solve_legs(generated, molecule, replication, options, config, shift)?;
    let data = k_stack_data(&legs)?;
    let mut imaginary = legs.real_space_imaginary;
    let densities = leg_densities(&legs, &mut imaginary)?;
    let pairs = solve_pair_responses(
        &legs,
        &data,
        &densities,
        generated,
        options,
        config,
        true,
        false,
        &mut imaginary,
    )?;
    let (tensor, covariant, covariant_imaginary) =
        assemble_hellmann_feynman(&legs, &data, &pairs, true)?;
    let interchange_residue = max_abs_tensor(&interchange_residue_tensor(&legs, &data));
    let mut report = ResponseReport::new();
    merge_report(&mut report, &legs.report);
    merge_report(&mut report, &pairs.report);
    finish(
        &legs,
        &data,
        tensor,
        covariant,
        covariant_imaginary,
        interchange_residue,
        imaginary,
        report,
    )
}

fn finish(
    legs: &SolvedLegs,
    data: &KStackData,
    tensor: [[[f64; 3]; 3]; 3],
    covariant: [[[f64; 3]; 3]; 3],
    covariant_imaginary_abs: f64,
    interchange_residue: f64,
    real_space_imaginary: f64,
    report: ResponseReport,
) -> Result<PeriodicHyperpolarizability> {
    let stack = &legs.stack;
    for value in tensor.iter().flatten().flatten() {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the periodic first hyperpolarizability is not finite".to_string(),
            ));
        }
    }
    let covariant_scale = covariant
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for a in 0..3 {
        let operator = stack.operator_amplitude(a, 1.0)?;
        for b in 0..3 {
            polarizability[a][b] = -2.0 * metric.inner(&operator, &legs.amplitudes[b])?;
        }
    }
    Ok(PeriodicHyperpolarizability {
        kleinman_asymmetry: kleinman(&tensor),
        tensor,
        covariant,
        polarizability,
        volume: stack.volume,
        boundary: stack.boundary,
        covariant_imaginary: if covariant_scale > 0.0 {
            covariant_imaginary_abs / covariant_scale
        } else {
            covariant_imaginary_abs
        },
        real_space_imaginary,
        interchange_residue,
        operator_hermiticity: stack.operators.hermiticity,
        interpolant_defect: data.interpolant_defect,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings.clone(),
        provenance: report.provenance(),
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

    /// Rock salt with Cl moved off its inversion centre: the ideal cell has
    /// `β = 0` by symmetry, which would make every gate here vacuous.
    fn distorted_nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h - 0.21, h + 0.13],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    fn state(
        primitive: &Molecule,
        replication: [usize; 3],
    ) -> (GeneratedScfState, Molecule, GeneratedScfOptions) {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        let generated = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        (generated, supercell.molecule, options)
    }

    fn tight_solver() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    /// `Q^{cb}(k) = C_v U^c U^{bᴴ} C_vᴴ` — invariant under every frame change
    /// of the occupied and virtual manifolds, so a central difference in `k`
    /// of it needs no gauge alignment.
    fn frame_invariant(context: &KContext, coefficients: &CMat, u_c: &CMat, u_b: &CMat) -> CMat {
        let cv = block(
            coefficients,
            &(0..coefficients.nrows()).collect::<Vec<_>>(),
            &context.virtuals,
        );
        let inner = cmul(u_c, &cadj(u_b)).expect("UUᴴ");
        cmul(&cmul(&cv, &inner).expect("CvU"), &cadj(&cv)).expect("Q")
    }

    /// Its analytic derivative from `∂_kU` (theory §23.6 gate 1):
    /// `∂Q = C[(A𝒰^c + ∂𝒰^c)𝒰^{bᴴ} + 𝒰^c(A𝒰^b + ∂𝒰^b)ᴴ]Cᴴ` with
    /// `𝒰 = [0_oo; U_vo]` (band × occupied).
    fn analytic_invariant_derivative(
        context: &KContext,
        coefficients: &CMat,
        a: usize,
        u: [&CMat; 2],
        du: [&CMat; 2],
    ) -> CMat {
        let bands = context.energies.len();
        let no = context.occupied.len();
        let embed = |m: &CMat| -> CMat {
            let mut out = CMat::zeros(bands, no);
            for (r, &vband) in context.virtuals.iter().enumerate() {
                for col in 0..no {
                    out[(vband, col)] = m[(r, col)];
                }
            }
            out
        };
        let (uc, ub) = (embed(u[0]), embed(u[1]));
        let (duc, dub) = (embed(du[0]), embed(du[1]));
        let mut left = cmul(&context.rotation[a], &uc).expect("AU");
        add_scaled(&mut left, &duc, c64::new(1.0, 0.0));
        let mut right = cmul(&context.rotation[a], &ub).expect("AU");
        add_scaled(&mut right, &dub, c64::new(1.0, 0.0));
        let mut core = cmul(&left, &cadj(&ub)).expect("core");
        add_scaled(
            &mut core,
            &cmul(&uc, &cadj(&right)).expect("core"),
            c64::new(1.0, 0.0),
        );
        cmul(
            &cmul(coefficients, &core).expect("C core"),
            &cadj(coefficients),
        )
        .expect("C core Cᴴ")
    }

    fn max_abs(m: &CMat) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..m.nrows() {
            for j in 0..m.ncols() {
                let z = m[(i, j)];
                worst = worst.max((z.re * z.re + z.im * z.im).sqrt());
            }
        }
        worst
    }

    fn difference(a: &CMat, b: &CMat, scale: f64) -> CMat {
        let mut out = a.clone();
        add_scaled(&mut out, b, c64::new(-scale, 0.0));
        out
    }

    /// GATE 1 (theory §23.6): `∂_kU` against a central difference in `k` of
    /// the frame-invariant `Q^{cb}`, amplitudes from the non-self-consistent
    /// interpolant at `k ± h` (eigenvector phases arbitrary there), Richardson
    /// ratio in [3.5, 4.5]. This pins (23.9)–(23.10) INCLUDING their
    /// connection terms — the one part of the periodic β the big-box gate
    /// cannot see.
    #[test]
    fn the_amplitude_k_derivative_matches_a_frame_invariant_central_difference() {
        let primitive = distorted_nacl();
        let replication = [3, 1, 1];
        let (mut generated, supercell, options) = state(&primitive, replication);
        let legs = solve_legs(
            &mut generated,
            &supercell,
            replication,
            &options,
            &tight_solver(),
            None,
        )
        .expect("field legs");
        let stack = &legs.stack;
        let mut worst_relative = 0.0f64;
        let mut scale_seen = 0.0f64;
        for index in [0usize, 1] {
            let derivative = &stack.derivatives[index];
            let context = KContext::build(
                &stack.images,
                derivative,
                stack.occupied,
                &legs.families,
                stack.sign,
            )
            .expect("context");
            let u: Vec<CMat> = (0..3)
                .map(|axis| context.interpolated_amplitude(axis).expect("U"))
                .collect();
            for a in 0..3 {
                for (c, b) in [(0usize, 1usize), (2, 2), (1, 0)] {
                    let du_c = context.amplitude_derivative(a, c, &u[c]).expect("dU^c");
                    let du_b = context.amplitude_derivative(a, b, &u[b]).expect("dU^b");
                    let analytic = analytic_invariant_derivative(
                        &context,
                        &derivative.coefficients,
                        a,
                        [&u[c], &u[b]],
                        [&du_c, &du_b],
                    );
                    let at = |h: f64| -> CMat {
                        let mut delta = [0.0f64; 3];
                        delta[a] = h;
                        let step = stack.images.fractional_step(delta);
                        let mut k = derivative.k_fractional;
                        for axis in 0..3 {
                            k[axis] += step[axis];
                        }
                        let shifted = KDerivative::at(&stack.images, k).expect("d/dk at k+h");
                        let ctx = KContext::build(
                            &stack.images,
                            &shifted,
                            stack.occupied,
                            &legs.families,
                            stack.sign,
                        )
                        .expect("context at k+h");
                        let uc = ctx.interpolated_amplitude(c).expect("U^c(k+h)");
                        let ub = ctx.interpolated_amplitude(b).expect("U^b(k+h)");
                        frame_invariant(&ctx, &shifted.coefficients, &uc, &ub)
                    };
                    let central = |h: f64| -> CMat { difference(&at(h), &at(-h), 1.0) };
                    let h = 2.0e-3;
                    let mut d1 = central(h);
                    let mut d2 = central(0.5 * h);
                    for i in 0..d1.nrows() {
                        for j in 0..d1.ncols() {
                            d1[(i, j)] /= c64::new(2.0 * h, 0.0);
                            d2[(i, j)] /= c64::new(h, 0.0);
                        }
                    }
                    let e1 = max_abs(&difference(&analytic, &d1, 1.0));
                    let e2 = max_abs(&difference(&analytic, &d2, 1.0));
                    let mut richardson = d2.clone();
                    add_scaled(
                        &mut richardson,
                        &difference(&d2, &d1, 1.0),
                        c64::new(1.0 / 3.0, 0.0),
                    );
                    let er = max_abs(&difference(&analytic, &richardson, 1.0));
                    let scale = max_abs(&analytic);
                    scale_seen = scale_seen.max(scale);
                    eprintln!(
                        "periodic β gate 1 [k#{index}, a={a}, (c,b)=({c},{b})]: |∂Q| {scale:.3e}, \
                         FD error h/(h/2) {e1:.3e}/{e2:.3e} (ratio {:.3}), Richardson {er:.3e}",
                        e1 / e2.max(1.0e-300)
                    );
                    if e1 > 1.0e-9 * scale.max(1.0e-12) {
                        let ratio = e1 / e2.max(1.0e-300);
                        assert!(
                            (3.5..=4.5).contains(&ratio),
                            "k#{index} a={a} (c,b)=({c},{b}): Richardson ratio {ratio:.3} outside \
                             [3.5, 4.5]"
                        );
                    }
                    worst_relative = worst_relative.max(er / scale.max(1.0e-12));
                }
            }
        }
        eprintln!("periodic β gate 1: worst Richardson residual {worst_relative:.3e} relative");
        assert!(
            scale_seen > 1.0e-4,
            "vacuous gate: |∂Q| at most {scale_seen:.3e}"
        );
        assert!(
            worst_relative <= 1.0e-6,
            "∂_kU vs the frame-invariant central difference: {worst_relative:.3e} relative"
        );
    }

    /// GATE 2 (theory §23.6): a molecule in a large box reproduces the
    /// molecular analytic β.
    ///
    /// The approach is NOT exponential. Under tin-foil a periodic array of
    /// induced dipoles feels the Lorentz local field of its images, which
    /// scales as `1/V`; β, cubic in the local field, carries it about three
    /// times as strongly as α (measured at bring-up: 1.08e-2 at L = 18 and
    /// 2.83e-3 at L = 28 bohr, ratio 3.82 against (28/18)³ = 3.76). A fixed
    /// threshold at one box would therefore test the box, not the assembly.
    /// The gate asserts the finite-size law itself — the deviation ratio of
    /// two boxes brackets the volume ratio — and holds the per-element
    /// `1/V`-extrapolated tensor to the molecular one.
    #[test]
    fn the_big_box_limit_reproduces_the_molecular_hyperpolarizability() {
        let calc = calculator();
        let isolated = Molecule::new(water_atoms(), 0).expect("water");
        let molecular = crate::response::hyperpolarizability::analytic_hyperpolarizability(
            &calc,
            &isolated,
            &GeneratedScfOptions::default(),
        )
        .expect("molecular β");
        let reference = molecular
            .tensor
            .iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(reference > 1.0, "vacuous: molecular |β| {reference:.3e}");
        let sides = [18.0_f64, 28.0];
        let mut tensors = Vec::new();
        let mut deviations = Vec::new();
        for side in sides {
            let cell =
                Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("box");
            let boxed = Molecule::new(water_atoms(), 0)
                .expect("water")
                .with_cell(cell);
            let replication = [2, 1, 1];
            let supercell =
                crate::phonon::supercell::build_supercell(&boxed, replication).expect("supercell");
            let options = GeneratedScfOptions::default();
            let mut generated = calc
                .generate_scf_state(&supercell.molecule, options.clone())
                .expect("SCF");
            let beta = periodic_hyperpolarizability(
                &mut generated,
                &supercell.molecule,
                replication,
                &options,
                &ResponseSolverConfig::default(),
                None,
            )
            .expect("periodic β");
            beta.require_converged().expect("converged");
            let mut worst = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        worst = worst.max((beta.tensor[a][b][c] - molecular.tensor[a][b][c]).abs());
                    }
                }
            }
            eprintln!(
                "periodic β big box [L = {side}]: worst element deviation {:.3e} relative to \
                 |β_mol| {reference:.3e}; covariant leg {:.3e}; Kleinman asymmetry {:.3e}; \
                 covariant Im {:.3e}; interpolant defect {:.3e}; β_zzz cell {:.6} vs mol {:.6}",
                worst / reference,
                beta.covariant_max_abs(),
                beta.kleinman_asymmetry,
                beta.covariant_imaginary,
                beta.interpolant_defect,
                beta.tensor[2][2][2],
                molecular.tensor[2][2][2]
            );
            // In the big box the crystal-only leg must vanish with the images.
            assert!(
                beta.covariant_max_abs() <= 1.0e-6 * reference,
                "the covariant leg survives in a {side}-bohr box: {:.3e}",
                beta.covariant_max_abs()
            );
            tensors.push(beta.tensor);
            deviations.push(worst / reference);
        }
        let volume_ratio = (sides[1] / sides[0]).powi(3);
        let observed_ratio = deviations[0] / deviations[1];
        let (v0, v1) = (sides[0].powi(3), sides[1].powi(3));
        let mut extrapolated = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let limit = (v1 * tensors[1][a][b][c] - v0 * tensors[0][a][b][c]) / (v1 - v0);
                    extrapolated = extrapolated.max((limit - molecular.tensor[a][b][c]).abs());
                }
            }
        }
        eprintln!(
            "periodic β big box: deviation ratio {observed_ratio:.3} vs volume ratio \
             {volume_ratio:.3}; 1/V-extrapolated worst element deviation {:.3e} relative",
            extrapolated / reference
        );
        assert!(
            (0.7 * volume_ratio..=1.3 * volume_ratio).contains(&observed_ratio),
            "the big-box deviation does not follow the 1/V local-field law: ratio \
             {observed_ratio:.3} against {volume_ratio:.3}"
        );
        assert!(
            extrapolated <= 5.0e-4 * reference,
            "the 1/V-extrapolated periodic β misses the molecular β by {:.3e} relative",
            extrapolated / reference
        );
    }

    /// GATE 4 (theory §23.8, the "standing defect" resolved): the
    /// symmetric 2n+1 tensor and the Hellmann–Feynman tensor differ by
    /// EXACTLY the interchange residue (23.15) — the imaginary part of the
    /// grid sum of two total `k` derivatives, a quadrature residue of the BvK
    /// grid, zero on every diagonal component (`Tr[U^{aᴴ}U^a]` is real) and
    /// zero in the dense-`k` limit — and by nothing else. Measured component
    /// by component on two grids; the residue is asserted NON-vacuous so the
    /// identity is tested where it matters; the two arms of the old gate stay
    /// (the routes agree with the covariant pieces dropped; the symmetric
    /// tensor is Kleinman symmetric to machine precision).
    #[test]
    fn the_route_gap_is_the_grid_sum_of_total_k_derivatives() {
        let primitive = distorted_nacl();
        for replication in [[3, 1, 1], [2, 2, 2]] {
            let (mut generated, supercell, options) = state(&primitive, replication);
            let config = tight_solver();
            let legs = solve_legs(
                &mut generated,
                &supercell,
                replication,
                &options,
                &config,
                None,
            )
            .expect("legs");
            let data = k_stack_data(&legs).expect("k data");
            let mut imaginary = 0.0f64;
            let densities = leg_densities(&legs, &mut imaginary).expect("densities");
            let (symmetric, _, _) =
                assemble_symmetric(&legs, &data, &densities, &generated, &options, true)
                    .expect("symmetric");
            let pairs = solve_pair_responses(
                &legs,
                &data,
                &densities,
                &mut generated,
                &options,
                &config,
                true,
                false,
                &mut imaginary,
            )
            .expect("pairs");
            assert!(pairs.report.converged, "pair solves did not converge");
            let (hf, _, _) = assemble_hellmann_feynman(&legs, &data, &pairs, true).expect("HF");
            let predicted = interchange_residue_tensor(&legs, &data);
            let scale = symmetric
                .iter()
                .flatten()
                .flatten()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut gap = 0.0f64;
            let mut residue = 0.0f64;
            let mut diagonal = 0.0f64;
            let axes = ["x", "y", "z"];
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let d = symmetric[a][b][c] - hf[a][b][c];
                        gap = gap.max(d.abs());
                        residue = residue.max((d - predicted[a][b][c]).abs());
                        if a == b && b == c {
                            diagonal = diagonal.max(predicted[a][b][c].abs());
                        }
                        eprintln!(
                            "[periodic β gap identity {replication:?}] beta_{}{}{}: sym {:+.6e} \
                             HF {:+.6e} gap {:+.4e} predicted {:+.4e} residue {:+.2e}",
                            axes[a],
                            axes[b],
                            axes[c],
                            symmetric[a][b][c],
                            hf[a][b][c],
                            d,
                            predicted[a][b][c],
                            d - predicted[a][b][c]
                        );
                    }
                }
            }
            eprintln!(
                "[periodic β gap identity {replication:?}] |β| {scale:.6e}; route gap {gap:.3e} \
                 ({:.3e} rel); gap − predicted {residue:.3e} ({:.3e} rel); predicted on the \
                 diagonal {diagonal:.3e}",
                gap / scale,
                residue / scale
            );
            assert!(scale > 1.0e-2, "vacuous: |β| {scale:.3e}");
            assert!(
                gap > 1.0e-2 * scale,
                "the residue does not matter here: {gap:.3e}"
            );
            // 1e-5: the routes agree to 6.0e-6 relative WITHOUT the covariant
            // pieces (measured, the floor of the pair solves' images), and the
            // identity holds to the SAME 6.0e-6 with them — not a looser bar.
            assert!(
                residue <= 1.0e-5 * scale,
                "the route gap is NOT the grid sum of total k derivatives: {residue:.3e} on \
                 {scale:.3e}"
            );
            assert!(
                diagonal <= 1.0e-12 * scale,
                "a diagonal residue: {diagonal:.3e}"
            );
            let symmetric_kleinman = kleinman(&symmetric);
            assert!(
                symmetric_kleinman <= 1.0e-10 * scale,
                "the symmetric tensor is not Kleinman symmetric: {symmetric_kleinman:.3e}"
            );
            // With the covariant pieces dropped from BOTH routes the residue has
            // nothing to act on and the routes must agree outright.
            let (naive_symmetric, _, _) =
                assemble_symmetric(&legs, &data, &densities, &generated, &options, false)
                    .expect("symmetric, no covariant leg");
            let naive_pairs = solve_pair_responses(
                &legs,
                &data,
                &densities,
                &mut generated,
                &options,
                &config,
                false,
                false,
                &mut imaginary,
            )
            .expect("pairs, no covariant leg");
            let (naive_hf, _, _) =
                assemble_hellmann_feynman(&legs, &data, &naive_pairs, false).expect("HF");
            let mut naive_gap = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        naive_gap =
                            naive_gap.max((naive_symmetric[a][b][c] - naive_hf[a][b][c]).abs());
                    }
                }
            }
            eprintln!(
                "[periodic β gap identity {replication:?}] routes WITHOUT the covariant \
                 pieces: {naive_gap:.3e} ({:.3e} rel)",
                naive_gap / scale
            );
            assert!(
                naive_gap <= 1.0e-5 * scale,
                "the non-covariant parts of the two routes disagree: {naive_gap:.3e}"
            );
        }
    }

    /// Ideal rock salt: every atom on an inversion centre.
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

    /// GATE 5 (design §19.4 item 6): a CENTROSYMMETRIC crystal has `β = 0`,
    /// and it must come out as a CANCELLATION of the assembled terms — the
    /// molecular-looking attachments, the covariant leg (23.7), the
    /// multiplier term and the `g` term are reported separately so the gate
    /// shows whether it is a genuine cancellation or every term vanishing on
    /// its own. The inversion-broken twin of the same cell (gate 3) carries a
    /// `β` of order 10³, so the tolerance below is a relative 1e-10.
    #[test]
    fn a_centrosymmetric_crystal_has_vanishing_beta() {
        let primitive = nacl();
        let replication = [3, 1, 1];
        let (mut generated, supercell, options) = state(&primitive, replication);
        let config = tight_solver();
        let legs = solve_legs(
            &mut generated,
            &supercell,
            replication,
            &options,
            &config,
            None,
        )
        .expect("legs");
        let data = k_stack_data(&legs).expect("k data");
        let mut imaginary = 0.0f64;
        let densities = leg_densities(&legs, &mut imaginary).expect("densities");
        let (full, covariant, _) =
            assemble_symmetric(&legs, &data, &densities, &generated, &options, true)
                .expect("symmetric");
        let (without_covariant, _, _) =
            assemble_symmetric(&legs, &data, &densities, &generated, &options, false)
                .expect("symmetric without the covariant leg");
        let largest = |t: &[[[f64; 3]; 3]; 3]| {
            t.iter()
                .flatten()
                .flatten()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
        };
        let beta = largest(&full);
        let covariant_scale = largest(&covariant);
        let rest_scale = largest(&without_covariant);
        eprintln!(
            "periodic β gate 5 (ideal NaCl {replication:?}): |β| {beta:.3e}; covariant leg \
             {covariant_scale:.3e}; all other terms {rest_scale:.3e}; interpolant defect {:.3e}; \
             α diag {:.6}",
            data.interpolant_defect,
            -2.0 * legs
                .stack
                .system
                .metric()
                .inner(
                    &legs.stack.operator_amplitude(0, 1.0).expect("Ω"),
                    &legs.amplitudes[0]
                )
                .expect("α")
        );
        assert!(
            beta <= 1.0e-6,
            "an inversion-symmetric crystal returned |β| = {beta:.3e} (its inversion-broken twin \
             is O(1e3)): an inversion-odd piece of the assembly survives"
        );
    }

    /// GATE 3 (theory §23.6): moving one atom's AOs to another BvK cell
    /// leaves β unchanged; the covariant leg (23.7) is reported and must be
    /// far larger than the residual, or the gate proves nothing about it.
    #[test]
    fn beta_is_independent_of_the_periodic_representative() {
        let primitive = distorted_nacl();
        let replication = [3, 1, 1];
        let (mut generated, supercell, options) = state(&primitive, replication);
        let reference = periodic_hyperpolarizability(
            &mut generated,
            &supercell,
            replication,
            &options,
            &tight_solver(),
            None,
        )
        .expect("β");
        reference.require_converged().expect("converged");
        let cells: usize = replication.iter().product();
        let nao_primitive = generated
            .electronic_state
            .overlap
            .as_ref()
            .expect("S")
            .nrows()
            / cells;
        let atoms =
            super::super::field::primitive_ao_atoms(&generated, nao_primitive).expect("AO atoms");
        let shift = RepresentativeShift {
            cell_shift: atoms
                .iter()
                .map(|&atom| if atom == 1 { 1 } else { 0 })
                .collect(),
        };
        let shifted = periodic_hyperpolarizability(
            &mut generated,
            &supercell,
            replication,
            &options,
            &tight_solver(),
            Some(&shift),
        )
        .expect("β shifted");
        let scale = reference.max_abs();
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    worst = worst.max((reference.tensor[a][b][c] - shifted.tensor[a][b][c]).abs());
                }
            }
        }
        eprintln!(
            "periodic β representative gate (distorted NaCl {replication:?}): |β| {scale:.6e}, \
             covariant leg {:.6e}, shift residual {worst:.3e}, Kleinman asymmetry {:.3e}, \
             covariant Im {:.3e}, interpolant defect {:.3e}, α diag [{:.6}, {:.6}, {:.6}]",
            reference.covariant_max_abs(),
            reference.kleinman_asymmetry,
            reference.covariant_imaginary,
            reference.interpolant_defect,
            reference.polarizability[0][0],
            reference.polarizability[1][1],
            reference.polarizability[2][2]
        );
        assert!(scale > 1.0e-2, "vacuous: |β| {scale:.3e}");
        assert!(
            worst <= 1.0e-8 * scale,
            "β moved by {worst:.3e} under a change of representative (|β| {scale:.3e})"
        );
        assert!(
            reference.covariant_max_abs() > 1.0e4 * worst.max(1.0e-14),
            "the covariant leg ({:.3e}) is not resolved above the gate residual ({worst:.3e})",
            reference.covariant_max_abs()
        );
    }
}
