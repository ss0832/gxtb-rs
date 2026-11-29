// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;
use crate::parameters::ParameterStore;

const GXTB_REPULSION_POWER1: f64 = 1.5;
const GXTB_REPULSION_POWER2: f64 = 2.0;
const GXTB_REPULSION_SCALE2: f64 = 0.73;
const GXTB_REPULSION_COEFF2: f64 = 0.0046511298;
const GXTB_REPULSION_K2_LIGHT: f64 = 0.012098131381864387;
const GXTB_REPULSION_K2_HEAVY: f64 = 0.008544252691968662;
const GXTB_REPULSION_K3: f64 = 0.011095539524126988;
const GXTB_REPULSION_K4: f64 = 0.011607795128002491;
pub const GXTB_REPULSION_CN_EPSILON: f64 = 1.0e-12;
pub const GXTB_REPULSION_SQRT_CN_EPSILON: f64 = 1.0e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct RepulsionPair {
    pub power1: f64,
    pub power2: f64,
    pub scale2: f64,
    pub coeff2: f64,
    pub k2_light: f64,
    pub k2_heavy: f64,
    pub k3: f64,
    pub k4: f64,
    pub vdw_pair_radii_packed: Vec<f64>,
    pub fallback_reference_radius: f64,
}

impl Default for RepulsionPair {
    fn default() -> Self {
        Self {
            power1: GXTB_REPULSION_POWER1,
            power2: GXTB_REPULSION_POWER2,
            scale2: GXTB_REPULSION_SCALE2,
            coeff2: GXTB_REPULSION_COEFF2,
            k2_light: GXTB_REPULSION_K2_LIGHT,
            k2_heavy: GXTB_REPULSION_K2_HEAVY,
            k3: GXTB_REPULSION_K3,
            k4: GXTB_REPULSION_K4,
            vdw_pair_radii_packed: Vec::new(),
            fallback_reference_radius: 1.0,
        }
    }
}

impl RepulsionPair {
    pub fn from_store_required(store: &ParameterStore) -> Result<Self> {
        Ok(Self {
            power1: required_float_any(
                store,
                &["repulsion_pair_power1", "repulsion_pair_kexp", "kexp"],
                0,
            )?,
            power2: required_float_any(store, &["repulsion_pair_power2"], 0)?,
            scale2: required_float_any(store, &["repulsion_pair_scale2"], 0)?,
            coeff2: required_float_any(store, &["repulsion_pair_coeff2"], 0)?,
            k2_light: required_float_any(
                store,
                &[
                    "repulsion_pair_k2_light",
                    "repulsion_pair_k2light",
                    "k2light",
                ],
                0,
            )?,
            k2_heavy: required_float_any(store, &["repulsion_pair_k2_heavy"], 0)?,
            k3: required_float_any(store, &["repulsion_pair_k3"], 0)?,
            k4: required_float_any(store, &["repulsion_pair_k4"], 0)?,
            vdw_pair_radii_packed: store.float_array("vdw_pair_radii_packed")?.to_vec(),
            fallback_reference_radius: 1.0,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionElement {
    pub atomic_number: u8,
    pub alpha0: f64,
    pub k_cn: f64,
    pub zeff0: f64,
    pub k_q: f64,
    pub r_offset: f64,
    pub k1: f64,
    pub covalent_radius: f64,
    pub vdw_scale: f64,
}

impl RepulsionElement {
    /// Parameters for an element, with NO NN-xTB shift.
    ///
    /// Kept for the paths that have no atom index to offer (tests and the
    /// unshifted periodic stress). The analytic Hessian reads per-atom elements
    /// through [`Self::from_view`] at the state's shift table.
    pub fn from_store(store: &ParameterStore, atomic_number: u8) -> Result<Self> {
        Self::from_view(&store.gxtb(), atomic_number, usize::MAX)
    }

    /// Parameters for ONE ATOM, with its `repulsion_alpha` and
    /// `repulsion_zeff` shifts.
    ///
    /// `atom = usize::MAX` means "no atom", which resolves to the baseline: a
    /// shift table has no entry there, so the lookup falls through. That is how
    /// [`Self::from_store`] stays exactly what it was.
    pub fn from_view(
        view: &crate::parameters::GxtbParameterView<'_>,
        atomic_number: u8,
        atom: usize,
    ) -> Result<Self> {
        let store = view.store();
        Ok(Self {
            atomic_number,
            alpha0: view.repulsion_alpha_for_atom(atomic_number, atom)?,
            zeff0: view.repulsion_zeff_for_atom(atomic_number, atom)?,
            k_cn: store.float_element("pa_rep_cn", atomic_number)?,
            k_q: store.float_element("pa_rep_q", atomic_number)?,
            r_offset: store.float_element("pa_rep_roffset", atomic_number)?,
            k1: store.float_element("pa_rep_k1", atomic_number)?,
            covalent_radius: store.float_element("pa_cn_rcov", atomic_number)?,
            vdw_scale: store.float_element("pa_rvdw_scale", atomic_number)?,
        })
    }
}

/// CN-scaled repulsion exponent `α(CN)` and its CN derivative. Generic over
/// the [`Scalar`] type of `CN` (the first Jet slice): `RepulsionScaledAlpha`
/// without a type argument is the `f64` record every existing caller uses;
/// a Jet-valued `CN` yields a Jet-valued `α` (and `dα/dCN`) with the same
/// operation sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionScaledAlpha<T = f64> {
    pub alpha: T,
    pub dalpha_dcn: T,
}

/// Charge-scaled effective nuclear charge `Z(q)` and its `q` derivative.
/// Generic over the [`Scalar`] type of `q` (the first Jet slice), `f64` by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionScaledZeff<T = f64> {
    pub zeff: T,
    pub dzeff_dq: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionPairDerivatives {
    pub kernel: f64,
    pub dkernel_dr: f64,
    pub dkernel_dalpha_i: f64,
    pub dkernel_dalpha_j: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepulsionMatrixEnergy {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub zeff_adjoint: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepulsionEnergyGradient {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub denergy_dalpha: Vec<f64>,
    pub denergy_dzeff: Vec<f64>,
    pub denergy_dr: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

/// `α(CN) = α0 (1 + k_cn (√(CN + ε) − √ε))` with `CN` clamped at zero, plus
/// `dα/dCN`. Value path genericized over [`Scalar`] (the first Jet slice) with the
/// operation sequence of the `f64` original kept literally (bit-identical at
/// `T = f64`; see the `legacy` test module).
///
/// Kink audit (design §1.2): `cn.max_f64(0.0)` is the model clamp
/// `cn.max(0)` — one-sided derivative at `CN = 0`; gate fixtures keep away
/// from it (every physical CN is positive).
///
/// Parameter-only arithmetic lives in `half_alpha0_k_cn`: inside a body
/// carrying `where f64: LhsOps<T>` rustc resolves every `f64 op f64` against
/// the where-clause candidate `f64: Op<T>` (it is selected before the right
/// operand's type is known), so such products must be hoisted into
/// non-generic helpers — same operations, same order.
pub fn repulsion_scaled_alpha<T: Scalar>(
    element: RepulsionElement,
    cn: T,
) -> RepulsionScaledAlpha<T>
where
    f64: LhsOps<T>,
{
    let cn = cn.max_f64(0.0);
    let sqrt_cn = (cn + GXTB_REPULSION_CN_EPSILON).sqrt();
    let alpha = element.alpha0 * (1.0 + element.k_cn * (sqrt_cn - GXTB_REPULSION_SQRT_CN_EPSILON));
    let dalpha_dcn = half_alpha0_k_cn(element) / sqrt_cn;
    RepulsionScaledAlpha { alpha, dalpha_dcn }
}

/// `0.5 · α0 · k_cn` (left-associated, as in the original
/// `0.5 * element.alpha0 * element.k_cn / sqrt_cn`), hoisted out of the
/// generic body (see [`repulsion_scaled_alpha`]).
#[inline(always)]
fn half_alpha0_k_cn(element: RepulsionElement) -> f64 {
    0.5 * element.alpha0 * element.k_cn
}

/// `Z(q) = Z0 (1 − k_q q)` and `dZ/dq = −Z0 k_q`. Value path genericized over
/// [`Scalar`] (the first Jet slice), operation sequence unchanged (bit-identical at
/// `T = f64`; see the `legacy` test module). The constant `dZ/dq` is formed
/// by `dzeff_dq_constant` (parameter-only arithmetic, hoisted — see
/// [`repulsion_scaled_alpha`]).
pub fn repulsion_scaled_zeff<T: Scalar>(element: RepulsionElement, q: T) -> RepulsionScaledZeff<T>
where
    f64: LhsOps<T>,
{
    RepulsionScaledZeff {
        zeff: element.zeff0 * (1.0 - element.k_q * q),
        dzeff_dq: T::from_f64(dzeff_dq_constant(element)),
    }
}

/// `−Z0 · k_q` as written in the original (`-element.zeff0 * element.k_q`).
#[inline(always)]
fn dzeff_dq_constant(element: RepulsionElement) -> f64 {
    -element.zeff0 * element.k_q
}

/// The geometric-mean pair distance offset `√(max(ro_i · ro_j, 0))` of the
/// kernel (water O–H pins `√(ro_O ro_H)`; the arithmetic mean misses the
/// reference pair kernel by 3%), hoisted out of the generic body.
#[inline(always)]
fn pair_offset(element_i: RepulsionElement, element_j: RepulsionElement) -> f64 {
    (element_i.r_offset * element_j.r_offset).max(0.0).sqrt()
}

/// The repulsion pair kernel VALUE `K(r, a) = poly(r) · (e1 + c2·e2)` for the
/// pair exponent `a = α_iα_j/(α_i+α_j)` (`alpha_pair`, crate-internal) — the
/// value half of
/// [`pair_kernel_derivatives`] exposed as a [`Scalar`]-generic function
/// (the first Jet slice) with the operation sequence of the hand-written `terms` body
/// kept literally, so `pair_kernel_value::<f64>` is bit-identical to
/// `pair_kernel_derivatives(..).kernel` (see the `legacy` test module).
/// The hand-written derivative route stays the gate reference until retiring the legacy dual numbers.
///
/// Kink audit (design §1.2): the two `max_f64(1e-14)` calls are the numerical
/// guards `r.max(1e-14)` and `(r + offset).max(1e-14)` of the original —
/// constant branches (derivative zero) that no physical geometry reaches.
///
/// Crate-internal since the response-solver hygiene work: it is an implementation twin of
/// the hand-written derivative route, not API. It is no longer test-only — the
/// Jet kernels and the analytic strain route call it in a non-test build
/// (`response::kernel_jet`, `response::strain_frozen`) — so it carries no
/// `dead_code` exemption; the retiring the legacy dual numbers step that retires the hand-written route is
/// what makes it the sole route rather than what makes it live.
pub(crate) fn pair_kernel_value<T: Scalar>(
    r: T,
    aij: T,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    p: &RepulsionPair,
) -> T
where
    f64: LhsOps<T>,
{
    let r = r.max_f64(1.0e-14);
    let r0 = p.reference_radius(element_i, element_j);
    let t = r0 / r;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let k1 = arithmetic_average(element_i.k1, element_j.k1);
    let k2 = p.pair_k2(element_i, element_j);
    let poly = 1.0 + k1 / r + k2 * t2 + p.k3 * t3 + p.k4 * t4;

    let pair_offset = pair_offset(element_i, element_j);
    let base = (r + pair_offset).max_f64(1.0e-14);
    let base_p1 = base.powf(p.power1);
    let base_p2 = base.powf(p.power2);
    let e1 = (-aij * base_p1).exp();
    let e2 = (-p.scale2 * aij * base_p2).exp();
    let exp_sum = e1 + p.coeff2 * e2;
    poly * exp_sum
}

pub fn pair_kernel(r: f64, alpha_i: f64, alpha_j: f64, p: &RepulsionPair) -> f64 {
    pair_kernel_derivatives(
        r,
        alpha_i,
        alpha_j,
        RepulsionElement::neutral(),
        RepulsionElement::neutral(),
        p,
    )
    .kernel
}

pub fn pair_kernel_dr(r: f64, alpha_i: f64, alpha_j: f64, p: &RepulsionPair) -> f64 {
    pair_kernel_derivatives(
        r,
        alpha_i,
        alpha_j,
        RepulsionElement::neutral(),
        RepulsionElement::neutral(),
        p,
    )
    .dkernel_dr
}

pub fn pair_kernel_dalpha_i(r: f64, alpha_i: f64, alpha_j: f64, p: &RepulsionPair) -> f64 {
    pair_kernel_derivatives(
        r,
        alpha_i,
        alpha_j,
        RepulsionElement::neutral(),
        RepulsionElement::neutral(),
        p,
    )
    .dkernel_dalpha_i
}

pub fn pair_kernel_dalpha_j(r: f64, alpha_i: f64, alpha_j: f64, p: &RepulsionPair) -> f64 {
    pair_kernel_derivatives(
        r,
        alpha_i,
        alpha_j,
        RepulsionElement::neutral(),
        RepulsionElement::neutral(),
        p,
    )
    .dkernel_dalpha_j
}

pub fn pair_kernel_derivatives(
    r: f64,
    alpha_i: f64,
    alpha_j: f64,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    p: &RepulsionPair,
) -> RepulsionPairDerivatives {
    let aij = alpha_pair(alpha_i, alpha_j);
    let terms = terms(r, aij, element_i, element_j, p);
    let kernel = terms.poly * terms.exp_sum;
    let dkernel_dr = terms.dpoly * terms.exp_sum + terms.poly * terms.dexp_sum_dr;
    let dkernel_daij = terms.poly * terms.dexp_sum_daij;
    RepulsionPairDerivatives {
        kernel,
        dkernel_dr,
        dkernel_dalpha_i: dkernel_daij * dalpha_pair_dalpha_i(alpha_i, alpha_j),
        dkernel_dalpha_j: dkernel_daij * dalpha_pair_dalpha_j(alpha_i, alpha_j),
    }
}

/// Second derivative `d²α/dCN²` of the CN-scaled repulsion `alpha`. With
/// `α = α0(1 + k_cn(√(CN+ε) − √ε₀))`, `dα/dCN = ½ α0 k_cn (CN+ε)^{-1/2}` and
/// `d²α/dCN² = −¼ α0 k_cn (CN+ε)^{-3/2}`.
pub fn repulsion_scaled_alpha_second_derivative(element: RepulsionElement, cn: f64) -> f64 {
    let cn = cn.max(0.0);
    let arg = cn + GXTB_REPULSION_CN_EPSILON;
    -0.25 * element.alpha0 * element.k_cn / (arg * arg.sqrt())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionPairSecondDerivatives {
    pub d2_dr2: f64,
    pub d2_dr_dalpha_i: f64,
    pub d2_dr_dalpha_j: f64,
    pub d2_dalpha_i2: f64,
    pub d2_dalpha_i_dalpha_j: f64,
    pub d2_dalpha_j2: f64,
}

/// Analytic second derivatives of the repulsion pair kernel in `(r, α_i, α_j)` —
/// the curvature the classical repulsion term contributes to the analytic
/// Hessian. `α_i,α_j` enter only through the pair combination
/// `a = α_iα_j/(α_i+α_j)`, so the `α` second derivatives compose the kernel-in-`a`
/// curvature with `∂²a/∂α²`.
pub fn pair_kernel_second_derivatives(
    r: f64,
    alpha_i: f64,
    alpha_j: f64,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    p: &RepulsionPair,
) -> RepulsionPairSecondDerivatives {
    let aij = alpha_pair(alpha_i, alpha_j);
    let t = terms_second(r, aij, element_i, element_j, p);
    let kernel_aij = t.poly * t.exp_sum_aij; // = dkernel/da
    let kernel_rr = t.poly_rr * t.exp_sum + 2.0 * t.poly_r * t.exp_sum_r + t.poly * t.exp_sum_rr;
    let kernel_r_aij = t.poly_r * t.exp_sum_aij + t.poly * t.exp_sum_r_aij;
    let kernel_aij_aij = t.poly * t.exp_sum_aij_aij;

    let s = alpha_i + alpha_j;
    let (a_i, a_j, a_ii, a_jj, a_ij) = if s.abs() < 1.0e-14 {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let s2 = s * s;
        let s3 = s2 * s;
        (
            alpha_j * alpha_j / s2,        // ∂a/∂α_i
            alpha_i * alpha_i / s2,        // ∂a/∂α_j
            -2.0 * alpha_j * alpha_j / s3, // ∂²a/∂α_i²
            -2.0 * alpha_i * alpha_i / s3, // ∂²a/∂α_j²
            2.0 * alpha_i * alpha_j / s3,  // ∂²a/∂α_i∂α_j
        )
    };
    RepulsionPairSecondDerivatives {
        d2_dr2: kernel_rr,
        d2_dr_dalpha_i: kernel_r_aij * a_i,
        d2_dr_dalpha_j: kernel_r_aij * a_j,
        d2_dalpha_i2: kernel_aij_aij * a_i * a_i + kernel_aij * a_ii,
        d2_dalpha_i_dalpha_j: kernel_aij_aij * a_i * a_j + kernel_aij * a_ij,
        d2_dalpha_j2: kernel_aij_aij * a_j * a_j + kernel_aij * a_jj,
    }
}

/// The frozen-density repulsion **pair energy** `E_ij = Z_i(q_i) Z_j(q_j)
/// K(r, α_i(CN_i), α_j(CN_j))` and its gradient/Hessian in the five variables
/// `(r, q_i, q_j, CN_i, CN_j)` — the per-pair input for the analytic Hessian
/// chain-rule assembler. `Z_i = Z0_i(1 − k_q q_i)` is linear in `q` (so
/// `∂²Z/∂q² = 0`); `α_i(CN_i)` supplies the CN chain (`dα/dCN`, `d²α/dCN²`). The
/// mixed `r–q`, `r–CN`, `q–CN`, `CN_i–CN_j` blocks are all included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepulsionPairEnergyHessian {
    /// `∂E/∂v`, `v = (r, q_i, q_j, CN_i, CN_j)`.
    pub gradient: [f64; 5],
    /// `∂²E/∂v²`, symmetric.
    pub hessian: [[f64; 5]; 5],
}

#[allow(clippy::too_many_arguments)]
pub fn repulsion_pair_energy_second_derivatives(
    r: f64,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    q_i: f64,
    q_j: f64,
    cn_i: f64,
    cn_j: f64,
    p: &RepulsionPair,
) -> RepulsionPairEnergyHessian {
    let za = repulsion_scaled_zeff(element_i, q_i);
    let zb = repulsion_scaled_zeff(element_j, q_j);
    let (zi, zi1) = (za.zeff, za.dzeff_dq); // Z_i'' = 0
    let (zj, zj1) = (zb.zeff, zb.dzeff_dq);
    let aa = repulsion_scaled_alpha(element_i, cn_i);
    let ab = repulsion_scaled_alpha(element_j, cn_j);
    let (ai, ai1) = (aa.alpha, aa.dalpha_dcn);
    let (aj, aj1) = (ab.alpha, ab.dalpha_dcn);
    let ai2 = repulsion_scaled_alpha_second_derivative(element_i, cn_i);
    let aj2 = repulsion_scaled_alpha_second_derivative(element_j, cn_j);

    let d1 = pair_kernel_derivatives(r, ai, aj, element_i, element_j, p);
    let d2 = pair_kernel_second_derivatives(r, ai, aj, element_i, element_j, p);
    let (kk, kr, kai, kaj) = (
        d1.kernel,
        d1.dkernel_dr,
        d1.dkernel_dalpha_i,
        d1.dkernel_dalpha_j,
    );
    let (krr, krai, kraj, kaii, kaij, kajj) = (
        d2.d2_dr2,
        d2.d2_dr_dalpha_i,
        d2.d2_dr_dalpha_j,
        d2.d2_dalpha_i2,
        d2.d2_dalpha_i_dalpha_j,
        d2.d2_dalpha_j2,
    );

    let gradient = [
        zi * zj * kr,
        zi1 * zj * kk,
        zi * zj1 * kk,
        zi * zj * kai * ai1,
        zi * zj * kaj * aj1,
    ];
    let mut h = [[0.0f64; 5]; 5];
    h[0][0] = zi * zj * krr;
    h[0][1] = zi1 * zj * kr;
    h[0][2] = zi * zj1 * kr;
    h[0][3] = zi * zj * krai * ai1;
    h[0][4] = zi * zj * kraj * aj1;
    h[1][1] = 0.0;
    h[1][2] = zi1 * zj1 * kk;
    h[1][3] = zi1 * zj * kai * ai1;
    h[1][4] = zi1 * zj * kaj * aj1;
    h[2][2] = 0.0;
    h[2][3] = zi * zj1 * kai * ai1;
    h[2][4] = zi * zj1 * kaj * aj1;
    h[3][3] = zi * zj * (kaii * ai1 * ai1 + kai * ai2);
    h[3][4] = zi * zj * kaij * ai1 * aj1;
    h[4][4] = zi * zj * (kajj * aj1 * aj1 + kaj * aj2);
    for a in 0..5 {
        for b in (a + 1)..5 {
            h[b][a] = h[a][b];
        }
    }
    RepulsionPairEnergyHessian {
        gradient,
        hessian: h,
    }
}

pub fn repulsion_matrix(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    alpha: &[f64],
    pair: &RepulsionPair,
    cutoff: f64,
) -> Result<Matrix> {
    validate_atom_arrays(positions, elements, alpha, "repulsion matrix")?;
    let nat = positions.len();
    let mut matrix = Matrix::zeros(nat, nat);
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rij = displacement(positions, i, j);
            let r = norm(rij);
            if r <= 1.0e-14 || r > cutoff {
                continue;
            }
            pair.validate_reference_radius(elements[i], elements[j])?;
            let kernel =
                pair_kernel_derivatives(r, alpha[i], alpha[j], elements[i], elements[j], pair)
                    .kernel;
            matrix[(i, j)] = kernel;
            matrix[(j, i)] = kernel;
        }
    }
    Ok(matrix)
}

/// Periodic sibling of [`repulsion_matrix`]: the image-summed kernel matrix
/// `M[i][j] = Σ_T' k(|r_i − r_j + T|)` over the given lattice translations
/// (T' skips the home-cell i=j singular term). Self-images land on the
/// DIAGONAL (`M[i][i] = Σ_{T≠0} k(|T + r_ii|)`), and the `½ zᵀMz` in
/// [`repulsion_matrix_energy_potential`] then counts each unordered image
/// pair exactly once — the consumer is reused unchanged.
///
/// design §12 (neighbour lists): the `(i, j, T)` triples come from
/// [`crate::periodic::PairNeighborList`], which enumerates them in EXACTLY the
/// order the `for i { for j in i.. { for image { } } }` triple loop did, so the
/// accumulation sums the same products in the same sequence and the matrix is
/// bit-identical. The `validate_reference_radius` sweep stays a full `(i, j)`
/// double loop: it is a parameter-table statement, independent of distance, and
/// making it conditional on a pair being in range would change WHICH inputs are
/// refused.
pub fn repulsion_matrix_images(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    alpha: &[f64],
    pair: &RepulsionPair,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> Result<Matrix> {
    validate_atom_arrays(positions, elements, alpha, "periodic repulsion matrix")?;
    let nat = positions.len();
    let mut matrix = Matrix::zeros(nat, nat);
    for i in 0..nat {
        for j in i..nat {
            pair.validate_reference_radius(elements[i], elements[j])?;
        }
    }
    let neighbors = crate::periodic::PairNeighborList::new(
        positions,
        images,
        cutoff,
        crate::periodic::PairOrder::UpperInclusive,
        crate::periodic::SelfPairs::ImagesExceptHome,
    )?;
    neighbors.for_each_pair(|i, j, in_range| {
        let mut accumulated = 0.0;
        for neighbor in in_range {
            accumulated += pair_kernel_derivatives(
                neighbor.distance,
                alpha[i],
                alpha[j],
                elements[i],
                elements[j],
                pair,
            )
            .kernel;
        }
        matrix[(i, j)] = accumulated;
        matrix[(j, i)] = accumulated;
        Ok(())
    })?;
    Ok(matrix)
}

/// Geometry gradient of the PERIODIC repulsion energy `E = ½ zᵀ M(R) z`
/// (PBC Phase 7), complementing the matrix/potential route which stays the
/// energy path: the direct `k′(r)·r̂` image-pair scatter (same-atom
/// self-images cancel over ±T and are skipped) plus the `α(CN)` chain
/// through per-atom adjoints `A_i = ∂E/∂α_i` contracted with
/// `dα/dCN × dCN/dR`. The `zeff(q)` charge channel is variational (its
/// potential feeds the SCC Fock) and is NOT part of this gradient.
/// `coordination_derivatives[whose][moved][axis]` is the (periodic) CN
/// layout shared by every builder.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_gradient_images(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    alpha: &[RepulsionScaledAlpha],
    zeff: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    pair: &RepulsionPair,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> Result<Vec<[f64; 3]>> {
    let nat = positions.len();
    if elements.len() != nat
        || alpha.len() != nat
        || zeff.len() != nat
        || coordination_derivatives.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic repulsion gradient".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!(
                "{} elements, {} alpha, {} zeff, {} CN rows",
                elements.len(),
                alpha.len(),
                zeff.len(),
                coordination_derivatives.len()
            ),
        });
    }
    let mut gradient = vec![[0.0; 3]; nat];
    let mut alpha_adjoint = vec![0.0; nat];
    // Ordered double sum with the ½ pair convention: every physical
    // pair-image appears twice (i,j,T) / (j,i,−T). design §12 (neighbour lists): the triples
    // come from the cell list in the SAME order the triple loop produced them.
    let neighbors = crate::periodic::PairNeighborList::new(
        positions,
        images,
        cutoff,
        crate::periodic::PairOrder::FullOrdered,
        crate::periodic::SelfPairs::ImagesExceptHome,
    )?;
    neighbors.for_each_pair(|i, j, in_range| {
        for neighbor in in_range {
            let r = neighbor.distance;
            let shifted = neighbor.delta;
            let derivatives = pair_kernel_derivatives(
                r,
                alpha[i].alpha,
                alpha[j].alpha,
                elements[i],
                elements[j],
                pair,
            );
            let weight = 0.5 * zeff[i] * zeff[j];
            if i != j {
                let radial = weight * derivatives.dkernel_dr;
                for axis in 0..3 {
                    let component = radial * shifted[axis] / r;
                    gradient[i][axis] += component;
                    gradient[j][axis] -= component;
                }
            }
            alpha_adjoint[i] += weight * derivatives.dkernel_dalpha_i;
            alpha_adjoint[j] += weight * derivatives.dkernel_dalpha_j;
        }
        Ok(())
    })?;
    // α(CN) chain: dE/dR_moved += Σ_i A_i · dα_i/dCN · dCN_i/dR_moved.
    for i in 0..nat {
        let scale = alpha_adjoint[i] * alpha[i].dalpha_dcn;
        if scale == 0.0 {
            continue;
        }
        for (moved, gradient_entry) in gradient.iter_mut().enumerate() {
            for axis in 0..3 {
                gradient_entry[axis] += scale * coordination_derivatives[i][moved][axis];
            }
        }
    }
    Ok(gradient)
}

/// Direct geometric VIRIAL of the periodic repulsion energy for the analytic
/// STRESS (first analytic-stress increment). Returns the tensor
/// `W_αβ = Σ_{i,j,T} ½ z_i z_j · k′(r)/r · s_α s_β`, `s = r_i − r_j + T`
/// (home i=j term skipped, cutoff applied); the caller forms the stress as
/// `σ_αβ = W_αβ / V`. This is the α-FROZEN part, exactly analogous to the
/// direct `k′(r)·r̂` scatter in [`repulsion_gradient_images`] — the `α(CN)`
/// strain chain is a SEPARATE contribution (not yet included here). Unlike the
/// force, the i==j SELF-images do NOT cancel for the stress (`s ⊗ s` is even
/// in `T`), so they are summed in.
pub fn repulsion_stress_virial_images(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    alpha: &[RepulsionScaledAlpha],
    zeff: &[f64],
    pair: &RepulsionPair,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> Result<[[f64; 3]; 3]> {
    let nat = positions.len();
    if elements.len() != nat || alpha.len() != nat || zeff.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic repulsion stress virial".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!(
                "{} elements, {} alpha, {} zeff",
                elements.len(),
                alpha.len(),
                zeff.len()
            ),
        });
    }
    let mut virial = [[0.0; 3]; 3];
    for i in 0..nat {
        for j in 0..nat {
            let rij = displacement(positions, i, j);
            for image in images {
                if i == j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let derivatives = pair_kernel_derivatives(
                    r,
                    alpha[i].alpha,
                    alpha[j].alpha,
                    elements[i],
                    elements[j],
                    pair,
                );
                let scale = 0.5 * zeff[i] * zeff[j] * derivatives.dkernel_dr / r;
                for (a, row) in virial.iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += scale * shifted[a] * shifted[b];
                    }
                }
            }
        }
    }
    Ok(virial)
}

/// FULL periodic repulsion stress virial: the direct geometric part (as in
/// [`repulsion_stress_virial_images`]) PLUS the `α(CN)` strain chain
/// `Σ_i A_i (dα_i/dCN) (dCN_i/dε)`, where `A_i = ∂E/∂α_i` is the α-adjoint and
/// `cn_strain_derivatives[i] = dCN_i/dε` (symmetric 3×3, from
/// `coordination::periodic_coordination_strain_derivatives`). Exactly mirrors
/// how [`repulsion_gradient_images`] splits the direct `k′·r̂` scatter from the
/// CN adjoint chain; the caller forms `σ_αβ = W_αβ / V`.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_stress_images(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    alpha: &[RepulsionScaledAlpha],
    zeff: &[f64],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    pair: &RepulsionPair,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> Result<[[f64; 3]; 3]> {
    let nat = positions.len();
    if elements.len() != nat
        || alpha.len() != nat
        || zeff.len() != nat
        || cn_strain_derivatives.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic repulsion stress".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!(
                "{} elements, {} alpha, {} zeff, {} CN-strain rows",
                elements.len(),
                alpha.len(),
                zeff.len(),
                cn_strain_derivatives.len()
            ),
        });
    }
    let mut virial = [[0.0; 3]; 3];
    let mut alpha_adjoint = vec![0.0; nat];
    for i in 0..nat {
        for j in 0..nat {
            let rij = displacement(positions, i, j);
            for image in images {
                if i == j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let derivatives = pair_kernel_derivatives(
                    r,
                    alpha[i].alpha,
                    alpha[j].alpha,
                    elements[i],
                    elements[j],
                    pair,
                );
                let weight = 0.5 * zeff[i] * zeff[j];
                let scale = weight * derivatives.dkernel_dr / r;
                for (a, row) in virial.iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += scale * shifted[a] * shifted[b];
                    }
                }
                alpha_adjoint[i] += weight * derivatives.dkernel_dalpha_i;
                alpha_adjoint[j] += weight * derivatives.dkernel_dalpha_j;
            }
        }
    }
    // α(CN) strain chain: W_αβ += Σ_i A_i · dα_i/dCN · dCN_i/dε_αβ.
    for i in 0..nat {
        let chain = alpha_adjoint[i] * alpha[i].dalpha_dcn;
        if chain == 0.0 {
            continue;
        }
        for (a, row) in virial.iter_mut().enumerate() {
            for (b, cell) in row.iter_mut().enumerate() {
                *cell += chain * cn_strain_derivatives[i][a][b];
            }
        }
    }
    Ok(virial)
}

pub fn repulsion_matrix_energy_potential(
    zeff: &[f64],
    dzeff_dq: &[f64],
    repulsion_matrix: &Matrix,
) -> Result<RepulsionMatrixEnergy> {
    let nat = zeff.len();
    if dzeff_dq.len() != nat || repulsion_matrix.nrows() != nat || repulsion_matrix.ncols() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "repulsion matrix energy/potential".to_string(),
            expected: format!("{nat} Zeff values and {nat}x{nat} matrix"),
            actual: format!(
                "{} dZeff values and {}x{} matrix",
                dzeff_dq.len(),
                repulsion_matrix.nrows(),
                repulsion_matrix.ncols()
            ),
        });
    }
    let zeff_adjoint = repulsion_matrix.mul_vec(zeff)?;
    let energy = 0.5
        * zeff
            .iter()
            .zip(zeff_adjoint.iter())
            .map(|(z, adjoint)| z * adjoint)
            .sum::<f64>();
    let charge_potential = dzeff_dq
        .iter()
        .zip(zeff_adjoint.iter())
        .map(|(dz, adjoint)| dz * adjoint)
        .collect();
    Ok(RepulsionMatrixEnergy {
        energy,
        charge_potential,
        zeff_adjoint,
    })
}

pub fn repulsion_energy_potential_gradient(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    charges: &[f64],
    coordination_numbers: &[f64],
    dcn_dxyz: &[Vec<[f64; 3]>],
    pair: &RepulsionPair,
    cutoff: f64,
) -> Result<RepulsionEnergyGradient> {
    validate_atom_arrays(
        positions,
        elements,
        coordination_numbers,
        "repulsion energy/gradient",
    )?;
    let nat = positions.len();
    if charges.len() != nat || dcn_dxyz.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "repulsion charge/CN arrays".to_string(),
            expected: format!("{nat} charges and CN derivative rows"),
            actual: format!(
                "{} charges and {} CN derivative rows",
                charges.len(),
                dcn_dxyz.len()
            ),
        });
    }

    let mut alpha = vec![0.0; nat];
    let mut dalpha_dcn = vec![0.0; nat];
    let mut zeff = vec![0.0; nat];
    let mut dzeff_dq = vec![0.0; nat];
    for atom in 0..nat {
        let scaled_alpha = repulsion_scaled_alpha(elements[atom], coordination_numbers[atom]);
        alpha[atom] = scaled_alpha.alpha;
        dalpha_dcn[atom] = scaled_alpha.dalpha_dcn;
        let scaled_zeff = repulsion_scaled_zeff(elements[atom], charges[atom]);
        zeff[atom] = scaled_zeff.zeff;
        dzeff_dq[atom] = scaled_zeff.dzeff_dq;
    }

    let mut energy = 0.0;
    let mut gradient = vec![[0.0; 3]; nat];
    let mut denergy_dr = Matrix::zeros(nat, nat);
    let mut denergy_dalpha = vec![0.0; nat];
    let mut denergy_dzeff = vec![0.0; nat];

    // design §12 (neighbour lists): the molecular cell list, enumerating the same `(i, j)`
    // pairs (`j > i`, `1e-14 < r ≤ cutoff`) in the same order the double loop
    // did — bit-identical. NOTE the production cutoff is 50 bohr
    // (`CalculationOptions::repulsion_cutoff_bohr`), which exceeds the extent
    // of most molecules, so on those the grid legitimately degenerates to one
    // cell and the enumeration is the full `O(N²)` one; the saving appears
    // only once the molecule is larger than the cutoff.
    let neighbors = crate::periodic::PairNeighborList::molecular(
        positions,
        cutoff,
        crate::periodic::PairOrder::UpperStrict,
    )?;
    neighbors.for_each_pair(|i, j, in_range| {
        for neighbor in in_range {
            let r = neighbor.distance;
            pair.validate_reference_radius(elements[i], elements[j])?;
            let unit = scale(neighbor.delta, 1.0 / r);
            let derivatives =
                pair_kernel_derivatives(r, alpha[i], alpha[j], elements[i], elements[j], pair);
            let prefactor = zeff[i] * zeff[j];
            energy += prefactor * derivatives.kernel;

            let dedr = prefactor * derivatives.dkernel_dr;
            denergy_dr[(i, j)] += dedr;
            denergy_dr[(j, i)] += dedr;
            add_scaled(&mut gradient[i], unit, dedr);
            add_scaled(&mut gradient[j], unit, -dedr);

            denergy_dalpha[i] += prefactor * derivatives.dkernel_dalpha_i;
            denergy_dalpha[j] += prefactor * derivatives.dkernel_dalpha_j;
            denergy_dzeff[i] += zeff[j] * derivatives.kernel;
            denergy_dzeff[j] += zeff[i] * derivatives.kernel;
        }
        Ok(())
    })?;

    for atom in 0..nat {
        if dcn_dxyz[atom].len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "repulsion CN derivative row".to_string(),
                expected: format!("{nat} Cartesian derivative rows"),
                actual: format!("{} Cartesian derivative rows", dcn_dxyz[atom].len()),
            });
        }
        let denergy_dcn = denergy_dalpha[atom] * dalpha_dcn[atom];
        for coord_atom in 0..nat {
            for axis in 0..3 {
                gradient[coord_atom][axis] += denergy_dcn * dcn_dxyz[atom][coord_atom][axis];
            }
        }
    }

    let charge_potential = dzeff_dq
        .iter()
        .zip(denergy_dzeff.iter())
        .map(|(dz, adjoint)| dz * adjoint)
        .collect();

    Ok(RepulsionEnergyGradient {
        energy,
        charge_potential,
        denergy_dalpha,
        denergy_dzeff,
        denergy_dr,
        gradient,
    })
}

/// Pair exponent `a = α_iα_j/(α_i + α_j)`, zero when the sum vanishes. Value
/// path genericized over [`Scalar`] (the first Jet slice); bit-identical at `T = f64`
/// (see the `legacy` test module).
///
/// Kink audit (design §1.2): the `|α_i + α_j| < 1e-14` test is a numerical
/// guard compared on the VALUE — a constant branch with zero derivative,
/// unreachable for physical (positive) exponents.
pub(crate) fn alpha_pair<T: Scalar>(alpha_i: T, alpha_j: T) -> T
where
    f64: LhsOps<T>,
{
    let denom = alpha_i + alpha_j;
    if denom.value().abs() < 1.0e-14 {
        T::from_f64(0.0)
    } else {
        alpha_i * alpha_j / denom
    }
}

fn dalpha_pair_dalpha_i(alpha_i: f64, alpha_j: f64) -> f64 {
    let denom = alpha_i + alpha_j;
    if denom.abs() < 1.0e-14 {
        0.0
    } else {
        alpha_j * alpha_j / (denom * denom)
    }
}

fn dalpha_pair_dalpha_j(alpha_i: f64, alpha_j: f64) -> f64 {
    let denom = alpha_i + alpha_j;
    if denom.abs() < 1.0e-14 {
        0.0
    } else {
        alpha_i * alpha_i / (denom * denom)
    }
}

#[derive(Clone, Copy, Debug)]
struct Terms {
    poly: f64,
    dpoly: f64,
    exp_sum: f64,
    dexp_sum_dr: f64,
    dexp_sum_daij: f64,
}

fn terms(
    r: f64,
    aij: f64,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    p: &RepulsionPair,
) -> Terms {
    let r = r.max(1.0e-14);
    let r0 = p.reference_radius(element_i, element_j);
    let t = r0 / r;
    let dt_dr = -t / r;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let k1 = arithmetic_average(element_i.k1, element_j.k1);
    let k2 = p.pair_k2(element_i, element_j);
    let poly = 1.0 + k1 / r + k2 * t2 + p.k3 * t3 + p.k4 * t4;
    let dpoly = -k1 / (r * r) + (2.0 * k2 * t + 3.0 * p.k3 * t2 + 4.0 * p.k4 * t3) * dt_dr;

    // The pair distance offset is the geometric mean of the element offsets
    // (water O-H kernel pins sqrt(ro_O * ro_H); the arithmetic mean misses the
    // reference pair kernel by 3%).
    let pair_offset = (element_i.r_offset * element_j.r_offset).max(0.0).sqrt();
    let base = (r + pair_offset).max(1.0e-14);
    let base_p1 = base.powf(p.power1);
    let base_p2 = base.powf(p.power2);
    let e1 = (-aij * base_p1).exp();
    let e2 = (-p.scale2 * aij * base_p2).exp();
    let de1_dr = e1 * (-aij * p.power1 * base.powf(p.power1 - 1.0));
    let de2_dr = e2 * (-p.scale2 * aij * p.power2 * base.powf(p.power2 - 1.0));
    let de1_da = e1 * -base_p1;
    let de2_da = e2 * -p.scale2 * base_p2;

    Terms {
        poly,
        dpoly,
        exp_sum: e1 + p.coeff2 * e2,
        dexp_sum_dr: de1_dr + p.coeff2 * de2_dr,
        dexp_sum_daij: de1_da + p.coeff2 * de2_da,
    }
}

#[derive(Clone, Copy, Debug)]
struct TermsSecond {
    poly: f64,
    poly_r: f64,
    poly_rr: f64,
    exp_sum: f64,
    exp_sum_r: f64,
    exp_sum_aij: f64,
    exp_sum_rr: f64,
    exp_sum_r_aij: f64,
    exp_sum_aij_aij: f64,
}

fn terms_second(
    r: f64,
    aij: f64,
    element_i: RepulsionElement,
    element_j: RepulsionElement,
    p: &RepulsionPair,
) -> TermsSecond {
    let r = r.max(1.0e-14);
    let r0 = p.reference_radius(element_i, element_j);
    let t = r0 / r;
    let t_r = -t / r;
    let t_rr = 2.0 * t / (r * r);
    let t2 = t * t;
    let t3 = t2 * t;
    let k1 = arithmetic_average(element_i.k1, element_j.k1);
    let k2 = p.pair_k2(element_i, element_j);

    let poly = 1.0 + k1 / r + k2 * t2 + p.k3 * t3 + p.k4 * t2 * t2;
    // d(poly)/dt-part = 2k2 t + 3k3 t² + 4k4 t³.
    let dpoly_dt = 2.0 * k2 * t + 3.0 * p.k3 * t2 + 4.0 * p.k4 * t3;
    let d2poly_dt2 = 2.0 * k2 + 6.0 * p.k3 * t + 12.0 * p.k4 * t2;
    let poly_r = -k1 / (r * r) + dpoly_dt * t_r;
    let poly_rr = 2.0 * k1 / (r * r * r) + d2poly_dt2 * t_r * t_r + dpoly_dt * t_rr;

    let pair_offset = (element_i.r_offset * element_j.r_offset).max(0.0).sqrt();
    let base = (r + pair_offset).max(1.0e-14);
    let (p1, p2, scale2, coeff2) = (p.power1, p.power2, p.scale2, p.coeff2);
    let base_p1 = base.powf(p1);
    let base_p2 = base.powf(p2);

    // e1 = exp(-aij·base^p1); u1 = -aij·base^p1.
    let u1_r = -aij * p1 * base.powf(p1 - 1.0);
    let u1_aij = -base_p1;
    let u1_rr = -aij * p1 * (p1 - 1.0) * base.powf(p1 - 2.0);
    let u1_r_aij = -p1 * base.powf(p1 - 1.0);
    let e1 = (-aij * base_p1).exp();
    let e1_r = e1 * u1_r;
    let e1_aij = e1 * u1_aij;
    let e1_rr = e1 * (u1_r * u1_r + u1_rr);
    let e1_r_aij = e1 * (u1_r * u1_aij + u1_r_aij);
    let e1_aij_aij = e1 * u1_aij * u1_aij;

    // e2 = exp(-scale2·aij·base^p2); u2 = -scale2·aij·base^p2.
    let u2_r = -scale2 * aij * p2 * base.powf(p2 - 1.0);
    let u2_aij = -scale2 * base_p2;
    let u2_rr = -scale2 * aij * p2 * (p2 - 1.0) * base.powf(p2 - 2.0);
    let u2_r_aij = -scale2 * p2 * base.powf(p2 - 1.0);
    let e2 = (-scale2 * aij * base_p2).exp();
    let e2_r = e2 * u2_r;
    let e2_aij = e2 * u2_aij;
    let e2_rr = e2 * (u2_r * u2_r + u2_rr);
    let e2_r_aij = e2 * (u2_r * u2_aij + u2_r_aij);
    let e2_aij_aij = e2 * u2_aij * u2_aij;

    TermsSecond {
        poly,
        poly_r,
        poly_rr,
        exp_sum: e1 + coeff2 * e2,
        exp_sum_r: e1_r + coeff2 * e2_r,
        exp_sum_aij: e1_aij + coeff2 * e2_aij,
        exp_sum_rr: e1_rr + coeff2 * e2_rr,
        exp_sum_r_aij: e1_r_aij + coeff2 * e2_r_aij,
        exp_sum_aij_aij: e1_aij_aij + coeff2 * e2_aij_aij,
    }
}

impl RepulsionElement {
    fn neutral() -> Self {
        Self {
            atomic_number: 0,
            alpha0: 0.0,
            k_cn: 0.0,
            zeff0: 0.0,
            k_q: 0.0,
            r_offset: 0.0,
            k1: 0.0,
            covalent_radius: 1.0,
            vdw_scale: 1.0,
        }
    }
}

impl RepulsionPair {
    fn validate_reference_radius(
        &self,
        element_i: RepulsionElement,
        element_j: RepulsionElement,
    ) -> Result<()> {
        if self.vdw_pair_radii_packed.is_empty() {
            return Ok(());
        }
        let Some(zi0) = element_index0(element_i.atomic_number) else {
            return Err(GxtbError::InvalidInput(format!(
                "repulsion reference radius requires a real atomic number, got {}",
                element_i.atomic_number
            )));
        };
        let Some(zj0) = element_index0(element_j.atomic_number) else {
            return Err(GxtbError::InvalidInput(format!(
                "repulsion reference radius requires a real atomic number, got {}",
                element_j.atomic_number
            )));
        };
        let hi = zi0.max(zj0);
        let lo = zi0.min(zj0);
        let packed = hi * (hi + 1) / 2 + lo;
        let Some(value) = self.vdw_pair_radii_packed.get(packed).copied() else {
            return Err(GxtbError::InvalidInput(format!(
                "vdw_pair_radii_packed missing pair Z={} Z={} at packed index {}",
                element_i.atomic_number, element_j.atomic_number, packed
            )));
        };
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "vdw_pair_radii_packed pair Z={} Z={} at packed index {} must be finite, got {}",
                element_i.atomic_number, element_j.atomic_number, packed, value
            )));
        }
        Ok(())
    }

    fn pair_k2(&self, element_i: RepulsionElement, element_j: RepulsionElement) -> f64 {
        arithmetic_average(
            self.element_k2_seed(element_i),
            self.element_k2_seed(element_j),
        )
    }

    fn element_k2_seed(&self, element: RepulsionElement) -> f64 {
        if element.atomic_number > 0 && element.atomic_number <= 2 {
            self.k2_light
        } else {
            self.k2_heavy
        }
    }

    fn reference_radius(&self, element_i: RepulsionElement, element_j: RepulsionElement) -> f64 {
        arithmetic_average(element_i.vdw_scale, element_j.vdw_scale)
            * self.packed_vdw_radius(element_i.atomic_number, element_j.atomic_number)
    }

    fn packed_vdw_radius(&self, zi: u8, zj: u8) -> f64 {
        if self.vdw_pair_radii_packed.is_empty() {
            return self.fallback_reference_radius;
        }
        let Some(zi0) = element_index0(zi) else {
            return self.fallback_reference_radius;
        };
        let Some(zj0) = element_index0(zj) else {
            return self.fallback_reference_radius;
        };
        let hi = zi0.max(zj0);
        let lo = zi0.min(zj0);
        let packed = hi * (hi + 1) / 2 + lo;
        self.vdw_pair_radii_packed
            .get(packed)
            .copied()
            .unwrap_or(self.fallback_reference_radius)
    }
}

fn arithmetic_average(left: f64, right: f64) -> f64 {
    0.5 * (left + right)
}

fn element_index0(atomic_number: u8) -> Option<usize> {
    atomic_number.checked_sub(1).map(usize::from)
}

fn required_float_any(store: &ParameterStore, names: &[&str], index0: usize) -> Result<f64> {
    let mut errors = Vec::new();
    for name in names {
        match store.float_at(name, index0) {
            Ok(value) if value.is_finite() => return Ok(value),
            Ok(value) => {
                return Err(GxtbError::InvalidInput(format!(
                    "repulsion parameter {name}[{index0}] must be finite, got {value}"
                )));
            }
            Err(error) => errors.push(format!("{name}: {error}")),
        }
    }
    Err(GxtbError::MissingParameter(format!(
        "{} at index {index0}; tried {}",
        names[0],
        errors.join(", ")
    )))
}

fn validate_atom_arrays<T>(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    values: &[T],
    context: &str,
) -> Result<()> {
    let nat = positions.len();
    if elements.len() != nat || values.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{nat} atom values"),
            actual: format!("{} elements and {} values", elements.len(), values.len()),
        });
    }
    Ok(())
}

fn displacement(positions: &[[f64; 3]], i: usize, j: usize) -> [f64; 3] {
    [
        positions[i][0] - positions[j][0],
        positions[i][1] - positions[j][1],
        positions[i][2] - positions[j][2],
    ]
}

fn norm(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn add_scaled(target: &mut [f64; 3], vector: [f64; 3], factor: f64) {
    target[0] += factor * vector[0];
    target[1] += factor * vector[1];
    target[2] += factor * vector[2];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(z: u8) -> RepulsionElement {
        RepulsionElement {
            atomic_number: z,
            alpha0: 1.0,
            k_cn: 0.2,
            zeff0: f64::from(z),
            k_q: 0.1,
            r_offset: 0.05 * f64::from(z),
            k1: 0.1 * f64::from(z),
            covalent_radius: 0.7 + 0.1 * f64::from(z),
            vdw_scale: 1.0 + 0.02 * f64::from(z),
        }
    }

    /// PBC Phase 7 gate: the periodic repulsion gradient (image k′ scatter +
    /// α(CN) adjoint chain) matches central FD of `½ zᵀ M(R, α(CN(R))) z`
    /// with a SYNTHETIC linear CN model `CN_i(R) = CN_i + Σ_c dcn_i,c·ΔR_c`
    /// (the same layout the production periodic CN feeds in).
    #[test]
    fn periodic_repulsion_gradient_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};
        let a = 6.5;
        let cutoff = 25.0;
        let pair = RepulsionPair::default();
        let elements = [elem(11), elem(17)];
        let zeff = [1.05, 6.8];
        let base_positions = [[0.0, 0.0, 0.0], [2.4, 1.3, 0.8]];
        let base_cn = [3.1, 2.2];
        // Synthetic dCN_i/dR_c, layout [whose][moved][axis].
        let dcn: Vec<Vec<[f64; 3]>> = vec![
            vec![[0.02, -0.01, 0.005], [-0.02, 0.01, -0.005]],
            vec![[-0.015, 0.008, 0.01], [0.015, -0.008, -0.01]],
        ];
        let lattice =
            Lattice::new([[a, 0.0, 0.0], [0.2, a, 0.0], [-0.1, 0.3, a]]).expect("lattice");
        let images = lattice_translations_within(&lattice, cutoff, 6.0).expect("images");

        let energy_at = |displacements: &[(usize, f64)]| -> f64 {
            let mut positions = base_positions;
            let mut cn = base_cn;
            for &(component, delta) in displacements {
                positions[component / 3][component % 3] += delta;
                for i in 0..2 {
                    cn[i] += dcn[i][component / 3][component % 3] * delta;
                }
            }
            let alpha: Vec<f64> = (0..2)
                .map(|i| repulsion_scaled_alpha(elements[i], cn[i]).alpha)
                .collect();
            let matrix =
                repulsion_matrix_images(&positions, &elements, &alpha, &pair, cutoff, &images)
                    .expect("matrix");
            let mut energy = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    energy += 0.5 * zeff[i] * zeff[j] * matrix[(i, j)];
                }
            }
            energy
        };

        let scaled_alpha: Vec<RepulsionScaledAlpha> = (0..2)
            .map(|i| repulsion_scaled_alpha(elements[i], base_cn[i]))
            .collect();
        let gradient = repulsion_gradient_images(
            &base_positions,
            &elements,
            &scaled_alpha,
            &zeff,
            &dcn,
            &pair,
            cutoff,
            &images,
        )
        .expect("gradient");

        let step = 1.0e-6;
        for component in 0..6 {
            let fd =
                (energy_at(&[(component, step)]) - energy_at(&[(component, -step)])) / (2.0 * step);
            let analytic = gradient[component / 3][component % 3];
            assert!(
                (analytic - fd).abs() < 1.0e-7,
                "periodic repulsion gradient mismatch at component {component}: \
                 analytic {analytic} vs FD {fd}"
            );
        }
    }

    /// Analytic-stress increment gate: the DIRECT repulsion virial
    /// `W_αβ = Σ ½ z_i z_j k′(r)/r s_α s_β` matches central FD of the
    /// α-frozen periodic repulsion energy `½ zᵀ M z` under a single-component
    /// strain `ε_ab` (positions AND lattice deform affinely as
    /// `x_α += Σ_β ε_αβ x_β`, so `∂E/∂ε_ab = W_ab` directly, no ½ convention).
    #[test]
    fn periodic_repulsion_stress_virial_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};
        let cutoff = 25.0;
        let pair = RepulsionPair::default();
        let elements = [elem(11), elem(17)];
        let zeff = [1.05, 6.8];
        let base_positions = [[0.0, 0.0, 0.0], [2.4, 1.3, 0.8]];
        let base_cn = [3.1, 2.2];
        let a = 6.5;
        let lattice =
            Lattice::new([[a, 0.0, 0.0], [0.2, a, 0.0], [-0.1, 0.3, a]]).expect("lattice");
        // FROZEN alpha: this gate validates the DIRECT virial only (the α(CN)
        // strain chain is a separate, not-yet-implemented contribution).
        let alpha_frozen: Vec<f64> = (0..2)
            .map(|i| repulsion_scaled_alpha(elements[i], base_cn[i]).alpha)
            .collect();
        let scaled_alpha: Vec<RepulsionScaledAlpha> = (0..2)
            .map(|i| repulsion_scaled_alpha(elements[i], base_cn[i]))
            .collect();

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let rows = lattice.vectors();
            let strained = Lattice::new([
                strain_apply(eps, rows[0]),
                strain_apply(eps, rows[1]),
                strain_apply(eps, rows[2]),
            ])
            .expect("strained lattice");
            let images = lattice_translations_within(&strained, cutoff, 6.0).expect("images");
            let matrix = repulsion_matrix_images(
                &positions,
                &elements,
                &alpha_frozen,
                &pair,
                cutoff,
                &images,
            )
            .expect("matrix");
            let mut e = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    e += 0.5 * zeff[i] * zeff[j] * matrix[(i, j)];
                }
            }
            e
        };

        let images0 = lattice_translations_within(&lattice, cutoff, 6.0).expect("images");
        let virial = repulsion_stress_virial_images(
            &base_positions,
            &elements,
            &scaled_alpha,
            &zeff,
            &pair,
            cutoff,
            &images0,
        )
        .expect("virial");

        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "repulsion stress virial mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// FULL periodic repulsion stress (direct virial + α(CN) strain chain)
    /// vs central FD of `½ zᵀ M(R(ε), α(CN(ε))) z` with a SYNTHETIC linear
    /// `CN_i(ε) = CN_i + Σ_ab dCN_i,ab · ε_ab` (mirrors the gradient gate's
    /// synthetic CN model). Single-component strain ⇒ `∂E/∂ε_ab = W_ab`.
    #[test]
    fn periodic_repulsion_stress_full_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};
        let cutoff = 25.0;
        let pair = RepulsionPair::default();
        let elements = [elem(11), elem(17)];
        let zeff = [1.05, 6.8];
        let base_positions = [[0.0, 0.0, 0.0], [2.4, 1.3, 0.8]];
        let base_cn = [3.1, 2.2];
        let a = 6.5;
        let lattice =
            Lattice::new([[a, 0.0, 0.0], [0.2, a, 0.0], [-0.1, 0.3, a]]).expect("lattice");
        // Synthetic dCN_i/dε (per-atom 3×3), arbitrary — exercises the chain.
        let dcn_strain: Vec<[[f64; 3]; 3]> = vec![
            [
                [0.05, -0.01, 0.02],
                [-0.01, 0.03, 0.01],
                [0.02, 0.01, -0.04],
            ],
            [
                [-0.03, 0.015, -0.008],
                [0.015, 0.02, 0.005],
                [-0.008, 0.005, 0.01],
            ],
        ];
        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let alpha: Vec<f64> = (0..2)
                .map(|i| {
                    let mut cn = base_cn[i];
                    for a in 0..3 {
                        for b in 0..3 {
                            cn += dcn_strain[i][a][b] * eps[a][b];
                        }
                    }
                    repulsion_scaled_alpha(elements[i], cn).alpha
                })
                .collect();
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let rows = lattice.vectors();
            let strained = Lattice::new([
                strain_apply(eps, rows[0]),
                strain_apply(eps, rows[1]),
                strain_apply(eps, rows[2]),
            ])
            .expect("strained lattice");
            let images = lattice_translations_within(&strained, cutoff, 6.0).expect("images");
            let matrix =
                repulsion_matrix_images(&positions, &elements, &alpha, &pair, cutoff, &images)
                    .expect("matrix");
            let mut e = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    e += 0.5 * zeff[i] * zeff[j] * matrix[(i, j)];
                }
            }
            e
        };

        let scaled_alpha: Vec<RepulsionScaledAlpha> = (0..2)
            .map(|i| repulsion_scaled_alpha(elements[i], base_cn[i]))
            .collect();
        let images0 = lattice_translations_within(&lattice, cutoff, 6.0).expect("images");
        let virial = repulsion_stress_images(
            &base_positions,
            &elements,
            &scaled_alpha,
            &zeff,
            &dcn_strain,
            &pair,
            cutoff,
            &images0,
        )
        .expect("stress");

        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "full repulsion stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    #[test]
    fn periodic_repulsion_matrix_supercell_invariance_and_molecular_limit() {
        use crate::periodic::{Lattice, lattice_translations_within};

        let a = 6.0;
        let cutoff = 30.0;
        let pair = RepulsionPair::default();
        let elements = [elem(11), elem(17)];
        let alpha = [1.0, 1.1];
        let zeff = [1.0, 7.0];
        let dzeff = [0.1, 0.2];
        let positions = [[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]];

        let lattice = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("lattice");
        let images = lattice_translations_within(&lattice, cutoff, 0.0).expect("images");
        let matrix = repulsion_matrix_images(&positions, &elements, &alpha, &pair, cutoff, &images)
            .expect("periodic matrix");
        let energy = repulsion_matrix_energy_potential(&zeff, &dzeff, &matrix)
            .expect("energy")
            .energy;

        // 2×1×1 supercell: replicate atoms, double the x lattice vector.
        let super_positions = [
            [0.0, 0.0, 0.0],
            [3.0, 3.0, 3.0],
            [a, 0.0, 0.0],
            [a + 3.0, 3.0, 3.0],
        ];
        let super_elements = [elements[0], elements[1], elements[0], elements[1]];
        let super_alpha = [alpha[0], alpha[1], alpha[0], alpha[1]];
        let super_zeff = [zeff[0], zeff[1], zeff[0], zeff[1]];
        let super_dzeff = [dzeff[0], dzeff[1], dzeff[0], dzeff[1]];
        let super_lattice =
            Lattice::new([[2.0 * a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("supercell");
        let super_images =
            lattice_translations_within(&super_lattice, cutoff, 0.0).expect("super images");
        let super_matrix = repulsion_matrix_images(
            &super_positions,
            &super_elements,
            &super_alpha,
            &pair,
            cutoff,
            &super_images,
        )
        .expect("supercell matrix");
        let super_energy =
            repulsion_matrix_energy_potential(&super_zeff, &super_dzeff, &super_matrix)
                .expect("supercell energy")
                .energy;
        assert!(
            (super_energy - 2.0 * energy).abs() < 1.0e-10 * energy.abs().max(1.0),
            "supercell repulsion not size-extensive: {super_energy} vs 2×{energy}"
        );

        // Molecular limit: a huge box leaves only the T=0 image.
        let big_box = Lattice::new([[500.0, 0.0, 0.0], [0.0, 500.0, 0.0], [0.0, 0.0, 500.0]])
            .expect("big box");
        let home_only = lattice_translations_within(&big_box, cutoff, 0.0).expect("home images");
        let periodic_matrix =
            repulsion_matrix_images(&positions, &elements, &alpha, &pair, cutoff, &home_only)
                .expect("boxed matrix");
        let molecular_matrix =
            repulsion_matrix(&positions, &elements, &alpha, &pair, cutoff).expect("molecular");
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (periodic_matrix[(i, j)] - molecular_matrix[(i, j)]).abs() < 1.0e-14,
                    "molecular limit mismatch at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn default_pair_constants_match_reference_values() {
        let pair = RepulsionPair::default();
        assert_eq!(pair.power1, GXTB_REPULSION_POWER1);
        assert_eq!(pair.power2, GXTB_REPULSION_POWER2);
        assert_eq!(pair.scale2, GXTB_REPULSION_SCALE2);
        assert_eq!(pair.coeff2, GXTB_REPULSION_COEFF2);
        assert_eq!(pair.k2_light, GXTB_REPULSION_K2_LIGHT);
        assert_eq!(pair.k2_heavy, GXTB_REPULSION_K2_HEAVY);
        assert_eq!(pair.k3, GXTB_REPULSION_K3);
        assert_eq!(pair.k4, GXTB_REPULSION_K4);
    }

    #[test]
    fn scaled_alpha_uses_reference_cn_smoothing() {
        let element = elem(8);
        let result = repulsion_scaled_alpha(element, 0.0);
        assert!((result.alpha - element.alpha0).abs() < 1.0e-15);
        assert!(
            (result.dalpha_dcn
                - 0.5 * element.alpha0 * element.k_cn / GXTB_REPULSION_SQRT_CN_EPSILON)
                .abs()
                < 1.0e-8
        );

        let cn = 2.3;
        let sqrt_cn = (cn + GXTB_REPULSION_CN_EPSILON).sqrt();
        let expected_alpha =
            element.alpha0 * (1.0 + element.k_cn * (sqrt_cn - GXTB_REPULSION_SQRT_CN_EPSILON));
        let expected_derivative = 0.5 * element.alpha0 * element.k_cn / sqrt_cn;
        let result = repulsion_scaled_alpha(element, cn);
        assert!((result.alpha - expected_alpha).abs() < 1.0e-15);
        assert!((result.dalpha_dcn - expected_derivative).abs() < 1.0e-15);
    }

    #[test]
    fn reference_radius_uses_packed_vdw_table_and_average_scale() {
        let pair = RepulsionPair {
            vdw_pair_radii_packed: vec![1.1, 1.2, 1.3],
            ..RepulsionPair::default()
        };
        let left = RepulsionElement {
            vdw_scale: 0.5,
            ..elem(1)
        };
        let right = RepulsionElement {
            vdw_scale: 0.9,
            ..elem(2)
        };
        let expected = 0.5 * (0.5 + 0.9) * 1.2;
        assert!((pair.reference_radius(left, right) - expected).abs() < 1.0e-15);
    }

    #[test]
    fn distance_derivative_matches_finite_difference() {
        let p = RepulsionPair {
            power1: 1.2,
            power2: 2.0,
            scale2: 0.7,
            coeff2: 0.4,
            k2_light: 0.4,
            k2_heavy: 0.35,
            k3: -0.1,
            k4: 0.05,
            fallback_reference_radius: 1.3,
            ..RepulsionPair::default()
        };
        let r = 2.4;
        let h = 1.0e-6;
        let fd = (pair_kernel(r + h, 1.8, 2.1, &p) - pair_kernel(r - h, 1.8, 2.1, &p)) / (2.0 * h);
        assert!((fd - pair_kernel_dr(r, 1.8, 2.1, &p)).abs() < 1.0e-8);
    }

    #[test]
    fn alpha_derivative_matches_finite_difference() {
        let p = RepulsionPair::default();
        let ai = 1.8;
        let aj = 2.1;
        let h = 1.0e-6;
        let fd = (pair_kernel(2.4, ai + h, aj, &p) - pair_kernel(2.4, ai - h, aj, &p)) / (2.0 * h);
        assert!((fd - pair_kernel_dalpha_i(2.4, ai, aj, &p)).abs() < 1.0e-8);
    }

    #[test]
    fn detailed_pair_derivatives_match_finite_difference() {
        let p = RepulsionPair {
            power1: 1.4,
            power2: 2.2,
            scale2: 0.6,
            coeff2: 0.3,
            k2_light: 0.2,
            k2_heavy: 0.14,
            k3: -0.03,
            k4: 0.01,
            fallback_reference_radius: 1.1,
            ..RepulsionPair::default()
        };
        let r = 2.2;
        let ai = 1.5;
        let aj = 1.8;
        let ei = elem(1);
        let ej = elem(8);
        let result = pair_kernel_derivatives(r, ai, aj, ei, ej, &p);
        let h = 1.0e-6;
        let e_r_plus = pair_kernel_derivatives(r + h, ai, aj, ei, ej, &p).kernel;
        let e_r_minus = pair_kernel_derivatives(r - h, ai, aj, ei, ej, &p).kernel;
        let e_ai_plus = pair_kernel_derivatives(r, ai + h, aj, ei, ej, &p).kernel;
        let e_ai_minus = pair_kernel_derivatives(r, ai - h, aj, ei, ej, &p).kernel;
        assert!(((e_r_plus - e_r_minus) / (2.0 * h) - result.dkernel_dr).abs() < 1.0e-8);
        assert!(((e_ai_plus - e_ai_minus) / (2.0 * h) - result.dkernel_dalpha_i).abs() < 1.0e-8);
    }

    #[test]
    fn pair_energy_second_derivatives_match_finite_difference() {
        // The full frozen-density repulsion pair-energy Hessian in
        // (r, q_i, q_j, CN_i, CN_j) vs central-FD gradient + 4-corner-FD Hessian
        // of E = Z_i(q_i) Z_j(q_j) K(r, α_i(CN_i), α_j(CN_j)).
        let p = RepulsionPair {
            power1: 1.3,
            power2: 2.1,
            scale2: 0.65,
            coeff2: 0.35,
            k2_light: 0.15,
            k2_heavy: 0.11,
            k3: -0.02,
            k4: 0.008,
            fallback_reference_radius: 1.25,
            ..RepulsionPair::default()
        };
        let ei = elem(1);
        let ej = elem(8);
        let v0 = [2.3f64, 0.12, -0.34, 1.7, 3.1];

        let energy = |v: [f64; 5]| -> f64 {
            let zi = repulsion_scaled_zeff(ei, v[1]).zeff;
            let zj = repulsion_scaled_zeff(ej, v[2]).zeff;
            let ai = repulsion_scaled_alpha(ei, v[3]).alpha;
            let aj = repulsion_scaled_alpha(ej, v[4]).alpha;
            zi * zj * pair_kernel_derivatives(v[0], ai, aj, ei, ej, &p).kernel
        };

        let result =
            repulsion_pair_energy_second_derivatives(v0[0], ei, ej, v0[1], v0[2], v0[3], v0[4], &p);

        let h = 1.0e-4;
        for k in 0..5 {
            let mut vp = v0;
            vp[k] += h;
            let mut vm = v0;
            vm[k] -= h;
            let fd = (energy(vp) - energy(vm)) / (2.0 * h);
            assert!(
                (result.gradient[k] - fd).abs() < 1.0e-6,
                "grad[{k}] = {} vs fd {fd}",
                result.gradient[k]
            );
        }
        for a in 0..5 {
            for b in 0..5 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    energy(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 1.0e-5,
                    "H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }

    #[test]
    fn matrix_energy_and_charge_potential_match_finite_difference() {
        let zeff = [1.1, 1.8, 0.7];
        let dzeff = [-0.2, -0.3, -0.1];
        let matrix =
            Matrix::from_vec(3, 3, vec![0.0, 0.4, 0.2, 0.4, 0.0, 0.3, 0.2, 0.3, 0.0]).unwrap();
        let result = repulsion_matrix_energy_potential(&zeff, &dzeff, &matrix).unwrap();
        let h = 1.0e-6;
        let mut plus = zeff;
        let mut minus = zeff;
        plus[1] += h * dzeff[1];
        minus[1] -= h * dzeff[1];
        let e_plus = repulsion_matrix_energy_potential(&plus, &dzeff, &matrix)
            .unwrap()
            .energy;
        let e_minus = repulsion_matrix_energy_potential(&minus, &dzeff, &matrix)
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.charge_potential[1]).abs() < 1.0e-10);
    }

    #[test]
    fn energy_gradient_matches_coordinate_finite_difference() {
        let positions = [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]];
        let elements = [elem(1), elem(1)];
        let charges = [0.1, -0.1];
        let cn = [0.5, 0.5];
        let dcn = vec![vec![[0.0; 3]; 2]; 2];
        let pair = RepulsionPair {
            power1: 1.2,
            k2_light: 0.05,
            k2_heavy: 0.04,
            fallback_reference_radius: 1.2,
            ..RepulsionPair::default()
        };
        let result = repulsion_energy_potential_gradient(
            &positions, &elements, &charges, &cn, &dcn, &pair, 20.0,
        )
        .unwrap();
        let h = 1.0e-6;
        let mut plus = positions;
        let mut minus = positions;
        plus[1][0] += h;
        minus[1][0] -= h;
        let e_plus =
            repulsion_energy_potential_gradient(&plus, &elements, &charges, &cn, &dcn, &pair, 20.0)
                .unwrap()
                .energy;
        let e_minus = repulsion_energy_potential_gradient(
            &minus, &elements, &charges, &cn, &dcn, &pair, 20.0,
        )
        .unwrap()
        .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient[1][0]).abs() < 1.0e-8);
    }
}

/// the first Jet slice bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every value function genericized in this file, moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::*;

    pub(super) fn repulsion_scaled_alpha(
        element: RepulsionElement,
        cn: f64,
    ) -> RepulsionScaledAlpha {
        let cn = cn.max(0.0);
        let sqrt_cn = (cn + GXTB_REPULSION_CN_EPSILON).sqrt();
        let alpha =
            element.alpha0 * (1.0 + element.k_cn * (sqrt_cn - GXTB_REPULSION_SQRT_CN_EPSILON));
        let dalpha_dcn = 0.5 * element.alpha0 * element.k_cn / sqrt_cn;
        RepulsionScaledAlpha { alpha, dalpha_dcn }
    }

    pub(super) fn repulsion_scaled_zeff(element: RepulsionElement, q: f64) -> RepulsionScaledZeff {
        RepulsionScaledZeff {
            zeff: element.zeff0 * (1.0 - element.k_q * q),
            dzeff_dq: -element.zeff0 * element.k_q,
        }
    }

    pub(super) fn alpha_pair(alpha_i: f64, alpha_j: f64) -> f64 {
        let denom = alpha_i + alpha_j;
        if denom.abs() < 1.0e-14 {
            0.0
        } else {
            alpha_i * alpha_j / denom
        }
    }

    /// The kernel value was never a standalone function: these are the value
    /// lines of `terms` followed by the `terms.poly * terms.exp_sum` product
    /// of `pair_kernel_derivatives`, verbatim.
    pub(super) fn pair_kernel_value(
        r: f64,
        aij: f64,
        element_i: RepulsionElement,
        element_j: RepulsionElement,
        p: &RepulsionPair,
    ) -> f64 {
        let r = r.max(1.0e-14);
        let r0 = p.reference_radius(element_i, element_j);
        let t = r0 / r;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let k1 = arithmetic_average(element_i.k1, element_j.k1);
        let k2 = p.pair_k2(element_i, element_j);
        let poly = 1.0 + k1 / r + k2 * t2 + p.k3 * t3 + p.k4 * t4;

        let pair_offset = (element_i.r_offset * element_j.r_offset).max(0.0).sqrt();
        let base = (r + pair_offset).max(1.0e-14);
        let base_p1 = base.powf(p.power1);
        let base_p2 = base.powf(p.power2);
        let e1 = (-aij * base_p1).exp();
        let e2 = (-p.scale2 * aij * base_p2).exp();

        let exp_sum = e1 + p.coeff2 * e2;
        poly * exp_sum
    }

    // ------------------------------------------------------------ fixtures

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid, and a decorrelated second coordinate.
    fn unit(i: usize) -> (f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        (u, v)
    }

    fn elements() -> (Vec<RepulsionElement>, RepulsionPair) {
        let store = ParameterStore::from_path("data/parameters").expect("parameters");
        let elements = [1u8, 6, 8, 11, 17]
            .iter()
            .map(|&z| RepulsionElement::from_store(&store, z).expect("element"))
            .collect();
        let pair = RepulsionPair::from_store_required(&store).expect("repulsion pair");
        (elements, pair)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    #[test]
    fn repulsion_scaled_alpha_is_bit_identical_at_f64() {
        let (elements, _) = elements();
        for i in 0..GRID {
            let (u, _) = unit(i);
            // Negative CN values exercise the `max(0)` clamp branch too.
            let cn = -0.5 + 13.0 * u;
            let element = elements[i % elements.len()];
            let new = super::repulsion_scaled_alpha(element, cn);
            let old = repulsion_scaled_alpha(element, cn);
            assert_bits("alpha", i, new.alpha, old.alpha);
            assert_bits("dalpha_dcn", i, new.dalpha_dcn, old.dalpha_dcn);
        }
    }

    #[test]
    fn repulsion_scaled_zeff_is_bit_identical_at_f64() {
        let (elements, _) = elements();
        for i in 0..GRID {
            let (u, _) = unit(i);
            let q = -1.5 + 3.0 * u;
            let element = elements[i % elements.len()];
            let new = super::repulsion_scaled_zeff(element, q);
            let old = repulsion_scaled_zeff(element, q);
            assert_bits("zeff", i, new.zeff, old.zeff);
            assert_bits("dzeff_dq", i, new.dzeff_dq, old.dzeff_dq);
        }
    }

    #[test]
    fn alpha_pair_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v) = unit(i);
            let alpha_i = 0.05 + 3.0 * u;
            // Every 250th point hits the `|α_i + α_j| < 1e-14` guard.
            let alpha_j = if i % 250 == 0 {
                -alpha_i
            } else {
                0.05 + 3.0 * v
            };
            assert_bits(
                "alpha_pair",
                i,
                super::alpha_pair(alpha_i, alpha_j),
                alpha_pair(alpha_i, alpha_j),
            );
        }
    }

    #[test]
    fn pair_kernel_value_is_bit_identical_at_f64() {
        let (elements, pair) = elements();
        let fallback = RepulsionPair::default();
        for i in 0..GRID {
            let (u, v) = unit(i);
            let r = 0.2 + 14.0 * u;
            let alpha_i = 0.3 + 2.5 * v;
            let alpha_j = 0.3 + 2.5 * (v * 7.0).fract();
            let element_i = elements[i % elements.len()];
            let element_j = elements[(i / 7) % elements.len()];
            let p = if i % 3 == 0 { &fallback } else { &pair };
            let aij = super::alpha_pair(alpha_i, alpha_j);
            let new = super::pair_kernel_value(r, aij, element_i, element_j, p);
            assert_bits(
                "pair_kernel_value vs legacy terms",
                i,
                new,
                pair_kernel_value(r, aij, element_i, element_j, p),
            );
            assert_bits(
                "pair_kernel_value vs live pair_kernel_derivatives().kernel",
                i,
                new,
                pair_kernel_derivatives(r, alpha_i, alpha_j, element_i, element_j, p).kernel,
            );
        }
    }
}
