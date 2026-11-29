// This file is part of gxtb-rs.
//! HYBRID WANNIER CHARGE CENTRES and their flow (Wannier charge centres).
//!
//! # What this computes
//!
//! Fix a LOOP axis `a` and a FLOW axis `b` of the reciprocal lattice. At each
//! `k_b` the Wilson loop of the occupied manifold along `a`,
//!
//! ```text
//!   W(k_b) = M^{(0,1)} M^{(1,2)} … M^{(n−1,0)},
//!   M^{(i,j)}_{mn} = ⟨u_m(k_i)| S(k_i, k_j) |u_n(k_j)⟩
//! ```
//!
//! is a unitary on the occupied subspace whose eigenvalues `e^{−2πi x̄_p}`
//! give the HYBRID WANNIER CHARGE CENTRES `x̄_p(k_b) ∈ [0, 1)` — the positions,
//! along `a` and in units of the lattice vector, of the Wannier functions of a
//! manifold that stays Bloch-like along `b`.
//!
//! Their FLOW in `k_b` is the object: the total winding of `Σ_p x̄_p` across
//! the Brillouin zone is the CHERN NUMBER of the manifold in the `(a, b)`
//! plane. That is a completely different algorithm from the
//! Fukui–Hatsugai–Suzuki plaquette sum in [`super::hall`] — a winding of a
//! one-dimensional flow against a lattice field-strength sum — and the two
//! agreeing on the integer is the strongest gate available here.
//!
//! # Reusing the manifold rather than mirroring it
//!
//! Everything here takes [`super::hall::OccupiedManifold`], so the crystal
//! ([`super::hall::CrystalManifold`]), the magnetic supercell
//! (`magnetic::commensurate::MagneticManifold`) and any synthetic model reach
//! it with no new bridge, and both routes to the Chern number read the SAME
//! link overlaps. The plaquette algebra is not touched.
//!
//! # Numerics
//!
//! The finite-mesh Wilson loop is NOT exactly unitary — each link carries an
//! `O(Δk²)` deficit. It is made unitary by its POLAR factor
//! `U = W (W†W)^{−1/2}`, built from the Hermitian eigendecomposition of
//! `W†W`, and the discarded piece `‖W†W − I‖` is REPORTED
//! ([`WannierChargeCentres::worst_unitarity_defect`]) rather than assumed
//! small.
//!
//! The eigenphases of a unitary `U` are taken without a general
//! (non-Hermitian) eigensolver, which this crate does not carry: `A = U + U†`
//! and `B = i(U† − U)` are Hermitian and COMMUTE, being functions of `U`, so
//! Diagonalizing `A` groups nearly equal cosines, including conjugate
//! phases. The restriction of `B` resolves phases close to the real axis.
//! Near the imaginary axis, `B + 2A` separates both conjugate branches and
//! nearby phases on the same branch. The final angle uses the individual
//! sine and cosine of each resolved state.
//!
//! See Soluyanov and Vanderbilt, Phys. Rev. B **83**, 235401 (2011),
//! <https://doi.org/10.1103/PhysRevB.83.235401>.

use std::f64::consts::PI;

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};

use super::hall::OccupiedManifold;

/// Cosine cluster width in `A = U + U†`. Phases within a cluster are
/// resolved with a second Hermitian operator.
pub const EIGENPHASE_DEGENERACY_FLOOR: f64 = 1.0e-9;

/// Below this squared singular value the Wilson loop cannot be polar-decomposed and
/// the manifold is not followable around the loop.
pub const WILSON_SINGULARITY_FLOOR: f64 = 1.0e-10;

/// The hybrid Wannier charge centres of one manifold, and their flow.
#[derive(Clone, Debug)]
pub struct WannierChargeCentres {
    /// The reciprocal axis the Wilson loop runs along.
    pub loop_axis: usize,
    /// The reciprocal axis the flow is parameterized by.
    pub flow_axis: usize,
    /// Fixed fractional coordinate on the third axis.
    pub offset: f64,
    /// Divisions of the Wilson loop.
    pub loop_divisions: usize,
    /// Flow points across the Brillouin zone.
    pub flow_divisions: usize,
    /// Bands in the manifold.
    pub bands: usize,
    /// `centres[j][p] ∈ [0, 1)` — the `p`-th centre at flow point `j`,
    /// ASCENDING within each flow point.
    pub centres: Vec<Vec<f64>>,
    /// `Σ_p x̄_p(k_b) mod 1` at each flow point, from `−arg det W / 2π`.
    pub total_phase: Vec<f64>,
    /// The Chern number: the forward winding of [`Self::total_phase`],
    /// rounded. Same sign convention as [`super::hall::chern_number`], which
    /// lattice Stokes makes an identity rather than a choice — see
    /// [`wannier_charge_centres`].
    pub chern_winding: i64,
    /// That winding BEFORE rounding. Unlike the plaquette sum this
    /// construction is not exact on a finite mesh, so how close it came is
    /// worth seeing.
    pub total_phase_winding: f64,
    /// The largest single branch-corrected step of the total phase, in units
    /// of the polarization quantum. Above `1/2` the flow mesh cannot resolve
    /// the winding and the integer is NOT trustworthy; the report warns.
    pub worst_phase_step: f64,
    /// `max ‖W†W − I‖_max` over the flow: how far the finite-mesh Wilson loop
    /// is from unitary. MEASURED, never assumed.
    pub worst_unitarity_defect: f64,
    /// `max |Σ_p x̄_p − arg det W/2π|` reduced to `(−1/2, 1/2]` — the identity
    /// that the eigenphase sum IS the determinant phase, measured.
    pub worst_sum_defect: f64,
    pub warnings: Vec<String>,
}

impl WannierChargeCentres {
    /// The spread of the centres at one flow point, `max − min`.
    ///
    /// A FLAT flow (spread constant, no winding) is the signature of a
    /// trivial manifold; a winding one is not.
    #[must_use]
    pub fn spread(&self, flow_index: usize) -> Option<f64> {
        let row = self.centres.get(flow_index)?;
        let low = row.iter().copied().fold(f64::INFINITY, f64::min);
        let high = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(high - low)
    }
}

/// `C = A · B` for complex matrices.
fn matmul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    let inner = a.ncols();
    let m = b.ncols();
    let mut out = Mat::<c64>::zeros(n, m);
    for row in 0..n {
        for col in 0..m {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..inner {
                acc += a[(row, t)] * b[(t, col)];
            }
            out[(row, col)] = acc;
        }
    }
    out
}

/// `Aᴴ`.
fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(a.ncols(), a.nrows());
    for row in 0..a.nrows() {
        for col in 0..a.ncols() {
            out[(col, row)] = a[(row, col)].conj();
        }
    }
    out
}

/// Ascending Hermitian eigenpairs through the production solver with an
/// identity metric.
fn hermitian_eigen(m: &Mat<c64>) -> Result<(Vec<f64>, Mat<c64>)> {
    let n = m.nrows();
    let mut identity = Mat::<c64>::zeros(n, n);
    for index in 0..n {
        identity[(index, index)] = c64::new(1.0, 0.0);
    }
    let eigen = crate::periodic::complex::generalized_hermitian_eigen(m, &identity)?;
    Ok((eigen.values, eigen.vectors))
}

/// `det` of a small complex matrix by Gaussian elimination with partial
/// pivoting.
fn determinant(mut a: Mat<c64>) -> c64 {
    let n = a.nrows();
    let mut value = c64::new(1.0, 0.0);
    for column in 0..n {
        let mut pivot = column;
        let mut best = a[(column, column)].norm();
        for row in (column + 1)..n {
            let size = a[(row, column)].norm();
            if size > best {
                best = size;
                pivot = row;
            }
        }
        if best == 0.0 {
            return c64::new(0.0, 0.0);
        }
        if pivot != column {
            for col in 0..n {
                let swap = a[(column, col)];
                a[(column, col)] = a[(pivot, col)];
                a[(pivot, col)] = swap;
            }
            value = -value;
        }
        value *= a[(column, column)];
        let inverse = c64::new(1.0, 0.0) / a[(column, column)];
        for row in (column + 1)..n {
            let factor = a[(row, column)] * inverse;
            if factor == c64::new(0.0, 0.0) {
                continue;
            }
            for col in column..n {
                let term = factor * a[(column, col)];
                a[(row, col)] -= term;
            }
        }
    }
    value
}

/// The POLAR unitary factor `U = W (WᴴW)^{−1/2}`, and `‖WᴴW − I‖_max`.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when `WᴴW` has an eigenvalue below
/// [`WILSON_SINGULARITY_FLOOR`] — the occupied manifold cannot be followed
/// around the loop at all, and a floored inverse square root would return a
/// plausible wrong set of centres.
fn polar_unitary(w: &Mat<c64>) -> Result<(Mat<c64>, f64)> {
    let n = w.nrows();
    let gram = matmul(&adjoint(w), w);
    let mut defect = 0.0f64;
    for row in 0..n {
        for col in 0..n {
            let reference = if row == col {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            };
            defect = defect.max((gram[(row, col)] - reference).norm());
        }
    }
    let (values, vectors) = hermitian_eigen(&gram)?;
    let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
    if !(smallest > WILSON_SINGULARITY_FLOOR) {
        return Err(GxtbError::InvalidInput(format!(
            "Wannier charge centres: the Wilson loop's smallest singular value squared is \
             {smallest:.3e} (floor {WILSON_SINGULARITY_FLOOR:.1e}); the occupied manifold \
             cannot be followed around the loop. Refine the loop mesh, or check that the \
             manifold is gapped from the rest of the spectrum at every point of it"
        )));
    }
    // `(WᴴW)^{−1/2} = V diag(λ^{−1/2}) Vᴴ`.
    let mut inverse_root = Mat::<c64>::zeros(n, n);
    for index in 0..n {
        let scale = 1.0 / values[index].sqrt();
        for row in 0..n {
            for col in 0..n {
                inverse_root[(row, col)] +=
                    vectors[(row, index)] * vectors[(col, index)].conj() * scale;
            }
        }
    }
    Ok((matmul(w, &inverse_root), defect))
}

/// The eigenphases of a UNITARY matrix, as fractions of `2π` in `[0, 1)`,
/// ascending.
///
/// See the module docs for why this is a two-stage Hermitian construction and
/// not a single `atan2`.
fn unitary_eigenphases(u: &Mat<c64>) -> Result<Vec<f64>> {
    let n = u.nrows();
    let adjoint_u = adjoint(u);
    let mut cosine = Mat::<c64>::zeros(n, n);
    let mut sine = Mat::<c64>::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            cosine[(row, col)] = u[(row, col)] + adjoint_u[(row, col)];
            sine[(row, col)] = (adjoint_u[(row, col)] - u[(row, col)]) * c64::new(0.0, 1.0);
        }
    }
    let (values, vectors) = hermitian_eigen(&cosine)?;
    let sine_in_cosine_basis = matmul(&adjoint(&vectors), &matmul(&sine, &vectors));
    let mut phases = Vec::with_capacity(n);
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && values[end] - values[start] <= EIGENPHASE_DEGENERACY_FLOOR {
            end += 1;
        }
        let members = end - start;
        let (tilt, projected) = if members == 1 {
            (0.0, None)
        } else {
            // The derivative of sin(theta) resolves both branches for
            // |cos(theta)| >= 1/2. Else sin(theta) + 2 cos(theta) has
            // nonzero slope on both branches and keeps them separated.
            let tilt = if values[start].abs() >= 1.0 { 0.0 } else { 2.0 };
            let mut block = Mat::from_fn(members, members, |i, j| {
                sine_in_cosine_basis[(start + i, start + j)]
            });
            for i in 0..members {
                block[(i, i)].re += tilt * values[start + i];
            }
            (tilt, Some(hermitian_eigen(&block)?))
        };
        for mode in 0..members {
            let (cosine_value, sine_value) = match &projected {
                None => (values[start], sine_in_cosine_basis[(start, start)].re),
                Some((shifted_sines, rotation)) => {
                    let cosine_value = (0..members).map(|i| {
                        values[start + i] * rotation[(i, mode)].norm_sqr()
                    }).sum::<f64>();
                    (cosine_value, (-tilt).mul_add(cosine_value, shifted_sines[mode]))
                }
            };
            // `x̄ = −θ/2π`, NOT `+θ/2π`: see `wannier_charge_centres`. A
            // Wannier centre is a POSITION, and the link product runs the
            // other way round the Berry phase.
            let angle = sine_value.atan2(cosine_value);
            let mut fraction = -angle / (2.0 * PI);
            if fraction < 0.0 {
                fraction += 1.0;
            }
            if fraction >= 1.0 {
                fraction -= 1.0;
            }
            phases.push(fraction);
        }
        start = end;
    }
    phases.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(phases)
}

/// Reduce a phase difference to `(−1/2, 1/2]`.
fn branch(delta: f64) -> f64 {
    let mut out = delta - delta.round();
    if out <= -0.5 {
        out += 1.0;
    }
    out
}

/// The hybrid Wannier charge centres of an occupied manifold and their flow
/// (Wannier charge centres).
///
/// `loop_axis` and `flow_axis` are DISTINCT reciprocal axes; `offset` fixes
/// the third. `loop_divisions` discretizes the Wilson loop and
/// `flow_divisions` the flow across the zone.
///
/// # Two signs, both derived
///
/// **The centre is `x̄ = −arg det W / 2π`, not `+`.** For one band the link
/// is `M ≈ 1 + b·⟨u|∂_k u⟩ = 1 − i b·A` with the Berry connection
/// `A = i⟨u|∂_k u⟩`, so the loop product is `Π M ≈ e^{−iγ}` with
/// `γ = ∮A·dk`, and the centre — which IS `γ/2π` in lattice units — is minus
/// the argument of the product.
///
/// This looks opposite to `super::berry`, whose string phase enters the
/// polarization as `P^el = +(f/V)(φ/2π)a` with `φ = arg det Π M`. The two are
/// consistent, and the difference is the ELECTRON'S CHARGE: a polarization is
/// `P^el = (−e/V) Σ f x̄`, so with `e = 1` and `x̄ = −φ/2π` it is exactly
/// `+(f/V)(φ/2π)a`. A Wannier centre is a POSITION and a polarization is a
/// charge-weighted position; they differ by that minus and nothing else.
/// (This was caught by the bond-midpoint gate, which measured the centre of
/// an H₂ σ bond at `−x_bond` before the sign was corrected.)
///
/// **The Chern number is then the PLAIN forward winding** of `Σ_p x̄_p`, with
/// no further sign — which is the textbook statement, and it is what makes
/// the two routes agree. Lattice Stokes is why: the Fukui–Hatsugai–Suzuki
/// plaquette phase is
/// `F(i,j) = arg[U_a(i,j) U_b(i+1,j) U_a(i,j+1)^{-1} U_b(i,j)^{-1}]`, and
/// summing over a whole row of `i` at fixed `j` telescopes the `U_b` terms to
/// zero and leaves `φ_a(j) − φ_a(j+1)` — the BACKWARD difference of the
/// argument, i.e. the FORWARD difference of `−φ_a/2π = Σ_p x̄_p`. So
///
/// ```text
///   C_plaquette = (1/2π) Σ_{i,j} F = Σ_j [x̄(j+1) − x̄(j)]
/// ```
///
/// exactly. `total_phase_winding` reports that sum before rounding, so how
/// close it came to an integer stays visible — unlike the plaquette sum, this
/// construction is NOT exact on a finite mesh.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for axes that are equal or out of range, fewer
/// than two loop divisions or three flow divisions, a non-finite offset, or a
/// Wilson loop that cannot be polar-decomposed; anything the manifold raises.
pub fn wannier_charge_centres(
    manifold: &dyn OccupiedManifold,
    loop_axis: usize,
    flow_axis: usize,
    offset: f64,
    loop_divisions: usize,
    flow_divisions: usize,
) -> Result<WannierChargeCentres> {
    if loop_axis >= 3 || flow_axis >= 3 || loop_axis == flow_axis {
        return Err(GxtbError::InvalidInput(format!(
            "Wannier charge centres: the loop and flow axes must be two DISTINCT reciprocal \
             axes in 0..3, got ({loop_axis}, {flow_axis})"
        )));
    }
    if loop_divisions < 2 {
        return Err(GxtbError::InvalidInput(format!(
            "Wannier charge centres: the Wilson loop needs at least 2 divisions, got \
             {loop_divisions}; one point is not a loop"
        )));
    }
    if flow_divisions < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "Wannier charge centres: the flow needs at least 3 points, got {flow_divisions}; \
             two cannot resolve a winding"
        )));
    }
    if !offset.is_finite() {
        return Err(GxtbError::InvalidInput(
            "Wannier charge centres: the transverse offset must be finite".to_string(),
        ));
    }
    let third = 3 - loop_axis - flow_axis;
    let bands = manifold.occupied_bands();
    let reciprocal = manifold.reciprocal();
    let mut step = [0.0f64; 3];
    for component in 0..3 {
        step[component] = reciprocal[loop_axis][component] / loop_divisions as f64;
    }

    let mut centres = Vec::with_capacity(flow_divisions);
    let mut total_phase = Vec::with_capacity(flow_divisions);
    let mut worst_unitarity_defect = 0.0f64;
    let mut worst_sum_defect = 0.0f64;
    for flow in 0..flow_divisions {
        let point = |index: usize| -> [f64; 3] {
            let mut out = [0.0f64; 3];
            out[loop_axis] = index as f64 / loop_divisions as f64;
            out[flow_axis] = flow as f64 / flow_divisions as f64;
            out[third] = offset;
            out
        };
        // The CELL gauge makes the wrap-around link need no closing phase,
        // the same argument `berry::berry_string_phase` makes for a string.
        let mut coefficients = Vec::with_capacity(loop_divisions);
        for index in 0..loop_divisions {
            coefficients.push(manifold.occupied(point(index))?);
        }
        let mut wilson = Mat::<c64>::zeros(bands, bands);
        for index in 0..bands {
            wilson[(index, index)] = c64::new(1.0, 0.0);
        }
        for index in 0..loop_divisions {
            let left = &coefficients[index];
            let right = &coefficients[(index + 1) % loop_divisions];
            let metric = manifold.link(manifold.cartesian_k(point(index)), step)?;
            let nao = left.nrows();
            let mut overlap = Mat::<c64>::zeros(bands, bands);
            for m in 0..bands {
                for n in 0..bands {
                    let mut acc = c64::new(0.0, 0.0);
                    for mu in 0..nao {
                        let mut inner = c64::new(0.0, 0.0);
                        for nu in 0..nao {
                            inner += metric[(mu, nu)] * right[(nu, n)];
                        }
                        acc += left[(mu, m)].conj() * inner;
                    }
                    overlap[(m, n)] = acc;
                }
            }
            wilson = matmul(&wilson, &overlap);
        }
        // `Σ_p x̄_p mod 1`, with the same POSITION sign as the individual
        // centres.
        let phase_of_determinant = {
            let value = determinant(wilson.clone());
            let mut fraction = -value.im.atan2(value.re) / (2.0 * PI);
            if fraction < 0.0 {
                fraction += 1.0;
            }
            if fraction >= 1.0 {
                fraction -= 1.0;
            }
            fraction
        };
        let (unitary, defect) = polar_unitary(&wilson)?;
        worst_unitarity_defect = worst_unitarity_defect.max(defect);
        let phases = unitary_eigenphases(&unitary)?;
        let sum: f64 = phases.iter().sum();
        worst_sum_defect = worst_sum_defect.max(branch(sum - phase_of_determinant).abs());
        centres.push(phases);
        total_phase.push(phase_of_determinant);
    }

    // The Chern number is the winding of the total phase around the flow
    // loop, each step taken on its own branch.
    let mut winding = 0.0f64;
    let mut worst_phase_step = 0.0f64;
    for flow in 0..flow_divisions {
        let delta =
            resolved_phase_step(total_phase[(flow + 1) % flow_divisions] - total_phase[flow])?;
        worst_phase_step = worst_phase_step.max(delta.abs());
        winding += delta;
    }
    let chern_winding = winding.round() as i64;

    let mut warnings = Vec::new();
    if worst_phase_step > 0.4 {
        warnings.push(format!(
            "WARNING [wcc] the largest branch-corrected step of the total phase is \
             {worst_phase_step:.3} of a quantum on a {flow_divisions}-point flow. The \
             winding is only recoverable while every step stays inside (-1/2, 1/2]; past \
             that it lands on a DIFFERENT integer with no other symptom. Refine the flow \
             and check that the integer does not move"
        ));
    }
    if worst_unitarity_defect > 0.5 {
        warnings.push(format!(
            "WARNING [wcc] the Wilson loop is {worst_unitarity_defect:.3e} away from \
             unitary on a {loop_divisions}-division loop: the polar factor is being taken \
             of something that barely follows the manifold"
        ));
    }
    if (winding - winding.round()).abs() > 1.0e-6 {
        warnings.push(format!(
            "WARNING [wcc] the total winding is {winding:.9}, which is not an integer to \
             1e-6. Unlike the Fukui-Hatsugai-Suzuki plaquette sum, this construction is NOT \
             exact on a finite mesh -- it is a discrete winding, and a value this far off \
             means the flow is under-resolved"
        ));
    }

    Ok(WannierChargeCentres {
        loop_axis,
        flow_axis,
        offset,
        loop_divisions,
        flow_divisions,
        bands,
        centres,
        total_phase,
        chern_winding,
        total_phase_winding: winding,
        worst_phase_step,
        worst_unitarity_defect,
        worst_sum_defect,
        warnings,
    })
}

/// A half-quantum phase difference has no numerically determined winding
/// direction. Choosing one branch at roundoff can change the integer.
fn resolved_phase_step(difference: f64) -> Result<f64> {
    let step = branch(difference);
    if !step.is_finite() || 0.5 - step.abs() <= 1024.0 * f64::EPSILON {
        return Err(GxtbError::InvalidInput(format!(
            "Wannier flow has an unresolved half-quantum phase step ({step:.16e}); \
             its winding direction is ambiguous. Refine the flow and loop meshes \
             and check the interpolated occupied/virtual gap"
        )));
    }
    Ok(step)
}

#[cfg(test)]
mod phase_resolution_tests {
    use super::*;
    #[test]
    fn half_quantum_and_roundoff_neighbours_are_not_assigned_a_direction() {
        for x in [
            -0.5,
            0.5,
            0.5 - 64.0 * f64::EPSILON,
            0.5 + 64.0 * f64::EPSILON,
        ] {
            assert!(resolved_phase_step(x).is_err());
        }
    }
    #[test]
    fn resolved_winding_preserves_both_topological_orientations() {
        for sign in [-1.0, 1.0] {
            let mut winding = 0.0;
            for _ in 0..8 {
                winding += resolved_phase_step(sign / 8.0).unwrap();
            }
            assert_eq!(winding, sign);
        }
    }
}
