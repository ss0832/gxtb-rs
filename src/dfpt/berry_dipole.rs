// This file is part of gxtb-rs.
//! The Berry curvature dipole (the Berry curvature dipole): the intrinsic,
//! time-reversal-even second-order Hall coefficient of a crystal.
//!
//! # The object
//!
//! ```text
//!   D_ab = Σ_n ∫ d³k/(2π)³  f_0(ε_nk) ∂_{k_a} Ω^n_b(k)
//!        = −Σ_n ∫ d³k/(2π)³ (∂f_0/∂ε)(ε_nk) v^a_nk Ω^n_b(k),   v = ∂ε/∂k, ħ = 1
//! ```
//!
//! (Sodemann & Fu, PRL 115, 216806 (2015)). The second line is the first
//! after one integration by parts over the periodic zone, and it is the one
//! assembled here. `D` is a PSEUDOTENSOR (the curvature is a pseudovector)
//! that is dimensionless in three dimensions. It is EVEN
//! under time reversal (`f` even, `v` odd, `Ω` odd) and ODD under inversion,
//! so a centrosymmetric crystal has `D ≡ 0` and a non-centrosymmetric one
//! carries it without any magnetism. A mirror plane removes the pseudoscalar
//! `Tr D`, and in the polar groups `C_nv` (`n ≥ 3`) the only survivor is the
//! antisymmetric pair `D_xy = −D_yx` dual to the polar axis — the two
//! selection rules the gates use.
//!
//! It is a FERMI-SURFACE quantity: a gapped crystal has `D = 0` at `T → 0`
//! (the Fermi-sea form is the integral of a total derivative over the
//! torus), so the observable needs a metal or a doped insulator, and the
//! driver takes a temperature and a carrier count exactly as the Boltzmann
//! transport does. The second-order Hall current it drives is
//! `j_a = χ_abc E_b E_c` with `χ_abc = −ε_adc (e³τ/(2ħ²(1+iωτ))) D_bd`; that
//! needs a relaxation time no ground-state calculation supplies, so `D` is
//! reported and `χ` is not.
//!
//! # How it is assembled
//!
//! * the GROUP VELOCITY is the exact band-energy gradient
//!   `[Cᴴ(H_α − ε_n S_α)C]_nn` of [`KDerivative`] — no finite difference;
//! * the BERRY CURVATURE of band `n` is a Fukui–Hatsugai–Suzuki plaquette
//!   flux with the SAME `S(k, k+b)` metric and AO-position phases as
//!   [`super::hall::chern_number`] and [`link_overlap`], taken through the
//!   isolated eigenline for a resolved band. For an exactly degenerate
//!   eigenspace the curvature is the matrix logarithm of its Wilson loop
//!   based at the evaluation point. The velocity and curvature are contracted
//!   by a trace over that eigenspace. Both factors then transform under the
//!   same local unitary. Poorly conditioned links require a finer mesh.
//! * a plaquette flux is the lattice integral of the curvature over the
//!   plaquette, so it is centred on the plaquette, not on the mesh point:
//!   the curvature AT a mesh point is the mean of the four plaquettes around
//!   it in each plane (a centred, second-order estimate), and the three
//!   plane fluxes are solved for the Cartesian vector through
//!   `F_ab = Ω · (b_a × b_b)`;
//! * the FERMI WINDOW `−∂f/∂ε = 1/(4 kT cosh²)` and the chemical potential
//!   (bisected from the carrier count, or supplied) are those of
//!   [`super::boltzmann`], so the two drivers agree on what "the Fermi
//!   surface at this doping" means.
//!
//! The mesh is HALF-SHIFTED by default (`k_i = (n_i + ½)/N_i`): a
//! Γ-centred mesh puts points on the high-symmetry lines where bands are
//! degenerate by symmetry, and the abelian curvature of one band is not
//! defined at an exact degeneracy.
//!
//! # Sign convention
//!
//! `Ω` is defined so that [`super::hall::chern_number`] is `(1/2π) Σ F` over
//! the same plaquette loop `U_a(k) U_b(k+b_a) U_a(k+b_b)⁻¹ U_b(k)⁻¹`: the
//! sign of `D` follows the crate's Chern-number convention, and every gate
//! on it (the inversion zero, the `C_4v` selection rule, rotation
//! covariance, mesh convergence) is blind to that overall sign.

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::{Mat, c64};

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::periodic::complex::generalized_hermitian_eigen;

use super::berry::link_overlap;
use super::boltzmann::{carrier_balanced_mu, cell_volume, fermi, fermi_window};
use super::dk_sternheimer::{BlochImages, KDerivative};

/// Bands whose link overlap `|⟨u_n(k)|S|u_m(k+b)⟩|²` exceeds this on ANY mesh
/// link are put in one group, so that every group's links are closed under
/// the exchange of weight the mesh sees. A quarter of the weight: bands that
/// merely mix a little across a step stay on their own exact abelian links
/// (the group route is second order in the step and its commutator term is
/// not exact; MEASURED on H₂ in a box, a `[σ, σ*]` group at threshold `1e-2`
/// left `6e-6` on a centrosymmetric dipole that the singleton route makes
/// zero), and only bands that actually swap are united.
pub const BERRY_DIPOLE_MIX: f64 = 0.25;

/// Below this smallest singular value of a group's `D × D` link the group
/// leaks into bands outside it faster than the mesh resolves, and a
/// plaquette the Fermi window uses is refused rather than averaged.
pub const BERRY_DIPOLE_LINK_FLOOR: f64 = 0.5;

/// Above this per-band plaquette flux (in units of `π`) the finite-step
/// curvature estimator is unresolved and the calculation is refused. The
/// constant's historical name is retained for source compatibility.
pub const BERRY_DIPOLE_PHASE_WARNING: f64 = 0.5;

/// A Fermi window below this fraction of its peak (`¼`) is treated as zero:
/// the state is not on the Fermi surface and its curvature is not built.
const WINDOW_CUTOFF: f64 = 1.0e-12;

/// One reference channel of the crystal: its Bloch family, the AO centres
/// the link phases need, and how it fills.
pub struct BerryDipoleChannel<'a> {
    /// The channel's matched Bloch interpolant; report drivers use the
    /// orthogonal Hamiltonian with an unfolded Gaussian metric.
    pub images: &'a BlochImages,
    /// Home-cell Cartesian centre of every primitive AO (bohr).
    pub ao_position: &'a [[f64; 3]],
    /// Full occupation of one band: `2` for a restricted reference, `1` for
    /// one spin channel of a collinear open shell.
    pub degeneracy: f64,
    /// Electrons per primitive cell IN THIS CHANNEL.
    pub electrons_per_cell: f64,
}

/// What to evaluate the dipole at.
#[derive(Clone, Copy, Debug)]
pub struct BerryDipoleRequest {
    /// The `k` mesh (divisions along each reciprocal axis, at least 3 each).
    pub mesh: [usize; 3],
    /// Temperature in kelvin (finite, positive: the window has no value at
    /// `kT = 0`).
    pub temperature_kelvin: f64,
    /// `μ` in Eh. `None` solves it from the carrier count.
    pub chemical_potential: Option<f64>,
    /// Electrons ADDED per primitive cell (negative removes them). Ignored
    /// when `chemical_potential` is given, and the result says so.
    pub doping_per_cell: f64,
    /// Half-shift the mesh off Γ (the default the report uses).
    pub shifted: bool,
}

/// The Berry curvature dipole with everything a reader needs to judge it.
#[derive(Clone, Debug)]
pub struct BerryCurvatureDipole {
    /// `D_ab` (dimensionless in 3D): `a` the velocity index, `b` the curvature index.
    pub dipole: [[f64; 3]; 3],
    /// `d_c = ½ Σ_ab ε_abc D_ab`, the polar vector dual to the antisymmetric
    /// part — the only part a `C_nv` crystal keeps, along its polar axis.
    pub antisymmetric_vector: [f64; 3],
    /// `½(D + Dᵀ) − ⅓ Tr D`, the symmetric traceless part (zero in every
    /// non-gyrotropic class).
    pub symmetric_traceless: [[f64; 3]; 3],
    /// `Tr D`, a pseudoscalar: a structural zero under any mirror, and in
    /// a chiral crystal the Fermi-sea identity `∫ f ∇·Ω = 0` makes it vanish
    /// in the converged-mesh limit unless a Berry monopole sits below `μ`.
    pub trace: f64,
    /// The chemical potential used (Eh).
    pub chemical_potential: f64,
    /// Electrons per cell it reproduces.
    pub carriers_per_cell: f64,
    /// `|N(μ) − target|` when `μ` was bisected; `0` when it was supplied.
    pub carrier_residual: f64,
    /// Temperature (K) and `kT` (Eh).
    pub temperature_kelvin: f64,
    pub kt: f64,
    /// The mesh, and whether it was half-shifted.
    pub mesh: [usize; 3],
    pub shifted: bool,
    /// Primitive-cell volume (bohr³).
    pub volume: f64,
    /// `(k, band)` pairs whose Fermi window was non-negligible — the states
    /// whose curvature was built. Zero means nothing is on the Fermi
    /// surface and `D = 0` for that reason, not by symmetry.
    pub active_states: usize,
    /// The band groups the mesh links united, per channel (band indices).
    pub groups: Vec<Vec<Vec<usize>>>,
    /// Worst `1 − σ_min` over the group links the window used.
    pub worst_link_deficit: f64,
    /// Largest `|ω_n|/π` over the plaquette fluxes the window used.
    pub worst_plaquette_phase_over_pi: f64,
    /// Largest imaginary trace of a projector's Hermitian plaquette flux.
    pub worst_flux_imaginary: f64,
    /// Largest imaginary part of a band-energy gradient (a structural zero
    /// for a Hermitian pencil, returned rather than discarded).
    pub worst_velocity_imaginary: f64,
    /// Threshold lines, verbatim.
    pub warnings: Vec<String>,
}

impl BerryCurvatureDipole {
    /// `max |D_ab|`.
    pub fn max_abs(&self) -> f64 {
        self.dipole
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0f64, |acc, value| acc.max(value.abs()))
    }
}

/// `a × b`.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The inverse of a `3 × 3` matrix by cofactors; refuses a singular one.
fn invert_3x3(m: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !(det.abs() > 0.0) || !det.is_finite() {
        return Err(GxtbError::InvalidInput(
            "Berry curvature dipole: the three plaquette planes are degenerate (the \
             reciprocal steps are not independent), so no curvature vector can be solved \
             from their fluxes"
                .to_string(),
        ));
    }
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            // Cofactor of (j, i), transposed.
            let r0 = (j + 1) % 3;
            let r1 = (j + 2) % 3;
            let c0 = (i + 1) % 3;
            let c1 = (i + 2) % 3;
            out[i][j] = (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) / det;
        }
    }
    Ok(out)
}

/// The mesh index of `(i, j, l)` with periodic wrap.
fn index(mesh: [usize; 3], i: i64, j: i64, l: i64) -> usize {
    let wrap = |value: i64, n: usize| -> usize {
        let n = n as i64;
        (((value % n) + n) % n) as usize
    };
    (wrap(i, mesh[0]) * mesh[1] + wrap(j, mesh[1])) * mesh[2] + wrap(l, mesh[2])
}

/// The `(i, j, l)` of a mesh index.
fn triple(mesh: [usize; 3], p: usize) -> [i64; 3] {
    let l = p % mesh[2];
    let j = (p / mesh[2]) % mesh[1];
    let i = p / (mesh[1] * mesh[2]);
    [i as i64, j as i64, l as i64]
}

// ---------------------------------------------------------------------------
// Small dense complex algebra on `D × D` blocks (`D` a handful of bands)
// ---------------------------------------------------------------------------

fn identity(n: usize) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(n, n);
    for i in 0..n {
        out[(i, i)] = c64::new(1.0, 0.0);
    }
    out
}

fn matmul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    let m = b.ncols();
    let k = a.ncols();
    let mut out = Mat::<c64>::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..k {
                acc += a[(i, t)] * b[(t, j)];
            }
            out[(i, j)] = acc;
        }
    }
    out
}

fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(a.ncols(), a.nrows());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out[(j, i)] = a[(i, j)].conj();
        }
    }
    out
}

/// The unitary part `U = M (M†M)^{-1/2}` of a square block and its smallest
/// singular value (the link deficit is `1 − σ_min`).
fn unitary_polar(m: &Mat<c64>) -> Result<(Mat<c64>, f64)> {
    let n = m.nrows();
    let gram = matmul(&adjoint(m), m);
    let eigen = generalized_hermitian_eigen(&gram, &identity(n))?;
    let mut smallest = f64::INFINITY;
    let mut inverse_root = Mat::<c64>::zeros(n, n);
    for (j, &lambda) in eigen.values.iter().enumerate() {
        if !(lambda > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "Berry curvature dipole: a group link has a singular value of {:.3e}; the \
                 group has no unitary part",
                lambda.max(0.0).sqrt()
            )));
        }
        let sigma = lambda.sqrt();
        smallest = smallest.min(sigma);
        for r in 0..n {
            for c in 0..n {
                inverse_root[(r, c)] +=
                    eigen.vectors[(r, j)] * eigen.vectors[(c, j)].conj() / c64::new(sigma, 0.0);
            }
        }
    }
    Ok((matmul(m, &inverse_root), smallest))
}

/// `−i log W` of a unitary `W` as a Hermitian matrix with eigenvalues in
/// `(−π, π]`: `W = exp(iΘ)`. `W` is normal, so its eigenvectors are those of
/// the Hermitian `K = (W − W†)/2i`; a `K`-eigenvalue that is degenerate is
/// split on the Hermitian `H = (W + W†)/2` inside its subspace, and each
/// angle is `atan2(sin, cos)`.
fn loop_log_and_largest_phase(w: &Mat<c64>) -> Result<(Mat<c64>, f64)> {
    let n = w.nrows();
    let w_dag = adjoint(w);
    let mut k = Mat::<c64>::zeros(n, n);
    let mut h = Mat::<c64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let diff = w[(i, j)] - w_dag[(i, j)];
            k[(i, j)] = c64::new(diff.im * 0.5, -diff.re * 0.5);
            h[(i, j)] = (w[(i, j)] + w_dag[(i, j)]) * c64::new(0.5, 0.0);
        }
    }
    let eigen = generalized_hermitian_eigen(&k, &identity(n))?;
    // Eigenvectors of K, refined inside degenerate K-subspaces on H.
    let mut vectors = eigen.vectors.clone();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && (eigen.values[end] - eigen.values[start]).abs() <= 1.0e-9 {
            end += 1;
        }
        if end - start > 1 {
            let d = end - start;
            let mut block = Mat::<c64>::zeros(d, d);
            for a in 0..d {
                for b in 0..d {
                    let mut acc = c64::new(0.0, 0.0);
                    for r in 0..n {
                        for c in 0..n {
                            acc += vectors[(r, start + a)].conj()
                                * h[(r, c)]
                                * vectors[(c, start + b)];
                        }
                    }
                    block[(a, b)] = acc;
                }
            }
            let inner = generalized_hermitian_eigen(&block, &identity(d))?;
            let mut rotated = Mat::<c64>::zeros(n, d);
            for r in 0..n {
                for b in 0..d {
                    let mut acc = c64::new(0.0, 0.0);
                    for a in 0..d {
                        acc += vectors[(r, start + a)] * inner.vectors[(a, b)];
                    }
                    rotated[(r, b)] = acc;
                }
            }
            for r in 0..n {
                for b in 0..d {
                    vectors[(r, start + b)] = rotated[(r, b)];
                }
            }
        }
        start = end;
    }
    let mut theta = Mat::<c64>::zeros(n, n);
    let mut largest_phase = 0.0_f64;
    for j in 0..n {
        let mut sin = c64::new(0.0, 0.0);
        let mut cos = c64::new(0.0, 0.0);
        for r in 0..n {
            for c in 0..n {
                let weight = vectors[(r, j)].conj() * vectors[(c, j)];
                sin += weight * k[(r, c)];
                cos += weight * h[(r, c)];
            }
        }
        let angle = sin.re.atan2(cos.re);
        largest_phase = largest_phase.max(angle.abs());
        if !angle.is_finite() {
            return Err(GxtbError::InvalidInput(
                "Berry curvature dipole: a Wilson-loop phase is not finite".to_string(),
            ));
        }
        for r in 0..n {
            for c in 0..n {
                theta[(r, c)] += vectors[(r, j)] * vectors[(c, j)].conj() * c64::new(angle, 0.0);
            }
        }
    }
    Ok((theta, largest_phase))
}

#[cfg(test)]
fn unitary_log(w: &Mat<c64>) -> Result<Mat<c64>> {
    Ok(loop_log_and_largest_phase(w)?.0)
}

/// The unitary phase or parallel transport between two energy projectors.
fn band_transport(overlap: &Mat<c64>, first: usize, end: usize) -> Result<(Mat<c64>, f64)> {
    let d = end - first;
    if d == 1 {
        let z = overlap[(first, first)];
        let size = z.re.hypot(z.im);
        let phase = if size > 0.0 { z / size } else { c64::new(0.0, 0.0) };
        return Ok((Mat::from_fn(1, 1, |_, _| phase), size));
    }
    unitary_polar(&Mat::from_fn(d, d, |i, j| overlap[(first+i, first+j)]))
}

/// Oriented Wilson flux based at the common starting vertex of a and b.
fn plaquette_flux(a: &Mat<c64>, b_far: &Mat<c64>, a_far: &Mat<c64>, b: &Mat<c64>)
    -> Result<(Mat<c64>, f64)> {
    let w = matmul(&matmul(a, b_far), &adjoint(&matmul(b, a_far)));
    if w.nrows() == 1 {
        let phase = w[(0, 0)].im.atan2(w[(0, 0)].re);
        return Ok((Mat::from_fn(1, 1, |_, _| c64::new(phase, 0.0)), phase.abs()));
    }
    loop_log_and_largest_phase(&w)
}

fn same_eigenvalue(a: f64, b: f64) -> bool {
    (a-b).abs() <= 64.0*f64::EPSILON*a.abs().max(b.abs()).max(1.0)
}

/// Union–find over band indices.
struct Groups {
    parent: Vec<usize>,
}

impl Groups {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, i: usize) -> usize {
        let mut root = i;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cursor = i;
        while self.parent[cursor] != root {
            let next = self.parent[cursor];
            self.parent[cursor] = root;
            cursor = next;
        }
        root
    }
    fn unite(&mut self, i: usize, j: usize) {
        let a = self.find(i);
        let b = self.find(j);
        if a != b {
            self.parent[a.max(b)] = a.min(b);
        }
    }
    fn groups(&mut self) -> Vec<Vec<usize>> {
        let n = self.parent.len();
        let mut by_root: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            let root = self.find(i);
            by_root[root].push(i);
        }
        by_root.into_iter().filter(|g| !g.is_empty()).collect()
    }
}

/// One mesh point of one channel.
struct Point {
    energies: Vec<f64>,
    /// Hermitian velocity matrices in the instantaneous eigenbasis.
    velocity: [Mat<c64>; 3],
    coefficients: Mat<c64>,
}

/// The Berry curvature dipole of a crystal (the Berry curvature dipole).
///
/// # Errors
/// [`GxtbError::InvalidInput`] for an empty channel list, a mesh below `3`
/// along any axis, a non-positive or non-finite temperature, a non-finite
/// doping, a carrier target outside the band manifold, a supplied `μ` that is
/// not finite, degenerate reciprocal steps, or a group link below
/// [`BERRY_DIPOLE_LINK_FLOOR`] on a plaquette the Fermi window uses (named
/// by mesh point and group); anything the `d/dk` construction, the link
/// overlap or the small eigensolves raise.
pub fn berry_curvature_dipole(
    channels: &[BerryDipoleChannel<'_>],
    request: &BerryDipoleRequest,
) -> Result<BerryCurvatureDipole> {
    if channels.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Berry curvature dipole: no reference channel was given".to_string(),
        ));
    }
    if request.mesh.iter().any(|&n| n < 3) {
        return Err(GxtbError::InvalidInput(format!(
            "Berry curvature dipole: the k mesh must have at least 3 divisions along every \
             axis (a plaquette needs a neighbour on each side), got {:?}",
            request.mesh
        )));
    }
    if !(request.temperature_kelvin.is_finite() && request.temperature_kelvin > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "Berry curvature dipole: the temperature must be finite and positive, got {} K. \
             The Fermi window 1/(4 kT cosh^2) has no value at kT = 0; the T -> 0 limit is a \
             ladder of finite temperatures",
            request.temperature_kelvin
        )));
    }
    if !request.doping_per_cell.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Berry curvature dipole: the doping must be finite, got {}",
            request.doping_per_cell
        )));
    }
    for (index, channel) in channels.iter().enumerate() {
        if channel.ao_position.len() != channel.images.nao_primitive {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Berry curvature dipole: AO centres of channel {index}"),
                expected: format!("{} AO positions", channel.images.nao_primitive),
                actual: format!("{}", channel.ao_position.len()),
            });
        }
    }
    let kt = request.temperature_kelvin * crate::scf::KT_PER_KELVIN;
    let mesh = request.mesh;
    let divisions = crate::periodic::kpoints::grid_points(mesh)?;
    let weight = 1.0 / divisions as f64;
    let shift = if request.shifted { 0.5 } else { 0.0 };
    let reciprocal = channels[0].images.reciprocal;
    let volume = cell_volume(reciprocal)?;
    let mut step = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        for component in 0..3 {
            step[axis][component] = reciprocal[axis][component] / mesh[axis] as f64;
        }
    }
    // Plane `c` is spanned by the two other axes, in the cyclic order that
    // makes `F_c = Ω · (b_a × b_b)` a right-handed statement.
    const PLANES: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];
    let mut rows = [[0.0f64; 3]; 3];
    for (c, (a, b)) in PLANES.iter().enumerate() {
        rows[c] = cross(step[*a], step[*b]);
    }
    let flux_to_curvature = invert_3x3(rows)?;
    let fractional = |p: usize| -> [f64; 3] {
        let [i, j, l] = triple(mesh, p);
        [
            (i as f64 + shift) / mesh[0] as f64,
            (j as f64 + shift) / mesh[1] as f64,
            (l as f64 + shift) / mesh[2] as f64,
        ]
    };
    let neighbour = |p: usize, axis: usize, delta: i64| -> usize {
        let mut ijl = triple(mesh, p);
        ijl[axis] += delta;
        index(mesh, ijl[0], ijl[1], ijl[2])
    };

    // ---- the mesh, channel by channel ---------------------------------
    struct ChannelData {
        points: Vec<Point>,
        /// `overlap[axis][p]`: the FULL band overlap `C(p)ᴴ S(k, k+b) C(p+b)`.
        overlap: [Vec<Mat<c64>>; 3],
        groups: Vec<Vec<usize>>,
        degeneracy: f64,
    }
    let mut data: Vec<ChannelData> = Vec::with_capacity(channels.len());
    let mut worst_imaginary = 0.0f64;
    let mut neutral = 0.0_f64;
    for channel in channels {
        neutral += channel.electrons_per_cell;
        let mut points: Vec<Point> = crate::periodic::kpoints::reserve_points(divisions)?;
        for p in 0..divisions {
            let derivative = KDerivative::at(channel.images, fractional(p))?;
            let bands = derivative.bands();
            let velocity = super::effective_mass::band_velocity_matrices(&derivative)?;
            for v in &velocity {
                for i in 0..bands {
                    worst_imaginary = worst_imaginary.max(v[(i,i)].im.abs());
                }
            }
            points.push(Point {
                energies: derivative.energies,
                velocity,
                coefficients: derivative.coefficients,
            });
        }
        let nao = channel.images.nao_primitive;
        let bands = points[0].energies.len();
        let mut overlap: [Vec<Mat<c64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut union = Groups::new(bands);
        for axis in 0..3 {
            let mut axis_overlaps = Vec::with_capacity(divisions);
            for p in 0..divisions {
                let q = neighbour(p, axis, 1);
                let k = channel.images.cartesian_k(fractional(p));
                let metric = link_overlap(channel.images, channel.ao_position, k, step[axis])?;
                let left = &points[p].coefficients;
                let right = &points[q].coefficients;
                // M = Cᴴ(p) S C(q), all bands.
                let mut sc = Mat::<c64>::zeros(nao, bands);
                for mu in 0..nao {
                    for n in 0..bands {
                        let mut acc = c64::new(0.0, 0.0);
                        for nu in 0..nao {
                            acc += metric[(mu, nu)] * right[(nu, n)];
                        }
                        sc[(mu, n)] = acc;
                    }
                }
                let mut m = Mat::<c64>::zeros(bands, bands);
                for a in 0..bands {
                    for b in 0..bands {
                        let mut acc = c64::new(0.0, 0.0);
                        for mu in 0..nao {
                            acc += left[(mu, a)].conj() * sc[(mu, b)];
                        }
                        m[(a, b)] = acc;
                        if a != b {
                            let weight = acc.re * acc.re + acc.im * acc.im;
                            if weight > BERRY_DIPOLE_MIX {
                                union.unite(a, b);
                            }
                        }
                    }
                }
                axis_overlaps.push(m);
            }
            overlap[axis] = axis_overlaps;
        }
        let groups = union.groups();
        data.push(ChannelData {
            points,
            overlap,
            groups,
            degeneracy: channel.degeneracy,
        });
    }

    // ---- the chemical potential -----------------------------------------
    let count = |mu: f64| -> f64 {
        data.iter()
            .map(|channel| {
                channel
                    .points
                    .iter()
                    .map(|point| {
                        point
                            .energies
                            .iter()
                            .map(|&e| fermi((e - mu) / kt))
                            .sum::<f64>()
                    })
                    .sum::<f64>()
                    * channel.degeneracy
                    * weight
            })
            .sum()
    };
    let mut warnings: Vec<String> = Vec::new();
    let (mu, carrier_residual) = match request.chemical_potential {
        Some(value) => {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "Berry curvature dipole: the supplied chemical potential must be finite, \
                     got {value}"
                )));
            }
            if request.doping_per_cell != 0.0 {
                warnings.push(format!(
                    "WARNING [berry-dipole] a doping of {:+.6} electrons per cell was given \
                     TOGETHER with an explicit chemical potential {value:.9} Eh. The chemical \
                     potential wins and the doping is ignored: mu already fixes the carrier \
                     count",
                    request.doping_per_cell
                ));
            }
            (value, 0.0)
        }
        None => {
            let levels: Vec<_> = data
                .iter()
                .flat_map(|channel| {
                    channel.points.iter().flat_map(|point| {
                        point.energies.iter().map(|&energy| (energy, channel.degeneracy))
                    })
                })
                .collect();
            let mesh_count = divisions as f64;
            let (mu, residual) = carrier_balanced_mu(
                &levels,
                neutral * mesh_count,
                request.doping_per_cell * mesh_count,
                kt,
            )?;
            (mu, residual / mesh_count)
        }
    };
    let carriers = count(mu);

    // ---- the Fermi-surface sum --------------------------------------------
    let mut dipole = [[0.0f64; 3]; 3];
    let mut active = 0usize;
    let mut worst_deficit = 0.0f64;
    let mut worst_phase = 0.0f64;
    let mut worst_flux_imaginary = 0.0f64;
    for channel in &data {
        // Positive links are cached. A backward link is the adjoint based at
        // its other endpoint, including the wrap around the reciprocal torus.
        let mut links = HashMap::<(usize,usize,usize,usize),Mat<c64>>::new();
        let mut link = |p: usize, axis: usize, sign: i64, first: usize, end: usize| -> Result<Mat<c64>> {
            let from = if sign > 0 {p} else {neighbour(p,axis,-1)};
            let key = (from,axis,first,end);
            if let std::collections::hash_map::Entry::Vacant(entry) = links.entry(key) {
                for vertex in [from,neighbour(from,axis,1)] {
                    let e = &channel.points[vertex].energies;
                    if (first > 0 && same_eigenvalue(e[first-1],e[first]))
                        || (end < e.len() && same_eigenvalue(e[end-1],e[end])) {
                        return Err(GxtbError::InvalidInput(format!("Berry curvature dipole: the projector for bands {first}..{end} crosses a degeneracy at mesh point {vertex}; shift or refine the mesh")));
                    }
                }
                let (u, strength) = band_transport(&channel.overlap[axis][from],first,end)?;
                if !(strength >= BERRY_DIPOLE_LINK_FLOOR) {
                    return Err(GxtbError::InvalidInput(format!("Berry curvature dipole: bands {first}..{end} cannot be followed on axis {axis} from mesh point {from} (link {strength:.3e}); refine the mesh")));
                }
                worst_deficit=worst_deficit.max(1.0-strength);
                entry.insert(u);
            }
            let u = &links[&key];
            Ok(if sign>0 {u.clone()} else {adjoint(u)})
        };
        for (p,point) in channel.points.iter().enumerate() {
            let mut first = 0;
            while first < point.energies.len() {
                let energy = point.energies[first];
                let mut end = first+1;
                while end < point.energies.len() && same_eigenvalue(energy,point.energies[end]) {
                    end+=1;
                }
                let window = fermi_window((energy-mu)/kt);
                if window > WINDOW_CUTOFF*0.25 {
                    active += end-first;
                    let prefactor=channel.degeneracy*weight*window/(kt*volume);
                    for (c,&(a,b)) in PLANES.iter().enumerate() {
                        for (da,db) in [(1,1),(-1,1),(1,-1),(-1,-1)] {
                            // Every oriented Wilson loop starts in the same frame as V(p).
                            let ua=link(p,a,da,first,end)?;
                            let ub=link(p,b,db,first,end)?;
                            let ub_far=link(neighbour(p,a,da),b,db,first,end)?;
                            let ua_far=link(neighbour(p,b,db),a,da,first,end)?;
                            let (theta,largest)=plaquette_flux(&ua,&ub_far,&ua_far,&ub)?;
                            worst_phase=worst_phase.max(largest/PI);
                            let flux_imaginary: f64 = (0..end-first).map(|i|theta[(i,i)].im).sum();
                            worst_flux_imaginary = worst_flux_imaginary.max(flux_imaginary.abs());
                            for (v_axis,v) in point.velocity.iter().enumerate() {
                                let mut trace=c64::new(0.0,0.0);
                                for i in first..end {
                                    for j in first..end {
                                        trace+=v[(i,j)]*theta[(j-first,i-first)];
                                    }
                                }
                                for axis in 0..3 {
                                    dipole[v_axis][axis] += prefactor*0.25*(da*db) as f64
                                        *trace.re*flux_to_curvature[axis][c];
                                }
                            }
                        }
                    }
                }
                first=end;
            }
        }
    }

    let trace = dipole[0][0] + dipole[1][1] + dipole[2][2];
    let antisymmetric_vector = [
        0.5 * (dipole[1][2] - dipole[2][1]),
        0.5 * (dipole[2][0] - dipole[0][2]),
        0.5 * (dipole[0][1] - dipole[1][0]),
    ];
    let mut symmetric_traceless = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            symmetric_traceless[a][b] = 0.5 * (dipole[a][b] + dipole[b][a]);
        }
        symmetric_traceless[a][a] -= trace / 3.0;
    }
    if active == 0 {
        warnings.push(format!(
            "WARNING [berry-dipole] no (k, band) pair lies inside the Fermi window at mu = \
             {mu:.9} Eh and T = {} K: D = 0 because nothing is on the Fermi surface (a gapped \
             crystal at this filling), NOT by symmetry. Dope it, place mu inside a band, or \
             raise the temperature",
            request.temperature_kelvin
        ));
    }
    if carrier_residual > 1.0e-10 {
        warnings.push(format!(
            "WARNING [berry-dipole] the chemical potential reproduces {carriers:.12} electrons \
             per cell against a target that differs by {carrier_residual:.3e}; the bisection \
             did not close"
        ));
    }
    if worst_phase > BERRY_DIPOLE_PHASE_WARNING {
        return Err(GxtbError::InvalidInput(format!(
            "Berry curvature dipole is unresolved: largest per-band plaquette flux \
             {worst_phase:.6} pi on mesh {mesh:?} exceeds the supported \
             {BERRY_DIPOLE_PHASE_WARNING:.3} pi resolution. The finite-step band-curvature \
             estimator cannot be used at this filling and mesh. Check band crossings, \
             refine the SCF and curvature grids, or choose an isolated Fermi window; \
             no dipole tensor is assigned to this unresolved result"
        )));
    }
    if worst_deficit > 0.3 {
        warnings.push(format!(
            "WARNING [berry-dipole] the worst group-link deficit 1 - sigma_min the window used \
             is {worst_deficit:.3e}: the mesh barely follows a band group across the Fermi \
             surface"
        ));
    }
    if worst_flux_imaginary > 1.0e-8 {
        warnings.push(format!(
            "WARNING [berry-dipole] the abelian flux matrix left an imaginary part of \
             {worst_flux_imaginary:.3e} on its diagonal; it is Hermitian in exact arithmetic, so \
             this is an arithmetic fault"
        ));
    }
    if worst_imaginary > 1.0e-8 {
        warnings.push(format!(
            "WARNING [berry-dipole] a band-energy gradient carried an imaginary part of \
             {worst_imaginary:.3e}; it is a structural zero for a Hermitian pencil, so this is \
             an arithmetic fault"
        ));
    }
    Ok(BerryCurvatureDipole {
        dipole,
        antisymmetric_vector,
        symmetric_traceless,
        trace,
        chemical_potential: mu,
        carriers_per_cell: carriers,
        carrier_residual,
        temperature_kelvin: request.temperature_kelvin,
        kt,
        mesh,
        shifted: request.shifted,
        volume,
        active_states: active,
        groups: data.iter().map(|c| c.groups.clone()).collect(),
        worst_link_deficit: worst_deficit,
        worst_plaquette_phase_over_pi: worst_phase,
        worst_flux_imaginary,
        worst_velocity_imaginary: worst_imaginary,
        warnings,
    })
}

/// The Berry curvature dipole of a crystal from its primitive cell, with
/// the log the surfaces print.
#[derive(Clone, Debug)]
pub struct BerryDipoleReport {
    /// The BvK replication the bands came from.
    pub replication: [usize; 3],
    /// Whether the reference is open shell (both channels summed under ONE
    /// chemical potential).
    pub open_shell: bool,
    /// Electrons per cell the neutral crystal carries, before doping.
    pub electrons_per_cell: f64,
    /// Extra electrons per cell requested.
    pub doping_per_cell: f64,
    /// The dipole and its certificates.
    pub result: BerryCurvatureDipole,
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

/// The Berry curvature dipole from a primitive cell (the Berry curvature dipole): one
/// BvK supercell SCF, the matched orthogonal interpolant per channel, and
/// [`berry_curvature_dipole`] on it.
///
/// # Errors
/// A molecule (no cell), a slab or chain (the `1/V` normalization needs a
/// bulk), a zero replication, and everything [`berry_curvature_dipole`]
/// refuses.
pub fn berry_dipole_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    request: &BerryDipoleRequest,
) -> Result<BerryDipoleReport> {
    use super::field::primitive_ao_positions;
    use super::ground_state::{BlochGroundState, ReferenceChannel};
    use super::report::supercell_state;

    let (supercell, state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the Berry curvature dipole",
    )?;
    let open_shell = state.electronic_state.alpha_density.is_some();
    let mut grounds = Vec::new();
    if open_shell {
        for channel in [ReferenceChannel::Alpha, ReferenceChannel::Beta] {
            grounds.push(BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                replication,
                channel,
            )?);
        }
    } else {
        grounds.push(BlochGroundState::from_supercell_state(
            &state,
            &supercell.molecule,
            replication,
        )?);
    }
    let mut images = Vec::with_capacity(grounds.len());
    let mut positions = Vec::with_capacity(grounds.len());
    for ground in &grounds {
        let ao_position =
            primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
        images.push(BlochImages::of_unaliased_metric(
            ground,
            &ao_position,
            &state,
            &supercell.molecule,
        )?);
        positions.push(ao_position);
    }
    let channels: Vec<BerryDipoleChannel<'_>> = grounds
        .iter()
        .zip(images.iter().zip(positions.iter()))
        .map(|(ground, (family, ao_position))| BerryDipoleChannel {
            images: family,
            ao_position,
            degeneracy: ground.f_max(),
            electrons_per_cell: ground.electrons_per_cell as f64,
        })
        .collect();
    let electrons_per_cell: f64 = channels.iter().map(|c| c.electrons_per_cell).sum();
    let result = berry_curvature_dipole(&channels, request)?;

    let mut log = ReportLog::new();
    log.say(format!(
        "Berry curvature dipole D_ab = sum_n int d^3k/(2pi)^3 f_0 d_a Omega^n_b (the Berry curvature dipole, \
         Fermi-surface form): BvK {replication:?}, mesh {:?}{}, T = {} K (kT {:.6e} Eh), \
         {} reference, {electrons_per_cell} electrons per cell, doping {:+}",
        result.mesh,
        if result.shifted { " (half-shifted)" } else { " (Gamma-centred)" },
        result.temperature_kelvin,
        result.kt,
        if open_shell {
            "OPEN-SHELL (both channels summed under ONE chemical potential)"
        } else {
            "closed-shell"
        },
        request.doping_per_cell
    ));
    log.say(
        "  Berry flux uses isolated-band links or a Wilson loop within an exactly degenerate eigenspace. Four loops based at each mesh point are paired with the velocity by a trace in that frame. The three-dimensional dipole is dimensionless."
            .to_string(),
    );
    log.say(format!(
        "  mu = {:+.9} Eh  N = {:.9}/cell (residual {:.3e})  active (k, band) states {}  band \
         groups {:?}  worst link deficit {:.3e}  worst plaquette flux {:.3e} pi",
        result.chemical_potential,
        result.carriers_per_cell,
        result.carrier_residual,
        result.active_states,
        result.groups,
        result.worst_link_deficit,
        result.worst_plaquette_phase_over_pi
    ));
    let axis = ["x", "y", "z"];
    for a in 0..3 {
        log.say(format!(
            "  D[{}][.] = {:+.9e} {:+.9e} {:+.9e}",
            axis[a], result.dipole[a][0], result.dipole[a][1], result.dipole[a][2]
        ));
    }
    log.say(format!(
        "  antisymmetric (polar) vector d = [{:+.9e}, {:+.9e}, {:+.9e}] (dimensionless), trace {:+.9e}, \
         |symmetric traceless| max {:.3e}",
        result.antisymmetric_vector[0],
        result.antisymmetric_vector[1],
        result.antisymmetric_vector[2],
        result.trace,
        result
            .symmetric_traceless
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0f64, |acc, v| acc.max(v.abs()))
    ));
    for line in &result.warnings {
        log.warn(line.clone());
    }
    Ok(BerryDipoleReport {
        replication,
        open_shell,
        electrons_per_cell,
        doping_per_cell: request.doping_per_cell,
        result,
        messages: log.messages().to_vec(),
        warnings: log.warnings().to_vec(),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn resolved_band_flux_is_invariant_under_independent_vertex_phases() {
        use super::{adjoint, band_transport, c64, identity, matmul, plaquette_flux, Mat};
        let (sn,cs)=0.6_f64.sin_cos();
        let rx=Mat::from_fn(2,2,|i,j| if i==j {c64::new(cs,0.)} else {c64::new(0.,sn)});
        let ry=Mat::from_fn(2,2,|i,j| c64::new(if i==j {cs} else if i==0 {sn} else {-sn},0.));
        for phase in [0.0_f64,0.3,1.7,-2.3] {
            let mut frames=[identity(2),rx.clone(),ry.clone(),matmul(&rx,&ry)];
            for col in 0..2 {
                let phi=if col==0 {phase} else {-phase};
                for row in 0..2 { frames[1][(row,col)] *= c64::new(phi.cos(),phi.sin()); }
            }
            let edge=|i:usize,j:usize,band:usize| {
                let m=matmul(&adjoint(&frames[i]),&frames[j]);
                band_transport(&m,band,band+1).unwrap().0
            };
            let mut signs=[0.0;2];
            for band in 0..2 {
                let (flux,_)=plaquette_flux(&edge(0,1,band),&edge(1,3,band),&edge(2,3,band),&edge(0,2,band)).unwrap();
                signs[band]=flux[(0,0)].re;
                assert!((signs[band].abs()-0.567638759398).abs()<1e-12);
            }
            assert!((signs[0]+signs[1]).abs()<1e-14);
        }
    }

    use super::*;

    #[test]
    fn the_three_by_three_inverse_is_an_inverse() {
        let m = [[2.0, 1.0, 0.5], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]];
        let inverse = invert_3x3(m).expect("regular");
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += m[i][k] * inverse[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-12, "({i}, {j}): {sum}");
            }
        }
        assert!(invert_3x3([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 0.0]]).is_err());
    }

    #[test]
    fn the_mesh_index_wraps_in_every_direction() {
        let mesh = [3, 4, 5];
        for p in 0..60 {
            let [i, j, l] = triple(mesh, p);
            assert_eq!(index(mesh, i, j, l), p);
            assert_eq!(index(mesh, i - 3, j + 4, l - 10), p);
        }
    }

    /// `exp(iΘ)` of a Hermitian `Θ` by its eigen-decomposition.
    fn unitary_exp(theta: &Mat<c64>) -> Mat<c64> {
        let n = theta.nrows();
        let eigen = generalized_hermitian_eigen(theta, &identity(n)).expect("Hermitian");
        let mut out = Mat::<c64>::zeros(n, n);
        for j in 0..n {
            let phase = c64::new(eigen.values[j].cos(), eigen.values[j].sin());
            for r in 0..n {
                for c in 0..n {
                    out[(r, c)] += eigen.vectors[(r, j)] * eigen.vectors[(c, j)].conj() * phase;
                }
            }
        }
        out
    }

    /// The matrix logarithm inverts the matrix exponential on a random
    /// Hermitian generator, including a pair of equal `sin` eigenvalues.
    #[test]
    fn the_unitary_log_inverts_the_exponential() {
        let mut theta = Mat::<c64>::zeros(3, 3);
        let entries = [
            [(0.3, 0.0), (0.1, 0.2), (-0.05, 0.07)],
            [(0.1, -0.2), (-0.4, 0.0), (0.15, -0.1)],
            [(-0.05, -0.07), (0.15, 0.1), (0.8, 0.0)],
        ];
        for r in 0..3 {
            for c in 0..3 {
                theta[(r, c)] = c64::new(entries[r][c].0, entries[r][c].1);
            }
        }
        let w = unitary_exp(&theta);
        let back = unitary_log(&w).expect("log");
        for r in 0..3 {
            for c in 0..3 {
                let gap = (back[(r, c)] - theta[(r, c)]).norm();
                assert!(gap < 1e-12, "({r}, {c}): {gap:.3e}");
            }
        }
        // A pair with sin θ equal (θ and π − θ) is split on the cosine.
        let mut degenerate = Mat::<c64>::zeros(2, 2);
        degenerate[(0, 0)] = c64::new(0.4, 0.0);
        degenerate[(1, 1)] = c64::new(PI - 0.4, 0.0);
        let mixed = {
            // Rotate it so the eigenvectors are not the axes.
            let (s, c) = (0.7f64).sin_cos();
            let mut q = Mat::<c64>::zeros(2, 2);
            q[(0, 0)] = c64::new(c, 0.0);
            q[(0, 1)] = c64::new(-s, 0.0);
            q[(1, 0)] = c64::new(s, 0.0);
            q[(1, 1)] = c64::new(c, 0.0);
            matmul(&matmul(&q, &degenerate), &adjoint(&q))
        };
        let w = unitary_exp(&mixed);
        let back = unitary_log(&w).expect("log");
        for r in 0..2 {
            for c in 0..2 {
                let gap = (back[(r, c)] - mixed[(r, c)]).norm();
                assert!(gap < 1e-10, "degenerate sin ({r}, {c}): {gap:.3e}");
            }
        }
    }

    /// The polar decomposition returns a unitary and the smallest singular
    /// value.
    #[test]
    fn the_polar_decomposition_is_unitary_with_the_right_smallest_singular_value() {
        let mut m = Mat::<c64>::zeros(2, 2);
        m[(0, 0)] = c64::new(0.9, 0.1);
        m[(0, 1)] = c64::new(0.2, 0.0);
        m[(1, 0)] = c64::new(-0.1, 0.3);
        m[(1, 1)] = c64::new(0.6, -0.2);
        let (u, smallest) = unitary_polar(&m).expect("polar");
        let uu = matmul(&adjoint(&u), &u);
        for r in 0..2 {
            for c in 0..2 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((uu[(r, c)] - c64::new(expected, 0.0)).norm() < 1e-12);
            }
        }
        let gram = matmul(&adjoint(&m), &m);
        let eigen = generalized_hermitian_eigen(&gram, &identity(2)).expect("gram");
        let expected = eigen
            .values
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b))
            .sqrt();
        assert!((smallest - expected).abs() < 1e-12);
    }

    /// A group of one band reduces to the scalar plaquette phase.
    #[test]
    fn a_one_band_group_is_the_scalar_plaquette_phase() {
        let mut w = Mat::<c64>::zeros(1, 1);
        w[(0, 0)] = c64::new((0.37f64).cos(), (0.37f64).sin());
        let theta = unitary_log(&w).expect("log");
        assert!((theta[(0, 0)].re - 0.37).abs() < 1e-14);
        assert!(theta[(0, 0)].im.abs() < 1e-14);
    }
}
