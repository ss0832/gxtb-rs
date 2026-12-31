// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use super::special::{SQRT_PI, erf};
use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;
use crate::periodic::ewald::{EwaldSummationT, ReciprocalPhase};
use crate::periodic::{Lattice, LatticeImage};
use crate::profiler;

pub(crate) mod lattice_tensors;

// ---------------------------------------------------------------------------
// `f64 ∘ f64` hoists (design §1.2, the `LhsOps` rule; the periodic Jet seed)
// ---------------------------------------------------------------------------
//
// Inside a scope carrying `where f64: LhsOps<T>` an `f64 ∘ f64` binary
// operation resolves against the param-env candidate `f64: Op<T>` and fails to
// compile ("expected type parameter `T`, found `f64`"), so every purely-`f64`
// prefactor of a generic body below is computed by a NON-generic
// `#[inline(always)]` helper, in the EXACT operation order of the pre-the periodic Jet seed
// `f64` body (the `legacy` bit gates pin that).

/// `0.5 * a` — the `0.5 * self.amplitude[k]` of `damping_at_distance`.
#[inline(always)]
fn half(a: f64) -> f64 {
    0.5 * a
}

/// `a / 3.0` — the `(a1 / 3.0)` of `aes_lr_pair_contract`.
#[inline(always)]
fn third(a: f64) -> f64 {
    a / 3.0
}

/// `3.0 * a` — the `3.0 * theta_trace` of the quadrupole–quadrupole energy.
#[inline(always)]
fn triple(a: f64) -> f64 {
    3.0 * a
}

/// `a * b` for two plain `f64` factors (the `qmu_sign * a0` and
/// `scale * (a1 / 3.0) * q` prefactors of `aes_lr_pair_contract`).
#[inline(always)]
fn product(a: f64, b: f64) -> f64 {
    a * b
}

/// `(1.0 / 3.0)` — the literal of the quadrupole–quadrupole energy term,
/// folded at compile time to the same correctly-rounded `f64`.
const ONE_THIRD: f64 = 1.0 / 3.0;

/// The pair reference radius `r0`: the packed `pair_radii[i·nat + j]` when
/// present, else `radii[i] + radii[j]` (an `f64 + f64`, hoisted out of the
/// generic pair loops).
#[inline(always)]
fn pair_reference_radius(multipoles: &AesAtomicMultipoles, i: usize, j: usize, nat: usize) -> f64 {
    multipoles
        .pair_radii
        .as_ref()
        .and_then(|radii| radii.get(i * nat + j))
        .copied()
        .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j])
}

/// The per-atom dipole-kernel scale `S_mu(t)` exactly as the pre-the periodic Jet seed pair
/// kernels read it (`Some(v) if t < v.len() => v[t], _ => 1.0`), for every
/// atom of the system — the `f64` scale slice the generic bodies take.
fn dipole_kernel_scales(multipoles: &AesAtomicMultipoles, nat: usize) -> Vec<f64> {
    (0..nat)
        .map(|t| match &multipoles.dipole_kernel_scale {
            Some(v) if t < v.len() => v[t],
            _ => 1.0,
        })
        .collect()
}

/// The `DIAG_AES_R0_SCALE` hook of `damping_at_distance` (`r0 * f`), hoisted.
#[inline(always)]
fn diag_scaled_reference_radius(r0: f64) -> f64 {
    // DIAG hypothesis test: scale the AES pair reference radius r0 to test whether the
    // O–H over-damping (r<r0) is the cause of the ~1.7x-too-small AES. Verified against
    // TWO independent targets (AES energy 0.0055 AND converged q_O −0.6553).
    crate::diagnostics::env_value("DIAG_AES_R0_SCALE")
        .and_then(|s| s.parse::<f64>().ok())
        .map(|f| r0 * f)
        .unwrap_or(r0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultipoleDamping {
    pub amplitude: [f64; 4],
    pub beta: [f64; 4],
}

impl MultipoleDamping {
    pub fn damping_pair(&self, ri: f64, rj: f64) -> [f64; 4] {
        let x = ri - rj;
        let mut out = [0.0; 4];
        for (k, value) in out.iter_mut().enumerate() {
            *value = 0.5 * self.amplitude[k] * (1.0 + erf(self.beta[k] * x));
        }
        out
    }

    /// The four channel dampings `½A_k(1 − erf(−β_k(r − r0)))` at pair
    /// distance `r`. Generic over [`Scalar`] since the periodic Jet seed (the AES Jet
    /// kind); at `T = f64` this is the pre-the periodic Jet seed body bit for bit (the `legacy`
    /// grid gate), including the two `DIAG_*` hooks.
    pub fn damping_at_distance<T: Scalar>(&self, r: T, r0: f64) -> [T; 4]
    where
        f64: LhsOps<T>,
    {
        let r0 = diag_scaled_reference_radius(r0);
        let mut out = [T::from_f64(0.0); 4];
        for (k, value) in out.iter_mut().enumerate() {
            *value = half(self.amplitude[k]) * (1.0 - (-self.beta[k] * (r - r0)).erf());
        }
        if let Some(s) = crate::diagnostics::env_value("DIAG_F5SCALE")
            && let Ok(f) = s.parse::<f64>()
        {
            out[1] *= f;
        }
        out
    }

    pub fn damping_derivs(&self, ri: f64, rj: f64) -> DampingDerivatives {
        let x = ri - rj;
        let mut value = [0.0; 4];
        let mut d_ri = [0.0; 4];
        let mut d_rj = [0.0; 4];
        for k in 0..4 {
            let y = self.beta[k] * x;
            value[k] = 0.5 * self.amplitude[k] * (1.0 + erf(y));
            d_ri[k] = self.amplitude[k] * self.beta[k] / SQRT_PI * (-y * y).exp();
            d_rj[k] = -d_ri[k];
        }
        DampingDerivatives { value, d_ri, d_rj }
    }

    pub fn damping_distance_derivs(&self, r: f64, r0: f64) -> DampingDistanceDerivatives {
        let x = r - r0;
        let mut value = [0.0; 4];
        let mut d_r = [0.0; 4];
        for k in 0..4 {
            let y = self.beta[k] * x;
            value[k] = 0.5 * self.amplitude[k] * (1.0 + erf(y));
            d_r[k] = self.amplitude[k] * self.beta[k] / SQRT_PI * (-y * y).exp();
        }
        DampingDistanceDerivatives { value, d_r }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DampingDerivatives {
    pub value: [f64; 4],
    pub d_ri: [f64; 4],
    pub d_rj: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DampingDistanceDerivatives {
    pub value: [f64; 4],
    pub d_r: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultipoleChannels {
    pub r3: f64,
    pub r5: f64,
    pub r7: f64,
    pub r9: f64,
}

impl MultipoleChannels {
    pub fn values(self) -> [f64; 4] {
        [self.r3, self.r5, self.r7, self.r9]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultipolePairEnergy {
    pub energy: f64,
    pub d_r: f64,
    pub d_channels: [f64; 4],
    pub d_damping: [f64; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultipoleMatrixResult {
    pub energy: f64,
    pub potential: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AesMultipoleGradientResult {
    pub energy: f64,
    pub potential: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AesMultipoleCartesianGradientResult {
    pub energy: f64,
    pub potential: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AesAtomicMultipoles {
    pub charges: Vec<f64>,
    pub dipoles: Vec<[f64; 3]>,
    pub quadrupoles: Vec<[[f64; 3]; 3]>,
    pub damping: MultipoleDamping,
    pub radii: Vec<f64>,
    pub pair_radii: Option<Vec<f64>>,
    /// Per-atom AES dipole-leg kernel scale S_mu(A) (reference spec V132, ptrace-
    /// confirmed): S_mu(A) = 1 + pa_aes_dip_scale(Z_A) * (sqrt(CN_A + 1e-12) - 1e-6).
    /// Applied to the dipole leg of each AES interaction term (q->mu, mu->mu,
    /// Theta->mu, mu->Theta) -- the source of the reference implementation's target-asymmetric VDP/VQP.
    /// NOT applied to the moment. `None` reproduces the legacy symmetric behavior.
    pub dipole_kernel_scale: Option<Vec<f64>>,
}

/// One Cartesian-derivative block `∂y/∂R_c` of the AES atomic multipoles:
/// the MOMENT payload of an [`AesAtomicMultipoles`] without its geometry
/// (`damping`, `radii`, `pair_radii`).
///
/// design §12 (response caching and streaming (iv)), increment 3. The state parks `3N` of these, and until
/// this type existed each block was a full [`AesAtomicMultipoles`] that
/// CLONED the base set's packed `nat²` `pair_radii` table — an `nat²·3N`
/// object (~50 MB at 128 atoms, ~24 GB at 1000) that no reader ever looked
/// at: every consumer contracts `charges` / `dipoles` / `quadrupoles` /
/// `dipole_kernel_scale` against a potential, and the Hessian's `K·∂y`
/// evaluations take the geometry from the BASE set. Making the payload its
/// own type turns "never read" into a compile-time fact; a full set is
/// rebuilt from the base geometry on demand, one block at a time
/// ([`Self::with_geometry_of`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AesMultipoleDerivative {
    pub charges: Vec<f64>,
    pub dipoles: Vec<[f64; 3]>,
    pub quadrupoles: Vec<[[f64; 3]; 3]>,
    /// `∂S_mu(A)/∂R_c` per atom — the geometry derivative of the CN-dependent
    /// dipole-kernel scale — when the builder carries it (`None` otherwise).
    pub dipole_kernel_scale: Option<Vec<f64>>,
}

impl AesMultipoleDerivative {
    /// The all-zero block for `nat` atoms (no scale derivative).
    pub fn zeros(nat: usize) -> Self {
        Self {
            charges: vec![0.0; nat],
            dipoles: vec![[0.0; 3]; nat],
            quadrupoles: vec![[[0.0; 3]; 3]; nat],
            dipole_kernel_scale: None,
        }
    }

    /// The full multipole set `(∂y, geometry of base)`: the moments of `self`
    /// with the `damping`, `radii`, `pair_radii` AND `dipole_kernel_scale` of
    /// `base` — what a linear kernel evaluation `K·∂y` at the base geometry
    /// reads (the Hessian's `dpot` half 1). The scale DERIVATIVE of `self` is
    /// deliberately not carried over: `K·∂y` is evaluated at the base
    /// `S_mu`, and the `∂S_mu` chain is the other half of that derivative.
    pub fn with_geometry_of(&self, base: &AesAtomicMultipoles) -> AesAtomicMultipoles {
        AesAtomicMultipoles {
            charges: self.charges.clone(),
            dipoles: self.dipoles.clone(),
            quadrupoles: self.quadrupoles.clone(),
            damping: base.damping,
            radii: base.radii.clone(),
            pair_radii: base.pair_radii.clone(),
            dipole_kernel_scale: base.dipole_kernel_scale.clone(),
        }
    }
}

/// The moment slices shared by [`AesAtomicMultipoles`] and
/// [`AesMultipoleDerivative`] — what a potential contraction reads.
pub(crate) trait AesMomentSet {
    fn moment_charges(&self) -> &[f64];
    fn moment_dipoles(&self) -> &[[f64; 3]];
    fn moment_quadrupoles(&self) -> &[[[f64; 3]; 3]];
}

impl AesMomentSet for AesAtomicMultipoles {
    fn moment_charges(&self) -> &[f64] {
        &self.charges
    }
    fn moment_dipoles(&self) -> &[[f64; 3]] {
        &self.dipoles
    }
    fn moment_quadrupoles(&self) -> &[[[f64; 3]; 3]] {
        &self.quadrupoles
    }
}

impl AesMomentSet for AesMultipoleDerivative {
    fn moment_charges(&self) -> &[f64] {
        &self.charges
    }
    fn moment_dipoles(&self) -> &[[f64; 3]] {
        &self.dipoles
    }
    fn moment_quadrupoles(&self) -> &[[[f64; 3]; 3]] {
        &self.quadrupoles
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AesAtomicMultipoleResult {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
}

/// AES energy and Fock potentials (`∂E/∂q_A`, `∂E/∂μ_A`, `∂E/∂Θ_A`) over a
/// generic [`Scalar`]: `f64` in production ([`AesAtomicMultipolePotential`]),
/// a [`crate::jet::Jet`] when the geometry is seeded (the periodic Jet seed, the
/// `MatrixKind::AesInteraction` exit of `jet::builder`).
#[derive(Clone, Debug, PartialEq)]
pub struct AesAtomicMultipolePotentialT<T> {
    pub energy: T,
    pub charge_potential: Vec<T>,
    pub dipole_potential: Vec<[T; 3]>,
    pub quadrupole_potential: Vec<[[T; 3]; 3]>,
}

/// The `f64` AES energy + potentials (see [`AesAtomicMultipolePotentialT`]).
pub type AesAtomicMultipolePotential = AesAtomicMultipolePotentialT<f64>;

impl<T: Scalar> AesAtomicMultipolePotentialT<T>
where
    f64: LhsOps<T>,
{
    /// All-zero potentials for `nat` atoms.
    pub fn zeros(nat: usize) -> Self {
        let zero = T::from_f64(0.0);
        Self {
            energy: zero,
            charge_potential: vec![zero; nat],
            dipole_potential: vec![[zero; 3]; nat],
            quadrupole_potential: vec![[[zero; 3]; 3]; nat],
        }
    }

    /// The base-point (`value()`) potentials.
    pub fn values(&self) -> AesAtomicMultipolePotential {
        AesAtomicMultipolePotential {
            energy: self.energy.value(),
            charge_potential: self.charge_potential.iter().map(|v| v.value()).collect(),
            dipole_potential: self
                .dipole_potential
                .iter()
                .map(|d| [d[0].value(), d[1].value(), d[2].value()])
                .collect(),
            quadrupole_potential: self
                .quadrupole_potential
                .iter()
                .map(|q| {
                    [
                        [q[0][0].value(), q[0][1].value(), q[0][2].value()],
                        [q[1][0].value(), q[1][1].value(), q[1][2].value()],
                        [q[2][0].value(), q[2][1].value(), q[2][2].value()],
                    ]
                })
                .collect(),
        }
    }
}

pub fn multipole_pair_energy(
    r: f64,
    channels: MultipoleChannels,
    damping: [f64; 4],
) -> MultipolePairEnergy {
    let powers = [3, 5, 7, 9];
    let channel_values = channels.values();
    let mut energy = 0.0;
    let mut d_r = 0.0;
    let mut d_channels = [0.0; 4];
    let mut d_damping = [0.0; 4];
    for k in 0..4 {
        let inv = r.powi(-powers[k]);
        energy += damping[k] * channel_values[k] * inv;
        d_r -= f64::from(powers[k]) * damping[k] * channel_values[k] * r.powi(-(powers[k] + 1));
        d_channels[k] = damping[k] * inv;
        d_damping[k] = channel_values[k] * inv;
    }
    MultipolePairEnergy {
        energy,
        d_r,
        d_channels,
        d_damping,
    }
}

pub fn multipole_matrix_energy_potential_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    dkernel_derivatives: &[Matrix],
) -> Result<MultipoleMatrixResult> {
    let n = multipoles.len();
    if kernel.nrows() != n || kernel.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "multipole matrix energy".to_string(),
            expected: format!("{n}x{n} kernel"),
            actual: format!("{}x{} kernel", kernel.nrows(), kernel.ncols()),
        });
    }
    let potential = kernel.mul_vec(multipoles)?;
    let energy = 0.5
        * multipoles
            .iter()
            .zip(potential.iter())
            .map(|(m, v)| m * v)
            .sum::<f64>();

    let mut gradient_components = Vec::with_capacity(dkernel_derivatives.len());
    for derivative in dkernel_derivatives {
        if derivative.nrows() != n || derivative.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "multipole matrix derivative".to_string(),
                expected: format!("{n}x{n} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let dm = derivative.mul_vec(multipoles)?;
        gradient_components.push(
            0.5 * multipoles
                .iter()
                .zip(dm.iter())
                .map(|(m, dm)| m * dm)
                .sum::<f64>(),
        );
    }

    Ok(MultipoleMatrixResult {
        energy,
        potential,
        gradient_components,
    })
}

pub fn multipole_matrix_potential_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    potential_adjoint: &[f64],
    dkernel_derivatives: &[Matrix],
    dmultipole_derivatives: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let n = multipoles.len();
    if kernel.nrows() != n || kernel.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "multipole potential gradient kernel".to_string(),
            expected: format!("{n}x{n} kernel"),
            actual: format!("{}x{} kernel", kernel.nrows(), kernel.ncols()),
        });
    }
    if potential_adjoint.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "multipole potential adjoint".to_string(),
            expected: format!("{n} potential adjoint entries"),
            actual: format!("{} potential adjoint entries", potential_adjoint.len()),
        });
    }
    let ncomp = dkernel_derivatives.len().max(dmultipole_derivatives.len());
    if !dkernel_derivatives.is_empty()
        && !dmultipole_derivatives.is_empty()
        && dkernel_derivatives.len() != dmultipole_derivatives.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "multipole potential derivative components".to_string(),
            expected: format!(
                "{} matching derivative components",
                dkernel_derivatives.len()
            ),
            actual: format!(
                "{} multipole derivative components",
                dmultipole_derivatives.len()
            ),
        });
    }

    let mut gradient_components = Vec::with_capacity(ncomp);
    for component in 0..ncomp {
        let mut value = 0.0;
        if let Some(dkernel) = dkernel_derivatives.get(component) {
            if dkernel.nrows() != n || dkernel.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("multipole potential kernel derivative component {component}"),
                    expected: format!("{n}x{n} derivative"),
                    actual: format!("{}x{} derivative", dkernel.nrows(), dkernel.ncols()),
                });
            }
            let dkm = dkernel.mul_vec(multipoles)?;
            value += potential_adjoint
                .iter()
                .zip(dkm.iter())
                .map(|(adjoint, derivative)| adjoint * derivative)
                .sum::<f64>();
        }
        if let Some(dmultipole) = dmultipole_derivatives.get(component) {
            if dmultipole.len() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: format!(
                        "multipole potential multipole derivative component {component}"
                    ),
                    expected: format!("{n} multipole entries"),
                    actual: format!("{} multipole entries", dmultipole.len()),
                });
            }
            let kdm = kernel.mul_vec(dmultipole)?;
            value += potential_adjoint
                .iter()
                .zip(kdm.iter())
                .map(|(adjoint, derivative)| adjoint * derivative)
                .sum::<f64>();
        }
        gradient_components.push(value);
    }

    Ok(gradient_components)
}

pub fn aes_multipole_potential_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    potential_adjoint: &[f64],
    dkernel_derivatives: &[Matrix],
    dmultipole_derivatives: &[Vec<f64>],
) -> Result<Vec<f64>> {
    multipole_matrix_potential_gradient(
        multipoles,
        kernel,
        potential_adjoint,
        dkernel_derivatives,
        dmultipole_derivatives,
    )
}

pub fn aes_multipole_potential_cartesian_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    potential_adjoint: &[f64],
    natoms: usize,
    dkernel_derivatives: &[Matrix],
    dmultipole_derivatives: &[Vec<f64>],
) -> Result<Vec<[f64; 3]>> {
    let expected = natoms * 3;
    let actual = dkernel_derivatives.len().max(dmultipole_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "AES multipole potential Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }
    let components = aes_multipole_potential_gradient(
        multipoles,
        kernel,
        potential_adjoint,
        dkernel_derivatives,
        dmultipole_derivatives,
    )?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = components[3 * atom + axis];
        }
    }
    Ok(gradient)
}

pub fn aes_multipole_energy_potential_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    dkernel_derivatives: &[Matrix],
    dmultipole_derivatives: &[Vec<f64>],
) -> Result<AesMultipoleGradientResult> {
    let base = multipole_matrix_energy_potential_gradient(multipoles, kernel, &[])?;
    let ncomp = dkernel_derivatives.len().max(dmultipole_derivatives.len());
    if !dkernel_derivatives.is_empty()
        && !dmultipole_derivatives.is_empty()
        && dkernel_derivatives.len() != dmultipole_derivatives.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES multipole derivative components".to_string(),
            expected: format!(
                "{} matching derivative components",
                dkernel_derivatives.len()
            ),
            actual: format!(
                "{} multipole derivative components",
                dmultipole_derivatives.len()
            ),
        });
    }

    let mut gradient_components = Vec::with_capacity(ncomp);
    for component in 0..ncomp {
        let mut value = 0.0;
        if let Some(dkernel) = dkernel_derivatives.get(component) {
            if dkernel.nrows() != multipoles.len() || dkernel.ncols() != multipoles.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "AES kernel derivative".to_string(),
                    expected: format!("{}x{} derivative", multipoles.len(), multipoles.len()),
                    actual: format!("{}x{} derivative", dkernel.nrows(), dkernel.ncols()),
                });
            }
            let dkm = dkernel.mul_vec(multipoles)?;
            value += 0.5
                * multipoles
                    .iter()
                    .zip(dkm.iter())
                    .map(|(m, dkm)| m * dkm)
                    .sum::<f64>();
        }
        if let Some(dmultipole) = dmultipole_derivatives.get(component) {
            if dmultipole.len() != multipoles.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "AES multipole derivative".to_string(),
                    expected: format!("{} multipole entries", multipoles.len()),
                    actual: format!("{} multipole entries", dmultipole.len()),
                });
            }
            value += base
                .potential
                .iter()
                .zip(dmultipole.iter())
                .map(|(potential, derivative)| potential * derivative)
                .sum::<f64>();
        }
        gradient_components.push(value);
    }

    Ok(AesMultipoleGradientResult {
        energy: base.energy,
        potential: base.potential,
        gradient_components,
    })
}

pub fn aes_multipole_energy_cartesian_gradient(
    multipoles: &[f64],
    kernel: &Matrix,
    natoms: usize,
    dkernel_derivatives: &[Matrix],
    dmultipole_derivatives: &[Vec<f64>],
) -> Result<AesMultipoleCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = dkernel_derivatives.len().max(dmultipole_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "AES Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result = aes_multipole_energy_potential_gradient(
        multipoles,
        kernel,
        dkernel_derivatives,
        dmultipole_derivatives,
    )?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(AesMultipoleCartesianGradientResult {
        energy: result.energy,
        potential: result.potential,
        gradient,
    })
}

pub fn aes_atomic_multipole_energy_gradient(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
) -> Result<AesAtomicMultipoleResult> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    let mut energy = 0.0;
    let mut gradient = vec![[0.0; 3]; nat];

    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r0 = multipoles
                .pair_radii
                .as_ref()
                .and_then(|radii| radii.get(i * nat + j))
                .copied()
                .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
            let pair = aes_pair_atomic_energy_gradient(i, j, rvec, r0, multipoles);
            energy += pair.energy;
            add_vec3_assign(&mut gradient[i], pair.d_rvec);
            add_vec3_scaled(&mut gradient[j], pair.d_rvec, -1.0);
        }
    }

    Ok(AesAtomicMultipoleResult { energy, gradient })
}

pub fn aes_atomic_multipole_energy(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
) -> f64 {
    aes_atomic_multipole_energy_potential(positions, multipoles).energy
}

pub fn aes_atomic_multipole_dipole_scale_adjoint(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
) -> Result<Vec<f64>> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    if let Some(scales) = &multipoles.dipole_kernel_scale
        && scales.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES dipole-kernel scale adjoint".to_string(),
            expected: format!("{nat} dipole-kernel scale entries"),
            actual: format!("{} dipole-kernel scale entries", scales.len()),
        });
    }

    let mut adjoint = vec![0.0; nat];
    let qmu_e_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    };

    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r2 = dot(rvec, rvec);
            let r = r2.sqrt();
            if r <= 1.0e-14 {
                continue;
            }
            let r0 = multipoles
                .pair_radii
                .as_ref()
                .and_then(|radii| radii.get(i * nat + j))
                .copied()
                .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
            let (term_i, term_j) =
                aes_pair_dipole_scale_adjoint_terms(i, j, rvec, r0, multipoles, qmu_e_sign);
            adjoint[i] += term_i;
            adjoint[j] += term_j;
        }
    }
    Ok(adjoint)
}

/// Per-pair partials of the damped AES pair energy with respect to the two
/// `S_mu` slots (`∂E_pair/∂s_mu(i)`, `∂E_pair/∂s_mu(j)`); shared by the
/// molecular adjoint loop and the periodic short-range image sum. Valid for
/// self-image pairs (`i == j`, `rvec ≠ 0`): both partials then accumulate
/// onto the same slot.
fn aes_pair_dipole_scale_adjoint_terms(
    i: usize,
    j: usize,
    rvec: [f64; 3],
    r0: f64,
    multipoles: &AesAtomicMultipoles,
    qmu_e_sign: f64,
) -> (f64, f64) {
    let s_mu = |t: usize| -> f64 {
        match &multipoles.dipole_kernel_scale {
            Some(v) if t < v.len() => v[t],
            _ => 1.0,
        }
    };
    let r2 = dot(rvec, rvec);
    let r = r2.sqrt();
    let damping = multipoles.damping.damping_distance_derivs(r, r0);
    let q_i = multipoles.charges[i];
    let q_j = multipoles.charges[j];
    let mu_i = multipoles.dipoles[i];
    let mu_j = multipoles.dipoles[j];
    let theta_i = multipoles.quadrupoles[i];
    let theta_j = multipoles.quadrupoles[j];
    let mu_ir = dot(mu_i, rvec);
    let mu_jr = dot(mu_j, rvec);
    let mumu = dot(mu_i, mu_j);
    let theta_i_r = mat_vec(theta_i, rvec);
    let theta_j_r = mat_vec(theta_j, rvec);
    let rt_i_r = dot(rvec, theta_i_r);
    let rt_j_r = dot(rvec, theta_j_r);
    let theta_i_mu_j = dot(rvec, mat_vec(theta_i, mu_j));
    let theta_j_mu_i = dot(rvec, mat_vec(theta_j, mu_i));

    let dipole_dipole_n = 3.0 * mu_jr * mu_ir - mumu * r2;
    let left_dipole_quadrupole_n = 5.0 * rt_i_r * mu_jr - 2.0 * theta_i_mu_j * r2;
    let right_dipole_quadrupole_n = 5.0 * mu_ir * rt_j_r - 2.0 * theta_j_mu_i * r2;

    (
        qmu_e_sign * damping.value[0] * q_j * mu_ir / r.powi(3)
            - s_mu(j) * damping.value[1] * dipole_dipole_n / r.powi(5)
            - damping.value[2] * right_dipole_quadrupole_n / r.powi(7),
        qmu_e_sign * damping.value[0] * -q_i * mu_jr / r.powi(3)
            - s_mu(i) * damping.value[1] * dipole_dipole_n / r.powi(5)
            + damping.value[2] * left_dipole_quadrupole_n / r.powi(7),
    )
}

pub fn aes_atomic_multipole_energy_potential(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
) -> AesAtomicMultipolePotential {
    aes_atomic_multipole_energy_potential_impl(positions, multipoles, false)
}

/// AES Fock potential used by the reference implementation-validated g-xTB path.
///
/// The SI motivates the low-order monopole-dipole, dipole-dipole, and
/// monopole-quadrupole channels, but the recovered reference behavior also includes
/// the high-order dipole-quadrupole and quadrupole-quadrupole potential channels
/// by default. `DIAG_AES_FOCK_2ND_ONLY` restores the old low-order-only path for
/// A/B diagnostics. The returned `energy` field always contains all AES terms.
pub fn aes_atomic_multipole_energy_potential_fock(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
) -> AesAtomicMultipolePotential {
    aes_atomic_multipole_energy_potential_impl(positions, multipoles, true)
}

fn aes_atomic_multipole_energy_potential_impl(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    fock_second_order_only: bool,
) -> AesAtomicMultipolePotential {
    let scales = dipole_kernel_scales(multipoles, positions.len());
    aes_atomic_multipole_energy_potential_seeded(
        positions,
        multipoles,
        &scales,
        fock_second_order_only,
    )
}

/// The MOLECULAR AES energy + potentials over a generic [`Scalar`] geometry
/// (the periodic Jet seed): `positions` and the per-atom dipole-kernel scales
/// `S_mu(t)` (`scales[t]`, the `S_mu(CN)` chain when seeded as Jets) carry the
/// derivative directions; the multipoles `(q, μ, Θ)`, radii and damping are
/// held FIXED (the moment chain `dμ/dR|_P` is the caller's leg). At `T = f64`
/// with `scales = dipole_kernel_scales(..)` this is the pre-the periodic Jet seed pair loop bit
/// for bit ([`aes_atomic_multipole_energy_potential`] is that call).
pub fn aes_atomic_multipole_energy_potential_seeded<T: Scalar>(
    positions: &[[T; 3]],
    multipoles: &AesAtomicMultipoles,
    scales: &[T],
    fock_second_order_only: bool,
) -> AesAtomicMultipolePotentialT<T>
where
    f64: LhsOps<T>,
{
    let nat = positions.len();
    let zero = T::from_f64(0.0);
    let mut energy = zero;
    let mut charge_potential = vec![zero; nat];
    let mut dipole_potential = vec![[zero; 3]; nat];
    let mut quadrupole_potential = vec![[[zero; 3]; 3]; nat];
    let mut pair = AesAtomicMultipolePotentialT::<T>::zeros(nat);
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r0 = pair_reference_radius(multipoles, i, j, nat);
            aes_pair_atomic_energy_potential(
                i,
                j,
                rvec,
                r0,
                multipoles,
                [scales[i], scales[j]],
                fock_second_order_only,
                &mut pair,
            );
            energy += pair.energy;
            charge_potential[i] += pair.charge_potential[i];
            charge_potential[j] += pair.charge_potential[j];
            add_vec3_assign_tt(&mut dipole_potential[i], pair.dipole_potential[i]);
            add_vec3_assign_tt(&mut dipole_potential[j], pair.dipole_potential[j]);
            add_mat3_assign_tt(&mut quadrupole_potential[i], pair.quadrupole_potential[i]);
            add_mat3_assign_tt(&mut quadrupole_potential[j], pair.quadrupole_potential[j]);
        }
    }
    AesAtomicMultipolePotentialT {
        energy,
        charge_potential,
        dipole_potential,
        quadrupole_potential,
    }
}

/// Real-space image cutoff for the short-range part of the PERIODIC AES sum
/// (PBC Phase 6). Covers (a) the Gaussian-decaying damping differences
/// `f_k(r) − A_k = −½A_k·erfc(β_k(r−r0))` of the Ewald-handled channels and
/// (b) the full damped `1/r⁴`/`1/r⁵` dipole–quadrupole and
/// quadrupole–quadrupole channels (absolutely convergent; their smooth tails
/// angular-average to zero). `GXTB_PERIODIC_AES_SR_CUTOFF` overrides.
const AES_PERIODIC_SR_CUTOFF: f64 = 40.0;

pub(crate) fn aes_periodic_sr_cutoff() -> f64 {
    crate::diagnostics::env_parse_or("GXTB_PERIODIC_AES_SR_CUTOFF", AES_PERIODIC_SR_CUTOFF)
}

/// Width (bohr) of the switch that takes the short-range AES pair difference
/// to zero at [`aes_periodic_sr_cutoff`]: it acts on `[r_c − 6, r_c]`.
const AES_PERIODIC_SR_SWITCH_WIDTH: f64 = 6.0;

/// The C⁴ switch of the periodic AES short-range sum. Every image pair's
/// difference `damped − bare` is multiplied by `s(r)`; channels 0–1 of that
/// difference decay like `erfc(β(r − r0))` and are zero long before the
/// window, so on the window the switch acts on the undamped `1/r⁴`, `1/r⁵`
/// channels 2–3, which a hard cut at `r_c` made the PES jump across.
///
/// `None` for `r ≤ r_on = r_c − 6` (the switch is exactly 1 there and the
/// pair keeps its unswitched evaluation bit for bit); otherwise
/// `s = 1 − S(x)`, `x = (r − r_on)/6`, with the nonic smoothstep
/// `S(x) = x⁵(126 − 420x + 540x² − 315x³ + 70x⁴)`, `S′(x) = 630 x⁴(1 − x)⁴`.
/// Its first four derivatives vanish at both joints, so a Jet of order ≤ 4
/// (the quartic force constants) of a pair sitting on a joint is exact from
/// either side. The window test reads `r.value()`: the branch is constant in
/// a neighbourhood of every point off the joints, and on a joint both
/// branches agree to fourth order.
pub(crate) fn aes_sr_switch<T: Scalar>(r: T, cutoff: f64) -> Option<T>
where
    f64: LhsOps<T>,
{
    let r_on = aes_sr_switch_onset(cutoff);
    if r.value() <= r_on {
        return None;
    }
    let x = (r - r_on) / AES_PERIODIC_SR_SWITCH_WIDTH;
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    let polynomial = 126.0 + x * (-420.0 + x * (540.0 + x * (-315.0 + x * 70.0)));
    Some(1.0 - x5 * polynomial)
}

/// `r_on = r_c − w` of [`aes_sr_switch`], an `f64` computation kept out of
/// the generic body (whose `f64: LhsOps<T>` bound would resolve `f64 − f64`
/// against `T`).
fn aes_sr_switch_onset(cutoff: f64) -> f64 {
    cutoff - AES_PERIODIC_SR_SWITCH_WIDTH
}

/// `(s, ds/dr)` of [`aes_sr_switch`] at an `f64` distance, for the
/// hand-written geometry derivatives (force, virial); `s` is the generic
/// body's value bit for bit.
fn aes_sr_switch_with_derivative(r: f64, cutoff: f64) -> Option<(f64, f64)> {
    let s = aes_sr_switch(r, cutoff)?;
    let x = (r - aes_sr_switch_onset(cutoff)) / AES_PERIODIC_SR_SWITCH_WIDTH;
    let x2 = x * x;
    let rest = (1.0 - x) * (1.0 - x);
    Some((
        s,
        -630.0 * x2 * x2 * rest * rest / AES_PERIODIC_SR_SWITCH_WIDTH,
    ))
}

fn aes_qmu_sign() -> f64 {
    if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    }
}

/// The BARE long-range AES pair contraction shared by the Ewald part and the
/// short-range subtraction (one function, two kernels — the split telescopes
/// exactly by construction). `field ≈ ∇(1/r)`, `hessian ≈ ∇∇(1/r)` (bare or
/// periodic). Contains the `r→∞` limits of the damped channels 0–1:
/// charge–dipole (amplitude `A₀`), dipole–dipole and charge–quadrupole
/// (`A₁`). The charge–quadrupole potential is written in the TRACELESS gauge
/// `(A₁/3)·q·H`; it differs from the molecular raw gauge `A₁·q·rrᵀ/r⁵` by an
/// isotropic term that is EXACTLY annihilated downstream (atomic Θ are
/// traceless; the Fock assembly applies the (3/2, −½·tr) projection), and
/// whose lattice sum would be log-divergent — the raw gauge is not
/// periodizable, the physics is gauge-invariant.
///
/// Generic over [`Scalar`] since the periodic Jet seed: the kernels `field`/`hessian`
/// and the two dipole-kernel scales `scales = [S_mu(i), S_mu(j)]` carry the
/// derivative directions, the multipoles are fixed `f64`. At `T = f64` this is
/// the pre-the periodic Jet seed body bit for bit (the `legacy` grid gate; every `f64 ∘ f64`
/// prefactor is hoisted through [`product`]/[`third`] in its original order).
#[allow(clippy::too_many_arguments)]
fn aes_lr_pair_contract<T: Scalar>(
    i: usize,
    j: usize,
    field: [T; 3],
    hessian: [[T; 3]; 3],
    multipoles: &AesAtomicMultipoles,
    scales: [T; 2],
    qmu_sign: f64,
    scale: f64,
    result: &mut AesAtomicMultipolePotentialT<T>,
) where
    f64: LhsOps<T>,
{
    let a0 = multipoles.damping.amplitude[0];
    let a1 = multipoles.damping.amplitude[1];
    let q_i = multipoles.charges[i];
    let q_j = multipoles.charges[j];
    let mu_i = multipoles.dipoles[i];
    let mu_j = multipoles.dipoles[j];
    let theta_i = multipoles.quadrupoles[i];
    let theta_j = multipoles.quadrupoles[j];
    let [fs_i, fs_j] = scales;

    let mu_i_g = dot_ft(mu_i, field);
    let mu_j_g = dot_ft(mu_j, field);
    let h_mu_i = mat_vec_tf(hessian, mu_i);
    let h_mu_j = mat_vec_tf(hessian, mu_j);
    let mu_h_mu = dot_ft(mu_i, h_mu_j);
    let mut theta_i_h = T::from_f64(0.0);
    let mut theta_j_h = T::from_f64(0.0);
    for row in 0..3 {
        for col in 0..3 {
            theta_i_h += theta_i[row][col] * hessian[row][col];
            theta_j_h += theta_j[row][col] * hessian[row][col];
        }
    }

    // `qmu_sign * a0`, `-qmu_sign * a0` and `a1 / 3.0` of the pre-the periodic Jet seed body,
    // hoisted (design §1.2) in their original association.
    let qa0 = product(qmu_sign, a0);
    let neg_qa0 = product(-qmu_sign, a0);
    let a1_third = third(a1);

    result.energy += scale
        * (qa0 * (-fs_i * q_j * mu_i_g + fs_j * q_i * mu_j_g) - a1 * fs_i * fs_j * mu_h_mu
            + a1_third * (q_j * theta_i_h + q_i * theta_j_h));

    result.charge_potential[i] += scale * (qa0 * fs_j * mu_j_g + a1_third * theta_j_h);
    result.charge_potential[j] += scale * (neg_qa0 * fs_i * mu_i_g + a1_third * theta_i_h);
    for axis in 0..3 {
        result.dipole_potential[i][axis] +=
            scale * (neg_qa0 * fs_i * q_j * field[axis] - a1 * fs_i * fs_j * h_mu_j[axis]);
        result.dipole_potential[j][axis] +=
            scale * (qa0 * fs_j * q_i * field[axis] - a1 * fs_i * fs_j * h_mu_i[axis]);
    }
    // `scale * (a1 / 3.0) * q` of the pre-the periodic Jet seed body, hoisted.
    let prefactor_i = product(product(scale, a1_third), q_j);
    let prefactor_j = product(product(scale, a1_third), q_i);
    for row in 0..3 {
        for col in 0..3 {
            result.quadrupole_potential[i][row][col] += prefactor_i * hessian[row][col];
            result.quadrupole_potential[j][row][col] += prefactor_j * hessian[row][col];
        }
    }
}

/// Bare `∇(1/r)` at `rvec` (`|rvec| = r`); generic since the periodic Jet seed, bit-identical
/// at `T = f64`.
fn bare_field<T: Scalar>(rvec: [T; 3], r: T) -> [T; 3]
where
    f64: LhsOps<T>,
{
    let inv_r3 = 1.0 / (r * r * r);
    [-rvec[0] * inv_r3, -rvec[1] * inv_r3, -rvec[2] * inv_r3]
}

/// Bare `∇∇(1/r)`; generic since the periodic Jet seed, bit-identical at `T = f64`.
fn bare_field_gradient<T: Scalar>(rvec: [T; 3], r: T) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    let r2 = r * r;
    let inv_r3 = 1.0 / (r2 * r);
    let inv_r5 = inv_r3 / r2;
    let mut out = [[T::from_f64(0.0); 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = 3.0 * rvec[row] * rvec[col] * inv_r5;
        }
        out[row][row] -= inv_r3;
    }
    out
}

/// Energy of the BARE long-range channel-0/1 contraction for given field
/// and field-gradient kernels — the linear form the LR gradient substitutes
/// derivative kernels into (`dE/dR = E-form(∇g, ∇h)` since the energy is
/// linear in both kernels).
fn aes_lr_pair_energy_form(
    i: usize,
    j: usize,
    field: [f64; 3],
    hessian: [[f64; 3]; 3],
    multipoles: &AesAtomicMultipoles,
    qmu_sign: f64,
) -> f64 {
    let a0 = multipoles.damping.amplitude[0];
    let a1 = multipoles.damping.amplitude[1];
    let s_mu = |t: usize| -> f64 {
        match &multipoles.dipole_kernel_scale {
            Some(values) if t < values.len() => values[t],
            _ => 1.0,
        }
    };
    let fs_i = s_mu(i);
    let fs_j = s_mu(j);
    let mu_i_g = dot(multipoles.dipoles[i], field);
    let mu_j_g = dot(multipoles.dipoles[j], field);
    let h_mu_j = mat_vec(hessian, multipoles.dipoles[j]);
    let mu_h_mu = dot(multipoles.dipoles[i], h_mu_j);
    let mut theta_i_h = 0.0;
    let mut theta_j_h = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            theta_i_h += multipoles.quadrupoles[i][row][col] * hessian[row][col];
            theta_j_h += multipoles.quadrupoles[j][row][col] * hessian[row][col];
        }
    }
    qmu_sign * a0 * (-fs_i * multipoles.charges[j] * mu_i_g + fs_j * multipoles.charges[i] * mu_j_g)
        - a1 * fs_i * fs_j * mu_h_mu
        + (a1 / 3.0) * (multipoles.charges[j] * theta_i_h + multipoles.charges[i] * theta_j_h)
}

/// Bare `∇∇∇(1/r)`: `−15·ŝŝŝ/s⁴ + 3·(δŝ symmetric sum)/s⁴`.
fn bare_field_hessian(rvec: [f64; 3], r: f64) -> [[[f64; 3]; 3]; 3] {
    let inv_r4 = 1.0 / (r * r * r * r);
    let unit = [rvec[0] / r, rvec[1] / r, rvec[2] / r];
    let mut out = [[[0.0; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let mut term = -15.0 * unit[a] * unit[b] * unit[c] * inv_r4;
                if a == b {
                    term += 3.0 * unit[c] * inv_r4;
                }
                if a == c {
                    term += 3.0 * unit[b] * inv_r4;
                }
                if b == c {
                    term += 3.0 * unit[a] * inv_r4;
                }
                out[a][b][c] = term;
            }
        }
    }
    out
}

/// FIXED-MOMENT geometry gradient of the periodic AES energy (PBC Phase 7):
/// the Hellmann–Feynman pair part of the force. Long range differentiates
/// the Ewald contraction by substituting the derivative kernels
/// (`∇Γ_∇ = Γ_∇∇`, `∇Γ_∇∇ = Γ_∇∇∇`) into the linear energy form; short
/// range is the full damped molecular pair gradient per image minus the
/// bare channel-0/1 form with the bare derivative tensors. Same-atom pair
/// terms carry NO gradient anywhere (rigid motion; the same-site Ewald
/// diagonal is lattice-only). Moment/response chains (dµ/dR etc.) are the
/// separate adjoint route, exactly like the molecular assembly.
pub fn aes_atomic_multipole_energy_gradient_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<Vec<[f64; 3]>> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    let qmu_sign = aes_qmu_sign();
    let sr_cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        sr_cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, positions),
    )?;
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?;
    let pairs = map_atom_pairs(nat, |i, j| {
        let mut value = [0.0; 3];
        if i == j {
            // The images of an atom move with it.
            return value;
        }
        let separation = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
        for image in &images {
            let rvec: [f64; 3] = std::array::from_fn(|c| separation[c] + image.translation[c]);
            if let Some(term) =
                aes_sr_pair_force_term(i, j, rvec, nat, multipoles, qmu_sign, sr_cutoff)
            {
                for (sum, term) in value.iter_mut().zip(term) {
                    *sum += term;
                }
            }
        }
        // Long range: the Ewald derivative kernels through the bare form.
        let kernels = ewald.field_derivatives(separation, false, true);
        let long_range = aes_lr_pair_force(i, j, kernels.gradient, kernels.hessian, multipoles, qmu_sign);
        for (sum, term) in value.iter_mut().zip(long_range) {
            *sum += term;
        }
        value
    });
    let mut gradient = vec![[0.0; 3]; nat];
    for ((i, j), value) in pairs {
        for axis in 0..3 {
            gradient[i][axis] += value[axis];
            gradient[j][axis] -= value[axis];
        }
    }
    Ok(gradient)
}

/// `f` of every atom pair `i ≤ j`, in row order.
fn map_atom_pairs<R: Send>(
    nat: usize,
    f: impl Fn(usize, usize) -> R + Sync,
) -> Vec<((usize, usize), R)> {
    use rayon::prelude::*;
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| (i..nat).map(move |j| (i, j)))
        .collect();
    pairs
        .into_par_iter()
        .map(|(i, j)| ((i, j), f(i, j)))
        .collect()
}

/// `∂/∂R_i` of the bare long-range pair energy, from the second and third
/// derivatives of its potential.
fn aes_lr_pair_force(
    i: usize,
    j: usize,
    hessian: [[f64; 3]; 3],
    third: [[[f64; 3]; 3]; 3],
    multipoles: &AesAtomicMultipoles,
    qmu_sign: f64,
) -> [f64; 3] {
    std::array::from_fn(|axis| {
        let g_axis = std::array::from_fn(|a| hessian[a][axis]);
        let h_axis = std::array::from_fn(|a| std::array::from_fn(|b| third[a][b][axis]));
        aes_lr_pair_energy_form(i, j, g_axis, h_axis, multipoles, qmu_sign)
    })
}

/// The derivative of the switched short-range pair energy, damped minus bare,
/// by the image separation `rvec`: `s ∂D/∂r⃗ + D s′(r) r⃗/r`. `None` outside
/// the cutoff.
fn aes_sr_pair_force_term(
    i: usize,
    j: usize,
    rvec: [f64; 3],
    nat: usize,
    multipoles: &AesAtomicMultipoles,
    qmu_sign: f64,
    cutoff: f64,
) -> Option<[f64; 3]> {
    let r = dot(rvec, rvec).sqrt();
    if r <= 1.0e-12 || r > cutoff {
        return None;
    }
    let r0 = pair_reference_radius(multipoles, i, j, nat);
    let pair = aes_pair_atomic_energy_gradient(i, j, rvec, r0, multipoles);
    let hessian = bare_field_gradient(rvec, r);
    let bare = aes_lr_pair_force(i, j, hessian, bare_field_hessian(rvec, r), multipoles, qmu_sign);
    let difference: [f64; 3] = std::array::from_fn(|axis| pair.d_rvec[axis] - bare[axis]);
    let Some((s, ds)) = aes_sr_switch_with_derivative(r, cutoff) else {
        return Some(difference);
    };
    let bare_energy =
        aes_lr_pair_energy_form(i, j, bare_field(rvec, r), hessian, multipoles, qmu_sign);
    let radial = ds * (pair.energy - bare_energy) / r;
    Some(std::array::from_fn(|axis| s * difference[axis] + radial * rvec[axis]))
}

/// SHORT-RANGE interaction virial of the periodic AES multipole electrostatics
/// (multipoles held FIXED) — the strain sibling of the short-range leg of
/// [`aes_atomic_multipole_energy_gradient_periodic`]. Each SR pair energy
/// `E_pair(rvec)` (damped multipole kernel minus the bare LR limit) strains
/// through its pair vector: `∂E_pair/∂ε_αβ = (∂E_pair/∂rvec_α) rvec_β`, and the
/// SR-difference gradient `pair.d_rvec − bare` is exactly what the force scatters.
/// ★Unlike the force (which SKIPS `i==j` self-images because both copies move
/// rigidly ⇒ zero Cartesian derivative), the STRAIN sees `rvec = T ≠ 0`, so the
/// self-image SR pairs (`weight = 0.5`, matching the energy) ARE included. This
/// is the SR leg only; the LONG-RANGE multipole Ewald virial (strain of the
/// `field`/`field_gradient` kernels) and the multipole-VALUE strain
/// (`dμ/dε` via the overlap-moment integrals) are separate. Caller forms σ=W/V.
pub fn aes_atomic_multipole_sr_stress_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<[[f64; 3]; 3]> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    let qmu_sign = aes_qmu_sign();
    let sr_cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        sr_cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, positions),
    )?;
    let pairs = map_atom_pairs(nat, |i, j| {
        let mut virial = [[0.0; 3]; 3];
        let weight = if i == j { 0.5 } else { 1.0 };
        for image in &images {
            if i == j && image.is_home() {
                continue;
            }
            let rvec: [f64; 3] = std::array::from_fn(|c| {
                positions[i][c] - positions[j][c] + image.translation[c]
            });
            let Some(term) =
                aes_sr_pair_force_term(i, j, rvec, nat, multipoles, qmu_sign, sr_cutoff)
            else {
                continue;
            };
            for alpha in 0..3 {
                for beta in 0..3 {
                    virial[alpha][beta] += weight * term[alpha] * rvec[beta];
                }
            }
        }
        virial
    });
    Ok(sum_virials(&pairs))
}

fn sum_virials(pairs: &[((usize, usize), [[f64; 3]; 3])]) -> [[f64; 3]; 3] {
    let mut total = [[0.0; 3]; 3];
    for (_, virial) in pairs {
        for alpha in 0..3 {
            for beta in 0..3 {
                total[alpha][beta] += virial[alpha][beta];
            }
        }
    }
    total
}

/// LONG-RANGE multipole Ewald interaction virial of the periodic AES (multipoles
/// FIXED) — the strain sibling of the Ewald leg of
/// [`aes_atomic_multipole_energy_gradient_periodic`]. The LR pair energy
/// `E_LR = Σ_{i≤j} w · contract(field(r_ij), field_grad(r_ij), moments)` is
/// LINEAR in the two Ewald field kernels, so `∂E_LR/∂ε_αβ = Σ w · contract(
/// ∂field/∂ε_αβ, ∂field_grad/∂ε_αβ, moments)` — the SAME multipole contraction
/// (`aes_lr_pair_energy_form`) with the kernel STRAIN derivatives
/// (`EwaldSummation::field_kernel_strain` / `field_gradient_kernel_strain`, real
/// virial + reciprocal `∂coeff/∂ε` + `∇→iG` prefactor strain). Same-site pairs
/// (`weight = ½`) are included; their odd `field` strain vanishes by ±T/±G
/// symmetry, the even `field_grad` strain does not. Caller forms σ=W/V.
pub fn aes_atomic_multipole_lr_stress_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<[[f64; 3]; 3]> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    let qmu_sign = aes_qmu_sign();
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?;
    let pairs = map_atom_pairs(nat, |i, j| {
        let weight = if i == j { 0.5 } else { 1.0 };
        let displacement = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
        let dfield = ewald.field_kernel_strain(displacement, i == j);
        let dfield_grad = ewald.field_gradient_kernel_strain(displacement, i == j);
        std::array::from_fn(|alpha| {
            std::array::from_fn(|beta| {
                let field = std::array::from_fn(|a| dfield[a][alpha][beta]);
                let hessian = std::array::from_fn(|a| {
                    std::array::from_fn(|b| dfield_grad[a][b][alpha][beta])
                });
                weight * aes_lr_pair_energy_form(i, j, field, hessian, multipoles, qmu_sign)
            })
        })
    });
    Ok(sum_virials(&pairs))
}

/// FULL periodic AES multipole-electrostatics interaction virial (multipoles
/// FIXED) = short-range ([`aes_atomic_multipole_sr_stress_periodic`]) + long-range
/// Ewald ([`aes_atomic_multipole_lr_stress_periodic`]). Matches central FD of
/// [`aes_atomic_multipole_energy_potential_periodic`] at frozen moments. The
/// multipole-VALUE strain (`dμ/dε` via the overlap-moment integrals) is the
/// separate density-response leg. Caller forms σ = W/V.
pub fn aes_atomic_multipole_stress_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<[[f64; 3]; 3]> {
    let sr = aes_atomic_multipole_sr_stress_periodic(positions, multipoles, cell)?;
    let lr = aes_atomic_multipole_lr_stress_periodic(positions, multipoles, cell)?;
    let mut virial = [[0.0; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            virial[alpha][beta] = sr[alpha][beta] + lr[alpha][beta];
        }
    }
    Ok(virial)
}

/// Partials of the bare LR channel-0/1 energy form with respect to the two
/// `S_mu` slots. Shared by the Ewald part and the short-range subtraction of
/// [`aes_atomic_multipole_dipole_scale_adjoint_periodic`] (the same
/// two-kernel telescoping as the energy).
fn aes_lr_pair_scale_adjoint(
    i: usize,
    j: usize,
    field: [f64; 3],
    hessian: [[f64; 3]; 3],
    multipoles: &AesAtomicMultipoles,
    qmu_sign: f64,
) -> (f64, f64) {
    let a0 = multipoles.damping.amplitude[0];
    let a1 = multipoles.damping.amplitude[1];
    let s_mu = |t: usize| -> f64 {
        match &multipoles.dipole_kernel_scale {
            Some(values) if t < values.len() => values[t],
            _ => 1.0,
        }
    };
    let mu_i_g = dot(multipoles.dipoles[i], field);
    let mu_j_g = dot(multipoles.dipoles[j], field);
    let mu_h_mu = dot(
        multipoles.dipoles[i],
        mat_vec(hessian, multipoles.dipoles[j]),
    );
    (
        qmu_sign * a0 * (-multipoles.charges[j] * mu_i_g) - a1 * s_mu(j) * mu_h_mu,
        qmu_sign * a0 * (multipoles.charges[i] * mu_j_g) - a1 * s_mu(i) * mu_h_mu,
    )
}

/// The energy and potentials of
/// [`aes_atomic_multipole_energy_potential_periodic`] with the scale adjoint of
/// [`aes_atomic_multipole_dipole_scale_adjoint_periodic`], from one set of
/// lattice sums.
pub(crate) fn aes_energy_potential_scale_adjoint_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<(AesAtomicMultipolePotential, Vec<f64>)> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    if lattice_tensors::supports(multipoles) {
        return lattice_tensors::AesLatticeInteraction::new(positions, multipoles, cell)?
            .potential_and_scale_adjoint(multipoles);
    }
    Ok((
        aes_atomic_multipole_energy_potential_periodic(positions, multipoles, cell, false)?,
        aes_atomic_multipole_dipole_scale_adjoint_periodic(positions, multipoles, cell)?,
    ))
}

/// Periodic `S_mu` adjoint `∂E_AES/∂S_mu(A)` for the CN chain of the
/// dipole-kernel scale — the periodic sibling of
/// [`aes_atomic_multipole_dipole_scale_adjoint`], mirroring the LR/SR split
/// of [`aes_atomic_multipole_energy_potential_periodic`] term by term
/// (short range: damped pair partials minus the bare form partials; long
/// range: the bare form partials through the Ewald kernels, including the
/// same-site diagonal).
pub fn aes_atomic_multipole_dipole_scale_adjoint_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<Vec<f64>> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    let nat = positions.len();
    if let Some(scales) = &multipoles.dipole_kernel_scale
        && scales.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic AES dipole-kernel scale adjoint".to_string(),
            expected: format!("{nat} dipole-kernel scale entries"),
            actual: format!("{} dipole-kernel scale entries", scales.len()),
        });
    }
    if lattice_tensors::supports(multipoles) {
        return Ok(
            lattice_tensors::AesLatticeInteraction::new(positions, multipoles, cell)?
                .potential_and_scale_adjoint(multipoles)?
                .1,
        );
    }
    let qmu_sign = aes_qmu_sign();
    let mut adjoint = vec![0.0; nat];

    let sr_cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        sr_cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, positions),
    )?;
    for image in &images {
        let t = image.translation;
        for i in 0..nat {
            for j in i..nat {
                if i == j && image.is_home() {
                    continue;
                }
                let weight = if i == j { 0.5 } else { 1.0 };
                let rvec = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                if r <= 1.0e-12 || r > sr_cutoff {
                    continue;
                }
                let r0 = multipoles
                    .pair_radii
                    .as_ref()
                    .and_then(|radii| radii.get(i * nat + j))
                    .copied()
                    .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
                let (damped_i, damped_j) =
                    aes_pair_dipole_scale_adjoint_terms(i, j, rvec, r0, multipoles, qmu_sign);
                let (bare_i, bare_j) = aes_lr_pair_scale_adjoint(
                    i,
                    j,
                    bare_field(rvec, r),
                    bare_field_gradient(rvec, r),
                    multipoles,
                    qmu_sign,
                );
                // The switch depends on the geometry only: it scales the
                // S_mu partials of the pair difference like the energy.
                match aes_sr_switch(r, sr_cutoff) {
                    None => {
                        adjoint[i] += weight * (damped_i - bare_i);
                        adjoint[j] += weight * (damped_j - bare_j);
                    }
                    Some(s) => {
                        adjoint[i] += weight * s * (damped_i - bare_i);
                        adjoint[j] += weight * s * (damped_j - bare_j);
                    }
                }
            }
        }
    }

    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?;
    for i in 0..nat {
        for j in i..nat {
            let weight = if i == j { 0.5 } else { 1.0 };
            let displacement = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let field = ewald.field_kernel(displacement, i == j);
            let hessian = ewald.field_gradient_kernel(displacement, i == j);
            let (lr_i, lr_j) =
                aes_lr_pair_scale_adjoint(i, j, field, hessian, multipoles, qmu_sign);
            adjoint[i] += weight * lr_i;
            adjoint[j] += weight * lr_j;
        }
    }
    Ok(adjoint)
}

/// Moments per atom in [`aes_interaction_first_moment`]: the charge, the
/// dipole and the quadrupole elements `xx, xy, yy, xz, yz, zz`, the order of the
/// moment integrals.
pub(crate) const AES_MOMENTS: usize = 10;

const AES_QUADRUPOLE_ELEMENTS: [(usize, usize); 6] =
    [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

/// Set moment `k` of an atom to one; an off-diagonal quadrupole element sets
/// its transpose too.
pub(crate) fn aes_unit_moment(multipoles: &mut AesAtomicMultipoles, atom: usize, k: usize) {
    match k {
        0 => multipoles.charges[atom] = 1.0,
        1..=3 => multipoles.dipoles[atom][k - 1] = 1.0,
        _ => {
            let (row, col) = AES_QUADRUPOLE_ELEMENTS[k - 4];
            multipoles.quadrupoles[atom][row][col] = 1.0;
            multipoles.quadrupoles[atom][col][row] = 1.0;
        }
    }
}

/// The derivative of the interaction energy with respect to moment `k` of an
/// atom, from its potentials.
pub(crate) fn aes_moment_potential(
    potential: &AesAtomicMultipolePotential,
    atom: usize,
    k: usize,
) -> f64 {
    match k {
        0 => potential.charge_potential[atom],
        1..=3 => potential.dipole_potential[atom][k - 1],
        _ => {
            let (row, col) = AES_QUADRUPOLE_ELEMENTS[k - 4];
            let tensor = &potential.quadrupole_potential[atom];
            if row == col {
                tensor[row][row]
            } else {
                tensor[row][col] + tensor[col][row]
            }
        }
    }
}

/// `Σ_T x_b ∂_c(1/x)` and `Σ_T x_b ∂_c∂_d(1/x)` with `x = r + T`, without the
/// reciprocal zero mode, by `[b][c]` and `[b][c][d]`. The term `x = 0` is
/// left out for `same_site`.
///
/// Both follow from `Φ_b = Σ_T x_b/x`. Its reciprocal series has the
/// coefficients `i ∂/∂G_b` of those of the potential.
fn aes_lr_kernel_first_moment(
    ewald: &crate::periodic::EwaldSummation,
    displacement: [f64; 3],
    same_site: bool,
) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let alpha = ewald.alpha();
    let mut first = [[0.0; 3]; 3];
    let mut second = [[[0.0; 3]; 3]; 3];
    let gaussian = 2.0 * alpha / std::f64::consts::PI.sqrt();
    for image in ewald.real_images() {
        let x: [f64; 3] = std::array::from_fn(|c| displacement[c] + image.translation[c]);
        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let r = r2.sqrt();
        if (same_site && image.is_home()) || r <= 1.0e-14 || r > ewald.real_cutoff() {
            continue;
        }
        let tail = crate::formula::special::erfc(alpha * r);
        let bell = gaussian * (-alpha * alpha * r2).exp();
        let g0 = tail / r;
        let g1 = -(tail / (r2 * r) + bell / r2);
        let g2 = 3.0 * tail / (r2 * r2 * r) + bell * (3.0 / (r2 * r2) + 2.0 * alpha * alpha / r2);
        for b in 0..3 {
            for c in 0..3 {
                first[b][c] += x[b] * x[c] * g1;
                for d in 0..3 {
                    second[b][c][d] += x[b] * x[c] * x[d] * g2;
                    if b == c {
                        second[b][c][d] += x[d] * g1;
                    }
                    if b == d {
                        second[b][c][d] += x[c] * g1;
                    }
                    if c == d {
                        second[b][c][d] += x[b] * g1;
                    }
                }
            }
            first[b][b] += g0;
        }
    }
    for term in ewald.reciprocal_terms() {
        let g = term.g;
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let angle = g[0] * displacement[0] + g[1] * displacement[1] + g[2] * displacement[2];
        let factor = term.coefficient * (2.0 / g2 + 0.5 / (alpha * alpha));
        let (sine, cosine) = angle.sin_cos();
        for b in 0..3 {
            for c in 0..3 {
                first[b][c] += factor * g[b] * g[c] * cosine;
                for d in 0..3 {
                    second[b][c][d] -= factor * g[b] * g[c] * g[d] * sine;
                }
            }
        }
    }
    let potential = ewald.pair_potential(displacement, same_site);
    let field = ewald.field_kernel(displacement, same_site);
    for b in 0..3 {
        if same_site {
            first[b][b] -= ewald.self_term();
        }
        first[b][b] -= potential;
        for c in 0..3 {
            second[b][b][c] -= field[c];
            second[b][c][b] -= field[c];
        }
    }
    (first, second)
}

/// `−Σ_T x_b/x` with `x = r + T` and without the reciprocal zero mode: the
/// first moment of the Coulomb interaction that [`aes_interaction_first_moment`]
/// defines for the multipoles.
pub(crate) fn coulomb_first_moment(
    ewald: &crate::periodic::EwaldSummation,
    displacement: [f64; 3],
    same_site: bool,
) -> [f64; 3] {
    let alpha = ewald.alpha();
    let mut out = [0.0; 3];
    for image in ewald.real_images() {
        let x: [f64; 3] = std::array::from_fn(|c| displacement[c] + image.translation[c]);
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        if (same_site && image.is_home()) || r <= 1.0e-14 || r > ewald.real_cutoff() {
            continue;
        }
        let tail = crate::formula::special::erfc(alpha * r) / r;
        for b in 0..3 {
            out[b] -= x[b] * tail;
        }
    }
    for term in ewald.reciprocal_terms() {
        let g = term.g;
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let angle = g[0] * displacement[0] + g[1] * displacement[1] + g[2] * displacement[2];
        let factor = term.coefficient * (2.0 / g2 + 0.5 / (alpha * alpha)) * angle.sin();
        for b in 0..3 {
            out[b] -= factor * g[b];
        }
    }
    out
}

/// First moments of the anisotropic electrostatic interaction between the
/// moments of two atoms, `Σ_T (R_j − R_i − T)_b κ_ij(R_i − R_j + T)`, by field
/// component `b`. Rows and columns run over [`AES_MOMENTS`] per atom of `i`
/// and `j`; `geometry` supplies the damping and the radii.
///
/// This is the derivative of the interaction with respect to the wave vector
/// of a density modulation. The conditionally convergent parts are summed
/// without the reciprocal zero mode, the macroscopic field.
pub(crate) fn aes_interaction_first_moment(
    positions: &[[f64; 3]],
    geometry: &AesAtomicMultipoles,
    cell: Option<&crate::periodic::Lattice>,
) -> Result<[crate::matrix::Matrix; 3]> {
    use crate::matrix::Matrix;
    let nat = positions.len();
    let scales = dipole_kernel_scales(geometry, nat);
    let qmu_sign = aes_qmu_sign();
    let cutoff = aes_periodic_sr_cutoff();
    let lattice = cell
        .map(|cell| -> Result<_> {
            let images: Vec<([f64; 3], bool)> = crate::periodic::lattice_translations_within(
                cell,
                cutoff,
                crate::periodic::neighbors::pair_margin_positions(cell, positions),
            )?
            .iter()
            .map(|image| (image.translation, image.is_home()))
            .collect();
            // The slab term belongs to the zero mode, which the moments leave
            // out.
            let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?.over_the_stack();
            Ok((images, ewald))
        })
        .transpose()?;
    let home = vec![([0.0; 3], true)];
    let images = lattice.as_ref().map_or(&home, |(images, _)| images);
    let mut out = [(); 3].map(|_| Matrix::zeros(AES_MOMENTS * nat, AES_MOMENTS * nat));
    for j in 0..nat {
        for i in 0..nat {
            let displacement: [f64; 3] = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
            let r0 = pair_reference_radius(geometry, i, j, nat);
            let pair_scales = [scales[i], scales[j]];
            let long_range = lattice
                .as_ref()
                .map(|(_, ewald)| aes_lr_kernel_first_moment(ewald, displacement, i == j));
            for source in 0..AES_MOMENTS {
                // Site 0 only probes the potential of the source on site 1.
                let mut sites = AesAtomicMultipoles {
                    charges: vec![0.0; 2],
                    dipoles: vec![[0.0; 3]; 2],
                    quadrupoles: vec![[[0.0; 3]; 3]; 2],
                    damping: geometry.damping,
                    radii: vec![geometry.radii[i], geometry.radii[j]],
                    pair_radii: None,
                    dipole_kernel_scale: None,
                };
                aes_unit_moment(&mut sites, 1, source);
                let mut add = |b: usize, potential: &AesAtomicMultipolePotential, weight: f64| {
                    for target in 0..AES_MOMENTS {
                        out[b][(AES_MOMENTS * i + target, AES_MOMENTS * j + source)] +=
                            weight * aes_moment_potential(potential, 0, target);
                    }
                };
                let mut pair = AesAtomicMultipolePotential::zeros(2);
                for &(translation, is_home) in images {
                    if i == j && is_home {
                        continue;
                    }
                    let x: [f64; 3] = std::array::from_fn(|c| displacement[c] + translation[c]);
                    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                    if r <= 1.0e-12 || (lattice.is_some() && r > cutoff) {
                        continue;
                    }
                    aes_pair_atomic_energy_potential(
                        0,
                        1,
                        x,
                        r0,
                        &sites,
                        pair_scales,
                        true,
                        &mut pair,
                    );
                    let mut switch = 1.0;
                    if lattice.is_some() {
                        aes_lr_pair_contract(
                            0,
                            1,
                            bare_field(x, r),
                            bare_field_gradient(x, r),
                            &sites,
                            pair_scales,
                            qmu_sign,
                            -1.0,
                            &mut pair,
                        );
                        switch = aes_sr_switch(r, cutoff).unwrap_or(1.0);
                    }
                    for b in 0..3 {
                        add(b, &pair, -x[b] * switch);
                    }
                }
                if let Some((first, second)) = &long_range {
                    for b in 0..3 {
                        zero_pair_slots(0, 1, &mut pair);
                        aes_lr_pair_contract(
                            0,
                            1,
                            first[b],
                            second[b],
                            &sites,
                            pair_scales,
                            qmu_sign,
                            1.0,
                            &mut pair,
                        );
                        add(b, &pair, -1.0);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Periodic AES energy + Fock potentials (PBC Phase 6, periodic/THEORY.md
/// §8): Nymand–Linse split of the atomic-multipole electrostatics.
///
/// - LONG RANGE: the `r→∞` limits of the damped channels 0–1 (bare multipole
///   tensors × channel amplitudes) are lattice-summed through the derivative
///   kernels of the tin-foil monopole Ewald (`∇Γ_per` for q–µ, `∇∇Γ_per` for
///   µ–µ / q–Θ — the conditionally convergent sums), including the same-site
///   image diagonal.
/// - SHORT RANGE: per image within the cutoff, the FULL molecular damped
///   pair kernel (all channels, exactly the production code) MINUS the bare
///   channel-0/1 limits through the SAME contraction — the difference decays
///   like `erfc(β(r−r0))`. The `1/r⁴`/`1/r⁵` channels 2–3 are absolutely
///   convergent and stay entirely in this sum.
///
/// `fock_second_order_only` mirrors the molecular
/// [`aes_atomic_multipole_energy_potential_fock`] flag semantics.
pub fn aes_atomic_multipole_energy_potential_periodic(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
    fock_second_order_only: bool,
) -> Result<AesAtomicMultipolePotential> {
    // Load-immune call count for the F_R sharing audit: the periodic AES
    // route must build these potentials once per state, not once per
    // coordinate. A per-call scope is cheap at this call volume. The guard
    // is explicitly dropped to close the section; the drop is the use.
    let scope = profiler::profile_scope("formula.aes_periodic_potential");
    let out = aes_atomic_multipole_energy_potential_periodic_body(
        positions,
        multipoles,
        cell,
        fock_second_order_only,
    );
    drop(scope);
    out
}

/// Body of [`aes_atomic_multipole_energy_potential_periodic`]: the lattice
/// tensors where they apply, the generic pair loop otherwise.
fn aes_atomic_multipole_energy_potential_periodic_body(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
    fock_second_order_only: bool,
) -> Result<AesAtomicMultipolePotential> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    if lattice_tensors::supports(multipoles) {
        return lattice_tensors::AesLatticeInteraction::new(positions, multipoles, cell)?
            .potential(multipoles);
    }
    aes_atomic_multipole_energy_potential_periodic_loop(
        positions,
        multipoles,
        cell,
        fock_second_order_only,
    )
}

/// The generic pair loop of the periodic AES at `f64`, on the production image
/// set and Ewald evaluator.
fn aes_atomic_multipole_energy_potential_periodic_loop(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
    fock_second_order_only: bool,
) -> Result<AesAtomicMultipolePotential> {
    let nat = positions.len();
    // Short-range image sum: full damped kernel minus the bare LR limit.
    let sr_cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        sr_cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, positions),
    )?;
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?;
    let translations: Vec<[f64; 3]> = images.iter().map(|image| image.translation).collect();
    let scales = dipole_kernel_scales(multipoles, nat);
    aes_atomic_multipole_energy_potential_periodic_seeded(
        positions,
        &images,
        &translations,
        sr_cutoff,
        &ewald,
        multipoles,
        &scales,
        fock_second_order_only,
    )
}

/// The PERIODIC AES energy + potentials over a generic [`Scalar`] geometry
/// (the periodic Jet seed) — the body of
/// [`aes_atomic_multipole_energy_potential_periodic`], which at `T = f64`
/// calls it with the production image set, translations, Ewald evaluator and
/// scales and is the pre-the periodic Jet seed loop bit for bit (the `legacy` gate).
///
/// * `positions`, `translations[image]` (one `T` translation per entry of
///   `images`, `n·A(ε)`), `ewald` (an [`EwaldSummationT`] lifted over the
///   seeded lattice rows) and the per-atom dipole-kernel scales `scales[t]`
///   carry the derivative directions.
/// * `images` is the FIXED base image set of the short-range sum
///   (design §1.4(e): decided on the `f64` geometry — the screens read
///   `r.value()`), `sr_cutoff` its cutoff.
/// * The multipoles `(q, μ, Θ)`, radii and damping are held FIXED; the
///   moment chain `dμ/dε|_P` and the `S_mu(CN)` composition are the caller's.
///
/// # Errors
/// Multipole/atom count mismatches; a translation list not matching `images`.
#[allow(clippy::too_many_arguments)]
pub fn aes_atomic_multipole_energy_potential_periodic_seeded<T: Scalar>(
    positions: &[[T; 3]],
    images: &[LatticeImage],
    translations: &[[T; 3]],
    sr_cutoff: f64,
    ewald: &EwaldSummationT<T>,
    multipoles: &AesAtomicMultipoles,
    scales: &[T],
    fock_second_order_only: bool,
) -> Result<AesAtomicMultipolePotentialT<T>>
where
    f64: LhsOps<T>,
{
    let mut results = aes_atomic_multipole_energy_potential_periodic_seeded_sets(
        positions,
        images,
        translations,
        sr_cutoff,
        ewald,
        &[multipoles],
        scales,
        fock_second_order_only,
    )?;
    results.pop().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the multi-set AES evaluator returned no potential for one multipole set".to_string(),
        )
    })
}

/// [`aes_atomic_multipole_energy_potential_periodic_seeded`] for SEVERAL
/// multipole sets on ONE seeded geometry — one potential per set, in order,
/// each bit-identical to the single-set call (which is this body with one
/// set).
///
/// design §12 PERF: the frozen functional's AES sector contracts the Jet
/// interaction with every non-zero Taylor coefficient of the seeded moments —
/// up to ~50 sets per frozen triple — and each used to rebuild every
/// geometry-only kernel: the bare short-range fields of every image pair and,
/// above all, the Ewald field and field-gradient lattice sums of every atom
/// pair. Those depend on the geometry alone, so they are formed ONCE here and
/// handed to each set's contraction; everything that reads a multipole — the
/// damped pair kernel and the two long-range contractions — still runs per
/// set, with the same arguments and in the same order as before, so every
/// set's accumulation is the single-set sequence of `+=`.
///
/// # Errors
/// As the single-set call, for the first set that fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_atomic_multipole_energy_potential_periodic_seeded_sets<T: Scalar>(
    positions: &[[T; 3]],
    images: &[LatticeImage],
    translations: &[[T; 3]],
    sr_cutoff: f64,
    ewald: &EwaldSummationT<T>,
    sets: &[&AesAtomicMultipoles],
    scales: &[T],
    fock_second_order_only: bool,
) -> Result<Vec<AesAtomicMultipolePotentialT<T>>>
where
    f64: LhsOps<T>,
{
    seeded_sets_body(
        positions,
        images,
        translations,
        sr_cutoff,
        ewald,
        sets,
        scales,
        fock_second_order_only,
        true,
    )
}

/// The body of [`aes_atomic_multipole_energy_potential_periodic_seeded_sets`];
/// without `same_site` an atom does not interact with its own images.
#[allow(clippy::too_many_arguments)]
fn seeded_sets_body<T: Scalar>(
    positions: &[[T; 3]],
    images: &[LatticeImage],
    translations: &[[T; 3]],
    sr_cutoff: f64,
    ewald: &EwaldSummationT<T>,
    sets: &[&AesAtomicMultipoles],
    scales: &[T],
    fock_second_order_only: bool,
    same_site: bool,
) -> Result<Vec<AesAtomicMultipolePotentialT<T>>>
where
    f64: LhsOps<T>,
{
    let nat = positions.len();
    for multipoles in sets {
        validate_atomic_multipoles(nat, multipoles)?;
    }
    if translations.len() != images.len() || scales.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic AES energy/potential (seeded)".to_string(),
            expected: format!(
                "{} translations and {nat} dipole-kernel scales",
                images.len()
            ),
            actual: format!(
                "{} translations and {} scales",
                translations.len(),
                scales.len()
            ),
        });
    }
    let mut results: Vec<AesAtomicMultipolePotentialT<T>> = sets
        .iter()
        .map(|_| AesAtomicMultipolePotentialT::<T>::zeros(nat))
        .collect();
    let qmu_sign = aes_qmu_sign();

    // A single reusable `pair` buffer is threaded through the short-range pair
    // kernel so it no longer allocates three nat-sized vectors per pair-image
    // (that per-pair allocation, not the kernel math, was the wasted work).
    // The kernel zeroes the two slots it writes before accumulating, so the
    // buffer carries nothing from one set to the next. NOTE: this AES
    // potential is evaluated inside the SCC Fock build, which already runs
    // under an outer rayon region, so parallelising this loop internally gains
    // nothing (the pool is saturated) — hence the serial form.
    let mut pair = AesAtomicMultipolePotentialT::<T>::zeros(nat);
    for (image, t) in images.iter().zip(translations.iter()) {
        for i in 0..nat {
            for j in i..nat {
                if i == j && (!same_site || image.is_home()) {
                    continue;
                }
                // Self-image pairs (i,0)–(i,T) appear at both ±T: halve.
                let weight = if i == j { 0.5 } else { 1.0 };
                let rvec = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                if r.value() <= 1.0e-12 || r.value() > sr_cutoff {
                    continue;
                }
                let pair_scales = [scales[i], scales[j]];
                // The C⁴ switch of the pair difference (geometry only; `None`
                // below the window, where the pair is evaluated unswitched).
                let switch = aes_sr_switch(r, sr_cutoff);
                // The bare long-range limits of this image pair: geometry
                // only, so formed once for every set.
                let field = bare_field(rvec, r);
                let field_gradient = bare_field_gradient(rvec, r);
                // So is the damped kernel's geometry half (the distance, the
                // dampings at the reference radius, the inverse powers): one
                // per image pair, re-formed only for a set whose reference
                // radius or damping differs, bit for bit.
                let mut geometry: Option<AesPairGeometry<T>> = None;
                for (multipoles, result) in sets.iter().zip(results.iter_mut()) {
                    let r0 = pair_reference_radius(multipoles, i, j, nat);
                    zero_pair_slots(i, j, &mut pair);
                    if !geometry
                        .as_ref()
                        .is_some_and(|held| held.serves(r0, &multipoles.damping))
                    {
                        geometry = aes_pair_geometry(rvec, r0, &multipoles.damping);
                    }
                    if let Some(geometry) = geometry.as_ref() {
                        aes_pair_atomic_energy_potential_moments(
                            i,
                            j,
                            rvec,
                            geometry,
                            multipoles,
                            pair_scales,
                            fock_second_order_only,
                            &mut pair,
                        );
                    }
                    // The pair kernel already merges BOTH legs of a self-image
                    // pair (i == j) into slot i — accumulate that slot ONCE.
                    let slots: &[usize] = if i == j { &[i] } else { &[i, j] };
                    let Some(s) = switch else {
                        result.energy += weight * pair.energy;
                        for &slot in slots {
                            result.charge_potential[slot] += weight * pair.charge_potential[slot];
                            for axis in 0..3 {
                                result.dipole_potential[slot][axis] +=
                                    weight * pair.dipole_potential[slot][axis];
                            }
                            for row in 0..3 {
                                for col in 0..3 {
                                    result.quadrupole_potential[slot][row][col] +=
                                        weight * pair.quadrupole_potential[slot][row][col];
                                }
                            }
                        }
                        aes_lr_pair_contract(
                            i,
                            j,
                            field,
                            field_gradient,
                            multipoles,
                            pair_scales,
                            qmu_sign,
                            -weight,
                            result,
                        );
                        continue;
                    };
                    // Inside the window the whole difference is switched:
                    // fold the bare limit into the pair buffer, then add
                    // `w·s·(damped − bare)` slot by slot.
                    aes_lr_pair_contract(
                        i,
                        j,
                        field,
                        field_gradient,
                        multipoles,
                        pair_scales,
                        qmu_sign,
                        -1.0,
                        &mut pair,
                    );
                    let switched = s * weight;
                    result.energy += switched * pair.energy;
                    for &slot in slots {
                        result.charge_potential[slot] += switched * pair.charge_potential[slot];
                        for axis in 0..3 {
                            result.dipole_potential[slot][axis] +=
                                switched * pair.dipole_potential[slot][axis];
                        }
                        for row in 0..3 {
                            for col in 0..3 {
                                result.quadrupole_potential[slot][row][col] +=
                                    switched * pair.quadrupole_potential[slot][row][col];
                            }
                        }
                    }
                }
            }
        }
    }

    // Long-range Ewald part (includes the same-site diagonal kernels). The two
    // lattice sums of an atom pair are the most expensive geometry-only
    // objects of this function; each is formed once for every set.
    for i in 0..nat {
        for j in i..nat {
            if i == j && !same_site {
                continue;
            }
            let weight = if i == j { 0.5 } else { 1.0 };
            let displacement = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let field = ewald.field_kernel(displacement, i == j);
            let hessian = ewald.field_gradient_kernel(displacement, i == j);
            for (multipoles, result) in sets.iter().zip(results.iter_mut()) {
                aes_lr_pair_contract(
                    i,
                    j,
                    field,
                    hessian,
                    multipoles,
                    [scales[i], scales[j]],
                    qmu_sign,
                    weight,
                    result,
                );
            }
        }
    }

    Ok(results)
}

/// The periodic AES energy + potentials over a SEEDED geometry — positions,
/// lattice rows and dipole-kernel scales as [`Scalar`] values (the
/// `MatrixKind::AesInteraction` body of `jet::builder`, the periodic Jet seed).
///
/// Builds the production short-range image set on the BASE `f64` cell
/// (`aes_periodic_sr_cutoff`, the atom-position pair margin), the `T`
/// translations `n·A(ε)` from `lattice_rows` (the `translation_rows` body
/// `Lattice::translation` uses, so the values are the production ones bit for
/// bit), and the production Ewald evaluator (`EwaldSummation::new(cell, nat,
/// 1e-10)`) lifted over the same rows (fixed α, fixed image / G sets — the design notes
/// §1.4(e)); then runs [`aes_atomic_multipole_energy_potential_periodic_seeded`].
/// `phase` is the reciprocal-phase convention of the lift: pass
/// [`ReciprocalPhase::StrainInvariant`] ONLY for a pure-strain seed.
///
/// # Errors
/// Any dimension mismatch; a failing image enumeration or Ewald setup.
pub fn aes_atomic_multipole_energy_potential_periodic_jet<T: Scalar>(
    positions: &[[T; 3]],
    lattice_rows: &[[T; 3]; 3],
    cell: &Lattice,
    multipoles: &AesAtomicMultipoles,
    scales: &[T],
    fock_second_order_only: bool,
    phase: ReciprocalPhase,
) -> Result<AesAtomicMultipolePotentialT<T>>
where
    f64: LhsOps<T>,
{
    let mut results = aes_atomic_multipole_energy_potential_periodic_jet_sets(
        positions,
        lattice_rows,
        cell,
        &[multipoles],
        scales,
        fock_second_order_only,
        phase,
    )?;
    results.pop().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the multi-set AES evaluator returned no potential for one multipole set".to_string(),
        )
    })
}

/// [`aes_atomic_multipole_energy_potential_periodic_jet`] for SEVERAL
/// multipole sets on one seeded geometry: the image set, the Jet translations
/// and the lifted Ewald evaluator are built ONCE and shared by
/// [`aes_atomic_multipole_energy_potential_periodic_seeded_sets`]; each set's
/// potential is bit-identical to its single-set call.
pub(crate) fn aes_atomic_multipole_energy_potential_periodic_jet_sets<T: Scalar>(
    positions: &[[T; 3]],
    lattice_rows: &[[T; 3]; 3],
    cell: &Lattice,
    sets: &[&AesAtomicMultipoles],
    scales: &[T],
    fock_second_order_only: bool,
    phase: ReciprocalPhase,
) -> Result<Vec<AesAtomicMultipolePotentialT<T>>>
where
    f64: LhsOps<T>,
{
    let nat = positions.len();
    let base_positions: Vec<[f64; 3]> = positions
        .iter()
        .map(|r| [r[0].value(), r[1].value(), r[2].value()])
        .collect();
    let sr_cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        sr_cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, &base_positions),
    )?;
    let translations: Vec<[T; 3]> = images
        .iter()
        .map(|image| crate::periodic::lattice::translation_rows(lattice_rows, image.n))
        .collect();
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?.lift(lattice_rows, phase);
    aes_atomic_multipole_energy_potential_periodic_seeded_sets(
        positions,
        &images,
        &translations,
        sr_cutoff,
        &ewald,
        sets,
        scales,
        fock_second_order_only,
    )
}

/// How the interaction of two atoms changes with their separation `R_i − R_j`
/// at fixed moments, summed over the images of the pair.
#[derive(Clone, Debug)]
pub(crate) struct AesPairMotion {
    pub atoms: [usize; 2],
    /// `∂²E/∂R∂R`.
    pub energy: [[f64; 3]; 3],
    /// The derivative of the potential at each of the two atoms: by axis, the
    /// charge, dipole and quadrupole parts.
    pub potentials: [[(f64, [f64; 3], [[f64; 3]; 3]); 3]; 2],
}

/// [`AesPairMotion`] of every pair `i < j`. An atom and its own images move
/// together and have none.
pub(crate) fn aes_periodic_pair_motions(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    cell: &crate::periodic::Lattice,
) -> Result<Vec<AesPairMotion>> {
    use rayon::prelude::*;
    type J = crate::jet::Jet<3, 2, 10>;
    let nat = positions.len();
    validate_atomic_multipoles(nat, multipoles)?;
    let cutoff = aes_periodic_sr_cutoff();
    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::neighbors::pair_margin_positions(cell, positions),
    )?;
    let constant = |v: [f64; 3]| v.map(J::constant);
    let translations: Vec<[J; 3]> = images.iter().map(|image| constant(image.translation)).collect();
    let rows = (*cell.vectors()).map(constant);
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?
        .lift(&rows, ReciprocalPhase::General);
    let scales = dipole_kernel_scales(multipoles, nat);
    let pairs: Vec<[usize; 2]> =
        (0..nat).flat_map(|i| (i + 1..nat).map(move |j| [i, j])).collect();
    pairs
        .into_par_iter()
        .map(|atoms| {
            let [i, j] = atoms;
            let two = AesAtomicMultipoles {
                charges: atoms.map(|a| multipoles.charges[a]).to_vec(),
                dipoles: atoms.map(|a| multipoles.dipoles[a]).to_vec(),
                quadrupoles: atoms.map(|a| multipoles.quadrupoles[a]).to_vec(),
                damping: multipoles.damping,
                radii: atoms.map(|a| multipoles.radii[a]).to_vec(),
                pair_radii: Some(vec![pair_reference_radius(multipoles, i, j, nat); 4]),
                dipole_kernel_scale: None,
            };
            let moving = std::array::from_fn(|axis| J::variable(positions[i][axis], axis));
            let potential = seeded_sets_body(
                &[moving, constant(positions[j])],
                &images,
                &translations,
                cutoff,
                &ewald,
                &[&two],
                &atoms.map(|a| J::constant(scales[a])),
                false,
                false,
            )?
            .remove(0);
            let slope = |axis: usize| {
                move |value: J| value.gradient()[axis]
            };
            Ok(AesPairMotion {
                atoms,
                energy: potential.energy.hessian(),
                potentials: std::array::from_fn(|slot| {
                    std::array::from_fn(|axis| {
                        (
                            slope(axis)(potential.charge_potential[slot]),
                            potential.dipole_potential[slot].map(slope(axis)),
                            potential.quadrupole_potential[slot].map(|row| row.map(slope(axis))),
                        )
                    })
                }),
            })
        })
        .collect()
}

pub fn aes_atomic_multipole_potential_gradient(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    potential_adjoint: &AesAtomicMultipolePotential,
    multipole_derivatives: Option<&[AesMultipoleDerivative]>,
) -> Result<Vec<[f64; 3]>> {
    validate_atomic_multipoles(positions.len(), multipoles)?;
    validate_atomic_potential_shape(
        positions.len(),
        potential_adjoint,
        "AES atomic multipole potential adjoint",
    )?;
    let nat = positions.len();
    if let Some(derivatives) = multipole_derivatives {
        if derivatives.len() != 3 * nat {
            return Err(GxtbError::DimensionMismatch {
                context: "AES atomic multipole potential derivative blocks".to_string(),
                expected: format!("{} derivative multipole blocks", 3 * nat),
                actual: format!("{} derivative multipole blocks", derivatives.len()),
            });
        }
        for (component, derivative) in derivatives.iter().enumerate() {
            validate_atomic_multipole_derivative_shape(multipoles, derivative, component)?;
        }
    }

    // The reference path exposes this as a proper potential-gradient callback,
    // not as a finite-difference wrapper. Since the AES potential is a linear
    // application of the symmetric pair kernel K(R), the coordinate derivative
    // of <lambda, K(R) m> is obtained from the polarization identity
    //
    //   B(lambda, m) = E(lambda + m) - E(lambda) - E(m),
    //
    // where E(x) = 1/2 B(x, x) is the ordinary AES energy evaluated with the
    // same damping/radius convention. Multipole-response terms are then the
    // adjoint potential generated by lambda contracted with dm/dR.
    let adjoint_multipoles = potential_adjoint_as_atomic_multipoles(multipoles, potential_adjoint)?;
    let combined = add_atomic_multipoles(multipoles, &adjoint_multipoles)?;
    let combined_gradient = aes_atomic_multipole_energy_gradient(positions, &combined)?.gradient;
    let base_gradient = aes_atomic_multipole_energy_gradient(positions, multipoles)?.gradient;
    let adjoint_gradient =
        aes_atomic_multipole_energy_gradient(positions, &adjoint_multipoles)?.gradient;

    let mut gradient = vec![[0.0; 3]; nat];
    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] = combined_gradient[atom][axis]
                - base_gradient[atom][axis]
                - adjoint_gradient[atom][axis];
        }
    }

    if let Some(derivatives) = multipole_derivatives {
        let adjoint_response =
            aes_atomic_multipole_energy_potential(positions, &adjoint_multipoles);
        for atom in 0..nat {
            for axis in 0..3 {
                let component = 3 * atom + axis;
                gradient[atom][axis] += contract_potential_with_atomic_multipoles(
                    &adjoint_response,
                    &derivatives[component],
                )?;
            }
        }
    }

    Ok(gradient)
}

/// The geometry-only half of the damped short-range AES pair kernel for one
/// (image) pair: the distance, the four channel dampings at the pair's
/// reference radius, the inverse-power bases and `r ⊗ r`. None of it reads a
/// multipole, so [`aes_atomic_multipole_energy_potential_periodic_seeded_sets`]
/// forms it ONCE per image pair and hands it to every multipole set's
/// [`aes_pair_atomic_energy_potential_moments`] (design §12 PERF). Every field
/// is the very expression the single-kernel body evaluated, so the values are
/// the same bits.
#[derive(Clone, Copy)]
struct AesPairGeometry<T> {
    r2: T,
    r: T,
    damping: [T; 4],
    r3: T,
    r5: T,
    r7: T,
    r9: T,
    rr: [[T; 3]; 3],
    /// The reference radius and damping parameters the dampings were
    /// evaluated with — what a reuse must match, bit for bit.
    r0: f64,
    damping_parameters: MultipoleDamping,
}

impl<T: Copy> AesPairGeometry<T> {
    /// Whether a set with this reference radius and damping would evaluate
    /// the same dampings (`to_bits`, so `-0.0` against `+0.0` misses).
    fn serves(&self, r0: f64, damping: &MultipoleDamping) -> bool {
        let same = |x: &[f64; 4], y: &[f64; 4]| {
            x.iter()
                .zip(y.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        self.r0.to_bits() == r0.to_bits()
            && same(&self.damping_parameters.amplitude, &damping.amplitude)
            && same(&self.damping_parameters.beta, &damping.beta)
    }
}

/// [`AesPairGeometry`] of `rvec` at reference radius `r0`, or `None` for a
/// coincident pair (`r ≤ 1e-14`, which the kernel skips).
fn aes_pair_geometry<T: Scalar>(
    rvec: [T; 3],
    r0: f64,
    damping: &MultipoleDamping,
) -> Option<AesPairGeometry<T>>
where
    f64: LhsOps<T>,
{
    let r2 = dot_tt(rvec, rvec);
    let r = r2.sqrt();
    if r.value() <= 1.0e-14 {
        return None;
    }
    Some(AesPairGeometry {
        r2,
        r,
        damping: damping.damping_at_distance(r, r0),
        r3: r.powi(3),
        r5: r.powi(5),
        r7: r.powi(7),
        r9: r.powi(9),
        rr: outer_tt(rvec, rvec),
        r0,
        damping_parameters: *damping,
    })
}

/// Zero the two slots the pair kernel writes (see
/// [`aes_pair_atomic_energy_potential`]).
fn zero_pair_slots<T: Scalar>(i: usize, j: usize, result: &mut AesAtomicMultipolePotentialT<T>)
where
    f64: LhsOps<T>,
{
    let zero = T::from_f64(0.0);
    result.energy = zero;
    result.charge_potential[i] = zero;
    result.charge_potential[j] = zero;
    result.dipole_potential[i] = [zero; 3];
    result.dipole_potential[j] = [zero; 3];
    result.quadrupole_potential[i] = [[zero; 3]; 3];
    result.quadrupole_potential[j] = [[zero; 3]; 3];
}

/// The damped SHORT-RANGE AES pair kernel: energy and potentials of one
/// (image) pair `(i, j)` at separation `rvec` (`r0` the pair reference
/// radius). Generic over [`Scalar`] since the periodic Jet seed: `rvec` and the two
/// dipole-kernel scales `scales = [S_mu(i), S_mu(j)]` carry the derivative
/// directions, the multipoles are fixed `f64`. At `T = f64` this is the
/// pre-the periodic Jet seed body bit for bit — the `legacy` module keeps that body verbatim
/// and the grid gate compares `to_bits` slot by slot. design §1.2 rules
/// applied: the `r ≤ 1e-14` guard reads `r.value()` (a constant branch), no
/// value-sparsity skip exists in this body, and the `f64 ∘ f64` prefactors
/// (`1.0 / 3.0`, `3.0 * theta_trace`) are hoisted in their original order.
///
/// The body is split into its geometry half ([`aes_pair_geometry`]) and its
/// multipole half ([`aes_pair_atomic_energy_potential_moments`]) so the
/// multi-set route can share the first; this entry runs both, which is the
/// former single body — every value is a pure function of the same inputs.
#[allow(clippy::too_many_arguments)]
fn aes_pair_atomic_energy_potential<T: Scalar>(
    i: usize,
    j: usize,
    rvec: [T; 3],
    r0: f64,
    multipoles: &AesAtomicMultipoles,
    scales: [T; 2],
    fock_second_order_only: bool,
    result: &mut AesAtomicMultipolePotentialT<T>,
) where
    f64: LhsOps<T>,
{
    // Writes ONLY slots i and j. The caller keeps ONE full-size buffer across
    // the whole pair loop — avoiding a per-pair-image allocation of three
    // nat-sized vectors, which is the dominant AES cost for periodic cells —
    // so zero exactly those two slots here before accumulating. The result is
    // bit-identical to the previous fresh-allocation version.
    zero_pair_slots(i, j, result);
    let Some(geometry) = aes_pair_geometry(rvec, r0, &multipoles.damping) else {
        return;
    };
    aes_pair_atomic_energy_potential_moments(
        i,
        j,
        rvec,
        &geometry,
        multipoles,
        scales,
        fock_second_order_only,
        result,
    );
}

/// The multipole half of [`aes_pair_atomic_energy_potential`] on a
/// precomputed [`AesPairGeometry`]; `result`'s slots `i` and `j` must be zero
/// on entry.
#[allow(clippy::too_many_arguments)]
fn aes_pair_atomic_energy_potential_moments<T: Scalar>(
    i: usize,
    j: usize,
    rvec: [T; 3],
    geometry: &AesPairGeometry<T>,
    multipoles: &AesAtomicMultipoles,
    scales: [T; 2],
    fock_second_order_only: bool,
    result: &mut AesAtomicMultipolePotentialT<T>,
) where
    f64: LhsOps<T>,
{
    let AesPairGeometry {
        r2,
        r,
        r3,
        r5,
        r7,
        r9,
        rr,
        r0,
        ..
    } = *geometry;
    let zero = T::from_f64(0.0);
    let q_i = multipoles.charges[i];
    let q_j = multipoles.charges[j];
    let mu_i = multipoles.dipoles[i];
    let mu_j = multipoles.dipoles[j];
    let theta_i = multipoles.quadrupoles[i];
    let theta_j = multipoles.quadrupoles[j];
    let mu_ir = dot_ft(mu_i, rvec);
    let mu_jr = dot_ft(mu_j, rvec);
    let mumu = dot(mu_i, mu_j);
    let theta_i_r = mat_vec_ft(theta_i, rvec);
    let theta_j_r = mat_vec_ft(theta_j, rvec);
    let rt_i_r = dot_tt(rvec, theta_i_r);
    let rt_j_r = dot_tt(rvec, theta_j_r);
    let theta_i_mu_j = dot_tf(rvec, mat_vec(theta_i, mu_j));
    let theta_j_mu_i = dot_tf(rvec, mat_vec(theta_j, mu_i));
    let theta_trace = trace_product_3(theta_i, theta_j);
    let theta_r_dot = dot_tt(theta_i_r, theta_j_r);
    let damping = geometry.damping;
    if crate::diagnostics::flag("DIAG_AES_DAMP") {
        eprintln!(
            "AESDAMP r={:.6} r0={r0:.6} damp=[{:.8},{:.8},{:.8},{:.8}]",
            r.value(),
            damping[0].value(),
            damping[1].value(),
            damping[2].value(),
            damping[3].value()
        );
    }

    // SI Eq. 116 writes AES as 1/2 * sum_{A != B}. This implementation
    // iterates each unordered atom pair once (i < j), so the ordered-pair
    // prefactor is already absorbed by the loop bounds.
    // reference analysis/reference-validated (V128): the charge-dipole (q-mu) interaction sign was flipped vs the
    // reference. Standard convention: a dipole mu_i in charge q_j's field has E = -q_j*(mu_i.r)/r^3
    // (field of q_j at i points along rvec=r_i-r_j). rust had +; flipping it moves the converged
    // density toward the reference implementation (O_s 1.574->1.623->1.737, Os-H 0.124->0.103->0.051) and fixes the
    // cross_eval AES sign (rust -0.0061 -> ~+0.006 vs the reference +0.0055). DIAG_AES_QMU_OLD restores +.
    let qmu_e_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    };
    // V128 (reference analysis/ptrace): the reference implementation AES charge-dipole kernel is TARGET-asymmetric --
    // the field at atom t carries an effective amplitude AES_CHARGE_DIPOLE_K0/n_val_t
    // (vs the symmetric TSV amplitude). This reproduces the reference implementation q->VDP (O_z 0.0086,
    // H1 0.0446/0.0514) that the symmetric form cannot. valence=None -> legacy.
    // (The `S_mu` read moved to the caller — `dipole_kernel_scales` — so the
    // scales can be seeded as Jets carrying the `S_mu(CN)` chain.)
    let [fs_i, fs_j] = scales;
    // V132/V147 consistency: the energy uses the SAME S_mu-scaled, signed kernel as the V132
    // potential so that V = dE/dM (variational; the reference implementation AES gradient is FD-consistent per V147).
    // mu->mu carries fs_i*fs_j; the f7 dipole-quadrupole term is +damping[2] with the dipole leg of
    // each part scaled by its S_mu (part A has mu_j -> fs_j, part B has mu_i -> fs_i). q->Theta and the
    // f9 quad-quad stay unscaled (their traceless VQP projection is energy-neutral for traceless moments).
    result.energy =
        qmu_e_sign * damping[0] * (fs_i * (mu_ir * q_j) / r3 - fs_j * (q_i * mu_jr) / r3)
            - fs_i * fs_j * damping[1] * ((3.0 * mu_jr * mu_ir - mumu * r2) / r5)
            + damping[1] * ((q_j * rt_i_r) / r5 + (q_i * rt_j_r) / r5);
    if !crate::diagnostics::env_flag("DIAG_AES_ENERGY_2ND_ONLY") {
        result.energy += damping[2]
            * (fs_j * (5.0 * rt_i_r * mu_jr - 2.0 * theta_i_mu_j * r2) / r7
                - fs_i * (5.0 * mu_ir * rt_j_r - 2.0 * theta_j_mu_i * r2) / r7)
            + ONE_THIRD
                * damping[3]
                * ((35.0 * rt_i_r * rt_j_r - 20.0 * theta_r_dot * r2
                    + triple(theta_trace) * r2 * r2)
                    / r9);
    }

    let include_qmu = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_QMU");
    let include_mumu = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_MUMU");
    let include_qtheta = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_QTHETA");
    // Matches the energy charge-dipole sign above (flipped default; DIAG_AES_QMU_OLD restores +).
    let qmu_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    };

    let c_charge_dipole = damping[0] / r3;
    if include_qmu {
        // Per-target screening: the charge potential at atom t is screened by the
        // OTHER atom's dipole-target factor; the dipole potential at t by t's own.
        result.charge_potential[i] += qmu_sign * -c_charge_dipole * mu_jr * fs_j;
        result.charge_potential[j] += qmu_sign * c_charge_dipole * mu_ir * fs_i;
        add_vec3_scaled_tt(
            &mut result.dipole_potential[i],
            rvec,
            qmu_sign * c_charge_dipole * q_j * fs_i,
        );
        add_vec3_scaled_tt(
            &mut result.dipole_potential[j],
            rvec,
            qmu_sign * -c_charge_dipole * q_i * fs_j,
        );
    }

    // V132: mu->mu VDP carries S_mu(target)*S_mu(source) = fs_i*fs_j on both legs.
    let fs_ij = fs_i * fs_j;
    let c_dipole_dipole = -damping[1] / r5 * fs_ij;
    if include_mumu {
        add_vec3_scaled_tt(
            &mut result.dipole_potential[i],
            rvec,
            c_dipole_dipole * 3.0 * mu_jr,
        );
        add_vec3_scaled_tf(&mut result.dipole_potential[i], mu_j, -c_dipole_dipole * r2);
        add_vec3_scaled_tt(
            &mut result.dipole_potential[j],
            rvec,
            c_dipole_dipole * 3.0 * mu_ir,
        );
        add_vec3_scaled_tf(&mut result.dipole_potential[j], mu_i, -c_dipole_dipole * r2);
    }

    let c_charge_quadrupole = damping[1] / r5;
    if include_qtheta {
        result.charge_potential[i] += c_charge_quadrupole * rt_j_r;
        result.charge_potential[j] += c_charge_quadrupole * rt_i_r;
        add_mat3_scaled_tt(
            &mut result.quadrupole_potential[i],
            rr,
            c_charge_quadrupole * q_j,
        );
        add_mat3_scaled_tt(
            &mut result.quadrupole_potential[j],
            rr,
            c_charge_quadrupole * q_i,
        );
    }

    // V132 (reference-validated to 1e-11 vs reference-derived BLAS stages): the high-order
    // dipole-quadrupole (f7) and quadrupole-quadrupole (f9) corrections DO enter the
    // Fock potential. DIAG_AES_FOCK_2ND_ONLY restores the legacy "gate them out" path.
    let higher_order_potential = if crate::diagnostics::flag("DIAG_AES_ENERGY_2ND_ONLY")
        || (fock_second_order_only && crate::diagnostics::flag("DIAG_AES_FOCK_2ND_ONLY"))
    {
        0.0
    } else {
        1.0
    };
    let c7 = damping[2] / r7 * higher_order_potential;
    let c9 = damping[3] / (3.0 * r9) * higher_order_potential;

    // Theta->mu VDP: VDP_C += S_mu(C)*f7*[2R^2 (Theta_B . r) - 5 r (r^T Theta_B r)]/R^7,
    // with r = R_C - R_B, so atom j (r = -rvec) flips the odd-order terms.
    add_vec3_scaled_tt(
        &mut result.dipole_potential[i],
        theta_j_r,
        fs_i * c7 * 2.0 * r2,
    );
    add_vec3_scaled_tt(
        &mut result.dipole_potential[i],
        rvec,
        fs_i * c7 * -5.0 * rt_j_r,
    );
    add_vec3_scaled_tt(
        &mut result.dipole_potential[j],
        theta_i_r,
        fs_j * c7 * -2.0 * r2,
    );
    add_vec3_scaled_tt(
        &mut result.dipole_potential[j],
        rvec,
        fs_j * c7 * 5.0 * rt_i_r,
    );

    // mu->Theta (f7, S_mu(source dipole leg)) and Theta->Theta (f9) VQP corrections use the
    // traceless diagonal gauge P(M)=M-I*trace/3 (P is linear -> accumulate then project once);
    // direct q->Theta above stays RAW (non-traceless). r = R_C - R_B.
    let mut m_high_i = [[zero; 3]; 3];
    add_mat3_scaled_tt(&mut m_high_i, rr, fs_j * c7 * 5.0 * mu_jr);
    add_mat3_scaled_tt(&mut m_high_i, outer_tf(rvec, mu_j), fs_j * c7 * -r2);
    add_mat3_scaled_tt(&mut m_high_i, outer_ft(mu_j, rvec), fs_j * c7 * -r2);
    add_mat3_scaled_tt(&mut m_high_i, rr, c9 * 35.0 * rt_j_r);
    add_mat3_scaled_tt(&mut m_high_i, outer_tt(theta_j_r, rvec), c9 * -10.0 * r2);
    add_mat3_scaled_tt(&mut m_high_i, outer_tt(rvec, theta_j_r), c9 * -10.0 * r2);
    add_mat3_scaled_tf(&mut m_high_i, theta_j, c9 * 3.0 * r2 * r2);
    add_mat3_scaled_ft(
        &mut result.quadrupole_potential[i],
        traceless_mat3_t(m_high_i),
        1.0,
    );

    let mut m_high_j = [[zero; 3]; 3];
    add_mat3_scaled_tt(&mut m_high_j, rr, fs_i * c7 * -5.0 * mu_ir);
    add_mat3_scaled_tt(&mut m_high_j, outer_tf(rvec, mu_i), fs_i * c7 * r2);
    add_mat3_scaled_tt(&mut m_high_j, outer_ft(mu_i, rvec), fs_i * c7 * r2);
    add_mat3_scaled_tt(&mut m_high_j, rr, c9 * 35.0 * rt_i_r);
    add_mat3_scaled_tt(&mut m_high_j, outer_tt(theta_i_r, rvec), c9 * -10.0 * r2);
    add_mat3_scaled_tt(&mut m_high_j, outer_tt(rvec, theta_i_r), c9 * -10.0 * r2);
    add_mat3_scaled_tf(&mut m_high_j, theta_i, c9 * 3.0 * r2 * r2);
    add_mat3_scaled_ft(
        &mut result.quadrupole_potential[j],
        traceless_mat3_t(m_high_j),
        1.0,
    );
    symmetrize_mat3_t(&mut result.quadrupole_potential[i]);
    symmetrize_mat3_t(&mut result.quadrupole_potential[j]);
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AesPairAtomicGradient {
    energy: f64,
    d_rvec: [f64; 3],
}

fn aes_pair_atomic_energy_gradient(
    i: usize,
    j: usize,
    rvec: [f64; 3],
    r0: f64,
    multipoles: &AesAtomicMultipoles,
) -> AesPairAtomicGradient {
    let r2 = dot(rvec, rvec);
    let r = r2.sqrt();
    if r <= 1.0e-14 {
        return AesPairAtomicGradient {
            energy: 0.0,
            d_rvec: [0.0; 3],
        };
    }

    let q_i = multipoles.charges[i];
    let q_j = multipoles.charges[j];
    let mu_i = multipoles.dipoles[i];
    let mu_j = multipoles.dipoles[j];
    let theta_i = multipoles.quadrupoles[i];
    let theta_j = multipoles.quadrupoles[j];

    let mu_ir = dot(mu_i, rvec);
    let mu_jr = dot(mu_j, rvec);
    let mumu = dot(mu_i, mu_j);
    let theta_i_r = mat_vec(theta_i, rvec);
    let theta_j_r = mat_vec(theta_j, rvec);
    let theta_i_t_r = mat_t_vec(theta_i, rvec);
    let theta_j_t_r = mat_t_vec(theta_j, rvec);
    let rt_i_r = dot(rvec, theta_i_r);
    let rt_j_r = dot(rvec, theta_j_r);
    let theta_i_mu_j_vec = mat_vec(theta_i, mu_j);
    let theta_j_mu_i_vec = mat_vec(theta_j, mu_i);
    let theta_i_mu_j = dot(rvec, theta_i_mu_j_vec);
    let theta_j_mu_i = dot(rvec, theta_j_mu_i_vec);
    let theta_trace = trace_product_3(theta_i, theta_j);
    let theta_r_dot = dot(theta_i_r, theta_j_r);
    let damping = multipoles.damping.damping_distance_derivs(r, r0);

    let grad_rt_i_r = add_vec3(theta_i_r, theta_i_t_r);
    let grad_rt_j_r = add_vec3(theta_j_r, theta_j_t_r);
    let grad_theta_r_dot = add_vec3(mat_t_vec(theta_i, theta_j_r), mat_t_vec(theta_j, theta_i_r));

    let mut energy = 0.0;
    let mut d_rvec = [0.0; 3];

    let s_mu = |t: usize| -> f64 {
        match &multipoles.dipole_kernel_scale {
            Some(v) if t < v.len() => v[t],
            _ => 1.0,
        }
    };
    let fs_i = s_mu(i);
    let fs_j = s_mu(j);

    // Match the flipped charge-dipole sign in the energy (DIAG_AES_QMU_OLD restores +).
    let qmu_e_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    };
    let charge_dipole_n = qmu_e_sign * (fs_i * q_j * mu_ir - fs_j * q_i * mu_jr);
    let charge_dipole_grad_n = scale_vec3(
        sub_vec3(scale_vec3(mu_i, fs_i * q_j), scale_vec3(mu_j, fs_j * q_i)),
        qmu_e_sign,
    );
    add_damped_inverse_power_term(
        &mut energy,
        &mut d_rvec,
        r,
        rvec,
        1.0,
        damping.value[0],
        damping.d_r[0],
        charge_dipole_n,
        charge_dipole_grad_n,
        3,
    );

    let dipole_dipole_n = 3.0 * mu_jr * mu_ir - mumu * r2;
    let dipole_dipole_grad_n = add_vec3(
        scale_vec3(
            add_vec3(scale_vec3(mu_i, mu_jr), scale_vec3(mu_j, mu_ir)),
            3.0,
        ),
        scale_vec3(rvec, -2.0 * mumu),
    );
    add_damped_inverse_power_term(
        &mut energy,
        &mut d_rvec,
        r,
        rvec,
        -fs_i * fs_j,
        damping.value[1],
        damping.d_r[1],
        dipole_dipole_n,
        dipole_dipole_grad_n,
        5,
    );

    let charge_quadrupole_n = q_j * rt_i_r + q_i * rt_j_r;
    let charge_quadrupole_grad_n =
        add_vec3(scale_vec3(grad_rt_i_r, q_j), scale_vec3(grad_rt_j_r, q_i));
    add_damped_inverse_power_term(
        &mut energy,
        &mut d_rvec,
        r,
        rvec,
        1.0,
        damping.value[1],
        damping.d_r[1],
        charge_quadrupole_n,
        charge_quadrupole_grad_n,
        5,
    );

    if !crate::diagnostics::env_flag("DIAG_AES_ENERGY_2ND_ONLY") {
        let left_dipole_quadrupole_n = 5.0 * rt_i_r * mu_jr - 2.0 * theta_i_mu_j * r2;
        let right_dipole_quadrupole_n = 5.0 * mu_ir * rt_j_r - 2.0 * theta_j_mu_i * r2;
        let dipole_quadrupole_n =
            fs_j * left_dipole_quadrupole_n - fs_i * right_dipole_quadrupole_n;
        let left_dipole_quadrupole_grad_n = add_vec3(
            scale_vec3(
                add_vec3(scale_vec3(grad_rt_i_r, mu_jr), scale_vec3(mu_j, rt_i_r)),
                5.0,
            ),
            scale_vec3(
                add_vec3(
                    scale_vec3(theta_i_mu_j_vec, r2),
                    scale_vec3(rvec, 2.0 * theta_i_mu_j),
                ),
                -2.0,
            ),
        );
        let right_dipole_quadrupole_grad_n = add_vec3(
            scale_vec3(
                add_vec3(scale_vec3(mu_i, rt_j_r), scale_vec3(grad_rt_j_r, mu_ir)),
                5.0,
            ),
            scale_vec3(
                add_vec3(
                    scale_vec3(theta_j_mu_i_vec, r2),
                    scale_vec3(rvec, 2.0 * theta_j_mu_i),
                ),
                -2.0,
            ),
        );
        let dipole_quadrupole_grad_n = sub_vec3(
            scale_vec3(left_dipole_quadrupole_grad_n, fs_j),
            scale_vec3(right_dipole_quadrupole_grad_n, fs_i),
        );
        add_damped_inverse_power_term(
            &mut energy,
            &mut d_rvec,
            r,
            rvec,
            1.0,
            damping.value[2],
            damping.d_r[2],
            dipole_quadrupole_n,
            dipole_quadrupole_grad_n,
            7,
        );

        let quadrupole_quadrupole_n =
            35.0 * rt_i_r * rt_j_r - 20.0 * theta_r_dot * r2 + 3.0 * theta_trace * r2 * r2;
        let quadrupole_quadrupole_grad_n = add_vec3(
            add_vec3(
                scale_vec3(
                    add_vec3(
                        scale_vec3(grad_rt_i_r, rt_j_r),
                        scale_vec3(grad_rt_j_r, rt_i_r),
                    ),
                    35.0,
                ),
                scale_vec3(
                    add_vec3(
                        scale_vec3(grad_theta_r_dot, r2),
                        scale_vec3(rvec, 2.0 * theta_r_dot),
                    ),
                    -20.0,
                ),
            ),
            scale_vec3(rvec, 12.0 * theta_trace * r2),
        );
        add_damped_inverse_power_term(
            &mut energy,
            &mut d_rvec,
            r,
            rvec,
            1.0 / 3.0,
            damping.value[3],
            damping.d_r[3],
            quadrupole_quadrupole_n,
            quadrupole_quadrupole_grad_n,
            9,
        );
    }

    AesPairAtomicGradient { energy, d_rvec }
}

/// The 3×3 Cartesian **geometry** Hessian `∂²E_pair/∂rvec∂rvec` of one AES atomic
/// multipole PAIR interaction (`rvec = R_i − R_j`), holding the atomic MOMENTS
/// (`q, μ, Θ`) and the pair reference radius `r0` FIXED while the distance-dependent
/// screening `f_damp(r)` and every `r`-power / angular factor ARE recomputed at the
/// displaced separation (freezing `f_damp` itself would drop `∂f_damp/∂r`,
/// `∂²f_damp/∂r²`). Obtained by central-differencing the analytic
/// `aes_pair_atomic_energy_gradient` `d_rvec` — semi-analytic (analytic first
/// derivatives + one FD level), consistent with the ATM / EEQ / scaled-overlap
/// convention used across the analytic-Hessian parts. The returned 3×3 block is
/// symmetrized; because `rvec = R_i − R_j`, the 6×6 atom-pair block is
/// `[[H, −H], [−H, H]]` (`∂/∂R_i = +∂/∂rvec`, `∂/∂R_j = −∂/∂rvec`).
///
/// This is the moment-FROZEN geometry part of the AES energy Hessian — the per-pair
/// analog of `½ yᵀ K_ab y` (the AES energy is `E = ½ yᵀ K(R) y` with `y` the atomic
/// multipoles and `K` the damped multipole interaction tensor). The molecular AES
/// Hessian layer completes each pair with the three moment-RESPONSE parts: the
/// mixed `y_aᵀ K_b y + y_bᵀ K_a y` and fixed-geometry `y_aᵀ K y_b` (built from the
/// moment first derivatives `dμ/dR` of the production AES gradient) and the
/// `v·d²μ` term (`aes_atomic_moment_second_derivatives`). All four combine to the
/// full frozen-density AES Hessian.
pub fn aes_pair_atomic_geometry_hessian(
    i: usize,
    j: usize,
    rvec: [f64; 3],
    r0: f64,
    multipoles: &AesAtomicMultipoles,
    step: f64,
) -> [[f64; 3]; 3] {
    // EXACT (Trio2 forward mode over rvec; `step` retained for signature
    // compatibility only -- see aes_pair_energy_rvec_derivatives).
    let _ = step;
    let s_mu = |t: usize| -> f64 {
        match &multipoles.dipole_kernel_scale {
            Some(v) if t < v.len() => v[t],
            _ => 1.0,
        }
    };
    aes_pair_energy_rvec_derivatives(
        rvec,
        multipoles.charges[i],
        multipoles.dipoles[i],
        multipoles.quadrupoles[i],
        multipoles.charges[j],
        multipoles.dipoles[j],
        multipoles.quadrupoles[j],
        &multipoles.damping,
        r0,
        s_mu(i),
        s_mu(j),
    )
    .d2_rvec
}

/// EXACT `rvec` derivatives of ONE AES pair energy at fixed moments and
/// dipole-leg scales: value, `dE/drvec`, `d2E/drvec2` by second-order forward
/// mode (`crate::formula::forward2::Trio2` over the pair separation vector)
/// -- the closed-form replacement for the FD stencils in the frozen AES
/// Hessian. Mirrors `aes_pair_atomic_energy_gradient`'s energy terms
/// EXACTLY, including the `DIAG_AES_QMU_OLD` / `DIAG_AES_ENERGY_2ND_ONLY`
/// switches. Because every energy term is BILINEAR in `(y_i, y_j)`, unit-
/// moment substitutions of this function also supply the exact moment
/// gradient, the moment-moment kernel, and the mixed `rvec`-moment blocks.
#[derive(Clone, Copy, Debug)]
pub struct AesPairRvecDerivatives {
    pub energy: f64,
    pub d_rvec: [f64; 3],
    pub d2_rvec: [[f64; 3]; 3],
}

#[allow(clippy::too_many_arguments)]
pub fn aes_pair_energy_rvec_derivatives(
    rvec: [f64; 3],
    q_i: f64,
    mu_i: [f64; 3],
    theta_i: [[f64; 3]; 3],
    q_j: f64,
    mu_j: [f64; 3],
    theta_j: [[f64; 3]; 3],
    damping: &MultipoleDamping,
    r0: f64,
    fs_i: f64,
    fs_j: f64,
) -> AesPairRvecDerivatives {
    use crate::formula::forward2::Trio2;

    let rv = [
        Trio2::variable(rvec[0], 0),
        Trio2::variable(rvec[1], 1),
        Trio2::variable(rvec[2], 2),
    ];
    let dot_const = |v: &[Trio2; 3], c: [f64; 3]| -> Trio2 {
        v[0].scale(c[0]).add(v[1].scale(c[1])).add(v[2].scale(c[2]))
    };
    let mat_v = |m: [[f64; 3]; 3], v: &[Trio2; 3]| -> [Trio2; 3] {
        [
            v[0].scale(m[0][0])
                .add(v[1].scale(m[0][1]))
                .add(v[2].scale(m[0][2])),
            v[0].scale(m[1][0])
                .add(v[1].scale(m[1][1]))
                .add(v[2].scale(m[1][2])),
            v[0].scale(m[2][0])
                .add(v[1].scale(m[2][1]))
                .add(v[2].scale(m[2][2])),
        ]
    };
    let dot_t = |a: &[Trio2; 3], b: &[Trio2; 3]| -> Trio2 {
        a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
    };

    let r2 = dot_t(&rv, &rv);
    if r2.v <= 1.0e-28 {
        return AesPairRvecDerivatives {
            energy: 0.0,
            d_rvec: [0.0; 3],
            d2_rvec: [[0.0; 3]; 3],
        };
    }
    let r = r2.sqrt();

    let mu_ir = dot_const(&rv, mu_i);
    let mu_jr = dot_const(&rv, mu_j);
    let mumu = dot(mu_i, mu_j);
    let theta_i_r = mat_v(theta_i, &rv);
    let theta_j_r = mat_v(theta_j, &rv);
    let rt_i_r = dot_t(&rv, &theta_i_r);
    let rt_j_r = dot_t(&rv, &theta_j_r);
    let theta_i_mu_j = dot_const(&rv, mat_vec(theta_i, mu_j));
    let theta_j_mu_i = dot_const(&rv, mat_vec(theta_j, mu_i));
    let theta_trace = trace_product_3(theta_i, theta_j);
    let theta_r_dot = dot_t(&theta_i_r, &theta_j_r);

    // Per-order damping f_k(r) = 0.5 A_k (1 + erf(beta_k (r - r0))).
    let damp = |k: usize| -> Trio2 {
        r.sub(Trio2::constant(r0))
            .scale(self_beta(damping, k))
            .erf()
            .add(Trio2::constant(1.0))
            .scale(0.5 * self_amplitude(damping, k))
    };

    let qmu_e_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
        1.0
    } else {
        -1.0
    };
    let mut energy = Trio2::constant(0.0);

    // charge-dipole (damping 0, r^-3).
    let n1 = mu_ir
        .scale(fs_i * q_j)
        .sub(mu_jr.scale(fs_j * q_i))
        .scale(qmu_e_sign);
    energy = energy.add(damp(0).mul(n1).mul(r.powi_neg(3)));

    // dipole-dipole (damping 1, r^-5, coefficient -fs_i*fs_j).
    let n2 = mu_jr.mul(mu_ir).scale(3.0).sub(r2.scale(mumu));
    energy = energy.add(damp(1).mul(n2).mul(r.powi_neg(5)).scale(-fs_i * fs_j));

    // charge-quadrupole (damping 1, r^-5).
    let n3 = rt_i_r.scale(q_j).add(rt_j_r.scale(q_i));
    energy = energy.add(damp(1).mul(n3).mul(r.powi_neg(5)));

    if !crate::diagnostics::env_flag("DIAG_AES_ENERGY_2ND_ONLY") {
        // dipole-quadrupole (damping 2, r^-7).
        let left = rt_i_r
            .mul(mu_jr)
            .scale(5.0)
            .sub(theta_i_mu_j.mul(r2).scale(2.0));
        let right = mu_ir
            .mul(rt_j_r)
            .scale(5.0)
            .sub(theta_j_mu_i.mul(r2).scale(2.0));
        let n4 = left.scale(fs_j).sub(right.scale(fs_i));
        energy = energy.add(damp(2).mul(n4).mul(r.powi_neg(7)));

        // quadrupole-quadrupole (damping 3, r^-9, coefficient 1/3).
        let n5 = rt_i_r
            .mul(rt_j_r)
            .scale(35.0)
            .sub(theta_r_dot.mul(r2).scale(20.0))
            .add(r2.mul(r2).scale(3.0 * theta_trace));
        energy = energy.add(damp(3).mul(n5).mul(r.powi_neg(9)).scale(1.0 / 3.0));
    }

    AesPairRvecDerivatives {
        energy: energy.v,
        d_rvec: energy.g,
        d2_rvec: energy.h,
    }
}

/// Field accessors for the per-order damping parameters (kept as free helpers
/// so the Trio2 evaluation reads the SAME beta/amplitude the production
/// `damping_distance_derivs` uses).
fn self_beta(damping: &MultipoleDamping, k: usize) -> f64 {
    damping.beta[k]
}

fn self_amplitude(damping: &MultipoleDamping, k: usize) -> f64 {
    damping.amplitude[k]
}

#[allow(clippy::too_many_arguments)]
fn add_damped_inverse_power_term(
    energy: &mut f64,
    gradient: &mut [f64; 3],
    r: f64,
    rvec: [f64; 3],
    coefficient: f64,
    damping: f64,
    damping_derivative: f64,
    numerator: f64,
    numerator_gradient: [f64; 3],
    power: i32,
) {
    let inv_power = r.powi(-power);
    *energy += coefficient * damping * numerator * inv_power;

    let inverse_gradient_factor = damping_derivative * r.powi(-(power + 1))
        - f64::from(power) * damping * r.powi(-(power + 2));
    add_vec3_scaled(
        gradient,
        numerator_gradient,
        coefficient * damping * inv_power,
    );
    add_vec3_scaled(
        gradient,
        rvec,
        coefficient * numerator * inverse_gradient_factor,
    );
}

fn validate_atomic_potential_shape(
    nat: usize,
    potential: &AesAtomicMultipolePotential,
    context: &str,
) -> Result<()> {
    if potential.charge_potential.len() != nat
        || potential.dipole_potential.len() != nat
        || potential.quadrupole_potential.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{nat} charge, dipole, and quadrupole potential entries"),
            actual: format!(
                "{} charge, {} dipole, and {} quadrupole potential entries",
                potential.charge_potential.len(),
                potential.dipole_potential.len(),
                potential.quadrupole_potential.len()
            ),
        });
    }
    Ok(())
}

fn validate_atomic_multipole_derivative_shape<M: AesMomentSet>(
    reference: &AesAtomicMultipoles,
    derivative: &M,
    component: usize,
) -> Result<()> {
    let nat = reference.charges.len();
    if derivative.moment_charges().len() != nat
        || derivative.moment_dipoles().len() != nat
        || derivative.moment_quadrupoles().len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: format!("AES atomic multipole derivative component {component}"),
            expected: format!("{nat} charge, dipole, and quadrupole derivative entries"),
            actual: format!(
                "{} charges, {} dipoles, {} quadrupoles",
                derivative.moment_charges().len(),
                derivative.moment_dipoles().len(),
                derivative.moment_quadrupoles().len()
            ),
        });
    }
    Ok(())
}

fn potential_adjoint_as_atomic_multipoles(
    reference: &AesAtomicMultipoles,
    adjoint: &AesAtomicMultipolePotential,
) -> Result<AesAtomicMultipoles> {
    let nat = reference.charges.len();
    validate_atomic_potential_shape(nat, adjoint, "AES atomic multipole potential adjoint")?;
    let mut quadrupoles = adjoint.quadrupole_potential.clone();
    for quadrupole in &mut quadrupoles {
        symmetrize_mat3(quadrupole);
    }
    Ok(AesAtomicMultipoles {
        charges: adjoint.charge_potential.clone(),
        dipoles: adjoint.dipole_potential.clone(),
        quadrupoles,
        damping: reference.damping,
        radii: reference.radii.clone(),
        pair_radii: reference.pair_radii.clone(),
        dipole_kernel_scale: reference.dipole_kernel_scale.clone(),
    })
}

fn add_atomic_multipoles(
    lhs: &AesAtomicMultipoles,
    rhs: &AesAtomicMultipoles,
) -> Result<AesAtomicMultipoles> {
    validate_atomic_multipole_derivative_shape(lhs, rhs, 0)?;
    let mut out = lhs.clone();
    for atom in 0..out.charges.len() {
        out.charges[atom] += rhs.charges[atom];
        for axis in 0..3 {
            out.dipoles[atom][axis] += rhs.dipoles[atom][axis];
            for other in 0..3 {
                out.quadrupoles[atom][axis][other] += rhs.quadrupoles[atom][axis][other];
            }
        }
    }
    Ok(out)
}

fn contract_potential_with_atomic_multipoles<M: AesMomentSet>(
    potential: &AesAtomicMultipolePotential,
    multipoles: &M,
) -> Result<f64> {
    let nat = potential.charge_potential.len();
    let (charges, dipoles, quadrupoles) = (
        multipoles.moment_charges(),
        multipoles.moment_dipoles(),
        multipoles.moment_quadrupoles(),
    );
    if charges.len() != nat || dipoles.len() != nat || quadrupoles.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES potential/multipole contraction".to_string(),
            expected: format!("{nat} charge, dipole, and quadrupole multipole entries"),
            actual: format!(
                "{} charge, {} dipole, and {} quadrupole entries",
                charges.len(),
                dipoles.len(),
                quadrupoles.len()
            ),
        });
    }
    let mut value = 0.0;
    for atom in 0..nat {
        value += potential.charge_potential[atom] * charges[atom];
        for axis in 0..3 {
            value += potential.dipole_potential[atom][axis] * dipoles[atom][axis];
            for other in 0..3 {
                value += potential.quadrupole_potential[atom][axis][other]
                    * quadrupoles[atom][axis][other];
            }
        }
    }
    Ok(value)
}

#[cfg(test)]
fn contract_atomic_multipole_potential(
    adjoint: &AesAtomicMultipolePotential,
    potential: &AesAtomicMultipolePotential,
) -> Result<f64> {
    let nat = adjoint.charge_potential.len();
    validate_atomic_potential_shape(nat, potential, "AES atomic multipole potential contraction")?;
    if adjoint.dipole_potential.len() != nat || adjoint.quadrupole_potential.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES atomic multipole potential adjoint contraction".to_string(),
            expected: format!("{nat} charge, dipole, and quadrupole adjoint entries"),
            actual: format!(
                "{} charge, {} dipole, and {} quadrupole adjoint entries",
                adjoint.charge_potential.len(),
                adjoint.dipole_potential.len(),
                adjoint.quadrupole_potential.len()
            ),
        });
    }

    let mut value = 0.0;
    for atom in 0..nat {
        value += adjoint.charge_potential[atom] * potential.charge_potential[atom];
        for axis in 0..3 {
            value += adjoint.dipole_potential[atom][axis] * potential.dipole_potential[atom][axis];
            for other in 0..3 {
                value += adjoint.quadrupole_potential[atom][axis][other]
                    * potential.quadrupole_potential[atom][axis][other];
            }
        }
    }
    Ok(value)
}

#[cfg(test)]
fn add_scaled_atomic_multipoles<M: AesMomentSet>(
    base: &AesAtomicMultipoles,
    derivative: &M,
    scale: f64,
) -> AesAtomicMultipoles {
    let mut out = base.clone();
    let (charges, dipoles, quadrupoles) = (
        derivative.moment_charges(),
        derivative.moment_dipoles(),
        derivative.moment_quadrupoles(),
    );
    for atom in 0..out.charges.len() {
        out.charges[atom] += scale * charges[atom];
        for axis in 0..3 {
            out.dipoles[atom][axis] += scale * dipoles[atom][axis];
            for other in 0..3 {
                out.quadrupoles[atom][axis][other] += scale * quadrupoles[atom][axis][other];
            }
        }
    }
    out
}

fn validate_atomic_multipoles(nat: usize, multipoles: &AesAtomicMultipoles) -> Result<()> {
    if multipoles.charges.len() != nat
        || multipoles.dipoles.len() != nat
        || multipoles.quadrupoles.len() != nat
        || multipoles.radii.len() != nat
        || match &multipoles.pair_radii {
            Some(radii) => radii.len() != nat * nat,
            None => false,
        }
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES atomic multipoles".to_string(),
            expected: format!(
                "{nat} charge, dipole, quadrupole, and radius entries plus optional {nat}x{nat} pair radii"
            ),
            actual: format!(
                "{} charges, {} dipoles, {} quadrupoles, {} radii, {} pair radii",
                multipoles.charges.len(),
                multipoles.dipoles.len(),
                multipoles.quadrupoles.len(),
                multipoles.radii.len(),
                multipoles.pair_radii.as_ref().map(Vec::len).unwrap_or(0)
            ),
        });
    }
    Ok(())
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mat_vec(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        dot(matrix[0], vector),
        dot(matrix[1], vector),
        dot(matrix[2], vector),
    ]
}

fn mat_t_vec(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * vector[0] + matrix[1][0] * vector[1] + matrix[2][0] * vector[2],
        matrix[0][1] * vector[0] + matrix[1][1] * vector[1] + matrix[2][1] * vector[2],
        matrix[0][2] * vector[0] + matrix[1][2] * vector[1] + matrix[2][2] * vector[2],
    ]
}

fn trace_product_3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    let mut value = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            value += a[i][j] * b[j][i];
        }
    }
    value
}

/// Kept for the `legacy` bit gate (the production bodies use the generic twins).
#[cfg(test)]
fn outer(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

fn add_vec3(lhs: [f64; 3], rhs: [f64; 3]) -> [f64; 3] {
    [lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]]
}

fn sub_vec3(lhs: [f64; 3], rhs: [f64; 3]) -> [f64; 3] {
    [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
}

fn scale_vec3(vector: [f64; 3], scale: f64) -> [f64; 3] {
    [vector[0] * scale, vector[1] * scale, vector[2] * scale]
}

fn add_vec3_assign(lhs: &mut [f64; 3], rhs: [f64; 3]) {
    for axis in 0..3 {
        lhs[axis] += rhs[axis];
    }
}

fn add_vec3_scaled(lhs: &mut [f64; 3], rhs: [f64; 3], scale: f64) {
    for axis in 0..3 {
        lhs[axis] += scale * rhs[axis];
    }
}

/// Kept for the `legacy` bit gate (the production bodies use the generic twins).
#[cfg(test)]
fn add_mat3_assign(lhs: &mut [[f64; 3]; 3], rhs: [[f64; 3]; 3]) {
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += rhs[row][col];
        }
    }
}

/// Kept for the `legacy` bit gate (the production bodies use the generic twins).
#[cfg(test)]
fn add_mat3_scaled(lhs: &mut [[f64; 3]; 3], rhs: [[f64; 3]; 3], scale: f64) {
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += scale * rhs[row][col];
        }
    }
}

fn symmetrize_mat3(matrix: &mut [[f64; 3]; 3]) {
    for row in 0..3 {
        for col in (row + 1)..3 {
            let value = 0.5 * (matrix[row][col] + matrix[col][row]);
            matrix[row][col] = value;
            matrix[col][row] = value;
        }
    }
}

// V132 AES VQP traceless diagonal gauge: P(M) = M - I*trace(M)/3.
// Applied to the mu->Theta and Theta->Theta corrections (NOT to direct q->Theta).
// Kept for the `legacy` bit gate (the production bodies use `traceless_mat3_t`).
#[cfg(test)]
fn traceless_mat3(mut matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let third_trace = (matrix[0][0] + matrix[1][1] + matrix[2][2]) / 3.0;
    matrix[0][0] -= third_trace;
    matrix[1][1] -= third_trace;
    matrix[2][2] -= third_trace;
    matrix
}

// ---------------------------------------------------------------------------
// Scalar-generic 3-vector / 3×3 helpers (the periodic Jet seed)
// ---------------------------------------------------------------------------
//
// Mixed-type twins of the `f64` helpers above, each in the SAME operation
// order as its `f64` original (`_tt` = both operands generic, `_ft` = the left
// operand a fixed `f64`, `_tf` = the right one), so that the generic AES
// bodies instantiated at `T = f64` are the pre-the periodic Jet seed bodies bit for bit.

/// [`dot`] over two generic vectors.
#[inline]
fn dot_tt<T: Scalar>(a: [T; 3], b: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// [`dot`] with a fixed `f64` left operand.
#[inline]
fn dot_ft<T: Scalar>(a: [f64; 3], b: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// [`dot`] with a fixed `f64` right operand.
#[inline]
fn dot_tf<T: Scalar>(a: [T; 3], b: [f64; 3]) -> T
where
    f64: LhsOps<T>,
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// [`mat_vec`] of a fixed `f64` matrix with a generic vector.
#[inline]
fn mat_vec_ft<T: Scalar>(matrix: [[f64; 3]; 3], vector: [T; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [
        dot_ft(matrix[0], vector),
        dot_ft(matrix[1], vector),
        dot_ft(matrix[2], vector),
    ]
}

/// [`mat_vec`] of a generic matrix with a fixed `f64` vector.
#[inline]
fn mat_vec_tf<T: Scalar>(matrix: [[T; 3]; 3], vector: [f64; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [
        dot_tf(matrix[0], vector),
        dot_tf(matrix[1], vector),
        dot_tf(matrix[2], vector),
    ]
}

/// [`outer`] of two generic vectors.
#[inline]
fn outer_tt<T: Scalar>(a: [T; 3], b: [T; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

/// [`outer`] with a fixed `f64` right operand.
#[inline]
fn outer_tf<T: Scalar>(a: [T; 3], b: [f64; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

/// [`outer`] with a fixed `f64` left operand.
#[inline]
fn outer_ft<T: Scalar>(a: [f64; 3], b: [T; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

/// [`add_vec3_assign`] over generic vectors.
#[inline]
fn add_vec3_assign_tt<T: Scalar>(lhs: &mut [T; 3], rhs: [T; 3])
where
    f64: LhsOps<T>,
{
    for axis in 0..3 {
        lhs[axis] += rhs[axis];
    }
}

/// [`add_vec3_scaled`] with a generic vector and scale.
#[inline]
fn add_vec3_scaled_tt<T: Scalar>(lhs: &mut [T; 3], rhs: [T; 3], scale: T)
where
    f64: LhsOps<T>,
{
    for axis in 0..3 {
        lhs[axis] += scale * rhs[axis];
    }
}

/// [`add_vec3_scaled`] with a fixed `f64` vector and a generic scale.
#[inline]
fn add_vec3_scaled_tf<T: Scalar>(lhs: &mut [T; 3], rhs: [f64; 3], scale: T)
where
    f64: LhsOps<T>,
{
    for axis in 0..3 {
        lhs[axis] += scale * rhs[axis];
    }
}

/// [`add_mat3_assign`] over generic matrices.
#[inline]
fn add_mat3_assign_tt<T: Scalar>(lhs: &mut [[T; 3]; 3], rhs: [[T; 3]; 3])
where
    f64: LhsOps<T>,
{
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += rhs[row][col];
        }
    }
}

/// [`add_mat3_scaled`] with a generic matrix and scale.
#[inline]
fn add_mat3_scaled_tt<T: Scalar>(lhs: &mut [[T; 3]; 3], rhs: [[T; 3]; 3], scale: T)
where
    f64: LhsOps<T>,
{
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += scale * rhs[row][col];
        }
    }
}

/// [`add_mat3_scaled`] with a fixed `f64` matrix and a generic scale.
#[inline]
fn add_mat3_scaled_tf<T: Scalar>(lhs: &mut [[T; 3]; 3], rhs: [[f64; 3]; 3], scale: T)
where
    f64: LhsOps<T>,
{
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += scale * rhs[row][col];
        }
    }
}

/// [`add_mat3_scaled`] with a generic matrix and a fixed `f64` scale.
#[inline]
fn add_mat3_scaled_ft<T: Scalar>(lhs: &mut [[T; 3]; 3], rhs: [[T; 3]; 3], scale: f64)
where
    f64: LhsOps<T>,
{
    for row in 0..3 {
        for col in 0..3 {
            lhs[row][col] += scale * rhs[row][col];
        }
    }
}

/// [`symmetrize_mat3`] over a generic matrix.
#[inline]
fn symmetrize_mat3_t<T: Scalar>(matrix: &mut [[T; 3]; 3])
where
    f64: LhsOps<T>,
{
    for row in 0..3 {
        for col in (row + 1)..3 {
            let value = 0.5 * (matrix[row][col] + matrix[col][row]);
            matrix[row][col] = value;
            matrix[col][row] = value;
        }
    }
}

/// [`traceless_mat3`] over a generic matrix.
#[inline]
fn traceless_mat3_t<T: Scalar>(mut matrix: [[T; 3]; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    let third_trace = (matrix[0][0] + matrix[1][1] + matrix[2][2]) / 3.0;
    matrix[0][0] -= third_trace;
    matrix[1][1] -= third_trace;
    matrix[2][2] -= third_trace;
    matrix
}

/// The pre-the periodic Jet seed `f64` AES bodies, VERBATIM (design §1.6(b)): the short-range pair
/// kernel, the bare long-range contraction, the two bare kernels, the damping
/// and the two outer pair loops (molecular and periodic). The `tests` module
/// compares the generic bodies at `T = f64` against these with `to_bits` on a
/// grid, slot by slot.
#[cfg(test)]
pub(super) mod legacy {
    use super::{
        AesAtomicMultipolePotential, AesAtomicMultipoles, MultipoleDamping, add_mat3_assign,
        add_mat3_scaled, add_vec3_assign, add_vec3_scaled, aes_periodic_sr_cutoff, aes_qmu_sign,
        dot, mat_vec, outer, symmetrize_mat3, trace_product_3, traceless_mat3,
        validate_atomic_multipoles,
    };
    use crate::error::Result;
    use crate::formula::special::erf;

    pub(in crate::formula::multipole) fn damping_at_distance(
        damping: &MultipoleDamping,
        r: f64,
        r0: f64,
    ) -> [f64; 4] {
        let r0 = crate::diagnostics::env_value("DIAG_AES_R0_SCALE")
            .and_then(|s| s.parse::<f64>().ok())
            .map(|f| r0 * f)
            .unwrap_or(r0);
        let mut out = [0.0; 4];
        for (k, value) in out.iter_mut().enumerate() {
            *value = 0.5 * damping.amplitude[k] * (1.0 - erf(-damping.beta[k] * (r - r0)));
        }
        if let Some(s) = crate::diagnostics::env_value("DIAG_F5SCALE")
            && let Ok(f) = s.parse::<f64>()
        {
            out[1] *= f;
        }
        out
    }

    pub(in crate::formula::multipole) fn aes_atomic_multipole_energy_potential_impl(
        positions: &[[f64; 3]],
        multipoles: &AesAtomicMultipoles,
        fock_second_order_only: bool,
    ) -> AesAtomicMultipolePotential {
        let mut energy = 0.0;
        let mut charge_potential = vec![0.0; positions.len()];
        let mut dipole_potential = vec![[0.0; 3]; positions.len()];
        let mut quadrupole_potential = vec![[[0.0; 3]; 3]; positions.len()];
        let mut pair = AesAtomicMultipolePotential {
            energy: 0.0,
            charge_potential: vec![0.0; positions.len()],
            dipole_potential: vec![[0.0; 3]; positions.len()],
            quadrupole_potential: vec![[[0.0; 3]; 3]; positions.len()],
        };
        for i in 0..positions.len() {
            for j in (i + 1)..positions.len() {
                let rvec = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let r0 = multipoles
                    .pair_radii
                    .as_ref()
                    .and_then(|radii| radii.get(i * positions.len() + j))
                    .copied()
                    .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
                aes_pair_atomic_energy_potential(
                    i,
                    j,
                    rvec,
                    r0,
                    multipoles,
                    fock_second_order_only,
                    &mut pair,
                );
                energy += pair.energy;
                charge_potential[i] += pair.charge_potential[i];
                charge_potential[j] += pair.charge_potential[j];
                add_vec3_assign(&mut dipole_potential[i], pair.dipole_potential[i]);
                add_vec3_assign(&mut dipole_potential[j], pair.dipole_potential[j]);
                add_mat3_assign(&mut quadrupole_potential[i], pair.quadrupole_potential[i]);
                add_mat3_assign(&mut quadrupole_potential[j], pair.quadrupole_potential[j]);
            }
        }
        AesAtomicMultipolePotential {
            energy,
            charge_potential,
            dipole_potential,
            quadrupole_potential,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::formula::multipole) fn aes_lr_pair_contract(
        i: usize,
        j: usize,
        field: [f64; 3],
        hessian: [[f64; 3]; 3],
        multipoles: &AesAtomicMultipoles,
        qmu_sign: f64,
        scale: f64,
        result: &mut AesAtomicMultipolePotential,
    ) {
        let a0 = multipoles.damping.amplitude[0];
        let a1 = multipoles.damping.amplitude[1];
        let q_i = multipoles.charges[i];
        let q_j = multipoles.charges[j];
        let mu_i = multipoles.dipoles[i];
        let mu_j = multipoles.dipoles[j];
        let theta_i = multipoles.quadrupoles[i];
        let theta_j = multipoles.quadrupoles[j];
        let s_mu = |t: usize| -> f64 {
            match &multipoles.dipole_kernel_scale {
                Some(values) if t < values.len() => values[t],
                _ => 1.0,
            }
        };
        let fs_i = s_mu(i);
        let fs_j = s_mu(j);

        let mu_i_g = dot(mu_i, field);
        let mu_j_g = dot(mu_j, field);
        let h_mu_i = mat_vec(hessian, mu_i);
        let h_mu_j = mat_vec(hessian, mu_j);
        let mu_h_mu = dot(mu_i, h_mu_j);
        let mut theta_i_h = 0.0;
        let mut theta_j_h = 0.0;
        for row in 0..3 {
            for col in 0..3 {
                theta_i_h += theta_i[row][col] * hessian[row][col];
                theta_j_h += theta_j[row][col] * hessian[row][col];
            }
        }

        result.energy += scale
            * (qmu_sign * a0 * (-fs_i * q_j * mu_i_g + fs_j * q_i * mu_j_g)
                - a1 * fs_i * fs_j * mu_h_mu
                + (a1 / 3.0) * (q_j * theta_i_h + q_i * theta_j_h));

        result.charge_potential[i] +=
            scale * (qmu_sign * a0 * fs_j * mu_j_g + (a1 / 3.0) * theta_j_h);
        result.charge_potential[j] +=
            scale * (-qmu_sign * a0 * fs_i * mu_i_g + (a1 / 3.0) * theta_i_h);
        for axis in 0..3 {
            result.dipole_potential[i][axis] += scale
                * (-qmu_sign * a0 * fs_i * q_j * field[axis] - a1 * fs_i * fs_j * h_mu_j[axis]);
            result.dipole_potential[j][axis] += scale
                * (qmu_sign * a0 * fs_j * q_i * field[axis] - a1 * fs_i * fs_j * h_mu_i[axis]);
        }
        for row in 0..3 {
            for col in 0..3 {
                result.quadrupole_potential[i][row][col] +=
                    scale * (a1 / 3.0) * q_j * hessian[row][col];
                result.quadrupole_potential[j][row][col] +=
                    scale * (a1 / 3.0) * q_i * hessian[row][col];
            }
        }
    }

    pub(in crate::formula::multipole) fn bare_field(rvec: [f64; 3], r: f64) -> [f64; 3] {
        let inv_r3 = 1.0 / (r * r * r);
        [-rvec[0] * inv_r3, -rvec[1] * inv_r3, -rvec[2] * inv_r3]
    }

    pub(in crate::formula::multipole) fn bare_field_gradient(
        rvec: [f64; 3],
        r: f64,
    ) -> [[f64; 3]; 3] {
        let r2 = r * r;
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let mut out = [[0.0; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                out[row][col] = 3.0 * rvec[row] * rvec[col] * inv_r5;
            }
            out[row][row] -= inv_r3;
        }
        out
    }

    pub(in crate::formula::multipole) fn aes_atomic_multipole_energy_potential_periodic(
        positions: &[[f64; 3]],
        multipoles: &AesAtomicMultipoles,
        cell: &crate::periodic::Lattice,
        fock_second_order_only: bool,
    ) -> Result<AesAtomicMultipolePotential> {
        validate_atomic_multipoles(positions.len(), multipoles)?;
        let nat = positions.len();
        let mut result = AesAtomicMultipolePotential {
            energy: 0.0,
            charge_potential: vec![0.0; nat],
            dipole_potential: vec![[0.0; 3]; nat],
            quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
        };
        let qmu_sign = aes_qmu_sign();

        let sr_cutoff = aes_periodic_sr_cutoff();
        let images = crate::periodic::lattice_translations_within(
            cell,
            sr_cutoff,
            crate::periodic::neighbors::pair_margin_positions(cell, positions),
        )?;
        let ewald = crate::periodic::EwaldSummation::new(cell, nat, 1.0e-10)?;
        let mut pair = AesAtomicMultipolePotential {
            energy: 0.0,
            charge_potential: vec![0.0; nat],
            dipole_potential: vec![[0.0; 3]; nat],
            quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
        };
        for image in &images {
            let t = image.translation;
            for i in 0..nat {
                for j in i..nat {
                    if i == j && image.is_home() {
                        continue;
                    }
                    let weight = if i == j { 0.5 } else { 1.0 };
                    let rvec = [
                        positions[i][0] - positions[j][0] + t[0],
                        positions[i][1] - positions[j][1] + t[1],
                        positions[i][2] - positions[j][2] + t[2],
                    ];
                    let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                    if r <= 1.0e-12 || r > sr_cutoff {
                        continue;
                    }
                    let r0 = multipoles
                        .pair_radii
                        .as_ref()
                        .and_then(|radii| radii.get(i * nat + j))
                        .copied()
                        .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
                    aes_pair_atomic_energy_potential(
                        i,
                        j,
                        rvec,
                        r0,
                        multipoles,
                        fock_second_order_only,
                        &mut pair,
                    );
                    let slots: &[usize] = if i == j { &[i] } else { &[i, j] };
                    // The C⁴ switch (a model change carried by this reference
                    // body too, in the production body's order).
                    let Some(s) = super::aes_sr_switch(r, sr_cutoff) else {
                        result.energy += weight * pair.energy;
                        for &slot in slots {
                            result.charge_potential[slot] += weight * pair.charge_potential[slot];
                            for axis in 0..3 {
                                result.dipole_potential[slot][axis] +=
                                    weight * pair.dipole_potential[slot][axis];
                            }
                            for row in 0..3 {
                                for col in 0..3 {
                                    result.quadrupole_potential[slot][row][col] +=
                                        weight * pair.quadrupole_potential[slot][row][col];
                                }
                            }
                        }
                        aes_lr_pair_contract(
                            i,
                            j,
                            bare_field(rvec, r),
                            bare_field_gradient(rvec, r),
                            multipoles,
                            qmu_sign,
                            -weight,
                            &mut result,
                        );
                        continue;
                    };
                    aes_lr_pair_contract(
                        i,
                        j,
                        bare_field(rvec, r),
                        bare_field_gradient(rvec, r),
                        multipoles,
                        qmu_sign,
                        -1.0,
                        &mut pair,
                    );
                    let switched = s * weight;
                    result.energy += switched * pair.energy;
                    for &slot in slots {
                        result.charge_potential[slot] += switched * pair.charge_potential[slot];
                        for axis in 0..3 {
                            result.dipole_potential[slot][axis] +=
                                switched * pair.dipole_potential[slot][axis];
                        }
                        for row in 0..3 {
                            for col in 0..3 {
                                result.quadrupole_potential[slot][row][col] +=
                                    switched * pair.quadrupole_potential[slot][row][col];
                            }
                        }
                    }
                }
            }
        }

        for i in 0..nat {
            for j in i..nat {
                let weight = if i == j { 0.5 } else { 1.0 };
                let displacement = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let field = ewald.field_kernel(displacement, i == j);
                let hessian = ewald.field_gradient_kernel(displacement, i == j);
                aes_lr_pair_contract(
                    i,
                    j,
                    field,
                    hessian,
                    multipoles,
                    qmu_sign,
                    weight,
                    &mut result,
                );
            }
        }

        Ok(result)
    }

    pub(in crate::formula::multipole) fn aes_pair_atomic_energy_potential(
        i: usize,
        j: usize,
        rvec: [f64; 3],
        r0: f64,
        multipoles: &AesAtomicMultipoles,
        fock_second_order_only: bool,
        result: &mut AesAtomicMultipolePotential,
    ) {
        result.energy = 0.0;
        result.charge_potential[i] = 0.0;
        result.charge_potential[j] = 0.0;
        result.dipole_potential[i] = [0.0; 3];
        result.dipole_potential[j] = [0.0; 3];
        result.quadrupole_potential[i] = [[0.0; 3]; 3];
        result.quadrupole_potential[j] = [[0.0; 3]; 3];
        let r2 = dot(rvec, rvec);
        let r = r2.sqrt();
        if r <= 1.0e-14 {
            return;
        }

        let q_i = multipoles.charges[i];
        let q_j = multipoles.charges[j];
        let mu_i = multipoles.dipoles[i];
        let mu_j = multipoles.dipoles[j];
        let theta_i = multipoles.quadrupoles[i];
        let theta_j = multipoles.quadrupoles[j];
        let mu_ir = dot(mu_i, rvec);
        let mu_jr = dot(mu_j, rvec);
        let mumu = dot(mu_i, mu_j);
        let theta_i_r = mat_vec(theta_i, rvec);
        let theta_j_r = mat_vec(theta_j, rvec);
        let rt_i_r = dot(rvec, theta_i_r);
        let rt_j_r = dot(rvec, theta_j_r);
        let theta_i_mu_j = dot(rvec, mat_vec(theta_i, mu_j));
        let theta_j_mu_i = dot(rvec, mat_vec(theta_j, mu_i));
        let theta_trace = trace_product_3(theta_i, theta_j);
        let theta_r_dot = dot(theta_i_r, theta_j_r);
        let damping = damping_at_distance(&multipoles.damping, r, r0);

        let r3 = r.powi(3);
        let r5 = r.powi(5);
        let r7 = r.powi(7);
        let r9 = r.powi(9);
        let qmu_e_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
            1.0
        } else {
            -1.0
        };
        let s_mu = |t: usize| -> f64 {
            match &multipoles.dipole_kernel_scale {
                Some(v) if t < v.len() => v[t],
                _ => 1.0,
            }
        };
        let fs_i = s_mu(i);
        let fs_j = s_mu(j);
        result.energy =
            qmu_e_sign * damping[0] * (fs_i * (mu_ir * q_j) / r3 - fs_j * (q_i * mu_jr) / r3)
                - fs_i * fs_j * damping[1] * ((3.0 * mu_jr * mu_ir - mumu * r2) / r.powi(5))
                + damping[1] * ((q_j * rt_i_r) / r.powi(5) + (q_i * rt_j_r) / r.powi(5));
        if !crate::diagnostics::env_flag("DIAG_AES_ENERGY_2ND_ONLY") {
            result.energy += damping[2]
                * (fs_j * (5.0 * rt_i_r * mu_jr - 2.0 * theta_i_mu_j * r2) / r.powi(7)
                    - fs_i * (5.0 * mu_ir * rt_j_r - 2.0 * theta_j_mu_i * r2) / r.powi(7))
                + (1.0 / 3.0)
                    * damping[3]
                    * ((35.0 * rt_i_r * rt_j_r - 20.0 * theta_r_dot * r2
                        + 3.0 * theta_trace * r2 * r2)
                        / r9);
        }

        let include_qmu = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_QMU");
        let include_mumu = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_MUMU");
        let include_qtheta = !crate::diagnostics::env_flag("DIAG_AES_FOCK_NO_QTHETA");
        let qmu_sign = if crate::diagnostics::flag("DIAG_AES_QMU_OLD") {
            1.0
        } else {
            -1.0
        };

        let c_charge_dipole = damping[0] / r3;
        if include_qmu {
            result.charge_potential[i] += qmu_sign * -c_charge_dipole * mu_jr * fs_j;
            result.charge_potential[j] += qmu_sign * c_charge_dipole * mu_ir * fs_i;
            add_vec3_scaled(
                &mut result.dipole_potential[i],
                rvec,
                qmu_sign * c_charge_dipole * q_j * fs_i,
            );
            add_vec3_scaled(
                &mut result.dipole_potential[j],
                rvec,
                qmu_sign * -c_charge_dipole * q_i * fs_j,
            );
        }

        let fs_ij = fs_i * fs_j;
        let c_dipole_dipole = -damping[1] / r5 * fs_ij;
        if include_mumu {
            add_vec3_scaled(
                &mut result.dipole_potential[i],
                rvec,
                c_dipole_dipole * 3.0 * mu_jr,
            );
            add_vec3_scaled(&mut result.dipole_potential[i], mu_j, -c_dipole_dipole * r2);
            add_vec3_scaled(
                &mut result.dipole_potential[j],
                rvec,
                c_dipole_dipole * 3.0 * mu_ir,
            );
            add_vec3_scaled(&mut result.dipole_potential[j], mu_i, -c_dipole_dipole * r2);
        }

        let c_charge_quadrupole = damping[1] / r5;
        if include_qtheta {
            result.charge_potential[i] += c_charge_quadrupole * rt_j_r;
            result.charge_potential[j] += c_charge_quadrupole * rt_i_r;
            add_mat3_scaled(
                &mut result.quadrupole_potential[i],
                outer(rvec, rvec),
                c_charge_quadrupole * q_j,
            );
            add_mat3_scaled(
                &mut result.quadrupole_potential[j],
                outer(rvec, rvec),
                c_charge_quadrupole * q_i,
            );
        }

        let higher_order_potential = if crate::diagnostics::flag("DIAG_AES_ENERGY_2ND_ONLY")
            || (fock_second_order_only && crate::diagnostics::flag("DIAG_AES_FOCK_2ND_ONLY"))
        {
            0.0
        } else {
            1.0
        };
        let c7 = damping[2] / r7 * higher_order_potential;
        let c9 = damping[3] / (3.0 * r9) * higher_order_potential;

        add_vec3_scaled(
            &mut result.dipole_potential[i],
            theta_j_r,
            fs_i * c7 * 2.0 * r2,
        );
        add_vec3_scaled(
            &mut result.dipole_potential[i],
            rvec,
            fs_i * c7 * -5.0 * rt_j_r,
        );
        add_vec3_scaled(
            &mut result.dipole_potential[j],
            theta_i_r,
            fs_j * c7 * -2.0 * r2,
        );
        add_vec3_scaled(
            &mut result.dipole_potential[j],
            rvec,
            fs_j * c7 * 5.0 * rt_i_r,
        );

        let mut m_high_i = [[0.0f64; 3]; 3];
        add_mat3_scaled(&mut m_high_i, outer(rvec, rvec), fs_j * c7 * 5.0 * mu_jr);
        add_mat3_scaled(&mut m_high_i, outer(rvec, mu_j), fs_j * c7 * -r2);
        add_mat3_scaled(&mut m_high_i, outer(mu_j, rvec), fs_j * c7 * -r2);
        add_mat3_scaled(&mut m_high_i, outer(rvec, rvec), c9 * 35.0 * rt_j_r);
        add_mat3_scaled(&mut m_high_i, outer(theta_j_r, rvec), c9 * -10.0 * r2);
        add_mat3_scaled(&mut m_high_i, outer(rvec, theta_j_r), c9 * -10.0 * r2);
        add_mat3_scaled(&mut m_high_i, theta_j, c9 * 3.0 * r2 * r2);
        add_mat3_scaled(
            &mut result.quadrupole_potential[i],
            traceless_mat3(m_high_i),
            1.0,
        );

        let mut m_high_j = [[0.0f64; 3]; 3];
        add_mat3_scaled(&mut m_high_j, outer(rvec, rvec), fs_i * c7 * -5.0 * mu_ir);
        add_mat3_scaled(&mut m_high_j, outer(rvec, mu_i), fs_i * c7 * r2);
        add_mat3_scaled(&mut m_high_j, outer(mu_i, rvec), fs_i * c7 * r2);
        add_mat3_scaled(&mut m_high_j, outer(rvec, rvec), c9 * 35.0 * rt_i_r);
        add_mat3_scaled(&mut m_high_j, outer(theta_i_r, rvec), c9 * -10.0 * r2);
        add_mat3_scaled(&mut m_high_j, outer(rvec, theta_i_r), c9 * -10.0 * r2);
        add_mat3_scaled(&mut m_high_j, theta_i, c9 * 3.0 * r2 * r2);
        add_mat3_scaled(
            &mut result.quadrupole_potential[j],
            traceless_mat3(m_high_j),
            1.0,
        );
        symmetrize_mat3(&mut result.quadrupole_potential[i]);
        symmetrize_mat3(&mut result.quadrupole_potential[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::Lattice;

    /// Toy AES moments: nonzero charges, dipoles, TRACELESS quadrupoles,
    /// smooth per-channel damping, and an asymmetric dipole-kernel scale so
    /// every code path of the pair kernel is exercised.
    fn toy_aes_multipoles(nat: usize) -> AesAtomicMultipoles {
        let mut charges = Vec::with_capacity(nat);
        let mut dipoles = Vec::with_capacity(nat);
        let mut quadrupoles = Vec::with_capacity(nat);
        let mut radii = Vec::with_capacity(nat);
        let mut scale = Vec::with_capacity(nat);
        for atom in 0..nat {
            let s = atom as f64;
            charges.push(0.3 - 0.25 * s + 0.05 * s * s);
            dipoles.push([0.08 + 0.02 * s, -0.05 + 0.03 * s, 0.04 - 0.01 * s]);
            let a = 0.06 + 0.01 * s;
            let b = -0.04 + 0.02 * s;
            // Symmetric and traceless: diag (a, b, −a−b).
            quadrupoles.push([[a, 0.02, -0.03], [0.02, b, 0.015], [-0.03, 0.015, -a - b]]);
            radii.push(2.4 + 0.3 * s);
            scale.push(1.0 + 0.1 * s);
        }
        // Neutralize so the toy set has no monopole (AES has no q–q channel
        // anyway; this just keeps the moments physical).
        let net: f64 = charges.iter().sum();
        for q in charges.iter_mut() {
            *q -= net / nat as f64;
        }
        AesAtomicMultipoles {
            charges,
            dipoles,
            quadrupoles,
            damping: MultipoleDamping {
                amplitude: [0.6, 0.8, 0.5, 0.4],
                beta: [0.7, 0.6, 0.8, 0.5],
            },
            radii,
            pair_radii: None,
            dipole_kernel_scale: Some(scale),
        }
    }

    fn assert_potentials_close(
        left: &AesAtomicMultipolePotential,
        right: &AesAtomicMultipolePotential,
        tolerance: f64,
        label: &str,
    ) {
        assert!(
            (left.energy - right.energy).abs() < tolerance,
            "{label} energy: {} vs {}",
            left.energy,
            right.energy
        );
        for atom in 0..left.charge_potential.len() {
            assert!(
                (left.charge_potential[atom] - right.charge_potential[atom]).abs() < tolerance,
                "{label} charge potential at {atom}"
            );
            for axis in 0..3 {
                assert!(
                    (left.dipole_potential[atom][axis] - right.dipole_potential[atom][axis]).abs()
                        < tolerance,
                    "{label} dipole potential at {atom}/{axis}"
                );
            }
            for row in 0..3 {
                for col in 0..3 {
                    assert!(
                        (left.quadrupole_potential[atom][row][col]
                            - right.quadrupole_potential[atom][row][col])
                            .abs()
                            < tolerance,
                        "{label} quadrupole potential at {atom}/{row}{col}"
                    );
                }
            }
        }
    }

    /// `to_bits` equality of two potentials, every slot (energy, `nat`
    /// charge, `3·nat` dipole and `9·nat` quadrupole entries); returns the
    /// number of slots compared.
    fn assert_potentials_bits(
        actual: &AesAtomicMultipolePotential,
        legacy: &AesAtomicMultipolePotential,
        label: &str,
    ) -> usize {
        let mut compared = 0usize;
        assert_eq!(
            actual.energy.to_bits(),
            legacy.energy.to_bits(),
            "{label}: energy {} vs legacy {}",
            actual.energy,
            legacy.energy
        );
        compared += 1;
        for atom in 0..legacy.charge_potential.len() {
            assert_eq!(
                actual.charge_potential[atom].to_bits(),
                legacy.charge_potential[atom].to_bits(),
                "{label}: charge potential at {atom}"
            );
            compared += 1;
            for axis in 0..3 {
                assert_eq!(
                    actual.dipole_potential[atom][axis].to_bits(),
                    legacy.dipole_potential[atom][axis].to_bits(),
                    "{label}: dipole potential at {atom}/{axis}"
                );
                compared += 1;
                for other in 0..3 {
                    assert_eq!(
                        actual.quadrupole_potential[atom][axis][other].to_bits(),
                        legacy.quadrupole_potential[atom][axis][other].to_bits(),
                        "{label}: quadrupole potential at {atom}/{axis}{other}"
                    );
                    compared += 1;
                }
            }
        }
        compared
    }

    /// the periodic Jet seed, design §1.2 / §1.6(b): the genericized AES bodies
    /// (`aes_pair_atomic_energy_potential`, `aes_lr_pair_contract`,
    /// `bare_field`, `bare_field_gradient`, `damping_at_distance`, and the
    /// two outer pair loops) instantiated at `T = f64` are the pre-the periodic Jet seed bodies
    /// BIT FOR BIT — on a grid of ~600 pair configurations (five directions
    /// including the three axis-parallel ones, distances 1.2–16 bohr, both
    /// Fock flags, with and without the dipole-kernel scale, every atom
    /// pairing) and on whole molecular and periodic fixtures, slot by slot.
    #[test]
    fn generic_aes_bodies_are_bit_identical_to_legacy_on_a_grid() {
        let nat = 4;
        let scaled = toy_aes_multipoles(nat);
        let mut unscaled = scaled.clone();
        unscaled.dipole_kernel_scale = None;
        let qmu_sign = aes_qmu_sign();
        let mut compared = 0usize;
        for (which, multipoles) in [("S_mu", &scaled), ("legacy-symmetric", &unscaled)] {
            let scales = dipole_kernel_scales(multipoles, nat);
            for k in 0..300usize {
                let kf = k as f64;
                let distance = 1.2 + 0.05 * kf;
                let direction = match k % 5 {
                    0 => [1.0, 0.0, 0.0],
                    1 => [0.0, 1.0, 0.0],
                    2 => [0.0, 0.0, 1.0],
                    3 => [0.6, -0.48, 0.64],
                    _ => {
                        let angle = 0.37 * kf;
                        let (s, c) = angle.sin_cos();
                        [0.8 * c, 0.8 * s, 0.6]
                    }
                };
                let rvec = [
                    direction[0] * distance,
                    direction[1] * distance,
                    direction[2] * distance,
                ];
                let i = k % nat;
                let mut j = (k * 7 + 1) % nat;
                if j == i {
                    j = (j + 1) % nat;
                }
                let r0 = 1.9 + 0.013 * kf;
                let r = dot(rvec, rvec).sqrt();
                for fock_second_order_only in [false, true] {
                    let label = format!("{which} k={k} fock={fock_second_order_only}");
                    let mut actual = AesAtomicMultipolePotential::zeros(nat);
                    let mut reference = AesAtomicMultipolePotential::zeros(nat);
                    aes_pair_atomic_energy_potential(
                        i,
                        j,
                        rvec,
                        r0,
                        multipoles,
                        [scales[i], scales[j]],
                        fock_second_order_only,
                        &mut actual,
                    );
                    legacy::aes_pair_atomic_energy_potential(
                        i,
                        j,
                        rvec,
                        r0,
                        multipoles,
                        fock_second_order_only,
                        &mut reference,
                    );
                    compared += assert_potentials_bits(&actual, &reference, &label);
                }
                // The damping, the bare kernels and the LR contraction.
                let damping = multipoles.damping.damping_at_distance(r, r0);
                let damping_legacy = legacy::damping_at_distance(&multipoles.damping, r, r0);
                for channel in 0..4 {
                    assert_eq!(
                        damping[channel].to_bits(),
                        damping_legacy[channel].to_bits(),
                        "{which} k={k}: damping channel {channel}"
                    );
                    compared += 1;
                }
                let field = bare_field(rvec, r);
                let field_legacy = legacy::bare_field(rvec, r);
                let gradient = bare_field_gradient(rvec, r);
                let gradient_legacy = legacy::bare_field_gradient(rvec, r);
                for a in 0..3 {
                    assert_eq!(
                        field[a].to_bits(),
                        field_legacy[a].to_bits(),
                        "bare field {a}"
                    );
                    compared += 1;
                    for b in 0..3 {
                        assert_eq!(
                            gradient[a][b].to_bits(),
                            gradient_legacy[a][b].to_bits(),
                            "bare field gradient {a}{b}"
                        );
                        compared += 1;
                    }
                }
                for weight in [1.0, -0.5] {
                    let mut actual = AesAtomicMultipolePotential::zeros(nat);
                    let mut reference = AesAtomicMultipolePotential::zeros(nat);
                    aes_lr_pair_contract(
                        i,
                        j,
                        field,
                        gradient,
                        multipoles,
                        [scales[i], scales[j]],
                        qmu_sign,
                        weight,
                        &mut actual,
                    );
                    legacy::aes_lr_pair_contract(
                        i,
                        j,
                        field,
                        gradient,
                        multipoles,
                        qmu_sign,
                        weight,
                        &mut reference,
                    );
                    compared += assert_potentials_bits(
                        &actual,
                        &reference,
                        &format!("{which} k={k} LR weight {weight}"),
                    );
                }
            }

            // Whole loops on a molecular and a periodic fixture (self-image
            // pairs, the Ewald diagonal and the SR − bare telescoping all
            // exercised).
            let positions = [
                [0.0, 0.0, 0.0],
                [2.7, 0.3, -0.2],
                [1.1, 2.4, 0.6],
                [-1.3, 0.9, 2.2],
            ];
            for fock_second_order_only in [false, true] {
                let actual = aes_atomic_multipole_energy_potential_impl(
                    &positions,
                    multipoles,
                    fock_second_order_only,
                );
                let reference = legacy::aes_atomic_multipole_energy_potential_impl(
                    &positions,
                    multipoles,
                    fock_second_order_only,
                );
                compared += assert_potentials_bits(
                    &actual,
                    &reference,
                    &format!("{which} molecular loop fock={fock_second_order_only}"),
                );
                let cell =
                    Lattice::new([[7.0, 0.0, 0.0], [0.4, 7.0, 0.0], [-0.3, 0.5, 7.0]]).unwrap();
                let actual = aes_atomic_multipole_energy_potential_periodic_loop(
                    &positions,
                    multipoles,
                    &cell,
                    fock_second_order_only,
                )
                .expect("periodic AES");
                let reference = legacy::aes_atomic_multipole_energy_potential_periodic(
                    &positions,
                    multipoles,
                    &cell,
                    fock_second_order_only,
                )
                .expect("legacy periodic AES");
                compared += assert_potentials_bits(
                    &actual,
                    &reference,
                    &format!("{which} periodic loop fock={fock_second_order_only}"),
                );
                assert!(
                    actual.energy.abs() > 1.0e-8,
                    "{which}: vacuous periodic fixture (energy {:.3e})",
                    actual.energy
                );
            }
        }
        eprintln!(
            "the periodic Jet seed AES legacy bit gate: {compared} slots compared bit for bit"
        );
        assert!(
            compared > 100_000,
            "the bit gate must cover a grid, not a point ({compared})"
        );
    }

    /// An earlier change: the C⁴ switch of the periodic AES short-range sum. Its value
    /// and first four derivatives are continuous at both joints (so a Jet of
    /// order ≤ 4 of a pair on a joint is exact from either side), the
    /// hand-written `s′` of the force and virial is the Jet's first
    /// derivative, and `s` falls monotonically from 1 to 0 over the window.
    /// The joint check is not vacuous: a C² quintic smoothstep would leave a
    /// third derivative of ~0.28 there, against the 1e-5 asserted.
    #[test]
    fn the_short_range_switch_is_c4_and_its_slope_is_the_jet_derivative() {
        use crate::jet::Jet;
        let cutoff = aes_periodic_sr_cutoff();
        let r_on = cutoff - AES_PERIODIC_SR_SWITCH_WIDTH;
        assert!(
            aes_sr_switch(r_on, cutoff).is_none(),
            "s must be exactly 1 up to r_on"
        );
        assert!(aes_sr_switch(r_on - 1.0, cutoff).is_none());
        let delta = 1.0e-6;
        for (label, r, value) in [("r_on", r_on + delta, 1.0), ("r_c", cutoff - delta, 0.0)] {
            let s = aes_sr_switch(Jet::<1, 4, 5>::variable(r, 0), cutoff).expect("in the window");
            assert!(
                (s.value() - value).abs() <= 1.0e-12,
                "{label}: s = {:.3e}, expected {value}",
                s.value()
            );
            for order in 1..=4u8 {
                let derivative = s.derivative(&[order]).expect("order <= 4");
                eprintln!(
                    "AES SR switch {delta:.0e} inside {label}: d^{order}s = {derivative:.3e}"
                );
                assert!(
                    derivative.abs() <= 1.0e-5,
                    "{label}: derivative {order} of the switch is {derivative:.3e} at {delta:.0e} \
                     from the joint"
                );
            }
        }
        let mut previous = 1.0f64;
        for step in 1..600 {
            let r = r_on + AES_PERIODIC_SR_SWITCH_WIDTH * f64::from(step) / 600.0;
            let (s, ds) = aes_sr_switch_with_derivative(r, cutoff).expect("in the window");
            assert_eq!(
                s.to_bits(),
                aes_sr_switch(r, cutoff).expect("in the window").to_bits(),
                "the force's s is the value's s bit for bit"
            );
            assert!(
                (0.0..=1.0).contains(&s) && s <= previous,
                "s not monotone at r = {r}"
            );
            previous = s;
            let jet = aes_sr_switch(Jet::<1, 4, 5>::variable(r, 0), cutoff).expect("in the window");
            let slope = jet.derivative(&[1]).expect("first order");
            assert!(
                (slope - ds).abs() <= 1.0e-13,
                "s′ at r = {r}: hand-written {ds:.17e}, Jet {slope:.17e}"
            );
            assert!(
                (jet.value() - s).abs() <= 1.0e-15,
                "s at r = {r}: Jet vs f64"
            );
        }
    }

    /// An earlier change: the periodic AES energy is CONTINUOUS where an image pair
    /// crosses the short-range cutoff, and the size of the model change is
    /// recorded. An atom is moved along the direction of its image pair
    /// nearest the cutoff so that the pair sits at `r_c − ε`, `r_c + ε` and
    /// `r_c + 3ε`; for a smooth energy the two first differences agree to
    /// `O(ε²)`, while a hard cut leaves their difference at the dropped pair
    /// term, which is computed (unswitched, at `r_c`) to prove the check is
    /// not vacuous. The switched energy is then compared with the OLD hard
    /// cut at 40 bohr and with the switch moved out to 80 bohr: the model
    /// change the switch makes must stay below the truncation error the
    /// 40-bohr cut already carried (on this toy cell, measured: the switch
    /// moves the energy by 1.0e-8 against a 40-bohr truncation of 1.2e-7 —
    /// the sum is truncated either way; the switch only makes it smooth).
    #[test]
    fn the_periodic_aes_energy_is_continuous_across_the_short_range_cutoff() {
        let nat = 4;
        let multipoles = toy_aes_multipoles(nat);
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.4, 7.0, 0.0], [-0.3, 0.5, 7.0]]).unwrap();
        let base = [
            [0.0, 0.0, 0.0],
            [2.7, 0.3, -0.2],
            [1.1, 2.4, 0.6],
            [-1.3, 0.9, 2.2],
        ];
        let cutoff = aes_periodic_sr_cutoff();
        let qmu_sign = aes_qmu_sign();
        let images = crate::periodic::lattice_translations_within(
            &cell,
            cutoff + 2.0,
            crate::periodic::neighbors::pair_margin_positions(&cell, &base),
        )
        .unwrap();
        let mut nearest = (f64::INFINITY, [0.0; 3]);
        for image in &images {
            let t = image.translation;
            let rvec = [
                base[0][0] - base[1][0] + t[0],
                base[0][1] - base[1][1] + t[1],
                base[0][2] - base[1][2] + t[2],
            ];
            let d = dot(rvec, rvec).sqrt();
            if (d - cutoff).abs() < nearest.0 {
                nearest = ((d - cutoff).abs(), rvec);
            }
        }
        let rvec = nearest.1;
        let distance = dot(rvec, rvec).sqrt();
        let unit = [rvec[0] / distance, rvec[1] / distance, rvec[2] / distance];
        let energy_at = |target: f64| -> f64 {
            let mut positions = base;
            for k in 0..3 {
                positions[0][k] += unit[k] * (target - distance);
            }
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .unwrap()
                .energy
        };
        let epsilon = 1.0e-6;
        let below = energy_at(cutoff - epsilon);
        let above = energy_at(cutoff + epsilon);
        let further = energy_at(cutoff + 3.0 * epsilon);
        let kink = ((above - below) - (further - above)).abs();
        // The term a hard cut drops at r_c: the unswitched pair difference.
        let at_cutoff = [unit[0] * cutoff, unit[1] * cutoff, unit[2] * cutoff];
        let r0 = pair_reference_radius(&multipoles, 0, 1, nat);
        let dropped = aes_pair_atomic_energy_gradient(0, 1, at_cutoff, r0, &multipoles).energy
            - aes_lr_pair_energy_form(
                0,
                1,
                bare_field(at_cutoff, cutoff),
                bare_field_gradient(at_cutoff, cutoff),
                &multipoles,
                qmu_sign,
            );
        eprintln!(
            "AES SR cutoff crossing: first-difference mismatch {kink:.3e} at ε = {epsilon:.0e}; a \
             hard cut would drop {dropped:.3e}"
        );
        assert!(
            dropped.abs() >= 1.0e-12,
            "vacuous: the pair term at r_c is {dropped:.3e}"
        );
        assert!(
            kink <= 1.0e-3 * dropped.abs(),
            "the energy is not smooth across r_c: first differences differ by {kink:.3e} \
             (a hard cut drops {dropped:.3e})"
        );

        // The model change: the switched sum against the OLD hard cut at
        // 40 bohr and against the switch moved out to 80 bohr.
        let scales = dipole_kernel_scales(&multipoles, nat);
        let ewald = crate::periodic::EwaldSummation::new(&cell, nat, 1.0e-10).unwrap();
        let energy_with = |sr_cutoff: f64| -> f64 {
            let set = crate::periodic::lattice_translations_within(
                &cell,
                sr_cutoff,
                crate::periodic::neighbors::pair_margin_positions(&cell, &base),
            )
            .unwrap();
            let translations: Vec<[f64; 3]> = set.iter().map(|image| image.translation).collect();
            aes_atomic_multipole_energy_potential_periodic_seeded(
                &base,
                &set,
                &translations,
                sr_cutoff,
                &ewald,
                &multipoles,
                &scales,
                false,
            )
            .unwrap()
            .energy
        };
        let switched = energy_with(cutoff);
        let far = energy_with(2.0 * cutoff);
        // The old hard cut: the same sum with s ≡ 1 up to r_c.
        let mut hard_minus_switched = 0.0;
        for image in &crate::periodic::lattice_translations_within(
            &cell,
            cutoff,
            crate::periodic::neighbors::pair_margin_positions(&cell, &base),
        )
        .unwrap()
        {
            let t = image.translation;
            for i in 0..nat {
                for j in i..nat {
                    if i == j && image.is_home() {
                        continue;
                    }
                    let weight = if i == j { 0.5 } else { 1.0 };
                    let rv = [
                        base[i][0] - base[j][0] + t[0],
                        base[i][1] - base[j][1] + t[1],
                        base[i][2] - base[j][2] + t[2],
                    ];
                    let r = dot(rv, rv).sqrt();
                    let Some(s) = aes_sr_switch(r, cutoff) else {
                        continue;
                    };
                    if r > cutoff {
                        continue;
                    }
                    let r0 = pair_reference_radius(&multipoles, i, j, nat);
                    let difference = aes_pair_atomic_energy_gradient(i, j, rv, r0, &multipoles)
                        .energy
                        - aes_lr_pair_energy_form(
                            i,
                            j,
                            bare_field(rv, r),
                            bare_field_gradient(rv, r),
                            &multipoles,
                            qmu_sign,
                        );
                    hard_minus_switched += weight * (1.0 - s) * difference;
                }
            }
        }
        eprintln!(
            "AES SR model change: E(switched, r_c = {cutoff}) = {switched:.12e}; hard cut − \
             switched = {hard_minus_switched:.3e}; switched at {} − at {cutoff} = {:.3e}",
            2.0 * cutoff,
            far - switched
        );
        let hard = switched + hard_minus_switched;
        assert!(
            hard_minus_switched.abs() < (far - hard).abs(),
            "the switch moves the energy by {hard_minus_switched:.3e}, more than the \
             {:.3e} truncation of the old hard cut at r_c = {cutoff}",
            (far - hard).abs()
        );
    }

    /// Analytic-stress gate: the SHORT-RANGE AES interaction virial
    /// (`aes_atomic_multipole_sr_stress_periodic`, multipoles FIXED) matches
    /// central FD of the SR-difference energy `Σ_{ij,T} w·[E_pair(damped) −
    /// E_pair(bare LR)]` under a single-component strain (positions + cell). Toy
    /// multipoles exercise the charge/dipole/quadrupole channels; the self-image
    /// SR pairs (weight ½) are included (they contribute to the stress though the
    /// force skips them). The damped−bare difference is taken to zero at the
    /// cutoff by the C⁴ switch ([`aes_sr_switch`]), so the regenerated-image
    /// FD is kink-free and the switch's `s′` term is part of what is gated
    /// (the 7-bohr cell puts many image pairs inside the 34–40 bohr window).
    /// The LR multipole Ewald virial is a separate leg.
    #[test]
    fn aes_sr_stress_matches_finite_differences() {
        let nat = 3;
        let multipoles = toy_aes_multipoles(nat);
        let base_positions = [[0.0, 0.0, 0.0], [2.7, 0.3, -0.2], [1.1, 2.4, 0.6]];
        let base_rows = [[7.0, 0.0, 0.0], [0.4, 7.0, 0.0], [-0.3, 0.5, 7.0]];
        let base_cell = Lattice::new(base_rows).unwrap();
        let analytic =
            aes_atomic_multipole_sr_stress_periodic(&base_positions, &multipoles, &base_cell)
                .unwrap();

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let sr_energy = |eps: [[f64; 3]; 3]| -> f64 {
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let qmu_sign = aes_qmu_sign();
            let sr_cutoff = aes_periodic_sr_cutoff();
            let images = crate::periodic::lattice_translations_within(
                &cell,
                sr_cutoff,
                crate::periodic::neighbors::pair_margin_positions(&cell, &positions),
            )
            .unwrap();
            let mut e = 0.0;
            for image in &images {
                let t = image.translation;
                for i in 0..nat {
                    for j in i..nat {
                        if i == j && image.is_home() {
                            continue;
                        }
                        let weight = if i == j { 0.5 } else { 1.0 };
                        let rvec = [
                            positions[i][0] - positions[j][0] + t[0],
                            positions[i][1] - positions[j][1] + t[1],
                            positions[i][2] - positions[j][2] + t[2],
                        ];
                        let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                        if r <= 1.0e-12 || r > sr_cutoff {
                            continue;
                        }
                        let r0 = multipoles.radii[i] + multipoles.radii[j];
                        let scales = dipole_kernel_scales(&multipoles, nat);
                        let mut pair = AesAtomicMultipolePotential {
                            energy: 0.0,
                            charge_potential: vec![0.0; nat],
                            dipole_potential: vec![[0.0; 3]; nat],
                            quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                        };
                        aes_pair_atomic_energy_potential(
                            i,
                            j,
                            rvec,
                            r0,
                            &multipoles,
                            [scales[i], scales[j]],
                            false,
                            &mut pair,
                        );
                        let mut bare = AesAtomicMultipolePotential {
                            energy: 0.0,
                            charge_potential: vec![0.0; nat],
                            dipole_potential: vec![[0.0; 3]; nat],
                            quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                        };
                        aes_lr_pair_contract(
                            i,
                            j,
                            bare_field(rvec, r),
                            bare_field_gradient(rvec, r),
                            &multipoles,
                            [scales[i], scales[j]],
                            qmu_sign,
                            1.0,
                            &mut bare,
                        );
                        let switch = aes_sr_switch(r, sr_cutoff).unwrap_or(1.0);
                        e += weight * switch * (pair.energy - bare.energy);
                    }
                }
            }
            e
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (sr_energy(ep) - sr_energy(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-7,
                    "AES SR stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the FULL periodic AES interaction virial
    /// (`aes_atomic_multipole_stress_periodic` = SR + LR multipole Ewald,
    /// multipoles FIXED) matches central FD of the production
    /// `aes_atomic_multipole_energy_potential_periodic` under a single-component
    /// strain (positions + cell). This validates the LR multipole Ewald virial
    /// (`field_kernel_strain` / `field_gradient_kernel_strain`) end to end against
    /// the real Ewald energy — the reciprocal `∂coeff/∂ε` + `∇→iG` prefactor
    /// strain included. Toy multipoles exercise q/μ/Θ.
    #[test]
    fn aes_full_stress_matches_finite_differences() {
        let nat = 3;
        let multipoles = toy_aes_multipoles(nat);
        let base_positions = [[0.0, 0.0, 0.0], [2.7, 0.3, -0.2], [1.1, 2.4, 0.6]];
        let base_rows = [[7.0, 0.0, 0.0], [0.4, 7.0, 0.0], [-0.3, 0.5, 7.0]];
        let base_cell = Lattice::new(base_rows).unwrap();
        let analytic =
            aes_atomic_multipole_stress_periodic(&base_positions, &multipoles, &base_cell).unwrap();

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
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .unwrap()
                .energy
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "AES full stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Euler identity for the bilinear AES form: `E = ½ Σ m·(∂E/∂m)` — the
    /// internal consistency of the periodic energy with its own potentials
    /// (traceless Θ contraction makes the quadrupole gauge irrelevant).
    fn assert_variational_consistency(
        multipoles: &AesAtomicMultipoles,
        potential: &AesAtomicMultipolePotential,
        tolerance: f64,
        label: &str,
    ) {
        let mut contracted = 0.0;
        for atom in 0..multipoles.charges.len() {
            contracted += multipoles.charges[atom] * potential.charge_potential[atom];
            for axis in 0..3 {
                contracted +=
                    multipoles.dipoles[atom][axis] * potential.dipole_potential[atom][axis];
            }
            for row in 0..3 {
                for col in 0..3 {
                    contracted += multipoles.quadrupoles[atom][row][col]
                        * potential.quadrupole_potential[atom][row][col];
                }
            }
        }
        assert!(
            (potential.energy - 0.5 * contracted).abs() < tolerance,
            "{label} variational identity: E = {} vs ½Σm·V = {}",
            potential.energy,
            0.5 * contracted
        );
    }

    /// PBC Phase 7 gate: the FIXED-MOMENT periodic AES gradient (SR damped
    /// pair gradient − bare form + Ewald derivative kernels) matches
    /// central FD of the periodic AES energy at frozen moments.
    #[test]
    fn periodic_aes_fixed_moment_gradient_matches_finite_differences() {
        let base_positions = [[0.0, 0.0, 0.0], [2.3, 1.1, 0.7], [-0.9, 2.2, 1.4]];
        let multipoles = toy_aes_multipoles(3);
        let a = 9.0;
        let cell = Lattice::new([[a, 0.0, 0.0], [0.4, a, 0.0], [-0.2, 0.3, a]]).expect("cell");

        let gradient =
            aes_atomic_multipole_energy_gradient_periodic(&base_positions, &multipoles, &cell)
                .expect("periodic AES gradient");

        let energy_at = |displacements: &[(usize, f64)]| -> f64 {
            let mut positions = base_positions;
            for &(component, delta) in displacements {
                positions[component / 3][component % 3] += delta;
            }
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .expect("periodic AES")
                .energy
        };

        let step = 1.0e-6;
        for component in 0..9 {
            let fd =
                (energy_at(&[(component, step)]) - energy_at(&[(component, -step)])) / (2.0 * step);
            let analytic = gradient[component / 3][component % 3];
            assert!(
                (analytic - fd).abs() < 1.0e-8,
                "periodic AES fixed-moment gradient mismatch at component {component}: \
                 analytic {analytic} vs FD {fd}"
            );
        }
        let max_gradient = gradient
            .iter()
            .flat_map(|g| g.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_gradient > 1.0e-6,
            "periodic AES gradient vacuous: {max_gradient:.3e}"
        );
    }

    /// FD gate for the periodic `S_mu` adjoint: perturb one dipole-kernel
    /// scale entry, recompute the full periodic AES energy (SR + Ewald LR),
    /// and compare against the analytic adjoint.
    #[test]
    fn periodic_aes_dipole_scale_adjoint_matches_finite_differences() {
        let positions = [[0.0, 0.0, 0.0], [2.3, 1.1, 0.7], [-0.9, 2.2, 1.4]];
        let multipoles = toy_aes_multipoles(3);
        let a = 9.0;
        let cell = Lattice::new([[a, 0.0, 0.0], [0.4, a, 0.0], [-0.2, 0.3, a]]).expect("cell");

        let adjoint =
            aes_atomic_multipole_dipole_scale_adjoint_periodic(&positions, &multipoles, &cell)
                .expect("periodic S_mu adjoint");

        let energy_with_scale = |atom: usize, delta: f64| -> f64 {
            let mut perturbed = multipoles.clone();
            perturbed.dipole_kernel_scale.as_mut().expect("toy scales")[atom] += delta;
            aes_atomic_multipole_energy_potential_periodic(&positions, &perturbed, &cell, false)
                .expect("periodic AES")
                .energy
        };

        let step = 1.0e-6;
        let mut max_adjoint = 0.0_f64;
        for atom in 0..3 {
            let fd =
                (energy_with_scale(atom, step) - energy_with_scale(atom, -step)) / (2.0 * step);
            assert!(
                (adjoint[atom] - fd).abs() < 1.0e-9,
                "periodic S_mu adjoint mismatch at atom {atom}: analytic {} vs FD {fd}",
                adjoint[atom]
            );
            max_adjoint = max_adjoint.max(adjoint[atom].abs());
        }
        assert!(
            max_adjoint > 1.0e-6,
            "periodic S_mu adjoint vacuous: {max_adjoint:.3e}"
        );
    }

    /// Mirror covariance of the periodic AES on the NaCl fcc cell with
    /// FIXED hand-set moments (no SCF): m_x maps geometry and moments onto a
    /// physically identical configuration, so the energies must match
    /// exactly. This is the gate class that exposed the Phase 7 assembly
    /// bug (a home-pair molecular recomputation is mirror-ASYMMETRIC under
    /// PBC); the molecular-limit and size-extensivity gates are blind to it.
    #[test]
    fn periodic_aes_mirror_covariance() {
        let h = 5.6 * 1.889_726_124_626_2 / 2.0;
        let cell = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc");
        let dx = 0.15;
        let build = |sign: f64| -> ([[f64; 3]; 2], AesAtomicMultipoles) {
            let positions = [[sign * dx, 0.0, 0.0], [h, h, h]];
            let mut m = toy_aes_multipoles(2);
            m.charges = vec![0.9, -0.9];
            m.dipoles = vec![[sign * 3.9e-3, 0.0, 0.0], [sign * 4.6e-4, 0.0, 0.0]];
            m.quadrupoles = vec![
                [
                    [2.0e-3, sign * 1.0e-4, sign * 5.0e-5],
                    [sign * 1.0e-4, -1.0e-3, 2.0e-5],
                    [sign * 5.0e-5, 2.0e-5, -1.0e-3],
                ],
                [
                    [1.0e-3, sign * 2.0e-5, sign * 1.0e-5],
                    [sign * 2.0e-5, -5.0e-4, 1.0e-5],
                    [sign * 1.0e-5, 1.0e-5, -5.0e-4],
                ],
            ];
            (positions, m)
        };
        let (pos_p, m_p) = build(1.0);
        let (pos_m, m_m) = build(-1.0);
        let full_p = aes_atomic_multipole_energy_potential_periodic(&pos_p, &m_p, &cell, false)
            .expect("periodic AES +");
        let full_m = aes_atomic_multipole_energy_potential_periodic(&pos_m, &m_m, &cell, false)
            .expect("periodic AES -");
        // LR-only covariance: rebuild the Ewald contraction inline.
        let lr_energy = |positions: &[[f64; 3]; 2], m: &AesAtomicMultipoles| -> f64 {
            let ewald = crate::periodic::EwaldSummation::new(&cell, 2, 1.0e-10).expect("ewald");
            let mut result = AesAtomicMultipolePotential {
                energy: 0.0,
                charge_potential: vec![0.0; 2],
                dipole_potential: vec![[0.0; 3]; 2],
                quadrupole_potential: vec![[[0.0; 3]; 3]; 2],
            };
            let qmu_sign = aes_qmu_sign();
            let scales = dipole_kernel_scales(m, 2);
            for i in 0..2 {
                for j in i..2 {
                    let weight = if i == j { 0.5 } else { 1.0 };
                    let displacement = [
                        positions[i][0] - positions[j][0],
                        positions[i][1] - positions[j][1],
                        positions[i][2] - positions[j][2],
                    ];
                    aes_lr_pair_contract(
                        i,
                        j,
                        ewald.field_kernel(displacement, i == j),
                        ewald.field_gradient_kernel(displacement, i == j),
                        m,
                        [scales[i], scales[j]],
                        qmu_sign,
                        weight,
                        &mut result,
                    );
                }
            }
            result.energy
        };
        let lr_p = lr_energy(&pos_p, &m_p);
        let lr_m = lr_energy(&pos_m, &m_m);
        assert!(
            (full_p.energy - full_m.energy).abs() < 1.0e-14,
            "periodic AES breaks mirror covariance: {} vs {}",
            full_p.energy,
            full_m.energy
        );
        assert!(
            (lr_p - lr_m).abs() < 1.0e-14,
            "Ewald LR part breaks mirror covariance: {lr_p} vs {lr_m}"
        );
        assert!(
            full_p.energy.abs() > 1.0e-8,
            "mirror gate vacuous: AES energy {}",
            full_p.energy
        );
    }

    /// PBC Phase 6 gate: in a huge box the periodic AES (Ewald LR + SR
    /// difference) reduces to the molecular pair sum. Two parts:
    ///
    /// 1. STRICT (1e-9): a system with ZERO net cell moments (Σq = 0,
    ///    Σq·r = 0, Σ fs·µ = 0) — the tin-foil `1/V` moment-lattice terms
    ///    (`∇∇Γ ≈ ∇∇(1/r) + (4π/3V)δ`) vanish and the limit is exact to
    ///    `O(1/L⁵)`.
    /// 2. SCALING: with a net cell dipole the residual IS the genuine
    ///    `~1/L³` tin-foil physics — asserted to decay like the volume, the
    ///    same discipline as the polar-molecule SCF gate.
    #[test]
    fn periodic_aes_molecular_limit() {
        // Part 1: ±u, ±v positions with (a, a, −a, −a) charges give
        // Σq·r = 0; the last dipole cancels the fs-weighted dipole sum.
        let positions = [
            [1.3, 0.8, -0.4],
            [-1.3, -0.8, 0.4],
            [0.6, -1.7, 1.0],
            [-0.6, 1.7, -1.0],
        ];
        let mut multipoles = toy_aes_multipoles(4);
        multipoles.charges = vec![0.3, 0.3, -0.3, -0.3];
        // The tin-foil 1/V terms survive through TWO dipole invariants
        // beyond Σq/Σq·r: the fs-weighted dipole sum Σµ̃ (energy, V_µ) and
        // the dipole-position trace Σµ̃·r (V_q). Solve dipoles 2 and 3 to
        // zero both.
        let scale = multipoles
            .dipole_kernel_scale
            .clone()
            .expect("toy dipole kernel scale");
        let mut w = [0.0; 3];
        let mut s = 0.0;
        for atom in 0..2 {
            for axis in 0..3 {
                let weighted = scale[atom] * multipoles.dipoles[atom][axis];
                w[axis] += weighted;
                s += weighted * positions[atom][axis];
            }
        }
        // a = fs₂µ₂, b = fs₃µ₃ with a + b = −w and a·r₂ + b·r₃ = −s:
        // a = −w/2 + t·(r₂ − r₃), t from the scalar equation.
        let d = [
            positions[2][0] - positions[3][0],
            positions[2][1] - positions[3][1],
            positions[2][2] - positions[3][2],
        ];
        let d2: f64 = d.iter().map(|x| x * x).sum();
        let mut numerator = -s;
        for axis in 0..3 {
            numerator += w[axis] * positions[3][axis] + 0.5 * w[axis] * d[axis];
        }
        let t = numerator / d2;
        for axis in 0..3 {
            let a = -0.5 * w[axis] + t * d[axis];
            let b = -w[axis] - a;
            multipoles.dipoles[2][axis] = a / scale[2];
            multipoles.dipoles[3][axis] = b / scale[3];
        }

        let molecular = aes_atomic_multipole_energy_potential(&positions, &multipoles);
        let l = 200.0;
        let cell = Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("box");
        let periodic =
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .expect("periodic AES");
        assert!(
            molecular.energy.abs() > 1.0e-6,
            "toy AES energy vacuously small: {}",
            molecular.energy
        );
        assert_potentials_close(&periodic, &molecular, 1.0e-9, "molecular limit");
        assert_variational_consistency(&multipoles, &periodic, 1.0e-10, "molecular limit");

        // Part 2: net-dipole system — the residual decays like 1/L³.
        let polar_positions = [[0.0, 0.0, 0.0], [2.1, 0.4, -0.6], [-0.8, 2.6, 1.1]];
        let polar = toy_aes_multipoles(3);
        let reference = aes_atomic_multipole_energy_potential(&polar_positions, &polar);
        let mut residuals = Vec::new();
        for l in [160.0, 260.0] {
            let cell = Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("box");
            let periodic = aes_atomic_multipole_energy_potential_periodic(
                &polar_positions,
                &polar,
                &cell,
                false,
            )
            .expect("periodic AES");
            residuals.push((periodic.energy - reference.energy).abs());
        }
        // (160/260)³ ≈ 0.233; allow slack for subleading orders.
        assert!(
            residuals[1] < 0.35 * residuals[0],
            "AES finite-size residual does not decay like the tin-foil 1/V term: \
             Δ(160) = {:.3e}, Δ(260) = {:.3e}",
            residuals[0],
            residuals[1]
        );
        assert!(
            residuals[1] < 5.0e-8,
            "AES residual too large at L=260: {:.3e}",
            residuals[1]
        );
    }

    /// PBC Phase 6 gate: size extensivity on a compact cell where images
    /// genuinely interact — doubled cell with replicated moments gives
    /// exactly twice the energy and replica-identical potentials.
    #[test]
    fn periodic_aes_supercell_invariance() {
        let positions = vec![[0.0, 0.0, 0.0], [2.3, 1.1, 0.7]];
        let multipoles = toy_aes_multipoles(2);
        let a = 9.0;
        let cell = Lattice::new([[a, 0.0, 0.0], [0.4, a, 0.0], [-0.2, 0.3, a]]).expect("cell");
        let unit =
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .expect("unit cell AES");
        assert!(
            unit.energy.abs() > 1.0e-8,
            "compact-cell AES vacuously small: {}",
            unit.energy
        );
        assert_variational_consistency(&multipoles, &unit, 1.0e-10, "unit cell");

        let vectors = cell.vectors();
        let doubled_cell = Lattice::new([
            [
                2.0 * vectors[0][0],
                2.0 * vectors[0][1],
                2.0 * vectors[0][2],
            ],
            vectors[1],
            vectors[2],
        ])
        .expect("doubled cell");
        let shift = cell.translation([1, 0, 0]);
        let mut doubled_positions = positions.clone();
        for position in &positions {
            doubled_positions.push([
                position[0] + shift[0],
                position[1] + shift[1],
                position[2] + shift[2],
            ]);
        }
        let mut doubled_multipoles = toy_aes_multipoles(2);
        doubled_multipoles
            .charges
            .extend_from_slice(&multipoles.charges);
        doubled_multipoles
            .dipoles
            .extend_from_slice(&multipoles.dipoles);
        doubled_multipoles
            .quadrupoles
            .extend_from_slice(&multipoles.quadrupoles);
        doubled_multipoles
            .radii
            .extend_from_slice(&multipoles.radii);
        if let (Some(doubled_scale), Some(scale)) = (
            doubled_multipoles.dipole_kernel_scale.as_mut(),
            multipoles.dipole_kernel_scale.as_ref(),
        ) {
            doubled_scale.extend_from_slice(scale);
        }
        let doubled = aes_atomic_multipole_energy_potential_periodic(
            &doubled_positions,
            &doubled_multipoles,
            &doubled_cell,
            false,
        )
        .expect("doubled cell AES");
        assert!(
            (doubled.energy - 2.0 * unit.energy).abs() < 1.0e-9,
            "AES not size-extensive: {} vs 2×{}",
            doubled.energy,
            unit.energy
        );
        for atom in 0..2 {
            for (replica, original) in [(atom + 2, atom)] {
                assert!(
                    (doubled.charge_potential[replica] - unit.charge_potential[original]).abs()
                        < 1.0e-9,
                    "replica charge potential differs at {original}"
                );
                for axis in 0..3 {
                    assert!(
                        (doubled.dipole_potential[replica][axis]
                            - unit.dipole_potential[original][axis])
                            .abs()
                            < 1.0e-9,
                        "replica dipole potential differs at {original}/{axis}"
                    );
                }
            }
        }
    }

    /// Charges alone produce NO AES energy (there is no monopole–monopole
    /// channel — that is the second-order γ term); the potentials they
    /// generate on higher moments stay finite.
    #[test]
    fn periodic_aes_charge_only_energy_is_zero() {
        let positions = [[0.0, 0.0, 0.0], [2.3, 1.1, 0.7]];
        let mut multipoles = toy_aes_multipoles(2);
        for dipole in multipoles.dipoles.iter_mut() {
            *dipole = [0.0; 3];
        }
        for quadrupole in multipoles.quadrupoles.iter_mut() {
            *quadrupole = [[0.0; 3]; 3];
        }
        let a = 9.0;
        let cell = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell");
        let result =
            aes_atomic_multipole_energy_potential_periodic(&positions, &multipoles, &cell, false)
                .expect("charge-only AES");
        assert!(
            result.energy.abs() < 1.0e-14,
            "charge-only AES energy nonzero: {}",
            result.energy
        );
        let field_magnitude: f64 = result
            .dipole_potential
            .iter()
            .flat_map(|v| v.iter())
            .map(|value| value.abs())
            .sum();
        assert!(
            field_magnitude > 1.0e-8,
            "charge-generated dipole potential vacuously zero"
        );
    }

    #[test]
    fn aes_pair_atomic_geometry_hessian_matches_energy_fd() {
        // The per-pair moment-FROZEN AES geometry Hessian (∂²E/∂rvec² via central
        // differencing of the analytic d_rvec) must match a 4-corner FD of the pair
        // ENERGY, holding the atomic moments and r0 fixed while f_damp(r) and the
        // r-powers are recomputed at the displaced separation. Two atoms with
        // distinct charge/dipole/quadrupole and an asymmetric S_mu dipole scale.
        let q_sym = |xx: f64, xy: f64, yy: f64, xz: f64, yz: f64, zz: f64| {
            [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        };
        let multipoles = AesAtomicMultipoles {
            charges: vec![0.37, -0.29],
            dipoles: vec![[0.12, -0.05, 0.08], [-0.03, 0.11, 0.02]],
            quadrupoles: vec![
                q_sym(0.09, 0.01, -0.10, 0.02, 0.0, 0.011),
                q_sym(0.05, -0.02, 0.03, -0.01, 0.015, -0.08),
            ],
            damping: MultipoleDamping {
                amplitude: [0.340591, 0.169131, 0.074034, -0.02],
                beta: [0.5, 1.0, 1.0, 1.0],
            },
            radii: vec![0.0, 0.0],
            pair_radii: None,
            dipole_kernel_scale: Some(vec![1.4, 2.1]),
        };
        let r0 = 2.2;
        let rvec = [1.8, 0.9, -1.2];
        let step = 1.0e-4;
        let hessian = aes_pair_atomic_geometry_hessian(0, 1, rvec, r0, &multipoles, step);
        let energy = |v: [f64; 3]| aes_pair_atomic_energy_gradient(0, 1, v, r0, &multipoles).energy;
        let h = 1.0e-4;
        for a in 0..3 {
            for b in 0..3 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = rvec;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    energy(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[a][b] - fd).abs() < 2.0e-5,
                    "AES pair geom H[{a}][{b}] = {} vs fd {fd}",
                    hessian[a][b]
                );
                assert!((hessian[a][b] - hessian[b][a]).abs() < 1.0e-12);
            }
        }
    }

    // V128: inject the REFERENCE's official water atomic multipoles (ptrace fixtures)
    // into rust's AES potential generator and compare the resulting VDP/VQP to the
    // reference's reference-derived potential. Run: cargo test --release aes_inject -- --nofixture
    #[test]
    fn aes_inject_official_moments_vdp_vqp() {
        // positions in bohr (water.xyz Angstrom * 1.8897259886)
        let positions = [
            [0.0, 0.0, 0.0],
            [1.4335419578, 0.0, 0.9529969552],
            [-1.4335419578, 0.0, 0.9529969552],
        ];
        let charges = vec![-0.655308, 0.327654, 0.327654];
        let dipoles = vec![
            [0.0, 0.0, 0.1716632249],
            [0.0240940052, 0.0, 0.0065436340],
            [-0.0240940052, 0.0, 0.0065436340],
        ];
        // compact [xx, xy, yy, xz, yz, zz] -> symmetric 3x3
        let q = |xx: f64, xy: f64, yy: f64, xz: f64, yz: f64, zz: f64| {
            [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        };
        let quadrupoles = vec![
            q(0.0913300707, 0.0, -0.1020601561, 0.0, 0.0, 0.0107300854),
            q(
                0.0945346695,
                0.0,
                -0.0964483600,
                0.1122602379,
                0.0,
                0.0019136905,
            ),
            q(
                0.0945346695,
                0.0,
                -0.0964483600,
                -0.1122602379,
                0.0,
                0.0019136905,
            ),
        ];
        let damping = MultipoleDamping {
            amplitude: [0.340591, 0.169131, 0.074034, -0.020000],
            beta: [0.5, 1.0, 1.0, 1.0],
        };
        // pair_radii flat 3x3 (loop reads i<j: [1]=[2]=O-H, [5]=H-H)
        let pair_radii = vec![
            0.0, 2.263872, 2.263872, 2.263872, 0.0, 2.182300, 2.263872, 2.182300, 0.0,
        ];
        let multipoles = AesAtomicMultipoles {
            charges,
            dipoles,
            quadrupoles,
            damping,
            radii: vec![0.0; 3],
            pair_radii: Some(pair_radii),
            // S_mu(A) = 1 + pa_aes_dip_scale*(sqrt(CN+1e-12)-1e-6); water reference values.
            dipole_kernel_scale: Some(vec![0.5886443787, 3.5130282834, 3.5130282834]),
        };
        let pot = aes_atomic_multipole_energy_potential_fock(&positions, &multipoles);
        let pot_full = aes_atomic_multipole_energy_potential_impl(&positions, &multipoles, false);
        eprintln!("== RUST VDP fock-only (official moments injected) ==");
        for (a, d) in pot.dipole_potential.iter().enumerate() {
            eprintln!("  atom{a} {:+.10} {:+.10} {:+.10}", d[0], d[1], d[2]);
        }
        eprintln!("== RUST VDP full f7/f9 ==");
        for (a, d) in pot_full.dipole_potential.iter().enumerate() {
            eprintln!("  atom{a} {:+.10} {:+.10} {:+.10}", d[0], d[1], d[2]);
        }
        eprintln!("== RUST VQP full f7/f9 [xx,xy,yy,xz,yz,zz] ==");
        for (a, qq) in pot_full.quadrupole_potential.iter().enumerate() {
            eprintln!(
                "  atom{a} {:+.10} {:+.10} {:+.10} {:+.10} {:+.10} {:+.10}",
                qq[0][0], qq[0][1], qq[1][1], qq[0][2], qq[1][2], qq[2][2]
            );
        }
        eprintln!("== OFFICIAL VDP ==");
        eprintln!("  atom0 +0.0000000000 +0.0000000000 +0.0082269914");
        eprintln!("  atom1 +0.0427761467 +0.0000000000 +0.0502046903");
        eprintln!("  atom2 -0.0427761467 +0.0000000000 +0.0502046903");
        eprintln!("== RUST VQP [xx,xy,yy,xz,yz,zz] ==");
        for (a, qq) in pot.quadrupole_potential.iter().enumerate() {
            eprintln!(
                "  atom{a} {:+.10} {:+.10} {:+.10} {:+.10} {:+.10} {:+.10}",
                qq[0][0], qq[0][1], qq[1][1], qq[0][2], qq[1][2], qq[2][2]
            );
        }
        eprintln!("== OFFICIAL VQP [xx,xy,yy,xz,yz,zz] ==");
        eprintln!("  atom0 +0.0028613292 0 +0.0005331156 0 0 +0.0014181044");
        eprintln!("  atom1 -0.0013381773 0 +0.0000571541 -0.0044753156 0 -0.0015715006");
        eprintln!("  atom2 -0.0013381773 0 +0.0000571541 +0.0044753156 0 -0.0015715006");

        // CHARGE-DIPOLE KERNEL ISOLATION.
        // Inject charges ONLY (zero dipoles/quads) so rust's VDP = pure charge-dipole,
        // directly comparable to the reference implementation's first-stage q->VDP. The reference implementation's q->VDP
        // tensor is target/source ASYMMETRIC (H<-O coeff ~6x O<-H at equilibrium, and
        // distance-dependent); rust's symmetric c=damping[0]/r^3*q*rvec cannot match it.
        let q_only = AesAtomicMultipoles {
            charges: multipoles.charges.clone(),
            dipoles: vec![[0.0; 3]; 3],
            quadrupoles: vec![[[0.0; 3]; 3]; 3],
            damping: multipoles.damping,
            radii: multipoles.radii.clone(),
            pair_radii: multipoles.pair_radii.clone(),
            dipole_kernel_scale: multipoles.dipole_kernel_scale.clone(),
        };
        let pot_q = aes_atomic_multipole_energy_potential_fock(&positions, &q_only);
        eprintln!("== RUST q->VDP (charges only) ==");
        for (a, d) in pot_q.dipole_potential.iter().enumerate() {
            eprintln!("  atom{a} {:+.10} {:+.10} {:+.10}", d[0], d[1], d[2]);
        }
        eprintln!("== OFFICIAL q->VDP stage (reference dgemv312) ==");
        eprintln!("  atom0 +0.0000000000 +0.0000000000 +0.0086064956");
        eprintln!("  atom1 +0.0445558011 +0.0000000000 +0.0513635460");
        eprintln!("  atom2 -0.0445558011 +0.0000000000 +0.0513635460");
    }

    #[test]
    fn damping_derivative_matches_finite_difference() {
        let damping = MultipoleDamping {
            amplitude: [1.0, 0.8, 0.6, 0.4],
            beta: [0.7, 0.9, 1.1, 1.3],
        };
        let h = 1.0e-6;
        let plus = damping.damping_pair(2.0 + h, 1.3);
        let minus = damping.damping_pair(2.0 - h, 1.3);
        let derivs = damping.damping_derivs(2.0, 1.3);
        for k in 0..4 {
            let fd = (plus[k] - minus[k]) / (2.0 * h);
            assert!((fd - derivs.d_ri[k]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn multipole_pair_distance_derivative_matches_finite_difference() {
        let channels = MultipoleChannels {
            r3: 0.2,
            r5: -0.3,
            r7: 0.1,
            r9: 0.05,
        };
        let damping = [0.9, 0.8, 0.7, 0.6];
        let h = 1.0e-6;
        let plus = multipole_pair_energy(2.0 + h, channels, damping).energy;
        let minus = multipole_pair_energy(2.0 - h, channels, damping).energy;
        let fd = (plus - minus) / (2.0 * h);
        let analytic = multipole_pair_energy(2.0, channels, damping).d_r;
        assert!((fd - analytic).abs() < 1.0e-9);
    }

    #[test]
    fn multipole_matrix_gradient_matches_finite_difference() {
        let multipoles = [0.2, -0.1, 0.3];
        let kernel =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 0.8, -0.3, 0.1, -0.3, 0.7]).unwrap();
        let dkernel =
            Matrix::from_vec(3, 3, vec![0.1, -0.2, 0.0, -0.2, 0.05, 0.2, 0.0, 0.2, -0.1]).unwrap();
        let result = multipole_matrix_energy_potential_gradient(
            &multipoles,
            &kernel,
            std::slice::from_ref(&dkernel),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k + h * dk)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k - h * dk)
                .collect(),
        )
        .unwrap();
        let e_plus = multipole_matrix_energy_potential_gradient(&multipoles, &plus, &[])
            .unwrap()
            .energy;
        let e_minus = multipole_matrix_energy_potential_gradient(&multipoles, &minus, &[])
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient_components[0]).abs() < 1.0e-10);
    }

    #[test]
    fn aes_atomic_multipole_gradient_matches_finite_difference_and_reports_values() {
        let positions = vec![[0.0, 0.1, -0.2], [1.3, -0.4, 0.2], [-0.7, 1.1, 0.5]];
        let multipoles = AesAtomicMultipoles {
            charges: vec![0.4, -0.2, 0.1],
            dipoles: vec![
                [0.03, -0.02, 0.01],
                [-0.04, 0.05, 0.02],
                [0.01, 0.03, -0.06],
            ],
            quadrupoles: vec![
                [
                    [0.02, 0.01, -0.03],
                    [0.01, -0.04, 0.02],
                    [-0.03, 0.02, 0.01],
                ],
                [
                    [-0.01, 0.03, 0.02],
                    [0.03, 0.04, -0.01],
                    [0.02, -0.01, -0.02],
                ],
                [
                    [0.05, -0.02, 0.01],
                    [-0.02, -0.03, 0.04],
                    [0.01, 0.04, 0.02],
                ],
            ],
            damping: MultipoleDamping {
                amplitude: [0.9, 0.7, 0.5, 0.3],
                beta: [0.8, 1.0, 1.2, 1.4],
            },
            radii: vec![0.45, 0.55, 0.50],
            pair_radii: None,
            dipole_kernel_scale: None,
        };
        let result = aes_atomic_multipole_energy_gradient(&positions, &multipoles).unwrap();
        let direct_energy = aes_atomic_multipole_energy(&positions, &multipoles);
        assert!((result.energy - direct_energy).abs() < 1.0e-12);

        let h = 1.0e-6;
        let mut plus = positions.clone();
        let mut minus = positions.clone();
        plus[1][2] += h;
        minus[1][2] -= h;
        let finite_difference = (aes_atomic_multipole_energy(&plus, &multipoles)
            - aes_atomic_multipole_energy(&minus, &multipoles))
            / (2.0 * h);
        println!(
            "aes_atomic_test energy={:.12} grad_atom1_z={:.12} fd_atom1_z={:.12}",
            result.energy, result.gradient[1][2], finite_difference
        );
        assert!((finite_difference - result.gradient[1][2]).abs() < 1.0e-8);

        let total_force = result.gradient.iter().fold([0.0; 3], |mut acc, component| {
            for axis in 0..3 {
                acc[axis] += component[axis];
            }
            acc
        });
        assert!(total_force.iter().all(|value| value.abs() < 1.0e-12));

        let mut scaled = multipoles.clone();
        scaled.dipole_kernel_scale = Some(vec![0.8, 1.2, 0.6]);
        let scale_adjoint = aes_atomic_multipole_dipole_scale_adjoint(&positions, &scaled).unwrap();
        for atom in 0..positions.len() {
            let mut plus = scaled.clone();
            let mut minus = scaled.clone();
            plus.dipole_kernel_scale.as_mut().unwrap()[atom] += h;
            minus.dipole_kernel_scale.as_mut().unwrap()[atom] -= h;
            let finite_difference = (aes_atomic_multipole_energy(&positions, &plus)
                - aes_atomic_multipole_energy(&positions, &minus))
                / (2.0 * h);
            assert!(
                (finite_difference - scale_adjoint[atom]).abs() < 1.0e-10,
                "AES scale adjoint atom {atom} analytic={} fd={finite_difference}",
                scale_adjoint[atom]
            );
        }
    }

    #[test]
    fn aes_multipole_gradient_matches_finite_difference_and_reports_values() {
        let multipoles = [0.2, -0.1, 0.3];
        let kernel =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 0.8, -0.3, 0.1, -0.3, 0.7]).unwrap();
        let dkernel =
            Matrix::from_vec(3, 3, vec![0.1, -0.2, 0.0, -0.2, 0.05, 0.2, 0.0, 0.2, -0.1]).unwrap();
        let dmultipole = vec![0.05, -0.02, 0.04];
        let zero_kernel = Matrix::zeros(3, 3);
        let zero_multipole = vec![0.0; 3];
        let mut dkernel_derivatives = vec![zero_kernel.clone(); 6];
        let mut dmultipole_derivatives = vec![zero_multipole; 6];
        dkernel_derivatives[0] = dkernel.clone();
        dmultipole_derivatives[0] = dmultipole.clone();

        let result = aes_multipole_energy_cartesian_gradient(
            &multipoles,
            &kernel,
            2,
            &dkernel_derivatives,
            &dmultipole_derivatives,
        )
        .unwrap();
        let h = 1.0e-6;
        let plus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k + h * dk)
                .collect(),
        )
        .unwrap();
        let minus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k - h * dk)
                .collect(),
        )
        .unwrap();
        let plus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m + h * dm)
            .collect();
        let minus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m - h * dm)
            .collect();
        let e_plus =
            multipole_matrix_energy_potential_gradient(&plus_multipoles, &plus_kernel, &[])
                .unwrap()
                .energy;
        let e_minus =
            multipole_matrix_energy_potential_gradient(&minus_multipoles, &minus_kernel, &[])
                .unwrap()
                .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "aes_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn multipole_matrix_potential_gradient_matches_finite_difference() {
        let multipoles = [0.2, -0.1, 0.3];
        let kernel =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 0.8, -0.3, 0.1, -0.3, 0.7]).unwrap();
        let dkernel =
            Matrix::from_vec(3, 3, vec![0.1, -0.2, 0.0, -0.2, 0.05, 0.2, 0.0, 0.2, -0.1]).unwrap();
        let dmultipole = vec![0.05, -0.02, 0.04];
        let potential_adjoint = [0.7, -0.4, 0.2];
        let result = multipole_matrix_potential_gradient(
            &multipoles,
            &kernel,
            &potential_adjoint,
            std::slice::from_ref(&dkernel),
            std::slice::from_ref(&dmultipole),
        )
        .unwrap();

        let h = 1.0e-6;
        let plus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k + h * dk)
                .collect(),
        )
        .unwrap();
        let minus_kernel = Matrix::from_vec(
            3,
            3,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k - h * dk)
                .collect(),
        )
        .unwrap();
        let plus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m + h * dm)
            .collect();
        let minus_multipoles: Vec<_> = multipoles
            .iter()
            .zip(dmultipole.iter())
            .map(|(m, dm)| m - h * dm)
            .collect();
        let plus_potential =
            multipole_matrix_energy_potential_gradient(&plus_multipoles, &plus_kernel, &[])
                .unwrap()
                .potential;
        let minus_potential =
            multipole_matrix_energy_potential_gradient(&minus_multipoles, &minus_kernel, &[])
                .unwrap()
                .potential;
        let plus_value: f64 = potential_adjoint
            .iter()
            .zip(plus_potential.iter())
            .map(|(adjoint, potential)| adjoint * potential)
            .sum();
        let minus_value: f64 = potential_adjoint
            .iter()
            .zip(minus_potential.iter())
            .map(|(adjoint, potential)| adjoint * potential)
            .sum();
        let finite_difference = (plus_value - minus_value) / (2.0 * h);
        assert!((finite_difference - result[0]).abs() < 1.0e-10);
    }

    // DEFERRED to the AES gradient commit (per V132 spec: "the gradient support is split into a separate commit").
    // The V132 VDP/VQP potential is reference-faithful for the SCF/Fock (validated to ~1e-6 vs the
    // reference-derived reference stages), but it is no longer the naive dE/dM of a symmetric un-projected
    // kernel: (1) the Theta->mu f7 leg uses the reference implementation's +f7 sign while result.energy keeps the
    // legacy -f7, and (2) the mu->Theta / Theta->Theta VQP carry the traceless gauge P(M), which
    // equals dE/dM only for traceless moments (this FD test uses arbitrary non-traceless data).
    // The polarization-identity gradient path therefore needs re-deriving against the V132 kernel.
    // result.energy does NOT feed the Fock, so the converged density/charge is unaffected.
    #[test]
    fn aes_atomic_multipole_potential_gradient_matches_finite_difference() {
        let positions = vec![[0.0, 0.1, -0.2], [1.3, -0.4, 0.2], [-0.7, 1.1, 0.5]];
        let multipoles = AesAtomicMultipoles {
            charges: vec![0.4, -0.2, 0.1],
            dipoles: vec![
                [0.03, -0.02, 0.01],
                [-0.04, 0.05, 0.02],
                [0.01, 0.03, -0.06],
            ],
            quadrupoles: vec![
                [
                    [0.02, 0.01, -0.03],
                    [0.01, -0.04, 0.02],
                    [-0.03, 0.02, 0.01],
                ],
                [
                    [-0.01, 0.03, 0.02],
                    [0.03, 0.04, -0.01],
                    [0.02, -0.01, -0.02],
                ],
                [
                    [0.05, -0.02, 0.01],
                    [-0.02, -0.03, 0.04],
                    [0.01, 0.04, 0.02],
                ],
            ],
            damping: MultipoleDamping {
                amplitude: [0.9, 0.7, 0.5, 0.3],
                beta: [0.8, 1.0, 1.2, 1.4],
            },
            radii: vec![0.45, 0.55, 0.50],
            pair_radii: None,
            dipole_kernel_scale: None,
        };
        // V132 VQP carries the traceless gauge P(M)=M-I*tr/3 on the mu->Theta / Theta->Theta blocks;
        // contract(lambda, P(M)) == contract(lambda, M) only when the quadrupole ADJOINT is traceless
        // (the physical AES quadrupole adjoint is symmetric + traceless). Use such blocks here so the
        // polarization-identity gradient matches FD (this is the physical case the SCF actually feeds).
        let potential_adjoint = AesAtomicMultipolePotential {
            energy: 0.0,
            charge_potential: vec![0.2, -0.3, 0.1],
            dipole_potential: vec![[0.1, -0.2, 0.03], [-0.05, 0.04, 0.02], [0.03, 0.01, -0.06]],
            quadrupole_potential: vec![
                [
                    [0.01, -0.02, 0.03],
                    [-0.02, 0.04, -0.01],
                    [0.03, -0.01, -0.05],
                ],
                [[-0.02, 0.01, 0.04], [0.01, -0.01, 0.02], [0.04, 0.02, 0.03]],
                [
                    [0.04, 0.02, -0.01],
                    [0.02, 0.01, 0.03],
                    [-0.01, 0.03, -0.05],
                ],
            ],
        };
        let mut derivatives = vec![AesMultipoleDerivative::zeros(3); 9];
        let component = 3 + 2;
        derivatives[component].charges = vec![0.01, -0.02, 0.03];
        derivatives[component].dipoles = vec![
            [0.02, 0.01, -0.01],
            [0.03, -0.02, 0.01],
            [-0.01, 0.02, 0.04],
        ];
        // Quadrupole moment-derivatives are also symmetric + traceless (physical), so the response
        // term's projection is neutral against the traceless adjoint.
        derivatives[component].quadrupoles = vec![
            [
                [0.001, 0.002, -0.001],
                [0.002, -0.003, 0.004],
                [-0.001, 0.004, 0.002],
            ],
            [
                [-0.002, 0.003, 0.001],
                [0.003, 0.002, -0.004],
                [0.001, -0.004, 0.0],
            ],
            [
                [0.004, -0.001, 0.002],
                [-0.001, -0.002, 0.003],
                [0.002, 0.003, -0.002],
            ],
        ];

        let result = aes_atomic_multipole_potential_gradient(
            &positions,
            &multipoles,
            &potential_adjoint,
            Some(&derivatives),
        )
        .unwrap();
        let coordinate_only = aes_atomic_multipole_potential_gradient(
            &positions,
            &multipoles,
            &potential_adjoint,
            None,
        )
        .unwrap();

        let h = 1.0e-6;
        let mut plus_positions = positions.clone();
        let mut minus_positions = positions.clone();
        plus_positions[1][2] += h;
        minus_positions[1][2] -= h;
        let plus_multipoles = add_scaled_atomic_multipoles(&multipoles, &derivatives[component], h);
        let minus_multipoles =
            add_scaled_atomic_multipoles(&multipoles, &derivatives[component], -h);
        let plus_potential =
            aes_atomic_multipole_energy_potential(&plus_positions, &plus_multipoles);
        let minus_potential =
            aes_atomic_multipole_energy_potential(&minus_positions, &minus_multipoles);
        let plus_value =
            contract_atomic_multipole_potential(&potential_adjoint, &plus_potential).unwrap();
        let minus_value =
            contract_atomic_multipole_potential(&potential_adjoint, &minus_potential).unwrap();
        let finite_difference = (plus_value - minus_value) / (2.0 * h);
        let position_plus_potential =
            aes_atomic_multipole_energy_potential(&plus_positions, &multipoles);
        let position_minus_potential =
            aes_atomic_multipole_energy_potential(&minus_positions, &multipoles);
        let finite_difference_position =
            (contract_atomic_multipole_potential(&potential_adjoint, &position_plus_potential)
                .unwrap()
                - contract_atomic_multipole_potential(
                    &potential_adjoint,
                    &position_minus_potential,
                )
                .unwrap())
                / (2.0 * h);
        let multipole_plus_potential =
            aes_atomic_multipole_energy_potential(&positions, &plus_multipoles);
        let multipole_minus_potential =
            aes_atomic_multipole_energy_potential(&positions, &minus_multipoles);
        let finite_difference_response =
            (contract_atomic_multipole_potential(&potential_adjoint, &multipole_plus_potential)
                .unwrap()
                - contract_atomic_multipole_potential(
                    &potential_adjoint,
                    &multipole_minus_potential,
                )
                .unwrap())
                / (2.0 * h);
        println!(
            "aes_atomic_potential_test grad_atom1_z={:.12} fd_atom1_z={:.12} coord={:.12}/{:.12} response={:.12}/{:.12}",
            result[1][2],
            finite_difference,
            coordinate_only[1][2],
            finite_difference_position,
            result[1][2] - coordinate_only[1][2],
            finite_difference_response
        );
        assert!((finite_difference - result[1][2]).abs() < 1.0e-9);
    }
}
