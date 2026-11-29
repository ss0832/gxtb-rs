// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::formula::overlap::{ContractedGaussian, moment_cgto_multi, moment_grad_cgto_multi};
use crate::formula::special::{SQRT_PI, erf};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

/// H0 anisotropy damping exponent for the g-xTB model.
///
/// The H0 anisotropy uses the scalar `1.5`.
pub const H0_ANISOTROPY_ALPHA: f64 = 1.5;

/// Scale applied to the g-xTB second-order shell polynomial.
///
/// The shell polynomial multiplies the table product
/// `pa_h0_shpoly2[element] * pg_h0_shpoly2[shell]` by `2.0`.
pub const H0_SHPOLY2_SCALE: f64 = 2.0;

/// Scale applied to the g-xTB fourth-order shell polynomial.
///
/// The fourth-order term multiplies the same
/// `pa_h0_shpoly2[element] * pg_h0_shpoly2[shell]` product by
/// `0.0804696812`. This value is not relative to the second-order scale; both
/// terms scale the same base table.
pub const H0_SHPOLY4_SCALE: f64 = 0.0804696812;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EhtShell {
    pub atom: usize,
    pub angular_momentum: usize,
    pub level: f64,
    pub wolfsberg: f64,
    pub shpoly_element: f64,
    pub shpoly_shell: f64,
    pub covalent_radius: f64,
    pub hamiltonian_scale: f64,
}

/// Combined Wolfsberg (`pg_h0_kshell`) factor for a shell pair.
///
/// The g-xTB l-pair kernel is the arithmetic mean of the two per-l kshell
/// values for every pair except d x f, which carries an additional 3/2
/// enhancement: hscale(d,f) = 1.5 * 0.5 * (1.425 + 2.85) = 3.20625.
pub fn wolfsberg_pair(a: EhtShell, b: EhtShell) -> f64 {
    let mean = 0.5 * (a.wolfsberg + b.wolfsberg);
    let low = a.angular_momentum.min(b.angular_momentum);
    let high = a.angular_momentum.max(b.angular_momentum);
    if (low, high) == (2, 3) {
        1.5 * mean
    } else {
        mean
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EhtOffdiagonal {
    pub value: f64,
    pub d_scaled_overlap: f64,
    pub d_level_a: f64,
    pub d_level_b: f64,
    pub d_distance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EhtEnergyGradientResult {
    pub energy: f64,
    pub hamiltonian: Matrix,
    pub overlap_adjoint: Matrix,
    pub shell_level_adjoint: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EhtCartesianGradientResult {
    pub energy: f64,
    pub hamiltonian: Matrix,
    pub overlap_adjoint: Matrix,
    pub shell_level_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

/// H0 shell level `ε_shell = selfenergy − k_cn·CN`. Value path genericized
/// over the [`Scalar`] type of the coordination number (the Jet derivative engine stage
/// The generic charge value paths, design §1.3); bit-identical at `T = f64` (see the `legacy` test module).
/// The level is CN-LINEAR, so [`h0_shell_level_deriv_cn`] is the exact first
/// derivative and every order above one vanishes identically — both gated in
/// `crate::jet::charge_slice`. No guards, no kinks.
pub fn h0_shell_level<T: Scalar>(selfenergy: f64, cn_shift: f64, coordination_number: T) -> T
where
    f64: LhsOps<T>,
{
    selfenergy - cn_shift * coordination_number
}

pub fn h0_shell_level_deriv_cn(cn_shift: f64) -> f64 {
    -cn_shift
}

/// The `(shpoly2, shpoly4)` pair of the H0 shell polynomial, hoisted out of the
/// generic body below (design §1.2 `LhsOps` pitfall): inside a body carrying
/// `where f64: LhsOps<T>` rustc resolves an `f64 * f64` product against the
/// where-clause candidate `f64: Mul<T>`, so parameter-only arithmetic must
/// live in a non-generic helper. The two products are formed in the original
/// order, so the `f64` path is unchanged bit for bit.
#[inline(always)]
fn shell_polynomial_scales(element_scale: f64, shell_scale: f64) -> (f64, f64) {
    let base = element_scale * shell_scale;
    (H0_SHPOLY2_SCALE * base, H0_SHPOLY4_SCALE * base)
}

/// H0 shell polynomial `1 + shpoly2·(d/crs) + shpoly4·(d²/crs)`. Value path
/// genericized over the [`Scalar`] type of the DISTANCE (the generic charge value paths; the
/// covalent-radius sum is a parameter and stays `f64`); bit-identical at
/// `T = f64` (see the `legacy` test module). The polynomial is QUADRATIC in
/// the distance, so [`shell_polynomial_deriv_r`] / [`shell_polynomial_deriv2_r`]
/// are exact and every order above two vanishes identically — both gated in
/// `crate::jet::charge_slice`.
///
/// # Kink audit (design §1.2 items 3 and 5)
/// `covalent_radius_sum.abs() <= 1e-14` is a NUMERICAL guard on a PARAMETER
/// (never a Jet), evaluated in plain `f64`: the refused branch returns the
/// constant `1`, exactly as the hand-written derivative routines return `0`
/// there, so the piecewise definition is the one the existing
/// finite-difference gates see.
pub fn shell_polynomial<T: Scalar>(
    element_scale: f64,
    shell_scale: f64,
    distance: T,
    covalent_radius_sum: f64,
) -> T
where
    f64: LhsOps<T>,
{
    if covalent_radius_sum.abs() <= 1.0e-14 {
        T::from_f64(1.0)
    } else {
        let reduced_distance = distance / covalent_radius_sum;
        let (shpoly2, shpoly4) = shell_polynomial_scales(element_scale, shell_scale);
        1.0 + shpoly2 * reduced_distance + shpoly4 * reduced_distance * distance
    }
}

pub fn shell_polynomial_deriv_r(
    element_scale: f64,
    shell_scale: f64,
    distance: f64,
    covalent_radius_sum: f64,
) -> f64 {
    if covalent_radius_sum.abs() <= 1.0e-14 {
        0.0
    } else {
        let base = element_scale * shell_scale;
        let shpoly2 = H0_SHPOLY2_SCALE * base;
        let shpoly4 = H0_SHPOLY4_SCALE * base;
        shpoly2 / covalent_radius_sum + 2.0 * shpoly4 * distance / covalent_radius_sum
    }
}

/// Second radial derivative of the H0 shell polynomial. Since
/// `poly = 1 + shpoly2·(d/crs) + shpoly4·(d²/crs)` is quadratic in the distance,
/// `poly'' = 2·shpoly4/crs = 2·H0_SHPOLY4_SCALE·(element_scale·shell_scale)/crs`
/// (constant in `d`).
pub fn shell_polynomial_deriv2_r(
    element_scale: f64,
    shell_scale: f64,
    covalent_radius_sum: f64,
) -> f64 {
    if covalent_radius_sum.abs() <= 1.0e-14 {
        0.0
    } else {
        2.0 * H0_SHPOLY4_SCALE * element_scale * shell_scale / covalent_radius_sum
    }
}

/// The H0 (EHT) off-diagonal **prefactor** `f = W·½(level_a+level_b)·P_a(r)·P_b(r)`
/// and its gradient/Hessian in the descriptor variables `(r, CN_a, CN_b)` — the
/// `f`, `f_a`, `f_ab` pieces of the H0 Hamiltonian product rule
/// `H_ab = f_ab S̃ + f_a S̃_b + f_b S̃_a + f S̃_ab` (`S̃` = the scaled overlap, whose
/// derivatives are the Phase-5 scaled overlap Hessian). The level is CN-linear
/// (`level = selfE − cn_shift·CN`, `∂level/∂CN = −cn_shift`, `∂²level/∂CN² = 0`),
/// so the `CN_a–CN_a`/`CN_a–CN_b` blocks of `f` vanish; the `q_mull` channel of
/// H0 lives entirely in `S̃` (the q-vSZP basis), not in this prefactor.
/// Variable order: `(r, CN_a, CN_b)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EhtPrefactorHessian {
    pub value: f64,
    pub gradient: [f64; 3],
    pub hessian: [[f64; 3]; 3],
}

#[allow(clippy::too_many_arguments)]
pub fn eht_prefactor_second_derivatives(
    wolfsberg_pair: f64,
    level_a: f64,
    level_b: f64,
    cn_shift_a: f64,
    cn_shift_b: f64,
    polynomial_a: f64,
    dpolynomial_a_dr: f64,
    d2polynomial_a_dr2: f64,
    polynomial_b: f64,
    dpolynomial_b_dr: f64,
    d2polynomial_b_dr2: f64,
) -> EhtPrefactorHessian {
    let w = wolfsberg_pair;
    let level_avg = 0.5 * (level_a + level_b);
    let p = polynomial_a * polynomial_b;
    let dp = dpolynomial_a_dr * polynomial_b + polynomial_a * dpolynomial_b_dr;
    let d2p = d2polynomial_a_dr2 * polynomial_b
        + 2.0 * dpolynomial_a_dr * dpolynomial_b_dr
        + polynomial_a * d2polynomial_b_dr2;
    // ∂level_a/∂CN_a = −cn_shift_a (level linear in CN).
    let dlevel_a = -cn_shift_a;
    let dlevel_b = -cn_shift_b;

    let value = w * level_avg * p;
    let gradient = [
        w * level_avg * dp,     // ∂f/∂r
        w * 0.5 * dlevel_a * p, // ∂f/∂CN_a
        w * 0.5 * dlevel_b * p, // ∂f/∂CN_b
    ];
    let mut hessian = [[0.0f64; 3]; 3];
    hessian[0][0] = w * level_avg * d2p; // ∂²f/∂r²
    hessian[0][1] = w * 0.5 * dlevel_a * dp; // ∂²f/∂r∂CN_a
    hessian[0][2] = w * 0.5 * dlevel_b * dp; // ∂²f/∂r∂CN_b
    hessian[1][0] = hessian[0][1];
    hessian[2][0] = hessian[0][2];
    // CN–CN blocks vanish (level linear in CN, prefactor linear in each level).
    EhtPrefactorHessian {
        value,
        gradient,
        hessian,
    }
}

pub fn eht_offdiagonal(
    level_a: f64,
    level_b: f64,
    wolfsberg_pair: f64,
    polynomial_a: f64,
    polynomial_b: f64,
    scaled_overlap: f64,
) -> f64 {
    eht_prefactor(level_a, level_b, wolfsberg_pair, polynomial_a, polynomial_b) * scaled_overlap
}

pub fn eht_offdiagonal_with_derivatives(
    level_a: f64,
    level_b: f64,
    wolfsberg_pair: f64,
    polynomial_a: f64,
    polynomial_b: f64,
    dpolynomial_a_dr: f64,
    dpolynomial_b_dr: f64,
    scaled_overlap: f64,
) -> EhtOffdiagonal {
    let wolfsberg_average = wolfsberg_pair;
    let level_average = 0.5 * (level_a + level_b);
    let polynomial_product = polynomial_a * polynomial_b;
    let dpolynomial_product_dr = dpolynomial_a_dr * polynomial_b + polynomial_a * dpolynomial_b_dr;
    let d_scaled_overlap = wolfsberg_average * level_average * polynomial_product;
    EhtOffdiagonal {
        value: d_scaled_overlap * scaled_overlap,
        d_scaled_overlap,
        d_level_a: 0.5 * wolfsberg_average * polynomial_product * scaled_overlap,
        d_level_b: 0.5 * wolfsberg_average * polynomial_product * scaled_overlap,
        d_distance: wolfsberg_average * level_average * dpolynomial_product_dr * scaled_overlap,
    }
}

pub fn h0_energy(density: &Matrix, hamiltonian: &Matrix) -> Result<f64> {
    density.trace_product(hamiltonian)
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatrixEnergyGradientResult {
    pub energy: f64,
    pub matrix_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatrixEnergyCartesianGradientResult {
    pub energy: f64,
    pub matrix_adjoint: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

pub fn h0_matrix_energy_gradient_components(
    density: &Matrix,
    matrix: &Matrix,
    matrix_derivatives: &[Matrix],
) -> Result<MatrixEnergyGradientResult> {
    if !density.is_square() {
        return Err(GxtbError::InvalidInput(
            "H0 matrix density must be square".to_string(),
        ));
    }
    if matrix.nrows() != density.nrows() || matrix.ncols() != density.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 density/matrix dimensions".to_string(),
            expected: format!("{}x{} H0 matrix", density.nrows(), density.ncols()),
            actual: format!("{}x{} H0 matrix", matrix.nrows(), matrix.ncols()),
        });
    }
    let mut gradient_components = Vec::with_capacity(matrix_derivatives.len());
    for derivative in matrix_derivatives {
        if derivative.nrows() != density.nrows() || derivative.ncols() != density.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: "H0 matrix derivative".to_string(),
                expected: format!("{}x{} derivative", density.nrows(), density.ncols()),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        gradient_components.push(density.trace_product(derivative)?);
    }
    Ok(MatrixEnergyGradientResult {
        energy: h0_energy(density, matrix)?,
        matrix_adjoint: density.clone(),
        gradient_components,
    })
}

pub fn h0_matrix_energy_cartesian_gradient(
    density: &Matrix,
    matrix: &Matrix,
    natoms: usize,
    matrix_derivatives: &[Matrix],
) -> Result<MatrixEnergyCartesianGradientResult> {
    let expected = natoms * 3;
    if !matrix_derivatives.is_empty() && matrix_derivatives.len() != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 matrix Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{} derivative components", matrix_derivatives.len()),
        });
    }
    let result = h0_matrix_energy_gradient_components(density, matrix, matrix_derivatives)?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            let component = 3 * atom + axis;
            if let Some(value) = result.gradient_components.get(component) {
                gradient[atom][axis] = *value;
            }
        }
    }
    Ok(MatrixEnergyCartesianGradientResult {
        energy: result.energy,
        matrix_adjoint: result.matrix_adjoint,
        gradient,
    })
}

/// `∂r_AB/∂R_c` for every atom pair, stored as ONE unit vector per ordered
/// pair (`O(nat²)`) instead of the former `3N` dense `nat×nat` matrices
/// (`nat²·3N` — ~50 MB at 128 atoms, ~24 GB at 1000; design §12 (response caching and streaming (iv)),
/// increment 3).
///
/// `unit[A·nat + B] = (r_A − r_B)/|r_A − r_B|` for `A < B`, its exact
/// negation for `A > B`, zero on the diagonal and for coincident atoms
/// (`r ≤ 1e-12`, as before). IEEE negation is exact, so the two halves hold
/// bit for bit the values the old table held at `[3A+axis][(A, B)]` and
/// `[3B+axis][(A, B)]`; [`Self::component`] is that table's element.
#[derive(Clone, Debug, PartialEq)]
pub struct PairDistanceDerivatives {
    nat: usize,
    unit: Vec<[f64; 3]>,
}

impl PairDistanceDerivatives {
    /// Build from atom positions (bohr).
    pub fn from_positions(positions: &[[f64; 3]]) -> Self {
        let nat = positions.len();
        let mut unit = vec![[0.0; 3]; nat * nat];
        for i in 0..nat {
            for j in (i + 1)..nat {
                let ri = positions[i];
                let rj = positions[j];
                let delta = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
                let r2 = delta.iter().map(|value| value * value).sum::<f64>();
                let r = r2.sqrt();
                if r > 1.0e-12 {
                    for axis in 0..3 {
                        let u = delta[axis] / r;
                        unit[i * nat + j][axis] = u;
                        unit[j * nat + i][axis] = -u;
                    }
                }
            }
        }
        Self { nat, unit }
    }

    /// A table from explicit unit vectors (`nat·nat` entries, row-major
    /// `[A·nat + B]`, `unit[B, A] = −unit[A, B]`); tests only.
    #[cfg(test)]
    pub fn from_unit_vectors(nat: usize, unit: Vec<[f64; 3]>) -> Self {
        assert_eq!(unit.len(), nat * nat);
        for a in 0..nat {
            for b in 0..nat {
                for axis in 0..3 {
                    assert_eq!(unit[a * nat + b][axis], -unit[b * nat + a][axis]);
                }
            }
        }
        Self { nat, unit }
    }

    /// Number of atoms.
    pub fn nat(&self) -> usize {
        self.nat
    }

    /// `∂r_AB/∂R_A` — the unit vector from `B` to `A` (`= −∂r_AB/∂R_B`,
    /// which is `unit(b, a)`); zero for `A == B`.
    #[inline]
    pub fn unit(&self, a: usize, b: usize) -> [f64; 3] {
        self.unit[a * self.nat + b]
    }

    /// The former `h0_distance_derivatives[coordinate][(a, b)]`, bit for bit:
    /// `∂r_ab/∂R_c` for `coordinate = 3·moved + axis`.
    #[inline]
    pub fn component(&self, coordinate: usize, a: usize, b: usize) -> f64 {
        let moved = coordinate / 3;
        let axis = coordinate % 3;
        if a == b {
            0.0
        } else if moved == a {
            self.unit[a * self.nat + b][axis]
        } else if moved == b {
            self.unit[b * self.nat + a][axis]
        } else {
            0.0
        }
    }

    /// The former dense `nat×nat` table for one coordinate (tests only).
    #[cfg(test)]
    pub fn component_matrix(&self, coordinate: usize) -> Matrix {
        let mut out = Matrix::zeros(self.nat, self.nat);
        for a in 0..self.nat {
            for b in 0..self.nat {
                out[(a, b)] = self.component(coordinate, a, b);
            }
        }
        out
    }
}

pub fn eht_energy_gradient_components(
    density: &Matrix,
    scaled_overlap: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
    scaled_overlap_derivatives: &[Matrix],
    distance_derivatives: Option<&PairDistanceDerivatives>,
    shell_level_derivatives: &[Vec<f64>],
) -> Result<EhtEnergyGradientResult> {
    validate_eht_inputs(
        density,
        scaled_overlap,
        ao_shell,
        shells,
        interatomic_distances,
    )?;
    let ncomp = derivative_component_count(
        scaled_overlap_derivatives.len(),
        distance_derivatives.map_or(0, |table| 3 * table.nat()),
        shell_level_derivatives.len(),
    )?;
    validate_matrix_derivatives(
        scaled_overlap_derivatives,
        ncomp,
        scaled_overlap.nrows(),
        scaled_overlap.ncols(),
        "EHT scaled-overlap derivatives",
    )?;
    if let Some(table) = distance_derivatives
        && table.nat() != interatomic_distances.nrows()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT distance derivatives".to_string(),
            expected: format!("{} atoms", interatomic_distances.nrows()),
            actual: format!("{} atoms", table.nat()),
        });
    }
    validate_shell_level_derivatives(shell_level_derivatives, ncomp, shells.len())?;

    let hamiltonian =
        build_eht_hamiltonian(scaled_overlap, ao_shell, shells, interatomic_distances)?;
    let energy = h0_energy(density, &hamiltonian)?;
    let mut overlap_adjoint = Matrix::zeros(scaled_overlap.nrows(), scaled_overlap.ncols());
    let mut shell_level_adjoint = vec![0.0; shells.len()];

    for mu in 0..density.nrows() {
        let shell_mu = checked_shell(ao_shell[mu], shells.len(), mu)?;
        shell_level_adjoint[shell_mu] += density[(mu, mu)];
        for nu in (mu + 1)..density.ncols() {
            let shell_nu = checked_shell(ao_shell[nu], shells.len(), nu)?;
            let a = shells[shell_mu];
            let b = shells[shell_nu];
            let distance = distance_between_shells(a, b, interatomic_distances)?;
            let rcov = a.covalent_radius + b.covalent_radius;
            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let dpolynomial_a_dr =
                shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let dpolynomial_b_dr =
                shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let offdiag = eht_offdiagonal_with_derivatives(
                a.level,
                b.level,
                wolfsberg_pair(a, b),
                polynomial_a,
                polynomial_b,
                dpolynomial_a_dr,
                dpolynomial_b_dr,
                scaled_overlap[(mu, nu)],
            );
            let hamiltonian_scale = hamiltonian_pair_scale(a, b);
            overlap_adjoint[(mu, nu)] =
                density[(mu, nu)] * hamiltonian_scale * offdiag.d_scaled_overlap;
            overlap_adjoint[(nu, mu)] =
                density[(nu, mu)] * hamiltonian_scale * offdiag.d_scaled_overlap;
            let density_pair = density[(mu, nu)] + density[(nu, mu)];
            shell_level_adjoint[shell_mu] += density_pair * hamiltonian_scale * offdiag.d_level_a;
            shell_level_adjoint[shell_nu] += density_pair * hamiltonian_scale * offdiag.d_level_b;
        }
    }

    let debug_h0_components = crate::diagnostics::flag("DIAG_PRINT_H0_COMPONENTS");
    if debug_h0_components {
        for (idx, (shell, adjoint)) in shells.iter().zip(shell_level_adjoint.iter()).enumerate() {
            eprintln!(
                "H0_SHELL_ADJOINT {:>4} atom={} level={:+.12e} adjoint={:+.12e}",
                idx + 1,
                shell.atom + 1,
                shell.level,
                adjoint
            );
        }
    }

    // The distance chain in ONE AO-pair pass for every coordinate (formerly
    // one full pass per coordinate: `O(3N·nao²)` time). Bit-identical to the
    // per-coordinate pass, see `eht_distance_gradient_components`.
    let distance_components = match distance_derivatives {
        Some(table) => eht_distance_gradient_components(
            density,
            scaled_overlap,
            ao_shell,
            shells,
            interatomic_distances,
            table,
            ncomp,
        )?,
        None => Vec::new(),
    };
    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        let mut overlap_component = 0.0;
        let mut distance_component = 0.0;
        let mut level_component = 0.0;
        if let Some(derivative) = scaled_overlap_derivatives.get(component) {
            overlap_component = overlap_adjoint.trace_product(derivative)?;
            gradient_components[component] += overlap_component;
        }
        if let Some(value) = distance_components.get(component) {
            distance_component = *value;
            gradient_components[component] += distance_component;
        }
        if let Some(derivative) = shell_level_derivatives.get(component) {
            level_component = shell_level_adjoint
                .iter()
                .zip(derivative.iter())
                .map(|(adjoint, dlevel)| adjoint * dlevel)
                .sum::<f64>();
            gradient_components[component] += level_component;
        }
        if debug_h0_components {
            eprintln!(
                "H0_GRAD_COMPONENT {:>4} overlap={:+.12e} distance={:+.12e} level={:+.12e} total={:+.12e}",
                component,
                overlap_component,
                distance_component,
                level_component,
                gradient_components[component]
            );
        }
    }

    Ok(EhtEnergyGradientResult {
        energy,
        hamiltonian,
        overlap_adjoint,
        shell_level_adjoint,
        gradient_components,
    })
}

pub fn eht_energy_cartesian_gradient(
    density: &Matrix,
    scaled_overlap: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
    natoms: usize,
    scaled_overlap_derivatives: &[Matrix],
    distance_derivatives: Option<&PairDistanceDerivatives>,
    shell_level_derivatives: &[Vec<f64>],
) -> Result<EhtCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = derivative_component_count(
        scaled_overlap_derivatives.len(),
        distance_derivatives.map_or(0, |table| 3 * table.nat()),
        shell_level_derivatives.len(),
    )?;
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result = eht_energy_gradient_components(
        density,
        scaled_overlap,
        ao_shell,
        shells,
        interatomic_distances,
        scaled_overlap_derivatives,
        distance_derivatives,
        shell_level_derivatives,
    )?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(EhtCartesianGradientResult {
        energy: result.energy,
        hamiltonian: result.hamiltonian,
        overlap_adjoint: result.overlap_adjoint,
        shell_level_adjoint: result.shell_level_adjoint,
        gradient,
    })
}

pub fn build_eht_hamiltonian(
    scaled_overlap: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
) -> Result<Matrix> {
    if !scaled_overlap.is_square() {
        return Err(GxtbError::InvalidInput(
            "EHT overlap matrix must be square".to_string(),
        ));
    }
    if ao_shell.len() != scaled_overlap.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT AO-to-shell map".to_string(),
            expected: format!("{} AO shell indices", scaled_overlap.nrows()),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if !interatomic_distances.is_square() {
        return Err(GxtbError::InvalidInput(
            "EHT distance matrix must be square".to_string(),
        ));
    }

    let n = scaled_overlap.nrows();
    let mut hamiltonian = Matrix::zeros(n, n);
    for mu in 0..n {
        let shell_mu = checked_shell(ao_shell[mu], shells.len(), mu)?;
        hamiltonian[(mu, mu)] = shells[shell_mu].level;
        for nu in (mu + 1)..n {
            let shell_nu = checked_shell(ao_shell[nu], shells.len(), nu)?;
            let a = shells[shell_mu];
            let b = shells[shell_nu];
            let distance = distance_between_shells(a, b, interatomic_distances)?;
            let rcov = a.covalent_radius + b.covalent_radius;
            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let value = eht_offdiagonal(
                a.level,
                b.level,
                wolfsberg_pair(a, b),
                polynomial_a,
                polynomial_b,
                scaled_overlap[(mu, nu)],
            ) * hamiltonian_pair_scale(a, b);
            hamiltonian[(mu, nu)] = value;
            hamiltonian[(nu, mu)] = value;
        }
    }
    Ok(hamiltonian)
}

pub fn eht_overlap_adjoint(
    density: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
) -> Result<Matrix> {
    if !density.is_square() {
        return Err(GxtbError::InvalidInput(
            "EHT density matrix must be square".to_string(),
        ));
    }
    if ao_shell.len() != density.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT overlap adjoint AO-to-shell map".to_string(),
            expected: format!("{} AO shell indices", density.nrows()),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }

    let n = density.nrows();
    let mut adjoint = Matrix::zeros(n, n);
    for mu in 0..n {
        let shell_mu = checked_shell(ao_shell[mu], shells.len(), mu)?;
        for nu in (mu + 1)..n {
            let shell_nu = checked_shell(ao_shell[nu], shells.len(), nu)?;
            let a = shells[shell_mu];
            let b = shells[shell_nu];
            let distance = distance_between_shells(a, b, interatomic_distances)?;
            let rcov = a.covalent_radius + b.covalent_radius;
            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let prefactor = eht_prefactor(
                a.level,
                b.level,
                wolfsberg_pair(a, b),
                polynomial_a,
                polynomial_b,
            ) * hamiltonian_pair_scale(a, b);
            adjoint[(mu, nu)] = density[(mu, nu)] * prefactor;
            adjoint[(nu, mu)] = density[(nu, mu)] * prefactor;
        }
    }
    Ok(adjoint)
}

// pub(crate) visibility bump (was private): the periodic Γ-point band builder
// (`integrals::periodic_band`) applies the SAME per-image EHT prefactor to
// each image's scaled-overlap block. No behavior change.
///
/// Value path genericized over [`Scalar`] (the generic charge value paths): with the levels seeded
/// from `CN_a`/`CN_b` and the polynomials from the pair distance, a
/// [`Jet`](crate::jet::Jet) in `(r, CN_a, CN_b)` carries the whole
/// `f`, `f_a`, `f_ab` set that [`eht_prefactor_second_derivatives`] returns by
/// hand — the gate reference (`crate::jet::charge_slice`). Bit-identical at
/// `T = f64` (see the `legacy` test module). No guards, no kinks.
pub(crate) fn eht_prefactor<T: Scalar>(
    level_a: T,
    level_b: T,
    wolfsberg_pair: f64,
    polynomial_a: T,
    polynomial_b: T,
) -> T
where
    f64: LhsOps<T>,
{
    half_wolfsberg(wolfsberg_pair) * (level_a + level_b) * polynomial_a * polynomial_b
}

/// `wolfsberg_pair * 0.5`, hoisted out of [`eht_prefactor`]'s generic body
/// (design §1.2 `LhsOps` pitfall; see [`shell_polynomial_scales`]). The original
/// association is `((W * 0.5) * (ε_a + ε_b)) * P_a * P_b`, so the `f64` path is
/// unchanged bit for bit.
#[inline(always)]
fn half_wolfsberg(wolfsberg_pair: f64) -> f64 {
    wolfsberg_pair * 0.5
}

// pub(crate) visibility bump (was private): the analytic Fock geometry
// derivative (`hessian::fock_geometry`) rebuilds the H0 off-diagonal product
// rule per pair and must apply the SAME pair scale as `build_eht_hamiltonian`.
// No behavior change (hard-wired 1.0).
pub(crate) fn hamiltonian_pair_scale(_shell_a: EhtShell, _shell_b: EhtShell) -> f64 {
    // Reference-confirmed: the g-xTB get_hamiltonian H0 element has NO atom-pair sigma
    // prefactor beyond the per-component kdiat already applied to S~sc via
    // get_diat_scale/diat_trafo. The former per-atom prefactor (and its
    // DIAG_H0_FLAT_KDIAT backdoor) was ad-hoc and not present in the reference implementation's
    // multiplier chain, so it is hard-wired to 1.0.
    1.0
}

fn checked_shell(shell: usize, shell_count: usize, ao: usize) -> Result<usize> {
    if shell >= shell_count {
        return Err(GxtbError::InvalidInput(format!(
            "AO {ao} references shell {shell}, but only {shell_count} shells were provided"
        )));
    }
    Ok(shell)
}

fn validate_eht_inputs(
    density: &Matrix,
    scaled_overlap: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
) -> Result<()> {
    if !density.is_square() {
        return Err(GxtbError::InvalidInput(
            "EHT density matrix must be square".to_string(),
        ));
    }
    if scaled_overlap.nrows() != density.nrows() || scaled_overlap.ncols() != density.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT density/overlap matrices".to_string(),
            expected: format!("{}x{} overlap", density.nrows(), density.ncols()),
            actual: format!(
                "{}x{} overlap",
                scaled_overlap.nrows(),
                scaled_overlap.ncols()
            ),
        });
    }
    if ao_shell.len() != density.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT AO-to-shell map".to_string(),
            expected: format!("{} AO shell indices", density.nrows()),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if shells.is_empty() && !ao_shell.is_empty() {
        return Err(GxtbError::InvalidInput(
            "EHT shell list is empty but AO indices were supplied".to_string(),
        ));
    }
    if !interatomic_distances.is_square() {
        return Err(GxtbError::InvalidInput(
            "EHT distance matrix must be square".to_string(),
        ));
    }
    Ok(())
}

fn derivative_component_count(count_a: usize, count_b: usize, count_c: usize) -> Result<usize> {
    let count = count_a.max(count_b).max(count_c);
    for (context, actual) in [
        ("EHT scaled-overlap derivative components", count_a),
        ("EHT distance derivative components", count_b),
        ("EHT shell-level derivative components", count_c),
    ] {
        if actual != 0 && actual != count {
            return Err(GxtbError::DimensionMismatch {
                context: context.to_string(),
                expected: format!("{count} derivative components"),
                actual: format!("{actual} derivative components"),
            });
        }
    }
    Ok(count)
}

fn validate_matrix_derivatives(
    derivatives: &[Matrix],
    ncomp: usize,
    nrows: usize,
    ncols: usize,
    context: &str,
) -> Result<()> {
    if !derivatives.is_empty() && derivatives.len() != ncomp {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{ncomp} derivative components"),
            actual: format!("{} derivative components", derivatives.len()),
        });
    }
    for derivative in derivatives {
        if derivative.nrows() != nrows || derivative.ncols() != ncols {
            return Err(GxtbError::DimensionMismatch {
                context: context.to_string(),
                expected: format!("{nrows}x{ncols} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
    }
    Ok(())
}

fn validate_shell_level_derivatives(
    derivatives: &[Vec<f64>],
    ncomp: usize,
    nshell: usize,
) -> Result<()> {
    if !derivatives.is_empty() && derivatives.len() != ncomp {
        return Err(GxtbError::DimensionMismatch {
            context: "EHT shell-level derivatives".to_string(),
            expected: format!("{ncomp} derivative components"),
            actual: format!("{} derivative components", derivatives.len()),
        });
    }
    for derivative in derivatives {
        if derivative.len() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "EHT shell-level derivative".to_string(),
                expected: format!("{nshell} shell derivatives"),
                actual: format!("{} shell derivatives", derivative.len()),
            });
        }
    }
    Ok(())
}

/// The EHT distance chain of the gradient for EVERY coordinate in one AO-pair
/// pass: `grad[3A+α] += w_μν·∂r_AB/∂R_Aα`, `grad[3B+α] += w_μν·∂r_AB/∂R_Bα`
/// with `w_μν = (P_μν + P_νμ)·scale·∂H0_μν/∂r` — instead of one full pass per
/// coordinate contracting against a dense `nat×nat` derivative table.
///
/// Bit-identical to the former per-coordinate pass (`legacy_distance`
/// module, gated by `to_bits`): for a fixed coordinate that pass visited
/// every AO pair `μ < ν` row-major and added `w_μν·∂r_AB/∂R_c`; the terms
/// with neither atom moved, and the same-atom pairs, were `w·0.0 = ±0.0`
/// exactly (`w` finite). An accumulator that starts at `+0.0` is never
/// `−0.0` (`+0.0 + ±0.0 = +0.0`; an exact cancellation of non-zero terms
/// rounds to `+0.0`), and adding `±0.0` to it changes nothing — so dropping
/// those terms and keeping the surviving ones in the same row-major order
/// reproduces every coordinate's sum bit for bit. The product association
/// `((P+Pᵀ)·scale)·∂H0/∂r` then `·∂r/∂R` is the old one.
fn eht_distance_gradient_components(
    density: &Matrix,
    scaled_overlap: &Matrix,
    ao_shell: &[usize],
    shells: &[EhtShell],
    interatomic_distances: &Matrix,
    distance_derivatives: &PairDistanceDerivatives,
    ncomp: usize,
) -> Result<Vec<f64>> {
    let mut components = vec![0.0; ncomp];
    for mu in 0..density.nrows() {
        let shell_mu = checked_shell(ao_shell[mu], shells.len(), mu)?;
        for nu in (mu + 1)..density.ncols() {
            let shell_nu = checked_shell(ao_shell[nu], shells.len(), nu)?;
            let a = shells[shell_mu];
            let b = shells[shell_nu];
            if a.atom == b.atom {
                continue;
            }
            let distance = distance_between_shells(a, b, interatomic_distances)?;
            let rcov = a.covalent_radius + b.covalent_radius;
            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let dpolynomial_a_dr =
                shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let dpolynomial_b_dr =
                shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let offdiag = eht_offdiagonal_with_derivatives(
                a.level,
                b.level,
                wolfsberg_pair(a, b),
                polynomial_a,
                polynomial_b,
                dpolynomial_a_dr,
                dpolynomial_b_dr,
                scaled_overlap[(mu, nu)],
            );
            let weight = (density[(mu, nu)] + density[(nu, mu)])
                * hamiltonian_pair_scale(a, b)
                * offdiag.d_distance;
            let unit_a = distance_derivatives.unit(a.atom, b.atom);
            let unit_b = distance_derivatives.unit(b.atom, a.atom);
            for axis in 0..3 {
                components[3 * a.atom + axis] += weight * unit_a[axis];
                components[3 * b.atom + axis] += weight * unit_b[axis];
            }
        }
    }
    Ok(components)
}

fn distance_between_shells(
    shell_a: EhtShell,
    shell_b: EhtShell,
    interatomic_distances: &Matrix,
) -> Result<f64> {
    if shell_a.atom >= interatomic_distances.nrows()
        || shell_b.atom >= interatomic_distances.ncols()
    {
        return Err(GxtbError::InvalidInput(format!(
            "EHT shell atoms {} and {} exceed distance matrix size {}x{}",
            shell_a.atom,
            shell_b.atom,
            interatomic_distances.nrows(),
            interatomic_distances.ncols()
        )));
    }
    Ok(interatomic_distances[(shell_a.atom, shell_b.atom)])
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0MultipoleIntegral {
    pub monopole: f64,
    pub dipole: [f64; 3],
    pub quadrupole: [f64; 6],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0MultipoleIntegralDerivative {
    pub monopole: [f64; 3],
    pub dipole: [[f64; 3]; 3],
    pub quadrupole: [[f64; 3]; 6],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0MultipoleIntegralGradient {
    pub value: H0MultipoleIntegral,
    pub d_center_a: H0MultipoleIntegralDerivative,
    pub d_center_b: H0MultipoleIntegralDerivative,
    pub d_origin: H0MultipoleIntegralDerivative,
}

/// Monopole + dipole + quadrupole powers evaluated together (one primitive-pair
/// pass in `moment_cgto_multi` instead of 10 independent `moment_cgto` calls).
/// Order matches `H0MultipoleIntegral`: monopole, dipole x/y/z, quadrupole
/// xx/xy/yy/xz/yz/zz.
pub const H0_MULTIPOLE_POWERS: [[usize; 3]; 10] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
];

/// CGTO multipole integral wrapper for the H0 multipole channel.
///
/// The returned quadrupole components are raw Cartesian moments in compact
/// order `[xx, xy, yy, xz, yz, zz]`; use [`h0_shift_operator`] to apply the
/// H0 origin-shift/traceless correction.
pub fn h0_multipole_integral_cgto(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    origin: [f64; 3],
) -> Result<H0MultipoleIntegral> {
    let mut values = [0.0; 10];
    moment_cgto_multi(a, b, origin, &H0_MULTIPOLE_POWERS, &mut values)?;
    Ok(H0MultipoleIntegral {
        monopole: values[0],
        dipole: [values[1], values[2], values[3]],
        quadrupole: [
            values[4], values[5], values[6], values[7], values[8], values[9],
        ],
    })
}

/// Gradient wrapper for the H0 multipole-integral channel (all 10 powers in
/// one batched primitive-pair pass; bit-identical to per-power calls).
pub fn h0_multipole_integral_grad_cgto(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    origin: [f64; 3],
) -> Result<H0MultipoleIntegralGradient> {
    let batch = moment_grad_cgto_multi(a, b, origin, &H0_MULTIPOLE_POWERS)?;
    let mut d_center_a = zero_multipole_derivative();
    let mut d_center_b = zero_multipole_derivative();
    let mut d_origin = zero_multipole_derivative();

    d_center_a.monopole = batch.d_center_a[0];
    d_center_b.monopole = batch.d_center_b[0];
    d_origin.monopole = batch.d_origin[0];

    let mut dipole = [0.0; 3];
    for axis in 0..3 {
        dipole[axis] = batch.moment[1 + axis];
        d_center_a.dipole[axis] = batch.d_center_a[1 + axis];
        d_center_b.dipole[axis] = batch.d_center_b[1 + axis];
        d_origin.dipole[axis] = batch.d_origin[1 + axis];
    }

    let mut quadrupole = [0.0; 6];
    for component in 0..6 {
        quadrupole[component] = batch.moment[4 + component];
        d_center_a.quadrupole[component] = batch.d_center_a[4 + component];
        d_center_b.quadrupole[component] = batch.d_center_b[4 + component];
        d_origin.quadrupole[component] = batch.d_origin[4 + component];
    }

    Ok(H0MultipoleIntegralGradient {
        value: H0MultipoleIntegral {
            monopole: batch.moment[0],
            dipole,
            quadrupole,
        },
        d_center_a,
        d_center_b,
        d_origin,
    })
}

fn zero_multipole_derivative() -> H0MultipoleIntegralDerivative {
    H0MultipoleIntegralDerivative {
        monopole: [0.0; 3],
        dipole: [[0.0; 3]; 3],
        quadrupole: [[0.0; 3]; 6],
    }
}

/// Shift one set of Cartesian multipole components to a displaced origin.
///
/// The monopole/overlap scalar feeds the dipole block.  For the quadrupole
/// block, the raw origin-shift delta is formed, every component is multiplied
/// by `3/2`, and one half of the diagonal trace is subtracted from the diagonal
/// components.  Quadrupoles use the compact Cartesian order
/// `[xx, xy, yy, xz, yz, zz]`.
pub fn h0_shift_operator(
    monopole: f64,
    dipole: [f64; 3],
    quadrupole: [f64; 6],
    shift: [f64; 3],
) -> ([f64; 3], [f64; 6]) {
    let [rx, ry, rz] = shift;
    let [dx, dy, dz] = dipole;

    let shifted_dipole = [dx + monopole * rx, dy + monopole * ry, dz + monopole * rz];

    let dxx = 2.0 * rx * dx + monopole * rx * rx;
    let dxy = rx * dy + ry * dx + monopole * rx * ry;
    let dyy = 2.0 * ry * dy + monopole * ry * ry;
    let dxz = rx * dz + rz * dx + monopole * rx * rz;
    let dyz = ry * dz + rz * dy + monopole * ry * rz;
    let dzz = 2.0 * rz * dz + monopole * rz * rz;
    let trace_half = 0.5 * (dxx + dyy + dzz);

    let shifted_quadrupole = [
        quadrupole[0] + 1.5 * dxx - trace_half,
        quadrupole[1] + 1.5 * dxy,
        quadrupole[2] + 1.5 * dyy - trace_half,
        quadrupole[3] + 1.5 * dxz,
        quadrupole[4] + 1.5 * dyz,
        quadrupole[5] + 1.5 * dzz - trace_half,
    ];

    (shifted_dipole, shifted_quadrupole)
}

/// Derivative of [`h0_shift_operator`] with respect to one shift component.
pub fn h0_shift_operator_deriv_shift(
    monopole: f64,
    dipole: [f64; 3],
    shift: [f64; 3],
    axis: usize,
) -> Result<([f64; 3], [f64; 6])> {
    if axis >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "shift derivative axis must be 0, 1, or 2; got {axis}"
        )));
    }
    let [rx, ry, rz] = shift;
    let [dx, dy, dz] = dipole;
    let mut ddip = [0.0; 3];
    ddip[axis] = monopole;

    let mut ddelta = [0.0; 6];
    match axis {
        0 => {
            ddelta[0] = 2.0 * dx + 2.0 * monopole * rx;
            ddelta[1] = dy + monopole * ry;
            ddelta[3] = dz + monopole * rz;
        }
        1 => {
            ddelta[1] = dx + monopole * rx;
            ddelta[2] = 2.0 * dy + 2.0 * monopole * ry;
            ddelta[4] = dz + monopole * rz;
        }
        2 => {
            ddelta[3] = dx + monopole * rx;
            ddelta[4] = dy + monopole * ry;
            ddelta[5] = 2.0 * dz + 2.0 * monopole * rz;
        }
        _ => unreachable!(),
    }
    let trace_half = 0.5 * (ddelta[0] + ddelta[2] + ddelta[5]);
    let dquad = [
        1.5 * ddelta[0] - trace_half,
        1.5 * ddelta[1],
        1.5 * ddelta[2] - trace_half,
        1.5 * ddelta[3],
        1.5 * ddelta[4],
        1.5 * ddelta[5] - trace_half,
    ];
    Ok((ddip, dquad))
}

/// Full first derivative of [`h0_shift_operator`] for an arbitrary nuclear
/// displacement direction.
///
/// Unlike [`h0_shift_operator_deriv_shift`], this propagates derivatives of
/// the monopole, raw dipole, raw quadrupole, and shift vector simultaneously.
/// This closes the analytic chain rule needed when the underlying CGTO
/// multipole integrals themselves depend on the moved nuclear center.
pub fn h0_shift_operator_derivative(
    monopole: f64,
    dipole: [f64; 3],
    _quadrupole: [f64; 6],
    shift: [f64; 3],
    d_monopole: f64,
    d_dipole: [f64; 3],
    d_quadrupole: [f64; 6],
    d_shift: [f64; 3],
) -> ([f64; 3], [f64; 6]) {
    let [rx, ry, rz] = shift;
    let [drx, dry, drz] = d_shift;
    let [dx, dy, dz] = dipole;
    let [ddx, ddy, ddz] = d_dipole;

    let shifted_dipole_derivative = [
        ddx + d_monopole * rx + monopole * drx,
        ddy + d_monopole * ry + monopole * dry,
        ddz + d_monopole * rz + monopole * drz,
    ];

    let delta_derivative = [
        2.0 * drx * dx + 2.0 * rx * ddx + d_monopole * rx * rx + 2.0 * monopole * rx * drx,
        drx * dy
            + rx * ddy
            + dry * dx
            + ry * ddx
            + d_monopole * rx * ry
            + monopole * (drx * ry + rx * dry),
        2.0 * dry * dy + 2.0 * ry * ddy + d_monopole * ry * ry + 2.0 * monopole * ry * dry,
        drx * dz
            + rx * ddz
            + drz * dx
            + rz * ddx
            + d_monopole * rx * rz
            + monopole * (drx * rz + rx * drz),
        dry * dz
            + ry * ddz
            + drz * dy
            + rz * ddy
            + d_monopole * ry * rz
            + monopole * (dry * rz + ry * drz),
        2.0 * drz * dz + 2.0 * rz * ddz + d_monopole * rz * rz + 2.0 * monopole * rz * drz,
    ];
    let trace_half_derivative =
        0.5 * (delta_derivative[0] + delta_derivative[2] + delta_derivative[5]);
    let shifted_quadrupole_derivative = [
        d_quadrupole[0] + 1.5 * delta_derivative[0] - trace_half_derivative,
        d_quadrupole[1] + 1.5 * delta_derivative[1],
        d_quadrupole[2] + 1.5 * delta_derivative[2] - trace_half_derivative,
        d_quadrupole[3] + 1.5 * delta_derivative[3],
        d_quadrupole[4] + 1.5 * delta_derivative[4],
        d_quadrupole[5] + 1.5 * delta_derivative[5] - trace_half_derivative,
    ];

    (shifted_dipole_derivative, shifted_quadrupole_derivative)
}

#[derive(Clone, Debug, PartialEq)]
pub struct H0ShiftedMultipoleIntegrals {
    pub dipole: [Matrix; 3],
    pub quadrupole: [Matrix; 6],
}

/// Additive pair reference distance helper for element-radius inputs.
///
/// The active g-xTB H0 anisotropy damping uses the packed vdW pair-radius table;
/// this helper remains useful for callers that explicitly pass element radii.
pub fn h0_anisotropy_pair_reference_distance_from_atomic_radii(
    radius_a: f64,
    radius_b: f64,
) -> Result<f64> {
    if !radius_a.is_finite() || !radius_b.is_finite() || radius_a <= 0.0 || radius_b <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "H0 anisotropy atomic radii must be positive finite values; got {radius_a} and {radius_b}"
        )));
    }
    Ok(radius_a + radius_b)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0AnisotropyDamping {
    pub value: f64,
    pub deriv_distance: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0AnisotropyDipoleField {
    pub value: [f64; 3],
    /// `deriv_displacement[component][axis] = d field_axis / d displacement_component`.
    pub deriv_displacement: [[f64; 3]; 3],
}

/// Error-function damping used by the calibrated H0 anisotropy accumulation.
///
/// The damping is `0.5 * (1 + erf(-alpha * (r - r0)))` before multiplication by
/// the pair-averaged `pa_h0_dip_scale` and the pair displacement component.
/// For the built-in g-xTB parameterization, [`H0_ANISOTROPY_ALPHA`] is the
/// `alpha` value.  The `(r - r0) * alpha` argument is negated before the `erf`
/// call.
pub fn h0_anisotropy_damping(
    distance: f64,
    reference_distance: f64,
    damping_alpha: f64,
) -> H0AnisotropyDamping {
    let argument = -damping_alpha * (distance - reference_distance);
    let value = 0.5 * (1.0 + erf(argument));
    let deriv_distance = -damping_alpha * (-argument * argument).exp() / SQRT_PI;
    H0AnisotropyDamping {
        value,
        deriv_distance,
    }
}

/// Final H0 anisotropy scaling convention for a pair-displacement field.
///
/// The calibrated Reference accumulation scales each shifted dipole-integral
/// component by
///
/// `pa_h0_dip_scale(Z) * 0.5 * (1 + erf(-alpha * (r - r0))) * R_axis`.
///
/// `displacement` is the same Cartesian vector used by the H0 shift operator
/// for the relevant atom/image pair.
pub fn h0_anisotropy_dipole_field(
    displacement: [f64; 3],
    h0_dipole_scale: f64,
    reference_distance: f64,
    damping_alpha: f64,
) -> H0AnisotropyDipoleField {
    let r2 = displacement.iter().map(|x| x * x).sum::<f64>();
    let distance = r2.sqrt();
    let damping = h0_anisotropy_damping(distance, reference_distance, damping_alpha);
    let prefactor = h0_dipole_scale * damping.value;
    let mut value = [0.0; 3];
    for axis in 0..3 {
        value[axis] = prefactor * displacement[axis];
    }

    let mut deriv_displacement = [[0.0; 3]; 3];
    for component in 0..3 {
        let radial = if distance > 0.0 {
            h0_dipole_scale * damping.deriv_distance * displacement[component] / distance
        } else {
            0.0
        };
        for axis in 0..3 {
            deriv_displacement[component][axis] = radial * displacement[axis];
            if component == axis {
                deriv_displacement[component][axis] += prefactor;
            }
        }
    }

    H0AnisotropyDipoleField {
        value,
        deriv_displacement,
    }
}

/// Accumulate the final H0 anisotropy AO matrix from shifted dipole integrals
/// and a precomputed anisotropy field.
///
/// After the shifted dipole matrices are produced, the field-scaled sum over the
/// three Cartesian dipole components is accumulated into the AO matrix.
pub fn h0_anisotropy_matrix_from_dipole_field(
    shifted_dipole_integrals: &[Matrix; 3],
    field: [f64; 3],
) -> Result<Matrix> {
    let nrows = shifted_dipole_integrals[0].nrows();
    let ncols = shifted_dipole_integrals[0].ncols();
    for (axis, matrix) in shifted_dipole_integrals.iter().enumerate().skip(1) {
        if matrix.nrows() != nrows || matrix.ncols() != ncols {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 anisotropy shifted dipole component {axis}"),
                expected: format!("{}x{} matrix", nrows, ncols),
                actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    let mut out = Matrix::zeros(nrows, ncols);
    for axis in 0..3 {
        out.add_scaled_assign(&shifted_dipole_integrals[axis], field[axis])?;
    }
    Ok(out)
}

/// Convenience wrapper: construct the calibrated `pa_h0_dip_scale` field and
/// apply it to shifted dipole integrals in one step.
pub fn h0_anisotropy_matrix_from_scaled_pair(
    shifted_dipole_integrals: &[Matrix; 3],
    displacement: [f64; 3],
    h0_dipole_scale: f64,
    reference_distance: f64,
    damping_alpha: f64,
) -> Result<Matrix> {
    let field = h0_anisotropy_dipole_field(
        displacement,
        h0_dipole_scale,
        reference_distance,
        damping_alpha,
    );
    h0_anisotropy_matrix_from_dipole_field(shifted_dipole_integrals, field.value)
}

/// Derivative of the final H0 anisotropy AO matrix with respect to one
/// displacement component.  `shifted_dipole_deriv_shift` should be the matching
/// derivative returned by [`h0_shift_multipole_integrals_deriv_shift`].
pub fn h0_anisotropy_matrix_deriv_displacement(
    shifted_dipole_integrals: &[Matrix; 3],
    shifted_dipole_deriv_shift: &[Matrix; 3],
    field: &H0AnisotropyDipoleField,
    component: usize,
) -> Result<Matrix> {
    if component >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "H0 anisotropy displacement derivative component must be 0, 1, or 2; got {component}"
        )));
    }
    let nrows = shifted_dipole_integrals[0].nrows();
    let ncols = shifted_dipole_integrals[0].ncols();
    for (label, matrices) in [
        ("shifted dipole", shifted_dipole_integrals),
        ("shifted dipole derivative", shifted_dipole_deriv_shift),
    ] {
        for (axis, matrix) in matrices.iter().enumerate() {
            if matrix.nrows() != nrows || matrix.ncols() != ncols {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("H0 anisotropy {label} component {axis}"),
                    expected: format!("{}x{} matrix", nrows, ncols),
                    actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
                });
            }
        }
    }
    let mut out = Matrix::zeros(nrows, ncols);
    for axis in 0..3 {
        out.add_scaled_assign(&shifted_dipole_deriv_shift[axis], field.value[axis])?;
        out.add_scaled_assign(
            &shifted_dipole_integrals[axis],
            field.deriv_displacement[component][axis],
        )?;
    }
    Ok(out)
}

/// Directional derivative of the H0 anisotropy dipole field with respect to
/// a displacement-vector perturbation.
pub fn h0_anisotropy_dipole_field_directional_derivative(
    field: &H0AnisotropyDipoleField,
    d_displacement: [f64; 3],
) -> [f64; 3] {
    let mut out = [0.0; 3];
    for component in 0..3 {
        for axis in 0..3 {
            out[axis] += d_displacement[component] * field.deriv_displacement[component][axis];
        }
    }
    out
}

/// Full directional derivative of the final H0 anisotropy AO matrix.
///
/// This is the matrix-level chain rule for
/// `sum_axis field_axis * shifted_dipole_axis`, allowing the shifted dipole
/// integral matrices and the pair displacement field to vary simultaneously.
pub fn h0_anisotropy_matrix_directional_derivative(
    shifted_dipole_integrals: &[Matrix; 3],
    shifted_dipole_derivative: &[Matrix; 3],
    field: &H0AnisotropyDipoleField,
    d_displacement: [f64; 3],
) -> Result<Matrix> {
    let nrows = shifted_dipole_integrals[0].nrows();
    let ncols = shifted_dipole_integrals[0].ncols();
    for (label, matrices) in [
        ("shifted dipole", shifted_dipole_integrals),
        ("shifted dipole derivative", shifted_dipole_derivative),
    ] {
        for (axis, matrix) in matrices.iter().enumerate() {
            if matrix.nrows() != nrows || matrix.ncols() != ncols {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("H0 anisotropy {label} directional component {axis}"),
                    expected: format!("{}x{} matrix", nrows, ncols),
                    actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
                });
            }
        }
    }

    let field_derivative = h0_anisotropy_dipole_field_directional_derivative(field, d_displacement);
    let mut out = Matrix::zeros(nrows, ncols);
    for axis in 0..3 {
        out.add_scaled_assign(&shifted_dipole_derivative[axis], field.value[axis])?;
        out.add_scaled_assign(&shifted_dipole_integrals[axis], field_derivative[axis])?;
    }
    Ok(out)
}

/// Apply the H0 multipole-origin shift to AO multipole integral matrices.
///
/// The H0 multipole integrals are formed and the origin-shift operator is
/// applied before accumulating anisotropy matrix elements.  `overlap` is the
/// monopole block, `dipole_integrals` are `[x,y,z]`, and `quadrupole_integrals`
/// are `[xx,xy,yy,xz,yz,zz]`.
pub fn h0_shift_multipole_integrals(
    overlap: &Matrix,
    dipole_integrals: &[Matrix; 3],
    quadrupole_integrals: &[Matrix; 6],
    shift: [f64; 3],
) -> Result<H0ShiftedMultipoleIntegrals> {
    validate_multipole_shapes(overlap, dipole_integrals, quadrupole_integrals)?;
    let mut dipole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    let mut quadrupole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    for row in 0..overlap.nrows() {
        for col in 0..overlap.ncols() {
            let d = [
                dipole_integrals[0][(row, col)],
                dipole_integrals[1][(row, col)],
                dipole_integrals[2][(row, col)],
            ];
            let q = [
                quadrupole_integrals[0][(row, col)],
                quadrupole_integrals[1][(row, col)],
                quadrupole_integrals[2][(row, col)],
                quadrupole_integrals[3][(row, col)],
                quadrupole_integrals[4][(row, col)],
                quadrupole_integrals[5][(row, col)],
            ];
            let (sd, sq) = h0_shift_operator(overlap[(row, col)], d, q, shift);
            for axis in 0..3 {
                dipole[axis][(row, col)] = sd[axis];
            }
            for component in 0..6 {
                quadrupole[component][(row, col)] = sq[component];
            }
        }
    }
    Ok(H0ShiftedMultipoleIntegrals { dipole, quadrupole })
}

/// Shift-operator derivative with respect to one displacement component for
/// full AO multipole integral matrices.
pub fn h0_shift_multipole_integrals_deriv_shift(
    overlap: &Matrix,
    dipole_integrals: &[Matrix; 3],
    quadrupole_integrals: &[Matrix; 6],
    shift: [f64; 3],
    axis: usize,
) -> Result<H0ShiftedMultipoleIntegrals> {
    validate_multipole_shapes(overlap, dipole_integrals, quadrupole_integrals)?;
    let mut dipole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    let mut quadrupole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    for row in 0..overlap.nrows() {
        for col in 0..overlap.ncols() {
            let d = [
                dipole_integrals[0][(row, col)],
                dipole_integrals[1][(row, col)],
                dipole_integrals[2][(row, col)],
            ];
            let (sd, sq) = h0_shift_operator_deriv_shift(overlap[(row, col)], d, shift, axis)?;
            for component in 0..3 {
                dipole[component][(row, col)] = sd[component];
            }
            for component in 0..6 {
                quadrupole[component][(row, col)] = sq[component];
            }
        }
    }
    Ok(H0ShiftedMultipoleIntegrals { dipole, quadrupole })
}

/// Full first derivative of shifted AO multipole integral matrices.
///
/// `d_overlap`, `d_dipole_integrals`, and `d_quadrupole_integrals` are the
/// derivatives of the raw multipole integral matrices along one nuclear
/// displacement direction; `d_shift` is the derivative of the pair shift vector
/// along the same direction.
pub fn h0_shift_multipole_integrals_derivative(
    overlap: &Matrix,
    dipole_integrals: &[Matrix; 3],
    quadrupole_integrals: &[Matrix; 6],
    shift: [f64; 3],
    d_overlap: &Matrix,
    d_dipole_integrals: &[Matrix; 3],
    d_quadrupole_integrals: &[Matrix; 6],
    d_shift: [f64; 3],
) -> Result<H0ShiftedMultipoleIntegrals> {
    validate_multipole_shapes(overlap, dipole_integrals, quadrupole_integrals)?;
    if d_overlap.nrows() != overlap.nrows() || d_overlap.ncols() != overlap.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 derivative overlap integral".to_string(),
            expected: format!("{}x{} matrix", overlap.nrows(), overlap.ncols()),
            actual: format!("{}x{} matrix", d_overlap.nrows(), d_overlap.ncols()),
        });
    }
    for (index, matrix) in d_dipole_integrals.iter().enumerate() {
        if matrix.nrows() != overlap.nrows() || matrix.ncols() != overlap.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 derivative dipole integral component {index}"),
                expected: format!("{}x{} matrix", overlap.nrows(), overlap.ncols()),
                actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    for (index, matrix) in d_quadrupole_integrals.iter().enumerate() {
        if matrix.nrows() != overlap.nrows() || matrix.ncols() != overlap.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 derivative quadrupole integral component {index}"),
                expected: format!("{}x{} matrix", overlap.nrows(), overlap.ncols()),
                actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
            });
        }
    }

    let mut dipole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    let mut quadrupole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    for row in 0..overlap.nrows() {
        for col in 0..overlap.ncols() {
            let base_dipole = [
                dipole_integrals[0][(row, col)],
                dipole_integrals[1][(row, col)],
                dipole_integrals[2][(row, col)],
            ];
            let base_quadrupole = [
                quadrupole_integrals[0][(row, col)],
                quadrupole_integrals[1][(row, col)],
                quadrupole_integrals[2][(row, col)],
                quadrupole_integrals[3][(row, col)],
                quadrupole_integrals[4][(row, col)],
                quadrupole_integrals[5][(row, col)],
            ];
            let d_dipole = [
                d_dipole_integrals[0][(row, col)],
                d_dipole_integrals[1][(row, col)],
                d_dipole_integrals[2][(row, col)],
            ];
            let d_quadrupole = [
                d_quadrupole_integrals[0][(row, col)],
                d_quadrupole_integrals[1][(row, col)],
                d_quadrupole_integrals[2][(row, col)],
                d_quadrupole_integrals[3][(row, col)],
                d_quadrupole_integrals[4][(row, col)],
                d_quadrupole_integrals[5][(row, col)],
            ];
            let (sd, sq) = h0_shift_operator_derivative(
                overlap[(row, col)],
                base_dipole,
                base_quadrupole,
                shift,
                d_overlap[(row, col)],
                d_dipole,
                d_quadrupole,
                d_shift,
            );
            for component in 0..3 {
                dipole[component][(row, col)] = sd[component];
            }
            for component in 0..6 {
                quadrupole[component][(row, col)] = sq[component];
            }
        }
    }
    Ok(H0ShiftedMultipoleIntegrals { dipole, quadrupole })
}

fn validate_multipole_shapes(
    overlap: &Matrix,
    dipole_integrals: &[Matrix; 3],
    quadrupole_integrals: &[Matrix; 6],
) -> Result<()> {
    for (index, matrix) in dipole_integrals.iter().enumerate() {
        if matrix.nrows() != overlap.nrows() || matrix.ncols() != overlap.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 dipole integral component {index}"),
                expected: format!("{}x{} matrix", overlap.nrows(), overlap.ncols()),
                actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    for (index, matrix) in quadrupole_integrals.iter().enumerate() {
        if matrix.nrows() != overlap.nrows() || matrix.ncols() != overlap.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 quadrupole integral component {index}"),
                expected: format!("{}x{} matrix", overlap.nrows(), overlap.ncols()),
                actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    Ok(())
}

/// The pre-increment-3 distance machinery, verbatim (positions in place of
/// the `Molecule`): the `3N` dense `nat×nat` table and the per-coordinate
/// AO-pair pass. Gate references only.
#[cfg(test)]
mod legacy_distance {
    use super::*;

    pub(super) fn build_distance_and_derivatives(positions: &[[f64; 3]]) -> (Matrix, Vec<Matrix>) {
        let nat = positions.len();
        let mut distances = Matrix::zeros(nat, nat);
        let mut derivatives = vec![Matrix::zeros(nat, nat); 3 * nat];

        for i in 0..nat {
            for j in (i + 1)..nat {
                let ri = positions[i];
                let rj = positions[j];
                let delta = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
                let r2 = delta.iter().map(|value| value * value).sum::<f64>();
                let r = r2.sqrt();
                distances[(i, j)] = r;
                distances[(j, i)] = r;
                if r > 1.0e-12 {
                    for axis in 0..3 {
                        let unit = delta[axis] / r;
                        let ci = 3 * i + axis;
                        let cj = 3 * j + axis;
                        derivatives[ci][(i, j)] = unit;
                        derivatives[ci][(j, i)] = unit;
                        derivatives[cj][(i, j)] = -unit;
                        derivatives[cj][(j, i)] = -unit;
                    }
                }
            }
        }

        (distances, derivatives)
    }

    pub(super) fn eht_distance_gradient_component(
        density: &Matrix,
        scaled_overlap: &Matrix,
        ao_shell: &[usize],
        shells: &[EhtShell],
        interatomic_distances: &Matrix,
        distance_derivative: &Matrix,
    ) -> Result<f64> {
        let mut component = 0.0;
        for mu in 0..density.nrows() {
            let shell_mu = checked_shell(ao_shell[mu], shells.len(), mu)?;
            for nu in (mu + 1)..density.ncols() {
                let shell_nu = checked_shell(ao_shell[nu], shells.len(), nu)?;
                let a = shells[shell_mu];
                let b = shells[shell_nu];
                let distance = distance_between_shells(a, b, interatomic_distances)?;
                let rcov = a.covalent_radius + b.covalent_radius;
                let polynomial_a =
                    shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                let polynomial_b =
                    shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                let dpolynomial_a_dr =
                    shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
                let dpolynomial_b_dr =
                    shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
                let offdiag = eht_offdiagonal_with_derivatives(
                    a.level,
                    b.level,
                    wolfsberg_pair(a, b),
                    polynomial_a,
                    polynomial_b,
                    dpolynomial_a_dr,
                    dpolynomial_b_dr,
                    scaled_overlap[(mu, nu)],
                );
                let dr = distance_derivative[(a.atom, b.atom)];
                component += (density[(mu, nu)] + density[(nu, mu)])
                    * hamiltonian_pair_scale(a, b)
                    * offdiag.d_distance
                    * dr;
            }
        }
        Ok(component)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(lhs: f64, rhs: f64) -> bool {
        (lhs - rhs).abs() < 1.0e-10
    }

    #[test]
    fn h0_multipole_integral_gradient_matches_finite_difference() {
        let primitive_a = crate::formula::overlap::CartesianGaussianPrimitive {
            exponent: 0.8,
            coefficient: 1.0,
            angular: [1, 0, 0],
        };
        let primitive_b = crate::formula::overlap::CartesianGaussianPrimitive {
            exponent: 0.6,
            coefficient: 0.9,
            angular: [0, 1, 0],
        };
        let a = ContractedGaussian {
            center: [0.2, -0.1, 0.3],
            primitives: vec![primitive_a],
        };
        let b = ContractedGaussian {
            center: [-0.4, 0.5, 0.1],
            primitives: vec![primitive_b],
        };
        let origin = [0.1, -0.2, 0.0];
        let gradient = h0_multipole_integral_grad_cgto(&a, &b, origin).unwrap();
        let step = 1.0e-6;
        let mut plus_a = a.clone();
        let mut minus_a = a.clone();
        plus_a.center[0] += step;
        minus_a.center[0] -= step;
        let plus = h0_multipole_integral_cgto(&plus_a, &b, origin).unwrap();
        let minus = h0_multipole_integral_cgto(&minus_a, &b, origin).unwrap();
        let fd_monopole = (plus.monopole - minus.monopole) / (2.0 * step);
        assert!((fd_monopole - gradient.d_center_a.monopole[0]).abs() < 1.0e-8);
        for axis in 0..3 {
            let fd = (plus.dipole[axis] - minus.dipole[axis]) / (2.0 * step);
            assert!((fd - gradient.d_center_a.dipole[axis][0]).abs() < 1.0e-8);
        }
        for component in 0..6 {
            let fd = (plus.quadrupole[component] - minus.quadrupole[component]) / (2.0 * step);
            assert!((fd - gradient.d_center_a.quadrupole[component][0]).abs() < 1.0e-8);
        }
    }

    #[test]
    fn shell_polynomial_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        let plus = shell_polynomial(0.2, 1.5, 2.0 + h, 1.4);
        let minus = shell_polynomial(0.2, 1.5, 2.0 - h, 1.4);
        let finite_difference = (plus - minus) / (2.0 * h);
        let analytic = shell_polynomial_deriv_r(0.2, 1.5, 2.0, 1.4);
        assert!((finite_difference - analytic).abs() < 1.0e-10);
    }

    #[test]
    fn shell_polynomial_second_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        for &(es, ss, d, crs) in &[(0.2f64, 1.5f64, 2.0f64, 1.4f64), (0.03, 1.1, 3.1, 1.63)] {
            let fd = (shell_polynomial_deriv_r(es, ss, d + h, crs)
                - shell_polynomial_deriv_r(es, ss, d - h, crs))
                / (2.0 * h);
            let analytic = shell_polynomial_deriv2_r(es, ss, crs);
            assert!(
                (fd - analytic).abs() < 1.0e-8,
                "poly''({d}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn eht_prefactor_second_derivatives_match_finite_difference() {
        // f(r, CN_a, CN_b) = W·½(level_a(CN_a)+level_b(CN_b))·P_a(r)·P_b(r), with
        // level = selfE − cn_shift·CN and P = shell_polynomial. Validate the
        // analytic value/gradient/Hessian in (r, CN_a, CN_b) vs FD of f.
        let w = 0.9f64;
        let (se_a, cs_a, es_a, ss_a) = (-0.55f64, 0.12f64, 0.2f64, 1.5f64);
        let (se_b, cs_b, es_b, ss_b) = (-0.31f64, 0.08f64, 0.03f64, 1.1f64);
        let crs = 1.63f64;
        let v0 = [2.4f64, 1.7, 3.1]; // (r, CN_a, CN_b)

        let f = |v: [f64; 3]| -> f64 {
            let la = h0_shell_level(se_a, cs_a, v[1]);
            let lb = h0_shell_level(se_b, cs_b, v[2]);
            let pa = shell_polynomial(es_a, ss_a, v[0], crs);
            let pb = shell_polynomial(es_b, ss_b, v[0], crs);
            w * 0.5 * (la + lb) * pa * pb
        };

        let la = h0_shell_level(se_a, cs_a, v0[1]);
        let lb = h0_shell_level(se_b, cs_b, v0[2]);
        let result = eht_prefactor_second_derivatives(
            w,
            la,
            lb,
            cs_a,
            cs_b,
            shell_polynomial(es_a, ss_a, v0[0], crs),
            shell_polynomial_deriv_r(es_a, ss_a, v0[0], crs),
            shell_polynomial_deriv2_r(es_a, ss_a, crs),
            shell_polynomial(es_b, ss_b, v0[0], crs),
            shell_polynomial_deriv_r(es_b, ss_b, v0[0], crs),
            shell_polynomial_deriv2_r(es_b, ss_b, crs),
        );

        assert!((result.value - f(v0)).abs() < 1.0e-12);
        // h = 1e-4: the CN channels are exactly linear (∂²f/∂CN² = 0), so a
        // smaller step would hit the 4-corner cancellation floor (~ε/h²).
        let h = 1.0e-4;
        for k in 0..3 {
            let mut vp = v0;
            vp[k] += h;
            let mut vm = v0;
            vm[k] -= h;
            let fd = (f(vp) - f(vm)) / (2.0 * h);
            assert!(
                (result.gradient[k] - fd).abs() < 1.0e-7,
                "grad[{k}] = {} vs fd {fd}",
                result.gradient[k]
            );
        }
        for a in 0..3 {
            for b in 0..3 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    f(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 1.0e-6,
                    "H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }

    #[test]
    fn shell_polynomial_combines_shpoly2_and_shpoly4_callbacks() {
        let element_scale: f64 = 0.0225796036;
        let shell_scale: f64 = 1.123456789;
        let distance: f64 = 2.0;
        let radius_sum: f64 = 1.63;
        let reduced_distance = distance / radius_sum;
        let base = element_scale * shell_scale;
        let shpoly2 = H0_SHPOLY2_SCALE * base;
        let shpoly4 = H0_SHPOLY4_SCALE * base;
        let expected = 1.0 + shpoly2 * reduced_distance + shpoly4 * reduced_distance * distance;
        let actual = shell_polynomial(element_scale, shell_scale, distance, radius_sum);
        assert!((actual - expected).abs() < 1.0e-15);
    }

    #[test]
    fn eht_offdiagonal_matches_equation_19_prefactors() {
        let value = eht_offdiagonal(-0.5, -0.3, 0.5 * (1.2 + 1.4), 1.1, 0.9, 0.25);
        let expected = 0.5 * (1.2 + 1.4) * 0.5 * (-0.5 - 0.3) * 1.1 * 0.9 * 0.25;
        assert!(close(value, expected));
    }

    #[test]
    fn wolfsberg_pair_matches_reference_hscale_table() {
        // Reference l-pair kernel built from pg_h0_kshell =
        // [0.7129720394, 0.7981384369, 1.425, 2.85]: arithmetic mean for every
        // pair except d x f, which is enhanced to 3.20625 = 1.5 * 2.1375.
        let kshell = [0.7129720394, 0.7981384369, 1.425, 2.85];
        let expected = [
            [0.7129720394, 0.75555523815, 1.0689860197, 1.7814860197],
            [0.75555523815, 0.7981384369, 1.11156921845, 1.82406921845],
            [1.0689860197, 1.11156921845, 1.425, 3.20625],
            [1.7814860197, 1.82406921845, 3.20625, 2.85],
        ];
        let shell = |l: usize| EhtShell {
            atom: 0,
            angular_momentum: l,
            level: -0.5,
            wolfsberg: kshell[l],
            shpoly_element: 0.0,
            shpoly_shell: 0.0,
            covalent_radius: 1.0,
            hamiltonian_scale: 1.0,
        };
        for (la, row) in expected.iter().enumerate() {
            for (lb, want) in row.iter().enumerate() {
                let got = wolfsberg_pair(shell(la), shell(lb));
                assert!(
                    (got - want).abs() < 1.0e-12,
                    "kshell pair ({la},{lb}): got {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn eht_distance_derivative_matches_finite_difference() {
        let rcov = 1.7;
        let r = 2.0;
        let h = 1.0e-6;
        let value = |distance| {
            let pa = shell_polynomial(0.1, 1.2, distance, rcov);
            let pb = shell_polynomial(0.2, 0.8, distance, rcov);
            eht_offdiagonal(-0.6, -0.4, 0.5 * (1.1 + 1.3), pa, pb, 0.3)
        };
        let finite_difference = (value(r + h) - value(r - h)) / (2.0 * h);
        let pa = shell_polynomial(0.1, 1.2, r, rcov);
        let pb = shell_polynomial(0.2, 0.8, r, rcov);
        let dpa = shell_polynomial_deriv_r(0.1, 1.2, r, rcov);
        let dpb = shell_polynomial_deriv_r(0.2, 0.8, r, rcov);
        let analytic =
            eht_offdiagonal_with_derivatives(-0.6, -0.4, 0.5 * (1.1 + 1.3), pa, pb, dpa, dpb, 0.3)
                .d_distance;
        assert!((finite_difference - analytic).abs() < 1.0e-10);
    }

    #[test]
    fn build_eht_hamiltonian_sets_diagonal_and_offdiagonal() {
        let shells = vec![
            EhtShell {
                atom: 0,
                angular_momentum: 0,
                level: -0.5,
                wolfsberg: 1.2,
                shpoly_element: 0.1,
                shpoly_shell: 1.0,
                covalent_radius: 0.7,
                hamiltonian_scale: 1.0,
            },
            EhtShell {
                atom: 1,
                angular_momentum: 0,
                level: -0.3,
                wolfsberg: 1.4,
                shpoly_element: 0.2,
                shpoly_shell: 1.5,
                covalent_radius: 0.8,
                hamiltonian_scale: 1.0,
            },
        ];
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let distances = Matrix::from_vec(2, 2, vec![0.0, 2.0, 2.0, 0.0]).unwrap();
        let h = build_eht_hamiltonian(&overlap, &[0, 1], &shells, &distances).unwrap();
        assert!(close(h[(0, 0)], -0.5));
        assert!(close(h[(1, 1)], -0.3));
        assert!(close(h[(0, 1)], h[(1, 0)]));
        assert!(h[(0, 1)] < 0.0);
    }

    #[test]
    fn hamiltonian_pair_scale_is_unity_by_default() {
        // The diatomic kdiat now lives per-component in S~sc (SI Eq. 31/32); the H0
        // element (SI Eq. 64) has NO flat prefactor, so hamiltonian_pair_scale is 1.0
        // for all pairs by default. The legacy harmonic helper is tested directly.
        let shell_a = EhtShell {
            atom: 0,
            angular_momentum: 0,
            level: -0.5,
            wolfsberg: 1.2,
            shpoly_element: 0.0,
            shpoly_shell: 0.0,
            covalent_radius: 0.7,
            hamiltonian_scale: 2.0,
        };
        let mut shell_b = EhtShell {
            atom: 1,
            angular_momentum: 0,
            level: -0.3,
            wolfsberg: 1.4,
            shpoly_element: 0.0,
            shpoly_shell: 0.0,
            covalent_radius: 0.8,
            hamiltonian_scale: 4.0,
        };
        assert!(close(hamiltonian_pair_scale(shell_a, shell_b), 1.0));
        shell_b.atom = shell_a.atom;
        assert!(close(hamiltonian_pair_scale(shell_a, shell_b), 1.0));
    }

    #[test]
    fn h0_energy_is_trace_product() {
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.1, 0.1, 0.5]).unwrap();
        let hamiltonian = Matrix::from_vec(2, 2, vec![-0.5, -0.2, -0.2, -0.1]).unwrap();
        assert!(close(h0_energy(&density, &hamiltonian).unwrap(), -1.09));
    }

    fn two_shells(level_shift: &[f64]) -> Vec<EhtShell> {
        vec![
            EhtShell {
                atom: 0,
                angular_momentum: 0,
                level: -0.55 + level_shift[0],
                wolfsberg: 1.2,
                shpoly_element: 0.1,
                shpoly_shell: 1.1,
                covalent_radius: 0.7,
                hamiltonian_scale: 1.0,
            },
            EhtShell {
                atom: 1,
                angular_momentum: 0,
                level: -0.35 + level_shift[1],
                wolfsberg: 1.4,
                shpoly_element: 0.2,
                shpoly_shell: 0.8,
                covalent_radius: 0.8,
                hamiltonian_scale: 1.0,
            },
        ]
    }

    fn perturb_matrix(base: &Matrix, derivative: &Matrix, scale: f64) -> Matrix {
        Matrix::from_vec(
            base.nrows(),
            base.ncols(),
            base.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(value, dvalue)| value + scale * dvalue)
                .collect(),
        )
        .unwrap()
    }

    /// design §12 (response caching and streaming (iv)) increment 3 gate: the pair-unit-vector table and the
    /// single-pass distance gradient reproduce the former `3N`-matrix table
    /// and per-coordinate pass BIT FOR BIT (`to_bits`), on a 5-atom system
    /// with two shells per atom and pseudo-random symmetric `P` and `S̃`.
    #[test]
    fn pair_distance_derivatives_reproduce_the_legacy_table_bit_for_bit() {
        // Deterministic LCG so the fixture is reproducible without a crate.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let nat = 5;
        let positions: Vec<[f64; 3]> = (0..nat)
            .map(|_| [4.0 * next(), 4.0 * next(), 4.0 * next()])
            .collect();
        let (legacy_distances, legacy_table) =
            super::legacy_distance::build_distance_and_derivatives(&positions);
        let table = PairDistanceDerivatives::from_positions(&positions);
        for coordinate in 0..3 * nat {
            for a in 0..nat {
                for b in 0..nat {
                    assert_eq!(
                        legacy_table[coordinate][(a, b)].to_bits(),
                        table.component(coordinate, a, b).to_bits(),
                        "table element ({coordinate}, {a}, {b})"
                    );
                }
            }
        }

        let shells: Vec<EhtShell> = (0..nat)
            .flat_map(|atom| {
                [
                    EhtShell {
                        atom,
                        angular_momentum: 0,
                        level: -0.55 - 0.01 * atom as f64,
                        wolfsberg: 1.2,
                        shpoly_element: 0.1,
                        shpoly_shell: 1.1,
                        covalent_radius: 0.7,
                        hamiltonian_scale: 1.0,
                    },
                    EhtShell {
                        atom,
                        angular_momentum: 1,
                        level: -0.35 + 0.02 * atom as f64,
                        wolfsberg: 1.4,
                        shpoly_element: 0.2,
                        shpoly_shell: 0.8,
                        covalent_radius: 0.8,
                        hamiltonian_scale: 1.0,
                    },
                ]
            })
            .collect();
        let n = shells.len();
        let ao_shell: Vec<usize> = (0..n).collect();
        let mut density = Matrix::zeros(n, n);
        let mut scaled_overlap = Matrix::zeros(n, n);
        for mu in 0..n {
            density[(mu, mu)] = 1.0 + next();
            scaled_overlap[(mu, mu)] = 1.0;
            for nu in (mu + 1)..n {
                let p = next();
                density[(mu, nu)] = p;
                density[(nu, mu)] = p;
                let s = 0.3 * next();
                scaled_overlap[(mu, nu)] = s;
                scaled_overlap[(nu, mu)] = s;
            }
        }
        let ncomp = 3 * nat;
        let components = eht_distance_gradient_components(
            &density,
            &scaled_overlap,
            &ao_shell,
            &shells,
            &legacy_distances,
            &table,
            ncomp,
        )
        .unwrap();
        for coordinate in 0..ncomp {
            let legacy = super::legacy_distance::eht_distance_gradient_component(
                &density,
                &scaled_overlap,
                &ao_shell,
                &shells,
                &legacy_distances,
                &legacy_table[coordinate],
            )
            .unwrap();
            assert_eq!(
                legacy.to_bits(),
                components[coordinate].to_bits(),
                "coordinate {coordinate}: legacy {legacy:e} vs {:e}",
                components[coordinate]
            );
        }
        // Not vacuous: the chain is resolvably non-zero on this fixture.
        assert!(components.iter().any(|value| value.abs() > 1.0e-6));
    }

    #[test]
    fn eht_energy_gradient_matches_finite_difference_and_reports_values() {
        let density = Matrix::from_vec(2, 2, vec![1.6, 0.25, 0.3, 0.8]).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.22, 0.22, 1.0]).unwrap();
        let distances = Matrix::from_vec(2, 2, vec![0.0, 2.1, 2.1, 0.0]).unwrap();
        let shells = two_shells(&[0.0, 0.0]);
        let zero_overlap = Matrix::zeros(2, 2);
        let mut overlap_derivatives = vec![zero_overlap.clone(); 6];
        let mut level_derivatives = vec![vec![0.0; 2]; 6];
        overlap_derivatives[3] = Matrix::from_vec(2, 2, vec![0.0, 0.07, 0.07, 0.0]).unwrap();
        // Atom 1 at +x of atom 0: `∂r_01/∂R_1x = +1`, the former component-3
        // table `[[0, 1], [1, 0]]` (kept as a matrix for the FD displacement).
        let distance_derivatives = PairDistanceDerivatives::from_unit_vectors(
            2,
            vec![[0.0; 3], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]],
        );
        let distance_derivative_3 = distance_derivatives.component_matrix(3);
        level_derivatives[3] = vec![0.02, -0.03];

        let result = eht_energy_cartesian_gradient(
            &density,
            &overlap,
            &[0, 1],
            &shells,
            &distances,
            2,
            &overlap_derivatives,
            Some(&distance_derivatives),
            &level_derivatives,
        )
        .unwrap();

        let h = 1.0e-6;
        let plus_overlap = perturb_matrix(&overlap, &overlap_derivatives[3], h);
        let minus_overlap = perturb_matrix(&overlap, &overlap_derivatives[3], -h);
        let plus_distances = perturb_matrix(&distances, &distance_derivative_3, h);
        let minus_distances = perturb_matrix(&distances, &distance_derivative_3, -h);
        let plus_shells = two_shells(&[h * level_derivatives[3][0], h * level_derivatives[3][1]]);
        let minus_shells =
            two_shells(&[-h * level_derivatives[3][0], -h * level_derivatives[3][1]]);
        let plus_h0 =
            build_eht_hamiltonian(&plus_overlap, &[0, 1], &plus_shells, &plus_distances).unwrap();
        let minus_h0 =
            build_eht_hamiltonian(&minus_overlap, &[0, 1], &minus_shells, &minus_distances)
                .unwrap();
        let e_plus = h0_energy(&density, &plus_h0).unwrap();
        let e_minus = h0_energy(&density, &minus_h0).unwrap();
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "eht_test energy={:.12} grad_atom1_x={:.12} fd_atom1_x={:.12}",
            result.energy, result.gradient[1][0], finite_difference
        );
        assert!((finite_difference - result.gradient[1][0]).abs() < 1.0e-10);
    }

    #[test]
    fn h0_matrix_energy_gradient_matches_finite_difference() {
        let density = Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.3, 0.7]).unwrap();
        let h0 = Matrix::from_vec(2, 2, vec![0.4, -0.1, -0.1, 0.2]).unwrap();
        let dh0 = Matrix::from_vec(2, 2, vec![0.03, 0.08, -0.04, -0.02]).unwrap();
        let result = h0_matrix_energy_cartesian_gradient(
            &density,
            &h0,
            1,
            &[dh0.clone(), Matrix::zeros(2, 2), Matrix::zeros(2, 2)],
        )
        .unwrap();
        let step = 1.0e-6;
        let plus = perturb_matrix(&h0, &dh0, step);
        let minus = perturb_matrix(&h0, &dh0, -step);
        let fd = (h0_energy(&density, &plus).unwrap() - h0_energy(&density, &minus).unwrap())
            / (2.0 * step);
        assert!((fd - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn h0_shift_operator_matches_origin_shift_formula() {
        let monopole = 0.7;
        let dipole = [0.2, -0.1, 0.3];
        let quadrupole = [0.4, 0.05, -0.2, 0.07, -0.08, -0.2];
        let shift = [0.6, -0.4, 0.25];
        let (sd, sq) = h0_shift_operator(monopole, dipole, quadrupole, shift);
        assert!(close(sd[0], 0.2 + 0.7 * 0.6));
        assert!(close(sd[1], -0.1 + 0.7 * -0.4));
        assert!(close(sd[2], 0.3 + 0.7 * 0.25));
        let dxx = 2.0 * shift[0] * dipole[0] + monopole * shift[0] * shift[0];
        let dxy = shift[0] * dipole[1] + shift[1] * dipole[0] + monopole * shift[0] * shift[1];
        let dyy = 2.0 * shift[1] * dipole[1] + monopole * shift[1] * shift[1];
        let dzz = 2.0 * shift[2] * dipole[2] + monopole * shift[2] * shift[2];
        let tr = 0.5 * (dxx + dyy + dzz);
        assert!(close(sq[0], quadrupole[0] + 1.5 * dxx - tr));
        assert!(close(sq[1], quadrupole[1] + 1.5 * dxy));
        let delta_trace =
            (sq[0] - quadrupole[0]) + (sq[2] - quadrupole[2]) + (sq[5] - quadrupole[5]);
        assert!(delta_trace.abs() < 1.0e-12);
    }

    #[test]
    fn h0_anisotropy_alpha_matches_expected_scalar() {
        assert_eq!(H0_ANISOTROPY_ALPHA.to_bits(), 0x3ff8_0000_0000_0000);
        assert!((H0_ANISOTROPY_ALPHA - 1.5).abs() < 1.0e-14);
    }

    #[test]
    fn h0_anisotropy_pair_reference_distance_uses_atomic_radius_sum() {
        let r0 = h0_anisotropy_pair_reference_distance_from_atomic_radii(2.0, 4.0).unwrap();
        assert!((r0 - 6.0).abs() < 1.0e-14);
        assert!(h0_anisotropy_pair_reference_distance_from_atomic_radii(0.0, 4.0).is_err());
    }

    #[test]
    fn h0_anisotropy_dipole_field_matches_expected_scaling() {
        let displacement = [1.2, -0.4, 0.3];
        let scale = 0.17;
        let r0 = 1.1;
        let alpha = 2.3;
        let field = h0_anisotropy_dipole_field(displacement, scale, r0, alpha);
        let distance = (1.2_f64 * 1.2 + 0.4_f64 * 0.4 + 0.3_f64 * 0.3).sqrt();
        let damping = 0.5 * (1.0 + erf(-alpha * (distance - r0)));
        for axis in 0..3 {
            assert!((field.value[axis] - scale * damping * displacement[axis]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn h0_anisotropy_dipole_field_derivative_matches_finite_difference() {
        let displacement = [0.7, -0.8, 0.2];
        let scale = -0.21;
        let r0 = 0.9;
        let alpha = 1.6;
        let field = h0_anisotropy_dipole_field(displacement, scale, r0, alpha);
        let step = 1.0e-6;
        for component in 0..3 {
            let mut plus = displacement;
            let mut minus = displacement;
            plus[component] += step;
            minus[component] -= step;
            let fp = h0_anisotropy_dipole_field(plus, scale, r0, alpha).value;
            let fm = h0_anisotropy_dipole_field(minus, scale, r0, alpha).value;
            for axis in 0..3 {
                let fd = (fp[axis] - fm[axis]) / (2.0 * step);
                assert!((fd - field.deriv_displacement[component][axis]).abs() < 2.0e-7);
            }
        }
    }

    #[test]
    fn h0_anisotropy_matrix_accumulation_matches_component_sum() {
        let shifted_dipole = [
            Matrix::from_vec(2, 2, vec![0.1, 0.2, 0.3, 0.4]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.3, 0.5, 0.7, -0.2]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.6, -0.1, 0.2, 0.8]).unwrap(),
        ];
        let field = [0.4, -0.2, 0.1];
        let matrix = h0_anisotropy_matrix_from_dipole_field(&shifted_dipole, field).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let expected = field[0] * shifted_dipole[0][(row, col)]
                    + field[1] * shifted_dipole[1][(row, col)]
                    + field[2] * shifted_dipole[2][(row, col)];
                assert!((matrix[(row, col)] - expected).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn h0_anisotropy_matrix_derivative_matches_finite_difference() {
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap();
        let dipole = [
            Matrix::from_vec(2, 2, vec![0.1, 0.02, 0.02, -0.1]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.0, -0.03, -0.03, 0.2]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.2, 0.04, 0.04, 0.1]).unwrap(),
        ];
        let quadrupole = [
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
        ];
        let displacement = [0.3, -0.4, 0.2];
        let scale = 0.33;
        let r0 = 0.6;
        let alpha = 1.2;
        let shifted =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, displacement).unwrap();
        let shifted_deriv = h0_shift_multipole_integrals_deriv_shift(
            &overlap,
            &dipole,
            &quadrupole,
            displacement,
            0,
        )
        .unwrap();
        let field = h0_anisotropy_dipole_field(displacement, scale, r0, alpha);
        let analytic = h0_anisotropy_matrix_deriv_displacement(
            &shifted.dipole,
            &shifted_deriv.dipole,
            &field,
            0,
        )
        .unwrap();
        let step = 1.0e-6;
        let mut plus = displacement;
        let mut minus = displacement;
        plus[0] += step;
        minus[0] -= step;
        let plus_shifted =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, plus).unwrap();
        let minus_shifted =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, minus).unwrap();
        let plus_matrix =
            h0_anisotropy_matrix_from_scaled_pair(&plus_shifted.dipole, plus, scale, r0, alpha)
                .unwrap();
        let minus_matrix =
            h0_anisotropy_matrix_from_scaled_pair(&minus_shifted.dipole, minus, scale, r0, alpha)
                .unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let fd = (plus_matrix[(row, col)] - minus_matrix[(row, col)]) / (2.0 * step);
                assert!((fd - analytic[(row, col)]).abs() < 2.0e-7);
            }
        }
    }

    #[test]
    fn h0_shift_operator_derivative_matches_finite_difference() {
        let monopole = 0.9;
        let dipole = [0.3, -0.2, 0.1];
        let quadrupole = [0.1, 0.02, -0.05, 0.03, 0.04, -0.05];
        let shift = [0.2, -0.5, 0.4];
        let (dd, dq) = h0_shift_operator_deriv_shift(monopole, dipole, shift, 1).unwrap();
        let step = 1.0e-6;
        let mut plus_shift = shift;
        let mut minus_shift = shift;
        plus_shift[1] += step;
        minus_shift[1] -= step;
        let (plus_d, plus_q) = h0_shift_operator(monopole, dipole, quadrupole, plus_shift);
        let (minus_d, minus_q) = h0_shift_operator(monopole, dipole, quadrupole, minus_shift);
        for axis in 0..3 {
            let fd = (plus_d[axis] - minus_d[axis]) / (2.0 * step);
            assert!((fd - dd[axis]).abs() < 1.0e-10);
        }
        for component in 0..6 {
            let fd = (plus_q[component] - minus_q[component]) / (2.0 * step);
            assert!((fd - dq[component]).abs() < 1.0e-10);
        }
    }

    #[test]
    fn h0_shift_operator_full_derivative_matches_finite_difference() {
        let monopole = 0.9;
        let dipole = [0.3, -0.2, 0.1];
        let quadrupole = [0.1, 0.02, -0.05, 0.03, 0.04, -0.05];
        let shift = [0.2, -0.5, 0.4];
        let d_monopole = -0.07;
        let d_dipole = [0.04, -0.01, 0.02];
        let d_quadrupole = [-0.02, 0.03, 0.01, -0.04, 0.02, 0.05];
        let d_shift = [0.03, -0.02, 0.01];
        let (analytic_dipole, analytic_quadrupole) = h0_shift_operator_derivative(
            monopole,
            dipole,
            quadrupole,
            shift,
            d_monopole,
            d_dipole,
            d_quadrupole,
            d_shift,
        );
        let step = 1.0e-6;
        let perturb3 = |base: [f64; 3], deriv: [f64; 3], scale: f64| {
            [
                base[0] + scale * deriv[0],
                base[1] + scale * deriv[1],
                base[2] + scale * deriv[2],
            ]
        };
        let perturb6 = |base: [f64; 6], deriv: [f64; 6], scale: f64| {
            [
                base[0] + scale * deriv[0],
                base[1] + scale * deriv[1],
                base[2] + scale * deriv[2],
                base[3] + scale * deriv[3],
                base[4] + scale * deriv[4],
                base[5] + scale * deriv[5],
            ]
        };
        let (plus_dipole, plus_quadrupole) = h0_shift_operator(
            monopole + step * d_monopole,
            perturb3(dipole, d_dipole, step),
            perturb6(quadrupole, d_quadrupole, step),
            perturb3(shift, d_shift, step),
        );
        let (minus_dipole, minus_quadrupole) = h0_shift_operator(
            monopole - step * d_monopole,
            perturb3(dipole, d_dipole, -step),
            perturb6(quadrupole, d_quadrupole, -step),
            perturb3(shift, d_shift, -step),
        );
        for axis in 0..3 {
            let fd = (plus_dipole[axis] - minus_dipole[axis]) / (2.0 * step);
            assert!((fd - analytic_dipole[axis]).abs() < 1.0e-10);
        }
        for component in 0..6 {
            let fd = (plus_quadrupole[component] - minus_quadrupole[component]) / (2.0 * step);
            assert!((fd - analytic_quadrupole[component]).abs() < 1.0e-10);
        }
    }

    #[test]
    fn h0_shift_multipole_integral_derivative_matches_finite_difference() {
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap();
        let dipole = [
            Matrix::from_vec(2, 2, vec![0.1, 0.02, 0.02, -0.1]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.0, -0.03, -0.03, 0.2]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.2, 0.04, 0.04, 0.1]).unwrap(),
        ];
        let quadrupole = [
            Matrix::from_vec(2, 2, vec![0.05, 0.01, 0.01, -0.02]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.02, 0.00, 0.00, 0.03]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.03, 0.02, 0.02, 0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.01, -0.02, -0.02, 0.00]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.04, 0.01, 0.01, -0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.02, -0.03, -0.03, 0.01]).unwrap(),
        ];
        let shift = [0.3, -0.2, 0.4];
        let analytic =
            h0_shift_multipole_integrals_deriv_shift(&overlap, &dipole, &quadrupole, shift, 2)
                .unwrap();
        let step = 1.0e-6;
        let mut plus_shift = shift;
        let mut minus_shift = shift;
        plus_shift[2] += step;
        minus_shift[2] -= step;
        let plus =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, plus_shift).unwrap();
        let minus =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, minus_shift).unwrap();
        for component in 0..3 {
            let fd = plus.dipole[component]
                .sub(&minus.dipole[component])
                .unwrap()
                .scaled(0.5 / step);
            for (a, b) in fd
                .data()
                .iter()
                .zip(analytic.dipole[component].data().iter())
            {
                assert!((a - b).abs() < 1.0e-10);
            }
        }
        for component in 0..6 {
            let fd = plus.quadrupole[component]
                .sub(&minus.quadrupole[component])
                .unwrap()
                .scaled(0.5 / step);
            for (a, b) in fd
                .data()
                .iter()
                .zip(analytic.quadrupole[component].data().iter())
            {
                assert!((a - b).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn h0_anisotropy_full_directional_derivative_matches_finite_difference() {
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap();
        let dipole = [
            Matrix::from_vec(2, 2, vec![0.1, 0.02, 0.02, -0.1]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.0, -0.03, -0.03, 0.2]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.2, 0.04, 0.04, 0.1]).unwrap(),
        ];
        let quadrupole = [
            Matrix::from_vec(2, 2, vec![0.05, 0.01, 0.01, -0.02]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.02, 0.00, 0.00, 0.03]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.03, 0.02, 0.02, 0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.01, -0.02, -0.02, 0.00]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.04, 0.01, 0.01, -0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.02, -0.03, -0.03, 0.01]).unwrap(),
        ];
        let d_overlap = Matrix::from_vec(2, 2, vec![0.03, -0.01, -0.01, 0.02]).unwrap();
        let d_dipole = [
            Matrix::from_vec(2, 2, vec![0.00, 0.01, 0.01, -0.02]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.02, 0.00, 0.00, 0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.01, 0.02, 0.02, 0.00]).unwrap(),
        ];
        let d_quadrupole = [
            Matrix::from_vec(2, 2, vec![0.01, -0.02, -0.02, 0.03]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.00, 0.01, 0.01, -0.01]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.02, 0.00, 0.00, -0.02]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.01, 0.03, 0.03, 0.00]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.03, -0.01, -0.01, 0.02]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.02, 0.01, 0.01, -0.03]).unwrap(),
        ];
        let displacement = [0.3, -0.2, 0.4];
        let d_displacement = [0.02, -0.03, 0.01];
        let scale = 0.7;
        let r0 = 1.2;
        let alpha = 1.6;

        let shifted =
            h0_shift_multipole_integrals(&overlap, &dipole, &quadrupole, displacement).unwrap();
        let shifted_deriv = h0_shift_multipole_integrals_derivative(
            &overlap,
            &dipole,
            &quadrupole,
            displacement,
            &d_overlap,
            &d_dipole,
            &d_quadrupole,
            d_displacement,
        )
        .unwrap();
        let field = h0_anisotropy_dipole_field(displacement, scale, r0, alpha);
        let analytic = h0_anisotropy_matrix_directional_derivative(
            &shifted.dipole,
            &shifted_deriv.dipole,
            &field,
            d_displacement,
        )
        .unwrap();

        let step = 1.0e-6;
        let plus_overlap = perturb_matrix(&overlap, &d_overlap, step);
        let minus_overlap = perturb_matrix(&overlap, &d_overlap, -step);
        let plus_dipole: [Matrix; 3] =
            std::array::from_fn(|idx| perturb_matrix(&dipole[idx], &d_dipole[idx], step));
        let minus_dipole: [Matrix; 3] =
            std::array::from_fn(|idx| perturb_matrix(&dipole[idx], &d_dipole[idx], -step));
        let plus_quadrupole: [Matrix; 6] =
            std::array::from_fn(|idx| perturb_matrix(&quadrupole[idx], &d_quadrupole[idx], step));
        let minus_quadrupole: [Matrix; 6] =
            std::array::from_fn(|idx| perturb_matrix(&quadrupole[idx], &d_quadrupole[idx], -step));
        let plus_displacement = [
            displacement[0] + step * d_displacement[0],
            displacement[1] + step * d_displacement[1],
            displacement[2] + step * d_displacement[2],
        ];
        let minus_displacement = [
            displacement[0] - step * d_displacement[0],
            displacement[1] - step * d_displacement[1],
            displacement[2] - step * d_displacement[2],
        ];
        let plus_shifted = h0_shift_multipole_integrals(
            &plus_overlap,
            &plus_dipole,
            &plus_quadrupole,
            plus_displacement,
        )
        .unwrap();
        let minus_shifted = h0_shift_multipole_integrals(
            &minus_overlap,
            &minus_dipole,
            &minus_quadrupole,
            minus_displacement,
        )
        .unwrap();
        let plus_matrix = h0_anisotropy_matrix_from_scaled_pair(
            &plus_shifted.dipole,
            plus_displacement,
            scale,
            r0,
            alpha,
        )
        .unwrap();
        let minus_matrix = h0_anisotropy_matrix_from_scaled_pair(
            &minus_shifted.dipole,
            minus_displacement,
            scale,
            r0,
            alpha,
        )
        .unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let fd = (plus_matrix[(row, col)] - minus_matrix[(row, col)]) / (2.0 * step);
                assert!((fd - analytic[(row, col)]).abs() < 1.0e-7);
            }
        }
    }
}

/// the generic charge value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every value function genericized in this file, moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::{H0_SHPOLY2_SCALE, H0_SHPOLY4_SCALE};

    pub(super) fn h0_shell_level(selfenergy: f64, cn_shift: f64, coordination_number: f64) -> f64 {
        selfenergy - cn_shift * coordination_number
    }

    pub(super) fn shell_polynomial(
        element_scale: f64,
        shell_scale: f64,
        distance: f64,
        covalent_radius_sum: f64,
    ) -> f64 {
        if covalent_radius_sum.abs() <= 1.0e-14 {
            1.0
        } else {
            let reduced_distance = distance / covalent_radius_sum;
            let base = element_scale * shell_scale;
            let shpoly2 = H0_SHPOLY2_SCALE * base;
            let shpoly4 = H0_SHPOLY4_SCALE * base;
            1.0 + shpoly2 * reduced_distance + shpoly4 * reduced_distance * distance
        }
    }

    pub(super) fn eht_prefactor(
        level_a: f64,
        level_b: f64,
        wolfsberg_pair: f64,
        polynomial_a: f64,
        polynomial_b: f64,
    ) -> f64 {
        wolfsberg_pair * 0.5 * (level_a + level_b) * polynomial_a * polynomial_b
    }

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    /// 1000 points spanning the physical domain of every argument: shell
    /// self-energies `∈ [−1.2, 0]` Eh, CN shifts `∈ [−0.1, 0.1]`, coordination
    /// numbers `CN ∈ [0, 12]`, pair distances `r ∈ [0.2, 14]` bohr and covalent
    /// radius sums `∈ [1.5, 7]` bohr. Every 250th point drives
    /// `shell_polynomial` onto its degenerate `crs ≤ 1e-14` branch.
    #[test]
    fn h0_value_kernels_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let selfenergy = -1.2 + 1.2 * u;
            let cn_shift = -0.1 + 0.2 * v;
            let cn = 12.0 * w;
            assert_bits(
                "h0_shell_level",
                i,
                super::h0_shell_level(selfenergy, cn_shift, cn),
                h0_shell_level(selfenergy, cn_shift, cn),
            );

            let distance = 0.2 + 13.8 * v;
            let crs = if i % 250 == 0 { 0.0 } else { 1.5 + 5.5 * w };
            let element_scale = 0.05 + 2.0 * u;
            let shell_scale = 0.05 + 2.0 * w;
            assert_bits(
                "shell_polynomial",
                i,
                super::shell_polynomial(element_scale, shell_scale, distance, crs),
                shell_polynomial(element_scale, shell_scale, distance, crs),
            );

            let level_a = super::h0_shell_level(selfenergy, cn_shift, cn);
            let level_b = super::h0_shell_level(selfenergy - 0.3 * w, cn_shift + 0.02, 12.0 * u);
            let poly_a = super::shell_polynomial(element_scale, shell_scale, distance, crs);
            let poly_b = super::shell_polynomial(shell_scale, element_scale, distance, crs);
            let wolfsberg = 0.5 + 1.5 * v;
            assert_bits(
                "eht_prefactor",
                i,
                super::eht_prefactor(level_a, level_b, wolfsberg, poly_a, poly_b),
                eht_prefactor(level_a, level_b, wolfsberg, poly_a, poly_b),
            );
        }
    }
}
