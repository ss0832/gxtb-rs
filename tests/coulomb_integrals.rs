// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §8.3 (plan NMR integral families) — the gates on the nuclear-attraction integral
//! family: the Boys function, the McMurchie–Davidson Hermite machinery, and
//! the one-electron operators NMR `σ` (PSO/DSO), `J_NN'` (FC/SD/PSO/DSO) and
//! the hyperfine dipolar tensor consume.
//!
//! Every gate is in the `assert!(err <= tol)` form (so a NaN fails), carries
//! the MEASURED number in its message, and asserts a symmetry rather than
//! imposing one.
//!
//! | gate | identity | tolerance |
//! |---|---|---|
//! | 1 | s–s closed form `(2π/p) e^{−μ R²} F_0(p R_PC²)` | 1e-13 rel |
//! | 2 | MD vs Becke-grid quadrature, every operator | 1e-8 |
//! | 3 | translation invariance `∂_μ + ∂_ν + ∂_N = 0` (ANALYTIC) | 1e-12 |
//! | 4 | Laplace identity `Σ_α⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N) χ_ν(R_N)` | 1e-10 rel |
//! | 5 | Boys value table + the `l > 4` / `m > 12` refusals | 1e-13 rel |
//! | 6 | Hermiticity / PSO antisymmetry (asserted, never imposed) | 1e-12 |
//! | 7 | non-vacuity of every operator | `> 1e-6` |
//! | 8 | hyperfine `A_dip`: traceless, symmetric, rotationally covariant, quadrature | see below |
//!
//! Two cross-gates beyond the design notes list, both aimed at what the water fixture
//! cannot reach: `hermite_expansion_matches_the_crate_overlap` ties `E^{ij}_t`
//! to `formula::overlap` at Cartesian powers up to 4, and
//! `upper_angular_momentum_path` re-runs the identities and the quadrature on
//! a synthetic `l = 4 × l = 3` pair (the production q-vSZP basis of water tops
//! out well below the crate's `l = 4`).

use gxtb_rs::formula::coulomb::{
    AoPointEvaluator, BOYS_SERIES_LIMIT, CoulombShell, DsoMatrices, MAX_BOYS_ORDER,
    antisymmetry_defect, ao_values_at_point, boys_function, delta_function_matrix, dso_matrices,
    field_gradient_matrices, hermite_expansion_coefficients, hermiticity_defect,
    nuclear_attraction_center_derivatives, nuclear_attraction_matrix, nuclear_field_matrices,
    primitive_nuclear_attraction_raw, production_coulomb_basis, pso_matrices, spin_dipole_matrices,
};
use gxtb_rs::formula::overlap::{
    CartesianGaussianPrimitive, cartesian_primitive_normalization, primitive_overlap,
};
use gxtb_rs::magnetic::hyperfine::{default_isotope, dipolar_hyperfine_tensors};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::solvation::lebedev::lebedev_grid;
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf_options() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_derivative_buffers: false,
        ..GeneratedScfOptions::default()
    }
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

/// The water-like 3-atom fixture with REAL crate parameters: the production
/// q-vSZP AO basis, in the AO order every density matrix of the crate uses.
fn water_basis() -> (Molecule, Vec<CoulombShell>) {
    let calculator = calculator();
    let molecule = water();
    let options = scf_options();
    let shells = production_coulomb_basis(calculator.parameters(), &molecule, &options)
        .expect("production AO basis");
    (molecule, shells)
}

fn max_abs(matrix: &Matrix) -> f64 {
    matrix.max_abs()
}

fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
    let mut worst: f64 = 0.0;
    for row in 0..a.nrows() {
        for column in 0..a.ncols() {
            worst = worst.max((a[(row, column)] - b[(row, column)]).abs());
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// Becke-grid quadrature (the independent reference for gate 2 and gate 8)
// ---------------------------------------------------------------------------

/// Radial grid points: 128 Gauss–Chebyshev (2nd kind) nodes on Becke's
/// `r = r_m (1+x)/(1−x)` transform, per atom.
const RADIAL_POINTS: usize = 128;

/// Lebedev angular grid order (exact for spherical harmonics up to degree 29).
const LEBEDEV_POINTS: usize = 302;

/// Becke `r_m`: the Bragg–Slater radius in bohr, halved for everything but
/// hydrogen (Becke 1988). Only the elements of the fixture are tabulated; an
/// untabulated element falls back to 1 bohr, which changes the grid's
/// efficiency, never its limit.
fn becke_radial_scale(atomic_number: u8) -> f64 {
    match atomic_number {
        1 => 0.661_404_9,
        8 => 0.566_918_5,
        _ => 1.0,
    }
}

/// Becke's fuzzy-cell step function, three iterations of `f(μ) = (3μ − μ³)/2`.
fn becke_step(mu: f64) -> f64 {
    let mut value = mu;
    for _ in 0..3 {
        value = 1.5 * value - 0.5 * value * value * value;
    }
    0.5 * (1.0 - value)
}

fn becke_cell_weights(molecule: &Molecule, point: [f64; 3]) -> Vec<f64> {
    let atoms = molecule.atoms();
    let distances: Vec<f64> = atoms
        .iter()
        .map(|atom| {
            let d = [
                point[0] - atom.position[0],
                point[1] - atom.position[1],
                point[2] - atom.position[2],
            ];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .collect();
    let mut cell = vec![1.0_f64; atoms.len()];
    for i in 0..atoms.len() {
        for j in 0..atoms.len() {
            if i == j {
                continue;
            }
            let separation = {
                let d = [
                    atoms[i].position[0] - atoms[j].position[0],
                    atoms[i].position[1] - atoms[j].position[1],
                    atoms[i].position[2] - atoms[j].position[2],
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            let mu = (distances[i] - distances[j]) / separation;
            cell[i] *= becke_step(mu);
        }
    }
    let total: f64 = cell.iter().sum();
    if total == 0.0 {
        return vec![0.0; atoms.len()];
    }
    cell.iter().map(|value| value / total).collect()
}

struct GridPoint {
    position: [f64; 3],
    weight: f64,
}

/// A Becke-partitioned atom-centred grid: `RADIAL_POINTS` Gauss–Chebyshev
/// radial nodes × `LEBEDEV_POINTS` Lebedev angular nodes per atom, with
/// Becke's fuzzy-cell partition of unity.
///
/// The Lebedev sphere is what makes the `1/r_N³` operators integrable: their
/// singular part is a pure `ℓ = 1` or `ℓ = 2` harmonic, which the Lebedev
/// weights annihilate exactly at EVERY radius. A Cartesian product grid would
/// not.
fn becke_grid(molecule: &Molecule, radial: usize, angular: &AngularGrid) -> Vec<GridPoint> {
    let per_atom = radial * angular.directions.len();
    let mut grid = Vec::with_capacity(molecule.len() * per_atom);
    for atom in molecule.atoms() {
        let r_m = becke_radial_scale(atom.atomic_number);
        for i in 1..=radial {
            let theta = (i as f64) * std::f64::consts::PI / ((radial + 1) as f64);
            let x = theta.cos();
            let radius = r_m * (1.0 + x) / (1.0 - x);
            // ∫₀^∞ f r² dr = ∫₋₁¹ f r² (dr/dx) dx, Gauss–Chebyshev 2nd kind:
            // ∫₋₁¹ g dx ≈ Σ [π/(n+1) sin θ_i] g(x_i).
            let chebyshev = std::f64::consts::PI / ((radial + 1) as f64) * theta.sin();
            let jacobian = 2.0 * r_m / ((1.0 - x) * (1.0 - x));
            let radial_weight = chebyshev * radius * radius * jacobian;
            for (direction, angular_weight) in angular.directions.iter().zip(angular.weights.iter())
            {
                let position = [
                    atom.position[0] + radius * direction[0],
                    atom.position[1] + radius * direction[1],
                    atom.position[2] + radius * direction[2],
                ];
                grid.push(GridPoint {
                    position,
                    // The angular weights are normalized to 1, so ∫ dΩ = 4π Σ w.
                    weight: radial_weight * 4.0 * std::f64::consts::PI * angular_weight,
                });
            }
        }
    }
    // Becke partition of unity, applied per point to the atom whose grid the
    // point came from.
    for (index, point) in grid.iter_mut().enumerate() {
        let owner = index / per_atom;
        let cell = becke_cell_weights(molecule, point.position);
        point.weight *= cell[owner];
    }
    grid
}

/// A unit-sphere quadrature: directions and weights normalized to `Σ w = 1`.
struct AngularGrid {
    directions: Vec<[f64; 3]>,
    weights: Vec<f64>,
    label: String,
}

impl AngularGrid {
    /// The crate's Lebedev grids (exact for spherical harmonics up to degree
    /// 29 at 302 points).
    fn lebedev(size: usize) -> Self {
        let (directions, weights) = lebedev_grid(size).expect("lebedev grid");
        Self {
            directions,
            weights,
            label: format!("Lebedev-{size}"),
        }
    }

    /// A Gauss–Legendre(θ) × trapezoid(φ) product rule: exact for spherical
    /// harmonics up to degree `2·n_theta − 1` in `θ` and `|m| < n_phi/2`.
    ///
    /// The crate's Lebedev table stops at 302 points (degree 29), which floors
    /// the angular error of this cross-check around 1e-5; a product rule has
    /// no such ceiling, so the converged reference is built here.
    fn gauss_product(n_theta: usize, n_phi: usize) -> Self {
        let (nodes, weights) = gauss_legendre(n_theta);
        let mut directions = Vec::with_capacity(n_theta * n_phi);
        let mut out_weights = Vec::with_capacity(n_theta * n_phi);
        for (&cos_theta, &weight) in nodes.iter().zip(weights.iter()) {
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            for k in 0..n_phi {
                let phi = 2.0 * std::f64::consts::PI * (k as f64) / (n_phi as f64);
                directions.push([sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta]);
                // ∫ dΩ / 4π = (1/2)∫ d(cosθ) (1/2π)∫ dφ.
                out_weights.push(0.5 * weight / (n_phi as f64));
            }
        }
        Self {
            directions,
            weights: out_weights,
            label: format!("GaussLegendre-{n_theta}x{n_phi}"),
        }
    }

    fn len(&self) -> usize {
        self.directions.len()
    }
}

/// Gauss–Legendre nodes and weights on `[-1, 1]` by Newton iteration on the
/// Legendre polynomial (the recurrence and its derivative, both exact).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        // Chebyshev starting guess, refined to machine precision.
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..100 {
            let mut p0 = 1.0;
            let mut p1 = 0.0;
            for k in 0..n {
                let p2 = p1;
                p1 = p0;
                p0 = ((2 * k + 1) as f64 * x * p1 - (k as f64) * p2) / ((k + 1) as f64);
            }
            derivative = (n as f64) * (x * p0 - p1) / (x * x - 1.0);
            let delta = -p0 / derivative;
            x += delta;
            if delta.abs() < 1.0e-16 {
                break;
            }
        }
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    (nodes, weights)
}

/// The AO-index → shell-centre map the DSO operator's ket reference needs.
fn ao_centers(shells: &[CoulombShell]) -> Vec<[f64; 3]> {
    let nao = shells
        .iter()
        .map(|shell| shell.ao_offset + 2 * shell.angular_momentum + 1)
        .max()
        .unwrap_or(0);
    let mut centers = vec![[0.0; 3]; nao];
    for shell in shells {
        for index in 0..(2 * shell.angular_momentum + 1) {
            centers[shell.ao_offset + index] = shell.center;
        }
    }
    centers
}

/// Every operator of the family, integrated numerically on the Becke grid.
struct QuadratureOperators {
    attraction: Matrix,
    field: [Matrix; 3],
    spin_dipole: [[Matrix; 3]; 3],
    pso: [Matrix; 3],
    dso: [[Matrix; 3]; 3],
}

fn quadrature_operators(
    molecule: &Molecule,
    shells: &[CoulombShell],
    nucleus: [f64; 3],
    radial: usize,
    angular: &AngularGrid,
) -> QuadratureOperators {
    let evaluator = AoPointEvaluator::new(shells).expect("evaluator");
    let nao = evaluator.ao_count();
    let centers = ao_centers(shells);
    let grid = becke_grid(molecule, radial, angular);

    let mut attraction = Matrix::zeros(nao, nao);
    let mut field: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
    let mut spin_dipole: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(nao, nao)));
    let mut pso: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
    let mut dso: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(nao, nao)));

    let mut ket_scratch = vec![0.0_f64; nao];
    for point in &grid {
        if point.weight == 0.0 {
            continue;
        }
        let (values, gradients) = evaluator.values_and_gradients(point.position);
        let d = [
            point.position[0] - nucleus[0],
            point.position[1] - nucleus[1],
            point.position[2] - nucleus[2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 == 0.0 {
            continue;
        }
        let r = r2.sqrt();
        let inverse_r = 1.0 / r;
        let inverse_r3 = inverse_r / r2;
        let inverse_r5 = inverse_r3 / r2;
        let w = point.weight;

        // 1/r_N
        for mu in 0..nao {
            let left = w * inverse_r * values[mu];
            if left == 0.0 {
                continue;
            }
            for nu in 0..nao {
                attraction[(mu, nu)] += left * values[nu];
            }
        }
        // (r_N)_α / r_N³
        for alpha in 0..3 {
            let factor = w * d[alpha] * inverse_r3;
            for mu in 0..nao {
                let left = factor * values[mu];
                if left == 0.0 {
                    continue;
                }
                for nu in 0..nao {
                    field[alpha][(mu, nu)] += left * values[nu];
                }
            }
        }
        // (3 r_α r_β − r² δ_αβ)/r⁵
        for alpha in 0..3 {
            for beta in 0..3 {
                let mut numerator = 3.0 * d[alpha] * d[beta];
                if alpha == beta {
                    numerator -= r2;
                }
                let factor = w * numerator * inverse_r5;
                for mu in 0..nao {
                    let left = factor * values[mu];
                    if left == 0.0 {
                        continue;
                    }
                    for nu in 0..nao {
                        spin_dipole[alpha][beta][(mu, nu)] += left * values[nu];
                    }
                }
            }
        }
        // ε_{αβγ} (r_β/r³) ∂_γ acting on the KET
        for alpha in 0..3 {
            let beta = (alpha + 1) % 3;
            let gamma = (alpha + 2) % 3;
            for nu in 0..nao {
                ket_scratch[nu] =
                    inverse_r3 * (d[beta] * gradients[nu][gamma] - d[gamma] * gradients[nu][beta]);
            }
            for mu in 0..nao {
                let left = w * values[mu];
                if left == 0.0 {
                    continue;
                }
                for nu in 0..nao {
                    pso[alpha][(mu, nu)] += left * ket_scratch[nu];
                }
            }
        }
        // [(r_ν·r_N) δ_αβ − r_{N,α} r_{ν,β}] / r_N³, r_ν from the KET centre
        for alpha in 0..3 {
            for beta in 0..3 {
                for nu in 0..nao {
                    let r_nu = [
                        point.position[0] - centers[nu][0],
                        point.position[1] - centers[nu][1],
                        point.position[2] - centers[nu][2],
                    ];
                    let mut numerator = -d[alpha] * r_nu[beta];
                    if alpha == beta {
                        numerator += r_nu[0] * d[0] + r_nu[1] * d[1] + r_nu[2] * d[2];
                    }
                    ket_scratch[nu] = numerator * inverse_r3 * values[nu];
                }
                for mu in 0..nao {
                    let left = w * values[mu];
                    if left == 0.0 {
                        continue;
                    }
                    for nu in 0..nao {
                        dso[alpha][beta][(mu, nu)] += left * ket_scratch[nu];
                    }
                }
            }
        }
    }
    QuadratureOperators {
        attraction,
        field,
        spin_dipole,
        pso,
        dso,
    }
}

// ---------------------------------------------------------------------------
// Gate 1 — the s–s closed form
// ---------------------------------------------------------------------------

/// `⟨s_A|1/|r−C||s_B⟩ = (2π/p) e^{−μ R_AB²} F_0(p R_PC²)` over RAW
/// (un-normalized) primitives, for a spread of exponents and geometries —
/// including the `R_PC = 0` limit `F_0(0) = 1` and a case pushed past the Boys
/// series/asymptotic switch (`p R_PC² > 30`).
#[test]
fn gate1_ss_closed_form() {
    let cases: [([f64; 3], [f64; 3], [f64; 3], f64, f64); 6] = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 1.0),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 0.7], 0.8, 1.3),
        (
            [-0.5, 0.2, 0.1],
            [0.9, -0.3, 1.1],
            [0.2, 0.8, -0.4],
            2.7,
            0.31,
        ),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 6.0], 5.0, 4.0),
        (
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 12.0],
            9.0,
            11.0,
        ),
        (
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            0.05,
            0.07,
        ),
    ];
    let mut worst: f64 = 0.0;
    let mut worst_label = String::new();
    for (center_a, center_b, nucleus, exponent_a, exponent_b) in cases {
        let integral = primitive_nuclear_attraction_raw(
            exponent_a,
            [0, 0, 0],
            center_a,
            exponent_b,
            [0, 0, 0],
            center_b,
            nucleus,
        )
        .expect("s-s raw integral");
        let p = exponent_a + exponent_b;
        let mu = exponent_a * exponent_b / p;
        let mut r_ab2 = 0.0;
        let mut product_center = [0.0; 3];
        for axis in 0..3 {
            let delta = center_a[axis] - center_b[axis];
            r_ab2 += delta * delta;
            product_center[axis] = (exponent_a * center_a[axis] + exponent_b * center_b[axis]) / p;
        }
        let mut r_pc2 = 0.0;
        for axis in 0..3 {
            let delta = product_center[axis] - nucleus[axis];
            r_pc2 += delta * delta;
        }
        let closed = (2.0 * std::f64::consts::PI / p)
            * (-mu * r_ab2).exp()
            * boys_function(0, p * r_pc2).expect("F0");
        let relative = (integral - closed).abs() / closed.abs().max(1.0e-300);
        if relative > worst {
            worst = relative;
            worst_label = format!(
                "a={exponent_a} b={exponent_b} pR_PC^2={:.3} MD={integral:e} closed={closed:e}",
                p * r_pc2
            );
        }
    }
    assert!(
        worst <= 1.0e-13,
        "s-s closed form: worst relative deviation {worst:e} (tolerance 1e-13); {worst_label}"
    );
    println!("gate1 s-s closed form: worst relative deviation {worst:e}");
}

/// The Hermite expansion coefficients against the crate's OWN overlap
/// integrals: `∫ Λ_t dx = 0` for `t > 0`, so
///
/// ```text
///   ⟨a,i,A|b,j,B⟩_raw = E^{i_x j_x}_0 E^{i_y j_y}_0 E^{i_z j_z}_0 (π/p)^{3/2}.
/// ```
///
/// This ties the `E` table to `formula::overlap` — the same objects this
/// family is supposed to integrate over — at every Cartesian power up to the
/// crate's `l = 4`, which the water fixture's basis never reaches.
#[test]
fn hermite_expansion_matches_the_crate_overlap() {
    let center_a = [-0.31, 0.22, 0.07];
    let center_b = [0.64, -0.18, 0.93];
    let exponent_a = 1.37;
    let exponent_b = 0.53;
    let p = exponent_a + exponent_b;
    let mut worst: f64 = 0.0;
    let mut worst_label = String::new();
    for angular_a in [
        [0, 0, 0],
        [1, 0, 0],
        [2, 1, 0],
        [0, 2, 2],
        [4, 0, 0],
        [1, 1, 2],
    ] {
        for angular_b in [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 2],
            [3, 1, 0],
            [0, 0, 4],
            [2, 2, 0],
        ] {
            let mut hermite = (std::f64::consts::PI / p).powf(1.5);
            for axis in 0..3 {
                hermite *= hermite_expansion_coefficients(
                    angular_a[axis],
                    angular_b[axis],
                    exponent_a,
                    exponent_b,
                    center_a[axis],
                    center_b[axis],
                )
                .expect("E coefficients")[0];
            }
            let normalized = primitive_overlap(
                CartesianGaussianPrimitive {
                    exponent: exponent_a,
                    coefficient: 1.0,
                    angular: angular_a,
                },
                center_a,
                CartesianGaussianPrimitive {
                    exponent: exponent_b,
                    coefficient: 1.0,
                    angular: angular_b,
                },
                center_b,
            )
            .expect("crate overlap");
            let raw = normalized
                / (cartesian_primitive_normalization(exponent_a, angular_a)
                    * cartesian_primitive_normalization(exponent_b, angular_b));
            let relative = (hermite - raw).abs() / raw.abs().max(1.0e-300);
            if relative > worst {
                worst = relative;
                worst_label =
                    format!("{angular_a:?}|{angular_b:?}: E {hermite:e} vs overlap {raw:e}");
            }
        }
    }
    assert!(
        worst <= 1.0e-13,
        "Hermite E coefficients vs formula::overlap: worst relative deviation {worst:e} \
         (tolerance 1e-13); {worst_label}"
    );
    println!("hermite E vs crate overlap: worst relative deviation {worst:e}");
}

// ---------------------------------------------------------------------------
// Gate 5 — the Boys value table, and the refusals
// ---------------------------------------------------------------------------

/// Romberg integration of `f` on `[0, 1]` — the INDEPENDENT reference for the
/// Boys values: it knows nothing about the series, the recursions or the
/// asymptotic form.
fn romberg(f: impl Fn(f64) -> f64, levels: usize) -> f64 {
    let mut previous = vec![0.5 * (f(0.0) + f(1.0))];
    let mut step = 1.0;
    for level in 1..levels {
        step *= 0.5;
        let points = 1usize << (level - 1);
        // Compensated (Kahan) summation: at level 16 the plain sum of 32768
        // terms already carries ~1e-14 of accumulated rounding, which would
        // make the REFERENCE, not the Boys function, set the gate.
        let mut sum = 0.0_f64;
        let mut compensation = 0.0_f64;
        for k in 0..points {
            let term = f(step * (2 * k + 1) as f64) - compensation;
            let updated = sum + term;
            compensation = (updated - sum) - term;
            sum = updated;
        }
        let mut current = vec![0.0; level + 1];
        current[0] = 0.5 * previous[0] + step * sum;
        let mut factor = 4.0;
        for column in 1..=level {
            current[column] =
                current[column - 1] + (current[column - 1] - previous[column - 1]) / (factor - 1.0);
            factor *= 4.0;
        }
        previous = current;
    }
    previous[previous.len() - 1]
}

/// Boys values against Romberg quadrature of the defining integral, the two
/// closed forms, and the exact ladder identity.
#[test]
fn high_order_boys_moments_retain_their_binary64_tails() {
    use gxtb_rs::formula::coulomb::boys_function_table;
    // Upper-bound tail at x >= 10^4 by replacing exp(-u) with
    // exp(-x/2) exp(-u/2) on u >= x. It cannot affect binary64 rounding.
    // Subnormal words below were rounded once from a 120-digit evaluation
    // of Gamma(m + 1/2)/(2 x^(m + 1/2)), at the exact binary64 input x.
    let mut maximum_normal_error = 0.0_f64;
    let mut maximum_subnormal_ulps = 0;
    let mut counts = [0; 3];
    for x in [1.0e4_f64, 1.0e8, 1.0e16, 1.0e24, 1.0e26, 1.0e28] {
        let mut moments = [0.0; 13];
        boys_function_table(12, x, &mut moments).unwrap();
        assert!(moments.windows(2).all(|pair| pair[0] >= pair[1]));
        let mut gamma = 0.5 * std::f64::consts::PI.sqrt();
        for (m, &actual) in moments.iter().enumerate() {
            if (x == 1.0e26 && m == 12) || (x == 1.0e28 && m >= 11) {
                let expected_bits = match (x, m) {
                    (1.0e26, 12) => 0x0015_21a6,
                    (1.0e28, 11) => 0x072d_844e,
                    _ => 0,
                };
                assert!(actual >= 0.0 && actual.is_finite());
                if expected_bits == 0 {
                    assert_eq!(actual.to_bits(), 0);
                    counts[2] += 1;
                } else {
                    assert!(actual.is_subnormal());
                    let ulps = actual.to_bits().abs_diff(expected_bits);
                    assert!(ulps <= 4, "x={x} m={m} got {ulps} ULP");
                    maximum_subnormal_ulps = maximum_subnormal_ulps.max(ulps);
                    counts[1] += 1;
                }
            } else {
                // Apply x^(-m-1/2) as a product of separate inverse powers.
                let inverse_power = x.recip().powi(m as i32) / x.sqrt();
                let expected = gamma * inverse_power;
                assert!(actual.is_normal() && expected.is_normal());
                let error = (actual / expected - 1.0).abs();
                maximum_normal_error = maximum_normal_error.max(error);
                assert!(error <= 2.0e-13, "x={x} m={m} error {error}");
                counts[0] += 1;
            }
            gamma *= m as f64 + 0.5;
        }
    }
    assert_eq!(counts, [75, 2, 1]);
    eprintln!(
        "Boys normal relative error {maximum_normal_error:.3e}, subnormal ULP {maximum_subnormal_ulps}"
    );
}

#[test]
fn gate5_boys_table_and_refusals() {
    // (a) F_m(0) = 1/(2m+1), exactly.
    let mut worst_zero: f64 = 0.0;
    for m in 0..=MAX_BOYS_ORDER {
        let value = boys_function(m, 0.0).expect("F_m(0)");
        let reference = 1.0 / ((2 * m + 1) as f64);
        worst_zero = worst_zero.max((value - reference).abs() / reference);
    }
    assert!(
        worst_zero <= 1.0e-15,
        "F_m(0) = 1/(2m+1): worst relative deviation {worst_zero:e} (tolerance 1e-15)"
    );

    // (b) F_0(x) = sqrt(pi) erf(sqrt(x)) / (2 sqrt(x)).
    let mut worst_f0: f64 = 0.0;
    for &x in &[
        1.0e-8, 1.0e-4, 0.01, 0.5, 2.0, 7.5, 15.0, 29.0, 29.999, 30.0, 30.001, 55.0, 120.0, 600.0,
    ] {
        let value = boys_function(0, x).expect("F_0");
        let reference =
            std::f64::consts::PI.sqrt() * gxtb_rs::formula::erf(x.sqrt()) / (2.0 * x.sqrt());
        worst_f0 = worst_f0.max((value - reference).abs() / reference.abs());
    }
    assert!(
        worst_f0 <= 1.0e-14,
        "F_0 closed form: worst relative deviation {worst_f0:e} (tolerance 1e-14)"
    );

    // (c) the whole table against Romberg quadrature of ∫₀¹ t^{2m} e^{−x t²} dt.
    let mut worst_table: f64 = 0.0;
    let mut worst_case = String::new();
    for &x in &[
        0.0, 1.0e-6, 0.1, 1.0, 5.0, 12.0, 25.0, 29.9, 30.0, 30.1, 45.0, 60.0,
    ] {
        for m in 0..=MAX_BOYS_ORDER {
            let value = boys_function(m, x).expect("F_m");
            let reference = romberg(|t| t.powi(2 * m as i32) * (-x * t * t).exp(), 16);
            let relative = (value - reference).abs() / reference.abs().max(1.0e-300);
            if relative > worst_table {
                worst_table = relative;
                worst_case = format!("m={m} x={x} boys={value:e} romberg={reference:e}");
            }
        }
    }
    assert!(
        worst_table <= 1.0e-14,
        "Boys value table vs Romberg quadrature: worst relative deviation {worst_table:e} \
         (tolerance 1e-14); {worst_case}"
    );

    // (d) the exact ladder identity (2m+1) F_m = 2x F_{m+1} + e^{−x}, which
    //     ties the downward (x < 30) and upward (x >= 30) recursions together.
    let mut worst_ladder: f64 = 0.0;
    for &x in &[
        1.0e-6, 0.25, 3.0, 11.0, 29.5, 30.0, 33.0, 80.0, 400.0, 1000.0,
    ] {
        for m in 0..MAX_BOYS_ORDER {
            let low = boys_function(m, x).expect("F_m");
            let high = boys_function(m + 1, x).expect("F_{m+1}");
            let left = ((2 * m + 1) as f64) * low;
            let right = 2.0 * x * high + (-x).exp();
            worst_ladder = worst_ladder.max((left - right).abs() / left.abs().max(1.0e-300));
        }
    }
    assert!(
        worst_ladder <= 1.0e-14,
        "Boys ladder identity (2m+1)F_m = 2x F_{{m+1}} + e^-x: worst relative deviation \
         {worst_ladder:e} (tolerance 1e-14)"
    );

    // (e) refusals, typed and by name.
    assert!(
        boys_function(MAX_BOYS_ORDER + 1, 1.0).is_err(),
        "m = {} must be refused",
        MAX_BOYS_ORDER + 1
    );
    assert!(boys_function(2, -1.0).is_err(), "x < 0 must be refused");
    assert!(boys_function(2, f64::NAN).is_err(), "NaN x must be refused");
    assert!(
        hermite_expansion_coefficients(6, 0, 1.0, 1.0, 0.0, 0.0).is_err(),
        "a Cartesian power of 6 must be refused"
    );
    let too_high = CoulombShell {
        angular_momentum: 5,
        center: [0.0; 3],
        exponents: vec![1.0],
        coefficients: vec![1.0],
        ao_offset: 0,
    };
    let refusal = nuclear_attraction_matrix(std::slice::from_ref(&too_high), [0.0; 3]);
    assert!(refusal.is_err(), "an l = 5 AO shell must be refused");
    let message = format!("{}", refusal.unwrap_err());
    assert!(
        message.contains("l = 4"),
        "the l > 4 refusal must name the supported limit: {message}"
    );

    println!(
        "gate5 Boys: F_m(0) {worst_zero:e}, F_0 closed form {worst_f0:e}, Romberg table \
         {worst_table:e} at [{worst_case}], ladder identity {worst_ladder:e}; \
         series/asymptotic switch at x = {BOYS_SERIES_LIMIT}"
    );
}

// ---------------------------------------------------------------------------
// Gate 3 — translation invariance, as an ANALYTIC derivative identity
// ---------------------------------------------------------------------------

/// `∂/∂R_μ + ∂/∂R_ν + ∂/∂R_N = 0` on `⟨μ|1/r_N|ν⟩`.
///
/// All three legs are analytic: the bra/ket legs are Cartesian raise/lower
/// combinations, the nuclear leg a Hermite index shift. Nothing here is
/// finite-differenced, so the identity is between exact objects and the only
/// error is rounding.
#[test]
fn gate3_translation_invariance_is_analytic() {
    let (molecule, shells) = water_basis();
    let nucleus = molecule.atoms()[0].position;
    let derivatives =
        nuclear_attraction_center_derivatives(&shells, nucleus).expect("centre derivatives");
    let mut worst: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for axis in 0..3 {
        scale = scale
            .max(max_abs(&derivatives.bra[axis]))
            .max(max_abs(&derivatives.ket[axis]))
            .max(max_abs(&derivatives.nucleus[axis]));
        for row in 0..derivatives.bra[axis].nrows() {
            for column in 0..derivatives.bra[axis].ncols() {
                let sum = derivatives.bra[axis][(row, column)]
                    + derivatives.ket[axis][(row, column)]
                    + derivatives.nucleus[axis][(row, column)];
                worst = worst.max(sum.abs());
            }
        }
    }
    assert!(
        scale > 1.0e-6,
        "translation-invariance gate is vacuous: largest centre derivative {scale:e}"
    );
    assert!(
        worst <= 1.0e-12,
        "translation invariance d_mu + d_nu + d_N = 0: worst residual {worst:e} \
         (tolerance 1e-12; largest derivative element {scale:e})"
    );
    println!(
        "gate3 translation invariance: worst residual {worst:e}, largest derivative {scale:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate 4 — the Laplace identity (the SD sign pin of theory §13)
// ---------------------------------------------------------------------------

/// `Σ_α ⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N) χ_ν(R_N)`.
///
/// This is the identity that PINS the sign of the spin-dipole contact term:
/// with the opposite sign the spin-dipole operator would carry a spurious
/// Fermi-contact admixture. It is asserted at every nucleus of the fixture,
/// together with a non-vacuity assert on the point values (so a basis that
/// happened to vanish at the nucleus could not satisfy it trivially).
#[test]
fn gate4_laplace_identity_pins_the_sd_sign() {
    let (molecule, shells) = water_basis();
    let mut worst_relative: f64 = 0.0;
    let mut worst_point_value: f64 = f64::INFINITY;
    for atom in molecule.atoms() {
        let nucleus = atom.position;
        let gradient = field_gradient_matrices(&shells, nucleus).expect("field gradient");
        let delta = delta_function_matrix(&shells, nucleus).expect("point values");
        let values = ao_values_at_point(&shells, nucleus).expect("point values");
        let largest_value = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        worst_point_value = worst_point_value.min(largest_value);

        let nao = delta.nrows();
        let mut trace = Matrix::zeros(nao, nao);
        for axis in 0..3 {
            trace.add_assign(&gradient[axis][axis]).expect("trace");
        }
        let reference = delta.scaled(-4.0 * std::f64::consts::PI);
        let scale = max_abs(&reference).max(1.0e-300);
        let difference = max_abs_difference(&trace, &reference);
        worst_relative = worst_relative.max(difference / scale);

        // The spin-dipole tensor built on the SAME decomposition must then be
        // traceless, delta term included.
        let spin_dipole = spin_dipole_matrices(&shells, nucleus).expect("spin dipole");
        let mut sd_trace = Matrix::zeros(nao, nao);
        for axis in 0..3 {
            sd_trace
                .add_assign(&spin_dipole[axis][axis])
                .expect("sd trace");
        }
        let sd_scale = spin_dipole
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, m| acc.max(max_abs(m)));
        let sd_defect = max_abs(&sd_trace) / sd_scale.max(1.0e-300);
        assert!(
            sd_defect <= 1.0e-12,
            "Tr(SD) must vanish identically: {sd_defect:e} relative (tolerance 1e-12, \
             |SD|max = {sd_scale:e})"
        );
    }
    assert!(
        worst_point_value > 1.0e-3,
        "Laplace gate is vacuous: the smallest largest-AO point value over the nuclei is \
         {worst_point_value:e}"
    );
    assert!(
        worst_relative <= 1.0e-10,
        "Laplace identity sum_a <mu|d^2_a (1/r_N)|nu> = -4 pi chi_mu chi_nu: worst relative \
         deviation {worst_relative:e} (tolerance 1e-10)"
    );
    println!(
        "gate4 Laplace identity: worst relative deviation {worst_relative:e}; smallest \
         largest-AO point value {worst_point_value:e}"
    );
}

// ---------------------------------------------------------------------------
// Gates 6 and 7 — symmetry (asserted, never imposed) and non-vacuity
// ---------------------------------------------------------------------------

#[test]
fn gate6_symmetries_and_gate7_non_vacuity() {
    let (molecule, shells) = water_basis();
    let nucleus = molecule.atoms()[0].position;

    let attraction = nuclear_attraction_matrix(&shells, nucleus).expect("attraction");
    let field = nuclear_field_matrices(&shells, nucleus).expect("field");
    let gradient = field_gradient_matrices(&shells, nucleus).expect("field gradient");
    let spin_dipole = spin_dipole_matrices(&shells, nucleus).expect("spin dipole");
    let pso = pso_matrices(&shells, nucleus).expect("pso");
    let DsoMatrices {
        ket_referenced,
        hermitized,
    } = dso_matrices(&shells, nucleus).expect("dso");

    // --- gate 7: non-vacuity, every operator.
    let mut smallest: f64 = f64::INFINITY;
    let mut smallest_label = String::new();
    let mut record = |label: &str, value: f64| {
        if value < smallest {
            smallest = value;
            smallest_label = label.to_string();
        }
    };
    record("1/r_N", max_abs(&attraction));
    for axis in 0..3 {
        record("field", max_abs(&field[axis]));
        record("PSO", max_abs(&pso[axis]));
    }
    for alpha in 0..3 {
        for beta in 0..3 {
            record("field gradient", max_abs(&gradient[alpha][beta]));
            record("spin dipole", max_abs(&spin_dipole[alpha][beta]));
            record("DSO (Hermitized)", max_abs(&hermitized[alpha][beta]));
            record(
                "DSO (ket-referenced)",
                max_abs(&ket_referenced[alpha][beta]),
            );
        }
    }
    assert!(
        smallest > 1.0e-6,
        "non-vacuity: the smallest largest-element over all operator components is \
         {smallest:e} ({smallest_label}); tolerance 1e-6"
    );

    // --- gate 6: Hermiticity and antisymmetry, MEASURED, never imposed.
    let mut worst_hermitian: f64 = 0.0;
    let mut hermitian_scale: f64 = 0.0;
    let mut check_hermitian = |matrix: &Matrix| {
        worst_hermitian = worst_hermitian.max(hermiticity_defect(matrix));
        hermitian_scale = hermitian_scale.max(max_abs(matrix));
    };
    check_hermitian(&attraction);
    for axis in 0..3 {
        check_hermitian(&field[axis]);
    }
    for alpha in 0..3 {
        for beta in 0..3 {
            check_hermitian(&gradient[alpha][beta]);
            check_hermitian(&spin_dipole[alpha][beta]);
            check_hermitian(&hermitized[alpha][beta]);
        }
    }
    assert!(
        worst_hermitian <= 1.0e-12 * hermitian_scale.max(1.0),
        "Hermiticity of the symmetric operators: worst defect {worst_hermitian:e} \
         (tolerance 1e-12 x {hermitian_scale:e})"
    );

    let mut worst_antisymmetry: f64 = 0.0;
    let mut pso_scale: f64 = 0.0;
    for axis in 0..3 {
        worst_antisymmetry = worst_antisymmetry.max(antisymmetry_defect(&pso[axis]));
        pso_scale = pso_scale.max(max_abs(&pso[axis]));
    }
    assert!(
        worst_antisymmetry <= 1.0e-12 * pso_scale.max(1.0),
        "PSO antisymmetry (asserted on the raw assembly, never imposed): worst defect \
         {worst_antisymmetry:e} (tolerance 1e-12 x {pso_scale:e})"
    );

    // The ket-referenced DSO must be MEASURABLY asymmetric, else Hermitizing
    // it would be a no-op and the convention note would be untested.
    let mut raw_asymmetry: f64 = 0.0;
    let mut dso_scale: f64 = 0.0;
    for alpha in 0..3 {
        for beta in 0..3 {
            raw_asymmetry = raw_asymmetry.max(hermiticity_defect(&ket_referenced[alpha][beta]));
            dso_scale = dso_scale.max(max_abs(&ket_referenced[alpha][beta]));
        }
    }
    assert!(
        raw_asymmetry > 1.0e-4,
        "the ket-referenced DSO must be visibly asymmetric or the Hermitization gate is \
         vacuous: {raw_asymmetry:e} against |DSO|max = {dso_scale:e}"
    );

    println!(
        "gate6/7: non-vacuity floor {smallest:e} ({smallest_label}); Hermiticity defect \
         {worst_hermitian:e} (scale {hermitian_scale:e}); PSO antisymmetry defect \
         {worst_antisymmetry:e} (scale {pso_scale:e}); raw DSO asymmetry {raw_asymmetry:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate 2 — McMurchie–Davidson vs Becke-grid quadrature
// ---------------------------------------------------------------------------

/// Every operator of the family against a Becke-partitioned atom-centred
/// quadrature of the same operator over the SAME AO point values.
///
/// Grid: Gauss–Chebyshev (2nd kind) radial nodes on Becke's
/// `r = r_m(1+x)/(1−x)` transform per atom (`r_m` = Bragg–Slater, halved
/// except for hydrogen) × an angular rule, with Becke's three-iteration
/// fuzzy-cell partition of unity. The convergence sequence is REPORTED: the
/// crate's Lebedev table stops at 302 points (degree 29) and floors the
/// angular error of the `1/r³` operators near 1e-5, so the gate is asserted on
/// a 256-radial × Gauss–Legendre 48×96 product rule (3 × 1 179 648 = 3 538 944
/// points), with the coarser grids printed to show the approach.
///
/// The probe nucleus must be a GRID CENTRE. The `1/r_N³` operators are
/// integrable on this grid only because the atom-centred radial nodes cluster
/// at the singularity and the angular rule annihilates the singular
/// `ℓ = 1, 2` harmonics at every radius; at an arbitrary point the quadrature
/// does not converge at all (measured on the `l = 4/3` fixture: off by 2.7
/// against an operator whose largest element is 0.27).
///
/// Note which operator quadrature can see: the field GRADIENT carries a
/// `−(4π/3)δ_αβ δ(r_N)` distribution that no quadrature reproduces, so the
/// comparison is against the TRACELESS spin-dipole operator (the field
/// gradient plus the contact term), which is exactly the smooth
/// `(3r_αr_β − r²δ_αβ)/r⁵`. The field gradient itself is gated by the Laplace
/// identity (gate 4) instead.
/// Worst absolute deviation per operator family, plus the overall worst and
/// where it sits.
struct QuadratureDeviation {
    attraction: f64,
    field: f64,
    spin_dipole: f64,
    pso: f64,
    dso: f64,
    worst: f64,
    worst_label: String,
}

fn compare_to_quadrature(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
    numeric: &QuadratureOperators,
) -> QuadratureDeviation {
    let analytic_attraction = nuclear_attraction_matrix(shells, nucleus).expect("attraction");
    let analytic_field = nuclear_field_matrices(shells, nucleus).expect("field");
    let analytic_sd = spin_dipole_matrices(shells, nucleus).expect("spin dipole");
    let analytic_pso = pso_matrices(shells, nucleus).expect("pso");
    let analytic_dso = dso_matrices(shells, nucleus).expect("dso");

    let mut worst: f64 = 0.0;
    let mut worst_label = String::new();
    let mut compare = |label: &str, analytic: &Matrix, quadrature: &Matrix| {
        let difference = max_abs_difference(analytic, quadrature);
        if difference > worst {
            worst = difference;
            worst_label = format!("{label} (|analytic|max = {:e})", max_abs(analytic));
        }
        difference
    };

    let attraction = compare("1/r_N", &analytic_attraction, &numeric.attraction);
    let mut field: f64 = 0.0;
    let mut spin_dipole: f64 = 0.0;
    let mut pso: f64 = 0.0;
    let mut dso: f64 = 0.0;
    for alpha in 0..3 {
        field = field.max(compare(
            "field",
            &analytic_field[alpha],
            &numeric.field[alpha],
        ));
        pso = pso.max(compare("PSO", &analytic_pso[alpha], &numeric.pso[alpha]));
        for beta in 0..3 {
            spin_dipole = spin_dipole.max(compare(
                "spin dipole",
                &analytic_sd[alpha][beta],
                &numeric.spin_dipole[alpha][beta],
            ));
            dso = dso.max(compare(
                "DSO (ket-referenced)",
                &analytic_dso.ket_referenced[alpha][beta],
                &numeric.dso[alpha][beta],
            ));
        }
    }
    QuadratureDeviation {
        attraction,
        field,
        spin_dipole,
        pso,
        dso,
        worst,
        worst_label,
    }
}

#[test]
fn gate2_md_matches_becke_quadrature() {
    let (molecule, shells) = water_basis();
    let nucleus = molecule.atoms()[0].position;

    // Grid convergence is REPORTED, not assumed: the crate's Lebedev table
    // tops out at 302 points (degree 29) and floors the angular error near
    // 1e-5, so the converged reference is the Gauss–Legendre × trapezoid
    // product rule. The sequence below shows both directions converging.
    let sequence: [(usize, AngularGrid); 4] = [
        (96, AngularGrid::lebedev(230)),
        (RADIAL_POINTS, AngularGrid::lebedev(LEBEDEV_POINTS)),
        (RADIAL_POINTS, AngularGrid::gauss_product(32, 64)),
        (256, AngularGrid::gauss_product(48, 96)),
    ];
    let mut final_deviation: Option<QuadratureDeviation> = None;
    for (radial, angular) in &sequence {
        let numeric = quadrature_operators(&molecule, &shells, nucleus, *radial, angular);
        let deviation = compare_to_quadrature(&shells, nucleus, &numeric);
        println!(
            "gate2 grid {radial} radial x {} ({} points/atom, {} total): 1/r_N {:e}, field \
             {:e}, spin dipole {:e}, PSO {:e}, DSO {:e}",
            angular.label,
            radial * angular.len(),
            molecule.len() * radial * angular.len(),
            deviation.attraction,
            deviation.field,
            deviation.spin_dipole,
            deviation.pso,
            deviation.dso
        );
        final_deviation = Some(deviation);
    }
    let deviation = final_deviation.expect("at least one grid");
    assert!(
        deviation.worst <= 1.0e-8,
        "MD vs Becke-grid quadrature (256 radial x Gauss-Legendre 48x96, 3 atoms = \
         {} points): worst absolute deviation {:e} in {} (tolerance 1e-8)",
        molecule.len() * 256 * 48 * 96,
        deviation.worst,
        deviation.worst_label
    );
}

// ---------------------------------------------------------------------------
// The crate's UPPER l — the water fixture's q-vSZP basis never reaches it
// ---------------------------------------------------------------------------

/// A synthetic two-shell fixture at the crate's upper angular momentum
/// (`l = 4` and `l = 3`, contracted), and the two-atom molecule whose Becke
/// grid integrates it.
fn high_angular_fixture() -> (Molecule, Vec<CoulombShell>) {
    let center_a = [0.0, 0.0, 0.0];
    let center_b = [0.8, -0.5, 1.2];
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: center_a,
            },
            Atom {
                atomic_number: 8,
                position: center_b,
            },
        ],
        0,
    )
    .expect("two-centre fixture");
    let shells = vec![
        CoulombShell {
            angular_momentum: 4,
            center: center_a,
            exponents: vec![1.2, 0.4],
            coefficients: vec![0.6, 0.5],
            ao_offset: 0,
        },
        CoulombShell {
            angular_momentum: 3,
            center: center_b,
            exponents: vec![0.9, 0.3],
            coefficients: vec![0.7, 0.4],
            ao_offset: 9,
        },
    ];
    (molecule, shells)
}

/// Every structural identity of the family, re-asserted at `l = 4 × l = 3`
/// (Hermite orders `t+u+v` up to 9 with two more from the index shifts — the
/// top of the `L ≤ 11` range design §8.3 specifies), plus a quadrature
/// cross-check on a moderate grid.
#[test]
fn upper_angular_momentum_path() {
    let (molecule, shells) = high_angular_fixture();
    // The ANALYTIC identities are probed at a nucleus on neither shell centre
    // (the hardest case for the Hermite chain: `R_PC` has all three components
    // non-zero and no `E` coefficient drops out).
    let nucleus = [0.25, -0.15, 0.35];

    // Translation invariance, analytic.
    let derivatives =
        nuclear_attraction_center_derivatives(&shells, nucleus).expect("centre derivatives");
    let mut translation: f64 = 0.0;
    let mut derivative_scale: f64 = 0.0;
    for axis in 0..3 {
        derivative_scale = derivative_scale
            .max(max_abs(&derivatives.bra[axis]))
            .max(max_abs(&derivatives.ket[axis]))
            .max(max_abs(&derivatives.nucleus[axis]));
        for row in 0..derivatives.bra[axis].nrows() {
            for column in 0..derivatives.bra[axis].ncols() {
                translation = translation.max(
                    (derivatives.bra[axis][(row, column)]
                        + derivatives.ket[axis][(row, column)]
                        + derivatives.nucleus[axis][(row, column)])
                        .abs(),
                );
            }
        }
    }
    assert!(
        translation <= 1.0e-12 * derivative_scale.max(1.0),
        "l = 4/3 translation invariance: worst residual {translation:e} (tolerance 1e-12 x \
         {derivative_scale:e})"
    );

    // Laplace identity, which pins the SD sign at this l too.
    let gradient = field_gradient_matrices(&shells, nucleus).expect("field gradient");
    let delta = delta_function_matrix(&shells, nucleus).expect("point values");
    let nao = delta.nrows();
    let mut trace = Matrix::zeros(nao, nao);
    for axis in 0..3 {
        trace.add_assign(&gradient[axis][axis]).expect("trace");
    }
    let reference = delta.scaled(-4.0 * std::f64::consts::PI);
    let laplace = max_abs_difference(&trace, &reference) / max_abs(&reference).max(1.0e-300);
    assert!(
        max_abs(&reference) > 1.0e-6,
        "l = 4/3 Laplace gate is vacuous: |-4 pi chi chi|max = {:e}",
        max_abs(&reference)
    );
    assert!(
        laplace <= 1.0e-10,
        "l = 4/3 Laplace identity: worst relative deviation {laplace:e} (tolerance 1e-10)"
    );

    // Symmetries, measured on the raw assemblies.
    let pso = pso_matrices(&shells, nucleus).expect("pso");
    let spin_dipole = spin_dipole_matrices(&shells, nucleus).expect("spin dipole");
    let mut antisymmetry: f64 = 0.0;
    let mut pso_scale: f64 = 0.0;
    for axis in 0..3 {
        antisymmetry = antisymmetry.max(antisymmetry_defect(&pso[axis]));
        pso_scale = pso_scale.max(max_abs(&pso[axis]));
    }
    assert!(
        antisymmetry <= 1.0e-12 * pso_scale.max(1.0),
        "l = 4/3 PSO antisymmetry: worst defect {antisymmetry:e} (tolerance 1e-12 x \
         {pso_scale:e})"
    );

    // Quadrature cross-check on a moderate grid. The probe nucleus must sit on
    // a GRID CENTRE: the `1/r_N³` operators are integrable only because the
    // atom-centred radial grid clusters there and the angular rule annihilates
    // the singular `ℓ = 1, 2` harmonics at every radius. At an arbitrary point
    // the quadrature simply does not converge (measured: off by 2.7 against an
    // operator whose largest element is 0.27).
    let grid_nucleus = molecule.atoms()[1].position;
    let numeric = quadrature_operators(
        &molecule,
        &shells,
        grid_nucleus,
        160,
        &AngularGrid::gauss_product(40, 80),
    );
    let deviation = compare_to_quadrature(&shells, grid_nucleus, &numeric);
    assert!(
        deviation.worst <= 1.0e-8,
        "l = 4/3 MD vs quadrature (160 radial x Gauss-Legendre 40x80): worst absolute \
         deviation {:e} in {} (tolerance 1e-8)",
        deviation.worst,
        deviation.worst_label
    );
    let sd_scale = spin_dipole
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, m| acc.max(max_abs(m)));
    println!(
        "upper-l (4x3) path: translation {translation:e}, Laplace {laplace:e}, PSO \
         antisymmetry {antisymmetry:e}, quadrature 1/r_N {:e} / field {:e} / spin dipole \
         {:e} / PSO {:e} / DSO {:e} (|SD|max = {sd_scale:e})",
        deviation.attraction, deviation.field, deviation.spin_dipole, deviation.pso, deviation.dso
    );
}

// ---------------------------------------------------------------------------
// Gate 8 — the hyperfine dipolar tensor wired on the SD integrals
// ---------------------------------------------------------------------------

fn rotation_z(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn rotation_y(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn multiply(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

fn rotate_vector(rotation: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i] += rotation[i][j] * v[j];
        }
    }
    out
}

/// `A_dip` from the SD integrals contracted with the spin density: traceless,
/// symmetric, rotationally covariant, and cross-checked against quadrature.
#[test]
fn gate8_dipolar_hyperfine_tensor() {
    let calculator = calculator();
    let options = scf_options();
    let molecule = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
        .expect("H2O+ doublet");
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("H2O+ SCF");
    let tensors = dipolar_hyperfine_tensors(
        calculator.parameters(),
        &molecule,
        &options,
        &state.electronic_state,
    )
    .expect("A_dip");
    assert_eq!(tensors.len(), molecule.len());

    // (a) traceless and symmetric, MEASURED on the raw assembly.
    let mut worst_trace: f64 = 0.0;
    let mut worst_symmetry: f64 = 0.0;
    let mut smallest_norm = f64::INFINITY;
    for entry in &tensors {
        let t = entry.spin_dipole_tensor;
        let norm = t
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        smallest_norm = smallest_norm.min(norm);
        let trace = (t[0][0] + t[1][1] + t[2][2]).abs();
        worst_trace = worst_trace.max(trace / norm.max(1.0e-300));
        for a in 0..3 {
            for b in 0..3 {
                worst_symmetry = worst_symmetry.max((t[a][b] - t[b][a]).abs() / norm.max(1.0e-300));
            }
        }
        // The LABEL and the g-FACTOR, not `is_some() == is_some()`. That form
        // was `f(z).is_some() == f(z).is_some()` — the reported field is
        // filled from this very call (`magnetic::hyperfine`, `let isotope =
        // default_isotope(atom.atomic_number)`), so it held for any map, and
        // on this fixture both sides were `true` anyway because H and O are
        // both tabulated (a review). Comparing the isotope
        // ITSELF catches the failure that matters: the wrong nucleus, hence
        // the wrong g_N and a hyperfine coupling off by that ratio.
        let expected = default_isotope(entry.atomic_number);
        match (&entry.isotope, &expected) {
            (Some(reported), Some(want)) => {
                assert_eq!(
                    reported.label, want.label,
                    "atom Z = {} reports isotope {} where the shared table says {}",
                    entry.atomic_number, reported.label, want.label
                );
                assert_eq!(
                    reported.g_factor.to_bits(),
                    want.g_factor.to_bits(),
                    "atom Z = {} reports g_N = {} where the shared table says {}",
                    entry.atomic_number,
                    reported.g_factor,
                    want.g_factor
                );
            }
            (None, None) => {}
            _ => panic!(
                "atom Z = {} disagrees with the shared isotope table about whether a \
                 magnetic isotope exists (reported {:?}, table {:?})",
                entry.atomic_number,
                entry.isotope.map(|i| i.label),
                expected.map(|i| i.label)
            ),
        }
    }
    assert!(
        smallest_norm > 1.0e-6,
        "A_dip gate is vacuous: the smallest spin-dipole tensor norm is {smallest_norm:e}"
    );
    assert!(
        worst_trace <= 1.0e-12,
        "A_dip tracelessness: worst |Tr T|/|T|max = {worst_trace:e} (tolerance 1e-12)"
    );
    assert!(
        worst_symmetry <= 1.0e-12,
        "A_dip symmetry: worst |T - T^T|/|T|max = {worst_symmetry:e} (tolerance 1e-12)"
    );

    // (b) rotational covariance: rotate the molecule, and the tensor must be
    //     R T R^T.
    let rotation = multiply(rotation_z(0.7), rotation_y(-0.4));
    let rotated_atoms: Vec<Atom> = molecule
        .atoms()
        .iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: rotate_vector(rotation, atom.position),
        })
        .collect();
    let rotated = Molecule::with_charge_and_multiplicity(rotated_atoms, 1, 2).expect("rotated");
    let rotated_state = calculator
        .generate_scf_state(&rotated, options.clone())
        .expect("rotated SCF");
    let rotated_tensors = dipolar_hyperfine_tensors(
        calculator.parameters(),
        &rotated,
        &options,
        &rotated_state.electronic_state,
    )
    .expect("rotated A_dip");

    let mut worst_covariance: f64 = 0.0;
    for (original, image) in tensors.iter().zip(rotated_tensors.iter()) {
        let t = original.spin_dipole_tensor;
        let mut expected = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        expected[i][j] += rotation[i][k] * t[k][l] * rotation[j][l];
                    }
                }
            }
        }
        let norm = expected
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        for i in 0..3 {
            for j in 0..3 {
                worst_covariance = worst_covariance
                    .max((expected[i][j] - image.spin_dipole_tensor[i][j]).abs() / norm);
            }
        }
    }
    assert!(
        worst_covariance <= 1.0e-9,
        "A_dip rotational covariance (R T R^T vs a rotated-geometry SCF): worst relative \
         deviation {worst_covariance:e} (tolerance 1e-9; the floor would be the SCF's own \
         orientation-dependent convergence noise, and it is measured at machine precision, \
         so the whole chain -- AO rotation, density, SD integrals -- is covariant)"
    );

    // (c) quadrature cross-check of the contracted tensor.
    let shells =
        production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
    let alpha = state
        .electronic_state
        .alpha_density
        .as_ref()
        .expect("alpha density");
    let beta = state
        .electronic_state
        .beta_density
        .as_ref()
        .expect("beta density");
    let mut delta = alpha.clone();
    for i in 0..delta.nrows() {
        for j in 0..delta.ncols() {
            delta[(i, j)] -= beta[(i, j)];
        }
    }
    let nucleus = molecule.atoms()[0].position;
    let numeric = quadrature_operators(
        &molecule,
        &shells,
        nucleus,
        256,
        &AngularGrid::gauss_product(48, 96),
    );
    let mut worst_quadrature: f64 = 0.0;
    let mut tensor_scale: f64 = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let quadrature = delta
                .trace_product(&numeric.spin_dipole[a][b])
                .expect("contraction");
            let analytic = tensors[0].spin_dipole_tensor[a][b];
            tensor_scale = tensor_scale.max(analytic.abs());
            worst_quadrature = worst_quadrature.max((analytic - quadrature).abs());
        }
    }
    assert!(
        worst_quadrature <= 1.0e-8,
        "A_dip vs Becke-grid quadrature of the same operator: worst absolute deviation \
         {worst_quadrature:e} (tolerance 1e-8; |T|max = {tensor_scale:e})"
    );

    let a_dip = tensors[0].a_dip_mhz.expect("O has a tabulated isotope");
    println!(
        "gate8 A_dip: tracelessness {worst_trace:e}, symmetry {worst_symmetry:e}, rotational \
         covariance {worst_covariance:e}, quadrature {worst_quadrature:e}; A_dip(17O) diag = \
         [{:+.4}, {:+.4}, {:+.4}] MHz",
        a_dip[0][0], a_dip[1][1], a_dip[2][2]
    );
}
