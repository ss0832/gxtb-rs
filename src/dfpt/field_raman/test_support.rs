// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Test support for the periodic Raman gates (theory §30.6, §30.8, §30.10):
//! the fixtures, the crossing- and tie-free step windows, the displacement
//! difference of the grid `α^cell`, and the EXACT grid residue (30.13)
//! `Δ = 2 s_F f Im Σ_k w_k [∂_a Tr(U^{(u)ᴴ}U^b) + ∂_b Tr(U^{(u)ᴴ}U^a)]` built
//! from the displacement responses — the object production never forms.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule, dot};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{self, Density};

use super::super::dk_sternheimer::{BlochImages, KDerivative, mo_project};
use super::super::field::{FieldStack, amplitude_from_operator};
use super::super::field_beta::{
    FirstOrderFamilies, KContext, amplitude_blocks, cadj, trace_product,
};
use super::{max_abs_raman, periodic_raman_tensor};

pub(crate) type CMat = Mat<c64>;

pub(crate) fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Rock salt with Cl moved off its inversion centre (the `field_beta`
/// fixture): the ideal cell's Raman tensor vanishes by symmetry.
pub(crate) fn distorted_nacl() -> Molecule {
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

/// A POLAR LiH chain along `x` with vacuum in `y`/`z` (the `field` Born
/// fixture), a small transverse offset so no Cartesian component is a
/// symmetry zero.
pub(crate) fn lithium_hydride_chain() -> Molecule {
    let a = 8.0_f64;
    let vacuum = 16.0_f64;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.21, -0.13],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

pub(crate) fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

pub(crate) fn tight_solver() -> ResponseSolverConfig {
    ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..ResponseSolverConfig::default()
    }
}

/// The converged BvK supercell state of `primitive` replicated
/// `replication` times, and the supercell molecule.
pub(crate) fn state(
    primitive: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
) -> (GeneratedScfState, Molecule) {
    let supercell =
        crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
    let generated = calculator()
        .generate_scf_state(&supercell.molecule, options.clone())
        .expect("supercell SCF");
    (generated, supercell.molecule)
}

/// `primitive` with atom `atom` moved by `step` along `axis` — built into a
/// supercell, EVERY image moves (the `q = 0` displacement).
pub(crate) fn displaced(primitive: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
    let mut atoms = primitive.atoms().to_vec();
    atoms[atom].position[axis] += step;
    let mut out = Molecule::with_charge_and_multiplicity(
        atoms,
        primitive.total_charge(),
        primitive.spin_multiplicity(),
    )
    .expect("displaced molecule");
    out.set_cell(primitive.cell().cloned());
    out
}

/// The widest step (bohr) that keeps every image pair of the moving
/// sublattice off every hard periodic cutoff (theory §30.6).
pub(crate) fn crossing_margin(primitive: &Molecule, replication: [usize; 3], atom: usize) -> f64 {
    let supercell =
        crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
    let cells: usize = replication.iter().product();
    let moving: Vec<usize> = (0..cells)
        .map(|cell| cell * supercell.primitive_atoms + atom)
        .collect();
    crate::periodic::neighbors::hard_cutoff_crossing_margin(&supercell.molecule, &moving)
}

/// The widest step (bohr) inside which no minimum-image winner of an
/// INTER-atomic AO pair involving `atom` changes (theory §30.6): half the
/// gap between the best and the second-best physical separation over the
/// images of each cell block, searched exactly as
/// [`BlochImages::minimum_image`] searches them. An exact tie (split by the
/// production map) gives zero: a displacement breaks it.
pub(crate) fn tie_margin(primitive: &Molecule, replication: [usize; 3], atom: usize) -> f64 {
    let cell = primitive.cell().expect("a cell");
    let vectors = *cell.vectors();
    let positions: Vec<[f64; 3]> = primitive.atoms().iter().map(|a| a.position).collect();
    let cells: usize = replication.iter().product();
    const WINDOW: i64 = 2;
    let mut margin = f64::INFINITY;
    for cell_index in 0..cells {
        let n3 = (cell_index % replication[2]) as i64;
        let n2 = ((cell_index / replication[2]) % replication[1]) as i64;
        let n1 = (cell_index / (replication[1] * replication[2])) as i64;
        for (i, pi) in positions.iter().enumerate() {
            for (j, pj) in positions.iter().enumerate() {
                if (i == atom) == (j == atom) {
                    continue;
                }
                let mut distances = Vec::new();
                for m1 in -WINDOW..=WINDOW {
                    for m2 in -WINDOW..=WINDOW {
                        for m3 in -WINDOW..=WINDOW {
                            let key = [
                                n1 + m1 * replication[0] as i64,
                                n2 + m2 * replication[1] as i64,
                                n3 + m3 * replication[2] as i64,
                            ];
                            let mut separation = [0.0f64; 3];
                            for axis in 0..3 {
                                let mut t = 0.0;
                                for (component, row) in vectors.iter().enumerate() {
                                    t += key[component] as f64 * row[axis];
                                }
                                separation[axis] = t + pj[axis] - pi[axis];
                            }
                            distances.push(dot(separation, separation).sqrt());
                        }
                    }
                }
                distances.sort_by(|a, b| a.total_cmp(b));
                margin = margin.min(0.5 * (distances[1] - distances[0]));
            }
        }
    }
    margin
}

/// The largest displacement step (bohr) of the `α^cell` Richardson ladders.
///
/// Measured, not chosen: on distorted NaCl `[2,2,2]` the Na `z` ladder from
/// `h = 1.54e-2` gave a Richardson ratio of 5.26 (`(0,0)` component, coarse
/// difference −2.78e-4, fine −5.29e-5), i.e. an `h⁴` term at 38 % of the
/// `h²` term — the ladder was outside its asymptotic range while the Cl `x`
/// ladder from the same cap sat at 4.03–4.11. At `6e-3` the `h⁴` share
/// scales down by `(6e-3/1.54e-2)² ≈ 0.15`, putting the ratio near 4.2,
/// while the smallest step (`1.5e-3`) keeps the SCF-limited noise of
/// `α^cell` (~1e-9) a few per cent of the resolved differences.
pub(crate) const FD_STEP_CAP: f64 = 6.0e-3;

/// The smallest admissible largest step (bohr): below it the crossing- and
/// tie-free window is too narrow for a resolvable ladder.
pub(crate) const FD_STEP_FLOOR: f64 = 1.5e-3;

/// Central-difference steps `[h, h/2, h/4]` with `h = min(0.9 × window, cap)`,
/// or `None` when the window is below `floor`.
pub(crate) fn steps(window: f64, cap: f64, floor: f64) -> Option<[f64; 3]> {
    let largest = (0.9 * window).min(cap);
    (largest >= floor).then_some([largest, 0.5 * largest, 0.25 * largest])
}

/// The Richardson-arbitrated central difference of a 3×3 tensor function:
/// returns `(extrapolated, worst ratio miss)` where the ratio
/// `|d(h) − d(h/2)| / |d(h/2) − d(h/4)|` is asserted in [3.5, 4.5] for every
/// component whose difference is resolvable above `noise`.
pub(crate) fn richardson3x3(
    steps: [f64; 3],
    mut f: impl FnMut(f64) -> [[f64; 3]; 3],
    noise: f64,
    label: &str,
) -> [[f64; 3]; 3] {
    let central: Vec<[[f64; 3]; 3]> = steps
        .iter()
        .map(|&h| {
            let plus = f(h);
            let minus = f(-h);
            let mut out = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b] = (plus[a][b] - minus[a][b]) / (2.0 * h);
                }
            }
            out
        })
        .collect();
    let mut out = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let coarse = central[0][a][b] - central[1][a][b];
            let fine = central[1][a][b] - central[2][a][b];
            if fine.abs() > noise {
                let ratio = coarse / fine;
                eprintln!("[{label}] ({a},{b}) Richardson ratio {ratio:.4}");
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{label} ({a},{b}): Richardson ratio {ratio:.3} outside [3.5, 4.5] (coarse \
                     {coarse:.3e}, fine {fine:.3e})"
                );
            }
            out[a][b] = (4.0 * central[2][a][b] - central[1][a][b]) / 3.0;
        }
    }
    out
}

/// A displacement leg on the minimum-image family: the solved amplitude per
/// grid `k` and the real-space families its non-self-consistent interpolant
/// is built from (theory §30.6: `F^{(u)}(T) + K[P^{(u)}](T)` and `S^{(u)}(T)`).
pub(crate) struct DisplacementLeg {
    pub(crate) solved: Vec<CMat>,
    pub(crate) fock: Vec<Matrix>,
    pub(crate) overlap: Vec<Matrix>,
}

/// The non-self-consistent displacement amplitude at any `k`:
/// `U_mi = −[Cᴴ(F^{(u)} + K^{(u)})C − (CᴴS^{(u)}C) ε_i]_mi / (ε_m − ε_i)`.
pub(crate) fn displacement_interpolant(
    images: &BlochImages,
    derivative: &KDerivative,
    occupied: usize,
    leg: &DisplacementLeg,
) -> CMat {
    let k = derivative.k_cartesian;
    let c = &derivative.coefficients;
    let f = mo_project(
        c,
        &bloch_matrix(&leg.fock, &images.translations, k).expect("F^(u)(k)"),
    )
    .expect("MO F^(u)");
    let s = mo_project(
        c,
        &bloch_matrix(&leg.overlap, &images.translations, k).expect("S^(u)(k)"),
    )
    .expect("MO S^(u)");
    let bands = derivative.bands();
    let eps = &derivative.energies;
    let mut out = CMat::zeros(bands - occupied, occupied);
    for m in occupied..bands {
        for i in 0..occupied {
            let numerator = f[(m, i)] - s[(m, i)] * eps[i];
            out[(m - occupied, i)] = -numerator / c64::new(eps[m] - eps[i], 0.0);
        }
    }
    out
}

/// The closed-shell displacement response of one primitive coordinate on the
/// field stack (the Born-charge solve of [`super::super::field`], written
/// again here because it is test-only there too), with the minimum-image
/// families of its interpolant.
pub(in crate::dfpt) fn displacement_leg_closed(
    stack: &FieldStack,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    fock_cells: &[Matrix],
    overlap_cells: &[Matrix],
) -> DisplacementLeg {
    let weight = stack.weight();
    let occupied = stack.occupied;
    let mut fock_mo = Vec::new();
    let mut overlap_mo = Vec::new();
    let mut metric_density = Vec::new();
    for (index, derivative) in stack.derivatives.iter().enumerate() {
        let k = stack.kpoints_cartesian[index];
        let c = &derivative.coefficients;
        let f = mo_project(
            c,
            &bloch_matrix(fock_cells, &stack.cell_translations, k).expect("F"),
        )
        .expect("MO F");
        let s = mo_project(
            c,
            &bloch_matrix(overlap_cells, &stack.cell_translations, k).expect("S"),
        )
        .expect("MO S");
        // P^{S,u}(k) = w_k C_o(−2 𝔰_oo)C_oᴴ.
        let nao = c.nrows();
        let mut block = CMat::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..nao {
                let mut acc = c64::new(0.0, 0.0);
                for m in 0..occupied {
                    for n in 0..occupied {
                        acc += c[(mu, m)] * s[(m, n)] * c[(nu, n)].conj();
                    }
                }
                block[(mu, nu)] = acc * (-2.0 * weight);
            }
        }
        metric_density.push(block);
        fock_mo.push(f);
        overlap_mo.push(s);
    }
    let mut probe = 0.0f64;
    let kernel_image = stack
        .apply_kernel(
            generated,
            options,
            &Density::k_stacked(metric_density.clone()),
            &mut probe,
            "test: the metric density response",
        )
        .expect("metric kernel");
    let kernel_blocks = kernel_image.k_blocks(0).expect("k blocks").to_vec();
    let mut rhs_per_k = Vec::new();
    for (index, derivative) in stack.derivatives.iter().enumerate() {
        let k_mo = mo_project(&derivative.coefficients, &kernel_blocks[index]).expect("MO K");
        let bands = derivative.bands();
        let mut block = CMat::zeros(bands, bands);
        for m in 0..bands {
            for n in 0..bands {
                block[(m, n)] = fock_mo[index][(m, n)] + k_mo[(m, n)]
                    - overlap_mo[index][(m, n)] * derivative.energies[n];
            }
        }
        rhs_per_k.push(block);
    }
    let rhs = amplitude_from_operator(&stack.system, &rhs_per_k, -1.0).expect("rhs");
    let solution = {
        let probe = &mut probe;
        let mut kernel = |density: &Density<c64>| {
            stack.apply_kernel(
                generated,
                options,
                density,
                probe,
                "test: displacement solve",
            )
        };
        solver::solve(&stack.system, &mut kernel, &rhs, "test u", config).expect("solve")
    };
    assert!(
        solution.converged,
        "the test displacement solve did not converge"
    );
    // K[P^{(u)}] with the FULL first-order density (metric + solved) as a
    // real-space family on the working layout.
    let solved = solver::delta_density(&stack.system, &solution.amplitudes).expect("δP");
    let solved_blocks = solved.k_blocks(0).expect("k blocks");
    let total: Vec<CMat> = metric_density
        .iter()
        .zip(solved_blocks.iter())
        .map(|(metric, solved)| {
            let mut out = metric.clone();
            for i in 0..out.nrows() {
                for j in 0..out.ncols() {
                    out[(i, j)] += solved[(i, j)];
                }
            }
            out
        })
        .collect();
    let (_, image_blocks) = stack
        .apply_kernel_with_images(
            generated,
            options,
            &Density::k_stacked(total),
            &mut probe,
            "test: the full displacement density",
        )
        .expect("K^(u) images");
    let fock_family: Vec<Matrix> = fock_cells
        .iter()
        .zip(image_blocks.iter())
        .map(|(f, k)| {
            let mut out = f.clone();
            out.add_assign(k).expect("F + K");
            out
        })
        .collect();
    DisplacementLeg {
        solved: amplitude_blocks(&solution.amplitudes).expect("U^(u)"),
        fock: stack
            .images
            .relabel(&fock_family)
            .expect("F^(u) + K^(u) images"),
        overlap: stack.images.relabel(overlap_cells).expect("S^(u) images"),
    }
}

/// One channel's contribution to the exact grid residue (30.13),
/// `2 s_F f Im Σ_k w_k [∂_a G^{(u)b} + ∂_b G^{(u)a}]` for every `(a, b)`, with
/// `∂_a G` a Richardson-arbitrated central difference in `k` of the
/// FRAME-INVARIANT `G = Tr[U^{(u)ᴴ} U^b]` from the two interpolants (the
/// §23.6 gate-1 device; eigenvector phases at `k ± h` are arbitrary and `G`
/// does not see them). Returns the residue and the interpolant defect of
/// `U^{(u)}` on the grid (the interpolant must reproduce the solve there).
#[allow(clippy::too_many_arguments)]
pub(in crate::dfpt) fn grid_residue_channel(
    images: &BlochImages,
    derivatives: &[KDerivative],
    occupied: usize,
    families: &FirstOrderFamilies,
    sign: f64,
    weight: f64,
    occupancy: f64,
    leg: &DisplacementLeg,
) -> ([[f64; 3]; 3], f64) {
    let mut defect = 0.0f64;
    let mut scale = 0.0f64;
    let mut gsum = [[c64::new(0.0, 0.0); 3]; 3]; // Σ_k w ∂_a G^{b}, [a][b]
    for (index, derivative) in derivatives.iter().enumerate() {
        let on_grid = displacement_interpolant(images, derivative, occupied, leg);
        for r in 0..on_grid.nrows() {
            for c in 0..on_grid.ncols() {
                let d = on_grid[(r, c)] - leg.solved[index][(r, c)];
                defect = defect.max((d.re * d.re + d.im * d.im).sqrt());
                let z = leg.solved[index][(r, c)];
                scale = scale.max((z.re * z.re + z.im * z.im).sqrt());
            }
        }
        let g_at = |a: usize, h: f64| -> [c64; 3] {
            let mut delta = [0.0f64; 3];
            delta[a] = h;
            let step = images.fractional_step(delta);
            let mut k = derivative.k_fractional;
            for axis in 0..3 {
                k[axis] += step[axis];
            }
            let shifted = KDerivative::at(images, k).expect("d/dk at k+h");
            let u = displacement_interpolant(images, &shifted, occupied, leg);
            let context =
                KContext::build(images, &shifted, occupied, families, sign).expect("context");
            let uh = cadj(&u);
            std::array::from_fn(|b| {
                let ub = context.interpolated_amplitude(b).expect("U^b(k+h)");
                trace_product(&uh, &ub)
            })
        };
        for a in 0..3 {
            let h = 2.0e-3;
            let (p1, m1) = (g_at(a, h), g_at(a, -h));
            let (p2, m2) = (g_at(a, 0.5 * h), g_at(a, -0.5 * h));
            for b in 0..3 {
                let d1 = (p1[b] - m1[b]) / c64::new(2.0 * h, 0.0);
                let d2 = (p2[b] - m2[b]) / c64::new(h, 0.0);
                let extrapolated = (d2 * 4.0 - d1) / c64::new(3.0, 0.0);
                gsum[a][b] += extrapolated * weight;
            }
        }
    }
    let mut out = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] = 2.0 * sign * occupancy * (gsum[a][b].im + gsum[b][a].im);
        }
    }
    (out, defect / scale.max(f64::MIN_POSITIVE))
}

/// `(1 − Lα)⁻¹ X (1 − αL)⁻¹` with `L = 4π/(3V)` (theory (30.14), cubic box).
pub(crate) fn lorentz(alpha: &[[f64; 3]; 3], x: &[[f64; 3]; 3], volume: f64) -> [[f64; 3]; 3] {
    let l = 4.0 * std::f64::consts::PI / (3.0 * volume);
    let mut m = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            m[a][b] = if a == b { 1.0 } else { 0.0 } - l * alpha[a][b];
        }
    }
    let inv = inverse3(&m);
    let left = matmul3(&inv, x);
    matmul3(&left, &inv)
}

pub(crate) fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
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

pub(crate) fn inverse3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    assert!(det.abs() > 1.0e-12, "singular 3x3");
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (r0, r1) = match j {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let (c0, c1) = match i {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let minor = m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            out[i][j] = sign * minor / det;
        }
    }
    out
}

/// `max |a − b|` over a list of 3×3 tensors.
pub(crate) fn worst_gap(a: &[[[f64; 3]; 3]], b: &[[[f64; 3]; 3]]) -> f64 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(x, y)| (0..9).map(move |i| (x[i / 3][i % 3] - y[i / 3][i % 3]).abs()))
        .fold(0.0f64, f64::max)
}

/// The tight SCF WITHOUT the derivative buffers — what a displaced `α^cell`
/// needs (the buffers are `3N` matrices each and play no part in it).
pub(crate) fn scf_only() -> GeneratedScfOptions {
    let mut options = tight_options();
    options.include_derivative_buffers = false;
    options
}

/// The molecular ingredients of the big-box model (theory (30.14)), all in
/// the crate's field convention (`α = −E^{(FF)}`, `β = −E^{(FFF)}`,
/// `μ = −E^{(F)}`).
pub(crate) struct MolecularReference {
    /// `∂α_ab/∂R_i`, the molecular analytic Raman tensor.
    pub(crate) dalpha: Vec<[[f64; 3]; 3]>,
    /// `α_ab`.
    pub(crate) alpha: [[f64; 3]; 3],
    /// `β_abc`.
    pub(crate) beta: [[[f64; 3]; 3]; 3],
    /// `∂β_abc/∂R_i` (analytic hyper-Raman).
    pub(crate) dbeta: Vec<[[[f64; 3]; 3]; 3]>,
    /// `μ₀ = −∂E/∂F` (Richardson field difference of the energy).
    pub(crate) mu: [f64; 3],
    /// `∂μ_c/∂R_i` (the APT).
    pub(crate) apt: Vec<[f64; 3]>,
}

/// `μ₀ = −∂E/∂F` by a Richardson-arbitrated central field difference of the
/// total energy (the model's own field coupling, so the dipole that sets the
/// image lattice's local field is the one the response sees).
pub(crate) fn permanent_dipole(molecule: &Molecule) -> [f64; 3] {
    let calc = calculator();
    let energy = |field: [f64; 3]| -> f64 {
        let mut options = scf_only();
        options.electric_field = Some(field);
        calc.calculate_with_generated_scf(molecule, options)
            .expect("finite-field energy")
            .energy
            .total()
    };
    let mut mu = [0.0f64; 3];
    for (c, slot) in mu.iter_mut().enumerate() {
        let central = |h: f64| {
            let mut plus = [0.0; 3];
            plus[c] = h;
            let mut minus = [0.0; 3];
            minus[c] = -h;
            (energy(plus) - energy(minus)) / (2.0 * h)
        };
        let (d1, d2) = (central(2.0e-3), central(1.0e-3));
        *slot = -(4.0 * d2 - d1) / 3.0;
    }
    mu
}

/// The big-box gate body, shared with the open-shell test.
pub(crate) fn big_box_gate(
    label: &str,
    molecular: &MolecularReference,
    boxed: impl Fn(f64) -> Molecule,
) {
    let calc = calculator();
    let options = tight_options();
    let reference = max_abs_raman(&molecular.dalpha);
    assert!(
        reference > 1.0e-2,
        "vacuous molecular tensor: {reference:.3e}"
    );
    let sides = [18.0_f64, 24.0, 30.0];
    let replication = [2, 1, 1];
    let mut estimates: Vec<Vec<[[f64; 3]; 3]>> = Vec::new();
    let mut raw = Vec::new();
    let mut lorentz_only = Vec::new();
    let mut full_model = Vec::new();
    let mut volumes = Vec::new();
    for side in sides {
        let primitive = boxed(side);
        let (mut generated, supercell) = state(&primitive, replication, &options);
        let tensor = periodic_raman_tensor(
            &calc,
            &mut generated,
            &supercell,
            replication,
            &options,
            &ResponseSolverConfig::default(),
            None,
        )
        .expect("periodic Raman tensor");
        tensor.require_analytic().expect("analytic");
        let volume = tensor.volume;
        let l = 4.0 * std::f64::consts::PI / (3.0 * volume);
        // Forward model (30.14): the Lorentz tensor term, then the
        // permanent-dipole term L(∂β·μ₀ + β·∂μ₀).
        let lorentz_term: Vec<[[f64; 3]; 3]> = molecular
            .dalpha
            .iter()
            .map(|x| lorentz(&molecular.alpha, x, volume))
            .collect();
        let model: Vec<[[f64; 3]; 3]> = lorentz_term
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let mut out = *x;
                for a in 0..3 {
                    for b in 0..3 {
                        let mut dipole = 0.0;
                        for c in 0..3 {
                            dipole += molecular.dbeta[i][a][b][c] * molecular.mu[c]
                                + molecular.beta[a][b][c] * molecular.apt[i][c];
                        }
                        out[a][b] += l * dipole;
                    }
                }
                out
            })
            .collect();
        // The inverse of the Lorentz term alone (the cell's own α^cell), for
        // the secondary 1/V-extrapolation arm.
        let mut identity_plus = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                identity_plus[a][b] =
                    if a == b { 1.0 } else { 0.0 } + l * tensor.polarizability[a][b];
            }
        }
        let alpha_est = matmul3(&inverse3(&identity_plus), &tensor.polarizability);
        let mut undo = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                undo[a][b] = if a == b { 1.0 } else { 0.0 } - l * alpha_est[a][b];
            }
        }
        let estimate: Vec<[[f64; 3]; 3]> = tensor
            .dalpha_du
            .iter()
            .map(|x| matmul3(&matmul3(&undo, x), &undo))
            .collect();
        let raw_gap = worst_gap(&tensor.dalpha_du, &molecular.dalpha) / reference;
        let lorentz_gap = worst_gap(&tensor.dalpha_du, &lorentz_term) / reference;
        let model_gap = worst_gap(&tensor.dalpha_du, &model) / reference;
        let mut identity_minus = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                identity_minus[a][b] = if a == b { 1.0 } else { 0.0 } - l * molecular.alpha[a][b];
            }
        }
        let alpha_model = matmul3(&inverse3(&identity_minus), &molecular.alpha);
        eprintln!(
            "[{label} L = {side}] V {volume:.1}: |cell − mol| {raw_gap:.3e}; |cell − Lorentz| \
             {lorentz_gap:.3e}; |cell − (Lorentz + L(∂β·μ₀ + β·∂μ₀))| {model_gap:.3e}; \
             crystal-only covariant {:.3e}; metric residue {:.3e}; α^cell diag [{:.6}, {:.6}, \
             {:.6}] vs Lorentz model [{:.6}, {:.6}, {:.6}]",
            max_abs_raman(&tensor.covariant),
            tensor.metric_grid_residue,
            tensor.polarizability[0][0],
            tensor.polarizability[1][1],
            tensor.polarizability[2][2],
            alpha_model[0][0],
            alpha_model[1][1],
            alpha_model[2][2]
        );
        assert!(
            max_abs_raman(&tensor.covariant) <= 1.0e-6 * reference,
            "the crystal-only covariant piece survives the big box: {:.3e}",
            max_abs_raman(&tensor.covariant)
        );
        raw.push(raw_gap);
        lorentz_only.push(lorentz_gap);
        full_model.push(model_gap);
        volumes.push(volume);
        estimates.push(estimate);
    }
    // Secondary arm: the 1/V extrapolation of the Lorentz-only estimate from
    // the two largest boxes (not exact: the V^{-5/3} term, theory §30.8).
    let (v1, v2) = (volumes[1], volumes[2]);
    let extrapolated: Vec<[[f64; 3]; 3]> = estimates[1]
        .iter()
        .zip(estimates[2].iter())
        .map(|(x1, x2)| {
            let mut out = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b] = (v2 * x2[a][b] - v1 * x1[a][b]) / (v2 - v1);
                }
            }
            out
        })
        .collect();
    let extrapolated_gap = worst_gap(&extrapolated, &molecular.dalpha) / reference;
    let decay = full_model[1] / full_model[2];
    let v53 = (v2 / v1).powf(5.0 / 3.0);
    eprintln!(
        "[{label}] raw {raw:?}; Lorentz only {lorentz_only:?}; full model {full_model:?}; decay of \
         the full-model residual 24 -> 30 bohr {decay:.3} against (V2/V1)^(5/3) = {v53:.3} and \
         V2/V1 = {:.3}; 1/V-extrapolated Lorentz-only estimate {extrapolated_gap:.3e}",
        v2 / v1
    );
    assert!(
        lorentz_only[0] < raw[0] && full_model[0] < lorentz_only[0],
        "each term of the local-field model must reduce the deviation: raw {raw:?}, Lorentz \
         {lorentz_only:?}, full {full_model:?}"
    );
    assert!(
        full_model[2] <= 1.0e-3,
        "the cell tensor misses the local-field model of the molecular one by {:.3e} relative at \
         the largest box",
        full_model[2]
    );
    assert!(
        full_model[2] < full_model[1],
        "the full-model residual does not shrink with the box: {full_model:?}"
    );
}
