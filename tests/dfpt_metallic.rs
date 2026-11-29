// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! metallic DFPT (design §15, the metallic / fractional-occupation row; theory `docs/theory.md`
//! §17) acceptance gates on the PUBLIC API: the metallic `δρ` loop and the
//! `δf` legs of `P^b` / `W^b`.
//!
//! The gates, in the order theory §17.10 requires them to close:
//!
//! - **4 — identities on a real metallic fixture.** The `q = 0` acoustic sum
//!   rule, `D(q) = D(q)ᴴ` and time reversal `D(−q) = D(q)*`, ASSERTED on the
//!   raw assembly (nothing is symmetrized, Hermitized or projected first), and
//!   `D(0)` against a FINITE DIFFERENCE `d²A/dR²` of the free energy
//!   `A = E − T·S_el` (central differences of the forces gate 5 certifies as
//!   `−dA/dR`).
//! - **6 — the falsifier.** The SAME fixture with the occupation response
//!   DISABLED, reported side by side. What breaks is the finite-difference
//!   identity: `D(0)` without `δf` misses `d²A/dR²` by a measurable amount
//!   while the enabled one closes. What does NOT break — and this is measured,
//!   not assumed — is the pair theory §17.10 first named: the acoustic sum
//!   rule and Hermiticity stay at round-off with `δf` removed, because both
//!   are STRUCTURALLY blind to it (see `sum_rules` and the gate's doc). A
//!   falsifier that cannot falsify was replaced, not reported as passing.
//! - **1/2 — the gapped and `kT → 0` reductions.** One SCF, two fillings, the
//!   same kernel: the integer amplitude loop and the metallic `δρ` loop must
//!   produce `δρ = f_max·U` bitwise and the SAME `P^b` and `W^b` bitwise
//!   (theory §17.7/§17.8) whenever the occupations saturate at double
//!   precision, and within the measured occupation defect otherwise — the two
//!   regimes of §17.8, each reported with its number.
//! - **3 — the `δμ` structure**, on the metal itself, at the solver level:
//!   `Σ_nk w_k δf_nk = 0` on the converged `δρ`, `δμ ≠ 0` (measured, the
//!   non-vacuity), the per-band identity `δf_n/Θ_nn + δε_n = δμ` (17.15), the
//!   closed form (17.8) against the CG diagonal, `Σ_κ δμ^{(κβ)} = 0` for the
//!   acoustic pattern (§17.6), and at `q = ½` NO diagonal unknown and `δμ`
//!   EXACTLY zero (17.6). In production, `D(½)` with and without the switch is
//!   bitwise identical (asserted inside gate 6).
//! - **5 — free-energy consistency.** The force with the Fermi-weighted `W` of
//!   theory (17.3) is `−dA/dR`, checked against a finite difference of `A`
//!   and, at the same time, against one of `E`, which must MISS by the (17.4)
//!   defect and miss by more at the higher temperature. The PRODUCTION force
//!   is measured alongside and now ASSERTED to be the same number: this gate
//!   found that `hessian_energy_weighted_density` built `W` with
//!   the aufbau filling at every `kT`, a `7.0e-3 Eh/bohr` miss on a
//!   `7.4e-3` force; the fix (`ElectronicState::electronic_kt`)
//!   lives outside this stage's files and is gated here from the outside.
//! - **7 — near-degeneracy**, at the system level inside gate 4: the smallest
//!   `q = 0` denominator of the fixture is BELOW the `min_denominator` the
//!   integer path refuses on, and the `Θ` the metallic path has there is
//!   finite and within the bound `f_max/(4kT)` (17.11). The primitive-level
//!   sweep (smoothness through `Δε = 0`, the expm1/quotient crossover) is in
//!   `response::solver`'s unit tests.
//!
//! The fixture is a dimerized lithium chain — two atoms per primitive cell at
//! `4.6` and `5.4` bohr in a `10` bohr cell. One atom per cell would be a
//! metal too, and a stronger one, but its `D(q)` is diagonal by symmetry and
//! its acoustic sum rule collapses to `D(0) = 0`, so both identities would be
//! vacuous. The dimerization keeps the Peierls gap inside the smearing window:
//! the two bands at the zone boundary come out at `f = 1.07 / 0.94`, with `Θ`
//! within `0.15%` of the bound `f_max/(4kT)`.

use faer::c64;

use gxtb_rs::dfpt::dynmat_q::{
    DynmatQInputs, dynamical_matrix_q, dynamical_matrix_q_without_occupation_response,
    fermi_energy_weighted_density,
};
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::dfpt::kernel_q::RouteBKernel;
use gxtb_rs::dfpt::solve_q::{QResponse, QResponseSolver};
use gxtb_rs::hessian_energy_weighted_density;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

/// eV in Hartree.
const EV: f64 = 0.036_749_322_175_655_2;

/// The electronic temperature of the metallic gates (`0.01 Eh ≈ 0.27 eV`).
const METAL_KT: f64 = 0.01;

/// Displacement (bohr) of the central differences: of `A` for the forces
/// (gate 5) and of the forces for `D_FD(0)` (gate 6).
const FD_STEP: f64 = 2.0e-3;

/// How far the assembled `D(0)` may sit from `D_FD(0)` (Eh/bohr²). Measured
/// on the dimerized-Li fixture: `6.9e-8` against `|D| = 1.8e-2`, with the
/// reference's own asymmetry at `5.7e-9` and the CG residual contributing
/// `6e-8 × |D| ≈ 1e-9`. The bar is fifteen times the measured number — and
/// four orders below the `1.5e-3` the falsifier produces — so a real defect
/// in the `δf` legs cannot hide under it.
const FD_IDENTITY_TOLERANCE: f64 = 1.0e-6;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The metallic fixture: a DIMERIZED lithium chain, two atoms per primitive
/// cell at `4.6` / `5.4` bohr.
fn dimerized_lithium_chain() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 3,
                position: [4.6, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("Li2 chain")
    .with_cell(Lattice::new([[10.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"))
}

/// The GAPPED control of gates 1/2 — the LiH chain the periodic open-shell response identities run on.
fn lithium_hydride_chain() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(Lattice::new([[8.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"))
}

fn metallic_options(kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(kt);
    options
}

#[test]
fn equal_fractional_bands_respond_to_a_reconverged_hydrogen_nuclear_wave() {
    use faer::Mat;
    use gxtb_rs::molecule::dot;
    use gxtb_rs::scf::generalized_symmetric_eigen;

    let calculator = calculator();
    let primitive = Molecule::new(
        vec![
            Atom { atomic_number: 1, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [1.85, 0.17, 0.32] },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[6.4, 0.0, 0.0], [0.52, 15.5, 0.0], [-0.36, 0.81, 17.2]]).unwrap());
    let mesh = [3, 1, 1];
    let q = [1.0 / 3.0, 0.0, 0.0];
    let kt = 0.10;
    let mut options = metallic_options(kt);
    options.include_d4 = false;
    options.scf.energy_tolerance = 2e-13;
    options.scf.density_tolerance = 2e-11;
    options.scf.residual_tolerance = 2e-11;
    let mut inputs = DynmatQInputs::build(&calculator, &primitive, mesh, &options).unwrap();
    let kernel = RouteBKernel::build(
        &mut inputs.state, &inputs.supercell.molecule, mesh, &options, &inputs.ground, q,
    )
    .unwrap();
    let solver = QResponseSolver::new(&inputs.ground, &kernel, q).unwrap();
    let reference = solver
        .solve(
            &inputs.perturbation(1, 0, q).unwrap(),
            &ResponseSolverConfig { tolerance: 1e-12, ..Default::default() },
        )
        .unwrap();
    assert!(reference.solution.converged && reference.solution.residual < 1e-12);
    let k = 1;
    let kq = inputs.ground.k_plus_q_index(k, q).unwrap();
    let occupation = inputs.ground.occupations_at(k).unwrap()[0];
    assert!(occupation > 1.5 && occupation < 1.99);
    assert!((inputs.ground.occupations_at(kq).unwrap()[0] - occupation).abs() < 1e-14);

    // Finite scalar displacements of the whole supercell generate the two
    // real standing waves. Reconstruct P and W by independently refilling
    // the converged Fock spectrum to exactly six electrons.
    let supercell = &inputs.supercell.molecule;
    let translations = &inputs.supercell.translations;
    let q_cartesian = inputs.ground.cartesian_q(q);
    let samples = |step: f64, sine: bool| {
        let mut atoms = supercell.atoms().to_vec();
        for (image, &translation) in translations.iter().enumerate() {
            let phase = dot(q_cartesian, translation);
            let amplitude = if sine { phase.sin() } else { phase.cos() };
            atoms[2 * image + 1].position[0] += step * amplitude;
        }
        let displaced = Molecule::new(atoms, 0)
            .unwrap()
            .with_cell(supercell.cell().unwrap().clone());
        let state = calculator.generate_scf_state(&displaced, options.clone()).unwrap();
        assert!(state.scc_converged);
        let eigen = generalized_symmetric_eigen(
            state.electronic_state.fock.as_ref().unwrap(), &state.overlap,
        ).unwrap();
        let fill = |energy: f64, level: f64| 2.0 / (1.0 + ((energy - level) / kt).exp());
        let mut lower = eigen.values[0] - 5.0;
        let mut upper = eigen.values.last().unwrap() + 5.0;
        for _ in 0..64 {
            let mid = 0.5 * (lower + upper);
            if eigen.values.iter().map(|&e| fill(e, mid)).sum::<f64>() < 6.0 {
                lower = mid;
            } else {
                upper = mid;
            }
        }
        let level = 0.5 * (lower + upper);
        let size = eigen.values.len();
        let mut density = Matrix::zeros(size, size);
        let mut weighted = Matrix::zeros(size, size);
        for (band, &energy) in eigen.values.iter().enumerate() {
            let f = fill(energy, level);
            for i in 0..size {
                for j in 0..size {
                    let value = f * eigen.vectors[(i, band)] * eigen.vectors[(j, band)];
                    density[(i, j)] += value;
                    weighted[(i, j)] += energy * value;
                }
            }
        }
        [density, weighted]
    };
    let differences = [0.016, 0.008, 0.004, 0.002].map(|step| {
        [false, true].map(|sine| {
            let [p_plus, w_plus] = samples(step, sine);
            let [p_minus, w_minus] = samples(-step, sine);
            [
                p_plus.sub(&p_minus).unwrap().scaled(0.5 / step),
                w_plus.sub(&w_minus).unwrap().scaled(0.5 / step),
            ]
        })
    });
    let nao = inputs.ground.nao_primitive;
    let mut errors = [[0.0_f64; 2]; 4];
    let mut richardson = [0.0_f64; 2];
    for (k, &fractional) in inputs.ground.kpoints().iter().enumerate() {
        let kq = inputs.ground.k_plus_q_index(k, q).unwrap();
        let left_k = inputs.ground.cartesian_q(inputs.ground.kpoints()[kq]);
        let right_k = inputs.ground.cartesian_q(fractional);
        for (kind, analytic) in [&reference.density[k], &reference.energy_weighted[k]].into_iter().enumerate() {
            let estimates = differences.each_ref().map(|[real, imaginary]| {
                Mat::from_fn(nao, nao, |i, j| {
                    let mut sum = c64::new(0.0, 0.0);
                    for (a, &t) in translations.iter().enumerate() {
                        for (b, &u) in translations.iter().enumerate() {
                            let phase = dot(right_k, u) - dot(left_k, t);
                            let row = a * nao + i;
                            let col = b * nao + j;
                            sum += c64::new(phase.cos(), phase.sin())
                                * c64::new(real[kind][(row, col)], imaginary[kind][(row, col)]);
                        }
                    }
                    sum / (translations.len() as f64).powi(2)
                })
            });
            for i in 0..nao {
                for j in 0..nao {
                    for (error, at_step) in errors.iter_mut().zip(&estimates) {
                        error[kind] = error[kind].max((analytic[(i, j)] - at_step[(i, j)]).norm());
                    }
                    let extrapolated = (4.0 * estimates[3][(i, j)] - estimates[2][(i, j)]) / 3.0;
                    richardson[kind] = richardson[kind].max((analytic[(i, j)] - extrapolated).norm());
                }
            }
        }
    }
    println!("Restricted H2 finite-q P and W errors {errors:?}, Richardson {richardson:?}");
    for (kind, error) in richardson.into_iter().enumerate() {
        assert!((3.5..4.5).contains(&(errors[0][kind] / errors[1][kind])));
        assert!(error < 4e-7);
    }
}

/// The SCF tolerances every phonon route runs at (`phonon::dynmat::tightened_scf`,
/// crate-private), so the finite-difference references below are converged to
/// the same depth as the state `D(q)` was built from.
fn tightened(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

/// A copy of `supercell` with every image of primitive atom `κ` moved by
/// `pattern[3κ+α]` along `α` — the `q = 0` displacement pattern — with the
/// lattice preserved (the trap the periodic Hessian stage fell into three
/// times: `Molecule::new` drops the cell).
fn collectively_displaced(
    supercell: &Molecule,
    primitive_atoms: usize,
    pattern: &[f64],
) -> Molecule {
    let mut atoms = supercell.atoms().to_vec();
    for (index, atom) in atoms.iter_mut().enumerate() {
        let kappa = index % primitive_atoms;
        for axis in 0..3 {
            atom.position[axis] += pattern[3 * kappa + axis];
        }
    }
    Molecule::new(atoms, supercell.total_charge())
        .expect("displaced supercell")
        .with_cell(supercell.cell().expect("cell").clone())
}

/// One converged metallic point: the PRODUCTION forces `−∇E` (aufbau `W` in
/// the Pulay term at every `kT`, see gate 5), the forces with the
/// Fermi-weighted `W` of theory (17.3) — the production ones plus
/// `Tr((W_Fermi − W_aufbau) ∂S/∂R)`, the ONE term by which the two differ —
/// and the energies `(A, E)`.
struct MetallicPoint {
    production: Vec<[f64; 3]>,
    fermi_weighted: Vec<[f64; 3]>,
    free_energy: f64,
    energy: f64,
}

fn metallic_point(calc: &GxtbCalculator, molecule: &Molecule, kt: f64) -> MetallicPoint {
    let mut options = tightened(metallic_options(kt));
    options.include_derivative_buffers = true;
    let (result, state) = calc
        .calculate_with_generated_state(molecule, options)
        .expect("metallic SCF with analytic gradient");
    let electronic = &state.electronic_state;
    let aufbau = hessian_energy_weighted_density(electronic)
        .expect("W")
        .expect("the state carries a Fock");
    let fermi = fermi_energy_weighted_density(
        electronic.fock.as_ref().expect("Fock"),
        electronic.overlap.as_ref().expect("overlap"),
        electronic.electron_count.expect("electron count"),
        kt,
    )
    .expect("Fermi-weighted W");
    let delta_w = fermi.sub(&aufbau).expect("ΔW");
    let overlap_derivatives = electronic
        .overlap_derivatives
        .as_ref()
        .expect("derivative buffers");
    let mut production = Vec::with_capacity(molecule.len());
    let mut fermi_weighted = Vec::with_capacity(molecule.len());
    for atom in 0..molecule.len() {
        let mut force = [0.0f64; 3];
        let mut corrected = [0.0f64; 3];
        for axis in 0..3 {
            // gradient = … − Tr(W ∂S/∂R), so the force with the Fermi W is the
            // production force plus Tr(ΔW ∂S/∂R).
            force[axis] = -result.gradient[atom][axis];
            corrected[axis] = force[axis]
                + delta_w
                    .trace_product(&overlap_derivatives[3 * atom + axis])
                    .expect("Pulay trace");
        }
        production.push(force);
        fermi_weighted.push(corrected);
    }
    MetallicPoint {
        production,
        fermi_weighted,
        free_energy: result.energy.free_energy(),
        energy: result.energy.total(),
    }
}

/// `D_FD(0) = (1/N_cells) ∂²A/∂u_κα ∂u_κ′β` of the BvK supercell under
/// COLLECTIVE displacements, from central differences of the
/// Fermi-`W`-weighted forces — the forces gate 5 shows to be `−dA/dR` — so
/// `D_FD` is the definition of the `q = 0` dynamical matrix of `A`, and
/// depends on none of the objects the DFPT route builds (no kernel, no solve,
/// no `F_R` column, no frozen leg).
fn force_dynamical_matrix_q0(
    calc: &GxtbCalculator,
    supercell: &Molecule,
    primitive_atoms: usize,
    kt: f64,
    step: f64,
) -> Matrix {
    let ndof = 3 * primitive_atoms;
    let cells = supercell.len() / primitive_atoms;
    // The COLLECTIVE force on primitive dof `b`: the sum over the images.
    let collective = |point: &MetallicPoint| -> Vec<f64> {
        let mut forces = vec![0.0f64; ndof];
        for (index, force) in point.fermi_weighted.iter().enumerate() {
            let kappa = index % primitive_atoms;
            for axis in 0..3 {
                forces[3 * kappa + axis] += force[axis];
            }
        }
        forces
    };
    let mut matrix = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        let mut pattern = vec![0.0f64; ndof];
        pattern[a] = step;
        let plus = collective(&metallic_point(
            calc,
            &collectively_displaced(supercell, primitive_atoms, &pattern),
            kt,
        ));
        pattern[a] = -step;
        let minus = collective(&metallic_point(
            calc,
            &collectively_displaced(supercell, primitive_atoms, &pattern),
            kt,
        ));
        for b in 0..ndof {
            // ∂²A/∂u_a∂u_b = −∂F_b/∂u_a, per primitive cell.
            matrix[(a, b)] = -(plus[b] - minus[b]) / (2.0 * step * cells as f64);
        }
    }
    matrix
}

/// `max_{κα,β} |Σ_{κ'} D_{κα,κ'β}|` — the ACOUSTIC SUM RULE summed over the
/// COLUMN (the response leg `b`), which is what
/// `DynamicalMatrixQ::acoustic_sum_rule_residual` reports, and over the ROW
/// (the frozen Hellmann–Feynman leg `a`).
///
/// **Both are structurally blind to the occupation response**, and the
/// falsifier gate measures that rather than assuming the opposite:
///
/// - the column sum is the response to the ACOUSTIC pattern, whose
///   perturbation matrices vanish IDENTICALLY (`Σ_κ ∂S/∂R_κ = 0` and
///   `Σ_κ ∂F/∂R_κ|_P = 0` for a basis that moves with the atoms), so the
///   solve sees a zero right-hand side whatever it contains;
/// - the row sum contracts `Σ_κ F^{(κα)}_frozen` and `Σ_κ S^{(κα)}` — the
///   same identically-zero matrices — against `P^b` and `W^b`, so it is zero
///   for ANY `P^b`, `W^b`.
///
/// What survives in both is the frozen leg's own translation invariance.
/// Theory §17.6's claim that a missing `−ε𝔰_nn` in `δε` breaks the ASR is
/// therefore not testable here: under translation `𝔰_nn` is itself zero.
fn sum_rules(real: &Matrix) -> (f64, f64) {
    let dof = real.nrows();
    let nat = dof / 3;
    let mut column = 0.0f64;
    let mut row = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            for kappa in 0..nat {
                let mut column_sum = 0.0;
                let mut row_sum = 0.0;
                for other in 0..nat {
                    column_sum += real[(3 * kappa + alpha, 3 * other + beta)];
                    row_sum += real[(3 * other + alpha, 3 * kappa + beta)];
                }
                column = column.max(column_sum.abs());
                row = row.max(row_sum.abs());
            }
        }
    }
    (column, row)
}

fn magnitude(real: &Matrix, imag: &Matrix) -> f64 {
    let mut worst = 0.0f64;
    for row in 0..real.nrows() {
        for column in 0..real.ncols() {
            worst = worst.max(real[(row, column)].abs());
            worst = worst.max(imag[(row, column)].abs());
        }
    }
    worst
}

/// `max |A − B|` over two real matrices of the same shape.
fn worst_difference(a: &Matrix, b: &Matrix) -> f64 {
    let mut worst = 0.0f64;
    for row in 0..a.nrows() {
        for column in 0..a.ncols() {
            worst = worst.max((a[(row, column)] - b[(row, column)]).abs());
        }
    }
    worst
}

/// Report the metallic character of a built fixture, so every gate below is
/// non-vacuous by a MEASURED number rather than by assumption.
fn report_state(ground: &BlochGroundState, label: &str) -> (f64, usize, f64, f64) {
    let smearing = ground.smearing().expect("the fixture must be Fermi filled");
    let weight = ground.kpoint_weight();
    let mut fermi_dos = 0.0f64;
    let mut partial = 0usize;
    for index in 0..ground.kpoints().len() {
        let eigen = ground.eigen_at(index).expect("eigen");
        let occupations = ground.occupations_at(index).expect("occupations");
        for (band, &f) in occupations.iter().enumerate() {
            if f > 1.0e-3 && f < smearing.f_max() - 1.0e-3 {
                partial += 1;
                fermi_dos += weight * smearing.diagonal_ratio(eigen.values[band]);
            }
        }
    }
    let (gap, ratio) = ground
        .denominator_report([0.0; 3])
        .expect("denominator report");
    let ratio = ratio.expect("a smeared state reports Θ");
    println!(
        "{label}: kT = {:.4} Eh ({:.3} eV), μ = {:.6} Eh, {partial} genuinely partial bands, \
         D_F = {fermi_dos:.3} Eh⁻¹; smallest q = 0 denominator {gap:.3e} Eh (the integer path \
         REFUSES below {:.0e}), largest Θ = {ratio:.4} Eh⁻¹ against the bound f_max/4kT = {:.4}",
        smearing.kt(),
        smearing.kt() / EV,
        smearing.fermi_level(),
        ResponseSolverConfig::DEFAULT.min_denominator,
        smearing.ratio_bound()
    );
    (fermi_dos, partial, gap, ratio)
}

// ---------------------------------------------------------------------------
// Gates 4 and 6: the identities on a metal, and the falsifier
// ---------------------------------------------------------------------------

/// **Gate 4** (`q = 0` acoustic sum rule, `D(q) = D(q)ᴴ`, and `D(0)` against
/// the finite-difference `d²A/dR²`) and **gate 6** (the same fixture with the
/// occupation response DISABLED, which must break the finite-difference
/// identity), on the `[2,1,1]` real-phase points.
///
/// # What the falsifier can and cannot see
///
/// Disabling `δf` restricts the variational space of the second-order free
/// energy (17.14) to the off-diagonal `δρ` and leaves everything else in
/// place. The mixed second derivative of a RESTRICTED variational minimum is
/// still symmetric in `a ↔ b` — that is the `2n+1` structure, and it holds on
/// any subspace — so `D(0)` without `δf` is Hermitian to round-off, and the
/// acoustic sum rule is blind for the reason `sum_rules` gives. Both are
/// measured below with the switch off and REPORTED at round-off; asserting
/// that they broke would have been asserting something false. What the
/// restriction does change is the VALUE: the restricted minimum is not the
/// minimum, and `D(0)` without `δf` misses `d²A/dR²` by the curvature the
/// occupation channel carries. That is the number the falsifier measures.
#[test]
fn the_metallic_identities_close_and_the_falsifier_breaks_the_free_energy_identity() {
    let calc = calculator();
    let primitive = dimerized_lithium_chain();
    let replication = [2usize, 1, 1];
    let options = metallic_options(METAL_KT);
    let config = ResponseSolverConfig::default();

    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs for the metal");
    let (fermi_dos, partial, gap, ratio) =
        report_state(&inputs.ground, "metallic DFPT metallic fixture");
    assert!(
        fermi_dos > 1.0,
        "NON-VACUITY: D_F = {fermi_dos:.3e} Eh⁻¹ — this fixture is not metallic enough for gates \
         4-6 to say anything"
    );
    assert!(partial >= 2, "NON-VACUITY: {partial} partial bands");
    assert!(
        gap < ResponseSolverConfig::DEFAULT.min_denominator,
        "NON-VACUITY (gate 7 at system level): the smallest denominator {gap:.3e} Eh must be one \
         the INTEGER path refuses, or the metallic screen is not being exercised"
    );
    assert!(
        ratio <= inputs.ground.smearing().expect("smearing").ratio_bound() * (1.0 + 1.0e-9),
        "Θ = {ratio:.6e} exceeds the analytic bound"
    );

    // ---- the enabled assembly -------------------------------------------
    let gamma = dynamical_matrix_q(&mut inputs, [0.0; 3], &config).expect("metallic D(0)");
    let half = dynamical_matrix_q(&mut inputs, [0.5, 0.0, 0.0], &config).expect("metallic D(½)");
    // ---- the falsifier ---------------------------------------------------
    let gamma_off = dynamical_matrix_q_without_occupation_response(&mut inputs, [0.0; 3], &config)
        .expect("metallic D(0) without δf");
    let half_off =
        dynamical_matrix_q_without_occupation_response(&mut inputs, [0.5, 0.0, 0.0], &config)
            .expect("metallic D(½) without δf");
    // ---- the reference: d²A/dR² by finite differences ---------------------
    let fd = force_dynamical_matrix_q0(
        &calc,
        &inputs.supercell.molecule,
        inputs.primitive_atoms(),
        METAL_KT,
        FD_STEP,
    );
    let fd_asymmetry = worst_difference(&fd, &fd.transpose());

    let scale = magnitude(&gamma.real, &gamma.imag);
    let (column, row) = sum_rules(&gamma.real);
    let (column_off, row_off) = sum_rules(&gamma_off.real);
    let (column_fd, _) = sum_rules(&fd);
    let on_vs_fd = worst_difference(&gamma.real, &fd);
    let off_vs_fd = worst_difference(&gamma_off.real, &fd);
    let on_vs_off = worst_difference(&gamma.real, &gamma_off.real);
    let occupation_share = worst_difference(
        &gamma.real.sub(&gamma.frozen_real).expect("response leg"),
        &gamma_off
            .real
            .sub(&gamma_off.frozen_real)
            .expect("response leg"),
    );
    println!(
        "metallic DFPT gate 4 (q = 0, metal): |D| = {scale:.3e} Eh/bohr², ASR column-sum {column:.3e}, \
         row-sum {row:.3e}, Hermiticity {:.3e}, |Im D| {:.3e}; CG residual {:.3e} over {} \
         iterations, converged {}; |D(0) − D_FD(0)| = {on_vs_fd:.3e} (D_FD: ASR {column_fd:.3e}, \
         asymmetry {fd_asymmetry:.3e})",
        gamma.hermiticity,
        gamma.imaginary_magnitude,
        gamma.residual,
        gamma.iterations,
        gamma.converged
    );
    println!(
        "metallic DFPT gate 6 (q = 0, δf DISABLED): ASR column-sum {column_off:.3e}, row-sum {row_off:.3e}, \
         Hermiticity {:.3e} — both STRUCTURALLY blind to the switch, at round-off as predicted; \
         |D_off(0) − D_FD(0)| = {off_vs_fd:.3e}, |D_on(0) − D_off(0)| = {on_vs_off:.3e} (of which \
         the response legs account for {occupation_share:.3e})",
        gamma_off.hermiticity
    );
    println!(
        "metallic DFPT gate 4 (q = ½, metal): |D| = {:.3e}, Hermiticity {:.3e} (δf disabled: {:.3e}), \
         |Im D| {:.3e}",
        magnitude(&half.real, &half.imag),
        half.hermiticity,
        half_off.hermiticity,
        half.imaginary_magnitude
    );

    assert!(
        gamma.converged,
        "a metallic q = 0 solve did not converge: {:?}",
        gamma.warnings
    );
    assert!(
        half.converged,
        "a metallic q = ½ solve did not converge: {:?}",
        half.warnings
    );
    assert!(scale > 1.0e-3, "vacuous metallic D(0): |D| = {scale:.3e}");
    assert!(
        gamma.imaginary_magnitude <= 1.0e-12 * scale,
        "D(0) must be real: |Im| = {:.3e}",
        gamma.imaginary_magnitude
    );

    // Gate 4 proper: asserted on the RAW assembly.
    assert!(
        gamma.hermiticity <= 1.0e-8 * scale.max(1.0),
        "D(0) of the metal is not Hermitian: {:.3e} Eh/bohr²",
        gamma.hermiticity
    );
    assert!(
        half.hermiticity <= 1.0e-8 * scale.max(1.0),
        "D(½) of the metal is not Hermitian: {:.3e} Eh/bohr²",
        half.hermiticity
    );
    assert!(
        column <= 1.0e-4,
        "the q = 0 acoustic sum rule of the metal is violated by {column:.3e} Eh/bohr²"
    );
    assert!(
        row <= 1.0e-4,
        "the q = 0 acoustic sum rule (Hellmann–Feynman leg) of the metal is violated by \
         {row:.3e} Eh/bohr²"
    );
    // The structural blindness, stated as an assertion so that a future
    // change which makes either identity depend on the switch is noticed.
    assert!(
        gamma_off.hermiticity <= 1.0e-8 * scale.max(1.0) && row_off <= 1.0e-4,
        "with δf disabled D(0) is a restricted variational second derivative and must STILL be \
         Hermitian ({:.3e}) with the ASR intact ({row_off:.3e}); it is not, so the disabled \
         assembly is inconsistent rather than merely wrong",
        gamma_off.hermiticity
    );
    // The value: D(0) with δf IS d²A/dR².
    assert!(
        on_vs_fd <= FD_IDENTITY_TOLERANCE,
        "the metallic D(0) does not reproduce the finite-difference d²A/dR²: {on_vs_fd:.3e} \
         Eh/bohr² against a floor of {FD_IDENTITY_TOLERANCE:.1e}"
    );

    // Gate 6: the falsifier must MOVE the value, and by a lot.
    assert!(
        on_vs_off > 1.0e-4,
        "NON-VACUITY: disabling the occupation response moved D(0) by only {on_vs_off:.3e} \
         Eh/bohr²; the fixture's D_F = {fermi_dos:.3} Eh⁻¹ is too small for gates 4-5 to prove \
         anything, or δf never reached the assembly"
    );
    assert!(
        off_vs_fd > 10.0 * on_vs_fd.max(1.0e-6),
        "FALSIFIER FAILED: without δf D(0) still matches d²A/dR² to {off_vs_fd:.3e} against \
         {on_vs_fd:.3e} with it — the occupation response is not what closes the identity"
    );
    println!(
        "metallic DFPT gate 6 verdict: |D(0) − d²A/dR²| = {on_vs_fd:.3e} with the occupation response and \
         {off_vs_fd:.3e} without it ({:.1e}×); the switch moves D(0) by {on_vs_off:.3e} Eh/bohr² \
         on a fixture with D_F = {fermi_dos:.3} Eh⁻¹",
        off_vs_fd / on_vs_fd.max(1.0e-300)
    );

    // Theory (17.6): at q ≠ 0 there is NO occupation response, so the switch
    // must change nothing — bitwise, not to a tolerance.
    let mut worst = 0u64;
    for row_index in 0..half.real.nrows() {
        for column_index in 0..half.real.ncols() {
            let a = half.real[(row_index, column_index)].to_bits();
            let b = half_off.real[(row_index, column_index)].to_bits();
            worst = worst.max(a.abs_diff(b));
            let a = half.imag[(row_index, column_index)].to_bits();
            let b = half_off.imag[(row_index, column_index)].to_bits();
            worst = worst.max(a.abs_diff(b));
        }
    }
    assert_eq!(
        worst, 0,
        "theory (17.6): a q ≠ 0 perturbation has no diagonal, so δf = 0 and the falsifier switch \
         must be a no-op there — D(½) differs by {worst} ulp"
    );
    println!(
        "metallic DFPT gate 3 (q ≠ 0, in production): D(½) with and without the occupation response is \
         BITWISE identical — theory (17.6), δf ≡ 0 off Γ"
    );
}

/// **Gate 4, complex phases**: `D(q) = D(q)ᴴ` and time reversal
/// `D(−q) = D(q)*` on the metal at `q = ⅓` on `[3,1,1]` (phases
/// `e^{±2πi/3}`, with BOTH real and imaginary parts nonzero), where a
/// conjugation error is visible at all.
///
/// `[4,1,1]` at `q = ¼` was tried first and is refused by the kernel build:
/// the probe-extracted charge Hessian of the 40-bohr Li supercell folds to a
/// phased block whose Hermiticity defect is `2.83e-11` against `1.87e-1`, a
/// relative `1.5e-10` that trips the periodic open-shell response's `1e-10` bar (the same fold passes on
/// the LiH chain). That bar is the periodic open-shell response's and is not loosened here; `q = ⅓` is the
/// stronger phase gate anyway.
#[test]
fn the_metallic_time_reversal_and_hermiticity_close_at_a_complex_phase() {
    let calc = calculator();
    let primitive = dimerized_lithium_chain();
    let replication = [3usize, 1, 1];
    let options = metallic_options(METAL_KT);
    let config = ResponseSolverConfig::default();

    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs for the metal at [3,1,1]");
    report_state(&inputs.ground, "metallic DFPT metallic fixture [3,1,1]");

    let third = 1.0 / 3.0;
    let plus = dynamical_matrix_q(&mut inputs, [third, 0.0, 0.0], &config).expect("metallic D(⅓)");
    let minus =
        dynamical_matrix_q(&mut inputs, [2.0 * third, 0.0, 0.0], &config).expect("metallic D(⅔)");
    let scale = magnitude(&plus.real, &plus.imag);
    let mut worst = 0.0f64;
    for row in 0..plus.real.nrows() {
        for column in 0..plus.real.ncols() {
            worst = worst.max((minus.real[(row, column)] - plus.real[(row, column)]).abs());
            worst = worst.max((minus.imag[(row, column)] + plus.imag[(row, column)]).abs());
        }
    }
    println!(
        "metallic DFPT gate 4 (q = ⅓, metal): |D| = {scale:.3e}, |Im D| = {:.3e}, Hermiticity {:.3e}, \
         time reversal |D(−q) − D(q)*| = {worst:.3e}; CG residual {:.3e}",
        plus.imaginary_magnitude, plus.hermiticity, plus.residual
    );
    assert!(
        plus.converged && minus.converged,
        "a metallic q = ⅓ solve failed"
    );
    assert!(scale > 1.0e-3, "vacuous metallic D(⅓)");
    assert!(
        plus.imaginary_magnitude > 1.0e-6,
        "NON-VACUITY: D(⅓) came out real ({:.3e}) — the complex phase never reached the metallic \
         assembly, and time reversal is then blind",
        plus.imaginary_magnitude
    );
    assert!(
        plus.hermiticity <= 1.0e-8 * scale.max(1.0),
        "D(⅓) of the metal is not Hermitian: {:.3e}",
        plus.hermiticity
    );
    assert!(
        worst <= 1.0e-8 * scale.max(1.0),
        "time reversal is broken on the metal: {worst:.3e} (the two q were assembled \
         independently; nothing conjugates one into the other)"
    );
}

// ---------------------------------------------------------------------------
// Gate 3: the δμ structure, measured on the metal
// ---------------------------------------------------------------------------

/// Solve every primitive `(κ, β)` of `inputs` at one `q` through the metallic
/// loop, in `3κ + β` order.
fn metallic_responses(
    inputs: &mut DynmatQInputs,
    q: [f64; 3],
    config: &ResponseSolverConfig,
) -> Vec<QResponse> {
    let replication = inputs.replication();
    let molecule = inputs.supercell.molecule.clone();
    let scf_options = inputs.options.clone();
    let kernel = RouteBKernel::build(
        &mut inputs.state,
        &molecule,
        replication,
        &scf_options,
        &inputs.ground,
        q,
    )
    .expect("q-phased kernel");
    let solver = QResponseSolver::new(&inputs.ground, &kernel, q).expect("metallic solver");
    (0..3 * inputs.primitive_atoms())
        .map(|dof| {
            let perturbation = inputs
                .perturbation(dof / 3, dof % 3, q)
                .expect("perturbation");
            solver.solve(&perturbation, config).expect("metallic solve")
        })
        .collect()
}

/// **Gate 3** (theory §17.4–§17.6), on the metallic fixture and on the
/// converged `δρ` of every `(κ, β)`, nothing imposed:
///
/// - **`q = 0`.** `Σ_nk w_k δf_nk = 0` (the constraint the projector `Π`
///   carries, measured on the CG solution); `δμ ≠ 0` for the displacements
///   that break inversion — the non-vacuity, and the sign that the Fermi level
///   really moves under a `q = 0` phonon; the per-band identity
///   `δf_n/Θ_nn + δε_n = δμ` (17.15), which is what makes `δμ` a Lagrange
///   multiplier rather than a post-processing constant; the CG diagonal
///   against de Gironcoli's closed form (17.8) on the same `δε`; the
///   diagonal unknowns real (they are occupations); and, for each `β`,
///   `Σ_κ δμ^{(κβ)} = 0` — the acoustic pattern shifts no level (§17.6),
///   which is the one statement about `δμ` the sum-rule gate can make.
/// - **`q = ½`.** No diagonal unknown exists, and `δμ`, `max |δf|` and the
///   electron defect are EXACTLY zero — not small: theory (17.6) is
///   structural (a `q`-modulated perturbation has no `(k, k)` block in the
///   Bloch representation, so there is no diagonal to respond), and the
///   state is the same metal (`D_F` is reported from the ground state, not
///   from the empty diagonal set).
#[test]
fn the_fermi_level_shift_is_fixed_by_electron_conservation_at_gamma_and_is_zero_off_gamma() {
    let calc = calculator();
    let primitive = dimerized_lithium_chain();
    let replication = [2usize, 1, 1];
    let options = metallic_options(METAL_KT);
    let config = ResponseSolverConfig::default();
    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs for the metal");
    let (fermi_dos, partial, _, _) = report_state(&inputs.ground, "metallic DFPT gate 3 fixture");
    assert!(
        fermi_dos > 1.0 && partial >= 2,
        "NON-VACUITY: D_F = {fermi_dos:.3e} Eh⁻¹ over {partial} partial bands"
    );
    let nat = inputs.primitive_atoms();

    // ---- q = 0: the constraint, the multiplier, the two routes to δf --------
    let gamma = metallic_responses(&mut inputs, [0.0; 3], &config);
    let mut worst_electron_defect = 0.0f64;
    let mut worst_spread = 0.0f64;
    let mut worst_closed_form = 0.0f64;
    let mut worst_imaginary = 0.0f64;
    let mut largest_delta_mu = 0.0f64;
    let mut largest_delta_f = 0.0f64;
    let mut worst_acoustic_delta_mu = 0.0f64;
    let mut diagonal_unknowns = 0usize;
    for beta in 0..3 {
        let mut acoustic = 0.0f64;
        for kappa in 0..nat {
            let response = &gamma[3 * kappa + beta];
            assert!(
                response.solution.converged,
                "the q = 0 solve of ({kappa}, {beta}) did not converge: {:?}",
                response.solution.warnings
            );
            let occupation = response
                .occupation
                .expect("the metallic path reports its occupation response");
            assert!(occupation.enabled, "the falsifier switch must be OFF here");
            diagonal_unknowns = occupation.diagonal_unknowns;
            worst_electron_defect = worst_electron_defect.max(occupation.electron_defect.abs());
            worst_spread = worst_spread.max(occupation.delta_mu_spread);
            worst_closed_form = worst_closed_form.max(occupation.closed_form_defect);
            worst_imaginary = worst_imaginary.max(occupation.max_imaginary_diagonal);
            largest_delta_mu = largest_delta_mu.max(occupation.delta_mu.abs());
            largest_delta_f = largest_delta_f.max(occupation.max_delta_f);
            acoustic += occupation.delta_mu;
            println!(
                "metallic DFPT gate 3 (q = 0, κ = {kappa}, β = {beta}): δμ = {:+.6e} Eh/bohr, max |δf| = \
                 {:.3e} /bohr, Σ w δf = {:+.3e}, δμ spread {:.3e}, closed-form defect {:.3e}, \
                 max |Im δρ_nn| = {:.3e}; {} diagonal unknowns, D_F = {:.3} Eh⁻¹",
                occupation.delta_mu,
                occupation.max_delta_f,
                occupation.electron_defect,
                occupation.delta_mu_spread,
                occupation.closed_form_defect,
                occupation.max_imaginary_diagonal,
                occupation.diagonal_unknowns,
                occupation.fermi_dos
            );
        }
        worst_acoustic_delta_mu = worst_acoustic_delta_mu.max(acoustic.abs());
    }
    println!(
        "metallic DFPT gate 3 (q = 0) verdict: largest |δμ| = {largest_delta_mu:.3e} Eh/bohr, largest \
         |δf| = {largest_delta_f:.3e} /bohr over {diagonal_unknowns} diagonal unknowns; worst \
         Σ w δf = {worst_electron_defect:.3e}, worst δμ spread {worst_spread:.3e}, worst \
         closed-form defect {worst_closed_form:.3e}, worst |Im δρ_nn| = {worst_imaginary:.3e}, \
         worst acoustic Σ_κ δμ = {worst_acoustic_delta_mu:.3e}"
    );
    assert!(
        diagonal_unknowns >= partial,
        "NON-VACUITY: {diagonal_unknowns} diagonal unknowns against {partial} partial bands"
    );
    assert!(
        largest_delta_f > 1.0e-3,
        "NON-VACUITY: max |δf| = {largest_delta_f:.3e} — the occupations do not respond"
    );
    assert!(
        largest_delta_mu > 1.0e-4,
        "NON-VACUITY: the Fermi level never moves (largest |δμ| = {largest_delta_mu:.3e} \
         Eh/bohr), so the δN = 0 constraint is not being exercised on this fixture"
    );
    assert!(
        worst_electron_defect <= 1.0e-10 * largest_delta_f,
        "gate 3: Σ w δf = {worst_electron_defect:.3e} on the converged δρ (max |δf| = \
         {largest_delta_f:.3e}) — the electron count is not conserved"
    );
    // The per-band identity (17.15) in two weightings. The Θ-WEIGHTED form,
    // `|δf_n + Θ_nn(δε_n − δμ)|` (the closed-form defect), is the statement
    // about the occupations and is held to 1e-6 of max |δf| (measured 6e-10).
    // The UNWEIGHTED spread `|δf_n/Θ_nn + δε_n − δμ|` is the same residual
    // divided by Θ_nn, and the diagonal slots of a metal span nine orders of
    // stiffness: on a band 23 kT from μ, 1/Θ ≈ 5e7 turns a δf error at
    // round-off into a 1e-8 Eh/bohr spread (measured 4.2e-8 on this fixture
    // against |δμ| = 1.2e-2 — the same amplification the solver's convergence
    // measure exists for). It is reported and bounded loosely, not read as a
    // convergence estimate.
    assert!(
        worst_spread <= 1.0e-4 * largest_delta_mu,
        "gate 3: δf_n/Θ_nn + δε_n is not the same number for every partial band — spread \
         {worst_spread:.3e} against |δμ| = {largest_delta_mu:.3e} (17.15)"
    );
    assert!(
        worst_closed_form <= 1.0e-6 * largest_delta_f,
        "gate 3: the CG diagonal and the closed form δf = −Θ(δε − δμ) disagree by \
         {worst_closed_form:.3e} against max |δf| = {largest_delta_f:.3e}"
    );
    assert!(
        worst_imaginary <= 1.0e-9 * largest_delta_f,
        "gate 3: the occupation unknowns grew an imaginary part of {worst_imaginary:.3e}"
    );
    // Measured 4.8e-15 against |δμ| = 1.2e-2: the acoustic right-hand side is
    // identically zero (§17.6), so this is round-off, and the bar says so.
    assert!(
        worst_acoustic_delta_mu <= 1.0e-9 * largest_delta_mu,
        "theory §17.6: the acoustic pattern must not shift the Fermi level, but Σ_κ δμ = \
         {worst_acoustic_delta_mu:.3e} against a single-atom |δμ| of {largest_delta_mu:.3e}"
    );

    // ---- q = ½: nothing to respond, exactly ----------------------------------
    let half = metallic_responses(&mut inputs, [0.5, 0.0, 0.0], &config);
    for (dof, response) in half.iter().enumerate() {
        assert!(
            response.solution.converged,
            "the q = ½ solve of dof {dof} did not converge"
        );
        let occupation = response.occupation.expect("metallic diagnostics");
        assert_eq!(
            occupation.diagonal_unknowns, 0,
            "theory (17.6): a q ≠ 0 perturbation has no diagonal, dof {dof} carries {} unknowns",
            occupation.diagonal_unknowns
        );
        assert_eq!(
            occupation.delta_mu.to_bits(),
            0.0f64.to_bits(),
            "δμ must be EXACTLY 0 off Γ"
        );
        assert_eq!(
            occupation.max_delta_f.to_bits(),
            0.0f64.to_bits(),
            "δf must be EXACTLY 0 off Γ"
        );
        assert_eq!(occupation.electron_defect.to_bits(), 0.0f64.to_bits());
    }
    println!(
        "metallic DFPT gate 3 (q = ½): {} solves on the same metal (D_F = {fermi_dos:.3} Eh⁻¹ in the \
         ground state) — 0 diagonal unknowns, δμ = 0 and δf = 0 EXACTLY, by theory (17.6)",
        half.len()
    );
}

// ---------------------------------------------------------------------------
// Gates 1 and 2: the reduction to the integer path, BITWISE
// ---------------------------------------------------------------------------

#[derive(Default)]
struct AmplitudeComparison {
    ulps: u64,
    gap: f64,
    scale: f64,
    thermal_slots: usize,
    thermal_response: f64,
}

impl AmplitudeComparison {
    fn compare(
        &mut self,
        cold: &faer::Mat<c64>,
        cold_bands: (&[usize], &[usize]),
        hot: &faer::Mat<c64>,
        hot_bands: (&[usize], &[usize]),
        weight: f64,
    ) {
        let (cold_rows, cold_cols) = cold_bands;
        let (hot_rows, hot_cols) = hot_bands;
        assert_eq!(
            (cold.nrows(), cold.ncols()),
            (cold_rows.len(), cold_cols.len())
        );
        assert_eq!((hot.nrows(), hot.ncols()), (hot_rows.len(), hot_cols.len()));
        assert!(
            cold_rows
                .iter()
                .all(|row| hot_rows.binary_search(row).is_ok())
        );
        assert!(
            cold_cols
                .iter()
                .all(|col| hot_cols.binary_search(col).is_ok())
        );
        for (i, band_row) in hot_rows.iter().enumerate() {
            for (j, band_col) in hot_cols.iter().enumerate() {
                let value = hot[(i, j)];
                let expected = match (
                    cold_rows.binary_search(band_row),
                    cold_cols.binary_search(band_col),
                ) {
                    (Ok(row), Ok(col)) => {
                        let u = cold[(row, col)];
                        c64::new(weight * u.re, weight * u.im)
                    }
                    _ => {
                        self.thermal_slots += 1;
                        self.thermal_response = self.thermal_response.max(value.norm());
                        c64::new(0.0, 0.0)
                    }
                };
                self.ulps = self
                    .ulps
                    .max(expected.re.to_bits().abs_diff(value.re.to_bits()));
                self.ulps = self
                    .ulps
                    .max(expected.im.to_bits().abs_diff(value.im.to_bits()));
                self.gap = self.gap.max((expected - value).norm());
                self.scale = self.scale.max(value.norm());
            }
        }
    }
}

/// Solve one `(κ, β)` at `q` through both loops of the SAME state and kernel:
/// the integer amplitude loop and the metallic `δρ` loop.
fn both_loops(
    inputs: &mut DynmatQInputs,
    kt: f64,
    q: [f64; 3],
    config: &ResponseSolverConfig,
) -> (QResponse, QResponse, f64, AmplitudeComparison) {
    let replication = inputs.replication();
    let molecule = inputs.supercell.molecule.clone();
    let scf_options = inputs.options.clone();
    let kernel = RouteBKernel::build(
        &mut inputs.state,
        &molecule,
        replication,
        &scf_options,
        &inputs.ground,
        q,
    )
    .expect("q-phased kernel");
    // Both ground states are rebuilt from the SAME converged state, after the
    // same kernel build, so they differ in NOTHING but the filling.
    let integer = BlochGroundState::from_supercell_state(
        &inputs.state,
        &inputs.supercell.molecule,
        inputs.replication(),
    )
    .expect("integer-filled Bloch state");
    let smeared = BlochGroundState::from_supercell_state(
        &inputs.state,
        &inputs.supercell.molecule,
        inputs.replication(),
    )
    .expect("Bloch state")
    .with_electronic_temperature(kt)
    .expect("Fermi filling");
    // How far the fixture is from the saturation regime of theory §17.8.
    let mut worst_defect = 0.0f64;
    for index in 0..smeared.kpoints().len() {
        let cold = integer.occupations_at(index).expect("integer occupations");
        let hot = smeared.occupations_at(index).expect("smeared occupations");
        for (a, b) in cold.iter().zip(hot.iter()) {
            worst_defect = worst_defect.max((a - b).abs());
        }
    }
    let perturbation = inputs.perturbation(0, 0, q).expect("perturbation");
    let cold_solver = QResponseSolver::new(&integer, &kernel, q).expect("integer solver");
    let hot_solver = QResponseSolver::new(&smeared, &kernel, q).expect("metallic solver");
    let cold = cold_solver
        .solve(&perturbation, config)
        .expect("integer solve");
    let hot = hot_solver
        .solve(&perturbation, config)
        .expect("metallic solve");

    // A partly filled band is both occupied and virtual. It inserts rows
    // and columns into the packed rectangles, so the same (k, band) pair
    // need not have the same storage offset in the two layouts.
    let mut comparison = AmplitudeComparison::default();
    let cold_pairs = &cold_solver.pairs().system().pairs[0];
    let hot_pairs = &hot_solver.pairs().system().pairs[0];
    for ((a, ca), (b, cb)) in cold_pairs
        .iter()
        .zip(&cold.amplitudes.blocks[0])
        .zip(hot_pairs.iter().zip(&hot.amplitudes.blocks[0]))
    {
        comparison.compare(
            &ca.resonant,
            (a.left.virtuals(), a.right.occupied()),
            &cb.resonant,
            (b.left.virtuals(), b.right.occupied()),
            2.0,
        );
        match (&ca.antiresonant, &cb.antiresonant) {
            (Some(ca), Some(cb)) => comparison.compare(
                ca,
                (a.left.occupied(), a.right.virtuals()),
                cb,
                (b.left.occupied(), b.right.virtuals()),
                -2.0,
            ),
            (None, None) => {}
            _ => panic!("the two solvers disagree on the antiresonant representation at q={q:?}"),
        }
    }
    (cold, hot, worst_defect, comparison)
}

/// `(worst ulp gap, worst absolute gap, largest entry of `a`)` over two
/// complex block stacks.
fn worst_bit_gap(a: &[faer::mat::Mat<c64>], b: &[faer::mat::Mat<c64>]) -> (u64, f64, f64) {
    let mut ulps = 0u64;
    let mut absolute = 0.0f64;
    let mut scale = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                ulps = ulps.max(x[(i, j)].re.to_bits().abs_diff(y[(i, j)].re.to_bits()));
                ulps = ulps.max(x[(i, j)].im.to_bits().abs_diff(y[(i, j)].im.to_bits()));
                absolute = absolute.max((x[(i, j)] - y[(i, j)]).norm());
                scale = scale.max(x[(i, j)].norm());
            }
        }
    }
    (ulps, absolute, scale)
}

/// The conformance gate of theory §2, in the `δρ` variable (theory §17.5):
/// `⟨X, AY⟩_w = ⟨AX, Y⟩_w` and `⟨X, AX⟩_w > 0` for the metallic operator
/// `A = Θ⁻¹ + K̃`, on the SUBSPACE the `δN = 0` projector defines.
///
/// This is the property that makes PCG applicable at all, and it is the one
/// the multiplicity factor of `QPairSystem::plain_inner` exists for — at
/// `q = 0` an off-diagonal slot stands for two matrix elements of `δρ` and a
/// diagonal one for a single occupation, and weighting them equally breaks the
/// symmetry by exactly a factor of two on the diagonal↔off-diagonal coupling.
#[test]
fn the_metallic_operator_is_self_adjoint_and_positive_in_the_plain_metric() {
    let calc = calculator();
    let primitive = dimerized_lithium_chain();
    let replication = [2usize, 1, 1];
    let options = metallic_options(METAL_KT);
    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("metallic DFPT inputs");
    let (fermi_dos, partial, _, _) =
        report_state(&inputs.ground, "metallic DFPT conformance fixture");
    assert!(
        fermi_dos > 1.0 && partial >= 2,
        "NON-VACUITY: D_F = {fermi_dos:.3e}"
    );

    for q in [[0.0f64, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let replication = inputs.replication();
        let molecule = inputs.supercell.molecule.clone();
        let scf_options = inputs.options.clone();
        let kernel = RouteBKernel::build(
            &mut inputs.state,
            &molecule,
            replication,
            &scf_options,
            &inputs.ground,
            q,
        )
        .expect("q-phased kernel");
        let solver = QResponseSolver::new(&inputs.ground, &kernel, q).expect("solver");
        let pairs = solver.pairs();
        let apply = |x: &gxtb_rs::response::solver::Amplitude<c64>| {
            let mut closure =
                |density: &gxtb_rs::response::solver::Density<c64>| kernel.apply(density);
            pairs.metal_operator_apply(&mut closure, x).expect("A x")
        };
        // The two probes are SOLUTIONS — the converged `δρ` of two different
        // phonon perturbations. A synthetic probe would have to be placed in
        // the q-symmetric sector by hand (and its diagonal slots are
        // occupations, which are real and even in `k`); a solution is in that
        // sector because it came out of the kernel, and it is in the `δN = 0`
        // subspace because the projector put it there. Nothing about the
        // identity below needs the probes to be physical, only legal.
        let probes: Vec<_> = [0usize, 1]
            .into_iter()
            .map(|atom| {
                let perturbation = inputs.perturbation(atom, 0, q).expect("perturbation");
                solver
                    .solve(&perturbation, &ResponseSolverConfig::default())
                    .expect("metallic solve")
                    .amplitudes
            })
            .collect();
        let ax = apply(&probes[0]);
        let ay = apply(&probes[1]);
        let x_ay = pairs.plain_inner(&probes[0], &ay).expect("⟨X, AY⟩");
        let ax_y = pairs.plain_inner(&ax, &probes[1]).expect("⟨AX, Y⟩");
        let norm_x = pairs.plain_norm(&probes[0]).expect("‖X‖");
        let norm_y = pairs.plain_norm(&probes[1]).expect("‖Y‖");
        let curvature_x = pairs.plain_inner(&probes[0], &ax).expect("⟨X, AX⟩");
        let curvature_y = pairs.plain_inner(&probes[1], &ay).expect("⟨Y, AY⟩");
        let asymmetry = (x_ay - ax_y).abs();
        println!(
            "metallic DFPT conformance q = {q:?}: ⟨X,AY⟩ = {x_ay:.12e}, ⟨AX,Y⟩ = {ax_y:.12e}, |Δ| = \
             {asymmetry:.3e} against ‖X‖‖Y‖ = {:.3e} (relative {:.3e}); curvatures {curvature_x:.6e}, \
             {curvature_y:.6e}",
            norm_x * norm_y,
            asymmetry / (norm_x * norm_y)
        );
        assert!(x_ay.abs() > 1.0e-8, "vacuous pairing at q = {q:?}");
        assert!(
            asymmetry <= 1.0e-9 * norm_x * norm_y,
            "Θ⁻¹ + K̃ is not self-adjoint in the plain BZ metric at q = {q:?}: {asymmetry:.3e}"
        );
        assert!(
            curvature_x > 0.0 && curvature_y > 0.0,
            "indefinite curvature at q = {q:?}: {curvature_x:.3e}, {curvature_y:.3e}"
        );
    }
}

/// **Gates 1 and 2** (theory §17.7/§17.8): on a GAPPED state the metallic
/// `δρ` loop reproduces the integer amplitude loop — `δρ = f_max·U`, and the
/// same `P^b`, `W^b` — at `q = 0` and at `q = ½`, where the antiresonant
/// block exists. Two regimes, each decided by a MEASURED number:
///
/// - **saturated** (the worst occupation defect against the aufbau filling is
///   exactly `0`): every active pair is a `saturated_pair`, `1/Θ = Δε/f_max`
///   is an exact power-of-two scaling, and the claim is EXACTNESS — compared
///   with `to_bits()`, because a tolerance would hide a real divergence behind
///   a threshold;
/// - **continuity** (a nonzero defect `≈ f_max e^{−G/2kT}`): the two loops are
///   different floating-point paths through the same equations and differ by
///   the defect times the response, plus round-off. The gaps are bounded by
///   `100·(defect + ε_mach)` times the scale of the object, with the measured
///   ratio reported.
///
/// The LiH chain's gap is about `3 eV`, so `kT = 1e-4 Eh` is saturated and
/// the user's `0.05`–`0.1 eV` window is the continuity regime (§17.8's
/// `G > 74.9 kT` threshold is `3.7`–`7.5 eV` there). Both regimes must be
/// visited, or the test is vacuous on one of its two claims.
#[test]
fn the_metallic_loop_reduces_to_the_integer_loop_on_a_gapped_state() {
    let calc = calculator();
    let primitive = lithium_hydride_chain();
    let replication = [2usize, 1, 1];
    // The SCF is COLD: the fillings below are installed on one and the same
    // converged state, so nothing but the filling can differ.
    let options = GeneratedScfOptions::default();
    let config = ResponseSolverConfig::default();
    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs for the gapped control");

    let mut saturated_points = 0usize;
    let mut continuity_points = 0usize;
    let mut saw_extra_thermal_response = false;
    for kt in [1.0e-4f64, 0.05 * EV, 0.1 * EV] {
        for q in [[0.0f64, 0.0, 0.0], [0.5, 0.0, 0.0]] {
            let (cold, hot, occupation_defect, amplitude) = both_loops(&mut inputs, kt, q, &config);
            let AmplitudeComparison {
                ulps: amplitude_ulps,
                gap: amplitude_gap,
                scale: amplitude_scale,
                thermal_slots,
                thermal_response,
            } = amplitude;
            saw_extra_thermal_response |= thermal_slots != 0 && thermal_response > 0.0;
            let (density_ulps, density_gap, density_scale) =
                worst_bit_gap(&cold.density, &hot.density);
            let (weighted_ulps, weighted_gap, weighted_scale) =
                worst_bit_gap(&cold.energy_weighted, &hot.energy_weighted);
            let occupation = hot
                .occupation
                .expect("the metallic path reports diagnostics");
            let saturated = occupation_defect == 0.0;
            println!(
                "metallic DFPT gates 1/2 [{}]: kT = {kt:.3e} Eh ({:.4} eV), q = {q:?} — worst occupation \
                 defect {occupation_defect:.3e}; |2U − δρ| = {amplitude_ulps} ulp / \
                 {amplitude_gap:.3e} (‖δρ‖ = {amplitude_scale:.3e}), |P^b| gap {density_ulps} ulp / \
                 {density_gap:.3e} (scale {density_scale:.3e}), |W^b| gap {weighted_ulps} ulp / \
                 {weighted_gap:.3e} (scale {weighted_scale:.3e}); D_F = {:.3e} Eh⁻¹, max |δf| = \
                 {:.3e}, {} diagonal unknowns; CG {} vs {} iterations; \
                 {thermal_slots} thermal-only slots, max {thermal_response:.3e}",
                if saturated { "saturated" } else { "continuity" },
                kt / EV,
                occupation.fermi_dos,
                occupation.max_delta_f,
                occupation.diagonal_unknowns,
                cold.solution.iterations,
                hot.solution.iterations
            );
            assert!(
                amplitude_scale > 1.0e-6,
                "vacuous comparison: the amplitudes are {amplitude_scale:.3e}"
            );
            assert!(cold.solution.converged && hot.solution.converged);
            if saturated {
                saturated_points += 1;
                assert_eq!(thermal_slots, 0);
                assert_eq!(
                    occupation.diagonal_unknowns, 0,
                    "a saturated gapped state must have NO diagonal unknowns"
                );
                assert_eq!(
                    occupation.max_delta_f, 0.0,
                    "δf must be identically zero when saturated"
                );
                assert_eq!(
                    amplitude_ulps, 0,
                    "theory §17.7: δρ must be f_max·U BITWISE (IEEE-754 scaling by a power of two \
                     is exact), got {amplitude_ulps} ulp at kT = {kt:.3e}, q = {q:?}"
                );
                assert_eq!(
                    density_ulps, 0,
                    "P^b must be bitwise identical between the two loops, got {density_ulps} ulp \
                     ({density_gap:.3e} absolute)"
                );
                assert_eq!(
                    weighted_ulps, 0,
                    "W^b must be bitwise identical between the two loops, got {weighted_ulps} ulp \
                     ({weighted_gap:.3e} absolute)"
                );
                assert_eq!(
                    cold.solution.iterations, hot.solution.iterations,
                    "the two loops must take the same number of CG steps"
                );
            } else {
                continuity_points += 1;
                // Theory §17.8: exponentially small and MEASURABLE. The bound
                // is the defect (and, at q = 0, the occupation response it
                // produces) times the scale of each object, with round-off.
                let bound = 100.0 * (occupation_defect.max(occupation.max_delta_f) + f64::EPSILON);
                assert!(
                    amplitude_gap <= bound * amplitude_scale.max(1.0),
                    "continuity regime: |2U − δρ| = {amplitude_gap:.3e} exceeds \
                     {bound:.3e} × ‖δρ‖ at kT = {kt:.3e}, q = {q:?}"
                );
                assert!(
                    density_gap <= bound * density_scale.max(1.0),
                    "continuity regime: the P^b gap {density_gap:.3e} exceeds {bound:.3e} × scale \
                     at kT = {kt:.3e}, q = {q:?}"
                );
                assert!(
                    weighted_gap <= bound * weighted_scale.max(1.0),
                    "continuity regime: the W^b gap {weighted_gap:.3e} exceeds {bound:.3e} × scale \
                     at kT = {kt:.3e}, q = {q:?}"
                );
                if q.iter().all(|c| *c == 0.0) {
                    assert!(
                        occupation.electron_defect.abs() <= 1.0e-12,
                        "gate 3 on the gapped control: Σ w δf = {:.3e}",
                        occupation.electron_defect
                    );
                } else {
                    assert_eq!(occupation.diagonal_unknowns, 0);
                }
            }
        }
    }
    assert!(
        saturated_points > 0,
        "NON-VACUITY: no kT reached the saturated (bitwise) regime"
    );
    assert!(
        continuity_points > 0,
        "NON-VACUITY: no kT reached the continuity regime"
    );
    assert!(saw_extra_thermal_response);
}

// ---------------------------------------------------------------------------
// Gate 5: the force is −dA/dR, not −dE/dR
// ---------------------------------------------------------------------------

/// **Gate 5** (theory §17.2): the force with the Fermi-weighted `W` of (17.3)
/// is `−dA/dR` with `A = E − T·S_el`, and a finite difference of `E` misses it
/// by `Σ_nk w_k (ε_nk − μ) f^λ_nk` (17.4) — a defect that is invisible as
/// `kT → 0` and GROWS with temperature, which is why the gate sweeps two.
///
/// # What this gate found, and what it asserts now
///
/// Theory §17.2 says "nothing in the gradient changes", meaning the frozen-
/// occupation Hellmann–Feynman + Pulay expression with the SCF's fractional
/// `f` in BOTH `P` and `W`. When this gate first ran the crate's
/// production gradient had the fractional `P` but rebuilt `W` from the
/// converged Fock with the AUFBAU filling (`hessian_energy_weighted_density`),
/// at every `kT`: a `7.0e-3 Eh/bohr` miss on a `7.4e-3` force, closed by
/// re-evaluating the Pulay term with `fermi_energy_weighted_density` and
/// nothing else. That fix landed in `src/hessian/energy_response.rs` on
/// (`ElectronicState::electronic_kt`, gated in
/// `tests/metallic_gradient.rs`), so the two forces are now the SAME number
/// and this gate asserts it: the production force must close `−dA/dR` on its
/// own, and its Pulay correction `Tr((W_Fermi − W_aufbau-route) ∂S/∂R)` —
/// which is what the gate used to need — must be round-off.
#[test]
fn the_metallic_force_is_the_free_energy_derivative_not_the_energy_derivative() {
    let calc = calculator();
    let supercell =
        gxtb_rs::phonon::supercell::build_supercell(&dimerized_lithium_chain(), [2usize, 1, 1])
            .expect("supercell")
            .molecule;
    let step = FD_STEP;
    let mut previous_energy_defect = 0.0f64;
    for kt in [0.005f64, 0.02] {
        let reference = metallic_point(&calc, &supercell, kt);
        let entropy = reference.free_energy - reference.energy;
        let energy_only = tightened(metallic_options(kt));
        let mut worst_free = 0.0f64;
        let mut worst_production = 0.0f64;
        let mut worst_correction = 0.0f64;
        let mut worst_energy = 0.0f64;
        let mut worst_force = 0.0f64;
        for atom in 0..supercell.len() {
            let axis = 0usize;
            let mut plus = supercell.atoms().to_vec();
            plus[atom].position[axis] += step;
            let mut minus = supercell.atoms().to_vec();
            minus[atom].position[axis] -= step;
            let displaced = |atoms: Vec<Atom>| -> (f64, f64) {
                let molecule = Molecule::new(atoms, supercell.total_charge())
                    .expect("displaced molecule")
                    .with_cell(supercell.cell().expect("cell").clone());
                let point = calc
                    .calculate_with_generated_scf(&molecule, energy_only.clone())
                    .expect("displaced SCF");
                (point.energy.free_energy(), point.energy.total())
            };
            let (a_plus, e_plus) = displaced(plus);
            let (a_minus, e_minus) = displaced(minus);
            let force_free = -(a_plus - a_minus) / (2.0 * step);
            let force_energy = -(e_plus - e_minus) / (2.0 * step);
            let production = reference.production[atom][axis];
            let analytic = reference.fermi_weighted[atom][axis];
            worst_free = worst_free.max((analytic - force_free).abs());
            worst_production = worst_production.max((production - force_free).abs());
            worst_correction = worst_correction.max((production - analytic).abs());
            worst_energy = worst_energy.max((analytic - force_energy).abs());
            worst_force = worst_force.max(analytic.abs());
        }
        println!(
            "metallic DFPT gate 5: kT = {kt:.4} Eh ({:.3} eV), −T·S_el = {entropy:.6e} Eh, max |F| = \
             {worst_force:.4e} Eh/bohr — |F(W_Fermi) − (−dA/dR)_FD| = {worst_free:.3e}, \
             |F(W_Fermi) − (−dE/dR)_FD| = {worst_energy:.3e} (the (17.4) defect); the PRODUCTION \
             force misses −dA/dR by {worst_production:.3e} and differs from F(W_Fermi) by \
             {worst_correction:.3e} (the Pulay correction, round-off)",
            kt / EV
        );
        // Non-vacuity is RELATIVE: the agreement must be resolved against the
        // force by three decades. The dimerized chain sits near its equilibrium
        // along x, so the correct force is a few 1e-4 Eh/bohr (the 7.4e-3 the
        // aufbau W produced was the wrong one); what makes the gate say
        // something is the 1e4 between that and the finite-difference floor,
        // and the 1e5 between the floor and the (17.4) defect.
        assert!(
            worst_force > 1.0e-4 && worst_force > 1.0e3 * worst_free.max(1.0e-12),
            "NON-VACUITY: the forces are {worst_force:.3e} Eh/bohr against an agreement of \
             {worst_free:.3e} — not resolved"
        );
        assert!(
            entropy < -1.0e-4,
            "NON-VACUITY: the entropy term is {entropy:.3e} Eh — the state is not smeared"
        );
        assert!(
            worst_free <= 1.0e-6,
            "the metallic force with the Fermi-weighted W is not −dA/dR: it misses the finite \
             difference of the FREE ENERGY by {worst_free:.3e} Eh/bohr"
        );
        assert!(
            worst_energy > 20.0 * worst_free.max(1.0e-12),
            "NON-VACUITY: differencing E instead of A must MISS — it agrees to {worst_energy:.3e} \
             against {worst_free:.3e}, so this fixture cannot tell A from E and the gate proves \
             nothing"
        );
        assert!(
            worst_energy > previous_energy_defect,
            "the (17.4) defect must GROW with temperature: {worst_energy:.3e} at kT = {kt} is not \
             above {previous_energy_defect:.3e} at the previous temperature"
        );
        // The production gradient is −dA/dR on its own (fixed in
        // `hessian_energy_weighted_density`; this is the outside view of that
        // fix), and the Fermi-W correction this gate used to need is round-off:
        // the two `W` builders (`scf::fermi_energy_weighted_density` and
        // `dfpt::dynmat_q::fermi_energy_weighted_density`) differ only in
        // accumulation order.
        assert!(
            worst_production <= 1.0e-6,
            "the PRODUCTION force at kT = {kt} Eh is not −dA/dR: it misses the finite difference \
             of the free energy by {worst_production:.3e} Eh/bohr (the Fermi-W force misses by \
             {worst_free:.3e}) — `hessian_energy_weighted_density` has stopped carrying the \
             Fermi-weighted W (the finding of this gate has come back)"
        );
        assert!(
            worst_correction <= 1.0e-10,
            "the production force and the Fermi-W force differ by {worst_correction:.3e} Eh/bohr \
             at kT = {kt} Eh; the two W builders should differ only in accumulation order"
        );
        previous_energy_defect = worst_energy;
    }
}
