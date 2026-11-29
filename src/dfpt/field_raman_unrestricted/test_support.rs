// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Open-shell test support of the periodic Raman gates: the per-spin
//! displacement legs on the two-spin stack, the open-shell grid residue
//! (30.13) summed over the channels, and the Γ-torus value gate behind the
//! public open-shell entry (the audit-F1 gate, theory §30.10 gate 8).

use faer::c64;

use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{self, Amplitude, Density};

use super::super::dk_sternheimer::mo_project;
use super::super::field_beta_unrestricted::{SolvedLegsUnrestricted, solve_legs};
use super::super::field_raman::test_support::{
    CMat, DisplacementLeg, FD_STEP_CAP, FD_STEP_FLOOR, crossing_margin, displaced,
    grid_residue_channel, richardson3x3, state, steps, tie_margin, tight_solver,
};
use super::super::field_raman::{StackGeometry, displacement_cells};
use super::super::field_unrestricted::{
    SpinDisplacementColumns, UnrestrictedFieldStack, spin_amplitude_blocks,
    unrestricted_dielectric_response,
};

/// The two per-spin displacement legs of one primitive coordinate on the
/// two-spin stack (the open-shell Born solve, written again test-side), with
/// each channel's minimum-image families of its interpolant.
pub(in crate::dfpt) fn displacement_legs_open(
    stack: &UnrestrictedFieldStack,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    fock_cells: [&[Matrix]; 2],
    overlap_cells: &[Matrix],
) -> [DisplacementLeg; 2] {
    let weight = stack.weight;
    let mut fock_mo: Vec<Vec<CMat>> = Vec::new();
    let mut overlap_mo: Vec<Vec<CMat>> = Vec::new();
    let mut metric: Vec<Vec<CMat>> = Vec::new();
    for (spin, channel) in stack.channels.iter().enumerate() {
        let occupied = channel.occupied;
        let (mut fs, mut ss, mut ms) = (Vec::new(), Vec::new(), Vec::new());
        for (index, derivative) in channel.derivatives.iter().enumerate() {
            let k = stack.kpoints_cartesian[index];
            let c = &derivative.coefficients;
            let f = mo_project(
                c,
                &bloch_matrix(fock_cells[spin], &stack.cell_translations, k).expect("F"),
            )
            .expect("MO F");
            let s = mo_project(
                c,
                &bloch_matrix(overlap_cells, &stack.cell_translations, k).expect("S"),
            )
            .expect("MO S");
            // P^{S,u}_σ(k) = w_k C_o(−𝔰_oo)C_oᴴ (f = 1).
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
                    block[(mu, nu)] = acc * (-weight);
                }
            }
            fs.push(f);
            ss.push(s);
            ms.push(block);
        }
        fock_mo.push(fs);
        overlap_mo.push(ss);
        metric.push(ms);
    }
    let mut probe = 0.0f64;
    let kernel_image = stack
        .apply_kernel(
            generated,
            options,
            &Density {
                spin: metric.clone(),
            },
            &mut probe,
            "test: open-shell metric density",
        )
        .expect("metric kernel");
    let mut rhs_blocks = Vec::new();
    for (spin, channel) in stack.channels.iter().enumerate() {
        let kernel_blocks = kernel_image.k_blocks(spin).expect("k blocks");
        let mut rhs_per_k = Vec::new();
        for (index, derivative) in channel.derivatives.iter().enumerate() {
            let k_mo = mo_project(&derivative.coefficients, &kernel_blocks[index]).expect("MO K");
            let bands = derivative.bands();
            let mut block = CMat::zeros(bands, bands);
            for m in 0..bands {
                for n in 0..bands {
                    block[(m, n)] = fock_mo[spin][index][(m, n)] + k_mo[(m, n)]
                        - overlap_mo[spin][index][(m, n)] * derivative.energies[n];
                }
            }
            rhs_per_k.push(block);
        }
        rhs_blocks.push(
            spin_amplitude_blocks(&stack.system, spin, &rhs_per_k, -1.0).expect("rhs blocks"),
        );
    }
    let rhs = Amplitude { blocks: rhs_blocks };
    let solution = {
        let probe = &mut probe;
        let mut kernel = |density: &Density<c64>| {
            stack.apply_kernel(
                generated,
                options,
                density,
                probe,
                "test: open-shell u solve",
            )
        };
        solver::solve(&stack.system, &mut kernel, &rhs, "test u (UHF)", config).expect("solve")
    };
    assert!(
        solution.converged,
        "the open-shell test displacement solve did not converge"
    );
    let solved = solver::delta_density(&stack.system, &solution.amplitudes).expect("δP");
    // The FULL first-order density per channel (metric + solved).
    let mut totals = Vec::with_capacity(2);
    for (spin, metric_spin) in metric.iter().enumerate() {
        let solved_blocks = solved.k_blocks(spin).expect("k blocks");
        let total: Vec<CMat> = metric_spin
            .iter()
            .zip(solved_blocks.iter())
            .map(|(m, s)| {
                let mut out = m.clone();
                for i in 0..out.nrows() {
                    for j in 0..out.ncols() {
                        out[(i, j)] += s[(i, j)];
                    }
                }
                out
            })
            .collect();
        totals.push(total);
    }
    let total = Density { spin: totals };
    let alpha_super = stack
        .supercell_density(&total, 0, &mut probe, "test: open-shell P^(u) α")
        .expect("supercell P^(u) α");
    let beta_super = stack
        .supercell_density(&total, 1, &mut probe, "test: open-shell P^(u) β")
        .expect("supercell P^(u) β");
    let (image_alpha, image_beta) = ucphf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options,
        &stack.base_alpha,
        &stack.base_beta,
        &alpha_super,
        &beta_super,
    )
    .expect("K^(u)");
    let images = [image_alpha, image_beta];
    std::array::from_fn(|spin| {
        let channel = &stack.channels[spin];
        let blocks = stack
            .working_image_blocks(&images[spin])
            .expect("image blocks");
        let family: Vec<Matrix> = fock_cells[spin]
            .iter()
            .zip(blocks.iter())
            .map(|(f, k)| {
                let mut out = f.clone();
                out.add_assign(k).expect("F + K");
                out
            })
            .collect();
        let solved_spin = solution.amplitudes.blocks[spin]
            .iter()
            .map(|b| b.resonant.clone())
            .collect();
        DisplacementLeg {
            solved: solved_spin,
            fock: channel
                .images
                .relabel(&family)
                .expect("F^(u) + K^(u) images"),
            overlap: channel.images.relabel(overlap_cells).expect("S^(u) images"),
        }
    })
}

/// `α^cell` of an open-shell `primitive` on `replication`.
pub(crate) fn alpha_cell_open(
    primitive: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
) -> [[f64; 3]; 3] {
    let mut options = options.clone();
    options.include_derivative_buffers = false;
    let (mut generated, supercell) = state(primitive, replication, &options);
    let response = unrestricted_dielectric_response(
        &mut generated,
        &supercell,
        replication,
        &options,
        &tight_solver(),
        None,
    )
    .expect("open-shell α^cell");
    response.require_converged().expect("converged");
    response.polarizability
}

/// The open-shell Δ of one coordinate (theory (30.13) summed over the two
/// channels with `f = 1`).
#[allow(clippy::too_many_arguments)]
pub(in crate::dfpt) fn open_shell_residue(
    legs: &SolvedLegsUnrestricted,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    columns: &SpinDisplacementColumns,
    geometry: &StackGeometry,
    atom: usize,
    axis: usize,
) -> [[f64; 3]; 3] {
    let stack = &legs.stack;
    let (fock_alpha, overlap_cells) =
        displacement_cells(geometry, &columns.alpha, &columns.overlap, atom, axis).expect("α");
    let (fock_beta, _) =
        displacement_cells(geometry, &columns.beta, &columns.overlap, atom, axis).expect("β");
    let displacement = displacement_legs_open(
        stack,
        generated,
        options,
        config,
        [&fock_alpha, &fock_beta],
        &overlap_cells,
    );
    let mut delta = [[0.0f64; 3]; 3];
    for spin in 0..2 {
        let channel = &stack.channels[spin];
        let (part, defect) = grid_residue_channel(
            &channel.images,
            &channel.derivatives,
            channel.occupied,
            &legs.spins[spin].families,
            stack.sign,
            stack.weight,
            1.0,
            &displacement[spin],
        );
        assert!(
            defect <= 1.0e-8,
            "open-shell U^(u) interpolant defect {defect:.3e}"
        );
        for a in 0..3 {
            for b in 0..3 {
                delta[a][b] += part[a][b];
            }
        }
    }
    delta
}

/// What an open-shell grid gate measured.
pub(crate) struct OpenGateRecord {
    pub(crate) residue: f64,
    pub(crate) residual: f64,
    pub(crate) gap: f64,
    pub(crate) scale: f64,
}

/// The open-shell [R12] gate on `replication`: FD of the grid `α^cell` against
/// `tensor − Δ` for the given coordinates, `tensor` supplied by the caller
/// (the engine, or a PUBLIC entry that routes to it).
pub(crate) fn open_shell_discretization_gate(
    primitive: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    tensor: &[[[f64; 3]; 3]],
    coordinates: &[(usize, usize)],
    label: &str,
) -> OpenGateRecord {
    let calc = super::super::field_raman::test_support::calculator();
    let config = tight_solver();
    let mut with_buffers = options.clone();
    with_buffers.include_derivative_buffers = true;
    let (mut generated, supercell) = state(primitive, replication, &with_buffers);
    let legs = solve_legs(
        &mut generated,
        &supercell,
        replication,
        &with_buffers,
        &config,
        None,
    )
    .expect("open-shell legs");
    let columns = SpinDisplacementColumns::build(&calc, &generated, &supercell, &with_buffers)
        .expect("per-spin columns");
    let stack = &legs.stack;
    let primitive_atoms = supercell.len() / stack.cells;
    let ao_atom =
        super::super::field::primitive_ao_atoms(&generated, stack.nao_primitive).expect("AO atoms");
    let geometry = StackGeometry {
        weight: stack.weight,
        sign: stack.sign,
        cells: stack.cells,
        nao_primitive: stack.nao_primitive,
        primitive_atoms,
        cell_translations: &stack.cell_translations,
        kpoints_cartesian: &stack.kpoints_cartesian,
        ao_position: &stack.ao_position,
        ao_atom: &ao_atom,
        reciprocal: *stack.channels[0].working.reciprocal(),
        torus: stack.torus(),
        cell_shift: None,
    };
    let mut record = OpenGateRecord {
        residue: 0.0,
        residual: 0.0,
        gap: 0.0,
        scale: 0.0,
    };
    for &(atom, axis) in coordinates {
        let delta = open_shell_residue(
            &legs,
            &mut generated,
            &with_buffers,
            &config,
            &columns,
            &geometry,
            atom,
            axis,
        );
        let window = crossing_margin(primitive, replication, atom).min(tie_margin(
            primitive,
            replication,
            atom,
        ));
        let Some(steps) = steps(window, FD_STEP_CAP, FD_STEP_FLOOR) else {
            panic!("[{label}] ({atom}, {axis}): no crossing/tie-free window ({window:.3e} bohr)");
        };
        let analytic = tensor[3 * atom + axis];
        let scale = analytic
            .iter()
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let fd = richardson3x3(
            steps,
            |s| alpha_cell_open(&displaced(primitive, atom, axis, s), replication, options),
            1.0e-7 * scale.max(1.0),
            label,
        );
        for a in 0..3 {
            for b in 0..3 {
                record.residual = record
                    .residual
                    .max((fd[a][b] - (analytic[a][b] - delta[a][b])).abs());
                record.gap = record.gap.max((fd[a][b] - analytic[a][b]).abs());
                record.residue = record.residue.max(delta[a][b].abs());
                eprintln!(
                    "[{label}] u({atom},{axis}) α_{a}{b}: FD {:+.10e} analytic {:+.10e} Δ \
                     {:+.4e} FD−(analytic−Δ) {:+.2e}",
                    fd[a][b],
                    analytic[a][b],
                    delta[a][b],
                    fd[a][b] - (analytic[a][b] - delta[a][b])
                );
            }
        }
        record.scale = record.scale.max(scale);
        eprintln!(
            "[{label}] u({atom},{axis}): window {window:.3e}, |FD − tensor| {:.3e}, |Δ| {:.3e}, \
             |FD − (tensor − Δ)| {:.3e}",
            record.gap, record.residue, record.residual
        );
    }
    record
}
