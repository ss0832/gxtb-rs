// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! AO moment operators for the response module: the length-gauge dipole
//! matrices `⟨μ| r_κ |ν⟩` and the velocity (∇) matrices `⟨μ| ∂_κ |ν⟩`, both
//! over the SAME raw q-vSZP spherical basis the production overlap uses
//! (cartesian block → `spherical_overlap_from_cartesian`, dynamic
//! coefficients). The origin-dependent dipole uses the SCF orbital metric.
//! Conventions: `THEORY.md` §4.

use crate::error::{GxtbError, Result};
use crate::formula::{moment_cgto_multi, overlap_grad_cgto, spherical_overlap_from_cartesian};
use crate::integrals::GeneratedSccPotential;
use crate::matrix::Matrix;

const DIPOLE_POWERS: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// Length-gauge transition operators exist for an isolated molecule.
pub(super) fn transition_dipole_matrices(
    potential: &GeneratedSccPotential,
    overlap: &Matrix,
) -> Result<Option<[Matrix; 3]>> {
    if potential.molecule.cell().is_some() {
        Ok(None)
    } else {
        ao_moment_matrices_in_metric(potential, overlap, [0.0; 3]).map(Some)
    }
}

/// `⟨μ| r_κ |ν⟩` (κ = x, y, z) at the coordinate origin over the SCF basis.
/// Symmetric. Transition-density contractions are origin-independent because
/// `tr(D S) = 0`; the origin-shift identity `d(O) = d(0) − O_κ S` is asserted
/// by tests.
pub fn ao_dipole_matrices(potential: &GeneratedSccPotential) -> Result<[Matrix; 3]> {
    ao_moment_matrices(potential, [0.0; 3])
}

/// AO dipoles about an explicit origin in the potential's SCF metric.
pub(crate) fn ao_moment_matrices(
    potential: &GeneratedSccPotential,
    origin: [f64; 3],
) -> Result<[Matrix; 3]> {
    ao_moment_matrices_in_metric(potential, potential.overlap_matrix(), origin)
}

fn ao_moment_matrices_in_metric(
    potential: &GeneratedSccPotential,
    overlap: &Matrix,
    origin: [f64; 3],
) -> Result<[Matrix; 3]> {
    let shells = &potential.shells;
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    if overlap.nrows() != nao || overlap.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "transition dipole overlap metric".into(),
            expected: format!("{nao} × {nao}"),
            actual: format!("{} × {}", overlap.nrows(), overlap.ncols()),
        });
    }
    let mut matrices = [
        Matrix::zeros(nao, nao),
        Matrix::zeros(nao, nao),
        Matrix::zeros(nao, nao),
    ];
    let mut values = [0.0; 3];
    for (left_index, left) in shells.iter().enumerate() {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells.iter().skip(left_index) {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let center: [f64; 3] =
                std::array::from_fn(|axis| left.center[axis].midpoint(right.center[axis]));
            let mut cartesian: Vec<Matrix> = (0..3)
                .map(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
                .collect();
            for (row, left_function) in left_functions.iter().enumerate() {
                for (col, right_function) in right_functions.iter().enumerate() {
                    moment_cgto_multi(
                        left_function,
                        right_function,
                        center,
                        &DIPOLE_POWERS,
                        &mut values,
                    )?;
                    for (axis, &value) in values.iter().enumerate() {
                        cartesian[axis][(row, col)] = value;
                    }
                }
            }
            for (axis, cartesian_block) in cartesian.iter().enumerate() {
                let mut spherical = spherical_overlap_from_cartesian(
                    cartesian_block,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                // Shift the centered integral using the orbital metric,
                // in which occupied and virtual states are orthogonal.
                let offset = center[axis] - origin[axis];
                for row in 0..spherical.nrows() {
                    for column in 0..spherical.ncols() {
                        spherical[(row, column)] += offset
                            * overlap[(left.ao_offset + row, right.ao_offset + column)];
                    }
                }
                scatter_block(
                    &mut matrices[axis],
                    &spherical,
                    left.ao_offset,
                    right.ao_offset,
                    BlockMirror::Symmetric,
                );
            }
        }
    }
    Ok(matrices)
}

/// `⟨μ| ∂_κ |ν⟩` (κ = x, y, z) over the SCF basis. Antisymmetric
/// (`pᵀ = −p` for real AOs). Built from the bra-center overlap derivative:
/// `⟨μ| ∂_κ ν⟩ = −∂S_μν/∂B_κ = +∂S_μν/∂A_κ` (translation invariance of the
/// overlap; the per-primitive `d_center_b = −d_center_a` identity in
/// [`overlap_grad_cgto`]).
pub fn ao_velocity_matrices(potential: &GeneratedSccPotential) -> Result<[Matrix; 3]> {
    let shells = &potential.shells;
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    // Periodic (Γ-BvK) velocity operator: the folded `Σ_T ⟨μ@0|∇|ν@T⟩`
    // (periodic/THEORY.md §6). `∇` is anti-Hermitian, so
    // `Σ_T ⟨μ@0|∇|ν@T⟩ = −Σ_T ⟨ν@0|∇|μ@T⟩` over the ±T-symmetric image set —
    // the antisymmetric mirror stays exact, exactly like the band builder's
    // `M_rl(T) = M_lr(−T)ᵀ`. The home block is always included (molecular
    // limit exact); the Gaussian-decay cutoff matches the overlap fold.
    let images: Vec<[f64; 3]> = match potential.molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            VELOCITY_IMAGE_CUTOFF,
            crate::periodic::pair_margin(cell, potential.molecule.atoms()),
        )?
        .iter()
        .map(|image| image.translation)
        .collect(),
        None => vec![[0.0; 3]],
    };
    let mut matrices = [
        Matrix::zeros(nao, nao),
        Matrix::zeros(nao, nao),
        Matrix::zeros(nao, nao),
    ];
    for (left_index, left) in shells.iter().enumerate() {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells.iter().skip(left_index) {
            let n_right = right.cartesian_functions(&right.coefficients).len();
            let mut cartesian: Vec<Matrix> = (0..3)
                .map(|_| Matrix::zeros(left_functions.len(), n_right))
                .collect();
            for &t in &images {
                let shifted;
                let image_right = if t == [0.0; 3] {
                    right
                } else {
                    let mut clone = right.clone();
                    for axis in 0..3 {
                        clone.center[axis] += t[axis];
                    }
                    shifted = clone;
                    &shifted
                };
                if t != [0.0; 3] {
                    let separation: f64 = (0..3)
                        .map(|axis| {
                            let d = left.center[axis] - image_right.center[axis];
                            d * d
                        })
                        .sum::<f64>()
                        .sqrt();
                    if separation > VELOCITY_IMAGE_CUTOFF {
                        continue;
                    }
                }
                let right_functions = image_right.cartesian_functions(&image_right.coefficients);
                for (row, left_function) in left_functions.iter().enumerate() {
                    for (col, right_function) in right_functions.iter().enumerate() {
                        let gradient = overlap_grad_cgto(left_function, right_function)?;
                        for axis in 0..3 {
                            cartesian[axis][(row, col)] += gradient.d_center_a[axis];
                        }
                    }
                }
            }
            for (axis, cartesian_block) in cartesian.iter().enumerate() {
                let spherical = spherical_overlap_from_cartesian(
                    cartesian_block,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                scatter_block(
                    &mut matrices[axis],
                    &spherical,
                    left.ao_offset,
                    right.ao_offset,
                    BlockMirror::Antisymmetric,
                );
            }
        }
    }
    Ok(matrices)
}

/// Gaussian-decay cutoff (bohr) for the periodic velocity-operator image fold
/// — the same conservative bound the overlap/H0 band builder uses.
const VELOCITY_IMAGE_CUTOFF: f64 = 40.0;

enum BlockMirror {
    Symmetric,
    Antisymmetric,
}

/// Scatter a shell-pair spherical block at `(row_offset, col_offset)` and
/// mirror it across the diagonal (`+blockᵀ` symmetric / `−blockᵀ`
/// antisymmetric). Diagonal shell pairs are written once — the block itself
/// already carries the operator's (anti)symmetry.
fn scatter_block(
    target: &mut Matrix,
    block: &Matrix,
    row_offset: usize,
    col_offset: usize,
    mirror: BlockMirror,
) {
    for r in 0..block.nrows() {
        for c in 0..block.ncols() {
            target[(row_offset + r, col_offset + c)] = block[(r, c)];
        }
    }
    if row_offset != col_offset {
        let sign = match mirror {
            BlockMirror::Symmetric => 1.0,
            BlockMirror::Antisymmetric => -1.0,
        };
        for r in 0..block.nrows() {
            for c in 0..block.ncols() {
                target[(col_offset + c, row_offset + r)] = sign * block[(r, c)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn water() -> Molecule {
        // Bohr coordinates (same geometry family as the CPSCF tests).
        Molecule::new(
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
            ],
            0,
        )
        .expect("water molecule")
    }

    fn generated_water() -> (
        crate::integrals::GeneratedScfState,
        crate::integrals::GeneratedScfOptions,
    ) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        (generated, options)
    }

    /// The zero-power moment through the SAME pipeline as the dipole matrices
    /// (moment 1D integrals → spherical transform → scatter).
    fn moment_overlap(potential: &crate::integrals::GeneratedSccPotential) -> Matrix {
        let shells = &potential.shells;
        let nao = shells
            .last()
            .map(|shell| shell.ao_offset + shell.ao_count)
            .unwrap_or(0);
        let mut matrix = Matrix::zeros(nao, nao);
        let mut value = [0.0; 1];
        for (left_index, left) in shells.iter().enumerate() {
            let left_functions = left.cartesian_functions(&left.coefficients);
            for right in shells.iter().skip(left_index) {
                let right_functions = right.cartesian_functions(&right.coefficients);
                let mut cartesian = Matrix::zeros(left_functions.len(), right_functions.len());
                for (row, lf) in left_functions.iter().enumerate() {
                    for (col, rf) in right_functions.iter().enumerate() {
                        moment_cgto_multi(lf, rf, [0.0; 3], &[[0, 0, 0]], &mut value)
                            .expect("overlap moment");
                        cartesian[(row, col)] = value[0];
                    }
                }
                let spherical = spherical_overlap_from_cartesian(
                    &cartesian,
                    left.angular_momentum,
                    right.angular_momentum,
                )
                .expect("spherical block");
                scatter_block(
                    &mut matrix,
                    &spherical,
                    left.ao_offset,
                    right.ao_offset,
                    BlockMirror::Symmetric,
                );
            }
        }
        matrix
    }

    #[test]
    fn dipole_matrices_are_symmetric_and_shift_by_overlap() {
        let (generated, _) = generated_water();
        let potential = &generated.scc_potential;
        let dipole = ao_dipole_matrices(potential).expect("dipole matrices");
        let nao = generated.overlap.nrows();
        for axis in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    let asym = (dipole[axis][(mu, nu)] - dipole[axis][(nu, mu)]).abs();
                    assert!(asym < 1.0e-12, "axis {axis} ({mu},{nu}) asym {asym:e}");
                }
            }
        }
        // The origin-dependent moment must use the actual orbital metric.
        let s_moment = moment_overlap(potential);
        let origin = [30.31, -70.72, 50.55];
        let shifted = ao_moment_matrices_in_metric(potential, &generated.overlap, origin)
            .expect("shifted moments");
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    let expected = dipole[axis][(mu, nu)] - origin[axis] * generated.overlap[(mu, nu)];
                    worst = worst.max((shifted[axis][(mu, nu)] - expected).abs());
                }
            }
        }
        assert!(worst < 1.0e-12, "effective-metric origin shift error {worst:e}");
        for mu in 0..nao {
            for nu in 0..nao {
                let bridge = (s_moment[(mu, nu)] - generated.overlap[(mu, nu)]).abs();
                assert!(bridge < 1.0e-7, "S bridge ({mu},{nu}) delta {bridge:e}");
            }
        }
    }

    #[test]
    fn velocity_matrices_are_antisymmetric_and_match_ket_displacement_fd() {
        let (generated, options) = generated_water();
        let potential = &generated.scc_potential;
        let velocity = ao_velocity_matrices(potential).expect("velocity matrices");
        let nao = generated.overlap.nrows();
        for axis in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    let sum = (velocity[axis][(mu, nu)] + velocity[axis][(nu, mu)]).abs();
                    assert!(sum < 1.0e-12, "axis {axis} ({mu},{nu}) sym part {sum:e}");
                }
            }
        }
        // Independent numerical path: ⟨μ|∂_κ ν⟩ = −dS_μν/dB_κ from central
        // differences of the overlap with the WHOLE MOLECULE'S KET SIDE
        // displaced. Displacing every atom (rigid translation of the ket basis
        // only) sidesteps the q-vSZP coefficient response: coefficients are
        // functions of (q_EEQ, CN), both translation-invariant, so the clone
        // below keeps them frozen by construction.
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 2.0e-4;
        let displaced_overlap = |axis: usize, sign: f64| -> Matrix {
            let mut atoms = water().atoms().to_vec();
            for atom in atoms.iter_mut() {
                atom.position[axis] += sign * h;
            }
            let shifted = Molecule::new(atoms, 0).expect("shifted molecule");
            let displaced = calculator
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced state");
            // Overlap between the ORIGINAL bra basis and the DISPLACED ket
            // basis: mixed-basis blocks via the moment machinery with power 0.
            let mut mixed = Matrix::zeros(nao, nao);
            let mut value = [0.0; 1];
            for left in potential.shells.iter() {
                let left_functions = left.cartesian_functions(&left.coefficients);
                for right in displaced.scc_potential.shells.iter() {
                    let right_functions = right.cartesian_functions(&right.coefficients);
                    let mut cartesian = Matrix::zeros(left_functions.len(), right_functions.len());
                    for (row, lf) in left_functions.iter().enumerate() {
                        for (col, rf) in right_functions.iter().enumerate() {
                            moment_cgto_multi(lf, rf, [0.0; 3], &[[0, 0, 0]], &mut value)
                                .expect("overlap moment");
                            cartesian[(row, col)] = value[0];
                        }
                    }
                    let spherical = spherical_overlap_from_cartesian(
                        &cartesian,
                        left.angular_momentum,
                        right.angular_momentum,
                    )
                    .expect("spherical block");
                    for r in 0..spherical.nrows() {
                        for c in 0..spherical.ncols() {
                            mixed[(left.ao_offset + r, right.ao_offset + c)] = spherical[(r, c)];
                        }
                    }
                }
            }
            mixed
        };
        for axis in 0..3 {
            let plus = displaced_overlap(axis, 1.0);
            let minus = displaced_overlap(axis, -1.0);
            for mu in 0..nao {
                for nu in 0..nao {
                    let fd = -(plus[(mu, nu)] - minus[(mu, nu)]) / (2.0 * h);
                    let delta = (velocity[axis][(mu, nu)] - fd).abs();
                    assert!(
                        delta < 5.0e-7,
                        "axis {axis} ({mu},{nu}) analytic {} vs FD {fd}",
                        velocity[axis][(mu, nu)]
                    );
                }
            }
        }
    }
}
