// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Cartesian geometry derivative of the PERIODIC AES Fock map at a FIXED
//! atomic multipole potential: the `map_deriv(V)` half of the periodic
//! `aes_mult` `F_R` column (FD-inventory item the periodic AES F_R, the Jet cross engine). It is the
//! Cartesian sibling of [`aes_fock_from_potential_strain_derivative`] and the
//! periodic form of `hessian::fock_geometry`'s home-cell
//! `aes_fock_from_potential_geometry_derivative`.
//!
//! A Cartesian coordinate `c = 3κ + γ` of a cell moves EVERY image of atom
//! `κ` (the cell-preserving displacement the production `F_R` differentiates).
//! The work-item enumeration of [`aes_moment_derivative_work_items`] — left
//! gauge at home, right gauge at the image centre, the same-atom home pair one
//! weight-1 item, every other pair two weight-½ items — is therefore the
//! image sum, and per item the moment-block derivative has two parts:
//!
//! - the three POSITION channels of the centres that move: `d_center_a` when
//!   the left atom is `κ`, `d_center_b` when the right (image) atom is `κ`,
//!   `d_origin` when the gauge atom is `κ`. A same-atom pair of `κ` (home or
//!   image) moves rigidly and its three channels sum to zero; they are
//!   evaluated rather than skipped, as the molecular map derivative does;
//! - the four q-vSZP COEFFICIENT-response channels, the substituted-
//!   coefficient blocks scaled by the production EEQ-BC basis-charge and
//!   basis-CN derivatives of coordinate `c` (an image shell carries its home
//!   atom's coefficients, so it responds to its home atom's drivers).
//!
//! Blocks go through the production accumulator
//! [`accumulate_aes_shell_pair_potential_fock`] at the item's weight and the
//! result is symmetrized, exactly like the map. The enumeration matches the
//! value cache's image fold except that the cache also screens the HOME pair,
//! whose block is `~1e-16` below that screen (the property the strain sibling
//! and the periodic value-stress leg already carry).

use super::*;

/// `∂/∂R_c Σ_A V_A · D^A` of the periodic AES Fock map at the FIXED atomic
/// multipole potential `potential`, for ONE Cartesian coordinate `c` of the
/// cell (module docs). `items` is [`aes_moment_derivative_work_items`] of the
/// same molecule and shells, built once for all coordinates; `options` must
/// carry the EEQ-BC basis-charge derivatives (`initial_charge_derivatives`)
/// and `basis_cn_derivatives` the production-selected basis-CN derivatives,
/// both as `hessian::fock_geometry::qvszp_moment_response_drivers` returns
/// them.
///
/// # Errors
/// A coordinate outside `3 × atoms`; any per-pair integral failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_fock_from_potential_geometry_derivative_periodic(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    items: &[AesDerivativeWorkItem],
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    potential: &crate::formula::AesAtomicMultipolePotential,
    coordinate: usize,
) -> Result<Matrix> {
    let mut columns = aes_fock_from_potentials_geometry_derivative_periodic(
        view,
        molecule,
        shells,
        items,
        options,
        basis_cn_derivatives,
        &[potential],
        coordinate,
    )?;
    Ok(columns.pop().expect("one potential in, one column out"))
}

/// [`aes_fock_from_potential_geometry_derivative_periodic`] for SEVERAL fixed
/// potentials at once, one column per potential, in the order given.
///
/// The moment-block derivatives of a work item depend on the coordinate and
/// the item alone, never on the potential, so they are built ONCE and every
/// potential's column accumulates them through the same production
/// accumulator in the same item order as a single-potential call would: each
/// column is bit-identical to that call (gated), and the block work — the
/// whole cost of this map — is paid once instead of once per potential (the
/// three field-direction dipole potentials of the periodic Raman
/// displacement derivative are the caller this exists for).
///
/// # Errors
/// As [`aes_fock_from_potential_geometry_derivative_periodic`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_fock_from_potentials_geometry_derivative_periodic(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    items: &[AesDerivativeWorkItem],
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    potentials: &[&crate::formula::AesAtomicMultipolePotential],
    coordinate: usize,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    if coordinate >= 3 * molecule.len() {
        return Err(GxtbError::InvalidInput(format!(
            "periodic AES map derivative: coordinate {coordinate} of a {}-atom cell",
            molecule.len()
        )));
    }
    let moved_atom = coordinate / 3;
    let moved_axis = coordinate % 3;
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let mut dfocks: Vec<Matrix> = potentials.iter().map(|_| Matrix::zeros(nao, nao)).collect();
    for chunk in items.chunks(64) {
        let chunk_blocks = chunk
            .par_iter()
            .map(|item| {
                periodic_pair_moment_block_derivative(
                    shells,
                    item,
                    options,
                    basis_cn_derivatives,
                    moved_atom,
                    moved_axis,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Accumulated in the item order, whatever the thread count; each
        // potential's column sees exactly the sequence a single-potential
        // call would.
        for (item, blocks) in chunk.iter().zip(chunk_blocks) {
            let Some(blocks) = blocks else { continue };
            let left = &shells[item.left_index];
            let right = &shells[item.right_index];
            for (potential, dfock) in potentials.iter().zip(dfocks.iter_mut()) {
                accumulate_aes_shell_pair_potential_fock(
                    view,
                    left,
                    right,
                    item.same_shell,
                    item.target_atom,
                    molecule.atoms()[item.target_atom].atomic_number,
                    &blocks,
                    item.weight,
                    potential,
                    dfock,
                )?;
            }
        }
    }
    for dfock in &mut dfocks {
        dfock.symmetrize();
    }
    Ok(dfocks)
}

/// `∂/∂R_c Σ_A V_A · D^A` at a fixed potential `V` for every coordinate `c`, kept
/// as what the pairs contribute: the operator of a pair with its derivatives by
/// the displacement and by the coefficient numbers of both shells, each summed
/// over the images. [`Self::component`] puts one coordinate together. It equals
/// [`aes_fock_from_potential_geometry_derivative_periodic`] to rounding, without
/// an integral per coordinate.
pub(crate) struct AesMapDerivative {
    /// `(left, right)` shell and the pair, `left ≤ right`.
    pairs: Vec<((usize, usize), super::image_folds::FoldedOperator)>,
}

impl AesMapDerivative {
    /// `charge` says whether the basis charges move. `None` where the image
    /// kernels do not apply.
    pub(crate) fn new(
        molecule: &Molecule,
        shells: &[ShellBasis],
        potential: &crate::formula::AesAtomicMultipolePotential,
        charge: bool,
    ) -> Result<Option<Self>> {
        use super::image_folds::{Motion, fold_moment_operator, kernel_images, response_sets};
        use rayon::prelude::*;
        if crate::diagnostics::flag("DIAG_AES_FOCK_DIPSCALE") {
            return Ok(None);
        }
        let cutoff = aes_moment_image_cutoff(shells);
        let Some(images) = kernel_images(molecule.cell(), |cell| {
            crate::periodic::lattice_translations_within(
                cell,
                cutoff,
                crate::periodic::pair_margin(cell, molecule.atoms()),
            )
        })?
        else {
            return Ok(None);
        };
        // Either gauge carries half of the pair, and the moments count the
        // electrons negative.
        let weights: Vec<[f64; 9]> = potential
            .dipole_potential
            .iter()
            .zip(&potential.quadrupole_potential)
            .map(|(&dipole, &quadrupole)| moment_adjoint(dipole, quadrupole).map(|v| -0.5 * v))
            .collect();
        let pairs: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
            .collect();
        let pairs: Option<Vec<_>> = pairs
            .into_par_iter()
            .map(|(left, right)| {
                let [a, b] = [&shells[left], &shells[right]];
                fold_moment_operator(
                    a,
                    b,
                    &response_sets(a, b, charge, false),
                    Motion::centre(a.atom_index != b.atom_index),
                    &[weights[a.atom_index], weights[b.atom_index]],
                    aes_moment_displacements(a, b, &images, cutoff).into_iter(),
                )
                .map(|operator| ((left, right), operator))
            })
            .collect();
        Ok(pairs.map(|pairs| Self { pairs }))
    }

    /// The derivative by one coordinate; `options` and `basis_cn_derivatives` as
    /// in [`aes_fock_from_potential_geometry_derivative_periodic`].
    pub(crate) fn component(
        &self,
        shells: &[ShellBasis],
        options: &GeneratedScfOptions,
        basis_cn_derivatives: &[Vec<[f64; 3]>],
        coordinate: usize,
    ) -> Result<Matrix> {
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        let nao = shells.last().map_or(0, |shell| shell.ao_offset + shell.ao_count);
        let mut out = Matrix::zeros(nao, nao);
        for ((left, right), operator) in &self.pairs {
            let [a, b] = [&shells[*left], &shells[*right]];
            let scalars = [
                response_scalar_dq(a, atom, axis, options),
                response_scalar_dcn(a, atom, axis, basis_cn_derivatives),
                response_scalar_dq(b, atom, axis, options),
                response_scalar_dcn(b, atom, axis, basis_cn_derivatives),
            ];
            let atoms = [a.atom_index, b.atom_index];
            // A pair on one atom does not feel its displacement.
            let block = operator.component(atom, axis, atoms, scalars)?;
            let Some(block) = block else { continue };
            for row in 0..a.ao_count {
                for col in 0..b.ao_count {
                    let (p, q) = (a.ao_offset + row, b.ao_offset + col);
                    let value = if left == right {
                        0.5 * (block[(row, col)] + block[(col, row)])
                    } else {
                        block[(row, col)]
                    };
                    out[(p, q)] = value;
                    out[(q, p)] = value;
                }
            }
        }
        Ok(out)
    }
}

/// The derivative of one work item's nine spherical moment blocks along the
/// coordinate `(moved_atom, moved_axis)`; `None` when nothing moves.
fn periodic_pair_moment_block_derivative(
    shells: &[ShellBasis],
    item: &AesDerivativeWorkItem,
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    moved_atom: usize,
    moved_axis: usize,
) -> Result<Option<Vec<Matrix>>> {
    let left = &shells[item.left_index];
    let right_home = &shells[item.right_index];
    let translated;
    let right = if item.translation == [0.0; 3] {
        right_home
    } else {
        let mut shifted = right_home.clone();
        for axis in 0..3 {
            shifted.center[axis] += item.translation[axis];
        }
        translated = shifted;
        &translated
    };
    let powers = &AES_MOMENT_POWERS;
    let n_powers = powers.len();
    let position_active = moved_atom == left.atom_index
        || moved_atom == right_home.atom_index
        || moved_atom == item.target_atom;

    let s_left_dq = response_scalar_dq(left, moved_atom, moved_axis, options);
    let s_left_dcn = response_scalar_dcn(left, moved_atom, moved_axis, basis_cn_derivatives);
    let s_right_dq = response_scalar_dq(right_home, moved_atom, moved_axis, options);
    let s_right_dcn = response_scalar_dcn(right_home, moved_atom, moved_axis, basis_cn_derivatives);
    let mut sets: Vec<(&[f64], &[f64], f64)> = Vec::with_capacity(4);
    if s_left_dq != 0.0 && left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((&left.response.dcoeff_dq, &right.coefficients, s_left_dq));
    }
    if s_left_dcn != 0.0 && left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((&left.response.dcoeff_dcn, &right.coefficients, s_left_dcn));
    }
    if s_right_dq != 0.0 && right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((&left.coefficients, &right.response.dcoeff_dq, s_right_dq));
    }
    if s_right_dcn != 0.0 && right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((&left.coefficients, &right.response.dcoeff_dcn, s_right_dcn));
    }
    if !position_active && sets.is_empty() {
        return Ok(None);
    }

    let left_tuples = crate::formula::cartesian_angular_tuples(left.angular_momentum);
    let right_tuples = crate::formula::cartesian_angular_tuples(right.angular_momentum);
    let mut cartesian: Vec<Matrix> = (0..n_powers)
        .map(|_| Matrix::zeros(left_tuples.len(), right_tuples.len()))
        .collect();

    if position_active {
        // Every Cartesian pair's batch from one tabulated shell-pair pass (bit
        // for bit the per-pair `moment_grad_cgto_multi`).
        let batches = crate::formula::overlap::moment_grad_blocks_shells(
            &left.shell_functions(&left.coefficients),
            &right.shell_functions(&right.coefficients),
            item.origin,
            powers,
        )?;
        for row in 0..left_tuples.len() {
            for col in 0..right_tuples.len() {
                let batch = &batches[row * right_tuples.len() + col];
                for (power, cart) in cartesian.iter_mut().enumerate() {
                    let mut value = 0.0;
                    if moved_atom == left.atom_index {
                        value += batch.d_center_a[power][moved_axis];
                    }
                    if moved_atom == right_home.atom_index {
                        value += batch.d_center_b[power][moved_axis];
                    }
                    if moved_atom == item.target_atom {
                        value += batch.d_origin[power][moved_axis];
                    }
                    cart[(row, col)] += value;
                }
            }
        }
    }

    if !sets.is_empty() {
        let pairs: Vec<(&[f64], &[f64])> = sets.iter().map(|(l, r, _)| (*l, *r)).collect();
        // Every set's Cartesian blocks from one tabulated pass (each entry bit
        // for bit the per-function `moment_cgto_multi_sets`).
        let (count_a, count_b) = (left_tuples.len(), right_tuples.len());
        let values = crate::formula::overlap::moment_blocks_shells_sets(
            (left.angular_momentum, left.center, &left.exponents),
            (right.angular_momentum, right.center, &right.exponents),
            item.origin,
            powers,
            &pairs,
        )?;
        for row in 0..count_a {
            for col in 0..count_b {
                for (set, (_, _, scalar)) in sets.iter().enumerate() {
                    for (power, cart) in cartesian.iter_mut().enumerate() {
                        cart[(row, col)] += scalar
                            * values[((set * n_powers + power) * count_a + row) * count_b + col];
                    }
                }
            }
        }
    }

    let mut blocks = Vec::with_capacity(n_powers);
    for cart in &cartesian {
        blocks.push(crate::formula::spherical_overlap_from_cartesian(
            cart,
            left.angular_momentum,
            right.angular_momentum,
        )?);
    }
    Ok(Some(blocks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// The multi-potential entry is the single-potential one, column by
    /// column and bit for bit: the moment-block derivatives are built once
    /// and each potential's column accumulates them in the same item order.
    /// A distorted rock-salt cell (every image pair and every coefficient-
    /// response channel of both species active), the three field-direction
    /// dipole potentials the periodic Raman displacement derivative uses and
    /// one generic potential with charge, dipole and quadrupole entries, on
    /// every Cartesian coordinate.
    #[test]
    fn the_multi_potential_map_derivative_is_the_single_one_bit_for_bit() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let cell = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.07, h - 0.04, h + 0.02],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-10;
        options.scf.density_tolerance = 1.0e-8;
        let generated = calculator
            .generate_scf_state(&cell, options.clone())
            .expect("SCF");
        let view = calculator
            .parameters()
            .gxtb_with_shifts(options.nn_shift_view());
        let shells = &generated.scc_potential.shells;
        let items = aes_moment_derivative_work_items(&cell, shells).expect("items");
        let (options_local, basis_cn_derivatives) =
            crate::hessian::fock_geometry::qvszp_moment_response_drivers(
                &calculator,
                &cell,
                &options,
            )
            .expect("drivers");
        let nat = cell.len();
        let mut potentials: Vec<crate::formula::AesAtomicMultipolePotential> = (0..3)
            .map(|axis| {
                let mut dipole = [0.0f64; 3];
                dipole[axis] = -1.0;
                crate::formula::AesAtomicMultipolePotential {
                    energy: 0.0,
                    charge_potential: vec![0.0; nat],
                    dipole_potential: vec![dipole; nat],
                    quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                }
            })
            .collect();
        potentials.push(crate::formula::AesAtomicMultipolePotential {
            energy: 0.0,
            charge_potential: vec![0.31, -0.27],
            dipole_potential: vec![[0.12, -0.05, 0.08], [-0.03, 0.09, 0.02]],
            quadrupole_potential: vec![
                [
                    [0.04, 0.01, -0.02],
                    [0.01, -0.03, 0.005],
                    [-0.02, 0.005, -0.01],
                ],
                [
                    [-0.02, 0.006, 0.01],
                    [0.006, 0.05, -0.004],
                    [0.01, -0.004, -0.03],
                ],
            ],
        });
        let refs: Vec<&crate::formula::AesAtomicMultipolePotential> = potentials.iter().collect();
        let mut compared = 0usize;
        let mut nonzero = 0usize;
        for coordinate in 0..3 * nat {
            let batch = aes_fock_from_potentials_geometry_derivative_periodic(
                &view,
                &cell,
                shells,
                &items,
                &options_local,
                &basis_cn_derivatives,
                &refs,
                coordinate,
            )
            .expect("multi");
            assert_eq!(batch.len(), potentials.len());
            for (p, potential) in potentials.iter().enumerate() {
                let single = aes_fock_from_potential_geometry_derivative_periodic(
                    &view,
                    &cell,
                    shells,
                    &items,
                    &options_local,
                    &basis_cn_derivatives,
                    potential,
                    coordinate,
                )
                .expect("single");
                for (a, b) in batch[p].data().iter().zip(single.data().iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "coordinate {coordinate}, potential {p}: {a:e} vs {b:e}"
                    );
                    compared += 1;
                    if *b != 0.0 {
                        nonzero += 1;
                    }
                }
            }
        }
        // Non-vacuity: the columns compared are not all zero.
        assert!(
            nonzero > compared / 10,
            "{nonzero} non-zero entries of {compared}"
        );
        eprintln!(
            "AES multi-potential map derivative: {compared} entries bit-identical ({nonzero} \
             non-zero), {} coordinates x {} potentials",
            3 * nat,
            potentials.len()
        );
    }
}
