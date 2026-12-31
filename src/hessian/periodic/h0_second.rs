// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The EHT Hessian of a cell at fixed density on the image kernels.
//!
//! An image `T` of a shell pair contributes `f(r, h) m(d)`, where `f` is the EHT
//! prefactor at the distance `r = |d|` and the levels `h` of both shells, and
//! `m = Σ_μν P_μν S̃_μν` is the density against the diatomic-scaled overlap. The
//! scaling turns with the bond, so its derivatives are put on the density
//! ([`DiatomicFrame::turning`]) and `m` with its two derivatives is a contraction
//! of plain overlaps. `f m` is then summed over the images for every primitive
//! pair, with its derivatives by the displacement, and the contraction
//! coefficients are applied once per pair ([`PairSecond`]).
//!
//! `f` is linear in the levels and these are linear in the coordination
//! numbers, so the levels add one first derivative of `f` and no second one.

use rayon::prelude::*;

use super::band_second::CoordinationDerivatives;
use crate::error::Result;
use crate::formula::h0::{
    EhtShell, eht_prefactor_second_derivatives, hamiltonian_pair_scale, wolfsberg_pair,
};
use crate::formula::{shell_polynomial, shell_polynomial_deriv_r, shell_polynomial_deriv2_r};
use crate::hessian::overlap::{RawOverlapHessianContext, band_displacements};
use crate::integrals::image_folds::general_route_requested;
use crate::integrals::image_kernel::{
    DiatomicFrame, KernelShell, MAX_AO, SECOND_AXES, SphericalBlock, shell_forms,
};
use crate::integrals::pair_curvature::{
    COMPONENTS, PairCurvature, PairSecond, PrimitiveScalars, SecondDerivatives,
    coefficient_magnitudes, symmetric_pair_weight,
};
use crate::integrals::{
    GeneratedScfOptions, ShellBasis, pair_diatomic_scales,
};
use crate::matrix::Matrix;

/// The part of a pair that depends on the level of one of its shells: `∂E/∂CN`
/// of that shell's atom, by the displacement and by the four coefficient
/// numbers as in [`PairSecond`].
#[derive(Clone, Copy, Debug, Default)]
struct LevelPart {
    value: f64,
    displacement: [f64; 3],
    coefficients: [f64; 4],
}

struct Pair {
    fixed: PairSecond,
    levels: [LevelPart; 2],
}

/// The Hessian of `Σ P H0` for the total `density`; `None` where the kernels do
/// not apply.
pub(crate) fn h0_hessian(
    context: &RawOverlapHessianContext,
    cn: &CoordinationDerivatives,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Option<Matrix>> {
    if general_route_requested() {
        return Ok(None);
    }
    let shells = context.shells();
    let (nat, ndof) = (context.nat(), 3 * context.nat());
    let Some(magnitudes) = shells
        .iter()
        .map(|shell| coefficient_magnitudes(shell, true))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    let results: Option<Vec<Pair>> = pairs
        .par_iter()
        .map(|&(left, right)| {
            pair_contribution(
                [&shells[left], &shells[right]],
                [&magnitudes[left], &magnitudes[right]],
                &band_displacements(&shells[left], &shells[right], context.pair_images()),
                options,
                density,
            )
        })
        .collect();
    let Some(results) = results else {
        return Ok(None);
    };

    let mut sum = SecondDerivatives::new(nat);
    // The levels: by atom, its ∂E/∂CN, and the mixed derivatives with the
    // positions and with [∂q, ∂CN] of the coefficients.
    let mut slope = vec![0.0; nat];
    let mut mixed = Matrix::zeros(ndof, nat);
    let mut coupled = Matrix::zeros(2 * nat, nat);
    for (&(left, right), pair) in pairs.iter().zip(&results) {
        let [i, j] = [left, right].map(|shell| shells[shell].atom_index);
        sum.add(i, j, &pair.fixed);
        for (atom, level) in [i, j].into_iter().zip(&pair.levels) {
            slope[atom] += level.value;
            for axis in 0..3 {
                mixed[(3 * i + axis, atom)] += level.displacement[axis];
                mixed[(3 * j + axis, atom)] -= level.displacement[axis];
            }
            for (row, value) in
                [2 * i, 2 * i + 1, 2 * j, 2 * j + 1].into_iter().zip(level.coefficients)
            {
                coupled[(row, atom)] += value;
            }
        }
    }
    // The diagonal of the home cell is the bare level.
    for shell in shells {
        let population: f64 = (shell.ao_offset..shell.ao_offset + shell.ao_count)
            .map(|mu| density[(mu, mu)])
            .sum();
        slope[shell.atom_index] += population * shell.shell_level_derivative_factor;
    }

    let drivers = context.drivers();
    let mut levels = Matrix::zeros(nat, ndof);
    for atom in 0..nat {
        for dof in 0..ndof {
            levels[(atom, dof)] = cn.first[atom][dof];
        }
    }
    let mut hessian = sum.finish(drivers)?;
    mixed.add_assign(&drivers.rows()?.transpose().mul(&coupled)?)?;
    let half = mixed.mul(&levels)?;
    hessian.add_assign(&half)?;
    hessian.add_assign(&half.transpose())?;
    for (weight, second) in slope.iter().zip(&cn.second) {
        hessian.add_scaled_assign(second, *weight)?;
    }
    Ok(Some(hessian))
}

fn pair_contribution(
    [left, right]: [&ShellBasis; 2],
    magnitudes: [&Vec<f64>; 2],
    displacements: &[[f64; 3]],
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Option<Pair> {
    let side = |shell: &'_ ShellBasis| shell.angular_momentum;
    let (la, lb) = (side(left), side(right));
    let mut table = PairCurvature::new(
        KernelShell { angular_momentum: la, exponents: &left.h0_exponents },
        KernelShell { angular_momentum: lb, exponents: &right.h0_exponents },
        la..la + 1,
        (magnitudes[0], magnitudes[1]),
        left.atom_index != right.atom_index,
    )?;
    let same_atom = left.atom_index == right.atom_index;
    let same_shell = left.ao_offset == right.ao_offset;
    let forms = [la, lb].map(|l| &shell_forms(l).shell.value);
    let mut block: SphericalBlock = [0.0; MAX_AO * MAX_AO];
    for (value, weight) in block.iter_mut().zip(symmetric_pair_weight(density, left, right)) {
        *value = weight;
    }
    let size = left.ao_count * right.ao_count;
    let scales = pair_diatomic_scales(left, right, options.diatomic_scales);
    let (a, b) = (left.h0_shell, right.h0_shell);
    let rcov = a.covalent_radius + b.covalent_radius;
    let strength = wolfsberg_pair(a, b) * hamiltonian_pair_scale(a, b);

    let mut total = table.scalars();
    let mut level = [table.scalars(), table.scalars()];
    for &d in displacements {
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        let onsite = same_atom && r < 1.0e-10;
        if onsite && same_shell {
            // The diagonal is the bare level, and a shell is orthonormal.
            continue;
        }
        let polynomial = |shell: EhtShell| {
            let (element, own) = (shell.shpoly_element, shell.shpoly_shell);
            [
                shell_polynomial(element, own, r, rcov),
                shell_polynomial_deriv_r(element, own, r, rcov),
                shell_polynomial_deriv2_r(element, own, rcov),
            ]
        };
        let ([pa, da, sa], [pb, db, sb]) = (polynomial(a), polynomial(b));
        let f = eht_prefactor_second_derivatives(
            strength,
            a.level,
            b.level,
            -left.shell_level_derivative_factor,
            -right.shell_level_derivative_factor,
            pa,
            da,
            sa,
            pb,
            db,
            sb,
        );
        table.clear();
        table.add(&[d]);
        let contract = |block: &SphericalBlock| {
            let mut weight = table.weight();
            weight.add(&block[..size], forms[0], forms[1], 1.0);
            table.contract(&weight)
        };
        if same_atom {
            // Both centres move together: only the value of m matters.
            let turned = if onsite {
                block
            } else {
                DiatomicFrame::new(la, lb, d, scales).scale(&block)
            };
            let m = contract(&turned);
            total.accumulate(&m, |m, sum| sum[0] += f.value * m[0]);
            for (level, slope) in level.iter_mut().zip([f.gradient[1], f.gradient[2]]) {
                level.accumulate(&m, |m, sum| sum[0] += slope * m[0]);
            }
            continue;
        }
        // m and its derivatives by the displacement.
        let turning = DiatomicFrame::new(la, lb, d, scales).turning(&block);
        let mut m = contract(&turning.value);
        if !scales.is_unit() {
            for (axis, first) in turning.first.iter().enumerate() {
                m.accumulate(&contract(first), |part, sum| {
                    sum[1 + axis] += part[0];
                    for (k, (a, b)) in SECOND_AXES.into_iter().enumerate() {
                        let mut value = 0.0;
                        if a == axis {
                            value += part[1 + b];
                        }
                        if b == axis {
                            value += part[1 + a];
                        }
                        sum[4 + k] += value;
                    }
                });
            }
            for (k, second) in turning.second.iter().enumerate() {
                m.accumulate(&contract(second), |part, sum| sum[4 + k] += part[0]);
            }
        }
        // f and its derivatives by the displacement: f′ u and
        // f″ u u + f′ (1 − u u) / r.
        let u = d.map(|x| x / r);
        let radial = |slope: f64| u.map(|x| slope * x);
        let slope = radial(f.gradient[0]);
        let bend: [f64; 6] = SECOND_AXES.map(|(a, b)| {
            let along = u[a] * u[b];
            let across = if a == b { 1.0 - along } else { -along };
            f.hessian[0][0] * along + f.gradient[0] / r * across
        });
        total.accumulate(&m, |m: &[f64; COMPONENTS], sum| {
            sum[0] += f.value * m[0];
            for axis in 0..3 {
                sum[1 + axis] += f.value * m[1 + axis] + slope[axis] * m[0];
            }
            for (k, (a, b)) in SECOND_AXES.into_iter().enumerate() {
                sum[4 + k] += f.value * m[4 + k]
                    + slope[a] * m[1 + b]
                    + slope[b] * m[1 + a]
                    + bend[k] * m[0];
            }
        });
        for (side, level) in level.iter_mut().enumerate() {
            let value = f.gradient[1 + side];
            let slope = radial(f.hessian[0][1 + side]);
            level.accumulate(&m, |m, sum| {
                sum[0] += value * m[0];
                for axis in 0..3 {
                    sum[1 + axis] += value * m[1 + axis] + slope[axis] * m[0];
                }
            });
        }
    }
    let part = |scalars: &PrimitiveScalars| {
        let (l, r) = (&left.h0_response, &right.h0_response);
        LevelPart {
            value: scalars.value(&l.coeff, &r.coeff),
            displacement: if same_atom {
                [0.0; 3]
            } else {
                scalars.gradient(&l.coeff, &r.coeff)
            },
            coefficients: [
                scalars.value(&l.dcoeff_dq, &r.coeff),
                scalars.value(&l.dcoeff_dcn, &r.coeff),
                scalars.value(&l.coeff, &r.dcoeff_dq),
                scalars.value(&l.coeff, &r.dcoeff_dcn),
            ],
        }
    };
    Some(Pair {
        fixed: PairSecond::new(&total, left, right, true, !same_atom)?,
        levels: [part(&level[0]), part(&level[1])],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::acp_second::acp_hessian;
    use crate::hessian::frozen_acp_molecular::acp_molecular_frozen_density_hessian;
    use crate::hessian::frozen_h0aniso_analytic::h0_anisotropy_frozen_density_hessian_analytic;
    use crate::hessian::moment::{AES_MOMENT_COMPONENTS, aes_moment_second_contracted};
    use crate::hessian::periodic::band_second::h0_periodic_frozen_density_hessian;
    use crate::integrals::with_general_route;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::{Lattice, Periodicity};

    /// A cell with several elements up to `d` shells, a pair of atoms on one
    /// axis (where the angles of a bond are not defined) and two atoms of one
    /// element; a layer; and a molecule.
    fn systems() -> Vec<(&'static str, Molecule)> {
        let make = |atoms: &[(u8, [f64; 3])]| {
            let atoms = atoms
                .iter()
                .map(|&(atomic_number, position)| Atom { atomic_number, position })
                .collect();
            Molecule::new(atoms, 0).unwrap()
        };
        let hydrosulfide = make(&[
            (30, [0.0, 0.0, 0.0]),
            (16, [0.1, 2.9, 3.0]),
            (1, [0.0, 0.0, 3.1]),
            (1, [0.3, 5.2, 2.1]),
        ]);
        let cell = Lattice::new([[9.0, 0.0, 0.0], [0.4, 9.4, 0.0], [-0.3, 0.5, 10.1]]).unwrap();
        let layer = Lattice::with_periodicity(
            [[4.74, 0.0, 0.0], [2.37, 4.105, 0.0], [0.0, 0.0, 60.0]],
            Periodicity::new([true, true, false]).unwrap(),
        )
        .unwrap();
        vec![
            ("zinc hydrosulfide", hydrosulfide.clone().with_cell(cell)),
            ("BN layer", make(&[(5, [0.0, 0.0, 0.0]), (7, [2.37, 1.5, 0.2])]).with_cell(layer)),
            ("molecule", hydrosulfide),
        ]
    }

    fn near(what: &str, new: &Matrix, old: &Matrix, tolerance: f64) {
        let scale = old.max_abs();
        assert!(scale > 1.0e-6, "{what}: nothing to compare");
        let worst = new.sub(old).unwrap().max_abs();
        eprintln!("{what}: {worst:.2e} of {scale:.2e}");
        assert!(worst <= tolerance * scale, "{what}: {worst:e} of {scale:e}");
    }

    /// Every second derivative on the kernels against the route that forms each
    /// block of each image, for densities without any symmetry of the system.
    #[test]
    fn the_kernel_hessians_match_the_general_route() {
        let parameters = ParameterStore::from_path("data/parameters").unwrap();
        for (system, molecule) in systems() {
            let options = GeneratedScfOptions::default();
            let context =
                RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
            let nao = context.nao();
            // Positive, as the general ACP route factorizes the density.
            let mut root = Matrix::zeros(nao, 4);
            for (index, value) in root.data_mut().iter_mut().enumerate() {
                *value = (1.0 + 0.37 * index as f64).sin();
            }
            let density = root.mul(&root.transpose()).unwrap();

            // Weights by overlap: a full one, one of a single atom, and nothing.
            let mut masked = density.clone();
            for mu in 0..nao {
                if context.atom_of_ao()[mu] != 1 {
                    for nu in 0..nao {
                        masked[(mu, nu)] = 0.0;
                    }
                }
            }
            let zero = Matrix::zeros(nao, nao);
            let weights = [&density, &masked, &zero];
            let new = context.contract_batch(&weights).unwrap();
            let old = with_general_route(|| context.contract_batch(&weights)).unwrap();
            for (index, (new, old)) in new.iter().zip(&old).take(2).enumerate() {
                near(&format!("{system} overlap {index}"), new, old, 1.0e-12);
            }
            assert_eq!((new[2].max_abs(), old[2].max_abs()), (0.0, 0.0));

            let acp = || {
                acp_molecular_frozen_density_hessian(
                    &context,
                    &parameters,
                    &molecule,
                    &options,
                    &density,
                )
                .unwrap()
            };
            let view = parameters.gxtb_with_shifts(options.nn_shift_view());
            let new = acp_hessian(&context, &view, &molecule, &options, &density).unwrap().unwrap();
            near(&format!("{system} ACP"), &new, &with_general_route(acp), 1.0e-11);

            let anisotropy = || {
                h0_anisotropy_frozen_density_hessian_analytic(
                    &context,
                    &parameters,
                    &molecule,
                    &options,
                    &density,
                )
                .unwrap()
            };
            near(
                &format!("{system} H0 anisotropy"),
                &anisotropy(),
                &with_general_route(anisotropy),
                1.0e-11,
            );
            if molecule.cell().is_none() {
                let nat = molecule.len();
                let positions: Vec<_> = molecule.atoms().iter().map(|a| a.position).collect();
                let adjoint: Vec<[f64; AES_MOMENT_COMPONENTS]> = (0..nat)
                    .map(|atom| std::array::from_fn(|k| (0.3 + (11 * atom + k) as f64).cos()))
                    .collect();
                let drivers = context.drivers();
                let moments = || {
                    aes_moment_second_contracted(
                        context.shells(),
                        &positions,
                        &density,
                        drivers.charge,
                        drivers.coordination,
                        drivers.charge_second,
                        drivers.coordination_second,
                        &adjoint,
                    )
                    .unwrap()
                };
                near(&format!("{system} moments"), &moments(), &with_general_route(moments), 1.0e-12);
                continue;
            }
            let cn = CoordinationDerivatives::gxtb_erf(&parameters, &molecule).unwrap();
            let ao_shell = context.ao_shell();
            let new = h0_hessian(&context, &cn, &options, &density).unwrap().unwrap();
            let old = with_general_route(|| {
                h0_periodic_frozen_density_hessian(
                    &molecule,
                    context.shells(),
                    &options,
                    &context,
                    &cn,
                    &density,
                    &ao_shell,
                    1.0e-3,
                )
            })
            .unwrap();
            near(&format!("{system} H0"), &new, &old, 1.0e-11);
        }
    }
}
