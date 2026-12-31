// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Geometry derivatives of the post-SCF restoring polarizability and dipole.
//!
//! The post-SCF model adds `ΔG(q[P]; R)` to the conductor energy, so its
//! contribution to `dα/dR` is `−∂³ΔG/∂F_a∂F_b∂R` along the conductor density.
//! For `E + λ ΔG` this is the mixed fourth derivative in `(F_a, F_b, λ, R)`.
//! With `R` as the Hellmann–Feynman index no nuclear response is needed:
//!
//! ```text
//!   E^(abλR) = ∂_R ∂_a ∂_b ∂_λ { E[P(a,b,λ); F, R] + λ ΔG(q[P(a,b)]; R) }
//!              − Tr( S_R W^(abλ) ),
//! ```
//!
//! where the braces are differentiated at the fixed AO density polynomial and
//! `W = ½ P F P`. The density needs three field responses, six field pairs and
//! the same ten again with one `λ` leg, for any number of atoms. The `λ` leg
//! acts through `V = ∂ΔG/∂P`, whose own field dependence supplies the explicit
//! Fock terms of the mixed orders. The polar tensor `dμ/dR` is the same
//! expression one field order lower, from three field responses, `P^λ` and
//! three mixed responses.

use rayon::prelude::*;

use super::electric::RestoringPotential;
use super::{atomic_charge_response, failure, require_converged};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::jet::builder::{Direction, JetDirections};
use crate::matrix::Matrix;
use crate::response::dynamic_beta::damped::AdditivePotential;
use crate::response::perturbation::{PerturbationId, Provenance};
use crate::response::solver::ResponseReport;
use crate::response::strain_frozen::FrozenContext;
use crate::response::taylor_fock::MultiIndexTable;
use crate::response::taylor_response::{
    TaylorFrozen, TaylorResponse, TaylorResponseOptions, taylor_response_from_state,
    taylor_response_with_sources,
};
use crate::{GxtbCalculator, Molecule, Result};

/// `−∂³ΔG/∂F_a∂F_b∂R_c` as `[c][a][b]`, with the solver report.
pub(crate) struct RestoringRaman {
    pub(crate) dalpha_dr: Vec<[[f64; 3]; 3]>,
    pub(crate) solve_count: usize,
    pub(crate) report: ResponseReport,
}

/// The conductor density response to the three field axes and to `λ ΔG`,
/// through the total order `order`, two or three.
fn coupled_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    reference: &GeneratedScfOptions,
    controls: &TaylorResponseOptions,
    order: usize,
) -> Result<TaylorResponse> {
    let axes = [0, 1, 2].map(|axis| PerturbationId::ElectricField { axis });
    let fields = taylor_response_from_state(generated, reference, &axes, order - 1, controls)?;
    require_converged(
        fields.converged || controls.assembly.allow_unconverged,
        "conductor field response",
    )?;
    let table = MultiIndexTable::new(4, order)?;
    let field_table = MultiIndexTable::new(3, order)?;
    let field = TaylorFrozen::electric_fields(
        &generated.electronic_state,
        &mut generated.scc_potential,
        &[0, 1, 2],
        &field_table,
    )?;
    let mut fock: Vec<Option<Matrix>> = vec![None; table.len()];
    {
        let restoring = RestoringPotential::new(generated, options)?;
        for (index, slot) in fock.iter_mut().enumerate().skip(1) {
            let alpha = table.multi_index(index).to_vec();
            let (axes, lambda) = alpha.split_at(3);
            if lambda[0] == 0 {
                let position = field_table
                    .index_of(axes)
                    .ok_or_else(|| failure("a field multi-index left the table"))?;
                *slot = field.fock(position).cloned();
                continue;
            }
            if lambda[0] != 1 {
                // The energy is differentiated once in λ.
                continue;
            }
            // V[P(F)] in Taylor normalization: K[P_a], and for a pair the
            // kernel on the pair density plus the second density derivative.
            let first = |axis: usize| -> Result<&Matrix> {
                let mut unit = [0u8; 3];
                unit[axis] = 1;
                Ok(&fields.order(&unit)?.density)
            };
            let legs: Vec<usize> = (0..3)
                .flat_map(|axis| std::iter::repeat_n(axis, usize::from(axes[axis])))
                .collect();
            *slot = Some(match legs.as_slice() {
                [] => restoring.potential(&[])?,
                [a] => restoring.potential(&[first(*a)?])?,
                [a, b] => {
                    let mut value = restoring.potential(&[&fields.order(axes)?.density])?;
                    let weight = if a == b { 0.5 } else { 1.0 };
                    value.add_scaled_assign(
                        &restoring.potential(&[first(*a)?, first(*b)?])?,
                        weight,
                    )?;
                    value
                }
                _ => return Err(failure("the mixed field order exceeds two")),
            });
        }
    }
    let ids = axes
        .into_iter()
        .chain([PerturbationId::ShellPotential { index: 0 }])
        .collect();
    let count = table.len();
    let frozen = TaylorFrozen::from_coefficients(
        ids,
        fock,
        vec![None; count],
        vec![0.0; count],
        Provenance::Analytic,
        &table,
    )?;
    let mut response =
        taylor_response_with_sources(generated, reference, &frozen, table, controls)?;
    require_converged(
        response.converged || controls.assembly.allow_unconverged,
        "conductor response to the fields and the restoring potential",
    )?;
    response.solve_count += fields.solve_count;
    Ok(response)
}

/// `∂^(abλ)` of `W = ½ P F P` from the Taylor coefficients of `P` and `F`.
fn energy_weighted(response: &TaylorResponse, alpha: [u8; 4]) -> Result<Matrix> {
    let table = &response.table;
    let target = table
        .index_of(&alpha)
        .ok_or_else(|| failure("the mixed order is missing from the response"))?;
    let size = response.orders[0].density.nrows();
    let mut total = Matrix::zeros(size, size);
    let below = |outer: &[u8], inner: &[u8]| -> Option<usize> {
        let rest: Option<Vec<u8>> =
            outer.iter().zip(inner).map(|(o, i)| o.checked_sub(*i)).collect();
        table.index_of(&rest?)
    };
    for i in 0..=target {
        let Some(rest) = below(&alpha, table.multi_index(i)) else {
            continue;
        };
        let mut fock_density = Matrix::zeros(size, size);
        for j in 0..=rest {
            if let Some(k) = below(table.multi_index(rest), table.multi_index(j)) {
                fock_density.add_assign(
                    &response.orders[j]
                        .fock_ao
                        .mul(&response.orders[k].density)?,
                )?;
            }
        }
        total.add_scaled_assign(&response.orders[i].density.mul(&fock_density)?, 0.5)?;
    }
    let factorial: f64 = alpha
        .iter()
        .map(|&power| (1..=power).map(f64::from).product::<f64>())
        .product();
    Ok(total.scaled(factorial))
}

/// One mixed derivative along the fields `axes`, `λ` and a nuclear coordinate.
struct Leg {
    axes: Vec<usize>,
    /// `P^(m)` for every nonempty set `m` of the fields and `λ`: bit `i` is
    /// `axes[i]` and the last bit is `λ`.
    densities: Vec<(usize, Matrix)>,
    weighted: Matrix,
}

impl Leg {
    fn new(response: &TaylorResponse, axes: Vec<usize>) -> Result<Self> {
        let lambda = axes.len();
        let alpha = |mask: usize| {
            let mut alpha = [0u8; 4];
            for (bit, &axis) in axes.iter().enumerate() {
                alpha[axis] += u8::from(mask & (1 << bit) != 0);
            }
            alpha[3] = u8::from(mask & (1 << lambda) != 0);
            alpha
        };
        let full = (2 << lambda) - 1;
        let densities = (1..=full)
            .map(|mask| Ok((mask, response.density_derivative(&alpha(mask))?)))
            .collect::<Result<_>>()?;
        let weighted = energy_weighted(response, alpha(full))?;
        Ok(Self { axes, densities, weighted })
    }
}

/// `Π x_(i+1)` over the bits of `mask`.
fn monomial<const D: usize, const O: usize, const N: usize>(mask: usize) -> Jet<D, O, N> {
    (0..D - 1)
        .filter(|bit| mask & (1 << bit) != 0)
        .fold(Jet::constant(1.0), |product, bit| product * Jet::variable(0.0, bit + 1))
}

/// The converged conductor state that the mixed derivatives are taken at.
struct Reference<'a> {
    generated: &'a GeneratedScfState,
    context: FrozenContext<'a>,
    request: &'a crate::solvation::SolvationRequest,
    positions: Vec<[f64; 3]>,
    numbers: Vec<u8>,
    charges: &'a [f64],
    overlap_derivatives: &'a [Matrix],
    base: &'a Matrix,
}

impl Reference<'_> {
    /// `E^(… λ R)` for one coordinate. The conductor functional has the
    /// variables `(R, fields, λ)`, the free energy `(R, fields)`.
    fn mixed<
        const D: usize,
        const N: usize,
        const E: usize,
        const M: usize,
    >(
        &self,
        coordinate: usize,
        leg: &Leg,
    ) -> Result<f64> {
        let mut pattern = vec![[0.0; 3]; self.positions.len()];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        let fields = leg.axes.iter().map(|&axis| {
            Direction::Field(std::array::from_fn(|i| if i == axis { 1.0 } else { 0.0 }))
        });
        let directions = std::iter::once(Direction::Cartesian(pattern))
            .chain(fields)
            .chain([Direction::Field([0.0; 3])])
            .collect();
        let dirs = JetDirections::new(directions, D)?;
        let geometry = self.context.seed().seed_route_a::<D, D, N>(&dirs)?;
        let mut polynomial = self.context.density_jet::<D, D, N>(&[])?;
        for (mask, matrix) in &leg.densities {
            let monomial = monomial::<D, D, N>(*mask);
            for (i, row) in polynomial.iter_mut().enumerate() {
                for (j, entry) in row.iter_mut().enumerate() {
                    *entry += monomial * matrix[(i, j)];
                }
            }
        }
        let conductor = self
            .context
            .on_seed_with_density(&geometry, &polynomial)?
            .total
            .derivative(&[1; D])
            .ok_or_else(|| failure("the mixed conductor coefficient is missing"))?;
        let pulay = self.overlap_derivatives[coordinate].trace_product(&leg.weighted)?;
        let value = conductor + self.free_energy::<E, M>(coordinate, leg)? - pulay;
        if !value.is_finite() {
            return Err(failure("a mixed restoring derivative is not finite"));
        }
        Ok(value)
    }

    /// `∂_R ∂_(fields) ΔG(q[P(F)]; R)` at the fixed AO density polynomial.
    fn free_energy<const D: usize, const N: usize>(
        &self,
        coordinate: usize,
        leg: &Leg,
    ) -> Result<f64> {
        let potential = &self.generated.scc_potential;
        let moved = &self.overlap_derivatives[coordinate];
        let r = Jet::<D, D, N>::variable(0.0, 0);
        let mut series: Vec<_> =
            self.charges.iter().map(|&q| Jet::<D, D, N>::constant(q)).collect();
        let mut add = |matrix: &Matrix, metric: &Matrix, monomial| -> Result<()> {
            let response =
                atomic_charge_response(matrix, metric, potential, self.positions.len())?;
            for (charge, value) in series.iter_mut().zip(response) {
                *charge += monomial * value;
            }
            Ok(())
        };
        add(self.base, moved, r)?;
        let lambda = 1 << leg.axes.len();
        for (mask, matrix) in leg.densities.iter().filter(|(mask, _)| mask & lambda == 0) {
            let monomial = monomial::<D, D, N>(*mask);
            add(matrix, &potential.overlap, monomial)?;
            add(matrix, moved, monomial * r)?;
        }
        let seeded: Vec<[Jet<D, D, N>; 3]> = self
            .positions
            .iter()
            .enumerate()
            .map(|(atom, row)| {
                std::array::from_fn(|axis| {
                    let value = Jet::constant(row[axis]);
                    if 3 * atom + axis == coordinate { value + r } else { value }
                })
            })
            .collect();
        crate::solvation::cpcmx::restoring_energy_jet(
            self.request, &seeded, &self.numbers, &series,
        )?
        .derivative(&[1; D])
        .ok_or_else(|| failure("the mixed restoring coefficient is missing"))
    }
}

/// `−E^(fields λ R)` per coordinate and field tuple, for a closed-shell
/// reference at integer occupation.
fn restoring_tensor<const D: usize, const N: usize, const E: usize, const M: usize>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    controls: &TaylorResponseOptions,
    tuples: Vec<Vec<usize>>,
) -> Result<(Vec<Vec<f64>>, TaylorResponse)> {
    if generated.electronic_state.alpha_density.is_some() {
        return Err(failure("the mixed restoring derivatives take one closed-shell density"));
    }
    let request = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("no solvent request"))?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    super::super::cpcmx::require_regular_nuclear_geometry(request, &positions, &numbers)?;
    let conductor = super::electric::conductor_options(options);
    let response = coupled_response(generated, options, &conductor, controls, D - 1)?;
    let ndof = 3 * molecule.len();
    let state = &generated.electronic_state;
    let base = &response.orders[0].density;
    let reference = Reference {
        generated,
        context: FrozenContext::gather(calculator, molecule, &conductor, generated, base)?,
        request,
        positions,
        numbers,
        charges: state
            .atomic_charges
            .as_ref()
            .ok_or_else(|| failure("no reference charges for the mixed derivatives"))?,
        overlap_derivatives: state
            .overlap_derivatives
            .as_ref()
            .filter(|list| list.len() == ndof)
            .ok_or_else(|| failure("no overlap derivatives for the mixed derivatives"))?,
        base,
    };
    let legs =
        tuples.into_iter().map(|axes| Leg::new(&response, axes)).collect::<Result<Vec<_>>>()?;
    let requests: Vec<(usize, &Leg)> =
        (0..ndof).flat_map(|coordinate| legs.iter().map(move |leg| (coordinate, leg))).collect();
    let values = requests
        .par_iter()
        .map(|&(coordinate, leg)| Ok(-reference.mixed::<D, N, E, M>(coordinate, leg)?))
        .collect::<Result<Vec<f64>>>()?;
    let rows = values.chunks_exact(legs.len()).map(<[f64]>::to_vec).collect();
    Ok((rows, response))
}

/// The restoring contribution to `dα/dR` of a closed-shell reference at
/// integer occupation.
pub(crate) fn restoring_raman(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    controls: &TaylorResponseOptions,
) -> Result<RestoringRaman> {
    let pairs: Vec<Vec<usize>> =
        (0..3).flat_map(|a| (a..3).map(move |b| vec![a, b])).collect();
    let (rows, response) = restoring_tensor::<4, 70, 3, 20>(
        calculator, molecule, options, generated, controls, pairs.clone(),
    )?;
    let dalpha_dr = rows
        .iter()
        .map(|row| {
            let mut tensor = [[0.0; 3]; 3];
            for (pair, &value) in pairs.iter().zip(row) {
                tensor[pair[0]][pair[1]] = value;
                tensor[pair[1]][pair[0]] = value;
            }
            tensor
        })
        .collect();
    Ok(RestoringRaman {
        dalpha_dr,
        solve_count: response.solve_count,
        report: response.report,
    })
}

/// The restoring contribution to `dμ/dR` of the same reference, one order
/// below the Raman tensor: `−E^(aλR)`.
pub(crate) fn restoring_polar_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    controls: &TaylorResponseOptions,
) -> Result<(Vec<[f64; 3]>, ResponseReport)> {
    let axes = (0..3).map(|axis| vec![axis]).collect();
    let (rows, response) = restoring_tensor::<3, 20, 2, 6>(
        calculator, molecule, options, generated, controls, axes,
    )?;
    let tensor = rows.iter().map(|row| [row[0], row[1], row[2]]).collect();
    Ok((tensor, response.report))
}
