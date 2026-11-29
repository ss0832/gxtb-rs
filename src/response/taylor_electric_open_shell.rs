// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Cartesian electric-field Taylor coefficients of the total density in
//! a fixed basis. Each spin projector is differentiated separately and the
//! coupled Fock kernel relaxes both densities at each order. The orbital
//! Taylor equations follow [Dykstra and Jasien](https://doi.org/10.1016/0009-2614(84)85607-9).

use super::nuclear_open_shell::SpinTaylor;
use super::{MultiIndexTable, TaylorResponseOptions};
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::jet::builder::CartesianOverlapSeed;
use crate::matrix::Matrix;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::polarizability::{field_coupling_operators, has_iterated_basis};
use crate::response::solver::ResponseReport;
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Result};

pub(crate) fn spin_electric_densities(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    order: usize,
    controls: &TaylorResponseOptions,
) -> Result<(MultiIndexTable, Vec<Matrix>, ResponseReport)> {
    controls.solver.validate()?;
    if !generated.scc_converged
        || !generated.scf.converged
        || generated.magnetic_field.is_some()
        || generated.scc_potential.molecule.cell().is_some()
        || has_iterated_basis(generated, options)
        || !(1..=4).contains(&order)
    {
        return Err(GxtbError::InvalidInput(
            "open-shell electric Taylor density requires a converged real molecular fixed-basis reference and order 1 through 4".into(),
        ));
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "open-shell electric Taylor density",
    )?;
    let table = MultiIndexTable::new(3, order)?;
    let calculator = GxtbCalculator::new(generated.scc_potential.parameters.clone());
    let molecule = generated.scc_potential.molecule.clone();
    let seed = CartesianOverlapSeed::build(calculator.parameters(), &molecule, options)?;
    let total = generated.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "open-shell electric Taylor density requires the total density".into(),
        )
    })?;
    let field = field_coupling_operators(&mut generated.scc_potential, &total)?;
    let mut response = SpinTaylor::new(generated, &table, &[])?;
    let labels = ["Fx".into(), "Fy".into(), "Fz".into()];

    for degree in 1..=order {
        let range = table.degree_range(degree);
        let terms = if degree == 1 {
            field
                .iter()
                .map(|fock| [fock.clone(), fock.clone()])
                .collect()
        } else {
            FrozenKernelJet::new(&calculator, &molecule, options, generated, &total)
                .with_seed(&seed)
                .spin_fock_taylor_fixed_geometry(degree, &response.densities, range.clone())?
        };
        for (index, mut fock) in range.zip(terms) {
            let (rotations, density) = response.known(&table, index)?;
            let [alpha, beta] = &density;
            let [base_alpha, base_beta] = &response.densities[0];
            let (fa, fb) = ucphf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                base_alpha,
                base_beta,
                alpha,
                beta,
            )?;
            fock[0].add_assign(&fa)?;
            fock[1].add_assign(&fb)?;
            response.densities.push(density);
            let label = format!(
                "open-shell electric Taylor response {}",
                table.describe(index, &labels)
            );
            response.complete(
                generated,
                options,
                &table,
                rotations,
                fock,
                &label,
                &controls.solver,
                controls.assembly.allow_unconverged,
            )?;
        }
    }
    let total_density = response
        .densities
        .into_iter()
        .map(|[mut alpha, beta]| {
            alpha.add_assign(&beta)?;
            Ok(alpha)
        })
        .collect::<Result<_>>()?;
    Ok((table, total_density, response.report))
}
