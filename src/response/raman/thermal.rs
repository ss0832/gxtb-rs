// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Isothermal nonresonant Raman response at fixed spin populations.
//!
//! At the Mermin stationary density, the free-energy nuclear derivative is
//! A_R(P, F) - Tr(S_R W), where A_R is the explicit nuclear derivative at
//! fixed AO density, and W is the energy-weighted density. Differentiating
//! this identity twice in the electric field yields the (R, F, F) derivative.
//! The explicit contributions are F_R contracted with P_FF, the nuclear
//! derivative of the Fock kernel contracted with two P_F, and the two
//! mixed electric and nuclear Fock terms. The Pulay term is -Tr(S_R W_FF).
//! Electronic occupations and chemical potentials are relaxed in P_F and P_FF.
//!
//! [Mermin](https://doi.org/10.1103/PhysRev.137.A1441)
//! [Rubensson](https://doi.org/10.1137/23M1580589)
//! [Porezag and Pederson](https://doi.org/10.1103/PhysRevB.54.7830)

use rayon::prelude::*;

use super::{
    RamanDerivatives, RamanOptions, field_geometry_frozen_fock, spin_kernel_geometry_bilinear,
};
use crate::calculator::GxtbCalculator;
use crate::hessian::fock_geometry::{
    analytic_fock_geometry_derivatives_all, analytic_spin_fock_geometry_derivatives,
};
use crate::response::dynamic_beta::damped::equilibrium;
use crate::response::kernel_geometry::coupling_geometry_bilinear;
use crate::response::observables::RAMAN_DALPHA_DR;
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbError, Molecule, Result};

pub(super) fn analytic_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    let response = equilibrium::field_pairs(&mut generated, options, &raman.solver)?;
    const CALLER: &str = "isothermal analytic Raman";
    response.status.check(CALLER, &raman.assembly)?;

    let mut mixed = Vec::with_capacity(3);
    for axis in 0..3 {
        mixed.push(field_geometry_frozen_fock(
            calculator,
            molecule,
            options,
            &mut generated,
            axis,
        )?);
    }
    let state = &generated.electronic_state;
    let missing = |what| GxtbError::InvalidInput(format!("{CALLER} requires {what}"));
    let total = state
        .density
        .as_ref()
        .ok_or_else(|| missing("the total density"))?;
    let overlap = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("the overlap derivatives"))?;
    let count = 3 * molecule.len();
    if overlap.len() != count {
        return Err(missing("one overlap derivative per nuclear coordinate"));
    }
    let mut first_total = response.first.each_ref().map(|spin| spin[0].clone());
    let spin_kernel;
    let geometry = if let Some(alpha) = &state.alpha_density {
        let beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("the beta density"))?;
        for (axis, total) in first_total.iter_mut().enumerate() {
            total.add_assign(&response.first[axis][1])?;
        }
        spin_kernel = Some(spin_kernel_geometry_bilinear(
            calculator,
            molecule,
            options,
            &generated,
            total,
            response.first.each_ref().map(|axis| &axis[0]),
            response.first.each_ref().map(|axis| &axis[1]),
        )?);
        (0..count)
            .into_par_iter()
            .map(|coordinate| {
                let (a, b) = analytic_spin_fock_geometry_derivatives(
                    calculator, molecule, options, &generated, alpha, beta, coordinate,
                )?;
                Ok(vec![a, b])
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        spin_kernel = None;
        analytic_fock_geometry_derivatives_all(calculator, molecule, options, &generated, total)?
            .into_iter()
            .map(|matrix| vec![matrix])
            .collect()
    };

    let mut dalpha_dr = vec![[[0.0; 3]; 3]; count];
    for pair in &response.pairs {
        let [a, b] = pair.axes;
        let kernel: Vec<f64> = if let Some(spin_kernel) = &spin_kernel {
            spin_kernel
                .iter()
                .map(|tensor| tensor[a][b])
                .collect::<Vec<_>>()
        } else {
            coupling_geometry_bilinear(
                calculator,
                molecule,
                options,
                &generated,
                &first_total[a],
                &first_total[b],
            )?
            .into_iter()
            .map(|value| 0.5 * value)
            .collect()
        };
        for coordinate in 0..count {
            let mut derivative = kernel[coordinate];
            for (column, density) in geometry[coordinate].iter().zip(&pair.density) {
                derivative += column.trace_product(density)?;
            }
            derivative += mixed[a][coordinate].trace_product(&first_total[b])?;
            derivative += mixed[b][coordinate].trace_product(&first_total[a])?;
            derivative -= overlap[coordinate].trace_product(&pair.energy_weighted_density)?;
            if !derivative.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "{CALLER} produced a non-finite value at coordinate {coordinate}"
                )));
            }
            dalpha_dr[coordinate][a][b] = -derivative;
            dalpha_dr[coordinate][b][a] = -derivative;
        }
    }
    Ok(RamanDerivatives {
        dalpha_dr,
        converged: response.status.converged,
        max_cg_residual: response.status.max_residual,
        warnings: response.warnings,
        solve_count: 3 + response.pairs.len(),
        observable: RAMAN_DALPHA_DR,
        provenance: response.status.provenance(),
    })
}
