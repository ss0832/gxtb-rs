// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic partial nuclear derivative of the stationary Floquet action at one field phase.
//! The moving-AO metric term follows Pulay (1969), DOI 10.1080/00268976900100941. The photon contribution to the energy-weighted density is derived for the action in docs/floquet-validation.md.

use super::scc::DensityKernel;
use crate::magnetic::gradient::magnetic_field_gradient;
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::{LondonPhaseModel, MagneticFieldOptions, MagneticModel};
use crate::{GeneratedScfState, GxtbCalculator, Result};
use faer::{Mat, c64};

pub(super) fn phase_gradient(
    calc: &GxtbCalculator,
    state: &mut GeneratedScfState,
    kernel: DensityKernel,
    electric_field: [f64; 3],
    omega: f64,
    orbitals: &Mat<c64>,
    modes: &Mat<c64>,
    photons: &Mat<c64>,
    energies: &[f64],
) -> Result<Vec<[f64; 3]>> {
    state.electronic_state.electric_field = Some(electric_field);
    state.scc_options.electric_field = Some(electric_field);
    state.scc_potential.electric_field = Some(electric_field);
    let u = orbitals * modes;
    let weighted = Mat::from_fn(modes.nrows(), modes.ncols(), |i, a| {
        energies[a] * modes[(i, a)] - omega * photons[(i, a)]
    });
    let v = orbitals * weighted;
    let p = &u * u.adjoint();
    let uv = &u * v.adjoint();
    let mut density = ComplexMatrix::zeros(p.nrows(), p.ncols());
    let mut multiplier = ComplexMatrix::zeros(p.nrows(), p.ncols());
    for i in 0..p.nrows() {
        for j in 0..p.ncols() {
            density.re[(i, j)] = 2. * p[(i, j)].re;
            if kernel == DensityKernel::FullComplex {
                density.im[(i, j)] = 2. * p[(i, j)].im;
            }
            let w = uv[(i, j)] + uv[(j, i)].conj();
            multiplier.re[(i, j)] = w.re;
            multiplier.im[(i, j)] = w.im;
        }
    }
    let config = MagneticFieldOptions {
        model: MagneticModel::LondonPhaseInheritance,
        phase_model: LondonPhaseModel::PairMidpoint,
        ..MagneticFieldOptions::default()
    };
    Ok(magnetic_field_gradient(calc, state, [0.; 3], &config, &density, &multiplier)?.gradient)
}
