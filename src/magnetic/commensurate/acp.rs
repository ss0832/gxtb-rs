// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pair-midpoint magnetic fold of the rectangular ACP projection operator.
//!
//! Each projector and AO are transported with the electronic magnetic
//! boundary condition before forming the separable potential `A† W A`.
//! See [Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038) and
//! [Ditchfield (1974)](https://doi.org/10.1080/00268977400100711).

use faer::{Mat, c64};

use super::MagneticSupercell;
use crate::error::{GxtbError, Result};
use crate::formula::spherical_shell_size;
use crate::integrals::{
    GeneratedScfState, ShellBasis, acp_projector_shell_overlap, active_acp_projectors,
    periodic_acp_cutoff, projector_cartesian_functions,
};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, norm};

impl MagneticSupercell<'_> {
    pub(super) fn acp_at_gamma(
        &self,
        state: &GeneratedScfState,
        primitive: &Molecule,
        shells: &[ShellBasis],
    ) -> Result<Option<(Mat<c64>, f64)>> {
        let potential = &state.scc_potential;
        let Some(stored) = &potential.acp_projector_overlap else {
            return Ok(None);
        };
        let weights = potential.acp_projector_weights.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("magnetic ACP requires the reference projector weights".into())
        })?;
        let q = self.flux.denominator;
        let specs =
            active_acp_projectors(&potential.parameters.gxtb(), primitive, &state.scc_options);
        let rows_per_cell: usize = specs
            .iter()
            .map(|spec| spherical_shell_size(spec.angular))
            .sum();
        let columns_per_cell = self.cell.orbitals();
        let (rows, columns) = (stored.nrows(), stored.ncols());
        if rows == 0
            || q.checked_mul(rows_per_cell) != Some(rows)
            || q.checked_mul(columns_per_cell) != Some(columns)
            || weights.len() != rows
            || weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(GxtbError::InvalidInput(
                "the primitive ACP projectors and weights do not tile the magnetic Γ reference"
                    .into(),
            ));
        }
        let lattice = &self.cell.lattice;
        let geometry = self.transverse_magnetic_geometry()?;
        let cutoff = periodic_acp_cutoff(specs.iter().map(|spec| spec.exponent), shells);
        let translations = crate::periodic::lattice_translations_within(
            lattice,
            cutoff,
            crate::periodic::pair_margin(lattice, primitive.atoms()),
        )?;
        let placements = translations
            .iter()
            .map(|image| {
                (0..q)
                    .map(|column| self.place_image(column, image.n.map(i64::from), geometry))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
        let mut unfolded_reference = Matrix::zeros(rows, columns);
        let mut phased = Mat::<c64>::zeros(rows, columns);
        let mut projector_row = 0;
        for spec in specs {
            let center = primitive.atoms()[spec.atom_index].position;
            let functions = projector_cartesian_functions(center, spec.angular, spec.exponent, 1.0);
            let row_count = spherical_shell_size(spec.angular);
            for shell in shells {
                let mut shifted = shell.clone();
                for (image, image_placements) in translations.iter().zip(&placements) {
                    shifted.center =
                        std::array::from_fn(|axis| shell.center[axis] + image.translation[axis]);
                    let distance = norm(std::array::from_fn(|axis| {
                        center[axis] - shifted.center[axis]
                    }));
                    if !image.is_home() && distance > cutoff {
                        continue;
                    }
                    let block =
                        acp_projector_shell_overlap(&functions, spec.angular, &shifted, h0_basis)?;
                    for placement in image_placements {
                        let row = placement.column * rows_per_cell + projector_row;
                        let col = placement.wrapped_column * columns_per_cell + shell.ao_offset;
                        let phase = self.image_phase_at(placement, center, shell.center);
                        for i in 0..row_count {
                            for j in 0..shell.ao_count {
                                let value = block[(i, j)];
                                unfolded_reference[(row + i, col + j)] += value;
                                phased[(row + i, col + j)] += phase * value;
                            }
                        }
                    }
                }
            }
            projector_row += row_count;
        }
        let defect = unfolded_reference.sub(stored)?.max_abs();
        if !defect.is_finite() || defect > 1e-9 {
            return Err(GxtbError::InvalidInput(format!(
                "the unfolded ACP overlap differs from the ordinary Γ reference by {defect:.6e}"
            )));
        }
        let weighted = Mat::from_fn(rows, columns, |i, j| phased[(i, j)] * weights[i]);
        Ok(Some((phased.adjoint() * weighted, defect)))
    }
}
