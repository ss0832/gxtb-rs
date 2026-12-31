// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Atom-centred operators folded with the magnetic translations.
//!
//! The metric, the core and the ACP projectors are phased on the images of
//! the primitive cell. The AES moments and the H0 anisotropy are stored for
//! the shell pairs of the magnetic supercell instead, so their pair phase is
//! looked up from the columns of the two shells and the supercell image.

use super::{MagneticImagePlacement, MagneticSupercell};
use crate::error::{GxtbError, Result};
use crate::integrals::{
    AesMomentBlockCache, GeneratedScfState, build_phased_aes_moment_block_caches,
    periodic_h0_anisotropy_image_blocks,
};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::matrix::Matrix;

/// The AES moments of the magnetic supercell and the phased anisotropy with
/// its deviation from the ordinary Γ matrix at zero phase.
pub(super) struct ImageOperators {
    pub(super) aes: Option<[AesMomentBlockCache; 2]>,
    pub(super) anisotropy: Option<(ComplexMatrix, f64)>,
}

impl MagneticSupercell<'_> {
    pub(super) fn image_operators(&self, state: &GeneratedScfState) -> Result<ImageOperators> {
        let potential = &state.scc_potential;
        let shells = &potential.shells;
        let q = self.flux.denominator;
        let lattice = potential.molecule.cell().ok_or_else(|| {
            GxtbError::InvalidInput("magnetic image operators need a periodic reference".into())
        })?;
        if shells.len() % q != 0 {
            return Err(GxtbError::InvalidInput(
                "the shells of the Γ reference do not tile the magnetic supercell".into(),
            ));
        }
        let per_column = shells.len() / q;
        let geometry = self.transverse_magnetic_geometry()?;
        let axis = self.cell.plane.0;
        let placement = |left: usize, right: usize, image: [i32; 3]| -> MagneticImagePlacement {
            let (column, wrapped) = (left / per_column, right / per_column);
            let mut translation = image.map(i64::from);
            translation[axis] = translation[axis] * q as i64 + wrapped as i64 - column as i64;
            self.place_image(column, translation, geometry)
        };
        let phase = |left: usize, right: usize, image: [i32; 3]| -> [f64; 2] {
            let value = self.image_phase_at(
                &placement(left, right, image),
                shells[left % per_column].center,
                shells[right % per_column].center,
            );
            [value.re, value.im]
        };
        let aes = if potential.aes_enabled && potential.aes_multipole_parameters.is_some() {
            Some(build_phased_aes_moment_block_caches(
                shells, lattice, &phase,
            )?)
        } else {
            None
        };
        let anisotropy = match state.electronic_state.h0_anisotropy.as_ref() {
            None => None,
            Some(stored) => {
                if state.scc_options.h0_anisotropy.is_some() {
                    return Err(GxtbError::InvalidInput(
                        "a supplied H0 anisotropy matrix has no lattice-image decomposition to \
                         attach magnetic translations to; let the Γ reference generate it"
                            .into(),
                    ));
                }
                let n = state.ao_count;
                let mut plain = Matrix::zeros(n, n);
                let mut phased = ComplexMatrix::zeros(n, n);
                for (item, block) in periodic_h0_anisotropy_image_blocks(
                    &potential.parameters.gxtb(),
                    &potential.molecule,
                    shells,
                    &state.scc_options,
                )? {
                    let (left, right) = (&shells[item.left], &shells[item.right]);
                    let [re, im] = phase(item.left, item.right, item.image);
                    for row in 0..left.ao_count {
                        for col in 0..right.ao_count {
                            let (mu, nu) = (left.ao_offset + row, right.ao_offset + col);
                            let value = block[(row, col)];
                            plain[(mu, nu)] += value;
                            phased.re[(mu, nu)] += re * value;
                            phased.im[(mu, nu)] += im * value;
                            // Each opposite image of a shell with itself is
                            // its own item; distinct shells are stored once.
                            if item.left != item.right {
                                plain[(nu, mu)] += value;
                                phased.re[(nu, mu)] += re * value;
                                phased.im[(nu, mu)] -= im * value;
                            }
                        }
                    }
                }
                let defect = plain.sub(stored)?.max_abs();
                if !defect.is_finite() || defect > 1.0e-9 {
                    return Err(GxtbError::InvalidInput(format!(
                        "the unfolded H0 anisotropy differs from the ordinary Γ reference by \
                         {defect:.6e} Hartree"
                    )));
                }
                Some((phased, defect))
            }
        };
        Ok(ImageOperators { aes, anisotropy })
    }
}
