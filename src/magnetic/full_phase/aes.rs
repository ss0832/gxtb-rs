// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The complex, atom-centred AES moment factors in a London basis.

use crate::error::Result;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::integrals::{
    AES_MOMENT_POWERS, AesMomentBlockCache, AesShellPairMomentBlocks, GeneratedSccPotential,
    build_aes_moment_block_cache,
};
use crate::magnetic::london::{
    london_cartesian_delta_blocks, london_cartesian_first_moments, pair_wave_vector,
};
use crate::matrix::Matrix;

pub(super) fn cache(
    potential: &GeneratedSccPotential,
    field: [f64; 3],
) -> Result<Option<[AesMomentBlockCache; 2]>> {
    if !potential.aes_enabled || potential.aes_multipole_parameters.is_none() {
        return Ok(None);
    }
    let shells = &potential.shells;
    let mut re = if let Some(cache) = &potential.aes_moment_block_cache {
        cache.clone()
    } else {
        build_aes_moment_block_cache(shells, None)?
    };
    let mut im = AesMomentBlockCache::with_capacity(re.len());
    let functions: Vec<_> = shells
        .iter()
        .map(|shell| shell.cartesian_functions(&shell.coefficients))
        .collect();
    for (&(i, j), entry) in &mut re {
        let left = &shells[i];
        let right = &shells[j];
        let (wave, _) = pair_wave_vector(field, left.center, right.center);
        let phased_origin = |real: &mut [Matrix], origin| {
            let mut imaginary = vec![Matrix::zeros(left.ao_count, right.ao_count); real.len()];
            if wave != [0.0; 3] {
                let delta = london_cartesian_delta_blocks(
                    &functions[i],
                    &functions[j],
                    origin,
                    wave,
                    &AES_MOMENT_POWERS,
                )?;
                for ((real, imaginary), (dr, di)) in real.iter_mut().zip(&mut imaginary).zip(&delta)
                {
                    let spherical = |m| {
                        spherical_overlap_from_cartesian(
                            m,
                            left.angular_momentum,
                            right.angular_momentum,
                        )
                    };
                    real.add_assign(&spherical(dr)?)?;
                    *imaginary = spherical(di)?;
                }
            }
            Ok::<_, crate::error::GxtbError>(imaginary)
        };
        let left_gauge = phased_origin(&mut entry.left_gauge, left.center)?;
        let right_gauge = entry
            .right_gauge
            .as_mut()
            .map(|gauge| phased_origin(gauge, right.center))
            .transpose()?;
        im.insert(
            (i, j),
            AesShellPairMomentBlocks {
                left_gauge,
                right_gauge,
            },
        );
    }
    Ok(Some([re, im]))
}

/// Imaginary derivative of each atom-centred AES AO multipole, including the
/// scalar sector of the London phase.
pub(super) fn first(
    potential: &GeneratedSccPotential,
    field: [f64; 3],
    theta: &Matrix,
) -> Result<Option<AesMomentBlockCache>> {
    if !potential.aes_enabled || potential.aes_multipole_parameters.is_none() {
        return Ok(None);
    }
    let shells = &potential.shells;
    let owned_cache;
    let cache = match &potential.aes_moment_block_cache {
        Some(cache) => cache,
        None => {
            owned_cache = build_aes_moment_block_cache(shells, None)?;
            &owned_cache
        }
    };
    let mut derivative = AesMomentBlockCache::with_capacity(cache.len());
    let functions: Vec<_> = shells
        .iter()
        .map(|shell| shell.cartesian_functions(&shell.coefficients))
        .collect();
    for (&(i, j), entry) in cache {
        let left = &shells[i];
        let right = &shells[j];
        let (wave, midpoint) = pair_wave_vector(field, left.center, right.center);
        let phase = theta[(left.ao_offset, right.ao_offset)];
        let at_origin = |origin, bare: &[Matrix]| -> Result<Vec<Matrix>> {
            let moments = london_cartesian_first_moments(
                &functions[i],
                &functions[j],
                origin,
                midpoint,
                wave,
                &AES_MOMENT_POWERS,
            )?;
            bare.iter()
                .zip(&moments)
                .map(|(bare, moment)| {
                    let mut w = spherical_overlap_from_cartesian(
                        moment,
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    w.add_scaled_assign(bare, phase)?;
                    Ok(w)
                })
                .collect()
        };
        let left_gauge = at_origin(left.center, &entry.left_gauge)?;
        let right_gauge = entry
            .right_gauge
            .as_ref()
            .map(|bare| at_origin(right.center, bare))
            .transpose()?;
        derivative.insert(
            (i, j),
            AesShellPairMomentBlocks {
                left_gauge,
                right_gauge,
            },
        );
    }
    Ok(Some(derivative))
}
