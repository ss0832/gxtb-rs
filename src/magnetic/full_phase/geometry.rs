// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear derivatives of the operator factors `Δ = W − (production block)`.
//!
//! Every family of the finite-field functional is linear in its operator
//! factor at fixed SCC variables, and production already differentiates the
//! real block. What a displacement adds is
//!
//! ```text
//!   Σ_families ⟨A_re, d(Re Δ)/dR⟩ + ⟨A_im, d(Im Δ)/dR⟩ ,
//! ```
//!
//! `A_re` and `A_im` the adjoints of the energy in the real and the imaginary
//! channel, pulled back through the scalar phase. The derivative of the phase
//! itself is carried by [`crate::magnetic::gradient`].
//!
//! `Δ` reaches the geometry through the Gaussian centres and the pair wave
//! vector ([`london_cartesian_delta_centre_gradient`]), through the q-vSZP
//! contraction coefficients, which respond to the input charges and the
//! coordination numbers of every atom, and, family by family, through the
//! diatomic frame, the EHT prefactor and the anisotropy fields. Adjoints are
//! contracted pair by pair, so no `3N` family of AO matrices is stored.
//!
//! The field-dependent basis is that of
//! [Ditchfield](https://doi.org/10.1080/00268977400100711).

use crate::error::{GxtbError, Result};
use crate::formula::AesAtomicMultipolePotential;
use crate::formula::ContractedGaussian;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::integrals::{
    AES_MOMENT_POWERS, AES_QUAD_ROWCOL, GeneratedScfOptions, GeneratedScfState, ShellBasis,
    apply_acp_projector_spherical_scale, build_h0_anisotropy_atom_field_derivatives,
    build_h0_anisotropy_atom_fields, build_h0_anisotropy_pair_parameters,
    projector_cartesian_functions, quadrupole_second_moment_adjoint, response_scalar_dcn,
    response_scalar_dq, scaled_spherical_derivs_from_cartesian,
};
use crate::magnetic::giao::DIPOLE_POWERS;
use crate::magnetic::london::{
    MomentCentre, OVERLAP_POWERS, london_cartesian_delta_blocks,
    london_cartesian_delta_centre_gradient, pair_wave_vector,
};
use crate::matrix::Matrix;

use super::{FullOperatorBlocks, channel_scaled_block, for_each_acp_projector_shell};

/// Energy adjoints of every operator factor, already pulled back through the
/// scalar pair phase. Index 0 is the real channel, 1 the imaginary one.
pub(in crate::magnetic) struct OperatorFactorAdjoints<'a> {
    /// `∂E/∂W^S`: shell potentials, exchange metric, spin, Zeeman and Pulay.
    pub overlap: [Matrix; 2],
    /// `P_eff` and `P_eff′` of the total density.
    pub density: [&'a Matrix; 2],
    /// Atomic multipole potentials of the anisotropic electrostatics.
    pub aes: &'a [AesAtomicMultipolePotential],
    /// `∂E/∂W^V` of the ACP projector rows.
    pub acp: Option<[Matrix; 2]>,
}

/// A pair block and its derivatives: `value[channel]`, `centre[axis][channel]`
/// for the bra atom, and the four coefficient responses
/// `[left dq, left dCN, right dq, right dCN]`.
struct PairFamily {
    centre: [[Matrix; 2]; 3],
    responses: [Option<[Matrix; 2]>; 4],
}

type Blocks = Vec<(Matrix, Matrix)>;

fn nonzero(values: &[f64]) -> bool {
    values.iter().any(|value| *value != 0.0)
}

/// The contraction `Σ_μν (A_μν ± A_νμ) X_μν` of one unordered shell pair.
/// The real channel of a Hermitian block is symmetric, the imaginary one
/// antisymmetric.
fn contract(adjoint: [&Matrix; 2], block: &[Matrix; 2], left: usize, right: usize) -> f64 {
    let mut sum = 0.0;
    for row in 0..block[0].nrows() {
        for col in 0..block[0].ncols() {
            let (mu, nu) = (left + row, right + col);
            sum += (adjoint[0][(mu, nu)] + adjoint[0][(nu, mu)]) * block[0][(row, col)]
                + (adjoint[1][(mu, nu)] - adjoint[1][(nu, mu)]) * block[1][(row, col)];
        }
    }
    sum
}

/// Scatter the coefficient-response contractions of one shell pair over every
/// displaced atom.
fn add_responses(
    gradient: &mut [[f64; 3]],
    values: [f64; 4],
    left: Option<&ShellBasis>,
    right: &ShellBasis,
    options: &GeneratedScfOptions,
    coordination: &[Vec<[f64; 3]>],
) {
    if values == [0.0; 4] {
        return;
    }
    for (moved, row) in gradient.iter_mut().enumerate() {
        for (axis, entry) in row.iter_mut().enumerate() {
            if let Some(left) = left {
                *entry += values[0] * response_scalar_dq(left, moved, axis, options)
                    + values[1] * response_scalar_dcn(left, moved, axis, coordination);
            }
            *entry += values[2] * response_scalar_dq(right, moved, axis, options)
                + values[3] * response_scalar_dcn(right, moved, axis, coordination);
        }
    }
}

fn add_centre(gradient: &mut [[f64; 3]], atoms: [usize; 2], axis: usize, value: f64) {
    gradient[atoms[0]][axis] += value;
    gradient[atoms[1]][axis] -= value;
}

/// Contraction coefficients of one side: the value and its two responses.
struct Side {
    value: Vec<ContractedGaussian>,
    dq: Option<Vec<ContractedGaussian>>,
    dcn: Option<Vec<ContractedGaussian>>,
}

impl Side {
    fn raw(shell: &ShellBasis, charges: bool) -> Self {
        let response = &shell.response;
        Self {
            value: shell.cartesian_functions(&shell.coefficients),
            dq: (charges && nonzero(&response.dcoeff_dq))
                .then(|| shell.cartesian_functions(&response.dcoeff_dq)),
            dcn: nonzero(&response.dcoeff_dcn)
                .then(|| shell.cartesian_functions(&response.dcoeff_dcn)),
        }
    }

    fn core(shell: &ShellBasis, charges: bool) -> Self {
        let response = &shell.h0_response;
        Self {
            value: shell.h0_cartesian_functions(&response.coeff),
            dq: (charges && nonzero(&response.dcoeff_dq))
                .then(|| shell.h0_cartesian_functions(&response.dcoeff_dq)),
            dcn: nonzero(&response.dcoeff_dcn)
                .then(|| shell.h0_cartesian_functions(&response.dcoeff_dcn)),
        }
    }

    fn fixed(value: Vec<ContractedGaussian>) -> Self {
        Self {
            value,
            dq: None,
            dcn: None,
        }
    }
}

/// `Δ` with each responding coefficient vector substituted in turn. `Δ` is
/// linear in the coefficients of either side.
fn response_blocks(
    left: &Side,
    right: &Side,
    origin: [f64; 3],
    wave: [f64; 3],
    powers: &[[usize; 3]],
) -> Result<[Option<Blocks>; 4]> {
    if wave == [0.0; 3] {
        return Ok([None, None, None, None]);
    }
    let build = |a: Option<&Vec<ContractedGaussian>>, b: Option<&Vec<ContractedGaussian>>| {
        match (a, b) {
            (Some(a), Some(b)) => {
                london_cartesian_delta_blocks(a, b, origin, wave, powers).map(Some)
            }
            _ => Ok(None),
        }
    };
    Ok([
        build(left.dq.as_ref(), Some(&right.value))?,
        build(left.dcn.as_ref(), Some(&right.value))?,
        build(Some(&left.value), right.dq.as_ref())?,
        build(Some(&left.value), right.dcn.as_ref())?,
    ])
}

/// The spherical derivative family of a linear combination of moment blocks,
/// `Σ_k c_k ⟨(r−o)^{n_k}⟩`, with the plain Cartesian-to-spherical transform.
fn spherical_family(
    left: &Side,
    right: &Side,
    [left_centre, right_centre]: [[f64; 3]; 2],
    [left_l, right_l]: [usize; 2],
    origin: MomentCentre,
    field: [f64; 3],
    powers: &[[usize; 3]],
    coefficients: &[f64],
) -> Result<PairFamily> {
    let (wave, _) = pair_wave_vector(field, left_centre, right_centre);
    let point = match origin {
        MomentCentre::Left => left_centre,
        MomentCentre::Right => right_centre,
    };
    let combine = |blocks: &mut dyn Iterator<Item = (&Matrix, &Matrix)>| -> Result<[Matrix; 2]> {
        let mut sums: Option<[Matrix; 2]> = None;
        for ((re, im), &c) in blocks.zip(coefficients) {
            let [a, b] = sums.get_or_insert_with(|| {
                [Matrix::zeros(re.nrows(), re.ncols()), Matrix::zeros(re.nrows(), re.ncols())]
            });
            a.add_scaled_assign(re, c)?;
            b.add_scaled_assign(im, c)?;
        }
        let [a, b] = sums.expect("at least one moment block");
        Ok([
            spherical_overlap_from_cartesian(&a, left_l, right_l)?,
            spherical_overlap_from_cartesian(&b, left_l, right_l)?,
        ])
    };
    let gradient =
        london_cartesian_delta_centre_gradient(&left.value, &right.value, origin, field, powers);
    let axis = |a: usize| combine(&mut gradient.iter().map(|block| (&block[a].0, &block[a].1)));
    let centre = [axis(0)?, axis(1)?, axis(2)?];
    let mut responses = [None, None, None, None];
    for (target, blocks) in responses
        .iter_mut()
        .zip(response_blocks(left, right, point, wave, powers)?)
    {
        if let Some(blocks) = blocks {
            *target = Some(combine(&mut blocks.iter().map(|(re, im)| (re, im)))?);
        }
    }
    Ok(PairFamily { centre, responses })
}

/// The effective moment coefficients of one atom's multipole potential, in
/// the order and with the partition weight of the production AES Fock.
fn aes_coefficients(potentials: &[AesAtomicMultipolePotential], atom: usize) -> [f64; 9] {
    let mut out = [0.0; 9];
    for potential in potentials {
        for (target, value) in out.iter_mut().zip(potential.dipole_potential[atom]) {
            *target -= 0.5 * value;
        }
        for (target, &(row, col)) in out[3..].iter_mut().zip(AES_QUAD_ROWCOL.iter()) {
            *target -= 0.5
                * quadrupole_second_moment_adjoint(potential.quadrupole_potential[atom], row, col);
        }
    }
    out
}

/// `Σ ⟨A, dΔ/dR⟩` over every operator factor of the finite-field functional.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when the state lacks the EHT distance table
/// that the prefactor derivative needs.
pub(in crate::magnetic) fn operator_factor_gradient(
    state: &GeneratedScfState,
    field: [f64; 3],
    blocks: &FullOperatorBlocks,
    adjoints: &OperatorFactorAdjoints<'_>,
) -> Result<Vec<[f64; 3]>> {
    let potential = &state.scc_potential;
    let options = &state.scc_options;
    let shells = &potential.shells;
    let nat = potential.molecule.len();
    let coordination = &state.coordination.basis_derivatives;
    let charges = options.initial_charge_derivatives.is_some();
    let mut gradient = vec![[0.0; 3]; nat];
    if field == [0.0; 3] {
        return Ok(gradient);
    }

    let electronic = &state.electronic_state;
    let distances = electronic.h0_interatomic_distances.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the full-operator London gradient needs the H0 interatomic distances".into(),
        )
    })?;
    // H0 = prefactor ∘ S̃. The EHT gradient reads the density only through
    // `P_μν + P_νμ` over the upper triangle, so the antisymmetric product
    // `P_eff′ ∘ Im ΔS̃` enters as the symmetric matrix with the same triangle.
    let eht_shells: Vec<_> = shells.iter().map(|shell| shell.h0_shell).collect();
    let mirrored = |matrix: &Matrix| {
        let mut out = Matrix::zeros(matrix.nrows(), matrix.ncols());
        for mu in 0..matrix.nrows() {
            for nu in (mu + 1)..matrix.ncols() {
                out[(mu, nu)] = matrix[(mu, nu)];
                out[(nu, mu)] = matrix[(mu, nu)];
            }
        }
        out
    };
    for (density, delta) in [
        (adjoints.density[0], &blocks.scaled_delta.re),
        (adjoints.density[1], &blocks.scaled_delta.im),
    ] {
        let eht = crate::formula::h0::eht_energy_cartesian_gradient(
            &mirrored(density),
            &mirrored(delta),
            &potential.ao_shell,
            &eht_shells,
            distances,
            nat,
            &[],
            electronic.h0_pair_distance_derivatives.as_ref(),
            electronic.h0_shell_level_derivatives.as_deref().unwrap_or(&[]),
        )?;
        for (target, value) in gradient.iter_mut().zip(&eht.gradient) {
            for axis in 0..3 {
                target[axis] += value[axis];
            }
        }
    }
    let prefactor = super::eht_prefactor_matrix(state)?;
    let scaled_adjoint = adjoints.density.map(|density| {
        let mut out = density.clone();
        for (value, factor) in out.data_mut().iter_mut().zip(prefactor.data()) {
            *value *= factor;
        }
        out
    });

    let anisotropy = if electronic.h0_anisotropy.is_some() {
        let parameters =
            build_h0_anisotropy_pair_parameters(&potential.molecule, &potential.parameters.gxtb())?;
        Some((
            build_h0_anisotropy_atom_fields(&potential.molecule, &parameters)?,
            build_h0_anisotropy_atom_field_derivatives(&potential.molecule, &parameters)?,
        ))
    } else {
        None
    };
    // The energy adjoint of each atom's anisotropy field.
    let mut field_adjoint = vec![[0.0; 3]; nat];
    let aes_enabled = potential.aes_enabled && potential.aes_multipole_parameters.is_some();

    let raw: Vec<Side> = shells.iter().map(|shell| Side::raw(shell, charges)).collect();
    let core: Vec<Side> = shells.iter().map(|shell| Side::core(shell, charges)).collect();
    for (i, left) in shells.iter().enumerate() {
        for (j, right) in shells.iter().enumerate().skip(i + 1) {
            if left.atom_index == right.atom_index {
                continue;
            }
            let atoms = [left.atom_index, right.atom_index];
            let centres = [left.center, right.center];
            let angular = [left.angular_momentum, right.angular_momentum];
            let mut add = |family: &PairFamily, adjoint: [&Matrix; 2]| {
                for axis in 0..3 {
                    let value =
                        contract(adjoint, &family.centre[axis], left.ao_offset, right.ao_offset);
                    add_centre(&mut gradient, atoms, axis, value);
                }
                let values = std::array::from_fn(|k| {
                    family.responses[k].as_ref().map_or(0.0, |block| {
                        contract(adjoint, block, left.ao_offset, right.ao_offset)
                    })
                });
                add_responses(&mut gradient, values, Some(left), right, options, coordination);
            };

            let overlap = spherical_family(
                &raw[i], &raw[j], centres, angular, MomentCentre::Left, field,
                &OVERLAP_POWERS, &[1.0],
            )?;
            add(&overlap, [&adjoints.overlap[0], &adjoints.overlap[1]]);

            let scaled = scaled_family(&core[i], &core[j], left, right, field, options)?;
            add(&scaled, [&scaled_adjoint[0], &scaled_adjoint[1]]);

            for (origin, atom) in [
                (MomentCentre::Left, left.atom_index),
                (MomentCentre::Right, right.atom_index),
            ] {
                if aes_enabled {
                    let coefficients = aes_coefficients(adjoints.aes, atom);
                    if nonzero(&coefficients) {
                        let family = spherical_family(
                            &raw[i], &raw[j], centres, angular, origin, field,
                            &AES_MOMENT_POWERS, &coefficients,
                        )?;
                        add(&family, adjoints.density);
                    }
                }
                if let Some((fields, _)) = &anisotropy {
                    let coefficients = fields[atom].map(|value| -0.5 * value);
                    let family = spherical_family(
                        &raw[i], &raw[j], centres, angular, origin, field,
                        &DIPOLE_POWERS, &coefficients,
                    )?;
                    add(&family, adjoints.density);
                }
            }
            if anisotropy.is_some() {
                let (wave, _) = pair_wave_vector(field, left.center, right.center);
                if wave != [0.0; 3] {
                    for (origin, atom) in
                        [(left.center, left.atom_index), (right.center, right.atom_index)]
                    {
                        let moments = london_cartesian_delta_blocks(
                            &raw[i].value, &raw[j].value, origin, wave, &DIPOLE_POWERS,
                        )?;
                        for (axis, (re, im)) in moments.iter().enumerate() {
                            let block = [
                                spherical_overlap_from_cartesian(re, angular[0], angular[1])?,
                                spherical_overlap_from_cartesian(im, angular[0], angular[1])?,
                            ];
                            field_adjoint[atom][axis] -= 0.5
                                * contract(adjoints.density, &block, left.ao_offset, right.ao_offset);
                        }
                    }
                }
            }
        }
    }
    if let Some((_, derivatives)) = &anisotropy {
        for (component, rows) in derivatives.iter().enumerate() {
            let value: f64 = rows
                .iter()
                .zip(&field_adjoint)
                .map(|(d, a)| d[0] * a[0] + d[1] * a[1] + d[2] * a[2])
                .sum();
            gradient[component / 3][component % 3] += value;
        }
    }

    if let Some(acp) = &adjoints.acp {
        for_each_acp_projector_shell(potential, options, |atom, l, exponent, row_offset| {
            let centre = potential.molecule.atoms()[atom].position;
            let projector = Side::fixed(projector_cartesian_functions(centre, l, exponent, 1.0));
            for (shell, side) in shells.iter().zip(&raw) {
                if shell.atom_index == atom {
                    continue;
                }
                let mut family = spherical_family(
                    &projector, side, [centre, shell.center], [l, shell.angular_momentum],
                    MomentCentre::Left, field, &OVERLAP_POWERS, &[1.0],
                )?;
                let value_of = |pair: &mut [Matrix; 2]| -> Result<f64> {
                    let mut sum = 0.0;
                    for (block, adjoint) in pair.iter_mut().zip(acp) {
                        apply_acp_projector_spherical_scale(block, l)?;
                        for row in 0..block.nrows() {
                            for col in 0..block.ncols() {
                                sum += adjoint[(row_offset + row, shell.ao_offset + col)]
                                    * block[(row, col)];
                            }
                        }
                    }
                    Ok(sum)
                };
                for axis in 0..3 {
                    let value = value_of(&mut family.centre[axis])?;
                    add_centre(&mut gradient, [atom, shell.atom_index], axis, value);
                }
                let mut values = [0.0; 4];
                for (target, block) in values.iter_mut().zip(&mut family.responses) {
                    if let Some(block) = block {
                        *target = value_of(block)?;
                    }
                }
                add_responses(&mut gradient, values, None, shell, options, coordination);
            }
            Ok(())
        })?;
    }
    Ok(gradient)
}

/// The H0 scaled overlap: the diatomic frame turns with the bond.
fn scaled_family(
    left_side: &Side,
    right_side: &Side,
    left: &ShellBasis,
    right: &ShellBasis,
    field: [f64; 3],
    options: &GeneratedScfOptions,
) -> Result<PairFamily> {
    let scales = options.diatomic_scales;
    let (wave, midpoint) = pair_wave_vector(field, left.center, right.center);
    let gradient = london_cartesian_delta_centre_gradient(
        &left_side.value,
        &right_side.value,
        MomentCentre::Left,
        field,
        &OVERLAP_POWERS,
    )
    .remove(0);
    let value = if wave == [0.0; 3] {
        let (rows, cols) = (gradient[0].0.nrows(), gradient[0].0.ncols());
        (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols))
    } else {
        london_cartesian_delta_blocks(
            &left_side.value,
            &right_side.value,
            midpoint,
            wave,
            &OVERLAP_POWERS,
        )?
        .remove(0)
    };
    let [x, y, z] = gradient;
    let (_, re) = scaled_spherical_derivs_from_cartesian(
        left, right, &value.0, &[x.0, y.0, z.0], scales,
    )?;
    let (_, im) = scaled_spherical_derivs_from_cartesian(
        left, right, &value.1, &[x.1, y.1, z.1], scales,
    )?;
    let [rx, ry, rz] = re;
    let [ix, iy, iz] = im;
    let mut responses = [None, None, None, None];
    for (target, blocks) in responses.iter_mut().zip(response_blocks(
        left_side, right_side, midpoint, wave, &OVERLAP_POWERS,
    )?) {
        if let Some(blocks) = blocks {
            let scaled = |cartesian: &Matrix| {
                let spherical = spherical_overlap_from_cartesian(
                    cartesian,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                channel_scaled_block(&spherical, left, right, scales)
            };
            *target = Some([scaled(&blocks[0].0)?, scaled(&blocks[0].1)?]);
        }
    }
    Ok(PairFamily {
        centre: [[rx, ix], [ry, iy], [rz, iz]],
        responses,
    })
}
