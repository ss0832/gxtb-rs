// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Differentiation of occupied density projectors in the moving physical AO
//! metric. See Pulay's moving-basis treatment, <https://doi.org/10.1080/00268976900100941>.
//! The density formulas use derivatives of the Gram matrix and require no
//! choice of eigenvectors inside an occupied degenerate space.

use crate::Result;
use crate::matrix::Matrix;
use crate::virtual_orbitals::{canonical_space, congruence, invalid};

pub(super) struct DensityResponse {
    pub value: Matrix,
    pub derivative: Matrix,
}

/// For a full-rank occupied frame `C`, differentiate `C(CᵀSC)⁻¹Cᵀ`.
pub(super) fn density_response(
    frame: &Matrix,
    dframe: &Matrix,
    metric: &Matrix,
    dmetric: &Matrix,
) -> Result<DensityResponse> {
    let n = frame.nrows();
    let occupied = frame.ncols();
    if occupied == 0 {
        return Ok(DensityResponse {
            value: Matrix::zeros(n, n),
            derivative: Matrix::zeros(n, n),
        });
    }
    let gram = congruence(metric, frame)?;
    let inverse_sqrt = canonical_space(&gram, 1e-12, occupied)?;
    if inverse_sqrt.ncols() != occupied {
        return Err(invalid("the occupied physical Gram matrix loses rank"));
    }
    let inverse = inverse_sqrt.mul(&inverse_sqrt.transpose())?;
    let dual_frame = frame.mul(&inverse)?;
    let value = dual_frame.mul(&frame.transpose())?;
    let mut dgram = congruence(dmetric, frame)?;
    let frame_change = dframe.transpose_mul(&metric.mul(frame)?)?;
    dgram.add_assign(&frame_change)?;
    dgram.add_assign(&frame_change.transpose())?;
    let direct = dframe.mul(&dual_frame.transpose())?;
    let mut derivative = direct.transpose();
    derivative.add_assign(&direct)?;
    derivative.add_scaled_assign(&dual_frame.mul(&dgram.mul(&dual_frame.transpose())?)?, -1.0)?;
    Ok(DensityResponse { value, derivative })
}

/// Transport an S-orthonormal occupied frame with the symmetric metric gauge,
/// `Cᵀ S C′ = −Cᵀ S′ C/2`. For `P = C Cᵀ` this gives
/// `C′ = P′ S C + P S′ C/2`, including its occupied–virtual rotation.
pub(super) fn frame_derivative(
    frame: &Matrix,
    density: &DensityResponse,
    metric: &Matrix,
    dmetric: &Matrix,
) -> Result<Matrix> {
    let mut result = density.derivative.mul(&metric.mul(frame)?)?;
    result.add_scaled_assign(&density.value.mul(&dmetric.mul(frame)?)?, 0.5)?;
    Ok(result)
}

/// Remove the frozen-core subspace from the raw valence frame and transport
/// the result. The primitive core coordinates are fixed AO selections. Their
/// moving projector is `P_f S`, with `P_f′` supplied by `density_response`.
pub(super) fn valence_outside_core(
    frame: &Matrix,
    dframe: &Matrix,
    core: &DensityResponse,
    metric: &Matrix,
    dmetric: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let mut complement = Matrix::identity(metric.nrows());
    complement.add_scaled_assign(&core.value.mul(metric)?, -1.0)?;
    let value = complement.mul(frame)?;
    let mut derivative = complement.mul(dframe)?;
    derivative.add_scaled_assign(&core.derivative.mul(&metric.mul(frame)?)?, -1.0)?;
    derivative.add_scaled_assign(&core.value.mul(&dmetric.mul(frame)?)?, -1.0)?;
    Ok((value, derivative))
}
