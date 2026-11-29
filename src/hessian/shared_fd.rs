// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Precomputed-block override container for the frozen-Hessian assembler.
//!
//! HISTORICAL NOTE: this module used to run a shared `+-h` displaced-state
//! pass that row-FD'd the AES / unified-lambda+ri / H0-anisotropy /
//! UHF-exchange frozen blocks. Every one of those blocks is FULLY ANALYTIC in
//! [`super::frozen_total`] now, so the displaced-state pass is GONE (the
//! per-block row-FD reference implementations live on in their own modules as
//! gate references only). What remains is the override container: callers of
//! `frozen_density_hessian_with_shared` may inject precomputed block matrices;
//! an empty [`SemiAnalyticFdBlocks::default`] selects the analytic path for
//! every block.

use crate::matrix::Matrix;

/// Precomputed frozen-block overrides. Each block is the RAW (unsymmetrized)
/// Jacobian exactly as the standalone assembler would return it; `None`
/// selects the fully-analytic in-place assembly.
#[derive(Default)]
pub(crate) struct SemiAnalyticFdBlocks {
    pub aes: Option<Matrix>,
    pub lambda_ri: Option<Matrix>,
    pub h0_anisotropy: Option<Matrix>,
    /// UNRESTRICTED unified exchange block (Phase B).
    pub uhf_exchange: Option<Matrix>,
}
