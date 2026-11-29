// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SCF acceleration: the mixer implementations behind [`MixerKind`].
//!
//! Every accelerator here is pure vector algebra over FLATTENED operators
//! (an AO Fock as `nao^2` values; the unrestricted drivers concatenate the
//! alpha and beta halves, under which the traces below simply add). The
//! driver supplies, per cycle, the target Fock `F(P_in)`, the density
//! `P_in` that produced it, and the ORTHONORMALIZED Roothaan residual
//! `R = L^{-1}(F P S - S P F) L^{-T}` (the driver owns the `S = L L^T`
//! factor through `GeneralizedEigenContext`); the accelerator returns the
//! next Fock to diagonalize.
//!
//! Determinism: every solver below is a fixed, data-independent iteration
//! (no randomness, no time) — repeated runs are bit-identical.

mod adiis;
mod cdiis;
mod diis;
mod history;
mod hybrid;

pub use adiis::Adiis;
pub use cdiis::Cdiis;
pub use diis::{Diis, solve_dense_linear_system};
pub(crate) use history::HistoryVector;
pub use hybrid::AdiisCdiis;

use crate::error::Result;

/// Which SCC mixer drives the Fock-mixing SCF drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MixerKind {
    /// ADIIS far from convergence, CDIIS below a commutator threshold, with
    /// a log-linear blend between (the production default).
    #[default]
    AdiisCdiis,
    /// The historical Fock-difference DIIS (residual `F_target − F_mixed`).
    /// This is the trajectory the reference SCF table was validated
    /// against digit-exact — select it to reproduce pre-v0.4.0 runs.
    Legacy,
    /// Pure commutator DIIS.
    Cdiis,
    /// Pure ADIIS.
    Adiis,
    /// Geometric direct minimization (theory §29.5): L-BFGS over the
    /// occupied-virtual rotations of the current orbitals.
    Gdm,
    /// Second-order SCF (theory §29.4): trust-region Newton steps on the
    /// orbital rotations with the exact Hessian action.
    Soscf,
    /// The ADIIS→CDIIS hybrid until the commutator residual falls below
    /// the switch threshold, then SOSCF (theory §29.6).
    AdiisCdiisSoscf,
    /// Pure ADIIS until the switch threshold, then GDM (theory §29.6).
    AdiisGdm,
}

impl MixerKind {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "hybrid" | "adiis-cdiis" | "adiis_cdiis" | "default" => Some(Self::AdiisCdiis),
            "legacy" | "fock-diis" | "fock_diis" => Some(Self::Legacy),
            "cdiis" => Some(Self::Cdiis),
            "adiis" => Some(Self::Adiis),
            "gdm" => Some(Self::Gdm),
            "soscf" => Some(Self::Soscf),
            "adiis-cdiis-soscf" | "adiis_cdiis_soscf" | "hybrid-soscf" => {
                Some(Self::AdiisCdiisSoscf)
            }
            "adiis-gdm" | "adiis_gdm" => Some(Self::AdiisGdm),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::AdiisCdiis => "adiis-cdiis",
            Self::Legacy => "legacy",
            Self::Cdiis => "cdiis",
            Self::Adiis => "adiis",
            Self::Gdm => "gdm",
            Self::Soscf => "soscf",
            Self::AdiisCdiisSoscf => "adiis-cdiis-soscf",
            Self::AdiisGdm => "adiis-gdm",
        }
    }
}

/// One SCF cycle's mixing input (flattened, layout-agnostic).
pub struct MixInput<'a> {
    /// The target Fock `F(P_in)`.
    pub fock: &'a [f64],
    /// The density `P_in` the target Fock was built from.
    pub density: &'a [f64],
    /// The orthonormalized Roothaan commutator residual.
    pub residual: &'a [f64],
}

/// A Fock-space SCF accelerator: feed cycle state, get the next Fock.
pub trait FockAccelerator {
    fn advance(&mut self, input: MixInput<'_>) -> Result<Vec<f64>>;
    /// max|residual| of the last [`FockAccelerator::advance`] input
    /// (`NaN` before the first call) — the convergence-phase indicator.
    fn error(&self) -> f64;
    fn reset(&mut self);
    fn name(&self) -> &'static str;
}

pub(crate) fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

pub(crate) fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}
