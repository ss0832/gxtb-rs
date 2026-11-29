// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! MRSF-g-xTB: mixed-reference spin-flip TDA on a ROKS triplet (theory §31).
//!
//! The ROKS reference is [`crate::integrals::restricted_open_shell_reference`]
//! (the ROKS reference). This module holds the response stages built on it:
//!
//! - [`kernel`] (the spin-flip kernel): the spin-flip kernel `K_SF` and its four-index reading.
//! - [`tda`] (MRSF-TDA): the MRSF-TDA channels, their Davidson solution and the
//!   energy table ([`tda::mrsf_states`]).
//! - [`hessian`] (the ROKS/MRSF Hessians): the ROKS analytic Hessian
//!   ([`hessian::restricted_open_shell_hessian`]) and the MRSF state Hessian.
//! - [`meci`] (the MECI search, tooling): the penalty-function MECI and the branching-plane
//!   fit of `ΔE²` (theory §31.11).
//! - [`gradient`] (the MRSF gradient): the analytic nuclear gradient of one state
//!   ([`gradient::mrsf_gradient`]); the ROKS gradient itself (the ROKS gradient) is
//!   [`crate::integrals::restricted_open_shell_gradient`].

pub mod gradient;
pub mod hessian;
pub mod kernel;
pub mod meci;
pub mod tda;
