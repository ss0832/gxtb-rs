// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Structured result writers (orbital JSON, wavefunction exports).
//!
//! Everything here writes CONVERGED data to files for consumption outside the
//! process; nothing feeds back into a calculation. The writers spell out their
//! conventions (units, index order, AO basis) inside the files they produce,
//! because a coefficient dump whose basis convention lives only in the source
//! code is unusable the moment it leaves the machine.

pub mod molden;
pub mod orbitals;
pub mod response;
