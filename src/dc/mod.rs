// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Divide-and-conquer g-xTB (the divide-and-conquer track, EXPERIMENTAL).
//!
//! Pracht, Dittmer, Müller and Rindt, ChemRxiv (2026),
//! DOI 10.26434/chemrxiv.15007156/v1, building on the density-matrix
//! divide-and-conquer of Yang and Lee (J. Chem. Phys. 103, 5674 (1995)).
//!
//! The molecule is covered by overlapping subsystems; each is diagonalized on
//! its own but they share ONE chemical potential, and the density is reassembled
//! from each subsystem's CENTRAL region. The cost of the diagonalization becomes
//! linear in the number of subsystems instead of cubic in the whole system.
//!
//! # The energy is a FREE energy
//!
//! DC runs at a finite electronic temperature (300 K by default, from the
//! reference work), so its first-class quantity is the Mermin free energy
//! `A = E − T·S_el` and NOT the internal energy. That is not a presentation
//! choice: `A` is the quantity that is stationary with respect to both the
//! density and the occupations, so Hellmann–Feynman holds for `dA/dR` and not
//! for `dE/dR`. Forces are gradients of `A`.
//!
//! The electronic entropy carries the same CENTRAL-REGION weights as the
//! density; see [`fermi`].
//!
//! # Exact derivatives (v0.6.0)
//!
//! The Yang–Lee energy is not variational, so the ordinary assembly gradient
//! at the DC density carries a residual. [`gradient::exact_dc_gradient`] and
//! [`gradient::exact_dc_stress`] add the density response of the DC map
//! through its adjoint (a Z-vector equation over the subsystem fillings and
//! the common level), and the smooth partition weights' own derivatives.
//! The reports use them for every finite-temperature run. Both are exact for
//! restricted and unrestricted runs (one adjoint per spin channel, coupled
//! through the UCPHF kernel; the unrestricted stress contracts each channel
//! with its own frozen-density strain Fock).

pub mod driver;
pub mod fermi;
pub mod gradient;
pub mod partition;
pub mod scf;

pub use driver::{
    DcCalculation, DcReport, DcStressReport, dc_report, dc_stress, dc_stress_report,
    periodic_dc_report, run_dc,
};
pub use gradient::{ExactDcGradient, ExactDcStress, exact_dc_gradient, exact_dc_stress};
pub use fermi::{GlobalFilling, WeightedSpectrum, global_filling};
pub use partition::{
    ANGSTROM_TO_BOHR, Partition, PartitionKind, PartitionOptions, Subsystem, parse_partition_kind,
    partition,
};
pub use scf::{DcSolver, DcStep, SubsystemBlocks};
