// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonons via the BvK supercell route (the phonon work).
//!
//! # The route, and why there is no per-q complex CPSCF here
//!
//! For a q COMMENSURATE with an `N₁×N₂×N₃` Born–von-Kármán torus, the exact
//! dynamical matrix is the mass-weighted lattice Fourier transform of the
//! REAL supercell force constants:
//!
//! ```text
//!   D(q)_{κα,κ'β} = (m_κ m_κ')^{-1/2} Σ_T Φ(0κα; Tκ'β) e^{iq·T}
//! ```
//!
//! and Φ comes from the periodic Γ Hessian fully-analytic Γ supercell Hessian — the
//! supercell-folding identity makes that exact on the commensurate grid.
//! [`frozen_phonon`] provides the independent finite-difference Φ reference
//! the ≤1 cm⁻¹ acceptance gate compares against.
//!
//! The per-q complex CPSCF this route once deferred as "redundant on the
//! commensurate grid" is now being built in [`crate::dfpt`] (the design §3;
//! steps 1–2 started life here as `phonon::dfpt` /
//! `phonon::dfpt_perturbation` and moved there in the response-framework foundation — the [`dfpt`] and
//! [`dfpt_perturbation`] names below are `pub use` shims onto
//! [`crate::dfpt::ground_state`] and [`crate::dfpt::perturbation_supercell`]):
//! the redundancy held for the GRID, and the measured limit of interpolating
//! BETWEEN grid points (below) is what withdrew the deferral. On the grid
//! the two routes must agree exactly, which is what makes the DFPT
//! cross-gate the strongest check either of them has.
//!
//! # Interpolation status (loudly)
//!
//! The Gonze–Lee dipole–dipole split now exists in [`dd_split`]:
//! `D̄(q) := D(q) − D^DD(q; Z, ε, Λ)` on the commensurate grid, with the
//! short-ranged remainder Fourier-interpolated and `D^DD` re-added
//! analytically at any q ([`dd_split::InterpolableForceConstants`] — the
//! ONLY sanctioned route between grid points; the raw [`dynmat`] transform
//! still refuses incommensurate q by design, because without the split a
//! smooth-but-wrong LO–TO behaviour near Γ passes every on-grid gate, the
//! plan's the Gonze-Lee split reading failure mode). The CLI q-path wiring (`--phonons-band`) and
//! the NAC modes (`report`/`replace`/`approx-mulliken`) ride on that route
//! in the CLI, and the `report` mode's Z source is [`nac`]'s `Z_model`
//! (static Mulliken + the supercell-CPHF charge-flow term, gated as the
//! exact Mulliken-cell-dipole derivative). The FIRST-PRINCIPLES Z* — the
//! `d/dk`-DFPT / Berry-phase route — has LANDED as a library entry point
//! ([`crate::dfpt::field::born_effective_charges`] and
//! [`crate::dfpt::berry`], the periodic electric-field response); what is still missing at THIS stage
//! is that `--nac` does not consume it. The NAC Z sources therefore remain
//! `Z_model`, an external `replace:FILE`, or the static
//! isotropic-Mulliken approximation (loudly labelled model-external). The
//! first-principles route IS reachable — `--born-charges-source dfpt`,
//! `gxtb_rs.born_charges(source="dfpt")`, `GxTB.get_born_charges(
//! source="dfpt")`, over [`crate::dfpt::report::born_charges_dfpt_report`]
//! — it is simply not what `--nac` reads, and the registry row
//! `born-charges-dfpt` is `Wired` on that surface rather than on the NAC
//! path. `crate::periodic::ewald_q` (phase-twist identity, q → 0
//! dipole limit) and [`eeq_response_q`] remain the gated kernel foundations.

pub mod band;
pub mod crystal_ir;
pub mod cubic;
pub mod dd_split;
/// Shim: DFPT step 1 lives in [`crate::dfpt::ground_state`] (design §3 layout).
pub use crate::dfpt::ground_state as dfpt;
/// Shim: DFPT step 2 lives in [`crate::dfpt::perturbation_supercell`].
pub use crate::dfpt::perturbation_supercell as dfpt_perturbation;
pub mod dielectric;
pub mod dynmat;
pub mod eeq_response_q;
pub mod frozen_phonon;
pub mod gruneisen;
pub mod nac;
pub mod probe;
pub mod qha;
pub mod quartic;
pub mod supercell;
pub mod thermo;
