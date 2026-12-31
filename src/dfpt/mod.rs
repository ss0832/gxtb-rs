// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Density-functional perturbation theory at arbitrary phonon wavevector q
//! (the design §3): the Bloch ground state, phased perturbations, the
//! q-phased kernel action, the per-q response solve and the D(q) assembly.
//! Generalized finite-temperature, spinorial and dynamical response foundations
//! live in [`generalized`] and [`thermodynamic`]. Their numerical CPSCF/Taylor
//! dependencies remain shared with `crate::response`.
//!
//! # Layout (design §3)
//!
//! - [`ground_state`] — step 1 (formerly `phonon::dfpt`): the per-k
//!   eigenpairs of the converged BvK state, the `k → k+q` map and the
//!   minimum-denominator screen.
//! - [`perturbation_supercell`] — step 2 (formerly
//!   `phonon::dfpt_perturbation`): the phased phonon perturbation
//!   `Σ_T e^{iq·T} F_R[(T,κ,β)]` from the supercell `F_R` columns.
//!
//! - [`dk_sternheimer`] — the d/dk state (design §6 (the periodic electric-field response)): the analytic `k`
//!   derivatives of the Bloch matrices, the rotation `U^{k_α}` in both
//!   gauges, and the ket-cell position operator `X(k)` with the exact
//!   identity `∂_kS = i(Xᴴ − X)`.
//! - [`field`] — the periodic field perturbation: the PBC electric field through the covariant
//!   `d/dk` derivative, its k-stacked response on the unified solver, `ε∞`,
//!   and the Born charges `Z*` by the `3N` displacement route.
//! - [`field_unrestricted`] — periodic open-shell response: the same observables on a COLLINEAR
//!   OPEN-SHELL reference. Per-spin `KPair` blocks on the `k` stack (each
//!   channel with its own Fock blocks, spectrum, `d/dk` states and field
//!   operators) and the coupled per-spin UCPHF kernel, which is what the
//!   `field` entry used to refuse by name.
//! - [`field_raman`] / [`field_raman_unrestricted`] — periodic Raman (theory
//!   §30): the periodic Raman tensor `∂α^cell/∂u` with the displacement as
//!   the Hellmann–Feynman index — the field legs and the six pair solves of
//!   `field_beta`, every displacement through frozen contractions — closed and
//!   collinear open shell.
//! - [`berry`] — the Berry-phase reference: the Berry-phase (Wilson-loop) polarization, the
//!   REFERENCE the `d/dk` Born charges are cross-gated against.
//! - [`boltzmann`] — electronic Boltzmann transport: ELECTRONIC Boltzmann transport in
//!   the constant relaxation time approximation, a closed-form
//!   post-processing of [`effective_mass`]'s band velocities. NOT the phonon
//!   BTE, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope.
//! - [`effective_mass`] — band-derived quantities (design §18.2): band group velocities and
//!   the EFFECTIVE MASS TENSOR, including the degenerate multiplet that
//!   `dk_sternheimer`'s band-by-band Hessian correctly refuses. One
//!   second-order degenerate-perturbation code path covers both cases, and
//!   reduces exactly to that Hessian at `|D| = 1`.
//! - [`hall`] — the Hall conductance (design §8.9): `Response<Current, E>`. The TKNN
//!   integer of the occupied manifold by the Fukui–Hatsugai–Suzuki lattice
//!   construction (EXACT on any mesh, not a differenced curvature) and the
//!   Hall conductivity it fixes. Shares `berry`'s link overlap, so the two
//!   carry one position convention rather than two.
//! - [`wannier`] — Wannier charge centres: HYBRID WANNIER CHARGE CENTRES and their
//!   flow, over the SAME [`hall::OccupiedManifold`] the plaquette Chern
//!   number uses. The winding of the flow is a second, independent route to
//!   the same integer.
//! - [`report`] — the REPORT-LEVEL drivers over the three the periodic electric-field response entry points:
//!   one function per observable, taking a PRIMITIVE molecule and building
//!   the converged BvK supercell state itself, so the CLI, `src/python.rs`
//!   and the ASE calculator are thin wrappers rather than three copies of the
//!   same setup (design §11c).
//!
//! - [`electrostriction`] — design §13 row "piezoelectric e / electrostriction",
//!   FIRST INCREMENT: `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl` as a
//!   Richardson-arbitrated central strain difference of the periodic electric-field response `ε∞`. An
//!   explicitly finite-difference observable (`Provenance::FiniteDifference`);
//!   the analytic `(ε,F,F)` route is design §7's `U^{(εF)}` with §4's
//!   `U^{(FF)}`. Library entry only — no CLI, Python or ASE surface yet.
//!
//! - [`solve_q`] — step 4 (the periodic open-shell response, design §3): the per-`(q, κ, β)` response
//!   solve on the `(k+q, k)` stack, and the `(P^b, W^b)` pair the assembly
//!   contracts.
//! - [`dynmat_q`] — step 5 (the periodic open-shell response): the `D(q)` assembly with the `W(q)` metric
//!   term, gated by the supercell-folding identity.
//!
//! `crate::phonon` keeps `pub use` shims under the old names, so every
//! existing path still resolves. The q-phased kernel (`kernel_q`), the per-q
//! solve (`solve_q`), the `D(q)` assembly (`dynmat_q`) and the primitive-cell
//! perturbation builder land here as the q-phased kernel–incommensurate q stages, each with its own
//! gate.

pub mod berry;
pub mod berry_dipole;
pub mod boltzmann;
pub mod dk_sternheimer;
pub mod dynmat_q;
pub mod effective_mass;
pub mod electrostriction;
pub mod elph;
pub mod field;
pub mod field_beta;
pub mod field_beta_unrestricted;
pub mod field_q;
pub mod field_raman;
pub mod field_raman_unrestricted;
pub mod field_unrestricted;
pub mod generalized;
pub mod ground_state;
pub mod hall;
pub mod hall_crystal;
pub mod kernel_q;
pub(crate) mod metric_transport;
pub(crate) mod orthogonal_interpolation;
pub mod perturbation_supercell;
pub mod phased;
pub mod quantum_metric;
pub mod report;
pub mod solve_q;
pub mod thermodynamic;
pub mod wannier;
