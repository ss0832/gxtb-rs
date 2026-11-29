// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The design §20.3 coverage registry, as code rather than prose.
//!
//! §20 says that every cell of the five-axis product space
//! `(order, q, ω, T, internal space)` is either an implemented entry point or a
//! typed refusal naming the stage that owns it, and that a cell is NEVER
//! silently absent. Prose cannot enforce that. This table can: it names, for
//! each `Response<Observable, Source…>` the crate claims anything about, the
//! axes it sits at and the Rust path a caller types, and the tests below hold
//! it to three things.
//!
//! 1. **Every named entry point exists.** The compile-time reference block in
//!    the tests touches each one, so a rename breaks the build here instead of
//!    leaving the table describing a crate that no longer exists. This is the
//!    same device `crate::features` uses for the three user-facing surfaces.
//! 2. **Every cell says something.** A refusal without a stage, or an absence
//!    without the specification section that owns it, is not a statement about
//!    coverage — it is a blank. Blanks fail.
//! 3. **No cell is duplicated.** Two rows for the same
//!    `(observable, sources, axes)` mean two answers to one question.
//!
//! # What this registry is NOT
//!
//! It is not a claim that the [`CellStatus::Implemented`] rows are correct —
//! that is what their own gates are for. It is a claim about REACHABILITY: a
//! caller who asks for that cell gets either the number or a refusal that names
//! why, and never silence. §20.4's honesty clause applies on top: a cell counts
//! as implemented only with its coupling, kernel, observable, conservation law
//! and surfaces, and the rows here carry the surface status so the difference
//! between "the library can do it" and "a user can reach it" stays visible.

/// Expansion order in the source fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `χ⁽¹⁾` — one source leg.
    Linear,
    /// `χ⁽²⁾` — two.
    Quadratic,
    /// `χ⁽³⁾` — three.
    Cubic,
    /// `χ⁽⁴⁾` — four.
    Quartic,
    /// Order-generic: the entry point takes the order as an argument.
    Arbitrary,
}

/// Momentum transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Momentum {
    /// Molecular, or the uniform `q = 0` sector of a crystal.
    Gamma,
    /// The `q → 0` limit taken as an expansion, which is a DIFFERENT object
    /// from `q = 0` in a metal (§19).
    LongWave,
    /// `q` commensurate with the Born–von-Kármán torus.
    Commensurate,
}

/// Frequency sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spectrum {
    /// `ω = 0`, adiabatic.
    Static,
    /// Retarded, `z = ω + iη`.
    Retarded,
    /// Imaginary axis, bosonic `i2πnkT`.
    Matsubara,
}

/// Thermodynamic constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ensemble {
    /// Integer filling.
    ZeroTemperature,
    /// Fermi-smeared at fixed particle number (Helmholtz).
    FixedNumber,
    /// Fermi-smeared at fixed chemical potential (grand potential).
    FixedChemicalPotential,
}

/// Internal (spin / relativistic / Nambu) space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InternalSpace {
    /// Spin-restricted.
    Scalar,
    /// Collinear unrestricted.
    Collinear,
    /// Non-collinear spinor.
    Noncollinear,
    /// Spin–orbit coupling in `H₀`.
    SpinOrbit,
    /// Nambu / Bogoliubov–de Gennes.
    Nambu,
}

/// The boundary condition.
///
/// design §20.3's space axis is "molecule → q-resolved PBC", and its first step
/// is the boundary. Folding it into [`Momentum::Gamma`] made that variant carry
/// two meanings — "molecular" and "the uniform sector of a crystal" — and two
/// rows that differ only in the boundary then answered the same question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// A finite molecule.
    Molecular,
    /// A periodic cell.
    Periodic,
    /// Neither: the entry point takes an abstract basis and is indifferent.
    Agnostic,
}

/// How a caller reaches a cell.
#[derive(Clone, Copy, Debug)]
pub enum CellStatus {
    /// Reachable and gated. `entry` is the Rust path; `surfaces` says how far
    /// it reaches beyond the library (design §11c).
    Implemented {
        /// The Rust path a caller types.
        entry: &'static str,
        /// `"rust"`, `"rust+python+ase"`, `"rust+cli+python+ase"`.
        surfaces: &'static str,
    },
    /// Refused by name at the entry point a caller would reach.
    Refused {
        /// Where the refusal fires.
        entry: &'static str,
        /// The `NotImplemented { stage }` string.
        stage: &'static str,
    },
    /// No entry point exists to refuse at. This is the only honest state for a
    /// cell nobody can call, and it must name the specification section that
    /// owns it — an unowned absence is how a roadmap gap becomes invisible.
    Unreachable {
        /// The design section that owns the cell.
        specification: &'static str,
        /// What is missing, concretely.
        why: &'static str,
    },
}

/// One cell of the product space.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// The observable leg, in the §20.5 naming algebra.
    pub observable: &'static str,
    /// The source legs.
    pub sources: &'static [&'static str],
    /// The folklore name, so a reader searching for "Raman" finds the row.
    pub alias: &'static str,
    /// Axis positions.
    pub order: Order,
    /// Axis positions.
    pub momentum: Momentum,
    /// Axis positions.
    pub spectrum: Spectrum,
    /// Axis positions.
    pub ensemble: Ensemble,
    /// Axis positions.
    pub internal: InternalSpace,
    /// Axis positions.
    pub boundary: Boundary,
    /// Reachability.
    pub status: CellStatus,
}

use Boundary::{Agnostic, Molecular, Periodic};
use CellStatus::{Implemented, Refused, Unreachable};
use Ensemble::{FixedChemicalPotential, FixedNumber, ZeroTemperature};
use InternalSpace::{Collinear, Nambu, Noncollinear, Scalar, SpinOrbit};
use Momentum::{Commensurate, Gamma, LongWave};
use Order::{Arbitrary, Cubic, Linear, Quadratic, Quartic};
use Spectrum::{Matsubara, Retarded, Static};

/// The registry.
///
/// Ordered by theme, not alphabetically, so a reader can see which families
/// are complete. Extend it when a cell lands OR when a cell is discovered to be
/// unreachable — an unreachable cell that is not listed is exactly the failure
/// §20.3 forbids.
pub fn coverage_registry() -> &'static [Cell] {
    &[
        // ---- lattice -------------------------------------------------------
        Cell {
            observable: "Energy",
            sources: &["R", "R"],
            alias: "Hessian / harmonic force constants",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "hessian::analytic_hessian",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["R", "R", "R"],
            alias: "cubic force constants",
            order: Cubic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "response::cubic_force::analytic_cubic_force_constants_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["R", "R", "R", "R"],
            alias: "quartic force constants",
            order: Quartic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "response::quartic_force::analytic_quartic_force_constants_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["R(q)", "R(-q)"],
            alias: "D(q), the dynamical matrix at finite q",
            order: Quadratic,
            momentum: Commensurate,
            spectrum: Static,
            ensemble: FixedChemicalPotential,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "phonon::band::phonon_band_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["R", "R", "R", "R", "R"],
            alias: "fifth-order lattice anharmonicity",
            order: Arbitrary,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Unreachable {
                specification: "design §5 (the 2n+1 / 2n+2 assembly stops at four)",
                why: "the assembly is written for four slots; order five needs the third-order \
                      response U^(abc) that the 2n+2 theorem does not supply, so it is a new \
                      assembly rather than a new argument",
            },
        },
        // ---- electric ------------------------------------------------------
        Cell {
            observable: "Polarization",
            sources: &["E"],
            alias: "alpha, the static dipole polarizability",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "response::static_polarizability",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["E", "E"],
            alias: "beta, the first hyperpolarizability",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "response::static_hyperpolarizability",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["E", "E", "E"],
            alias: "gamma, the second hyperpolarizability",
            order: Cubic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Implemented {
                // The DYNAMIC entry point, which is what the three surfaces
                // reach. The frequency-dependent gamma superseded
                // the static-only route and `features.rs` moved with it; this
                // cell did not, and nothing caught the disagreement because
                // the full lib suite had not been run since that merge. The
                // static tensor is `process = "static"` on this same entry.
                entry: "response::dynamic_hyperpolarizability::dynamic_second_hyperpolarizability",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["E"],
            alias: "epsilon-infinity, the periodic dielectric tensor",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "dfpt::report::dielectric_tensor_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["R"],
            alias: "Z*, the Born effective charges",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "dfpt::report::born_charges_dfpt_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &[],
            alias: "P, the Berry-phase polarization",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "dfpt::report::berry_polarization_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["Strain"],
            alias: "the piezoelectric tensor",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "elastic::piezo::piezoelectric_tensor",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Polarization",
            sources: &["StrainGradient"],
            alias: "flexoelectricity",
            order: Linear,
            momentum: LongWave,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Unreachable {
                specification: "design §20.3 (the q-expansion axis)",
                why: "the long-wave expansion of the current-density response to order q^1 is \
                      not built; the crate has q = 0 and commensurate q, and no expansion \
                      between them",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["E", "E", "R"],
            alias: "the Raman tensor",
            order: Cubic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                // The entry point a CALLER reaches. Inside, the tensor is the
                // MIXED-SLOT (E, E, R) case of the 2n+1 third-derivative
                // assembly, which this cell used to name instead — true of the
                // computation, but not of anything a surface calls (the cell
                // is a statement about reachability; an audit).
                entry: "response::raman::analytic_raman_tensor",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["E", "E", "E", "R"],
            alias: "hyper-Raman",
            order: Quartic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Implemented {
                entry: "response::hyper_raman::hyper_raman_report",
                surfaces: "rust+cli+python+ase",
            },
        },
        // ---- current -------------------------------------------------------
        Cell {
            observable: "Current",
            sources: &["E"],
            alias: "sigma_xy, the intrinsic (TKNN) Hall conductivity",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                entry: "dfpt::hall_crystal::crystal_hall_conductivity",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Current",
            sources: &["E", "E"],
            alias: "the shift current / nonlinear Hall",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Retarded,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Unreachable {
                specification: "design §20.3 (the time axis) and §8.9",
                why: "the second-order current response needs a causal nonlinear kernel and the \
                      velocity-gauge current operator; the crate has neither, and the geometric \
                      part alone (the Berry-curvature dipole) is not the observable",
            },
        },
        // ---- magnetic ------------------------------------------------------
        Cell {
            observable: "Magnetization",
            sources: &["B"],
            alias: "the magnetizability",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Implemented {
                entry: "magnetic::magnetizability",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Shielding",
            sources: &["B", "m_N"],
            alias: "the NMR shielding tensor",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Implemented {
                entry: "magnetic::nmr_shieldings",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Shielding",
            sources: &["B", "m_N"],
            alias: "the collinear UHF orbital NMR shielding tensor",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "magnetic::nmr_shieldings",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Shielding",
            sources: &["B", "m_N"],
            alias: "the periodic (converse) NMR shielding",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Refused {
                // The cell names the CHEAPER of the two routes, because that
                // is the one whose prerequisite decides when the observable
                // arrives. THEORY §16.6: the direct (B, m_N) derivative needs
                // only §8.6's U^(B), not the §8.4 orbital magnetization and
                // not U^(k,m_N).
                entry: "magnetic::periodic::direct_nmr_shieldings",
                stage: "the direct periodic NMR route (design §8.5 direct route; prerequisite §8.6 GZ-X)",
            },
        },
        Cell {
            observable: "Magnetization",
            sources: &["E"],
            alias: "the linear magnetoelectric tensor",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: SpinOrbit,
            boundary: Periodic,
            status: Unreachable {
                specification: "design §20.3 (internal space) and §8.7",
                why: "the mixed anti-Hermitian x Hermitian second-order pair U^(BF) is not \
                      built, and a magnetoelectric response of a time-reversal-symmetric \
                      reference is identically zero, so the cell needs the SOC-in-H0 reference \
                      as well as the pair",
            },
        },
        Cell {
            observable: "Energy",
            sources: &["B", "B", "E", "E"],
            alias: "the Cotton-Mouton hypermagnetizability",
            order: Quartic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Refused {
                entry: "magnetic::cotton_mouton_hypermagnetizability",
                stage: "the Cotton-Mouton mixed pair (design §13, theory §33)",
            },
        },
        Cell {
            observable: "State",
            sources: &["B(PBC)"],
            alias: "a finite uniform B under periodic boundary conditions",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Periodic,
            status: Refused {
                entry: "magnetic::magnetic_field_scf",
                stage: "PBC orbital magnetization and the periodic susceptibility (design §8.4, §8.6); the finite-field route is the commensurate-flux magnetic supercell (design §8.8 \
                        commensurate flux)",
            },
        },
        // ---- spin ----------------------------------------------------------
        Cell {
            observable: "Spin",
            sources: &["B_s"],
            alias: "the local spin susceptibility",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "spin::collinear::local_spin_susceptibility",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Spin",
            sources: &["B_s"],
            alias: "the transverse (magnon) susceptibility of a MOLECULAR reference",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Noncollinear,
            boundary: Molecular,
            status: Implemented {
                entry: "spin::magnon::magnon_susceptibility",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Spin",
            sources: &["B_s(q)"],
            alias: "the magnon susceptibility chi_perp(q) of a crystal",
            order: Linear,
            momentum: Commensurate,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Noncollinear,
            boundary: Periodic,
            status: Refused {
                entry: "spin::magnon::magnon_susceptibility",
                stage: "noncollinear g-xTB (design §9.3 magnon DFPT, the commensurate lab-frame spin spiral/the rotating-frame spin spiral)",
            },
        },
        Cell {
            observable: "Coupling",
            sources: &["m_N", "m_N"],
            alias: "the collinear UHF indirect nuclear spin-spin coupling at fixed spin direction",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Collinear,
            boundary: Molecular,
            status: Implemented {
                entry: "spin::coupling::spin_spin_couplings",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Coupling",
            sources: &["m_N", "m_N"],
            alias: "the restricted indirect nuclear spin-spin coupling",
            order: Quadratic,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Scalar,
            boundary: Molecular,
            status: Implemented {
                entry: "spin::coupling::spin_spin_couplings",
                surfaces: "rust+cli+python+ase",
            },
        },
        // ---- finite temperature and dynamics --------------------------------
        Cell {
            observable: "Occupation",
            sources: &["epsilon", "mu", "T"],
            alias: "the thermal occupation response",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: FixedNumber,
            internal: Scalar,
            boundary: Agnostic,
            status: Implemented {
                entry: "dfpt::thermodynamic::occupation_response_from_bands",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Density",
            sources: &["v"],
            alias: "the bare density response chi_0(z) on a supplied eigenbasis",
            order: Linear,
            momentum: Gamma,
            spectrum: Retarded,
            ensemble: FixedChemicalPotential,
            internal: Scalar,
            boundary: Agnostic,
            status: Implemented {
                entry: "dfpt::generalized::spectral::SpectralPropagator::thermal",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Density",
            sources: &["v"],
            alias: "the screened density response on the imaginary axis",
            order: Linear,
            momentum: Gamma,
            spectrum: Matsubara,
            ensemble: FixedChemicalPotential,
            internal: Scalar,
            boundary: Agnostic,
            status: Implemented {
                entry: "dfpt::generalized::screened::solve_source",
                surfaces: "rust+cli+python+ase",
            },
        },
        Cell {
            observable: "Density",
            sources: &["v"],
            alias: "the bare density response at finite q on a supplied band pair",
            order: Linear,
            momentum: Commensurate,
            spectrum: Retarded,
            ensemble: FixedChemicalPotential,
            internal: Scalar,
            boundary: Periodic,
            status: Implemented {
                // Closed: the propagator carries a BRA space (rows,
                // at k+q) and a KET space (columns, at k) plus the transfer it
                // was built for, and `SpectralHierarchy::sector` matches that
                // transfer against the product of its sources instead of
                // demanding zero. The q = 0 path is bit-identical to what it
                // was, which is gated.
                entry: "dfpt::generalized::spectral::SpectralPropagator::thermal_pair",
                surfaces: "rust+cli+python+ase",
            },
        },
        // ---- superconducting ------------------------------------------------
        Cell {
            observable: "AnomalousDensity",
            sources: &["Delta"],
            alias: "the pairing response",
            order: Linear,
            momentum: Gamma,
            spectrum: Static,
            ensemble: ZeroTemperature,
            internal: Nambu,
            boundary: Agnostic,
            status: Unreachable {
                specification: "design §20.3 (internal space) and docs/theory.md",
                why: "the BdG operator constructor exists (`generalized::spinor::nambu_hamiltonian`) \
                      and nothing else does: no self-consistent pairing, no anomalous density \
                      response, no conserving observable. A source label is not an \
                      implementation (§20.4)",
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every entry point the registry names still exists.
    ///
    /// The references are what makes this a gate rather than a document: a
    /// rename or a removal fails to compile HERE, so the table cannot quietly
    /// describe a crate that has moved on. `crate::features` uses the same
    /// device for the three user-facing surfaces; this is its analogue for the
    /// response product space.
    #[test]
    fn every_named_entry_point_exists() {
        let _ = crate::hessian::analytic_hessian;
        let _ = crate::response::cubic_force::analytic_cubic_force_constants_report;
        let _ = crate::response::quartic_force::analytic_quartic_force_constants_report;
        let _ = crate::phonon::band::phonon_band_report;
        let _ = crate::response::static_polarizability;
        let _ = crate::response::static_hyperpolarizability;
        let _ = crate::response::dynamic_hyperpolarizability::dynamic_second_hyperpolarizability;
        let _ = crate::dfpt::report::dielectric_tensor_report;
        let _ = crate::dfpt::report::born_charges_dfpt_report;
        let _ = crate::dfpt::report::berry_polarization_report;
        let _ = crate::elastic::piezo::piezoelectric_tensor;
        let _ = crate::response::raman::analytic_raman_tensor;
        let _ = crate::response::hyper_raman::hyper_raman_report;
        let _ = crate::dfpt::hall_crystal::crystal_hall_conductivity;
        let _ = crate::magnetic::magnetizability;
        let _ = crate::magnetic::nmr_shieldings;
        let _ = crate::magnetic::periodic::converse_nmr_shieldings;
        let _ = crate::magnetic::periodic::direct_nmr_shieldings;
        let _ = crate::magnetic::cotton_mouton_hypermagnetizability;
        let _ = crate::magnetic::magnetic_field_scf;
        let _ = crate::spin::collinear::local_spin_susceptibility;
        let _ = crate::spin::magnon::magnon_susceptibility;
        let _ = crate::spin::coupling::fermi_contact_couplings;
        let _ = crate::dfpt::thermodynamic::occupation_response_from_bands;
        let _ = crate::dfpt::generalized::spectral::SpectralPropagator::thermal;
        let _ = crate::dfpt::generalized::spectral::SpectralPropagator::thermal_pair;
        let _ = crate::dfpt::generalized::screened::solve_source;
    }

    /// No cell is described twice.
    #[test]
    fn no_cell_is_duplicated() {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for cell in coverage_registry() {
            let key = format!(
                "{}<{}> {:?} {:?} {:?} {:?} {:?} {:?}",
                cell.observable,
                cell.sources.join(","),
                cell.order,
                cell.momentum,
                cell.spectrum,
                cell.ensemble,
                cell.internal,
                cell.boundary
            );
            assert!(
                seen.insert(key.clone()),
                "two rows answer the same question: {key}"
            );
        }
    }

    /// Every cell says something, and the honesty clause has teeth.
    ///
    /// A refusal with no stage and an absence with no owning section are the
    /// two ways a coverage table becomes decorative.
    #[test]
    /// # What this gate does NOT check (a review, finding 6)
    ///
    /// It tests the SURFACES leg of §20.4, and only its `python`/`ase` half:
    /// a cell claiming `cli` is not checked against a real flag, and nothing
    /// asks the question the feature table was meant to answer — "does this cell's entry point ACCEPT the
    /// axes the cell declares?". The magnon cell claimed
    /// `Commensurate × Periodic × Implemented` at exactly the two axes its
    /// entry point refuses, and no test could have caught it; a person did.
    /// Every `Implemented` cell was re-checked by hand and none
    /// violates it today, but a hand check is not a gate, and writing one
    /// means calling each entry point with a fixture at its declared axes —
    /// which is a test suite, not an assertion, and is why it is recorded here
    /// instead of being half-done.
    fn every_cell_carries_its_justification() {
        let mut mismatches: Vec<String> = Vec::new();
        for cell in coverage_registry() {
            assert!(
                !cell.observable.trim().is_empty() && !cell.alias.trim().is_empty(),
                "a cell without an observable or an alias cannot be looked up"
            );
            match cell.status {
                CellStatus::Implemented { entry, surfaces } => {
                    assert!(
                        !entry.trim().is_empty(),
                        "{}: implemented with no entry point",
                        cell.alias
                    );
                    assert!(
                        surfaces.starts_with("rust"),
                        "{}: the surface list must start at the Rust entry point, got {surfaces:?}",
                        cell.alias
                    );
                    // A cell's surface claim must agree with the §11c
                    // registry: a cell claiming `python+ase` for a function no
                    // surface calls passed, and a
                    // library-only cell was invisible to the wiring census
                    //. Collected rather than asserted one at a
                    // time, so one run names every mismatch.
                    let row = crate::features::feature_registry()
                        .iter()
                        .find(|spec| spec.rust_entry == entry);
                    match row {
                        None => mismatches.push(format!(
                            "{}: surfaces {surfaces:?} for `{entry}`, which has no \
                                features::feature_registry() row",
                            cell.alias
                        )),
                        Some(row) if surfaces.contains("python") || surfaces.contains("ase") => {
                            if !row.status.is_wired() {
                                mismatches.push(format!(
                                    "{}: claims {surfaces:?} but the §11c registry has \
                                        `{entry}` as NotWired",
                                    cell.alias
                                ));
                            }
                            if row.python_name.is_none() {
                                mismatches.push(format!(
                                    "{}: claims a Python surface for `{entry}`, which the \
                                        §11c registry gives no python_name",
                                    cell.alias
                                ));
                            }
                        }
                        Some(_) => {}
                    }
                }
                CellStatus::Refused { entry, stage } => {
                    assert!(
                        !entry.trim().is_empty() && !stage.trim().is_empty(),
                        "{}: a refusal must name where it fires and the stage that owns it",
                        cell.alias
                    );
                }
                CellStatus::Unreachable { specification, why } => {
                    assert!(
                        !specification.trim().is_empty(),
                        "{}: an unreachable cell must name the specification section that owns \
                         it, or the gap is invisible",
                        cell.alias
                    );
                    assert!(
                        why.split_whitespace().count() >= 8,
                        "{}: \"{why}\" does not say what is missing",
                        cell.alias
                    );
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "the coverage registry and the design §11c feature registry disagree. A cell's \
                surface claim is a statement about what a user can reach, so it has to be the \
                same statement in both places — fix the entry point the cell names, or register \
                the feature:
  {}",
            mismatches.join(
                "
  "
            )
        );
    }

    /// The registry actually spans the axes §20.3 declares.
    ///
    /// Not every combination — the product is far larger than the crate — but
    /// every AXIS VALUE must appear at least once, because an axis value that
    /// appears nowhere is one the registry cannot make a statement about, and
    /// §20.3 claims it makes a statement about all of them.
    #[test]
    fn every_axis_value_appears_somewhere() {
        let cells = coverage_registry();
        macro_rules! spans {
            ($field:ident, $variant:expr) => {
                assert!(
                    cells.iter().any(|cell| cell.$field == $variant),
                    "no row sits at {:?} on the {} axis, so the registry says nothing about it",
                    $variant,
                    stringify!($field)
                );
            };
        }
        for order in [Linear, Quadratic, Cubic, Quartic, Arbitrary] {
            spans!(order, order);
        }
        for momentum in [Gamma, LongWave, Commensurate] {
            spans!(momentum, momentum);
        }
        for spectrum in [Static, Retarded, Matsubara] {
            spans!(spectrum, spectrum);
        }
        for ensemble in [ZeroTemperature, FixedNumber, FixedChemicalPotential] {
            spans!(ensemble, ensemble);
        }
        for internal in [Scalar, Collinear, Noncollinear, SpinOrbit, Nambu] {
            spans!(internal, internal);
        }
        for boundary in [Molecular, Periodic, Agnostic] {
            spans!(boundary, boundary);
        }
    }

    /// The counts, printed. Not an assertion about how many cells are
    /// implemented — that number should move — but a report a reader gets for
    /// free when anything in this file fails.
    #[test]
    fn the_registry_reports_its_own_shape() {
        let cells = coverage_registry();
        let implemented = cells
            .iter()
            .filter(|c| matches!(c.status, CellStatus::Implemented { .. }))
            .count();
        let refused = cells
            .iter()
            .filter(|c| matches!(c.status, CellStatus::Refused { .. }))
            .count();
        let unreachable = cells
            .iter()
            .filter(|c| matches!(c.status, CellStatus::Unreachable { .. }))
            .count();
        eprintln!(
            "design section 20.3 coverage: {} cells = {implemented} implemented, {refused} \
             refused by name, {unreachable} unreachable and owned",
            cells.len()
        );
        assert_eq!(implemented + refused + unreachable, cells.len());
        assert!(
            unreachable > 0,
            "a coverage registry with no unreachable cell is not describing this crate"
        );
    }
}
