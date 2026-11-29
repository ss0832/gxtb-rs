// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Piezoelectric tensor (the piezoelectric response; theory §19): the PROPER response from
//! the strain derivative of the REDUCED Berry phases on a fixed reduced
//! k mesh, clamped-ion and relaxed-ion, plus the strain-charge tensor
//! `d = e·C⁻¹`.
//!
//! # What is differentiated, and why it is the phase
//!
//! g-xTB's macroscopic polarization ([`BerryPolarization`]) has three legs:
//! the Berry-phase electronic term and the valence-ion term — both defined
//! MODULO the quantum `a_a/V` — and the AES on-site atomic-dipole term, a
//! plain Cartesian dipole density with no quantum. Written through the
//! reduced string phases,
//!
//! ```text
//!   P^el + P^ion = (f/V) Σ_a (a_a/2π) φ_a ,      f = 2 (closed shell),      (19.1)
//! ```
//!
//! and the quantum is exactly `2π` IN `φ`, which does not deform with the
//! cell. A deformation `r → (1+ε)r` carries every charge along without any
//! current flowing, which changes a Cartesian `P` by the CONVECTIVE term
//!
//! ```text
//!   ∂P_α/∂ε_ij |_conv = δ_αi P_j − δ_ij P_α ;                                 (19.3)
//! ```
//!
//! the proper piezoelectric constant is the current-defined one, i.e. the
//! total (improper) strain derivative with (19.3) removed, and differentiating
//! (19.1) in full shows that this is EXACTLY what one gets by holding `a_a`
//! and `V` at the unstrained cell and differentiating only `φ`:
//!
//! ```text
//!   e^proper_{α,I} = (f/V₀) Σ_a (a_{a,α}(0)/2π) · ∂φ_a/∂v_I .               (19.6)
//! ```
//!
//! Clamped ion means fixed REDUCED coordinates, which is what
//! [`strained_molecule`] produces, so the ionic phase `2π Σ_A Z_A s_{A,a}` is
//! constant under the probes ([`PiezoelectricTensor::ionic_phase_drift`]
//! MEASURES that instead of assuming it) and the ions re-enter only through
//! the internal relaxation. For two collinear spin channels, track both
//! phases independently and weight each by its single-spin occupation.
//! The AES leg is a vector attached to an atom and
//! transforms by the same law, so its proper form is its Cartesian strain
//! derivative minus its own convective term (19.5) — no mixing between the
//! legs (theory §19.5). Both legs are reported SEPARATELY beside their sum:
//! a route that silently drops the AES leg passes every symmetry gate.
//!
//! Reference: Vanderbilt, J. Phys. Chem. Solids **61**, 147–151 (2000),
//! <https://doi.org/10.1016/S0022-3697(99)00273-5>.
//!
//! # Relaxed ion
//!
//! At internal force balance `Φu + Λv = 0`, `∂u/∂v = −Φ⁺Λ` with `Φ⁺` the
//! ACOUSTIC-PROJECTED pseudo-inverse — the same call
//! (`internal_strain::projected_pseudo_inverse`) the relaxed-ion elastic constants make, so
//! the two relaxed quantities share one code path (a second private
//! inversion is where a silent difference would hide). With
//! `Z*_{κ,αβ} = ∂(V P_α)/∂u_{κβ}` in electrons ([`BornCharges`]),
//!
//! ```text
//!   e^rel_{α,I} = e^clamped_{α,I} + (1/V₀) Σ_{κβ} Z*_{κ,αβ} (−Φ⁺Λ)_{3κ+β, I} .
//! ```
//!
//! `Λ` carries its own [`StrainBasis`] and [`MixedDerivativeFrame`]; the
//! Berry strain probes are seeded through the SAME basis (`CONV-VOIGT`, the
//! shear amplitude convention moves `e_{α,4..6}` by the shear weight).
//!
//! # What is finite-differenced, and what is not
//!
//! The strain derivative of the reduced phase is a central difference over
//! `±strain_step` on the SAME BvK torus (the reduced k points do not move
//! under strain — only their Cartesian images do — so holding `replication`
//! fixed IS the fixed reduced mesh). `Z*`, `Λ` and `Φ` are the library's own
//! objects with their own provenance. The whole tensor therefore carries
//! [`Provenance::FiniteDifference`] (the strain FD) — LABELLED, exactly as
//! the elastic constants ship — and the analytic `(F d/dk, ε)` row of design §6
//! is the named successor, not a prerequisite.
//!
//! Units: `e` in `e/bohr²` (atomic units, `1 e/bohr² = 57.214 76 C/m²`);
//! `d` in `e·bohr/Eh` (`1 e·bohr/Eh = 1.944 69e-11 C/N`).

use std::f64::consts::TAU;

use crate::calculator::GxtbCalculator;
use crate::dfpt::berry::{BerryChannelPhase, BerryPolarization};
use crate::dfpt::field::BornCharges;
use crate::dfpt::report::{
    BerryPolarizationReport, berry_polarization_with_phases, born_charges_dfpt_report,
};
use crate::elastic::internal_strain::{
    InternalStrain, InternalStrainOptions, internal_strain_from_stress, projected_pseudo_inverse,
};
use crate::elastic::{ElasticOptions, elastic_constants, strained_molecule, voigt_strain_in};
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::{MixedDerivativeFrame, StrainBasis};

/// `1 e/bohr²` in C/m² (e = 1.602 176 634e-19 C, bohr = 0.529 177 210 903e-10 m).
pub const E_PER_BOHR2_TO_C_PER_M2: f64 = 57.214_762_8;
/// `1 e·bohr/Eh` in C/N (pC/N × 1e-12).
pub const E_BOHR_PER_EH_TO_C_PER_N: f64 = 1.944_689_5e-11;

/// Largest residual force (Eh/bohr) at which the relaxed-ion identity
/// `∂u/∂v = −Φ⁺Λ` is still an equilibrium identity — the threshold the
/// relaxed-ion elastic constants apply.
const RELAXED_ION_FORCE_TOLERANCE: f64 = 1.0e-4;

/// Options of [`piezoelectric_tensor`].
#[derive(Clone, Debug)]
pub struct PiezoOptions {
    /// The BvK torus the Berry strings run on. A lattice direction needs at
    /// least THREE divisions to carry a string ([`BerryPolarization::sampled`]);
    /// the Cartesian components that stay undetermined are reported, never
    /// filled in.
    pub replication: [usize; 3],
    /// Central-difference Voigt strain amplitude (dimensionless; ENGINEERING
    /// for shears under [`StrainBasis::Engineering`]). Default `1e-3`, the
    /// step of [`ElasticOptions`] and of the internal-strain force route, so
    /// `e`, `C` and `Λ` are differenced on one stencil width.
    pub strain_step: f64,
    /// The Voigt amplitude convention (`CONV-VOIGT`) — shared with `Λ`.
    pub basis: StrainBasis,
    /// Which Voigt columns to probe (`xx yy zz yz xz xy`); a column left out
    /// costs no SCF and stays zero. Default: all six.
    pub columns: [bool; 6],
    /// Add the internal-strain (relaxed-ion) correction: needs the
    /// first-principles Born charges, the internal-strain tensor and the Γ
    /// Hessian, and a geometry at internal equilibrium.
    pub relax_ions: bool,
    /// The `Λ` route's options (its `basis` is overridden by [`Self::basis`]).
    pub internal_strain: InternalStrainOptions,
    /// The `d/dk` Born-charge solver.
    pub solver: ResponseSolverConfig,
    /// Also produce the strain-charge tensor `d = e·C⁻¹`. The columns
    /// of `C` differentiate the Cartesian Cauchy stress components with
    /// respect to the requested strain basis, and `d` maps those stress
    /// increments to polarization. Compute 13 stress evaluations, plus
    /// `Λ` and the Hessian a second time on the relaxed route.
    pub strain_charge: bool,
    /// The elastic constants' options when `strain_charge` is set
    /// (`relax_ions` there must be `false`: the relaxed tensor is assembled
    /// from `C − ΛᵀΦ⁺Λ/V`, the same way the relaxed `e` is).
    pub elastic: ElasticOptions,
}

impl Default for PiezoOptions {
    fn default() -> Self {
        Self {
            replication: [3, 3, 3],
            strain_step: 1.0e-3,
            basis: StrainBasis::Engineering,
            columns: [true; 6],
            relax_ions: false,
            internal_strain: InternalStrainOptions::default(),
            solver: ResponseSolverConfig::default(),
            strain_charge: false,
            elastic: ElasticOptions::default(),
        }
    }
}

/// The relaxed-ion part of a [`PiezoelectricTensor`].
#[derive(Clone, Debug)]
pub struct RelaxedIonPiezo {
    /// `e^rel_{α,I}` (e/bohr²).
    pub tensor: [[f64; 6]; 3],
    /// `e^rel − e^clamped = (1/V₀) Σ Z*·(−Φ⁺Λ)` — the internal-strain
    /// correction, reported so its non-vacuity is a number.
    pub correction: [[f64; 6]; 3],
    /// The first-principles Born charges used.
    pub born: BornCharges,
    /// The `Λ` used (with its `frame` and `basis`).
    pub internal_strain: InternalStrain,
    /// `max |Φ·t|` over the normalized rigid translations (Eh/bohr²):
    /// how well the Γ Hessian obeys the acoustic sum rule the pseudo-inverse
    /// projects on. Reported, never imposed.
    pub acoustic_residual: f64,
    /// Hessian modes kept in `Φ⁺` (`3N − 3` when the acoustic space is
    /// exactly the three translations).
    pub modes_kept: usize,
    /// Largest residual force of the reference geometry (Eh/bohr) — the
    /// relaxed-ion identity is an equilibrium identity.
    pub residual_force: f64,
}

/// The piezoelectric tensor of one primitive cell, Voigt columns
/// `I = (xx, yy, zz, yz, xz, xy)` in [`Self::basis`], polarization rows
/// `α = (x, y, z)`; every tensor in `e/bohr²` unless stated.
#[derive(Clone, Debug)]
pub struct PiezoelectricTensor {
    /// The clamped-ion PROPER tensor: [`Self::phase_leg`] + [`Self::aes_leg`].
    pub clamped: [[f64; 6]; 3],
    /// The Berry-phase (electronic + ionic) leg by (19.6): the reduced-phase
    /// strain derivative with the prefactor held at the unstrained cell.
    pub phase_leg: [[f64; 6]; 3],
    /// The AES atomic-dipole leg: its Cartesian strain derivative minus its
    /// own convective term (theory §19.5). Reported beside the phase leg on
    /// purpose — a route that drops it satisfies every symmetry gate.
    pub aes_leg: [[f64; 6]; 3],
    /// The IMPROPER tensor: the branch-reduced Cartesian strain derivative of
    /// the total `P` (what differentiating `P(ε)` naively gives).
    pub improper: [[f64; 6]; 3],
    /// The convective term (19.3)/(19.5) at the reference polarization,
    /// `Σ_j ε^{(I)}_{αj} P_j − tr(ε^{(I)}) P_α` per unit Voigt amplitude —
    /// `improper − convective` is the proper tensor by the second route.
    /// Identically zero when `P = 0`: the pin of theory §19.2.
    pub convective: [[f64; 6]; 3],
    /// `max |clamped − (improper − convective)|` — the two derivations of the
    /// proper tensor differ by the `O(h²)` truncation of the prefactor
    /// derivative only; measured, so the algebra of §19.3 is a number.
    pub route_deviation: f64,
    /// `max |s_A(+h) − s_A(−h)|` over probes and atoms: the reduced ionic
    /// coordinates must not move under a clamped-ion strain (19.7).
    pub ionic_phase_drift: f64,
    /// The relaxed-ion part when requested.
    pub relaxed: Option<RelaxedIonPiezo>,
    /// The strain-charge tensor `d = e·C⁻¹` (e·bohr/Eh) when requested —
    /// relaxed `e` with relaxed `C` under `relax_ions`, clamped with clamped
    /// otherwise; [`Self::strain_charge_kind`] says which.
    pub strain_charge: Option<[[f64; 6]; 3]>,
    /// Which pair `d` was built from.
    pub strain_charge_kind: Option<&'static str>,
    /// `max |d·C − e|` of the reconstruction (e/bohr²), when `d` was built.
    pub strain_charge_residual: Option<f64>,
    /// The stress–strain coefficients `C_IJ` (Eh/bohr³) used for `d`.
    /// Rows are Cartesian stress components and columns are strain
    /// amplitudes in the same basis as `e`.
    pub elastic_constants: Option<[[f64; 6]; 6]>,
    /// The reference polarization (its `sampled` / `determined` say which
    /// components of every row above are meaningful).
    pub polarization: BerryPolarization,
    /// Which polarization rows are fully determined at the reference
    /// (undetermined rows are left at zero and named in [`Self::warnings`]).
    pub determined: [bool; 3],
    /// `[α][I]`: whether the entry is determined on BOTH probes of column
    /// `I` as well. A strain can give an unsampled lattice vector a component
    /// along a determined axis (a shear of a chain with vacuum tilts the
    /// vacuum vectors), and such an entry is left at zero and named in
    /// [`Self::warnings`] rather than filled from an undefined phase.
    pub column_determined: [[bool; 6]; 3],
    /// The BvK torus the strings ran on.
    pub replication: [usize; 3],
    /// Primitive cell volume `V₀` (bohr³).
    pub volume: f64,
    /// The strain step differenced.
    pub strain_step: f64,
    /// `CONV-VOIGT` of every Voigt column.
    pub basis: StrainBasis,
    /// `CONV-FRAME` of the internal-strain tensor (relaxed route).
    pub frame: MixedDerivativeFrame,
    /// Every SCF, Born-charge solve, stress evaluation and Hessian behind
    /// this tensor converged; nothing is assumed.
    pub converged: bool,
    /// Every `WARNING [...]` line of the ingredients, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] (the strain FD of the phase) when
    /// `converged`, else [`Provenance::Unconverged`].
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
}

impl PiezoelectricTensor {
    /// `e` in C/m².
    pub fn clamped_c_per_m2(&self) -> [[f64; 6]; 3] {
        scale_rows(&self.clamped, E_PER_BOHR2_TO_C_PER_M2)
    }

    /// `e^rel` in C/m², when computed.
    pub fn relaxed_c_per_m2(&self) -> Option<[[f64; 6]; 3]> {
        self.relaxed
            .as_ref()
            .map(|relaxed| scale_rows(&relaxed.tensor, E_PER_BOHR2_TO_C_PER_M2))
    }

    /// `d` in pC/N, when computed.
    pub fn strain_charge_pc_per_n(&self) -> Option<[[f64; 6]; 3]> {
        self.strain_charge
            .as_ref()
            .map(|d| scale_rows(d, E_BOHR_PER_EH_TO_C_PER_N * 1.0e12))
    }

    /// Largest `|e|` over the determined rows of the clamped tensor.
    pub fn max_abs_clamped(&self) -> f64 {
        max_abs_rows(&self.clamped, &self.determined)
    }

    /// Refuse to be consumed when any ingredient did not converge
    /// (design §2.2).
    pub fn require_converged(&self) -> Result<()> {
        if self.converged {
            Ok(())
        } else {
            Err(GxtbError::InvalidInput(format!(
                "the piezoelectric tensor was built from an unconverged ingredient: {}",
                self.warnings.join(" | ")
            )))
        }
    }
}

fn say_rows(log: &mut ReportLog, title: &str, rows: &[[f64; 6]; 3]) {
    log.say(format!("  {title}"));
    for (alpha, row) in rows.iter().enumerate() {
        log.say(format!(
            "    {} {:12.6} {:12.6} {:12.6} {:12.6} {:12.6} {:12.6}",
            ["x", "y", "z"][alpha],
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5]
        ));
    }
}

fn scale_rows(rows: &[[f64; 6]; 3], factor: f64) -> [[f64; 6]; 3] {
    let mut out = *rows;
    for row in out.iter_mut() {
        for value in row.iter_mut() {
            *value *= factor;
        }
    }
    out
}

fn max_abs_rows(rows: &[[f64; 6]; 3], determined: &[bool; 3]) -> f64 {
    rows.iter()
        .zip(determined.iter())
        .filter(|(_, keep)| **keep)
        .flat_map(|(row, _)| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

/// Gauss–Jordan solve of a small dense system with partial pivoting; `None`
/// when singular (the 6×6 elastic tensor of `d = e·C⁻¹`).
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1.0e-300 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diag = a[col][col];
        for j in 0..n {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for i in 0..n {
            if i == col {
                continue;
            }
            let factor = a[i][col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..n {
                a[i][j] -= factor * a[col][j];
            }
            b[i] -= factor * b[col];
        }
    }
    Some(b)
}

fn strain_charge_response(
    e: &[[f64; 6]; 3],
    stiffness_engineering: &[[f64; 6]; 6],
    engineering_factor: &[f64; 6],
) -> Result<([[f64; 6]; 3], f64, [[f64; 6]; 6])> {
    // Report the requested strain columns and keep the physical stress
    // rows. Solve d C = e in engineering coordinates for both conventions.
    // The transpose matters because the stress derivative can be asymmetric.
    let stiffness = stiffness_engineering.map(|row| {
        std::array::from_fn(|j| row[j] / engineering_factor[j])
    });
    let transpose: Vec<Vec<f64>> = (0..6)
        .map(|column| stiffness_engineering.iter().map(|row| row[column]).collect())
        .collect();
    let mut d = [[0.0; 6]; 3];
    let mut residual = 0.0_f64;
    for (response, target) in d.iter_mut().zip(e) {
        let engineering_target = target.iter().zip(engineering_factor)
            .map(|(value, factor)| value * factor).collect();
        let solution = solve_dense(transpose.clone(), engineering_target).ok_or_else(|| {
            GxtbError::InvalidInput(
                "piezoelectric strain-charge tensor: the elastic tensor is singular".into(),
            )
        })?;
        response.copy_from_slice(&solution);
        for (column, expected) in target.iter().enumerate() {
            let reconstructed = response.iter().zip(stiffness)
                .map(|(&value, row)| value * row[column]).sum::<f64>();
            residual = residual.max((reconstructed - expected).abs());
        }
    }
    Ok((d, residual, stiffness))
}

/// `x` reduced to `(−π, π]` — the branch reduction of a reduced phase, whose
/// quantum is exactly `2π` and does not deform with the cell.
fn wrap_to_pi(x: f64) -> f64 {
    let wrapped = x - TAU * (x / TAU).round();
    if wrapped <= -std::f64::consts::PI {
        wrapped + TAU
    } else {
        wrapped
    }
}

/// The convective term per unit Voigt amplitude of column `component`
/// (theory (19.3)): `Σ_j ε_{αj} P_j − tr(ε) P_α` with `ε` the unit tensor of
/// that column in `basis`.
fn convective_column(basis: StrainBasis, component: usize, polarization: [f64; 3]) -> [f64; 3] {
    let mut voigt = [0.0; 6];
    voigt[component] = 1.0;
    let strain = basis.tensor_from_voigt(&voigt);
    let trace = strain[0][0] + strain[1][1] + strain[2][2];
    let mut out = [0.0; 3];
    for (alpha, value) in out.iter_mut().enumerate() {
        let mut carried = 0.0;
        for j in 0..3 {
            carried += strain[alpha][j] * polarization[j];
        }
        *value = carried - trace * polarization[alpha];
    }
    out
}

/// The reduced (fractional) coordinates of every atom.
fn fractional_coordinates(molecule: &Molecule) -> Result<Vec<[f64; 3]>> {
    let cell = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("no cell".to_string()))?;
    Ok(molecule
        .atoms()
        .iter()
        .map(|atom| cell.fractional_from_cartesian(atom.position))
        .collect())
}

/// One strain probe: the Berry reports and spin phases at `±h`.
struct Probe {
    plus: (BerryPolarizationReport, Vec<BerryChannelPhase>),
    minus: (BerryPolarizationReport, Vec<BerryChannelPhase>),
    /// `max |s_A(+h) − s_A(−h)|` over the atoms.
    fractional_drift: f64,
}

fn strain_probe(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &PiezoOptions,
    component: usize,
) -> Result<Probe> {
    let mut reports = Vec::with_capacity(2);
    let mut fractional = Vec::with_capacity(2);
    for sign in [1.0_f64, -1.0_f64] {
        let strain = voigt_strain_in(options.basis, component, sign * options.strain_step)?;
        let probe = strained_molecule(primitive, &strain)?;
        fractional.push(fractional_coordinates(&probe)?);
        reports.push(berry_polarization_with_phases(
            calculator,
            &probe,
            scf_options,
            options.replication,
        )?);
    }
    let minus = reports.pop().expect("two probes");
    let plus = reports.pop().expect("two probes");
    let fractional_drift = fractional[0]
        .iter()
        .zip(fractional[1].iter())
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    Ok(Probe {
        plus,
        minus,
        fractional_drift,
    })
}

struct PiezoColumn {
    phase: [f64; 3],
    aes: [f64; 3],
    improper: [f64; 3],
    convective: [f64; 3],
    determined: [bool; 3],
}

/// Compare each spin phase on the reference branch. Cartesian polarization
/// quanta at the two strained corners are carried by their own cells.
fn clamped_piezo_column(
    reference: (&BerryPolarization, &[BerryChannelPhase]),
    plus: (&BerryPolarization, &[BerryChannelPhase]),
    minus: (&BerryPolarization, &[BerryChannelPhase]),
    basis: StrainBasis,
    component: usize,
    h: f64,
) -> Result<PiezoColumn> {
    let (base, base_phases) = reference;
    let mut determined = base.determined;
    for ((probe, phases), sign) in [(plus, "+"), (minus, "-")] {
        if probe.sampled != base.sampled {
            return Err(GxtbError::InvalidInput(format!(
                "piezoelectric probe {}{sign}: Berry strings changed under strain \
                 (sampled {:?} vs {:?}); the reduced mesh must stay fixed",
                component + 1, probe.sampled, base.sampled,
            )));
        }
        if phases.len() != base_phases.len()
            || phases.iter().zip(base_phases).any(|(side, base)| side.occupancy != base.occupancy)
        {
            return Err(GxtbError::InvalidInput(
                "the spin channels of the Berry polarization changed under strain".into(),
            ));
        }
        for (axis, valid) in determined.iter_mut().enumerate() {
            *valid &= probe.determined[axis];
        }
    }

    let mut phase = [0.0; 3];
    let mut difference: [f64; 3] = std::array::from_fn(|a| plus.0.total[a] - minus.0.total[a]);
    for ((base_phase, plus_phase), minus_phase) in base_phases.iter().zip(plus.1).zip(minus.1) {
        let weight = base_phase.occupancy / TAU;
        for axis in 0..3 {
            if !base.sampled[axis] {
                continue;
            }
            let raw_plus = plus_phase.phase[axis] - base_phase.phase[axis];
            let raw_minus = minus_phase.phase[axis] - base_phase.phase[axis];
            let lifted_plus = wrap_to_pi(raw_plus);
            let lifted_minus = wrap_to_pi(raw_minus);
            let slope = weight * (lifted_plus - lifted_minus) / (2.0 * h);
            let shift_plus = weight * (lifted_plus - raw_plus);
            let shift_minus = weight * (lifted_minus - raw_minus);
            for a in 0..3 {
                phase[a] += base.quantum[axis][a] * slope;
                difference[a] += plus.0.quantum[axis][a] * shift_plus
                    - minus.0.quantum[axis][a] * shift_minus;
            }
        }
    }

    let aes_convective = convective_column(basis, component, base.atomic_dipole);
    let aes = std::array::from_fn(|a| {
        (plus.0.atomic_dipole[a] - minus.0.atomic_dipole[a]) / (2.0 * h) - aes_convective[a]
    });
    let mask = |values: [f64; 3]| {
        std::array::from_fn(|a| if determined[a] { values[a] } else { 0.0 })
    };
    Ok(PiezoColumn {
        phase: mask(phase),
        aes: mask(aes),
        improper: mask(difference.map(|v| v / (2.0 * h))),
        convective: mask(convective_column(basis, component, base.total)),
        determined,
    })
}

/// The piezoelectric tensor of `primitive` (a periodic cell), theory §19.
///
/// Clamped ion always; relaxed ion and the strain-charge tensor on request
/// ([`PiezoOptions`]). Every ingredient's convergence verdict is combined
/// (never assumed) and every `WARNING` line is carried through.
///
/// # Errors
/// Molecular input (no cell); a non-finite / non-positive / out-of-regime
/// strain step; a torus with a zero replication; any SCF or solver failure;
/// with `relax_ions`, a reference geometry that is not at internal
/// equilibrium (largest residual force above `1e-4` Eh/bohr); with
/// `strain_charge`, `elastic.relax_ions = true`.
pub fn piezoelectric_tensor(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &PiezoOptions,
) -> Result<PiezoelectricTensor> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the piezoelectric tensor requires a periodic input (a cell): it is the strain \
             derivative of the crystal polarization, and a molecule has no cell to strain"
                .into(),
        ));
    }
    let h = options.strain_step;
    if !(h.is_finite() && h > 0.0 && h < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "piezoelectric strain step must satisfy 0 < h < 0.1 (linear-response FD regime), \
             got {h}"
        )));
    }
    if options.replication.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "the piezoelectric tensor's BvK replication must be positive in every direction, \
             got {:?}",
            options.replication
        )));
    }
    if options.strain_charge && options.elastic.relax_ions {
        return Err(GxtbError::InvalidInput(
            "piezoelectric strain-charge tensor: pass ElasticOptions { relax_ions: false }; the \
             relaxed-ion C is assembled here as C − ΛᵀΦ⁺Λ/V, the same way the relaxed e is"
                .to_string(),
        ));
    }

    let mut log = ReportLog::new();
    let mut converged = true;
    let mut warnings: Vec<String> = Vec::new();
    let mut worst_unconverged: Option<(f64, usize)> = None;
    let mut absorb = |label: &str, ok: bool, lines: &[String], provenance: &Provenance| {
        converged &= ok;
        for line in lines {
            // Thirteen Berry reports repeat the same "no string / not
            // determined" lines; keep each distinct message once, with the
            // label of the report that raised it first.
            if !warnings.iter().any(|kept| kept.ends_with(line.as_str())) {
                warnings.push(format!("[{label}] {line}"));
            }
        }
        if let Provenance::Unconverged {
            residual,
            iterations,
        } = *provenance
        {
            let worse = match worst_unconverged {
                None => true,
                Some((worst, _)) => residual > worst,
            };
            if worse {
                worst_unconverged = Some((residual, iterations));
            }
        }
    };

    // ---- Reference -----------------------------------------------------------
    let (reference, reference_phases) =
        berry_polarization_with_phases(calculator, primitive, scf_options, options.replication)?;
    absorb(
        "berry reference",
        reference.converged,
        &reference.warnings,
        &reference.provenance,
    );
    let volume = reference.volume;
    let polarization = reference.polarization.clone();
    let determined = polarization.determined;

    // ---- Strain probes ---------------------------------------------------------
    let mut phase_leg = [[0.0; 6]; 3];
    let mut aes_leg = [[0.0; 6]; 3];
    let mut improper = [[0.0; 6]; 3];
    let mut convective = [[0.0; 6]; 3];
    let mut ionic_phase_drift = 0.0_f64;
    let mut column_determined = [[false; 6]; 3];
    for component in 0..6 {
        if !options.columns[component] {
            continue;
        }
        let probe = strain_probe(calculator, primitive, scf_options, options, component)?;
        for (report, sign) in [(&probe.plus.0, "+"), (&probe.minus.0, "-")] {
            absorb(
                &format!("berry probe {}{sign}", component + 1),
                report.converged,
                &report.warnings,
                &report.provenance,
            );
        }
        let result = clamped_piezo_column(
            (&polarization, &reference_phases),
            (&probe.plus.0.polarization, &probe.plus.1),
            (&probe.minus.0.polarization, &probe.minus.1),
            options.basis, component, h,
        )?;
        for alpha in 0..3 {
            column_determined[alpha][component] = result.determined[alpha];
            phase_leg[alpha][component] = result.phase[alpha];
            aes_leg[alpha][component] = result.aes[alpha];
            improper[alpha][component] = result.improper[alpha];
            convective[alpha][component] = result.convective[alpha];
            if determined[alpha] && !result.determined[alpha] {
                log.warn(format!(
                    "WARNING [piezo] column {} ({}): the strain gives an unsampled lattice \
                     vector a component along {} — that entry is undetermined and left at \
                     zero (probe a torus with three divisions along every direction the \
                     strain couples)",
                    component + 1,
                    ["xx", "yy", "zz", "yz", "xz", "xy"][component],
                    ["x", "y", "z"][alpha]
                ));
            }
        }
        ionic_phase_drift = ionic_phase_drift.max(probe.fractional_drift);

    }
    let mut clamped = [[0.0; 6]; 3];
    let mut route_deviation = 0.0_f64;
    for alpha in 0..3 {
        for component in 0..6 {
            clamped[alpha][component] = phase_leg[alpha][component] + aes_leg[alpha][component];
            if column_determined[alpha][component] {
                let second_route = improper[alpha][component] - convective[alpha][component];
                route_deviation =
                    route_deviation.max((clamped[alpha][component] - second_route).abs());
            }
        }
    }
    for alpha in 0..3 {
        if !determined[alpha] {
            let name = ["x", "y", "z"][alpha];
            log.warn(format!(
                "WARNING [piezo] polarization component {name} is not determined on the \
                 {:?} torus (a lattice direction with fewer than three divisions carries no \
                 Berry string): row {name} of every tensor is left at zero",
                options.replication
            ));
        }
    }
    if ionic_phase_drift > 1.0e-10 {
        log.warn(format!(
            "WARNING [piezo] the reduced ionic coordinates moved by {ionic_phase_drift:.3e} \
             between the ± probes; a clamped-ion strain must keep them fixed (theory 19.7)"
        ));
    }

    // ---- Relaxed ion -------------------------------------------------------------
    let mut internal_options = options.internal_strain.clone();
    internal_options.basis = options.basis;
    let frame = internal_options.frame;
    let relaxed = if options.relax_ions {
        let internal =
            internal_strain_from_stress(calculator, primitive, scf_options, &internal_options)?;
        absorb(
            "internal strain",
            internal.converged,
            &internal.warnings,
            &internal.provenance,
        );
        let residual_force = internal
            .base_forces
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        if residual_force > RELAXED_ION_FORCE_TOLERANCE {
            return Err(GxtbError::InvalidInput(format!(
                "the relaxed-ion piezoelectric tensor needs a geometry at INTERNAL \
                 equilibrium (∂u/∂v = −Φ⁺Λ is an equilibrium identity, theory §19.6); the \
                 largest residual force is {residual_force:.3e} Eh/bohr — relax the positions \
                 at fixed cell first"
            )));
        }
        let hessian = crate::hessian::analytic_hessian_report(calculator, primitive, scf_options)?;
        let hessian_provenance = Provenance::from_convergence_with(
            Provenance::Analytic,
            hessian.converged,
            hessian.max_cg_residual,
            0,
        );
        absorb(
            "hessian",
            hessian.converged,
            &hessian.warnings,
            &hessian_provenance,
        );
        let born = born_charges_dfpt_report(
            calculator,
            primitive,
            scf_options,
            options.replication,
            &options.solver,
        )?;
        absorb(
            "born charges",
            born.converged,
            &born.warnings,
            &born.provenance,
        );

        let natoms = primitive.len();
        let n = 3 * natoms;
        if born.charges.tensors.len() != natoms {
            return Err(GxtbError::DimensionMismatch {
                context: "piezoelectric relaxed-ion Born charges".to_string(),
                expected: format!("{natoms} Born tensors"),
                actual: format!("{} Born tensors", born.charges.tensors.len()),
            });
        }
        let (pseudo_inverse, acoustic_residual, modes_kept) =
            projected_pseudo_inverse(&hessian.cartesian, natoms, 1.0e-8)?;
        let mut correction = [[0.0; 6]; 3];
        for component in 0..6 {
            // ∂u/∂v_I = −Φ⁺ Λ[:, I]
            let mut column = vec![0.0; n];
            for (c, value) in column.iter_mut().enumerate() {
                *value = internal.lambda[c][component];
            }
            let solved = pseudo_inverse.mul_vec(&column)?;
            for (kappa, z) in born.charges.tensors.iter().enumerate() {
                for alpha in 0..3 {
                    let mut sum = 0.0;
                    for beta in 0..3 {
                        sum += z[alpha][beta] * (-solved[3 * kappa + beta]);
                    }
                    correction[alpha][component] += sum / volume;
                }
            }
        }
        let mut tensor = clamped;
        for alpha in 0..3 {
            for component in 0..6 {
                tensor[alpha][component] += correction[alpha][component];
            }
        }
        Some(RelaxedIonPiezo {
            tensor,
            correction,
            born: born.charges,
            internal_strain: internal,
            acoustic_residual,
            modes_kept,
            residual_force,
        })
    } else {
        None
    };

    // ---- Strain-charge tensor ------------------------------------------------------
    let (strain_charge, strain_charge_kind, strain_charge_residual, elastic_constants_used) =
        if options.strain_charge {
            let clamped_c =
                elastic_constants(calculator, primitive, scf_options, &options.elastic)?;
            let mut engineering_factor = [1.0; 6];
            for (i, factor) in engineering_factor.iter_mut().enumerate() {
                *factor = options.basis.to_engineering_factor(i)?;
            }
            let mut c_engineering = clamped_c.voigt;
            let (e_used, kind) = if let Some(relaxed_piezo) = relaxed.as_ref() {
                let internal = &relaxed_piezo.internal_strain;
                let hessian = crate::hessian::analytic_hessian_report(
                    calculator,
                    primitive,
                    scf_options,
                )?;
                let natoms = primitive.len();
                let n = 3 * natoms;
                let (pseudo_inverse, _, _) =
                    projected_pseudo_inverse(&hessian.cartesian, natoms, 1.0e-8)?;
                for j in 0..6 {
                    let mut column = vec![0.0; n];
                    for (c, value) in column.iter_mut().enumerate() {
                        *value = internal.lambda[c][j] * engineering_factor[j];
                    }
                    let solved = pseudo_inverse.mul_vec(&column)?;
                    for (i, row) in c_engineering.iter_mut().enumerate() {
                        let correction = solved.iter().zip(&internal.lambda)
                            .map(|(&value, lambda)| value * lambda[i]).sum::<f64>();
                        // Convert the second Λ leg to engineering Voigt.
                        // The solve's column was converted above.
                        row[j] -= correction * engineering_factor[i] / volume;
                    }
                }
                (&relaxed_piezo.tensor, "relaxed e with relaxed C")
            } else {
                (&clamped, "clamped e with clamped C")
            };
            let (d, residual, c_used) =
                strain_charge_response(e_used, &c_engineering, &engineering_factor)?;
            (Some(d), Some(kind), Some(residual), Some(c_used))
        } else {
            (None, None, None, None)
        };

    // ---- Report --------------------------------------------------------------------
    log.say(String::new());
    log.say(format!(
        "Piezoelectric tensor (the piezoelectric response, theory §19): PROPER response from the reduced Berry \
         phases on a fixed {}x{}x{} BvK torus, Voigt strain step {h:.3e} ({:?} basis)",
        options.replication[0], options.replication[1], options.replication[2], options.basis
    ));
    log.say(format!(
        "  primitive cell volume {volume:.6} bohr^3; strings sampled {:?}, components determined {:?}",
        polarization.sampled, determined
    ));
    log.say(
        "  columns: I = xx yy zz yz xz xy; rows: P_x P_y P_z   (e/bohr^2; x 57.2148 = C/m^2)"
            .to_string(),
    );
    say_rows(
        &mut log,
        "clamped-ion e (proper) = phase leg + AES leg",
        &clamped,
    );
    say_rows(&mut log, "  phase leg (19.6)", &phase_leg);
    say_rows(&mut log, "  AES atomic-dipole leg (proper)", &aes_leg);
    say_rows(
        &mut log,
        "improper tensor (Cartesian dP/dv, branch-reduced)",
        &improper,
    );
    say_rows(
        &mut log,
        "convective term (19.5) at the reference P",
        &convective,
    );
    log.say(format!(
        "  proper-route deviation max|e - (improper - convective)| = {route_deviation:.3e}; \
         reduced-ionic-coordinate drift under the probes {ionic_phase_drift:.3e} (19.7)"
    ));
    if let Some(relaxed_piezo) = relaxed.as_ref() {
        say_rows(&mut log, "relaxed-ion e", &relaxed_piezo.tensor);
        say_rows(
            &mut log,
            "  internal-strain correction (1/V) Z* (-Phi+ Lambda)",
            &relaxed_piezo.correction,
        );
        log.say(format!(
            "  Z* sum-rule residual {:.3e} e, acoustic residual of Phi {:.3e} Eh/bohr^2, \
             modes kept {}, residual force {:.3e} Eh/bohr",
            relaxed_piezo.born.sum_rule_residual,
            relaxed_piezo.acoustic_residual,
            relaxed_piezo.modes_kept,
            relaxed_piezo.residual_force
        ));
    }
    if let (Some(d), Some(kind), Some(residual)) = (
        strain_charge.as_ref(),
        strain_charge_kind,
        strain_charge_residual,
    ) {
        say_rows(
            &mut log,
            &format!("strain-charge d = e C^-1 ({kind}; e*bohr/Eh, x 1.9447e-11 = C/N)"),
            d,
        );
        log.say(format!(
            "  reconstruction max|d C - e| = {residual:.3e} e/bohr^2"
        ));
    }
    for line in &warnings {
        log.warn(format!("WARNING [piezo] {line}"));
    }
    if !converged {
        log.warn(
            "WARNING [piezo] at least one ingredient did not converge; the tensor is reported \
             with converged = false"
                .to_string(),
        );
    }

    let provenance = match worst_unconverged {
        Some((residual, iterations)) => Provenance::Unconverged {
            residual,
            iterations,
        },
        None if converged => Provenance::FiniteDifference { step: h },
        None => Provenance::Unconverged {
            residual: f64::NAN,
            iterations: 0,
        },
    };
    let (messages, logged_warnings) = log.into_parts();
    Ok(PiezoelectricTensor {
        clamped,
        phase_leg,
        aes_leg,
        improper,
        convective,
        route_deviation,
        ionic_phase_drift,
        relaxed,
        strain_charge,
        strain_charge_kind,
        strain_charge_residual,
        elastic_constants: elastic_constants_used,
        polarization,
        determined,
        column_determined,
        replication: options.replication,
        volume,
        strain_step: h,
        basis: options.basis,
        frame,
        converged,
        warnings: logged_warnings,
        provenance,
        messages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strain_charge_reconstructs_asymmetric_stress_and_converts_shear_coordinates() {
        let mut stiffness: [[f64; 6]; 6] = std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { 2.0 } else { 0.0 })
        });
        stiffness[1][1] = 3.0;
        stiffness[0][1] = -0.3;
        stiffness[1][0] = -0.1;
        let mut e = [[0.0; 6]; 3];
        e[0][0] = 1.0;
        let (d, residual, _) = strain_charge_response(&e, &stiffness, &[1.0; 6]).unwrap();
        let determinant = 2.0 * 3.0 - 0.3 * 0.1;
        assert!((d[0][0] - 3.0 / determinant).abs() < 2.0e-16);
        assert!((d[0][1] - 0.3 / determinant).abs() < 2.0e-16);
        assert!(residual < 2.0e-16);

        stiffness[0][1] = 0.0;
        stiffness[1][0] = 0.0;
        stiffness[0][5] = 1.0;
        stiffness[5][0] = 1.0;
        stiffness[5][5] = 3.0;
        e[0] = [0.0; 6];
        e[0][5] = 1.0;
        let (engineering, _, _) = strain_charge_response(&e, &stiffness, &[1.0; 6]).unwrap();
        let factors: [f64; 6] = std::array::from_fn(|i| StrainBasis::Tensor.to_engineering_factor(i).unwrap());
        e[0][5] = 2.0;
        let (tensor, residual, tensor_stiffness) = strain_charge_response(&e, &stiffness, &factors).unwrap();
        assert_eq!(tensor, engineering);
        assert!((tensor[0][0] + 0.2).abs() < 2.0e-16);
        assert!((tensor[0][5] - 0.4).abs() < 2.0e-16);
        assert!(residual < 2.0e-15);
        eprintln!("strain-charge tensor-basis reconstruction error {residual:.3e}");
        // Same physical strain: choose a normal amplitude and paired shear.
        let strain = [0.37, 0.0, 0.0, 0.0, 0.0, 0.23];
        let stress: [f64; 6] = tensor_stiffness.map(|row| {
            row.iter().zip(strain).map(|(&c, v)| c * v).sum()
        });
        let polarization: f64 = tensor[0].iter().zip(stress).map(|(&d, s)| d * s).sum();
        assert!((polarization - 2.0 * strain[5]).abs() < 3.0e-16);
    }


    #[test]
    fn proper_piezoelectric_columns_follow_each_spin_branch_under_strain() {
        const CELL: [[f64; 3]; 3] = [[3.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.5, -0.75, 5.0]];
        const VOLUME: f64 = 60.0;
        let h = 1.0e-4;
        let p0 = [0.15, -0.2, 0.05];
        let reduced_phase = |p: [f64; 3], f: f64| {
            let factor = VOLUME * TAU / f;
            let z = factor * p[2] / 5.0;
            let y = (factor * p[1] + 0.75*z) / 4.0;
            let x = (factor * p[0] - y - 0.5*z) / 3.0;
            [x, y, z]
        };
        let mut error = [0.0_f64; 3];
        let mut old_improper_error = 0.0_f64;
        let mut old_spin_error = 0.0_f64;
        for component in [0, 3, 5] {
            let slope = [0.02, -0.03, 0.04].map(|v| (component + 1) as f64 * v);
            let carry = |[x, y, z]: [f64; 3], t: f64| {
                match component {
                    0 => [x, y / (1.0+t), z / (1.0+t)],
                    3 => [x, y + 0.5*t*z, z + 0.5*t*y].map(|v| v / (1.0-t*t/4.0)),
                    5 => [x + 0.5*t*y, y + 0.5*t*x, z].map(|v| v / (1.0-t*t/4.0)),
                    _ => unreachable!(),
                }
            };
            let convective = |[x, y, z]: [f64; 3]| match component {
                0 => [0.0, -y, -z],
                3 => [0.0, 0.5*z, 0.5*y],
                5 => [0.5*y, 0.5*x, 0.0],
                _ => unreachable!(),
            };
            for branches in [
                [[0.0; 3], [0.0; 3]],
                [[1.0, -2.0, 3.0], [-1.0, 1.0, 2.0]],
            ] {
                for open_shell in [false, true] {
                    let channels = if open_shell { 2 } else { 1 };
                    let occupancy = if open_shell { 1.0 } else { 2.0 };
                    let branch_offset: [f64; 3] = std::array::from_fn(|a| {
                        branches[..channels].iter().map(|shift| {
                            (0..3).map(|b| occupancy*shift[b]*CELL[b][a]/VOLUME).sum::<f64>()
                        }).sum()
                    });
                    let branched: [f64; 3] = std::array::from_fn(|a| p0[a] + branch_offset[a]);
                    let exact_p = |t: f64| carry(std::array::from_fn(|a| branched[a] + t*slope[a]), t);
                    let oracle = |a| (exact_p(h)[a] - exact_p(-h)[a]) / (2.0*h);
                    let sample_at = |t: f64, corner_wraps: bool| {
                        let quantum = CELL.map(|v| carry(v.map(|x| x/VOLUME), t));
                        let phases: Vec<_> = (0..channels).map(|spin| {
                            let (offset_fraction, slope_fraction) = if open_shell {
                                if spin == 0 { (0.18, 0.25) } else { (0.82, 0.75) }
                            } else {
                                (1.0, 1.0)
                            };
                            let p = std::array::from_fn(|a| offset_fraction*p0[a] + t*slope_fraction*slope[a]);
                            let mut phase = reduced_phase(p, occupancy);
                            for (a, value) in phase.iter_mut().enumerate() {
                                let corner = if corner_wraps && (a + spin) % 2 == 0 {
                                    if t > 0.0 { 1.0 } else { -2.0 }
                                } else { 0.0 };
                                *value += TAU*(branches[spin][a] + corner);
                            }
                            BerryChannelPhase { phase, occupancy }
                        }).collect();
                        let electronic = std::array::from_fn(|a| phases.iter().map(|spin| {
                            (0..3).map(|b| spin.occupancy*spin.phase[b]/TAU*quantum[b][a]).sum::<f64>()
                        }).sum());
                        (BerryPolarization {
                            electronic, ionic: [0.0; 3], atomic_dipole: [0.0; 3], total: electronic,
                            phase: phases[0].phase, quantum, sampled: [true; 3], determined: [true; 3],
                            string_length: [3; 3], worst_link_deficit: 0.0,
                        }, phases)
                    };
                    let (base, base_spin) = sample_at(0.0, false);
                    for aliases in [false, true] {
                        let (positive, positive_spin) = sample_at(h, aliases);
                        let (mut negative, negative_spin) = sample_at(-h, aliases);
                        let legacy = negative.difference(&positive);
                        for a in 0..3 {
                            old_improper_error = old_improper_error.max((legacy[a]/(2.0*h) - oracle(a)).abs());
                        }
                        if open_shell {
                            let legacy_reduced: [f64; 3] = std::array::from_fn(|a| (0..3).map(|b| {
                                2.0*base.quantum[b][a] / TAU
                                    * wrap_to_pi(positive.phase[b]-negative.phase[b]) / (2.0*h)
                            }).sum());
                            old_spin_error = old_spin_error.max((legacy_reduced[2]-slope[2]).abs());
                        }
                        for reverse in [false, true] {
                            let plus = (&positive, positive_spin.as_slice());
                            let minus = (&negative, negative_spin.as_slice());
                            let (p, m, step) = if reverse { (minus, plus, -h) } else { (plus, minus, h) };
                            let result = clamped_piezo_column(
                                (&base, &base_spin), p,m,StrainBasis::Engineering,component,step,
                            ).unwrap();
                            assert_eq!(result.determined,[true; 3]);
                            assert_eq!(result.aes,[0.0; 3]);
                            for a in 0..3 {
                                error[0] = error[0].max((result.phase[a]-slope[a]).abs());
                                error[1] = error[1].max((result.improper[a]-oracle(a)).abs());
                                error[2] = error[2].max((result.convective[a]-convective(branched)[a]).abs());
                            }
                        }
                        negative.determined[2] = false;
                        let masked = clamped_piezo_column(
                            (&base, &base_spin), (&positive,&positive_spin), (&negative,&negative_spin),
                            StrainBasis::Engineering,component,h,
                        ).unwrap();
                        assert_eq!(masked.determined,[true,true,false]);
                        assert_eq!([masked.phase[2],masked.improper[2],masked.convective[2]],[0.0;3]);
                        negative.sampled[2] = false;
                        assert!(clamped_piezo_column(
                            (&base, &base_spin), (&positive,&positive_spin), (&negative,&negative_spin),
                            StrainBasis::Engineering,component,h,
                        ).is_err());
                    }
                }
            }
        }
        println!("proper, improper, convective errors {error:?}, legacy improper {old_improper_error:.3e}, legacy spin {old_spin_error:.3e}");
        assert!(error.into_iter().all(|e| e < 5.0e-10));
        assert!(old_improper_error > 1.0e-2 && old_spin_error > 0.1);
    }

    #[test]
    fn wrap_to_pi_reduces_onto_the_principal_branch() {
        assert_eq!(wrap_to_pi(0.0), 0.0);
        assert!((wrap_to_pi(3.0) - 3.0).abs() < 1.0e-15);
        assert!((wrap_to_pi(3.0 + TAU) - 3.0).abs() < 1.0e-12);
        assert!((wrap_to_pi(-3.0 - 2.0 * TAU) + 3.0).abs() < 1.0e-12);
        // exactly −π maps to +π (half-open interval (−π, π])
        assert!((wrap_to_pi(-std::f64::consts::PI) - std::f64::consts::PI).abs() < 1.0e-15);
    }

    /// (19.3) per unit Voigt amplitude: a normal strain along `i` carries
    /// `P_i` along and dilates the volume, so `∂P_α/∂ε_ii = δ_αi P_i − P_α`;
    /// an engineering shear `γ_xy` (`ε_xy = ε_yx = ½`) gives
    /// `∂P_x/∂γ = ½ P_y`, `∂P_y/∂γ = ½ P_x`, `∂P_z/∂γ = 0`.
    #[test]
    fn convective_column_is_the_carried_polarization_minus_the_dilation() {
        let p = [0.3, -0.2, 0.7];
        let xx = convective_column(StrainBasis::Engineering, 0, p);
        assert!((xx[0] - (p[0] - p[0])).abs() < 1.0e-15);
        assert!((xx[1] - (-p[1])).abs() < 1.0e-15);
        assert!((xx[2] - (-p[2])).abs() < 1.0e-15);
        let xy = convective_column(StrainBasis::Engineering, 5, p);
        assert!((xy[0] - 0.5 * p[1]).abs() < 1.0e-15);
        assert!((xy[1] - 0.5 * p[0]).abs() < 1.0e-15);
        assert!(xy[2].abs() < 1.0e-15);
        let xy_tensor = convective_column(StrainBasis::Tensor, 5, p);
        assert!((xy_tensor[0] - p[1]).abs() < 1.0e-15);
        // zero polarization ⇒ no convective term at all (the §19.2 pin)
        let zero = convective_column(StrainBasis::Engineering, 3, [0.0; 3]);
        assert_eq!(zero, [0.0; 3]);
    }
}
