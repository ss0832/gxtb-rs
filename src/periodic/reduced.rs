// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Reduced periodicity — 2D slabs and 1D chains — and what the 3D Ewald sum
//! over their vacuum-padded cell actually computes (THEORY.md §13).
//!
//! # The honest position
//! With a per-axis [`Periodicity`] mask every REAL-SPACE lattice sum of the
//! crate emits only the `n = 0` image along a vacuum axis
//! ([`super::neighbors::lattice_translations_within`], the softmin exchange
//! window, supercell replication, k grids), so the short-range physics of a
//! slab or chain is exactly the slab's or chain's. The ELECTROSTATICS is a
//! different matter: the crate keeps the 3D Ewald sum
//! ([`super::EwaldSummation`], [`super::neighbors::lattice_translations_within_bulk`])
//! over the padded cell, which is the energy of an infinite STACK of copies
//! of the system separated by the vacuum. Two things separate the stack from
//! the isolated system. For a slab the first, the depolarization term, is
//! added to the sum, so a polar slab is computed like any other; what is left
//! falls off exponentially with the vacuum. For a chain nothing is added.
//! This module measures what is left and GATES the run on it, so a
//! reduced-periodicity energy is either within the stated tolerance of the
//! isolated answer or refused with a typed error — never smooth, plausible
//! and wrong.
//!
//! # What the stack adds (derivations in THEORY.md §13.2)
//! Write the cell charge distribution as monopoles `q_i` (Mulliken) plus,
//! when AES is on, atomic dipoles `μ_i` and quadrupoles `Θ_i`, and let
//! `M = Σ q_i r_i + Σ μ_i` be the cell dipole (the same sum
//! `CalculationResult::dipole` reports). For a NEUTRAL cell:
//!
//! 1. **Depolarization (tin-foil) term.** The 3D sum with conducting boundary
//!    conditions differs from the isolated slab by `−2π M_⊥²/V` (Yeh &
//!    Berkowitz 1999, Smith 1981), `M_⊥` the dipole along the slab normal.
//!    It decays only as `1/L_vac` (through `V = A·h`), so no practical vacuum
//!    converges it away. **A slab carries the missing `+2π M_⊥²/V`**: every
//!    kernel of [`super::EwaldSummation`] built on a slab contains the pair
//!    term `−(2π/V)(n̂·r_ij)²` (THEORY.md §13.5), so the Fock potential, the
//!    forces, the stress and every higher derivative follow from the same
//!    kernel as the rest of the electrostatics, and the potential is measured
//!    from the middle of the two vacuum levels.
//!
//!    The atomic dipoles of AES enter through its long-range amplitudes `a_1`
//!    (charge–dipole) and `a_2` (dipole–dipole) and its dipole scales `S_i`,
//!    so with `M_q = Σ q_i z_i` and `M_μ = Σ S_i μ_i,z` the term is
//!    `(2π/V)(M_q² + 2 a_1 M_q M_μ + a_2 M_μ²)`, which
//!    [`StackElectrostatics::depolarization_energy`] reports.
//!    `tests/pbc_reduced_periodicity.rs` measures it as the `1/L` coefficient
//!    of the uncorrected stack.
//!
//!    For a chain the tin-foil form `2π M_⊥²/V` (`M_⊥` transverse to the axis)
//!    is an order-of-magnitude estimate of the conditionally convergent
//!    line-dipole lattice term (`∝ 1/L²`); nothing is added and a polar chain
//!    is refused.
//! 2. **Replica interaction proper.** Everything else the stack adds is the
//!    absolutely convergent interaction of the cell with its copies:
//!    * slab — the in-plane Fourier components `G ≠ 0` of the 2D lattice
//!      potential decay as `e^{−|G| z}`, so the stack contributes
//!      `½ Σ_{n≠0} E_n` with
//!      `|E_n| ≤ (2π/A) Σ_{G≠0} Q_eff(|G|)² e^{−|G|(|n| h − Δz)}/|G|`, i.e. the
//!      bound `B_slab = (2π/A) Σ_{G≠0} Q_eff(|G|)² e^{−|G| L_vac} / (|G| (1 − e^{−|G| h}))`
//!      with `L_vac = h − Δz` the vacuum thickness (`h` the perpendicular
//!      cell height, `Δz` the atomic extent along the normal). The `G = 0`
//!      component is `−(2π/A) Σ_ij q_i q_j |z_ij − n h|`, which vanishes
//!      identically for a neutral cell once the copies do not overlap — that
//!      is why the dipole enters only through the boundary-condition term
//!      above and not here.
//!    * chain — the along-axis Fourier components `m ≠ 0` of a 1D lattice
//!      potential are `(4/a) Σ_{m≥1} K_0(G_m ρ) cos(G_m x)`, bounded with
//!      `K_0(x) ≤ √(π/2x) e^{−x}` at the closest approach `d_n = ρ_n − 2Δ` of
//!      the `n`-th transverse replica (`Δ` the chain radius); the `m = 0`
//!      component is the 2D Coulomb (`−(2/a) ln ρ`) interaction of the
//!      line-averaged charge, whose multipole expansion about the chain axis
//!      has `k = 1, 3` vanishing for a neutral cell, `k = 2` equal to the
//!      transverse-dipole term treated in item 1. The `k ≥ 4` remainder
//!      includes the derivatives of the logarithmic series for the AES
//!      dipoles and quadrupoles. The geometric spread carries fewer
//!      powers for these differentiated terms, with the same vacuum
//!      decay `1/L⁴` as for charges. See Arnold and Holm (2005),
//!      <https://doi.org/10.1063/1.2052647>, for the 1D Coulomb kernel.
//!
//!    `Q_eff(κ) = Σ|q_i| + κ Σ s_i|μ_i| + κ² Σ‖Θ_i‖_F` folds the AES
//!    multipoles in through the derivative factors their Ewald kernels carry
//!    (`κ` depends on the Fourier mode and `s_i` is the AES dipole-leg
//!    kernel scale). In the logarithmic part the charge, charge–dipole,
//!    dipole–dipole and charge–quadrupole channels are bounded separately,
//!    using their amplitudes and the order of the corresponding derivative.
//!
//! # The gate
//! [`StackElectrostatics::gate`] refuses a chain whose depolarization estimate
//! exceeds the tolerance (`NotImplemented`, the Ewald structure-factor route)
//! and a slab or chain whose replica bound does (`InvalidInput`: thicken the
//! vacuum; the message says by how much). Both numbers are validated against
//! MEASURED vacuum sweeps in `tests/pbc_reduced_periodicity.rs`: the bound
//! must sit above the measured residual at every vacuum, for a polar and a
//! non-polar slab, and the sweeps must actually move (non-vacuity).

use super::lattice::{Lattice, Periodicity, cross, dot, norm3, scaled};
use crate::error::{GxtbError, Result};
use crate::formula::multipole::AesAtomicMultipoles;

/// Default tolerance (Eh per cell) of [`StackElectrostatics::gate`] —
/// `GeneratedScfOptions::reduced_periodicity_stack_tolerance`. Sits two
/// orders above the SCF energy tolerance and at the level the FD force/stress
/// gates resolve; a non-polar slab reaches it with a vacuum of about two
/// in-plane lattice constants, a chain with a few tens of bohr (measured in
/// `tests/pbc_reduced_periodicity.rs`).
pub const DEFAULT_STACK_TOLERANCE: f64 = 1.0e-6;

/// Below this the exponential tails are dropped from the enumerations
/// (`e^{−70} ≈ 4e−31`, far under the f64 resolution of any total).
const EXPONENT_HORIZON: f64 = 70.0;

/// The roadmap stage that owns the missing electrostatics: design §12 (the
/// Ewald structure-factor route) is where a genuine 1D Ewald sum would land.
fn not_implemented(feature: String) -> GxtbError {
    GxtbError::NotImplemented {
        feature,
        stage: "the Ewald structure-factor route (design §12 Ewald: reduced-dimensional electrostatics — a 1D Ewald sum \
                for the polar chain)"
            .to_string(),
    }
}

/// Refuse a feature that needs every lattice vector to be a genuine degree of
/// freedom — cell relaxation and the elastic/TOEC/FOEC family — for a slab or
/// chain. The affine-strain derivative (`periodic_stress`) itself is NOT
/// refused: it is the exact derivative of the computed energy under the
/// affine deformation (THEORY.md §13.4). What is refused is treating a vacuum
/// axis as a cell degree of freedom to relax or to differentiate elastic
/// constants along.
pub fn require_bulk(cell: &Lattice, feature: &str) -> Result<()> {
    if cell.is_bulk() {
        return Ok(());
    }
    Err(GxtbError::NotImplemented {
        feature: format!(
            "{feature} for a {} (pbc {}): a non-periodic lattice vector is not a cell degree \
             of freedom, so the components along it have no lattice meaning and the in-plane \
             ones need the per-area (slab) / per-length (chain) normalization instead of 1/V",
            cell.periodicity().kind_label(),
            cell.periodicity()
        ),
        stage: "strain response (design §7 strain response: constrained cell degrees of freedom of a slab or \
                chain)"
            .to_string(),
    })
}

/// A charged cell with reduced periodicity is refused BEFORE the SCF: the
/// 3D Ewald sum neutralizes it with a uniform background that fills the
/// vacuum too — a jellium-in-vacuum model, not a charged slab (whose Coulomb
/// energy per cell is infinite without a compensating charge somewhere).
pub fn charged_cell_gate(cell: &Lattice, total_charge: i32) -> Result<()> {
    if cell.is_bulk() || total_charge == 0 {
        return Ok(());
    }
    Err(GxtbError::InvalidInput(format!(
        "a charged {} (pbc {}, total charge {total_charge}) is not computable with the 3D \
         Ewald sum: the neutralizing background would fill the vacuum, which is a different \
         system from a charged slab/chain (whose Coulomb energy per cell is infinite). Make the \
         cell neutral (counter-ions in the cell) or use the 3D bulk",
        cell.periodicity().kind_label(),
        cell.periodicity()
    )))
}

/// The measured/bounded electrostatics of a slab or chain computed as a 3D
/// stack (module docs). Energies in Eh per cell, lengths in bohr, moments in
/// atomic units.
#[derive(Clone, Debug, PartialEq)]
pub struct StackElectrostatics {
    pub periodicity: Periodicity,
    /// `M = Σ q_i r_i + Σ μ_i`, all three Cartesian components.
    pub cell_dipole: [f64; 3],
    /// The part of `M` along the vacuum direction(s): `(M·n̂) n̂` for a slab,
    /// `M − (M·â) â` for a chain.
    pub transverse_dipole: [f64; 3],
    /// The tin-foil depolarization energy the plain 3D sum lacks relative to
    /// the isolated system: for a slab the exact form with the AES amplitudes
    /// (module docs), which the energy contains; for a chain the
    /// order-of-magnitude `2π |M_⊥|² / V`, which it does not.
    pub depolarization_energy: f64,
    /// `4π M_⊥/A` of a slab (Eh per unit charge): the electrostatic potential
    /// far above it (towards the vacuum lattice vector) minus the one far
    /// below, which is also the
    /// difference of the work functions of its two faces. 0 for a chain.
    pub vacuum_potential_step: f64,
    /// Upper bound on the exponentially decaying replica interaction
    /// (the `G ≠ 0` / `m ≠ 0` Fourier components).
    pub replica_bound_exponential: f64,
    /// Upper bound on the algebraic (`1/L⁴`) replica interaction of a chain's
    /// line-averaged multipoles beyond the dipole; identically 0 for a slab.
    pub replica_bound_algebraic: f64,
    /// Vacuum thickness: `h − Δz` for a slab; nearest replica separation
    /// minus twice the chain radius for a chain.
    pub vacuum_thickness: f64,
    /// Smallest in-plane `|G|` (slab) or `2π/a` (chain): the decay rate of
    /// the leading exponential term.
    pub leading_decay_rate: f64,
    /// `Σ|q_i|`, `Σ s_i|μ_i|`, `Σ‖Θ_i‖_F` entering `Q_eff`.
    pub charge_norm: f64,
    pub dipole_norm: f64,
    pub quadrupole_norm: f64,
    /// Cell volume (bohr³) — `V` of the depolarization term.
    pub volume: f64,
}

impl StackElectrostatics {
    /// Total replica-interaction bound (exponential + algebraic).
    pub fn replica_interaction_bound(&self) -> f64 {
        self.replica_bound_exponential + self.replica_bound_algebraic
    }

    /// Refuse the state when the stack terms exceed `tolerance` (Eh per
    /// cell) — see the module docs for which error each condition raises.
    pub fn gate(&self, tolerance: f64) -> Result<()> {
        if !(tolerance.is_finite() && tolerance > 0.0) && tolerance != f64::INFINITY {
            return Err(GxtbError::InvalidInput(format!(
                "reduced-periodicity stack tolerance must be positive (or +inf to measure), got \
                 {tolerance}"
            )));
        }
        let kind = self.periodicity.kind_label();
        if self.periodicity.dimension() == 1 && self.depolarization_energy > tolerance {
            let m = norm3(self.transverse_dipole);
            return Err(not_implemented(format!(
                "the electrostatics of a POLAR {kind} (pbc {}): the cell dipole along the vacuum \
                 direction is |M_perp| = {m:.4e} e*bohr, so the 3D tin-foil Ewald sum over the \
                 padded cell misses the depolarization energy 2*pi*M_perp^2/V = {:.3e} Eh per \
                 cell (tolerance {tolerance:.1e}; V = {:.1} bohr^3), a term that decays only as \
                 a power of 1/L_vac and is not converged away by any practical vacuum. A \
                 centrosymmetric (non-polar) {kind} does not have this term",
                self.periodicity, self.depolarization_energy, self.volume
            )));
        }
        let bound = self.replica_interaction_bound();
        if bound > tolerance {
            return Err(GxtbError::InvalidInput(format!(
                "the vacuum of this {kind} (pbc {}) is too thin: the bound on the interaction \
                 between the {kind} and its periodic replicas across the vacuum is {bound:.3e} Eh \
                 per cell (exponential part {:.3e}, algebraic part {:.3e}; tolerance \
                 {tolerance:.1e}) at a vacuum thickness of {:.2} bohr. A vacuum of about {:.1} \
                 bohr would bring the bound under the tolerance",
                self.periodicity,
                self.replica_bound_exponential,
                self.replica_bound_algebraic,
                self.vacuum_thickness,
                self.suggested_vacuum(tolerance),
            )));
        }
        Ok(())
    }

    /// The vacuum thickness at which the current bounds would fall to
    /// `tolerance` (from the leading exponential rate and the `1/L⁴` law).
    pub fn suggested_vacuum(&self, tolerance: f64) -> f64 {
        let mut needed = self.vacuum_thickness;
        if self.replica_bound_exponential > tolerance && self.leading_decay_rate > 0.0 {
            needed = needed.max(
                self.vacuum_thickness
                    + (self.replica_bound_exponential / tolerance).ln() / self.leading_decay_rate,
            );
        }
        if self.replica_bound_algebraic > tolerance {
            needed = needed
                .max(self.vacuum_thickness * (self.replica_bound_algebraic / tolerance).powf(0.25));
        }
        needed
    }

    /// Multi-line human-readable report (the CLI prints it; `--scf-verbose`
    /// echoes it from the SCF).
    pub fn summary(&self) -> String {
        let (state, step) = if self.periodicity.dimension() == 2 {
            (
                "the slab dipole term; in the energy",
                format!(
                    "\nstack.vacuum_potential_step = {:.6e} Eh/e (above minus below the slab)",
                    self.vacuum_potential_step
                ),
            )
        } else {
            ("2*pi*M_perp^2/V; the 3D sum lacks it", String::new())
        };
        format!(
            "periodicity = {} ({}: {} periodic axes)\n\
             stack.vacuum_thickness = {:.6} bohr\n\
             stack.cell_dipole = {:.6e} {:.6e} {:.6e} e*bohr\n\
             stack.transverse_dipole = {:.6e} e*bohr\n\
             stack.depolarization_energy = {:.6e} Eh ({state})\n\
             stack.replica_bound = {:.6e} Eh (exponential {:.3e}, algebraic {:.3e}){step}",
            self.periodicity,
            self.periodicity.kind_label(),
            self.periodicity.dimension(),
            self.vacuum_thickness,
            self.cell_dipole[0],
            self.cell_dipole[1],
            self.cell_dipole[2],
            norm3(self.transverse_dipole),
            self.depolarization_energy,
            self.replica_interaction_bound(),
            self.replica_bound_exponential,
            self.replica_bound_algebraic,
        )
    }
}

/// Evaluate [`StackElectrostatics`] for a cell with reduced periodicity.
///
/// * `positions` / `charges` — the (super)cell atoms and their converged
///   Mulliken charges.
/// * `dipoles` / `dipole_scales` / `quadrupoles` — the AES atomic multipoles
///   when the state carries them (`None` when AES is off); `dipole_scales`
///   is the per-atom dipole-leg kernel scale `S_μ(A)` (default 1).
///   This array-based entry takes unit envelopes for the long-range AES
///   amplitudes. The SCF gate and report use the active state amplitudes.
///
/// # Errors
/// The cell must have reduced periodicity (a bulk cell has no stack to
/// measure — callers check `is_bulk()` first), the arrays must agree in
/// length, and the periodic copies must not overlap (`vacuum_thickness > 0`).
pub fn stack_electrostatics(
    cell: &Lattice,
    positions: &[[f64; 3]],
    charges: &[f64],
    dipoles: Option<&[[f64; 3]]>,
    dipole_scales: Option<&[f64]>,
    quadrupoles: Option<&[[[f64; 3]; 3]]>,
) -> Result<StackElectrostatics> {
    stack_electrostatics_with_amplitudes(
        cell,
        positions,
        charges,
        dipoles,
        dipole_scales,
        quadrupoles,
        [1.0; 2],
    )
}

/// [`stack_electrostatics`] with the long-range AES amplitudes and dipole
/// scales of a converged state: what the SCF gate and the reports evaluate.
///
/// # Errors
/// Those of [`stack_electrostatics`].
pub fn stack_electrostatics_for_state(
    cell: &Lattice,
    positions: &[[f64; 3]],
    charges: &[f64],
    multipoles: Option<&AesAtomicMultipoles>,
) -> Result<StackElectrostatics> {
    stack_electrostatics_with_amplitudes(
        cell,
        positions,
        charges,
        multipoles.map(|m| m.dipoles.as_slice()),
        multipoles.and_then(|m| m.dipole_kernel_scale.as_deref()),
        multipoles.map(|m| m.quadrupoles.as_slice()),
        multipoles.map_or([0.0; 2], |m| [m.damping.amplitude[0], m.damping.amplitude[1]]),
    )
}

fn stack_electrostatics_with_amplitudes(
    cell: &Lattice,
    positions: &[[f64; 3]],
    charges: &[f64],
    dipoles: Option<&[[f64; 3]]>,
    dipole_scales: Option<&[f64]>,
    quadrupoles: Option<&[[[f64; 3]; 3]]>,
    amplitudes: [f64; 2],
) -> Result<StackElectrostatics> {
    let [charge_dipole, second_derivative] = amplitudes.map(f64::abs);
    if amplitudes.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "stack electrostatics requires finite long-range AES amplitudes".into(),
        ));
    }
    let periodicity = cell.periodicity();
    if periodicity.is_bulk() {
        return Err(GxtbError::InvalidInput(
            "stack_electrostatics: the cell is the 3D bulk — there is no vacuum stack to measure"
                .to_string(),
        ));
    }
    let nat = positions.len();
    if charges.len() != nat
        || dipoles.is_some_and(|d| d.len() != nat)
        || dipole_scales.is_some_and(|s| s.len() != nat)
        || quadrupoles.is_some_and(|q| q.len() != nat)
    {
        return Err(GxtbError::DimensionMismatch {
            context: "stack_electrostatics".to_string(),
            expected: format!("{nat} charges/dipoles/quadrupoles"),
            actual: format!(
                "{} charges, {:?} dipoles, {:?} scales, {:?} quadrupoles",
                charges.len(),
                dipoles.map(|d| d.len()),
                dipole_scales.map(|s| s.len()),
                quadrupoles.map(|q| q.len())
            ),
        });
    }
    if nat == 0 {
        return Err(GxtbError::InvalidInput(
            "stack_electrostatics needs at least one atom".to_string(),
        ));
    }

    // Multipole norms and the cell dipole.
    let mut charge_norm = 0.0;
    let mut dipole_norm = 0.0;
    let mut quadrupole_norm = 0.0;
    let mut cell_dipole = [0.0; 3];
    let mut charge_moment = [0.0; 3];
    let mut kernel_dipole = [0.0; 3];
    for (i, (r, q)) in positions.iter().zip(charges).enumerate() {
        charge_norm += q.abs();
        for axis in 0..3 {
            cell_dipole[axis] += q * r[axis];
            charge_moment[axis] += q * r[axis];
        }
        if let Some(dipoles) = dipoles {
            let scale = dipole_scales.map_or(1.0, |s| s[i]);
            dipole_norm += scale.abs() * norm3(dipoles[i]);
            for axis in 0..3 {
                cell_dipole[axis] += dipoles[i][axis];
                kernel_dipole[axis] += scale * dipoles[i][axis];
            }
        }
        if let Some(quadrupoles) = quadrupoles {
            quadrupole_norm += quadrupoles[i]
                .iter()
                .flatten()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
        }
    }
    let amplitude_envelope = 1.0_f64.max(charge_dipole).max(second_derivative);
    let q_eff = |kappa: f64| {
        charge_norm + amplitude_envelope * kappa * (dipole_norm + kappa * quadrupole_norm)
    };
    let volume = cell.volume();
    let rows = *cell.vectors();

    match periodicity.dimension() {
        2 => {
            let axes = periodicity.periodic_axes();
            let vacuum_axis = periodicity.vacuum_axes()[0];
            let (a_p, a_q, a_n) = (rows[axes[0]], rows[axes[1]], rows[vacuum_axis]);
            let normal = cross(a_p, a_q);
            let area = norm3(normal);
            let n_hat = scaled(normal, 1.0 / area);
            let height = dot(a_n, n_hat).abs();
            let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for r in positions {
                let z = dot(*r, n_hat);
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
            let vacuum = height - (z_max - z_min);
            if vacuum <= 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "slab (pbc {periodicity}): the atoms span {:.3} bohr along the slab normal \
                     but the cell is only {height:.3} bohr high there — the periodic copies \
                     overlap; there is no vacuum to converge",
                    z_max - z_min
                )));
            }
            let m_perp = dot(cell_dipole, n_hat);
            let transverse_dipole = scaled(n_hat, m_perp);
            let (monopole, dipolar) = (dot(charge_moment, n_hat), dot(kernel_dipole, n_hat));
            let depolarization_energy = 2.0 * std::f64::consts::PI / volume
                * (monopole * monopole
                    + 2.0 * amplitudes[0] * monopole * dipolar
                    + amplitudes[1] * dipolar * dipolar);

            // In-plane reciprocal vectors: a_p·b_p = 2π, a_q·b_p = 0, both ⊥ n̂.
            let two_pi = 2.0 * std::f64::consts::PI;
            let b_p = scaled(cross(a_q, n_hat), two_pi / area);
            let b_q = scaled(cross(n_hat, a_p), two_pi / area);
            let g_max = EXPONENT_HORIZON / vacuum;
            let m_p_max = (g_max * norm3(a_p) / two_pi).floor() as i64 + 1;
            let m_q_max = (g_max * norm3(a_q) / two_pi).floor() as i64 + 1;
            let mut bound = 0.0;
            let mut g_min = f64::INFINITY;
            for m_p in -m_p_max..=m_p_max {
                for m_q in -m_q_max..=m_q_max {
                    if m_p == 0 && m_q == 0 {
                        continue;
                    }
                    let g = [
                        m_p as f64 * b_p[0] + m_q as f64 * b_q[0],
                        m_p as f64 * b_p[1] + m_q as f64 * b_q[1],
                        m_p as f64 * b_p[2] + m_q as f64 * b_q[2],
                    ];
                    let g_norm = norm3(g);
                    g_min = g_min.min(g_norm);
                    if g_norm > g_max {
                        continue;
                    }
                    let qe = q_eff(g_norm);
                    bound += (two_pi / area) * qe * qe * (-g_norm * vacuum).exp()
                        / (g_norm * (1.0 - (-g_norm * height).exp()));
                }
            }
            Ok(StackElectrostatics {
                periodicity,
                cell_dipole,
                transverse_dipole,
                depolarization_energy,
                vacuum_potential_step: 2.0 * two_pi * m_perp / area * dot(a_n, n_hat).signum(),
                replica_bound_exponential: bound,
                replica_bound_algebraic: 0.0,
                vacuum_thickness: vacuum,
                leading_decay_rate: g_min,
                charge_norm,
                dipole_norm,
                quadrupole_norm,
                volume,
            })
        }
        1 => {
            let axis = periodicity.periodic_axes()[0];
            let vacuum_axes = periodicity.vacuum_axes();
            let a_vec = rows[axis];
            let a = norm3(a_vec);
            let a_hat = scaled(a_vec, 1.0 / a);
            let transverse = |r: [f64; 3]| -> [f64; 3] {
                let along = dot(r, a_hat);
                [
                    r[0] - along * a_hat[0],
                    r[1] - along * a_hat[1],
                    r[2] - along * a_hat[2],
                ]
            };
            let w_u = transverse(rows[vacuum_axes[0]]);
            let w_v = transverse(rows[vacuum_axes[1]]);
            let area_perp = norm3(cross(w_u, w_v));
            // Chain radius about the transverse centroid.
            let mut centroid = [0.0; 3];
            let rho: Vec<[f64; 3]> = positions.iter().map(|r| transverse(*r)).collect();
            for r in &rho {
                for component in 0..3 {
                    centroid[component] += r[component] / nat as f64;
                }
            }
            let radius = rho
                .iter()
                .map(|r| norm3([r[0] - centroid[0], r[1] - centroid[1], r[2] - centroid[2]]))
                .fold(0.0, f64::max);
            // 2D perpendicular widths of the transverse replica lattice:
            // |n_u w_u + n_v w_v| ≥ |n_u| h_u, so a radius R is covered by
            // |n_u| ≤ R/h_u + 1.
            let h_u = area_perp / norm3(w_v);
            let h_v = area_perp / norm3(w_u);
            let replica = |n_u: i64, n_v: i64| -> [f64; 3] {
                [
                    n_u as f64 * w_u[0] + n_v as f64 * w_v[0],
                    n_u as f64 * w_u[1] + n_v as f64 * w_v[1],
                    n_u as f64 * w_u[2] + n_v as f64 * w_v[2],
                ]
            };
            // Nearest replica: the minimum is attained within the range that
            // covers the shorter generator.
            let short = norm3(w_u).min(norm3(w_v));
            let (nu_near, nv_near) = (
                (short / h_u).floor() as i64 + 1,
                (short / h_v).floor() as i64 + 1,
            );
            let mut rho_min = f64::INFINITY;
            for n_u in -nu_near..=nu_near {
                for n_v in -nv_near..=nv_near {
                    if n_u == 0 && n_v == 0 {
                        continue;
                    }
                    rho_min = rho_min.min(norm3(replica(n_u, n_v)));
                }
            }
            let vacuum = rho_min - 2.0 * radius;
            if vacuum <= 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "chain (pbc {periodicity}): the chain has transverse radius {radius:.3} bohr \
                     but its nearest periodic replica is only {rho_min:.3} bohr away — the copies \
                     overlap; there is no vacuum to converge"
                )));
            }
            let along = dot(cell_dipole, a_hat);
            let transverse_dipole = [
                cell_dipole[0] - along * a_hat[0],
                cell_dipole[1] - along * a_hat[1],
                cell_dipole[2] - along * a_hat[2],
            ];
            let m_perp = norm3(transverse_dipole);
            let depolarization_energy = 2.0 * std::f64::consts::PI * m_perp * m_perp / volume;

            // Exponential part: (2/a) Σ_{n≠0} Σ_{m≥1} Q_eff(κ_m)² K0bound(G_m d_n),
            // G_m = 2πm/a, d_n = ρ_n − 2Δ, κ_m = G_m + 1/d_n, K0(x) ≤ √(π/2x) e^{−x}.
            let g1 = 2.0 * std::f64::consts::PI / a;
            let r_exp = 2.0 * radius + EXPONENT_HORIZON / g1;
            let (nu_exp, nv_exp) = (
                (r_exp / h_u).floor() as i64 + 1,
                (r_exp / h_v).floor() as i64 + 1,
            );
            let mut bound_exp = 0.0;
            for n_u in -nu_exp..=nu_exp {
                for n_v in -nv_exp..=nv_exp {
                    if n_u == 0 && n_v == 0 {
                        continue;
                    }
                    let rho_n = norm3(replica(n_u, n_v));
                    if rho_n > r_exp {
                        continue;
                    }
                    let d = rho_n - 2.0 * radius;
                    let mut m = 1;
                    loop {
                        let g = g1 * m as f64;
                        let x = g * d;
                        if x > EXPONENT_HORIZON {
                            break;
                        }
                        let qe = q_eff(g + 1.0 / d);
                        bound_exp += (2.0 / a)
                            * qe
                            * qe
                            * (std::f64::consts::PI / (2.0 * x)).sqrt()
                            * (-x).exp();
                        m += 1;
                    }
                }
            }
            // Differentiate the log series before taking the absolute
            // bounds. With x = 2Δ/ρ, terms with k ≥ 4 have bounds
            // x⁴/[4(1−x)], x³/[ρ(1−x)] and x²(3−2x)/[ρ²(1−x)²]
            // for zero, one and two derivatives, respectively.
            let two_delta = 2.0 * radius;
            let charge_weight = charge_norm.powi(2) * two_delta.powi(4) / 4.0;
            let mixed_weight = 2.0 * charge_dipole * charge_norm * dipole_norm * two_delta.powi(3);
            // The complex transverse Hessian contracts a quadrupole with
            // a rank-one tensor of Frobenius norm 2. Both legs carry a/3.
            let second_weight = second_derivative
                * (dipole_norm.powi(2) + (4.0 / 3.0) * charge_norm * quadrupole_norm)
                * two_delta.powi(2);
            let rho_scaled_bound = |rho: f64| {
                let ratio = two_delta / rho;
                let remaining = 1.0 - ratio;
                (charge_weight + mixed_weight) / remaining
                    + second_weight * (3.0 - 2.0 * ratio) / remaining.powi(2)
            };
            let mut bound_alg = 0.0;
            if radius > 0.0 {
                let r_log = two_delta + 64.0 * norm3(w_u).max(norm3(w_v));
                let (nu_log, nv_log) = (
                    (r_log / h_u).floor() as i64 + 1,
                    (r_log / h_v).floor() as i64 + 1,
                );
                for n_u in -nu_log..=nu_log {
                    for n_v in -nv_log..=nv_log {
                        if n_u == 0 && n_v == 0 {
                            continue;
                        }
                        let rho_n = norm3(replica(n_u, n_v));
                        if rho_n <= r_log {
                            bound_alg += rho_scaled_bound(rho_n) / rho_n.powi(4);
                        }
                    }
                }
                // Integrate over the centered lattice cells of all omitted
                // replicas. For a point x in a cell, ρ ≥ |x| − offset
                // and |x| ≥ r_log − offset. Divide by the cell area.
                let offset = 0.5 * (norm3(w_u) + norm3(w_v));
                let inner = r_log - 2.0 * offset;
                let tail = std::f64::consts::PI / (area_perp * inner.powi(2))
                    * (1.0 + 2.0 * offset / (3.0 * inner));
                bound_alg += rho_scaled_bound(r_log) * tail;
                bound_alg /= a;
            }
            Ok(StackElectrostatics {
                periodicity,
                cell_dipole,
                transverse_dipole,
                depolarization_energy,
                vacuum_potential_step: 0.0,
                replica_bound_exponential: bound_exp,
                replica_bound_algebraic: bound_alg,
                vacuum_thickness: vacuum,
                leading_decay_rate: g1,
                charge_norm,
                dipole_norm,
                quadrupole_norm,
                volume,
            })
        }
        _ => unreachable!("Periodicity::new admits dimensions 1..=3 and 3 was excluded above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab_cell(l: f64, height: f64) -> Lattice {
        Lattice::with_periodicity(
            [[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, height]],
            Periodicity::new([true, true, false]).unwrap(),
        )
        .unwrap()
    }

    fn chain_cell(a: f64, l: f64) -> Lattice {
        Lattice::with_periodicity(
            [[a, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]],
            Periodicity::new([true, false, false]).unwrap(),
        )
        .unwrap()
    }

    /// A ±q pair in the plane (no normal dipole): the bound must be positive,
    /// decrease geometrically with the vacuum at the leading in-plane rate
    /// `2π/l`, and the depolarization term must vanish.
    #[test]
    fn slab_bound_decays_at_the_leading_in_plane_rate() {
        let l = 10.0;
        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let charges = [0.5, -0.5];
        let mut previous: Option<(f64, f64)> = None;
        for height in [16.0, 20.0, 24.0, 28.0] {
            let est = stack_electrostatics(
                &slab_cell(l, height),
                &positions,
                &charges,
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(est.depolarization_energy, 0.0);
            assert_eq!(est.replica_bound_algebraic, 0.0);
            assert!(est.replica_bound_exponential > 0.0);
            assert!((est.vacuum_thickness - height).abs() < 1e-12);
            assert!((est.leading_decay_rate - 2.0 * std::f64::consts::PI / l).abs() < 1e-12);
            if let Some((h0, b0)) = previous {
                let ratio = est.replica_bound_exponential / b0;
                let expected = (-(2.0 * std::f64::consts::PI / l) * (height - h0)).exp();
                // The lowest |G| shell dominates; the ratio sits within a few
                // percent of its pure exponential.
                assert!(
                    (ratio / expected - 1.0).abs() < 0.05,
                    "height {h0}->{height}: ratio {ratio:e} vs leading {expected:e}"
                );
            }
            previous = Some((height, est.replica_bound_exponential));
        }
    }

    /// The Yeh–Berkowitz form: a charge pair separated along the normal gives
    /// exactly 2π M_z²/V and a potential step 4π M_z/A; both the pair and the
    /// one in the plane pass at a thick vacuum. Across a chain the same pair is
    /// refused.
    #[test]
    fn a_polar_slab_passes_with_its_term_and_a_polar_chain_does_not() {
        let l = 10.0;
        let height = 40.0;
        let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let charges = [0.3, -0.3];
        let est = stack_electrostatics(
            &slab_cell(l, height),
            &positions,
            &charges,
            None,
            None,
            None,
        )
        .unwrap();
        // M_z = Σ q_i z_i = 0.3·0 + (−0.3)·1.
        let m_z = -0.3;
        let expected = 2.0 * std::f64::consts::PI * m_z * m_z / (l * l * height);
        assert!((est.depolarization_energy - expected).abs() < 1e-15);
        let step = 4.0 * std::f64::consts::PI * m_z / (l * l);
        assert!((est.vacuum_potential_step - step).abs() < 1e-15);
        est.gate(DEFAULT_STACK_TOLERANCE)
            .expect("polar slab at 40 bohr passes");
        // Atomic dipoles count with the amplitudes and scales of the kernel in
        // the energy, and as they are in the step.
        let dipoles = [[0.0, 0.0, 0.2], [0.1, 0.0, -0.5]];
        let multipoles = AesAtomicMultipoles {
            charges: charges.to_vec(),
            dipoles: dipoles.to_vec(),
            quadrupoles: vec![[[0.0; 3]; 3]; 2],
            damping: crate::formula::multipole::MultipoleDamping {
                amplitude: [0.7, 0.4, 0.0, 0.0],
                beta: [1.0; 4],
            },
            radii: vec![1.0; 2],
            pair_radii: None,
            dipole_kernel_scale: Some(vec![1.5, 0.8]),
        };
        let est = stack_electrostatics_for_state(
            &slab_cell(l, height),
            &positions,
            &charges,
            Some(&multipoles),
        )
        .unwrap();
        let m_mu = 1.5 * 0.2 - 0.8 * 0.5;
        let expected = 2.0 * std::f64::consts::PI / (l * l * height)
            * (m_z * m_z + 2.0 * 0.7 * m_z * m_mu + 0.4 * m_mu * m_mu);
        assert!((est.depolarization_energy - expected).abs() < 1e-15);
        let step = 4.0 * std::f64::consts::PI * (m_z + 0.2 - 0.5) / (l * l);
        assert!((est.vacuum_potential_step - step).abs() < 1e-15);

        let across = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let est =
            stack_electrostatics(&chain_cell(l, height), &across, &charges, None, None, None)
                .unwrap();
        assert_eq!(est.vacuum_potential_step, 0.0);
        match est.gate(DEFAULT_STACK_TOLERANCE) {
            Err(GxtbError::NotImplemented { stage, feature }) => {
                assert!(
                    stage.starts_with("the Ewald structure-factor route"),
                    "{stage}"
                );
                assert!(feature.contains("POLAR chain"), "{feature}");
            }
            other => panic!("expected NotImplemented, got {other:?}"),
        }
        let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let est =
            stack_electrostatics(&slab_cell(l, height), &flat, &charges, None, None, None).unwrap();
        est.gate(DEFAULT_STACK_TOLERANCE)
            .expect("non-polar slab at 40 bohr passes");
    }

    #[test]
    fn thin_vacuum_is_refused_as_invalid_input_with_a_suggestion() {
        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let charges = [0.5, -0.5];
        let est = stack_electrostatics(
            &slab_cell(10.0, 6.0),
            &positions,
            &charges,
            None,
            None,
            None,
        )
        .unwrap();
        match est.gate(DEFAULT_STACK_TOLERANCE) {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(message.contains("too thin"), "{message}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        assert!(est.suggested_vacuum(DEFAULT_STACK_TOLERANCE) > est.vacuum_thickness);
        // Overlapping copies are refused at construction.
        let tall = [[0.0, 0.0, 0.0], [0.0, 0.0, 7.0]];
        assert!(
            stack_electrostatics(&slab_cell(10.0, 6.0), &tall, &charges, None, None, None).is_err()
        );
    }

    /// Chain: a transverse quadrupole (±q off-axis, zero transverse dipole)
    /// leaves only the exponential and the 1/L⁴ algebraic terms; the
    /// algebraic bound must scale as L⁻⁴ between well-separated vacua.
    #[test]
    fn chain_algebraic_bound_scales_as_inverse_fourth_power() {
        let a = 8.0;
        // Four charges: +q at y = ±1 (x = 0), −q at z = ±1 (x = a/2). The
        // transverse dipole Σ q ρ⃗ vanishes by construction while the 2D
        // quadrupole S₂ = Σ q (y + iz)² = 2 survives, so the algebraic
        // (k ≥ 4) log-part remainder is the only slow term.
        let positions = [
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [4.0, 0.0, 1.0],
            [4.0, 0.0, -1.0],
        ];
        let charges = [0.5, 0.5, -0.5, -0.5];
        let mut previous: Option<(f64, f64)> = None;
        for l in [40.0, 80.0] {
            let est =
                stack_electrostatics(&chain_cell(a, l), &positions, &charges, None, None, None)
                    .unwrap();
            assert!(
                est.depolarization_energy.abs() < 1e-30,
                "{}",
                est.depolarization_energy
            );
            assert!(est.replica_bound_algebraic > 0.0);
            assert!((est.vacuum_thickness - (l - 2.0)).abs() < 1e-12);
            if let Some((l0, b0)) = previous {
                let ratio = est.replica_bound_algebraic / b0;
                let expected = (l0 / l).powi(4);
                assert!(
                    (ratio / expected - 1.0).abs() < 0.15,
                    "L {l0}->{l}: algebraic ratio {ratio:e} vs L^-4 {expected:e}"
                );
            }
            previous = Some((l, est.replica_bound_algebraic));
        }
    }

    #[test]
    fn intrinsic_dipole_quadrupoles_are_bounded_at_the_correct_vacuum_order() {
        let a = 5.0;
        let positions = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let charges = [0.0; 2];
        let dipoles = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let amplitude = 0.169_131_061_4;
        let multipoles = AesAtomicMultipoles {
            charges: charges.to_vec(),
            dipoles: dipoles.to_vec(),
            quadrupoles: vec![[[0.0; 3]; 3]; 2],
            damping: crate::formula::multipole::MultipoleDamping {
                amplitude: [0.0, amplitude, 0.0, 0.0],
                beta: [1.0; 4],
            },
            radii: vec![1.0; 2],
            pair_radii: None,
            dipole_kernel_scale: None,
        };
        let mut previous: Option<(f64, f64)> = None;
        for vacuum in [30.0, 60.0] {
            let cell = chain_cell(a, vacuum);
            let estimate = stack_electrostatics_for_state(
                &cell,
                &positions,
                &charges,
                Some(&multipoles),
            )
            .unwrap();
            assert_eq!(estimate.depolarization_energy, 0.0);
            // The zero Fourier mode is −2 log(ρ)/a. Contract its exact yy
            // Hessian at the four pair separations, then sum over replicas.
            let hessian = |y: f64, z: f64| {
                let r2 = y * y + z * z;
                (2.0 / a) * (y * y - z * z) / r2.powi(2)
            };
            let shells = 160;
            let mut lattice_sum = 0.0;
            for i in -shells..=shells {
                for j in -shells..=shells {
                    if i == 0 && j == 0 {
                        continue;
                    }
                    let y = f64::from(i) * vacuum;
                    let z = f64::from(j) * vacuum;
                    lattice_sum += -0.5 * amplitude
                        * (2.0 * hessian(y, z) - hessian(y - 2.0, z) - hessian(y + 2.0, z));
                }
            }
            // Bound the omitted log shells by the second central-difference
            // error estimate and eight times the shell index for its size.
            let n = f64::from(shells);
            let log_tail = 96.0 * amplitude / (a * (vacuum - 2.0 / (n + 1.0)).powi(4) * n * n);
            // Bound the other Fourier modes independently. For x ≥ 35,
            // the integral K0(x) = ∫ exp(−x cosh(t)) dt gives a bound
            // of 6 g² exp(−gρ) on the yy Hessian of K0(gρ).
            let g1 = 2.0 * std::f64::consts::PI / a;
            assert!(g1 * (vacuum - 2.0) >= 35.0);
            let mode_ratio = (-g1 * (vacuum - 2.0)).exp();
            let shell_ratio = (-g1 * vacuum).exp();
            let mode_tail = (48.0 * amplitude / a) * g1.powi(2)
                * mode_ratio * (1.0 + mode_ratio) / (1.0 - mode_ratio).powi(3)
                * 8.0 / (1.0 - shell_ratio).powi(2);
            assert!(estimate.replica_bound_algebraic >= lattice_sum.abs() + log_tail);
            assert!(log_tail / lattice_sum.abs() < 6.0e-5 && mode_tail < 5.0e-14);
            if let Some((old_sum, old_bound)) = previous {
                estimate.gate(DEFAULT_STACK_TOLERANCE).unwrap();
                assert!((16.0 * lattice_sum / old_sum - 1.0).abs() < 0.01);
                assert!((16.0 * estimate.replica_bound_algebraic / old_bound - 1.0).abs() < 0.06);
            } else {
                assert!(lattice_sum.abs() - log_tail - mode_tail > DEFAULT_STACK_TOLERANCE);
                assert!(matches!(estimate.gate(DEFAULT_STACK_TOLERANCE), Err(GxtbError::InvalidInput(_))));
            }
            previous = Some((lattice_sum, estimate.replica_bound_algebraic));
            eprintln!(
                "dipole chain vacuum {vacuum} bohr: replica {lattice_sum:.12e}, log and Fourier errors {log_tail:.3e}/{mode_tail:.3e}, bound {:.12e} Eh",
                estimate.replica_interaction_bound()
            );
        }
    }

    #[test]
    fn charged_and_bulk_guards() {
        let slab = slab_cell(10.0, 20.0);
        assert!(charged_cell_gate(&slab, 1).is_err());
        assert!(charged_cell_gate(&slab, 0).is_ok());
        let bulk = Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
        assert!(charged_cell_gate(&bulk, 1).is_ok());
        assert!(require_bulk(&bulk, "cell relaxation").is_ok());
        match require_bulk(&slab, "cell relaxation") {
            Err(GxtbError::NotImplemented { stage, .. }) => {
                assert!(stage.starts_with("strain response"))
            }
            other => panic!("expected NotImplemented, got {other:?}"),
        }
        assert!(stack_electrostatics(&bulk, &[[0.0; 3]], &[0.0], None, None, None).is_err());
    }
}
