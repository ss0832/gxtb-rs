// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ALPB implicit solvation (an earlier track).
//!
//! The analytical linearized Poisson–Boltzmann model of Ehlert, Stahn, Spicher
//! and Grimme, *J. Chem. Theory Comput.* **2021**, 17, 4250, as implemented in
//! xtb (GPL-3.0-or-later). Three contributions:
//!
//! 1. an electrostatic Born-type term over atomic charges with the ALPB
//!    operator `1/f_ij + α β / A_det`,
//! 2. a cavity-dispersion-solvent-structure (CDS) term proportional to each
//!    atom's solvent-accessible surface area,
//! 3. a hydrogen-bonding term on the same surface areas,
//!
//! plus a constant shift. Only the first depends on the density, so only the
//! first enters the Fock matrix; the other two are geometry-only and contribute
//! to the energy and gradient alone.
//!
//! # Status
//!
//! `[experimental]` with g-xTB. The functional form is the published one, but
//! the parameters were fitted for GFN2 Mulliken charges and g-xTB's charges are
//! different. Absolute solvation free energies should be read as indicative
//! until a refit; the `param_fit` machinery is the route to that.
//!
//! Molecular only — the Born radii and the SASA are cluster constructions, and
//! a periodic input is refused with a typed error rather than silently treated
//! as a molecule.
//!
//! # Solvent model × nuclear derivative order: what is reachable
//!
//! MEASURED, not asserted — `tests/solvation_reachability.rs` walks the whole
//! matrix and prints one line per cell; the table below is transcribed from
//! its output (HF for the closed shell, OH· for the open shell,
//! water as the solvent, grid 110). Four models — the two implicit cores
//! ([`SolvationMethod::Alpb`], [`SolvationMethod::Cpcm`]) and the two CPCM-X
//! modes ([`cpcmx::CpcmxMode`]) — against the first four nuclear derivatives.
//! The CLI / Python / ASE spellings are `--alpb SOLVENT`, `--cpcmx SOLVENT
//! --cpcmx-mode electrostatic`, `… --cpcmx-mode post-scf` and `…
//! --cpcmx-mode scf` (`electrostatic` IS the plain CPCM core: the CPCM-X
//! request with its restoring half switched off).
//!
//! ```text
//!   model                    shell   1st   2nd   3rd   4th
//!   -----------------------------------------------------------------
//!   ALPB                     closed   Y     Y     Y     Y
//!   ALPB                     open     Y     Y     Y     Y
//!   CPCM-X / electrostatic   closed   Y     Y     Y     Y
//!   CPCM-X / electrostatic   open     Y     Y     Y     Y
//!   CPCM-X / post-scf        closed   Y     Y     Y     Y
//!   CPCM-X / post-scf        open     Y     Y     .     .
//!   CPCM-X / scf             closed   Y     Y     Y     Y
//!   CPCM-X / scf             open     Y     Y     .     .
//! ```
//!
//! `Y` = a number on all three surfaces; `.` = a typed
//! [`GxtbError::NotImplemented`](crate::error::GxtbError::NotImplemented)
//! naming `arbitrary-order response (design §4b: open shell = per-spin Jet densities, after
//! the periodic open-shell response)` — the open-shell Taylor-mode response the CPCM-X `_along` routes need
//! on every Taylor coefficient. There is no silent zero and no vacuum number
//! in the table: every `.` refuses by name, and
//! `tests/solvation_reachability.rs` reaches both of them and asserts the
//! stage string.
//!
//! What carries the `Y` cells at orders 3 and 4:
//!
//! * ALPB and the CPCM core go through the ordinary `2n+1` / `2n+2` engines
//!   ([`crate::response::cubic_force`], [`crate::response::quartic_force`]),
//!   because `quadratic_jet` makes the solvent operator a JOINT
//!   geometry/density Jet — the frozen functional carries it as its
//!   `solvation.alpb` sector at every order, closed shell and open shell
//!   alike;
//! * both CPCM-X modes dispatch to `cpcmx_post::mixed_nuclear_derivatives`,
//!   the analytic Taylor polarization of the restoring free energy, because
//!   the restoring term is NOT quadratic in the charges and the polynomial
//!   kernel would silently omit its third and fourth density derivatives
//!   (`quadratic_jet::require_polynomial_kernel` refuses that route by
//!   name).
//!
//! Orders 1 and 2 are analytic for every row: the ALPB `F_R` chain since
//! the generic solvation value paths and the CPCM / CPCM-X ones since the Jet-valued CPCM-X charges follow-up, so no
//! solvated gradient or Hessian contains a finite-difference row.
//!
//! One measurement that is NOT a gap and is recorded so it is not mistaken
//! for one: on OH· the CPCM-X/post-scf second derivative refused with the
//! response solver's own INDEFINITE-CURVATURE error (`λ_min ≤ −3.2e-7 Eh`,
//! the β 2→3 rotation) — the reference state of that particular radical in
//! that mode is not a minimum. That is a statement about the state, not about
//! the model × order cell, and the same cell answers on a stable open shell.
//!
//! # CPCM-X parameter provenance, restated wherever a number is reported
//!
//! No constant consumed by the CPCM-X half was fitted to g-xTB. The COSMO-RS
//! constants, the solvent σ-surfaces and the SMD surface tensions are
//! CPCM-X's own sets, transferred as they ship (`gtb`, the default: a
//! TURBOMOLE-COSMO fit on a P-gTB density; `xtb`: the GFN2-xTB fit). This is
//! repeated on every surface that reports one of those numbers, at every
//! order — see [`cpcmx`], `docs/solvation.md` and `docs/development.md` §5.

pub mod born;
pub mod cosmors;
mod elements;
pub mod cpcm;
pub mod cpcmx;
pub(crate) mod cpcmx_post;
pub mod gb;
pub mod lebedev;
pub mod model;
pub mod parameters;
pub(crate) mod quadratic_jet;
pub mod restoring_charge;
pub mod sasa;
pub mod sigma_profile;
pub mod smd;
mod smd_complete;

use std::path::Path;
use std::sync::Arc;

use crate::error::Result;

/// A resolved solvation request: the runtime model plus the surface grid.
///
/// The model is behind an `Arc` because [`crate::integrals::GeneratedScfOptions`]
/// is cloned on every displaced geometry of a finite-difference sweep, and the
/// model is ~400 element-indexed floats that never change during a run.
///
/// `PartialEq` compares the resolved LABEL and grid, not the ~400 parameter
/// floats: two requests naming the same solvent are the same request, and the
/// options struct needs the comparison for its own derive.
#[derive(Clone, Debug)]
pub struct SolvationRequest {
    /// Full conductor + COSMO-RS + CDS model; absent for ALPB and plain CPCM.
    pub cpcmx: Option<Arc<cpcmx::CpcmxOptions>>,
    /// Which model this request runs. ALPB unless the CPCM constructors were
    /// used; part of `PartialEq`, because a water/ALPB request and a
    /// water/CPCM request are different calculations with the same label.
    pub method: SolvationMethod,
    pub model: Arc<AlpbModel>,
    pub grid_size: usize,
    /// What requested, kept for the run report.
    pub label: String,
}

impl SolvationRequest {
    /// Resolve a named solvent against the shipped parameter set.
    ///
    /// `parameter_directory` is the same directory the main parameters come
    /// from; the solvent files live in its `solvation/` subdirectory, which the
    /// main (non-recursive) loader deliberately does not read.
    pub fn from_solvent_name(parameter_directory: impl Into<crate::parameters::ParameterSource>, name: &str) -> Result<Self> {
        let directory = parameter_directory.into().solvation();
        let filename = parameters::solvent_filename(name)?;
        let file = directory.join(&filename);
        let raw = RawAlpbParameters::from_store(&file.load()?, &filename)?;
        let radii = VdwRadii::from_directory(&directory)?;
        Ok(Self {
            cpcmx: None,
            method: SolvationMethod::Alpb,
            model: Arc::new(raw.to_model(&radii, name)?),
            grid_size: DEFAULT_SASA_GRID,
            label: name.to_string(),
        })
    }

    /// Resolve a custom parameter file (`--alpb-params PATH`). The van-der-Waals
    /// radii still come from the shipped table: they are a property of the
    /// elements, not of the solvent.
    pub fn from_parameter_file(
        parameter_directory: impl Into<crate::parameters::ParameterSource>,
        path: impl AsRef<Path>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let directory = parameter_directory.into().solvation();
        let raw = RawAlpbParameters::from_tsv(path)?;
        let radii = VdwRadii::from_directory(&directory)?;
        let label = path.display().to_string();
        Ok(Self {
            cpcmx: None,
            method: SolvationMethod::Alpb,
            model: Arc::new(raw.to_model(&radii, &label)?),
            grid_size: DEFAULT_SASA_GRID,
            label,
        })
    }
}

pub use gb::{AlpbState, DEFAULT_SASA_GRID, build_state, gradient};
pub use model::{AlpbModel, shape_descriptor};
pub use parameters::{
    ALPB_MAX_ELEMENT, BUILTIN_SOLVENTS, RawAlpbParameters, VdwRadii, resolve_solvent_path,
};

impl PartialEq for SolvationRequest {
    /// Two requests are equal when they name the same solvent at the same grid.
    ///
    /// Comparing the resolved model float-by-float would be both slower and
    /// WRONG in the direction that matters: two `Arc`s of an identically-loaded
    /// model would compare equal anyway, while the label is what a user changed
    /// when they changed solvent.
    fn eq(&self, other: &Self) -> bool {
        self.method == other.method
            && self.cpcmx == other.cpcmx
            && self.label == other.label
            && self.grid_size == other.grid_size
    }
}

/// Which implicit-solvation model a request selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolvationMethod {
    /// The analytical linearized Poisson–Boltzmann model (the default).
    Alpb,
    /// CPCM electrostatics on a smooth Gaussian cavity — the CPCM-X
    /// electrostatic core. See [`cpcm`] for what of CPCM-X this is and is not.
    Cpcm,
}

/// The geometry-only solvation data, whichever model built it.
///
/// Both variants expose the SAME quadratic contract — `energy = ½qᵀKq + const`,
/// `∂E/∂q = Kq` — which is what lets the SCF Fock coupling, the charge-response
/// force chain and the CPSCF kernel serve both models through one code path.
/// The enum exists because the states genuinely differ beyond that contract
/// (Born radii and surface areas for ALPB, cavity diagnostics for CPCM), and
/// pretending one struct fits both would leave fields that lie.
#[derive(Clone, Debug)]
pub enum SolvationState {
    Alpb(AlpbState),
    Cpcm(cpcm::CpcmState),
    /// The SELF-CONSISTENT (variational) CPCM-X state: the conductor-limit
    /// electrostatic core plus the COSMO-RS restoring free energy as a
    /// function of the charges, plus the charge-independent constants (SMD/CDS,
    /// ring, standard-state, thermostatic and shift terms).
    ///
    /// This is the one variant that BREAKS the quadratic contract above: its
    /// `energy(q)` is not `½ qᵀKq` and its `charge_potential(q)` is not linear
    /// in `q`. Every consumer that needs the response kernel goes through
    /// [`SolvationState::charge_kernel_action`] for that reason. The post-SCF
    /// mode never builds this variant — it keeps the plain `Cpcm` core in the
    /// SCF and adds the rest afterwards (`cpcmx_post`).
    Cpcmx {
        /// The conductor-limit (`ε → ∞`) electrostatic core.
        core: cpcm::CpcmState,
        /// The restoring free energy coupled to the atomic charges at this
        /// geometry.
        restoring: Arc<restoring_charge::RestoringCoupling>,
        /// Charge-independent terms at this geometry (Eh).
        constant: f64,
    },
}

impl SolvationState {
    /// `G_solv` at the given atomic charges (Eh).
    pub fn energy(&self, charges: &[f64]) -> f64 {
        match self {
            Self::Alpb(state) => state.energy(charges),
            Self::Cpcm(state) => state.energy(charges),
            Self::Cpcmx {
                core,
                restoring,
                constant,
            } => core.energy(charges) + restoring.energy(charges) + constant,
        }
    }

    /// `∂G_solv/∂q_A` (Eh/e), the atomic potential coupled into the Fock.
    pub fn charge_potential(&self, charges: &[f64]) -> Vec<f64> {
        match self {
            Self::Alpb(state) => state.charge_potential(charges),
            Self::Cpcm(state) => state.charge_potential(charges),
            Self::Cpcmx {
                core, restoring, ..
            } => {
                let mut result = core.charge_potential(charges);
                for (value, extra) in result.iter_mut().zip(restoring.charge_potential(charges)) {
                    *value += extra;
                }
                result
            }
        }
    }

    /// `Σ_B (∂²G_solv/∂q_A∂q_B) δq_B` at the reference charges — the
    /// charge-kernel action the CPSCF response equations need.
    ///
    /// For ALPB and the CPCM core the energy is a quadratic form with a
    /// geometry-only operator, so the action IS `charge_potential(δq)` and the
    /// two are the same matrix–vector product. The CPCM-X restoring term is not
    /// quadratic in the charges: its kernel depends on `q`, and substituting
    /// `δq` into its potential would evaluate `v_res(δq)` — a different
    /// function — in place of `K_res(q)·δq`. That substitution is exactly what
    /// the shared solvation kernel path used to do, which is why this entry
    /// point exists and why the response code calls it with the CONVERGED
    /// charges rather than `charge_potential`.
    #[must_use]
    pub fn charge_kernel_action(&self, charges: &[f64], delta: &[f64]) -> Vec<f64> {
        match self {
            Self::Cpcmx {
                core, restoring, ..
            } => {
                let mut result = core.charge_potential(delta);
                for (value, extra) in result
                    .iter_mut()
                    .zip(restoring.charge_kernel_apply(charges, delta))
                {
                    *value += extra;
                }
                result
            }
            Self::Alpb(_) | Self::Cpcm(_) => self.charge_potential(delta),
        }
    }
}

/// Build the geometry-only solvation state for a request.
pub fn build_solvation_state(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
) -> Result<SolvationState> {
    // design §12 (CPCM-X performance): this scope's CALL COUNT is the load-immune quantity that
    // says whether the solvation state is built once per geometry or once per
    // outer SCC iteration. Nothing in `src/solvation/` was profiled before.
    let _scope = crate::profiler::profile_scope("solvation.build_state");
    // CPCM-X routing. Self-consistent: the restoring term rides in the state
    // and therefore in the Fock matrix. Post-SCF: the state is the plain
    // conductor core (`method == Cpcm` at `ε → ∞`) and `cpcmx_post` adds the
    // non-electrostatic half after convergence.
    if request
        .cpcmx
        .as_ref()
        .is_some_and(|options| options.mode == cpcmx::CpcmxMode::SelfConsistent)
    {
        return cpcmx::build_state(request, positions, atomic_numbers);
    }
    match request.method {
        SolvationMethod::Alpb => Ok(SolvationState::Alpb(build_state(
            &request.model,
            positions,
            atomic_numbers,
            request.grid_size,
        )?)),
        SolvationMethod::Cpcm => Ok(SolvationState::Cpcm(cpcm::build_state(
            &request.model,
            positions,
            atomic_numbers,
            request.grid_size,
        )?)),
    }
}

/// The geometry gradient of `G_solv` at FIXED charges, for a request.
pub fn solvation_gradient(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
) -> Result<Vec<[f64; 3]>> {
    if request
        .cpcmx
        .as_ref()
        .is_some_and(|options| options.mode == cpcmx::CpcmxMode::SelfConsistent)
    {
        return cpcmx::fixed_gradient(request, positions, atomic_numbers, charges);
    }
    match request.method {
        SolvationMethod::Alpb => gradient(
            &request.model,
            positions,
            atomic_numbers,
            charges,
            request.grid_size,
        ),
        SolvationMethod::Cpcm => cpcm::gradient(
            &request.model,
            positions,
            atomic_numbers,
            charges,
            request.grid_size,
        ),
    }
}

impl SolvationRequest {
    /// A CPCM request for a named solvent: its dielectric constant and the
    /// shared van-der-Waals radii come from the same solvent file ALPB reads.
    pub fn cpcm_from_solvent_name(
        parameter_directory: impl Into<crate::parameters::ParameterSource>,
        name: &str,
    ) -> Result<Self> {
        let mut request = Self::from_solvent_name(parameter_directory, name)?;
        request.method = SolvationMethod::Cpcm;
        request.label = format!("cpcm/{name}");
        Ok(request)
    }

    /// A CPCM request for a bare dielectric constant (`--cpcmx eps:VALUE`).
    ///
    /// CPCM's electrostatics need only ε and the element radii, so the model
    /// is the shipped WATER parameter set with its dielectric replaced — the
    /// ALPB-specific fields it carries are simply never read on the CPCM path.
    /// This is what makes an arbitrary-ε continuum possible without inventing
    /// a parameter file for it.
    pub fn cpcm_from_dielectric(
        parameter_directory: impl Into<crate::parameters::ParameterSource>,
        dielectric: f64,
    ) -> Result<Self> {
        if !(dielectric.is_finite() && dielectric >= 1.0) {
            return Err(crate::error::GxtbError::InvalidInput(format!(
                "CPCM dielectric must be a finite value >= 1 (vacuum), got {dielectric}"
            )));
        }
        let mut request = Self::from_solvent_name(parameter_directory, "water")?;
        let mut model = (*request.model).clone();
        model.dielectric_constant = dielectric;
        request.model = std::sync::Arc::new(model);
        request.method = SolvationMethod::Cpcm;
        request.label = format!("cpcm/eps={dielectric}");
        Ok(request)
    }
}
