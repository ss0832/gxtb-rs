// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` Molecular CPCM-X: the conductor-limit electrostatic core
//! plus the non-electrostatic half — the COSMO-RS restoring free energy, the
//! SMD/CDS term, and the ring, standard-state, thermostatic and empirical-shift
//! corrections — in TWO modes.
//!
//! # The model
//!
//! CPCM-X (Stahn, Ehlert, Grimme, J. Phys. Chem. A 2023, 127, 7036;
//! `reference/cpcmx`) is a COSMO calculation at `ε = ∞`, an ideal conductor,
//! followed by a COSMO-RS-type restoring free energy that turns the conductor
//! into the real solvent. The reference's total (`cpxcalc.f90:104`) is
//!
//! ```text
//!   ΔG = ΔG_res + ΔG_cc + ΔG_is + ΔG_smd + ΔG_ss + ΔG_shift
//! ```
//!
//! where `ΔG_res + ΔG_cc` is the restoring free energy of
//! [`crate::solvation::cosmors`] (chemical potential, ring correction and the
//! σ-averaging correction), `ΔG_is` is the ideal-screening energy — the
//! conductor SCF energy minus the gas-phase one, plus the thermostatic leg
//! `−η R T` — `ΔG_smd` is the SMD/CDS term, `ΔG_ss` the 1 bar → 1 mol/L
//! standard-state correction and `ΔG_shift` an empirical constant. In this
//! crate the conductor SCF energy is the SCF energy itself (the solvation
//! request replaces the dielectric by [`CONDUCTOR_LIMIT_DIELECTRIC`]), so a
//! solvation free energy is the difference between a solvated and a gas-phase
//! run, exactly as in the reference driver; everything else is added here.
//!
//! # Two modes, stated because they are DIFFERENT METHODS
//!
//! * [`CpcmxMode::PostScf`] is the reference: the SCF sees the conductor
//!   electrostatics alone, and the non-electrostatic half is evaluated on the
//!   converged charges afterwards. The density is then NOT stationary with
//!   respect to that half, so its geometry derivatives carry the charge
//!   response — `dq/dR` in the gradient, `d²q/dR²` in the Hessian — which
//!   `cpcmx_post` supplies from the first- and
//!   second-order coupled-perturbed equations. Faithful, and expensive.
//! * [`CpcmxMode::SelfConsistent`] is a VARIATIONAL variant of CPCM-X that the
//!   reference does not have: the restoring free energy enters the SCF through
//!   its charge derivative `∂G_res/∂q` ([`crate::solvation::restoring_charge`]),
//!   so the density relaxes in its presence, the total energy is stationary
//!   with respect to the density, and the geometry derivatives come from the
//!   fixed-charge chain plus the same charge-response machinery every other
//!   Fock-level term uses — with the charge KERNEL `∂²G_res/∂q²` supplied to
//!   the response equations, because the term is not quadratic in the charges.
//!   The charges, the electrostatic energy and the restoring energy all move
//!   relative to the post-SCF numbers; the two modes ship side by side so the
//!   size of that move can be measured rather than assumed.
//!
//! The SMD/CDS, ring, standard-state, thermostatic and shift terms do not
//! depend on the charges and are the same in both modes.
//!
//! # Parameter provenance — provisional, and stated everywhere
//!
//! No constant consumed here was fitted to g-xTB. The COSMO-RS constants, the
//! solvent σ-surfaces and the SMD surface tensions are CPCM-X's own sets,
//! transferred as they ship (`gtb`, the default: a TURBOMOLE-COSMO fit on a
//! P-gTB density; `xtb`: the GFN2-xTB fit). See `docs/solvation.md` and
//! `docs/development.md` §5 for the file-by-file record. The runtime banner
//! repeats this on every run.

use std::sync::Arc;

use super::cosmors::{
    self, GAS_CONSTANT_J, HARTREE_TO_KCAL, JOULE_TO_KCAL, ParameterProvenance, RestoringInputs,
};
use super::sigma_profile::{BOHR_TO_ANGSTROM, Segment};
use super::{SolvationMethod, SolvationRequest, SolvationState};
use crate::jet::Jet;
use crate::{GxtbError, Result};

/// The dielectric constant the electrostatic core is screened with: CPCM-X is
/// a COSMO calculation at the conductor limit, `f(ε) = (ε − 1)/(ε + ½) → 1`.
/// `1e30` puts `f` at `1.0` exactly in double precision.
pub const CONDUCTOR_LIMIT_DIELECTRIC: f64 = 1.0e30;

/// The Lebedev grid the SMD/CDS surface areas are integrated on: numsa's
/// `grid_size(8)` (`reference/numsa/src/numsa/lebedev.f90:34`), which CPCM-X
/// hard-codes in `smd.f90` (`new_surface_integrator(..., grid_size(8))`). It
/// is deliberately NOT the cavity grid of the solvation request: the two
/// surfaces are different objects in the reference.
pub const SMD_LEBEDEV_GRID: usize = 110;

/// How the non-electrostatic half of CPCM-X enters the calculation. See the
/// module documentation for why the two are different methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpcmxMode {
    /// The restoring free energy participates in the SCF (variational
    /// variant).
    SelfConsistent,
    /// The reference method: the conductor SCF, corrected afterwards with the
    /// electronic charge response in the derivatives.
    PostScf,
}

impl CpcmxMode {
    /// The tag used in labels and on the command line.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::SelfConsistent => "scf",
            Self::PostScf => "post-scf",
        }
    }
}

/// Everything a CPCM-X request carries beyond the electrostatic core.
#[derive(Clone, Debug)]
pub struct CpcmxOptions {
    pub mode: CpcmxMode,
    /// Canonical solvent name from the CPCM-X catalogue.
    pub solvent: String,
    /// Temperature (K) the solvent segment potential was converged at.
    pub temperature: f64,
    pub provenance: ParameterProvenance,
    directory: crate::parameters::ParameterSource,
    /// The solvent side of the restoring term — loaded once, shared by every
    /// geometry state built from this request.
    pub(crate) inputs: Arc<RestoringInputs>,
    smd: super::smd_complete::SmdModel,
    /// `ΔG_ss − η R T + ΔG_shift` (Eh): the geometry- and charge-independent
    /// constants of the model at this temperature.
    state_shift: f64,
    /// Factor `s` of the energy `E_conductor + s ΔG`, one for the model
    /// itself. The post-SCF energy is `d/ds` of the variational energy at
    /// `s = 0` plus the conductor energy (`super::restoring_strength`).
    pub(super) strength: f64,
}

impl PartialEq for CpcmxOptions {
    /// Two option sets are equal when they would load the same inputs.
    fn eq(&self, other: &Self) -> bool {
        self.mode == other.mode
            && self.solvent == other.solvent
            && self.temperature == other.temperature
            && self.provenance == other.provenance
            && self.directory == other.directory
            && self.strength == other.strength
    }
}

impl SolvationRequest {
    /// The shared CLI / Python / ASE selector: `the design notes` is a solvent name or
    /// `eps:VALUE`, `mode` is `scf` (default), `post-scf` or `electrostatic`.
    ///
    /// A bare dielectric constant selects the plain CPCM core — there is no
    /// solvent to restore towards — and is refused with any mode other than
    /// `electrostatic`.
    pub fn cpcmx_from_spec(
        directory: impl Into<crate::parameters::ParameterSource>,
        spec: &str,
        mode: Option<&str>,
    ) -> Result<Self> {
        if let Some(value) = spec.strip_prefix("eps:") {
            if mode.is_some_and(|mode| mode != "electrostatic") {
                return Err(GxtbError::InvalidInput(
                    "CPCM-X restoration needs a named solvent; eps:VALUE selects the \
                     electrostatic core only"
                        .to_string(),
                ));
            }
            let dielectric: f64 = value
                .parse()
                .map_err(|_| GxtbError::InvalidInput(format!("invalid CPCM dielectric {value}")))?;
            return Self::cpcm_from_dielectric(directory, dielectric);
        }
        let mode = match mode.unwrap_or("scf") {
            "scf" | "self-consistent" => CpcmxMode::SelfConsistent,
            "post-scf" | "postscf" => CpcmxMode::PostScf,
            "electrostatic" => return Self::cpcm_from_solvent_name(directory, spec),
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "unknown CPCM-X mode {other}; use scf, post-scf, or electrostatic"
                )));
            }
        };
        Self::cpcmx_from_solvent_name(directory, spec, mode)
    }

    /// A full CPCM-X request for a named solvent with the default constants
    /// (`gtb`) at the default temperature.
    pub fn cpcmx_from_solvent_name(
        directory: impl Into<crate::parameters::ParameterSource>,
        solvent: &str,
        mode: CpcmxMode,
    ) -> Result<Self> {
        Self::cpcmx_with_options(
            directory,
            solvent,
            mode,
            ParameterProvenance::Gtb,
            cosmors::DEFAULT_TEMPERATURE,
        )
    }

    /// A full CPCM-X request: resolve the solvent, load the fitted constants,
    /// converge the solvent segment potential, load the SMD tensions, and
    /// evaluate the charge- and geometry-independent constants.
    ///
    /// The electrostatic core is the shared CPCM machinery at
    /// [`CONDUCTOR_LIMIT_DIELECTRIC`]; the element radii come from the same
    /// solvent files ALPB reads.
    pub fn cpcmx_with_options(
        directory: impl Into<crate::parameters::ParameterSource>,
        solvent: &str,
        mode: CpcmxMode,
        provenance: ParameterProvenance,
        temperature: f64,
    ) -> Result<Self> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "CPCM-X requires a finite positive solvent temperature".to_string(),
            ));
        }
        let directory = directory.into();
        let data = directory.solvation().join("cosmors");
        let catalogue = cosmors::SolventCatalogue::load(&data)?;
        let (name, density, mass) = catalogue.resolve(solvent)?;
        let inputs = Arc::new(RestoringInputs::load(&data, name, provenance, temperature)?);
        if !inputs.convergence.converged {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the solvent segment potential of {name} did not converge ({} cycles, \
                 residual {:e} against {:e})",
                inputs.convergence.cycles,
                inputs.convergence.residual,
                inputs.convergence.tolerance
            )));
        }
        let smd = super::smd_complete::SmdModel::load(&data, provenance, name)?;

        // The three constants of the reference total that depend on neither
        // the geometry nor the charges (`cpxcalc.f90:104,209`): the
        // standard-state correction, the thermostatic leg of the
        // ideal-screening energy, and the empirical shift. The constants are
        // the transcribed ones (`GAS_CONSTANT_J`, `JOULE_TO_KCAL`), the same
        // the report path uses.
        let parameters = &inputs.parameters;
        let thermostatic =
            -parameters.eta * GAS_CONSTANT_J * JOULE_TO_KCAL * temperature / HARTREE_TO_KCAL;
        let shift = parameters.shift / HARTREE_TO_KCAL;
        let state_shift =
            cosmors::state_correction(density, mass, temperature) + thermostatic + shift;

        let mut request = Self::cpcm_from_dielectric(directory, CONDUCTOR_LIMIT_DIELECTRIC)?;
        request.method = SolvationMethod::Cpcm;
        request.label = format!("cpcmx/{name}/{}", mode.tag());
        request.cpcmx = Some(Arc::new(CpcmxOptions {
            mode,
            solvent: name.to_string(),
            temperature,
            provenance,
            directory: data,
            inputs,
            smd,
            state_shift,
            strength: 1.0,
        }));
        Ok(request)
    }
}

fn options(request: &SolvationRequest) -> Result<&CpcmxOptions> {
    request.cpcmx.as_deref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the solvation request carries no CPCM-X options (it is ALPB or plain CPCM)"
                .to_string(),
        )
    })
}

pub(crate) fn require_regular_nuclear_geometry(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    numbers: &[u8],
) -> Result<()> {
    options(request)?.smd.require_regular_nuclear_geometry(positions, numbers)
}

/// The charge-independent terms at a geometry (Eh): the constants of the
/// request plus the ring correction `ω N_ear`.
///
/// The ring count is a discrete function of the geometry (bond detection at
/// `1.15 × (r_cov(i) + r_cov(j))`), exactly as in the reference; it has no
/// derivative and enters every Jet as a constant.
fn charge_independent_terms(
    options: &CpcmxOptions,
    positions_bohr: &[[f64; 3]],
    atomic_numbers: &[u8],
) -> f64 {
    let angstrom: Vec<[f64; 3]> = positions_bohr
        .iter()
        .map(|row| row.map(|value| value * BOHR_TO_ANGSTROM))
        .collect();
    let (_, rings) = cosmors::ring_atoms(&cosmors::bonds(atomic_numbers, &angstrom));
    options.state_shift + options.inputs.parameters.omega * rings as f64 / HARTREE_TO_KCAL
}

/// Build the self-consistent state: the conductor core, the restoring term as
/// a function of the charges, and the constants.
pub(crate) fn build_state(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
) -> Result<SolvationState> {
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.build_state");
    let options = options(request)?;
    // design §12 (CPCM-X performance): ONE cavity, ONE dense operator, ONE Cholesky. These two
    // outputs used to come from two separate calls with identical arguments,
    // so this state build factorized the same `n×n` matrix twice. The fused
    // core is bit-identical, not merely close
    // (`tests/cpcmx_shared_factorization.rs`).
    let (response, core) = super::cpcm::conductor_response_and_state(
        &request.model,
        positions,
        atomic_numbers,
        request.grid_size,
    )?;
    let restoring = super::restoring_charge::RestoringCoupling::new(
        &response,
        Arc::clone(&options.inputs),
        options.temperature,
    )?
    .with_strength(options.strength);
    let constant = options.strength
        * (charge_independent_terms(options, positions, atomic_numbers)
            + options
                .smd
                .energy(positions, atomic_numbers, SMD_LEBEDEV_GRID)?);
    Ok(SolvationState::Cpcmx {
        core,
        restoring: Arc::new(restoring),
        constant,
    })
}

/// The complete CPCM-X functional on JOINT coordinate/charge Jets: conductor
/// core, and — when `restoring` is set — the restoring free energy, the
/// SMD/CDS term and the constants.
///
/// One body serves every derivative below: seeding the positions gives the
/// fixed-charge chain, seeding the charges gives the charge derivatives, and
/// seeding both gives the mixed ones. The conductor core here is `½ Σ_k σ_k
/// V_k` at `f = 1`, which is `−½ qᵀBᵀA⁻¹Bq` — the same number
/// [`crate::solvation::cpcm::CpcmState::energy`] returns at the conductor
/// limit.
pub(crate) fn energy_jet<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, O, N>],
    restoring: bool,
) -> Result<Jet<D, O, N>> {
    let terms = if restoring { Terms::All } else { Terms::Conductor };
    energy_jet_cached(request, positions, atomic_numbers, charges, terms, None, None, None)
}

/// The part of [`energy_jet`] beyond the conductor, `ΔG(q; R)`.
pub(crate) fn restoring_energy_jet<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, O, N>],
) -> Result<Jet<D, O, N>> {
    let terms = Terms::Restoring;
    energy_jet_cached(request, positions, atomic_numbers, charges, terms, None, None, None)
}

/// The terms of the joint functional to evaluate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Terms {
    /// The conductor electrostatics.
    Conductor,
    /// Everything beyond the conductor.
    Restoring,
    /// The complete model.
    All,
}

/// [`energy_jet`] carrying a caller-owned
/// [`JetSurfaceValueCache`](super::cpcm::JetSurfaceValueCache) down to the
/// conductor solve (design §12 (CPCM-X performance)).
///
/// Everything else in the body is genuinely per-seed — the SMD/CDS surface,
/// the σ-averaging and the restoring free energy all read the Jet coefficients
/// above degree 0 — so this is the only argument the sharing adds.
pub(crate) fn energy_jet_cached<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, O, N>],
    terms: Terms,
    cache: Option<&mut super::cpcm::JetSurfaceValueCache>,
    geometry_cache: Option<&mut super::cpcm::JetSurfaceGeometryCache<D, O, N>>,
    averaging: Option<&SigmaAveragingBase<D, O, N>>,
) -> Result<Jet<D, O, N>> {
    let surface = super::cpcm::conductor_surface_jet_cached(
        &request.model,
        positions,
        atomic_numbers,
        charges,
        request.grid_size,
        cache,
        geometry_cache,
    )?;
    let mut energy = Jet::constant(0.0);
    if terms != Terms::Restoring {
        for (charge, potential) in surface.charges.iter().zip(&surface.potentials) {
            energy += *charge * *potential * 0.5;
        }
    }
    if terms == Terms::Conductor {
        return Ok(energy);
    }
    let options = options(request)?;
    let segments: Vec<Segment<Jet<D, O, N>>> = surface
        .owners
        .iter()
        .enumerate()
        .map(|(index, &owner)| {
            restoring_segment(
                owner,
                surface.positions[index],
                surface.areas[index],
                surface.charges[index],
            )
        })
        .collect();
    // The σ-averaging weights the base already holds (design §12 (CPCM-X performance)): a weight
    // is taken from it only when its target's position and its source's
    // position AND area are the base's Jets bit for bit, which makes the
    // weight the base's Jet bit for bit (the weight is a pure function of
    // exactly those).
    let matches = averaging.map(|base| base.matches(&segments, options.inputs.parameters.rav));
    let known = |pass: usize, target: usize, source: usize| -> Option<Jet<D, O, N>> {
        averaging?.known_weight(matches.as_ref()?, pass, target, source)
    };
    energy += {
        let _restoring = crate::profiler::profile_scope("solvation.cpcmx.jet_restoring");
        cosmors::geometry_dependent_energy_with(
            &options.inputs.parameters,
            &segments,
            &surface.potentials,
            &options.inputs.solvent,
            &options.inputs.solvent_potential,
            options.temperature,
            averaging.map(|_| &known as &dyn Fn(usize, usize, usize) -> Option<Jet<D, O, N>>),
        )?
    } * options.strength;
    energy += {
        let _smd = crate::profiler::profile_scope("solvation.cpcmx.jet_smd");
        options
            .smd
            .energy(positions, atomic_numbers, SMD_LEBEDEV_GRID)?
    } * options.strength;
    let base: Vec<[f64; 3]> = positions
        .iter()
        .map(|row| row.map(|value| value.value()))
        .collect();
    energy += Jet::constant(
        options.strength * charge_independent_terms(options, &base, atomic_numbers),
    );
    Ok(energy)
}

/// [`energy_jet_cached`] with `restoring` for SEVERAL charge seeds at ONE
/// seeded geometry — the `nat` evaluations of a [`potential_geometry`]
/// coordinate (design §12 (CPCM-X performance)).
///
/// Every seed runs the conductor solve on the shared caches in seed order,
/// and then the restoring free energy, the SMD/CDS term and the constants,
/// each by the single-seed expression. What the seeds share is the
/// σ-averaging's WEIGHTS: a weight reads only its segments' positions and
/// areas, and those are the same Jets in every seed (the geometry cache hands
/// every seed the same cavity) — checked here in every Taylor coefficient.
/// When they are, one pass over the weights averages every seed's densities
/// ([`sigma_profile::averaged_densities_many`], each seed's own averaging
/// operation for operation); when they are not, each seed takes the
/// single-seed averaging. The SMD/CDS term reads only the positions, so it is
/// evaluated once and added to every seed.
///
/// [`sigma_profile::averaged_densities_many`]: super::sigma_profile::averaged_densities_many
fn energy_jet_cached_many<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    atomic_numbers: &[u8],
    charge_sets: &[Vec<Jet<D, O, N>>],
    cache: &mut super::cpcm::JetSurfaceValueCache,
    geometry_cache: &mut super::cpcm::JetSurfaceGeometryCache<D, O, N>,
) -> Result<ManySeedEnergies<D, O, N>> {
    let mut energies = Vec::with_capacity(charge_sets.len());
    let mut segment_sets: Vec<Vec<Segment<Jet<D, O, N>>>> = Vec::with_capacity(charge_sets.len());
    let mut potential_sets = Vec::with_capacity(charge_sets.len());
    for charges in charge_sets {
        let surface = super::cpcm::conductor_surface_jet_cached(
            &request.model,
            positions,
            atomic_numbers,
            charges,
            request.grid_size,
            Some(&mut *cache),
            Some(&mut *geometry_cache),
        )?;
        let mut energy = Jet::constant(0.0);
        for (charge, potential) in surface.charges.iter().zip(&surface.potentials) {
            energy += *charge * *potential * 0.5;
        }
        energies.push(energy);
        segment_sets.push(
            surface
                .owners
                .iter()
                .enumerate()
                .map(|(index, &owner)| {
                    restoring_segment(
                        owner,
                        surface.positions[index],
                        surface.areas[index],
                        surface.charges[index],
                    )
                })
                .collect(),
        );
        potential_sets.push(surface.potentials);
    }
    let options = options(request)?;
    let parameters = &options.inputs.parameters;
    let shared_geometry = segment_sets.split_first().is_some_and(|(first, rest)| {
        rest.iter().all(|set| {
            set.len() == first.len()
                && set.iter().zip(first.iter()).all(|(segment, reference)| {
                    same_jet_bits(&segment.area, &reference.area)
                        && (0..3).all(|axis| {
                            same_jet_bits(&segment.position[axis], &reference.position[axis])
                        })
                })
        })
    });
    let restoring: Vec<Jet<D, O, N>> = {
        let _restoring = crate::profiler::profile_scope("solvation.cpcmx.jet_restoring");
        if shared_geometry {
            let raws: Vec<Vec<Jet<D, O, N>>> = segment_sets
                .iter()
                .map(|set| set.iter().map(|segment| segment.charge_density).collect())
                .collect();
            let averages = {
                let _averaging =
                    crate::profiler::profile_scope("solvation.cosmors.sigma_averaging");
                super::sigma_profile::averaged_densities_many(
                    &segment_sets[0],
                    &raws,
                    parameters.rav,
                )?
            };
            segment_sets
                .iter()
                .zip(potential_sets.iter())
                .zip(averages.iter())
                .map(|((segments, potentials), (averaged, orthogonalized))| {
                    cosmors::energy_from_averages(
                        parameters,
                        segments,
                        potentials,
                        averaged,
                        orthogonalized,
                        &options.inputs.solvent,
                        &options.inputs.solvent_potential,
                        options.temperature,
                    )
                })
                .collect()
        } else {
            segment_sets
                .iter()
                .zip(potential_sets.iter())
                .map(|(segments, potentials)| {
                    cosmors::geometry_dependent_energy_with(
                        parameters,
                        segments,
                        potentials,
                        &options.inputs.solvent,
                        &options.inputs.solvent_potential,
                        options.temperature,
                        None,
                    )
                })
                .collect::<Result<_>>()?
        }
    };
    let smd = {
        let _smd = crate::profiler::profile_scope("solvation.cpcmx.jet_smd");
        options
            .smd
            .energy(positions, atomic_numbers, SMD_LEBEDEV_GRID)?
    };
    let base: Vec<[f64; 3]> = positions
        .iter()
        .map(|row| row.map(|value| value.value()))
        .collect();
    let constants = charge_independent_terms(options, &base, atomic_numbers);
    for (energy, restoring) in energies.iter_mut().zip(restoring) {
        *energy += restoring * options.strength;
        *energy += smd * options.strength;
        *energy += Jet::constant(options.strength * constants);
    }
    Ok(ManySeedEnergies {
        energies,
        shared_averaging: shared_geometry,
    })
}

/// What [`energy_jet_cached_many`] returns: one energy per charge seed, and
/// whether the seeds' σ-averaging shared one pass over the weights (the
/// geometries matched bit for bit) or fell back to one averaging per seed.
struct ManySeedEnergies<const D: usize, const O: usize, const N: usize> {
    energies: Vec<Jet<D, O, N>>,
    shared_averaging: bool,
}

/// Whether two Jets are the same in every Taylor coefficient, bit for bit
/// (`-0.0` against `+0.0` is a difference).
fn same_jet_bits<const D: usize, const O: usize, const N: usize>(
    x: &Jet<D, O, N>,
    y: &Jet<D, O, N>,
) -> bool {
    x.taylor_coefficients()
        .iter()
        .zip(y.taylor_coefficients().iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// A conductor-surface point as the restoring free energy reads it: centre in
/// Å, area in Å², `σ/A` — the one conversion [`energy_jet_cached`] and
/// [`SigmaAveragingBase`] share.
fn restoring_segment<const D: usize, const O: usize, const N: usize>(
    owner: usize,
    position_bohr: [Jet<D, O, N>; 3],
    area_bohr2: Jet<D, O, N>,
    charge: Jet<D, O, N>,
) -> Segment<Jet<D, O, N>> {
    let area = area_bohr2 * (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
    Segment {
        owner,
        position: position_bohr.map(|value| value * BOHR_TO_ANGSTROM),
        area,
        charge_density: charge / area,
    }
}

/// The seed-independent σ-averaging weights of one base geometry, for a
/// caller that evaluates the restoring free energy of that geometry under
/// many seeds (the frozen CPCM-X Hessian, design §12 (CPCM-X performance)).
///
/// A weight is [`sigma_profile::averaging_weight`] of its target's position,
/// its source's position and its source's area (through
/// [`sigma_profile::averaging_shape`]) — a pure function of those Jets. The
/// base holds the segments of the UNSEEDED geometry and, per pass, the value
/// of every weight whose Jet is exactly `Jet::constant(value)` (`NaN`
/// otherwise); a caller reuses a weight only for segments whose Jets are the
/// base's bit for bit, where it IS the base's Jet.
///
/// [`sigma_profile::averaging_weight`]: super::sigma_profile::averaging_weight
/// [`sigma_profile::averaging_shape`]: super::sigma_profile::averaging_shape
pub(crate) struct SigmaAveragingBase<const D: usize, const O: usize, const N: usize> {
    positions: Vec<[Jet<D, O, N>; 3]>,
    areas: Vec<Jet<D, O, N>>,
    averaging_radius: f64,
    /// `weights[pass][target * n + source]`, pass 0 at `r_av`, 1 at `2 r_av`.
    weights: [Vec<f64>; 2],
}

impl<const D: usize, const O: usize, const N: usize> SigmaAveragingBase<D, O, N> {
    /// The weights of the base cavity's segments.
    pub(crate) fn build(
        cavity: &super::cpcm::JetCavityBase<D, O, N>,
        averaging_radius: f64,
    ) -> Result<Self> {
        let _scope = crate::profiler::profile_scope("solvation.cpcmx.sigma_averaging_base");
        let segments: Vec<Segment<Jet<D, O, N>>> = cavity
            .surface()?
            .into_iter()
            .map(|(owner, position, area)| {
                restoring_segment(owner, position, area, Jet::<D, O, N>::constant(0.0))
            })
            .collect();
        let n = segments.len();
        let mut weights = [vec![f64::NAN; n * n], vec![f64::NAN; n * n]];
        for (pass, radius2) in super::sigma_profile::averaging_radii2(averaging_radius)
            .into_iter()
            .enumerate()
        {
            let shapes: Vec<_> = segments
                .iter()
                .map(|segment| super::sigma_profile::averaging_shape(segment, radius2))
                .collect();
            for (target_index, target) in segments.iter().enumerate() {
                for (source_index, source) in segments.iter().enumerate() {
                    let weight = super::sigma_profile::averaging_weight(
                        target,
                        source,
                        shapes[source_index],
                    );
                    let coefficients = weight.taylor_coefficients();
                    if coefficients[0].is_finite()
                        && coefficients[1..].iter().all(|value| value.to_bits() == 0)
                    {
                        weights[pass][target_index * n + source_index] = coefficients[0];
                    }
                }
            }
        }
        Ok(Self {
            positions: segments.iter().map(|segment| segment.position).collect(),
            areas: segments.iter().map(|segment| segment.area).collect(),
            averaging_radius,
            weights,
        })
    }

    fn len(&self) -> usize {
        self.positions.len()
    }

    /// The weight of `source` at `target` in `pass` as a constant Jet, when
    /// both segments match the base (`matches`, from [`Self::matches`]) and
    /// the base weight is exactly a constant; `None` otherwise.
    fn known_weight(
        &self,
        (position, area): &(Vec<bool>, Vec<bool>),
        pass: usize,
        target: usize,
        source: usize,
    ) -> Option<Jet<D, O, N>> {
        if !(position[target] && position[source] && area[source]) {
            return None;
        }
        let value = self.weights[pass][target * self.len() + source];
        value.is_finite().then(|| Jet::<D, O, N>::constant(value))
    }

    /// Per segment of `segments`: (position is the base's, area is the
    /// base's), bit for bit in every Taylor coefficient; all `false` when the
    /// segment sets or the averaging radius do not correspond.
    fn matches(
        &self,
        segments: &[Segment<Jet<D, O, N>>],
        averaging_radius: f64,
    ) -> (Vec<bool>, Vec<bool>) {
        let n = segments.len();
        if n != self.len() || averaging_radius.to_bits() != self.averaging_radius.to_bits() {
            return (vec![false; n], vec![false; n]);
        }
        let position = segments
            .iter()
            .zip(self.positions.iter())
            .map(|(segment, base)| {
                (0..3).all(|axis| same_jet_bits(&segment.position[axis], &base[axis]))
            })
            .collect();
        let area = segments
            .iter()
            .zip(self.areas.iter())
            .map(|(segment, base)| same_jet_bits(&segment.area, base))
            .collect();
        (position, area)
    }
}

/// Complete variational charge potential on joint geometry/charge Jets.
/// The conductor solve and sigma averaging are linear in the charges;
/// differentiating those linear maps leaves only the two scalar derivatives
/// of the smooth segment interaction. No geometry finite differences occur.
pub(crate) fn charge_potential_jet<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    numbers: &[u8],
    charges: &[Jet<D, O, N>],
) -> Result<Vec<Jet<D, O, N>>> {
    use super::sigma_profile::averaged_densities;
    let opts = options(request)?;
    let p = &opts.inputs.parameters;
    let surface = super::cpcm::conductor_surface_jet(
        &request.model,
        positions,
        numbers,
        charges,
        request.grid_size,
    )?;
    let to_segments = |surface: &super::cpcm::ConductorJetSurface<D, O, N>| {
        surface
            .owners
            .iter()
            .enumerate()
            .map(|(i, &owner)| {
                let area = surface.areas[i] * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
                Segment {
                    owner,
                    position: surface.positions[i].map(|v| v * BOHR_TO_ANGSTROM),
                    area,
                    charge_density: surface.charges[i] / area,
                }
            })
            .collect::<Vec<_>>()
    };
    let segments = to_segments(&surface);
    let (avg, ortho) = averaged_densities(&segments, p.rav)?;
    let (_, log_weights) = cosmors::solvent_log_weights(&opts.inputs.solvent, &opts.inputs.solvent_potential);
    let beta = p.beta(opts.temperature);
    let mut partials = Vec::with_capacity(segments.len());
    for i in 0..segments.len() {
        let mut shift = f64::NEG_INFINITY;
        let mut sum = Jet::constant(0.0);
        let mut dx = Jet::constant(0.0);
        let mut dy = Jet::constant(0.0);
        for (j, &weight) in log_weights.iter().enumerate() {
            let b = opts.inputs.solvent.averaged[j];
            let bt = opts.inputs.solvent.orthogonalized[j];
            let e = cosmors::interaction_energy_smooth(p, avg[i], ortho[i], b, bt);
            let log_weight = -e / beta + weight;
            if log_weight.value() == f64::NEG_INFINITY {
                continue;
            }
            if log_weight.value() > shift {
                let scale = (shift - log_weight.value()).exp();
                sum *= scale;
                dx *= scale;
                dy *= scale;
                shift = log_weight.value();
            }
            let w = (log_weight - shift).exp();
            let (ex, ey) = cosmors::interaction_charge_derivatives(p, avg[i], ortho[i], b, bt);
            sum += w;
            dx += w * ex;
            dy += w * ey;
        }
        partials.push((dx / sum, dy / sum));
    }
    let (_, mut potential) = super::cpcm::surface_charge_jet(
        &request.model,
        positions,
        numbers,
        charges,
        request.grid_size,
    )?;
    for atom in 0..charges.len() {
        let mut unit = vec![Jet::constant(0.0); charges.len()];
        unit[atom] = Jet::constant(1.0);
        let basis = super::cpcm::conductor_surface_jet(
            &request.model,
            positions,
            numbers,
            &unit,
            request.grid_size,
        )?;
        let bs = to_segments(&basis);
        let (ba, bo) = averaged_densities(&bs, p.rav)?;
        for i in 0..segments.len() {
            let correction = (basis.potentials[i] * (avg[i] - segments[i].charge_density)
                + surface.potentials[i] * (ba[i] - bs[i].charge_density))
                * BOHR_TO_ANGSTROM
                * 0.4;
            let chemical = (partials[i].0 * ba[i] + partials[i].1 * bo[i]) / HARTREE_TO_KCAL;
            potential[atom] += segments[i].area * (correction + chemical) * opts.strength;
        }
    }
    Ok(potential)
}

/// The fixed-charge geometry gradient of the full model (Eh/bohr): one
/// three-direction first-order Jet per atom.
pub(crate) fn fixed_gradient(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
) -> Result<Vec<[f64; 3]>> {
    // design §12 (CPCM-X performance): the loop below runs the WHOLE CPCM-X chain
    // once per atom, and each pass rebuilds the cavity. Measured on benzene it
    // was 88 % of the single point, and 66.5 % of the WHOLE single point was
    // one `O(n³)` LU inside it, repeated `nat` times on a matrix that does not
    // depend on which atom was seeded.
    //
    // The seed lives entirely in the Taylor coefficients ABOVE degree 0: every
    // pass below passes the same `positions[..][..]` VALUES and the same
    // `charges`, so every degree-0 quantity of the chain is bit-identical
    // between passes. `JetSurfaceValueCache` is that set of quantities — the
    // LU of `A_0` and the base-point `σ` — computed by the `atom = 0` pass and
    // read by the rest. The per-seed half (the order-by-order back-solves, the
    // Jet cavity operator, the SMD surface, the restoring free energy) is
    // untouched, and `the_shared_gradient_moves_no_bits_*` in this file's test
    // module gates the resulting gradient at ZERO moved bits against the
    // unshared route, on two grids and two values of `nat`.
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.fixed_gradient");
    type J = Jet<3, 1, 4>;
    let constant_charges: Vec<J> = charges.iter().map(|&charge| J::constant(charge)).collect();
    let mut cache = super::cpcm::JetSurfaceValueCache::new();
    let mut gradient = Vec::with_capacity(positions.len());
    for atom in 0..positions.len() {
        let seeded: Vec<[J; 3]> = positions
            .iter()
            .enumerate()
            .map(|(index, row)| {
                std::array::from_fn(|axis| {
                    if index == atom {
                        J::variable(row[axis], axis)
                    } else {
                        J::constant(row[axis])
                    }
                })
            })
            .collect();
        gradient.push(
            energy_jet_cached(
                request,
                &seeded,
                atomic_numbers,
                &constant_charges,
                Terms::All,
                Some(&mut cache),
                None,
                None,
            )?
            .gradient(),
        );
    }
    Ok(gradient)
}

/// `∂(∂G/∂q_A)/∂R_c` at fixed charges, for one coordinate `c` and every atom
/// `A` — the geometry derivative of the charge potential the Fock-geometry
/// row of the Hessian needs.
///
/// One two-variable second-order Jet per atom, seeding the coordinate and the
/// atom's charge; the mixed entry of its Hessian is the answer. Cost: `N`
/// evaluations of the full chain per coordinate, `3N²` per Hessian — the same
/// class as the plain-CPCM row, and the natural target of the response caching and streaming solver
/// caching once the response legs are reused across coordinates.
///
/// `template` is an optional value cache already FILLED for this base point
/// ([`potential_geometry_value_cache`]): a caller that evaluates every
/// coordinate hands the same template to each, and each starts from a clone
/// of it instead of factorizing `A_0` again (design §12 (CPCM-X performance)). The clone
/// re-checks its value key on first use, so a template filled at another
/// base point costs a factorization and never an answer.
pub(crate) fn potential_geometry(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    coordinate: usize,
    template: Option<&super::cpcm::JetSurfaceValueCache>,
) -> Result<Vec<f64>> {
    type J = Jet<2, 2, 6>;
    let seeded: Vec<[J; 3]> = positions
        .iter()
        .enumerate()
        .map(|(index, row)| {
            std::array::from_fn(|axis| {
                if 3 * index + axis == coordinate {
                    J::variable(row[axis], 0)
                } else {
                    J::constant(row[axis])
                }
            })
        })
        .collect();
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.potential_geometry");
    // The `nat` evaluations below differ ONLY in which atom's charge carries
    // the second Jet variable: the positions (values AND coefficients) and
    // the value charges are the same in every one of them, so the LU of `A_0`
    // and the base-point `σ` are shared (design §12 (CPCM-X performance), as in
    // `fixed_gradient`), keyed and re-checked by the cache itself.
    let mut cache = template.cloned().unwrap_or_default();
    // The positions are seeded identically in all `nat` evaluations, so the
    // Jet cavity, `A(λ)` and `B(λ)` are shared too (a `3N · nat` → `3N`
    // reduction of the Jet operator builds over the Hessian row).
    let mut geometry = super::cpcm::JetSurfaceGeometryCache::new();
    let charge_sets: Vec<Vec<J>> = (0..charges.len())
        .map(|atom| {
            charges
                .iter()
                .enumerate()
                .map(|(index, &charge)| {
                    if index == atom {
                        J::variable(charge, 1)
                    } else {
                        J::constant(charge)
                    }
                })
                .collect()
        })
        .collect();
    // ... and so are the σ-averaging weights: the `nat` restoring energies
    // share one pass over them (`energy_jet_cached_many`).
    let evaluated = energy_jet_cached_many(
        request,
        &seeded,
        atomic_numbers,
        &charge_sets,
        &mut cache,
        &mut geometry,
    )?;
    if !evaluated.shared_averaging {
        // Counted in the profile: a coordinate whose seeds could not share the
        // averaging weights took the per-seed averaging (correct, slower).
        let _fallback =
            crate::profiler::profile_scope("solvation.cpcmx.potential_geometry.unshared_averaging");
    }
    Ok(evaluated
        .energies
        .iter()
        .map(|energy| energy.hessian()[0][1])
        .collect())
}

/// A value cache FILLED for every [`potential_geometry`] call at this base
/// point — the LU of the value cavity operator `A_0` and the base-point `σ` —
/// so the `3N` coordinates of the Hessian's `charge.alpb` row share ONE
/// factorization instead of one each (design §12 (CPCM-X performance)).
///
/// It is filled by the very conductor solve `potential_geometry` runs, at the
/// same VALUE inputs (the base positions, the value charges, the grid and
/// `f = 1`), seeded with constants instead of a coordinate. Every degree-0
/// quantity of a Jet computation is a function of the operands' degree-0
/// quantities alone, so `A_0` — and hence its LU — and the `f64` base-point
/// `σ` are those the seeded calls compute; the cache's own value key is the
/// check.
pub(crate) fn potential_geometry_value_cache(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
) -> Result<super::cpcm::JetSurfaceValueCache> {
    type J = Jet<2, 2, 6>;
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.potential_geometry_value_cache");
    let constant_positions: Vec<[J; 3]> =
        positions.iter().map(|row| row.map(J::constant)).collect();
    let constant_charges: Vec<J> = charges.iter().map(|&charge| J::constant(charge)).collect();
    let mut cache = super::cpcm::JetSurfaceValueCache::new();
    super::cpcm::conductor_surface_jet_cached(
        &request.model,
        &constant_positions,
        atomic_numbers,
        &constant_charges,
        request.grid_size,
        Some(&mut cache),
        None,
    )?;
    Ok(cache)
}

/// The frozen-density Hessian block of the full model, EXCLUDING the adjoint
/// `Σ_A v_A ∂²q_A/∂R²` term.
///
/// For each atom pair the positions of both atoms are seeded (six directions)
/// and the charges are seeded with their fixed-`P` geometry response
/// `dq[target][moved][axis]`, so the mixed block of the second-order Jet is
///
/// ```text
///   ∂²G/∂R_a∂R_b |_q  +  (∂v/∂R_a)·dq/dR_b + (∂v/∂R_b)·dq/dR_a  +  dq/dR_aᵀ K dq/dR_b
/// ```
///
/// — the three pieces the ALPB block assembles by hand, from one evaluation.
/// The fourth piece, `v·d²q/dR²`, is linear in the potential and is added by
/// the caller with the same overlap-Hessian adjoint the ALPB path uses. The
/// diagonal pair `a == b` seeds the same atom twice, which is what makes the
/// mixed read-out equal to the pure second derivative.
pub(crate) fn frozen_hessian(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    dq: &[Vec<[f64; 3]>],
) -> Result<crate::matrix::Matrix> {
    charge_seeded_hessian(request, positions, atomic_numbers, charges, dq, Terms::All)
}

/// [`frozen_hessian`] of the selected terms, for any first-order charge
/// response `dq[target][moved][axis]`.
pub(crate) fn charge_seeded_hessian(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    dq: &[Vec<[f64; 3]>],
    terms: Terms,
) -> Result<crate::matrix::Matrix> {
    type J = Jet<6, 2, 28>;
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.frozen_hessian");
    let nat = positions.len();
    let mut result = crate::matrix::Matrix::zeros(3 * nat, 3 * nat);
    let pairs: Vec<[usize; 2]> = (0..nat)
        .flat_map(|a| (a..nat).map(move |b| [a, b]))
        .collect();
    let Some((&first, rest)) = pairs.split_first() else {
        return Ok(result);
    };
    // design §12 (CPCM-X performance), the Hessian half. Every pair below seeds a DIFFERENT pair
    // of atoms at the SAME base geometry and the SAME value charges (the seeds
    // are `+ 0.0` in the value slot), so
    // * the LU of `A_0` and the base-point `σ` are identical across all
    //   `nat(nat+1)/2` evaluations — the value cache below holds them, and
    //   re-checks its `O(nat)` value key on every call, so a value that did
    //   move (a `-0.0` coordinate turned `+0.0` by the seed) re-factorizes
    //   rather than reusing a stale factor;
    // * every cavity-operator entry between two points of UNSEEDED atoms is
    //   the Jet the unseeded base geometry produces, bit for bit — the
    //   cavity base holds those (see `cpcm::JetCavityBase`).
    let base = std::sync::Arc::new(super::cpcm::JetCavityBase::<6, 2, 28>::build(
        &request.model,
        positions,
        atomic_numbers,
        request.grid_size,
    )?);
    // * every σ-averaging weight between segments of UNSEEDED atoms is the
    //   base geometry's weight Jet, bit for bit — the averaging base holds
    //   those (`SigmaAveragingBase`).
    let averaging = SigmaAveragingBase::build(&base, options(request)?.inputs.parameters.rav)?;
    let mut cache = super::cpcm::JetSurfaceValueCache::new();
    let mut blocks: Vec<[[f64; 3]; 3]> = Vec::with_capacity(pairs.len());
    // The first pair fills the value cache; every later pair starts from a
    // CLONE of the filled cache, which holds exactly what the serial loop's
    // shared cache held at that point.
    blocks.push(frozen_hessian_pair(
        request,
        positions,
        atomic_numbers,
        charges,
        dq,
        first,
        terms,
        &mut cache,
        &base,
        &averaging,
    )?);
    // The pairs are independent, so they run in parallel — under an EXPLICIT
    // memory bound: each one holds a dense `n × n` Jet operator (~280 MB on
    // benzene at the shipped grid), so at most `concurrent` of them are in
    // flight (consecutive chunks, each collected before the next starts).
    // The blocks are collected in pair order and written below in the serial
    // loop's order, so the result does not depend on the scheduling.
    let n = base.cavity_points();
    let concurrent = frozen_hessian_concurrency(n, nat, std::mem::size_of::<J>());
    for chunk in rest.chunks(concurrent) {
        use rayon::prelude::*;
        let chunk_blocks: Vec<Result<[[f64; 3]; 3]>> = chunk
            .par_iter()
            .map(|&pair| {
                let mut local = cache.clone();
                frozen_hessian_pair(
                    request,
                    positions,
                    atomic_numbers,
                    charges,
                    dq,
                    pair,
                    terms,
                    &mut local,
                    &base,
                    &averaging,
                )
            })
            .collect();
        // The FIRST failure in pair order, as the serial loop reported it.
        for block in chunk_blocks {
            blocks.push(block?);
        }
    }
    for (&[a, b], block) in pairs.iter().zip(blocks.iter()) {
        for i in 0..3 {
            for j in 0..3 {
                result[(3 * a + i, 3 * b + j)] = block[i][j];
                result[(3 * b + j, 3 * a + i)] = block[i][j];
            }
        }
    }
    Ok(result)
}

/// `∂³G/∂R_c∂q_x∂q_y` at fixed charges for every Cartesian coordinate `c`:
/// the geometry derivative of the full model's charge curvature between two
/// atomic charge directions.
///
/// The model is not quadratic in the charges, so the curvature is taken at
/// `charges`. One three-variable third-order Jet per coordinate carries the
/// displacement and the two charge directions; the mixed coefficient is the
/// answer. The value cavity operator, its factorization and the averaging
/// weights between unmoved atoms are shared, as in [`frozen_hessian`].
pub(crate) fn curvature_geometry(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    first: &[f64],
    second: &[f64],
) -> Result<Vec<f64>> {
    type J = Jet<3, 3, 20>;
    let _scope = crate::profiler::profile_scope("solvation.cpcmx.curvature_geometry");
    let nat = positions.len();
    if [charges.len(), first.len(), second.len()] != [nat; 3] {
        return Err(GxtbError::InvalidInput(
            "CPCM-X curvature geometry requires one charge and two directions per atom".into(),
        ));
    }
    let base = std::sync::Arc::new(super::cpcm::JetCavityBase::<3, 3, 20>::build(
        &request.model,
        positions,
        atomic_numbers,
        request.grid_size,
    )?);
    let averaging = SigmaAveragingBase::build(&base, options(request)?.inputs.parameters.rav)?;
    let seeded_charges: Vec<J> = (0..nat)
        .map(|atom| {
            J::constant(charges[atom])
                + J::variable(0.0, 1) * first[atom]
                + J::variable(0.0, 2) * second[atom]
        })
        .collect();
    let evaluate = |coordinate: usize, cache: &mut super::cpcm::JetSurfaceValueCache| -> Result<f64> {
        let mut seeded: Vec<[J; 3]> = positions.iter().map(|row| row.map(J::constant)).collect();
        seeded[coordinate / 3][coordinate % 3] += J::variable(0.0, 0);
        let mut geometry =
            super::cpcm::JetSurfaceGeometryCache::with_cavity_base(std::sync::Arc::clone(&base));
        energy_jet_cached(
            request,
            &seeded,
            atomic_numbers,
            &seeded_charges,
            Terms::All,
            Some(cache),
            Some(&mut geometry),
            Some(&averaging),
        )?
        .derivative(&[1, 1, 1])
        .ok_or_else(|| GxtbError::InvalidInput("CPCM-X curvature geometry lost its mixed order".into()))
    };
    // The first coordinate fills the value cache that the others clone.
    let mut cache = super::cpcm::JetSurfaceValueCache::new();
    let mut result = Vec::with_capacity(3 * nat);
    if nat == 0 {
        return Ok(result);
    }
    result.push(evaluate(0, &mut cache)?);
    let concurrent =
        frozen_hessian_concurrency(base.cavity_points(), nat, std::mem::size_of::<J>());
    let rest: Vec<usize> = (1..3 * nat).collect();
    for chunk in rest.chunks(concurrent) {
        use rayon::prelude::*;
        let values: Vec<Result<f64>> = chunk
            .par_iter()
            .map(|&coordinate| evaluate(coordinate, &mut cache.clone()))
            .collect();
        for value in values {
            result.push(value?);
        }
    }
    Ok(result)
}

/// The default budget (MiB) for the per-pair workspaces [`frozen_hessian`]
/// keeps alive at once; `GXTB_CPCMX_HESSIAN_BUDGET_MIB` overrides it.
const FROZEN_HESSIAN_BUDGET_MIB: usize = 2048;

/// How many [`frozen_hessian`] pairs may run at once: the budget over one
/// pair's resident workspace — the dense `n × n` Jet cavity operator, the
/// `n × nat` surface–nucleus Jets, the clone of the `n × n` value LU, and
/// the `O(n)` Jet vectors of the conductor and restoring chains — at least
/// one, at most the pool's thread count.
fn frozen_hessian_concurrency(cavity_points: usize, nat: usize, jet_bytes: usize) -> usize {
    let budget = crate::diagnostics::env_parse_or(
        "GXTB_CPCMX_HESSIAN_BUDGET_MIB",
        FROZEN_HESSIAN_BUDGET_MIB,
    )
    .saturating_mul(1024 * 1024);
    let n = cavity_points;
    let per_pair = n
        .saturating_mul(n)
        .saturating_mul(jet_bytes + std::mem::size_of::<f64>())
        .saturating_add(n.saturating_mul(nat + 64).saturating_mul(jet_bytes));
    (budget / per_pair.max(1)).clamp(1, rayon::current_num_threads().max(1))
}

/// One pair `(a, b)` of [`frozen_hessian`]: the mixed block
/// `hessian[i][3 + j]` of the six-direction second-order Jet that seeds atom
/// `a` along directions `0..3` and atom `b` along `3..6`, the charges carrying
/// their fixed-`P` response along the same directions.
fn frozen_hessian_pair(
    request: &SolvationRequest,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    dq: &[Vec<[f64; 3]>],
    [a, b]: [usize; 2],
    terms: Terms,
    cache: &mut super::cpcm::JetSurfaceValueCache,
    base: &std::sync::Arc<super::cpcm::JetCavityBase<6, 2, 28>>,
    averaging: &SigmaAveragingBase<6, 2, 28>,
) -> Result<[[f64; 3]; 3]> {
    type J = Jet<6, 2, 28>;
    let seeded: Vec<[J; 3]> = positions
        .iter()
        .enumerate()
        .map(|(index, row)| {
            std::array::from_fn(|axis| {
                let mut value = J::constant(row[axis]);
                if index == a {
                    value += J::variable(0.0, axis);
                }
                if index == b {
                    value += J::variable(0.0, axis + 3);
                }
                value
            })
        })
        .collect();
    let seeded_charges: Vec<J> = charges
        .iter()
        .enumerate()
        .map(|(index, &charge)| {
            let mut value = J::constant(charge);
            for axis in 0..3 {
                value += J::variable(0.0, axis) * dq[index][a][axis]
                    + J::variable(0.0, axis + 3) * dq[index][b][axis];
            }
            value
        })
        .collect();
    let mut geometry =
        super::cpcm::JetSurfaceGeometryCache::with_cavity_base(std::sync::Arc::clone(base));
    let hessian = energy_jet_cached(
        request,
        &seeded,
        atomic_numbers,
        &seeded_charges,
        terms,
        Some(cache),
        Some(&mut geometry),
        Some(averaging),
    )?
    .hessian();
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| hessian[i][3 + j])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The energy with the conductor solved in the full Jet and nothing kept
    /// from another call: a value cache of its own keeps `energy_jet` off the
    /// reduced-variable solve.
    fn direct_energy_jet<const D: usize, const O: usize, const N: usize>(
        request: &SolvationRequest,
        positions: &[[Jet<D, O, N>; 3]],
        numbers: &[u8],
        charges: &[Jet<D, O, N>],
    ) -> Result<Jet<D, O, N>> {
        let mut own = crate::solvation::cpcm::JetSurfaceValueCache::new();
        energy_jet_cached(
            request, positions, numbers, charges, Terms::All, Some(&mut own), None, None,
        )
    }
    use crate::solvation::build_solvation_state;

    const PARAMETERS: &str = "data/parameters";

    fn water() -> (Vec<u8>, Vec<[f64; 3]>, Vec<f64>) {
        (
            vec![8, 1, 1],
            vec![
                [0.03, 0.07, -0.143],
                [0.08, 1.489, 1.136],
                [-0.04, -1.43, 1.10],
            ],
            vec![-0.62, 0.31, 0.31],
        )
    }

    /// ZERO-MOVED-BITS gate on the DELIVERABLE of design §12 (CPCM-X performance): the fixed-
    /// charge geometry gradient with the value-level work shared across the
    /// `nat` seeds reproduces the per-seed route EXACTLY.
    ///
    /// The reference arm is the loop `fixed_gradient` ran before the hoist,
    /// written out here: one [`energy_jet`] call per seeded atom, each with no
    /// cache, so each factorizes `A_0` and re-solves the base-point `σ` for
    /// itself. That arm is not a transcription kept alive for the test —
    /// cache-free `energy_jet` is the production entry every other caller
    /// uses.
    ///
    /// The comparison is `f64::to_bits` and NOT a tolerance. `f64` addition is
    /// not associative, so a small difference here would be the signature of a
    /// changed summation or pivoting order — exactly what sharing a
    /// factorization must not cause — and not acceptable noise. `to_bits` also
    /// catches a `-0.0` that became `+0.0`: they compare equal under `==` and
    /// are different values to anything that divides by them.
    fn assert_the_shared_gradient_moves_no_bits(
        label: &str,
        numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        grid: usize,
    ) {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        request.grid_size = grid;

        // The route as it was: one full chain per atom, no sharing at all.
        type J = Jet<3, 1, 4>;
        let constant: Vec<J> = charges.iter().map(|&charge| J::constant(charge)).collect();
        let mut separate = Vec::with_capacity(positions.len());
        for atom in 0..positions.len() {
            let seeded: Vec<[J; 3]> = positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        if index == atom {
                            J::variable(row[axis], axis)
                        } else {
                            J::constant(row[axis])
                        }
                    })
                })
                .collect();
            separate.push(
                energy_jet(&request, &seeded, numbers, &constant, true)
                    .expect("per-seed energy Jet")
                    .gradient(),
            );
        }

        // The route as it is: one factorization and one base-point sigma for
        // the whole gradient.
        let shared =
            fixed_gradient(&request, positions, numbers, charges).expect("shared gradient");

        // Lengths and non-vacuity FIRST, before any `zip`.
        assert_eq!(separate.len(), positions.len(), "{label}: reference length");
        assert_eq!(shared.len(), positions.len(), "{label}: shared length");
        let largest = separate
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            largest > 1.0e-8,
            "{label}: the reference gradient is numerically zero ({largest:e} Eh/bohr), \
             so this gate is vacuous"
        );
        assert!(
            separate.iter().flatten().all(|value| value.is_finite()),
            "{label}: the reference gradient is not finite"
        );

        let mut compared = 0usize;
        for (atom, (reference, actual)) in separate.iter().zip(shared.iter()).enumerate() {
            for axis in 0..3 {
                assert_eq!(
                    reference[axis].to_bits(),
                    actual[axis].to_bits(),
                    "{label}: gradient[{atom}][{axis}] moved: per-seed {:e} ({:#018x}) vs \
                     shared {:e} ({:#018x})",
                    reference[axis],
                    reference[axis].to_bits(),
                    actual[axis],
                    actual[axis].to_bits()
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 3 * positions.len(), "{label}: component count");
        println!(
            "{label}: {compared} gradient components, |grad|max {largest:e} Eh/bohr, \
             0 moved bits"
        );
    }

    #[test]
    fn the_shared_gradient_moves_no_bits_for_water() {
        let (numbers, positions, charges) = water();
        assert_the_shared_gradient_moves_no_bits("water/110", &numbers, &positions, &charges, 110);
    }

    /// A second grid size, because `grid_size` sets the cavity point count `n`
    /// and therefore the whole shape of the shared factorization.
    #[test]
    fn the_shared_gradient_moves_no_bits_at_a_second_grid() {
        let (numbers, positions, charges) = water();
        assert_the_shared_gradient_moves_no_bits("water/230", &numbers, &positions, &charges, 230);
    }

    /// A DIFFERENT `nat`, and different elements so the cavity radii differ:
    /// the reuse claim is "one factorization serves `nat` seeds", and a
    /// three-atom fixture alone would leave `nat` barely varied.
    #[test]
    fn the_shared_gradient_moves_no_bits_for_a_six_atom_solute() {
        assert_the_shared_gradient_moves_no_bits(
            "formaldehyde+HF/110",
            &[6, 8, 1, 1, 9, 1],
            &[
                [0.000, 0.000, 0.000],
                [0.000, 0.000, 2.300],
                [1.760, 0.000, -1.030],
                [-1.760, 0.000, -1.030],
                [0.500, 5.400, 0.800],
                [0.500, 3.700, 0.800],
            ],
            &[0.21, -0.35, 0.07, 0.07, -0.29, 0.29],
            110,
        );
    }

    /// A deterministic, non-symmetric fixed-`P` charge response
    /// `dq[target][moved][axis]` for the frozen-Hessian gate: every entry is
    /// non-zero and distinct, so a seed routed to the wrong atom or axis moves
    /// the result instead of cancelling.
    fn synthetic_charge_response(nat: usize) -> Vec<Vec<[f64; 3]>> {
        (0..nat)
            .map(|target| {
                (0..nat)
                    .map(|moved| {
                        std::array::from_fn(|axis| {
                            let k = (9 * target + 3 * moved + axis) as f64;
                            0.013 * (k + 1.0) * if (target + axis) % 2 == 0 { 1.0 } else { -1.0 }
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// ZERO-MOVED-BITS gate on the Hessian half of design §12 (CPCM-X performance): the
    /// frozen-density CPCM-X Hessian block with the value-level work (the LU
    /// of `A_0`, the base-point `σ`) shared across its `nat(nat+1)/2` pair
    /// evaluations reproduces the per-pair route EXACTLY. The reference arm is
    /// the loop `frozen_hessian` ran before the sharing, written out: one
    /// cache-free [`energy_jet`] per pair, each factorizing for itself.
    /// `f64::to_bits`, not a tolerance, for the reason the gradient gate
    /// states.
    fn assert_the_shared_frozen_hessian_moves_no_bits(
        label: &str,
        numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        grid: usize,
    ) {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        request.grid_size = grid;
        let nat = positions.len();
        let dq = synthetic_charge_response(nat);

        type J = Jet<6, 2, 28>;
        let mut reference = crate::matrix::Matrix::zeros(3 * nat, 3 * nat);
        for a in 0..nat {
            for b in a..nat {
                let seeded: Vec<[J; 3]> = positions
                    .iter()
                    .enumerate()
                    .map(|(index, row)| {
                        std::array::from_fn(|axis| {
                            let mut value = J::constant(row[axis]);
                            if index == a {
                                value += J::variable(0.0, axis);
                            }
                            if index == b {
                                value += J::variable(0.0, axis + 3);
                            }
                            value
                        })
                    })
                    .collect();
                let seeded_charges: Vec<J> = charges
                    .iter()
                    .enumerate()
                    .map(|(index, &charge)| {
                        let mut value = J::constant(charge);
                        for axis in 0..3 {
                            value += J::variable(0.0, axis) * dq[index][a][axis]
                                + J::variable(0.0, axis + 3) * dq[index][b][axis];
                        }
                        value
                    })
                    .collect();
                let hessian = energy_jet(&request, &seeded, numbers, &seeded_charges, true)
                    .expect("per-pair energy Jet")
                    .hessian();
                for i in 0..3 {
                    for j in 0..3 {
                        reference[(3 * a + i, 3 * b + j)] = hessian[i][3 + j];
                        reference[(3 * b + j, 3 * a + i)] = hessian[i][3 + j];
                    }
                }
            }
        }
        let shared = frozen_hessian(&request, positions, numbers, charges, &dq)
            .expect("shared frozen Hessian");

        assert_eq!(reference.nrows(), 3 * nat, "{label}: reference rows");
        assert_eq!(shared.nrows(), 3 * nat, "{label}: shared rows");
        assert_eq!(shared.ncols(), 3 * nat, "{label}: shared columns");
        let largest = reference
            .data()
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            largest > 1.0e-6,
            "{label}: the reference Hessian is numerically zero ({largest:e}), so this gate \
             is vacuous"
        );
        assert!(
            reference.data().iter().all(|value| value.is_finite()),
            "{label}: the reference Hessian is not finite"
        );
        let mut compared = 0usize;
        for row in 0..3 * nat {
            for col in 0..3 * nat {
                let (expected, actual) = (reference[(row, col)], shared[(row, col)]);
                assert_eq!(
                    expected.to_bits(),
                    actual.to_bits(),
                    "{label}: H[{row}][{col}] moved: per-pair {expected:e} vs shared {actual:e}"
                );
                compared += 1;
            }
        }
        println!("{label}: {compared} Hessian elements, |H|max {largest:e}, 0 moved bits");
    }

    #[test]
    fn the_shared_frozen_hessian_moves_no_bits_for_water() {
        let (numbers, positions, charges) = water();
        assert_the_shared_frozen_hessian_moves_no_bits(
            "water/110",
            &numbers,
            &positions,
            &charges,
            110,
        );
    }

    #[test]
    fn the_shared_frozen_hessian_moves_no_bits_for_a_four_atom_solute() {
        assert_the_shared_frozen_hessian_moves_no_bits(
            "formaldehyde/110",
            &[6, 8, 1, 1],
            &[
                [0.000, 0.000, 0.000],
                [0.000, 0.000, 2.300],
                [1.760, 0.000, -1.030],
                [-1.760, 0.000, -1.030],
            ],
            &[0.21, -0.35, 0.07, 0.07],
            110,
        );
    }

    /// ZERO-MOVED-BITS gate on [`SigmaAveragingBase`]: for seeds that move
    /// one atom, two atoms or none (`+ 0.0` value seeds, the frozen-Hessian
    /// shape), the short and long σ-averages of the seeded conductor surface
    /// with the base's weights reused are the plain averages in every Taylor
    /// coefficient (`to_bits`), and the base supplied weights in every case.
    #[test]
    fn the_averaging_base_moves_no_bits() {
        type J = Jet<6, 2, 28>;
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        request.grid_size = 110;
        let numbers = [6u8, 8, 1, 1];
        let positions = [
            [0.000, 0.000, 0.000],
            [0.000, 0.000, 2.300],
            [1.760, 0.000, -1.030],
            [-1.760, 0.000, -1.030],
        ];
        let charges = [0.21, -0.35, 0.07, 0.07];
        let rav = options(&request).expect("options").inputs.parameters.rav;
        let cavity = crate::solvation::cpcm::JetCavityBase::<6, 2, 28>::build(
            &request.model,
            &positions,
            &numbers,
            request.grid_size,
        )
        .expect("cavity base");
        let base = SigmaAveragingBase::build(&cavity, rav).expect("averaging base");
        let cases: [(&[usize], &[usize]); 4] =
            [(&[], &[]), (&[1], &[]), (&[0], &[2]), (&[3], &[3])];
        for (first, second) in cases {
            let seeded: Vec<[J; 3]> = positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        let mut value = J::constant(row[axis]);
                        if first.contains(&index) {
                            value += J::variable(0.0, axis);
                        }
                        if second.contains(&index) {
                            value += J::variable(0.0, axis + 3);
                        }
                        value
                    })
                })
                .collect();
            let jet_charges: Vec<J> = charges
                .iter()
                .enumerate()
                .map(|(index, &q)| J::constant(q) + J::variable(0.0, index % 6) * 0.01)
                .collect();
            let surface = crate::solvation::cpcm::conductor_surface_jet(
                &request.model,
                &seeded,
                &numbers,
                &jet_charges,
                request.grid_size,
            )
            .expect("seeded surface");
            let segments: Vec<Segment<J>> = surface
                .owners
                .iter()
                .enumerate()
                .map(|(index, &owner)| {
                    restoring_segment(
                        owner,
                        surface.positions[index],
                        surface.areas[index],
                        surface.charges[index],
                    )
                })
                .collect();
            let matches = base.matches(&segments, rav);
            let reused = std::cell::Cell::new(0usize);
            let known = |pass: usize, target: usize, source: usize| -> Option<J> {
                let weight = base.known_weight(&matches, pass, target, source);
                if weight.is_some() {
                    reused.set(reused.get() + 1);
                }
                weight
            };
            let plain = crate::solvation::sigma_profile::averaged_densities(&segments, rav)
                .expect("plain averages");
            let shared = crate::solvation::sigma_profile::averaged_densities_with(
                &segments,
                rav,
                Some(&known),
            )
            .expect("shared averages");
            for (label, x, y) in [
                ("short", &plain.0, &shared.0),
                ("long", &plain.1, &shared.1),
            ] {
                assert_eq!(x.len(), y.len(), "{label}: length");
                for (k, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                    for (c, (u, v)) in a
                        .taylor_coefficients()
                        .iter()
                        .zip(b.taylor_coefficients().iter())
                        .enumerate()
                    {
                        assert_eq!(
                            u.to_bits(),
                            v.to_bits(),
                            "seeds {first:?}/{second:?}: {label} average {k}, coefficient {c}"
                        );
                    }
                }
            }
            assert!(
                reused.get() > 0,
                "seeds {first:?}/{second:?}: no weight was reused"
            );
        }
    }

    /// ZERO-MOVED-BITS gate on [`energy_jet_cached_many`]: for a seeded
    /// coordinate, the `nat` charge seeds evaluated together — one conductor
    /// cache, one cavity, ONE pass over the σ-averaging weights — give every
    /// seed's energy Jet of the cache-free single-seed route in every Taylor
    /// coefficient (`to_bits`), and the shared-averaging branch is the one
    /// that ran.
    #[test]
    fn the_many_seed_restoring_moves_no_bits() {
        type J = Jet<2, 2, 6>;
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        request.grid_size = 110;
        let (numbers, positions, charges) = water();
        for coordinate in [0usize, 4, 8] {
            let seeded: Vec<[J; 3]> = positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        if 3 * index + axis == coordinate {
                            J::variable(row[axis], 0)
                        } else {
                            J::constant(row[axis])
                        }
                    })
                })
                .collect();
            let charge_sets: Vec<Vec<J>> = (0..charges.len())
                .map(|atom| {
                    charges
                        .iter()
                        .enumerate()
                        .map(|(index, &charge)| {
                            if index == atom {
                                J::variable(charge, 1)
                            } else {
                                J::constant(charge)
                            }
                        })
                        .collect()
                })
                .collect();
            let mut cache = crate::solvation::cpcm::JetSurfaceValueCache::new();
            let mut geometry = crate::solvation::cpcm::JetSurfaceGeometryCache::new();
            let many = energy_jet_cached_many(
                &request,
                &seeded,
                &numbers,
                &charge_sets,
                &mut cache,
                &mut geometry,
            )
            .expect("many-seed energies");
            assert!(
                many.shared_averaging,
                "coordinate {coordinate}: the seeds did not share the averaging weights"
            );
            assert_eq!(many.energies.len(), charge_sets.len());
            for (seed, (set, batched)) in charge_sets.iter().zip(many.energies.iter()).enumerate() {
                let single =
                    direct_energy_jet(&request, &seeded, &numbers, set).expect("single-seed energy");
                for (k, (x, y)) in single
                    .taylor_coefficients()
                    .iter()
                    .zip(batched.taylor_coefficients().iter())
                    .enumerate()
                {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "coordinate {coordinate}, seed {seed}, coefficient {k}: single {x:e} vs \
                         batched {y:e}"
                    );
                }
            }
        }
    }

    /// ZERO-MOVED-BITS gate on `potential_geometry`: its `nat` charge seeds
    /// share one factorization and one base-point `σ` per coordinate, and
    /// every entry of every coordinate's row equals the per-seed route's (one
    /// cache-free [`energy_jet`] per atom) bit for bit.
    #[test]
    fn the_shared_potential_geometry_moves_no_bits() {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        request.grid_size = 110;
        let (numbers, positions, charges) = water();
        type J = Jet<2, 2, 6>;
        let template = potential_geometry_value_cache(&request, &positions, &numbers, &charges)
            .expect("template");
        assert!(
            template.is_filled(),
            "the template must hold a factorization and a sigma"
        );
        let mut compared = 0usize;
        let mut largest = 0.0_f64;
        for coordinate in 0..3 * positions.len() {
            let seeded: Vec<[J; 3]> = positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        if 3 * index + axis == coordinate {
                            J::variable(row[axis], 0)
                        } else {
                            J::constant(row[axis])
                        }
                    })
                })
                .collect();
            let reference: Vec<f64> = (0..charges.len())
                .map(|atom| {
                    let seeded_charges: Vec<J> = charges
                        .iter()
                        .enumerate()
                        .map(|(index, &charge)| {
                            if index == atom {
                                J::variable(charge, 1)
                            } else {
                                J::constant(charge)
                            }
                        })
                        .collect();
                    direct_energy_jet(&request, &seeded, &numbers, &seeded_charges)
                        .expect("per-seed energy Jet")
                        .hessian()[0][1]
                })
                .collect();
            let shared =
                potential_geometry(&request, &positions, &numbers, &charges, coordinate, None)
                    .expect("shared potential geometry");
            // The row as the Hessian runs it: every coordinate starting from a
            // clone of ONE template filled at this base point.
            let templated = potential_geometry(
                &request,
                &positions,
                &numbers,
                &charges,
                coordinate,
                Some(&template),
            )
            .expect("templated potential geometry");
            assert_eq!(
                templated.len(),
                shared.len(),
                "coordinate {coordinate}: length"
            );
            for (atom, (x, y)) in shared.iter().zip(templated.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "coordinate {coordinate}, atom {atom}: without template {x:e} vs templated \
                     {y:e}"
                );
            }
            assert_eq!(
                shared.len(),
                reference.len(),
                "coordinate {coordinate}: length"
            );
            for (atom, (expected, actual)) in reference.iter().zip(shared.iter()).enumerate() {
                assert!(
                    expected.is_finite(),
                    "coordinate {coordinate}: non-finite reference"
                );
                largest = largest.max(expected.abs());
                assert_eq!(
                    expected.to_bits(),
                    actual.to_bits(),
                    "coordinate {coordinate}, atom {atom}: per-seed {expected:e} vs shared \
                     {actual:e}"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 3 * positions.len() * charges.len(), "entry count");
        assert!(
            largest > 1.0e-6,
            "the reference potential derivative is numerically zero ({largest:e})"
        );
        println!("potential_geometry: {compared} entries, |dv|max {largest:e}, 0 moved bits");
    }

    #[test]
    fn the_joint_charge_potential_jet_differentiates_the_full_energy() {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .unwrap();
        request.grid_size = 110;
        let (numbers, positions, charges) = water();
        type J = Jet<2, 4, 15>;
        let r: Vec<_> = positions
            .iter()
            .enumerate()
            .map(|(i, row)| {
                std::array::from_fn(|axis| {
                    J::seeded(
                        row[axis],
                        &[if i == 1 && axis == 0 { 1.0 } else { 0.0 }, 0.0],
                    )
                })
            })
            .collect();
        let q: Vec<_> = charges
            .iter()
            .enumerate()
            .map(|(i, &v)| J::seeded(v, &[0.0, if i == 0 { 1.0 } else { 0.0 }]))
            .collect();
        let energy = energy_jet(&request, &r, &numbers, &q, true).unwrap();
        let potential = charge_potential_jet(&request, &r, &numbers, &q).unwrap();
        let state = build_solvation_state(&request, &positions, &numbers).unwrap();
        let reference = state.charge_potential(&charges);
        for (p, expected) in potential.iter().zip(reference) {
            assert!((p.value() - expected).abs() < 2e-10);
        }
        for a in 0..=3 {
            for b in 0..=(3 - a) {
                let expected = energy.derivative(&[a, b + 1]).unwrap();
                let actual = potential[0].derivative(&[a, b]).unwrap();
                assert!(
                    (actual - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "potential derivative ({a},{b}): {actual:e} vs energy {expected:e}"
                );
            }
        }
    }

    /// HARD gate (audit the single normalization owner): the energy the SCF sees through
    /// `SolvationState::Cpcmx` IS the joint Jet functional every derivative is
    /// taken from, at order zero.
    ///
    /// The two are assembled by different code — the state composes the
    /// conductor core, the charge-space restoring coupling and the constants;
    /// the Jet runs the whole chain — and a term present in one but not the
    /// other (the empirical shift was such a term once) is invisible to every
    /// derivative gate, because those differentiate the Jet against itself.
    #[test]
    fn the_scf_state_energy_is_the_jet_functional_at_order_zero() {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("request");
        request.grid_size = 110;
        let (numbers, positions, charges) = water();
        let state = build_solvation_state(&request, &positions, &numbers).expect("state");
        let from_state = state.energy(&charges);

        type J = Jet<1, 1, 2>;
        let seeded: Vec<[J; 3]> = positions.iter().map(|row| row.map(J::constant)).collect();
        let seeded_charges: Vec<J> = charges.iter().map(|&charge| J::constant(charge)).collect();
        let from_jet = direct_energy_jet(&request, &seeded, &numbers, &seeded_charges)
            .expect("Jet functional")
            .value();
        let error = (from_state - from_jet).abs();
        println!("state {from_state:.12e} Eh, Jet {from_jet:.12e} Eh, |delta| {error:e}");
        assert!(
            from_state.abs() > 1.0e-4,
            "the solvation energy is numerically zero"
        );
        assert!(
            error <= 1.0e-10 * from_state.abs(),
            "the SCF state and the Jet functional disagree by {error:e} Eh"
        );
    }

    /// The charge-independent constants carry EVERY constant of the reference
    /// total: standard state, thermostatic leg, empirical shift, ring term.
    #[test]
    fn the_constants_carry_the_shift_and_the_thermostatic_leg() {
        let request =
            SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf)
                .expect("request");
        let options = options(&request).expect("options");
        let parameters = &options.inputs.parameters;
        let (numbers, positions, _) = water();
        let (_, rings) = cosmors::ring_atoms(&cosmors::bonds(
            &numbers,
            &positions
                .iter()
                .map(|row| row.map(|value| value * BOHR_TO_ANGSTROM))
                .collect::<Vec<_>>(),
        ));
        // The density and molar mass come from the same catalogue the request
        // read, so this checks the COMPOSITION of the constants, not the table.
        let catalogue = cosmors::SolventCatalogue::load(cosmors::data_directory(PARAMETERS))
            .expect("catalogue");
        let (_, density, mass) = catalogue.resolve("water").expect("water");
        let expected = cosmors::state_correction(density, mass, options.temperature)
            - parameters.eta * GAS_CONSTANT_J * JOULE_TO_KCAL * options.temperature
                / HARTREE_TO_KCAL
            + parameters.shift / HARTREE_TO_KCAL
            + parameters.omega * rings as f64 / HARTREE_TO_KCAL;
        let actual = charge_independent_terms(options, &positions, &numbers);
        assert!(
            (actual - expected).abs() <= 1.0e-12,
            "constants {actual:.12e} vs expected {expected:.12e} Eh"
        );
    }

    /// TIMING PROBE (not a gate): ONE pair of the CPCM-X frozen Hessian on
    /// benzene at the shipped grid, after a first pair has filled the value
    /// cache — the unit `frozen_hessian` repeats `nat(nat+1)/2` times — with
    /// its profile and the bit patterns of its 3 × 3 block, so two builds can
    /// be compared value for value. Run with `--ignored --nocapture
    /// --test-threads=1` (the profiler map is process-global).
    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_frozen_hessian_pair_benzene() {
        let molecule = crate::molecule::Molecule::from_xyz_file(
            "validation/oracle/parity_cases/benzene.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("benzene");
        let numbers: Vec<u8> = molecule
            .atoms()
            .iter()
            .map(|atom| atom.atomic_number)
            .collect();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let charges: Vec<f64> = numbers
            .iter()
            .map(|&z| if z == 1 { 0.12 } else { -0.12 })
            .collect();
        let dq = synthetic_charge_response(positions.len());
        let request = SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            CpcmxMode::SelfConsistent,
        )
        .expect("CPCM-X request");
        let base = std::sync::Arc::new(
            crate::solvation::cpcm::JetCavityBase::<6, 2, 28>::build(
                &request.model,
                &positions,
                &numbers,
                request.grid_size,
            )
            .expect("cavity base"),
        );
        let averaging = SigmaAveragingBase::build(
            &base,
            options(&request).expect("options").inputs.parameters.rav,
        )
        .expect("averaging base");
        let mut cache = crate::solvation::cpcm::JetSurfaceValueCache::new();
        frozen_hessian_pair(
            &request,
            &positions,
            &numbers,
            &charges,
            &dq,
            [0, 0],
            Terms::All,
            &mut cache,
            &base,
            &averaging,
        )
        .expect("warm-up pair");
        crate::profiler::reset_profile();
        let start = std::time::Instant::now();
        let block = frozen_hessian_pair(
            &request,
            &positions,
            &numbers,
            &charges,
            &dq,
            [0, 6],
            Terms::All,
            &mut cache,
            &base,
            &averaging,
        )
        .expect("probed pair");
        let wall = start.elapsed().as_secs_f64();
        if let Some(report) = crate::profiler::format_profile_report() {
            eprintln!(
                "---- ONE frozen-Hessian pair (benzene, grid {}) ----\n{report}",
                request.grid_size
            );
        }
        let bits: Vec<String> = block
            .iter()
            .flatten()
            .map(|value| format!("{:016x}", value.to_bits()))
            .collect();
        eprintln!(
            "FROZEN PAIR [benzene 0,6]: wall {wall:.2} s; block {}",
            bits.join(" ")
        );
        assert!(block.iter().flatten().all(|value| value.is_finite()));
    }
}
