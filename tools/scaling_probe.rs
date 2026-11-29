// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §12 (the scaling measurement gate): the scaling order is MEASURED, not claimed.
//!
//! This binary sweeps a family of self-generated fixtures over system size and
//! records, per stage, the wall time (median of `--repeats`), the process CPU
//! time (user+sys), the peak resident set, and the AO count. It then fits
//! `log(t) = a + p*log(N)` by least squares over the sizes and prints the
//! EMPIRICAL exponent `p` with the fit residual, plus the same fit on peak
//! memory. Nothing here asserts a target: the number that comes out is the
//! measurement, and `docs/development.md#performance-and-measurement-records` is where it is compared against the
//! design §12 targets.
//!
//! No external geometry files are read — the fixtures are built in-process so
//! the probe is reproducible from a bare checkout:
//!   * molecular: a water cluster on a cubic lattice, RIGID monomers (the
//!     bit-parity water geometry) with a deterministic per-molecule random
//!     orientation and centre jitter. Rigid monomers are what make the
//!     energy-per-monomer converge with N, which is the physical sanity check
//!     `tests/scaling_smoke.rs` leans on;
//!   * periodic: a rocksalt NaCl cell replicated `n x n x n` through
//!     `gxtb_rs::periodic::supercell` and evaluated at Gamma — the 2-atom
//!     primitive cell by default (2, 16, 54, 128 atoms), the 8-atom cubic cell
//!     under `--nacl-conventional`.
//!
//! Usage:
//! ```text
//! cargo run --release --example scaling_probe -- \
//!     [--sizes 32,64,128,256] [--stages scf,gradient,hessian,stress,raman] \
//!     [--periodic] [--repeats 3] [--json out.json] \
//!     [--seed N] [--parameters DIR] [--buffer-budget-gib 2.0]
//! ```
//!
//! In molecular mode `--sizes` are REQUESTED atom counts (rounded down to a
//! whole number of water molecules); in `--periodic` mode they are the
//! replication factors `n` of the `n x n x n` supercell.
//!
//! Timings are end-to-end per stage and therefore NESTED: `gradient` includes
//! its own SCF, `stress` and `hessian` likewise. That is deliberate — the
//! caller-visible cost of asking for a gradient is the whole pipeline, and a
//! difference of nested totals would be dominated by SCF-iteration noise.
//!
//! CPU time and peak RSS come from `/proc/self/stat` and `/proc/self/status`
//! and are therefore Linux-only; on every other platform they are reported as
//! unavailable and the memory fit is omitted.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gxtb_rs::error::{GxtbError, Result};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

// ---------------------------------------------------------------------------
// Fixture constants
// ---------------------------------------------------------------------------

/// Rigid water monomer in bohr — the same geometry the bit-parity fixtures
/// pin, so the probe's smallest cluster reproduces a known-good SCF.
const WATER_MONOMER_BOHR: [(u8, [f64; 3]); 3] = [
    (8, [0.0, 0.0, -0.143225]),
    (1, [0.0, 1.489554, 1.136548]),
    (1, [0.0, -1.489554, 1.136548]),
];

/// Cubic grid spacing of the water cluster (bohr). At 6.5 bohr = 3.44 A the
/// closest intermolecular contact after jitter stays above ~2 A, so the
/// cluster is dense enough for cutoffs and neighbour lists to matter without
/// putting the SCF into a pathological regime.
const WATER_SPACING_BOHR: f64 = 6.5;

/// Maximum per-molecule centre displacement (bohr) applied on top of the grid.
const WATER_JITTER_BOHR: f64 = 0.25;

/// Conventional rocksalt lattice constant, a = 5.6402 A in bohr.
const NACL_LATTICE_BOHR: f64 = 10.658_6;

/// 8-atom CONVENTIONAL (cubic) NaCl cell in fractional coordinates. Opt-in via
/// `--nacl-conventional`: it quadruples the formula units per replication step,
/// so `n = 3` is already 216 atoms / 1404 AO.
const NACL_CONVENTIONAL_FRACTIONAL: [(u8, [f64; 3]); 8] = [
    (11, [0.0, 0.0, 0.0]),
    (11, [0.0, 0.5, 0.5]),
    (11, [0.5, 0.0, 0.5]),
    (11, [0.5, 0.5, 0.0]),
    (17, [0.5, 0.5, 0.5]),
    (17, [0.5, 0.0, 0.0]),
    (17, [0.0, 0.5, 0.0]),
    (17, [0.0, 0.0, 0.5]),
];

/// How many `nao x nao` derivative-buffer FAMILIES a stage with
/// `include_derivative_buffers = true` keeps live at once
/// (`overlap_derivatives`, `h0_scaled_overlap_derivatives`,
/// `h0_anisotropy_derivatives`,
/// `mfx_overlap_derivatives`, `ofx_dual_density_derivatives`,
/// `ofx_lambda_derivatives`, ... — design §12 (response caching and streaming (iv)) is the item that removes
/// them). CALIBRATED, not guessed: the gradient stage's measured `VmHWM`
/// increment over its own SCF is 370 MiB at (63 atoms, nao 126) and 2957 MiB
/// at (126 atoms, nao 252), i.e. 15.4 and 16.4 times the `3*nat*nao^2*8`
/// base — see `docs/development.md#performance-and-measurement-records`.
const DERIVATIVE_BUFFER_FAMILIES: usize = 16;

/// Extra factor for the analytic Hessian, which carries the second-derivative
/// and CPSCF right-hand-side buffers on top of the first-derivative families.
const HESSIAN_BUFFER_FACTOR: usize = 2;

/// Extra `3N × nao²` families the analytic Raman assembly holds live ON TOP of
/// the state's own derivative buffers.
///
/// COUNTED, not calibrated (unlike [`DERIVATIVE_BUFFER_FAMILIES`]): they are
/// the four named objects `analytic_raman_tensor` builds and keeps for the
/// whole `3N × 9` assembly loop — the `F_R` columns
/// (`analytic_fock_geometry_derivatives_for`) and the three field-geometry
/// frozen Focks `F^{(F_γ R)}`, one per Cartesian field axis. `∂S/∂R` is NOT
/// counted here: it is borrowed from the state, whose own families the
/// [`DERIVATIVE_BUFFER_FAMILIES`] term already covers.
const RAMAN_EXTRA_BUFFER_FAMILIES: usize = 4;

/// Default cap on the estimated derivative-buffer footprint of one stage.
/// This is a guard against the OOM killer, not a measurement: it is applied
/// BEFORE the stage runs, and an over-estimate costs a skipped data point
/// while an under-estimate costs the machine.
const DEFAULT_BUFFER_BUDGET_GIB: f64 = 2.0;

/// Default deterministic seed for the cluster jitter/orientation.
const DEFAULT_SEED: u64 = 20_260_902;

/// Strain step handed to `periodic_stress` for the configurations that fall
/// back to its finite-difference branch (the production default is analytic,
/// so this is only a safety value).
const STRESS_FD_STEP: f64 = 1.0e-3;

// ---------------------------------------------------------------------------
// Deterministic pseudo-random source
// ---------------------------------------------------------------------------

/// A 64-bit LCG with a splitmix-style output mix. Deterministic across
/// platforms (pure integer arithmetic), which is what makes a probe run
/// reproducible from the seed alone.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }

    /// Uniform on `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform on `[-amplitude, amplitude)`.
    fn symmetric(&mut self, amplitude: f64) -> f64 {
        (2.0 * self.unit() - 1.0) * amplitude
    }
}

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------

/// One measurable pipeline. The declaration order IS the execution order: the
/// cheap stages run first so the AO count (and with it the Hessian memory
/// estimate) is known before the expensive ones are attempted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// `generate_scf_state` alone: the SCF to convergence, no assembly.
    Scf,
    /// `calculate_with_generated_scf` with derivative buffers: SCF + analytic
    /// energy/gradient assembly.
    Gradient,
    /// `periodic_stress` (periodic fixtures only).
    Stress,
    /// `static_polarizability`: SCF + three CPSCF field solves.
    Polarizability,
    /// `analytic_raman_tensor`: SCF + the 9 field solves + the `3N`-coordinate
    /// `2n+1` Hellmann–Feynman assembly. MOLECULAR only.
    ///
    /// This is the stage that exercises the frozen-object assembly loop the
    /// hardest — `3N × 9` tuples — so it is where design §12 (response caching and streaming (iv))'s "no
    /// `O(3N · nao²)` copying" is visible in wall time rather than in peak RSS
    /// (the frozen matrices were dropped as they went, so the copies never
    /// showed up as residency; they showed up as memcpy).
    Raman,
    /// `analytic_hessian`.
    Hessian,
}

impl Stage {
    /// Every stage, in execution order.
    pub const ALL: [Stage; 6] = [
        Stage::Scf,
        Stage::Gradient,
        Stage::Stress,
        Stage::Polarizability,
        Stage::Raman,
        Stage::Hessian,
    ];

    /// The lowercase CLI/JSON name.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Scf => "scf",
            Stage::Gradient => "gradient",
            Stage::Stress => "stress",
            Stage::Polarizability => "polarizability",
            Stage::Raman => "raman",
            Stage::Hessian => "hessian",
        }
    }

    /// What the stage's headline scalar means, for the report and the JSON.
    pub fn scalar_name(self) -> &'static str {
        match self {
            Stage::Scf => "scf_electronic_energy_eh",
            Stage::Gradient => "total_energy_eh",
            Stage::Stress => "max_abs_stress_eh_per_bohr3",
            Stage::Polarizability => "isotropic_polarizability_bohr3",
            Stage::Raman => "max_abs_dalpha_dr_bohr2",
            Stage::Hessian => "max_abs_hessian_eh_per_bohr2",
        }
    }

    /// Parse one CLI stage name.
    pub fn parse(text: &str) -> Result<Stage> {
        Stage::ALL
            .into_iter()
            .find(|stage| stage.name() == text)
            .ok_or_else(|| {
                let names: Vec<&str> = Stage::ALL.iter().map(|stage| stage.name()).collect();
                GxtbError::InvalidInput(format!(
                    "unknown stage '{text}'; known stages: {}",
                    names.join(", ")
                ))
            })
    }
}

/// Whether a stage produced a number, was deliberately not attempted, or blew
/// up. A `Failed` stage is never silently dropped: it is printed, written to
/// the JSON, and makes the binary exit non-zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageStatus {
    Measured,
    Skipped(String),
    Failed(String),
}

impl StageStatus {
    /// The JSON/report keyword.
    pub fn keyword(&self) -> &'static str {
        match self {
            StageStatus::Measured => "measured",
            StageStatus::Skipped(_) => "skipped",
            StageStatus::Failed(_) => "failed",
        }
    }

    /// The human-readable reason, when there is one.
    pub fn reason(&self) -> Option<&str> {
        match self {
            StageStatus::Measured => None,
            StageStatus::Skipped(reason) | StageStatus::Failed(reason) => Some(reason.as_str()),
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration and report
// ---------------------------------------------------------------------------

/// Everything `run_probe` needs. Construct with `ProbeConfig::default()` and
/// override fields, so adding a knob does not break callers.
#[derive(Clone, Debug)]
pub struct ProbeConfig {
    /// Molecular: requested atom counts. Periodic: replication factors `n`.
    pub sizes: Vec<usize>,
    /// Stages to measure (deduplicated and reordered into `Stage::ALL` order).
    pub stages: Vec<Stage>,
    /// Periodic NaCl supercells instead of molecular water clusters.
    pub periodic: bool,
    /// Replicate the 8-atom CONVENTIONAL rocksalt cell instead of the 2-atom
    /// primitive one. Periodic mode only.
    pub nacl_conventional_cell: bool,
    /// Run the gradient stage through the STREAMED periodic route (design §12
    /// Response caching and streaming(iv), `gxtb_rs::calculator::streamed_periodic_gradient`), which
    /// never materializes the band derivative families. Periodic mode only;
    /// the point of the switch is to measure the peak RSS of the two routes
    /// on the same fixture with the same harness.
    pub streamed_gradient: bool,
    /// Timed repetitions per (size, stage); the reported wall time is their median.
    pub repeats: usize,
    /// Seed of the cluster jitter/orientation.
    pub seed: u64,
    /// Parameter directory (`data/parameters` in a checkout).
    pub parameters_path: PathBuf,
    /// Cap on the ESTIMATED per-stage derivative-buffer footprint, in bytes.
    pub buffer_budget_bytes: u64,
    /// Print a per-size progress line to stderr while measuring.
    pub verbose: bool,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            sizes: vec![32, 64, 128, 256],
            stages: vec![Stage::Scf, Stage::Gradient],
            periodic: false,
            nacl_conventional_cell: false,
            streamed_gradient: false,
            repeats: 3,
            seed: DEFAULT_SEED,
            parameters_path: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/parameters"),
            buffer_budget_bytes: (DEFAULT_BUFFER_BUDGET_GIB * (1u64 << 30) as f64) as u64,
            verbose: true,
        }
    }
}

impl ProbeConfig {
    /// Reject a configuration that cannot produce a fit before any SCF runs.
    fn validate(&self) -> Result<()> {
        if self.repeats == 0 {
            return Err(GxtbError::InvalidInput(
                "--repeats must be at least 1".to_string(),
            ));
        }
        if self.stages.is_empty() {
            return Err(GxtbError::InvalidInput(
                "at least one --stages entry is required".to_string(),
            ));
        }
        if self.sizes.len() < 2 {
            return Err(GxtbError::InvalidInput(
                "a scaling exponent needs at least two --sizes".to_string(),
            ));
        }
        if self.sizes.contains(&0) {
            return Err(GxtbError::InvalidInput(
                "every --sizes entry must be positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Sizes, sorted ascending and deduplicated. Ascending order is load-bearing
    /// for the peak-RSS fit: `VmHWM` is a process-wide high-water mark, so the
    /// value recorded at each size is only interpretable if the largest system
    /// so far is that size.
    fn ordered_sizes(&self) -> Vec<usize> {
        let set: BTreeSet<usize> = self.sizes.iter().copied().collect();
        set.into_iter().collect()
    }

    /// Requested stages in `Stage::ALL` order, deduplicated.
    fn ordered_stages(&self) -> Vec<Stage> {
        let set: BTreeSet<Stage> = self.stages.iter().copied().collect();
        Stage::ALL
            .into_iter()
            .filter(|stage| set.contains(stage))
            .collect()
    }
}

/// One timed stage at one size.
#[derive(Clone, Debug)]
pub struct StageMeasurement {
    pub stage: Stage,
    pub status: StageStatus,
    /// Wall time of each repeat, seconds.
    pub wall_seconds: Vec<f64>,
    /// Median of `wall_seconds`.
    pub wall_median_seconds: Option<f64>,
    /// Fastest repeat — the least contaminated by a co-tenant on a loaded box.
    pub wall_min_seconds: Option<f64>,
    /// Process CPU time (user+sys) consumed by each repeat, seconds. Linux only.
    pub cpu_seconds: Vec<f64>,
    /// Median of `cpu_seconds`.
    pub cpu_median_seconds: Option<f64>,
    /// `VmHWM` right after the stage, KiB. Linux only. Stage-local when
    /// `ProbeReport::peak_rss_is_stage_local`, cumulative otherwise.
    pub vm_hwm_kib: Option<u64>,
    /// The stage's headline number, named by `Stage::scalar_name`.
    pub scalar: Option<f64>,
}

impl StageMeasurement {
    fn empty(stage: Stage, status: StageStatus) -> Self {
        Self {
            stage,
            status,
            wall_seconds: Vec::new(),
            wall_median_seconds: None,
            wall_min_seconds: None,
            cpu_seconds: Vec::new(),
            cpu_median_seconds: None,
            vm_hwm_kib: None,
            scalar: None,
        }
    }
}

/// Everything measured at one system size.
#[derive(Clone, Debug)]
pub struct SizePoint {
    /// The `--sizes` entry this point came from.
    pub requested: usize,
    /// Actual atoms in the fixture.
    pub atoms: usize,
    /// Formula units (water molecules, or 8-atom NaCl cells).
    pub units: usize,
    /// What one unit is, for the report.
    pub unit_name: &'static str,
    /// Supercell replication, periodic mode only.
    pub replication: Option<[usize; 3]>,
    /// Converged AO count, once any stage has run an SCF.
    pub ao_count: Option<usize>,
    /// Per-stage measurements, in `Stage::ALL` order.
    pub stages: Vec<StageMeasurement>,
    /// Process `VmHWM` after this size finished, KiB. Linux only.
    pub vm_hwm_kib: Option<u64>,
    /// Process `VmRSS` after this size finished, KiB. Linux only.
    pub vm_rss_kib: Option<u64>,
}

impl SizePoint {
    /// The measurement for one stage, if it was requested.
    pub fn stage(&self, stage: Stage) -> Option<&StageMeasurement> {
        self.stages.iter().find(|entry| entry.stage == stage)
    }
}

/// A least-squares fit of `log(y) = log(A) + p*log(x)`.
#[derive(Clone, Copy, Debug)]
pub struct PowerLawFit {
    /// The empirical exponent `p`.
    pub exponent: f64,
    /// `log(A)` — the natural-log intercept.
    pub log_prefactor: f64,
    /// RMS of the residuals in natural-log space (dimensionless).
    pub rms_log_residual: f64,
    /// Coefficient of determination of the log-log fit.
    pub r_squared: f64,
    /// Number of points the fit used.
    pub points: usize,
}

/// The fits for one stage, plus the points they were built from.
#[derive(Clone, Debug)]
pub struct StageFit {
    pub stage: Stage,
    /// Atom counts that entered the fits.
    pub atoms: Vec<f64>,
    /// Median wall times that entered the time fit, seconds.
    pub wall_median_seconds: Vec<f64>,
    /// Peak RSS that entered the memory fit, KiB.
    pub peak_rss_kib: Vec<f64>,
    /// Time exponent. `None` when fewer than two usable points survived.
    pub time_fit: Option<PowerLawFit>,
    /// Memory exponent of this stage's peak RSS.
    pub memory_fit: Option<PowerLawFit>,
}

/// The whole sweep.
#[derive(Clone, Debug)]
pub struct ProbeReport {
    /// Fixture family, for the report header.
    pub fixture: String,
    pub periodic: bool,
    pub repeats: usize,
    pub seed: u64,
    /// Requested stages in execution order.
    pub stages: Vec<Stage>,
    pub points: Vec<SizePoint>,
    /// Per-stage time and memory fits, in execution order.
    pub fits: Vec<StageFit>,
    /// Fit of the CUMULATIVE process peak RSS against atom count. `None` off Linux.
    pub process_memory_fit: Option<PowerLawFit>,
    /// True when `/proc/self/{stat,status}` were readable.
    pub resource_metrics_available: bool,
    /// True when `VmHWM` could be reset between stages, making every per-stage
    /// `vm_hwm_kib` the peak OF THAT STAGE rather than a running maximum.
    pub peak_rss_is_stage_local: bool,
}

impl ProbeReport {
    /// The fits for one stage, if that stage was requested.
    pub fn fit(&self, stage: Stage) -> Option<&StageFit> {
        self.fits.iter().find(|entry| entry.stage == stage)
    }

    /// Every stage that ended in `StageStatus::Failed`, as
    /// `(atoms, stage, reason)`.
    pub fn failures(&self) -> Vec<(usize, Stage, String)> {
        let mut out = Vec::new();
        for point in &self.points {
            for measurement in &point.stages {
                if let StageStatus::Failed(reason) = &measurement.status {
                    out.push((point.atoms, measurement.stage, reason.clone()));
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A generated system plus the bookkeeping the report needs.
pub struct Fixture {
    pub molecule: Molecule,
    pub units: usize,
    pub unit_name: &'static str,
    pub replication: Option<[usize; 3]>,
}

/// Rotate `v` by `theta` about x, then by `phi` about z.
fn rotate(v: [f64; 3], theta: f64, phi: f64) -> [f64; 3] {
    let (sin_t, cos_t) = theta.sin_cos();
    let (sin_p, cos_p) = phi.sin_cos();
    let y = v[1] * cos_t - v[2] * sin_t;
    let z = v[1] * sin_t + v[2] * cos_t;
    let x = v[0];
    [x * cos_p - y * sin_p, x * sin_p + y * cos_p, z]
}

/// The smallest `s` with `s^3 >= count`.
fn cube_side(count: usize) -> usize {
    let mut side = 1usize;
    while side * side * side < count {
        side += 1;
    }
    side
}

/// A compact cluster of `molecules` RIGID water monomers on a cubic grid, each
/// randomly oriented and jittered off its grid point by a deterministic
/// pseudo-random amount seeded by `seed`.
///
/// Rigid monomers are the point: the intramolecular energy per monomer is then
/// exactly size-independent, so `E/N` converges to the bulk-cluster value and a
/// smoke test can assert that convergence without a reference number.
pub fn water_cluster(molecules: usize, seed: u64) -> Result<Molecule> {
    if molecules == 0 {
        return Err(GxtbError::InvalidInput(
            "a water cluster needs at least one molecule".to_string(),
        ));
    }
    let side = cube_side(molecules);
    let offset = 0.5 * (side as f64 - 1.0) * WATER_SPACING_BOHR;
    let mut rng = Lcg::new(seed);
    let mut atoms = Vec::with_capacity(3 * molecules);
    let mut placed = 0usize;
    'grid: for i in 0..side {
        for j in 0..side {
            for k in 0..side {
                if placed == molecules {
                    break 'grid;
                }
                let theta = rng.unit() * std::f64::consts::PI;
                let phi = rng.unit() * std::f64::consts::TAU;
                let centre = [
                    i as f64 * WATER_SPACING_BOHR - offset + rng.symmetric(WATER_JITTER_BOHR),
                    j as f64 * WATER_SPACING_BOHR - offset + rng.symmetric(WATER_JITTER_BOHR),
                    k as f64 * WATER_SPACING_BOHR - offset + rng.symmetric(WATER_JITTER_BOHR),
                ];
                for (atomic_number, position) in WATER_MONOMER_BOHR {
                    let rotated = rotate(position, theta, phi);
                    atoms.push(Atom {
                        atomic_number,
                        position: [
                            rotated[0] + centre[0],
                            rotated[1] + centre[1],
                            rotated[2] + centre[2],
                        ],
                    });
                }
                placed += 1;
            }
        }
    }
    Molecule::new(atoms, 0)
}

/// The 8-atom conventional (cubic) rocksalt NaCl cell.
pub fn nacl_conventional_cell() -> Result<Molecule> {
    let a = NACL_LATTICE_BOHR;
    let atoms = NACL_CONVENTIONAL_FRACTIONAL
        .into_iter()
        .map(|(atomic_number, fractional)| Atom {
            atomic_number,
            position: [a * fractional[0], a * fractional[1], a * fractional[2]],
        })
        .collect();
    let lattice = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])?;
    Ok(Molecule::new(atoms, 0)?.with_cell(lattice))
}

/// The 2-atom PRIMITIVE rocksalt cell: the fcc lattice `a/2 * {(0,1,1),
/// (1,0,1), (1,1,0)}` with Na at the origin and Cl at the octahedral site
/// `(a/2, a/2, a/2)` (the same site as the textbook `(a/2, 0, 0)`, which differs
/// from it by the lattice vector `a/2 (0,1,1)`).
///
/// This is the default periodic fixture because it is what makes the size
/// ladder useful: `n x n x n` gives 2, 16, 54, 128, 250 atoms, where the
/// conventional cell jumps 8, 64, 216 and lands the third point beyond what a
/// Gamma-point supercell run can afford.
pub fn nacl_primitive_cell() -> Result<Molecule> {
    let h = 0.5 * NACL_LATTICE_BOHR;
    let atoms = vec![
        Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 17,
            position: [h, h, h],
        },
    ];
    let lattice = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?;
    Ok(Molecule::new(atoms, 0)?.with_cell(lattice))
}

/// `n x n x n` replication of a rocksalt NaCl cell: `2*n^3` atoms from the
/// primitive cell, `8*n^3` from the conventional one.
pub fn nacl_supercell(n: usize, conventional: bool) -> Result<Molecule> {
    if n == 0 {
        return Err(GxtbError::InvalidInput(
            "a NaCl supercell needs a positive replication factor".to_string(),
        ));
    }
    let cell = if conventional {
        nacl_conventional_cell()?
    } else {
        nacl_primitive_cell()?
    };
    gxtb_rs::periodic::supercell(&cell, [n, n, n])
}

/// Build the fixture for one `--sizes` entry.
pub fn build_fixture(config: &ProbeConfig, size: usize) -> Result<Fixture> {
    if config.periodic {
        let molecule = nacl_supercell(size, config.nacl_conventional_cell)?;
        Ok(Fixture {
            molecule,
            units: size * size * size,
            unit_name: "NaCl cells",
            replication: Some([size, size, size]),
        })
    } else {
        // `size` is a requested ATOM count; a water cluster can only realize
        // multiples of three, so round down (never to zero).
        let molecules = (size / WATER_MONOMER_BOHR.len()).max(1);
        Ok(Fixture {
            molecule: water_cluster(molecules, config.seed)?,
            units: molecules,
            unit_name: "waters",
            replication: None,
        })
    }
}

// ---------------------------------------------------------------------------
// Linux resource metrics
// ---------------------------------------------------------------------------

/// Kernel clock ticks per second. `sysconf(_SC_CLK_TCK)` is 100 on every Linux
/// ABI this crate builds for and the crate takes no libc dependency, so the
/// value is pinned here rather than probed. It only scales the CPU column; the
/// exponent fit is on wall time and is unaffected.
#[cfg(target_os = "linux")]
const USER_HZ: f64 = 100.0;

/// One `VmXxx` field of `/proc/self/status`, in KiB.
#[cfg(target_os = "linux")]
fn read_status_kib(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(key) else {
            continue;
        };
        let Some(rest) = rest.strip_prefix(':') else {
            continue;
        };
        return rest.split_whitespace().next()?.parse().ok();
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn read_status_kib(_key: &str) -> Option<u64> {
    None
}

/// Process CPU seconds (user+sys, all threads) from `/proc/self/stat`.
#[cfg(target_os = "linux")]
fn read_cpu_seconds() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    // `comm` is parenthesized and may itself contain spaces and parens, so the
    // field split has to start after the LAST ')'.
    let tail = text.get(text.rfind(')')? + 1..)?;
    let fields: Vec<&str> = tail.split_whitespace().collect();
    // After that ')' the first field is `state` (stat field 3), so stat field
    // `n` sits at index `n - 3`: utime = 14 -> 11, stime = 15 -> 12.
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some((utime + stime) as f64 / USER_HZ)
}

#[cfg(not(target_os = "linux"))]
fn read_cpu_seconds() -> Option<f64> {
    None
}

/// Reset the kernel's `VmHWM` counter to the CURRENT resident set, so the next
/// reading is the peak of one stage rather than of the whole process history.
///
/// `echo 5 > /proc/self/clear_refs` is `CLEAR_REFS_MM_HIWATER_RSS`. Returns
/// whether it worked; when it does not (older kernel, restricted `/proc`) the
/// caller keeps the cumulative reading, which is still an upper bound — it is
/// reported as such rather than passed off as a per-stage peak.
#[cfg(target_os = "linux")]
fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5\n").is_ok()
}

#[cfg(not(target_os = "linux"))]
fn reset_peak_rss() -> bool {
    false
}

/// Peak resident set of the process since the last `reset_peak_rss`, KiB.
pub fn peak_rss_kib() -> Option<u64> {
    read_status_kib("VmHWM")
}

/// Current resident set, KiB.
pub fn current_rss_kib() -> Option<u64> {
    read_status_kib("VmRSS")
}

/// Whether the `/proc` metrics are readable here.
pub fn resource_metrics_available() -> bool {
    peak_rss_kib().is_some() && read_cpu_seconds().is_some()
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

/// Median of a non-empty sample (mean of the two central values when even).
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(0.5 * (sorted[mid - 1] + sorted[mid]))
    } else {
        Some(sorted[mid])
    }
}

/// Least-squares fit of `log(y) = log(A) + p*log(x)`.
///
/// Returns `None` unless at least two points survive the finiteness and
/// positivity filter AND the surviving abscissae are not all equal — a fit
/// through a single distinct `x` has no exponent, and returning a NaN there
/// would look like a measurement.
pub fn fit_power_law(x: &[f64], y: &[f64]) -> Option<PowerLawFit> {
    let pairs: Vec<(f64, f64)> = x
        .iter()
        .zip(y)
        .filter(|(a, b)| a.is_finite() && b.is_finite() && **a > 0.0 && **b > 0.0)
        .map(|(a, b)| (a.ln(), b.ln()))
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    let n = pairs.len() as f64;
    let mean_x = pairs.iter().map(|(a, _)| *a).sum::<f64>() / n;
    let mean_y = pairs.iter().map(|(_, b)| *b).sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (a, b) in &pairs {
        let dx = a - mean_x;
        let dy = b - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if !(sxx > 0.0) {
        return None;
    }
    let exponent = sxy / sxx;
    let log_prefactor = mean_y - exponent * mean_x;
    let mut ssres = 0.0;
    for (a, b) in &pairs {
        let residual = b - (log_prefactor + exponent * a);
        ssres += residual * residual;
    }
    let r_squared = if syy > 0.0 { 1.0 - ssres / syy } else { 1.0 };
    Some(PowerLawFit {
        exponent,
        log_prefactor,
        rms_log_residual: (ssres / n).sqrt(),
        r_squared,
        points: pairs.len(),
    })
}

// ---------------------------------------------------------------------------
// The sweep
// ---------------------------------------------------------------------------

/// Base SCF options shared by every stage.
/// `--matrix-free-ewald`: set once at argument-parse time and read by every
/// stage's option builder. A process-wide switch rather than a threaded
/// parameter because it must reach the option builder unchanged from every
/// stage without rewriting their signatures — the probe runs one configuration
/// per process, so there is nothing to interleave.
static MATRIX_FREE_EWALD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn base_scf_options(derivative_buffers: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = derivative_buffers;
    options.periodic_matrix_free_ewald =
        MATRIX_FREE_EWALD.load(std::sync::atomic::Ordering::Relaxed);
    options
}

/// Estimated live footprint of a stage's `nao^2` derivative buffers, bytes:
/// `families * 3*nat` matrices of `nao^2` doubles, plus the `3*nat x 3*nat`
/// Hessian for the stage that builds one.
pub fn derivative_buffer_bytes(stage: Stage, atoms: usize, ao_count: usize, streamed: bool) -> u64 {
    let families = match stage {
        Stage::Scf | Stage::Polarizability => return 0,
        // design §12 (response caching and streaming (iv)): the streamed route holds one adjoint per family
        // (O(nao^2), a few matrices) and no 3N-long table at all, so the
        // budget guard has nothing 3N-sized to estimate.
        Stage::Gradient if streamed => return 0,
        Stage::Gradient | Stage::Stress => DERIVATIVE_BUFFER_FAMILIES,
        Stage::Raman => DERIVATIVE_BUFFER_FAMILIES + RAMAN_EXTRA_BUFFER_FAMILIES,
        Stage::Hessian => DERIVATIVE_BUFFER_FAMILIES * HESSIAN_BUFFER_FACTOR,
    } as u64;
    let coordinates = (3 * atoms) as u64;
    let nao = ao_count as u64;
    families * coordinates * nao * nao * 8 + coordinates * coordinates * 8
}

/// Run one stage once and return its headline scalar plus the AO count when the
/// stage happens to expose one.
fn run_stage_once(
    calculator: &GxtbCalculator,
    fixture: &Fixture,
    stage: Stage,
    streamed_gradient: bool,
) -> Result<(Option<f64>, Option<usize>)> {
    let molecule = &fixture.molecule;
    match stage {
        Stage::Scf => {
            let generated = calculator.generate_scf_state(molecule, base_scf_options(false))?;
            Ok((
                Some(generated.scf.energy_electronic),
                Some(generated.ao_count),
            ))
        }
        Stage::Gradient if streamed_gradient => {
            let (result, generated, _report) = gxtb_rs::calculator::streamed_periodic_gradient(
                calculator,
                molecule,
                base_scf_options(true),
            )?;
            Ok((Some(result.energy.total()), Some(generated.ao_count)))
        }
        Stage::Gradient => {
            let (result, generated) =
                calculator.calculate_with_generated_state(molecule, base_scf_options(true))?;
            Ok((Some(result.energy.total()), Some(generated.ao_count)))
        }
        Stage::Stress => {
            let stress = gxtb_rs::periodic_stress(
                calculator,
                molecule,
                &base_scf_options(true),
                STRESS_FD_STEP,
            )?;
            let peak = stress
                .iter()
                .flatten()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            Ok((Some(peak), None))
        }
        Stage::Polarizability => {
            let alpha =
                gxtb_rs::static_polarizability(calculator, molecule, &base_scf_options(false))?;
            Ok((Some(alpha.isotropic()), None))
        }
        Stage::Raman => {
            // `analytic_raman_tensor` turns the derivative buffers on itself,
            // so the stage is handed the plain options — the same call a
            // caller asking for dα/dR makes.
            let raman = gxtb_rs::response::analytic_raman_tensor(
                calculator,
                molecule,
                &base_scf_options(false),
            )?;
            let peak = raman
                .dalpha_dr
                .iter()
                .flatten()
                .flatten()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            Ok((Some(peak), None))
        }
        Stage::Hessian => {
            let hessian = gxtb_rs::analytic_hessian(calculator, molecule, &base_scf_options(true))?;
            let mut peak = 0.0_f64;
            for row in 0..hessian.nrows() {
                for col in 0..hessian.ncols() {
                    peak = peak.max(hessian[(row, col)].abs());
                }
            }
            Ok((Some(peak), None))
        }
    }
}

/// Decide, before spending an SCF on it, whether a stage can run at this size.
fn stage_precondition(
    config: &ProbeConfig,
    stage: Stage,
    atoms: usize,
    ao_count: Option<usize>,
) -> std::result::Result<(), String> {
    match stage {
        Stage::Stress if !config.periodic => {
            Err("the stress tensor is defined only for a periodic cell (pass --periodic)".into())
        }
        Stage::Polarizability if config.periodic => Err(
            "the static polarizability path is molecular; a periodic cell has no \
                 finite dipole operator here"
                .into(),
        ),
        Stage::Raman if config.periodic => Err("the analytic Raman tensor is molecular \
             (it differentiates the static polarizability, which needs the finite dipole \
             operator a periodic cell does not have)"
            .into()),
        Stage::Gradient | Stage::Stress | Stage::Raman | Stage::Hessian => {
            let Some(nao) = ao_count else {
                return Err(format!(
                    "the AO count is unknown, so the {} memory estimate cannot be formed \
                     (request the scf stage alongside it)",
                    stage.name()
                ));
            };
            let bytes = derivative_buffer_bytes(stage, atoms, nao, config.streamed_gradient);
            if bytes > config.buffer_budget_bytes {
                Err(format!(
                    "estimated {:.2} GiB of nao^2 derivative buffers (3*{atoms} coordinates \
                     x {nao}^2 doubles) exceeds the {:.2} GiB budget",
                    bytes as f64 / (1u64 << 30) as f64,
                    config.buffer_budget_bytes as f64 / (1u64 << 30) as f64,
                ))
            } else {
                Ok(())
            }
        }
        Stage::Scf | Stage::Polarizability => Ok(()),
    }
}

/// Sweep every size and stage and fit the exponents.
pub fn run_probe(config: &ProbeConfig) -> Result<ProbeReport> {
    config.validate()?;
    let sizes = config.ordered_sizes();
    let stages = config.ordered_stages();
    let store = ParameterStore::from_path(&config.parameters_path)?;
    let calculator = GxtbCalculator::new(store);

    let mut points = Vec::with_capacity(sizes.len());
    let mut stage_local_peak = resource_metrics_available();
    // Tracked by hand because `reset_peak_rss` deliberately destroys the
    // kernel's running maximum; without this the process-wide fit would report
    // whatever the last stage happened to touch.
    let mut process_peak_kib = peak_rss_kib();
    for &size in &sizes {
        let fixture = build_fixture(config, size)?;
        let atoms = fixture.molecule.len();
        if config.verbose {
            eprintln!(
                "[scaling_probe] size {size} -> {atoms} atoms ({} {})",
                fixture.units, fixture.unit_name
            );
        }
        let mut ao_count: Option<usize> = None;
        let mut measurements = Vec::with_capacity(stages.len());
        for &stage in &stages {
            if let Err(reason) = stage_precondition(config, stage, atoms, ao_count) {
                if config.verbose {
                    eprintln!("[scaling_probe]   {}: skipped ({reason})", stage.name());
                }
                measurements.push(StageMeasurement::empty(stage, StageStatus::Skipped(reason)));
                continue;
            }
            let mut walls = Vec::with_capacity(config.repeats);
            let mut cpus = Vec::with_capacity(config.repeats);
            let mut scalar = None;
            let mut failure = None;
            // Make the reading that follows the peak of THIS stage. When the
            // kernel refuses, the reading stays cumulative and the report says
            // so rather than mislabelling it.
            stage_local_peak &= reset_peak_rss();
            for _ in 0..config.repeats {
                let cpu_before = read_cpu_seconds();
                let started = Instant::now();
                match run_stage_once(&calculator, &fixture, stage, config.streamed_gradient) {
                    Ok((value, nao)) => {
                        walls.push(started.elapsed().as_secs_f64());
                        if let (Some(before), Some(after)) = (cpu_before, read_cpu_seconds()) {
                            cpus.push(after - before);
                        }
                        scalar = value;
                        if let Some(nao) = nao {
                            ao_count = Some(nao);
                        }
                    }
                    Err(error) => {
                        failure = Some(error.to_string());
                        break;
                    }
                }
            }
            if let Some(reason) = failure {
                eprintln!(
                    "[scaling_probe]   {}: FAILED at {atoms} atoms: {reason}",
                    stage.name()
                );
                measurements.push(StageMeasurement::empty(stage, StageStatus::Failed(reason)));
                continue;
            }
            let wall_median_seconds = median(&walls);
            let wall_min_seconds = walls.iter().copied().fold(None, |acc: Option<f64>, v| {
                Some(acc.map_or(v, |a| a.min(v)))
            });
            if let Some(peak) = peak_rss_kib() {
                process_peak_kib = Some(process_peak_kib.map_or(peak, |seen| seen.max(peak)));
            }
            let measurement = StageMeasurement {
                stage,
                status: StageStatus::Measured,
                cpu_median_seconds: median(&cpus),
                wall_seconds: walls,
                wall_median_seconds,
                wall_min_seconds,
                cpu_seconds: cpus,
                vm_hwm_kib: peak_rss_kib(),
                scalar,
            };
            if config.verbose {
                eprintln!(
                    "[scaling_probe]   {}: {:.3} s (median of {})",
                    stage.name(),
                    measurement.wall_median_seconds.unwrap_or(f64::NAN),
                    config.repeats
                );
            }
            measurements.push(measurement);
        }
        points.push(SizePoint {
            requested: size,
            atoms,
            units: fixture.units,
            unit_name: fixture.unit_name,
            replication: fixture.replication,
            ao_count,
            stages: measurements,
            vm_hwm_kib: process_peak_kib,
            vm_rss_kib: current_rss_kib(),
        });
    }

    let mut fits = Vec::with_capacity(stages.len());
    for &stage in &stages {
        let mut atoms = Vec::new();
        let mut times = Vec::new();
        let mut memory_atoms = Vec::new();
        let mut peaks = Vec::new();
        for point in &points {
            let Some(measurement) = point.stage(stage) else {
                continue;
            };
            if measurement.status != StageStatus::Measured {
                continue;
            }
            if let Some(wall) = measurement.wall_median_seconds {
                atoms.push(point.atoms as f64);
                times.push(wall);
            }
            if let Some(peak) = measurement.vm_hwm_kib {
                memory_atoms.push(point.atoms as f64);
                peaks.push(peak as f64);
            }
        }
        let time_fit = fit_power_law(&atoms, &times);
        // Only meaningful when the peak was isolated per stage; a running
        // maximum would fit the largest stage seen so far, not this one.
        let memory_fit = if stage_local_peak {
            fit_power_law(&memory_atoms, &peaks)
        } else {
            None
        };
        fits.push(StageFit {
            stage,
            atoms,
            wall_median_seconds: times,
            peak_rss_kib: peaks,
            time_fit,
            memory_fit,
        });
    }

    let process_memory_atoms: Vec<f64> = points
        .iter()
        .filter(|point| point.vm_hwm_kib.is_some())
        .map(|point| point.atoms as f64)
        .collect();
    let process_memory_values: Vec<f64> = points
        .iter()
        .filter_map(|point| point.vm_hwm_kib)
        .map(|kib| kib as f64)
        .collect();
    let process_memory_fit = fit_power_law(&process_memory_atoms, &process_memory_values);

    let fixture = if config.periodic {
        format!(
            "periodic NaCl rocksalt, a = {NACL_LATTICE_BOHR:.4} bohr, {} cell replicated \
             n x n x n, evaluated at Gamma",
            if config.nacl_conventional_cell {
                "8-atom conventional"
            } else {
                "2-atom primitive"
            }
        )
    } else {
        format!(
            "molecular water cluster, rigid monomers on a {WATER_SPACING_BOHR} bohr cubic grid, \
             random orientation + {WATER_JITTER_BOHR} bohr centre jitter (seed {})",
            config.seed
        )
    };

    Ok(ProbeReport {
        fixture,
        periodic: config.periodic,
        repeats: config.repeats,
        seed: config.seed,
        stages,
        points,
        fits,
        process_memory_fit,
        resource_metrics_available: resource_metrics_available(),
        peak_rss_is_stage_local: stage_local_peak,
    })
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

fn format_option_seconds(value: Option<f64>) -> String {
    match value {
        Some(seconds) => format!("{seconds:>12.4}"),
        None => format!("{:>12}", "-"),
    }
}

fn format_option_mib(value: Option<u64>) -> String {
    match value {
        Some(kib) => format!("{:>10.1}", kib as f64 / 1024.0),
        None => format!("{:>10}", "-"),
    }
}

/// The human-readable sweep report.
pub fn format_report(report: &ProbeReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "gxtb-rs scaling probe (design §12 (the scaling measurement gate))"
    );
    let _ = writeln!(out, "  fixture   : {}", report.fixture);
    let _ = writeln!(
        out,
        "  repeats   : {} (wall time reported as the median)",
        report.repeats
    );
    let _ = writeln!(
        out,
        "  resources : {}",
        if report.resource_metrics_available {
            "CPU time and peak RSS from /proc/self/{stat,status}"
        } else {
            "unavailable on this platform (Linux /proc only); memory fit omitted"
        }
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>6} {:>7} {:>6} {:>7}  {:<15} {:>12} {:>12} {:>12} {:>10}  value",
        "size",
        "atoms",
        "nao",
        "units",
        "stage",
        "wall_med_s",
        "wall_min_s",
        "cpu_med_s",
        "vmhwm_MiB"
    );
    for point in &report.points {
        let nao = point
            .ao_count
            .map_or_else(|| "-".to_string(), |value| value.to_string());
        for measurement in &point.stages {
            let value = match (&measurement.status, measurement.scalar) {
                (StageStatus::Measured, Some(scalar)) => {
                    format!("{} = {scalar:.10e}", measurement.stage.scalar_name())
                }
                (status, _) => format!(
                    "{}: {}",
                    status.keyword(),
                    status.reason().unwrap_or("(no reason recorded)")
                ),
            };
            let _ = writeln!(
                out,
                "{:>6} {:>7} {:>6} {:>7}  {:<15} {} {} {} {}  {value}",
                point.requested,
                point.atoms,
                nao,
                point.units,
                measurement.stage.name(),
                format_option_seconds(measurement.wall_median_seconds),
                format_option_seconds(measurement.wall_min_seconds),
                format_option_seconds(measurement.cpu_median_seconds),
                format_option_mib(measurement.vm_hwm_kib),
            );
        }
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Empirical exponents from log(t) = a + p*log(N_atoms), least squares:"
    );
    let _ = writeln!(
        out,
        "{:<26} {:>7} {:>12} {:>16} {:>10}",
        "quantity", "points", "exponent p", "rms log resid", "R^2"
    );
    let mut emit = |label: String, points: usize, fit: Option<PowerLawFit>| match fit {
        Some(fit) => {
            let _ = writeln!(
                out,
                "{label:<26} {:>7} {:>12.4} {:>16.4} {:>10.4}",
                fit.points, fit.exponent, fit.rms_log_residual, fit.r_squared
            );
        }
        None => {
            let _ = writeln!(
                out,
                "{label:<26} {points:>7} {:>12} {:>16} {:>10}",
                "-", "-", "-"
            );
        }
    };
    for stage_fit in &report.fits {
        emit(
            format!("time: {}", stage_fit.stage.name()),
            stage_fit.atoms.len(),
            stage_fit.time_fit,
        );
    }
    for stage_fit in &report.fits {
        emit(
            format!("memory: {}", stage_fit.stage.name()),
            stage_fit.peak_rss_kib.len(),
            stage_fit.memory_fit,
        );
    }
    emit(
        "memory: process peak".to_string(),
        report.points.len(),
        report.process_memory_fit,
    );
    if report.resource_metrics_available {
        if report.peak_rss_is_stage_local {
            let _ = writeln!(
                out,
                "  (per-stage peak RSS is isolated: VmHWM is reset via /proc/self/clear_refs \
                 before each stage. The process row is the cumulative maximum.)"
            );
        } else {
            let _ = writeln!(
                out,
                "  (VmHWM could not be reset, so per-stage memory fits are withheld; the \
                 process row is a running maximum over ascending sizes -- an upper bound on \
                 the per-size peak, dominated by the largest system.)"
            );
        }
    }
    out
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.12e}")
    } else {
        // A non-finite measurement is a bug, not a number: emit null so a
        // consumer cannot silently average it in.
        "null".to_string()
    }
}

fn json_opt_f64(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), json_f64)
}

fn json_opt_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn json_opt_usize(value: Option<usize>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn json_f64_array(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().copied().map(json_f64).collect();
    format!("[{}]", items.join(", "))
}

fn json_fit(fit: Option<PowerLawFit>) -> String {
    match fit {
        Some(fit) => format!(
            "{{\"exponent\": {}, \"log_prefactor\": {}, \"rms_log_residual\": {}, \
             \"r_squared\": {}, \"points\": {}}}",
            json_f64(fit.exponent),
            json_f64(fit.log_prefactor),
            json_f64(fit.rms_log_residual),
            json_f64(fit.r_squared),
            fit.points
        ),
        None => "null".to_string(),
    }
}

/// The full sweep as JSON — every raw repeat, not just the medians.
pub fn format_json(report: &ProbeReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(
        out,
        "  \"spec\": \"design §12 (the scaling measurement gate)\","
    );
    let _ = writeln!(out, "  \"fixture\": {},", json_string(&report.fixture));
    let _ = writeln!(out, "  \"periodic\": {},", report.periodic);
    let _ = writeln!(out, "  \"repeats\": {},", report.repeats);
    let _ = writeln!(out, "  \"seed\": {},", report.seed);
    let _ = writeln!(
        out,
        "  \"resource_metrics_available\": {},",
        report.resource_metrics_available
    );
    let _ = writeln!(
        out,
        "  \"peak_rss_is_stage_local\": {},",
        report.peak_rss_is_stage_local
    );
    let stage_names: Vec<String> = report
        .stages
        .iter()
        .map(|stage| json_string(stage.name()))
        .collect();
    let _ = writeln!(out, "  \"stages\": [{}],", stage_names.join(", "));
    let _ = writeln!(out, "  \"points\": [");
    for (index, point) in report.points.iter().enumerate() {
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"requested_size\": {},", point.requested);
        let _ = writeln!(out, "      \"atoms\": {},", point.atoms);
        let _ = writeln!(out, "      \"units\": {},", point.units);
        let _ = writeln!(
            out,
            "      \"unit_name\": {},",
            json_string(point.unit_name)
        );
        let replication = point.replication.map_or_else(
            || "null".to_string(),
            |r| format!("[{}, {}, {}]", r[0], r[1], r[2]),
        );
        let _ = writeln!(out, "      \"replication\": {replication},");
        let _ = writeln!(
            out,
            "      \"ao_count\": {},",
            json_opt_usize(point.ao_count)
        );
        let _ = writeln!(
            out,
            "      \"vm_hwm_kib\": {},",
            json_opt_u64(point.vm_hwm_kib)
        );
        let _ = writeln!(
            out,
            "      \"vm_rss_kib\": {},",
            json_opt_u64(point.vm_rss_kib)
        );
        let _ = writeln!(out, "      \"stages\": [");
        for (stage_index, measurement) in point.stages.iter().enumerate() {
            let _ = writeln!(out, "        {{");
            let _ = writeln!(
                out,
                "          \"stage\": {},",
                json_string(measurement.stage.name())
            );
            let _ = writeln!(
                out,
                "          \"status\": {},",
                json_string(measurement.status.keyword())
            );
            let _ = writeln!(
                out,
                "          \"reason\": {},",
                measurement
                    .status
                    .reason()
                    .map_or_else(|| "null".to_string(), json_string)
            );
            let _ = writeln!(
                out,
                "          \"wall_seconds\": {},",
                json_f64_array(&measurement.wall_seconds)
            );
            let _ = writeln!(
                out,
                "          \"wall_median_seconds\": {},",
                json_opt_f64(measurement.wall_median_seconds)
            );
            let _ = writeln!(
                out,
                "          \"wall_min_seconds\": {},",
                json_opt_f64(measurement.wall_min_seconds)
            );
            let _ = writeln!(
                out,
                "          \"cpu_seconds\": {},",
                json_f64_array(&measurement.cpu_seconds)
            );
            let _ = writeln!(
                out,
                "          \"cpu_median_seconds\": {},",
                json_opt_f64(measurement.cpu_median_seconds)
            );
            let _ = writeln!(
                out,
                "          \"vm_hwm_kib\": {},",
                json_opt_u64(measurement.vm_hwm_kib)
            );
            let _ = writeln!(
                out,
                "          \"value_name\": {},",
                json_string(measurement.stage.scalar_name())
            );
            let _ = writeln!(
                out,
                "          \"value\": {}",
                json_opt_f64(measurement.scalar)
            );
            let comma = if stage_index + 1 == point.stages.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(out, "        }}{comma}");
        }
        let _ = writeln!(out, "      ]");
        let comma = if index + 1 == report.points.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    }}{comma}");
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(out, "  \"fits\": [");
    for (index, stage_fit) in report.fits.iter().enumerate() {
        let comma = if index + 1 == report.fits.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"stage\": {}, \"atoms\": {}, \"wall_median_seconds\": {}, \
             \"peak_rss_kib\": {}, \"time_fit\": {}, \"memory_fit\": {}}}{comma}",
            json_string(stage_fit.stage.name()),
            json_f64_array(&stage_fit.atoms),
            json_f64_array(&stage_fit.wall_median_seconds),
            json_f64_array(&stage_fit.peak_rss_kib),
            json_fit(stage_fit.time_fit),
            json_fit(stage_fit.memory_fit)
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(
        out,
        "  \"process_memory_fit\": {}",
        json_fit(report.process_memory_fit)
    );
    let _ = writeln!(out, "}}");
    out
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

const USAGE: &str = "\
scaling_probe -- design §12 (the scaling measurement gate) empirical scaling-order measurement

  --sizes A,B,C            molecular: requested atom counts; periodic: n of the
                           n x n x n supercell        [default 32,64,128,256]
  --stages S,S,...         scf, gradient, stress, polarizability, hessian
  --streamed               gradient stage through the STREAMED periodic route (response caching and streaming(iv))
                                                      [default scf,gradient]
  --periodic               NaCl rocksalt supercells instead of water clusters
  --matrix-free-ewald      design §12 (the Ewald structure-factor route): run the periodic second-order charge
                           kernel matrix-free (structure-factor reciprocal sum,
                           no dense nshell x nshell gamma2). Periodic + --stages
                           scf only; a stage that needs derivative buffers is
                           refused with a typed error
  --nacl-conventional      replicate the 8-atom cubic cell, not the 2-atom primitive
  --repeats N              timed repetitions per (size, stage)   [default 3]
  --seed N                 cluster jitter/orientation seed
  --parameters DIR         parameter directory        [default <manifest>/data/parameters]
  --buffer-budget-gib X    cap on the estimated per-stage nao^2 derivative-buffer
                           footprint; a stage over it is skipped     [default 2.0]
  --quiet                  suppress the per-size progress lines on stderr
  --json PATH              write the full sweep (every repeat) as JSON
  -h, --help               this text
";

fn parse_usize_list(text: &str, what: &str) -> Result<Vec<usize>> {
    text.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| {
            item.parse::<usize>().map_err(|error| {
                GxtbError::InvalidInput(format!("{what}: '{item}' is not an integer ({error})"))
            })
        })
        .collect()
}

fn next_value(args: &mut std::vec::IntoIter<String>, flag: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| GxtbError::InvalidInput(format!("{flag} needs a value")))
}

fn parse_arguments(raw: Vec<String>) -> Result<Option<(ProbeConfig, Option<PathBuf>)>> {
    let mut config = ProbeConfig::default();
    let mut json_path = None;
    let mut args = raw.into_iter();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--sizes" => {
                config.sizes = parse_usize_list(&next_value(&mut args, "--sizes")?, "--sizes")?;
            }
            "--stages" => {
                let text = next_value(&mut args, "--stages")?;
                config.stages = text
                    .split(',')
                    .map(str::trim)
                    .filter(|item| !item.is_empty())
                    .map(Stage::parse)
                    .collect::<Result<Vec<Stage>>>()?;
            }
            "--periodic" => config.periodic = true,
            "--matrix-free-ewald" => {
                MATRIX_FREE_EWALD.store(true, std::sync::atomic::Ordering::Relaxed)
            }
            "--nacl-conventional" => config.nacl_conventional_cell = true,
            "--streamed" => config.streamed_gradient = true,
            "--quiet" => config.verbose = false,
            "--repeats" => {
                let text = next_value(&mut args, "--repeats")?;
                config.repeats = text.parse::<usize>().map_err(|error| {
                    GxtbError::InvalidInput(format!("--repeats: '{text}' ({error})"))
                })?;
            }
            "--seed" => {
                let text = next_value(&mut args, "--seed")?;
                config.seed = text.parse::<u64>().map_err(|error| {
                    GxtbError::InvalidInput(format!("--seed: '{text}' ({error})"))
                })?;
            }
            "--parameters" => {
                config.parameters_path = PathBuf::from(next_value(&mut args, "--parameters")?);
            }
            "--buffer-budget-gib" => {
                let text = next_value(&mut args, "--buffer-budget-gib")?;
                let gib = text.parse::<f64>().map_err(|error| {
                    GxtbError::InvalidInput(format!("--buffer-budget-gib: '{text}' ({error})"))
                })?;
                if !(gib > 0.0) {
                    return Err(GxtbError::InvalidInput(
                        "--buffer-budget-gib must be positive".to_string(),
                    ));
                }
                config.buffer_budget_bytes = (gib * (1u64 << 30) as f64) as u64;
            }
            "--json" => json_path = Some(PathBuf::from(next_value(&mut args, "--json")?)),
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "unknown argument '{other}'\n\n{USAGE}"
                )));
            }
        }
    }
    Ok(Some((config, json_path)))
}

fn write_json(report: &ProbeReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, format_json(report))?;
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_arguments(arguments) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            println!("{USAGE}");
            return;
        }
        Err(error) => {
            eprintln!("scaling_probe: {error}");
            std::process::exit(2);
        }
    };
    let (config, json_path) = parsed;
    let report = match run_probe(&config) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("scaling_probe: {error}");
            std::process::exit(1);
        }
    };
    print!("{}", format_report(&report));
    // Under `RUST_GXTB_PROFILE` the per-scope call COUNTS come out here. They
    // are what settles a memoization claim on a shared box: a count does not
    // move with the load average, and `scc.acp.hamiltonian_build` reporting
    // one call against `scc.acp.contract`'s one per SCC cycle IS the
    // measurement, where a wall-time difference of a few per cent is not.
    gxtb_rs::profiler::print_profile_report();
    if let Some(path) = &json_path {
        match write_json(&report, path) {
            Ok(()) => println!("\nJSON written to {}", path.display()),
            Err(error) => {
                eprintln!("scaling_probe: cannot write {}: {error}", path.display());
                std::process::exit(1);
            }
        }
    }
    let failures = report.failures();
    if !failures.is_empty() {
        eprintln!("\nscaling_probe: {} stage(s) FAILED:", failures.len());
        for (atoms, stage, reason) in &failures {
            eprintln!("  {atoms} atoms / {}: {reason}", stage.name());
        }
        std::process::exit(1);
    }
}
