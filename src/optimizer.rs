// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::molecule::{Atom, Molecule};

#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsOptions {
    pub max_iterations: usize,
    pub gradient_rms_tolerance: f64,
    pub step_tolerance: f64,
    /// Length of the first trial along the negative gradient while no curvature
    /// is known. A quasi-Newton step has its own length and starts at one.
    pub initial_step: f64,
    /// Optional upper bound on the Euclidean length of each trial displacement.
    /// The units are those of the optimization variables.
    pub max_step_norm: Option<f64>,
    pub history_size: usize,
    pub max_line_search: usize,
    pub armijo_c1: f64,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_rms_tolerance: 1.0e-5,
            step_tolerance: 1.0e-10,
            initial_step: 1.0,
            max_step_norm: None,
            history_size: 10,
            max_line_search: 24,
            armijo_c1: 1.0e-4,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsIteration {
    pub iteration: usize,
    pub energy: f64,
    pub gradient_rms: f64,
    pub step_norm: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsResult {
    pub point: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<LbfgsIteration>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryOptimizationResult {
    pub molecule: Molecule,
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<LbfgsIteration>,
}

pub fn lbfgs_minimize<F>(
    initial: &[f64],
    options: &LbfgsOptions,
    evaluator: F,
) -> Result<LbfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    lbfgs_minimize_with_observer(initial, options, evaluator, |_, _, _| Ok(()))
}

pub fn lbfgs_minimize_with_observer<F, O>(
    initial: &[f64],
    options: &LbfgsOptions,
    evaluator: F,
    observer: O,
) -> Result<LbfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
    O: FnMut(&LbfgsIteration, &[f64], &[f64]) -> Result<()>,
{
    let tolerance = options.gradient_rms_tolerance;
    lbfgs_minimize_with_criterion(initial, options, evaluator, observer, move |_, gradient| {
        Ok(rms(gradient) <= tolerance)
    })
}

/// [`lbfgs_minimize_with_observer`] with an explicit convergence PREDICATE in
/// place of the DOF-space gradient RMS.
///
/// The periodic relaxations need this: their convergence criteria are physical
/// (`max|F| ≤ 1e-4 Eh/bohr`, `max|σ| ≤ 1e-5 Eh/bohr³`), while the DOF vector
/// they minimise over mixes unstrained positions with SCALED Voigt strains, so
/// an RMS over that vector is not a statement about either quantity. The
/// predicate receives `(x, dof_gradient)` and OWNS the decision — it is not
/// combined with the RMS test, because two criteria that can disagree would
/// make "converged" mean whichever fired first.
///
/// The predicate may read state captured from the evaluator. After exhaustion
/// the line search reevaluates the accepted point to restore force/stress
/// caches, and returns a zero step. A stalled result is marked unconverged
/// unless the physical convergence criteria are satisfied there.
pub fn lbfgs_minimize_with_criterion<F, O, C>(
    initial: &[f64],
    options: &LbfgsOptions,
    mut evaluator: F,
    mut observer: O,
    mut converged: C,
) -> Result<LbfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
    O: FnMut(&LbfgsIteration, &[f64], &[f64]) -> Result<()>,
    C: FnMut(&[f64], &[f64]) -> Result<bool>,
{
    validate_options(initial, options)?;
    let mut x = initial.to_vec();
    if !initial.iter().all(|v| v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite initial L-BFGS coordinate".into(),
        ));
    }
    let (mut energy, mut gradient) = evaluator(&x)?;
    if !energy.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite initial L-BFGS energy or gradient".into(),
        ));
    }
    validate_gradient_len(initial.len(), gradient.len(), "initial L-BFGS gradient")?;

    let mut s_history: Vec<Vec<f64>> = Vec::new();
    let mut y_history: Vec<Vec<f64>> = Vec::new();
    let mut rho_history: Vec<f64> = Vec::new();
    let mut history = Vec::new();
    let initial_iteration = LbfgsIteration {
        iteration: 0,
        energy,
        gradient_rms: rms(&gradient),
        step_norm: 0.0,
    };
    observer(&initial_iteration, &x, &gradient)?;
    history.push(initial_iteration);

    for iteration in 0..=options.max_iterations {
        if converged(&x, &gradient)? {
            return Ok(LbfgsResult {
                point: x,
                energy,
                gradient,
                iterations: iteration,
                converged: true,
                history,
            });
        }
        if iteration == options.max_iterations {
            break;
        }

        let mut direction = lbfgs_direction(&gradient, &s_history, &y_history, &rho_history);
        let mut first_step = 1.0;
        if s_history.is_empty() || dot(&direction, &gradient) >= 0.0 {
            direction = gradient.iter().map(|value| -value).collect();
            first_step = options.initial_step;
        }
        let directional_derivative = dot(&gradient, &direction);
        let (next_x, next_energy, next_gradient, step_norm) =
            line_search(&x, energy, &gradient, &direction, first_step, options, &mut evaluator)?;

        validate_gradient_len(
            initial.len(),
            next_gradient.len(),
            "line-search L-BFGS gradient",
        )?;
        let s = subtract(&next_x, &x);
        let y = subtract(&next_gradient, &gradient);
        let ys = dot(&y, &s);
        // A fixed absolute floor discards usable curvature on shallow
        // surfaces. Compare with dot-product roundoff at this pair's scale;
        // negative or numerically unresolved curvature remains excluded.
        let curvature_noise = 64.0 * f64::EPSILON * norm(&y) * norm(&s);
        if ys > curvature_noise && (1.0 / ys).is_finite() && directional_derivative.is_finite() {
            s_history.push(s);
            y_history.push(y);
            rho_history.push(1.0 / ys);
            while s_history.len() > options.history_size {
                s_history.remove(0);
                y_history.remove(0);
                rho_history.remove(0);
            }
        }

        x = next_x;
        energy = next_energy;
        gradient = next_gradient;
        let gradient_rms = rms(&gradient);
        let record = LbfgsIteration {
            iteration: iteration + 1,
            energy,
            gradient_rms,
            step_norm,
        };
        observer(&record, &x, &gradient)?;
        history.push(record);
        if step_norm <= options.step_tolerance {
            let satisfied = converged(&x, &gradient)?;
            return Ok(LbfgsResult {
                point: x,
                energy,
                gradient,
                iterations: iteration + 1,
                converged: satisfied,
                history,
            });
        }
    }

    Ok(LbfgsResult {
        point: x,
        energy,
        gradient,
        iterations: options.max_iterations,
        converged: false,
        history,
    })
}

pub fn optimize_molecule<F>(
    molecule: &Molecule,
    options: &LbfgsOptions,
    evaluator: F,
) -> Result<GeometryOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    optimize_molecule_with_observer(molecule, options, evaluator, |_, _, _| Ok(()))
}

pub fn optimize_molecule_with_observer<F, O>(
    molecule: &Molecule,
    options: &LbfgsOptions,
    mut evaluator: F,
    mut observer: O,
) -> Result<GeometryOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
{
    let atomic_numbers = molecule.atomic_numbers();
    let total_charge = molecule.total_charge();
    let spin_multiplicity = molecule.spin_multiplicity();
    // Fixed-cell periodic optimization: the cell rides along unchanged on
    // every trial (cell DOFs are `optimize_periodic_cell`'s job).
    let cell = molecule.cell().cloned();
    let rebuild = |flat: &[f64]| -> Result<Molecule> {
        let mut trial = molecule_from_flat(&atomic_numbers, total_charge, spin_multiplicity, flat)?;
        if let Some(cell) = &cell {
            trial = trial.with_cell(cell.clone());
        }
        Ok(trial)
    };
    let initial = flatten_positions(molecule);
    let mut bounded_options = options.clone();
    bounded_options.max_step_norm.get_or_insert(1.0);
    let lbfgs = lbfgs_minimize_with_observer(
        &initial,
        &bounded_options,
        |flat| {
            let trial = rebuild(flat)?;
            let (energy, gradient) = evaluator(&trial)?;
            if gradient.len() != atomic_numbers.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "geometry optimizer gradient".to_string(),
                    expected: format!("{} Cartesian gradient rows", atomic_numbers.len()),
                    actual: format!("{} Cartesian gradient rows", gradient.len()),
                });
            }
            Ok((energy, flatten_gradient(&gradient)))
        },
        |iteration, flat, flat_gradient| {
            let trial = rebuild(flat)?;
            let gradient = unflatten_gradient(flat_gradient)?;
            observer(iteration, &trial, &gradient)
        },
    )?;
    let molecule = rebuild(&lbfgs.point)?;
    let gradient = unflatten_gradient(&lbfgs.gradient)?;
    Ok(GeometryOptimizationResult {
        molecule,
        energy: lbfgs.energy,
        gradient,
        iterations: lbfgs.iterations,
        converged: lbfgs.converged,
        history: lbfgs.history,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicOptimizationResult {
    pub molecule: Molecule,
    pub energy: f64,
    /// Atomic Cartesian gradient (Eh/bohr) at the final geometry.
    pub gradient: Vec<[f64; 3]>,
    /// Stress tensor (Eh/bohr³) at the final geometry.
    pub stress: [[f64; 3]; 3],
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<LbfgsIteration>,
    /// `max |F_iα|` (Eh/bohr) at the final geometry — the quantity the
    /// convergence criterion is stated in, so every surface can print the
    /// number that was actually tested instead of re-deriving it.
    pub max_force: f64,
    /// `max |σ_αβ|` (Eh/bohr³) at the final geometry. Reported for BOTH modes;
    /// only [`optimize_periodic_variable_cell`] tests it.
    pub max_stress: f64,
    /// Which mode produced this result — so a caller reading
    /// [`Self::max_stress`] can tell "0 because it was never evaluated"
    /// (`FixedCell`) from "0 because the cell is relaxed" (`VariableCell`).
    pub relaxation: PeriodicRelaxation,
}

/// Which degrees of freedom a periodic relaxation moves (design §11c).
///
/// The two modes are deliberately SEPARATE entry points rather than a boolean:
/// they consume different analytic quantities (mode (i) the periodic gradient
/// alone, mode (ii) the gradient AND the analytic stress), they converge
/// against different criteria, and a caller that has no stress must not be able
/// to ask for a cell relaxation by flipping a flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicRelaxation {
    /// Atoms relax inside the INPUT cell, which is carried through unchanged
    /// ([`optimize_periodic_fixed_cell`]).
    FixedCell,
    /// Atoms and the cell relax together through the unit-cell filter
    /// ([`optimize_periodic_variable_cell`]).
    VariableCell,
}

/// Convergence thresholds and step controls for a periodic relaxation.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicOptimizationOptions {
    /// The underlying L-BFGS controls. Its `gradient_rms_tolerance` is NOT
    /// used by these entry points — [`Self::max_force`] and
    /// [`Self::max_stress`] are — because an RMS over a DOF vector that mixes
    /// positions with scaled strains is not a statement about either.
    pub lbfgs: LbfgsOptions,
    /// Maximum Cartesian force component, Eh/bohr. Default `1e-4`.
    pub max_force: f64,
    /// Maximum stress component, Eh/bohr³. Default `1e-5`. Tested only in
    /// [`PeriodicRelaxation::VariableCell`].
    pub max_stress: f64,
    /// Strain-DOF scale (bohr) of the unit-cell filter; `None` uses the atom
    /// count, the ASE `UnitCellFilter` default. Variable-cell only.
    pub cell_factor: Option<f64>,
    /// The electronic temperature (HARTREE, i.e.
    /// [`crate::GeneratedScfOptions::resolved_electronic_kt`]) the caller's
    /// evaluator will run at.
    ///
    /// Carried here, and not left implicit in the evaluator closure, so the
    /// REFUSAL lives in the library entry point rather than in each of the
    /// three surfaces: a nonzero value is rejected with a typed
    /// [`GxtbError::NotImplemented`]. These entry points minimize the supplied
    /// total energy; a finite-temperature evaluator would instead need a
    /// consistent Mermin free-energy objective and its derivatives.
    /// `0.0` selects the supported integer-filled reference.
    pub electronic_kt: f64,
}

impl Default for PeriodicOptimizationOptions {
    fn default() -> Self {
        Self {
            lbfgs: LbfgsOptions::default(),
            max_force: 1.0e-4,
            max_stress: 1.0e-5,
            cell_factor: None,
            electronic_kt: 0.0,
        }
    }
}

impl PeriodicOptimizationOptions {
    fn validate(&self) -> Result<()> {
        refuse_smeared_reference("periodic structure optimization", self.electronic_kt)?;
        if !(self.max_force.is_finite() && self.max_force > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic optimizer max_force must be positive and finite, got {}",
                self.max_force
            )));
        }
        if !(self.max_stress.is_finite() && self.max_stress > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic optimizer max_stress must be positive and finite, got {}",
                self.max_stress
            )));
        }
        Ok(())
    }
}

/// `max |g_iα|` over a Cartesian gradient.
fn max_component(gradient: &[[f64; 3]]) -> f64 {
    gradient
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

/// `max |σ_αβ|` over a stress tensor.
fn max_tensor_component(tensor: &[[f64; 3]; 3]) -> f64 {
    tensor
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

/// Reject near-coincident nuclei, including atoms meeting across a cell face.
/// This is a numerical domain bound (0.5 bohr), not a bond-length constraint
/// or a claim about the stable phase of the Hamiltonian. It avoids following
/// a singular short-range multipole surface into overlapping nuclei.
fn validate_periodic_optimizer_geometry(molecule: &Molecule) -> Result<()> {
    let Some(cell) = molecule.cell() else {
        return Ok(());
    };
    const MINIMUM: f64 = 0.5;
    for i in 0..molecule.len() {
        for j in 0..i {
            let displacement = std::array::from_fn(|axis| {
                molecule.atoms()[i].position[axis] - molecule.atoms()[j].position[axis]
            });
            let distance = cell.minimum_image_distance(displacement);
            if distance < MINIMUM {
                return Err(GxtbError::InvalidInput(format!(
                    "periodic optimizer nuclear collision: atoms {} and {} are {distance:.6e} bohr apart across lattice images (numerical domain minimum {MINIMUM} bohr); this trajectory is outside the short-range model's domain",
                    i + 1,
                    j + 1
                )));
            }
        }
    }
    for image in crate::periodic::lattice_translations_iter(cell, MINIMUM, 0.0)? {
        if !image.is_home() && norm(&image.translation) < MINIMUM {
            return Err(GxtbError::InvalidInput(
                "periodic optimizer nuclear collision: a nucleus approaches its periodic image"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Enforce the zero-temperature objective of the built-in geometry drivers.
/// A finite-temperature driver must consistently minimize Mermin free energy.
fn refuse_smeared_reference(context: &str, electronic_kt: f64) -> Result<()> {
    if !electronic_kt.is_finite() || electronic_kt < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "{context}: electronic_kt must be finite and non-negative, got {electronic_kt}"
        )));
    }
    if electronic_kt > 0.0 {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{context} at a finite electronic temperature (kt = {electronic_kt} Eh): \
                 this driver minimizes total energy; finite-temperature relaxation requires \
                 a consistent Mermin free-energy objective and its force/stress derivatives"
            ),
            stage:
                "metallic DFPT (design §13: the metallic occupation response; design §11c periodic \
                    relaxation)"
                    .to_string(),
        });
    }
    Ok(())
}

/// **Mode (i)** — FIXED-cell periodic relaxation: the atoms move, the input
/// cell is carried through unchanged, and convergence is
/// `max |F_iα| ≤ options.max_force` (default `1e-4` Eh/bohr).
///
/// The evaluator returns the analytic periodic energy and Cartesian gradient;
/// no stress is asked for, which is the point of keeping this separate from
/// [`optimize_periodic_variable_cell`] — a fixed-cell relaxation should not pay
/// for a stress it never reads. The reported [`PeriodicOptimizationResult::stress`]
/// is therefore zero.
pub fn optimize_periodic_fixed_cell<F>(
    molecule: &Molecule,
    options: &PeriodicOptimizationOptions,
    evaluator: F,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    optimize_periodic_fixed_cell_with_observer(molecule, options, evaluator, |_, _, _| Ok(()))
}

/// [`optimize_periodic_fixed_cell`] with a per-iteration observer.
pub fn optimize_periodic_fixed_cell_with_observer<F, O>(
    molecule: &Molecule,
    options: &PeriodicOptimizationOptions,
    mut evaluator: F,
    mut observer: O,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
{
    options.validate()?;
    validate_periodic_optimizer_geometry(molecule)?;
    let cell = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "fixed-cell periodic optimization requires a molecule with a cell".to_string(),
            )
        })?
        .clone();
    let atomic_numbers = molecule.atomic_numbers();
    let total_charge = molecule.total_charge();
    let spin_multiplicity = molecule.spin_multiplicity();
    let nat = atomic_numbers.len();
    let rebuild = |flat: &[f64]| -> Result<Molecule> {
        let trial = molecule_from_flat(&atomic_numbers, total_charge, spin_multiplicity, flat)?;
        Ok(trial.with_cell(cell.clone()))
    };
    let last_gradient: std::cell::RefCell<Vec<[f64; 3]>> =
        std::cell::RefCell::new(vec![[0.0; 3]; nat]);
    let initial = flatten_positions(molecule);
    let mut bounded_options = options.lbfgs.clone();
    bounded_options.max_step_norm.get_or_insert(1.0);
    let lbfgs = lbfgs_minimize_with_criterion(
        &initial,
        &bounded_options,
        |flat| {
            let trial = rebuild(flat)?;
            validate_periodic_optimizer_geometry(&trial)?;
            let (energy, gradient) = evaluator(&trial)?;
            validate_gradient_len(nat, gradient.len(), "fixed-cell periodic gradient")?;
            last_gradient.borrow_mut().clone_from(&gradient);
            Ok((energy, flatten_gradient(&gradient)))
        },
        |iteration, flat, flat_gradient| {
            let trial = rebuild(flat)?;
            let gradient = unflatten_gradient(flat_gradient)?;
            observer(iteration, &trial, &gradient)
        },
        |_, _| Ok(max_component(&last_gradient.borrow()) <= options.max_force),
    )?;
    let molecule = rebuild(&lbfgs.point)?;
    let gradient = last_gradient.into_inner();
    let max_force = max_component(&gradient);
    Ok(PeriodicOptimizationResult {
        molecule,
        energy: lbfgs.energy,
        gradient,
        stress: [[0.0; 3]; 3],
        iterations: lbfgs.iterations,
        converged: lbfgs.converged,
        history: lbfgs.history,
        max_force,
        max_stress: 0.0,
        relaxation: PeriodicRelaxation::FixedCell,
    })
}

/// **Mode (ii)** — VARIABLE-cell periodic relaxation: atoms and cell relax
/// together through the unit-cell filter, and convergence is
/// `max |F_iα| ≤ options.max_force` **and** `max |σ_αβ| ≤ options.max_stress`
/// (defaults `1e-4` Eh/bohr and `1e-5` Eh/bohr³).
///
/// # The parametrisation, and why this one
///
/// This is the ASE `UnitCellFilter` construction, not a separate cell optimiser
/// alternating with an ionic one: the `3·nat + 6` DOFs go into ONE L-BFGS, so
/// the coupling between an internal relaxation and a cell change is carried by
/// the shared quasi-Newton metric instead of being iterated out. The
/// alternative — relax ions to convergence, take a cell step, repeat — costs an
/// inner relaxation per cell step and converges linearly in the coupling; the
/// filter costs nothing extra per step. See
/// [`optimize_periodic_cell_with_observer`] for the exact DOF map and its
/// gradient.
///
/// `cell_factor` (bohr) scales the strain DOFs so a position step and a cell
/// step are commensurate in the shared metric; `None` uses the atom count,
/// which is ASE's default.
pub fn optimize_periodic_variable_cell<F>(
    molecule: &Molecule,
    options: &PeriodicOptimizationOptions,
    evaluator: F,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
{
    optimize_periodic_variable_cell_with_observer(molecule, options, evaluator, |_, _, _| Ok(()))
}

/// [`optimize_periodic_variable_cell`] with a per-iteration observer.
pub fn optimize_periodic_variable_cell_with_observer<F, O>(
    molecule: &Molecule,
    options: &PeriodicOptimizationOptions,
    mut evaluator: F,
    mut observer: O,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
{
    options.validate()?;
    let nat = molecule.len();
    let cell_factor = options.cell_factor.unwrap_or((nat.max(1)) as f64);
    let last_gradient: std::cell::RefCell<Vec<[f64; 3]>> =
        std::cell::RefCell::new(vec![[0.0; 3]; nat]);
    let last_stress: std::cell::RefCell<[[f64; 3]; 3]> = std::cell::RefCell::new([[0.0; 3]; 3]);
    let result = periodic_cell_driver(
        molecule,
        &options.lbfgs,
        cell_factor,
        &last_gradient,
        &last_stress,
        &mut evaluator,
        &mut observer,
        &mut |_: &[f64], _: &[f64]| {
            Ok(max_component(&last_gradient.borrow()) <= options.max_force
                && max_tensor_component(&last_stress.borrow()) <= options.max_stress)
        },
    )?;
    Ok(result)
}

pub fn optimize_periodic_cell<F>(
    molecule: &Molecule,
    options: &LbfgsOptions,
    cell_factor: f64,
    evaluator: F,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
{
    optimize_periodic_cell_with_observer(
        molecule,
        options,
        cell_factor,
        evaluator,
        |_, _, _| Ok(()),
    )
}

/// Combined geometry + cell relaxation (PBC Phase 8). DOF vector =
/// `[3·nat unstrained positions u ; 6 Voigt strains · cell_factor]` against
/// the FIXED reference cell `A₀` of the input molecule: a trial point maps
/// to the symmetric deformation `F = 1 + ε` with `r_i = F·u_i` and
/// `A = A₀·Fᵀ` (`Lattice::apply_strain` row convention — the same affine
/// transform `periodic_numerical_stress` probes). Exact gradient mapping:
/// `∂E/∂u_iα = Σ_β g_iβ F_βα` and `∂E/∂F = V·σ·F⁻¹` (a perturbation `dF`
/// at fixed `u` is the additional deformation `δ = dF·F⁻¹` of the current
/// configuration, so `dE = V·σ:δ`; the antisymmetric part is a rigid
/// rotation and drops out), with off-diagonal Voigt slots collecting both
/// tensor components. `cell_factor` (bohr; ~nat is a good default) scales
/// the strain DOFs so position and cell steps are commensurate in the
/// shared L-BFGS metric.
pub fn optimize_periodic_cell_with_observer<F, O>(
    molecule: &Molecule,
    options: &LbfgsOptions,
    cell_factor: f64,
    mut evaluator: F,
    mut observer: O,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
{
    let nat = molecule.len();
    let last_gradient: std::cell::RefCell<Vec<[f64; 3]>> =
        std::cell::RefCell::new(vec![[0.0; 3]; nat]);
    let last_stress: std::cell::RefCell<[[f64; 3]; 3]> = std::cell::RefCell::new([[0.0; 3]; 3]);
    let tolerance = options.gradient_rms_tolerance;
    periodic_cell_driver(
        molecule,
        options,
        cell_factor,
        &last_gradient,
        &last_stress,
        &mut evaluator,
        &mut observer,
        &mut move |_: &[f64], gradient: &[f64]| Ok(rms(gradient) <= tolerance),
    )
}

/// The unit-cell-filter L-BFGS loop shared by
/// [`optimize_periodic_cell_with_observer`] (DOF-RMS convergence, the historical
/// behaviour) and [`optimize_periodic_variable_cell_with_observer`] (the
/// physical `max|F|` / `max|σ|` criteria of design §11c).
///
/// `last_gradient` / `last_stress` describe the most recent evaluation. The
/// line search restores these caches to the accepted point on exhaustion.
#[allow(clippy::too_many_arguments)]
fn periodic_cell_driver<F, O, C>(
    molecule: &Molecule,
    options: &LbfgsOptions,
    cell_factor: f64,
    last_gradient: &std::cell::RefCell<Vec<[f64; 3]>>,
    last_stress: &std::cell::RefCell<[[f64; 3]; 3]>,
    evaluator: &mut F,
    observer: &mut O,
    converged: &mut C,
) -> Result<PeriodicOptimizationResult>
where
    F: FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])>,
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
    C: FnMut(&[f64], &[f64]) -> Result<bool>,
{
    let reference_cell = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "periodic cell optimization requires a molecule with a cell".to_string(),
            )
        })?
        .clone();
    validate_periodic_optimizer_geometry(molecule)?;
    if !cell_factor.is_finite() || cell_factor <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "cell_factor must be positive and finite, got {cell_factor}"
        )));
    }
    let atomic_numbers = molecule.atomic_numbers();
    let total_charge = molecule.total_charge();
    let spin_multiplicity = molecule.spin_multiplicity();
    let nat = atomic_numbers.len();
    let mut initial = flatten_positions(molecule);
    initial.extend_from_slice(&[0.0; 6]);
    let mut bounded_options = options.clone();
    bounded_options.max_step_norm.get_or_insert(0.2);

    let trial_from_flat = |flat: &[f64]| -> Result<(Molecule, [[f64; 3]; 3])> {
        periodic_trial_from_flat(
            &atomic_numbers,
            total_charge,
            spin_multiplicity,
            &reference_cell,
            flat,
            cell_factor,
        )
    };

    let lbfgs = lbfgs_minimize_with_criterion(
        &initial,
        &bounded_options,
        |flat| {
            // A line-search trial can overshoot into a degenerate (inverted)
            // cell; treat it as an infinite-energy barrier so the search
            // backtracks instead of aborting the whole optimization.
            let (trial, deformation) = match trial_from_flat(flat) {
                Ok(pair) => pair,
                Err(GxtbError::InvalidInput(_)) => {
                    return Ok((f64::INFINITY, vec![0.0; 3 * nat + 6]));
                }
                Err(error) => return Err(error),
            };
            validate_periodic_optimizer_geometry(&trial)?;
            let (energy, gradient, stress) = evaluator(&trial)?;
            if gradient.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: "periodic cell optimizer gradient".to_string(),
                    expected: format!("{nat} Cartesian gradient rows"),
                    actual: format!("{} Cartesian gradient rows", gradient.len()),
                });
            }
            last_gradient.borrow_mut().clone_from(&gradient);
            *last_stress.borrow_mut() = stress;
            let volume = trial.cell().expect("trial cell").volume();
            let flat_gradient =
                periodic_flat_gradient(&deformation, volume, &gradient, &stress, cell_factor)?;
            Ok((energy, flat_gradient))
        },
        |iteration, flat, _flat_gradient| {
            let (trial, _) = trial_from_flat(flat)?;
            let gradient = last_gradient.borrow().clone();
            observer(iteration, &trial, &gradient)
        },
        |point, flat_gradient| converged(point, flat_gradient),
    )?;
    let (final_molecule, _) = trial_from_flat(&lbfgs.point)?;
    let gradient = last_gradient.borrow().clone();
    let stress = *last_stress.borrow();
    let max_force = max_component(&gradient);
    let max_stress = max_tensor_component(&stress);
    Ok(PeriodicOptimizationResult {
        molecule: final_molecule,
        energy: lbfgs.energy,
        gradient,
        stress,
        iterations: lbfgs.iterations,
        converged: lbfgs.converged,
        history: lbfgs.history,
        max_force,
        max_stress,
        relaxation: PeriodicRelaxation::VariableCell,
    })
}

/// Map a periodic DOF vector `[3·nat u ; 6 scaled Voigt strains]` to the
/// trial molecule (`r = F·u`, `A = A₀·Fᵀ`) and its deformation `F`.
fn periodic_trial_from_flat(
    atomic_numbers: &[u8],
    total_charge: i32,
    spin_multiplicity: u8,
    reference_cell: &crate::periodic::Lattice,
    flat: &[f64],
    cell_factor: f64,
) -> Result<(Molecule, [[f64; 3]; 3])> {
    let nat = atomic_numbers.len();
    if flat.len() != 3 * nat + 6 {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic cell optimizer DOF vector".to_string(),
            expected: format!("{} values", 3 * nat + 6),
            actual: format!("{} values", flat.len()),
        });
    }
    let (u_flat, strain_flat) = flat.split_at(3 * nat);
    let deformation = voigt_deformation(strain_flat, cell_factor);
    let atoms = atomic_numbers
        .iter()
        .enumerate()
        .map(|(atom, &atomic_number)| {
            let u = [u_flat[3 * atom], u_flat[3 * atom + 1], u_flat[3 * atom + 2]];
            let mut position = [0.0; 3];
            for alpha in 0..3 {
                for beta in 0..3 {
                    position[alpha] += deformation[alpha][beta] * u[beta];
                }
            }
            Atom {
                atomic_number,
                position,
            }
        })
        .collect();
    let mut strain = deformation;
    for alpha in 0..3 {
        strain[alpha][alpha] -= 1.0;
    }
    let cell = reference_cell.apply_strain(&strain)?;
    let trial = Molecule::with_charge_and_multiplicity(atoms, total_charge, spin_multiplicity)?
        .with_cell(cell);
    Ok((trial, deformation))
}

/// Exact DOF gradient of the periodic cell parametrization:
/// `∂E/∂u_iα = Σ_β g_iβ F_βα`; `∂E/∂F = V·σ·F⁻¹` with off-diagonal Voigt
/// slots collecting both tensor components, all divided by `cell_factor`.
fn periodic_flat_gradient(
    deformation: &[[f64; 3]; 3],
    volume: f64,
    gradient: &[[f64; 3]],
    stress: &[[f64; 3]; 3],
    cell_factor: f64,
) -> Result<Vec<f64>> {
    let nat = gradient.len();
    let mut flat_gradient = vec![0.0; 3 * nat + 6];
    for (atom, row) in gradient.iter().enumerate() {
        for alpha in 0..3 {
            let mut value = 0.0;
            for beta in 0..3 {
                value += row[beta] * deformation[beta][alpha];
            }
            flat_gradient[3 * atom + alpha] = value;
        }
    }
    let inverse = invert_3x3(deformation)?;
    // G_αβ = V · (σ F⁻¹)_αβ = ∂E/∂F_αβ.
    let mut cell_gradient = [[0.0; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut value = 0.0;
            for gamma in 0..3 {
                value += stress[alpha][gamma] * inverse[gamma][beta];
            }
            cell_gradient[alpha][beta] = volume * value;
        }
    }
    flat_gradient[3 * nat] = cell_gradient[0][0] / cell_factor;
    flat_gradient[3 * nat + 1] = cell_gradient[1][1] / cell_factor;
    flat_gradient[3 * nat + 2] = cell_gradient[2][2] / cell_factor;
    flat_gradient[3 * nat + 3] = (cell_gradient[1][2] + cell_gradient[2][1]) / cell_factor;
    flat_gradient[3 * nat + 4] = (cell_gradient[0][2] + cell_gradient[2][0]) / cell_factor;
    flat_gradient[3 * nat + 5] = (cell_gradient[0][1] + cell_gradient[1][0]) / cell_factor;
    Ok(flat_gradient)
}

/// Symmetric deformation `F = 1 + ε` from the scaled Voigt strain DOFs
/// `[xx, yy, zz, yz, xz, xy]·cell_factor`.
fn voigt_deformation(scaled_strain: &[f64], cell_factor: f64) -> [[f64; 3]; 3] {
    let e: [f64; 6] = std::array::from_fn(|k| scaled_strain[k] / cell_factor);
    [
        [1.0 + e[0], e[5], e[4]],
        [e[5], 1.0 + e[1], e[3]],
        [e[4], e[3], 1.0 + e[2]],
    ]
}

fn invert_3x3(m: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1.0e-12 {
        return Err(GxtbError::InvalidInput(format!(
            "deformation gradient is singular (det = {det:.3e})"
        )));
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let a = (alpha + 1) % 3;
            let b = (alpha + 2) % 3;
            let c = (beta + 1) % 3;
            let d = (beta + 2) % 3;
            // Adjugate transpose: inv[β][α]-cofactor written directly.
            out[beta][alpha] = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) * inv_det;
        }
    }
    Ok(out)
}

/// Relative energy difference below which the line search goes by the gradient.
const ENERGY_RESOLUTION: f64 = 1.0e-12;

fn line_search<F>(
    x: &[f64],
    energy: f64,
    gradient: &[f64],
    direction: &[f64],
    first_step: f64,
    options: &LbfgsOptions,
    evaluator: &mut F,
) -> Result<(Vec<f64>, f64, Vec<f64>, f64)>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let mut step = first_step;
    if let Some(limit) = options.max_step_norm {
        let direction_norm = norm(direction);
        if direction_norm > 0.0 {
            step = step.min(limit / direction_norm);
        }
    }
    let slope = dot(gradient, direction);
    for _ in 0..options.max_line_search {
        let candidate = add_scaled(x, direction, step);
        let step_norm = norm(&subtract(&candidate, x));
        let (candidate_energy, candidate_gradient) = match evaluator(&candidate) {
            Ok(value) => value,
            // The initial point was evaluated successfully. These trial-local
            // failures mean the step left the SCF basin or requested an
            // impractical image enumeration; retry a shorter displacement.
            // Parameter, dimension, I/O and unrelated domain errors propagate.
            Err(GxtbError::InvalidInput(message))
                if message.starts_with("generated restricted SCF did not converge in ")
                    || message.starts_with("generated unrestricted SCF did not converge in ")
                    || message.starts_with("generated q-vSZP SCC did not converge in ")
                    || message.starts_with("lattice translation enumeration requires ")
                    || message.starts_with("softmin exchange images: the cell is too small ")
                    || message.starts_with("periodic optimizer nuclear collision:") =>
            {
                step *= 0.5;
                continue;
            }
            Err(error) => return Err(error),
        };
        validate_gradient_len(
            x.len(),
            candidate_gradient.len(),
            "line-search trial gradient",
        )?;
        let finite = candidate_energy.is_finite()
            && candidate_gradient.iter().all(|value| value.is_finite());
        let sufficient_decrease = candidate_energy <= energy + options.armijo_c1 * step * slope;
        // Close to the minimum the decrease is smaller than the last digits of
        // the energy; the gradient still tells.
        let resolved_by_gradient = (candidate_energy - energy).abs()
            <= ENERGY_RESOLUTION * energy.abs().max(1.0)
            && norm(&candidate_gradient) < norm(gradient);
        if finite && (sufficient_decrease || resolved_by_gradient) {
            return Ok((candidate, candidate_energy, candidate_gradient, step_norm));
        }
        step *= 0.5;
    }
    // Retain the accepted point on exhaustion. Refresh the evaluator's
    // force/stress caches so periodic convergence and the returned result
    // describe that point rather than the final rejected trial.
    evaluator(x)?;
    Ok((x.to_vec(), energy, gradient.to_vec(), 0.0))
}

fn lbfgs_direction(
    gradient: &[f64],
    s_history: &[Vec<f64>],
    y_history: &[Vec<f64>],
    rho_history: &[f64],
) -> Vec<f64> {
    let m = s_history.len();
    if m == 0 {
        return gradient.iter().map(|value| -value).collect();
    }
    let mut q = gradient.to_vec();
    let mut alpha = vec![0.0; m];
    for idx in (0..m).rev() {
        alpha[idx] = rho_history[idx] * dot(&s_history[idx], &q);
        add_scaled_in_place(&mut q, &y_history[idx], -alpha[idx]);
    }
    let last_s = &s_history[m - 1];
    let last_y = &y_history[m - 1];
    let yy = dot(last_y, last_y);
    let candidate_gamma = if yy > 0.0 {
        dot(last_s, last_y) / yy
    } else {
        1.0
    };
    let gamma = if candidate_gamma.is_finite() && candidate_gamma > 0.0 {
        candidate_gamma
    } else {
        1.0
    };
    let mut r: Vec<f64> = q.iter().map(|value| gamma * value).collect();
    for idx in 0..m {
        let beta = rho_history[idx] * dot(&y_history[idx], &r);
        add_scaled_in_place(&mut r, &s_history[idx], alpha[idx] - beta);
    }
    r.iter().map(|value| -value).collect()
}

fn validate_options(initial: &[f64], options: &LbfgsOptions) -> Result<()> {
    if initial.is_empty() {
        return Err(GxtbError::InvalidInput(
            "L-BFGS initial point must not be empty".to_string(),
        ));
    }
    if options.max_iterations == 0 || options.max_line_search == 0 || options.history_size == 0 {
        return Err(GxtbError::InvalidInput(
            "L-BFGS iteration, line-search, and history limits must be positive".to_string(),
        ));
    }
    if options.initial_step <= 0.0 || !options.initial_step.is_finite() {
        return Err(GxtbError::InvalidInput(
            "L-BFGS initial step must be positive and finite".to_string(),
        ));
    }
    if options
        .max_step_norm
        .is_some_and(|limit| !limit.is_finite() || limit <= 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "L-BFGS maximum trial displacement must be positive and finite".to_string(),
        ));
    }
    Ok(())
}

fn validate_gradient_len(expected: usize, actual: usize, context: &str) -> Result<()> {
    if expected != actual {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{expected} gradient values"),
            actual: format!("{actual} gradient values"),
        });
    }
    Ok(())
}

fn flatten_positions(molecule: &Molecule) -> Vec<f64> {
    molecule
        .atoms()
        .iter()
        .flat_map(|atom| atom.position)
        .collect()
}

fn flatten_gradient(gradient: &[[f64; 3]]) -> Vec<f64> {
    gradient.iter().flat_map(|row| *row).collect()
}

fn unflatten_gradient(values: &[f64]) -> Result<Vec<[f64; 3]>> {
    if !values.len().is_multiple_of(3) {
        return Err(GxtbError::DimensionMismatch {
            context: "flat Cartesian gradient".to_string(),
            expected: "a multiple of 3 values".to_string(),
            actual: format!("{} values", values.len()),
        });
    }
    Ok(values
        .chunks_exact(3)
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect())
}

fn molecule_from_flat(
    atomic_numbers: &[u8],
    total_charge: i32,
    spin_multiplicity: u8,
    flat: &[f64],
) -> Result<Molecule> {
    if flat.len() != 3 * atomic_numbers.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "flat molecular coordinates".to_string(),
            expected: format!("{} coordinate values", 3 * atomic_numbers.len()),
            actual: format!("{} coordinate values", flat.len()),
        });
    }
    let atoms = atomic_numbers
        .iter()
        .enumerate()
        .map(|(atom, &atomic_number)| Atom {
            atomic_number,
            position: [flat[3 * atom], flat[3 * atom + 1], flat[3 * atom + 2]],
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, total_charge, spin_multiplicity)
}

fn add_scaled(lhs: &[f64], rhs: &[f64], scale: f64) -> Vec<f64> {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(l, r)| l + scale * r)
        .collect()
}

fn add_scaled_in_place(lhs: &mut [f64], rhs: &[f64], scale: f64) {
    for (l, r) in lhs.iter_mut().zip(rhs.iter()) {
        *l += scale * r;
    }
}

fn subtract(lhs: &[f64], rhs: &[f64]) -> Vec<f64> {
    lhs.iter().zip(rhs.iter()).map(|(l, r)| l - r).collect()
}

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(l, r)| l * r).sum()
}

fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        norm(values) / (values.len() as f64).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shallow_positive_curvature_uses_history_to_reach_the_known_minimum() {
        let options = LbfgsOptions {
            gradient_rms_tolerance: 1.0e-12,
            max_iterations: 20,
            ..Default::default()
        };
        let result = lbfgs_minimize(&[1.0], &options, |x| {
            Ok((0.5e-6 * x[0] * x[0], vec![1.0e-6 * x[0]]))
        })
        .unwrap();
        assert!(
            result.converged && result.point[0].abs() < 1.0e-6,
            "{:?}",
            result
        );
        assert!(result.iterations <= 3);
    }
    use std::f64::consts::PI;

    #[test]
    fn trial_displacement_limit_applies_before_evaluation() {
        let options = LbfgsOptions {
            max_step_norm: Some(0.2),
            ..Default::default()
        };
        let mut evaluated = Vec::new();
        let (_, _, _, displacement) =
            line_search(&[0.0], 0.0, &[-1.0], &[1.0e8], 1.0, &options, &mut |x| {
                evaluated.push(x[0]);
                Ok((-x[0], vec![-1.0]))
            })
            .unwrap();
        assert_eq!(evaluated.len(), 1);
        assert!((displacement - 0.2).abs() < 1.0e-14);
    }

    #[test]
    fn an_out_of_domain_trial_backtracks_without_accepting_that_point() {
        let options = LbfgsOptions::default();
        for message in [
            "generated restricted SCF did not converge in 500 cycles",
            "softmin exchange images: the cell is too small (or too skewed) for the smooth minimum-image convention",
        ] {
            let mut attempts = 0;
            let (point, energy, _, _) =
                line_search(&[1.0], 1.0, &[2.0], &[-2.0], 1.0, &options, &mut |x| {
                    attempts += 1;
                    if x[0] < 0.0 {
                        Err(GxtbError::InvalidInput(message.into()))
                    } else {
                        Ok((x[0] * x[0], vec![2.0 * x[0]]))
                    }
                })
                .unwrap();
            assert_eq!(attempts, 2);
            assert_eq!(point, vec![0.0]);
            assert_eq!(energy, 0.0);
        }
    }

    #[test]
    fn exhausted_line_search_keeps_the_accepted_point_and_refreshes_caches() {
        let mut last_point = f64::NAN;
        let options = LbfgsOptions {
            max_line_search: 2,
            ..Default::default()
        };
        // An inconsistent gradient makes every purported descent trial rise.
        // This reproduces exhaustion without depending on SCF roundoff.
        let result = lbfgs_minimize(&[1.0], &options, |x| {
            last_point = x[0];
            Ok((x[0] * x[0], vec![-2.0 * x[0]]))
        })
        .expect("stalled result");
        assert!(!result.converged);
        assert_eq!(result.point, vec![1.0]);
        assert_eq!(result.energy, 1.0);
        assert_eq!(result.gradient, vec![-2.0]);
        assert_eq!(last_point, 1.0);
    }

    #[test]
    fn exhausted_line_search_does_not_accept_an_infinite_barrier() {
        let options = LbfgsOptions {
            max_line_search: 1,
            ..Default::default()
        };
        let result = lbfgs_minimize(&[1.0], &options, |x| {
            if x[0] == 1.0 {
                Ok((1.0, vec![2.0]))
            } else {
                Ok((f64::INFINITY, vec![0.0]))
            }
        })
        .expect("stalled result");
        assert!(!result.converged);
        assert_eq!(result.point, vec![1.0]);
        assert!(result.energy.is_finite());
    }

    /// Synthetic periodic model with a closed-form, mutually consistent
    /// (energy, atomic gradient, stress): `E = a(V−V₀)² + b Σ_{i<j}(|r_ij|²−d_ij²)²`
    /// (home-cell pair distances; the additional-strain derivative gives
    /// `σ = 2a(V−V₀)δ + (4b/V)Σ s_ij·r_ij⊗r_ij`).
    fn synthetic_periodic_model(
        molecule: &Molecule,
        a: f64,
        v0: f64,
        b: f64,
        d2: &[f64],
    ) -> (f64, Vec<[f64; 3]>, [[f64; 3]; 3]) {
        let nat = molecule.len();
        let volume = molecule.cell().expect("cell").volume();
        let mut energy = a * (volume - v0) * (volume - v0);
        let mut gradient = vec![[0.0; 3]; nat];
        let mut stress = [[0.0; 3]; 3];
        for alpha in 0..3 {
            stress[alpha][alpha] += 2.0 * a * (volume - v0);
        }
        let mut pair = 0;
        for i in 0..nat {
            for j in (i + 1)..nat {
                let ri = molecule.atoms()[i].position;
                let rj = molecule.atoms()[j].position;
                let rij = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
                let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
                let s = r2 - d2[pair];
                energy += b * s * s;
                for alpha in 0..3 {
                    gradient[i][alpha] += 4.0 * b * s * rij[alpha];
                    gradient[j][alpha] -= 4.0 * b * s * rij[alpha];
                    for beta in 0..3 {
                        stress[alpha][beta] += 4.0 * b * s * rij[alpha] * rij[beta] / volume;
                    }
                }
                pair += 1;
            }
        }
        (energy, gradient, stress)
    }

    fn synthetic_cell_molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.1, 0.2, -0.1],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.9, 0.4, 0.3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.5, 2.1, 1.7],
                },
            ],
            0,
        )
        .expect("atoms")
        .with_cell(
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.6, 8.0, 0.0], [-0.4, 0.5, 9.0]])
                .expect("cell"),
        )
    }

    /// FD gate for the periodic-cell DOF parametrization: the mapped flat
    /// gradient (atomic chain through F + `V·σ·F⁻¹` Voigt cell block) must
    /// match central differences of the synthetic model energy in DOF space
    /// at a NONZERO strain point.
    #[test]
    fn periodic_cell_dof_gradient_matches_finite_differences() {
        let molecule = synthetic_cell_molecule();
        let reference_cell = molecule.cell().expect("cell").clone();
        let atomic_numbers = molecule.atomic_numbers();
        let cell_factor = 2.5;
        let (a, v0, b) = (3.0e-4, 520.0, 2.0e-3);
        let d2 = [3.4, 6.1, 4.8];

        let mut flat = flatten_positions(&molecule);
        flat.extend_from_slice(&[0.02, -0.015, 0.01, 0.008, -0.006, 0.012]);

        let energy_at = |flat: &[f64]| -> f64 {
            let (trial, _) =
                periodic_trial_from_flat(&atomic_numbers, 0, 1, &reference_cell, flat, cell_factor)
                    .expect("trial");
            synthetic_periodic_model(&trial, a, v0, b, &d2).0
        };

        let (trial, deformation) =
            periodic_trial_from_flat(&atomic_numbers, 0, 1, &reference_cell, &flat, cell_factor)
                .expect("trial");
        let (_, gradient, stress) = synthetic_periodic_model(&trial, a, v0, b, &d2);
        let analytic = periodic_flat_gradient(
            &deformation,
            trial.cell().expect("cell").volume(),
            &gradient,
            &stress,
            cell_factor,
        )
        .expect("flat gradient");

        let step = 1.0e-6;
        for component in 0..flat.len() {
            let mut plus = flat.clone();
            plus[component] += step;
            let mut minus = flat.clone();
            minus[component] -= step;
            let fd = (energy_at(&plus) - energy_at(&minus)) / (2.0 * step);
            assert!(
                (analytic[component] - fd).abs() < 1.0e-7 * (1.0 + fd.abs()),
                "periodic DOF gradient mismatch at component {component}: \
                 analytic {} vs FD {fd}",
                analytic[component]
            );
        }
    }

    /// End-to-end synthetic relaxation: from a strained cell and displaced
    /// atoms, the combined optimizer must reach the model's known minimum
    /// (V = V₀, |r_ij|² = d_ij²) with near-zero stress.
    #[test]
    fn periodic_cell_optimization_reaches_synthetic_minimum() {
        let molecule = synthetic_cell_molecule();
        let (a, b) = (3.0e-4, 2.0e-3);
        let v0 = 0.93 * molecule.cell().expect("cell").volume();
        let d2 = [3.4, 6.1, 4.8];

        let mut options = LbfgsOptions::default();
        options.max_iterations = 400;
        options.gradient_rms_tolerance = 1.0e-9;
        options.initial_step = 0.1;
        let result = optimize_periodic_cell(&molecule, &options, 3.0, |trial| {
            Ok(synthetic_periodic_model(trial, a, v0, b, &d2))
        })
        .expect("periodic optimization");

        assert!(result.converged, "synthetic cell relaxation not converged");
        let volume = result.molecule.cell().expect("cell").volume();
        assert!(
            (volume - v0).abs() < 1.0e-4 * v0,
            "volume {volume} vs target {v0}"
        );
        let mut pair = 0;
        for i in 0..3 {
            for j in (i + 1)..3 {
                let ri = result.molecule.atoms()[i].position;
                let rj = result.molecule.atoms()[j].position;
                let r2 = (0..3)
                    .map(|k| (ri[k] - rj[k]) * (ri[k] - rj[k]))
                    .sum::<f64>();
                assert!(
                    (r2 - d2[pair]).abs() < 1.0e-5,
                    "pair ({i},{j}) distance² {r2} vs target {}",
                    d2[pair]
                );
                pair += 1;
            }
        }
        let max_stress = result
            .stress
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_stress < 1.0e-8, "residual stress {max_stress:.3e}");
    }

    /// A small first step must not shorten the quasi-Newton steps after it, and
    /// energies rounded to twelve digits must not stop the search early.
    #[test]
    fn a_cautious_first_step_leaves_the_later_ones_alone() {
        let curvature = [0.9, 0.05, 0.3, 0.012];
        for initial_step in [1.0, 0.05, 1.0e-3] {
            let options = LbfgsOptions {
                initial_step,
                gradient_rms_tolerance: 1.0e-9,
                ..Default::default()
            };
            let result = lbfgs_minimize(&[1.0, -0.7, 0.4, 0.9], &options, |x| {
                let energy: f64 = x.iter().zip(curvature).map(|(x, k)| 0.5 * k * x * x).sum();
                let gradient = x.iter().zip(curvature).map(|(x, k)| k * x).collect();
                Ok((-100.0 + (energy * 1.0e10).round() / 1.0e10, gradient))
            })
            .expect("quadratic");
            assert!(result.converged, "first step {initial_step}");
            assert!(result.iterations < 25, "{initial_step}: {} iterations", result.iterations);
        }
    }

    #[test]
    fn lbfgs_minimizes_shifted_quadratic() {
        let target = vec![1.0, -2.0, 0.5];
        let initial = vec![4.0, 1.0, -1.0];
        let result = lbfgs_minimize(&initial, &LbfgsOptions::default(), |x| {
            let diff = subtract(x, &target);
            Ok((0.5 * dot(&diff, &diff), diff))
        })
        .unwrap();
        assert!(result.converged);
        assert!(result.energy < 1.0e-16);
        assert!(
            subtract(&result.point, &target)
                .iter()
                .all(|v| v.abs() < 1.0e-8)
        );
    }

    #[test]
    fn lbfgs_observer_streams_initial_and_accepted_points() {
        let target = vec![1.0, -2.0, 0.5];
        let initial = vec![4.0, 1.0, -1.0];
        let mut records = Vec::new();
        let result = lbfgs_minimize_with_observer(
            &initial,
            &LbfgsOptions::default(),
            |x| {
                let diff = subtract(x, &target);
                Ok((0.5 * dot(&diff, &diff), diff))
            },
            |iteration, point, gradient| {
                records.push((
                    iteration.iteration,
                    point.to_vec(),
                    gradient.to_vec(),
                    iteration.energy,
                ));
                Ok(())
            },
        )
        .unwrap();
        assert!(result.converged);
        assert_eq!(records[0].0, 0);
        assert_eq!(records[0].1, initial);
        assert_eq!(records.len(), result.iterations + 1);
        assert!(
            records
                .last()
                .unwrap()
                .1
                .iter()
                .zip(target.iter())
                .all(|(actual, expected)| (actual - expected).abs() < 1.0e-8)
        );
    }

    #[test]
    fn geometry_optimizer_handles_requested_molecule_set() {
        for target in requested_geometry_cases() {
            let start = displaced(&target);
            let target_flat = flatten_positions(&target);
            let options = LbfgsOptions {
                gradient_rms_tolerance: 1.0e-9,
                max_iterations: 40,
                ..LbfgsOptions::default()
            };
            let result = optimize_molecule(&start, &options, |mol| {
                let flat = flatten_positions(mol);
                let diff = subtract(&flat, &target_flat);
                Ok((0.5 * dot(&diff, &diff), unflatten_gradient(&diff)?))
            })
            .unwrap();
            assert!(result.converged);
            assert!(result.energy < 1.0e-14);
        }
    }

    fn displaced(molecule: &Molecule) -> Molecule {
        let atoms = molecule
            .atoms()
            .iter()
            .enumerate()
            .map(|(idx, atom)| Atom {
                atomic_number: atom.atomic_number,
                position: [
                    atom.position[0] + 0.03 * ((idx % 3) as f64 - 1.0),
                    atom.position[1] - 0.02 * ((idx % 5) as f64 - 2.0),
                    atom.position[2] + 0.01 * ((idx % 7) as f64 - 3.0),
                ],
            })
            .collect();
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .unwrap()
    }

    fn requested_geometry_cases() -> Vec<Molecule> {
        vec![
            water(),
            benzene(),
            ammonia(),
            ferrocene(),
            arsenic_benzene_cluster(),
            phosphorus_trifluoride(),
            cobalt_tetracarbonyl(),
            zeise_salt_model(),
            glycine(),
            fullerene(),
            naphthalene_dimer(),
        ]
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.8, 0.0, 1.2]),
                atom(1, [-1.8, 0.0, 1.2]),
            ],
            0,
        )
        .unwrap()
    }

    fn ammonia() -> Molecule {
        Molecule::new(
            vec![
                atom(7, [0.0, 0.0, 0.2]),
                atom(1, [1.7, 0.0, -0.5]),
                atom(1, [-0.85, 1.47, -0.5]),
                atom(1, [-0.85, -1.47, -0.5]),
            ],
            0,
        )
        .unwrap()
    }

    fn benzene() -> Molecule {
        aromatic_ring(6, 2.64, 4.08, [0.0, 0.0, 0.0], 0.0)
    }

    fn ferrocene() -> Molecule {
        let mut atoms = vec![atom(26, [0.0, 0.0, 0.0])];
        atoms.extend(cyclopentadienyl_ring(1.0, 2.0, 3.0));
        atoms.extend(cyclopentadienyl_ring(-1.0, 2.0, 3.0));
        Molecule::new(atoms, 0).unwrap()
    }

    // A 37-atom As + 3x benzene van der Waals cluster (NOT bonded AsPh3); a
    // large heavy-element optimizer stress case.
    fn arsenic_benzene_cluster() -> Molecule {
        let mut atoms = vec![atom(33, [0.0, 0.0, 0.0])];
        for group in 0..3 {
            let angle = 2.0 * PI * group as f64 / 3.0;
            let center = [3.8 * angle.cos(), 3.8 * angle.sin(), 0.6];
            let ring = aromatic_ring_atoms(6, 2.55, 3.95, center, angle + 0.2);
            atoms.extend(ring);
        }
        Molecule::new(atoms, 0).unwrap()
    }

    fn phosphorus_trifluoride() -> Molecule {
        Molecule::new(
            vec![
                atom(15, [0.0, 0.0, 0.0]),
                atom(9, [2.8, 0.0, -0.7]),
                atom(9, [-1.4, 2.42, -0.7]),
                atom(9, [-1.4, -2.42, -0.7]),
            ],
            0,
        )
        .unwrap()
    }

    fn cobalt_tetracarbonyl() -> Molecule {
        let axes = tetrahedral_axes();
        let mut atoms = vec![atom(27, [0.0, 0.0, 0.0])];
        for axis in axes {
            atoms.push(atom(6, scale3(axis, 3.4)));
            atoms.push(atom(8, scale3(axis, 5.5)));
        }
        Molecule::new(atoms, -1).unwrap()
    }

    fn zeise_salt_model() -> Molecule {
        Molecule::new(
            vec![
                atom(78, [0.0, 0.0, 0.0]),
                atom(17, [3.9, 0.0, 0.0]),
                atom(17, [-1.9, 3.3, 0.0]),
                atom(17, [-1.9, -3.3, 0.0]),
                atom(6, [0.0, 0.9, 2.2]),
                atom(6, [0.0, -0.9, 2.2]),
                atom(1, [0.0, 1.8, 3.8]),
                atom(1, [0.0, 1.8, 0.8]),
                atom(1, [0.0, -1.8, 3.8]),
                atom(1, [0.0, -1.8, 0.8]),
                atom(19, [0.0, 0.0, 6.5]),
            ],
            -1,
        )
        .unwrap()
    }

    fn glycine() -> Molecule {
        Molecule::new(
            vec![
                atom(7, [-2.2, 0.0, 0.0]),
                atom(6, [0.0, 0.0, 0.0]),
                atom(6, [2.6, 0.0, 0.0]),
                atom(8, [3.6, 1.8, 0.0]),
                atom(8, [3.6, -1.8, 0.0]),
                atom(1, [-3.0, 1.4, 0.0]),
                atom(1, [-3.0, -1.4, 0.0]),
                atom(1, [-0.2, 1.7, 0.0]),
                atom(1, [-0.2, -1.7, 0.0]),
                atom(1, [4.8, -1.8, 0.0]),
            ],
            0,
        )
        .unwrap()
    }

    fn fullerene() -> Molecule {
        let mut atoms = Vec::new();
        let n = 60usize;
        let radius = 6.7;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let theta = PI * (3.0 - 5.0_f64.sqrt()) * i as f64;
            atoms.push(atom(
                6,
                [
                    radius * r * theta.cos(),
                    radius * r * theta.sin(),
                    radius * z,
                ],
            ));
        }
        Molecule::new(atoms, 0).unwrap()
    }

    fn naphthalene_dimer() -> Molecule {
        let mut atoms = naphthalene_atoms([0.0, 0.0, -3.2]);
        atoms.extend(naphthalene_atoms([1.2, 0.4, 3.2]));
        Molecule::new(atoms, 0).unwrap()
    }

    fn aromatic_ring(
        n: usize,
        carbon_radius: f64,
        hydrogen_radius: f64,
        center: [f64; 3],
        phase: f64,
    ) -> Molecule {
        Molecule::new(
            aromatic_ring_atoms(n, carbon_radius, hydrogen_radius, center, phase),
            0,
        )
        .unwrap()
    }

    fn aromatic_ring_atoms(
        n: usize,
        carbon_radius: f64,
        hydrogen_radius: f64,
        center: [f64; 3],
        phase: f64,
    ) -> Vec<Atom> {
        let mut atoms = Vec::new();
        for i in 0..n {
            let angle = phase + 2.0 * PI * i as f64 / n as f64;
            atoms.push(atom(
                6,
                [
                    center[0] + carbon_radius * angle.cos(),
                    center[1] + carbon_radius * angle.sin(),
                    center[2],
                ],
            ));
        }
        for i in 0..n {
            let angle = phase + 2.0 * PI * i as f64 / n as f64;
            atoms.push(atom(
                1,
                [
                    center[0] + hydrogen_radius * angle.cos(),
                    center[1] + hydrogen_radius * angle.sin(),
                    center[2],
                ],
            ));
        }
        atoms
    }

    fn cyclopentadienyl_ring(z: f64, carbon_radius: f64, hydrogen_radius: f64) -> Vec<Atom> {
        let mut atoms = Vec::new();
        for i in 0..5 {
            let angle = 2.0 * PI * i as f64 / 5.0 + if z > 0.0 { 0.0 } else { PI / 5.0 };
            atoms.push(atom(
                6,
                [carbon_radius * angle.cos(), carbon_radius * angle.sin(), z],
            ));
        }
        for i in 0..5 {
            let angle = 2.0 * PI * i as f64 / 5.0 + if z > 0.0 { 0.0 } else { PI / 5.0 };
            atoms.push(atom(
                1,
                [
                    hydrogen_radius * angle.cos(),
                    hydrogen_radius * angle.sin(),
                    z,
                ],
            ));
        }
        atoms
    }

    fn naphthalene_atoms(center: [f64; 3]) -> Vec<Atom> {
        let carbons = [
            [-2.6, 0.0, 0.0],
            [-1.3, 2.25, 0.0],
            [1.3, 2.25, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, -2.25, 0.0],
            [-1.3, -2.25, 0.0],
            [-3.9, 2.25, 0.0],
            [-5.2, 0.0, 0.0],
            [-3.9, -2.25, 0.0],
            [3.9, 0.0, 0.0],
        ];
        let hydrogens = [
            [-3.9, 4.05, 0.0],
            [-6.2, 0.0, 0.0],
            [-3.9, -4.05, 0.0],
            [3.9, 2.0, 0.0],
            [5.8, 0.0, 0.0],
            [3.9, -2.0, 0.0],
            [1.3, 4.1, 0.0],
            [1.3, -4.1, 0.0],
        ];
        carbons
            .into_iter()
            .map(|p| atom(6, add3(p, center)))
            .chain(hydrogens.into_iter().map(|p| atom(1, add3(p, center))))
            .collect()
    }

    fn tetrahedral_axes() -> [[f64; 3]; 4] {
        let inv = 1.0 / 3.0_f64.sqrt();
        [
            [inv, inv, inv],
            [inv, -inv, -inv],
            [-inv, inv, -inv],
            [-inv, -inv, inv],
        ]
    }

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    fn scale3(a: [f64; 3], scale: f64) -> [f64; 3] {
        [a[0] * scale, a[1] * scale, a[2] * scale]
    }
}
