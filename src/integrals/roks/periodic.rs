// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Primitive-cell observables of the ROKS reference on a `k` mesh, and the
//! analytic strain derivative of its free energy (theory §31.2b).
//!
//! The full Γ-centered mesh is the Born–von Kármán torus. On it the shared
//! orbitals of the two spins are real combinations of the `±k` Bloch orbitals,
//! so the restricted minimization over ONE orbital set, at fixed `N_α`, `N_β`
//! of the torus, is the `k`-point ROKS whenever its density is translation
//! invariant. That is measured on the result and required, not assumed: a
//! minimum that breaks the primitive translation is a different (supercell)
//! state and is refused.

use super::*;
use crate::integrals::kscf::KpointSpec;

/// What [`periodic_roks`] evaluates beside the energy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeriodicRoksRequest {
    /// The Cartesian gradient per primitive cell.
    pub gradient: bool,
    /// The analytic stress tensor.
    pub stress: bool,
    /// The Cartesian Hessian of the cell-periodic displacements.
    pub hessian: bool,
}

/// A ROKS reference on a `k` mesh, normalized per primitive cell.
#[derive(Clone, Debug)]
pub struct PeriodicRoks {
    /// The full Γ-centered mesh.
    pub grid: [usize; 3],
    /// The primitive cells of the torus.
    pub replicas: usize,
    /// The reference on the whole torus (its energies are `replicas`-fold).
    pub supercell: RoksReference,
    /// `max |P^σ_{(T+T')μ, (T'+0)ν} − P^σ_{Tμ,0ν}|`: the translation defect.
    pub translation_residual: f64,
    /// Total (free) energy per primitive cell (Eh).
    pub energy_total: f64,
    /// `dA/dR` per primitive cell (Eh/bohr).
    pub gradient: Option<Vec<[f64; 3]>>,
    /// `σ = (1/V) dA/dε` (Eh/bohr³).
    pub stress: Option<[[f64; 3]; 3]>,
    /// `d²A/dR²` per primitive cell for `q = 0` displacements (Eh/bohr²).
    pub hessian: Option<Matrix>,
    /// `max |H − Hᵀ|` of the Hessian, which is not symmetrized.
    pub hessian_asymmetry: Option<f64>,
}

/// The largest translation defect a Bloch-periodic density may carry.
const TRANSLATION_TOLERANCE: f64 = 1.0e-6;

/// The analytic stress of a converged ROKS reference: the strain derivative of
/// the (free) energy at fixed `N_α`, `N_β`. Every term of the production
/// analytic stress is the explicit strain derivative of the unrestricted
/// functional at given spin densities, and orthonormality enters through
/// `−⟨W, S^{(ε)}⟩`; both hold for the ROKS densities with
/// `W = C·½(ε + εᵀ)·Cᵀ`, exactly as in the nuclear gradient. `refilled` is the
/// state [`roks_gradient_at_reference`] returned.
fn roks_stress_at_reference(
    calculator: &crate::calculator::GxtbCalculator,
    options: &GeneratedScfOptions,
    refilled: &GeneratedScfState,
) -> Result<[[f64; 3]; 3]> {
    if options.nn_shifts.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the ROKS stress with NN parameter shifts".to_string(),
            stage: "the analytic stress (it reads the unshifted parameters)".to_string(),
        });
    }
    if options.include_ofx && !(options.include_mfx && options.include_mfx_bocorr) {
        return Err(GxtbError::InvalidInput(
            "the ROKS stress needs the unified exchange (MFX, BOCORR and OFX together)".to_string(),
        ));
    }
    let molecule = refilled.scc_potential.molecule.clone();
    crate::calculator::periodic_analytic_stress_from_state(calculator, &molecule, options, refilled)
}

/// The ROKS reference of a primitive cell on the full mesh
/// `options.kpoint_grid` (`[1, 1, 1]` when absent), with the requested
/// derivatives of its (free) energy at fixed `N_α`, `N_β` per cell.
///
/// # Errors
/// As [`restricted_open_shell_reference`]; a missing cell or a mesh along a
/// vacuum axis; an unconverged reference; a density that breaks the primitive
/// translation (a zero-temperature filling that cuts a degenerate band group,
/// or a genuinely lower symmetry-broken state).
pub fn periodic_roks(
    calculator: &crate::calculator::GxtbCalculator,
    primitive: &Molecule,
    options: &GeneratedScfOptions,
    gradient_tolerance: f64,
    request: PeriodicRoksRequest,
) -> Result<PeriodicRoks> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic ROKS requires a lattice".to_string(),
        ));
    }
    let mut options = options.clone();
    let grid = options.kpoint_grid.take().unwrap_or([1; 3]);
    // The torus holds every k of the mesh; folding ±k samples the same sum.
    options.reduce_kpoints_by_time_reversal = false;
    options.derivative_streaming = false;
    options.include_derivative_buffers = request.gradient || request.stress || request.hessian;
    options.need_hessian = request.hessian;
    let torus = crate::periodic::supercell(primitive, grid)?;
    let replicas: usize = grid.iter().product();
    let mut generated = open_shell_seed_state(calculator, &torus, &options)?;
    let lattice = torus.cell().ok_or_else(|| {
        GxtbError::InvalidInput("periodic ROKS: the torus lost its lattice".to_string())
    })?;
    let spec = KpointSpec::from_supercell(lattice, grid, generated.overlap.nrows())?;
    // The start: natural orbitals of the translation-averaged UHF density, so
    // that a symmetry-broken UHF solution does not pick the branch.
    if replicas > 1
        && let Some(unrestricted) = generated.unrestricted_scf.as_mut()
    {
        unrestricted.density = translation_average(&spec, &unrestricted.density).0;
    }
    let reference = roks_from_unrestricted_state(
        &mut generated,
        &options,
        gradient_tolerance,
        RoksDriver::Both,
        (replicas > 1).then_some(&spec),
    )?;
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "periodic ROKS: the reference did not converge (max |g| {:.3e} after {} cycles)",
            reference.gradient_max, reference.cycles
        )));
    }
    let translation_residual = [&reference.alpha_density, &reference.beta_density]
        .into_iter()
        .map(|density| translation_average(&spec, density).1)
        .fold(0.0_f64, f64::max);
    if translation_residual > TRANSLATION_TOLERANCE {
        return Err(GxtbError::InvalidInput(format!(
            "periodic ROKS: the density breaks the primitive translation by \
             {translation_residual:.3e} on the {grid:?} mesh, so it is not a Bloch state. A \
             zero-temperature filling that cuts a degenerate band group does this; use a finite \
             electronic temperature or another mesh"
        )));
    }
    let scale = 1.0 / replicas as f64;
    let (gradient, refilled) = roks_energy_and_gradient(calculator, &generated, &reference)?;
    let stress = request
        .stress
        .then(|| roks_stress_at_reference(calculator, &options, &refilled))
        .transpose()?;
    let mut hessian = None;
    let mut hessian_asymmetry = None;
    if request.hessian {
        let (cell_hessian, _) = crate::response::mrsf::hessian::roks_hessian_with_legs(
            calculator,
            &torus,
            &options,
            crate::response::mrsf::hessian::RoksStationaryPoint {
                generated: &mut generated,
                refilled: &refilled,
                reference: &reference,
                gradient: &gradient,
            },
            1.0e-10,
            replicas,
        )?;
        hessian_asymmetry = Some(cell_hessian.asymmetry);
        hessian = Some(cell_hessian.matrix);
    }
    let folded_gradient = request.gradient.then(|| {
        let mut out = vec![[0.0; 3]; primitive.len()];
        for cell in gradient.gradient.chunks_exact(primitive.len()) {
            for (target, value) in out.iter_mut().zip(cell) {
                for axis in 0..3 {
                    target[axis] += scale * value[axis];
                }
            }
        }
        out
    });
    Ok(PeriodicRoks {
        grid,
        replicas,
        supercell: reference,
        translation_residual,
        energy_total: scale * gradient.energy_total,
        gradient: folded_gradient,
        stress,
        hessian,
        hessian_asymmetry,
    })
}

/// The average of `matrix` over the primitive translations of the torus and
/// its largest deviation from it.
pub(super) fn translation_average(spec: &KpointSpec, matrix: &Matrix) -> (Matrix, f64) {
    let n = spec.nao_prim;
    let cells = spec.n_cells();
    let mut images = vec![Matrix::zeros(n, n); cells];
    for row in 0..cells {
        for col in 0..cells {
            let image = &mut images[spec.torus_difference(row, col)];
            for i in 0..n {
                for j in 0..n {
                    image[(i, j)] += matrix[(row * n + i, col * n + j)] / cells as f64;
                }
            }
        }
    }
    let mut average = Matrix::zeros(n * cells, n * cells);
    let mut defect = 0.0_f64;
    for row in 0..cells {
        for col in 0..cells {
            let image = &images[spec.torus_difference(row, col)];
            for i in 0..n {
                for j in 0..n {
                    let value = image[(i, j)];
                    defect = defect.max((matrix[(row * n + i, col * n + j)] - value).abs());
                    average[(row * n + i, col * n + j)] = value;
                }
            }
        }
    }
    (average, defect)
}
