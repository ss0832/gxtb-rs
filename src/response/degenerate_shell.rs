// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Open-shell references that break a symmetry of their own geometry.
//!
//! # The problem
//!
//! A radical whose partly filled shell is degenerate in the symmetry of its
//! nuclear frame (the e shell of CH₃O at C₃ᵥ, the e₁ shells of C₅H₅ and
//! C₆H₆⁺, the t₂ shell of CH₄⁺ at T_d) has several unrestricted solutions:
//! the SCF fills one component of the shell, and which one depends on where
//! it started. Those solutions are stationary points of the energy in the
//! orbital rotations that turn one component into another. Some are minima,
//! some saddles (the orbital Hessian has a negative eigenvalue there, and
//! the response solver refuses them), and at a minimum the turn is soft: its
//! curvature is small (5.5e-6 Eh for CH₃O, 1.8e-4 to 5e-4 Eh for the others,
//! against 0.08 Eh and more for NO₂, CH₃ or water) while a displacement or a
//! field couples to it at first order, so the response carries a large
//! `v²/c` term. At the default SCF tolerances that term was resolved only to
//! a few per cent (the CH₃O Hessian's soft frequency by 5 %, its
//! polarizability by 30 %, between orientations of the same molecule), and
//! it was returned without a warning; a start that landed on a saddle was
//! refused. This module is the generalisation of [`super::pi_orientation`]
//! (which treats the continuous axial symmetry of nearly linear molecules)
//! to the discrete symmetries that allow a degenerate shell.
//!
//! # What is done
//!
//! 1. [`degeneracy_operations`]: the rotations and rotation-reflections of
//!    order 3 and more that carry the nuclear frame onto itself to within
//!    [`GEOMETRY_REACH`] (a degenerate irreducible representation needs one:
//!    a proper axis `C_n`, n ≥ 3, or an improper `S₄`, `S₆`, `S₈`).
//! 2. [`assess`]: under each, how far the spin density is from symmetric
//!    (Mulliken spin populations carried by the atom permutation, and the
//!    second moment of the spin density about the centre of mass carried by
//!    the rotation), against how far the geometry is. A state whose
//!    asymmetry is not explained by the geometry's
//!    ([`orientation_rules::breaks_symmetry`]) has filled one component of a
//!    degenerate shell.
//! 3. [`settle_degenerate_shell`], only for such a state: the SCF is
//!    converged tightly, the orbital Hessian's lowest eigenvalue is computed,
//!    a saddle is followed down to a minimum, and the neighbouring minima
//!    (reached by turning the occupied orbitals along the soft eigenvector)
//!    are compared by energy; the lowest is kept.
//!
//! An ordinary molecule pays for step 1 (a few permutation tests, no
//! electronic work) and, when it has such an axis and an open shell, for the
//! population and second-moment comparison of step 2; nothing else.
//!
//! # Not covered
//!
//! - A degenerate shell on atoms that lie on every symmetry element (the d
//!   shell of a metal on the axis) whose broken component has the same
//!   Mulliken populations and the same second moment as the symmetric
//!   state (an e₂ pair about a C_n axis, n ≥ 5): the comparison of step 2
//!   does not see it.
//! - Single atoms (their symmetry is continuous; the turn is a rigid
//!   rotation and is not soft but null).
//! - Restricted open-shell references, smeared occupations and references
//!   in an external field.
//!
//! [`orientation_rules::breaks_symmetry`]: super::orientation_rules::breaks_symmetry

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ReferenceClass};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::orientation_rules;
use super::stability::{StabilityChannel, StabilityOptions, StabilityReport};

/// How far (bohr) an atom may sit from the image of another for the two to
/// count as carried onto each other. Half the near-linear reach of
/// [`super::pi_orientation`]: a filled shell component is told from the
/// asymmetry the geometry explains only up to about 0.2 bohr
/// ([`super::orientation_rules::ASYMMETRY_SLOPE`]), and a wider reach finds
/// operations that are none (an S₈ of NO₂ at 0.46 bohr).
pub const GEOMETRY_REACH: f64 = 0.25;

/// The SCF residual a settled state is converged to (the same as the
/// oriented π shell's).
pub const SETTLED_RESIDUAL: f64 = super::pi_orientation::ORIENTED_RESIDUAL;

/// Energy resolution (Eh) at which two minima are told apart; below it they
/// are images of one another and either is kept (the first found).
pub const ENERGY_RESOLUTION: f64 = super::pi_orientation::ENERGY_RESOLUTION;

/// Turning angles (radians) along the soft eigenvector at which neighbouring
/// minima are sought: one shell component turned by 30° to 150° into the
/// other covers the period of every axis up to C₆.
const SEARCH_ANGLES: [f64; 5] = [
    std::f64::consts::PI / 6.0,
    std::f64::consts::PI / 3.0,
    std::f64::consts::PI / 2.0,
    2.0 * std::f64::consts::PI / 3.0,
    5.0 * std::f64::consts::PI / 6.0,
];

/// Displacement (bohr) below which the geometry has the symmetry to
/// rounding: the minima are then images of one another and are not
/// compared.
const EXACT_SYMMETRY: f64 = 1.0e-6;

/// Energy (Eh) a turned start must lose to count as a descent, or by which
/// two minima must differ to count as two (above the 1e-12 noise of a
/// tightly converged SCF).
const DESCENT_RESOLUTION: f64 = 1.0e-10;

/// How far (bohr) from the symmetry a tie between minima is decided: the
/// geometry is pushed along its own distortion to this displacement.
const PROBE_DISPLACEMENT: f64 = 0.05;

/// Most descents along a negative eigenvalue before giving up.
const MAX_DESCENTS: usize = 4;

/// One symmetry operation of the nuclear frame.
#[derive(Clone, Debug)]
pub struct SymmetryOperation {
    /// The 3×3 orthogonal matrix (about the centre of mass).
    pub rotation: [[f64; 3]; 3],
    /// `R (x_i − c) + c ≈ x_{permutation[i]}`.
    pub permutation: Vec<usize>,
    /// `max_i |R (x_i − c) + c − x_{π(i)}|` (bohr).
    pub displacement: f64,
    /// The order `n` of the rotation (`S_n` for an improper one).
    pub order: usize,
    /// Rotation-reflection.
    pub improper: bool,
}

/// What [`assess`] found.
#[derive(Clone, Debug)]
pub struct SymmetryAssessment {
    /// The operation under which the state is least symmetric relative to
    /// the geometry, with the state's asymmetry under it.
    pub operation: SymmetryOperation,
    /// `max(max_i |s_π(i) − s_i|, max_ab |(R Q Rᵀ − Q)_ab|)` (electrons;
    /// e·bohr² for the moment).
    pub state_asymmetry: f64,
    /// Whether the state breaks the symmetry ([`orientation_rules::breaks_symmetry`]).
    pub broken: bool,
}

/// What [`settle_degenerate_shell`] did.
#[derive(Clone, Debug)]
pub struct DegenerateShellSettling {
    /// The symmetry the state broke, as `C3`, `S4`, …
    pub symmetry: String,
    /// The geometry's distance from that symmetry (bohr).
    pub displacement: f64,
    /// The asymmetry of the input state.
    pub state_asymmetry: f64,
    /// The electronic energy of the state the SCF stopped on (Eh).
    pub initial_energy: f64,
    /// The lowest orbital-Hessian eigenvalue after the first tight SCF from
    /// that state (Eh). That SCF minimises, so from a saddle on a soft slope
    /// it can already have gone down: compare `initial_energy` with
    /// `minima[0]` to see whether the state moved.
    pub initial_curvature: f64,
    /// The lowest orbital-Hessian eigenvalue of the kept state (Eh).
    pub curvature: f64,
    /// Descents along a negative eigenvalue.
    pub descents: usize,
    /// Electronic energies of the minima compared (Eh), the kept one first.
    pub minima: Vec<f64>,
    /// Whether minima within [`ENERGY_RESOLUTION`] of one another were told
    /// apart on a geometry pushed further along the same distortion.
    pub decided_on_probe: bool,
    /// Whether the kept state is a minimum in the orbital rotations
    /// (`curvature > 0`) converged to [`SETTLED_RESIDUAL`].
    pub settled: bool,
    /// Every `WARNING [reference]` line.
    pub warnings: Vec<String>,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn apply(r: &[[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * x[0] + r[i][1] * x[1] + r[i][2] * x[2])
}

/// Rotation by `angle` about the unit `axis`, followed for an improper
/// operation by the reflection through the plane normal to it.
fn operation_matrix(axis: [f64; 3], angle: f64, improper: bool) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    let [x, y, z] = axis;
    let t = 1.0 - c;
    let r = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ];
    if !improper {
        return r;
    }
    let reflect: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j) - 2.0 * axis[i] * axis[j]));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| reflect[i][k] * r[k][j]).sum()))
}

/// The positions relative to the centre of mass.
fn centred(molecule: &Molecule) -> Result<(Vec<[f64; 3]>, [f64; 3])> {
    let atoms = molecule.atoms();
    let masses: Vec<f64> = atoms
        .iter()
        .map(|a| crate::hessian::atomic_mass(a.atomic_number))
        .collect::<Result<_>>()?;
    let total: f64 = masses.iter().sum();
    let centre: [f64; 3] = std::array::from_fn(|k| {
        atoms.iter().zip(&masses).map(|(a, m)| m * a.position[k]).sum::<f64>() / total
    });
    Ok((atoms.iter().map(|a| sub(a.position, centre)).collect(), centre))
}

/// Map every atom onto the nearest unused atom of its element after `r`;
/// `None` when some atom has none within `reach`.
fn carried(
    elements: &[u8],
    positions: &[[f64; 3]],
    r: &[[f64; 3]; 3],
    reach: f64,
) -> Option<(Vec<usize>, f64)> {
    let n = positions.len();
    let mut used = vec![false; n];
    let mut permutation = vec![0; n];
    let mut worst: f64 = 0.0;
    for i in 0..n {
        let image = apply(r, positions[i]);
        let mut best: Option<(usize, f64)> = None;
        for j in 0..n {
            if used[j] || elements[j] != elements[i] {
                continue;
            }
            let d = norm(sub(image, positions[j]));
            if d <= reach && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((j, d));
            }
        }
        let (j, d) = best?;
        used[j] = true;
        permutation[i] = j;
        worst = worst.max(d);
    }
    Some((permutation, worst))
}

/// The rotations (`C_n`, n = 3…8) and rotation-reflections (`S₄`, `S₆`,
/// `S₈`) about axes through the centre of mass that carry the frame onto
/// itself to within `reach` bohr; the highest order per axis.
///
/// Candidate axes: the principal axes of inertia, the directions of the
/// atoms and of the midpoints of pairs of atoms of one element at one
/// distance from the centre, and of the centroids of triples of the nearest
/// such set (the C₃ axes of the cubic groups pass through faces).
pub fn degeneracy_operations(molecule: &Molecule, reach: f64) -> Result<Vec<SymmetryOperation>> {
    let atoms = molecule.atoms();
    if atoms.len() < 3 {
        return Ok(Vec::new());
    }
    let elements: Vec<u8> = atoms.iter().map(|a| a.atomic_number).collect();
    let (positions, _) = centred(molecule)?;
    let mut inertia = Matrix::zeros(3, 3);
    for (atom, r) in atoms.iter().zip(&positions) {
        let m = crate::hessian::atomic_mass(atom.atomic_number)?;
        let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for a in 0..3 {
            for b in 0..3 {
                inertia[(a, b)] += m * (f64::from(a == b) * r2 - r[a] * r[b]);
            }
        }
    }
    let solved = crate::scf::generalized_symmetric_eigen(&inertia, &Matrix::identity(3))?;
    let mut axes: Vec<[f64; 3]> = (0..3)
        .map(|k| [solved.vectors[(0, k)], solved.vectors[(1, k)], solved.vectors[(2, k)]])
        .collect();
    // Atom-based candidates, bounded so that a large molecule pays O(N²) at
    // most once.
    let n = positions.len();
    let far = |r: [f64; 3]| norm(r) > reach;
    for r in positions.iter().take(64) {
        if far(*r) {
            axes.push(*r);
        }
    }
    let same_shell = |i: usize, j: usize| {
        elements[i] == elements[j] && (norm(positions[i]) - norm(positions[j])).abs() <= reach
    };
    if n <= 64 {
        for i in 0..n {
            for j in (i + 1)..n {
                if same_shell(i, j) {
                    let mid = std::array::from_fn(|k| 0.5 * (positions[i][k] + positions[j][k]));
                    if far(mid) {
                        axes.push(mid);
                    }
                }
            }
        }
        // The nearest set of ≥ 3 equivalent-looking atoms off the centre.
        let mut order: Vec<usize> = (0..n).filter(|&i| far(positions[i])).collect();
        order.sort_by(|&a, &b| norm(positions[a]).total_cmp(&norm(positions[b])));
        if let Some(&first) = order.first() {
            let set: Vec<usize> =
                order.iter().copied().filter(|&j| same_shell(first, j)).take(12).collect();
            for a in 0..set.len() {
                for b in (a + 1)..set.len() {
                    for c in (b + 1)..set.len() {
                        let (i, j, k) = (set[a], set[b], set[c]);
                        let centroid = std::array::from_fn(|q| {
                            (positions[i][q] + positions[j][q] + positions[k][q]) / 3.0
                        });
                        if far(centroid) {
                            axes.push(centroid);
                        }
                    }
                }
            }
        }
    }
    // Unit, one sign, no duplicates.
    let mut unique: Vec<[f64; 3]> = Vec::new();
    for axis in axes {
        let length = norm(axis);
        if !(length > 0.0) {
            continue;
        }
        let mut u = axis.map(|v| v / length);
        let lead = if u[0].abs() > 1e-9 { u[0] } else if u[1].abs() > 1e-9 { u[1] } else { u[2] };
        if lead < 0.0 {
            u = u.map(|v| -v);
        }
        if unique.iter().all(|w| norm(cross(*w, u)) > 1e-3) {
            unique.push(u);
        }
    }
    let mut found = Vec::new();
    for axis in unique {
        let mut best: Option<SymmetryOperation> = None;
        for (order, improper) in
            [(8, false), (8, true), (7, false), (6, false), (6, true), (5, false), (4, false), (4, true), (3, false)]
        {
            if best.as_ref().is_some_and(|b| b.order >= order) {
                continue;
            }
            let angle = 2.0 * std::f64::consts::PI / order as f64;
            let rotation = operation_matrix(axis, angle, improper);
            // An operation that leaves every atom where it was moves none: all
            // atoms sit near its axis (a nearly linear frame, the other
            // module's), and it allows no degenerate shell of its own.
            if let Some((permutation, displacement)) = carried(&elements, &positions, &rotation, reach)
                && permutation.iter().enumerate().any(|(i, &j)| i != j)
            {
                best = Some(SymmetryOperation { rotation, permutation, displacement, order, improper });
            }
        }
        found.extend(best);
    }
    Ok(found)
}

/// The spin density `P^α − P^β` of an unrestricted state.
fn spin_density(generated: &GeneratedScfState) -> Result<Matrix> {
    let es = &generated.electronic_state;
    match (&es.alpha_density, &es.beta_density) {
        (Some(a), Some(b)) => {
            let mut s = a.clone();
            s.add_scaled_assign(b, -1.0)?;
            Ok(s)
        }
        _ => Err(GxtbError::InvalidInput("degenerate shell: not an unrestricted state".into())),
    }
}

/// How far `generated`'s spin density is from symmetric under each of
/// `operations`; the operation with the largest asymmetry relative to its
/// geometric displacement.
pub fn assess(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    operations: &[SymmetryOperation],
) -> Result<Option<SymmetryAssessment>> {
    if operations.is_empty() {
        return Ok(None);
    }
    let spin = spin_density(generated)?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("degenerate shell: no overlap".into()))?;
    let ao_atom = crate::magnetic::gradient::ao_atom_map(&generated.scc_potential);
    let ps = spin.mul(overlap)?;
    let mut populations = vec![0.0; molecule.atoms().len()];
    for (mu, &atom) in ao_atom.iter().enumerate() {
        populations[atom] += ps[(mu, mu)];
    }
    let (_, centre) = centred(molecule)?;
    let powers = [[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]];
    let integrals = crate::multipole::ao_moment_integrals(&generated.scc_potential, centre, &powers)?;
    let value = |p: [usize; 3]| -> Result<f64> {
        let m = integrals
            .matrix_for(p)
            .ok_or_else(|| GxtbError::InvalidInput("degenerate shell: missing moment".into()))?;
        spin.trace_product(m)
    };
    let (xx, yy, zz) = (value([2, 0, 0])?, value([0, 2, 0])?, value([0, 0, 2])?);
    let (xy, xz, yz) = (value([1, 1, 0])?, value([1, 0, 1])?, value([0, 1, 1])?);
    let q = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    let mut best: Option<SymmetryAssessment> = None;
    for op in operations {
        let r = &op.rotation;
        let rq: [[f64; 3]; 3] = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| r[a][i] * q[i][j] * r[b][j]).sum()
            })
        });
        let moment = (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| (rq[a][b] - q[a][b]).abs())
            .fold(0.0, f64::max);
        let pops = op
            .permutation
            .iter()
            .enumerate()
            .map(|(i, &j)| (populations[j] - populations[i]).abs())
            .fold(0.0, f64::max);
        let asymmetry = moment.max(pops);
        let broken = orientation_rules::breaks_symmetry(asymmetry, op.displacement);
        let margin = asymmetry - orientation_rules::explained_asymmetry(op.displacement);
        let better = match &best {
            None => true,
            Some(b) => margin > b.state_asymmetry - orientation_rules::explained_asymmetry(b.operation.displacement),
        };
        if better {
            best = Some(SymmetryAssessment { operation: op.clone(), state_asymmetry: asymmetry, broken });
        }
    }
    Ok(best)
}

/// Whether [`settle_degenerate_shell`] is worth asking: an unrestricted,
/// converged, unsmeared state in no magnetic field, of a molecule that is
/// not nearly linear (that case is [`super::pi_orientation`]'s). A uniform
/// electric field is allowed: it splits the shell by about the field times
/// a transition dipole, which a weak field leaves below what the SCF
/// resolves, so the state it lands on still depends on where it started
/// (see [`field_preserved`]).
pub fn applies(molecule: &Molecule, options: &GeneratedScfOptions, generated: &GeneratedScfState) -> bool {
    // A cell is not handled: the symmetry operations and the spin moments
    // here are those of a finite molecule, not of a lattice.
    molecule.cell().is_none()
        && options.scf.resolved_electronic_kt() <= 0.0
        && options.magnetic_field.is_none()
        && generated.scf.converged
        && matches!(generated.reference_class(), ReferenceClass::Unrestricted { .. })
        && molecule.atoms().len() >= 3
        && super::pi_orientation::bend_frame(molecule).is_none()
}

/// The caller's options for an inner SCF: no settling of its own and no
/// derivative buffers.
/// A direct minimisation where the caller named no mixer: it goes downhill
/// from a turned start, where the default mixer can swing between the shell
/// components and DIIS is drawn to the nearest stationary point, a saddle
/// among them.
fn quiet(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut quiet = options.clone();
    quiet.settle_degenerate_shell = false;
    quiet.include_derivative_buffers = false;
    if quiet.scf.mixer.is_none() {
        quiet.scf.mixer = Some(crate::accel::MixerKind::Gdm);
    }
    quiet
}

/// [`quiet`] converged to [`SETTLED_RESIDUAL`] (CDIIS where the caller named
/// no mixer: the default open-shell mixer stalls above that bound when the
/// turn is soft).
/// Whether `error` is an SCF that ran out of cycles.
pub fn is_nonconvergence(error: &GxtbError) -> bool {
    matches!(error, GxtbError::InvalidInput(message) if message.contains("did not converge"))
}

/// Whether the molecule can have an open shell that is degenerate, or
/// nearly so, in the symmetry of its frame: open-shell (by multiplicity or on
/// request), no magnetic field, no smearing, and either nearly linear or
/// carried onto itself by an operation of [`degeneracy_operations`]. A
/// geometry test only. A uniform electric field does not rule it out: a
/// weak one leaves the components of the shell close together, and the
/// default mixer swings between them just as without it.
pub fn may_hold_a_degenerate_shell(molecule: &Molecule, options: &GeneratedScfOptions) -> Result<bool> {
    let open = molecule.spin_multiplicity() > 1 || options.force_unrestricted;
    if !open
        || molecule.cell().is_some()
        || options.scf.resolved_electronic_kt() > 0.0
        || options.magnetic_field.is_some()
        || molecule.atoms().len() < 2
    {
        return Ok(false);
    }
    if super::pi_orientation::bend_frame(molecule).is_some() {
        return Ok(true);
    }
    Ok(!degeneracy_operations(molecule, GEOMETRY_REACH)?.is_empty())
}

fn tight(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut tight = quiet(options);
    tight.scf.residual_tolerance = tight.scf.residual_tolerance.min(SETTLED_RESIDUAL);
    tight.scf.density_tolerance = tight.scf.density_tolerance.min(SETTLED_RESIDUAL * 0.1);
    // From a converged state the nearest stationary point is that state, so
    // DIIS is safe here and reaches the bound where the others stall.
    tight.scf.mixer = Some(options.scf.mixer.unwrap_or(crate::accel::MixerKind::Cdiis));
    tight
}

fn seeded(mut options: GeneratedScfOptions, seed: &GeneratedScfState) -> GeneratedScfOptions {
    let es = &seed.electronic_state;
    options.initial_spin_density = es.alpha_density.clone().zip(es.beta_density.clone());
    options.initial_density = es.density.clone();
    options
}

fn converged(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Option<GeneratedScfState> {
    calculator.generate_scf_state(molecule, options).ok().filter(|state| state.scf.converged)
}

/// Tighten a converged state in place; the state itself where the tight SCF
/// does not converge.
fn tighten(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: GeneratedScfState,
) -> GeneratedScfState {
    tightened(calculator, molecule, options, &state, false).unwrap_or(state)
}

/// The tight SCF from `state`: first with a direct minimisation (or the
/// caller's own mixer), which keeps going downhill from a start that the
/// default tolerances stopped on a soft slope; then CDIIS, which reaches the
/// bound where the other stalls but is drawn to the nearest stationary
/// point, so its result is taken only if it did not climb (a CDIIS run from
/// such a start was seen to return to the saddle 7.8e-6 Eh above).
fn tightened(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    buffers: bool,
) -> Option<GeneratedScfState> {
    let mut downhill = tight(options);
    downhill.include_derivative_buffers = buffers && options.include_derivative_buffers;
    downhill.scf.mixer = Some(options.scf.mixer.unwrap_or(crate::accel::MixerKind::Gdm));
    downhill.scf.max_cycles = downhill.scf.max_cycles.max(2000);
    if let Some(found) = converged(calculator, molecule, seeded(downhill.clone(), state)) {
        return Some(found);
    }
    let mut diis = downhill;
    diis.scf.mixer = Some(options.scf.mixer.unwrap_or(crate::accel::MixerKind::Cdiis));
    converged(calculator, molecule, seeded(diis, state))
        .filter(|found| energy(found) <= energy(state) + DESCENT_RESOLUTION)
}

/// Whether `state` was converged to the settled residual (its energy then
/// resolves differences of [`DESCENT_RESOLUTION`]).
fn is_tight(state: &GeneratedScfState) -> bool {
    state.scf.converged
        && state.scf.history.last().is_some_and(|cycle| cycle.residual_rms <= 10.0 * SETTLED_RESIDUAL)
}

/// Converge from `seed` (a density of this molecule, or of one at a nearby
/// geometry): first with the caller's own mixer, which goes downhill (DIIS
/// is drawn to the nearest stationary point, a saddle among them), then
/// tightly. `None` when the first SCF does not converge.
fn converge_from(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    seed: &GeneratedScfState,
) -> Option<GeneratedScfState> {
    let plain = converged(calculator, molecule, seeded(quiet(options), seed))?;
    Some(tighten(calculator, molecule, options, plain))
}

/// The occupied orbitals of `state` turned by `theta` along `mode`, then
/// converged as [`converge_from`] does.
fn turned(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    mode: &StabilityReport,
    theta: f64,
) -> Option<GeneratedScfState> {
    let plain =
        super::stability::descend_once(calculator, molecule, &quiet(options), state, mode, theta)
            .ok()
            .filter(|state| state.scf.converged)?;
    Some(tighten(calculator, molecule, options, plain))
}

/// The lowest orbital-Hessian eigenvalue and its vector; `None` when the
/// Davidson does not converge.
fn lowest_mode(state: &mut GeneratedScfState, options: &GeneratedScfOptions) -> Option<StabilityReport> {
    let mut analysis = StabilityOptions::default();
    analysis.channels = vec![StabilityChannel::UnrestrictedInternal];
    analysis.n_roots = 1;
    analysis.tolerance = 1.0e-9;
    analysis.verify_lowest = false;
    let result = super::stability::stability_from_state(state, &quiet(options), &analysis).ok()?;
    result.reports.into_iter().next().filter(|report| report.converged)
}

fn energy(state: &GeneratedScfState) -> f64 {
    state.scf.energy_electronic
}

fn label(op: &SymmetryOperation) -> String {
    format!("{}{}", if op.improper { "S" } else { "C" }, op.order)
}

/// Follow negative eigenvalues down: turn along the lowest mode by growing
/// angles of both signs and keep the first start that converges lower.
/// Returns the state reached, its lowest mode and the descents taken.
fn descend(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    mut state: GeneratedScfState,
    mut mode: StabilityReport,
) -> (GeneratedScfState, StabilityReport, usize) {
    let mut descents = 0;
    while mode.lowest < 0.0 && descents < MAX_DESCENTS {
        let mut next = None;
        'angles: for theta in [0.3, -0.3, 0.7, -0.7] {
            if let Some(mut candidate) = turned(calculator, molecule, options, &state, &mode, theta)
                && energy(&candidate) < energy(&state) - DESCENT_RESOLUTION
                && let Some(candidate_mode) = lowest_mode(&mut candidate, options)
            {
                next = Some((candidate, candidate_mode));
                break 'angles;
            }
        }
        let Some((candidate, candidate_mode)) = next else { break };
        state = candidate;
        mode = candidate_mode;
        descents += 1;
    }
    (state, mode, descents)
}

/// The geometry averaged over the cyclic group of `op`.
fn symmetrized(molecule: &Molecule, op: &SymmetryOperation) -> Result<Vec<[f64; 3]>> {
    let (positions, centre) = centred(molecule)?;
    let n = positions.len();
    // The group order: S_n with n odd has order 2n, every other n.
    let order = if op.improper && op.order % 2 == 1 { 2 * op.order } else { op.order };
    let mut sum = vec![[0.0; 3]; n];
    // R^{-k} x_{π^k(i)}: R^{-k} = (Rᵀ)^k.
    let transpose: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| op.rotation[j][i]));
    for i in 0..n {
        let mut image = i;
        let mut back = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..order {
            let moved = apply(&back, positions[image]);
            for k in 0..3 {
                sum[i][k] += moved[k];
            }
            image = op.permutation[image];
            back = std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|c| back[a][c] * transpose[c][b]).sum()));
        }
    }
    Ok(sum.into_iter().map(|p| std::array::from_fn(|k| p[k] / order as f64 + centre[k])).collect())
}

/// Relative change of a uniform electric field under the operation's
/// rotation below which the field keeps the symmetry.
const FIELD_SYMMETRY: f64 = 1.0e-9;

/// Whether the operation carries the uniform field onto itself (`R F = F`),
/// so that the minima it relates are still images of one another. No field
/// is kept by every operation. A field the operation turns makes the minima
/// it relates distinct, as a distortion of the geometry does.
pub(crate) fn field_preserved(op: &SymmetryOperation, field: Option<[f64; 3]>) -> bool {
    let Some(f) = field else { return true };
    let size = norm(f);
    if !(size > 0.0) {
        return true;
    }
    let turned: [f64; 3] = std::array::from_fn(|a| (0..3).map(|b| op.rotation[a][b] * f[b]).sum());
    norm(std::array::from_fn(|k| turned[k] - f[k])) <= FIELD_SYMMETRY * size
}

/// The geometry pushed away from the symmetric one along its own
/// distortion until that is [`PROBE_DISPLACEMENT`] bohr.
fn probe_geometry(molecule: &Molecule, op: &SymmetryOperation) -> Result<Option<Molecule>> {
    if !(op.displacement > 0.0) || op.displacement >= PROBE_DISPLACEMENT {
        return Ok(None);
    }
    let symmetric = symmetrized(molecule, op)?;
    let scale = PROBE_DISPLACEMENT / op.displacement;
    let atoms = molecule
        .atoms()
        .iter()
        .zip(&symmetric)
        .map(|(atom, sym)| {
            let mut moved = atom.clone();
            moved.position = std::array::from_fn(|k| sym[k] + scale * (atom.position[k] - sym[k]));
            moved
        })
        .collect();
    Ok(Some(Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?))
}

/// Settle a state that broke a symmetry of its geometry on a degenerate
/// shell (module docs): tight convergence, descent from a saddle, and the
/// lowest of the neighbouring minima, ties within [`ENERGY_RESOLUTION`]
/// decided on a geometry pushed further along the same distortion. `Ok(None)`
/// when the state breaks no symmetry (the usual case, after the cheap test
/// alone).
pub fn settle_degenerate_shell(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
) -> Result<Option<(DegenerateShellSettling, GeneratedScfState)>> {
    let _inner = super::saddle_reference::InnerGuard::enter();
    if !applies(molecule, options, generated) {
        return Ok(None);
    }
    let operations = degeneracy_operations(molecule, GEOMETRY_REACH)?;
    let Some(assessment) = assess(molecule, generated, &operations)? else {
        return Ok(None);
    };
    if !assessment.broken {
        return Ok(None);
    }
    let op = &assessment.operation;
    let mut warnings = Vec::new();
    let mut start = tighten(calculator, molecule, options, generated.clone());
    let Some(start_mode) = lowest_mode(&mut start, options) else {
        warnings.push(format!(
            "WARNING [reference] RESULT LIKELY WRONG: the open-shell state breaks the {} \
             symmetry of the geometry on a degenerate shell and the lowest eigenvalue of its \
             orbital Hessian could not be computed; it may be a saddle, and its soft turn is \
             resolved only as far as the SCF was converged",
            label(op)
        ));
        let report = DegenerateShellSettling {
            symmetry: label(op),
            displacement: op.displacement,
            state_asymmetry: assessment.state_asymmetry,
            initial_energy: energy(generated),
            initial_curvature: f64::NAN,
            curvature: f64::NAN,
            descents: 0,
            minima: vec![energy(&start)],
            decided_on_probe: false,
            settled: false,
            warnings,
        };
        return Ok(Some((report, final_state(calculator, molecule, options, &start))));
    };
    let initial_curvature = start_mode.lowest;
    let (base, base_mode, mut descents) = descend(calculator, molecule, options, start, start_mode);
    let mut minima: Vec<(GeneratedScfState, StabilityReport)> = Vec::new();
    if base_mode.lowest > 0.0 {
        minima.push((base.clone(), base_mode.clone()));
    }
    if base_mode.lowest > 0.0 && !(op.displacement <= EXACT_SYMMETRY && field_preserved(op, options.electric_field)) {
        // Off the exact symmetry the minima are no longer images of one
        // another: look for the neighbours along the soft turn.
        for theta in SEARCH_ANGLES.iter().flat_map(|t| [*t, -*t]) {
            let Some(mut candidate) = turned(calculator, molecule, options, &base, &base_mode, theta) else {
                continue;
            };
            let Some(mode) = lowest_mode(&mut candidate, options) else { continue };
            let (candidate, mode, steps) = descend(calculator, molecule, options, candidate, mode);
            descents += steps;
            if mode.lowest > 0.0
                && minima.iter().all(|(m, _)| (energy(m) - energy(&candidate)).abs() > DESCENT_RESOLUTION)
            {
                minima.push((candidate, mode));
            }
        }
    }
    minima.sort_by(|a, b| energy(&a.0).total_cmp(&energy(&b.0)));
    let mut decided_on_probe = false;
    let sorted: Vec<f64> = minima.iter().map(|(m, _)| energy(m)).collect();
    let resolution = tie_resolution(minima.iter().all(|(m, _)| is_tight(m)));
    let tied = tied_count(&sorted, resolution);
    if tied > 1
        && let Some(probe) = probe_geometry(molecule, op)?
    {
        let at_probe: Vec<f64> = minima[..tied]
            .iter()
            .map(|(m, _)| converge_from(calculator, &probe, options, m).map_or(f64::INFINITY, |s| energy(&s)))
            .collect();
        if let Some(best) = probe_decision(&at_probe, resolution) {
            minima.swap(0, best);
            decided_on_probe = true;
        }
    }
    let energies: Vec<f64> = minima.iter().map(|(m, _)| energy(m)).collect();
    let (kept, mode) = match minima.into_iter().next() {
        Some(found) => found,
        None => (base, base_mode),
    };
    let settled = mode.lowest > 0.0;
    if !settled {
        warnings.push(format!(
            "WARNING [reference] RESULT LIKELY WRONG: the open-shell state breaks the {} symmetry \
             of the geometry on a degenerate shell and no state that is a minimum in the orbital \
             rotations was found (lowest orbital-Hessian eigenvalue {:.3e} Eh after {descents} \
             descents); energies and every derivative belong to a saddle",
            label(op),
            mode.lowest
        ));
    }
    let state = final_state(calculator, molecule, options, &kept);
    Ok(Some((
        DegenerateShellSettling {
            symmetry: label(op),
            displacement: op.displacement,
            state_asymmetry: assessment.state_asymmetry,
            initial_energy: energy(generated),
            initial_curvature,
            curvature: mode.lowest,
            descents,
            minima: if energies.is_empty() { vec![energy(&kept)] } else { energies },
            decided_on_probe,
            settled,
            warnings,
        },
        state,
    )))
}

/// The fixed, searchable start of the warning that derivatives of a state on
/// a degenerate shell carry.
pub const DERIVATIVE_PREFIX: &str = "WARNING [degenerate-shell]";

/// The warning for `what` (a Hessian, a polarizability, a dipole derivative,
/// ...) computed on `generated`, or `None` when the SCF entry settled no
/// state on a degenerate shell.
///
/// The kept state fills one component of a shell that the geometry, within
/// [`SymmetryOperation::displacement`] bohr, makes degenerate. Its
/// derivatives are the exact derivatives of THAT state, but the states that
/// fill the other components lie close by: the lowest energy changes from
/// one to another under a displacement or a field of about that size, so
/// differences of energies, gradients or finite-field runs follow these
/// derivatives only over a range that shrinks to nothing at the symmetric
/// geometry, and the values grow without bound there (measured on CH3O: the
/// Hessian matches gradient differences of step 2e-4 bohr to 0.4% at
/// 8e-3 bohr from the symmetric geometry, and misses by 70% at 3e-3 bohr with
/// a step of 1e-3 bohr; the polarizability trace is 4150 bohr^3 at the
/// symmetric geometry and 57 at 0.1 Å from it).
///
/// The condition is the presence of the report, which the SCF entry writes
/// only when [`super::orientation_rules::breaks_symmetry`] holds — a rule
/// that is monotone in the distance from the symmetric geometry (Kani:
/// `the_decision_is_monotone`), so the warning does not come and go as a
/// distortion grows, and it is the same in every orientation.
#[must_use]
pub fn derivative_warning(generated: &GeneratedScfState, what: &str) -> Option<String> {
    // A molecule kept on a saddle of the orbital rotations warns the same
    // way (never together with a degenerate shell, which is settled first).
    let Some(report) = generated.degenerate_shell.as_ref() else {
        return super::saddle_reference::derivative_warning(generated, what);
    };
    Some(format!(
        "{DERIVATIVE_PREFIX} {what}: the open-shell state fills one component of a degenerate \
         shell ({} symmetry of the geometry within {:.1e} bohr; lowest orbital curvature {:.1e} Eh). \
         These are the exact derivatives of that state, but the states that fill the other \
         components lie close by, so energies at displacements or fields of about {:.0e} \
         (bohr, a.u.) or more no longer follow them, and the values grow as the geometry \
         approaches the symmetric one. Vibrational frequencies, intensities and response \
         properties here are not those of the molecule; optimize the geometry first.",
        report.symmetry,
        report.displacement,
        report.curvature,
        report.displacement.max(1e-6),
    ))
}

/// [`derivative_warning`] through the library's warning sink. A caller that
/// collects the warnings gets one such line per call: when a derivative is
/// built from others that warn too (a Raman tensor from polarizabilities),
/// the first line stands for all of them.
pub fn warn_derivatives(generated: &GeneratedScfState, what: &str) -> Option<String> {
    let line = derivative_warning(generated, what)?;
    let prefix = if generated.degenerate_shell.is_some() {
        DERIVATIVE_PREFIX
    } else {
        super::saddle_reference::DERIVATIVE_PREFIX
    };
    if !crate::diagnostics::warning_sink::captured_with_prefix(prefix) {
        crate::diagnostics::warning_sink::emit(&line);
    }
    Some(line)
}

/// The energy difference below which two minima count as tied: tightly
/// converged energies resolve [`DESCENT_RESOLUTION`], others only
/// [`ENERGY_RESOLUTION`].
pub(crate) fn tie_resolution(all_tight: bool) -> f64 {
    if all_tight { DESCENT_RESOLUTION } else { ENERGY_RESOLUTION }
}

/// How many of the `sorted` (ascending) minimum energies lie within
/// `resolution` of the lowest, the lowest included.
///
/// The minima are collected only when they differ from every earlier one by
/// more than [`DESCENT_RESOLUTION`], so with tight states (`resolution` =
/// [`DESCENT_RESOLUTION`]) this is always 1 and the probe never runs; it can
/// exceed 1 only when some state did not converge tightly.
pub(crate) fn tied_count(sorted: &[f64], resolution: f64) -> usize {
    let Some(&lowest) = sorted.first() else { return 0 };
    sorted.iter().take_while(|&&e| e - lowest < resolution).count()
}

/// Which of the tied minima the probe geometry decides for: the one lowest
/// there, if it is finite and lower than every other by at least
/// `resolution`; `None` when the probe does not separate them.
pub(crate) fn probe_decision(at_probe: &[f64], resolution: f64) -> Option<usize> {
    let best = (0..at_probe.len()).min_by(|&a, &b| at_probe[a].total_cmp(&at_probe[b]))?;
    let second = (0..at_probe.len())
        .filter(|&k| k != best)
        .map(|k| at_probe[k])
        .fold(f64::INFINITY, f64::min);
    (at_probe[best].is_finite() && second - at_probe[best] >= resolution).then_some(best)
}

/// The kept state rebuilt with the caller's own options (its derivative
/// buffers), converged tightly from itself.
fn final_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    kept: &GeneratedScfState,
) -> GeneratedScfState {
    if let Some(state) = tightened(calculator, molecule, options, kept, true) {
        return state;
    }
    // Neither tight SCF converged with the buffers: the caller's own
    // tolerances from the kept density (the soft turn is then resolved only
    // that far; the caller's flags still see it).
    let mut plain = options.clone();
    plain.settle_degenerate_shell = false;
    converged(calculator, molecule, seeded(plain, kept)).unwrap_or_else(|| kept.clone())
}

#[cfg(test)]
mod tie_tests {
    use super::*;

    #[test]
    fn minima_kept_apart_by_the_descent_resolution_never_tie_when_tight() {
        let gap = DESCENT_RESOLUTION * (1.0 + 1e-9);
        for count in 1..6 {
            let sorted: Vec<f64> = (0..count).map(|k| -1.0 + k as f64 * gap).collect();
            assert_eq!(tied_count(&sorted, tie_resolution(true)), 1, "{count} minima");
        }
    }

    #[test]
    fn loose_minima_within_the_energy_resolution_tie() {
        let sorted = [-1.0, -1.0 + 2e-8, -1.0 + 6e-8, -1.0 + 3e-7];
        assert_eq!(tied_count(&sorted, tie_resolution(false)), 3);
        assert_eq!(tied_count(&sorted, tie_resolution(true)), 1);
        assert_eq!(tied_count(&[], tie_resolution(false)), 0);
    }

    #[test]
    fn the_probe_decides_only_by_a_resolved_margin() {
        let r = ENERGY_RESOLUTION;
        // The second is lower at the probe by more than the resolution.
        assert_eq!(probe_decision(&[-1.0, -1.0 - 2.0 * r, -1.0 + r], r), Some(1));
        // The lowest one at the probe may also be the first.
        assert_eq!(probe_decision(&[-1.0 - 2.0 * r, -1.0], r), Some(0));
        // Not separated by the resolution: no decision.
        assert_eq!(probe_decision(&[-1.0, -1.0 - 0.5 * r], r), None);
        // A probe SCF that failed everywhere decides nothing.
        assert_eq!(probe_decision(&[f64::INFINITY, f64::INFINITY], r), None);
        // One failed probe leaves the other, if it is finite.
        assert_eq!(probe_decision(&[f64::INFINITY, -1.0], r), Some(1));
        assert_eq!(probe_decision(&[], r), None);
    }
}
