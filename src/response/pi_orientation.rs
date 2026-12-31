// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The orientation of the partly filled π shell of a NEARLY linear radical.
//!
//! A linear molecule with a partly filled π shell (²Π NCO, CO₂⁺, …) can turn
//! the shell about its axis for free. Bent by `ρ`, the turn costs energy of
//! order `ρ²`: the two orientations that the bending plane makes symmetric —
//! the shell's hole IN the plane or PERPENDICULAR to it — are the two
//! Renner–Teller states, with different bending curvatures, and every
//! orientation in between is a mixture. Below a bend of about 1e-3 Å the
//! energy cost of a mixture is under the SCF's own resolution, so an SCF
//! started from another geometry's density stops wherever it happens to be:
//! a mixture, or the upper state. Its second derivatives then depend on
//! where it stopped.
//!
//! [`orient_pi_shell`] puts the reference on a symmetric orientation and
//! picks the GROUND one, the same way whatever the starting density:
//!
//! 1. measure the orientation `φ` of the spin density's anisotropy about the
//!    axis, from its second moments in the frame (bending direction `d`,
//!    plane normal `n`): `tan 2φ = 2 q_dn / (q_dd − q_nn)`;
//! 2. turn every orbital about the axis (the finite rotation `exp(θ K)` of
//!    the angular-momentum generator in the orbital basis) to `φ = 0` and to
//!    `φ = 90°`, and converge an SCF from each;
//! 3. keep the lower; when the two energies are within the SCF's resolution,
//!    compare the two orientations on the same molecule bent further (a
//!    PROBE geometry, where the splitting `∝ ρ²` is resolved), and keep the
//!    orientation that is lower there — the state that is the ground state
//!    as the molecule bends.
//!
//! It applies only to unrestricted molecular references at integer filling,
//! with no applied field, of a molecule that is nearly but not exactly
//! linear and planar (one bending plane). Every other state is returned
//! untouched, without any extra computation.
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ReferenceClass};
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};

/// `|sin 2φ|` below which a spin density counts as symmetric about the
/// bending plane. A mixture moves a bending frequency by about
/// `Δω · sin²φ`, so at this bound by `2.5e-7 Δω` (2.5e-5 cm⁻¹ for NCO's
/// 100 cm⁻¹ Renner–Teller split); the SCF's own tolerance leaves up to 2e-5
/// (measured on NCO and CO₂⁺ started from another orientation's density).
pub const SYMMETRIC_ORIENTATION: f64 = 1.0e-3;
/// Energy difference (Eh) below which two orientations are not resolved and
/// the probe geometry decides. The Renner–Teller split grows as the bend
/// squared (NCO: 1.9e-10 Eh at 1e-4 Å, 1.9e-6 at 1e-2 Å), while two SCFs
/// of one state from different starts can stop 1.1e-9 apart (NCS at 1e-6 Å),
/// so the bound sits well above that noise and below the split at 1e-2 Å.
pub const ENERGY_RESOLUTION: f64 = 1.0e-7;
/// Largest distance (bohr) of an atom from the axis for which the step
/// runs. Beyond the 0.1 bohr where the response sees a soft turn, a warm
/// start can still stay on the upper orientation (NCO, CO₂⁺ and HCCH⁺ bent by
/// 0.1 Å, 0.19 bohr: an orbital saddle the response refuses), while past
/// about a quarter ångström the two orientations are separate states the SCF
/// tells apart by itself.
pub const ORIENTATION_REACH: f64 = 0.5;
/// SCF residual the two oriented states are converged to (tighter than the
/// default, see [`orient_pi_shell`]).
pub const ORIENTED_RESIDUAL: f64 = 1.0e-11;
/// Largest distance (bohr) of an atom from the axis on the probe geometry.
pub const PROBE_OFFSET: f64 = 0.05;
/// Anisotropy of the spin density's transverse second moment (bohr², with
/// one electron's weight) below which there is no partly filled π shell.
pub const MIN_ANISOTROPY: f64 = 1.0e-6;

/// What [`orient_pi_shell`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct PiOrientation {
    /// `|sin 2φ|` of the state the caller handed in.
    pub initial_asymmetry: f64,
    /// `|sin 2φ|` of the state returned.
    pub final_asymmetry: f64,
    /// Energies (Eh) of the in-plane (`φ = 0`) and perpendicular states at
    /// the molecule's own geometry.
    pub energies: [f64; 2],
    /// The same on the probe geometry, when it was needed.
    pub probe_energies: Option<[f64; 2]>,
    /// 0 for the in-plane state, 1 for the perpendicular one.
    pub chosen: usize,
    /// The two orientations could not be told apart even on the probe.
    pub degenerate: bool,
}

/// The frame of a planar, nearly linear molecule: a point on the axis, the
/// axis, the in-plane direction perpendicular to it and the plane normal.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BendFrame {
    pub origin: [f64; 3],
    pub axis: [f64; 3],
    pub in_plane: [f64; 3],
    pub normal: [f64; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The bending frame, or `None` for a molecule that is periodic, exactly
/// linear, not nearly linear, or not bent in one plane.
pub(crate) fn bend_frame(molecule: &Molecule) -> Option<BendFrame> {
    if molecule.cell().is_some() || molecule.len() < 3 {
        return None;
    }
    if !super::axial_null::invariant_axes(molecule).is_empty() {
        return None;
    }
    let atoms = molecule.atoms();
    let (i, j) = farthest_pair(atoms);
    let origin = atoms[i].position;
    let length = dot(sub(atoms[j].position, origin), sub(atoms[j].position, origin)).sqrt();
    if !(length > 0.0) {
        return None;
    }
    let axis = sub(atoms[j].position, origin).map(|x| x / length);
    let mut direction: Option<[f64; 3]> = None;
    for atom in atoms {
        let r = sub(atom.position, origin);
        let along = dot(r, axis);
        let off: [f64; 3] = std::array::from_fn(|k| r[k] - along * axis[k]);
        let size = dot(off, off).sqrt();
        if size > ORIENTATION_REACH {
            return None;
        }
        if size < 1e-12 {
            continue;
        }
        let unit = off.map(|x| x / size);
        match direction {
            None => direction = Some(unit),
            Some(d) if (1.0 - dot(d, unit).abs()) > 1e-3 => return None,
            Some(_) => {}
        }
    }
    let in_plane = direction?;
    let normal = cross(axis, in_plane);
    let size = dot(normal, normal).sqrt();
    (size > 1e-8).then(|| BendFrame { origin, axis, in_plane, normal: normal.map(|x| x / size) })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn farthest_pair(atoms: &[Atom]) -> (usize, usize) {
    let mut best = (0, 0, 0.0f64);
    for i in 0..atoms.len() {
        for j in i + 1..atoms.len() {
            let d = sub(atoms[i].position, atoms[j].position);
            let d = dot(d, d);
            if d > best.2 {
                best = (i, j, d);
            }
        }
    }
    (best.0, best.1)
}

/// Whether [`orient_pi_shell`] works on this reference at all.
pub fn applies(molecule: &Molecule, options: &GeneratedScfOptions, generated: &GeneratedScfState) -> bool {
    options.scf.resolved_electronic_kt() <= 0.0
        && options.electric_field.is_none()
        && options.magnetic_field.is_none()
        && generated.scf.converged
        && matches!(generated.reference_class(), ReferenceClass::Unrestricted { .. })
        && bend_frame(molecule).is_some()
}

/// The transverse second moments of the spin density, `(q_dd, q_nn, q_dn)`.
struct Moments {
    matrices: [[Matrix; 3]; 3],
}

impl Moments {
    fn new(generated: &GeneratedScfState, frame: &BendFrame) -> Result<Self> {
        let powers: Vec<[usize; 3]> =
            vec![[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]];
        let integrals =
            crate::multipole::ao_moment_integrals(&generated.scc_potential, frame.origin, &powers)?;
        let get = |p: [usize; 3]| -> Result<Matrix> {
            integrals
                .matrix_for(p)
                .cloned()
                .ok_or_else(|| GxtbError::InvalidInput("π orientation: missing moment".into()))
        };
        let xx = get([2, 0, 0])?;
        let yy = get([0, 2, 0])?;
        let zz = get([0, 0, 2])?;
        let xy = get([1, 1, 0])?;
        let xz = get([1, 0, 1])?;
        let yz = get([0, 1, 1])?;
        Ok(Self {
            matrices: [
                [xx, xy.clone(), xz.clone()],
                [xy, yy, yz.clone()],
                [xz, yz, zz],
            ],
        })
    }

    /// `Σ_ab u_a v_b Tr(P M_ab)`.
    fn contract(&self, p: &Matrix, u: [f64; 3], v: [f64; 3]) -> Result<f64> {
        let mut total = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                let w = u[a] * v[b];
                if w != 0.0 {
                    total += w * p.trace_product(&self.matrices[a][b])?;
                }
            }
        }
        Ok(total)
    }

    /// `(φ, anisotropy)` of a spin density: `tan 2φ = 2 q_dn / (q_dd − q_nn)`.
    fn orientation(&self, spin: &Matrix, frame: &BendFrame) -> Result<(f64, f64)> {
        let dd = self.contract(spin, frame.in_plane, frame.in_plane)?;
        let nn = self.contract(spin, frame.normal, frame.normal)?;
        let dn = self.contract(spin, frame.in_plane, frame.normal)?;
        let half = 0.5 * (dd - nn);
        let anisotropy = (half * half + dn * dn).sqrt();
        Ok((0.5 * dn.atan2(half), anisotropy))
    }
}

/// `exp(A)` of a real antisymmetric matrix, by scaling and squaring of the
/// Taylor series (the result is orthogonal to rounding).
fn expm_antisymmetric(a: &Matrix) -> Result<Matrix> {
    let norm = a.max_abs() * a.nrows() as f64;
    let mut squarings = 0u32;
    let mut scale = 1.0;
    while norm * scale > 0.25 && squarings < 60 {
        scale *= 0.5;
        squarings += 1;
    }
    let x = a.scaled(scale);
    let n = a.nrows();
    let mut result = Matrix::identity(n);
    let mut term = Matrix::identity(n);
    for k in 1..=18 {
        term = term.mul(&x)?.scaled(1.0 / k as f64);
        result.add_scaled_assign(&term, 1.0)?;
    }
    for _ in 0..squarings {
        result = result.mul(&result)?;
    }
    Ok(result)
}

/// The occupied density `C_o f C_oᵀ` of rotated coefficients.
fn density_of(c: &Matrix, propagator: &crate::hessian::cpscf::OccVirtResponsePropagator) -> Matrix {
    let n = c.nrows();
    let mut p = Matrix::zeros(n, n);
    for &i in &propagator.occupied_indices() {
        let f = propagator.occupations[i];
        for mu in 0..n {
            let cm = c[(mu, i)] * f;
            if cm == 0.0 {
                continue;
            }
            for nu in 0..n {
                p[(mu, nu)] += cm * c[(nu, i)];
            }
        }
    }
    p
}

/// The two spin densities of `generated` with every orbital turned by `θ`
/// about the axis.
struct Rotator {
    generators: [Matrix; 2],
    coefficients: [Matrix; 2],
    ucphf: crate::hessian::cpscf_uhf::UcphfSystem,
}

impl Rotator {
    fn new(generated: &GeneratedScfState, frame: &BendFrame) -> Result<Self> {
        let ucphf = super::assembly_2np1::unrestricted_system(generated)?;
        let moments = crate::magnetic::giao::angular_momentum_matrices(
            &generated.scc_potential,
            crate::magnetic::giao::MomentOrigin::Global(frame.origin),
        )?;
        let n = moments[0].nrows();
        let mut g = Matrix::zeros(n, n);
        for (k, m) in moments.iter().enumerate() {
            g.add_scaled_assign(m, frame.axis[k])?;
        }
        let mo = |c: &Matrix| -> Result<Matrix> {
            let mut k = c.transpose().mul(&g)?.mul(c)?;
            // Antisymmetrize: exact closure holds only on the axis.
            let kt = k.transpose();
            k.add_scaled_assign(&kt, -1.0)?;
            Ok(k.scaled(0.5))
        };
        let ka = mo(&ucphf.alpha.orbital_coefficients)?;
        let kb = mo(&ucphf.beta.orbital_coefficients)?;
        let coefficients =
            [ucphf.alpha.orbital_coefficients.clone(), ucphf.beta.orbital_coefficients.clone()];
        Ok(Self { generators: [ka, kb], coefficients, ucphf })
    }

    fn densities(&self, theta: f64) -> Result<(Matrix, Matrix)> {
        let ca = self.coefficients[0].mul(&expm_antisymmetric(&self.generators[0].scaled(theta))?)?;
        let cb = self.coefficients[1].mul(&expm_antisymmetric(&self.generators[1].scaled(theta))?)?;
        Ok((density_of(&ca, &self.ucphf.alpha), density_of(&cb, &self.ucphf.beta)))
    }
}

fn spin_density(pa: &Matrix, pb: &Matrix) -> Result<Matrix> {
    let mut s = pa.clone();
    s.add_scaled_assign(pb, -1.0)?;
    Ok(s)
}

fn reference_spin(generated: &GeneratedScfState) -> Result<Matrix> {
    let es = &generated.electronic_state;
    let missing = || GxtbError::InvalidInput("π orientation: no spin densities".into());
    spin_density(es.alpha_density.as_ref().ok_or_else(missing)?, es.beta_density.as_ref().ok_or_else(missing)?)
}

/// The molecule with every atom's distance from the axis scaled so the
/// largest is [`PROBE_OFFSET`] (bohr), in the same plane.
fn probe_geometry(molecule: &Molecule, frame: &BendFrame) -> Result<Molecule> {
    let atoms = molecule.atoms();
    let largest = atoms
        .iter()
        .map(|a| {
            let r = sub(a.position, frame.origin);
            let along = dot(r, frame.axis);
            let off: [f64; 3] = std::array::from_fn(|k| r[k] - along * frame.axis[k]);
            dot(off, off).sqrt()
        })
        .fold(0.0f64, f64::max);
    let factor = if largest > 0.0 { (PROBE_OFFSET / largest).max(1.0) } else { 1.0 };
    let moved: Vec<Atom> = atoms
        .iter()
        .map(|a| {
            let r = sub(a.position, frame.origin);
            let along = dot(r, frame.axis);
            Atom {
                atomic_number: a.atomic_number,
                position: std::array::from_fn(|k| {
                    frame.origin[k] + along * frame.axis[k] + factor * (r[k] - along * frame.axis[k])
                }),
            }
        })
        .collect();
    Molecule::with_charge_and_multiplicity(moved, molecule.total_charge(), molecule.spin_multiplicity())
}

/// Put `generated` on the ground symmetric orientation of its π shell (see
/// the module docs). Returns the state unchanged, with `None`, where the
/// step does not apply or there is no partly filled π shell.
pub fn orient_pi_shell(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: GeneratedScfState,
) -> Result<(GeneratedScfState, Option<PiOrientation>)> {
    let _inner = super::saddle_reference::InnerGuard::enter();
    if !applies(molecule, options, &generated) {
        return Ok((generated, None));
    }
    let frame = bend_frame(molecule).expect("checked by applies");
    let moments = Moments::new(&generated, &frame)?;
    let (phi, anisotropy) = moments.orientation(&reference_spin(&generated)?, &frame)?;
    if anisotropy < MIN_ANISOTROPY {
        return Ok((generated, None));
    }
    let initial_asymmetry = (2.0 * phi).sin().abs();
    let rotator = Rotator::new(&generated, &frame)?;
    // Which way the turn moves φ: try it, and keep the sign that lands.
    let landed = |theta: f64, target: f64| -> Result<f64> {
        let (pa, pb) = rotator.densities(theta)?;
        let (phi_new, _) = moments.orientation(&spin_density(&pa, &pb)?, &frame)?;
        Ok((2.0 * (phi_new - target)).sin().abs())
    };
    let sign = if landed(-phi, 0.0)? <= landed(phi, 0.0)? { 1.0 } else { -1.0 };
    let seeds = [
        rotator.densities(-sign * phi)?,
        rotator.densities(sign * (std::f64::consts::FRAC_PI_2 - phi))?,
    ];
    let converge = |m: &Molecule, seed: &(Matrix, Matrix)| -> Result<GeneratedScfState> {
        let mut next = options.clone();
        next.initial_spin_density = Some(seed.clone());
        next.initial_density = None;
        next.settle_degenerate_shell = false;
        // The response amplifies what is left of the residual along the soft
        // turn and the out-of-plane bends: the default residual left HCCH⁺ at
        // 1e-2 Å 1.2e-9 Eh up and its bend 1.4 cm⁻¹ off, and the curvature of
        // the turn is resolved down to about 3e-15 Eh at 1e-11 (4e-13 at
        // 1e-9), which is what lets the response solve the turn for bends
        // down to 1e-5 Å (`soft_reference::RESOLVED_SOFT_CURVATURE`). The
        // default open-shell mixer stalls above the tighter bound where the
        // turn is nearly free (NCO); CDIIS reaches it. Where even that fails,
        // the state at the caller's own tolerances is used.
        let mut tight = next.clone();
        tight.scf.residual_tolerance = tight.scf.residual_tolerance.min(ORIENTED_RESIDUAL);
        tight.scf.density_tolerance = tight.scf.density_tolerance.min(ORIENTED_RESIDUAL * 0.1);
        if tight.scf.mixer.is_none() {
            tight.scf.mixer = Some(crate::accel::MixerKind::Cdiis);
        }
        match calculator.generate_scf_state(m, tight) {
            Ok(state) if state.scf.converged => Ok(state),
            _ => calculator.generate_scf_state(m, next),
        }
    };
    let mut states = Vec::with_capacity(2);
    for seed in &seeds {
        states.push(converge(molecule, seed)?);
    }
    let energies = [states[0].scf.energy_electronic, states[1].scf.energy_electronic];
    // A seed whose SCF left its orientation found some other state; it is
    // not a candidate (the turn between the two is what is being decided).
    let mut landed_on = [false; 2];
    for (index, state) in states.iter().enumerate() {
        let (phi_state, _) = moments.orientation(&reference_spin(state)?, &frame)?;
        let target = if index == 0 { 0.0 } else { std::f64::consts::FRAC_PI_2 };
        landed_on[index] = (2.0 * (phi_state - target)).sin().abs() < SYMMETRIC_ORIENTATION;
    }
    let mut probe_energies = None;
    let mut degenerate = false;
    let chosen = match super::orientation_rules::choose_at_geometry(landed_on, energies, ENERGY_RESOLUTION) {
        Some(index) => index,
        None => {
            let probe = probe_geometry(molecule, &frame)?;
            let e = [
                converge(&probe, &seeds[0])?.scf.energy_electronic,
                converge(&probe, &seeds[1])?.scf.energy_electronic,
            ];
            probe_energies = Some(e);
            let (index, unresolved) = super::orientation_rules::choose_on_probe(e, ENERGY_RESOLUTION);
            degenerate = unresolved;
            index
        }
    };
    let state = states.swap_remove(chosen);
    let (phi_final, _) = moments.orientation(&reference_spin(&state)?, &frame)?;
    let target = if chosen == 0 { 0.0 } else { std::f64::consts::FRAC_PI_2 };
    let final_asymmetry = (2.0 * (phi_final - target)).sin().abs();
    let report = PiOrientation { initial_asymmetry, final_asymmetry, energies, probe_energies, chosen, degenerate };
    Ok((state, Some(report)))
}

