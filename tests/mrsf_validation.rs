// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! MRSF-g-xTB on sixteen triplet molecules "confirm
//! that the implementation itself works"). This is a BUG hunt, not a
//! benchmark: every check below is a property the exact implementation of the
//! MRSF functional must have whatever the quality of g-xTB for these states,
//! so a failure is a bug, and anything that passes them and still disagrees
//! with experiment is a model limit.
//!
//! Per molecule:
//!
//! - ROKS (the ROKS reference): converged; `E_ROKS ≥ E_UHF`; the multipliers symmetric; the
//!   determinant's `⟨S²⟩ = S_z(S_z+1) + N_β − tr(P^α S P^β S)` exactly
//!   `S(S+1)` (the UHF contamination reported beside it); the occupied spaces
//!   against the UHF ones (`tr(P^σ_ROKS S P^σ_UHF S)/N_σ`, a converged ROKS in
//!   another configuration shows up here).
//! - RO-g-xTB Hessian: asymmetry, the translational and rotational identities,
//!   and `dᵀHd` against the Richardson difference of the ROKS `∇E·d`.
//! - ROKS gradient (the ROKS gradient): translational and rotational sum rules; the
//!   directional derivative along a random direction against the Richardson
//!   difference of the ROKS energy.
//! - MRSF-TDA (MRSF-TDA): the Davidson solves converge; the Goldstone identity of
//!   §31.6; the lowest triplet-channel root `ω_T ≤ 0` (variational, §31.6) and
//!   small; `⟨Ŝ²⟩ ∈ [0, 2]`; the symmetry degeneracies (the `¹Δ` pair of the
//!   `³Σ⁻` diatomics, the `¹E'` pair of D3h trimethylenemethane).
//! - MRSF transition dipoles: oscillator strengths finite and non-negative.
//! - MRSF gradient (the MRSF gradient) of a well-separated state: the sum rules and the
//!   directional derivative against the Richardson difference of `E_ROKS + ω`.
//! - MRSF Hessian (the ROKS/MRSF Hessians) of the same state: its three internal routes (`ω^{[a]}`
//!   against the MRSF gradient, the ROKS Hessian by two routes, the Jet frame against
//!   `K_SF`), asymmetry, the translational and rotational identities (`H·Ωr =
//!   Ωg`), and `dᵀHd` against the Richardson difference of `∇E·d`.
//! - Covariance: the same molecule under a random proper rotation, a
//!   translation and the reversed atom order — `E_ROKS`, every `ω`, the
//!   degenerate-group sums of `⟨S²⟩` and `f` invariant; the ROKS and MRSF
//!   gradients rotate and permute; the MRSF Hessian rotates block by block
//!   (`Q H_AB Qᵀ`). A d-shell or local-frame rotation bug shows up here first.
//!
//! Systems with no closed shell (stretched H2, Li2) turn the inequalities
//! into equalities: `E_ROKS = E_UHF` and `ω_T0 = 0` with a vanishing
//! Goldstone right-hand side.
//!
//! Two further ignored tests: size consistency (a triplet and a closed shell
//! 100 bohr apart: the energies add, the triplet's MRSF states reappear), and
//! the S0/S1 conical intersection of ethylene (a penalty MECI, then the
//! branching-plane fit: a double cone has two positive in-plane curvatures).
//!
//! And (0.4.1) the SINGLET input on fifteen closed-shell molecules near their
//! equilibrium geometries: the singlet input runs on the ROKS triplet of the
//! same electron count, so every state must equal the triplet input's BIT for
//! bit; converged; S0 below every triplet root (a closed-shell molecule at
//! equilibrium has a singlet ground state) and `⟨Ŝ²⟩(S0) < 0.1` — both
//! pre-registered. Reported, not asserted: `E(S0) − E(RHF)` and the S1 / T1
//! excitation energies from S0.
//!
//! Run: `cargo test --release --test mrsf_validation -- --ignored --nocapture`.

use gxtb_rs::integrals::{
    RoksDriver, restricted_open_shell_gradient, restricted_open_shell_reference,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::mrsf::gradient::{MrsfGradientRequest, mrsf_gradient, mrsf_state_energy};
use gxtb_rs::response::mrsf::hessian::{mrsf_hessian, restricted_open_shell_hessian};
use gxtb_rs::response::mrsf::meci::{MeciRequest, branching_plane_fit, penalty_meci};
use gxtb_rs::response::mrsf::tda::{MrsfChannel, MrsfRequest, mrsf_states};
use gxtb_rs::response::stability::{StabilizeOptions, options_for_stabilized_reference, stabilize};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.8897261246257702;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.max_cycles = 500;
    options
}

/// `tight()` warm-started on the UHF MINIMUM of `molecule`'s own class.
///
/// The ROKS >= UHF invariant and the ROKS start (the UHF natural orbitals)
/// refer to the UHF minimum. A UHF that is a saddle of its own class (TiO:
/// unrestricted-internal -4.4e-2 Eh) is followed first, inside the
/// unrestricted class and never across classes (`stability::stabilize`
/// follows internal channels only), and every calculation of the molecule
/// then starts from its densities. Each geometry is stabilized on its own:
/// a warm start carried to a rotated or re-ordered copy would be a density in
/// the wrong AO frame. Returns the options and, when a descent was taken, a
/// line that says so.
fn uhf_minimum_options(
    calc: &GxtbCalculator,
    molecule: &Molecule,
) -> gxtb_rs::Result<(GeneratedScfOptions, Option<String>)> {
    let base = tight();
    // No occupied→virtual rotation in either spin (the stretched H2
    // triplet: both alpha electrons fill the basis, no beta electron) means
    // there is nothing to follow, and the analysis refuses an empty space.
    let probe = calc.generate_scf_state(molecule, base.clone())?;
    let nao = probe.ao_count;
    let alpha = probe.electronic_state.alpha_electron_count.unwrap_or(0);
    let beta = probe.electronic_state.beta_electron_count.unwrap_or(0);
    if alpha * nao.saturating_sub(alpha) + beta * nao.saturating_sub(beta) == 0 {
        return Ok((
            base,
            Some(format!(
                "UHF stability: no occupied->virtual rotation (N_alpha {alpha}, N_beta {beta}, \
                 {nao} orbitals); nothing to follow"
            )),
        ));
    }
    let (report, state) = stabilize(calc, molecule, &base, &StabilizeOptions::default())?;
    let note = (!report.descents.is_empty()).then(|| {
        format!(
            "UHF stabilized first: {} internal descent(s), E_el {:.10} -> {:.10} Eh, stable {}",
            report.descents.len(),
            report
                .descents
                .first()
                .map_or(f64::NAN, |step| step.energy_before),
            report
                .descents
                .last()
                .map_or(f64::NAN, |step| step.energy_after),
            report.stabilized
        )
    });
    let options =
        options_for_stabilized_reference(molecule, &base, &report, &state)?.unwrap_or(base);
    Ok((options, note))
}

/// A triplet from `(Z, [x, y, z] Å)`.
fn triplet(atoms: &[(u8, [f64; 3])]) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(atomic_number, p)| Atom {
                atomic_number,
                position: [p[0] * ANGSTROM, p[1] * ANGSTROM, p[2] * ANGSTROM],
            })
            .collect(),
        0,
        3,
    )
    .expect("molecule")
}

fn diatomic(a: u8, b: u8, r: f64) -> Molecule {
    triplet(&[(a, [0.0, 0.0, 0.0]), (b, [0.0, 0.0, r])])
}

/// What symmetry says about the lowest singlets.
#[derive(Clone, Copy, PartialEq)]
enum Degeneracy {
    /// A degenerate pair among the three lowest singlets.
    Pair,
    None,
}

fn systems() -> Vec<(&'static str, Molecule, Degeneracy)> {
    vec![
        ("O2", diatomic(8, 8, 1.21), Degeneracy::Pair),
        ("S2", diatomic(16, 16, 1.89), Degeneracy::Pair),
        ("SO", diatomic(16, 8, 1.48), Degeneracy::Pair),
        ("NH", diatomic(7, 1, 1.04), Degeneracy::Pair),
        ("NF", diatomic(7, 9, 1.32), Degeneracy::Pair),
        ("PH", diatomic(15, 1, 1.42), Degeneracy::Pair),
        (
            "CH2",
            triplet(&[
                (6, [0.0, 0.0, 0.0]),
                (1, [0.0, 0.9953, 0.4128]),
                (1, [0.0, -0.9953, 0.4128]),
            ]),
            Degeneracy::None,
        ),
        (
            "SiH2",
            triplet(&[
                (14, [0.0, 0.0, 0.0]),
                (1, [0.0, 1.2690, 0.7620]),
                (1, [0.0, -1.2690, 0.7620]),
            ]),
            Degeneracy::None,
        ),
        (
            "twisted ethylene",
            triplet(&[
                (6, [0.0, 0.0, 0.0]),
                (6, [0.0, 0.0, 1.40]),
                (1, [0.92, 0.0, -0.56]),
                (1, [-0.92, 0.0, -0.56]),
                (1, [0.0, 0.92, 1.96]),
                (1, [0.0, -0.92, 1.96]),
            ]),
            Degeneracy::None,
        ),
        (
            "formaldehyde",
            triplet(&[
                (6, [0.0, 0.0, 0.0]),
                (8, [0.0, 0.0, 1.27]),
                (1, [0.94, 0.0, -0.58]),
                (1, [-0.94, 0.0, -0.58]),
            ]),
            Degeneracy::None,
        ),
        (
            "acetone",
            triplet(&[
                (6, [0.0, 0.0, 0.0]),
                (8, [0.0, 0.0, 1.30]),
                (6, [1.29, 0.0, -0.78]),
                (6, [-1.29, 0.0, -0.78]),
                (1, [2.14, 0.0, -0.10]),
                (1, [1.33, 0.88, -1.43]),
                (1, [1.33, -0.88, -1.43]),
                (1, [-2.14, 0.0, -0.10]),
                (1, [-1.33, 0.88, -1.43]),
                (1, [-1.33, -0.88, -1.43]),
            ]),
            Degeneracy::None,
        ),
        (
            "trimethylenemethane (D3h)",
            trimethylenemethane(),
            Degeneracy::Pair,
        ),
        (
            "square cyclobutadiene",
            triplet(&[
                (6, [0.72, 0.72, 0.0]),
                (6, [-0.72, 0.72, 0.0]),
                (6, [-0.72, -0.72, 0.0]),
                (6, [0.72, -0.72, 0.0]),
                (1, [1.48, 1.48, 0.0]),
                (1, [-1.48, 1.48, 0.0]),
                (1, [-1.48, -1.48, 0.0]),
                (1, [1.48, -1.48, 0.0]),
            ]),
            Degeneracy::None,
        ),
        ("stretched H2", diatomic(1, 1, 3.0), Degeneracy::None),
        ("TiO", diatomic(22, 8, 1.62), Degeneracy::None),
        // No closed shell (two valence electrons, both alpha) and an s + p
        // basis: the ROKS conditions are the UHF's, so the inequalities
        // below become equalities (see the n_C = 0 checks).
        (
            "Li2 (no closed shell)",
            diatomic(3, 3, 3.1),
            Degeneracy::None,
        ),
    ]
}

/// D3h trimethylenemethane: C–C 1.42 Å, C–H 1.08 Å, every H–C–H 120°,
/// generated from the symmetry so the `¹E'` pair is degenerate exactly.
fn trimethylenemethane() -> Molecule {
    let mut atoms = vec![(6u8, [0.0, 0.0, 0.0])];
    for k in 0..3 {
        let theta = 2.0 * std::f64::consts::PI * k as f64 / 3.0;
        let (c, s) = (theta.cos(), theta.sin());
        let carbon = [1.42 * c, 1.42 * s, 0.0];
        atoms.push((6, carbon));
        for sign in [1.0, -1.0] {
            let phi = theta + sign * std::f64::consts::PI / 3.0;
            atoms.push((
                1,
                [
                    carbon[0] + 1.08 * phi.cos(),
                    carbon[1] + 1.08 * phi.sin(),
                    0.0,
                ],
            ));
        }
    }
    triplet(&atoms)
}

/// A reproducible unit direction of length `3N`.
fn direction(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut v: Vec<f64> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
    v
}

fn moved(molecule: &Molecule, d: &[f64], t: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    for (atom, value) in atoms.iter_mut().enumerate() {
        for axis in 0..3 {
            value.position[axis] += t * d[3 * atom + axis];
        }
    }
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("moved")
}

/// Richardson `(4D(h/4) − D(h/2))/3` of central differences, and the ratio
/// `(D(h) − D(h/2))/(D(h/2) − D(h/4))`.
fn richardson(mut f: impl FnMut(f64) -> f64, h: f64) -> (f64, f64) {
    let mut central = |step: f64| (f(step) - f(-step)) / (2.0 * step);
    let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
    let ratio = if (d2 - d4).abs() > 1.0e-10 {
        (d1 - d2) / (d2 - d4)
    } else {
        f64::NAN
    };
    ((4.0 * d4 - d2) / 3.0, ratio)
}

/// `(max |Σ_A g_A|, max |Σ_A r_A × g_A|)`.
fn sum_rules(molecule: &Molecule, gradient: &[[f64; 3]]) -> (f64, f64) {
    let mut force = [0.0_f64; 3];
    let mut torque = [0.0_f64; 3];
    for (atom, g) in molecule.atoms().iter().zip(gradient) {
        let r = atom.position;
        for axis in 0..3 {
            force[axis] += g[axis];
        }
        torque[0] += r[1] * g[2] - r[2] * g[1];
        torque[1] += r[2] * g[0] - r[0] * g[2];
        torque[2] += r[0] * g[1] - r[1] * g[0];
    }
    let max = |v: [f64; 3]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (max(force), max(torque))
}

fn dot(gradient: &[[f64; 3]], d: &[f64]) -> f64 {
    gradient
        .iter()
        .flat_map(|g| g.iter())
        .zip(d)
        .map(|(a, b)| a * b)
        .sum()
}

/// A reproducible proper rotation (from a unit quaternion).
fn random_rotation(seed: u64) -> [[f64; 3]; 3] {
    let q = direction(4, seed);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn rotate(q: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| q[i][0] * v[0] + q[i][1] * v[1] + q[i][2] * v[2])
}

/// `molecule` rotated by `q`, translated, and with its atom order reversed
/// (atom `i` becomes atom `N − 1 − i`).
fn transformed(molecule: &Molecule, q: &[[f64; 3]; 3]) -> Molecule {
    let atoms: Vec<Atom> = molecule
        .atoms()
        .iter()
        .rev()
        .map(|atom| {
            let r = rotate(q, atom.position);
            Atom {
                atomic_number: atom.atomic_number,
                position: [r[0] + 0.7, r[1] - 1.3, r[2] + 2.1],
            }
        })
        .collect();
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("transformed")
}

/// `max_i |g'(N−1−i) − Q g(i)|`.
fn gradient_covariance(q: &[[f64; 3]; 3], original: &[[f64; 3]], moved: &[[f64; 3]]) -> f64 {
    let n = original.len();
    (0..n).fold(0.0_f64, |m, i| {
        let expected = rotate(q, original[i]);
        (0..3).fold(m, |m, k| m.max((moved[n - 1 - i][k] - expected[k]).abs()))
    })
}

/// Per channel, the states grouped by degeneracy (|Δω| ≤ 1e-6): `(ω, Σ⟨S²⟩,
/// Σf)` per group — the individual `⟨S²⟩` and `f` of a degenerate pair
/// depend on the arbitrary basis inside it, the sums do not.
fn degenerate_groups(states: &[gxtb_rs::response::mrsf::tda::MrsfState]) -> Vec<(f64, f64, f64)> {
    let mut groups: Vec<(MrsfChannel, f64, f64, f64)> = Vec::new();
    for state in states {
        let f = state.oscillator_strength.unwrap_or(0.0);
        match groups
            .iter_mut()
            .find(|g| g.0 == state.channel && (g.1 - state.omega).abs() <= 1.0e-6)
        {
            Some(group) => {
                group.2 += state.spin_squared;
                group.3 += f;
            }
            None => groups.push((state.channel, state.omega, state.spin_squared, f)),
        }
    }
    groups.into_iter().map(|g| (g.1, g.2, g.3)).collect()
}

/// The rigid-motion identities of an analytic Hessian `H` with gradient `g`:
/// every row sums to zero along each axis (translation), and with `u_b = Ω
/// r_b` (`Ω` the generator about an axis) `H u = Ω g` (the gradient rotates
/// with the molecule). Returns the worst violation of each.
fn rigid_identities(
    molecule: &Molecule,
    matrix: &gxtb_rs::matrix::Matrix,
    gradient: &[[f64; 3]],
) -> (f64, f64) {
    let ndof = 3 * molecule.len();
    let mut translation = 0.0_f64;
    let mut rotation = 0.0_f64;
    for axis in 0..3 {
        for a in 0..ndof {
            let mut total = 0.0;
            for atom in 0..molecule.len() {
                total += matrix[(a, 3 * atom + axis)];
            }
            translation = translation.max(total.abs());
        }
        let generator = |v: [f64; 3]| -> [f64; 3] {
            match axis {
                0 => [0.0, -v[2], v[1]],
                1 => [v[2], 0.0, -v[0]],
                _ => [-v[1], v[0], 0.0],
            }
        };
        let u: Vec<f64> = molecule
            .atoms()
            .iter()
            .flat_map(|atom| generator(atom.position))
            .collect();
        let rotated: Vec<f64> = gradient.iter().flat_map(|g| generator(*g)).collect();
        for (a, target) in rotated.iter().enumerate() {
            let hu: f64 = u
                .iter()
                .enumerate()
                .map(|(b, ub)| matrix[(a, b)] * ub)
                .sum();
            rotation = rotation.max((hu - target).abs());
        }
    }
    (translation, rotation)
}

#[test]
#[ignore = "heavy: sixteen ROKS + MRSF references, gradients and Richardson ladders (minutes)"]
fn mrsf_and_roks_on_sixteen_triplet_molecules() {
    let calc = calculator();
    let base = MrsfRequest {
        n_states: 4,
        tolerance: 1.0e-9,
        reference_tolerance: 1.0e-10,
        ..MrsfRequest::default()
    };
    let mut failures: Vec<String> = Vec::new();
    let mut check = |label: &str, what: &str, ok: bool, detail: String| {
        let verdict = if ok { "ok  " } else { "FAIL" };
        eprintln!("  [{verdict}] {what}: {detail}");
        if !ok {
            failures.push(format!("{label}: {what}: {detail}"));
        }
    };
    for (index, (label, molecule, degeneracy)) in systems().into_iter().enumerate() {
        eprintln!("=== {label} ({} atoms)", molecule.len());
        let d = direction(3 * molecule.len(), 17 + index as u64);

        // The ROKS >= UHF invariant, and the ROKS start (the UHF natural
        // orbitals), refer to the UHF MINIMUM (see `uhf_minimum_options`).
        let options = match uhf_minimum_options(&calc, &molecule) {
            Ok((options, note)) => {
                if let Some(note) = note {
                    eprintln!("  {note}");
                }
                options
            }
            Err(error) => {
                check(label, "UHF stability", false, format!("error: {error}"));
                continue;
            }
        };

        // ROKS + the ROKS gradient.
        let (reference, roks) = match restricted_open_shell_gradient(
            &calc,
            &molecule,
            &options,
            1.0e-10,
            RoksDriver::Both,
        ) {
            Ok(value) => value,
            Err(error) => {
                check(label, "ROKS reference", false, format!("error: {error}"));
                continue;
            }
        };
        check(
            label,
            "ROKS converged",
            reference.converged,
            format!(
                "{} cycles, max |g| {:.2e}",
                reference.cycles, reference.gradient_max
            ),
        );
        let above = reference.energy_electronic - reference.uhf_energy_electronic;
        check(
            label,
            "E_ROKS >= E_UHF",
            above >= -1.0e-9,
            format!("{above:+.3e} Eh"),
        );
        if reference.n_closed == 0 {
            // With no closed shell the ROKS stationarity (the O-V block of
            // F^alpha) IS the UHF's: the two determinants coincide.
            check(
                label,
                "n_C = 0: E_ROKS = E_UHF",
                above.abs() <= 1.0e-9,
                format!("{above:+.3e} Eh"),
            );
        }
        check(
            label,
            "ROKS multipliers symmetric",
            reference.multiplier_asymmetry <= 1.0e-6,
            format!("{:.2e}", reference.multiplier_asymmetry),
        );
        match restricted_open_shell_reference(&calc, &molecule, &options, 1.0e-10, RoksDriver::Both)
        {
            Ok((generated, _)) => {
                let s = &generated.overlap;
                // `trace_product` is the Frobenius product sum_ij X_ij Y_ij =
                // tr(X Y^T), so tr(A S B S) is <A S, S B> (P and S symmetric).
                let trace_asbs =
                    |a: &gxtb_rs::matrix::Matrix, b: &gxtb_rs::matrix::Matrix| -> f64 {
                        a.mul(s)
                            .expect("A S")
                            .trace_product(&s.mul(b).expect("S B"))
                            .expect("tr(A S B S)")
                    };
                let spin =
                    |pa: &gxtb_rs::matrix::Matrix, pb: &gxtb_rs::matrix::Matrix| -> (f64, f64) {
                        let na = pa.trace_product(s).expect("N_alpha");
                        let nb = pb.trace_product(s).expect("N_beta");
                        let sz = 0.5 * (na - nb);
                        (sz * (sz + 1.0), sz * (sz + 1.0) + nb - trace_asbs(pa, pb))
                    };
                let (exact, roks_s2) = spin(&reference.alpha_density, &reference.beta_density);
                let uhf = generated.unrestricted_scf.as_ref().expect("the UHF start");
                let (_, uhf_s2) = spin(&uhf.alpha_density, &uhf.beta_density);
                // The harness checks itself: a single determinant never has
                // <S^2> below S_z(S_z+1) (the recorded-run run read 1.81 for O2 through
                // a Frobenius-for-trace slip, and this line would have said so).
                check(
                    label,
                    "UHF <S^2> >= S(S+1) (harness self-check)",
                    uhf_s2 >= exact - 1.0e-8,
                    format!("{uhf_s2:.6} vs {exact:.4}"),
                );
                check(
                    label,
                    "ROKS <S^2> = S(S+1)",
                    (roks_s2 - exact).abs() <= 1.0e-8,
                    format!("{roks_s2:.10} vs {exact:.4} (UHF {uhf_s2:.6})"),
                );
                let shared = |roks: &gxtb_rs::matrix::Matrix, start: &gxtb_rs::matrix::Matrix| {
                    let n = roks.trace_product(s).expect("N");
                    if n < 0.5 {
                        return 1.0;
                    }
                    trace_asbs(roks, start) / n
                };
                let alpha = shared(&reference.alpha_density, &uhf.alpha_density);
                let beta = shared(&reference.beta_density, &uhf.beta_density);
                check(
                    label,
                    "ROKS occupied spaces vs UHF",
                    alpha.min(beta) >= 0.9,
                    format!("alpha {alpha:.6}, beta {beta:.6}"),
                );
            }
            Err(error) => check(label, "ROKS <S^2>", false, format!("error: {error}")),
        }
        let (force, torque) = sum_rules(&molecule, &roks.gradient);
        check(
            label,
            "ROKS gradient sum rules",
            force <= 1.0e-8 && torque <= 1.0e-7,
            format!("force {force:.2e}, torque {torque:.2e}"),
        );
        let analytic = dot(&roks.gradient, &d);
        let (fd, ratio) = richardson(
            |t| {
                restricted_open_shell_gradient(
                    &calc,
                    &moved(&molecule, &d, t),
                    &options,
                    1.0e-10,
                    RoksDriver::Both,
                )
                .map(|(_, g)| g.energy_total)
                .unwrap_or(f64::NAN)
            },
            1.0e-2,
        );
        check(
            label,
            "ROKS gradient . d vs Richardson",
            (analytic - fd).abs() <= 1.0e-6 * analytic.abs().max(1.0e-2),
            format!("{analytic:+.10e} vs {fd:+.10e} (ratio {ratio:.3})"),
        );

        // RO-g-xTB Hessian (the ROKS part of the ROKS/MRSF Hessians).
        match restricted_open_shell_hessian(&calc, &molecule, &options, 1.0e-10) {
            Ok(hessian) => {
                let ndof = 3 * molecule.len();
                let scale = hessian.matrix.max_abs().max(1.0e-3);
                check(
                    label,
                    "RO-g-xTB Hessian asymmetry",
                    hessian.asymmetry <= 1.0e-7 * scale,
                    format!(
                        "{:.2e} on {scale:.2e}, residual {:.2e}",
                        hessian.asymmetry, hessian.max_residual
                    ),
                );
                let (translation, rotation) =
                    rigid_identities(&molecule, &hessian.matrix, &hessian.gradient);
                check(
                    label,
                    "RO-g-xTB Hessian translation and rotation",
                    translation <= 1.0e-7 * scale && rotation <= 1.0e-7 * scale,
                    format!("translation {translation:.2e}, rotation {rotation:.2e}"),
                );
                let hdd: f64 = (0..ndof)
                    .map(|a| {
                        (0..ndof)
                            .map(|b| d[a] * hessian.matrix[(a, b)] * d[b])
                            .sum::<f64>()
                    })
                    .sum();
                let (fd2, ratio2) = richardson(
                    |t| {
                        restricted_open_shell_gradient(
                            &calc,
                            &moved(&molecule, &d, t),
                            &options,
                            1.0e-10,
                            RoksDriver::Both,
                        )
                        .map(|(_, g)| dot(&g.gradient, &d))
                        .unwrap_or(f64::NAN)
                    },
                    1.0e-2,
                );
                check(
                    label,
                    "RO-g-xTB Hessian d.H.d vs Richardson of the gradient",
                    (hdd - fd2).abs() <= 1.0e-6 * scale,
                    format!("{hdd:+.10e} vs {fd2:+.10e} (ratio {ratio2:.3})"),
                );
            }
            Err(error) => check(label, "RO-g-xTB Hessian", false, format!("error: {error}")),
        }

        // MRSF-TDA + MRSF transition dipoles.
        let report = match mrsf_states(&calc, &molecule, &options, &base) {
            Ok(report) => report,
            Err(error) => {
                check(label, "MRSF states", false, format!("error: {error}"));
                continue;
            }
        };
        check(
            label,
            "MRSF Davidson converged",
            report.converged,
            String::new(),
        );
        if let Some((residual, scale)) = report.goldstone {
            check(
                label,
                "Goldstone identity",
                residual <= 1.0e-9 * scale.max(1.0),
                format!("{residual:.2e} on {scale:.2e}"),
            );
        }
        let singlets: Vec<_> = report
            .states
            .iter()
            .filter(|s| s.channel == MrsfChannel::Singlet)
            .collect();
        let triplets: Vec<_> = report
            .states
            .iter()
            .filter(|s| s.channel == MrsfChannel::Triplet)
            .collect();
        let mut table = String::new();
        for state in &report.states {
            table += &format!(
                "{}{}={:+.4}eV(<S2>{:.3}{}) ",
                if state.channel == MrsfChannel::Singlet {
                    "S"
                } else {
                    "T"
                },
                state.root,
                state.omega * 27.211386245988,
                state.spin_squared,
                state
                    .oscillator_strength
                    .map_or(String::new(), |f| format!(",f{f:.4}"))
            );
        }
        eprintln!("  states: {table}");
        let lowest_triplet = triplets
            .iter()
            .map(|s| s.omega)
            .fold(f64::INFINITY, f64::min);
        check(
            label,
            "lowest triplet-channel root <= 0 (variational) and small",
            lowest_triplet <= 1.0e-8 && lowest_triplet > -0.05,
            format!("{lowest_triplet:+.3e} Eh"),
        );
        if reference.n_closed == 0 {
            // The Goldstone right-hand side [q in V] F^alpha_qp - [p in C] F^beta_qp
            // is the O-V block of F^alpha, zero at convergence: X_G is an exact
            // eigenvector and T0 sits at omega = 0 to the solver's accuracy.
            let rhs = report.goldstone.map_or(f64::NAN, |(_, scale)| scale);
            check(
                label,
                "n_C = 0: T0 at omega = 0 exactly, Goldstone right-hand side 0",
                lowest_triplet.abs() <= 1.0e-8 && rhs <= 1.0e-8,
                format!("omega_T0 {lowest_triplet:+.3e} Eh, max |rhs| {rhs:.3e}"),
            );
        }
        let spins_ok = report
            .states
            .iter()
            .all(|s| s.spin_squared >= -1.0e-12 && s.spin_squared <= 2.0 + 1.0e-12);
        // The reported <S^2> is the quadratic form 2 * (C->V weight) in the
        // singlet channel and 2 in the triplet one; that the exact S^2 of the
        // determinants IS this form (off-diagonals included) is gated on the
        // toy CI (tda.rs). Here: the range it implies.
        check(
            label,
            "<S^2> in [0, 2] (C->V weight)",
            spins_ok,
            String::new(),
        );
        let strengths_ok = report.states.iter().all(|s| {
            s.oscillator_strength
                .is_none_or(|f| f.is_finite() && f >= -1.0e-14)
        });
        check(
            label,
            "oscillator strengths finite and >= 0",
            strengths_ok,
            String::new(),
        );
        let mut closest = f64::INFINITY;
        for a in 0..singlets.len().min(3) {
            for b in (a + 1)..singlets.len().min(3) {
                closest = closest.min((singlets[a].omega - singlets[b].omega).abs());
            }
        }
        if degeneracy == Degeneracy::Pair {
            check(
                label,
                "symmetry-degenerate singlet pair (1Delta)",
                closest <= 1.0e-6,
                format!("closest pair among the three lowest singlets {closest:.2e} Eh"),
            );
        } else {
            eprintln!("  closest pair among the three lowest singlets {closest:.2e} Eh");
        }

        // The MRSF gradient on the lowest singlet at least 5e-3 Eh from every other root of
        // its channel. The computed roots alone cannot tell (a Pi pair can
        // straddle the last computed root), so a candidate is confirmed by the
        // gap the MRSF gradient itself reports, which looks one root further.
        let candidates: Vec<usize> = singlets
            .iter()
            .filter(|s| {
                singlets
                    .iter()
                    .filter(|o| o.root != s.root)
                    .all(|o| (o.omega - s.omega).abs() >= 5.0e-3)
            })
            .map(|s| s.root)
            .collect();
        let mut chosen = None;
        for root in candidates {
            let request = MrsfGradientRequest {
                channel: MrsfChannel::Singlet,
                root,
                base: base.clone(),
                ..MrsfGradientRequest::default()
            };
            match mrsf_gradient(&calc, &molecule, &options, &request) {
                Ok(gradient) if gradient.gap >= 5.0e-3 => {
                    chosen = Some((root, request, gradient));
                    break;
                }
                Ok(gradient) => eprintln!(
                    "  S{root}: {:.2e} Eh from an uncomputed root of its channel; next candidate",
                    gradient.gap
                ),
                Err(error) => {
                    check(
                        label,
                        "MRSF gradient",
                        false,
                        format!("S{root}: error: {error}"),
                    );
                }
            }
        }
        let Some((root, request, gradient)) = chosen else {
            eprintln!(
                "  no well-separated singlet among the computed roots; the MRSF gradient and the ROKS/MRSF Hessians skipped"
            );
            continue;
        };
        let (force, torque) = sum_rules(&molecule, &gradient.gradient);
        check(
            label,
            "MRSF gradient sum rules",
            force <= 1.0e-8 && torque <= 1.0e-7,
            format!(
                "S{root}: force {force:.2e}, torque {torque:.2e}, Z {} it",
                gradient.z_iterations
            ),
        );
        let analytic = dot(&gradient.gradient, &d);
        let (fd, ratio) = richardson(
            |t| {
                mrsf_state_energy(
                    &calc,
                    &moved(&molecule, &d, t),
                    &options,
                    MrsfChannel::Singlet,
                    root,
                    &base,
                )
                .map(|(e, _)| e)
                .unwrap_or(f64::NAN)
            },
            1.0e-2,
        );
        check(
            label,
            "MRSF gradient . d vs Richardson",
            (analytic - fd).abs() <= 1.0e-6 * analytic.abs().max(1.0e-2),
            format!("S{root}: {analytic:+.10e} vs {fd:+.10e} (ratio {ratio:.3})"),
        );

        // The ROKS/MRSF Hessians on the same state.
        let hessian = match mrsf_hessian(&calc, &molecule, &options, &request) {
            Ok(hessian) => hessian,
            Err(error) => {
                check(
                    label,
                    "MRSF Hessian",
                    false,
                    format!("S{root}: error: {error}"),
                );
                continue;
            }
        };
        let ndof = 3 * molecule.len();
        let scale = hessian.matrix.max_abs().max(1.0e-3);
        check(
            label,
            "MRSF Hessian internal routes",
            hessian.omega_gradient_mismatch <= 1.0e-8
                && hessian.reference_route_mismatch <= 1.0e-7 * scale
                && hessian.kernel_frame_mismatch <= 1.0e-12 * scale,
            format!(
                "omega^[a] vs the MRSF gradient {:.2e}, ROKS two routes {:.2e}, frame {:.2e}, amplitude residual \
                 {:.2e}",
                hessian.omega_gradient_mismatch,
                hessian.reference_route_mismatch,
                hessian.kernel_frame_mismatch,
                hessian.amplitude_residual
            ),
        );
        check(
            label,
            "MRSF Hessian asymmetry",
            hessian.asymmetry <= 1.0e-7 * scale,
            format!("{:.2e} on {scale:.2e}", hessian.asymmetry),
        );
        let (translation, rotation) =
            rigid_identities(&molecule, &hessian.matrix, &hessian.gradient);
        check(
            label,
            "MRSF Hessian translation and rotation",
            translation <= 1.0e-7 * scale && rotation <= 1.0e-7 * scale,
            format!("translation {translation:.2e}, rotation {rotation:.2e} on {scale:.2e}"),
        );
        let hdd: f64 = (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| d[a] * hessian.matrix[(a, b)] * d[b])
                    .sum::<f64>()
            })
            .sum();
        let (fd2, ratio2) = richardson(
            |t| {
                mrsf_gradient(&calc, &moved(&molecule, &d, t), &options, &request)
                    .map(|g| dot(&g.gradient, &d))
                    .unwrap_or(f64::NAN)
            },
            1.0e-2,
        );
        check(
            label,
            "MRSF Hessian d.H.d vs Richardson of the gradient",
            (hdd - fd2).abs() <= 1.0e-6 * scale,
            format!("S{root}: {hdd:+.10e} vs {fd2:+.10e} (ratio {ratio2:.3})"),
        );

        // Covariance: rotate, translate, reverse the atom order.
        let q = random_rotation(101 + index as u64);
        let copy = transformed(&molecule, &q);
        let copy_options = match uhf_minimum_options(&calc, &copy) {
            Ok((copy_options, _)) => copy_options,
            Err(error) => {
                check(
                    label,
                    "covariance: UHF stability of the copy",
                    false,
                    format!("error: {error}"),
                );
                continue;
            }
        };
        match restricted_open_shell_gradient(&calc, &copy, &copy_options, 1.0e-10, RoksDriver::Both)
        {
            Ok((copy_reference, copy_roks)) => {
                let de = (copy_reference.energy_electronic - reference.energy_electronic).abs();
                let dg = gradient_covariance(&q, &roks.gradient, &copy_roks.gradient);
                check(
                    label,
                    "ROKS covariance",
                    de <= 1.0e-9 && dg <= 1.0e-8,
                    format!("|dE| {de:.2e}, gradient {dg:.2e}"),
                );
            }
            Err(error) => check(label, "ROKS covariance", false, format!("error: {error}")),
        }
        match mrsf_states(&calc, &copy, &copy_options, &base) {
            Ok(copy_report) => {
                let (a, b) = (
                    degenerate_groups(&report.states),
                    degenerate_groups(&copy_report.states),
                );
                let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
                for (x, y) in a.iter().zip(&b) {
                    worst.0 = worst.0.max((x.0 - y.0).abs());
                    worst.1 = worst.1.max((x.1 - y.1).abs());
                    worst.2 = worst.2.max((x.2 - y.2).abs());
                }
                check(
                    label,
                    "MRSF covariance (omega, <S^2>, f)",
                    a.len() == b.len()
                        && worst.0 <= 1.0e-8
                        && worst.1 <= 1.0e-8
                        && worst.2 <= 1.0e-8,
                    format!(
                        "{} vs {} groups; omega {:.2e}, <S^2> {:.2e}, f {:.2e}",
                        a.len(),
                        b.len(),
                        worst.0,
                        worst.1,
                        worst.2
                    ),
                );
            }
            Err(error) => check(label, "MRSF covariance", false, format!("error: {error}")),
        }
        match mrsf_gradient(&calc, &copy, &copy_options, &request) {
            Ok(copy_gradient) => {
                let dg = gradient_covariance(&q, &gradient.gradient, &copy_gradient.gradient);
                check(
                    label,
                    "MRSF gradient covariance",
                    dg <= 1.0e-8,
                    format!("S{root}: {dg:.2e}"),
                );
            }
            Err(error) => check(
                label,
                "MRSF gradient covariance",
                false,
                format!("error: {error}"),
            ),
        }
        match mrsf_hessian(&calc, &copy, &copy_options, &request) {
            Ok(copy_hessian) => {
                let n = molecule.len();
                let mut worst = 0.0_f64;
                for i in 0..n {
                    for j in 0..n {
                        for (alpha, q_alpha) in q.iter().enumerate() {
                            for (beta, q_beta) in q.iter().enumerate() {
                                let expected: f64 = (0..9)
                                    .map(|kl| {
                                        let (k, l) = (kl / 3, kl % 3);
                                        q_alpha[k]
                                            * hessian.matrix[(3 * i + k, 3 * j + l)]
                                            * q_beta[l]
                                    })
                                    .sum();
                                let got = copy_hessian.matrix
                                    [(3 * (n - 1 - i) + alpha, 3 * (n - 1 - j) + beta)];
                                worst = worst.max((got - expected).abs());
                            }
                        }
                    }
                }
                check(
                    label,
                    "MRSF Hessian covariance (Q H Q^T, permuted)",
                    worst <= 1.0e-7 * scale,
                    format!("S{root}: {worst:.2e} on {scale:.2e}"),
                );
            }
            Err(error) => check(
                label,
                "MRSF Hessian covariance",
                false,
                format!("error: {error}"),
            ),
        }
    }
    eprintln!("=== {} failures", failures.len());
    for failure in &failures {
        eprintln!("  {failure}");
    }
    assert!(
        failures.is_empty(),
        "{} MRSF/ROKS validation failures",
        failures.len()
    );
}

/// Size consistency: a triplet and a closed shell 100 bohr apart (no dipole
/// on the partner, so the residual interaction is below 1e-9 Eh). The ROKS
/// total energy is the sum of the fragments' (ROKS triplet + RHF closed
/// shell), and the triplet's lowest MRSF states reappear in the dimer: a
/// spurious long-range coupling in the exchange, the kernel or the EEQ-BC
/// charges (a charge transfer between the fragments) shows up here. Only the
/// TRIPLET fragment's states are required: an excitation localized on the
/// closed-shell partner is a C→V spin flip from the dimer's reference, the
/// block that is not spin-complete, so its failure to reproduce the isolated
/// partner is a property of the method, not a defect (and those states lie
/// far above the two lowest compared here).
#[test]
#[ignore = "heavy: MRSF on two separated dimers and their fragments"]
fn mrsf_is_size_consistent() {
    let calc = calculator();
    let options = tight();
    let base = MrsfRequest {
        n_states: 3,
        tolerance: 1.0e-9,
        reference_tolerance: 1.0e-10,
        ..MrsfRequest::default()
    };
    let far = 100.0;
    let methylene = vec![
        (6u8, [0.0, 0.0, 0.0]),
        (1u8, [0.0, 0.9953 * ANGSTROM, 0.4128 * ANGSTROM]),
        (1u8, [0.0, -0.9953 * ANGSTROM, 0.4128 * ANGSTROM]),
    ];
    let oxygen = vec![(8u8, [0.0, 0.0, 0.0]), (8u8, [0.0, 0.0, 1.21 * ANGSTROM])];
    let hydrogen = vec![(1u8, [far, 0.0, 0.0]), (1u8, [far, 0.0, 0.74 * ANGSTROM])];
    let nitrogen = vec![(7u8, [far, 0.0, 0.0]), (7u8, [far, 0.0, 1.10 * ANGSTROM])];
    let build = |atoms: &[(u8, [f64; 3])], multiplicity: u8| {
        Molecule::with_charge_and_multiplicity(
            atoms
                .iter()
                .map(|&(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
            multiplicity,
        )
        .expect("fragment")
    };
    let mut failures = Vec::new();
    for (label, triplet_atoms, partner_atoms) in [
        ("CH2 + H2", &methylene, &hydrogen),
        ("O2 + N2", &oxygen, &nitrogen),
    ] {
        let a = build(triplet_atoms, 3);
        let b = build(partner_atoms, 1);
        let dimer_atoms: Vec<(u8, [f64; 3])> = triplet_atoms
            .iter()
            .chain(partner_atoms.iter())
            .copied()
            .collect();
        let ab = build(&dimer_atoms, 3);
        let (_, roks_a) =
            restricted_open_shell_gradient(&calc, &a, &options, 1.0e-10, RoksDriver::Both)
                .expect("A");
        let (_, roks_ab) =
            restricted_open_shell_gradient(&calc, &ab, &options, 1.0e-10, RoksDriver::Both)
                .expect("AB");
        let e_b = calc
            .calculate_with_generated_scf(&b, options.clone())
            .expect("B")
            .energy
            .total();
        let additivity = roks_ab.energy_total - roks_a.energy_total - e_b;
        // The same sum on the UHF: a non-additivity already present there is
        // the model's (the fragments' basis and charges), not the method's.
        let uhf_total = |m: &Molecule| {
            calc.calculate_with_generated_scf(m, options.clone())
                .expect("UHF")
                .energy
                .total()
        };
        let uhf_additivity = uhf_total(&ab) - uhf_total(&a) - e_b;
        let states_a = mrsf_states(&calc, &a, &options, &base).expect("MRSF A");
        // Enough dimer roots that the fragment's second state per channel is
        // among them (O2 + N2: with 6 the second O2 triplet at +0.164 was not).
        let dimer_request = MrsfRequest {
            n_states: 12,
            ..base.clone()
        };
        let states_ab = mrsf_states(&calc, &ab, &options, &dimer_request).expect("MRSF AB");
        // Each of the triplet fragment's two lowest states per channel must
        // reappear in the dimer: matched to the dimer state of the same
        // channel nearest in omega (the dimer spectrum also holds excitations
        // of the partner and between the fragments, which may lie lower).
        let mut worst = 0.0_f64;
        for channel in [MrsfChannel::Singlet, MrsfChannel::Triplet] {
            let pick = |report: &gxtb_rs::response::mrsf::tda::MrsfReport| -> Vec<(f64, f64)> {
                report
                    .states
                    .iter()
                    .filter(|s| s.channel == channel)
                    .map(|s| (s.omega, s.spin_squared))
                    .collect()
            };
            let dimer = pick(&states_ab);
            for &(omega, spin) in pick(&states_a).iter().take(2) {
                let nearest = dimer
                    .iter()
                    .min_by(|x, y| (x.0 - omega).abs().total_cmp(&(y.0 - omega).abs()))
                    .copied()
                    .unwrap_or((f64::INFINITY, f64::INFINITY));
                worst = worst
                    .max((nearest.0 - omega).abs())
                    .max((nearest.1 - spin).abs());
                eprintln!(
                    "SIZE {label}: {channel:?} fragment omega {omega:+.8} (<S^2> {spin:.4}) -> dimer \
                     {:+.8} (<S^2> {:.4})",
                    nearest.0, nearest.1
                );
            }
        }
        eprintln!(
            "SIZE {label}: E(AB) - E(A) - E(B) = {additivity:+.3e} Eh (UHF {uhf_additivity:+.3e}); the fragment's two lowest states \
             per channel against their nearest dimer states: max |d omega|, |d <S^2>| {worst:.3e}"
        );
        if additivity.abs() > 1.0e-7 || worst > 1.0e-6 {
            failures.push(format!(
                "{label}: additivity {additivity:+.3e} (UHF {uhf_additivity:+.3e}), states {worst:.3e}"
            ));
        }
    }
    assert!(failures.is_empty(), "size consistency: {failures:?}");
}

/// The S0/S1 conical intersection of ethylene, MRSF's reason to exist: from a
/// twisted, pyramidalized start, the penalty MECI (analytic S0 and S1
/// gradients), then the branching-plane fit of `ΔE²`. A true intersection
/// has two positive in-plane curvatures (a double cone) and a genuine second
/// branching direction (the second eigenvalue of `∇²ΔE²` well above the
/// third); a linear-response collapse of the branching space to one dimension
/// would show a second eigenvalue near the third.
#[test]
#[ignore = "heavy: a MECI search and a branching-plane fit (hundreds of MRSF gradients)"]
fn mrsf_ethylene_conical_intersection_topology() {
    let calc = calculator();
    let options = tight();
    let start = triplet(&[
        (6, [0.0, 0.0, 0.0]),
        (6, [0.0, 0.0, 1.40]),
        (1, [0.92, 0.0, -0.56]),
        (1, [-0.92, 0.0, -0.56]),
        (1, [0.60, 0.92, 1.96]),
        (1, [0.60, -0.92, 1.96]),
    ]);
    let request = MeciRequest {
        base: MrsfRequest {
            n_states: 3,
            tolerance: 1.0e-9,
            reference_tolerance: 1.0e-10,
            ..MrsfRequest::default()
        },
        gradient_tolerance: 5.0e-4,
        gap_tolerance: 2.0e-3,
        max_iterations: 150,
        ..MeciRequest::default()
    };
    let meci = penalty_meci(&calc, &start, &options, &request).expect("MECI");
    eprintln!(
        "MECI ethylene S0/S1: converged {} in {} iterations, gap {:.3e} Eh",
        meci.converged, meci.iterations, meci.gap
    );
    for (iteration, value, gap, g) in &meci.history {
        eprintln!("  {iteration:3} L {value:.10} gap {gap:.3e} max|grad L| {g:.3e}");
    }
    let fit = branching_plane_fit(
        &calc,
        &meci.molecule,
        &options,
        &request,
        1.0e-3,
        &[0.01, 0.02],
        8,
    )
    .expect("branching plane");
    eprintln!(
        "MECI branching plane: grad^2(dE^2) eigenvalues {:.3e} {:.3e} (third {:.3e}); fit a {:.3e}, \
         C eigenvalues {:.3e} {:.3e}, delta^2 {:.3e}, offset {:?}",
        fit.hessian_eigenvalues[0],
        fit.hessian_eigenvalues[1],
        fit.hessian_eigenvalues[2],
        fit.a,
        fit.c_eigenvalues[0],
        fit.c_eigenvalues[1],
        fit.delta_squared,
        fit.offset
    );
    assert!(
        meci.gap.abs() <= 5.0e-3,
        "no intersection region reached (gap {:.3e})",
        meci.gap
    );
    assert!(
        fit.c_eigenvalues.iter().all(|c| *c > 0.0),
        "the in-plane dE^2 is not a double cone: {:?}",
        fit.c_eigenvalues
    );
    assert!(
        fit.hessian_eigenvalues[1] >= 10.0 * fit.hessian_eigenvalues[2].abs(),
        "the branching space collapsed: {:?}",
        fit.hessian_eigenvalues
    );
}

/// A closed-shell singlet from `(Z, [x, y, z] Å)`.
fn singlet(atoms: &[(u8, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|&(atomic_number, p)| Atom {
                atomic_number,
                position: [p[0] * ANGSTROM, p[1] * ANGSTROM, p[2] * ANGSTROM],
            })
            .collect(),
        0,
    )
    .expect("molecule")
}

fn closed_shell_systems() -> Vec<(&'static str, Molecule)> {
    let ring = |radius: f64, z: u8| -> Vec<(u8, [f64; 3])> {
        (0..6)
            .map(|k| {
                let angle = std::f64::consts::PI / 3.0 * k as f64;
                (z, [radius * angle.cos(), radius * angle.sin(), 0.0])
            })
            .collect()
    };
    let mut benzene = ring(1.397, 6);
    benzene.extend(ring(2.481, 1));
    vec![
        (
            "H2O",
            singlet(&[
                (8, [0.0, 0.0, 0.117]),
                (1, [0.0, 0.757, -0.469]),
                (1, [0.0, -0.757, -0.469]),
            ]),
        ),
        (
            "NH3",
            singlet(&[
                (7, [0.0, 0.0, 0.1165]),
                (1, [0.0, 0.9377, -0.2718]),
                (1, [0.8121, -0.4689, -0.2718]),
                (1, [-0.8121, -0.4689, -0.2718]),
            ]),
        ),
        (
            "CH4",
            singlet(&[
                (6, [0.0, 0.0, 0.0]),
                (1, [0.629, 0.629, 0.629]),
                (1, [-0.629, -0.629, 0.629]),
                (1, [-0.629, 0.629, -0.629]),
                (1, [0.629, -0.629, -0.629]),
            ]),
        ),
        (
            "HF",
            singlet(&[(9, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 0.917])]),
        ),
        (
            "N2",
            singlet(&[(7, [0.0, 0.0, 0.0]), (7, [0.0, 0.0, 1.098])]),
        ),
        (
            "CO",
            singlet(&[(6, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 1.128])]),
        ),
        (
            "HCN",
            singlet(&[
                (1, [0.0, 0.0, -1.066]),
                (6, [0.0, 0.0, 0.0]),
                (7, [0.0, 0.0, 1.156]),
            ]),
        ),
        (
            "C2H2",
            singlet(&[
                (6, [0.0, 0.0, 0.601]),
                (6, [0.0, 0.0, -0.601]),
                (1, [0.0, 0.0, 1.663]),
                (1, [0.0, 0.0, -1.663]),
            ]),
        ),
        (
            "C2H4",
            singlet(&[
                (6, [0.0, 0.0, 0.667]),
                (6, [0.0, 0.0, -0.667]),
                (1, [0.0, 0.923, 1.232]),
                (1, [0.0, -0.923, 1.232]),
                (1, [0.0, 0.923, -1.232]),
                (1, [0.0, -0.923, -1.232]),
            ]),
        ),
        (
            "H2CO",
            singlet(&[
                (6, [0.0, 0.0, 0.0]),
                (8, [0.0, 0.0, 1.205]),
                (1, [0.0, 0.943, -0.587]),
                (1, [0.0, -0.943, -0.587]),
            ]),
        ),
        (
            "CH3OH",
            singlet(&[
                (6, [-0.047, 0.664, 0.0]),
                (8, [-0.047, -0.758, 0.0]),
                (1, [-1.086, 0.975, 0.0]),
                (1, [0.431, 1.086, 0.891]),
                (1, [0.431, 1.086, -0.891]),
                (1, [0.869, -1.082, 0.0]),
            ]),
        ),
        (
            "CO2",
            singlet(&[
                (6, [0.0, 0.0, 0.0]),
                (8, [0.0, 0.0, 1.162]),
                (8, [0.0, 0.0, -1.162]),
            ]),
        ),
        (
            "H2O2",
            singlet(&[
                (8, [0.0, 0.7375, -0.0528]),
                (8, [0.0, -0.7375, -0.0528]),
                (1, [0.8190, 0.8986, 0.4225]),
                (1, [-0.8190, -0.8986, 0.4225]),
            ]),
        ),
        (
            "LiF",
            singlet(&[(3, [0.0, 0.0, 0.0]), (9, [0.0, 0.0, 1.564])]),
        ),
        ("C6H6", singlet(&benzene)),
    ]
}

#[test]
#[ignore = "heavy: MRSF on fifteen closed-shell molecules, singlet and triplet inputs"]
fn mrsf_from_a_closed_shell_singlet_input() {
    let calc = calculator();
    let options = tight();
    let request = MrsfRequest {
        n_states: 3,
        tolerance: 1.0e-9,
        reference_tolerance: 1.0e-10,
        ..MrsfRequest::default()
    };
    let hartree_ev = 27.211_386_245_988;
    let mut failures = Vec::new();
    for (label, molecule) in closed_shell_systems() {
        let triplet = Molecule::with_charge_and_multiplicity(molecule.atoms().to_vec(), 0, 3)
            .expect("triplet");
        let from_singlet = match mrsf_states(&calc, &molecule, &options, &request) {
            Ok(report) => report,
            Err(error) => {
                failures.push(format!("{label}: singlet input refused: {error}"));
                continue;
            }
        };
        let from_triplet = match mrsf_states(&calc, &triplet, &options, &request) {
            Ok(report) => report,
            Err(error) => {
                failures.push(format!("{label}: triplet input refused: {error}"));
                continue;
            }
        };
        let identical = from_singlet.states.len() == from_triplet.states.len()
            && from_singlet
                .states
                .iter()
                .zip(&from_triplet.states)
                .all(|(a, b)| {
                    a.channel == b.channel
                        && a.root == b.root
                        && a.omega.to_bits() == b.omega.to_bits()
                        && a.spin_squared.to_bits() == b.spin_squared.to_bits()
                });
        let rhf = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("RHF")
            .scf
            .energy_electronic;
        let singlets: Vec<_> = from_singlet
            .states
            .iter()
            .filter(|s| s.channel == MrsfChannel::Singlet)
            .collect();
        let triplets: Vec<_> = from_singlet
            .states
            .iter()
            .filter(|s| s.channel == MrsfChannel::Triplet)
            .collect();
        let s0 = singlets[0];
        let lowest_triplet = triplets
            .iter()
            .map(|s| s.energy_electronic)
            .fold(f64::INFINITY, f64::min);
        let s1 = singlets.get(1).map_or(f64::NAN, |s| {
            (s.energy_electronic - s0.energy_electronic) * hartree_ev
        });
        let t1 = (lowest_triplet - s0.energy_electronic) * hartree_ev;
        eprintln!(
            "CLOSED {label:6}: converged {}; singlet == triplet input {identical}; E(S0) - E(RHF) = {:+.6e} Eh; \
             <S^2>(S0) {:.4}; S1 {s1:.3} eV, T1 {t1:.3} eV above S0; E_ROKS - E(S0) {:.3} eV",
            from_singlet.converged,
            s0.energy_electronic - rhf,
            s0.spin_squared,
            (from_singlet.reference.energy_electronic - s0.energy_electronic) * hartree_ev
        );
        if !(from_singlet.converged && from_triplet.converged) {
            failures.push(format!("{label}: not converged"));
        }
        if !identical {
            failures.push(format!(
                "{label}: the singlet input's states differ from the triplet input's"
            ));
        }
        if from_singlet.input_multiplicity != 1 || from_triplet.input_multiplicity != 3 {
            failures.push(format!("{label}: input multiplicity not recorded"));
        }
        if s0.energy_electronic >= lowest_triplet {
            failures.push(format!(
                "{label}: S0 is not below every triplet root (T1 - S0 = {t1:+.3} eV)"
            ));
        }
        if s0.spin_squared >= 0.1 {
            failures.push(format!("{label}: <S^2>(S0) = {:.4}", s0.spin_squared));
        }
    }
    eprintln!("=== {} failures", failures.len());
    for failure in &failures {
        eprintln!("[FAIL] {failure}");
    }
    assert!(failures.is_empty(), "closed-shell MRSF: {failures:?}");
}
