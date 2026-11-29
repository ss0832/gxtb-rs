// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Derived elastic, acoustic and Debye quantities from the Voigt tensor
//! (design §18.2, route derived elastic quantities).
//!
//! [`derived_moduli`] and everything below it is CLOSED-FORM ALGEBRA on a `C`
//! it is handed — no SCF, no response solve, no finite difference. The
//! report entry point [`elastic_moduli_report`] has to PRODUCE that `C`
//! first, and which route it took is a fact about the numbers, not an
//! implementation detail:
//!
//! **The route is selected and NAMED, exactly as
//! [`crate::elastic::christoffel::christoffel_report`] does it.** The default
//! is the ANALYTIC `2n+1` second derivative
//! `C_IJ = (1/V) ∂²E/∂ε_I∂ε_J` ([`crate::elastic::analytic_elastic_constants`],
//! design §7 (strain response)); the finite-difference cross gate
//! `B_IJ = ∂σ_I/∂ε_J` ([`crate::elastic::elastic_constants`], 12 stress SCFs)
//! runs when the caller asks for it (`ElasticOptions::finite_difference`) or
//! when [`crate::elastic::analytic_route_blocker`] names a reason, and the
//! reason is printed. This matters because the two tensors are DIFFERENT
//! OBJECTS away from a stress-free reference:
//! `B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J`. On rock-salt NaCl at `a = 5.6 Å`
//! (base stress `−25.5 GPa`, i.e. not relaxed) the analytic tensor has
//! `C44 = +1.198 GPa` and the finite-difference one `B44 = −11.542 GPa` — the
//! same crystal, one of them reporting a shear instability the energy Hessian
//! does not have. Before this entry point took the FD route
//! unconditionally while `--elastic` took the analytic one, so a single
//! `--elastic --elastic-moduli` run printed a tensor and then a Born
//! stability verdict belonging to a different tensor.
//!
//! **The Born stability criteria come first and gate the rest.** A crystal
//! whose symmetrized Voigt `C` is not positive definite is mechanically
//! unstable: it lowers its energy under some strain, so "its bulk modulus"
//! and "its sound velocity" are numbers without a referent (the Reuss
//! average would even divide by a near-singular compliance and return
//! something finite and meaningless). [`ElasticModuli::moduli`] is therefore
//! an [`Option`], `None` exactly when the criteria fail — a caller cannot
//! print a modulus for an unstable cell without first stepping over a `None`.
//!
//! ## Conventions
//!
//! `C` is the Voigt matrix in the ENGINEERING shear convention of
//! [`crate::elastic`] (`C_44` is the yz-shear resistance), in Eh/bohr³.
//! Compliances are `S = C⁻¹` in the matching convention, so the standard
//! Reuss formulas apply verbatim. Moduli come out in Eh/bohr³ with GPa
//! accessors; velocities in m/s; the Debye temperature in K.
//!
//! ## Which averages exist and why all three are reported
//!
//! Voigt (uniform strain) is an upper bound, Reuss (uniform stress) a lower
//! one, and Hill their arithmetic mean. `B_R ≤ B_H ≤ B_V` is an IDENTITY, not
//! a convergence property, which makes it a free gate on the `C` → `S`
//! inversion: a transposition or a shear-convention slip breaks the ordering.
//! The gap between the bounds is itself the anisotropy, which is why
//! [`ElasticModuli::universal_anisotropy`] is built from the same ratios
//! rather than from a symmetry-specific formula.

use crate::elastic::{EH_PER_BOHR3_TO_GPA, ElasticConstants};
use crate::error::{GxtbError, Result};

/// The atomic unit of velocity, m/s (`α·c`).
pub const AU_VELOCITY_M_PER_S: f64 = 2_187_691.263_8;

/// Voigt / Reuss / Hill averages and the isotropic moduli that follow.
///
/// Present only for a mechanically stable `C` (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moduli {
    /// Bulk modulus, Voigt average (Eh/bohr³).
    pub bulk_voigt: f64,
    /// Bulk modulus, Reuss average (Eh/bohr³).
    pub bulk_reuss: f64,
    /// Bulk modulus, Hill average (Eh/bohr³).
    pub bulk_hill: f64,
    /// Shear modulus, Voigt average (Eh/bohr³).
    pub shear_voigt: f64,
    /// Shear modulus, Reuss average (Eh/bohr³).
    pub shear_reuss: f64,
    /// Shear modulus, Hill average (Eh/bohr³).
    pub shear_hill: f64,
    /// Young's modulus from the Hill averages, `9BG/(3B+G)` (Eh/bohr³).
    pub young: f64,
    /// Poisson ratio from the Hill averages, `(3B−2G)/(2(3B+G))`.
    pub poisson: f64,
}

impl Moduli {
    /// The four moduli converted to GPa, in the order
    /// `(B_Hill, G_Hill, E, ...)` — the Poisson ratio is dimensionless and is
    /// not included.
    pub fn hill_gpa(&self) -> (f64, f64, f64) {
        (
            self.bulk_hill * EH_PER_BOHR3_TO_GPA,
            self.shear_hill * EH_PER_BOHR3_TO_GPA,
            self.young * EH_PER_BOHR3_TO_GPA,
        )
    }
}

/// The Born stability verdict, the averages (when stable) and the anisotropy
/// measures.
#[derive(Debug, Clone)]
pub struct ElasticModuli {
    /// Every eigenvalue of the SYMMETRIZED Voigt matrix, ascending
    /// (Eh/bohr³). The Born criteria are exactly "all six are positive"; the
    /// symmetry-specific inequality sets found in the literature are special
    /// cases of this one statement, so this is what is computed.
    pub stability_eigenvalues: [f64; 6],
    /// `true` when every eigenvalue is positive.
    pub stable: bool,
    /// `max |C_ij − C_ji|` (Eh/bohr³) — carried through from the input so a
    /// reader can tell a genuine instability from a noisy `C`.
    pub symmetry_deviation: f64,
    /// The averages, `None` when the Born criteria fail.
    pub moduli: Option<Moduli>,
    /// Zener anisotropy `2C₄₄/(C₁₁−C₁₂)`, `None` unless `C` is cubic to
    /// [`CUBIC_TOLERANCE`] relative — the ratio is DEFINED only for cubic
    /// symmetry and is meaningless (not merely inaccurate) otherwise.
    pub zener_anisotropy: Option<f64>,
    /// Universal anisotropy index `A^U = 5 G_V/G_R + B_V/B_R − 6`, which is
    /// zero for an isotropic medium and positive otherwise, for ANY symmetry.
    /// `None` when the criteria fail.
    pub universal_anisotropy: Option<f64>,
    /// Pugh's ratio `G_H/B_H`. REPORTED as an empirical ductility indicator,
    /// never gated: it is a correlation, not a derivation.
    pub pugh_ratio: Option<f64>,
    /// Threshold crossings, verbatim, for the surfaces to re-emit.
    pub warnings: Vec<String>,
}

/// Relative tolerance for calling a Voigt tensor cubic.
pub const CUBIC_TOLERANCE: f64 = 1.0e-3;

/// Sound velocities and the Debye temperature they imply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticProperties {
    /// Mass density, amu/bohr³.
    pub density_amu_per_bohr3: f64,
    /// Number density of atoms, bohr⁻³.
    pub number_density: f64,
    /// Longitudinal velocity `√((B + 4G/3)/ρ)` from the Hill averages, m/s.
    pub longitudinal: f64,
    /// Transverse velocity `√(G/ρ)`, m/s.
    pub transverse: f64,
    /// Debye average `[⅓(2/v_t³ + 1/v_l³)]^{−1/3}`, m/s.
    pub average: f64,
    /// `Θ_D = (ħ/k_B)(6π²n)^{1/3} v_m`, K.
    pub debye_temperature: f64,
}

/// Derive the averages, the stability verdict and the anisotropy measures.
///
/// The input `C` is NOT symmetrized in place: the symmetric part is what the
/// exact energy Hessian would give, so the averages use it, while
/// `symmetry_deviation` keeps the asymmetry visible as the measurement it is.
pub fn derived_moduli(constants: &ElasticConstants) -> Result<ElasticModuli> {
    let mut warnings = Vec::new();
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            c[i][j] = 0.5 * (constants.voigt[i][j] + constants.voigt[j][i]);
            if !c[i][j].is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "the elastic tensor entry C[{i}][{j}] is not finite"
                )));
            }
        }
    }
    let symmetry_deviation = constants.symmetry_deviation();

    let stability_eigenvalues = symmetric_eigenvalues_6(&c)?;
    let stable = stability_eigenvalues.iter().all(|value| *value > 0.0);
    if !stable {
        warnings.push(format!(
            "WARNING [elastic] the Born stability criteria FAIL: the smallest eigenvalue of \
             the symmetrized Voigt tensor is {:.6e} Eh/bohr³ ({:.4} GPa). This cell lowers \
             its energy under some strain, so no average modulus is reported — the numbers \
             would have no referent",
            stability_eigenvalues[0],
            stability_eigenvalues[0] * EH_PER_BOHR3_TO_GPA
        ));
    }

    // Zener needs cubic symmetry; measure it rather than assume it.
    let zener_anisotropy = cubic_zener(&c);

    if !stable {
        return Ok(ElasticModuli {
            stability_eigenvalues,
            stable,
            symmetry_deviation,
            moduli: None,
            zener_anisotropy,
            universal_anisotropy: None,
            pugh_ratio: None,
            warnings,
        });
    }

    let s = invert_6(&c)?;

    let bulk_voigt = (c[0][0] + c[1][1] + c[2][2] + 2.0 * (c[0][1] + c[0][2] + c[1][2])) / 9.0;
    let shear_voigt = (c[0][0] + c[1][1] + c[2][2] - (c[0][1] + c[0][2] + c[1][2])
        + 3.0 * (c[3][3] + c[4][4] + c[5][5]))
        / 15.0;
    let bulk_reuss_denominator = s[0][0] + s[1][1] + s[2][2] + 2.0 * (s[0][1] + s[0][2] + s[1][2]);
    let shear_reuss_denominator = 4.0 * (s[0][0] + s[1][1] + s[2][2])
        - 4.0 * (s[0][1] + s[0][2] + s[1][2])
        + 3.0 * (s[3][3] + s[4][4] + s[5][5]);
    // Positive definiteness of `C` makes both denominators positive, so this
    // is a guard against a numerically singular inversion, not against a
    // physical case.
    if !(bulk_reuss_denominator > 0.0) || !(shear_reuss_denominator > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the compliance tensor gave a non-positive Reuss denominator: the Voigt tensor \
             passed the stability test but is numerically singular"
                .to_string(),
        ));
    }
    let bulk_reuss = 1.0 / bulk_reuss_denominator;
    let shear_reuss = 15.0 / shear_reuss_denominator;
    let bulk_hill = 0.5 * (bulk_voigt + bulk_reuss);
    let shear_hill = 0.5 * (shear_voigt + shear_reuss);
    let young = 9.0 * bulk_hill * shear_hill / (3.0 * bulk_hill + shear_hill);
    let poisson = (3.0 * bulk_hill - 2.0 * shear_hill) / (2.0 * (3.0 * bulk_hill + shear_hill));

    let universal_anisotropy = 5.0 * shear_voigt / shear_reuss + bulk_voigt / bulk_reuss - 6.0;
    if universal_anisotropy < -1.0e-9 {
        warnings.push(format!(
            "WARNING [elastic] the universal anisotropy index is {universal_anisotropy:.3e}, \
             which cannot be negative: the Voigt/Reuss bounds are inverted, so the C → S \
             inversion or the shear convention is wrong"
        ));
    }

    Ok(ElasticModuli {
        stability_eigenvalues,
        stable,
        symmetry_deviation,
        moduli: Some(Moduli {
            bulk_voigt,
            bulk_reuss,
            bulk_hill,
            shear_voigt,
            shear_reuss,
            shear_hill,
            young,
            poisson,
        }),
        zener_anisotropy,
        universal_anisotropy: Some(universal_anisotropy),
        pugh_ratio: Some(shear_hill / bulk_hill),
        warnings,
    })
}

/// Isotropic (Hill-average) sound velocities and the Debye temperature.
///
/// `density_amu_per_bohr3` and `number_density` come from the cell: the sum
/// of the atomic masses over the volume, and the atom count over the volume.
/// The Debye temperature here is the ELASTIC one — the low-frequency limit of
/// the acoustic branches — which is why design §18.2 pairs it with the
/// phonon-DOS Debye temperature as a two-route agreement rather than treating
/// either as the definition.
pub fn acoustic_properties(
    moduli: &Moduli,
    density_amu_per_bohr3: f64,
    number_density: f64,
) -> Result<AcousticProperties> {
    if !density_amu_per_bohr3.is_finite() || density_amu_per_bohr3 <= 0.0
        || !number_density.is_finite() || number_density <= 0.0
    {
        return Err(GxtbError::InvalidInput(
            "the mass and number densities must be finite and positive".into(),
        ));
    }
    let mass_scale = density_amu_per_bohr3.sqrt() * crate::anharmonic::vpt2::AMU_TO_ELECTRON_MASS.sqrt();
    let longitudinal = (moduli.bulk_hill + 4.0 * moduli.shear_hill / 3.0).sqrt() / mass_scale;
    let transverse = moduli.shear_hill.sqrt() / mass_scale;
    if !longitudinal.is_finite() || longitudinal <= 0.0
        || !transverse.is_finite() || transverse <= 0.0
    {
        return Err(GxtbError::InvalidInput(
            "the longitudinal and transverse velocities must be finite and positive".into(),
        ));
    }
    let minimum = transverse.min(longitudinal);
    let average = minimum * (3.0 / (2.0 * (minimum / transverse).powi(3)
        + (minimum / longitudinal).powi(3))).cbrt();
    // Atomic units have hbar = 1. Take cube roots before multiplying so the
    // formula also accepts a finite density near either exponent limit.
    let wave_number = (6.0 * std::f64::consts::PI.powi(2)).cbrt() * number_density.cbrt();
    let debye_temperature = (wave_number / crate::scf::KT_PER_KELVIN) * average;
    if !debye_temperature.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the Debye temperature exceeds the finite output range".into(),
        ));
    }
    Ok(AcousticProperties {
        density_amu_per_bohr3,
        number_density,
        longitudinal: longitudinal * AU_VELOCITY_M_PER_S,
        transverse: transverse * AU_VELOCITY_M_PER_S,
        average: average * AU_VELOCITY_M_PER_S,
        debye_temperature,
    })
}

/// Three phase speeds in m/s, in descending order. The quasi-longitudinal
/// branch is identified by its polarization in [`super::christoffel::christoffel_direction`].
/// The current Cauchy stress contributes to all directional calculations.
pub fn christoffel_velocities(
    constants: &ElasticConstants,
    density_amu_per_bohr3: f64,
    direction: [f64; 3],
) -> Result<[f64; 3]> {
    let resolved =
        super::christoffel::christoffel_direction(constants, density_amu_per_bohr3, direction)?;
    let mut velocities = [0.0; 3];
    for (slot, branch) in resolved.branches.iter().enumerate() {
        if branch.stiffness < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "the Christoffel tensor has a negative eigenvalue ({:.3e}) along this direction",
                branch.stiffness
            )));
        }
        velocities[slot] = branch.velocity_m_per_s.unwrap_or(0.0);
    }
    Ok(velocities)
}

/// `2C₄₄/(C₁₁−C₁₂)` when the tensor is cubic, `None` otherwise.
fn cubic_zener(c: &[[f64; 6]; 6]) -> Option<f64> {
    let scale = c
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |worst, value| worst.max(value.abs()));
    if !(scale > 0.0) {
        return None;
    }
    let tolerance = CUBIC_TOLERANCE * scale;
    let diagonal = [c[0][0], c[1][1], c[2][2]];
    let off = [c[0][1], c[0][2], c[1][2]];
    let shear = [c[3][3], c[4][4], c[5][5]];
    let equal = |values: &[f64; 3]| {
        (values[0] - values[1]).abs() <= tolerance && (values[0] - values[2]).abs() <= tolerance
    };
    if !equal(&diagonal) || !equal(&off) || !equal(&shear) {
        return None;
    }
    // Every off-diagonal entry with a shear index vanishes in cubic axes.
    for j in 3..6 {
        for row in c.iter().take(j) {
            if row[j].abs() > tolerance {
                return None;
            }
        }
    }
    let denominator = diagonal[0] - off[0];
    if denominator.abs() <= tolerance {
        return None;
    }
    Some(2.0 * shear[0] / denominator)
}

/// `C⁻¹`, column by column through the crate's Gauss–Jordan solver.
fn invert_6(c: &[[f64; 6]; 6]) -> Result<[[f64; 6]; 6]> {
    let mut out = [[0.0f64; 6]; 6];
    for column in 0..6 {
        let matrix: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
        let mut rhs = vec![0.0f64; 6];
        rhs[column] = 1.0;
        let solution = crate::accel::solve_dense_linear_system(matrix, rhs).ok_or_else(|| {
            GxtbError::InvalidInput(
                "the Voigt elastic tensor is singular: no compliance tensor exists".to_string(),
            )
        })?;
        for (row, value) in solution.into_iter().enumerate() {
            out[row][column] = value;
        }
    }
    Ok(out)
}

/// Ascending eigenvalues of a symmetric 6×6.
fn symmetric_eigenvalues_6(c: &[[f64; 6]; 6]) -> Result<[f64; 6]> {
    let mut m = crate::matrix::Matrix::zeros(6, 6);
    let mut identity = crate::matrix::Matrix::zeros(6, 6);
    for i in 0..6 {
        identity[(i, i)] = 1.0;
        for j in 0..6 {
            m[(i, j)] = c[i][j];
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&m, &identity)?;
    let mut values: Vec<f64> = eigen.values.to_vec();
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite eigenvalues"));
    let mut out = [0.0f64; 6];
    out.copy_from_slice(&values[..6]);
    Ok(out)
}

/// The mass and number densities of a periodic cell.
///
/// Returns `(amu/bohr³, atoms/bohr³)`. Refuses a molecule: a density needs a
/// volume, and "the volume of a molecule" is a convention, not a quantity.
pub fn cell_densities(molecule: &crate::Molecule) -> Result<(f64, f64)> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "sound velocities and the Debye temperature need a periodic cell (a density needs \
             a volume)"
                .to_string(),
        )
    })?;
    let volume = cell.volume();
    if !(volume > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the cell volume is not positive".to_string(),
        ));
    }
    let mut mass = 0.0;
    for atom in molecule.atoms() {
        mass += crate::hessian::atomic_mass(atom.atomic_number)?;
    }
    Ok((mass / volume, molecule.len() as f64 / volume))
}

/// Everything a surface needs for the derived elastic report.
///
/// The narration lives here rather than in `cli.rs` so that the CLI, Python
/// and ASE receive the SAME diagnostics (design §11c): a threshold that only
/// the CLI applies is a threshold the other two surfaces silently lack.
#[derive(Debug, Clone)]
pub struct ElasticModuliReport {
    /// Whether the electronic and response solves behind the tensor converged.
    pub converged: bool,
    /// Numerical provenance of the source tensor.
    pub provenance: crate::response::perturbation::Provenance,
    /// The Voigt tensor the averages were built from.
    pub constants: ElasticConstants,
    /// Stability verdict, averages and anisotropy.
    pub derived: ElasticModuli,
    /// Velocities and the Debye temperature — `None` when the cell is
    /// unstable (no moduli to build them from).
    pub acoustic: Option<AcousticProperties>,
    /// Which tensor the averages were built from, in words — the analytic
    /// `2n+1` second derivative or the finite-difference stress cross gate
    /// with the reason it was taken. Never omitted: the two are different
    /// objects at a stressed reference (module docs).
    pub route: String,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Compute `C`, then everything that follows from it.
///
/// One entry point for all three surfaces. The ROUTE is selected here and
/// named in [`ElasticModuliReport::route`] and in the printed report: the
/// analytic `2n+1` second derivative by default, the finite-difference stress
/// cross gate when `options.finite_difference` asks for it or when
/// [`crate::elastic::analytic_route_blocker`] names a blocker. The
/// clamped/relaxed-ion choice and the strain step are `options`', unchanged.
pub fn elastic_moduli_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &crate::elastic::ElasticOptions,
) -> Result<ElasticModuliReport> {
    let blocker = if options.finite_difference {
        Some("the finite-difference cross gate was requested".to_string())
    } else {
        crate::elastic::analytic_route_blocker(molecule, scf_options)
    };
    let evaluated = crate::elastic::evaluate_elastic_tensor(
        calculator,
        molecule,
        scf_options,
        options,
        blocker.is_some(),
    )?;
    let route = match &blocker {
        None => {
            "the analytic 2n+1 second derivative C_IJ = (1/V) d^2E/deps_I deps_J (strain response)"
                .to_string()
        }
        Some(reason) => format!(
            "central differences of the analytic stress, B_IJ = dsigma_I/deps_J at step {:.2e} ({reason}). B and C differ by the base stress",
            options.strain_step
        ),
    };
    let constants = evaluated.constants;
    let derived = derived_moduli(&constants)?;
    let mut log = crate::features::ReportLog::new();
    log.say(format!(
        "  elastic tensor convergence: {}; provenance: {:?}",
        evaluated.converged, evaluated.provenance
    ));
    for warning in evaluated.warnings {
        log.warn(warning);
    }
    if !evaluated.converged {
        log.warn("WARNING [elastic] the strain response did not converge; the derived moduli and acoustic quantities are provisional.");
    }
    log.say(String::new());
    // The analytic route reports `strain_step = 0.0` because it has none; a
    // printed "strain step 0.00e0" reads like a bug, so the clause is omitted
    // instead of being filled with a number that does not exist.
    log.say(format!(
        "Derived elastic properties ({}-ion{})",
        if constants.relaxed_ions {
            "relaxed"
        } else {
            "clamped"
        },
        if constants.strain_step > 0.0 {
            format!(", strain step {:.2e}", constants.strain_step)
        } else {
            String::new()
        }
    ));
    log.say(format!("  source: {route}"));
    // `Γ = C:n̂n̂` and the Born criteria are statements about an UNSTRESSED
    // reference; at a stressed one the Birch initial-stress terms enter at
    // first order. Say it beside the verdict rather than leaving the reader
    // to notice the pressure four screens up.
    let base_stress_max = constants
        .base_stress
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let stiffness_max = constants
        .voigt
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    if stiffness_max > 0.0
        && !(base_stress_max / stiffness_max
            <= crate::elastic::christoffel::BASE_STRESS_WARN_FRACTION)
    {
        log.warn(format!(
            "WARNING [elastic] the reference carries a base stress of {:.3e} Eh/bohr^3 \
             ({:.3} GPa), {:.2e} of max |C|. The Born criteria are the positive definiteness \
             of the energy Hessian at an UNSTRESSED reference; relax the cell (--cell-opt) \
             before reading this verdict as a material property",
            base_stress_max,
            base_stress_max * EH_PER_BOHR3_TO_GPA,
            base_stress_max / stiffness_max
        ));
    }
    log.say(format!(
        "  Born stability eigenvalues (GPa): {}",
        derived
            .stability_eigenvalues
            .iter()
            .map(|value| format!("{:.3}", value * EH_PER_BOHR3_TO_GPA))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    // The tensor's own interchange asymmetry is the floor below which a
    // "negative" eigenvalue is noise rather than an instability, and saying
    // so is the difference between a diagnosis and a scare. On the FD route
    // it is the stencil's noise floor (~1e-13 Eh/bohr^3); on the analytic
    // 2n+1 route the assembly is symmetric by construction and it drops to
    // round-off (~1e-19), which is exactly why it is MEASURED and not assumed.
    log.say(format!(
        "  C interchange asymmetry max |C_IJ - C_JI|: {:.3e} Eh/bohr^3 ({:.4} GPa) - the \
         noise floor of the route above, never symmetrized away",
        constants.symmetry_deviation(),
        constants.symmetry_deviation() * EH_PER_BOHR3_TO_GPA
    ));
    for line in &derived.warnings {
        log.warn(line.clone());
    }

    let acoustic = match derived.moduli {
        None => {
            log.say(
                "  moduli WITHHELD: an unstable cell has no bulk or shear modulus to average"
                    .to_string(),
            );
            None
        }
        Some(moduli) => {
            let (bulk, shear, young) = moduli.hill_gpa();
            log.say(format!(
                "  B (Voigt/Reuss/Hill): {:.3} / {:.3} / {:.3} GPa",
                moduli.bulk_voigt * EH_PER_BOHR3_TO_GPA,
                moduli.bulk_reuss * EH_PER_BOHR3_TO_GPA,
                bulk
            ));
            log.say(format!(
                "  G (Voigt/Reuss/Hill): {:.3} / {:.3} / {:.3} GPa",
                moduli.shear_voigt * EH_PER_BOHR3_TO_GPA,
                moduli.shear_reuss * EH_PER_BOHR3_TO_GPA,
                shear
            ));
            log.say(format!(
                "  E (Hill): {young:.3} GPa   Poisson ratio: {:.4}   Pugh G/B: {:.4}",
                moduli.poisson,
                derived.pugh_ratio.unwrap_or(f64::NAN)
            ));
            match derived.zener_anisotropy {
                Some(zener) => log.say(format!(
                    "  anisotropy: Zener {zener:.4} (cubic), universal A^U {:.4}",
                    derived.universal_anisotropy.unwrap_or(f64::NAN)
                )),
                None => log.say(format!(
                    "  anisotropy: universal A^U {:.4} (the Zener ratio is defined only for \
                     cubic symmetry and this tensor is not cubic)",
                    derived.universal_anisotropy.unwrap_or(f64::NAN)
                )),
            }
            match cell_densities(molecule) {
                Ok((density, number_density)) => {
                    let acoustic = acoustic_properties(&moduli, density, number_density)?;
                    log.say(format!(
                        "  sound velocities (Hill isotropic): v_l {:.1}, v_t {:.1}, v_m {:.1} m/s",
                        acoustic.longitudinal, acoustic.transverse, acoustic.average
                    ));
                    log.say(format!(
                        "  elastic Debye temperature: {:.1} K (the acoustic-slope limit; \
                         NOT the phonon-DOS moment)",
                        acoustic.debye_temperature
                    ));
                    Some(acoustic)
                }
                Err(error) => {
                    log.warn(format!("WARNING [elastic] no sound velocities: {error}"));
                    None
                }
            }
        }
    };

    let (messages, warnings) = log.into_parts();
    Ok(ElasticModuliReport {
        converged: evaluated.converged,
        provenance: evaluated.provenance,
        constants,
        derived,
        acoustic,
        route,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An isotropic medium built from `(B, G)` by construction, so every
    /// average must return exactly what went in — the Voigt and Reuss routes
    /// are algebraically different expressions that have to agree here.
    fn isotropic(bulk: f64, shear: f64) -> ElasticConstants {
        let lambda = bulk - 2.0 * shear / 3.0;
        let mut voigt = [[0.0f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                voigt[i][j] = lambda;
            }
            voigt[i][i] = lambda + 2.0 * shear;
            voigt[i + 3][i + 3] = shear;
        }
        ElasticConstants {
            voigt,
            bulk_modulus: bulk,
            base_stress: [[0.0; 3]; 3],
            relaxed_ions: false,
            strain_step: 1.0e-3,
        }
    }

    #[test]
    fn isotropic_debye_temperature_distinguishes_nonfinite_and_large_finite_densities() {
        let constants = isotropic(2.0e-3, 1.0e-3);
        let moduli = derived_moduli(&constants).unwrap().moduli.unwrap();
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(acoustic_properties(&moduli, 1.0, invalid), Err(GxtbError::InvalidInput(_))));
            assert!(matches!(acoustic_properties(&moduli, invalid, 1.0), Err(GxtbError::InvalidInput(_))));
        }
        let base = acoustic_properties(&moduli, 1.0, 1.0).unwrap();
        let mut error = 0.0_f64;
        for density in [f64::from_bits(1), 0.125, 8.0, f64::MAX] {
            let expected = base.debye_temperature * density.cbrt();
            let actual = acoustic_properties(&moduli, 1.0, density).unwrap();
            assert!(actual.debye_temperature.is_finite());
            error = error.max((actual.debye_temperature / expected - 1.0).abs());
        }
        let massive = acoustic_properties(&moduli, f64::MAX, 1.0).unwrap();
        assert!(massive.transverse > 0.0 && massive.debye_temperature > 0.0);
        error = error.max((massive.debye_temperature * f64::MAX.sqrt() / base.debye_temperature - 1.0).abs());
        assert!(error < 4.0e-15);
        eprintln!("Isotropic Debye extreme-density scaling error {error:.3e}");
    }

    #[test]
    fn the_isotropic_medium_returns_its_own_moduli() {
        let constants = isotropic(2.0e-3, 1.0e-3);
        let derived = derived_moduli(&constants).expect("moduli");
        assert!(derived.stable);
        let moduli = derived.moduli.expect("stable, so present");
        // Voigt and Reuss are different algebra; for an isotropic medium they
        // are the same number, which is what makes this a gate on both.
        assert!((moduli.bulk_voigt - 2.0e-3).abs() < 1.0e-15, "{moduli:?}");
        assert!((moduli.bulk_reuss - 2.0e-3).abs() < 1.0e-15, "{moduli:?}");
        assert!((moduli.shear_voigt - 1.0e-3).abs() < 1.0e-15, "{moduli:?}");
        assert!((moduli.shear_reuss - 1.0e-3).abs() < 1.0e-15, "{moduli:?}");
        // E = 9BG/(3B+G), ν = (3B−2G)/(2(3B+G)) — asserted against the closed
        // form rather than recomputed by the same expression.
        let expected_young = 9.0 * 2.0e-3 * 1.0e-3 / (3.0 * 2.0e-3 + 1.0e-3);
        assert!((moduli.young - expected_young).abs() < 1.0e-16);
        let expected_poisson = (3.0 * 2.0e-3 - 2.0e-3) / (2.0 * (3.0 * 2.0e-3 + 1.0e-3));
        assert!((moduli.poisson - expected_poisson).abs() < 1.0e-15);
        // Isotropic ⇒ the universal anisotropy index is exactly zero.
        assert!(
            derived.universal_anisotropy.expect("stable").abs() < 1.0e-12,
            "{derived:?}"
        );
        // And the Zener ratio is 1 (the isotropic tensor IS cubic).
        let zener = derived.zener_anisotropy.expect("cubic by construction");
        assert!((zener - 1.0).abs() < 1.0e-12, "Zener {zener}");
    }

    /// `B_R ≤ B_H ≤ B_V` and `G_R ≤ G_H ≤ G_V` are identities. On a genuinely
    /// anisotropic tensor the inequalities are STRICT, so the test also
    /// asserts a non-zero gap: a `C ← S` transposition would keep the ordering
    /// by accident on an isotropic fixture.
    #[test]
    fn the_voigt_reuss_bounds_bracket_the_hill_average() {
        let mut constants = isotropic(2.0e-3, 1.0e-3);
        // Break cubic symmetry AND isotropy: stiffen one axis, soften a shear.
        constants.voigt[0][0] *= 1.6;
        constants.voigt[3][3] *= 0.55;
        let derived = derived_moduli(&constants).expect("moduli");
        let moduli = derived.moduli.expect("still stable");
        assert!(
            moduli.bulk_reuss <= moduli.bulk_hill && moduli.bulk_hill <= moduli.bulk_voigt,
            "bulk bounds violated: {moduli:?}"
        );
        assert!(
            moduli.shear_reuss <= moduli.shear_hill && moduli.shear_hill <= moduli.shear_voigt,
            "shear bounds violated: {moduli:?}"
        );
        let gap = (moduli.shear_voigt - moduli.shear_reuss) / moduli.shear_hill;
        assert!(
            gap > 1.0e-2,
            "the fixture is not anisotropic enough for the bound to mean anything: gap {gap:.3e}"
        );
        assert!(
            derived.universal_anisotropy.expect("stable") > 1.0e-3,
            "an anisotropic tensor must have a positive anisotropy index"
        );
        assert!(
            derived.zener_anisotropy.is_none(),
            "this tensor is not cubic, so the Zener ratio must be refused"
        );
    }

    #[test]
    fn every_forbidden_cubic_coupling_suppresses_the_zener_ratio() {
        let mut crystal = isotropic(5.0 / 3.0, 1.0);
        for j in 3..6 {
            crystal.voigt[j][j] = 2.0;
        }
        assert_eq!(
            derived_moduli(&crystal).unwrap().zener_anisotropy,
            Some(2.0)
        );
        for j in 3..6 {
            for i in 0..j {
                for sign in [-1.0, 1.0] {
                    let mut perturbed = crystal.clone();
                    perturbed.voigt[i][j] = sign * 0.25;
                    perturbed.voigt[j][i] = sign * 0.25;
                    let result = derived_moduli(&perturbed).unwrap();
                    assert!(result.stable);
                    assert_eq!(result.zener_anisotropy, None, "C[{i},{j}]");
                }
            }
        }
    }

    /// A tensor that fails the Born criteria reports the failure and REFUSES
    /// the moduli. Without the gate the Reuss average would still return a
    /// finite, entirely meaningless number.
    #[test]
    fn an_unstable_tensor_refuses_to_produce_moduli() {
        let mut constants = isotropic(2.0e-3, 1.0e-3);
        constants.voigt[3][3] = -5.0e-4; // a shear instability
        let derived = derived_moduli(&constants).expect("verdict");
        assert!(!derived.stable);
        assert!(derived.moduli.is_none(), "moduli must be withheld");
        assert!(derived.stability_eigenvalues[0] < 0.0);
        assert!(
            derived
                .warnings
                .iter()
                .any(|line| line.contains("Born stability criteria FAIL")),
            "{:?}",
            derived.warnings
        );
    }

    /// The isotropic Christoffel velocities must reproduce the closed forms
    /// `√((B+4G/3)/ρ)` and `√(G/ρ)`, in every direction (that is what
    /// isotropy MEANS), and the two transverse branches must be degenerate.
    #[test]
    fn christoffel_reproduces_the_isotropic_velocities_in_every_direction() {
        let constants = isotropic(2.0e-3, 1.0e-3);
        let derived = derived_moduli(&constants).expect("moduli");
        let moduli = derived.moduli.expect("stable");
        let density = 0.05; // amu/bohr³
        let acoustic = acoustic_properties(&moduli, density, 0.01).expect("acoustic");
        for direction in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ] {
            let v = christoffel_velocities(&constants, density, direction).expect("velocities");
            assert!(
                (v[0] - acoustic.longitudinal).abs() < 1.0e-6 * acoustic.longitudinal,
                "direction {direction:?}: quasi-longitudinal {} vs {}",
                v[0],
                acoustic.longitudinal
            );
            for branch in [v[1], v[2]] {
                assert!(
                    (branch - acoustic.transverse).abs() < 1.0e-6 * acoustic.transverse,
                    "direction {direction:?}: transverse {branch} vs {}",
                    acoustic.transverse
                );
            }
        }
        // The Debye average sits between the two, strictly.
        assert!(acoustic.transverse < acoustic.average);
        assert!(acoustic.average < acoustic.longitudinal);
        assert!(acoustic.debye_temperature > 0.0);
    }

    /// The Debye temperature scales the way the closed form says: `Θ_D ∝
    /// v_m ∝ 1/√ρ` and `∝ n^{1/3}`. Two independent scalings, so a wrong
    /// unit constant cannot satisfy both.
    #[test]
    fn the_debye_temperature_follows_its_closed_form_scalings() {
        let constants = isotropic(2.0e-3, 1.0e-3);
        let moduli = derived_moduli(&constants)
            .expect("moduli")
            .moduli
            .expect("stable");
        let base = acoustic_properties(&moduli, 0.05, 0.01).expect("acoustic");
        let denser = acoustic_properties(&moduli, 0.20, 0.01).expect("acoustic");
        assert!(
            (denser.debye_temperature * 2.0 - base.debye_temperature).abs()
                < 1.0e-9 * base.debye_temperature,
            "quadrupling the mass density must halve Θ_D: {} vs {}",
            denser.debye_temperature,
            base.debye_temperature
        );
        let packed = acoustic_properties(&moduli, 0.05, 0.08).expect("acoustic");
        assert!(
            (packed.debye_temperature - 2.0 * base.debye_temperature).abs()
                < 1.0e-9 * base.debye_temperature,
            "eight times the number density must double Θ_D: {} vs {}",
            packed.debye_temperature,
            base.debye_temperature
        );
    }
}
