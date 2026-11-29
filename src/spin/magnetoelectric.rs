// This file is part of gxtb-rs.
//! The linear MAGNETOELECTRIC response (the magnetoelectric response): the electric-dipole
//! moment a magnetic field induces — equivalently the magnetic moment an
//! electric field induces — on a collinear open-shell reference, to first
//! order in the spin–orbit coupling.
//!
//! # The object
//!
//! ```text
//!   α^{ME}_{ab,k} = ∂μ_a/∂B_b |_{spin along k} = −E^{(F_a, B_b, λ_k)},
//! ```
//!
//! the MIXED third derivative of the energy in an electric field `F_a`, a
//! magnetic field `B_b` and the spin–orbit strength `λ_k` (`H_SO` with the
//! spin quantized along `k`, exactly as the `g`-tensor's `λ_k`). A real
//! collinear reference has no `E^{(F,B)}` at all — one electric and one
//! magnetic leg pair a real symmetric with an imaginary antisymmetric density
//! and their trace vanishes (time reversal) — so the linear magnetoelectric
//! effect of a molecule first appears at first order in `ζ`, and this tensor
//! is EXACTLY linear in `ζ`.
//!
//! # Why it is one contraction (2n+1 on the mixed pair)
//!
//! With the pair on `(B_b, F_a)` and the Hellmann–Feynman index on `λ_k`,
//! every frozen term of the `2n+1` third derivative vanishes: `H_SO` carries
//! no London phase (it is ON-SITE, and the pair phase `θ_μν` of two AOs on one
//! centre is zero) and no field dependence, and the overlap carries no `λ`.
//! What survives is the operator against the SOLVED mixed second-order
//! density,
//!
//! ```text
//!   E^{(F_a, B_b, λ_k)} = Σ_σ Tr[ (∂H_SO/∂λ)_σσ,k · P^{(B_bF_a)}_σ ]
//!                       = −Tr(Λ^k A^{(B_bF_a),α}) + Tr(Λ^k A^{(B_bF_a),β}),
//! ```
//!
//! with `(∂H_SO/∂λ)_αα,k = iΛ^k`, `(∂H_SO/∂λ)_ββ,k = −iΛ^k`
//! (`spin::g_tensor::spin_orbit_lambda`) and `P^{(BF)}_σ = iA^{(BF),σ}` the
//! per-channel mixed magnetic × electric second-order density of the
//! open-shell Cotton–Mouton assembly (`magnetic::cotton_mouton_uhf`, stage
//! Open-shell Cotton-Mouton, theory §33.5) — the same objects, the same solves, one more trace.
//! The `g`-tensor is the SAME contraction with the FIRST-order magnetic
//! density in place of the mixed pair, which is what makes the two share one
//! oracle family: the finite-electric-field derivative of the `g`-tensor's
//! contraction `E^{(B_b, λ_k)}(F)` must reproduce `E^{(F_a, B_b, λ_k)}`.
//!
//! # What is and is not included
//!
//! * INCLUDED: the coupled orbital response to `B` (the full London
//!   response, metric included) and to `F`, and their coupled mixed second
//!   order, contracted with the on-site `ζ L·S` — the electronic
//!   magnetoelectric response of the fixed nuclear frame.
//! * OMITTED, and said on every surface: everything the `g`-tensor omits (the
//!   relativistic mass and diamagnetic gauge corrections, every second-order
//!   spin–orbit term), and any nuclear / vibrational contribution.
//! * `ζ` is a REQUIRED input with no default, exactly as for `--spin-orbit`.
//!
//! # Gates
//!
//! A closed shell is refused (no spin, so no first-order-in-`ζ` response);
//! a centrosymmetric radical (O₂ `³Σ_g⁻`) gives a structural zero (`F` is
//! odd under inversion); the tensor is EXACTLY linear in `ζ` and covariant
//! under a rigid rotation on all three indices; and the ORACLE — the
//! Richardson-arbitrated central electric-field difference of the
//! `g`-tensor's contraction on the finite-field UHF state — reproduces the
//! analytic contraction (`tests/spin_orbit_magnetoelectric.rs`, and the oracle
//! in this module).

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::compensated_sum;
use crate::magnetic::cotton_mouton_uhf::mixed_magnetic_field_pairs_unrestricted;
use crate::magnetic::giao::MagneticModel;
use crate::matrix::Matrix;
use crate::response::solver_config::ResponseSolverConfig;

use super::g_tensor::spin_orbit_lambda;
use super::spin_orbit::ZetaModel;
use super::spin_orbit_scf::{SpinOrbitOperator, spin_orbit_operator};

/// The linear magnetoelectric response of a collinear open-shell reference.
#[derive(Clone, Debug)]
pub struct Magnetoelectric {
    /// `α^{ME}_{ab,k} = −E^{(F_a, B_b, λ_k)}` in atomic units, indexed
    /// `[F axis a][B axis b][spin axis k]`; EXACTLY linear in `ζ`.
    pub tensor: [[[f64; 3]; 3]; 3],
    /// The `k = z` slice — the reference's own quantization axis — as a
    /// `3 × 3` `[a][b]`.
    pub along_spin_axis: [[f64; 3]; 3],
    /// `max |α^{ME}|` over every component.
    pub scale: f64,
    /// `S = (N_α − N_β)/2`.
    pub spin: f64,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    /// The operator, with `ζ`'s provenance and limitation.
    pub operator: SpinOrbitOperator,
    /// Which London Hamiltonian the `B` leg was solved on.
    pub magnetic_model: MagneticModel,
    /// The mixed pairs' multiplier form gap (theory §33.3.5), worst over the
    /// pairs and channels — MEASURED on the objects this tensor contracts.
    pub multiplier_form_gap: f64,
    /// The mixed pairs' energy-weighted closed-form gap, worst.
    pub energy_weighted_gap: f64,
    /// Every response solve converged.
    pub converged: bool,
    /// Model statements and solver lines, verbatim.
    pub warnings: Vec<String>,
}

/// `Tr(X Y) = Σ_ij X_ij Y_ji`.
#[cfg(test)]
fn trace_of_product(x: &Matrix, y: &Matrix) -> Result<f64> {
    x.trace_product(&y.transpose())
}

/// Recombine the two spin channels as an AO contrast before contraction.
fn contract_spin_contrast(
    lambda: &[Matrix; 3],
    alpha: &[[Matrix; 3]; 3],
    beta: &[[Matrix; 3]; 3],
) -> Result<[[[f64; 3]; 3]; 3]> {
    let mut tensor = [[[0.0; 3]; 3]; 3];
    for (a, electric_row) in tensor.iter_mut().enumerate() {
        for (b, mixed) in electric_row.iter_mut().enumerate() {
            let (alpha, beta) = (&alpha[b][a], &beta[b][a]);
            for (value, op) in mixed.iter_mut().zip(lambda) {
                let shape = (op.ncols(), op.nrows());
                for matrix in [alpha, beta] {
                    if (matrix.nrows(), matrix.ncols()) != shape {
                        return Err(GxtbError::DimensionMismatch {
                            context: "magnetoelectric mixed spin density".into(),
                            expected: format!("{}x{}", shape.0, shape.1),
                            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                        });
                    }
                }
                // alpha^ME = -E_(F,B,lambda) = Tr(Lambda (A^alpha - A^beta)).
                *value = compensated_sum((0..op.nrows()).flat_map(|i| {
                    (0..op.ncols()).map(move |j| op[(i, j)] * (alpha[(j, i)] - beta[(j, i)]))
                }));
            }
        }
    }
    Ok(tensor)
}

/// The linear magnetoelectric response (the magnetoelectric response, module docs).
///
/// # Errors
/// A closed-shell (restricted) reference or an unrestricted reference with
/// `N_α = N_β` (no spin, so the first-order-in-`ζ` response is a structural
/// zero with no axis), a k-point stack, a Fermi-smeared reference, a `ζ`
/// source that does not cover every `l ≥ 1` shell, and everything the
/// open-shell mixed pairs refuse.
pub fn magnetoelectric_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    magnetic_model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<Magnetoelectric> {
    if generated.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the magnetoelectric response on a k-point stack (the per-spin mixed \
                      magnetic x electric pair and the on-site spin-orbit operator are Gamma / \
                      molecular objects here)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    let (n_alpha, n_beta) = match (
        generated.electronic_state.alpha_electron_count,
        generated.electronic_state.beta_electron_count,
    ) {
        (Some(a), Some(b)) if generated.unrestricted_scf.is_some() => (a, b),
        _ => {
            return Err(GxtbError::InvalidInput(
                "the magnetoelectric response needs a SPIN-POLARIZED reference (a collinear \
                 open shell): on a closed-shell singlet the electric x magnetic cross term is \
                 a structural zero by time reversal, and its first-order-in-zeta correction \
                 has no spin to act on. Converge the state with a spin multiplicity above 1 \
                 (--uhf N) and ask again"
                    .to_string(),
            ));
        }
    };
    if n_alpha == n_beta {
        return Err(GxtbError::InvalidInput(
            "the magnetoelectric response needs a net spin: this unrestricted reference has \
             N_alpha = N_beta, so the first-order-in-zeta cross term is a structural zero"
                .to_string(),
        ));
    }
    let spin = (n_alpha as f64 - n_beta as f64) / 2.0;
    let operator = spin_orbit_operator(&generated.scc_potential, zeta)?;
    let lambda = spin_orbit_lambda(&operator)?;
    let report =
        mixed_magnetic_field_pairs_unrestricted(generated, options, magnetic_model, config)?;
    let tensor = contract_spin_contrast(
        &lambda, &report.channels[0].density, &report.channels[1].density,
    )?;
    let scale = tensor.iter().flatten().flatten().fold(0.0_f64, |s, v| s.max(v.abs()));
    let along_spin_axis: [[f64; 3]; 3] =
        std::array::from_fn(|a| std::array::from_fn(|b| tensor[a][b][2]));
    let mut warnings = vec![
        format!(
            "MODEL [magnetoelectric] alpha^ME_ab,k = -E^(F_a, B_b, lambda_k), the linear \
             magnetoelectric response of the collinear open-shell reference to first order in \
             the spin-orbit coupling (2n+1: the per-spin MIXED magnetic x electric \
             second-order density of the open-shell Cotton-Mouton assembly, open-shell Cotton-Mouton, \
             contracted with Im(zeta L_k/2) of H_SO), S = {spin}. INCLUDED: the coupled \
             orbital response to B and F and their mixed second order, with the on-site \
             zeta L.S to first order. OMITTED: the relativistic mass and diamagnetic gauge \
             corrections, every second-order spin-orbit term, and every nuclear / vibrational \
             contribution. zeta provenance: {}. {} [experimental]",
            operator.parameters.provenance(),
            operator.parameters.limitation()
        ),
        format!(
            "MODEL [magnetoelectric] B leg: {}",
            magnetic_model.declaration()
        ),
    ];
    for line in &report.warnings {
        if !warnings.contains(line) {
            warnings.push(line.clone());
        }
    }
    if !report.converged {
        warnings.push(
            "WARNING [magnetoelectric] a response solve behind the mixed pairs did not \
             converge; the tensor is reported with converged = false"
                .to_string(),
        );
    }
    Ok(Magnetoelectric {
        tensor,
        along_spin_axis,
        scale,
        spin,
        alpha_electrons: n_alpha,
        beta_electrons: n_beta,
        operator,
        magnetic_model,
        multiplier_form_gap: report.multiplier_form_gap,
        energy_weighted_gap: report.energy_weighted_gap,
        converged: report.converged,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    //! The ORACLE: `E^{(F_a, B_b, λ_k)} = ∂E^{(B_b, λ_k)}/∂F_a` — the
    //! `g`-tensor's contraction of the per-spin first-order London densities
    //! with `Λ^k` on the UHF state converged at a finite ELECTRIC field,
    //! differenced in `F` with Richardson arbitration — against the analytic
    //! contraction of the mixed pair. A difference of two ANALYTIC objects,
    //! not of energies: it tests the one thing the mixed pair adds.
    use std::collections::BTreeMap;

    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::susceptibility::unrestricted_magnetic_first_order;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn table() -> ZetaModel {
        let mut values = BTreeMap::new();
        for l in 1..=3usize {
            values.insert((8, l), 2.0e-3);
            values.insert((1, l), 0.0);
        }
        ZetaModel::Supplied {
            values,
            provenance: "magnetoelectric oracle: a hand-entered worked example, not a fitted \
                         table"
                .to_string(),
        }
    }

    /// The water CATION (`²B₁`, C2v): polar, so the `z`-components survive.
    fn water_cation_at(field: Option<[f64; 3]>) -> (GeneratedScfState, GeneratedScfOptions) {
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let molecule =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("H2O+");
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.electric_field = field;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("UHF");
        (state, options)
    }

    /// `E^{(B_b, λ_k)}` at a finite electric field: the `g`-tensor's
    /// contraction on the state converged there.
    fn mixed_second_derivative_at_field(
        field: [f64; 3],
        lambda: &[Matrix; 3],
        b: usize,
        k: usize,
    ) -> f64 {
        let (state, options) = water_cation_at(Some(field));
        let response = unrestricted_magnetic_first_order(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            &ResponseSolverConfig::default(),
        )
        .expect("per-spin first-order magnetic densities at a finite electric field");
        assert!(response.converged);
        -trace_of_product(&lambda[k], &response.alpha[b]).expect("trace")
            + trace_of_product(&lambda[k], &response.beta[b]).expect("trace")
    }

    /// GATE the magnetoelectric response (oracle): on the water cation, the largest component of
    /// `α^{ME}` against the Richardson-arbitrated electric-field derivative
    /// of the `g`-tensor's contraction.
    #[test]
    fn magnetoelectric_spin_contrast_preserves_small_signals_over_a_common_background() {
        let axial = |[x,y,z]: [f64; 3]| Matrix::from_vec(3,3,vec![0.0,-z,y,z,0.0,-x,-y,x,0.0]).unwrap();
        let vectors = [[0.0625,0.125,-0.0625],[-0.125,0.03125,0.0625],[0.03125,-0.0625,0.125]];
        let lambda = vectors.map(axial);
        let common = [[1.0,2.0,-1.0],[0.5,-0.25,0.75],[-0.5,1.5,2.0]];
        let contrast = |b: usize, a: usize| [1.0+a as f64,2.0+b as f64,1.0+a as f64-b as f64];
        let mut worst = 0.0_f64;
        let mut worst_legacy = 0.0_f64;
        for background in [0.0,2.0_f64.powi(35),2.0_f64.powi(40)] {
            for delta in [0.0,2.0_f64.powi(-10)] {
                let densities = |sign: f64| std::array::from_fn(|b| std::array::from_fn(|a| {
                    let d=contrast(b,a);
                    let common = [1.0,-2.0,3.0].map(|v| v*background*common[b][a]);
                    axial(std::array::from_fn(|i| common[i]+sign*delta*d[i]))
                }));
                let alpha = densities(1.0);
                let beta = densities(-1.0);
                let direct = contract_spin_contrast(&lambda, &alpha, &beta).unwrap();
                let reversed = contract_spin_contrast(&lambda, &beta, &alpha).unwrap();
                for a in 0..3 {
                    for b in 0..3 {
                        for k in 0..3 {
                            let exact = -4.0*delta*vectors[k].into_iter().zip(contrast(b,a))
                                .map(|(v,d)| v*d).sum::<f64>();
                            let legacy = trace_of_product(&lambda[k], &alpha[b][a]).unwrap()
                                - trace_of_product(&lambda[k], &beta[b][a]).unwrap();
                            worst_legacy = worst_legacy.max((legacy-exact).abs());
                            worst = worst.max((direct[a][b][k]-exact).abs());
                            assert_eq!(direct[a][b][k],-reversed[a][b][k]);
                            if delta == 0.0 { assert_eq!(direct[a][b][k],0.0); }
                        }
                    }
                }
                if delta != 0.0 {
                    assert!(direct.iter().flatten().flatten().any(|&v| v!=0.0));
                }
            }
        }
        println!("AO spin-odd contraction error {worst:.3e}, separate traces {worst_legacy:.3e}");
        assert!(worst < 2.0e-12);
    }

    #[test]
    fn the_analytic_magnetoelectric_tensor_matches_the_field_derivative_of_the_soc_contraction() {
        let (mut state, options) = water_cation_at(None);
        let zeta = table();
        let me = magnetoelectric_response(
            &mut state,
            &options,
            &zeta,
            MagneticModel::LondonPhasePlusTmag,
            &ResponseSolverConfig::default(),
        )
        .expect("the magnetoelectric response");
        assert!(me.converged, "{:?}", me.warnings);
        assert!(
            me.scale > 1.0e-9,
            "vacuous: the tensor is at the floor ({:.3e})",
            me.scale
        );
        let lambda = spin_orbit_lambda(&me.operator).expect("Lambda");
        let (mut ba, mut bb, mut bk, mut best) = (0usize, 0usize, 0usize, 0.0_f64);
        for a in 0..3 {
            for b in 0..3 {
                for k in 0..3 {
                    if me.tensor[a][b][k].abs() > best {
                        best = me.tensor[a][b][k].abs();
                        ba = a;
                        bb = b;
                        bk = k;
                    }
                }
            }
        }
        let analytic = me.tensor[ba][bb][bk];
        // α^{ME}_{ab,k} = −∂E^{(B_b, λ_k)}/∂F_a.
        let slope_at = |h: f64| -> f64 {
            let mut plus = [0.0_f64; 3];
            let mut minus = [0.0_f64; 3];
            plus[ba] = h;
            minus[ba] = -h;
            -(mixed_second_derivative_at_field(plus, &lambda, bb, bk)
                - mixed_second_derivative_at_field(minus, &lambda, bb, bk))
                / (2.0 * h)
        };
        let h = 2.0e-3;
        let d1 = slope_at(h);
        let d2 = slope_at(h / 2.0);
        let d4 = slope_at(h / 4.0);
        let ratio = (d1 - d2) / (d2 - d4);
        let richardson = (4.0 * d4 - d2) / 3.0;
        println!(
            "[the magnetoelectric response oracle] alpha^ME[{ba}][{bb}][{bk}] analytic {analytic:+.10e}, D(h) {d1:+.10e}, \
             D(h/2) {d2:+.10e}, D(h/4) {d4:+.10e}, ratio {ratio:.4}, Richardson {richardson:+.10e}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the field difference of E^(B, lambda) is not in its O(h^2) regime (ratio \
             {ratio:.4}); the comparison is REJECTED rather than believed"
        );
        let gap = (analytic - richardson).abs() / analytic.abs();
        println!("[the magnetoelectric response oracle] relative gap {gap:.3e}");
        assert!(
            gap < 5.0e-4,
            "the analytic magnetoelectric tensor disagrees with the field derivative of the \
             g-tensor contraction by {gap:.3e} relative"
        );
    }
}
