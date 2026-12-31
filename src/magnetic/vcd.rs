// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic harmonic vibrational circular dichroism, common gauge origin.
//!
//! Stephens' electronic atomic axial tensor is the imaginary part of
//! `<Psi_R | Psi_B>`. For one spin channel this is
//! `sum_ia f_i (U^R_ai + <a|chi^R_i>) U^B_ai`. The ket half-overlap
//! derivative includes centre motion and all q-vSZP charge/CN chains.
//! `U^B` solves the self-consistent antisymmetric exchange response to
//! `H_B = L/(2c)`, not a derivative of a static magnetic dipole.
//! The effective-core nuclear term is `Z_val/(4c) epsilon_(alpha,beta,gamma) R_gamma`.
//!
//! The APT is the derivative of the production Mulliken/AES dipole. The AAT
//! is the orbital common-origin magnetic model, with no London/GIAO claim,
//! spin-Zeeman term or relativistic spin contribution. Absolute strengths
//! are experimental for this ground-state-parameterized, valence-only model.
//! See `docs/excited-states-and-magnetism.md` for conventions, units and references.

use super::cd_spectrum::{CdAxis, CdBroadening, ContinuousCdSpectrum, broaden_cd};
use super::giao::{MomentOrigin, SPEED_OF_LIGHT_AU, angular_momentum_matrices, levi_civita};
use super::susceptibility::{
    ImaginaryResponse, ImaginarySector, UnrestrictedImaginarySector, imaginary_sector_shell_charges,
};
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::hessian::rigid_body::{RigidBodyProjection, RigidBodyTreatment, harmonic_modes};
use crate::hessian::{HessianReport, atomic_mass};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::geometry_density::GeometryResponseCache;

/// Atomic mass unit in electron masses (CODATA); normal modes use amu.
pub const AMU_IN_ELECTRON_MASSES: f64 = 1_822.888_486_209;

#[derive(Clone, Copy, Debug, Default)]
pub struct VcdOptions {
    /// Fixed common origin in bohr. `None` chooses the reference centre of mass.
    /// Both electronic and nuclear terms use the same origin.
    pub origin: Option<[f64; 3]>,
}

/// A harmonic mode. Rigid and imaginary modes are reported but have no
/// positive-frequency fundamental transition or broadened CD stick.
#[derive(Clone, Debug)]
pub struct VcdMode {
    pub frequency_cm: f64,
    pub rigid_body: bool,
    pub displacement: Vec<[f64; 3]>,
    pub ir_intensity_km_mol: f64,
    /// Physical Gaussian atomic units `(e a0)^2`, including `1/c` and amu -> me.
    pub rotatory_strength: Option<f64>,
    /// Spectroscopic VCD convention, `10^-44 esu^2 cm^2`.
    pub rotatory_strength_cgs_1e44: Option<f64>,
    /// `<0|mu|1>` in atomic units, and the imaginary part of `<1|m|0>`.
    pub electric_transition: Option<[f64; 3]>,
    pub magnetic_transition_imag: Option<[f64; 3]>,
}

#[derive(Clone, Debug)]
pub struct VcdSpectrum {
    pub modes: Vec<VcdMode>,
    /// Rows `3*atom+axis`, columns electric or magnetic component.
    pub apt: Vec<[f64; 3]>,
    pub aat: Vec<[f64; 3]>,
    pub aat_electronic: Vec<[f64; 3]>,
    pub aat_nuclear: Vec<[f64; 3]>,
    pub origin: [f64; 3],
    pub unrestricted: bool,
    pub converged: bool,
    pub max_residual: f64,
    pub warnings: Vec<String>,
    pub hessian_antisymmetry: f64,
    pub rigid_body: RigidBodyProjection,
    pub geometry_response_solved: usize,
    pub geometry_response_reused: usize,
    pub magnetic_solve_count: usize,
}

fn preflight(molecule: &Molecule, options: &GeneratedScfOptions, vcd: &VcdOptions) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput("VCD is molecular: the common-origin dipole and angular momentum are not periodic operators".into()));
    }
    if options.electric_field.is_some()
        || options.magnetic_field.is_some()
        || options.nn_shifts.is_some()
    {
        return Err(GxtbError::InvalidInput(
            "analytic VCD requires a zero-field, non-NN reference".into(),
        ));
    }
    if vcd.origin.is_some_and(|o| o.iter().any(|x| !x.is_finite())) {
        return Err(GxtbError::InvalidInput(
            "VCD gauge origin must be finite".into(),
        ));
    }
    if options.include_first_order_onsite_charge
        && !options.include_first_order_onsite_switch_derivative
    {
        return Err(GxtbError::InvalidInput(
            "VCD requires the variational first-order onsite switch derivative".into(),
        ));
    }
    if crate::diagnostics::flag("DIAG_UHF_OFX_TOTAL") {
        return Err(GxtbError::InvalidInput(
            "VCD does not support the diagnostic total-density UHF exchange functional".into(),
        ));
    }
    Ok(())
}

/// Analytic Hessian, production APT, self-consistent electronic AAT, and
/// effective-core nuclear AAT, followed by harmonic transition strengths.
/// Restricted and collinear unrestricted integer-occupation references.
pub fn vibrational_circular_dichroism(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VcdOptions,
) -> Result<VcdSpectrum> {
    preflight(molecule, scf_options, options)?;
    let mut cache = None;
    let hessian = crate::hessian::analytic_hessian_report_caching(
        calculator,
        molecule,
        scf_options,
        &mut cache,
    )?;
    vcd_from_hessian_report(
        calculator,
        molecule,
        scf_options,
        options,
        hessian,
        cache.as_mut(),
    )
}

/// Reuse an analytic Hessian report and, when available, its nuclear response
/// cache. This is the CLI seam; a cache is authenticated against the state.
pub(crate) fn vcd_from_hessian_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VcdOptions,
    hessian: HessianReport,
    cache: Option<&mut GeometryResponseCache>,
) -> Result<VcdSpectrum> {
    preflight(molecule, scf_options, options)?;
    let mut local = scf_options.clone();
    local.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, local.clone())?;
    if !generated.scf.converged
        || !generated.scc_converged
        || generated
            .unrestricted_scf
            .as_ref()
            .is_some_and(|r| !r.converged)
    {
        return Err(GxtbError::InvalidInput(
            "VCD requires a converged SCF and SCC reference".into(),
        ));
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "vibrational circular dichroism",
    )?;
    let mut owned_cache;
    let cache = match cache {
        Some(cache) => cache,
        None => {
            owned_cache =
                GeometryResponseCache::new(molecule, &generated, &ResponseSolverConfig::default())?;
            &mut owned_cache
        }
    };
    let ndof = 3 * molecule.len();
    let coordinates: Vec<_> = (0..ndof).collect();
    let solved_before = cache.solved();
    let reused_before = cache.reused();
    let mut apt = {
        let responses =
            cache.get_or_solve(calculator, molecule, &local, &mut generated, &coordinates)?;
        crate::response::apt::analytic_apt_from_state_and_responses(
            calculator, molecule, &local, &generated, &responses,
        )?
    };
    // The cached nuclear responses belong to the conductor density. The
    // Hessian holds the post-SCF free energy, so the dipole derivative does too.
    let post_scf = crate::solvation::cpcmx_post::requested(&local);
    if post_scf {
        apt = crate::response::apt::analytic_apt(calculator, molecule, scf_options)?;
    }
    let masses: Vec<f64> = molecule
        .atoms()
        .iter()
        .map(|a| atomic_mass(a.atomic_number))
        .collect::<Result<_>>()?;
    let origin = options.origin.unwrap_or_else(|| {
        let total: f64 = masses.iter().sum();
        std::array::from_fn(|axis| {
            molecule
                .atoms()
                .iter()
                .zip(&masses)
                .map(|(a, m)| a.position[axis] * m)
                .sum::<f64>()
                / total
        })
    });
    let (driver_options, basis_cn) =
        crate::hessian::fock_geometry::qvszp_moment_response_drivers(calculator, molecule, &local)?;
    let half = super::moment_geometry::overlap_ket_geometry_derivatives(
        &generated.scc_potential,
        &driver_options,
        &basis_cn,
    )?;
    // Algebraic normalization gate on the actual production overlap derivatives.
    let full = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("VCD needs overlap derivatives".into()))?;
    let mut defect = 0.0_f64;
    for (ket, total) in half.iter().zip(full) {
        for r in 0..ket.nrows() {
            for c in 0..ket.ncols() {
                defect = defect.max((ket[(r, c)] + ket[(c, r)] - total[(r, c)]).abs());
            }
        }
    }
    if defect > 1.0e-9 {
        return Err(GxtbError::InvalidInput(format!(
            "VCD half-overlap derivative disagrees with production S_R: {defect:.3e}"
        )));
    }
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("VCD needs density".into()))?;
    let charges = if generated.unrestricted_scf.is_some() {
        let magnetic = super::field::MagneticFieldOptions {
            phase_model: super::field::LondonPhaseModel::PairMidpoint,
            model: super::giao::MagneticModel::LondonPhasePlusTmag,
            include_zero_field_reference: false,
            include_spin_zeeman: false,
            ..Default::default()
        };
        let alpha = generated
            .electronic_state
            .alpha_density
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("VCD needs the alpha density".into()))?;
        let beta = generated
            .electronic_state
            .beta_density
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("VCD needs the beta density".into()))?;
        super::field::magnetic_unrestricted_geometry_seeds(
            &generated,
            &local,
            [0.0; 3],
            &magnetic,
            &super::scf_complex::ComplexMatrix::from_real(alpha.clone()),
            &super::scf_complex::ComplexMatrix::from_real(beta.clone()),
        )?
        .variables
        .shell_charges
    } else {
        imaginary_sector_shell_charges(&generated, &local, density)?
    };
    let angular =
        angular_momentum_matrices(&generated.scc_potential, MomentOrigin::Global(origin))?;
    // L = -i M and H_B = L/(2c), so Phi = -M/(2c).
    let phi: [Matrix; 3] = std::array::from_fn(|b| angular[b].scaled(-0.5 / SPEED_OF_LIGHT_AU));
    let mut electronic = vec![[0.0; 3]; ndof];
    let mut converged = hessian.converged && cache.report().converged;
    let mut max_residual = hessian.max_cg_residual.max(cache.report().max_residual);
    let mut warnings = hessian.warnings.clone();
    warnings.extend(cache.report().warnings.iter().cloned());
    let unrestricted = generated.unrestricted_scf.is_some();
    if unrestricted {
        let uhf = unrestricted_system(&generated)?;
        let sector = UnrestrictedImaginarySector::new(
            &generated,
            &uhf,
            charges,
            ResponseSolverConfig::default(),
        )?;
        for b in 0..3 {
            let solved = sector.solve(
                [&phi[b], &phi[b]],
                None,
                &format!("VCD U^B axis {b} (alpha,beta)"),
            )?;
            for (spin, prop) in [&uhf.alpha, &uhf.beta].into_iter().enumerate() {
                record_response(
                    &solved[spin],
                    &mut converged,
                    &mut max_residual,
                    &mut warnings,
                );
                for coordinate in 0..ndof {
                    let column = cache
                        .column(coordinate)
                        .and_then(|c| c.spin.as_ref())
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "VCD needs separate nuclear alpha/beta amplitudes".into(),
                            )
                        })?;
                    let u = if spin == 0 {
                        &column.alpha_amplitude
                    } else {
                        &column.beta_amplitude
                    };
                    electronic[coordinate][b] +=
                        channel_aat(prop, u, &half[coordinate], &solved[spin].amplitude)?;
                }
            }
        }
    } else {
        let sector = ImaginarySector::new(&generated, charges, ResponseSolverConfig::default())?;
        let prop = sector.propagator();
        for b in 0..3 {
            let solved = sector.solve(&phi[b], None, &format!("VCD U^B axis {b}"))?;
            record_response(&solved, &mut converged, &mut max_residual, &mut warnings);
            for coordinate in 0..ndof {
                let column = cache
                    .column(coordinate)
                    .ok_or_else(|| GxtbError::InvalidInput("VCD nuclear column missing".into()))?;
                let recovered;
                let u = match &column.amplitude {
                    Some(u) => u,
                    None => {
                        // A density-only cache remains usable: metric density has only oo
                        // elements, so (C^T S P_R S C)_ai / f_i recovers U_R exactly.
                        let sc = generated
                            .scc_potential
                            .overlap
                            .mul(&prop.orbital_coefficients)?;
                        recovered = sc.transpose().mul(&column.density)?.mul(&sc)?.scaled(0.5);
                        &recovered
                    }
                };
                electronic[coordinate][b] =
                    channel_aat(prop, u, &half[coordinate], &solved.amplitude)?;
            }
        }
    }
    let mut valence = vec![0.0; molecule.len()];
    for (&atom, &occupation) in generated
        .shell_atoms
        .iter()
        .zip(&generated.reference_shell_populations)
    {
        valence[atom] += occupation;
    }
    let nuclear: Vec<[f64; 3]> = (0..ndof)
        .map(|coordinate| {
            let atom = coordinate / 3;
            let a = coordinate % 3;
            std::array::from_fn(|b| {
                (0..3)
                    .map(|g| {
                        levi_civita(a, b, g) * (molecule.atoms()[atom].position[g] - origin[g])
                    })
                    .sum::<f64>()
                    * valence[atom]
                    / (4.0 * SPEED_OF_LIGHT_AU)
            })
        })
        .collect();
    let total: Vec<[f64; 3]> = electronic
        .iter()
        .zip(&nuclear)
        .map(|(e, n)| std::array::from_fn(|b| e[b] + n[b]))
        .collect();
    if total.iter().chain(&apt).flatten().any(|v| !v.is_finite()) {
        return Err(GxtbError::InvalidInput("non-finite VCD APT/AAT".into()));
    }
    let harmonic = harmonic_modes(&hessian.cartesian, molecule, RigidBodyTreatment::Project)?;
    warnings.extend(harmonic.warnings.iter().cloned());
    if post_scf {
        warnings.push(crate::solvation::restoring_strength::conductor_note(
            "the axial tensor of the VCD (a wave-function overlap, no energy derivative)",
        ));
    }
    warnings.push("MODEL [vcd] analytic harmonic, valence-only orbital common-origin response; production Mulliken/AES APT; no GIAO, spin-Zeeman or relativistic spin contribution. Absolute VCD strengths are experimental; length-gauge strengths depend on origin in a finite basis. Harmonic fundamentals assume a stationary geometry.".into());
    let mut modes = Vec::with_capacity(ndof);
    for k in 0..ndof {
        let vector = &harmonic.eigenvectors[k];
        let mut a = [0.0; 3];
        let mut m = [0.0; 3];
        for coordinate in 0..ndof {
            let weight = vector[coordinate] / masses[coordinate / 3].sqrt();
            for b in 0..3 {
                a[b] += apt[coordinate][b] * weight;
                m[b] += total[coordinate][b] * weight;
            }
        }
        let freq = harmonic.frequencies_cm[k];
        let positive = !harmonic.rigid_body[k] && freq > 0.0;
        let strength =
            positive.then(|| (0..3).map(|b| a[b] * m[b]).sum::<f64>() / AMU_IN_ELECTRON_MASSES);
        let omega = freq / crate::anharmonic::vpt2::HARTREE_TO_CM;
        let electric_transition = positive
            .then(|| std::array::from_fn(|b| a[b] / (2.0 * omega * AMU_IN_ELECTRON_MASSES).sqrt()));
        let magnetic_transition_imag = positive
            .then(|| std::array::from_fn(|b| m[b] * (2.0 * omega / AMU_IN_ELECTRON_MASSES).sqrt()));
        modes.push(VcdMode {
            frequency_cm: freq,
            rigid_body: harmonic.rigid_body[k],
            displacement: vector.chunks_exact(3).map(|r| [r[0], r[1], r[2]]).collect(),
            ir_intensity_km_mol: crate::vibrational::IR_INTENSITY_KM_MOL
                * a.iter().map(|v| v * v).sum::<f64>(),
            rotatory_strength: strength,
            rotatory_strength_cgs_1e44: strength
                .map(|r| r * super::ecd::ROTATORY_AU_TO_CGS_1E40 * 1.0e4),
            electric_transition,
            magnetic_transition_imag,
        });
    }
    if !converged && warnings.iter().all(|w| !w.contains("WARNING")) {
        warnings.push(format!("WARNING [cpscf] VCD contains unconverged response solves; max residual {max_residual:.3e}"));
    }
    Ok(VcdSpectrum {
        modes,
        apt,
        aat: total,
        aat_electronic: electronic,
        aat_nuclear: nuclear,
        origin,
        unrestricted,
        converged,
        max_residual,
        warnings,
        hessian_antisymmetry: hessian.antisymmetry,
        rigid_body: harmonic.projection,
        geometry_response_solved: cache.solved() - solved_before,
        geometry_response_reused: cache.reused() - reused_before,
        magnetic_solve_count: 3,
    })
}

fn record_response(
    response: &ImaginaryResponse,
    converged: &mut bool,
    residual: &mut f64,
    warnings: &mut Vec<String>,
) {
    *converged &= response.converged;
    *residual = residual.max(response.residual);
    warnings.extend(response.warnings.iter().cloned());
}

fn channel_aat(
    prop: &OccVirtResponsePropagator,
    nuclear: &Matrix,
    ket_half: &Matrix,
    magnetic: &Matrix,
) -> Result<f64> {
    let connection = prop.fock_to_mo(ket_half)?;
    let mut total = 0.0;
    for &i in prop.occupied() {
        for &a in prop.virtuals() {
            total +=
                prop.occupations[i] * (nuclear[(a, i)] + connection[(a, i)]) * magnetic[(a, i)];
        }
    }
    Ok(total)
}

/// Continuous VCD, using positive genuine fundamentals only. No additional
/// electronic calculation; strengths are converted from 10^-44 to 10^-40.
pub fn broaden_vcd(vcd: &VcdSpectrum, options: &CdBroadening) -> Result<ContinuousCdSpectrum> {
    let sticks: Vec<_> = vcd
        .modes
        .iter()
        .filter_map(|m| {
            m.rotatory_strength_cgs_1e44
                .map(|r| (m.frequency_cm, r * 1.0e-4))
        })
        .collect();
    let mut result = broaden_cd(&sticks, CdAxis::Wavenumber, options)?;
    result.converged = Some(vcd.converged);
    result.warnings = vcd.warnings.clone();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::{diatomic::spherical_overlap_from_cartesian, moment_cgto_multi};
    use crate::integrals::GeneratedSccPotential;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    // Different geometries and basis coefficients on the two sides: an
    // independent wavefunction-overlap oracle, not a difference of AAT output.
    fn cross_overlap(left: &GeneratedSccPotential, right: &GeneratedSccPotential) -> Matrix {
        let mut out = Matrix::zeros(left.overlap.nrows(), right.overlap.nrows());
        for l in &left.shells {
            for r in &right.shells {
                let lf = l.cartesian_functions(&l.coefficients);
                let rf = r.cartesian_functions(&r.coefficients);
                let mut cart = Matrix::zeros(lf.len(), rf.len());
                for (i, a) in lf.iter().enumerate() {
                    for (j, b) in rf.iter().enumerate() {
                        let mut value = [0.];
                        moment_cgto_multi(a, b, [0.; 3], &[[0, 0, 0]], &mut value).unwrap();
                        cart[(i, j)] = value[0];
                    }
                }
                let block =
                    spherical_overlap_from_cartesian(&cart, l.angular_momentum, r.angular_momentum)
                        .unwrap();
                for i in 0..block.nrows() {
                    for j in 0..block.ncols() {
                        out[(l.ao_offset + i, r.ao_offset + j)] = block[(i, j)];
                    }
                }
            }
        }
        out
    }
    fn inverse(mut m: Matrix) -> Matrix {
        let n = m.nrows();
        let mut inv = Matrix::identity(n);
        for k in 0..n {
            let pivot = (k..n)
                .max_by(|&a, &b| m[(a, k)].abs().total_cmp(&m[(b, k)].abs()))
                .unwrap();
            assert!(m[(pivot, k)].abs() > 1e-8);
            for j in 0..n {
                let x = m[(k, j)];
                m[(k, j)] = m[(pivot, j)];
                m[(pivot, j)] = x;
                let x = inv[(k, j)];
                inv[(k, j)] = inv[(pivot, j)];
                inv[(pivot, j)] = x;
            }
            let d = m[(k, k)];
            for j in 0..n {
                m[(k, j)] /= d;
                inv[(k, j)] /= d;
            }
            for i in 0..n {
                if i == k {
                    continue;
                }
                let x = m[(i, k)];
                for j in 0..n {
                    m[(i, j)] -= x * m[(k, j)];
                    inv[(i, j)] -= x * inv[(k, j)];
                }
            }
        }
        inv
    }
    #[test]
    fn analytic_aat_matches_displaced_scf_wavefunction_tangents() {
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mol = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0., 0., 1.393673],
                },
                Atom {
                    atomic_number: 8,
                    position: [0., 0., -1.393673],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.767968, 0., 1.705407],
                },
                Atom {
                    atomic_number: 1,
                    position: [0., 1.767968, -1.705407],
                },
            ],
            0,
        )
        .unwrap();
        let mut opt = GeneratedScfOptions::default();
        opt.include_derivative_buffers = true;
        opt.scf.energy_tolerance = 1e-14;
        opt.scf.density_tolerance = 1e-12;
        let mut state = calc.generate_scf_state(&mol, opt.clone()).unwrap();
        let mut cache =
            GeometryResponseCache::new(&mol, &state, &ResponseSolverConfig::default()).unwrap();
        let coordinates = [6usize, 10usize];
        drop(
            cache
                .get_or_solve(&calc, &mol, &opt, &mut state, &coordinates)
                .unwrap(),
        );
        assert!(cache.report().converged);
        let (drivers, cn) =
            crate::hessian::fock_geometry::qvszp_moment_response_drivers(&calc, &mol, &opt)
                .unwrap();
        let half = super::super::moment_geometry::overlap_ket_geometry_derivatives(
            &state.scc_potential,
            &drivers,
            &cn,
        )
        .unwrap();
        let charges = imaginary_sector_shell_charges(
            &state,
            &opt,
            state.electronic_state.density.as_ref().unwrap(),
        )
        .unwrap();
        let sector = ImaginarySector::new(
            &state,
            charges,
            ResponseSolverConfig {
                tolerance: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
        let prop = sector.propagator();
        let occ = prop.occupied_indices();
        let virt = prop.virtual_indices();
        let angular =
            angular_momentum_matrices(&state.scc_potential, MomentOrigin::Global([0.; 3])).unwrap();
        let magnetic: Vec<_> = (0..3)
            .map(|b| {
                sector
                    .solve(
                        &angular[b].scaled(-0.5 / SPEED_OF_LIGHT_AU),
                        None,
                        "AAT oracle U^B",
                    )
                    .unwrap()
            })
            .collect();
        for coordinate in coordinates {
            let tangent = |step: f64| {
                let mut atoms = mol.atoms().to_vec();
                atoms[coordinate / 3].position[coordinate % 3] += step;
                let moved = Molecule::new(atoms, 0).unwrap();
                let new = calc.generate_scf_state(&moved, opt.clone()).unwrap();
                assert!(new.scf.converged && new.scc_converged);
                let new_prop = OccVirtResponsePropagator::from_converged_restricted(
                    new.electronic_state.fock.as_ref().unwrap(),
                    &new.scc_potential.overlap,
                    new.electronic_state.electron_count.unwrap(),
                )
                .unwrap();
                let new_occ = new_prop.occupied_indices();
                let mut new_occupied =
                    Matrix::zeros(new_prop.orbital_coefficients.nrows(), new_occ.len());
                for row in 0..new_occupied.nrows() {
                    for (col, &i) in new_occ.iter().enumerate() {
                        new_occupied[(row, col)] = new_prop.orbital_coefficients[(row, i)];
                    }
                }
                let overlap = prop
                    .orbital_coefficients
                    .transpose()
                    .mul(&cross_overlap(&state.scc_potential, &new.scc_potential))
                    .unwrap()
                    .mul(&new_occupied)
                    .unwrap();
                let mut oo = Matrix::zeros(occ.len(), occ.len());
                let mut vo = Matrix::zeros(virt.len(), occ.len());
                for (j, &i) in occ.iter().enumerate() {
                    for k in 0..occ.len() {
                        oo[(j, k)] = overlap[(i, k)];
                    }
                }
                for (j, &a) in virt.iter().enumerate() {
                    for k in 0..occ.len() {
                        vo[(j, k)] = overlap[(a, k)];
                    }
                }
                vo.mul(&inverse(oo)).unwrap()
            };
            let derivative = |h: f64| {
                let mut d = tangent(h);
                d.add_scaled_assign(&tangent(-h), -1.).unwrap();
                d.scaled(0.5 / h)
            };
            let coarse = derivative(0.002);
            let fine = derivative(0.001);
            let mut rich = fine.scaled(4. / 3.);
            rich.add_scaled_assign(&coarse, -1. / 3.).unwrap();
            let nuclear = cache
                .column(coordinate)
                .unwrap()
                .amplitude
                .as_ref()
                .unwrap();
            for b in 0..3 {
                let analytic =
                    channel_aat(prop, nuclear, &half[coordinate], &magnetic[b].amplitude).unwrap();
                let mut oracle = 0.;
                for (r, &a) in virt.iter().enumerate() {
                    for (c, &i) in occ.iter().enumerate() {
                        oracle += 2. * rich[(r, c)] * magnetic[b].amplitude[(a, i)];
                    }
                }
                assert!(
                    (analytic - oracle).abs() < 2e-7 * analytic.abs().max(1e-3),
                    "R{coordinate}/B{b}: {analytic:e} vs {oracle:e}"
                );
            }
        }
    }
}
