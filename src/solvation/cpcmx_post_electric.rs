// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electric derivatives of the restoring free energy on the conductor density.
//!
//! The post-SCF model adds `ΔG(q[P])` to the conductor energy and leaves the
//! density alone. Under a static field the additive energy is `ΔG(q(F))`, and
//! its field derivatives compose `ΔG` with the density series.
//!
//! Under oscillating fields the additive term of the quasi-energy is the time
//! average of `ΔG(q[P(t)])` over the driven conductor density. By the
//! Hellmann–Feynman theorem for `{E + λ ΔG}`, its frequency-component
//! derivative is the first-order change of the driven dipole when `λ ΔG` is
//! added to the time-dependent functional. The change is a mixed density
//! derivative with one static leg,
//!
//! ```text
//!   δμ_a(ω_σ; ω_1 … ω_n) = −Tr( D_a P^(λ, 1 … n) ) ,
//! ```
//!
//! with the explicit Fock terms of that leg from `V = ∂ΔG/∂P` and its density
//! derivatives. It has the causal line width of the driving fields only. A
//! thermal ensemble keeps its occupations under every leg, as in the
//! collisionless response of the conductor itself. See Christiansen,
//! Jørgensen and Hättig (https://doi.org/10.1002/(SICI)1097-461X(1998)68:1<1::AID-QUA1>3.0.CO;2-Z)
//! for quasi-energy derivatives.

use std::sync::Arc;

use super::{
    atomic_charge_response, atomic_to_shell, charge_potential_operator, failure, require_converged,
};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::matrix::Matrix;
use crate::response::assembly_2np1::AssemblyOptions;
use crate::response::dynamic_beta::damped::{self, AdditivePotential};
use crate::response::perturbation::PerturbationId;
use crate::response::solver::ResponseReport;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_response::{
    TaylorResponse, TaylorResponseOptions, spin_electric_densities, taylor_response_from_state,
};
use crate::solvation::restoring_charge::RestoringCoupling;
use crate::{GxtbError, Molecule, Result};

pub(crate) type FieldJet = Jet<3, 4, 35>;

/// Whether a request leaves the static, undamped derivative of the free energy.
pub(crate) fn is_driven(is_static: bool, damping: Option<f64>) -> bool {
    !is_static || damping.is_some()
}

pub(crate) fn require_static_reference(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    order: usize,
) -> Result<()> {
    let class = options.reference_class_for(molecule);
    if !(class.is_restricted() || class.is_unrestricted())
        || options.magnetic_field.is_some()
    {
        return Err(GxtbError::NotImplemented {
            feature: "the static post-SCF CPCM-X electric restoration requires a real collinear reference".into(),
            stage: "post-SCF CPCM-X static electric response of magnetic or spinor states".into(),
        });
    }
    if order > 4 {
        return Err(GxtbError::NotImplemented {
            feature: format!("post-SCF CPCM-X electric Taylor energy at order {order}"),
            stage: "post-SCF CPCM-X electric restoration above fourth order".into(),
        });
    }
    Ok(())
}

pub(crate) fn conductor_options(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut options = options.clone();
    if let Some(solvent) = options.solvation.as_mut() {
        solvent.cpcmx = None;
    }
    options
}

/// `ΔG(q[P])` at a fixed geometry as a functional of the AO density.
pub(super) struct RestoringPotential<'a> {
    coupling: RestoringCoupling,
    charges: Vec<f64>,
    overlap: &'a Matrix,
    potential: &'a GeneratedSccPotential,
}

impl<'a> RestoringPotential<'a> {
    /// The coupling at the converged geometry and charges of the state.
    pub(super) fn new(
        generated: &'a GeneratedScfState,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        Ok(Self {
            coupling: restoring_coupling(generated, options)?,
            charges: reference_charges(generated)?,
            overlap: &generated.overlap,
            potential: &generated.scc_potential,
        })
    }
}

impl AdditivePotential for RestoringPotential<'_> {
    fn potential(&self, directions: &[&Matrix]) -> Result<Matrix> {
        let responses = directions
            .iter()
            .map(|density| {
                atomic_charge_response(density, self.overlap, self.potential, self.charges.len())
            })
            .collect::<Result<Vec<_>>>()?;
        let q = &self.charges;
        let atomic = match responses.as_slice() {
            [] => self.coupling.charge_potential(q),
            [x] => self.coupling.charge_kernel_apply(q, x),
            [x, y] => self.coupling.charge_bilinear(q, x, y)?,
            [x, y, z] => self.coupling.charge_trilinear(q, x, y, z)?,
            _ => return Err(failure("the restoring potential has three density derivatives")),
        };
        charge_potential_operator(
            self.overlap,
            &self.potential.ao_shell,
            &atomic_to_shell(self.potential, &atomic),
            self.potential
                .use_population_sign_for_charge_potential_ao_mapping,
        )
    }
}

fn reference_charges(generated: &GeneratedScfState) -> Result<Vec<f64>> {
    generated
        .electronic_state
        .atomic_charges
        .clone()
        .ok_or_else(|| failure("no reference charges for the conductor field response"))
}

fn restoring_coupling(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<RestoringCoupling> {
    let solvent = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("no solvent request"))?;
    let cpcmx = solvent
        .cpcmx
        .as_ref()
        .ok_or_else(|| failure("no restoring request"))?;
    let molecule = &generated.scc_potential.molecule;
    let positions: Vec<_> = molecule.atoms().iter().map(|a| a.position).collect();
    let surface = crate::solvation::cpcm::conductor_response(
        &solvent.model,
        &positions,
        &molecule.atomic_numbers(),
        solvent.grid_size,
    )?;
    RestoringCoupling::new(&surface, Arc::clone(&cpcmx.inputs), cpcmx.temperature)
}

/// The additive restoring part of the driven dipole tensors, one per
/// frequency set, on a converged conductor reference (module docs).
pub(crate) fn driven_corrections(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frequency_sets: &[&[f64]],
    damping: Option<f64>,
    config: &ResponseSolverConfig,
) -> Result<Vec<damped::Tensor>> {
    let rank = frequency_sets.iter().map(|set| set.len()).max().unwrap_or(0);
    require_static_reference(&generated.scc_potential.molecule, options, rank + 1)?;
    require_converged(generated.scc_converged, "conductor SCF")?;
    let overlap = generated.overlap.clone();
    let potential = generated.scc_potential.clone();
    let additive = RestoringPotential {
        coupling: restoring_coupling(generated, options)?,
        charges: reference_charges(generated)?,
        overlap: &overlap,
        potential: &potential,
    };
    damped::driven_tensors(
        generated,
        &conductor_options(options),
        frequency_sets,
        damping.unwrap_or(0.0),
        Some(&additive),
        config,
    )
}

/// The line that every driven post-SCF result carries.
pub(crate) const DRIVEN_NOTE: &str = "MODEL [CPCM-X post-SCF] The response includes the quasi-energy derivative of the additive restoring free energy on the driven conductor density.";

pub(crate) struct ElectricCorrection {
    energy: FieldJet,
    pub report: ResponseReport,
    pub solve_count: usize,
}

impl ElectricCorrection {
    /// Dipole derivatives use the negative of the electric energy derivative.
    pub(crate) fn dipole_derivative<const ORDER: usize>(&self, slots: [usize; ORDER]) -> f64 {
        let mut alpha = [0; 3];
        for axis in slots {
            alpha[axis] += 1;
        }
        -self
            .energy
            .derivative(&alpha)
            .expect("static electric Taylor derivative is available")
    }
}

pub(crate) fn static_correction(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    order: usize,
    solver: &ResponseSolverConfig,
    assembly: &AssemblyOptions,
) -> Result<ElectricCorrection> {
    let molecule = &generated.scc_potential.molecule;
    require_static_reference(molecule, options, order)?;
    require_converged(generated.scc_converged, "conductor SCF")?;
    let directions = [0, 1, 2].map(|axis| PerturbationId::ElectricField { axis });
    let controls = TaylorResponseOptions {
        solver: *solver,
        assembly: *assembly,
    };
    let reference = conductor_options(options);
    if damped::is_thermal(generated) || generated.reference_class().is_unrestricted() {
        let (table, density, report) = if damped::is_thermal(generated) {
            damped::equilibrium::field_density_series(generated, &reference, order, solver)?
        } else {
            spin_electric_densities(generated, &reference, order, &controls)?
        };
        if !assembly.allow_unconverged {
            require_converged(report.converged, "conductor Taylor density response")?;
        }
        let coefficients = density.iter().enumerate().skip(1).map(|(i, density)| {
            let alpha = table.multi_index(i).try_into().map_err(|_| {
                failure("the restoring field response requires three Cartesian field variables")
            })?;
            Ok((alpha, density))
        });
        let energy = restoring_field_density_jet(generated, options, coefficients)?;
        return Ok(ElectricCorrection {
            energy,
            solve_count: report.solves.len(),
            report,
        });
    }
    let response =
        taylor_response_from_state(generated, &reference, &directions, order, &controls)?;
    if !assembly.allow_unconverged {
        require_converged(response.converged, "conductor Taylor density response")?;
    }
    Ok(ElectricCorrection {
        energy: restoring_field_energy(generated, options, &response)?,
        report: response.report,
        solve_count: response.solve_count,
    })
}

/// Compose the fixed-cavity restoring energy with the Cartesian field Taylor
/// series of the conductor Mulliken charges.
pub(crate) fn restoring_field_energy(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    response: &TaylorResponse,
) -> Result<FieldJet> {
    let coefficients = response.orders.iter().skip(1).map(|order| {
        let alpha = field_multi_index(&response.directions, &order.alpha)?;
        Ok((alpha, &order.density))
    });
    restoring_field_density_jet(generated, options, coefficients)
}

fn restoring_field_density_jet<'a>(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    coefficients: impl IntoIterator<Item = Result<([u8; 3], &'a Matrix)>>,
) -> Result<FieldJet> {
    require_converged(generated.scc_converged, "conductor SCF")?;
    let molecule = &generated.scc_potential.molecule;
    let restoring = restoring_coupling(generated, options)?;
    let reference = reference_charges(generated)?;
    let mut charge_coefficients = vec![[0.0; 35]; reference.len()];
    for (row, &q) in charge_coefficients.iter_mut().zip(&reference) {
        row[0] = q;
    }
    for coefficient in coefficients {
        let (alpha, density) = coefficient?;
        let column = FieldJet::index_of(&alpha).ok_or_else(|| {
            failure("the restoring field response supports Taylor orders through four")
        })?;
        let dq = atomic_charge_response(
            density,
            &generated.overlap,
            &generated.scc_potential,
            molecule.len(),
        )?;
        for (row, value) in charge_coefficients.iter_mut().zip(dq) {
            row[column] = value;
        }
    }
    let charges: Vec<_> = charge_coefficients
        .into_iter()
        .map(FieldJet::from_taylor)
        .collect();
    restoring.fixed_geometry_energy_jet(&charges)
}

/// `−dΔG/dF` from the atomic charge response to each field axis, at the
/// charges the state carries. The restoring energy is not stationary in the
/// density, so the moment of the total energy is the conductor moment plus
/// this term.
fn dipole_from_charge_response(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    charges: &[Vec<f64>],
) -> Result<[f64; 3]> {
    let potential =
        restoring_coupling(generated, options)?.charge_potential(&reference_charges(generated)?);
    let [x, y, z] = charges else {
        return Err(failure("the restoring dipole needs three field axes"));
    };
    Ok([x, y, z].map(|response| {
        -potential.iter().zip(response).map(|(v, q)| v * q).sum::<f64>()
    }))
}

/// [`dipole_from_charge_response`] from the spin-summed density response, for
/// references whose field response the caller solved.
pub(crate) fn dipole_from_density_response(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: &[Matrix],
) -> Result<[f64; 3]> {
    let nat = generated.scc_potential.molecule.len();
    let charges = field
        .iter()
        .map(|density| {
            atomic_charge_response(density, &generated.overlap, &generated.scc_potential, nat)
        })
        .collect::<Result<Vec<_>>>()?;
    dipole_from_charge_response(generated, options, &charges)
}

/// The restoring part of the static dipole moment of a converged collinear
/// state, with its own field response. An iterated q-vSZP state takes the
/// charges of the coupled basis-charge fixed point.
pub(crate) fn dipole_correction(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<[f64; 3]> {
    if generated.scc_options.iterate_qvszp_basis_charges {
        let charges = crate::response::polarizability::iterated_basis_field_charges(
            generated,
            &conductor_options(options),
            solver,
        )?;
        return dipole_from_charge_response(generated, options, &charges);
    }
    let correction =
        static_correction(generated, options, 1, solver, &AssemblyOptions::default())?;
    Ok(std::array::from_fn(|axis| correction.dipole_derivative([axis])))
}

pub(crate) fn field_multi_index(directions: &[PerturbationId], alpha: &[u8]) -> Result<[u8; 3]> {
    let mut cartesian = [0; 3];
    for (direction, &power) in directions.iter().zip(alpha) {
        let PerturbationId::ElectricField { axis } = *direction else {
            return Err(failure(
                "the restoring field response requires Cartesian electric directions",
            ));
        };
        cartesian[axis] = power;
    }
    Ok(cartesian)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frequency or a width each asks for the driven response.
    #[test]
    fn either_a_frequency_or_a_width_drives_the_response() {
        assert!(!is_driven(true, None));
        assert!(is_driven(false, None));
        assert!(is_driven(true, Some(0.0)));
        assert!(is_driven(false, Some(1.0e-3)));
    }

    /// Fourth order is the highest, and a magnetic field is excluded alone.
    #[test]
    fn the_static_reference_checks_order_and_field_separately() {
        let water = Molecule::from_xyz_str("1\n\nNe 0 0 0\n", crate::molecule::CoordinateUnit::Bohr)
            .unwrap();
        let mut options = GeneratedScfOptions::default();
        assert!(require_static_reference(&water, &options, 4).is_ok());
        assert!(require_static_reference(&water, &options, 5).is_err());
        options.magnetic_field = Some(crate::magnetic::MagneticFieldRequest::new([0.0; 3]));
        assert!(require_static_reference(&water, &options, 1).is_err());
    }
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::solvation::SolvationRequest;
    use crate::solvation::cpcmx::CpcmxMode;
    use crate::{GxtbCalculator, Molecule};

    /// The driven correction equals the frequency-component derivative of the
    /// time-averaged `ΔG(q[P(t)])` over the conductor density alone:
    ///
    /// ```text
    ///   −δα = v·q^(ab) + q^a K q^b
    ///   −δβ = v·q^(abc) + Σ K q^(ab) q^c + K₃ q^a q^b q^c
    /// ```
    ///
    /// with the output leg at `−ω_σ`. This form never sees the static leg.
    fn quasi_energy_form(central: u8, multiplicity: usize, kelvin: f64) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let atoms = [
            (central, [0.03, 0.07, -0.143]),
            (1, [0.08, 1.489, 1.136]),
            (1, [-0.04, -1.43, 1.10]),
        ]
        .map(|(atomic_number, position)| Atom { atomic_number, position });
        let molecule =
            Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, multiplicity as _).unwrap();
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            CpcmxMode::PostScf,
        )
        .unwrap();
        request.grid_size = 110;
        let mut options = GeneratedScfOptions {
            solvation: Some(request),
            ..GeneratedScfOptions::default()
        };
        if kelvin > 0.0 {
            options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
        }
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        let config = ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        };
        let mut state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
        let conductor = conductor_options(&options);
        let (first, second) = (0.031, -0.012);
        let sigma = first + second;
        let corrections = driven_corrections(
            &mut state,
            &options,
            &[&[first], &[first, second]],
            None,
            &config,
        )
        .unwrap();

        let coupling = restoring_coupling(&state, &options).unwrap();
        let q = reference_charges(&state).unwrap();
        let overlap = state.overlap.clone();
        let potential = state.scc_potential.clone();
        // Complex charge responses as (real, imaginary) pairs.
        let mut response = |legs: &[(usize, f64)]| {
            damped::driven_density(&mut state, &conductor, legs, &config)
                .unwrap()
                .map(|density| {
                    atomic_charge_response(&density, &overlap, &potential, q.len()).unwrap()
                })
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let v = coupling.charge_potential(&q);
        let pair = |x: &[Vec<f64>; 2], y: &[Vec<f64>; 2]| {
            dot(&x[0], &coupling.charge_kernel_apply(&q, &y[0]))
                - dot(&x[1], &coupling.charge_kernel_apply(&q, &y[1]))
        };
        let triple = |x: &[Vec<f64>; 2], y: &[Vec<f64>; 2], z: &[Vec<f64>; 2]| {
            let term = |i: usize, j: usize, k: usize| {
                dot(&x[i], &coupling.charge_bilinear(&q, &y[j], &z[k]).unwrap())
            };
            term(0, 0, 0) - term(1, 1, 0) - term(1, 0, 1) - term(0, 1, 1)
        };
        let label = format!("Z={central} T={kelvin}");
        let mut worst = [0.0_f64; 2];
        let mut scale = [0.0_f64; 2];
        for a in 0..3 {
            for b in 0..3 {
                let (la, lb) = ((a, -first), (b, first));
                let value = dot(&v, &response(&[la, lb])[0])
                    + pair(&response(&[la]), &response(&[lb]));
                let tested = corrections[0].values[3 * a + b].re;
                worst[0] = worst[0].max((tested + value).abs());
                scale[0] = scale[0].max(value.abs());
                for c in 0..3 {
                    let legs = [(a, -sigma), (b, first), (c, second)];
                    let [x, y, z] = legs.map(|leg| response(&[leg]));
                    let value = dot(&v, &response(&legs)[0])
                        + pair(&response(&[legs[0], legs[1]]), &z)
                        + pair(&response(&[legs[0], legs[2]]), &y)
                        + pair(&response(&[legs[1], legs[2]]), &x)
                        + triple(&x, &y, &z);
                    let tested = corrections[1].values[9 * a + 3 * b + c].re;
                    worst[1] = worst[1].max((tested + value).abs());
                    scale[1] = scale[1].max(value.abs());
                }
            }
        }
        println!("quasi-energy form {label}: delta {worst:.3?} on {scale:.3?}");
        for order in 0..2 {
            assert!(scale[order] > 1.0e-3, "{label}: vacuous order {order}");
            assert!(
                worst[order] <= 1.0e-8 * scale[order].max(1.0),
                "{label}: order {order} disagrees by {:e}",
                worst[order]
            );
        }
    }

    #[test]
    fn the_driven_correction_is_the_quasi_energy_derivative_for_a_closed_shell() {
        quasi_energy_form(8, 1, 0.0);
    }

    #[test]
    fn the_driven_correction_is_the_quasi_energy_derivative_for_a_doublet() {
        quasi_energy_form(7, 2, 0.0);
    }

    #[test]
    fn the_driven_correction_is_the_quasi_energy_derivative_for_a_thermal_ensemble() {
        quasi_energy_form(8, 1, 15_000.0);
    }
}
