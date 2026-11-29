// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second nuclear derivative of the relaxed spin density. Differentiate the
//! finite-basis idempotency `PSP = P` and stationarity `FPS = SPF`. The
//! occupied–virtual block uses the converged state's ordinary CPHF operator.
//! The frozen Fock, mixed kernel and nonlinear density terms reuse the native
//! analytic Jets. See Roothaan, <https://doi.org/10.1103/RevModPhys.23.69>,
//! and Pulay, <https://doi.org/10.1080/00268976900100941>.

use super::metric::MatrixMotion;
use crate::hessian::{
    cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply},
    cpscf_uhf::ucphf_analytic_kernel_apply,
};
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::response::{
    ResponseSolverConfig,
    assembly_2np1::unrestricted_system,
    geometry_density::GeometryResponseColumn,
    kernel_jet::{FockPGeometry, FrozenKernelJet},
    solver::{self, Amplitude, Density, ResponseSystem},
    third_derivative::{SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear},
};
use crate::virtual_orbitals::invalid;
use crate::{GxtbCalculator, Molecule, Result};

pub(super) struct SecondDensityResponse {
    pub spin: [Matrix; 2],
    pub relative_residual: f64,
}

fn check_particle_number(
    p: &Matrix,
    x: &Matrix,
    y: &Matrix,
    xy: &Matrix,
    s: &MatrixMotion,
) -> Result<()> {
    let terms = [
        xy.trace_product(&s.value)?,
        x.trace_product(&s.y)?,
        y.trace_product(&s.x)?,
        p.trace_product(&s.xy)?,
    ];
    let scale = terms.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
    if terms.iter().sum::<f64>().abs() > 1e-8 * scale {
        return Err(invalid(
            "second nuclear density response violates particle conservation",
        ));
    }
    Ok(())
}

fn known_fock(x: &FockPGeometry, y: &FockPGeometry, g: &Matrix) -> Result<MatrixMotion> {
    let slot = |jet: &FockPGeometry, index| -> Result<Matrix> {
        jet.derivative(index)
            .cloned()
            .ok_or_else(|| invalid("missing analytic Fock kernel derivative"))
    };
    let mut first_x = x.frozen_fock([1, 0])?.clone();
    first_x.add_assign(&slot(x, [0, 0])?)?;
    let mut first_y = y.frozen_fock([0, 1])?.clone();
    first_y.add_assign(&slot(y, [0, 0])?)?;
    let mut mixed = x.frozen_fock([1, 1])?.clone();
    mixed.add_assign(&slot(x, [0, 1])?)?;
    mixed.add_assign(&slot(y, [1, 0])?)?;
    mixed.add_assign(g)?;
    Ok(MatrixMotion {
        value: x.frozen_fock([0, 0])?.clone(),
        x: first_x,
        y: first_y,
        xy: mixed,
    })
}

fn known_density(
    prop: &OccVirtResponsePropagator,
    pa: &Matrix,
    pb: &Matrix,
    metric: &MatrixMotion,
    spin_weight: f64,
) -> Result<(MatrixMotion, MatrixMotion)> {
    let c = &prop.orbital_coefficients;
    let dual = metric.value.mul(c)?;
    let mo = |p: &Matrix| -> Result<Matrix> {
        Ok(dual
            .transpose_mul(&p.mul(&dual)?)?
            .scaled(spin_weight.recip()))
    };
    let n = prop.num_orbitals();
    let mut occupied = Matrix::zeros(n, n);
    for &i in prop.occupied() {
        occupied[(i, i)] = 1.0;
    }
    let overlap = MatrixMotion {
        value: Matrix::identity(n),
        x: prop.fock_to_mo(&metric.x)?,
        y: prop.fock_to_mo(&metric.y)?,
        xy: prop.fock_to_mo(&metric.xy)?,
    };
    let mut p = MatrixMotion {
        value: occupied,
        x: mo(pa)?,
        y: mo(pb)?,
        xy: Matrix::zeros(n, n),
    };
    let source = p.mul(&overlap)?.mul(&p)?.xy;
    for &i in prop.occupied() {
        for &j in prop.occupied() {
            p.xy[(i, j)] = -source[(i, j)];
        }
    }
    for &a in prop.virtuals() {
        for &b in prop.virtuals() {
            p.xy[(a, b)] = source[(a, b)];
        }
    }
    Ok((p, overlap))
}

fn rhs(
    prop: &OccVirtResponsePropagator,
    fock: &MatrixMotion,
    known: &MatrixMotion,
    overlap: &MatrixMotion,
    response: &Matrix,
) -> Result<Matrix> {
    let n = prop.num_orbitals();
    let mut diagonal = Matrix::zeros(n, n);
    for (i, &e) in prop.orbital_energies.iter().enumerate() {
        diagonal[(i, i)] = e;
    }
    let mut mixed = prop.fock_to_mo(&fock.xy)?;
    mixed.add_assign(&prop.fock_to_mo(response)?)?;
    let f = MatrixMotion {
        value: diagonal,
        x: prop.fock_to_mo(&fock.x)?,
        y: prop.fock_to_mo(&fock.y)?,
        xy: mixed,
    };
    let product = f.mul(known)?.mul(overlap)?.xy;
    let mut result = Matrix::zeros(n, n);
    for &i in prop.occupied() {
        for &a in prop.virtuals() {
            result[(a, i)] = product[(i, a)] - product[(a, i)];
        }
    }
    Ok(result)
}

fn lift(prop: &OccVirtResponsePropagator, density: &Matrix) -> Result<Matrix> {
    let c = &prop.orbital_coefficients;
    c.mul(&density.mul(&c.transpose())?)
}

pub(super) fn second_density_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    generated: &mut GeneratedScfState,
    a: usize,
    b: usize,
    x: &GeometryResponseColumn,
    y: &GeometryResponseColumn,
    config: &ResponseSolverConfig,
) -> Result<SecondDensityResponse> {
    let n = generated.ao_count;
    let options = generated.scc_options.clone();
    let unit = |i: usize| {
        let mut pattern = vec![[0.0; 3]; molecule.len()];
        pattern[i / 3][i % 3] = 1.0;
        pattern
    };
    let xa = unit(a);
    let ya = unit(b);
    let state = &generated.electronic_state;
    let overlap = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| invalid("missing first metric derivatives"))?;
    let metric = |xy: Matrix| MatrixMotion {
        value: generated.overlap.clone(),
        x: overlap[a].clone(),
        y: overlap[b].clone(),
        xy,
    };
    let density = &generated.scf.density;
    let engine = FrozenKernelJet::new(calculator, molecule, &options, generated, density);
    let get_metric = |jet: &FockPGeometry| -> Result<MatrixMotion> {
        Ok(metric(jet.overlap_ab.clone().ok_or_else(|| {
            invalid("missing analytic second metric derivative")
        })?))
    };
    if let (Some(base), Some(x), Some(y)) = (&generated.unrestricted_scf, &x.spin, &y.spin) {
        let prop = unrestricted_system(generated)?;
        let props = [&prop.alpha, &prop.beta];
        let (x_a, x_b) = engine.fock_p_directions_unrestricted(&xa, &ya, &x.alpha, &x.beta)?;
        let (y_a, y_b) = engine.fock_p_directions_unrestricted(&xa, &ya, &y.alpha, &y.beta)?;
        let metric = get_metric(&x_a)?;
        let (g_a, g_b) = unrestricted_g_bilinear(
            state,
            &generated.scc_potential,
            &options,
            SpinDensities {
                alpha: &base.alpha_density,
                beta: &base.beta_density,
            },
            SpinDensities {
                alpha: &x.alpha,
                beta: &x.beta,
            },
            SpinDensities {
                alpha: &y.alpha,
                beta: &y.beta,
            },
        )?;
        let fock = [known_fock(&x_a, &y_a, &g_a)?, known_fock(&x_b, &y_b, &g_b)?];
        let (pa, sa) = known_density(props[0], &x.alpha, &y.alpha, &metric, 1.0)?;
        let (pb, sb) = known_density(props[1], &x.beta, &y.beta, &metric, 1.0)?;
        let known_a = lift(props[0], &pa.xy)?;
        let known_b = lift(props[1], &pb.xy)?;
        let mut kernel = |a: &Matrix, b: &Matrix| {
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &base.alpha_density,
                &base.beta_density,
                a,
                b,
            )
        };
        let (ka, kb) = kernel(&known_a, &known_b)?;
        let rhs_a = rhs(props[0], &fock[0], &pa, &sa, &ka)?;
        let rhs_b = rhs(props[1], &fock[1], &pb, &sb, &kb)?;
        let system = ResponseSystem::molecular_unrestricted(&prop)?;
        let solution = solver::solve(
            &system,
            &mut |d: &Density<f64>| {
                let (a, b) = d.pair()?;
                let (a, b) = kernel(a, b)?;
                Ok(Density::unrestricted(a, b))
            },
            &Amplitude::from_ov_matrices(&system, &[&rhs_a, &rhs_b])?,
            "second nuclear spin density",
            config,
        )?;
        if !solution.converged {
            return Err(invalid(
                "second nuclear spin-density response failed to converge",
            ));
        }
        let u = solution.amplitudes.to_ov_matrices(&system)?;
        let mut alpha = props[0].amplitudes_to_ao_density(&u[0])?;
        let mut beta = props[1].amplitudes_to_ao_density(&u[1])?;
        alpha.add_assign(&known_a)?;
        beta.add_assign(&known_b)?;
        check_particle_number(&base.alpha_density, &x.alpha, &y.alpha, &alpha, &metric)?;
        check_particle_number(&base.beta_density, &x.beta, &y.beta, &beta, &metric)?;
        return Ok(SecondDensityResponse {
            spin: [alpha, beta],
            relative_residual: solution.residual,
        });
    }
    if generated.unrestricted_scf.is_some() {
        return Err(invalid(
            "the first nuclear responses are missing the separate spin densities",
        ));
    }
    let x_jet = engine.fock_p_directions(&xa, &ya, &x.density)?;
    let y_jet = engine.fock_p_directions(&xa, &ya, &y.density)?;
    let metric = get_metric(&x_jet)?;
    let electrons = density.trace_product(&generated.overlap)?.round() as usize;
    if electrons == 0 {
        return Ok(SecondDensityResponse {
            spin: [Matrix::zeros(n, n), Matrix::zeros(n, n)],
            relative_residual: 0.0,
        });
    }
    let g = restricted_g_bilinear(
        state,
        &generated.scc_potential,
        &options,
        &x.density,
        &y.density,
    )?;
    let fock = known_fock(&x_jet, &y_jet, &g)?;
    let prop = OccVirtResponsePropagator::from_converged_restricted(
        &fock.value,
        &generated.overlap,
        electrons,
    )?;
    let (p, sm) = known_density(&prop, &x.density, &y.density, &metric, 2.0)?;
    let known = lift(&prop, &p.xy)?.scaled(2.0);
    let mut kernel =
        |d: &Matrix| cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, d);
    let response = kernel(&known)?;
    let rhs = rhs(&prop, &fock, &p, &sm, &response)?;
    let system = ResponseSystem::molecular_restricted(&prop)?;
    let solution = solver::solve(
        &system,
        &mut |d: &Density<f64>| Ok(Density::restricted(kernel(d.single()?)?)),
        &Amplitude::from_ov_matrices(&system, &[&rhs])?,
        "second nuclear density",
        config,
    )?;
    if !solution.converged {
        return Err(invalid(
            "second nuclear density response failed to converge",
        ));
    }
    let u = solution.amplitudes.to_ov_matrices(&system)?.remove(0);
    let mut result = prop.amplitudes_to_ao_density(&u)?;
    result.add_assign(&known)?;
    check_particle_number(density, &x.density, &y.density, &result, &metric)?;
    let half = result.scaled(0.5);
    Ok(SecondDensityResponse {
        spin: [half.clone(), half],
        relative_residual: solution.residual,
    })
}
