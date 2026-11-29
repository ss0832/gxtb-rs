// This file is part of gxtb-rs.
//! The Cotton–Mouton CONSTANT (the scalar a Cotton–Mouton experiment
//! reports) on water: two statements the tensor gates cannot make.
//!
//! 1. ROTATIONAL INVARIANCE: `_mC` is a scalar, so a rigidly rotated water
//!    gives the same `Δη`, `Δ(αχ)` and bracket — a statement about the three
//!    contractions AND the three tensors they are built from, since each
//!    tensor is recomputed on the rotated molecule from scratch.
//! 2. THE TEMPERATURE LAW: `bracket(T) − Δη = (2/(15 kT)) Δ(αχ)` is exactly
//!    `1/T`, so doubling `T` halves the Langevin term — and the Langevin term
//!    dominates `Δη` on a molecule at room temperature by orders of
//!    magnitude, which is the number this gate prints.
//!
//! The contraction formulas themselves are gated against an exact `SO(3)`
//! quadrature inside `magnetic::cotton_mouton` (unit tests).

use gxtb_rs::magnetic::{
    CottonMoutonConstant, MOLAR_COTTON_MOUTON_PREFACTOR, MagneticModel, cotton_mouton_constant,
};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.221_664_87],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.430_913_9, -0.886_659_5],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.430_913_9, -0.886_659_5],
            },
        ],
        0,
    )
    .expect("water")
}

fn rotated(molecule: &Molecule, r: [[f64; 3]; 3]) -> Molecule {
    let atoms = molecule
        .atoms()
        .iter()
        .map(|atom| {
            let v = atom.position;
            let mut out = [0.0f64; 3];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2];
            }
            Atom {
                atomic_number: atom.atomic_number,
                position: out,
            }
        })
        .collect();
    Molecule::new(atoms, 0).expect("rotated")
}

fn constant_of(molecule: &Molecule, kelvin: f64) -> CottonMoutonConstant {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    let mut state = calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    cotton_mouton_constant(
        &mut state,
        &options,
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
        kelvin,
    )
    .expect("the Cotton-Mouton constant")
}

fn print(label: &str, c: &CottonMoutonConstant) {
    println!(
        "[CM-constant {label}] T = {} K: Delta eta {:+.10e}, Delta(alpha chi) {:+.10e}, Langevin \
         {:+.10e}, bracket {:+.10e} a.u., _mC = {:+.6e} cm^3 G^-2 mol^-1, converged {}",
        c.temperature_kelvin,
        c.delta_eta,
        c.delta_alpha_chi,
        c.langevin,
        c.bracket,
        c.molar_constant_cgs,
        c.converged
    );
}

#[test]
fn each_cartesian_electric_leg_reaches_the_public_convergence_report() {
    use gxtb_rs::molecule::CoordinateUnit;
    use gxtb_rs::response::polarizability::static_polarizability_and_response_with_config;

    let reference = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let calc = calculator();
    let options = GeneratedScfOptions::default();
    let config = ResponseSolverConfig {
        max_iterations: 2,
        tolerance: 0.0045,
        accept_residual: 0.0045,
        ..ResponseSolverConfig::default()
    };
    for shift in 0..3 {
        let rotation = std::array::from_fn(|axis| {
            std::array::from_fn(|column| f64::from(u8::from(column == (axis + shift) % 3)))
        });
        let molecule = rotated(&reference, rotation);
        let mut state = calc.generate_scf_state(&molecule, options.clone()).unwrap();
        let (polar, _) =
            static_polarizability_and_response_with_config(&mut state, &options, &config).unwrap();
        let axis = ["z", "y", "x"][shift];
        let name = format!("WARNING [cpscf] F({axis}):");
        assert!(!polar.converged);
        assert_eq!(polar.warnings.len(), 1);
        assert!(polar.warnings[0].starts_with(&name), "{:?}", polar.warnings);

        let result = cotton_mouton_constant(
            &mut state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            &config,
            298.0,
        )
        .unwrap();
        assert!(!result.converged && !result.hypermagnetizability.converged);
        assert!(result.max_residual >= polar.max_cg_residual);
        assert!(result.warnings.contains(&polar.warnings[0]));
        assert!(result.molar_constant_cgs.is_finite());
        println!(
            "{axis} electric leg residual {:.8e}, maximum Cotton-Mouton residual {:.8e}",
            polar.max_cg_residual, result.max_residual,
        );
    }
}

/// GATE 1: a rigid rotation of the molecule leaves every scalar unchanged.
#[test]
fn the_cotton_mouton_constant_is_invariant_under_a_rigid_rotation() {
    let upright = constant_of(&water(), 298.15);
    print("upright", &upright);
    assert!(upright.converged);
    // A rotation with no special relation to the molecular axes: 37° about
    // (1, 2, 3)/√14.
    let axis = [1.0, 2.0, 3.0];
    let norm = (14.0f64).sqrt();
    let (x, y, z) = (axis[0] / norm, axis[1] / norm, axis[2] / norm);
    let (s, c) = (37.0f64).to_radians().sin_cos();
    let t = 1.0 - c;
    let r = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ];
    let turned = constant_of(&rotated(&water(), r), 298.15);
    print("rotated", &turned);
    assert!(turned.converged);
    assert!(
        upright.delta_alpha_chi.abs() > 1.0e-6,
        "vacuous Langevin term"
    );
    assert!(
        upright.delta_eta.abs() > 1.0e-9,
        "vacuous hypermagnetizability anisotropy"
    );
    for (label, a, b, tolerance) in [
        ("Delta eta", upright.delta_eta, turned.delta_eta, 1.0e-6),
        (
            "Delta(alpha chi)",
            upright.delta_alpha_chi,
            turned.delta_alpha_chi,
            1.0e-8,
        ),
        ("bracket", upright.bracket, turned.bracket, 1.0e-8),
        (
            "_mC",
            upright.molar_constant_cgs,
            turned.molar_constant_cgs,
            1.0e-8,
        ),
    ] {
        let gap = (a - b).abs() / a.abs().max(1.0e-300);
        println!("[CM-constant invariance] {label}: {gap:.3e} relative");
        assert!(
            gap <= tolerance,
            "{label} moved under a rotation by {gap:.3e}"
        );
    }
    assert!(
        (upright.molar_constant_cgs
            - MOLAR_COTTON_MOUTON_PREFACTOR
                * upright.bracket
                * gxtb_rs::magnetic::ETA_AU_TO_CM3_PER_GAUSS2)
            .abs()
            <= 1.0e-12 * upright.molar_constant_cgs.abs()
    );
}

/// GATE 2: the Langevin term is exactly `1/T`, and it dominates on water.
#[test]
fn the_langevin_term_scales_as_one_over_t_and_dominates_on_water() {
    let cold = constant_of(&water(), 200.0);
    let warm = constant_of(&water(), 400.0);
    print("200 K", &cold);
    print("400 K", &warm);
    assert!((cold.delta_eta - warm.delta_eta).abs() <= 1.0e-12 * cold.delta_eta.abs().max(1.0));
    assert!(
        (cold.langevin - 2.0 * warm.langevin).abs() <= 1.0e-12 * cold.langevin.abs(),
        "the Langevin term is not 1/T: {:+.6e} at 200 K vs {:+.6e} at 400 K",
        cold.langevin,
        warm.langevin
    );
    let ratio = cold.langevin.abs() / cold.delta_eta.abs();
    println!("[CM-constant] |Langevin| / |Delta eta| at 200 K = {ratio:.3e}");
    assert!(
        ratio > 10.0,
        "on a molecule the orientational term should dominate: {ratio:.3e}"
    );
    let error = {
        let mut options = GeneratedScfOptions::default();
        let mut state = calculator()
            .generate_scf_state(&water(), options.clone())
            .expect("SCF");
        options.scf.max_cycles = options.scf.max_cycles.max(1);
        cotton_mouton_constant(
            &mut state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            &ResponseSolverConfig::default(),
            0.0,
        )
        .expect_err("kT = 0 has no Langevin term")
    };
    assert!(error.to_string().contains("temperature"), "{error}");
}
