// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
use gxtb_rs::magnetic::*;
use gxtb_rs::molecule::{Atom, CoordinateUnit};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}
fn options() -> GeneratedScfOptions {
    let mut o = GeneratedScfOptions::default();
    o.scf.energy_tolerance = 1e-13;
    o.scf.density_tolerance = 1e-11;
    o
}
fn peroxide() -> Molecule {
    Molecule::new(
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
    .unwrap()
}
fn water() -> Molecule {
    Molecule::from_xyz_str(
        "3\nwater\nO 0 0 0\nH 0.76 0.0 0.59\nH -0.76 0.0 0.59\n",
        CoordinateUnit::Angstrom,
    )
    .unwrap()
}
fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}
fn close_tensor(a: &[[f64; 3]], b: &[[f64; 3]], relative: f64) {
    let delta = norm(
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |i| x[i] - y[i])),
    );
    let scale = norm(a.iter().flatten().copied());
    assert!(
        delta <= relative * scale.max(1e-14),
        "delta={delta:e}, scale={scale:e}"
    );
}

#[test]
fn normalized_signed_profiles_and_physical_unit_conversion() {
    use gxtb_rs::magnetic::cd_spectrum::DELTA_EPSILON_PER_CGS_1E40;
    assert!((DELTA_EPSILON_PER_CGS_1E40 - 0.04355).abs() < 1e-5);
    for profile in [CdLineShape::Gaussian, CdLineShape::Lorentzian] {
        let o = CdBroadening {
            start: 0.,
            stop: 10.,
            points: 40001,
            fwhm: 0.2,
            profile,
        };
        assert!((profile.density(0.1, 0.2) / profile.density(0., 0.2) - 0.5).abs() < 1e-14);
        let curve = broaden_cd(&[(3., 2.), (7., -1.)], CdAxis::ElectronVolt, &o).unwrap();
        let area: f64 = curve
            .rotatory_density
            .windows(2)
            .map(|w| (w[0] + w[1]) * 0.5 * 10. / 40000.)
            .sum();
        let expected = if profile == CdLineShape::Gaussian {
            1.
        } else {
            let integral =
                |center: f64| ((10. - center) / 0.1).atan() - ((0. - center) / 0.1).atan();
            (2. * integral(3.) - integral(7.)) / std::f64::consts::PI
        };
        assert!(
            (area - expected).abs() < 1e-8,
            "{profile:?}: {area} vs {expected}"
        );
        assert!(curve.delta_epsilon.iter().any(|x| *x < 0.));
        for i in [0, 333, 15000, 30000] {
            assert_eq!(
                curve.delta_epsilon[i],
                DELTA_EPSILON_PER_CGS_1E40 * curve.grid[i] * curve.rotatory_density[i]
            );
        }
        let cancel = broaden_cd(&[(5., 2.), (5., -2.)], CdAxis::ElectronVolt, &o).unwrap();
        assert!(cancel.delta_epsilon.iter().all(|x| *x == 0.));
        let scale = gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM / gxtb_rs::response::HARTREE_TO_EV;
        let w = CdBroadening {
            start: o.start * scale,
            stop: o.stop * scale,
            fwhm: o.fwhm * scale,
            ..o
        };
        let other = broaden_cd(
            &[(3. * scale, 2.), (7. * scale, -1.)],
            CdAxis::Wavenumber,
            &w,
        )
        .unwrap();
        let error = norm(
            curve
                .delta_epsilon
                .iter()
                .zip(&other.delta_epsilon)
                .map(|(a, b)| a - b),
        );
        assert!(error / norm(curve.delta_epsilon.iter().copied()) < 2e-14);
    }
}

#[test]
fn spectrum_controls_are_validated_without_scf() {
    let base = CdBroadening {
        start: 0.,
        stop: 10.,
        points: 100,
        fwhm: 0.4,
        profile: CdLineShape::Gaussian,
    };
    for fwhm in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(broaden_cd(&[], CdAxis::ElectronVolt, &CdBroadening { fwhm, ..base }).is_err());
    }
    assert!(broaden_cd(&[(0., 1.)], CdAxis::ElectronVolt, &base).is_err());
    assert!(broaden_cd(&[(2., f64::NAN)], CdAxis::ElectronVolt, &base).is_err());
    assert!(
        broaden_cd(
            &[],
            CdAxis::ElectronVolt,
            &CdBroadening { points: 1, ..base }
        )
        .is_err()
    );
    assert!(
        broaden_cd(
            &[],
            CdAxis::ElectronVolt,
            &CdBroadening { stop: 0., ..base }
        )
        .is_err()
    );
    assert!(CdLineShape::parse("triangle").is_err());
    assert!(
        broaden_cd(&[], CdAxis::ElectronVolt, &base)
            .unwrap()
            .delta_epsilon
            .iter()
            .all(|x| *x == 0.)
    );
}

#[test]
fn vcd_chirality_rotation_translation_and_transition_units() {
    let calc = calculator();
    let mol = peroxide();
    let opt = options();
    let reference =
        vibrational_circular_dichroism(&calc, &mol, &opt, &VcdOptions::default()).unwrap();
    assert!(reference.converged);
    assert_eq!(reference.magnetic_solve_count, 3);
    assert_eq!(reference.geometry_response_solved, 0);
    assert_eq!(reference.geometry_response_reused, 12);
    assert_eq!(reference.modes.iter().filter(|m| m.rigid_body).count(), 6);
    let max = reference
        .modes
        .iter()
        .filter_map(|m| m.rotatory_strength_cgs_1e44)
        .map(f64::abs)
        .fold(0., f64::max);
    assert!(max > 1e-3, "nonzero chiral VCD: {max}");
    for m in &reference.modes {
        if let (Some(r), Some(mu), Some(mag)) = (
            m.rotatory_strength,
            m.electric_transition,
            m.magnetic_transition_imag,
        ) {
            let product: f64 = (0..3).map(|i| mu[i] * mag[i]).sum();
            assert!((product - r).abs() < 1e-14 * r.abs().max(1e-14));
        }
    }
    for mirror in [false, true] {
        let atoms = mol
            .atoms()
            .iter()
            .map(|a| Atom {
                atomic_number: a.atomic_number,
                position: if mirror {
                    [-a.position[0], a.position[1], a.position[2]]
                } else {
                    [
                        a.position[2] + 1.7,
                        a.position[0] - 2.3,
                        a.position[1] + 0.4,
                    ]
                },
            })
            .collect();
        let moved = Molecule::new(atoms, 0).unwrap();
        let result =
            vibrational_circular_dichroism(&calc, &moved, &opt, &VcdOptions::default()).unwrap();
        assert!(result.converged);
        for (a, b) in reference.modes.iter().zip(&result.modes) {
            assert_eq!(a.rigid_body, b.rigid_body);
            assert!((a.frequency_cm - b.frequency_cm).abs() < 2e-4);
            if let (Some(x), Some(y)) = (a.rotatory_strength_cgs_1e44, b.rotatory_strength_cgs_1e44)
            {
                let sign = if mirror { -1. } else { 1. };
                assert!(
                    (x - sign * y).abs() < 1e-5 * max,
                    "freq {}, R {x:e} vs {y:e}",
                    a.frequency_cm
                );
            }
        }
        let expected: Vec<[f64; 3]> = reference
            .aat
            .iter()
            .enumerate()
            .map(|(coordinate, row)| {
                let a = coordinate % 3;
                let atom = coordinate / 3;
                if mirror {
                    std::array::from_fn(|b| {
                        let sa = if a == 0 { -1. } else { 1. };
                        let sb = if b == 0 { -1. } else { 1. };
                        -sa * sb * row[b]
                    })
                } else {
                    let old_axis = [2, 0, 1][a];
                    let old = &reference.aat[3 * atom + old_axis];
                    [old[2], old[0], old[1]]
                }
            })
            .collect();
        close_tensor(&result.aat, &expected, 2e-7);
    }
}

#[test]
fn achiral_vcd_and_forced_unrestricted_closed_shell_limit() {
    let calc = calculator();
    let mol = water();
    let opt = options();
    let closed = vibrational_circular_dichroism(&calc, &mol, &opt, &VcdOptions::default()).unwrap();
    assert!(closed.converged);
    for mode in &closed.modes {
        if let Some(r) = mode.rotatory_strength_cgs_1e44 {
            assert!(r.abs() < 1e-5, "achiral water {r:e}");
        }
    }
    let mut forced = opt.clone();
    forced.force_unrestricted = true;
    let open =
        vibrational_circular_dichroism(&calc, &mol, &forced, &VcdOptions::default()).unwrap();
    assert!(open.unrestricted && open.converged);
    close_tensor(&closed.aat, &open.aat, 2e-6);
    close_tensor(&closed.apt, &open.apt, 2e-6);
}

#[test]
fn genuine_doublet_vcd_and_explicit_refusals() {
    let calc = calculator();
    let opt = options();
    let mol = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0., 0., 0.],
            },
            Atom {
                atomic_number: 1,
                position: [2.05, 0.1, 0.15],
            },
            Atom {
                atomic_number: 1,
                position: [-1.0, 1.77, -0.09],
            },
            Atom {
                atomic_number: 1,
                position: [-1.08, -1.76, 0.04],
            },
        ],
        0,
        2,
    )
    .unwrap();
    let result = vibrational_circular_dichroism(&calc, &mol, &opt, &VcdOptions::default()).unwrap();
    assert!(result.unrestricted && result.converged);
    assert!(result.aat.iter().flatten().all(|x| x.is_finite()));
    let broad = broaden_vcd(
        &result,
        &CdBroadening {
            start: 0.,
            stop: 4500.,
            points: 101,
            fwhm: 10.,
            profile: CdLineShape::Lorentzian,
        },
    )
    .unwrap();
    assert_eq!(broad.converged, Some(true));
    assert_eq!(broad.axis, CdAxis::Wavenumber);
    let mut field = opt.clone();
    field.electric_field = Some([0.; 3]);
    assert!(vibrational_circular_dichroism(&calc, &mol, &field, &VcdOptions::default()).is_err());
    assert!(
        vibrational_circular_dichroism(
            &calc,
            &mol,
            &opt,
            &VcdOptions {
                origin: Some([f64::NAN, 0., 0.])
            }
        )
        .is_err()
    );
}

#[test]
fn nmr_width_is_resolved_across_widely_separated_elements() {
    let o = NmrSpectrumOptions {
        fwhm_ppm: 0.01,
        start: Some(-1.),
        stop: Some(101.),
        points: None,
    };
    let curve = broaden_nmr(&[(0.0137, 1), (100.0, 8)], &o).unwrap();
    assert!(curve.grid_ppm.len() > 2001);
    assert!(curve.spacing_ppm <= o.fwhm_ppm / 32.);
    let y = &curve.intensity[0];
    let peak = y
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    assert!((curve.grid_ppm[peak] - 0.0137).abs() <= curve.spacing_ppm * 0.51);
    assert!((y[peak] / (2. / (std::f64::consts::PI * o.fwhm_ppm)) - 1.).abs() < 0.001);
    let half = y[peak] * 0.5;
    let crossing = |left: bool| {
        let pair = if left {
            (0..peak).rev().find(|&i| y[i] < half).unwrap()
        } else {
            (peak..y.len() - 1).find(|&i| y[i + 1] < half).unwrap()
        };
        curve.grid_ppm[pair] + (half - y[pair]) / (y[pair + 1] - y[pair]) * curve.spacing_ppm
    };
    let measured = crossing(false) - crossing(true);
    assert!(
        (measured / o.fwhm_ppm - 1.).abs() < 0.002,
        "actual FWHM {measured} vs {}",
        o.fwhm_ppm
    );
    assert!(
        broaden_nmr(
            &[(0.0137, 1), (100., 8)],
            &NmrSpectrumOptions {
                points: Some(2001),
                ..o
            }
        )
        .is_err()
    );
    let narrow = broaden_nmr(
        &[(0., 1)],
        &NmrSpectrumOptions {
            fwhm_ppm: 1e-7,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(narrow.spacing_ppm < 1e-9);
    let area: f64 = narrow.intensity[0]
        .windows(2)
        .map(|v| 0.5 * (v[0] + v[1]) * narrow.spacing_ppm)
        .sum();
    assert!((area - 2. * 10.0_f64.atan() / std::f64::consts::PI).abs() < 1e-7);
    for width in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            broaden_nmr(
                &[(0., 1)],
                &NmrSpectrumOptions {
                    fwhm_ppm: width,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}


#[test]
fn lorentzian_far_tails_survive_dimensionless_detuning_overflow() {
    let mut error = 0.0_f64;
    for power in [-600,-1000] {
        let width = 2.0_f64.powi(power);
        let peak = (2.0/std::f64::consts::PI)/width;
        // For |delta| >= 1, the neglected squared half-width is less
        // than 2^-1200 relative, far below binary64 rounding.
        let expected_tail= |d: f64| (width/(2.0*std::f64::consts::PI))/d.powi(2);
        let line=CdLineShape::Lorentzian;
        assert_eq!(line.density(1.0,width),line.density(-1.0,width));
        error=error.max((line.density(0.0,width)/peak-1.0).abs());
        for d in [1.0,-1.0] {
            let tail=line.density(d,width);
            assert!(tail.is_finite() && tail>0.0);
            error=error.max((tail/expected_tail(d)-1.0).abs());
            assert_eq!(CdLineShape::Gaussian.density(d,width),0.0);
        }
        let options=CdBroadening { start:2.0,stop:3.0,points:3,fwhm:width,profile:line };
        let spectrum=broaden_cd(&[(1.0,1.0)],CdAxis::ElectronVolt,&options).unwrap();
        for ((x,density),extinction) in spectrum.grid.into_iter().zip(spectrum.rotatory_density).zip(spectrum.delta_epsilon) {
            assert!(density > 0.0 && extinction.is_finite() && extinction>0.0);
            error=error.max((density/expected_tail(x-1.0)-1.0).abs());
        }
        println!("FWHM 2^{power}: peak {peak:.3e}, tail at 1 {:.3e}",line.density(1.0,width));
    }
    assert!(error < 5.0e-13);
}

#[test]
fn signed_cd_spectra_preserve_the_small_residual_in_all_stick_orders() {
    let strengths=[2.0_f64.powi(40),2.0_f64.powi(-20),-2.0_f64.powi(40)];
    let permutations=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
    let mut error=0.0_f64;
    let mut integral_error=0.0_f64;
    let extinction_factor = 32.0 * std::f64::consts::PI.powi(3) * 6.02214076e-17
        / (3000.0*10.0_f64.ln()*6.62607015e-27*2.99792458e10);
    for profile in [CdLineShape::Gaussian,CdLineShape::Lorentzian] {
        let options=CdBroadening {start:2.0,stop:4.0,points:129,fwhm:0.25,profile};
        let exact = |x: f64| {
            let half = 0.125_f64;
            let distance = x-3.0;
            let shape = match profile {
                CdLineShape::Gaussian => {
                    let sd = half/(2.0*2.0_f64.ln()).sqrt();
                    (-distance*distance/(2.0*sd*sd)).exp()/(sd*std::f64::consts::TAU.sqrt())
                }
                CdLineShape::Lorentzian => half/(std::f64::consts::PI*(distance*distance+half*half)),
            };
            strengths[1]*shape
        };
        for order in permutations {
            let sticks=order.map(|i| (3.0,strengths[i]));
            let spectrum=broaden_cd(&sticks,CdAxis::ElectronVolt,&options).unwrap();
            let mut areas=[0.0_f64;2];
            for (i,((&x,&value),&extinction)) in spectrum.grid.iter().zip(&spectrum.rotatory_density)
                .zip(&spectrum.delta_epsilon).enumerate()
            {
                let reference=exact(x);
                let epsilon=extinction_factor*x*reference;
                error=error.max((value/reference-1.0).abs()).max((extinction/epsilon-1.0).abs());
                assert!(value>0.0);
                let weight=if i==0 || i==128 {0.5} else {1.0};
                areas[0]+=weight*value/64.0;
                areas[1]+=weight*reference/64.0;
            }
            integral_error=integral_error.max((areas[0]/areas[1]-1.0).abs());
        }
        println!("{} signed CD, independent peak {:.12e}",profile.name(),exact(3.0));
    }
    println!("signed CD pointwise error {error:.3e}, area {integral_error:.3e}");
    assert!(error < 2.0e-12 && integral_error < 2.0e-12);
}


#[test]
fn nmr_grid_detects_collapsed_absolute_coordinates() {
    let origin = 2.0_f64.powi(30);
    let width = 2.0_f64.powi(-24);
    let length = 2.0_f64.powi(-18);
    let options = NmrSpectrumOptions {
        fwhm_ppm:width,start:Some(origin),stop:Some(origin+length),points:Some(2049),
    };
    let ulp = origin.next_up()-origin;
    assert_eq!(length/ulp+1.0,17.0);
    let rejected = broaden_nmr(&[(origin+0.5*length,1)],&options).unwrap_err();
    let gxtb_rs::GxtbError::InvalidInput(message) = rejected else { panic!("{rejected}") };
    assert!(message.contains("floating-point resolution") && message.contains("nominal spacing"));
    let centered_options = NmrSpectrumOptions { start:Some(0.0),stop:Some(length), ..options };
    let centered = broaden_nmr(&[(0.5*length,1)],&centered_options).unwrap();
    let spacing = width/32.0;
    assert_eq!(centered.grid_ppm.len(),2049);
    assert_eq!(centered.spacing_ppm,spacing);
    assert!(centered.grid_ppm.windows(2).all(|g| g[1]-g[0]==spacing));
    assert_eq!(centered.grid_ppm[1024],0.5*length);
    assert!(centered.intensity[0][1024]>0.0);
    println!("absolute NMR grid 17 representable values for 2049 points; centered spacing {spacing:.12e} ppm");
}
