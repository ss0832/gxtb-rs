// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the angular spin-orbit operator, part 1: **the angular algebra, gated WITHOUT any `ζ`.**
//!
//! `H_SO = Σ_A Σ_l ζ_{A,l} L⃗_{A,l}·S⃗` factorizes into a borrowed radial
//! constant and fixed angular algebra, and the two are gated apart on purpose.
//! Everything here is a consequence of `L⃗·S⃗ = ½(J² − L² − S²)` and holds for
//! every `ζ`, so a later change of `ζ` SCALES these answers without
//! invalidating any of them — and a reader can tell at a glance which half of
//! the operator is physics and which half is a transplanted number.
//!
//! | gate | what it pins | `ζ`-free? |
//! |---|---|---|
//! | Landé eigenvalues and degeneracies | the whole spectrum, as RATIOS | yes |
//! | `[L⃗·S⃗, J²] = [L⃗·S⃗, J_z] = 0` | that it IS a function of `J²` | yes |
//! | `su(2)`: `[L_a, L_b] = iε L_c`, `L² = l(l+1)` | the complex→real transform | yes |
//! | weighted trace `= 0` | that no level is shifted on average | yes |
//! | **`L⃗` generates the AO rotation** | the BASIS CONVENTION | yes |
//!
//! # The last row is the one that is not automatic
//!
//! Every other gate here is invariant under a unitary change of basis inside a
//! shell. An ordering or phase error in the real harmonics would leave all of
//! them passing and corrupt only the coupling to neighbouring atoms — the same
//! blind spot a winding gate has for a reflection, and the same one a
//! containment gate has for a term that vanishes on its fixture.
//!
//! `the_angular_momentum_generates_the_crate_s_own_ao_rotation` closes it by
//! measuring `L⃗` against the INTEGRAL CODE: rotate a molecule, and its overlap
//! matrix must transform by `D(R) = exp(−iθ n̂·L⃗)` built from these matrices.
//! Nothing inside the angular module can check that, and no rearrangement of
//! the shell basis survives it.

use gxtb_rs::spin::{AngularMomentum, SpinOrbitShell, lande_eigenvalue};

/// `L⃗·S⃗`'s spectrum is the Landé interval rule, and nothing else.
#[test]
fn the_spin_orbit_spectrum_is_the_lande_interval_rule() {
    // (l, [(2j, degeneracy, eigenvalue)])
    let expected: [(usize, [(usize, usize, f64); 2]); 3] = [
        (1, [(3, 4, 0.5), (1, 2, -1.0)]),
        (2, [(5, 6, 1.0), (3, 4, -1.5)]),
        (3, [(7, 8, 1.5), (5, 6, -2.0)]),
    ];
    for (l, levels) in expected {
        let shell = SpinOrbitShell::new(l).expect("L.S");
        let values = shell.eigenvalues().expect("eigenvalues");
        assert_eq!(
            values.len(),
            shell.dimension(),
            "l = {l}: the spinor shell has {} functions",
            shell.dimension()
        );
        // The closed form, independently of the diagonalization.
        for (two_j, _, value) in levels {
            let closed = lande_eigenvalue(l, two_j);
            assert!(
                (closed - value).abs() <= 1.0e-15,
                "l = {l}, j = {two_j}/2: the closed form gives {closed}, the rule says {value}"
            );
        }
        // Group the measured eigenvalues and compare to the rule.
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for value in &values {
            match groups
                .iter_mut()
                .find(|(v, _)| (v - value).abs() <= 1.0e-10)
            {
                Some((_, count)) => *count += 1,
                None => groups.push((*value, 1)),
            }
        }
        groups.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let trace: f64 = values.iter().sum();
        let ratio = groups[0].0 / groups[1].0;
        let expected_ratio = levels[0].2 / levels[1].2;
        println!(
            "[the angular spin-orbit operator] l = {l}: L.S eigenvalues (units of zeta) {:?}; ratio {ratio:.15} vs the \
             rule's {expected_ratio:.15}; weighted trace {trace:.3e}",
            groups
        );
        assert_eq!(
            groups.len(),
            2,
            "l = {l}: a shell splits into exactly TWO levels, j = l ± 1/2; got {groups:?}"
        );
        for (index, (two_j, degeneracy, value)) in levels.iter().enumerate() {
            assert_eq!(
                groups[index].1, *degeneracy,
                "l = {l}, j = {two_j}/2: degeneracy must be 2j+1 = {degeneracy}, got {}",
                groups[index].1
            );
            assert!(
                (groups[index].0 - value).abs() <= 1.0e-13,
                "l = {l}, j = {two_j}/2: eigenvalue {} against the rule's {value}",
                groups[index].0
            );
        }
        // The RATIO is the part no zeta can move, so it is asserted tighter
        // than the values themselves.
        assert!(
            (ratio - expected_ratio).abs() <= 1.0e-13,
            "l = {l}: the level-spacing ratio is {ratio}, not the rule's {expected_ratio}. \
             This ratio is fixed by j alone -- no choice of zeta can move it, so a \
             disagreement here is an algebra error and not a parameter question"
        );
        // Sum_j (2j+1) * value = 0: spin-orbit coupling shifts no level on
        // average, which is why it is a SPLITTING and not an offset.
        assert!(
            trace.abs() <= 1.0e-13,
            "l = {l}: the weighted trace of L.S is {trace:.3e}, not zero"
        );
    }
}

/// `L⃗·S⃗ = ½(J² − L² − S²)` is a function of `J²`, so it commutes with `J²`
/// and `J_z` exactly.
#[test]
fn the_spin_orbit_operator_commutes_with_the_total_angular_momentum() {
    for l in 1..=3 {
        let shell = SpinOrbitShell::new(l).expect("L.S");
        let defect = shell.commutator_defect().expect("commutators");
        println!(
            "[the angular spin-orbit operator] l = {l}: max(|[L.S, J^2]|, |[L.S, J_z]|) = {defect:.3e}"
        );
        assert!(
            defect <= 1.0e-13,
            "l = {l}: L.S must commute with J^2 and J_z to machine precision; the worst \
             commutator is {defect:.3e}"
        );
    }
}

/// The complex→real transformation is self-checking: a wrong one breaks the
/// `su(2)` algebra, a merely unconventional one does not.
#[test]
fn the_angular_momentum_satisfies_its_own_algebra() {
    for l in 0..=gxtb_rs::spin::MAX_ANGULAR_MOMENTUM {
        let angular = AngularMomentum::new(l).expect("L");
        let algebra = angular.algebra_defect();
        let casimir = angular.casimir_defect();
        let hermiticity = angular.hermiticity_defect();
        println!(
            "[the angular spin-orbit operator] l = {l}: |[L_a, L_b] - i eps L_c| = {algebra:.3e}, |L^2 - l(l+1)| = \
             {casimir:.3e}, |L - L^H| = {hermiticity:.3e}"
        );
        assert!(
            algebra <= 1.0e-13,
            "l = {l}: the su(2) algebra is violated by {algebra:.3e}"
        );
        assert!(
            casimir <= 1.0e-13,
            "l = {l}: L^2 is not l(l+1) by {casimir:.3e}"
        );
        assert!(
            hermiticity <= 1.0e-15,
            "l = {l}: L is not Hermitian by {hermiticity:.3e}"
        );
    }
    // Non-vacuity: an s shell has L = 0 and would pass every line above, so
    // the p shell is asserted to be genuinely non-zero.
    let p = AngularMomentum::new(1).expect("L");
    let scale = (0..3)
        .flat_map(|axis| (0..3).flat_map(move |row| (0..3).map(move |col| (axis, row, col))))
        .fold(0.0f64, |acc, (axis, row, col)| {
            acc.max(p.components[axis][(row, col)].norm())
        });
    assert!(
        (scale - 1.0).abs() <= 1.0e-13,
        "the p shell's L has largest element {scale}, not 1; an all-zero L would satisfy \
         every algebra gate above"
    );
}

/// A shell beyond what the module builds is a typed refusal, not a zero block.
#[test]
fn a_shell_beyond_the_supported_angular_momentum_is_refused_by_name() {
    let error = AngularMomentum::new(gxtb_rs::spin::MAX_ANGULAR_MOMENTUM + 1)
        .expect_err("an unsupported shell must be refused");
    let (feature, stage) = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => (feature.clone(), stage.clone()),
        other => panic!("the refusal must be a TYPED deferral, got {other:?}"),
    };
    println!("[the angular spin-orbit operator] unsupported shell: {stage}");
    assert!(
        stage.starts_with("the angular spin-orbit operator"),
        "the stage must be named: {stage}"
    );
    assert!(
        feature.contains("ZERO block"),
        "the refusal must say why a zero block would be worse than a refusal: {feature}"
    );
}

/// **The gate that is not automatic.** Everything above is invariant under a
/// unitary change of basis INSIDE a shell, so an ordering or phase error in
/// the real harmonics leaves every one of them passing and corrupts only the
/// coupling between atoms. This one measures `L⃗` against the INTEGRAL CODE.
///
/// `L⃗` generates rotations: rotating a molecule rotates its AO basis by
/// `D(R) = exp(−i θ n̂·L⃗)` shell by shell, so the overlap of the ROTATED
/// geometry must equal `D(R)ᴴ S D(R)` of the original. `S` comes from the
/// production integral code and `D` from `spin::angular`; nothing inside the
/// angular module can check the two agree, and no rearrangement of the shell
/// basis survives it.
#[test]
fn the_angular_momentum_generates_the_crate_s_own_ao_rotation() {
    use gxtb_rs::calculator::GxtbCalculator;
    use gxtb_rs::integrals::GeneratedScfOptions;
    use gxtb_rs::molecule::{Atom, Molecule};
    use gxtb_rs::parameters::ParameterStore;

    // A molecule with p AND d shells and no symmetry that could hide a
    // convention error: an off-axis H around a heavier centre.
    // TWO sulfurs, so the d-d block is genuinely OFF-SITE.
    //
    // DO NOT reduce this to one d centre. With a single one the (2, 2) block
    // IS the on-site overlap, which is proportional to the identity and
    // therefore invariant under ANY unitary D: it passed at 1.185e-15 while
    // the convention was wrong by 5.595e-1 everywhere else. That is the
    // cleanest example of a vacuously passing gate this project has produced,
    // and the second sulfur is what makes the d block able to fail at all.
    let atoms = vec![
        Atom {
            atomic_number: 16,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 16,
            position: [3.72, 0.41, -0.25],
        },
        Atom {
            atomic_number: 1,
            position: [1.81, 1.37, 1.53],
        },
        Atom {
            atomic_number: 8,
            position: [-0.91, 1.44, -0.62],
        },
    ];
    let axis = [0.31_f64, -0.72, 0.62];
    let angle = 0.7_f64;
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    // Rodrigues: R v = v cos + (n x v) sin + n (n.v)(1 - cos).
    let rotate = |v: [f64; 3]| -> [f64; 3] {
        let (c, s) = (angle.cos(), angle.sin());
        let ndotv = unit[0] * v[0] + unit[1] * v[1] + unit[2] * v[2];
        let ncrossv = [
            unit[1] * v[2] - unit[2] * v[1],
            unit[2] * v[0] - unit[0] * v[2],
            unit[0] * v[1] - unit[1] * v[0],
        ];
        [
            v[0] * c + ncrossv[0] * s + unit[0] * ndotv * (1.0 - c),
            v[1] * c + ncrossv[1] * s + unit[1] * ndotv * (1.0 - c),
            v[2] * c + ncrossv[2] * s + unit[2] * ndotv * (1.0 - c),
        ]
    };
    let turned: Vec<Atom> = atoms
        .iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: rotate(atom.position),
        })
        .collect();

    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let options = GeneratedScfOptions::default();
    let plain = calculator
        .generate_scf_state(&Molecule::new(atoms, 0).expect("molecule"), options.clone())
        .expect("SCF");
    let spun = calculator
        .generate_scf_state(
            &Molecule::new(turned, 0).expect("rotated molecule"),
            options,
        )
        .expect("rotated SCF");

    let overlap = plain.scc_potential.overlap_matrix().clone();
    let rotated_overlap = spun.scc_potential.overlap_matrix().clone();
    let momenta = plain.scc_potential.ao_angular_momenta();
    let shells = plain.scc_potential.ao_shell_indices().to_vec();
    let n = overlap.nrows();
    assert_eq!(momenta.len(), n, "one angular momentum per AO");
    assert_eq!(
        plain.scc_potential.ao_angular_momenta(),
        spun.scc_potential.ao_angular_momenta(),
        "rotating a molecule must not change its basis structure"
    );

    // D(R), block diagonal over SHELLS. The AOs of a shell are contiguous and
    // ordered m = -l..+l, which is asserted here rather than assumed.
    let mut best = f64::INFINITY;
    let mut best_sense = 0.0f64;
    let mut scale = 0.0f64;
    let mut highest = 0usize;
    for sense in [-1.0f64, 1.0] {
        let mut wigner = faer::mat::Mat::<faer::c64>::zeros(n, n);
        let mut mu = 0usize;
        highest = 0usize;
        while mu < n {
            let l = momenta[mu];
            let shell = shells[mu];
            let size = 2 * l + 1;
            assert!(
                mu + size <= n,
                "shell {shell} (l = {l}) runs past the basis"
            );
            for offset in 0..size {
                assert_eq!(
                    shells[mu + offset],
                    shell,
                    "the {size} AOs of shell {shell} must be CONTIGUOUS; AO {} belongs to shell {}",
                    mu + offset,
                    shells[mu + offset]
                );
            }
            highest = highest.max(l);
            let block = AngularMomentum::new(l)
                .expect("L")
                .wigner(unit, sense * angle)
                .expect("Wigner matrix");
            // `sense = -1` is the FALSIFIER and stays here permanently: the same
            // matrix with the rotation inverted, which must NOT reproduce the
            // integral code. Resolving the sign question did not make it
            // redundant -- a gate that cannot fail is not a gate.
            for row in 0..size {
                for col in 0..size {
                    wigner[(mu + row, mu + col)] = block[(row, col)];
                }
            }
            mu += size;
        }

        // S(R g) =?= D^H S(g) D
        let mut worst = 0.0f64;
        scale = 0.0f64;
        // Per (l_row, l_col) block, so a failure LOCALIZES to a shell instead of
        // being one number over the whole basis.
        let mut per_block = [[0.0f64; 4]; 4];
        for row in 0..n {
            for col in 0..n {
                let mut value = faer::c64::new(0.0, 0.0);
                for a in 0..n {
                    if wigner[(a, row)] == faer::c64::new(0.0, 0.0) {
                        continue;
                    }
                    let mut inner = faer::c64::new(0.0, 0.0);
                    for b in 0..n {
                        inner += faer::c64::new(overlap[(a, b)], 0.0) * wigner[(b, col)];
                    }
                    value += wigner[(a, row)].conj() * inner;
                }
                let reference = rotated_overlap[(row, col)];
                scale = scale.max(reference.abs());
                let defect = (value - faer::c64::new(reference, 0.0)).norm();
                worst = worst.max(defect);
                per_block[momenta[row]][momenta[col]] =
                    per_block[momenta[row]][momenta[col]].max(defect);
            }
        }
        for lr in 0..=highest {
            for lc in 0..=highest {
                println!(
                    "[the angular spin-orbit operator] sense {sense:+}: block (l = {lr}, l = {lc}): worst defect {:.3e}",
                    per_block[lr][lc]
                );
            }
        }
        if sense > 0.0 {
            best = worst;
        } else {
            best_sense = worst;
        }
    }
    // `sense = +1` is `AngularMomentum::wigner`'s own convention; `sense = -1`
    // inverts it. The WRONG one is asserted to FAIL, so this gate cannot pass
    // by being insensitive.
    let worst = best;
    let inverted = best_sense;
    println!(
        "[the angular spin-orbit operator] wigner's own sense: worst {worst:.3e}; the INVERTED sense: worst \
         {inverted:.3e} (the falsifier -- a gate that passed both would be measuring \
         nothing)"
    );
    assert!(
        inverted > 1.0e-3,
        "inverting the rotation sense still agrees to {inverted:.3e}, so this gate is not \
         sensitive to the convention it exists to pin"
    );
    println!(
        "[the angular spin-orbit operator] AO rotation generator [{n} AOs, shells to l = {highest}, axis \
         [{:.4}, {:.4}, {:.4}], angle {angle}]: worst |D^H S D - S(rotated)| = {worst:.3e} on \
         a scale of {scale:.3e}",
        unit[0], unit[1], unit[2]
    );
    assert!(
        highest >= 2,
        "the fixture must carry a d shell (highest l = {highest}); a convention error in d \
         would otherwise go unmeasured"
    );
    assert!(
        worst <= 1.0e-10 * scale.max(1.0),
        "the L built by spin::angular does NOT generate the rotation of the crate's own AO \
         basis: worst |D^H S D - S(rotated)| = {worst:.3e} on a scale of {scale:.3e}. Every \
         other gate in this file is invariant under a change of basis inside a shell and \
         would pass with the real harmonics ordered or phased differently; this one is what \
         ties the operator to the basis it will be contracted with"
    );
}

/// DIAGNOSTIC, and a permanent record: read the p shell's real-harmonic
/// ordering and sign straight off the PRODUCTION overlap.
///
/// The overlap of a distant `s` function with the `p` shell of another atom is
/// proportional to the unit vector between them, component by component:
/// `⟨s_B | p_{A,i}⟩ ∝ (R_B − R_A)_i`. So placing one `s` atom along each
/// Cartesian axis in turn reads the convention off the integral code directly,
/// with no assumption about it.
#[test]
fn the_p_shell_ordering_is_read_off_the_production_overlap() {
    use gxtb_rs::calculator::GxtbCalculator;
    use gxtb_rs::integrals::GeneratedScfOptions;
    use gxtb_rs::molecule::{Atom, Molecule};
    use gxtb_rs::parameters::ParameterStore;

    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut rows = [[0.0f64; 3]; 3];
    for (axis, label) in ["x", "y", "z"].iter().enumerate() {
        let mut position = [0.0f64; 3];
        position[axis] = 3.4;
        // Carbon carries s and p; hydrogen is s only, so the s-p block is
        // unambiguous.
        let atoms = vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position,
            },
        ];
        let state = calculator
            .generate_scf_state(
                &Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("molecule"),
                GeneratedScfOptions::default(),
            )
            .expect("SCF");
        let overlap = state.scc_potential.overlap_matrix();
        let momenta = state.scc_potential.ao_angular_momenta();
        // The carbon p shell: the first run of three l = 1 AOs.
        let start = momenta
            .iter()
            .position(|&l| l == 1)
            .expect("the fixture must carry a p shell");
        // The hydrogen s AO: the LAST l = 0 function.
        let s_ao = momenta
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l == 0)
            .map(|(index, _)| index)
            .next_back()
            .expect("an s function");
        for offset in 0..3 {
            rows[axis][offset] = overlap[(s_ao, start + offset)];
        }
        println!(
            "[the angular spin-orbit operator PROBE] H along {label}: <s | p_0,p_1,p_2> = [{:+.6}, {:+.6}, {:+.6}]",
            rows[axis][0], rows[axis][1], rows[axis][2]
        );
    }
    // Which p index responds to which Cartesian axis, and with what sign.
    let mut mapping = Vec::new();
    for offset in 0..3 {
        let (axis, value) = (0..3)
            .map(|axis| (axis, rows[axis][offset]))
            .max_by(|a, b| {
                a.1.abs()
                    .partial_cmp(&b.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("a maximum");
        mapping.push((offset, ["x", "y", "z"][axis], value.signum()));
    }
    println!(
        "[the angular spin-orbit operator PROBE] p AO index -> Cartesian axis (sign): {mapping:?}"
    );
    // Off-axis elements must vanish: the p shell is a clean vector.
    let mut leak = 0.0f64;
    for (offset, axis_name, _) in &mapping {
        let axis = ["x", "y", "z"].iter().position(|n| n == axis_name).unwrap();
        for other in 0..3 {
            if other != axis {
                leak = leak.max(rows[other][*offset].abs());
            }
        }
    }
    println!("[the angular spin-orbit operator PROBE] worst off-axis <s|p> leakage = {leak:.3e}");
    assert!(
        leak <= 1.0e-12,
        "the p shell does not transform as a clean Cartesian vector in this basis \
         (worst off-axis overlap {leak:.3e}); the ordering read above is not meaningful"
    );
}

/// **Resolving the rotation-sense question, in closed form at `l = 1`.**
///
/// No molecule, no SCF, no integrals: once the `p` ordering is known — and
/// `the_p_shell_ordering_is_read_off_the_production_overlap` reads it off the
/// production overlap as `(p_y, p_z, p_x)` for `m = −1, 0, +1` with positive
/// Cartesian signs and zero leakage — the ACTIVE rotation of a `p` function is
/// fully determined and can be checked against plain geometry.
///
/// A real `p` combination `f = Σ_a c_a φ_a` is `f(r) = v·r` with `v` the
/// Cartesian vector whose components are `c` reordered. Rotating the function
/// actively, `(𝓡f)(r) = f(R⁻¹r) = (Rv)·r`, so the coefficient vector must go
/// to the GEOMETRICALLY rotated `Rv`. Exactly one of `exp(±iθ n̂·L⃗)` does that,
/// and which one settles the sign of the ACTIVE transformation independently
/// of how any similarity transform is later written.
#[test]
fn the_active_rotation_of_a_p_function_is_plain_geometry() {
    // The ordering the production overlap gave: basis index -> Cartesian axis.
    // 0 -> y, 1 -> z, 2 -> x.
    const AXIS_OF_INDEX: [usize; 3] = [1, 2, 0];
    let angular = AngularMomentum::new(1).expect("L");

    let axis = [0.37_f64, 0.55, -0.75];
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let angle = 0.83_f64;
    let v = [0.31_f64, -0.62, 0.78];

    // Geometry, with nothing to choose: Rodrigues' active rotation.
    let (c, s) = (angle.cos(), angle.sin());
    let ndotv = unit[0] * v[0] + unit[1] * v[1] + unit[2] * v[2];
    let ncrossv = [
        unit[1] * v[2] - unit[2] * v[1],
        unit[2] * v[0] - unit[0] * v[2],
        unit[0] * v[1] - unit[1] * v[0],
    ];
    let rotated = [
        v[0] * c + ncrossv[0] * s + unit[0] * ndotv * (1.0 - c),
        v[1] * c + ncrossv[1] * s + unit[1] * ndotv * (1.0 - c),
        v[2] * c + ncrossv[2] * s + unit[2] * ndotv * (1.0 - c),
    ];

    // The same vectors as coefficient triples in the basis order.
    let coefficients = |w: [f64; 3]| -> [f64; 3] {
        [
            w[AXIS_OF_INDEX[0]],
            w[AXIS_OF_INDEX[1]],
            w[AXIS_OF_INDEX[2]],
        ]
    };
    let before = coefficients(v);
    let expected = coefficients(rotated);

    // `wigner(n, +angle)` is `exp(+i angle n.L)`; `wigner(n, -angle)` is the
    // other sense. Apply each to the coefficient vector.
    let mut residual = [0.0f64; 2];
    let mut applied = [[0.0f64; 3]; 2];
    for (slot, sense) in [1.0f64, -1.0].iter().enumerate() {
        let matrix = angular.wigner(unit, sense * angle).expect("Wigner");
        let mut worst_imaginary = 0.0f64;
        for row in 0..3 {
            let mut value = faer::c64::new(0.0, 0.0);
            for col in 0..3 {
                value += matrix[(row, col)] * faer::c64::new(before[col], 0.0);
            }
            worst_imaginary = worst_imaginary.max(value.im.abs());
            applied[slot][row] = value.re;
            residual[slot] = residual[slot].max((value.re - expected[row]).abs());
        }
        // A real rotation of real harmonics is a REAL matrix; anything else
        // would mean the transform itself is wrong, not just its sign.
        assert!(
            worst_imaginary <= 1.0e-14,
            "the rotation of a REAL p triplet produced an imaginary part {worst_imaginary:.3e}"
        );
    }
    println!(
        "[the angular spin-orbit operator SIGN] geometry R v = [{:+.9}, {:+.9}, {:+.9}] -> coefficients \
         [{:+.9}, {:+.9}, {:+.9}]",
        rotated[0], rotated[1], rotated[2], expected[0], expected[1], expected[2]
    );
    println!(
        "[the angular spin-orbit operator SIGN] exp(+i theta n.L) c = [{:+.9}, {:+.9}, {:+.9}]  residual {:.3e}",
        applied[0][0], applied[0][1], applied[0][2], residual[0]
    );
    println!(
        "[the angular spin-orbit operator SIGN] exp(-i theta n.L) c = [{:+.9}, {:+.9}, {:+.9}]  residual {:.3e}",
        applied[1][0], applied[1][1], applied[1][2], residual[1]
    );
    let active_is_plus = residual[0] < residual[1];
    println!(
        "[the angular spin-orbit operator SIGN] the ACTIVE rotation of a basis function is exp({} i theta n.L)",
        if active_is_plus { "+" } else { "-" }
    );
    // Exactly one must work, or the test has settled nothing.
    let (winner, loser) = if active_is_plus {
        (residual[0], residual[1])
    } else {
        (residual[1], residual[0])
    };
    assert!(
        winner <= 1.0e-14,
        "NEITHER sense reproduces the geometrically rotated vector (best residual \
         {winner:.3e}). That would falsify more than the sign: it would mean L itself, or \
         the real-harmonic transform, or the p ordering read off the overlap, is wrong"
    );
    assert!(
        loser > 1.0e-3,
        "BOTH senses reproduce the geometric rotation (worst residual {loser:.3e}), so this \
         test distinguishes nothing"
    );
}

// ---------------------------------------------------------------------------
// the angular spin-orbit operator, part 2: the DERIVED zeta, and what it is and is not
// ---------------------------------------------------------------------------

/// Slater's rules, checked by WORKING THE RULE rather than by recalling a
/// table of its results.
///
/// The rule, for an electron in an `(ns, np)` group: `0.35` from each other
/// electron in the same group (`0.30` in `1s`), `0.85` from each electron with
/// principal quantum number `n − 1`, `1.00` from each with `n − 2` or lower.
/// Each case below writes out the arithmetic that rule produces, so the
/// expected number is DERIVED in the test and not remembered.
#[test]
fn slaters_rules_reproduce_the_arithmetic_of_the_rule() {
    use gxtb_rs::spin::slater_effective_charge;

    // (Z, n, l, expected, the arithmetic that gives it)
    let cases: [(usize, usize, usize, f64, &str); 6] = [
        // H 1s^1: the only electron, nothing to screen it.
        (1, 1, 0, 1.0, "1 - 0"),
        // He 1s^2: one OTHER electron in 1s, screening 0.30.
        (2, 1, 0, 2.0 - 0.30, "2 - 0.30"),
        // Li 1s^2 2s^1: the 2s electron sees two n-1 electrons at 0.85.
        (3, 2, 0, 3.0 - 2.0 * 0.85, "3 - 2(0.85)"),
        // C 1s^2 2s^2 2p^2: the (2s,2p) group holds 4, so 3 others at 0.35,
        // plus two 1s at 0.85.
        (
            6,
            2,
            1,
            6.0 - 3.0 * 0.35 - 2.0 * 0.85,
            "6 - 3(0.35) - 2(0.85)",
        ),
        // F: (2s,2p) holds 7 -> 6 others.
        (
            9,
            2,
            1,
            9.0 - 6.0 * 0.35 - 2.0 * 0.85,
            "9 - 6(0.35) - 2(0.85)",
        ),
        // Na 3s: (3s) holds 1 -> no same-group screening; eight n-1 at 0.85;
        // two n-2 at 1.00.
        (11, 3, 0, 11.0 - 8.0 * 0.85 - 2.0, "11 - 8(0.85) - 2(1.00)"),
    ];
    for (z, n, l, expected, arithmetic) in cases {
        let measured = slater_effective_charge(z, n, l).expect("Slater Z_eff");
        println!(
            "[the angular spin-orbit operator ZETA] Z = {z}, n = {n}, l = {l}: Z_eff = {measured:.6} (rule: {arithmetic} \
             = {expected:.6})"
        );
        assert!(
            (measured - expected).abs() <= 1.0e-12,
            "Z = {z}, n = {n}, l = {l}: the implementation gives {measured}, the rule's own \
             arithmetic ({arithmetic}) gives {expected}"
        );
    }
}

/// `d` and `f` screen differently — everything to the LEFT screens fully —
/// and that branch is worked out here too.
#[test]
fn the_d_branch_of_slaters_rules_screens_everything_to_its_left() {
    use gxtb_rs::spin::slater_effective_charge;

    // Fe, Z = 26. Madelung WITHOUT the anomalies:
    //   1s2 2s2 2p6 3s2 3p6 4s2 3d6
    // The 3d group holds 6, so 5 others at 0.35; everything to the LEFT of
    // [3d] is [1s][2s2p][3s3p] = 2 + 8 + 8 = 18 electrons at 1.00. The 4s
    // group is to the RIGHT and screens nothing.
    let expected = 26.0 - 5.0 * 0.35 - 18.0;
    let measured = slater_effective_charge(26, 3, 2).expect("Fe 3d");
    println!(
        "[the angular spin-orbit operator ZETA] Fe 3d: Z_eff = {measured:.6} (rule: 26 - 5(0.35) - 18(1.00) = \
         {expected:.6})"
    );
    assert!(
        (measured - expected).abs() <= 1.0e-12,
        "Fe 3d: {measured} against the rule's {expected}. The d branch screens EVERYTHING to \
         its left at 1.00 and nothing to its right, which is what distinguishes it from the \
         (ns, np) branch"
    );
}

#[test]
fn the_zeta_model_refuses_per_element_rather_than_extrapolating() {
    use gxtb_rs::spin::{period, rejected_slater_zeta, slater_effective_charge};

    // Beyond the periodic table this module knows.
    let error = period(119).expect_err("Z = 119 must be refused");
    let (feature, stage) = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => (feature.clone(), stage.clone()),
        other => panic!("expected a typed deferral, got {other:?}"),
    };
    println!("[the angular spin-orbit operator ZETA] Z = 119: {feature}");
    assert!(
        stage.starts_with("the angular spin-orbit operator"),
        "the stage must be named: {stage}"
    );
    assert!(
        feature.contains("118"),
        "the refusal must say where the table ends: {feature}"
    );

    // An EMPTY f shell: occupied f is period - 2, empty f could be that or the
    // next, and guessing would put a made-up n into zeta.
    let error = rejected_slater_zeta(16, 3, 0.0).expect_err("an empty f shell is refused");
    let feature = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, .. } => feature.clone(),
        other => panic!("expected a typed deferral, got {other:?}"),
    };
    println!("[the angular spin-orbit operator ZETA] empty f shell: {feature}");
    assert!(
        feature.contains("EMPTY f shell"),
        "the refusal must name what it cannot place: {feature}"
    );

    // A shell the neutral atom does not occupy at all: the rules screen an
    // electron IN a shell, and there is none.
    let error = slater_effective_charge(6, 3, 2).expect_err("carbon has no 3d electron");
    let feature = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, .. } => feature.clone(),
        other => panic!("expected a typed deferral, got {other:?}"),
    };
    println!("[the angular spin-orbit operator ZETA] C 3d: {feature}");
    assert!(
        feature.contains("per-element refusal, not a blanket one"),
        "the refusal must say it is per-element: {feature}"
    );
}

/// **The falsifier that keeps a rejected model rejected.**
///
/// Screened-hydrogenic `ζ` with Slater's `Z_eff` was built, gated and measured
/// to FAIL: it gives `F 22.073 meV` against `Cl 12.385 meV`, decreasing down a
/// group where the real trend rises steeply. The reason is physical — Slater's
/// `Z_eff` is a VALENCE-region screening while `ζ ∝ ⟨1/r³⟩` is CORE-dominated,
/// so `Z_eff` grows slowly while `n³` grows fast.
///
/// This test ASSERTS THE FAILURE. If someone reintroduces Slater `ζ` as a
/// default — or "fixes" it so the trend comes out right without saying what
/// changed — this test breaks and forces the question to be re-read. A
/// rejection that is not gated is a comment, and comments go out of date.
#[test]
fn the_slater_zeta_model_stays_rejected_and_this_test_says_why() {
    use gxtb_rs::spin::{SLATER_ZETA_REJECTION, rejected_slater_zeta, slater_effective_charge};

    println!("[the angular spin-orbit operator ZETA] {SLATER_ZETA_REJECTION}");
    // The hand-checked Z_eff values behind the failure (the arithmetic is in
    // `slaters_rules_reproduce_the_arithmetic_of_the_rule`).
    let fluorine_charge = slater_effective_charge(9, 2, 1).expect("F 2p Z_eff");
    let chlorine_charge = slater_effective_charge(17, 3, 1).expect("Cl 3p Z_eff");
    println!(
        "[the angular spin-orbit operator ZETA] Z_eff: F 2p = {fluorine_charge:.4}, Cl 3p = {chlorine_charge:.4} (grows \
         slowly) against n^3 = 8, 27 (grows fast)"
    );
    assert!(
        (fluorine_charge - 5.20).abs() <= 1.0e-12,
        "F 2p Z_eff is {fluorine_charge}, not the rule's 9 - 6(0.35) - 2(0.85) = 5.20"
    );
    assert!(
        (chlorine_charge - 6.10).abs() <= 1.0e-12,
        "Cl 3p Z_eff is {chlorine_charge}, not the rule's 17 - 6(0.35) - 8(0.85) - 2(1.00) \
         = 6.10"
    );

    let fluorine = rejected_slater_zeta(9, 1, 5.0).expect("F zeta");
    let chlorine = rejected_slater_zeta(17, 1, 5.0).expect("Cl zeta");
    let bromine = rejected_slater_zeta(35, 1, 5.0).expect("Br zeta");
    let mev = 27211.386245988;
    println!(
        "[the angular spin-orbit operator ZETA] rejected Slater zeta: F {:.3} meV, Cl {:.3} meV, Br {:.3} meV",
        fluorine * mev,
        chlorine * mev,
        bromine * mev
    );
    assert!(
        chlorine < fluorine,
        "Slater zeta no longer DECREASES from F ({:.3} meV) to Cl ({:.3} meV). That decrease \
         is the measured reason this model is rejected and zeta is a required input. If the \
         model changed, the rejection has to be re-argued -- not quietly un-asserted",
        fluorine * mev,
        chlorine * mev
    );
    // And the growth it would need in order to be usable is nowhere near.
    let span = bromine / fluorine;
    assert!(
        span < 2.0,
        "Slater zeta now grows by {span:.2} from F to Br. The rejection rested on it being \
         flat-to-decreasing; a model that grows has to be re-measured against the real trend \
         before it can be accepted"
    );
}

/// `ζ` is a REQUIRED INPUT. No table, no spin–orbit coupling — and the refusal
/// names the element and shell rather than defaulting to anything.
#[test]
fn a_missing_zeta_is_refused_per_element_and_never_defaulted() {
    use gxtb_rs::spin::{SpinOrbitParameters, ZetaModel};
    use std::collections::BTreeMap;

    // A table that covers chlorine but not bromine.
    let mut values = BTreeMap::new();
    values.insert((17usize, 1usize), 3.0e-3);
    let model = ZetaModel::Supplied {
        values,
        provenance: "worked example: a hand-entered value, not a real table".to_string(),
    };
    let shells = [(17usize, 1usize, 5.0f64), (35, 1, 5.0)];
    let error = SpinOrbitParameters::resolve(&model, &shells)
        .expect_err("the uncovered element must be refused");
    let (feature, stage) = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => (feature.clone(), stage.clone()),
        other => panic!("expected a typed deferral, got {other:?}"),
    };
    println!("[the angular spin-orbit operator ZETA] missing entry: {feature}");
    assert!(
        stage.starts_with("the angular spin-orbit operator"),
        "the stage must be named: {stage}"
    );
    assert!(
        feature.contains("Z = 35"),
        "the refusal must name the ELEMENT it lacks: {feature}"
    );
    assert!(
        feature.contains("PER-ELEMENT refusal"),
        "the refusal must say it is per-element, not blanket: {feature}"
    );
    assert!(
        feature.contains("does not invent one"),
        "the refusal must say why there is no default: {feature}"
    );

    // With the element covered, it resolves -- and s shells need no zeta.
    let mut values = BTreeMap::new();
    values.insert((17usize, 1usize), 3.0e-3);
    let model = ZetaModel::Supplied {
        values,
        provenance: "worked example".to_string(),
    };
    let resolved = SpinOrbitParameters::resolve(&model, &[(17, 0, 2.0), (17, 1, 5.0)])
        .expect("a covered table resolves");
    assert_eq!(
        resolved.zeta(17, 0).expect("s shell"),
        0.0,
        "L.S vanishes on an s shell"
    );
    assert!((resolved.zeta(17, 1).expect("p shell") - 3.0e-3).abs() <= 1.0e-18);

    // An empty provenance is refused: the string is printed beside every
    // number, and a blank one would make the constant unattributable.
    let model = ZetaModel::Supplied {
        values: BTreeMap::new(),
        provenance: "   ".to_string(),
    };
    let error =
        SpinOrbitParameters::resolve(&model, &[]).expect_err("an empty provenance must be refused");
    assert!(
        error.to_string().contains("PROVENANCE"),
        "the refusal must name what is missing: {error}"
    );
}

/// The unscreened hydrogenic model must be SELECTED, and it must say out loud
/// that its magnitudes are wrong.
#[test]
fn the_unscreened_model_is_opt_in_and_states_its_own_limitation() {
    use gxtb_rs::spin::{SpinOrbitParameters, ZetaModel, ZetaSource};

    let shells = [
        (9usize, 1usize, 5.0f64),
        (17, 1, 5.0),
        (35, 1, 5.0),
        (53, 1, 5.0),
    ];
    let resolved = SpinOrbitParameters::resolve(&ZetaModel::UnscreenedHydrogenic, &shells)
        .expect("the unscreened model resolves");
    assert_eq!(resolved.source(), &ZetaSource::UnscreenedHydrogenic);
    println!(
        "[the angular spin-orbit operator ZETA] provenance: {}",
        resolved.provenance()
    );
    println!(
        "[the angular spin-orbit operator ZETA] limitation: {}",
        resolved.limitation()
    );
    assert!(
        resolved
            .limitation()
            .contains("MAGNITUDES ARE BADLY TOO LARGE"),
        "the unscreened model must say its magnitudes are wrong, in the same breath as its \
         numbers: {}",
        resolved.limitation()
    );
    assert!(
        resolved.limitation().contains("ONLY THE ORDERING"),
        "the limitation must say what IS meaningful: {}",
        resolved.limitation()
    );
    assert!(
        resolved.provenance().contains("selected by name"),
        "the provenance must record that this was opted into: {}",
        resolved.provenance()
    );

    // The ORDERING is the one thing it claims, so it is gated.
    let mev = 27211.386245988;
    let mut previous = 0.0f64;
    for (z, label) in [(9usize, "F"), (17, "Cl"), (35, "Br"), (53, "I")] {
        let zeta = resolved.zeta(z, 1).expect("zeta");
        println!(
            "[the angular spin-orbit operator ZETA] unscreened {label}: {:.1} meV",
            zeta * mev
        );
        assert!(
            zeta > previous,
            "{label} does not exceed the element above it; ORDERING is the only property this \
             model claims, so it is the only one gated"
        );
        previous = zeta;
    }
}

/// the Dzyaloshinskii-Moriya interaction LANDED (`tests/spin_orbit_dmi.rs` carries its gates): the one
/// refusal the driver keeps is the collinear limit, which has no odd part to
/// report, and it is a statement about the INPUT rather than a stage.
#[test]
fn the_dmi_driver_refuses_the_collinear_limit_by_name() {
    use gxtb_rs::calculator::GxtbCalculator;
    use gxtb_rs::integrals::GeneratedScfOptions;
    use gxtb_rs::molecule::{Atom, Molecule};
    use gxtb_rs::parameters::ParameterStore;
    use gxtb_rs::periodic::{Lattice, supercell};
    use gxtb_rs::scf::ScfOptions;
    use gxtb_rs::spin::{
        LabFrameSpiral, NoncollinearExchangeRoute, SpinRotation, SpinSpiral, ZetaModel,
        dzyaloshinskii_moriya,
    };
    let cell = Lattice::new([[4.8, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).expect("cell");
    let primitive = Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        }],
        0,
        2,
    )
    .expect("H chain")
    .with_cell(cell.clone());
    let torus = supercell(&primitive, [4, 1, 1]).expect("supercell");
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut state = calculator
        .generate_scf_state(&torus, GeneratedScfOptions::default())
        .expect("Gamma supercell SCF");
    let request = LabFrameSpiral {
        spiral: SpinSpiral { q_s: [0.0; 3] },
        cone_angle: std::f64::consts::FRAC_PI_2,
        primitive: cell,
        factors: [4, 1, 1],
        global_rotation: SpinRotation::identity(),
        route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    };
    let error = dzyaloshinskii_moriya(
        &mut state,
        &request,
        &ZetaModel::UnscreenedHydrogenic,
        &ScfOptions::default(),
    )
    .expect_err("q_s = 0 has no odd part");
    match &error {
        gxtb_rs::GxtbError::InvalidInput(message) => {
            println!("[the Dzyaloshinskii-Moriya interaction] q_s = 0: {message}");
            assert!(
                message.contains("odd"),
                "the refusal must say why: {message}"
            );
        }
        other => panic!("expected InvalidInput for the collinear limit, got {other:?}"),
    }
}


#[test]
fn an_anisotropic_crystal_field_retains_kramers_pairs_until_a_time_odd_field_is_applied() {
    use faer::{Mat,c64};
    use gxtb_rs::periodic::complex::generalized_hermitian_eigen;
    let crystal = [[-0.25,0.03125,-0.015625],[0.03125,0.125,0.0234375],[-0.015625,0.0234375,0.375]];
    let shell = SpinOrbitShell::new(1).unwrap();
    let spin_sign = |i: usize| if i<3 {1.0} else {-1.0};
    let hamiltonian = |field: f64| Mat::<c64>::from_fn(6,6,|r,c| {
        let confinement = if r/3==c/3 {crystal[r%3][c%3]} else {0.0};
        let zeeman = if r==c {spin_sign(r)*field} else {0.0};
        shell.matrix[(r,c)]*0.0625 + c64::new(confinement+zeeman,0.0)
    });
    let b=2.0_f64.powi(-14);
    let center=hamiltonian(0.0);
    let plus=hamiltonian(b);
    let minus=hamiltonian(-b);
    let mut symmetry_error=0.0_f64;
    for i in 0..6 {
        let reverse_i=(i+3)%6;
        assert_eq!(spin_sign(i)*spin_sign(reverse_i),-1.0);
        for j in 0..6 {
            let reverse_j=(j+3)%6;
            let signs=spin_sign(i)*spin_sign(j);
            for (from,target) in [(&center,&center),(&plus,&minus)] {
                let reversed = from[(reverse_i,reverse_j)].conj()*signs;
                symmetry_error=symmetry_error.max((target[(i,j)]-reversed).norm());
            }
        }
    }
    let diagonalize = |h: &Mat<c64>| generalized_hermitian_eigen(h,&Mat::identity(6,6)).unwrap().values;
    let pairs=diagonalize(&center);
    let mut max_pair_split=0.0_f64;
    for pair in pairs.chunks_exact(2) { max_pair_split=max_pair_split.max((pair[0]-pair[1]).abs()); }
    assert!(pairs[2]-pairs[1]>0.1 && pairs[4]-pairs[3]>0.1);
    let fields=[diagonalize(&plus),diagonalize(&minus)];
    let field_split=fields[0].chunks_exact(2).map(|pair| (pair[1]-pair[0]).abs()).fold(0.0_f64,f64::max);
    let field_invariance=fields[0].iter().zip(&fields[1]).map(|(a,b)| (a-b).abs()).fold(0.0_f64,f64::max);
    assert!(symmetry_error<2.0e-13 && max_pair_split<2.0e-12 && field_invariance<3.0e-12);
    assert!(field_split>1.0e-3*b);
    println!("Kramers symmetry {symmetry_error:.3e}, pair split zero/field {max_pair_split:.3e}/{field_split:.3e} Eh, opposite fields {field_invariance:.3e} Eh");
}
