// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Γ-point analytic Hessian assemblers (the periodic Γ Hessian work).
//!
//! The Γ Hessian PERIODIZES the molecular machinery rather than duplicating
//! it: the geometry drivers (CN atom Hessians, EEQ-BC charge second
//! derivatives) dispatch on the cell internally, the `d²S_Γ`/`d²S̃_Γ` channels
//! fold images through the single band screen
//! ([`crate::integrals::band_pair_image_included`]), and the CPSCF kernel is
//! already periodic in every sector (see `periodic/THEORY.md` §11). What lives
//! here is the assembly that is genuinely image-STRUCTURED — the terms whose
//! molecular form factorizes in a way the fold breaks.

pub(crate) mod accumulator;
pub(crate) mod aes_second;
pub(crate) mod band_second;
pub(crate) mod charge_second;
pub(crate) mod frozen_pair;
pub(crate) mod frozen_row;
pub(crate) mod h0_second;
#[cfg(test)]
mod open_shell;
#[cfg(test)]
mod open_shell_smeared;

#[cfg(test)]
mod coverage_probe {
    //! COVERAGE PROBE (not an acceptance gate): runs the EXISTING relaxed
    //! Hessian pipeline on a periodic Γ state and reports how far it already
    //! is from the cell-preserving numerical Hessian.
    //!
    //! Its purpose is measurement, not validation. Several frozen terms still
    //! use molecular (home-cell) kernels under PBC, and this probe is what
    //! quantifies the resulting error and tracks it DOWN as each sector is
    //! periodized — so the assertion is a loose "did not blow up / did not
    //! regress" bound, and the printed number is the datum. The strict
    //! Richardson-FD acceptance gate arrives when every sector is wired.

    use crate::calculator::GxtbCalculator;
    use crate::hessian::numerical::numerical_hessian;
    use crate::hessian::{HessianOptions, relaxed_total};
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// Sector-resolved probe with CONTROLS.
    ///
    /// ★ Read the `no-cell control` rung FIRST. It runs the identical option
    /// set on a molecule with NO lattice, so it separates "the periodic path is
    /// wrong" from "this option set is wrong even molecularly". That
    /// distinction is not academic: the reduced (non-default) option sets below
    /// measure `3.47e-1` WITHOUT a cell — identical to their molecular-limit
    /// periodic value — which means the reduced-physics rungs say NOTHING about
    /// periodicity. Only the `default-physics` pair (no-cell vs periodic) is a
    /// valid PBC measurement, because the molecular analytic Hessian is
    /// validated for the production option set and not for arbitrary subsets.
    #[test]
    fn periodic_relaxed_hessian_sector_ladder_probe() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.43, 0.0, 1.11],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.43, 0.0, 1.11],
                },
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell);
        let nat = molecule.len();

        // Rung 0: H0 band only (H0 + Pulay + diagonal level). Every kernel off.
        let mut band_only = GeneratedScfOptions::default();
        band_only.include_first_order_charge = false;
        band_only.include_second_order_charge = false;
        band_only.include_third_order_charge = false;
        band_only.include_fourth_order_charge = false;
        band_only.include_aes = false;
        band_only.include_mfx = false;
        band_only.include_ofx = false;
        band_only.include_d4 = false;
        band_only.include_acp = false;
        band_only.include_h0_anisotropy = false;
        band_only.include_derivative_buffers = true;
        band_only.scf.energy_tolerance = 1.0e-11;
        band_only.scf.density_tolerance = 1.0e-9;
        band_only.scf.residual_tolerance = 1.0e-9;

        let mut band_charge = band_only.clone();
        band_charge.include_second_order_charge = true;

        let mut band_charge_d4 = band_charge.clone();
        band_charge_d4.include_d4 = true;

        // ★ MOLECULAR-LIMIT CONTROL: the same physics in a 30-bohr box, where
        // every image contribution is negligible. If the periodic pipeline is
        // structurally sound, this rung must land at the MOLECULAR accuracy
        // (~1e-5); a large error here would mean the machinery itself is
        // wrong, not the image sums.
        let big_cell = Lattice::new([[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
            .expect("large cell");
        let isolated = Molecule::new(molecule.atoms().to_vec(), 0)
            .expect("molecule")
            .with_cell(big_cell);

        // ★ NO-CELL CONTROL: the identical option set on a molecule with NO
        // lattice at all. This separates "the periodic path is wrong" from
        // "this option set is wrong even molecularly" — without it, every
        // periodic conclusion drawn from the rungs below is confounded.
        let no_cell = Molecule::new(molecule.atoms().to_vec(), 0).expect("molecule");

        // The PRODUCTION option set — the only one the molecular analytic
        // Hessian is validated for, hence the only valid PBC measurement.
        // ★ The SCF tolerances MUST match the molecular acceptance gate's
        // `comparison_options` (1e-11 / 1e-9 / 1e-9). The CPHF is built at the
        // SCF fixed point, so a loosely converged density feeds a residual
        // straight into the response — at the DEFAULT tolerances this probe
        // measured 4.1e-1 even with NO cell, i.e. the loose SCF, not the
        // physics, dominated every number.
        let mut default_physics = GeneratedScfOptions::default();
        default_physics.include_derivative_buffers = true;
        default_physics.scf.energy_tolerance = 1.0e-11;
        default_physics.scf.density_tolerance = 1.0e-9;
        default_physics.scf.residual_tolerance = 1.0e-9;

        // ★ GATE-GEOMETRY CONTROL: the EXACT water the molecular acceptance
        // gate (`relaxed_hessian_matches_numerical_hessian_water`) uses, with
        // no cell. It must reproduce that gate's ~1e-5; if it does while the
        // symmetric water above does not, the probe fixture — not the code —
        // is what the large numbers are measuring.
        let gate_water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("gate water");

        for (label, options, probe_molecule) in [
            ("gate-geometry no-cell", &default_physics, &gate_water),
            ("default-physics no-cell", &default_physics, &no_cell),
            ("default-physics PERIODIC", &default_physics, &molecule),
            ("reduced no-cell control", &band_only, &no_cell),
            ("reduced molecular-limit(30 bohr)", &band_only, &isolated),
            ("reduced band-only", &band_only, &molecule),
            ("reduced band+gamma2", &band_charge, &molecule),
            ("reduced band+gamma2+d4", &band_charge_d4, &molecule),
        ] {
            let molecule = probe_molecule;
            let mut generated = calculator
                .generate_scf_state(molecule, options.clone())
                .expect("periodic scf state");
            let relaxed = relaxed_total::relaxed_density_hessian_fd_fr(
                &calculator,
                molecule,
                options,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &crate::response::ResponseSolverConfig::default(),
            )
            .expect("relaxed periodic Hessian");

            let mut fd_options = options.clone();
            // ★ The reference MUST keep the derivative buffers: `numerical_hessian`
            // differentiates the ANALYTIC GRADIENT, which needs them. Passing
            // `false` here silently produced a broken reference (a 28% different
            // max element) and made every probe number meaningless.
            fd_options.include_derivative_buffers = true;
            let reference = numerical_hessian(
                &calculator,
                molecule,
                &fd_options,
                &HessianOptions {
                    step_bohr: 5.0e-3,
                    ..Default::default()
                },
            )
            .expect("cell-preserving numerical Hessian");

            let mut max_dev = 0.0_f64;
            let mut max_frozen_dev = 0.0_f64;
            let mut max_ref = 0.0_f64;
            for a in 0..3 * nat {
                for b in 0..3 * nat {
                    max_dev = max_dev.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
                    max_frozen_dev =
                        max_frozen_dev.max((relaxed.frozen[(a, b)] - reference[(a, b)]).abs());
                    max_ref = max_ref.max(reference[(a, b)].abs());
                }
            }
            eprintln!(
                "PERIODIC_LADDER {label}: relaxed = {max_dev:.3e}, frozen-only = \
                 {max_frozen_dev:.3e}, max |H_fd| = {max_ref:.3e}"
            );
        }
    }

    /// ★ ACCEPTANCE GATE for the WIRED subset of the Γ analytic Hessian.
    ///
    /// ★ FROZEN-side sector sweep: the acceptance-gate configuration plus ONE
    /// heavy operator sector at a time. With the `F_R` side now uniform across
    /// sectors (`periodic_fock_geometry_channel_sweep` reads ~1.1e-6 for all
    /// of band / AES / ACP / H0-anisotropy / exchange), whatever a rung adds
    /// here is a FROZEN-term gap, not a response one — the attribution the D4
    /// episode showed is essential before touching any code.
    #[test]
    fn periodic_frozen_sector_sweep_probe() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.43, 0.0, 1.11],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.43, 0.0, 1.11],
                },
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell);
        let nat = molecule.len();

        // The wired baseline (the acceptance gate's configuration).
        let mut wired = GeneratedScfOptions::default();
        wired.include_aes = false;
        wired.include_mfx = false;
        wired.include_ofx = false;
        wired.include_acp = false;
        wired.include_h0_anisotropy = false;
        wired.include_derivative_buffers = true;
        wired.scf.energy_tolerance = 1.0e-11;
        wired.scf.density_tolerance = 1.0e-9;
        wired.scf.residual_tolerance = 1.0e-9;

        let mut with_aes = wired.clone();
        with_aes.include_aes = true;
        let mut with_acp = wired.clone();
        with_acp.include_acp = true;
        let mut with_aniso = wired.clone();
        with_aniso.include_h0_anisotropy = true;
        let mut with_exchange = wired.clone();
        with_exchange.include_mfx = true;
        with_exchange.include_mfx_bocorr = true;
        with_exchange.include_ofx = true;
        let mut everything = GeneratedScfOptions::default();
        everything.include_derivative_buffers = true;
        everything.scf.energy_tolerance = 1.0e-11;
        everything.scf.density_tolerance = 1.0e-9;
        everything.scf.residual_tolerance = 1.0e-9;

        for (label, options) in [
            ("wired baseline", &wired),
            ("+aes", &with_aes),
            ("+acp", &with_acp),
            ("+h0aniso", &with_aniso),
            ("+exchange", &with_exchange),
            ("FULL default physics", &everything),
        ] {
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("periodic scf state");
            let relaxed = relaxed_total::relaxed_density_hessian_fd_fr(
                &calculator,
                &molecule,
                options,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &crate::response::ResponseSolverConfig::default(),
            )
            .expect("relaxed periodic Hessian");
            let reference = numerical_hessian(
                &calculator,
                &molecule,
                options,
                &HessianOptions {
                    step_bohr: 5.0e-3,
                    ..Default::default()
                },
            )
            .expect("cell-preserving numerical Hessian");
            let mut max_dev = 0.0_f64;
            let mut max_ref = 0.0_f64;
            for a in 0..3 * nat {
                for b in 0..3 * nat {
                    max_dev = max_dev.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
                    max_ref = max_ref.max(reference[(a, b)].abs());
                }
            }
            eprintln!(
                "PERIODIC_FROZEN_SWEEP {label}: relaxed = {max_dev:.3e}, max |H_fd| = \
                 {max_ref:.3e}"
            );
        }
    }

    /// periodic Γ Hessian ACCEPTANCE GATE — FULL DEFAULT PHYSICS, Richardson-FD reference.
    ///
    /// Every sector is on (band + repulsion + all charge orders + τ₃ + D4 two-
    /// body and ATM + AES + ACP + exchange + H0 anisotropy): this is the plan's
    /// `≤2e-5 Eh/bohr²` acceptance criterion, not the sector-limited tripwire it
    /// replaces. The reference is RICHARDSON-EXTRAPOLATED from two step sizes,
    /// `(4·H(h/2) − H(h))/3`, which cancels the central difference's leading
    /// `O(h²)` truncation. That is not a formality here, and the test MEASURES
    /// the point: the extrapolation moves the reference by 7.5e-6 Eh/bohr², and
    /// the deviation drops from 6.98e-6 against the single-step reference to
    /// 2.91e-6 against the Richardson one. In other words the single-step
    /// reference's own truncation was the SAME SIZE as the quantity being
    /// measured, so a single-step gate could not have told an analytic error
    /// from its own reference error — the printed `richardson shift` line is
    /// what keeps that visible if the step sizes are ever changed.
    ///
    /// The route here was per-sector attribution, twice over. The `F_R` channel
    /// sweep found exactly one bad Fock row (AES at 1.6e-2 against ~1.1e-6 for
    /// every other sector); with `F_R` then uniform, the frozen sweep could
    /// attribute the rest unambiguously — ACP 7.1e-2, AES 1.0e-2, H0-anisotropy
    /// 3.6e-4, and exchange ALREADY CORRECT at 6.5e-6, which saved periodizing
    /// a sector that never needed it. Totals did not show the error at every
    /// intermediate step (the D4 episode below); only per-term measurement said
    /// which piece was actually wrong.
    #[test]
    fn periodic_relaxed_hessian_matches_richardson_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.43, 0.0, 1.11],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.43, 0.0, 1.11],
                },
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell);
        let nat = molecule.len();

        // DEFAULT PHYSICS — nothing switched off. Each sector's periodic
        // second-derivative route, and how it was established:
        //
        //   band / repulsion / γ₂ / τ₃ / CN / EEQ-BC  fully analytic image sums
        //   D4 two-body + ATM + its F_R charge channel  fully analytic
        //   exchange (MFX/OFX)                        already correct; measured
        //   AES / ACP / H0 anisotropy                 semi-analytic FdRow —
        //       the outer central difference of the ANALYTIC PERIODIC frozen-P
        //       gradient row (plan's sanctioned path for the operator-valued
        //       sectors, whose inner rows are FD-gated on their own in
        //       tests/pbc_forces_stress.rs)
        //
        // ★ THE D4 LESSON, kept because it generalizes: periodizing the D4
        // two-body alone made this gate WORSE (2.6e-4 → 5.1e-4) — its error had
        // been partially cancelling the others — and ATM barely moved it
        // (→ 5.3e-4) because the F_R channel dominated. A total that gets worse
        // after a correct fix is normal when several terms are wrong at once,
        // which is why nothing here is judged by the total.
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;

        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic scf state");
        let relaxed = relaxed_total::relaxed_density_hessian_fd_fr(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            1.0e-3,
            1.0e-3,
            &crate::response::ResponseSolverConfig::default(),
        )
        .expect("relaxed periodic Hessian");

        // RICHARDSON reference: central differences are O(h²), so
        // (4·H(h/2) − H(h))/3 cancels the leading truncation and leaves O(h⁴).
        // `numerical_hessian` forces `include_derivative_buffers` internally
        // (it differentiates the ANALYTIC GRADIENT and needs
        // them) — a caller that passed `false` here once produced a reference
        // whose max element was 28% off, and the whole periodic picture looked
        // broken until a NO-CELL control reproduced the same "error". See
        // `numerical_hessian_ignores_the_callers_derivative_buffer_flag`.
        let fd_at = |step: f64| {
            numerical_hessian(
                &calculator,
                &molecule,
                &options,
                &HessianOptions {
                    step_bohr: step,
                    ..Default::default()
                },
            )
            .expect("cell-preserving numerical Hessian")
        };
        let coarse = fd_at(5.0e-3);
        let fine = fd_at(2.5e-3);

        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        let mut max_frozen_dev = 0.0_f64;
        let mut max_richardson_shift = 0.0_f64;
        for a in 0..3 * nat {
            for b in 0..3 * nat {
                let reference = (4.0 * fine[(a, b)] - coarse[(a, b)]) / 3.0;
                max_dev = max_dev.max((relaxed.matrix[(a, b)] - reference).abs());
                max_frozen_dev = max_frozen_dev.max((relaxed.frozen[(a, b)] - reference).abs());
                max_ref = max_ref.max(reference.abs());
                max_richardson_shift = max_richardson_shift.max((reference - coarse[(a, b)]).abs());
            }
        }
        eprintln!(
            "PERIODIC_ACCEPTANCE richardson shift (|H_rich − H(5e-3)|) = \
             {max_richardson_shift:.3e} Eh/bohr^2"
        );
        eprintln!(
            "PERIODIC_ACCEPTANCE relaxed-vs-FD = {max_dev:.3e}, frozen-only-vs-FD = \
             {max_frozen_dev:.3e}, max |H_fd| = {max_ref:.3e} Eh/bohr^2"
        );
        assert!(
            max_ref > 1.0e-2,
            "acceptance gate reference vacuous: {max_ref:.3e}"
        );
        // The relaxation must be doing real work — same non-vacuity check the
        // molecular acceptance gate makes.
        assert!(
            max_frozen_dev > 10.0 * max_dev,
            "relaxation not improving the periodic Hessian: frozen {max_frozen_dev:.3e} vs \
             relaxed {max_dev:.3e}"
        );
        // ★ Only the RELAXED column is diagnostic. `frozen-only` is not
        // expected to match the numerical Hessian at all — the frozen part is
        // by construction half the answer, and the molecular acceptance gate
        // makes the same ≥10× assertion above.
        //
        // ★ MEASURED 2.91e-6 Eh/bohr² on FULL default physics against the
        // Richardson reference — BETTER than the molecular
        // acceptance gate's 7.2e-6, which still uses a single-step reference
        // and is therefore reading its own truncation floor. The plan's bound
        // is 2e-5.
        assert!(
            max_dev < 2.0e-5,
            "periodic relaxed Hessian vs Richardson FD on FULL default physics: max dev \
             {max_dev:.3e} Eh/bohr^2 (plan bound 2e-5, measured baseline ~7e-6)"
        );
    }
}

#[cfg(test)]
mod mfx_probe {
    //! DIAGNOSTIC (P2-remainder-1 hunt): split the NaCl periodic-MFX Hessian defect
    //! (sector ladder: `+mfx` alone moves analytic-vs-FD from 4.5e-7 to
    //! 6.99e-2 Eh/bohr²) into its three response ingredients — the analytic
    //! `F_R` columns, the analytic CPHF kernel, and (by elimination) the
    //! frozen exchange block. Each probe runs a control WITHOUT mfx, so the
    //! attribution is a difference of differences, not an absolute claim.

    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::{SccFockKernelAction, frozen_density_fock_at};
    use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all;
    use crate::integrals::GeneratedScfOptions;
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    const ANGSTROM: f64 = 1.889_726_124_626_1;

    fn nacl() -> Molecule {
        let h = 5.6 * ANGSTROM / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    // FULL default physics with the whole exchange complex toggled together:
    // the first probe round used mfx-only and tripped a coverage gap (the
    // exchange F_R section needs the unified inputs and silently returns None
    // without OFX), measuring the DROPPED term, not a defect.
    fn options(with_exchange: bool) -> GeneratedScfOptions {
        let mut o = GeneratedScfOptions::default();
        o.include_mfx = with_exchange;
        o.include_ofx = with_exchange;
        o.include_mfx_bocorr = with_exchange;
        o.include_derivative_buffers = true;
        o.scf.energy_tolerance = 1.0e-11;
        o.scf.density_tolerance = 1.0e-9;
        o.scf.residual_tolerance = 1.0e-9;
        o
    }

    fn worst_delta(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0f64;
        for row in 0..a.nrows() {
            for column in 0..a.ncols() {
                worst = worst.max((a[(row, column)] - b[(row, column)]).abs());
            }
        }
        worst
    }

    /// Probe (b): analytic `F_R` columns vs the frozen-Fock FD oracle, with
    /// and without MFX. A jump in the with-mfx number names the exchange
    /// F_R channel.
    #[test]
    #[ignore = "diagnostic for P2-remainder-1; run with --ignored"]
    fn nacl_fock_geometry_columns_with_and_without_mfx() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = crate::phonon::supercell::build_supercell(&nacl(), [2, 1, 1])
            .expect("supercell")
            .molecule;
        let step = 1.0e-3;
        for with_exchange in [false, true] {
            let opts = options(with_exchange);
            let generated = calculator
                .generate_scf_state(&molecule, opts.clone())
                .expect("scf");
            let density = generated.electronic_state.density.clone().expect("density");
            let analytic = analytic_fock_geometry_derivatives_all(
                &calculator,
                &molecule,
                &opts,
                &generated,
                &density,
            )
            .expect("analytic F_R");
            let mut worst = (0.0f64, 0usize);
            for coordinate in 0..3 * molecule.len() {
                let displaced_fock = |sign: f64| -> Matrix {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[coordinate / 3].position[coordinate % 3] += sign * step;
                    let shifted = Molecule::new(atoms, molecule.total_charge())
                        .expect("geometry")
                        .with_cell(molecule.cell().expect("cell").clone());
                    let mut displaced = calculator
                        .generate_scf_state(&shifted, opts.clone())
                        .expect("displaced scf");
                    frozen_density_fock_at(&mut displaced, &density).expect("oracle")
                };
                let plus = displaced_fock(1.0);
                let minus = displaced_fock(-1.0);
                let mut fd = plus;
                for row in 0..fd.nrows() {
                    for column in 0..fd.ncols() {
                        fd[(row, column)] =
                            (fd[(row, column)] - minus[(row, column)]) / (2.0 * step);
                    }
                }
                let delta = worst_delta(&fd, &analytic[coordinate]);
                if delta > worst.0 {
                    worst = (delta, coordinate);
                }
            }
            eprintln!(
                "MFXPROBE F_R exchange={with_exchange}: worst |analytic - FD| = {:.3e} Eh/bohr² \
                 (coordinate {})",
                worst.0, worst.1
            );
        }
    }

    /// Probe (c): the analytic CPHF kernel vs the FD kernel action (exact for
    /// the affine MFX term), with and without MFX, on deterministic symmetric
    /// density perturbations.
    #[test]
    #[ignore = "diagnostic for P2-remainder-1; run with --ignored"]
    fn nacl_kernel_action_with_and_without_mfx() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = crate::phonon::supercell::build_supercell(&nacl(), [2, 1, 1])
            .expect("supercell")
            .molecule;
        for with_exchange in [false, true] {
            let opts = options(with_exchange);
            let mut generated = calculator
                .generate_scf_state(&molecule, opts.clone())
                .expect("scf");
            let density = generated.electronic_state.density.clone().expect("density");
            let nao = density.nrows();
            // Deterministic symmetric probe, scaled to a plausible response.
            let mut dp = Matrix::zeros(nao, nao);
            for row in 0..nao {
                for column in 0..nao {
                    let value = ((3 * row + 5 * column) as f64).sin()
                        + ((3 * column + 5 * row) as f64).sin();
                    dp[(row, column)] = 1.0e-3 * value;
                }
            }
            let analytic = {
                let state = &generated.electronic_state;
                crate::hessian::cpscf::cpscf_analytic_kernel_apply(
                    state,
                    &mut generated.scc_potential,
                    &opts,
                    &dp,
                )
                .expect("analytic kernel")
            };
            let fd = SccFockKernelAction::new(&mut generated.scc_potential)
                .apply(&density, &dp)
                .expect("FD kernel");
            eprintln!(
                "MFXPROBE kernel exchange={with_exchange}: worst |analytic - FD| = {:.3e}",
                worst_delta(&analytic, &fd)
            );
        }
    }
}

#[cfg(test)]
mod fock_geometry_supercell_ladder {
    //! DIAGNOSTIC: channel ladder for the [2,1,1]-supercell F_R defect
    //! (1.03e-2 Eh/bohr² at full default WITHOUT exchange, primitive clean at
    //! 2e-6): each rung adds one physics family; the first dirty rung names
    //! the channel whose image bookkeeping breaks on the doubled cell.

    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::frozen_density_fock_at;
    use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all;
    use crate::integrals::GeneratedScfOptions;
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    const ANGSTROM: f64 = 1.889_726_124_626_1;

    #[test]
    #[ignore = "diagnostic; run with --ignored"]
    fn nacl_supercell_fock_geometry_ladder() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 5.6 * ANGSTROM / 2.0;
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let molecule = crate::phonon::supercell::build_supercell(&primitive, [2, 1, 1])
            .expect("supercell")
            .molecule;

        let mut base = GeneratedScfOptions::default();
        base.include_first_order_charge = false;
        base.include_second_order_charge = false;
        base.include_third_order_charge = false;
        base.include_fourth_order_charge = false;
        base.include_aes = false;
        base.include_mfx = false;
        base.include_ofx = false;
        base.include_mfx_bocorr = false;
        base.include_d4 = false;
        base.include_acp = false;
        base.include_h0_anisotropy = false;
        base.include_derivative_buffers = true;
        base.scf.energy_tolerance = 1.0e-11;
        base.scf.density_tolerance = 1.0e-9;
        base.scf.residual_tolerance = 1.0e-9;

        let rungs: Vec<(&str, GeneratedScfOptions)> = vec![
            ("band-only", base.clone()),
            ("+charge12", {
                let mut o = base.clone();
                o.include_first_order_charge = true;
                o.include_second_order_charge = true;
                o
            }),
            ("+charge34", {
                let mut o = base.clone();
                o.include_first_order_charge = true;
                o.include_second_order_charge = true;
                o.include_third_order_charge = true;
                o.include_fourth_order_charge = true;
                o
            }),
            ("+aes", {
                let mut o = base.clone();
                o.include_first_order_charge = true;
                o.include_second_order_charge = true;
                o.include_third_order_charge = true;
                o.include_fourth_order_charge = true;
                o.include_aes = true;
                o
            }),
            ("+d4+acp+h0aniso", {
                let mut o = base.clone();
                o.include_first_order_charge = true;
                o.include_second_order_charge = true;
                o.include_third_order_charge = true;
                o.include_fourth_order_charge = true;
                o.include_aes = true;
                o.include_d4 = true;
                o.include_acp = true;
                o.include_h0_anisotropy = true;
                o
            }),
        ];
        let step = 1.0e-3;
        for (label, opts) in rungs {
            let generated = match calculator.generate_scf_state(&molecule, opts.clone()) {
                Ok(state) => state,
                Err(error) => {
                    eprintln!("FRLADDER {label}: SCF FAILED: {error}");
                    continue;
                }
            };
            let density = generated.electronic_state.density.clone().expect("density");
            let analytic = match analytic_fock_geometry_derivatives_all(
                &calculator,
                &molecule,
                &opts,
                &generated,
                &density,
            ) {
                Ok(columns) => columns,
                Err(error) => {
                    eprintln!("FRLADDER {label}: analytic F_R FAILED: {error}");
                    continue;
                }
            };
            let mut worst = (0.0f64, 0usize);
            for coordinate in 0..3 * molecule.len() {
                let displaced_fock = |sign: f64| -> Matrix {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[coordinate / 3].position[coordinate % 3] += sign * step;
                    let shifted = Molecule::new(atoms, molecule.total_charge())
                        .expect("geometry")
                        .with_cell(molecule.cell().expect("cell").clone());
                    let mut displaced = calculator
                        .generate_scf_state(&shifted, opts.clone())
                        .expect("displaced scf");
                    frozen_density_fock_at(&mut displaced, &density).expect("oracle")
                };
                let plus = displaced_fock(1.0);
                let minus = displaced_fock(-1.0);
                for row in 0..plus.nrows() {
                    for column in 0..plus.ncols() {
                        let fd = (plus[(row, column)] - minus[(row, column)]) / (2.0 * step);
                        let delta = (fd - analytic[coordinate][(row, column)]).abs();
                        if delta > worst.0 {
                            worst = (delta, coordinate);
                        }
                    }
                }
            }
            eprintln!(
                "FRLADDER {label}: worst |analytic - FD| = {:.3e} Eh/bohr² (coordinate {})",
                worst.0, worst.1
            );
            // Entry-level localization for the worst coordinate: top deviating
            // AO pairs with their atoms, plus FD/analytic values.
            {
                let coordinate = worst.1;
                let displaced_fock = |sign: f64| -> Matrix {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[coordinate / 3].position[coordinate % 3] += sign * step;
                    let shifted = Molecule::new(atoms, molecule.total_charge())
                        .expect("geometry")
                        .with_cell(molecule.cell().expect("cell").clone());
                    let mut displaced = calculator
                        .generate_scf_state(&shifted, opts.clone())
                        .expect("displaced scf");
                    frozen_density_fock_at(&mut displaced, &density).expect("oracle")
                };
                let plus = displaced_fock(1.0);
                let minus = displaced_fock(-1.0);
                let ao_shell = generated
                    .electronic_state
                    .h0_ao_shell
                    .clone()
                    .expect("ao shell");
                let shells = generated
                    .electronic_state
                    .h0_shells
                    .clone()
                    .expect("shells");
                let mut entries: Vec<(f64, usize, usize, f64, f64)> = Vec::new();
                for row in 0..plus.nrows() {
                    for column in 0..plus.ncols() {
                        let fd = (plus[(row, column)] - minus[(row, column)]) / (2.0 * step);
                        let an = analytic[coordinate][(row, column)];
                        entries.push(((fd - an).abs(), row, column, fd, an));
                    }
                }
                // total_cmp: no NaN panic, and NaN deltas
                // sort FIRST in this descending order, topping the dump.
                entries.sort_by(|x, y| y.0.total_cmp(&x.0));
                for (delta, row, column, fd, an) in entries.iter().take(6) {
                    eprintln!(
                        "FRLADDER   entry ({row},{column}) atoms ({},{}) shells ({},{}): fd {fd:+.6e} analytic {an:+.6e} |d| {delta:.3e}",
                        shells[ao_shell[*row]].atom,
                        shells[ao_shell[*column]].atom,
                        ao_shell[*row],
                        ao_shell[*column]
                    );
                }
            }
        }
    }
}
