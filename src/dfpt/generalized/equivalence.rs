// This file is part of gxtb-rs.
//! Does the generalized per-block algebra agree with the production k stack?
//!
//! This crate carries TWO finite-`q` response frameworks, and design §19 asks
//! for one:
//!
//! * [`crate::dfpt::kernel_q`] + [`crate::dfpt::solve_q`] — the production
//!   path, reached today by `dynmat_q` and `elph`. It works in the AMPLITUDE
//!   (`U`) formulation, splitting each `(k+q, k)` block into a RESONANT
//!   `virt(k+q) x occ(k)` part and an ANTIRESONANT `occ(k+q) x virt(k)` part,
//!   and dividing by the bare gap `eps_m(k+q) - eps_n(k)`.
//! * [`crate::dfpt::generalized`] — the DENSITY (`chi0`) formulation over the
//!   FULL band-by-band matrix, `delta rho_mn = [f_n(k) - f_m(k+q)] V_mn /
//!   [z - (eps_m(k+q) - eps_n(k))]`, plus the spin-representation axis
//!   ([`super::spinor`]) that the production path does not have.
//!
//! Two frameworks for one product space is a drift risk, so the question of
//! which is authoritative has to be settled by MEASUREMENT before either is
//! migrated onto the other. This module is that measurement.
//!
//! # The relation being tested
//!
//! It is a derivation, not a fit, and the two sides already agree on the
//! occupation factor by construction: [`crate::response::solver::AmpBlock`]
//! documents `g = +f_max` for the resonant block and `g = -f_max` for the
//! antiresonant one, which is exactly `[f_n(k) - f_m(k+q)]` evaluated on
//! those two index sets under an integer filling.
//!
//! What differs is the DENOMINATOR SIGN. The production side divides by
//! `(eps_m - eps_n)`; the generalized side divides by `z - (eps_m - eps_n)`,
//! which at `z = 0` is `-(eps_m - eps_n)`. So for the same probe the two must
//! satisfy, elementwise and with no free constant,
//!
//! ```text
//!     generalized = -g * production
//! ```
//!
//! i.e. `-f_max` times the resonant block and `+f_max` times the antiresonant
//! one, and EXACTLY ZERO on the occupied-occupied and virtual-virtual pairs,
//! where the occupation difference vanishes and the production side carries no
//! block at all.
//!
//! If that holds, the two frameworks compute one object in two
//! representations and a migration is a representation change rather than a
//! change of physics. If it fails, one of them is wrong, and this is the
//! cheapest place to find out — no SCF iteration, no kernel, no solver.

#[cfg(test)]
mod tests {
    use crate::calculator::GxtbCalculator;
    use crate::dfpt::generalized::Frequency;
    use crate::dfpt::generalized::spectral::{ParticleConstraint, SpectralPropagator};
    use crate::dfpt::ground_state::BlochGroundState;
    use crate::dfpt::kernel_q::QPairSystem;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;
    use crate::response::solver::Amplitude;
    use faer::c64;

    /// The polar LiH chain the `kernel_q` gates use: two atoms, an insulator,
    /// every production sector active. Reproduced here rather than imported
    /// because the original is private to that module's test tree.
    fn lithium_hydride_chain() -> Molecule {
        let a = 8.0_f64;
        let vacuum = 16.0_f64;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [3.0, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("LiH chain")
        .with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    }

    /// A deterministic, non-symmetric complex probe. Non-symmetric on purpose:
    /// a Hermitian probe would let a transposed layout mapping pass.
    fn probe(row: usize, col: usize) -> c64 {
        let re = 0.25 + 0.5 * (row as f64) - 0.125 * (col as f64);
        let im = 0.0625 * (row as f64) + 0.75 - 0.5 * (col as f64);
        c64::new(re, im)
    }

    #[test]
    fn the_generalized_propagator_reproduces_the_production_block_algebra_at_finite_q() {
        let replication = [4usize, 1, 1];
        let q_fractional = [0.25_f64, 0.0, 0.0];

        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let supercell =
            crate::phonon::supercell::build_supercell(&lithium_hydride_chain(), replication)
                .expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let state = calculator
            .generate_scf_state(&supercell.molecule, options)
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");

        let pairs = QPairSystem::build(&ground, q_fractional).expect("(k+q, k) system");
        let system = pairs.system();
        assert!(
            system.stores_antiresonant(),
            "a q != 0 system must store the antiresonant block, or this test compares \
             only half of the layout and cannot fail on the half it skips"
        );

        // The production probe, filled directly in the amplitude layout.
        let mut amplitudes = Amplitude::zeros(system);
        for (block, pair) in amplitudes.blocks[0].iter_mut().zip(system.pairs[0].iter()) {
            for n_pos in 0..pair.right.occupied().len() {
                for m_pos in 0..pair.left.virtuals().len() {
                    block.resonant[(m_pos, n_pos)] = probe(m_pos, n_pos);
                }
            }
            let anti = block
                .antiresonant
                .as_mut()
                .expect("stores_antiresonant was asserted above");
            for n_pos in 0..pair.right.virtuals().len() {
                for m_pos in 0..pair.left.occupied().len() {
                    // Offset so the two blocks cannot be confused for one
                    // another by a mapping that swaps them.
                    anti[(m_pos, n_pos)] = probe(m_pos + 32, n_pos + 64);
                }
            }
        }

        // `floor = 0.0`: the production routine is the solver's Jacobi step and
        // normally floors the gap. Flooring here would compare a regularized
        // denominator against an exact one and the disagreement would be the
        // floor, not the physics.
        let produced = pairs
            .divide_by_denominators(&amplitudes, 0.0)
            .expect("production denominators");

        let f_max = crate::response::solver::SpinLayout::Restricted.f_max();
        let mut worst = 0.0f64;
        let mut worst_where = String::new();
        let mut compared = 0usize;
        let mut zeros_checked = 0usize;

        for (index, pair) in system.pairs[0].iter().enumerate() {
            let bra_energies = pair.left.energies().to_vec();
            let ket_energies = pair.right.energies().to_vec();
            let occupancy = |block: &crate::response::solver::BandBlock<c64>| -> Vec<f64> {
                let mut f = vec![0.0; block.energies().len()];
                for &band in block.occupied() {
                    f[band] = f_max;
                }
                f
            };
            let bra_occupations = occupancy(&pair.left);
            let ket_occupations = occupancy(&pair.right);

            let propagator = SpectralPropagator::integer_pair(
                bra_energies,
                bra_occupations,
                ket_energies,
                ket_occupations,
                f_max,
                q_fractional,
            )
            .expect("paired propagator from the production band blocks");

            // The same probe, scattered into the FULL band-by-band matrix.
            let mut source = faer::Mat::<c64>::zeros(propagator.rows(), propagator.cols());
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    source[(m, n)] = probe(m_pos, n_pos);
                }
            }
            for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                    source[(m, n)] = probe(m_pos + 32, n_pos + 64);
                }
            }

            // FixedChemicalPotential: the particle-number correction is a
            // q = 0 term, and this block has q != 0, so the constraint must not
            // change the answer. Asserted below rather than assumed.
            let generalized = propagator
                .apply(
                    &source,
                    Frequency::Static,
                    ParticleConstraint::FixedChemicalPotential,
                )
                .expect("chi0 application");
            let fixed_number = propagator
                .apply(&source, Frequency::Static, ParticleConstraint::FixedNumber)
                .expect("chi0 application under a fixed particle number");

            let block = &produced.blocks[0][index];
            let anti = block
                .antiresonant
                .as_ref()
                .expect("stores_antiresonant was asserted above");

            // Magnitudes from the components rather than through a trait: it
            // is one line either way and this one cannot be broken by which
            // complex trait happens to be in scope.
            let magnitude = |z: c64| -> f64 { (z.re * z.re + z.im * z.im).sqrt() };
            let mut record = |value: c64, reference: c64, what: String| {
                let difference = magnitude(value - reference);
                let scale = magnitude(reference).max(1.0);
                let relative = difference / scale;
                if relative > worst {
                    worst = relative;
                    worst_where = what;
                }
            };

            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let reference = -f_max * block.resonant[(m_pos, n_pos)];
                    record(
                        generalized[(m, n)],
                        reference,
                        format!("k {index}, resonant ({m}, {n})"),
                    );
                    compared += 1;
                }
            }
            for (n_pos, &n) in pair.right.virtuals().iter().enumerate() {
                for (m_pos, &m) in pair.left.occupied().iter().enumerate() {
                    let reference = f_max * anti[(m_pos, n_pos)];
                    record(
                        generalized[(m, n)],
                        reference,
                        format!("k {index}, antiresonant ({m}, {n})"),
                    );
                    compared += 1;
                }
            }

            // The pairs the production layout does not carry: equal
            // occupations, so the occupation difference is a STRUCTURAL zero
            // and the generalized side must return exactly that, whatever the
            // source held there.
            for &n in pair.right.occupied() {
                for &m in pair.left.occupied() {
                    assert_eq!(
                        generalized[(m, n)],
                        c64::new(0.0, 0.0),
                        "occupied-occupied ({m}, {n}) at k {index} must be a structural zero"
                    );
                    zeros_checked += 1;
                }
            }
            for &n in pair.right.virtuals() {
                for &m in pair.left.virtuals() {
                    assert_eq!(
                        generalized[(m, n)],
                        c64::new(0.0, 0.0),
                        "virtual-virtual ({m}, {n}) at k {index} must be a structural zero"
                    );
                    zeros_checked += 1;
                }
            }

            // The particle-number constraint is a q = 0 object. At q != 0 the
            // two constraints must agree BIT FOR BIT, not merely closely: any
            // difference would be a correction applied where there is no
            // diagonal to correct.
            for m in 0..propagator.rows() {
                for n in 0..propagator.cols() {
                    assert_eq!(
                        generalized[(m, n)].re.to_bits(),
                        fixed_number[(m, n)].re.to_bits(),
                        "the particle-number constraint changed the REAL part at \
                         ({m}, {n}), k {index}, where q != 0 leaves no diagonal to constrain"
                    );
                    assert_eq!(
                        generalized[(m, n)].im.to_bits(),
                        fixed_number[(m, n)].im.to_bits(),
                        "the particle-number constraint changed the IMAGINARY part at \
                         ({m}, {n}), k {index}"
                    );
                }
            }
        }

        // A vacuous comparison is the failure mode this whole file exists to
        // avoid, so the count is asserted before the residual is believed.
        assert!(
            compared >= 16 && zeros_checked >= 16,
            "the comparison covered {compared} amplitude entries and {zeros_checked} \
             structural zeros, which is too few to have exercised the layout"
        );
        println!(
            "generalized vs production: {compared} entries, {zeros_checked} structural \
             zeros, worst relative {worst:.3e} at {worst_where}"
        );
        assert!(
            worst < 1.0e-13,
            "the generalized propagator and the production amplitude algebra disagree by \
             {worst:.3e} (at {worst_where}). They are two representations of ONE object, so \
             this is not a tolerance to relax: either the occupation factor, the denominator \
             sign, or the resonant/antiresonant layout mapping is wrong in one of them"
        );
    }
}
