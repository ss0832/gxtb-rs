// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Model Born effective charges `Z_model` — the NAC `report` mode's Z source
//! (the phonon work, the model Born-charge definition redefinition).
//!
//! # Definition
//!
//! ```text
//!   Z_model[κ]_{γβ} = q_κ δ_{γβ}                    (static: the converged
//!                                                    Mulliken charge rides
//!                                                    its atom)
//!                   + Σ_a (dq_a/du_{κβ}) · r_{a,γ}  (charge flow: the
//!                                                    supercell CPHF density
//!                                                    response, Mulliken-
//!                                                    contracted)
//! ```
//!
//! where `κ'` runs over the PRIMITIVE sublattices at their primitive
//! positions `r_κ'`, and the per-cell charge response is the image sum of the
//! home-displacement column,
//!
//! ```text
//!   c_{κ'κβ} = Σ_T dq_{(T,κ')}/du_{(0,κ)β}
//! ```
//!
//! # Why the image sum, and why primitive positions (a corrected derivation)
//!
//! `Z*` is the dipole response to the q = 0 PHONON pattern — every image of
//! κ moves together — not to displacing one home atom. Under that pattern
//! every cell responds identically, so the per-cell dipole derivative is
//! `Σ_κ' c_{κ'κβ} r_{κ',γ} + q_κ δ_{γβ}`, and lattice translation symmetry
//! turns the phonon-pattern response into the image sum above of the single
//! home column this module actually solves.
//!
//! The `T`-weighted piece drops out for a REASON that is not the total
//! charge-conservation identity: `Σ_T Σ_κ' c_{κ'κβ} T` vanishes because the
//! per-cell charge `Σ_κ' c_{κ'κβ}` is zero (each cell keeps its charge under
//! a periodic pattern), NOT because `Σ_a dq_a = 0`. Contracting the raw
//! supercell positions `R_a = r_κ' + T` with the home column instead — the
//! bug this module shipped with — leaves `Σ_a dq_a·T_a`
//! behind, which is a dipole-weighted sum that no conservation law removes: it
//! measured a `3.7e-2 e` violation of `Σ_κ Z_κ = 0` on a `[2,1,1]` NaCl
//! torus while being identically zero at `[1,1,1]` (where every `T = 0`),
//! i.e. invisible to the original gate. The replication-invariance gate
//! below exists so that can never recur.
//!
//! # What this is, and is not
//!
//! This is the MODEL-internal Z: the exact derivative of the supercell's
//! Mulliken cell dipole `P^Mulliken(u) = Σ_a q_a(u) r_a(u)` (the FD gate
//! below checks precisely that identity, static + flow together). It is NOT
//! the first-principles Born charge — the polarization of a periodic system
//! is defined modulo the lattice quantum, and a point-charge dipole with
//! home representatives inherits that convention dependence (changing one
//! atom's representative by a lattice vector `L` shifts `Z_model` by
//! `L ⊗ dq_a/du`, which is small only because individual `dq_a/du` are).
//! The rigorous route — the `d/dk`-DFPT / Berry-phase `Z*` — EXISTS in the
//! library ([`crate::dfpt::field::born_effective_charges`], with the
//! Wilson-loop polarization it rests on in [`crate::dfpt::berry`]) and is reachable from every surface as of the `born-charges-dfpt`
//! row ([`crate::dfpt::report::born_charges_dfpt_report`],
//! `--born-charges-source dfpt`, `source="dfpt"`). What has NOT happened is
//! `--nac` consuming it: this module is still the Z source for the `report`
//! mode and the dipole–dipole split, so asking for the DFPT charges does not
//! change what a phonon band path uses, and the two must not be confused.
//! Against that, `Z_model` remains the honest default, one rung above the
//! static-Mulliken `approx-mulliken` grade (which drops the charge-flow term
//! entirely).
//!
//! # Sum rule
//!
//! `Σ_κ Z_model[κ] = 0` holds analytically: the static parts sum to the
//! (neutral) cell charge, and the flow parts sum to
//! `Σ_κ' (Σ_κ c_{κ'κβ}) r_κ'`, where displacing every sublattice's whole
//! image family together IS a rigid translation of the crystal and changes
//! no charge. Numerically it holds to the CPHF/SCF residual —
//! [`super::dd_split::BornCharges`] measures and projects the leftover
//!, so what the split consumes is exact. A LARGE `asr_removed` is the
//! signature of a broken construction (see the image-sum note above), which
//! is why the CLI prints it.
//!
//! Closed-shell periodic only (the UCPHF geometry response is not wired in);
//! the cost is one supercell SCF plus `3·nat_prim` CPHF solves — the same
//! machinery class as the phonon Hessian itself (reusing its already-solved
//! responses is a recorded optimization, not done yet).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::phonon::dd_split::BornCharges;

/// The model Born charges plus the measured identities behind them.
pub struct ModelBornCharges {
    /// ASR-projected tensors ready for the dipole–dipole split.
    pub born: BornCharges,
    /// The raw (pre-projection) tensors, for reporting.
    pub raw_tensors: Vec<[[f64; 3]; 3]>,
    /// Converged Mulliken charges of the home-cell atoms (the static parts).
    pub static_charges: Vec<f64>,
    /// Worst `|Σ_a dq_a/du_c|` over the home coordinates (e/bohr) — the
    /// charge-conservation identity that makes the home-column construction
    /// image-choice consistent. CPHF-residual-sized when healthy.
    pub charge_conservation_residual: f64,
}

/// Build `Z_model` on an `N₁×N₂×N₃` BvK supercell of `primitive`.
pub fn model_born_charges(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
) -> Result<ModelBornCharges> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "model Born charges need periodic input (a cell)".to_string(),
        ));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let molecule = &supercell.molecule;
    let nat_prim = primitive.len();
    let nat_super = molecule.len();
    // The phonon track's tightened tolerances: the charge response is built
    // at the SCF fixed point, and a loose density feeds its residual into
    // every dq/du column.
    let mut options = crate::dfpt::ground_state::bloch_reference_options(
        molecule,
        replication,
        crate::nn::path::fitted(&crate::phonon::dynmat::tightened_scf(scf_options), molecule)?,
    );
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;

    // Home-cell columns only: `build_supercell` places the (0,0,0) copy
    // first (the cell-major DOF layout the whole phonon stack relies on).
    let coordinates: Vec<usize> = (0..3 * nat_prim).collect();
    let responses = crate::response::geometry_density::density_geometry_derivatives_for(
        calculator,
        molecule,
        &options,
        &mut generated,
        &coordinates,
    )?;

    let missing =
        |what: &str| GxtbError::InvalidInput(format!("model Born charges require {what}"));
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let ao_shell = &generated.scc_potential.ao_shell;
    let shell_atoms = &generated.shell_atoms;

    let static_charges: Vec<f64> = generated.atomic_charges[..nat_prim].to_vec();
    // PRIMITIVE positions: supercell atom `a` is sublattice `a % nat_prim` in
    // cell `a / nat_prim` (`build_supercell`'s cell-major layout), and the
    // per-cell dipole contracts the IMAGE-SUMMED charge response with the
    // primitive representative — never with `r + T` (module docs).
    let primitive_positions: Vec<[f64; 3]> =
        primitive.atoms().iter().map(|atom| atom.position).collect();

    let mut raw_tensors = vec![[[0.0f64; 3]; 3]; nat_prim];
    for (kappa, tensor) in raw_tensors.iter_mut().enumerate() {
        for axis in 0..3 {
            tensor[axis][axis] = static_charges[kappa];
        }
    }
    let mut charge_conservation_residual = 0.0f64;
    for (slot, &coordinate) in coordinates.iter().enumerate() {
        let kappa = coordinate / 3;
        let beta = coordinate % 3;
        // d(population)/du: Mulliken is bilinear in (P, S), so the derivative
        // is the production population contraction applied twice —
        // pop(dP, S) + pop(P, dS). No second convention exists to drift.
        let from_density = crate::scf::mulliken_ao_populations(&responses[slot], overlap)?;
        let from_metric =
            crate::scf::mulliken_ao_populations(density, &overlap_derivatives[coordinate])?;
        let mut dq_atom = vec![0.0f64; nat_super];
        for (ao, (dp, dm)) in from_density.iter().zip(from_metric.iter()).enumerate() {
            let atom = shell_atoms[ao_shell[ao]];
            // q_a = Z_a − population_a, so dq = −d(population).
            dq_atom[atom] -= dp + dm;
        }
        let conservation: f64 = dq_atom.iter().sum();
        // Refuse FIRST, then latch. `f64::max` returns the non-NaN operand, so
        // latching a NaN residual before the check would leave the reported
        // measure at its old (healthy-looking) value; the same reason
        // `dd_split`/`dynmat` moved their measures to `total_cmp`. Ordering it
        // this way keeps the latch on values already proven finite.
        if !conservation.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite Mulliken charge response for home coordinate {coordinate}"
            )));
        }
        charge_conservation_residual = charge_conservation_residual.max(conservation.abs());
        for (atom, &dq) in dq_atom.iter().enumerate() {
            // Fold the image translation away: sublattice = atom % nat_prim.
            let sublattice = atom % nat_prim;
            for gamma in 0..3 {
                raw_tensors[kappa][gamma][beta] += dq * primitive_positions[sublattice][gamma];
            }
        }
    }

    Ok(ModelBornCharges {
        born: BornCharges::new(raw_tensors.clone())?,
        raw_tensors,
        static_charges,
        charge_conservation_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// NaCl with the Cl pushed off its rock-salt site. At the IDEAL geometry
    /// every atom sits on an inversion center, `q_a(u)` is even in `u`, and
    /// the whole charge-flow term is a SYMMETRY ZERO — a probe there would
    /// pass with the flow machinery entirely broken (the invariant-probe
    /// trap). The 0.55 bohr offset breaks inversion and gives the flow term
    /// a measured O(1e-2) magnitude the gate can insist on.
    fn distorted_nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    /// THE IMAGE-SUM GATE, on the replication that exposes it — and the only
    /// always-on coverage of the SUBSET `F_R` branch that every real
    /// `--nac report` run takes (at `[1,1,1]` the coordinate list is the full
    /// `3N`, so the sibling gate below goes down the full-list path).
    ///
    /// `Z_model` is the response to the q = 0 PHONON pattern, so on a
    /// `[2,1,1]` torus the reference is the finite difference of the per-cell
    /// Mulliken dipole under a displacement of BOTH images of the sublattice
    /// — which is what the image-summed, primitive-position construction
    /// claims to reproduce from the single home column it solves. Two exact
    /// statements are asserted:
    ///
    /// 1. **Phonon-pattern FD identity** (≤2e-6 e; CPHF at 1e-10, FD
    ///    truncation O(h²) at h = 2e-4). The pre-fix code — home column
    ///    contracted with SUPERCELL positions `r + T` — fails this by the
    ///    size of the `Σ_a dq_a·T_a` term it leaves behind.
    /// 2. **Sum rule** `Σ_κ Z_κ = 0`, exact for this construction: measured
    ///    3.2e-9 e here, against **3.7e-2 e** pre-fix (and identically zero
    ///    at `[1,1,1]`, where every `T = 0` — which is exactly why the
    ///    original single-replication gate could not see the bug).
    ///
    /// The `[1,1,1]` vs `[2,1,1]` DIFFERENCE is printed but only loosely
    /// bounded: it is dominated not by the construction but by Brillouin-zone
    /// sampling of the underlying electronic structure (a `[1,1,1]` torus is
    /// a Γ-only calculation, `[2,1,1]` samples two k points), and on this
    /// small fcc cell that moves `Z` by ~0.45 e. Asserting agreement there
    /// would be asserting BZ convergence, not correctness.
    #[test]
    fn model_born_charges_reproduce_the_phonon_pattern_dipole_derivative() {
        let calc = calculator();
        let primitive = distorted_nacl();
        let options = GeneratedScfOptions::default();
        let replication = [2usize, 1, 1];
        let model =
            model_born_charges(&calc, &primitive, replication, &options).expect("[2,1,1] Z_model");

        let mut magnitude = 0.0f64;
        for tensor in &model.raw_tensors {
            for row in tensor {
                for &entry in row {
                    magnitude = magnitude.max(entry.abs());
                }
            }
        }
        assert!(
            magnitude > 0.3,
            "Z_model collapsed ({magnitude:.3e} e) — vacuous probe"
        );
        assert!(
            model.born.asr_removed() < 1.0e-6,
            "[2,1,1] Z_model breaks the sum rule at {:.3e} e — the image-sum / \
             primitive-position construction is wrong (pre-fix value: 3.7e-2 e)",
            model.born.asr_removed()
        );
        assert!(
            model.charge_conservation_residual < 1.0e-7,
            "[2,1,1] charge-flow columns do not conserve charge: {:.3e} e/bohr",
            model.charge_conservation_residual
        );

        // Phonon-pattern FD reference on the SAME torus: displace EVERY image
        // of sublattice κ (cell-major layout ⇒ atom index % nat_prim == κ) and
        // difference the per-cell Mulliken dipole. Its `T`-weighted part
        // cancels by per-cell charge conservation, which the assert above has
        // already measured, so this compares like with like.
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let cells = supercell.cell_count() as f64;
        let nat_prim = primitive.len();
        let (kappa, beta) = (0usize, 0usize);
        let step = 2.0e-4;
        let tight = crate::phonon::dynmat::tightened_scf(&options);
        let cell_dipole = |sign: f64| -> [f64; 3] {
            let mut atoms = supercell.molecule.atoms().to_vec();
            for (index, atom) in atoms.iter_mut().enumerate() {
                if index % nat_prim == kappa {
                    atom.position[beta] += sign * step;
                }
            }
            let shifted = Molecule::new(atoms, supercell.molecule.total_charge())
                .expect("geometry")
                .with_cell(supercell.molecule.cell().expect("cell").clone());
            let displaced = calc
                .generate_scf_state(&shifted, tight.clone())
                .expect("displaced supercell SCF");
            let mut dipole = [0.0f64; 3];
            for (charge, atom) in displaced.atomic_charges.iter().zip(shifted.atoms().iter()) {
                for gamma in 0..3 {
                    dipole[gamma] += charge * atom.position[gamma] / cells;
                }
            }
            dipole
        };
        let plus = cell_dipole(1.0);
        let minus = cell_dipole(-1.0);
        let mut worst = 0.0f64;
        for gamma in 0..3 {
            let fd = (plus[gamma] - minus[gamma]) / (2.0 * step);
            worst = worst.max((model.raw_tensors[kappa][gamma][beta] - fd).abs());
        }

        let home =
            model_born_charges(&calc, &primitive, [1, 1, 1], &options).expect("[1,1,1] Z_model");
        let mut replication_difference = 0.0f64;
        for (a, b) in home.raw_tensors.iter().zip(model.raw_tensors.iter()) {
            for gamma in 0..3 {
                for beta_index in 0..3 {
                    replication_difference = replication_difference
                        .max((a[gamma][beta_index] - b[gamma][beta_index]).abs());
                }
            }
        }
        eprintln!(
            "NAC phonon-pattern gate: worst |Z_model - FD| = {worst:.3e} e; sum-rule \
             leftover {:.3e} e; max |Z| = {magnitude:.3}; [1,1,1] vs [2,1,1] difference \
             = {replication_difference:.3e} e (BZ sampling, not construction)",
            model.born.asr_removed()
        );
        assert!(
            worst < 2.0e-6,
            "Z_model does not reproduce the phonon-pattern dipole derivative: worst \
             |Δ| = {worst:.3e} e"
        );
        // Loose sanity only (see the doc): a sign flip or a lost static term
        // would land at O(1) e, BZ convergence at O(0.5) e.
        assert!(
            replication_difference < 1.5,
            "[1,1,1] and [2,1,1] Z_model differ by {replication_difference:.3e} e — \
             beyond any BZ-convergence explanation"
        );
    }

    /// The defining identity, measured: `Z_model` is the exact derivative of
    /// the Mulliken cell dipole `P(u) = Σ_a q_a(u) r_a(u)` — the FD of that
    /// dipole under one displaced-and-reconverged SCF pair covers the STATIC
    /// term (the moved atom carries its charge: `q_κ δ`), the CHARGE-FLOW
    /// term (every `dq_a/du`) and their relative sign in a single number per
    /// (γ, β). One coordinate suffices (the machinery is coordinate-blind);
    /// the [1,1,1] torus keeps the run at two extra SCFs. Calibration: CPHF
    /// solves at 1e-10, FD truncation O(h²) with h = 2e-4 → agreement well
    /// under 1e-6 e; a dropped flow term is O(0.1) here, five orders louder.
    /// Charge conservation and the Z sum rule ride along, with non-vacuity
    /// pinned by the NaCl static charges (~±0.9 e).
    #[test]
    fn model_born_charges_are_the_mulliken_cell_dipole_derivative() {
        let calc = calculator();
        let primitive = distorted_nacl();
        let options = GeneratedScfOptions::default();
        let model =
            model_born_charges(&calc, &primitive, [1, 1, 1], &options).expect("model Born charges");

        assert!(
            model.static_charges[0].abs() > 0.5,
            "NaCl static Mulliken charge collapsed ({:.3}) — probe is vacuous",
            model.static_charges[0]
        );
        // The charge-flow part must be NONZERO here (that is what the
        // distortion buys): its largest entry is Z minus the static diagonal.
        let mut flow_magnitude = 0.0f64;
        for (kappa, tensor) in model.raw_tensors.iter().enumerate() {
            for gamma in 0..3 {
                for beta in 0..3 {
                    let static_part = if gamma == beta {
                        model.static_charges[kappa]
                    } else {
                        0.0
                    };
                    flow_magnitude = flow_magnitude.max((tensor[gamma][beta] - static_part).abs());
                }
            }
        }
        assert!(
            flow_magnitude > 1.0e-3,
            "charge-flow term is a symmetry zero ({flow_magnitude:.3e} e) — the probe \
             is not exercising the CPHF contraction"
        );
        assert!(
            model.charge_conservation_residual < 1.0e-7,
            "charge-flow columns do not conserve charge: {:.3e} e/bohr",
            model.charge_conservation_residual
        );
        assert!(
            model.born.asr_removed() < 1.0e-6,
            "Z_model sum rule violated at {:.3e} e before projection",
            model.born.asr_removed()
        );

        // FD of the Mulliken cell dipole for one column: atom 0 (Na), axis x.
        let (kappa, beta) = (0usize, 0usize);
        let step = 2.0e-4;
        let tight = crate::phonon::dynmat::tightened_scf(&options);
        let dipole = |sign: f64| -> [f64; 3] {
            let mut atoms = primitive.atoms().to_vec();
            atoms[kappa].position[beta] += sign * step;
            let shifted = Molecule::new(atoms, primitive.total_charge())
                .expect("geometry")
                .with_cell(primitive.cell().expect("cell").clone());
            let displaced = calc
                .generate_scf_state(&shifted, tight.clone())
                .expect("displaced SCF");
            let mut dipole = [0.0f64; 3];
            for (charge, atom) in displaced.atomic_charges.iter().zip(shifted.atoms().iter()) {
                for gamma in 0..3 {
                    dipole[gamma] += charge * atom.position[gamma];
                }
            }
            dipole
        };
        let plus = dipole(1.0);
        let minus = dipole(-1.0);
        let mut worst = 0.0f64;
        for gamma in 0..3 {
            let fd = (plus[gamma] - minus[gamma]) / (2.0 * step);
            let analytic = model.raw_tensors[kappa][gamma][beta];
            worst = worst.max((analytic - fd).abs());
        }
        eprintln!(
            "NAC Z_model FD gate: worst |Δ| = {worst:.3e} e; Z diag = ({:+.4}, {:+.4})",
            model.raw_tensors[0][0][0], model.raw_tensors[1][0][0]
        );
        assert!(
            worst < 1.0e-6,
            "Z_model vs FD Mulliken cell dipole: worst |Δ| = {worst:.3e} e"
        );
    }
}
