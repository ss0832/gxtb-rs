// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::coordination::{
    CoordinationResult, cut_coordination_number, dcut_coordination_number_dcn,
};
use crate::error::{GxtbError, Result};
use crate::formula::special::erf;
use crate::molecule::{add_scaled, norm, scale};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ReferenceWeight {
    pub weight: f64,
    pub d_cn: f64,
    pub d_q: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4TanhParameters {
    pub cn_width: f64,
    pub a0: f64,
    pub a1: f64,
    pub x0: f64,
    pub k: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4PairCoefficients {
    pub c8: f64,
    pub rdamp: f64,
    pub dc8_dc6: f64,
    pub dc8_dr4r2_a: f64,
    pub dc8_dr4r2_b: f64,
    pub drdamp_dr4r2_a: f64,
    pub drdamp_dr4r2_b: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ThreeBodyCoefficient {
    pub c9: f64,
    pub dc9_dc6_ab: f64,
    pub dc9_dc6_ac: f64,
    pub dc9_dc6_bc: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4TwoBodyEnergy {
    pub energy: f64,
    pub d_r: f64,
    pub d_c6: f64,
    pub d_c8: f64,
    pub d_rdamp: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4RevParameters {
    pub s6: f64,
    pub s8: f64,
    pub s9: f64,
    pub a1: f64,
    pub a2: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4SRevParameters {
    pub selector: i32,
    pub base: D4RevParameters,
    pub a3: f64,
    pub a4: f64,
    pub kcn: f64,
    pub ncoord_cutoff: f64,
    /// The interactions are summed over the images of a cell, so they fade out
    /// before the cutoffs of those sums ([`fade::Fade`]). A molecule keeps
    /// every pair as it is. The calculation sets this from its molecule.
    pub periodic: bool,
}

impl Default for D4SRevParameters {
    fn default() -> Self {
        Self {
            selector: 2,
            base: D4RevParameters {
                s6: 1.0,
                s8: 0.0,
                s9: 1.826410691,
                a1: 0.0,
                a2: 8.5302496868,
            },
            a3: 0.5395219242,
            a4: 0.654,
            kcn: 16.0,
            ncoord_cutoff: 7.5,
            periodic: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4TwoBodyPair {
    pub atom_i: usize,
    pub atom_j: usize,
    pub c6: f64,
    pub c8: f64,
    pub rdamp: f64,
    pub dc6_dq: [f64; 2],
    pub dc8_dq: [f64; 2],
    pub drdamp_dq: [f64; 2],
    pub dc6_dcn: [f64; 2],
    pub dc8_dcn: [f64; 2],
    pub drdamp_dcn: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ThreeBodyTriple {
    pub atom_i: usize,
    pub atom_j: usize,
    pub atom_k: usize,
    pub c9: f64,
    pub damping: f64,
    pub ddamping_dr: [f64; 3],
    pub dc9_dq: [f64; 3],
    pub dc9_dcn: [f64; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4TwoBodyGradientResult {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub cn_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4ThreeBodyGradientResult {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub cn_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4RevGradientResult {
    pub energy: f64,
    pub two_body_energy: f64,
    pub three_body_energy: f64,
    pub charge_potential: Vec<f64>,
    pub cn_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4SRevPairwiseScfResult {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub cn_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4XtbTwoBodyDispersionResult {
    pub energy: f64,
    pub charge_potential: Vec<f64>,
    pub cn_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4ReferenceState {
    pub cn: f64,
    pub charge: f64,
    pub polarizability: Vec<f64>,
    pub r4r2: f64,
    pub weight: D4TanhParameters,
    pub gaussian_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4ElementReferenceTable {
    pub atomic_number: u8,
    pub effective_charge: f64,
    pub hardness: f64,
    pub pair_weight_factors: [f64; 118],
    pub states: Vec<D4ReferenceState>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4AtomModel {
    pub atomic_number: u8,
    pub weights: Vec<D4ReferenceWeight>,
    pub polarizability: Vec<f64>,
    pub dpolarizability_dq: Vec<f64>,
    pub dpolarizability_dcn: Vec<f64>,
    pub r4r2: f64,
    pub dr4r2_dq: f64,
    pub dr4r2_dcn: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4ModelUpdateOptions {
    pub pair_cutoff: f64,
    /// Real-space cutoff (bohr) on every pair distance inside an ATM triple.
    /// The reference tblite fork constructs its dispersion containers with
    /// `realspace_cutoff(disp3=25.0_wp, disp2=50.0_wp)` and zero smoothing
    /// width (tblite_src disp/d4.f90), i.e. a hard 25-bohr cutoff on each
    /// triple edge. Verified on octadecane (41 bohr end-to-end): with 25 the
    /// ATM energy matches the reference implementation to all printed digits (3.592090745e-3).
    pub triple_cutoff: f64,
    pub atm_damping: f64,
    pub atm_damping_derivatives: [f64; 3],
    pub atm_rational_damping: Option<D4AtmRationalDamping>,
    pub reference_charge_scaling: bool,
    pub pairwise_reference_charge_scaling: bool,
    pub xtb_atm_reference_weights: bool,
    pub xtb_atm_reference_width_factor: f64,
}

impl Default for D4ModelUpdateOptions {
    fn default() -> Self {
        Self {
            pair_cutoff: 95.0,
            triple_cutoff: crate::diagnostics::parse_or("DIAG_D4_TRIPLE_CUTOFF", 25.0),
            atm_damping: 1.0,
            atm_damping_derivatives: [0.0; 3],
            atm_rational_damping: None,
            reference_charge_scaling: true,
            pairwise_reference_charge_scaling: false,
            xtb_atm_reference_weights: false,
            xtb_atm_reference_width_factor: 6.0,
        }
    }
}

impl D4ModelUpdateOptions {
    pub fn with_srev_damping(mut self, params: D4SRevParameters) -> Self {
        self.atm_rational_damping = Some(D4AtmRationalDamping {
            a1: params.base.a1,
            a2: params.base.a2,
        });
        self
    }

    pub fn without_reference_charge_scaling(mut self) -> Self {
        self.reference_charge_scaling = false;
        self.pairwise_reference_charge_scaling = false;
        self.xtb_atm_reference_weights = false;
        self
    }

    pub fn with_pairwise_reference_charge_scaling(mut self) -> Self {
        self.reference_charge_scaling = false;
        self.pairwise_reference_charge_scaling = true;
        self.xtb_atm_reference_weights = false;
        self
    }

    pub fn with_xtb_atm_reference_weights(mut self) -> Self {
        self.reference_charge_scaling = false;
        self.pairwise_reference_charge_scaling = false;
        self.xtb_atm_reference_weights = true;
        self.xtb_atm_reference_width_factor = 6.0;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4AtmRationalDamping {
    pub a1: f64,
    pub a2: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4ModelUpdate {
    pub atom_models: Vec<D4AtomModel>,
    pub two_body_pairs: Vec<D4TwoBodyPair>,
    pub three_body_triples: Vec<D4ThreeBodyTriple>,
}

mod atm_images;
pub(crate) use atm_images::{PairCoefficient, atm_image_second};
pub(crate) mod pair_images;
mod damping_energy;
mod dual;
pub(crate) mod fade;
mod model;
mod scf_energy;

pub use damping_energy::*;
pub(crate) use dual::*;
pub use model::*;
pub use scf_energy::*;

#[cfg(test)]
mod tests {
    use super::*;

    /// PBC Phase 7 gate: the periodic D4 gradients match central FD with a
    /// SYNTHETIC linear CN model. The SCF pairwise piece returns the
    /// geometric scatter + a separate `cn_adjoint` (the caller chains it —
    /// assembly contract), so the analytic total is
    /// `gradient + Σ_i cn_adjoint_i·dcn_i`; the ATM piece takes `dcn_dxyz`
    /// and chains internally.
    #[test]
    fn periodic_d4_gradients_match_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};

        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let view = store.gxtb();
        let tables = crate::integrals::build_d4_reference_tables(&view).expect("tables");
        let frequencies = store.float_array("freq").expect("freq").to_vec();

        let a = 6.2;
        // The sums of a calculation, with pairs and edges inside both fading
        // windows. FD and analytic share the same image sets.
        let scf_cutoff = crate::formula::D4_SCF_PAIR_CUTOFF;
        let triple_cutoff = crate::formula::D4_ATM_TRIPLE_CUTOFF;
        let params = D4SRevParameters {
            periodic: true,
            ..view.d4srev_parameters().expect("d4 params")
        };
        let numbers = [11u8, 17u8];
        let base_positions = [[0.0, 0.0, 0.0], [2.6, 1.4, 0.9]];
        let charges = [0.3, -0.3];
        let base_cn = [4.0, 3.2];
        let dcn: Vec<Vec<[f64; 3]>> = vec![
            vec![[0.02, -0.01, 0.005], [-0.02, 0.01, -0.005]],
            vec![[-0.015, 0.008, 0.01], [0.015, -0.008, -0.01]],
        ];
        let lattice =
            Lattice::new([[a, 0.0, 0.0], [0.2, a, 0.0], [-0.1, 0.3, a]]).expect("lattice");
        let scf_images =
            lattice_translations_within(&lattice, scf_cutoff, 6.0).expect("scf images");
        let atm_images =
            lattice_translations_within(&lattice, triple_cutoff, 6.0).expect("atm images");

        let r4r2: Vec<f64> = numbers
            .iter()
            .map(|&z| {
                let table = tables.iter().find(|t| t.atomic_number == z).expect("table");
                table.states[0].r4r2
            })
            .collect();

        let evaluate = |displacements: &[(usize, f64)]| -> (f64, f64) {
            let mut positions = base_positions;
            let mut cn = base_cn;
            for &(component, delta) in displacements {
                positions[component / 3][component % 3] += delta;
                for i in 0..2 {
                    cn[i] += dcn[i][component / 3][component % 3] * delta;
                }
            }
            let scf = d4srev_pairwise_scf_energy_potential_images(
                &numbers,
                &positions,
                &charges,
                &cn,
                &frequencies,
                &tables,
                params,
                &scf_images,
                scf_cutoff,
            )
            .expect("scf piece");
            let (c6, dc6_dcn) =
                d4srev_pairwise_c6_matrices(&numbers, &charges, &cn, &frequencies, &tables)
                    .expect("c6 matrices");
            let atm = d4_xtb_atm_energy_gradient_images(
                &positions,
                &r4r2,
                &c6,
                &dc6_dcn,
                &dcn,
                params,
                &atm_images,
                triple_cutoff,
            )
            .expect("atm piece");
            (scf.energy, atm.energy)
        };

        let scf = d4srev_pairwise_scf_energy_potential_images(
            &numbers,
            &base_positions,
            &charges,
            &base_cn,
            &frequencies,
            &tables,
            params,
            &scf_images,
            scf_cutoff,
        )
        .expect("scf analytic");
        let (c6, dc6_dcn) =
            d4srev_pairwise_c6_matrices(&numbers, &charges, &base_cn, &frequencies, &tables)
                .expect("c6 analytic");
        let atm = d4_xtb_atm_energy_gradient_images(
            &base_positions,
            &r4r2,
            &c6,
            &dc6_dcn,
            &dcn,
            params,
            &atm_images,
            triple_cutoff,
        )
        .expect("atm analytic");

        let step = 1.0e-4;
        for component in 0..6 {
            let (scf_plus, atm_plus) = evaluate(&[(component, step)]);
            let (scf_minus, atm_minus) = evaluate(&[(component, -step)]);
            let atom = component / 3;
            let axis = component % 3;

            // SCF piece: caller-side CN chain.
            let mut analytic = scf.gradient[atom][axis];
            for i in 0..2 {
                analytic += scf.cn_adjoint[i] * dcn[i][atom][axis];
            }
            let fd = (scf_plus - scf_minus) / (2.0 * step);
            assert!(
                (analytic - fd).abs() < 1.0e-11,
                "periodic D4 SCF-piece gradient mismatch at {component}: {analytic} vs {fd}"
            );

            // ATM piece: internal CN chain.
            let fd = (atm_plus - atm_minus) / (2.0 * step);
            assert!(
                (atm.gradient[atom][axis] - fd).abs() < 1.0e-11,
                "periodic D4 ATM gradient mismatch at {component}: {} vs {fd}",
                atm.gradient[atom][axis]
            );
        }
        assert!(scf.energy.abs() > 1.0e-8 && atm.energy.abs() > 1.0e-12);
    }

    /// FD gate for the CHARGE adjoint of the periodic D4 SCF pairwise piece
    /// (`charge_potential` = ∂E/∂q). The geometry FD gate above runs at
    /// FIXED charges, so this channel is otherwise unexercised under PBC —
    /// it feeds the assembly's dq/dR response chain of the total force.
    #[test]
    fn periodic_d4_charge_potential_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};

        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let view = store.gxtb();
        let tables = crate::integrals::build_d4_reference_tables(&view).expect("tables");
        let frequencies = store.float_array("freq").expect("freq").to_vec();
        let params = view.d4srev_parameters().expect("d4 params");

        let cutoff = 60.0;
        let numbers = [8u8, 1u8, 1u8];
        let positions = [
            [0.0, 0.0, -0.143225],
            [0.0, 1.489554, 1.136548],
            [0.0, -1.489554, 1.136548],
        ];
        let cn = [1.85, 0.95, 0.95];
        let lattice =
            Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("lattice");
        let images = lattice_translations_within(&lattice, cutoff, 6.0).expect("images");

        let energy_at = |charges: &[f64]| -> f64 {
            d4srev_pairwise_scf_energy_potential_images(
                &numbers,
                &positions,
                charges,
                &cn,
                &frequencies,
                &tables,
                params,
                &images,
                cutoff,
            )
            .expect("scf piece")
            .energy
        };

        let base_charges = [-0.55, 0.275, 0.275];
        let base = d4srev_pairwise_scf_energy_potential_images(
            &numbers,
            &positions,
            &base_charges,
            &cn,
            &frequencies,
            &tables,
            params,
            &images,
            cutoff,
        )
        .expect("scf piece");

        let step = 1.0e-6;
        let mut max_dev = 0.0_f64;
        let mut max_potential = 0.0_f64;
        for atom in 0..3 {
            let mut plus = base_charges;
            plus[atom] += step;
            let mut minus = base_charges;
            minus[atom] -= step;
            let fd = (energy_at(&plus) - energy_at(&minus)) / (2.0 * step);
            let analytic = base.charge_potential[atom];
            max_dev = max_dev.max((analytic - fd).abs());
            max_potential = max_potential.max(analytic.abs());
        }
        assert!(
            max_dev < 1.0e-8,
            "periodic D4 charge potential vs FD: max dev = {max_dev:.3e}"
        );
        assert!(
            max_potential > 1.0e-6,
            "periodic D4 charge potential vacuous: {max_potential:.3e}"
        );
    }

    /// Periodic D4 gates (periodic/THEORY.md §9): the image-summed SCF
    /// pairwise piece and the image-triple xtb ATM are size-extensive on a
    /// supercell and reduce to the molecular evaluators in a huge box.
    #[test]
    fn periodic_d4_supercell_invariance_and_molecular_limit() {
        use crate::periodic::{Lattice, lattice_translations_within};

        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let view = store.gxtb();
        let tables = crate::integrals::build_d4_reference_tables(&view).expect("tables");
        let frequencies = store.float_array("freq").expect("freq").to_vec();
        let params = view.d4srev_parameters().expect("d4 params");

        // --- SCF pairwise piece: 2-atom cell, supercell size-extensivity ---
        let a = 6.2;
        let cutoff = 60.0;
        let numbers = [11u8, 17u8];
        let positions = [[0.0, 0.0, 0.0], [3.1, 3.1, 3.1]];
        let charges = [0.3, -0.3];
        let cn = [4.0, 4.0];
        let lattice = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("lattice");
        let images = lattice_translations_within(&lattice, cutoff, 0.0).expect("images");
        let unit = d4srev_pairwise_scf_energy_potential_images(
            &numbers,
            &positions,
            &charges,
            &cn,
            &frequencies,
            &tables,
            params,
            &images,
            cutoff,
        )
        .expect("periodic scf piece");

        let super_numbers = [11u8, 17, 11, 17];
        let super_positions = [
            [0.0, 0.0, 0.0],
            [3.1, 3.1, 3.1],
            [a, 0.0, 0.0],
            [a + 3.1, 3.1, 3.1],
        ];
        let super_charges = [0.3, -0.3, 0.3, -0.3];
        let super_cn = [4.0, 4.0, 4.0, 4.0];
        let super_lattice =
            Lattice::new([[2.0 * a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("supercell");
        let super_images =
            lattice_translations_within(&super_lattice, cutoff, 0.0).expect("super images");
        let doubled = d4srev_pairwise_scf_energy_potential_images(
            &super_numbers,
            &super_positions,
            &super_charges,
            &super_cn,
            &frequencies,
            &tables,
            params,
            &super_images,
            cutoff,
        )
        .expect("supercell scf piece");
        assert!(
            (doubled.energy - 2.0 * unit.energy).abs() < 1.0e-10 * unit.energy.abs().max(1.0),
            "periodic D4 SCF piece not size-extensive: {} vs 2×{}",
            doubled.energy,
            unit.energy
        );
        // Replica atoms carry identical potentials.
        for atom in 0..2 {
            assert!(
                (doubled.charge_potential[atom] - doubled.charge_potential[atom + 2]).abs()
                    < 1.0e-10,
                "replica charge potential differs"
            );
            assert!(
                (unit.charge_potential[atom] - doubled.charge_potential[atom]).abs() < 1.0e-10,
                "supercell charge potential differs from unit cell"
            );
        }

        // --- SCF pairwise piece: molecular limit in a huge box ---
        let big_box = Lattice::new([[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 400.0]])
            .expect("big box");
        let home_images = lattice_translations_within(&big_box, cutoff, 0.0).expect("home");
        let boxed = d4srev_pairwise_scf_energy_potential_images(
            &numbers,
            &positions,
            &charges,
            &cn,
            &frequencies,
            &tables,
            params,
            &home_images,
            cutoff,
        )
        .expect("boxed scf piece");
        let molecular = d4srev_pairwise_scf_energy_potential(
            &numbers,
            &positions,
            &charges,
            &cn,
            &frequencies,
            &tables,
            params,
        )
        .expect("molecular scf piece");
        assert!(
            (boxed.energy - molecular.energy).abs() < 1.0e-12,
            "molecular limit (scf piece): {} vs {}",
            boxed.energy,
            molecular.energy
        );

        // --- xtb ATM: molecular limit (3 atoms, needs real triples) ---
        let tri_numbers = [11u8, 17, 11];
        let tri_positions = [[0.0, 0.0, 0.0], [4.2, 0.0, 0.0], [1.8, 4.0, 0.5]];
        let tri_charges = [0.0, 0.0, 0.0];
        let tri_cn = [3.5, 2.5, 3.0];
        let update = d4_update_model_from_references(
            &tri_numbers,
            &tri_positions,
            &tri_charges,
            &tri_cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default()
                .with_srev_damping(params)
                .with_pairwise_reference_charge_scaling(),
        )
        .expect("neutral update");
        let dcn_zero = vec![vec![[0.0; 3]; 3]; 3];
        let molecular_atm =
            d4_xtb_atm_energy_gradient(&tri_positions, &update, &dcn_zero, params).expect("atm");

        let (c6, dc6_dcn) =
            d4srev_pairwise_c6_matrices(&tri_numbers, &tri_charges, &tri_cn, &frequencies, &tables)
                .expect("c6 matrices");
        let r4r2: Vec<f64> = update.atom_models.iter().map(|m| m.r4r2).collect();
        let triple_cutoff = 25.0;
        let tri_home = lattice_translations_within(&big_box, triple_cutoff, 0.0).expect("home");
        let boxed_atm = d4_xtb_atm_energy_gradient_images(
            &tri_positions,
            &r4r2,
            &c6,
            &dc6_dcn,
            &dcn_zero,
            params,
            &tri_home,
            triple_cutoff,
        )
        .expect("periodic atm");
        assert!(
            (boxed_atm.energy - molecular_atm.energy).abs() < 1.0e-12,
            "molecular limit (atm): {} vs {}",
            boxed_atm.energy,
            molecular_atm.energy
        );
        for atom in 0..3 {
            for axis in 0..3 {
                assert!(
                    (boxed_atm.gradient[atom][axis] - molecular_atm.gradient[atom][axis]).abs()
                        < 1.0e-12,
                    "molecular limit (atm gradient)"
                );
            }
        }

        // --- xtb ATM: supercell size-extensivity on the 2-atom crystal ---
        let (cell_c6, cell_dc6) =
            d4srev_pairwise_c6_matrices(&numbers, &[0.0, 0.0], &cn, &frequencies, &tables)
                .expect("cell c6");
        let cell_update = d4_update_model_from_references(
            &numbers,
            &positions,
            &[0.0, 0.0],
            &cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default()
                .with_srev_damping(params)
                .with_pairwise_reference_charge_scaling(),
        )
        .expect("cell update");
        let cell_r4r2: Vec<f64> = cell_update.atom_models.iter().map(|m| m.r4r2).collect();
        let atm_images =
            lattice_translations_within(&lattice, triple_cutoff, 0.0).expect("atm images");
        let cell_dcn_zero = vec![vec![[0.0; 3]; 2]; 2];
        let cell_atm = d4_xtb_atm_energy_gradient_images(
            &positions,
            &cell_r4r2,
            &cell_c6,
            &cell_dc6,
            &cell_dcn_zero,
            params,
            &atm_images,
            triple_cutoff,
        )
        .expect("cell atm");

        let (super_c6, super_dc6) = d4srev_pairwise_c6_matrices(
            &super_numbers,
            &[0.0; 4],
            &super_cn,
            &frequencies,
            &tables,
        )
        .expect("super c6");
        let super_r4r2 = [cell_r4r2[0], cell_r4r2[1], cell_r4r2[0], cell_r4r2[1]];
        let super_atm_images =
            lattice_translations_within(&super_lattice, triple_cutoff, 0.0).expect("images");
        let super_dcn_zero = vec![vec![[0.0; 3]; 4]; 4];
        let super_atm = d4_xtb_atm_energy_gradient_images(
            &super_positions,
            &super_r4r2,
            &super_c6,
            &super_dc6,
            &super_dcn_zero,
            params,
            &super_atm_images,
            triple_cutoff,
        )
        .expect("super atm");
        assert!(
            (super_atm.energy - 2.0 * cell_atm.energy).abs()
                < 1.0e-10 * cell_atm.energy.abs().max(1.0e-6),
            "periodic ATM not size-extensive: {} vs 2×{}",
            super_atm.energy,
            cell_atm.energy
        );
        assert!(
            cell_atm.energy.abs() > 1.0e-10,
            "ATM supercell test is vacuous (zero energy)"
        );
    }

    #[test]
    fn d4_weight_and_zeta_second_derivatives_match_finite_difference() {
        let h = 1.0e-6;
        // CN Gaussian weight W''.
        for &(cn, cnref, width) in &[(1.7f64, 2.0f64, 3.0f64), (0.5, 0.0, 6.0), (4.2, 3.5, 1.5)] {
            let fd = (d4_dweight_cn_dcn(cn + h, cnref, width)
                - d4_dweight_cn_dcn(cn - h, cnref, width))
                / (2.0 * h);
            let analytic = d4_d2weight_cn_dcn2(cn, cnref, width);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "W''({cn}) = {analytic} vs fd {fd}"
            );
        }
        // tanh charge scaling zeta''.
        for &(x, xref, a0, a1, x0, k) in &[
            (0.3f64, 0.1f64, 1.0f64, 0.6f64, -0.2f64, 1.4f64),
            (-0.4, 0.2, 0.8, 0.5, 0.1, 2.0),
        ] {
            let fd = (d4_dzeta_tanh_dx(x + h, xref, a0, a1, x0, k)
                - d4_dzeta_tanh_dx(x - h, xref, a0, a1, x0, k))
                / (2.0 * h);
            let analytic = d4_d2zeta_tanh_dx2(x, xref, a0, a1, x0, k);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "ζtanh''({x}) = {analytic} vs fd {fd}"
            );
        }
        // exp charge scaling zeta'' (in the regular, non-degenerate range).
        for &(a, c, qref, qmod) in &[(3.0f64, 0.9f64, 4.0f64, 5.0f64), (3.0, 0.9, -2.0, 3.0)] {
            let fd = (d4srev_dcharge_zeta_dq(a, c, qref, qmod + h)
                - d4srev_dcharge_zeta_dq(a, c, qref, qmod - h))
                / (2.0 * h);
            let analytic = d4srev_d2charge_zeta_dq2(a, c, qref, qmod);
            assert!(
                (fd - analytic).abs() < 1.0e-5,
                "ζexp''({qmod}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn d4_two_body_rational_radial_matches_energy_first_derivative() {
        // Cross-check: the radial curvature's G' reproduces the existing analytic
        // d_r of d4_two_body_rational_energy (E = -c6·G, d_r = -c6·G'); and G',G''
        // match central differences of G.
        let (s6, s8, a1, a2) = (1.0f64, 0.7f64, 0.4f64, 5.0f64);
        for &(r, c6, kappa, rdamp) in &[(4.0f64, 20.0f64, 8.0f64, 2.5f64), (6.0, 12.0, 5.0, 3.0)] {
            let rad =
                d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2);
            let energy = d4_two_body_rational_energy(r, c6, kappa * c6, rdamp, s6, s8, a1, a2);
            assert!(
                (-c6 * rad.dg_dr - energy.d_r).abs() < 1.0e-9,
                "-c6·G' = {} vs d_r {}",
                -c6 * rad.dg_dr,
                energy.d_r
            );
            let h = 1.0e-6;
            let g = |r: f64| {
                d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2).g
            };
            let dg = |r: f64| {
                d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2)
                    .dg_dr
            };
            assert!(((g(r + h) - g(r - h)) / (2.0 * h) - rad.dg_dr).abs() < 1.0e-6);
            assert!(((dg(r + h) - dg(r - h)) / (2.0 * h) - rad.d2g_dr2).abs() < 1.0e-6);
        }
    }

    #[test]
    fn d4_two_body_pair_energy_second_derivatives_match_finite_difference() {
        // E = -c6(v)·G(r), c6 QUADRATIC in the 4 descriptors (q_i,q_j,CN_i,CN_j).
        // Validate the assembled grad[5]/Hess[5][5] in (r, q_i,q_j,CN_i,CN_j) vs a
        // central-FD gradient + 4-corner-FD Hessian of the pair energy.
        let (s6, s8, kappa, rdamp, a1, a2) = (1.0f64, 0.7f64, 8.0f64, 2.5f64, 0.4f64, 5.0f64);
        let c6_0 = 18.0f64;
        // c6(d) = c6_0 + Σ p[k] d_k + ½ Σ Q[k][l] d_k d_l, d = (q_i,q_j,CN_i,CN_j).
        let p = [0.6f64, -0.4, 1.1, -0.7];
        let q_mat = [
            [0.20f64, 0.05, -0.03, 0.02],
            [0.05, -0.10, 0.04, -0.01],
            [-0.03, 0.04, 0.15, 0.06],
            [0.02, -0.01, 0.06, -0.08],
        ];
        let v0 = [4.2f64, 0.12, -0.30, 2.1, 3.4];
        let c6_at = |d: [f64; 4]| -> f64 {
            let mut c6 = c6_0;
            for k in 0..4 {
                c6 += p[k] * d[k];
                for l in 0..4 {
                    c6 += 0.5 * q_mat[k][l] * d[k] * d[l];
                }
            }
            c6
        };
        let g_at = |r: f64| {
            d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2).g
        };
        let energy = |v: [f64; 5]| -> f64 { -c6_at([v[1], v[2], v[3], v[4]]) * g_at(v[0]) };

        // ∂c6/∂d_k = p[k] + Σ_l Q[k][l] d_l, evaluated at the actual descriptor
        // point (q_i,q_j,CN_i,CN_j) = v0[1..5]; ∂²c6/∂d_k∂d_l = Q[k][l] (constant).
        let dvals = [v0[1], v0[2], v0[3], v0[4]];
        let mut dc6 = [0.0f64; 4];
        for k in 0..4 {
            dc6[k] = p[k] + (0..4).map(|l| q_mat[k][l] * dvals[l]).sum::<f64>();
        }
        let d2c6 = q_mat;
        let result = d4_two_body_pair_energy_second_derivatives(
            v0[0],
            c6_at([v0[1], v0[2], v0[3], v0[4]]),
            dc6,
            d2c6,
            s6,
            s8,
            kappa,
            rdamp,
            a1,
            a2,
        );

        let h = 1.0e-4;
        for k in 0..5 {
            let mut vp = v0;
            vp[k] += h;
            let mut vm = v0;
            vm[k] -= h;
            let fd = (energy(vp) - energy(vm)) / (2.0 * h);
            assert!(
                (result.gradient[k] - fd).abs() < 1.0e-6,
                "grad[{k}] = {} vs fd {fd}",
                result.gradient[k]
            );
        }
        for a in 0..5 {
            for b in 0..5 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    energy(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 1.0e-5,
                    "H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }

    #[test]
    fn d4_reference_weights_second_derivatives_match_finite_difference() {
        // The normalized reference-weight second derivatives (d_cn2/d_cndq/d_q2)
        // vs FD of the analytic first derivatives (d_cn/d_q from d4_reference_weights),
        // and the first-derivative/value fields reproduce d4_reference_weights.
        let params = vec![
            D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.6,
                x0: -0.2,
                k: 1.4,
            },
            D4TanhParameters {
                cn_width: 4.0,
                a0: 1.0,
                a1: 0.5,
                x0: 0.1,
                k: 2.0,
            },
        ];
        let ref_cn = [0.5f64, 2.3];
        let ref_q = [0.15f64, -0.25];
        let (cn, q) = (1.4f64, 0.08);
        let w2 = d4_reference_weights_second_derivatives(cn, q, &ref_cn, &ref_q, &params);
        let w1 = d4_reference_weights(cn, q, &ref_cn, &ref_q, &params);
        let h = 1.0e-6;
        let dcn = |cn: f64, q: f64, a: usize| {
            d4_reference_weights(cn, q, &ref_cn, &ref_q, &params)[a].d_cn
        };
        let dq = |cn: f64, q: f64, a: usize| {
            d4_reference_weights(cn, q, &ref_cn, &ref_q, &params)[a].d_q
        };
        for a in 0..w2.len() {
            assert!((w2[a].weight - w1[a].weight).abs() < 1.0e-12);
            assert!((w2[a].d_cn - w1[a].d_cn).abs() < 1.0e-12);
            assert!((w2[a].d_q - w1[a].d_q).abs() < 1.0e-12);
            assert!(
                (w2[a].d_cn2 - (dcn(cn + h, q, a) - dcn(cn - h, q, a)) / (2.0 * h)).abs() < 1.0e-6
            );
            assert!(
                (w2[a].d_q2 - (dq(cn, q + h, a) - dq(cn, q - h, a)) / (2.0 * h)).abs() < 1.0e-6
            );
            // Mixed: ∂(d_cn)/∂q must equal ∂(d_q)/∂cn (symmetry) and d_cndq.
            let mixed_a = (dcn(cn, q + h, a) - dcn(cn, q - h, a)) / (2.0 * h);
            let mixed_b = (dq(cn + h, q, a) - dq(cn - h, q, a)) / (2.0 * h);
            assert!((w2[a].d_cndq - mixed_a).abs() < 1.0e-6);
            assert!((w2[a].d_cndq - mixed_b).abs() < 1.0e-6);
        }
    }

    #[test]
    fn d4_c6_second_derivatives_match_finite_difference() {
        // End-to-end: reference-weight 2nd derivs → weighted-polarizability
        // contraction → bilinear C6 assembly, vs a 4-corner FD of the true
        // C6(q_i,q_j,CN_i,CN_j) = I(α_i(v), α_j(v)) rebuilt via d4_reference_weights.
        let freqs = vec![0.0f64, 0.5, 1.2, 2.0];
        let params = vec![
            D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.6,
                x0: -0.2,
                k: 1.4,
            },
            D4TanhParameters {
                cn_width: 4.0,
                a0: 1.0,
                a1: 0.5,
                x0: 0.1,
                k: 2.0,
            },
        ];
        let ref_cn = [0.5f64, 2.3];
        let ref_q = [0.15f64, -0.25];
        let pol_i = [vec![1.2f64, 0.7, 0.3, 0.1], vec![0.9, 0.5, 0.2, 0.05]];
        let pol_j = [vec![1.0f64, 0.6, 0.25, 0.08], vec![0.8, 0.45, 0.18, 0.04]];
        let v0 = [0.08f64, -0.12, 1.4, 2.1]; // (q_i, q_j, CN_i, CN_j)

        let build_atom = |cn: f64, q: f64, pol: &[Vec<f64>]| {
            let w2 = d4_reference_weights_second_derivatives(cn, q, &ref_cn, &ref_q, &params);
            let refs: Vec<&[f64]> = pol.iter().map(|p| p.as_slice()).collect();
            d4_atom_polarizability_derivatives(&w2, &refs, freqs.len()).unwrap()
        };
        let ai = build_atom(v0[2], v0[0], &pol_i);
        let aj = build_atom(v0[3], v0[1], &pol_j);
        let result = d4_c6_second_derivatives(&freqs, &ai, &aj).unwrap();

        let alpha = |cn: f64, q: f64, pol: &[Vec<f64>]| -> Vec<f64> {
            let w = d4_reference_weights(cn, q, &ref_cn, &ref_q, &params);
            let mut a = vec![0.0; freqs.len()];
            for (wa, p) in w.iter().zip(pol.iter()) {
                for (f, &pf) in p.iter().enumerate() {
                    a[f] += wa.weight * pf;
                }
            }
            a
        };
        let c6 = |v: [f64; 4]| -> f64 {
            let ai = alpha(v[2], v[0], &pol_i);
            let aj = alpha(v[3], v[1], &pol_j);
            d4_dynamic_polarizability_integral(&freqs, &ai, &aj).unwrap()
        };

        assert!((result.value - c6(v0)).abs() < 1.0e-12);
        let h = 1.0e-5;
        for k in 0..4 {
            let mut vp = v0;
            vp[k] += h;
            let mut vm = v0;
            vm[k] -= h;
            let fd = (c6(vp) - c6(vm)) / (2.0 * h);
            assert!(
                (result.gradient[k] - fd).abs() < 1.0e-7,
                "grad[{k}] = {} vs fd {fd}",
                result.gradient[k]
            );
        }
        for a in 0..4 {
            for b in 0..4 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    c6(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 1.0e-6,
                    "H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }

    #[test]
    fn d4_update_atom_model_second_matches_first_order_and_fd() {
        // The Hessian-only second-order atom-model builder must (a) reproduce the
        // production d4_update_atom_model's polarizability value + first (CN,q)
        // derivatives EXACTLY (so wiring the Hessian never perturbs energy/gradient),
        // and (b) have its second derivatives match a central FD of the production
        // first derivatives. This is the end-to-end "wire c6 d²c6" validation:
        // reference table + (cn,q) → D4PolarizabilityDerivatives with all d² fields.
        let freqs = vec![0.0f64, 0.4, 1.0, 1.8];
        let mk_state = |cn: f64, charge: f64, pol: Vec<f64>| D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2: 3.1,
            weight: D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count: 1,
        };
        let table = D4ElementReferenceTable {
            atomic_number: 6,
            effective_charge: 4.0,
            hardness: 0.5,
            pair_weight_factors: [0.0; 118],
            states: vec![
                mk_state(0.6, 0.10, vec![1.3, 0.8, 0.35, 0.12]),
                mk_state(2.4, -0.20, vec![1.0, 0.6, 0.25, 0.08]),
            ],
        };
        let (cn0, q0) = (1.5f64, 0.05f64);
        let m1 = d4_update_atom_model(6, cn0, q0, &freqs, &table).unwrap();
        let m2 = d4_update_atom_model_second(6, cn0, q0, &freqs, &table).unwrap();
        for f in 0..freqs.len() {
            assert!((m2.alpha[f] - m1.polarizability[f]).abs() < 1.0e-12);
            assert!((m2.dalpha_dq[f] - m1.dpolarizability_dq[f]).abs() < 1.0e-12);
            assert!((m2.dalpha_dcn[f] - m1.dpolarizability_dcn[f]).abs() < 1.0e-12);
        }
        let h = 1.0e-6;
        let dq = |cn: f64, q: f64| {
            d4_update_atom_model(6, cn, q, &freqs, &table)
                .unwrap()
                .dpolarizability_dq
        };
        let dcn = |cn: f64, q: f64| {
            d4_update_atom_model(6, cn, q, &freqs, &table)
                .unwrap()
                .dpolarizability_dcn
        };
        for f in 0..freqs.len() {
            let fd_q2 = (dq(cn0, q0 + h)[f] - dq(cn0, q0 - h)[f]) / (2.0 * h);
            let fd_cn2 = (dcn(cn0 + h, q0)[f] - dcn(cn0 - h, q0)[f]) / (2.0 * h);
            // Mixed via ∂(dα/dcn)/∂q (equals ∂(dα/dq)/∂cn by symmetry).
            let fd_cndq = (dcn(cn0, q0 + h)[f] - dcn(cn0, q0 - h)[f]) / (2.0 * h);
            assert!(
                (m2.d2alpha_dq2[f] - fd_q2).abs() < 1.0e-6,
                "d2alpha_dq2[{f}] = {} vs fd {fd_q2}",
                m2.d2alpha_dq2[f]
            );
            assert!(
                (m2.d2alpha_dcn2[f] - fd_cn2).abs() < 1.0e-6,
                "d2alpha_dcn2[{f}] = {} vs fd {fd_cn2}",
                m2.d2alpha_dcn2[f]
            );
            assert!(
                (m2.d2alpha_dqdcn[f] - fd_cndq).abs() < 1.0e-6,
                "d2alpha_dqdcn[{f}] = {} vs fd {fd_cndq}",
                m2.d2alpha_dqdcn[f]
            );
        }
    }

    #[test]
    fn d4_three_body_c9_second_derivatives_match_finite_difference() {
        // C9 gradient vs d4_three_body_c9's analytic dc9_dc6, and the Hessian vs a
        // 4-corner FD of C9 in the three pair coefficients (C6_ab, C6_ac, C6_bc).
        let v0 = [12.0f64, 18.0, 9.0];
        let d2 = d4_three_body_c9_second_derivatives(v0[0], v0[1], v0[2]);
        let c9 = |v: [f64; 3]| -(v[0] * v[1] * v[2]).abs().sqrt();
        assert!((d2.value - c9(v0)).abs() < 1.0e-12);
        let analytic1 = d4_three_body_c9(v0[0], v0[1], v0[2]);
        assert!((d2.gradient[0] - analytic1.dc9_dc6_ab).abs() < 1.0e-12);
        assert!((d2.gradient[1] - analytic1.dc9_dc6_ac).abs() < 1.0e-12);
        assert!((d2.gradient[2] - analytic1.dc9_dc6_bc).abs() < 1.0e-12);
        let h = 1.0e-4;
        for a in 0..3 {
            for b in 0..3 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    c9(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (d2.hessian[a][b] - fd).abs() < 1.0e-5,
                    "C9 H[{a}][{b}] = {} vs fd {fd}",
                    d2.hessian[a][b]
                );
            }
        }
    }

    #[test]
    fn xtb_screened_atm_triple_geometry_hessian_matches_energy_fd() {
        // The semi-analytic (analytic-gradient central-diff) 9×9 geometry Hessian
        // of one screened-ATM triple, at FIXED descriptor parameters (c9 and the
        // element-constant edge radii c_ij/c_jk/c_ik), must match a 4-corner FD of
        // the screened-ATM ENERGY. Non-degenerate scalene triangle; the radial
        // screening f_damp(r) IS recomputed at the displaced distances (only the
        // parameters are held fixed). Also checks the c9-linearity invariant
        // E = c9·(∂E/∂c9) and the c9_adjoint geometry gradient vs FD.
        let params = D4SRevParameters::default();
        let pos = [[0.0f64, 0.1, 0.0], [3.0, -0.2, 0.1], [0.6, 2.5, -0.3]];
        let (c9, c_ij, c_jk, c_ik) = (-6.0f64, 5.2f64, 4.7f64, 5.9f64);
        let step = 1.0e-4;
        let result = xtb_screened_atm_triple_geometry_hessian(
            pos[0], pos[1], pos[2], c9, c_ij, c_jk, c_ik, params, step,
        );

        // c9-linearity: E = c9 · (∂E/∂c9).
        assert!(
            (result.energy - c9 * result.c9_adjoint).abs() < 1.0e-10,
            "E {} vs c9·adjoint {}",
            result.energy,
            c9 * result.c9_adjoint
        );

        let energy = |coords: [[f64; 3]; 3]| {
            xtb_screened_atm_energy_dual(
                coords[0], coords[1], coords[2], c9, c_ij, c_jk, c_ik, params,
            )
            .energy
        };
        let c9adj = |coords: [[f64; 3]; 3]| {
            xtb_screened_atm_energy_dual(
                coords[0], coords[1], coords[2], c9, c_ij, c_jk, c_ik, params,
            )
            .c9_adjoint
        };
        let h = 1.0e-4;
        for a in 0..9 {
            // c9_adjoint geometry gradient vs central FD.
            let (aa, ax) = (a / 3, a % 3);
            let mut cp = pos;
            cp[aa][ax] += h;
            let mut cm = pos;
            cm[aa][ax] -= h;
            let fd_adj = (c9adj(cp) - c9adj(cm)) / (2.0 * h);
            assert!(
                (result.c9_adjoint_gradient[a] - fd_adj).abs() < 1.0e-6,
                "c9_adjoint_grad[{a}] = {} vs fd {fd_adj}",
                result.c9_adjoint_gradient[a]
            );
            for b in 0..9 {
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| {
                    let mut c = pos;
                    c[aa][ax] += sa * h;
                    c[ba][bx] += sb * h;
                    energy(c)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 2.0e-5,
                    "ATM geom H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }

    /// NaN safety: as qmod -> 0+ the zeta inner exponential overflows while the
    /// zeta value underflows; the derivative must not produce inf*0 = NaN.
    #[test]
    fn charge_zeta_and_derivative_finite_at_degenerate_qmod() {
        let a = 3.0;
        let c = 0.9;
        for &qref in &[4.0, -4.0, 0.0] {
            for &qmod in &[0.0, 1.0e-300, 1.0e-12, -1.0e-300, -2.0, 5.0] {
                let zeta = d4srev_charge_zeta(a, c, qref, qmod);
                assert!(zeta.is_finite(), "zeta(qref={qref}, qmod={qmod}) = {zeta}");
                let dzeta = d4srev_dcharge_zeta_dq(a, c, qref, qmod);
                assert!(
                    dzeta.is_finite(),
                    "dzeta(qref={qref}, qmod={qmod}) = {dzeta}"
                );
            }
        }
        // Regular-range value unchanged by the guard.
        let reference = (a * (1.0 - (c * (1.0 - 4.0 / 5.0)).exp())).exp();
        assert!((d4srev_charge_zeta(a, c, 4.0, 5.0) - reference).abs() < 1.0e-15);
    }

    fn sample_params() -> D4RevParameters {
        D4RevParameters {
            s6: 1.0,
            s8: 0.7,
            s9: 0.5,
            a1: 0.4,
            a2: 5.0,
        }
    }

    fn sample_reference_table(atomic_number: u8, scale: f64) -> D4ElementReferenceTable {
        D4ElementReferenceTable {
            atomic_number,
            effective_charge: f64::from(atomic_number),
            hardness: 0.5,
            pair_weight_factors: [0.8; 118],
            states: vec![
                D4ReferenceState {
                    cn: 1.0,
                    charge: -0.2,
                    polarizability: vec![scale * 2.0, scale * 1.2, scale * 0.5],
                    r4r2: scale * 1.4,
                    weight: D4TanhParameters {
                        cn_width: 0.9,
                        a0: 1.0,
                        a1: 0.2,
                        x0: -0.1,
                        k: 0.4,
                    },
                    gaussian_count: 1,
                },
                D4ReferenceState {
                    cn: 3.0,
                    charge: 0.3,
                    polarizability: vec![scale * 3.0, scale * 1.8, scale * 0.9],
                    r4r2: scale * 1.8,
                    weight: D4TanhParameters {
                        cn_width: 0.7,
                        a0: 1.0,
                        a1: 0.3,
                        x0: 0.2,
                        k: 0.5,
                    },
                    gaussian_count: 1,
                },
            ],
        }
    }

    fn sample_positions(atom0_x: f64) -> Vec<[f64; 3]> {
        vec![[atom0_x, 0.1, 0.0], [3.0, -0.2, 0.1], [0.6, 2.5, -0.3]]
    }

    fn sample_dcn() -> Vec<Vec<[f64; 3]>> {
        let mut dcn = vec![vec![[0.0; 3]; 3]; 3];
        dcn[0][0][0] = 0.15;
        dcn[1][0][0] = -0.10;
        dcn[2][0][0] = 0.04;
        dcn
    }

    fn sample_pair(cn_shift: f64) -> D4TwoBodyPair {
        D4TwoBodyPair {
            atom_i: 0,
            atom_j: 1,
            c6: 12.0 + 0.8 * cn_shift,
            c8: 140.0 - 1.1 * cn_shift,
            rdamp: 2.1 + 0.05 * cn_shift,
            dc6_dq: [0.3, -0.2],
            dc8_dq: [0.4, 0.1],
            drdamp_dq: [0.02, -0.01],
            dc6_dcn: [0.8, -0.3],
            dc8_dcn: [-1.1, 0.5],
            drdamp_dcn: [0.05, -0.02],
        }
    }

    fn sample_triple(c9_shift: f64, damping_shift: f64) -> D4ThreeBodyTriple {
        D4ThreeBodyTriple {
            atom_i: 0,
            atom_j: 1,
            atom_k: 2,
            c9: -6.0 + c9_shift,
            damping: 0.85 + damping_shift,
            ddamping_dr: [0.03, -0.02, 0.01],
            dc9_dq: [0.11, -0.07, 0.05],
            dc9_dcn: [0.7, -0.4, 0.2],
        }
    }

    fn distance(positions: &[[f64; 3]], i: usize, j: usize) -> f64 {
        norm([
            positions[i][0] - positions[j][0],
            positions[i][1] - positions[j][1],
            positions[i][2] - positions[j][2],
        ])
    }

    fn triple_damping_shift(
        base: &[[f64; 3]],
        shifted: &[[f64; 3]],
        triple: D4ThreeBodyTriple,
    ) -> f64 {
        let base_r = [
            distance(base, triple.atom_i, triple.atom_j),
            distance(base, triple.atom_i, triple.atom_k),
            distance(base, triple.atom_j, triple.atom_k),
        ];
        let shifted_r = [
            distance(shifted, triple.atom_i, triple.atom_j),
            distance(shifted, triple.atom_i, triple.atom_k),
            distance(shifted, triple.atom_j, triple.atom_k),
        ];
        (0..3)
            .map(|edge| triple.ddamping_dr[edge] * (shifted_r[edge] - base_r[edge]))
            .sum()
    }

    #[test]
    fn d4_cn_weight_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        let fd = (d4_weight_cn(1.2 + h, 1.0, 2.5) - d4_weight_cn(1.2 - h, 1.0, 2.5)) / (2.0 * h);
        assert!((fd - d4_dweight_cn_dcn(1.2, 1.0, 2.5)).abs() < 1.0e-10);
    }

    #[test]
    fn d4_pair_energy_distance_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        let value = |r| d4_two_body_rational_energy(r, 12.0, 140.0, 2.1, 1.0, 0.8, 0.4, 5.0);
        let fd = (value(4.0 + h).energy - value(4.0 - h).energy) / (2.0 * h);
        assert!((fd - value(4.0).d_r).abs() < 1.0e-8);
    }

    #[test]
    fn d4_screened_pair_energy_derivatives_match_finite_difference() {
        let params = D4SRevParameters::default();
        let h = 1.0e-6;
        let value_r = |r| d4_two_body_screened_energy(r, 12.0, 140.0, 2.1, params);
        let fd_r = (value_r(4.0 + h).energy - value_r(4.0 - h).energy) / (2.0 * h);
        assert!((fd_r - value_r(4.0).d_r).abs() < 1.0e-8);

        let value_rdamp = |rdamp| d4_two_body_screened_energy(4.0, 12.0, 140.0, rdamp, params);
        let fd_rdamp = (value_rdamp(2.1 + h).energy - value_rdamp(2.1 - h).energy) / (2.0 * h);
        assert!((fd_rdamp - value_rdamp(2.1).d_rdamp).abs() < 1.0e-8);
    }

    #[test]
    fn d4_three_body_rational_damping_derivative_matches_finite_difference() {
        let r_ab = 1.7;
        let r_ac = 1.9;
        let r_bc = 2.8;
        let rdamp_ab = 3.9;
        let rdamp_ac = 3.9;
        let rdamp_bc = 3.5;
        let a1 = 0.0;
        let a2 = 8.5302496868;
        let h = 1.0e-6;
        let (value, derivs) =
            d4_three_body_rational_damping(r_ab, r_ac, r_bc, rdamp_ab, rdamp_ac, rdamp_bc, a1, a2);
        let plus = d4_three_body_rational_damping(
            r_ab + h,
            r_ac,
            r_bc,
            rdamp_ab,
            rdamp_ac,
            rdamp_bc,
            a1,
            a2,
        )
        .0;
        let minus = d4_three_body_rational_damping(
            r_ab - h,
            r_ac,
            r_bc,
            rdamp_ab,
            rdamp_ac,
            rdamp_bc,
            a1,
            a2,
        )
        .0;
        let fd = (plus - minus) / (2.0 * h);
        assert!(value > 0.0);
        assert!((fd - derivs[0]).abs() < 1.0e-12);
    }

    #[test]
    fn d4_dynamic_polarizability_integral_uses_frequency_grid() {
        let c6 = d4_dynamic_polarizability_integral(
            &[0.0, 0.5, 1.0],
            &[2.0, 2.0, 2.0],
            &[3.0, 3.0, 3.0],
        )
        .unwrap();
        assert!((c6 - 18.0 / std::f64::consts::PI).abs() < 1.0e-12);
    }

    #[test]
    fn d4_reference_model_update_derivatives_match_finite_difference() {
        let frequencies = [0.0, 0.5, 1.0];
        let tables = vec![
            sample_reference_table(1, 1.0),
            sample_reference_table(6, 1.5),
        ];
        let atomic_numbers = [1, 6, 1];
        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let charges = [0.1, -0.2, 0.05];
        let cn = [1.4, 2.2, 1.1];
        let update = d4_update_model_from_references(
            &atomic_numbers,
            &positions,
            &charges,
            &cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default(),
        )
        .unwrap();
        assert_eq!(update.two_body_pairs.len(), 3);
        assert_eq!(update.three_body_triples.len(), 1);
        let pair = update
            .two_body_pairs
            .iter()
            .find(|pair| pair.atom_i == 0 && pair.atom_j == 1)
            .copied()
            .unwrap();

        let h = 1.0e-6;
        let mut plus_q = charges;
        let mut minus_q = charges;
        plus_q[0] += h;
        minus_q[0] -= h;
        let plus = d4_update_model_from_references(
            &atomic_numbers,
            &positions,
            &plus_q,
            &cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default(),
        )
        .unwrap();
        let minus = d4_update_model_from_references(
            &atomic_numbers,
            &positions,
            &minus_q,
            &cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default(),
        )
        .unwrap();
        let plus_pair = plus
            .two_body_pairs
            .iter()
            .find(|pair| pair.atom_i == 0 && pair.atom_j == 1)
            .unwrap();
        let minus_pair = minus
            .two_body_pairs
            .iter()
            .find(|pair| pair.atom_i == 0 && pair.atom_j == 1)
            .unwrap();
        let dc6_fd = (plus_pair.c6 - minus_pair.c6) / (2.0 * h);
        let dc8_fd = (plus_pair.c8 - minus_pair.c8) / (2.0 * h);
        assert!((dc6_fd - pair.dc6_dq[0]).abs() < 1.0e-7);
        assert!((dc8_fd - pair.dc8_dq[0]).abs() < 1.0e-7);
        let dc9_dq_fd =
            (plus.three_body_triples[0].c9 - minus.three_body_triples[0].c9) / (2.0 * h);
        assert!((dc9_dq_fd - update.three_body_triples[0].dc9_dq[0]).abs() < 1.0e-7);

        let mut plus_cn = cn;
        let mut minus_cn = cn;
        plus_cn[0] += h;
        minus_cn[0] -= h;
        let plus = d4_update_model_from_references(
            &atomic_numbers,
            &positions,
            &charges,
            &plus_cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default(),
        )
        .unwrap();
        let minus = d4_update_model_from_references(
            &atomic_numbers,
            &positions,
            &charges,
            &minus_cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default(),
        )
        .unwrap();
        let plus_triple = plus.three_body_triples[0];
        let minus_triple = minus.three_body_triples[0];
        let dc9_fd = (plus_triple.c9 - minus_triple.c9) / (2.0 * h);
        assert!((dc9_fd - update.three_body_triples[0].dc9_dcn[0]).abs() < 1.0e-7);
    }

    #[test]
    fn d4_reference_weights_are_normalized_with_zero_derivative_sum() {
        let params = vec![
            D4TanhParameters {
                cn_width: 2.0,
                a0: 1.0,
                a1: 0.3,
                x0: 0.1,
                k: 0.4,
            },
            D4TanhParameters {
                cn_width: 1.5,
                a0: 1.0,
                a1: 0.2,
                x0: -0.2,
                k: 0.3,
            },
        ];
        let weights = d4_reference_weights(1.2, -0.1, &[1.0, 2.0], &[0.0, -0.2], &params);
        let sum_w: f64 = weights.iter().map(|entry| entry.weight).sum();
        let sum_dcn: f64 = weights.iter().map(|entry| entry.d_cn).sum();
        assert!((sum_w - 1.0).abs() < 1.0e-12);
        assert!(sum_dcn.abs() < 1.0e-12);
    }

    #[test]
    fn d4_two_body_gradient_matches_finite_difference_and_reports_values() {
        let positions = sample_positions(0.0);
        let dcn = sample_dcn();
        let params = sample_params();
        let pair = sample_pair(0.0);
        let result =
            d4_two_body_energy_potential_gradient(&positions, &[pair], &dcn, params).unwrap();
        let h = 1.0e-6;
        let plus_positions = sample_positions(h);
        let minus_positions = sample_positions(-h);
        let dc6_dx = pair.dc6_dcn[0] * dcn[0][0][0] + pair.dc6_dcn[1] * dcn[1][0][0];
        let dc8_dx = pair.dc8_dcn[0] * dcn[0][0][0] + pair.dc8_dcn[1] * dcn[1][0][0];
        let drdamp_dx = pair.drdamp_dcn[0] * dcn[0][0][0] + pair.drdamp_dcn[1] * dcn[1][0][0];
        let mut plus_pair = pair;
        let mut minus_pair = pair;
        plus_pair.c6 += h * dc6_dx;
        plus_pair.c8 += h * dc8_dx;
        plus_pair.rdamp += h * drdamp_dx;
        minus_pair.c6 -= h * dc6_dx;
        minus_pair.c8 -= h * dc8_dx;
        minus_pair.rdamp -= h * drdamp_dx;
        let e_plus =
            d4_two_body_energy_potential_gradient(&plus_positions, &[plus_pair], &[], params)
                .unwrap()
                .energy;
        let e_minus =
            d4_two_body_energy_potential_gradient(&minus_positions, &[minus_pair], &[], params)
                .unwrap()
                .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "d4_2b_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-8);
    }

    #[test]
    fn d4_charge_potential_matches_finite_difference() {
        let positions = sample_positions(0.0);
        let params = sample_params();
        let pair = sample_pair(0.0);
        let result =
            d4_two_body_energy_potential_gradient(&positions, &[pair], &[], params).unwrap();
        let h = 1.0e-6;
        let mut plus = pair;
        let mut minus = pair;
        plus.c6 += h * pair.dc6_dq[0];
        plus.c8 += h * pair.dc8_dq[0];
        plus.rdamp += h * pair.drdamp_dq[0];
        minus.c6 -= h * pair.dc6_dq[0];
        minus.c8 -= h * pair.dc8_dq[0];
        minus.rdamp -= h * pair.drdamp_dq[0];
        let e_plus = d4_two_body_energy_potential_gradient(&positions, &[plus], &[], params)
            .unwrap()
            .energy;
        let e_minus = d4_two_body_energy_potential_gradient(&positions, &[minus], &[], params)
            .unwrap()
            .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.charge_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn d4_three_body_charge_potential_matches_finite_difference() {
        let positions = sample_positions(0.0);
        let params = sample_params();
        let triple = sample_triple(0.0, 0.0);
        let result =
            d4_three_body_atm_energy_gradient(&positions, &[triple], &[], params.s9).unwrap();
        let h = 1.0e-6;
        let plus_triple = sample_triple(h * triple.dc9_dq[0], 0.0);
        let minus_triple = sample_triple(-h * triple.dc9_dq[0], 0.0);
        let e_plus = d4_three_body_atm_energy_gradient(&positions, &[plus_triple], &[], params.s9)
            .unwrap()
            .energy;
        let e_minus =
            d4_three_body_atm_energy_gradient(&positions, &[minus_triple], &[], params.s9)
                .unwrap()
                .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.charge_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn d4_revd4_charge_potential_includes_atm_finite_difference() {
        let positions = sample_positions(0.0);
        let params = sample_params();
        let pair = sample_pair(0.0);
        let triple = sample_triple(0.0, 0.0);
        let result =
            d4_revd4_energy_potential_gradient(&positions, &[pair], &[triple], &[], params)
                .unwrap();
        let h = 1.0e-6;
        let mut plus_pair = pair;
        let mut minus_pair = pair;
        plus_pair.c6 += h * pair.dc6_dq[0];
        plus_pair.c8 += h * pair.dc8_dq[0];
        plus_pair.rdamp += h * pair.drdamp_dq[0];
        minus_pair.c6 -= h * pair.dc6_dq[0];
        minus_pair.c8 -= h * pair.dc8_dq[0];
        minus_pair.rdamp -= h * pair.drdamp_dq[0];
        let plus_triple = sample_triple(h * triple.dc9_dq[0], 0.0);
        let minus_triple = sample_triple(-h * triple.dc9_dq[0], 0.0);
        let e_plus = d4_revd4_energy_potential_gradient(
            &positions,
            &[plus_pair],
            &[plus_triple],
            &[],
            params,
        )
        .unwrap()
        .energy;
        let e_minus = d4_revd4_energy_potential_gradient(
            &positions,
            &[minus_pair],
            &[minus_triple],
            &[],
            params,
        )
        .unwrap()
        .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.charge_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn d4_three_body_gradient_matches_finite_difference() {
        let positions = sample_positions(0.0);
        let dcn = sample_dcn();
        let params = sample_params();
        let triple = sample_triple(0.0, 0.0);
        let result =
            d4_three_body_atm_energy_gradient(&positions, &[triple], &dcn, params.s9).unwrap();
        let h = 1.0e-6;
        let plus_positions = sample_positions(h);
        let minus_positions = sample_positions(-h);
        let dc9_dx = triple.dc9_dcn[0] * dcn[0][0][0]
            + triple.dc9_dcn[1] * dcn[1][0][0]
            + triple.dc9_dcn[2] * dcn[2][0][0];
        let plus_triple = sample_triple(
            h * dc9_dx,
            triple_damping_shift(&positions, &plus_positions, triple),
        );
        let minus_triple = sample_triple(
            -h * dc9_dx,
            triple_damping_shift(&positions, &minus_positions, triple),
        );
        let e_plus =
            d4_three_body_atm_energy_gradient(&plus_positions, &[plus_triple], &[], params.s9)
                .unwrap()
                .energy;
        let e_minus =
            d4_three_body_atm_energy_gradient(&minus_positions, &[minus_triple], &[], params.s9)
                .unwrap()
                .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-8);
    }

    #[test]
    fn d4_revd4_gradient_matches_finite_difference_and_reports_values() {
        let positions = sample_positions(0.0);
        let dcn = sample_dcn();
        let params = sample_params();
        let pair = sample_pair(0.0);
        let triple = sample_triple(0.0, 0.0);
        let result =
            d4_revd4_energy_potential_gradient(&positions, &[pair], &[triple], &dcn, params)
                .unwrap();
        let h = 1.0e-6;
        let plus_positions = sample_positions(h);
        let minus_positions = sample_positions(-h);
        let dc9_dx = triple.dc9_dcn[0] * dcn[0][0][0]
            + triple.dc9_dcn[1] * dcn[1][0][0]
            + triple.dc9_dcn[2] * dcn[2][0][0];
        let dc6_dx = pair.dc6_dcn[0] * dcn[0][0][0] + pair.dc6_dcn[1] * dcn[1][0][0];
        let dc8_dx = pair.dc8_dcn[0] * dcn[0][0][0] + pair.dc8_dcn[1] * dcn[1][0][0];
        let drdamp_dx = pair.drdamp_dcn[0] * dcn[0][0][0] + pair.drdamp_dcn[1] * dcn[1][0][0];
        let mut plus_pair = pair;
        let mut minus_pair = pair;
        plus_pair.c6 += h * dc6_dx;
        plus_pair.c8 += h * dc8_dx;
        plus_pair.rdamp += h * drdamp_dx;
        minus_pair.c6 -= h * dc6_dx;
        minus_pair.c8 -= h * dc8_dx;
        minus_pair.rdamp -= h * drdamp_dx;
        let plus_triple = sample_triple(
            h * dc9_dx,
            triple_damping_shift(&positions, &plus_positions, triple),
        );
        let minus_triple = sample_triple(
            -h * dc9_dx,
            triple_damping_shift(&positions, &minus_positions, triple),
        );
        let e_plus = d4_revd4_energy_potential_gradient(
            &plus_positions,
            &[plus_pair],
            &[plus_triple],
            &[],
            params,
        )
        .unwrap()
        .energy;
        let e_minus = d4_revd4_energy_potential_gradient(
            &minus_positions,
            &[minus_pair],
            &[minus_triple],
            &[],
            params,
        )
        .unwrap()
        .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "d4_revd4_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-8);
    }
}
