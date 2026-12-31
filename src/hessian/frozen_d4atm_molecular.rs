// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular wrapper for the D4 ATM (Axilrod-Teller-Muto three-body dispersion)
//! frozen-density Cartesian Hessian.
//!
//! This is the driver that turns a real molecule + parameters into the per-triple
//! inputs of the already FD-validated kernel
//! [`crate::hessian::frozen::d4_atm_frozen_density_hessian`], exactly the way
//! [`crate::hessian::moment::aes_molecular_frozen_density_hessian`] and
//! [`crate::hessian::frozen::mfx_molecular_frozen_density_hessian`] wrap their
//! per-term kernels.
//!
//! # What the production ATM term is (and why this is a PURE geometry term)
//!
//! The post-SCF g-xTB dispersion "ATM" energy is
//! [`crate::formula::d4_xtb_atm_energy_gradient`], driven from the calculator
//! (`calculator::assembly`) with these EXACT settings:
//!
//! * the triple list + descriptors come from
//!   [`crate::formula::d4_update_model_from_references`] built with
//!   **neutral charges** (`q = 0` on every atom) and
//!   `.with_srev_damping(params).with_pairwise_reference_charge_scaling()`;
//! * the coordination number is the **plain erf CN, steepness 7.5, cutoff 40 bohr**
//!   ([`crate::coordination::d4_erf_coordination_numbers`]); the same count used by
//!   the SCF-D4 piece (mctc ncoord defaults), NOT the d4srev kcn/7.5 count;
//! * each triple's real-space screening uses the default `triple_cutoff` (25 bohr
//!   on every edge, the tblite `realspace_cutoff(disp3=25)` value); in a cell the
//!   edges beyond it fade out (`formula::d4srev::fade`).
//!
//! Because the ATM energy is evaluated at a FIXED neutral charge (`q = 0`, a
//! geometry-independent constant, so `dq/dR = 0`) its geometry derivative flows
//! **only through the coordination number** `CN(R)` -- the calculator discards the
//! ATM `charge_potential` entirely (only `dispersion.gradient`, the CN-backprop, is
//! added). This is the SI Eq.166 statement that the ATM charge scaling is inert:
//! there is no active `dc9/dq` channel in the energy surface. Consequences:
//!
//! * this Hessian needs only `dCN/dR` and `d2CN/dR2` (no `dq/dR`, no `d2q/dR2`);
//! * the ATM Fock contribution is zero (`K = dF/dP = 0`) AND there is no charge
//!   response, so it is a PURE geometry term: no CPSCF / density relaxation is
//!   required and the frozen-density Hessian IS the full ATM Hessian.
//!
//! # Assembly
//!
//! The energy of a triangle is `C9(CN) · h(R)`, with `C9 = -sqrt(C6_ij C6_ik C6_jk)`
//! and each `C6_ij(CN_i, CN_j)` from the pairwise reference weights at neutral
//! charge ([`crate::formula::d4srev::d4_pairwise_c6_second_derivatives`]). The
//! images of an atom triple share one `C9`, so `h`, `∂h` and `∂²h` are summed over
//! them first.
//!
//! Every setting above is taken verbatim from the production ATM path so the
//! assembled Hessian is the exact second derivative of the energy the calculator
//! reports.

use rayon::prelude::*;

use crate::coordination::d4_erf_coordination_numbers;
use crate::error::{GxtbError, Result};
use crate::formula::d4srev::{PairCoefficient, atm_image_second, d4_pairwise_c6_second_derivatives};
use crate::formula::{D4ElementReferenceTable, D4SRevParameters};
use crate::hessian::analytic::d4_erf_coordination_atom_hessian;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::periodic::LatticeImage;

/// The plain-erf coordination-number steepness the production D4 ATM path uses
/// (mctc ncoord default). Must match the calculator's
/// `d4_erf_coordination_numbers(.., 7.5, 40.0)` call.
const D4_ATM_CN_STEEPNESS: f64 = 7.5;
/// The plain-erf coordination-number distance cutoff (bohr) the production D4 ATM
/// path uses. Must match the calculator's `d4_erf_coordination_numbers(.., 7.5, 40.0)`.
const D4_ATM_CN_CUTOFF: f64 = 40.0;

/// Frozen-density Hessian (`3N × 3N`) of the three-body dispersion of a molecule
/// or of a cell with its images within `triple_cutoff`.
///
/// The triangles give the second derivatives in positions and coordination
/// numbers ([`atm_image_second`]); [`crate::hessian::SiteChain`] carries them
/// through `CN(R)` once.
///
/// The energy depends on neither the density nor the charges, so this is its
/// whole Hessian. `reference_tables` are those of the energy (the bundle's
/// dispersion tables where it has them). Zero when no triangle exists.
pub(crate) fn d4_atm_frozen_hessian(
    molecule: &Molecule,
    parameters: &ParameterStore,
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    d4_params: D4SRevParameters,
    triple_cutoff: f64,
) -> Result<Matrix> {
    let nat = molecule.len();
    if nat == 0 || (nat < 3 && molecule.cell().is_none()) {
        return Ok(Matrix::zeros(3 * nat, 3 * nat));
    }
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let coordination =
        d4_erf_coordination_numbers(parameters, molecule, D4_ATM_CN_STEEPNESS, D4_ATM_CN_CUTOFF)?;
    let tables = molecule
        .atomic_numbers()
        .iter()
        .map(|&z| {
            reference_tables.iter().find(|table| table.atomic_number == z).ok_or_else(|| {
                GxtbError::MissingParameter(format!("D4 reference table for Z={z}"))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let r4r2: Vec<f64> =
        tables.iter().map(|table| table.states.first().map_or(0.0, |state| state.r4r2)).collect();
    let coefficients = (0..nat * nat)
        .into_par_iter()
        .map(|slot| {
            let (i, j) = (slot / nat, slot % nat);
            if j < i {
                return Ok(PairCoefficient::default());
            }
            let d = d4_pairwise_c6_second_derivatives(
                frequencies,
                coordination.values[i],
                0.0,
                tables[i],
                coordination.values[j],
                0.0,
                tables[j],
            )?;
            Ok(PairCoefficient {
                value: d.value,
                first: [d.gradient[2], d.gradient[3]],
                second: [[d.hessian[2][2], d.hessian[2][3]], [d.hessian[3][2], d.hessian[3][3]]],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let images = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            triple_cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?,
        None => vec![LatticeImage { n: [0; 3], translation: [0.0; 3] }],
    };
    let direct =
        atm_image_second(&positions, &r4r2, &coefficients, d4_params, &images, triple_cutoff);

    let slopes: Vec<Vec<f64>> =
        coordination.derivatives.iter().map(|row| row.iter().flatten().copied().collect()).collect();
    let (mut hessian, weights) = direct.finish(&slopes)?;
    // `∂²CN_p` lives on the blocks of atom `p` and on the diagonal ones.
    let mut curvature = Matrix::zeros(3 * nat, 3 * nat);
    for (atom, &weight) in weights.iter().enumerate() {
        d4_erf_coordination_atom_hessian(
            molecule,
            parameters,
            D4_ATM_CN_STEEPNESS,
            D4_ATM_CN_CUTOFF,
            atom,
            &mut curvature,
        )?;
        for other in 0..nat {
            for (left, right) in [(atom, other), (other, atom), (other, other)] {
                for a in 0..3 {
                    for b in 0..3 {
                        let at = (3 * left + a, 3 * right + b);
                        hessian[at] += weight * curvature[at];
                        curvature[at] = 0.0;
                    }
                }
            }
        }
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::{D4ModelUpdateOptions, d4_three_body_c9, d4_three_body_c9_second_derivatives, xtb_screened_atm_triple_geometry_hessian};
    use crate::molecule::Atom;
    use crate::periodic::{Lattice, Periodicity};
    use std::collections::BTreeMap;

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    /// Edge critical radius `c = sqrt(3 * r4r2_a * r4r2_b)` -- the element-constant ATM
    /// zero-damping radius, identical to the production `d4_atm_edge_radius`
    /// (`damping_energy.rs`). Reproduced here so the wrapper stays self-contained (the
    /// production helper is `pub(crate)` in another module).
    fn atm_edge_radius(r4r2_a: f64, r4r2_b: f64) -> f64 {
        (3.0 * r4r2_a * r4r2_b).sqrt()
    }

    /// The `C9`-vs-`CN` first and second derivatives for one triple, expressed over the
    /// triple's three LOCAL atoms (`0 = i`, `1 = j`, `2 = k`).
    struct C9CnDerivatives {
        /// `dC9/dCN_p`, `p in {i, j, k}` (local index 0..3).
        grad: [f64; 3],
        /// `d2C9/dCN_p dCN_r`, symmetric over the triple's local atoms.
        hess: [[f64; 3]; 3],
    }

    #[derive(Clone, Copy)]
    struct PairCn {
        value: f64,
        first: [f64; 2],
        second: [[f64; 2]; 2],
    }

    struct CnEdges<'a> {
        tables: Vec<&'a D4ElementReferenceTable>,
        frequencies: &'a [f64],
        cn: &'a [f64],
        pairs: BTreeMap<(usize, usize), PairCn>,
    }

    impl<'a> CnEdges<'a> {
        fn new(
            numbers: &[u8], reference_tables: &'a [D4ElementReferenceTable],
            frequencies: &'a [f64], cn: &'a [f64],
        ) -> Result<Self> {
            let tables = numbers.iter().map(|&z| {
                reference_tables.iter().find(|t| t.atomic_number == z)
                    .ok_or_else(|| crate::error::GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
            }).collect::<Result<_>>()?;
            Ok(Self { tables, frequencies, cn, pairs: BTreeMap::new() })
        }

        fn pair(&mut self, a: usize, b: usize) -> Result<PairCn> {
            use std::collections::btree_map::Entry;
            let (i, j) = (a.min(b), a.max(b));
            let data = match self.pairs.entry((i,j)) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let d = d4_pairwise_c6_second_derivatives(
                        self.frequencies, self.cn[i], 0.0, self.tables[i],
                        self.cn[j], 0.0, self.tables[j],
                    )?;
                    *entry.insert(PairCn { value: d.value, first: [d.gradient[2],d.gradient[3]],
                        second: [[d.hessian[2][2],d.hessian[2][3]], [d.hessian[3][2],d.hessian[3][3]]] })
                }
            };
            if a <= b { return Ok(data); }
            let [[aa,ab],[ba,bb]] = data.second;
            Ok(PairCn { value: data.value, first: [data.first[1],data.first[0]], second: [[bb,ba],[ab,aa]] })
        }
    }

    /// Compose the `C9(C6(CN))` chain into `dC9/dCN` (3-vector) and `d2C9/dCN2` (3x3)
    /// over the triple's local atoms `(i, j, k)`, at NEUTRAL charge (`q = 0`).
    ///
    /// `C9 = -sqrt(C6_ij * C6_ik * C6_jk)`. With the C6-space gradient
    /// `g_m = dC9/dC6_m` and Hessian `G_mn = d2C9/dC6_m dC6_n` (from
    /// [`d4_three_body_c9_second_derivatives`], C6 order `m = 0:ij, 1:ik, 2:jk`), and
    /// each pair's `dC6_m/dCN` / `d2C6_m/dCN2` (nonzero only on the pair's two atoms),
    /// the two-level chain rule gives
    /// `dC9/dCN_p        = sum_m g_m * dC6_m/dCN_p`,
    /// `d2C9/dCN_p dCN_r = sum_m g_m * d2C6_m/dCN_p dCN_r
    ///                     + sum_{m,n} G_mn * dC6_m/dCN_p * dC6_n/dCN_r`.
    fn triple_c9_cn_derivatives(cache: &mut CnEdges<'_>, atoms: [usize; 3]) -> Result<C9CnDerivatives> {
        const EDGES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        let [i,j,k] = atoms;
        let edges = [cache.pair(i,j)?, cache.pair(i,k)?, cache.pair(j,k)?];
        let c6_value = edges.map(|p| p.value);
        let dc6_dcn_edge = edges.map(|p| p.first);
        let d2c6_dcn_edge = edges.map(|p| p.second);

        // C9-space gradient g_m and Hessian G_mn (order matches the edge order above).
        let c9 = d4_three_body_c9_second_derivatives(c6_value[0], c6_value[1], c6_value[2]);

        // Scatter each edge's per-atom C6-CN derivatives onto the triple's 3 local
        // atoms so we can contract in a single local (p, r) loop.
        // dc6_dcn_local[m][p] = dC6_m/dCN_p (p in 0..3), zero off the edge's two atoms.
        let mut dc6_dcn_local = [[0.0f64; 3]; 3];
        let mut d2c6_dcn_local = [[[0.0f64; 3]; 3]; 3];
        for (m, &(la, lb)) in EDGES.iter().enumerate() {
            let local = [la, lb];
            for (ei, &pl) in local.iter().enumerate() {
                dc6_dcn_local[m][pl] = dc6_dcn_edge[m][ei];
                for (ej, &rl) in local.iter().enumerate() {
                    d2c6_dcn_local[m][pl][rl] = d2c6_dcn_edge[m][ei][ej];
                }
            }
        }

        let mut grad = [0.0f64; 3];
        let mut hess = [[0.0f64; 3]; 3];
        for p in 0..3 {
            for m in 0..3 {
                grad[p] += c9.gradient[m] * dc6_dcn_local[m][p];
            }
            for r in 0..3 {
                // Term 1: sum_m g_m * d2C6_m/dCN_p dCN_r.
                for m in 0..3 {
                    hess[p][r] += c9.gradient[m] * d2c6_dcn_local[m][p][r];
                }
                // Term 2: sum_{m,n} G_mn * dC6_m/dCN_p * dC6_n/dCN_r.
                for m in 0..3 {
                    for n in 0..3 {
                        hess[p][r] += c9.hessian[m][n] * dc6_dcn_local[m][p] * dc6_dcn_local[n][r];
                    }
                }
            }
        }

        Ok(C9CnDerivatives { grad, hess })
    }

    /// Reference: the ordered walk over every image triple, each differentiated by
    /// itself and chained through the coordination numbers by itself.
    ///
    /// ★ The triple walk mirrors the production periodic ENERGY/GRADIENT path
    /// (`d4_xtb_atm_energy_gradient_images`) exactly: a per-ordered-pair image
    /// neighbour list, the FULL ordered `(i, j, k)` loop with weight `1/6`, the
    /// `k == j && same image` skip, and the `r_jk` cutoff test on the derived
    /// edge. Any deviation would differentiate a different triple set than the
    /// SCF evaluated.
    ///
    /// ★ Per triple the 9×9 geometry Hessian is computed at the IMAGE-SHIFTED
    /// vertex positions but scattered onto the BASE atoms: displacing atom `j`
    /// moves every one of its images rigidly, so `∂/∂R_j` collects all of that
    /// vertex's image contributions. This is the three-body analogue of the pair
    /// terms' image scatter.
    ///
    /// ★ Like the molecular version this is a PURE GEOMETRY term: the production
    /// ATM runs at neutral charge (`q = 0`, geometry-independent), so the only
    /// descriptor channel is the coordination number and there is no charge
    /// response and no Fock feedback.
    #[allow(clippy::too_many_arguments)]
    fn image_by_image_reference(
        molecule: &Molecule,
        cell: &crate::periodic::Lattice,
        parameters: &ParameterStore,
        frequencies: &[f64],
        reference_tables: &[D4ElementReferenceTable],
        d4_params: D4SRevParameters,
        triple_cutoff: f64,
        step: f64,
    ) -> Result<Matrix> {
        let nat = molecule.len();
        let ndof = 3 * nat;
        if nat == 0 {
            return Ok(Matrix::zeros(ndof, ndof));
        }
        let atomic_numbers = molecule.atomic_numbers();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

        // Production ATM model inputs: the plain erf CN (7.5 / 40) and the
        // neutral-charge, srev-damped, pairwise-reference-scaled update — the same
        // pair the periodic energy path builds.
        let coordination =
            d4_erf_coordination_numbers(parameters, molecule, D4_ATM_CN_STEEPNESS, D4_ATM_CN_CUTOFF)?;
        let neutral_charges = vec![0.0; nat];
        let mut edges = CnEdges::new(&atomic_numbers, reference_tables, frequencies, &coordination.values)?;
        let r4r2: Vec<_> = edges.tables.iter().map(|table| table.states.first().map_or(0.0, |state| state.r4r2)).collect();
        // Full pairwise C6 matrices (self-pairs included) — the SAME inputs the
        // periodic ATM ENERGY path builds for its per-triple c9.
        let (c6, _dc6_dcn) = crate::formula::d4srev::d4srev_pairwise_c6_matrices(
            &atomic_numbers,
            &neutral_charges,
            &coordination.values,
            frequencies,
            reference_tables,
        )?;

        // Per-atom CN first derivatives (flattened) and lazily-cached second
        // derivatives — both PERIODIC (the CN builders dispatch on the cell).
        let cn_first = |atom: usize| -> Vec<f64> {
            let mut v = vec![0.0f64; ndof];
            for (moved, grad) in coordination.derivatives[atom].iter().enumerate() {
                for axis in 0..3 {
                    v[3 * moved + axis] = grad[axis];
                }
            }
            v
        };
        let mut cn_second: Vec<Option<Matrix>> = (0..nat).map(|_| None).collect();

        // Image neighbour list, identical in construction and ORDER to the
        // production periodic ATM walk.
        let images = crate::periodic::lattice_translations_within(
            cell,
            triple_cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?;
        let cutoff2 = triple_cutoff * triple_cutoff;
        let mut pair_images: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                let rij_home = [
                    positions[j][0] - positions[i][0],
                    positions[j][1] - positions[i][1],
                    positions[j][2] - positions[i][2],
                ];
                let slot = &mut pair_images[i * nat + j];
                for (t_index, image) in images.iter().enumerate() {
                    if j == i && image.is_home() {
                        continue;
                    }
                    let t = image.translation;
                    let dij = [rij_home[0] + t[0], rij_home[1] + t[1], rij_home[2] + t[2]];
                    let r2 = dij[0] * dij[0] + dij[1] * dij[1] + dij[2] * dij[2];
                    if r2 <= 1.0e-28 || r2 > cutoff2 {
                        continue;
                    }
                    slot.push((t_index, dij));
                }
            }
        }

        const WEIGHT: f64 = 1.0 / 6.0;
        let mut hessian = Matrix::zeros(ndof, ndof);
        for i in 0..nat {
            for j in 0..nat {
                if pair_images[i * nat + j].is_empty() {
                    continue;
                }
                for k in 0..nat {
                    let c6_ij = c6[i][j];
                    let c6_ik = c6[i][k];
                    let c6_jk = c6[j][k];
                    if c6_ij == 0.0 || c6_ik == 0.0 || c6_jk == 0.0 {
                        continue;
                    }
                    if pair_images[i * nat + k].is_empty() {
                        continue;
                    }
                    let atoms = [i, j, k];
                    let c9 = d4_three_body_c9(c6_ij, c6_ik, c6_jk);
                    let c_ij = atm_edge_radius(r4r2[i], r4r2[j]);
                    let c_jk = atm_edge_radius(r4r2[j], r4r2[k]);
                    let c_ik = atm_edge_radius(r4r2[i], r4r2[k]);

                    // C9 vs CN gradient/Hessian over the triple's (possibly
                    // repeated) atoms — image-INDEPENDENT, so hoisted per (i,j,k).
                    let c9cn = triple_c9_cn_derivatives(&mut edges, atoms)?;
                    let dcn: [Vec<f64>; 3] = [cn_first(i), cn_first(j), cn_first(k)];
                    let mut dc9 = vec![0.0f64; ndof];
                    for (p, dcn_p) in dcn.iter().enumerate() {
                        let gp = c9cn.grad[p];
                        if gp == 0.0 {
                            continue;
                        }
                        for a in 0..ndof {
                            dc9[a] += gp * dcn_p[a];
                        }
                    }
                    let mut d2c9 = Matrix::zeros(ndof, ndof);
                    for (p, &atom_p) in atoms.iter().enumerate() {
                        let gp = c9cn.grad[p];
                        if gp == 0.0 {
                            continue;
                        }
                        if cn_second[atom_p].is_none() {
                            let mut m = Matrix::zeros(ndof, ndof);
                            d4_erf_coordination_atom_hessian(
                                molecule,
                                parameters,
                                D4_ATM_CN_STEEPNESS,
                                D4_ATM_CN_CUTOFF,
                                atom_p,
                                &mut m,
                            )?;
                            cn_second[atom_p] = Some(m);
                        }
                        let d2cn_p = cn_second[atom_p].as_ref().expect("cached");
                        for a in 0..ndof {
                            for b in 0..ndof {
                                d2c9[(a, b)] += gp * d2cn_p[(a, b)];
                            }
                        }
                    }
                    for p in 0..3 {
                        for r in 0..3 {
                            let hpr = c9cn.hess[p][r];
                            if hpr == 0.0 {
                                continue;
                            }
                            for a in 0..ndof {
                                let contrib_a = hpr * dcn[p][a];
                                if contrib_a == 0.0 {
                                    continue;
                                }
                                for b in 0..ndof {
                                    d2c9[(a, b)] += contrib_a * dcn[r][b];
                                }
                            }
                        }
                    }
                    d2c9.symmetrize();

                    // Image double loop over this ordered triple, in the SAME
                    // order and with the SAME skips as the production energy.
                    for &(t2_index, dij) in pair_images[i * nat + j].iter() {
                        let t2 = images[t2_index].translation;
                        let rj = [
                            positions[j][0] + t2[0],
                            positions[j][1] + t2[1],
                            positions[j][2] + t2[2],
                        ];
                        for &(t3_index, dik) in pair_images[i * nat + k].iter() {
                            if k == j && t3_index == t2_index {
                                continue;
                            }
                            let djk = [dik[0] - dij[0], dik[1] - dij[1], dik[2] - dij[2]];
                            let r_jk2 = djk[0] * djk[0] + djk[1] * djk[1] + djk[2] * djk[2];
                            if r_jk2 <= 1.0e-28 || r_jk2 > cutoff2 {
                                continue;
                            }
                            let t3 = images[t3_index].translation;
                            let rk = [
                                positions[k][0] + t3[0],
                                positions[k][1] + t3[1],
                                positions[k][2] + t3[2],
                            ];
                            let geom = xtb_screened_atm_triple_geometry_hessian(
                                positions[i],
                                rj,
                                rk,
                                c9.c9,
                                c_ij,
                                c_jk,
                                c_ik,
                                d4_params,
                                step,
                            );
                            // Scatter onto the BASE atoms: an image moves rigidly
                            // with its atom, so vertex `v` maps to atom `atoms[v]`.
                            let global = |local: usize| 3 * atoms[local / 3] + (local % 3);
                            let mut h_grad_full = vec![0.0f64; ndof];
                            for la in 0..9 {
                                h_grad_full[global(la)] += WEIGHT * geom.c9_adjoint_gradient[la];
                                for lb in 0..9 {
                                    hessian[(global(la), global(lb))] += WEIGHT * geom.hessian[la][lb];
                                }
                            }
                            let h = WEIGHT * geom.c9_adjoint;
                            for a in 0..ndof {
                                for b in 0..ndof {
                                    hessian[(a, b)] += dc9[a] * h_grad_full[b]
                                        + dc9[b] * h_grad_full[a]
                                        + h * d2c9[(a, b)];
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(hessian)
    }

    /// Rebuild the PRODUCTION D4 ATM energy at an arbitrary geometry: plain erf CN
    /// (7.5 / 40), neutral-charge pairwise-scaled model, then
    /// `d4_xtb_atm_energy_gradient` (whose energy is the sum of the screened-ATM
    /// triple energies). This is exactly the `dispersion` energy the calculator
    /// reports for the given atoms.
    fn production_atm_energy(
        atoms: &[Atom],
        parameters: &ParameterStore,
        frequencies: &[f64],
        reference_tables: &[D4ElementReferenceTable],
        d4_params: D4SRevParameters,
    ) -> f64 {
        let molecule = Molecule::new(atoms.to_vec(), 0).expect("molecule");
        let nat = molecule.len();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let coordination = d4_erf_coordination_numbers(
            parameters,
            &molecule,
            D4_ATM_CN_STEEPNESS,
            D4_ATM_CN_CUTOFF,
        )
        .expect("d4 cn");
        let neutral = vec![0.0; nat];
        let options = D4ModelUpdateOptions::default()
            .with_srev_damping(d4_params)
            .with_pairwise_reference_charge_scaling();
        let update = crate::formula::d4_update_model_from_references(
            &molecule.atomic_numbers(),
            &positions,
            &neutral,
            &coordination.values,
            frequencies,
            reference_tables,
            options,
        )
        .expect("d4 model update");
        crate::formula::d4_xtb_atm_energy_gradient(
            &positions,
            &update,
            &coordination.derivatives,
            d4_params,
        )
        .expect("d4 atm energy")
        .energy
    }

    #[test]
    fn d4_atm_molecular_frozen_density_hessian_matches_energy_finite_difference() {
        // A tight light-main-group cluster (a compressed methane-like C+3H, plus a
        // 4th H) where the ATM three-body term is non-negligible and every atom
        // participates in triples. The assembled molecular Hessian (which builds the
        // triple list, c9, edge radii and the CN-composed dC9/dR, d2C9/dR2 from the
        // real system) must match a finite difference of the PRODUCTION ATM energy:
        // a 3-point diagonal + 4-corner off-diagonal 3N x 3N FD. The ATM term is a
        // pure geometry term (no density, no charge response), so a plain energy FD
        // is the decisive reference.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let view = parameters.gxtb();
        let frequencies = parameters.float_array("freq").expect("freq").to_vec();
        let reference_tables =
            crate::integrals::build_d4_reference_tables(&view).expect("d4 tables");
        let d4_params = view.d4srev_parameters().expect("d4 params");

        // Compressed cluster (bohr): distances ~2.0-3.3 bohr so f_damp is active and
        // C6 (hence C9) has a real CN dependence.
        let atoms = vec![
            atom(6, [0.0, 0.0, 0.0]),
            atom(1, [1.90, 0.15, -0.10]),
            atom(1, [-0.60, 1.85, 0.20]),
            atom(1, [-0.40, -0.70, 1.95]),
        ];
        let molecule = Molecule::new(atoms.clone(), 0).expect("molecule");
        let nat = molecule.len();
        let ndof = 3 * nat;

        let analytic = d4_atm_frozen_hessian(
            &molecule,
            &parameters,
            &frequencies,
            &reference_tables,
            d4_params,
            25.0,
        )
        .expect("atm molecular hessian");

        // Sanity: the ATM energy must be non-trivially present (otherwise the FD
        // "match" would be a vacuous 0 == 0).
        let e0 = production_atm_energy(
            &atoms,
            &parameters,
            &frequencies,
            &reference_tables,
            d4_params,
        );
        assert!(
            e0.abs() > 1.0e-7,
            "ATM energy {e0} too small for a meaningful FD test"
        );

        // Energy at a Cartesian displacement.
        let energy_at = |disp: &[f64]| -> f64 {
            let mut moved = atoms.clone();
            for a in 0..nat {
                for axis in 0..3 {
                    moved[a].position[axis] += disp[3 * a + axis];
                }
            }
            production_atm_energy(
                &moved,
                &parameters,
                &frequencies,
                &reference_tables,
                d4_params,
            )
        };

        let h = 2.0e-3;
        let mut max_res = 0.0f64;
        for a in 0..ndof {
            for b in a..ndof {
                let fd = if a == b {
                    let mut dp = vec![0.0; ndof];
                    dp[a] += h;
                    let mut dm = vec![0.0; ndof];
                    dm[a] -= h;
                    (energy_at(&dp) - 2.0 * e0 + energy_at(&dm)) / (h * h)
                } else {
                    let corner = |sa: f64, sb: f64| {
                        let mut dp = vec![0.0; ndof];
                        dp[a] += sa * h;
                        dp[b] += sb * h;
                        energy_at(&dp)
                    };
                    (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0) + corner(-1.0, -1.0))
                        / (4.0 * h * h)
                };
                let res = (analytic[(a, b)] - fd).abs();
                max_res = max_res.max(res);
                assert!(
                    res < 1.0e-4,
                    "D4 ATM molecular H[{a}][{b}] = {} vs fd {fd} (res {res})",
                    analytic[(a, b)]
                );
            }
        }
        eprintln!("D4 ATM molecular frozen-density Hessian max FD residual = {max_res:.3e}");
    }

    #[test]
    fn d4_atm_molecular_frozen_density_hessian_guards_small_systems() {
        // Fewer than three atoms => no triples => zero Hessian, no panic.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let view = parameters.gxtb();
        let frequencies = parameters.float_array("freq").expect("freq").to_vec();
        let reference_tables =
            crate::integrals::build_d4_reference_tables(&view).expect("d4 tables");
        let d4_params = view.d4srev_parameters().expect("d4 params");

        let molecule = Molecule::new(vec![atom(1, [0.0, 0.0, 0.0]), atom(1, [1.4, 0.0, 0.0])], 0)
            .expect("molecule");
        let hessian = d4_atm_frozen_hessian(
            &molecule,
            &parameters,
            &frequencies,
            &reference_tables,
            d4_params,
            25.0,
        )
        .expect("guard");
        assert_eq!(hessian.nrows(), 6);
        assert!(hessian.data().iter().all(|&x| x == 0.0));
    }

    /// The Hessian against the ordered walk it replaces: every periodicity, one
    /// atom (its own images only), two of one element, three elements, and an
    /// atom outside the home cell.
    #[test]
    fn the_cell_hessian_matches_the_ordered_walk() {
        let parameters = ParameterStore::from_path("data/parameters").unwrap();
        let view = parameters.gxtb();
        let frequencies = parameters.float_array("freq").unwrap().to_vec();
        let tables = crate::integrals::build_d4_reference_tables(&view).unwrap();
        let d4 = view.d4srev_parameters().unwrap();
        let vectors = [[5.1, 0.3, -0.4], [1.2, 5.7, 0.2], [-0.6, 0.9, 6.3]];
        let systems = [
            vec![atom(6, [0.1, -0.2, 0.3])],
            vec![atom(6, [0.1, -0.2, 0.3]), atom(6, [2.3, 1.4, 1.2])],
            vec![
                atom(8, [0.1, -0.2, 0.3]),
                atom(1, [1.7, 0.6, 0.9]),
                atom(30, [2.1 + 5.1, 3.9 + 0.3, 3.4 - 0.4]),
            ],
        ];
        for mask in [[true; 3], [true, true, false], [false, true, true], [true, false, false]] {
            let cell = Lattice::with_periodicity(vectors, Periodicity::new(mask).unwrap()).unwrap();
            for atoms in &systems {
                let molecule = Molecule::with_charge_and_multiplicity(
                    atoms.clone(),
                    0,
                    if atoms.len() == 3 { 2 } else { 1 },
                )
                .unwrap()
                .with_cell(cell.clone());
                let cutoff = 9.0;
                let new = d4_atm_frozen_hessian(&molecule, &parameters, &frequencies, &tables, d4, cutoff)
                    .unwrap();
                let old = image_by_image_reference(
                    &molecule, &cell, &parameters, &frequencies, &tables, d4, cutoff, 1.0e-4,
                )
                .unwrap();
                // One atom moves with all its images.
                let floor = if atoms.len() == 1 { 1.0e-6 } else { 0.0 };
                assert!(floor > 0.0 || old.max_abs() > 1.0e-6, "nothing to compare");
                for (new, old) in new.data().iter().zip(old.data()) {
                    assert!(
                        (new - old).abs() <= 1.0e-12 * (old.abs() + floor) + 1.0e-17,
                        "{mask:?}, {} atoms: {new:e} against {old:e}",
                        atoms.len()
                    );
                }
            }
        }
    }
}
