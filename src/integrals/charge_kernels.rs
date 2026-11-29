// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Charge/exchange kernel builders: gamma2/3/4, first-order mu, tau3, MFX gamma, BOCORR, OFX lambda, spin.

use super::derivative_sink::{DerivativeFamily, DerivativeSink, MaterializeSink};
use super::*;

pub(crate) fn build_charge_gamma2(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    include_hubbard_cn_scaling: bool,
    include_derivatives: bool,
) -> Result<(Matrix, Vec<Matrix>)> {
    // Materialized front (design §12 (response caching and streaming (iv))): the builder writes through a
    // `MaterializeSink`, element for element as it used to write the tables.
    let mut sink = MaterializeSink::new();
    let gamma = build_charge_gamma2_into(
        view,
        molecule,
        shells,
        coordination,
        coordination_derivatives,
        include_hubbard_cn_scaling,
        include_derivatives,
        &mut sink,
    )?;
    Ok((gamma, sink.take(DerivativeFamily::ChargeGamma2)))
}

/// [`build_charge_gamma2`] with `∂γ₂/∂R` delivered to `sink` element by
/// element (SHELL×SHELL, `DerivativeFamily::ChargeGamma2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_charge_gamma2_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    include_hubbard_cn_scaling: bool,
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    let nshell = shells.len();
    let nat = molecule.len();
    let mut gamma = Matrix::zeros(nshell, nshell);
    if include_derivatives {
        sink.reserve(DerivativeFamily::ChargeGamma2, nshell, nshell, 3 * nat)?;
    }
    // the single-convention ownership work: the (η, gexp) inputs come from the ONE shared resolver also used by
    // the analytic charge-sector stress (`charge_second_order_hardness_inputs`),
    // so the SCF value kernel and the strain kernels cannot drift. The dη/dCN
    // vector it also returns is only needed by the stress path; the per-cycle
    // extra cost (nshell closed-form evaluations) is negligible.
    let (hardness, _d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
        view,
        shells,
        coordination,
        include_hubbard_cn_scaling,
    )?;

    // Periodic dispatch (periodic/THEORY.md §4): Ewald long-range 1/r +
    // real-space short-range difference [γ_model − 1/r] (rigorously
    // exponential for the g-xTB gexp=1, exp(−ωr)-softened kernel — Phase 0).
    // Geometry derivatives (PBC Phase 7): Ewald field + SR radial + the
    // η(CN) chain through the (periodic) coordination derivatives.
    if let Some(cell) = molecule.cell() {
        let shell_atoms: Vec<usize> = shells.iter().map(|shell| shell.atom_index).collect();
        let shell_active: Vec<bool> = shells.iter().map(charge_shell_active).collect();
        let periodic_eta_derivatives = if include_derivatives {
            Some(precompute_shell_eta_derivatives(
                view,
                shells,
                coordination,
                coordination_derivatives,
                nat,
                include_hubbard_cn_scaling,
            )?)
        } else {
            None
        };
        return build_charge_gamma2_periodic_into(
            cell,
            molecule,
            &shell_atoms,
            &shell_active,
            &hardness,
            gexp,
            periodic_eta_derivatives.as_deref(),
            sink,
        );
    }

    let eta_derivatives = if include_derivatives {
        precompute_shell_eta_derivatives(
            view,
            shells,
            coordination,
            coordination_derivatives,
            nat,
            include_hubbard_cn_scaling,
        )?
    } else {
        Vec::new()
    };

    if crate::diagnostics::flag("DIAG_DUMP_GAMMA2") {
        eprintln!("GAMMA2_GEXP {gexp:.10}");
        for i in 0..nshell {
            eprintln!(
                "GAMMA2_ETA i={} atom={} l={} center=[{:.6},{:.6},{:.6}] eta={:.10}",
                i,
                shells[i].atom_index,
                shells[i].shell0,
                shells[i].center[0],
                shells[i].center[1],
                shells[i].center[2],
                hardness[i]
            );
        }
    }

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        if include_derivatives {
            for &(component, d_eta) in &eta_derivatives[i] {
                sink.set_element(DerivativeFamily::ChargeGamma2, component, i, i, d_eta);
            }
        }
        gamma[(i, i)] = gxtb_effective_coulomb_gamma(0.0, hardness[i], hardness[i], gexp);
        for j in (i + 1)..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let r = shell_distance(&shells[i], &shells[j]);
            let value = gxtb_effective_coulomb_gamma(r, hardness[i], hardness[j], gexp);
            gamma[(i, j)] = value;
            gamma[(j, i)] = value;
            if include_derivatives {
                if r > 1.0e-12 {
                    let radial =
                        gxtb_effective_coulomb_gamma_deriv_r(r, hardness[i], hardness[j], gexp);
                    for axis in 0..3 {
                        let unit = (shells[i].center[axis] - shells[j].center[axis]) / r;
                        let ci = 3 * shells[i].atom_index + axis;
                        let cj = 3 * shells[j].atom_index + axis;
                        sink.add_element(DerivativeFamily::ChargeGamma2, ci, i, j, radial * unit);
                        sink.add_element(DerivativeFamily::ChargeGamma2, ci, j, i, radial * unit);
                        sink.add_element(
                            DerivativeFamily::ChargeGamma2,
                            cj,
                            i,
                            j,
                            -(radial * unit),
                        );
                        sink.add_element(
                            DerivativeFamily::ChargeGamma2,
                            cj,
                            j,
                            i,
                            -(radial * unit),
                        );
                    }
                }
                let dgi =
                    gxtb_effective_coulomb_gamma_deriv_eta_i(r, hardness[i], hardness[j], gexp);
                let dgj =
                    gxtb_effective_coulomb_gamma_deriv_eta_i(r, hardness[j], hardness[i], gexp);
                add_sparse_shell_pair_derivatives(
                    sink,
                    DerivativeFamily::ChargeGamma2,
                    i,
                    j,
                    true,
                    &eta_derivatives[i],
                    dgi,
                    &eta_derivatives[j],
                    dgj,
                    1.0,
                );
            }
        }
    }

    Ok(gamma)
}

/// Real-space cutoff (bohr) for the short-range correction `[γ_model − 1/r]`
/// of the periodic second-order kernel. The difference decays as
/// `avg⁻¹ e^{−ωr}/r²` (ω = 0.294621155, Phase-0 analysis): 60 bohr leaves a
/// per-pair tail ≤ 3e-11 Eh even for the softest shell hardness.
pub(crate) const GXTB_PERIODIC_GAMMA_SR_CUTOFF: f64 = 60.0;
/// Ewald tail tolerance for the periodic second-order kernel.
pub(crate) const GXTB_PERIODIC_EWALD_TOLERANCE: f64 = 1.0e-10;

/// Direct virial of the periodic second-order-γ SHORT-RANGE difference
/// `γ_eff(r,η_i,η_j) − 1/r` (the softened-Coulomb minus the bare `1/r` that
/// the Ewald sum carries — the two together are the full periodic γ, so this
/// completes the electrostatic stress alongside
/// [`EwaldSummation::stress`](crate::periodic::EwaldSummation::stress)).
/// Shell-resolved:
/// `W_αβ = ½ Σ_{ij,T} q_i q_j (γ_eff′(r) + 1/r²) s_α s_β / r`, same-atom pairs
/// skipping only the home image. The `γ_eff − 1/r` tail is exponentially small
/// (`γ_eff → 1/r` at large r), so a plain image cutoff adds no FD kink. The
/// `η(CN)` chain — `Σ (∂E/∂η) dη/dε`, `dη/dε = (dη/dCN) dCN/dε` — is a separate
/// contribution reusing `periodic_coordination_strain_derivatives`. Caller
/// forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn periodic_second_order_sr_stress(
    shell_centers: &[[f64; 3]],
    shell_charges: &[f64],
    shell_hardness: &[f64],
    shell_atoms: &[usize],
    gexp: f64,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> [[f64; 3]; 3] {
    let nshell = shell_centers.len();
    let mut virial = [[0.0; 3]; 3];
    for i in 0..nshell {
        for j in 0..nshell {
            let same_atom = shell_atoms[i] == shell_atoms[j];
            let base = [
                shell_centers[i][0] - shell_centers[j][0],
                shell_centers[i][1] - shell_centers[j][1],
                shell_centers[i][2] - shell_centers[j][2],
            ];
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let radial = gxtb_effective_coulomb_gamma_deriv_r(
                    r,
                    shell_hardness[i],
                    shell_hardness[j],
                    gexp,
                ) + 1.0 / (r * r);
                let scale = 0.5 * shell_charges[i] * shell_charges[j] * radial / r;
                for (a, row) in virial.iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += scale * s[a] * s[b];
                    }
                }
            }
        }
    }
    virial
}

/// The 9 shell-resolved strain matrices `∂γ2[i][j]/∂ε_αβ` (index `3α+β`) of the
/// periodic second-order Coulomb kernel — the matrix-valued sibling of
/// [`periodic_second_order_sr_stress`] (which contracts them with `½ q_i q_j`).
/// Mirrors `build_charge_gamma2_periodic` COMPLETELY, mask included:
/// `γ2[i][j] = coulomb[a_i][a_j]` (atom Ewald) `+ γ_eff(0)·δ_same-atom`
/// (onsite) `+ Σ_T' [γ_eff(r) − 1/r]` (short-range difference), rows/cols of
/// inactive (zero-reference-occupation) shells zero. The strain carries THREE
/// legs per pair:
///   * atom-Ewald `pair_potential_strain` (η-independent);
///   * SR virial `(γ_eff′(r) + 1/r²) s_α s_β / r` (same-atom pairs skip only
///     the home image);
///   * the η(CN) chain `Σ_side (∂γ/∂η_side)(dη_side/dCN)(dCN_{atom(side)}/dε)`
///     over the SAME onsite + SR kernels the value builder differentiates —
///     the runtime η is CN-dependent even at default options
///     (`gxtb_effective_coulomb_eta` folds `pa_tb2_hubbard_cn`·CN), and the
///     symmetric-weight chain in [`periodic_second_order_eta_cn_stress`]
///     cannot express this builder's ASYMMETRIC consumers. Omitting it here
///     was the v0.4.0 short-bond stress defect #2: the reference-offsite
///     `q ⊗ ref` contraction (all-positive `ref`) exposed the missing chain
///     at σ ~1.7e-6 on the compact water cell while the Cartesian sibling
///     (whose `eta_derivatives` include the chain) kept forces exact.
///
/// Consumed by the reference-offsite direct virial (an ASYMMETRIC
/// `q_shell ⊗ ref_charge` contraction that the plain SR stress cannot
/// express).
#[allow(clippy::too_many_arguments)]
pub fn periodic_second_order_gamma2_strain_derivatives(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shell_centers: &[[f64; 3]],
    shell_atoms: &[usize],
    shell_active: &[bool],
    shell_hardness: &[f64],
    d_eta_dcn: &[f64],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    gexp: f64,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> Result<Vec<Matrix>> {
    let nshell = shell_centers.len();
    let nat = molecule.len();
    if shell_active.len() != nshell
        || d_eta_dcn.len() != nshell
        || cn_strain_derivatives.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic gamma2 strain-derivative arrays".to_string(),
            expected: format!("{nshell} shell entries and {nat} CN strain tensors"),
            actual: format!(
                "{} active flags, {} dEta/dCN values, {} CN strain tensors",
                shell_active.len(),
                d_eta_dcn.len(),
                cn_strain_derivatives.len()
            ),
        });
    }
    let ewald = crate::periodic::EwaldSummation::new(cell, nat, GXTB_PERIODIC_EWALD_TOLERANCE)?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut out: Vec<Matrix> = (0..9).map(|_| Matrix::zeros(nshell, nshell)).collect();
    for i in 0..nshell {
        if !shell_active[i] {
            continue;
        }
        for j in 0..nshell {
            if !shell_active[j] {
                continue;
            }
            let same_atom = shell_atoms[i] == shell_atoms[j];
            let atom_i = shell_atoms[i];
            let atom_j = shell_atoms[j];
            let atom_disp = [
                positions[atom_i][0] - positions[atom_j][0],
                positions[atom_i][1] - positions[atom_j][1],
                positions[atom_i][2] - positions[atom_j][2],
            ];
            let ewald_strain = ewald.pair_potential_strain(atom_disp, same_atom);
            let base = [
                shell_centers[i][0] - shell_centers[j][0],
                shell_centers[i][1] - shell_centers[j][1],
                shell_centers[i][2] - shell_centers[j][2],
            ];
            let mut cell_strain = ewald_strain;
            // η adjoints of this pair's γ2 entry (onsite + SR kernels — the
            // same accumulation the value builder's Cartesian η chain uses).
            let mut d_eta_i = 0.0;
            let mut d_eta_j = 0.0;
            if same_atom {
                d_eta_i += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    0.0,
                    shell_hardness[i],
                    shell_hardness[j],
                    gexp,
                );
                d_eta_j += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    0.0,
                    shell_hardness[j],
                    shell_hardness[i],
                    gexp,
                );
            }
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let radial = gxtb_effective_coulomb_gamma_deriv_r(
                    r,
                    shell_hardness[i],
                    shell_hardness[j],
                    gexp,
                ) + 1.0 / (r * r);
                let scale = radial / r;
                for (a, row) in cell_strain.iter_mut().enumerate() {
                    for (b, value) in row.iter_mut().enumerate() {
                        *value += scale * s[a] * s[b];
                    }
                }
                d_eta_i += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    r,
                    shell_hardness[i],
                    shell_hardness[j],
                    gexp,
                );
                d_eta_j += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    r,
                    shell_hardness[j],
                    shell_hardness[i],
                    gexp,
                );
            }
            // η(CN) chain: dγ2[i][j]/dε += Σ_side (∂γ/∂η)(dη/dCN)(dCN_atom/dε).
            let chain_i = d_eta_i * d_eta_dcn[i];
            let chain_j = d_eta_j * d_eta_dcn[j];
            for (a, row) in cell_strain.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    *value += chain_i * cn_strain_derivatives[atom_i][a][b]
                        + chain_j * cn_strain_derivatives[atom_j][a][b];
                }
            }
            for (c, matrix) in out.iter_mut().enumerate() {
                matrix[(i, j)] = cell_strain[c / 3][c % 3];
            }
        }
    }
    Ok(out)
}

/// Direct virial of the periodic two-body THIRD-ORDER (τ3) charge energy
/// `E_3 = (1/3) Σ_ij (γ3_i q_i²) τ_ij q_j` (V138/V140 shell-local cubic form).
/// The two-body τ matrix is `τ_ij = Σ_T τ_off(|r_ij + T|, h_ij)` over lattice
/// images (`build_charge_tau3`), `h_ij = 2 η_i η_j / (η_i + η_j)`, plus a
/// same-atom onsite `−COEFF·h²` that carries NO geometry. The offsite kernel is
/// explicitly exponential (`x = 1.3·r/h`, `h ≲ 1`), so regenerating the image
/// list under strain adds no FD cutoff kink. Mirroring the τ3 gradient seam
/// (`dτ/dr = tau3_offsite_deriv_r_h`):
///
/// ```text
///   W_αβ = (1/3) Σ_ij (γ3_i q_i²) q_j Σ_T (dτ/dr)(|r_ij+T|, h_ij) s_α s_β / r
/// ```
///
/// with `s = r_ij + T` and same-atom pairs skipping only the home image. Unlike
/// the gradient (where same-atom ±T self-images cancel and are dropped), the
/// `s⊗s` weight is even in `T`, so same-atom self-images DO contribute to the
/// stress and are kept. `η` is frozen here (this gates the direct virial); the
/// `η(CN)` chain — `Σ (∂E_3/∂η) dη/dε`, `dη/dε = (dη/dCN) dCN/dε` — is a separate
/// contribution reusing `periodic_coordination_strain_derivatives`, exactly as
/// for the γ2 short-range term. Caller forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn periodic_third_order_twobody_stress(
    shell_centers: &[[f64; 3]],
    shell_charges: &[f64],
    shell_eta: &[f64],
    shell_atoms: &[usize],
    gamma3: &[f64],
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
) -> [[f64; 3]; 3] {
    use crate::formula::thirdorder::tau3_offsite_deriv_r_h;
    let nshell = shell_centers.len();
    let mut virial = [[0.0; 3]; 3];
    for i in 0..nshell {
        for j in 0..nshell {
            let sum = shell_eta[i] + shell_eta[j];
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * shell_eta[i] * shell_eta[j] / sum;
            // weight_ij = (1/3)(γ3_i q_i²) q_j; asymmetric in i↔j, so run all
            // ordered pairs (no ½) exactly as the energy contraction does.
            let weight = gamma3[i] * shell_charges[i] * shell_charges[i] * shell_charges[j] / 3.0;
            if weight == 0.0 {
                continue;
            }
            let same_atom = shell_atoms[i] == shell_atoms[j];
            let base = [
                shell_centers[i][0] - shell_centers[j][0],
                shell_centers[i][1] - shell_centers[j][1],
                shell_centers[i][2] - shell_centers[j][2],
            ];
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let scale = weight * tau3_offsite_deriv_r_h(r, h) / r;
                for (a, row) in virial.iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += scale * s[a] * s[b];
                    }
                }
            }
        }
    }
    virial
}

/// `η(CN)` chain of the periodic second-order-γ stress (the CN sibling of the
/// direct virials [`EwaldSummation::stress`](crate::periodic::EwaldSummation::stress) +
/// [`periodic_second_order_sr_stress`]).
/// The effective-Coulomb hardness `η_s` depends on geometry through the g-xTB
/// erf `CN` of its atom, so the γ2 energy carries a chain
/// `dE_γ2/dε = Σ_s (∂E_γ2/∂η_s) dη_s/dε`, `dη_s/dε = (dη_s/dCN) dCN_{A(s)}/dε`.
/// This forms the per-shell η-adjoint (mirroring `build_charge_gamma2_periodic`'s
/// `d_eta_i` seam: onsite `γ_model(0)` for same-atom pairs + the short-range
/// `γ_model(r+T)` images, same-atom home skipped; the Ewald 1/r part is
/// η-independent):
///
/// ```text
///   B_s = Σ_{s'} q_s q_{s'} [ δ_{A(s),A(s')} ∂γ_model(0)/∂η_s
///                             + Σ_T' ∂γ_model(|r_ss'+T|)/∂η_s ]
///   A_c = Σ_{s∈c} B_s (dη_s/dCN)        (per-atom CN adjoint)
///   W_αβ = Σ_c A_c dCN_c/dε_αβ
/// ```
///
/// The `½ qᵀγq` energy weight makes the diagonal (`s'=s`, both η slots) fall out
/// with a SINGLE `∂γ/∂η_i` per ordered pair — no factor-2 special case. Caller
/// supplies `d_eta_dcn[s] = dη_s/dCN` (`shell_hardness_cn_derivative_factor`) and
/// the strained-CN response `cn_strain_derivatives[c] = dCN_c/dε`
/// (`periodic_coordination_strain_derivatives`). Caller forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn periodic_second_order_eta_cn_stress(
    shell_centers: &[[f64; 3]],
    shell_charges: &[f64],
    shell_hardness: &[f64],
    shell_atoms: &[usize],
    d_eta_dcn: &[f64],
    gexp: f64,
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
) -> [[f64; 3]; 3] {
    let nshell = shell_centers.len();
    let nat = cn_strain_derivatives.len();
    // Per-shell η-adjoint B_s = ∂E_γ2/∂η_s.
    let mut b = vec![0.0; nshell];
    for s in 0..nshell {
        for sp in 0..nshell {
            let same_atom = shell_atoms[s] == shell_atoms[sp];
            let mut d_eta = 0.0;
            if same_atom {
                // Molecular onsite kernel (the T=0 term the image sum skips).
                d_eta += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    0.0,
                    shell_hardness[s],
                    shell_hardness[sp],
                    gexp,
                );
            }
            let base = [
                shell_centers[s][0] - shell_centers[sp][0],
                shell_centers[s][1] - shell_centers[sp][1],
                shell_centers[s][2] - shell_centers[sp][2],
            ];
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                d_eta += gxtb_effective_coulomb_gamma_deriv_eta_i(
                    r,
                    shell_hardness[s],
                    shell_hardness[sp],
                    gexp,
                );
            }
            b[s] += shell_charges[s] * shell_charges[sp] * d_eta;
        }
    }
    // Per-atom CN adjoint A_c = Σ_{s∈c} B_s (dη_s/dCN).
    let mut a = vec![0.0; nat];
    for s in 0..nshell {
        a[shell_atoms[s]] += b[s] * d_eta_dcn[s];
    }
    // W_αβ = Σ_c A_c dCN_c/dε_αβ.
    let mut virial = [[0.0; 3]; 3];
    for (c, &adjoint) in a.iter().enumerate() {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += adjoint * cn_strain_derivatives[c][alpha][beta];
            }
        }
    }
    virial
}

/// `η(CN)` chain of the periodic two-body THIRD-ORDER (τ3) stress (the CN
/// sibling of [`periodic_third_order_twobody_stress`]). The τ kernel runs on the
/// harmonic-mean hardness `h_ij = 2η_iη_j/(η_i+η_j)`, so the τ3 energy
/// `E_3 = (1/3) Σ_ij (γ3_i q_i²) τ_ij q_j` carries a chain
/// `dE_3/dε = Σ_s (∂E_3/∂η_s) dη_s/dε`. Because the energy weight
/// `(1/3)(γ3_i q_i²) q_j` is ASYMMETRIC, each shell `s` collects a first-index
/// (`i=s`) AND a second-index (`j=s`) leg; both share the same `∂h/∂η`
/// factor `2η_o²/(η_s+η_o)²`:
///
/// ```text
///   ∂τ_ij/∂h = tau3_onsite_deriv_h(h)·δ_same-atom + Σ_T' tau3_offsite_deriv_h(|r+T|,h)
///   B_s = (1/3) Σ_o (∂τ_{s,o}/∂h)(2η_o²/(η_s+η_o)²)(γ3_s q_s² q_o + γ3_o q_o² q_s)
///   A_c = Σ_{s∈c} B_s (dη_s/dCN);   W_αβ = Σ_c A_c dCN_c/dε_αβ
/// ```
///
/// (the `o=s` diagonal falls out correctly: the two legs sum to the full
/// `∂h_ss/∂η_s = 1`). Same-atom home image skipped exactly as the τ build. Caller
/// supplies `d_eta_dcn`/`cn_strain_derivatives` as for the γ2 η chain and forms
/// `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn periodic_third_order_eta_cn_stress(
    shell_centers: &[[f64; 3]],
    shell_charges: &[f64],
    shell_eta: &[f64],
    shell_atoms: &[usize],
    gamma3: &[f64],
    d_eta_dcn: &[f64],
    cutoff: f64,
    images: &[crate::periodic::LatticeImage],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
) -> [[f64; 3]; 3] {
    use crate::formula::thirdorder::{tau3_offsite_deriv_h, tau3_onsite_deriv_h};
    let nshell = shell_centers.len();
    let nat = cn_strain_derivatives.len();
    let mut b = vec![0.0; nshell];
    for s in 0..nshell {
        for o in 0..nshell {
            let sum = shell_eta[s] + shell_eta[o];
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * shell_eta[s] * shell_eta[o] / sum;
            let same_atom = shell_atoms[s] == shell_atoms[o];
            // ∂τ_{s,o}/∂h: onsite (T=0 same-atom) + short-range images.
            let mut dt_dh = if same_atom {
                tau3_onsite_deriv_h(h)
            } else {
                0.0
            };
            let base = [
                shell_centers[s][0] - shell_centers[o][0],
                shell_centers[s][1] - shell_centers[o][1],
                shell_centers[s][2] - shell_centers[o][2],
            ];
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                dt_dh += tau3_offsite_deriv_h(r, h);
            }
            // ∂h_{s,o}/∂η_s = ∂h_{o,s}/∂η_s = 2η_o²/(η_s+η_o)² (both legs share it).
            let dh = 2.0 * shell_eta[o] * shell_eta[o] / (sum * sum);
            let bracket = gamma3[s] * shell_charges[s] * shell_charges[s] * shell_charges[o]
                + gamma3[o] * shell_charges[o] * shell_charges[o] * shell_charges[s];
            b[s] += dt_dh * dh * bracket / 3.0;
        }
    }
    let mut a = vec![0.0; nat];
    for s in 0..nshell {
        a[shell_atoms[s]] += b[s] * d_eta_dcn[s];
    }
    let mut virial = [[0.0; 3]; 3];
    for (c, &adjoint) in a.iter().enumerate() {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += adjoint * cn_strain_derivatives[c][alpha][beta];
            }
        }
    }
    virial
}

/// Materialized front of [`build_charge_gamma2_periodic_into`] (design §12
/// Response caching and streaming(iv)): the same builder writing `∂γ₂/∂R` into a `MaterializeSink`.
/// `eta_derivatives = Some(..)` enables the derivatives, as before. Production
/// goes through `build_charge_gamma2` (the front that dispatches to the
/// periodic branch); this materializing entry is what the periodic-kernel tests
/// call directly.
#[cfg(test)]
pub(crate) fn build_charge_gamma2_periodic(
    cell: &crate::periodic::Lattice,
    molecule: &Molecule,
    shell_atoms: &[usize],
    shell_active: &[bool],
    hardness: &[f64],
    gexp: f64,
    eta_derivatives: Option<&[Vec<(usize, f64)>]>,
) -> Result<(Matrix, Vec<Matrix>)> {
    let mut sink = MaterializeSink::new();
    let gamma = build_charge_gamma2_periodic_into(
        cell,
        molecule,
        shell_atoms,
        shell_active,
        hardness,
        gexp,
        eta_derivatives,
        &mut sink,
    )?;
    Ok((gamma, sink.take(DerivativeFamily::ChargeGamma2)))
}

/// Periodic second-order kernel (THEORY.md §4):
///
/// ```text
///   γ_per[s,s'] = Γ_per(r_AB)                                  (Ewald 1/r)
///               + Σ_T' [γ_model(|r_AB+T|; η_s, η_s') − 1/|r_AB+T|]
///               + δ_AB γ_model(0; η_s, η_s')                    (onsite rules)
/// ```
///
/// with atoms `A ∋ s`, `B ∋ s'`; `Σ_T'` skips the `A=B, T=0` term; the Ewald
/// diagonal carries the self/background pieces so `E = ½ qᵀ γ_per q` is
/// complete. Reduces exactly to the molecular kernel in the big-box limit
/// (Γ_per → 1/r, corrections → T=0 only, diagonal Γ → 0). Inactive shells
/// keep zero rows exactly like the molecular builder.
pub(crate) fn build_charge_gamma2_periodic_into(
    cell: &crate::periodic::Lattice,
    molecule: &Molecule,
    shell_atoms: &[usize],
    shell_active: &[bool],
    hardness: &[f64],
    gexp: f64,
    // Sparse per-shell η(CN) geometry responses `(component, dη/dR_c)`
    // (PBC Phase 7). `Some` enables the geometry derivatives: LR through the
    // Ewald field kernel (η-independent), the short-range difference through
    // `γ′ + 1/r²`, and the η chain through the SR + onsite kernels. Same-atom
    // pair blocks carry NO geometric part (±T self-images cancel exactly;
    // the Ewald diagonal is lattice-only).
    eta_derivatives: Option<&[Vec<(usize, f64)>]>,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    let nshell = shell_atoms.len();
    let nat = molecule.len();
    if shell_active.len() != nshell || hardness.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic gamma2 shell arrays".to_string(),
            expected: format!("{nshell} shell entries"),
            actual: format!(
                "{} active flags, {} hardness values",
                shell_active.len(),
                hardness.len()
            ),
        });
    }
    if let Some(eta) = eta_derivatives
        && eta.len() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic gamma2 eta derivatives".to_string(),
            expected: format!("{nshell} shell entries"),
            actual: format!("{} eta derivative rows", eta.len()),
        });
    }
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

    let ewald = crate::periodic::EwaldSummation::new(cell, nat, GXTB_PERIODIC_EWALD_TOLERANCE)?;
    let coulomb = ewald.coulomb_matrix(&positions);
    let images = crate::periodic::lattice_translations_within(
        cell,
        GXTB_PERIODIC_GAMMA_SR_CUTOFF,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;

    let mut gamma = Matrix::zeros(nshell, nshell);
    if eta_derivatives.is_some() {
        sink.reserve(DerivativeFamily::ChargeGamma2, nshell, nshell, 3 * nat)?;
    }
    for i in 0..nshell {
        if !shell_active[i] {
            continue;
        }
        for j in i..nshell {
            if !shell_active[j] {
                continue;
            }
            let atom_i = shell_atoms[i];
            let atom_j = shell_atoms[j];
            let mut value = coulomb[atom_i][atom_j];
            // Accumulated ∂γ_per/∂η legs for the CN chain.
            let mut d_eta_i = 0.0;
            let mut d_eta_j = 0.0;
            if atom_i == atom_j {
                // Molecular onsite kernel (diagonal η, same-atom harmonic
                // mean) — the T=0 term the image sum skips.
                value += gxtb_effective_coulomb_gamma(0.0, hardness[i], hardness[j], gexp);
                if eta_derivatives.is_some() {
                    d_eta_i += gxtb_effective_coulomb_gamma_deriv_eta_i(
                        0.0,
                        hardness[i],
                        hardness[j],
                        gexp,
                    );
                    d_eta_j += gxtb_effective_coulomb_gamma_deriv_eta_i(
                        0.0,
                        hardness[j],
                        hardness[i],
                        gexp,
                    );
                }
            }
            let base = [
                positions[atom_i][0] - positions[atom_j][0],
                positions[atom_i][1] - positions[atom_j][1],
                positions[atom_i][2] - positions[atom_j][2],
            ];
            for image in &images {
                if atom_i == atom_j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if r <= 1.0e-12 || r > GXTB_PERIODIC_GAMMA_SR_CUTOFF {
                    continue;
                }
                value += gxtb_effective_coulomb_gamma(r, hardness[i], hardness[j], gexp) - 1.0 / r;
                if eta_derivatives.is_some() {
                    d_eta_i +=
                        gxtb_effective_coulomb_gamma_deriv_eta_i(r, hardness[i], hardness[j], gexp);
                    d_eta_j +=
                        gxtb_effective_coulomb_gamma_deriv_eta_i(r, hardness[j], hardness[i], gexp);
                    if atom_i != atom_j {
                        // d[γ − 1/r]/dr scattered onto the two atoms.
                        let radial =
                            gxtb_effective_coulomb_gamma_deriv_r(r, hardness[i], hardness[j], gexp)
                                + 1.0 / (r * r);
                        for axis in 0..3 {
                            let unit = shifted[axis] / r;
                            let ci = 3 * atom_i + axis;
                            let cj = 3 * atom_j + axis;
                            sink.add_element(
                                DerivativeFamily::ChargeGamma2,
                                ci,
                                i,
                                j,
                                radial * unit,
                            );
                            sink.add_element(
                                DerivativeFamily::ChargeGamma2,
                                cj,
                                i,
                                j,
                                -(radial * unit),
                            );
                            if i != j {
                                sink.add_element(
                                    DerivativeFamily::ChargeGamma2,
                                    ci,
                                    j,
                                    i,
                                    radial * unit,
                                );
                                sink.add_element(
                                    DerivativeFamily::ChargeGamma2,
                                    cj,
                                    j,
                                    i,
                                    -(radial * unit),
                                );
                            }
                        }
                    }
                }
            }
            gamma[(i, j)] = value;
            gamma[(j, i)] = value;
            if let Some(eta) = eta_derivatives {
                if atom_i != atom_j {
                    // Long-range Ewald part (η-independent): the field
                    // kernel is the exact position derivative of Γ_per.
                    let field = ewald.field_kernel(base, false);
                    for axis in 0..3 {
                        let ci = 3 * atom_i + axis;
                        let cj = 3 * atom_j + axis;
                        sink.add_element(DerivativeFamily::ChargeGamma2, ci, i, j, field[axis]);
                        sink.add_element(DerivativeFamily::ChargeGamma2, ci, j, i, field[axis]);
                        sink.add_element(DerivativeFamily::ChargeGamma2, cj, i, j, -(field[axis]));
                        sink.add_element(DerivativeFamily::ChargeGamma2, cj, j, i, -(field[axis]));
                    }
                }
                add_sparse_shell_pair_derivatives(
                    sink,
                    DerivativeFamily::ChargeGamma2,
                    i,
                    j,
                    i != j,
                    &eta[i],
                    d_eta_i,
                    &eta[j],
                    d_eta_j,
                    1.0,
                );
            }
        }
    }
    Ok(gamma)
}

/// Cartesian **second** derivatives `∂²γ₂[i,j]/∂R_a∂R_b` of the second-order
/// effective-Coulomb kernel, returned materialized as `[3N][3N]` `nshell×nshell`
/// matrices — the geometry-kernel `d²γ₂` the SCC-Coulomb energy Hessian needs.
/// This is additive: it is NOT on the production energy/gradient path (only the
/// analytic-Hessian assembler calls it), so it changes no existing behavior.
///
/// `γ₂[i,j] = γ(r_IJ, η_i, η_j, gexp)` with `η_s = η(U_s, k_cn, CN)` (CN-dependent
/// shell hardness). The second derivative is the full `(r, η_i, η_j)` chain rule,
/// where `η_s` responds to geometry through `CN_atom(s)(R)`:
/// - `η_s,a = η'(CN)·CN_a`, `η_s,ab = η'(CN)·CN_ab + η''(CN)·CN_a·CN_b`;
/// - `r` first/second derivatives are the closed-form distance descriptors
///   (`r_a = ±u`, `r_ab = ±(δ − u⊗u)/r`).
///
/// The onsite diagonal `γ₂[i,i] = η_i`, so `γ₂[i,i],ab = η_i,ab` exactly. Inactive
/// charge shells contribute zero. `coordination`/`dcn_dr`/`d2cn_dr` are the g-xTB
/// erf CN and its first (`[atom][3N]`) and second (`[atom]` `3N×3N`) derivatives —
/// the same CN that drives `η` and the state's stored `γ₂` first derivatives.
///
/// Note: materializing `[3N][3N]` `nshell×nshell` is `O((3N)²·nshell²)` memory;
/// intended for molecule-sized Hessians. A per-shell-pair contraction (no
/// materialization) is the large-system optimization.
/// Generic core of the gamma2 kernel geometry second derivative: walks every
/// active shell pair ONCE (diagonal + upper triangle) and hands each
/// `(i, j, a, b) -> d2gamma_ij[a][b]` value to `emit`. The two public fronts
/// share this exact code path:
/// [`charge_gamma2_second_derivatives`] materializes the full `[3N][3N]`
/// `nshell x nshell` tensor (small systems / elementwise tests), while
/// [`charge_gamma2_second_derivative_contractions`] streams adjoint
/// contractions in O(K * (3N)^2) memory -- the materialized tensor is O(N^4)
/// and was the top large-system memory blocker.
fn charge_gamma2_second_derivatives_core<F: FnMut(usize, usize, usize, usize, f64)>(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
    mut emit: F,
) -> Result<()> {
    let nshell = shells.len();
    let ndof = 3 * nat;
    let gexp = match required_global_scalar_any(
        view,
        &[
            "charge_effective_gexp",
            "second_order_charge_gexp",
            "coulomb_charge_effective_gexp",
        ],
    ) {
        Ok(val) => val,
        Err(_) => GXTB_EFFECTIVE_CHARGE_GEXP,
    };

    // Per-shell effective hardness η and its CN first/second derivatives.
    let mut eta = vec![0.0; nshell];
    let mut deta = vec![0.0; nshell];
    let mut d2eta = vec![0.0; nshell];
    for (s, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let cn = coordination[shell.atom_index];
        let hardness = required_shell_hardness(view, shell, cn, false)?;
        let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
        eta[s] = gxtb_effective_coulomb_eta(hardness, hubbard_cn_scale, cn);
        deta[s] = gxtb_effective_coulomb_eta_deriv_cn(hardness, hubbard_cn_scale, cn);
        d2eta[s] =
            crate::formula::gxtb_effective_coulomb_eta_deriv2_cn(hardness, hubbard_cn_scale, cn);
    }

    // ∂r/∂R and ∂²r/∂R² for the distance between two atom centers.
    let r_grad = |dof: usize, ai: usize, aj: usize, u: &[f64; 3]| -> f64 {
        let (atom, axis) = (dof / 3, dof % 3);
        if atom == ai {
            u[axis]
        } else if atom == aj {
            -u[axis]
        } else {
            0.0
        }
    };
    let r_hess = |a: usize, b: usize, ai: usize, aj: usize, u: &[f64; 3], r: f64| -> f64 {
        let (aa, ax) = (a / 3, a % 3);
        let (bb, bx) = (b / 3, b % 3);
        let sa = if aa == ai {
            1.0
        } else if aa == aj {
            -1.0
        } else {
            return 0.0;
        };
        let sb = if bb == ai {
            1.0
        } else if bb == aj {
            -1.0
        } else {
            return 0.0;
        };
        let kron = if ax == bx { 1.0 } else { 0.0 };
        sa * sb * (kron - u[ax] * u[bx]) / r
    };

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        let ai = shells[i].atom_index;
        // Diagonal onsite: γ₂[i,i] = η_i ⇒ γ₂[i,i],ab = η_i,ab.
        for a in 0..ndof {
            for b in 0..ndof {
                emit(
                    i,
                    i,
                    a,
                    b,
                    deta[i] * d2cn_dr[ai][(a, b)] + d2eta[i] * dcn_dr[ai][a] * dcn_dr[ai][b],
                );
            }
        }
        for j in (i + 1)..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let aj = shells[j].atom_index;
            let r = shell_distance(&shells[i], &shells[j]);
            let g_r = if r > 1.0e-12 {
                gxtb_effective_coulomb_gamma_deriv_r(r, eta[i], eta[j], gexp)
            } else {
                0.0
            };
            let g_ei = gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[i], eta[j], gexp);
            let g_ej = gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[j], eta[i], gexp);
            let hh = crate::formula::gxtb_effective_coulomb_gamma_second_derivatives(
                r, eta[i], eta[j], gexp,
            );
            let mut u = [0.0; 3];
            if r > 1.0e-12 {
                for (ax, u_ax) in u.iter_mut().enumerate() {
                    *u_ax = (shells[i].center[ax] - shells[j].center[ax]) / r;
                }
            }
            for a in 0..ndof {
                let ra = if r > 1.0e-12 {
                    r_grad(a, ai, aj, &u)
                } else {
                    0.0
                };
                let eia = deta[i] * dcn_dr[ai][a];
                let eja = deta[j] * dcn_dr[aj][a];
                for b in 0..ndof {
                    let rb = if r > 1.0e-12 {
                        r_grad(b, ai, aj, &u)
                    } else {
                        0.0
                    };
                    let eib = deta[i] * dcn_dr[ai][b];
                    let ejb = deta[j] * dcn_dr[aj][b];
                    let r_ab = if r > 1.0e-12 {
                        r_hess(a, b, ai, aj, &u, r)
                    } else {
                        0.0
                    };
                    let ei_ab =
                        deta[i] * d2cn_dr[ai][(a, b)] + d2eta[i] * dcn_dr[ai][a] * dcn_dr[ai][b];
                    let ej_ab =
                        deta[j] * d2cn_dr[aj][(a, b)] + d2eta[j] * dcn_dr[aj][a] * dcn_dr[aj][b];
                    let value = g_r * r_ab
                        + g_ei * ei_ab
                        + g_ej * ej_ab
                        + hh.d2_dr2 * ra * rb
                        + hh.d2_deta_i2 * eia * eib
                        + hh.d2_deta_j2 * eja * ejb
                        + hh.d2_dr_deta_i * (ra * eib + rb * eia)
                        + hh.d2_dr_deta_j * (ra * ejb + rb * eja)
                        + hh.d2_deta_i_deta_j * (eia * ejb + eib * eja);
                    emit(i, j, a, b, value);
                }
            }
        }
    }
    Ok(())
}

/// Materialized `[3N][3N]` gamma2 kernel geometry second derivatives (the
/// original interface -- O(N^4) memory; small systems and elementwise tests).
#[cfg_attr(not(test), allow(dead_code))] // elementwise test reference (production streams via the sink core)
pub(crate) fn charge_gamma2_second_derivatives(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
) -> Result<Vec<Vec<Matrix>>> {
    let nshell = shells.len();
    let ndof = 3 * nat;
    let mut d2gamma = vec![vec![Matrix::zeros(nshell, nshell); ndof]; ndof];
    charge_gamma2_second_derivatives_core(
        view,
        shells,
        coordination,
        dcn_dr,
        d2cn_dr,
        nat,
        |i, j, a, b, value| {
            d2gamma[a][b][(i, j)] = value;
            if i != j {
                d2gamma[a][b][(j, i)] = value;
            }
        },
    )?;
    Ok(d2gamma)
}

/// STREAMED adjoint contractions of the gamma2 kernel geometry second
/// derivative: for each adjoint `W_k` (`nshell x nshell`) returns the
/// `3N x 3N` matrix `C_k[a][b] = sum_ij W_k[(i,j)] * d2gamma_ij[a][b]`
/// WITHOUT materializing the O(N^4) tensor (memory O(K * (3N)^2)). The core
/// emits each symmetric pair once, so a pair's weight is
/// `W[(i,j)] + W[(j,i)]` (diagonal: `W[(i,i)]`) -- identical to contracting
/// the full materialized tensor. This is what the frozen second-order and
/// offsite-reference Hessian blocks actually need (`1/2 q^T gamma_ab q` and
/// `sum' q_i c_j gamma_ab(j,i)` are scalar contractions per (a,b)).
pub(crate) fn charge_gamma2_second_derivative_contractions(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
    adjoints: &[Matrix],
) -> Result<Vec<Matrix>> {
    let ndof = 3 * nat;
    let mut out = vec![Matrix::zeros(ndof, ndof); adjoints.len()];
    let mut weights = vec![0.0; adjoints.len()];
    let mut last_pair = (usize::MAX, usize::MAX);
    charge_gamma2_second_derivatives_core(
        view,
        shells,
        coordination,
        dcn_dr,
        d2cn_dr,
        nat,
        |i, j, a, b, value| {
            if (i, j) != last_pair {
                for (k, adjoint) in adjoints.iter().enumerate() {
                    weights[k] = if i == j {
                        adjoint[(i, i)]
                    } else {
                        adjoint[(i, j)] + adjoint[(j, i)]
                    };
                }
                last_pair = (i, j);
            }
            for (k, weight) in weights.iter().enumerate() {
                if *weight != 0.0 {
                    out[k][(a, b)] += weight * value;
                }
            }
        },
    )?;
    Ok(out)
}

/// Cartesian **second** derivatives `d2 tau3[i,j] / dR_a dR_b` of the LIVE V140
/// two-body third-order tau matrix, returned materialized as `[3N][3N]`
/// `nshell x nshell` matrices -- the geometry-kernel `d2 tau3` the third-order
/// charge energy Hessian needs (the third-order energy is
/// `E_3 = (1/3) sum_i gamma3_i q_i^2 (tau3 q)_i`, so at frozen density its
/// geometry Hessian contracts `d2 tau3` with the charges twice-and-once).
///
/// This differentiates the SAME tau matrix that `build_charge_tau3` assembles
/// (V140 spec, NOT the dead legacy `gamma3_offsite` kernel). Unlike the MFX gamma
/// (a pure `r`-chain), tau3 is a TWO-channel chain in `(r, h)` -- exactly like
/// `charge_gamma2_second_derivatives` -- where the harmonic-average shell hardness
/// `h = 2 eta_i eta_j / (eta_i + eta_j)` responds to geometry through the
/// CN-dependent effective-Coulomb hardnesses `eta_i(CN_ai)`, `eta_j(CN_aj)`:
/// - offsite (different atoms): `tau = tau(r, h)`, both channels live;
/// - onsite (same atom, incl. the diagonal where `h = eta_i`):
///   `tau = -TAU3_ONSITE_COEFF h^2`, so ONLY the `h(CN)` channel contributes
///   (`r`-channel vanishes), matching `build_charge_tau3`.
///
/// Composition (manual chain rule, mirroring the gamma2 builder):
/// - `r` first/second derivatives are the closed-form distance descriptors
///   (`r_a = +/- u_axis`, `r_ab = +/- (delta - u outer u)/r`);
/// - `eta_s` first/second derivatives are `eta_s,a = eta'(CN) CN_a`,
///   `eta_s,ab = eta'(CN) CN_ab + eta''(CN) CN_a CN_b` (the same
///   `gxtb_effective_coulomb_eta_deriv_cn` / `_deriv2_cn` gamma2 uses);
/// - `h(eta_i, eta_j)` is composed with `dh/deta_i = 2 eta_j^2/s^2`,
///   `dh/deta_j = 2 eta_i^2/s^2` (`s = eta_i + eta_j`) and the second partials
///   `d2h/deta_i^2 = -4 eta_j^2/s^3`, `d2h/deta_j^2 = -4 eta_i^2/s^3`,
///   `d2h/deta_i deta_j = 4 eta_i eta_j/s^3`;
/// - finally
///   `tau_ab = tau_rr r_a r_b + tau_r r_ab + tau_hh h_a h_b + tau_h h_ab
///             + tau_rh (r_a h_b + r_b h_a)`.
///
/// The formula-level `(r, h)` partials are `formula::thirdorder::tau3_offsite_*`
/// (offsite) and `tau3_onsite_*` (onsite). `coordination`/`dcn_dr`/`d2cn_dr` are
/// the g-xTB erf CN and its first (`[atom][3N]`) and second (`[atom]` `3N x 3N`)
/// derivatives -- the SAME CN that drives eta and the state's stored tau3 first
/// derivatives. Inactive charge shells contribute zero.
///
/// This is a density-independent geometry kernel, so the same materialized
/// `d2 tau3` feeds BOTH the frozen-density third-order Hessian and the CPSCF
/// `K = dF/dP` third-order kernel; the signature is kept parallel to
/// `charge_gamma2_second_derivatives` for that shared consumer.
///
/// Additive: NOT on the production energy/gradient path (only the analytic-Hessian
/// / CPSCF assembler calls it), so it changes no existing behavior.
///
/// Note: materializing `[3N][3N]` `nshell x nshell` is `O((3N)^2 nshell^2)`
/// memory; intended for molecule-sized Hessians. A per-shell-pair contraction (no
/// materialization) is the large-system optimization; the offsite tau is
/// short-ranged (decays as `u e^{-DECAY u}`), so nonzero `r`-channel blocks exist
/// only for off-atom pairs.
/// Generic sink core of the tau3 kernel geometry second derivative (the SAME
/// pattern as [`charge_gamma2_second_derivatives_core`]): walks every active
/// shell pair ONCE (`j >= i`) and emits each `(i, j, a, b) -> d2tau_ij[a][b]`
/// value. Shared by the materializing front (tests / elementwise use) and the
/// STREAMED adjoint-contraction front (the O(N^4)-memory fix).
fn charge_tau3_second_derivatives_core<F: FnMut(usize, usize, usize, usize, f64)>(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
    mut emit: F,
) -> Result<()> {
    use crate::formula::thirdorder as t3;
    let nshell = shells.len();
    let ndof = 3 * nat;

    // Per-shell effective-Coulomb hardness eta and its CN first/second
    // derivatives -- the SAME eta (and helpers) the gamma2/tau3 builders use.
    let mut eta = vec![0.0; nshell];
    let mut deta = vec![0.0; nshell];
    let mut d2eta = vec![0.0; nshell];
    for (s, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let cn = coordination[shell.atom_index];
        // build_charge_tau3 obtains eta via required_effective_coulomb_eta(...,false),
        // i.e. gxtb_effective_coulomb_eta(required_shell_hardness(...,false), k_cn, CN);
        // use the same base hardness so eta/deta/d2eta are mutually consistent.
        let hardness = required_shell_hardness(view, shell, cn, false)?;
        let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
        eta[s] = gxtb_effective_coulomb_eta(hardness, hubbard_cn_scale, cn);
        deta[s] = gxtb_effective_coulomb_eta_deriv_cn(hardness, hubbard_cn_scale, cn);
        d2eta[s] =
            crate::formula::gxtb_effective_coulomb_eta_deriv2_cn(hardness, hubbard_cn_scale, cn);
    }

    // dr/dR and d2r/dR2 for the distance between two atom centers.
    let r_grad = |dof: usize, ai: usize, aj: usize, u: &[f64; 3]| -> f64 {
        let (atom, axis) = (dof / 3, dof % 3);
        if atom == ai {
            u[axis]
        } else if atom == aj {
            -u[axis]
        } else {
            0.0
        }
    };
    let r_hess = |a: usize, b: usize, ai: usize, aj: usize, u: &[f64; 3], r: f64| -> f64 {
        let (aa, ax) = (a / 3, a % 3);
        let (bb, bx) = (b / 3, b % 3);
        let sa = if aa == ai {
            1.0
        } else if aa == aj {
            -1.0
        } else {
            return 0.0;
        };
        let sb = if bb == ai {
            1.0
        } else if bb == aj {
            -1.0
        } else {
            return 0.0;
        };
        let kron = if ax == bx { 1.0 } else { 0.0 };
        sa * sb * (kron - u[ax] * u[bx]) / r
    };

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        let ai = shells[i].atom_index;
        // j starts at i: the diagonal (i==j, h = eta_i) is a valid onsite entry.
        for j in i..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let aj = shells[j].atom_index;
            let ei = eta[i];
            let ej = eta[j];
            let s = ei + ej;
            if s <= 1.0e-12 {
                continue;
            }
            // Harmonic-average hardness h and its (eta_i, eta_j) derivatives.
            let s2 = s * s;
            let s3 = s2 * s;
            let dh_dei = 2.0 * ej * ej / s2;
            let dh_dej = 2.0 * ei * ei / s2;
            let d2h_dei2 = -4.0 * ej * ej / s3;
            let d2h_dej2 = -4.0 * ei * ei / s3;
            let d2h_deiej = 4.0 * ei * ej / s3;
            let h = 2.0 * ei * ej / s;

            let same_atom = ai == aj;
            let r = if same_atom {
                0.0
            } else {
                shell_distance(&shells[i], &shells[j])
            };
            if !same_atom && r <= 1.0e-12 {
                continue;
            }

            // (r, h) partials of tau for this pair.
            let (tau_r, tau_rr, tau_h, tau_hh, tau_rh) = if same_atom {
                // Onsite: no r dependence; only h channel.
                (
                    0.0,
                    0.0,
                    t3::tau3_onsite_deriv_h(h),
                    t3::tau3_onsite_deriv2_h(h),
                    0.0,
                )
            } else {
                (
                    t3::tau3_offsite_deriv_r_h(r, h),
                    t3::tau3_offsite_deriv2_r_h(r, h),
                    t3::tau3_offsite_deriv_h(r, h),
                    t3::tau3_offsite_deriv2_h(r, h),
                    t3::tau3_offsite_deriv_r_deriv_h(r, h),
                )
            };

            let mut u = [0.0; 3];
            if !same_atom {
                for (ax, u_ax) in u.iter_mut().enumerate() {
                    *u_ax = (shells[i].center[ax] - shells[j].center[ax]) / r;
                }
            }

            for a in 0..ndof {
                let ra = if same_atom {
                    0.0
                } else {
                    r_grad(a, ai, aj, &u)
                };
                let ei_a = deta[i] * dcn_dr[ai][a];
                let ej_a = deta[j] * dcn_dr[aj][a];
                let h_a = dh_dei * ei_a + dh_dej * ej_a;
                for b in 0..ndof {
                    let rb = if same_atom {
                        0.0
                    } else {
                        r_grad(b, ai, aj, &u)
                    };
                    let ei_b = deta[i] * dcn_dr[ai][b];
                    let ej_b = deta[j] * dcn_dr[aj][b];
                    let h_b = dh_dei * ei_b + dh_dej * ej_b;
                    let r_ab = if same_atom {
                        0.0
                    } else {
                        r_hess(a, b, ai, aj, &u, r)
                    };
                    // Second derivatives of eta_i, eta_j w.r.t. (dof a, dof b).
                    let ei_ab =
                        deta[i] * d2cn_dr[ai][(a, b)] + d2eta[i] * dcn_dr[ai][a] * dcn_dr[ai][b];
                    let ej_ab =
                        deta[j] * d2cn_dr[aj][(a, b)] + d2eta[j] * dcn_dr[aj][a] * dcn_dr[aj][b];
                    // Second derivative of h via the full h(eta_i(R), eta_j(R)) chain.
                    let h_ab = dh_dei * ei_ab
                        + dh_dej * ej_ab
                        + d2h_dei2 * ei_a * ei_b
                        + d2h_dej2 * ej_a * ej_b
                        + d2h_deiej * (ei_a * ej_b + ei_b * ej_a);
                    let value = tau_rr * ra * rb
                        + tau_r * r_ab
                        + tau_hh * h_a * h_b
                        + tau_h * h_ab
                        + tau_rh * (ra * h_b + rb * h_a);
                    emit(i, j, a, b, value);
                }
            }
        }
    }
    Ok(())
}

/// Materialized `[3N][3N]` tau3 kernel geometry second derivatives (the
/// original interface -- O(N^4) memory; small systems and elementwise tests).
#[cfg_attr(not(test), allow(dead_code))] // validated in isolation (tau3-matrix FD); streamed front feeds production
pub(crate) fn charge_tau3_second_derivatives(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
) -> Result<Vec<Vec<Matrix>>> {
    let nshell = shells.len();
    let ndof = 3 * nat;
    let mut d2tau = vec![vec![Matrix::zeros(nshell, nshell); ndof]; ndof];
    charge_tau3_second_derivatives_core(
        view,
        shells,
        coordination,
        dcn_dr,
        d2cn_dr,
        nat,
        |i, j, a, b, value| {
            d2tau[a][b][(i, j)] = value;
            if i != j {
                d2tau[a][b][(j, i)] = value;
            }
        },
    )?;
    Ok(d2tau)
}

/// STREAMED adjoint contractions of the tau3 kernel geometry second
/// derivative: `C_k[a][b] = sum_ij W_k[(i,j)] * d2tau_ij[a][b]` without the
/// O(N^4) tensor (memory O(K * (3N)^2)); pair weight `W[(i,j)] + W[(j,i)]`
/// (diagonal `W[(i,i)]`), identical to contracting the materialized tensor.
pub(crate) fn charge_tau3_second_derivative_contractions(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    nat: usize,
    adjoints: &[Matrix],
) -> Result<Vec<Matrix>> {
    let ndof = 3 * nat;
    let mut out = vec![Matrix::zeros(ndof, ndof); adjoints.len()];
    let mut weights = vec![0.0; adjoints.len()];
    let mut last_pair = (usize::MAX, usize::MAX);
    charge_tau3_second_derivatives_core(
        view,
        shells,
        coordination,
        dcn_dr,
        d2cn_dr,
        nat,
        |i, j, a, b, value| {
            if (i, j) != last_pair {
                for (k, adjoint) in adjoints.iter().enumerate() {
                    weights[k] = if i == j {
                        adjoint[(i, i)]
                    } else {
                        adjoint[(i, j)] + adjoint[(j, i)]
                    };
                }
                last_pair = (i, j);
            }
            for (k, weight) in weights.iter().enumerate() {
                if *weight != 0.0 {
                    out[k][(a, b)] += weight * value;
                }
            }
        },
    )?;
    Ok(out)
}

/// Cartesian **second** derivatives `d2 gamma_MFX[i,j] / dR_a dR_b` of the MFX
/// (range-separated) exchange gamma matrix, returned materialized as `[3N][3N]`
/// `nshell x nshell` matrices -- the density-independent geometry kernel that the
/// exchange energy Hessian and the CPSCF exchange kernel both need.
///
/// The MFX gamma is a PURE geometry kernel: it depends only on the interatomic
/// distance `r` between the two shells' atoms and on per-shell/element constants
/// (the exchange shell hardness `U`, the offdiagonal-l scale `F`, the averaging
/// exponent `xi`, the scaled vdW pair reference distance `r0`, and the exchange
/// globals `alpha`, `omega`, `k0`, `k1`). It has NO coordination-number (CN)
/// dependence -- `build_mfx_gamma` takes `_coordination` unused -- so unlike
/// `charge_gamma2_second_derivatives` there is NO CN chain here; this is a pure
/// `r(R)` chain:
///
/// ```text
/// d2gamma[a][b][i,j] = gamma_rr * r_a * r_b + gamma_r * r_ab
/// ```
///
/// where `gamma_r`/`gamma_rr` are the radial first/second derivatives
/// (`mfx_offsite_gamma_deriv_r` / `mfx_offsite_gamma_deriv2_r`) and the distance
/// descriptors are the closed forms `r_a = +/- u_axis`, `r_ab = +/- (delta - u
/// outer u) / r` (with `u` the unit vector from atom(j) to atom(i)).
///
/// Onsite entries carry a ZERO second derivative, matching `build_mfx_gamma`'s
/// onsite handling exactly: the diagonal self-interaction
/// `gamma[i,i] = alpha * c_diag * U_i` and the same-atom (different-shell) term
/// `gamma[i,j] = alpha * w` are both geometry-constant (no `r`), so their d2 is 0.
///
/// This is a density-independent kernel, so the same materialized `d2gamma_MFX`
/// feeds BOTH the frozen-density exchange Hessian and the CPSCF `K = dF/dP` MFX
/// (exchange) kernel; the signature is kept parallel to
/// `charge_gamma2_second_derivatives` (a shell-resolved `[3N][3N]` return) for
/// that shared consumer.
///
/// Additive: NOT on the production energy/gradient path (only the analytic-Hessian
/// / CPSCF assembler calls it), so it changes no existing behavior.
///
/// Note: materializing `[3N][3N]` `nshell x nshell` is `O((3N)^2 * nshell^2)`
/// memory. The MFX gamma is offsite-short-ranged (nonzero d2 only for off-atom
/// shell pairs), so a large-system variant would build the `3N x 3N` block only
/// for the nonzero pairs; do the FD-validated materialized form first.
pub(crate) fn mfx_gamma_second_derivatives(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    nat: usize,
    cell: Option<&crate::periodic::Lattice>,
) -> Result<Vec<Vec<Matrix>>> {
    let nshell = shells.len();
    let ndof = 3 * nat;

    // Per-shell exchange hardness `U = ps_fock_shell_hubbard * pa_hubbard_parameter`
    // (production default path; the DIAG_MFX_* scale flags are test-only and
    // absent here). Mirrors build_mfx_gamma's `hardness`.
    let hardness: Vec<_> = shells
        .iter()
        .map(|shell| {
            let mut val = view.shell_hardness_exchange_for_atom(
                shell.atomic_number,
                shell.shell0,
                shell.atom_index,
            )?;
            if val <= 1.0e-10 {
                val = view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
            }
            required_positive_parameter("ps_fock_shell_hubbard/pa_hubbard_parameter", val)
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-shell offdiagonal-l scale `F = pg_fock_offdiag_l(l)`.
    let offdiag: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "pg_fock_offdiag_l",
                view.offdiagonal_exchange_scaling(shell.angular_momentum)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-shell averaging exponent `xi = ps_fock_avg_exp`.
    let avg_exp: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "ps_fock_avg_exp",
                view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let exchange = view.exchange_globals()?;
    let alpha = exchange.alpha;
    let omega = exchange.omega;
    let k0 = exchange.mfx_scalar_2;
    let k1 = exchange.literal_4;

    // d^2 r / dR_a dR_b for the distance between two atom centers, with `u` the
    // unit vector from atom(aj) to atom(ai) (r_a = +/- u_axis).
    let r_hess = |a: usize, b: usize, ai: usize, aj: usize, u: &[f64; 3], r: f64| -> f64 {
        let (aa, ax) = (a / 3, a % 3);
        let (bb, bx) = (b / 3, b % 3);
        let sa = if aa == ai {
            1.0
        } else if aa == aj {
            -1.0
        } else {
            return 0.0;
        };
        let sb = if bb == ai {
            1.0
        } else if bb == aj {
            -1.0
        } else {
            return 0.0;
        };
        let kron = if ax == bx { 1.0 } else { 0.0 };
        sa * sb * (kron - u[ax] * u[bx]) / r
    };

    let mut d2gamma = vec![vec![Matrix::zeros(nshell, nshell); ndof]; ndof];
    for i in 0..nshell {
        let ai = shells[i].atom_index;
        // Diagonal onsite gamma[i,i] = alpha * c_diag * U_i is geometry-constant:
        // d2 = 0 (leave zero).
        for j in (i + 1)..nshell {
            let aj = shells[j].atom_index;
            // Same-atom (different-shell) gamma[i,j] = alpha * w is geometry-constant:
            // d2 = 0 (leave zero).
            if ai == aj {
                continue;
            }
            let xi = avg_exp[i].max(avg_exp[j]);
            let w = mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
            let r0 = required_positive_parameter(
                "hubbard_exp_r0 / scaled VDW pair radius",
                view.mfx_hubbard_exp_reference_distance(
                    shells[i].atomic_number,
                    shells[j].atomic_number,
                )?,
            )?;
            // PERIODIC: the value/first-derivative builders use the softmin
            // image blend γ̄ = Σ_T w_T γ(d_T); its second derivative carries
            // weight-variation legs a home-distance radial form cannot
            // express (this was P2-remainder-1: the molecular form here measured
            // 2.3e-2 Eh/bohr² of Hessian error on NaCl, where the nearest
            // images are not the home pair at all).
            if cell.is_some() {
                let home = [
                    shells[i].center[0] - shells[j].center[0],
                    shells[i].center[1] - shells[j].center[1],
                    shells[i].center[2] - shells[j].center[2],
                ];
                let block = softmin_pair_kernel_second_derivative(
                    cell,
                    home,
                    exchange_softmin_tau_sq(),
                    |d| mfx_offsite_gamma(d, w, r0, alpha, omega, k0, k1),
                    |d| mfx_offsite_gamma_deriv_r(d, w, r0, alpha, omega, k0, k1),
                    |d| crate::formula::mfx_offsite_gamma_deriv2_r(d, w, r0, alpha, omega, k0, k1),
                )?;
                for ax in 0..3 {
                    for bx in 0..3 {
                        let value = block[ax][bx];
                        for &(a, b, sign) in &[
                            (3 * ai + ax, 3 * ai + bx, 1.0),
                            (3 * aj + ax, 3 * aj + bx, 1.0),
                            (3 * ai + ax, 3 * aj + bx, -1.0),
                            (3 * aj + ax, 3 * ai + bx, -1.0),
                        ] {
                            d2gamma[a][b][(i, j)] = sign * value;
                            d2gamma[a][b][(j, i)] = sign * value;
                        }
                    }
                }
                continue;
            }
            let r = shell_distance(&shells[i], &shells[j]);
            if r <= 1.0e-12 {
                continue;
            }
            let g_r = mfx_offsite_gamma_deriv_r(r, w, r0, alpha, omega, k0, k1);
            let g_rr = crate::formula::mfx_offsite_gamma_deriv2_r(r, w, r0, alpha, omega, k0, k1);
            let mut u = [0.0; 3];
            for (ax, u_ax) in u.iter_mut().enumerate() {
                *u_ax = (shells[i].center[ax] - shells[j].center[ax]) / r;
            }
            // r_a is nonzero only for the 6 dofs on atoms ai/aj; iterate those.
            let dofs = [
                3 * ai,
                3 * ai + 1,
                3 * ai + 2,
                3 * aj,
                3 * aj + 1,
                3 * aj + 2,
            ];
            let r_grad = |dof: usize| -> f64 {
                let (atom, axis) = (dof / 3, dof % 3);
                if atom == ai {
                    u[axis]
                } else if atom == aj {
                    -u[axis]
                } else {
                    0.0
                }
            };
            for &a in &dofs {
                let ra = r_grad(a);
                for &b in &dofs {
                    let rb = r_grad(b);
                    let r_ab = r_hess(a, b, ai, aj, &u, r);
                    let value = g_rr * ra * rb + g_r * r_ab;
                    d2gamma[a][b][(i, j)] = value;
                    d2gamma[a][b][(j, i)] = value;
                }
            }
        }
    }
    Ok(d2gamma)
}

/// STREAMING contraction of the MFX gamma second derivative against a fixed
/// shell adjoint: `H[a][b] = sum_{i,j} v[i,j] * d2gamma_ij/dR_a dR_b` (the
/// `v_gamma : d2gamma` term of the MFX frozen-density Hessian), computed WITHOUT
/// materializing the `[3N][3N]` shell tensor (which is `O((3N)^2 nshell^2)`
/// memory -- tens of GB at ~100 atoms). Value-identical to
/// `v.trace_product(mfx_gamma_second_derivatives(..)[a][b])` summed over `(a,b)`:
/// each off-atom shell pair `(i<j)` scatters its `6x6` radial second derivative
/// (weighted by `v[i,j] + v[j,i]`, the symmetric tensor entries) into the two
/// atoms' Cartesian block. O(nshell^2) time, O((3N)^2) output only.
pub(crate) fn mfx_gamma_second_derivative_contraction(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    nat: usize,
    v_gamma_shell: &Matrix,
    cell: Option<&crate::periodic::Lattice>,
) -> Result<Matrix> {
    let nshell = shells.len();
    let ndof = 3 * nat;
    let hardness: Vec<_> = shells
        .iter()
        .map(|shell| {
            let mut val = view.shell_hardness_exchange_for_atom(
                shell.atomic_number,
                shell.shell0,
                shell.atom_index,
            )?;
            if val <= 1.0e-10 {
                val = view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
            }
            required_positive_parameter("ps_fock_shell_hubbard/pa_hubbard_parameter", val)
        })
        .collect::<Result<Vec<_>>>()?;
    let offdiag: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "pg_fock_offdiag_l",
                view.offdiagonal_exchange_scaling(shell.angular_momentum)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let avg_exp: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "ps_fock_avg_exp",
                view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let exchange = view.exchange_globals()?;
    let (alpha, omega, k0, k1) = (
        exchange.alpha,
        exchange.omega,
        exchange.mfx_scalar_2,
        exchange.literal_4,
    );
    let r_hess = |a: usize, b: usize, ai: usize, aj: usize, u: &[f64; 3], r: f64| -> f64 {
        let (aa, ax) = (a / 3, a % 3);
        let (bb, bx) = (b / 3, b % 3);
        let sa = if aa == ai {
            1.0
        } else if aa == aj {
            -1.0
        } else {
            return 0.0;
        };
        let sb = if bb == ai {
            1.0
        } else if bb == aj {
            -1.0
        } else {
            return 0.0;
        };
        let kron = if ax == bx { 1.0 } else { 0.0 };
        sa * sb * (kron - u[ax] * u[bx]) / r
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for i in 0..nshell {
        let ai = shells[i].atom_index;
        for j in (i + 1)..nshell {
            let aj = shells[j].atom_index;
            if ai == aj {
                continue;
            }
            let weight = v_gamma_shell[(i, j)] + v_gamma_shell[(j, i)];
            if weight == 0.0 {
                continue;
            }
            let xi = avg_exp[i].max(avg_exp[j]);
            let w = mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
            let r0 = required_positive_parameter(
                "hubbard_exp_r0 / scaled VDW pair radius",
                view.mfx_hubbard_exp_reference_distance(
                    shells[i].atomic_number,
                    shells[j].atomic_number,
                )?,
            )?;
            // PERIODIC: softmin image-blend second derivative — see the
            // materialized variant's comment (P2-remainder-1).
            if cell.is_some() {
                let home = [
                    shells[i].center[0] - shells[j].center[0],
                    shells[i].center[1] - shells[j].center[1],
                    shells[i].center[2] - shells[j].center[2],
                ];
                let block = softmin_pair_kernel_second_derivative(
                    cell,
                    home,
                    exchange_softmin_tau_sq(),
                    |d| mfx_offsite_gamma(d, w, r0, alpha, omega, k0, k1),
                    |d| mfx_offsite_gamma_deriv_r(d, w, r0, alpha, omega, k0, k1),
                    |d| crate::formula::mfx_offsite_gamma_deriv2_r(d, w, r0, alpha, omega, k0, k1),
                )?;
                for ax in 0..3 {
                    for bx in 0..3 {
                        let value = weight * block[ax][bx];
                        hessian[(3 * ai + ax, 3 * ai + bx)] += value;
                        hessian[(3 * aj + ax, 3 * aj + bx)] += value;
                        hessian[(3 * ai + ax, 3 * aj + bx)] -= value;
                        hessian[(3 * aj + ax, 3 * ai + bx)] -= value;
                    }
                }
                continue;
            }
            let r = shell_distance(&shells[i], &shells[j]);
            if r <= 1.0e-12 {
                continue;
            }
            let g_r = mfx_offsite_gamma_deriv_r(r, w, r0, alpha, omega, k0, k1);
            let g_rr = crate::formula::mfx_offsite_gamma_deriv2_r(r, w, r0, alpha, omega, k0, k1);
            let mut u = [0.0; 3];
            for (ax, u_ax) in u.iter_mut().enumerate() {
                *u_ax = (shells[i].center[ax] - shells[j].center[ax]) / r;
            }
            let dofs = [
                3 * ai,
                3 * ai + 1,
                3 * ai + 2,
                3 * aj,
                3 * aj + 1,
                3 * aj + 2,
            ];
            let r_grad = |dof: usize| -> f64 {
                let (atom, axis) = (dof / 3, dof % 3);
                if atom == ai {
                    u[axis]
                } else if atom == aj {
                    -u[axis]
                } else {
                    0.0
                }
            };
            for &a in &dofs {
                let ra = r_grad(a);
                for &b in &dofs {
                    let rb = r_grad(b);
                    let r_ab = r_hess(a, b, ai, aj, &u, r);
                    hessian[(a, b)] += weight * (g_rr * ra * rb + g_r * r_ab);
                }
            }
        }
    }
    Ok(hessian)
}

/// Materialized molecular second geometry derivative of the H0 (EHT) off-diagonal
/// PREFACTOR `f`, per ordered shell pair.
///
/// The H0 Hamiltonian off-diagonal is `H_ab = f(r, CN_a, CN_b) * S_tilde_ab`,
/// where `f = W * 0.5*(level_a + level_b) * P_a(r) * P_b(r)` depends ONLY on the
/// pair distance `r` and the two atoms' gxtb-erf coordination numbers `CN_a`,
/// `CN_b` (the SCF-charge dependence of H0 lives entirely in the scaled overlap
/// `S_tilde`, NOT in `f`). This builder returns `f`, its Cartesian first
/// derivative `df/dR` (`[3N]` matrices) and its Cartesian second derivative
/// `d2f/dR2` (`[3N][3N]` matrices), each `nshell x nshell`. It is the
/// prefactor-side companion of `charge_gamma2_second_derivatives`; both are
/// additive Hessian-analysis helpers OFF the production energy/gradient path.
///
/// Composition (manual chain rule, mirroring the gamma2 builder):
/// - the formula-level pieces `f`, `f_r`, `f_CNa`, `f_CNb`, `f_rr`, `f_r_CNa`,
///   `f_r_CNb` (and the vanishing CN-CN blocks) come from
///   `crate::formula::eht_prefactor_second_derivatives`, whose variable order is
///   `(r, CN_a, CN_b)` = indices `(0, 1, 2)`;
/// - `r(R)` first/second derivatives are the closed-form distance descriptors
///   (`r_a = +/- u`, `r_ab = +/- (delta - u outer u)/r`);
/// - `CN_a(R)`, `CN_b(R)` values + first derivatives come from
///   `gxtb_erf_coordination_numbers`; the per-atom second derivative `d2CN`
///   comes from `crate::hessian::analytic::coordination_number_atom_hessian`.
///
/// The AO H0 diagonal is the bare shell `level` (no prefactor product), so the
/// shell-diagonal `f[i][i]` is left zero here; only ordered off-diagonal shell
/// pairs `i != j` (INCLUDING same-atom different-shell pairs, for which `r = 0`
/// and the `r` channel vanishes because the two atoms coincide) carry a
/// prefactor. Shells are built the same way production H0 builds them
/// (`build_shell_basis` with `need_hessian`, the H0 self-energy level driven by
/// the gxtb-erf CN), so the per-shell parameters (Wolfsberg factor, CN-shifted
/// level, shell polynomial coefficients, covalent radius) match production.
///
/// Note: materializing `[3N][3N]` `nshell x nshell` is `O((3N)^2 * nshell^2)`
/// memory; intended for molecule-sized Hessians.
pub(crate) struct EhtPrefactorMolecularHessian {
    pub(crate) nshell: usize,
    pub(crate) ndof: usize,
    /// Prefactor value `f[i][j]` (`nshell x nshell`); shell-diagonal is zero.
    pub(crate) value: Matrix,
    /// `df[i][j]/dR_a`, one `nshell x nshell` matrix per Cartesian dof `a`.
    pub(crate) first: Vec<Matrix>,
    /// `d2f[i][j]/dR_a dR_b`, `[3N][3N]` `nshell x nshell` matrices. Materialized
    /// ONLY when the builder is called WITHOUT a `second_adjoint` (tests / small
    /// systems); this dense form is `O(ndof^2 * nshell^2) = O(N^4)` memory
    /// (tens of GB at ~100 atoms), so production passes an adjoint and reads
    /// [`Self::second_contracted`] instead.
    pub(crate) second: Vec<Vec<Matrix>>,
    /// When the builder is given a `second_adjoint` `m` (`nshell x nshell`), this
    /// is the folded contraction `second_contracted[a][b] = sum_ij m[i][j] *
    /// d2f[i][j]/dR_a dR_b` (`ndof x ndof`) -- the ONLY quantity the H0 frozen
    /// Hessian's `Term1` needs -- computed WITHOUT ever materializing `second`.
    /// `None` when the builder ran in the dense (`second`) mode.
    pub(crate) second_contracted: Option<Matrix>,
}

pub(crate) fn eht_prefactor_second_derivatives_molecular(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    second_adjoint: Option<&Matrix>,
) -> Result<EhtPrefactorMolecularHessian> {
    let nat = molecule.len();
    let ndof = 3 * nat;

    // gxtb-erf coordination number (the CN that drives the H0 self-energy level):
    // values + first derivatives (as [atom][3N]) + per-atom second derivative,
    // counted with the options' NN covalent-radius shifts — the CN the SCF's
    // H0 levels were built from (no model: the plain count, bit for bit).
    let shifts = options.nn_shift_view();
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;
    let cn = coordination.values;
    let dcn_dr: Vec<Vec<f64>> = coordination
        .derivatives
        .iter()
        .map(|per_moved| {
            let mut flat = vec![0.0; ndof];
            for (moved, comp) in per_moved.iter().enumerate() {
                flat[3 * moved] = comp[0];
                flat[3 * moved + 1] = comp[1];
                flat[3 * moved + 2] = comp[2];
            }
            flat
        })
        .collect();
    let mut d2cn_dr = Vec::with_capacity(nat);
    for atom in 0..nat {
        let mut hessian = Matrix::zeros(ndof, ndof);
        crate::hessian::analytic::coordination_number_atom_hessian_with_shifts(
            molecule,
            parameters,
            shifts,
            atom,
            &mut hessian,
        )?;
        d2cn_dr.push(hessian);
    }

    // Build the H0 shells exactly as production does: need_hessian q-vSZP shells
    // whose h0_shell level uses the gxtb-erf CN (the charge/basis CN uses its own
    // parameterization, but the H0 level CN is the gxtb-erf one built above).
    let mut opts = options.clone();
    opts.need_hessian = true;
    let basis_cn = if opts.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if opts.use_global_coordination_for_qvszp_basis_cn {
        crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters, molecule, shifts,
        )?
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            opts.coordination_steepness,
            opts.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let charges = eeqbc2025_basis_charges_with_shifts(parameters, molecule, shifts)?;
    let shells = build_shell_basis(parameters, molecule, &basis_cn.values, &cn, &charges, &opts)?;
    let nshell = shells.len();

    // Closed-form distance first/second derivatives (identical to the gamma2 builder).
    let r_grad = |dof: usize, ai: usize, aj: usize, u: &[f64; 3]| -> f64 {
        let (atom, axis) = (dof / 3, dof % 3);
        if atom == ai {
            u[axis]
        } else if atom == aj {
            -u[axis]
        } else {
            0.0
        }
    };
    let r_hess = |a: usize, b: usize, ai: usize, aj: usize, u: &[f64; 3], r: f64| -> f64 {
        let (aa, ax) = (a / 3, a % 3);
        let (bb, bx) = (b / 3, b % 3);
        let sa = if aa == ai {
            1.0
        } else if aa == aj {
            -1.0
        } else {
            return 0.0;
        };
        let sb = if bb == ai {
            1.0
        } else if bb == aj {
            -1.0
        } else {
            return 0.0;
        };
        let kron = if ax == bx { 1.0 } else { 0.0 };
        sa * sb * (kron - u[ax] * u[bx]) / r
    };

    let mut value = Matrix::zeros(nshell, nshell);
    let mut first = vec![Matrix::zeros(nshell, nshell); ndof];
    // Dense `second` (`[3N][3N]` nshell x nshell = O(N^4) memory) is built ONLY in
    // the test/no-adjoint path; production supplies `second_adjoint = Some(m)` and
    // we accumulate the folded `sum_ij m[i][j] d2f[i][j]/dRa dRb` (ndof x ndof).
    let build_dense = second_adjoint.is_none();
    let mut second: Vec<Vec<Matrix>> = if build_dense {
        vec![vec![Matrix::zeros(nshell, nshell); ndof]; ndof]
    } else {
        Vec::new()
    };
    // Folded accumulator (empty 0x0 in the dense path; ndof x ndof when folding).
    let mut second_contracted = if build_dense {
        Matrix::zeros(0, 0)
    } else {
        Matrix::zeros(ndof, ndof)
    };

    for i in 0..nshell {
        let a_shell = shells[i].h0_shell;
        let ai = shells[i].atom_index;
        // cn_shift = -(d level / d CN); shell_level_derivative_factor = -cn_shift.
        let cn_shift_a = -shells[i].shell_level_derivative_factor;
        // Ordered off-diagonal shell pairs (i != j); H0 AO-diagonal is the bare
        // level, so the prefactor is not defined on the shell diagonal.
        for j in 0..nshell {
            if i == j {
                continue;
            }
            let b_shell = shells[j].h0_shell;
            let aj = shells[j].atom_index;
            let cn_shift_b = -shells[j].shell_level_derivative_factor;

            let r = shell_distance(&shells[i], &shells[j]);
            // Same rcov both shells use: sum of the two shells' covalent radii.
            let rcov = a_shell.covalent_radius + b_shell.covalent_radius;
            let poly_a = crate::formula::shell_polynomial(
                a_shell.shpoly_element,
                a_shell.shpoly_shell,
                r,
                rcov,
            );
            let dpoly_a = crate::formula::shell_polynomial_deriv_r(
                a_shell.shpoly_element,
                a_shell.shpoly_shell,
                r,
                rcov,
            );
            let d2poly_a = crate::formula::shell_polynomial_deriv2_r(
                a_shell.shpoly_element,
                a_shell.shpoly_shell,
                rcov,
            );
            let poly_b = crate::formula::shell_polynomial(
                b_shell.shpoly_element,
                b_shell.shpoly_shell,
                r,
                rcov,
            );
            let dpoly_b = crate::formula::shell_polynomial_deriv_r(
                b_shell.shpoly_element,
                b_shell.shpoly_shell,
                r,
                rcov,
            );
            let d2poly_b = crate::formula::shell_polynomial_deriv2_r(
                b_shell.shpoly_element,
                b_shell.shpoly_shell,
                rcov,
            );

            // Formula-level value/gradient/Hessian in (r, CN_a, CN_b).
            let hh = crate::formula::eht_prefactor_second_derivatives(
                crate::formula::h0::wolfsberg_pair(a_shell, b_shell),
                a_shell.level,
                b_shell.level,
                cn_shift_a,
                cn_shift_b,
                poly_a,
                dpoly_a,
                d2poly_a,
                poly_b,
                dpoly_b,
                d2poly_b,
            );
            value[(i, j)] = hh.value;
            let f_r = hh.gradient[0];
            let f_cna = hh.gradient[1];
            let f_cnb = hh.gradient[2];
            let f_rr = hh.hessian[0][0];
            let f_r_cna = hh.hessian[0][1];
            let f_r_cnb = hh.hessian[0][2];
            let f_cna_cna = hh.hessian[1][1];
            let f_cnb_cnb = hh.hessian[2][2];
            let f_cna_cnb = hh.hessian[1][2];

            let mut u = [0.0; 3];
            if r > 1.0e-12 {
                for (ax, u_ax) in u.iter_mut().enumerate() {
                    *u_ax = (shells[i].center[ax] - shells[j].center[ax]) / r;
                }
            }

            // In the folded path, the adjoint weight `m[i][j]` is constant over the
            // (a, b) inner loops -- fetch it once per shell pair.
            let m_ij = if build_dense {
                0.0
            } else {
                second_adjoint.expect("folded path has an adjoint")[(i, j)]
            };

            for a in 0..ndof {
                let ra = if r > 1.0e-12 {
                    r_grad(a, ai, aj, &u)
                } else {
                    0.0
                };
                // First derivative df/dR_a = f_r r_a + f_CNa CNa_a + f_CNb CNb_a.
                // (f_CNa/f_CNb already carry the -cn_shift factor internally, so
                // CNa_a/CNb_a here are the bare dCN/dR rows.)
                first[a][(i, j)] = f_r * ra
                    + f_cna * dcn_component(&dcn_dr[ai], a)
                    + f_cnb * dcn_component(&dcn_dr[aj], a);
                for b in 0..ndof {
                    let rb = if r > 1.0e-12 {
                        r_grad(b, ai, aj, &u)
                    } else {
                        0.0
                    };
                    let r_ab = if r > 1.0e-12 {
                        r_hess(a, b, ai, aj, &u, r)
                    } else {
                        0.0
                    };
                    let cna_a = dcn_component(&dcn_dr[ai], a);
                    let cna_b = dcn_component(&dcn_dr[ai], b);
                    let cnb_a = dcn_component(&dcn_dr[aj], a);
                    let cnb_b = dcn_component(&dcn_dr[aj], b);
                    let cna_ab = d2cn_dr[ai][(a, b)];
                    let cnb_ab = d2cn_dr[aj][(a, b)];
                    // Full (r, CN_a, CN_b) chain rule for d2f/dR_a dR_b.
                    let out = f_r * r_ab
                        + f_cna * cna_ab
                        + f_cnb * cnb_ab
                        + f_rr * ra * rb
                        + f_r_cna * (ra * cna_b + rb * cna_a)
                        + f_r_cnb * (ra * cnb_b + rb * cnb_a)
                        + f_cna_cna * cna_a * cna_b
                        + f_cnb_cnb * cnb_a * cnb_b
                        + f_cna_cnb * (cna_a * cnb_b + cna_b * cnb_a);
                    if build_dense {
                        second[a][b][(i, j)] = out;
                    } else {
                        second_contracted[(a, b)] += m_ij * out;
                    }
                }
            }
        }
    }

    Ok(EhtPrefactorMolecularHessian {
        nshell,
        ndof,
        value,
        first,
        second,
        second_contracted: if build_dense {
            None
        } else {
            Some(second_contracted)
        },
    })
}

/// First derivative `dCN/dR_a` for the given per-atom CN gradient row.
#[inline]
fn dcn_component(dcn_row: &[f64], dof: usize) -> f64 {
    dcn_row.get(dof).copied().unwrap_or(0.0)
}

fn precompute_shell_eta_derivatives(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    nat: usize,
    include_legacy_cn_scaling: bool,
) -> Result<Vec<Vec<(usize, f64)>>> {
    let mut derivatives = vec![Vec::new(); shells.len()];
    for (shell_index, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let atom = shell.atom_index;
        if atom >= coordination_derivatives.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "charge shell CN derivative rows".to_string(),
                expected: format!("at least {} atom rows", atom + 1),
                actual: format!("{} atom rows", coordination_derivatives.len()),
            });
        }
        if coordination_derivatives[atom].len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "charge shell CN derivative row".to_string(),
                expected: format!("{nat} Cartesian atom rows"),
                actual: format!(
                    "{} Cartesian atom rows",
                    coordination_derivatives[atom].len()
                ),
            });
        }
        let d_eta_dcn = shell_hardness_cn_derivative_factor(
            view,
            shell,
            coordination[atom],
            include_legacy_cn_scaling,
        )?;
        if d_eta_dcn == 0.0 {
            continue;
        }
        for moved_atom in 0..nat {
            for axis in 0..3 {
                let dcn = coordination_derivatives[atom][moved_atom][axis];
                if dcn != 0.0 {
                    derivatives[shell_index].push((3 * moved_atom + axis, d_eta_dcn * dcn));
                }
            }
        }
    }
    Ok(derivatives)
}

#[allow(clippy::too_many_arguments)]
fn add_sparse_shell_pair_derivatives(
    sink: &mut dyn DerivativeSink,
    family: DerivativeFamily,
    row: usize,
    col: usize,
    mirror: bool,
    left: &[(usize, f64)],
    left_scale: f64,
    right: &[(usize, f64)],
    right_scale: f64,
    outer_scale: f64,
) {
    let mut li = 0;
    let mut ri = 0;
    while li < left.len() || ri < right.len() {
        let (component, left_value, right_value) =
            if ri >= right.len() || (li < left.len() && left[li].0 < right[ri].0) {
                let item = left[li];
                li += 1;
                (item.0, item.1, 0.0)
            } else if li >= left.len() || right[ri].0 < left[li].0 {
                let item = right[ri];
                ri += 1;
                (item.0, 0.0, item.1)
            } else {
                let left_item = left[li];
                let right_item = right[ri];
                li += 1;
                ri += 1;
                (left_item.0, left_item.1, right_item.1)
            };
        let value = outer_scale * (left_scale * left_value + right_scale * right_value);
        if value != 0.0 {
            sink.add_element(family, component, row, col, value);
            if mirror && row != col {
                sink.add_element(family, component, col, row, value);
            }
        }
    }
}

fn shell_hardness_cn_derivative_factor(
    view: &GxtbParameterView<'_>,
    shell: &ShellBasis,
    cn: f64,
    include_legacy_cn_scaling: bool,
) -> Result<f64> {
    if !charge_shell_active(shell) {
        return Ok(0.0);
    }
    if include_legacy_cn_scaling {
        // Analysis-only legacy probe: CN-scaled hardness table expansion.
        return view.shell_hardness_cn_derivative_for_atom(
            shell.atomic_number,
            shell.shell0,
            cn,
            shell.atom_index,
        );
    }
    let shell_hardness = required_shell_hardness(view, shell, cn, false)?;
    let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
    Ok(gxtb_effective_coulomb_eta_deriv_cn(
        shell_hardness,
        hubbard_cn_scale,
        cn,
    ))
}

/// Reconstruct the second-order (γ2) charge-stress inputs from the converged
/// geometry: per-shell effective-Coulomb hardness `η_s`, its CN derivative
/// `dη_s/dCN`, and the global `gexp`. Since the single-convention ownership work this is the SINGLE source of
/// the (η, gexp) resolution — `build_charge_gamma2` (the SCF value kernel) and
/// the analytic periodic charge-sector stress both call it, so the value and
/// strain kernels are bit-consistent by construction.
pub(crate) fn charge_second_order_hardness_inputs(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    include_hubbard_cn_scaling: bool,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let hardness = shells
        .iter()
        .map(|shell| {
            required_effective_coulomb_eta(
                view,
                shell,
                coordination[shell.atom_index],
                include_hubbard_cn_scaling,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let d_eta_dcn = shells
        .iter()
        .map(|shell| {
            shell_hardness_cn_derivative_factor(
                view,
                shell,
                coordination[shell.atom_index],
                include_hubbard_cn_scaling,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let gexp = match required_global_scalar_any(
        view,
        &[
            "charge_effective_gexp",
            "second_order_charge_gexp",
            "coulomb_charge_effective_gexp",
        ],
    ) {
        Ok(val) => val,
        Err(_) => GXTB_EFFECTIVE_CHARGE_GEXP,
    };
    required_positive_parameter("charge_effective_gexp", gexp)?;
    Ok((hardness, d_eta_dcn, gexp))
}

/// Real-space image cutoff for the periodic second-order γ short-range term
/// (exposed for the analytic charge stress assembly).
pub(crate) fn gxtb_periodic_gamma_sr_cutoff() -> f64 {
    GXTB_PERIODIC_GAMMA_SR_CUTOFF
}

/// Ewald tolerance for the periodic second-order kernel (exposed for the
/// analytic charge stress' long-range Ewald virial).
pub(crate) fn gxtb_periodic_ewald_tolerance() -> f64 {
    GXTB_PERIODIC_EWALD_TOLERANCE
}

/// Shell-resolved fourth-order coefficients: `gamma4_sh = pg_tb4_scale *
/// pg_tb4_kshell(l)`. The fourth-order energy contracts these with the
/// shell charges, `E4 = sum_sh gamma4_sh q_sh^4 / 24`.
pub(crate) fn build_charge_gamma4_shells(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
) -> Result<Vec<f64>> {
    shells
        .iter()
        .map(|shell| {
            if !charge_shell_active(shell) {
                return Ok(0.0);
            }
            view.fourth_order_shell_gamma(shell.angular_momentum)
        })
        .collect()
}

pub(crate) fn build_charge_first_order_mu(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    include_legacy_cn_scaling: bool,
) -> Result<Vec<f64>> {
    shells
        .iter()
        .map(|shell| {
            if include_legacy_cn_scaling {
                view.shell_ipea_legacy_cn(
                    shell.atomic_number,
                    shell.shell0,
                    coordination[shell.atom_index],
                )
            } else {
                view.shell_ipea(
                    shell.atomic_number,
                    shell.shell0,
                    coordination[shell.atom_index],
                )
            }
        })
        .collect()
}

pub(crate) fn build_charge_first_order_mu_derivatives(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    nat: usize,
    include_legacy_cn_scaling: bool,
) -> Result<Vec<Vec<f64>>> {
    let nshell = shells.len();
    let mut derivatives = vec![vec![0.0; nshell]; 3 * nat];
    for (shell_index, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let atom = shell.atom_index;
        let dmu_dcn = if include_legacy_cn_scaling {
            view.shell_ipea_legacy_cn_derivative(
                shell.atomic_number,
                shell.shell0,
                coordination[atom],
            )?
        } else {
            view.shell_ipea_cn_derivative(shell.atomic_number, shell.shell0, coordination[atom])?
        };
        if atom >= coordination_derivatives.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order IPEA CN derivative rows".to_string(),
                expected: format!("at least {} atom rows", atom + 1),
                actual: format!("{} atom rows", coordination_derivatives.len()),
            });
        }
        if coordination_derivatives[atom].len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order IPEA CN derivative row".to_string(),
                expected: format!("{nat} Cartesian atom rows"),
                actual: format!(
                    "{} Cartesian atom rows",
                    coordination_derivatives[atom].len()
                ),
            });
        }
        for moved_atom in 0..nat {
            for axis in 0..3 {
                derivatives[3 * moved_atom + axis][shell_index] =
                    dmu_dcn * coordination_derivatives[atom][moved_atom][axis];
            }
        }
    }
    Ok(derivatives)
}

/// Direct virial of the first-order onsite μ(CN) chain. The onsite energy
/// `E1 = Σ_s μ_s(CN) · switch(Q_a) · q_s` has a CN-dependent chemical potential
/// `μ_s = shell_ipea(CN)`, so at frozen charge `dE1/dε = Σ_s (∂E1/∂μ_s) dμ_s/dCN
/// dCN_a/dε`, with the μ-adjoint `∂E1/∂μ_s = switch(Q_a)·q_s` (the charge response
/// of `q_s`/`Q_a` is the separate Pulay channel). `dμ_s/dCN` is
/// `shell_ipea_cn_derivative` (or the legacy variant); inactive shells are
/// skipped exactly as `build_charge_first_order_mu_derivatives`. Caller supplies
/// `dCN/dε` (g-xTB erf CN) and forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_first_order_mu_cn_stress(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    shell_charges: &[f64],
    shell_atoms: &[usize],
    atom_charge: &[f64],
    coordination: &[f64],
    include_legacy_cn_scaling: bool,
    kdis: f64,
    kx: f64,
    ks: f64,
    cn_strain_derivatives: &[[[f64; 3]; 3]],
) -> Result<[[f64; 3]; 3]> {
    let mut virial = [[0.0; 3]; 3];
    for (s, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let atom = shell_atoms[s];
        let dmu_dcn = if include_legacy_cn_scaling {
            view.shell_ipea_legacy_cn_derivative(
                shell.atomic_number,
                shell.shell0,
                coordination[atom],
            )?
        } else {
            view.shell_ipea_cn_derivative(shell.atomic_number, shell.shell0, coordination[atom])?
        };
        let mu_adjoint =
            crate::formula::first_order_switch(atom_charge[atom], kdis, kx, ks) * shell_charges[s];
        let coeff = mu_adjoint * dmu_dcn;
        for a in 0..3 {
            for b in 0..3 {
                virial[a][b] += coeff * cn_strain_derivatives[atom][a][b];
            }
        }
    }
    Ok(virial)
}

pub(crate) fn build_charge_first_order_delta_reference(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
) -> Result<Vec<f64>> {
    shells
        .iter()
        .map(|shell| view.reference_shell_charge(shell.atomic_number, shell.shell0))
        .collect()
}

pub(crate) fn build_charge_gamma3_shell(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
) -> Result<Vec<f64>> {
    shells
        .iter()
        .map(|shell| {
            view.hubbard_deriv_for_atom(shell.atomic_number, shell.shell0, shell.atom_index)
        })
        .collect()
}

pub(crate) fn build_charge_tau3(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    include_hubbard_cn_scaling: bool,
    include_derivatives: bool,
) -> Result<(Matrix, Vec<Matrix>)> {
    // Materialized front (design §12 (response caching and streaming (iv))); see `build_charge_gamma2`.
    let mut sink = MaterializeSink::new();
    let tau = build_charge_tau3_into(
        view,
        molecule,
        shells,
        coordination,
        coordination_derivatives,
        include_hubbard_cn_scaling,
        include_derivatives,
        &mut sink,
    )?;
    Ok((tau, sink.take(DerivativeFamily::ChargeTau3)))
}

/// [`build_charge_tau3`] with `∂τ₃/∂R` delivered to `sink` element by element
/// (SHELL×SHELL, `DerivativeFamily::ChargeTau3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_charge_tau3_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    include_hubbard_cn_scaling: bool,
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    // V140 reference spec (xtb 6.7.1 g-xTB, get_taumat_0d -> harmonic_average): the two-body
    // third-order tau is built from the runtime effective shell hardness eta (= the second-order
    // Coulomb hardness, gamma2 diagonal) via the harmonic average h_ij = 2 eta_i eta_j/(eta_i+eta_j):
    //   same-atom (incl. diagonal): tau_ij = -TAU3_ONSITE_COEFF * h_ij^2
    //   offsite: u = R_ij/h_ij; tau_ij = TAU3_OFFSITE_PREF * u * exp(-x) * (1 - 0.5*x), x = TAU3_OFFSITE_DECAY*u
    // Reconstructs the reference-derived reference tau to 3.9e-13. gamma3 is NOT used here -- it enters the
    // energy/potential (third_order_twobody_energy_potential), not tau.
    // the single-convention ownership work: the kernel constants live in ONE place — `formula::thirdorder` — shared
    // with the Hessian/stress derivative kernels that differentiate this same tau.
    use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};

    let nshell = shells.len();
    let nat = molecule.len();
    let mut tau = Matrix::zeros(nshell, nshell);
    if include_derivatives {
        sink.reserve(DerivativeFamily::ChargeTau3, nshell, nshell, 3 * nat)?;
    }
    // eta = the SAME runtime effective-Coulomb shell hardness used by the gamma2 builder
    // (V140: G companion == gamma2; tau is built from this eta), NOT the generic shell hardness.
    let eta: Vec<f64> = shells
        .iter()
        .map(|shell| {
            required_effective_coulomb_eta(
                view,
                shell,
                coordination[shell.atom_index],
                include_hubbard_cn_scaling,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Periodic dispatch: the offsite tau kernel is explicitly exponential
    // (x = 1.3·r/h, h = shell-hardness harmonic mean ≲ 1) → plain real-space
    // image sum; the same-atom onsite value is the T=0 rule and offsite
    // self-images add on top. Geometry derivatives (PBC Phase 7): per-image
    // dτ/dr scatter (same-atom pairs have none — ±T self-images cancel
    // exactly) + the η(CN) chain through the ACCUMULATED dτ/dh over onsite
    // and every image.
    if let Some(cell) = molecule.cell() {
        let periodic_eta_derivatives = if include_derivatives {
            Some(precompute_shell_eta_derivatives(
                view,
                shells,
                coordination,
                coordination_derivatives,
                nat,
                include_hubbard_cn_scaling,
            )?)
        } else {
            None
        };
        let images = crate::periodic::lattice_translations_within(
            cell,
            GXTB_PERIODIC_GAMMA_SR_CUTOFF,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?;
        for i in 0..nshell {
            if !charge_shell_active(&shells[i]) {
                continue;
            }
            for j in i..nshell {
                if !charge_shell_active(&shells[j]) {
                    continue;
                }
                let sum = eta[i] + eta[j];
                if sum <= 1.0e-12 {
                    continue;
                }
                let h = 2.0 * eta[i] * eta[j] / sum;
                let same_atom = shells[i].atom_index == shells[j].atom_index;
                let mut value = 0.0;
                let mut dt_dh_total = 0.0;
                if same_atom {
                    value += -TAU3_ONSITE_COEFF * h * h;
                    dt_dh_total += -2.0 * TAU3_ONSITE_COEFF * h;
                }
                let base = [
                    shells[i].center[0] - shells[j].center[0],
                    shells[i].center[1] - shells[j].center[1],
                    shells[i].center[2] - shells[j].center[2],
                ];
                for image in &images {
                    if same_atom && image.is_home() {
                        continue;
                    }
                    let t = image.translation;
                    let dx = base[0] + t[0];
                    let dy = base[1] + t[1];
                    let dz = base[2] + t[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if !(1.0e-12..=GXTB_PERIODIC_GAMMA_SR_CUTOFF).contains(&r) {
                        continue;
                    }
                    let u = r / h;
                    let x = TAU3_OFFSITE_DECAY * u;
                    let exp_term = (-x).exp();
                    value += TAU3_OFFSITE_PREF * u * exp_term * (1.0 - 0.5 * x);
                    if periodic_eta_derivatives.is_some() {
                        // dτ/du = PREF·e^{−x}(1 − 2x + ½x²); du/dh = −u/h,
                        // du/dr = 1/h.
                        let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                        dt_dh_total += dt_du * (-u / h);
                        if !same_atom {
                            let dt_dr = dt_du / h;
                            for (axis, delta) in [dx, dy, dz].into_iter().enumerate() {
                                let unit = delta / r;
                                let ci = 3 * shells[i].atom_index + axis;
                                let cj = 3 * shells[j].atom_index + axis;
                                sink.add_element(
                                    DerivativeFamily::ChargeTau3,
                                    ci,
                                    i,
                                    j,
                                    dt_dr * unit,
                                );
                                sink.add_element(
                                    DerivativeFamily::ChargeTau3,
                                    cj,
                                    i,
                                    j,
                                    -(dt_dr * unit),
                                );
                                if i != j {
                                    sink.add_element(
                                        DerivativeFamily::ChargeTau3,
                                        ci,
                                        j,
                                        i,
                                        dt_dr * unit,
                                    );
                                    sink.add_element(
                                        DerivativeFamily::ChargeTau3,
                                        cj,
                                        j,
                                        i,
                                        -(dt_dr * unit),
                                    );
                                }
                            }
                        }
                    }
                }
                tau[(i, j)] = value;
                tau[(j, i)] = value;
                if let Some(eta_sparse) = periodic_eta_derivatives.as_deref() {
                    let dh_dei = 2.0 * eta[j] * eta[j] / (sum * sum);
                    let dh_dej = 2.0 * eta[i] * eta[i] / (sum * sum);
                    add_sparse_shell_pair_derivatives(
                        sink,
                        DerivativeFamily::ChargeTau3,
                        i,
                        j,
                        i != j,
                        &eta_sparse[i],
                        dt_dh_total * dh_dei,
                        &eta_sparse[j],
                        dt_dh_total * dh_dej,
                        1.0,
                    );
                }
            }
        }
        return Ok(tau);
    }
    let eta_derivatives = if include_derivatives {
        precompute_shell_eta_derivatives(
            view,
            shells,
            coordination,
            coordination_derivatives,
            nat,
            include_hubbard_cn_scaling,
        )?
    } else {
        Vec::new()
    };

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        for j in i..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let ei = eta[i];
            let ej = eta[j];
            let sum = ei + ej;
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * ei * ej / sum; // harmonic average of the shell hardnesses
            let dh_dei = 2.0 * ej * ej / (sum * sum);
            let dh_dej = 2.0 * ei * ei / (sum * sum);

            // value, d(tau)/d(h), d(tau)/d(R) for this shell pair.
            let (value, dt_dh, dt_dr) = if shells[i].atom_index == shells[j].atom_index {
                // same-atom (and i==j -> h = eta_i): no direct R dependence.
                (
                    -TAU3_ONSITE_COEFF * h * h,
                    -2.0 * TAU3_ONSITE_COEFF * h,
                    0.0,
                )
            } else {
                let r = shell_distance(&shells[i], &shells[j]);
                if r <= 1.0e-12 {
                    continue;
                }
                let u = r / h;
                let x = TAU3_OFFSITE_DECAY * u;
                let exp_term = (-x).exp();
                let value = TAU3_OFFSITE_PREF * u * exp_term * (1.0 - 0.5 * x);
                // d(tau)/du = PREF * exp(-x) * (1 - 2x + 0.5 x^2),  x = DECAY*u
                let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                (value, dt_du * (-u / h), dt_du / h) // du/dh = -u/h, du/dR = 1/h
            };
            tau[(i, j)] = value;
            if i != j {
                tau[(j, i)] = value;
            }

            if include_derivatives {
                // Direct geometric dependence (offsite only) through R_ij.
                if dt_dr != 0.0 {
                    let r = shell_distance(&shells[i], &shells[j]);
                    for axis in 0..3 {
                        let unit = (shells[i].center[axis] - shells[j].center[axis]) / r;
                        let ci = 3 * shells[i].atom_index + axis;
                        let cj = 3 * shells[j].atom_index + axis;
                        sink.add_element(DerivativeFamily::ChargeTau3, ci, i, j, dt_dr * unit);
                        sink.add_element(DerivativeFamily::ChargeTau3, cj, i, j, -(dt_dr * unit));
                        if i != j {
                            sink.add_element(DerivativeFamily::ChargeTau3, ci, j, i, dt_dr * unit);
                            sink.add_element(
                                DerivativeFamily::ChargeTau3,
                                cj,
                                j,
                                i,
                                -(dt_dr * unit),
                            );
                        }
                    }
                }
                // eta(CN) dependence through eta_i and eta_j (all moved atoms).
                add_sparse_shell_pair_derivatives(
                    sink,
                    DerivativeFamily::ChargeTau3,
                    i,
                    j,
                    true,
                    &eta_derivatives[i],
                    dh_dei,
                    &eta_derivatives[j],
                    dh_dej,
                    dt_dh,
                );
            }
        }
    }

    Ok(tau)
}

pub(crate) fn required_effective_coulomb_eta(
    view: &GxtbParameterView<'_>,
    shell: &ShellBasis,
    cn: f64,
    include_legacy_cn_probe: bool,
) -> Result<f64> {
    if !charge_shell_active(shell) {
        return Ok(0.0);
    }

    if include_legacy_cn_probe {
        // Analysis-only legacy path retained for the existing
        // plus_second_order_hubbard_cn_probe case. In the reference g-xTB model
        // `pa_tb2_hubbard_cn` enters the effective-Coulomb eta separately and
        // the screened-Coulomb transformation below is applied, not this
        // CN-scaled table expansion.
        return required_shell_hardness(view, shell, cn, true);
    }

    let shell_hardness = required_shell_hardness(view, shell, cn, false)?;
    let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
    let value = gxtb_effective_coulomb_eta(shell_hardness, hubbard_cn_scale, cn);
    if value.is_finite() && value > 1.0e-10 {
        Ok(value)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "effective Coulomb eta for Z={}, shell {} must be positive and finite, got {value}",
            shell.atomic_number, shell.shell0
        )))
    }
}

pub(crate) fn required_shell_hardness(
    view: &GxtbParameterView<'_>,
    shell: &ShellBasis,
    cn: f64,
    include_cn_scaling: bool,
) -> Result<f64> {
    let value = if include_cn_scaling {
        view.shell_hardness_for_atom(shell.atomic_number, shell.shell0, cn, shell.atom_index)?
    } else {
        view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?
            * view.shell_hubbard_for_atom(shell.atomic_number, shell.shell0, shell.atom_index)?
    };
    if value.is_finite() && value > 1.0e-10 {
        Ok(value)
    } else if !charge_shell_active(shell) && value.is_finite() {
        Ok(0.0)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "charge shell hardness for Z={}, shell {} must be positive and finite, got {value}",
            shell.atomic_number, shell.shell0
        )))
    }
}

pub(crate) fn charge_shell_active(shell: &ShellBasis) -> bool {
    shell.reference_occupation > 1.0e-12
}

/// The default softmin sharpness τ² (bohr²) for the Γ-point exchange image
/// smoothing; `GXTB_EXCHANGE_SOFTMIN_TAU_SQ` overrides. A tie-free pair
/// (second image at Δ(d²) ≥ 14 bohr²) keeps > 1 − 2e-11 of the weight on
/// its minimum image; exact k-fold ties split 1/k (THEORY.md §7).
pub(crate) fn exchange_softmin_tau_sq() -> f64 {
    crate::diagnostics::env_parse_or("GXTB_EXCHANGE_SOFTMIN_TAU_SQ", 0.5)
}

/// Softmin-smoothed pair kernel: the single C^∞ evaluator every Γ-point
/// exchange consumer (value, Cartesian force, strain — and, once the
/// periodic Hessian lands, second derivatives) differentiates.
///
/// Value: `γ̄ = Σ_T w_T γ(d_T)` over [`Lattice::softmin_images`].
/// Derivative identity (any scalar parameter x — a position component or a
/// strain component): since `∂w_T/∂x = (w_T/τ²)(⟨∂d²/∂x⟩_w − ∂d_T²/∂x)`,
///
/// `∂γ̄/∂x = Σ_T w_T [γ'(d_T) − 2 d_T (γ(d_T) − γ̄)/τ²] · ∂d_T/∂x`
///
/// so each retained image carries one EFFECTIVE radial factor and the
/// consumer contracts it with `∂d_T/∂x` exactly as the old single-image
/// code did (`u_T` for forces, `r_a r_b/d` for strain). At an exact tie
/// `γ(d_T) − γ̄ = 0`, recovering the tie-averaged subgradient force; for a
/// molecule (no cell) there is one image with `w = 1` and the weight term
/// vanishes IDENTICALLY, so the molecular arithmetic is bit-for-bit the
/// pre-softmin kernel.
pub(crate) struct SoftminPairKernel {
    pub value: f64,
    /// `(effective radial factor, image displacement, image distance)` per
    /// retained image; empty when derivatives were not requested (or every
    /// image sits below the coincident-atom guard).
    pub images: Vec<(f64, [f64; 3], f64)>,
}

/// The [`Scalar`](crate::jet::Scalar) surface of the periodic and strain Jet seeds softmin twin
/// below, which has a production consumer at `T = f64` since the design §11
/// Analytic NN parameter adjoints periodic legs landed (see the twin's own doc).
use crate::jet::{LhsOps, Scalar};

/// The VALUE path of [`softmin_pair_kernel`] over a generic
/// [`Scalar`](crate::jet::Scalar) — the periodic and strain Jet seeds twin required by the design notes
/// §1.3 "value-path twin" rule: the production routine returns the value
/// PLUS the hand-written effective radial factors, so it cannot be genericized
/// under its own name; the twin carries only `γ̄ = Σ_T w_T γ(d_T)` and is gated
/// against the production body itself, which is stricter than a frozen copy.
///
/// `cell` is the seeded lattice `(rows, reciprocal rows)`; `None` is the
/// molecular path. Every value-level decision inside
/// [`softmin_images`](crate::periodic::lattice::softmin_images) — the integer
/// wrap, `best = min d²`, the `1e-16` retention filter — is taken at the base
/// point and then held fixed, so the result is the exact derivative of the
/// smooth branch the base point sits in (design §1.4(f)).
///
/// **Promoted out of `#[cfg(test)]` (design §11 (analytic NN parameter adjoints) periodic legs).** It was
/// test-only while the periodic and strain Jet seeds had no production consumer; it has one now, at `T = f64`:
/// [`crate::nn::kernel_hubbard`]'s periodic `∂γ_MFX/∂w` and `∂κ/∂coeff` are the
/// SAME softmin blend applied to the production PARAMETER derivative of the
/// pair kernel (the weights depend on distances only, so the blend commutes
/// with `∂/∂parameter`), and [`softmin_pair_kernel`] cannot serve them: it
/// insists on a radial derivative closure this chain has no use for. Stage §7
/// Strain response still owns the Jet-valued (`T ≠ f64`) promotion.
pub(crate) fn softmin_pair_kernel_value<T: Scalar>(
    cell: Option<(&[[T; 3]; 3], &[[T; 3]; 3])>,
    home: [T; 3],
    tau_sq: f64,
    kernel: impl Fn(T) -> T,
) -> Result<T>
where
    f64: LhsOps<T>,
{
    let Some((vectors, reciprocal)) = cell else {
        // Molecular path: identical operations to the pre-softmin code.
        let r = (home[0] * home[0] + home[1] * home[1] + home[2] * home[2]).sqrt();
        return Ok(kernel(r));
    };
    let softmin = crate::periodic::lattice::softmin_images(vectors, reciprocal, home, tau_sq)?;
    let mut value = T::from_f64(0.0);
    for image in &softmin {
        value += image.weight * kernel(image.distance);
    }
    Ok(value)
}

pub(crate) fn softmin_pair_kernel(
    cell: Option<&crate::periodic::Lattice>,
    home: [f64; 3],
    tau_sq: f64,
    kernel: impl Fn(f64) -> f64,
    kernel_deriv_r: impl Fn(f64) -> f64,
    include_derivatives: bool,
) -> Result<SoftminPairKernel> {
    let Some(cell) = cell else {
        // Molecular path: identical operations to the pre-softmin code.
        let r = (home[0] * home[0] + home[1] * home[1] + home[2] * home[2]).sqrt();
        let value = kernel(r);
        let images = if include_derivatives && r > 1.0e-12 {
            vec![(kernel_deriv_r(r), home, r)]
        } else {
            Vec::new()
        };
        return Ok(SoftminPairKernel { value, images });
    };
    let softmin = cell.softmin_images(home, tau_sq)?;
    let mut value = 0.0;
    for image in &softmin {
        value += image.weight * kernel(image.distance);
    }
    let images = if include_derivatives {
        softmin
            .iter()
            .filter(|image| image.distance > 1.0e-12)
            .map(|image| {
                let gamma = kernel(image.distance);
                let effective = image.weight
                    * (kernel_deriv_r(image.distance)
                        - 2.0 * image.distance * (gamma - value) / tau_sq);
                (effective, image.displacement, image.distance)
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(SoftminPairKernel { value, images })
}

/// The softmin pair kernel's CARTESIAN SECOND DERIVATIVE `∂²γ̄/∂x_α∂x_β` with
/// respect to the pair displacement `x = R_i − R_j` (Eh/bohr², symmetric 3×3).
///
/// # Why this is not the radial `γ''ûû + γ'(I−ûû)/d` form
///
/// Under softmin `γ̄` is no longer a function of one scalar distance: the
/// weights themselves depend on position, so the second derivative picks up
/// weight-variation terms that a radial chain rule cannot express. Writing
/// `w_T = e^{−d_T²/τ²}/Z`, `û_T` for the unit displacement of image `T`, and
///
/// ```text
///   c_T = γ'(d_T) − (2 d_T/τ²)(γ(d_T) − γ̄)      (the value-level effective factor)
///   a_T = w_T c_T                                (so ∇γ̄ = Σ_T a_T û_T)
///   β_T = −2 d_T/τ²,   m = Σ_S w_S β_S û_S
/// ```
///
/// the weight derivative is `∇w_T = w_T(β_T û_T − m)` and
///
/// ```text
///   ∇a_T = w_T (β_T û_T − m) c_T
///        + w_T [ γ''(d_T) û_T − (2/τ²)(γ(d_T) − γ̄) û_T
///                − (2 d_T/τ²)(γ'(d_T) û_T − ∇γ̄) ]
///   ∇∇γ̄ = Σ_T [ (∇a_T) ⊗ û_T + a_T (I − û_T û_T)/d_T ]
/// ```
///
/// The first line is exactly what a radial treatment drops. In the molecular
/// limit (one image, `w = 1`) every weight term vanishes IDENTICALLY — `m =
/// β û`, so `β_T û_T − m = 0`, and `γ_T − γ̄ = 0` kills the rest — leaving
/// `γ''ûû + γ'(I − ûû)/d`, bit-for-bit the pre-softmin form.
///
/// Sign convention: `x = R_i − R_j`, so the `(i,i)` and `(j,j)` blocks are
/// `+∂²γ̄/∂x²` and the `(i,j)`/`(j,i)` blocks are `−∂²γ̄/∂x²`.
pub(crate) fn softmin_pair_kernel_second_derivative(
    cell: Option<&crate::periodic::Lattice>,
    home: [f64; 3],
    tau_sq: f64,
    kernel: impl Fn(f64) -> f64,
    kernel_deriv_r: impl Fn(f64) -> f64,
    kernel_deriv2_r: impl Fn(f64) -> f64,
) -> Result<[[f64; 3]; 3]> {
    struct Image {
        weight: f64,
        distance: f64,
        unit: [f64; 3],
    }

    let retained: Vec<Image> = match cell {
        None => {
            let distance = (home[0] * home[0] + home[1] * home[1] + home[2] * home[2]).sqrt();
            if distance <= 1.0e-12 {
                return Ok([[0.0; 3]; 3]);
            }
            vec![Image {
                weight: 1.0,
                distance,
                unit: [home[0] / distance, home[1] / distance, home[2] / distance],
            }]
        }
        Some(cell) => cell
            .softmin_images(home, tau_sq)?
            .into_iter()
            .filter(|image| image.distance > 1.0e-12)
            .map(|image| Image {
                weight: image.weight,
                distance: image.distance,
                unit: [
                    image.displacement[0] / image.distance,
                    image.displacement[1] / image.distance,
                    image.displacement[2] / image.distance,
                ],
            })
            .collect(),
    };
    if retained.is_empty() {
        return Ok([[0.0; 3]; 3]);
    }

    // Value and gradient first — both feed the second-derivative terms.
    let value: f64 = retained
        .iter()
        .map(|image| image.weight * kernel(image.distance))
        .sum();
    let mut gradient = [0.0f64; 3];
    let mut m = [0.0f64; 3];
    let mut effective = Vec::with_capacity(retained.len());
    for image in &retained {
        let gamma = kernel(image.distance);
        let c = kernel_deriv_r(image.distance) - 2.0 * image.distance * (gamma - value) / tau_sq;
        let a = image.weight * c;
        effective.push((gamma, c, a));
        let beta = -2.0 * image.distance / tau_sq;
        for axis in 0..3 {
            gradient[axis] += a * image.unit[axis];
            m[axis] += image.weight * beta * image.unit[axis];
        }
    }

    let mut hessian = [[0.0f64; 3]; 3];
    for (image, &(gamma, c, a)) in retained.iter().zip(effective.iter()) {
        let beta = -2.0 * image.distance / tau_sq;
        // ∇a_T (see the doc block).
        let mut grad_a = [0.0f64; 3];
        let radial = kernel_deriv2_r(image.distance)
            - 2.0 * (gamma - value) / tau_sq
            - 2.0 * image.distance * kernel_deriv_r(image.distance) / tau_sq;
        for axis in 0..3 {
            grad_a[axis] = image.weight
                * ((beta * image.unit[axis] - m[axis]) * c
                    + radial * image.unit[axis]
                    + 2.0 * image.distance * gradient[axis] / tau_sq);
        }
        for alpha in 0..3 {
            for beta_axis in 0..3 {
                let projector = if alpha == beta_axis { 1.0 } else { 0.0 }
                    - image.unit[alpha] * image.unit[beta_axis];
                hessian[alpha][beta_axis] +=
                    grad_a[alpha] * image.unit[beta_axis] + a * projector / image.distance;
            }
        }
    }
    // Symmetrize: the expression above is exact but accumulates the two mixed
    // orders through different arithmetic, so a bare-eyed asymmetry here would
    // be a derivation error rather than round-off. The FD gate checks the
    // asymmetry BEFORE this line.
    let mut symmetric = [[0.0f64; 3]; 3];
    for alpha in 0..3 {
        for beta_axis in 0..3 {
            symmetric[alpha][beta_axis] =
                0.5 * (hessian[alpha][beta_axis] + hessian[beta_axis][alpha]);
        }
    }
    Ok(symmetric)
}

pub(crate) fn build_mfx_gamma(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
    coordination: &[f64],
    include_derivatives: bool,
) -> Result<(Matrix, Vec<Matrix>)> {
    // Materialized front (design §12 (response caching and streaming (iv))): the SHELL-level family the
    // sink collects is AO-expanded here, exactly as the former in-builder
    // tables were, so the state's `mfx_gamma_derivatives` are unchanged.
    let mut sink = MaterializeSink::new();
    let ao_gamma = build_mfx_gamma_into(
        view,
        molecule,
        shells,
        ao_shell,
        coordination,
        include_derivatives,
        &mut sink,
    )?;
    let ao_derivatives = sink
        .take(DerivativeFamily::MfxGamma)
        .iter()
        .map(|derivative| expand_shell_matrix_to_ao(derivative, ao_shell))
        .collect();
    Ok((ao_gamma, ao_derivatives))
}

/// [`build_mfx_gamma`] with `∂γ_MFX/∂R` delivered to `sink` in SHELL space
/// (`DerivativeFamily::MfxGamma`), never AO-expanded. Returns the
/// AO-expanded VALUE kernel the SCF consumes.
pub(crate) fn build_mfx_gamma_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
    _coordination: &[f64],
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    // Periodic (Γ-point BvK) exchange convention (periodic/THEORY.md §7):
    // γ_MFX has a FULL 1/r Coulomb tail (Mulliken-approximated (κκ|λλ)), so
    // it is NOT image-foldable — the exchange energy converges only through
    // the exponential decay of the density matrix. At Γ the pair kernel is
    // the SOFTMIN-smoothed image blend γ̄ = Σ_T w_T γ(d_T) (v0.4.0; C^∞ in
    // positions and strain — the sharp minimum image was only piecewise
    // smooth at high-symmetry ties and not twice differentiable). The
    // k-point phase supersedes this with real-space P(T) blocks.
    let tau_sq = exchange_softmin_tau_sq();
    let nshell = shells.len();
    let nat = molecule.len();
    let mut shell_gamma = Matrix::zeros(nshell, nshell);
    if include_derivatives {
        sink.reserve(DerivativeFamily::MfxGamma, nshell, nshell, 3 * nat)?;
    }
    // Per-shell exchange hardness `U = ps_fock_shell_hubbard * pa_hubbard_parameter`.
    // DIAG test: scale U_MFX everywhere (diagonal + off-site) to test whether the
    // extracted c_diag (1.383) is really a GLOBAL U scaling, not a diagonal-only one.
    let u_scale: f64 = crate::diagnostics::env_parse_or("DIAG_MFX_U_SCALE", 1.0);
    let hardness: Vec<_> = shells
        .iter()
        .map(|shell| {
            let mut val = view.shell_hardness_exchange_for_atom(
                shell.atomic_number,
                shell.shell0,
                shell.atom_index,
            )?;
            if val <= 1.0e-10 {
                val = view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
            }
            let mut s = u_scale;
            if shell.atomic_number == 92
                && shell.angular_momentum == 3
                && let Some(f) = crate::diagnostics::env_value("DIAG_MFX_UF_HARDNESS")
                    .and_then(|v| v.parse::<f64>().ok())
            {
                s *= f;
            }
            required_positive_parameter("ps_fock_shell_hubbard/pa_hubbard_parameter", val * s)
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-shell offdiagonal-l scale `F = pg_fock_offdiag_l(l)`.
    let offdiag: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "pg_fock_offdiag_l",
                view.offdiagonal_exchange_scaling(shell.angular_momentum)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-shell averaging exponent `xi = ps_fock_avg_exp` (1 = geometric, 2 = harmonic).
    let avg_exp: Vec<_> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "ps_fock_avg_exp",
                view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let exchange = view.exchange_globals()?;
    let alpha = exchange.alpha;
    let omega = exchange.omega;
    // calibrated Reference mapping (see fock::mfx_offsite_gamma): the diagonal scale is
    // exchange_mfx_scalar_1, the denominator exponent is `a = mfx_scalar_2 + literal_4 * r0`.
    let c_diag = exchange.mfx_scalar_1;
    let k0 = exchange.mfx_scalar_2;
    let k1 = exchange.literal_4;

    for i in 0..nshell {
        // Diagonal shell self-interaction: alpha * exchange_mfx_scalar_1 * U_i.
        shell_gamma[(i, i)] = alpha * c_diag * hardness[i];
        for j in (i + 1)..nshell {
            // Pair averaging exponent: harmonic whenever a polarization shell joins.
            let xi = avg_exp[i].max(avg_exp[j]);
            let w = mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
            let same_atom = shells[i].atom_index == shells[j].atom_index;
            let value = if same_atom {
                // SI Eq 152 sums gamma over ALL kappa,lambda pairs, and Eq 154 shows the
                // Mulliken approx INCLUDES the onsite cross-l Coulomb-type kernel (ll|l'l')
                // (= alpha*favg, the r->0 limit of Eq 149) while NEGLECTING the (ll'|ll')
                // EXCHANGE, which the OFX (Sec 1.16, Eq 155) reintroduces separately. So the
                // onsite (same-atom, different-shell) MFX gamma is alpha*favg, NOT zero.
                // DIAG_MFX_ZERO_ONSITE zeroes it for A/B testing.
                if crate::diagnostics::flag("DIAG_MFX_ZERO_ONSITE") {
                    0.0
                } else {
                    alpha * w
                }
            } else {
                let home = [
                    shells[i].center[0] - shells[j].center[0],
                    shells[i].center[1] - shells[j].center[1],
                    shells[i].center[2] - shells[j].center[2],
                ];
                // Reference distance is the scaled vdW pair radius; pa_fock_crad
                // belongs to the separate BOCORR path, not this kernel.
                let r0 = required_positive_parameter(
                    "hubbard_exp_r0 / scaled VDW pair radius",
                    view.mfx_hubbard_exp_reference_distance(
                        shells[i].atomic_number,
                        shells[j].atomic_number,
                    )?,
                )?;
                // Softmin image smoothing (THEORY.md §7): C^∞ in positions
                // and strain; molecules reduce bit-exactly to the plain
                // kernel, exact ties to the former tie-averaged subgradient.
                let pair = softmin_pair_kernel(
                    molecule.cell(),
                    home,
                    tau_sq,
                    |r| mfx_offsite_gamma(r, w, r0, alpha, omega, k0, k1),
                    |r| mfx_offsite_gamma_deriv_r(r, w, r0, alpha, omega, k0, k1),
                    include_derivatives,
                )?;
                for &(effective, displacement, r) in &pair.images {
                    let unit = [
                        displacement[0] / r,
                        displacement[1] / r,
                        displacement[2] / r,
                    ];
                    for (axis, &unit_axis) in unit.iter().enumerate() {
                        let ci = 3 * shells[i].atom_index + axis;
                        let cj = 3 * shells[j].atom_index + axis;
                        sink.add_element(
                            DerivativeFamily::MfxGamma,
                            ci,
                            i,
                            j,
                            effective * unit_axis,
                        );
                        sink.add_element(
                            DerivativeFamily::MfxGamma,
                            ci,
                            j,
                            i,
                            effective * unit_axis,
                        );
                        sink.add_element(
                            DerivativeFamily::MfxGamma,
                            cj,
                            i,
                            j,
                            -(effective * unit_axis),
                        );
                        sink.add_element(
                            DerivativeFamily::MfxGamma,
                            cj,
                            j,
                            i,
                            -(effective * unit_axis),
                        );
                    }
                }
                pair.value
            };
            shell_gamma[(i, j)] = value;
            shell_gamma[(j, i)] = value;
        }
    }

    if crate::diagnostics::flag("DIAG_DUMP_MFXGAMMA") {
        let ns = shell_gamma.nrows();
        let mut s = String::new();
        for j in 0..ns {
            for i in 0..ns {
                s.push_str(&format!(
                    "GRUST {} {:.12}\n",
                    i + ns * j,
                    shell_gamma[(i, j)]
                ));
            }
        }
        let _ = std::fs::write("debug_dumps/rust_mfxgamma.txt", s);
    }
    Ok(expand_shell_matrix_to_ao(&shell_gamma, ao_shell))
}

/// STRAIN derivatives `∂γ̄_MFX/∂ε_αβ` (9 AO-expanded matrices, index `3α+β`)
/// of the softmin-smoothed periodic MFX exchange kernel — the strain sibling
/// of [`build_mfx_gamma`]'s geometry derivatives, differentiating the SAME
/// softmin expression through [`softmin_pair_kernel`]. Only DIFFERENT-atom
/// pairs carry a distance; the same-atom (`α·w`) and diagonal (`α·c_diag·U`)
/// entries are distance-free ⇒ zero strain. Feeds
/// `mfx_energy_fock_gradient`'s gamma channel
/// (`gradient_components[3α+β] = γ_adjoint ⊙ ∂γ̄/∂ε_αβ`).
pub(crate) fn periodic_mfx_gamma_strain_derivatives(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Vec<Matrix>> {
    let nshell = shells.len();
    let hardness: Vec<f64> = shells
        .iter()
        .map(|shell| {
            let mut val = view.shell_hardness_exchange_for_atom(
                shell.atomic_number,
                shell.shell0,
                shell.atom_index,
            )?;
            if val <= 1.0e-10 {
                val = view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
            }
            required_positive_parameter("ps_fock_shell_hubbard/pa_hubbard_parameter", val)
        })
        .collect::<Result<Vec<_>>>()?;
    let offdiag: Vec<f64> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "pg_fock_offdiag_l",
                view.offdiagonal_exchange_scaling(shell.angular_momentum)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let avg_exp: Vec<f64> = shells
        .iter()
        .map(|shell| {
            required_positive_parameter(
                "ps_fock_avg_exp",
                view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let exchange = view.exchange_globals()?;
    let alpha = exchange.alpha;
    let omega = exchange.omega;
    let k0 = exchange.mfx_scalar_2;
    let k1 = exchange.literal_4;
    let tau_sq = exchange_softmin_tau_sq();

    let mut shell_derivatives = vec![Matrix::zeros(nshell, nshell); 9];
    for i in 0..nshell {
        for j in (i + 1)..nshell {
            if shells[i].atom_index == shells[j].atom_index {
                continue; // same-atom: α·w, distance-free ⇒ zero strain
            }
            let xi = avg_exp[i].max(avg_exp[j]);
            let w = mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
            let home = [
                shells[i].center[0] - shells[j].center[0],
                shells[i].center[1] - shells[j].center[1],
                shells[i].center[2] - shells[j].center[2],
            ];
            let r0 = required_positive_parameter(
                "hubbard_exp_r0 / scaled VDW pair radius",
                view.mfx_hubbard_exp_reference_distance(
                    shells[i].atomic_number,
                    shells[j].atomic_number,
                )?,
            )?;
            // The SAME softmin evaluator as the value/force builder: each
            // retained image contributes effective · r_a r_b / d to the
            // strain (∂d_T/∂ε_ab = r_a r_b / d under affine strain of both
            // Δr and T), so value/force/strain differentiate one expression.
            let pair = softmin_pair_kernel(
                molecule.cell(),
                home,
                tau_sq,
                |r| mfx_offsite_gamma(r, w, r0, alpha, omega, k0, k1),
                |r| mfx_offsite_gamma_deriv_r(r, w, r0, alpha, omega, k0, k1),
                true,
            )?;
            for &(effective, displacement, r) in &pair.images {
                for a in 0..3 {
                    for b in 0..3 {
                        let val = effective * displacement[a] * displacement[b] / r;
                        shell_derivatives[3 * a + b][(i, j)] += val;
                        shell_derivatives[3 * a + b][(j, i)] += val;
                    }
                }
            }
        }
    }
    Ok(shell_derivatives
        .iter()
        .map(|d| expand_shell_matrix_to_ao(d, ao_shell))
        .collect())
}

pub(crate) fn build_bocorr_kernel(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
    include_derivatives: bool,
) -> Result<(Matrix, Vec<Matrix>)> {
    // Materialized front (design §12 (response caching and streaming (iv))): the ATOM-level family the sink
    // collects is AO-expanded here, as the former in-builder tables were.
    let mut sink = MaterializeSink::new();
    let ao_kernel = build_bocorr_kernel_into(
        view,
        molecule,
        shells,
        ao_shell,
        include_derivatives,
        &mut sink,
    )?;
    let ao_derivatives = sink
        .take(DerivativeFamily::MfxBocorr)
        .iter()
        .map(|derivative| expand_atom_matrix_to_ao(derivative, shells, ao_shell))
        .collect();
    Ok((ao_kernel, ao_derivatives))
}

/// [`build_bocorr_kernel`] with `∂κ/∂R` delivered to `sink` in ATOM space
/// (`DerivativeFamily::MfxBocorr`). Returns the AO-expanded VALUE kernel.
pub(crate) fn build_bocorr_kernel_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    // Periodic: softmin-smoothed image distances (the Γ-point BvK exchange
    // convention, like build_mfx_gamma — the kernel multiplies density-matrix
    // quantities); C^∞ in positions and strain (THEORY.md §7).
    let tau_sq = exchange_softmin_tau_sq();
    let nat = molecule.len();
    let mut atom_kernel = Matrix::zeros(nat, nat);
    if include_derivatives {
        sink.reserve(DerivativeFamily::MfxBocorr, nat, nat, 3 * nat)?;
    }
    let exchange = view.exchange_globals()?;
    let damping_scale = required_positive_parameter(
        "exchange_literal_5 / BOCORR damping scale",
        exchange.literal_5,
    )?;

    for i in 0..nat {
        let zi = molecule.atoms()[i].atomic_number;
        let radius_i = required_positive_parameter("pa_fock_crad", view.fock_crad(zi)?)?;
        let scale_i =
            required_finite_parameter("pa_fock_cscale", view.fock_cscale_for_atom(zi, i)?)?;
        for j in (i + 1)..nat {
            let zj = molecule.atoms()[j].atomic_number;
            let radius_j = required_positive_parameter("pa_fock_crad", view.fock_crad(zj)?)?;
            let scale_j =
                required_finite_parameter("pa_fock_cscale", view.fock_cscale_for_atom(zj, j)?)?;
            let r0 = gbocorr_pair_radius(radius_i, radius_j);
            let reference_distance = required_positive_parameter(
                "vdW pair radius / BOCORR reference distance",
                view.fock_vdw_pair_reference_distance(zi, zj)?,
            )?;
            // Reference get_gbocorr_0d wiring:
            // +0x3f0 arithmetic pa_fock_cscale pair, +0x458 geometric pa_fock_crad
            // center, +0x450 exchange_literal_5 damping scale, +0x330 VDW pair
            // distance denominator in bohr.
            let coeff = gbocorr_pair_prefactor(scale_i, scale_j, 1.0);
            // Softmin image smoothing (THEORY.md §7; see the MFX-gamma site).
            let pair = softmin_pair_kernel(
                molecule.cell(),
                molecule.displacement(i, j),
                tau_sq,
                |r| gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale),
                |r| gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale),
                include_derivatives,
            )?;
            atom_kernel[(i, j)] = pair.value;
            atom_kernel[(j, i)] = pair.value;
            for &(effective, displacement, r) in &pair.images {
                let unit = [
                    displacement[0] / r,
                    displacement[1] / r,
                    displacement[2] / r,
                ];
                for (axis, &unit_axis) in unit.iter().enumerate() {
                    let ci = 3 * i + axis;
                    let cj = 3 * j + axis;
                    sink.add_element(DerivativeFamily::MfxBocorr, ci, i, j, effective * unit_axis);
                    sink.add_element(DerivativeFamily::MfxBocorr, ci, j, i, effective * unit_axis);
                    sink.add_element(
                        DerivativeFamily::MfxBocorr,
                        cj,
                        i,
                        j,
                        -(effective * unit_axis),
                    );
                    sink.add_element(
                        DerivativeFamily::MfxBocorr,
                        cj,
                        j,
                        i,
                        -(effective * unit_axis),
                    );
                }
            }
        }
    }

    Ok(expand_atom_matrix_to_ao(&atom_kernel, shells, ao_shell))
}

/// STRAIN derivatives `∂κ̄_BOCORR/∂ε_αβ` (9 AO-expanded matrices, index
/// `3α+β`) of the softmin-smoothed bond-order-correction exchange kernel —
/// the strain sibling of [`build_bocorr_kernel`]'s geometry derivatives,
/// differentiating the SAME softmin expression through
/// [`softmin_pair_kernel`]. Feeds `bocorr_energy_gradient`'s kernel channel.
pub(crate) fn periodic_bocorr_kernel_strain_derivatives(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Vec<Matrix>> {
    let nat = molecule.len();
    let exchange = view.exchange_globals()?;
    let damping_scale = required_positive_parameter(
        "exchange_literal_5 / BOCORR damping scale",
        exchange.literal_5,
    )?;
    let tau_sq = exchange_softmin_tau_sq();
    let mut atom_derivatives = vec![Matrix::zeros(nat, nat); 9];
    for i in 0..nat {
        let zi = molecule.atoms()[i].atomic_number;
        let radius_i = required_positive_parameter("pa_fock_crad", view.fock_crad(zi)?)?;
        let scale_i =
            required_finite_parameter("pa_fock_cscale", view.fock_cscale_for_atom(zi, i)?)?;
        for j in (i + 1)..nat {
            let zj = molecule.atoms()[j].atomic_number;
            let radius_j = required_positive_parameter("pa_fock_crad", view.fock_crad(zj)?)?;
            let scale_j =
                required_finite_parameter("pa_fock_cscale", view.fock_cscale_for_atom(zj, j)?)?;
            let r0 = gbocorr_pair_radius(radius_i, radius_j);
            let reference_distance = required_positive_parameter(
                "vdW pair radius / BOCORR reference distance",
                view.fock_vdw_pair_reference_distance(zi, zj)?,
            )?;
            let coeff = gbocorr_pair_prefactor(scale_i, scale_j, 1.0);
            // Same softmin evaluator as the value/force builder (see the MFX
            // strain sibling): Σ_T effective · r_a r_b / d.
            let pair = softmin_pair_kernel(
                molecule.cell(),
                molecule.displacement(i, j),
                tau_sq,
                |r| gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale),
                |r| gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale),
                true,
            )?;
            for &(effective, displacement, r) in &pair.images {
                for a in 0..3 {
                    for b in 0..3 {
                        let val = effective * displacement[a] * displacement[b] / r;
                        atom_derivatives[3 * a + b][(i, j)] += val;
                        atom_derivatives[3 * a + b][(j, i)] += val;
                    }
                }
            }
        }
    }
    Ok(atom_derivatives
        .iter()
        .map(|d| expand_atom_matrix_to_ao(d, shells, ao_shell))
        .collect())
}

pub(crate) fn expand_atom_matrix_to_ao(
    atom_matrix: &Matrix,
    shells: &[ShellBasis],
    ao_shell: &[usize],
) -> Matrix {
    let nao = ao_shell.len();
    let mut out = Matrix::zeros(nao, nao);
    for i in 0..nao {
        let atom_i = shells[ao_shell[i]].atom_index;
        for j in 0..nao {
            let atom_j = shells[ao_shell[j]].atom_index;
            out[(i, j)] = atom_matrix[(atom_i, atom_j)];
        }
    }
    out
}

pub(crate) fn expand_shell_matrix_to_ao(shell_matrix: &Matrix, ao_shell: &[usize]) -> Matrix {
    let nao = ao_shell.len();
    let mut out = Matrix::zeros(nao, nao);
    for i in 0..nao {
        for j in 0..nao {
            out[(i, j)] = shell_matrix[(ao_shell[i], ao_shell[j])];
        }
    }
    out
}

pub(crate) fn build_ao_angular_momenta(shells: &[ShellBasis]) -> Vec<usize> {
    let mut angular = Vec::new();
    for shell in shells {
        angular.extend(std::iter::repeat_n(shell.angular_momentum, shell.ao_count));
    }
    angular
}

/// Shell-charge response from the reference implementation get_gons relation
/// `lambda_ab = lambda0_ab * (1 - 0.5 * (q_a*kq_a + q_b*kq_b))`.
///
/// The input adjoint is `dE/dlambda_ab` for the ordered shell-pair lambda matrix.
/// The returned vector is `dE/dq_t` in the g-xTB charge convention.
pub fn dynamic_ofx_lambda_response_potential(
    lambda_adjoint: &Matrix,
    base_lambda: &Matrix,
    kq: &[f64],
) -> Vec<f64> {
    let nsh = kq.len();
    let mut potential = vec![0.0; nsh];
    for a in 0..nsh {
        for b in 0..nsh {
            let adj = lambda_adjoint[(a, b)];
            if adj == 0.0 {
                continue;
            }
            let base = base_lambda[(a, b)];
            if base == 0.0 {
                continue;
            }
            let pref = -0.5 * adj * base;
            potential[a] += pref * kq[a];
            potential[b] += pref * kq[b];
        }
    }
    potential
}

/// Empirical scale of the onsite-exchange level-shift potential (a / alpha).
/// `a ≈ 0.0382 ≈ alpha/4`; calibrated on H2O/HF against the reference program.
pub const ONSITE_VSH_K: f64 = 0.2546;
// Fine calibration from the converged reference water VSHC fixture:
// O_s = 0.03031127, O_p = 0.02614904 at the reference implementation density.
pub(crate) const ONSITE_VSH_CROSS_SCALE: f64 = 1.000039104577697;
pub(crate) const ONSITE_VSH_P_SELF_SCALE: f64 = 1.009452988611565;

/// Onsite-exchange LEVEL-SHIFT shell potential (the dominant reference onsite term).
///   vsh_l = ONSITE_VSH_K * Σ_l' c_ll' * (alpha*onecx_ll') * pop_l'
/// with c_{l≠l'}=1, c_ll=2*l_ang; pop_l' = Mulliken shell pop = Σ_{μ∈l'}(S·P)_μμ;
/// `base_lambda` holds alpha*onecx for onsite shell pairs. Returns (vsh per shell,
/// energy = -1/2 Σ_l vsh_l*pop_l). Applied as K = -1/2(S·vsh_AO+vsh_AO·S).
pub fn onsite_vsh_shell_potential(
    overlap: &Matrix,
    density: &Matrix,
    ao_shell: &[usize],
    shell_atoms: &[usize],
    shell_angular: &[usize],
    base_lambda: &Matrix,
) -> Result<(Vec<f64>, f64)> {
    let nsh = shell_atoms.len();
    let n_ao = overlap.nrows();
    let sp = overlap.mul(density)?;
    let mut pop = vec![0.0; nsh];
    for mu in 0..n_ao {
        pop[ao_shell[mu]] += sp[(mu, mu)];
    }
    let dump_components = crate::diagnostics::flag("DIAG_DUMP_ONSITE_VSH");
    if dump_components {
        for (sh, value) in pop.iter().enumerate() {
            eprintln!("ONSITE_VSH_POP {sh} {:.12}", value);
        }
    }
    let mut first_ao = vec![usize::MAX; nsh];
    for mu in 0..n_ao {
        let sh = ao_shell[mu];
        if first_ao[sh] == usize::MAX {
            first_ao[sh] = mu;
        }
    }
    let mut vsh = vec![0.0; nsh];
    let cross_scale =
        crate::diagnostics::env_parse_or("DIAG_OFX_VSH_CROSS_SCALE", ONSITE_VSH_CROSS_SCALE);
    let p_self_scale =
        crate::diagnostics::env_parse_or("DIAG_OFX_VSH_P_SELF_SCALE", ONSITE_VSH_P_SELF_SCALE);
    for sh in 0..nsh {
        let l_ang = shell_angular[sh] as f64;
        let max_target_l = crate::diagnostics::env_value("DIAG_OFX_VSH_MAX_TARGET_L")
            .and_then(|s| s.parse::<usize>().ok());
        if max_target_l.is_some_and(|max_l| shell_angular[sh] > max_l) {
            continue;
        }
        let mu = first_ao[sh];
        for shp in 0..nsh {
            if shell_atoms[shp] != shell_atoms[sh] {
                continue;
            }
            let coupling = base_lambda[(mu, first_ao[shp])];
            // Diagonal self-term factor. This vsh is a TUNED level-shift approximation
            // of SI Eq 155 term2 (constant ONSITE_VSH_K absorbs the calibration), NOT a
            // literal implementation: the SI degeneracy factor is 2l/(2l+1), but using
            // that here de-polarizes water (O charge -0.637 -> -0.621, away from reference
            // -0.6553; onsite_vsh -0.090 -> -0.065). c = 2*l_ang is the calibrated value.
            // DIAG_OFX_VSH_SI selects the SI factor for study only.
            let c = if sh == shp {
                if crate::diagnostics::flag("DIAG_OFX_VSH_SI") {
                    2.0 * l_ang / (2.0 * l_ang + 1.0)
                } else if shell_angular[sh] == 1 {
                    2.0 * l_ang * p_self_scale
                } else {
                    2.0 * l_ang
                }
            } else {
                cross_scale
            };
            let contribution = ONSITE_VSH_K * c * coupling * pop[shp];
            if dump_components {
                eprintln!(
                    "ONSITE_VSH_COMPONENT target={sh} source={shp} c={:.12} coupling={:.12} pop={:.12} contribution={:.12}",
                    c, coupling, pop[shp], contribution
                );
            }
            vsh[sh] += contribution;
        }
    }
    let energy = -0.5 * vsh.iter().zip(pop.iter()).map(|(v, p)| v * p).sum::<f64>();
    Ok((vsh, energy))
}

/// Base OFX coupling `lambda0_ij = alpha * onecx(l_i, l_j)` (onsite shell pairs).
///
/// The OFX coupling is
///
/// ```text
/// lambda_ij = alpha * onecx_ij * (1 - 1/2 (q_i * kq_i + q_j * kq_j))
/// ```
///
/// where `q_i` is the shell charge, `kq_i = pg_fock_kq(l_i)`, `onecx_ij` is the
/// one-center exchange integral, and `alpha = exchange_alpha`. This function
/// returns the charge-independent base `alpha * onecx_ij`; the charge factor is
/// applied per SCF cycle in the potential evaluation (`build_dynamic_ofx_lambda`).
pub(crate) fn build_ofx_lambda(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Matrix> {
    let alpha = view.exchange_globals()?.alpha;
    let nao = ao_shell.len();
    let mut lambda = Matrix::zeros(nao, nao);
    for mu in 0..nao {
        let shell_mu = ao_shell[mu];
        for nu in 0..nao {
            let shell_nu = ao_shell[nu];
            if shells[shell_mu].atom_index != shells[shell_nu].atom_index {
                continue;
            }
            let integral = view.one_center_exchange_integral(
                shells[shell_mu].atomic_number,
                shells[shell_mu].angular_momentum,
                shells[shell_nu].angular_momentum,
            )?;
            lambda[(mu, nu)] = alpha * integral;
        }
    }
    Ok(lambda)
}

/// Per-AO exchange charge-coupling scale `kq = pg_fock_kq(l)`.
pub(crate) fn build_ofx_kq(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Vec<f64>> {
    ao_shell
        .iter()
        .map(|&shell| view.charge_exchange_fraction_scaling(shells[shell].angular_momentum))
        .collect()
}

/// Apply the per-cycle shell-charge factor to the OFX base coupling:
/// `lambda_ij = lambda0_ij * (1 - 1/2 (q_i kq_i + q_j kq_j))`.
pub(crate) fn build_dynamic_ofx_lambda(
    base: &Matrix,
    kq: &[f64],
    ao_shell: &[usize],
    shell_charges: &[f64],
) -> Matrix {
    let nao = base.nrows();
    let mut lambda = Matrix::zeros(nao, nao);
    for i in 0..nao {
        let qi = shell_charges[ao_shell[i]];
        for j in 0..nao {
            let qj = shell_charges[ao_shell[j]];
            let factor = 1.0 - 0.5 * (qi * kq[i] + qj * kq[j]);
            lambda[(i, j)] = base[(i, j)] * factor;
        }
    }
    lambda
}

pub(crate) fn build_spin_coupling(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
) -> Result<Vec<f64>> {
    view.validate_spin_tables()?;
    let nshell = shells.len();
    let mut coupling = vec![0.0; nshell * nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if shells[i].atom_index != shells[j].atom_index {
                continue;
            }
            coupling[i * nshell + j] = view.spin_coupling_value_for_atom(
                shells[i].atomic_number,
                shells[i].angular_momentum,
                shells[j].angular_momentum,
                shells[i].atom_index,
            )?;
        }
    }
    Ok(coupling)
}

pub(crate) fn build_open_shell_spin_moments(
    molecule: &Molecule,
    shells: &[ShellBasis],
) -> Vec<f64> {
    let mut moments = vec![0.0; shells.len()];
    let mut remaining = f64::from(molecule.spin_multiplicity().saturating_sub(1));
    if remaining <= 0.0 {
        return moments;
    }

    let mut candidates: Vec<_> = shells
        .iter()
        .enumerate()
        .filter(|(_, shell)| shell.reference_occupation > 0.0)
        .collect();
    candidates.sort_by(|(_, left), (_, right)| {
        right
            .h0_shell
            .level
            .partial_cmp(&left.h0_shell.level)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for (shell_index, shell) in candidates {
        let shell_capacity = 2.0 * spherical_shell_size(shell.angular_momentum) as f64;
        let available = shell_capacity.min(shell.reference_occupation).max(0.0);
        if available <= 0.0 {
            continue;
        }
        let assigned = remaining.min(available);
        moments[shell_index] = assigned;
        remaining -= assigned;
        if remaining <= 1.0e-12 {
            break;
        }
    }

    if remaining > 1.0e-12 && !moments.is_empty() {
        moments[0] += remaining;
    }
    moments
}

pub(crate) fn build_forced_open_shell_spin_moments(
    molecule: &Molecule,
    shells: &[ShellBasis],
    spec: &str,
) -> Vec<f64> {
    let mut moments = vec![0.0; shells.len()];
    let mut remaining = f64::from(molecule.spin_multiplicity().saturating_sub(1));
    if remaining <= 0.0 {
        return moments;
    }

    for shell_index in spec
        .split(',')
        .filter_map(|item| item.trim().parse::<usize>().ok())
    {
        let Some(shell) = shells.get(shell_index) else {
            continue;
        };
        let shell_capacity = 2.0 * spherical_shell_size(shell.angular_momentum) as f64;
        let available = shell_capacity.min(shell.reference_occupation).max(0.0);
        if available <= 0.0 {
            continue;
        }
        let assigned = remaining.min(available);
        moments[shell_index] += assigned;
        remaining -= assigned;
        if remaining <= 1.0e-12 {
            break;
        }
    }

    if remaining > 1.0e-12 && !moments.is_empty() {
        moments[0] += remaining;
    }
    moments
}

pub(crate) fn build_spin_moments_from_densities(
    alpha_density: &Matrix,
    beta_density: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_count: usize,
) -> Result<Vec<f64>> {
    let alpha = mulliken_shell_populations(alpha_density, overlap, ao_shell, shell_count)?;
    let beta = mulliken_shell_populations(beta_density, overlap, ao_shell, shell_count)?;
    let (_, magnetization) = updown_to_total_magnet_values(&alpha, &beta)?;
    Ok(magnetization)
}

pub(crate) fn build_spin_moment_derivatives_from_densities(
    alpha_density: &Matrix,
    beta_density: &Matrix,
    overlap_derivatives: &[Matrix],
    ao_shell: &[usize],
    shell_count: usize,
    nat: usize,
) -> Result<Vec<Vec<[f64; 3]>>> {
    if alpha_density.nrows() != alpha_density.ncols()
        || beta_density.nrows() != beta_density.ncols()
        || alpha_density.nrows() != beta_density.nrows()
        || alpha_density.ncols() != beta_density.ncols()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "spin moment derivative densities".to_string(),
            expected: "matching square alpha/beta density matrices".to_string(),
            actual: format!(
                "alpha {}x{}, beta {}x{}",
                alpha_density.nrows(),
                alpha_density.ncols(),
                beta_density.nrows(),
                beta_density.ncols()
            ),
        });
    }
    let nao = alpha_density.nrows();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "spin moment derivative AO-shell map".to_string(),
            expected: format!("{nao} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if overlap_derivatives.len() != 3 * nat {
        return Err(GxtbError::DimensionMismatch {
            context: "spin moment overlap derivative blocks".to_string(),
            expected: format!("{} overlap derivative matrices", 3 * nat),
            actual: format!("{} overlap derivative matrices", overlap_derivatives.len()),
        });
    }

    for (component, derivative) in overlap_derivatives.iter().enumerate() {
        if derivative.nrows() != nao || derivative.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("spin moment overlap derivative component {component}"),
                expected: format!("{nao}x{nao} derivative matrix"),
                actual: format!("{}x{} derivative matrix", derivative.nrows(), derivative.ncols()),
            });
        }
    }

    // Mulliken (1955), doi:10.1063/1.1740588. At fixed density,
    // dm_A = sum_{mu in A,nu} (P_alpha - P_beta)_{mu,nu} dS_{mu,nu}.
    // Reuse each row across all Cartesian components in AO summation order.
    let mut out = vec![vec![[0.0; 3]; nat]; shell_count];
    let mut difference = vec![0.0; nao];
    for (mu, &shell) in ao_shell.iter().enumerate() {
        let shell_response = out.get_mut(shell).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "AO {mu} references shell {shell}, but only {shell_count} shells were provided"
            ))
        })?;
        let start = mu * nao;
        let end = start + nao;
        let alpha = &alpha_density.data()[start..end];
        let beta = &beta_density.data()[start..end];
        for ((value, &a), &b) in difference.iter_mut().zip(alpha).zip(beta) {
            *value = a - b;
        }
        for (atom_gradient, derivatives) in
            shell_response.iter_mut().zip(overlap_derivatives.chunks_exact(3))
        {
            for (value, derivative) in atom_gradient.iter_mut().zip(derivatives) {
                for (&spin, &ds) in difference.iter().zip(&derivative.data()[start..end]) {
                    *value += spin * ds;
                }
            }
        }
    }

    Ok(out)
}

pub(crate) fn build_ofx_dual_density_derivatives(
    density: &Matrix,
    overlap: &Matrix,
    overlap_derivatives: &[Matrix],
) -> Result<Vec<Matrix>> {
    if density.nrows() != density.ncols()
        || overlap.nrows() != overlap.ncols()
        || density.nrows() != overlap.nrows()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX dual-density derivative inputs".to_string(),
            expected: "matching square density and overlap matrices".to_string(),
            actual: format!(
                "density {}x{}, overlap {}x{}",
                density.nrows(),
                density.ncols(),
                overlap.nrows(),
                overlap.ncols()
            ),
        });
    }

    ofx_dual_density_overlap_derivatives(density, overlap, overlap_derivatives)
}

/// Cartesian power vectors for the AES dipole (3) and second-moment (6) integrals,
/// in the order used by both the moment build and the Fock build.
pub(crate) const AES_MOMENT_POWERS: [[usize; 3]; 9] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
];
/// (row, col) of the symmetric second-moment tensor for the 6 quad powers above.
pub(crate) const AES_QUAD_ROWCOL: [(usize, usize); 6] =
    [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

#[cfg(test)]
mod eht_prefactor_hessian_tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    // Non-symmetric O + 2H + C (bohr), same layout family as the CN-Hessian test.
    fn distorted_molecule() -> Molecule {
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.10, 1.43, 1.11]),
            atom(1, [0.05, -1.37, 1.07]),
            atom(6, [0.0, 0.03, -2.60]),
        ];
        Molecule::new(atoms, 0).expect("molecule")
    }

    // Recompute the production H0 prefactor VALUE for shell pair (i,j) at a
    // displaced geometry: rebuild the gxtb-erf CN + shells (so the CN-shifted
    // level, wolfsberg, shpoly, covrad are re-derived exactly as production),
    // then call the formula-level helper's own `.value`. This is the surface the
    // molecular chain rule must reproduce.
    fn prefactor_value_at(
        parameters: &ParameterStore,
        base: &Molecule,
        options: &GeneratedScfOptions,
        i: usize,
        j: usize,
        displacements: &[(usize, f64)],
    ) -> f64 {
        let mut atoms = base.atoms().to_vec();
        for &(component, delta) in displacements {
            atoms[component / 3].position[component % 3] += delta;
        }
        let displaced = Molecule::new(atoms, base.total_charge()).expect("displaced molecule");

        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, &displaced)
            .expect("cn")
            .values;
        let mut opts = options.clone();
        opts.need_hessian = true;
        let basis_cn = qvszp_basis_coordination_numbers(
            parameters,
            &displaced,
            opts.coordination_steepness,
            opts.qvszp_basis_cn_pair_cutoff,
        )
        .expect("basis cn");
        let charges = eeqbc2025_basis_charges(parameters, &displaced).expect("charges");
        let shells = build_shell_basis(
            parameters,
            &displaced,
            &basis_cn.values,
            &cn,
            &charges,
            &opts,
        )
        .expect("shells");

        let a = shells[i].h0_shell;
        let b = shells[j].h0_shell;
        let r = shell_distance(&shells[i], &shells[j]);
        let rcov = a.covalent_radius + b.covalent_radius;
        let poly_a = crate::formula::shell_polynomial(a.shpoly_element, a.shpoly_shell, r, rcov);
        let dpoly_a =
            crate::formula::shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, r, rcov);
        let d2poly_a =
            crate::formula::shell_polynomial_deriv2_r(a.shpoly_element, a.shpoly_shell, rcov);
        let poly_b = crate::formula::shell_polynomial(b.shpoly_element, b.shpoly_shell, r, rcov);
        let dpoly_b =
            crate::formula::shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, r, rcov);
        let d2poly_b =
            crate::formula::shell_polynomial_deriv2_r(b.shpoly_element, b.shpoly_shell, rcov);
        crate::formula::eht_prefactor_second_derivatives(
            crate::formula::h0::wolfsberg_pair(a, b),
            a.level,
            b.level,
            -shells[i].shell_level_derivative_factor,
            -shells[j].shell_level_derivative_factor,
            poly_a,
            dpoly_a,
            d2poly_a,
            poly_b,
            dpoly_b,
            d2poly_b,
        )
        .value
    }

    #[test]
    fn eht_prefactor_second_derivatives_molecular_matches_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = distorted_molecule();
        let options = GeneratedScfOptions::default();
        let nat = molecule.len();
        let ndof = 3 * nat;

        let result =
            eht_prefactor_second_derivatives_molecular(&parameters, &molecule, &options, None)
                .expect("molecular prefactor hessian");
        assert_eq!(result.nshell.max(1), result.value.nrows());
        assert_eq!(result.ndof, ndof);

        // Choose an off-atom shell pair (O shell x C shell, exercises the r
        // channel) and a same-atom shell pair (two O shells, r channel vanishes,
        // pure CN channel). Locate the first shell on each atom by atom_index.
        let mut opts = options.clone();
        opts.need_hessian = true;
        let cn0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule)
            .expect("cn0")
            .values;
        let basis_cn0 = qvszp_basis_coordination_numbers(
            &parameters,
            &molecule,
            opts.coordination_steepness,
            opts.qvszp_basis_cn_pair_cutoff,
        )
        .expect("basis cn0");
        let charges0 = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges0");
        let shells0 = build_shell_basis(
            &parameters,
            &molecule,
            &basis_cn0.values,
            &cn0,
            &charges0,
            &opts,
        )
        .expect("shells0");
        let first_shell_on = |atom: usize| -> usize {
            shells0
                .iter()
                .position(|s| s.atom_index == atom)
                .unwrap_or_else(|| panic!("no shell on atom {atom}"))
        };
        let last_shell_on = |atom: usize| -> usize {
            shells0
                .iter()
                .enumerate()
                .filter(|(_, s)| s.atom_index == atom)
                .map(|(idx, _)| idx)
                .next_back()
                .unwrap_or_else(|| panic!("no shell on atom {atom}"))
        };
        // (i, j) pairs: O-first x C-first (different atoms), O-first x O-last
        // (same atom; equal index falls back to the atom's own last shell).
        let o_first = first_shell_on(0);
        let c_first = first_shell_on(3);
        let o_last = last_shell_on(0);
        let pairs = [(o_first, c_first), (o_first, o_last)];

        // Sanity: the materialized value equals the helper's value at R0.
        for &(i, j) in &pairs {
            if i == j {
                continue;
            }
            let v0 = prefactor_value_at(&parameters, &molecule, &options, i, j, &[]);
            assert!(
                (result.value[(i, j)] - v0).abs() < 1.0e-10,
                "value[{i},{j}] {} vs helper {v0}",
                result.value[(i, j)]
            );
        }

        // Displaced dofs to probe: mix atoms so the r-channel and both CN
        // channels are exercised. h chosen so the 4-corner floor (~eps/h^2) stays
        // well below the 5e-4 tolerance.
        let h = 1.0e-4;
        let probe_dofs = [0usize, 2, 4, 9, 11]; // O_x, O_z, H1_x, C_x, C_z

        for &(i, j) in &pairs {
            if i == j {
                continue;
            }
            // First derivative: central FD of the value vs analytic df/dR.
            for &d in &probe_dofs {
                let vp = prefactor_value_at(&parameters, &molecule, &options, i, j, &[(d, h)]);
                let vm = prefactor_value_at(&parameters, &molecule, &options, i, j, &[(d, -h)]);
                let fd = (vp - vm) / (2.0 * h);
                let got = result.first[d][(i, j)];
                assert!(
                    (got - fd).abs() < 5.0e-4 * (1.0 + got.abs()),
                    "df/dR[{d}] for pair ({i},{j}): analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
            // Second derivative: diagonal (3-point) and mixed (4-corner).
            for &a in &probe_dofs {
                // Diagonal via 3-point second difference.
                let vp = prefactor_value_at(&parameters, &molecule, &options, i, j, &[(a, h)]);
                let v0 = prefactor_value_at(&parameters, &molecule, &options, i, j, &[]);
                let vm = prefactor_value_at(&parameters, &molecule, &options, i, j, &[(a, -h)]);
                let fd_diag = (vp - 2.0 * v0 + vm) / (h * h);
                let got_diag = result.second[a][a][(i, j)];
                assert!(
                    (got_diag - fd_diag).abs() < 5.0e-4 * (1.0 + got_diag.abs()),
                    "d2f/dR2[{a},{a}] for pair ({i},{j}): analytic {got_diag:.6e} vs FD {fd_diag:.6e}"
                );
            }
            // A representative mixed 4-corner entry per pair.
            let (a, b) = (probe_dofs[0], probe_dofs[3]); // O_x x C_x
            let corner = |sa: f64, sb: f64| {
                prefactor_value_at(
                    &parameters,
                    &molecule,
                    &options,
                    i,
                    j,
                    &[(a, sa * h), (b, sb * h)],
                )
            };
            let fd_mixed = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                + corner(-1.0, -1.0))
                / (4.0 * h * h);
            let got_mixed = result.second[a][b][(i, j)];
            assert!(
                (got_mixed - fd_mixed).abs() < 5.0e-4 * (1.0 + got_mixed.abs()),
                "d2f/dR2[{a},{b}] for pair ({i},{j}): analytic {got_mixed:.6e} vs FD {fd_mixed:.6e}"
            );
            // Symmetry of the assembled Hessian block.
            assert!((result.second[a][b][(i, j)] - result.second[b][a][(i, j)]).abs() < 1.0e-12);
        }
    }
}

#[cfg(test)]
mod mfx_gamma_hessian_tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    // Non-symmetric O + 2H + C (bohr), same layout as the H0-prefactor test.
    fn distorted_molecule() -> Molecule {
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.10, 1.43, 1.11]),
            atom(1, [0.05, -1.37, 1.07]),
            atom(6, [0.0, 0.03, -2.60]),
        ];
        Molecule::new(atoms, 0).expect("molecule")
    }

    // Rebuild the shells (with need_hessian so the layout matches the analytic
    // path) for a molecule; returns (shells, ao_shell).
    fn build_shells(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> (Vec<ShellBasis>, Vec<usize>) {
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)
            .expect("cn")
            .values;
        let mut opts = options.clone();
        opts.need_hessian = true;
        // Production basis CN (periodic-capable); the filtered variant is
        // analysis-only and rejects cells.
        let basis_cn = qvszp_mctc_erf_coordination_numbers(parameters, molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(parameters, molecule).expect("charges");
        let shells =
            build_shell_basis(parameters, molecule, &basis_cn.values, &cn, &charges, &opts)
                .expect("shells");
        let ao_shell = build_ao_shell_map(&shells);
        (shells, ao_shell)
    }

    // Recompute the PRODUCTION MFX gamma value for shell pair (i,j) at a displaced
    // geometry via the same build_mfx_gamma path (include_derivatives=false).
    // AO expansion is a pure lookup, so ao_gamma[(ao_offset_i, ao_offset_j)] is
    // exactly the shell-resolved gamma[i,j] that the analytic d2 targets.
    fn mfx_gamma_value_at(
        parameters: &ParameterStore,
        base: &Molecule,
        options: &GeneratedScfOptions,
        i: usize,
        j: usize,
        displacements: &[(usize, f64)],
    ) -> f64 {
        let mut atoms = base.atoms().to_vec();
        for &(component, delta) in displacements {
            atoms[component / 3].position[component % 3] += delta;
        }
        let displaced = Molecule::new(atoms, base.total_charge()).expect("displaced molecule");
        let (shells, ao_shell) = build_shells(parameters, &displaced, options);
        let view = parameters.gxtb();
        let cn = vec![0.0; displaced.len()]; // MFX gamma is CN-independent (unused arg).
        let (ao_gamma, _) =
            build_mfx_gamma(&view, &displaced, &shells, &ao_shell, &cn, false).expect("mfx gamma");
        ao_gamma[(shells[i].ao_offset, shells[j].ao_offset)]
    }

    /// PERIODIC part-level gate (the P2-remainder-1 fix): the softmin image-blend
    /// second derivative against a central FD of the PRODUCTION first
    /// derivative (`build_mfx_gamma`'s dγ̄, whose weight legs are
    /// gradient-gated), on the tie-rich NaCl fcc primitive — where the
    /// nearest images are NOT the home pair. Non-vacuity: the molecular
    /// home-distance form must disagree strongly; that disagreement WAS the
    /// 2.3e-2 Eh/bohr² Hessian defect this gate keeps dead.
    #[test]
    fn periodic_mfx_gamma_second_derivatives_match_production_first_derivative_fd() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let molecule = Molecule::new(vec![atom(11, [0.0, 0.0, 0.0]), atom(17, [h, h, h])], 0)
            .expect("NaCl")
            .with_cell(
                crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])
                    .expect("fcc"),
            );
        let options = GeneratedScfOptions::default();
        let (shells, _ao_shell) = build_shells(&parameters, &molecule, &options);
        let view = parameters.gxtb();
        let nat = molecule.len();
        let d2 = mfx_gamma_second_derivatives(&view, &shells, nat, molecule.cell())
            .expect("periodic d2gamma");
        let d2_molecular =
            mfx_gamma_second_derivatives(&view, &shells, nat, None).expect("molecular form");

        let step = 1.0e-4;
        let mut worst = 0.0f64;
        let mut nonvacuity = 0.0f64;
        for a in 0..3 * nat {
            let displaced = |sign: f64| -> Vec<Matrix> {
                let mut atoms = molecule.atoms().to_vec();
                atoms[a / 3].position[a % 3] += sign * step;
                let shifted = Molecule::new(atoms, 0)
                    .expect("geometry")
                    .with_cell(molecule.cell().expect("cell").clone());
                let (shifted_shells, shifted_ao) = build_shells(&parameters, &shifted, &options);
                build_mfx_gamma(&view, &shifted, &shifted_shells, &shifted_ao, &[], true)
                    .expect("gamma")
                    .1
            };
            let plus = displaced(1.0);
            let minus = displaced(-1.0);
            for b in 0..3 * nat {
                for i in 0..shells.len() {
                    for j in 0..shells.len() {
                        let (aoi, aoj) = (shells[i].ao_offset, shells[j].ao_offset);
                        let fd = (plus[b][(aoi, aoj)] - minus[b][(aoi, aoj)]) / (2.0 * step);
                        worst = worst.max((fd - d2[a][b][(i, j)]).abs());
                        nonvacuity =
                            nonvacuity.max((d2[a][b][(i, j)] - d2_molecular[a][b][(i, j)]).abs());
                    }
                }
            }
        }
        // 1e-7 Eh/bohr²: h = 1e-4 central FD of a smooth analytic first
        // derivative on an O(1e-2) curvature scale — five significant digits,
        // orders below the defect class this guards.
        assert!(
            worst < 1.0e-7,
            "periodic d2gamma vs FD of the production dgamma: worst {worst:.3e} Eh/bohr²"
        );
        assert!(
            nonvacuity > 1.0e-3,
            "the molecular home-distance form agrees with the softmin blend to \
             {nonvacuity:.3e} Eh/bohr² — the fixture is not engaging the image/weight \
             physics this gate exists to pin"
        );
    }

    #[test]
    fn mfx_gamma_second_derivatives_matches_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = distorted_molecule();
        let options = GeneratedScfOptions::default();
        let nat = molecule.len();

        let (shells0, _) = build_shells(&parameters, &molecule, &options);
        let view = parameters.gxtb();
        let d2 =
            mfx_gamma_second_derivatives(&view, &shells0, nat, None).expect("mfx gamma hessian");

        // Sanity: the base production value equals the FD reference at R0.
        let first_shell_on = |atom: usize| -> usize {
            shells0
                .iter()
                .position(|s| s.atom_index == atom)
                .unwrap_or_else(|| panic!("no shell on atom {atom}"))
        };
        // O-first x C-first: a genuinely off-atom pair exercising the r channel.
        let o_first = first_shell_on(0);
        let c_first = first_shell_on(3);
        let (i, j) = (o_first, c_first);

        // h chosen so the 4-corner floor (~eps/h^2) stays well below the 5e-4 tol.
        let h = 1.0e-4;
        // Displaced dofs mixing both atoms of the pair so r_a and r_ab are exercised.
        let probe_dofs = [0usize, 2, 9, 11]; // O_x, O_z, C_x, C_z

        // Diagonal second derivatives via 3-point second difference.
        for &a in &probe_dofs {
            let vp = mfx_gamma_value_at(&parameters, &molecule, &options, i, j, &[(a, h)]);
            let v0 = mfx_gamma_value_at(&parameters, &molecule, &options, i, j, &[]);
            let vm = mfx_gamma_value_at(&parameters, &molecule, &options, i, j, &[(a, -h)]);
            let fd_diag = (vp - 2.0 * v0 + vm) / (h * h);
            let got_diag = d2[a][a][(i, j)];
            assert!(
                (got_diag - fd_diag).abs() < 5.0e-4 * (1.0 + got_diag.abs()),
                "d2gamma/dR2[{a},{a}] for pair ({i},{j}): analytic {got_diag:.6e} vs FD {fd_diag:.6e}"
            );
        }

        // Mixed 4-corner entries: same-atom cross axis (O_x x O_z) and cross-atom
        // (O_x x C_x) -- both should reproduce the analytic off-diagonal block.
        for &(a, b) in &[(0usize, 2usize), (0usize, 9usize)] {
            let corner = |sa: f64, sb: f64| {
                mfx_gamma_value_at(
                    &parameters,
                    &molecule,
                    &options,
                    i,
                    j,
                    &[(a, sa * h), (b, sb * h)],
                )
            };
            let fd_mixed = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                + corner(-1.0, -1.0))
                / (4.0 * h * h);
            let got_mixed = d2[a][b][(i, j)];
            assert!(
                (got_mixed - fd_mixed).abs() < 5.0e-4 * (1.0 + got_mixed.abs()),
                "d2gamma/dR2[{a},{b}] for pair ({i},{j}): analytic {got_mixed:.6e} vs FD {fd_mixed:.6e}"
            );
            // Symmetry of the assembled block (a,b) == (b,a) and (i,j) == (j,i).
            assert!((d2[a][b][(i, j)] - d2[b][a][(i, j)]).abs() < 1.0e-12);
            assert!((d2[a][b][(i, j)] - d2[a][b][(j, i)]).abs() < 1.0e-12);
        }

        // Onsite invariance: same-atom (different-shell) pair carries a ZERO d2,
        // matching build_mfx_gamma's geometry-constant onsite term.
        let o_last = shells0
            .iter()
            .enumerate()
            .filter(|(_, s)| s.atom_index == 0)
            .map(|(idx, _)| idx)
            .next_back()
            .expect("O last shell");
        if o_last != o_first {
            for &a in &probe_dofs {
                for &b in &probe_dofs {
                    assert_eq!(
                        d2[a][b][(o_first, o_last)],
                        0.0,
                        "onsite pair ({o_first},{o_last}) must have zero d2 at dofs {a},{b}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod charge_tau3_hessian_tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    // Non-symmetric O + 2H + C (bohr), same layout as the MFX-gamma test.
    fn distorted_molecule() -> Molecule {
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.10, 1.43, 1.11]),
            atom(1, [0.05, -1.37, 1.07]),
            atom(6, [0.0, 0.03, -2.60]),
        ];
        Molecule::new(atoms, 0).expect("molecule")
    }

    fn build_shells(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Vec<ShellBasis> {
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)
            .expect("cn")
            .values;
        let mut opts = options.clone();
        opts.need_hessian = true;
        // Production basis CN (periodic-capable); the filtered variant is
        // analysis-only and rejects cells.
        let basis_cn = qvszp_mctc_erf_coordination_numbers(parameters, molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(parameters, molecule).expect("charges");
        build_shell_basis(parameters, molecule, &basis_cn.values, &cn, &charges, &opts)
            .expect("shells")
    }

    // Reshape the per-atom CN gradient into [atom][3N] (mirrors the frozen-density
    // Hessian's flatten_atom_derivatives).
    fn flatten_cn_derivatives(field: &[Vec<[f64; 3]>], nat: usize) -> Vec<Vec<f64>> {
        field
            .iter()
            .map(|per_moved| {
                let mut flat = vec![0.0; 3 * nat];
                for (moved, comp) in per_moved.iter().enumerate() {
                    flat[3 * moved] = comp[0];
                    flat[3 * moved + 1] = comp[1];
                    flat[3 * moved + 2] = comp[2];
                }
                flat
            })
            .collect()
    }

    // Recompute the PRODUCTION tau3 value for shell pair (i,j) at a displaced
    // geometry via the same build_charge_tau3 path (include_derivatives=false).
    fn tau3_value_at(
        parameters: &ParameterStore,
        base: &Molecule,
        options: &GeneratedScfOptions,
        i: usize,
        j: usize,
        displacements: &[(usize, f64)],
    ) -> f64 {
        let mut atoms = base.atoms().to_vec();
        for &(component, delta) in displacements {
            atoms[component / 3].position[component % 3] += delta;
        }
        let displaced = Molecule::new(atoms, base.total_charge()).expect("displaced molecule");
        let shells = build_shells(parameters, &displaced, options);
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, &displaced)
            .expect("cn")
            .values;
        let view = parameters.gxtb();
        // include_derivatives=false -> coordination_derivatives is unused; pass empty.
        let empty: Vec<Vec<[f64; 3]>> = Vec::new();
        let (tau, _) = build_charge_tau3(
            &view,
            &displaced,
            &shells,
            &cn,
            &empty,
            options.include_second_order_hubbard_cn_scaling,
            false,
        )
        .expect("tau3");
        tau[(i, j)]
    }

    /// PBC Phase 7 gate: the periodic γ2 AND τ3 geometry derivatives match
    /// central FD through the FULL PRODUCTION chain — shells and the
    /// (periodic) erf CN are rebuilt at every displaced geometry, so the
    /// η(CN) channel is exercised with the real machinery, not a synthetic
    /// response. Compact triclinic cell ⇒ images genuinely contribute.
    #[test]
    fn periodic_charge_kernel_derivatives_match_finite_differences() {
        use crate::periodic::Lattice;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let options = GeneratedScfOptions::default();
        let cell =
            Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.5, 0.0], [-0.2, 0.1, 7.5]]).expect("cell");
        let base = distorted_molecule();
        let nat = base.len();

        let rebuild = |displacements: &[(usize, f64)],
                       include_derivatives: bool|
         -> Vec<(Matrix, Vec<Matrix>)> {
            let mut atoms = base.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::new(atoms, base.total_charge())
                .expect("displaced molecule")
                .with_cell(cell.clone());
            let shells = build_shells(&parameters, &displaced, &options);
            let ao_shell = build_ao_shell_map(&shells);
            let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .expect("cn");
            let view = parameters.gxtb();
            vec![
                build_charge_gamma2(
                    &view,
                    &displaced,
                    &shells,
                    &cn.values,
                    &cn.derivatives,
                    options.include_second_order_hubbard_cn_scaling,
                    include_derivatives,
                )
                .expect("periodic gamma2"),
                build_charge_tau3(
                    &view,
                    &displaced,
                    &shells,
                    &cn.values,
                    &cn.derivatives,
                    options.include_second_order_hubbard_cn_scaling,
                    include_derivatives,
                )
                .expect("periodic tau3"),
                build_mfx_gamma(
                    &view,
                    &displaced,
                    &shells,
                    &ao_shell,
                    &cn.values,
                    include_derivatives,
                )
                .expect("periodic MFX gamma"),
                build_bocorr_kernel(&view, &displaced, &shells, &ao_shell, include_derivatives)
                    .expect("periodic BOCORR"),
            ]
        };

        const KERNEL_LABELS: [&str; 4] = ["gamma2", "tau3", "mfx", "bocorr"];
        let analytic = rebuild(&[], true);
        for (kernel, (matrix, derivatives)) in analytic.iter().enumerate() {
            assert_eq!(
                derivatives.len(),
                3 * nat,
                "{} derivative count",
                KERNEL_LABELS[kernel]
            );
            assert!(matrix.max_abs() > 0.0, "{} vacuous", KERNEL_LABELS[kernel]);
        }

        let step = 1.0e-5;
        for component in 0..3 * nat {
            let plus = rebuild(&[(component, step)], false);
            let minus = rebuild(&[(component, -step)], false);
            for kernel in 0..analytic.len() {
                let derivatives = &analytic[kernel].1[component];
                let matrix_plus = &plus[kernel].0;
                let matrix_minus = &minus[kernel].0;
                for i in 0..matrix_plus.nrows() {
                    for j in 0..matrix_plus.ncols() {
                        let fd = (matrix_plus[(i, j)] - matrix_minus[(i, j)]) / (2.0 * step);
                        assert!(
                            (derivatives[(i, j)] - fd).abs() < 5.0e-7,
                            "periodic {} derivative mismatch at component {component}, \
                             ({i},{j}): analytic {} vs FD {fd}",
                            KERNEL_LABELS[kernel],
                            derivatives[(i, j)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn charge_tau3_second_derivatives_matches_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = distorted_molecule();
        let options = GeneratedScfOptions::default();
        let nat = molecule.len();
        let ndof = 3 * nat;

        let shells0 = build_shells(&parameters, &molecule, &options);

        // CN values + first/second derivatives, exactly as the frozen-density
        // Hessian assembler gathers them.
        let coordination =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let dcn_dr = flatten_cn_derivatives(&coordination.derivatives, nat);
        let mut d2cn_dr = Vec::with_capacity(nat);
        for a in 0..nat {
            let mut hess = Matrix::zeros(ndof, ndof);
            crate::hessian::analytic::coordination_number_atom_hessian(
                &molecule,
                &parameters,
                a,
                &mut hess,
            )
            .expect("cn hessian");
            d2cn_dr.push(hess);
        }

        let view = parameters.gxtb();
        let d2 = charge_tau3_second_derivatives(
            &view,
            &shells0,
            &coordination.values,
            &dcn_dr,
            &d2cn_dr,
            nat,
        )
        .expect("tau3 hessian");

        // Locate an offsite pair (O-shell x C-shell: r + h(CN) channels) and a
        // same-atom pair (two O shells: pure h(CN) channel, r vanishes).
        let first_shell_on = |atom: usize| -> usize {
            shells0
                .iter()
                .position(|s| s.atom_index == atom)
                .unwrap_or_else(|| panic!("no shell on atom {atom}"))
        };
        let last_shell_on = |atom: usize| -> usize {
            shells0
                .iter()
                .enumerate()
                .filter(|(_, s)| s.atom_index == atom)
                .map(|(idx, _)| idx)
                .next_back()
                .unwrap_or_else(|| panic!("no shell on atom {atom}"))
        };
        let o_first = first_shell_on(0);
        let c_first = first_shell_on(3);
        let o_last = last_shell_on(0);
        // (offsite, onsite) pairs; skip the onsite entry if O has a single shell.
        let mut pairs = vec![(o_first, c_first)];
        if o_last != o_first {
            pairs.push((o_first, o_last));
        }

        // Sanity: materialized base value equals the production tau3 at R0.
        for &(i, j) in &pairs {
            let v0 = tau3_value_at(&parameters, &molecule, &options, i, j, &[]);
            // (the analytic object is the derivative, not the value; just assert
            // the production value is finite/nonzero so the pair is meaningful.)
            assert!(v0.is_finite(), "tau3[{i},{j}] not finite: {v0}");
        }

        // h chosen so the 4-corner floor (~eps/h^2) stays well below the tol.
        let h = 1.0e-4;
        let probe_dofs = [0usize, 2, 4, 9, 11]; // O_x, O_z, H1_x, C_x, C_z

        for &(i, j) in &pairs {
            // Diagonal second derivatives via 3-point second difference.
            for &a in &probe_dofs {
                let vp = tau3_value_at(&parameters, &molecule, &options, i, j, &[(a, h)]);
                let v0 = tau3_value_at(&parameters, &molecule, &options, i, j, &[]);
                let vm = tau3_value_at(&parameters, &molecule, &options, i, j, &[(a, -h)]);
                let fd_diag = (vp - 2.0 * v0 + vm) / (h * h);
                let got_diag = d2[a][a][(i, j)];
                assert!(
                    (got_diag - fd_diag).abs() < 5.0e-4 * (1.0 + got_diag.abs()),
                    "d2tau3/dR2[{a},{a}] for pair ({i},{j}): analytic {got_diag:.6e} vs FD {fd_diag:.6e}"
                );
            }
            // A representative mixed 4-corner entry (O_x x C_x).
            let (a, b) = (probe_dofs[0], probe_dofs[3]);
            let corner = |sa: f64, sb: f64| {
                tau3_value_at(
                    &parameters,
                    &molecule,
                    &options,
                    i,
                    j,
                    &[(a, sa * h), (b, sb * h)],
                )
            };
            let fd_mixed = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                + corner(-1.0, -1.0))
                / (4.0 * h * h);
            let got_mixed = d2[a][b][(i, j)];
            assert!(
                (got_mixed - fd_mixed).abs() < 5.0e-4 * (1.0 + got_mixed.abs()),
                "d2tau3/dR2[{a},{b}] for pair ({i},{j}): analytic {got_mixed:.6e} vs FD {fd_mixed:.6e}"
            );
            // Symmetry of the assembled Hessian block and of the shell-pair.
            assert!((d2[a][b][(i, j)] - d2[b][a][(i, j)]).abs() < 1.0e-12);
            assert!((d2[a][b][(i, j)] - d2[a][b][(j, i)]).abs() < 1.0e-12);
        }
    }
}

#[cfg(test)]
mod periodic_gamma2_tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::periodic::Lattice;

    fn shell_energy(gamma: &Matrix, charges: &[f64]) -> f64 {
        let mut energy = 0.0;
        for i in 0..charges.len() {
            for j in 0..charges.len() {
                energy += 0.5 * charges[i] * charges[j] * gamma[(i, j)];
            }
        }
        energy
    }

    /// Gate 3 (periodic/THEORY.md paragraph 9): the periodic gamma2 energy is
    /// size-extensive on a supercell (exact at any cell size).
    #[test]
    fn periodic_gamma2_supercell_invariance() {
        let a = 6.2;
        let gexp = 1.0;
        let hardness = [0.4, 0.5];
        let charges = [0.3, -0.3];
        let cell = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [3.1, 3.1, 3.1],
                },
            ],
            0,
        )
        .expect("atoms")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("lattice"));
        let (gamma, _) = build_charge_gamma2_periodic(
            cell.cell().expect("cell"),
            &cell,
            &[0, 1],
            &[true, true],
            &hardness,
            gexp,
            None,
        )
        .expect("periodic gamma2");
        let unit_energy = shell_energy(&gamma, &charges);

        let super_cell = crate::periodic::supercell(&cell, [2, 1, 1]).expect("supercell");
        let (super_gamma, _) = build_charge_gamma2_periodic(
            super_cell.cell().expect("cell"),
            &super_cell,
            &[0, 1, 2, 3],
            &[true; 4],
            &[hardness[0], hardness[1], hardness[0], hardness[1]],
            gexp,
            None,
        )
        .expect("supercell gamma2");
        let super_energy = shell_energy(
            &super_gamma,
            &[charges[0], charges[1], charges[0], charges[1]],
        );
        assert!(
            (super_energy - 2.0 * unit_energy).abs() < 1.0e-9 * unit_energy.abs().max(1.0),
            "periodic gamma2 not size-extensive: {super_energy} vs 2x{unit_energy}"
        );
        // Replica entries identical.
        assert!((super_gamma[(0, 1)] - super_gamma[(2, 3)]).abs() < 1.0e-10);
        assert!((super_gamma[(0, 0)] - super_gamma[(2, 2)]).abs() < 1.0e-10);
    }

    /// Analytic-stress gate: the periodic second-order-γ SHORT-RANGE virial
    /// (`periodic_second_order_sr_stress`) matches central FD of the α-frozen
    /// SR energy `½ Σ_{ij,T} q_i q_j (γ_eff(r) − 1/r)` under a single-component
    /// strain. The `γ_eff − 1/r` tail is exponentially small, so regenerating
    /// the image list under strain introduces no cutoff kink (η frozen: this
    /// gates the direct virial; the η(CN) chain reuses the validated CN-strain
    /// machinery).
    #[test]
    fn periodic_second_order_sr_stress_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};
        let gexp = 1.0;
        let cutoff = 30.0;
        let shell_hardness = [0.45, 0.62];
        let shell_charges = [0.3, -0.2];
        let shell_atoms = [0usize, 1usize];
        let base_centers = [[0.0, 0.0, 0.0], [2.5, 1.4, 0.9]];
        let base_rows = [[6.5, 0.0, 0.0], [0.3, 6.5, 0.0], [-0.2, 0.4, 6.5]];
        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let centers: Vec<[f64; 3]> =
                base_centers.iter().map(|&p| strain_apply(eps, p)).collect();
            let lattice = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let images = lattice_translations_within(&lattice, cutoff, 6.0).unwrap();
            let mut e = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    let same = shell_atoms[i] == shell_atoms[j];
                    let base = [
                        centers[i][0] - centers[j][0],
                        centers[i][1] - centers[j][1],
                        centers[i][2] - centers[j][2],
                    ];
                    for image in &images {
                        if same && image.is_home() {
                            continue;
                        }
                        let t = image.translation;
                        let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                        let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                        if r <= 1.0e-12 || r > cutoff {
                            continue;
                        }
                        e += 0.5
                            * shell_charges[i]
                            * shell_charges[j]
                            * (gxtb_effective_coulomb_gamma(
                                r,
                                shell_hardness[i],
                                shell_hardness[j],
                                gexp,
                            ) - 1.0 / r);
                    }
                }
            }
            e
        };
        let base_images =
            lattice_translations_within(&Lattice::new(base_rows).unwrap(), cutoff, 6.0).unwrap();
        let virial = periodic_second_order_sr_stress(
            &base_centers,
            &shell_charges,
            &shell_hardness,
            &shell_atoms,
            gexp,
            cutoff,
            &base_images,
        );
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "second-order-γ SR stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the periodic two-body THIRD-ORDER (τ3) direct
    /// virial (`periodic_third_order_twobody_stress`) matches central FD of the
    /// η-frozen τ3 energy `(1/3) Σ_ij (γ3_i q_i²) q_j Σ_T τ_off(|r_ij+T|,h_ij)`
    /// under a single-component strain. The offsite τ kernel is exponential
    /// (`x = 1.3·r/h`), so regenerating the image list under strain adds no
    /// cutoff kink. Same-atom self-images are included (they contribute to the
    /// stress even though they cancel in the gradient); the onsite `−COEFF·h²`
    /// is strain-invariant at frozen η and dropped from the FD reference. The
    /// η(CN) chain is validated separately via the CN-strain machinery.
    #[test]
    fn periodic_third_order_twobody_stress_matches_finite_differences() {
        use crate::formula::thirdorder::tau3_offsite_value;
        use crate::periodic::{Lattice, lattice_translations_within};
        let cutoff = 30.0;
        let shell_eta = [0.45, 0.62, 0.51];
        let shell_charges = [0.3, -0.2, 0.11];
        let gamma3 = [0.8, 1.1, -0.4];
        // Two shells share atom 0 (exercises the same-atom self-image path).
        let shell_atoms = [0usize, 0usize, 1usize];
        let base_centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 1.4, 0.9]];
        let base_rows = [[6.5, 0.0, 0.0], [0.3, 6.5, 0.0], [-0.2, 0.4, 6.5]];
        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let nshell = shell_eta.len();
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let centers: Vec<[f64; 3]> =
                base_centers.iter().map(|&p| strain_apply(eps, p)).collect();
            let lattice = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let images = lattice_translations_within(&lattice, cutoff, 6.0).unwrap();
            let mut e = 0.0;
            for i in 0..nshell {
                for j in 0..nshell {
                    let sum = shell_eta[i] + shell_eta[j];
                    let h = 2.0 * shell_eta[i] * shell_eta[j] / sum;
                    let same = shell_atoms[i] == shell_atoms[j];
                    let base = [
                        centers[i][0] - centers[j][0],
                        centers[i][1] - centers[j][1],
                        centers[i][2] - centers[j][2],
                    ];
                    let mut tau = 0.0;
                    for image in &images {
                        if same && image.is_home() {
                            continue;
                        }
                        let t = image.translation;
                        let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                        let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                        if r <= 1.0e-12 || r > cutoff {
                            continue;
                        }
                        tau += tau3_offsite_value(r, h);
                    }
                    e += gamma3[i] * shell_charges[i] * shell_charges[i] * shell_charges[j] * tau
                        / 3.0;
                }
            }
            e
        };
        let base_images =
            lattice_translations_within(&Lattice::new(base_rows).unwrap(), cutoff, 6.0).unwrap();
        let virial = periodic_third_order_twobody_stress(
            &base_centers,
            &shell_charges,
            &shell_eta,
            &shell_atoms,
            &gamma3,
            cutoff,
            &base_images,
        );
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "τ3 two-body stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the second-order-γ `η(CN)` chain
    /// (`periodic_second_order_eta_cn_stress`) matches central FD of the γ2
    /// energy under a SYNTHETIC linear η response `η_s(ε) = η_s + Σ_αβ
    /// (dη_s/dCN · dCN_{A(s)}/dε_αβ) ε_αβ` with the POSITIONS HELD FIXED — so the
    /// FD isolates exactly the η leg (the Ewald 1/r and the `−1/r` SR piece are
    /// η-independent and cancel; the images never move ⇒ no cutoff kink). This
    /// validates the per-shell η-adjoint `B_s` and the CN-adjoint contraction in
    /// closed form; the real `dη/dCN` and `dCN/dε` factors are gated by their own
    /// machinery (`shell_hardness_cn_derivative_factor`,
    /// `periodic_coordination_strain_derivatives`). Same convention as the
    /// existing synthetic `periodic_gamma2_derivatives` gate.
    #[test]
    fn periodic_second_order_eta_cn_stress_matches_finite_differences() {
        use crate::periodic::{Lattice, lattice_translations_within};
        let gexp = 1.0;
        let cutoff = 30.0;
        let eta0 = [0.45, 0.62, 0.51];
        let shell_charges = [0.3, -0.2, 0.11];
        // Two shells share atom 0 (exercises the same-atom onsite η leg).
        let shell_atoms = [0usize, 0usize, 1usize];
        let d_eta_dcn = [0.7, -0.4, 0.9];
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 1.4, 0.9]];
        let base_rows = [[6.5, 0.0, 0.0], [0.3, 6.5, 0.0], [-0.2, 0.4, 6.5]];
        // Arbitrary per-atom strain response of CN, dCN_c/dε.
        let cn_strain: [[[f64; 3]; 3]; 2] = [
            [
                [0.11, -0.04, 0.02],
                [0.03, -0.07, 0.05],
                [-0.06, 0.08, 0.01],
            ],
            [
                [-0.05, 0.09, -0.03],
                [0.07, 0.02, -0.08],
                [0.04, -0.01, 0.06],
            ],
        ];
        let nshell = eta0.len();

        // Fixed image set (positions never move under this synthetic strain).
        let images =
            lattice_translations_within(&Lattice::new(base_rows).unwrap(), cutoff, 6.0).unwrap();
        let virial = periodic_second_order_eta_cn_stress(
            &centers,
            &shell_charges,
            &eta0,
            &shell_atoms,
            &d_eta_dcn,
            gexp,
            cutoff,
            &images,
            &cn_strain,
        );

        // FD reference: η_s(ε) with r frozen; only the η-dependent γ_model pieces.
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let eta: Vec<f64> = (0..nshell)
                .map(|s| {
                    let mut e = eta0[s];
                    for a in 0..3 {
                        for b in 0..3 {
                            e += d_eta_dcn[s] * cn_strain[shell_atoms[s]][a][b] * eps[a][b];
                        }
                    }
                    e
                })
                .collect();
            let mut energy = 0.0;
            for s in 0..nshell {
                for sp in 0..nshell {
                    let same_atom = shell_atoms[s] == shell_atoms[sp];
                    let mut g = 0.0;
                    if same_atom {
                        g += gxtb_effective_coulomb_gamma(0.0, eta[s], eta[sp], gexp);
                    }
                    let base = [
                        centers[s][0] - centers[sp][0],
                        centers[s][1] - centers[sp][1],
                        centers[s][2] - centers[sp][2],
                    ];
                    for image in &images {
                        if same_atom && image.is_home() {
                            continue;
                        }
                        let t = image.translation;
                        let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                        let r = (shifted[0] * shifted[0]
                            + shifted[1] * shifted[1]
                            + shifted[2] * shifted[2])
                            .sqrt();
                        if r <= 1.0e-12 || r > cutoff {
                            continue;
                        }
                        g += gxtb_effective_coulomb_gamma(r, eta[s], eta[sp], gexp);
                    }
                    energy += 0.5 * shell_charges[s] * shell_charges[sp] * g;
                }
            }
            energy
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "γ2 η(CN) stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the two-body THIRD-ORDER (τ3) `η(CN)` chain
    /// (`periodic_third_order_eta_cn_stress`) matches central FD of the τ3 energy
    /// under a SYNTHETIC linear η response (positions HELD FIXED), isolating the
    /// η leg exactly as the γ2 η(CN) gate does. Exercises the ASYMMETRIC
    /// `(1/3)(γ3_i q_i²) q_j` weight (both index legs) and the harmonic-mean
    /// `∂h/∂η`. Two shells share atom 0 ⇒ the same-atom onsite `h²` leg is
    /// covered; the offsite τ kernel is exponential ⇒ no image-tail concern (and
    /// positions never move here anyway).
    #[test]
    fn periodic_third_order_eta_cn_stress_matches_finite_differences() {
        use crate::formula::thirdorder::{tau3_offsite_value, tau3_onsite_value};
        use crate::periodic::{Lattice, lattice_translations_within};
        let cutoff = 30.0;
        let eta0 = [0.45, 0.62, 0.51];
        let shell_charges = [0.3, -0.2, 0.11];
        let gamma3 = [0.8, 1.1, -0.4];
        let shell_atoms = [0usize, 0usize, 1usize];
        let d_eta_dcn = [0.7, -0.4, 0.9];
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 1.4, 0.9]];
        let base_rows = [[6.5, 0.0, 0.0], [0.3, 6.5, 0.0], [-0.2, 0.4, 6.5]];
        let cn_strain: [[[f64; 3]; 3]; 2] = [
            [
                [0.11, -0.04, 0.02],
                [0.03, -0.07, 0.05],
                [-0.06, 0.08, 0.01],
            ],
            [
                [-0.05, 0.09, -0.03],
                [0.07, 0.02, -0.08],
                [0.04, -0.01, 0.06],
            ],
        ];
        let nshell = eta0.len();
        let images =
            lattice_translations_within(&Lattice::new(base_rows).unwrap(), cutoff, 6.0).unwrap();
        let virial = periodic_third_order_eta_cn_stress(
            &centers,
            &shell_charges,
            &eta0,
            &shell_atoms,
            &gamma3,
            &d_eta_dcn,
            cutoff,
            &images,
            &cn_strain,
        );

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let eta: Vec<f64> = (0..nshell)
                .map(|s| {
                    let mut e = eta0[s];
                    for a in 0..3 {
                        for b in 0..3 {
                            e += d_eta_dcn[s] * cn_strain[shell_atoms[s]][a][b] * eps[a][b];
                        }
                    }
                    e
                })
                .collect();
            let mut energy = 0.0;
            for i in 0..nshell {
                for j in 0..nshell {
                    let sum = eta[i] + eta[j];
                    let h = 2.0 * eta[i] * eta[j] / sum;
                    let same_atom = shell_atoms[i] == shell_atoms[j];
                    let mut tau = if same_atom { tau3_onsite_value(h) } else { 0.0 };
                    let base = [
                        centers[i][0] - centers[j][0],
                        centers[i][1] - centers[j][1],
                        centers[i][2] - centers[j][2],
                    ];
                    for image in &images {
                        if same_atom && image.is_home() {
                            continue;
                        }
                        let t = image.translation;
                        let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                        let r = (shifted[0] * shifted[0]
                            + shifted[1] * shifted[1]
                            + shifted[2] * shifted[2])
                            .sqrt();
                        if r <= 1.0e-12 || r > cutoff {
                            continue;
                        }
                        tau += tau3_offsite_value(r, h);
                    }
                    energy +=
                        gamma3[i] * shell_charges[i] * shell_charges[i] * shell_charges[j] * tau
                            / 3.0;
                }
            }
            energy
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "τ3 η(CN) stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// PBC Phase 7 gate: the periodic gamma2 geometry derivatives (Ewald
    /// field + short-range radial + the η chain) match central FD of the
    /// kernel matrix. The η(CN) chain is exercised with a SYNTHETIC linear
    /// response `η_s(R) = η_s + Σ_c dη_s,c ΔR_c` (the same sparse layout the
    /// production CN chain feeds in), so the whole derivative path is
    /// validated in closed form without the CN machinery.
    #[test]
    fn periodic_gamma2_derivatives_match_finite_differences() {
        use crate::molecule::Atom;
        use crate::periodic::Lattice;
        let a = 7.5;
        let gexp = 1.0;
        let base_positions = [[0.0, 0.0, 0.0], [2.1, 1.2, 0.9]];
        let base_hardness = vec![0.52, 0.61, 0.44];
        let shell_atoms = [0usize, 0, 1];
        let shell_active = [true, true, true];
        // Sparse synthetic η responses (component index, dη/dR_c).
        let eta_derivatives: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 0.013), (4, -0.008)],
            vec![(1, -0.011), (3, 0.006)],
            vec![(2, 0.009), (5, 0.007)],
        ];

        let build = |displaced: &[[f64; 3]; 2], hardness: &[f64], with_eta: bool| {
            let molecule = Molecule::new(
                vec![
                    Atom {
                        atomic_number: 8,
                        position: displaced[0],
                    },
                    Atom {
                        atomic_number: 1,
                        position: displaced[1],
                    },
                ],
                0,
            )
            .expect("molecule")
            .with_cell(Lattice::new([[a, 0.0, 0.0], [0.3, a, 0.0], [-0.2, 0.1, a]]).expect("cell"));
            build_charge_gamma2_periodic(
                molecule.cell().expect("cell"),
                &molecule,
                &shell_atoms,
                &shell_active,
                hardness,
                gexp,
                with_eta.then_some(eta_derivatives.as_slice()),
            )
            .expect("periodic gamma2")
        };

        let (_, derivatives) = build(&base_positions, &base_hardness, true);
        assert_eq!(derivatives.len(), 6);

        let step = 1.0e-6;
        for component in 0..6 {
            let atom = component / 3;
            let axis = component % 3;
            let mut plus_positions = base_positions;
            let mut minus_positions = base_positions;
            plus_positions[atom][axis] += step;
            minus_positions[atom][axis] -= step;
            // The synthetic η response moves the hardness with the geometry.
            let shifted_hardness = |sign: f64| -> Vec<f64> {
                base_hardness
                    .iter()
                    .zip(eta_derivatives.iter())
                    .map(|(&eta, sparse)| {
                        eta + sign
                            * step
                            * sparse
                                .iter()
                                .find(|(c, _)| *c == component)
                                .map(|(_, d)| *d)
                                .unwrap_or(0.0)
                    })
                    .collect()
            };
            let (gamma_plus, _) = build(&plus_positions, &shifted_hardness(1.0), false);
            let (gamma_minus, _) = build(&minus_positions, &shifted_hardness(-1.0), false);
            for i in 0..3 {
                for j in 0..3 {
                    let fd = (gamma_plus[(i, j)] - gamma_minus[(i, j)]) / (2.0 * step);
                    assert!(
                        (derivatives[component][(i, j)] - fd).abs() < 1.0e-7,
                        "periodic gamma2 derivative mismatch at component {component}, \
                         entry ({i},{j}): analytic {} vs FD {fd}",
                        derivatives[component][(i, j)]
                    );
                }
            }
        }
    }

    /// Gate 4: for a NEUTRAL charge vector the periodic gamma2 energy in a
    /// huge box reduces to the molecular kernel energy (entrywise the matrix
    /// differs by the neutral-projected lattice constant ~1/L, which cancels
    /// in the energy up to the dipole-lattice residual ~ r^2/L^3).
    #[test]
    fn periodic_gamma2_molecular_limit_energy() {
        let l = 300.0;
        let gexp = 1.0;
        let hardness = [0.4, 0.5];
        let charges = [0.3, -0.3];
        let r = 4.0;
        let boxed = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [r, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("atoms")
        .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("big box"));
        let (gamma, _) = build_charge_gamma2_periodic(
            boxed.cell().expect("cell"),
            &boxed,
            &[0, 1],
            &[true, true],
            &hardness,
            gexp,
            None,
        )
        .expect("periodic gamma2");
        let periodic_energy = shell_energy(&gamma, &charges);

        let onsite_0 = gxtb_effective_coulomb_gamma(0.0, hardness[0], hardness[0], gexp);
        let onsite_1 = gxtb_effective_coulomb_gamma(0.0, hardness[1], hardness[1], gexp);
        let offsite = gxtb_effective_coulomb_gamma(r, hardness[0], hardness[1], gexp);
        let molecular_energy = 0.5 * charges[0] * charges[0] * onsite_0
            + 0.5 * charges[1] * charges[1] * onsite_1
            + charges[0] * charges[1] * offsite;
        assert!(
            (periodic_energy - molecular_energy).abs() < 5.0e-6,
            "molecular limit: {periodic_energy} vs {molecular_energy}"
        );
    }
}

#[cfg(test)]
mod softmin_second_derivative_tests {
    use super::*;
    use crate::periodic::Lattice;

    /// A smooth, non-trivial radial kernel with analytic derivatives, so the
    /// test measures the SOFTMIN algebra rather than a kernel's own accuracy.
    fn kernel(r: f64) -> f64 {
        (-0.35 * r).exp() / r
    }
    fn kernel_d1(r: f64) -> f64 {
        -(-0.35 * r).exp() * (0.35 / r + 1.0 / (r * r))
    }
    fn kernel_d2(r: f64) -> f64 {
        (-0.35 * r).exp() * (0.1225 / r + 0.7 / (r * r) + 2.0 / (r * r * r))
    }

    fn value_at(cell: Option<&Lattice>, x: [f64; 3], tau_sq: f64) -> f64 {
        softmin_pair_kernel(cell, x, tau_sq, kernel, kernel_d1, false)
            .expect("softmin value")
            .value
    }

    /// The RAW (unsymmetrized) second derivative, so the gate can report the
    /// asymmetry as a derivation check rather than hiding it behind the
    /// symmetrization the public function applies.
    fn analytic(cell: Option<&Lattice>, x: [f64; 3], tau_sq: f64) -> [[f64; 3]; 3] {
        softmin_pair_kernel_second_derivative(cell, x, tau_sq, kernel, kernel_d1, kernel_d2)
            .expect("softmin second derivative")
    }

    fn four_corner(cell: Option<&Lattice>, x: [f64; 3], tau_sq: f64, h: f64) -> [[f64; 3]; 3] {
        let mut out = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let shift = |sa: f64, sb: f64| {
                    let mut y = x;
                    y[a] += sa * h;
                    y[b] += sb * h;
                    value_at(cell, y, tau_sq)
                };
                out[a][b] = (shift(1.0, 1.0) - shift(1.0, -1.0) - shift(-1.0, 1.0)
                    + shift(-1.0, -1.0))
                    / (4.0 * h * h);
            }
        }
        out
    }

    fn max_dev(lhs: &[[f64; 3]; 3], rhs: &[[f64; 3]; 3]) -> f64 {
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((lhs[a][b] - rhs[a][b]).abs());
            }
        }
        worst
    }

    /// MOLECULAR LIMIT (control): with no cell the weight machinery must
    /// collapse to the plain radial form `γ''ûû + γ'(I−ûû)/d`. This is not a
    /// redundant check — it is what distinguishes "the softmin algebra is
    /// right" from "the whole expression happens to match FD because the
    /// weights are near-degenerate", and it is exact, not approximate.
    #[test]
    fn softmin_second_derivative_reduces_to_the_radial_form_without_a_cell() {
        let x = [1.1, -0.7, 1.9];
        let got = analytic(None, x, 0.5);
        let d = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let u = [x[0] / d, x[1] / d, x[2] / d];
        let mut expected = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let projector = if a == b { 1.0 } else { 0.0 } - u[a] * u[b];
                expected[a][b] = kernel_d2(d) * u[a] * u[b] + kernel_d1(d) * projector / d;
            }
        }
        let dev = max_dev(&got, &expected);
        assert!(
            dev < 1.0e-12,
            "molecular limit must be the radial form exactly: dev {dev:.3e}"
        );
    }

    /// PERIODIC, AWAY FROM A TIE: one image dominates, so the weight terms are
    /// small — the easy case, and the one a wrong derivation can still pass.
    #[test]
    fn softmin_second_derivative_matches_finite_differences_away_from_a_tie() {
        let cell =
            Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.5, 0.0], [0.0, 0.0, 10.0]]).expect("cell");
        let x = [1.3, -0.8, 2.1];
        let tau_sq = 0.5;
        let dev = max_dev(
            &analytic(Some(&cell), x, tau_sq),
            &four_corner(Some(&cell), x, tau_sq, 1.0e-4),
        );
        assert!(dev < 1.0e-6, "softmin d2 vs FD away from a tie: {dev:.3e}");
    }

    /// PERIODIC, ON A TIE — the case the whole softmin construction exists for,
    /// and the one where the weight-variation terms DOMINATE. `x` sits on the
    /// face centre of a cubic cell, so two images are exactly equidistant and
    /// the weights are 1/2 each with maximal sensitivity to position. A radial
    /// `γ''ûû + γ'(I−ûû)/d` treatment is badly wrong here; that is precisely
    /// the defect the NaCl acoustic-sum-rule gate exposed in the BOCORR block.
    #[test]
    fn softmin_second_derivative_matches_finite_differences_on_an_exact_tie() {
        let a = 8.0;
        let cell = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell");
        let tau_sq = 0.5;
        // Exactly half a lattice vector along x: images at ±a/2 are degenerate.
        let x = [a / 2.0, 0.4, -0.3];
        let got = analytic(Some(&cell), x, tau_sq);
        let reference = four_corner(Some(&cell), x, tau_sq, 1.0e-4);
        let dev = max_dev(&got, &reference);
        // Non-vacuity: the tie must actually make the second derivative large,
        // otherwise the agreement below says nothing.
        let mut scale = 0.0f64;
        for row in &reference {
            for value in row {
                scale = scale.max(value.abs());
            }
        }
        assert!(
            scale > 1.0e-4,
            "tie fixture vacuous: max |d2| = {scale:.3e}"
        );

        // The absolute deviation here is ~3.9e-6 against a second derivative of
        // magnitude ~1.2, i.e. RELATIVE ~3e-6 — the size of a 4-corner FD's own
        // truncation on a kernel this curved, not an algebra error. Rather than
        // assume that, the gate MEASURES it: a derivation error is step-size
        // INDEPENDENT, so the deviation must fall as h² across the sweep.
        // (Loosening the bound without this check would have hidden a real
        // error just as effectively as it hides the truncation.)
        let coarse = max_dev(&got, &four_corner(Some(&cell), x, tau_sq, 4.0e-4));
        let fine = max_dev(&got, &four_corner(Some(&cell), x, tau_sq, 2.0e-4));
        eprintln!(
            "SOFTMIN_D2_TIE h=4e-4: {coarse:.3e}, h=2e-4: {fine:.3e}, h=1e-4: {dev:.3e} \
             (max |d2| = {scale:.3e})"
        );
        assert!(
            fine < 0.45 * coarse && dev < 0.45 * fine,
            "deviation is not falling as h^2 — that makes it a DERIVATION error, not FD \
             truncation: h=4e-4 {coarse:.3e}, h=2e-4 {fine:.3e}, h=1e-4 {dev:.3e}"
        );
        assert!(
            dev < 1.0e-5 * scale.max(1.0),
            "softmin d2 vs FD ON A TIE: {dev:.3e} relative to max |d2| = {scale:.3e}"
        );
    }
}
