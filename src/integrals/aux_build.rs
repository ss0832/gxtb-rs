// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! D4 reference tables, ACP projector overlap, distances, and MFX overlap builders.

use super::derivative_sink::{ChainKey, DerivativeFamily, DerivativeSink, MaterializeSink};
use super::*;

pub(crate) fn build_d4_reference_tables(
    view: &GxtbParameterView<'_>,
) -> Result<Vec<D4ElementReferenceTable>> {
    let refq_name = crate::diagnostics::env_value("DIAG_D4_REFQ_ARRAY")
        .unwrap_or("gxtbq")
        .to_string();
    build_d4_reference_tables_for(view, &refq_name)
}

pub(crate) fn build_d4_reference_tables_for(
    view: &GxtbParameterView<'_>,
    refq_name: &str,
) -> Result<Vec<D4ElementReferenceTable>> {
    build_d4_reference_tables_for_with_alpha_mode(view, refq_name, None)
}

pub(crate) fn build_d4_reference_tables_for_with_alpha_mode(
    view: &GxtbParameterView<'_>,
    refq_name: &str,
    alpha_zeta_mode: Option<&str>,
) -> Result<Vec<D4ElementReferenceTable>> {
    let store = view.store();
    let frequencies = store.float_array("freq")?;
    let alpha_iw = store.float_array("alphaiw")?;
    let sec_alpha_iw = store.float_array("secaiw")?;
    let refn = store.int_array("refn")?;
    let refsys = store.int_array("refsys")?;
    let refcn = store.float_array("refcn")?;
    let refcovcn = store.float_array("refcovcn")?;
    let weight_charge_name = crate::diagnostics::env_value("DIAG_D4_WEIGHT_CHARGE_ARRAY")
        .unwrap_or("refq")
        .to_string();
    let refh_name = if refq_name == "clsq" {
        "clsh"
    } else if refq_name == "dftq" {
        "dfth"
    } else if refq_name == "eeqbcq" {
        "eeqbch"
    } else if refq_name == "gffq" {
        "gffh"
    } else if refq_name == "pbcq" {
        "pbch"
    } else if refq_name == "refq" {
        "refh"
    } else if refq_name == "gxtbq" {
        "gxtbh"
    } else {
        return Err(GxtbError::InvalidInput(format!(
            "unsupported DIAG_D4_REFQ_ARRAY '{refq_name}'"
        )));
    };
    let refq = store.float_array(refq_name)?;
    let refh = store.float_array(refh_name)?;
    let hybrid_gxtbq = store.float_array("gxtbq")?;
    let hybrid_gxtbh = store.float_array("gxtbh")?;
    let ascale = store.float_array("ascale")?;
    let hcount = store.float_array("hcount")?;
    let secq_name = if refq_name == "clsq" {
        "clss"
    } else if refq_name == "dftq" {
        "dfts"
    } else if refq_name == "gffq" {
        "gffs"
    } else if refq_name == "pbcq" {
        "pbcs"
    } else {
        "secq"
    };
    let secq = store
        .float_array(secq_name)
        .or_else(|_| store.float_array("secq"))?;
    let sscale = store.float_array("sscale")?;
    let tanh_params = store.float_array("tanh_params")?;
    let weight_factors = store.float_array("weight_factors")?;
    let state_count = refcn.len();
    let states_per_element = if refn.is_empty() {
        0
    } else {
        state_count / refn.len()
    };
    if refn.is_empty() || state_count != refn.len() * states_per_element {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 reference table layout".to_string(),
            expected: "an equal number of reference-state slots per element".to_string(),
            actual: format!("{} states for {} elements", state_count, refn.len()),
        });
    }
    if refq.len() != state_count || alpha_iw.len() != state_count * frequencies.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 reference parameter arrays".to_string(),
            expected: format!(
                "{state_count} states and {} alpha grid values",
                state_count * frequencies.len()
            ),
            actual: format!("{} charges and {} alpha values", refq.len(), alpha_iw.len()),
        });
    }
    if refsys.len() != state_count
        || refcovcn.len() != state_count
        || refh.len() != state_count
        || ascale.len() != state_count
        || hcount.len() != state_count
    {
        return Err(GxtbError::DimensionMismatch {
            context: "D4Srev reference-state metadata".to_string(),
            expected: format!("{state_count} reference metadata values"),
            actual: format!(
                "{} refsys, {} refcovcn, {} refh, {} ascale, {} hcount values",
                refsys.len(),
                refcovcn.len(),
                refh.len(),
                ascale.len(),
                hcount.len()
            ),
        });
    }
    if sec_alpha_iw.len() != 17 * frequencies.len() || secq.len() != 17 || sscale.len() != 17 {
        return Err(GxtbError::DimensionMismatch {
            context: "D4Srev secondary reference alpha table".to_string(),
            expected: format!(
                "{} secaiw values, 17 secq values, and 17 sscale values",
                17 * frequencies.len()
            ),
            actual: format!(
                "{} secaiw, {} secq, and {} sscale values",
                sec_alpha_iw.len(),
                secq.len(),
                sscale.len()
            ),
        });
    }
    if tanh_params.len() != 4 * 118 || weight_factors.len() != 118 * 118 {
        return Err(GxtbError::DimensionMismatch {
            context: "D4Srev static weighting tables".to_string(),
            expected: "472 tanh parameters and 13924 weight factors".to_string(),
            actual: format!(
                "{} tanh parameters and {} weight factors",
                tanh_params.len(),
                weight_factors.len()
            ),
        });
    }

    let mut tables = Vec::new();
    for (element_index, &count) in refn.iter().enumerate() {
        if count <= 0 {
            continue;
        }
        let atomic_number = u8::try_from(element_index + 1).map_err(|_| {
            GxtbError::InvalidInput(format!("D4 atomic index {} exceeds u8", element_index + 1))
        })?;
        let count = usize::try_from(count).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "D4 reference count for Z={atomic_number} is negative: {count}"
            ))
        })?;
        let mut gaussian_counts_by_state = Vec::with_capacity(count);
        let mut cn_buckets = [0usize; 20];
        cn_buckets[0] = 1;
        for local in 0..count {
            let state_index = element_index * states_per_element + local;
            let bucket = refcn[state_index].round().clamp(0.0, 19.0) as usize;
            cn_buckets[bucket] += 1;
        }
        for local in 0..count {
            let state_index = element_index * states_per_element + local;
            let bucket = refcn[state_index].round().clamp(0.0, 19.0) as usize;
            let n = cn_buckets[bucket];
            gaussian_counts_by_state.push(n * (n + 1) / 2);
        }
        let mut pair_weight_factors = [0.0; 118];
        for partner_index in 0..118 {
            let index = if crate::diagnostics::flag("DIAG_D4_TRANSPOSE_WF") {
                partner_index + 118 * element_index
            } else {
                element_index + 118 * partner_index
            };
            pair_weight_factors[partner_index] = weight_factors[index];
        }
        let mut states = Vec::new();
        for local in 0..count {
            let state_index = element_index * states_per_element + local;
            if state_index >= state_count {
                return Err(GxtbError::DimensionMismatch {
                    context: "D4 reference table state offsets".to_string(),
                    expected: format!("state index below {state_count}"),
                    actual: format!("state index {state_index} for Z={atomic_number}"),
                });
            }
            let use_gxtb_for_actinides =
                crate::diagnostics::flag("DIAG_D4_ACTINIDE_GXTB_REF") && atomic_number >= 89;
            let state_refq = if use_gxtb_for_actinides {
                hybrid_gxtbq[state_index]
            } else {
                refq[state_index]
            };
            let state_refh = if use_gxtb_for_actinides {
                hybrid_gxtbh[state_index]
            } else {
                refh[state_index]
            };
            let grid_start = state_index * frequencies.len();
            let grid_end = grid_start + frequencies.len();
            let reference_system = refsys[state_index];
            let polarizability = if crate::diagnostics::flag("DIAG_D4_RAW_ALPHA") {
                alpha_iw[grid_start..grid_end].to_vec()
            } else if reference_system > 0 {
                let ref0 = usize::try_from(reference_system - 1).map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "D4Srev refsys for state {state_index} is out of range: {reference_system}"
                    ))
                })?;
                let sec_start = ref0 * frequencies.len();
                let sec_end = sec_start + frequencies.len();
                let sec = sec_alpha_iw.get(sec_start..sec_end).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "secaiw missing D4 secondary reference-system block {reference_system}"
                    ))
                })?;
                let ref_atomic_number = u8::try_from(reference_system).map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "D4Srev refsys for state {state_index} exceeds u8: {reference_system}"
                    ))
                })?;
                let iz = crate::formula::d4srev_effective_charge(ref_atomic_number);
                let zeta_mode = alpha_zeta_mode.map(str::to_string).unwrap_or_else(|| {
                    crate::diagnostics::env_value("DIAG_D4_ALPHA_ZETA_MODE")
                        .unwrap_or("tanh")
                        .to_string()
                });
                let zeta = match zeta_mode.as_str() {
                    "none" => 1.0,
                    "classic_gfn2" => crate::formula::d4srev_charge_zeta(
                        3.0,
                        2.0 * crate::formula::d4srev_hardness(ref_atomic_number),
                        iz,
                        state_refh + iz,
                    ),
                    "charge_secq" => crate::formula::d4srev_charge_zeta(
                        3.0,
                        2.0 * crate::formula::d4srev_hardness(ref_atomic_number),
                        secq[ref0] + iz,
                        state_refh + iz,
                    ),
                    "charge_state" => crate::formula::d4srev_charge_zeta(
                        3.0,
                        2.0 * crate::formula::d4srev_hardness(ref_atomic_number),
                        state_refq + iz,
                        state_refh + iz,
                    ),
                    "tanh_state_q" => crate::formula::d4_zeta_tanh(
                        state_refh,
                        state_refq,
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1)],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 1],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 3],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 2],
                    ),
                    "tanh" => crate::formula::d4_zeta_tanh(
                        state_refh,
                        0.0,
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1)],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 1],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 3],
                        tanh_params[4 * (usize::from(ref_atomic_number) - 1) + 2],
                    ),
                    other => {
                        return Err(GxtbError::InvalidInput(format!(
                            "unsupported DIAG_D4_ALPHA_ZETA_MODE '{other}'"
                        )));
                    }
                };
                alpha_iw[grid_start..grid_end]
                    .iter()
                    .zip(sec.iter())
                    .map(|(&alpha, &sec_alpha)| {
                        (ascale[state_index]
                            * (alpha - hcount[state_index] * sscale[ref0] * sec_alpha * zeta))
                            .max(0.0)
                    })
                    .collect()
            } else {
                vec![0.0; frequencies.len()]
            };
            let cn_width = if reference_system > 0 {
                let ref0 = usize::try_from(reference_system - 1).map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "D4Srev refsys for state {state_index} is out of range: {reference_system}"
                    ))
                })?;
                let index = element_index + 118 * ref0;
                weight_factors.get(index).copied().ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "weight_factors missing Z={atomic_number}, refsys={reference_system}"
                    ))
                })?
            } else {
                ascale.get(state_index).copied().ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "ascale missing D4 reference state {state_index}"
                    ))
                })?
            };
            let tanh_offset = element_index * 4;
            let tanh = tanh_params
                .get(tanh_offset..tanh_offset + 4)
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "tanh_params missing D4 reference-system block at offset {tanh_offset}"
                    ))
                })?;
            let weight_charge = match weight_charge_name.as_str() {
                "refq" => state_refq,
                "refh" => state_refh,
                "hcount" => hcount[state_index],
                "zero" => 0.0,
                "secq" => {
                    if reference_system > 0 {
                        let ref0 = usize::try_from(reference_system - 1).map_err(|_| {
                            GxtbError::InvalidInput(format!(
                                "D4Srev refsys for state {state_index} is out of range: {reference_system}"
                            ))
                        })?;
                        secq[ref0]
                    } else {
                        state_refq
                    }
                }
                other => {
                    return Err(GxtbError::InvalidInput(format!(
                        "unsupported DIAG_D4_WEIGHT_CHARGE_ARRAY '{other}'"
                    )));
                }
            };
            states.push(D4ReferenceState {
                cn: if crate::diagnostics::flag("DIAG_D4_USE_REFCN_STATE") {
                    refcn[state_index]
                } else {
                    refcovcn[state_index]
                },
                charge: weight_charge,
                polarizability,
                r4r2: view.d4_r4r2(atomic_number)?,
                weight: D4TanhParameters {
                    cn_width,
                    a0: tanh[0],
                    a1: tanh[1],
                    x0: tanh[3],
                    k: tanh[2],
                },
                gaussian_count: gaussian_counts_by_state[local],
            });
        }
        if !states.is_empty() {
            tables.push(D4ElementReferenceTable {
                atomic_number,
                effective_charge: crate::formula::d4srev_effective_charge(atomic_number),
                hardness: crate::formula::d4srev_hardness(atomic_number),
                pair_weight_factors,
                states,
            });
        }
    }
    Ok(tables)
}

/// The FLOOR (bohr) of the periodic ACP projector–AO image cutoff: the fixed
/// value before an earlier change. The NaCl 2×2×2 total energy converges to 1.4e-9 of
/// the 40-bohr fold at 30 bohr (bit-identical at 35), and the ACP, an
/// additive Fock correction, tolerates a shorter range than the band S/H0.
/// As a floor it keeps every cell whose projector–basis screen radius lies
/// inside 30 bohr on exactly its old image set.
pub(crate) const PERIODIC_ACP_CUTOFF_FLOOR: f64 = 30.0;

/// Image cutoff (bohr) for the periodic ACP projector–AO overlap fold of the
/// projectors with exponents `projector_exponents` over the basis `shells`:
/// the radius beyond which every projector–shell pair's overlap bound
/// `exp(−μ r²)`, `μ = a_p a_s/(a_p + a_s)`, lies below the 1e-16 screen
/// tolerance ([`crate::integrals::aes_build::AES_SCREEN_LN_TOL`]) plus a
/// 1-bohr margin, with [`PERIODIC_ACP_CUTOFF_FLOOR`] as its floor. `μ` grows
/// with both exponents, so the smallest projector and the smallest basis
/// exponent decide it.
///
/// A fixed 30-bohr cut inside that radius moved the PES when a
/// projector–shell image pair crossed it (the diffuse q-vSZP Na 3s/3p
/// exponent 0.026 puts the radius near 39 bohr). At the radius, a crossing
/// moves the value by at most the tolerance. The fold has no per-pair screen,
/// so a cell whose radius is inside the floor keeps its old image set bit for
/// bit. `GXTB_ACP_CUTOFF` overrides. Every ACP fold — value, derivative
/// pieces, strain, the Jet kind — calls THIS with the same projectors and
/// shells.
pub(crate) fn periodic_acp_cutoff(
    projector_exponents: impl IntoIterator<Item = f64>,
    shells: &[ShellBasis],
) -> f64 {
    let valid = |exponent: &f64| exponent.is_finite() && *exponent > 0.0;
    let projector = projector_exponents
        .into_iter()
        .filter(valid)
        .fold(f64::INFINITY, f64::min);
    let h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
    let basis = shells
        .iter()
        .flat_map(|shell| {
            if h0_basis { &shell.h0_exponents } else { &shell.exponents }
        })
        .copied()
        .filter(valid)
        .fold(f64::INFINITY, f64::min);
    let radius = if projector.is_finite() && basis.is_finite() {
        let mu = projector * basis / (projector + basis);
        (-crate::integrals::aes_build::AES_SCREEN_LN_TOL / mu).sqrt() + 1.0
    } else {
        0.0
    };
    crate::diagnostics::env_parse_or("GXTB_ACP_CUTOFF", PERIODIC_ACP_CUTOFF_FLOOR.max(radius))
}

pub(crate) struct AcpProjectorSpec {
    pub(crate) atom_index: usize,
    pub(crate) angular: usize,
    pub(crate) exponent: f64,
    pub(crate) level: f64,
}

pub(crate) fn active_acp_projectors(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Vec<AcpProjectorSpec> {
    let mut specs = Vec::new();
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        for projector0 in 0..crate::parameters::G_XTB_MAX_SHELLS {
            let Ok(projector) = view.acp_projector_for_atom(atom.atomic_number, projector0, atom_index) else {
                continue;
            };
            let Ok(angular) = usize::try_from(projector.angular_momentum) else {
                continue;
            };
            if angular > options.max_angular_momentum
                || projector.exponent <= 0.0
                || !projector.exponent.is_finite()
                || !projector.level.is_finite()
                || projector.level.abs() <= 1.0e-14
            {
                continue;
            }
            specs.push(AcpProjectorSpec {
                atom_index,
                angular,
                exponent: projector.exponent,
                level: projector.level,
            });
        }
    }
    specs
}

pub(crate) fn acp_projector_shell_overlap(
    projector: &[ContractedGaussian],
    angular: usize,
    shell: &ShellBasis,
    h0_basis: bool,
) -> Result<Matrix> {
    // The ACP uses the wavefunction basis unless the Hückel-scaled basis is
    // explicitly requested by the diagnostic setting. See the ACP derivation
    // in the supporting information of Froitzheim et al.,
    // https://doi.org/10.26434/chemrxiv-2025-bjxvt.
    let functions = if h0_basis {
        shell.h0_cartesian_functions(&shell.h0_response.coeff)
    } else {
        shell.cartesian_functions(&shell.coefficients)
    };
    let cartesian = cartesian_overlap_block(projector, &functions)?;
    let mut spherical = spherical_overlap_from_cartesian(&cartesian, angular, shell.angular_momentum)?;
    apply_acp_projector_spherical_scale(&mut spherical, angular)?;
    Ok(spherical)
}

pub(crate) fn build_acp_projector_overlap(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    include_derivatives: bool,
) -> Result<(Option<Matrix>, Option<Vec<f64>>, Option<Vec<Matrix>>)> {
    // Materialized front (design §12 (response caching and streaming (iv))): the per-projector row blocks are
    // scattered into the sink's `3N` tables by the same plain copy as before.
    let mut sink = MaterializeSink::new();
    let (base, weights) = build_acp_projector_overlap_into(
        view,
        molecule,
        shells,
        coordination_derivatives,
        options,
        include_derivatives,
        &mut sink,
        None,
    )?;
    let derivatives = if base.is_some() && include_derivatives {
        Some(sink.take(DerivativeFamily::AcpProjector))
    } else {
        None
    };
    Ok((base, weights, derivatives))
}

/// [`build_acp_projector_overlap`] returning `∂B/∂R` as the PIECES it is
/// generated in instead of the `3N` matrices it expands to.
///
/// See [`AcpProjectorDerivativePieces`]. The caller must be a route that only
/// ever TRACES against the family; anything that indexes the expansion needs
/// the other entry point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_acp_projector_overlap_pieces(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
) -> Result<(
    Option<Matrix>,
    Option<Vec<f64>>,
    Option<AcpProjectorDerivativePieces>,
)> {
    // The sink is never written to on this route: `pieces_out` being `Some`
    // diverts the expansion. It is present because the builder's one seam is
    // the sink, and giving it a second shape would be a second code path.
    let mut sink = MaterializeSink::new();
    let mut pieces = AcpProjectorDerivativePieces::default();
    let (base, weights) = build_acp_projector_overlap_into(
        view,
        molecule,
        shells,
        coordination_derivatives,
        options,
        true,
        &mut sink,
        Some(&mut pieces),
    )?;
    let has_base = base.is_some();
    Ok((base, weights, has_base.then_some(pieces)))
}

/// One AO shell's contribution to one projector's `∂B/∂R`, kept as the FEW
/// blocks it is actually made of instead of the `3N` matrices it expands into.
///
/// See [`AcpProjectorDerivativePieces`] for why this shape exists.
#[derive(Clone, Debug)]
pub(crate) struct AcpShellPieces {
    /// First AO column of this shell, and how many.
    ao_offset: usize,
    ao_count: usize,
    /// The atom the PROJECTOR sits on, and the atom the SHELL sits on.
    /// Equal only for a rigid (same-atom) pair, which contributes no direct
    /// derivative at all and is therefore never stored.
    projector_atom: usize,
    shell_atom: usize,
    /// `∂⟨p|μ⟩/∂A_axis`, axis-major. `None` for a same-atom pair.
    direct: Option<[Matrix; 3]>,
    /// The q-vSZP coefficient-response blocks, fixed in the component index.
    dq_block: Option<Matrix>,
    dcn_block: Option<Matrix>,
}

/// One projector's pieces, at its row offset in the global `B` matrix.
#[derive(Clone, Debug)]
pub(crate) struct AcpSpecPieces {
    row_offset: usize,
    row_count: usize,
    shells: Vec<AcpShellPieces>,
}

/// `∂B/∂R` in the form it is actually GENERATED in, rather than the form it
/// expands to (design §12 (the scaling survey)).
///
/// # Why
///
/// The ACP projector–overlap derivative is the largest `3N`-long family the
/// state carries — MEASURED at 579.6 MiB of a 96-atom run's 1439.1 MiB peak,
/// 40 %, and it grows as `O(N³)` because `nproj`, `nao` and `3N` all scale with
/// the atom count. But `build_projector_rows` writes it in two pieces, and
/// NEITHER of them needs `3N` storage:
///
///  * a DIRECT part, `±∂⟨p|μ⟩/∂A_axis`, which is non-zero for exactly the six
///    components the pair's two atoms move along; and
///  * a RESPONSE part, `s_dq(c)·B_dq + s_dcn(c)·B_dcn`, in which the two blocks
///    do NOT depend on the component at all — the component enters only through
///    two SCALARS. It is an outer product of rank two.
///
/// design §12 (response caching and streaming (iv)) rejected atom-major staging because "the q-vSZP basis
/// response makes every pair contribute to every component — an atom-major pass
/// is `N×` the work". The first half is true. The second does not follow from
/// it, because a rank-2 dependence is replayed by scaling a stored block, not
/// by recomputing an integral. The integrals are still evaluated exactly once.
///
/// Storage is `5·nproj·nao` against the expansion's `3N·nproj·nao` — a factor of
/// `0.6·nat`, i.e. 58× at 96 atoms and 600× at a thousand.
///
/// # Why it is BIT-IDENTICAL and not merely close
///
/// `write_spec_block` (private) replays the original scatter in the original
/// order: shells in shell order, and within a shell the direct part before the
/// response part, each in row-major. For a FIXED component that is exactly the
/// sequence of `+=` the expanded builder performed into that component's
/// matrix, so the matrix it reconstructs is equal on the bit. Both the
/// materialized route and the contracted one go through this one function, so
/// they cannot drift apart.
///
/// The zero-scalar skip is reproduced deliberately rather than folded away:
/// `-0.0 + 0.0` is `+0.0`, so adding a zero term is not the same as not adding
/// it.
///
/// # Scope
///
/// MOLECULAR only. Under a cell the direct and response blocks are emitted once
/// per lattice image and scattered image by image; pre-accumulating them here
/// would regroup that sum, so a periodic build stores no pieces and the
/// materialized family remains its only route.
#[derive(Clone, Debug, Default)]
pub struct AcpProjectorDerivativePieces {
    nao: usize,
    natoms: usize,
    total_rows: usize,
    max_row_count: usize,
    specs: Vec<AcpSpecPieces>,
    /// The two chain-scalar tables the replay needs, CARRIED rather than
    /// re-fetched. `GeneratedScfState::scc_options` exists because a consumer
    /// that re-derived one of these picked a different variant than the density
    /// was converged under; the same trap applies here, so the pieces own the
    /// exact tables their blocks were built against.
    charge_derivatives: Option<Vec<Vec<[f64; 3]>>>,
    coordination_derivatives: Vec<Vec<[f64; 3]>>,
}

impl AcpProjectorDerivativePieces {
    /// Rows of the global `B` matrix these pieces cover.
    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    /// AO columns.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Bytes the pieces hold, for the memory census.
    pub fn stored_bytes(&self) -> usize {
        self.specs
            .iter()
            .map(|spec| {
                spec.shells
                    .iter()
                    .map(|shell| {
                        let block = spec.row_count * shell.ao_count;
                        let blocks = if shell.direct.is_some() { 3 } else { 0 }
                            + usize::from(shell.dq_block.is_some())
                            + usize::from(shell.dcn_block.is_some());
                        blocks * block * std::mem::size_of::<f64>()
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Rebuild ONE projector's `row_count × nao` derivative block for one
    /// Cartesian component, in the expanded builder's exact `+=` order.
    fn write_spec_block(
        &self,
        spec: &AcpSpecPieces,
        moved_atom: usize,
        axis: usize,
        out: &mut Matrix,
    ) {
        out.fill(0.0);
        for shell in &spec.shells {
            if let Some(direct) = &shell.direct {
                // `+` on the projector's atom, `−` on the shell's; the two are
                // distinct wherever `direct` exists. `x − v` and `x + (−v)` are
                // the same f64, so the sign is carried rather than branched on
                // inside the element loop.
                let sign = if moved_atom == shell.projector_atom {
                    1.0
                } else if moved_atom == shell.shell_atom {
                    -1.0
                } else {
                    0.0
                };
                if sign != 0.0 {
                    let block = &direct[axis];
                    for row in 0..spec.row_count {
                        for col in 0..shell.ao_count {
                            out[(row, shell.ao_offset + col)] += sign * block[(row, col)];
                        }
                    }
                }
            }
            let mut add_scaled = |block: &Option<Matrix>, scalar: f64| {
                if let Some(block) = block
                    && scalar != 0.0
                {
                    for row in 0..spec.row_count {
                        for col in 0..shell.ao_count {
                            out[(row, shell.ao_offset + col)] += scalar * block[(row, col)];
                        }
                    }
                }
            };
            add_scaled(
                &shell.dq_block,
                super::basis::response_scalar_dq_for_atom(
                    shell.shell_atom,
                    moved_atom,
                    axis,
                    self.charge_derivatives.as_deref(),
                ),
            );
            add_scaled(
                &shell.dcn_block,
                super::basis::response_scalar_dcn_for_atom(
                    shell.shell_atom,
                    moved_atom,
                    axis,
                    &self.coordination_derivatives,
                ),
            );
        }
    }

    /// `trace(adjoint, ∂B_c)` for every adjoint and every component, without
    /// ever holding a `3N`-long family.
    ///
    /// The sum is accumulated in ASCENDING ROW ORDER across projectors into one
    /// running scalar per adjoint, which is the same sequence of additions
    /// `Matrix::trace_product` performs on the expanded matrix — the projectors'
    /// row bands are disjoint and ascend with the enumeration, so band-by-band
    /// IS row-major.
    pub(crate) fn contract(&self, adjoints: &[&Matrix]) -> Result<Vec<Vec<f64>>> {
        for adjoint in adjoints {
            if adjoint.nrows() != self.total_rows || adjoint.ncols() != self.nao {
                return Err(GxtbError::DimensionMismatch {
                    context: "ACP projector derivative contraction".to_string(),
                    expected: format!("{}x{}", self.total_rows, self.nao),
                    actual: format!("{}x{}", adjoint.nrows(), adjoint.ncols()),
                });
            }
        }
        let ncomp = 3 * self.natoms;
        let mut out = vec![vec![0.0f64; ncomp]; adjoints.len()];
        // Projectors OUTSIDE, components inside: each component's accumulator
        // then receives its row bands in ascending row order, which is the
        // order `trace_product` walks the expanded matrix in. One buffer per
        // projector rather than one per (projector, component).
        for spec in &self.specs {
            let mut block = Matrix::zeros(spec.row_count, self.nao);
            for component in 0..ncomp {
                self.write_spec_block(spec, component / 3, component % 3, &mut block);
                for (slot, adjoint) in adjoints.iter().enumerate() {
                    let accumulator = &mut out[slot][component];
                    for row in 0..spec.row_count {
                        for col in 0..self.nao {
                            *accumulator +=
                                adjoint[(spec.row_offset + row, col)] * block[(row, col)];
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Expand a run of projector `specs`, built against THIS header (the
    /// tables and dimensions it carries), into `sink` as the `3N` blocks the
    /// family used to be, in the order given.
    ///
    /// This is the materialized route, produced by the SAME replay the
    /// contracted route uses, which is what makes the two bit-identical by
    /// construction rather than by a comparison that could be forgotten. The
    /// builder expands each finished chunk of projectors this way, so the
    /// pieces of every projector never coexist (design §12 (the scaling survey)); consecutive
    /// runs in enumeration order give the sink the one `add_block` sequence
    /// the whole-family expansion gave it.
    fn materialize_specs_into(&self, specs: &[AcpSpecPieces], sink: &mut dyn DerivativeSink) {
        for spec in specs {
            let mut block = Matrix::zeros(spec.row_count, self.nao);
            for component in 0..(3 * self.natoms) {
                self.write_spec_block(spec, component / 3, component % 3, &mut block);
                sink.add_block(
                    DerivativeFamily::AcpProjector,
                    component,
                    spec.row_offset,
                    0,
                    &block,
                    false,
                );
            }
        }
    }

    /// The CONTRACTING counterpart of [`Self::materialize_specs_into`]: every
    /// piece goes to the sink ONCE — a direct block on the components it
    /// touches (with `write_spec_block`'s sign rule: `+` on the projector's
    /// atom, `−` on the shell's where the two differ), a response block as a
    /// chain block scaled by the `dq/dR` or `dCN/dR` row of the shell's atom.
    /// The component expansion `write_spec_block` performs never happens
    /// (`derivative_sink` module docs); the caller resolves the chains.
    fn emit_specs_as_chains(&self, specs: &[AcpSpecPieces], sink: &mut dyn DerivativeSink) {
        for spec in specs {
            for shell in &spec.shells {
                if let Some(direct) = &shell.direct {
                    for (axis, block) in direct.iter().enumerate() {
                        sink.add_block(
                            DerivativeFamily::AcpProjector,
                            3 * shell.projector_atom + axis,
                            spec.row_offset,
                            shell.ao_offset,
                            block,
                            false,
                        );
                        if shell.shell_atom != shell.projector_atom {
                            sink.add_block(
                                DerivativeFamily::AcpProjector,
                                3 * shell.shell_atom + axis,
                                spec.row_offset,
                                shell.ao_offset,
                                &block.scaled(-1.0),
                                false,
                            );
                        }
                    }
                }
                if let (Some(block), Some(rows)) =
                    (&shell.dq_block, self.charge_derivatives.as_deref())
                {
                    sink.add_chain_block(
                        DerivativeFamily::AcpProjector,
                        spec.row_offset,
                        shell.ao_offset,
                        block,
                        false,
                        ChainKey::Charge(shell.shell_atom),
                        &rows[shell.shell_atom],
                    );
                }
                if let Some(block) = &shell.dcn_block {
                    sink.add_chain_block(
                        DerivativeFamily::AcpProjector,
                        spec.row_offset,
                        shell.ao_offset,
                        block,
                        false,
                        ChainKey::Coordination(shell.shell_atom),
                        &self.coordination_derivatives[shell.shell_atom],
                    );
                }
            }
        }
    }
}

/// [`build_acp_projector_overlap`] with `∂B/∂R` delivered to `sink` as
/// `projector rows × AO` blocks (`DerivativeFamily::AcpProjector`, one block
/// per projector at its row offset).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_acp_projector_overlap_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
    pieces_out: Option<&mut AcpProjectorDerivativePieces>,
) -> Result<(Option<Matrix>, Option<Vec<f64>>)> {
    build_acp_projector_overlap_into_budgeted(
        view,
        molecule,
        shells,
        coordination_derivatives,
        options,
        include_derivatives,
        sink,
        pieces_out,
        super::PAIR_BATCH_BUDGET_BYTES,
    )
}

/// [`build_acp_projector_overlap_into`] with the staging budget of its
/// projector chunks explicit (the production value is
/// [`super::PAIR_BATCH_BUDGET_BYTES`]); the chunking is a memory bound only,
/// so every budget gives the same blocks in the same order
/// (`the_chunked_acp_expansion_is_the_whole_family_bit_for_bit`).
#[allow(clippy::too_many_arguments)]
fn build_acp_projector_overlap_into_budgeted(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    include_derivatives: bool,
    sink: &mut dyn DerivativeSink,
    pieces_out: Option<&mut AcpProjectorDerivativePieces>,
    budget_bytes: usize,
) -> Result<(Option<Matrix>, Option<Vec<f64>>)> {
    let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    // One work item per active ACP projector; the per-projector row blocks are
    // independent, so they are computed in parallel and assembled in order.
    let specs = active_acp_projectors(view, molecule, options);
    let use_h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");

    // Periodic (Γ-point BvK) fold of the projector–AO overlap; derivatives
    // fold over the same images (PBC Phase 7, unified path below). The image
    // range is the projector–basis screen radius with a 30-bohr floor
    // ([`periodic_acp_cutoff`]); it is set independently of the band overlap.
    let acp_cutoff = periodic_acp_cutoff(specs.iter().map(|spec| spec.exponent), shells);
    let periodic_images = match molecule.cell() {
        Some(cell) => {
            let images = crate::periodic::lattice_translations_within(
                cell,
                acp_cutoff,
                crate::periodic::pair_margin(cell, molecule.atoms()),
            )?;
            Some((cell.clone(), images))
        }
        None => None,
    };

    // Test-only A/B switch, read once on the caller thread (the row builder
    // below runs on rayon workers).
    #[cfg(test)]
    let separate_passes = FORCE_SEPARATE_ACP_PASSES.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let separate_passes = false;
    let build_projector_rows =
        |spec: &AcpProjectorSpec| -> Result<(Matrix, Option<Vec<AcpShellPieces>>)> {
            let atom_index = spec.atom_index;
            let angular = spec.angular;
            let projector_functions =
                projector_cartesian_functions(positions[atom_index], angular, spec.exponent, 1.0);
            // The same projector as a shell side for the tabulated kernels: one
            // primitive, coefficient 1, on the atom.
            let projector_center = positions[atom_index];
            let projector_exponent = [spec.exponent];
            let projector_coefficient = [1.0];
            let row_count = spherical_shell_size(angular);
            let mut row_block = Matrix::zeros(row_count, nao);

            // The pieces `∂B/∂R` is GENERATED in, one entry per (shell, image) in
            // iteration order, instead of the `3N` matrices it expands into. See
            // `AcpProjectorDerivativePieces`; the expansion is replayed from these.
            let mut row_pieces = if include_derivatives {
                Some(Vec::<AcpShellPieces>::new())
            } else {
                None
            };

            for shell in shells {
                if let Some(pieces) = &mut row_pieces {
                    // Unified molecular/periodic derivative path (PBC Phase 7):
                    // one entry per lattice image (molecules get the single home
                    // image, which reproduces the old path bit-identically).
                    let image_translations: Vec<(bool, [f64; 3])> = match &periodic_images {
                        Some((_, images)) => images
                            .iter()
                            .map(|image| (image.is_home(), image.translation))
                            .collect(),
                        None => vec![(true, [0.0; 3])],
                    };
                    // The q-vSZP basis-coefficient response of the SCF wavefunction
                    // basis (its CN/charge dependence) must be differentiated over the
                    // SAME basis that builds the base ACP projector overlap. The default
                    // base uses the regular q-vSZP basis (`cartesian_functions` over the
                    // unscaled exponents with `shell.response.dcoeff`); `ACP_H0BASIS`
                    // uses the H0-scaled-exponent basis. Previously this response term
                    // wrongly evaluated the regular-basis coefficient derivative over the
                    // H0-scaled exponents, which made analytic ACP forces disagree with
                    // finite differences by ~2e-2 (the dominant water gradient error).
                    let skip_response = crate::diagnostics::flag("DIAG_ACP_NO_RESPONSE");
                    let (dq_vector, dcn_vector) = if use_h0_basis {
                        (
                            shell.h0_response.dcoeff_dq.as_slice(),
                            shell.h0_response.dcoeff_dcn.as_slice(),
                        )
                    } else {
                        (
                            shell.response.dcoeff_dq.as_slice(),
                            shell.response.dcoeff_dcn.as_slice(),
                        )
                    };
                    let have_dq = options.initial_charge_derivatives.is_some();
                    let want_dq = !skip_response && have_dq && dq_vector.iter().any(|v| *v != 0.0);
                    let want_dcn = !skip_response && dcn_vector.iter().any(|v| *v != 0.0);

                    let mut shifted = shell.clone();
                    for &(is_home, t) in &image_translations {
                        shifted.center = [
                            shell.center[0] + t[0],
                            shell.center[1] + t[1],
                            shell.center[2] + t[2],
                        ];
                        let distance = {
                            let dx = positions[atom_index][0] - shifted.center[0];
                            let dy = positions[atom_index][1] - shifted.center[1];
                            let dz = positions[atom_index][2] - shifted.center[2];
                            (dx * dx + dy * dy + dz * dz).sqrt()
                        };
                        if !is_home && distance > acp_cutoff {
                            continue;
                        }
                        // The image shell's exponents and base coefficients, as
                        // `cartesian_functions` / `h0_cartesian_functions` take them.
                        let (image_exponents, image_coefficients) = if use_h0_basis {
                            (&shifted.h0_exponents, &shifted.h0_response.coeff)
                        } else {
                            (&shifted.exponents, &shifted.coefficients)
                        };
                        // The response coefficient pairs of this shell.
                        let mut sets: Vec<(&[f64], &[f64])> = Vec::with_capacity(2);
                        if want_dq {
                            sets.push((&projector_coefficient, dq_vector));
                        }
                        if want_dcn {
                            sets.push((&projector_coefficient, dcn_vector));
                        }
                        // Value, ∂/∂(projector centre) and the response values of
                        // every Cartesian pair from ONE tabulated pass
                        // (`overlap_grad_blocks_shells_sets`: each block bit for bit
                        // what the value+gradient kernel and the multi-set value
                        // kernel return); `separate_passes` restores the two.
                        let (
                            cartesian,
                            [cartesian_dx, cartesian_dy, cartesian_dz],
                            response_blocks,
                        ) = if separate_passes {
                            let (value, gradient) = shell_overlap_block_derivs_wrt_a(
                                (
                                    (angular, projector_center, &projector_exponent),
                                    &projector_coefficient,
                                ),
                                (shell_side(&shifted, image_exponents), image_coefficients),
                            )?;
                            let responses = if sets.is_empty() {
                                Vec::new()
                            } else {
                                cartesian_overlap_blocks_sets(
                                    (angular, projector_center, &projector_exponent),
                                    shell_side(&shifted, image_exponents),
                                    &sets,
                                )?
                            };
                            (value, gradient, responses)
                        } else {
                            let projector = crate::formula::overlap::ShellFunctions {
                                angular_momentum: angular,
                                center: projector_center,
                                exponents: &projector_exponent,
                                coefficients: &projector_coefficient,
                            };
                            let image = crate::formula::overlap::ShellFunctions {
                                angular_momentum: shifted.angular_momentum,
                                center: shifted.center,
                                exponents: image_exponents,
                                coefficients: image_coefficients,
                            };
                            let (value, gradient, extra) =
                                crate::formula::overlap::overlap_grad_blocks_shells_sets(
                                    &projector, &image, &sets,
                                )?;
                            (
                                nested_block_matrix(&value),
                                [
                                    nested_block_matrix(&gradient[0]),
                                    nested_block_matrix(&gradient[1]),
                                    nested_block_matrix(&gradient[2]),
                                ],
                                extra
                                    .iter()
                                    .map(|block| nested_block_matrix(block))
                                    .collect(),
                            )
                        };

                        let mut spherical = spherical_overlap_from_cartesian(
                            &cartesian,
                            angular,
                            shell.angular_momentum,
                        )?;
                        let mut spherical_dx = spherical_overlap_from_cartesian(
                            &cartesian_dx,
                            angular,
                            shell.angular_momentum,
                        )?;
                        let mut spherical_dy = spherical_overlap_from_cartesian(
                            &cartesian_dy,
                            angular,
                            shell.angular_momentum,
                        )?;
                        let mut spherical_dz = spherical_overlap_from_cartesian(
                            &cartesian_dz,
                            angular,
                            shell.angular_momentum,
                        )?;
                        apply_acp_projector_spherical_scale(&mut spherical, angular)?;
                        apply_acp_projector_spherical_scale(&mut spherical_dx, angular)?;
                        apply_acp_projector_spherical_scale(&mut spherical_dy, angular)?;
                        apply_acp_projector_spherical_scale(&mut spherical_dz, angular)?;

                        for row in 0..row_count {
                            for col in 0..shell.ao_count {
                                row_block[(row, shell.ao_offset + col)] += spherical[(row, col)];
                            }
                        }

                        let atom_a = atom_index;
                        let atom_b = shell.atom_index;

                        // Same-atom pairs (projector and shell on one atom) move
                        // rigidly — the derivative is EXACTLY zero even at T≠0, so
                        // the direct blocks are simply absent rather than stored as
                        // zeros.
                        let direct = (atom_a != atom_b).then_some([
                            spherical_dx,
                            spherical_dy,
                            spherical_dz,
                        ]);

                        // Coefficient-response blocks for THIS image geometry.
                        // They are LINEAR in two fixed vectors and do not depend on
                        // the component at all: the component enters only through
                        // the two chain SCALARS, which is the rank-2 structure the
                        // whole cache rests on.
                        let (dq_block, dcn_block) = if want_dq || want_dcn {
                            // The response sets of the pass above, in `sets`
                            // order (each block bit for bit the per-function
                            // `cartesian_overlap_block` of `projector_functions` ×
                            // the response functions).
                            let mut blocks = response_blocks.into_iter();
                            let mut finish = |wanted: bool| -> Result<Option<Matrix>> {
                                if !wanted {
                                    return Ok(None);
                                }
                                let response_cartesian = blocks.next().ok_or_else(|| {
                                    GxtbError::InvalidInput("ACP response block count".to_string())
                                })?;
                                let mut response_spherical = spherical_overlap_from_cartesian(
                                    &response_cartesian,
                                    angular,
                                    shell.angular_momentum,
                                )?;
                                apply_acp_projector_spherical_scale(
                                    &mut response_spherical,
                                    angular,
                                )?;
                                Ok(Some(response_spherical))
                            };
                            let dq_block = finish(want_dq)?;
                            (dq_block, finish(want_dcn)?)
                        } else {
                            (None, None)
                        };

                        if direct.is_some() || dq_block.is_some() || dcn_block.is_some() {
                            pieces.push(AcpShellPieces {
                                ao_offset: shell.ao_offset,
                                ao_count: shell.ao_count,
                                projector_atom: atom_a,
                                shell_atom: atom_b,
                                direct,
                                dq_block,
                                dcn_block,
                            });
                        }
                    }
                } else if let Some((_, images)) = &periodic_images {
                    // Γ-point BvK folding (periodic/THEORY.md §6): the projector–AO
                    // overlap is Gaussian-decaying, so `B_Γ[p,μ] = Σ_T ⟨p,0|μ,T⟩`
                    // accumulates the SAME per-pair block over shifted AO shells.
                    let mut shifted = shell.clone();
                    for image in images {
                        let t = image.translation;
                        shifted.center = [
                            shell.center[0] + t[0],
                            shell.center[1] + t[1],
                            shell.center[2] + t[2],
                        ];
                        let distance = {
                            let dx = positions[atom_index][0] - shifted.center[0];
                            let dy = positions[atom_index][1] - shifted.center[1];
                            let dz = positions[atom_index][2] - shifted.center[2];
                            (dx * dx + dy * dy + dz * dz).sqrt()
                        };
                        if !image.is_home() && distance > acp_cutoff {
                            continue;
                        }
                        let spherical = acp_projector_shell_overlap(
                            &projector_functions, angular, &shifted, use_h0_basis,
                        )?;
                        for row in 0..row_count {
                            for col in 0..shell.ao_count {
                                row_block[(row, shell.ao_offset + col)] += spherical[(row, col)];
                            }
                        }
                    }
                } else {
                    let spherical = acp_projector_shell_overlap(
                        &projector_functions, angular, shell, use_h0_basis,
                    )?;
                    for row in 0..row_count {
                        for col in 0..shell.ao_count {
                            row_block[(row, shell.ao_offset + col)] = spherical[(row, col)];
                        }
                    }
                }
            }
            Ok((row_block, row_pieces))
        };

    if specs.is_empty() {
        return Ok((None, None));
    }

    // design §12 (response caching and streaming (iv)): the per-projector row blocks are SCATTERED into the
    // final buffers as each parallel chunk finishes, instead of being collected
    // whole and copied afterwards.
    //
    // The former shape staged every projector's `3N × row_count × nao`
    // derivative set in `derivs_rows` and only then filled `out_derivs`, so at
    // the copy point TWO complete `3N · nproj · nao` families were live. That
    // family is the largest single derivative buffer the state carries — the
    // ACP projector count is ~6·nao on the water fixtures, i.e. **6×** the
    // `3N·nao²` unit that every other family costs (137 MiB of the state's 278
    // MiB at 63 atoms / nao 126) — so the duplicate was the biggest item in the
    // gradient's peak resident set.
    //
    // The row offsets are known from `specs` alone (`spherical_shell_size` of
    // each projector's angular momentum, in the same enumeration order), so the
    // destination of every block is fixed before any block exists. Each scatter
    // is the same plain `=` copy of the same value into the same cell as
    // before; only the moment of the copy moved, so the buffers are
    // bit-identical, not merely equal. Live staging is now one chunk (16
    // projectors) instead of all of them.
    let total_rows = specs
        .iter()
        .map(|spec| spherical_shell_size(spec.angular))
        .sum::<usize>();
    let mut out_base = Matrix::zeros(total_rows, nao);
    // The sink is only told the family's shape when the family is actually
    // going to be EXPANDED into it. DO NOT hoist this back out of the branch.
    //
    // `MaterializeSink::reserve` is `vec![Matrix::zeros(rows, cols); 3N]`, and
    // `vec![elem; n]` CLONES the element `n − 1` times — every clone allocates
    // and memcpys, so the reservation TOUCHES EVERY PAGE. It is not the cheap
    // virtual reservation the name suggests, and reserving on the pieces route
    // therefore paid, in full, exactly the memory that route exists to avoid.
    // This was found by measurement: the pieces route saved far less than the
    // family's size, and the reservation was why.
    let expanding = pieces_out.is_none();
    if include_derivatives && expanding {
        sink.reserve(
            DerivativeFamily::AcpProjector,
            total_rows,
            nao,
            3 * molecule.len(),
        )?;
    }
    let mut weights = Vec::with_capacity(total_rows);
    let mut pieces = AcpProjectorDerivativePieces {
        nao,
        natoms: molecule.len(),
        total_rows,
        max_row_count: 0,
        specs: Vec::new(),
        charge_derivatives: options.initial_charge_derivatives.clone(),
        coordination_derivatives: coordination_derivatives.to_vec(),
    };
    {
        use rayon::prelude::*;
        let mut offset = 0usize;
        // The transient ONE projector spec stages: its `rows x nao` base
        // block plus, when derivatives are on, its `rows x 3N x nao` set.
        // Budgeted rather than fixed at 16 specs, which was 26.7 % barrier on
        // a loop that is 48.6 % of a DEFAULT 192-atom run.
        let rows_per_spec = specs
            .iter()
            .map(|spec| spherical_shell_size(spec.angular))
            .max()
            .unwrap_or(1);
        // The transient ONE projector stages: its `rows x nao` base block plus,
        // when derivatives are on, the PIECES `∂B/∂R` is generated in — at most
        // three direct blocks and two response blocks per (shell, image), i.e.
        // `5 x rows x nao` in total across the shells, because each shell owns a
        // disjoint column range. That is a constant, where the expansion this
        // replaced staged `3N x rows x nao` and made the budget scale with the
        // atom count.
        //
        // Under a cell the pieces are kept per (shell, IMAGE): up to five
        // blocks for every lattice image within the ACP cutoff, so the
        // per-projector transient scales with the image count too. Budgeting
        // it as one image made the whole family a single chunk (design §12 (the scaling survey):
        // 61 `nao²` matrices of pieces at the streamed-gradient peak at 128
        // atoms), which the chunked expansion below now bounds.
        let images_per_shell = periodic_images
            .as_ref()
            .map_or(1, |(_, images)| images.len().max(1));
        let blocks_per_spec = if include_derivatives {
            1 + 5 * images_per_shell
        } else {
            1
        };
        let per_spec = rows_per_spec
            .saturating_mul(blocks_per_spec)
            .saturating_mul(nao)
            .saturating_mul(std::mem::size_of::<f64>());
        let chunk_size = (budget_bytes / per_spec.max(1)).max(1);
        for chunk in specs.chunks(chunk_size) {
            let rows_scope = crate::profiler::profile_scope("acp.rows");
            let results = chunk
                .par_iter()
                .map(&build_projector_rows)
                .collect::<Result<Vec<_>>>()?;
            drop(rows_scope);
            for (spec, (row_block, row_pieces)) in chunk.iter().zip(results) {
                weights.extend(std::iter::repeat_n(
                    spec.level,
                    spherical_shell_size(spec.angular),
                ));
                for row in 0..row_block.nrows() {
                    for col in 0..nao {
                        out_base[(offset + row, col)] = row_block[(row, col)];
                    }
                }
                if let Some(shell_pieces) = row_pieces {
                    pieces.max_row_count = pieces.max_row_count.max(row_block.nrows());
                    pieces.specs.push(AcpSpecPieces {
                        row_offset: offset,
                        row_count: row_block.nrows(),
                        shells: shell_pieces,
                    });
                }
                offset += row_block.nrows();
            }
            // Expanding into the sink: this chunk's pieces go now, in
            // enumeration order, and are dropped — the sink receives the same
            // `add_block` sequence the whole-family expansion below gave it.
            if include_derivatives && expanding {
                let _scope = crate::profiler::profile_scope("acp.materialize");
                let chunk_specs = std::mem::take(&mut pieces.specs);
                if sink.contracts() {
                    pieces.emit_specs_as_chains(&chunk_specs, sink);
                } else {
                    pieces.materialize_specs_into(&chunk_specs, sink);
                }
            }
        }
    }
    if include_derivatives && expanding && sink.contracts() {
        sink.resolve_chains();
    }

    // Either hand the pieces to the caller, or — already done chunk by chunk
    // above — expand them into the sink as the `3N` blocks the family used to
    // be. Both go through the SAME replay (`write_spec_block`), so the
    // expanded family is bit-identical to what the in-line scatter produced
    // and cannot drift from the contracted route.
    if include_derivatives && let Some(slot) = pieces_out {
        *slot = pieces;
    }

    Ok((Some(out_base), Some(weights)))
}

pub(crate) fn apply_acp_projector_spherical_scale(
    _matrix: &mut Matrix,
    _angular: usize,
) -> Result<()> {
    // The spherical projector transform is already metric-orthonormal. The old
    // d-row sqrt(1.5) factor was a compensation for the former Cartesian d
    // normalization bug and double-counts after the projector-basis fix.
    Ok(())
}

/// The 9 folded strain matrices `∂B_Γ/∂ε_αβ` (index `3α+β`) of the periodic ACP
/// projector–AO overlap `B_Γ[p,μ] = Σ_T ⟨p@atom_a | μ@T⟩` — the strain sibling of
/// [`build_acp_projector_overlap`]'s Cartesian derivatives, with the SAME
/// projector enumeration + row layout so the ACP adjoint contracts row-for-row.
/// Each projector–AO block strains as `∂⟨p|μ⟩/∂ε_αβ = (∂⟨p|μ⟩/∂A_α)·δ_β`
/// (`A` = projector center, `δ = A − (shell.center + T)`; the AO-center leg is
/// `−∂/∂A` by translation invariance, hence the single `δ` fold). ★Same-atom HOME
/// pairs are rigid (`δ=0 ⇒ 0`), but same-atom IMAGE pairs are KEPT (`δ=−T` scales —
/// the self-image rule, unlike the Cartesian derivative which drops all same-atom
/// pairs). The coefficient response uses the same basis as the ACP energy,
/// either regular q-vSZP or `ACP_H0BASIS`, with the shared `dq_EEQ/dε` and
/// `dcn_qvszp/dε` chains. `None` if no active projectors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_acp_projector_overlap_strain_derivatives(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<Option<Vec<Matrix>>> {
    use crate::formula::{overlap_grad_cgto, spherical_overlap_from_cartesian};
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    // q_strain comes from the stress path even when the Cartesian derivative
    // buffer is disabled. Its coefficient response follows the value basis.
    let specs = active_acp_projectors(view, molecule, options);
    let use_h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
    if specs.is_empty() {
        return Ok(None);
    }
    // The image set of the value fold (`build_acp_projector_overlap`): the same
    // projectors and shells give the same cutoff.
    let acp_cutoff = periodic_acp_cutoff(specs.iter().map(|spec| spec.exponent), shells);
    let image_translations: Vec<(bool, [f64; 3])> = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            acp_cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?
        .iter()
        .map(|im| (im.is_home(), im.translation))
        .collect(),
        None => vec![(true, [0.0; 3])],
    };
    let total_rows: usize = specs.iter().map(|s| spherical_shell_size(s.angular)).sum();
    let row_counts: Vec<usize> = specs
        .iter()
        .map(|s| spherical_shell_size(s.angular))
        .collect();
    use rayon::prelude::*;
    // Each projector spec fills a DISJOINT row block of the 9 outputs (independent of
    // every other spec's rows), so build the per-spec blocks in parallel and stack them
    // in spec order — the heavy per-(spec, shell, image) projector–AO overlap gradients
    // are the cost.
    let spec_blocks: Vec<[Matrix; 9]> = specs
        .par_iter()
        .zip(row_counts.par_iter())
        .map(|(spec, &row_count)| -> Result<[Matrix; 9]> {
            let atom_a = spec.atom_index;
            let angular = spec.angular;
            let projector_functions =
                projector_cartesian_functions(positions[atom_a], angular, spec.exponent, 1.0);
            let mut block: [Matrix; 9] = std::array::from_fn(|_| Matrix::zeros(row_count, nao));
            for shell in shells {
                let atom_b = shell.atom_index;
                let (dcn_vector, dq_vector) = if use_h0_basis {
                    (&shell.h0_response.dcoeff_dcn, &shell.h0_response.dcoeff_dq)
                } else {
                    (&shell.response.dcoeff_dcn, &shell.response.dcoeff_dq)
                };
                let want_dq = dq_vector.iter().any(|v| *v != 0.0);
                let want_dcn = dcn_vector.iter().any(|v| *v != 0.0);
                let mut shifted = shell.clone();
                for &(is_home, t) in &image_translations {
                    shifted.center = [
                        shell.center[0] + t[0],
                        shell.center[1] + t[1],
                        shell.center[2] + t[2],
                    ];
                    let delta = [
                        positions[atom_a][0] - shifted.center[0],
                        positions[atom_a][1] - shifted.center[1],
                        positions[atom_a][2] - shifted.center[2],
                    ];
                    let distance =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    if !is_home && distance > acp_cutoff {
                        continue;
                    }
                    let image_functions = if use_h0_basis {
                        shifted.h0_cartesian_functions(&shifted.h0_response.coeff)
                    } else {
                        shifted.cartesian_functions(&shifted.coefficients)
                    };
                    let mut cd = [
                        Matrix::zeros(projector_functions.len(), image_functions.len()),
                        Matrix::zeros(projector_functions.len(), image_functions.len()),
                        Matrix::zeros(projector_functions.len(), image_functions.len()),
                    ];
                    for i in 0..projector_functions.len() {
                        for j in 0..image_functions.len() {
                            let grad =
                                overlap_grad_cgto(&projector_functions[i], &image_functions[j])?;
                            cd[0][(i, j)] = grad.d_center_a[0];
                            cd[1][(i, j)] = grad.d_center_a[1];
                            cd[2][(i, j)] = grad.d_center_a[2];
                        }
                    }
                    let sph = [
                        spherical_overlap_from_cartesian(&cd[0], angular, shell.angular_momentum)?,
                        spherical_overlap_from_cartesian(&cd[1], angular, shell.angular_momentum)?,
                        spherical_overlap_from_cartesian(&cd[2], angular, shell.angular_momentum)?,
                    ];
                    for row in 0..row_count {
                        for col in 0..shell.ao_count {
                            for (alpha, sph_a) in sph.iter().enumerate() {
                                let d = sph_a[(row, col)];
                                if d == 0.0 {
                                    continue;
                                }
                                for beta in 0..3 {
                                    block[3 * alpha + beta][(row, shell.ao_offset + col)] +=
                                        d * delta[beta];
                                }
                            }
                        }
                    }
                    if want_dq || want_dcn {
                        let build_response = |vector: &[f64]| -> Result<Matrix> {
                            let rf = if use_h0_basis {
                                shifted.h0_cartesian_functions(vector)
                            } else {
                                shifted.cartesian_functions(vector)
                            };
                            let rc = cartesian_overlap_block(&projector_functions, &rf)?;
                            spherical_overlap_from_cartesian(&rc, angular, shell.angular_momentum)
                        };
                        let dq_block = if want_dq {
                            Some(build_response(dq_vector)?)
                        } else {
                            None
                        };
                        let dcn_block = if want_dcn {
                            Some(build_response(dcn_vector)?)
                        } else {
                            None
                        };
                        for row in 0..row_count {
                            for col in 0..shell.ao_count {
                                for alpha in 0..3 {
                                    for beta in 0..3 {
                                        let mut add = 0.0;
                                        if let Some(b) = &dq_block {
                                            add += b[(row, col)] * q_strain[atom_b][alpha][beta];
                                        }
                                        if let Some(b) = &dcn_block {
                                            add += b[(row, col)] * cn_strain[atom_b][alpha][beta];
                                        }
                                        block[3 * alpha + beta][(row, shell.ao_offset + col)] +=
                                            add;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(block)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut out: Vec<Matrix> = (0..9).map(|_| Matrix::zeros(total_rows, nao)).collect();
    let mut row_offset = 0usize;
    for (block, &row_count) in spec_blocks.iter().zip(row_counts.iter()) {
        for (c, out_c) in out.iter_mut().enumerate() {
            for row in 0..row_count {
                for col in 0..nao {
                    out_c[(row_offset + row, col)] = block[c][(row, col)];
                }
            }
        }
        row_offset += row_count;
    }
    Ok(Some(out))
}

pub(crate) fn projector_cartesian_functions(
    center: [f64; 3],
    angular_momentum: usize,
    exponent: f64,
    coefficient: f64,
) -> Vec<ContractedGaussian> {
    cartesian_angular_tuples(angular_momentum)
        .into_iter()
        .map(|angular| ContractedGaussian {
            center,
            primitives: vec![CartesianGaussianPrimitive {
                exponent,
                coefficient,
                angular,
            }],
        })
        .collect()
}

pub(crate) fn shell_distance(left: &ShellBasis, right: &ShellBasis) -> f64 {
    let delta = [
        left.center[0] - right.center[0],
        left.center[1] - right.center[1],
        left.center[2] - right.center[2],
    ];
    delta.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// The home-cell interatomic distance matrix `r_ij` (bohr). Its derivatives
/// are [`crate::formula::PairDistanceDerivatives`] (one unit vector per pair;
/// design §12 (response caching and streaming (iv)) increment 3 retired the `3N` dense `nat×nat` table this
/// function used to return alongside).
pub(crate) fn build_interatomic_distances(molecule: &Molecule) -> Matrix {
    let nat = molecule.len();
    let mut distances = Matrix::zeros(nat, nat);

    for i in 0..nat {
        for j in (i + 1)..nat {
            let ri = molecule.atoms()[i].position;
            let rj = molecule.atoms()[j].position;
            let delta = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            distances[(i, j)] = r;
            distances[(j, i)] = r;
        }
    }

    distances
}

pub(crate) fn build_shell_level_derivatives(
    nat: usize,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
) -> Vec<Vec<f64>> {
    let mut derivatives = vec![vec![0.0; shells.len()]; 3 * nat];
    for moved_atom in 0..nat {
        for axis in 0..3 {
            let component = 3 * moved_atom + axis;
            for (shell_index, shell) in shells.iter().enumerate() {
                derivatives[component][shell_index] = shell.shell_level_derivative_factor
                    * coordination_derivatives[shell.atom_index][moved_atom][axis];
            }
        }
    }
    derivatives
}

impl ShellBasis {
    pub(crate) fn cartesian_functions(&self, coefficients: &[f64]) -> Vec<ContractedGaussian> {
        contracted_functions(
            self.angular_momentum,
            self.center,
            &self.exponents,
            coefficients,
        )
    }

    /// Contracted functions over the H0-scaled exponents (EHT overlap basis).
    pub(crate) fn h0_cartesian_functions(&self, coefficients: &[f64]) -> Vec<ContractedGaussian> {
        contracted_functions(
            self.angular_momentum,
            self.center,
            &self.h0_exponents,
            coefficients,
        )
    }

    /// The shell as the tabulated shell-pair kernels read it: the functions
    /// `cartesian_functions(coefficients)` builds, over the same exponents.
    pub(crate) fn shell_functions<'a>(
        &'a self,
        coefficients: &'a [f64],
    ) -> crate::formula::overlap::ShellFunctions<'a, f64> {
        crate::formula::overlap::ShellFunctions {
            angular_momentum: self.angular_momentum,
            center: self.center,
            exponents: &self.exponents,
            coefficients,
        }
    }
}

pub(crate) fn contracted_functions(
    angular_momentum: usize,
    center: [f64; 3],
    exponents: &[f64],
    coefficients: &[f64],
) -> Vec<ContractedGaussian> {
    cartesian_angular_tuples(angular_momentum)
        .into_iter()
        .map(|angular| ContractedGaussian {
            center,
            primitives: exponents
                .iter()
                .zip(coefficients.iter())
                .map(|(&exponent, &coefficient)| CartesianGaussianPrimitive {
                    exponent,
                    coefficient,
                    angular,
                })
                .collect(),
        })
        .collect()
}

pub(crate) fn build_mfx_post_hadamard_scale(
    view: &GxtbParameterView<'_>,
    shell_basis: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Matrix> {
    let n = ao_shell.len();
    let mut scale = Matrix::zeros(n, n);
    for i in 0..n {
        let shell_i = &shell_basis[ao_shell[i]];
        let scale_i = required_finite_parameter(
            "pg_fock_kq / MFX post-Hadamard shell scale",
            view.charge_exchange_fraction_scaling(shell_i.angular_momentum)?,
        )?;
        for j in 0..n {
            let shell_j = &shell_basis[ao_shell[j]];
            let scale_j = required_finite_parameter(
                "pg_fock_kq / MFX post-Hadamard shell scale",
                view.charge_exchange_fraction_scaling(shell_j.angular_momentum)?,
            )?;
            scale[(i, j)] = scale_i * scale_j;
        }
    }
    Ok(scale)
}

pub(crate) fn build_mfx_overlap(
    overlap: &Matrix,
    view: &GxtbParameterView<'_>,
    shell_basis: &[ShellBasis],
    ao_shell: &[usize],
    legacy_overlap_scaling: bool,
) -> Result<Matrix> {
    if legacy_overlap_scaling {
        return build_legacy_scaled_mfx_overlap(overlap, view, shell_basis, ao_shell);
    }

    // The exchange-Fock build first contracts the ordinary basis overlap and
    // only afterwards applies the exchange scaling tables through shell- and
    // atom-pair Hadamard stages.  Folding `pa_fock_cscale` or `pg_fock_offdiag_l`
    // into S here is not algebraically equivalent because S enters the MFX kernel
    // twice.  Keep the scaling tables outside this core MFX overlap.
    Ok(overlap.clone())
}

pub(crate) fn scale_mfx_overlap_derivatives(
    derivatives: &[Matrix],
    view: &GxtbParameterView<'_>,
    shell_basis: &[ShellBasis],
    ao_shell: &[usize],
    legacy_overlap_scaling: bool,
) -> Result<Vec<Matrix>> {
    if legacy_overlap_scaling {
        return scale_legacy_mfx_overlap_derivatives(derivatives, view, shell_basis, ao_shell);
    }
    Ok(derivatives.to_vec())
}

pub(crate) fn build_legacy_scaled_mfx_overlap(
    overlap: &Matrix,
    view: &GxtbParameterView<'_>,
    shell_basis: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Matrix> {
    let n = overlap.nrows();
    let mut out = overlap.clone();
    for i in 0..n {
        let z_i = shell_basis[ao_shell[i]].atomic_number;
        let c_i = view.fock_cscale(z_i)?;
        let l_i = shell_basis[ao_shell[i]].angular_momentum;
        let offdiag_i = view.offdiagonal_exchange_scaling(l_i)?;
        for j in 0..n {
            let z_j = shell_basis[ao_shell[j]].atomic_number;
            let c_j = view.fock_cscale(z_j)?;
            let l_j = shell_basis[ao_shell[j]].angular_momentum;
            let offdiag_j = view.offdiagonal_exchange_scaling(l_j)?;

            // Analysis-only legacy Rust path.  This pre-scales the overlap
            // before it enters the four-index MFX contraction and is not the
            // reference call/dataflow.
            let c_factor = (c_i * c_j).abs().sqrt();
            let mut offdiag_factor = 1.0;
            if i != j {
                offdiag_factor = (offdiag_i * offdiag_j).sqrt();
            }
            out[(i, j)] *= c_factor * offdiag_factor;
        }
    }
    Ok(out)
}

pub(crate) fn scale_legacy_mfx_overlap_derivatives(
    derivatives: &[Matrix],
    view: &GxtbParameterView<'_>,
    shell_basis: &[ShellBasis],
    ao_shell: &[usize],
) -> Result<Vec<Matrix>> {
    let mut out = Vec::with_capacity(derivatives.len());
    for deriv in derivatives {
        let n = deriv.nrows();
        let mut scaled = deriv.clone();
        for i in 0..n {
            let z_i = shell_basis[ao_shell[i]].atomic_number;
            let c_i = view.fock_cscale(z_i)?;
            let l_i = shell_basis[ao_shell[i]].angular_momentum;
            let offdiag_i = view.offdiagonal_exchange_scaling(l_i)?;
            for j in 0..n {
                let z_j = shell_basis[ao_shell[j]].atomic_number;
                let c_j = view.fock_cscale(z_j)?;
                let l_j = shell_basis[ao_shell[j]].angular_momentum;
                let offdiag_j = view.offdiagonal_exchange_scaling(l_j)?;

                let c_factor = (c_i * c_j).abs().sqrt();
                let mut offdiag_factor = 1.0;
                if i != j {
                    offdiag_factor = (offdiag_i * offdiag_j).sqrt();
                }
                scaled[(i, j)] *= c_factor * offdiag_factor;
            }
        }
        out.push(scaled);
    }
    Ok(out)
}
pub(crate) fn cartesian_overlap_block_derivs_wrt_a(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
) -> Result<(Matrix, [Matrix; 3])> {
    let mut block = Matrix::zeros(left_functions.len(), right_functions.len());
    let mut d_block = [
        Matrix::zeros(left_functions.len(), right_functions.len()),
        Matrix::zeros(left_functions.len(), right_functions.len()),
        Matrix::zeros(left_functions.len(), right_functions.len()),
    ];
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            let grad = crate::formula::overlap::overlap_grad_cgto(left, right)?;
            block[(i, j)] = grad.overlap;
            for axis in 0..3 {
                d_block[axis][(i, j)] = grad.d_center_a[axis];
            }
        }
    }
    Ok((block, d_block))
}

/// [`cartesian_overlap_block_derivs_wrt_a`] of `contracted_functions(l,
/// center, exponents, coefficients)` on both sides, through the tabulated
/// shell-pair kernel (`formula::overlap::overlap_grad_blocks_shells`, bit for
/// bit the per-function `overlap_grad_cgto`).
pub(crate) fn shell_overlap_block_derivs_wrt_a(
    left: (ShellSide<'_>, &[f64]),
    right: (ShellSide<'_>, &[f64]),
) -> Result<(Matrix, [Matrix; 3])> {
    fn shell<'a>(
        ((angular_momentum, center, exponents), coefficients): (ShellSide<'a>, &'a [f64]),
    ) -> crate::formula::overlap::ShellFunctions<'a, f64> {
        crate::formula::overlap::ShellFunctions {
            angular_momentum,
            center,
            exponents,
            coefficients,
        }
    }
    let (value, gradient) =
        crate::formula::overlap::overlap_grad_blocks_shells(&shell(left), &shell(right))?;
    Ok((
        nested_block_matrix(&value),
        [
            nested_block_matrix(&gradient[0]),
            nested_block_matrix(&gradient[1]),
            nested_block_matrix(&gradient[2]),
        ],
    ))
}

pub(crate) fn raw_spherical_block_derivs_wrt_a(
    left: &ShellBasis,
    right: &ShellBasis,
) -> Result<(Matrix, [Matrix; 3])> {
    let (cartesian, d_cartesian) = shell_overlap_block_derivs_wrt_a(
        (shell_side(left, &left.exponents), &left.coefficients),
        (shell_side(right, &right.exponents), &right.coefficients),
    )?;
    let sph = crate::formula::diatomic::spherical_overlap_from_cartesian(
        &cartesian,
        left.angular_momentum,
        right.angular_momentum,
    )?;
    let d_sph = [
        crate::formula::diatomic::spherical_overlap_from_cartesian(
            &d_cartesian[0],
            left.angular_momentum,
            right.angular_momentum,
        )?,
        crate::formula::diatomic::spherical_overlap_from_cartesian(
            &d_cartesian[1],
            left.angular_momentum,
            right.angular_momentum,
        )?,
        crate::formula::diatomic::spherical_overlap_from_cartesian(
            &d_cartesian[2],
            left.angular_momentum,
            right.angular_momentum,
        )?,
    ];
    Ok((sph, d_sph))
}

pub(crate) fn scaled_spherical_block_derivs_wrt_a(
    left: &ShellBasis,
    right: &ShellBasis,
    scales: DiatomicChannelScales,
) -> Result<(Matrix, [Matrix; 3])> {
    let (cartesian, d_cartesian) = shell_overlap_block_derivs_wrt_a(
        (
            shell_side(left, &left.h0_exponents),
            &left.h0_response.coeff,
        ),
        (
            shell_side(right, &right.h0_exponents),
            &right.h0_response.coeff,
        ),
    )?;
    scaled_spherical_derivs_from_cartesian(left, right, &cartesian, &d_cartesian, scales)
}

/// The finish of [`scaled_spherical_block_derivs_wrt_a`] for a Cartesian
/// value block and its centre-`A` derivatives built by any route. Offsite, the
/// derivative of the diatomic-frame block is NOT the frame applied to the
/// Cartesian derivative: the frame turns with the bond, and
/// `diatomic_frame_scaled_overlap_derivs` carries that term.
pub(crate) fn scaled_spherical_derivs_from_cartesian(
    left: &ShellBasis,
    right: &ShellBasis,
    cartesian: &Matrix,
    d_cartesian: &[Matrix; 3],
    scales: DiatomicChannelScales,
) -> Result<(Matrix, [Matrix; 3])> {
    // Onsite = same atom AND coincident centers, mirroring the value builder
    // `scaled_spherical_block_from_functions`: a PERIODIC IMAGE of the same atom
    // keeps its atom_index but sits at a shifted center and MUST take the
    // diatomic-scaled branch. The Cartesian force path only calls this for
    // DIFFERENT atoms, so the old atom_index-only guard was latent; the periodic
    // band STRESS contracts the SAME-atom self-image scaled derivative, which
    // must match the (scaled) value there.
    let coincident = {
        let dx = left.center[0] - right.center[0];
        let dy = left.center[1] - right.center[1];
        let dz = left.center[2] - right.center[2];
        dx * dx + dy * dy + dz * dz < 1.0e-20
    };
    if left.atom_index == right.atom_index && coincident {
        let sph = crate::formula::diatomic::spherical_overlap_from_cartesian(
            cartesian,
            left.angular_momentum,
            right.angular_momentum,
        )?;
        let d_sph = [
            crate::formula::diatomic::spherical_overlap_from_cartesian(
                &d_cartesian[0],
                left.angular_momentum,
                right.angular_momentum,
            )?,
            crate::formula::diatomic::spherical_overlap_from_cartesian(
                &d_cartesian[1],
                left.angular_momentum,
                right.angular_momentum,
            )?,
            crate::formula::diatomic::spherical_overlap_from_cartesian(
                &d_cartesian[2],
                left.angular_momentum,
                right.angular_momentum,
            )?,
        ];
        Ok((sph, d_sph))
    } else {
        let pair_scales = pair_diatomic_scales(left, right, scales);
        let bond = [
            left.center[0] - right.center[0],
            left.center[1] - right.center[1],
            left.center[2] - right.center[2],
        ];
        crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs(
            cartesian,
            d_cartesian,
            left.angular_momentum,
            right.angular_momentum,
            bond,
            pair_scales,
        )
    }
}

// Test-only A/B switch of the ACP row builder: `true` restores the separate
// value+gradient and response passes.
#[cfg(test)]
std::thread_local! {
    static FORCE_SEPARATE_ACP_PASSES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// design §12 (the scaling survey): the chunked expansion of the ACP projector pieces.
#[cfg(test)]
mod chunk_gates {
    use super::*;
    use crate::integrals::derivative_sink::ContractSink;
    use crate::molecule::Atom;

    /// The builder's `∂B/∂R` at two staging budgets — one projector per
    /// chunk, and every projector in one chunk (the former whole-family
    /// expansion) — into a materializing and a contracting sink.
    fn expansions(molecule: &Molecule) -> Vec<(String, Vec<f64>)> {
        let calculator = crate::calculator::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calculator
            .generate_scf_state(molecule, options)
            .expect("scf state");
        let view = calculator
            .parameters()
            .gxtb_with_shifts(generated.electronic_state.nn_shift_view());
        let shells = &generated.scc_potential.shells;
        let dcn = &generated.coordination.basis_derivatives;
        let scc_options = &generated.scc_options;
        let components = 3 * molecule.len();
        let mut out = Vec::new();
        let mut rows = 0usize;
        let mut nao = 0usize;
        for (label, budget) in [
            ("one chunk", usize::MAX),
            ("one projector per chunk", 1usize),
        ] {
            let mut sink = MaterializeSink::new();
            let (base, _) = build_acp_projector_overlap_into_budgeted(
                &view,
                molecule,
                shells,
                dcn,
                scc_options,
                true,
                &mut sink,
                None,
                budget,
            )
            .expect("materialized ACP family");
            let base = base.expect("ACP projectors present");
            rows = base.nrows();
            nao = base.ncols();
            let tables = sink.take(DerivativeFamily::AcpProjector);
            assert_eq!(tables.len(), components, "{label}: components");
            let words: Vec<f64> = base
                .data()
                .iter()
                .copied()
                .chain(tables.iter().flat_map(|m| m.data().iter().copied()))
                .collect();
            out.push((format!("materialized, {label}"), words));
        }
        // A non-symmetric, dense adjoint: every element of every block counts.
        let mut adjoint = Matrix::zeros(rows, nao);
        for i in 0..rows {
            for j in 0..nao {
                adjoint[(i, j)] = 0.3 + 0.017 * i as f64 - 0.011 * j as f64;
            }
        }
        for (label, budget) in [
            ("one chunk", usize::MAX),
            ("one projector per chunk", 1usize),
        ] {
            let mut sink = ContractSink::new();
            sink.register(DerivativeFamily::AcpProjector, adjoint.clone(), components);
            build_acp_projector_overlap_into_budgeted(
                &view,
                molecule,
                shells,
                dcn,
                scc_options,
                true,
                &mut sink,
                None,
                budget,
            )
            .expect("contracted ACP family");
            let outputs = sink.finish();
            out.push((format!("contracted, {label}"), outputs.concat()));
        }
        out
    }

    fn assert_pairwise_identical(system: &str, expansions: &[(String, Vec<f64>)]) {
        for pair in expansions.chunks(2) {
            let (label_a, a) = &pair[0];
            let (label_b, b) = &pair[1];
            assert_eq!(a.len(), b.len(), "{system}: {label_a} vs {label_b}");
            for (k, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{system}: {label_a} vs {label_b}, word {k}: {x:e} vs {y:e}"
                );
            }
            assert!(
                a.iter().any(|v| *v != 0.0),
                "{system}: {label_a} is all zero"
            );
        }
    }

    /// The ACP family with the fused projector pass against the separate
    /// value+gradient and response passes, BIT FOR BIT: the base matrix and
    /// every word of the materialized and contracted `∂B/∂R` (real SCF
    /// drivers, so the charge and CN responses are live), on water, on
    /// cisplatin (d shells) and on the NaCl cell (pieces per image).
    #[test]
    fn the_fused_acp_pass_is_the_separate_passes_bit_for_bit() {
        fn with_separate<T>(f: impl FnOnce() -> T) -> T {
            struct Restore(bool);
            impl Drop for Restore {
                fn drop(&mut self) {
                    FORCE_SEPARATE_ACP_PASSES.with(|flag| flag.set(self.0));
                }
            }
            let _restore = Restore(FORCE_SEPARATE_ACP_PASSES.with(|flag| flag.replace(true)));
            f()
        }
        let h = 0.5 * 10.658_6;
        let cell = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.2, h - 0.1, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        let water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.1, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water");
        let cisplatin = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/cisplatin.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("cisplatin");
        for (system, molecule) in [
            ("water", water),
            ("cisplatin", cisplatin),
            ("NaCl cell", cell),
        ] {
            let separate = with_separate(|| expansions(&molecule));
            let fused = expansions(&molecule);
            assert_eq!(separate.len(), fused.len(), "{system}");
            for ((label, a), (_, b)) in separate.iter().zip(fused.iter()) {
                assert_eq!(a.len(), b.len(), "{system}: {label}");
                for (k, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{system}: {label}, word {k}: separate {x:e} vs fused {y:e}"
                    );
                }
                assert!(a.iter().any(|v| *v != 0.0), "{system}: {label} is all zero");
            }
        }
    }

    /// Same-binary production cost of the fused ACP pass: `GE_XYZ` molecule,
    /// default streamed E+G, median of three per mode (one warmup), no
    /// profiler. Energies must agree to the bit.
    #[test]
    #[ignore = "isolated release benchmark; fixed Rayon threads"]
    fn acp_fused_production_cost() {
        use std::hint::black_box;
        use std::time::Instant;
        let path = std::env::var("GE_XYZ")
            .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
        let molecule =
            Molecule::from_xyz_file(&path, crate::molecule::CoordinateUnit::Angstrom).unwrap();
        let calculator = crate::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").unwrap(),
        );
        let options = GeneratedScfOptions::default();
        let median = |run: &mut dyn FnMut() -> f64| {
            run();
            let mut times: Vec<_> = (0..3).map(|_| run()).collect();
            times.sort_by(f64::total_cmp);
            times[1]
        };
        let timed = |separate: bool| {
            struct Restore(bool);
            impl Drop for Restore {
                fn drop(&mut self) {
                    FORCE_SEPARATE_ACP_PASSES.with(|flag| flag.set(self.0));
                }
            }
            let _restore = Restore(FORCE_SEPARATE_ACP_PASSES.with(|flag| flag.replace(separate)));
            let t = Instant::now();
            let result = black_box(
                crate::streamed_gradient(&calculator, &molecule, options.clone()).unwrap(),
            );
            (t.elapsed().as_secs_f64(), result.0.energy.total())
        };
        let mut before_energy = 0.0;
        let before = median(&mut || {
            let (t, e) = timed(true);
            before_energy = e;
            t
        });
        let mut after_energy = 0.0;
        let after = median(&mut || {
            let (t, e) = timed(false);
            after_energy = e;
            t
        });
        assert_eq!(
            before_energy.to_bits(),
            after_energy.to_bits(),
            "the energy moved"
        );
        println!(
            "GE_CONFIG xyz={path} atoms={} threads={} repeats=3",
            molecule.len(),
            rayon::current_num_threads(),
        );
        println!("GE_CSV gxtb_separate_s,gxtb_fused_s,reduction_percent");
        println!(
            "GE_CSV {before:.9},{after:.9},{:.4}",
            100.0 * (before - after) / before
        );
    }

    /// ZERO-MOVED-BITS gate: expanding the pieces one projector chunk at a
    /// time gives the whole-family expansion in every word, materialized and
    /// contracted, on a periodic cell (pieces per lattice image) and on a
    /// molecule.
    #[test]
    fn the_chunked_acp_expansion_is_the_whole_family_bit_for_bit() {
        let h = 0.5 * 10.658_6;
        let cell = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.2, h - 0.1, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        assert_pairwise_identical("NaCl cell", &expansions(&cell));
        let water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.1, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water");
        assert_pairwise_identical("water", &expansions(&water));
    }
}
