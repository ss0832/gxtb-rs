// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The broken-symmetry exchange coupling `J` between two spin sites (stage
//! Broken-symmetry exchange coupling; theory §28, written before this code).
//!
//! `H_spin = −2 J Ŝ_A·Ŝ_B` with local spins `S_A`, `S_B`. Two unrestricted
//! SCF determinants at ONE geometry: the HIGH-SPIN one at `M_s = S_A + S_B`
//! (the molecule as requested) and the BROKEN-SYMMETRY one at
//! `M_s = |S_A − S_B|` whose smaller site's spin is flipped, started from the
//! HS spin densities with that site's diagonal AO block exchanged between the
//! channels (a hint, `GeneratedScfOptions::initial_spin_density`). With
//! `ΔE = E_BS − E_HS`:
//!
//! ```text
//!   J_Yamaguchi = ΔE / (⟨Ŝ²⟩_HS − ⟨Ŝ²⟩_BS)         (the headline; both limits)
//!   J_Noodleman = ΔE / (4 S_A S_B)                   (weak overlap, localized BS)
//!   J_Bencini   = ΔE / (4 S_A S_B + 2 S_min)         (strong overlap, BS = pure S_min)
//! ```
//!
//! with `S_min = min(S_A, S_B)`. The Mulliken site spin populations
//! `ρ_X = Σ_{μ∈X} [(P^α − P^β)S]_μμ` assign the local spins when the caller
//! does not state them and VERIFY the BS determinant afterwards: a BS SCF
//! that lost the flipped site's spin (strong overlap) is reported as
//! `localized = false`, where `J_Yamaguchi` is the Bencini-limit value and
//! `J_Noodleman` does not apply (theory §28.3's collapse identity).
//!
//! The number is an INTERPRETATION of two energies of the g-xTB functional,
//! whose spin dependence is the mean-field on-site spin polarization and the
//! per-spin unified exchange (theory §28.7) — the same status the spin-spiral
//! `J(q)` of [`super::noncollinear::heisenberg_exchange`] has. A periodic
//! cell is refused (periodic broken-symmetry exchange).

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// `1 Eh` in `cm⁻¹` (the crate's one conversion, `anharmonic::vpt2`).
pub const BROKEN_SYMMETRY_HARTREE_TO_CM: f64 = crate::anharmonic::vpt2::HARTREE_TO_CM;

/// The convention every surface prints beside the numbers.
pub const BROKEN_SYMMETRY_CONVENTION: &str = "H = -2 J S_A.S_B (J < 0 antiferromagnetic)";

/// A site population is accepted as `n` unpaired electrons when it lies
/// within this distance of `n` (theory §28.5).
const SITE_COUNT_TOLERANCE: f64 = 0.35;

/// The BS determinant counts as broken-symmetry when the flipped site holds
/// at least this fraction of its count with the opposite sign, and the kept
/// site this fraction with its own (theory §28.5).
const LOCALIZED_FRACTION: f64 = 0.25;

/// What the caller asks for: the two sites (0-based atom indices) and,
/// optionally, their unpaired-electron counts `(n_A, n_B)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BrokenSymmetryRequest {
    /// The atoms of site `A`.
    pub site_a: Vec<usize>,
    /// The atoms of site `B`.
    pub site_b: Vec<usize>,
    /// `(n_A, n_B)`: `None` reads them off the HS spin populations.
    pub unpaired: Option<(u32, u32)>,
}

/// One of the two determinants.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinDeterminant {
    /// `2 M_s + 1` of the SCF.
    pub multiplicity: u8,
    /// The total energy (Eh).
    pub energy: f64,
    /// `⟨Ŝ²⟩` (theory §28.4).
    pub spin_squared: f64,
    /// The Mulliken spin populations `[ρ_A, ρ_B]`.
    pub site_spin: [f64; 2],
}

/// The broken-symmetry exchange coupling and everything it was read from.
#[derive(Clone, Debug, PartialEq)]
pub struct BrokenSymmetryExchange {
    /// The atoms of site `A` (0-based).
    pub site_a: Vec<usize>,
    /// The atoms of site `B` (0-based).
    pub site_b: Vec<usize>,
    /// `(n_A, n_B)`, the unpaired electrons of each site.
    pub unpaired: (u32, u32),
    /// Where `unpaired` came from: `"request"` or `"high-spin populations"`.
    pub unpaired_source: &'static str,
    /// The site whose spin the BS determinant flips: `0` = `A`, `1` = `B`.
    pub flipped_site: usize,
    /// The high-spin determinant.
    pub high_spin: SpinDeterminant,
    /// The broken-symmetry determinant.
    pub broken_symmetry: SpinDeterminant,
    /// `true` when the BS SCF kept the flip (theory §28.5).
    pub localized: bool,
    /// `J` by the Yamaguchi mapping (Eh).
    pub j_yamaguchi: f64,
    /// `J` by the Noodleman (weak-overlap) mapping (Eh); meaningful only
    /// when `localized`.
    pub j_noodleman: f64,
    /// `J` by the Bencini/Ginsberg (strong-overlap) mapping (Eh).
    pub j_bencini: f64,
    /// [`BROKEN_SYMMETRY_CONVENTION`].
    pub convention: &'static str,
    /// Statements the caller must see (a collapsed BS, the model scope).
    pub warnings: Vec<String>,
}

impl BrokenSymmetryExchange {
    /// `J_Yamaguchi` in `cm⁻¹`.
    pub fn j_yamaguchi_cm(&self) -> f64 {
        self.j_yamaguchi * BROKEN_SYMMETRY_HARTREE_TO_CM
    }
}

/// `⟨Ŝ²⟩` of an unrestricted state (theory §28.4), `None` for a restricted
/// one (no spin densities) or a state without its overlap:
///
/// ```text
///   S_z² + ½(N_α + N_β) − Tr(P^αSP^βS) + ¼[N_α + N_β − Tr(P^αSP^αS) − Tr(P^βSP^βS)]
/// ```
///
/// The last term is the number variance of the independent-particle thermal
/// ensemble and vanishes for an integer-occupied determinant. This is the
/// value `--uhf` prints as `<S**2>`.
pub fn spin_squared(state: &ElectronicState) -> Result<Option<f64>> {
    let (Some(alpha), Some(beta), Some(overlap)) =
        (&state.alpha_density, &state.beta_density, &state.overlap)
    else {
        return Ok(None);
    };
    let a = alpha.mul(overlap)?;
    let b = beta.mul(overlap)?;
    let trace = |m: &Matrix| (0..m.nrows()).map(|i| m[(i, i)]).sum::<f64>();
    let pair_trace = |x: &Matrix, y: &Matrix| {
        (0..x.nrows())
            .flat_map(|i| (0..x.nrows()).map(move |j| x[(i, j)] * y[(j, i)]))
            .sum::<f64>()
    };
    let na = trace(&a);
    let nb = trace(&b);
    let sz = 0.5 * (na - nb);
    let variance = na + nb - pair_trace(&a, &a) - pair_trace(&b, &b);
    Ok(Some(
        sz * sz + 0.5 * (na + nb) - pair_trace(&a, &b) + 0.25 * variance,
    ))
}

/// Apply the [Yamaguchi et al. spin projection](https://doi.org/10.1016/0009-2614(88)80378-6).
fn spin_projected_exchange(energy_gap: f64, high_spin_s2: f64, broken_s2: f64) -> Result<f64> {
    const MIN_SPIN_SEPARATION: f64 = 1.0e-6;
    let gap = high_spin_s2 - broken_s2;
    if !(gap.is_finite() && gap > MIN_SPIN_SEPARATION) {
        return Err(GxtbError::InvalidInput(format!(
            "broken-symmetry exchange: the Yamaguchi mapping needs a resolved positive \
             <S^2>_HS - <S^2>_BS separation greater than {MIN_SPIN_SEPARATION:.1e}, got {gap:.9e}"
        )));
    }
    Ok(energy_gap / gap)
}

/// The atom of every AO of `generated`.
fn ao_atoms(generated: &GeneratedScfState) -> Vec<usize> {
    let potential = &generated.scc_potential;
    potential
        .ao_shell
        .iter()
        .map(|&shell| potential.shell_atoms[shell])
        .collect()
}

/// The Mulliken spin population of each site (theory §28.5).
fn site_spin_populations(generated: &GeneratedScfState, sites: [&[usize]; 2]) -> Result<[f64; 2]> {
    let state = &generated.electronic_state;
    let (Some(alpha), Some(beta)) = (&state.alpha_density, &state.beta_density) else {
        return Err(GxtbError::InvalidInput(
            "broken-symmetry exchange: the SCF state carries no spin densities (a restricted \
             state has no site spin)"
                .to_string(),
        ));
    };
    let mut spin = alpha.clone();
    spin.add_scaled_assign(beta, -1.0)?;
    let product = spin.mul(&generated.scc_potential.overlap)?;
    let atoms = ao_atoms(generated);
    let mut populations = [0.0; 2];
    for (mu, &atom) in atoms.iter().enumerate() {
        for (slot, site) in sites.iter().enumerate() {
            if site.contains(&atom) {
                populations[slot] += product[(mu, mu)];
            }
        }
    }
    Ok(populations)
}

/// The BS guess (theory §28.6): the HS spin densities with the flipped
/// site's diagonal AO block exchanged between the channels and the blocks
/// that couple it to the rest set to the spin average.
fn flipped_guess(generated: &GeneratedScfState, flipped: &[usize]) -> Result<(Matrix, Matrix)> {
    let state = &generated.electronic_state;
    let (Some(alpha), Some(beta)) = (&state.alpha_density, &state.beta_density) else {
        return Err(GxtbError::InvalidInput(
            "broken-symmetry exchange: the high-spin state carries no spin densities".to_string(),
        ));
    };
    let on_site: Vec<bool> = ao_atoms(generated)
        .iter()
        .map(|atom| flipped.contains(atom))
        .collect();
    flipped_density_blocks(alpha, beta, &on_site)
}

fn flipped_density_blocks(alpha: &Matrix, beta: &Matrix, on_site: &[bool]) -> Result<(Matrix, Matrix)> {
    let n = on_site.len();
    for channel in [alpha, beta] {
        if (channel.nrows(), channel.ncols()) != (n, n) {
            return Err(GxtbError::DimensionMismatch {
                context: "broken-symmetry site spin flip".into(),
                expected: format!("{n}x{n} AO density"),
                actual: format!("{}x{}", channel.nrows(), channel.ncols()),
            });
        }
    }
    let mut guess_alpha = alpha.clone();
    let mut guess_beta = beta.clone();
    for mu in 0..n {
        for nu in 0..n {
            match (on_site[mu], on_site[nu]) {
                (true, true) => {
                    guess_alpha[(mu, nu)] = beta[(mu, nu)];
                    guess_beta[(mu, nu)] = alpha[(mu, nu)];
                }
                (true, false) | (false, true) => {
                    let average = alpha[(mu, nu)].midpoint(beta[(mu, nu)]);
                    guess_alpha[(mu, nu)] = average;
                    guess_beta[(mu, nu)] = average;
                }
                (false, false) => {}
            }
        }
    }
    Ok((guess_alpha, guess_beta))
}

fn validate_sites(molecule: &Molecule, request: &BrokenSymmetryRequest) -> Result<()> {
    let nat = molecule.len();
    for (label, site) in [("A", &request.site_a), ("B", &request.site_b)] {
        if site.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "broken-symmetry exchange: site {label} is empty"
            )));
        }
        if let Some(&atom) = site.iter().find(|&&atom| atom >= nat) {
            return Err(GxtbError::InvalidInput(format!(
                "broken-symmetry exchange: site {label} names atom {} but the molecule has {nat} \
                 atoms",
                atom + 1
            )));
        }
    }
    if let Some(&atom) = request
        .site_a
        .iter()
        .find(|atom| request.site_b.contains(atom))
    {
        return Err(GxtbError::InvalidInput(format!(
            "broken-symmetry exchange: atom {} is in both sites; the two sites must be disjoint",
            atom + 1
        )));
    }
    Ok(())
}

/// The broken-symmetry exchange coupling `J` between two sites (module docs,
/// theory §28). `molecule` is the HIGH-SPIN request: its multiplicity is
/// `n_A + n_B + 1`.
///
/// # Errors
/// A periodic cell (periodic broken-symmetry exchange); a multiplicity below 3 (two sites need at
/// least one unpaired electron each); empty, overlapping or out-of-range
/// sites; counts that do not add up to the multiplicity or are zero;
/// HS populations that do not round to a count unambiguously; an SCF that
/// does not converge; `⟨Ŝ²⟩_HS ≤ ⟨Ŝ²⟩_BS`.
pub fn broken_symmetry_exchange(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    request: &BrokenSymmetryRequest,
) -> Result<BrokenSymmetryExchange> {
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the broken-symmetry exchange coupling of a periodic cell (the lattice \
                      exchange is the spin-spiral / magnon route; a BS determinant of a cell \
                      needs its site split per image)"
                .to_string(),
            stage: "periodic broken-symmetry exchange (theory §28.7)".to_string(),
        });
    }
    let multiplicity = molecule.spin_multiplicity();
    if multiplicity < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "broken-symmetry exchange: the request is the HIGH-SPIN state, so its multiplicity \
             must be at least 3 (one unpaired electron per site); got {multiplicity}"
        )));
    }
    validate_sites(molecule, request)?;
    let total_unpaired = u32::from(multiplicity) - 1;
    if let Some((n_a, n_b)) = request.unpaired {
        if n_a == 0 || n_b == 0 || n_a + n_b != total_unpaired {
            return Err(GxtbError::InvalidInput(format!(
                "broken-symmetry exchange: the site counts ({n_a}, {n_b}) must both be positive \
                 and add up to the high-spin multiplicity minus one ({total_unpaired})"
            )));
        }
    }
    let sites = [request.site_a.as_slice(), request.site_b.as_slice()];

    // The high-spin determinant: the molecule as requested.
    let (hs_result, hs_state) =
        calculator.calculate_with_generated_state(molecule, options.clone())?;
    let hs_spin = site_spin_populations(&hs_state, sites)?;
    let (unpaired, unpaired_source) = match request.unpaired {
        Some(counts) => (counts, "request"),
        None => {
            let round = |rho: f64| rho.round().max(0.0) as u32;
            let counts = (round(hs_spin[0]), round(hs_spin[1]));
            let ambiguous = (hs_spin[0] - f64::from(counts.0)).abs() > SITE_COUNT_TOLERANCE
                || (hs_spin[1] - f64::from(counts.1)).abs() > SITE_COUNT_TOLERANCE;
            if ambiguous || counts.0 == 0 || counts.1 == 0 || counts.0 + counts.1 != total_unpaired
            {
                return Err(GxtbError::InvalidInput(format!(
                    "broken-symmetry exchange: the high-spin site spin populations \
                     ({:+.3}, {:+.3}) do not assign {total_unpaired} unpaired electrons to the \
                     two sites unambiguously (each must lie within {SITE_COUNT_TOLERANCE} of a \
                     positive count, the counts adding up to {total_unpaired}); state the counts \
                     explicitly",
                    hs_spin[0], hs_spin[1]
                )));
            }
            (counts, "high-spin populations")
        }
    };
    let hs_s2 = spin_squared(&hs_state.electronic_state)?.ok_or_else(|| {
        GxtbError::InvalidInput(
            "broken-symmetry exchange: the high-spin state has no <S^2> (not unrestricted)"
                .to_string(),
        )
    })?;

    // The broken-symmetry determinant: the smaller site flipped.
    let flipped_site = if unpaired.0 >= unpaired.1 { 1 } else { 0 };
    let bs_unpaired = unpaired.0.abs_diff(unpaired.1);
    let bs_multiplicity = u8::try_from(bs_unpaired + 1).map_err(|_| {
        GxtbError::InvalidInput("broken-symmetry exchange: multiplicity overflow".to_string())
    })?;
    let bs_molecule = Molecule::with_charge_and_multiplicity(
        molecule.atoms().to_vec(),
        molecule.total_charge(),
        bs_multiplicity,
    )?;
    let mut bs_options = options.clone();
    bs_options.initial_spin_density = Some(flipped_guess(&hs_state, sites[flipped_site])?);
    bs_options.force_unrestricted = bs_multiplicity == 1;
    let (bs_result, bs_state) =
        calculator.calculate_with_generated_state(&bs_molecule, bs_options)?;
    let bs_spin = site_spin_populations(&bs_state, sites)?;
    let bs_s2 = spin_squared(&bs_state.electronic_state)?.ok_or_else(|| {
        GxtbError::InvalidInput(
            "broken-symmetry exchange: the broken-symmetry state has no <S^2> (not unrestricted)"
                .to_string(),
        )
    })?;

    let kept_site = 1 - flipped_site;
    let counts = [f64::from(unpaired.0), f64::from(unpaired.1)];
    let localized = bs_spin[flipped_site] < -LOCALIZED_FRACTION * counts[flipped_site]
        && bs_spin[kept_site] > LOCALIZED_FRACTION * counts[kept_site];

    let e_hs = hs_result.energy.total();
    let e_bs = bs_result.energy.total();
    let delta_e = e_bs - e_hs;
    let s_a = 0.5 * counts[0];
    let s_b = 0.5 * counts[1];
    let s_min = s_a.min(s_b);
    let j_yamaguchi = spin_projected_exchange(delta_e, hs_s2, bs_s2)?;
    let j_noodleman = delta_e / (4.0 * s_a * s_b);
    let j_bencini = delta_e / (4.0 * s_a * s_b + 2.0 * s_min);

    let mut warnings = vec![
        "NOTE [model] J is an interpretation of two g-xTB SCF energies whose spin dependence is \
         the mean-field on-site spin polarization and the per-spin unified exchange (theory \
         §28.7)"
            .to_string(),
    ];
    if !localized {
        warnings.push(format!(
            "WARNING [broken-symmetry] the BS SCF did not keep the flipped site's spin (site \
             populations {:+.3}, {:+.3}): strong overlap. J_Yamaguchi is then the Bencini-limit \
             value and J_Noodleman does not apply",
            bs_spin[0], bs_spin[1]
        ));
    }
    Ok(BrokenSymmetryExchange {
        site_a: request.site_a.clone(),
        site_b: request.site_b.clone(),
        unpaired,
        unpaired_source,
        flipped_site,
        high_spin: SpinDeterminant {
            multiplicity,
            energy: e_hs,
            spin_squared: hs_s2,
            site_spin: hs_spin,
        },
        broken_symmetry: SpinDeterminant {
            multiplicity: bs_multiplicity,
            energy: e_bs,
            spin_squared: bs_s2,
            site_spin: bs_spin,
        },
        localized,
        j_yamaguchi,
        j_noodleman,
        j_bencini,
        convention: BROKEN_SYMMETRY_CONVENTION,
        warnings,
    })
}


#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn the_yamaguchi_denominator_must_be_resolved_before_division() {
        for gap in [0.0, -1.0e-3, 0.999e-6, 1.0e-6, f64::NAN, f64::INFINITY] {
            let error = spin_projected_exchange(-0.024, gap, 0.0).unwrap_err();
            assert!(error.to_string().contains("Yamaguchi mapping"));
        }
        for gap in [1.001e-6, 0.8, 1.4] {
            let result = spin_projected_exchange(-0.024, gap, 0.0).unwrap();
            assert!(result < 0.0);
            assert!((result * gap + 0.024).abs() < 1.0e-16);
        }
    }
}


#[cfg(test)]
mod site_flip_tests {
    use super::*;

    #[test]
    fn flipping_a_multi_ao_site_preserves_nonorthogonal_charge_under_permutation() {
        let push = |rows: [[f64;3];3]| Matrix::from_vec(3,3,rows.into_iter().flatten().collect()).unwrap();
        let overlap = push([[1.0,0.25,-0.125],[0.25,1.0625,0.34375],[-0.125,0.34375,1.15625]]);
        let coefficients = push([[1.0,-0.25,0.21875],[0.0,1.0,-0.375],[0.0,0.0,1.0]]);
        let alpha = coefficients.mul(&coefficients.transpose()).unwrap();
        let mut filled = Matrix::zeros(3,3);
        filled[(2,2)] = 1.0;
        let beta = coefficients.mul(&filled).unwrap().mul(&coefficients.transpose()).unwrap();
        let site = [false,true,true];
        let mut worst = 0.0_f64;
        for order in [[0,1,2],[2,0,1]] {
            let reorder = |m:&Matrix| push(std::array::from_fn(|i| std::array::from_fn(|j|m[(order[i],order[j])])));
            let (a,b,s) = (reorder(&alpha),reorder(&beta),reorder(&overlap));
            let selected=order.map(|i|site[i]);
            let (guess_a,guess_b)=flipped_density_blocks(&a,&b,&selected).unwrap();
            let mut total = a.clone();
            total.add_assign(&b).unwrap();
            let mut guess_total = guess_a.clone();
            guess_total.add_assign(&guess_b).unwrap();
            assert_eq!(total.data(),guess_total.data());
            assert_eq!(total.trace_product(&s).unwrap(),4.0);
            assert_eq!(guess_total.trace_product(&s).unwrap(),4.0);
            let mut q=Matrix::zeros(3,3);
            for (i,&chosen) in selected.iter().enumerate() {q[(i,i)]=if chosen {1.0} else {0.0};}
            let outside=Matrix::identity(3).sub(&q).unwrap();
            let reference_spin=a.sub(&b).unwrap();
            let target=outside.mul(&reference_spin).unwrap().mul(&outside).unwrap()
                .sub(&q.mul(&reference_spin).unwrap().mul(&q).unwrap()).unwrap();
            let actual=guess_a.sub(&guess_b).unwrap();
            worst=worst.max(actual.sub(&target).unwrap().max_abs());
            assert!(reference_spin.max_abs()>0.9 && actual.sub(&reference_spin).unwrap().max_abs()>1.9);
            assert_eq!(actual.sub(&actual.transpose()).unwrap().max_abs(),0.0);
        }
        println!("site spin-flip error {worst:.3e}, metric electron count 4");
        assert_eq!(worst,0.0);
    }
}
