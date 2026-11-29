// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spectral gaps from the conserved filling per primitive cell.

use super::KscfBands;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandCharacter {
    Insulator,
    Metal,
    Touching,
    Empty,
    Filled,
    Indeterminate,
}

impl BandCharacter {
    /// Character of the supplied, sampled spectrum.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Insulator => "insulator",
            Self::Metal => "metal",
            Self::Touching => "touching",
            Self::Empty => "empty",
            Self::Filled => "filled",
            Self::Indeterminate => "indeterminate",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpectralEdges {
    pub character: BandCharacter,
    /// Zero-based k and band indices followed by the eigenvalue in Hartree.
    pub valence: Option<(usize, usize, f64)>,
    pub conduction: Option<(usize, usize, f64)>,
    /// Zero-based k index and direct spectral separation in Hartree.
    pub direct_gap: Option<(usize, f64)>,
    pub indirect_gap: Option<f64>,
}

impl SpectralEdges {
    /// Energy to create an excitation across the sampled Fermi surface, in Hartree.
    pub fn excitation_gap(&self) -> Option<f64> {
        self.indirect_gap.map(|gap| gap.max(0.0))
    }

    fn empty(character: BandCharacter) -> Self {
        Self {
            character,
            valence: None,
            conduction: None,
            direct_gap: None,
            indirect_gap: None,
        }
    }
}

impl KscfBands {
    /// Use the weighted number of electrons per spin to identify a common
    /// band rank across k. Fractional primitive-cell filling implies a Fermi
    /// surface. At integer filling the extrema of the two adjacent ranked
    /// bands distinguish a gap from an indirect overlap. Thermal tails enter
    /// only the conserved count. An inconsistent chemical potential or a
    /// malformed spectrum yields an indeterminate result.
    pub fn spectral_edges(&self) -> SpectralEdges {
        use BandCharacter::*;
        let unknown = || SpectralEdges::empty(Indeterminate);
        let band_count = self.band_energies.first().map_or(0, Vec::len);
        if band_count == 0
            || self.kpoints.len() != self.band_energies.len()
            || self.occupations.len() != self.kpoints.len()
        {
            return unknown();
        }
        let mut filling = 0.;
        let mut weight = 0.;
        for ((point, levels), occ) in self
            .kpoints
            .iter()
            .zip(&self.band_energies)
            .zip(&self.occupations)
        {
            if !point.weight.is_finite()
                || point.weight <= 0.
                || levels.len() != band_count
                || occ.len() != band_count
                || levels.iter().any(|x| !x.is_finite())
                || levels.windows(2).any(|pair| pair[0] > pair[1])
                || occ.iter().any(|x| !(0.0..=1.0).contains(x))
            {
                return unknown();
            }
            filling += point.weight * occ.iter().sum::<f64>();
            weight += point.weight;
        }
        if (weight - 1.).abs() > 1e-10 {
            return unknown();
        }
        let count = (filling / weight).round();
        if (filling / weight - count).abs() > 1e-8 {
            if !self.fermi_level.is_finite() {
                return unknown();
            }
            return SpectralEdges {
                indirect_gap: Some(0.),
                ..SpectralEdges::empty(Metal)
            };
        }
        let rank = count as usize;
        let mut edges = SpectralEdges::empty(Indeterminate);
        for (k, levels) in self.band_energies.iter().enumerate() {
            if rank > 0 && edges.valence.is_none_or(|(_, _, e)| levels[rank - 1] > e) {
                edges.valence = Some((k, rank - 1, levels[rank - 1]));
            }
            if rank < band_count && edges.conduction.is_none_or(|(_, _, e)| levels[rank] < e) {
                edges.conduction = Some((k, rank, levels[rank]));
            }
            if rank > 0 && rank < band_count {
                let gap = levels[rank] - levels[rank - 1];
                if edges.direct_gap.is_none_or(|(_, current)| gap < current) {
                    edges.direct_gap = Some((k, gap));
                }
            }
        }
        if let (Some((_, _, valence)), Some((_, _, conduction))) = (edges.valence, edges.conduction)
        {
            let gap = conduction - valence;
            let tol = 64. * f64::EPSILON * valence.abs().max(conduction.abs()).max(1.);
            if !self.fermi_level.is_finite()
                || self.fermi_level < valence.min(conduction) - tol
                || self.fermi_level > valence.max(conduction) + tol
            {
                return unknown();
            }
            edges.character = if gap < -tol {
                Metal
            } else if gap <= tol {
                Touching
            } else {
                Insulator
            };
            edges.indirect_gap = Some(if gap.abs() <= tol { 0. } else { gap });
        } else {
            edges.character = if rank == 0 { Empty } else { Filled };
        }
        edges
    }

    pub fn valence_band_maximum(&self) -> Option<f64> {
        self.spectral_edges().valence.map(|(_, _, e)| e)
    }

    pub fn conduction_band_minimum(&self) -> Option<f64> {
        self.spectral_edges().conduction.map(|(_, _, e)| e)
    }

    /// Sampled excitation gap in Hartree. Overlapping bands are gapless.
    pub fn band_gap(&self) -> Option<f64> {
        self.spectral_edges().excitation_gap()
    }
}
