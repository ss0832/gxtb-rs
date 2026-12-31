// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The periodic AES interaction as fixed tensors, one set per atom pair.
//!
//! The interaction energy is bilinear in the atomic moments, and the lattice
//! sums in front of them depend on the geometry alone. An SCF evaluates the
//! potential of new moments on one geometry in every iteration, so the sums are
//! formed once here and each evaluation is a contraction.
//!
//! With `u = R_i − R_j + T`, the damping `d_k(u)`, its limits `A_k`, the switch
//! `s(u)`, and the periodic kernels `F = ∇(1/u)`, `H = ∇∇(1/u)`, a pair keeps
//!
//! ```text
//!   g   = Σ s (d₀ − A₀) u / u³ − A₀ F                          charge–dipole
//!   D   = Σ s (d₁ − A₁)(3 u u − u² I) / u⁵ + A₁ H              dipole–dipole
//!   t   = Σ s d₁ / (3 u³)              charge–quadrupole: Q = D/3 + t I
//!   S³  = Σ 5 s d₂ u u u / u⁷,   v = Σ s d₂ u / u⁵         dipole–quadrupole
//!   S⁴  = Σ 35 s d₃ u u u u / (3 u⁹)
//!   M   = Σ 10 s d₃ u u / (3 u⁷),  m = Σ s d₃ / u⁵     quadrupole–quadrupole
//! ```
//!
//! which are the sums of [`super::aes_pair_atomic_energy_potential_moments`]
//! and [`super::aes_lr_pair_contract`] with the moments taken out. The
//! quadrupoles must be symmetric.

use super::*;
use crate::index_maps::upper_pair_index as pair_index;
use crate::periodic::EwaldSummation;
use rayon::prelude::*;

type Vector = [f64; 3];
type Tensor = [[f64; 3]; 3];

/// Index of each symmetric matrix element in the packed `xx, yy, zz, xy, xz, yz`.
const PACKED: [[usize; 3]; 3] = [[0, 3, 4], [3, 1, 5], [4, 5, 2]];
/// The element of each packed index.
const UNPACKED: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
/// How often each packed element occurs in the full matrix.
const MULTIPLICITY: [f64; 6] = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0];

/// Atom pairs are handed out in this many fixed shares, so a sum does not
/// depend on the number of threads.
const SHARES: usize = 32;

/// The tensors of one pair (see the module text). `cubic[ab][c]` is `S³` and
/// `quartic[ab][cd]` is `S⁴`, with packed symmetric pairs.
#[derive(Clone, Debug, PartialEq)]
struct PairTensors {
    vector: Vector,
    dipolar: [f64; 6],
    trace: f64,
    cubic: [[f64; 3]; 6],
    cubic_vector: Vector,
    quartic: [[f64; 6]; 6],
    quartic_matrix: [f64; 6],
    quartic_scalar: f64,
}

/// See the module text.
#[derive(Clone, Debug)]
pub(crate) struct AesLatticeInteraction {
    positions: Vec<Vector>,
    lattice: Lattice,
    scales: Vec<f64>,
    damping: MultipoleDamping,
    /// `pair_reference_radius` of every pair `i ≤ j`.
    reference_radii: Vec<f64>,
    /// The pairs `i ≤ j`, row by row.
    pairs: Vec<PairTensors>,
}

fn reference_radii(geometry: &AesAtomicMultipoles, nat: usize) -> Vec<f64> {
    (0..nat)
        .flat_map(|i| (i..nat).map(move |j| (i, j)))
        .map(|(i, j)| pair_reference_radius(geometry, i, j, nat))
        .collect()
}

/// Whether `moments` can go through the tensors: symmetric quadrupoles, and no
/// diagnostic that switches single channels.
pub(crate) fn supports(moments: &AesAtomicMultipoles) -> bool {
    let symmetric = |q: &Tensor| q[0][1] == q[1][0] && q[0][2] == q[2][0] && q[1][2] == q[2][1];
    moments.quadrupoles.iter().all(symmetric)
        && ![
            "DIAG_AES_DAMP",
            "DIAG_AES_ENERGY_2ND_ONLY",
            "DIAG_AES_FOCK_2ND_ONLY",
            "DIAG_AES_FOCK_NO_QMU",
            "DIAG_AES_FOCK_NO_MUMU",
            "DIAG_AES_FOCK_NO_QTHETA",
        ]
        .iter()
        .any(|name| crate::diagnostics::flag(name))
}

impl AesLatticeInteraction {
    /// The lattice sums at `positions`, with the damping, the radii and the
    /// dipole scales of `geometry` (its moments are not read).
    pub(crate) fn new(
        positions: &[Vector],
        geometry: &AesAtomicMultipoles,
        lattice: &Lattice,
    ) -> Result<Self> {
        let nat = positions.len();
        validate_atomic_multipoles(nat, geometry)?;
        let _scope = profiler::profile_scope("formula.aes_lattice_tensors");
        let cutoff = aes_periodic_sr_cutoff();
        let images = crate::periodic::lattice_translations_within(
            lattice,
            cutoff,
            crate::periodic::neighbors::pair_margin_positions(lattice, positions),
        )?;
        let ewald = EwaldSummation::new(lattice, nat, 1.0e-10)?;
        let reference_radii = reference_radii(geometry, nat);
        let pairs = (0..nat)
            .flat_map(|i| (i..nat).map(move |j| (i, j)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .zip(&reference_radii)
            .map(|((i, j), &r0)| {
                let separation = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
                PairTensors::new(separation, i == j, r0, &geometry.damping, &images, cutoff, &ewald)
            })
            .collect();
        Ok(Self {
            positions: positions.to_vec(),
            lattice: lattice.clone(),
            scales: dipole_kernel_scales(geometry, nat),
            damping: geometry.damping,
            reference_radii,
            pairs,
        })
    }

    /// Whether these sums belong to this geometry.
    pub(crate) fn serves(
        &self,
        positions: &[Vector],
        geometry: &AesAtomicMultipoles,
        lattice: &Lattice,
    ) -> bool {
        let nat = positions.len();
        self.positions == positions
            && self.lattice == *lattice
            && self.damping == geometry.damping
            && validate_atomic_multipoles(nat, geometry).is_ok()
            && self.scales == dipole_kernel_scales(geometry, nat)
            && self.reference_radii == reference_radii(geometry, nat)
    }

    /// Energy and potentials of `moments`, which [`supports`] must accept.
    pub(crate) fn potential(
        &self,
        moments: &AesAtomicMultipoles,
    ) -> Result<AesAtomicMultipolePotential> {
        Ok(self.potential_and_scale_adjoint(moments)?.0)
    }

    /// [`Self::potential`] with `∂E/∂S_μ` of every atom's dipole scale. The
    /// energy contains a dipole only as `S_μ μ`, so that is `μ · ∂E/∂(S_μ μ)`.
    pub(crate) fn potential_and_scale_adjoint(
        &self,
        moments: &AesAtomicMultipoles,
    ) -> Result<(AesAtomicMultipolePotential, Vec<f64>)> {
        let nat = self.positions.len();
        validate_atomic_multipoles(nat, moments)?;
        let sign = aes_qmu_sign();
        let atoms: Vec<AtomMoments> = (0..nat)
            .map(|atom| AtomMoments {
                charge: moments.charges[atom],
                dipole: moments.dipoles[atom].map(|value| value * self.scales[atom]),
                quadrupole: UNPACKED.map(|(a, b)| moments.quadrupoles[atom][a][b]),
            })
            .collect();
        let shares = SHARES.min(nat.max(1));
        let partial: Vec<(f64, Vec<AtomPotential>)> = (0..shares)
            .into_par_iter()
            .map(|share| {
                let mut energy = 0.0;
                let mut out = vec![AtomPotential::default(); nat];
                for i in (share..nat).step_by(shares) {
                    for j in i..nat {
                        let pair = &self.pairs[pair_index(nat, i, j)];
                        // The potential of `j` at `i`; at `j` the odd tensors
                        // change sign.
                        let at_i = pair.potential(&atoms[j], sign);
                        energy += at_i.energy(&atoms[i]);
                        out[i].add(&at_i);
                        out[j].add(&pair.potential_reversed(&atoms[i], sign));
                    }
                }
                (energy, out)
            })
            .collect();
        let mut result = AesAtomicMultipolePotential::zeros(nat);
        let mut scale_adjoint = vec![0.0; nat];
        for (energy, potentials) in partial {
            result.energy += energy;
            for (atom, value) in potentials.iter().enumerate() {
                result.charge_potential[atom] += value.charge;
                scale_adjoint[atom] += dot(moments.dipoles[atom], value.dipole);
                for axis in 0..3 {
                    result.dipole_potential[atom][axis] += self.scales[atom] * value.dipole[axis];
                }
                // The higher channels act on the traceless part only.
                let third =
                    (value.quadrupole[0] + value.quadrupole[1] + value.quadrupole[2]) / 3.0;
                for a in 0..3 {
                    for b in 0..3 {
                        let k = PACKED[a][b];
                        let trace = if a == b { third } else { 0.0 };
                        result.quadrupole_potential[atom][a][b] +=
                            value.charge_quadrupole[k] + (value.quadrupole[k] - trace);
                    }
                }
            }
        }
        Ok((result, scale_adjoint))
    }
}

/// The moments of one atom, the dipole with its kernel scale.
#[derive(Clone, Copy, Debug)]
struct AtomMoments {
    charge: f64,
    dipole: Vector,
    quadrupole: [f64; 6],
}

/// `∂E/∂` moments of one atom: the quadrupole part of the charges apart from
/// the higher channels.
#[derive(Clone, Copy, Debug, Default)]
struct AtomPotential {
    charge: f64,
    dipole: Vector,
    charge_quadrupole: [f64; 6],
    quadrupole: [f64; 6],
}

impl AtomPotential {
    fn add(&mut self, other: &Self) {
        self.charge += other.charge;
        for axis in 0..3 {
            self.dipole[axis] += other.dipole[axis];
        }
        for k in 0..6 {
            self.charge_quadrupole[k] += other.charge_quadrupole[k];
            self.quadrupole[k] += other.quadrupole[k];
        }
    }

    fn energy(&self, moments: &AtomMoments) -> f64 {
        let mut energy = moments.charge * self.charge + dot(moments.dipole, self.dipole);
        for k in 0..6 {
            energy += MULTIPLICITY[k]
                * moments.quadrupole[k]
                * (self.charge_quadrupole[k] + self.quadrupole[k]);
        }
        energy
    }
}

fn packed_vector(matrix: &[f64; 6], vector: Vector) -> Vector {
    std::array::from_fn(|a| {
        (0..3)
            .map(|b| matrix[PACKED[a][b]] * vector[b])
            .sum::<f64>()
    })
}

impl PairTensors {
    fn new(
        separation: Vector,
        same_site: bool,
        r0: f64,
        damping: &MultipoleDamping,
        images: &[LatticeImage],
        cutoff: f64,
        ewald: &EwaldSummation,
    ) -> Self {
        // Both images ±T of a site with itself are visited: halve.
        let weight = if same_site { 0.5 } else { 1.0 };
        let [a0, a1, ..] = damping.amplitude;
        let mut out = PairTensors {
            vector: [0.0; 3],
            dipolar: [0.0; 6],
            trace: 0.0,
            cubic: [[0.0; 3]; 6],
            cubic_vector: [0.0; 3],
            quartic: [[0.0; 6]; 6],
            quartic_matrix: [0.0; 6],
            quartic_scalar: 0.0,
        };
        for image in images {
            if same_site && image.is_home() {
                continue;
            }
            let u: Vector = std::array::from_fn(|c| separation[c] + image.translation[c]);
            let r2 = dot(u, u);
            let r = r2.sqrt();
            if r <= 1.0e-12 || r > cutoff {
                continue;
            }
            let d = damping.damping_at_distance(r, r0);
            let w = weight * aes_sr_switch(r, cutoff).unwrap_or(1.0);
            let inverse2 = 1.0 / r2;
            let inverse3 = inverse2 / r;
            let inverse5 = inverse3 * inverse2;
            let inverse7 = inverse5 * inverse2;
            let c0 = w * (d[0] - a0) * inverse3;
            let c1 = w * (d[1] - a1) * inverse5;
            let c2 = w * d[2] * inverse5;
            let c3 = w * d[3] / 3.0 * inverse7;
            let square: [f64; 6] = UNPACKED.map(|(a, b)| u[a] * u[b]);
            for axis in 0..3 {
                out.vector[axis] += c0 * u[axis];
                out.dipolar[axis] -= c1 * r2;
                out.cubic_vector[axis] += c2 * u[axis];
            }
            out.trace += w * d[1] / 3.0 * inverse3;
            out.quartic_scalar += 3.0 * c3 * r2;
            let cubic = 5.0 * c2 * inverse2;
            let quartic = 35.0 * c3 * inverse2;
            for k in 0..6 {
                out.dipolar[k] += 3.0 * c1 * square[k];
                out.quartic_matrix[k] += 10.0 * c3 * square[k];
                for axis in 0..3 {
                    out.cubic[k][axis] += cubic * square[k] * u[axis];
                }
                for l in 0..6 {
                    out.quartic[k][l] += quartic * square[k] * square[l];
                }
            }
        }
        let crate::periodic::ewald::FieldDerivatives {
            field, gradient, ..
        } = ewald.field_derivatives(separation, same_site, false);
        for axis in 0..3 {
            out.vector[axis] -= weight * a0 * field[axis];
        }
        for (k, (a, b)) in UNPACKED.into_iter().enumerate() {
            out.dipolar[k] += weight * a1 * gradient[a][b];
        }
        out
    }

    /// The potential at `i` of the moments `source` of `j`.
    fn potential(&self, source: &AtomMoments, sign: f64) -> AtomPotential {
        self.oriented_potential(source, sign, 1.0)
    }

    /// The potential at `j` of the moments `source` of `i`.
    fn potential_reversed(&self, source: &AtomMoments, sign: f64) -> AtomPotential {
        self.oriented_potential(source, sign, -1.0)
    }

    /// `parity` is the sign of `u`, which the tensors of odd rank follow.
    fn oriented_potential(&self, source: &AtomMoments, sign: f64, parity: f64) -> AtomPotential {
        let AtomMoments {
            charge,
            dipole,
            quadrupole,
        } = *source;
        let mut weighted = quadrupole;
        for (value, multiplicity) in weighted.iter_mut().zip(MULTIPLICITY) {
            *value *= multiplicity;
        }
        let mut out = AtomPotential::default();

        // Charge–dipole, dipole–dipole and charge–quadrupole.
        let charge_dipole = sign * parity;
        let dipolar = packed_vector(&self.dipolar, dipole);
        out.charge = -charge_dipole * dot(dipole, self.vector);
        for (k, value) in out.charge_quadrupole.iter_mut().enumerate() {
            let q = self.dipolar[k] / 3.0 + if k < 3 { self.trace } else { 0.0 };
            *value = charge * q;
            out.charge += weighted[k] * q;
        }

        // Dipole–quadrupole.
        let turned = packed_vector(&quadrupole, self.cubic_vector);
        for axis in 0..3 {
            let cubic: f64 = (0..6).map(|k| self.cubic[k][axis] * weighted[k]).sum();
            out.dipole[axis] = charge_dipole * charge * self.vector[axis]
                - dipolar[axis]
                - parity * (cubic - 2.0 * turned[axis]);
        }

        // Dipole–quadrupole and quadrupole–quadrupole.
        let matrix_product = |a: usize, b: usize| -> f64 {
            (0..3)
                .map(|c| quadrupole[PACKED[a][c]] * self.quartic_matrix[PACKED[c][b]])
                .sum()
        };
        for (k, (a, b)) in UNPACKED.into_iter().enumerate() {
            let quartic: f64 = (0..6).map(|l| self.quartic[k][l] * weighted[l]).sum();
            out.quadrupole[k] = parity
                * (dot(self.cubic[k], dipole)
                    - self.cubic_vector[a] * dipole[b]
                    - self.cubic_vector[b] * dipole[a])
                + quartic
                - matrix_product(a, b)
                - matrix_product(b, a)
                + self.quartic_scalar * quadrupole[k];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::Periodicity;

    /// Moments without a symmetry to hide behind: charged, with a trace in
    /// the quadrupoles.
    fn moments(nat: usize, seed: f64) -> AesAtomicMultipoles {
        let value = |k: usize| (seed + 1.7 * k as f64).sin();
        let radii: Vec<f64> = (0..nat).map(|a| 1.1 + 0.35 * a as f64).collect();
        AesAtomicMultipoles {
            charges: (0..nat).map(|a| value(11 * a)).collect(),
            dipoles: (0..nat).map(|a| std::array::from_fn(|c| 0.7 * value(11 * a + 1 + c))).collect(),
            quadrupoles: (0..nat)
                .map(|a| {
                    std::array::from_fn(|b| std::array::from_fn(|c| 0.9 * value(11 * a + 4 + PACKED[b][c])))
                })
                .collect(),
            damping: MultipoleDamping {
                amplitude: [0.9, 1.3, 0.8, 1.6],
                beta: [0.5, 0.7, 0.4, 0.6],
            },
            pair_radii: Some(
                (0..nat * nat)
                    .map(|k| 0.9 * (radii[k / nat] + radii[k % nat]) + 0.1 * ((k / nat) * (k % nat)) as f64)
                    .collect(),
            ),
            radii,
            dipole_kernel_scale: Some((0..nat).map(|a| 1.2 - 0.3 * a as f64).collect()),
        }
    }

    const ATOMS: [Vector; 3] = [[0.1, -0.2, 0.3], [2.9, 1.7, 2.2], [-9.4, 14.6, 3.4]];

    fn lattices() -> Vec<Lattice> {
        let skew = [[5.1, 0.3, -0.4], [1.2, 6.7, 0.2], [-0.6, 0.9, 8.3]];
        let mut out: Vec<Lattice> = [[true; 3], [true, true, false], [false, false, true]]
            .into_iter()
            .map(|mask| Lattice::with_periodicity(skew, Periodicity::new(mask).unwrap()).unwrap())
            .collect();
        // Longer than twice the short-range cutoff: the home images alone.
        out.push(Lattice::new([[90.0, 0.0, 0.0], [0.0, 90.0, 0.0], [0.0, 0.0, 95.0]]).unwrap());
        out
    }

    fn assert_close(what: &str, new: &AesAtomicMultipolePotential, old: &AesAtomicMultipolePotential) {
        let flat = |p: &AesAtomicMultipolePotential| {
            let mut out = vec![p.energy];
            out.extend(&p.charge_potential);
            out.extend(p.dipole_potential.iter().flatten());
            out.extend(p.quadrupole_potential.iter().flatten().flatten());
            out
        };
        let (new, old) = (flat(new), flat(old));
        assert_eq!(new.len(), old.len());
        let scale = old.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(scale > 1.0e-9, "{what}: nothing to compare");
        for (slot, (a, b)) in new.iter().zip(&old).enumerate() {
            assert!((a - b).abs() <= 2.0e-13 * scale.max(1.0), "{what} slot {slot}: {a:e} against {b:e}");
        }
    }

    #[test]
    fn every_channel_matches_the_pair_loop_on_every_lattice() {
        for (which, lattice) in lattices().iter().enumerate() {
            for nat in 1..=3 {
                let all = moments(nat, 0.4);
                let interaction = AesLatticeInteraction::new(&ATOMS[..nat], &all, lattice).unwrap();
                // One moment type at a time isolates each block of the
                // bilinear form; the last set has all of them.
                for keep in [[true, false, false], [false, true, false], [false, false, true], [true; 3]] {
                    let mut set = all.clone();
                    if !keep[0] {
                        set.charges.fill(0.0);
                    }
                    if !keep[1] {
                        set.dipoles.fill([0.0; 3]);
                    }
                    if !keep[2] {
                        set.quadrupoles.fill([[0.0; 3]; 3]);
                    }
                    let reference = aes_atomic_multipole_energy_potential_periodic_loop(
                        &ATOMS[..nat], &set, lattice, false,
                    )
                    .unwrap();
                    assert!(supports(&set));
                    let new = interaction.potential(&set).unwrap();
                    assert_close(&format!("lattice {which}, {nat} atoms, {keep:?}"), &new, &reference);
                }
            }
        }
    }

    #[test]
    fn the_shares_do_not_depend_on_the_thread_count() {
        let lattice = &lattices()[0];
        let atoms: Vec<Vector> = (0..37)
            .map(|a| std::array::from_fn(|c| 1.3 * ((7 * a + 3 * c) % 11) as f64 + 0.13 * a as f64))
            .collect();
        let set = moments(atoms.len(), 0.8);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                AesLatticeInteraction::new(&atoms, &set, lattice).unwrap().potential(&set).unwrap()
            })
        };
        let one = run(1);
        for threads in [2, 3, 5] {
            assert_eq!(run(threads), one, "{threads} threads");
        }
    }

    #[test]
    fn serves_rejects_each_changed_input() {
        let lattice = &lattices()[0];
        let set = moments(2, 0.2);
        let interaction = AesLatticeInteraction::new(&ATOMS[..2], &set, lattice).unwrap();
        // The moments are no part of the geometry.
        assert!(interaction.serves(&ATOMS[..2], &moments(2, 5.0), lattice));
        let mut moved = ATOMS;
        moved[1][2] += 1.0e-12;
        assert!(!interaction.serves(&moved[..2], &set, lattice));
        assert!(!interaction.serves(&ATOMS[..2], &set, &lattices()[1]));
        assert!(!interaction.serves(&ATOMS[..3], &moments(3, 0.2), lattice));
        let changes: [fn(&mut AesAtomicMultipoles); 4] = [
            |set| set.damping.beta[3] *= 1.1,
            |set| set.pair_radii.as_mut().unwrap()[1] += 0.1,
            |set| set.pair_radii = None,
            |set| set.dipole_kernel_scale.as_mut().unwrap()[1] += 0.1,
        ];
        for (index, change) in changes.iter().enumerate() {
            let mut changed = set.clone();
            change(&mut changed);
            assert!(!interaction.serves(&ATOMS[..2], &changed, lattice), "change {index}");
        }
    }

    #[test]
    fn an_asymmetric_quadrupole_takes_the_pair_loop() {
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            let mut set = moments(2, 0.2);
            set.quadrupoles[1][a][b] += 0.1;
            assert!(!supports(&set), "{a}{b}");
        }
    }
}
