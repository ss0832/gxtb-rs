// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ANGULAR half of spin–orbit coupling: `L⃗` on one shell, `L⃗·S⃗` on the
//! spinor basis, and the `J⃗` algebra they generate (the angular spin-orbit operator, part 1).
//!
//! # Why this is a module of its own
//!
//! `H_SO = Σ_A Σ_l ζ_{A,l} L⃗_{A,l}·S⃗` factorizes into a RADIAL constant and an
//! ANGULAR operator, and the two have completely different standing. `ζ` is a
//! borrowed number with a provenance and a limitation attached ([`super::spin_orbit`]).
//! `L⃗·S⃗` is fixed algebra: it depends on nothing but the shell's angular
//! momentum and the basis convention, and it has closed-form consequences that
//! NO choice of `ζ` can move —
//!
//! ```text
//!   L⃗·S⃗ = ½[ j(j+1) − l(l+1) − s(s+1) ]     (in units of ζ)
//!
//!   p (l = 1):  j = 3/2 → +1/2  (4-fold),  j = 1/2 → −1      (2-fold)
//!   d (l = 2):  j = 5/2 → +1    (6-fold),  j = 3/2 → −3/2    (4-fold)
//!   f (l = 3):  j = 7/2 → +3/2  (8-fold),  j = 5/2 → −2      (6-fold)
//! ```
//!
//! Every one of those is a RATIO fixed by `j` alone (the Landé interval rule),
//! the degeneracies are `2j + 1`, and the weighted trace vanishes. Gating them
//! here, before any `ζ` exists, is what lets a later change of `ζ` SCALE the
//! answer without invalidating the derivation — and what lets a reader see at
//! a glance which half is physics and which half is a borrowed number.
//!
//! # The convention trap, and the gate that catches it
//!
//! The eigenvalues above are invariant under any unitary change of basis
//! inside a shell. So is `[L⃗·S⃗, J²] = 0`. So is the trace. **An ordering or
//! phase error inside a shell is therefore INVISIBLE to every gate in the list
//! above** — it leaves the atomic splittings exactly right and corrupts only
//! the coupling to everything else. This is the same blind spot a winding gate
//! has for a reflection.
//!
//! What ties these matrices to the crate's ACTUAL AO convention is that `L⃗`
//! GENERATES ROTATIONS: rotating a molecule must rotate its AO basis by
//! `D(R) = exp(+i θ n̂·L⃗)` block by block, so the overlap of the rotated
//! molecule must equal `D(R)ᴴ S D(R)` of the original. That comparison is
//! against the integral code's own geometry handling — outside this module —
//! and it is gated in `tests/spin_orbit_angular.rs`. **That gate FAILED when it
//! was first run** (worst defect 5.595e-1), which is what it exists for: every
//! other statement in this module is invariant under a basis change inside a
//! shell and passed regardless. The `+` in `D` is derived and measured, and
//! [`AngularMomentum::wigner`] names the step that makes it `+` rather than
//! `−`: the rotated molecule's AOs are lab-fixed angular functions at moved
//! centres, so `U(R⁻¹) = Uᴴ` lands on both indices of the two-centre
//! integral.
//!
//! # Basis
//!
//! Real spherical harmonics ordered `m = −l … 0 … +l`, which is what
//! `formula::diatomic::spherical_channel_abs_m` reports (`[1, 0, 1]` for `p`,
//! `[2, 1, 0, 1, 2]` for `d`). The real combinations are
//!
//! ```text
//!   Y^R_{l,−|m|} = ( i/√2)( Y_l^{−|m|} − (−1)^{|m|} Y_l^{+|m|} )
//!   Y^R_{l,0}    = Y_l^0
//!   Y^R_{l,+|m|} = ( 1/√2)( Y_l^{−|m|} + (−1)^{|m|} Y_l^{+|m|} )
//! ```
//!
//! and `L⃗` is built in the complex `|l, m⟩` basis — where it is textbook and
//! unambiguous — and transformed, rather than written down in the real basis
//! and hoped for. The `su(2)` algebra `[L_a, L_b] = i ε_{abc} L_c` and
//! `L² = l(l+1)` are then ASSERTED on the result, which is what makes the
//! transformation self-checking.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};

/// The largest angular momentum this module builds `L⃗` for.
///
/// `formula::diatomic` supports shells to `l = 4`; the operator is built to
/// `l = 3` because that is what any basis this crate reads actually carries,
/// and a shell beyond it is a typed refusal rather than a silently zero block.
pub const MAX_ANGULAR_MOMENTUM: usize = 3;

/// `L_x`, `L_y`, `L_z` on one shell of angular momentum `l`, in the crate's
/// REAL spherical-harmonic basis ordered `m = −l … +l`.
#[derive(Clone, Debug)]
pub struct AngularMomentum {
    /// The shell's angular momentum.
    pub l: usize,
    /// `[L_x, L_y, L_z]`, each `(2l+1) × (2l+1)`.
    pub components: [Mat<c64>; 3],
}

/// The unitary `U` with `Y^R_a = Σ_m U_{m,a} Y_l^m`, complex → real.
fn real_transform(l: usize) -> Mat<c64> {
    let n = 2 * l + 1;
    let mut u = Mat::<c64>::zeros(n, n);
    let inverse_root_two = 1.0 / 2.0_f64.sqrt();
    // Row index is the COMPLEX m (offset by l), column index the REAL one.
    for column in 0..n {
        let m = column as i64 - l as i64;
        let abs = m.unsigned_abs() as usize;
        let plus = l + abs;
        let minus = l - abs;
        let sign = if abs.is_multiple_of(2) { 1.0 } else { -1.0 };
        match m.cmp(&0) {
            std::cmp::Ordering::Less => {
                u[(minus, column)] = c64::new(0.0, inverse_root_two);
                u[(plus, column)] = c64::new(0.0, -sign * inverse_root_two);
            }
            std::cmp::Ordering::Equal => {
                u[(l, column)] = c64::new(1.0, 0.0);
            }
            std::cmp::Ordering::Greater => {
                u[(minus, column)] = c64::new(inverse_root_two, 0.0);
                u[(plus, column)] = c64::new(sign * inverse_root_two, 0.0);
            }
        }
    }
    u
}

/// `C = Aᴴ B A`.
fn congruence(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    let mut half = Mat::<c64>::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..n {
                acc += b[(row, t)] * a[(t, col)];
            }
            half[(row, col)] = acc;
        }
    }
    let mut out = Mat::<c64>::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..n {
                acc += a[(t, row)].conj() * half[(t, col)];
            }
            out[(row, col)] = acc;
        }
    }
    out
}

impl AngularMomentum {
    /// Build `L⃗` for a shell of angular momentum `l`.
    ///
    /// # Errors
    /// [`GxtbError::NotImplemented`] above [`MAX_ANGULAR_MOMENTUM`] — a shell
    /// this module cannot represent is a refusal, never a zero block, because
    /// a zero block is a silently missing spin–orbit channel.
    pub fn new(l: usize) -> Result<Self> {
        if l > MAX_ANGULAR_MOMENTUM {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the angular momentum operator L for a shell with l = {l}. This module \
                     builds l = 0..={MAX_ANGULAR_MOMENTUM}, which covers every shell the \
                     q-vSZP basis carries; returning a ZERO block for a higher shell would \
                     be a spin-orbit channel missing in silence, which is the one outcome \
                     worse than a refusal"
                ),
                stage: "the angular spin-orbit operator (design section 9.3: the angular half of spin-orbit coupling)"
                    .to_string(),
            });
        }
        let n = 2 * l + 1;
        // The complex |l, m> basis, where L is textbook.
        let lf = l as f64;
        let mut lz = Mat::<c64>::zeros(n, n);
        let mut lplus = Mat::<c64>::zeros(n, n);
        let mut lminus = Mat::<c64>::zeros(n, n);
        for index in 0..n {
            let m = index as f64 - lf;
            lz[(index, index)] = c64::new(m, 0.0);
            if index + 1 < n {
                // L+ |l, m> = sqrt(l(l+1) - m(m+1)) |l, m+1>
                let element = (lf * (lf + 1.0) - m * (m + 1.0)).max(0.0).sqrt();
                lplus[(index + 1, index)] = c64::new(element, 0.0);
            }
            if index > 0 {
                let element = (lf * (lf + 1.0) - m * (m - 1.0)).max(0.0).sqrt();
                lminus[(index - 1, index)] = c64::new(element, 0.0);
            }
        }
        // L_x = (L+ + L-)/2 ,  L_y = (L+ - L-)/(2i)
        let mut lx = Mat::<c64>::zeros(n, n);
        let mut ly = Mat::<c64>::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                lx[(row, col)] = (lplus[(row, col)] + lminus[(row, col)]) * c64::new(0.5, 0.0);
                ly[(row, col)] = (lplus[(row, col)] - lminus[(row, col)]) * c64::new(0.0, -0.5);
            }
        }
        let u = real_transform(l);
        Ok(Self {
            l,
            components: [
                congruence(&u, &lx),
                congruence(&u, &ly),
                congruence(&u, &lz),
            ],
        })
    }

    /// Functions in the shell, `2l + 1`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        2 * self.l + 1
    }

    /// `max_{a<b} ‖[L_a, L_b] − i ε_{abc} L_c‖_max` — the `su(2)` algebra,
    /// MEASURED. It is what makes the complex→real transformation
    /// self-checking: a wrong `U` breaks the algebra, a merely unconventional
    /// one does not.
    #[must_use]
    pub fn algebra_defect(&self) -> f64 {
        let n = self.dimension();
        let mut worst = 0.0f64;
        for (a, b, c, sign) in [
            (0usize, 1usize, 2usize, 1.0f64),
            (1, 2, 0, 1.0),
            (2, 0, 1, 1.0),
        ] {
            for row in 0..n {
                for col in 0..n {
                    let mut commutator = c64::new(0.0, 0.0);
                    for t in 0..n {
                        commutator += self.components[a][(row, t)] * self.components[b][(t, col)]
                            - self.components[b][(row, t)] * self.components[a][(t, col)];
                    }
                    let expected = self.components[c][(row, col)] * c64::new(0.0, sign);
                    worst = worst.max((commutator - expected).norm());
                }
            }
        }
        worst
    }

    /// `‖L² − l(l+1)·1‖_max`, MEASURED.
    #[must_use]
    pub fn casimir_defect(&self) -> f64 {
        let n = self.dimension();
        let target = (self.l * (self.l + 1)) as f64;
        let mut worst = 0.0f64;
        for row in 0..n {
            for col in 0..n {
                let mut value = c64::new(0.0, 0.0);
                for axis in 0..3 {
                    for t in 0..n {
                        value += self.components[axis][(row, t)] * self.components[axis][(t, col)];
                    }
                }
                let expected = if row == col {
                    c64::new(target, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                };
                worst = worst.max((value - expected).norm());
            }
        }
        worst
    }

    /// `max_a ‖L_a − L_aᴴ‖_max`, MEASURED. `L⃗` is Hermitian; this is asserted,
    /// never imposed.
    #[must_use]
    pub fn hermiticity_defect(&self) -> f64 {
        let n = self.dimension();
        let mut worst = 0.0f64;
        for axis in 0..3 {
            for row in 0..n {
                for col in 0..n {
                    worst = worst.max(
                        (self.components[axis][(row, col)]
                            - self.components[axis][(col, row)].conj())
                        .norm(),
                    );
                }
            }
        }
        worst
    }

    /// The Wigner rotation `D(R) = exp(+i θ n̂·L⃗)` of this shell, built in the
    /// eigenbasis of `n̂·L⃗` — which is exact, because `n̂·L⃗` has integer
    /// eigenvalues `−l … +l`.
    ///
    /// It satisfies `S(R·geometry) = D(R)ᴴ S(geometry) D(R)` against the
    /// production overlap integrals, shell by shell.
    ///
    /// # The `+`, and the step that inverts it (RESOLVED)
    ///
    /// The ACTIVE rotation of a basis function is `U = exp(−iθ n̂·L⃗)`, not
    /// `exp(+…)`. That is settled in closed form at `l = 1` by
    /// `the_active_rotation_of_a_p_function_is_plain_geometry`: a real `p`
    /// combination is `f(r) = v⃗·r`, so `𝓡f(r) = f(R⁻¹r) = (Rv⃗)·r` must send
    /// the coefficient vector to the GEOMETRICALLY rotated one, and
    /// `exp(−iθ n̂·L⃗)` does it to **8.882e-16** while `exp(+iθ n̂·L⃗)` misses by
    /// **7.683e-1**. So `L⃗`, the complex→real transform and the `p` ordering
    /// are all correct as they stand.
    ///
    /// **The inversion is at the similarity transform**, and specifically
    /// here: the rotated molecule's AOs are NOT the actively rotated
    /// originals. They are the SAME lab-fixed angular functions placed at
    /// rotated centres. Writing the two-centre integral
    /// `T_{ab}(d⃗) = ∫ χ_a(r⃗) χ_b(r⃗ − d⃗)` and substituting `r⃗ = R u⃗`,
    ///
    /// ```text
    ///   χ_a(R u⃗) = Σ_c χ_c(u⃗) [U(R⁻¹)]_{ca} = Σ_c χ_c(u⃗) (Uᴴ)_{ca}
    ///   ⇒  T(R d⃗) = U T(d⃗) Uᴴ
    /// ```
    ///
    /// — `U(R⁻¹) = Uᴴ` lands on BOTH indices. So the object that belongs in
    /// the familiar `Dᴴ S D` shape is `D = Uᴴ = exp(+iθ n̂·L⃗)`, which is what
    /// this routine returns and what the overlap gate measures at 1.110e-15.
    /// The earlier derivation that predicted the other sign had substituted
    /// `⟨𝓡φ_μ|𝓡φ_ν⟩` for the rotated molecule's overlap — treating the moved
    /// basis as actively rotated functions rather than lab-fixed ones at moved
    /// centres — and that single identification is the whole discrepancy.
    ///
    /// None of it ever touched `L⃗`, which is what `L⃗·S⃗` contracts:
    /// [`AngularMomentum::algebra_defect`] pins it up to a basis change, the
    /// `p`-ordering probe pins the basis against the production overlap, and
    /// the `l = 1` geometry test above pins the active sense. This routine
    /// exists ONLY for the gate; `L⃗·S⃗` does not call it.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for a zero axis; anything the Hermitian
    /// eigensolver raises.
    pub fn wigner(&self, axis: [f64; 3], angle: f64) -> Result<Mat<c64>> {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if !(norm > 0.0) {
            return Err(GxtbError::InvalidInput(
                "the rotation axis of a Wigner matrix must be non-zero".to_string(),
            ));
        }
        let n = self.dimension();
        let mut generator = Mat::<c64>::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let mut value = c64::new(0.0, 0.0);
                for component in 0..3 {
                    value += self.components[component][(row, col)]
                        * c64::new(axis[component] / norm, 0.0);
                }
                generator[(row, col)] = value;
            }
        }
        let mut identity = Mat::<c64>::zeros(n, n);
        for index in 0..n {
            identity[(index, index)] = c64::new(1.0, 0.0);
        }
        let eigen = crate::periodic::complex::generalized_hermitian_eigen(&generator, &identity)?;
        let mut out = Mat::<c64>::zeros(n, n);
        for index in 0..n {
            // `+`, measured against the production integrals; see the doc.
            let phase = angle * eigen.values[index];
            let factor = c64::new(phase.cos(), phase.sin());
            for row in 0..n {
                for col in 0..n {
                    out[(row, col)] +=
                        eigen.vectors[(row, index)] * eigen.vectors[(col, index)].conj() * factor;
                }
            }
        }
        Ok(out)
    }
}

/// `L⃗·S⃗` on one shell's SPINOR space (`2(2l+1)` functions), in units of `ζ`.
///
/// The layout is spin-major: function `(σ, a)` sits at index `σ·(2l+1) + a`,
/// so the `2×2` spin structure is the outer block structure and
/// [`super::noncollinear::SpinBlockOperator`]'s convention is the one in use.
///
/// ```text
///   (L⃗·S⃗)^{αα} = +½ L_z      (L⃗·S⃗)^{αβ} = ½ (L_x − i L_y) = ½ L_-
///   (L⃗·S⃗)^{βα} = ½ L_+       (L⃗·S⃗)^{ββ} = −½ L_z
/// ```
#[derive(Clone, Debug)]
pub struct SpinOrbitShell {
    /// The shell's angular momentum.
    pub l: usize,
    /// `L⃗·S⃗`, `2(2l+1)` square.
    pub matrix: Mat<c64>,
}

impl SpinOrbitShell {
    /// Build `L⃗·S⃗` for a shell.
    ///
    /// # Errors
    /// Anything [`AngularMomentum::new`] refuses.
    pub fn new(l: usize) -> Result<Self> {
        let angular = AngularMomentum::new(l)?;
        let m = angular.dimension();
        let n = 2 * m;
        let mut matrix = Mat::<c64>::zeros(n, n);
        let half = c64::new(0.5, 0.0);
        let half_i = c64::new(0.0, 0.5);
        for row in 0..m {
            for col in 0..m {
                let lx = angular.components[0][(row, col)];
                let ly = angular.components[1][(row, col)];
                let lz = angular.components[2][(row, col)];
                matrix[(row, col)] = lz * half;
                matrix[(m + row, m + col)] = -lz * half;
                matrix[(row, m + col)] = lx * half - ly * half_i;
                matrix[(m + row, col)] = lx * half + ly * half_i;
            }
        }
        Ok(Self { l, matrix })
    }

    /// Spinor functions in the shell, `2(2l+1)`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        2 * (2 * self.l + 1)
    }

    /// The eigenvalues of `L⃗·S⃗`, ascending, in units of `ζ`.
    ///
    /// # Errors
    /// Anything the Hermitian eigensolver raises.
    pub fn eigenvalues(&self) -> Result<Vec<f64>> {
        let n = self.dimension();
        let mut identity = Mat::<c64>::zeros(n, n);
        for index in 0..n {
            identity[(index, index)] = c64::new(1.0, 0.0);
        }
        Ok(crate::periodic::complex::generalized_hermitian_eigen(&self.matrix, &identity)?.values)
    }

    /// `J⃗ = L⃗ + S⃗` on the same spinor space.
    ///
    /// # Errors
    /// Anything [`AngularMomentum::new`] refuses.
    pub fn total_angular_momentum(&self) -> Result<[Mat<c64>; 3]> {
        let angular = AngularMomentum::new(self.l)?;
        let m = angular.dimension();
        let n = 2 * m;
        // The Pauli matrices, halved.
        let spin: [[[c64; 2]; 2]; 3] = [
            [
                [c64::new(0.0, 0.0), c64::new(0.5, 0.0)],
                [c64::new(0.5, 0.0), c64::new(0.0, 0.0)],
            ],
            [
                [c64::new(0.0, 0.0), c64::new(0.0, -0.5)],
                [c64::new(0.0, 0.5), c64::new(0.0, 0.0)],
            ],
            [
                [c64::new(0.5, 0.0), c64::new(0.0, 0.0)],
                [c64::new(0.0, 0.0), c64::new(-0.5, 0.0)],
            ],
        ];
        let mut out = [
            Mat::<c64>::zeros(n, n),
            Mat::<c64>::zeros(n, n),
            Mat::<c64>::zeros(n, n),
        ];
        for axis in 0..3 {
            for sigma in 0..2 {
                for tau in 0..2 {
                    for row in 0..m {
                        for col in 0..m {
                            let mut value = spin[axis][sigma][tau]
                                * if row == col {
                                    c64::new(1.0, 0.0)
                                } else {
                                    c64::new(0.0, 0.0)
                                };
                            if sigma == tau {
                                value += angular.components[axis][(row, col)];
                            }
                            out[axis][(sigma * m + row, tau * m + col)] = value;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// `max(‖[L⃗·S⃗, J²]‖_max, ‖[L⃗·S⃗, J_z]‖_max)` — MEASURED.
    ///
    /// `L⃗·S⃗ = ½(J² − L² − S²)` is a function of `J²` alone on a shell, so both
    /// commutators are exactly zero and neither depends on `ζ` or on the basis
    /// convention. They are the sharpest parameter-free statement available
    /// about this operator.
    ///
    /// # Errors
    /// Anything [`Self::total_angular_momentum`] refuses.
    pub fn commutator_defect(&self) -> Result<f64> {
        let n = self.dimension();
        let j = self.total_angular_momentum()?;
        let mut j_squared = Mat::<c64>::zeros(n, n);
        for axis in 0..3 {
            for row in 0..n {
                for col in 0..n {
                    let mut acc = c64::new(0.0, 0.0);
                    for t in 0..n {
                        acc += j[axis][(row, t)] * j[axis][(t, col)];
                    }
                    j_squared[(row, col)] += acc;
                }
            }
        }
        let mut worst = 0.0f64;
        for other in [&j_squared, &j[2]] {
            for row in 0..n {
                for col in 0..n {
                    let mut commutator = c64::new(0.0, 0.0);
                    for t in 0..n {
                        commutator += self.matrix[(row, t)] * other[(t, col)]
                            - other[(row, t)] * self.matrix[(t, col)];
                    }
                    worst = worst.max(commutator.norm());
                }
            }
        }
        Ok(worst)
    }
}

/// The `L⃗·S⃗` eigenvalue of one `j` in units of `ζ`:
/// `½[j(j+1) − l(l+1) − ¾]`.
///
/// The Landé interval rule in the only form that matters here — a RATIO fixed
/// by `j` alone, which no choice of `ζ` can move.
#[must_use]
pub fn lande_eigenvalue(l: usize, two_j: usize) -> f64 {
    let j = two_j as f64 / 2.0;
    let lf = l as f64;
    0.5 * (j * (j + 1.0) - lf * (lf + 1.0) - 0.75)
}
