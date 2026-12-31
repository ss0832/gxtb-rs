# Results of the formal verification

Written by `verify.py --write`. What the domains mean and what is not covered is in README.md.

## Integers

### packed-history

The packed upper triangle of a symmetric n x n operator uses every slot of its n(n+1)/2 words exactly once: row i occupies the n - i words that follow row i - 1, for every n.

- Proved: 12 statements
- Read from: `src/accel/history.rs`
- Deliberate fault, row offset i(i-1)/2: counterexample row_base: subtraction at offset 62: [n = 2, i = 0]
- Deliberate fault, row offset i(i+1): counterexample row i + 1 starts where row i ends: i = 0, n = 2
- Deliberate fault, block length n(n-1)/2: counterexample the last row ends at the block length: half = 1, m = 0, n = 1

### packed-pairs

The packed lower-triangle index a(a+1)/2 + b is symmetric in its pair, stays below N(N+1)/2 for indices below N, and maps different unordered pairs to different words. The four copies in the source agree.

- Proved: 12 statements
- Read from: `src/formula/repulsion.rs`, `src/parameters.rs`, `src/virtual_orbitals/atomic_eri.rs`, `src/virtual_orbitals/gaussians.rs`
- Deliberate fault, missing min: counterexample gaussians::pair_index equals atomic_eri::pair: a = 1, b = 0, n = 2
- Deliberate fault, a a / 2 instead of a (a + 1) / 2: counterexample gaussians::pair_index equals atomic_eri::pair: a = 0, b = 1, n = 2

### eeqbc-radius-pairs

The one-based EEQ-BC radius lookup returns, for every pair of atomic numbers of type u8, the word that the zero-based packed index gives, and 0 when an atomic number is 0 or beyond the table. No input panics.

- Proved: 13 statements
- Read from: `src/formula/eeqbc.rs`, `src/formula/eeqbc_data.rs`
- Deliberate fault, zero-based index into a one-based table: counterexample path 1: the word of the pair: z1 = 102, z2 = 102
- Deliberate fault, no guard for atomic number zero: counterexample path 0: subtraction at offset 410: [z2 = 0, z1 = 0]

### plane-jet

The coefficient of x^a y^b of a two-variable Taylor expansion has its own slot below (n+1)(n+2)/2 for a + b <= n, and lower degrees come first.

- Proved: 4 statements
- Read from: `src/magnetic/commensurate/peierls_response/fourth.rs`
- Deliberate fault, degree(degree-1)/2: counterexample index: subtraction at offset 93: [y = 0, order = 0, x = 0]

### torus-index

On a torus of f1 x f2 x f3 cells the linear index and the cell coordinates are inverse to each other. The index maps of dfpt::phased, dfpt::field, phonon::supercell and dfpt::berry_dipole are the same map.

- Proved: 26 statements
- Read from: `src/dfpt/berry_dipole.rs`, `src/dfpt/field.rs`, `src/dfpt/phased.rs`, `src/phonon/supercell.rs`
- Deliberate fault, strides in the wrong order: counterexample src/dfpt/phased.rs: index: multiplication at offset 109: [f2 = 4294967297, f3 = 6, c1 = 2, f1 = 4, c3 = 0, c2 = 4294967295, mod0 = [else -> 0], div0 = [(6, 4) -> 1, (8589934592, 4294967297) -> 1, (6, 
- Deliberate fault, missing modulus: counterexample src/dfpt/field.rs: coordinates of an index: c1 = 1, c2 = 0, c3 = 0, f1 = 2, f2 = 1, f3 = 1
- Deliberate fault, wrong stride of the first axis: counterexample src/dfpt/berry_dipole.rs: coordinates of an index: c1 = 2, c2 = 1, c3 = 0, f1 = 3, f2 = 4, f3 = 3
- Deliberate fault, last axis not wrapped: counterexample src/phonon/supercell.rs: distant index: conversion at offset 308: [f2 = 2305843009213693951, c2 = 2305843009213693950, f1 = 2, f3 = 1, t1 = 0, c1 = 1, c3 = 0, t3 = -1, t2 = 0, div0 = [(-1, 1) -> -1, e

### torus-group

Adding and subtracting cells of the torus is addition modulo the replication on every axis: (a + b) - b = a, a + b = b + a, a + (-a) = 0 and a + (b + c) = (a + b) + c. `difference(from, to)` is `to - from`.

- Proved: 17 statements
- Read from: `src/dfpt/field.rs`, `src/dfpt/phased.rs`
- Deliberate fault, sign dropped: counterexample (a + b) - b = a: a1 = 4611686018427387902, a2 = 2305843009213693952, a3 = 4611686018427387901, b1 = 1, b2 = 2305843009213693951, b3 = 2305843009213693952, f1 = 4611686018427387903, f2 = 46116860184273
- Deliberate fault, difference in the wrong direction: counterexample difference(from, to) = to - from: a1 = 0, a2 = 1, a3 = 0, b1 = 2, b2 = 0, b3 = 2, f1 = 3, f2 = 4611686018427387903, f3 = 3

### k-plus-q

The grid index of k + q wraps with the non-negative remainder for every shift up to 10^12, without overflow, and the wrap of the Berry-dipole mesh is the same function.

- Proved: 5 statements
- Read from: `src/dfpt/berry_dipole.rs`, `src/dfpt/ground_state.rs`
- Deliberate fault, single remainder: counterexample k_plus_q_index: conversion at offset 32: [count = 4503599627370496, shift = -1, base = 0, div0 = [else -> 0]]
- Deliberate fault, remainder added twice: counterexample berry_dipole::index is the same wrap: base = 0, count = 2, shift = -999999999999

### lattice-enumeration

The streamed lattice translations start with the home cell and then visit every other cell of the box |n_a| <= b_a exactly once in lexicographic order, for every box the size check accepts.

- Proved: 17 statements
- Read from: `src/periodic/neighbors.rs`
- Deliberate fault, home cell not skipped: counterexample the cell determines the position (1): b1 = 1, b2 = 1, b3 = 1, index = 15
- Deliberate fault, off by one in the width: counterexample the cell determines the position (1): b1 = 1, b2 = 0, b3 = 0, index = 2

### cartesian-tensor

The flat position of a Cartesian index tuple and its inverse undo each other for every tensor rank from 1 to 8.

- Proved: 24 statements
- Read from: `src/multipole.rs`
- Deliberate fault, base 2: counterexample inverse, rank 2: a0 = 2, a1 = 2
- Deliberate fault, first index fastest: counterexample range, rank 1: a0 = 1

### parameter-tables

The element, shell and primitive offsets of the parameter tables are different for different (element, shell, primitive) and never overflow, for every atomic number of type u8.

- Proved: 38 statements
- Read from: `src/parameters.rs`
- Deliberate fault, shell stride missing: counterexample h0_diatomic_channel_index: different entries: p = 0, p2 = 0, s = 1, s2 = 0, z = 1, z2 = 2

### quartic-samples

The sampled positions k * pool / taken of the quartic permutation check increase strictly and stay inside the pool, so the running offset never goes below zero and no product overflows for tensors the size limit admits.

- Proved: 5 statements
- Read from: `src/response/quartic_force.rs`
- Deliberate fault, one position too far: counterexample inside the pool: k = 0, pool = 1, taken = 1
- Deliberate fault, running offset not advanced: counterexample positions increase: k = 0, pool = 268435456, rest = 0, taken = 268435456

### cubic-samples

The number of index triples a < b < c with a below `leading` is C(n,3) - C(n - leading,3), the bound the cubic report puts on its sample count, and the subtraction never goes below zero for leading <= n.

- Proved: 11 statements
- Read from: `src/response/cubic_force.rs`
- Deliberate fault, binomial of n - leading + 1: counterexample no triples without leading coordinates:

### cell-grid

Coarsening the bin grid of the neighbour list ends with at least one bin per axis and at most the allowed number of bins, so the bin count cannot overflow. Every step shrinks the largest axis.

- Proved: 14 statements
- Read from: `src/periodic/neighborlist.rs`
- Deliberate fault, rounding down: counterexample path 1: at least one bin per axis: cap = 1, n1 = 1, n2 = 1, n3 = 2

### grid-sizes

The number of points of a grid with given divisions is computed exactly or refused: no wrapped product is ever used as a size, whatever divisions of type usize are given.

- Proved: 7 statements
- Read from: `src/periodic/kpoints.rs`
- Deliberate fault, unchecked product: counterexample path 0: multiplication at offset 140: [n1 = 18446744073709551615, n2 = 18446744073709551615, n3 = 0]

### k-negation

In units of 1/(2N) the reduced index of -k is the negative of that of k modulo 2N. Negating twice gives the point back, and a point is its own partner exactly when every coordinate of 2k is a reciprocal lattice vector.

- Proved: 6 statements
- Read from: `src/periodic/kpoints.rs`
- Deliberate fault, modulus N for the negative: counterexample negative of a reduced index: n = 2, size = 2

### k-reduction-loop

For a grid of any size whose points are different and closed under k -> -k, the loop keeps the earlier point of every pair {k, -k} once with the weight of both, and every self-paired point once with its own weight.

Limits: Induction over the loop index: the loop body is executed once on a symbolic state that satisfies the invariant. The hash map is modelled as the function from a point to its position.

- Proved: 42 statements
- Read from: `src/periodic/kpoints.rs`
- Deliberate fault, self-paired points counted twice: counterexample 4 points, path 1: weight: consumed = Store(K(Int, True), 3, False), count = 4, slot = 3
- Deliberate fault, partner not marked: counterexample 4 points, path 1: invariant: consumed = Store(K(Int, False), 0, True), count = 4, slot = 1, t = 2

## Machine words

### fermion-signs

`annihilate` and `create` satisfy the canonical anticommutation relations on every 16-bit determinant and for every pair of orbitals: {a_p, a_q} = 0, {c_p, c_q} = 0 and {a_p, c_q} = delta_pq.

- Proved: 42 statements
- Read from: `src/magnetic/mcd/molecular_curie.rs`
- Deliberate fault, occupation counted up to and including the orbital: counterexample a_p c_p + c_p a_p = 1: det = 8192, p = 15, q = 15
- Deliberate fault, no sign: counterexample annihilate: order changes the sign: det = 16386, p = 14, q = 1
- Deliberate fault, creation leaves the word unchanged: counterexample create: order changes the sign: det = 0, p = 3, q = 12

### time-reversal

Time reversal of a determinant of n <= 7 spatial orbitals keeps the electron number, squares to (-1)^N, and turns c_p(alpha) into c_p(beta) and c_p(beta) into -c_p(alpha), with exactly the signs `time_reversal` returns.

Limits: The search for the reversed determinant is assumed to succeed; the claim shows that its electron number is the one of the complete list.

- Proved: 168 statements
- Read from: `src/magnetic/mcd/molecular_curie.rs`
- Deliberate fault, sign from the beta count alone: counterexample n = 1: twice: det = 2
- Deliberate fault, spin blocks not exchanged: counterexample n = 1: twice: det = 2

### one-body-lift

The one-body operator of the g-tensor model carries the sign of c_p a_q on every 64-bit determinant: it equals the parity of the occupied orbitals strictly between p and q.

- Proved: 4 statements
- Read from: `src/spin/g_tensor/degenerate.rs`
- Deliberate fault, creation counted in the original determinant: counterexample sign of c_p a_q: det = 4294967297, p = 62, q = 0

## Binary64 facts

### signed-zero-terms

Leaving out products with a zero factor does not change one bit of a sum of finite binary64 terms that starts at +0.0: the running sum is never -0.0, and adding a zero of either sign returns the same bits. The sparse Taylor convolution relies on this.

Limits: Statement about IEEE 754 addition with round-to-nearest, as the comment in jet::algebra argues it. That the two loops add the same remaining terms in the same order is checked by the claim jet-product.

- Proved: 5 statements
- Read from: 

### hinge-rounding

(x + |x|) * 0.5 is exactly max(x, 0) in binary64 for |x| < 2^1023, so the hinge of the COSMO-RS interaction adds no rounding error. `!(x > 0.0)` is true for every NaN, so such guards refuse NaN.

- Proved: 3 statements
- Read from: 

### grid-rounding

Reading a grid index back from its fractional coordinate is exact: for 0 <= n < N <= 2^40 the binary64 value of 2N (n/N), or of the Monkhorst-Pack coordinate times 2N, lies within 1/4 of the integer that `round` then returns.

Limits: Uses the standard error bound |fl(x op y) - x op y| <= 2^-53 |x op y| for results in the normal range.

- Proved: 8 statements
- Read from: 
- Deliberate fault, half the resolution: counterexample coordinates are read in units of 1/(2N): a Monkhorst-Pack point of an even grid lies halfway between two units: f N = 1/2 for n = 2, N = 2

## Finite cases

### axis-pair-maps

The maps from unordered axis or slot pairs to list positions are symmetric and use every position once; each list entry finds its own position. The Levi-Civita symbols agree with their determinant form.

- Proved: 138 statements
- Read from: `src/dfpt/field_beta.rs`, `src/magnetic/giao.rs`, `src/magnetic/gradient.rs`, `src/response/assembly_2np2.rs`, `src/response/second_hyperpolarizability.rs`
- Deliberate fault, two entries exchanged: counterexample SECOND_POWERS entry of (0, 2):
- Deliberate fault, sign of one permutation: counterexample src/magnetic/gradient.rs: levi_civita(2, 0, 1):

### index-permutations

The permutation lists of three and four tensor indices hold each of the 6 or 24 permutations once, and `6 - i - j - k` never goes below zero.

- Proved: 6 statements
- Read from: `src/response/dynamic_beta.rs`, `src/response/dynamic_hyperpolarizability.rs`, `src/response/second_hyperpolarizability.rs`
- Deliberate fault, one exclusion missing: counterexample src/response/dynamic_hyperpolarizability.rs: no panic: a subtraction or an index leaves its range

### quartic-count

The number of index quadruples a <= b <= c <= d below n is n(n+1)(n+2)(n+3)/24. Both sides are polynomials of degree four in n, so agreement at n = 0..8 settles every n; the listed quadruples are sorted and different.

Limits: The degree argument is made here in words: four nested index ranges with affine bounds.

- Proved: 18 statements
- Read from: `src/response/quartic_force.rs`
- Deliberate fault, strict last index: counterexample count for n = 1: 0 rows, formula 1

### jet-tables

For every Taylor shape Jet<D, ORDER, N> written in the library with at most 100 coefficients, the coefficient count is binomial(D + ORDER, ORDER), the index list is the complete graded list, the closed-form rank inverts it, and the product, partner, factorial and pair tables are the ones addition of exponents defines.

Limits: A finite check of the shapes in use, not a proof for all D and ORDER. Larger shapes are covered by the claim jet-rank through the rank formula.

- Proved: 2924 statements
- Read from: `src/jet/tables.rs`
- Deliberate fault, rank without the last leading component: counterexample Jet<2, 1, 3>: products of (0, 0):
- Deliberate fault, successor loses the tail: counterexample Jet<2, 2, 6>: list:
- Deliberate fault, one partner too many: counterexample Jet<1, 1, 2>: partners of (1,): 2 partners, not 1
- Deliberate fault, factorial stops early: counterexample Jet<1, 2, 3>: factorial of (2,):

### jet-rank

For every larger shape in the library, the closed-form rank enumerates the complete graded list and rejects a degree above the truncation order; coefficient positions fit the 16-bit table entries.

Limits: A finite check of the shapes in use.

- Proved: 341 statements
- Read from: `src/jet/tables.rs`
- Deliberate fault, degree offset: counterexample rank of (1, 0, 0, 0, 0): Some[6usize]

### k-reduction-grids

For every grid up to 6 x 6 x 6 and both grid kinds, the reduction returns each pair {k, -k} once with the summed weight. The whole function is executed, with exact fractions as coordinates.

- Proved: 604 statements
- Read from: `src/periodic/kpoints.rs`
- Deliberate fault, lookup in units of 1/N, as before 0.6.0: counterexample MonkhorstPack (1, 1, 2): kept 2 points, expected 1; first difference [((0.0, 0.0, -0.25), 1.0), ((0.0, 0.0, -0.25), 3.0)]
- Deliberate fault, weight of the partner dropped: counterexample GammaCentered (1, 1, 3): kept 2 points, expected 2; first difference [((0.0, 0.0, 0.3333333333333333), 2.0), ((0.0, 0.0, 0.3333333333333333), 5.0)]

### sqrt-pi-constant

The decimal SQRT_PI in the source is the binary64 square root of the binary64 PI. It is the neighbour of the number nearest to the exact root, a relative difference below 2^-52.

- Proved: 2 statements
- Read from: `src/formula/special.rs`
- Deliberate fault, last digits: counterexample square root of PI: 1.7724538509055179 is not 1.7724538509055159

### exact-factorials

`factorial` returns n! without rounding for n = 0..22 and not for n = 23; the double factorials and binomial coefficients of the Gaussian moments are exact up to n = 10, beyond every power the basis reaches.

- Proved: 135 statements
- Read from: `src/formula/overlap.rs`, `src/multipole.rs`, `src/response/conventions.rs`
- Deliberate fault, product starts at zero: counterexample factorial(0): 0.0

## Real-number formulas

### coordination-derivatives

First and second derivatives of the logistic, erf and cut coordination counts, by distance and by covalent radius, are the derivatives of the counts.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The logistic count is replaced by its limit beyond |x| = 50; the step there is not covered.

- Proved: 13 statements
- Read from: `src/coordination.rs`, `src/formula/special.rs`
- Deliberate fault, factor of the logistic derivative: counterexample d logistic_coordination / d r = logistic_coordination_radial_derivative: left 0.0, right 102.31496900545945 at r = 1.8734, threshold = 0.574812, steepness = -51.1575
- Deliberate fault, sign of the radius power term: counterexample d d4_erf_count_with_radius / d rcov = d4_erf_count_rcov_derivative: left 0.4664971388013716, right 0.344190442683945 at r = 1.90542, rcov = 1.6963, steepness = 1.40458, power = 1.22382
- Deliberate fault, cut count derivative reflected: counterexample d cut_coordination_number / d cn = dcut_coordination_number_dcn: left 0.8145454257113329, right 0.18545457428866707 at cn = -0.278581, cutoff = 1.20124

### element-scaling-derivatives

The coordination-number and charge derivatives of the scaled repulsion exponent, the effective nuclear charge, the Hubbard scaling and the square-root shifts of the parameters are correct to second order.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered.

- Proved: 8 statements
- Read from: `src/formula/charge.rs`, `src/parameters.rs`
- Deliberate fault, factor of the square root: counterexample d sqrt_coordination_shift / d cn = sqrt_coordination_shift_derivative: left 0.20612400754576243, right 0.41224801509152487 at cn = 4.88414
- Deliberate fault, second derivative of the hardness: counterexample d gxtb_effective_coulomb_eta_deriv_cn / d cn = gxtb_effective_coulomb_eta_deriv2_cn: left -0.03250763796291743, right -0.06717855086782357 at eta = 1.90542, scale = 0.602269, cn = 4.27062

### charge-order-derivatives

Energy, potential and Hessian of the third- and fourth-order onsite charge terms, and the onsite switch with its first three derivatives, are successive derivatives.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered.

- Proved: 7 statements
- Read from: `src/formula/charge.rs`, `src/formula/special.rs`, `src/formula/thirdorder.rs`
- Deliberate fault, fourth-order potential: counterexample d e_fourth / d q = v_fourth: left 0.6944015891847092, right 1.041602383777064 at q = 1.90542, gamma = 0.602269
- Deliberate fault, third derivative of the switch: counterexample d d2switch_first_order_dq / d q = d3switch_first_order_dq: left 0.6273792263530997, right -0.06284779054580723 at q = 1.90542, kdis = 0.602269, kx = 1.40458, ks = 1.22382

### coulomb-kernel-derivatives

All first and second derivatives of the damped effective Coulomb kernel in the distance and both hardnesses, for every positive exponent, are derivatives of the kernel; so are those of the undamped kernel.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered.

- Proved: 12 statements
- Read from: `src/formula/charge.rs`
- Deliberate fault, mixed derivative of the average: counterexample d gxtb_effective_coulomb_gamma_deriv_eta_i / d b = gxtb_effective_coulomb_gamma_second_derivatives: left -2.1463030079644275e-05, right -3.512277388334333e-05 at r = 3.91251, a = 1.37102, b = 1.73206,
- Deliberate fault, damping left out of the radial part: counterexample d gxtb_effective_coulomb_gamma_deriv_r / d r = gxtb_effective_coulomb_gamma_second_derivatives: left 0.033238914661590645, right 0.033309637631979125 at r = 3.91251, a = 1.37102, b = 1.73206, g = 2.57
- Deliberate fault, harmonic average differentiated by the other hardness: counterexample d harmonic_hubbard_average / d a = harmonic_hubbard_average_deriv_eta_i: left 0.33545496206537084, right 0.6972731356117361 at a = 2.44562, b = 1.6963

### third-order-kernel-derivatives

The third-order pair kernel, its hardness derivative tau3 and every distance and hardness derivative of both are correct.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered.

- Proved: 16 statements
- Read from: `src/formula/thirdorder.rs`
- Deliberate fault, hardness derivative without its inner factor: counterexample d gamma3_offsite / d ui = tau3_i_offsite: left 5.047246217421885, right 10.09449243484377 at r = 1.90542, ui = 0.602269, uj = 1.40458, k3 = 1.22382, kx = -0.278581
- Deliberate fault, second derivative of the reduced function: counterexample d tau3_offsite_g_deriv / d u = tau3_offsite_g_deriv2: left 0.14885207920326474, right -0.12161250996194854 at u = 1.90542
- Deliberate fault, mixed derivative without the second term: counterexample d tau3_offsite_deriv_h / d r = tau3_offsite_deriv_r_deriv_h: left -0.15758140221738307, right -0.14794899721996674 at r = 3.91251, h = 1.40596

### basis-and-hamiltonian-derivatives

The effective charge of the adaptive basis, the shell levels, the shell polynomials and the anisotropy damping of the core Hamiltonian have the derivatives the source uses.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The diagnostic environment variables are taken as unset.

- Proved: 11 statements
- Read from: `src/formula/h0.rs`, `src/formula/qvszp.rs`, `src/formula/special.rs`
- Deliberate fault, quadratic charge term: counterexample d qvszp_qeff_value / d q = qvszp_dqeff_dq: left -1.1966713011085024, right 2.0786615738617478 at q = 1.90542, cn = 3.28778, k0 = 1.40458, k1 = 1.22382, k2 = -0.278581, k3 = 1.20124
- Deliberate fault, distance factor of the shell polynomial: counterexample d shell_polynomial / d r = shell_polynomial_deriv_r: left 1.311607627856402, right 1.2145889714186149 at element = 1.90542, shell = 0.602269, r = 2.15764, radius = 2.0537

### charge-model-derivatives

The fractional counts, the capacitance switch and the multipole damping of the charge models have the first and second derivatives the source uses.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The diagnostic environment variables are taken as unset.

- Proved: 24 statements
- Read from: `src/formula/charge.rs`, `src/formula/eeqbc.rs`, `src/formula/multipole.rs`, `src/formula/special.rs`, `src/integrals/mod.rs`, `src/integrals/state_generation.rs`
- Deliberate fault, second derivative of the count: counterexample d erf_count_deriv / d r = erf_count_deriv2: left 0.5310808943501777, right -0.5310808943501778 at r = 1.90542, rc = 1.6963
- Deliberate fault, damping derivative without the exponent: counterexample d damping_at_distance / d r = damping_distance_derivs: left 0.003526866637031262, right 0.0018685596441765607 at r = 1.90542, r0 = 0.602269, a0 = 1.40458, a1 = 1.22382, a2 = -0.278581, a3 = 1.20124, b

### screened-coulomb-derivatives

The five derivatives of erf(r sqrt(s))/r used by the charge model are correct in both branches; in the series branch the distance derivatives are those of the truncated series.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The hardness derivatives use the closed form in both branches, so in the series branch they differ from the derivative of the truncated series by its remainder; that remainder is not bounded here.

- Proved: 9 statements
- Read from: `src/formula/eeqbc.rs`, `src/formula/special.rs`
- Deliberate fault, recurrence of the series slope: counterexample d screened_coulomb_value / d r = screened_coulomb_derivatives: left -0.009398930641964313, right 0.02822109387338205 at r = 0.121101, s = 0.220262
- Deliberate fault, closed-form curvature: counterexample d screened_coulomb_derivatives / d r = screened_coulomb_derivatives: left 0.1921554909405291, right 0.19224522452718468 at r = 2.17714, s = 1.72043

### exchange-kernel-derivatives

The range-separated exchange kernel, its hardness average and the bond-order correction kernel have the derivatives the source uses.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. At r = 0 the distance derivatives return 0 by definition; the claim is for r > 0.

- Proved: 7 statements
- Read from: `src/formula/fock/mod.rs`, `src/formula/fock/ofx_bocorr.rs`, `src/formula/special.rs`, `src/nn/kernel_hubbard.rs`
- Deliberate fault, derivative of the denominator: counterexample d mfx_offsite_gamma / d r = mfx_offsite_gamma_deriv_r: left -0.11165951383570899, right -0.11167933729772551 at r = 2.93379, w = 2.02159, r0 = 2.58321, alpha = 0.764168, omega = 0.544284, k0 = 0.84024
- Deliberate fault, hardness average: counterexample d avg_mfx_hardness / d a = avg_mfx_hardness_deriv_first: left 0.3501554206091731, right -0.1349631294253397 at a = 2.44562, b = 1.6963, xi = 1.81603

### network-function-derivatives

The activation, the bounded shifts, the saturation penalty and the radial envelope of the neural-network layer have the derivatives used in training.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The penalty is replaced by its asymptote beyond a scaled argument of 30; the claim is for arguments below it. The inlined exponential nn::simd::exp is taken as the exponential.

- Proved: 9 statements
- Read from: `src/nn/bound.rs`, `src/nn/layers.rs`, `src/nn/model/tangent.rs`, `src/nn/radial.rs`, `src/nn/train.rs`
- Deliberate fault, activation slope: counterexample d silu / d x = silu_derivative: left 1.0852959038568855, right 2.314385238819398 at x = 1.90542
- Deliberate fault, envelope slope: counterexample d envelope / d r = envelope_derivative: left -0.6935018360118321, right -0.4708251933600824 at r = 2.44562, cutoff = 3.60227
- Deliberate fault, penalty of the lower side: counterexample d saturation_penalty_and_gradient / d x = saturation_penalty_and_gradient: left 4.581857417475636e-14, right 2.7526386580560864e-11 at x = 0.943739, bound = 1.13319, warn = 0.703144

### solvation-derivatives

The Born descreening integrand, the Born radius, the P16 kernel, the cavity switch, the Gaussian surface charge and the surface-tension cutoff have the derivatives the source uses.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The 16-term series used next to the inner tangency is not compared with the closed form.

- Proved: 19 statements
- Read from: `src/solvation/born.rs`, `src/solvation/cpcm.rs`, `src/solvation/model.rs`, `src/solvation/smd.rs`
- Deliberate fault, partly buried sphere: counterexample d pair_integrand / d r = pair_integrand: left -0.007111442020515335, right 0.13369439033227803 at r = 1.96453, s = 1.65057, v = 1.82138
- Deliberate fault, Born radius chain factor: counterexample d born_radius_and_slope / d psi = born_radius_and_slope: left 131.07262688333333, right 98.2673465588136 at psi = 0.586995, vdw = 2.47585, offset = 0.262786, factor = 2.0537
- Deliberate fault, P16 distance derivative: counterexample d p16_kernel / d r = p16_kernel: left 0.7719964180695876, right 0.750876163033111 at r = 2.44562, ab = 1.6963
- Deliberate fault, cavity switch slope: counterexample d smoothstep / d t = smoothstep_derivative: left 1.7213970684291517, right 4.328044956937117 at t = 0.602269

### gaussian-surface-derivatives

The radial gradient of the Gaussian surface charge is the derivative of its potential in both branches.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. In the series branch the gradient is compared with the derivative of the truncated series.

- Proved: 2 statements
- Read from: `src/formula/special.rs`, `src/solvation/cpcm.rs`
- Deliberate fault, series weight: counterexample d gaussian_coulomb / d d = gaussian_radial_gradient: left -0.0018193824216062567, right -0.0018213254923568258 at zeta = 0.201572, d = 0.295934

### dispersion-derivatives

The coordination weights, the charge scaling and the three-body damping of the dispersion model have the derivatives the source uses, up to third order for the tanh scaling.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The charge scaling is compared where the direct formula is used; the logarithmic fallback for extreme arguments is not covered.

- Proved: 8 statements
- Read from: `src/formula/charge.rs`, `src/formula/d4srev/damping_energy.rs`, `src/formula/d4srev/model.rs`
- Deliberate fault, curvature of the Gaussian weight: counterexample d d4_dweight_cn_dcn / d cn = d4_d2weight_cn_dcn2: left 0.9751536357859325, right 1.4924043784347079 at cn = 1.90542, reference = 0.602269, width = 1.40458
- Deliberate fault, third derivative of the tanh scaling: counterexample d d4_d2zeta_tanh_dx2 / d x = d4_d3zeta_tanh_dx3: left 0.10101865630239248, right 0.04855730088918097 at x = 1.90542, reference = 0.602269, a0 = 1.88092, a1 = 0.489528, x0 = -0.278581, k = 1.20124

### repulsion-derivatives

The repulsion pair kernel has the first and second derivatives by distance and by both exponents that the gradient and Hessian use, and the coordination scaling of the exponents is differentiated correctly.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The guards that keep the distance above 1e-14 are inactive under the hypotheses.

- Proved: 14 statements
- Read from: `src/formula/repulsion.rs`
- Deliberate fault, mixed derivative: counterexample d terms_second / d a = terms_second: left 0.18040524812112158, right 0.1900473322599115 at r = 2.95389, a = 0.720454, t0 = 1.77672, k1 = 1.22382, k2 = -0.278581, k3 = 1.20124, k4 = 1.88748, p1 = 1.405
- Deliberate fault, cubic term of the polynomial: counterexample d terms / d r = terms: left -0.6720339606330206, right -0.5835412482387178 at r = 2.95389, a = 0.720454, t0 = 1.77672, k1 = 1.22382, k2 = -0.278581, k3 = 1.20124, k4 = 1.88748, p1 = 1.40573, p2 = 1.20

### charge-scaling-derivatives

In the ordinary range of charges the first and second charge derivatives of the dispersion charge scaling are those of the scaling function.

Limits: Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt and powf are not covered. The logarithmic fallback for extreme arguments is not covered.

- Proved: 16 statements
- Read from: `src/formula/d4srev/model.rs`
- Deliberate fault, sign of the first derivative: counterexample d d4srev_charge_zeta / d q = d4_charge_zeta_derivative: left -0.4218678470387459, right 0.4218678470387459 at a = 2.88177, c = 0.602269, reference = 2.10688, q = 2.61191
- Deliberate fault, second derivative: counterexample d d4_charge_zeta_derivative / d q = d4_charge_zeta_derivative: left 0.4986197387967027, right 0.3371027292397406 at a = 2.88177, c = 0.602269, reference = 2.10688, q = 2.61191

### jet-product

Multiplying two Taylor jets gives exactly the product of the two polynomials without the terms above the order, for arbitrary coefficients; the variant that skips zero coefficients returns the same sums.

Limits: Real-number statement for up to 20 coefficients (dense) and 4 coefficients (sparse, every pattern of zeros). The source argues separately that skipped terms are signed zeros; the claim signed-zero-terms proves the binary64 fact behind that argument.

- Proved: 464 statements
- Read from: `src/jet/algebra.rs`, `src/jet/tables.rs`
- Deliberate fault, one partner left out: counterexample (1, 1): coefficient (0,): a0 = 1, b0 = 1
- Deliberate fault, sparse loop stops early: counterexample sparse (1, 1): pattern 5: a0 = 0, a1 = -1, b0 = -1, b1 = 0
- Deliberate fault, zero row ends the loop: counterexample sparse (1, 1): pattern 0: a0 = 0, a1 = -1, b0 = -1, b1 = 1

### jet-composition

Horner evaluation of a function of a jet gives the truncated Taylor composition: with f = f0 + delta the result is the sum of g_k/k! delta^k, for arbitrary derivative tables and coefficients.

Limits: Real-number statement for the shapes (1, 1), (1, 2), (1, 4), (2, 2), (2, 3) and (3, 2).

- Proved: 36 statements
- Read from: `src/jet/algebra.rs`, `src/jet/elementary.rs`, `src/jet/mod.rs`, `src/jet/tables.rs`
- Deliberate fault, factorial left out: counterexample (1, 4): coefficient (2,): f1 = 1, g2 = 1
- Deliberate fault, value kept in the increment: counterexample (1, 1): coefficient (0,): f0 = 1, g1 = 1
- Deliberate fault, one order short: counterexample (1, 1): coefficient (0,): g0 = 1, g1 = 0

### jet-derivative-tables

In the derivative table of every elementary function each entry is the derivative of the one before it, up to fourth order, and the first entry is the function itself.

Limits: Real-number statement on the domain of each function (positive argument for ln, sqrt, cbrt, the reciprocal and powf). powi is checked for the exponents -6 to 8, powf for every exponent that is not 0, 1, 2 or 3.

- Proved: 145 statements
- Read from: `src/formula/special.rs`, `src/jet/elementary.rs`
- Deliberate fault, fourth derivative of tanh: counterexample tanh: derivative 4: left -0.4836384913333987, right -1.1321050232554315 at x = 1.90542
- Deliberate fault, third derivative of the square root: counterexample sqrt: derivative 3: left 0.025385330543568493, right 0.016923553695712325 at x = 2.93616
- Deliberate fault, Hermite polynomial: counterexample erf: derivative 4: left -0.9711427288893977, right -1.312994747821477 at x = 1.90542
- Deliberate fault, exponent of powf: counterexample powf: derivative 1: left 0.8141344061876437, right 2.3904270073127214 at x = 2.93616, p = 0.903404

### cavity-switch-shape

The cavity switch runs monotonically from 0 to 1, joins its constant parts with two vanishing derivatives, and s(t) + s(1 - t) = 1.

Limits: Real-number statement: the values the machine returns may leave the range by rounding.

- Proved: 9 statements
- Read from: `src/solvation/cpcm.rs`
- Deliberate fault, one coefficient: counterexample symmetry: t = 1/2

### radial-envelope-shape

The factored radial envelope equals 1 - 28 x^6 + 48 x^7 - 21 x^8, falls from 1 to 0 without leaving that range, is flat to fifth order at the centre and to second order at the cutoff.

Limits: Real-number statement: the values the machine returns may leave the range by rounding.

- Proved: 11 statements
- Read from: `src/nn/radial.rs`
- Deliberate fault, one coefficient of the factored form: counterexample expanded form: x = -1

### multipole-switch-shape

The short-range switch of the periodic multipole sum falls from 1 at its onset to 0 at the cutoff with four vanishing derivatives at both ends, and its derivative is the one the source returns.

Limits: Real-number statement: the values the machine returns may leave the range by rounding.

- Proved: 13 statements
- Read from: `src/formula/multipole.rs`
- Deliberate fault, one coefficient of the polynomial: counterexample derivative: cutoff = 1, r = 0
- Deliberate fault, derivative prefactor: counterexample derivative: cutoff = 1, r = 0

### becke-partition

The two cell functions of an atom pair add up to one for every bond coordinate, and for |mu| <= 1 each lies in [0, 1] whatever the number of smoothing steps.

Limits: Real-number statement: the values the machine returns may leave the range by rounding. The normalised weights of three or more atoms are quotients of these products and are not treated.

- Proved: 8 statements
- Read from: `src/magnetic/quadrature.rs`
- Deliberate fault, one coefficient of the smoothing step: counterexample the step keeps the interval: value = 7/8
- Deliberate fault, even term: counterexample the step is odd: value = 1

### bounded-shift-range

A bounded parameter shift stays strictly inside its bound, is odd and strictly increasing, and is zero for a bound that is not positive.

Limits: Real-number statement: the values the machine returns may leave the range by rounding. In binary64 tanh rounds to 1 for large arguments, so the bound itself can be reached.

- Proved: 4 statements
- Read from: `src/nn/bound.rs`
- Deliberate fault, bound applied inside only: counterexample range: bound = 1/32, sqrt_pi = 2, x = -625/2

### fermi-functions

Electron and hole occupations add up to one and stay in (0, 1) for every energy; the band-structure Fermi function agrees with them, and its window is f(1 - f), the negative derivative of f.

Limits: Real-number statement: the values the machine returns may leave the range by rounding.

- Proved: 12 statements
- Read from: `src/dfpt/boltzmann.rs`, `src/scf/thermal.rs`
- Deliberate fault, occupations exchanged: counterexample electron occupation: left 0.978349483408515, right 0.021650516591485047 at x = 3.81084
- Deliberate fault, window denominator: counterexample window: left 0.021650516591485047, right 0.021181771722806875 at x = 3.81084

### p16-kernel-range

The P16 interaction distance lies above the distance and at most the Born radius above it, equals the Born radius at zero distance, and its slope is at least 1 - zeta = -0.028. (So it is not monotone next to zero.)

Limits: Real-number statement: the values the machine returns may leave the range by rounding.

- Proved: 6 statements
- Read from: `src/solvation/model.rs`
- Deliberate fault, slope: counterexample slope: power16 = 3/4, ratio = 3/4
- Deliberate fault, value without the Born radius: counterexample range: ab = 1/2, power16 = 1, r = 0
