# Periodic g-xTB — theory dossier and frozen conventions

Every convention in the periodic implementation is fixed here; code and tests
reference this file (the sibling of `src/response/THEORY.md`). The official
g-xTB is molecular-only, so the periodic extension has **no oracle**:
correctness is established by the internal-consistency gates of §9.

All quantities in atomic units (Bohr, Hartree) unless stated.

---

## 1. Lattice conventions

- Lattice vectors `a1, a2, a3` are the rows of the 3×3 matrix `A` (ASE
  convention). Cartesian position of a fractional coordinate `f`:
  `r = fᵀ A` (i.e. `r_α = Σ_i f_i A_iα`).
- Reciprocal lattice: `B = 2π (A⁻¹)ᵀ`, rows `b1, b2, b3`, so `a_i · b_j = 2π δ_ij`.
- Cell volume `V = det A` (input validated `> 0`; right-handed cells).
- Lattice translations `T = n1 a1 + n2 a2 + n3 a3`, `n ∈ ℤ³`.
- Extended-XYZ input: `Lattice="ax ay az bx by bz cx cy cz"` in Å (ASE
  convention, row-major), converted to Bohr at parse time like positions.
- 3D periodicity only (`pbc=T T T`); anything else is rejected.

## 2. Term classification: Ewald vs real-space lattice sum

Decided in Phase 0 by asymptotic analysis of the production kernels
(verified numerically, `scratchpad gamma_tail_check.py`):

| Term | Kernel tail | Treatment |
|---|---|---|
| 2nd-order SCC γ (`gxtb_effective_coulomb_gamma`, gexp=1, ω=0.294621155) | `γ − 1/r = −avg⁻¹e^{−ωr}/r² + O(e^{−2ωr})` — **exponential** (fitted rate ≡ ω to 6 digits) | monopole Ewald for `1/r` + real-space sum of `[γ − 1/r]` (§4) |
| EEQ-BC Coulomb `erf(√s·r)/r` | `erf/r − 1/r = −erfc(√s·r)/r` — **Gaussian** | monopole Ewald + real-space `−erfc/r` (§5) |
| EEQ-BC capacitance / CN / qloc | erf-damped bond functions — short-ranged | real-space images |
| 3rd-order offsite γ₃/τ₃ (`k3 h² r e^{−kx·h·r}`) | **explicitly exponential** | real-space images |
| 4th-order | onsite only | unchanged |
| First-order onsite switch | onsite (atomic q) | unchanged (q from periodic Mulliken) |
| Repulsion | exponential kernels, production cutoff 50 bohr | real-space images |
| D4 two-body / ATM | `1/r⁶`, `1/r⁹` — absolutely convergent | real-space images; pairs up to 60 bohr and triangle edges up to 25 bohr are kept, then faded out to 70 and 32 bohr with a C⁴ switch (`formula::d4srev::fade`) |
| CN (g-xTB erf 25 bohr, D4 erf 40 bohr) | erf counting — short-ranged | real-space images incl. self-image |
| Overlap S, H0/EHT | Gaussian overlap decay | real-space image blocks `S(T), H0(T)` (§6) |
| Exchange MFX/OFX/VSH | short-range screened | real-space blocks `F_x(T)` from `P(T)` (§7) |
| ACP, H0-anisotropy | projector/overlap-local | real-space images |
| AES charge–dipole (r⁻²), dipole–dipole & charge–quad (r⁻³) | **conditionally convergent** | multipole Ewald, Phase 6 (§8) |
| AES dipole–quad (r⁻⁴), quad–quad (r⁻⁵) | absolutely convergent | real-space images |

**Key Phase-0 result:** unlike classical Klopman–Ohno (gexp=2, no damping,
whose `[γ−1/r]` tail is algebraic `−⅓η⁻²r⁻³` — the reason periodic GFN1-xTB
[JCTC 2024] needed an R⁻³ generalized Ewald with digamma k=0 regularization),
the g-xTB `exp(−ωr)` softening makes the correction kernel exponential. The
R⁻³ machinery is not needed. Real-space cutoff for `[γ−1/r]`: default
60 bohr (per-pair tail ≤ 3e-11 for the softest η≈0.2; 50 bohr → 8e-10).

## 3. Monopole Ewald (tin-foil / conducting boundary)

For cell charges `{q_i}` at `{r_i}` (atomic or shell-resolved; shells share
their atom's position so the Ewald matrix is atom-pair valued):

```
E = ½ Σ_ij q_i q_j Γ_per(r_ij)   (i=j includes only T≠0 images + Ewald self)
Γ_per(r_ij) = Σ_T' erfc(α|r_ij+T|)/|r_ij+T|                       (real)
            + (4π/V) Σ_{G≠0} e^{−G²/4α²}/G² · cos(G·r_ij)          (reciprocal)
            − δ_ij · 2α/√π                                          (self)
            − π/(α²V)                                               (G=0, background)
```

- `Σ_T'` skips the `T=0, i=j` singular term.
- The `−π/(α²V)` term is the interaction with the neutralizing uniform
  background; it contributes `−π/(2α²V)·(Σq)²` to E and vanishes for neutral
  cells. Charged cells are allowed with the standard uniform-background
  caveat (documented in README).
- Tin-foil (conducting, ε∞ = ∞) boundary conditions: no surface dipole term.
  This is the standard choice (tblite, DFTB+, periodic GFN1-xTB).
- α is chosen by the standard error-balance heuristic
  `α = √π · (η_acc)` tuned so real and reciprocal errors match at the
  tolerance; cutoffs `R_max = x/α`, `G_max = 2αx` with `erfc(x) ≤ tol`.
  Default tolerance 1e-10; α-INDEPENDENCE of the total is a unit test.
- Γ_per is **k-independent** (classical electrostatics of the BZ-integrated
  cell charges). It replaces the molecular `1/r` long-range part of the γ
  matrix; the SCC machinery on top (potentials, Fock mapping, adjoints) is
  unchanged.

## 4. Periodic 2nd-order γ matrix (difference trick)

Shell-resolved, mirroring `build_charge_gamma2`:

```
γ_per[s,s'] = Γ_per(r_AB)                                  (long-range, atoms A∋s, B∋s')
            + Σ_T [ γ_model(|r_AB+T|; η_s, η_s') − 1/|r_AB+T| ]   (short-range, |r+T| ≤ R_sr)
```

with the T=0, A=B term replaced by the molecular onsite rules (diagonal
`η_s`, same-atom off-diagonal harmonic mean — exactly the molecular code),
and the self-image (A=B, T≠0) included in both sums. R_sr default 60 bohr.
In the molecular limit (cell → ∞) γ_per → γ_model exactly.

## 5. Periodic EEQ-BC (no Ewald — corrected during Phase 3 implementation)

The EEQ-BC 2025 Coulomb block is `A_ij = erf(√gam2·r)/r · C_ij` where
`C_ij = −cpair(r)` is the erf-switched bond capacitance — the product is
SHORT-RANGED (the capacitance switches off past the vdW radii), so the whole
model periodizes as pure real-space image sums with Γ-point folding of the
infinite bond network (cutoff 40 bohr, far past every switch):

- CN / qloc: plain image sums (self-image EN differences vanish).
- Folded capacitance Laplacian `C_fold`: molecular stencil per image bond
  `{i@0, j@T}` (i≠j); SELF-bonds `{i@0, i@T}` cancel exactly in the folded
  Laplacian (both incidences and both couplings land on `C[i][i]`).
- Coulomb matrix: off-diagonal `Σ_T g(|r+T|)·(−cpair_T)`; the diagonal keeps
  `(η_i + √(2/π)/radv_i)` times the full incidence (self-bonds included —
  the infinite-crystal Laplacian diagonal) plus the folded self-bond Coulomb
  `Σ_{T≠0} g(|T|)·(−cpair(|T|))`.
- RHS `xvec = C_fold · xtmp`; the (nat+1) KKT structure and LU solve are
  unchanged.

The folding convention has no oracle; it is pinned by the supercell-
invariance and molecular-limit gates (§9). Analytic charge derivatives are
guarded until the PBC force phase.

## 6. Bloch sums, k-points, BZ integration

- Real-space image blocks (real matrices): `S_μν(T) = ⟨μ,0|ν,T⟩`,
  `H0_μν(T)`, Fock `F_μν(T)`, density `P_μν(T)`. Overlap-type blocks decay
  as Gaussians; image range from the neighbor generator with the overlap
  cutoff (convergence-tested).
- Bloch matrices (complex, per k): `M(k) = Σ_T M(T) e^{ik·T}`; `H(k)`,
  `S(k)` are Hermitian. Generalized eigenproblem
  `H(k) C(k) = S(k) C(k) ε(k)` solved via faer `Mat<c64>` `llt` Cholesky +
  `self_adjoint_eigen` (complex sibling of `scf.rs::generalized_symmetric_eigen`;
  availability in faer 0.24 verified — solvers are generic over `ComplexField`).
- Monkhorst–Pack grid: `k = Σ_i (2n_i − N_i − 1)/(2N_i) b_i` (optionally
  Γ-centered `n_i/N_i`); full grid first, symmetry reduction later. MP grids
  are k ↔ −k symmetric, so `P(T) = (1/N_k) Σ_k w_k e^{−ik·T} P(k)` is real
  and `P(T) = P(−T)ᵀ`. Complex arithmetic exists only inside the k loop.
- **Occupations: kt = 0 aufbau across the whole BZ** (g-xTB is kt=0 —
  oracle-verified on the molecular side). A single Fermi level E_F fills the
  lowest `N_el·N_k/2` spin-paired states among all (n,k); insulators get
  integer occupations per k. Optional Fermi smearing (flag, default off) is
  provided only as a numerical aid for metals and is documented as outside
  the g-xTB model definition.
- Mulliken charges / AES moments / all SCC charge inputs come from the
  real-space `P(T)` with image-summed overlap: shell populations
  `p_s = Σ_T Σ_{μ∈s,ν} P_μν(T) S_μν(T)` (real). SCC potentials then build a
  k-INDEPENDENT real potential block `V(T)` added to every `H(k)`.

**Phase 5b implementation: the BvK supercell engine** (`integrals/kscf.rs`).
The k-SCF runs on the explicit `N₁×N₂×N₃` Born–von-Kármán supercell
(cell-major replica order from `periodic::supercell`): every SCC Fock
channel (charge maps, unified exchange, ACP, Ewald) is assembled by the
Unchanged production machinery on the supercell, and only the
diagonalization step is k-split. This rests on two exact identities:

1. **BvK fold identity**: the supercell Γ-folded matrix restricted to the
   home row-block, `F(T) = F_super[block 0, block T]`, already contains all
   superlattice images; for k in the Γ-centered folding set
   (`k·N_i a_i ∈ 2πZ`), `Σ_{T∈torus} F(T) e^{ik·T} = Σ_{T∈Z³} F_∞(T) e^{ik·T}`
   — the exact infinite-lattice Bloch matrix.
2. **Block-circulant density**: `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]` with
   `P_super[(c₁,c₂)] = P(τ_{c₂}−τ_{c₁} mod torus)` reproduces the projector
   of the direct real supercell eigensolve exactly (gapped aufbau picks the
   same occupied subspace) — verified to 1e-10 on synthetic tori (unit
   tests) and through the full SCF (`tests/pbc_kscf.rs`).

Consequences: the eigensolve cost drops `(N_k·nao)³ → N_k·nao³` (the k win);
the Fock build stays supercell-sized — per-primitive-cell block-compressed
assembly (exchange as torus convolutions `F_x(T) = Σ_{T'} …`, charge maps as
`m ∘ S(T)`) is the later optimization phase (5c). Only Γ-centered grids are
valid here; MP even grids are phase-twisted supercells (complex torus
blocks) and are rejected.

**Open shell.** The two spin Focks are assembled on the same supercell and each
is split per k on its own, with one Fermi level per channel, so that `N_α` and
`N_β` of the supercell are conserved separately:
`P_σ(T) = Σ_k w_k Re[e^{−ik·T} Σ_n f_σnk C_σnk C_σnkᴴ]`. The energy-weighted
density of the Pulay term is `W = Σ_σ S⁻¹ F_σ P_σ`, which holds for any
occupation, a level shared by `±k` at the Fermi energy included. Every other
term of the forces and the stress is that of the open-shell supercell
(`tests/kpoints_open_shell.rs`). A mesh imposes the translations of the
primitive cell on both spin densities. An open-shell mesh SCF is checked for a
saddle of the energy at the supercell's Γ point, whose rotations also mix k
points, and restarted from the mean of a lower state over the translations
(`response/mesh_reference.rs`); a lower state that breaks the translations is
reported in a warning.

## 7. Exchange under periodicity

**Corrected during Phase 4**: `γ_MFX(r) = [α + (1−α)erf(ωr)]/[r + e^{−ar}/w]`
has a full `1/r` Coulomb tail (the Mulliken-approximated `(κκ|λλ)`), so the
exchange kernels are not image-foldable — the exchange energy converges only
through the exponential decay of the density matrix between cells.

- **Γ-point convention (v0.4.0, the softmin exchange images): softmin image smoothing.** The
  molecular exchange kernels (MFX/BOCORR) are evaluated on the softmin
  partition-of-unity over the image candidates,

  `γ̄ = Σ_T w_T γ(d_T)`, `w_T ∝ exp(−(d_T² − d²_min)/τ²)`, `Σ_T w_T = 1`,

  with `τ² = 0.5 bohr²` (`GXTB_EXCHANGE_SOFTMIN_TAU_SQ`; the value is τ²).
  `Lattice::softmin_images` scans the 3×3×3 candidates (rigorous minimum for
  reduced cells), widens to 5×5×5 when a window-EDGE image sits inside the
  weight horizon `d² − d²_min < 37 τ²` (weight ≥ 1e-16 — strongly skewed or
  small cells), and rejects cells where even the widened window cannot
  contain the horizon (the smoothed kernel would jump at wrap events; the
  error tells the user to build a supercell). Contracted with the folded
  `S_Γ`/`S̃_Γ` and the Γ density as before; VSH and the OFX λ are onsite and
  unchanged.
  - **Why**: the former sharp minimum image was only piecewise smooth where
    image distances tie — exactly the high-symmetry geometries (rocksalt Oh
    sites tie 6 images; diamond tetrahedral sites tie 4). The force needed a
    hand-inserted Clarke-subgradient average
    (`minimum_image_unit_average`, retired in v0.4.0), single-axis strain
    derivatives were direction-dependent at ties (~0.7% of tr σ on NaCl at
    Γ), and NO periodic second derivative could exist. The softmin blend is
    C^∞ in positions and strain — the prerequisite for the Γ analytic
    Hessian and DFPT.
  - **One evaluator** (`softmin_pair_kernel`): using
    `∂w_T/∂x = (w_T/τ²)(⟨∂d²/∂x⟩_w − ∂d_T²/∂x)`, every derivative of γ̄ is

    `∂γ̄/∂x = Σ_T w_T [γ'(d_T) − 2 d_T (γ(d_T) − γ̄)/τ²] · ∂d_T/∂x`,

    so the value, Cartesian force (`∂d_T/∂R = ±u_T`), strain
    (`∂d_T/∂ε_ab = r_a r_b/d_T`) — and later second derivatives — all
    differentiate the same expression through one per-image EFFECTIVE radial
    factor.
  - **Limits**: a molecule reduces to one image with `w = 1` and a vanishing
    weight term — bit-identical arithmetic to the pre-softmin kernel. An
    exact k-fold tie gives `w = 1/k` with `γ(d_T) − γ̄ = 0`: the value equals
    the min-image value and the force is the symmetric (former subgradient)
    average — measured bit-identical on the tied [2,1,1] water fixture. A
    tie-free pair keeps `1 − O(e^{−Δ(d²)/τ²})` of the weight on its minimum
    image (Δ(d²) ≥ 14 bohr² ⇒ per-image correction < 1e-12; the retained-set
    cut drops normalized weights < 1e-16).
  - Gates: `nacl_symmetric_site_analytic_gradient_vanishes` (unchanged),
    `nacl_softmin_stress_is_isotropic_at_symmetric_site` (≤ 1e-7 Eh/bohr³ —
    the old convention failed this), `nacl_softmin_gradient_matches_fd_near_tie`
    (≤ 1e-6 Eh/bohr THROUGH a tie crossing, where dw/dR carries weight),
    `softmin_images_window_criteria`, and the pre-existing FD force/stress
    gates.
- **k-point (Phase 5) treatment**: real-space exchange blocks from the
  real-space density blocks — `F_x(T)` = molecular exchange kernel with
  `P(T')` and per-image separations, truncated where `P(T)` has decayed;
  then `F_x(k) = Σ_T F_x(T) e^{ik·T}`. No (k,k′) double loop. No xTB-family
  precedent — flagged as novel; validated by supercell invariance.
  (Production k runs still build the supercell min-image... superseded: with
  the softmin exchange images the supercell path uses the softmin kernels; the genuine `P(T)`
  blocks land with P1k.)

## 8. AES multipole Ewald (Phase 6 — Implemented)

Atomic charge–dipole (`1/r²`) and dipole–dipole/charge–quadrupole (`1/r³`)
lattice sums are conditionally convergent → Nymand–Linse multipole Ewald
(JCP 112, 6152) via derivative kernels of the tin-foil monopole Ewald
(`EwaldSummation::{field_kernel, field_gradient_kernel}` = periodic
`∇(1/r)`, `∇∇(1/r)` with real erfc parts, reciprocal `G sin`/`GG cos` sums,
and the same-site diagonal `lim_{r→0}[∇∇Γ − ∇∇(1/r)]` incl. the removed
Gaussian self-term `−(4α³/3√π)δ`; α-independence with same-site moments is
the decisive kernel gate).

**Split** (`formula::aes_atomic_multipole_energy_potential_periodic`):
- Long range: the `r→∞` limits of damped channels 0–1 — the erf-switch
  damping saturates to the channel amplitudes `A₀` (q–µ), `A₁` (µ–µ, q–Θ)
  — contracted through one shared pair-contraction (`aes_lr_pair_contract`)
  fed with either the bare or the Ewald kernels, so the split telescopes
  exactly by construction. Dipole-leg `S_µ` scales fold into the moments.
- Short range: per image within 40 bohr, the full molecular damped pair
  kernel (production code, all channels) minus the bare channel-0/1 limits;
  the difference decays like `erfc(β(r−r0))`. The `1/r⁴`/`1/r⁵` channels
  2–3 (µ–Θ, Θ–Θ) are absolutely convergent and stay entirely here (smooth
  tails angular-average to zero). Self-image pairs: the molecular kernel
  merges both legs into one slot — accumulate that slot once, ±T halved.
- The switch. The channels 2–3 are undamped, so a hard stop at
  40 bohr made the PES jump by ~1e-8 whenever an image pair crossed it (a
  central difference across a crossing read `jump/h`: a self-convergence
  ratio of 0.478 on NaCl). Every image pair's difference `D = damped − bare`
  is therefore multiplied by `s(r) = 1 − S((r − r_on)/w)`, `r_on = r_c − w`,
  `w = 6 bohr`, with the nonic smoothstep
  `S(x) = x⁵(126 − 420x + 540x² − 315x³ + 70x⁴)`, `S′(x) = 630x⁴(1 − x)⁴`:
  `s ≡ 1` below 34 bohr (bit for bit the unswitched pair), 0 at 40, and
  its first four derivatives vanish at both joints, so the energy is C⁴ and
  a Jet of order ≤ 4 (quartic force constants) of a pair on a joint is exact.
  Channels 0–1 of `D` are erfc-dead long before 34 bohr, so the switch acts
  on channels 2–3 alone. It depends on the geometry only: the potentials
  (`∂E/∂q, µ, Θ`, `∂E/∂S_µ`) scale by `s`, and the fixed-moment force and
  virial gain `D·s′(r)·r̂` (`formula::multipole::aes_sr_switch`,
  `aes_sr_switch_with_derivative`).

**Gauge exactness (not a convention):** the raw q–Θ potential
`A₁·q·rrᵀ/r⁵` has a log-divergent isotropic lattice sum, so the periodic
LR uses the traceless gauge `(A₁/3)·q·∇∇Γ`. This is exactly inert: the
atomic Θ are traceless (energy unaffected) and the Fock assembly applies
the `(3/2, −½·tr)` projection (`quadrupole_second_moment_adjoint`), which
annihilates any isotropic potential shift identically.

**Moment blocks**: Γ-folded per shell pair (`build_aes_moment_block_cache`
periodic branch): left gauge stays home; the right-gauge attribution
translates with the image (`gauge = center = r + T`); the l ≤ r storage +
molecular mirror logic stay valid because `fold(r,l)` left-gauge is exactly
the transpose of `fold(l,r)` right-gauge; same-atom pairs store the
½(left+right)-gauge average. Blocks are spherical (d/f dims ≠ cartesian).

**H0 anisotropy** rides the same phase: the erf-switched pair field is
Gaussian-decaying → per-atom fields are plain image sums; the AO blocks
fold over images through the offsite path with the right shell shifted
(same-atom image pairs included — the Phase 5a lesson), mirror-exact by
the same translation identity. No Ewald needed.

**Molecular-limit physics:** with a net cell dipole the tin-foil kernels
carry `∇∇Γ ≈ ∇∇(1/r) + (4π/3V)δ` → genuine `~1/V` moment-lattice terms
(and a `Σµ̃·r` invariant in V_q). Strict 1e-9 gates need zero net moments;
polar systems get 1/L³-scaling assertions (same discipline as §9 gate 4).
Gates (`multipole.rs` units + `tests/pbc_aes.rs`): molecular limit, size
extensivity, Euler identity `E = ½Σm·V`, Oh symmetry-zero on rocksalt
(Full defaults == both-off), compact-crystal action + k-fold SCF identity
with all channels enabled.

## 9. Validation gates (no oracle)

1. **Madelung**: NaCl lattice via monopole Ewald vs analytic constant
   1.747565 (relative 1e-8); α-independence.
2. **Ewald vs direct lattice sum** (large-cutoff damped reference) convergence.
3. **Supercell invariance**: every term, E(n×1×1 supercell) = n·E(cell) to
   machine-tolerance at fixed cutoffs.
4. **Molecular limit**: large-box periodic == molecular code (all terms).
5. **k-folding**: primitive cell + N×N×N MP == N-supercell at Γ (1e-8).
6. **Γ-consistency**: complex k-path at k=0 == real Γ path.
7. **FD gates**: forces vs central differences (≤1e-5 Eh/bohr), stress vs
   finite strain, Σ_A F_A = 0.
8. **Symmetry gate**: atomic µ/Θ numerically zero in Oh/Td crystals.
9. Charged-cell background term vanishes for neutral cells; total charge
   conserved.
10. **Dense-crystal k gates** (`tests/pbc_kscf.rs`, NaCl rock salt): `[1,1,1]`
    grid == real Γ (digit-exact); `[2,1,1]` k-split == real supercell SCF
    (energy ≲3e-8/cell — the real path keeps a small soft-mode charge
    asymmetry the k path removes by enforcing the circulant density);
    k-path charges exactly replica-symmetric, ±q ionic.

**Lesson (Phase 5b)**: every charge/CN ingredient of the q-vSZP basis must be
periodized, not just the SCF terms — the basis CN
(`qvszp_mctc_erf_coordination_numbers`) was a fourth CN builder outside
`coordination.rs` and was missed by the Phase 2 sweep. On dense crystals the
edge-truncated molecular CN desymmetrized the replica bases (O(1) errors),
which made the supercell overlap non-circulant and surfaced as
`S(k)` losing positive definiteness (min eig −1e-2). Molecular-crystal gates
(water at 10 bohr) cannot see this class of bug — inter-cell CN contributions
vanish there; dense ionic cells (NaCl) are the discriminating test. Diagnosis
tool: the c64 solver now reports the `S(k)` spectrum edge on Cholesky
failure (genuine Bloch linear dependence shows tiny/roundoff-negative
eigenvalues; a broken fold shows large negative ones).

**Lesson (Phase 7, folded AES moment derivatives)**: derivative work items
for diagonal shell pairs (`l == r`) at image translations must contract the
density SINGLE-direction (`same_shell = true`), exactly like the value fold —
`same_shell = false` doubles the response channel. The failure is invisible
in the dipole derivatives (dipole blocks are linear in the gauge; the ±T
image closure cancels the excess through the transpose identity) and shows
up only in the second moments (quadratic in the gauge:
`½[M2(g_L)+M2(g_R)] ≠ M2(ḡ)`). A "quadrupoles fail, dipoles exact" FD
signature therefore points at a gauge-convention mismatch between the value
fold and the derivative items, not at the integral machinery.

**Lesson (Phase 7, total-force gate — the fourth assembly-class bug)**:
every term must use the same periodic evaluator in all three places — the
SCF Fock (`potential.rs`), the energy report (`assembly.rs`), and the
gradient chains — or the converged density is not a stationary point of the
assembled energy and the analytic force silently inherits an uncancelled
first-order density response. Here the Fock's D4 charge potential was left
molecular for cells (assembly energy was periodic): forces deviated by a
uniform ~5e-4 relative factor, h-independent, translation-invariant, and
decaying like `(L₁/L₂)⁶` between box sizes — the dispersion tail. Diagnosis
pattern (reusable): (1) FD-step independence rules out truncation; (2) the
box-length scaling exponent identifies the term class (L³ dipole, L⁶
dispersion, exponential overlap); (3) disable the suspect term on both
sides (`include_d4 = false`) to confirm by bisection; (4) FD-gate the
formula layer's individual adjoints (CN derivatives, charge potential) to
exonerate it; (5) grep the FOCK-side call sites for a missing cell
dispatch. Only the total-force FD gate sees Fock-vs-energy inconsistency —
mirror/extensivity/molecular-limit gates all pass with it present.

**Performance (post-Phase-10 optimization).** Two classes of fix took the
NaCl 2×2×2 energy+gradient from ~149 s to ~24 s (6.3×):
- **Parallelize the periodic folds.** The periodic H0-anisotropy branch was
  sequential (the molecular branch used rayon) — restructure to collect
  (shell pair, image) work items, compute per-item blocks + derivatives in
  parallel (read-only context), merge in item order (deterministic). ~105 s →
  ~3 s. Sweep the other periodic assembly loops for the same
  sequential-fold pattern.
- **Right-size the overlap-type image cutoffs.** The AES moment blocks and
  the ACP projector overlap are Gaussian-decaying integrals, so the 40-bohr
  band-policy cutoff includes a huge tail of near-zero image pairs. AES
  moment cutoff 40 → 25 (bit-identical to 12 digits — the overlap at 25 bohr
  is ~1e-13) and ACP 40 → 30 (converges to 1.4e-9, below the SCC plateau,
  `GXTB_ACP_CUTOFF` overrides). ★ superseded for the AES moments and the
  band: "~1e-13 at 25 bohr" holds for the water/NaCl totals, not
  for every pair — the screen bound `exp(−µr²)` at 25 bohr is 4e-10 for H–H
  and far larger for Li or Na (q-vSZP Na 3s/3p exponent 0.026), and a pair
  crossing a fixed cap inside its screen radius moved the PES (a Li–H pair
  at 25.004 bohr moved the AES `F_R` by ~1e-7). Both caps now sit at the
  basis's overlap-screen radius, `sqrt(−ln 1e-16 / (a_min/2)) + 1 bohr`
  (`integrals::periodic_band::overlap_screen_radius`; H 33.6, O 28.9, Cl
  27.7, Li 50.1, Na 53.8 bohr), so every pair's inclusion is decided by the
  1e-16 screen alone; the band keeps 40 bohr as a floor (its same-atom
  self-images are not screened). The cost is more image pairs for diffuse
  bases only (NaCl: moment blocks up to ×9 for Na–Na, band ×2.4), no memory. ★ exception: the band `S_Γ`/`H0_Γ` cutoff
  must stay 40 on dense ionic cells — validation showed 25 shifts the NaCl
  total by ~1.7e-4 because the band matrices define the Hamiltonian and small
  overlap tails are amplified through the eigenproblem (the ACP, an additive
  Fock correction, tolerates the shorter range). Always validate a cutoff
  reduction against the reference energy before committing it — "Gaussian
  decay ⇒ short range" holds for the integral but not always for its effect.

## 10. Forces and stress (Phases 7–8)

- Atomic forces: image-aware pair scatter (`gradient[i] += s·(r_ij+T)`,
  `gradient[j] −= …`) + BZ-integrated band terms. Pulay forces use the
  energy-weighted density blocks
  `W(T) = (1/N_k) Σ_k w_k e^{−ik·T} Σ_n f_nk ε_nk C(k) C(k)†` (real) traced
  with `dS(T)/dR`; Hellmann–Feynman parts with `dH(T)/dR` at fixed P.
  Ewald forces: erfc real-space pair forces + reciprocal structure-factor
  derivative.
- Stress: metric-tensor strain convention (Hamann et al.,
  cond-mat/0409269). Under `r → (1+ε)r`, `A → A(1+ε)ᵀ`, `B → (1+ε)⁻ᵀB`,
  Cartesian k transform with B; fractional coordinates and MP indices are
  strain-invariant. `σ_αβ = (1/V) ∂E/∂ε_αβ` assembled from (a) image pair
  virials `Σ (r+T)⊗F_pair`, (b) band terms `dH/dε, dS/dε` (including the
  k-vector transformation), (c) Ewald reciprocal stress
  `(4π/V)Σ_G …[δ_αβ(…) − 2G_αG_β(…)]` + G=0 term. Production stress is the
  central finite-strain FD (`periodic_numerical_stress`, gate 7).

### 10.1 Analytic stress — incremental (in progress)

The FD stress is the cell-optimisation bottleneck (12 SCFs per cell step).
The analytic replacement is being built term by term, each gated against its
own strained-cell FD (same pattern as the analytic forces). The virial of a
real-space pair term is the strain-space sibling of its `dE/dr·r̂` force
scatter: for `E = Σ_{i,j,T} φ(r)`, `s = r_i − r_j + T`, `r = |s|`,

    W_αβ = Σ_{i,j,T} φ′(r)/r · s_α s_β ,   σ_αβ = W_αβ / V .

A single asymmetric strain `ε_ab` gives `∂E/∂ε_ab = W_ab` directly (no ½
convention), which is how each term is FD-validated. Note: unlike the force,
the `i==j` SELF-image pairs do not cancel in the stress (`s⊗s` is even in
`T`), so they are summed in.

Done (each validated to 1e-7 against strained-cell FD):
1. **CN strain derivative** `dCN_i/dε_αβ = Σ_{j,T} f′(r) s_α s_β / r`
   (`coordination::periodic_coordination_strain_derivatives`) — the shared
   foundation of the stress CN chain for every CN-coupled term.
2. **Repulsion stress**, full: the direct virial
   (`repulsion_stress_virial_images`) plus the `α(CN)` chain
   `Σ_i A_i (dα_i/dCN)(dCN_i/dε)` (`repulsion_stress_images`), `A_i = ∂E/∂α_i`.
3. **D4 2-body dispersion stress**, full: direct virial + the CN chain
   `Σ_i (∂E/∂CN_i) dCN_i/dε` (`d4srev::d4srev_pairwise_stress_images`); the
   charge channel stays variational. Gated by an integration test that strains
   the fixed integer image set `n·A(ε)` — so no image crosses the hard cutoff
   (D4's slow 1/r⁶ tail would otherwise kink the strained FD).
4. **Monopole Ewald stress** (electronic sector — `EwaldSummation::stress`):
   `σ = (1/V)[½ Σ_{ij,T} q_i q_j (erfc(αr)/r)′ s⊗s/r  +
   ½ Σ_G A_G|S(G)|²(−δ + G⊗G(1/2α²+2/G²))  +  ½(Σq)²(π/α²V)δ]`. This is the
   `1/r` long-range part of the second-order γ (and the EEQ-BC erf/r).
   FD-gated by rebuilding the Ewald sum at fixed α (energy is α-independent to
   the tolerance ⇒ real/recip cutoff-set changes contribute only ~tol).
5. **Second-order-γ SHORT-RANGE virial** (electronic sector —
   `periodic_second_order_sr_stress`): `½ Σ_{ij,T} q_i q_j (γ_eff′(r)+1/r²)
   s⊗s/r`, the softened-Coulomb−1/r difference that completes the periodic γ
   stress with (4). Shell-resolved; the `γ_eff−1/r` tail is exponentially small
   so a plain cutoff FD is kink-free. ⇒ the **full second-order electrostatic
   stress = Ewald(4) + SR(5)** (direct parts) is now analytic; only its `η(CN)`
   chain remains (reuses `periodic_coordination_strain_derivatives`).
6. **Two-body THIRD-ORDER (τ3) stress**, direct virial
   (`periodic_third_order_twobody_stress`): `W_αβ = (1/3) Σ_ij (γ3_i q_i²) q_j
   Σ_T (dτ/dr)(|r_ij+T|, h_ij) s⊗s/r`, `h_ij = 2η_iη_j/(η_i+η_j)`, mirroring the
   τ3 gradient seam (`tau3_offsite_deriv_r_h` = source-of-truth `dτ/dr`). The
   offsite τ kernel is exponential (`x=1.3·r/h`) ⇒ regenerated-image FD is
   kink-free; same-atom self-images are kept (they contribute to the stress
   though they cancel in the gradient); the onsite `−COEFF·h²` is strain-inert
   at frozen η. Its `η(CN)` chain, like γ2's, reuses the CN-strain machinery.
7. **BAND-sector direct virial** (electronic — the biggest energy term;
   `periodic_band_stress_direct`): the Hellmann–Feynman band energy `tr(P·H0_Γ)`
   and the overlap-orthogonality Pulay term `−tr(W·S_Γ)` (`W` = energy-weighted
   density), strained through the AO-pair displacement. Every two-center block
   `M(δ)` (`δ = r_l − r_r − T`) strains as `∂M/∂ε_αβ = (∂M/∂δ_α) δ_β`, and
   `raw/scaled_spherical_block_derivs_wrt_a` are `∂M/∂δ` (the same block
   derivatives the Cartesian forces use ⇒ force-consistent by construction):
   `dH0/dε = (dprefactor/dr)(δ_α δ_β/|δ|) S̃ + prefactor (∂S̃/∂δ_α)δ_β`,
   `dS/dε = (∂S/∂δ_α)δ_β`; contract each block against `P`/`W` with `f=1`
   (diagonal shell pair) or `2` (off-diagonal, the fold mirrors `(l,r)→(r,l)`).
   Same-atom NON-home image blocks are kept (BvK self-image coupling: strain
   sees `δ=−T≠0`, so they contribute though the force sees rigid motion ⇒ 0).
   The home diagonal (`δ=0`) and the CN-level / q-vSZP-coefficient chains are
   Excluded here (direct virial only). FD-gated on frozen shells (centers +
   lattice strained, CN/coefficients/levels held) so it isolates exactly this
   piece; Gaussian decay ⇒ regenerated-image FD is kink-free. **Latent-bug fix
   caught by this gate**: `scaled_spherical_block_derivs_wrt_a` branched on
   `atom_index` alone, returning the UNSCALED derivative for a same-atom
   Periodic image while the value builder (`scaled_spherical_block_from_functions`)
   takes the diatomic-SCALED branch for the same non-coincident image — the
   force never hit it (it calls the scaled derivative for different atoms only),
   but the stress contracts same-atom self-images. Fixed to branch on
   `atom_index == && coincident`, matching the value; molecular paths unchanged
   (molecular same-atom shells are always coincident).
8. **γ2 + τ3 `η(CN)` chains** (`periodic_second_order_eta_cn_stress`,
   `periodic_third_order_eta_cn_stress`): the CN legs completing items 4/5 (γ2)
   and 6 (τ3). The effective-Coulomb hardness `η_s = η(U_s, k_cn, CN_{A(s)})`
   moves with geometry, so `dE/dε = Σ_s (∂E/∂η_s) dη_s/dε`,
   `dη_s/dε = (dη_s/dCN) dCN_{A(s)}/dε`. Built as a per-shell η-adjoint then a
   per-atom CN adjoint contracted with `dCN/dε` (reusing
   `periodic_coordination_strain_derivatives`), mirroring each energy's kernel
   seam: γ2 uses `∂γ_model/∂η` (`gxtb_effective_coulomb_gamma_deriv_eta_i`,
   onsite + SR images, same-atom home skipped); τ3 uses `∂τ/∂h · ∂h/∂η` with the
   harmonic-mean `h_ij`, and because the τ3 energy weight `(1/3)(γ3_i q_i²) q_j`
   is asymmetric each shell gets a first-index and second-index leg (the diagonal
   `∂h_ss/∂η_s = 1` falls out of the two legs). FD-gated with a synthetic linear
   η(ε) at fixed positions (Ewald 1/r and the `−1/r` SR piece are η-independent
   and cancel; images never move) — the same isolation the existing synthetic
   `periodic_gamma2_derivatives` gate uses; the real `dη/dCN`,`dCN/dε` factors
   are gated by their own machinery. ⇒ the **second-order electrostatic stress
   (Ewald + SR + η-chain) and the τ3 two-body stress (direct + η-chain) are now
   Complete** (`d_eta_dcn = shell_hardness_cn_derivative_factor`).
9. **Band CN-LEVEL chain** (`periodic_band_level_cn_stress`): the first CN leg of
   the band sector (item 7 is its direct virial). The EHT shell level
   `level_s = level_s⁰ + shell_level_derivative_factor · CN_{A(s)}` shifts with
   coordination, and `H0_Γ` sees it through the home diagonal (`H0_μμ = level_s`)
   and the pair prefactor (`∝ ½(level_l+level_r)`), so `tr(P·H0_Γ)` carries a
   level chain (`S_Γ` is level-free ⇒ the Pulay term is untouched). Per-shell
   level adjoint `A_s = Σ_{home diag} P_μμ + Σ_{pairs∋s,T} pair_factor ·
   (½ wolfsberg poly_l poly_r pair_scale) Σ P_μν S̃_μν` (added to BOTH `l` and `r`
   legs — the diagonal pair's ∂/∂level_s = 2× falls out of adding twice), then
   `W_αβ = Σ_s A_s (dlevel_s/dCN) dCN_{A(s)}/dε_αβ`. FD-gated by perturbing the
   shell levels and rebuilding `H0_Γ` through the production builder (validates
   the adjoint against the real assembly), with a synthetic `dCN/dε`.
10. **D4 ATM three-body stress** (`d4_xtb_atm_stress_images`): the strain sibling
    of the periodic ATM gradient, sharing its EXACT ordered-triple lattice sum
    (`1/6` weight, neighbour list, edge cutoff). Each triple's per-vertex
    Cartesian gradient (`xtb_screened_atm_energy_dual`) contracts through the
    vertex-position virial `W_αβ = Σ_v (∂E/∂r_v)_α (r_v)_β` (`r_v` the actual
    image-shifted vertex; translation invariance `Σ_v ∂E/∂r_v = 0` ⇒
    origin-independent, equals the pair-vector virial). The `c9→c6→CN` chain
    rides the same `dc9_dcn` per-vertex adjoint, accumulated per atom and
    contracted with `dCN/dε`; the charge channel stays variational. FD-gated
    like the 2-body: FIXED integer images (`n·A(ε)`, `1/r⁹` tail) + a synthetic
    linear `CN(ε)` fed through `c6 = c6₀ + dc6_dcn·Δcn` (the energy fn takes `c6`,
    not `CN`). ⇒ the **full D4 dispersion stress (2-body item 3 + ATM) is now
    analytic**.
11. **Band q-vSZP BASIS-COEFFICIENT CN chain — `dcn` leg**
    (`periodic_band_basis_cn_stress`): the third band-sector CN leg. The q-vSZP
    overlap coefficients depend on the (basis) `CN`, so the raw and scaled
    overlap blocks respond through `dcoeff/dCN`
    (`raw/scaled_basis_pair_response_blocks`' `left_dcn`/`right_dcn`, the block
    rebuilt with one shell's `dcoeff_dcn`). Contracting the scaled response
    against `P·prefactor` (the `H0 = prefactor·S̃` leg, home same-shell diagonal
    EXCLUDED — that entry is the coeff-free level) and the raw response against
    `−W` (the overlap Pulay leg) gives a per-atom CN adjoint, contracted with the
    q-vSZP-BASIS `dCN/dε` (a DIFFERENT CN from item 9's g-xTB shell-level CN).
    FD-gated by a SYNTHETIC linear coefficient response (perturb BOTH coeff sets
    by `dcoeff_dcn·Δcn`, positions frozen; the overlap is bilinear in the
    coefficients so the central difference reproduces `left_dcn + right_dcn`
    exactly) rebuilt through the production builder. The `dq_EEQ` leg (the same
    blocks' `left_dq`/`right_dq`) is DEFERRED — it needs a `dq_EEQ/dε` foundation.
12. **SCC charge-response (Mulliken) overlap stress — Direct leg**
    (`periodic_charge_response_overlap_stress`): the strain sibling of
    `add_mulliken_shell_overlap_response_gradient` — this is the leg that carries
    **γ4 (and every charge order)** into the stress. The SCF shell charge
    `q_s = ref_s − Σ_{μ∈s,ν} P_μν S_μν` responds to geometry through the raw
    overlap, so the total charge potential `V^total_s` (INCLUDING `v_fourth =
    γ4·q³/6`) drives `Σ_s V^total_s dq_s/dε`. Mirroring the gradient's
    `−Σ_μν V^total_{shell(μ)} P_μν dS_μν`: `W_αβ = − Σ_{pairs l≤r,T} coeff ·
    Σ_{μ∈l,ν∈r} P_μν (∂S/∂δ_α)_μν δ_β`, `coeff = V_l+V_r` (l<r) or `V_l` (l=r) —
    the asymmetric-weight analog of the symmetric Pulay's `pair_factor=2` (the
    `(l,r)` block carries `V_l`, the mirrored `(r,l)` block `V_r`). Reuses
    `raw_spherical_block_derivs_wrt_a` (the Pulay-leg primitive of item 7). FD-gated
    on FROZEN shells against `−Σ_μν V^total_{shell(μ)} P_μν S_Γ(ε)`. This is the
    DIRECT (frozen-basis) leg; the q-vSZP basis-coefficient response of `q_s`
    reuses the item-11 `dcn`/`dq_EEQ` machinery.
13. **Charge-response overlap stress — basis-coefficient `dcn` leg**
    (`periodic_charge_response_basis_cn_stress`): the CN sibling of item 12. The
    Mulliken charge's raw-overlap dependence picks up the basis-coeff CN response
    (`raw_basis_pair_response_blocks`' `left_dcn`/`right_dcn`), giving
    `A_c = −Σ_{pairs(l,r),T} coeff · Σ P_μν (left_dcn if atom(l)=c | right_dcn if
    atom(r)=c)_μν`, `coeff` as in item 12, then `W_αβ = Σ_c A_c dCN^{qvszp}_c/dε`.
    The home block is KEPT (`δ=0` self-overlap still responds to the
    coefficients). FD-gated by a synthetic linear RAW-coefficient perturbation
    (positions frozen). Its `dq_EEQ` leg is DEFERRED (needs `dq_EEQ/dε`).

### Onsite charge terms carry no direct geometric virial (γ4, γ3-onsite, γ2-onsite/self, first-order-onsite)

The self-consistent charge expansion has both distance-dependent offsite
kernels (γ2 Coulomb, τ3 two-body — items 4/5/6 above) and pure onsite terms.
The onsite terms are `E = Σ_sh f(q_sh)` with a **geometry-free coefficient**:

- **γ4** (`fourth_order_charge_energy_potential`): `E4 = Σ_sh γ4_sh q_sh⁴/24`,
  `γ4_sh = view.fourth_order_shell_gamma(l)` — a pure angular-momentum
  parameter (no CN, no interatomic distance). Identical function in the
  molecular and periodic paths (there is no twobody/offsite/periodic γ4
  anywhere in the tree). Its whole gradient is the charge response
  (`fourth_order_charge_response_gradient` = `atom_potential · dq/dR`); there is
  no direct `∂E4/∂R|_q` term.
- **γ3-onsite** (`third_order_onsite_shell_energy_potential`), **γ2-onsite/self**
  (Ewald diagonal, already lattice-only in item 4), **first-order-onsite**
  (`shell_ipea`, CN-dependent μ — its CN chain rides the shared machinery):
  same structure.

⇒ At frozen charge the onsite energies are **strain-invariant**, so they add
**zero** to the geometric (Hellmann–Feynman) virial — there is no `s⊗s` term to
write, in the molecular or periodic path. They enter the stress only through the
**charge-response (Pulay) channel** `Σ_sh V_sh^total (dq_sh/dε)`, where the total
charge potential `V^total` must include `v_fourth = γ4·q³/6` (and `v_third`,
`v_second`, `v_first`). That single contraction — shared by all charge orders and
built once from `dq/dε` (via `dS/dε` + the q-vSZP basis strain) — is the pending
"S/H0 Pulay / band" sector below; γ4's only job there is to be summed into
`V^total`. This holds byte-for-byte in the periodic path because the periodic
`V^total` is assembled from the same per-order potentials.

Foundation (done): **`dq_EEQ/dε`** (`eeqbc2025_charge_strain_derivatives_periodic`)
— the EEQ-BC basis charge is a geometric functional (cold/fixed during SCC), so
its strain derivative is a genuine geometric contribution (not the variational
SCF charge). Built as the strain sibling of
`eeqbc2025_charge_derivatives_analytic_periodic` (implicit differentiation of the
folded EEQ KKT solve): every Cartesian scatter `f'(r)(s_axis/r)·sign` becomes the
strain virial `f'(r) s_α s_β/r`, and the SAME-ATOM SELF-IMAGES the Cartesian
derivative omits (both copies move together ⇒ zero Cartesian derivative) are
Added (`|T|` scales under strain, `s⊗s` even in `T`) — into `amat_s[i][i]`,
`full_incidence_s[i]`, and the CN leg `cn_s` (the `qloc` self-image leg vanishes,
`en_i − en_i = 0`). Storage `O(9·nat²)` vs the Cartesian `O(nat³)`. FD-gated by
re-solving the production periodic solve under strain (positions + cell; `cpair`
~0 at the 40-bohr cutoff ⇒ kink-free). This unblocks the `dq_EEQ` legs of the
band + charge-response overlap stress (reuse the `left_dq`/`right_dq` response
blocks, `d_eta_dcn`→the response's `dcoeff_dq`, driver→`dq_EEQ/dε`).

Done (via the item-11/13 machinery generalized to both legs): the **band +
charge-response `dq_EEQ` legs**. `periodic_band_basis_cn_stress` →
`periodic_band_basis_strain_stress` and `periodic_charge_response_basis_cn_stress`
→ `periodic_charge_response_basis_strain_stress` now take an optional
`q_strain_derivatives`; when `Some`, they also contract the `left_dq`/`right_dq`
response blocks (rebuilt with `dcoeff_dq`) into a per-atom `q_adjoint` and add
`Σ_c A_c^dq dq_EEQ_c/dε` (the functions force the response builder's `have_dq`
internally). FD-gated by a synthetic linear `dcoeff_dq` coefficient perturbation
(the `dq_EEQ/dε` foundation feeds the real driver at assembly). ⇒ the full
q-vSZP basis-coefficient strain response (dcn + dq_EEQ) of both the band overlap
and the Mulliken charge/spin response is now analytic.

Done — **exchange (MFX + BOCORR) min-image strain**. Strain siblings of the value
builders `build_mfx_gamma` / `build_bocorr_kernel` (same min-image pair loop):
`periodic_mfx_gamma_strain_derivatives` emits the 9 shell-resolved
`∂γ_MFX/∂ε_αβ = γ_MFX′(r_min)·d_α d_β/r` (`expand_shell_matrix_to_ao`);
`periodic_bocorr_kernel_strain_derivatives` the 9 atom-resolved
`∂g_BOCORR/∂ε_αβ = g_BOCORR′(r_min)·d_α d_β/r` (`expand_atom_matrix_to_ao`). These
feed the existing energy-gradient adjoints — `mfx_energy_fock_gradient(P,S,γ,
dS[9],dγ[9]).gradient_components` and `bocorr_energy_gradient(…)` — which return the
Contracted virial components directly (dS_Γ/∂ε = `periodic_raw_overlap_strain_
derivatives`; production `scale_mfx_overlap_derivatives` is identity ⇒ MFX overlap
is raw `S_Γ`). The **basis-coefficient legs** (dcn + dq_EEQ scale of the q-vSZP
overlap) ride the item-13 `periodic_raw_overlap_basis_strain_derivatives`. FD-gated
Separately for MFX (strain shell centers) and BOCORR (strain atom positions —
`build_bocorr_kernel` reads `molecule.displacement`, not shell centers).

Done — **AES multipole-Ewald interaction stress** (the long pole), frozen moments.
Periodic AES = SR image-difference sum + LR multipole Ewald, and both are linear in
the geometry kernels, so the interaction virial is the value contraction with kernel
strain derivatives:
- **SR** (`aes_atomic_multipole_sr_stress_periodic`): pair virial `Σ w·(pair.d_rvec
  − bare)_α · rvec_β` over the damped−bare short-range difference, self-images
  weight ½ (`s⊗s` even in `T`);
- **LR** (`aes_atomic_multipole_lr_stress_periodic`): `∂E_LR/∂ε_αβ = Σ_ij w·
  aes_lr_pair_contract(∂field/∂ε_αβ, ∂field_grad/∂ε_αβ, moments).energy`, using the
  new `EwaldSummation::field_kernel_strain` (∇(1/r) strain, index `[γ][α][β]`) and
  `field_gradient_kernel_strain` (∇∇(1/r) strain, `[r][c][α][β]`). Real part reuses
  the field_gradient/field_hessian integrands contracted with `shifted_β`;
  reciprocal uses `∂coeff/∂ε = coeff·[−δ_αβ + G_αG_β(1/2α² + 2/G²)]` and the
  `∇→iG` prefactor strain `∂G_γ/∂ε_αβ = −δ_γβ G_α` (`G·disp` strain-invariant,
  self-term α-fixed ⇒ strain-inert — same three-piece split as the monopole
  `EwaldSummation::stress`).
`aes_atomic_multipole_stress_periodic` sums SR+LR; FD-gated
(`aes_full_stress_matches_finite_differences`) against central FD of
`aes_atomic_multipole_energy_potential_periodic` (frozen toy multipoles).

Done — **AES multipole-VALUE strain** (`dμ/dε`, the density-response leg beyond the
frozen-moment interaction virial). `integrals::aes_moment_value_stress_periodic`
contracts the AES multipole potential `V = ∂E/∂μ`
(`dipole_potential`/`quadrupole_potential`) with the strain derivative of the folded
atomic moments: reusing the same work-item enumeration and per-pair moment gradients
(`contract_aes_shell_pair_moment_gradients`) as the Cartesian moment-derivative build
(shared `aes_moment_derivative_work_items`), each Cartesian scatter
`signed_weight·d_center` becomes the virial `signed_weight·d_center_α · position_β`
(right shell = image-shifted center, quadrupole gauge = `origin`). The traceless
`1.5·Θ − ½ tr` transform folds into the effective potential via the shared
`quadrupole_second_moment_adjoint`. ★Self-image rule: the force skips all same-atom
pairs (rigid ⇒ zero), but a same-atom image pair (`i@0 × i@T`) is not rigid under
strain (`T` scales) and is kept — so this calls the moment-gradient primitive
directly rather than `compute_aes_pair_derivative_data` (which zeroes same-atom).
FD-gated (`periodic_aes_moment_value_stress_matches_finite_differences`) at a frozen
synthetic density + arbitrary fixed `V` against central FD of `Σ V·μ(ε)` from the
production `build_aes_atomic_multipoles` (compact cell exercises the self-image leg).

### 10.2 Calculator assembly (`calculator::periodic_analytic_stress`)

The assembly converges the cell once and sums the per-term strain virials → σ = W/V,
replacing the 12 cold SCFs of `periodic_numerical_stress`. It is built up sector by
Sector; each sector is validated as a subset by disabling the other terms via the
`include_*` toggles and comparing to `periodic_numerical_stress` under the same
options (every energy term the FD sees must have an analytic virial, or the totals
diverge — so a subset is only gateable when it is itself a valid SCF configuration,
which every "band + sector X" combination is).

- **Done — skeleton + band sector** (`periodic_analytic_stress_band_matches_finite_differences`,
  H0-only options ⇒ total = `tr(P·H0_Γ)`). The skeleton: (1) `generate_scf_state`
  converges once; (2) the q-vSZP shells are reproduced exactly (basis fixed at cold
  EEQ-BC, `iterate_qvszp_basis_charges = false` by default); (3) foundations
  `dCN_gxtb/dε`, `dCN_qvszp/dε` (both via `periodic_coordination_strain_derivatives`
  with the matching erf-count kernel), `dq_EEQ/dε`; (4) `P = state.density`,
  `W = hessian_energy_weighted_density`. Band = `periodic_band_stress_direct` +
  `periodic_band_level_cn_stress` + `periodic_band_basis_strain_stress`. First-try
  Pass ⇒ the band's level-CN + basis (dcn+dq) response channels are complete (the FD
  carries all geometry response and it matched).

- **Done — Exchange sector** (`periodic_analytic_stress_exchange_matches_finite_differences`,
  band + MFX + BOCORR). MFX: `mfx_energy_fock_gradient(P, S=mfx_overlap, γ=mfx_gamma,
  dS, dγ)` — `dS` = raw overlap strain (`periodic_raw_overlap_strain_derivatives`) +
  q-vSZP basis legs (`periodic_raw_overlap_basis_strain_derivatives`, dcn+dq); `dγ` =
  distance-only `periodic_mfx_gamma_strain_derivatives` (MFX γ is CN-INDEPENDENT — its
  `_coordination` arg is unused). BOCORR: uses the symmetric Mulliken dual
  `P̃ = ½(P·S + S·P)` (`symmetric_dual_density` / `ofx_dual_density_overlap_derivatives`
  = ½(P·dS + dS·P)), not the `S·P·S` sandwich — the convention the SCC converges with.
  ★resolved in v0.4.0 (the symmetric BOCORR dual): the buffers-ON Cartesian gradient path used to build
  the sandwich dual here (so `--gradient` runs reported a different BOCORR energy
  than energy-only runs, and the analytic gradient differentiated a functional the
  SCF never converged — the "latent codebase inconsistency"); it now uses the same
  symmetric dual, the isolated `periodic_bocorr_stress_matches_finite_differences`
  gate tests the production convention, and
  `energy_is_derivative_buffer_mode_invariant` pins the two modes to ≤ 1e-10 Eh.

- **Done — Charge sector** (all orders 1st-onsite + 2nd + 3rd + 4th, four gates). γ2 =
  SR `periodic_second_order_sr_stress` + LR **atom-Coulomb** `EwaldSummation::stress`
  (Q_a=Σ shell charges; ★returns σ=W/V, rescale ×V) + η(CN); τ3 =
  `periodic_third_order_twobody_stress` + η(CN) (γ3 CN-INDEPENDENT); 1st-onsite μ(CN) =
  new `periodic_first_order_mu_cn_stress` (μ-adjoint `switch(Q)·q` × dμ/dCN); γ4 free via
  Pulay. Onsite orders + γ4 ride the Pulay `periodic_charge_response_overlap_stress(P,
  V^total)` + basis legs, V^total = `CalculationResult.shell_potential` (exposed from
  `calculate`'s `charge_shell_adjoint`, γ4 included). ★Gate the sector on the `include_*`
  energy flags, not state-field presence (Mulliken charges always populated).

- **Done — Repulsion sector** (`calculator.options.include_repulsion`). Direct
  `repulsion_stress_images` (M-distance + α(CN), reuses dcn_gxtb) + the Mulliken
  charge-response leg via the ★BROADCAST-Pulay pattern: recompute the per-atom
  `repulsion_matrix_energy_potential(...).charge_potential`, broadcast `V_s = pot[atom(s)]`,
  feed `periodic_charge_response_overlap_stress` + basis ⇒ `Σ_a pot_a dQ_a/dε`. **This
  pattern is reusable verbatim for D4 and AES charge-responses.**

- **★ CHARGE-RESPONSE architecture**: every term depending on the Mulliken charges
  (repulsion, D4, AES) has a Pulay charge-response `∂E/∂Q·dQ/dε` that is not in the
  charge-orders `V^total` (the force adds each separately via `charge_atom_derivatives`).
  For the stress, use the broadcast-Pulay recipe above per term (do not fold into
  `charge_shell_adjoint` — the force reads it for the charge-orders Pulay ⇒ double-count).

- **★ — the SHORT-BOND stress defects (both fixed).** At full default
  physics the analytic stress deviated from the 12-SCF FD by `1.39e-5 Eh/bohr³`
  on the compact sheared water cell, with a clean `Σ_bonds d⊗d` fingerprint over
  the two 1.81-bohr O–H bonds — invisible to every per-sector 2e-5 gate and to
  the heavy displaced-AgCl 1e-7 gate (no bond shorter than ~4.2 bohr there).
  Frozen-density strain probes (`aes_frozen_density_strain_probe*`,
  `gamma2_reference_strain_probe`, `reference_pulay_strain_probe` — FD of one
  sector's explicit `∂E/∂ε|_P` with selective ingredient freezing, no SCF in
  the probes) localized two independent defects:
  1. The **AES moment basis-response leg** (`aes_moment_basis_strain_stress_periodic`,
     `dμ/dε` via `dcoeff_dcn·dCN_qvszp/dε + dcoeff_dq·dq_EEQ/dε`) IS part of the
     explicit derivative — the AES basis-response leg "refuted double count" was a misread: on
     today's AgCl state the leg is only σ≈3e-8 (below that gate's floor), so
     AgCl could never arbitrate it. Wired as AES leg (5); worth σ 4.6e-6
     (band+AES) / 1.39e-5 (full) on the water cell.
  2. The **γ2-REFERENCE η(CN) chain**: the runtime η is CN-dependent even at
     default options (`gxtb_effective_coulomb_eta` folds `pa_tb2_hubbard_cn`·CN),
     and the symmetric-weight chain (`periodic_second_order_eta_cn_stress`,
     `½ q⊗q`) cannot express the reference term's ASYMMETRIC `q ⊗ ref` weight.
     `periodic_second_order_gamma2_strain_derivatives` now carries the η(CN)
     chain (and the value builder's `shell_active` mask), making it the COMPLETE
     `dγ2/dε`; worth σ ~1.7e-6. The Cartesian force path always had both
     responses (the γ2 derivative buffers include the η chain; the AES force
     includes the response merge) — which is why forces stayed at the FD floor
     while the stress drifted: strain-only builders can silently diverge from
     their Cartesian siblings.
  ★The two defects partially cancelled on displaced AgCl (8.5e-8 "floor" =
  missing-AES-leg vs missing-η-chain), so fixing only one REGRESSED that gate to
  2.17e-7 — sector gates must be tightened to the measured floor, not to round
  tolerances, or real defects hide under them (both hid under 2e-5 here).

- **Remaining sectors**:
  * **D4** — needs a third CN foundation (`d4_erf` 7.5/40 count, no en-factor) +
    `d4srev_pairwise_stress_images` (2-body) + `d4_xtb_atm_stress_images` (ATM, needs
    c6/r4r2/reference-table reconstruction) + charge-response broadcast-Pulay. (Full map
    in the memory file — the most involved sector; the d4_update_model option flags are
    BOCORR-level risk.)
  * **AES** — interaction (SR+LR) + moment-value dμ/dε done as standalone fns; plus the
    moment charge/CN/basis RESPONSE channels + the AES charge-response broadcast-Pulay.
  * **spin** (open shell) — charge-response machinery on `(Pα−Pβ)` + `V_spin`.
  * **charge sub-terms** — first-order offsite (γ2-type direct) + 2nd-order-reference
    (both disabled in the current gates).
  * **spin** (open shell) — charge-response machinery on `(Pα−Pβ)` + `V_spin`.

Note the speed win needs the electronic (SCF-dependent) terms analytic — the FD
stress' 12 SCFs are only avoided once the band/γ/AES sectors are analytic (the
classical terms are cheap to FD). A hybrid (analytic electronic + FD classical) is
the natural intermediate speed milestone.

### Restricted / unrestricted (spin)

Every stress term above is spin-AGNOSTIC in the same way the gradient is: it
consumes a density `P`, an energy-weighted density `W`, and shell potentials
`V^total`, and the assembly feeds the correct closed- or open-shell quantities.
- **Restricted**: `P`, `W` (occupation-2 energy-weighted density), `V^total`.
- **Unrestricted**: the band + charge kernels take the total density `P = Pα+Pβ`
  and total energy-weighted density `W = Wα+Wβ` (exactly `hessian_energy_weighted_density`'s
  restricted-vs-`Wα+Wβ` split) — the band, γ2/τ3/γ4, D4, repulsion, AES virials
  are all functions of the total density, so no per-spin term is needed there.
- **Spin energy** (`E_spin = ½ Σ_ll' m_l W_ll' m_l'`, onsite `W`, shell
  magnetization `m_l = Σ_{μ∈l,ν}(Pα−Pβ)_μν S_μν`) is the only open-shell-specific
  term. `W` is distance-free, so its whole geometric derivative is `Σ_l V_spin_l
  dm_l/dε` (`V_spin = spin_potential`) — the Mulliken response of item 12/13 with
  the spin density `(Pα−Pβ)` and the spin potential swapped in for `P`,`V^total`.
  Hence `dE_spin/dε = −periodic_charge_response_overlap_stress((Pα−Pβ), V_spin)`
  (direct leg) + the item-13 basis-coeff legs with the same spin inputs — No new
  machinery. Gated by `periodic_spin_energy_overlap_stress_matches_finite_differences`
  (spin density + block-local coupling vs central FD of `E_spin(m(ε))`).
- **Open-shell partial exchange (★the open-shell exchange stress, v0.4.0)**: the exchange sector needs no
  per-spin strain in any reachable partial config, because the NON-unified
  open-shell SCF has no spin-resolved exchange at all —
  `build_generated_unrestricted_focks_impl` spin-resolves exchange exclusively
  through `unified_exchange_components`, which returns `None` unless the full
  MFX+BOCORR+OFX trio is assembled. Standalone MFX and MFX+BOCORR therefore
  enter both spin Focks as the closed-shell functional of the total density
  `P = Pα+Pβ`, and the total-density adjoints of §10.2 are its exact strain
  derivative for open shell too (gates:
  `periodic_analytic_stress_open_shell_partial_mfx{,_bocorr}_matches_finite_differences`).
  The former spin-based 12-SCF FD fallback in `periodic_stress` was removed.
- **Standalone OFX is not Hellmann–Feynman-able (★the open-shell exchange stress finding)**: with OFX on
  but the unified trio incomplete, the SCF takes the standalone OFX path, which
  is reference-faithful but non-variational in the recorded energy: the
  empirical vsh level-shift potential is added to the Fock twice (once inside
  the exchange matrix, once as the H1 shell potential — mirroring the reference
  program) while `E_vsh = −½ Σ_l vsh_l·pop_l` is counted once, and the dynamic
  λ(q) Mulliken response Fock is omitted. The converged density is therefore not
  a stationary point of the recorded energy, and no fixed-density strain
  contraction can reproduce `dE/dε`. The `periodic_stress` dispatcher routes
  this diagnostic config (any spin — before the open-shell exchange stress the CLOSED-shell case slipped
  through the analytic branch and silently dropped the OFX/vsh strain) to the
  12-SCF FD reference, which differentiates the actual SCF energy. Negative
  control: `periodic_stress_standalone_ofx_requires_finite_difference_fallback`.

### 10.3 Three-place consistency (★the single-convention ownership work, v0.4.0)

The SCF energy/Fock build, the Cartesian force assembly, and the analytic
stress each consume the periodic value kernels; the single-convention ownership work structures their shared
ownership so the three cannot drift:

- **Per-sector assembled-force FD gates** (`tests/pbc_forces_stress.rs`,
  `periodic_sector_forces_*`): the force-side mirror of the per-sector stress
  gates, config-for-config on the same compact fixtures. Their first run
  caught a real inconsistency: the SCC zeff repulsion feedback (the
  `charge.repulsion` energy + per-atom charge potential in the Fock) was built
  unconditionally, while `CalculationOptions::include_repulsion` gated only
  the assembly's repulsion legs. With repulsion off, the converged density was
  not a stationary point of the assembled energy — analytic forces missed FD
  by ~1e-3 Eh/bohr in every electronic-only config (the per-sector stress
  gates never saw it: the 1/V factor pushes the same residual to ~6e-6
  Eh/bohr³, below their tolerance — a units lesson worth remembering). Fixed
  by `GeneratedScfOptions::include_repulsion_scc_feedback` (+ the
  option-threaded SCC repulsion cutoff), forced off by the calculator when the
  assembly's repulsion is off; after the fix every sector gate sits at the FD
  floor (~1e-7 Eh/bohr; UHF cold-start floor ~1e-5).
- **Single-sourced kernel constants/inputs**: `build_charge_tau3` imports the
  τ3 kernel constants from `formula::thirdorder` (the derivative kernels'
  home); `build_charge_gamma2` resolves (η, gexp) through
  `charge_second_order_hardness_inputs`, the same resolver the analytic charge
  stress uses.
- **One EEQ-BC folded assembly**: the periodic EEQ-BC solve, the Cartesian
  `dq/dR` builder, and the strain `dq/dε` builder previously carried three
  independent copies of the Γ-folded system assembly (each documented as
  "mirrors the solve exactly"). Now `fold_periodic_eeqbc` assembles and solves
  the system once (`PeriodicEeqbcFold`), the folding convention lives in two
  shared walkers (`for_each_ordered_image_pair` / `for_each_pair_image` — the
  image set, home-skip rules, and cutoff window have a single owner), and both
  derivative builders consume the fold's base matrices, adding only their
  derivative accumulations. (Their `radv` now uses the solve's numeric form —
  a ~1 ulp change in dq/dR / dq/dε, FD-gated.) This also removes a redundant
  second solve from each derivative builder.
- **Guard**: `periodic_analytic_stress` raises a typed error under
  `iterate_qvszp_basis_charges = true` instead of silently rebuilding a cold
  q-vSZP basis that would desynchronize from the converged one.
- **Accepted (documented) duplications**: the band value/stress image loops
  (`build_periodic_band_matrices` vs `periodic_band_stress_direct`, deliberate
  same-atom-image divergence documented in `periodic_band.rs`) and the AES SR
  image loops (five loops sharing the cutoff accessor + LR contraction, with a
  documented force/stress self-image rule difference) remain separate — their
  divergences are intentional physics, each covered by its own FD gate.

## 10.4 Γ-point analytic Hessian (v0.4.0 — complete, see §10.4.9)

The Γ Hessian periodizes the molecular machinery rather than duplicating it.
Landed so far:

- **`cn_second`** — `periodic_coordination_atom_hessian_sum` is the Hessian
  sibling of `periodic_coordination_sum`, reusing its image set / home-skip /
  distance window and the molecular pair-block helpers. Self-image pairs are
  derivative-null (`|T|` is position-independent), exactly as their first
  derivative cancels in the value walker. The three production CN atom
  Hessians (g-xTB erf, q-vSZP MCTC-erf, D4 erf) dispatch on the cell
  internally; the filtered logistic basis CN rejects cells like its value
  function.
- **`eeq_second`** — `eeqbc2025_charge_second_derivatives_analytic_periodic`
  differentiates the single-convention ownership work folded EEQ-BC solve twice:
  `A q_ab = [C_ab x̃ + C_a x̃_b + C_b x̃_a + C x̃_ab] − [A_ab q + A_a q_b + A_b q_a]`.
  Same-atom self-images carry no direct position derivative but do respond
  through the `γ²(radv(CN))` chain (`g_ss·γ²_a·γ²_b + g_s·γ²_ab`); the diagonal
  hardness row rides the full incidence (self-bonds included).
- **`band_second` (d²S_Γ, d²S̃_Γ)** — the PP / PC / CC channels of both the raw
  and the scaled (diatomic-frame) overlap Hessian now take an optional
  band-fold image set and sum every image the single screen owner
  `band_pair_image_included` admits (home always; non-home by cutoff and, for
  different-atom pairs only, the contracted-overlap screen). Channel-by-channel
  image rules: PP and PC vanish for same-atom pairs at every translation (rigid
  pair motion), while CC includes same-atom pairs and self-images — the q-vSZP
  coefficient response has no position locality. `RawOverlapHessianContext`
  builds the image set when the molecule has a cell; its geometry drivers were
  already periodic (the CN/EEQ builders dispatch internally), so `contract` /
  `contract_scaled` are now the folded `d²S_Γ` / `d²S̃_Γ` contractions.
  Gates: both contracted against a 4-corner FD of `Σ W̄ S_Γ(R)` / `Σ W̄ S̃_Γ(R)`
  taken through the production band fold (max dev 2.3e-6 / 2.6e-6 = FD floor).

- **H0 sector (`h0_periodic_frozen_density_hessian`)** — `H0_Γ = Σ_T f(r_T)
  S̃(T)` is a PER-IMAGE product, so the molecular factorization (ONE `nshell ×
  nshell` prefactor times `d²S̃`) does not survive the fold. The Γ assembler
  walks (shell pair × image) and applies the product rule image by image:
  `Σ_T [ (d²f_T) m_T + (df_T)_a (n_T)_b + (df_T)_b (n_T)_a + f_T (d²m̃_T)_ab ]`
  plus the home-diagonal `Σ_μ P_μμ d²level_{s(μ)}`. The `f_T` term rides the
  Same folded `d²S̃_Γ` channels through a per-(pair, image) scale applied
  Inside the fold; the descriptor chain `(r_T, CN_l, CN_r)` reuses the shared
  `eht_prefactor_second_derivatives`. ★ Same-atom images contribute no distance
  channel (`r_T = |T|` is position-independent, so `r_a = r_ab = 0`) — the
  periodic analogue of the molecular same-atom rule, and the reason the value
  builder skips their direct derivative too. ★ The `n_T` legs must include the
  q-vSZP BASIS-CHARGE response: `scaled_basis_pair_response_blocks` only builds
  its `dq` blocks when the options carry `initial_charge_derivatives`, so the
  assembler enables them with a placeholder exactly as the periodic strain
  builders do and supplies the real chain-rule scalars from the context's
  drivers. Omitting that leg left a 4% error against FD (a 1.5e-2 deviation on
  a 0.37 reference) — the gate caught it; with the leg, max dev is 1.1e-6.
  Gate: `periodic_h0_frozen_density_hessian_matches_production_finite_difference`
  (frozen density, 4-corner FD of `tr(P·H0_Γ)` through the production band
  fold).

- **Shell-charge drivers periodize for free** — every charge-order frozen term
  (γ2/γ3/γ4/τ3/first-order) and the spin term consume the Mulliken shell
  populations' first and second derivatives, which are masked
  `RawOverlapHessianContext::contract` calls. With `d²S_Γ` folded (above) they
  are periodic with no term-level change. Gate:
  `periodic_mulliken_shell_population_second_derivatives_match_finite_differences`
  (shell populations rebuilt through the production band fold; max dev 1.3e-6).
- **`ForceConstantAccumulator` (q-ready scatter)** — pair kernels contribute the
  same `3 × 3` block to four force-constant slots per image. Writing them
  against this trait (`GammaForceConstants` today, a phase-weighted `D(q)`
  accumulator at finite q) is what lets the Γ Hessian and the finite-q frozen
  dynamical matrix share one assembly instead of growing a second image sum
  later. Gated bit-identical against the molecular `add_pair_hessian` scatter.
- **Periodic classical pair terms** (`periodic/frozen_pair.rs`) — the molecular
  assembler with the home pair loop replaced by an image-summed one, reusing
  the same per-pair `(r, q_i, q_j, CN_i, CN_j)` second derivatives through
  `accumulate_pair_rqcn_hessian_image`. Conventions: ordered pairs `i ≤ j` over
  the full image set; `i == j` skips the home image only, because `T ≠ 0`
  self-images are real bonds to an atom's own replicas; a self-image bond
  carries no distance channel (`|T|` is position-independent) but its `q`/`CN`
  legs stay live — dropping the whole term would lose real charge-response
  curvature; self-image bonds get weight `½` (the `±T` pair is one bond seen
  twice, mirroring the molecular `i < j`). Repulsion landed first as the
  pattern-setter (gate vs the production `repulsion_matrix_images` energy: max
  dev 1.9e-8); D4 two-body, γ2-SR and τ3 follow the same shape.

- **Periodic charge kernels** (`periodic/charge_second.rs`): γ₂ (Ewald `∇∇Γ_per`
  pair block + short-range image sum + η(CN) chain) and τ₃ (onsite `−COEFF·h²`
  for same-atom pairs + the offsite image sum through the `h(η(CN))` chain),
  both contracted with shell-pair adjoints so the molecular frozen assemblers
  can consume them unchanged. Each collapses its image sum before the `3N × 3N`
  chain rule (one `3 × 3` block, a couple of 3-vectors, a handful of scalars),
  giving `O(nshell²·(n_images + ndof²))`. Gates: 2.8e-8 (γ₂) and 6.1e-9 (τ₃)
  against FD of the production value builders.
- **Periodic D4 two-body** (`periodic/frozen_pair.rs`): the `C6` model is
  image-independent, so the per-pair polarizability composition runs once and
  only the distance is image-summed. ★ Its walk convention differs from the
  classical pair terms — the value path uses the full ordered `(i, j)` loop with
  `½`, not `i < j` — which is why every periodic term derives its weights from
  Its own value builder. Gate: 9.2e-12.

### ★ Coverage probe: where the pipeline actually stands

`periodic::coverage_probe` runs the existing relaxed-Hessian pipeline on a
periodic Γ state and measures the gap to the cell-preserving numerical Hessian.
Measured (band + charge + D4 on a compact water cell):
relaxed-vs-FD `2.76e-1`, frozen-only-vs-FD `3.30e-1`, `max |H_fd| = 8.02e-1`.

### ★ Milestone: the Γ analytic Hessian is correct on the wired sectors

`periodic_relaxed_hessian_matches_numerical_on_wired_sectors` compares the
relaxed periodic Hessian against the cell-preserving numerical Hessian with
band + repulsion + all charge orders + τ₃ on (D4 / AES / ACP / exchange /
H0-anisotropy off, their kernels still being home-cell):

> **max dev `5.5e-6` Eh/bohr², with the frozen part `5.2e-2` — relaxation
> improving the answer by ~10⁴**, i.e. the same accuracy the molecular
> acceptance gate reaches (`7.2e-6`, which is that reference's own O(step²)
> truncation floor at `5e-3`).

So for these sectors the periodic Γ Hessian is validated end to end: the H0
image-resolved product rule, the folded `d²S_Γ`/`d²S̃_Γ`, γ₂ with its Ewald
`∇∇Γ_per`, τ₃, the repulsion image sum, the CN / EEQ-BC drivers, the periodic
`F_R`, and the (already periodic) CPSCF kernel all agree with the numerical
reference.

**Sector ladder (same fixture, correct reference):** no-cell control `5.8e-6`;
periodic band-only `5.9e-6`; periodic band+γ₂ `6.1e-6`; periodic band+γ₂+D4
`2.6e-4` (D4 is deliberately not periodized); full default physics
`2.4e-2` (AES + exchange + ACP + H0-anisotropy still home-cell). The remaining
gap is therefore attributable term by term.

### Two findings from getting there

★ **`F_R` was genuinely wrong under PBC and is now fixed.**
`periodic_fock_geometry_total_matches_frozen_fock_oracle` measured the analytic
Fock geometry derivative against the frozen-density Fock oracle with the cell
preserved: **`9.85e-2` against a `1.64e-1` reference — ~60% wrong**, where the
molecular sibling holds to `1e-6`. `h0_geometry_derivative` reconstructed
`dH0/dR` from a molecular two-centre product rule over the home-cell distance
matrix, even though the band builder already stores the folded `dH0_Γ/dR` on
the state (the same buffer the production periodic gradient contracts). Using
the stored buffer brings it to **`1.1e-6`**.

★ **A broken FD reference nearly buried the result — and the API let it
happen.** Before that reference was fixed, every probe rung read `~3e-1` and
no route agreed. The fault was that `numerical_hessian`
differentiates the analytic gradient, so it requires
`include_derivative_buffers = true`, and the probe passed `false` — producing a
reference whose largest element was 28% off. What exposed it was the control
rungs: a no-cell run of the same configuration reproduced the same "error",
which is impossible if the fault is periodicity. The intermediate conclusion
drawn from the uncontrolled numbers (that relaxation was degrading the answer)
was an artifact, though the `F_R` defect it pointed at was real and is
independently gated.

**The cause was fixed, not just the symptom.** `numerical_hessian` now forces
the derivative buffers on internally, because differentiating the analytic
gradient is what it does — a caller cannot silently ask for a wrong Hessian any
more (`numerical_hessian_ignores_the_callers_derivative_buffer_flag` proves
both spellings return the bit-identical matrix). Note the asymmetry this
closes: the FD force/stress helpers differentiate the energy, so they
deliberately switch the buffers off as an optimization. Same-looking API,
opposite requirement — which is exactly why the trap existed.

### D4: two-body periodized, ATM isolated as the remaining error

The production D4 two-body uses the pairwise PARTNER-Z `C6` (each atom's
reference weights are rebuilt per partner, so `C6_ij` does not factor through a
per-atom polarizability). Its periodic sibling is now wired through the
`DispersionSecondDerivatives` trait — whose `two_body_frozen_density_hessian`
now takes the `Molecule`, so an implementation cannot silently return a
home-cell Hessian for a periodic system; the cell is in the signature. The
`C6` model is image-independent, so the expensive partner-Z rebuild runs once
per pair and only the distance is image-summed.
Gate: `periodic_matches_production_two_body_finite_difference` — **2.8e-11**
against the production periodic pairwise energy.

★ **Partial cancellation is why per-term gates decide correctness.** With the
two-body still home-cell, the full-D4 configuration measured `2.6e-4`; with the
two-body exact it measures `5.1e-4`. Fixing one term made the total worse
because two errors had been partially cancelling. A total-only workflow would
have read that as a regression.

The ATM three-body is now image-summed too (the production triple walk mirrored
exactly: per-ordered-pair image neighbour lists, the full `(i, j, k)` loop with
`1/6`, the `k == j && same image` skip, the derived `r_jk` cutoff; the 9×9
vertex Hessian is evaluated at image-shifted vertices and scattered onto the
Base atoms, since an image moves rigidly with its atom). It did not move the
total (`5.1e-4 → 5.3e-4`), which localized the remaining D4 error elsewhere:

★ **The `F_R` D4 SCF-charge channel was the last piece — now fixed.**
`d4_potentials` in `fock_geometry` (the D4 SCF-charge `F_R` builder) was
rebuilding the production pairwise potential over a home-cell `(iat, jat)`
loop with no image sum — the same class of defect as the `dH0/dR` one fixed
earlier. `periodic_fock_geometry_d4_channel_coverage_probe` measured it at
**`1.7e-4`**; with the image sum it read `1.1e-6`, and after the
repulsion-feedback image fix (which shared the probe's residual) the same
probe now measures **`6.2e-8`** — the tripwire is ratcheted to `1e-6`
accordingly. The D4 channel is as accurate as the rest. The reference-weight data is
image-independent, so the image sum collapses into two scalars per ordered pair
before the reference double loop — and a self-image contributes to the damping
scale but not to its derivative, since `r = |T|` is fixed under displacement.

**With all three D4 pieces periodized the acceptance gate runs with D4 on and
still reads `5.5e-6`.** The order of these fixes is the methodological lesson:
periodizing the two-body alone made the total worse (`2.6e-4 → 5.1e-4`, its
error had been partially cancelling), periodizing ATM barely moved it
(`5.1e-4 → 5.3e-4`, the `F_R` channel dominated), and only the third fix
brought it to `5.5e-6`. At every intermediate step the total did not show the error;
the per-term gates were not.

### 10.4.9 The operator-valued sectors, and closing the Γ Hessian

The remaining sectors were attributed by measurement before any code was
written, in two sweeps. First the `F_R` side: with one sector enabled at a time,
`periodic_fock_geometry_channel_sweep` found exactly one bad Fock row — AES at
`1.6e-2`, against `~1.1e-6` for band, ACP, H0-anisotropy and exchange alike.
`aes_potential_geometry_derivative` is a home-cell `for i / for j>i` pair loop
with no image sum and no Ewald long range, and its periodic analytic form is a
piece of physics in its own right (the strain sibling was its own milestone), so
under PBC the two AES `F_R` terms take a **cell-preserving FD row** of the
production AES Fock at frozen density.

With `F_R` uniform across sectors, whatever a rung then added in
`periodic_frozen_sector_sweep_probe` had to be a FROZEN-term gap. That sweep
read: wired baseline `5.5e-6`, `+exchange` `6.5e-6`, `+h0aniso` `3.6e-4`,
`+aes` `1.0e-2`, `+acp` `7.1e-2`. **Exchange was already correct periodically**
— a sector that would otherwise have been periodized for nothing.

The other three are the operator-valued sectors the plan designates for the
semi-analytic `FdRow` path, and they take it (`hessian/periodic/frozen_row.rs`).
The frozen-density Hessian of a term is the outer geometry derivative of the
term's frozen-`P` gradient row; that inner row is analytic and periodic — the
production periodic gradient with the density pinned at `P0` — so the only
approximation is the `O(h²)` outer truncation, and each inner row is already
FD-gated on its own by the single-convention ownership work per-sector force gates. ACP fell `7.1e-2 →
8.4e-6` and H0 anisotropy `3.6e-4 → 5.5e-6` immediately.

AES did not (`1.0e-2 → 9.7e-3`), and the reason is worth recording: the row
itself was molecular. `aes_frozen_gradient_row` called the molecular
`aes_atomic_multipole_energy_gradient` trio, whereas the production assembly
takes a separate `_periodic` branch (image-summed pair kernel, periodic moment
adjoint, periodic `S_mu` scale adjoint). A row must mirror the same assembly
branch the production gradient takes at that geometry; no amount of care in the
outer FD can repair an inner row that computes a different quantity. With the
`_periodic` trio the rung reads `1.2e-5`.

**★ The Γ Hessian closed.** On full default physics the periodic Γ analytic Hessian matches
a **Richardson-extrapolated** FD reference `(4·H(h/2) − H(h))/3` at **`2.9e-6`
Eh/bohr²** (`h = 5e-3, 2.5e-3`), inside the plan's `≤2e-5` bound. The
extrapolation was not a formality: it moves the reference by `7.5e-6`, and the
deviation reads `6.98e-6` against the single-step reference versus `2.9e-6`
against the Richardson one — the single-step reference's own truncation was the
same size as the quantity being measured, so a single-step gate could not have
distinguished an analytic error from its own reference error. The public
`analytic_hessian` guard is inverted accordingly: closed-shell periodic cells
are accepted, and both directions were gated.

**Open shell (Γ UCPHF).** The open-shell refusal was lifted after a
per-ingredient measurement on a compact NH2-radical cell (`hessian::periodic::
open_shell`), each against its own cell-preserving FD reference: the per-spin
`F_R` columns `6.3e-8` (max `|F_R|` `0.22`), the coupled UCPHF kernel `1.3e-12`,
the unrestricted unified-exchange frozen block `1.4e-7` and the spin-polarization
block `3.3e-10` against the FD of their own frozen-`(Pα, Pβ)` rows, and the
assembled relaxed Hessian `4.9e-7` Eh/bohr² against the Richardson reference
(regime ratio `3.78`, periodic-vs-molecular contrast `3.0e-2`). No sector needed
periodizing: the per-spin `F_R` is the closed-shell periodic term list at the
total density plus the per-spin exchange swap over the state's periodic kernel
buffers, the coupled kernel is the periodic closed-shell kernel plus the
production per-spin exchange builder, and the spin-specific frozen blocks
already took the softmin kernel second derivatives. Under PBC with AES active
the open shell inherits exactly the closed shell's ledgered FD rows (the periodic AES F_R `F_R`,
the AES/ACP/H0-anisotropy `FdRow` frozen blocks).

## 10.5 Toward a fully analytic k-point Hessian (design assessment)

The Γ work above is deliberately structured so that the k-point Hessian (an
SCF sampled on a k-mesh, differentiated at `q = 0`) and ultimately the full
`D(q)` dispersion are extensions of the same assembly rather than a second
implementation. What the k-point case needs, sector by sector:

**Sectors that are already k-INDEPENDENT (no further work).** Every classical
and charge kernel — repulsion, γ2/γ3/γ4, τ3, D4, AES, the EEQ-BC drivers, the
CN chains — is a function of geometry alone. It sees the electronic structure
only through Mulliken charges. So the periodic pair-term machinery
(`frozen_pair.rs`, `charge_second.rs`, `cn_second`, `eeq_second`) is finished
work for the k-point Hessian too: only the charges it is handed change (they
become the BZ-integrated Mulliken charges), not the kernel derivatives.

**The band sector generalizes by one substitution.** At Γ the frozen band
energy is `Σ_T tr(P · X(T))` for `X ∈ {S̃, S, H0}` — One density contracted
against every image's block. With a k-mesh the same energy is
`Σ_k w_k tr(P(k) X(k))`, and because `X(k) = Σ_T e^{ik·T} X(T)` this is
identically `Σ_T tr(P(T) · X(T))` with the REAL-SPACE density matrix
`P(T) = Σ_k w_k e^{−ik·T} P(k)`. In other words: the k-point frozen band
Hessian is the image-resolved assembly already written, with the single
density `P` replaced by a PER-IMAGE density `P(T)` (and the energy-weighted
density likewise). The per-image channel walkers (`for_each_band_pair_image`,
the PP/PC/CC cores, and the H0 product rule) already visit exactly the images
that need a `P(T)`; the change is a lookup, not a new sum. The Γ case is the
special case `P(T) ≡ P` (a single BvK cell), which is why the existing gates
stay meaningful.

**What is genuinely new for k-points.**
1. `P(T)` / `W(T)` construction — the inverse Fourier transform of the
   converged k-resolved density and energy-weighted density onto the same
   image set the band fold uses (with the Hermiticity `P(−T) = P(T)ᵀ` giving a
   real Hessian).
2. A complex CPHF per k. At `q = 0` the perturbation preserves translational
   symmetry, so the response DECOUPLES over k: for each k an independent
   occ(k)↔virt(k) complex CPHF with the shared (already periodic) kernel. This
   is the `q = 0` special case of the finite-q `QResponsePropagator`, so building it
   here is not throwaway work — it is the finite-q work's first milestone with the `k + q`
   shift set to `k`.
3. k-resolved `F_R`: the Fock geometry derivative folded per k the same way
   the band matrices are.

**Cost and scaling.** The frozen part is unchanged in complexity (the image
sums are shared; only the density lookup differs). The response part scales
linearly in the number of irreducible k-points, each solve being the same size
as the Γ one — so a fully analytic k-point Hessian costs roughly `n_k` times a
Γ CPHF, versus a cell-preserving numerical Hessian's `6·nat` full k-point SCFs.
For any mesh worth using, the analytic route wins decisively.

**Ordering implication.** Because the k-point Hessian's frozen half is the Γ
frozen half with `P → P(T)`, the right sequence is: finish the Γ frozen
sectors and the Γ CPHF, then introduce `P(T)`/`W(T)` and the per-k
complex CPHF (which doubles as the finite-q infrastructure). No part of the Γ
work is superseded; the `ForceConstantAccumulator` is the seam where the same
pair blocks later pick up `e^{iq·T}` for `D(q)`.

## 11. Periodic linear response / TD (Phase 10, implemented)

★ The Γ-BvK TD is the **molecular TD machinery run verbatim on the periodic
state**. The converged folded `S_Γ`/`F_Γ` give the real
`OccVirtResponsePropagator`; the CPHF/TD kernel is the shared
`cpscf_analytic_kernel_apply`, which is now periodic in every sector:

- **charge** (γ2/τ3/γ3/γ4): the sector reads the stored converged kernel
  matrices (`state.charge_gamma2`/`charge_tau3`/…), which are already the
  periodic (Ewald / image-summed) kernels — automatically periodic;
- **exchange** (MFX/BOCORR): stored min-image `mfx_gamma`/`mfx_bocorr` —
  automatically periodic;
- **AES**: the linear kernel action swaps
  `aes_atomic_multipole_energy_potential_fock` →
  `aes_atomic_multipole_energy_potential_periodic` (Nymand–Linse multipole
  Ewald, `fock_second_order_only = true`, matching the SCF Fock);
- **D4**: the charge Jacobian-vector product sums the same images as the D4
  SCF charge potential (`D4_SCF_PAIR_CUTOFF`, `iat == jat && home` skip); molecules
  use a single home image (unbounded cutoff) → bit-identical to the former
  loop.

Because the kernel is shared, periodizing it also makes the analytic Hessian
periodic for free.

**Transition operator = velocity gauge.** The length-gauge position operator
`⟨μ|r|ν⟩` is ill-defined under PBC, so cells report the velocity gauge only:
`ao_velocity_matrices` folds `Σ_T ⟨μ@0|∇|ν@T⟩` (`∇` anti-Hermitian ⇒
`Σ_T ⟨μ@0|∇|ν@T⟩ = −Σ_T ⟨ν@0|∇|μ@T⟩` over the ±T image set, so the
antisymmetric mirror stays exact, exactly like the band builder's
`M_rl(T) = M_lr(−T)ᵀ`). The length-gauge transition dipoles and oscillator
strengths are zeroed (not filled with home-only values), and `f_vel` is the
meaningful periodic intensity.

**Gates.** (a) `analytic_full_kernel_matches_fd_reference_periodic` — the
Full kernel (charge+exchange+AES+D4) vs the FD of the complete periodic
production Fock, D4 on: the decisive three-place-consistency check and the
Only gate that sees the periodized D4 kernel sector (the big-box TD gate is
blind to it). (b) `analytic_aes_kernel_matches_fd_reference_periodic` —
isolated periodic AES kernel to 1e-9. (c) `pbc_response.rs`:
big-box Γ-BvK TDA/RPA == molecular (velocity-gauge energies to 1e-6) +
compact-crystal smoke (physical spectrum, kernel image sums shift the
energies, length gauge zero).

**Not yet periodic.** Static polarizability / dielectric response
(position-operator RHS `−F·r` → needs the `[r,H]` commutator, lattice
periodic) and the analytic excited-state gradient (Z-vector geometry
response) stay molecular-only; k-point TD (per-k Casida on the BvK supercell
state, all folded q sectors) is the natural extension of the Γ-BvK engine.

## 12. References

- A. Buccheri, R. Li, J. E. Deustua, S. M. Moosavi, P. J. Bygrave and
  F. R. Manby, *Periodic GFN1-xTB Tight Binding: A Generalized Ewald
  Partitioning Scheme for the Klopman–Ohno Function*, J. Chem. Theory
  Comput. **21**, 1615 (2025), 10.1021/acs.jctc.4c01234 — canonical math
  reference for this method family (its R⁻³ machinery not needed here, §2).
- Ewald, Ann. Phys. 369, 253 (1921); Toukmaji & Board, CPC 95, 73 (1996).
- Williams, Acta Cryst. A27, 452 (1971) — generalized (R⁻ⁿ) Ewald.
- Nymand & Linse, JCP 112, 6152 (2000) — multipole Ewald.
- Monkhorst & Pack, PRB 13, 5188 (1976).
- Hamann, Wu, Rabe, Vanderbilt, PRB 71, 035117 / cond-mat/0409269 —
  metric-tensor strain derivatives.
- Elstner et al., PRB 58, 7260 (1998); Aradi et al. (DFTB+) — periodic
  SCC-TB structure.
- Periodic response (Phase 10): velocity-gauge periodic TDDFT in LCAO
  (arXiv:1810.00473); the position-operator problem (PCCP 2023,
  10.1039/D2CP05991F); DFPT (Baroni et al., RMP 73, 515).

## 13. Reduced periodicity: 2D slabs and 1D chains (v0.4.0)

`Lattice` carries a per-axis `Periodicity` mask (`T T T` bulk, `T T F` slab,
`T F F` chain; the all-`F` mask is a molecule and is expressed as "no cell").
The implementation splits into an exact part (§13.1), an approximate part
that is measured and gated (§13.2–13.3), the derivatives (§13.4) and the
term that makes a polar slab right (§13.5).

### 13.1 Exact: real-space lattice sums image only the periodic axes

`neighbors::lattice_translations_within` emits `n_i = 0` for every
non-periodic axis `i` (the enumeration order of the remaining images is the
bulk order filtered, so the bulk mask is the historical list). Every
real-space term in the §2 table — overlap/H0 folds, ACP, H0-anisotropy,
repulsion, the three CNs, D4 two-body/ATM, EEQ-BC, the short-range halves
`[γ − 1/r]` and `[damped − bare]` of the γ2/AES Ewald splits, the D4 SCC
charge channel and the periodic Hessian walks — goes through that one
function, so all of them evaluate the slab (chain) sum exactly. The softmin
exchange window (`lattice::softmin_images_window_masked`) neither wraps nor
scans a vacuum axis (`n = 0`, no wrap, never a window boundary), so a pair
separated across the vacuum keeps its true distance instead of being folded
back. `pair_margin` ignores the atomic spread along vacuum axes. `supercell`
and `kpoint_grid` refuse replication/divisions other than 1 along a vacuum
axis, and a `--bands` path must have zero component along it (one k point
there — a "dispersion" would be a constant). For the bulk mask every one of
these bodies executes the operation sequence it had before the mask existed
(strict bit-parity 5/5 before and after).

### 13.2 Approximate: the 3D Ewald sum over the padded cell is a stack

The monopole (§3) and multipole (§8) Ewald sums are left on the full 3D
lattice of the vacuum-padded cell. Two things follow.

**(i) The Ewald real-space half must be bulk-enumerated.** The split
`Σ_T 1/|r+T| = Σ_T erfc(α|r+T|)/|r+T| + (4π/V)Σ_{G≠0}(…)cos(G·r) − π/(α²V)`
is one identity over one lattice; the reciprocal half is built on the 3D
reciprocal cell, so the real-space half runs over the 3D image set as well
(`lattice_translations_within_bulk`). Masking it alone would drop
`erfc(α|r+T|)/|r+T|` for the stack images while keeping their smeared charges
in the reciprocal half — an `O(erfc(α L_vac))` error that is neither the bulk
nor the slab. The masked SR halves of §13.1 then mean that the stack copies
interact through the bare `1/r` (multipole) kernels of the Ewald part; that
interaction is exactly what §13.3 bounds, so the computed energy is
`E_slab + E_stack` (for a chain also `− E_depol`) with the spurious terms
quantified.

**(ii) What the stack adds — slab.** With in-plane cell `(a_p, a_q)`, area
`A = |a_p × a_q|`, normal `n̂`, perpendicular height `h = V/A`, the 2D lattice
potential of a point charge is (Lekner/Parry)

```
Σ_{T∥} 1/|(ρ+T∥, z)| = (2π/A) [ −|z| + Σ_{G≠0} e^{iG·ρ} e^{−|G||z|}/|G| ] + C ,
```

`G` the in-plane reciprocal vectors (`b_p = 2π (a_q × n̂)/A`, `b_q = 2π (n̂ × a_p)/A`).
The energy per cell is `E_home + ½ Σ_{n≠0} E_n` with
`E_n = Σ_ij q_i q_j φ_2D(r_ij + n c)`. For a neutral cell and non-overlapping
copies (`|n| h > Δz`, the atomic extent along `n̂`) the `G = 0` term vanishes
identically: `Σ_ij q_i q_j |z_ij − nh| = |n|h·Q² − sgn(n)(Q M_z − M_z Q) = 0`.
The rest is bounded term by term, `|Σ_ij q_i q_j e^{iG·ρ_ij} e^{−|G||z_ij − nh|}|
≤ (Σ|q_i|)² e^{−|G|(|n|h − Δz)}`, and summed over `n ≥ 1` (geometric series):

```
|E_stack| ≤ B_slab = (2π/A) Σ_{G≠0} Q_eff(|G|)² e^{−|G| L_vac} / ( |G| (1 − e^{−|G| h}) ),
L_vac = h − Δz ,   Q_eff(κ) = Σ|q_i| + κ Σ s_i |μ_i| + κ² Σ ‖Θ_i‖_F .
```

`Q_eff` folds the AES atomic dipoles/quadrupoles in through the derivative
factors of their Ewald kernels (each Cartesian derivative of a Fourier
component brings at most `|G|`); `s_i` is the AES dipole-leg kernel scale.
The monopole part is rigorous for the point charges the Ewald sum sees; the
multipole part is an upper bound up to the AES kernel prefactor conventions
(all ≤ 1 except `s_i`, which is applied). Leading decay rate: the smallest
in-plane `|G| = 2π/a_max`.

**(iii) Tin-foil depolarization — the dipole problem.** The conducting
(tin-foil) boundary condition of §3 differs from the isolated-slab boundary
condition by the Yeh–Berkowitz/Smith term: `E_3D = E_slab − 2π M_⊥²/V`,
`M_⊥ = n̂·(Σ q_i r_i + Σ μ_i)` the cell dipole along the normal. It is
independent of the vacuum except through `V = A h`, so it decays only as
`1/L_vac`: no practical vacuum converges a polar slab. The sum of a slab
therefore contains the missing term as part of its kernel (§13.5).

**(iv) What the stack adds — chain.** Chain along `â = a/|a|`, transverse
replica lattice `W_n = n_u w_u + n_v w_v` (`w` the transverse projections of
the vacuum vectors), chain radius `Δ` about the transverse centroid, closest
approach `d_n = ρ_n − 2Δ`. The 1D lattice potential is

```
Σ_n 1/√(ρ² + (x+na)²) = (2/a) [ −ln ρ + C + 2 Σ_{m≥1} K_0(G_m ρ) cos(G_m x) ],   G_m = 2πm/a .
```

* `m ≥ 1`: `K_0(x) ≤ √(π/2x) e^{−x}` at `x = G_m d_n`; a transverse
  derivative brings `G_m K_1(x)/K_0(x) ≤ G_m (1 + 1/(2x)) ≤ G_m + 1/d_n =: κ_m`,
  so `B_exp = (2/a) Σ_{n≠0} Σ_{m≥1} Q_eff(κ_m)² √(π/(2 G_m d_n)) e^{−G_m d_n}`.
* `m = 0` (the 2D Coulomb interaction of the line-averaged charges): with
  complex transverse coordinates `w_i` about the centroid,
  `Σ_ij q_i q_j ln|w_i − w_j − W_n| = Q² ln|W_n| − Σ_{k≥1} (1/k) Re[W_n^{−k} Σ_ij q_i q_j (w_i − w_j)^k]`.
  For a neutral cell `k = 1` vanishes; every odd `k` vanishes because
  `(w_i − w_j)^k` is antisymmetric under `i ↔ j` while `q_i q_j` is symmetric;
  `k = 2` gives `Σ_ij q_i q_j (w_i − w_j)² = −2P²` with `P = Σ q_i w_i` the
  transverse dipole, i.e. `E_n^{(2)} = −(2/a) Re[P²/W_n²]` — the conditionally
  convergent line-dipole lattice term, treated like (iii) with the same
  tin-foil form `2π|M_⊥|²/V` as an ORDER-OF-MAGNITUDE estimate (the exact
  lattice-shape coefficient is not derived here; a chain with a transverse
  dipole is refused when its estimate exceeds the tolerance). For `k ≥ 4`,
  differentiate the log series for each long-range AES leg before applying
  a bound. Let `x = 2Δ/ρ_n`. The absolute sums for zero, one and two
  derivatives are bounded by
  `x⁴/[4(1−x)]`, `x³/[ρ_n(1−x)]` and `x²(3−2x)/[ρ_n²(1−x)²]`,
  respectively. Multiply them by `Q²`, `2|a₀| Q U` and
  `|a₁|(U² + 4 Q T/3)`, where `Q = Σ|q_i|`,
  `U = Σ|s_i| |μ_i|`, `T = Σ‖Θ_i‖_F`, and `a₀, a₁` are the active
  long-range AES amplitudes. Each contribution has a `1/ρ_n⁴` leading
  decay. The two quadrupole legs carry `a₁/3` each, with a Frobenius
  norm of 2 for the complex transverse Hessian tensor.
  The cell energy bound multiplies their sum by `1/a`. For replicas
  past `R = 2Δ + 64 max(|w_u|, |w_v|)`, bound the remaining coefficient
  of `1/ρ_n⁴` by its value at `R`. Integrating over centered transverse
  lattice cells gives
  `π(1 + 2d/(3r))/(A_⊥ r²)`, where `d = (|w_u| + |w_v|)/2` and
  `r = R − 2d`. The 1D Coulomb kernel follows
  [Arnold and Holm (2005)](https://doi.org/10.1063/1.2052647).

### 13.3 Gates and refusals (`periodic::reduced`, `GeneratedScfOptions::reduced_periodicity_stack_tolerance` = 1e-6 Eh/cell)

* Charged slab/chain → `InvalidInput` before the SCF (the 3D neutralizing
  background would fill the vacuum; a charged slab has infinite Coulomb energy
  per cell — a different model, not an approximation of the requested one).
* After the SCF, with the converged Mulliken charges and AES multipoles: for a
  chain `2π|M_⊥|²/V > tol` → `NotImplemented` (the Ewald structure-factor
  route, quoting `|M_⊥|` and the missing energy); for both
  `B_exp + B_alg > tol` → `InvalidInput` quoting the bound and the vacuum
  thickness that would bring it under the tolerance
  (`L + ln(B_exp/tol)/G_min`, `L (B_alg/tol)^{1/4}`).
* The estimate/bound is printed by the CLI (`stack.*` lines) and echoed under
  `--scf-verbose`, so the interaction energy a vacuum sweep converges is
  visible, not assumed.
* Validation (`tests/pbc_reduced_periodicity.rs`, all with `tol = ∞` to
  measure): a non-polar water monolayer residual `E(L) − E(L_max)` decreases
  geometrically at the in-plane rate and sits under `B_slab(L)` at every
  `L`; the `T T T` cell with a 200-bohr vacuum agrees with the `T T F`
  declaration (two code paths, one physics) to the measured level; a
  non-polar water chain residual sits under `B_exp + B_alg` and follows the
  `1/L⁴` law between its far points; the fitted `1/L` coefficient of the plain
  stack of a polar monolayer matches the term the slab contains; and each sweep is shown to be
  non-vacuous (the smallest-vacuum residual is orders above the SCF floor).
  The measured numbers are recorded in the CHANGELOG entry.

### 13.4 Derivatives under a mask

Forces: the derivative buffers are folded over the same masked image sets as
the values, so the analytic gradient is the exact derivative of the computed
(masked + 3D-Ewald) functional; FD-gated on a slab in the test file.

Stress: `periodic_stress` is not refused for a slab/chain. It returns
`σ_αβ = (1/V) ∂E/∂ε_αβ` for the affine deformation `r → (1+ε)r`,
`A → A(1+ε)ᵀ` on all nine components — again the exact derivative of the
computed functional (every per-term virial runs over the masked image sets,
the Ewald virial over its bulk set), FD-gated on a slab. Its meaning is
reduced, and stated wherever it is exposed: the components along a vacuum
axis are the affine virial of the atomic coordinates there, not a lattice
property (there is no lattice degree of freedom along a vacuum vector), and
`V` includes the vacuum, so `σ` is a per-padded-cell-volume normalization
rather than a 2D/1D intensive stress (`V σ_∥` is the meaningful in-plane
quantity; divide by `A` for a slab, by `a` for a chain). Cell relaxation
(`--cell-opt`), elastic constants and the TOEC/FOEC/Grüneisen family — which
would treat the vacuum vector as a degree of freedom and normalize by `V` —
are refused with `NotImplemented` (strain response, `reduced::require_bulk`).

Hessians, phonons (`--phonons N1 N2 1`), TD: they run on the same masked
sums and bulk Ewald as the energy and are consistent with it; the §13.3 gate
applies to their SCF too. Replication along a vacuum axis is refused by
`supercell`.

### 13.5 The slab dipole term

For a neutral slab the plane-averaged (`G_∥ = 0`) part of the 3D sum is, for
`|z| < h`,

```
Γ_3D(z) = −(2π/A) ( |z| − z²/h − h/6 ) ,        Γ_slab(z) = −(2π/A) |z| .
```

The two differ by the constant `πh/(3A)`, which a neutral slab does not see,
and by `(2π/V) z²`, the field of the uniform background of §3 together with
the field between the copies. So every pair of a slab, a site with itself
included, gets

```
K(r) = −(2π/V) (n̂·r)² ,     ∂_a K = −(4π/V)(n̂·r) n_a ,     ∂_a∂_b K = −(4π/V) n_a n_b ,
```

and no higher derivative. `½ Σ_ij q_i q_j K(r_ij) = (2π/V)[M_⊥² − Q Σ_i q_i z_i²]`
is the Yeh–Berkowitz energy for `Q = 0`. Three properties follow from using
the pair kernel instead of the energy of the cell dipole:

* Every channel follows by the rule it already has. AES builds its long range
  from `∂Γ` and `∂∂Γ` times its amplitudes, so `μ` and `Θ` need no formula of
  their own; the Fock potential, the CPSCF kernel, the forces and all higher
  derivatives come out of the kernels they came out of before.
* It does not depend on the origin.
* The potential of a neutral slab equals that of the 2D sum itself:
  `±2πM_⊥/A` far above and below, so orbital energies are measured from the
  middle of the two vacuum levels, and the levels differ by `4πM_⊥/A`
  (`StackElectrostatics::vacuum_potential_step`).

Under a strain the atoms, the normal and the volume move:
`∂(n̂·r)/∂ε_ab = (n̂·r) n_a n_b`, `∂n_c/∂ε_ab = n_c n_a n_b − δ_cb n_a`, hence
`∂K/∂ε_ab = K (2 n_a n_b − δ_ab)`; the Jet lift of §3 recomputes `n̂` and `V`
from the seeded rows.

`K` is not periodic along the normal. It takes the separation of the atoms as
they are given, not the representative the bulk sum may shift by a cell; the
short-range sums do the same (§13.1), and copies that overlap are refused.

At `q ≠ 0` in the plane the zero mode is not summed: a phonon or response at a
commensurate `q` is computed on the supercell, where the phases cancel
`Σ_R e^{iq·R} K`. The first moments that the optical rotation of a crystal
needs leave the zero mode out and with it `K`.

Tests: the kernels against an independent two-dimensional Ewald sum, their
derivatives by position and strain, the matrix-free sum (`periodic::ewald`,
`periodic::ewald_matfree`); vacuum, axis, side and place of the slab, forces,
stress, Hessian and third derivatives (`tests/pbc_polar_slab.rs`).
