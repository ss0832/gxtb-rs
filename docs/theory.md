# Theory

The response framework with its derivations (sections numbered as cited from the source code, e.g. `theory §23`), then the generalized-response foundation and validation.

Contents:

- [Response framework — derivations required before implementation (the design §14, "items THEORY must cover first")](#response-framework--derivations-required-before-implementation-the design-14-items-theory-must-cover-first)
- [Generalized response: foundation and validation](#generalized-response-foundation-and-validation)

## Response framework — derivations required before implementation (the design §14, "items THEORY must cover first")

Status: written ahead of the unified response solver/second-order response/the 2n+1 assembly/the periodic open-shell response/§7. Each section names the design notes item it
serves, states the convention IDs it relies on (`src/response/conventions.rs`), and ends with
the numerical gate that pins it. Notation follows design §0.4: `X^{(ab)} = ∂²X/∂λ_a∂λ_b` (mixed
partial), `𝔉^a = Cᴴ(F^{(a)}_frozen + K[P^a])C` (full first-order Fock in the MO basis),
`𝔰^a = CᴴS^{(a)}C`, `f` = diagonal occupation matrix (nonzero on the occupied block only),
`ε` = diagonal orbital energies, `C` = converged MO coefficients with `CᴴSC = 1`. Primes
(`x′`) denote total λ-derivatives of a variational variable.

---

### 1. Lagrangian, stationarity, and what "2n+1 / 2n+2" means here (serves §5, §4b)

The energy is `E(λ) = E(P(λ), λ)` with `P = C_o f C_oᴴ` and the constraint `C_oᴴ S(λ) C_o = 1`.
Lagrangian:

    L(C_o, Λ; λ) = E(C_o f C_oᴴ, λ) − Tr[ Λ (C_oᴴ S(λ) C_o − 1) ],   Λ = f ε_o.

Stationarity in `C_oᴴ` gives `F C_o f = S C_o Λ`, i.e. the SCF equations (`W = C_o Λ C_oᴴ` is the
energy-weighted density); stationarity in `Λ` is the constraint. Both variables are stationary,
so for `x = (C_o, Λ)` and any smooth λ-dependence:

    E′   = L_λ
    E″   = L_λλ + L_λx x′
    E‴   = L_λλλ + 3 L_λλx x′ + 3 L_λxx x′x′ + L_xxx x′x′x′           (2n+1, n = 1)

The third line is the mixed third derivative of `L(x⁰ + Σ_c λ_c x^c, λ)` with `x` replaced by its
FIRST-order expansion; every term containing `x″` cancels by `L_x = 0` and its derivative
`L_xλ + L_xx x′ = 0`. The fourth derivative (2n+2) needs `x″` for some pairs; see §6.

#### 1.1 The "Hellmann–Feynman index" rule (design §5, Raman = 9 solves)

Define, for a fixed pair `(a,b)`,

    Ẽ^{(ab)}(x, x^a, x^b, x^{(ab)}; λ) := L_ab + L_ax x^b + L_bx x^a + L_xx x^a x^b + L_x x^{(ab)}.

It is stationary in `x^a` (`∂/∂x^a = L_bx + L_xx x^b = 0`, the first-order equation for `b`),
in `x^b` (likewise), and — **because the `L_x x^{(ab)}` term is included** — in `x`:

    ∂Ẽ/∂x = L_abx + L_axx x^b + L_bxx x^a + L_xxx x^a x^b + L_xx x^{(ab)} = 0,

which is exactly the second-order equation (differentiate `L_x(x(λ),λ) = 0` twice). Hence

    E^{(abc)} = ∂_c Ẽ^{(ab)} |_{x, x^a, x^b, x^{(ab)} fixed}
              = L_abc + L_acx x^b + L_bcx x^a + L_cxx x^a x^b + L_cx x^{(ab)},

where `∂_c` acts only on the explicit λ_c dependence of `L` (frozen derivatives `F^{(c)}`,
`S^{(c)}`, `E^{(c)}_frozen`, and the kernel-geometry objects `∂²F/∂λ_c∂P`). The third index `c`
needs no response solve; the pair `(a,b)` needs `x^a, x^b` and the second-order `x^{(ab)}`.
For Raman `(R,F,F)`: `a=b=F` ⇒ 3 first-order field solves + 6 second-order `U^{(FF)}` solves
= 9, and no `U^R`. In objects:

    L_cx x^{(ab)} = Tr(F^{(c)}_frozen P^{(ab)}) − Tr(S^{(c)} W^{(ab)}),

with the full second-order `P^{(ab)}, W^{(ab)}` (including `U^{(ab)}_vo`).

Gate: both assignments (HF index = c with `x^{(ab)}`, versus the symmetric 2n+1 form with
`x^a, x^b, x^c`) agree to the CG-tolerance-derived bound ("interchange identity", design §15(c)).

---

### 2. First-order equations, signed occupation-difference metric (serves §2.2, CONV-METRIC, the signed metric)

Bloch pair `(k+q, k)`: left block `C_L = C(k+q)`, right block `C_R = C(k)`. Amplitude `U_mn`
(`m` at `k+q`, `n` at `k`) over every pair with `g_mn := f_n(k) − f_m(k+q) ≠ 0` — both the
resonant block (`m` virtual at `k+q`, `n` occupied at `k`, `g = +f_max`) and the antiresonant
block (`m` occupied at `k+q`, `n` virtual at `k`, `g = −f_max`). At `q ≠ 0` these are
independent unknowns (trap 1); at `q = 0` the antiresonant block is `−conj` of the resonant one
and is not stored.

First-order density (home-row Bloch block `(k+q, k)`):

    δP(U) = Σ_k w_k C_L (g ∘ U) C_Rᴴ.

Differentiate `F(λ)C_o(λ) = S(λ)C_o(λ)ε_o(λ)` once, project with `C_Lᴴ … C_R`, use
`CᴴFC = ε`, `CᴴSC = 1`; for an element `(m,n)` outside the occupied–occupied block:

    (ε_m(k+q) − ε_n(k)) U_mn + [C_Lᴴ K_q[δP(U)] C_R]_mn = −R_mn,
    R_mn = [C_Lᴴ (F^{(a)}_frozen + K_q[P^{S,a}]) C_R]_mn − [C_Lᴴ S^{(a)} C_R]_mn ε_occ(m,n),

with `P^{S,a} = Σ_k w_k C_o(k+q) [−½(𝔰^a_oo f + f 𝔰^a_oo)] C_o(k)ᴴ` the closed-form
occupied–occupied (metric) part (`U^a_oo = −½ 𝔰^a_oo`, parallel-transport gauge).

**`ε_occ` is the eigenvalue of the occupied member of the band pair** — `ε_n(k)` on the
resonant block, `ε_m(k+q)` on the antiresonant one. The operator carries no sign flips
between the blocks, but the multiplier is not the same one, and an earlier revision of this
section wrote `ε_n(k)` flatly for both. **Corrected, when periodic open-shell response ran the first
`q ≠ 0` solve in this codebase.** The derivation is why: the equation above comes from
differentiating `F(λ)C_o(λ) = S(λ)C_o(λ)ε_o(λ)`, whose free column index is occupied, so it
is the resonant block; the antiresonant block is the conjugate of the `−q` equation written
for the occupied orbital at `k+q`. Two independent checks fail on the flat reading: (a) at Γ,
conjugating the antiresonant equation must reproduce the resonant one, which it does with
`ε_m(k+q)` and not with `ε_n(k)`; (b) the RHS must be symmetric under `k → −k−q`, or `δP(U)`
leaves the complex-symmetric sector and the q-phased kernel refuses it mid-CG — measured
relative defect `6.0e-1` at `q = ½`. The error could not surface before the periodic open-shell response because the
`q = 0` solver stores no antiresonant block.

**Metric caveat that comes with that block.** Once the antiresonant block exists the signed
occupation metric `⟨,⟩_g` is indefinite (`g_mn = f_n(k) − f_m(k+q)` is negative there), so a
CG residual must be measured in the `|g|`-weighted Euclidean norm; `√⟨r,r⟩_g` is a NaN.

**Convergence of the CG solve.** The recursively updated residual generates
the next conjugate direction. The convergence report uses the measured norm
of the right-hand side minus the operator applied to the returned amplitudes.
When the recurrence crosses the strict stopping tolerance but that measured
residual is still larger, CG restarts from the measured residual and keeps
the same iteration budget. The final measured residual also controls loose
convergence and provenance when the budget is exhausted. See Greenbaum,
[SIAM J. Matrix Anal. Appl. 18, 535–551 (1997)](https://doi.org/10.1137/S0895479895284944),
and van der Vorst and Ye,
[SIAM J. Sci. Comput. 22, 835–852 (2000)](https://doi.org/10.1137/S1064827599353865).

**Metric.** `⟨X,Y⟩_g := Σ_s Σ_k w_k Σ_mn g_mn Re( conj(X_mn) Y_mn )`.

*Self-adjointness of the kernel term.* With `K̃(U)_mn = [C_Lᴴ K_q[δP(U)] C_R]_mn`,

    ⟨X, K̃Y⟩_g = Σ_k w_k Σ_mn g_mn conj(X_mn) [C_Lᴴ K[δP(Y)] C_R]_mn
              = Tr[ δP(X)ᴴ K[δP(Y)] ]                      (definition of δP with the weights g)

and `K` is the Hessian of a real energy functional, real-linear (`K[iX] = iK[X]`), so
`Tr[Aᴴ K[B]] = conj(Tr[Bᴴ K[A]])`; taking the real part makes the form symmetric:
`⟨X,K̃Y⟩_g = ⟨K̃X,Y⟩_g`. The metric must be the signed `g`: with `|g|` (or with the
antiresonant amplitude sign-flipped) the identity `⟨X,K̃Y⟩ = Tr[δP(X)ᴴK[δP(Y)]]` fails and
CG converges to the wrong fixed point.

*Positivity.* `⟨X, DX⟩_g = Σ g_mn (ε_m(k+q) − ε_n(k)) |X_mn|²`: resonant `g > 0, Δε > 0`;
antiresonant `g < 0, Δε < 0` ⇒ every term positive. `⟨X, K̃X⟩_g = Tr[δP(X)ᴴ K[δP(X)]]` is the
second-order energy change of a stable ground state, `≥ 0`. Hence `A = D + K̃` is
symmetric positive definite in `⟨,⟩_g` and PCG applies (Jacobi `z = r / max(|Δε|, floor)`).

*Reduction at q = 0 (bit-identity claim, the bit-identity metric).* Single k, RHF: `g_ai = f_i = 2`; the legacy
`inner_product_f = 2 Σ f_i X_ai Y_ai` weights each element by 4. The two metrics differ by a
uniform factor 2 (a power of two): IEEE-754 scaling by a power of two is exact, so
`α_k = (r,z)/(p,Ap)` and `β_k` are bit-identical and so is the iterate sequence. The
implementation asserts the uniform power-of-two ratio and compares `U.to_bits()`.

*Anti-Hermitian sector (Γ, real orbitals).* Perturbation `iH_a` with `H_a` real antisymmetric;
`U = iV`, `V` real; `δP = i A(V)`, `A(V) = C_v V f C_oᵀ − C_o f Vᵀ C_vᵀ` real antisymmetric.
For every term with `p_dependence = SymmetricDualPopulation` the first-order descriptor is
`Tr(A·W) = 0` (`W` real symmetric), so only `DensityBilinear` (exchange) kernels act. Same
metric `⟨V, V′⟩ = 2Σ f_i V_ai V′_ai`.

Gate: conformance test `⟨X,(D+K̃)Y⟩_g = ⟨(D+K̃)X,Y⟩_g` (≤1e-9 relative) and `K[iX] = iK[X]`
(1e-13), applied generically to Γ / Route A / Route B / anti-Hermitian / spin-flip kernels.

---

### 3. Second-order response: normalization and the fixed-projector RHS (serves §4, the a=b second-order normalization, the fixed-virtual-projector right-hand side)

Full rotation `C(λ) = C(1 + U(λ))`, `U(λ) = Σ_a λ_a U^a + ½ Σ_ab λ_aλ_b U^{(ab)} + …`,
`𝔰(λ) = 1 + Σ λ_a 𝔰^a + ½ Σ λ_aλ_b 𝔰^{(ab)} + …`.

#### 3.1 Normalization (`ParallelTransport::second_order`)

The `λ_aλ_b` coefficient of `[(1+U)ᴴ 𝔰(λ) (1+U)]_oo = 1` is

    T^{(ab)} := 𝔰^{(ab)} + U^{aᴴ}𝔰^b + 𝔰^bU^a + U^{bᴴ}𝔰^a + 𝔰^aU^b + U^{aᴴ}U^b + U^{bᴴ}U^a,
    [U^{(ab)} + U^{(ab)ᴴ}]_oo = −T^{(ab)}_oo   ⇒   U^{(ab)}_oo = −½ T^{(ab)}_oo  (Hermitian choice).

Setting `b = a`:

    T^{(aa)} = 𝔰^{(aa)} + 2U^{aᴴ}𝔰^a + 2𝔰^aU^a + 2U^{aᴴ}U^a.

`U^{aᴴ}𝔰^a` and `𝔰^aU^a` are Hermitian conjugates of each other and are not equal on the
oo block in general — both must be kept. Field perturbations (`𝔰 = 0`):
`U^{(FF)}_oo = −U^{Fᴴ}U^F` (the λ²/2 normalization form `−½(…)` belonged to the `λ²/2` convention
and is superseded).

#### 3.2 First-order multiplier

From the oo block of the first-order projected equation,

    ε^a_o = [𝔉^a + U^{aᴴ}ε + εU^a]_oo = 𝔉^a_oo − ½(ε_o 𝔰^a_oo + 𝔰^a_oo ε_o),

where `𝔉^a` is the full first-order Fock (frozen + kernel on the full `P^a`), so `ε^a_o`
depends on `U^a_vo` through the kernel and is evaluated after the first-order solve.

#### 3.3 Fixed-projector RHS (`SecondOrderRhs::fixed_projector`)

Let `V(λ) = (1 + U(λ))_{·o}` (all rows, occupied columns), and

    G(λ) := Cᴴ[ F(λ) C_o(λ) − S(λ) C_o(λ) ε_o(λ) ] = 𝔉(λ)V(λ) − 𝔰(λ)V(λ)ε_o(λ) = 0.

Mixed second-order coefficient (`a ≠ b`; for `a = b` the same expression with the two
orderings coinciding), `(a,i)` element with `a` virtual, `i` occupied, using `V⁰ = I_{·o}`,
`𝔉⁰ = ε`, `𝔰⁰ = 1`:

    (ε_a − ε_i) U^{(ab)}_ai + [Cᴴ K[δP(U^{(ab)}_vo)] C]_ai
      = −(𝔉^{(ab)}_known − 𝔰^{(ab)} ε_i)_ai
        − [𝔉^a U^b_{·o} + 𝔉^b U^a_{·o}]_ai
        + [𝔰^a U^b_{·o} ε_o + 𝔰^b U^a_{·o} ε_o]_ai
        + [𝔰^a ε^b_o + 𝔰^b ε^a_o]_ai
        + [U^a_{·o} ε^b_o + U^b_{·o} ε^a_o]_ai,

    𝔉^{(ab)}_known = Cᴴ( F^{(ab)}_frozen + F^{(a)}_P[P^b] + F^{(b)}_P[P^a] + g[P^a,P^b] + K[P^{(ab)}_known] )C,
    P^{(ab)}_known = C( U^{(ab)}_oo f + f U^{(ab)}_oo + U^a f U^{bᴴ} + U^b f U^{aᴴ} )Cᴴ   (U^{(ab)}_vo := 0).

`U_{·o}` carries the oo block (`−½𝔰_oo`) and the vo block (solved); the vv block never
appears. The `(V⁰ ε^{(ab)}_o)_ai` term vanishes (virtual row). The legacy form built from
`U^{aᴴ}𝔉^b + 𝔉^bU^a + … − T^{(ab)}_ai ε_i` is algebraically equivalent but carries `U_vv`;
it is kept only as a `#[cfg(test)]` cross-gate.

Gate: `P^{(ab)}` vs central FD of `P^{(a)}` over `λ_b` (element-wise, ≤1e-6·‖P^{(a)}‖ after a
step sweep); `U^{(ab)}_vo = U^{(ba)}_vo` (≤1e-9, built non-symmetrically and asserted).

---

### 4. Third derivative E^{(3)} in the non-orthogonal basis (serves §5)

Apply §1 to the Lagrangian with the linear expansions `C_o(λ) = C_o + Σ λ_x C^x`
(`C^x = C U^x_{·o}`), `Λ(λ) = Λ + Σ λ_x Λ^x` (`Λ^x = f ε^x_o`), and `P(λ) = C_o(λ) f C_o(λ)ᴴ`
(quadratic in λ: `P^x = C^x f C_oᴴ + C_o f C^{xᴴ}`, `P^{(xy)}_{UU} = C^x f C^{yᴴ} + C^y f C^{xᴴ}`,
`P^{(xyz)} = 0`). Faà di Bruno on `E(P(λ),λ)`:

    E-part = E^{(abc)}_frozen
           + Σ_{(ab|c)} Tr(F^{(ab)}_frozen P^c)                 [E_λλP]
           + Σ_{(a|bc)} Tr(P^b F^{(a)}_P[P^c])                  [E_λPP, kernel-geometry]
           + Σ_{(a|bc)} Tr(F^{(a)}_frozen P^{(bc)}_UU)          [E_λP on the second-order density]
           + ⟨P^a, g[P^b, P^c]⟩                                 [E_PPP]
           + Σ_{(a|bc)} ⟨K[P^a], P^{(bc)}_UU⟩                    [E_PP]

and the two `Σ_{(a|bc)}` lines with `F^{(a)}_frozen` and `K[P^a]` combine into
`Σ Tr(𝐅^a P^{(bc)}_UU)` with the full `𝐅^a`. Third derivative of the constraint term
`−Tr[Λ(λ) C_o(λ)ᴴ S(λ) C_o(λ)]` (Λ and each `C_o` at most once, `S` any number of times):

    − Tr(W S^{(abc)})                                             [all three on S]
    − Σ_{(ab|c)} Tr(S^{(ab)} W^c),   W^c = C( U^c f ε + f ε U^{cᴴ} + f ε^c_o )Cᴴ
    − Σ_{(a|bc)} Tr(S^{(a)} W^{(bc)}_UU),
        W^{(bc)}_UU = C( U^b f ε U^{cᴴ} + U^c f ε U^{bᴴ} + U^b f ε^c_o + f ε^c_o U^{bᴴ} + U^c f ε^b_o + f ε^b_o U^{cᴴ} )Cᴴ
    − Σ_{(a|bc)} Tr( f ε^a_o ( U^{bᴴ}U^c + U^{cᴴ}U^b ) )         [one derivative on each of Λ, C_oᴴ, C_o; CᴴSC = 1]

Summing gives design §5.1 exactly. Only the `·o` columns of every `U` enter (`f` removes virtual
columns; `U^{bᴴ}U^c` restricted to the oo block uses `U_oo` and `U_vo`), so the vv gauge is
irrelevant — the assembly re-runs with `U_vv := 0` and asserts invariance. Under PBC every
trace becomes the k-conserving trace with the −q partner rule of §5 and the `g`-weighted
bilinear form for amplitude contractions; `q_a + q_b + q_c ≡ 0 (mod G)` is asserted.

Gate: β vs FD-α (rel ≤1e-4) and Kleinman symmetry; cubic force constants vs FD-of-Hessian
(≤1e-6 Eh/bohr³); arbitrary-order response direct Taylor `E_3` (U to order 3) vs this assembly (U to order 1).

---

#### 4.1 The unrestricted (open-shell) case (serves §5 the 2n+1/2n+2 assembly, design §13 β row)

Write the UHF stationarity problem in the direct sum

    C = C^α ⊕ C^β,   𝕊 = S ⊕ S,   f = f^α ⊕ f^β   (f^σ = 1 on the occupied block).   (4.10)

Every object §4 names is then block diagonal in the spin index — `U^x`, `𝔉^x`,
`𝔰^x`, `ε^x_o`, `W`, `P^{(xy)}_UU` — for two reasons that must both hold and do:
the orthonormality constraint `Cᴴ𝕊C = 1` does not mix the spins (the metric is
`S ⊕ S`, with no αβ block), and the uniform field couples to each spin Fock
through the same `P`-independent operator `h^{F_κ}`. Consequently every trace in
the §4 term list is additive over `σ`, and the single term that mixes the spin
channels is the kernel contraction:

    ⟨P^a, g[P^b, P^c]⟩  →  Σ_σ Tr( P^{a,σ} · g_σ[P^b, P^c] ),
    g_σ[X, Y] := Σ_{τυ} ∂²F_σ/∂P^τ∂P^υ [X^τ, Y^υ],   F_σ := ∂E/∂P^σ.               (4.11)

**What may not be summed over σ.** `E^{(abc)}_frozen` and `⟨P^j, F^{(i)}_P[P^k]⟩`
are single numbers of the whole tuple, not per-spin traces; summing the §4
assembly over the two spin channels would double them. The matrix objects are
per-spin and do sum. The implementation therefore refuses a frozen tuple that
carries a scalar object on the unrestricted path (typed refusal, the open-shell frozen-kernel engine)
rather than silently double-counting; for `(F, F, F)` all six such objects are
proven zeros, so β never needs them.

**Channel reduction of `g_σ`** (each verified against the code, not assumed):

- *Charge family and D4.* These depend on `P` only through the total Mulliken
  charges, and `∂q/∂P^α = ∂q/∂P^β = M`. So `F^{charge}_σ = A[v(q(P^tot))]` with
  `A` the spin-free shell→AO map, giving
  `g^{charge}_σ[X,Y] = A[(∂³E/∂q³)[M X^tot, M Y^tot]]` — the same object in both
  spins, evaluated on the total direction `X^tot = X^α + X^β`. The restricted
  closed form is reused unchanged. (Load-bearing premise, checked: for a UHF run
  the base shell/atomic charges are built from `P^α + P^β`, so the γ4 and switch
  branches already read total-density quantities.)
- *Spin polarization.* `E_spin = ½ Σ_{ll'} m_l W_{ll'} m_{l'}` is exactly
  quadratic in the shell magnetization and `m` is linear in `(P^α, P^β)`, so
  `F_{spin,σ}` is linear in `P` and `∂²F_spin/∂P² = 0` identically. The channel
  has no third-order term at all — not a small one.
- *Unified exchange.* Production is
  `F^x_σ = 2·direct(P^σ; q(P^tot)) + 2·[vsh(P^α) + vsh(P^β)]` (after the
  breakdown's total-density exchange cancels the `−K_uni[P^tot]` of the UHF
  swap). `direct` is linear in its density slot and affine in `q`; `vsh` is a
  pure quadratic form in its density slot — the same two identities the
  restricted path uses. Hence the per-spin exchange Fock is a quadratic
  polynomial in `(P^α, P^β)` and

      g^x_σ[X,Y] = 2{ D₁(X^σ)[dq_Y] + D₁(Y^σ)[dq_X] }
                 + 2 Σ_τ [ vsh(X^τ + Y^τ) − vsh(X^τ) − vsh(Y^τ) ],                  (4.12)

  the second (λ-response) block shared by both spins because λ depends on the
  total shell charges. The diagonal is
  `4[direct(D^σ; q+dq) − direct(D^σ; q)] + 4[vsh(D^α) + vsh(D^β)]`.

**Restricted limit as the gate.** At `P^σ = P/2`, `X^σ = X/2` the coefficients of
(4.12) are exactly what collapses `g_σ` onto the restricted `g`, and the whole
unrestricted β assembly onto the restricted one. That is checked numerically
rather than argued: kernel diagonal exactly `0`, bilinear `7.7e-18` relative, and
the full β tensor `3.4e-16` (water) / `2.2e-16` (H₂S) relative.

**A caveat about the finite-difference reference.** On an orbitally degenerate
open shell the field-difference route is not a valid reference for β. For no
(²Π) the UHF solution breaks the π* pair, and the SCF at `+h` lands on the other
symmetry-broken branch than at `−h` (`α_xx`/`α_yy` swap), so the central
difference measures the branch switch: FD `β_zxx = −4.2e2` against the analytic
`−3.2`, moving by ×17 rather than ×4 under a step halving, with an FD Kleinman
asymmetry of 0.996 against the analytic `6.1e-17`. Along a direction with no
swap the two routes agree at `1.2e-4` with ratio 4.00. This is a property of the
reference route, not of the response theory, and it is why the cross-gate
fixtures for open-shell β are NH₂ and CH₃.

### 5. Second derivative with the −q partner and the W(q) metric term (serves §3 the periodic open-shell response, the W(q) substitution rule)

Hellmann–Feynman in `a`, response in `b`:

    E^{(ab)} = E^{(ab)}_frozen + Tr(F^{(a)}_frozen P^b) − Tr(S^{(a)} W^b),
    P^b = δP(U^b_vo) + P^{S,b},   W^b = C( U^b f ε + f ε U^{bᴴ} + f ε^b_o )Cᴴ,  ε^b_o from §3.2.

Equivalence with `relaxed_total` Scheme A (`H_ab = L_ab + 2Σ f R^a U^b + Tr(F_R,a P^S_b) −
Tr(S_a W^{S,known}_b)`): the `−Tr(S^{(a)}W^b)` term splits into the `−ε_i 𝔰^a_ai U^b_ai` piece
of `R^a`, the `−Tr(S_a W^{S,known}_b)` piece, and `−Tr(𝔰^a_oo f [CᴴK[δP(U^b)]C]_oo)`, which is
exactly the `[CᴴK[P^{S,a}]C]_ai U^b_ai` piece of `R^a` by the symmetry of `K`
(`Tr(P^{S,a} K[δP(U^b)])` with `P^{S,a} = −½C_o(𝔰^a_oo f + f𝔰^a_oo)C_oᴴ`). Gate: q = 0
reduces to the Γ relaxed Hessian block to ≤1e-12.

**D(q).** `D_{κβ,κ′β′}(q)` is the mixed second derivative with respect to the amplitude of the
`−q` pattern (`ā`, the complex conjugate of the `+q` pattern) and the `+q` pattern (`b`).
Every object of the `ā` perturbation is the adjoint of the corresponding `+q` object
(`X^{(−q)}(k) = conj(X^{(+q)}(−k))`, valid for real real-space blocks, i.e. everything but B).
Rule: in every formula of this document, replace each `Xᴴ` by `X̄ := (X^{(−q)})ᴴ` and write
products as k-conserving block products carrying total wavevector `+q`:

    W^b_q(k) = C(k+q) [ U^b_q(k) f ε(k) + f ε(k+q) (U^{(−q)}(k+q))ᴴ + f ε^b_q(k) ] C(k)ᴴ,
    ε^b_q(k) = [ 𝔉^b_q(k) + (U^{(−q)}(k+q))ᴴ ε(k) + ε(k+q) U^b_q(k) ]_oo   (mixed (k+q,k) oo block),
    Tr(F^{(ā)} P^b) = Σ_k w_k tr[ F^{(a)}_q(k)ᴴ P^b_q(k) ],   Tr(S^{(ā)} W^b) = Σ_k w_k tr[ S^{(a)}_q(k)ᴴ W^b_q(k) ],

and amplitude contractions (`⟨U^{ā}, R^b⟩`-type) go through `SignedOccupationMetric::bilinear`
(`Σ_k w_k Σ_mn g_mn conj(U_mn) R_mn`, both blocks, no `Re`; the design notes the weighted bilinear form of D(q)). `D(q)` is asserted
Hermitian (never symmetrized) and gated by the supercell-folding identity.

---

### 6. Fourth derivative E^{(4)} (serves §5 analytic γ)

#### 6.1 Structure (single direction, then polarized)

Differentiate `E‴ = L_λλλ + 2L_λλx x′ + L_λxx x′x′ + L_λx x″` once more, eliminate `x‴` with
`L_λx x‴ = −x′·L_xx x‴` (first-order equation contracted with `x‴`) and the `x′`-contracted
third-order equation, then eliminate the remaining `x″` terms with the second-order equation
`L_xλλ + 2L_xλx x′ + L_xxx x′x′ + L_xx x″ = 0` contracted with `x″`:

    E⁗ = L_λλλλ + 4L_λλλx x′ + 6L_λλxx x′x′ + 4L_λxxx x′x′x′ + L_xxxx x′x′x′x′ + 3 ρ(x″),
    ρ(δx) := L_λλx δx + 2 L_λxx x′ δx + L_xxx x′x′ δx  =  − δx · L_xx x″           (2n+2, n = 1).

`ρ(δx)` is the `λλ`-coefficient of the first variation of `L` along `δx` (with `x` expanded
linearly); `ρ(x″) = −x″·L_xx x″`. **Only one of the two forms may be used** — the design §5.3
draft that listed the bracket `[L_λλx x^{(ab)} + 2L_λxx x′x^{(ab)} + L_xxx x′x′x^{(ab)}]` and
`L_xx x^{(ab)}x^{(cd)}` together cancels them (their sum is the second-order equation, ≡ 0),
i.e. it silently dropped the whole pairing contribution rather than double-counting a nonzero
quantity; that draft is superseded by this section.

Polarized (mixed partial, indices `a,b,c,d` distinct; equal indices follow by setting them equal):

    E^{(abcd)} = L_abcd + Σ_4 L_{abc,x} x^d + Σ_6 L_{ab,xx} x^c x^d + Σ_4 L_{a,xxx} x^b x^c x^d + L_xxxx x^a x^b x^c x^d
               + Σ_{3 pairings {ab|cd}} ρ^{(cd)}( x^{(ab)} ),
    ρ^{(cd)}(δx) = L_{cd,x} δx + L_{c,xx} x^d δx + L_{d,xx} x^c δx + L_xxx x^c x^d δx  =  − δx · L_xx x^{(cd)},

so `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` (asserted, ≤ CG-tolerance bound). The single
direction check: all indices equal ⇒ the pairing sum is `3ρ(x″)` ✓. Here `x = (U_{·o}, Λ)`
is the full variational variable (occupied columns of the rotation including the closed-form
oo block, and the multiplier `Λ = fε_o`); `x^{(ab)} = (U^{(ab)}_{·o}, fε^{(ab)}_o)` with
`ε^{(ab)}_o` the second-order multiplier from the oo block of the second-order projected
equation (evaluated after the `U^{(ab)}_vo` solve). Reducing to vo amplitudes only is not
allowed in the pairing term (the reduced Hessian is not `D+K̃` at second order because
`U_oo` depends quadratically on `U_vo` through `T^{(ab)}`).

#### 6.2 First-order-only terms (Faà di Bruno with `x` linear in λ)

E-part, `P(λ) = C_o(λ)fC_o(λ)ᴴ` quadratic in λ (`P^x`, `P^{(xy)}_UU = C(U^x f U^{yᴴ} + U^y f U^{xᴴ})Cᴴ`,
`P^{(xyz)} = 0`). Enumerate every way to put the indices `{a,b,c,d}` on explicit-λ derivatives
of `E` (set `Λ`) and on density derivatives grouped into blocks of size 1 (`P^x`) or 2
(`P^{(xy)}_UU`); each distribution appears once:

    |Λ|=4: E^{(abcd)}_frozen
    |Λ|=3: Σ_4  Tr( F^{(abc)}_frozen P^d )
    |Λ|=2: Σ_6  ⟨P^c, F^{(ab)}_P[P^d]⟩          + Σ_6  Tr( F^{(ab)}_frozen P^{(cd)}_UU )
    |Λ|=1: Σ_4  g^{(a)}[P^b,P^c,P^d]            + Σ_12 ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩
    |Λ|=0: h[P^a,P^b,P^c,P^d] + Σ_6 g[P^{(ab)}_UU, P^c, P^d] + Σ_3 ⟨P^{(ab)}_UU, K[P^{(cd)}_UU]⟩

with `F^{(Λ)}_P[X] = ∂^{|Λ|+1}E/∂λ^Λ∂P·X` (kernel-geometry objects: `F^{(a)}_P` exists as
`coupling_geometry_gradient`'s bilinear generalization, `F^{(ab)}_P` is the Jet `fock_p([a,b],[X])`),
`g^{(a)}[X,Y,Z] = ∂g/∂λ_a` (Jet `fock_p([a],[X,Y])`), `g = ∂²F/∂P²` (`restricted_g_matrix`,
native trilinear form), `h = ∂³F/∂P³` (`fourth_kernel`: γ4, first-order switch S⁗, D4 ζ⁗ only).

Constraint part `−Tr[Λ(λ)C_o(λ)ᴴS(λ)C_o(λ)]`, `Λ` and each `C_o` linear (at most one derivative each):

    − Tr( W S^{(abcd)} )
    − Σ_4  Tr( S^{(abc)} W^d )
    − Σ_6  Tr( S^{(ab)} W^{(cd)}_UU )
    − Σ_4  Tr( S^{(a)} W^{(bcd)}_ΛUU ),   W^{(bcd)}_ΛUU = C Σ_{(x,y,z) ∈ perm(b,c,d)} U^z f ε^y_o U^{xᴴ} Cᴴ
    (no S^{(0)} term: four derivatives cannot be placed on three linear factors)

with `W^d` and `W^{(cd)}_UU` as in §4.

#### 6.3 Pairing term in AO objects

`ρ^{(cd)}(δx)` is the §4 third-derivative formula with the third index replaced by the
variation `δx = (δU_{·o}, δΛ)` (no explicit-λ derivative with respect to δ, and `𝐅^δ = K[P^δ]`):

    ρ^{(cd)}(δx) = Tr( F^{(cd)}_frozen P^δ ) + ⟨P^δ, F^{(c)}_P[P^d]⟩ + ⟨P^δ, F^{(d)}_P[P^c]⟩
                 + Tr( 𝐅^c P^{(dδ)}_UU ) + Tr( 𝐅^d P^{(cδ)}_UU ) + ⟨K[P^δ], P^{(cd)}_UU⟩ + ⟨P^δ, g[P^c,P^d]⟩
                 − Tr( S^{(cd)} W^δ ) − Tr( S^{(c)} W^{(dδ)}_UU ) − Tr( S^{(d)} W^{(cδ)}_UU )
                 − Tr( f ε^c_o (U^{dᴴ}δU + δUᴴU^d) ) − Tr( f ε^d_o (U^{cᴴ}δU + δUᴴU^c) ) − Tr( δΛ (U^{cᴴ}U^d + U^{dᴴ}U^c) ),

    P^δ = C(δU f + f δUᴴ)Cᴴ,  W^δ = C(δU f ε + f ε δUᴴ + δΛ)Cᴴ,  P^{(dδ)}_UU, W^{(dδ)}_UU as in §4 with (d, δ).

Evaluated at `δx = x^{(ab)}`. Second-order pairs required: all six `(ab)` for four distinct
indices; only `(aa)` for `E^{(aaaa)}`; `(ab)` and `(cc)`-type for `Φ_iijj`.

#### 6.4 Gates

(i) arbitrary-order response direct Taylor `E_4` (U to order 2 in the paired directions) equals this assembly;
(ii) `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` for every pairing; (iii) single-direction check
`E^{(aaaa)}` against the 4-th central energy difference (Richardson-arbitrated);
(iv) γ vs FD of the analytic β (rel ≤1e-3) and Kleinman symmetry; (v) FOEC vs the strain FD
route; (vi) `Φ_iijj` vs the semi-diagonal FD quartic.

---

### 7. Arbitrary-order response (serves §4b arbitrary-order response)

With `V(λ) = (1 + U(λ))_{·o}` and Jet-valued `𝔉(λ), 𝔰(λ)` (SCF Fock functional evaluated on
the Jet-valued density `P(λ) = C V(λ) f V(λ)ᴴ Cᴴ` — descriptor chains as Jets, exchange as
finite polynomial products), the order-`α` (|α| = n) coefficient of `G(λ) = 𝔉V − 𝔰Vε_o` on the
virtual–occupied block reads

    (ε_a − ε_i) U_{α,ai} + [Cᴴ K[δP(U_{α,vo})] C]_ai = −(all other order-α terms, known from lower orders),

one solve per multi-index in graded order (same operator, same preconditioner);
`U_{α,oo}` from the order-α coefficient of `[(1+U)ᴴ𝔰(1+U) − 1]_oo = 0`
(`ParallelTransport::order_n`; `n = 2` reproduces §3.1 with the Taylor→derivative factor
`α!` on pure directions); `ε_{α,o}` from the oo block after the solve. Solve count
`binom(D+n, n) − 1`. Stationarity gates: the order-n energy coefficient does not depend on
`U_{n,vo}` (it does depend on `U_{n,oo}` through `−Σ f_i ε_i [T_n]_ii`).

---

### 8. Position operator under PBC (serves §6, CONV-POS, the position-operator definition/the ket phase of the Berry overlap)

Definition: `X^α(T) := ⟨μ,0| (r − T)_α |ν,T⟩` (ket-cell frame), `X(k) = Σ_T e^{ik·T} X(T)`.
Symmetric-site approximation `⟨μ0|r|νT⟩ ≈ ½(τ_μ + τ_ν + T) S(T)` gives
`X(T) ≈ ½(τ_μ + τ_ν − T) S(T)` and, with `Σ_T T e^{ik·T} S(T) = −i ∂_k S(k)`,

    X(k) = ½(τ_μ + τ_ν) S(k) + (i/2) ∂_k S(k),     X(k)ᴴ = ½(τ_μ + τ_ν) S(k) − (i/2) ∂_k S(k),
    ∂_k S(k) = i ( X(k)ᴴ − X(k) )                    (exact identity; Peierls `X = S·diag(R)` violates it).

Berry overlap: `S(k, k+b) = Σ_T e^{i(k+b)·T} ⟨μ,0| e^{−ib·r} |ν,T⟩` (the ket carries `e^{ib·T}`).
Then `∂_b S|_{b=0} = Σ_T e^{ik·T} [ (i/2) T − (i/2)(τ_μ + τ_ν) ] S(T) = ½ ∂_k S − (i/2)(τ_μ+τ_ν) S`, so

    X(k) = + i ∂_b S(k, k+b) |_{b=0},        X(k)ᴴ = − i ∂_b S(k+b, k) |_{b=0}.

The lattice-periodic part `½(τ_μ+τ_ν)S(k)` and the covariant part `(i/2)∂_kS + iS∂_k` are
each representative-dependent; only their sum, arising from one functional of absolute AO
positions, is invariant (gate: shifting one atom's representative by a lattice vector leaves
ε∞ and Z* unchanged to ≤1e-10). The overall sign of the field operator is fixed by the
molecular big-box limit against `field_coupling_fock` (≤1e-10).

---

### 9. Mixed strain–position second derivatives: Maxwell relation and frame (serves §7, CONV-FRAME, the exact Maxwell form/the mixed-derivative frame correction/the symmetrized frame correction)

Conventions: metric-tensor strain, `r → (1+ε) r`, `A → A(1+ε)ᵀ`, atoms affine
(`periodic/THEORY.md` §strain); `σ_ij = (1/V) ∂E/∂ε_ij`, `F_κβ = −∂E/∂r_κβ`.
Two parameterizations of a displacement `u`:

    (I)  r_κ = (1+ε)(r⁰_κ + u_κ)    (pre-strain, affinely carried displacement)
    (II) r_κ = (1+ε) r⁰_κ + u_κ      (post-strain Cartesian displacement)

With (I), `∂E/∂u_κβ = Σ_γ (∂E/∂r_κγ)(1+ε)_γβ`, and at `ε = 0`

    ∂²E/∂ε_ij∂u_κβ |_(I) = ∂²E/∂ε_ij∂r_κβ |_(II) + δ_βj ∂E/∂r_κi = ∂²E/∂ε_ij∂u_κβ |_(II) − δ_jβ F_κi.

Maxwell relation in the exact form

    ∂(V σ_ij)/∂r_κβ |_{cell fixed} = ∂²E/∂ε_ij∂r_κβ = −∂F_κβ/∂ε_ij |_{fractional coordinates fixed (I)}  + δ_jβ F_κi ,

i.e. the force must be taken in the affine frame `F̃_κβ(ε) = Σ_γ (1+ε)_γβ F_κγ(ε)` (default)
or the correction `−δ_jβ F_κi` added explicitly. The correction vanishes at equilibrium but not
on the distorted fixtures. For symmetric (Voigt) strain components the correction is
symmetrized per `StrainBasis`, and the weight follows from the chain rule
`∂/∂v_I = Σ_{(ij)∈I} (∂ε_ij/∂v_I) ∂/∂ε_ij`: in the **tensor amplitude basis**
(`ε_ij = ε_ji = v_I`) the weight is 1, correction `−(δ_jβ F_κi + δ_iβ F_κj)`; in the
**engineering basis** (`γ_I = ε_ij + ε_ji`, `ε_ij = ε_ji = γ_I/2`) the weight is ½, correction
`−½(δ_jβ F_κi + δ_iβ F_κj)`. (The "symmetric-tensor derivative" `½(∂_ij + ∂_ji)` of continuum
mechanics coincides with the engineering weight — that reading is what the ½ in the review
note referred to; `strain_frame.rs` implements `w_I = ½` engineering / `1` tensor and the
`CONV_VOIGT` doctest pins the consistent C_44 factor.) The
internal-strain tensor `Λ` used in `C^rel = C − ΛᵀΦ⁻¹Λ` is an equilibrium quantity and is not
affected. `MixedDerivativeFrame::{PreStrainAffine, PostStrainCartesian}` carries the choice.

Gate: `∂(Vσ)/∂r` (coordinate FD of the analytic stress × V) equals the affine-frame strain FD of
the analytic forces (≤1e-5 Eh/bohr²) on the distorted NaCl fixture before either is compared
to the analytic `Λ`.

---

### 10. Jet normalization and the f64 bit-identity contract (serves §1, CONV-TAYLOR/CONV-DERIV)

Coefficients `c_α = ∂^α f / α!`; the assembly layer only ever receives `derivative(α) = α!·c_α`
(`Normalization::Derivative`). Multiplication is a truncated convolution; elementary functions
use nilpotent Horner `g(f0+δ) = Σ_k g^{(k)}(f0) δ^k / k!` with `δ^{ORDER+1} = 0`. The `f64`
`Scalar` implementation is pure forwarding; genericized bodies preserve the operation sequence
(no reassociation, no `mul_add`, no `recip`, no `powi↔powf`), so `T = f64` monomorphizes to the
identical expression tree and the strict bit-parity gate stays 5/5. Complex-coefficient Jets
(`JetC`: real base point, c64 higher coefficients) reuse the same derivative tables because
`g^{(k)}(f0)` is evaluated at the real base point; they are needed only for arbitrary-order response at `q ≠ 0`.

---

### 11. Finite-q Ewald derivative kernels (serves §3 incommensurate q and the periodic and strain Jet seeds, the Ewald derivative orders)

Definition (q not on the reciprocal lattice; Ewald split at fixed α, no background term):

    Γ̃_q(r) = Σ_T e^{iq·T} erfc(α|r−T|)/|r−T|  +  (4π/V) Σ_G e^{−|q+G|²/4α²}/|q+G|² · e^{i(q+G)·r}

(the G = 0 term is included since |q| > 0). At q ≡ 0 (mod G) the K = 0 term is excluded
(regular kernel) and the neutralising background of the q = 0 Ewald applies — the two regimes
must never be mixed inside one kernel evaluation (`ewald_q.rs` already refuses Γ-lattice q for
the finite-q object). Derivative kernels of order n:

    ∇ⁿ Γ̃_q(r) = Σ_T e^{iq·T} ∇ⁿ[erfc(α|r−T|)/|r−T|]
               + (4π/V) Σ_G e^{−|q+G|²/4α²}/|q+G|² · (i(q+G))^{⊗n} e^{i(q+G)·r}.

`q` is never a Jet variable: write `e^{i(q+G)·r} = cos((q+G)·r) + i sin((q+G)·r)` with `r`
Jet-valued and the real-space term through `erfc` on a Jet distance — real Jets then give every
order n ≤ 6 with no complex Jet (the design notes the Ewald derivative orders). Under strain `G(ε) = (1+ε)^{−T}G⁰`, `V(ε)`,
`T(ε) = n·A(ε)` are Jet-valued at fixed α (§1.4(e)); `(q+G)·r` with `q` fractional-fixed is
strain-invariant in its ε-components only.

**Same-site terms (μ, ν on the same atom, r → 0).** The pair interaction excludes the T = 0
image of the bare `1/|r|`; the reciprocal sum contains it implicitly, so the smooth part
`erf(α r)/r` of the T = 0 image is subtracted. Its Taylor series

    erf(αr)/r = (2α/√π) [ 1 − α²r²/3 + α⁴r⁴/10 − α⁶r⁶/42 + … ]

is even in r, so the self-term for odd n is zero and for even n it is the n-th derivative
tensor of that series at r = 0, q-INDEPENDENT (no phase on T = 0):

    n=0:  2α/√π
    n=2:  −(4α³/(3√π)) δ_αβ
    n=4:  +(8α⁵/(5√π)) (δ_αβδ_γδ + δ_αγδ_βδ + δ_αδδ_βγ)
    n=6:  −(2α/√π)(α⁶/42) ∇⁶(r⁶) = −(16α⁷/(7√π)) Σ_{15 pairings} δδδ

(`∇^{2k}(r²)^k = 2^k k! Σ_{(2k−1)!!} δ…δ`, so `∇⁶ r⁶ = 48 Σ_{15 pairings}`; re-derived
independently in a compliance review — the periodic and strain Jet seeds gate still pins them numerically with a Jet3x4
in r). For odd n the reciprocal part at r = 0,
`(4π/V) Σ_G e^{−|q+G|²/4α²}/|q+G|² (i(q+G))^{⊗n}`, is purely imaginary and generally nonzero
at q ≠ 0 (the G-sum is not symmetric under q+G → −(q+G) unless q ≡ −q) — the finite-q dipole
self-field of design §3; no cancellation may be assumed.

**AES channel usage.** Energy kernels: q–q n = 0, q–μ n = 1, μ–μ and q–Θ n = 2 (the three legs
confirmed by the registry audit). Geometric derivatives raise n by one each: first-order
`F_R` needs n ≤ 3, the D(q) frozen block n ≤ 4, `Φ⁽³⁾(q)` n ≤ 5, `Φ⁽⁴⁾(q)` n ≤ 6.

**Gates per n.** (i) α-independence: two α values, relative ≤ 1e-9 on every tensor component;
(ii) phase-twist supercell identity: the primitive finite-q kernel of order n contracted with a
twisted charge/dipole pattern equals the supercell q = 0 kernel (`EwaldSummation::field_*`
family, n ≤ 3 available today; n ≥ 4 via the same supercell object made Jet-generic) on the
`e^{iq·T}`-modulated pattern, ≤ 1e-9 relative; (iii) time reversal `Γ̃_{−q}(r) = conj Γ̃_q(r)`
and block Hermiticity per n; (iv) `∇ⁿ` vs Richardson-arbitrated FD of `∇^{n−1}` (§1.6(d));
(v) same-site even-n prefactors vs the series above; (vi) non-vacuity floors on every
compared tensor.

---

### 12. Tin-foil boundary condition: three-place consistency for the uniform-field response (serves §6 the periodic electric-field response)

Under PBC the Coulomb kernel of a neutral cell is defined only up to the G = 0 (macroscopic)
term. The crate's Ewald objects — the charge kernel `EwaldSummation` (γ2) and the Nymand–Linse
AES derivative kernels — are **tin-foil** (conducting boundary): the G = 0 term is dropped, so
no depolarization field `−4πP/V` is generated by a uniform polarization. The uniform-field
response must use the same convention in three places or the dielectric constant is wrong by
exactly the depolarization factor:

1. the SCF Fock (ground-state Coulomb kernel) — tin-foil, fixed;
2. the response kernel `K` of the field CPHF (§2) — must be the same tin-foil kernel, i.e. the
   G = 0 term stays excluded; no depolarization field is generated, so the field the system
   responds to is the macroscopic (total) field inside the material, which under tin-foil
   coincides with the applied field;
3. the field operator and the observable: `V^F` built from `X(k)` (§8) and
   `ε∞ = 1 + 4π α^cell/V` with `α^cell = −⟨R^{F}, U^{F}⟩` — the standard `ε = 1 + 4πχ` with
   `χ = ∂P/∂E_macro`. (Had the kernel included the G = 0 depolarization term `−4πP/V`, the
   solve would be parameterized by the external field with the depolarization fed back, giving
   `α_ext` and the assembly `ε∞ = 1/(1 − 4π α_ext/V)`; mixing the two conventions gives
   neither. The first draft had these two labels swapped — a compliance review.)

Implementation rule: every Coulomb kernel object carries a `BoundaryCondition::TinFoil` tag
and `field.rs` asserts at construction that the SCF kernel, the response kernel and the
observable assembly all carry the same tag — a three-place mismatch is a typed error, never a
silently wrong ε∞. Gates: (i) molecular big-box limit `(ε∞ − 1)V/4π → α_mol` (rel ≤ 1e-3 at the
`big_box` fixture size — this limit is convention-sensitive: a depolarizing kernel converges to
a different number); (ii) `Z*` from the d/dk route vs the Berry-phase FD (§8), which is
boundary-condition-free; (iii) ASR `Σ_κ Z*_κ = 0`.

---

### 13. Spin–dipolar operator: sign decomposition pinned by the Laplace identity (serves §8.3, §9.2, the design notes the spin-dipolar sign decomposition)

    ∂_α∂_β (1/r_N) = (3 r_{N,α} r_{N,β} − r_N² δ_αβ) / r_N⁵  −  (4π/3) δ_αβ δ(r_N)

(distributional identity; trace: `Σ_α ∂²_α (1/r_N) = −4π δ(r_N)`). The traceless spin–dipolar
operator used by the SD term of J-coupling and by the hyperfine dipolar tensor is therefore

    T_αβ(r_N) := (3 r_{N,α} r_{N,β} − r_N² δ_αβ) / r_N⁵ = ∂_α∂_β (1/r_N) + (4π/3) δ_αβ δ(r_N),

so an implementation that differentiates the nuclear-attraction integral twice (Hermite index
shifts, §8.3) must add `(4π/3) δ_αβ ⟨μ|δ(r_N)|ν⟩` to obtain the traceless tensor. Gates:
(i) `Σ_α ⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N) χ_ν(R_N)` against the existing point-value machinery
(`ao_values_at_point`), exact to integration accuracy — this pins the sign of the δ-term;
(ii) `Tr T = 0` on the assembled tensor (≤ 1e-12 relative to its norm); (iii) rotation
covariance of `T`. The Fermi-contact operator is `(8π/3) δ(r_N)`, i.e. the same point-value
object with a different prefactor, so (i) ties FC and SD to one family.

---

### 14. GIAO convention for a parameterized Hamiltonian, and the `T^mag` model extension (serves §8.1–§8.2 molecular GIAO conventions/the imaginary response and magnetizability, the design notes the magnetic model extension)

**London orbitals.** `χ_μ(B) = exp(−(i/2c)(B × R_μ)·r) χ_μ`. In a two-center block the bra is
conjugated, so the pair phase is `exp(+(i/2c)(B × R_μν)·r)` with `R_μν = R_μ − R_ν` (the
origin `R_G` cancels in every pair, which is why a literal "shift R_G" gate is vacuous — see
N1 below). Expanding in B:

    S_μν(B) = S_μν + (i/2c) (B × R_μν)·⟨μ|r|ν⟩ − (1/8c²) ⟨μ| ((B × R_μν)·r)² |ν⟩ + O(B³),

so `S^{(B)}` is imaginary antisymmetric (`Σ^{(B)} := Im S^{(B)}` real antisymmetric, from the
existing dipole moments) and `S^{(BB)}` is real symmetric (second moments). Sign bookkeeping:
`(B × R_μν)·r = B·(R_μν × r)`, so the first-order block is `+(i/2c) B_α ε_αβγ R_μν,β ⟨μ|r_γ|ν⟩`.
(The sign was inverted in the first draft — bra conjugation forgotten; caught by compliance
a review finding. A global sign flip of `S^{(B)}` cancels in χ but flips σ and every cross term with
the `T^mag` `L·B` operator, so the gate below must include a σ-level sign check: the H-atom
`σ_dia = (α²/3)⟨1/r⟩ > 0` closed form and the diamagnetic dominance for a closed-shell
s-only system.)

**Rule for the parameterized terms (the convention, one sentence).** Every object that the
model builds from an overlap-type integral inherits the London phase of that integral;
every object that is a parameter or a function of descriptors (levels, CN, EEQ charges,
kernels γ, τ, Λ) is B-independent. Concretely: `H0 = f(levels, CN) ∘ S̃` ⇒ `H0(B) = f ∘ S̃(B)`
with `S̃(B)` the diatomic-frame scaled overlap carrying the same phase structure; the AES
moment blocks, the ACP projector overlaps and the H0-anisotropy moment blocks are phased
likewise (they are moment integrals); Mulliken populations use `S(B)`. This is the only
choice under which a rigid translation of the molecule acts on every block by the same
diagonal gauge (N1) — mixing phased and unphased objects breaks the covariance and the
gate below catches it.

**Consequences for the first-order response (§2, anti-Hermitian sector).** With `P` real
symmetric: `q_A(B) = Σ_{μ∈A} (P S(B))_μμ` is real to first order (`Tr(P·iΣ) = 0`), so every
`SymmetricDualPopulation` / `SpinPopulation` term has zero first-order response and zero
first-order Fock; the first-order Fock `F^{(B)} = i·Φ` (Φ real antisymmetric) comes from
`f ∘ S̃^{(B)}`, the phased AES/ACP/H0-anisotropy blocks, and the exchange family (bilinear in
`P` with the phased `S`: `F_x^{(B)}` = the production exchange Fock with one `S` replaced by
`Σ^{(B)}` — the `overlap_adjoint` directional derivative). `S^{(B)} ≠ 0` makes B a
perturbation with an overlap response: the occ–occ metric term of §2 applies
(`U^{B}_oo = −½ 𝔰^{B}_oo`, imaginary antisymmetric), unlike the uniform electric field.
Second order: `E^{(BB)}_frozen` collects `S^{(BB)}`-type terms from every Mulliken-dependent
term (`Σ_s v_s pop_s^{(BB)}`, real), plus `S̃^{(BB)}`, moment/projector second-order blocks.

**`T^mag` — a model extension, declared as such.** Because `H0` is not an operator
integral, London phases alone produce r-moment terms only; the physical `½(p + A/c)²`
contributions — the paramagnetic `L·B/2c` and the diamagnetic `A²/8c²` — are generated by
Nothing in the model. They are therefore added explicitly:

    T^mag_μν(B) := ⟨μ_B| ½(p + A/c)² |ν_B⟩ − ⟨μ| ½p² |ν⟩,
    first order: (1/2c) B·⟨μ| L_{mid} |ν⟩  (angular momentum about the pair midpoint, GIAO-consistent),
    second order: (1/8c²) ⟨μ| (B × (r − R_mid))² |ν⟩  (Langevin term, second moments).

This is not a convention but a change of Hamiltonian, documented as `[experimental]`; without
it a single-center system has `χ ≡ 0` and the H-atom gate `χ = −⟨r²⟩/6c²` (for an s-Gaussian
contraction) fails identically. All integrals are Gaussian moment/derivative integrals:
`⟨μ|(r−O)_β ∂_γ|ν⟩ = −∂⟨μ|(r−O)_β|ν⟩/∂R_{ν,γ}` (from `moment_grad_cgto_multi`),
`⟨μ|L_{O,α}|ν⟩ = −i ε_αβγ · that` (`p = −i∇` ⇒ `L_α = −i ε_αβγ r_β ∂_γ`; the first draft had
`+i`, a compliance review), second moments for the Langevin block. No Boys function.

**Gates.** N1 (translation covariance): translate the molecule by `d` at fixed B; every
phased block transforms by `D = diag(e^{iφ_μ})`, `φ_μ = (1/2c) B·(R_μ × d)`; χ and σ invariant
≤ 1e-8 relative, `A` and `Φ` covariant ≤ 1e-10 — this catches an unphased `S` in `PSP`, a
non-conjugated pairing, or a forgotten projector phase. N3: `H^{(B)}` Hermiticity asserted,
never symmetrized. Oracle: a finite-B complex SCF (test-only, sesquilinear Fock on a
Hermitian complex density) gives `χ = −[E(h) + E(−h) − 2E(0)]/h²` at `h = 1e-3`, ≤ 1e-4
relative — the only end-to-end check of the convention. Closed forms: H-atom Langevin
`−⟨r²⟩/6c²` (≤ 1e-12 for the contraction), H₂ literature order `[experimental]`.

#### 14.1 The geometry gradient at finite B for a collinear OPEN-SHELL reference (serves §8.2 the imaginary response and magnetizability)

Written, against the implementation (`src/magnetic/gradient.rs`,
`src/magnetic/field.rs`). The restricted case is derived in `magnetic::gradient`'s module
docs; what follows is only what changes with two spin channels, and the one term that hides.

**The chain rule with two channels.** Under the pair-midpoint (Peierls) phase the whole
parameterized functional is production's own functional at the effective density
`P_eff = Re(P ∘ Θ̄)`, and a pair-local family sees `θ` only through it, so
`∂E_pl/∂θ_μν = F_pl,μν P′_eff,μν` with `F_pl = ∂E/∂P_eff`. A collinear UHF state has three
effective densities — `P_eff` (charge stage, `H0`, the dynamic-OFX `λ` response) and
`P_eff^σ` (the spin-polarization shell potential, the spin-Zeeman block) — with
`P_eff = P_eff^α + P_eff^β` by linearity. The chain rule is therefore

    ∂E_pl/∂θ_μν = Σ_σ F^σ_pl,μν · P′^σ_eff,μν ,
    F^σ_pl := ∂E/∂P_eff^σ = F_shared + V^σ_spin ± h_Z ,

which collapses onto the restricted form when the two channels coincide. Summing the
densities before contracting is the error to avoid: `V^α_spin = −V^β_spin` and
`h^α_Z = −h^β_Z`, so the pooled contraction cancels exactly the spin-dependent part.

The unified exchange is the other channel-resolved family. Its open-shell form is
`E_x = 2(E_x[P^α] + E_x[P^β])`, linear in each channel's adjoint set, so every geometry
adjoint (metric, `γ`, `κ`, `λ` with the `RI` diagonal folded in, and the `λ`-response shell
potential) enters as `2(A^α + A^β)` — the same combination production's real UHF assembly
forms, which is what makes the finite-`B` correction a difference of two evaluations of one
functional rather than of two different ones.

**The spin-Zeeman block, and why it is not a constant shift.** The coupling is
`H_Z = g_e μ_B B·S`; for a collinear reference the quantization axis is `B̂`, so
`h^σ = ±shift · S(B)` with `shift = −(g_e μ_B/2)|B|` on the majority channel. It is a
Multiple of the phased metric. Two consequences follow, and they point in opposite
directions:

1. `Re tr(P^σ S(B)) = N_σ` exactly (the orbitals are normalized against `S(B)`), so
   `E_Z = shift·(N_α − N_β)` is a constant in the geometry and `dE_Z/dR = 0`. An
   implementation that dropped the block entirely would give the right gradient.
2. The shift enters every orbital energy of its channel rigidly, `ε^σ → ε^σ ± shift`, so the
   energy-weighted density is `W = W_0 + shift(P^α − P^β)` exactly, and the Pulay leg
   `−Re tr(W dS(B)/dR)` carries that whether or not anyone asked for it.

So the term contributes three legs that sum to zero:

    ∂E_Z/∂S_μν = shift (P_eff^α − P_eff^β)_μν                      (integral leg)
    ∂E_Z/∂θ_μν = shift (P′^α_eff − P′^β_eff)_μν S_μν               (phase leg)
    −Re tr(W_Z dS(B)/dR),  W_Z = shift(P^α − P^β)                  (Pulay leg)

and the Pulay one is UNAVOIDABLE — it comes out of the solver's `W`. An assembly that takes
`W` from the solve (as any variational gradient must) and omits the first two is wrong by the
full size of the third, while still reducing to production at `B = 0`, still satisfying
`Σ_κ dE/dR_κ = 0`, and still passing N1. On the distorted CH3 radical at `|B| = 1.23` a.u.
that error is 9.6e-5 Eh/bohr against a gradient of 1.19e-2 — 0.8 %, which reads as a
converged force on any optimizer tolerance.

The gate that separates the two is not a rearrangement of this algebra: it is
`G(include_spin_zeeman = true) = G(include_spin_zeeman = false)`, two independent solves and
two independent assemblies, measured at 2.3e-13 Eh/bohr while `E` moves by the full
`shift·(N_α − N_β) = −4.5036e-3 Eh`. The three-leg cancellation is measured alongside at
1.3553e-20.

**The two halves are not equally exposed, and the asymmetry has to be said.** The integral
halves are 9.6333e-5 Eh/bohr, four orders above the finite-difference resolution, so the
`G(on) = G(off)` gate falsifies an assembly missing either of them. The phase halves are
`O(B³)` — `shift ∝ B`, `P′_eff ∝ sin θ ∝ B`, `∂θ/∂R ∝ B` — and come to 3.7402e-9 at
`|B| = 1.23` a.u., which is under both the finite-difference agreement (4.0809e-9) and the
on/off bound. Worse, they cancel one level down: the `±shift·S` rows of `F^σ_pl` and the
Zeeman part of `W` in the Pulay phase row both land inside the same `⟨Φ, ∂θ/∂R⟩`
contraction, so the assembled phase leg is net Zeeman-free and shows neither. No numerical
gate on the total constrains them. What does is a structural one, taken at the seeds where
the two are still separate: one converged state, one pair of channel densities, the seeds
built twice with the coupling on and off, and the difference in `⟨phase_adjoint, ∂θ/∂R⟩`
compared against the reported vector (8.7309e-22 of 3.7402e-9), plus the rows themselves
against `shift·S` (1.1276e-17 of 4.5036e-3).

**N1 for the open-shell gradient.** Unchanged in form and still the net: a rigid translation
acts on every phased block as `D = diag(e^{iφ_μ})`, so `G(R + d) = G(R)` atom by atom. The
spin-Zeeman block is a live participant — it is `shift·S(B)`, so a version whose explicit legs
used the unphased metric while its Pulay half used the phased one would still sum to zero and
would fail here. Measured: 2.3389e-13 Eh/bohr under `d = (0.7, −1.1, 0.4)` bohr, with
`|Σ_κ G_κ| = 5.6091e-14` and the spin-Zeeman leg's own sum at 1.3553e-20.

---

### 15. Non-collinear g-xTB: SU(2)-covariant exchange (spin-trace rule), spin spirals in the rotating frame, magnon DFPT (serves §9.3 the molecular noncollinear SCF–the rotating-frame spin spiral, design §9.3)

Status: drafted, pending formula review. Every equation is written against the
f64 implementation surveyed in the text (file:line). Conventions: CONV-BLOCH, CONV-ROWMOD,
CONV-COLPHASE, CONV-METRIC as in `src/response/conventions.rs`; `tr` = AO trace,
`Tr` = trace over spin⊗AO, `Tr_spin` = 2×2 spin trace, `⟨A,B⟩_F = Σ_ij A_ij B_ij`
(the Frobenius product `Matrix::trace_product`, `src/matrix.rs:150-165`, no conjugation).

#### 15.1 Setup and the invariance requirement

Spinor density (`nao = n`):

    P ∈ C^{2n×2n},  P = P†,  P = Σ_{στ} |σ⟩⟨τ| ⊗ P^{στ},  P^{στ} ∈ C^{n×n},  (P^{στ})† = P^{τσ}.   (15.1)

So `P^{αα}, P^{ββ}` are Hermitian and `P^{αβ} = (P^{βα})†`. Collinear embedding:
`P^{αα} = P_α`, `P^{ββ} = P_β` (real symmetric), `P^{αβ} = P^{βα} = 0`. Global spin rotation
`U ∈ SU(2)` (H0, S, ACP are spin-free and there is no SOC, design §9.3, so the energy must be
invariant):

    P → (U ⊗ 1) P (U ⊗ 1)†,   blockwise  P^{στ} → Σ_{σ′τ′} U_{σσ′} P^{σ′τ′} conj(U_{ττ′}).   (15.2)

A **blockwise (spin-scalar) map** is `A = 1_spin ⊗ A_AO` with `A_AO` C-linear on `C^{n×n}`:

    (1 ⊗ A)[P] = Σ_{στ} |σ⟩⟨τ| ⊗ A[P^{στ}].                                              (15.3)

*Covariance lemma (two lines).* Insert (15.2) into (15.3) and use C-linearity of `A`
(the spin coefficients `U_{σσ′} conj(U_{ττ′})` are complex scalars; `A` must contain no
complex conjugation, see 15.5):

    [(1⊗A)[(U⊗1)P(U⊗1)†]]^{στ} = A[ Σ U_{σσ′} P^{σ′τ′} conj(U_{ττ′}) ] = Σ U_{σσ′} A[P^{σ′τ′}] conj(U_{ττ′})
    ⇒ (1⊗A)[(U⊗1)P(U⊗1)†] = (U⊗1) (1⊗A)[P] (U⊗1)†.                                       (15.4)

Three candidate pairings of `P` with `Y := (1⊗A)[P]`, with `I = (σ,μ)`, `J = (τ,ν)`:

    chain (trace):   𝒯[P] := Tr(P Y)   = Σ_{στ} tr( P^{στ} A[P^{τσ}] ),                      (15.5a)
    sesquilinear:    𝒮[P] := Tr(P† Y)  = Σ_{IJ} conj(P_IJ) Y_IJ = Σ_{στ} tr( (P^{τσ})† A[P^{τσ}] ), (15.5b)
    Frobenius:       ℱ[P] := Tr(Pᵀ Y)  = Σ_{IJ} P_IJ Y_IJ       = Σ_{στ} tr( (P^{στ})ᵀ A[P^{στ}] ). (15.5c)

Under (15.2), by (15.4) and cyclicity, `𝒯 → Tr((U⊗1)P(U⊗1)† (U⊗1)Y(U⊗1)†) = Tr(PY)`:
**𝒯 is invariant**. `𝒮 = 𝒯` because `P† = P` (15.1): **𝒮 is invariant**. For ℱ,
`((U⊗1)P(U⊗1)†)ᵀ = (U*⊗1) Pᵀ (U*⊗1)†`, so

    ℱ → Tr( (U*⊗1) Pᵀ (U*⊗1)† (U⊗1) Y (U⊗1)† ),   invariant only if U* = U.               (15.6)

Explicit failure, rotation about z by θ, `U = diag(e^{−iθ/2}, e^{+iθ/2})`: (15.2) gives
`P^{αβ} → e^{−iθ} P^{αβ}`, `P^{βα} → e^{+iθ} P^{βα}`, diagonal blocks unchanged. The
spin-off-diagonal part of each pairing transforms as

    𝒯 ∋ tr(P^{αβ} A[P^{βα}]) → e^{−iθ} e^{+iθ} tr(P^{αβ} A[P^{βα}])   (invariant),
    ℱ ∋ tr((P^{αβ})ᵀ A[P^{αβ}]) → e^{−2iθ} tr((P^{αβ})ᵀ A[P^{αβ}])   (NOT invariant).            (15.7)

(Transposition on the spin index is complex conjugation composed with `†`; `U* = σ_y U σ_y`
is unitarily equivalent to `U` but not equal to it, which is what (15.6) measures. The real
subgroup `U* = U`, rotations about y, is the only place where ℱ happens to be invariant.)

**Rule 15.R1.** Every pairing of two density factors in the restricted (f64) energy is to be
read as the chain trace (15.5a) over spin⊗AO, never as (15.5c). design §9.3 states this as
"every product of two density elements becomes a spin-2×2 trace (`conj ↔ †`)": for a pair of
AO elements the spin trace `Tr_spin(P_μν X_νμ)` is the chain form, `Tr_spin(P_μν X_μν)` is not.

*Why the f64 code is nevertheless correct.* For real symmetric `P` (collinear, real MOs)
`Pᵀ = P† = P`, hence

    𝒯[P] = 𝒮[P] = ℱ[P]   for  P = Pᵀ ∈ R^{n×n},                                                (15.8)

which is why `E = ½·trace_product(P, K)` (`kfock.rs:683`) and the split-form
`P̃_μν P̃_μν` pairings (`ofx_bocorr.rs:246-282, 441-453`) are exact in the collinear limit and
why the non-collinear build reduces bit-identically to `unrestricted_spin_g_focks`
(`cpscf_uhf.rs:89-129`) when `P^{αβ} = 0` and the diagonal blocks are real (15.2 with
`U = 1` and the same f64 operation sequence, §10 contract). Outside that manifold (15.7)
says the three readings differ at first order in `P^{αβ}`, so the choice is not cosmetic.

#### 15.2 The restricted functional, its UHF form, and the non-collinear extension

**Stage map** (`kfock_unified_with_adjoint`, `src/formula/fock/kfock.rs:623-901`; all
kernels `G` (shell), `κ` (atom), `λ` (onsite), `ri` real and spin-free; `∘`-type Hadamards
defined at `kfock.rs:66-133, 215-220, 241-267`):

    T1 = S·P,   K1 = ½·S·P·S,
    P2    = shell(T1) + atom(T1) + fx(T1) + ri(T1) + diag(½·symv(diag T1)),
    Kbase = fx(K1) + ri(K1) + shell(K1)            + diag(¼·symv(2·diag K1)),
    P3    = shell(P)  + fx(P)  + ri(P)             + diag(½·symv(diag P)),
    stage[P] = Kbase + (P2 + ½·S·P3)·S,                                                   (15.9)
    K[P]  = finalize_ktrue(stage[P]) = −⅛(stage[P] + stage[P]ᵀ)   (`kfock.rs:313-326`),
    E_prod[P] = ½⟨P, K[P]⟩_F                                        (`kfock.rs:683`).

`stage` is R-linear in `P` and, extended entrywise to complex `P`, C-linear (it contains
products with real matrices, real Hadamards, and one plain transpose, the OFX read
`x[(v,u)]`, `kfock.rs:95-133`; no conjugation), so the lemma (15.4) applies. The four `S`
factors are S₁ (in `T1`), S₂ (right factor of `K1`), S₃ (left factor of `½·S·P3`), S₄
(closing `·S`); §15.8 uses this labelling.

**Restricted functional in trace form.** For `P = Pᵀ` real,
`E_prod = −(1/16)[⟨P, stage⟩_F + ⟨P, stageᵀ⟩_F] = −(1/16)[tr(Pᵀ stage[P]) + tr(P stage[P])]`, so

    E^R[P] := −⅛ tr( P · stage[P] ),         E^R = E_prod  on real symmetric P.              (15.10)

(15.10) is the trace-pairing extension `E₁` of `src/response/kernel.rs:84-115` (module docs,
`ExchangeAntisym::TracePairing`, the production choice of design §2.2). Trace adjoint
`stage^⋆`: `tr(A·stage[B]) = tr(stage^⋆[A]·B)` for all `A, B`; the coded Frobenius object
`M[D] = ∇_P tr(D·stage[P])` is `M[D] = (stage^⋆[D])ᵀ`, so `K₁[D] = −⅛(stage[D]ᵀ + M[D])`
is the transpose of `−⅛(stage[D] + stage^⋆[D])`. The test `kernel.rs:437-451`
(`K₁_sym = production` to 1e-12 on symmetric input) is the statement

    Sym( stage^⋆[X] ) = Sym( stage[X] )   for real symmetric X,                              (15.11)

i.e. the production Fock is the gradient of the production energy. The identity holds without
the projection: every pass `h` of (15.9) is a real Hadamard factor with a symmetric kernel, a
transposed read with a symmetric kernel, or a symmetric map of the diagonal, so
`tr(A h(B)) = tr(h(A) B)`. With `h₁` the passes of `K1` and `P`, `h₂` that of `T1`,

    stage[X] = h₁(½ S X S) + h₂(S X) S + ½ S h₁(X) S,
    tr(A h₂(S X) S) = tr(h₂(S A) S X),     tr(A h₁(½ S X S)) = tr(½ S h₁(A) S X),
    ⇒   stage^⋆[X] = stage[X]     for every X and every S, real or complex.                    (15.11a)

`stage[P]` of a symmetric `P` is not symmetric; its antisymmetric part (~2e-3 on water) is
removed by the closing symmetrization.

**UHF as coded** (`src/integrals/potential.rs:1460-1500`, `src/hessian/cpscf_uhf.rs:89-129`):
`nonlinear_energy_and_fock(P_tot)` contains `E^R[P_tot]` and `K[P_tot]` once; the swap adds
`2(E^R[P_α] + E^R[P_β]) − E^R[P_tot]` and, on each spin, `−K[P_tot] + 2K[P^σ]`. Net:

    E_x^{UHF} = 2 Σ_σ E^R[P^σ] = −¼ Σ_σ tr( P^σ · stage[P^σ] ),   F_x^σ = 2 K[P^σ].            (15.12)

Closed shell `P^σ = P/2`: quadratic homogeneity gives `2·2·E^R[P]/4 = E^R[P]` ✓.

**Non-collinear extension.** Replace the spin sum in (15.12) by the chain trace (15.5a)
over spin⊗AO with the blockwise map (15.3), and impose reality (the trace of a Hermitian
`P` against `𝒴 := (1⊗stage)[P]` is not automatically real, because `stage ≠ stage^T` with
`stage^T[X] := (stage[Xᵀ])ᵀ`; for real symmetric `X` it drops out):

    E_x^{NC}[P] := −¼ Re Tr( P 𝒴 ) = −⅛ Tr( P (𝒴 + 𝒴†) ),   𝒴^{στ} = stage[P^{στ}],
                 = −⅛ Σ_{στ} tr( P^{στ} stage[P^{τσ}] + P^{στ} (stage[P^{στ}])† ).                (15.13)

`Re Tr(P𝒴) = Tr(P·½(𝒴+𝒴†))` for Hermitian `P`, so `½(𝒴+𝒴†)` is the spinor analogue of
`finalize_ktrue`'s `½(stage+stageᵀ)` with `ᵀ → †`; `(𝒴†)^{στ} = (𝒴^{τσ})† = (stage[P^{τσ}])†
= (stage[(P^{στ})†])†`. Invariance: `Tr(P𝒴)` is invariant by (15.4), hence so is its real
part. Checks: (i) `P^{αβ} = 0`, real diagonal blocks ⇒ `(15.13) = −⅛ Σ_σ tr(P^σ(stage+stageᵀ)[P^σ])
= −¼ Σ_σ tr(P^σ stage[P^σ])` = (15.12) termwise ✓; (ii) closed shell ⇒ `E^R[P]` ✓.
`stage` acts blockwise because every ingredient of (15.9) is spin-free; the only spin
structure of HF-like exchange is the index chain `P^{στ}…P^{τσ}` (one spin label per
density factor, contracted in a ring), which is what (15.5a) encodes.

**Fock.** Convention `δE = Tr(F δP) = Σ_{στ} tr(F^{στ} δP^{τσ})`, i.e. `F^{στ}_μν = ∂E/∂P^{τσ}_νμ`
(for real symmetric `P` this is the Frobenius gradient). Vary (15.13):

    δE = −⅛ Tr( δP (𝒴+𝒴†) ) − ⅛ Tr( P (δ𝒴 + δ𝒴†) ),
    Tr(P δ𝒴)  = Tr( 𝒵 δP ),            𝒵 := (1⊗stage^⋆)[P],   (trace adjoint, blockwise)
    Tr(P δ𝒴†) = conj Tr(δ𝒴 P†) = conj Tr(𝒵 δP) = Tr( 𝒵† δP )   (P† = P, δP† = δP),
    ⇒  F_x = −⅛ ( 𝒴 + 𝒴† + 𝒵 + 𝒵† ) = −¼ Herm( 𝒴 + 𝒵 ),   Herm(X) := ½(X + X†).             (15.14)

Blockwise, with `(𝒵†)^{στ} = (stage^⋆[P^{τσ}])† = (stage^⋆[(P^{στ})†])†`:

    F_x^{στ} = K^{NC}[ P^{στ} ],
    K^{NC}[X] := −⅛ ( stage[X] + stage^⋆[X] + (stage[X†])† + (stage^⋆[X†])† ),                  (15.15)

the same restricted kernel map on every spin block, extended to non-Hermitian complex
`X` (the off-diagonal blocks) by (15.15); it is C-linear in `X` only up to the `†` terms,
i.e. R-linear, exactly like §2's `K` (`K[iX] = iK[X]` holds because `(i X)† = −i X†` and the
`†` terms carry `X†` linearly: `K^{NC}[iX] = −⅛(i stage[X] + i stage^⋆[X] + (−i)(stage[X†])†·(−1)…)`,
write it out: `(stage[(iX)†])† = (−i stage[X†])† = +i (stage[X†])†`, so every term picks up
`+i` ✓). Collinear reduction: real symmetric `X`, use (15.11):

    K^{NC}[X] = −⅛( stage[X] + stage[X]ᵀ + stage^⋆[X] + stage^⋆[X]ᵀ ) = −¼( stage[X] + stage[X]ᵀ ) = 2 K[X],   (15.16)

so `F_x^{σσ} = 2K[P^σ]`, `F_x^{αβ} = 0`. The `−K[P_tot]` of `cpscf_uhf.rs:108-113` is not part
of the exchange functional: it cancels the `K[P_tot]` that `nonlinear_energy_and_fock_inner`
(`:104-105`) adds once as the restricted exchange of the total density. In the non-collinear
build `F^{charge}[n]` (design §9.3) must therefore either omit the restricted exchange of `n`
or add and subtract it in the same f64 operation order as the UHF swap; bit-identity with
`unrestricted_spin_g_focks` (gate (i) of design §9.3) requires the latter if the f64 path is
shared, and the collinear branch must call `finalize_ktrue` rather than evaluate (15.15).

**Sector of the kernel for response.** The response kernel is the derivative of (15.15)
in `P`, i.e. (15.15) itself applied to `δP^{στ}`; on a Hermitian `δP` its charge legs
(`λ(q)`, §15.3(f)) act through `δn` only.

#### 15.3 Channel-by-channel spin-trace rule

Write `X := S·P` (spinor blocks `X^{στ} = S P^{στ}`; not symmetric even for symmetric `P`,
`Xᵀ = PS`), `Z := ½·S·P·S`. Every energy piece of `tr(P·stage[P])` is one of two index
structures, and each has one covariant spinor reading (2×2 matrices `A_ab := [A^{στ}_ab]`):

    ring     : Σ_{bc} c_bc A_bc B_cb   →   Σ_{bc} c_bc Tr_spin( A_bc B_cb ),                      (15.17a)
    same-pair: Σ_{ab} c_ab A_ab B_ab   →   Σ_{ab} c_ab Tr_spin( A_ab B_ab ),                      (15.17b)

both obtained by applying `stage` blockwise and closing with the chain trace (15.5a); the
Frobenius reading `Σ_{στ} A^{στ}B^{στ} = Tr_spin(A_ab B_abᵀˢ)` (spin transpose) is excluded by
(15.7). Both (15.17a) and (15.17b) are invariant (`A → UAU†` blockwise, cyclicity). In the
collinear limit `A^{αβ} = 0` both reduce to `Σ_σ A^σ B^σ`; they differ at `O(|P^{αβ}|²)`.

(a) **MFX** (`shell_hadamard_add`, `kfock.rs:66-73`), three placements in (15.9):

    tr( P·(G∘X)·S )   = Σ_{bc} G_bc X_bc X_cb                     ring,      X_cb = (Σ_a S_ca P_ab)
    tr( P·(G∘Z) )      = Σ_{ab} G_ba P_ab Z_ba                     same-pair (P vs ½SPS)
    tr( P·½S(G∘P)S )   = Σ_{cd} G_cd P_cd (SPS)_dc                 same-pair                       (15.18)

With `E_prod = −(1/16)[tr(P·stage) + tr(P·stageᵀ)]` this is exactly the split form
`−(1/16)Σ P_ab S_al P_lk S_kb (g_ak + g_ab + g_lk + g_lb)` (`mfx.rs:30-65`): `g_ak, g_lb`
are the two rings, `g_ab, g_lk` the two same-pairs. Spinor: `Tr_spin(X_bc X_cb)` and
`Tr_spin(P_ab Z_ba)`, `Tr_spin(P_cd (SPS)_dc)`. Changes for `P^{αβ} ≠ 0`: yes.

(b) **BOCORR** (`atom_hadamard_add`, `kfock.rs:76-90`, on `T1` only, `−4κ` off-atom):

    E_bocorr^{unified} = −(1/16)·2·Σ_{bc}(−4κ_bc) X_bc X_cb = ½ Σ_{bc} κ_bc X_bc X_cb   (ring).      (15.19)

Spinor: `½Σ κ_bc Tr_spin(X_bc X_cb)`; with `P̃ := ½(X + X†)` Hermitian (`P̃_cb = (P̃_bc)†`)
the ring is the `Tr_spin(P̃_bc P̃_bc†)`-type structure of design §9.3. The split dual form
(`ofx_bocorr.rs:246-282`, `½κ P̃_μν P̃_μν`, `P̃ = ½(PS+SP)`) on symmetric `P` is

    ½Σ κ_bc P̃_bc² = ⅛Σ κ_bc (X_bc + X_cb)² = ½Σ κ_bc X_bc X_cb + ⅛Σ κ_bc ([S,P]_bc)²,          (15.20)

i.e. the ring plus a term in the commutator `[S,P] = X − Xᵀ` that does not vanish for
symmetric `P`. **Open (15.20).** The survey statement "split and unified differ exactly when
`P` is not real symmetric" is verified above for MFX (15.18) but (15.20) says the BOCORR
dual form is a different functional already on symmetric `P` (in addition to the known
cross-l difference of OFX). To be measured (`DIAG_SPLIT_KFOCK` vs unified on one converged
`P`) before the molecular noncollinear SCF; the non-collinear build follows the unified ring (plan decision,
`ExchangeAntisym::TracePairing`), not the dual form.

(c) **OFX transposed read** (`onsite_fx_hadamard_add`, `kfock.rs:95-133`, `y_uv += ½λ_uv x_vu`):

    tr( P·fx(X)·S ) = Σ_{uv} X_vu · ½λ_uv X_vu = ½Σ_{uv} λ_uv X_vu X_vu          same-pair,
    tr( P·fx(Z) )    = ½Σ_{ab} λ_ba P_ab Z_ab                                  same-pair,
    tr( P·½S·fx(P)·S ) = ½Σ_{cd} λ_cd P_dc (SPS)_dc                            same-pair.          (15.21)

Spinor: `½Σ λ_uv Tr_spin(X_vu X_vu)`, the design §9.3 rule `Tr_spin(M_vu M_vu)` (product of the
2×2 block with itself, not with its adjoint). This is the exchange contraction of a
`(uu|vv)`-type pairing (`P^{στ}_uv P^{τσ}_uv`), whereas a `(uv|vu)`-type pairing gives the
ring `Tr_spin(X_uv X_vu)`; the collinear limit and SU(2) invariance do not distinguish them
(both reduce to `Σ_σ (X^σ_uv)²` when `P^σ` is symmetric), only the stage's index structure
does, which is why the non-collinear build must be derived from one stage. The split OFX
term 1 (`ofx_bocorr.rs:441-453`, `P̃_kl λ_kl P̃_kl`) is the same-pair shadow
`Tr_spin(P̃_kl P̃_kl)`, consistent with (15.21) but restricted to same-l. Same-shell mixed
branch (`u ≠ v`, same shell, `r = ri[shell]`, `fac = 2l−1`,
the diagonal's own coefficient `(2l+1) − 2`, so the shell stays invariant under rotations):

    Σ_{uv} X_vu · r[(fac+2) X_vu − 2 X_uv]  →  r Σ_{uv} [ (fac+2) Tr_spin(X_vu X_vu) − 2 Tr_spin(X_vu X_uv) ],   (15.22)

one same-pair and one ring piece; the ring piece is the one that acts on antisymmetric real
`A` (§2, `½λA_vu = −½λA_uv`), the same-pair piece is what the K₁ sign flip refers to.

(d) **Diagonal-only channels** (`onsite_ri_hadamard_add` `kfock.rs:215-220`, `onsite_fx_symv`
`kfock.rs:241-267`). A "diagonal" of a spinor block is the 2×2 matrix
`X_uu = ½ n_u 1 + ½ m⃗_u·σ⃗`, `n_u = Tr_spin X_uu`, `m⃗_u = Tr_spin(σ⃗ X_uu)`; with `Tr(σ_iσ_j) = 2δ_ij`:

    ri  : Σ_u (−2 ri_u) X_uu X_uu  →  −2Σ ri_u Tr_spin(X_uu X_uu) = −Σ_u ri_u ( n_u² + m⃗_u·m⃗_u ),
    symv: ½Σ_{uv} λ_uv X_uu X_vv   →  ½Σ λ_uv Tr_spin(X_uu X_vv)  = ¼Σ λ_uv ( n_u n_v + m⃗_u·m⃗_v ),  (15.23)

and likewise for the `diag K1`, `diag P` placements (`Tr_spin(P_aa Z_bb)`, `Tr_spin((SPS)_cc P_cc)`).
Collinear check: `n = X^{αα}+X^{ββ}`, `m_z = X^{αα}−X^{ββ}` ⇒ `½(n²+m²) = Σ_σ (X^σ_uu)²` ✓.
These channels do change for `P^{αβ} ≠ 0` (transverse `m_x, m_y` enter through `m⃗·m⃗`);
they are not charge-only. `X_uu` is complex in general; (15.13) takes the real part.

(e) **VSH and every population functional** (`onsite_vsh_shell_potential`,
`src/integrals/charge_kernels.rs:3480-3553`, `pop_l = Σ_{μ∈l}(S·P)_μμ`): the population is the
spin-traced diagonal, `pop_l → Σ_{μ∈l} Tr_spin(X_μμ) = pop_l(n)`, `n = P^{αα} + P^{ββ}` (design §9.3
"every charge term unchanged"). No magnetization dependence; Fock `δ_στ`-diagonal.

(f) **λ(q) affine channel** (`build_dynamic_ofx_lambda`, `potential.rs:1436-1441`; charges
`scf.rs:1402-1419`): `q_s = q_ref,s − pop_s(n)` from `n` only (UHF: `scc_variables_from_density(P_tot)`,
`potential.rs:1470-1473`). The kernel value is unchanged; the λ-response Fock
`Σ_s (∂E_x^{NC}/∂λ)(∂λ/∂q_s)(∂q_s/∂P)` is `δ_στ`-diagonal with the `λ`-adjoint accumulated as
`Re Σ_{στ}` of the blockwise chain pairings (the `lambda_adjoint` of `kfock.rs` on complex
blocks), reproducing `−resp[P_tot] + 2(resp[P_α]+resp[P_β])` (`potential.rs:1485-1491`).

| channel | collinear pairing | spinor pairing | changes for `P^{αβ} ≠ 0`? |
|---|---|---|---|
| MFX ring (`g_ak, g_lb`) | `G_bc X_bc X_cb` | `Tr_spin(X_bc X_cb)` | yes |
| MFX same-pair (`g_ab, g_lk`) | `G_ab P_ab Z_ab` | `Tr_spin(P_ab Z_ba)` | yes |
| BOCORR (`T1` only) | `−4κ X_bc X_cb` | `Tr_spin(X_bc X_cb)` | yes |
| OFX transposed read | `½λ_uv X_vu X_vu` | `Tr_spin(X_vu X_vu)` | yes |
| OFX same-shell mixed | `r[(fac+2)X_vu² − 2X_vuX_uv]` | (15.22) | yes |
| RI diagonal | `−2ri_u X_uu²` | `−ri_u(n_u² + m⃗_u²)` | yes (transverse) |
| symv diagonal | `½λ_uv X_uu X_vv` | `¼λ_uv(n_un_v + m⃗_u·m⃗_v)` | yes (transverse) |
| VSH | `pop_l(P)` | `pop_l(n)` | no |
| λ(q) value | `q(P_tot)` | `q(n)` | no |
| split BOCORR dual / OFX t1,t2 | `P̃_μν²`, `P̃_kk P̃_ll` | not carried forward (15.20) | n/a |

#### 15.4 Spin-polarization term

**Mulliken population of a complex block.** The code's `pop_μ = Σ_ν P_μν S_μν` (`scf.rs:1364-1370`,
no `Re`, no conjugation) equals `(P Sᵀ)_μμ = (PS)_μμ` for real symmetric `S`, and equals
`(SP)_μμ` only if `P` is symmetric. For a Hermitian complex spinor block (2×2 at AO index `μ`):

    ((PS)_μμ)† = (S P†)_μμ = (SP)_μμ,   so   Re-part := P̃_μμ := ½[(PS)_μμ + (SP)_μμ] is Hermitian 2×2,   (15.24)

the symmetric dual population of design §9.3 (`P̃ = ½(PS+SP)`), which is what makes the
magnetization below a real 3-vector. Definition (Mulliken convention of `scf.rs:1368`, one
`S` per AO pair, spin trace on the pair):

    m⃗_l := Σ_{μ∈l} Σ_ν Re Tr_spin( σ⃗ P_μν ) S_νμ = Σ_{μ∈l} Tr_spin( σ⃗ P̃_μμ ),   n_l := Σ_{μ∈l} Tr_spin( P̃_μμ ).   (15.25)

Components, with `σ_x = [[0,1],[1,0]]`, `σ_y = [[0,−i],[i,0]]`, `σ_z = diag(1,−1)` and
`Tr(σA) = Σ_{στ} σ^{στ} A^{τσ}` for a 2×2 `A = P̃_μμ`:

    Tr(σ_z A) = A^{αα} − A^{ββ},   Tr(σ_x A) = A^{αβ} + A^{βα},   Tr(σ_y A) = −i A^{βα} + i A^{αβ},
    ⇒  m_z = pop_l(P̃^{αα} − P̃^{ββ}),   m_x + i m_y = 2 pop_l(P̃^{βα}),   m_x − i m_y = 2 pop_l(P̃^{αβ}),   (15.26)

`pop_l(B) := Σ_{μ∈l} B_μμ` on an AO block. The block is `P^{βα}` (row β, column α), fixed by
`(σ_y)^{αβ} = −i`; the pair is a conjugate pair because `conj(P̃^{βα}_μμ) = P̃^{αβ}_μμ` follows
from `conj(P^{βα}_μν) = P^{αβ}_νμ` and the symmetric dual: with the one-sided sum
`conj((P^{βα}S)_μμ) = (S P^{αβ})_μμ ≠ (P^{αβ}S)_μμ`, so the two transverse components would
not be conjugates and `m⃗` would not be real. Collinear: `P̃^{σσ}_μμ = pop_μ(P^σ)` bit-identically
(real symmetric `P^σ`, same sum), so `m_z = pop_l(P_α) − pop_l(P_β)` = `updown_to_total_magnet_values`
(`scf.rs:1755-1770`) and `m_x = m_y = 0`.

**Rotation covariance.** `P_μν → U P_μν U†` blockwise (15.2) gives `Tr(σ_i U A U†) = Σ_j R_ij(U) Tr(σ_j A)`
with `R(U) ∈ SO(3)`, so `m⃗_l → R(U) m⃗_l` as a 3-vector, and

    E_spin = ½ Σ_{ll′} W_{ll′} m⃗_l · m⃗_{l′}      (W real symmetric, same-atom shell pairs only,
                                              `charge_kernels.rs:3626-3647`; `e_spin`, `charge.rs:63-74`)   (15.27)

is SU(2) invariant (`m⃗·m⃗′` is a scalar). Collinear: `½ΣW m_z m_z′` = `e_spin` ✓.

**Fock.** `V⃗_l := Σ_{l′} W_{ll′} m⃗_{l′}` (`spin_potential` componentwise, `charge.rs:84-94`),
`δE = Σ_l V⃗_l·δm⃗_l`, and from (15.25)

    δm⃗_l = Σ_{μ∈l} ½ Σ_ν [ Tr_spin(σ⃗ δP_μν) S_νμ + S_μν Tr_spin(σ⃗ δP_νμ) ],
    δE = Σ_{στ} Σ_{μν} ½ ( V⃗_{l(μ)} + V⃗_{l(ν)} )·σ⃗^{στ} S_μν δP^{τσ}_νμ
    ⇒  F_spin^{στ}{}_{μν} = ∂E/∂P^{τσ}_νμ = ½ ( V⃗_{l(μ)} + V⃗_{l(ν)} )·σ⃗^{στ} S_μν,                    (15.28)

which is design §9.3's `Σ_l (Wm⃗)_l·σ⃗^{στ} popmap_l` with `popmap_l` the symmetric AO map
`½(δ_{l(μ)=l} + δ_{l(ν)=l}) S_μν`. The derivation used `Tr_spin(σ⃗ δP_μν) = Σ_{στ} σ⃗^{στ} δP^{τσ}_μν`
and, in the first term, the relabelling `μ ↔ ν` to bring both pieces onto `δP^{τσ}_νμ`;
Hermiticity of (15.28) follows from `(σ⃗^{στ})* = σ⃗^{τσ}` and real `V⃗, S`.
With `σ^± := ½(σ_x ± iσ_y)` (`σ⁺ = [[0,1],[0,0]]`, `σ⁻ = [[0,0],[1,0]]`) and `V^± := V_x ± iV_y`:

    V⃗·σ⃗ = V_z σ_z + V⁻ σ⁺ + V⁺ σ⁻,   (V⃗·σ⃗)^{αβ} = V⁻,   (V⃗·σ⃗)^{βα} = V⁺,
    F_spin^{βα}{}_{μν} = ½ ( V⁺_{l(μ)} + V⁺_{l(ν)} ) S_μν,   V⁺_l = Σ_{l′} W_{ll′} m⁺_{l′},   m⁺ := m_x + i m_y = 2 pop(P̃^{βα}).   (15.29)

**Collinear limit, bit-for-bit.** `m⃗ = (0,0,m_z)`, `V⃗ = (0,0,V_l)`, `σ_z^{αα} = +1`, `σ_z^{ββ} = −1`,
`σ_z^{αβ} = 0`:

    F^{αα}_μν = +½ (V_{l(μ)} + V_{l(ν)}) S_μν,   F^{ββ}_μν = −½ (V_{l(μ)} + V_{l(ν)}) S_μν,   F^{αβ} = 0,   (15.30)

which is `add_shell_population_potential_to_ao` (sign `+1`, `scf.rs:1458-1470`) applied to
`alpha_shell_potential = V` and `beta_shell_potential = −V` (`charge.rs:122-126`) through
`sign·0.5·(V_{sh(μ)} + V_{sh(ν)})·S_μν` (`scf.rs:1493-1502`). Multiplication by `±1.0` and negation
are exact in IEEE-754, so (15.30) is bit-identical to the UHF map provided the spinor code
forms `0.5·(V_μ + V_ν)·S` in the same operation order and takes the `m_z` route (15.26)
through the same population sums; the transverse pieces are exact zeros, not rounded ones.

**Response kernel of the spin term** (used in §15.7): (15.28) is linear in `P`, so on a
density perturbation `δP` the kernel is (15.28) with `V⃗ → δV⃗_l = Σ W_{ll′} δm⃗_{l′}[δP]`, and
by (15.29) the spin-flip block couples only to `δm⁺ = 2 pop(δP̃^{βα})`.

#### 15.5 Code assumptions that break for `P^{αβ} ≠ 0`, and the covariant replacement

Each item: what the f64 code assumes (file:line), why it fails on a Hermitian spinor `P`,
and the replacement. "Complex Frobenius convention": `δE = Re Σ_IJ conj(X̄_IJ) δX_IJ`.

1. `trace_product(A,B) = Σ A_ij B_ij` (`matrix.rs:150-165`) used as `½Tr(PK)` (`kfock.rs:683`).
   Fails by (15.7). Replace by `Re Tr(P† Y) = Re Σ conj(P_IJ) Y_IJ` (= `Re Tr(PY)` for `P = P†`).
2. `symmetrize() = ½(M_ij + M_ji)` without conjugation (`matrix.rs:265-274`; `kscf.rs:400`;
   `cpscf_uhf.rs:126-127`). Replace by the Hermitian part `½(M + M†)`, blockwise
   `½(M^{στ} + (M^{τσ})†)`: conjugation and the spin transpose `αβ ↔ βα`.
3. `ps = sp.transpose()` (`mfx.rs:50`, assumes `Pᵀ = P`, `Sᵀ = S`). Replace by `PS = (SP)†`
   for Hermitian `P`, blockwise `(P^{στ}S) = (S P^{τσ})†`.
4. `finalize_ktrue = −⅛(stage + stageᵀ)` (`kfock.rs:313-326`). Valid only because of (15.11)
   on real symmetric input. Replace by (15.15), which by (15.11a) is
   `−¼(stage[X] + (stage[X†])†)`, i.e. `−¼·2 Herm(stage[X])` for Hermitian `X`. This settles the
   former open point 15.5(4) (`Herm(stage^⋆[X]) = Herm(stage[X])` on Hermitian complex `X`).
5. Adjoint seed `Σ̄ = −(1/16)(P + Pᵀ)` (`kfock.rs:714-724`, from `fock_adjoint = ½P` through the
   finalize adjoint). For (15.13) in the complex Frobenius convention:

       δE = −¼ Re Tr(P δ𝒴) = −¼ Re Σ_IJ P_IJ δ𝒴_JI  ⇒  𝒴̄ = −¼ P† = −¼ P   (UHF-normalized; −⅛ P restricted),   (15.31)

   and every `.transpose()` in the adjoint chain (`t.transpose()`, `p3_t`, `s_t`, `p1_t`,
   `t1.transpose()`, `kfock.rs:728-736, 888-890`) becomes a conjugate transpose; the
   overlap/γ/κ/λ/ri adjoints, being adjoints of real spin-free parameters, are
   `Re Σ_{στ}` of the blockwise chain contractions.
6. Same-index-pair-squared pairings `P̃_μν P̃_μν` (`ofx_bocorr.rs:246-282, 441-453`). Replace
   per channel by (15.19) (ring, BOCORR) or (15.21) (same-pair, OFX); not both by one rule.
7. OFX transposed read `x[(v,u)]` (`kfock.rs:95-133`). Keep the plain transpose (C-linear,
   lemma 15.4) and close with `Tr_spin`: (15.21)-(15.22). Replacing it by `x[(v,u)]†` would
   change the pairing to the ring and is not the covariant image of the f64 code.
8. Diagonal-only channels (`kfock.rs:215-220, 241-267`) read `x_uu` as a scalar. Replace by the
   2×2 diagonal block, (15.23); they acquire `m⃗_u·m⃗_v` terms with transverse components.
9. `pop_μ = Σ_ν P_μν S_μν` without `Re` (`scf.rs:1364-1370`). Replace by the symmetric dual
   `P̃_μμ = ½[(PS)_μμ + (SP)_μμ]` (15.24); for the charge `n_l = Tr_spin`, real automatically.
10. `m_z` only (`updown_to_total_magnet_values`, `scf.rs:1755-1770`). Replace by `m⃗_l` (15.26),
    the transverse pair from `P̃^{βα}` and its conjugate.
11. Scalar `sign = ±1` in the spin AO map (`charge.rs:122-126`, `scf.rs:1493-1502`). Replace by
    `σ⃗^{στ}` (15.28); `±1` is `σ_z^{σσ}`.
12. UHF swap has no `P^{αβ}` slot (`cpscf_uhf.rs:104-119`, `potential.rs:1474-1491`). The
    off-diagonal Fock is `F^{αβ} = K^{NC}[P^{αβ}] + F_spin^{αβ}` (15.15, 15.29): no charge part,
    no `−K[P_tot]` cancellation term (that term lives on the diagonal blocks only).
13. `q` from `P_tot` (`potential.rs:1470-1473`, `scf.rs:1402-1419`). Replace by `q(n)`,
    `n = P^{αα} + P^{ββ}` (Hermitian, real diagonal after (15.24)).
14. k-SCF takes `Re` of `e^{−ik·T} P(k)` (`kscf.rs:358, 376-385`, `.re` at `:383`) and then
    `symmetrize()`s the supercell (`:400`). Valid for time-reversal-symmetric collinear states
    (`P(T)` real). Replace by the complex `P(T) = Σ_k w_k e^{−ik·T} P(k)` with `P(−T) = P(T)†`
    and a Hermitian supercell assembly; in the rotating frame of §15.6 `P̂^{στ}(T)` is complex
    even with time-reversal symmetry.
15. `bloch_matrix` Hermiticity relies on `M(−T) = M(T)ᵀ` (`periodic/complex.rs:31-32`). For
    complex blocks the condition is `M(−T) = M(T)†`. The softmin image kernel is a real pair
    scalar with `G_super[(i,j)] = G_super[(j,i)]` (`charge_kernels.rs:3134-3135`), so
    `G(−T) = G(T)ᵀ = G(T)†` holds unchanged; only density-derived blocks need the `†`.
16. Trace gradient versus Frobenius gradient on the antisymmetric sector. `K₁[D]` is the
    Frobenius gradient `∂E/∂P_μν` (`kernel.rs:84-115`); the Fock OPERATOR (the matrix that is
    projected as `CᴴFC` and satisfies `δE = Tr(F δP)`) is its transpose, `F = K₁ᵀ`. On real
    symmetric output the two coincide; on `δP = iA` (`A` real antisymmetric), (15.15) gives

        K^{NC}[iA] = −(i/4)[ Anti(stage[A]) + Anti(stage^⋆[A]) ] = 2 i K₁[A]ᵀ = −2 i K₁[A]   (K₁[A] antisymmetric),   (15.32)

    (UHF normalization; restricted: `i K₁[A]ᵀ`). **Must be checked in the solver**: if the
    anti-Hermitian sector projects `K₁[A]` where the operator `K₁[A]ᵀ` belongs, the exchange
    kernel of the magnetic CPSCF (design §8.2, `Φ + K₁[A]`) enters with the wrong sign. This is
    invisible in every real-symmetric gate. Listed again in §16 as OPEN 16.5(e).
17. `F^{charge}[n]` built by `add_shell_potential_to_ao` (`scf.rs:1446-1456`) is real and
    spin-scalar: unchanged, applied as `δ_στ F^{charge}[n]`. The only complex, spin-off-diagonal
    Fock pieces are (15.15) on `P^{αβ}` and (15.29).

Solver consequence (design §9.3): the `2n` complex generalized pencil `F C = (S⊗1₂) C ε` with
`F` Hermitian; `S⊗1₂` is real symmetric positive definite, so `generalized_hermitian_eigen`
applies unchanged and the metric of §2 becomes `⟨X,Y⟩_g` over spinor band pairs.

#### 15.6 Spin spirals in the rotating frame (generalized Bloch theorem)

`R(φ) := exp(−iφσ_z/2) = diag(e^{−iφ/2}, e^{+iφ/2})`, `R(φ)R(φ′) = R(φ+φ′)`, `R(2πn) = (−1)^n 1₂`.
Crystal indices `(Lμ)`; 2×2 spin blocks at each AO pair. A **spin-spiral state** with wavevector
`q_s` is a crystal density matrix invariant under (translate by `L`) ∘ (rotate about z by `q_s·L`):

    P_{(Lμ),(L+Tν)} = R(q_s·L) P(T) R(q_s·L)†,   P(T) := P_{(0μ),(Tν)}   (lab-frame home row).    (15.33)

The lab-frame `P` is not lattice-periodic (`q_s ≠ 0`). Rotating frame: the cell-diagonal unitary
`𝒰 := ⊕_L R(q_s·L) ⊗ 1_AO` and `P̂ := 𝒰† P 𝒰`, i.e. `P̂_{(Lμ),(L′ν)} = R(q_s·L)† P_{(Lμ),(L′ν)} R(q_s·L′)`:

    P̂_{(Lμ),(L+Tν)} = R(q_s·L)† R(q_s·L) P(T) R(q_s·L)† R(q_s·L + q_s·T) = P(T) R(q_s·T) =: P̂(T),   (15.34)

independent of `L`: **P̂ is lattice-periodic** (this is the content of the generalized Bloch
theorem), and `P(T) = P̂(T) R(q_s·T)†`. Blockwise (`R_αα(φ) = e^{−iφ/2}`, `R_ββ = e^{+iφ/2}`):

    P^{αα}(T) = e^{+iq_s·T/2} P̂^{αα}(T),   P^{ββ}(T) = e^{−iq_s·T/2} P̂^{ββ}(T),
    P^{αβ}(T) = e^{−iq_s·T/2} P̂^{αβ}(T),   P^{βα}(T) = e^{+iq_s·T/2} P̂^{βα}(T).                     (15.35)

**Spin-free operators in the rotating frame.** For `A = A_AO ⊗ 1₂` (H0, S, ACP, every charge
Fock `F^{charge}[n] ⊗ 1₂`): `Â := 𝒰† A 𝒰` has blocks `Â_{(L),(L+T)} = A(T) R(q_s·L)†R(q_s·L+q_s·T) = A(T) ⊗ R(q_s·T)`,
periodic but spin-dependent through the pair phase. Bloch fold (CONV-BLOCH, `M(k) = Σ_T M(T)e^{+ik·T}`):

    Â^{αα}(k) = Σ_T e^{ik·T} e^{−iq_s·T/2} A(T) = A(k − q_s/2),   Â^{ββ}(k) = A(k + q_s/2),   Â^{αβ} = 0.   (15.36)

In particular the overlap of the pencil is `Ŝ(k) = diag( S(k − q_s/2), S(k + q_s/2) )`: still
spin-diagonal, density-independent, real-symmetric-positive per block, so `S ⊗ 1₂` keeps its
role as the metric (design §9.3 "diagonal blocks folded at `k ∓ q_s/2`"), with the two spin
components living at shifted wavevectors. `q_s = 0` restores `S(k) ⊗ 1₂` exactly.

**Spin term.** From (15.33) and `Tr(σ_i R A R†) = Σ_j R_z(φ)_ij Tr(σ_j A)`:
`m⃗_l(L) = R_z(q_s·L) m⃗_l(0)` (3-vector rotation about z), so with `W` same-atom (same cell)
`E_spin = N_cell·½Σ W_{ll′} m⃗_l(0)·m⃗_{l′}(0)` from the home cell alone. The lab Fock (15.28) has
`V⃗_l(L)·σ⃗ = R(q_s·L)(V⃗_l(0)·σ⃗)R(q_s·L)†`; in the rotating frame, `R(T) := R(q_s·T)`,

    F̂_spin,(0μ),(Tν) = ½[ (V⃗_{l(μ)}·σ⃗) R(T) + R(T) (V⃗_{l(ν)}·σ⃗) ] S(T)_{μν},
    F̂^{αα}(T) = ½ e^{−iq_s·T/2} (V_{z,μ} + V_{z,ν}) S(T),        → [½(V_z+V_z′)S](k − q_s/2),
    F̂^{αβ}(T) = ½ ( V⁻_{μ} e^{+iq_s·T/2} + e^{−iq_s·T/2} V⁻_{ν} ) S(T),  → ½V⁻_μ S(k+q_s/2) + ½ S(k−q_s/2) V⁻_ν,   (15.37)

`V^± = V_x ± iV_y` of the home cell. The spin-flip block is periodic but its two AOs carry
Opposite half-phases (the rotating-frame analogue of CONV-COLPHASE): it couples the α
component at `k − q_s/2` to the β component at `k + q_s/2` and is not a single k-shift.

**Exchange chain.** Under a cell-diagonal spin unitary `𝒱 = ⊕_L R_L ⊗ 1_AO` acting on both
`P → 𝒱P𝒱†` and `S → 𝒱S𝒱†` (the stage's `S` factors are the crystal overlap), every ring of
§15.3 is invariant, `Tr_spin(R_b X_bc R_c† R_c X_cb R_b†) = Tr_spin(X_bc X_cb)`, and every
same-pair term is onsite (same atom ⇒ same cell, `R_u = R_v`), hence also invariant; the
Hadamard kernels `G, κ, λ, ri` are AO-pair scalars and commute with `𝒱`. Therefore

    E_x^{NC}[ P ; S⊗1₂ ] = E_x^{NC}[ P̂ ; Ŝ ],   Ŝ_{(0),(T)} = S(T) ⊗ R(q_s·T),                    (15.38)

the same functional (15.13) evaluated on the periodic `P̂(T)` with the phased overlap
`Ŝ(T)` in all four S-slots; `K^{NC}` likewise. Note `Ŝ(T)` is spin-dependent, so (15.3)'s
"`1_spin ⊗ stage_AO`" no longer holds literally in the rotating frame: the stage is applied
with 2×2-valued `S` blocks (the AO matrix products become spinor products), and the
Hadamards remain spin-scalar. Populations: `n(T) = Tr_spin(P̂(T) R(T)†)` (lab charge, periodic),
`pop_l = Σ_{μ∈l}Σ_{Tν} Re[ e^{+iq_s·T/2} P̂^{αα}(T) + e^{−iq_s·T/2} P̂^{ββ}(T) ]_{μν} S(T)_{μν}`.

**Rotating-frame pencil.** `F̂(k) = Σ_T e^{ik·T} F̂(T)`, all blocks complex, `F̂(−T) = F̂(T)†`:

    [ F̂^{αα}(k)  F̂^{αβ}(k) ] [C_α]   [ S(k−q_s/2)     0      ] [C_α]
    [ F̂^{βα}(k)  F̂^{ββ}(k) ] [C_β] = [    0       S(k+q_s/2) ] [C_β] ε(k),
    P̂(k) = Σ_n f_n C_n(k) C_n(k)†,   P̂(T) = Σ_k w_k e^{−ik·T} P̂(k)   (complex; no `Re`, cf. §15.5 item 14).   (15.39)

**Blocker (accurate).** (15.38)-(15.39) require the primitive-cell spinor Fock build on complex
`P̂^{στ}(T)` with the phased `Ŝ(T)`; the current k-SCF builds the exchange on the real BvK
supercell `P(T) = Σ_k w_k Re[e^{−ik·T}P(k)]` (`kscf.rs:358, 376-385`) and `symmetrize()`s it
(`:400`). Hence the rotating-frame spin spiral is gated on design §12 (the primitive-cell Fock). The commensurate lab-frame spin spiral (lab-frame commensurate spiral,
`q_s·L_BvK ∈ 2πZ` for every BvK vector): (15.33) is then a legitimate density on the BvK torus,
no `R` phases are needed, and the supercell exchange needs only the 2×2 extension
(15.13)-(15.15) on complex Hermitian blocks (`Re` removed, `symmetrize → Herm`).

**Outputs** (per cell, `M` = magnitude of the moment per cell in electrons):

    E(q_s);   J(q_s) := −(4/M²)[E(q_s) − E(0)];   ω_frozen(q_s) := (4/M)[E(q_s) − E(0)].          (15.40)

Caveat: (15.40) is a definition. `ω = (2/S)[E(q)−E(0)]` with `S = M/2` is the classical
Heisenberg frozen-magnon relation for one moment per cell; g-xTB's spin energy is the
mean-field quadratic form (15.27) plus a density-matrix exchange, not a Heisenberg model, so
`J(q_s)` is an effective coupling `[experimental]` (design §9.3), and (15.40) presumes one
magnetic site per cell (several sites need the site-resolved `J_ij(q)` from §15.7's `χ⁺⁻`).

**Gates.** (i) `q_s = 0`: `R = 1`, `P̂ = P`; with `P^{αβ} = 0` bit-identical to collinear UHF
(§15.2, shared f64 path). (ii) `E(q_s + G) = E(q_s)`: `R((q_s+G)·T) = (−1)^{G·T/2π} R(q_s·T)`,
a real cell-diagonal sign gauge `𝒱 = ⊕_L (−1)^{G·L/2π}` under which (15.38) is invariant;
the Bloch fold shifts by `G/2`, so the k-mesh must be shifted with it (or be even) and the
comparison is on `E`, never on `P̂(T)` blocks (≤1e-10 Eh/cell). (iii) global rotation
`U ∈ SU(2)`: rotates the spiral axis, `E` invariant (every term of §15.2-15.4 is), ≤1e-10.
(iv) the commensurate lab-frame spin spiral vs the rotating-frame spin spiral at a commensurate `q_s` ≤1e-8 (same functional, two frames).

#### 15.7 Magnon DFPT: the transverse susceptibility χ⁺⁻(q)

**Perturbation.** A shell-resolved transverse field pattern with amplitudes `h_l` and
wavevector `q`, coupling to `m⁻ = m_x − i m_y = 2pop(P̃^{αβ})` (15.26):

    E_pert = −½ Σ_{L,l} h_l e^{iq·L} m⁻_l(L)   (the `+q` pattern; its `−q` partner is the adjoint, §5 rule).   (15.41)

Since `m⁻_l(L) = Σ_{μ∈l} Σ_{L′ν} [P^{αβ}_{(Lμ),(L′ν)} S_{(L′ν),(Lμ)} + S_{(Lμ),(L′ν)} P^{αβ}_{(L′ν),(Lμ)}]` (15.24),
the Fock block conjugate to `P^{αβ}` is `F^{βα} = ∂E/∂P^{αβ}` (convention of §15.2), and
the same relabelling as in (15.28) gives the home-row block (CONV-ROWMOD, CONV-COLPHASE):

    h^{βα}_{(Lμ),(L+Tν)} = −e^{iq·L} · ½ ( h_{l(μ)} + e^{+iq·T} h_{l(ν)} ) S(T)_{μν},   h^{αα} = h^{ββ} = h^{αβ}_{+q} = 0.   (15.42)

No overlap response (`S^{(a)} = 0`), `OperatorParity` non-Hermitian as a single block (the
Hermitian object is `h^{βα}_q ⊕ (h^{βα}_q)†` at `−q`), `PerturbationSpin::SpinFlip`.

**Amplitudes and metric.** Unknowns `U_{mn}` with `m` a β-band at `k+q`, `n` an α-band at `k`,
over every pair with

    g_{mn} := f^α_n(k) − f^β_m(k+q) ≠ 0   (CONV-METRIC applied to the spin-flip pair).                (15.43)

For a ferromagnet (`N_α > N_β`) both blocks are present: `(m ∈ β-virtual, n ∈ α-occupied)`
with `g = +f`, and `(m ∈ β-occupied, n ∈ α-virtual)` with `g = −f`; occupied–occupied pairs
with `f^α_n = f^β_m` and virtual–virtual pairs carry `g = 0` and are excluded. Unlike §2 at
`q = 0`, the two blocks are independent unknowns even at `q = 0`: the `−q` partner of
`δP^{βα}_q` is `(δP^{βα}_q)† = δP^{αβ}_{−q}`, a different spin block, so no `−conj` folding.
First-order density (only one spin block is nonzero):

    δP^{βα}_q(k) = Σ_{mn} C_β,m(k+q) g_{mn} U_{mn} C_α,n(k)†,   δP^{αα} = δP^{ββ} = 0,   δP^{αβ}_{−q} = (δP^{βα}_q)†.   (15.44)

Hence `δn = δP^{αα} + δP^{ββ} ≡ 0` as a matrix (not just its trace) and `δm_z ≡ 0`: every
`SymmetricDualPopulation` / `SpinPopulation(m_z)` kernel is silent (registry-derivable, the design notes
§2.1 the registry-derived kernel classes: those terms see `P` only through `n` and `m_z`), including the exchange charge
leg `λ(q)` (§15.3(f)) and VSH. Only two kernels act:

    spin (15.29, modulated):  δm⁺_l = Σ_{μ∈l} Σ_{Tν} [ b(T)_{μν} + e^{+iq·T} b(−T)_{νμ} ] S(T)_{μν},   b(T) := δP^{βα}_q(T),
                               δV⁺_l = Σ_{l′} W_{ll′} δm⁺_{l′},
                               δF^{βα}_spin(T)_{μν} = ½ ( δV⁺_{l(μ)} + e^{+iq·T} δV⁺_{l(ν)} ) S(T)_{μν};     (15.45)
    exchange (15.15):          δF^{βα}_x = K^{NC}[ δP^{βα}_q ],  with the `X†` terms read as `X† = δP^{αβ}_{−q}`,

both pieces of `K^{NC}` carrying total wavevector `+q` (`stage[δP^{βα}_q]` at `+q`,
`(stage[δP^{αβ}_{−q}])†` at `−(−q) = +q`); real-space Hadamards on `b(T)`, Bloch-space S-products.
The transverse `W` is the same `W` as the collinear spin term (rotational invariance of (15.27));
the `2` of `m⁺ = 2pop` and the `½` of (15.41)-(15.42) cancel as shown in (15.45).

**Equation** (per pair, both blocks, no sign flips; §2):

    (ε^β_m(k+q) − ε^α_n(k)) U_{mn} + [ C_β(k+q)† ( δF^{βα}_x + δF^{βα}_spin )_q(k) C_α(k) ]_{mn} = −[ C_β(k+q)† h^{βα}_q(k) C_α(k) ]_{mn},   (15.46)

`⟨X,Y⟩_g = Σ_k w_k Σ_{mn} g_{mn} Re(conj(X_mn) Y_mn)`, `⟨X, K̃Y⟩_g = Tr[δP(X)† K[δP(Y)]]` with
`δP` the βα block, symmetric because `K` is the real Hessian of (15.13)+(15.27) (R-linear,
`K[iX] = iK[X]`, §15.2). Positivity of `D` on both blocks as in §2 (`g Δε > 0`).

**Observable.** `δm⁺_l(q) = Σ_{l′} χ⁺⁻_{ll′}(q) h_{l′}` defines `χ⁺⁻(q)` (per cell);
`χ⁺⁻_{ll′}(q) = −∂²E/∂h̄_l∂h_{l′}` assembled as in §5 with the `−q` partner as the adjoint
pattern, `⟨R^{h_l}, U^{h_{l′}}⟩_g` through `SignedOccupationMetric::bilinear` (no `Re`), and
asserted Hermitian in `(l, l′)`, never symmetrized.

**Goldstone identity (gate).** Collinear ground state `P = diag(P_α, P_β)`, real MOs, SU(2)
invariant functional. Rotation about x: `P(θ) = e^{−iθσ_x/2} P e^{+iθσ_x/2}`,
`dP/dθ = −(i/2)[σ_x, P]`, `[σ_x, P] = [[0, P_β − P_α],[P_α − P_β, 0]]`, so the rotation
direction has `δP^{βα} ∝ P_α − P_β` (complex phase = rotation axis in the xy plane). In the
amplitude layout, using `C_β C_β† = S⁻¹ = C_α C_α†` and `𝔬 := C_β(k)† S(k) C_α(k)`:

    P_α − P_β = C_β [ C_β† S (P_α − P_β) S C_α ] C_α†,   [C_β† S (P_α − P_β) S C_α]_{mn} = (f^α_n − f^β_m) 𝔬_{mn} = g_{mn} 𝔬_{mn},
    ⇒  U_rot := 𝔬 |_{g ≠ 0},   δP^{βα}(U_rot) = P_α − P_β   (q = 0).                                       (15.47)

Because `F[P(θ)] = e^{−iθσ_x/2} F[P] e^{+iθσ_x/2}` for every θ (covariance of (15.14), (15.28) and
`δ_στ F^{charge}[n]`), the kernel on the rotation direction equals the rotated ground-state Fock:

    K[δP(U_rot)]^{βα} = (F_α − F_β)   (charge part drops: `[σ_x, F^{charge} ⊗ 1₂] = 0`),
    K̃[U_rot]_{mn} = [C_β† F_α C_α]_{mn} − [C_β† F_β C_α]_{mn} = ε^α_n 𝔬_{mn} − ε^β_m 𝔬_{mn} = −D_{mn} U_rot,mn,
    ⇒  (D + K̃)[U_rot] = 0                                                                            (15.48)

(`F_α C_α = S C_α ε_α`, `C_β† F_β = ε_β C_β† S`). (15.48) holds only if (a) the transverse spin
kernel uses the same `W` as the collinear term, (b) the exchange kernel is the covariant
(15.15) including its `(stage[X†])†` terms with `X† = P_α − P_β`, (c) no Frobenius pairing and
no dropped `Re`; each violation shows up as `‖(D+K̃)U_rot‖ ≠ 0` (gate ≤1e-8, design §9.3 (iv)).
At zero wavevector the rotation is a null vector of the symmetric Hessian
$B = G(D + \widetilde K)$, where $G$ multiplies each amplitude by its
occupation difference. For a stable reference, solve on the Euclidean
complement of the null vector $u$ using conjugate gradients. If $u^TGu$
is resolved, the signed-occupation gauge fixes the integrated transverse
spin. For compensated local moments $u^TGu = 0$, so this condition leaves
the orientation of the local moments free. Use $Q = I - uu^T/(u^Tu)$ both
on the signed forcing and to fix the solution gauge, and solve
$QBQx = QGb$. The corresponding regular static susceptibility excludes
the pole along the free rotation. An unpolarized reference has no rotation
to remove. The compensated and ferromagnetic modes in itinerant systems
are discussed by [Odashima et al.](https://doi.org/10.1103/PhysRevB.87.174420).

**Molecular transverse magnetic response.**
The spin-flip operator (15.46) uses the collinear molecular reference and
both occupation-difference signs. Its transverse spin and exchange kernels
come from the SU(2)-covariant routines of §15.2–15.4,
and its `LinearKernel` properties are measured rather than assumed: R-linearity
`K[iX] = iK[X]` (0.0 exactly), self-adjointness `⟨X,(D+K̃)Y⟩_g = ⟨(D+K̃)X,Y⟩_g` on random
masked amplitudes, and positivity of the Rayleigh quotient on the Goldstone complement (the
numbers are in `spin::mod`'s table). The generic `response::solver` route
(`PerturbationSpin::SpinFlip` is declared) was not adopted for the solve: at `q = 0` the
operator is singular along `U_rot` and the generic solver's `IndefiniteStrategy::Refuse` would
correctly refuse the zero curvature; deflation is the physics, so it lives in the magnon
module. The shell-resolved magnon step — (a) Goldstone `‖(D+K̃)U_rot‖ = 3.5e-13` on the water cation (legs 3.3e-1 each);
(b) rotational invariance on a singlet, `χ⁺⁻_{ll′} = −χ_spin,ll′` between two independent codes
(the spinor kernels on a transverse density vs the UCPHF triplet kernel on `±ΔP`; the sign is
the field convention `E = −h·m_x` here vs `E = +h·m_z` in `spin::collinear`), and on the
Radical the finite-transverse-field NON-COLLINEAR SCF oracle: a uniform longitudinal Zeeman
gap `h_z` (`−(h_z/2)S` on α, `+(h_z/2)S` on β — proportional to the metric within each
channel, so the collinear density is untouched and `D → D + h_z` exactly) lifts the Goldstone
mode, the analytic `χ⁺⁻(h_z)` is then compared, undeflated, with the central difference of
`m⁺` from spinor SCFs at `±h_t` (`run_noncollinear_scf_with_field`, the one seam added to
§15.5's SCF) under Richardson arbitration; (c) Hermiticity asserted; (d) the uniform-field
sum rule `Σ_{l′}χ⁺⁻_{ll′} = 0`, exact because the uniform field's right-hand side is `−U_rot`
(15.47), measured. The commensurate-q magnon step (commensurate `q` on the BvK torus) is not landed: a periodic reference
is a typed commensurate lab-frame spin spiral refusal on every surface, and the rotating frame at arbitrary `q_s` stays
blocked on design §12 (the primitive-cell Fock). The surfaces: `--magnon`, `gxtb_native.magnon`, `GxTB.get_magnon`, the
registry row `magnon`.

**Spin stiffness.** Near `q = 0`, `ω(q) ≈ D_s q²` and the static transverse response of the
uniform moment behaves as `χ⁺⁻_tot(q) ≈ M/ω(q)` (the `2⟨S_z⟩/ω_q` of the Heisenberg RPA with
`M = 2⟨S_z⟩`; the factor depends on the `(h⁺, h⁻)` pairing of (15.41), fixed by that
definition). Gate: `ω_DFPT(q) := M/χ⁺⁻_tot(q)` vs `ω_frozen(q)` of (15.40) at ≥ 2 commensurate
`q` (the commensurate lab-frame spin spiral), ≤ 2 % (adiabatic/frozen-magnon agreement is only approximate beyond leading order).

#### 15.8 GIAO exchange: which overlap slots carry the London phase (serves §8.1-8.2, §14)

**Definition.** `E_x[P; S(B)]` is the stage (15.9) with every `S` factor replaced by the
London-phased overlap `S(B)` (§14; Hermitian, `S(B)† = S(B)`), in the reality-respecting form
(15.13) (`ᵀ → †`), while `G`, `κ`, `λ`, `ri` stay unphased (pair scalars of distances and
descriptors, §14 rule; the softmin weights of `G` are distance-only). Expansion (CONV-DERIV):

    S(B) = S + B_α S^{(α)} + ½ B_αB_β S^{(αβ)} + O(B³),   S^{(α)} = i Σ^{(α)}  (Σ^{(α)} real antisymmetric),
    S^{(αβ)} real symmetric (second moments, §14).                                                 (15.49)

Four slots, labelled as in §15.2: S₁ (`T1 = S₁P`), S₂ (`K1 = ½T1·S₂`), S₃ (`½S₃·P3`), S₄
(`(P2 + ½S₃P3)·S₄`). Per-slot Frobenius adjoints as coded (`kfock.rs:728-736, 888-890`;
`Σ̄ = −(1/16)(P + Pᵀ)`, `:714-724`; `T̄1, K̄1` the back-propagated pass adjoints, `T̄1` including
`½K̄1·Sᵀ` from `K1 = ½T1·S`, `:888`):

    S̄₄ = tᵀ·Σ̄  (t = P2 + ½S·P3),   S̄₃ = ½(Σ̄·Sᵀ)·P3ᵀ,   S̄₂ = ½T1ᵀ·K̄1,   S̄₁ = T̄1·Pᵀ,   S̄ := Σ_s S̄_s,     (15.50)

consumed only as `⟨S̄, dS/dλ⟩_F` (`mfx.rs:275` for the split path; unified likewise).

**First order at fixed real P vanishes, two ways.** (i) Reality: (15.13) is `Re E_hol(S)` with
`E_hol(S) := −¼ Tr(P 𝒴[S])` holomorphic in the entries of the slot matrices; along
`δS = iΣ^{(α)}` (C-linear slots) `δE_hol = i·(real)` for real `P`, so `δE = Re(i·real) = 0`
for any real `P`. (ii) The f64 route, `P = Pᵀ`: every Hadamard pass satisfies `h(Xᵀ) = h(X)ᵀ`
(`G, κ, λ` symmetric; the transposed read `½λ_uv x_vu` maps to itself; the mixed branch
`r[(fac+2)x_vu − 2x_uv]` likewise), hence `stage[P; Sᵀ] = [Kbase + S·h′(PS) + ½S·P3·S]ᵀ` and
`tr(P·stage[P;Sᵀ]) = tr(P·stage[P;S])` (the middle terms agree by
`⟨(SP)ᵀ, h′(SP)⟩_F = ⟨SP, h′(SP)ᵀ⟩_F`), i.e. `E_x(P;Sᵀ) = E_x(P;S)`; so the gradient at symmetric
`S` is symmetric, `S̄ = S̄ᵀ`, and

    E_x^{(α)}|_P = Σ_s ⟨S̄_s, S^{(α)}⟩_F = i ⟨S̄, Σ^{(α)}⟩_F = 0   (symmetric vs antisymmetric).            (15.51)

Individual slots need not vanish; only the sum does. No first-order exchange energy,
consistent with `χ` being second order and with `E^{(B)} = 0` for a real ground state.

**First-order exchange Fock (the kernel of the imaginary CPSCF).** At fixed real symmetric
`P`, differentiate the trace-form Fock (15.14) with the phased slots:

    F_x^{(α)} = i Φ_x^{(α)},   Φ_x^{(α)} = −⅛ Anti( ∂_S stage[P][Σ^{(α)}] + ∂_S stage^⋆[P][Σ^{(α)}] )   (restricted normalization),   (15.52)

`∂_S stage[P][Σ]` = the stage with one slot at a time replaced by `Σ` (four terms), and
`Herm(iY) = i·Anti(Y)` for real `Y`. The production shortcut of §14 ("one `S` replaced by
`Σ^{(B)}` in the production Fock") is `−⅛ Anti(∂_S stage[Σ] + (∂_S stage[Σ])ᵀ) = −¼ Anti(∂_S stage[Σ])`;
it equals (15.52) because (15.11a) holds for every `S` and therefore for its derivative. This
settles the former open point 15.8(a). It is a statement about the closing symmetrization
alone. The transposed read inside the stage stays a plain transpose (§15.5 item 7): conjugating
it changes the sign of the on-site exchange of the imaginary part, 14.6 % of `K_x[iA]` on
water, and no gate on a real density, on Hermiticity or on the gauge origin sees that. The
permutation symmetry of the integrals of real functions does,
`(mk|ln) = S(mn;kl) + S(ml;kn) − S(mk;ln)` with `S(mn;kl) = ½[(mk|ln) + (ml|kn)]` the image of a
symmetric density (`magnetic/scf_complex/exchange_tests.rs`).

**Second order at fixed P.** With `𝓗_S` the real Hessian of `E_hol` in the slot matrices on
real `S` (`E_hol` real there) and `δS = iΣ`:

    E_x^{(αβ)}|_P = ⟨S̄, S^{(αβ)}⟩_F  −  𝓗_S( Σ^{(α)}, Σ^{(β)} ),                                          (15.53)

the first term real (second moments through the same adjoint (15.50)), the second the
bilinear `S^{(α)} ⊗ S^{(β)}` piece through the stage with the sign from `i·i = −1` (Re of
`½E_hol″(iΣ,iΣ)`); `𝓗_S` pairs the four slots pairwise (16 slot pairs, `S₃S₄` and `S₁S₂` products
included). The response part `Tr(F_x^{(α)} P^{(β)}) = Tr(iΦ^{(α)} iA^{(β)}) = −Tr(Φ^{(α)}A^{(β)})` and
the CPSCF kernel `K_x[iA]` (§15.5 item 16, operator `i K₁[A]ᵀ`) complete `χ` (§16.3).

**λ(q) channel.** `q_l(B) = q_ref − pop_l(B)`; the one-sided code sum gives
`Σ_ν P_μν S(B)_μν = pop_μ − i (PΣ)_μμ` with `(PΣ)_μμ = −(ΣP)_μμ ≠ 0` in general, so the
first-order population is real only for the symmetric dual `½[(PS)_μμ + (SP)_μμ]` (§15.5 item 9),
for which `Σ_{μ∈l} ½[(PΣ)_μμ + (ΣP)_μμ] = 0`:

    q^{(α)} = 0,   q^{(αβ)}_l = −Σ_{μ∈l} (P S^{(αβ)})_μμ  −  (response part from A^{(α)}, A^{(β)} through `Tr(A Σ) ≠ 0` terms),   (15.54)

so `λ(q)` has no first-order response (silent kernel in the imaginary sector, design §8.1) and
enters `E^{(αβ)}_frozen` through `pop^{(αβ)}` (the Mulliken analogue of diamagnetism, §14).
The second-order `q^{(αβ)}` also receives `Σ_{μ∈l} ½[(A^{(α)}Σ^{(β)})_μμ + (Σ^{(β)}A^{(α)})_μμ]`-type real
terms from the imaginary response density; these are `E_λP`-type cross terms in §1's
language, not kernel terms.

---

### 16. PBC magnetic susceptibility: Gonze–Zwanziger with density-matrix exchange (GZ-X) (serves §8.6, design §8.4-8.6)

Status: drafted, pending formula review. Reference: X. Gonze and J. W. Zwanziger,
Phys. Rev. B 84, 064445 (2011) ("GZ"); every result used is re-derived below in AO notation
(CONV-BLOCH, CONV-POS, CONV-METRIC, CONV-DERIV). Atomic units, `c` the speed of light,
`A = ½ B × r` (symmetric gauge), London AOs and `T^mag` as in §14.

#### 16.1 Why there is no Bloch Hamiltonian with a uniform B, and the covariant representation

**Magnetic translations.** Under `r → r + L`, `A(r + L) = A(r) + ½B × L = A(r) + ∇[½(B×L)·r]`:
a lattice translation is a gauge transformation, so `H(B)` commutes with the magnetic
translations `T̃_L = e^{−(i/2c)(B×L)·r} T_L`, and `T̃_L T̃_{L′} = e^{(i/2c)B·(L×L′)} T̃_{L′} T̃_L`. Two
magnetic translations commute only if the flux through the cell they span is a multiple of
the flux quantum, so no simultaneous Bloch diagonalization exists at generic B; at rational
flux `p/q` a `q`-fold magnetic supercell restores it (§16.4). In the AO basis this reads as
follows. London AO `χ_I(B) = e^{−(i/2c)(B×R_I)·r} χ_I` with `I = (Lμ)`, `R_I = R_μ + L` (§14, the bra
is conjugated in a pair). For any pair matrix `M(B)` built from London AOs of a
translation-invariant operator (`S(B)`, `T^mag(B)`, `H0(B) = f ∘ S̃(B)`, and the SCF `P(B)`
solved from them), substituting `r = r′ + L₀` in the pair integral gives

    M_{(I+L₀),(J+L₀)}(B) = e^{(i/2c) B·(R_{IJ} × L₀)} M_{IJ}(B),   R_{IJ} := R_I − R_J,               (16.1)

i.e. translation invariance up to the `L₀`-dependent diagonal gauge
`e^{iφ_I} M_{IJ} e^{−iφ_J}`, `φ_I = (1/2c)B·(R_I×L₀)` (the N1 gauge of §14 with `d = L₀`). `M` is not
block-Toeplitz, hence not Bloch-foldable. GZ's decomposition (their gauge-covariant
operator identity, arXiv 1108.1732 numbering Eq. (1); phase sign there refers to `(r₁, r₂)`
kernels, here to AO centers) in AO form:

    M_{IJ}(B) = e^{(i/2c) B·(R_I × R_J)} M̄_{IJ}(B),   M̄_{(I+L₀),(J+L₀)} = M̄_{IJ}   (lattice-periodic).      (16.2)

Check: `(R_I+L₀)×(R_J+L₀) = R_I×R_J + (R_I − R_J)×L₀` reproduces (16.1). `M̄` is Bloch-foldable:
`M̄(k) = Σ_T e^{ik·T} M̄_{(0μ),(Tν)}`. `M̄` depends on the London gauge centers `R_I` (AO centers),
which is exact for London phases (they are defined with the AO centers).

**Star product.** Products of covariant matrices are covariant, with periodic part

    (M̄ ⋆ N̄)_{IJ} = Σ_K e^{(i/2c) B·((R_I − R_K) × (R_K − R_J))} M̄_{IK} N̄_{KJ}                              (16.3)

(from `R_I×R_K + R_K×R_J − R_I×R_J = (R_I−R_K)×(R_K−R_J)`). First order in `B`, with the Peierls
position commutator `[R_β, M̄]_{IJ} := (R_I − R_J)_β M̄_{IJ}`:

    (M̄ ⋆ N̄) = M̄N̄ + (i/2c) ε_{αβγ} B_α [R_β, M̄][R_γ, N̄] + O(B²).                                     (16.4)

Bloch fold of the commutator (CONV-BLOCH, `Σ_T T e^{ik·T}M(T) = −i∂_k M(k)`, `τ` the AO sites):

    𝒟_β M̄(k) := Σ_T e^{ik·T} (τ_μ − τ_ν − T)_β M̄(T)_{μν} = (τ_μ − τ_ν)_β M̄(k)_{μν} + i ∂_{k_β} M̄(k)_{μν},   (16.5)
    (M̄ ⋆ N̄)^{(α)}(k) = (i/2c) ε_{αβγ} (𝒟_β M̄)(k) (𝒟_γ N̄)(k).                                      (16.6)

(16.5) is the covariant derivative `i(∂_k − i[τ, ·])` of GZ (their `∂_k` on lattice-periodic
kernels; the intracell connection `τ_μ − τ_ν` is the AO-basis remnant). The trace is plain:
`Tr(MN) = Σ_{IJ} M_{IJ}N_{JI} = Tr(M̄N̄)` since `e^{(i/2c)B·(R_I×R_J + R_J×R_I)} = 1`. Hence
`E[P(B); B] = E[P̄; ⋆, B]`: a functional of periodic objects with star products inside, which
is the GZ program (the gauge factor "factors out of the response").

**Periodic parts of the model blocks (first order).** From §14 and (16.2):

    S̄^{(α)}_{IJ} = e^{−(i/2c)B·(R_I×R_J)}-part of S^{(α)} = (i/2c) ε_{αβγ} (R_I − R_J)_β ⟨I| (r − R_J)_γ |J⟩,
    home row I=(0μ), J=(Tν):  S̄^{(α)}(T) = (i/2c) ε_{αβγ} (τ_μ − τ_ν − T)_β [ X_γ(T) − τ_{ν,γ} S(T) ]_{μν},     (16.7)

using `(R_I − R_J)×⟨r⟩ − (R_I×R_J)S = (R_I − R_J)×(⟨r⟩ − R_J S)` and the KET-cell position of
CONV-POS `X(T) = ⟨μ0|(r − T)|νT⟩`. So GZ's periodic part is CONV-POS with the ket center
subtracted, and the Bloch fold of (16.7) is `(i/2c)ε_{αβγ} 𝒟_β[X_γ − τ_{ν,γ}S](k)` with (16.5).
`H̄0^{(α)} = f ∘ S̃̄^{(α)}` (the same structure on the diatomic-frame scaled moment blocks, §14);
AES/ACP/H0-anisotropy blocks likewise. `T^mag` starts at first order, so its periodic part is

    T̄^{mag,(α)}(T) = (1/2c) ⟨μ0| L_{mid,α} |νT⟩,   R_mid = ½(τ_μ + τ_ν + T),
    T̄^{mag,(αβ)}(T) = T^{mag,(αβ)}(T) − (i/2c)[ (R_I×R_J)_α T^{mag,(β)} + (α↔β) ](T)   (Langevin block minus the gauge cross term).   (16.8)

`P̄` is the periodic part of the SCF density; `P̄^{(α)}` is what the Sternheimer solve returns.

**Position operator, and the projected-position risk.** Between Bloch sums the position
operator acts as `r → i∂_k + X̂` (Blount), with `X̂ ↔ X(k)` of §8 and the exact identity
`∂_k S(k) = i(X(k)† − X(k))` (CONV-POS). Second moments `rHr`-type of the PARAMETRIZED `H0` are
not integrals; the plan's `r̂ := S⁻¹X` (design §8.4, `SecondMoment::Projected`) replaces
`⟨μ|r H r|ν⟩` by `(X S⁻¹ H S⁻¹ X)`-type products. Declared theory risk: **open 16.5(a)**.

**Model Hamiltonian under B** (§14): `H(B) = H0(B) + T^mag(B) + F_SCC[P(B); S(B)]`, every block
covariant by construction, so (16.2)-(16.6) apply to all of them; the B-perturbation splits
into (i) the star-product (d/dk-coupled) part acting on the periodic `H̄0(k), S̄(k)` and the
SCF Fock, and (ii) the Γ-type part from `T̄^mag` (16.8) and the explicit `S̄^{(α)}`, `H̄0^{(α)}`
blocks (16.7), exactly design §8.6's "(d/dk-coupled part on `H0(k),S(k)`) ⊕ (Γ part `T^mag`)".

#### 16.2 Second-order energy and the Sternheimer equations with the exchange kernel

All matrices below are the periodic parts of (16.2) (bars dropped), Bloch-folded at each `k`;
products are star products (16.3), expanded with (16.6). `𝒯_α[A,B] := (i/2c) ε_{αβγ} (𝒟_βA)(𝒟_γB)`
(Leibniz: `𝒟(AB) = (𝒟A)B + A(𝒟B)`, so `(A⋆B⋆C)^{(α)} = 𝒯_α[A,B]C + 𝒯_α[AB,C]`). Spin-orbital
projector `𝒫 := P/f` (`f = 2` RHF), `F` the SCF Fock, `S` the overlap.

**Ground-state equations in star form** (GZ's density-operator formulation, nonorthogonal):

    F ⋆ 𝒫 ⋆ S = S ⋆ 𝒫 ⋆ F,     𝒫 ⋆ S ⋆ 𝒫 = 𝒫,     Tr(𝒫 ⋆ S) = Tr(𝒫 S) = N/f.                        (16.9)

They are invariant under `F → F − μS` for any `μ` (both sides of the first shift by `−μ S⋆𝒫⋆S`),
which is the AO form of GZ's chemical-potential freedom: every `𝒯` term below may be
evaluated with `F − μS`, `μ` anywhere in the gap, and the assembled `χ` must not depend on
`μ` (gate). First order in `B_α` (superscript `(α)` = `∂/∂B_α` at `B = 0`, CONV-DERIV):

    F^{(α)}𝒫S + F𝒫^{(α)}S + F𝒫S^{(α)} + 𝒯_α[F,𝒫]S + 𝒯_α[F𝒫,S] = S^{(α)}𝒫F + S𝒫^{(α)}F + S𝒫F^{(α)} + 𝒯_α[S,𝒫]F + 𝒯_α[S𝒫,F],   (16.10)
    𝒫^{(α)}S𝒫 + 𝒫S^{(α)}𝒫 + 𝒫S𝒫^{(α)} + 𝒯_α[𝒫,S]𝒫 + 𝒯_α[𝒫S,𝒫] = 𝒫^{(α)},                                  (16.11)
    F^{(α)} = F^{(α)}_expl + F^{(α)}_⋆ + K[P^{(α)}],                                                         (16.12)

with `F^{(α)}_expl` the explicit first-order blocks (16.7)-(16.8) (`H0^{(α)} = f∘S̃^{(α)}`,
`T^{mag,(α)}`, phased AES/ACP blocks, the exchange-slot term (15.52)), `F^{(α)}_⋆` the
star-product corrections inside the Fock build at fixed `P` (every `S·P`, `P·S`, `S·P·S`
product of the exchange stage (15.9) acquires a `𝒯_α` term; population-type descriptors do not:
`(P⋆S)_II = Σ_K e^{(i/2c)B·((R_I−R_K)×(R_K−R_I))} P_{IK}S_{KI} = (PS)_II` exactly, since
`(R_I−R_K)×(R_K−R_I) = 0`), and `K[P^{(α)}]` the response kernel.

**Which kernels act.** `P(B)` is Hermitian and covariant, so its periodic part is Hermitian
(`conj(P̄_{JI}) = P̄_{IJ}` follows from (16.2) and `R_J×R_I = −R_I×R_J`) and `P^{(α)}` is Hermitian;
for a time-reversal-symmetric ground state (real `P(T)`) it is purely imaginary:

    P^{(α)}(T) = i A(T),   A(T) real,   A(−T) = −A(T)ᵀ   (⇔ P^{(α)}(−T) = P^{(α)}(T)†, Hermitian).           (16.13)

For every real symmetric descriptor weight `W` (`W(−T) = W(T)ᵀ`; `S`, AES `D/Q`, ACP products)
`Tr(P^{(α)}W) = i Σ_T ⟨A(T), W(T)⟩_F` and the `T ↔ −T` pairs cancel (`⟨−A(T)ᵀ, W(T)ᵀ⟩ = −⟨A(T),W(T)⟩`,
`T = 0`: antisymmetric vs symmetric), so every `SymmetricDualPopulation` / `SpinPopulation`
descriptor has zero first order: charge (γ2), AES, D4, VSH, `λ(q)` (§15.8) and spin kernels
are silent exactly (design §2.1, the assertable registry property; this is GZ's
"local-xc kernel does not respond" statement made exact for the model). Only the
`DensityBilinear` exchange survives:

    K[P^{(α)}](k) = K_x[P^{(α)}](k),   K_x[X] = −⅛( stage[X] + stage^⋆[X] + (stage[X†])† + (stage^⋆[X†])† )·(f/2)   (15.15)/(15.32),   (16.14)

evaluated as the blockwise chain of §15.3: Bloch-space products `X_k = S(k)P^{(α)}(k)`,
`Z_k = ½S(k)P^{(α)}(k)S(k)`, real-space Hadamards on `X(T) = Σ_k w_k e^{−ik·T} X_k` (the softmin
`G(T)_{μν}` per home-row pair, `κ`, `λ`, `ri`, `symv` on the complex diagonal blocks), then fold
and close with `·S(k)`. On (16.13) the four terms of (16.14) collapse to the imaginary
antisymmetric operator `i·K₁[A]ᵀ`-type of §15.5 item 16 (operator = transpose of the
Frobenius gradient; the sign must be verified in the solver, open 16.5(e)).

**Sternheimer (MO amplitudes, anti-Hermitian sector of §2, `q = 0`, k-stack).** Insert
`𝒫^{(α)}(k) = C(k)[U^{(α)}f + fU^{(α)†}]C(k)†/f`-type amplitudes with `C†FC = ε`, `C†SC = 1`;
(16.11) fixes the occupied block `U_oo = −½𝔰^{(α)}_oo − ½[C†(𝒯_α[𝒫,S]𝒫 + 𝒯_α[𝒫S,𝒫])C]_oo`-type
(metric plus covariant part); (16.10) projected on `(a,i)` gives

    (ε_a − ε_i) U^{(α)}_{ai} + [ C† K_x[P^{(α)}] C ]_{ai} = −R^{(α)}_{ai},
    R^{(α)} = C† ( F^{(α)}_expl + F^{(α)}_⋆ − ε_i S^{(α)} ) C |_{ai}  +  R^{(α)}_cov,
    R^{(α)}_cov = [ C† ( 𝒯_α[F,𝒫]S + 𝒯_α[F𝒫,S] − 𝒯_α[S,𝒫]F − 𝒯_α[S𝒫,F] ) C ]_{ai}  (+ the `U_oo` feed-through),   (16.15)

`U^{(α)} = iV`, `V` real, metric `⟨V,V′⟩ = 2Σf_i V_ai V′_ai` per k (§2), self-consistent through
`K_x` over the whole k-stack (one coupled solve per `α`, three in total). `R_cov` needs
`𝒟_βF(k)`, `𝒟_βS(k)`, `𝒟_β𝒫(k)`: `∂_kF(k) = Σ_T iT e^{ik·T}F(T)` and `∂_kS(k)` are explicit,
`∂_k𝒫(k)` comes from the d/dk Sternheimer of §6 (`∂_kC`; no kernel term, since `∂_k` of the
ground-state `P(k)` at fixed `P(T)` is not a density response), and the intracell `τ_μ − τ_ν`
terms of (16.5) are explicit. Gauge invariance: `𝒟_β𝒫` enters `R_cov` only through
`Q_k 𝒟_β𝒫 𝒫`-type combinations (occupied-virtual), the covariant analogue of GZ's
`∂̃_k = Q_k∂_k`; the `μ`-freedom of (16.9) is the corresponding "`−2μ`" statement.

**The model velocity (what replaces `p`).** In a first-principles Hamiltonian
`H^{(B)} = (1/2c)B·L`, `L = r×p`, and `p = i[H,r]`. Here `H0` has no `p`; the star expansion
(16.6) realizes `r → i∂_k + τ` exactly at the level of the London/Peierls phases, and the only
"velocity" that appears is

    v_β(k) := 𝒟_β F(k) = i ∂_{k_β} F(k) + [τ_β, F(k)]   (Peierls velocity, AO centers),              (16.16)

together with `𝒟_βS`. The `r` inside `T^mag` (16.8) and inside second moments is the full
position (CONV-POS `X`), so two different position representations coexist: the AO-center
`τ` of the London phases (exact for the phases) and `X` for operator moments. Their
consistency is the Peierls-vs-Full-X diagnostic N2 of design §8.1; `[H0, r̂]` with `r̂ = S⁻¹X` is
Not an integral of the model: **open 16.5(b)**.

**Mixed second-order object `U^{(k,k)}`.** GZ's second-order density contains
`∂_{k_β}∂_{k_γ}` of the ground-state projector; in our framework that is the §3.3
fixed-projector second-order solve with `a = k_β`, `b = k_γ` (both `BlochDk` perturbations at
the same `k`): `𝔉^{(a)} = C†∂_βF C`, `𝔰^{(a)} = C†∂_βS C` (nonzero, `S` depends on `k`),
`𝔉^{(ab)} = C†∂_β∂_γF C`, `𝔰^{(ab)} = C†∂_β∂_γS C`, `U^{(ab)}_oo = −½T^{(ab)}_oo` with the full
(3.1) including both `U^{aᴴ}𝔰^b` and `𝔰^bU^a`, no kernel term (`K[δP] ≡ 0` for d/dk,
same reason as first order), and `U^{(ab)}_vo = U^{(ba)}_vo` asserted. The intracell
`τ`-terms of `𝒟_β𝒟_γ` are explicit and need no solve. The B-response `U^{(α)}` of (16.15) and
the `U^{(k_β,k_γ)}` enter `χ` through (16.17)-(16.18) of §16.3.

#### 16.3 The χ formula

Definition per cell, `χ_αβ := −E^{(αβ)}` with `E^{(αβ)} = ∂²E/∂B_α∂B_β` (CONV-DERIV; design §8.2,
Hessian-type assembly `relaxed_total.rs:13`); volume susceptibility `χ_αβ/V_cell`. Apply §5
(Hellmann–Feynman in `α`, response in `β`) to the Lagrangian of §1 written with star products:

    χ_αβ = −[ E^{(αβ)}_frozen + ⟨R^{(α)}, U^{(β)}⟩_g + Tr(F^{(α)}_frozen P^{S,(β)}) − Tr(S^{(α)}_eff W^{S,(β)}) ],   (16.17)

with the objects of (16.15) (`F^{(α)}_frozen = F^{(α)}_expl + F^{(α)}_⋆`, `S^{(α)}_eff` = the explicit
`S^{(α)}` plus the covariant constraint terms `𝒯_α[𝒫,S]𝒫 + 𝒯_α[𝒫S,𝒫]` that feed `U_oo`),
`P^{S,(β)}`, `W^{S,(β)}` the closed-form metric parts of §2/§5, and

    E^{(αβ)}_frozen = E^{(αβ)}_Γ + E^{(αβ)}_⋆ + E^{(αβ)}_cov,
    E^{(αβ)}_Γ   = Tr(P T^{mag,(αβ)}) + Tr(P H0^{(αβ)}) + [phased AES/ACP second-order blocks] + Σ_s v_s pop_s^{(αβ)}
                   + ⟨S̄, S^{(αβ)}⟩_F − 𝓗_S(Σ^{(α)},Σ^{(β)})                                (§14, (15.53); "Γ-frozen diamagnetic"),
    E^{(αβ)}_⋆   = second-order star terms of the exchange stage at fixed P (each two-factor product
                   `M⋆N` contributes `−(1/4c²) ε_{αβ′γ′} ε_{ββ″γ″} (𝒟_{β′}𝒟_{β″}M)(𝒟_{γ′}𝒟_{γ″}N)` plus the
                   `𝒯_α𝒯_β` cross terms of three-factor products, from the second-order coefficient of (16.3)),
    E^{(αβ)}_cov = −Tr( W [𝒫⋆S⋆𝒫]^{(αβ)}_⋆ ),   W = C_o Λ C_oᴴ   (constraint, second-order star part),   (16.18)

where `[𝒫⋆S⋆𝒫]^{(αβ)}_⋆` contains `𝒟_{β′}𝒟_{β″}𝒫`, i.e. the second k-derivative of the ground-state
projector, supplied by `U^{(k_β,k_γ)}` of §16.2 (GZ's `∂²ρ^{(0)}·∂²ρ^{(0)}` frozen term). The
`𝒟`'s intracell `τ`-parts are explicit. `E^{(αβ)}_cov` and `E^{(αβ)}_⋆` are the "covariant"
contributions; `⟨R^{(α)},U^{(β)}⟩_g` the "response" one, containing the cross terms between the
explicit (`T^mag`, `S^{(α)}`) and covariant (`R_cov`) legs automatically.

**Metric pairing.** `⟨R^{(α)}, U^{(β)}⟩_g = Σ_k w_k Σ_{ai} g_{ai} conj(R^{(α)}_{ai}) U^{(β)}_{ai}` through
`SignedOccupationMetric::bilinear` (no `Re`; CONV-METRIC, both blocks at `q = 0` folded as in
§2). With `U = iV`, `R = iR̃` (`V, R̃` real) the product is `conj(i)·i = 1` times real, so the
bilinear is real automatically; the assembly asserts `|Im| ≤ 1e-12` rather than discarding it.
`χ_αβ` is built non-symmetrically (HF index `α`, response index `β`) and `χ_αβ = χ_βα` is
asserted (design §8.6 §8.6 step 2), as is `μ`-independence of the `𝒯` terms (16.9).

**Large-box limit.** A crystal of one molecule per cell with cell size `L → ∞`: every `T ≠ 0`
block is exponentially small, `𝒟_β M(k) → (τ_μ − τ_ν)_β M` (the `i∂_k` part vanishes with the
`T ≠ 0` blocks), the star products reduce to the molecular London pair phases, and
(16.17) must reproduce the molecular §8.2 `χ` computed with the same position representation
(`SecondMoment::Projected`, `r̂ = S⁻¹X`, and the Peierls/AO-center velocity (16.16) on both
sides; the `Exact − Projected` difference is reported alongside, never mixed in). Gate:
§8.6 step 1 (`K_x = 0`) agreement to 1e-6 rel; §8.6 step 2 (`K_x ≠ 0`) ≤ 1e-4 rel with the
bonded-molecule `χ` (design §8.6), difference decaying monotonically with `L`.

**Closed form: H atom, one s-type contraction at the origin, one electron (`f = 1`).** Single
AO: `R_{IJ} = 0` in the cell, `S(B) = S = 1`, no phase on `H0`, no virtual orbital (`U = 0`), no
first-order exchange (§15.8); `T^mag(B) = (1/8c²)⟨(B × r)²⟩ = (B²/8c²)·(2/3)⟨r²⟩`:

    E(B) = E(0) + B² ⟨r²⟩/(12c²)  ⇒  E^{(αα)} = ⟨r²⟩/(6c²),   χ_αα = −⟨r²⟩/(6c²),   χ_{α≠β} = 0,          (16.19)

the Langevin value of §14 (gate ≤ 1e-12 for the contraction). For `N` electrons in s-only
orbitals the same steps give `χ = −(1/6c²) Σ_i f_i ⟨r²⟩_i`. In the big-box PBC version the
`T ≠ 0` overlaps are exponentially small and (16.19) is recovered to the same tolerance;
this pins the sign of `T^{mag,(αβ)}` relative to `χ := −E^{(αβ)}` and the `1/8c²` prefactor.

#### 16.4 Go/no-go §8.6 step 1: the Hofstadter/Harper gate (K = 0, Peierls, orthogonal TB)

**Model.** Square lattice, lattice constant `a = 1`, one spinless orbital per site, orthogonal
(`S = 1`, point orbitals so `X(T) = τ_ν δ_μν δ_{T0}` exactly: Peierls is exact, `∂_kS = 0 = i(X†−X)`
holds trivially, `r̂ = S⁻¹X = X`, and `𝒟_β = i∂_k + [τ_β, ·]` (16.5) is the exact position
representation, which is why this stage isolates the covariant machinery from the
position-operator risk of §16.1). Uniform `B ⊥` plane, Landau gauge `A = (0, Bx, 0)`, Peierls
phase on a hop `i → j` along the straight segment: `θ_ij = (1/c)∫_i^j A·dl = (B/c) x̄_ij (y_j − y_i)`,
`x̄_ij = ½(x_i + x_j)`. Flux per plaquette in units of `Φ₀ = 2πc`:

    φ := B a²/(2πc),   θ_ij = 2πφ x̄_ij (y_j − y_i)   (NN vertical hops: ±2πφ m; diagonal hops: ±2πφ(m ± ½)).   (16.20)

**The fixture must be gapped.** The single-band square lattice has no gapped filling at
`φ = 0`: a partially filled band is a metal, and at fixed density `n_e` the small-`φ` energy
shows de Haas–van Alphen oscillations (the Fermi level is in a Landau gap only at the
discrete fluxes `n_e = sφ + r`), so `∂²E/∂φ²|₀` is not defined; the full band gives
`E(φ) = Tr H = 0` identically (vacuous). Use the two-sublattice checkerboard of GZ (A/B sites,
onsite `±Δ`, A–B hopping `−t`, optional A–A/B–B diagonal hopping `−s`): at `φ = 0`,
`ε_±(k) = ±sqrt(Δ² + ε_k²)` (with `s = 0`), gap `2Δ` at half filling (lower band full, one
electron per A–B pair); the gap persists for small `φ` and is asserted numerically at every
`q` used (`min_k [ε_{N_occ+1}(k) − ε_{N_occ}(k)] > gap_floor`, `N_occ` per supercell fixed by the
filling). GZ validated their formula on such a model against direct diagonalization at the
1e-4 level; the gate below is tighter because the arbitration removes the `O(1/q²)` bias.

**Harper matrix.** For `φ = p/q` the Landau-gauge phases `2π(p/q)m` are periodic in `m` with
period `q`, so a magnetic supercell of `q` columns × 1 row (times the 2-site basis) is
periodic; `H(k_x, k_y)` of dimension `N_s` (= `2q` for the checkerboard; for the single band,
`H_{mm} = −2t cos(2πpm/q + k_y)`, `H_{m,m±1} = −t`, corner `H_{q,1} = −t e^{ik_x q}`) and

    E(p/q) := (1/N_s) Σ_k w_k Σ_{n ≤ N_occ} ε_n(k; p/q)   (per site, fixed filling, k converged on the supercell BZ).   (16.21)

`E(−φ) = E(φ)` (time reversal: `H(−B) = H(B)*`, same spectrum). Conversion (`E(B) = E(φ(B))`):

    χ_site = −∂²E/∂B²|₀ = −(a²/2πc)² ∂²E/∂φ²|₀ =: (a²/2πc)² χ_φ,   χ_φ := −∂²E/∂φ²|₀.                  (16.22)

**Rational flux and arbitration (the design notes the rational-flux arbitration).** `E` is defined only at rational `φ`; the
derivative is a limit along `p = 1`, `q → ∞`. Since `E` is even and analytic in `φ` on a gapped
filling, `E(φ) = E₀ + ½E″φ² + (1/24)E⁗φ⁴ + …`, and the centred estimate

    D_q := [E(1/q) + E(−1/q) − 2E(0)] q² = 2[E(1/q) − E(0)] q² = E″ + (E⁗/12)/q² + O(q⁻⁴)              (16.23)

converges as `1/q²`. With `q ∈ {32, 64, 128}`:

    ρ := (D_32 − D_64)/(D_64 − D_128)  must lie in [3.5, 4.5]  (asymptotic value 4),
    χ_φ = −(4 D_128 − D_64)/3,   uncertainty  |D_128 − D_64|/3,                                          (16.24)

same arbitration as §1.6(d). If `ρ` is outside the window (gap closing, insufficient k
convergence, or a non-analytic `E(φ)`), the stage reports "no arbitration" and is a no-go,
never a silently accepted number. k-convergence requirement: `E(1/q) − E(0) ≈ ½χ_φ/q²` is
`≈ 3e-5 χ_φ` at `q = 128`, so a `1e-6` relative target on `χ_φ` needs `E` converged to
`≲ 1e-11 |χ_φ|` per site; assert by k-mesh doubling at each `q`. All three `q` use the same
filling, the same `Δ, t, s`, and the gap assertion.

**GZ evaluator on the same input.** The `K = 0` evaluator of §16.2-16.3 takes
`(H(T), S = 1, X = diag(τ)·δ_{T0}, occupations, μ)` for the `φ = 0` primitive cell (2 sites),
solves the d/dk Sternheimer for `∂_kC` and the `U^{(k,k)}` second-order object (no kernel),
and assembles (16.17) with `T^mag ≡ 0`, `S^{(α)} ≡ 0` (no London phase between point orbitals
other than the Peierls phase, which the star products (16.3)-(16.6) carry exactly).
**Gate:** `|χ_φ^{GZ} − χ_φ^{Harper}| ≤ 1e-6 |χ_φ^{Harper}|`, `μ`-independence of `χ^{GZ}` across
the gap (≤1e-10), gauge invariance under an occupied-space unitary `U(k)` (≤1e-10), and
`χ_{xy} = 0`, `χ_{zz}` only (2D). Then the big-box limit of §16.3 with `K_x = 0`. No-go ⇒
"GZ-X k-space assembly unverified", nothing ships (design §8.6). Gap-filling only: a filling
whose Fermi level crosses a band at any `q` in the sweep is a typed rejection, not a warning.

#### 16.5 open list (unresolved before coding; each is a gate or a decision, not a footnote)

(a) **Projected position `r̂ = S⁻¹X`** (§16.1). The parametrized `H0` has no `⟨μ|rHr|ν⟩`; the
second-moment-type terms of `T^mag` and of the `𝒟𝒟` products use `S⁻¹X` products instead.
Declared theory risk (design §8.4): report `SecondMoment::{Exact, Projected}` side by side on
every molecular gate; the PBC number is defined with `Projected` only.

(b) **Model velocity.** Two position representations coexist: the AO-center `τ` of the
London/Peierls phases (exact for the phases, (16.5)-(16.6), (16.16)) and the full `X` of
CONV-POS inside operator moments. `[H0, r̂]` is not an integral of the model. The big-box
gate (§16.3) with the Peierls velocity on both sides is the arbiter; a mismatch between the
Peierls and `X`-based velocities is reported as the N2 diagnostic, not silently chosen.

(c) **Do the exchange Hadamard kernels acquire London phases? No.** `G(T)_{μν}`, `κ`, `λ`, `ri`
are real pair/onsite scalars of distances and descriptors (`|R_μ − R_ν − T|` with the softmin
over images, `charge_kernels.rs:3134-3135`; `λ(q)` through `q`, real to first order by §15.8),
so by the §14 rule they are B-independent; the four `S` slots of the stage do carry the
phase (§15.8). The softmin weights are distance-only, hence B-independent. Resolved by
argument; the N1 translation gate would catch a phased kernel (it would break the diagonal
gauge covariance).

(d) **Sign/transpose of the anti-Hermitian exchange kernel** (§15.5 item 16, (15.32); §15.8
Open (a)). The operator projected in the imaginary CPSCF must be `K₁[A]ᵀ` (trace gradient),
not `K₁[A]`; they differ by a sign when `K₁[A]` is antisymmetric. The production shortcut
`stage + stageᵀ` for the S-directional first-order Fock (15.52) is exact, by (15.11a).

(e) **`Herm(stage^⋆[X]) = Herm(stage[X])` on Hermitian complex `X`**: settled by (15.11a);
`K_x[δP](k)` of (16.14) may use `stage` alone.

(f) **BOCORR split vs unified on symmetric `P`** (open (15.20)): the dual form carries an
extra `⅛Σκ([S,P]_bc)²`; measure `DIAG_SPLIT_KFOCK` vs unified on one converged density. The
non-collinear and magnetic builds follow the unified stage regardless.

(g) **Term-by-term mapping onto GZ.** (16.17)-(16.18) were derived from the star-product
Lagrangian; GZ's second-order density-operator expression (their `ρ^{(1)}ρ^{(1)}`,
`(∂ρ^{(0)})(∂ρ^{(1)})` and `∂²ρ^{(0)}·∂²ρ^{(0)}` terms) was not transcribed line by line in this
draft (only the covariant decomposition, arXiv numbering Eq. (1), is cited). The reviewer
should map each GZ term onto `E_⋆`, `E_cov`, `⟨R,U⟩_g`; the Hofstadter gate (§16.4) is the
numerical arbiter and is required to pass before any formula-level disagreement is
resolved in favour of (16.17).

(h) **Occupied-block closed form with star terms.** `U_oo` in (16.15) is written
schematically (`−½𝔰^{(α)}_oo` plus the `𝒯_α[𝒫,S]𝒫 + 𝒯_α[𝒫S,𝒫]` feed-through from (16.11)); the
explicit Hermitian oo block must be written out (as in §3.1) before coding, and gated by
the idempotency residual `‖(𝒫⋆S⋆𝒫 − 𝒫)^{(α)}‖ ≤ 1e-10` at finite `B` (test-only complex k-SCF
oracle, the PBC analogue of design §8.2 (iii)).

(i) **Complex real-space density prerequisite.** Both the rotating-frame spin spiral (§15.6) and the imaginary
`K_x[δP](k)` of (16.14) need complex home-row blocks through the Hadamard passes and a
Hermitian (not `symmetrize`d) assembly; the current real BvK supercell build (§15.5 item 14)
cannot host either. §8.6 step 1 (K = 0) does not need it; §8.6 step 2 and the rotating-frame spin spiral do (design §12 (the primitive-cell Fock)).

(j) **Frozen-magnon/DFPT normalization.** The `M/χ⁺⁻` conversion in §15.7 and `J(q_s)` of
(15.40) are single-site conventions; multi-site cells need the site-resolved `J_ij(q)` from
`χ⁺⁻_{ll′}(q)` and the mapping is `[experimental]` by design §9.3.

---

#### 16.6 PBC NMR shielding: the direct `(B, m_N)` route (serves design §8.5; the GIAO/LCAO analogue of GIPAW)

Status: drafted, pending formula review. Notation, conventions and every object
below are §16.1–§16.3's (covariant decomposition (16.2), star product (16.3), `𝒟_β` (16.5),
`𝒯_α` of §16.2, London AOs and `T^mag` of §14). Atomic units.

##### 16.6.1 The two legs are not alike, and that is the whole economy

The shielding is the mixed second derivative

    σ_{N,αβ} := ∂²E / ∂B_α ∂m_{N,β} |_{B = 0, m_N = 0}                                              (16.30)

(CONV-DERIV; the same sign convention as the molecular route of §14, so the two agree in the
`V → ∞` limit — that limit is a gate, §16.6.6). The two perturbations enter the same
`(p + A_tot/c)²/2` of §14 with `A_tot = A_B + A_N`, but they differ in a way that decides the
whole construction:

* `A_B = ½ B × r` is not lattice periodic. A lattice translation acts on it as a gauge
  transformation (§16.1), which is why `H(B)` has no Bloch form and why §16 needs the
  covariant decomposition (16.2) and the star product.
* `A_N(r) = m_N × (r − R_N)/|r − R_N|³ = −m_N × ∇(1/|r − R_N|)` is lattice-summable to a
  periodic function: with `Γ_per` the periodic Coulomb kernel the crate already builds
  (Ewald, tin-foil, `G = 0` excluded — see §16.6.2),

      A_N^per(r) := −m_N × ∇Γ_per(r − R_N),        A_N^per(r + L) = A_N^per(r).                     (16.31)

  So the `m_N` leg is an ordinary periodic pair matrix: it needs no covariant
  representation, no star product, no `𝒟_β`.

Consequence, and the reason this route exists: in the star algebra only the `B` leg carries a
`𝒯_α`, so every mixed object below is "one covariant leg times one ordinary leg", and the
`m_N` leg never appears inside a `𝒟`.

##### 16.6.2 The `G = 0` term, and what the periodic array makes the answer mean

The field of a lattice array of dipoles is conditionally convergent; Ewald's `G = 0` term is
its macroscopic (shape/demagnetization) contribution. We exclude it — the tin-foil choice the
converse route already adopts (`magnetic/periodic.rs`) — and that exclusion is part of the
Definition of the computed quantity, not an approximation to be discovered downstream:

    σ_N as computed here is the shape-INDEPENDENT part. The bulk-susceptibility
    correction an experiment applies is OUTSIDE it.                                              (16.32)

A second, separate array effect must not be conflated with the first. Differentiating with
respect to `m_{N,β}` in a periodic cell perturbs the moment of every image of `N`, so

    σ^array_{N,αβ} = σ^single_{N,αβ} + Σ_{L ≠ 0} (response at R_N to the moment at R_N + L).       (16.33)

The lattice sum in (16.33) is the classical dipolar lattice sum plus the induced electronic
part; both fall off as `|L|^{-3}`, so the difference is a genuine `1/V` finite-size error and
Not something a larger `k`-mesh fixes. Two defensible conventions: (i) report `σ^array` and
state it, with the supercell convergence measured; (ii) subtract the classical dipolar lattice
sum analytically and report the remainder, which then still carries the induced part. This
derivation adopts (i), because (ii) subtracts a classical term from a quantity whose electronic
part has the same range and would give the false impression that the finite-size error was
removed. The supercell scaling of `σ` is therefore a required gate, not a convergence
courtesy (§16.6.6).

##### 16.6.3 The first-order matrices

`m_N` leg. In this model the nuclear moment enters only through the declared `T^mag` model
extension of §14 (design §8.1) — the same statement the molecular route prints. With the
pair-midpoint London phase of §14 and `A_N^per` of (16.31),

    F^{(m_β)}_{IJ} = ∂/∂m_{N,β} ⟨χ_I | (p + A^per_N/c)²/2 | χ_J ⟩ |_{m=0}
                   = (1/c) ⟨χ_I | A^per_{N,(β)} · p |χ_J⟩_sym + (phase term),                      (16.34)

`A^per_{N,(β)} := −ê_β × ∇Γ_per(r − R_N)`, `⟨·⟩_sym` the Hermitian symmetrization `½(A·p + p·A)`
that `T^mag` already uses. `F^{(m_β)}` is lattice periodic and purely imaginary
(anti-Hermitian sector of §2), like every `B`-type perturbation of §16.2.

**The overlap does not respond to `m_N`.** The London phase that carries `B` sits on the AO
Centers (§14) and is a function of `B` alone; the `m_N` phase of §14 is the pair-midpoint phase
Inside `T^mag`, not a redefinition of the basis. Therefore

    S^{(m_β)} = 0,    W^{S,(m_β)} = 0,    P^{S,(m_β)} = 0.                                          (16.35)

This is a choice of the model (a different one — putting the `m_N` phase on the basis — would
make `S^{(m)} ≠ 0` and move terms between the frozen block and the metric block without
changing `σ`, provided both are changed together). It is recorded as open 16.6(b).

`B` leg. Unchanged from (16.15): `F^{(α)}_expl + F^{(α)}_⋆ + K_x[P^{(α)}]`, with `R^{(α)}` and the
covariant terms `R^{(α)}_cov` exactly as there, solved once per `α` over the whole `k` stack.

Frozen mixed block. The cross term of `(p + A_B/c + A_N/c)²/2` is `(1/c²) A_B·A_N`, the
diamagnetic shielding integral. `A_B` carries the explicit `r`, so in the covariant
representation it is the same construction as the second-order `T^mag` blocks of (16.8): the
explicit position acts through `𝒟_β` on the periodic part, and the `m_N` factor rides along as
an ordinary periodic weight,

    E^{(α, m_β)}_frozen = Tr( P · 𝒟^{(α,m_β)}[T^mag] ) + (explicit intracell `τ` terms),
    𝒟^{(α,m_β)}[T^mag] := (1/2c²) ε_{αγδ} 𝒟_γ [ (ê_β × ∇Γ_per)_δ-weighted pair block ].              (16.36)

Both the `i∂_k` and the `[τ, ·]` halves of (16.5) contribute; neither may be dropped. Because
`A_B·A_N` contains `r` linearly (not quadratically), (16.36) needs one `𝒟`, not two — the
mixed block is cheaper than the `χ` frozen block of §16.3.

##### 16.6.4 The assembly: no response object beyond the three `B` solves

Apply §5 with Hellmann–Feynman in `m_N` and response in `B` (the `(a, b)` order is free by
2n+1; this order is the cheap one, see below), and use (16.35):

    σ_{N,αβ} = E^{(α, m_β)}_frozen + ⟨ R^{(m_β)}, U^{(α)} ⟩_g + Tr( F^{(m_β)} P^{S,(α)} ) ,          (16.37)

    R^{(m_β)} = [ C† F^{(m_β)} C ]_{ai}        (no `−ε_i S^{(m)}` term, by (16.35)),
    U^{(α)} = the three `B`-responses of (16.15).

**Which metric term (16.35) removes, and which it does not.** The general mixed assembly of §5
carries two metric terms, `Tr(F^{(a)} P^{S,(b)})` and `−Tr(S^{(a)}_eff W^{S,(b)})`. With
`a = m_β` only the second vanishes, because it is the one proportional to `S^{(a)}`. The first
survives and must be kept: it carries the metric half of the `B`-response density, and
`S^{(α)} ≠ 0` — the London phase makes the overlap depend on `B`, which is the entire point of
using London AOs. The molecular assembly design §8.2 states is the cross-check:
`σ_αβ = Tr[P0(h^DSO + the GIAO cross term)] + Tr[P^{(B_α)} h^PSO_β]`, where `P^{(B_α)}` is the
Full first-order density; splitting it into its amplitude and metric parts reproduces exactly
the second and third terms of (16.37). A first draft of this section dropped both metric terms
on the strength of (16.35), which would have removed a GIAO contribution of the same order as
the one it kept.

Three statements this equation makes, each of which is a thing to check rather than to assume:

1. **No new second-order response.** `σ` stands on `U^{(α)}` and the closed-form metric object `P^{S,(α)}` that comes with it — no second-order solve. The converse route needs
   `∂M/∂m_N`, hence `∂_k δu_n`, hence the mixed `U^{(k,m_N)}` and the §8.4 orbital-magnetization
   evaluator — the two objects `converse_nmr_shieldings` refuses for. The direct route needs
   Neither. Once §16's `U^{(α)}` exists, periodic shielding costs one contraction per nucleus.
2. **The leg order is a cost decision, not a physics one.** The other order —
   Hellmann–Feynman in `B`, response in `m_N` — is equally valid and needs `3·N_nuc` solves
   instead of 3. Computing a few nuclei both ways is the natural internal gate on (16.37),
   since the two assemblies share almost no code.
3. **`K_x` acts on the `B` leg only.** By the §16.2 argument (16.13)–(16.14), every
   `SymmetricDualPopulation` / `SpinPopulation` kernel is silent at first order in an
   anti-Hermitian perturbation; `F^{(m_β)}` is anti-Hermitian for the same reason `F^{(α)}` is,
   so the same exactness applies to the `m_N` leg. Only the `DensityBilinear` exchange
   responds, and only inside `U^{(α)}`.

##### 16.6.5 Gauge-origin invariance, and what it rests on

In the molecular case London AOs make `σ` origin-independent provided the added `T^mag` is
GIAO-consistent — a model extension, not a convention (§14, the design notes the magnetic model extension). Under PBC the statement
splits in two:

* the gauge freedom of the covariant decomposition (16.2) is the freedom in the London centers
  `R_I`; shifting every AO center by a constant `d` must leave (16.37) unchanged. This is the
  N1 gauge of §14 with `d` constant, and it is a numerical gate.
* the chemical-potential freedom `F → F − μS` of (16.9) must leave `σ` unchanged, the same
  `μ`-gate §16.2 states for `χ`. It is not automatic in (16.37): `R^{(m_β)}` has no `μ` in it,
  so the whole `μ`-dependence must cancel inside `⟨R^{(m_β)}, U^{(α)}⟩_g`.

##### 16.6.6 Gates, and the limitation that no gate removes

Required gates, in the order they falsify:

(a) **Molecular limit.** `σ` from (16.37) on a molecule in a large box against the molecular
    `magnetic::shielding` value, converging as the box grows. This is the one gate that tests
    the whole chain at once, and (16.33)'s array error is exactly what makes it converge
    slowly — so the CONVERGENCE RATE is part of the gate, not a nuisance: it must be `1/V`.
(b) **Supercell scaling**, (16.33): `σ(V)` on `[1,1,1]`, `[2,1,1]`, `[2,2,1]` of the same
    crystal must lie on a `1/V` line, and the extrapolated intercept is what a comparison with
    experiment may use.
(c) **Origin and `μ` invariance**, §16.6.5, both to a stated tolerance.
(d) **Two-route agreement**, §16.6.4 item 2, on one or two nuclei.
(e) **`K_x`-silence of the symmetric kernels**, asserted as in §16.2 rather than assumed.

The limitation no gate removes: **g-xTB has no core shells.** The `m_N` integrals (16.34) are
dominated by density at the nucleus, which in this model is a valence tail. The molecular
route already states this for heavy nuclei, and PBC changes nothing about it. Therefore the
reportable quantity is a chemical shift between sites computed at the same level, never an
absolute `σ` compared with a literature absolute scale — the same rule `--nmr-spectrum`
enforces on its axis.

##### 16.6.7 open (each a decision or a gate, not a footnote)

* **16.6(a)** The array convention (16.33). This derivation adopts "report `σ^array` and
  measure its `1/V` scaling". If a shift-only workflow makes the classical subtraction
  preferable, the decision must be recorded here, on the report and in the docs together.
* **16.6(b)** `S^{(m)} = 0` (16.35). Putting the `m_N` phase on the basis moves terms between
  the frozen and metric blocks; whichever is chosen, both must be changed together, and the
  invariance of `σ` under the choice is a gate.
* **16.6(c)** open 16.5(b) (Peierls `τ` versus full `X = ` CONV-POS) reaches (16.36) through
  `A_B·A_N`: the `𝒟_γ` there is the Peierls representation, while the `r` inside `T^mag` is the
  full position. The molecular N2 diagnostic of design §8.1 is the corresponding check and must
  be repeated in the periodic setting before (16.36) is trusted.
* **16.6(d)** The spin (Fermi-contact and spin-dipolar) channels of the shielding are not in
  (16.30): `σ` here is the orbital (diamagnetic + paramagnetic) shielding. The contact channel
  needs the spin response and is the same object `spin::coupling` uses molecularly; under PBC
  it is a separate stage and must be refused by name until it exists.

### 17. Metallic DFPT: the occupation response `δf`, the Fermi-level shift `δμ`, and second derivatives of `A = E − TS` (serves §3 metallic DFPT, design §15 "metals / fractional occupation")

This section extends §2 (first-order equations, signed occupation metric) and §5 (`D(q)` with
the `−q` partner) from integer filling to Fermi–Dirac filling at `kT > 0`. It does not amend
either: every formula below reduces to the corresponding formula of §2/§5 term by term, and
§17.7 proves the reduction is BIT-IDENTICAL, not merely close.

Restricted closed shell throughout (`f_max = 2`, one spatial band set). Open-shell metals need
a per-spin chemical potential `μ_σ` with a single joint particle-number constraint and are a
Later stage — refused by name (open-shell metallic DFPT), not half-implemented, because a per-spin `μ` that
silently equals the restricted one is a wrong answer with a plausible shape.

Notation: `x_nk := f_nk / f_max ∈ [0,1]` is the occupancy ratio (what `scf::fermi_occupations`
returns), `f_nk = f_max x_nk` the occupation, `w_k` the BZ weight (`Σ_k w_k = 1`), `kT` the
electronic temperature in Hartree (`ScfOptions::resolved_electronic_kt`), `σ(y) := 1/(1+e^y)`
the logistic, `y_nk := (ε_nk − μ)/kT`, so `x_nk = σ(y_nk)`.

#### 17.1 The variational functional is `A`, and `∂A/∂f` is the same constant for every band

The generic real SCF drivers use the same molecular Fermi filling for
positive `kT` and conserve the electron count of each spin channel. The
restricted thermal convention requires even electron numbers. They return
the converged unshifted orbital spectrum and electronic energy. The entropy
method evaluates the thermal contribution from that spectrum and the same
filling convention. At positive temperature convergence also requires that
the density obtained from the unshifted final Fock agree with the returned
density. The commutator alone cannot detect errors in diagonal occupations.
The generic level shift adds `(ℓ/g) S [P_FD(F) − P] S`, where `g` is the
spin degeneracy and `ℓ = min(level_shift, kT)`. This term vanishes at the
thermal fixed point. The conventional virtual-projector shift applies at
zero temperature.
The generated molecular Fock and SCC-variable drivers use the same shift
and check the final unshifted Fermi densities at positive temperature. In
the explicit k-point driver, the shift and convergence check use the
canonical density on the same electronic mesh.

The thermal energy contribution from a time-reversal-reduced mesh sums the
binary entropy over the converged weighted occupations. For occupations per
spin and weights summing to one, the contribution in Hartree for the SCF
supercell is `2 N_cell kT Σ_kn w_k [f_kn ln f_kn + (1−f_kn) ln(1−f_kn)]`.
The full uniform mesh uses the compatibility filling of the complete BvK
spectrum. The molecular response uses the chemical potential at which its
reference occupations were evaluated. The compatibility level after the
last Newton update remains available for band reporting.

The Mermin free energy already in the crate (`EnergyBreakdown::free_energy`,
`ScfResult::electronic_entropy_term`, `scf::electronic_entropy`) is

    A = E − T S_el,   −T S_el = kT · f_max · Σ_nk w_k [ x ln x + (1−x) ln(1−x) ]  ≤ 0.

`E` here is the full SCC functional, so `∂E/∂f_nk = Tr(F ∂P/∂f_nk) = w_k ε_nk` with
`P = Σ_nk w_k f_nk C_nk C_nkᴴ`. The entropy piece differentiates to
`∂(−TS_el)/∂f_nk = w_k kT ln(x/(1−x))`, hence

    ∂A/∂f_nk = w_k [ ε_nk + kT ln( x_nk / (1 − x_nk) ) ].                          (17.1)

Stationarity of `A` under the particle constraint `Σ_nk w_k f_nk = N` with multiplier `μ` sets
(17.1) equal to `w_k μ`, i.e. `kT ln(x/(1−x)) = μ − ε`, i.e. `x = σ((ε−μ)/kT)` — the
Fermi–Dirac distribution, with `μ` the Lagrange multiplier. Substituting back:

    ∂A/∂f_nk = w_k μ   for EVERY band and EVERY k.                                 (17.2)

(17.2) is the pivot of this section. It says the free energy is flat in the occupations along
every particle-conserving direction, which is exactly why `A` — and not `E` — is the quantity
whose derivatives are mechanical.

*Why Fermi–Dirac and not Methfessel–Paxton or cold smearing.* (17.1)–(17.2) are the statement
that the entropy `S_el` is the Legendre conjugate of the occupation function. That closes in
Mermin form only for Fermi–Dirac; MP/cold smearing carry a "generalised entropy" that is not a
physical `S` and can be negative, and the crate's `A` is the Fermi–Dirac one. Introducing a
second smearing here would make `EnergyBreakdown::free_energy` and the response's `A` two
different functionals. Keep `scf::fermi_occupations`.

#### 17.2 First derivatives (forces) carry no `δf` — but they are `−dA/dR`, not `−dE/dR`

Total derivative along a perturbation `λ` (nuclear displacement, strain, field):

    dA/dλ = ∂A/∂λ|_{C,f} + (δA/δC)·C^λ + Σ_nk (∂A/∂f_nk) f^λ_nk.

The `C` term vanishes by the variational principle (the metric constraint is what produces the
Pulay/`W` term already present). The `f` term is, by (17.2), `μ Σ_nk w_k f^λ_nk = μ · δN = 0` —
particle conservation. Hence

    dA/dλ = ∂A/∂λ|_{C,f} = Tr(F^{(λ)}_frozen P) − Tr(S^{(λ)} W),                   (17.3)
    W = Σ_nk w_k f_nk ε_nk C_nk C_nkᴴ,

which is the frozen-occupation Hellmann–Feynman + Pulay expression the crate already computes,
with the SCF's fractional `f` in `P` and `W`. Nothing in the gradient changes.

**Corrected, when gate 5 first ran.** The sentence above presupposes that the crate's
`W` carries the fractional `f`. It did not: `hessian::hessian_energy_weighted_density` — the one
route the Pulay force and the frozen-`(P,W)` Hessian read `W` through — rebuilds it from the
converged Fock with the aufbau filling at every `kT`, while `P` is the Fermi-smeared density.
On the dimerized-Li metal at `kT = 0.005 Eh` the production force therefore misses `−dA/dR` by
`7.0e-3 Eh/bohr` on a `7.4e-3 Eh/bohr` force — the full Pulay difference
`−Tr((W_Fermi − W_aufbau) ∂S/∂R)`, and nothing else: with the Fermi-weighted `W`
(`dfpt::dynmat_q::fermi_energy_weighted_density`) substituted in that one term the same force
closes at the finite-difference floor (gate 5 reports both numbers). The `D(q)` assembly
installs the Fermi-weighted `W` on the supercell state before its frozen leg is built
(`DynmatQInputs::build`); the production gradient still carries the aufbau `W` at `kT > 0`
and needs the same one-line substitution in `hessian_energy_weighted_density`, which is outside
this stage's files. "Nothing in the gradient changes" is true of the formula; the crate's `W` was
not that formula.

**Fixed.** `hessian_energy_weighted_density` now builds `W` from the state's own
`ElectronicState::electronic_kt`, so the production gradient carries the Fermi-weighted `W`
(`scf::fermi_energy_weighted_density`, and per spin at occupation one for the unrestricted
branch); `kT = 0` keeps the aufbau builder and its exact arithmetic. Gated in
`tests/metallic_gradient.rs` against the central difference of `A` on a molecular chain, the
periodic cell and an open-shell trimer (worst `1.1e-8 Eh/bohr`, against a `−dE/dR` miss of
`1.7e-3`).

What does change is what that gradient is the gradient of:

    dE/dλ = dA/dλ + Σ_nk w_k (ε_nk − μ) f^λ_nk,                                    (17.4)

and the sum on the right is generically nonzero. **The crate's analytic force at `kT > 0` is
`−dA/dR`.** A finite-difference check must difference `A` (`EnergyBreakdown::free_energy`), not
`E`. The discrepancy is `O(kT · δf)`: invisible at `kT → 0`, growing with temperature, which is
why the free-energy gate must sweep two temperatures rather than one.

#### 17.3 `δε_nk` in a NON-ORTHOGONAL basis: the overlap term, and why `U_nn` drops out

Differentiate `F(λ) C_n(λ) = S(λ) C_n(λ) ε_n(λ)` once and project with `C_nᴴ`. Write
`C_n^{(1)} = Σ_m C_m U_mn`, `𝔣 := Cᴴ F^{(1)} C`, `𝔰 := Cᴴ S^{(a)} C`, and use `CᴴFC = diag(ε)`,
`CᴴSC = 1`:

    𝔣_nn + ε_n U_nn = 𝔰_nn ε_n + U_nn ε_n + ε^{(1)}_n
    ⇒  δε_nk = 𝔣_nn − ε_nk 𝔰_nn = [ Cᴴ( F^{(1)} − ε_nk S^{(a)} ) C ]_nn.           (17.5)

Three things to read off (17.5), each of which is a place a guess would have gone wrong:

1. **The overlap term `−ε_nk 𝔰_nn` is not optional.** It is the whole difference between a
   non-orthogonal and an orthogonal basis here, and it is the same `−ε S^{(a)}` structure that
   appears in the first-order RHS `R_mn` of §2 — with `ε` of the band whose eigenvalue equation
   was differentiated, which for the diagonal is unambiguously `ε_n` (the §2 correction of
    about `ε_occ` has no ambiguity to resolve on the diagonal).
2. **`F^{(1)}` is the full first-order Fock** — `F^{(a)}_frozen + K[δP]` with `δP` the full
   first-order density including its own occupation piece (17.17). `δf` is therefore part of
   the self-consistent linear problem, not a post-processing step. §17.5 makes that structural.
3. **`U_nn` cancels identically.** `δε` is independent of the diagonal gauge, so the
   parallel-transport choice of §3.1 does not leak into the occupations.

#### 17.4 `δμ ≠ 0` only at `q = 0`, and the `δN = 0` constraint is what determines it

`μ` is a single real number attached to the whole crystal — a translation-invariant scalar. A
perturbation of Bloch wavevector `q` changes every translation-invariant scalar at first order
by an amount carrying wavevector `q`; for `q ∉` the reciprocal lattice that amount must vanish.
Concretely and independently: `δε_nk` in (17.5) is a diagonal matrix element between `ψ_nk` and
itself, while a `q`-modulated perturbation has matrix elements only between `ψ_{m,k+q}` and
`ψ_{nk}`. The two coincide only when `k+q ≡ k (mod G)`, i.e. `q ≡ 0`. Hence

    q ≢ 0  ⇒  δε_nk = 0  ⇒  δf_nk = 0  and  δμ = 0.                                (17.6)

This is an assertion, not an assumption: the implementation forms the would-be diagonal at
`q ≠ 0` and checks it against zero, and reports the measured value. It is also the physical
statement that a `q ≠ 0` phonon does not change the electron count per cell, so there is no
constraint left for `δμ` to satisfy.

*How that assertion is actually made (when gate 3 was written against the code).*
Two layers, because the two representations differ in what exists. At the API level
(`response::solver::occupation_response`) a caller-supplied `δε` at `q ≠ 0` is checked against a
tolerance and refused if it does not vanish — exercised by its unit test. In the per-q solve
itself the `(k+q, k)` Bloch representation of a `q`-modulated perturbation has no `(k, k)` block
at all — the `(n, n)` slot of the mixed block joins `ψ_{n,k+q}` to `ψ_{n,k}` and is an ordinary
pair (§17.10 gate 8) — so there is no diagonal to form and (17.6) holds by construction. What
the solve measures instead is the consequence: the diagonal-unknown set is empty at `q ≠ 0`
(`QPairSystem::diagonal_bands`), the reported `δμ`, `max|δf|` and `Σ w δf` are exactly zero
(gate 3, `to_bits()`), and in production `D(½)` with and without the occupation response is
bitwise identical (gate 6).

At `q = 0` the count constraint is `δN = Σ_nk w_k δf_nk = 0`. With
`δf_nk = (∂f/∂ε)|_{ε_nk}(δε_nk − δμ)` (derived as the diagonal of §17.5 below),

    δμ = ( Σ_nk w_k Θ_nk δε_nk ) / ( Σ_nk w_k Θ_nk ),   Θ_nk := −(∂f/∂ε)|_{ε_nk} ≥ 0,   (17.7)
    δf_nk = −Θ_nk ( δε_nk − δμ ),        D_F := Σ_nk w_k Θ_nk.                     (17.8)

`D_F` is the smeared density of states at the Fermi level (times `f_max`). It is the only place
a metal is distinguished from an insulator in this framework:

- **Metal**: `D_F > 0`, `δμ` is determined, `δf ≠ 0`.
- **Gapped, `kT` small**: every `Θ_nk` is exponentially small, `D_F → 0`, and both the numerator
  and the denominator of (17.7) vanish. The convention is `δμ := 0` below a floor on `D_F`, and
  the numerator is asserted to vanish on the same scale — if it does not, the state is not what
  it claims to be (a partially occupied band was missed) and that is an error, not a fallback.
  `δf → 0` regardless of the convention, because `Θ` multiplies it.
- **`kT = 0` exactly**: `Θ ≡ 0`, `δf ≡ 0`, `δμ` is undefined and unused. Integer path.

By construction `Σ_nk w_k δf_nk = −Σ w Θ δε + δμ Σ w Θ = 0` exactly; the implementation measures
it rather than trusting it (gate 3).

#### 17.5 The unification: the occupation response is the diagonal of the first-order equation

This is the structural claim of metallic DFPT — that it is not a new solver.

**The pair ratio.** §2 already carries the signed occupation metric
`g_mn = f_n(k) − f_m(k+q)` over the denominator `Δε_mn = ε_m(k+q) − ε_n(k)`. Define

    Θ_mn := g_mn / Δε_mn = ( f_n(k) − f_m(k+q) ) / ( ε_m(k+q) − ε_n(k) ).          (17.9)

Because Fermi–Dirac is strictly decreasing, `g_mn` and `Δε_mn` always have the same sign, so
`Θ_mn > 0` for every pair with `ε_m(k+q) ≠ ε_n(k)`, and as `Δε → 0`

    Θ_mn  →  −f′(ε) = f_max σ(y)(1−σ(y)) / kT = f_max / (4 kT cosh²(y/2))  >  0,   (17.10)

which is exactly `Θ_nk` of (17.8). **De Gironcoli's smearing weight is the regularisation of
the ratio the integer-filling code refuses as "denominator too small".** The refusal
(`screen_denominators`, `BlochGroundState::refuse_small_denominators`) was correct for integer
filling, where `g` stays at `±f_max` while `Δε → 0` and the ratio genuinely diverges; at
`kT > 0` the numerator vanishes with the denominator and the ratio is bounded:

    0 < Θ_mn ≤ f_max / (4 kT)   for every pair, with equality only at ε = μ.       (17.11)

(17.11) is a bound, not a tolerance. It is what replaces `min_denominator`: the new screen
reports `max Θ` and the pair that attains it, and refuses only on non-finiteness.

**The unknown is the band-pair density after subtracting its closed metric term.**
Write `f_c = min(f_m,f_n)` and collect the common occupancy in `P^{S,b}_mn = −f_c S¹_mn`.
For unequal occupations the remaining density is `δρ_mn = g_mn U_mn`, where the orbital
amplitude uses the more occupied energy `ε_*`. At equal occupations, use the mean energy
for `ε_*` and the continuous Fermi divided difference for the same density response.

    (1/Θ_mn) δρ_mn + [C_Lᴴ K_q[δP(δρ)] C_R]_mn = −R_mn,                         (17.12)
    δP(δρ) = Σ_k w_k C_L δρ C_Rᴴ,
    R_mn = F¹_frozen,mn + K̃[P^{S,b}]_mn − ε_* S¹_mn.

Removing `P^{S,b}` keeps the source finite as two occupations approach saturation. Putting
that common metric density inside the unknown introduces a source proportional to `f_c/Θ`.
Its large preconditioned norm can hide the residual of the physical interband response.

**The metric becomes trivial and the indefiniteness disappears.** In the `δρ` variable the
natural inner product is the plain BZ-weighted Euclidean one,
`⟨X,Y⟩_w := Σ_s Σ_k w_k Σ_mn Re(conj(X_mn) Y_mn)` — no `g`. Self-adjointness of the kernel term
is the same computation as §2 and is now unconditional:

    ⟨X, K̃Y⟩_w = Tr[ δP(X)ᴴ K[δP(Y)] ] = ⟨K̃X, Y⟩_w,

and the diagonal is `1/Θ_mn > 0` on both the resonant and the antiresonant block by (17.11). So
`A = Θ⁻¹ + K̃` is symmetric positive definite in `⟨,⟩_w` with a spectrum bounded below by
`4kT/f_max > 0`. §2's caveat that the signed metric is indefinite once the antiresonant block
exists — and that a CG residual must therefore use the `|g|`-weighted norm — is a statement
about the `U` parametrisation only; in `δρ` the plain norm is correct and `√⟨r,r⟩_w` is a real
number. Jacobi preconditioning is `z = Θ ∘ r` (a multiplication, never a division), which is
also why the metallic path needs no `preconditioner_floor`.

**The diagonal.** Extend (17.12) to `m = n` at `q = 0`, with `Θ_nn` given by the smooth limit
(17.10). Its right-hand side is `R_nn = 𝔣^frozen_nn − ε_n 𝔰_nn`, and (17.12) reads
`δρ_nn = −Θ_nn (R_nn + K̃_nn) = −Θ_nn δε_n` by (17.5). Comparing with (17.8),

    δf_n = δρ_nn + Θ_nn δμ.                                                        (17.13)

So the occupation response is the diagonal of the same equation, shifted by the `δμ` term.
Equivalently, and this is the cleanest way to see the whole structure: the second-order free
energy is the SPD quadratic form

    A^{(2)}[δρ] = ½ Σ_k w_k Σ_mn (1/Θ_mn)|δρ_mn|² + ½ Tr[δPᴴ K δP] + Re Tr[δρᴴ R]  (17.14)

minimised subject to the single linear constraint `⟨1_diag, δρ⟩_w = Σ_nk w_k δρ_nn = 0`, and
**`δμ` is the Lagrange multiplier of that constraint**:

    (Θ⁻¹ + K̃) δρ + R = δμ · 1_diag.                                                (17.15)

Off-diagonal, (17.15) is (17.12). On the diagonal it is (17.8). `δμ` is recovered as
`δμ = ⟨1_diag, (Θ⁻¹+K̃)δρ + R⟩_w / ⟨1_diag, 1_diag⟩_w`, and the constrained problem is solved by
CG on the subspace with the orthogonal (in `⟨,⟩_w`) projector
`Π x = x − 1_diag ⟨1_diag, x⟩_w / ⟨1_diag, 1_diag⟩_w`. The projector is symmetric, so `ΠAΠ` is
SPD on the subspace and PCG applies unchanged.

**Which pairs are unknowns.** Every resolvable pair with a nonzero Fermi divided difference
`Θ_mn` carries a density unknown. For coincident fractional energies that divided difference is
`−f′(ε)`, including off-diagonal elements within a degenerate subspace or between degenerate
bands at different momenta. The resulting response is covariant under a unitary change of basis
within either degenerate subspace. A diagonal Γ occupation is constrained by the electron
number. When the occupations saturate, the diagonal constraint is empty and `δμ` is unused.

**Block layout and the double-counting trap.** §2's storage splits the unknowns into a resonant
block (`virt(k+q) × occ(k)`) and an antiresonant block (`occ(k+q) × virt(k)`). Under fractional
filling the sets `occ := {f > 0}` and `virt := {f < f_max}` overlap on partially occupied bands,
so a pair `(m,n)` with both members partial lies in both rectangles and would be counted twice
in `δP`. The resonant block owns `g_mn > 0` and the antiresonant block owns `g_mn < 0`.
With equal fractional occupations, lexicographic ordering of the two `(k, band)` indices
selects the owner. Reversing the pair exchanges that ordering. At Γ, the Hermitian partner is
reconstructed from the stored triangle and the real diagonal occupations are stored once.

At integer filling every entry of the resonant rectangle has `g = +f_max` and every entry of the
antiresonant rectangle has `g = −f_max`, so no entry is ever masked and the layout is bitwise
the one §2 describes. The Fermi divided difference is continuous through a band crossing.
At equal fractional occupations the source uses the symmetric normalized perturbation
`F¹_mn − (ε_m+ε_n) S¹_mn/2`. [Metallic DFPT](https://doi.org/10.1103/PhysRevB.51.6773)

#### 17.6 Second derivatives of `A`: exactly two new terms, and no entropy Hessian

Differentiate (17.3) once more (Hellmann–Feynman in `a`, response in `b`, the §5 organisation):

    A^{(ab)} = A^{(ab)}_frozen + Tr(F^{(a)}_frozen P^b) − Tr(S^{(a)} W^b),          (17.16)

with `P^b = dP/dλ_b` and `W^b = dW/dλ_b` the full first derivatives. The band blocks, before
the weighted transformation `w_k C(k+q) [⋯] C(k)ᴴ`, are

    P^b_mn  = δρ_mn − f_c S¹_mn,                                                   (17.17)
    W^b_mn  = ε_* δρ_mn + f_c [F¹_mn − (ε_m + ε_n) S¹_mn].                       (17.18)

`F¹` contains the solved kernel contribution. At Γ the extra diagonal terms in these
expressions are `δf^b_n` and `ε_n δf^b_n`.

*Why there is no additional entropy term in (17.16).* One might expect `−TS` to contribute a
second-derivative term of its own. It does not, and (17.2) is why: `∂A/∂f_nk = w_k μ` is
Independent of the band, so differentiating (17.3) a second time produces
`Σ_nk w_k μ f^{ab}_nk + δμ^a Σ_nk w_k δf^b_nk = μ · δN^{(ab)} + δμ^a · 0 = 0`. Both the
second-order occupation change and the cross term drop out by particle conservation. **The
entropy enters `A^{(ab)}` only through `δf` inside `P^b` and `W^b`.** This is the metallic
analogue of the DC-g-xTB track's lesson that the mechanical quantity is `A`.

*Where the `f`-derivative of the `b`-derivative comes from.* Written out, the bracketed terms
contract to `Σ_nk w_k δf^b_nk [ 𝔣^{a,frozen}_nn − ε_nk 𝔰^a_nn ]` — the occupation response
against the frozen part of `δε^a`. `δf^b` is built from the full `δε^b`. The `a ↔ b` symmetry of
the total is therefore not manifest term by term; it is the usual `2n+1` identity, and it is
exactly what the `D(q)` Hermiticity gate tests. Assert it; never symmetrise.

*The acoustic sum rule.* A uniform translation shifts nothing physical, so `δε^{trans}_nk = 0`
band by band, hence `δμ = 0` and `δf = 0` for the acoustic pattern. The ASR therefore survives
the occupation response.

**Corrected, when the falsifier first ran.** The first draft continued: "but only if
`δf` is computed from the correct `δε` including its overlap term, because `𝔰_nn ≠ 0` for a
moving basis function", and made the ASR and Hermiticity the falsifier of gate 6. Both claims
are wrong, and the measurement said so before the argument did: with the occupation response
Disabled on the dimerized-Li metal (`D_F = 50 Eh⁻¹`), `D(0)` stayed Hermitian to `1.0e-15`
and the ASR's Hellmann–Feynman leg stayed at `8.6e-16 Eh/bohr²` — the same round-off as with
`δf` enabled (`5.2e-16` / `4.0e-15`). The reasons are structural:

- **The ASR is blind to the whole response.** For a basis that moves with the atoms,
  `Σ_κ ∂S/∂R_κ ≡ 0` and `Σ_κ ∂F/∂R_κ|_P ≡ 0` as AO matrices — every matrix element depends
  on `R_A − R_B` only. So under translation `𝔰_nn` is not "nonzero for a moving basis
  function"; it is identically zero, the acoustic right-hand side is zero whatever the solve
  contains (column sum), and the Hellmann–Feynman leg contracts an identically-zero matrix
  against `P^b`, `W^b` (row sum). What the ASR tests is the frozen leg's own translation
  invariance, at any filling.
- **Hermiticity is blind to a consistent restriction.** Disabling `δf` restricts the variational
  space of (17.14) to the off-diagonal `δρ` and drops the constraint. The mixed second
  derivative of a restricted variational minimum is `A_ab − A_ax (A_xx|_V)⁻¹ A_xb` on any
  subspace `V`, which is symmetric. So `D(0)` without `δf` is a self-consistent second
  derivative of the wrong functional (the restricted minimum is not the minimum), and the
  `2n+1` structure keeps it Hermitian. What Hermiticity tests is the consistency of the
  assembly — that `P^b` and `W^b` carry the same unknowns the operator solved for, and the
  paragraph above still describes a real trap (a `δf` leg in `P^b` without its `ε_n δf_n`
  partner in `W^b` does break it) — but it cannot see whether the diagonal unknowns are present.

The falsifier that can falsify is the value: `D(0)` against a finite difference of `A` itself
(`d²A/du_κα du_κ′β` of the supercell under collective displacements, divided by the cell count),
which depends on none of the response objects. With `δf` the assembly must reproduce it; without
`δf` it must miss it by the curvature the occupation channel carries. Gate 6 (§17.10) is now
that comparison, reported side by side with the two structural identities at round-off, so
that nobody reads their survival as evidence.

#### 17.7 Reduction to §2/§5 at integer filling — BIT-IDENTICAL, by the §2 the bit-identity metric argument

Let `f ∈ {0, f_max}` exactly. Then every active pair has `g = ±f_max`, `Θ_mn = f_max/Δε_mn`,
`δρ = f_max U`, and there are no diagonal unknowns. Compare the two CG loops:

- **Operator.** `(Θ⁻¹ + K̃)δρ = (Δε/f_max)(f_max U) + K̃[f_max U] = Δε U + K̃[δP(U)]` — the same
  floating-point expression, not merely the same value, provided the kernel is applied to the
  same `δP` (it is: `δP(δρ) = Σ w C δρ Cᴴ = Σ w C (g∘U) Cᴴ`).
- **Right-hand side.** Unchanged (`R` does not involve `g`).
- **Metric.** `⟨X,Y⟩_w` on `δρ` equals `f_max · ⟨x,y⟩_g` on `U` when `δρ = f_max u`:
  `Σ w (f_max x)(f_max y) = f_max² Σ w x y` while `⟨x,y⟩_g = f_max Σ w x y`. A uniform factor
  `f_max = 2`, a power of two.
- **Preconditioner.** `z = Θ∘r = (f_max/Δε) r = f_max · (r/Δε)` — the §2 Jacobi step scaled by
  the same power of two, and the sign handling of §2 (`sign(Δε)·max(|Δε|,floor)`) is subsumed
  because `Θ > 0` carries the sign already.
- **CG scalars.** `⟨r,z⟩_w = Σ w r (f_max z_U) = f_max Σ w r z_U = ⟨r,z⟩_g` — Equal, not merely
  proportional; likewise `⟨p, Ap⟩`. So `α_k` and `β_k` are bit-identical and every iterate
  satisfies `δρ = 2·U` bitwise (IEEE-754 scaling by a power of two is exact).

This is the same argument §2 uses for the `inner_product_f` migration, applied to a
different uniform factor. It gives gate 2 (`kT → 0` on a gapped system) as an EXACTNESS claim
rather than a tolerance, and it is why the integer path must be run through the metallic code
and compared with `to_bits()`, not with an epsilon.

#### 17.8 Gate 1 as a structural identity — and the asymmetry the implementation found

Point (a) — "an insulator at 0.05–0.1 eV smearing is already right" — is sharper
than a tolerance once the arithmetic is examined. But the arithmetic is not what the first
draft of this section said it was, and the correction is recorded here rather than quietly
applied, because it changes a number a gate asserts.

**Corrected, when the metallic DFPT unit gates first ran.** The draft claimed that `f`
underflows to exactly `0` above the Fermi level because `scf::fermi_occupations` sets `f = 0`
outright for `y := (ε−μ)/kT ≥ 50`. That routine does — but it is the molecular filling, which
conserves a plain count of states. A metallic Bloch state must use
`scf::weighted_fermi_occupations_with_level`, the only one that conserves `Σ_k w_k Σ_n f`, and
that routine has no cutoff: it evaluates `e^{−y}/(1+e^{−y})` verbatim. The `to_bits()` gate
measured `f = 3.6e-32` where the draft predicted exactly `0`, and `δf = 2.2e-117` where it
predicted an identical zero.

The two sides of the Fermi level are therefore not symmetric:

- **occupied side** — `1 + e^{y}` rounds to `1` for `y ≲ −36.74`, so `f = f_max` and
  the band is then absent from `virtuals := {f < f_max}`, so `f64` prunes this side for us.
  (`Θ_nn` itself is not zero there — it decays like `e^{−|y|}/kT` — and must not be evaluated
  as `σ(1−σ)` with a subtraction; see the addendum to §17.9.)
- **empty side** — nothing rounds. `f` decays smoothly and reaches exactly `0` only at
  `y ≳ 745`, where `e^{−y}` itself underflows.

Left alone, that asymmetry is not a cosmetic defect. `{f > 0}` would contain every band of an
insulator, so the amplitude rectangles would be `nb × nb` rather than `n_occ × n_virt`, and
those spurious pairs would carry `g ~ 1e-32` — hence `U = δρ/g ~ 1e32`, the divergent
parametrisation §17.5 exists to avoid, re-entering through the back door.

**The resolution, and why it is a representation rule and not a clamp.** A pair contributes to
every sum through its weight, and the largest weight any such sum can contain is the bound
(17.11), `f_max/(4kT)`, attained by a Fermi-surface pair. A pair whose `Θ` is below
`ε_mach · f_max/(4kT)` therefore cannot change that sum by more than the rounding of one
retained term. That condition is exactly `σ ≤ ε_mach/4`, and `ε_mach/4 ≈ 5.55e-17` is
`OCCUPATION_RESOLUTION` in the implementation, corresponding to `y ≳ 37.43` — within `0.7 kT`
of where the occupied side rounds on its own. So the two sides are made symmetric by the same
double-precision statement, applied once explicitly where `f64` does not apply it for us.

Crucially, the rule is applied to the index layout only: `occupied := {f > f_max·ε_mach/4}`
and `virtuals := {f < f_max}`, with the diagonal unknowns of (17.15) being
`partial := occupied ∩ virtuals`. The functions `Θ` and `∂f/∂ε` themselves are never truncated
anywhere, so nothing that is actually evaluated is clamped.

With that, in a gapped system whose every band satisfies `|ε_nk − μ| > 37.43 kT`:

- the occupations are bitwise `0` or `f_max` on the sets that matter, and the `occ`/`virt`
  index lists, the block masks of §17.5 and every metric weight `g` are bitwise the integer
  path's;
- `partial` is empty — so there are no diagonal unknowns, `D_F = 0`, `δμ = 0` and `δf = 0` by
  construction rather than by cancellation;
- §17.7 then makes the whole solve bit-identical.

With a gap `G` this needs `G/2 > 37.43 kT`, i.e. **`G > 74.9 kT`** — about `3.7 eV` at
`kT = 0.05 eV` and `7.5 eV` at `0.1 eV`. Below that the identity degrades gracefully and
continuously: the largest occupation defect is `≈ f_max e^{−G/2kT}`, `Θ_max ≈ e^{−G/2kT}/kT`,
and hence `|δf| ≤ Θ_max |δε − δμ|` — exponentially small, and measurable. Gate 1 reports which
of the two regimes the fixture is in and the measured number for that regime; a fixture in the
first regime must be compared with `to_bits()`, because a tolerance there would hide a real
divergence behind a threshold.

**A second, smaller correction from the same run.** `Θ` evaluated at `Δ = 0` through (17.19)
and `−∂f/∂ε` evaluated as `f_max σ(1−σ)/kT` differ by one ulp, because the two expressions
associate their multiplications differently. A `to_bits()` gate on the degenerate limit fails
on that alone. The implementation therefore routes both through a single expression
(`FermiDiracSmearing::ratio_kernel`), so the smooth limit is reached bitwise. This is worth
recording because the temptation is to relax the gate to a tolerance, which would have hidden
any later, real divergence between the two.

#### 17.9 Numerically stable evaluation of `Θ_mn` (the one place a naive transcription fails)

The defining quotient `(f_n − f_m)/(ε_m − ε_n)` loses its leading digits when `|Δε| ≪ kT` —
precisely the near-degenerate Fermi-surface pairs the whole stage exists to handle. With
`y_n = (ε_n(k) − μ)/kT`, `y_m = (ε_m(k+q) − μ)/kT`, `Δ = y_m − y_n`:

    σ(y_n) − σ(y_m) = (e^{y_m} − e^{y_n}) / [(1+e^{y_n})(1+e^{y_m})]
                    = e^{y_n} expm1(Δ) / [(1+e^{y_n})(1+e^{y_m})]
                    = expm1(Δ) · (1 − σ(y_n)) · σ(y_m),

so, dividing by `Δε = kT Δ`,

    Θ_mn = (f_max / kT) · [ expm1(Δ)/Δ ] · (1 − σ(y_n)) · σ(y_m).                  (17.19)

`expm1(Δ)/Δ → 1` as `Δ → 0` (evaluate as exactly `1` at `Δ = 0`), and every factor is `O(1)` for
`|Δ| ≲ 1`, so (17.19) is the smooth limit (17.10) with no branch and no cancellation. It also
makes the limit manifest: at `Δ = 0`, (17.19) is `f_max σ(1−σ)/kT`, which is (17.10).

`expm1(Δ)` overflows for `Δ > 709`, so (17.19) is used for `|Δ| ≤ 1` and the plain quotient
`(f_n − f_m)/(ε_m − ε_n)` for `|Δ| > 1`, where there is no cancellation (the relative
cancellation error of the plain quotient is `≈ ε_mach/|Δ|`). The two branches agree
analytically; the crossover is gated by measuring their relative difference at `|Δ| = 1` over a
sweep of `y_n`, which must be at round-off.

`σ` itself is evaluated without overflow as `σ(y) = 1/(1+e^y)` for `y ≤ 0` and
`e^{−y}/(1+e^{−y})` for `y > 0`.

**Consistency, not recomputation.** In the plain-quotient branch `Θ` is formed from the stored
occupations (the SCF's own `f`), so it is exactly consistent with the metric weight
`g_mn = f_n − f_m` the same code uses. In the `expm1` branch it is formed from the smearing
model at `(ε, μ, kT)`. The two are the same function only if the stored `f` really is
`f_max σ((ε−μ)/kT)` for the stored `μ`, which is asserted once at construction
(`BandBlock::smeared`) with the worst deviation reported, rather than silently refilling.


**Addendum, forced by the crossover gate.** `1 − σ(y_n)` in (17.19) must not be
formed by subtraction. Deep below the Fermi level `σ = 1 − e^{y}` with `e^{y}` at the `1e-14`
level, so `1.0 - sigma` keeps three significant digits and the whole `Θ` inherits that error.
The gate that measures the expm1/quotient crossover for continuity saw a **2.2e-3 relative
jump** from exactly this — not a small effect, and not one a "≈ round-off" tolerance would have
been able to distinguish from a wrong formula. The identity to use is

    1 − σ(y) = e^{y}/(1+e^{y}) = 1/(1+e^{−y}) = σ(−y),

so (17.19) is evaluated as `Θ = (f_max/kT) · [expm1(Δ)/Δ] · σ(−y_n) · σ(y_m)`, with the same
overflow-free logistic on both arguments. The degenerate limit (17.10) is then
`f_max σ(y)σ(−y)/kT`, again with no subtraction — and, because both it and the general case go
through one expression, it is reached bitwise rather than to a tolerance.

This is the second place in this section where the deep-occupied tail, not the Fermi surface,
was the numerically dangerous region. The first was §17.8's asymmetry. Both were found by
gates that asserted an identity to round-off instead of to a tolerance.

#### 17.10 Gates (the order they must close in)

1. **Gapped continuity.** A gapped fixture at `kT > 0` through the metallic path reproduces the
   integer path, in whichever of §17.8's two regimes the fixture is measured to be in: when the
   worst occupation defect against the aufbau filling is exactly `0` (every active pair is a
   saturated pair), `to_bits()` equality of `δρ = f_max·U`, `P^b` and `W^b` and of the CG
   iteration count; otherwise the gaps are bounded by the measured defect (plus round-off)
   times the object's scale, with the ratio reported. Both regimes must be visited. On the
   LiH chain (gap `≈ 3 eV`) `kT = 1e-4 Eh` is saturated and the `0.05`–`0.1 eV` window is
   continuity — §17.8's `G > 74.9 kT` is `3.7`–`7.5 eV` there.
2. **`kT → 0`.** Exact by §17.7, compared bitwise (the saturated regime of gate 1).
3. **`δμ` structure.** `Σ_nk w_k δf_nk = 0` at `q = 0` (measured, not assumed) and `δμ = 0`,
   `δf = 0` at `q ≠ 0` (exactly, see §17.4's note on how); in production, `D(½)` with and
   without the occupation response is bitwise identical. On the metal itself:
   `δμ ≠ 0` for the inversion-breaking displacements (non-vacuity), the per-band identity
   `δf_n/Θ_nn + δε_n = δμ` of (17.15) on the converged `δρ`, the CG diagonal against the closed
   form (17.8), real diagonal unknowns, and `Σ_κ δμ^{(κβ)} = 0` for the acoustic pattern
   (§17.6) — each a measured number with a bar, none imposed.
4. **Identities on a metallic fixture.** `q = 0` ASR, `D(q) = D(q)ᴴ`, `D(−q) = D(q)*` — asserted
   on the raw assembly, never imposed — And `D(0)` against the finite-difference `d²A/dR²` of
   the supercell, which is the only one of the four that depends on the occupation response
   (§17.6, corrected). The complex-phase point is `q = ⅓` on `[3,1,1]` (phases `e^{±2πi/3}`,
   real and imaginary parts both nonzero); `[4,1,1]` at `q = ¼` is refused by the kernel's own
   charge-Hessian Hermiticity bar (`2.8e-11` against `1.9e-1` on the 40-bohr Li supercell, a
   relative `1.5e-10` against the periodic open-shell response's `1e-10`), which is the periodic open-shell response's bar and is not loosened here.
5. **Free-energy consistency.** `−dA/dR` against a finite difference of `A`, at two
   temperatures, because (17.4)'s defect grows with `T`. The force that closes it is the one
   with the Fermi-weighted `W` (§17.2, corrected); the production force is measured alongside
   and, since the fix of `hessian_energy_weighted_density`, asserted to be the same
   number (its Pulay correction at round-off).
6. **The falsifier.** The same metallic fixture with the occupation response disabled must miss
   the finite-difference `d²A/dR²` by a measurable amount while the enabled assembly closes it,
   and the switch must move `D(0)` by a measurable amount. The ASR and Hermiticity are reported
   with the switch off — at round-off, as §17.6 (corrected) predicts — and a future change that
   makes either depend on the switch is a consistency failure, not a falsification. If the
   value does not move, the fixture is not metallic enough (`D_F` too small) and gates 4–5 are
   vacuous — report `D_F` and `max Θ` alongside.
7. **Near-degeneracy.** Report where `min_denominator` used to fire and show `Θ` there is finite
   and bounded by (17.11).
8. **`m = n` off `Γ`.** The slot `(n, n)` of the resonant rectangle at `q ≠ 0` joins band `n`
   at `k+q` to band `n` at `k` and is an ordinary pair: not a diagonal unknown, owned by the sign
   of its `g`, stiffness the pair ratio `Θ_mn` (measured to differ from `Θ_nn` by `O(1)`); at
   `q = 0` the diagonal unknowns are exactly the partial bands and `Θ_nn` is reached bitwise by
   the pair formula. This is the distinction the second metallic DFPT session found mid-fix (the
   occupation rule on a `q = ½` pair put the density image 6% out of the Hermitian sector).

### 18. Conceptual-DFT descriptors in the spin channel: `(N, M)`, the per-spin chemical potentials, and the 2x2 constrained occupation response (serves finite-temperature conceptual-DFT descriptors items 57/65/66/67, design §16.2; built on §17)

This section is the spin sibling of §17. It is written for `src/conceptual/spin.rs` and it is
the derivation design §14 requires before that file exists. §18.10 records what the implementation
then changed in it, because the solve is what settles a derivation.

Everything is molecular and at `Γ` (`w_k = 1`, one k point), restricted or unrestricted, with
**one spin channel per Fermi filler at `f_max = 1`** — the layout
`hessian::metallic::UnrestrictedSmearedState` already carries (its own doc: `N_α` and `N_β`
are each conserved, so there are two particle-number constraints and two multipliers).

#### 18.1 The variables, and where the factors of two land

    N := N_α + N_β,      M := N_α − N_β,                                          (18.1)
    N_α = (N + M)/2,     N_β = (N − M)/2.

**`M`, not `M/2` and not `S_z`.** Part of the literature writes the spin variable as
`N_S = (N_α − N_β)/2 = S_z`; every second derivative below would then be four times larger and
`η_NS` twice. The convention is fixed here and is stated on the returned type, because a `μ_S`
compared against a source using `S_z` is off by exactly two and nothing in a sum rule would
notice.

`A` is the Mermin free energy of §17.1, so per channel (§17.1's (17.2), applied to each
separately conserved count)

    μ_σ := ∂A/∂N_σ = the Fermi level of channel σ,     σ ∈ {α, β}.                (18.2)

Chain rule with (18.1):

    μ_N := ∂A/∂N |_M = (μ_α + μ_β)/2                     item 51 in the (N,M) frame   (18.3)
    μ_S := ∂A/∂M |_N = (μ_α − μ_β)/2                     item 65                      (18.4)

#### 18.2 The second derivatives, and the Maxwell relation that is item 67

Write the per-spin Hessian of `A` in the particle numbers

    H_στ := ∂μ_σ/∂N_τ = ∂²A/∂N_σ ∂N_τ,                                            (18.5)

then, again by (18.1),

    η_NN := ∂²A/∂N² |_M   = ¼ (H_αα + H_αβ + H_βα + H_ββ)                          (18.6)
    η_SS := ∂²A/∂M² |_N   = ¼ (H_αα − H_αβ − H_βα + H_ββ)     item 66              (18.7)
    ∂/∂N (∂A/∂M)          = ¼ (H_αα + H_αβ − H_βα − H_ββ)                          (18.8a)
    ∂/∂M (∂A/∂N)          = ¼ (H_αα − H_αβ + H_βα − H_ββ)                          (18.8b)

**(18.8a) and (18.8b) are the same number if and only if `H_αβ = H_βα`**, and their difference
is exactly `½(H_βα − H_αβ)`. Item 67 is therefore a Maxwell relation with a built-in
falsification channel: the implementation forms `η_NS` both ways, from two independent solves
(a charge perturbation `δN = (½, ½)` read for `δμ_S`, and a spin perturbation `δN = (½, −½)`
read for `δμ_N`), and asserts the agreement. It never symmetrises `H`.

    η_NS := ¼ (H_αα − H_ββ)      when the assertion holds.    item 67              (18.9)

#### 18.3 The independent-particle degeneracy `η_SS = η_NN`, and why the kernel is not optional

With frozen orbitals (`δε ≡ 0`) each channel fills independently, `N_σ(μ_σ) = Σ_n f(ε^σ_n; μ_σ)`,
so `∂N_σ/∂μ_τ = δ_στ D_σ` with `D_σ := Σ_n Θ^σ_n` (§17.4's (17.8) at `f_max = 1`), hence
`H = diag(1/D_α, 1/D_β)` and

    η_NN = η_SS = ¼(1/D_α + 1/D_β),        η_NS = ¼(1/D_α − 1/D_β).                (18.10)

**At the independent-particle level the spin hardness is the charge hardness.** That is a true
statement about that level of theory and not a sufficient deliverable for item 66: it would ship a
charge hardness under a spin label, which is precisely what
`conceptual::spin_conceptual_descriptors`'s deferral text warned against. Everything that makes
`η_SS ≠ η_NN` lives in the OFF-DIAGONAL of `H`, i.e. in the kernel `K^στ` — which is why the design notes
§16.2's finite-temperature conceptual-DFT descriptors entry says these descriptors are "the same objects in the triplet channel of §9.1,
**whose kernel already exists**", and why the design notes's own sentence for the charge hardness is "one
charge-response solve (a Z-vector with the particle-number right-hand side)" rather than
`1/D_F`. (18.10) is retained and reported by the implementation as the independent-particle
limit, so that (a) the shipped `conceptual::grand_canonical` route is reproducible from the spin
report and (b) the coupled numbers have a known-wrong sibling to be separated from.

#### 18.4 The constrained system: two constraints, two multipliers, one coupled kernel

Perturb the counts by `(δN_α, δN_β)` at fixed geometry. The perturbation does not move the
basis, so `S^(a) = 0` and §17.3's (17.5) reduces to

    δε^σ_n = [ (C^σ)ᵀ δF^σ C^σ ]_nn ,     (δF^α, δF^β) = K[δP^α, δP^β],           (18.11)

with `K` the crate's own coupled UHF kernel (`hessian::cpscf_uhf::ucphf_analytic_kernel_apply`,
linearised at the converged `(P_α, P_β)` — for a restricted reference at `(P/2, P/2)`, which is
design §9.1's triplet route). §17.4's (17.8) at `f_max = 1`, per channel:

    δf^σ_n = Θ^σ_n ( δμ_σ − δε^σ_n ),    Θ^σ_n = −∂f/∂ε|_{ε^σ_n} ≥ 0,             (18.12)
    δP^σ   = Σ_n δf^σ_n C^σ_n (C^σ_n)ᵀ,                                            (18.13)
    Σ_n δf^σ_n = δN_σ            for EACH σ — two constraints, two multipliers.    (18.14)

Restricting `δP` to the band-DIAGONAL (18.13) is the same restriction the shipped
grand-canonical charge route makes; §18.6 states what it costs.

Substituting (18.11)+(18.13) into (18.12) and collecting on the composite index `(σ, n)`:

    ( Θ⁻¹ + G ) δf = δμ ⊗ 1,   G_{(σn),(τm)} := [ (C^σ)ᵀ K^σ[ |τm><τm| ] C^σ ]_nn, (18.15)

where `|τm><τm|` means the rank-one AO density `C^τ_m (C^τ_m)ᵀ` placed in channel `τ` with the
other channel zero, and `(δμ ⊗ 1)_{(σn)} = δμ_σ`. `G` is the band-space representation of the
second functional derivative of `A`, so `G_{(σn),(τm)} = G_{(τm),(σn)}`; the implementation
builds every column by a separate kernel application and every row by a separate MO projection,
and measures the asymmetry instead of imposing it.

Because (18.15) is linear in `δμ`, define the two response vectors

    v^τ := (Θ⁻¹ + G)⁻¹ 1_τ ,        1_τ = the indicator of block τ,                (18.16)
    S_στ := Σ_{n∈σ} v^τ_{σn} = 1_σᵀ (Θ⁻¹ + G)⁻¹ 1_τ = ∂N_σ/∂μ_τ ,                  (18.17)
    H = S⁻¹ .                                                                       (18.18)

`S` inherits `G`'s symmetry, so the `H_αβ = H_βα` of §18.2 is `G`'s symmetry travelling through
a 2x2 inverse, and asserting the Maxwell relation on `η_NS` asserts it.

**Conditioning.** `Θ^σ_n` spans ~180 decades on a gapped molecule (§17's water measurement), so
`Θ⁻¹` is never formed. (18.15) is solved in the equivalent, well-scaled form

    ( I + Θ G ) δf = Θ (δμ ⊗ 1),                                                    (18.19)

whose diagonal is one and whose off-diagonal is bounded by `max Θ · max|G| ≤ |G|/(4kT)` by
(17.11). A band with `Θ^σ_n = 0` gets `δf = 0` from its own row of (18.19) with no division, and
its column never has to be built — that is what bounds the number of kernel applications.

#### 18.5 The four condensed Fukui objects (item 57's spin half), and their exact sum rules

`δf` from (18.19) at a given `(δN_α, δN_β)` gives `δP^σ` by (18.13); condense with the SCF's own
overlap (design §16.2b's ONE-metric rule, `conceptual::AtomPartition`) into
`p^σ_A = Σ_n δf^σ_n q^{σn}_A` with `Σ_A q^{σn}_A = [(C^σ)ᵀ S C^σ]_nn = 1` exactly. Then

    f^{ρN}_A := ∂ρ_A/∂N |_M   from δN = (½,  ½), read as p^α_A + p^β_A ;   Σ_A = 1  (18.20)
    f^{mN}_A := ∂m_A/∂N |_M   from the SAME solve, read as p^α_A − p^β_A ; Σ_A = 0  (18.21)
    f^{ρM}_A := ∂ρ_A/∂M |_N   from δN = (½, −½), read as p^α_A + p^β_A ;   Σ_A = 0  (18.22)
    f^{mM}_A := ∂m_A/∂M |_N   from the SAME solve, read as p^α_A − p^β_A ; Σ_A = 1  (18.23)

The four sum rules follow from `Σ_A q = 1` and (18.14) alone: `Σ_A (p^α ± p^β) = δN_α ± δN_β`.
They are exact in the SCF's own metric and are measured, never imposed — the spin analogue of
the charge module's `Σ_A f_A = 1`, and the same argument (design §16.2b).

**(18.21) and (18.22) are different objects.** `m_A = ∂A/∂h_A` and `ρ_A = ∂A/∂v_A` are conjugate
to different fields, so `∂m_A/∂N` and `∂ρ_A/∂M` are two different mixed second derivatives and
there is no Maxwell relation between them; only their sums coincide (both zero). They become
equal only in the independent-particle limit (18.10), where `v^τ_{σn} = Θ^σ_n δ_στ` makes both
`½(D_α-normalised α density − D_β-normalised β density)`. Asserting their equality in general
would be asserting a wrong identity; asserting it in the kernel-free limit is a real check, and
that is the one the gates make.

**On a closed-shell reference every spin object here is identically zero** (the two channels are
the same matrices), so `μ_S = 0`, `η_NS = 0`, `f^{mN} = f^{ρM} = 0`. A closed-shell fixture
therefore proves nothing about this section, and every gate runs on an open shell and asserts
that the fixture is one.

#### 18.6 What this is not: the occupied–virtual relaxation

(18.13) keeps only the band-diagonal part of `δP`. The full first-order density also carries the
occ–virt block `δρ_mn = Θ_mn U_mn` of §17.5's (17.12), which feeds back into `δε` through the
same `K`. Keeping it is the complete Z-vector solve design §16.2 names for the charge hardness and
is a strictly larger object; it is not in this section. The consequence is stated on the result
type: `H` here is the **occupation-channel** Hessian, exact within (18.13) and an approximation
to `∂²A/∂N_σ∂N_τ`. It is bracketed on both sides by numbers the implementation also returns —
the independent-particle limit (18.10) below it and the integer-step finite difference of §18.7
(which carries relaxation, kernel and everything else) above it — so the size of the omission is
a measurement rather than a claim.

#### 18.7 The integer `(N, M)` lattice: what a finite difference can and cannot reach

`N` and `M` have the same parity (`N_α`, `N_β` are integers), so the reachable states form a
face-centred lattice and **there is no `ΔN = ±1` step at fixed `M`**. Consequences, all forced:

* `μ_S` and `η_SS` use the `ΔM = ±2` column at fixed `N` (multiplicity `|M ± 2| + 1`):

      μ_S = [A(M+2) − A(M−2)] / 4 ,   η_SS = [A(M+2) − 2A(M) + A(M−2)] / 4 .        (18.24)

  Spin symmetry `A(M) = A(−M)` is what makes `M − 2` reachable from a doublet (`M = 1 → −1`,
  the same determinant) and from a singlet (`M = 0 → ∓2`, one triplet); the implementation runs
  multiplicity `|M'| + 1` and relies on that symmetry explicitly.
* `η_NS` uses the four `(N ± 1, M ± 1)` corners, the smallest closed mixed stencil the lattice
  has:

      η_NS = [A(+,+) − A(+,−) − A(−,+) + A(−,−)] / 4 .                              (18.25)

* the four condensed objects come from the same four corners, with `p_A` the Mulliken charge
  population and `m_A` the Mulliken spin population of each corner:

      f^{ρN} = [p(+,+) + p(+,−) − p(−,+) − p(−,−)]/4 ,  Σ_A = [(N+1)+(N+1)−(N−1)−(N−1)]/4 = 1
      f^{mN} = [m(+,+) + m(+,−) − m(−,+) − m(−,−)]/4 ,  Σ_A = [(M+1)+(M−1)−(M+1)−(M−1)]/4 = 0
      f^{ρM} = [p(+,+) − p(+,−) + p(−,+) − p(−,−)]/4 ,  Σ_A = 0
      f^{mM} = [m(+,+) − m(+,−) + m(−,+) − m(−,−)]/4 ,  Σ_A = 1                     (18.26)

  — the same four values (18.20)–(18.23) require, from an entirely different construction.
* **`η_NN` is not reachable** on this route: the stencil has two `N` values and no fixed-`M`
  second difference. It is reported as absent, not as the contaminated combination
  `η_NN + η_SS` the four corners would give. The Parr–Pearson `η` of
  `conceptual::finite_difference` is a different convention again — its ions are ground states,
  so `M` follows `N` and that `η` is `∂²A/∂N_α²`, not `∂²A/∂N²|_M`.

#### 18.8 The `kT → 0` (frozen-orbital) route: a kink, not a curvature

At `kT = 0` on a gapped state `A(N_α, N_β)` is piecewise linear with a kink at every integer, so
`∂²A/∂N_σ²` does not exist and `1/D_σ` diverges (§17.4's third bullet, and the reason
`conceptual::grand_canonical` refuses below `FERMI_DOS_FLOOR`). Everything at `kT = 0` is
therefore a finite difference with a stated step, exactly as Parr–Pearson's `η = IP − EA` is.
With `ε^σ_H`, `ε^σ_L` the channel's frontier pair and `g_σ := ε^σ_L − ε^σ_H`, differencing the
frozen-orbital `A` at unit steps in the named variable:

    μ_α = (ε^α_H + ε^α_L)/2,  μ_β = (ε^β_H + ε^β_L)/2 ;  μ_N, μ_S by (18.3)/(18.4)  (18.27)
    η_NN = A(N+1,M) − 2A(N,M) + A(N−1,M) = ½ (g_α + g_β)      [δN_σ = ±½ each]       (18.28)
    η_SS = A(N,M+1) − 2A(N,M) + A(N,M−1) = ½ (g_α + g_β)      [δN_α = ±½, δN_β = ∓½] (18.29)
    η_NS = [A(+,+) − A(+,−) − A(−,+) + A(−,−)]/4 = ¼ (g_α − g_β)  [whole electrons]  (18.30)

The `½` of (18.28)/(18.29) against the `¼` of (18.30) is not an inconsistency: a unit step in
`N` or in `M` moves each channel by a half electron, while the mixed stencil moves a whole
electron in one channel, and a kinked `A` is step-dependent by construction. `η_SS = η_NN` here
is (18.10) again — the frozen-orbital route has no off-diagonal `H` at all — and the two are
asserted equal rather than reported as independent numbers.

The condensed objects follow the same `δN_σ` bookkeeping with the `kT → 0` limit of the `Θ`
weight, `Θ^σ_n/D_σ → ½(δ_{n,H} + δ_{n,L})` (the charge module's route-3 doc derives this):

    f^σ_A := ½ ( q^{σ,H}_A + q^{σ,L}_A ),    Σ_A f^σ_A = 1 exactly,                  (18.31)
    f^{ρN} = ½(f^α + f^β),  f^{mN} = ½(f^α − f^β),  f^{ρM} = ½(f^α − f^β),  f^{mM} = ½(f^α + f^β).

`f^{mN} = f^{ρM}` and `f^{ρN} = f^{mM}` exactly here — the independent-particle degeneracy of
§18.5 — and that pair of identities is what the frozen-orbital gate asserts. It is a property of
the route and does not hold at `kT > 0` with the kernel on; conflating the two is the mistake
this section exists to prevent.

#### 18.9 Gates (the order they close in), and the one accurate negative

1. **Sum rules, measured.** (18.20)–(18.23) and (18.26): `Σ_A` of the four condensed vectors
   must be `1, 0, 0, 1`. Exact in the SCF's own metric; never normalised.
2. **Non-vacuity.** Every gate first asserts the fixture is open shell and that the object under
   test is resolvably nonzero (`|μ_S|`, `|η_NS|`, `max_A |f^{mN}_A|`), because §18.5's
   closed-shell zeros satisfy every identity above.
3. **The Maxwell relation (18.8).** `η_NS` built twice from two separate solves, asserted equal.
4. **The independent-particle limit.** With the kernel switched off, `η_SS` must equal `η_NN` to
   round-off (18.10), and on a closed-shell fixture `η_NN` must equal `1/D_F` of the restricted
   grand-canonical charge route — two independently written code paths meeting at an exact
   identity.
5. **The falsifier.** The kernel-free variant is KNOWN-WRONG for a coupled system, on purpose
   (§18.3). The gate asserts both the coupled value and the size of the deviation the kernel-free
   variant produces, in the style of metallic DFPT's §17.10 gate 6. If the deviation is not resolvable the
   fixture is not polarised enough and gates 1–4 are vacuous — report `D_α`, `D_β` and `max|G|`
   alongside.
6. **Richardson-arbitrated finite difference, in `μ`.** The step-halved central difference of
   `N_σ(μ + h e_τ)` against `S_στ` of (18.17), with the design §15(b) ratio in `[3.5, 4.5]`. The
   finite-difference reference solves the nonlinear frozen-orbital self-consistency (refill with
   the true Fermi function at the levels the exact AO kernel produces) and therefore shares no
   code with (18.15)–(18.19): it does not use `G`, the linearisation, the dense solve or the 2x2
   inverse.
   **Why `μ` and not `N` or `M`.** §18.7: the crate has no fractional-electron SCF, so `N` and
   `M` admit no step to halve and a Richardson ratio in them is not constructible — an accurate
   negative, recorded rather than worked around. `S = ∂N/∂μ` is the inverse of the requested
   `∂μ/∂N`, so the gate constrains the same object; the integer-step differences of §18.7 stay
   as the design §15(a) cross gate, never deleted.
7. **The `kT → 0` limit.** The grand-canonical condensed vectors against the frozen-orbital ones
   (18.31) as `kT` falls, measuring the approach rather than asserting equality at finite `kT`
   (§18.8), and not for the hardnesses, which diverge (§18.8's first sentence).

#### 18.10 What the implementation changed in this section

*(written after `src/conceptual/spin.rs` ran. design §14's rule is write it, implement
it, then let the implementation check what was written — the periodic open-shell response is the documented case where an error
in a theory section survived until a real solve.)*

1. **(18.28)/(18.29)'s factor was wrong in the first draft, and the frozen-orbital route found
   it.** The draft carried the second derivatives over from (18.6)/(18.7) as
   `η_NN = ¼(H_αα + … )` with `H_σσ := g_σ`, giving `η_NN = ½ g` on a closed shell — half the
   `η = ε_LUMO − ε_HOMO` the shipped `conceptual::frozen_orbital` route returns for the same
   state. The resolution is §18.8's first paragraph: at `kT = 0` there is no `H` to put in
   (18.6), because `A` has a kink and not a curvature, and a kink's second difference scales as
   `1/h` rather than `1/h²`. Writing every `kT = 0` quantity as an explicit unit-step difference
   of the frozen-orbital `A` (as Parr–Pearson do) gives (18.28)–(18.30) and reproduces the
   shipped charge route exactly on a closed shell. **The `½` versus `¼` in (18.28)–(18.30) is the
   surviving fingerprint of that correction**, and the gate that pins it is
   `the_frozen_orbital_spin_route_reproduces_the_charge_hardness_on_a_closed_shell`.
2. **The Parr–Pearson `η` of the shipped charge routes is not `η_NN`.** Its ions are ground
   states, so `M` follows `N` and the second difference is `∂²A/∂N_α²` (`= g` on a closed shell,
   the frontier gap) rather than `∂²A/∂N²|_M` (`= ½(g_α + g_β)`, also `g` on a closed shell only
   because both channels share the gap). The two conventions agree numerically on a closed shell
   and diverge on an open one; this is recorded in §18.7's last bullet and on the result type,
   because a reader comparing the spin report's `η_NN` with `ConceptualDftReport::hardness` on a
   radical will otherwise find a discrepancy and think one of them is broken.
3. **`∂m_A/∂N = ∂ρ_A/∂M` is not a Maxwell relation.** The draft listed it among the identities
   to assert. It is true only at the independent-particle level, where it is (18.10)'s degeneracy
   again; with the kernel on it is false by an amount the gate now measures and reports rather
   than asserts to zero. §18.5's third paragraph is the corrected statement. The genuine Maxwell
   relation in this section is (18.8), and it is on `η_NS` alone.

### 19. Proper piezoelectric response from reduced Berry phases, and the AES atomic-dipole leg (serves the piezoelectric response; builds on §8 CONV-POS and §12 tin-foil)

#### 19.1 The three legs, and why they are not the same kind of object

`dfpt::berry::BerryPolarization` reports

```text
  P = P^el (Berry phase, defined MODULO a quantum)
    + P^ion = (1/V) Σ_A Z_A τ_A            (same quantum)
    + P^AES = (1/V) Σ_A μ_A                (a Cartesian dipole density, NO quantum)
```

`P^el + P^ion` is the modern-theory polarization. `P^AES` is the AES on-site
multipole channel: a sum of localized moments, bulk-well-defined, with no
branch. Writing the first two through reduced coordinates `s_{Aa}` and the
electronic string phase `φ^el_a`,

```text
  φ_a = φ^el_a + 2π Σ_A Z_A s_{Aa},        P^el + P^ion = (e/V) Σ_a (a_a/2π) φ_a .   (19.1)
```

The quantum is exactly `2π` **in φ**, and `2π` does not deform with the cell.
That is the whole reason the strain derivative is taken on `φ`.

#### 19.2 The convective term: what a deformation moves without transporting charge

Let `r → (1+ε)r`, so `δr_α = δε_{αj} r_j`. The sample dipole
`D_α = V P_α = Σ_q q r_α` changes by

```text
  δD_α = Σ_q q δr_α = δε_{αj} Σ_q q r_j = δε_{αj} D_j ,     (19.2)
```

purely because the charges were carried along — no current flowed. With
`∂V/∂ε_ij = V δ_ij`,

```text
  ∂P_α/∂ε_ij |_convective = δ_{αi} P_j − δ_ij P_α .          (19.3)
```

The *proper* piezoelectric constant is the one defined by the current, so it is
the total (improper) derivative with (19.3) removed:

```text
  e^proper_{α,ij} = e^improper_{α,ij} + δ_ij P_α − δ_{αi} P_j .     (19.4)
```

For a symmetric strain only the `(ij)`-symmetric part is probed, so the form
that actually applies is

```text
  e^proper_{α,ij} = e^improper_{α,ij} + δ_ij P_α − ½(δ_{αi} P_j + δ_{αj} P_i) .  (19.5)
```

**(19.5) vanishes identically when `P = 0`.** That is the numerical pin: the
two tensors must coincide on a crystal with no spontaneous polarization and
differ by exactly (19.5) on one that has it. A route that silently computes the
improper tensor passes every symmetry gate, so this difference — not a
citation — is what fixes the convention.

#### 19.3 Differentiating the phase alone gives the proper tensor

Differentiate (19.1) in full, using `∂a_{a,α}/∂ε_ij = δ_{αi} a_{a,j}` and
`∂(1/V)/∂ε_ij = −δ_ij/V`:

```text
  ∂P_α/∂ε_ij = (e/2π) Σ_a [ δ_{αi} a_{a,j}/V − δ_ij a_{a,α}/V ] φ_a
             + (e/V) Σ_a (a_{a,α}/2π) ∂φ_a/∂ε_ij
             = [ δ_{αi} P_j − δ_ij P_α ] + (e/V) Σ_a (a_{a,α}/2π) ∂φ_a/∂ε_ij .
```

The bracket is exactly (19.3). So by (19.4),

```text
  e^proper_{α,ij} = (e/V₀) Σ_a (a_{a,α}(0)/2π) · ∂φ_a/∂ε_ij .      (19.6)
```

**The implementation rule, derived rather than cited: hold `a_a` and `V` at the
Unstrained cell and differentiate only `φ`.** Differentiating the prefactor as
well reinstates the convective term and yields the improper response.

#### 19.4 Clamped ion, and the ionic phase

"Clamped ion" means fixed reduced coordinates — the atoms follow the strain
affinely, which is exactly what `elastic::strained_molecule` produces
(`r → (1+ε)r`). Then `s_{Aa}` is strain-independent, so from (19.1)

```text
  ∂φ^ion_a/∂ε = 0 ,        ∂φ_a/∂ε_ij = ∂φ^el_a/∂ε_ij .      (19.7)
```

The ions re-enter only through the internal relaxation of §19.6. (19.7) is a
consistency check to assert, not a fact to lean on silently.

#### 19.5 The AES leg, resolved: it is the same structure in lattice coordinates

An atomic dipole is a vector attached to an atom, so under `r → (1+ε)r` it
transforms as `μ_α → μ_α + ε_{αj} μ_j` — the same law as (19.2). Hence
`P^AES` carries its own convective term of exactly the form (19.3), with `P`
replaced by `P^AES`. There is therefore no mixing between the legs, and the
question of §19.4's earlier draft is answered: **the proper total is the proper
phase leg plus the proper AES leg, each obtained the same way.**

Concretely, expand each atomic dipole in the lattice basis,
`μ_{A,α} = Σ_a c_{A,a} a_{a,α}`, so that

```text
  P^AES = (1/V) Σ_a ( Σ_A c_{A,a} ) a_{a,α} ,          (19.8)
```

which is (19.1) with `Σ_A c_{A,a}` in the role of `φ_a/2π`. The same algebra as
§19.3 then gives

```text
  e^AES,proper_{α,ij} = (1/V₀) Σ_a a_{a,α}(0) · ∂( Σ_A c_{A,a} )/∂ε_ij .  (19.9)
```

**Equivalent and simpler in practice**: take the ordinary Cartesian derivative
of the total `P` and subtract (19.5) once. That is algebraically identical and
has the advantage that the proper−improper difference becomes an explicitly
REPORTABLE number, which is what makes the pin in §19.2 a measurement instead
of a claim.

**Non-vacuity requirement**: report the AES leg beside the phase leg, never
only their sum. A route that drops it satisfies `Σ_κ Z*_κ = 0` and `e ≡ 0` in
a centrosymmetric crystal all the same — the same shape as the reference
implementation's record that the acoustic sum rule holds exactly even in an
implementation with no electronic response at all.

#### 19.6 Relaxed ion

At internal force balance `Φ u + Λ v = 0`, so `∂u/∂v = −Φ⁺Λ` with `Φ⁺` the
ACOUSTIC-PROJECTED pseudo-inverse (`internal_strain::projected_pseudo_inverse`
— the same call the relaxed-ion elastic constants make; a second private
inversion is where a silent difference would hide). With
`Z*_{κ,αβ} = ∂(V P_α)/∂u_{κβ}` in electrons (`dfpt::field::BornCharges`),

```text
  e^rel_{α,I} = e^clamped_{α,I} + (1/V₀) Σ_{κβ} Z*_{κ,αβ} (−Φ⁺Λ)_{3κ+β, I} ,
  d = e · C⁻¹        (relaxed e with relaxed C; the result type says which).
```

`Λ` carries its own `StrainBasis` and `MixedDerivativeFrame` (`CONV-VOIGT`,
`CONV-FRAME`); the Berry strain probes must be seeded through the same basis,
since `C₄₄` moves by a factor of 2–4 between the two conventions.

#### 19.7 Gates

- a centrosymmetric crystal has `e ≡ 0` — the cheapest falsifier, and it
  catches a sign or a frame error immediately;
- proper vs improper: identical on a non-polar fixture, different by exactly
  (19.5) on a polar one, with the difference reported;
- `∂φ^ion/∂ε = 0` at fixed reduced coordinates (19.7);
- the AES leg reported separately and resolvably non-zero on a polar fixture;
- non-vacuity of the relaxed correction: `e^rel − e^clamped` above the FD
  floor on a fixture where the ions actually move. **NaCl is the wrong fixture
  for that** (every atom on an inversion centre ⇒ `Λ ≡ 0` ⇒ relaxed ==
  clamped), which is the trap the `Z_model` work already hit; keep a rocksalt
  leg as the `Λ ≡ 0` control;
- Richardson `[3.5, 4.5]` on the strain FD of `φ`;
- `d·C = e` recomputed from the two independently produced tensors.

### 20. The excited-state analytic Hessian (TDA, closed-shell singlet) — first-order responses of every Lagrangian variable, the Z-adjoint interchange, and the density-Jet frozen legs (serves design §10 (the excited-state Hessian); built on §1, §3, §4 and the generic frozen-energy engine density-Jet functional)

#### 20.1 The Lagrangian and the gradient the crate already computes

Orbitals `C(R) = C⁰(1 + U(R))` in the parallel-transport gauge of §3
(`U_oo = −½𝔰_oo`, `U_vv = −½𝔰_vv`, `U_vo` from CPHF, `U_ov = −𝔰_ov −
U_voᵀ`); `F̃ := CᵀF(P; R)C` (= `ε` at the reference point, not at a displaced
one — the transported orbitals are not canonical there). The TDA operator on
the `vo` amplitudes,

```text
  (𝒜[C; R] V)_ai = [F̃_vv V − V F̃_oo]_ai + [C_vᵀ 𝒦[D_c(V)] C_o]_ai,     D_c(V) = c·Sym(C_v V C_oᵀ),   (20.1)
```

(`c`, `𝒦` = the convention of `response::tda::tda_sigma`; at the reference
point `F̃_vv V − V F̃_oo = Δε ∘ V`), has the root `𝒜X = ωX`, `XᵀX = 1`.
The excited-state Lagrangian of `response::gradient` (Furche–Ahlrichs),

```text
  L(X, Z, W, C; R) = Xᵀ𝒜[C;R]X − ω(XᵀX − 1) + Σ_ai Z_ai F̃_ai[C;R] − Σ_pq W_pq (S̃_pq[C;R] − δ_pq),   (20.2)
```

is stationary in `X` (the eigenproblem), in `Z` (Brillouin), in `W`
(orthonormality) and in `C` (this defines `Z` and `W`: the Z-vector
equation `(A+B)Z = −Q/2` and `W = ½Sym(CᵀG_C)` of the module header). Its
total first derivative is its explicit one,

```text
  dω/dR_a = G_a := ⟨T + 2Z_s, F_R,a⟩ − ⟨W_ao, S_R,a⟩ + c_R,a,                                   (20.3)
  T = T(X) (quadratic in X: T_vv = ½XXᵀ, T_oo = −½XᵀX),  Z_s = Sym(C_v Z C_oᵀ),  D_s = Sym(C_v X C_oᵀ),
  c_R,a = ∂c_ω/∂R_a |_{P, D_s},   c_ω := ⟨D_s, 𝒦[D_s]⟩ = κ⟨D_s, K[D_s]⟩     (K = ∂²E/∂P² the SCC kernel; κ = 2 for the
                                                                       singlet, 𝒦^S = 2K; kernel_geometry::coupling_geometry_gradient),
```

and `E_I = E_0 + ω` with `E_0` the ground-state energy. Everything below is
about `d²ω/dR_a dR_b`; the excited-state Hessian is that plus the
ground-state analytic Hessian.

The block Davidson driver checks small residuals before accepting the
lowest roots of the TDA or squared Casida operator. An early convergence in
the initial guess span, or later convergence to roundoff while the span is
incomplete, can leave lower eigenpairs in its orthogonal complement. In these
cases the driver assembles the full symmetric operator, reusing known
coordinate columns, and checks the selected eigenpairs against the original
operator columns. Ordinary Davidson convergence after expansion still
uses the requested Ritz residual. See Davidson,
[J. Comput. Phys. 17, 87–94 (1975)](https://doi.org/10.1016/0021-9991(75)90065-0)
and Cullum and Willoughby,
[Block Lanczos Procedures for Real Symmetric Matrices](https://doi.org/10.1137/1.9780898719192.ch7).

For an isolated root the Hessian resolves the adjacent Ritz eigenvalues even
when the caller requests a one-state spectrum. The separation test uses the
Hermitian eigenvalue residual, in excitation energy for TDA and in squared
excitation energy for the Casida RPA operator.

For a numerically resolved doublet at the bottom of the restricted TDA
spectrum, let `U` span the doublet, `P = U Uᵀ` and `Q = I − P`. In a
transported orbital basis the first-order operators are `Uᵀ𝒜_a U`.
The energy-ordered lowest root has a Cartesian gradient only when these
operators are scalar on the doublet. The second-order operators are

```text
   H_ab = Uᵀ[ 𝒜_ab + 𝒜_a Q(ωI − 𝒜)⁻¹Q 𝒜_b
                       + 𝒜_b Q(ωI − 𝒜)⁻¹Q 𝒜_a ]U .
```

The inverse acts on the complement. The analytic Lagrangian with that
complement gives the diagonal quadratic forms for any vector in the doublet.
The forms for `U_0`, `U_1` and `(U_0+U_1)/√2` recover each operator by
polarization, with the same orbital and kernel response as for an isolated
root. The scalar Hessian is returned when one common branch basis diagonalizes
the curvature operators and the difference of the two branch Hessians is
semidefinite, so the same branch minimizes them in all directions. A first-order
splitting, a direction-dependent branch switch or failure to certify a common
basis raises an error. The matrix-valued reduction for higher multiplicities,
higher root manifolds, unrestricted TDA and RPA is outside this route.

This is the finite-dimensional self-adjoint reduction of Rellich and Kato
(Kato, *Perturbation Theory for Linear Operators*, Ch. II,
[doi:10.1007/978-3-642-66282-9](https://doi.org/10.1007/978-3-642-66282-9)).

#### 20.2 The second derivative: explicit part plus the first-order response of every variable

`G_a` is a function of `(X, Z, C; R)` once `W = W(X, Z, C; R)` is
substituted by its closed form (`W` is linear in `Z` and quadratic in `X`;
its `C` and explicit `R` dependence enter through `F`, `𝒦[·]`, `g[·,·]`).
Differentiating (20.3) totally along `R_b`:

```text
  d²ω/dR_a dR_b = ∂_b G_a |_{X,Z,C}  +  G_{a,X}[X^b]  +  G_{a,C}[C^b]  +  G_{a,Z}[Z^b],           (20.4)
  X^b = dX/dR_b,   C^b = C U^b (the Hessian's CPHF rotation, every block),   Z^b = dZ/dR_b.
```

Only FIRST-order responses appear (2n+1 for a second derivative of a
Lagrangian stationary in every variable), and `Z^b` is never formed
(§20.5). The four pieces:

**(a) Explicit, `∂_b G_a` at fixed `(X, Z, C)` — hence fixed `T, Z_s, D_s, W_ao, P`.**
All three are Taylor coefficients of one density-Jet frozen functional per
pair (the generic frozen-energy engine, `strain_frozen::on_seed_with_density`) gathered with the
weighted density `W_ao` (`gather_with_weighted`) and seeded over
`(t_a, t_b, s, u)` with `P(s, u) = P + s·Y + u·D_s`, `Y := T + 2Z_s`:

```text
  ⟨Y, F^{(ab)}_frozen⟩      = [t_a t_b s]          (the s¹ coefficient of the frozen energy's (a,b) derivative)
  ∂_a∂_b c_ω |_{P, D_s}      = κ·2·[t_a t_b u²]       (u² of the same Jet; κ is pinned at the value slot, c_ω = κ·2·[u²],
                                                    checked against the production ⟨D_s, 𝒦[D_s]⟩ before any derivative is read)
  −Tr(W_ao S^{(ab)})         = the `overlap.pulay` sector's [t_a t_b]        (the constraint leg reads W, not P)   (20.5)
```

plus the explicit geometry derivative of the `W`-term, `−⟨∂_bW|_{X,Z,C}, 𝔰^a⟩`
(§20.4 (e)). Nothing of the value slot `[t_a t_b]` of the energy sectors
belongs here (that is the ground-state frozen Hessian); the value slot is
read off the same Jet and discarded. One `Jet<4, 4, 70>` per unordered
pair — the cost structure of the analytic cubic force constants.

**(b) The orbital response, `G_{a,C}[C^b]`.** Under `C → C(1 + U^b)` at
fixed MO quantities, every AO object rotates, `δ_b Y_ao = C(U^b Ỹ + Ỹ U^{bᵀ})Cᵀ`
for `Y ∈ {T, Z_s, D_s}` (`Ỹ` = the full-MO embedding), and the base density
moves by `P^b = C(U^b f + f U^{bᵀ})Cᵀ`. The frozen Fock geometry depends on
`P` through the descriptors, `∂F_R,a/∂P[P^b] = F^{(a)}_P[P^b]`, and the
coupling term depends on `P` and on `D_s`:

```text
  G_{a,C}[C^b] = ⟨δ_b(T + 2Z_s), F_R,a⟩ + ⟨T + 2Z_s, F^{(a)}_P[P^b]⟩ − ⟨W_C[U^b] + W_P[P^b], 𝔰^a⟩
               + 2B_a(δ_b D_s, D_s) + ∂c_R,a/∂P[P^b].                                               (20.6)
  B_a(X, Y) := ∂_a⟨X, 𝒦[Y]⟩ |_{P,X,Y}   (kernel_geometry::coupling_geometry_bilinear, every a at once; B_a(D_s, D_s) = c_R,a,
                                         so the D_s-variation of c_R,a is 2B_a(δD_s, D_s))
  ⟨T + 2Z_s, F^{(a)}_P[P^b]⟩ = ½ B_a(Y, P^b)     (F^{(a)}_P[·] = ∂_a K[·]; 𝒦 = κK)
  ∂c_R,a/∂P[P^b] = κ⟨D_s, g^{(a)}[D_s, P^b]⟩ = κ⟨P^b, g^{(a)}[D_s, D_s]⟩   (the quartic form ∂_a∂³E/∂P³ is totally symmetric)
```

`g^{(a)}[X, X]` is the geometry derivative of the `g` kernel at fixed
density — the `s²` slot of the frozen-kernel Jet engine
(`response::kernel_jet`, whose Jet over `(t_a, t_b, s)` already carries it:
`g^{(a)}[X,X] = 2·[t_a s²]`; increment the kernel-Jet second-order slot exposes it, gated against the
Richardson geometry difference of `restricted_g_bilinear[X,X]`). One engine
call per coordinate `a` serves both this term and §20.5.

**(c) The amplitude response, `G_{a,X}[X^b]`.** `T` is quadratic and `D_s`
linear in `X`, `W` depends on `X` through `T̃`, `K̂ = 𝒦[D_s]`, `X̃`, `G2 = g[D_s,D_s]`:

```text
  G_{a,X}[X^b] = ⟨T(X, X^b) + T(X^b, X), F_R,a⟩ − ⟨W_X[X^b], 𝔰^a⟩ + 2B_a(D_s^b, D_s),
  D_s^b := Sym(C_v X^b C_oᵀ),                                                                       (20.7)
```

with `X^b` from the linearized eigenproblem, obtained by differentiating
`(𝒜 − ω)X = 0`, `XᵀX = 1` totally:

```text
  (𝒜 − ω) X^b = −P_⊥ (𝒜^b X),      XᵀX^b = 0,      ω^b = Xᵀ(𝒜^b X),       P_⊥ = 1 − XXᵀ,             (20.8)
```

where `𝒜^b` is the total geometry derivative of the operator (20.1) at
fixed amplitude, §20.3. `𝒜 − ω` is singular exactly along `X` (the
right-hand side is projected onto `X^⊥`, the solution constrained to it) and
positive definite on `X^⊥` for the lowest root; for a higher root it is
indefinite there (`IndefiniteStrategy`, design §2.2 — refused by default,
MINRES on request). The solve runs in the `OvSpace` layout with `tda_sigma`
as the operator (one sigma per iteration, the same Davidson kernels).
`ω^b = Xᵀ𝒜^bX` reproduces the analytic gradient (20.3) by a route that
uses `U^b` and no `Z` — the first gate of the increment.

#### 20.3 The operator geometry derivative `𝒜^b[V]` (shared by the TDA operator and the CPHF operator)

For an operator of the form (20.1) — the TDA `𝒜` with `(c, 𝒦)` and the
CPHF `(A+B)` of the Z-vector equation with its own `(c', 𝒦')` (the
`solver` kernel closure) are both of it — the total derivative along `R_b`
at fixed `V` is

```text
  𝒜^b[V] = [𝓕^b_vv V − V 𝓕^b_oo]  +  [U^{bᵀ} K̂_c + K̂_c U^b]_vo  +  P_ov[ 𝒦^{(b)}[D_c(V)] + g[D_c(V), P^b] + 𝒦[δ_b D_c(V)] ],   (20.9)
  𝓕^b := 𝔉^b + U^{bᵀ}ε + εU^b   (the first-order Fock in the TRANSPORTED basis; its oo block is the
                                  multiplier `ε^b_o` of theory §3.2 — FirstOrderLeg::multiplier_mo — and its
                                  vv block is the same expression on the virtuals; its vo/ov blocks vanish:
                                  that IS the CPHF equation),
  K̂_c := Cᵀ𝒦[D_c(V)]C (all blocks),   δ_b D_c(V) = c·Sym(C(U^b Ṽ + Ṽ U^{bᵀ})Cᵀ).
```

Ingredients and their sources: `𝔉^b`, `𝔰^b`, `U^b` (oo, vo) and `P^b` from
the Hessian's CPHF leg (`assembly_2np1::nuclear_first_order_legs`;
`U^b_vv = −½𝔰^b_vv`, `U^b_ov = −𝔰^b_ov − U^{bᵀ}_vo` completed on the spot);
`𝒦^{(b)}[X]` = the frozen-kernel Jet's `[1,0]` slot (`FrozenKernelJet::fock_p_directions`);
`g[X, Y]` = `restricted_g_bilinear`; `𝒦[·]` = the production kernel apply.
The diagonal of the first term reduces to `Δε^b ∘ V` with
`ε^b_p = 𝔉^b_pp − ε_p 𝔰^b_pp` (the generalized-eigenvalue derivative); the
off-diagonal oo/vv blocks are not zero in the transported gauge and must be
kept — dropping them is the canonical-gauge mistake, invisible at a
symmetric geometry where `𝔰^b_pq` happens to vanish and visible on the
distorted-water fixture.

#### 20.4 `W` and its derivatives

`W = ½Sym(Cᵀ G_C)`, `G_C = 2FCT̃ + 2K_rest[T_ao]Cn + 2K̂C(X̃+X̃ᵀ) + 4G2Cn + 2FC(Ẑ+Ẑᵀ) + 4K_rest[Z_s]Cn`
(module header of `response::gradient`; `n = f` the occupation diagonal).
The three linear maps used above, all closed forms:

```text
  W_Z[δZ]  = Sym(ε(δẐ+δẐᵀ)) + 2Sym(CᵀK_rest[δZ_s]Cn)                                                (20.10)
  W_X[δX]  = Sym(εδT̃) + Sym(CᵀK_rest[δT_ao]Cn) + Sym(CᵀK̂C(δX̃+δX̃ᵀ)) + Sym(Cᵀ𝒦[δD_s]C(X̃+X̃ᵀ)) + 4Sym(Cᵀg[D_s,δD_s]Cn)
  W_C[U^b] + W_P[P^b] + ∂_bW = the same six terms with each factor replaced by its response:
             F → F_R,b + K[P^b] (i.e. Cᵀ(·)C → 𝔉^b), C → CU^b in every embedding,
             K_rest[T] → 𝒦^{(b)}[T] + g[T, P^b],  K̂ → 𝒦^{(b)}[D_s] + g[D_s, P^b],
             G2 → g^{(b)}[D_s, D_s] + h[D_s, D_s, P^b],  K_rest[Z_s] → 𝒦^{(b)}[Z_s] + g[Z_s, P^b].
```

(`h` = `fourth_kernel::restricted_h_trilinear`; the split into (20.6)'s
`W_C + W_P` and (a)'s explicit `∂_bW` is bookkeeping — the implementation
forms `dW/dR_b` minus its `X^b` and `Z^b` parts once.) Every matrix above
is contracted with `𝔰^a` for all `a` at once, so the per-`b` cost is a
fixed number of kernel actions and three frozen-kernel-Jet calls
(`X ∈ {T, D_s, Z_s}`, the `D_s` call also yielding `g^{(b)}[D_s,D_s]`).

#### 20.5 The multiplier response by interchange: the Z-adjoint `Λ^a`

`Z(R)` solves `(A+B)[C;R] Z = −Q(X, C; R)/2` (`Q` of the module header).
Hence `Z^b = −(A+B)^{-1}[(A+B)^b Z + Q^b/2]` with `(A+B)^b Z` from (20.9)
and `Q^b` the total derivative of `Q` (its `X` dependence through `X^b`,
its `C` dependence through `U^b` and `P^b`, its explicit geometry
dependence through `𝒦^{(b)}`, `g^{(b)}`, `h[·,·,P^b]` — the same
substitution table as (20.10)). `G_a` is linear in `Z`, so with the
self-adjoint `(A+B)` (the signed-occupation metric of §2, uniform for a
closed shell):

```text
  G_{a,Z}[Z^b] = −⟨Λ^a, (A+B)^b Z + Q^b/2⟩,       (A+B) Λ^a = G_{a,Z},                             (20.11)
  G_{a,Z} = 2[C_vᵀF_R,aC_o]_vo − W_Zᵀ[𝔰^a] = 2[C_vᵀF_R,aC_o]_vo − (ε_v ⊕ ε_o)∘𝔰^a_vo − 2[C_vᵀK_rest[Sym(Cn𝔰^aCᵀ)]C_o]_vo .
```

`Λ^a` is one CPHF solve per coordinate with the same operator and the same
solver call as `U^a` (batched: `3N` extra right-hand sides in the Hessian's
multi-RHS solve), and no `Z^b` is ever formed — the interchange of §1.1
applied to the multiplier. A closed form `Λ^a = −2U^a_vo + κ𝔰^a_vo` was
conjectured (because `G_{a,Z}` resembles `2R^a` plus an `(A+B)`-image of
`𝔰^a_vo`) and measured (`td_response` tests, distorted water, coordinate 4):
`|Λ^a − (−2U^a_vo + κ𝔰^a_vo)| = 0.22 / 0.44 / 0.67` for `κ = 0, 1, 2` on a
`0.39` scale — it does not hold (the `W_Z` adjoint's `K[Sym(Cn𝔰^aCᵀ)]` term
is not the CPHF right-hand side's `K[P^{S,a}]`), so `Λ^a` stays a solve.

One more derivative the assembly must not forget (it was the 2 % defect of
the first implementation, found by the piecewise bisection of §20.7 gate 5):
`W` enters the gradient through its AO embedding, `⟨W_ao, S_R,a⟩ =
⟨C W_mo Cᵀ, S_R,a⟩`, and the embedding rotates with the orbitals, so

```text
  d⟨W_ao, S_R,a⟩/dR_b = ⟨U^b W_mo + W_mo U^{bᵀ}, 𝔰^a⟩ + ⟨dW_mo/dR_b, 𝔰^a⟩ + ⟨W_mo, CᵀS^{(ab)}C⟩ ,   (20.12)
```

the first term on top of (20.10)'s `W_C[U^b]` (which differentiates the
Factors of `CᵀG_C`, not the embedding of the result).

#### 20.6 Cost and what is new

| object | source | count |
|---|---|---|
| `U^b, 𝔉^b, 𝔰^b, P^b` | `nuclear_first_order_legs` (the Hessian's CPHF) | `3N` solves (shared with the ground-state Hessian) |
| `Λ^a` | (20.11), same operator | `3N` solves (batched with `U^a`) |
| `X^b` | (20.8), `tda_sigma` as the operator | `3N` solves on `X^⊥` |
| `𝒦^{(b)}[T], 𝒦^{(b)}[D_s], 𝒦^{(b)}[Z_s], g^{(b)}[D_s,D_s]` | `kernel_jet` `[1,0]` and (the kernel-Jet second-order slot) `[1, s²]` | `3 × 3N` engine calls |
| `F^{(a)}_P[·]` contractions `B_a(·,·)` | `coupling_geometry_bilinear` | 3 calls, all `a` |
| frozen pair legs (20.5) | `on_seed_with_density`, `Jet<4,4,70>`, `(P, W_ao)` context | `3N(3N+1)/2` evaluations |
| `g[·,·]`, `h[·,·,·]`, `𝒦[·]` | `restricted_g_bilinear`, `restricted_h_trilinear`, kernel apply | fixed per `b` |

New code: The kernel-Jet second-order slot (`kernel_jet` `s²` read-out), `response::td_response`
(`operator_geometry_derivative` (20.9), `amplitude_geometry_response`
(20.8), `z_adjoint` (20.11)), `response::excited_hessian` (the assembly
(20.4)–(20.7)). RPA (`X ≠ Y`) adds the paired response of §20.6.1; the
triplet sector replaces `(𝒦, g)` by their triplet arms
(`apply_triplet_kernel`, `triplet_g_matrix`) with the same bookkeeping;
UHF-TDA follows the open-shell gradient's per-spin form.

#### 20.6.1 The RPA paired amplitude response (closed-shell singlet)

With `V₊ = X+Y`, `V₋ = X−Y` and, under the frozen default convention
(`rpa` module header), `(A−B) = Δ` diagonal, the Casida equations read
`(A+B)V₊ = ωV₋`, `ΔV₋ = ωV₊` (`V₋ = ωΔ⁻¹V₊`, `⟨V₊, V₋⟩ = 1`), and the
Hermitian form `Ω = Δ^{½}(A+B)Δ^{½}`, `ΩZ = ω²Z`
(`V₊ = ω^{−½}Δ^{½}Z`, `V₋ = ω^{½}Δ^{−½}Z`, `ZᵀZ = 1`) carries the whole
geometry dependence. Differentiating `ΩZ = ω²Z`, `ZᵀZ = 1` totally:

```text
  (Ω − ω²) Z^b = −P_⊥ (Ω^b Z),      ZᵀZ^b = 0,      ω^b = ZᵀΩ^bZ / 2ω,      P_⊥ = 1 − ZZᵀ,
  Ω^bZ = S^b(A+B)W₊ + S·(A+B)^b_can[W₊] + S·(A+B)(S^bZ),
  S = Δ^{½},   S^b = Δ^b/2S,   W₊ = SZ,   Δ^b_ai = 𝓕^b_aa − 𝓕^b_ii.                    (20.13)
```

`(A+B)^b_can` is the CANONICAL-basis derivative of the `(A+B)` matrix —
not the transported one of (20.9). With `C_can = C_t·(1 + h𝒲^b)` (`𝒲^b`
the `oo`/`vv` diagonalizing rotation,
`𝒲^b_pq = −𝓕^b_pq/(ε_p − ε_q)`) and `V_can = R_vv⁻¹·V_trans·R_oo⁻ᵀ`, the
component rotation rate is
`(ℛ̇V)_ai = −Σ_b 𝒲^b_ab V_bi + Σ_j V_aj 𝒲^b_ji` (the `vv` part negated,
the `oo` part not — `R_oo⁻ᵀ = 1 + h𝒲^b_oo`), and

```text
  (A+B)^b_can[V] = (A+B)^b_trans[V] + [ℛ̇, (A+B)]V.                                     (20.14)
```

The `oo` sign is load-bearing and easy to get wrong: a plain `−𝒲^b·V`
product gets it backwards; that error contracts to ~0 with `Z`
(`ω^b` stays exact to 10 digits) but breaks the symmetry-decoupled
pairs of the amplitude response at O(1e-2) — found by the spike's
element-wise bisection (§20.7 gate 6), which is why (20.14) is written
with `ℛ̇` and not with `𝒲^b`. The TDA route is immune throughout
(`Xᵀ[·,·]X = 0` in the expectation for `ω^b`; the transported `X^b`
never needs the canonical correction because the assembly pairs it
with the full-`U^b` rotation in the transported split).

`V₊^b`, `V₋^b` are recovered from `Z^b` by the product rule on
`V₊ = ω^{−½}SZ`, `V₋ = ω^{½}S⁻¹Z`; the `Ω − ω²` solve is the same
projected CG as (20.8) (on `Z^⊥`, Jacobi
`P_⊥ diag(|Δε² − ω²|)⁻¹ P_⊥`, positive definite there for the lowest
root). The Hessian assembly needs the transported pair
(`V^b_trans = V^b_can − ℛ̇V`, `rpa_to_transport_gauge`) — the same
transported split as TDA — while the spike gates the canonical pair
against re-converged roots. The difference-density response
generalizes to
`δT̃ = ½[(V₊^bV₊ᵀ + V₊V₊^bᵀ + V₋^bV₋ᵀ + V₋V₋^bᵀ)
− (V₊^bᵀV₊ + V₊ᵀV₊^b + V₋^bᵀV₋ + V₋ᵀV₋^b)]`;
everything else (`D_s` from `V₊`, `Q` from `V₊`, `K̂`, `G2`, the
`Z`-adjoint interchange, the frozen pair legs from the RPA
Lagrangian's `T`, `Z_s`, `W`) is the TDA bookkeeping with `V₊` in
place of `X`.

#### 20.8 Higher roots by MINRES, and the triplet spin embedding

Above the lowest root `(𝒜 − ω_k)` is indefinite on `X_k^⊥` — one
negative-curvature direction per lower root — so the projected CG is not
applicable. The TDA-singlet higher roots solve instead

```text
  (𝒜 − ω_k) X^b = −P_k(𝒜^b X_k),   P_k = 1 − X_k X_kᵀ                (20.13)
```

by MINRES (`td_response::amplitude_geometry_response_minres`): an explicit
Lanczos basis with the same projected `(𝒜 − ω_k)` apply and the same Jacobi
preconditioner in split form (`Â = S·P_k(𝒜−ω_k)·S`), the minimizer of
`‖β₁e₁ − T̄y‖` taken in the small dense system.

**The split has to bracket the whole shifted operator (corrected
, when the RPA higher-root gate 5-H1RPA first ran).** In split
form the preconditioned system is

```text
  Â x̂ = b̂,   Â = S(𝒜 − ω)S,   b̂ = S b,   x = S x̂,           (20.13a)
```

so the second `S` multiplies after the shift. The RPA twin
(`rpa_amplitude_geometry_response_minres`, Z-space operator
`Ω = √Δ(A+B)√Δ`, shift `−ω²`) folded its second `S` into the `Ω` product
and then subtracted `ω²·(S x̂)`, building `SΩS − ω²S` instead of
`SΩS − ω²S²`. That matrix is still symmetric, so MINRES converged on it
without complaint — to the solution of `Ωu − ω²S⁻¹u = b`, a different
equation. Measured on root 1 of distorted water: preconditioned residual
1e-10 at the same step where the true residual was 1.27, `d²ω` off by 1.06
on a scale of 7.53 with a Richardson ratio of 1.000 (h-independent, so not
finite-difference error), permutation asymmetry 3.6e-2 instead of ≤1e-10.
The lowest root never saw it, because it routes to the CG twin. Both MINRES
routes now also decide `converged` from the true residual (one explicit
physical apply) rather than from the Lanczos recursion's preconditioned
one — design §2.2: a defective preconditioned operator must not be able to
certify itself.

The projector removes only
the root itself. Removing the lower roots would be wrong physics, not a
gauge choice: `X_jᵀX^b = ⟨X_j|𝒜^b|X_k⟩/(ω_k−ω_j)` is ordinary
non-degenerate perturbation theory, and the finite-difference reference
(with sign/phase fixing only) differentiates exactly that object — an
over-projected response disagrees with it at O(1) while satisfying its own
projected equation to solver tolerance (measured: residual
1.6e-14 against an O(1) FD mismatch). The Z-adjoint needs no change
(`(A+B)` is unconditionally positive definite). The assembly is otherwise
identical; gate 5-H1 arbitrates the root-1 `d²ω` against the
root-followed Richardson difference of the analytic root-1 gradient.

The triplet coupling-frozen leg `∂_a∂_b c^T` at fixed `D_s` cannot be read
off the closed-shell density Jet: the triplet density direction (+D,−D)
has zero total density. It is read off the (P/2, P/2) spin-embedded frozen
functional instead (same `gather_with_weighted` path on a split-density
clone of the converged state), with (+D,−D) on the `u` variable.
Charge/AES/VSH λ-response terms vanish identically on the zero-total
direction, leaving same-spin exchange (+W-spin) alone — the triplet sector.
The previous `the excited-state Hessian RPA triplet` refusal at this leg fired on every input
(the W table is built for every reference), including TDA triplets; the
embedded route replaces it for TDA and RPA triplets alike.

**The prefactor of that read (corrected; it was the whole of the
two triplet gates' constant residual).** With `derivative` the true `∂^α`,
the three seeds give three different second `u`-derivatives:

```text
  closed shell, total seed  P + uD:
      ∂²_u E = ⟨D, K_rest[D]⟩,       c^S = ⟨D, 𝒦^S[D]⟩ = 2⟨D, K_rest[D]⟩   ⇒  c^S = 2·∂²_u E
  per-spin seed  (P^α + uD^α, P^β + uD^β):
      ∂²_u E = Σ_{σσ'}⟨D^σ, ∂F^σ/∂P^{σ'}[D^{σ'}]⟩ = Σ_σ⟨D^σ, 𝒦^σ[D]⟩,
      which is EXACTLY what `kernel_geometry::spin_coupling_geometry_gradient`
      differentiates                                                       ⇒  c^UHF = 1·∂²_u E
  triplet embedding  (P/2 + uD, P/2 − uD):
      that sum is ⟨D, 𝒦^T[D]⟩ + ⟨−D, −𝒦^T[D]⟩ = 2c^T — the same factor 2 that
      makes `response::gradient` HALVE the spin coupling gradient on the
      triplet arm                                                          ⇒  c^T = ½·∂²_u E
```

so `coupling_frozen` reads `2·`, `1·` and `½·` respectively. The assembly
carried the closed-shell `2·` into both spin arms. The defect was localised
by measurement, not by inspection: `excited_hessian`'s per-group
finite-difference diagnostic (the three gradient pieces differenced
separately, plus a fourth column that freezes the AO transition density so
the `c_R` difference isolates `coupling_frozen + coupling_density` from
`coupling_moved`) put groups 0 and 1 at Δ ≤ 4.4e-8, `coupling_moved` at an
exact analytic/FD ratio of 1.000000, and every group-2 residual at exactly
`coupling_frozen/2`. After the correction the same diagnostic reads Δ ≤ 2.5e-8
on all three groups and ≤ 4e-14 on `coupling_frozen + coupling_density`, and
the two full triplet gates pass (TDA 6.73e-8, RPA 7.21e-8 on a 6.9-7.0 scale,
Richardson ratios 3.999–4.000).

The same correction applies to the UHF arm's own frozen leg (prefactor 1,
not 2), whose seed is the per-spin one above.

**The open-shell arm: refused, localised and fixed.**
The same frozen-density-plus-frozen-direction split turns into a gate for the
UHF coupling sector that needs no Lagrangian: `c_R` there is
`spin_coupling_geometry_gradient` at `(P^α, P^β)` and `(D^α, D^β)`, and both
arguments come from the raw TDA amplitudes. Differencing it with and without
the AO transition density frozen separates all three coupling legs. Measured
on the CH3 radical: worst group residual 2.952e-9,
`coupling_frozen + coupling_density` 1.251e-12, `coupling_moved` 2.952e-9 —
that sector was right from the start, and the prefactor-1 correction above is
what made it so. The Fock `⟨Y, F_R⟩` and Pulay/`W` `−⟨W, S_R⟩` sectors had no
such shortcut: `d²ω` differed from the Richardson difference of the shipped
UHF-TDA gradient by 1.953e-1 on a 7.467e-1 scale, h-independently (ratio
1.000), with a permutation asymmetry of 7.174e-2 against ≤1e-12 on the
closed-shell arms, and the public entry point refused every open-shell request
by name while that stood.

The oracle that resolved it is the one asked for above: the UHF Lagrangian
Exposed from `response::gradient` (`UhfExcitedGradientPieces`: `Y^σ`, `T^σ`,
`Z^σ_s`, `W^σ` in the AO basis and the three pieces `⟨Y, F_R⟩`, `−⟨W, S_R⟩`,
`c_R`) rather than duplicated in a test, differenced along `R_b` with
Richardson arbitration. Three levels of bisection, each a test that still
runs: (i) the three groups against the three pieces — Fock 2.08e-1 on 1.86,
Pulay 3.5e-2 on 0.91, coupling 4.6e-9 (the out-of-plane columns worst, up to
100 %); (ii) each wrong group split into the half that differentiates the
Operator (`⟨Y, dF_R⟩`, `−⟨W, dS_R⟩`: 1e-10 and 1e-14, exact) and the half that
differentiates the DENSITY-LIKE object (`⟨dY, F_R⟩`, `−⟨dW, S_R⟩`: wrong); (iii)
`dY` split into its `T` and `Z` parts, `⟨dT, F_R⟩` the largest defect (0.19 on
0.15). That pins one line of (20.4-UHF): the rotation term of `δ_b T` was
built as `U X̃ + X̃ Uᵀ` with the amplitude embedding `X̃` — the pattern of the
`D`-type rotation, where `D` is linear in `X` — instead of `U T̃ + T̃ Uᵀ` with
`T̃ = (X Xᵀ, −Xᵀ X)` itself, which is what the closed-shell arm does. Because
`δT` feeds `K[δT]` and hence `Q^b`, the multiplier vector and `W^b`, all three
density-response halves were wrong at once while every operator half was
exact — which is why the group oracle alone could not name the line and the
halves oracle could. After the fix: groups Fock 6.7e-8, Pulay 2.3e-8,
coupling 4.6e-9; every half ≤ 3e-8; the full gate 4.489e-8 on 7.612e-1 with
worst |ratio − 4| 0.090, permutation asymmetry 5.4e-12, translational sum
rule 1.7e-12. The bounds of the full gate were never relaxed; the entry
point returns the open-shell Hessian since the previous revision.

#### 20.9 The open-shell arm completed: UHF-RPA gradient, UHF higher roots, and the UHF-RPA Hessian

The collinear UHF reference differs from the closed shell in three places
only, and each has a closed-shell template the code follows line for line.

**(a) The UHF-RPA gradient.** The UHF Casida driver builds `(A−B) = Δε`
diagonal over the combined `α ⊕ β` space — every kernel channel acts on the
Symmetric part of each spin's transition density, exactly the closed-shell
premise — and returns the property vector `V₊ = X+Y` with
`⟨V₊, V₋⟩ = 1`, `V₋ = ω Δ⁻¹ V₊`. The Furche Lagrangian of the UHF-TDA
gradient therefore generalises by one substitution:

```text
  T^σ_ab = ½ Σ_i (V₊^σ_ai V₊^σ_bi + V₋^σ_ai V₋^σ_bi),
  T^σ_ij = −½ Σ_a (V₊^σ_ai V₊^σ_aj + V₋^σ_ai V₋^σ_aj),                 (20.14)
```

with `D^σ_s`, `K̂^σ`, `Q^σ`, `G_C^σ` and the spin-coupling geometry leg
reading `V₊^σ` alone (the closed-shell RPA assembly does the same). For TDA
(`V₋ = V₊`) (20.14) is bit-identical to the single product. The refusal
this replaces asked for "its own `V⁻ = ω·Δε⁻¹·V⁺` gate"; the gates that
answer it are the `(P/2, P/2)` embedding (the UHF-RPA assembly on the split
of a closed-shell reference reproduces the restricted singlet and triplet
RPA gradients, which exercises `V₋^σ = ω(Δε^σ)⁻¹V₊^σ` against the
restricted `V₋/√2`) and the finite difference of the UHF-RPA excitation
energy on the CH₃ doublet for the lowest root and a separated higher root.

**(b) UHF higher roots.** The UHF-TDA amplitude response of a root above the
lowest meets the same indefiniteness as (20.13): `𝒜_UHF − ω_k` has a
negative-curvature direction near every lower root. It is solved by the
Same projected split-preconditioned MINRES over the combined space —
extracted from the closed-shell arm into one helper
(`td_response::projected_minres`, arithmetic unchanged operation for
operation), so the two cannot drift apart. The projector removes only the
root itself; nothing else in the UHF assembly depends on the root index.

**(c) The UHF-RPA Hessian.** The paired amplitude response of §20.6.1 over
`α ⊕ β`:

```text
  Ω = Δ^½ (A+B)^UHF Δ^½,   (A+B)^UHF v = 2𝒜^UHF v − Δ v,   Z = √ω Δ^{−½} V₊,
  (Ω − ω²) Z^b = −P_Z(Ω^b Z),   ω^b = ZᵀΩ^bZ / (2ω),                    (20.15)
  Ω^b Z = S^b(A+B)W₊ + S[(A+B)^b_trans W₊ + ℛ̇(A+B)W₊ − (A+B)ℛ̇W₊] + S(A+B)(S^bZ),
```

with `W₊ = SZ`, `S = Δ^½`, `S^b = Δ^b/(2√Δ)` from each spin's transported
Fock diagonal, `(A+B)^b_trans` the per-spin operator geometry derivative at
`κ = 2` (the coupled UCPHF convention at `f = 1`), and `ℛ̇` each spin's own
canonical rotation rate (the canonical orbitals of the two spins rotate
independently; the commutator acts block-diagonally). One solver serves
every root: MINRES is exact on the positive-definite lowest-root operator
as well. The Hessian assembly then makes the closed-shell RPA substitutions:
the biorthogonal root normalisation, (20.14) for `T^σ`, and the `V₋` half of
its amplitude variation `½[V₊^bV₊ᵀ + … + V₋^bV₋ᵀ + …]`, with `(V₊^b, V₋^b)`
moved to the transported gauge spin by spin (`rpa_to_transport_gauge`).

**(d) Triplet higher roots and degenerate orbitals.** The triplet operators
enter the same MINRES responses, so every isolated triplet root has a Hessian.
The paired RPA response is solved in the transported gauge itself. It then
contains no `1/(ε_p − ε_q)`, and a degenerate pair of occupied or virtual
orbitals (NH₃, planar CH₃) needs no special case.

**(e) Periodic cells.** At the Γ point of a cell the frozen geometry terms come
from the frozen ground-state functional `E[P; R]`, which carries the lattice
images, the Ewald sums and the reciprocal terms in every sector. Along the
density path

```text
  P(t) = P + t D + t² Y/(2m),     Y = T + 2Z_s,
  m d²E/dt²|₀ = c_ω + ⟨Y, F⟩,     c_ω = m ⟨D, K[D]⟩,                                      (20.16)
```

with `m = 2` for a singlet, `1` for per-spin directions and `½` for a triplet on
the split `(P/2, P/2)` with direction `(+D, −D)`, one evaluation gives the
gradient `ω_a = ∂_a(m ∂²_t E − ⟨W, S⟩)`, and its second geometry derivatives give
the frozen pair legs (20.5). The remaining first-order objects of §20.6 are
those of the periodic frozen kernel. A k mesh is the Γ point of its
Born–von Kármán supercell.

#### 20.7 Gates (assert-not-symmetrize throughout)

1. `ω^b = Xᵀ𝒜^bX` (20.8) against the analytic excited-state gradient
   (`excited_state_gradient`, the Z-vector route): two routes sharing no
   response solve, ≤ 1e-9 relative per coordinate.
2. `X^b` against the re-converged TD root at `R ± h e_b` with the phase
   fixed by `⟨X(R), X(R ± h)⟩ > 0` and the Richardson arbitration of
   design §15(b) (`2h, h, h/2`, ratio in `[3.5, 4.5]`), ≤ 1e-6 relative;
   `XᵀX^b = 0` to 1e-12.
3. `Λ^a`: (i) the solved vector against the candidate closed form (adopt
   only on agreement at CG tolerance); (ii) `⟨Λ^a, (A+B)^bZ + Q^b/2⟩`
   against `−⟨G_{a,Z}, Z^b_FD⟩` with `Z^b_FD` the Richardson difference of
   the re-solved Z-vector (phase-free), ≤ 1e-6 relative.
4. `g^{(a)}[X,X]` against the Richardson geometry difference of
   `restricted_g_bilinear[X,X]`, ≤ 1e-8 relative.
5. The assembled `d²ω/dR_a dR_b` on distorted water (tight SCF, the wave-11
   lesson: a loose SCF puts a smooth bias in the FD reference that no
   Richardson ratio reveals): (i) the unsymmetrized `(a,b)` vs `(b,a)`
   asymmetry measured and asserted ≤ 1e-9·scale; (ii) every column against
   the Richardson difference of the analytic `dω/dR` (the `tests/td_gradient.rs`
   protocol) ≤ 2e-5 Eh/bohr² (design §10) with the measured value recorded;
   (iii) translational sum rule of `d²ω`; (iv) `H_0 + d²ω` diagonalized:
   the water `S₁` harmonic frequencies reported (qualitative, not a gate).
   The RPA Hessian runs the same gate against the Richardson difference of
   the shipped analytic RPA gradient.
6. The RPA spike (paired response (20.13)–(20.14) before the Hessian
   assembly exists): `(V₊^b, V₋^b)` — reported as `(X^b, Y^b)` — against
   the Richardson-arbitrated central difference of re-converged RPA roots
   at `R ± h` (phase `⟨X(R), X(R±h)⟩ > 0`, `Y` slaved to `X`'s sign;
   design §15(b) step triple, ratio in `[3.5, 4.5]`), ≤ 1e-6 relative, plus
   the measured `|ZᵀZ^b|`, `|V₊^bᵀV₋ + V₊ᵀV₋^b|` and `Δ^b`-vs-FD
   constraints, and `ω^b` against the shipped analytic RPA gradient
   (≤ 1e-9 relative). Measured on distorted water (tight SCF): worst
   relative `X^b` 3.8e-8, `Y^b` 2.2e-8, worst `|ratio − 4|` 0.002,
   `|ZᵀZ^b| = 0`, `|V₊^bᵀV₋ + V₊ᵀV₋^b| = 5.6e-17`, `|Δ^b − FD| = 5.8e-10`,
   `ω^b` vs the shipped gradient 1.6e-13 on a 0.55 scale (25 s).
   Structural caveat, found by the element-wise bisection on the way
   there: the re-converged Davidson roots have exact zeros outside the
   root's symmetry block (the `{6,7}` HOMO→LUMO/LUMO+1 block decouples at
   1e-17 in the dense `Ω`), and two related traps were closed before the
   gate passed — (i) `Ω^bZ` needs the canonical `(A+B)^b` (20.14), without
   which `ω^b` is off by 7 % (the TDA route is immune:
   `Xᵀ[·,·]X = 0`); (ii) the basis-rotation rate `ℛ̇` negates the `vv`
   part but not the `oo` part (`R_oo⁻ᵀ = 1 + h𝒲^b_oo`), and a plain
   `−𝒲^b·V` product breaks the decoupled pairs at O(1e-2) while leaving
   `ω^b` exact to 10 digits. The gauge-free `D_s^±` response
   (`Sym(CV±^bCᵀ)` plus the full-`U^b` rotation, the transported split
   the Hessian uses) is gated separately against the Davidson-`D_s^±`
   Richardson difference (gate 2RPA: 2.5e-10 and 2.2e-10 on scales
   1.3/1.1, 3 s).

### 21. A post-SCF charge functional: the last Hessian leg as the mixed third derivative `(R, R, λ)` (serves the post-SCF CPCM-X Hessian, `solvation::cpcmx_post`; built on §1 and §4)

#### 21.1 The object

A post-SCF term `ΔG(q, R)` is evaluated on the converged Mulliken charges
`q_A(R) = q_A(P₀(R); R)` of an SCF that does not contain it, so `P₀` is not
stationary with respect to `ΔG` and its total derivatives carry the charge
response. With `v_A := ∂ΔG/∂q_A |_{q(R)}`, the total second derivative is

```text
  d²ΔG/dR_a dR_b = ∂²ΔG/∂R_a∂R_b|_q
                 + Σ_A [ (∂²ΔG/∂R_a∂q_A) dq_A/dR_b + (∂²ΔG/∂R_b∂q_A) dq_A/dR_a ]
                 + Σ_AB (∂²ΔG/∂q_A∂q_B) dq_A/dR_a dq_B/dR_b
                 + Σ_A v_A d²q_A/dR_a dR_b .                                      (21.1)
```

Everything but the last line is first-order in the density response and is
read off one joint coordinate/charge Jet of `ΔG` with `q` seeded as
`q + t_a dq/dR_a + t_b dq/dR_b`. The last line needs `d²q/dR²`, i.e. the
second-order density response `P^{(ab)}` — pairwise, `3N(3N+1)/2` solves of
§3.

#### 21.2 The identity

Add the fixed shell potential to the SCF functional,

```text
  E_λ(P, R) = E(P, R) + λ Tr(P h^v(R)),      h^v := Σ_A v_A ∂q_A/∂P ,       (21.2)
```

with `v` fixed (its values at the converged charges of the unperturbed run).
`h^v` is the production charge-potential AO map of `v` — `P`-independent, and
a function of `R` only through the overlap. Let `E_λ(R)` be the variational
minimum. Hellmann–Feynman at `λ = 0` gives `∂E_λ/∂λ = Tr(P₀ h^v) = Σ_A v_A q_A
+ const`, and since mixed partials of the smooth `E_λ(R)` commute,

```text
  Σ_A v_A d²q_A/dR_a dR_b = ∂³E_λ / ∂R_a ∂R_b ∂λ |_{λ=0} = E^{(abλ)} .        (21.3)
```

The right-hand side is a third derivative of a variational energy, so the
symmetric 2n+1 form of §4 evaluates it from first-order responses alone:
the two nuclear legs `U^a, U^b` (already solved for the gradient) and one
new leg `U^λ`, the response to the operator `h^v` (no metric, `𝔰^λ = 0`, so
`U^λ_oo = 0`). No second-order solve appears.

#### 21.3 The frozen objects of the tuple `(R_a, R_b, λ)`

In §4's notation, with the frozen energy `E_frozen + λ Tr(P h^v)`:

| object | value | source |
|---|---|---|
| `E^{(abλ)}_frozen` | `Tr(P₀ h^{v,ab})`, `h^{v,ab} = h^v` built on `S^{(ab)}` | the λ-term |
| `F^{(ab)}_frozen` contracted with `P^λ` | `[t_a t_b s_λ]` of the density-Jet functional | cubic-FC functional (§20 / the generic frozen-energy engine) with the third density `P^λ` |
| `F^{(aλ)}_frozen = h^{v,a}` contracted with `P^b` | `Tr(P^b h^{v,a})`, `h^{v,a}` built on `S^{(a)}` | the λ-term |
| `F^{(bλ)}_frozen = h^{v,b}` contracted with `P^a` | `Tr(P^a h^{v,b})` | the λ-term |
| `S^{(ab)}` | the seed's raw overlap block | as in the cubic FC |
| `S^{(aλ)}, S^{(bλ)}, S^{(abλ)}` | `0` | λ moves no metric |
| `⟨P^b, F^{(a)}_P[P^λ]⟩`, `⟨P^a, F^{(b)}_P[P^λ]⟩` | `[t_a s_b s_λ]`, `[t_b s_a s_λ]` | density-Jet functional |
| `⟨P^a, F^{(λ)}_P[P^b]⟩` | `0` | `h^v` is `P`-independent |
| `g[P^b, P^λ]` etc. | the ordinary second kernel | unchanged |

The density-Jet functional is evaluated on the directions `(R_a, R_b, ∅)` —
the third geometry slot carries no tangent, so every coefficient touching it
is exactly zero — with the density directions `(P^a, P^b, P^λ)`; the λ-term's
three overlap pieces are added on top. The functional includes the conductor
core of the SCF (it is a Fock-level term in the post-SCF mode), which is what
makes `F^{(ab)}` and `F^{(a)}_P` those of the full SCF energy.

#### 21.4 Gates

* The 2n+1 route reproduces the pairwise second-order route on a distorted
  water to the solver tolerance (`the_2n1_route_reproduces_the_pair_response_route`,
  two different derivations of the same number).
* The post-SCF correction Hessian is the Richardson-arbitrated derivative of
  the post-SCF correction gradient
  (`the_post_scf_correction_hessian_is_the_derivative_of_the_correction_gradient`).

#### 21.5 Cost

Closed shell: `3N + 1` first-order solves per Hessian (against `3N +
3N(3N+1)/2` for the pairwise route) plus one order-3 frozen-Jet evaluation
per coordinate pair — the same frozen cost as before. Open shells
use the same assembly with two spin channels. At finite electronic temperature the
extra leg is the adjoint of the isothermal response, and one solve again serves
every coordinate pair.

#### 21.6 The strength of the free energy as a variable

Put the whole term into the SCF at strength `s`,

```text
  E(s; x) = min_P { E_c(P; x) + s ΔG(q[P]; x) } ,                              (21.4)
```

with `x` any set of nuclear coordinates and external fields and `E_c` the conductor
energy. Hellmann–Feynman at `s = 0` gives `∂E/∂s = ΔG(q[P_c]; x)`, so

```text
  E_post(x) = E(0; x) + ∂E/∂s |_{s=0} ,                                        (21.5)
```

for every `x`, and every `x`-derivative of `E_post` is the same combination of that
derivative of `E(s; x)`. The derivatives of the self-consistent model are analytic at
each `s`. The code takes the one remaining derivative by central differences at
`s = ±0.02` and `±0.01` with the leading error removed, and refuses a slope that
changes by more than a thousandth on refinement. It uses this route where the
second-order charge response of the reference has no closed form here: spinors, ROKS
and MRSF, magnetic fields, and the polar and Raman tensors of thermal and
open-shell references. Under oscillating fields the same argument holds for the
quasi-energy, with `ΔG` averaged over a period.

#### 21.7 The dipole moment

`ΔG` is not stationary in the density, so the moment of the total energy is not the
moment of the conductor density:

```text
  μ_a = −dE_post/dF_a = μ_a[P_c] − Σ_A v_A dq_A/dF_a .                  (21.6)
```

The polar tensor is its geometry derivative and carries `d²q/dF dR`, evaluated from
the Taylor coefficients of the energy along `R + t(u ± e)`.


### 23. The periodic first hyperpolarizability `β(F, F, F)` on the Bloch `k` stack — the covariant `i∂_k` leg and its closed-form `k·p` Sternheimer (serves design §13 row "β" under PBC, periodic β; built on §4, §8, §12 and the periodic electric-field response field operator)

#### 23.1 The functional

Under PBC a uniform field cannot be added to the Hamiltonian (`F·r` is not
lattice periodic); what is well defined is the Nunes–Vanderbilt energy
functional of the occupied Bloch orbitals,

```text
  E[{u}; F] = E_g-xTB[P] + F·B[{u}],
  B_a[{u}] = s_F f Σ_k w_k Σ_i ⟨u_ik| i∂_{k_a} |u_ik⟩ + Tr( P D^{AES}_a ),                 (23.1)
```

with `f = 2`, `w_k = 1/N_k` on the full BvK grid, `s_F` the sign read off the
production field Fock (design §6), `⟨·|·⟩` the AO metric, and `i∂_k` acting on the
Bloch coefficients and on the Bloch AO basis (`⟨χ_μk|i∂_kχ_νk⟩ = X(k)_μν`,
CONV-POS). The first term is `−F·P_el` of the Berry-phase polarization up to
the sign convention the periodic electric-field response already fixes; `D^{AES}` is the AES atomic-dipole
channel (an ordinary periodic operator, linear in `P`).

Writing `u_i = Σ_μ c_μi χ_μk`,

```text
  ⟨u_i| i∂_k u_i⟩ = c_iᴴ ( S(k) i∂_k + X(k) ) c_i .                                          (23.2)
```

Summation by parts over the periodic grid variable and `X − Xᴴ = i∂_kS` (§8)
make `S i∂_k + X` Hermitian under `Σ_k`, so the first variation of `B` with
respect to `⟨u_i|` at one `k` is the operator whose MO matrix is the periodic electric-field response field
operator

```text
  Ω(k)_mn = [Cᴴ X C]_mn + i U^{k}_mn ,         ∂_k C = C U^{k}                               (23.3)
```

(`U^k` in the parallel-transport (PT) gauge: closed form across the
occupied–virtual gap, `−½ Cᴴ∂_kS C` inside each manifold). The linear response
The periodic electric-field response solves is the stationarity of the second-order functional built from
(23.1); nothing below changes it.

#### 23.2 The third derivative

The field frozen objects are those of the molecular β: `E^{(abc)}_frozen = 0`,
`F^{(ab)}_frozen = 0`, `S^{(a)} = 0`, and the operator is `P`-independent.
The one structural difference is that `B` is not `Tr(P h)` for an AO operator
`h`: it is a sesquilinear form in the orbitals whose kernel contains a
derivative. Its second variation along two first-order orbital sets is

```text
  ∂²B_a[u^b, u^c] = s_F f Σ_k w_k Σ_i ( ⟨u^b_i| i∂_a u^c_i⟩ + ⟨u^c_i| i∂_a u^b_i⟩ )          (23.4)
```

(the mixed `λ_bλ_c` coefficient of a Hermitian quadratic form — no `½`,
CONV-DERIV). The symmetric 2n+1 form of §4 on three field legs therefore reads

```text
  E^{(abc)} = Σ_{(a|bc)} { f Σ_k w_k Re [ ⟨u^c|(A^a + 𝔊^a)|u^b⟩ + ⟨u^b|(A^a + 𝔊^a)|u^c⟩ ]
                         + ∂²B_a[u^b, u^c]
                         − f Σ_k w_k Re Tr[ 𝔉^a_oo (U^{bᴴ}U^c + U^{cᴴ}U^b) ] }
              + ⟨P^a, g[P^b, P^c]⟩ ,                                                          (23.5)
```

`β_{abc} = −E^{(abc)}` (the molecular convention `α = −E^{(ab)}`), with, at
each `k` and in the PT frame, `U^b` the virtual–occupied response amplitude
(`u^b_i = Σ_m c_m U^b_mi`, `U^b_oo = 0`), `A^a = CᴴD^{AES}_aC`,
`𝔊^a = CᴴK[P^a]C`, `𝔉^a = s_F Ω^a + A^a + 𝔊^a` (the full first-order MO
Fock, whose `oo` block is the first-order multiplier `ε^a_o` for a field), and
`g` the bilinear third kernel of §4 evaluated on the supercell density images
(normalized per cell).

#### 23.3 The covariant leg in matrix form

Differentiating `u^c_i = Σ_m c_m U^c_mi` along `k_a` in the PT frame,
`i∂_a u^c = Σ_n (i∂_a c_n)[𝒰^c]_ni + Σ_m c_m i∂_aU^c_mi`, and projecting on
`u^b` (which lies in the virtual span),

```text
  Σ_i ⟨u^b_i| i∂_a u^c_i⟩ = Tr_o[ U^{bᴴ} ( Ω^a_{X,vv} U^c + i ∂_aU^c ) ],
  Ω^a_X := CᴴX^aC + iU^{k_a}  (the unsigned Berry operator).                                 (23.6)
```

The first part combines with `A^a_vv + 𝔊^a_vv` into `𝔉^a_vv` — Exactly the
molecular term `Tr(𝔉^a P^{(bc)}_UU)` of §4. What a crystal adds is

```text
  E^{(abc)}_cov = Σ_{(a|bc)} s_F f Σ_k w_k Re i ( Tr_o[U^{bᴴ} ∂_aU^c] + Tr_o[U^{cᴴ} ∂_aU^b] ) .   (23.7)
```

**Big-box limit.** For a molecule in a large box `H(T≠0)`, `S(T≠0)` and every
real-space response image vanish, so `U^k → 0`, `∂_kX → 0` and `∂_kU^c → 0`:
(23.5) collapses to the molecular β of §4 with the symmetric-site operator.
The big-box gate therefore cannot see (23.7); §23.6 lists the gates that can.

**Reality.** Per `k`, `i(Tr[U^{bᴴ}∂U^c] + Tr[U^{cᴴ}∂U^b])
= −2 Im Tr[U^{cᴴ}∂U^b] + i ∂_a Tr[U^{bᴴ}U^c]`. `Tr[U^{bᴴ}U^c](k)` is a
frame-invariant, smooth, BZ-periodic function, and the trapezoidal grid sum of
the derivative of such a function vanishes up to the exponentially small
quadrature error of a gapped system. The assembly keeps the real part and
Reports the imaginary residue of the grid sum as a diagnostic.

#### 23.4 `∂_kU^c` in closed form (a non-self-consistent `k·p` Sternheimer)

The response is solved on the grid. Its interpolant between grid points is
Defined by the fixed real-space first-order Fock family: with the
minimum-image images (the periodic electric-field response `BlochImages`) of the response Fock `K^c(T)` and the
AES channel `D^{AES}_c(T)`, the amplitude at any `k` is the non-self-consistent
solution of the first-order equation with that Fock frozen — which on the grid
Is the self-consistent amplitude (up to the CG tolerance). The equation, valid
in any frame in which the zeroth-order MO Fock `ℱ = CᴴFC` is block diagonal
between `o` and `v`, is

```text
  ℱ_vv U^c − U^c ℱ_oo + 𝔉^c_vo = 0 .                                                         (23.8)
```

The PT frame keeps `ℱ` block diagonal to first order along `k` (the `vo` closed
form of `U^k` is exactly the condition `[Aᴴℱ + ℱA + CᴴF_aC]_ov = 0`, with
`A := U^{k_a}`). Differentiating (23.8) along `k_a` at a canonical point
(`ℱ = ε` diagonal):

```text
  ∂_aU^c_mi = − [ (∂ℱ)_vv U^c − U^c (∂ℱ)_oo + (∂𝔉^c)_vo ]_mi / (ε_m − ε_i),                   (23.9)
  ∂ℱ = Aᴴε + εA + CᴴF_aC ,
  (∂𝔉^c)_vo = [ Aᴴm^c + m^cA + Cᴴ M^c_a C ]_vo + i s_F [∂_aU^{k_c}]_vo ,
  M^c(k) := s_F X^c(k) + D^{AES}_c(k) + K^c(k),     m^c := CᴴM^cC ,
```

where every AO `k` derivative is the exact fold `Σ_T (iT_a) e^{ik·T} M(T)` over
the minimum-image family. The last piece is the derivative of the `vo` block of
the `k_c` rotation, obtained the same way from its own defining equation
`ℱ_vv X − Xℱ_oo + G^c = 0`, `X = U^{k_c}_vo`, `G^c = [CᴴF_cC]_vo − [CᴴS_cC]_vo ℱ_oo`:

```text
  [∂_aU^{k_c}]_mi = − [ (∂ℱ)_vv X − X(∂ℱ)_oo + ∂G^c ]_mi / (ε_m − ε_i),
  ∂G^c = [ AᴴF^c + F^cA + CᴴF_{ca}C ]_vo − [ AᴴB^c + B^cA + CᴴS_{ca}C ]_vo ε_o − B^c_vo (∂ℱ)_oo ,
  F^c := CᴴF_cC,  B^c := CᴴS_cC .                                                              (23.10)
```

Every denominator is an occupied–virtual gap, which the periodic electric-field response degeneracy screen
already certifies; nothing divides by an intra-manifold gap, so degenerate
bands at high-symmetry `k` need no special handling. The `oo`/`vv` blocks of
`U^{k_c}` never enter: (23.9) needs only the covariant `vo` block, and the PT
connection `A` enters only through frame-invariant combinations.

#### 23.5 Normalization and sign bookkeeping

* The solver amplitudes are the rotation amplitudes (`U_mi = −𝔉_mi/(ε_m−ε_i)`
  at the non-self-consistent level), unweighted; `w_k` enters through the
  explicit `Σ_k w_k` and through the density images `δP(k) = w_k C M Cᴴ`.
* `⟨P^a, g[P^b, P^c]⟩` is contracted on the BvK supercell, whose trace is
  `N_cells` times the per-cell value; it is divided by `N_cells`.
* `α_{ab} = −2⟨Ω^a, U^b⟩_g` (the periodic electric-field response) and `β_{abc} = −E^{(abc)}` use the same sign
  convention as the molecular `α_{λκ} = −Tr(P^{(F_κ)}h^{F_λ})`,
  `β_{γαβ} = −Tr(P^{(F_αF_β)}h^{F_γ})`.

#### 23.6 Gates

1. **`∂_kU^c` itself** against a central difference in `k` of the
   frame-invariant AO object `Q^{cb}(k) = C_v U^c U^{bᴴ} C_vᴴ`, with the
   amplitudes at `k ± h e_a` from the non-self-consistent interpolant of §23.4
   (eigenvector phases arbitrary — `Q` does not see them); Richardson ratio in
   [3.5, 4.5]. This pins (23.9)–(23.10) including their connection terms.
2. **Big-box limit** (water in an 18 → 28 bohr box): `β^cell → β_mol` of the
   molecular analytic 2n+1 route, shrinking with the box.
3. **Representative independence**: a lattice-vector shift of one atom's AOs
   leaves β unchanged (it moves `X`, `U^k`, every image family and `∂_kU`).
4. **Non-vacuity of (23.7)** on a dispersive crystal: the covariant leg is
   reported separately and must be large against the gate residuals.
5. **Physical oracle** (calibration, `#[ignore]`): the per-unit increment of the
   molecular β of polar oligomers, `β(N+1) − β(N)` along the chain, against the
   periodic `β^cell` of the same chain; the end-charge (depolarization) effect
   decays algebraically with `N` and is extrapolated.

Kleinman symmetry of the static tensor is not a gate of (23.7): the symmetric
form (23.5) sums the operator attachment over all three slots, so it is
permutation symmetric by construction except for the slot of the `g` term.
The asymmetry is measured and reported for that reason only.

#### 23.7 The second-order field response on the `k` stack and the Hellmann–Feynman β

The same functional gives the second-order response `u^{(bc)}` (mixed
partial, CONV-DERIV) in the fixed-virtual-projector form of §3, with the
field's proven zeros (`𝔰 = 0`, no frozen second-order operator). Its
occupied–occupied block is closed form in the PT gauge,

```text
  U^{(bc)}_oo = −½ ( U^{bᴴ}U^c + U^{cᴴ}U^b ),                                                 (23.11)
```

and its virtual–occupied block solves, on the same `k`-stacked operator as
the first-order legs,

```text
  (ε_m − ε_i) U^{(bc)}_mi + [Cᴴ K[δP(U^{(bc)})] C]_mi = −R^{(bc)}_mi ,
  R^{(bc)} = [𝔉^{(bc)}_known]_vo
             + Σ_{(b|c)} { 𝔉^b_vv U^c + i s_F ∂_bU^c − U^c 𝔉^b_oo } ,
  𝔉^{(bc)}_known = Cᴴ ( g[P^b, P^c](k) + K[P^{(bc)}_known](k) ) C ,                            (23.12)
```

with `P^{(bc)}_known(k) = w_k C(𝒰_known f + f 𝒰_knownᴴ + U^b f U^{cᴴ} + U^c f U^{bᴴ})Cᴴ`,
`𝒰_known` carrying (23.11) and a zero `vo` block. The covariant piece
`i s_F ∂_bU^c` is the field operator `s_F i∂_b` acting on the first-order
orbital `u^c` and projected on the virtual span — (23.6) with the bra left
open. Everything in (23.12) is built from objects §23.4 already provides.

Taking `a` as the Hellmann–Feynman index, only the explicit `F_a·B_a` of
(23.1) is differentiated at fixed responses:

```text
  E^{(abc)}_HF = f Σ_k w_k Re { 2 Tr[ω^a_ov U^{(bc)}] + 2 Tr[ω^a_oo U^{(bc)}_oo]
                                + Tr[U^{cᴴ} ω^a_vv U^b] + Tr[U^{bᴴ} ω^a_vv U^c]
                                + i s_F ( Tr[U^{bᴴ} ∂_aU^c] + Tr[U^{cᴴ} ∂_aU^b] ) } ,         (23.13)
```

`ω^a = s_F Ω^a + A^a` the field operator without the response Fock (the
kernel does not carry `F_a` explicitly). The occupied-diagonal derivative
`i s_F Tr ∂_aU^{(bc)}_oo` of `⟨u|i∂u^{(bc)}⟩` is `i` times a real number and
drops out of the real part.

**The interchange gate.** (23.5) attaches the covariant derivative to the
leg of every slot and never solves a second-order equation; (23.13) puts
the derivative into the right-hand side of three different pair solves and
contracts with the bare operator. Their agreement for every `(a; b, c)` to the
response tolerance is a statement about `∂_kU`, `𝔉^b_oo`/`𝔉^b_vv`, the kernel
images and the `g` fold together — none of which the big-box limit sees.
The pair solves are also the object the periodic Raman tensor contracts.

### 22. ECD with London orbitals (origin-invariant length gauge) and magnetic circular dichroism: what exists, what is bounded, what is deferred (serves design §13 "ECD / MCD", §8 ECD rotatory strengths)

#### 22.1 The origin problem of the length-gauge rotatory strength, and the London fix

`magnetic::ecd` computes `R^len_n = −(1/2c)·d_n·ℓ_n` and `R^vel_n = +(1/2cω_n)·w_n·ℓ_n` about one
global origin `O`, and derives the shift `ΔR^len = (1/2c) d·(e × w)` under `O → O + e`
(`R^vel` is origin invariant structurally because `w·(e × w) = 0`). The shift measures the
basis incompleteness — in a complete basis `d = w/ω` and it vanishes — and is a knob a user
cannot set consistently. The London-orbital (GIAO) length-gauge rotatory strength replaces
`⟨n|L_O|0⟩` by the transition moment of the magnetic property gradient of the London
Hamiltonian, which is pair-defined and has no origin at all:

    ℓ^{GIAO}_{n,α} = √2 Σ_k q_{n,k} G_{ai,α} ,   G_{ai,α} := −2c·[Cᵀ(Φ^B_α + K_x^{anti}[A^S_α] − ε_i Σ_α)C]_{ai} ,   (22.1)

i.e. `G` is `−2c` times the right-hand side of the imaginary CPSCF of §8.2 (the B-derivative of
`F − εS` in the London basis with the symmetric reorthonormalization `U_oo = −½Σ_oo`, whose
kernel image `K_x^{anti}[A^S]` is the metric-density term), and `q_n` is the VELOCITY-type
amplitude vector (`X` for TDA, `X − Y` for RPA) exactly as `ecd.rs` uses it for `ℓ` and `w`.
Under `T^mag` alone with every London phase switched off, `G → M_mid` (the pair-midpoint
angular momentum matrix), which is the structural reduction. Then

    R^{len,GIAO}_n = −(1/2c)·d^M_n·ℓ^{GIAO}_n ,   d^M_{n,γ} = s·Σ_k p_{n,k}(CᵀD^M_γ C)_{ai} ,   D^M_{γ,μν} = S_μν (R_ν)_γ ,   (22.2)

with `p_n` the LENGTH-type amplitude vector (`X + Y` for RPA, `X` for TDA), `d^M` the
London-consistent electric transition dipole (the KET-CENTRE Mulliken position — Not the
exact-integral `⟨μ|r|ν⟩` dipole of `ecd.rs`'s `R^len`, and not the symmetrized midpoint
`½(R_μ + R_ν)S_μν` either), and `G` in (22.1) taken without the metric-density exchange image
`K_x^{anti}[A^S]`. Each of those three choices was forced by measurement against the N1 gate
and is derived below: exact-integral `d` + TDA moved by 9.1e-3 relative; RPA + the symmetrized
midpoint dipole + the kernel term moved by 4.4e-2; the form (22.2) is the one that is invariant.

**The gauge analysis (what a rigid translation does to the residue).** Translating the
molecule by `e` acts on every London block by the diagonal gauge `D = diag(e^{iφ_μ})`,
`φ_μ = (1/2c)B·(R_μ × e)` (§14), so at first order in `B`

    ΔS^{(B)} = i[φ̂, S] ,   ΔF^{(B)} = i[φ̂, F] ,   C′ = D†C ⇒ U^g = −i·CᵀSφ̂C =: −iφ̃ᵀ     (φ̂ = diag(φ_μ)).   (22.2a)

In the MO basis, using `FC = SCε`: `Cᵀφ̂FC = φ̃ε`, `CᵀFφ̂C = εφ̃ᵀ`, `Cᵀφ̂SC = φ̃`, `CᵀSφ̂C = φ̃ᵀ`,
so the explicit property gradient of (22.1) changes by

    Δ[Φ − ε_iΣ]_{ai} = φ̃_{ai}ε_i − ε_aφ̃ᵀ_{ai} − ε_iφ̃_{ai} + ε_iφ̃ᵀ_{ai} = −(ε_a − ε_i)·φ̃ᵀ_{ai} = −(D·Λ^g)_{ai} ,   Λ^g := φ̃ᵀ_{ov} ,   (22.2b)

Exactly — the gauge change of the kernel-free property gradient is the bare denominator
operator acting on the gauge rotation of the orbitals, and nothing else. (The first draft of
this paragraph expanded (22.2b) wrongly into symmetric and antisymmetric parts of `φ̃` and
concluded that only the full `D + K̃_anti` was covariant; the measurement corrected it.)
Contracted with the velocity-type amplitude `q_n`,

    q_n·ΔG ∝ −⟨D q_n | Λ^g⟩ = −ω_n ⟨p_n | Λ^g⟩        if and only if  D q_n = ω_n p_n ,                   (22.2c)

which is the RPA equation `(A − B)(X − Y) = ω(X + Y)` of this crate: `response::rpa` builds
`A − B = Δε` unless `include_antisym_exchange` is set, so the velocity and length vectors
of an RPA state are related by the bare denominators. Two consequences: (i) the covariant
property gradient is the KERNEL-FREE one — adding `K_x^{anti}[A^S]` to `G` would need the same
kernel inside the RPA's `A − B` to be cancelled by (22.2c), and with `A − B = Δε` it leaves an
exchange-sized residual (measured: part of the 4.4e-2 above); should `response::rpa` ever
carry the anti-Hermitian kernel of §8.2, `G` must carry it too — the two readings must be one; (ii) for TDA (`q = p = X`, `AX = ωX` with the
SYMMETRIC-sector `A`) no such identity holds and the residue is not covariant — the
London-orbital analogue of the known fact that CIS/TDA rotatory strengths are not
origin-independent with London orbitals while RPA ones are. Finally

    ⟨p_n | Λ^g⟩ = s·Σ_k p_k (CᵀSφ̂C)_{ai} = (1/2c)(e × B)·d^M_n ,                                            (22.2d)

using `B·(R × e) = (e × B)·R`: the gauge object is the KET-CENTRE Mulliken transition dipole
`Σ_{μν} P^p_{μν} S_{μν} R_ν` (the centre of the AO on the occupied side of `S`), not its
symmetrization — the two differ by `Σ_k p_k Λ_k` with `Λ` the antisymmetric part of `φ̃`, which
does not vanish. Hence `Δℓ^{GIAO}_n = ω_n (e × d^M_n)` (RPA), and

    ΔR^{len,GIAO}_n = −(1/2c)·d·Δℓ^{GIAO}_n ∝ ω_n·e·(d^M_n × d) ,                                          (22.2e)

which vanishes for every `e` if and only if the electric dipole `d` in (22.2) is `d^M` itself.
That is why (22.2) carries the ket-centre `d^M`: in a parameterized London model the only
gauge-consistent position representation is the one the phase is built on. The TDA value is
still reported, with a warning and its measured translation change, never as an origin-free
number. None of this makes the length and velocity gauges agree: their difference is still
the finite-basis `d ≠ w/ω`, reported as the gauge ratio, never gated.

**What is not pinned by the invariance gate, stated explicitly.** (22.1) uses the symmetric
connection (`ε_i` on the metric term, the CPSCF's RHS). The residue of `⟨⟨μ; m⟩⟩_ω` in a
perturbation-dependent basis can be written in other connections (e.g. `½(ε_a + ε_i)`), which
differ by `½(ε_a − ε_i)Σ_ai` — a term proportional to the RPA diagonal. All connections are
pair-defined, so N1 cannot tell them apart. The identity that can is the static sum rule
`Σ_n |q_n·V|²/ω_n = V·Ũ^B` over the full RPA manifold, with `V` the same vector on both sides:
it holds with the CPSCF's own `V` (it is the spectral form of `(A − B)⁻¹`) provided the RPA
`A − B` and the imaginary-sector operator `D + K̃_anti` are one operator. With the exchange kept
in `A − B` they are: `rpa.rs` and `Im F_x(S, iA)` apply the same kernel (§15.8). That gate is
the London-orbital ECD sum-rule gate.

**Original single-kernel prototype.** The construction
(22.1)–(22.2) was built (`magnetic::ecd::london`, test-only) and its structural gates pass at
round-off — the `T^mag` reduction `G(PlusTmag) − G(Inheritance) = M_mid` at 2.9e-16, the
complete-manifold completeness `Σ_n X_{n,k}ℓ_n = √2 G_k` at 1.3e-15 — but the defining gate,
invariance under a rigid translation, fails: **9.3e-3 relative** on H₂O₂ (RPA, 4 states,
translation `(0.37, −1.21, 0.83)` bohr) with the covariant construction of (22.2); 4.4e-2 with
the symmetrized midpoint dipole plus the metric-density kernel; 9.1e-3 with the exact-integral
dipole and TDA. The reason is exact, not numerical: (22.2c) needs `D q_n = ω_n p_n` and the
gauge change of the explicit exchange Fock to be `−D`-shaped — but the explicit first-order
exchange Fock is a fixed-`P` derivative of a sesquilinear functional, so its gauge change carries
the extra `−K_x^{anti}[[φ̂, P]] = −K̃_anti Λ^g` (the exchange kernel on the gauge density), and
the residue can cancel that only if the RPA operator is `A − B = D + K̃_anti`. This crate's RPA
prototype used `A − B = Δε`, leaving the exchange-sized residual
`⟨q_n|K̃_anti Λ^g⟩`. Its test retains the measured 9.3e-3 translation defect.

**London RPA.** The length-gauge implementation solves
\(K_+ Z_n=\omega_n D_n\), \(K_-D_n=\omega_n Z_n\) with
\(Z_n^\mathsf{T}D_n=1\). The restricted even kernel comes from self-consistent
electric response. The odd kernel comes from imaginary antisymmetric exchange
on the same SCF reference. The electric vertex is the AO position integral,
including the site-diagonal overlap shift in the semiempirical dipole convention.
For each Cartesian magnetic direction, let \(\Sigma\) be the imaginary overlap
derivative and let \(g\) include the explicit fixed-density magnetic Fock
derivative, the odd Fock response to the occupied overlap derivative and
\(-\varepsilon_i\Sigma\). The time-dependent basis contributes
\(T=\Sigma/2-(\mathbf R_{\rm mid}\mathbin{\times}\mathbf r)/(2c)\).
The electric vertex is \(\sqrt2\,Z_n^\mathsf{T}\mathbf r\) and the magnetic
vertex is \(\sqrt2(D_n^\mathsf{T}g-\omega_nZ_n^\mathsf{T}T)\). Their scalar
product gives the rotatory strength in \((e\,\mathrm{bohr})^2\).
The individual magnetic vector depends on the chosen origin.
The dynamic basis and residue follow [Pecul, Ruud, and Helgaker](https://doi.org/10.1016/j.cplett.2004.03.008),
[Thorvaldsen et al.](https://doi.org/10.1063/1.2996351) and
[Krykunov and Autschbach](https://doi.org/10.1063/1.2210474).

The unrestricted spin-conserving space contains both same-spin excitation
blocks. The even kernel couples their density changes and the odd kernel
applies the exchange response of each spin separately. The transition
vectors have unit spin-orbital weight in this representation.

The operator-valued phase uses analytic derivatives of the overlap, H0,
the two dipole-field origins of its anisotropy, site-centred AES multipoles,
the ACP rows, and all exchange metric slots. At fixed real density the
explicit first-order change of the SCC variables vanishes by transpose
parity. Their scalar potentials still multiply the first derivatives of
their AO operators. The same metric derivative enters the orbital response
and the time connection. See [Ditchfield](https://doi.org/10.1080/00268977400100711).

The reference is a field-free molecule in the gas phase with integer
occupations. In chiral restricted H₂O₂ at a 90° HOOH
dihedral, the first four poles agree with a direct NumPy diagonalization of
the complex finite-field and finite-density Fock response within
\(1.54\times10^{-13}\) hartree, \(5.06\times10^{-14}\) in oscillator strength,
and \(3.15\times10^{-15}\) in rotatory strength. Two rigid translations give
relative scalar defects of \(1.15\times10^{-11}\) and \(2.17\times10^{-11}\).
Reflection reverses each strength within \(5.61\times10^{-15}\) relative.

For the collinear H₂O₂⁺ doublet, displacing the last hydrogen of that
geometry by `(0.32, 0.16, 0.08)` bohr stabilizes the RPA. The independent
complex RPA matrix uses Fock differences at signed fields of
`0.16, 0.08, 0.04, 0.02` Gaussian atomic units and two spin-density
steps of `1e-4, 2e-4`. A direct diagonalization of the 90 by 90 response
matrix agrees with the first four residues. The maximum differences in
`(omega, f, R)` are `(1.921e-13, 1.085e-13, 6.761e-15)` for the pair-midpoint
phase and `(1.322e-13, 8.509e-14, 7.270e-15)` for the operator-valued phase,
with energy in hartree and rotatory strength in `(e bohr)²`.
The strongest operator-valued rotatory strength is `1.035146465e-3`
in magnitude. Two translations and reflection agree within `3.122e-15`
after applying the reflection sign.

At `B = (0.3, -0.2, 0.5)` Gaussian atomic units, the independent density
differences for water verify the operator-valued Fock in every real and
imaginary Hermitian direction. The maximum Richardson difference is
`1.143e-12` hartree and the largest imaginary AES moment is `2.695e-3`.
The finite-field H0 anisotropy integrals agree with their independent
analytic derivative within `2.891e-19` hartree per Gaussian atomic unit
of field. These validations involve molecular references.

#### 22.2 Molecular Faraday coefficients from the singlet TDA spectrum

Take the difference of circular dipole strengths with polarizations
\((d_x\pm i d_y)/\sqrt{2}\), where \(z\) is the direction of the static
orbital field. Then \(I_+-I_-=-2\operatorname{Im}(d_x^*d_y)\). Averaging the
three cyclic field axes gives the isotropic coefficients. At zero field
the derivative of the band profile is \(-A f' + B f\), with \(f\) evaluated
at the frequency relative to the band centre. The population coefficient
\(C\) is zero for the nondegenerate restricted ground state. The field is
in Gaussian atomic units. This convention follows the spectral and
magnetic response formulations of [Stephens](https://doi.org/10.1063/1.1673514)
and [Kjærgaard et al.](https://doi.org/10.1021/ct9001625).

The molecular SCF uses the pair-midpoint London phase \(\Theta\) and the
orbital kinetic extension. The TDA kernel is the spin-adapted singlet
kernel of the ordinary zero-field TDA, continued to finite field through
the projection \(D\mapsto\Theta\circ\operatorname{Sym}(\Theta^*\circ D)\).
Here \(\circ\) is elementwise multiplication and \(\operatorname{Sym}\)
averages with the transpose. Pulled back to symmetric matrices, the
kernel bilinear form is field-even by time reversal. Its first derivative
therefore comes from the change of its two transition vectors.

Write \(V_{ai}=\operatorname{Sym}(c_a c_i^\mathsf{T})\), and
\(W_{ai}=\operatorname{Sym}(\dot c_a c_i^\mathsf{T}-c_a\dot
c_i^\mathsf{T}-\theta\circ c_a c_i^\mathsf{T})\), with the dot denoting
the orbital coefficient derivative divided by \(i\) and
\(\theta=\partial_B\Theta/i\) at zero field. The magnetic CPHF solve
provides the occupied–virtual coefficient derivative, and metric
parallel transport completes the occupied and virtual blocks. Its Fock
derivative includes the imaginary density response. In that basis the
first TDA derivative divided by \(i\) is the real antisymmetric matrix

\[
D_{ai,bj}=\delta_{ij}\dot F_{ab}-\delta_{ab}\dot F_{ji}
+\langle K[V_{ai}], W_{bj}\rangle
-\langle W_{ai}, K[V_{bj}]\rangle .
\]

The ordinary dipole transition is \(\sqrt 2\langle r,V_{ai}\rangle\) and
its first magnetic derivative divided by \(i\) is \(\sqrt 2\langle
r,W_{ai}\rangle\). The electric dipole origin is the geometric centroid.
The degenerate band sum for \(A\) contracts \(D\) between the two
transverse dipole vectors projected on the band. The \(B\) term combines
the dipole derivative with the eigenprojector derivative. The latter
uses denominators \(\Omega_p-\Omega_q\) between a root in the band and
each root outside that band. Complete bands are returned even when the
last requested root falls inside a degenerate eigenspace. The dense
calculation retains the full virtual space for the resolvent sum.

**Numerical checks.** The independent reference reconverges the complex
SCF at both signs of each field step, forms a complex TDA matrix by
central density derivatives of the finite-field Fock, and diagonalizes
it. The probe step in density is \(2\times10^{-4}\). The field steps are
\(0.24, 0.12, 0.06, 0.03\) Gaussian atomic units. For CO at \(2.132\) bohr,
the lowest bright \(\Pi\) band has \(A=-7.67211027\times10^{-4}\). The
axial Zeeman closed form gives \(-7.67211038\times10^{-4}\). The largest
Richardson differences for CO are \(9.12\times10^{-15}\) in \(A\) and
\(2.99\times10^{-10}\) in \(B\). For water the largest \(B\) is
\(2.42\times10^{-2}\) in magnitude and its largest Richardson difference
is \(1.56\times10^{-10}\). The water bands have isolated roots; extrapolating
their first spectral moment gives an \(A\) residual of
\(1.98\times10^{-12}\). A rigid translation by \((1.12,-0.41,0.67)\) bohr
changes the Faraday coefficients by at most \(2.29\times10^{-16}\).

**Restricted singlet RPA.** At zero field the position and momentum
eigenvectors satisfy \(K_+ Z=\omega D\), \(K_-D=\omega Z\), and
\(Z^\mathsf{T}D=1\), with both parity kernels of the same SCF functional.
In the parity basis the first-order magnetic Hessian has off-diagonal
blocks \(-i L^\mathsf{T}\) and \(iL\). The real block \(L\) contains
the first-order orbital Fock, the change of both orbital projectors, the
pair-local phase derivative and the exchange overlap and charge derivatives.
For positive roots let \(G_{mn}=D_m^\mathsf{T}LZ_n\). The perturbation matrix
is \(i(G-G^\mathsf{T})/2\). Mixing with a negative-frequency pole adds
\((G_{mn}+G_{nm})/[2(\omega_n+\omega_m)]\) times its zero-field electric
moment to the imaginary part of the transition derivative. The direct
electric derivative contracts with \(D\), and the zero-field electric
moment contracts with \(Z\). Use the complete projector of a degenerate
band in both Faraday terms.
[Seth and Ziegler](https://doi.org/10.1063/1.2772849)
derive magnetically perturbed TD response. The spectral decomposition follows
[Seth et al. for the A term](https://doi.org/10.1063/1.2933550) and
[Seth et al. for the B term](https://doi.org/10.1063/1.2901967).

Complex SCF and complex RPA at both signs of the four Gaussian atomic field
steps 0.24, 0.12, 0.06 and 0.03 provide an independent benchmark. On CO the
largest A and B coefficients are \(4.94\times10^{-4}\) and \(4.50\times10^{-4}\).
The corresponding maximum Richardson discrepancies are
\(8.18\times10^{-15}\) and \(1.47\times10^{-11}\). For water the isolated
lines have zero A, with a maximum Richardson residual \(8.99\times10^{-13}\).
The largest water B is \(2.41\times10^{-2}\), with a maximum Richardson
discrepancy of \(1.70\times10^{-10}\). Both molecules keep their complete
band coefficients under rigid translation. A has units
\((e\,\mathrm{bohr})^2\,\mathrm{Eh}/B_\mathrm{au}\) and B has units
\((e\,\mathrm{bohr})^2/B_\mathrm{au}\).

**Collinear spin.** The occupied–virtual space includes spin-conserving
transitions in both channels. The even kernel couples the two density
responses through their total charge, per-spin exchange charge chains and
magnetization. The odd kernel acts on the orbital current in each spin
channel. The TDA resonant block is `(K₊ + K₋)/2`; RPA retains both
parities and both frequency signs. Electric moments carry the occupation
of one electron per spin orbital. A scalar spin Zeeman shift cancels
within each spin-conserving transition. For orbitally nondegenerate ground
states, a pure spin multiplet has identical orbital dipole strengths in
each spin orientation and hence zero population C. This follows from the
spin selection rules of the orbital Hamiltonian.

The NH₂ doublet was checked by independent reconverged complex UHF at
each field and a complex TD eigenproblem constructed by separate
Hermitian probes of each spin-density matrix. Across the first six
roots, at fields of 0.24, 0.12, 0.06 and 0.03 Gaussian atomic units on
both signs, the largest Richardson difference for B was 8.45e-10 (TDA)
and 6.29e-11 (RPA), on scales 1.19e-2 and 7.93e-3. The largest A
residuals for the isolated roots were 2.70e-12 and 1.62e-13.
The rigid translation test preserves the same coefficients.

**Scope.** The molecular orbital calculation uses a zero-magnetic-field
reference with integer occupations and a stable spin-conserving TD
spectrum. The collinear route requires a resolved gap within each active
spin channel. Spin-flip, thermally occupied orbital multiplets and
periodic orbital-field spectra require separate Hamiltonians.

#### Atomic Faraday C term

The [frozen ionic-core spin–orbit ECP](ionic-effective-cores.md#atomic-spin-orbit-lines)
gives complete multiplets for Fr, Ra⁺, and Lr¹⁶⁺ with one active electron.
Let \(d=2J_g+1\) be the initial degeneracy and let \(Z_g\) be the projection
of \(\mu_B(L_z+g_e S_z)\) onto that multiplet. The one-electron Hamiltonian
there is \(E_g I+B Z_g\). The circular dipoles are
\(D_\pm=(D_x\pm iD_y)/\sqrt{2}\). The final projector \(P_f\) contains all
magnetic substates of a single level and the circular strength operator is
\(R_f=D_+^\dagger P_fD_+-D_-^\dagger P_fD_-\).

Differentiating the normalized Boltzmann density gives
\(\rho'_g(0)=-(Z_g-I\,\mathrm{Tr}(Z_g)/d)/(d\,k_B T)\). The resulting
coefficient and contribution to the slope of \(I_+-I_-\) are

\[
 C_f=-\frac{1}{d}\mathrm{Tr}\!\left[
     (Z_g-I\,\mathrm{Tr}(Z_g)/d) R_f\right],
 \qquad
 \left.\frac{d(I_+-I_-)}{dB}\right|_\mathrm{population}=\frac{C_f}{k_B T}.
\]

This trace is invariant under a unitary change of the ground-multiplet
basis and a common Zeeman energy shift. The spherical model evaluates
it on the field axis. Both orbital and spin contributions use the
Gaussian convention \(\mu_B=1/(2c)\). The coefficient has units
\((e\,a_0)^2 E_h\) per Gaussian atomic unit of field. The slope has units
\((e\,a_0)^2\) per field unit. The derivative applies when the Zeeman
splitting is small compared with \(k_BT\) and the ground multiplet is
thermally isolated. The temperature applies to populations only. The
field derivative of the transition operator and the shift of line
positions belong to the separate \(B\) and \(A\) coefficients.
[Stephens, 1970](https://doi.org/10.1063/1.1673514) and
[Neese and Solomon, 1999](https://doi.org/10.1021/ic981264d).

The independent check uses the Cartesian spinor line strengths from the
PySCF/SciPy fixtures and the coupled angular momentum trace
\(\langle{\bf J}_g\cdot{\bf J}_{\mathrm{photon}}\rangle=
[J_f(J_f+1)-J_g(J_g+1)-2]/2\). The francium finite-field reference
diagonalizes uncoupled \(\lvert m_l,m_s\rangle\) blocks and recomputes
the Boltzmann populations for both field signs. Subtracting the
equal-population signal at the same field isolates the population
contribution. With a common radial dipole and a complete spin-independent
final manifold the summed C term vanishes.

#### Molecular Faraday C in a correlated active space

The complete determinant space contains a fixed number of active electrons
in the selected spatial orbitals and includes all spin projections. Its
physical Gaussian orbitals are taken from a separate restricted g-xTB guide.
Let \(F_\mathrm{guide}\) be the projection of the guide Fock and
\(P_\mathrm{guide}\) its active-space determinant density. The active
one-body operator is
\(h=F_\mathrm{guide}-F_\mathrm{HF,active}[P_\mathrm{guide}]+H_\mathrm{SO}\).
The two-body operator is the Gaussian Coulomb repulsion evaluated in this
space. Its Hartree–Fock field recovers the guide Fock at the guide density
when the spin–orbit field is zero. Orbitals below the active window are frozen
doubly occupied, and those above it are excluded. This is a fixed-orbital
complete active-space CI. See the complete active-space construction of
[Roos, Taylor and Siegbahn](https://www.sciencedirect.com/science/article/pii/0301010480800450).

The Zeeman derivative is the determinant-space one-body operator
\(\mu_B \sum_i({\bf L}_{i,O}+g_e{\bf S}_i)\), with the origin \(O\) at
the molecular centroid. This defines a co-translating centroid gauge
for the finite active-space model. The electric operator is the molecular
length-gauge dipole in the same orbitals. The supplied on-site SOC, the real
one-body part and the Coulomb operator obey time reversal. The calculation
measures this symmetry, with opposite parity for the magnetic operator.
The odd-electron space therefore resolves Kramers multiplets. Field derivatives
of the orbitals and active Coulomb integrals are outside this frozen
Hamiltonian's definition.

The molecular \(C_f\) uses the same normalized ground-space trace above.
It is the average of the three field-axis coefficients with the two transverse
circular polarizations for each axis. The initial and final projectors include
every eigenstate at the respective degenerate energy. At finite temperature
the full active-space Gibbs partition gives a ground-manifold probability
\(p_g\). Time reversal forces the zero-field mean Zeeman derivative to vanish,
so the full Gibbs weight gives \(p_g C_f/(k_BT)\) for the population of lines
originating in the ground manifold. The report also gives the conditional
slope \(C_f/(k_BT)\) and the energy gap to the next manifold. The temperature
used for this statistical calculation is separate from the electronic
temperature of the restricted guide. The molecular Curie calculation
reports the population contribution of the selected initial manifold.

The OH doublet validation used five active electrons in four spatial orbitals,
a frozen lowest orbital, and a declared oxygen p-shell SOC of 0.020 hartree.
The strongest of the first six bands has `C = +2.976412609e−5`
`(e bohr)² hartree per Gaussian atomic unit of field` at a gap of
0.1498686 hartree. The next initial-state multiplet is 0.01983313041 hartree
above the ground multiplet. Independently diagonalizing the CI Hamiltonian
at signed fields of 0.040, 0.020, 0.010 and 0.005 Gaussian atomic units, then
recomputing the two circular strengths and Gibbs probabilities, gives maximum
Richardson differences of 2.6436e−9 at 500 K and 8.4149e−13 at 4000 K in
`(e bohr)² per Gaussian atomic unit of field`. The ground probabilities at
those temperatures are 0.999996368 and 0.827164154. Both the conditional and
full Gibbs slopes were checked on all six bands. The H₃ spin doublet with
zero orbital SOC gives the zero contrast control. The calculated OH intensities
change with the active window, so this is a finite-model validation.

#### 23.8 The interchange gate re-read: the two routes differ by a grid sum of total `k` derivatives, and by nothing else (the "standing defect" resolved by derivation and measurement)

**The record.** Gate 4 of §23.6 (the symmetric (23.5)+(23.7) against the Hellmann–Feynman
(23.13)) was as a standing defect: on distorted NaCl `[3,1,1]` the two
routes differed by `5.269e-1` relative with the covariant legs in and by `5.995e-6` with them
dropped, and the HF route's own Kleinman asymmetry was `7.904e-1`. Component by component the
picture is sharper than the maximum: **every diagonal component agrees** (`β_xxx` to `6e-6`,
`β_yyy` to `3e-6`) and every mixed component disagrees, on `[3,1,1]`, `[2,2,2]`, `[3,3,1]` and
`[3,3,3]` alike; the symmetric route's covariant leg is three times the HF route's explicit one
(`8.116e3` against `2.705e3`, three slots against one) — so the legs are the same objects and the
question is how the three slots reach the HF route.

**The derivation.** Write the covariant part of the symmetric tensor (23.7) as its three slot
terms, `S_{abc} = s_F f Σ_k w_k Re i Σ_{(a|bc)} (Tr[U^{bᴴ}∂_aU^c] + Tr[U^{cᴴ}∂_aU^b])`. In the HF
route the slot-`a` term is present verbatim, and the slot-`b`, slot-`c` terms arrive through the
pair solve: `L U^{(bc)} = −R^{(bc)}` with `L` the (self-adjoint) first-order operator, so with
`L U^a = −ω^a_vo` the contraction `2 Re Σ_k w_k Tr[ω^a_ov U^{(bc)}]` equals
`2 Re Σ_k w_k ⟨U^a, R^{(bc)}⟩`, whose covariant part is
`2 s_F f Σ_k w_k Re i (Tr[U^{aᴴ}∂_bU^c] + Tr[U^{aᴴ}∂_cU^b])`. The difference of the two routes is
therefore

```text
  S_{abc} − H_{abc} = s_F f Σ_k w_k Re i ( Tr[U^{cᴴ}∂_bU^a] − Tr[U^{aᴴ}∂_bU^c]
                                           + Tr[U^{bᴴ}∂_cU^a] − Tr[U^{aᴴ}∂_cU^b] ) .           (23.14)
```

With `G_{a;bc}(k) := ∂_b Tr[U^{cᴴ}U^a] = conj Tr[U^{aᴴ}∂_bU^c] + Tr[U^{cᴴ}∂_bU^a]`, the first pair
is `G_{a;bc} − 2 Re Tr[U^{aᴴ}∂_bU^c]`, and `Re i · (real) = 0`, so

```text
  β^{sym}_{abc} − β^{HF}_{abc} = s_F f Im Σ_k w_k ( ∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a] ) .     (23.15)
```

The right-hand side is the imaginary part of the trapezoidal grid sum of the total `k`
derivative of a smooth BZ-periodic function. It is exactly zero on every diagonal component
(`Tr[U^{aᴴ}U^a]` is real), which is why `β_xxx` and `β_yyy` agree; on a mixed component
`Tr[U^{cᴴ}U^a]` has an imaginary part that is odd under `k → −k` (time reversal takes `U(k)` to
its conjugate), whose derivative is even and whose grid sum is a quadrature residue — not the
exponentially small one of §23.3's argument, because on a `[3,1,1]` torus the `y` and `z`
derivatives are sampled at one point, where "the grid sum of a derivative" is the derivative
itself. The `covariant_imaginary` diagnostic of §23.3 measures the real part of the same sums
(`Im i·G = Re G`), which is why it read `1e-15` throughout and could not see this.

**What is and is not a defect.** Neither route is wrong: (23.5) and (23.13) are two
discretizations of the same third derivative that coincide when `Σ_k w_k ∂_k(·) = 0`, i.e. in the
dense-`k` limit, and (23.15) is their exact difference on any grid. The symmetric route is
permutation symmetric by construction; the HF route's Kleinman asymmetry is (23.15) taken
between index orders, and is a measurement of the grid, not of the assembly. (23.15) is
therefore promoted to a reported diagnostic of every periodic `β`
(`PeriodicHyperpolarizability::interchange_residue`, the largest `|·|` of (23.15) over the 27
components): a number the user must see shrink with the replication before the tensor is quoted
as converged, exactly as `ε∞` "converges to its dense-`k` limit in this number".

**The corrected gate.** Gate 4 asserts (23.15) — `|β^{sym} − β^{HF} − Δ| ≤ 1e-7·|β|` component
by component with `Δ` built from the legs alone — on `[3,1,1]` and `[2,2,2]`, asserts the
residue is NON-vacuous there (so the identity is tested where it matters), asserts it vanishes
on the diagonal to `1e-12`, and keeps the two arms the old gate had (the routes agree to
`6e-6` with the covariant pieces dropped; the symmetric tensor is Kleinman symmetric to
machine precision).

#### 23.9 The collinear open-shell cell: the same three changes as everywhere else (open-shell periodic β)

The per-spin periodic `β` (`dfpt::field_beta_unrestricted`) is (23.5)+(23.7) written per channel
on the periodic open-shell response two-spin `k` stack, and the closed-shell assembly is restricted-specific in the
same three places §33.5 found for the Cotton–Mouton assembly: (1) every per-`k` object —
`C^σ(k)`, the PT rotation, `Ω^σ`, `U^{c,σ}`, `∂_kU^{c,σ}` of (23.9)–(23.10), the context —
is the channel's own with `f = 1`, and the channels are summed (bitwise the restricted weight
`f = 2` when they coincide); (2) the kernels couple the channels — the first-order legs are
solved with the coupled UCPHF kernel, the response Fock inside `𝔉^{c,σ}` is the coupled image,
and the third kernel is `g_σ[P^b, P^c]` with both channels' densities inside, contracted per
channel, `⟨P^a, g[P^b,P^c]⟩ = Σ_σ Tr(P^{a,σ} g_σ) / N_cells`; (3) nothing else: the covariant
leg, the multiplier term `𝔉^{a,σ}_oo`, the interchange residue (23.15) and
`α^cell = −2⟨Ω, U⟩_g` keep their form per channel. Every field frozen object is still a proven
zero for both spin Focks. Gates: the closed-shell limit (`force_unrestricted` through the
per-spin assembly against the restricted one, 3.955e-10 relative on distorted NaCl
`[2,2,2]`), the big-box limit of the H₃ doublet against the molecular open-shell analytic `β`
(2.550e-2 at 20 bohr → 7.195e-3 at 30 bohr), and the H₃ doublet chain
(non-vacuous, Kleinman symmetric, residue 1.9e-22 relative).

### 24. The frequency-dependent second hyperpolarizability `gamma(-omega_sigma; omega_1, omega_2, omega_3)` — which frequency every object carries, the pairing identity that makes the assembly well posed, and the three resonance conditions of THG (serves design §13 row `gamma`, §10 dynamic polarizability; built on §6 and §3)

Third-harmonic generation `gamma(-3w; w, w, w)` and the optical Kerr effect
`gamma(-w; w, w, -w)` are the same tensor at different arguments. This section
derives what changes when the static `2n+2` assembly of §6 is given
frequencies, and — because it is the part that decides whether the
implementation is right — exactly which frequency each object carries.

#### 24.1 Why the frequencies attach to the objects and not to the assembly

The variational quantity for a periodically perturbed state is the QUASI-ENERGY
`Q`, the time average of the Frenkel Lagrangian, and the `2n+1` / `2n+2` rules
of §1 hold for it verbatim: `Q` is stationary in the same variables, so its
fourth derivative needs the response only to second order. What changes is that
a first-order response driven at frequency `w` oscillates at `w`, so its
equation carries the metric term `-w S^[2]` that the static one does not:

    [ E^[2] - w_b S^[2] ] U^b(w_b) = -V^b .                                   (24.1)

Everything else in the §6 term table — `F_frozen`, the kernels `K`, `g`, `h`,
the constraint terms — is a derivative of the TIME-INDEPENDENT energy
functional with respect to `P` and `F`. Those operators do not know about `w`.
**So the frequency dependence of `gamma` enters only through which response
object is substituted into the static term table.** That is the whole content
of this section, and it is what makes the implementation a re-labelling of
§6's assembly rather than a new assembly.

#### 24.2 The paired real form is even in `w`, so the label is `w^2`

§10 dynamic polarizability's contracted pair equation (the one `response::dynamic_polarizability`
solves, and the one whose derivation is in that module's docs) is

    [ (A+B) - w^2 D^{-1} ] Z(w) = -V ,    D = (A-B) = diag(eps_a - eps_i) ,   (24.2)

obtained by eliminating `X - Y` from the two Casida rows. `w` appears only as
`w^2`. Two consequences the implementation depends on:

1. **`U^b(-w) = U^b(+w)`.** The real, undamped, off-resonant first-order
   response is an even function of its frequency. So a leg at `-w_sigma` and a
   leg at `+w_sigma` are the same object, and the four legs of `gamma` can be
   labelled by `|w|` alone. *(Corrected by §24.10: this is true of the solved
   half `Z` — so one solve per `|w|` stands — and false of the leg the
   assembly consumes, whose odd half `D = wΔ⁻¹Z` flips sign with `w`. §24.9
   measured the consequence.)*
2. **`w = 0` is not a limit but a case.** At `w = 0` the shift term is skipped
   rather than added as an exact zero, so the static objects are recovered
   BIT-IDENTICALLY (the same choice `dynamic_polarizability` already makes).
   This is what turns "the static limit" into an identity gate against the
   existing static `gamma` instead of a plot.

#### 24.3 The frequency of every object, and the pairing identity

Write the four legs as (index, frequency) pairs

    a = (alpha, -w_sigma) ,  b = (beta, w_1) ,  c = (gamma, w_2) ,  d = (delta, w_3) ,

with the sum rule `w_sigma = w_1 + w_2 + w_3`, i.e. the four leg frequencies
sum to zero. This is the standard `gamma(-w_sigma; w_1, w_2, w_3)` notation and
the sum rule is what makes the four legs interchangeable as (index, frequency)
pairs — it is asserted in code, not assumed.

* **First-order legs.** `U^a` at `w_sigma^2`, `U^b` at `w_1^2`, `U^c` at
  `w_2^2`, `U^d` at `w_3^2` (using 24.2's evenness for the negative one).
* **Second-order pairs.** A second-order response oscillates at the sum of its
  two legs, so `U^{(xy)}` carries `(w_x + w_y)^2`.

Now the identity that makes the §6.3 pairing term well posed. §6.3 pairs the
six second-order objects as `(ab)|(cd)`, `(ac)|(bd)`, `(ad)|(bc)` and asserts
`rho^{(cd)}(x^{(ab)}) = rho^{(ab)}(x^{(cd)})`. For that to be a statement about
One frequency-consistent object, the two members of a pairing must carry the
Same frequency. They do, and the sum rule is exactly why:

    (w_a + w_b) = -w_sigma + w_1 = -(w_2 + w_3) = -(w_c + w_d) ,

so `(w_a + w_b)^2 = (w_c + w_d)^2`. **Each of the three pairings carries one
frequency, shared by both of its members.** A calculation whose pairings did
not satisfy this would not be a `gamma` at those arguments at all, so the
implementation asserts the three equalities rather than trusting the arithmetic
that produced the frequency list.

#### 24.4 The two named cases, worked

**Third-harmonic generation, `gamma(-3w; w, w, w)`.** Leg frequencies
`(-3w, w, w, w)`; sum zero.

| object | frequency | count |
|---|---|---|
| first-order, output leg | `3w` | 1 leg (3 axes) |
| first-order, input legs | `w` | 3 legs (3 axes) |
| second-order pairs `(a,b)`, `(a,c)`, `(a,d)` | `-3w + w = -2w` | at `(2w)^2` |
| second-order pairs `(b,c)`, `(b,d)`, `(c,d)` | `w + w = 2w` | at `(2w)^2` |

All six pairs sit at `2w` — the pairing identity above, in this case reading
`(-2w)^2 = (2w)^2` three times. Note that the pairs are not all the same
Object: a `(3w, w)` pair and a `(w, w)` pair are driven by different
first-order legs, so they carry the same frequency and different values.

**Optical Kerr effect, `gamma(-w; w, w, -w)`.** Leg frequencies `(-w, w, w, -w)`;
sum zero. Pairs: `(a,b)`, `(a,c)`, `(b,d)`, `(c,d)` at `0` (static objects,
bit-identically so by 24.2 item 2), and `(a,d)`, `(b,c)` at `(2w)^2`. So the
Kerr tensor is built from four static pairs and two `2w` pairs — which is why
it is cheaper than THG at the same `w` and why its static limit is reached
"sooner" as `w -> 0`. *(Withdrawn by §24.10.5: the four zero-frequency pairs
have dynamic legs, so they carry the legs' `−DD` terms and an odd half of
their own; they sit at frequency zero without being static objects.)*

#### 24.5 The resonance conditions — Three for THG, two for Kerr

Every object in 24.3 is a solve of (24.2), and (24.2)'s operator loses positive
definiteness exactly when its frequency reaches the lowest RPA excitation
`w_1^{RPA}` (Sylvester, as §10 dynamic polarizability records: the operator is a congruence of
`Omega - w^2`). So `gamma` has a pole wherever any of its objects is resonant,
and the conditions are read straight off the table in 24.4:

* **THG**: `w = w_I` (one-photon, from the input legs), `2w = w_I`
  (two-photon, from the pairs), `3w = w_I` (three-photon, from the output leg).
  In terms of the scan variable the resonances are at `w = w_I`, `w_I/2` and
  **`w_I/3`** — and the three-photon one is the lowest, so a THG scan starting
  from zero meets a divergence at a third of the lowest excitation energy. That
  is the physically interesting statement about THG and it is a prediction of
  the frequency bookkeeping, not an input to it.
* **Kerr**: `w = w_I` and `2w = w_I`, i.e. `w = w_I` and `w_I/2`. There is no
  three-photon condition because no object sits at `3w`.

**This is a prediction that can be checked.** The pole locations come from the
RPA spectrum, which the crate computes independently
(`response::rpa` through `dynamic_polarizability::rpa_field_spectrum`), while
the divergence of `gamma` comes from the assembly. Measuring where the computed
`gamma` blows up and comparing it with `w_I/3`, `w_I/2`, `w_I` is a gate on the
frequency bookkeeping that the static limit cannot provide (at `w = 0` every
label collapses and the bookkeeping is invisible).

#### 24.6 What Kleinman symmetry means at finite `w` — a dispersion measure, not an error

§6.4's Kleinman gate says the static `gamma` is symmetric under all 24
permutations of `alpha beta gamma delta`, and measures the residual because the
assembly is written non-symmetrically. At finite frequency that is false by
construction: the tensor is symmetric only under permutations of the four
(index, frequency) pairs, so permuting indices while holding frequencies fixed
relates different physical components. For THG the three input legs share `w`,
so `gamma(-3w; w,w,w)` is symmetric in its last three indices but not in the
first; for Kerr only the two `+w` legs are interchangeable.

So the finite-`w` Kleinman residual must be reported as what it is — a measure
of dispersion, which vanishes as `w -> 0` and grows as a resonance is
approached — and must not be used as an error tolerance. The gate that
survives at finite `w` is the intrinsic permutation symmetry (permuting legs
with their frequencies attached), which is a genuine identity and is asserted.

##### 24.6.1 Two identities, not one — and the second one is an open question

"Permuting legs with their frequencies attached" is two statements, and the
implementation must not average them into one number, because the assembly
treats them differently.

* **Input-leg swaps** exchange two of the three input legs (slots 1..3) that
  carry the same frequency. Those legs come from the same `|w|` group and
  every pair they enter maps onto a pair at the same frequency, so the
  assembly substitutes literally the same cached objects. This is structural
  and is a gate.
* **Output-leg swaps** exchange an input leg with the output leg (slot 0,
  at `-w_sigma`) when the two carry the same signed frequency. For a lossless
  (undamped) response this is just as true — the exact fourth derivative of
  the scalar quasi-energy is invariant under permuting all four
  (index, frequency) pairs — but the `2n+2` assembly does not impose it:
  `fourth_derivative` reads `variations[p]` for the slot pairs `(0,1)`,
  `(0,2)`, `(0,3)`, so slot 0 enters every pairing and the other three do not.
  It is therefore a measurement of the assembly, the same kind of number
  `beta`'s `permutation_asymmetry` is.

Of the four sets of arguments this crate names, only the optical Kerr effect
makes the second statement testable at all: `(-w; w, w, -w)` puts slot 0 and
slot 3 both at `-w`, while THG `(-3w; w, w, w)` and dc-Kerr `(-w; w, 0, 0)`
have no input leg at the output's signed frequency. For those two the
output-leg residual is an exact zero for want of anything to compare, which
is "untested", not "passing", and the gate asserts the exact zero so the two
cannot be confused.

**Measured on water, after the split (the gate's fixture; `w` in Eh, residuals
relative to `max|gamma|`):**

| `w` | Kerr output-leg | Kerr input-leg | ratio on doubling `w` | `max\|gamma\|` |
|---|---|---|---|---|
| 0.005 | 2.844e-8 | 7.3e-18 | — | 30.375 |
| 0.010 | 1.145e-7 | 5.8e-17 | 4.025 | 30.397 |
| 0.020 | 4.692e-7 | 5.8e-17 | 4.099 | 30.487 |
| 0.040 | 2.059e-6 | 1.0e-17 | 4.388 | 30.851 |

The two columns are the whole point: at the same arguments, on the same
tensor, the input-leg swap is at machine precision and the output-leg swap is
nine orders above it and moving. (The ratio drifting up, 4.03 → 4.10 → 4.39,
is the next even power showing through, which is why the gate brackets
`[3.5, 4.5]` and stops at `w = 0.04` rather than extrapolating.)

**Corroboration from the CLI fixture** (`water.xyz` in Ångström, a different
geometry, `max|gamma| = 9.73 → 10.08` across the scan), measured before the
split with one combined number — which is what first exposed the problem:

| `w` | Kerr (combined) | ratio | THG at the same `w` | dc-Kerr at the same `w` |
|---|---|---|---|---|
| 0.005 | 2.967e-8 | — | 9.1e-17 | 9.1e-17 |
| 0.010 | 1.186e-7 | 4.00 | 2.7e-16 | 5.7e-18 |
| 0.020 | 4.732e-7 | 3.99 | 1.8e-16 | 1.1e-17 |
| 0.040 | 1.874e-6 | 3.96 | 8.9e-17 | 5.7e-18 |
| 0.080 | 7.185e-6 | 3.83 | 2.4e-16 | 9.0e-17 |

THG and dc-Kerr have no output-leg swap to perform, so their column is the
input-leg residual and is machine precision, while Kerr — the only process
with an output-leg swap — is nine orders larger at the same frequency. The
combined number was the output-leg swap all along, and it was being printed
under the word "gate".

The `w^2` law is the finding. A ratio of 4 on doubling `w` is what a
quadratic gives, and a ratio test is the right criterion here — unlike the
pole scan of §24.5, this quantity is smooth and polynomial in `w`. Solver
noise does not scale as `w^2`, and 2.97e-8 at `w = 0.005` is nine orders
above the 1e-16 the input-leg swaps show at the same frequency on the same
tensor. So this is a systematic `O(w^2)` asymmetry of the assembly, not a
tolerance.

**The suspect was the even-in-`w` collapse of §24.2, and §24.9 confirms it**
with an independent oracle. The collapse identifies a leg at `+w` with a leg
at `-w`, which is exact for the contracted pair variable `Z = X + Y` that
(24.2) solves, but the assembly consumes more than `Z`: the `X`/`Y` split
differs between `+w` and `-w` by `D = w Delta^{-1} Z` (24.14), and that `O(w)`
difference enters a fourth-order quantity at `O(w^2)`.

The dc-Kerr oracle of §24.8 row 3 then shows the defect is not confined to the
output-leg pairing: those arguments exercise no output-leg swap at all and
carry the same `w^2` error against an object outside the `2n+2` assembly. So
the residual measured here is one symptom of a general `O(w^2)` model error,
not a property of this pairing. §24.9 has the mechanism, the measured sizes at
four frequencies, and the stage (signed dynamic-response legs) that repairs it. Until then the
Kerr tensor is reported with this residual beside it, and the residual is a
measurement rather than a gate. *(Resolved by §24.10: with the signed legs
the residual falls to the solver floor at every frequency and is a gate.)*

#### 24.7 Damped molecular response

The lossless conjugate-gradient solver below the lowest excitation uses the
real paired operator. A positive width η in Hartree per incident field
selects the time-dependent density equation in the molecular orbital basis.
A response driven by m fields uses their signed frequency sum plus i mη.
Complex LU propagates all density-matrix blocks, including the induced
self-consistent potential. The real and imaginary Cartesian tensors are
available separately for both β and γ. The independent two-level state sum
tests the signs and magnitudes at internal and output resonances.
[Damped response equations, width convention and diagnostics](damped-nonlinear-response.md)

#### 24.8 Gates, and which regime each one is in

This is where §33's `lambda`-chain lesson generalizes. A step ratio test is
meaningful only when the quantity being differenced is smooth on the scale of
the step; a step independence test is the right criterion when the quantity is
Linear in the probe. The two regimes here are opposite and must be labelled:

| gate | regime | criterion |
|---|---|---|
| static limit `w -> 0` vs the existing static `gamma` | exact | BIT-IDENTICAL (`to_bits`), because `w = 0` skips the shift term |
| the sum rule `w_sigma = sum w_i` and the three pairing-frequency equalities | exact | asserted, not measured |
| `gamma(-w; w, 0, 0)` vs the second field-difference of the analytic `alpha(w)` | Smooth in the probe (a static field displacement at fixed `w`) | **Built** (gate 8). The difference sequence's own self-convergence `\|D(h)-D(h/2)\|/\|D(h/2)-D(h/4)\|` in `[3.5, 4.5]` on a held-fixed component — never a max taken afresh at each step, which is not smooth in `h` — then the gap to the Richardson extrapolant. The `w = 0` leg is a gate (1.7e-6); the finite-`w` gap was a measurement pinned by its `w^2` law (§24.9) and is a gate at the static floor since signed dynamic-response legs (§24.10.6) |
| the pole locations vs `w_I / n` from the independent RPA spectrum | VIOLENTLY non-linear in `w` | the divergence is located by bracketing, not by a difference quotient; a ratio test here is meaningless in the other direction — the function is not smooth on any step that straddles the pole |
| INPUT-leg permutation symmetry (slots 1..3 with their frequencies) | exact, and structural in the assembly | asserted |
| OUTPUT-leg (lossless overall) permutation symmetry | exact of the response, not imposed by the assembly; smooth and quadratic in `w` | was measured with a ratio test (doubling `w` multiplied it by 4, §24.6.1); since signed dynamic-response legs a gate at the solver floor, within one call (Kerr) and across calls (every process, §24.10.6) |
| Kleinman residual at finite `w` | reported, never a tolerance | a dispersion measure (§24.6) |

The third row is the one that actually tests the frequency bookkeeping with an
independent oracle: `alpha(w)` at a finite static field is a converged
quantity the crate already produces, its second difference in that field is
`d^2 alpha(w) / dF dF = gamma(-w; w, 0, 0)`, and the probe (the static field) is
smooth even though the frequency argument is not — so the Richardson ratio
applies to the field step and says nothing about `w`. Keeping those two
straight is the whole of the labelling above.

#### 24.9 The `O(w^2)` defect, located: the legs carry `Z = X + Y`, and the assembly needs `U(w)`

§24.6.1 measured a `w^2` asymmetry in the Kerr tensor and named a suspect. The
dc-Kerr oracle of §24.8 row 3 — `gamma(-w; w, 0, 0)` against the second field
difference of the analytic `alpha(w)` — settles it, and settles it the other
way from the comfortable answer.

**What the oracle measured** (water, `|gamma|max ~ 30.4`, step `8e-3` halved
twice, gap taken to the Richardson extrapolant `(4 D(h/4) - D(h/2))/3`):

| `w` | self-convergence `|D(h)-D(h/2)| / |D(h/2)-D(h/4)|` | gap to the extrapolant | ratio on doubling `w` |
|---|---|---|---|
| 0.00 | 3.9963 | 1.741e-6 | — |
| 0.01 | 3.9963 | 1.828e-4 | — |
| 0.02 | 3.9963 | 7.318e-4 | 4.004 |
| 0.04 | 3.9963 | 2.937e-3 | 4.013 |

The self-convergence ratio is identical at every frequency, so the difference
machinery is equally healthy at `w = 0` and at `w > 0` and the second column
is not an artefact of the stencil. At `w = 0` the two routes agree to the
extrapolation floor. At finite `w` the gap follows `w^2` to three figures.

**What that rules out.** The dc-Kerr arguments `(-w; w, 0, 0)` have no input
leg at the output's signed frequency, so they exercise no output-leg swap at
all — and they carry the defect anyway. The `w^2` error is therefore not a
property of the `(BF|BF)`-style pairing that §24.6.1's residual happened to
expose; it is in the frequency-dependent assembly itself.

**What that rules in.** The oracle is the crate's first-order frequency
machinery: `alpha(w)` is three paired solves of (24.2) per field direction and
nothing else. An assembly that adds second-order pairs on top of those same
legs disagrees with it. So the paired first-order solve is not the suspect —
what the assembly does with its result is.

**The mechanism.** (24.2) returns the contracted variable

    Z = (X + Y)/2 ,

and §24.2's "even in `w`" argument is a statement about `Z` alone: `Z(-w) =
Z(+w)` because the operator sees `w^2`. The module uses that to collapse the
twelve `(slot, axis)` legs onto one per `|w|` group, and then builds each
`FirstOrderLeg` — its orbital rotation, its first-order density, its
first-order Fock — out of `Z`. But the object the `2n+2` term table contracts
is the first-order orbital response at that leg's signed frequency,

    U(+w) = Z + D ,   U(-w) = Z - D ,   D := (X - Y)/2 ,

and the second row of the Casida pair (module docs, eq. (2)) gives `D` in
closed form:

    X - Y = w (A - B)^{-1} (X + Y)   =>   D = w * Delta^{-1} Z ,            (24.14)

with `Delta_ai = eps_a - eps_i` the same diagonal the module already builds as
`frequency_shift_scale`. `D` is `O(w)` and it is odd in `w`; `Z` is even. Every
bilinear object of the assembly — the `UuBlock`s `U^{a+}U^{b}`, the frozen pair
objects, the second-order right-hand sides — therefore picks up a cross term
`Z^+ D + D^+ Z` that is `O(w)` and whose sign depends on the two legs' signed
frequencies, plus a `D^+ D` term at `O(w^2)`. Dropping `D` is exact at `w = 0`
and wrong from `O(w^2)` in a fourth-order quantity. That is the observed order,
the observed sign structure (it appears wherever two legs carry opposite signs,
which is every case), and it explains why each of the three processes shows it
differently:

| arguments | legs | is the defect present? | does an internal check see it? |
|---|---|---|---|
| static | `(0,0,0,0)` | no — `D = 0` | n/a; gate 1 is bit-exact |
| THG `(-3w; w,w,w)` | `(-3w, w, w, w)` | Yes | no: its only equal-frequency swaps are input-input, and those are structural |
| Kerr `(-w; w,w,-w)` | `(-w, w, w, -w)` | Yes | yes: the output-leg swap of §24.6.1, `w^2` |
| dc-Kerr `(-w; w,0,0)` | `(-w, w, 0, 0)` | Yes | no internal one — the oracle sees it, `w^2` |

So the accurate statement about the shipped tensor is: **the static limit is
exact and every finite-frequency value carries an `O(w^2)` model error** whose
size this crate now measures rather than assumes — 1.8e-4 relative at
`w = 0.01` Eh, 7.3e-4 at `w = 0.02`, 2.9e-3 at `w = 0.04`, on water.

**The repair, and why it is not a one-line patch.** (24.14) is computable with
machinery that already exists (`frequency_shift_scale` is `Delta^{-1}` in the
MO basis), so `U(+-w) = Z +- w Delta^{-1} Z` can be formed for every leg. What
has to be derived before any of it is written is which of the assembly's
objects take `U(w)` and which take `Z`: the first-order density that couples to
a static perturbation is the `Z` combination (which is why `alpha(w)` is right
and is a valid oracle), while the orbital-rotation factors of the `UuBlock`s
and the second-order right-hand sides are not. Guessing that distinction is
exactly the error this section exists to record. Stage **signed dynamic-response legs**: the
signed first-order response in the `2n+2` assembly, derived term by term
against §6.1's table, with this oracle as its gate — the gap at `w = 0.04` must
drop from 2.9e-3 to the 1.7e-6 the static leg already reaches.

**Status: repaired by signed dynamic-response legs, §24.10.** The distinction
this paragraph asked for is derived there — the kernel arguments, `𝔉^x` and
`ε^x_o` of a leg stay `Z`; every bilinear rotation product takes the ket
`X = Z + D` and the bra `Y = Z − D`; every second-order pair carries an odd
sector — and the measured gap and the Kerr residual are recorded there
before and after. The table above is the pre-repair record and is kept as
such.

#### 24.10 The signed first-order response in the `2n+1` / `2n+2` assemblies (signed dynamic-response legs): which objects take `U(±w)`, the odd sector of an `(F(w_a), F(w_b))` pair, and the parity of the operator (written before the code)

§24.9 located the defect and refused to guess its repair. This section
derives it from the quasi-energy Lagrangian, object by object, for two
dynamic field legs; §27.2 did the same for one static and one dynamic leg,
and the two derivations must meet where they overlap (a gate, §24.10.6).

##### 24.10.1 The substitution rule

The time-dependent fixed-projector equation (27.4) is the stationarity
condition of the time-averaged quasi-energy Lagrangian

    {L}_T = { E(P) − Tr[Λ (C_oᴴ S C_o − 1)] }_T − { Tr[f C_oᴴ iS Ċ_o] }_T ,          (24.15)

(`∂/∂C_o*` of it is `F C_o f − S C_o Λ − iSĊ_o f = 0`, i.e. (27.4) with
`Λ = fε_o`). For field perturbations `S` does not move, and with
`C_o = C(1 + U)_{·o}` the last term is `−{i Tr[f U̇_oo]}_T − {i Tr[f UᴴU̇]}_T`.
The first is the time average of a derivative and vanishes; the second is
Exactly quadratic in `U` and carries no `λ`. It therefore contributes to
`L_xx` and to nothing else. §6.1 writes the fourth derivative with the
pairing functional in its bracket form `ρ^{(kl)}(δx) = L_{kl,x}δx +
L_{k,xx}x^lδx + L_{l,xx}x^kδx + L_xxx x^kx^lδx`, from which `L_xx` is absent,
and every other term of §6.1/§6.2 (and of §4 one order down) carries an
explicit `λ` or at least three `x`'s. Consequently:

* **The §4 and §6 term tables are the quasi-energy derivatives, verbatim.**
  The time-derivative term enters only through the equations the objects
  solve — the metric `−wS^{[2]}` of (24.1) at first order, the odd sector of
  §24.10.4 at second — never as a term of the assembly.
* **What changes is what each object is.** The time average keeps exactly the
  products of Fourier components whose frequencies sum to zero, and a
  derivative in the amplitude of leg `x` picks that leg's `e^{−iw_x t}`
  component. `U(t)` and `U(t)*` are independent variables of the analytic
  continuation (the amplitudes of `±w` are independent), so a static formula
  written with `U` and `Uᴴ` becomes the quasi-energy formula by

      U^x      →  X^x ,   the e^{−iw_x t} component of U(t)      (the KET),
      U^{xᴴ}   →  Y^{xᵀ}, Y^x the e^{−iw_x t} component of U(t)*  (the BRA),
      Λ^x      →  f ε^x_o(w_x), the e^{−iw_x t} component of Λ(t) (un-conjugated in (24.15)),    (24.16)

  and the same for a second-order object at `w_a + w_b`. In the Casida
  notation of §33.7.2 `X` is the ket, `Y` the bra, and with the crate's
  contracted variable `Z = (X + Y)/2` and `D := (X − Y)/2`, `X = Z + D`,
  `Y = Z − D`.

A static formula is thus not "evaluated with `Z`": every place it transposes
a rotation, the transpose belongs to a different Fourier component.

##### 24.10.2 The parity of the operator decides which half is solved

Write the Casida rows as `(A − w)X + BY = −V`, `BX + (A + w)Y = −sV`, with
`s = +1` for a TIME-EVEN perturbation (a real symmetric `V`,
`OperatorParity::Hermitian`: the electric field) and `s = −1` for a TIME-ODD
one (`V = iM`, `M` real antisymmetric, `OperatorParity::AntiHermitian`: a
magnetic dipole — the imaginary unit factored out of `V`, `X` and `Y`).
Half-sum and half-difference give

    time-even:  [(A+B) − w²(A−B)⁻¹] Z = −V ,   D = w (A−B)⁻¹ Z ,   (Z, D)(−w) = (Z, −D)(w) ,
    time-odd:   [(A−B) − w²(A+B)⁻¹] D = −M ,   Z = w (A+B)⁻¹ D ,   (Z, D)(−w) = (−Z, D)(w) ,      (24.17)

and in both cases `X = Z + D`, `Y = Z − D`, so the bra is the ket at the
opposite frequency up to the parity: `Y(w) = +X(−w)` time-even,
`Y(w) = −X(−w)` time-odd. **The roles of `(A+B)` and `(A−B)` swap**: a
time-even leg solves `Z` and gets `D` from `(A−B)⁻¹`, which the crate's TD
convention `A − B = Δ` (§33.7.4) makes closed form — that is (24.14); a
time-odd leg solves `D` and gets `Z` from `(A+B)⁻¹ = (Δ + K)⁻¹`, a static
coupled solve and not a closed form. `U(±w) = Z ± wΔ⁻¹Z` is therefore exact
for time-even legs only. In both cases the symmetric density a leg drives is
`C(Zf + fZᵀ)Cᵀ` and the antisymmetric one `C(Df − fDᵀ)Cᵀ`: for a time-even
leg the first is `O(1)` and the second `O(w)`; for a time-odd leg the reverse.
The implementation (`second_order::SignedFirstOrder::from_solved`) is written
on the parity, takes the partner inverse as an argument, and is gated for
both parities against a dense `2m × 2m` Casida solve with generic `A ± B`
(so the roles are tested rather than the accident of a diagonal).

##### 24.10.3 Which objects take `Z` and which take `(X, Y)`

The TD kernel sees only the symmetric part of a density (§33.7.4:
`K[𝒜] = 0` is what `A − B = Δ` says), and every Fock-like matrix of the
tables is symmetric. Under (24.16), for two time-even legs `i, j`:

* **The first-order density**: `sym(X f + f Yᵀ) = Zf + fZᵀ`. So every kernel
  Argument of a leg (`K[P^x]`, `g[P^k, P^l]`, `h[P^a,P^b,P^c,P^d]`), the
  first-order Fock `𝔉^x = Cᵀ(V^x + K[P^x])C` and the first-order multiplier
  `ε^x_o = 𝔉^x_oo` are `Z` objects, identical for `±w`. **This is why
  `α(w)` — a first-order density contracted with a static operator — is
  exact with `Z` and is a valid oracle.**
* **Every bilinear rotation product** splits as

      sym(X_i f Y_jᵀ + X_j f Y_iᵀ) = Z_i f Z_jᵀ + Z_j f Z_iᵀ − (D_i f D_jᵀ + D_j f D_iᵀ) ,
      sym(Y_iᵀX_j + Y_jᵀX_i)       = Z_iᵀZ_j + Z_jᵀZ_i − (D_iᵀD_j + D_jᵀD_i) ,                  (24.18)

  and the cross terms `Z D` are exactly the antisymmetric parts, which a
  symmetric contraction cannot see. So each `P^{(ij)}_UU` the kernel or a
  trace consumes (the `UuBlock` of §6.3) and each constraint trace with a
  symmetric multiplier gains a `−DD` term, `O(w_iw_j)`, with the sign of the
  Product of the two leg frequencies — the `D⁺D` term §24.9 named. The
  `Z⁺D` cross terms it also named are absent from every symmetric
  contraction; they survive in exactly one place (the antisymmetric
  multiplier of §24.10.4).
* **The `2n+1` table** (§4, `β(w)`) therefore changes by, per slot `i` with
  `(j, k)` its complement,

      Tr(𝐅^i P^{(jk)}_UU) − Tr(fε^i(U^{jᴴ}U^k + U^{kᴴ}U^j))
         →  [the same with Z]  − Tr(𝐅^i (D_j f D_kᵀ + D_k f D_jᵀ)) + Tr(fε^i (D_jᵀD_k + D_kᵀD_j)) ,   (24.19)

  and by nothing else (`⟨P^a, g[P^b,P^c]⟩` is a `Z` object). `β(w)` has no
  second-order pair; its defect is entirely the leg's rotation factor.

| object of the `2n+2` table | takes | why |
|---|---|---|
| `h[P^a,P^b,P^c,P^d]`, `g[P^k,P^l]`, `𝔉^x`, `ε^x_o`, `α(w)` | `Z` | kernel arguments / first-order Fock: symmetric part of `Xf + fYᵀ` |
| `P^{(ij)}_UU` in `⟨P_UU, g⟩` and `⟨P_UU, K[P_UU]⟩` (`UuBlock`) | `(X, Y)`: `ZZ − DD` | (24.18) |
| `Tr(𝐅^k P^{(lδ)}_UU)` of `ρ` | `(X, Y)` of leg `l` and of `δ` | (24.18) with the variation as the second factor |
| constraint traces `Tr(fε^k(U^{lᴴ}δU + δUᴴU^l))` | `(X, Y)` of `l` and of `δ` | (24.18) |
| `P^δ`, `K[P^δ]`, `⟨P^δ, g⟩` of `ρ` | `Z^{(ij)}` | kernel argument of the variation |
| `Tr(δΛ(U^{kᴴ}U^l + U^{lᴴ}U^k))` of `ρ` | `(X, Y)` of `k, l` and the full non-symmetric ket multiplier | sym⊗sym `+` antisym⊗antisym (24.24) |
| the second-order RHS, `T^{(ab)}_oo`, `P^{(ab)}_known` | `(X, Y)`: `ZZ − DD` | (24.18) |
| the second-order odd half `D^{(ab)}` | closed form | (24.20), (24.22) |

##### 24.10.4 The odd sector of an `(F(w_a), F(w_b))` pair

Take two time-even, metric-free legs (`𝔰 = 1` throughout) and the
`e^{−i(w_a+w_b)t}` component of (27.4), `𝔉(1+U) = (1+U)ε_o + iU̇`, with
`w := w_a + w_b`. Its `vo` rows (`ε^x_o` has only an `oo` block, so
`(K_aε^b)_vi = Σ_j X_{a,vj}ε^b_{ji}`) are the ket equation; the conjugate
equation `𝔉ᵀ(1+U*) = (1+U*)ε_oᵀ − iU̇*` at the same component is the bra
equation (the first-order `𝔉^x` and `ε^x_o` are symmetric, so their
conjugate components are themselves):

    (Δ − w) U^{(ab)} + 𝔉^{(ab)}_vo = −(𝔉^a X_b + 𝔉^b X_a)_vo + (X_a ε^b + X_b ε^a)_vo ,
    (Δ + w) Ū^{(ab)} + 𝔉^{(ab)}_vo = −(𝔉^a Y_b + 𝔉^b Y_a)_vo + (Y_a ε^b + Y_b ε^a)_vo ,

with `𝔉^{(ab)} = Cᵀ(g[P^a,P^b] + K[sym P^{(ab)}])C` the same in both (it is a
kernel image). Write `U^{(ab)} = Z^{(ab)} + D^{(ab)}`, `Ū^{(ab)} = Z^{(ab)} − D^{(ab)}`.
The half-DIFFERENCE loses `𝔉^{(ab)}`, hence every kernel, and is algebraic:

    Δ D^{(ab)} = w Z^{(ab)} + y ,   y := −𝔉^a_vv D_b − 𝔉^b_vv D_a + D_a ε^b_o + D_b ε^a_o .       (24.20)

The half-SUM is the §3.3 fixed-projector equation of the `Z` legs with
`−wD^{(ab)}` on the left; substituting (24.20),

    [Δ + K − w²Δ⁻¹] Z^{(ab)} = rhs_fp(Z_a, Z_b; P^{(ab)}_known) + w Δ⁻¹ y ,                     (24.21)

where `P^{(ab)}_known` and `T^{(ab)}` carry the `−DD` of (24.18). The
occupied blocks come from the `e^{−iwt}` component of the orthonormality
`(1+U)ᴴ(1+U) = 1` on `oo`: `U^{(ab)}_oo + Ū^{(ab)ᵀ}_oo = −T^{(ab)}_oo` with
`T^{(ab)} = Y_aᵀX_b + Y_bᵀX_a`, whose symmetric part is (24.18)'s second line
and whose antisymmetric part is `Z_aᵀD_b − D_bᵀZ_a + Z_bᵀD_a − D_aᵀZ_b`. The
gauge that keeps `Z^{(ab)}` symmetric and `D^{(ab)}` antisymmetric on `oo`
(the remaining parts are the phase freedom of the occupied space) is

    Z^{(ab)}_oo = −½ sym T^{(ab)} ,   D^{(ab)}_oo = −½ antisym T^{(ab)} ,   i.e.  U^{(ab)}_oo = −½ T^{(ab)}_oo .   (24.22)

The second-order multiplier is the `e^{−iwt}` component of
`ε_o(t) = C_oᴴFC_o − iC_oᴴSĊ_o`, which (24.16) makes

    ε^{(ab)} = [ 𝔉^{(ab)} + Ū^{(ab)ᵀ}ε + εU^{(ab)} + Y_aᵀ𝔉^b + 𝔉^bX_a + Y_bᵀ𝔉^a + 𝔉^aX_b + Y_aᵀεX_b + Y_bᵀεX_a ]_oo
               − w U^{(ab)}_oo − [w_b Y_aᵀX_b + w_a Y_bᵀX_a]_oo .                                    (24.23)

It is not symmetric. Reversing both frequencies exchanges `X ↔ Y` and
`U ↔ Ū`, and with (24.22) one checks `ε^{(ab)}(−w_a, −w_b) =
ε^{(ab)}(w_a, w_b)ᵀ` (the `w` terms cancel exactly because `2U_oo + T = 0`):
its symmetric half is even and its antisymmetric half odd. With both legs
static it is §3.2's Hermitian form term for term.

The pairing functional of §6.3 at `δ = x^{(ij)}` then differs from the same
functional on the even objects (`Z^{(ij)}` with the symmetric half `ε_S` of
(24.23)) by

    ρ^{(kl)}(x^{(ij)}) − ρ^{(kl)}_even
      = odd(K[P^δ], ε_S; D_k, D_l) + odd(𝐅^k, ε^k; D_l, D^{(ij)}) + odd(𝐅^l, ε^l; D_k, D^{(ij)})
        − Tr(f ε_A T_A^{(kl)}) ,   T_A^{(kl)} = Z_kᵀD_l − D_lᵀZ_k + Z_lᵀD_k − D_kᵀZ_l ,          (24.24)

with `odd(F, ε; D_j, D_k)` the two `D` terms of (24.19) and `ε_A` the
antisymmetric half of (24.23). The last term is the one product of two
antisymmetric objects in the table — the odd half of the second-order
multiplier against the odd half of the constraint cross — and the only
place the `Z⁺D` cross terms of §24.9 survive. The `h`, `g` and
`⟨P_UU, K[P_UU]⟩` terms of §6.2 carry their `−DD` through the symmetric
`UuBlock`s and need nothing more.

**Reduction.** With `D_a = 0` (leg `a` static) (24.20)–(24.22) are (27.7)–(27.9)
at `𝔰^a = 0`; the implementation is gated against §27.2's code on exactly that
overlap. **Parity.** A time-odd leg makes the pair time-odd: its solved half
is then `D^{(ab)}` and its partner half an `(A+B)⁻¹` solve, as in (24.17).
The pair routine identifies this as time-odd second-order dynamic response.
The first-order halves are generic in the parity.

##### 24.10.5 The pair-frequency bookkeeping

* The first-order solve is even in `w`: one per `(|w| group, axis)`, as
  before. The odd half is per slot: `D = w_slot Δ⁻¹Z` with the slot's sign.
* A second-order object is identified by its two signed leg frequencies (and
  groups and axes), not by `|w_a + w_b|`. Its axes may be sorted only when
  both legs carry the same signed frequency: `U^{(αβ)}(−w, w)` with its axes
  swapped is `U^{(αβ)}(w, −w)`, the time reverse, whose odd half has the
  other sign.
* A pair at zero total frequency is not a static object when its legs are
  dynamic: its shift vanishes, its `−DD` terms and its odd half `Δ⁻¹y` do not.
  §24.4's "the Kerr tensor is built from four static pairs" is therefore
  withdrawn: the `(a,b)`, `(a,c)`, `(b,d)`, `(c,d)` pairs of
  `γ(−w; w, w, −w)` sit at frequency zero and are dynamic objects.
* A `UuBlock` depends on the two groups and on the product `w_iw_j` only.
* Solve counts: static `3 + 6 = 9` (unchanged, and still bit-identical to the
  static route), THG `6 + 9 = 15`, optical Kerr `3 + 15 = 18`, dc-Kerr
  `6 + 18 = 24`. The odd halves cost no solve.
* Everything odd is skipped, not added as an exact zero, when its factors are
  static, which keeps the static arguments bit-identical.

##### 24.10.6 Gates

| gate | criterion |
|---|---|
| the signed leg vs a dense `2m × 2m` Casida solve, both parities, generic `A ± B`; `Y(w) = ±X(−w)` | `≤ 1e-13` |
| the ket multiplier (24.23) under time reversal; its static reduction | `≤ 1e-14`; BIT-identical to §3.2 |
| even assembly + (24.19)/(24.24) vs the literal ket/bra substitution of §6.3 and §4 on random objects; (24.18) | `≤ 1e-13` |
| the `(F(w), F(0))` pair through (24.20)–(24.22) vs §27.2's `second_order_pair_response_static_dynamic` | `≤ 1e-10` of each object's scale |
| static arguments vs the static `γ` / `β` | BIT-identical, 9 / 3 solves |
| dc-Kerr `γ(−w; w, 0, 0)` vs the second field difference of `α(w)` (gate 8) | at the static floor at every `w` of the ladder |
| electro-optic `β(−w; w, 0)` vs the first field difference of `α(w)` (gate hyperfine dipolar terms) | at the static floor at every `w` |
| Kerr output-leg (lossless overall) permutation residual (gate 7) | solver floor, no growth with `w` |
| the lossless permutation across processes (THG, dc-Kerr, Kerr with a slot swapped; SHG / EOPE for `β`) | solver floor |

**Measured (water, the gate 8 fixture; "before" on the
unmodified tree 9235134, "after" with signed dynamic-response legs).** The field-difference
sequences' self-convergence is 3.9963 (`γ`) and 4.0003 (`β`) at every `w`,
before and after, so both columns are statements about the assembly.

| `w` (Eh) | dc-Kerr gap, before | dc-Kerr gap, after | EOPE `β` gap, before | EOPE `β` gap, after | Kerr output-leg residual, before | after |
|---|---|---|---|---|---|---|
| 0     | 1.741e-6 | 1.741e-6 | 2.286e-9 | 2.286e-9 | — | — |
| 0.005 | —        | 1.741e-6 | —        | 2.286e-9 | 2.844e-8 | 9.3e-16 |
| 0.01  | 1.828e-4 | 1.740e-6 | 7.431e-5 | 2.287e-9 | 1.145e-7 | 5.3e-16 |
| 0.02  | 7.318e-4 | 1.739e-6 | 2.974e-4 | 2.290e-9 | 4.692e-7 | 7.0e-16 |
| 0.04  | 2.937e-3 | 1.734e-6 | 1.192e-3 | 2.301e-9 | 2.059e-6 | 9.7e-16 |

Every finite-frequency gap now sits at the static extrapolation floor
(1.00× for `γ`, 1.00–1.01× for `β`, the worst component the floor's own at
every `w`), and the Kerr residual is at machine precision and flat in `w`
instead of growing by four per doubling. The lossless permutation across
processes at `w = 0.03` — THG against `γ(w; −3w, w, w)`, dc-Kerr against
`γ(w; −w, 0, 0)` and `γ(0; w, −w, 0)`, Kerr against `γ(w; −w, w, −w)`, calls
that solve different pair sets (15 + 21, 24 + 24, 24 + 30, 18 + 18 solves) —
holds to 1.0e-15, 4.7e-16, 1.9e-15, 4.6e-16 relative. The identities: the
signed leg against the dense Casida solve 5.6e-17 (both parities); the ket
multiplier's time reversal 2.2e-16 on a scale of 1.5 with an antisymmetric
half of 0.55, and its static reduction bit for bit; the even pairing term plus
(24.24) against the literal ket/bra form 1.3e-15 on 2.5 (the odd correction
itself 2.2, i.e. the test is not vacuous), the `2n+1` slot term 3.9e-16, the
symmetric `P_UU` exactly; the `(F(0.03), F(0))` pair against §27.2's code
Exactly (0.0 on `Z^{(ab)}_vo`, `P^{(ab)}` and `D^{(ab)}`). The static
arguments stay bit-identical to the static routes (0/81, 0/27) in 9 / 3
solves.

**The electro-optic verdict**, which the `β` module was built to return and
which was recorded nowhere: before the repair `β(−w; w, 0)` inherited the
defect with the `w²` law (ratios 4.002 and 4.007 on doubling). A `2n+1`
assembly has no second-order pair, so the verdict is "the leg" — and §24.10.3
says precisely which part of it: not its solve, density, Fock or multiplier
(all `Z`), but its rotation factor in the bilinear products. It neither
convicts nor exonerates the pair machinery, which §24.10.4 shows needed its
own odd sector as well.

##### 24.10.7 What stays open

* **Time-odd dynamic legs in a second-order pair**: the
  first-order halves are generic in the parity (and gated for both); the pair
  of a time-odd leg is time-odd, its solved half is `D^{(ab)}` and its
  partner half needs `(A+B)⁻¹` — not derived here, refused by name.
* **A leg with a metric** at finite frequency (a phonon at `w`): (24.20)–(24.22)
  are written for `𝔰 = 1`; the static–dynamic case with a metric-carrying
  Static leg is §27.2's.
* The TD convention itself: under a Hamiltonian with an anti-Hermitian
  exchange `K_anti`, `D = w(Δ + K_anti)⁻¹Z` is no longer closed form and the
  half-difference (24.20) acquires the kernel (§33.7.4).
* For a positive damping width, see §24.7. The open shell (open-shell dynamic response) is §24.11.

#### 24.11 The collinear open shell (open-shell dynamic response): the signed legs per spin, the per-spin odd sector of a pair, and where the two spins meet (written before the code)

§24.10 derived the signed response for a closed shell. This section carries
it to a collinear unrestricted reference, where the static assemblies
already exist — the open-shell `2n+1` of `β`
(`assembly_2np1::third_derivative_unrestricted`, the open-shell 2n+1 assembly) and the
open-shell `2n+2` of the mixed quartic engine
(`assembly_2np2::fourth_derivative_unrestricted`, the open-shell frozen-kernel engine, which with
four field slots is the open-shell static `γ = −Φ(F, F, F, F)`) — and so
does the open-shell `α(ω)` (`dynamic_polarizability`'s unrestricted arm).
What was missing is the per-spin signed first-order leg, the per-spin odd
sector of a pair, and the statement of which of their objects couple the
two spins. The derivation is short because the answer is: the odd
objects never couple them.

##### 24.11.1 The reference and the substitution rule per spin

`C = C^α ⊕ C^β` on the metric `S ⊕ S`, `f = f^α ⊕ f^β` with `f^σ = 1` on
the occupied spin orbitals, `P^σ = C^σ_o C^σ_oᵀ`. The quasi-energy
Lagrangian (24.15) becomes

    {L}_T = { E(P^α, P^β) − Σ_σ Tr[Λ^σ(C^σ_oᴴ S C^σ_o − 1)] }_T − Σ_σ { Tr[f^σ C^σ_oᴴ iS Ċ^σ_o] }_T ,   (24.25)

with the spins coupled only through the energy functional `E(P^α, P^β)`
(§33.5.1: the charge and AES families on the total density, the spin
polarization on the magnetization, the unified exchange per channel). The
last term is a sum of per-spin copies of the closed-shell one, each exactly
quadratic in `U^σ` and free of `λ`, so §24.10.1's conclusion holds spin by
spin: **the open-shell static tables — §4 and §6 summed over `σ`, with the
spin-coupled kernels `K_σ[X^α, X^β]`, `g_σ[X, Y]` and the spin-free
`h[X_tot, Y_tot, Z_tot]` — Are the quasi-energy derivatives**, and the
frequency enters through the substitution

    U^{x,σ} → X^{x,σ} ,   U^{x,σᴴ} → Y^{x,σᵀ} ,   Λ^{x,σ} → f^σ ε^{x,σ}_o(w_x) ,              (24.26)

applied inside each spin block. Every rotation product of the tables is
block diagonal in spin (the constraint `C^σᴴSC^σ = 1` does not mix the
channels), so no product ever pairs a ket of one spin with a bra of the
other.

##### 24.11.2 The per-spin Casida pair, and which half couples the spins

The spin-conserving unrestricted Casida problem is (24.17)'s on the
stacked amplitude `X = (X^α, X^β)`, with spin-block matrices
`A^{στ} = δ^{στ}Δ^σ + 𝒦^{στ}`, `B^{στ} = 𝒦^{στ}` and `Δ^σ_ai = ε^σ_a − ε^σ_i`.
Under the crate's TD convention (§33.7.4) the kernel sees only the
Symmetric part of each channel's transition density, in both channels, so

    A − B = Δ = Δ^α ⊕ Δ^β   (spin-DIAGONAL) ,     A + B = Δ + 2𝒦   (spin-COUPLED) ,          (24.27)

and `A + B` is the operator the unified response solver applies with the coupled UCPHF
kernel `K_σ[δP^α, δP^β]` at `f = 1` (the normalization argument of
`dynamic_polarizability`'s module docs, per channel). (24.17) then reads,
on the stacked vectors,

    time-even:  [(A+B) − w²Δ⁻¹] Z = −V ,        D^σ = w (Δ^σ)⁻¹ Z^σ          (spin by spin),
    time-odd:   [Δ − w²(A+B)⁻¹] D = −M ,        Z   = w (A+B)⁻¹ D             (both spins at once),   (24.28)

with `V^σ = C^σᵀ h^x C^σ` (the spin-free AO operator in each channel's MO
basis; the implementation keeps `V^α ≠ V^β` possible). Three consequences:

1. **The kernel acts on the even half only, in both parities.** The
   symmetric density a leg drives in channel `σ` is `C^σ(Z^σf + fZ^σᵀ)C^σᵀ`,
   the antisymmetric one `C^σ(D^σf − fD^σᵀ)C^σᵀ`, and `K_σ` sees the first
   of both channels. So the spin coupling of a first-order leg lives
   entirely in `Z`: in the solved half for a time-even leg, in the partner
   half `(A+B)⁻¹D` for a time-odd one. For a time-even leg the odd half is
   a closed form spin by spin; for a time-odd leg it is the solved half and
   its partner is a coupled static UCPHF solve. The implementation
   (`second_order::signed_first_order_unrestricted`) therefore takes the
   solved halves of both spins and returns the partner halves of both at
   once, through a partner inverse on the spin pair — never spin by spin,
   which would be exact for `(A−B)⁻¹` and wrong for `(A+B)⁻¹`. It is gated
   for both parities against a dense two-spin Casida solve whose `A − B`
   And `A + B` both couple the spins.
2. **The first-order density, Fock and multiplier are `Z` objects**, per
   spin and coupled: `P^{x,σ} = C^σ(Z^σf + fZ^σᵀ)C^σᵀ`,
   `𝔉^{x,σ} = C^σᵀ(h^x + K_σ[P^{x,α}, P^{x,β}])C^σ`, `ε^{x,σ}_o = 𝔉^{x,σ}_oo`
   for a field leg. `α(w) = −Tr(h^F (P^α + P^β))` contracts only these,
   which is why the open-shell `α(w)` is exact with `Z` and is the oracle.
3. **Frequency reversal is spin-preserving.** `Y^σ(w) = ±X^σ(−w)` (the
   parity's sign) holds channel by channel. It follows from the reality of
   `A`, `B`, `V` (or of `M` in `V = iM`) — complex conjugation of the
   Fourier components of a real perturbation — and not from a time-reversal
   symmetry of the reference, which a collinear open shell does not have
   (physical time reversal would exchange `α` and `β` and flip the
   magnetization; nothing here does).

##### 24.11.3 Which objects take `Z`, which take `(X, Y)`, and where the spins meet

§24.10.3's table holds per spin with one addition — the last column:

| object | takes | couples the spins? |
|---|---|---|
| `K_σ[P^α, P^β]`, `g_σ[P^k, P^l]`, `h[P^a_tot, P^b_tot, P^c_tot]`, `𝔉^{x,σ}`, `ε^{x,σ}_o`, `α(w)` | `Z^α, Z^β` | yes — the kernels are the only place the channels meet |
| `P^{(ij),σ}_UU` in `Σ_σ⟨P^{(ij),σ}_UU, g_σ⟩` | `(X^σ, Y^σ)`: `Z^σZ^σ − D^σD^σ` | no (a trace in one block against a `Z` kernel) |
| `P^{(ij),σ}_UU` in `Σ_σ Tr(P^{(ij),σ}_UU K_σ[P^{(kl),α}_UU, P^{(kl),β}_UU])` | `Z^σZ^σ − D^σD^σ` in both factors | yes: the `−D^βD^β` of the `(kl)` block reaches `K_α` — an odd×odd term that crosses the spins through a symmetric kernel argument |
| `Tr(𝐅^{k,σ}P^{(lδ),σ}_UU)`, the constraint traces | `(X^σ, Y^σ)` of `l` and `δ` | no |
| the second-order RHS, `T^{(ab),σ}_oo`, `P^{(ab),σ}_known` | `Z^σZ^σ − D^σD^σ` | through `K_σ[P^{(ab),α}_known, P^{(ab),β}_known]` only |
| `D^{(ab),σ}`, `y^σ`, `ε^{(ab),σ}_A` | closed form | no — spin by spin (24.29) |

The `2n+1` table (§4, `β(w)`) therefore changes by (24.19) per spin,

    Σ_σ [ −Tr(𝐅^{i,σ}(D^σ_j f D^σ_kᵀ + D^σ_k f D^σ_jᵀ)) + Tr(f ε^{i,σ}(D^σ_jᵀD^σ_k + D^σ_kᵀD^σ_j)) ] ,

and by nothing else: `β(w)` has no second-order pair and no kernel of a
`D`, so its open-shell odd correction has no cross-spin term at all.

##### 24.11.4 The per-spin odd sector of an `(F(w_a), F(w_b))` pair

The `e^{−iwt}` ket and bra equations of §24.10.4 hold per spin with the
per-spin objects, and the second-order Fock they share is a kernel image of
the symmetric second-order densities of both channels:

    (Δ^σ − w) U^{(ab),σ} + 𝔉^{(ab),σ}_vo = −(𝔉^{a,σ}X^σ_b + 𝔉^{b,σ}X^σ_a)_vo + (X^σ_a ε^{b,σ} + X^σ_b ε^{a,σ})_vo ,
    (Δ^σ + w) Ū^{(ab),σ} + 𝔉^{(ab),σ}_vo = −(𝔉^{a,σ}Y^σ_b + 𝔉^{b,σ}Y^σ_a)_vo + (Y^σ_a ε^{b,σ} + Y^σ_b ε^{a,σ})_vo ,
    𝔉^{(ab),σ} = C^σᵀ( g_σ[P^a, P^b] + K_σ[sym P^{(ab),α}, sym P^{(ab),β}] )C^σ .

The half-difference loses `𝔉^{(ab),σ}` — the only cross-spin object — and is
algebraic in each channel:

    Δ^σ D^{(ab),σ} = w Z^{(ab),σ} + y^σ ,
    y^σ := −𝔉^{a,σ}_vv D^σ_b − 𝔉^{b,σ}_vv D^σ_a + D^σ_a ε^{b,σ}_o + D^σ_b ε^{a,σ}_o .           (24.29)

The half-sum is one coupled solve over both channels, the §3.3
fixed-projector equation of the `Z` legs of each spin with its own source
line:

    [Δ + K − w²Δ⁻¹] (Z^{(ab),α}, Z^{(ab),β}) = ( rhs^α_fp + w(Δ^α)⁻¹y^α , rhs^β_fp + w(Δ^β)⁻¹y^β ) ,   (24.30)

`K` the coupled UCPHF kernel, `rhs^σ_fp` built from `P^{(ab),σ}_known` and
`T^{(ab),σ}` that carry the per-spin `−D^σD^σ` of (24.18). The occupied
blocks and the multiplier are (24.22) and (24.23) per spin, with
`T^{(ab),σ} = Y^σ_aᵀX^σ_b + Y^σ_bᵀX^σ_a`:

    Z^{(ab),σ}_oo = −½ sym T^{(ab),σ} ,   D^{(ab),σ}_oo = −½ antisym T^{(ab),σ} ,                 (24.31)

and `ε^{(ab),σ}(−w_a, −w_b) = ε^{(ab),σ}(w_a, w_b)ᵀ` channel by channel. So
the structural statement of this stage is:

> **Everything odd is closed form and spin-diagonal. The two channels meet
> in exactly two places — the even solve (24.30) and the kernel images of
> symmetric densities — and in both the argument is `Z`-type plus the
> per-spin `−DD` of (24.18).**

The pairing functional (24.24) is a sum over `σ` of traces in one block,
so its odd correction is (24.24) per spin, summed; the `h`, `g` and
`⟨P_UU, K[P_UU]⟩` terms carry their `−DD` through the per-spin symmetric
`UuBlock`s, whose kernel images are the coupled `K_σ` of both channels'
blocks.

**Reduction.** With `D^σ_a = 0` in both channels (leg `a` static) the
per-spin sector is the static–dynamic one of §27.2 at `𝔰^a = 0` per spin;
with `Z^α = Z^β`, `D^α = D^β` on a `force_unrestricted` singlet every
per-spin object is the restricted one (`f = 1` summed over two identical
channels is the restricted `f = 2`, and the coupled kernel on
`(δP/2, δP/2)` is the restricted kernel on `δP`, §33.5.6), so the whole
open-shell tensor must reproduce the restricted one to the agreement of the
two SCFs — the closed-shell-limit gate. **Parity.** A time-odd leg makes the
pair time-odd; its solved half would be `D^{(ab)}` from
`[Δ − w²(A+B)⁻¹]` with the coupled `(A+B)⁻¹` — not derived here, refused by
name as time-odd second-order dynamic response, as for the closed shell. The per-spin
first-order halves are already generic in the parity (24.28).

##### 24.11.5 Bookkeeping

* The frequency plan is the closed shell's: one coupled two-spin solve per
  `(|w| group, axis)`, the odd half per slot (`D^σ = w_slot (Δ^σ)⁻¹Z^σ`),
  pairs keyed on the two signed leg frequencies, one coupled solve per
  distinct pair. The solve counts are §24.10.5's: static `3 + 6 = 9`
  (`β`: 3), THG `6 + 9`, Kerr `3 + 15`, dc-Kerr `6 + 18`; each "solve" is
  one CG on the stacked `(α, β)` amplitude.
* Everything odd is skipped at a static factor, so the static arguments
  reproduce the existing open-shell static routes: `β(0; 0, 0)` bit for bit
  against the open-shell `analytic_hyperpolarizability` (same legs, same
  hoisted `g_σ`, same `third_derivative_unrestricted`), and
  `γ(0; 0, 0, 0)` against `−Φ(F, F, F, F)` of the open-shell quartic engine
  — bit for bit if that engine's frozen scalars of a four-field tuple
  (density-Jet derivatives of an energy linear in the field) come out as
  exact zeros and its `h` is evaluated in the same slot order (the
  open-shell engine does not sort `h`'s arguments; the implementation
  follows it), otherwise to the rounding of those scalars. Measured, not
  assumed (§24.11.6).
* Routing is an ALLOW-LIST of reference classes read off the converged state
  (`GeneratedScfState::reference_class`, never the multiplicity): the
  restricted class takes the closed-shell assembly, the collinear
  unrestricted class — a doublet, a triplet, a `force_unrestricted` singlet —
  the per-spin engine, and a class added later (a restricted open-shell
  reference, say) is refused by its label. The molecule-level scope
  (`analytic_second_hyperpolarizability_scope`) reads the same classes from
  the options before any SCF.
* The resonance test is the closed shell's against the lowest UHF (spin-
  conserving) RPA root. `[(A+B) − w²Δ⁻¹] ≻ 0` for `w < w_1` presumes the
  reference is internally stable (`A+B ≻ 0`); an unstable UHF state has no
  positive `w_1` and is refused by the root test rather than solved.

##### 24.11.6 Gates

| gate | criterion |
|---|---|
| the per-spin signed leg vs a dense TWO-SPIN Casida solve with spin-coupled `A − B` and `A + B`, both parities; `Y^σ(w) = ±X^σ(−w)` | `≤ 1e-13` |
| the per-spin ket multiplier under frequency reversal, and its static reduction, on the `α` and `β` propagators of a doublet (`f = 1`, `n_occ^α ≠ n_occ^β`) | `≤ 1e-14`; bit-identical |
| even pairing term + (24.24) vs the literal ket/bra substitution, per spin on the doublet's propagators | `≤ 1e-13` |
| closed-shell limit: a `force_unrestricted` singlet through the open-shell route vs the restricted `β(w)` / `γ(w)`, component by component, at several `w` | `≤ 1e-10` relative |
| static limit: `β(0; 0, 0)` vs the open-shell static `β`; `γ(0; 0, 0, 0)` vs `−Φ(F,F,F,F)` | bit-identical where the operation order allows, else the stated floor |
| dc-Kerr `γ(−w; w, 0, 0)` vs the second field difference of the open-shell `α(w)` (doublet and triplet), Richardson window `[3.5, 4.5]` | at the static floor at every `w` of the ladder |
| EOPE `β(−w; w, 0)` vs the first field difference of the open-shell `α(w)` | at the static floor at every `w` |
| Kerr output-leg residual; the lossless permutation across processes (gate 9) on the doublet | solver floor |
| non-vacuity: the triplet vs a restricted singlet on the same geometry; the per-spin even and odd contributions and the cross-spin kernel image individually non-zero | resolvable |

Before this stage every open-shell row was a typed refusal
(`dynamic_beta_from_state`: open-shell dynamic response; `dynamic_gamma_from_state` and the
molecule-level scope predicate: open-shell second-order response).

**Measured (the code written after §24.11.1–§24.11.6;
`response::dynamic_open_shell::tests`).** Fixtures: the distorted NH₂
doublet of the open-shell quartic gates (lowest UHF RPA root
`w_1 = 0.1497` Eh), a distorted CH₂ triplet (`0.2361`) and triplet O₂ with
its axis tilted off `z` (`0.3161`); the oracle ladders sit at `0.1`, `0.2`
and `0.4 w_1` (so Kerr's `2w` object stays `0.2 w_1` below the root).

* *Identities.* The per-spin signed leg against the dense stacked Casida
  solve (spin-COUPLED `A − B` and `A + B`, both parities) 1.1e-16; the same
  solved halves completed spin by spin miss it by 4.0e-3 (time-even) and
  4.5e-4 (time-odd), so the coupling is exercised. On both channels of the
  doublet: the ket multiplier's frequency reversal 2.2e-16 (antisymmetric
  halves 0.82 and 1.36) and its static reduction bit for bit; the even
  pairing term plus (24.24) against the literal ket/bra form exactly (0.0,
  corrections −0.30 and +0.24), the `2n+1` slot term 5.6e-17 / 8.3e-17. A
  real coupled pair at `(w_a, w_b) = (0.1, −0.15) w_1` against its reverse:
  `Z^{(ab),σ}` and `P^{(ab),σ}` equal and `D^{(ab),σ}` opposite bit for bit
  in both channels (every odd factor enters the even solve in pairs). The
  time-odd pair receives a typed refusal before any solve.
* *Static limit* (NH₂): `β(0; 0, 0)` against the open-shell static `β`
  0 of 27 components differ in any bit (3 solves); `γ(0; 0, 0, 0)` against
  `−Φ(F, F, F, F)` of the quartic engine on the same SCF options 0 of 8
  components differ in any bit (9 solves; the diagonal `aaaa` and five
  mixed-index components) — whatever the engine's four-field frozen scalars
  contribute is below the last bit, and its `h` is evaluated in the same
  slot order.
  (The SCF with the derivative buffers off converges to a state that moves
  `γ` by 2.8e-6 relative at default tolerances; the comparison therefore
  runs both routes on the quartic engine's options.)
* *Closed-shell limit* (water, `force_unrestricted`, SCF and CG at 1e-12):
  the floor — `α(0.03)` of the two references — 6.5e-13; `β` static, SHG
  (0.02), EOPE (0.03), or (0.03) 1.22e-12 each; `γ` static, THG (0.02),
  dc-Kerr (0.03), Kerr (0.02) 1.46e-11, 1.45e-11, 1.45e-11, 1.46e-11
  relative, component by component, in the same solve counts; the two
  channels' even and odd Kerr contributions identical to the last bit.
* *dc-Kerr oracle* (`γ(−w; w, 0, 0)` against the second field difference of
  the open-shell `α(w)`, step `8e-3` halved twice): NH₂ floor 2.745e-6, then
  2.724e-6 / 2.655e-6 / 2.362e-6 at `w = 0.014 / 0.029 / 0.059` (0.99 /
  0.97 / 0.86 × the floor, self-convergence 4.002–4.004); CH₂ floor
  2.287e-6, then 2.278e-6 / 2.249e-6 / 2.123e-6 at `0.023 / 0.047 / 0.094`
  (ratio 3.997–4.000); O₂ floor 4.165e-7, then 4.130e-7 / 4.020e-7 /
  3.573e-7 at `0.031 / 0.063 / 0.126` (ratio 3.994).
* *Electro-optic oracle* (`β(−w; w, 0)` against the first field
  difference): NH₂ floor 5.513e-7, then 5.457e-7 / 5.275e-7 / 4.546e-7
  (ratio 3.992); CH₂ floor 6.749e-8, then 6.773e-8 / 6.853e-8 / 7.192e-8
  (1.00–1.07 ×, ratio 4.001–4.004). O₂ is centrosymmetric — its `β` is a
  symmetry zero (2.7e-13) and the comparison has nothing to compare.
* *Permutations*: the Kerr output-leg residual on NH₂ 7.8e-13 / 8.4e-13 /
  1.2e-12 at `w = 0.014 / 0.029 / 0.059` and on CH₂ 4.3e-13 / 1.1e-12 /
  1.9e-12 at `0.023 / 0.047 / 0.094`, beside worst CG residuals of 2e-11 to
  7e-11 — the UCPHF solves' floor (their identity preconditioner stops near
  the 1e-10 tolerance), and it follows the solver: with the CG tolerance at
  1e-13 the largest-`w` residual falls to 1.3e-15 (NH₂) and 3.1e-15 (CH₂),
  where an `O(w²)` assembly defect would not move. The lossless permutation
  Across processes at `0.1 w_1`: THG 8.0e-13 / 1.8e-12, dc-Kerr 7.6e-13,
  7.7e-13 / 4.0e-13, 4.1e-13, Kerr 7.8e-13 / 5.3e-13 for `γ` (NH₂ / CH₂);
  SHG, EOPE, or ≤ 3.3e-16 for `β`.
* *Non-vacuity* (CH₂): the triplet's Kerr `γ` and EOPE `β` at `w = 0.023`
  differ from the restricted singlet's on the same geometry by 0.99 and 1.09
  relative; the per-channel even contributions to `γ` are 49 (α) and 413 (β)
  on a scale of 459, the odd ones 0.093 and 1.46 (to `β`: even 7.1 / 17.3,
  odd 1.9e-3 / 2.5e-2); the cross-spin kernel image of the `z` leg is 0.82 of
  its full first-order kernel.

##### 24.11.7 What stays open

* **Time-odd dynamic legs in a pair**: (24.28) is generic in
  the parity and gated for both; the time-odd pair needs the coupled
  `(A+B)⁻¹` partner of a SECOND-order object and is refused by name.
* **Spin-dependent and spin-flip perturbations.** Every leg here is
  spin-conserving and spin-free in its AO operator. A Zeeman-type leg
  (`V^α = −V^β`) fits (24.28) unchanged but is not wired; a spin-flip leg
  (`α → β` rotations) is outside the collinear block structure altogether.
* **The static entry.** `static_second_hyperpolarizability` keeps its
  open-shell second-order response refusal (its `FieldSecondOrder` pair route is restricted); the
  open-shell static `γ` is reached as `γ(0; 0, 0, 0)` of this route and as
  `−Φ(F, F, F, F)` of the quartic engine.
* Damping (damped dynamic response), metric-carrying dynamic legs, and the TD
  convention (`K_anti = 0`) are as in §24.10.7.

### 25. The finite-`q` dielectric function `ε_L(q)` on the `(k+q, k)` layout — the plane wave as a q-modulated shell potential, the Γ cross gate that pins the response, and what the head of a damped kernel does and does not allow (serves design §3, the finite-q dielectric response; built on §3's kernel, `dfpt::kernel_q`; written before the code, measured after it)

#### 25.1 The object, and what the g-xTB energy sees of a plane wave

Let an external electrostatic potential `φ_ext(r) = λ e^{iq·r}` act on a periodic cell. The
g-xTB electrostatics is a shell-charge functional: the only place an external potential enters
the energy is `E' = Σ_s q_s φ(R_{A(s)})` on the Mulliken shell charges, point-like at the sites
(the CPCM-X `ShellPotential` perturbation is the same object at `q = 0`, and the uniform field
couples the same way through `−F·r` at the sites). So the perturbation of a plane wave is the
q-MODULATED shell potential

    v_{s,L} = e^{iq·(τ_{A(s)} + T_L)}  =  e^{iq·T_L} v_s ,     v_s := e^{iq·τ_{A(s)}} ,          (25.1)

on shell `s` of cell `L`, and its AO operator is the column-phased map of `CONV-COLPHASE`
(design §3, `PhasedHomeRow::shell_potential_map` with the charge sign),

    δF(T)_{μν} = −½ ( v_{s(μ)} + e^{iq·T} v_{s(ν)} ) S(T)_{μν} ,                                 (25.2)

which is exactly the map the q-phased kernel applies to its own induced potential. The
`(k+q, k)` matrix elements the old deferral asked for ("of `e^{i(q+G)·r}`") are therefore not a
new integral family: in the shell-charge model the plane wave has no `G ≠ 0` structure inside a
shell, and its `G = 0` structure is (25.2). The overlap leg of the perturbation is zero (a field
moves no metric), so the metric density of §3's solve vanishes and the `(k+q, k)` solve is the
phonon one with `∂S/∂u(q) = 0`.

#### 25.2 The response and its normalization gate

The first-order density `δP_q(k)` on the `(k+q, k)` layout solves `(D + K_q) U = −V` with the
Route-B kernel of §3; its Mulliken dual population (design §3) gives the induced shell charges
`δq_s = −δpop_s`, the atomic charges `δQ_A = Σ_{s∈A} δq_s`, and the plane-wave component of the
induced charge density per primitive-cell volume:

    χ(q) := δρ(q)/λ = (1/V) Σ_{A ∈ cell} δQ_A e^{−iq·τ_A}       (bohr⁻³).                    (25.3)

**The Γ cross gate.** At the commensurate `q = b₁/2` on a `[2,1,1]` torus the plane wave is real
on the supercell, `cos(q·R)`, so the same response can be solved on the supercell at Γ with the
production restricted CPHF and the production Γ kernel — a second solver and a second kernel
(the supercell Ewald sum, head and all, against the q-phased fold of it). The finite-q shell
charges unfolded as `Re(δq_s e^{iq·T_L})` reproduce the Γ solve's Mulliken charges shell by
shell to **1.8e-14** relative on rock salt (`dfpt::field_q`, gate 0). Everything below rests on
that number: `χ(q)` is the model's response, exactly.

**Collinear spin.** The BvK supercell contains both real quadratures of the commensurate
plane wave, `cos(q·r)` and `sin(q·r)`. The two coupled spin-density responses
come from the unrestricted g-xTB kernel of the same reference. For primitive shell
`s`, their sum is projected as
`δq_s(q) = (1/N) Σ_T exp(−iq·T) [δq_s^cos(T) + i δq_s^sin(T)]`.
The induced charges must unfold to the same phase on every cell. The projection is
the real-supercell representation of the translation-sector decomposition in
[Gonze, Phys. Rev. B 55, 10337](https://doi.org/10.1103/PhysRevB.55.10337) and
[Gonze and Lee, Phys. Rev. B 55, 10355](https://doi.org/10.1103/PhysRevB.55.10355).
The implemented collinear route uses integer spin occupations and resolved spin gaps.

#### 25.3 Macroscopic screening and local fields

For a unit external plane wave the reducible response in (25.3) includes the self-consistent
redistribution of charge on every shell. A bare test charge sees the total electrostatic
potential of this induced charge plus the external wave. Its macroscopic component gives

    (ε⁻¹)₀₀ = 1 + v₀ χ₀₀,       v₀ = 4π/|q|²,       ε_L = 1/(ε⁻¹)₀₀.             (25.4)

The longitudinal charge response per unit total macroscopic potential is χ₀₀ ε_L.
In a scalar Coulomb model this equals the irreducible polarizability P. For example,
v₀ = 1 and P = −3 give χ = P/(1 − v₀P) = −0.75 and ε_L = 4. In a matrix model,
microscopic local fields enter through inversion of the dielectric matrix before
taking its head. The individual microscopic entry P₀₀ generally differs from χ₀₀ ε_L.

The response solver uses the damped shell interaction. The projected induced shell
potential and the kernel head are also reported. A negative inverse test-charge head
indicates that the model's induced charge overscreens the external wave when observed
with the bare Coulomb interaction. The finite torus does not establish a long-wavelength
limit. The homogeneous electric-field calculation in §23 yields a separate observable.

#### 25.4 Gates

1. Supercell Γ CPHF reproduces the shell charges at half a reciprocal lattice vector (§25.2).
2. Scalar screening and a two-component local-field model verify the inverse-head construction.
3. On rock salt, the test-charge potential reconstructed from the induced atomic charges
   agrees with (25.4). Time reversal relates the results at q and −q.
4. For a tilted NH₂ crystal at `q = ±(1/3,0,0)` on a `[3,1,1]` torus, all
   supercell shell charges agree with independent reconverged UHF calculations.
   Central field widths of 0.004, 0.002, 0.001 and 0.0005 hartree per unit
   charge give a Richardson maximum error of 4.18e-10 at a charge-response
   scale of 0.63234 per unit external potential. The response residual is
   1.89e-12 and `ε_L = 1.24615465035`.
5. **Refusals by name**: `q` on the Γ lattice (where the plane wave is
   uniform), a molecule, an incommensurate `q`, a reduced `k` grid, and
   fractional spin-band occupations in the collinear route.

### 26. The optical-activity tensor `G′(ω)` from the paired Casida response — no eigenstates, the odd half of the field leg contracted with `L`, and the complete-manifold sum over states as the gate (serves design §13 rows "optical rotation" / ROA, optical activity; written before the code)

#### 26.1 The object in the crate's conventions

`magnetic::ecd` pins, by its gates, `R_n = Im(⟨0|μ̂|n⟩·⟨n|m̂|0⟩) = −(1/2c) d_n·l_n` with
`μ̂ = −r̂`, `m̂ = −L̂/2c`, `d_n = √2⟨(X+Y)_n|d_ov⟩` (length-gauge transition dipole) and
`l_n = √2⟨(X−Y)_n|m_ov⟩` (`m_ov = [CᵀM_bC]_{ai}`, `⟨μ|L̂_b|ν⟩ = −iM_b` about the gauge origin
`O`). Barron's electric-dipole–magnetic-dipole polarizability is then

    G′_ab(ω) = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩)/(ω_n² − ω²) = (ω/c) Σ_n d^n_a l^n_b/(ω_n² − ω²) .   (26.1)

#### 26.2 Without eigenstates

The paired solve `[(A+B) − ω²Δ⁻¹]Z = −V` (V the `vo` block of `r_a`) has the spectral form
`Z = −Σ_n ω_n (X+Y)_n⟨(X+Y)_n|V⟩/(ω_n² − ω²)` (the resolvent in the Casida basis), and the odd
half `D = ωΔ⁻¹Z` (theory §33.7.2, `(X−Y)_n = ω_nΔ⁻¹(X+Y)_n`) is
`D = −Σ_n ω (X−Y)_n⟨(X+Y)_n|V⟩/(ω_n² − ω²)`. Contracting with `m_ov`,

    Σ_ai m_ov[b]_ai D_a,ai = −(ω/2) Σ_n d^n_a l^n_b/(ω_n² − ω²) ,     G′_ab(ω) = −(2/c) Σ_ai m_ov[b]_ai D_a,ai .   (26.2)

Three PCG solves per frequency, no diagonalization; the anti-Hermitian `L` reads only the
antisymmetric part of the first-order density, which is bilinear in `D` — the same object the magneto-optical response
built for the magneto-optical response, here with a single external field.

#### 26.3 Gates (measured)

1. (26.2) against (26.1) over the complete RPA manifold (`n_states` = the occupied–virtual
   dimension, `manifold_complete` asserted) on the chiral H₂O₂ at `ω = 0.04, 0.02, 0.01` Eh:
   a Davidson eigen route against a PCG response route, the same operators.
2. The `O(ω)` law on the isotropic part (`G′/ω` with a Richardson ratio of 4 on halving `ω`);
   the achiral structural zero (water, C2v) of the isotropic part.
3. The finite-basis origin dependence of the length-gauge isotropic part on H₂O₂ (a 1-bohr
   shift), measured and reported, exactly as §22.1 does for `R_n` — no London phase is claimed.
4. On collinear UHF the source is the exact electric dipole in each spin
   channel. Each spin has occupation one, so its contribution to (26.2)
   has coefficient `−1/c`. The spin channels are coupled in the Casida
   solve. For H₂O₂⁺ at a 110° dihedral the complete 45-root RPA sum agrees
   with the response to 7.53e-14 relative in `G′` and 2.76e-14 in `α`.
   The reflected `G′` agrees with the polar–axial tensor transformation
   to 7.22e-15. The 90° geometry has a negative squared RPA frequency.
5. A periodic cell, an unstable or fractionally occupied reference, and a
   frequency in the excluded interval around or above the lowest pole
   produce an input or response error.

ROA intensities require `∂G′/∂R` and `∂A/∂R` at the same finite `ω`.
Section 27 derives their analytic static–dynamic response.

### 27. Raman optical activity from the `(R, F(ω))` second order — the odd sector of a static–dynamic pair in the fixed-projector parametrization, the electric-dipole–quadrupole tensor `A(ω)`, and the mode invariants (serves design §13 row ROA, Raman optical activity; built on §3, §24 and §26; written before the code)

#### 27.1 What ROA needs, and why it is a second order and not a third

Barron's far-from-resonance ROA intensities of a normal mode `p` are
built from the derivatives, along the mass-weighted normal coordinate
`Q_p`, of three response tensors at the incident (laser) frequency `ω`:
the electric-dipole polarizability `α_ab(ω)`, the electric-dipole–
magnetic-dipole tensor `G′_ab(ω)` of §26, and the electric-dipole–
electric-quadrupole tensor

```text
  A_{a,bc}(ω) = 2 Σ_n ω_n Re(<0|μ_a|n><n|Θ_bc|0>) / (ω_n² − ω²),        (27.1)
  Θ_bc = ½ Σ_i e_i (3 r_ib r_ic − r_i² δ_bc)   (traceless, about the origin O).
```

With the conventions §26 pins (`μ = −r`, `m = −L/2c`, the paired legs
`Z_a = (X+Y)/2` of the perturbation `+r_a` at `ω`, `D_a = ωΔ⁻¹Z_a`), every
one of the three is a FIRST-order contraction of the same three field legs:

```text
  α_ab   = −<r_b,   Π_Z^a>,    A_{a,bc} = −<q_bc, Π_Z^a>,    G′_ab = −(1/2) <L_b, Π_D^a>,   (27.2)
  Π_Z^a  = C(Ẑ_a f + f Ẑ_aᵀ)Cᵀ,     Π_D^a = C(D̂_a f − f D̂_aᵀ)Cᵀ,
  q_bc   = ½(3 M_bc − δ_bc Σ_d M_dd),   M_bc = <μ|(r−O)_b (r−O)_c|ν>,
```

The ROA convention uses the atomic-unit magnetic dipole −L/2. Multiply the optical-activity tensor of §26 by c before comparing it to this tensor. The CID formulas contain the radiation factor 1/c.


where `<X, Y> = Σ_μν X_μν Y_μν`, `f = 2` on the occupied columns, `Ẑ_a`/`D̂_a`
the `vo` amplitudes embedded in the `norb × norb` layout, and `L_b` the real
antisymmetric angular-momentum matrix of `magnetic::giao` about `O`. The sign
of the `G′` line is fixed by §26's `G′_ab = −(2/c) Σ_vi (L_b)_vi D_a,vi`
through `<L_b, Π_D^a> = +4 Σ_vi (L_b)_vi D_a,vi` (the antisymmetric `L`
meets both blocks of the antisymmetric density with the same sign; the
identity gate of §27.5 pins the sign, which the first draft of this section
had wrong by a transposed trace). The
length-gauge `α` of (27.2) is the `alpha_length` of §26, not the model
field-coupling polarizability of `response::polarizability`: ROA mixes `α`
with `G′` and `A` in the same invariant, and the three must be the same
operator family (exact integrals about one origin) or the pseudoscalar
combinations are not even origin-consistent.

A nuclear derivative of any of the three is therefore a SECOND-order
quantity — the `(R, F(ω))` pair — contracted with a property operator, not a
third-order energy derivative: `∂_R α_ab = −<∂_R r_b, Π_Z^a> − <r_b, P^{(Ra)}>`
and likewise for `A` with `q_bc` and `P^{(Ra)}`, and

```text
  ∂_R G′_ab = −(1/2) [ <∂_R L_b, Π_D^a> + <L_b, Π_D^{(Ra)}> ],                   (27.3)
```

with `P^{(Ra)}` the even (cos) second-order density that §3's solver
already delivers for a static–dynamic pair at the sum frequency `ω`
(§24.1), and `Π_D^{(Ra)}` the odd (sin) second-order density that nothing
in the crate built before this section. The 2n+1 route of `response::raman`
is not used: it interchanges the geometry leg into a Hellmann–Feynman
index, which needs the quasi-energy 2n+1 rule on dynamic legs including
their odd halves — exactly the machinery the signed dynamic-response legs note of §24.9 says the
engine does not have. The direct route costs `3 × 3N` dynamic second-order
solves per frequency and needs no new engine, only the missing sector.

#### 27.2 The fixed-projector time-dependent equation and its `(R, F(ω))` second order

§3 derives every static second order from the generalized eigen-condition
`F(λ) C_o(λ) = S(λ) C_o(λ) ε_o(λ)` with the occupied columns parametrized
as `C_o(λ) = C(1 + U(λ))_{·o}` (`U` has only occupied columns, `U_oo =
−½𝔰_oo`; the "fixed projector" of `SecondOrderRhs`). Its time-dependent
form is TDHF in the non-orthogonal basis,

```text
  F(t) C_o(t) = S C_o(t) ε_o(t) + i S Ċ_o(t),                                       (27.4)
```

and multiplying by `Cᵀ` gives, in the MO layout,
`𝔉(1+U)_{·o} = 𝔰(1+U)_{·o} ε_o + i 𝔰 U̇_{·o}`. The first two terms are what §3
expands; the third is new, and it is the whole difference between the static
and the dynamic second order.

Take the static leg `R` (`U^R`, `𝔉^R`, `𝔰^R`, `ε^R_o` of a `FirstOrderLeg`)
and the dynamic leg of the perturbation `+r_a cos ωt`, whose rotation is
`U^a(t) = Ẑ cos ωt − i D̂ sin ωt` (the sign of the odd half is the crate's
convention `D = +ωΔ⁻¹Z`; flipping it flips every `D` below together and
changes nothing). The second-order rotation is `U^{(Ra)}(t) = Û_Z cos ωt −
i Û_D sin ωt`, and the `(R, a)` coefficient of `i𝔰U̇` is

```text
  cos ωt:  +ω (𝔰^R D̂ + Û_D)_{·o},        sin ωt:  −iω (𝔰^R Ẑ + Û_Z)_{·o}.        (27.5)
```

**The cos (even) equation.** Its `(v, i)` block is §3.3's fixed-projector
right-hand side with `a = R`, `b = the Z leg` (the dynamic leg's `𝔉^a =
Cᵀ(r_a + K[Π_Z^a])C`, `𝔰^a = 0`, `ε^a_o = 𝔉^a_oo` — the multiplier formula
of §3.2 stays valid because `D̂` has no `oo` block), plus the cos term of
(27.5), and the kernel acting on `Û_Z` on the left as always:

```text
  [Δ + K] Û_Z,vi = rhs_static(U^R, Z_a)_vi + ω (𝔰^R_vv D_a + Û_D)_vi.               (27.6)
```

**The sin (odd) equation.** The Fock matrix has no sin component: the kernel
sees only the even density (the symmetrized Mulliken shell charges of an
antisymmetric matrix vanish identically, §33.7 / §26), `∂_R` of that zero is
zero, and `r_a` multiplies `cos ωt`. What is left is one-particle algebra,
closed form:

```text
  Δ_vi Û_D,vi = ω (𝔰^R_vv Z_a + Û_Z)_vi − (𝔉^R_vv D_a)_vi + (𝔰^R_vv D_a)_vi ε_i + (D_a ε^R_o)_vi,   (27.7)
```

with `𝔉^R_vv`, `𝔰^R_vv` the virtual–virtual blocks of the static leg's full
first-order Fock and metric, `ε_i` the reference occupied energies and
`ε^R_o` the static leg's Lagrange multiplier. Substituting (27.7) into
(27.6) puts `ω²Δ⁻¹Û_Z` on the operator — the paired shift of §24.1 — and
leaves an extra right-hand side:

```text
  [Δ + K − ω²Δ⁻¹] Û_Z = rhs_static + ω 𝔰^R_vv D_a
                       + ωΔ⁻¹[ ω 𝔰^R_vv Z_a − 𝔉^R_vv D_a + (𝔰^R_vv D_a) ε_o + D_a ε^R_o ].   (27.8)
```

The code before this section solved (27.8) without its second line (the
shifted operator on the static right-hand side). That is the `(R, F(ω))`
instance of the `O(ω²)` defect §24.9 records for the `(F(ω), F(ω))` pairs:
every term of the missing line is `O(ω²)` (`D = O(ω)`), and every term
carries the static leg's `vv` block or multiplier — objects a static
second order never needs because a static `Z` satisfies `𝔉^a_vo + ΔZ = 0`
exactly, while the dynamic `Z` satisfies it only up to `ωD`. A cross-check
that the sector is right: differentiating (27.8) from the fully transported
basis `C′ = C(1 + dR W)` (`W + Wᵀ = −𝔰^R` on every block) and converting
with `Û_Z = Z^{(Ra)}_transported − ½𝔰^R_vv Z_a` reproduces (27.8) term for
term only when the static reduction `½𝔰_vv[𝔉^a_vo + ε_v Z + Z ε_o] = 𝔰_vv Z
ε_o` is replaced by its dynamic form (the two differ by exactly `½ω 𝔰^R_vv
D_a`); the fixed-projector derivation never uses that reduction and is the
one the code implements.

**The `oo` blocks.** The even `Û_Z,oo = −½T^{(Ra)}_oo` is §3.1's closed form
and enters `P^{(Ra)}` through its symmetric part. The odd sector is the
mirror image: the sin part of the orthonormality `(1+U)ᴴ 𝔰 (1+U) = 1` at
order `(R, a)` fixes the antisymmetric part of `Û_D,oo`,

```text
  Û_D,ij = −½ Σ_v [ (U^R_vi + 𝔰^R_vi) D_a,vj − (U^R_vj + 𝔰^R_vj) D_a,vi ],          (27.9)
```

and its symmetric part is the gauge freedom of the odd sector (it drops out
of `Û_D f − f Û_Dᵀ`). Both `oo` blocks are what keep the electron count and
the current conserved at second order: without `Û_Z,oo`, `Tr(S P^{(Ra)}) =
2f Σ_vi (U^R_vi + 𝔰^R_vi) Z_a,vi ≠ 0`, and the length-gauge `∂_R α` would
depend on the dipole origin — the check that caught the omission while this
section was written.

**The odd second-order density** is the sin coefficient of
`C(1+U) f (1+U)ᴴ Cᵀ` at order `(R, a)`, with the same prefactor as `Π_D^a`:

```text
  Π_D^{(Ra)} = C[ Û_D f − f Û_Dᵀ − U^R f D̂_aᵀ + D̂_a f U^{Rᵀ} ]Cᵀ,                      (27.10)
```

antisymmetric, built from the solved `Û_D,vo` of (27.7), the closed-form
`Û_D,oo` of (27.9), the static rotation `U^R` (occupied columns) and the
first-order odd amplitude. (27.3) contracts it with `L_b`.

For a collinear unrestricted reference, the rotation, energy gaps,
metric blocks, occupied multiplier and occupations in (27.7)–(27.10)
carry a spin index. Occupied orbitals carry unit weight in each channel.
The derivative of the static Fock and the even second-order solve use
the full two-channel kernel. The odd elimination uses each channel's
own gaps. The resulting even and odd density derivatives are summed
over spin before contraction with the spin-free operators in (27.3).
This extends the static–dynamic pair to open-shell Raman optical activity
for the same length-gauge Hamiltonian used by `optical_activity`.

#### 27.3 The integral derivatives, and the origin

`∂_R r_b`, `∂_R q_bc` and `∂_R L_b` are geometry derivatives of AO
integrals at fixed origins. The two centre channels (`d_center_a`,
`d_center_b` of `moment_grad_cgto_multi` for the moments; `h_ab`, `h_bb` of
`moment_block_second_derivatives` for `L_b = ε_bcd (r−O)_c ∂_d = −ε_bcd
∂/∂B_d <μ|(r−O)_c|ν>`), never the origin channel, plus the q-vSZP
coefficient response — the four `(side, dq|dcn)` substituted blocks scaled
by the EEQ-charge and basis-CN drivers, the chain every other integral
derivative of the crate carries (`magnetic::gradient`'s `T^mag` leg is
the template). The dipole is evaluated at the coordinate origin, matching
`optical_activity`. A shift by a scalar times the SCF overlap contracts to
zero with a fixed-electron-count response density. Shifting the raw dipole
integrals instead would use the unregularized overlap and retain a small
term proportional to the SCF overlap regularizer. The quadrupole and `L`
use the same gauge origin `O`, which makes the combination `β(G′)² +
β(A)²/3` the object whose origin dependence is a finite-basis artefact and
not a definition mismatch. The dependence is measured (a 1-bohr shift), as
§26 measures it for `G′`; no London phase is claimed.

#### 27.4 Modes and invariants

With the analytic Hessian's Eckart-projected modes `l_p` (mass-weighted,
orthonormal) the derivative along `Q_p` of a tensor `T` is `Σ_i (∂T/∂R_i)
l_{p,i}/√m_i`, as `vibrational` contracts `∂α/∂R`. Per mode (Barron 2004,
§7.3; all tensors are the `Q_p` derivatives, `ω` the laser frequency):

```text
  α²      = (1/9) α_aa α_bb,             β(α)²  = ½(3 α_ab α_ab − α_aa α_bb),
  αG′     = (1/9) α_aa G′_bb,            β(G′)² = ½(3 α_ab G′_ab − α_aa G′_bb),
  β(A)²   = ½ ω α_ab ε_acd A_{c,db},                                               (27.11)

  Δ(0°)   = 4 [45 αG′ + β(G′)² − β(A)²]      / (c [45 α² + 7 β(α)²]),
  Δ(180°) = 8 [3 β(G′)² + β(A)²]              / (c [45 α² + 7 β(α)²]),
  Δ_x(90°)= 2 [45 αG′ + 7 β(G′)² + β(A)²]     / (c [45 α² + 7 β(α)²]),
  Δ_z(90°)= 2 [3 β(G′)² − β(A)²]              / (3 c β(α)²).                        (27.12)
```

The Raman denominators are the ones `vibrational` reports (`45α² + 7β(α)²`
is the Raman activity up to units), so a CID is the ROA numerator over the
same mode's Raman activity, dimensionless. Every invariant on the ROA side
is a pseudoscalar: on an achiral molecule the symmetric part of `G′` and of
`ε_acd A_{c,db}` vanishes at every geometry and along every mode, so `αG′`,
`β(G′)²` and `β(A)²` are structural zeros there — the gate that exercises
the whole pipeline (Hessian, modes, three tensor derivatives) at once.

#### 27.5 Gates

1. `∂_R α_ab`, `∂_R G′_ab`, `∂_R A_{a,bc}` of the analytic route against
   Richardson-arbitrated central differences of §26's `optical_activity`
   (extended with `A`) along a nuclear coordinate on the chiral H₂O₂, at
   the fixed origin, per component, ratio window `[3.5, 4.5]` on every
   component above the noise floor. This is the gate of (27.7)–(27.10):
   the even sector alone (α, A) tests the missing line of (27.8); `G′`
   tests the odd sector on top of it.
2. `G′` from the AO contraction (27.2) against §26's `vo` sum at the
   reference geometry (an identity, `≤ 1e-14`).
3. The achiral zero of every ROA invariant on water, per mode.
4. The origin dependence of the per-mode invariants for a 1-bohr shift,
   measured and reported.

Measured (after the code): gate 1 on H₂O₂ at `ω = 0.02`, origin
`(0.1, −0.2, 0.3)`, coordinates 6 (an H along x) and 2 (an O along z),
`h = 1e-2` bohr — worst relative gaps `∂α` 3.7e-10 / 1.9e-10, `∂G′` 1.1e-9 /
2.8e-9, `∂A` 6.7e-10 / 1.6e-9, with 16 / 15 components carrying a resolved
ratio inside `[3.5, 4.5]` (at `h = 2e-3` the `h²` term of these smooth
tensors sits at the SCF noise of the differences and no ratio is resolved:
the step is part of the gate); gate 2 at the level of two independent PCG
solves (~1e-10 of the scale); gate 3 on water: `αG′` ~1e-16, `β(G′)²` ~2e-16,
`β(A)²` ~3e-18 of the whole-tensor products; gate 4: `Δ(180°)` over H₂O₂'s
six vibrations from −3.6e-5 to +2.5e-5, the 1-bohr origin shift moving the
`Δ(180°)` numerator by 1.0e-7 of the Raman activity at worst. The integral
derivatives of §27.3 against the base matrices: worst 3e-10 absolute on
scales 0.07–3.5 for all three families, every element.

For collinear H₂O₂⁺ at 110° torsion, `(Nα, Nβ) = (7, 6)`, and
`ω = 0.012 Eh`, the lowest RPA pole is `0.06960500346 Eh`. At origin
`(0.13, −0.07, 0.05)` bohr the analytic derivatives were compared with
reconverged optical tensors at both signs of each Cartesian displacement.
The four steps were `0.004`, `0.002`, `0.001` and `0.0005` bohr. In all 540
components the maximum errors after Richardson extrapolation, normalized
by each tensor family's largest derivative, were `1.80e-8` for `∂α`,
`3.58e-8` for `∂(cG′)` and `1.24e-7` for `∂A`. The maximum raw errors fell
by about four when halving the step. The analytic residual was `9.91e-13`.
At this fixed geometry one vibrational mode is imaginary and the response
frequencies remain below the first electronic pole. Across the six
vibrational modes all four CID channels reverse sign under reflection with
a maximum absolute residual of `4.33e-17`. PyO3 and ASE agree on all
Cartesian tensors and modes, and the CLI agrees at its printed precision.

#### 27.6 Cost

`3N` static CPHF legs (the Hessian's own, solved once more here because
the vibrational route does not keep them), `3` paired dynamic legs, `9N`
paired dynamic second-order solves at the shifted operator, one kernel-Jet
`F^{(R)}_P[Π_Z^a]` per pair, the three integral-derivative families
(`3N × (3 + 6 + 3)` AO matrices, built once), and one analytic Hessian.
Linear in `N` in the number of solves; each solve is the ordinary paired
PCG of §24. Registered in design §12 as the ROA entry.


### 28. The broken-symmetry exchange coupling `J` between two spin sites — the Yamaguchi mapping, its two limits, and what a broken-symmetry determinant of this Hamiltonian is (serves design §13 row "Heisenberg J (broken symmetry)", CLI `--heisenberg`, broken-symmetry exchange coupling; written before the code)

#### 28.1 The model and its spectrum

Two spin sites `A` and `B` with local spins `S_A ≥ S_B` couple as

```text
  H_spin = −2 J Ŝ_A · Ŝ_B            (J < 0 antiferromagnetic, J > 0 ferromagnetic)
  E(S)   = −J [ S(S+1) − S_A(S_A+1) − S_B(S_B+1) ],   S = S_A − S_B, …, S_A + S_B
```

so the Landé interval is `E(S−1) − E(S) = 2JS`; for two `S = ½` sites
`E_singlet − E_triplet = 2J`. The convention is part of the result and every
surface prints it: a factor-two convention (`−J Ŝ_A·Ŝ_B`, `+J`, `J Σ_{i<j}`)
changes the number, not the physics.

#### 28.2 The two determinants

`S_max = S_A + S_B`, `S_min = S_A − S_B`. The HIGH-SPIN (HS) determinant is
the unrestricted SCF at `M_s = S_max` — in the localized limit a pure spin
state, `⟨Ŝ²⟩_HS = S_max(S_max+1)`. The BROKEN-SYMMETRY (BS) determinant is
the unrestricted SCF at `M_s = S_min` whose site-`B` spin is flipped
(site `A` keeps `+S_A`, site `B` carries `−S_B`). It is not an eigenfunction
of `Ŝ²`: in the localized limit it is the Ising product state with
`⟨Ŝ_A·Ŝ_B⟩_BS = −S_A S_B`, a mixture of every `S` from `S_min` to `S_max`,
and

```text
  ⟨Ŝ²⟩_BS(localized) = S_min(S_min+1) + 2 S_B .
```

The site whose spin is flipped is always the one with fewer unpaired
electrons (so `M_s = S_min ≥ 0` keeps `α` as the majority channel); for
`S_A = S_B` either site may be flipped and the two BS determinants are
related by the global spin flip, so their energies are equal — a gate.

#### 28.3 Three mappings

With `ΔE = E_BS − E_HS`:

```text
  Noodleman  (weak overlap, localized magnetic orbitals):
             ⟨H⟩_HS − ⟨H⟩_BS = −2J S_A S_B − 2J S_A S_B  ⇒  J_N = ΔE / (4 S_A S_B)

  Bencini/Ginsberg (strong overlap, BS ≈ the pure S_min state):
             E(S_min) − E(S_max) = J [S_max(S_max+1) − S_min(S_min+1)] = J (4 S_A S_B + 2 S_B)
                                                                   ⇒  J_B = ΔE / (4 S_A S_B + 2 S_B)

  Yamaguchi  (spin-projected, both limits):
                                                        J_Y = ΔE / (⟨Ŝ²⟩_HS − ⟨Ŝ²⟩_BS)
```

The Yamaguchi denominator is the other two in their limits: with the
localized `⟨Ŝ²⟩` of §28.2 it is `S_max(S_max+1) − S_min(S_min+1) − 2S_B =
4S_AS_B` (Noodleman); when the BS SCF collapses onto the pure `S_min`
state, `⟨Ŝ²⟩_BS = S_min(S_min+1)` and it is `4S_AS_B + 2S_B` (Bencini).
So `J_Y` is the one number that is right in both regimes without the
caller knowing which regime the molecule is in, and it is the headline
value; `J_N` and `J_B` are reported beside it with their conditions.
For two `S = ½` sites: `J_N = ΔE`, `J_B = ΔE/2`, and a collapsed BS
(closed-shell singlet, `⟨Ŝ²⟩ = 0`) gives `J_Y = (E_S − E_T)/2`, the exact
Landé interval of §28.1 — the collapse identity, a gate.

#### 28.4 `⟨Ŝ²⟩` of an unrestricted state

```text
  ⟨Ŝ²⟩ = S_z² + ½(N_α + N_β) − Tr(P^α S P^β S)
         + ¼ [N_α + N_β − Tr(P^α S P^α S) − Tr(P^β S P^β S)]
```

with `N_σ = Tr(P^σ S)` — the expression `--uhf` has printed as
`<S**2>` since the UHF track landed, moved into the library
(`spin::broken_symmetry::spin_squared`) unchanged, so the CLI line and
the mapping read the same number. The last line is the number variance of
the independent-particle thermal ensemble (`kT > 0`); it vanishes
identically for an integer-occupied determinant, where `(P^σS)² = P^σS`.

#### 28.5 Site spin populations: assigning the local spins, verifying the BS

```text
  ρ_X = Σ_{μ ∈ X} [(P^α − P^β) S]_μμ          (Mulliken, the model's own charge partition)
```

When the caller does not state the unpaired counts `(n_A, n_B)`, they are
read from the HS state: `n_X = round(ρ_X^HS)`, accepted only if every
`|ρ_X^HS − n_X| ≤ 0.35`, `n_A, n_B ≥ 1` and `n_A + n_B = 2 S_max`
(the requested multiplicity minus one) — otherwise a typed refusal that
prints the populations and asks for the counts. A spin density spread over
a ligand is the normal case, which is why the counts may be given
explicitly. After the BS SCF the same populations verify it: the result
is BROKEN-SYMMETRY (`localized = true`) when the flipped site's population
is negative and the kept site's positive, each beyond a quarter of its
count; otherwise the BS SCF collapsed (strong overlap) and the result says
so: `J_Y` is then the Bencini-limit value of §28.3 and `J_N` does not
apply.

#### 28.6 The guess

The BS determinant is a different SCF solution at the same `M_s = S_min`
as a delocalized low-spin one, and an SCF started from the default guess
usually finds the delocalized one. The guess is built from the converged HS
spin densities: on the flipped site's diagonal AO block the two channels
are exchanged, on the blocks coupling it to the rest both channels take the
spin average `½(P^α + P^β)`, and everything else is kept. It is a hint
(`GeneratedScfOptions::initial_spin_density`): the SCF decides the fixed
point, is verified by its usual tolerances, and §28.5 reports what it
found. For `n_A = n_B` the BS state has `M_s = 0` and runs through
`force_unrestricted`, the escape hatch that exists for exactly this kind
of broken-symmetry basin.

#### 28.7 What this `J` contains, and what is refused

The two energies are SCF energies of the full g-xTB functional at one
geometry. Its spin dependence is the mean-field on-site shell spin
polarization and the per-spin unified exchange; there is no inter-site
two-electron exchange integral beyond what those terms carry, so the
coupling is the model's kinetic (overlap / `H0`) superexchange plus its
on-site polarization — an interpretation of two model energies, exactly
as the spin-spiral `J(q)` of design §9.3 is. The number is reported with
that statement and its convention. A periodic cell is refused (Periodic broken-symmetry exchange): the lattice exchange is the spin-spiral / magnon route, and a
BS determinant of a cell would need the site split per image.

#### 28.8 Gates

(a) The localized limit: two H atoms, the triplet and the flipped
`M_s = 0` determinant — `ρ_A → +1`, `ρ_B → −1`, `⟨Ŝ²⟩_BS → 1`,
`J_Y → J_N`, and `|J|` decays exponentially with the separation.
(b) The collapse identity: H₂ at its equilibrium separation, where the BS
SCF lands on the closed-shell singlet — `localized = false`, `J_Y = J_B`,
and `J_Y` equals `(E_S − E_T)/2` from two independent SCFs to the SCF
tolerance. (c) Site-swap invariance for `n_A = n_B`. (d) The typed
refusals: a cell, a closed-shell (`M_s = 0`) request, empty / overlapping /
out-of-range sites, counts that do not add up to the requested
multiplicity, ambiguous populations.
(e) The separated-site limit: at two H atoms 20 bohr apart the HS
triplet, the BS determinant and twice the isolated atom have one energy (to
the D4 tail), so `J → 0` — measured `E_BS = E_HS` to 1e-15, `J = −2.6e-15`
Eh. This gate found a defect outside §28's own code: the final state
carried its spin moments only when the molecule's multiplicity was not 1,
so every `force_unrestricted` `M_s = 0` state reported an energy (and a
gradient) without the spin-polarization term its SCF had minimized — at
20 bohr the BS came out `2 E_spin(H) = 1.628e-2` Eh low. Every unrestricted
state now carries its moments.

#### 28.9 Measurements on real pairs, and one sign that belongs to the model

CH₃···CH₃ (4 Å, staggered): `J_Y = −56.7` cm⁻¹, a localized BS
(`⟨Ŝ²⟩` 2.052 / 1.050). Linear H–He–H, `J_Y(R)` on a 0.05 Å scan from 1.20
to 2.40 Å: antiferromagnetic to ≈1.33 Å (−375 → −20 cm⁻¹), FERROMAGNETIC in
a window to ≈1.63 Å (maximum +53 cm⁻¹ at 1.40 Å), antiferromagnetic beyond
it with a smooth tail (−17.3 at 1.85 Å, −2.5 at 2.40 Å). The curve and every
term of `E_BS − E_HS` are smooth; at 1.625 Å the coupling (`+8.7e-6` Eh) is
the residue of term differences a hundred times larger — EHT `+9.5e-4`,
unified exchange `−1.6e-3`, first-order charge `+1.2e-3`, ACP `−5.1e-4` —
and the window is where the EHT (kinetic superexchange) and exchange
differences change sign against the charge difference. It is therefore a
property of the model's mean-field terms acting through He's minimal
basis, not a numerical or implementation defect; the textbook result for
this system (antiferromagnetic, decaying monotonically) is not reproduced
between 1.33 and 1.63 Å, and a `J` in that regime is reported with that
statement rather than asserted.


### 29. Direct minimization of the SCF energy — the orbital-rotation manifold, the exact gradient and Hessian action, GDM, SOSCF and their DIIS hybrids (serves the SCF mixers `gdm`, `soscf`, `adiis-cdiis-soscf`, `adiis-gdm`; written before the code)

The Fock-mixing drivers find a fixed point of `P ↦ aufbau(F(P))`; the
methods here MINIMIZE `E(P)` over the manifold of idempotent densities of
the right rank, which is what makes them robust where the fixed-point map
oscillates. They need `E` and `F = ∂E/∂P` as functions of `P` alone, which
the generated SCC potential provides: the SCC variables are recomputed
from the density every cycle (`scc_variables_from_density`), so
`F(P) = h + ∂E_nl/∂P` and `E(P)` is the variational energy of every other
section.

#### 29.1 The variable

For an orthonormal reference `C_ref` (`C_refᵀ S C_ref = 1`), occupied
block `C_o` (`n_o` columns), virtual block `C_v`, the rotation

```text
  C(κ) = C_ref exp(K),   K = [[0, −κᵀ], [κ, 0]]   (κ ∈ R^{n_v × n_o})
```

stays `S`-orthonormal for every `κ` (`exp(K)` is orthogonal), and
`P(κ) = f C_o(κ) C_o(κ)ᵀ` with `f = 2` for a closed shell and `f = 1` per
spin channel for an unrestricted one (`κ = (κ^α, κ^β)`, independent
rotations). `oo` and `vv` rotations leave `P` unchanged, so `κ` is the
complete, non-redundant coordinate.

#### 29.2 The gradient

To first order `C_o(κ) = C_o + C_v κ`, so
`δP = f (C_v κ C_oᵀ + C_o κᵀ C_vᵀ)` and `δE = Tr(F δP)`:

```text
  g_ai = ∂E/∂κ_ai |_0 = 2f F^MO_ai ,     F^MO = C_refᵀ F(P) C_ref .
```

In the MO basis (`CᵀSC = 1`, `P = C n Cᵀ`) the Roothaan commutator is
`Cᵀ(FPS − SPF)C = F^MO n − n F^MO`, whose `vo` block is `f F^MO_ai = g_ai/2`:
the gradient vanishes exactly where the commutator does. What the drivers
Measure is the RMS of the raw AO-basis commutator `FPS − SPF` — the
`residual_rms` every Fock-mixing driver reports — which is that MO
commutator transformed by `SC` on both sides (`FPS − SPF = SC [F^MO, n] CᵀS`):
it vanishes at the same points but is not numerically `|g|/2`. The
orthonormalized commutator is only what the DIIS accelerator is fed; no
threshold of this section reads it.

#### 29.3 The exact Hessian action

To second order `C_o(κ) = C_o + C_v κ − ½ C_o κᵀκ`, so

```text
  δ²P = f (C_v κκᵀ C_vᵀ − C_o κᵀκ C_oᵀ)
  E(κ) = E_0 + g·κ + f [Tr(F_vv κκᵀ) − Tr(κ F_oo κᵀ)] + ½ Tr(δP₁ 𝒦[δP₁]) + O(κ³)
```

with `δP₁ = f (C_v κ C_oᵀ + C_o κᵀ C_vᵀ)` and `𝒦 = ∂F/∂P` the SCF kernel
(the CPHF kernel of `hessian::cpscf`, per spin the coupled UCPHF kernel).
Differentiating the quadratic form:

```text
  (H κ)_ai = 2f [ (F_vv κ − κ F_oo)_ai + (C_vᵀ 𝒦[δP₁(κ)] C_o)_ai ]
```

(per spin with `f = 1`, the kernel coupling both channels). In canonical
orbitals `F_vv`, `F_oo` are diagonal and `H` is `2f` times the CPHF
operator `A + B` — the same operator every response section solves, so the
Newton equation needs no new kernel.

The expression is the exact Hessian at any point, not only at a
stationary one: `F_ov` drops out of the second order because the rotation
`[K, n]` of the occupation matrix has no `oo`/`vv` block, so
`½ Tr(F̃ [K, [K, n]]) = f [Tr(κᵀ F_vv κ) − Tr(κ F_oo κᵀ)]` whatever `F_ov` is.
The kernel is applied analytically at the current density mid-SCF: the
geometry-only charge tables (`γ₂`, the shell `Γ₃`, `τ₃`, `γ₄`, the
first-order `μ` and switch constants, the shell–atom map) are built into a
Kernel template by the same assignments the final state uses, before the
SCF starts, whenever a direct-minimization mixer is requested; the
density-dependent inputs (the density, the spin densities, the Mulliken
shell and atomic charges) are taken from the point. No difference quotient
enters `Hκ`.

#### 29.4 SOSCF (second-order SCF)

At the current orbitals, rotate `C_o`, `C_v` to the pseudo-canonical basis
(the eigenvectors of `F_oo`, `F_vv`; `P` and `E` do not move) so that the
diagonal `D_ai = 2f (ε̃_a − ε̃_i)` is the natural preconditioner. Solve the
Newton equation `H κ = −g` by preconditioned conjugate gradients inside a
Trust region of radius `Δ` (Steihaug: stop at the boundary, or on negative
curvature `pᵀHp ≤ 0` far from a minimum), take `C ← C exp(K(κ))`, and
compare the actual energy change with the model's `g·κ + ½ κ·Hκ`:
`ρ = ΔE_actual / ΔE_model`; `ρ < ¼` shrinks `Δ` and a step that raises the
energy is rejected; `ρ > ¾` at the boundary grows it. Near the minimum the
step is the exact Newton step and the convergence is quadratic — the
measured signature (§29.8).

#### 29.5 GDM (geometric direct minimization, Van Voorhis–Head-Gordon)

A quasi-Newton (L-BFGS) minimization in `κ` whose coordinates are always
taken at the current orbitals: after every step the rotated orbitals
become the new reference, so every step is a geodesic of the manifold
leaving the current point, and the stored step/gradient-difference pairs
`(s_k, y_k)` live in the tangent space of the current point. Two
transports keep them there: (1) along the step, a tangent vector keeps its
`ov` coefficients in the moving frame (exact for the step direction
itself, first order for the others — the GDM approximation); (2) the
pseudo-canonical `oo`/`vv` rotations `U_o`, `U_v` that make the
preconditioner diagonal act on stored vectors as `v ← U_vᵀ v U_o`. The
initial inverse Hessian of the two-loop recursion is `D⁻¹` (§29.4). A step
is capped at a maximal rotation (`max |κ_ai| ≤ 0.5` rad); a step that
raises the energy is halved (at most four times) and, failing that, the
history is cleared and the preconditioned steepest-descent step taken.
A pair with `s·y ≤ 0` is not stored.

#### 29.6 The hybrids

Direct minimization is at its best near the minimum and DIIS far from it
is cheap; the hybrids run the existing Fock accelerators first and hand
the orbitals of the last diagonalization to the minimizer once the driver's
own stop-rule residual — the RMS of the raw AO commutator `FPS − SPF`
(§29.2), `rms(F − H)` on the auxiliary engine (§29.9) — falls below the
switch threshold `τ_s` (default `1e-3`; a run that reaches the stop rule
earlier never switches):

- `adiis-cdiis-soscf`: the production ADIIS→CDIIS hybrid, then SOSCF;
- `adiis-gdm`: pure ADIIS, then GDM.

`gdm` and `soscf` alone start from the orbitals of the first Fock built
from the initial guess.

#### 29.7 Stop rule and scope

The orbital-rotation drivers stop when the energy change is at most
`energy_tolerance`, the RMS density change at most `density_tolerance`
And the RMS of the raw AO commutator `FPS − SPF` at most
`residual_tolerance` — the commutator vanishes exactly where the orbital
gradient does (§29.2), so the stop rule is a statement about stationarity
and not about a mixer's own history. They rotate INTEGER-occupied orbitals of one global
eigenproblem. The three cases that have no such orbitals — a smeared
state (`kT > 0`, the occupations are variables too), the `k`-point SCF
(complex Bloch orbitals on one shared Fermi level) and divide and conquer
(no global orbitals at all) — run the same four mixers on the
auxiliary-Hamiltonian engine of §29.9–§29.11, and the SCC-variable
(Broyden) mixer combines with any of them as the warm-up of §29.12. A Γ
cell runs through the molecular driver.

#### 29.8 Gates

(a) The Hessian action against a Richardson difference of `E(t)` along a
random rotation `κ = t d` (`d·Hd` = `E''(0)`, `g·d` = `E'(0)`), closed
shell and per spin. (b) Every new mixer converges to the energy of the
production mixer to `1e-9` Eh on a closed shell (water), an open shell
(the methyl radical) and a case the fixed-point map finds hard, with the
iteration count reported. (c) SOSCF's quadratic signature: in the last
Newton iterations the gradient norm obeys `|g_{k+1}| ≤ C |g_k|²` — the
measured ratios `|g_{k+1}|/|g_k|²` stay bounded while `|g|` falls by
orders of magnitude. (d) The typed refusals.

#### 29.9 The auxiliary Hamiltonian: the Mermin free energy at `kT > 0`

With fractional occupations the density is a function of an auxiliary
Hamiltonian `H` (one per spin channel): `(ε, U) = eig(H, S)`,
`f = Fermi(ε − μ)` with `μ` fixed by the channel's electron count,
`P = f_s U diag(f) Uᵀ` (`f_s = 2` restricted, `1` per spin). The Mermin
free energy is `A(H) = E(P(H)) − T S(f)` with
`S = −f_s Σ_p [f_p ln f_p + (1 − f_p) ln(1 − f_p)]`. Because
`∂S/∂f_p = f_s (ε_p − μ)/kT` and `Σ_p df_p = 0`,

```text
  −T dS = −f_s Σ_p (ε_p − μ) df_p = −Tr(H dP)        (the rotation part of dP is traceless against H)
  dA    = Tr(F dP) − Tr(H dP) = Tr(R dP),   R = F(P(H)) − H .
```

`dP = 𝒟[dH]` is the Löwner (Daleckii–Krein) derivative with the `μ`
shift, negative semidefinite (`(f_p − f_q)/(ε_p − ε_q) ≤ 0`), so the plain
SCF step `dH = R` gives `dA = Tr(R 𝒟[R]) ≤ 0`: it is a descent direction of
`A`, and the fixed point `H = F` is the minimum. The minimizers therefore
work on `H` with `A` as the merit:

- `gdm` — L-BFGS in the natural metric: the exact gradient is
  `∇_H A = 𝒟[R]` (`𝒟` is self-adjoint), and its preconditioning by
  `(−𝒟)⁻¹` is `−R`, the plain SCF step. That metric is not a convenience:
  `A` is flat along the gauge directions of `H` that do not move `P` (the
  `oo` and `vv` blocks in the limit `f → 0, 1`), so a descent on `∇_H A`
  alone would never close `R` there, while the stop rule is `rms(R)`. The
  secant pairs are the residual differences of accepted steps (a
  quasi-Newton method for the fixed point in that metric); the backtracking
  line search is on the exact merit `A`; with an empty history the step is
  the SCF step, and a quasi-Newton direction that stops being a descent
  direction for `A` is replaced by it;
- `soscf` — Newton–Krylov on `R(H) = 0`: GMRES on `J δ = −R` with the exact
  Jacobian action

  ```text
    J v = 𝒦[𝒟[v]] − v,
    𝒟[V] = f_s U [L ∘ Ṽ − dμ diag(L_pp)] Uᵀ,   Ṽ = Uᵀ V U,
    L_pq = (f_p − f_q)/(ε_p − ε_q),  L_pp = f′(ε_p),   dμ = Σ_p L_pp Ṽ_pp / Σ_p L_pp,
  ```

  `𝒦` the analytic kernel of §29.3 at `P(H)` and `𝒟` the Daleckii–Krein
  derivative from the point's own eigenpairs, `dμ` the derivative of the
  root of the count. `L` is evaluated in closed form,
  `L_pq = −(sinh d/d)/(4kT cosh(x_p/2) cosh(x_q/2))`, `x = (ε − μ)/kT`,
  `d = (x_p − x_q)/2`, in logarithms (and the series of `ln(sinh d/d)`
  below `d = 0.1`), which is exact to rounding at every separation where
  the plain quotient loses its digits; the derivative follows the filling
  rule the occupations came from (the level they were evaluated at, the
  molecular routine's `x ≥ 50` cut, the aufbau step at `kT = 0`). GMRES runs
  inside a max-norm trust region, backtracking on `A`.

The stop rule is the production one: the energy change and
`rms(F − H) ≤ density_tolerance` (the Fock-mixer residual, zero at the
fixed point). At `kT → 0` the formulation stays valid (only the
occupied–virtual pairs of `𝒟` survive) but the orbital-rotation drivers of
§29.1–§29.5 are the ones used there.

#### 29.10 The `k`-point SCF

The BvK supercell Hamiltonian is block-circulant, and its `k`-split
filling (`kscf::kpoint_density_step`: per-`k` Hermitian eigenproblems, one
shared Fermi level, the weighted count for a time-reversal-reduced set) is
a density map of the same kind: `A = E − TS` with
`−TS = f_s n_cells Σ_k w_k Σ_b s(f_kb)`, and the argument of §29.9 holds
block by block. The engine runs on the real supercell `H`, exactly the
object the `k`-point Fock mixer mixes, so the block-circulant structure is
preserved by construction (every step is a linear combination of
block-circulant matrices) and the result's bands are the `k`-split
eigenvalues of the final Fock.

The exact derivative of the map folds the direction like the Hamiltonian
(`V(k) = Σ_T V(T) e^{ik·T}` of its home-row blocks), applies the
Daleckii–Krein formula per `k` with the complex eigenvectors
(`Ṽ_k = U_kᴴ V(k) U_k`), takes one level shift for the grid —
`dμ = Σ_k w_k Σ_n L_nn Re Ṽ_k,nn / Σ_k w_k Σ_n L_nn`, the count being
global — and back-folds `dP(T) = Σ_k w_k Re[e^{−ik·T} dP(k)]` into the
block-circulant supercell matrix, exactly as the filling does.

An unrestricted mesh carries one such map per spin channel, with its own level
and its own level shift; the channels meet in the Focks only.

#### 29.11 Divide and conquer: residual minimization

The DC density `P_DC(H) = Σ_α w_α ⊙ P_α(H_α)` weights subsystem fillings
by partition weights, and `Tr(H dP_DC) ≠ Σ_p ε_p df_p`: there is no free
energy whose gradient is `R`. The same two mixers therefore minimize the
fixed-point residual `½|R|²` of the DC map — `gdm` as a quasi-Newton
(L-BFGS in the natural metric of §29.9, secant pairs from the residual)
with backtracking on `½|R|²`, `soscf` as Newton–Krylov with the exact
Jacobian `J v = 𝒦[𝒟_DC[v]] − v` — and converge to the DC fixed point the
DIIS drivers converge to. The DC derivative is the Löwner derivative of
every subsystem filling with one level shift fixed by the central-region
weighted count `Σ_α Tr((p^α ∘ S_α) dD_α) = 0`:

```text
  dP_DC = Σ_α p^α ∘ f_s U_α [L_α ∘ Ṽ_α − dμ diag(L_α,pp)] U_αᵀ,
  dμ    = Σ_α ⟨L_α ∘ M̃_α, Ṽ_α⟩ / Σ_α Σ_p M̃_α,pp L_α,pp,   M̃_α = U_αᵀ (p^α ∘ S_α) U_α
```

(the central norms `M̃_α,pp` move with `H` too, which is what the
off-diagonal `M̃` carries; this `𝒟_DC` is not self-adjoint, which is the
statement that no free energy exists).

At `kT = 0` the diagonal elements of `L` vanish. A common chemical
potential assigns the same occupation to every state in a degenerate
energy group, including copies of one eigenstate on identical full
buffers. The code sums their signed Mulliken weights before choosing
the first upward crossing of the requested count. If the frontier group
`B` is fractionally occupied, its common occupation obeys

```text
  f_B = (N − Σ_{lower} w_r) / Σ_{b∈B} w_b,      w_r = f_s M̃_r,rr,
  (Σ_{b∈B} M̃_b,bb) df_B = −Σ_α ⟨L_α ∘ M̃_α, Ṽ_α⟩ .
```

The density derivative adds `df_B` to every frontier diagonal before
reassembly. A perturbation that splits a fractionally occupied group has
no smooth zero-temperature response under this filling rule. A positive
electronic temperature supplies a differentiable occupation function.
The shared filling recovers the full-system projector when the buffers
cover the same complete basis and their pair weights sum to unity.
[Yang and Lee's density-matrix method](https://doi.org/10.1063/1.470549).

The result carries the DC outputs of
the final `H` (pooled spectra, energy-weighted density, Fermi level,
central-region-weighted entropy). An unrestricted DC run fills each spin
channel against its own count at occupancy 1, as the Fock-mixing driver
does.

#### 29.12 The SCC-variable (Broyden) warm-up

The SCC-variable mixer iterates the SCC variables (charges and
multipoles) rather than the Fock. Combined with a direct-minimization
mixer it is the WARM-UP: the Broyden driver runs to the switch level
(`energy_tolerance ≥ 1e-6`, `density_tolerance ≥ τ_s`), its density seeds
the minimizer (orbital rotations or the auxiliary engine, by the rules
above), and the minimizer's own DIIS warm-up is skipped.

#### 29.13 Gates of §29.9–§29.12

(e) Every mixer reaches the energy of the production mixer to `1e-9` Eh
on a smeared closed shell and a smeared open shell (`kT = 3e-3` Eh), on a
`k`-point cell and under DC, and with the SCC-variable warm-up. (f) The
free energy decreases monotonically along every accepted step of the
auxiliary engine on the variational maps (measured, not assumed). (g) The
exact Jacobian `J v` against Richardson differences of the production
map's `R(H + t v)` at a generic `H`, to `1e-7` relative: the smeared
closed and open shell, the full `[2,1,1]` and the time-reversal-reduced
`[3,1,1]` `k` grids, and DC. (h) The closed-form `L` against the plain
quotient where that is accurate, against `f′` at coincidence and at a
`1e-7` separation; the channel derivative (with `dμ`) against differences
of an exactly solved Fermi filling (bisection to the last bit) on a random
pencil. (a′) With the analytic kernel, gate (a) tightens to `1e-6`
relative on `d·Hd`, closed shell and open shell.

### 30. The periodic Raman tensor `∂α^cell/∂u` on the Bloch `k` stack — the displacement as the Hellmann–Feynman index of the Nunes–Vanderbilt functional, what a finite grid does to the interchange, and the local-field big-box limit (serves design §13 row "PBC Raman", periodic Raman; built on §1.1, §3, §4.1, §8, §12 and §23; written before the code)

Scope: 3D bulk, integer filling, the full BvK grid, tin-foil (the refusals of
The periodic electric-field response/the periodic open-shell response unchanged), zero applied field, no NN shifts, no implicit solvation;
closed shell and collinear open shell. Notation of §23: `C(k)` the canonical
MO coefficients at a grid `k` (`CᴴSC = 1`), `ε` their energies, `f` the
occupation (`2` closed shell, `1` per channel open shell), `w_k = 1/N_k`,
`s_F` the field sign of the periodic electric-field response, `U^{k_a}` the parallel-transport (PT) rotation
(`∂_{k_a}C = C U^{k_a}`, closed form across the gap, `−½Cᴴ∂_aS C` inside
each manifold), `Ω^a = s_F(CᴴX_aC + iU^{k_a}) + CᴴD^{AES}_aC` the Hermitian
field operator, `U^b` the solved virtual–occupied field leg (`U^b_oo = 0`),
`𝔉^b = Ω^b + CᴴK[P^b]C` the full first-order MO Fock, `∂_aU^b` the closed
form (23.9)–(23.10). `V_·o` denotes the occupied columns of an `n × n`
matrix `V`, `V_vo` its virtual–occupied block.

#### 30.1 The object

The Raman susceptibility of a crystal is the derivative of its electronic
susceptibility along a Γ phonon. Per primitive cell, with `u = u_{κγ}` the
uniform (`q = 0`) displacement of sublattice `κ` along `γ` (every image
moves),

```text
  ∂α^cell_ab/∂u_κγ = −E^{(F_a F_b u_κγ)},        ∂χ_ab/∂u_κγ = (1/V) ∂α^cell_ab/∂u_κγ,       (30.1)
```

with `α^cell = −∂²E_cell/∂F_a∂F_b` the periodic electric-field response polarizability of the cell
(bohr³), `V` the primitive volume; `∂α^cell/∂u` carries bohr². Its projection
on the Γ phonon eigenvectors of the periodic Hessian gives the mode
activities exactly as the molecular Raman tensor does on the molecular
modes (per primitive cell).

#### 30.2 The functional and the index assignment

The energy is the Nunes–Vanderbilt functional (23.1) with its explicit
geometry dependence written out,

```text
  E[{c}; F, τ] = E_g-xTB[P; τ] + F·B[{c}; τ],
  B_a = s_F f Σ_k w_k Σ_i c_i(k)ᴴ ( S(k;τ) i∂_{k_a} + X_a(k;τ) ) c_i(k) + Tr_cell( P D^{AES}_a(τ) ),        (30.2)
```

stationary under `C_o(k)ᴴ S(k;τ) C_o(k) = 1` at every `k`. `c_i(k)` are
Bloch coefficients; the Bloch AO basis moves with its atom, so `S(k)`,
`X(k)` and every operator of `E_g-xTB` depend on `τ`, while the Bloch phases
of a `q = 0` displacement (cell-translation phases `e^{ik·T}`) do not.

The pair `(F_a, F_b)` is the one whose responses are already solved on the
`k` stack — the three field legs of the periodic electric-field response and the six pair solves (23.12) of
Periodic β — so the displacement is the Hellmann–Feynman index (§1.1):

```text
  E^{(abu)} = L_abu + L_aux x^b + L_bux x^a + L_uxx x^a x^b + L_ux x^{(ab)} ,                     (30.3)
```

every `∂_u` acting on the explicit `τ` dependence at fixed `c`, `c^a`, `c^b`,
`c^{(ab)}` and multipliers. `L_abu = 0` (the functional is linear in `F`).
No displacement response is solved: the `3N_prim` coordinates enter only
through frozen contractions — `3 + 6 = 9` solves for any atom count, the
count of the molecular route (`response::raman`).

Gauge (corrected after review). Under an occupied rotation
`c → cW(k)` (`W(k)` unitary) the Berry term changes by

```text
  B_a[cW] − B_a[c] = s_F f Σ_k w_k Tr[ (cᴴSc) · i(∂_aW)Wᴴ ] ,
```

the cyclic form of `Tr[Wᴴ(cᴴSc) i∂_aW]`. On the constraint `cᴴSc = 1` it is
`s_F f Σ_k w_k Tr[iWᴴ∂_aW] = −s_F f Σ_k w_k ∂_a arg det W(k)`: a total `k`
derivative — an integer multiple of the polarization quantum in the
continuum, a nonzero grid sum on a finite grid, and zero identically when
`det W` is `k`-independent (`det W = 1` is sufficient; a constant phase is
fine). With the multiplier transformed so that
`WΛ'Wᴴ = Λ + s_F F_a f i(∂_aW)Wᴴ`, i.e. `Λ' = WᴴΛW + s_F F_a f iWᴴ∂_aW`, the
Lagrangian `L = E + F·B − Σ_k w_k Tr[Λ(cᴴSc − 1)]` changes by exactly
`F_a s_F f Σ_k w_k Tr[iWᴴ∂_aW]` — linear in `F`, independent of `c` and `τ` —
which no mixed derivative `(F_a F_b u)` sees. So `E^{(abu)}` is invariant,
while `L` itself is invariant when `det W` is `k`-independent.

What that invariance needs from the assembly is one connection everywhere.
Changing the anti-Hermitian `oo` part of `U^{k_a}` by `A` moves `T^{(u)}_{a;b}`
(through its `i𝔰^{(u)}U^{k_a}` piece) by `+2 s_F f Re Σ_k w_k Tr[U^{bᴴ} 𝔰^{(u)}_{vo} iA]`
and `−Tr(𝔰^{(u)}𝒲^{(ab)})` (through `ε^a_o = 𝔉^a_oo ∋ i s_F U^{k_a}_oo`) by
exactly the negative; and the closed forms (23.9)–(23.10) of `∂_aU^b` and the
right-hand side of the pair solves (23.12) read the same `U^{k_a}`. All three
places — the operator `Ω` and `𝔉^a` (hence `ε^a_o`), `∂_aU^b`, and the pair
right-hand side — take it from `KDerivative::response_rotation` on the same
per-`k` objects, and the engine asserts, bit for bit, that the rotation its
contexts carry is the one the field operators were built with.

#### 30.3 The field-operator term `L_aux x^b`

`L_aux x^b` is the explicit `τ` derivative of the first variation of `B_a`
along the field leg `c^b = C U^b_{·o}`:

```text
  T^{(u)}_{a;b} := ∂_u δB_a[c^b]
    = s_F f Σ_k w_k Σ_i [ c^b_iᴴ (S^{(u)} i∂_a + X^{(u)}_a) c_i + c_iᴴ (S^{(u)} i∂_a + X^{(u)}_a) c^b_i ]
      + Tr_cell( P^b ∂_u D^{AES}_a ) .                                                              (30.4)
```

`S^{(u)}(k)` and `X^{(u)}(k)` are the Bloch folds of the real-space families
`∂S(T)/∂u` and of the displacement derivative of the ket-cell position
operator of §8 (`X_a(T)_μν = ½(τ_μ + τ_ν − T)_a S(T)_μν`, the Born-charge
object of `dfpt::field`):

```text
  X^{(u)}_a(T)_μν = ½ (τ_μ + τ_ν − T)_a ∂S(T)_μν/∂u_κγ + ½ δ_aγ (δ_{μ∈κ} + δ_{ν∈κ}) S(T)_μν ,        (30.5)
```

`δ_{μ∈κ}` meaning "AO `μ` sits on an image of primitive atom `κ`" (every
image moves at `q = 0`). The identity `X − Xᴴ = i∂_kS` of §8 holds at every
`τ`, so its `u` derivative `X^{(u)} − X^{(u)ᴴ} = i∂_kS^{(u)}` holds too.

In the MO basis of each `k`, with `∂_a c_i = (C U^{k_a})_{·i}`,
`∂_a c^b = C(U^{k_a}U^b + ∂_aU^b)_{·o}`, `x^{(u)}_a := CᴴX^{(u)}_aC` and
`𝔰^{(u)} := CᴴS^{(u)}C`, and with the `n × n` matrix

```text
  M^{(u)}_a := x^{(u)}_a + i 𝔰^{(u)} U^{k_a} ,
```

the two orbital terms of (30.4) are `Tr_o[U^{bᴴ} M^{(u)}_{a,vo}] + Tr_o[M^{(u)}_{a,ov} U^b] +
i Tr_o[𝔰^{(u)}_{ov} ∂_aU^b]`. `M` is not Hermitian: with
`∂_a𝔰^{(u)} := U^{k_aᴴ}𝔰^{(u)} + 𝔰^{(u)}U^{k_a} + Cᴴ∂_aS^{(u)}C` (the
derivative of the MO matrix `𝔰^{(u)}(k)` along the PT frame) and the identity
above,

```text
  M^{(u)}_a − M^{(u)ᴴ}_a = i ∂_a𝔰^{(u)} .
```

Hence `Tr_o[M_ov U^b] = conj Tr_o[U^{bᴴ}M_vo] + i Tr_o[(∂_a𝔰^{(u)})_{ov} U^b]`, and
(the entrywise product rule in the PT frame; `Tr[𝔰^{(u)}_{ov}U^b] = Tr[S^{(u)} C_vU^bC_oᴴ]`
is frame invariant)

```text
  T^{(u)}_{a;b} = 2 s_F f Re Σ_k w_k Tr_o[ U^{bᴴ} ( x^{(u)}_a + i 𝔰^{(u)} U^{k_a} )_vo ]
                  + Tr_cell( P^b ∂_u D^{AES}_a )                                                  (30.6)
                  + i s_F f Σ_k w_k ∂_a Tr_o[ 𝔰^{(u)}_{ov} U^b ] .                                (30.6*)
```

The last line is `i` times the grid sum of the total `k` derivative of a
smooth BZ-periodic function: zero in the continuum, not on a finite grid.
The production term is (30.6) without (30.6*): §30.6 shows that (30.6) is
exactly what the grid derivative of `α^cell` contains, so the dropped line is
a pure quadrature artefact. It is reported (`metric_grid_residue`, both real
and imaginary parts) as a companion measure of the grid residue.

`Tr_cell(P^b ∂_uD^{AES}_a)`: the AES field channel of the periodic electric-field response is the AES Fock map
at the uniform atomic dipole potential `V_A = −e_a`
(`field_coupling_fock_shared`), so `∂_uD^{AES}_a` is the periodic map
derivative at fixed potential,
`Σ_{images c of κ} integrals::aes_fock_from_potential_geometry_derivative_periodic(V = −e_a, 3(c n_p + κ) + γ)`,
contracted with the leg's supercell density image and divided by `N_cells`.
Unit gate: at the ground density it must reproduce the Born charges' AES
term. The sign convention, restated from `dfpt::field::aes_field_frozen_derivative`:
the field channel is `D^{AES}_a = ∂/∂P[−Σ_A μ^{AES}_{A,a}(P)]` (the map at
`V_A = −e_a`), the AES atomic dipoles are linear and homogeneous in `P`, so
`Tr(P D^{AES}_a) = −Σ_A μ^{AES}_{A,a}(P)` (gated in `dfpt::field`), and the
stored Born term is `aes_frozen[κγ][a] = (1/N_cells) Σ_c Σ_A ∂μ^{AES}_{A,a}/∂R_{(c,κ),γ}|_P
= −Tr(P ∂_uD^{AES}_a)/N_cells`. The gate is therefore
`Tr(P ∂_uD^{AES}_a)/N_cells + aes_frozen[κγ][a] = 0`, with the two sides built
by different code (the map derivative here, the frozen multipole-derivative
buffer there).

**Big-box limit.** `U^{k} → 0` and `∂_aU^b → 0`, so (30.6) collapses to
`Tr(P^b [s_F X^{(u)}_a + ∂_uD^{AES}_a])` — the molecular
`F^{(F_aR)}_frozen = ∂h^{F_a}/∂R` of `response::raman` (the `charge.efield`
map `sign·½(v_μ + v_ν)S_μν` with `v_A = −R_{A,a}` and `s_F = −sign` is
exactly `s_F X_a`, and its geometry derivative is `s_F X^{(u)}_a`).

#### 30.4 The `g-xTB` terms `L_uxx x^a x^b + L_ux x^{(ab)}`

At `F = 0` the field term has no second variation in the `g-xTB` part, so
these are the molecular terms of §1.1 on the `k` stack:

```text
  Tr_cell( P^a F^{(u)}_P[P^b] ) + Σ_k w_k [ Tr( 𝔣^{(u)}(k) 𝒫^{(ab)}(k) ) − Tr( 𝔰^{(u)}(k) 𝒲^{(ab)}(k) ) ],   (30.7)
```

`𝔣^{(u)} := CᴴF^{(u)}C` with `F^{(u)}(k)` the `q = 0` fold of the production
`F_R` columns of every image of `κ` (`perturbation_supercell::phased_perturbation`,
analytic since the periodic AES F_R ledger item closed), and the full second-order density and
energy-weighted density in the MO basis (`V^a := U^a_{·o}`,
`V^{(ab)} := U^{(ab)}_{·o}`, `E := 1_{·o}` the occupied embedding):

```text
  𝒫^{(ab)} = V^{(ab)}fEᴴ + EfV^{(ab)ᴴ} + V^a f V^{bᴴ} + V^b f V^{aᴴ},
  𝒲^{(ab)} = V^{(ab)}fε_oEᴴ + Efε_oV^{(ab)ᴴ} + V^a fε_o V^{bᴴ} + V^b fε_o V^{aᴴ}
            + V^a f ε^b_o Eᴴ + E f ε^b_o V^{aᴴ} + V^b f ε^a_o Eᴴ + E f ε^a_o V^{bᴴ} + E f ε^{(ab)}_o Eᴴ ,    (30.8)
```

the mixed `λ_aλ_b` coefficient of `W(λ) = V(λ) f ε_o(λ) V(λ)ᴴ`,
`V(λ) = (1 + U(λ))_{·o}`. `U^{(ab)}` is the solved `vo` block of (23.12)
plus the closed-form `oo` block (23.11), `ε^a_o = 𝔉^a_oo` (a field moves no
metric). The second-order multiplier is read off the `oo` rows of the
second-order stationarity of (30.2) — the §3.3 equation with the covariant
action on the legs:

```text
  ε^{(ab)}_o = 𝔉^{(ab)}_oo + [ 𝔉^a_ov U^b + 𝔉^b_ov U^a ] + ε_o U^{(ab)}_oo − U^{(ab)}_oo ε_o ,           (30.9)
```

`𝔉^{(ab)} = Cᴴ(g[P^a,P^b] + K[P^{(ab)}])C` the full second-order Fock, with
`P^{(ab)}` including the solved `vo` block (one kernel application per pair
beyond (23.12)). The covariant pieces `i s_F ∂_aU^b` of the stationarity are
`vo`-only in the PT frame and do not reach the `oo` rows. With the
first-order equation `ε_vU^b − U^bε_o + 𝔉^b_vo = 0` the anti-Hermitian part
of `[𝔉^a_ovU^b + 𝔉^b_ovU^a]` is `−[ε_o, U^{(ab)}_oo]` (the `ε_v` terms cancel
between the two orderings), which cancels the last two terms, so (30.9) is
Hermitian to the CG tolerance — measured and reported. The anti-Hermitian
gauge part of `U^{(ab)}_oo` drops out of `𝒫` (`f` is a multiple of the
identity on `o`) and of `𝒲` (it enters as `f(Aε − εA) + f[ε, A] = 0`).

`Tr_cell(P^a F^{(u)}_P[P^b])` is the kernel-geometry contraction on the BvK
supercell images of the two leg densities along the pattern direction `u`
(every image of `κ` along `γ`), divided by `N_cells`: the frozen-kernel Jet
(`FrozenKernelJet::fock_p_directions`, periodic since the periodic frozen-kernel Jet / the periodic open-shell response), read at
its `[1,0]` and `[0,1]` slots (two displacement patterns per evaluation,
§30.9). `Tr(P^a F^{(u)}_P[P^b])` is the bilinear form of
`∂_u ∂²E/∂P∂P` and is exactly symmetric in `a ↔ b` whenever `F_P` is the true
second derivative, so its measured asymmetry gauges the Jet implementation
(its channel expansions, its truncation) and not physics; the gate expects it
at round-off. All nine `(a, b)` orders are built independently and the
asymmetry — this term's alone, every other term being symmetric by
construction — is reported, never symmetrized away.

#### 30.5 The assembled tensor

```text
  ∂α^cell_ab/∂u_κγ = −[ T^{(u)}_{a;b} + T^{(u)}_{b;a} + (30.7) ] ,     T from (30.6).                (30.10)
```

#### 30.6 Is (30.10) the exact derivative of the discrete `α^cell`? No — and the exact difference

**The discrete object.** On a BvK grid the production polarizability is

```text
  α^cell_ab(τ) = −2 ⟨Ω^a, U^b⟩_g ,  ⟨X,Y⟩_g = f Re Σ_k w_k Tr_o[X_voᴴ Y_vo],  L U^b = −Ω^b_vo ,       (30.11)
```

`L = D + K̃` the supercell orbital Hessian (exact on the grid), and `Ω(k)`
built at each grid `k` from the analytic `k` derivatives of the
MINIMUM-IMAGE interpolant `F(k) = Σ_{T∈min} e^{ik·T}F_alias(T)`
(`BlochImages`). It is a smooth function of `τ` except where a displacement
changes a minimum-image winner of an INTER-atomic AO pair (the tie rule of
`BlochImages`) or moves an image pair across one of the hard periodic
cutoffs (the AES short-range and moment-image sums, the band `S`/`H0`
sum). There it jumps, and its finite difference reads `jump/h`. Every FD
gate of (30.10) therefore takes its steps in a window free of both
(`periodic::neighbors::hard_cutoff_crossing_margin` and the tie margin of
the minimum-image search).

**What (30.10) reads of §23, restated.** The field legs solve
`(ε_v − ε_o)U^b + [CᴴK[δP(U^b)]C]_vo = −Ω^b_vo`, i.e. `ε_vU^b − U^bε_o + 𝔉^b_vo = 0`
with `𝔉^b = Ω^b + CᴴK[P^b]C` at each grid `k`. Between grid points `U^b(k)` is
Defined (§23.4) as the non-self-consistent solution of the same equation
with the real-space first-order Fock family `M^b(T) = s_FX^b(T) +
D^{AES}_b(T) + K^b(T)` frozen on the minimum-image translations; (23.9)–(23.10)
are the exact `k` derivative of that interpolant at a grid point,
`∂_aU^b = −[(∂ℱ)_vvU^b − U^b(∂ℱ)_oo + (∂𝔉^b)_vo] ⊘ (ε_v − ε_o)` with
`∂ℱ = U^{k_aᴴ}ε + εU^{k_a} + Cᴴ∂_aF C` and `(∂𝔉^b)_vo` the same fold of `M^b`
plus `i s_F ∂_aU^{k_b}`. The pair solves (23.12) are
`(ε_m − ε_i)U^{(ab)}_mi + [CᴴK[δP(U^{(ab)})]C]_mi = −R^{(ab)}_mi` with
`R^{(ab)} = [𝔉^{(ab)}_known]_vo + Σ_{(a|b)} { 𝔉^a_vv U^b + i s_F ∂_aU^b − U^b 𝔉^a_oo }`,
so the covariant derivative of the field leg sits in their right-hand side.
The β interchange residue (23.15),
`s_F f Im Σ_k w_k (∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a])`, vanishes on the
Fully diagonal components `a = b = c`, where both traces are `Tr[U^{aᴴ}U^a]`,
which is real (its derivative is real, `Im` of a real sum is zero); on a
component `(a, b, b)` with `a ≠ b` the trace `Tr[U^{bᴴ}U^a]` is complex and the
residue is generally nonzero — the property the comparison below turns on.

**Its exact derivative.** (30.11) is differentiated in `τ` at fixed grid.
Take any smooth local family `C(k, τ)` with `∂_kC = C U^k` and
`∂_uC = C U^{(u)}`; nothing is assumed about the `oo`/`vv` blocks of either,
because every quantity below is a `vo` block (frame covariant) or a frame
invariant built from `vo` blocks. `∂_u∂_kC = ∂_k∂_uC` and the normalization
`U^{(u)} + U^{(u)ᴴ} = −𝔰^{(u)}` give
`∂_u U^{k}_vo = [U^kU^{(u)} − U^{(u)}U^k + ∂_kU^{(u)}]_vo`, and with it

```text
  ∂_uΩ^a_vo = [ U^{(u)ᴴ}Ω^a + Ω^aU^{(u)} ]_vo + s_F [ M^{(u)}_a ]_vo + s_F i [ ∂_aU^{(u)} ]_vo
              + [ Cᴴ ∂_uD^{AES}_a C ]_vo .                                                          (30.12)
```

`∂_aU^{(u)}` is the `k` derivative of the displacement response along the
interpolant — at off-grid `k` the non-self-consistent solution with the
real-space first-order Fock `F^{(u)}(T) + K[P^{(u)}](T)` and `S^{(u)}(T)`
frozen, which is how `U^{k}` of the displaced state changes at a grid point.
Everything else in `∂_uα^cell` — the frame rotation `U^{(u)}`, the orbital
energies, the kernel's density and geometry derivatives — is pointwise in
`k` or a supercell (grid-exact) identity, and `M^{(u)}_a` is exactly the
matrix of (30.6) (with the `𝔰^{(u)}U^{k_a}` order), so (30.6) is contained
in the exact grid derivative and (30.6*) is not. The exact derivative is the
symmetric `2n+1` form with the three legs `(U^a, U^b, U^{(u)})` in which the
only `k` derivative is `∂_aU^{(u)}`. Signs, each in its own convention:
in `∂_uα^cell_ab` (from `α = −2⟨Ω^a, U^b⟩_g`) that piece is
`−2⟨s_F i∂_aU^{(u)}, U^b⟩_g − 2⟨s_F i∂_bU^{(u)}, U^a⟩_g`; in
`E^{(abu)} = −∂_uα^cell_ab` it is `+2⟨s_F i∂_aU^{(u)}, U^b⟩_g + (a↔b)`.

**The interchange on the grid** (in the `E^{(abu)}` convention). (30.10)
never forms `U^{(u)}`: its `k` derivative sits on the field leg, in the pair
right-hand side `i s_F(∂_aU^b + ∂_bU^a)` of (23.12), and the Hellmann–Feynman
contraction reaches `U^{(u)}` only through
`⟨U^{(ab)}, L U^{(u)}⟩ = ⟨L U^{(ab)}, U^{(u)}⟩` — exact on the grid — so the
same piece arrives on the (30.10) side as `+2⟨U^{(u)}, s_F i∂_aU^b⟩_g + (a↔b)`.
Every other step of the interchange is pointwise algebra. The one that is
not is the summation by parts

```text
  2⟨s_F i∂_aU^{(u)}, U^b⟩_g − 2⟨U^{(u)}, s_F i∂_aU^b⟩_g = 2 s_F f Im Σ_k w_k ∂_a Tr_o[U^{(u)ᴴ}_{vo} U^b] ,
```

so `E^{(abu)}|_{exact} = E^{(abu)}|_{(30.10)} + Δ^{(u)}_{ab}` and, back in the
`α` convention, on any grid

```text
  ∂α^cell_ab/∂u |_{exact, this grid} = (30.10) − Δ^{(u)}_{ab},
  Δ^{(u)}_{ab} = 2 s_F f Im Σ_k w_k [ ∂_a G^{(u)b}(k) + ∂_b G^{(u)a}(k) ],   G^{(u)b} := Tr_o[U^{(u)ᴴ}_{vo} U^b_{vo}] .   (30.13)
```

`G` is frame invariant (`= Tr[Q^{(u)ᴴ} S Q^b S]`, `Q := C_vUC_oᴴ`), smooth
and BZ-periodic, so by aliasing
`Σ_k w_k ∂_aG(k) = Σ_{L ≠ 0} i L_a Ĝ(L)` over the BvK supercell vectors `L`:
Δ vanishes in the dense-`k` limit, exponentially fast in the supercell size
for a gapped crystal, and generically not on a finite grid (a component that
point-group symmetry makes identically zero, `∂α_ab/∂u_κγ ≡ 0`, has `Δ ≡ 0`
too). Unlike (23.15), which vanishes for `a = b = c`, Δ is not zero even on
the diagonal components `a = b`: `U^{(u)}` and `U^a` are different legs, so
`G^{(u)a}` is complex; time reversal gives `G(−k) = conj G(k)`, `Im G` is
odd, its derivative even, and its grid sum generic — at Γ only,
`∂_a Im G(Γ) ≠ 0` in general.

A warning about a third discretization. The statement above is about the
Direct `τ` derivative of (30.11). A Lagrangian `2n+1` form with `u` as a
Solved index — `L_axx x^b x^u = δ²B_a[c^b, c^u]` evaluated on the grid —
carries both `c^{uᴴ}S i∂_a c^b` and `c^{bᴴ}S i∂_a c^u`, i.e. both `i∂_aU^b`
and `i∂_aU^{(u)}`: a third discretization, different from (30.12) and from
(30.10), whose difference from either is a residue other than Δ. The gate
below uses the direct displacement difference of `α^cell` (the (30.12)
side); a future "u-solved analytic" reference built from the Lagrangian
`2n+1` form must not be compared against (30.10) − Δ.

**Conclusion (the [R12] question).** (30.10) is not the exact derivative of
the discrete functional; it is the trapezoidal discretization of the
continuum identity, and it differs from the exact grid derivative by
exactly (30.13), a grid sum of total `k` derivatives. (30.6*) is a separate
object: the surplus of evaluating the continuum first variation (30.4) on
the grid, which never appears in the exact derivative and is reported only
as a production-computable measure of the same kind of quadrature error.
Two consistent discretizations of the same dense-`k` limit exist: (30.10)
(9 solves) and the exact grid derivative (30.10) − Δ (`3N_prim` displacement
solves more). Production is (30.10). The discretization gate is therefore:

1. `Δ` is built from the displacement responses (test side: the Born-charge
   displacement solves, the interpolant `U^{(u)}(k)` above, and `∂_aG` by a
   Richardson-arbitrated central difference in `k` of the frame-invariant
   `G` — the §23.6 gate-1 device);
2. the displacement difference of the analytic `α^cell` on the same grid
   (steps inside the tie- and crossing-free window, Richardson ratio in
   [3.5, 4.5]) equals `(30.10) − Δ` to Richardson accuracy — the sharp
   statement — while `|FD − (30.10)|` is `|Δ|` and is asserted
   non-vacuous;
3. `Δ` shrinks under refinement `[2,2,2] → [3,3,3] (→ [4,4,4])`, and the FD
   agreement of (30.10) is bounded by exactly that number; the separate
   production diagnostic (30.6*) is reported on the same ladder.

#### 30.7 The collinear open shell

The three changes of §4.1 / §23.9, and nothing else: per-spin legs
(`f = 1`), per-spin pair solves of (23.12) on the unrestricted `k` stack
with the coupled UCPHF kernel and the per-spin `g_σ` (4.11)–(4.12) in the
known second-order Fock; every trace of (30.6)–(30.9) summed over `σ`
(`𝔣^{(u),σ}` from the per-spin `F_R^σ` columns); the kernel-geometry
contraction `Σ_σ Tr(P^{a,σ} F^{(u)}_P[P^{b,α}, P^{b,β}]^σ)` from the
open-shell frozen-kernel Jet. `T^{(u)}` reads the per-spin `U^{k,σ}` and
`U^{b,σ}`; the AES field channel couples to the total leg density; (30.13)
sums `G^σ` over the channels with `f = 1`.

#### 30.8 The big-box limit: the Lorentz local field in tensor form

A molecule in a box of volume `V`, periodically repeated, is a Bravais
lattice of identical molecules. Under tin-foil (§12) the macroscopic field
is the applied field `E`, and the field at one molecule from all the other
point dipoles is `𝒯p`, `𝒯 := ∇∇(φ_lat − 1/r)|_{r=0}` with `φ_lat` the
tin-foil (`G = 0` omitted) lattice potential of unit charges. `φ_lat`
obeys `∇²φ_lat = −4π(Σ_T δ_T − 1/V)` (the omitted `G = 0` term is a uniform
neutralizing background), and `∇²(1/r) = −4πδ` removes the site itself, so
`Tr 𝒯 = 4π/V`; on a cubic lattice `𝒯 = (4π/3V) 1 =: L 1`. With the
molecular response `p = μ(E_loc)`, `E_loc = E + 𝒯p`,

```text
  α^cell = (1 − α(E₀)𝒯)⁻¹ α(E₀),         ∂_u α^cell = (1 − α𝒯)⁻¹ (∂_u α) (1 − 𝒯α)⁻¹ + L(∂_uβ·μ₀ + β·∂_uμ₀) + O(V⁻²),   (30.14)
```

with `E₀ = 𝒯p₀` the zero-field local field of the permanent dipoles and
`α(E₀)_ab = α_ab + Σ_c β_abc E₀_c + …` (`β_abc = −∂³E/∂F_a∂F_b∂F_c`, so
`∂α_ab/∂F_c = β_abc`), `p₀ = μ₀ + O(L)`, `μ₀ = −∂E/∂F` the permanent dipole
of the model's own field coupling. The first form of (30.14) differentiates
`(1 − α𝒯)⁻¹α` at fixed `𝒯` (a `q = 0` displacement moves every molecule and
leaves the lattice alone); for a cubic box it is `(1 − Lα)⁻¹ ∂α (1 − αL)⁻¹`
in either order, the Clausius–Mossotti relation `(ε − 1)/(ε + 2) = 4πα/3V`
written for the cell. The `O(1/V)` remainder is the local field of the
permanent dipoles acting through β: `∂_u[β·E₀] = L(∂_uβ·μ₀ + β·∂_uμ₀) +
O(L²)`. The rank-3 lattice sums (a quadrupole's field, a dipole's field
gradient) vanish by the inversion symmetry of the Bravais lattice, so what
remains after both corrections is `O(V^{-5/3})` (rank-4 sums: quadrupole
field gradients) and `O(V⁻²)`, plus the exponentially small overlap of the
images.

Consequence for the extrapolation. After the tensor Lorentz correction alone
the residual is `L(∂β·μ₀ + β·∂μ₀) + O(V^{-5/3}) + O(V⁻²)`; a linear
`a + b/V` fit is not exact because of the `V^{-5/3}` term, and matching at
`1e-3` relative with three boxes needs boxes large enough that
`V^{-5/3}` is below it. The sharp gate therefore subtracts the β term
Analytically with molecular ingredients the crate has on both references —
β (`response::hyperpolarizability`), `∂β/∂R` (`response::hyper_raman`,
closed and open shell), `μ₀` and `∂μ₀/∂R` (the APT) — leaving `O(V^{-5/3})`,
and asserts that residual (its decay between boxes is reported against
`(V₁/V₂)^{5/3}`); the `1/V` extrapolation of the tensor-Lorentz-corrected
estimate is kept as the secondary arm.

The gate: water (closed shell) and NH₂ (open shell) in three cubic boxes;
the cell tensor against `(1 − Lα_mol)⁻¹ ∂α_mol (1 − α_molL)⁻¹ +
L(∂β·μ₀ + β·∂μ₀)` in tensor form (both molecules are anisotropic, so a
scalar correction would be wrong), `∂α_mol` the molecular analytic Raman
tensor (`response::raman`, HF form closed shell, symmetric form open shell),
at `1e-3` relative at the largest box. The uncorrected and the
Lorentz-only deviations are reported beside it so the size of what each
term removes is on record.

#### 30.9 Provenance, cost, refusals

The Cartesian tensor is `Analytic`: every ingredient — the `F_R` columns,
`∂S/∂R`, the AES map derivative, the frozen-kernel Jet — is closed form
since the periodic AES F_R ledger item closed (under `DIAG_PERIODIC_AES_FR_FD` the retired rows
return and the tensor says `FiniteDifference`). Mode-projected activities go
through the periodic Hessian, whose frozen part sums the periodic finite-difference rows
`FdRow` blocks, so they carry `FiniteDifference` and the line naming the periodic finite-difference rows
(plan [R9]). Cost: 9 solves on the `k` stack; 6 more kernel applications
(the solved part of `P^{(ab)}` in (30.9)); the `3N_prim × 3` matrices
`F^{(u)}_P[P^b]` from `⌈3N_prim/2⌉ × 3` frozen-kernel Jet evaluations on the
supercell — each evaluation seeds two displacement patterns (the engine's
two geometry directions, read at its `[1,0]` and `[0,1]` slots) and one leg
density `P^b`, which is where the `/2` comes from — then contracted with the
three `P^a` for all nine `(a, b)` orders (`3N_prim × 9` traces); the
`3N_super` `F_R` columns (the Born-charge set); `3 × 3N_super` periodic AES
map derivatives (one per supercell coordinate and field axis, summed over
the images of each `κ`). No displacement solve.

#### 30.10 Gates

1. **Discretization** (§30.6): distorted NaCl `[2,2,2]` and `[3,3,3]`,
   FD of the grid `α^cell` = `(30.10) − Δ` to Richardson accuracy, `Δ`
   non-vacuous and shrinking with the grid; the LiH chain for the decay
   along one direction.
2. **Big-box limit** (§30.8): water, NH₂.
3. **Acoustic sum rule** `Σ_κ ∂α^cell/∂u_κγ = 0`. Exact on any grid, not a
   dense-`k` statement: a rigid translation leaves `F(T)`, `S(T)`, the
   minimum-image map and the AES channel unchanged and shifts `X` by
   `tS`, so `Σ_κ F^{(u)} = Σ_κ S^{(u)} = Σ_κ ∂D^{AES} = 0`,
   `Σ_κ x^{(u)}_a = δ_aγ 1` (no `vo` block) and every term of (30.10) sums
   to zero to the precision of the `F_R` sum rule.
4. **Representative independence**: a lattice-vector shift of one atom's
   AOs leaves the tensor unchanged (it moves `X`, `X^{(u)}`, `U^k`, every
   image family and `∂_kU`).
5. **Closed-shell limit** of the open-shell engine: a `force_unrestricted`
   singlet against the closed-shell tensor.
6. **Non-vacuity** of the crystal-only pieces on a dispersive cell: the
   `i𝔰^{(u)}U^{k_a}` part of (30.6) and the tensor with every covariant
   piece dropped (both in (30.6) and in the pair right-hand sides),
   reported separately and large against the gate residuals.
7. **Unit identities**: the AES term at the ground density against the
   Born-charge AES term; `ε^{(ab)}_o` Hermitian; the `(a, b)` asymmetry of
   the kernel-geometry term.
8. **The public open-shell entry on a periodic state** (the audit-F1 gate,
   formerly a refusal): the NH₂ doublet in a compact cell through
   `analytic_raman_tensor_unrestricted` returns the Γ-torus tensor, equal
   to the FD of the Γ-grid `α^cell` corrected by (30.13).

### 31. Mixed-reference spin-flip TDA on a ROKS triplet (MRSF-g-xTB) — the ROKS reference, the spin-flip kernel read as a four-index object, the union configuration space of the two references and its pairing block, the analytic gradient and Hessian (serves the MRSF rows `roks-reference`, `mrsf`, `mrsf-gradient`, `mrsf-hessian`; written before the code, reviewed)

Status: 31.1–31.7 derived; every formula marked **[toy]**
was checked against a brute-force determinant CI (exact fermion algebra, C = {0,1},
O = {2,3}, V = {4,5}) whose two-body operator has only the symmetries the g-xTB
spin-flip kernel has (pair swap and simultaneous in-pair reversal; the in-pair swap
of real ERIs is deliberately broken, so the index orientation of every formula is
fixed). Sections 31.8–31.12 are the design of the gradient, the Hessian and the
tooling; the decisions of 31.D are the maintainers'.

Scope: a ROKS triplet reference with exactly two open shells; TDA; energy,
analytic gradient, analytic Hessian of every MRSF state, for molecules (also in an
electric field and in ALPB or CPCM-X) and Γ-point cells. Refused by name: k meshes,
NN shifts, DC, RPA, `kT > 0`, `n_O ≠ 2`, quintets. The ROKS reference has a wider
scope (31.2a, 31.2b, 31.10a).

---

#### 31.1 Notation

Real orbitals `C = [C_C | C_O | C_V]`, `CᵀSC = 1`, one spatial set for both spins.
`C` = doubly occupied (`i, j`), `O = {x, y}` = singly occupied α (`p, r, c, d` when
open), `V` (`a, b`). `o' = C∪O` (α-occupied in `T+`), `v' = O∪V` (β-empty in `T+`).
`⟨A, B⟩ = Σ_ij A_ij B_ij`. `ε_{xy} = −ε_{yx} = 1`, `ε_{xx} = ε_{yy} = 0` on `O`.

#### 31.2 The ROKS reference

`P^α = C_C C_Cᵀ + C_O C_Oᵀ`, `P^β = C_C C_Cᵀ`; `E[P^α, P^β]` the production UHF
functional (every `EnergyBreakdown` term SCF-variational in `(P^α, P^β)` or
density-independent — audited term by term); `F^σ = ∂E/∂P^σ`, `F̃^σ = CᵀF^σC`.

- Rotations `C → C exp(κ)`, non-redundant blocks `(C,O)`, `(C,V)`, `(O,V)`:
  `∂E/∂κ_CO = −2F̃^β_CO`, `∂E/∂κ_CV = −2(F̃^α + F̃^β)_CV`, `∂E/∂κ_OV = −2F̃^α_OV`.
- Stationarity removes exactly `F̃^β_CO`, `F̃^α_OV`, `(F̃^α + F̃^β)_CV`; the blocks
  `F̃^α_CO`, `F̃^β_OV`, `(F̃^α − F̃^β)_CV` survive and are kept everywhere.
- Multipliers `ε = Σ_σ F̃^σ n^σ` (symmetric exactly at stationarity), `W = CεCᵀ`
  for the gradient; Guest–Saunders only as the SCF accelerator.
- The one-electron matrix of `E` is `h_core = H0 + H_aniso` (the H0 anisotropy is on
  by default and is not part of the generated state's `h0`). The model check of the
  implementation (the ROKS model must return the UHF energy at the UHF densities)
  caught exactly this: with `h0` alone the model missed `tr(P H_aniso)` by 3e-4 to
  6e-3 Eh on O2 and twisted ethylene.
- **Gradient.** With `C(R) = C(1 − ½S̃^{(R)}) e^{K(R)}`, `S̃^{(R)} = CᵀS^{(R)}C`,
  stationarity removes `dK/dR` and the orthonormalization leaves
  `−½ Σ_σ tr(F̃^σ(S̃^{(R)} n^σ + n^σ S̃^{(R)})) = −tr(W S^{(R)})`,
  `W = C·½(ε + εᵀ)·Cᵀ`. The half-sum is the exact form of this trace, not a
  repair (the asymmetry of `ε` is the reported stationarity measure). At `kT > 0` the
  occupation derivative vanishes by the Fermi condition at fixed `N_σ`, so the same
  `W` holds with the fractional `f`. Everything else is production's gradient
  assembly at the ROKS spin densities, the derivative of the functional the reference
  minimizes; the bookkeeping `E_tot(ROKS) − E_tot(UHF) = E_el(ROKS) − E_el(UHF)` is
  gated with the Richardson gradient.
- Exact Hessian action: `d²E[κ,κ'] = Σ_σ tr(F̃^σ ½([κ,[κ',n^σ]] + [κ',[κ,n^σ]]))
  + Σ_{σσ'} tr(δP^σ[κ] 𝒦^{σσ'} δP^{σ'}[κ'])`, `𝒦` the UCPHF kernel.
- **The canonicalization (added, after a user note on ROHF practice).** The
  effective Fock that the Guest–Saunders iterations diagonalize has its off-diagonal
  blocks fixed by the three stationarity blocks and its diagonal blocks free (here
  `½(F̃^α + F̃^β)` in every block; Roothaan's and the other textbook choices differ only
  there). The energy, the densities, `W` and every derivative are independent of that
  choice; the orbital energies are not. Hence (a) no surface reports ROKS orbital
  energies or gaps (`--orbitals` shows the UHF's), and a future one must name the
  canonicalization; (b) `W` is built from the multipliers `ε`, never from orbital
  energies; (c) the gate "Guest–Saunders alone = SOSCF" compares the energy and the
  densities — SOSCF uses no effective Fock at all, so the agreement is the invariance
  of the stationary point under the canonicalization. The occupation of the
  Guest–Saunders iterates follows the eigenvalue order of the effective Fock (the first
  `N_β` doubly, the next `N_α − N_β` singly occupied), which can land on another
  configuration; the 15-system validation therefore also compares the occupied spaces
  with the UHF's (`tr(P^σ_ROKS S P^σ_UHF S)/N_σ`) beside `E_ROKS ≥ E_UHF`, and checks
  that the determinant's `⟨S²⟩ = S_z(S_z+1) + N_β − tr(P^α S P^β S)` is exactly
  `S(S+1)`.
- **RO-g-xTB (added).** The ROKS ground state is also exposed
  as a method: the energy (the ROKS reference), the gradient (the ROKS gradient), the Hessian (the ROKS part of the ROKS/MRSF Hessians,
  31.10), geometry optimization on that surface (`--opt --roks`; ASE `GxTB(roks=True)`
  puts energy and forces on it) and the harmonic frequencies (`--roks-hessian`). It is
  the same Hamiltonian as the default spin-unrestricted g-xTB under a spin-restricted
  constraint — not a reparametrization — so the spin polarization of the UHF is lost and
  `E_ROKS ≥ E_UHF`. A static electric field is a one-electron term of the functional,
  and the dipole moment, static polarizability and polar tensors follow from the same
  response as the Hessian (31.10a).

#### 31.2a The ROKS reference in a Γ-point cell, with NN shifts, in a solvent, and at `kT > 0` (added)

The reference is widened here; 31.2b adds the momentum mesh and the stress.

**Γ-point cells.** The Born–von Kármán supercell at Γ is a real problem of the
same shape: `S`, `H0` and the Focks are the Γ-folded band matrices, every orbital is
real, and the Γ SCF already runs through the molecular driver (§29.7). 31.2 applies
verbatim, with the periodic UCPHF kernel (Γ needs nothing extra, §29.3). A
`k`-point run is 31.2b. Divide and conquer is out of scope.

**NN shifts and solvation need nothing new.** `E[P^α, P^β]` is the production
unrestricted functional as the SCF builds it: with an installed NN model its
parameters are the shifted ones, and ALPB and the CPCM-X `scf` mode (the variational
variant, the default) are density-dependent terms of it. 31.2 applies verbatim, and
`𝒦` is the production UCPHF kernel, whose closed-shell part carries the ALPB /
CPCM-X `charge.alpb` channel and the shifted parameters. The CPCM-X `post-scf` mode
is not part of the variational functional. As for UHF, it is evaluated once at the
converged density, so a ROKS run in that mode minimizes the gas-phase-plus-`scf`
functional and adds the post-SCF term `ΔG(q)` at the ROKS density. Its nuclear
derivative is `∂ΔG/∂R + Σ (∂ΔG/∂q) dq/dR`, with `dq/dR` from the first-order ROKS
densities of 31.10. The model-reproduces-UHF
check of the implementation guards all of this: the ROKS model must return the UHF
energy at the UHF densities to 1e-8 relative before it is used.

**`kT > 0`: the restricted Mermin functional.** The variables are one orthonormal
spatial set `C` (all `n` orbitals) and per-spin occupations `f^σ ∈ [0,1]ⁿ` with
`Σ_p f^σ_p = N^σ`, `P^σ = C diag(f^σ) Cᵀ`, and

```text
  A[C, f] = E[P^α, P^β] + kT Σ_σ Σ_p [ f^σ_p ln f^σ_p + (1 − f^σ_p) ln(1 − f^σ_p) ]     (31.2a)
```

(per spin, no factor 2, as the unrestricted Mermin functional of §29.9).

- At fixed `C`, `∂A/∂f^σ_p = F̃^σ_pp + kT ln(f^σ_p/(1 − f^σ_p)) = μ^σ`, so
  `f^σ_p = [1 + exp((F̃^σ_pp − μ^σ)/kT)]⁻¹`, with `μ^σ` fixed by the count. This is
  the FERMI filling of the diagonal of `F̃^σ = CᵀF^σC` in the shared orbitals, not
  of eigenvalues: one spatial set serves two Fock operators, and neither is
  diagonal in it.
- At fixed `f`, `P^σ → C e^K diag(f^σ) e^{−K} Cᵀ`, and the 31.2 gradient and
  Hessian action hold with `n^σ → diag(f^σ)`, because neither used integrality.
  So `g_pq = Σ_σ 2F̃^σ_pq (f^σ_q − f^σ_p)`, and the entropy does not move with `K`.
  Every pair whose occupations differ in either spin is non-redundant, which on a
  smeared reference is generically every pair. Pairs equal in both spins carry
  zero gradient and zero one-electron curvature and are left out.
- Stationarity is both conditions at once. The implementation first alternates the
  Fermi filling of the current diagonals with an SOSCF step at fixed `f`. It then
  takes joint Newton steps. The unknowns are the rotations `t_pq` and level shifts
  `η^σ_p`, with `δf^σ_p = −w²(η^σ_p − η̄^σ)`, `w² = f(1 − f)/kT` and `η̄^σ` the
  `w²`-weighted mean, which conserves each `N^σ`. The second variation in these
  unknowns is

      δ²A = ⟨t, H_f t⟩ + 2⟨t, G δf⟩ + ⟨δf, (𝒦 + w⁻²) δf⟩,

  and in terms of `η` the entropy part is `Σ w²(η − η̄)²`, so nothing divides by the
  small `w²` of an almost full or empty level. A trust-region conjugate gradient in
  the metric `diag(H_f) ⊕ w²` solves it. A step that raises `A` beyond roundoff, or a
  direction of negative curvature, ends at the trust radius. It stops when `max |g|`
  and `max |Δf|` are both below the tolerance.
- `kT → 0`: `f^σ` tends to the aufbau filling of the diagonals, which for the
  high-spin reference is `n^α = 1` on `C∪O` and `n^β = 1` on `C`; `A → E` of 31.2.
  With a gap the difference is exponentially small in `gap/kT`, and it is gated.
- A smeared ROKS reference is not a spin eigenfunction (`⟨Ŝ²⟩` is reported). MRSF
  needs the integer partition `C | O | V`, so it refuses a smeared reference by name.

Gates: the 31.2 Hessian action at a smeared point (fixed `f`) against Richardson
differences of `E(t)`; the occupations reproduce themselves at convergence;
`kT → 0` against the integer ROKS; `A_UHF ≤ A_ROKS` reported (UHF relaxes one
more constraint). The same Hessian and model gates run with NN shifts, with ALPB,
and with CPCM-X (`scf`).

#### 31.2b The ROKS reference on a momentum mesh, and its stress (added)

A Γ-centred `N₁×N₂×N₃` mesh is the Γ point of the Born–von Kármán torus of
`N = N₁N₂N₃` primitive cells, where every matrix is real. The torus orbitals span the
Bloch orbitals of all mesh points, and one spatial set shared by both spins on the
torus is one shared set of Bloch orbitals per `k`. So 31.2 and 31.2a apply to the
torus, and energies, gradients and Hessians are divided by `N`.

The minimization must stay in the translation-invariant densities. With the
translations `T` acting on the AO indices, `[P^σ, T] = 0` at the start, and the exact
gradient keeps it. Roundoff in a soft direction does not. Each rotation generator and
the effective Fock are therefore projected, `X → (1/N) Σ_T TᵀXT`, before they are
used. The reported translation defect is
`max |P^σ_{(T+T')μ, T'ν} − P^σ_{Tμ, 0ν}|`, and a value above 1e-6 is an error.

**Stress.** `σ = (1/V) dA/dε` at fixed `N^σ`. Under a homogeneous strain the orbitals
follow as `C(ε) = C(1 − ½CᵀS^{(ε)}C)e^{K(ε)}`. The stationarity argument of 31.9 then
gives the explicit strain derivative of the unrestricted functional at the ROKS spin
densities minus `⟨W, S^{(ε)}⟩`, with the `W` of the gradient.

**Hessian.** The second derivative is that of displacements repeated in every cell.
The right-hand side `g^{(b)}` and the response `κ^b` are translation invariant, so the
linear equations are solved on the projected space. A soft mode that breaks the
translation symmetry cannot enter.

#### 31.3 The spin-flip kernel and its four-index reading

Transition density of an α→β flip with amplitudes `X` (`v' × o'`):
`T = C_{v'} X C_{o'}ᵀ` (row β, column α). Spin-flip Fock response
`K_SF[T] = K^{NC}[T] + δF_spin^{βα}[T]` (covariant mode) or `K^{NC}[T]`
(exchange-only mode); charge-family kernels are silent (`δn = 0`, `δm_z = 0`).

- Symmetric half through the collinear kernel:
  `K_SF[T_s] = ½(δF^α − δF^β)` at `(δP^α, δP^β) = (T_s, −T_s)`. The sum is not zero
  on an open-shell reference (corrected after review): `δn = 0` there
  but `δm = 2T_s ≠ 0`, and the exchange stage depends on the charges through `λ(q)`
  and `ri(q)`, so the `λ`/`ri`-response potential (the `δ_στ`-diagonal charge-channel
  Fock of §15.3(f)) varies with `δm` through the reference magnetization
  `m_ref = P^α − P^β`. With `E_x = Σ_σ ⟨P^σ, K_q[P^σ]⟩` and `K^{NC}[X] = 2K[X]` on
  symmetric `X`,

      ½(δF^α + δF^β)|_{(T_s,−T_s)} = (∂q/∂P)ᵀ ⟨m_ref, (∂K^{NC}/∂q)[T_s]⟩ =: G(m_ref, T_s),

  which vanishes only for a closed-shell reference or a q-independent kernel. It
  cancels in the difference (it enters both spins equally), so the identity for
  `K_SF[T_s]` stands. `G(L, R)` is exactly the object `g_SF` of 31.9(c) contracted
  with `(L, R) = (m_ref, T_s)`: the gate is "the collinear sum equals `G(m_ref, T_s)`",
  an independent check of `g_SF` before it enters the Z-vector right-hand side (the
  sign and factor are pinned by that gate; the derivation above gives `+1` in these
  conventions).
- Antisymmetric half: `δF_spin[T_a] = 0` (symmetric dual population);
  `K^{NC}[T_a] = −2·anti(K1[T_a])` with `K1` the `include_antisym_exchange` operator
  (cross gate). **Corrected by the second-derivative gate:** the unprojected
  `K^{NC}[T_a] = −2K1[T_a]` failed by 18 % (2.44e-2 on 1.35e-1). With `stage` the
  production stage map (one plain transpose read in its onsite pass) and `stage^⋆`
  its Frobenius adjoint, `K1[D] = −⅛(stage[D] + stage^⋆[D])ᵀ`, while on the transverse
  blocks `K^{NC}[T] = −⅛(stage[T] + stage^⋆[T] + stage[Tᵀ]ᵀ + stage^⋆[Tᵀ]ᵀ)`, i.e.
  `K^{NC}[A] = −¼ anti(stage[A] + stage^⋆[A])` for antisymmetric `A`. The stage map
  is not transpose-covariant, so `(stage + stage^⋆)[A]` keeps a symmetric part: `K1`
  carries it, `K^{NC}` (transpose-covariant, gated) drops it. The quadratic forms still
  agree, `⟨A, K^{NC}[A]⟩ = −2⟨A, K1[A]⟩`. On the transverse density the non-collinear
  exchange energy is `E_x^{NC}[T] = −¼(⟨T, stage[T]⟩ + ⟨Tᵀ, stage[Tᵀ]⟩) = ⟨T,
  K^{NC}[T]⟩`, both parities at once — the form every derivative below uses.

**Four-index reading.** `𝒦(a,b;c,d) := ⟨|a⟩⟨b|, K_SF[|c⟩⟨d|]⟩ = C_aᵀ K_SF[C_c C_dᵀ] C_b`.
Self-adjointness and transpose covariance give
`𝒦(a,b;c,d) = 𝒦(c,d;a,b) = 𝒦(b,a;d,c)`, and nothing more. For a true two-body
operator `𝒦(a,b;c,d) = −(ac|db)`; the two symmetries above are exactly the pair swap
and the simultaneous reversal of a Hermitian two-body operator, without the in-pair
swap. **The prescription of MRSF-g-xTB:** every two-electron quantity is that of the
two-body operator whose spin-flip mean-field kernel is `K_SF` — equivalently,
`(ac|db)_eff := −𝒦(a,b;c,d)`. This fixes the orientation of every formula below
without a free choice (the toy used such an operator). In the covariant mode the
transverse spin-polarization kernel enters `𝒦` and therefore `U` — a prescription,
stated as such: g-xTB has no Hamiltonian behind `W`.

#### 31.4 The union configuration space

`T+ = a†_{xα}a†_{yα}|core⟩`, `T− = a†_{xβ}a†_{yβ}|core⟩`,
`|p→q̄⟩₊ = a†_{qβ}a_{pα}|T+⟩`, `|p̄→q⟩₋ = a†_{qα}a_{pβ}|T−⟩`.

- Shared determinants **[toy]**: `|ȳ→y⟩₋ = |x→x̄⟩₊`, `|x̄→x⟩₋ = |y→ȳ⟩₊`,
  `|x̄→y⟩₋ = −|x→ȳ⟩₊`, `|ȳ→x⟩₋ = −|y→x̄⟩₊`.
- `Θ` (α↔β) commutes with `H` and splits the union space into two sectors; the
  singlet partner of every C→O and O→V pair is `(|p→q̄⟩₊ − |p̄→q⟩₋)/√2` (exact
  `⟨Ŝ²⟩ = 0`), the triplet `(… + …)/√2` (`⟨Ŝ²⟩ = 2`) **[toy]**. C→V pairs give
  `⟨Ŝ²⟩ = 2` for both signs (2 of the 6 `M_s = 0` determinants of four open
  shells): that channel is defined by the sign, `⟨Ŝ²⟩` is only reported.
- Couplings between the two references (Slater–Condon count, **[toy]**): C→O–C→O,
  O→V–O→V, C→O–O→V (only for different open indices); none for C→V.

**Which blocks couple (Slater–Condon count).** `T+` and `T−` differ by the double spin flip
`{xα, yα} → {xβ, yβ}`; `U_{pq,rs}` is non-zero only if `|p → q̄⟩₊` and `|r̄ → s⟩₋` differ by at
most two spin orbitals. Writing the two determinants as `core ∪ {xα, yα} ∖ {pα} ∪ {qβ}` and
`core ∪ {xβ, yβ} ∖ {rβ} ∪ {sα}` and counting:

| + block | − block | difference | `U` |
|---|---|---|---|
| C→O | C→O | double, for every `q, s ∈ O` (e.g. `D₁ = {jβ, xα}`, `D₂ = {iα, yβ}` for `i→x̄`, `j̄→y`) | yes |
| O→V | O→V | double, every `p, r ∈ O` | yes |
| C→O | O→V | double iff `q ≠ r` (`i→x̄` with `ȳ→a`); triple for `q = r` | yes, `q ≠ r` |
| C→V | C→V | ≥ triple | no |
| C→V | C→O, O→V | ≥ triple | no |
| any | O→O | shared determinants: already inside `A⁺` | — |

So the spin-pairing couplings live in the C→O and O→V blocks only, and `C→V` carries none:
its two four-open-shell determinants are 2 of the 6 `M_s = 0` determinants of that
configuration, so no sign choice makes them a spin eigenfunction (obligation 6). The C→V
channel is defined by the ± combination; `⟨Ŝ²⟩` is computed and reported, never used to
define it.


#### 31.5 The MRSF-TDA matrix

**Zeroth-order block (spin-flip TDA of `T+`)** **[toy, 8.8e-15]**

    A⁺_{(pq),(rs)} = δ_pr F̃^β_qs − δ_qs F̃^α_rp + 𝒦(q,p; s,r),
    A⁺[X] = F̃^β_{v'v'} X − X F̃^α_{o'o'} + C_{v'}ᵀ K_SF[C_{v'} X C_{o'}ᵀ] C_{o'}.

This is Chakraborty–Pei–Shao–Krylov [ChemRxiv 10.26434/chemrxiv.15002538/v2 (2026)]
Eq. (7) with `−c_HF(ij|āb̄)` replaced by the kernel reading.

**Pairing block `U`** (cross block `⁺⟨p→q̄|H|r̄→s⟩₋`) **[toy, ≤ 6e-17 on 0.3–0.5]**

    C→O / C→O:  U_{(iq),(js)} = −𝒦(i,j; q,s) + δ_qs Σ_{a∈O} 𝒦(i,j; a,a)
    O→V / O→V:  U_{(pa),(rb)} = −𝒦(a,b; p,r) + δ_pr Σ_{c∈O} 𝒦(a,b; c,c)
    C→O / O→V:  U_{(iq),(rb)} = −𝒦(i,q; r,b) + 𝒦(i,r; q,b)     (zero by itself when q = r)
    C→V, O→O:   no pairing block

`U` is symmetric (`Θ` symmetry), invariant under C-C, O-O, V-V rotations (the δ-forms
are the `εε = δδ − δδ` rewriting of `−ε_{qb}ε_{sa}`-contractions), and agrees with the
pairing strengths of Lee, Kim, Nakata, Lee, Choi [J. Chem. Phys. 150, 184111 (2019)] as
written in Chakraborty et al. Eq. (12) (intra `sgn(k) c_HF (ps|rq)` with an open index
exchanged, inter `sgn(k) c_HF[(pq|rs) − (pr|sq)]`).

**Channels.** Singlet `k = S`: `A⁺ − U`; triplet `k = T`: `A⁺ + U` on the non-O→O
pairs. O→O block: singlet = traceless 2×2 blocks (`(x→x̄ − y→ȳ)/√2`, `x→ȳ`, `y→x̄`),
triplet = the identity direction `(x→x̄ + y→ȳ)/√2` (this is `Ŝ⁻T+`). Dimensions
`n_{o'}n_{v'} − 1` and `n_{o'}n_{v'} − 3`.

**The O→O–non-O→O coupling — a finding.** The union-space CI in this basis has the
O→O–non-O→O couplings equal to **√2 ×** the `A⁺` projection, because the O→O
determinants are shared by both references and couple to both halves of a paired
state **[toy: ratio 1.414214 on every element; with the √2 the channel matrices
equal the CI to 8.9e-15 / 4.9e-15, without it they differ by 0.81 / 0.62]**.
Chakraborty et al. Eq. (11) (`A^{(k)(0)} = U^{(k)} A^{SF} U^{(k)}`) uses the `A⁺`
projection alone. So the published MRSF is not the union-space CI even for an exact
Hamiltonian, and the plan's gate "MRSF equals the CI in the S²-closed blocks" is
false as written. **the coupling decision** (below).

**Matrix–vector product (cost).** Per geometry, X-independent: `K_SF` on the four
O-O densities `C_q C_sᵀ` (`q, s ∈ O`) gives `M_{qs} = C_Cᵀ K_SF[C_qC_sᵀ] C_C` and
`N_{qs} = C_Vᵀ K_SF[C_qC_sᵀ] C_V` (both intra blocks), and `K_SF` on `C_i C_rᵀ`
(`i ∈ C, r ∈ O`) gives the second inter term (or 4 per product instead of `2n_C`
once; chosen by size). Per product: one `K_SF[T]` (for `A⁺`) and one application on
the O-V / C-O density of the first inter term. Davidson per channel, diagonal
preconditioner `F̃^β_qq − F̃^α_pp`.

#### 31.6 Goldstone identities (obligation 3) **[toy, 2.2e-16]**

`X_G` = the O→O identity (`T_G = P^α − P^β`). SU(2) covariance of the functional gives
`K_SF[P^α − P^β] = F^α − F^β` at any densities, hence

    (A⁺ X_G)_{qp} = [q∈V] F̃^α_qp − [p∈C] F̃^β_qp,

whose C→O and O→V blocks vanish at a ROKS stationary point and whose C→V block is
`(F̃^α − F̃^β)_{VC}` — the part of the UHF gradient ROKS does not remove. `X_Gᵀ A⁺ X_G = 0`
exactly (`X_G` is O→O-only, the result C→V-only), `U` does not act on O→O, so the
triplet channel keeps Rayleigh quotient 0 for `T0 = Ŝ⁻T+`, and `ω_{T,lowest} ≤ 0`
variationally — measured and reported, not asserted to be 0. At a UHF-stationary
state (the magnon operator, both spin blocks) `(D + K̃)U_rot = 0` (§15.7, landed).

#### 31.7 Symmetries and invariance (obligations 4, 7)

(The plan's [R7] said "MRSF is invariant because it is defined as a projection"; with
the coupling decision (i) as the default it is no longer a projection, and the invariance rests on the
tensorial argument below instead — the conclusion is unchanged, the reason is.)
Unit gates on `K_SF`: self-adjointness `⟨A, K[B]⟩ = ⟨K[A], B⟩`, transpose covariance
`K[Tᵀ] = K[T]ᵀ`, R-linearity. Rotations inside C, O, V: `A⁺` and `U` are tensorial in
those indices, the O→O channel subspaces (traceless / identity) are invariant, so the
MRSF eigenvalues are invariant — this is what lets the gradient Lagrangian carry only
the non-redundant ROKS rotations. External codes may differ by canonicalization.

#### 31.8 Energies

`E_K = E_ROKS + ω_K`, `ω_K = X_Kᵀ A_k X_K`, `‖X_K‖ = 1` in the orthonormal channel
basis. Reported per state: `ω`, `E`, `⟨Ŝ²⟩` from the exact spin operator on the union
basis (C→V contamination made visible), the dominant configurations, and ω with and
without the antisymmetric exchange sector (obligation 9 — the collinear TD drops it,
MRSF is its first default consumer). MRSF's S0 is the lowest singlet state.

#### 31.8b Transition densities and oscillator strengths (MRSF transition dipoles, the transition-density decision)

For a spin-free one-body operator `Ô = Σ_rs o_rs Σ_σ a†_{rσ}a_{sσ}` and two states of
one channel with vectors `v^K`, `v^L` (embedded amplitudes `X^K`, `X^L`):

- Within one reference the spin-flip configurations give the particle (β) and hole
  (α) parts, `⁺⟨K|Ô|L⟩⁺ − δ_KL⟨T+|Ô|T+⟩ = tr(õ_{v'v'} X^L X^{Kᵀ}) − tr(õ_{o'o'} X^{Kᵀ}X^L)`
  — the one-body part of `A⁺` with `F̃` replaced by `õ = CᵀoC`.
- Between the references a one-body operator acts on determinants that differ by
  at least a double spin flip (the Slater–Condon table of 31.4), so `U` carries no
  one-body part; the `−` halves of the paired states give the same value as the `+`
  halves (`Θ` commutes with `Ô`), so a paired state contributes its `+` value.
- The O→O–paired cross elements: in the union-space CI they carry the same `√2` as
  the Hamiltonian's (both references reach the shared O→O determinants).

So the MRSF transition density is the one-body part of the bilinear `⟨X^K, A⁺X^L⟩`
with the channel's O→O coupling: `M_β = sym(X^L X^{Kᵀ})`, `M_α = −sym(X^{Kᵀ}X^L)`,
plus `(√2 − 1)` times the same with `(X^K_n, X^L_o)` and `(X^K_o, X^L_n)` under the
union-space coupling (the coupling decision (ii)). It is the union-space CI transition density exactly
under (ii) (gated on the toy CI with a random one-body operator, both sizes, ≤ 1e-12)
and the projection consistent with the energy under (i). `⟨K|Ô|L⟩ = Σ_σ tr(õ M_σ)`,
traceless for `K ≠ L` (origin-independent dipoles). Reported per singlet above S0:
`⟨S0|r|K⟩` and `f = ⅔(ω_K − ω_{S0})|⟨S0|r|K⟩|²`; triplets are spin-forbidden (zero by
`Θ`) and carry none.

#### 31.9 The analytic gradient

`ω` is a finite sum of `±Tr(F^σ Δ^σ)` (unrelaxed spin difference densities
`Δ^β = C_{v'} X̂X̂ᵀ C_{v'}ᵀ`, `Δ^α = C_{o'} X̂ᵀX̂ C_{o'}ᵀ`, `X̂` the channel amplitude
expanded to the SF layout) and kernel bilinear forms `⟨L_m, K_SF[R_m]⟩` (the `A⁺`
form `⟨T, K_SF[T]⟩`, the `U` forms, and — under the coupling decision (ii) — the √2-weighted O→O cross
terms), all with densities built from `(C, X̂)`. Lagrangian:

    𝓛 = ω + Σ_{non-redundant κ} z_κ g_κ(C) − tr(W_x(CᵀSC − 1)).

- `X` is variational for `ω` at fixed `A` (eigenvector), so no amplitude response.
- Z-vector: `H_ROKS z = −∂ω/∂κ` over `(C,O)`, `(C,V)`, `(O,V)`, with `∂ω/∂κ` from
  (a) the explicit rotation of `C` in `F̃` and in every density at fixed `X̂`,
  (b) the UCPHF kernel contracted with `Δ^σ` (the density dependence of `F^σ`),
  (c) **`g_SF`**: the density dependence of `K_SF` itself, which enters only through
  `λ(q)` (dynamic OFX level) and `ri(q)`, `q` Mulliken-linear in `P`:
  `Σ_m ⟨L_m, (∂K_SF/∂q)[∂q/∂P · δP(κ)] R_m⟩` — nonzero, obligation 2.
- `dE_K/dR = dE_ROKS/dR + Σ_σ ±Tr(F^{σ(R)} Δ^σ) + Σ_m ⟨L_m, K_SF^{(R)}[R_m]⟩
  + z·(F_R, S_R terms) − Tr(W_total S^{(R)})`.
  The nuclear derivative of `K_SF` has three sources, each needed in both halves
  (symmetric through the UCPHF-kernel geometry, antisymmetric through the stage
  adjoints): (a) the Mulliken charges `q = q_ref − pop(P S)` at fixed `P` through `S`
  (`∂q/∂R|_P`, feeding `λ(q)` and `ri(q)`); (b) the q-vSZP basis, whose coefficients
  follow the EEQ-BC charges and the basis CN (not CEH charges — g-xTB builds the basis
  from `eeqbc2025_basis_charges`); (c) the explicit `S` factors and the geometric
  kernels (`G`, `κ`) of the stage map (15.9). The Richardson gradient gate catches a
  missing one; they are listed here so none is left to that gate alone.
  Pieces: `F^{σ(R)}` = the production per-spin `F_R`; the symmetric half of
  `K_SF^{(R)}` via `fock_p_directions_unrestricted` at `(T_s, −T_s)` and
  `spin_coupling_geometry_gradient`; the antisymmetric half via
  `kfock_stage_kernel_adjoints` + the overlap adjoint (gated bit-identical to
  `kfock_unified_with_adjoint`).
- Gate: Richardson of the MRSF energies (S0/S1/T1 of twisted ethylene and
  formaldehyde, ratio ∈ [3.5, 4.5]).

**As implemented (the MRSF gradient).** `ω` is written as an expansion over
orbital-basis matrices (`response::mrsf::tda`), checked against the eigenvalue before
it is used:

    ω = Σ_σ tr(F̃^σ M_σ) + Σ_t w_t ⟨C L_t Cᵀ, K_SF[C R_t Cᵀ]⟩.

`A⁺` gives `M_β = XXᵀ`, `M_α = −XᵀX` and `(1, X, X)`; the union coupling adds
`2(√2 − 1)⟨X_n, A⁺X_o⟩`; `U` gives nine bilinears through the rank-one groupings
`ξ_q = Σ_i x_{iq} e_i` (C→O) and `η_p = Σ_a w_{pa} e_a` (O→V): for each `(q, s) ∈ O×O`
`L = −ξ_qξ_sᵀ − η_qη_sᵀ + δ_qs Σ_t(ξ_tξ_tᵀ + η_tη_tᵀ)`, `R = e_q e_sᵀ`; and
`−2⟨C N Cᵀ, K[C Ξ Cᵀ]⟩` (`N = Σ_r e_r η_rᵀ`, `Ξ = Σ_q ξ_q e_qᵀ`) plus
`2⟨C e_q η_rᵀ Cᵀ, K[C ξ_q e_rᵀ Cᵀ]⟩` for the C→O–O→V blocks; all times `∓1`.

With `δC = CΔ`, `δω = Σ Δ_pq G_pq`:

    G = Σ_σ 2F̃^σ M_σ + Σ_t w_t (K̃_R L_tᵀ + K̃_Rᵀ L_t + K̃_L R_tᵀ + K̃_Lᵀ R_t)
        + Σ_τ 2(Cᵀ V^τ C) f^τ,   V^τ = 𝒦^τ[CM_αCᵀ, CM_βCᵀ] + g_SF,

`K̃_X = CᵀK_SF[CXCᵀ]C`. Then `∂ω/∂t_pq = G_pq − G_qp`, `H z = −∂ω/∂t` (PCG on the
exact ROKS Hessian), `z·g = Σ_σ tr(Ẑ^σF̃^σ)` with `Ẑ^σ_pq = Ẑ^σ_qp = z_pq(f^σ_q − f^σ_p)`,
and with `G_ℒ` the orbital gradient of `ω + z·g` the orthonormalization gives
`−⟨W, S^{(R)}⟩`, `W = ½C·½(G_ℒ + G_ℒᵀ)·Cᵀ` (for `E_ROKS` itself this is the ROKS gradient's `W`).

- **`g_SF`.** The exchange energy of a transverse density is `E_x^{NC}[T] = ⟨T,
  K^{NC}[T]⟩` (gated), so the non-collinear exchange's own level-shift Fock at `T`
  is `g(T) = ∂⟨T, K_SF[T]⟩/∂P_ref` (the transverse `W` is a parameter table), and the
  bilinear is the polarization `∂⟨L, K_SF[R]⟩/∂P_ref = ¼(g(L+R) − g(L−R))`. Gated
  against the collinear sum of 31.3: `½(δF^α + δF^β)[(T_s, −T_s)] = ¼(g(m_ref + T_s)
  − g(m_ref − T_s))`.
- **The explicit kernel derivative (both parities at once).** `K_x[T] =
  −⅛(stage[T] + stage^⋆[T] + stage[Tᵀ]ᵀ + stage^⋆[Tᵀ]ᵀ)` is linear in the kernel tuple
  `Λ = (γ, κ, λ, ri)` and a homogeneous quadratic in `S`, so its derivative at fixed
  `(T, P)` expands exactly in production stage evaluations: `∂K_x[T] = ½(K_x[T; S+S¹,
  Λ] − K_x[T; S−S¹, Λ]) + K_x[T; S, Λ¹]` (polarization of a quadratic, not a
  difference quotient), with `(S¹, Λ¹)` the first-order Taylor tables of a Jet
  frame along the coordinate (the seeded metric and the kernel tuple of the Mulliken
  charges `q(P, S(t))`; the q-vSZP coefficients follow their EEQ/CN chains in the
  seed); the covariant `W` term adds `(v¹_μ+v¹_ν)S + (v_μ+v_ν)S¹`. The contraction
  `Σ_t w_t⟨L_t, K^{(a)}[R_t]⟩` needs no split of `L`, `R` by parity.
- **A route that was withdrawn.** The first implementation read the antisymmetric
  half as `⟨A, K^{NC}[A]⟩ = 4E_x^R[iA]` through the finite-field (complex) exchange.
  The gate measured `−0.5598` against `−0.5694` (1.7 %): the complex exchange is not the
  transverse ring of the non-collinear functional, and the MRSF gradient missed its
  Richardson reference by 3.2e-6 on 2.2e-2 through exactly this term. It is gone.
- Scope of the MRSF gradient: the MRSF scope plus the gas-phase functional without NN shifts
  (solvation and NN shifts refused by name; their Fock and kernel geometry legs are
  not in the pieces above).
- Gates: the three identities above; Richardson of `E_ROKS + ω` on skewed twisted
  ethylene (S0, the lowest triplet, and S0 with the exchange-only kernel and the
  union coupling) and formaldehyde (S0, S1), ratio in [3.5, 4.5] where the
  differences are above noise; the translational sum rule.

#### 31.10 The analytic Hessian

**As implemented.** `ℒ = ω + z·g` of 31.9 is stationary in every
variable `λ = (κ, v, ω, z)`, so the second derivative is the symmetric 2n+1 form
`ℒ_{ab} + ℒ_{aλ}λ^b + ℒ_{bλ}λ^a + λ^aᵀℒ_{λλ}λ^b`. The multiplier responses drop out
Exactly: `ℒ_{az} = g^{(a)}`, `ℒ_{zκ} = H`, `ℒ_{zz} = 0`, so their terms are
`z^b·(g^{(a)} + Hκ^a) + z^a·(g^{(b)} + Hκ^b) = 0` by the ROKS response equation
`Hκ^a = −g^{(a)}` (the orbital legs are the multipliers' Z-adjoints). What remains is

    d²ω/dR_a dR_b = D²Φ[T_a, T_b] + 2 (A^{[a]}v)ᵀ v^b,

`Φ(R, C) = vᵀA v + z·g` at fixed `(v, z)`, `T_a = (e_a, κ^a)`, and `v^b` the amplitude
response `(A − ω)v^b = −(A^{[b]} − ω^{[b]})v` on `v^⊥` (projected, split-preconditioned
MINRES — the TD Hessian's solver; `A − ω` is indefinite there above the lowest root).

- **The legs.** `C(R) = C(1 + Δ)`, `Δ^a = −½S̃^{(a)} + K(κ^a)`; to second order
  `Δ^{ab}` has the symmetric part fixed by orthonormality,
  `sym Δ^{ab} = −½[S̃^{(ab)} + Δ^{aᵀ}Δ^b + Δ^{bᵀ}Δ^a + Δ^{aᵀ}S̃^{(b)} + S̃^{(b)}Δ^a +
  Δ^{bᵀ}S̃^{(a)} + S̃^{(a)}Δ^b]`, and its antisymmetric part does not enter (it pairs
  with `∂ℒ/∂κ = 0`).
- **The ROKS Hessian.** `H_ab = L_ab + Σ_σ⟨F^{σ(a)}, P^{σ(b)}⟩ − ⟨W^{(b)}, S^{(a)}⟩` with
  `L` production's frozen-(P, W) Hessian at the ROKS densities and `W`, `P^{σ(b)} =
  C(Δ^b f + fΔ^{bᵀ})Cᵀ`, `W^{(b)} = C[Δ^b s(ε) + s(ε)Δ^{bᵀ} + s(ε^{(b)})]Cᵀ`,
  `ε^{(b)} = Σ_σ[Cᵀ(F^{σ(b)} + 𝒦^σ[P^{(b)}])C + Δ^{bᵀ}F̃^σ + F̃^σΔ^b]f^σ`. A second
  route checks it on every pair: the second directional derivative of the frozen
  functional along the same orbital path, plus `⟨W, S^{(ab)}⟩`.
- **`D²Φ` per pair.** `Φ = Σ_σ⟨C N_σ Cᵀ, F^σ⟩ + Σ_t w_t⟨C L_t Cᵀ, K_SF[C R_t Cᵀ]⟩`
  (`N = M + Ẑ`). The Fock part is the `(t_a, t_b, s)` coefficient of the frozen
  functional at `P^σ(t) + s·C(t)N_σC(t)ᵀ` (a `Jet<3,3,20>` whose geometry variables
  seed the Cartesian directions and whose density carries the whole orbital path):
  explicit, orbital, first- and second-density terms at once. The kernel part is the
  `(t_a, t_b)` coefficient of `E_x^{NC}[Y(t)] (+ W)` at `Y = C(t)(L ± R)C(t)ᵀ` by
  polarization, on the frame of the path's own reference `P(t)` — so `g_SF` and any
  `h_SF` are carried, not assumed zero.
- **`A^{[a]}v`.** `A` is linear in the kernel map and in `F̃`, so the MRSF operator
  built on the derivative map `K^{[a]}[T] = RᵀK[T] + K[T]R + K[RT + TRᵀ] + ∂K[T]`
  (`R = CΔ^aCᵀS` carries the orbital rotation into the AO kernel; `∂K` from the stage
  tables of the frame along `T_a` at `P + tP^{(a)}`) and on `F̃^{σ[a]} =
  Cᵀ(F^{σ(a)} + 𝒦^σ[P^{(a)}])C + Δ^{aᵀ}F̃^σ + F̃^σΔ^a` IS `A^{[a]}`. Its Rayleigh
  quotient `vᵀA^{[a]}v` must be the MRSF gradient's `dω/dR_a` — an independent route to the gradient,
  gated.
- Gates: the ROKS Hessian against the Richardson difference of the ROKS gradient; the MRSF Hessian
  against the Richardson difference of the MRSF gradient on every column; `ω^{[a]}` against the MRSF gradient; the
  two ROKS routes; the frame at its expansion point against `K_SF`; asymmetry and the
  translational sum rule.

#### 31.10a Thermal ROKS Hessian, environments and electric response (added)

**`kT > 0`.** The first-order response has rotations and occupation changes. With
`P^{σ(b)} = C(Δ^b f^σ + f^σΔ^{bᵀ} + f^{σ(b)})Cᵀ` the response equation is the second
variation of 31.2a on `(κ^b, η^b)` against `−(g^{(b)}, h^{(b)})`, where `h^{(b)}` is
the first-order diagonal `F̃^{σ[b]}_pp` at fixed orbitals and occupations. The
assembly of 31.10 holds with `f^σ + f^{σ(b)}` in `P^{(b)}` and `W^{(b)}`, and the
result is the Hessian of the free energy.

**Field, ALPB, CPCM-X.** They are density-dependent or one-electron terms of the
functional, so they enter through `F^{σ(b)}`, `𝒦` and the frozen Hessian `L`. The
ROKS and MRSF Hessians use the same contributions as the unrestricted one. The
post-SCF CPCM-X term is outside the functional. Its Hessian is the slope of the
self-consistent one in the strength of the free energy (§21.6).

**Electric response.** A field `F` changes the Fock matrices by the g-xTB dipole
operator `D_γ` (Mulliken charges times positions plus atomic dipoles), the same for
both spins. The three legs `P^{(γ)}` solve the same equations with `F^{σ(γ)} = −D_γ`
and no overlap derivative. Then

    μ_γ = −dA/dF_γ,   α_{γδ} = ⟨D_γ, P^{(δ)}⟩,
    dμ_γ/dR_b = ∂μ_γ/∂R_b|_P + ⟨D_γ, P^{(b)}⟩.

The spinor reference uses the same three formulas with its total density.

**Design as written before the code** (kept for the review record):

Mirrors theory §20 (closed-shell TDA Hessian) on the ROKS reference:
first-order responses of every Lagrangian variable — ROKS orbitals (ROKS CPHF on
31.2's Hessian, which is also the ROKS ground-state Hessian), the amplitude
`X^{(R)}` from `(A_k − ω_K)X^{(R)} = −(A_k^{(R)} − ω^{(R)})X_K` projected off `X_K`
(`projected_minres`), and `z^{(R)}` through the Z-adjoint interchange; frozen legs by
the density-Jet on `(T_s, −T_s)` and a narrow spin-flip Jet for the antisymmetric
sector. `h_SF`: `K_SF` is linear in the kernel tuple `(g, κ, λ, ri)`
(`kfock_stage` is), `λ` and `ri` are affine in `q`, `q` linear in `P` ⇒ the second
density derivative of `K_SF` vanishes — shown in §31 per branch (incl. the λ-response
VSH branch); any branch that is not jointly linear keeps its `h_SF` term. Degeneracy
guard: refuse when a same-channel root is within 1e-6 Eh, warn below 1e-3 Eh.

#### 31.11 Conical-intersection topology (tooling, the MECI search)

Penalty-function MECI on the analytic S0/S1 gradients; branching plane from
`∇²(ΔE²) = 2(ggᵀ + hhᵀ)` built from gradient differences (no NAC); ΔE² sampled in
the plane and fitted by linear least squares to `a + b·r + rᵀCr`; reported
`δ² = a − ¼bᵀC⁻¹b`, offset `−½C⁻¹b`, eig(C), on a ladder of MECI tolerances.

As implemented (`response::mrsf::meci`): the penalty `L = ½(E_I + E_J) + σΔE²/(ΔE + α)`
of Levine, Coe, Martínez [J. Phys. Chem. B 112, 405 (2008)] (equation number to be
checked against the paper) by BFGS with an Armijo backtracking line search, both roots
of one channel; the Hessian of `ΔE²` by central differences of the analytic
`2ΔE(∇E_J − ∇E_I)` (tooling, not a production value); the fit on circles in the plane
through the normal equations, gated on a planted quadratic (`δ²` equals the model at
`r*` to 1e-12, the model gradient vanishes there).

#### 31.12 Implementation

| Stage | Module | What |
|---|---|---|
| The ROKS reference | `integrals/roks.rs` | ROKS SCF from a converged UHF generated state (GS + CDIIS, then SOSCF on the exact 31.2 Hessian via the shared Steihaug helper); `ReferenceClass::RestrictedOpenShell` in the allow-list |
| The ROKS gradient | same | ROKS gradient with `W = CεCᵀ` through `energy_weighted_density_override` |
| The spin-flip kernel | `response/mrsf/kernel.rs` | `SfKernel::{Covariant, ExchangeOnly}`; `apply(T)` split `T_s`/`T_a`; the X-independent `M_{qs}`, `N_{qs}`, inter caches |
| MRSF-TDA | `response/mrsf/tda.rs` | channel bases, `A⁺`, `U`, matvec, Davidson per channel, `⟨Ŝ²⟩`, report |
| MRSF transition dipoles | same | transition densities, `⟨S0|r|K⟩`, oscillator strengths (31.8b) |
| The MRSF gradient | `response/mrsf/gradient.rs` | the energy expansion, Z-vector on the ROKS Hessian with `g_SF`; assembly 31.9 |
| The ROKS/MRSF Hessians | `response/mrsf/hessian.rs` | 31.10 |
| The MECI search | `response/mrsf/meci.rs` (test/tool) | 31.11 |
| The ROKS/MRSF surfaces | surfaces | registry rows `roks-reference`, `mrsf`, `mrsf-gradient`, `mrsf-hessian`; CLI `--roks`, `--mrsf N`, `--mrsf-state K`, `--mrsf-hessian K`, `--mrsf-kernel covariant|exchange`; Python + ASE |

#### 31.13 Gates

- ROKS: Hessian action vs Richardson of `E(κ)`; DIIS = SOSCF to 1e-10 Eh; `n_O = 0 → RHF`
  to 1e-10; `E_UHF ≤ E_ROKS` reported.
- Kernel: (31.3) collinear route vs magnon route; the collinear sum against
  `G(m_ref, T_s)` (the independent `g_SF` gate, review point 1); `K^{NC}[T_a] = −2
  anti(K1[T_a])` (corrected, 31.3);
  self-adjointness / transpose covariance / R-linearity.
- Goldstone, per mode (review point 6): in the covariant mode 31.6 as written (C→V
  block = `(F̃^α − F̃^β)_{VC}`, other blocks ≤ 1e-10 × scale) and at a UHF point
  (magnon, landed); in the exchange-only mode `K_SF[P^α − P^β] = F^α − F^β` fails by
  design (the transverse `W` is absent), and the exact statement gated there is
  `A⁺_ex X_G = (31.6) − C_{v'}ᵀ(F^α_spin − F^β_spin)C_{o'}`.
- **Toy CI** (ported from the scratch toys): a pluggable `SfKernel` built from a
  random two-body operator with only the kernel's symmetries; the MRSF matvec must
  reproduce (a) the brute-force determinant CI `A⁺`, `U` elementwise and (b) per the coupling decision,
  either Chakraborty et al. Eqs. (11)–(13) built independently from the integrals, or
  the union-space CI per `Θ` sector — to 1e-12. Run at two sizes, `(C,O,V) = (2,2,2)`
  and `(3,2,4)` (review point 4: the minimal size can hide accidental index
  coincidences).
- **External anchor for the coupling decision (i)** (review point 2 — (b)(i) above compares one reading of
  the paper with itself, so a misreading would enter both sides): after MRSF-TDA, run an
  independent MRSF implementation (OpenQP, open source) with 100 % HF exchange on a
  small minimal-basis molecule, feed the same molecule's real ERIs and ROHF orbitals
  (e.g. from PySCF) into the pluggable `SfKernel` as a true two-body operator, and
  compare the excitation energies. Needs: OpenQP accepting HF-only MRSF (to be
  confirmed), and approval for the two downloads.
- Solver / invariance: Davidson = dense 1e-10; C-C / O-O / V-V rotations 1e-10.
- Reported cases: H₂ dissociation, twisted ethylene (S0/T1/S1 topology).
- Gradient: Richardson of MRSF energies; Hessian: `ω^b = Xᵀ A^b X` vs the gradient
  ≤ 1e-9; full Hessian vs FD of the analytic gradient, asymmetry ~1e-11, sum rules.

#### 31.R Review (folded in)

Verified by hand in the review: 31.2 (gradient blocks, multipliers), 31.3 (the
symmetry class of the four-index reading), 31.4 (the four shared determinants with
signs; C→V `⟨Ŝ²⟩ = 2` both ways), 31.5 (`A⁺`, the matvec form, `U` symmetry, channel
dimensions; the √2 derived analytically: a paired state is `(|+⟩ ∓ |−⟩)/√2` while the
O→O state is a `Θ` eigenstate, so inside one sector both references' contributions
add to `√2·a`), 31.6, 31.9's one-body part. Fixed: point 1 (31.3), 3 (31.7), 5
(31.9), 6 (31.13); added: 2 and 4 (31.13). Citation: the review reports a
peer-reviewed version (J. Chem. Phys. 165, 104101, 2026) of the Chakraborty et al.
preprint, doi:10.1063/5.0340840; not verified here — the equation numbers above are those of preprint v2 and
are to be checked against the published version when it is at hand (it is not
available here); every citation of an equation number in this section is to v2. Future
option (review point 7, not verified here): a 2026 preprint adds the missing C→V
configurations to MRSF-TDDFT; recorded as an alternative for 31.4's C→V channel.

#### 31.D Decisions

- **the coupling decision → (i) by default, (ii) selectable**: the published MRSF (Eq. (11), the `A⁺`
  projection) is the default; the union-space CI coupling (`√2`) is an option
  (`--mrsf-coupling mrsf|ci`, Python `coupling=`). The toy gate checks both: (i) equals
  Chakraborty et al. Eqs. (11)–(13) built independently from the integrals, (ii) equals
  the brute-force determinant CI per `Θ` sector.
- **the transition-density decision → added after MRSF-TDA**: MRSF state-to-state transition densities (bilinear in the
  amplitudes of both states), transition dipoles and oscillator strengths S0→Sn in the
  energy table (MRSF transition dipoles).

### 32. The dynamic polarizability of a complex spinor reference, the one exchange convention of the magneto-optical response, and the spinor dynamic polarizability oracle (serves design §13 "MOKE / Faraday", the spinor dynamic polarizability; built on §15, §33.7 and the spin-orbit coupling in the spinor Fock spinor SCF; written before the code)

#### 32.1 The object

On a spinor reference (the `2n` complex pencil of §15.5, with `H_SO` in its Fock for spin-orbit coupling in the spinor Fock) the
frequency-dependent polarizability is a complex 3×3 tensor

    α_ab(ω) = −∂²Q/∂F_a(−ω)∂F_b(ω) = −Tr[ (h_a ⊗ 1₂) δP^b(ω) ],                              (32.1)

`h_a` the g-xTB field-coupling operator per unit field (`GeneratedSccPotential::field_coupling_fock`,
the operator of every other `α(ω)` of the crate), `δP^b(ω)` the `e^{−iωt}` component of the first-order
spinor density in the field `F_b e^{−iωt} + F_b* e^{iωt}`. Its antisymmetric part

    α^A_ab(ω) := ½[ α_ab(ω) − α_ba(ω) ]                                                        (32.2)

is the Faraday / Kerr tensor at finite spin–orbit strength (nonperturbative in `ζ`), and the magneto-optical response (33.17)
is its slope: with `H_SO → s·H_SO` and the magnetization along `k`,

    α^A_ab(ω; s) = i s α^{MO}_{ab,k}(ω) + O(s²).                                               (32.3)

(32.3) is the acceptance condition the magneto-optical response named (33.7.5 item 4). The spinor dynamic polarizability builds (i) the spinor orbitals on
the SCF result, (ii) the linear response of a complex spinor state at real `ω`, (iii) its resonance
guard, (iv) the oracle.

#### 32.2 The stored spinor orbitals

`F C = (S ⊗ 1₂) C ε`; `C` is `2n × 2n` complex with SPIN-MAJOR rows `I = σn + μ` and one column per
level in the ascending order of `orbital_energies`; `C†(S ⊗ 1₂)C = 1`. The occupied set `O` is the
Aufbau prefix (`SpinorOccupation::Aufbau`), or, for `FixedSz`, the `N_α` lowest α and `N_β` lowest β
columns of `C = diag(C^α, C^β)`, merged by the same stable sort that orders `orbital_energies` (so
column `j` belongs to `orbital_energies[j]` on both routes). These are the orbitals of the final
diagonalization, of `F[P_final]`, the object that also defines `orbital_energies`; `P = C_O C_O†`,
`C†FC = diag(ε)` and the metric identity are asserted, not assumed.

#### 32.3 One exchange convention: the functional reads the AO-symmetric part of every spin block

Per spin block, the plain AO transposition projector

    Π_s : X^{στ} ↦ ½( X^{στ} + (X^{στ})ᵀ )          (no conjugation, no spin transpose)         (32.4)

is complex-linear; it is the orthogonal projector of the Frobenius product `Re Tr(X†Y)` (hence
self-adjoint); it maps a Hermitian spinor matrix to a Hermitian one (`((Π_sX)^{αβ})† = (Π_sX)^{βα}`
when `(X^{αβ})† = X^{βα}`); it commutes with global SU(2) spin rotations (it touches AO indices only)
and with time reversal (entrywise conjugation times `iσ_y`); on a real symmetric collinear density it is
the identity. The magneto-optical model functional is

    E_TD[P] := E[Π_s P],      F_TD[P] = Π_s F[Π_s P],      K_TD(P) = Π_s K(Π_s P) Π_s,           (32.5)

`E` the covariant spinor functional ((15.13), (15.27) and the charge terms of `n`), `F` and `K` its
gradient and Hessian (chain rule through a self-adjoint linear map). Why this convention, and not
"`K₁` switched on for the collinear side":

(a) **It is the crate's TD convention.** On a real reference the AO-antisymmetric part of a first-order
density is exactly its odd half `C(D | −Dᵀ)Cᵀ` (33.18), and `K_TD` annihilates it: `A − B = Δ`, the
convention of `α(ω)`, `β(ω)`, `γ(ω)` and the magneto-optical response (33.7.4), now written as a property of one functional
instead of a kernel. The other choice, `K_anti = −2K₁` (15.32) on the collinear side, would turn
The magneto-optical response into `D = ω(Δ + K_anti)⁻¹Z` with a solve in its odd sector, and would change the collinear UHF
`α(ω)` the `ζ = 0` gate is stated against (`response::rpa` holds `A − B = Δ` by default): four shipped dynamic properties and a second exchange Hamiltonian in the dynamic
response.

(b) **The convention must govern the reference, not only the response kernel.** the magneto-optical response carries `λ` as
the Hellmann–Feynman index (33.16). By the interchange theorem its value is `d/dλ` of `α^A` in a model
whose static response to the imaginary operator `H_SO` sees the same odd-sector Hessian as its TD
response, namely `Δ` (no kernel). The shipped spin-orbit coupling in the spinor Fock spinor SCF minimizes `E` itself, and `E`'s
exchange acts on the imaginary antisymmetric part of `P^{σσ}` by (15.32) (restated as (32.19)),
`K^{NC}[iA] = −2iK₁[A] ≠ 0`:
its first-order SOC density solves `(Δ + K_odd)U = −h` where the magneto-optical response's (by interchange) solves
`ΔU = −h`. Putting `Π_s` into the response kernel alone would leave that `O(ζ)` difference inside
the oracle, which would then measure `K_odd` instead of testing the magneto-optical response. So the spinor dynamic polarizability reference is the
spinor SCF of `E_TD + s·H_SO` (a functional selector on the spinor SCF,
`SpinorFunctional::SymmetricPart`), and the response kernel is `K_TD` at that reference: one
functional for both. The response refuses a reference converged on `E` unless its density is
AO-symmetric (there `E_TD = E` and the two references coincide), because `K_TD` is then not the
Hessian of the functional that made the reference: `Λ` of 32.4 would not be an orbital Hessian of any
stationary point and the inertia guard of 32.5 would certify nothing. The size of what (b) removes is
Measured and reported (32.7 gate 7).

(c) **Exact reductions.** On a real symmetric collinear `P`, `Π_s P = P`, the collinear Fock is
already exactly symmetric (`symmetrize()`), and `½(x + x) = x` in IEEE-754: the `E_TD` spinor SCF is
bit-identical to the `E` spinor SCF there, hence to the UHF driver wherever design §9.3 gate (i) holds.

(d) **First order in `ζ` is the magneto-optical response exactly.** Take the magnetization along `z` and split
`H_SO = ζ L_zS_z + H_SO^⊥`. `H_SO^⊥` carries U(1)_z charge ±1; the `ζ = 0` reference is invariant under
spin rotations about `z` and `h ⊗ 1₂` is neutral, so `H_SO^⊥` enters `α` only in pairs, at `O(ζ²)`.
`ζL_zS_z` is imaginary antisymmetric in each spin block, so its first-order density on the real
reference, `δP^ζ`, is imaginary antisymmetric per block: `Π_s δP^ζ = 0`, and `K_TD` — which depends on
the reference only through `Π_s P` — is unchanged at first order. What changes at first order is the
orbitals, through the uncoupled response `ΔU = −h` (`K_TD` annihilates `δP^ζ`); the orbital energies
move only at `O(ζ²)`, because `⟨i|L_z|i⟩ = 0` for real orbitals (`L_z` is imaginary antisymmetric, 32.8).
The uncoupled `U` is exactly the object whose adjoint the magneto-optical response's (33.24) solves (restated as (32.21)); and
the odd-sector statements of 33.7.3 (`K[𝒜] = 0`, `g[S, 𝒜] = 0`) are identities of `E_TD`
(`g_TD = Π_s g(Π_s·, Π_s·)`). Hence (32.3) holds with the magneto-optical response's `α^{MO}` exactly — an identity to be met to
the Richardson remainder, not a model comparison.

#### 32.4 The linear response at real `ω`

In the MO frame of 32.2 (`δP_MO = C†(S⊗1₂) δP (S⊗1₂)C`, `F_MO = C†FC`), the first-order TD equation
`i∂_tP = [F, P]` with `F(t) = F_TD[P(t)] + s·H_SO + (h_b ⊗ 1₂)(F_b e^{−iωt} + F_b* e^{iωt})` and
`P(t) = P + δP e^{−iωt} + δP† e^{iωt}` reads, at `e^{−iωt}`,

    ω δP = [ε, δP] + [W, n],      W := Ṽ_b + K^ℂ_TD[δP],      Ṽ_b := C†(h_b ⊗ 1₂)C,            (32.6)

`n = diag(1_O, 0_V)`. Idempotency keeps `δP_oo = δP_vv = 0` at first order; with `X_ai := δP_ai`,
`Y_ai := δP_ia` (so `δP_AO = C_V X C_O† + C_O Yᵀ C_V†`) the `vo` and `ov` rows are

    (Δ − ω) X + W_vo = 0,        (Δ + ω) Y + (W_ov)ᵀ = 0,        Δ_ai = ε_a − ε_i.                (32.7)

`K_TD` is real-linear on Hermitian densities. The Hermitian `δP e^{−iωt} + δP† e^{iωt} = 2H₁cos ωt +
2H₂ sin ωt` (`H₁ = ½(δP + δP†)`, `H₂ = (δP − δP†)/2i`) gives a TD Fock whose `e^{−iωt}` component is

    K^ℂ_TD[δP] := K_TD[H₁] + i K_TD[H₂],          K^ℂ_TD[M†] = K^ℂ_TD[M]†.                       (32.8)

With `(Ṽ_b)_ia = conj((Ṽ_b)_ai)` the system and the observable are

    (Λ − ωΔ_m)(X; Y) = −(Ṽ_b,vo ; Ṽ_b,vo*),    Λ(X; Y) := ( ΔX + [K^ℂ_TD δP]_vo ; ΔY + ([K^ℂ_TD δP]_ov)ᵀ ),
    Δ_m := diag(1, −1),                                                                          (32.9)

    α_ab(ω) = −Σ_ai [ conj(Ṽ^a_ai) X^b_ai + Ṽ^a_ai Y^b_ai ].                                    (32.10)

**Λ is Hermitian.** `⟨v₁, Λv₂⟩ = ⟨X₁, ΔX₂⟩ + ⟨Y₁, ΔY₂⟩ + Tr(δP₁† K^ℂ_TD[δP₂])` (the `ov` row gives
`Σ conj(Y₁)_ai [K^ℂ δP₂]_ia = Tr(C_V Y₁* C_O† K^ℂ δP₂)`), and the complex-linear extension of a
real-linear map that is symmetric for `Tr(H K[H'])` on Hermitian arguments satisfies
`Tr(M† K^ℂ[N]) = Tr(K^ℂ[M]† N)` for all complex `M, N` (expand `M = H₁ + iH₂`, `N = G₁ + iG₂`).
`K_TD` is such a map because it is the Hessian of the real functional `E_TD`.

**Identities of the formulation** (gated as checks on the solve and the assembly):

    α_ab(ω)* = α_ba(ω)  ⟹  Re α^A_ab(ω) = 0 EXACTLY at every real non-resonant ω;               (32.11)
    (X, Y) solves (32.9) at ω  ⟹  (Y*, X*) solves it at −ω  ⟹  α(−ω) = α(ω)*,  α^A(−ω) = −α^A(ω).   (32.12)

(32.11) follows from the Hermitian `Λ − ωΔ_m` and real `ω`, above or below any root; (32.12) from
`δP → δP†` and (32.8). At `ζ = 0` (real collinear reference) `K^ℂ_TD` on a spin-diagonal `δP` is the
UCPHF kernel per channel, the spin-flip block decouples from `h ⊗ 1₂`, and (32.9) is the paired
Casida system of the collinear `α(ω)` solved for `X, Y` instead of the contracted `Z = (X + Y)/2`:
the same numbers.

#### 32.5 `Λ − ωΔ_m` is not positive definite on a magnetized reference: the precession pair, the solver, the guard

For `Λ` positive definite, Williamson's theorem gives `V` with `V†ΛV = diag(ω_n, ω_n)` and
`V†Δ_mV = diag(1, −1)`, so by Sylvester's law

    #(negative eigenvalues of Λ − ωΔ_m) = #{ n : 0 < ω_n < |ω| }      (Λ ≻ 0).                   (32.13)

`E_TD` is SU(2) invariant, so on a magnetized reference the rigid spin rotations `J = S_x, S_y` are
zero modes of `Λ` at `ζ = 0`: `v_J = (x, x*)`, `x = −i J̃_vo`, `J̃ := C†(S ⊗ 1₂)(J ⊗ 1_AO)C`. Each has
zero `Δ_m`-norm, and `v_x†Δ_mv_y = 2i Im(x_x†x_y) ∝ ⟨S_z⟩ ≠ 0`: together they are one symplectic pair,
the `ΔM_S = −1` precession root at `ω_p = 0`. For `ζ ≠ 0` the spin-only rotation is no longer a
symmetry and the rigid-rotation curvature is the magnetic anisotropy, `O(ζ²)` (the first-order term
`Tr(H_SO R_θ P₀ R_θ†)` vanishes identically for a real `P₀`: `Tr_AO(L_k M) = 0` for real symmetric `M`,
the quenched `⟨L⟩`), so `ω_p = O(ζ²)`. Hence, with `ω₁'` the lowest root other than the precession pair
(every root counts here, including the dark spin-flip roots of the `ζ = 0` reference, which acquire
`O(ζ)` dipole strength and are poles of `α` for `ζ ≠ 0` — "lowest" is not "lowest optically active"):

    on a magnetized spinor reference Λ − ωΔ_m is Hermitian and INDEFINITE, with exactly n_p = 1
    negative eigenvalue for |ω_p| ≪ |ω| < ω₁';  n_p = 0 on a Kramers-unpolarized reference.      (32.14)

**How rigorous (32.14) is.** (32.13) presumes `Λ ≻ 0`. At `ζ = 0`, `Λv_J = 0` exactly, so `Λ` is block
diagonal between the span of the pair and its `Δ_m`-orthogonal complement `W`; if `Λ_W ≻ 0` —
stability of the non-precession sector — Sylvester applies on `W`, the pair's 2×2 block (zero `Λ`,
off-diagonal `Δ_m`) contributes exactly one negative eigenvalue of `−ωΔ_m` for every `ω ≠ 0`, and
(32.14) is exact. For `ζ ≠ 0` the pair couples to `W` at `O(ζ)` and its own `Λ` block is `O(ζ²)`; when
the anisotropy makes the magnetization direction a saddle that block is indefinite, and "the `−ωΔ_m`
term dominates, exactly one negative eigenvalue" is then an approximation valid for `|ω| ≫ |ω_p|` —
operationally sufficient, and measured (32.7 gate 6), not assumed. The guard below errs on the
conservative side: a negative direction of `Λ_W` (an instability outside the precession sector) would
add negative eigenvalues of `Λ − ωΔ_m` already as `ω → 0`, and is rejected.

The premise "positive definite for `|ω| < ω₁`" holds only with `ω₁ = ω_p ≈ 0`. At `ζ = 0` the pair
lives in the spin-flip block, which `h ⊗ 1₂` does not drive: that is why the collinear UHF `α(ω)`
(spin-conserving block only) is positive definite below its `ω₁` and uses CG.

**The pair's contribution to `α`.** Its transition density is `−i[J̃, n]` plus relaxation. The rigid
part carries no charge (`Tr_spin [J, P] = 0` identically). The relaxation carries charge only at
`O(ζ²)`, for the reason of 32.3(d) applied to every direction `m̂`: the `O(ζ)` SOC density of a
reference magnetized along `m̂` is either imaginary antisymmetric per spin block (`ζL_m̂S_m̂`) or
spin-flip (`H_SO^⊥`), and neither carries charge. (Writing the charge density of the relaxed state as
`n(m̂) = n₀ + m̂ᵀAm̂` — even in `m̂` by time reversal — does not by itself make `dn/dθ|₀ = 2A_{m̂⊥}`
vanish; it is small because `A = O(ζ²)`, which is the statement just made.) So the transition dipole is
`d = ζ²d₂ + ζ³d₃ + …`, and the contribution to `α^A` is `O(ζ⁴/ω)` for `|ω| ≫ |ω_p|`, even in `ζ` at
leading order; the `ζ⁵` cross term is odd, but enters `D(s)` (32.17) at `O(s⁴)`, inside the Richardson
remainder. It is a measured bound in the `O(ω)` gate.

**Solver.** Preconditioned MINRES (Paige–Saunders) on the Hermitian indefinite (32.9), with the SPD
diagonal preconditioner taken from the signed diagonal of `Λ − ωΔ_m` without the kernel,
`M = diag(|Δ − ω|, |Δ + ω|)` (the `X` block `Δ − ω`, the `Y` block `Δ + ω`: for `ω < 0` the `X` block
is `Δ + |ω|`), positive whenever `|ω| < min Δ`. CG is not used: its step divides by
`⟨p, (Λ − ωΔ_m)p⟩`, which an indefinite operator does not keep away from zero. One product with `Λ` is
two Hermitian kernel applications (32.8). The stopping rule is the true relative residual
`‖b − (Λ − ωΔ_m)x‖/‖b‖` of the crate's response-solver configuration; an unconverged solve is reported,
never hidden (design §2.2).

**Resonance guard** (replacing the lowest-root test of the collinear `α(ω)`). `n_p` is read off the
reference: `1` if the total magnetization `|Σ_l m⃗_l| ≥ ½`, `0` if every shell moment vanishes (a
Kramers-unpolarized state); anything else — local moments without a net spin — is refused, its
Goldstone inertia not being derived here. With `w` the near-resonance window, a request is refused
unless `max|ω| + w < min Δ` (the window is inside the refusal, so the Davidson preconditioner
`diag(Δ − (max|ω| + w), Δ + (max|ω| + w))` keeps its sign), and the lowest `n_p + 1` eigenvalues of the
Hermitian `Λ − (max|ω| + w)Δ_m` are computed by block Davidson with that preconditioner, the rigid
rotations `v_J` seeding the subspace (the precession direction is not diagonal-dominant); the request is
admissible iff exactly `n_p` of them are negative and the `(n_p + 1)`-th is positive. Under
`Λ_W ≻ 0`, (32.13)–(32.14) turn this into the certificate that no root other than the precession pair
lies in `(0, max|ω| + w]` — the collinear route's statement, now made on an operator whose lowest
eigenvalue is legitimately negative. One certificate at the largest `|ω|` covers every smaller one.

**The precession root is a root too (added, after the first `O(ω)` gate run).** The
certificate above exempts the precession pair, which is right at optical `ω` but not near `ω_p`:
there the formulation's `α` has a genuine pole (for `S = ½` a mean-field artifact — Kramers forbids
the dipole strength in the exact theory — for `S ≥ 1` the analogue of an electric-dipole spin
resonance). Measured on the water cation at `ζ_O = 2e-2`: `ω_p = 2.06e-3` Eh (Rayleigh–Ritz), and
`Im α^A/ω` at `ω = 0.02, 0.01, 0.005` read `−0.13767, −0.13517, −0.13574` — not monotonic, a
Richardson "ratio" of `−4.42`, the pole seen from `ω = 2.4 ω_p`; at the magneto-optical response value
`ζ_O = 2e-3` (`ω_p ≈ 2e-5`) the same ladder is analytic. The crate's rule for every other root
therefore applies to this one: a nonzero `|ω|` is admissible only at least `w` above `ω_p`. The
Rayleigh–Ritz `ω_p` is not accurate enough to decide that (its relaxation error is `O(ζ²)`, the order
of `ω_p` itself), so it is certified the same way as the others: `Λ − (min|ω| − w)Δ_m`, `min` over
the nonzero requested `|ω|`, must still show exactly `n_p` negative eigenvalues — by (32.13)–(32.14)
the precession root then lies below `min|ω| − w`. A request with `0 < |ω| ≤ w` cannot be so
certified and is refused, naming the precession root (the window is a caller option; lowering it is an
explicit acceptance of the proximity). `ω = 0` is exempt: the static response is a minimization, the
soft mode contributes `O(d²/ω_p) = O(ζ²)`, and at `ζ = 0` it is exactly the collinear static `α`.

#### 32.6 The kernel at the reference, exactly (no finite differences)

For Hermitian `δ` and `P_b := Π_s P`:

    K(P_b)[δ] = δ_στ K_ch(n_b)[δn] + DF_x(P_b)[δ] + F_spin[δ],          δn := Re Tr_spin δ,        (32.15)

(i) `K_ch`: every family of the non-exchange charge Fock (γ2, γ3 two-body and on-site, γ4, the
first-order on-site term, repulsion, AES, ALPB, D4) — `cpscf_analytic_kernel_apply` with the exchange
sector off, because the `−K[n] − resp[n]` of the covariant Fock cancels the restricted exchange inside
`F^charge[n]` exactly as in step (1) of the UCPHF kernel — evaluated with the reference's shell and
atomic charges `q(n_b)` in the state slots those families read (nothing else of the state enters them);
(ii) the exchange `F_x[P] = K^{NC}_{q(P)}[P] + δ_στ resp^{NC}_{q(P)}[P]`: at fixed `q` the Fock part
`K^{NC}_q[P]` is homogeneous linear in `P` and `resp^{NC}_q[P]` is homogeneous quadratic in `P` — the
stage map (15.9) contains no `P`-independent term, so `E_x^{NC}` (15.13) is a homogeneous quadratic
form, `K^{NC}` (15.15) its homogeneous linear gradient, and `resp^{NC}` (§15.3(f)) a fixed linear map of
the `λ`/`ri` adjoints of that quadratic form; both are affine in `q` (the structure step (2) of the
UCPHF kernel uses, (32.20)). Homogeneity is what makes the identities below exact — a constant `c` or a
linear `L[P]` inside `resp` would turn the polarization into `2B(P_b, δ) − c` and lose `L[δ]` — so it is
not assumed: `K^{NC}_q[tP] = tK^{NC}_q[P]`, `resp_q[tP] = t²resp_q[P]` and the vanishing second
difference in `q` are measured on the spinor reference (32.7 gate 1). Then

    DF_x(P_b)[δ] = K^{NC}_{q_b}[δ] + ( K^{NC}_{q_b+δq}[P_b] − K^{NC}_{q_b}[P_b] )
                 + δ_στ { resp_{q_b}[P_b + δ] − resp_{q_b}[P_b] − resp_{q_b}[δ] + resp_{q_b+δq}[P_b] − resp_{q_b}[P_b] }   (32.16)

is exact algebra (polarization identity plus affinity), `δq` the shell-charge response of `δn`;
(iii) `F_spin` (15.28) is linear and homogeneous in `P`. Then `K_TD[δ] = Π_s K(P_b)[Π_s δ]`. Cost:
three exchange evaluations per Hermitian application beside the cached `(q_b, P_b)` one — `(q_b, δ)`,
`(q_b, P_b + δ)`, `(q_b + δq, P_b)` — which suffices because one evaluation
(`spin::noncollinear::noncollinear_exchange`) returns the two parts separately (`fock = K^{NC}_q[P]`,
`lambda_response_fock = resp^{NC}_q[P]`), so `resp_{q_b}[δ]` and `K^{NC}_{q_b}[δ]` both come out of the
`(q_b, δ)` evaluation; two applications per product with `Λ`.

#### 32.7 The oracle and the gates

The oracle, with the magnetization along the `C₂` axis of the water cation (a symmetry-stationary
direction, so the spinor SCF at `±s` stays on it):

    D(s) := Im[ α^A_ab(ω; s) − α^A_ab(ω; −s) ] / (2s) = α^{MO}_{ab,z}(ω) + c₂ s² + O(s⁴),           (32.17)

the central difference cancelling every even power of `s` in `α^A(s)` (so `D` holds only even powers
of `s`), and with them the leading, even-in-`ζ` precession term. Gate:
`(D(1) − D(½)) / (D(½) − D(¼)) ∈ [3.5, 4.5]`, and the extrapolate `D(¼) + (D(¼) − D(½))/3` equals
The magneto-optical response on the same state within the Richardson remainder.

1. **Kernel.** (k1) collinear real reference, spin-diagonal real symmetric `δ`: `K_TD` equals
   `ucphf_analytic_kernel_apply` per channel; (k2) at the non-collinear complex SOC reference, `K_TD[δ]`
   against the Richardson central difference of `F_TD` (32.5) (test-side FD at a general point, not a
   symmetric one); (k3) self-adjointness, measured; (k4) the premises of (32.16): homogeneity of
   `K^{NC}_q` (degree 1) and `resp_q` (degree 2) in `P`, and a vanishing second difference in `q`,
   measured on the spinor reference density.
2. **Orbitals.** `C_O C_O† = P`, `C†FC = diag(ε)`, `C†(S ⊗ 1₂)C = 1`, on both eigen routes.
3. **`ζ = 0`.** The spinor `α(ω)` equals the collinear UHF `α(ω)` (`dynamic_polarizability`), and
   `Im α = 0`.
4. **Identities.** `Re α^A = 0` (32.11); `α(−ω) = α(ω)*` from two independent solves (32.12).
5. **The `O(ω)` law.** `α^A/ω` on `ω, ω/2, ω/4`, Richardson ratio in `[3.5, 4.5]`, at a `ζ` whose
   precession root lies far below the ladder (the magneto-optical response value `ζ_O = 2e-3`, `ω_p ≈ 2e-5`, the window
   lowered to `1e-3` so that `ω/4 = 5e-3` is admissible); with the default window the precession
   certificate refuses the `ζ_O = 2e-2` ladder at `ω = 0.01` (`ω_p + w ≈ 0.012`), by name.
6. **The inertia premise.** At `ω = 0.02` Eh on the magnetized reference the lowest eigenvalue of
   `Λ − ωΔ_m` is negative and the second positive, and the rigid-rotation Rayleigh–Ritz `ω_p` on
   `span{v_x, v_y}` scales as `s²` (ratio 4 on halving `s`): (32.14) measured, not assumed.
7. **The oracle** (32.17), with the measured size of convention (b): the same `D(s)` with the
   references converged on `E` (the spin-orbit coupling in the spinor Fock functional; a test-only entry, since the public one refuses
   such a reference), reported beside it — its distance from the magneto-optical response is what (b) removes.

#### 32.8 Forms used above, restated so that §32 can be checked on its own

**The stage map and the covariant exchange** (§15.2). With `T1 = S·P`, `K1 = ½S·P·S` and the Hadamard
families of (15.9) (MFX `G`, BOCORR `κ`, OFX `λ(q)`, RI `ri(q)`), `stage[P] = Kbase + (P2 + ½S·P3)·S` is
linear and homogeneous in `P` at fixed kernels and C-linear on complex `P` (no conjugation);
`stage^⋆` is its trace adjoint, `tr(A·stage[B]) = tr(stage^⋆[A]·B)`, and

    E_x^{NC}[P] = −⅛ Σ_{στ} tr( P^{στ} stage[P^{τσ}] + P^{στ} (stage[P^{στ}])† ),
    K^{NC}[X]   = −⅛ ( stage[X] + stage^⋆[X] + (stage[X†])† + (stage^⋆[X†])† ),     F_x^{στ} = K^{NC}[P^{στ}].   (32.18)

On a spin-diagonal imaginary antisymmetric perturbation `X = iA` (`A` real, `Aᵀ = −A`) one has
`(iA)† = iA`, `stage[iA] = i·stage[A]` and `(i·stage[A])† = −i·stage[A]ᵀ`, so

    K^{NC}[iA] = −(i/4) [ Anti(stage[A]) + Anti(stage^⋆[A]) ],       Anti(Y) := ½(Y − Yᵀ),          (32.19)

which is (15.32) without the `K₁` shorthand (`K₁[D] := −⅛(stage[D] + stage^⋆[D])ᵀ`, the Frobenius
gradient of `response::kernel`; (32.19) `= 2iK₁[A]ᵀ = −2iK₁[A]` when `K₁[A]` is antisymmetric). It
does not vanish in general — it is the anti-Hermitian exchange `K_anti` of the static magnetic sector
(design §8.2) — and its effect on the oracle is what gate 7 measures. Under `E_TD` the same
perturbation meets `Π_s(iA) = 0` first.

The magneto-optical response (§33.7) in the conventions §32 shares. Both sections define
`α_ab(ω) = −∂²Q/∂F_a(−ω)∂F_b(ω)` (quasienergy `Q`, complex amplitudes, `F(−ω) = F(ω)*`). Since
`∂Q/∂F_a(−ω) = Tr[(h_a ⊗ 1₂) δP(ω)]` (Hellmann–Feynman for `Q`: the `e^{−iωt}` component of `⟨h_a⟩`),
(32.10) is that derivative. The magneto-optical response defines its tensor by (the defining line of `spin::magneto_optical`;
(33.15)–(33.17))

    ½[ α_ab(ω) − α_ba(ω) ] = i α^{MO}_{ab,k}(ω) λ_k + O(λ²),       H_SO → λH_SO, magnetization along k,   (32.20)

so the `i` of (32.3) is the `i` of (32.20) and nothing else: the oracle compares `D(s)` with `α^{MO}` as
computed, with no sign fitted. Its value is (33.17), `α^{MO}_{ab,k} = −Σ_σ s_σ Tr(Λ^k A^{(ab),σ})` with
`(∂H_SO/∂λ)_{σσ,k} = s_σ iΛ^k` (`Λ^k` real antisymmetric — hence `h = s_σ iζΛ^z` imaginary antisymmetric
and `⟨i|L_z|i⟩ = 0` on real orbitals — `s_α = +1`, `s_β = −1`), and `A^{(ab),σ}` the antisymmetric DC
second-order density built from `Z = (X+Y)/2`, `D = (X−Y)/2 = ωΔ⁻¹Z` (33.18) and the odd-sector
`vo` equation (33.24)

    (ε_a − ε_i) U_{−,ai} = −[𝔉^a_vv D_b − 𝔉^b_vv D_a]_ai + [D_b 𝔉^a_oo − D_a 𝔉^b_oo]_ai ,            (32.21)

whose left side is `Δ` alone — no kernel in the odd sector. By interchange,
`Tr(h^λ U_−) = Tr((Δ⁻¹h^λ)·RHS)`: The magneto-optical response's implicit static SOC response is the uncoupled `Δ⁻¹h`, the
property 32.3(b) and (d) rest on.

**The kernels reused** (`hessian::cpscf`, `hessian::cpscf_uhf`). The UCPHF kernel of a collinear state is

    (1) K_common[δP_tot] = cpscf_analytic_kernel_apply(state, potential, options{include_ofx = false}, δP_tot)
                         = the γ2, γ3 (two-body and on-site; read q), γ4 (reads q), first-order on-site
                           (reads q, q_A), repulsion, AES, ALPB (reads q_A) and D4 (reads q_A) kernels,
                           i.e. ∂F^charge_{no-x}/∂n;
    (2) the per-spin exchange swap by the identities of (32.16) on unified_exchange_components(P^σ, q);
    (3) the spin channel W_spin on δP_α − δP_β.                                                    (32.22)

`F^charge[n] = F^charge_{no-x}[n] + K[n] + resp[n]`, where `K[n] + resp[n]` is
`unified_exchange_components(n, q(n))`, which the covariant Fock subtracts (`−K[n] − resp[n]`, §15.2):
that is why step (1) with the exchange off is the charge part of (32.15). §32 uses (1) unchanged except
that its `q`-reading families read the reference's `q(n_b)`, `q_A(n_b)` (the state slots
`charge_shell_charges` and `atomic_charges`, rebuilt from `n_b` by the potential's own charge map);
it replaces (2) by (32.16) on the covariant exchange, which reduces to (2) collinearly ((15.16)), and
(3) by (15.28), which reduces to (3) collinearly ((15.30)). Gate (k1) checks the whole reduction at
round-off.

### 33. The Cotton–Mouton hypermagnetizability `η(B,B,F,F)`: which terms survive with two imaginary legs, the mixed pair `U^{(BF)}`, and the stages; the collinear open shell, the magnetoelectric and the magneto-optical responses built on the same objects (serves design §13 "Cotton–Mouton", "MOKE / Faraday", §8.2 the imaginary response and magnetizability, §4/§5 second-order response/the 2n+1/2n+2 assembly; written before any coding, per §16's rule)

*(Numbering note,.)* This section was written as §21 on the magnetic-wave branch while the main line wrote the post-SCF charge functional as §21. The merge 560c4f0 kept the main line's heading and dropped this one, leaving its subsections headless inside §23 with numbers that collided with §21's. It is now §33, placed after §32; its subsections 21.1–21.4, 21.6, 21.7, 21.8 are 33.1–33.4, 33.5, 33.6, 33.7 and its equations (21.n) are (33.n). No formula text changed.

**Status.** `U^{(BF)}` is implemented (the Cotton-Mouton mixed pair, `magnetic::mixed_pair`,
derivation in §33.3, gates in §33.4) and `η` is a typed refusal at the Cotton-Mouton hypermagnetizability on all three
surfaces (`magnetic::cotton_mouton_hypermagnetizability`, `gxtb_native.cotton_mouton`,
`GxTB.get_cotton_mouton`, `--cotton-mouton`). The prerequisites that are landed: the field second
order `U^{(FF)}` (`response::second_order`, analytic γ), the anti-Hermitian first order `U^B` for closed
And collinear open shells (`magnetic::susceptibility`, the imaginary response and magnetizability), the 2n+2 assembly with Hermitian legs
(`response::assembly_2np2`), and the mixed pair `U^{(BF)}`. What is missing is exactly the
two-imaginary-leg term table below, assembled over both pairings.

**A scoping result that shrinks the Cotton-Mouton hypermagnetizability, stated so it is not re-derived.** `η`'s three pairings of
the leg tuple `(B_α, B_β, F_γ, F_δ)` are `(BB|FF)`, `(B_αF_γ|B_βF_δ)` and `(B_αF_δ|B_βF_γ)`, and
the `2n+2` rule needs one second-order object per pairing, not both members: `pairing_term`
contracts the solved variation `x^{(ij)}` against the two legs of the other member
(`response::assembly_2np2::pairing_term` takes `(variation, leg_k, leg_l)` and never the other
member's solve). Taking the first pairing through its `(F,F)` member therefore needs `U^{(FF)}`,
which exists, and **no `U^{(BB)}` solve is required at all** — an anti-Hermitian × anti-Hermitian
pair would be a third sector with its own normalization derivation, and the Cotton-Mouton hypermagnetizability does not have to do
it. The rows of §33.2 written with `P^{(BB)}` are that pairing expressed through the other
member; §6.3's identity is what lets either be used, and the pairing asymmetry the Cotton-Mouton hypermagnetizability reports is
the measurement of that identity, not an extra solve.

What the Cotton-Mouton hypermagnetizability does still need, and what makes it assembly work rather than a new sector: `η`'s legs
are mixed anti-Hermitian and Hermitian, so `fourth_derivative` — written for four real Hermitian
legs — cannot be called as it stands. The parity rule of §33.2 decides every entry, and the
assembly has to follow that table rather than the generic one.

#### 33.1 Definition and sign conventions

`E(B, F)` is the energy of the pair-midpoint London Hamiltonian of §14 in a uniform electric
field `F`. With `α_γδ(B) = −∂²E/∂F_γ∂F_δ` and `χ_αβ(F) = −∂²E/∂B_α∂B_β`,

    η_{αβγδ} := −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ = ∂²χ_αβ/∂F_γ∂F_δ = ∂²α_γδ/∂B_α∂B_β ,        (33.1)

so the natural end-to-end gate is the F-difference of the analytic `χ` (the χ code exists for
both references) with Richardson arbitration, and the second one is the B-difference of the
analytic `α` — which needs `α` at finite `B`, i.e. the Hermitian CPSCF on the complex finite-`B`
state; that route is not available (the finite-`B` SCF is complex and the CPSCF is real), so
gate one is the only oracle. The isotropic Cotton–Mouton anisotropy is
`Δη = (1/15) Σ_αβ (3 η_{αβαβ} − η_{ααββ})` `[experimental]`; it is a contraction of (33.1) and
adds no new object. Index symmetries to assert (never impose): `η_{αβγδ} = η_{βαγδ} = η_{αβδγ}`
(each is the symmetry of one second derivative) and the Kleinman-type interchange
`∂²χ_αβ/∂F_γ∂F_δ = ∂²α_γδ/∂B_α∂B_β`, which the two orderings of the 2n+2 assembly must satisfy
(the pairing identity of §6.3, here between the `(BB|FF)` and `(BF|BF)` pairings).

**How the field enters the model.** At fixed density the SCC field energy is linear in `F` and
Linear in the effective density: `E_F = Tr(P_eff h^F)`, `h^F = Σ_γ F_γ h^{(γ)}`, with `h^{(γ)}`
the AO matrix of the model dipole operator (the shell-charge map times the shell positions, plus
the AES atomic-dipole map), real symmetric, `P`- and `B`-independent as an AO block. Its only
`B` dependence is through `P_eff = Re(P ∘ Θ̄)` (§14: "Mulliken populations use `S(B)`"). Hence

    ∂E/∂F_γ|_P = Tr(P_eff h^{(γ)}) ,   ∂²E/∂F∂F|_P = 0 ,   ∂E_F/∂P = Θ ∘ h^F-type (phased) ,   (33.2)

and every `F`-derivative of a `P`-independent object beyond the first vanishes.

**Legs.** `a = B_α, b = B_β` anti-Hermitian: `P^{B} = iA^B` (`A` real antisymmetric),
`S^{(B)} = iΣ` (`Σ = θ ∘ S`), `F^{(B)}|_P = iΦ^B` (§8.2, `magnetic::susceptibility`'s
`MagneticOperators`). `c = F_γ, d = F_δ` Hermitian: `P^F` real symmetric, `S^{(F)} = 0`,
`F^{(F)}|_P = h^{(γ)}`. Second-order objects: `P^{(BB)}` real symmetric (the second-order
density of two imaginary legs is real — the product `iŨ^B · iŨ^B`), `P^{(FF)}` real symmetric,
`P^{(BF)} = iA^{(BF)}` imaginary antisymmetric (one imaginary factor), `S^{(BB)} = −θθ ∘ S`
real symmetric, `S^{(BF)} = S^{(FF)} = 0`.

**The parity rule that decides every entry.** At `θ = 0` the model energy depends on `Re P`
Only (every population, moment and the pair-local families are functions of `P_eff = Re P`),
with two exceptions: the direct exchange, which is sesquilinear in `P` and therefore sees
`Im P` at second order (this is the whole content of §8.2 and §15.8), and the OFX `λ(q)`
chain inside it. Consequently a kernel of the pair-local families with an odd number of
imaginary (antisymmetric) legs vanishes identically at `θ = 0`, and a kernel with an even
number of imaginary legs is nonzero only in the exchange family. The `θ`-derivatives are where
the pair-local families re-enter: `(iA)_eff = Re(iA ∘ e^{−iθ}) = A ∘ sin θ = A ∘ θ + O(θ³)`,
so one `B`-derivative turns an imaginary leg into the real symmetric density `A ∘ θ`.

#### 33.2 The term table for `(B_α, B_β, F_γ, F_δ)` (theory §6.1's rows, evaluated)

Notation: `K_pl` the production (real, Hermitian-sector) kernel of the pair-local families,
`g_pl`/`h_pl` its third/fourth-order kernels (`response::fourth_kernel`), `K_x^{anti}[A] :=
Im F_x(S, iA)` the anti-Hermitian exchange kernel (`imaginary_sector_exchange_kernel`),
`DF_x(S)[Δ][D]` the metric-slot derivative of the exchange Fock at density `D` (the
`ExchangeSlots` polarization identity), `λ`-chain = the derivative through the OFX
`λ_s(q_s(P_eff))`. `θ_a := θ^{(α)}` etc.

| row | term | value for `(B,B,F,F)` | survives |
|---|---|---|---|
| Λ=4 | `E^{(BBFF)}_frozen` | `∂²/∂F²|_P = 0` | no |
| Λ=3 | `Tr(F^{(BBF_γ)}_frozen P^{F_δ})` (+γ↔δ) | `F^{(BBF)}|_P = ∂_P Tr(P_eff^{(BB)} h^{(γ)}) = −(θ_αθ_β) ∘ h^{(γ)}`: the field dependence of the Mulliken diamagnetism `Σ_s v_s pop_s^{(BB)}` of §8.1(d) | Yes (2 terms) |
| Λ=3 | `Tr(F^{(BFF)}_frozen P^{B})`, `Tr(F^{(FFB)} P^B)` | `∂²/∂F² = 0` | no |
| Λ=2 | `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩` | `F^{(BB)}_P[D] = −θ_αθ_β ∘ K_pl[D] − K_pl[D ∘ θ_αθ_β] − g_pl[D, P ∘ θ_αθ_β]` (pair-local: differentiate `F_pl(P_eff) ∘ cos θ` twice in `B`, then once in `P`) `+ 2𝔅_x(Σ_α,Σ_β)[D] + 2𝔅_x(S, S^{(αβ)})[D]` (exchange: the metric-slot second derivative of the Fock at `D`) + `λ`-chain | Yes (1 term) |
| Λ=2 | `⟨P^c, F^{(BF)}_P[P^d]⟩` (4 terms), `⟨·, F^{(FF)}_P[·]⟩` | `F^{(BF)}|_P = iθ_α ∘ h^{(γ)}` is `P`-INDEPENDENT; `F^{(FF)} = 0` | no |
| Λ=2 | `Tr(F^{(BB)}_frozen P^{(FF)})` | the real symmetric frozen second-order Fock of `χ` against the field second-order density | Yes (1) |
| Λ=2 | `Tr(F^{(B_αF_γ)}_frozen P^{(B_βF_δ)})` (4 assignments) | `Tr(iΦ^{(BF)} · iA^{(BF)}) = −Σ (θ_α ∘ h^{(γ)}) ∘ A^{(B_βF_δ)}` — real, needs the mixed second-order density | Yes (4) |
| Λ=2 | `Tr(F^{(FF)}_frozen P^{(BB)})` | `F^{(FF)} = 0` | no |
| Λ=1 | `g^{(B_α)}[P^{B_β}, P^F, P^F]` (+α↔β) | `g_pl[A^{B_β} ∘ θ_α, P^{F_γ}, P^{F_δ}]` (the parity rule: one `B`-derivative makes the imaginary leg real) + the exchange `λ`-chain analogue | Yes (2) |
| Λ=1 | `g^{(F)}[…]` | `E` linear in `F`, operator `P`-independent | no |
| Λ=1 | `⟨P^{(FF)}, F^{(B_α)}_P[P^{B_β}]⟩` (+α↔β) | `F^{(B)}_P[iA] = K_pl[A ∘ θ] + Re DF_x(S)[iΣ_α][iA^{B_β}]` — Real symmetric (two imaginary factors) | Yes (2) |
| Λ=1 | `⟨P^{(B_βF_δ)}, F^{(B_α)}_P[P^{F_γ}]⟩` (4 assignments) | `F^{(B)}_P[D] = i(θ_α ∘ K_pl[D] + Im DF_x(S)[iΣ_α][D])`, imaginary antisymmetric, against `iA^{(BF)}` | Yes (4) |
| Λ=1 | `⟨P^{(bc)}, F^{(F)}_P[P^d]⟩` | `F^{(F)}_P = 0` | no |
| Λ=0 | `h[iA^{B_α}, iA^{B_β}, P^F, P^F]` | pair-local: 0 at `θ = 0` (two imaginary legs, `E` depends on `Re P` only); exchange: nonzero only through the `λ`-chain, `(∂²K_x^{anti}/∂λ²)(∂λ/∂q)² q[P^F] q[P^F] + (∂K_x^{anti}/∂λ)(∂²λ/∂q²)(…)` | small, yes |
| Λ=0 | `⟨P^{(FF)}, g[iA^{B_α}, iA^{B_β}]⟩` | pair-local 0; exchange `λ`-chain: `g_x[iA,iA] = (∂E_x^{anti}[A,A]/∂λ_s)(∂λ_s/∂q_s) popmap_s`, real symmetric | small, yes |
| Λ=0 | `⟨P^{(BB)}, g[P^F, P^F]⟩` | the ordinary real third-order kernel on two field densities against the real `P^{(BB)}` | Yes |
| Λ=0 | `⟨P^{(BF)}, g[iA^B, P^F]⟩` (4) | pair-local 0 (one imaginary leg); exchange `λ`-chain `(∂K_x^{anti}[A]/∂λ)(∂λ/∂q) q[P^F]`, imaginary antisymmetric | small, yes |
| Λ=0 | `⟨P^{(BB)}, K[P^{(FF)}]⟩` | the full Hermitian kernel | Yes |
| Λ=0 | `⟨P^{(B_αF_γ)}, K[P^{(B_βF_δ)}]⟩` (2 pairings) | `K` on an imaginary antisymmetric density = `iK_x^{anti}` only (the charge/spin/`λ` sectors are silent, §8.2) | Yes |
| constraint | `−Tr(W^{(FF)} S^{(BB)})` | the field second-order energy-weighted density against the phased `S^{(BB)}`; `S^{(BF)} = S^{(FF)} = 0` remove the rest | Yes |
| constraint | `S^{(B)}` inside `T^{(BF)}`, `T^{(BB)}` | the normalizations of the second-order occupied blocks, below | Yes |

Two remarks the table forces. (i) The `(BF|BF)` pairing and the `(BB|FF)` pairing must give the
same `η` (§6.3's `ρ^{(kl)}(x^{(ij)}) = ρ^{(ij)}(x^{(kl)})`) — that identity is the Kleinman-type
interchange of (33.1), and it is what makes `P^{(BF)}` NON-optional: an assembly that used only
`P^{(BB)}` and `P^{(FF)}` would be the `(BB|FF)` pairing alone and would have to be checked
against the other one. (ii) Every `λ`-chain entry is a derivative of the anti-Hermitian
exchange kernel with respect to the OFX `λ`, which no production kernel publishes; on a
parameter set with the OFX `λ` frozen they vanish, and the first implementation should measure
their size (evaluate `K_x^{anti}` at `λ ± δλ`) before building them.

#### 33.3 The mixed pair `U^{(BF)}`: normalization with `S^{(B)}` present and `S^{(F)}` absent

This subsection is the derivation, written out, because the mixed pair is the one place in the
crate where the second-order normalization does not reduce to §3.1's `U^{(ab)}_oo = -1/2 T^{(ab)}_oo`
with a relabelled `T`. Every step below is stated rather than inferred; the code cites the
numbered results and nothing else.

##### 33.3.0 What "sector" means here, and why a mixed pair is a different object

§3.1 derives, for any two legs `a`, `b`,

    T^{(ab)} := s^{(ab)} + U^{aH}s^b + s^bU^a + U^{bH}s^a + s^aU^b + U^{aH}U^b + U^{bH}U^a ,   (33.3a)
    [U^{(ab)} + U^{(ab)H}]_oo = -T^{(ab)}_oo .                                                (33.3b)

(33.3b) constrains exactly the HERMITIAN part of `U^{(ab)}_oo`. Which real object that is
depends on the sector of the pair, and there are two facts to keep apart:

* `T^{(ab)}` is Hermitian for every pair. Proof: transpose-conjugate (33.3a) term by term,
  using `s^{(ab)H} = s^{(ab)}` and `s^{aH} = s^a` (the metric `S(lambda)` is Hermitian at every
  order in every real parameter, so its MO transform is too, whatever the sector of the leg):
  `(U^{aH}s^b)^H = s^bU^a`, `(s^bU^a)^H = U^{aH}s^b`, `(U^{aH}U^b)^H = U^{bH}U^a`. The seven
  terms map onto each other in pairs and `s^{(ab)}` onto itself, so `T^{(ab)H} = T^{(ab)}`. The
  Hermiticity of `T` is therefore not the thing that changes.
* What changes is the PARAMETRIZATION of `U^{(ab)}`. A perturbation is "Hermitian-sector" when
  its first-order amplitude is real (`U^F` real) and "anti-Hermitian-sector" when it is `i` times
  a real matrix (`U^B = i U~^B`, `U~^B` real) — §8.2. The sector of a product of legs is the
  product of the sectors, because the expansion coefficients multiply: `(B,B)` and `(F,F)` are
  Hermitian-sector pairs and `U^{(BB)}`, `U^{(FF)}` are real; `(B,F)` is an anti-Hermitian-sector
  pair and `U^{(BF)} = i U~^{(BF)}` with `U~^{(BF)}` real.

Now read (33.3b) in each parametrization. For a real `X` (Hermitian sector),
`X + X^H = X + X^T = 2 Sym(X)`: the constraint fixes the symmetric part and the free gauge is the
antisymmetric part (an orthogonal occupied-occupied rotation). For `X = iY` with `Y` real
(anti-Hermitian sector), `X + X^H = iY - iY^T = 2i Anti(Y)`: the constraint fixes the
Antisymmetric part of `Y` and the free gauge is the symmetric part. The constrained and the free
halves swap. That is the whole of the difference, and it is why `U^{(BF)}_oo = -1/2 T^{(BF)}_oo`
written with a complex `T` is true but does not apply here: the production objects are the real `U~` and the
real `T~`, and in those variables the rule reads `Anti(U~_oo) = -1/2 T~_oo`, not
`U~_oo = -1/2 T~_oo`.

##### 33.3.1 The two first-order legs, their metrics, and their gauges

`C(B,F) = C0(1 + U)`, `U(lambda) = sum_a lambda_a U^a + 1/2 sum_ab lambda_a lambda_b U^{(ab)} + ...`
(§3's convention), `s(lambda) = C0^H S(lambda) C0`.

* Magnetic leg. `S(B)` is the London-phased overlap of §14, so `s^B = C0^H S^{(B)} C0 = i Sigma~`
  with `Sigma = theta . S` real antisymmetric (`theta` antisymmetric, `S` symmetric, `.` the
  Hadamard product) and therefore `Sigma~ := C0^T Sigma C0` real antisymmetric as well.
  First-order normalization: `[U^B + U^{BH}]_oo = -s^B_oo` reads `i(U~^B - U~^{BT})_oo = -i Sigma~_oo`,
  i.e. `Anti(U~^B)_oo = -1/2 Sigma~_oo`; the symmetric part is gauged to zero and `U~^B_oo = -1/2 Sigma~_oo`
  (§8.2), which is consistent because `Sigma~_oo` is already antisymmetric.
* Electric leg. `S` does not depend on `F` at all, so `s^F = 0` and `s^{(FF)} = s^{(BF)} = 0`;
  only `s^{(BB)} = C0^T(-theta_a theta_b . S)C0` survives at second order. First-order
  normalization: `[U^F + U^{FT}]_oo = 0`, so `U^F_oo` is antisymmetric and the Hermitian gauge
  choice sets `U^F_oo = 0`.

##### 33.3.2 The second-order normalization, derived

Specialize (33.3a) to `a = B`, `b = F`, substituting `s^F = 0`, `s^{(BF)} = 0`, `U^B = iU~^B`
(so `U^{BH} = -iU~^{BT}`) and `U^F` real (so `U^{FH} = U^{FT}`):

    T^{(BF)} = 0 + U^{BH}(0) + (0)U^B + U^{FT}(i Sigma~) + (i Sigma~)U^F + U^{BH}U^F + U^{FT}U^B
             = i[ U^{FT} Sigma~ + Sigma~ U^F - U~^{BT}U^F + U^{FT}U~^B ] =: i T~^{(BF)} .   (33.3)

`T~^{(BF)}` is real antisymmetric, which has to be checked and not assumed, because it is what
makes (33.3b) solvable in this sector:

    (U^{FT}U~^B)^T = U~^{BT}U^F                   -> the pair (U^{FT}U~^B - U~^{BT}U^F) is antisymmetric,
    (U^{FT}Sigma~)^T = Sigma~^T U^F = -Sigma~ U^F -> the pair (U^{FT}Sigma~ + Sigma~U^F) is antisymmetric.

(The second line is where `Sigma~`'s antisymmetry does the work: for a Hermitian-sector metric the
same two terms would be a symmetric pair, which is the `(a,b)` both-Hermitian case of §3.1.)
Hence `T^{(BF)} = iT~^{(BF)}` is Hermitian, as 33.3.0 said it must be, and (33.3b) with
`U^{(BF)} = iU~^{(BF)}` becomes `2i Anti(U~^{(BF)})_oo = -i T~^{(BF)}_oo`, i.e.

    Anti(U~^{(BF)}_oo) = -1/2 T~^{(BF)}_oo ,
    T~^{(BF)} := U^{FT}U~^B - U~^{BT}U^F + U^{FT}Sigma~ + Sigma~U^F .                        (33.4)

The symmetric part of `U~^{(BF)}_oo` is unconstrained. It is a gauge, not a missing equation:
33.3.3 shows it drops out of `P^{(BF)}` identically, so it is set to zero — the same choice as
`U~^B_oo = -1/2 Sigma~_oo` (§8.2) and `U^{(ab)}_oo = -1/2 T^{(ab)}_oo` (§3.1), read in each
sector's own variables.

For comparison, the same specialization with two magnetic legs gives
`T^{(BB)} = s^{(BB)} + 2i Sigma~ U~^B(-i) + ... = s^{(BB)} + (Sigma~ U~^B + U~^{BT}Sigma~)`-type
terms, every one of them real and symmetric (two imaginary factors), so `(BB)` is back in §3.1's
Hermitian-sector form; that is why `magnetizability` never needs `U^{(BB)}` at all (the
`Tr(F P^{(BB)})` closed form of §8.2 suffices), and it is why the mixed pair is the only new
normalization this observable requires.

##### 33.3.3 The mixed second-order density, and the gauge check

`P(lambda) = C(lambda) f C(lambda)^H = C0[f + Uf + fU^H + UfU^H]C0^H`. The `lambda_B lambda_F`
coefficient is

    P^{(BF)} = C0[ U^{(BF)}f + fU^{(BF)H} + U^B f U^{FH} + U^F f U^{BH} ]C0^T
             = i.C0[ U~^{(BF)}f - fU~^{(BF)T} + U~^B f U^{FT} - U^F f U~^{BT} ]C0^T .        (33.5)

The bracket `M` obeys `M^T = -M`, so `P^{(BF)} = i C0 M C0^T` is `i` times a real antisymmetric
matrix: Hermitian, purely imaginary, traceless. Gauge check: with equal occupations on the
occupied block, `U~^{(BF)}_oo f - f U~^{(BF)T}_oo = n(U~^{(BF)}_oo - U~^{(BF)T}_oo) = 2n Anti(U~^{(BF)}_oo)`,
so only the part (33.4) fixes enters `P^{(BF)}`; the symmetric part is invisible, as claimed.

##### 33.3.4 The response equation

`U~^{(BF)}_vo` is the `F`-derivative of the first-order `B` equation evaluated at finite `F`.
§8.2's magnetic equation is `(eps_a - eps_i)U~^B_ai + [C^T(Phi^B + K_x^anti[A^B] - eps_i Sigma)C]_ai = 0`;
differentiating every `F`-dependent object in it (the orbital energies, the operators, the
kernel argument, and the MO transform itself) gives

    (eps_a - eps_i) U~^{(BF)}_ai = -{ (eps^F_a - eps^F_i) U~^B_ai
        + [C^T( Phi^{(BF)} + Phi^B_P[P^F] + (dK_x^anti/dlambda)(dlambda/dq)q[P^F][A^B]
                + K_x^anti[A^{(BF)}_known] - eps^F_i Sigma )C]_ai
        + [U^{FT}(Phi~^B + K~[A^B] - eps Sigma~) + (Phi~^B + K~[A^B] - Sigma~ eps)U^F]_ai } , (33.6)

with `Phi^{(BF)} = theta_alpha . h^{(gamma)}` (`P`-independent),
`Phi^B_P[D] = theta_alpha . K_pl[D] + Im DF_x(S)[i Sigma_alpha][D]` (the theta-slot pair-local
kernel and the mixed metric/density-slot derivative of the exchange Fock, exact by polarization
because `F_x` is bilinear in `(S,S)` and linear in `P`), `eps^F = diag(C^T(h^{(gamma)} + K[P^F])C)`
the first-order orbital-energy response of the field leg, and `A^{(BF)}_known` the density (33.5)
with `U~^{(BF)}_vo := 0` (the "known part" device of `second_order_pair_response`).

Three things about (33.6) that the Hermitian-sector second order does not have, and that the
implementation must therefore carry explicitly rather than inherit:

1. **The metric terms do not pair up.** In §3.3's fixed-projector RHS the two metric
   contributions enter as `s^a U^b_{.o} eps_o + s^b U^a_{.o} eps_o` and `s^a eps^b_o + s^b eps^a_o`
   — a symmetric pair in `(a,b)`. Here `s^F = 0` removes one member of each pair outright, so the
   surviving `Sigma`-terms are single, and their sign cannot be fixed by appealing to the
   symmetry of the pair; it comes from `Sigma~^T = -Sigma~` alone.
2. **The left-hand operator is the ANTI-Hermitian one.** The solve is `D + K~_anti` — the same
   operator `magnetizability` already inverts (`OperatorParity::AntiHermitian`), not the
   Hermitian `D + K~` that `second_order` uses for `U^{(FF)}`. The mixed pair therefore reuses
   the magnetic `ResponseSystem` with a field-dependent right-hand side, and not the
   `second_order` pair solver with a magnetic right-hand side.
3. **`eps^F` enters twice with different roles.** `(eps^F_a - eps^F_i)U~^B_ai` is the response of
   the denominator; `-eps^F_i Sigma` is the response of the metric term's multiplier. Both are
   real, and they do not cancel.

For a collinear open shell the same equation holds per spin channel with the per-spin `P^F`,
solved through `magnetizability_unrestricted_channels`' propagator set; nothing in 33.3.0-33.3.4
is restricted-specific except the equal-occupation step of the gauge check in 33.3.3, which for
a collinear open shell holds channel by channel (each channel has its own `f`).

##### 33.3.5 The mixed second-order multiplier `eps^{(BF)}_o`, and why the pair is not finished without it

The Cotton-Mouton hypermagnetizability pairing functional varies the full variational variable
`x^{(ij)} = (U^{(ij)}_{.o}, Lambda^{(ij)} = f eps^{(ij)}_o)`. Varying the `vo` amplitudes alone is
the reduction section 6.1 forbids (the first design §5.3 draft did exactly that and was withdrawn),
so `U^{(BF)}` on its own does not complete the Cotton-Mouton mixed pair for the use the Cotton-Mouton hypermagnetizability makes of it. The
multiplier is derived here in both of section 4's forms, because in the mixed sector they are
the only arbiter available that contains no finite difference.

Start from the general `lambda_a lambda_b` coefficient of `eps_o(lambda) = V(lambda)^H F(lambda) V(lambda)`
(the Hermitian form of section 4). Every object carrying the `B` leg is `i` times a real one -
`U^B = i U~^B`, `F^B = i G`, `S^{(B)} = i Sigma`, `eps^B_o = i eps~^B_o`, `U^{(BF)} = i U~^{(BF)}`,
`F^{(BF)} = i Phi~^{(BF)}`, `eps^{(BF)}_o = i eps~^{(BF)}_o` - while the `F` leg is real and
`S^{(F)} = S^{(BF)} = 0`. Conjugating the one imaginary factor flips the sign of each `U^{aH}`
and each `eps^{aH}`; dividing the common `i` out leaves

    eps~^{(BF)}_o = [ -U~^{(BF)T}eps + eps U~^{(BF)}
                      - U~^{BT}FF^F + FF^F U~^B
                      + U^{FT}G + G U^F
                      + Phi~^{(BF)}
                      - U~^{BT} eps U^F + U^{FT} eps U~^B ]_oo ,                     (33.7)

with `FF^F` the field leg's full first-order Fock and `Phi~^{(BF)}` the full second-order one
(the frozen operator `theta . h^{(gamma)}`, the first-order image
`theta . K_pl[P^F] + Im DF_x(S)[i Sigma][P^F]`, and `K_x^anti[A^{(BF)}]` at the solved density;
`F^{(F)}_P = 0` and the `g[P^B, P^F]` slot is the exchange charge chain, omitted here exactly as
it is omitted from the right-hand side, which is what keeps (33.7) and (33.8) consistent).

**Every line of (33.7) is a pair `-M^T + M`**, using `G^T = -G` for the third: `eps~^{(BF)}_o` is
Antisymmetric. That is not a convenience, it is the statement that `eps^{(BF)} = i eps~^{(BF)}`
is still HERMITIAN, which the multiplier of a real constraint cannot stop being. The constrained
and free halves have swapped exactly as they did for `U~^{(BF)}_oo` in 33.3.2, and for the same
reason.

Reading the `oo` rows of `G^{(BF)} = 0` instead gives the second form, which carries the metric
explicitly:

    eps~^{(BF)}_o = Phi~^{(BF)}_oo + [G U^F + FF^F U~^B]_oo
                  + eps_o U~^{(BF)}_oo - U~^{(BF)}_oo eps_o
                  - [Sigma~ U^F]_oo eps_o - [Sigma~ + U~^B]_oo eps^F_o
                  - U^F_oo eps~^B_o .                                                (33.8)

`s^{(BF)} = 0` and `s^F = 0` (33.3.1), so the metric survives only through `Sigma~`, in three
places (33.7) does not have it at all. (33.7) and (33.8) therefore agree only if the first-order
equations hold on the `vo` rows and the mixed normalization (33.4) is the one the solve used -
which makes their agreement a real arbiter for the mixed sector rather than a restatement.

**The third route: the energy-weighted density.** (33.7) and (33.8) share `Phi~^{(BF)}` with
coefficient `+1`, so an error in the second-order Fock itself cancels between them. What closes
that is the gauge-invariant closed form `W = 1/2 P F P` (closed shell, uniform `f`: `P F P =
C f F_mo f C^T = C f eps_o f C^T = 2W`), which never mentions a multiplier. Expanding
`W = C(1+U) f eps_o (1+U)^H C^H` to order `lambda_B lambda_F` and dividing out the `i`,

    W~^{(BF)}_core = U~^{(BF)}f eps - f eps U~^{(BF)T} + f eps~^{(BF)}_o
                   + U~^B f eps U^{FT} - U^F f eps U~^{BT}
                   + U~^B f eps^F_o    - f eps^F_o U~^{BT}
                   + U^F f eps~^B_o    - f eps~^B_o U^{FT} ,                          (33.9)

against the same object read off `1/2 P F P` with both densities and the Fock expanded,

    W~^{(BF)}_core = 1/2[ A~^{(BF)}eps f + f Phi~^{(BF)} f + f eps A~^{(BF)}
                        + A~^B FF^F f + P^F G f + A~^B eps P^F
                        + P^F eps A~^B + f G P^F + f FF^F A~^B ] ,                    (33.10)

`A~^B = U~^B f - f U~^{BT}`, `P^F = U^F f + f U^{FT}`. The last line of (33.9) is the one the
all-Hermitian formula gets wrong by a sign: `f eps~^B_o U^{FT} = -(U^F f eps~^B_o)^T` because
`eps~^B_o` is ANTIsymmetric, so that group subtracts its transpose like the other three. That
sign is invisible to (33.7)-vs-(33.8) - both are blind to it - and was caught by (33.10), which
is the whole reason the third route is computed.

**What the three statements together do and do not cover.** Antisymmetry of (33.7), the
(33.7)/(33.8) agreement and the (33.9)/(33.10) agreement cover the sector algebra, the metric
terms and the amplitude algebra. None of them tests `Phi~^{(BF)}` itself, which is covered
instead by composition: its frozen and first-order halves are the solve's right-hand side and
its kernel half is the production kernel at the solved density, so the Cotton-Mouton mixed pair density gate moves
if either is wrong. A direct finite-field gate on `W~^{(BF)}` in the AO basis (the `F`-difference
of the analytic `W~^B`, which is phase invariant where the MO multiplier is not) would be
stronger and is the gate to build if `Phi~^{(BF)}` is ever suspected.

##### 33.3.6 What the per-pairing scoping result does and does not remove

Section 21's preamble records that the `2n+2` rule needs one second-order object per pairing, so
no `U^{(BB)}` solve is required. Two rows of 33.2's table are written with `P^{(BB)}` and it is
worth stating plainly, because it is easy to read the scoping result as deleting them:

- `<P^{(BB)}, g[P^F, P^F]>` and `<P^{(BB)}, K[P^{(FF)}]>` do **not vanish**. In the bracket form
  the crate implements (`response::assembly_2np2`, the `|Lambda| = 0` line) these rows are
  `Sum_6 <P^{(ij)}_UU, g[P^k,P^l]>` and `Sum_3 <P^{(ij)}_UU, K[P^{(kl)}_UU]>`, i.e. they carry
  the PURE-QUADRATIC blocks `P^{(BB)}_UU = C(U^B f U^{BH} + U^B f U^{BH})C^H`, which are built
  from the first-order amplitudes and cost nothing. 33.2's `P^{(BB)}` in those two rows is the
  `_UU` block, not the solved second-order density.
- What the scoping result removes is the `x^{(BB)}` variation: the pairing `{(B_a B_b)|(F_g F_d)}`
  is taken as `rho^{(BB)}(x^{(FF)})` rather than `rho^{(FF)}(x^{(BB)})`, and section 6.3's identity
  is what permits the choice. All three pairings are then reachable from objects that exist:
  `x^{(FF)}` from `response::second_order`, and `x^{(B_a F_g)}`, `x^{(B_a F_d)}` from the Cotton-Mouton mixed pair with
  (33.7). No anti-Hermitian x anti-Hermitian sector has to be derived.

#### 33.4 Stages and gates

- **The Cotton-Mouton mixed pair — Landed** (`magnetic::mixed_pair`, driven by
  `magnetic::cotton_mouton::mixed_magnetic_field_pairs`). Built in §3.3's FIXED-PROJECTOR form
  rather than (33.6)'s legacy form, which carries `U^F_vv`; the two are algebraically equal and
  the fixed-projector one is what the crate solves everywhere else. The kernel split of
  §33.3.4 is `hessian::cpscf::KernelSectors::PairLocalOnly` — the pair-local families reach `B`
  through the Mulliken phase and the exchange through the metric slots, so they cannot be
  applied as one object. Measured on water: the normalization's antisymmetry (what makes the
  mixed-sector constraint solvable at all) `3.509e-15`, `A^{(BF)}`'s antisymmetry `2.244e-16`,
  the Richardson ratio of the oracle `4.0006`, the gap to `D(h/4)` `9.322e-8` relative and
  `5.0e-7` element-wise on the matrix's own scale, worst CPSCF residual `2.3e-16` in 3
  iterations. The `λ`-chain probe of §33.2 was run and reports an upper bound of `1.827e-3` of
  the right-hand side, step independent — a bound three and a half orders above what the gate
  says the omission actually costs, because displacing the shell charges rebuilds the whole
  unified-exchange input set and not `λ` alone. The gate is the arbiter and the term stays out.
  Still open on the Cotton-Mouton mixed pair: the two `(B,F)` orderings of the equation (differentiate the `F` equation
  in `B` instead) agreeing — the interchange identity at second order, which needs the mixed
  pair built the other way round.

  **The mixed second-order multiplier landed** (§33.3.5, (33.7)–(33.10)), which is
  what makes `x^{(BF)}` the full variational variable the Cotton-Mouton hypermagnetizability varies rather than its `vo` half.
  Measured on water, three statements, none of them a finite difference:
  `max|ε̃^{(BF)}_o| = 1.415963e-3` (non-vacuity, asserted first), its antisymmetry `1.905e-14`
  — i.e. `ε^{(BF)} = iε̃` staying Hermitian — the (33.7)-vs-(33.8) Hermitian/row gap
  `1.032e-14`, and the (33.9)-vs-(33.10) multiplier-vs-`½P𝔉P` gap `1.188e-15` with
  `W̃^{(BF)}`'s own antisymmetry `1.032e-15`. The third route earned its cost immediately: it
  caught a sign in the last group of (33.9) that the first two are structurally blind to — both
  were green at `1e-14` while that sign was wrong.
- **The Cotton-Mouton hypermagnetizability — Landed** (`magnetic::cotton_mouton::cotton_mouton_hypermagnetizability`,
  driven by `mixed_magnetic_field_pairs`, which is the whole engine and keeps every row on
  `FourthOrderGroups`). `η = −E^{(BBFF)}` is assembled in the structure of §6.1: the first-order-only
  rows with every second-order density its `_UU` block, plus the three pairing terms `ρ` of §6.3
  written out for legs that carry a metric (`S^{(B)} = iΣ`) — every `i` tracked and divided out,
  each term pairing an even number of them, the sign of each the product of its `i`s written
  where it arises — which `assembly_2np2::pairing_term` cannot do because it drops every term with
  an explicit `S^{(…)}`. The metric-carrying `ρ` this section had not written out is therefore now
  code, and its one row `pairing_term` has no analogue of, `−Tr(S^{(c)} W^{(dδ)}_UU)`, is the
  whole difference between the two sectors.
  **Measured on water** against the second field difference of the analytic `χ`
  (Richardson over `8e-3 / 4e-3 / 2e-3`, pivot ratio `3.9997`): all 20 components above `1e-2` of
  the tensor's scale (`6.3009e-4`) agree to **`2.706e-6` relative** at worst (`η_xxyy`, itself
  `2.6 %` of the scale); the three components the oracle test pins agree to `1.549e-7`,
  `1.757e-7` and `1.058e-9`; `Δη = −8.7085594409e-5` against `−8.7085592570e-5` (`2.1e-8`),
  the pinned `−8.708559e-5` to every printed digit. Beside it, five identities that share no
  objects with the oracle: the pairing identity `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` on the
  two mixed pairings `8.022e-17`; `W^{(FF)} = W^δ + W^{(FF)}_UU` against the gauge-invariant
  `½PFP` `3.051e-12`; the exchange charge chain's affinity in the shell charges (`t = 1`
  against `t = 2`) `3.844e-12`; `dK_anti/dq` self-adjoint `1.499e-15`; the index symmetries of
  the assembled fourth derivative `2.151e-17` (α↔β) and `1.680e-19` (γ↔δ) — the latter two
  Measurements, since several rows are asymmetric term by term and only their sum is not.
  The Cotton-Mouton mixed pair (`9.322e-8`) and the third derivative (`7.263e-8`) are unmoved.
  **What the gates found, in the order they found it.** (1) The third-derivative list above was
  missing `+Tr(F^{(B_αB_β)}_frozen P^{(F_γ)})` (recorded there). (2) The first fourth-order
  assembly put the full `P^{(FF)}` and the solved `A^{(BF)}` into the explicit rows and had no
  `ρ` at all: 50–65 % low. (3) With §6.1's structure the pairing identity read `5e-17` while the
  oracle was still `1.5e-3` off, and that `5e-17` was a consistent-omission artefact: the
  exchange charge chain `λ(q)` enters the mixed sector in four places — `g[P^B, P^F]` in the
  mixed pair's right-hand side (which the Cotton-Mouton mixed pair had bounded with a displaced-charge probe and left
  out), the charge slot of `F^{(B)}_P[P^F]`, the two explicit rows, and the same contractions
  inside both `ρ` — and the identity is blind to a chain omitted everywhere and sees one included
  on one side only (`5e-4`). With all four in, machine precision and closure. The chain is affine
  (`λ_ij = λ0_ij(1 − ½(q_i kq_i + q_j kq_j))`, `r_i = λ_ii/const`, the only charge-dependent
  inputs, and the exchange Fock linear in both), so each piece is an exact two-point identity on
  the charge slot, its affinity measured, and the `h[iA, iA, P^F, P^F]` row is a certified zero.
  (4) The first-order `(B, q)` cross term `∂_q DF_x(S)[iΣ]` is measured identically zero on this
  parameterisation — the OFX onsite terms carry no metric — so `F^{(B)}_P[P^F]` and
  `F^{(BB)}_P[P^F]` have no charge slot here; the code computes and measures them rather than
  assuming it, and a structural-zero derivative (`5e-22` against a `2e-6` block) is recognised as
  one rather than refused for the ratio of its rounding. (5) `g^{(B_α)}[P^{B_β}, P^F, P^F]` and
  `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩` need the PAIR-LOCAL `g`
  (`restricted_g_bilinear_sectors(PairLocalOnly)`): the exchange sees `B` through the metric
  slot and not the Mulliken phase, and the full `g` traced against `A ∘ θ` put it through the
  phase — `9.1e-4` on `η_yyzz`, a component the three first gated were blind to by symmetry;
  with `g_pl`, `2.7e-6`. (6) §33.2's "small" for the chain rows measured `1e-4` to `1e-3` of
  `η` — small in the sense that their consistent treatment across the four places mattered more
  than the rows themselves, and not small enough to leave out.
  On all three surfaces (`--cotton-mouton`, `gxtb_native.cotton_mouton`, `get_cotton_mouton`)
  as numbers, the identities returned beside them; `test_cotton_mouton_parity` compares values.
- Open-shell Cotton-Mouton — the collinear open shell, per spin, with gate (a)-style reduction of the
  unrestricted engine to the restricted `η`.

The Cotton-Mouton mixed pair having landed, every surface refuses with the Cotton-Mouton hypermagnetizability; a partial `η` (e.g. the `(BB|FF)`
pairing without `P^{(BF)}`) is not reported under the name `η` (§16's rule: a partial term
under the full name passes every structural test).

#### 33.5 The collinear open shell (open-shell Cotton-Mouton): the same assembly, per spin channel

Written, before the code, because the closed-shell assembly of 33.2-33.4 is
restricted-specific in exactly three places and nowhere else, and the code that generalizes it
must know which three.

##### 33.5.1 The reference and its energy

`P = P^α + P^β`, `f_σ = 1`, one coefficient matrix and one spectrum per channel (`C^σ`, `ε^σ`),
the same overlap `S`. The g-xTB open-shell energy is

    E[P^α, P^β] = Tr(h(P^α + P^β)) + E_pl[P_eff, m] + Σ_σ E_x[P^σ] ,                         (33.11)

with `E_pl` the PAIR-LOCAL families (the charge second and third order, the AES multipoles — all
functions of the total effective density — and the spin polarization `E_spin = ½ Σ_s W_s m_s²`,
quadratic in the shell magnetization `m_s = pop_s(P^α) − pop_s(P^β)`), and the unified exchange
evaluated per channel at that channel's own density (the crate's open-shell combination). Under a
London field every family takes the phases of §14 exactly as for the closed shell: `S(B)` is
spin-free, so there is one `θ` and one `Σ = θ ∘ S`; `P^σ_eff = Re(P^σ ∘ Θ̄)`.

##### 33.5.2 The three places the closed-shell assembly is restricted-specific

1. **The propagator.** Every `U`, `ε`, `ε_o` and every `C(...)Cᵀ` transform is per channel:
   `Ũ^{B,σ}`, `U^{F,σ}`, `Ũ^{(BF),σ}`, `ε̃^{B,σ}_o`, `ε^{F,σ}_o`, `ε̃^{(BF),σ}_o`, and the `oo`
   gauges `Ũ^{B,σ}_oo = −½Σ̃^σ_oo`, `U^{F,σ}_oo = 0`, `Anti(Ũ^{(BF),σ}_oo) = −½T̃^{(BF),σ}_oo` with
   (33.4) written in that channel's objects. The sector algebra of 33.3.0-33.3.5 never used
   `f = 2` except in the gauge check of 33.3.3, which holds channel by channel with `f = 1`.
2. **The kernels.** The pair-local Hermitian kernel of the open shell couples the channels —
   `K^{pl,σ}[δP^α, δP^β]` = the charge and AES sectors on `δP^α + δP^β` plus the spin sector
   `±W ∘ pop(δP^α − δP^β)` — and its third-order kernel `g^{pl,σ}` likewise (the charge third
   order `Γ` on total charges; the spin third order is zero because `E_spin` is quadratic; the
   AES third order on the total). The exchange kernels do not couple the channels: the Hermitian
   `K^σ_x[δP^σ]`, the anti-Hermitian `K^{anti,σ}_x[A^σ]`, the metric-slot derivatives
   `DF^σ_x(S)[Σ][D^σ]`, `𝔅^σ_x(Σ,Σ)[D^σ]` are each channel's own at its own density. The OFX
   `λ(q)` chain depends on the total Mulliken charges, so every chain term
   `dK^{anti,σ}_x/dq · q[D]` takes `q[D] = q[D^α] + q[D^β]` and acts on channel σ's kernel.
3. **The trace weights.** Every `2 f_i` of the closed-shell rows is `Σ_σ Σ_i` with `f = 1`, and
   the gauge-invariant closed form of the energy-weighted density is `W^σ = P^σ F^σ P^σ` (no `½`:
   `P^σ F^σ P^σ = C^σ f ε^σ f C^{σT} = W^σ` at `f = 1`).

Nothing else changes: the parity rule of 33.1, the term table of 33.2 row by row, the pairing
functional of §6.3 with its metric-carrying rows, and the four places the charge chain enters.

##### 33.5.3 The per-channel objects, in the order the code builds them

* **Field legs** `U^{F,σ}`, `P^{F,σ}`, `𝔉^{F,σ}`, `ε^{F,σ}_o`: the coupled Hermitian UCPHF
  (`field_first_order_legs_unrestricted`), one solve per axis for both channels at once.
* **Field second order** `x^{(FF),σ} = (Ũ^{(FF),σ}_{·o}, ε^{(FF),σ}_o)`: the unrestricted pair
  solve of §4 with the field zeros in the frozen slot (the nuclear form exists; the field form is
  its wiring), the multiplier per channel from the `oo` rows of the second-order projected
  equation, `P^{δ,σ}`, `W^{δ,σ}`, and the `_UU` blocks per channel.
* **Magnetic legs** `Ũ^{B,σ}`, `A^{B,σ}`, `G̃^σ`: the per-channel anti-Hermitian solves of
  `magnetizability_unrestricted_channels` (exchange-only operator, decoupled), with the shared
  `Σ` and the per-channel `Φ^{σ(B)}` of `MagneticOperators` at the unrestricted reference.
* **Mixed pairs** `Ũ^{(BF),σ}`, `ε̃^{(BF),σ}_o`: (33.6) per channel with

      Φ^{B,σ}_P[P^F] = θ_α ∘ K^{pl,σ}[P^{F,α}, P^{F,β}] + Im DF^σ_x(S)[iΣ_α][P^{F,σ}] ,          (33.12)

  the λ-chain `(dK^{anti,σ}_x/dq)(q[P^{F,α}] + q[P^{F,β}])[A^{B,σ}]`, the denominator response
  `(ε^{F,σ}_a − ε^{F,σ}_i)Ũ^{B,σ}_ai`, the metric multiplier `−ε^{F,σ}_i Σ`, solved against
  `D^σ + K̃^{anti,σ}_x`. The multiplier in both forms (33.7)/(33.8) and the third route
  (33.9)/(33.10) per channel, each a measured identity as for the closed shell.
* **Frozen second-order Fock** `F^{(BB),σ}_frozen = ∂E^{(BB)}|_P/∂P^σ`: pair-local
  `−(F^σ_pl ∘ θ_αθ_β)` with the kernel argument `P^σ ∘ θ_αθ_β` (its image `−K^{pl,σ}[P^α∘θθ, P^β∘θθ]`
  is the caller's, coupled across channels), the spin-free `T^mag` and ACP blocks identical in
  both channels, and the exchange block per channel at its own density.

##### 33.5.4 The rows

Every row of 33.2 becomes a channel sum with the substitutions of 33.5.2. Explicitly, for the
rows that carry a kernel:

    ⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩  →  Σ_σ [ −Tr(P^{F_γ,σ} (θθ ∘ K^{pl,σ}[P^{F_δ}])) − Tr(K^{pl,σ}[P^{F_γ}] (P^{F_δ,σ} ∘ θθ))
                                             − Tr(g^{pl,σ}[P^{F_γ}, P^{F_δ}] (P^σ ∘ θθ))
                                             + ⟨P^{F_γ,σ}, 2𝔅^σ_x(Σ_α,Σ_β)[P^{F_δ,σ}] + 2𝔅^σ_x(S,S^{(αβ)})[P^{F_δ,σ}]⟩ ] + chain ,
    g^{(B_α)}[P^{B_β}, P^F, P^F]      →  Σ_σ Tr(g^{pl,σ}[P^{F_γ}, P^{F_δ}] (A^{B_β,σ} ∘ θ_α)) + exchange metric-slot chains per channel ,
    ⟨P^{(BB)}_UU, g[P^F, P^F]⟩         →  Σ_σ Tr(P^{(BB),σ}_UU g^σ[P^{F_γ}, P^{F_δ}]) ,
    ⟨P^{(BB)}_UU, K[P^{(FF)}_UU]⟩      →  Σ_σ Tr(P^{(BB),σ}_UU K^σ[P^{(FF),α}_UU, P^{(FF),β}_UU]) ,
    ⟨P^{(BF)}_UU, K[P^{(BF)}_UU]⟩      →  Σ_σ (−Tr(A^{(BF),σ}_UU K^{anti,σ}_x[A^{(BF),σ}_UU])) ,           (33.13)

where `g^σ[X, Y]` and `K^σ[X^α, X^β]` are the unrestricted third-order and second-order kernels
(the pair-local parts coupled, the exchange parts per channel), and `g^{pl,σ}`, `K^{pl,σ}` their
pair-local restrictions — the same sector split 33.3.4 forces on the closed shell, for the same
reason (the pair-local families reach `B` through the Mulliken phase, the exchange through the
metric slot). The three pairing terms `ρ` are the closed-shell expressions with every object
per channel and summed, `f = 1`.

##### 33.5.5 Gates (what open-shell Cotton-Mouton must show before it is a number)

1. **The closed-shell limit.** Water converged unrestricted (`force_unrestricted`, `N_α = N_β`)
   through the per-spin assembly must reproduce the restricted `η` of the Cotton-Mouton hypermagnetizability — two code paths that
   share no assembly code — to `1e-10` relative on every component above `1e-2` of the scale. This
   is the arbiter for the trace weights and the kernel split of 33.5.2.
2. **The oracle.** On a doublet (the methyl radical), `η = −∂²χ/∂F²` with the unrestricted
   analytic `χ` (`magnetizability_unrestricted_channels`) at finite electric field on the
   finite-field UHF state, Richardson-arbitrated over three steps — the same oracle the Cotton-Mouton hypermagnetizability used,
   on the open-shell `χ`.
3. **The identities**, per channel sum: the pairing identity of §6.4 (ii), the (33.7)/(33.8)
   multiplier agreement and the (33.9)/(33.10) energy-weighted closed form per channel, the
   charge-chain affinity, and the two index symmetries of the assembled fourth derivative —
   Measured, never imposed.
4. **Non-vacuity.** A radical whose `η` differs from the restricted `η` of its cation or anion
   by more than the tolerance, so that the per-spin rows are seen to do something.

##### 33.5.6 Measurements (the code written after 33.5.1–33.5.5)

The three places of 33.5.2 were the only three that had to change; everything else of 33.2–33.4 is
reused as one construction serving both references (the mixed pair over an anti-Hermitian kernel
trait, the second-order multiplier, the `_UU` algebra, the charge chains). The closed-form
energy-weighted density is `W = (1/f_max) P𝔉P` with `f_max = 2` restricted and `1` per channel, the
one place the restricted `½` was a `1/f_max` in disguise.

1. **The closed-shell limit** (water, `force_unrestricted`, against the restricted assembly): all
   fifteen rows of the fourth-order table agree to `≤ 1.2e-11` relative, `E^{(BBF)}` to `3.9e-16` on
   `1.2e-4`, and `η` to `1.0e-11` over the 20 components above `1e-2` of the scale — two assemblies
   that share no code, reading `1e-11` not `1e-16` because the forced-UHF and RHF densities agree
   only to the SCF tolerance. This is what fixed the trace weights and the kernel split.
2. **The oracle on a doublet** (the water cation, `²B₁`): `E^{(BBF)}` against the field difference
   of the unrestricted `χ` `6.3e-8` relative (ratio 3.988); `η` against its second field difference
   `9.6e-7` over 20 components (scale `8.8e-3`, pivot ratio 3.995), `Δη = −7.9891742840e-4` vs
   `−7.9891705474e-4` (`4.7e-7`). The methyl radical of 33.5.5 was replaced by the cation of the
   same molecule so that the closed-shell limit and the oracle run on one geometry.
3. **The identities on the doublet**: pairing `1.5e-16`, index symmetries `7.6e-17` / `2.0e-20`,
   `E^{(BBF)}` α↔β `6.5e-19` on `5.5e-4`, the multiplier closed form `2.7e-15`, the field `W` closed
   form `7.4e-12`, chain affinity `7.9e-14`, chain self-adjointness `1.2e-16`, exchange homogeneity
   `1.1e-14`; and the first-order equations of every leg as handed in — field `9.8e-15`, magnetic
   `1.3e-15` — a measurement added to the report when the next item needed it.
4. **Non-vacuity**: the α and β mixed densities differ by `9.1e-2` on `8.5e-2`; the cation's `η`
   is ten times the neutral's.

One diagnostic and one refusal were corrected by measurement. The multiplier's row form
(33.8) read a gap of `2.46` against the Hermitian form (33.7) on the doublet with every
first-order equation at `1e-14`; the two forms differ by exactly those equations and the
normalization (33.4), so they must agree — and per pair and channel they do, except on five
β-channel pairs whose multiplier — and the `oo` block of its second-order Fock — is a symmetry
Zero at `1e-18`, where the ratio was noise over noise. The gap is now read against the size of the
terms the two forms are built from (`Φ̃`, `𝔽^F Ũ^B`, `G U^F`) as well as the multiplier; on the
doublet it reads `2.3e-15`. And the affinity check of the exchange charge chain refused the methyl radical at
`8.4e-9` — a chain `1e-8` of its kernel against a fixed `1e-9` — while the two-point difference
carries the rounding `ε·|K|` of the kernel evaluations; the tolerance is that rounding floor read
on the chain's scale, or `1e-9`, whichever is larger. The same radical's field along its normal
then showed a charge response that is a D3h zero returned at `1e-9` of the charges by a
default-tolerance SCF, and a chain built from it (`8.7e-8` of its kernel) whose readings differed
by `2.3e-5`: a charge response below `1e-9` of the charges is now the structural zero it is, and a
chain below `1e-6` of its kernel is kept as read with no affinity claimed, since nothing above the
oracle floors depends on it.

#### 33.6 The magnetoelectric response: the mixed pair contracted with `H_SO` (the magnetoelectric response)

`α^{ME}_{ab,k} = ∂μ_a/∂B_b |_{spin along k} = −E^{(F_a, B_b, λ_k)}`. On a real collinear reference
`E^{(F,B)}` vanishes (a real symmetric leg traced against an imaginary antisymmetric one), so the
linear magnetoelectric effect of a molecule first appears at first order in the spin–orbit
strength `λ`. Take the `2n+1` third derivative with the pair on `(B_b, F_a)` and the
Hellmann–Feynman index on `λ_k`: `H_SO` is on-site (the pair phase of two AOs on one centre is
zero, so it carries no London phase), field-free and `P`-independent, and the overlap carries no
`λ`, so every frozen term of the table vanishes and

    E^{(F_a, B_b, λ_k)} = Σ_σ Tr[(∂H_SO/∂λ)_σσ,k P^{(B_bF_a)}_σ]
                        = −Tr(Λ^k A^{(B_bF_a),α}) + Tr(Λ^k A^{(B_bF_a),β}) ,                   (33.14)

the `g`-tensor's contraction (`Δg_lk = (2/S)E^{(B_l,λ_k)}`) with the open-shell Cotton-Mouton mixed pair in place of the
first-order magnetic density. It is exactly linear in `ζ`, odd under inversion through `F` (a
centrosymmetric radical gives zero), and its oracle is the electric-field derivative of the
`g`-tensor's own contraction on the finite-field UHF state — a difference of two analytic
objects that tests the one thing the mixed pair adds. Measured on the water cation:
`α^{ME}_{xx,z} = +1.8117729341e-4` against the Richardson extrapolant `+1.8117729327e-4` (ratio
4.011, `7.2e-10` relative); O₂ `≤ 8e-20`; linearity in `ζ` 0.0 exactly (bit for bit: the λ leg is a Hellmann–Feynman index and nothing else carries ζ); rotation covariance on all
three indices 4.3e-18 on 1.8e-4. Omitted, by name on every surface: the relativistic mass and diamagnetic
gauge corrections, every second-order spin–orbit term, and every nuclear contribution.

#### 33.7 The magneto-optical (Faraday / Kerr) response: the antisymmetric dynamic polarizability of a magnetized reference at first order in `ζ` (the magneto-optical response; written before the code)

##### 33.7.1 The object, and why it is an `a↔b`-odd, `ω`-odd, `O(ω)` quantity

The Faraday rotation of a magnetized molecule and the magneto-optical Kerr rotation of its
condensed phase are both carried by the antisymmetric part of the frequency-dependent electric
polarizability, `α_ab(ω) − α_ba(ω)`, which a time-reversal-symmetric reference does not have. On a
collinear open shell it first appears at first order in the spin–orbit coupling, so the object is

    α^{MO}_{ab,k}(ω) := the a↔b-odd part of ∂α_ab(ω)/∂λ_k ,                                    (33.15)

`λ_k` scaling `H_SO` with the spin quantized along `k` exactly as for the `g`-tensor (33.14). In the
quasienergy formalism `α_ab(ω) = −∂²Q/∂F_a(−ω)∂F_b(ω)` with complex field amplitudes
(`F(−ω) = F(ω)*`), and the Hellmann–Feynman theorem for the quasienergy in a static parameter gives,
with `λ` as the third index,

    E^{(F_a(−ω), F_b(ω), λ_k)} = Σ_σ Tr[ (∂H_SO/∂λ)_σσ,k · P^{(ab),σ}_DC ] ,                     (33.16)

`P^{(ab)}_DC` the DC (time-averaged) component of the second-order density bilinear in `F_a(−ω)` and
`F_b(ω)`. Every frozen term vanishes as in 33.6 (`H_SO` on-site and unphased, field-free,
`P`-independent; no metric). `(∂H_SO/∂λ)_σσ,k = s_σ iΛ^k` is imaginary antisymmetric, so only the
antisymmetric matrix part `A^{(ab),σ}` of the real `P^{(ab),σ}_DC` survives the trace, and

    E^{(F_a(−ω), F_b(ω), λ_k)} = i Σ_σ s_σ Tr(Λ^k A^{(ab),σ}) ,      α^{MO}_{ab,k}(ω) = −Σ_σ s_σ Tr(Λ^k A^{(ab),σ}) .   (33.17)

The derivative is imaginary, as the antisymmetric part of `α(ω)` of a time-reversal-broken system
below resonance is (`α_ab − α_ba = 2iα''_ab`); `α^{MO}` is its real coefficient. It is odd in `a↔b`
(33.7.3), odd in `ω` and `O(ω)` (33.7.3), a structural zero on a closed shell (the two channels
cancel in the spin sum), and exactly linear in `ζ`.

##### 33.7.2 The first-order legs at `±ω`: `Z` is not enough, and `D` is closed form

For the complex field `F_b e^{−iωt}` the Casida pair of §10 dynamic polarizability (the derivation in
`response::dynamic_polarizability`) reads `(A − ω)X + BY = −V`, `BX + (A + ω)Y = −V`, and the crate
solves the contracted `Z = (X+Y)/2` from `[(A+B) − ω²Δ⁻¹]Z = −V`. The second Casida row gives the
other half in closed form under the crate's frozen TD convention `A − B = Δ` (no anti-Hermitian
exchange in the dynamic response, THEORY.md §2):

    D := (X − Y)/2 = ω Δ⁻¹ Z ,   X = Z + D ,   Y = Z − D .                                       (33.18)

The density Fourier component at `e^{−iωt}` has `vo` block `X_b` and `ov` block `Y_b`
(MO, `f = 1`): its symmetric part is the crate's `δP(Z)` — what `α(ω)` contracts — and its
Antisymmetric part is `𝒜^b(ω) = C(+D_b | −D_bᵀ)Cᵀ`, real, odd in `ω`. `δP^b(−ω)` swaps `X ↔ Y`.
The anti-Hermitian generator `U(t)` of the occupied orbitals has, per field, the Fourier components

    U^b(+ω): vo X_b, ov −Y_bᵀ ;     U^b(−ω): vo Y_b, ov −X_bᵀ ;     oo = 0 ,                     (33.19)

(check: `δP(ω) = U(ω)f + fU(−ω)†` reproduces `vo X, ov Y`), and the first-order TD equation
`𝔉(1+U) − i∂_tU = (1+U)ε` at `e^{−iωt}` reproduces both Casida rows on the `vo` and `ov` rows and
gives the multiplier `ε^b(ω)_o = 𝔉^b_oo` on the `oo` rows — the same first-order Fock
`𝔉^b = Cᵀ(h_b + K[δP(Z_b)])C` for `+ω` and `−ω`, because the kernel of the TD convention acts on
the symmetric part only (`K[𝒜] = 0` is what `A − B = Δ` says). So the dynamic leg differs from the
crate's `Z`-leg in one object: its rotation is `X` (at `+ω`) or `Y` (at `−ω`), not `Z`. Everything
built from `Z` alone is even in `ω`; everything `a↔b`-odd below is bilinear in `Z` and `D`.

##### 33.7.3 The DC second order bilinear in `F_a(−ω)F_b(ω)`: products pair a leg with the other leg's conjugate at the same frequency

Fourier bookkeeping fixes which components multiply. In `U(t) f U(t)†` the DC part bilinear in
`F_a(−ω)F_b(ω)` is `U^a(−ω) f U^b(−ω)† + U^b(ω) f U^a(ω)†` (the conjugate of the `+ω` component
carries `F(−ω)`); in a plain product `𝔉^a(t)U^b(t)` it is `𝔉^a(−ω)U^b(ω) + 𝔉^b(ω)U^a(−ω)`. With the
occupied columns of (33.19):

    P^{(ab)}_UU = C[ Y_a f Y_bᵀ + X_b f X_aᵀ ]Cᵀ                       (vv block) ,          (33.20)
    T^{(ab)}_oo = Y_bᵀ Y_a + X_aᵀ X_b ,                                                    (33.21)

and the DC orthonormality `U^{(ab)} + U^{(ba)ᵀ} = −T^{(ab)}` (the conjugation turns `(ab)` into
`(ba)`) fixes the `a↔b`-odd, matrix-antisymmetric part of the `oo` generator and makes the `oo`
block of the DC density `−T^{(ab)}_oo`; its `vo` block is `U^{(ab)}_vo`, its `ov` block `U^{(ba)ᵀ}_vo`.
Substituting (33.18), the `ZZ` and `DD` terms cancel in every antisymmetric part and what is left
is bilinear in `Z` and `D`:

    antisym(P_UU)_vv = −(Z_a D_bᵀ + D_a Z_bᵀ − Z_b D_aᵀ − D_b Z_aᵀ) ,                             (33.22)
    antisym(P_DC)_oo = −(Z_aᵀ D_b + D_aᵀ Z_b − Z_bᵀ D_a − D_bᵀ Z_a) ,                             (33.23)

both `O(ω)`, odd in `a↔b`, odd in `ω`. This is the object the `Z`-only legs of §24 drop
Identically (they carry no `D`), which is why MOKE cannot be read off the existing dynamic
assemblies and why it needs no repair of them either: the antisymmetric sector is its own.

The `vo` block. The DC second-order TD equation bilinear in `F_a(−ω)F_b(ω)` — the `−i∂_t` term
contributes nothing to a DC generator, and the multipliers are `ε^x(±ω)_o = 𝔉^x_oo` — reads on the
`vo` rows

    𝔉^{(ab)}_ai + [𝔉^a U^b(ω) + 𝔉^b U^a(−ω)]_ai + (ε_a − ε_i) U^{(ab)}_ai − [U^a(−ω) ε^b_o + U^b(ω) ε^a_o]_ai = 0 ,

and its `a↔b`-odd part loses `𝔉^{(ab)}` entirely: `K[P^{(ab)}_DC]`'s odd part is `K` of an
antisymmetric density, and `g[δP^a(−ω), δP^b(ω)] − g[δP^b(−ω), δP^a(ω)] = 2g[S_a, 𝒜_b] − 2g[𝒜_a, S_b]`
has an antisymmetric argument in every term — both zero in the TD convention. What remains is
Algebraic, no solve:

    (ε_a − ε_i) U^{(ab)}_−,ai = −[𝔉^a_vv D_b − 𝔉^b_vv D_a]_ai + [D_b 𝔉^a_oo − D_a 𝔉^b_oo]_ai ,
    U_− := ½(U^{(ab)} − U^{(ba)}) ,                                                              (33.24)

the `a↔b`-antisymmetrized commutator of the field Fock with the odd amplitude, projected on the
`vo` block and divided by the gap. Assembled,

    A^{(ab)} = C [ antisym(P_UU)_vv ⊕ antisym(P_DC)_oo ⊕ (U_− on vo, −U_−ᵀ on ov) ] Cᵀ ,           (33.25)

real antisymmetric, per channel, and (33.17) is the observable. Per channel every object is the
channel's own (`f = 1`, its `X, Y, Z, D`, its `𝔉^x` with the coupled kernel of both channels'
`Z` densities inside), as in 33.5.

##### 33.7.4 The convention, said once

The dynamic response of this crate carries no anti-Hermitian exchange (`A − B = Δ`, the frozen
default of THEORY.md §2, the same for `α(ω)`, `β(ω)`, `γ(ω)`); the static magnetic sector's `K_anti`
(design §8.2) is left out of it, a different choice for the antisymmetric sector, and
MOKE — a dynamic property built on the Casida legs — inherits the TD one. Under that convention
(33.24) is exact and needs no CG; under a Hamiltonian with `K_anti` the odd sector would carry
`K_anti[𝒜]` on the left and the odd `g` terms on the right, and (33.18) would be
`D = ω(Δ + K_anti)⁻¹Z`. Both statements travel with the result.

##### 33.7.5 Gates

1. Structural: `α^{MO}(ω → 0) = 0` (`D = 0`); odd in `ω` (`ω → −ω` flips every term); odd in
   `a↔b`; a closed shell (`force_unrestricted` singlet) gives exactly zero; linear in `ζ`;
   covariant under a rigid rotation on all three indices. All measured.
2. The `O(ω)` law: `α^{MO}(ω)/ω` converges as `ω → 0` with a Richardson ratio of 4 on halving `ω`
   (the correction is `O(ω²)` from `Z(ω)`), on the water cation below its lowest UHF-RPA root.
3. Non-vacuity: on the water cation at `ω = 0.02` and `0.04` Eh the pseudo-vector
   `v_{c,k} = ½ε_{abc} α^{MO}_{ab,k}` is far above the cancellation floor and the two channels'
   `A^{(ab),σ}` differ.
4. The oracle (the one independent route): the antisymmetric part of `α(ω)` on the spin-orbit coupling in the spinor Fock spinor
   reference at finite `±ζ`, differenced in `ζ` with Richardson arbitration — which needs the
   dynamic polarizability of a complex spinor state (the paired Casida solve over `2N` spinor
   orbitals with the complex `X, Y`, the field operator `h ⊗ 1_spin`, the kernel on the real part
   of the spin-summed density). That object does not exist yet; the magneto-optical response ships (33.17) with
   gates 1–3 and names this oracle as the acceptance condition of the spinor dynamic polarizability.


### Pure magnetic fourth response

The pure orbital `B^4` implementation uses a metric-normalized occupied-space
Taylor projector, first-order imaginary response and stationary second-order
real CPSCF. Its pair-local density starts at second order, while complex
exchange, ACP and `Tmag` are convolved explicitly through fourth order. The
full derivation, conventions and independent gates are recorded in
[hypermagnetizability](excited-states-and-magnetism.md#hypermagnetizability). This observable differs
from the mixed Cotton-Mouton `B^2 F^2` tensor.

## Generalized response: foundation and validation

This is an implementation boundary and mathematical contract, not a claim that every physical source already has a backend.



<a id="foundation"></a>

<a id="general-generalized-response-foundation"></a>

### Foundation

The target is finite-temperature, relativistic/spinorial, static/dynamical,
arbitrary-order response to generalized sources. This includes density,
electric and magnetic fields, currents, nuclear motion, strain, thermal and
pairing sources. A source label alone does not implement its Hamiltonian,
interaction kernel, observable or conservation laws.

<a id="general-mathematical-contract"></a>

#### Mathematical contract

`dfpt::generalized` organizes an implicit equation `G(X,J)=0` as

```text
X(J) = sum_alpha X_alpha J^alpha
A_sector X_alpha = b_alpha(X_lower, J)
physical derivative = alpha! X_alpha
```

The backend supplies the complete Taylor-normalized forcing, including its
sign, basis/metric derivatives and contact terms. Only strictly lower total
orders are exposed to it. Operators are cached by the backend's sector key;
that key must distinguish momentum, frequency, internal/spin channels,
ensemble and boundary conditions whenever they change the operator. The
reference is fixed for one hierarchy. Solver iterations are not differentiated.
Nonanalytic provenance and invalid/unconverged residuals are rejected.
Backends remain responsible for validating their coefficient values and for
truthfully reporting provenance and residuals.

The runtime multi-index table has finite materialization limits. Arbitrary
order means that the orchestration has no separate cubic/quartic code path;
it does not mean unlimited memory or automatically available high-order
derivatives of every physical Hamiltonian.

`StaticCpscfHierarchy` connects this contract to the production molecular,
Hermitian CPSCF solver. The caller supplies higher-order forcing. This adapter
rejects dynamical and finite-q sectors; those require their own operators.

#### Production entry points and library adapters

| Response or assembly | Call reached from a physical observable | Numerical comparison |
| --- | --- | --- |
| Molecular excitation poles and residues | `--td`, Python `excitations` and ASE `get_excitations` reach the molecular TDA/RPA solver. The undamped `dynamic_polarizability` observable uses the paired Sternheimer equations. | The LiH test evaluates all nine components at three frequencies against the complete RPA sum over poles. The peroxide GIAO ECD comparison uses an independently built signed RPA matrix and checks poles and electric and magnetic residues on the chiral closed-shell and distorted open-shell calculations. |
| Longitudinal finite-q screening | `--dielectric-q`, Python `dielectric_at_q` and `get_dielectric_at_q` reach `dfpt::field_q`. The restricted calculation uses `RouteBKernel`. The collinear calculation uses a coupled supercell response with cosine and sine perturbations. | The NH₂ comparison reconverges a periodic radical in two real quadratures at four applied potential amplitudes and compares every shell response, the complex wavevector phase and the longitudinal dielectric head. |
| Generic spectral and screened density operators | The [response diagnostics](response-diagnostics.md) call `SpectralPropagator::thermal`, `thermal_pair` and `screened::solve_source` with supplied band data and kernels. The restricted molecular spectral polarizability supplies its converged g-xTB field operators and SCC kernel. | Bare supplied-band blocks are checked against the explicit spectral formula and the screened blocks against a dense linear solve. `dfpt::generalized::equivalence` compares the bare static finite-q band blocks on LiH in the restricted reference. |
| Occupation response | The thermal molecular polarizability and finite-q phonon/vertex drivers use the occupation response of their own reference. The occupation diagnostic uses `dfpt::thermodynamic::occupation_response_from_bands` with explicit energy shifts and ensemble constraints. | The molecular thermal polarizability compares all tensor components to the curvature of reconverged Mermin free energies. The diagnostic independently resolves the conserved electron count at each perturbation. At nonzero q the spin-resolved vertices and the thermodynamic Fermi-surface sum carry separate α and β particle constraints. |
| Arbitrary-order Taylor CPSCF | The Taylor diagnostics call `response::taylor_response` for molecular fields and its nuclear-pattern entry for a single geometry direction. The cubic/quartic force constants and excited-state Hessians assemble their own frozen-functional derivatives. | The HeH⁺ diagnostic is compared to response tensors and nuclear-displacement differences. The cubic and quartic force-constant tests compare their own derivatives against reconverged energy derivatives and Hessian differences. |
| Symmetric and Hellmann–Feynman 2n+1 assemblies | Restricted static and undamped dynamic β call the symmetric assembler. Cubic forces share its borrowed inner assembly. Open-shell β and Raman use the corresponding spin or mixed nuclear–field assembly. | Compare all components with the independent finite-field or nuclear-displacement tests of each observable. The generic assembly additionally has a comparison of its symmetric and Hellmann–Feynman forms. |

The screened finite-q head is `epsilon_inverse = 1 + v_q chi` for the
reducible charge response to the external perturbation; `epsilon` is its
inverse. A bare band-pair response and a reducible shell-charge response
therefore describe different perturbations. The fixed number or chemical
potential, spin channels, basis, external perturbation and normalization must
be matched before comparing them. [Adler (1962)](https://doi.org/10.1103/PhysRev.126.413), [Wiser (1963)](https://doi.org/10.1103/PhysRev.129.62), [Gonze and Lee (1997)](https://doi.org/10.1103/PhysRevB.55.10355)

<a id="general-time-and-statistical-conventions"></a>

#### Time and statistical conventions

`Frequency::Static` denotes equilibrium response. Helmholtz derivatives at
fixed particle number and grand-potential derivatives at fixed chemical
potential use different constraints. A causal real-time generating functional
is needed for retarded response; differentiating a static free energy is not
a replacement for it.

Retarded sources use `exp(-i omega t)` and `z=omega+i eta`, with `eta>0`.
Matsubara source frequencies are bosonic `i 2 pi n kT`. Products add source
momenta and frequencies. Mixed contour conventions and unequal Matsubara
temperatures are refused. This bookkeeping does not implement nonlinear
time ordering, Keldysh contour components or analytic continuation.

`generalized::spectral::SpectralPropagator` implements the bare density response
in a supplied orthonormal eigenbasis, for the Hamiltonian source `H+J V`:

```text
delta rho_mn = (f_n-f_m) V_mn / (z-(epsilon_m-epsilon_n))
```

The static and Matsubara-zero cases use regularized Fermi divided differences,
including diagonal and degenerate thermal occupations. Static fixed-number
response projects the chemical-potential direction. The collisionless
zero-frequency limit can differ from the equilibrium response. A matrix-free
`operator_action` provides `(I-chi0 K) delta rho` for a supplied interaction
kernel. It does not supply a frequency-dependent exchange-correlation kernel.
The screened solver described
below supplies the linear algebra for a caller-provided kernel.

`dfpt::thermodynamic::occupation_response` handles diagonal changes

```text
delta f = -theta [delta epsilon - delta mu
                  - (epsilon-mu) delta(kT)/(kT)]
```

with a shared fixed particle number, separately fixed channel populations,
or prescribed reservoir chemical potentials. It includes k weights and
requires a common reference temperature. The eigenvalue changes must already
contain the full induced Hamiltonian and moving-metric response. This is an
equilibrium channel, not a relaxation model. A temperature derivative and a
Luttinger thermal-potential source are distinct.

<a id="general-screened-solves-and-higher-orders"></a>

#### Screened solves and higher orders

`dfpt::generalized::screened::solve_source` solves
`(I-chi0 K) rho = chi0 V` using restarted complex GMRES. `solve_rhs` accepts an
already assembled **density** RHS; it does not apply `chi0` a second time.
The kernel must be deterministic and complex-linear in the same orthonormal
MO basis. In particular, a Hermitian-only density routine that conjugates its
input cannot be used unchanged for an arbitrary complex Fourier component.

The implementation uses two-pass modified Gram-Schmidt and unitary Givens
rotations, following the GMRES framework in the
[Netlib iterative solver templates](https://www.netlib.org/templates/templates.html).
It stores a bounded Krylov basis rather than materializing an N^2 by N^2
response matrix. `restart` is limited to 1 through 256. `ResponseSolverConfig`
supplies iteration, convergence, acceptance and divergence controls; its
orbital-gap and Jacobi settings are not used by this solver. No preconditioner
is currently supplied, so difficult near-pole problems may need more iterations
or fail convergence.

Every candidate is checked with a fresh application of the original operator.
Reported residuals are true `||b-Ax||/||b||`, rather than Arnoldi estimates.
Singular projected operators, non-finite values and failed convergence produce
errors. Reaching acceptance without the requested target tolerance produces a
warning. A zero RHS returns zero after validating frequency/reference
compatibility; this does not prove that the homogeneous operator is nonsingular.

`SpectralHierarchy` connects the same solver to the arbitrary-order hierarchy.
It dispatches the supplied kernel at the summed source frequency, while the
forcing builder supplies the complete Taylor-normalized density RHS.
Cached sector objects contain the frequency, not a precomputed factorization.
Nonlinear retarded forcing and contact terms remain physical backend work.

<a id="general-finite-q"></a>

##### Finite q

The propagator carries two band spaces, not one: a **bra** space (the rows, at
`k+q`) and a **ket** space (the columns, at `k`), built by `thermal_pair` /
`integer_pair` together with the transfer `q` they belong to. The response is
then

```
delta rho_mn(k+q, k) = [f_n(k) - f_m(k+q)] V_mn / [z - (eps_m(k+q) - eps_n(k))]
```

and three consequences are worth stating because each one is a way to get a
finite-q response wrong:

* **the matrix need not be square.** Two k points truncated to different band
  windows give a rectangular response, and the GMRES solve carries that shape
  through rather than padding it.
* **it is not Hermitian, and nothing symmetrizes it.** `delta rho_{mn}(k+q,k)`
  and `delta rho_{nm}(k+q,k)` come from different band pairs; the partner of
  the first is an element of the `q -> -q` block, not of this one. A gate
  asserts the anti-Hermitian part is nonzero.
* **the particle-number correction is a `q = 0` term.** A uniform shift of the
  chemical potential couples only to the uniform component of the density, and
  the induced density at `q != 0` integrates to zero over the cell, so the
  correction is identically zero there — skipped because it vanishes, not as
  an approximation. `is_uniform()` is decided by the content (`q == 0` and the
  two spaces equal), so a pair built at zero transfer still receives it, and a
  gate pins the q = 0 path bit-for-bit against the uniform constructor.

`SpectralHierarchy::sector` matches the summed source transfer against the
propagator's own instead of demanding either be zero: answering a finite-q
request with the `q = 0` propagator would report the uniform response under a
finite-momentum name.

<a id="general-internal-space"></a>

#### Internal space

`generalized::spinor::pauli_operator` constructs
`h0 I + hx sigma_x + hy sigma_y + hz sigma_z` in spin-major ordering, including
complex transverse spin blocks. Physical spin operators require the caller's
factor of one half; magnetic couplings also require their physical constants
and signs.

`nambu_hamiltonian` constructs the full-space BdG matrix
`[[h-mu I, Delta], [Delta^dagger, -(h-mu I)^T]]`, requiring Hermitian `h` and
antisymmetric `Delta`. Its particle-hole convention is `(c,c^dagger)` with
all orbital/spin states in each half. A reduced singlet basis has different
displayed pairing conventions.

These constructors do not implement a self-consistent SOC/Dirac reference,
gap equation, pairing functional, anomalous density response or Nambu
energy/observable double-counting corrections. The spectral density module
accepts a normal scalar or spinorial eigenbasis, not an unconstrained Nambu
density.

<a id="general-implementation-boundary-and-next-connections"></a>

#### Implementation boundary and next connections

| Sector | Implemented in this foundation | Still required for complete physical predictions |
| --- | --- | --- |
| Arbitrary order | Mixed Taylor hierarchy, sector cache, production static CPSCF adapter | Complete higher-order forcing and observable derivatives for each model |
| Finite T | Fermi spectral response; number, temperature and reservoir channels | Coupled thermal source builders for each production calculation |
| Dynamical | Retarded/Matsubara propagator, complex GMRES screened solve, frequency-resolved hierarchy adapter | Production reference/kernel adapters, causal nonlinear kernels and observable contact terms |
| Spinorial/relativistic | Complex Pauli source matrices and internal-space conventions | SOC/noncollinear/Dirac reference and consistent interaction kernels |
| Phonon/strain/electron-phonon | Source descriptors, momentum accumulation, hierarchy contract | Adapters to physical finite-q lattice, metric and mixed derivatives |
| Current/magnetic | Vector/spin source descriptors; complex normal-state propagation | Gauge-consistent current operators, diamagnetic terms and continuity checks |
| Superconducting | Validated full-space BdG operator constructor | Self-consistent pairing, anomalous response and conserving observables |

These modules expose Rust building blocks. They are not advertised as complete
new CLI/Python/ASE physics capabilities. The independently developed TD excited
Hessian sectors remain separate.

Implementations live in `src/dfpt/generalized.rs`, `src/dfpt/generalized/`, and
`src/dfpt/thermodynamic.rs`. The earlier `response::generalized` and
`response::thermodynamic` paths are compatibility re-exports. Existing CPSCF,
Taylor and excited-state code shared with other ongoing work remains in
`src/response`; this move does not duplicate those numerical kernels.

Tests use closed-form mixed sixth-order coefficients, the production CPSCF
solver on a two-level reference, analytic retarded poles, imaginary-axis
consistency, a rotated finite-T density, fixed-number invariance, independent
Fermi-distribution differences and BdG particle-hole symmetry. Numerical
differences occur only in validation oracles, not the implementation.

<a id="validation"></a>

<a id="general-generalized-response-validation"></a>

### Validation

Run on Linux, from the repository root:

```sh
CARGO_INCREMENTAL=0 cargo test --release --lib \
  --target-dir /var/tmp/gxtb-generalized-target -- \
  dfpt::generalized dfpt::thermodynamic response::solver:: --nocapture
```

The historical `screened.log` recorded the run after migration to `src/dfpt`
and addition of the screened solver. The historical logs are absent from this
checkout. Earlier development runs included superseded failures. The combined
filter covers new generalized and thermodynamic modules plus existing solver
regression tests. It does not validate every application, Python/ASE, or the
independently changing excited-Hessian sectors.

Before the migration, verified on Linux: the release build succeeded, and the
combined run passed all 44 tests (11 generalized-response, 3 thermodynamic-response,
and 30 existing solver tests), with no failures or ignored tests.

See [Generalized response foundation](#foundation) for implemented boundaries and mathematical
conventions. Build output is kept outside the repository and outside `/tmp`
to avoid collisions with other concurrent work.

## v0.4.8: degenerate frontier ensembles and Kramers projection

For a frontier block of dimension d, frozen-orbital Fukui densities use `P_frontier=C_block C_block^T/d`. Orthogonal changes of the block basis leave this density and its condensed populations invariant. The unit trace describes addition/removal of one electron as an equal-weight ensemble; a selected pure state would be a different convention.

For the molecular doublet active-space route, project the selected channel's Fock, the supplied SOC operator and the magnetic derivative into the frontier spatial block, and duplicate the common Fock in both spin sectors. The selected uniformly filled channel can retain a spatial degeneracy that an average with a broken-symmetry channel would split. Lift one-body operators into the one-electron or one-hole determinant basis with fermionic signs. Diagonalize SOC before considering the field. Let M_a be the magnetic derivative projected into an isolated lowest Kramers pair with its scalar trace removed. Then `G_ab=2 Tr(M_a M_b)/mu_B^2` is the invariant squared g tensor and its positive symmetric square root gives the Zeeman splitting tensor. This does not prescribe a unique pseudospin basis or include remote-state orbital relaxation. The implementation is a frozen spectator-channel model, not QDPT/NEVPT2.

The projection convention can be compared with the [ORCA magnetic-properties documentation](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/qdpt_magnetic_properties.html); the many-electron Hamiltonian and correlation treatment described there are not implemented by this active-space approximation. A single spin-1/2 tensor is undefined for a larger unsplit ground manifold without choosing a doublet. The tests include electron/hole pi angular-momentum limits and independent finite-field level splittings, as well as five real pi radicals rotated in space.

The collinear response uses the field units of `magnetic::field`: `mu_B=1/(2c)`. Its first-order shift is the mixed orbital-Zeeman/SOC energy derivative divided by `mu_B S`. Relative to the earlier `2 E^(B,lambda)/S` expression, the correction is a factor of c.
