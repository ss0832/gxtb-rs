# TD-g-xTB conventions (frozen)

This file freezes every sign/factor/normalization convention used by
`src/response/`. Tests assert against these definitions. Sources:
`<repo-root>/references_td/REFERENCES.md` (verified); the primary
equation template is DFTBaby (arXiv:1703.04049) App. B and the Niehaus TD-DFTB
review (arXiv:1603.02571) Eqs. 8–20.

## 0. Reference state

- Converged g-xTB SCF at fixed geometry, kT = 0 aufbau, integer occupations
  (fractional occupations → hard error).
- Closed shell: occupied `i,j` (n=2), virtual `a,b` (n=0), spatial MOs from
  `F C = S C ε` (`generalized_symmetric_eigen`). Open shell: per-spin orbital
  sets from `F^σ C^σ = S C^σ ε^σ`.
- The q-vSZP basis is fixed under density perturbations (its charge driver is
  the geometry-only EEQ-BC charge), so vertical response has no basis-response
  terms. ACP and H0(+anisotropy) are density-independent ⇒ zero kernel.

## 1. Amplitudes and transition densities

- Singles amplitudes `X` live on the occ→virt block; storage: flat
  `Vec<f64>`, index `k = i * n_virt + (a − n_occ)` (occupied-major).
- Normalization: TDA `Σ_ai X_ai² = 1`; RPA `Σ_ai (X_ai² − Y_ai²) = 1`
  (spin-adapted amplitudes; no occupation factors anywhere in `response/`).
- AO one-sided transition density (NON-symmetric):
  `D = C_v X C_oᵀ`, i.e. `D_μν = Σ_ai C_μa X_ai C_νi`.
- Symmetric / antisymmetric parts: `D_s = ½(D + Dᵀ)`, `D_a = ½(D − Dᵀ)`.
- Note: `OccVirtResponsePropagator::amplitudes_to_ao_density` is the CPHF
  helper and multiplies occupations (f=2) and symmetrizes — do not use it in
  `response/`; use the response-local transforms.

## 2. Kernels (all matrix-free; AO in, AO out)

Spin-resolved kernel blocks `K^στ[·] = (∂F^σ/∂P^τ)[·]`; real orbitals give
`K^αα = K^ββ`, `K^αβ = K^βα`.

- `K_rest[ΔP]` := `cpscf_analytic_kernel_apply(ΔP)` = response of the
  closed-shell Fock to a TOTAL-density perturbation = `½(K^αα + K^αβ)[ΔP]`.
  Valid for symmetric ΔP (it ends in `symmetrize()`).
- **Singlet kernel**: `𝒦^S[ΔP] = 2 · K_rest[ΔP]` (= `K^αα + K^αβ`; the spin
  factor 2 of `A^S = Δε + 2(ia|jb) − …`).
- **Triplet kernel**: `𝒦^T[ΔP] = K^αα[ΔP] − K^αβ[ΔP]`, computed as the α-Fock
  response of `ucphf_analytic_kernel_apply` at the closed-shell reference
  (`P_α = P_β = P/2`) with `δP_α = +ΔP, δP_β = −ΔP`. Coulomb-type channels
  (γ2/3/4, first-order, AES, D4, VSH) cancel identically; survivors are the
  W-spin channel and same-spin exchange.
- **Antisymmetric channel — default zero**:
  Coulomb-type channels see the density exclusively through
  symmetrized-Mulliken descriptors
  `q_A(ΔP) = ½ Σ_{μ∈A,ν} (ΔP_μν + ΔP_νμ) S_μν` (Niehaus review Eq. 16), which
  vanish on `D_a`; only the direct exchange can act there. The default is
  the TD-DFTB-consistent `Ê(P) = E(Sym P)` ⇒ `𝒦[D_a] ≡ 0`: `(A−B)` is diagonal
  (`Δε`), RPA reduces to the Hermitian Casida form `Ω = Δ^½ (A+B) Δ^½`, and the
  Tamm–Dancoff matrix holds one half of the electron–hole attraction.
- **`include_antisym_exchange`** (CLI `--time-odd-exchange`, Python
  `time_odd_exchange=True`): the exchange in the index order of its stage map,
  `F[D] = −⅛(stage[D] + stage[Dᵀ]ᵀ)`, so that `F[Dᵀ] = F[D]ᵀ` and
  `𝒦[D_a] = −¼(stage[D_a] − stage[D_a]ᵀ)` in each spin channel. Then
  `A = Δε + K_s + K_a`, `B = K_s − K_a`, `A+B = Δε + 2K_s` (unchanged, and with
  it every static property) and `A−B = Δε + 2K_a`. The sign follows from the
  symmetry `(μκ|λν) = (κμ|λν)` of real two-electron integrals, which moves an
  index between the image and the density: it ties `𝒦[D_a]` to `𝒦[D_s]`, and
  only this sign satisfies it (`response::kernel` tests, `1e-17`). The accuracy
  of the energies has not been assessed, and each run warns that they are
  likely wrong.
- Exactness gates: symmetric channel vs `SccFockKernelAction` (FD of the
  production Fock) and the production analytic kernel; triplet vs
  `ucphf_analytic_kernel_apply` at the closed-shell reference; `M` vs the
  defining adjoint identity `tr(D·stage[P]) = ⟨M[D], P⟩_F`; pair symmetry
  `⟨Y, 𝒦[X]⟩ = ⟨X, 𝒦[Y]⟩` on both conventions.

## 3. Operator products (closed shell)

With `Δε_ai = ε_a − ε_i` and MO projection `P_ov[M] = (Cᵀ M C)` restricted to
the (virt, occ) block:

```
TDA:    (A X)_ai   = Δε_ai X_ai + P_ov[ 𝒦[D] ]_ai
        (A+B) X    = Δε X + P_ov[ 𝒦[D + Dᵀ] ]
        (A−B) X    = Δε X + P_ov[ 𝒦[D − Dᵀ] ]
        A X        = ½[(A+B)X + (A−B)X]
```

Default convention (`𝒦[D_a] = 0`): `𝒦[D] = 𝒦[D_s]`, `(A−B) = Δε` diagonal,
`A = Δε + ½·P_ov[𝒦[2 D_s]] = Δε + P_ov[𝒦[D_s]]`, and RPA solves the Hermitian
`Ω = Δ^½ (A+B) Δ^½`, `Ω Z = ω² Z` (Casida's original form, review Eq. 8).
With `include_antisym_exchange` the `𝒦[D_a]` terms enter and `G = A−B` is not
diagonal. RPA then solves `(A+B) G u = ω² u` in the metric `G`
(`uᵀGu = 1`, `X−Y = √ω·u`, `X+Y = ω^{−½}·Gu`), with both dense matrices for a
small space and by block Davidson iterations for a larger one.

`𝒦` = `𝒦^S` (singlet) or `𝒦^T` (triplet, with `𝒦^T_x` its exchange part).
Open shell (UHF-TDA): amplitudes `(X_α, X_β)`, spin-conserving; the operator is
`UcphfSystem::operator_apply`-shaped with the response-local (no-occupation)
transforms and the full spin-coupled kernel.

- A is symmetric in the plain inner product `Σ_ai X_ai Y_ai` (canonical MOs +
  kernel pair symmetry). Davidson works in this metric.
- RPA solved with the Stratmann–Scuseria paired subspace using the (A±B)
  products above; `ω² < 0` (triplet/RPA instability) is detected and reported,
  never silently ignored.

## 4. Properties

- AO dipole matrices `d^κ_μν = ⟨μ| r_κ |ν⟩` (length gauge, origin 0; transition
  moments are origin-independent because `tr(D S) = 0`).
- AO velocity matrices `p^κ_μν = ⟨μ| ∂_κ |ν⟩` = −(ket-center derivative of the
  overlap block); antisymmetric.
- Transition dipole (singlet): `μ_n = √2 Σ_ai V_ai [Cᵀ d C]_ai` with `V = X`
  (TDA) or `V = X+Y` (RPA). Triplet: `μ_n ≡ 0`, `f_n ≡ 0`.
- Oscillator strengths: length `f_L = (2/3) ω |μ|²`; velocity
  `f_V = (2/(3ω)) |√2 Σ V_ai [Cᵀ p C]_ai|²` (diagnostic; equals f_L only in a
  complete basis).
- Static polarizability: CPHF (ω=0) with dipole RHS via the existing
  `solve_cphf` / `UcphfSystem::solve`. The perturbation/observable operator
  `H'^κ = ∂F/∂F_κ|_P` is built analytically
  (`GeneratedSccPotential::field_coupling_fock`: charge shell-potential map +
  AES dipole channel per unit field — both linear in `F`, constant in `P`).
  Factor convention is pinned by the finite-field tests
  (`α = dμ/dF = −∂²E/∂F²` via the production `--efield` path).
- Exact identity used as an end-to-end gate: SOS over all RPA roots
  `α_κλ = 2 Σ_n μ^κ_n μ^λ_n / ω_n` equals the CPHF α (dense solve, small
  molecules). TDA does not satisfy this identity — documented, not asserted.

## 5. Excited-state gradients (Furche–Ahlrichs Lagrangian, TB form)

Template: DFTBaby Eq. Collinear spin response–B74 (TDA = Y:=0, PySCF-style).

- Lagrangian `L(X,Y,Ω,C,Z,W)`; stationarity in C gives `Q_pq` (transformed MO
  derivatives), the Z-vector equation `Σ_jb (A+B)_ia,jb Z_jb = Q_ai − Q_ia`
  (solved with the existing `solve_cphf` CG — the operator is the same), then
  W multipliers and the assembly Eq. B74 with the unrelaxed difference density
  `T` (occ-occ, virt-virt), `Z`, `W`, and per-term geometry derivatives of
  `H`, `S`, and the kernel contracted with `(X±Y)⊗(X±Y)`.
- **g-term (g-xTB-specific, absent in TB literature)**: the kernel is
  density-dependent through the charge channels, so Q gains
  `g[(X+Y),(X+Y)]`-type contributions with `g = ∂³E/∂P³`. Fully CLOSED-FORM
  (`response/third_derivative.rs`, no finite differences in production):
  γ3 onsite/τ3 two-body/γ4 polynomial `d²v` formulas; first-order switch via
  `S'''` (`d3switch_first_order_dq`); D4 pairwise weights via
  `ζ'''`/`G'·ζ''` (`d4srev_pairwise_reference_weight_thirds`; CN frozen under
  density perturbations); unified exchange via the exact affine-λ +
  pure-quadratic-vsh identities `g_x[D,D] = 2·[direct(D;q+dq) − direct(D;q)] +
  2·vsh(D)`. Zero channels: γ2/reference, repulsion (linear zeff), AES, spin-W,
  field, ACP/H0. The density-direction second difference lives on as the test
  reference.
- **Kernel-geometry term `c_R = ∂⟨D,𝒦[D]⟩/∂R`**: fully CLOSED-FORM
  (`response/kernel_geometry.rs`): per charge channel
  `∂c/∂R = dq·(∂H/∂R|_q)·dq + (d²v[dq,dq])·qdot + 2·(dv[dq])·ddq` (total
  symmetry of `∂³E/∂q³` reuses the g-term shell vectors); AES = the extracted
  production `F_R` AES sector (`aes_fock_geometry_terms`) evaluated at the
  Transition multipole pair (linear in `(y, dy)`; the pair is the exact affine
  difference `build(P+D) − build(P)` — the multipole builder is affine in the
  density, so this is the directional derivative with zero truncation);
  exchange = `kfock_unified_with_adjoint` adjoint contractions of
  `2·E_kf(D;λ(q)) + 4·E_bil(P,D;δλ(dq))` with `dS/dR`, `dγ^MFX/dR`,
  `dbocorr/dR`, and the dynamic-λ chains (base λ and `kq` are geometry
  constants). The `F_R(P±εD)` difference lives on as the test reference
  (per-channel gate at ≤1e-13).
- Geometry derivatives reuse the frozen_total/relaxed_total per-term paths,
  reweighted by T/Z/W/transition densities; the q-vSZP basis geometry response
  (EEQ-BC chain) rides the same seams as the ground-state gradient. No CPSCF
  beyond the single Z-vector solve.
- Gates: analytic dω/dR vs central FD (step 1e-3 Å) MAD/RMS ≤ 1e-5 Eh/bohr;
  translation sum rule `Σ_A ∇_A ω = 0`.

## 6. Units

Internal: Hartree/bohr throughout. Reporting: `ω` in Eh, eV
(×27.211386245988), nm (45.56335252907/ω_Eh); spectra tool emits (eV, f) pairs
with Gaussian broadening σ in eV.
