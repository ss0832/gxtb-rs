# Development record

The implementation and audit ledger, historical audits, performance measurements and the release records of 0.4.5 and 0.4.6. These describe earlier states of the code; present behavior is documented in the user guide and the topic chapters. The raw logs and JSON files the measurement chapters cite by path are not distributed.

Contents:

- [gxtb-rs v0.4.0 — development record (implementation history and audit ledger)](#gxtb-rs-v040--development-record-implementation-history-and-audit-ledger)
- [Historical implementation audits](#historical-implementation-audits)
- [Performance and measurement records](#performance-and-measurement-records)
- [Scaling measurements and implementation history](#scaling-measurements-and-implementation-history)
- [Unified NN inference performance](#unified-nn-inference-performance)
- [NN-xTB Hessian: the frozen part by local second-order adjoints](#nn-xtb-hessian-the-frozen-part-by-local-second-order-adjoints)
- [Static-block default checkpoint (historical)](#static-block-default-checkpoint-historical)
- [NN-xTB Hessian: fixed-centre shell-pair blocks and streamed slopes](#nn-xtb-hessian-fixed-centre-shell-pair-blocks-and-streamed-slopes)
- [H0-anisotropy fused value+centre pass](#h0-anisotropy-fused-valuecentre-pass)
- [Overlap and ACP fused value + gradient + response passes](#overlap-and-acp-fused-value--gradient--response-passes)
- [AES derivative gauge reuse](#aes-derivative-gauge-reuse)
- [v0.4.2 snapshot re-measurement](#v042-snapshot-re-measurement)
- [The primitive-cell Fock block-sparse storage and the 1024-atom target — design for review](#the-primitive-cell-fock-block-sparse-storage-and-the-1024-atom-target--design-for-review)
- [v0.4.5: default-build checkpoint metadata fix](#v045-default-build-checkpoint-metadata-fix)
- [v0.4.6: release build memory](#v046-release-build-memory)

## gxtb-rs v0.4.0 — development record (implementation history and audit ledger)

The normative specification is [design.md](design.md#gxtb-rs-v040--spec-normative-specification-the design). This document is a factual record of what was implemented, verified or withdrawn and when; it defines nothing.

### Pure magnetic fourth response

The molecular `X(B,B,B,B)` implementation and its API/validation gates are
documented in [hypermagnetizability](excited-states-and-magnetism.md#hypermagnetizability). It uses
analytic Taylor energy and coupled second-order CPSCF for restricted and
collinear unrestricted integer occupations. periodic hypermagnetizability explicitly defers the
periodic fourth-order covariant magnetic Bloch response. Finite-temperature
occupation response retains the existing metallic DFPT deferral.

### 1. Commit history (v0.4.0 track)

| Commit | Content | Verification |
|---|---|---|
| — | **** (122) The direct-minimization SCF mixers `gdm`, `soscf`, `adiis-cdiis-soscf`, `adiis-gdm` on every SCF the code runs, SOSCF's Hessian action with the analytic SCF kernel at the current density (kernel template built before the SCF), and the auxiliary-Hamiltonian engine (kT > 0, k points, DC) with the exact Newton–Krylov Jacobian `J v = 𝒦[𝒟[v]] − v` (Daleckii–Krein with the Fermi-level shift; closed-form stable divided difference); the Fermi / k-point / DC density steps refactored bit-identically. (121) broken-symmetry exchange coupling on three surfaces, and the spin-polarization energy of every `force_unrestricted` M_s = 0 state restored (the final state carried spin moments only for multiplicity ≠ 1). (120) The C1111 FOEC gate on the analytic route and the provenance fix it needed; audit report-only items fixed at the root. | Hessian action 4.2e-10 / 1.2e-10 and the Jacobian 8e-12 … 2.6e-11 relative against Richardson differences; cold starts reach the production energy to ≤ 1.2e-14 Eh (SOSCF 5–7 cycles, quadratic); pbc_kscf, dc_gxtb, dc_periodic, stability, pbc_field_unrestricted unchanged; broken-symmetry exchange coupling 7/7 (separated sites `J = −2.6e-15` Eh); C1111 +14.50005556 Eh/bohr³, Analytic, Richardson ratio 3.807; check / clippy / `--features python` / rustdoc clean; Python 20 passed; CLI matrix 27749 invocations, 0 failed |
| — | **tests/acp_derivative_pieces: the dipole asserted per fixture kind (Some on a molecule, None on a cell), the periodic fixture parsed from the literal.** The periodic bit-parity test had failed since d46f0d5, whose fingerprint expected a dipole from every fixture; the fixed-name temp file was the race `thread_determinism` lost to | 3/3 pass; reported by the perf-survey session |
| 6246368 | **The periodic OPEN-SHELL cubic and quartic force constants landed (periodic open-shell response), and the D4 lattice sum the `g` and `h` kernels were missing, fixed.** An open-shell Γ cell takes the per-spin `2n+1`/`2n+2` engines (no k stack); the closed-shell pattern cubic now reports the `FiniteDifference` provenance its warning announced. The D4 SCF-charge arm of `g` (diagonal and bilinear, `response::third_derivative`) and of `h` (`response::fourth_kernel`) summed the home cell only while the periodic SCF potential and the second-order kernel sum the 60-bohr lattice with self-images — every periodic cubic and quartic force constant before this commit carried it, closed shell included; molecules bit-identical | NH₂ cell: per-spin pair object vs the periodic UCPHF kernel / spin Focks / spin `F_R` / functional 1.5e-16 … 1.0e-14; cubic vs the Richardson difference of the periodic UHF Hessian **3.8e-8 on 0.157** (ratio 4.13; was 1.8e-6 before the fix); quartic vs that of the periodic cubic **9.6e-11 on 0.565** (ratio 4.000, asymmetry 3.8e-14); AES on → `FiniteDifference { step: 1e-3 }`. Localized by measurement: gradient = energy difference 1e-11, functional third coefficients = fixed-(P, W) differences 1e-11, production `g` vs the functional 1.7e-2 → 9.3e-16. `g`/`h` vs the functional on the NH₂ / NaCl cells 4.6e-14 / 1.3e-16 / 8.7e-16 / 9.7e-16 (default-tier gate, 94 s). NaCl periodic cubic 1.5e-8 (AES on) / 2.6e-8 (off). Molecular cubic 6/6, quartic 4/4, bitparity strict 5/5; clippy all-targets, rustdoc, python clean. Costs: 7 cubic triples 64 s, 5 quartic quadruples 4676 s, the gate file 7760 s. The closed-shell NaCl periodic quartic gates (`#[ignore]`d) were still running at commit time |
| — | **The perf survey (CHANGELOG, design §12 with the open items and their routes).** | docs only |
| 22d8255 49b4c30 27df7b0 e942bf1 72bb10a 8b15a82 | **The perf survey, six bit-identical commits (cherry-picked from perf-survey).** Per-sector profile scopes and a CPU-clock probe; the truncated Jet convolution skips exact-zero factors (finite operands only); shell-pair integral kernels for the Jet folds; the CPCM-X Hessian shares its value factorization and Jet cavity; the ADIIS model without its difference vectors; the frozen AES interaction over all moment sets on one set of geometry kernels | `to_bits` gates + end-to-end bit dumps (731 + 731 + 1 + 81 + 72 values identical); one frozen cell triple 1116 → 107 s, open-shell cubic tensor 627 → 57 s CPU, benzene CPCM-X Hessian 2448 → 1098 s CPU, periodic SCF peak RSS −5 %. On main: check/clippy/python clean, lib 555 passed, thread_determinism 4/4, analytic_cubic 6/6, cpcmx_shared_factorization 3/3, bitparity strict 5/5 |
| — | **`--dc` and `--static-state` stop dropping the requests they were given; `--dc --stress` is wired (integrated from the `--dc` session).** Both paths left the driver chain early, so every cross-flag rule downstream never ran (measured before: `--dc --gamma` exit 0 with no γ printed, `--dc --ir` an ordinary full-system IR table under a DC banner, `--dc --opt` 105 L-BFGS steps on the ordinary gradient, `--dc --stress` a full stress computed and discarded). `DC_HONOURS` is one classified allow-list (orbital/response family: DC never forms the full-system MOs; derivative/re-entrant family: stage 2B), folded with trunk's own `--dc` list, its `--unrestricted` entry kept; `--dc --stress` routes to `dc::dc_stress_report`. `--static-state` refuses a non-neutral-singlet request, a cell, every property driver and every SCF knob by name | `--dc --stress` reproduces the production Γ stress digit for digit in the single-subsystem limit (0.38 s against 1.09 s before); rustdoc `-D warnings` clean; the merge's silent duplication of the `--td-full/--td-triplet require --td N` matrix row (the round's copy beside trunk's) found by the staleness assert and removed (161 needles scanned, no other duplicate); clippy `--all-targets` and `--features python` clean; matrix default tier 27280 invocations, 5120 results, 22160 documented refusals, 0 failed |
| — | **Warnings at the root (integrated from the dead-code worktree): 169 `dead_code` exemptions → 66, every `unused_imports` / `unused_assignments` allowance removed.** The census re-run against the compiler (every exemption stripped, `cargo check` for the plain lib and for `--test`): 92 exemptions that suppressed nothing deleted; test-only readers carry `#[cfg_attr(not(test), allow(dead_code))]` (63 sites); 3 plain allows remain, each named; the items dead in both builds decided one at a time (five one-line wrappers and two legacy `tau3_offsite` derivatives deleted, `h0_raw_multipole_spherical_block` wired into a new bit-identity gate) | `cargo check --all-targets` 0 errors / 0 warnings on the round's tree; the patch applied by three-way merge onto an earlier change without conflicts |
| — | **Strings: 156 collapsed continuation runs repaired in 92 literals across 31 files (integrated from the string-reflow worktree).** Heredoc-generated patches had eaten backslash-newline continuations, leaving the continuation line's indentation inside the literal; all 366 fingerprinted runs were read, 210 left alone by name (the `--help` column layout, `\x20`-guarded spaces, shared report columns) | Every literal re-evaluated as rustc does: no internal 4+ space run outside the deliberate set; whitespace-only diff, non-ASCII set unchanged in all 31 files; build `-D warnings`, 13/13 features, cli_matrix consistency 4/4 |
| — | **The open-shell excited-state track completed — the UHF-RPA gradient, UHF higher roots of the Hessian, and the UHF-RPA Hessian (theory §20.9).** `(A−B) = Δ` over α⊕β, `V⁻^σ = ω(Δε^σ)⁻¹V⁺^σ`, `T^σ = ½(V⁺V⁺ᵀ + V⁻V⁻ᵀ)`; higher roots through the extracted `projected_minres` over α⊕β; the paired `Ω = Δ^½(A+B)^UHFΔ^½` with `(A+B)^UHF = 2𝒜^UHF − Δ` and per-spin canonical rotation rates | Embedding of a closed shell: 2.2e-16 / 2.8e-16 Eh/bohr (singlet / triplet RPA gradients); CH₃ UHF-RPA gradient roots 0, 1 vs Richardson FD **2.94e-9 / 2.67e-9** Eh/bohr (ratios 4.16 / 3.90); UHF-TDA root 1 Hessian 2.1e-8 on 0.716 (|ratio − 4| ≤ 0.085); UHF-RPA Hessian roots 0, 1 **4.6e-8 / 2.1e-8** on 0.776 / 0.733, `ω^b` vs the gradient 1.5e-12 / 1.2e-12; 19 library gates pass |
| — | **tests/thread_determinism: the periodic fixture parsed from the literal.** The one-off failure was a temp-file race (two concurrent tests writing and reading the same fixed-name file; `fs::write` truncates first); the bit-parity invariant held in the reproduced failure itself | Reproduced 1 in 158 runs of the file under load and 2 in 300 of the two-test binary before; the earlier non-reproductions ran with `--test-threads=1`, which removes the race by construction |
| — | **Gates: the clippy and rustdoc failures an earlier change introduced (integrated from the gate-fix worktree).** A redundant closure in `magnetic/roa.rs`; 15 intra-doc links (an unresolved `[experimental]`, an ambiguous link, links to public items fully qualified, nine links to non-public items demoted to code spans). No allow attributes | clippy `-D warnings` and rustdoc `-D warnings` clean |
| — | **Raman optical activity (Raman optical activity) on three surfaces; the FOEC audit.** `∂α/∂R`, `∂G′/∂R`, `∂A/∂R` at the laser frequency are SECOND-order objects: the missing piece was the odd sector of a static-dynamic pair, closed form in the fixed-projector TDHF (theory §27.7–27.9, `second_order_pair_response_static_dynamic`); `magnetic::moment_geometry` the geometry derivatives of `r`, the second moments and `L` about a fixed origin; Barron invariants and the CIDs per Eckart mode (`--roa W`, `roa`, `get_roa`, row `roa` wired). FOEC: the full second-order response gate ran 3 h 41 min and then failed on a stale `Strain` refusal in `FourthOrderFrozen::validate`, now accepted and checked before any SCF (`check_kinds`), with stage timings (`MEASURED [quartic-engine]`) | H₂O₂ at ω = 0.02: analytic Cartesian derivatives vs Richardson differences of `optical_activity`, `∂α` 3.7e-10 / 1.9e-10, `∂G′` 1.1e-9 / 2.8e-9, `∂A` 6.7e-10 / 1.6e-9 relative; water ROA invariants structural zeros (~1e-16); Python 21 passed; matrix 27282 invocations, 0 contract breaks. The C1111 subset gate's stage timings: pending the perf-survey integration (the quadruple cost it measures is being cut there) |
| — | **The optical-activity tensor `G′(ω)` landed without eigenstates (optical activity, `magnetic::optical_activity`; `--optical-activity W1[,W2,...]` [`--optical-activity-origin`], `optical_activity`, `get_optical_activity`, row `optical-activity` wired); ROA intensities named as Raman optical activity (`--roa` refuses with both missing halves).** `G′_ab(ω) = −(2/c) Σ_ai m_ov[b]_ai D_a,ai` with `D = ωΔ⁻¹Z` the odd half of the paired Casida response (theory §26), `L` about an explicit gauge origin (length gauge, origin dependence measured) | Chiral H₂O₂: response vs the COMPLETE-manifold sum over states (21 RPA states) **2.1e-14, 6.4e-13, 1.3e-12** over `ω = 0.04, 0.02, 0.01`; isotropic `G′(0.02) = +2.913340e-6 (G'/omega +1.4567e-4; G'_xy = -2.8088e-4 the largest component)`; `O(ω)` ratio 4.18; water isotropic 1.9e-17 of the tensor (structural zero); 1-bohr origin shift 2.5e-2 of `\|G′\|` (reported). Python 20 passed — the optical-activity parity on H2O2 with the achiral zero on water and the open-shell refusal, wiring, stubs, attributes, registry; matrix 27516 invocations, 0 contract breaks, every documented refusal reached; 699 new invocations of the three flags |
| — | **The finite-`q` dielectric function `ε_L(q) = 1 − (4π/\|q\|²) χ(q)` landed (the finite-q dielectric response, `dfpt::field_q`; `--dielectric-q N1 N2 N3 --dielectric-q-point Q1,Q2,Q3`, `dielectric_at_q`, `get_dielectric_at_q`, row `dielectric-q` wired).** The plane wave is the q-modulated shell potential `v_s = e^{iq·τ_{A(s)}}` on the `(k+q, k)` layout (the column-phased map the q-phased kernel already owns), solved with `RouteBKernel`; `χ(q)` from the induced Mulliken charges. The kernel's own plane-wave head measured 0.56–0.73 of the bare one on rock salt (present, damped by `γ₂`), so the test-charge `1/(1 + vχ)` is out of range there (`1 + vχ = −0.63, −2.57, −2.94`) and is reported as a diagnostic; design §13's `ε_L` is the number (theory §25) | Γ cross gate (the same response solved on the `[2,1,1]` supercell at Γ with the production CPHF and Γ kernel, shell by shell) **1.8e-14**. Rock salt `ε_L = 2.63, 4.57, 4.94` at `q = ½, ⅓, ¼` vs `d/dk` `11.3, 5.98, —` (its Hermiticity screen refuses `[4,1,1]`); `[2,2,2]` 2.66 vs 4.24, `[3,3,1]` 3.62 vs 3.17 (gap 0.87 → 0.25 along `b₁`, 0.14 best sampled; the `[6,1,1]` SCF refuses as too skewed). `\|Im ε\|/\|ε\|` ≤ 3e-10, `ε(−q) − ε(q)*` 2e-15. LiH chain `ε_L(½) = 1.3631317108`, `ε_L(¼) = 1.4394450065` vs `ε∞_xx = 1.119209 (a chain in a vacuum box: the plane wave's 4π/|q|² sees the whole box, the d/dk route the chain — recorded, not compared)`. Python 20 passed — the finite-q parity on the LiH chain (native, ASE, ε(−q) = ε(q)*, the Γ-lattice refusal), wiring, stubs, attributes, registry; matrix 26817 invocations, 0 contract breaks, every documented refusal reached; 462 new `--dielectric-q` / `--dielectric-q-point` invocations and one probe |
| — | **The periodic `β` "standing defect" is the interchange identity (23.15), the residue is a reported diagnostic, `β^cell` reaches the three surfaces (`--periodic-beta N1 N2 N3`, `periodic_hyperpolarizability`, `get_periodic_hyperpolarizability`, row `periodic-beta` wired), and the collinear OPEN-SHELL cell gets the per-spin assembly (open-shell periodic β, `dfpt::field_beta_unrestricted`, routed on the reference).** Component by component the symmetric 2n+1 and Hellmann–Feynman routes agree on every diagonal component and differ on the mixed ones by exactly `s_F f Im Σ_k w_k (∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a])` — the imaginary part of a grid sum of total `k` derivatives (a quadrature residue of the BvK grid, zero on the diagonal and in the dense-`k` limit), which the real-part diagnostic `covariant_imaginary` could not see. Neither route was wrong. The per-spin assembly: every per-`k` object per channel with `f = 1`, the coupled UCPHF kernels, `unrestricted_g_bilinear` contracted per channel, nothing else | Gate 4 rewritten to the identity (un-ignored): `\|β^sym − β^HF − Δ\|` **4.893e-2 on 8.163e3 (5.995e-6)** on `[3,1,1]` and **3.196e-5 on 1.510e2 (2.117e-7)** on `[2,2,2]`, in both cases equal to the floor at which the routes agree with the covariant pieces dropped; `Δ` on the diagonal 0.0 exactly; symmetric Kleinman 1e-16. The four other `field_beta` gates unchanged. Grid probe (distorted NaCl): route gap 53 % `[3,1,1]`, 23 % `[2,2,2]`, 17 % `[3,3,1]`, 14 % `[3,3,3]`, `β_xxx` agreeing to 6e-6 / bit for bit throughout. LiH chain `[1,1,1]`: `max \|β\| = 2.292310e3`, residue a structural zero; `[3,1,1]` residue 2.6e-16 (a structural zero on a chain: every mixed component vanishes by symmetry). Open shell: closed-shell limit (distorted NaCl `[2,2,2]`, `force_unrestricted` vs restricted) **3.955e-10** on 1.510e2 (covariant leg 8.2e-8 on 1.1e3, interchange residue 35.31712 on both, α^cell_xx 75.500243777 vs 75.500243779); H₃ doublet big box 2.550e-2 (20 bohr) → 7.195e-3 (30 bohr) against the molecular open-shell `β`; H₃ chain `[3,1,1]` `\|β\| = 9.569004e1 (β_xxx = −95.69, covariant leg 167.2, α^cell_xx 16.35)`, residue 1.9e-22 relative. Python 20 passed — the periodic-beta parity on the polar LiH chain, wiring, stubs, attributes, registry; matrix 26355 invocations, 0 contract breaks, every documented refusal reached; 229 new `--periodic-beta` invocations |
| — | **The magneto-optical (Faraday / Kerr) response landed as the magneto-optical response — `spin::magneto_optical`, `--moke W1[,W2,...]`, `magneto_optical`, `get_magneto_optical`, row `magneto-optical` wired; the oracle named for the spinor dynamic polarizability.** `α^{MO}_{ab,k}(ω) = −Σ_σ s_σ Tr(Λ^k A^{(ab),σ})`, the `a↔b`-odd part of `∂α_ab(ω)/∂λ_k` (`½[α_ab − α_ba] = i α^{MO} λ`); `A^{(ab),σ}` the antisymmetric DC second-order density of `F_a(−ω)F_b(ω)`, bilinear in `Z` and the odd half `D = ωΔ⁻¹Z` (closed form under `A − B = Δ`), algebraic — no second-order solve (theory §33.7 written first). `unrestricted_dynamic_legs` exposes `Z^σ`, `δP^σ` and the coupled field Fock per channel | Water cation at `ω = 0.02` Eh (`ω₁ = 0.128292`): `0.0` exactly at `ω = 0`; scale `2.664805e-4`; `a↔b` defect `1.3e-17` (measured); linearity in `ζ` `0.0 exactly`; rotation covariance `6.9e-18`; `O(ω)` ladder `−1.3324022685e-2 → −1.3051711247e-2 → −1.2985189516e-2` (pivot `α^{MO}_{xy,z}`), Richardson ratio **4.094**; closed shell / `N_α = N_β` / `ω ≥ ω₁` refused by name. ORACLE-GATED since the spinor dynamic polarizability (theory §32): the Richardson `ζ`-difference of the antisymmetric `α(ω)` of the spin–orbit spinor state on the TD-convention functional reproduces `α^{MO}_{xy,z}` to `5.2e-10` on `2.665e-3` (water cation, `ζ_O = 2e-2`, `ω = 0.02`, ratio 4.43); a reference converged on the covariant spin-orbit coupling in the spinor Fock functional misses it by 24.5 %. Python 21 passed — parity on the methyl doublet at 0 and 0.02 Eh, wiring, stubs, attributes, registry; matrix 26126 invocations, 0 contract breaks, every documented refusal reached; 228 new `--moke` invocations |
| — | **The open-shell Cotton–Mouton effect landed (open-shell Cotton-Mouton) — `magnetic::cotton_mouton_uhf`, `cotton_mouton_hypermagnetizability` dispatches on the reference; `--cotton-mouton --uhf N`, `cotton_mouton(uhf=)`, `get_cotton_mouton` on a radical return `η`.** The closed-shell assembly per spin channel (theory §33.5): per-channel propagators (`f = 1`), pair-local kernels coupled across the channels, exchange per channel with weight 2, the OFX chain on the total charges, `W^σ = P^σF^σP^σ`; a two-block anti-Hermitian sector, the mixed pair split over an `AntiHermitianKernel` trait, the frozen second-order Fock per channel | Closed-shell limit (water forced unrestricted vs restricted): 15 rows ≤ 1.2e-11 rel, `E^{(BBF)}` 3.9e-16 on 1.2e-4, `η` 1.0e-11 (20 components). Water cation: `E^{(BBF)}` vs `−∂χ/∂F` 6.3e-8 (ratio 3.988); `η` vs the second field difference of the unrestricted `χ` **9.6e-7** over 20 components (scale 8.8e-3, pivot ratio 3.995), `Δη = −7.9891742840e-4` vs `−7.9891705474e-4` (4.7e-7); identities on the doublet 1.5e-16 / 7.6e-17 / 2.0e-20 / 2.7e-15 / 7.4e-12 / 7.9e-14; leg residuals 9.8e-15 / 1.3e-15; channels differ 9.1e-2 on 8.5e-2 |
| — | **The linear magnetoelectric response landed (the magnetoelectric response) — `spin::magnetoelectric`, `--magnetoelectric`, `magnetoelectric`, `get_magnetoelectric`, row `magnetoelectric` wired.** `α^{ME}_{ab,k} = −E^{(F_a, B_b, λ_k)} = Tr(Λ^k A^{(BF),α}) − Tr(Λ^k A^{(BF),β})`, the open-shell Cotton-Mouton mixed pair contracted with `Im(ζ L_k/2)` (2n+1; every frozen term vanishes, `H_SO` on-site and field-free); exactly linear in `ζ`; RMC/GC and nuclear terms omitted by name | Water cation: oracle (the electric-field derivative of the `g`-tensor contraction, Richardson) **7.2e-10** relative on `α^{ME}_{xx,z} = +1.8117729341e-4` (ratio 4.011), `max |α^{ME}| = 1.811773e-4`; linearity in `ζ` 0.0 exactly (bit for bit: the λ leg is a Hellmann–Feynman index and nothing else carries ζ); rotation covariance 4.3e-18 on 1.8e-4; O₂ structural zero ≤ 8e-20; closed shell and `N_α = N_β` refused by name |
| — | **The open-shell (UHF-TDA) excited-state Hessian is right and returned — the 09-21 refusal retired.** One line: the rotation of `T` used the amplitude `X` (`U X̃ + X̃ Uᵀ`, the D-type pattern) instead of `T̃` itself. Found by three levels of bisection against the shipped gradient's exposed Lagrangian pieces: groups (Fock 2.08e-1, Pulay 3.5e-2, coupling exact) → halves (operator halves exact, density-response halves wrong) → `T`/`Z` split (`⟨dT, F_R⟩` largest). Higher roots and UHF-RPA stay typed refusals | CH3 doublet, full gate vs Richardson FD of the shipped UHF-TDA gradient 4.489e-8 on 7.612e-1 (ratio defect 0.090), permutation asymmetry 5.4e-12 (was 7.174e-2), translation 1.7e-12, `ω^b` 1.0e-12; groups after the fix 6.7e-8 / 2.3e-8 / 4.6e-9; every half ≤ 3e-8 |
| — | **The Cotton–Mouton constant (`cotton_mouton_constant`, `--cotton-mouton-temperature`, `temperature=` on Python/ASE), the electronic g-TENSOR (`spin::g_tensor`, the g-tensor, `--g-tensor`, `g_tensor`, `get_g_tensor`, row `g-tensor` wired), the merged trunk's parity debt (16 Wired rows claimed: 9 default-budget parity tests, 7 `@slow`), the closed-shell `--anisotropy` NaN → typed refusal and `moment_deviation: Option`, the stale the Cotton-Mouton hypermagnetizability refusal test, the magnon floor, three lints** | CM constant: `SO(3)` quadrature vs contractions 1e-13, `k_CM` prefactor 6.18386e-14 vs published 6.18381e-14, rotation invariance 2.8e-14, Langevin exactly 1/T; water `_mC = -3.065012e-23`. g-tensor on NH: `Δg_∥` 1e-74, `Δg_⊥ = +4.0675377952e-5`, oracle +4.0675376067e-5 (ratio 4.015, gap 1.9e-12 (4.6e-8 relative)), covariance 1.8e-19 on 4.1e-5, translation 2.4e-19. The default-tier matrix runs 25670 invocations with 0 contract breaks and every documented refusal reached (one new probe for the three-way `--berry-dipole-mu` + `--berry-dipole-doping`). The Python selection (parity, wiring, stubs, attributes) is green after three further fixture corrections the runs demanded: the hydrogen chain of the transport parity at the Rust gate's spacing (its 4.8-bohr family was not closed), the `g`-tensor parity's D3h degeneracy at the fixture's own six-decimal precision, and the radical magnetizability wiring test's electron count (g-xTB is valence-only: CH3 has 4 + 3 electrons, not 5 + 4). Two wrapper defects found on the way: `magnetizability(numbers, positions)` defaulted to `uhf = 1` (now `0`, as every molecular entry point), and `boltzmann_transport`'s wrapper passed its temperatures POSITIONALLY into a helper whose fifth positional slot is `params` (now by name; `berry_curvature_dipole` had copied the pattern). |
| — | **The Berry curvature dipole landed (the Berry curvature dipole) — `dfpt::berry_dipole`, `--berry-dipole`, `berry_curvature_dipole`, `get_berry_curvature_dipole`, row `berry-dipole` wired.** Fermi-surface form, exact `d/dk` velocities, per-band abelian flux recovered from the unitarized band-group Wilson loop (`Θ − i[Φ̄_a, Φ̄_b]`; bands grouped only where a link swaps more than a quarter of the weight, `BERRY_DIPOLE_MIX = 0.25`, measured: a `[σ, σ*]` group at `1e-2` left 6e-6 on a centrosymmetric zero), Boltzmann's window and `μ` | Diatomic in a 10-bohr box, `[2,2,2]`, 300 K, 0.5 hole/cell in the isolated σ band (the H₆ octahedron's `T_1u` nodal lines gave plaquette fluxes of 0.75–2.99 π and a 7e-3 "zero"; a 7-bohr LiH box leaks its group across every link): `D_4h` H₂ max `1.6e-18 /bohr (H2 in the box, every plaquette flux 3e-17 pi)`; `C_4v` `D_xy = −D_yx = +1.9675014e-5 /bohr (LiH along z in a 10-bohr box, [2,2,2], 300 K, 1.5 e/cell, 8^3 mesh)`, forbidden ≤ 2.5e-18 (1.3e-13 relative); rotation covariance 7.0e-18 on 8.7e-6 (8e-13 relative); chiral ladder |D(6) - D(12)| = 2.0e-4 -> |D(12) - D(24)| = 9.7e-5 (ratio 2.1) on a 3.6e-4 scale, trace 3.2e-8 on 3.6e-4 (9e-5) |
| — | **The Dzyaloshinskii-Moriya interaction + magnetic anisotropy landed on the spin-orbit coupling in the spinor Fock operator; the spin spiral, the DMI and the anisotropy on all three surfaces.** `dzyaloshinskii_moriya`: the odd-in-`q_s` part of the spiral energy, first order as `⟨H_SO⟩` on the projected spiral states (exactly linear in `ζ`, the deliverable) and self-consistently from the unconstrained spinor SCF (reports whether it stayed in the sector); `magnetic_anisotropy`: the unconstrained self-consistent spinor SCF per axis (the deliverable where the moment stayed) beside the force theorem. `--spin-spiral / --spiral-factors / --spiral-cone / --dmi / --anisotropy`, `spin_spiral / dmi / magnetic_anisotropy`, `get_*`; `lab-frame-spin-spiral` wired (census 11) | DMI: reference odd part `+0.000e0`; `D₁(2ζ)/D₁(ζ) = 2.000000000000` (CH chain); the mirror-image chain: D1(+y) = -1.507589724e-5, D1(-y) = +1.507589724e-5 Eh/cell, sum 3.0e-19 (4 cells, zeta = 4e-3); the boron chain measured `E₁ = ±6e-20` (vacuous, replaced). MAE (NH triplet): band spread 1.8e-15, `E(x) = E(y)` exactly, ratios 3.992 / 3.968 on doubling `ζ`, self-consistent / force theorem 3.0 |
| — | **Spin-orbit coupling in the spinor Fock landed: spin–orbit coupling in the spinor Fock, on all three surfaces.** `spin::spin_orbit_scf::{spin_orbit_operator, spin_orbit_scf}` — `H_SO = Σ ζ(Z, l) L⃗·S⃗` on AO ⊗ spin from the real shells, carried by the spinor SCF as a constant operator (the magnon finite-field seam); `E_el(ζ) − E_el(0)` on one code path. `--spin-orbit --soc-zeta PATH \| --soc-model NAME`, `spin_orbit(zeta=, provenance=, model=)`, `get_spin_orbit`. `ζ` required (table with provenance, or the hydrogenic model by name); the matrix’s 38 undocumented refusals of the merged trunk fixed (3 stale needles, 5 missing rows); `gxtb_native` gains the `pauli_susceptibility` / `spin_orbit` wrappers | `tests/spin_orbit_fock.rs` 6/6: Hermitian 0.0, shell-local exactly; neon full shell inert (`+0.000e0`) with Landé splitting `2 × −ζ`, `4 × +ζ/2` to 2.0e-11; HCl first order exactly 0, shift ratio 3.979 on doubling ζ, `⟨H_SO⟩/shift` 1.995; `ζ ≡ 0` bit-identical; per-element refusal names Z = 35; rotation invariance 1.8e-15 / 4.4e-15 |
| — | **`beta(-w_sigma; w1, w2)` on all three surfaces — the NLO row `dynamic-beta` goes from NotWired to wired (census 13 → 12).** `--beta-process static\|shg\|eope\|or\|sfg\|dfg`, `--beta-omega W[,W2]`, `--beta-damping G`; `hyperpolarizability(process=, omega=, omega_2=, damping=)`; `get_hyperpolarizability(...)` with the same keywords. The static arguments are the static route; a named process is the 2n+1 assembly on the paired first-order legs (six / nine solves), closed shell, resonance-tested. Result dict in one shape for both cases; the three permutation numbers kept apart by meaning. Six merge-doubled rows removed from `tests/cli_matrix.rs` | `-D warnings` on both surfaces; `response::dynamic_beta` + the registry census; the CLI matrix cheap tier with the three new flags and three new refusals; `test_dynamic_beta_parity` (static parity + 3 solves, five contradiction refusals word-identical on both surfaces, damped dynamic response, SHG at 0.03 Eh: parity, six solves, `overall_comparisons == 0`) — see the gate log quoted in the commit |
| 2929011 | **The Cotton-Mouton hypermagnetizability landed: the Cotton–Mouton hypermagnetizability `η(B,B,F,F)` computes on all three surfaces.** `η = −E^{(BBFF)}` in theory §6.1's structure — `_UU` blocks in the explicit rows, the solved responses only through the three pairing terms `ρ` of §6.3, written out for metric-carrying legs with every `i` tracked — and the exchange charge chain `λ(q)` included exactly (affine, two-point identity, affinity measured) in the four places it enters. Three findings by measurement: the third-derivative list of §33.4 missed `+Tr(F^{(BB)}_frozen P^F)`; the pairing identity is blind to a chain omitted everywhere and sees one included on one side; `g^{(B)}` needs the pair-local `g` because the exchange sees `B` through the metric, not the phase. `restricted_g_bilinear_sectors` is new; the mixed pair publishes `W̃^{(BF)}`, `frozen_and_first_order` and `charge_chain`; the release gate runs under nextest | **Full tensor vs the second field difference of the analytic `χ`: 20 components above 1e-2 of the scale within 2.706e-6 relative; Δη −8.7085594409e-5 vs −8.7085592570e-5 (2.1e-8).** Pairing identity 8.022e-17, field `W` closed form 3.051e-12, chain affinity 3.844e-12, `dK_anti/dq` self-adjoint 1.499e-15, index symmetries 2.151e-17 / 1.680e-19; the Cotton-Mouton mixed pair 9.322e-8 and the third derivative 7.263e-8 unmoved. `magnetic::cotton_mouton` 8/8; `-D warnings` on `--all-targets` and `--features python`. Full suite under nextest: see the v0.4.0 row |
| — | **The energy adjoint stops differencing — an `--nn` single point costs one SCF.** `adjoint_analytic::finish_hybrid` now routes `JET_ADJOINT_CLASSES` through `adjoint_jet::jet_energy_gradient_from_state` (the converged state it already holds) instead of central-differencing them at one full SCF per probe. The four are `qvszp_exponent_scale` (`AtomShell`, 4 slots/atom), `cn_covalent_radius`, `eeqbc_chi` and `acp_projector_exponent` (`Atom`, 1 each) = `7·nat` slots × 2 probes, which was the whole `14·nat`. A substitution of a certified route for the difference it was certified against, not a new approximation. The raw→parameter conversion is deliberately not re-derived (the four are mixed: three `Multiplicative`, `eeqbc_chi` `Additive`) — it stays inside the already-gated `adjoint_jet`, and what is added is routing. Periodic cells keep the difference, because `adjoint_jet` refuses a cell by name; explicit fallback, not a silent zero | **Measured law `SCF solves = 1 + 0·nat`** (two-point probe `the_nn_single_point_scf_count_is_measured_not_assumed`, profiler call counter on `calculator.calculate_with_generated_scf`): `nat = 3` → **1** and `nat = 4` → **1**, against `43` and `57` measured before the wiring. The probe asserts the slope is zero as well as the count, so a partial wiring shows as a changed slope rather than passing. Green: `cargo check --all-targets` `-D warnings`; `--lib nn::` 101 passed; `tests/nn_jet_adjoint.rs` 2/2 (the jet route still agrees with the arbitrated full-SCF difference); `tests/nn_force_adjoint_jet.rs` 4/4; `bitparity_snapshots` 5/5. Routing gated bitwise against `adjoint_jet`'s own columns per class, element by element, column lengths asserted first and non-vacuity asserted before the comparison |
| — | **`spin_scale` analytic — All 15 of 15 NN parameter classes now have a closed-form `∂²E/∂Δp∂R`.** The blocker was wiring, and it was four surfaces rather than the one the refusal named. `assembly_2np1::nuclear_first_order_legs_unrestricted` already solved the coupled per-spin UCPHF in production with four consumers, and each `FirstOrderLeg` already carried both the rotation and the AO density response — the two fields a `GeometryResponseColumn` holds. Missing: (i) the projection (`geometry_density::solve_geometry_response_columns_unrestricted`); (ii) a PER-SPIN column, because the total destroys the `m = P_α − P_β` the spin sector reads; (iii) the OPEN-SHELL Pulay leg `W = Σ_σ P_σF_σP_σ` with no ½, a distinct object that would have bitten second because the restricted identity is certified against a measured residual and refuses an open shell in its own right; (iv) the frozen functional on per-spin density Jets. The seed is then one additive factor on the coupling, additive because the registry declares it so. | **Green: `tests/nn_force_adjoint_jet.rs` 4/4 (including the new OPEN-SHELL gate), `tests/bitparity_snapshots.rs` 5/5, `cargo test --release --lib nn::` 101/101.** Open-shell verdict on a methyl-radical doublet: 48 resolvable (slot, component) pairs, 38 arbitrated against a reference in its O(h²) regime, ratios 3.9959–3.9970, relative 1e-8–2e-7 on the well-resolved components; worst relative 4.379e-5 on a component carrying 0.9 % of its row at 7.2e-14 absolute. Open-shell `W` identity residual 8.211e-12, open-shell CPHF max residual 8.260e-11, charge conservation 1.129e-11. Closed-shell `spin_scale` column asserted bitwise zero. The three suites above were RE-RUN clean on a log of their own, at loadavg 0.91, behind a guard that refuses to start while any cargo process is alive — because the earlier gate runs all shared one log file and two of them were found running concurrently, which is how the first reading of this change misattributed the CLOSED-shell `W = ½ PFP` residual (9.868e-13) to the open-shell identity. The identification of the remaining reds rests on the single clean full-suite run instead: `every_genericized_module_is_scanned` (four solvation files) and the four `excited_hessian` triplet/UHF gates, all present before this change touched anything and all owned by the coordinator. Per-suite pass counts from the overlapping runs are not to be relied on |
| — | **The AES-dipole-scale force adjoint/the Hubbard force adjoint: `aes_dipole_scale` and `hubbard` analytic (14 of 15), the `dS_mu/dCN` alarm withdrawn as a false alarm, and an analytic column caught wrong by finally running its gate.** The wave-93 claim that the strain builder drops the geometry derivative of `S_mu` while its Cartesian sibling keeps it is false: `jet::builder::aes_interaction` rebuilds `S_mu = 1 + s_A(sqrt(CN+1e-12) - 1e-6)` as a **Jet** from `geometry.cn_h0` whenever the scale table is passed, so the chain rides every geometry direction; the `Vec<f64>` that `response::strain_frozen` fills with `.value()` is the zeroth-order ANCHOR of a guard that rejects multipoles whose CN is not the seed’s. `dS_mu/dCN = s_A/(2 sqrt(CN+1e-12))` is not a structural zero (`pa_aes_dip_scale` = 5.786 / 54.166 / 1.372 for the first three elements) and every sibling carries it — `hessian::fock_geometry`, `calculator::periodic_stress` (twice), `hessian::frozen_aes_row` and the strain builder. **No asymmetry; no production value is missing the term.** `aes_dipole_scale` seeded on the `s_A` table entry (affine, exact at every order) and `hubbard` at both read sites — the charge hardness `eta_s` and the MFX exchange hardness `U^x_s`, each homogeneous of degree one in `U_A`. The exchange kernel is not linear in its weight (`w` enters as `1/w`), so the hardness became a genuine Jet, which is what the generic `mfx_shell_weight` / `avg_mfx_hardness` are for; the unseeded arms are kept term for term because `Jet / f64` divides each Taylor coefficient while `Jet / Jet` convolves with the reciprocal and the two agree only in the value slot. **The `aes_dipole_scale` column was wrong on its first implementation and the gate caught it**: seeded multiplicative by copying `fock_cscale`, while the registry declares this class `Parameterization::Additive`. All 27 of its components were off by exactly `s_A` — measured `-0.669722779`, which is `pa_aes_dip_scale` for oxygen, sign included. Fixed to additive. Convention recorded at `nn::force_adjoint::unplaceable_reason`: a named blocking object is a FACTUAL claim that must be verified by reading the code that would carry the derivative. `spin_scale` stays refused and its refusal now LEADS with the open-shell Pulay leg; reading the consumers showed the seed placement is not what blocks it | **`cargo check --all-targets` with `RUSTFLAGS=-D warnings` exit 0. Green: `tests/nn_force_adjoint_jet.rs` 3/3 (14 classes analytic, 360 components, `spin_scale` alone refused), `tests/bitparity_snapshots.rs` 5/5 (both placements bit-parity clean), `aes_jet_gate2_aes_second_derivatives_match_richardson`, `jet::builder::tests::route_a_refusals_are_typed`, `jet::kink_audit` 3/4. Full `cargo test --release --lib` run for the first time in several WAVES (54 min, 1686 passed / 12 failed) — the narrow test selections of previous changes had hidden every one of them. Three were mine and are fixed: `route_a_refusals_are_typed` (stood on `hubbard`, now on `spin_scale`), `kink_audit::kink_call_sites_match_the_allow_list` (6 guards in `formula/fock/mod.rs` brought inside a genericized body by the AES-dipole-scale force adjoint; allow-listed with reasons, and the file removed from `CLEAN_FILES`), and 4 files of my earlier COMMITTED changes missing from `error.rs` sources (`dfpt/elph.rs`, `elastic/christoffel.rs`, `elastic/mod.rs`, `elastic/piezo_higher.rs` — now registered, stage literals audited and well-formed). Nine remain and are not mine, named for routing: `every_not_implemented_source_is_scanned` (`nn/train.rs`, `solvation/cosmors.rs`, `solvation/cpcmx_post.rs`, `solvation/smd.rs`), `every_not_implemented_stage_is_known_and_well_formed` (`anharmonic/mod.rs`), `kink_audit::every_genericized_module_is_scanned` (4 solvation files), `cpscf::smeared_guard_census` (`response/excited_hessian.rs` 754/1611, `hessian/periodic/open_shell.rs` 765), `dfpt::field_beta::the_symmetric_and_hellmann_feynman_routes_agree` (5.269e-1 rel), `integrals::registry::registry_matches_energy_breakdown_components` (`magnetic_orbital` missing), and four `response::excited_hessian::tests::*` triplet/UHF Hessian gates** |
| — | P2-remainder-3: image-summed the F_R channel of the zeff repulsion SCC feedback (band-only step 1.0e-2 → 3.3e-9) | permanent part-level gate ≤1e-6, NaCl q=½ ≤1 cm⁻¹ |
| — | Compliance punches A/C/D (measured ASR symmetrization, `--hyperfine` refused before the SCF, NaN-safe form of the translation-violation warning) | check.sh all green |
| — | DD splitting (Gonze–Lee) + NAC CLI (`--phonons-band`/`--nac`), Nyquist-shell WS fix, closed-form two-neighbour-chain gate | 7 part-level gates, NaCl LO-TO 84.63→193.90 |
| — | Z_model (nac.rs), TOEC/FOEC (symmetric probe T̃), FD-to-analytic batch 1 (APT/converse NMR/shape descriptor/axis-parallel FD), 28 files | strict bitparity 5/5, Richardson 2.9e-6 |
| — | DFPT steps 1–2 (dfpt.rs / dfpt_perturbation.rs), per-atom-pair WS minimum image, amplitude fit + R², finite-difference cubic force constants cubic.rs, audit and compliance fixes, D^NA correction | folding identity 1.2e-14, inverse-transform identity 1.4e-17, 894 tests |
| — | The response-framework foundation (ResponseSolverConfig, registry degree/p_dependence, conventions.rs, strain_frame.rs, dfpt move) + the Jet foundation (12 gates) + fix for a vacuous Hessian gate + the design notes/the development record/THEORY | 917 tests, bitparity 5/5, Jet elementary functions 5.7e-16, Hessian gate 7.2e-6 (made non-vacuous) |
| — | The first Jet slice (repulsion/CN/γ2 genericization + seed + first_slice), the generic q-vSZP value path (q-vSZP chain), the perturbation abstraction (Perturbation trait), the surface-wiring backlog first delivery (FeatureSpec + three-surface wiring), registry GCHANNEL source extraction, an audit patches, check.sh doctest stage, THEORY §6 and §11–14 | 965 tests, doctest 12/12, bitparity 5/5 |
| 8262849 | **also the first appearance of the generic EEQ-BC value path/the unified response solver/second-order response** (`response/solver.rs` 2552 lines = the unified response solver; `response/second_order.rs` 1599 + `response/parallel_transport.rs` 481 = second-order response; `jet/linear.rs` 349 + `jet/eeq_slice.rs` 817 + `formula/eeqbc.rs` +993 = the generic EEQ-BC value path; added on a compliance review's finding). The generic charge value paths (charge/thirdorder/D4/BOCORR/H0 value kernels genericized + charge_slice 13 gates + kink_audit 26 sites), the 2n+1 assembly (assembly_2np1 = the symmetric and HF forms of 2n+1, the observable catalog, coupling_geometry_bilinear, analytic Raman wired from vibrational.rs), the unified response solver single-atom regression fix (an empty occupied–virtual space is the trivial converged solution; minimum_denominator → Option), an audit patches, erfc import tidy-up, the design notes/the development record sync | **1056 tests all green**, doctest 13/13, strict bitparity 5/5, 0 build warnings. The generic charge value paths: 1st–2nd order ≤3.1e-15, 3rd order ≤2.4e-14, 3040 Richardson runs with ratios in [3.845, 4.148], ATM 9×9 6.6e-14, Dual4 3.4e-17. The 2n+1 assembly: β by three routes ≤8.7e-11, Raman vs Richardson FD ≤6e-7 (ratio 4.00), sum rule ≤7e-15, F^(FR) 4.4e-13, bilinear ≤4e-18 |
| — | the design an earlier change: The response-solver hygiene work (NotImplemented{feature, stage}, Provenance::Unconverged, PerturbationSpin rename), analytic production β (**production β is the analytic 2n+1 = 3 solves**, FD kept as fallback and cross gate, second-order response gate (c) repointed at the FD route, Raman's second route and HF-index reporting), the generic overlap value path (value paths of overlap/moment/projectors genericized, overlap_slice 13 gates), convergence-report propagation (VibrationalAnalysis carries converged/warnings through the sink), an audit patches (the kink audit's `impl` blind spot, two CHANGELOG number corrections, direct bit comparison of reff, tau3 guard reachability, .gitattributes) | **1075 tests all green**, doctest 13/13, strict bitparity 5/5, 0 build warnings. The move in production β values is exactly the FD's O(h²) truncation (step-halving ratio 4.00 on three fixtures, Kleinman 1.7e-16). The generic overlap value path: 178240 bit-identity comparisons, translational invariance exactly 0 over 1632 coefficients, 1st–2nd order 2.7e-15, 3rd–4th order 2.9e-9 / 1.0e-6 (ratios 3.938–4.000) |
| — | **β analytic in every molecular configuration** (open shell = unrestricted_g_matrix + third_derivative_unrestricted; solvation = zero code change; finite external field; `--nn` = a proof that dΔp/dF is identically zero; the only refusal left is periodic), **analytic γ** (fourth_kernel's `h` has 3 channels, the two non-polynomial ones come from Jet 4th-order coefficients, assembly_2np2 implements theory §6 term by term, the whole tensor in 9 solves), surface completion (registry of 39 rows as the single source of truth, CLI goldens, pytest stage, three-surface wiring of the convergence keys), convergence propagation through the Raman FD fallback, theory §4.1 | **1121 tests all green**, doctest 13/13, strict bitparity 5/5, 0 build warnings. β: Richardson ratio 4.00 and endpoints 15.99–16.01 on 8 fixtures; closed-shell values bit-unchanged. γ: FD ratio 4.00, 4th-order energy FD 9.6e-6 / 7.4e-5 (ratios 4.105 / 3.793), Kleinman 5.2e-16. **Negative result**: for an orbitally degenerate open shell (no) the FD route is not a valid reference for β (branch switching, ×17) |
| — | THEORY §15/§15.8/§16 drafted (noncollinear spin-trace rule + rotating frame + magnon DFPT; GIAO exchange slots; GZ-X), pending formula review | documentation only (docs/theory.md addendum; no code, the design notes or plan change) |
| — | Phonon polarization vectors as an output on all three surfaces: `PhononGridReport.vectors_table`, `--phonons-vectors-save PATH`, and the `eigenvectors` / `vectors_table` keys of the Python `phonons()` / `phonon_band()` dicts and the ASE `get_phonons()` / `get_phonon_band()` results. The vectors were already solved for; nothing exposed them | `tests/phonon.rs::phonon_grid_eigenvectors_are_normalized_and_carry_the_translations` — identity gates only: unit normalization, orthogonality across every non-degenerate pair, and the Γ acoustic subspace reproducing the rigid translations `√m_a ê_α` to 1e-6 (the one a scrambled atom/axis map fails). H2 `[2,1,1]`, 53 s |
| — | **Phonon thermodynamics and derived elastic quantities library layer** (design §18.2, the two routes that depend on nothing new): `src/phonon/thermo.rs` (ZPE, `F_vib`, `U_vib`, `S`, `C_v`, the phonon DOS, and `phonon_thermodynamics_report` as the single entry point for all three surfaces) and `src/elastic/moduli.rs` (Born stability, Voigt/Reuss/Hill `B` and `G`, `E`, `ν`, Zener and universal anisotropy, Christoffel velocities, the elastic Debye temperature, and `elastic_moduli_report`). **Found and fixed a defect in my own first cut**: the Γ acoustic branches were identified by a magnitude cut, and the H2 `[2,1,1]` fixture showed the ASR leaves one at **−43.9 cm⁻¹** — no defensible cut catches that without also eating a soft mode. Replaced by projection onto the rigid translations, using the polarization vectors shipped the same day, with the captured translation weight measured and a warning when the acoustic branches are mixed into the optical ones | 16 identity gates. `thermo`: single-oscillator closed form ≤1e-15, `S = −∂F/∂T` vs a temperature FD ≤1e-6 rel, the classical approach `C_v = 3Nk_B(1 − ⟨x²⟩/12)` ≤1e-9 rel (asserted against the approach, not the bare limit, so a wrong `k_B` cannot hide), third law, `F(0) = ZPE` exactly, DOS integral = branch count, the projection selecting the translations when the magnitude cut would select the opposite three, and only Γ losing branches. `moduli`: the isotropic medium returning its own `(B, G, E, ν)` ≤1e-15 through algebraically different Voigt and Reuss expressions, `B_R ≤ B_H ≤ B_V` with a non-vacuous gap, the unstable tensor WITHHOLDING its moduli, and the Christoffel velocities reproducing the isotropic closed forms in every direction. End-to-end (`tests/pbc_derived_properties.rs`): the harmonic monotonicities on a real spectrum, and **Γ-only NaCl failing the Born criteria at −66.3 GPa against an FD asymmetry of 7.5e-13** — the known BZ-sampling error of that two-atom cell, now diagnosed instead of silently averaged into a bulk modulus |
| — | **First half** (design §18.2): `BandsDosReport` gains `direct_band_gap` (the smallest `CBM(k) − VBM(k)` at a single k, with that k point), `valence_band_maximum` and `conduction_band_minimum` as `(k index, energy)`. Until now only the indirect gap on the sampled grid was reported, and nothing said where either edge sat — so a direct-gap material and an indirect one were indistinguishable in the output. The occupied floor is the same `1e-8` `KscfBands` uses, so the edges this module reports and the gap that module reports cannot disagree about the occupied set. The helpers take the energy/occupation slices rather than the (private) `KscfBands` type | 4 gates, including the identity **direct ≥ indirect** (the indirect search minimises over k pairs, the direct one over the diagonal of the same set), asserted strictly on a fixture built so the two differ and the minimum is unique — a tie would make the reported index an implementation detail. Also: a Fermi tail at `1e-12` occupation must not be promoted into the valence band, and a fully occupied grid has no direct gap rather than a sentinel. A violation of the inequality is warned about at runtime, since it can only mean the two searches disagree |
| — | **Static dielectric response and crystal IR** (design §18.2): `src/phonon/dielectric.rs` — mode effective charges `Z^m_α = Σ_κγ Z*_{κ,αγ} e^m_{κγ}/√m_κ`, oscillator strengths `S^m = Z^m ⊗ Z^m`, and `ε⁰ = ε∞ + (4π/V) Σ_m S^m/ω_m²`. Both traps the design notes name are handled structurally rather than by a tolerance: the acoustic branches are excluded by projection (the same `gamma_acoustic_modes` the thermodynamic sums use — extracted from `thermo.rs` so the question is asked once), and the requirement that the input be the transverse spectrum is stated in the module docs, the entry point and the report, since the module cannot detect which one it was handed. A soft optical mode is refused (`S/ω²` diverges, and a finite number would be an artefact of the floor); Born charges that break their own sum rule are reported, because a rigid translation then carries a dipole | 5 gates. The cubic diatomic reproduces the closed form `4πZ*²/(Vμω_TO²)` to 1e-10 relative with exactly-zero off-diagonals, and — the one that matters — **the Lyddane–Sachs–Teller relation closes as an identity**: `ε⁰/ε∞` from the `Z*`/`ε∞` sum agrees with `(ω_LO/ω_TO)²` from the independently derived non-analytic splitting `ω_LO² = ω_TO² + 4πZ*²/(Vμ ε∞)` to 1e-10 relative, with a non-vacuity assert that the splitting is at least 5 % so the relation is not `1 = 1`. That is the check on the prefactor, the mass weighting and the volume convention at once |
| — | **The equation of state** (design §18.2): `src/elastic/eos.rs` — an isotropic `E(V)` scan fitted to third-order Birch–Murnaghan (exact linear least squares, because BM3 is a cubic in `η = V^{−2/3}`, with `V₀`, `B₀`, `B₀′` extracted in closed form through the chain rule at the stationary point) and to Vinet (Gauss–Newton with backtracking, reporting its own convergence). The two-form `B₀` spread is exposed as the error bar, and the report warns when the fitted `V₀` falls outside the sampled window — an extrapolated minimum describes a region the scan never visited. This is the missing half of the `--elastic` cross-check | 5 gates. **Three real defects, each caught by a gate that could not have been satisfied any other way**: (i) the BM3 normal equations are singular in the raw `η` basis (`η ≈ 0.02`, so the cubic Vandermonde spans ten orders) — fixed by centring and scaling to `t = (η−η_mid)/η_half`, with every derivative carrying the matching power; (ii) the same conditioning failure in the Vinet `JᵀJ`, whose parameters span five orders (`V₀ ≈ 300` against `B₀ ≈ 2.5e-3`) — fixed by solving in relative units; (iii) **the Vinet energy had the wrong sign inside the bracket** (`1 + ηu` instead of `1 − ηu`), which makes `dE/du(0) = 2ηA ≠ 0`, i.e. `V₀` is not the minimum at all. Integrating the Vinet pressure back settles it. The self-recovery gate is what found it: after the fix, Vinet data returns `V₀ = 299.999999999996`, `B₀ = 2.499999999999635e-3`, `B₀′ = 4.199999999999988`, residual 5.9e-16 |
| — | **Quasi-harmonic expansion and thermal transport materials, first half** (the solver stays out of scope): `src/phonon/quartic.rs` — periodic `Φ⁽⁴⁾` as second central differences of the analytic supercell Hessian over pairs of home-cell coordinates, structurally `cubic.rs` with one more difference level. Self-describing export carrying the DOF layout, the supercell, the stencil, the step, the threshold and both measured residuals, because a tensor whose conventions are not in the file is not a material. Semi-analytic, on the FD ledger, with the analytic `(R,R,R,R)` of §13 named as its replacement and future cross gate | 2 standing gates (typed refusal of a molecule and of every out-of-window step; the export header pinned string by string and the threshold counted — built from a synthetic tensor on purpose, so the header a reader depends on cannot rot behind an `#[ignore]`), plus a calibration run at `#[ignore]` (73 analytic Hessians, ~1 h, distorted NaCl `[1,1,1]` to break inversion so the constants are non-zero). The integrability residual measured is the one that means something — exchanging an FD index with an analytic-Hessian index — because the `(c, c')` symmetry is a stencil identity that an arbitrarily wrong Hessian would also satisfy |
| — | **An audit of the wave** — unsafe 0, clippy/rustdoc clean, strict bit-parity 5/5 twice; 38/38 new lib units and every new integration target green except **`tests/cli_matrix.rs` (ten new flags unclassified — fixed, 108 rows)**. Confirmed by independent derivation: the Vinet form (stationary at `V₀`, `V·E″ = B₀`, `B₀′` closes), the Christoffel map with no shear factor (this crate's `C₄₄ = C_2323`), the LST prefactor and amu→mₑ chain, the acoustic projection (Bessel-bounded, fallback unreachable from the report), the metallic `W` (no `−μ` term is missing: `∂A/∂f_p = μ` for every band, so the occupation response drops out under particle conservation). **Corrected claims of mine**: (i) the rank-2 multipole bound holds at ×4 but for a two-step reason — `δ_A = shift·Σ_{μ∈A}P_μμ ≥ 0` (PSD) gives factor 1, the detrace amplifies by 3 (Buckingham) / 2 (Detraced); the measured Detraced/Buckingham ratio is exactly 2/3, confirming it; (ii) **my LST "gate" was the closed-form test rearranged**, not the two-route check the design notes asks for (`dd_split` never enters) — docs corrected by the audit, the real gate remains to be built; (iii) the direct-gap/`KscfBands` floor agreement was by inspection only — now one `pub const OCCUPIED_FLOOR` pinned by a straddling test. **Its patches** (verified, in tree): `kscf.rs`/`integrals/mod.rs`/`band_report.rs` (the shared floor), `thermo.rs` (per-atom mass + finite-overlap validation), `moduli.rs` (finiteness of `voigt` before Christoffel), `eos.rs` (input validation for `fit_vinet`), `dielectric.rs` + `obs_multipoles.rs` (docs). **Findings processed by the maintainers**: (`jet/seed.rs` refused with a nonexistent stage code → `the imaginary response and magnetizability (design §8.1 (magnetic-field response))`), (`orbital_response` refusals typed `NotImplemented` with stages, plus the `kT>0` and periodic refusals it documented but never performed), (arbitrary-order response registry row, `NotWired` with reason), (the design notes: DOS Debye not implemented — deferred), (complex mode charge → refusal), (quartic header carries the cell-major convention), (`fit_vinet` verdict on the residual), (the DOS and the table sum over different sets — said in the report). **Open from the audit**: (`analytic_hessian` drops its verdict into every phonon report), (no library driver for `--static-dielectric`, two diverged copies), (no two-route EOS gate, no numerical gate on `dε/dR`), these findings, these findings — being worked in order | audit harness lesson recorded by the auditor itself: a partial rsync (`src/`+`tests/` without `python/`/`README.md`) reproduces three false `features::` reds |
| — | **Three-surface wiring of the §18 routes and the OBS routes** (after the periodic electric-field response contributor released `cli.rs`/`python.rs`/`features.rs`/`python/`): `--phonon-thermo`, `--elastic-moduli`, `--eos`, `--quartic-fc`, `--static-dielectric` on the CLI (each refusing a missing companion before any SCF); `phonon_thermodynamics`, `elastic_moduli`, `equation_of_state`, `quartic_force_constants`, `static_dielectric`, `electronic_structure`, `molecular_multipole`, `multipole_gradient`, `orbital_energy_gradients`, `frontier_gap_gradient` as `#[pyfunction]`s, `gxtb_native` wrappers, `.pyi` stubs and ASE `get_*()`; ten registry rows (54 total, 52 Wired, the 2 NotWired both justified). The ASE getters for the three CPHF routes refuse a configured solvent loudly rather than dropping it | registry 12/12 (`.pyi` ↔ `#[pyo3(signature)]`, README, ASE names), `--features python` builds clean in Linux, clippy `--all-targets -D warnings` clean on Windows |
| — | **The periodic electric-field response surfaces**: `src/dfpt/report.rs` drivers (`dielectric_tensor_report`, `born_charges_dfpt_report`, `berry_polarization_report`) and the three surfaces for `ε∞`, first-principles `Z*` (as a selectable `source="dfpt"` beside the unchanged model default) and the Berry polarization (`quantum`/`sampled`/`determined` exposed beside `total`). `dielectric-tensor` / `born-charges-dfpt` / `berry-polarization` flipped to Wired; NotWired 5 → 2 | verified after the contributor was stopped: registry 12/12, `dfpt::report` 2/2, full lib 1218/1224 (the 6 red are the in-flight strain track) |
| — | **§8 / §9 scaffolding**: `src/magnetic/{giao,periodic,shielding,susceptibility}.rs`, `src/spin/{mod,collinear,coupling,noncollinear}.rs`, `tests/magnetic_spin_scaffolding.rs`. `Perturbation` rows for `B` / `SpinField` / `NuclearMoment`, the GIAO layer with the `T^mag` model extension declared as such, the `K₁[A]ᵀ` transpose encoded, the SD sign fixed by the Laplace identity, the 2×2 spin-block density with theory §15's two traps as types, every hole a stage-named refusal | `magnetic::` 36, `spin::` 23, integration 9 — all green on Windows; the antihermitian-silent set is derived from `TermDescriptor::p_dependence`, not listed |
| — | **Magnetic/spin response wave, items 1–4 (items 5–6 reassigned to an contributor mid-wave — nothing under `src/spin/`, `magnetic/{periodic,j_coupling}.rs` or the integral family was touched)**. (1) **Open-shell `χ` landed** (design §8.2 (the imaginary response and magnetizability), "UHF solves independently per spin"): `magnetic::magnetizability` routes a collinear UHF state to `magnetizability_unrestricted_channels` — per-spin imaginary CPSCF on the coupled unrestricted `ResponseSystem`, the channels decoupling verified against the finite-`B` UHF Fock builder (`P_eff^σ` first-order silent ⇒ charge/spin/OFX-`λ` kernels silent; the shared `λ`-response potential has zero first variation on `iA`; only `2·Im F_x(S, iA^σ)` survives), `χ = −Σ_σ E_σ^{(BB)}` with `T^mag`/ACP on the total density and per-channel real-slot Focks and exchange slot maps (weight 2); the spin-Zeeman block excluded (a permanent moment linear in `|B|`; the uniform spin susceptibility stays the §9.1 deferral). Gates measured: (a) closed-shell limit of the unrestricted engine 1.1e-16 / 2.5e-16 (water / H₂S; threshold 1e-10); (b) N1 5.1e-12 (CH₃), 5.9e-13 (H₂O⁺); (c) symmetry 1.0e-16 / 3.9e-17 relative; (d) the finite-`B` complex UHF SCF oracle on CH₃: 5.8e-5 at h = 1e-3, Richardson ratio 3.9997, extrapolate 3.4e-10. **The OH doublet is refused by the solver's indefiniteness guard and the refusal is pinned**: `λ_min ≤ −3.9e-16` on the β `π` rotation — a ²Π reference has a first-order orbital Zeeman response and no finite `χ`; this is the correct answer, not a gap. `d(chi)/dR` is a typed refusal (the imaginary response and magnetizability). Three surfaces + `reference` on the result; `refuse_smeared_reference` added at the entry. (2) **`--hyperfine` legible**: what/isotope/`g_N`/dipolar-state/bias on the report, help, docstrings, docs and module doc; values unchanged (golden regenerated, numbers identical); a `cli_matrix` regression pins the labels. (3) **Cotton–Mouton `η(B,B,F,F)`**: theory §33 (two-imaginary-leg term table, the parity rule, the mixed pair normalization `Anti(Ũ^{(BF)}_oo) = −½T̃^{(BF)}_oo`, RHS (33.6), the Cotton-Mouton mixed pair/2/3); typed refusal at the Cotton-Mouton mixed pair on three surfaces; no number. (4a) **ECD with London orbitals: refused at London-orbital ECD, with the measurement.** The construction of theory §22.1 (the London magnetic property gradient — the §8.2 CPSCF RHS, `susceptibility::magnetic_property_gradient`, test-only — with the ket-centre Mulliken transition dipole) was built and its structural gates pass at round-off (`T^mag` reduction 2.9e-16, complete-manifold completeness 1.3e-15), but its defining gate, invariance under a rigid translation, fails at **9.3e-3 relative** (H₂O₂, RPA; 4.4e-2 with the symmetrized dipole + kernel term; 9.1e-3 with the exact-integral dipole + TDA). Theory (22.2a)–(22.2e) derives why: the explicit exchange Fock is a fixed-`P` derivative of a sesquilinear functional, its gauge change carries `−K̃_anti Λ^g`, and only an RPA with `A − B = D + K̃_anti` cancels it; this crate's RPA has `A − B = Δε` (`include_antisym_exchange` is TDA-only). `magnetic::td_ecd_giao` / `gxtb_native.td_ecd_giao` / `GxTB.get_td_ecd_giao` / `--td-ecd-giao` refuse by name quoting the number; the non-invariance is pinned by a test so the refusal lifts itself when the RPA operator changes; the machinery stays as `magnetic::ecd::london` (test-only). No number shipped. (4b) **MCD**: theory §22.2 design (A/B/C: which response object, which seam, which stage); typed refusal at the MCD Faraday A term on three surfaces; the A term alone assessed as not a small gateable addition. (M) **Magnon DFPT `χ⁺⁻` (design §9.3, reassigned to this contributor mid-wave)**: the molecular magnon step landed (`spin::magnon`, the spin-flip operator on both `g`-sign blocks with the transverse `W` and the spin-flip exchange, deflated CG in `⟨,⟩_g`; conformance measured: R-linearity 0.0, self-adjointness and positivity on the Goldstone complement, numbers in `spin::mod`); the shell-resolved magnon step landed with four gates — Goldstone 3.5e-13, the singlet rotational-invariance identity `χ⁺⁻ = −χ_spin` against `spin::collinear`, the uniform-field sum rule, and the finite-transverse-field NON-COLLINEAR SCF oracle with a Zeeman gap (Richardson window) through the one seam added to the spinor SCF (`run_noncollinear_scf_with_field`, bit-neutral at zero field); the commensurate-q magnon step not landed — a periodic reference is a typed commensurate lab-frame spin spiral refusal on every surface (the commensurate-`q` pattern on the BvK torus; the rotating frame stays on design §12 (the primitive-cell Fock)); the three surfaces (`--magnon`, `gxtb_native.magnon`, `GxTB.get_magnon`), registry row `magnon`, docs, `cli_matrix` Flag + expected. The measured the shell-resolved magnon step numbers are in `mag_wave_report.md` (a local working file, not distributed). **Pre-existing red found, not mine**: `error::every_not_implemented_source_is_scanned` — `nn/train.rs`, `solvation/cosmors.rs`, `solvation/smd.rs` construct `NotImplemented` without a `SOURCES` entry (CPCM-X area, left to the maintainers). | `magnetic::susceptibility` 23/23, `magnetic::{cotton_mouton,mcd}` 2/2, `features::` 12/12, `error::` 3/4 (the pre-existing red above); the ECD unit gates and the CLI/Python checks are listed in `mag_wave_report.md` (a local working file, not distributed) |
| — | **§4b arbitrary-order response**: `src/response/{taylor_fock,taylor_response}.rs`, `parallel_transport::order_n`, `tests/taylor_response.rs`. One solve per multi-index in graded order on the shared operator; `U_{α,oo}` from `ParallelTransport::order_n`; `ε_α` after the solve. Field directions only; `R`/`ε`/`Δp` refused naming `FrozenJet::fock_p` — **finding**: design §4b's "R/F/ε/Δp are isomorphic" holds only with the mixed `(λ,P)` cross terms the Jet builder does not yet supply | **2n+1 / 2n+2 as gates**: direct-Taylor `E⁽³⁾` vs `assembly_2np1` 1.13e-15 (10 multisets), `E⁽⁴⁾` vs `assembly_2np2` 4.6e-15 (15); n=1 measured bit-identical; n=2 vs fixed-projector `U^{(ab)}` 3.6e-15; stationarity of `U_vo` ≤ 3.9e-14 with the oo (normalization) contribution up to 2.13 — the vo-only stationarity is real; the kernel-hierarchy check linear-seed hierarchy `F₂ = ½g` 3.4e-18, `F₃ = ⅙h` 2.1e-22; Euler identity ≤ 3.8e-16; Richardson orders 1–6 all in [3.5, 4.5] (4.0000 … 3.9998); strict bit-parity 5/5 |
| — | **Exposing existing quantities / molecular multipoles / orbital-energy response library layer** (stopped before its surface spec): `src/calculator/properties.rs` (`ElectronicStructureReport`, items 11/13/14/16/17/18/21/22 with five measured identities), `src/multipole.rs` (rank ≤ 8, three conventions, item-49 gradient by the APT construction), `src/response/orbital_response.rs` (items 77/78/69 with degenerate blocks resolved). **Main-session fix of a real defect**: `molecular_multipole` mixed metrics — raw `X⁽ⁿ⁾` for the moments, the SCF's regularized `S = S_raw + 1e-8·I` for `net_charge` — breaking covariance by exactly `N_el·shift·|δ|` (7.94e-8 measured = 8 × 1e-8). `net_charge` now in the raw metric; `metric_regularizer_leak` reported and used to derive the two-route bounds. **Two measured facts**: the leak is 6.79e-8 e on water, and `Σ Z_ref − N = −4.98e-11` (the parameter tables' reference valence populations sum to `8 − 5e-11` for water) — the covariance test asserts `net − nominal = leak + reference rounding` exactly (defect 0.000e0). Rank-1 Richardson was −4.90 from default-tolerance SCF noise; 4.004 at the phonon tolerances | `multipole::` 22, `orbital_response` 3, `obs_electronic_structure` 4/4, `obs_multipoles` 8/8 (was 3/8); rank-0 moment vs `S − shift·I` 1.1e-16 and vs production `S` exactly 1.000e-8; origin-shift identity 4.4e-16; covariance 9e-16 / 3.6e-15; item-49 rank 1 vs APT 1.1e-16 |
| — | the design notes **§18 PBC-specific property coverage**: survey of the periodic-only observables, with the piezoelectric response electromechanical (proper piezoelectric `e`, `d = e·C⁻¹`, electrostriction), phonon thermodynamics + DOS, derived elastic/acoustic quantities incl. the Born stability criteria, static dielectric response and crystal IR `ε₀` / crystal IR / LST, band-derived quantities (group velocity, effective mass, direct gap, deformation potentials), the equation of state, quasi-harmonic expansion and thermal transport declared out of scope. The three the periodic electric-field response library-only surfaces (`ε∞`, first-principles `Z*`, Berry `P`) are named as item 1 of the placement order | plan only; the gates are specified per route in §18.2 |

| — | **design §17 STAB — wavefunction stability analysis** (wavefunction stability analysis): `src/response/stability.rs`. The electronic Hessian `D + K̃` the response solver already applies, diagonalized by the existing block Davidson, with the channel named. Four channels computed — internal real (singlet `A+B`), external spin (triplet), external complex (`A−B`), unrestricted internal — and UHF → GHF a typed `NotImplemented` (noncollinear g-xTB, design §9.3) rather than a silent "stable by omission". `InternalReal`/`UnrestrictedInternal` are applied by `solver::operator_apply` on the very `ResponseSystem` the CG runs on, so §17.4's "agreement with the operator the solver already uses" is structural. Verdict is THREE-state (`Stable`/`Unstable`/`Indefinite`) at a resolution refused below the Davidson tolerance; the RKS → UKS warning carries saddle + eigenvalue + action per §17.3. `IndefiniteStrategy::Refuse` now reports the refusing direction's Rayleigh quotient (an upper bound on `λ_min`), its dominant band pair, and that a spin instability is invisible to a restricted CPHF. **Two defects found and fixed in my own first cut**: (i) a Davidson Ritz value is only an upper bound, and with `n_roots = 1` the water triplet converged `+6.487e-1 Eh` while the true lowest is `+6.417e-1 Eh` — the miss direction that turns "unstable" into "stable"; fixed by a random-augmented guess, a four-root floor and `descend_rayleigh_quotient` (LOBPCG) as an independent check that overturns the Davidson with `converged = false` when it finds something lower; (ii) the first FD bound could not distinguish truncation from disagreement, replaced by Richardson with the `O(θ²)` rate asserted | **The falsifier is at the energy level**: `E(θ)+E(−θ)−2E(0) = 2·f_max·λ·θ²` under the rotation the eigenvector names, against the production energy assembly (itself validated at `(P/2,P/2)` against the SCF to `<1e-10 Eh`), for water and H₂ at `1.4`/`5.0` bohr in both channels — Richardson residual `2.4e-9 … 1.0e-12`, raw residuals converging at ratio 4. Sign change: the g-xTB RHF H₂ **Coulson–Fischer point is bracketed by `r ∈ [2.20, 2.60] bohr** (measured), triplet `+4.951e-1` at 1.0 → `−2.634e-1` at 6.0 bohr, both `>1e4 ×` resolution; the singlet stays positive throughout. Stable: water/methane/ethylene/benzene all three channels `>1e3 ×` resolution, zero warnings (benzene `(+1.856e-1, +1.742e-1, +1.959e-1)` Eh, its degenerate `e1g → e2u` cluster resolved with `|amplitude| ≈ 1/√2`). Two routes: solver-metric Rayleigh quotient = Davidson to `1e-9` rel; spin-adapted TDA kernels = production channels to `1e-11` rel; every channel operator symmetric to `1e-11`. **SrTiO₃ `[1,1,1]` regression (`#[ignore]`, 116 s vs the 2877 s hand diagnosis): `λ_min = −7.624e-2 Eh` UNSTABLE, and the CPHF refusal's quotient `−1.138e-2 Eh` satisfies `λ_min ≤ quotient < 0`, asserted numerically.** Also measured: linear OH (`²Π`) has an EXACT zero mode (`λ = 0.0`, the `β π_x ↔ π_y` rotation) reported as `Indefinite`, not as an instability. 13 integration + 4 in-crate gates, clippy/rustdoc clean |
| — | **design §12 (response caching and streaming (iv)) — the `O(3N·nao²)` derivative families streamed for the periodic closed-shell gradient**. `integrals::derivative_sink` (`DerivativeSink` / `MaterializeSink` / `ContractSink`, nine families in their own index spaces), the builders re-plumbed through it (`periodic_band`, `h0_anisotropy`, ACP, `γ₂`/`τ₃`/`γ_MFX`/BOCORR — each keeps a materializing front with the old name and gains an `_into(sink)` form), `calculate_impl(stream)` where 15 legs register the adjoint they would have traced, `calculator::streamed_periodic_gradient` (opt-in `derivative_streaming`), `DIAG_RSS` laps, `--streamed` on the probe. **First measured, then built**: the laps showed the 54-atom peak (1410 MiB) was the final derivative pass and nothing else, family by family | strict bit-parity 5/5 and `pbc_forces_stress` 26/26 on the materialized route (bit-identical by construction); streamed vs materialized **3.5e-15 relative** with the energy `to_bits`-equal; clippy `--all-targets -D warnings` and rustdoc clean. **Measured**: 54 atoms **1410.6 → 159.3 MiB**, 128 atoms **853.2 MiB** (materialized: refused at ~17 GB), memory exponent **2.62 → 1.59** (= the SCF's 1.56), time exponent 1.08, CPU +6 %. The gate caught one real mismatch on the way (the anisotropy builder fed the general CN derivatives instead of the basis CN derivatives: 6.9e-5) |
| — | **design §12 (response caching and streaming (iv)) increment 3 — the `nat²·3N` objects removed by construction**. `formula::PairDistanceDerivatives` (one unit vector per atom pair; bit-identical element lookup; the molecular EHT distance gradient in one AO-pair pass instead of one per coordinate, `O(3N·nao²)` → `O(nao²)` time, bit-identical by the exact-zero argument documented on `eht_distance_gradient_components` and gated `to_bits` against the verbatim old code in `formula::h0::legacy_distance`); `formula::AesMultipoleDerivative` (the per-component AES derivative payload without the `pair_radii` clone — every reader contracts moments only, the Hessian's `K·∂y` rebuilds a full set from the base geometry via `with_geometry_of`). A periodic state builds no distance table at all. | strict bit-parity 5/5; the new `to_bits` gate; 695 lib tests (hessian/response/integrals/calculator/multipole/nn/magnetic) + solvation/anharmonic/efield/elastic/internal-strain/pbc_aes/pbc_hessian/TD integration suites green; clippy `-D warnings` clean. **Measured at minimal points** (user,: probes only where a claim needs them): NaCl streamed gradient 54 atoms 175.2 MiB / 128 atoms 873.6 MiB — unchanged within run-to-run variation (159.3 / 853.2 on 09-14), because at 128 atoms the ~100 MB removed lived inside the heap slack the SCF frees; the removal is structural (types), ~48 GB at 1000 atoms. CPU 54 atoms 371 s (−6 %). |
| — | **An earlier change integration**: The piezoelectric response `elastic::piezo` (proper tensor from reduced phases, AES leg separate, improper + convective reported, relaxed ion through the shared `projected_pseudo_inverse`, `d = e·C⁻¹`); the generic solvation value paths ALPB Jet chain + the ALPB analytic row retirement + class-B analytic frozen block, dispatched in `frozen_total` from the state's frozen-P charges; nuclear frozen-Fock derivatives `F^{(a)}_P[X]`/`F^{(ab)}_P[X]` (`response::kernel_jet`); NMR integral families `formula::coulomb` + `dipolar_hyperfine_tensors`, `DipolarPart::Computed` wired through CLI/Python (contributor + main); collinear spin response public-surface gates for `χ_spin` and the W-spin fix in `cycle_build` (main). | The piezoelectric response: NaCl [3,3,3] proper e ≡ 0 below the 1e-6 floor (each leg), LiH chain e_xx 4.489e-4 with the transverse convective term −P_x = −1.494e-3 exact, route deviation 1.28e-9 (O(h²)), reduced-coordinate drift 5.6e-17; ALPB gates 1–8 (5e-10 F_R row, 4e-10 frozen block, relaxed Hessian 2.9e-6); nuclear frozen-Fock derivatives first order ≤1.2e-15 vs `kernel_geometry`, second order Richardson 6.8e-12 / 2.6e-11 with ratios [3.9997, 4.0002]; NMR integral families: nine gates (Laplace 4.4e-15, quadrature ≤5.8e-9); collinear spin response: sum rule 5.6e-16, FD-UHF 1.2e-6; strict bit-parity 5/5; clippy/rustdoc clean. **Audit items opened**: (i) `charge.second_reference` degree label (2, kernel identically zero); (ii) `build_charge_first_order_mu` vs its derivative table on inactive shells; (iii) CPCM-X σ Jet still FD. |
| — | **The parameter-direction Jet seed step 1 — `Direction::Param` for the two exponent classes (`SeededGeometry::{h0_exponent_scale, acp_exponent_scale}`, generic exponents in `contracted_functions_jet`/`acp_projector_block`, `primitive_metric_jet`, `qvszp::normalize_with_jet_metric`; the Jet builder's ACP enumeration reads the shifted view).; the excited-state Hessian follow-up: triplet + UHF-TDA excited-state gradients (`response::gradient`, `kernel_geometry::spin_coupling_geometry_gradient`, `third_derivative::triplet_g_matrix`) — contributor; the `mfx_offsite_gamma` guard removed at the root. | The parameter-direction Jet seed gates: value slots 2.2e-16 / 2.8e-17 / 2.2e-16 vs the shift-rebuilt production matrices, first derivatives vs FD Richardson ratio 3.997 and 2.1e-7 vs the extrapolated FD (S̃, H0); S_proj (the ACP projector exponent of oxygen): Richardson ratio 3.997, 2.1e-7 relative against the extrapolated FD, max|∂S_proj/∂ln p| = 0.29. TD gates: UHF-from-RHF singlet/triplet energies 0 / 1.3e-15 Eh and gradients 1.0e-15 / 3.3e-16; water triplet TDA/RPA vs Richardson FD 7.5e-10 (ratio 3.999); CH₃ UHF-TDA 2.9e-9 (4.155); W leg 5.9 % of the CH₃ gradient. **Lesson (TD contributor)**: a smooth 9.7e-6 bias from SCF non-stationarity passes the Richardson ratio — excited-state gradient gates run at the analytic-Hessian tolerances. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **The parameter-direction Jet seed step 3 — `Direction::Param` for the descriptor classes (`DescriptorLeg::Param`, `ParamDescriptorTables`; `eeqbc::eeqbc2025_chi_derivatives` = the exact affine EEQ response; `coordination::{d4_erf_count_rcov_derivative, gxtb_erf_coordination_rcov_derivatives_with_shifts}`; the seed's base descriptors read the shifted view). Record correction: the `mfx_offsite_gamma` guard removal credited to an earlier change. | Part gates: ∂q/∂χ vs two FD steps 2.5e-14 (affine, no truncation), charge conservation ≤1e-12; ∂count/∂r_cov Richardson at p = 1 and fractional p; ∂CN/∂x vs the shifted production count ratio in [3.5, 4.5] (asserted per atom and coordinate), ≤1e-7 vs extrapolated FD. Matrix gates: value slots 2.2e-16 / 5.6e-17 / 2.2e-16 / 5.6e-17 for S~(χ), H0(χ), S_proj(χ), H0(r_cov); first derivatives Richardson 3.997 in all four cases, 2.1e-7 (S~, H0, S_proj under χ) and 2.1e-7 (H0 under r_cov) vs the extrapolated FD; selective legs bitwise zero on S~ and S_proj under r_cov; shifted base descriptors 2.2e-16 (S~) / 1.1e-16 (matrices moved more than 1e-4 (asserted)). Kink audit unchanged, clippy/rustdoc clean. |
| — | **`hubbard`/`shell_hubbard`/`fock_cscale` analytic adjoints (`nn::kernel_hubbard`: `∂γ_MFX/∂w`, `∂avg_mfx_hardness/∂U`, `∂τ₃/∂η`; the production γ₂/τ₃ gradient contractions fed `∂kernel/∂p`, the unified-exchange `gamma_adjoint`/`bocorr_adjoint`), 11/11 mechanism-A classes analytic; periodic NN-xTB — periodic NN graph (`nn::model::build_edges` full image enumeration, `Edge::shift`); the analytic force-loss adjoint — `nn::force_adjoint` (`∂²E/∂Δp∂R` for `increment`, `hubbard_derivs` via `U^{(R)}`), `nn_train` routing — contributor. | Analytic NN parameter adjoints: class-level vs re-converged SCF FD ≤9.6e-8 (ratios 3.99, closed + open shell), `param_fit` cross ≤8.4e-9, Euler identity 0.000e0, leg shares printed (MFX 1.09 of `hubbard`, BOCORR 1.0 of `fock_cscale`). Periodic NN-xTB: large box 0.000e0, replicas 0.000e0/5.6e-17, translation/rotation 0.000e0/5.6e-17, VJP 1.7e-11 of scale, 28 vs 2 edges. The analytic force-loss adjoint: vs FD of the production gradient 3.8e-8 (27 components, ratios 3.996–3.998), whole-loss FD 2.0e-7, `Σ_s dq_s/dR_c = 0` at 1.0e-14; interchange identity deferred (one route). Strict bit-parity 5/5, clippy/rustdoc clean on head. |
| — | **design §1.4(b) Route-A seed (`CartesianOverlapSeed::seed_route_a`, `route_a_charges`, `RouteAInputs`; `coordination::d4_erf_count_with_radius`; `integrals::QVSZP_BASIS_CN_*` crate-visible) — descriptors/coefficients as Jets from the generic q-vSZP value-path kernels, any order, mixed parameter/geometry seeds; the Jet division value slot = direct quotient (`jet/algebra.rs`). | Gates: value slots all 65 bit-identical to the table seed (`to_bits`; the generic EEQ-BC value path EEQ gate's ulp count of Jet value coefficients went from a few to 0 with the division fix below); orders 1–2 vs the tables ≤4.4e-16 abs (three direction sets); order 3 vs Richardson of the table second coefficients ratio 4.000, 2.5e-11 rel; mixed `(R, χ)`: pure slots 0.000e0, `∂²q/∂R∂χ` 1.4e-14 (ratio 4.000), `∂²S~/∂R∂χ` 5.1e-13 rel (ratio 4.000); refusals typed (the periodic Jet seed / the parameter-direction Jet seed). Jet division: `d4_erf_count_with_radius` bit gate 4000 points; the generic EEQ-BC value path ulp count expected 0. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **design §11c surfaces — piezoelectric tensor (`--piezo*`, `gxtb_rs.piezoelectric_tensor`, `get_piezoelectric_tensor`), spin susceptibility + Fermi-contact couplings (`--spin-susceptibility`, `--spin-couplings`, `spin_susceptibility`, `fermi_contact_couplings`, ASE getters), hyperfine dipolar parity, α(ω) (`--alpha-omega`, `dynamic_polarizability`, `get_dynamic_polarizability`), `orbitals-save` wired (`save_orbitals`); registry rows + census pin 4 → 3; golden cases `cli_golden_piezo`, `cli_golden_spin_alpha` — contributor. | Parity: piezo `e_xx` bit-identical on three surfaces (LiH chain, AES leg 60.4 %), χ_spin bit-identical (water sum rule 8.9e-16, CH₃ 8.2e-11), FC symmetry 1.7e-20, α(0) == static α, orbital JSON byte-identical. Contributor gates: pytest 61/6 skipped, cli_golden 18/5 ignored, clippy/rustdoc clean; maintainer gates on head in the commit message. |
| — | **`response::strain_frozen` molecular + ORDER-generic + Jet density (`FrozenContext::{on_seed, on_seed_with_density, density_jet, gather_with_weighted}`, AES all-orders expansion, shift-aware); the parameter-direction Jet seed step 2 — `nn::adjoint_jet` (4 basis/operator classes); analytic cubic FC — `response::cubic_force` + `assembly_2np1::{nuclear_first_order_legs, ThirdOrderFrozen::{f_ab_trace, w_s_abc}}`. | The generic frozen-energy engine gates (water): 13 sectors 1.4e-15, gradient 5.6e-16, Jet second derivatives 1.0e-11 Eh/bohr² (4.6e-11 relative on a 0.218 scale, worst |ratio − 4| 0.000) / production frozen Hessian 2.3e-9 Eh/bohr² vs the arbitrated difference, third derivative 2.9e-13 (ratio 4.000), density coefficients to 12 printed digits (−2.221234016477e-2 both routes) / to 12 printed digits (+9.889992732964e-2 both routes) / to 12 printed digits (+3.341011059943e-3 both routes); periodic strain gates unchanged. The parameter-direction Jet seed step 2: 13 slots gated, every Richardson ratio 3.998–3.999, worst |analytic − Richardson FD| 1.3e-13 (3.9e-9 relative on the 3.4e-5 qvszp column); the eeqbc_chi column is 1.9e-7 (∂E/∂χ × the 1e-4 inner scale) and agrees to 5.8e-15 (3e-8 relative). Cubic: 5.7e-8 relative (ratio 3.972; 165 triples, max |Φ| 0.827), permutation 1.2e-16, translation 1.3e-12, vs FD route 4.0e-8 relative (worst |Δ| 2.7e-8 on a 0.668 scale). Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **Neighbour lists cell list `periodic::neighborlist` wired into repulsion + D4 (bit-identical re-sorted enumeration; the enumeration gate caught the exact-cutoff band bug); response caching and streaming(ii) `response::geometry_density::GeometryResponseCache` (Hessian fills, APT reads: water 18→9, 21-atom cluster 126→63 solves, 0 differing elements); §9.2 nuclear-moment perturbations and J coupling `magnetic::j_coupling` (FC assembly; symmetry 2.4e-13 / 1.0e-12, vs finite-FC-field UHF on H₂ 4.8e-8 rel with Richardson 3.998, rigid motion 2.7e-12, H₂ `J^FC` 1162.5 Hz [experimental]) — contributor. | Strict bit-parity 5/5; no order reduction claimed for neighbour lists at ≤63 atoms (measured deltas −1 to −6 % CPU). |
| — | **`response::td_response` (completed CPHF legs in the transported basis, the operator geometry derivative `𝒜^b[V]`, the linearized-TDA amplitude response `X^b` on `X^⊥`, the Z-adjoint `Λ^a`), `response::excited_hessian` (theory §20, unsymmetrized assembly with a per-term `HessianBreakdown`), the kernel-Jet second-order slot (`kernel_jet` `s²` slot `g^{(a)}[X,X]`), `gradient::excited_lagrangian` (the Lagrangian pieces shared with the gradient). | The kernel-Jet second-order slot 12 digits vs the density-Jet functional; ω^b (U^b route) vs the Z-vector gradient 1.4e-13; dD_s/dR 2.2e-10 (ratio 4.000); d²ω vs the Richardson FD of the analytic excited-state gradient 9.0e-8 Eh/bohr² (1.3e-8 relative) on a 6.9 scale (ratios 4.000), permutation asymmetry 1.0e-12, translation 9.4e-12; the 2 % defect of the first assembly (the rotation of the W AO embedding) was localized by the piecewise bisection. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **The frozen Fock as a Jet over the geometry in `response::kernel_jet` (`FockPGeometry::frozen_fock`, s⁰ slot: SCC channels + AES s-free slots + H0 / ACP from the builder + `strain_frozen::aniso_matrix_jet` + the degree-1 charge channels + the exchange s⁰ stage); `JetFrozenAdapter::fock([R,R])` → nuclear second-order pairs in `second_order_pair_response`. | `[0,0]` = converged Fock 1.1e-16, `[1,0]` = F_R 1.3e-16, `[1,1]` vs the density-Jet functional 12 digits (symmetry 6.9e-18); nuclear pair P^(ab) vs Richardson FD of dP/dR 1.8e-11 (ratio 4.001), P^(ab)−P^(ba) 1.8e-16. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **Analytic quartic force constants — `response::quartic_force` (2n+2 on four nuclear legs; the `|Λ|≥1` and constraint lines of theory §6.2/§6.3 as density-Jet coefficients + `contract` overlap traces), `assembly_2np2::NuclearFrozenScalars`. | Φ_abc,4 (165 quadruples) vs the Richardson FD of the analytic cubic 2.314e-10 Eh/bohr⁴ (1.2e-10 relative, worst at [2,3,3,4]) on 1.94 Eh/bohr⁴ (ratio 4.000), permutation 1.9e-13, translation 2.8e-12. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **Periodic DC-g-xTB at Γ (the divide-and-conquer track) — the torus partition (minimum-image distances), the cell-width guard (`2·(central+buffer)` against the perpendicular widths, more than one subsystem), the k-point-grid refusal toward the BvK supercell, `DcCalculation::scf_options` and `dc_stress` through the production stress path. | `tests/dc_periodic.rs`: single-subsystem identity on the water cell A 0.000e0 (bit-identical) / gradient 4.0e-11 / stress 7.5e-14; torus chain wrap invariance (partition identical, production 0.000e0 (bit-identical), DC 0.000e0 (bit-identical); the Cartesian partition differs), partitioned tracking 1.76e-6 Eh/atom; BvK `[2,1,1]` DC vs the k-point SCF 1.4e-14 Eh/cell; guard refusals. Strict bit-parity 5/5, clippy/rustdoc clean. Open: three surfaces for periodic DC / `dc_stress`, the Yang–Lee stress gate on a real partition, open-shell periodic DC. |
| — | **The Ewald structure-factor route: structure-factor Ewald + matrix-free periodic charge kernel (`periodic/ewald_matfree.rs`, `integrals/charge_kernels_matfree.rs`, opt-in `periodic_matrix_free_ewald`; derivative buffers alongside it a typed refusal), PBC structure optimization in two modes on three surfaces (`optimize_periodic_fixed_cell` / `optimize_periodic_variable_cell`, `--cell-opt`, `optimize_periodic(relax_cell=)`, ASE `optimize_periodic`), the generic solvation value paths re-verified — contributor. | Ewald: `Γ_per·q` 1.551e-15, `|S(G)|²` 4.010e-15, forces 1.044e-13, shell matvec 1.321e-13; γ2 build 6.0× at 128 atoms but end to end parity (the dense build is 0.6 % of the stage). Optimization: water crystal 7 iterations max|F| 5.035e-5, NaCl variable cell 8 iterations a 10.3402→10.7371 bohr, strictly monotone; Python/ASE 7 tests. Strict bit-parity 5/5. Open: matrix-free on every route, PME, the ASE cross-route lattice-constant gate (Γ 2-atom rocksalt unbound; the 2×2×2 replica binds, >1 h), `--opt` periodic RMS criterion. |
| — | **The analytic anharmonic force field as the production `--anharm` route (`anharmonic::analytic_force_field`: the mode-projected 2n+1 cubic tensor + the 2n+2 `Φ_iijj` on the normal-mode patterns; `analytic_force_field_applies` routing, `mode_differenced_force_field` as the announced fallback and cross gate; `CubicForceConstants::provenance`). | `tests/analytic_anharmonic.rs`: cubic vs Richardson mode differences 9.2e-10 (1.6e-9 Eh·amu⁻³ᐟ²·bohr⁻³ on a 1.72 scale) rel, `Φ_iijj` 6.8e-9 (3.9e-8 on a 5.70 scale) rel, analytic permutation asymmetry 6.5e-17, VPT2 fundamentals within 6.6e-6 (fundamentals 1482.77 / 3370.04 / 3665.62 cm⁻¹, the anharmonic ZPE identical to four decimals) cm⁻¹, the pattern engine vs the Cartesian contraction 3.6e-13 (largest term 0.40; 1872 s for the three gates); `tests/anharmonic.rs` green on the routed path. Strict bit-parity 5/5, clippy/rustdoc clean. |
| — | **The design §14 phonon-suite gaps (`ε∞` SPD assert, the spectrum-union folding identity, the 0.05 cm⁻¹ degeneracy floor measured per structure, ZnS/CaF2 two-route gates), the electrostriction first increment (`dfpt::electrostriction`, a labelled FD of the C11 `ε∞` over the Voigt columns), the periodic legs of the NN adjoint (`nn::adjoint_analytic` under a cell) — contributor; its report was lost to the round limit and the record is written from the code. | spectrum union exactly 0 on every `[1,1,1]` torus, 5.231e-8 cm⁻¹ NaCl `[2,1,1]`, 1.507e-6 ZnS `[2,1,1]`; degeneracy floors eight orders below 0.05 cm⁻¹; electrostriction first-pair symmetry / Richardson window / cubic equalities / rotation identity, and the extended-torus step signature; NN periodic legs vs re-converged FD, large-box limit, `[2,1,1]` replication (numbers printed by the `#[ignore]` tests, not received). Strict bit-parity 5/5, clippy/rustdoc clean on the merged tree. Open: the analytic `(ε,F,F)` electrostriction (needs the d/dk field under PBC), its three surfaces. |
| — | **The uniform-field sector of the density-Jet frozen functional (`SeededGeometry::field`, `FrozenContext::base_field`, sector `external_field`), the quartic engine on mixed slots (`analytic_fourth_derivatives_along`, `Slot`, `FourthOrderFrozen::with_scalars`), analytic hyper-Raman derivatives `∂β/∂R = −Φ(R,F,F,F)` (`response::hyper_raman`). | field sector: value identical to the 12 printed digits (1.775152099992e-3 Eh; ≤1e-12 relative), `−μ·f` identical to 12 digits (8.116175175218e-1), `Tr(X h_F)` identical to 12 digits (3.675073144725e-2), `(F,R)` closed form identical to 12 digits (2.721980176930e-1) (relative); hyper-Raman vs the Richardson FD of the analytic β 1.779e-7 a.u./bohr (3.0e-8 relative, worst at [0,0,0]) on 6.01 a.u./bohr (ratio 4.000), field permutation asymmetry 8.9e-16. Strict bit-parity 5/5, clippy/rustdoc clean. Open: `(ε,F,F)` needs the d/dk field, surfaces, the open-shell frozen-kernel engine. |
| — | **The open-shell frozen-kernel engine first increments — the open-shell density-Jet frozen functional (`SpinInputs`, per-spin exchange `2ΣE^R[P^σ]`, the `spin` sector, `spin_density_jets` / `on_seed_with_spin_densities`) and the open-shell analytic cubic force constants (`nuclear_first_order_legs_unrestricted` on the coupled UCPHF, the unrestricted 2n+1 assembly adding the spin-summed scalars once). | frozen gate on NH₂: spin identical to 12 digits (−1.849311428162e-2 Eh), exchange identical to 12 digits (−1.038598033484e0 Eh), total identical to 12 digits (−5.579534980693e0), gradient 3.7e-16 (scale 3.7e-16SCALE), UCPHF kernel identical to 12 digits (3.254067618106e-2); cubic gate: `Φ_ab,4` vs the Richardson FD of the UHF Hessian 8.3e-10 Eh/bohr³ (6.4e-10 relative, worst at (4, 4)) on 1.30 Eh/bohr³ (ratio 4.008), permutation not sampled (the default `permutation_samples` is 0 on this route; 165 evaluations, 9 UCPHF leg solves, 384 s), translation 1.4e-12. Strict bit-parity 5/5, clippy/rustdoc clean. Open: open-shell second-order pairs → quartic / hyper-Raman / Raman HF form on an open shell, the anharmonic route's open-shell branch. |
| — | **Excited-state vibrational frequencies by Eckart projection (`excited_state_frequencies`), Herzberg–Teller transition-dipole derivatives (`transition_dipole_derivatives`) and the FrozenJet energy channel (`energy([a])`, `energy([a,b])` off the density-Jet frozen functional, Pulay excluded; nuclear displacements, patterns, field axes). | water S₁: 6 rigid-body directions, spectrum vs the FD Hessian within 5.2e-6 cm⁻¹; energy channel + Pulay vs the gradient 1.5e-15 (worst 9.7e-17 Eh/bohr on the 6.7e-2 largest component, every coordinate of a tight-SCF state), vs the frozen Hessian element 4.9e-12 (0.7978306111517 vs 0.7978306111478 on a 0.80 scale); Herzberg–Teller `d|μ|²/dR` vs the Richardson FD of the spectrum 4.3e-12 (scale 4.9e-2), `df/dR` 1.9e-12. Strict bit-parity 5/5, clippy/rustdoc clean. Open (the excited-state Hessian remainder): RPA, triplet, UHF-TDA, the two-root NAC, finite-q excited states; the order-3 Fock seam (arbitrary-order response nuclear directions). |
| — | **Arbitrary-order response nuclear directions — the frozen-kernel engine const-generic over its working Jet (`Engine<D, ORDER, N>`: the pair object `Jet<3,3,20>` and the single-direction Taylor object `Jet<1,4,5>`; the exchange enumerated over density/kernel/S coefficients; `Jet::compose_table` replaces the lifted-Jet trick, `Jet::remap` removed), `FrozenKernelJet::fock_taylor_along`, `taylor_nuclear::NuclearTaylorSource` + `taylor_response_along_pattern` (the recursion over a `Source`), `FrozenKernelJet::frozen_triple` = `FrozenJet::fock([R,R,R])`. | water: order 1 vs gradient 2.5e-15 relative (|Δ| 4.2e-17 on −1.646e-2; stationarity defect 5.9e-17), vs `dP/dR` 8.3e-16 on a 0.25 scale; order 2 vs Hessian 1.9e-10 relative (|Δ| 5.8e-11 on 0.312); order 3 vs 2n+1 cubic 1.8e-15 relative (+6.663880354778e-1 on both routes); order 4 vs 2n+2 quartic 6.9e-16 relative (+9.657372655023e-1 on both routes; 9 leg + 1 pair solves on the 2n+2 side, 4 solves on the Taylor side); frozen triple vs the functional identical to 12 digits (−1.255213905248e-2) / Pulay identical to 12 digits (−9.514050905065e-3) / asymmetry 6.1e-18 (F, scale 2.6e-2) / 6.9e-18 (S, scale 1.3e-2); `fock([R,R,R])` vs `3!·F_3` 5.1e-16 on a 0.51 scale (S: 4.2e-16 on 0.65); the seven engine gates unchanged (5e-16). Strict bit-parity 5/5, clippy/rustdoc clean. Open: Mixed-direction arbitrary-order response (D > 1 nuclear / nuclear–field), periodic arbitrary-order response, the open shell, a fourth-order frozen AO matrix. |
| — | **The periodic Route-A seed (`seed_route_a` on a cell: Jet lattice rows, the image-walked H0 and basis coordination numbers, the folded periodic EEQ-BC system on `JetLinearSolve`, `driver_order = ORDER`) and the periodic AES moment fold (`MatrixKind::Moment { power, gauge }`, `MomentGauge::{Origin, AesPairLeft, AesPairRight}`, `PeriodicFold::aes_moment`) — contributor. | Route A vs the periodic table seed bit-identical / 1.7e-15; order 3 vs Richardson 2.8e-11 (Cartesian) / 2.7e-10 (strain), ratios 4.000; periodic `q_EEQ` 1.5e-15 / 1.1e-15; Moment fold 1098/1098 bit-identical, `dM/dR` 1.1e-13, `dM/dε` 3.8e-14, second vs Richardson 1.4e-11; wrap invariance 5.0e-15. `jet::` 145/145, strict bit-parity 5/5, clippy/rustdoc clean. Open: the fixed-origin periodic moment (retiring the periodic finite-difference rows), descriptor parameter classes on a cell (the parameter-direction Jet seed), `kernel_jet` at PBC (retiring the periodic finite-difference rows / the periodic frozen-kernel Jet); recorded: the AES value-cache vs derivative home-image screen asymmetry. |
| — | **README 967 → 201 lines as a landing page (the registry feature table kept verbatim), the user reference `docs/{README,cli,python,ase,examples,periodic,fitting,notes}.md` (design §11c), the display name `gxtb-rs`, stale script binary names fixed, the `anharm` CLI golden regenerated to the wave-23 wording — contributor. | Link check 43/43, `features` 12/12 (README table), `cli_golden` green after the regeneration, clippy/rustdoc clean, strict bit-parity 5/5. |
| — | **The open-shell frozen-kernel engine second increment — the open-shell mode of the frozen-kernel engine (`build_with_spin`, the per-spin exchange `2X[P^σ]` / `2(V[P^α]+V[P^β])`, the spin channel on the Jet magnetization, `fock_p_directions_unrestricted`, `FockPGeometry::overlap_ab`) and the open-shell second-order pair (`FrozenPairUnrestricted`, `frozen_pair_objects_unrestricted_nuclear`, `second_order_pair_response_unrestricted`, `second_order_nuclear_pairs_unrestricted`). | NH₂: `[0,0]` vs the UCPHF kernel 2.2e-16 on a 1.25 scale, frozen `[0,0]` 2.2e-16 (scale 0.91), frozen `[1,0]` vs the spin `F_R` 1.7e-16 (scale 0.21), `[1,0]` vs the open-shell functional identical to 12 digits (−1.090531819608), frozen `[1,1]` identical to 12 digits (−1.615362948473e-2); `P^{(ab)}` vs the Richardson difference of the UHF legs 4.7e-10 on a 0.19 scale (ratio 0.000), `(a,b)` vs `(b,a)` 6.1e-16. Strict bit-parity 5/5, clippy/rustdoc clean. Open: the open-shell (R,F,F), the open-shell 2n+2 (quartic / hyper-Raman), the open-shell Taylor recursion. |
| — | **The open-shell frozen-kernel engine third increment — the open-shell analytic Raman `dα/dR` (`analytic_raman_tensor_unrestricted`: the symmetric 2n+1 form on the per-spin nuclear + field legs, `3N + 3` UCPHF solves, the R-slot density partner from the open-shell frozen-kernel engine, `g_σ` from `unrestricted_g_bilinear`; catalogue row `RAMAN_DALPHA_DR_SYMMETRIC`; `analytic_raman_applies` routes open shells, a solvated open shell still falls back). | NH₂ doublet: `α↔β` asymmetry 5.0e-16, sum rule 1.6e-11, element-wise 6.0e-7 vs the Richardson sweep of the UCPHF polarizability, raw steps 8.1e-6 → 2.0e-6 of scale, random-contraction Richardson probe 6.8e-11 on 2.41 (ratio 4.106). Closed-shell Raman gates unchanged. Strict bit-parity 5/5, clippy/rustdoc clean. Open: the open-shell HF form (field pairs, 9 solves), the open-shell 2n+2 (quartic / hyper-Raman), the open-shell Taylor recursion. |
| — | **design §8.2 (the imaginary response and magnetizability) — the static magnetizability χ analytic through the imaginary CPSCF (`magnetic::susceptibility::magnetizability`, `MagneticOperators`, `ExchangeSlots`, `imaginary_sector_exchange_kernel`, `finite_field_susceptibility_oracle`; the anti-Hermitian sector of `response::solver`; `giao::h0_first_derivative` closed form) — contributor; the `NotImplemented` audit-list fix (8 files) and the racy cache-gate guard. | N1 1.838e-13; analytic vs the complex-SCF oracle water 8.784e-5 / H2S 3.250e-5 at h = 1e-3 (round-off dominated), Richardson at h = 8e-1/4e-1 ratios 3.9988 / 4.0004 residuals 5.1e-10 / 1.2e-9; He closed form exact; `χ_αβ = χ_βα` 1.4e-17; `∂H0/∂B` ratios 4.001/4.000/4.000; exchange sign: shipped operator vs `+Antisym(K₁[A]ᵀ)` 1.455e-1 (vs `−` 1.968e0) — the transpose confirmed, the 14.6 % gap = theory open 15.8(a) measured. H₂ χ_iso −4.0144e-6 cm³/mol (lit −4.0e-6), benzene Δχ > 0. `magnetic::` 106/106, solver 32/32, scaffolding 10/10, bitparity 5/5, clippy/rustdoc clean. Open: UHF χ per spin, `∂χ/∂R` + interchange gates, σ/J (NMR integral families), PBC (the periodic magnetism stages). |
| — | **The open-shell frozen-kernel engine fourth increment — the open-shell mixed 2n+2 engine (`response::quartic_force_uhf`: per-spin legs and pairs, the open-shell frozen scalars with the spin-summed W tables, `assembly_2np2::fourth_derivative_unrestricted`; the quartic / pattern / hyper-Raman entries route open shells instead of refusing) and the magnetizability three-surface wiring (`--magnetizability`, `gxtb_native.magnetizability`, `get_magnetizability`, the registry row). | NH₂ doublet: `Φ_abc,4` vs the Richardson difference of the open-shell analytic cubic 3.4e-10 on 1.79 (ratio 3.996), permutation 8.8e-14; `(R,F,F,F)` vs the Richardson difference of the open-shell analytic β 3.4e-9 on 1.72 (ratio 3.872), slot-order asymmetry 2.9e-12. NotImplemented stage an audit/4 after listing four files and fixing three literals. Strict bit-parity 5/5, clippy/rustdoc clean. Open: the open-shell Taylor recursion; PBC quartic (the periodic Jet seed/the periodic electric-field response). |
| — | **design §11 (the analytic force-loss adjoint) — the Jet force adjoint `∂²E/∂Δp∂R` on the mixed `(R, Δp)` Route-A seed (`nn::force_adjoint_jet`) and the five mechanism-A parameter legs of the seed (`jet::seed::SEEDED_PARAM_CLASSES`, the H0 level pair, the shell hardness and the two repulsion scales.), taking the analytic coverage from 6 to 11 of 15 classes. | Contributor: worst 1.559e-7 over 117 (slot, component) pairs, loss-level sum 5.095e-8. Main session: the newly analytic columns vs the Richardson difference of the re-converged gradient 1.559e-7 over all nine classes (ratios 3.937-4.015). Found and handled without hiding: `hessian::fock_geometry` is not NN-shift-aware (`cn_covalent_radius` 8.19e-4, `eeqbc_chi` 3.06e-6 on `F_R`), so those points are refused by name and routed back to the exact difference. Open by name: `hubbard`, `fock_cscale`, `aes_dipole_scale`, `spin_scale`. |
| — | **The three-surface wiring of periodic DC, the DC stress, hyper-Raman and the molecular analytic cubic / quartic force constants; `hessian::fock_geometry` reads the NN-shifted tables at every entry point; the CLI matrix's twelve unclassified flags and its stale Raman routing cases. | Native↔ASE: periodic DC and both force-constant routes bit-identical, DC stress 6.6e-21…3.1e-20 rel, hyper-Raman rtol 1e-10 with field-permutation asymmetry 0. pytest 173 passed / 17 skipped; `--features python` clippy and rustdoc clean; strict bit-parity 5/5. The `fock_geometry` fix removes the wave-35 refusal's cause (`F_R` residuals were 8.19e-4 / 3.06e-6 against an 8.6e-9 floor). |
| — | **ECD rotatory strengths in both gauges on three surfaces (`magnetic::ecd`, `--td-ecd`, `gxtb_native.td_ecd`, `get_td_ecd`), closed and open shell — contributor; the two CLI-matrix refusals the newly classified flags exposed. | Manifold sum vs its closed form 1.364e-18 on 3.904e-3; Condon sum rule 6.37e-4 relative with the basis-incompleteness cause recorded; origin shift 1.220e-19 (velocity gauge invariant to 1.626e-19); achiral 1.7e-18 / 2.2e-18; enantiomers 2.37e-17; gauge ratio +0.982 on the strongest state. `magnetic::` 109/109, `td_ecd` 11/11, cli_golden 19 passed, pytest 152 passed / 16 skipped, bit-parity 5/5. |
| — | **The NN-xTB training layer split into the `gxtb-rs-train` binary (dataset manifests, TOML config; the calculation binary no longer carries a dataset parser) — contributor; the 4-argument `magnetizability` integration and its `converged` check in `nn::train`. | Training round-trip and checkpoint gates unchanged; build/clippy/rustdoc clean, bit-parity 5/5. |
| — | **The CPSCF solver surface (`ResponseSolverConfig` on Python/ASE, `HessianReport`, the `Mapping` result access), the CPCM-X apparent surface charge as a Jet (`JetLinearSolve`, review item the Jet-valued CPCM-X charges) and the CPCM-X non-electrostatic terms as a library report (`cosmors`, `sigma_profile`, `smd`) — three contributor; merge and the three type/brace/visibility breaks. | `cpcmx_restoring` 12/12 (four Richardson derivative gates), `jet::cpcm_slice` gates, bit-parity 5/5. Open (closed): the restoring term was not in the total energy, and its `ΔG_cc` leg was divided by 627.509 (invisible to the self-consistency gates). |

| — | **CPCM-X complete in two modes — `--cpcmx-mode scf` (default; the restoring free energy in the SCF through `dG_res/dq`, a variational variant the reference does not have, with `d2G_res/dq2` on the CPSCF kernel through `SolvationState::charge_kernel_action`; `solvation::restoring_charge` reverse mode) and `--cpcmx-mode post-scf` (the reference method, `solvation::cpcmx_post`: dq/dR and d2q/dR2 through the derivatives); SMD/CDS for every solvent (`smd_complete`, numsa tables by `tools/import_numsa_smd.py`); the three surfaces (`--cpcmx-mode`, `cpcmx_mode=` on calculate/hessian/frequencies and their reports, `GxTB(cpcmx_mode=)`); the CLI command layer (`src/cli/commands.rs`) — user + the maintainers; the audit closed the wave-39 `dG_cc` unit error (627.5x), the missing `dG_shift`, the gas-constant spelling, the `expect` in `charge_potential`, the finite-B bypass of the post-SCF legs (refused by name); the anharmonic CPCM-X refusal lifted; the FD oracle of the frozen solvation block test-only. | Charge space: `dG_res/dq` and `d2G_res/dq2` Richardson 4.000/4.000 on all rows, map == dense solve 1e-16, map energy == Jet chain 2e-18. Self-consistent: gradient 3.89/3.97 and 4.08/4.05, Hessian row 4.22/4.03. Post-SCF: gradient 3.84/3.96 and 3.95/4.00, open-shell gradient 4.02/3.93, correction Hessian 3.86/3.97 on the fine window (coarse steps straddle a unified response solver switching edge, printed), total vs the transcription report 1.17e-6 Eh on 2.9e-3. The two modes differ by 3.2e-4 Eh (max |dq| 4.2e-2 e). SMD water twin 0; SCF state == Jet functional 5e-18; CPCM frozen block vs FD row 3.9e-8. Build in three configurations, clippy, rustdoc under -D warnings clean; strict bit-parity 5/5; `response::` 218/0 on a commit (the earlier single failure did not reproduce; contributor hunt in progress). Open: the `(R,R,lambda)` route for the post-SCF Hessian leg (response caching and streaming), a non-water SMD hand check, UHF Raman/cubic under CPCM-X (typed refusals), the contributor/contributor magnetic and spin changes in flight. |
| — | **The post-SCF CPCM-X Hessian leg `sum_A v_A d2q_A/dR2` as the mixed third derivative `(R, R, lambda)` by the symmetric 2n+1 assembly — `PerturbationKind::ShellPotential` / `PerturbationId::ShellPotential`, `cubic_force::triple_frozen_directions`, `cpcmx_post::hessian_two_n_plus_one`; one extra first-order solve `U^lambda` instead of `3N(3N+1)/2` pair solves; the pair route kept as the cross gate and the open-shell route; theory section 21. | 2n+1 vs pair response on the post-SCF correction Hessian 3.0e-14 on 1.6e-2 Eh/bohr^2 (energy and gradient identical); the production route's Richardson gate 3.86/3.97; cpcmx_full 7/7, observables 5/5, perturbation 14/14; build x3, clippy, rustdoc under -D warnings clean; strict bit-parity 5/5. |
| — | **An earlier change checkpoint**: periodic analytic cubic force constants (`response::cubic_force` on closed-shell Γ cells, `leading_coordinates`, the periodic AES F_R provenance; `phonon::cubic` analytic route + `--cubic-fc-route`, Python/ASE `route=`); the periodic first hyperpolarizability `dfpt::field_beta` (theory §23: the covariant i∂_k leg, closed-form ∂_kU, k-stacked second-order field responses and the Hellmann–Feynman β); `build_supercell` spin-state fix; the response:: determinism fix; design §19 DFPT product space. + contributor. | ∂_kU vs frame-invariant FD 6.3e-8 (ratios 4.00); β representative independence 4.9e-11; big-box 1/V law 1.08e-2 → 2.83e-3 (ratio 3.82 vs 3.76); cubic leading-coordinate restriction bit-identical; response:: 20/20 runs zero moved bits. Not yet run: the periodic cubic Richardson gates (stopped at 2.7 h: performance finding), the β interchange and centrosymmetric gates. Build x3 / clippy / rustdoc under -D warnings and strict bit-parity at commit time. |
| — | **Merge: PBC analytic elastic constants** — analytic 2n+1 clamped-ion C, `--elastic-fd` cross gate, relaxed-ion via internal strain, three surfaces + goldens. Merge conflict confined to the `cli.rs` Usage one-liner (wave-41 kept, `[--elastic-fd]` restored). | Gated in Linux release: tests/elastic 4/4 green in 171 s (FD stress-probe floor 4.3e-8, FD-vs-analytic tensor 3.5e-7 Richardson with interchange asymmetry 5.2e-15). Physical validity judged: analytic-vs-FD agreement at the stated floors on NaCl + water cell. |
| — | **Merge: periodic UHF CPHF** — Γ open-shell UHF analytic Hessian (`hessian/periodic/open_shell{,_smeared}`), metallic/UCPHF plumbing, `pbc_hessian` gates. Merge conflict confined to the `cli.rs` the periodic Γ Hessian comment (branch side: open shells served). | tests/pbc_hessian 6/6 green incl. `analytic_hessian_accepts_open_shell_periodic_cell` (821 s debug). Gated for the Γ closed/open Hessian acceptance + ASR routes. |
| — | **Merge: molecular GIAO** — NMR shielding (PSO + pair-midpoint DSO + GIAO cross terms, Becke quadrature grid), full four-channel J (FC + SD + PSO + DSO), `--nmr-shielding` / `--j-couplings` on three surfaces. Merge conflicts confined to `cli.rs` (flag declarations kept both, Usage kept wave-41 + new flags, spin-couplings help unioned). | scaffolding 10/10; magnetic+spin lib 181/181 (shielding finite-field oracle, Lamb form, Laplace sign; J FD match, Maxwell symmetry 2.3e-13, DSO grid convergence 3.0e-17); matrix_default_tier green in Linux (6214 invocations, 0 failed) after fixing three stale needles as test debt (anharm Cheap probe; nn/dc entries removed/retargeted for wave-21/24 landed capabilities — no production change); --nmr-shielding water H +34.7 ppm sane, --j-couplings H2 1165 Hz within the 1e1–1e5 order band (contact-density overestimation documented [experimental]). Heavy tier not run here (>60 min debug); pending CI release. Windows CLI-spawning gates could not run on the Windows development host — judged on Linux. |
| — | **Merge: the periodic frozen-kernel Jet + PBC quartic** — periodic density-Jet engine, analytic PBC quartic route + `--quartic-fc-route`, quartic periodic tests, kernel periodic gates + timing probes. Wave-41 already carried the identical cubic test + overlapping route. Conflicts: cli usage/help/step-guard/doc (branch analytic-default wins), matrix quartic-fc family, supercell test formatting. Main-session perf in the same commit: `assemble_cartesian` triple loop rayon-parallel, ordered collect (bit-identical at any thread count). | Gated (light only): kernel periodic gates green (s-slot vs production K[X] 4e-17, refusals); molecular cubic release green 1.1e-16 (validates the triple-loop parallelization). Unfinished (incomplete) -- handed to another AI: the heavy Richardson gates tests/analytic_cubic_periodic (with_aes + without_aes) and tests/analytic_quartic_periodic (2 variants) have never completed (debug >29 min, Linux release >60 min per pair, killed by tool timeouts; without_aes got as far as printing max|Phi| 1.34e-1, asymmetry 6.9e-18, provenance Analytic). Known: one analytic periodic Hessian on distorted NaCl costs 255 s release vs 3.6 s SCF (periodic CPHF dominates, not triples); contributor timing probes (kernel_jet/timing_probe{,2}.rs, ignored) locate AES p-pair blocks at 85-130 s debug serial (production path already rayon-parallel). Next AI: run the 4 heavies in release serial (expect 1-2 h total), then judge physical validity. |
| — | **Merge: PBC magnetism/spin + magnetic-wave import** -- §8.6 step-1 synthetic-TB certificate, MCD/Cotton-Mouton refusal scaffolds + theory, per-spin (open-shell) magnetizability, lab-frame spin-spiral seam + the commensurate lab-frame spin spiral tests, magnon extension, London-orbital ECD refusal, 4 CLI flags + matrix rows + surfaces. The stopped contributor magnetic wave is superseded (its new files byte-identical inside this patch; fable patch verified not to apply on top). Conflicts resolved by content: features union; mod.rs doc table (landed shielding/quadrature kept, open-shell chi + synthetic/CM/MCD rows added); susceptibility per-spin phi Vec + pub(crate) with the restricted tail transplanted onto the sector path (single channel [0], reference field) and branch solve_and_assemble + unrestricted engine kept; shielding readers ported; cli usage/help/validation union; README + theory kept both. | verification 13/13 release (Hofstadter chi 2.3e-9, Chern/Haldane, Streda, 36 s); spin_spiral 5/5 (incl. the b1/4 saddle refusal); magnetic+spin lib 204/204 incl. unrestricted-to-restricted chi agreement (validates the transplant); scaffolding 10/10; matrix default green release (6784 invocations, 0 failed, 386 s). Gated. |
| — | **The merge verification, the mojibake repair, γ and hyper-Raman on the surfaces, the centre-of-mass multipoles, design §20 and §8.8**. The merged main was verified and three gates were red: clippy (7), rustdoc (4), `cli_matrix` (3), all fixed at the root. The mojibake (2071 characters in 5 files) came from the contributor-wave merge commits, not the contributors — every `contributor wave as received` is clean and every `merge contributor wave` that follows is corrupted — and the transform is LOSSY (it swallows the character after each non-ASCII one, welding source lines where that character was the newline), so 165 of 181 lines were restored verbatim from the clean ancestors and 12 site by site. `gxtb-rs --params P hessian x.xyz` silently dropped the command word; a second positional is refused by name now. The printed multipoles are referred to the centre of mass. γ (the second hyperpolarizability) had no surface while the `response` help advertised `--gamma`; hyper-Raman had Python/ASE and no CLI flag; `--unrestricted` exposes the UHF loop on a closed-shell singlet. | build x3 / clippy / rustdoc clean under -D warnings; features 12/12; `dfpt::generalized` 16/16; `cli_matrix` 14/14 (7383 invocations, 3876 documented refusals, 0 failures); H2 octupole vanishes about the centre of mass for both a centred and a shifted placement; γ pairing asymmetry 5.878e-16. |
| — | **The Hall observable, the §20.3 coverage registry as enforced code, one `tools/` directory, and the first PERF actions**. `dfpt::hall` answers `Response<Current, E>` by the Fukui–Hatsugai–Suzuki lattice construction (an exact integer on any mesh, not a differenced curvature), sharing `berry::link_overlap` so the crate keeps one position convention. `dfpt::generalized::coverage` turns design §20.3 from prose into a table whose named entry points must compile. Seven order-dependent rayon reductions were live (six periodic virials plus the matrix-free Ewald reciprocal sum, applied every SCC cycle); the measured symptom was the `bands_dos` golden regenerating a different Fermi level on an unchanged binary. The CLI `--ir`/`--raman` now share the `U^(R)` cache (6N → 3N solves) and stop dropping the design §2.2 verdict. `ao_moment_integrals` is parallel and bit-identical by construction (it sums nothing). | Chern: m=+1 C=+1 raw 1.000000000000 deviation 6.661e-16; m=−1 C=−1 deviation 1.332e-15; m=±3 C=0 deviation 2.2e-17 / 1.6e-16; meshes 8/12/20/32 unchanged; sheet conductance 3.874046e-5 S = one conductance quantum. `tests/thread_determinism.rs` 2/2 with **0 moved bits** at pool sizes 1,2,3,7,16, and the `bands_dos` golden green at RAYON_NUM_THREADS 1/4/16. cli_golden 19/19; stability 13/13; bitparity strict 5/5. |
| — | **Merge: J coupling SD/PSO/DSO + the Fermi-contact FD audit** — contributor. **The FC audit's verdict: the analytic route and a finite-FC-field UHF oracle agree, so the operator normalization is right and the disagreement with experiment is a limitation of the contact density in this model** — pushed into `warnings` by both entry points and carried on all three surfaces. SD, PSO (a finite imaginary field through the complex SCF) and DSO land with per-channel tensors; the FC–SD cross term is the largest single component of the water tensor. | FC: |K − Richardson| 7.1805e-16 (9.40e-9 rel) on H2, 1.5051e-15 (2.69e-8 rel) on H2O+; the H2O+ fine ratio is 2.9600 — inside the SCF noise floor and printed, with the gate arbitrating on the coarse triple (3.8521). PSO ratio 3.9997, 3.68e-10 rel; FC–SD cross 3.9993, 3.76e-10 rel; SD 3.998. Model limitation quantified: H2 FC-only J = 1.16e3 Hz vs ~280 Hz experimental, and |K^FC(O,H)| is 16× smaller than |K^FC(H,H)| on water. DSO has no finite-field oracle and none was fabricated. Merged with zero conflicts; the mojibake scan on the merged tree reports zero. |
#### Known red in the working tree (measured by the maintainers) — All five closed

Kept in full rather than deleted: three of the five were closed by finding the claim wrong (a bisect that moved two variables, a discontinuity that does not exist, a refusal that had become obsolete), and the withdrawal is the part worth keeping.


1. ~~**strict bit-parity 2/5**~~ → **false alarm, withdrawn the same day. The cause was the execution environment, not the code.** Running `cargo test --test bitparity_snapshots` on Windows (MSVC) fails on cobaltocene UHF / water crystal Γ / water k-point 211, each at value 0 (the converged Mulliken charge) with a relative difference of ~1e-13, but **the same source in Linux gives 5/5 passed**. The `.hex` baselines were taken under Linux, and this is exactly what the design notes's two-layer design says from the start: layer 1 is the **pinned development environment**, and f64 bit patterns depend on libm (glibc / OS / CPU) so they do not agree across environments. That the failures are the transcendental-heavy periodic and UHF fixtures while molecular RHF passes is consistent with the same explanation. **Operating rule: strict bit-parity is judged in Linux only. A failure on Windows is not a regression.**
   - **My first attribution was wrong** (I wrote that design §12 (response caching and streaming (iv))'s family skipping was responsible). The bisect did show "restore one line and it is 5/5", but that run **also moved the environment from Windows to Linux**, so two variables changed at once. Withdrawn after running the unpatched current source in Linux and seeing 5/5. **Lesson: a bisect moves one thing at a time, and the build environment counts as one thing.**
2. ~~**clippy**~~ **resolved**: `src/calculator/assembly.rs:1265`'s redundant guard rewritten as `Some([]) =>` (an unfinished piece of the response caching and streaming(iv) work).
3. ~~**`jet::kink_audit`**~~ **resolved (4/4)**: (a) registered `formula/multipole.rs` in `SOURCES` and classified its 14 sites — the 6 lines of the `values()` base-point downcast (not a kink), the AES short-range image loop's `r ≤ 1e-12 || r > sr_cutoff` (numerical guard plus an image set fixed at the base point, design §1.4(e)), `base_positions` (likewise), the coincident-pair exit `r ≤ 1e-14` (numerical guard), and 5 `DIAG_AES_DAMP` format arguments (not a kink); (b) `periodic/lattice.rs`'s four old entries had been invalidated by the refactor to the per-axis window (`softmin_images_window_masked`) and were replaced by four masked-form entries (the bulk function now delegates to it); (c) `jet/builder.rs` left `CLEAN_FILES` with one entry, because the periodic Jet seed introduced `base_positions`.
4. ~~**`tests/dfpt_metallic.rs` gate 5**~~ **resolved**: the metallic DFPT contributor had already recalibrated the non-vacuity floor into relative form (`> 1e-4 && > 1e3 × worst_free`) with a tolerance of 1e-6. After the Fermi-`W` fix in `hessian_energy_weighted_density` the measurement is that **the production force misses −dA/dR by only 3.621e-8 at kT = 0.005 and 4.999e-8 at kT = 0.02** (7.0e-3 before the fix). Gate 5 has turned from measuring the defect into confirming that the production gradient is `−dA/dR`.
5. **`response::strain_frozen` / `response::strain_response`, — Resolved, and the analytic side was never the wrong one.** The first diagnosis (that the test's reference was in the composed frame `(1+ε')(1+ε)`, because `frozen_energy_on_probe` re-seeds the Jet at the probe geometry, so `FD_{ij,kl} = Jet_{ij,kl} + Φ_{il}δ_{jk}`) was confirmed numerically: the gap `−2.399638e-1` against that sector's own first derivative `−2.399695e-1`, agreeing to `2.4e-5` relative, and the correction collapsed the `h0 [0][0]` deviation from `−2.400e-1` to `+5.7e-6` — a factor of 42000. The 40 % size of the original discrepancy was simply the size of the stress.
    - **The `+5.7e-6` remainder that survived that correction is no longer unexplained.** It is the ANTISYMMETRIC LEAK `Σ_ab asym(Ψ')_ab (E^{(I)}E^{(J)})_ab`: a symmetric strain basis cannot see the antisymmetric part of the frozen functional's own generator gradients, so it is left behind. On the distorted-NaCl gate `2asym(Ψ')` is `(+1.117e-4, +3.585e-4, −4.448e-4)`, and `h0 [4][0]` is FLAT across step halvings at `−9.303e-5 / −9.207e-5 / −8.963e-5` against a **predicted** `−8.964e-5`. Flat, not converging — which is what identifies it as a leak rather than a truncation, and is why it looked like `O(h)` before it was understood.
    - **The implementation is a reparametrisation, not a post-hoc correction.** `reference_frame_directions` builds `ε^{(I)} = E^{(I)}F₁⁻¹`, so the probe differentiates in the single frame directly; the `Φ = g·(1+εᵀ)⁻¹` transform this ledger previously named as the fix was superseded. The tolerance was TIGHTENED from `5e-5` (which stood while the residual was unexplained) to `2e-5`, that measurement rounded up, with a separate `O(h²)` convergence witness on the FD spread. The bound is derived from the measurement and says so.
    - ~~**OPEN, and not to be assumed closed**~~ **CLOSED, and the claim was wrong.** The contributor that did this work was stopped mid-investigation with the words *"Gate 3 found a real discontinuity in the reference"*. It was reproduced and **DISPROVED**: a 24-point amplitude walk over `ε ∈ [1e-4, 2.4e-3]` gives a smooth `T̃₀(ε)` whose slope drifts 3.3 % (ordinary anharmonicity), and the inner-FD hypothesis died the same way — sweeping the inner stress step over `2e-3 / 1e-3 / 5e-4` left the residual BIT-IDENTICAL at `2.526655e-5`. What was actually wrong was the reference's FRAME; see the strain response section below for the resolution and the numbers. **The lesson is about the report, not the reference: a stopped contributor's parting sentence is a HYPOTHESIS, and this one cost a search for a discontinuity that does not exist on that component.**
    - ~~The two `strain_response` refusal tests fail for a different and BENIGN reason~~ **DONE**: the frozen-strain ledger reports every sector as covered, so the deferral no longer fires and the empty-parameter-store fixture reached a parameter lookup instead. The tests were stale in the direction of progress, so the TESTS were rewritten rather than the code — they are now `the_strain_deliverables_validate_their_arguments_and_no_longer_defer` (`src/response/strain_response.rs:2728`), which asserts the argument validation that replaced the refusal.


#### The analytic elastic tensor was right; the reference was in the wrong frame (resolved )

The clamped-ion gate stood at `max |C_analytic − C_FD| = 8.729e-4` Eh/bohr³
against a `1e-5` bound — 18 % of the tensor's own scale — and **all of it was
the reference**. Three hypotheses, two killed by measurement:

| hypothesis | verdict |
|---|---|
| the reference's frame | **Confirmed** — 97 % of the gap |
| the reference's own inner FD | **DISPROVED** — sweeping the inner stress step over `2e-3 / 1e-3 / 5e-4` left the residual BIT-IDENTICAL at `2.526655e-5`; the step is inert because the stress is analytic on this path |
| a discontinuity in the reference | **DISPROVED** — a 24-point walk over `ε ∈ [1e-4, 2.4e-3]` gives a smooth `T̃₀(ε)` whose slope drifts 3.3 % (ordinary anharmonicity). Recorded because a contributor had reported finding "a real discontinuity in the reference"; on this component there is none |

`elastic_constants` differences the raw stress. `periodic_stress` returns
`σ = W/V(ε)` with `W` the virial about the strained configuration, so at a cell
carrying stress that difference is not `∂²E/∂ε²`. `elastic::third_order`
already records this as an error it had to fix once (it broke permutation
symmetry by `7.8e-3` on compressed NaCl) and uses the per-probe
`G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹`, `T̃_α = (1/V₀)∂E/∂ε_α`. The SECOND-order route did
not. **The tell was that the miss was identical against both references**
(`8.649e-4` vs the FD route and vs the L-BFGS route): both take their stress
from `periodic_stress` and difference it raw, so one frame error lands on both.

**Measured after correcting the reference** (`tests/internal_strain.rs`,
`frame_corrected_elastic_reference`):

| fixture | frame-corrected | raw σ |
|---|---|---|
| distorted NaCl | **9.456e-8** | 8.729e-4 |
| ideal NaCl | **1.510e-7** | 8.649e-4 |

A prediction of mine was wrong and is worth recording: I expected the
correction to be `O(σ)` and therefore to vanish on the ideal cell. It does not
— ideal NaCl misses by the same `8.6e-4`, so the frame error is more general
than "pre-stress only".

**No tolerance was loosened.** design §7's `1e-5` passes with a hundredfold
margin. The step is `2.5e-4` rather than the `1e-3` default, justified by
Reference convergence and not by which value looked best: halving it again
moves the reference by `7.42e-8`. The default is tuned for the main block, and
the shear block (`|C₄₄| ≈ 1.4e-4`) is forty times smaller, so the same absolute
`O(h²)` contamination dominates there — which is also why the residual sequence
Looked erratic (`2.5e-5 → 5.0e-5 → 9.5e-8`): the argmax hops between entries of
very different magnitude, and no threshold is crossed anywhere.

**Status: two of the three gates recovered.**
`analytic_clamped_ion_elastic_constants_meet_the_stress_finite_difference` and
`analytic_relaxed_ion_on_rocksalt_is_the_clamped_tensor` are un-ignored and
green (the latter can use the clamped corrected reference because `Λ ≡ 0` on
rocksalt). `relaxed_ion_from_internal_strain_tracks_the_lbfgs_route` stays
`#[ignore]`d: its water cell has `Λ > 1e-3`, so it needs a RELAXED-ION
frame-corrected reference (the same transform with an ion relaxation per
probe). Its `Λ` leg passes at `1e-4`; only the `C^rel` comparison is affected.

**Wired (design §11c DoD).** The analytic tensor is now the
Production route on all three surfaces, and the finite-difference one is kept
as the cross gate design §15(a) forbids deleting:
`elastic::analytic_elastic_constants` (a report carrying `converged`,
`warnings`, `Provenance`, the measured `interchange_asymmetry`, the two `2n+1`
blocks and the relaxed-ion `Λ` / `Φ⁺` diagnostics) behind `--elastic`,
`gxtb_native.elastic_constants` and `GxTB.get_elastic_constants()`; the
reference route is `--elastic-fd` / `finite_difference=True`. Which route ran
is never implicit: one screen (`elastic::analytic_route_blocker`, read by the
CLI and by the Python binding so they cannot drift) names the configurations
outside the analytic route's scope — open shell (the periodic open-shell response), an external field under
PBC (the periodic electric-field response), solvation (the generic solvation value paths), the iterated q-vSZP basis, a finite electronic
temperature (metallic DFPT) — and the fallback prints the reason / returns it in
`route_reason`. The stale "not validated " notes on
`analytic_clamped_ion_elastic_report` and
`analytic_clamped_ion_elastic_constants`, and the stale `#[ignore]` claims in
two `tests/internal_strain.rs` doc comments, were corrected in the same pass:
they had outlived the resolution above by a week.

**The frame correction is a closed form, and the route switch is a USER-VISIBLE
definition change at a stressed cell.** Differentiating
`σ(ε) = G·(1+ε)ᵀ/V(ε)` gives `B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J` between the
raw-stress FD tensor `B` and the analytic `C` (the per-probe `G(ε)` transform of
`frame_corrected_elastic_reference` is its exact, un-linearised form). The
`--elastic` CLI golden (He cell, far from equilibrium) moved exactly as it
predicts — `C12` −3.49e-4 → −2.95e-5, `C44` 1.69e-4 → 5.30e-5, `C11` unchanged;
the three `σ` read off the six off-diagonal normal entries agree pairwise to
`≤ 8e-10`, the three shear entries close on them to `≤ 1.9e-9`, and the
diagonal differs by `2e-8` (the FD route's `h = 1e-3` truncation), all at the
golden's six printed figures — and
`tests/elastic.rs::the_fd_route_is_the_analytic_tensor_plus_the_closed_form_stress_terms`
now asserts the identity on both production entry points (He and the sheared
water cell). The golden was regenerated for it.

**The strain legs under full default physics: gated on water, not arbitrable on
NaCl (open).** `strain_legs_meet_the_converged_density_richardson_under_full_physics`
(AES and the H0 anisotropy both on, all six Voigt) meets the converged-density
Richardson reference to `6.380e-6` of scale on the water cell with 13 elements
arbitrated and every ratio in `[3.5, 4.5]`. On distorted and ideal NaCl the
arbiter refuses the reference (351/421 and 63/63 elements out of window, ratios
flat near 1 for many elements ⇒ per-probe jumps ~`1e-5` of the converged NaCl
density, not truncation) — recorded in the `#[ignore]` diagnostic
`strain_legs_on_nacl_reference_is_not_arbitrable`. The density-variational
tensors built on those legs (`C` 9.456e-8 / 1.510e-7, `Λ` 1.653e-7) are what
gate NaCl today; the source of the jumps is not found.

**Two other defects fell out of this.** The ideal-NaCl leg had never executed
(the distorted leg failed first), and its `swapped_xy` helper swapped only the
x/y columns — flipping `det A` and handing `Lattice::new` a left-handed cell.
Fixed to the similarity `P A Pᵀ`. And the `cli_golden` comparator's per-line
floor is relative to the line's own largest magnitude, which collapses when
that magnitude is itself at machine precision: `--beta`'s `worst CPHF residual`
line was pinning `4.295e-16` to eight figures with a floor of `4.3e-26`, so a
correct solver change turned it red. Given an absolute floor (`1e-12`, derived).

#### Analytic fourth-order elastic constants step one: the FOEC refusal's premise was a signature, and the measurement says so

- **What the refusal claimed, and what was actually true.** analytic fourth-order elastic constants said
  the `2n+2` engine needs, per strain pair, `F^{(ε_I ε_J)}_frozen`,
  `S^{(ε_I ε_J)}` and the density-differentiated `F^{(ε_I)}_P[X]`, and that
  the frozen-kernel Jet builds those three "for cartesian directions only".
  The second half was true of `fock_p_directions`'s argument type and of
  nothing else: the direction only ever reaches the seed, and the seed already
  dispatches on `Direction` and already turns a `Direction::Strain` into the
  affine tangent. One generalized signature (`fock_p_seeded_directions`, with
  the Cartesian entry wrapping its patterns and delegating — one body, not
  two) and the objects come back.
- **Measured before assembling anything**, which is what turned a reading into
  a fact: `(xx,xx)` 23.08 s with `|F^{(ε_Iε_J)}_frozen|max = 1.010362e1` and
  `|S^{(ε_Iε_J)}|max = 6.624784e1`; `(xx,yy)` 25.46 s; `(xx,yz)` 30.88 s with
  both an order smaller, which is what a shear pair should look like. No
  `frozen_refusal` on any of them. Priced in design §12 (the heavy-gate backlog) entry 6, including
  the part that is not measured (the second-order strain CPHF and the
  assembly) and the reason the deliverable is a gated subset rather than a
  1296-entry tensor.
- **A refusal that names an object is still a claim to re-test.** The three NN
  refusals written in the previous batch name objects too
  (`avg_mfx_hardness`, `aes_dipole_kernel_scale_from_cn`, `W = ½PFP`); this
  one named `fock_p_directions`'s Cartesian-only directions and was right
  about the object and wrong about why it was blocking. The lesson is not that
  the refusal was bad — it was specific enough to be falsifiable, which is why
  it could be falsified — but that "names an object" and "the object cannot be
  had" are different statements, and the second one deserves its own
  measurement.

#### Four attempted, one closed, and three different blockers

- **The four remaining classes were not blocked by one thing.** The batch was
  framed as "place the Route-A seed at the one read site", and that is true
  for exactly one of them. `fock_cscale` has one site and a geometry-free,
  exactly-linear dependence. `hubbard` has two sites and the second lives
  inside an `f64 → f64` kernel. `aes_dipole_scale` has one site but its
  parameter arrives as a pre-computed table whose derivative is
  geometry-dependent. `spin_scale` is a structural zero wherever the route
  runs. Writing three different refusals instead of one shared sentence is
  what makes the next attempt cheap: the reading now says which of the three
  is a signature change and which is a new seeded quantity.
- **The temptation I refused: a first-order Taylor placement for `hubbard`.**
  `nn::kernel_hubbard::avg_mfx_hardness_deriv_first` already exists, and the
  MFX factor is geometry-independent, so `w + t·u·∂w/∂u` would have been exact
  for the `(1,1)` mixed term this consumer needs — and silently wrong at a
  second parameter order, on a seed that is shared. The BOCORR placement is
  exact at every order because the kernel is genuinely linear; mixing an exact
  leg with a truncated one under one seed is the kind of thing that passes
  every shape check.
- **The cost measurement inverted the assumption, again.** The fallback is
  2·n_slots SCF solves and was supposed to be the expensive half. On water it
  is 132 solves for **2.1 s**, against **5.2 s** for the analytic route —
  which computes all ten classes in one CPHF pass, a fixed cost that a
  three-atom system cannot amortize. The analytic route is a crossover, not a
  uniform win, and the number belongs in the training loop's route choice.
  This is the third batch in a row where measuring the thing rather than
  assuming its direction changed what could be claimed.
- **Correction to my own reading of that number.** I reported the
  crossover without knowing the fallback's scaling, and the performance contributor
  then measured it: `consistent_calculate` spends `1 + 14·nat` SCF calls per
  `--nn` single point, exactly, filling the non-analytic columns by central
  difference (24 atoms: 1 → 337 calls, 0.25 s → 94.52 s). So the fallback is
  Linear in `nat` with each SCF itself growing, and each class made analytic
  deletes `2·nat` SCFs from every point. My three-atom measurement stands and
  should stay — but reporting a crossover without its other end invited
  exactly the misreading the coordinator caught: "analytic loses" is true at
  three atoms and meaningless at any size worth training on. A cost comparison
  needs both ends of the curve or it is a number with a story attached.
- **`spin_scale` is the open-shell trap in its own form.** A closed-shell gate
  would have produced an analytic column of exactly zero, matched a reference
  of exactly zero, and proved nothing. The route cannot run open-shell at all
  (`W = ½ P F P`), so the class is not "not yet placed" — it is placed nowhere
  the answer is non-zero, and that is what the refusal says.

#### PERF: acting on the survey, and what a shared box lets you claim

Seven survey items. The discipline that mattered more than any of them: **on
a box whose load average never falls below about 8, a wall-time difference of
a few per cent is not evidence, and a call count is.**

- **The first after measurement was worse than the baseline** — 96 atoms
  0.933 → 1.557 s median — because the load had gone from 3.91 to 10.31
  between the two runs. Rather than re-run until the numbers looked right, I
  instrumented the two halves of the ACP block with `profiler::profile_scope`
  and measured what does not move with the load: `scc.acp.hamiltonian_build`
  reports **2 calls against `scc.acp.contract`'s 16**. That is the memo's
  entire claim, stated as a count. The wall-time comparison came later, at a
  comparable load, and agreed (0.8249 → 0.6389 s min-of-5).
- **A discarded object was hiding behind the measured one.** The survey named
  the Hamiltonian build; reading the call site showed that
  `acp_energy_fock_weighted` also returns `projector_overlap_adjoint` — two
  matmuls and a density transpose — which the SCC Fock path never touches and
  the gradient assembly does. It was being built and dropped every cycle. The
  lesson is the one from the Maxwell finding in the previous batch: when you
  are at a call site anyway, read what it does with the whole result.
- **Three fixed chunk counts were bounding the wrong quantity.** 64, 16 and
  1024 pairs, each documented as a memory bound. A count only bounds memory at
  the size it was chosen for, and it buys a barrier per chunk everywhere else.
  Restating the bound in bytes and deriving the count keeps the documented
  invariant and returns the time — and it collapses three constants into one
  policy.
- **The `U^(R)` cache was neither a 2× nor a refusal; it was unobservable.**
  It hits: a real CLI `--ir` run now prints `9 reused from the Hessian's
  cache, 0 solved here`. What it is not is 2× of the run, which is what a
  24-atom wall-clock comparison was implicitly testing — the claim was always
  about the APT leg. The counters are printed on every run now, and the empty
  branch names all three ways it can be empty instead of one.
- **design §12 (the scaling survey)'s "the CLI does not use it" is corrected by that line.** The
  CLI passes `geometry_cache.as_mut()`; the claim was either stale or wrong,
  and a printed counter is what makes it checkable per run instead of per
  audit.
- Every item was gated by `bitparity_snapshots` and `thread_determinism` after
  each change, plus a bitwise gate of its own: the parallel loop against the
  original nest element by element, the one-pass multipole series against the
  per-rank route component by component, the memo's contraction against the
  full route's energy, and a source scan that every write to a memo input
  clears the memo.

#### Analytic higher-order piezoelectricity: a Maxwell relation I stated wrongly, and a floor that is neither the SCF nor the vacuum

`elastic::piezo_higher` adds `∂e/∂ε` and carries `∂e/∂F`;
`dfpt::electrostriction` is wired to all three surfaces and a registry row.

- **I stated the Maxwell relation wrongly, and the measurement caught it.**
  The module first claimed `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I`. On a polar
  tetragonal cell that failed by 31 %, and on the LiH chain by a relative
  `1.041` — i.e. completely. The cause is a convention and not the stencil:
  `e` is the proper tensor and carries a `1/V` re-evaluated at every corner,
  so the symmetric object is `∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})`. Restoring
  that term takes the residual from `4.476e-4` to `1.937e-6` on a scale of
  `4.300e-4`, a factor of 231. Both numbers are now reported, because the
  correction being visible is the point. What made it findable was comparing
  the failing gap (`3.81e-3`) with the size of `e` itself (`3.62e-3`) — they
  were the same order, which is what a dropped `e·tr(ε)` term looks like.
- **The analytic route is blocked structurally, not by unfinished work.** the design notes
  §13's own row says the `(ε,F,F)` tuple needs no second-order response, and
  both `U^ε` and `U^F` exist here. They cannot meet: the analytic field slot
  refuses `molecule.cell().is_some()` (under PBC the uniform field is a `d/dk`
  perturbation), the strain slot refuses a molecule without a cell, and a
  finite field under PBC is refused at the SCF. Three mutually exclusive
  preconditions, verified by reading the three refusals rather than by
  assuming. The typed refusals name the two (and, at `(F,ε,ε)`, three)
  concrete missing objects.
- **The nested stencil has a floor, and I spent two controls finding out what
  it is not.** Differencing a quantity that is itself a central difference
  divides its floor by `2h`, so the step-halving ratio degrades as `h`
  Shrinks (`+3.77` at `6.4e-2` down to `−0.45` at `8e-3`) — the signature of a
  floor reached from above. Tightening the SCF by 1000× changed nothing to
  Nine significant figures, and removing the vacuum did not restore the window
  either; on the dense cell the `x↔y` symmetry pairs agree to `2e-11`, so the
  route is deterministic and the wobble is in the stencil. Recorded as the heavy-gate backlog
  entry 5 with the object that would remove it (a mixed second difference of
  the reduced Berry phase, one division by `4h_Ih_J` instead of two nested
  ones, which needs per-strain phases `elastic::piezo` does not expose).
- **Where the ratio cannot be reached, the gate does not loosen it.** The
  `[3.5, 4.5]` window is still asserted for every component that reaches it;
  the ones that do not are named with their raw `D_h, D_{h/2}, D_{h/4}`, and
  the criterion the gate asserts in their place is a different and stated one
  — the value does not move when the outer step is halved (`5.6e-3` of the
  tensor scale). An outer step below `4×` the inner one is refused outright,
  because then the outer probes sit inside the inner stencil's own reach.
- **A planning error worth recording.** I ran the dense-cell probe as a full
  `(outer step) × (two directions)` sweep without first timing one tensor
  there, and it took 963 s — on a fixture where one tensor turned out to cost
  49 s against the LiH chain's 1.2 s. That is the very lesson this batch was
  told to apply, applied to the first fixture and not to the second.
- **The backslash-continuation trap once more**, in the `piezo_higher` step
  guard, and caught by driving the CLI rather than by a test. Repaired with
  the plain-text editor. Two of the last three batches found their real defect
  by driving the CLI end to end.

#### Electron-phonon coupling: measuring the cost inverted the prediction, and an exact identity fixed the vertex convention

`dfpt::elph` adds the electron-phonon vertex, `α²F(ω)`, `λ`, `ω_log` and the
Allen–Dynes `T_c`. Wired to `--elph`, `gxtb_native.electron_phonon`,
`GxTB.get_electron_phonon`, registry row.

- **The instruction was to measure one `q` before committing to a mesh, and
  the measurement contradicted my own earlier note.** I had written that "a q
  mesh multiplies that". It does not: the per-`q` work is 0.02–0.16 s and the
  `DynmatQInputs` build is 48–239 s, i.e. the mesh is bounded by the build and
  by how many commensurate `q` the BvK torus has. The numbers, and the
  `[6,1,1]` build that refused outright, are in design §12 (the heavy-gate backlog) entry 4.
- **The convention was fixed by an exact identity, not by a tolerance.** In a
  non-orthogonal basis `δε_n = 𝔉_nn − ε_n 𝔰_nn`, and the metallic path of
  `solve_q` already computes exactly that from theory (17.5). The symmetric
  (Löwdin) vertex `𝔉_mn − ½(ε_m + ε_n)𝔰_mn` reduces to it on the band diagonal
  at `q = 0` bit for bit, because `0.5*(ε + ε)` is `ε` in IEEE-754. So the gate
  is `==` over 96 elements of a real crystal, and a failure would be a real
  disagreement (left and right band blocks that are not the same object) and
  never a rounding artefact. Carrying `deformation_potential` on the result
  exists only so the two spellings can be compared this way.
- **A hole in the Brillouin-zone sum blocks the average entirely.** Some
  commensurate `q` of these small fixtures are refused by the `q`-phased
  kernel symmetry screen, because the response images are at round-off
  (relative defect 2.027e-8 on a scale of 1.561e-7). The driver reports the
  per-`q` frequencies and the refusal, and then produces no `λ`: renormalizing
  over the `q` that did solve would turn a missing sample into a wrong number.
- **The self-inflicted defect this change: one smearing for two energy scales.**
  The first revision used a single `σ` for both the Fermi-surface deltas and
  the phonon delta, as the formula in most write-ups suggests. On the Li chain
  that is an electronic `σ` of 0.01 Eh (2195 cm⁻¹) smearing a 261 cm⁻¹ branch,
  and the `ω_log` it returned, 422 cm⁻¹, was above the highest mode — a
  property of the Gaussian, not of the spectrum. Caught by looking at the
  end-to-end number rather than only at the gates. They are now separate
  required inputs and `σ_ph/ω_max` is on the report.
- **A second self-inflicted gap, found only by driving the CLI end to end.**
  The route refuses an integer-filled state, which is right, but it accepted a
  Smeared state whose nearest band is 4.8 `σ_F` from `E_F` — i.e. a gapped cell
  with an electronic temperature on it, where `N(E_F) = 3.0e-4 Eh⁻¹` is the
  Gaussian tail and every `λ` divided by it is a statement about the smearing.
  The gates could not have caught it: the synthetic fixtures put the electrons
  exactly on `E_F` by construction. Now reported as `nearest_band_offset` with
  a warning above 3 — reported and not refused, because a coarse k grid can
  make a real metal look gapped and the threshold would be a number nobody
  chose.
- **The backslash-continuation trap bit again**, twice, in `src/cli.rs` and
  `tests/cli_matrix.rs`: a trailing backslash inside a Bash-tool heredoc is
  eaten, joining two Rust string lines with their indentation and producing
  messages full of long runs of spaces. Repaired with the plain-text editor.
  The rule that follows: never write a Rust string continuation through a
  shell heredoc.
- **A rustdoc ICE that is not ours.** `RUSTDOCFLAGS=-D warnings cargo doc
  --no-deps --features python,train` ICEs in rustc 1.97.1 inside the
  `numpy 0.23.0` crate own `ToPyArray::to_pyarray` intra-doc link
  ("no resolution for ... MacroNS"). The standing gate (default features) is
  clean; the python-feature doc build is blocked by the dependency.

#### Crystal lattice IR: the LST two-route gate closed, and the third feature the Γ-only cell blocks

`phonon::crystal_ir` adds `ε(ω)`, the normal-incidence reflectivity and the
mode IR intensities on top of the static tensor `phonon::dielectric` already
produced, with a spectrum file in the `--ir-spectrum` house style. Wired to
`--crystal-ir`, `gxtb_native.crystal_ir`, `GxTB.get_crystal_ir`, registry row.

- **`γ` and `ε∞` are inputs with no default.** Both surfaces refuse without
  them. `γ` stands for anharmonic decay, isotope and defect scattering and
  instrumental width, and it is echoed in the report and in the file header so
  a width quoted from the file is visibly the width supplied to it.
- **The transverse character is declared by the caller and echoed**, because
  the module cannot detect it; `declaration = "lo-split"` is a typed refusal
  (the macroscopic field would be counted twice).
- **The LST TWO-ROUTE gate is closed.** `phonon::dielectric`'s own header
  recorded that "nothing here yet falsifies `dd_split`'s splitting against
  `Z*`/`ε∞`": the old test supplied the right-hand side from the same mode sum
  rearranged. `longitudinal_gamma_frequencies` now builds the LO spectrum by
  adding `dd_split`'s Ewald-split non-analytic term (with its Gonze–Lee
  on-site correction) to the Γ dynamical matrix in its spectral form, and it
  reproduces the cubic-diatomic closed form
  `ω_LO² = ω_TO² + 4πZ*²/(Vμ ε∞)` to the printed digits on two fixtures:
  `200.0000 → 250.017234` vs `250.017234` cm⁻¹, and
  `350.0000 → 362.787899` vs `362.787899`. The transverse partners stay at
  `200.000`/`350.000` and the acoustic branches at `0.000`, so the term acts
  on the optical subspace only, as it must.
- **The acoustic branches are asserted to carry zero oscillator strength**,
  on their computed mode effective charge. `static_dielectric_tensor` used to
  `continue` past them; it now computes and carries their `S^m` in
  `StaticDielectric::acoustic_strength`, and the IR route refuses on it.
  Stepping over a mode checks nothing; asserting `Σ_κ Z*_κ = 0` checks the
  charges.
- **Found by its own gate, and fixed in the production path.** `ε(ω = 0)` came
  out one ULP from the static tensor because the textbook complex division
  computes `n·a/a²` where the static route computes `n/a`. Replaced by
  SMITH'S algorithm, which reduces to exactly `n/a` at `ω = 0` (so the gate
  needs no tolerance) and also removes the `a² + b²` overflow of a lightly
  damped mode far from resonance. `ω_m² − ω²` is factored as
  `(ω_m − ω)(ω_m + ω)` for the same reason the `qha` fits are centered.
- **Measured physics on the constructed diatomic**: `Re ε < 0` over 164 grid
  points between to and LO, peak `R = 0.9374`, `Im ε` peaking at
  `200.014 cm⁻¹` (the to mode), `Im ε > 0` everywhere above zero and
  `R ∈ [0, 1]` throughout.

**The real crystal refuses, and it is the same cause as the previous two
items.** `--crystal-ir 1 1 1` on rock-salt NaCl (139.2 s) stops at
`optical mode 0 is at −265.571 cm⁻¹, at or below the soft-mode floor` — the
Γ-only two-atom spectrum has an imaginary optical branch, so `S/ω²` would be
an artefact of the floor. That is the third feature blocked by the one
measured defect now recorded in design §12 (the heavy-gate backlog) entry 3.

#### Quasi-harmonic expansion and thermal transport quasi-harmonic: `α_V` as an identity, and the two ways a real fixture said no

`phonon::qha` minimizes `F(V,T) = E_static(V) + F_vib(V,T)` over volume, one
analytic supercell Hessian per sampled volume. Wired to `--qha N1 N2 N3`,
`gxtb_native.quasi_harmonic`, `GxTB.get_quasi_harmonic`, with a registry row.

- **`α_V` is the identity `(∂S/∂V)_T / B_T`**, from `∂F/∂V = 0` at the
  minimum, so no finite difference enters a production value. `B_T` is the
  analytic curvature of the fitted equation of state, `(∂S/∂V)_T` the analytic
  derivative of a least-squares quadratic through the sampled entropies, and
  both fits report their residual. `C_p − C_v = T V α_V² B_T` is printed
  separately because it is identically zero in the harmonic approximation.
- **Found by its own gate, and fixed in the production path**: the quadratic
  `S(V)` / `C_v(V)` fits solved the normal equations in raw volume, whose
  Vandermonde columns are `1`, `10³`, `10⁶` for a cell of a few hundred bohr³.
  A constant `C_v(V)` interpolated to itself wrong in the ninth figure.
  Centering on `v − v̄` fixed it and took the entropy residual of an
  exactly-linear `S(V)` from `2.770e-18` to `3.388e-21`.
- **Found by the first real-crystal run**: a grid that does not bracket a
  minimum aborted the whole scan through the equation-of-state fitter's error,
  discarding five Hessians. It is now a per-temperature refusal carrying that
  reason and the window it was tried on, because the fix ("widen the scan") is
  information and an aborted run is not.

**No real-crystal `V(T)` table could be produced on the fixtures in reach, and
the reason is measured, not assumed.** Both available cells refuse, for two
Different and both correct reasons:

- The 3.6 Å H₂ box (89 s for five volumes at `[1,1,1]`) is a vacuum cell
  around a molecule, not a crystal: its pressure is negative at every lattice
  constant sampled (`−57.408, −40.625, −28.911, −20.602, −14.669, −7.396,
  −3.098` GPa at `a = 2.8 … 4.5 Å`) and approaches zero from below, so `E(V)`
  has no bound minimum to bracket. The refusal says exactly that: "the E(V)
  fit has no stationary point: the scan does not bracket a minimum".
- Rock-salt NaCl (1653 s for five volumes at `[1,1,1]`) refuses the same way
  at its default ±3 % window. Its pressure at `a = 5.6 Å` is `+25.480` GPa and
  falls only to `+4.276` GPa by `a = 6.4 Å`, so the Γ-only minimum — if it
  exists — is far outside any window a QHA is meaningful on, and that cell is
  independently Born-unstable there (see the derived elastic quantities entry above). Same root
  cause as the missing Christoffel Debye temperature: Γ-only sampling of a
  two-atom cell. The fix is a supercell, and it is a PERF question.

#### Derived elastic quantities Christoffel: the label is measured, the instability is reported, and the Γ-only cells say no

`elastic::christoffel` turns `elastic::moduli::christoffel_velocities` — three
bare numbers that reached no surface — into the direction-resolved object with
its polarizations, the solid-angle averages, the anisotropic Debye velocity
and a `ChristoffelSource` that names which `C` produced them. Wired to
`--christoffel`, `gxtb_native.christoffel_velocities`,
`GxTB.get_christoffel_velocities`, with a `features::feature_registry()` row.

Three decisions worth recording:

- **Quasi-longitudinal is decided by `|p̂·n̂|`, not by the largest eigenvalue.**
  Measured to matter: on the Γ-only silicon cell along `[110]` the fastest
  branch is quasi-TRANSVERSE (`6552.5` m/s, `|p̂·n̂| = 0.000`) while the
  quasi-longitudinal branch is `4569.8` m/s (`|p̂·n̂| = 1.000`). The shortcut
  would have swapped the labels on a real crystal in the first fixture tried.
- **The pre-stressed operator is refused (acoustics of a pre-stressed medium)**, not approximated.
  `Γ = C:n̂n̂` is the unstressed form; a medium with `σ⁰` needs the Birch
  coefficients, whose initial-stress terms are first order in `σ⁰`.
  `C⁽²⁾ + C⁽³⁾:ε` has the same indices and is a different object. The route
  additionally warns with the ratio when the supplied `C` carries a
  non-negligible base stress.
- **A non-positive Christoffel eigenvalue is reported per direction and the
  sphere's averages are withheld.**

**What the real crystals said, and whose defect it is.** On the Γ-only
two-atom fixtures both crystals are elastically unstable in shear, so no
Debye temperature could be produced there: rock-salt NaCl at `a = 5.6 Å` gives
quasi-L `5143.0 / 6021.1 / 6286.6` m/s along `[100]/[110]/[111]` with the
shear branches unstable (`−20.470 GPa` along `[110]`), and diamond-structure
silicon at `a = 5.43 Å` gives quasi-L `9658.0` m/s along `[100]` with
`−68.649 GPa` in shear. This is not a defect of the Christoffel route: the
Independent 6×6 Born eigenproblem of `elastic::moduli::derived_moduli` on the
same NaCl cell returns `−66.317 −66.317 −11.542 −11.542 −11.542 +308.235`
GPa — five negative eigenvalues, and the `−66.3 GPa` this ledger already
records for that cell as "the known BZ-sampling error of that two-atom cell".
The Christoffel per-direction instabilities are the direction-resolved shadow
of the same non-positive-definite `C`. The `--elastic` stress path is Γ-only
by construction (`--kpoints` does not reach it), so the fix is a supercell,
not a flag.

**And it is not the pre-stress either — tested, not assumed.** The `a = 5.6 Å`
cell carries `+25.480 GPa`, which is `2.56e-1` of `max |C|`, so the omitted
Birch terms are large enough to be the suspect. A pressure scan (`5.8 → 6.4 Å`
gives `16.658 → 10.919 → 6.757 → 4.276 GPa`) and a second Christoffel run at
`a = 6.4 Å` cut the base-stress fraction sixfold to `9.82e-2` and the crystal
is still unstable: the independent Born eigenvalues there are
`−71.137 −71.137 +11.294 +11.294 +11.294 +72.152` GPa, and the quasi-L branch
along `[100]` is now the unstable one (`−23.437 GPa`) with quasi-T
`3011.8` m/s. Relaxing the cell therefore does not rescue the Γ-only tensor,
which is the diagnosis a Debye temperature on a real crystal is waiting on.
The same run exercised the degeneracy measure in earnest: the `[100]` and
`[111]` multiplets came out degenerate to `2.31e-15` and `9.79e-16` relative
and were reported as eigensolver artefacts rather than printed as a physical
split.

#### The analytic third-order elastic constants, and what the cross gate turned out to be limited by

`Slot::Strain(voigt)` in the mixed `2n+1` engine
(`response::cubic_force::analytic_third_derivatives_along`) makes `C⁽³⁾`
analytic: three strain legs — the six strain response strain CPHF solves the production
`--elastic` route already runs, lifted out of
`strain_response::strain_density_response_for_state` into
`strain_legs_on_propagator` so there is still one implementation — plus one
order-3 six-variable density-Jet pass of the frozen functional per evaluated
triple. `--toec-route analytic` / `route="analytic"` selects it on all three
surfaces; the stress-difference stencil stays as the cross gate (design §15(a)).
Provenance is `Analytic`, not `FiniteDifference`: the strain carriers of
`response::strain_response` carry no FD row in any sector, which the Cartesian
`F_R` (the periodic AES F_R ledger item) cannot say.

Measured on the ideal rock-salt NaCl Γ cell — the stress-difference route's own
gate fixture (`tests/analytic_toec.rs`):

- **Permutation symmetry, on independent assemblies.** `C_123` from its six
  slot orders: `+8.521482e-2 Eh/bohr³`, spread `2.8e-17` (`3.3e-16` relative).
  `C_112` / `C_211`: `−5.4075915e-2 Eh/bohr³`, spread `2.9e-14` (`5.3e-13`
  relative). Nothing is scattered from a canonical ordering, so these are
  eight separate contractions agreeing at machine precision.
- **The cross gate, per component, under Richardson arbitration.** `C_112`
  (the mixed `(ε₁, ε₂)` corner stencil) arbitrates at ratio **3.750** and the
  analytic value sits `7.2e-5 Eh/bohr³` (`1.3e-3` relative) from the
  Richardson-extrapolated stencil. `C_211` (the pure `ε₁` second difference)
  ratios at **4.75** and is rejected: no residual is read from it.
- **The finding.** The rejection is a property of the reference. The
  stress-difference route's two independently-stencilled orderings of the same
  constant differ by `1.39e-3` at `h = 4e-3` and `1.26e-3` at `h/2` — an
  `h`-INDEPENDENT bias (its own documented noise floor is `1e-8/h²`, i.e.
  `6.3e-4` and `2.5e-3` there), while the analytic pair agrees to `5.3e-13`
  relative. The analytic route is more accurate than the finite-difference
  route it is gated against, and on this pair the gate can only bound the
  reference. An earlier revision of the gate hid this by dividing the worst
  error at `h` over one component by the worst at `h/2` over another, which
  produced a single in-window ratio of 3.750 belonging to neither sequence;
  arbitration is now per component.
- **Cost** is recorded in design §12 (the heavy-gate backlog): the full 216-ordered-triple tensor was
  Not run and is not claimed.

The analytic fourth order is a typed refusal, analytic fourth-order elastic constants
(`response::quartic_force::strain_slot_refusal`), raised by the `2n+2` engine
itself before any SCF: that assembly needs `F^{(ε_I ε_J)}_frozen`,
`S^{(ε_I ε_J)}` and `F^{(ε_I)}_P[X]` as AO matrices plus the second-order
strain CPHF, and `response::kernel_jet::FrozenKernelJet::fock_p_directions`
builds those three for cartesian directions only.

#### Named backlog for the audit change

Four items were left as typed refusals by the contributors that landed,
each with its blocker verified rather than assumed. It was asked for all four
to be resolved in the same change as the audit and compliance contributors. They are
listed here so the assignment survives the checkpoint.

1. **The laboratory-frame commensurate spiral.** Two verified blockers,
   and the second is the interesting one: `integrals::cycle_build.rs:706-709`
   refuses an open-shell k-point SCF outright, and a lab-frame spiral is a
   Constrained state — `run_noncollinear_scf` carries no moment-direction
   constraint, so it would relax the spiral away and the number returned would
   not be the frozen-magnon `E(q_s)` it claims to be. Lifting only the first
   blocker produces a plausible wrong answer, which is why it was refused.
2. **The rotating frame at arbitrary `q_s`.** Blocked on design §12 (the primitive-cell Fock)
   (the primitive-cell Fock), re-verified with file:line evidence now carried
   in `spiral_energy`'s refusal: `integrals::kscf.rs:408` takes
   `(phase * density_k).re` and `:426` calls `density_super.symmetrize()`, so
   the k-SCF assembles a real `P(T)` on the BvK supercell while the rotating
   frame needs a complex `P^{στ}(T)` per primitive cell.
3. **`LondonPhaseModel::FullOperator` nuclear gradients.**
   The molecular energy uses the two site origins of generated H0 anisotropy
   and both transpose parities of the AES integrals. A finite-field
   nuclear gradient for this phase model needs derivatives of both moment
   channels with respect to the moving centres and their gauge origins.
4. **Conceptual DFT, the spin channel (items 57-spin, 65, 66, 67). CLEARED
.** `conceptual::spin` (theory §18) ships `μ_S = ∂A/∂M`,
   `η_SS = ∂²A/∂M²`, `η_NS = ∂²A/∂N∂M` and the two spin Fukui objects on
   all three of the charge module's routes, with the §11c three-surface
   wiring (`spin_conceptual_dft` / `get_spin_conceptual_dft`, registry row
   `spin-conceptual-dft`). The kernel is the coupled UHF one metallic DFPT and §9.1
   already use; the constraint is the 2×2 one metallic DFPT's `UnrestrictedSmearedState`
   layout dictates (two particle numbers, two multipliers). Measured: the four
   sum rules 2.4e-16, the Maxwell relation (item 67 built twice, from two
   separate solves) 2.7e-15, `G`'s symmetry 4.4e-16 asserted not imposed, and
   a Richardson-arbitrated FD in μ at ratios 4.000/4.000/4.000. **The falsifier**
   (kernel off) collapses `η_SS` onto `η_NN` exactly — 4.5e-1 against 0.0e0 —
   while every structural identity survives both variants.
   **Two negative results, recorded rather than worked around**: (a) a
   Richardson ladder in `N` or `M` is not CONSTRUCTIBLE (no fractional-electron
   SCF; the FD is in the conjugate μ instead, and the integer-lattice route
   stays as the §15(a) cross gate); (b) the occ–virt orbital relaxation is not
   in the occupation-channel Hessian — named on the result type and bracketed
   by the two routes that do and do not carry it.

#### Periodic magnetism + spin wave (design §8.4–§8.6, §9.1–§9.3)

**1. design §8.6 go/no-go §8.6 step 1 — Passed.** `src/magnetic/synthetic_tb.rs`,
`tests/pbc_magnetism_verification.rs` (13 gates). It touches no g-xTB physics and no
production path, which is the point: a real-orbital g-xTB state has `M ≡ 0` by
time reversal, so the modern-theory evaluator would pass every g-xTB fixture
with its body deleted.

*What is computed.* One `PeierlsLattice` description feeds every route (a gate
whose two sides read two hand-written copies of "the same" model measures the
copies): (a) the design §8.4 evaluator
`M = (1/2c) Im Σ_n ∫[dk] ⟨∂̃_k u_n| × (H_k + ε_n − 2μ)|∂̃_k u_n⟩` on a synthetic
`(H(T), S(T), X(T), occ, μ)`, written in the gauge-covariant form
`Tr[D̃^{αᴴ}(H − 2μS)D̃^β] + Tr[D̃^{αᴴ}SD̃^β H_occ]`; (b) the lattice
(Fukui–Hatsugai–Suzuki) Chern number, independent of (a); (c) the reference —
the exact `E(φ = p/q)` on the **q × 1** magnetic supercell in the Landau gauge
with a TWO-level Richardson ladder; (d) the K-SPACE side — the covariant
star-product resolvent: the exact star product of theory (16.3) (its phase
expanded binomially, `exp[ib(←𝒟_x→𝒟_y − ←𝒟_y→𝒟_x)]`, `b = B/2c`, with the
intracell connection `(τ_μ − τ_ν)` inside `𝒟`), `G_⋆ ⋆ (z − H) = 1` solved to
second order in closed form (`G₁ = i(Gh_xGh_yG − Gh_yGh_xG)`, `G₂` with the
`𝒟G₁` Leibniz terms and the `𝒟𝒟G · h_αβ` terms), and
`Ω(B) = (1/2πi)∮(z − μ) Tr G_⋆` on the line `Re z = μ` in the gap, mapped and
Gauss–Legendre integrated.

*Measured — the §8.6 step-1 gate.* Reference: `D_q = [−1.1631797e-1,
−1.1800087e-1, −1.1842493e-1, −1.1853114e-1]` at `q ∈ {16, 32, 64, 128}`,
first-level ratios **3.9685 / 3.9927** ([3.5, 4.5]), second-level ratio
**17.199** ([12.25, 20.25]), `χ_φ = 1.185665656179e-1 ± 1.73e-8` =
**1.46e-7 relative** (design §8.6 asks 1e-6; the three-point ladder of (16.24)
gives only ±1.41e-4 = 1.2e-3, and the two-level value sits 2.76e-7 inside that
bar), indirect gap 1.2 at every `q`, k-mesh doubling 2.3e-10. K-space vs
reference: **2.336e-9** relative at sublattice offset 0.5 and **6.283e-9** at
offset 0 (`χ_φ = 1.7376756507e-1` there — a second parameter point, so a formula
agreeing at one geometry cannot pass); `μ`-independence across the gap 9.1e-15;
contour-node doubling 9.2e-14; k-mesh doubling 2.0e-13; `Ω₁`, `N₁`, `N₂`, `|Im|`
all ≤ 5e-18 on this time-reversal-symmetric `C = 0` fixture. Falsifier: the
covariant derivative without its intracell connection misses by **4.656e-1**
and reproduces the offset-0 model bit for bit (what the dropped term secretly
computes).

*Measured — the first-order star term as an independent `M` route.*
`M_z = −Ω₁/(2cA)` against the modern-theory evaluator: **1.619e-14** relative
(Haldane `C = +1`, `M_z = −5.064051516956e-5`) and **8.071e-14** (`C = 0`);
Streda `N₁ = C·A/π`: 8.269933431170e-1 vs 8.269933431327e-1 and 1.0e-15 vs 0.
The evaluator's own gates: Chern identity `∂M/∂μ · 2πc = C` **1.120e-15** /
**6.008e-16**; `M = 0` for a real `H(T)` **1.095e-20** against a resolvable
`−4.717e-5`; non-abelian `U(2)` gauge invariance **4.066e-20** on
`M_z = −9.629e-5`; the isolated flux triangle against the closed form
`m = (1/c) Im Tr[P X^x H X^y]` **exactly 0.000e0**, `μ` spread 0.000e0;
`E(+φ) = E(−φ)` **2.220e-16**.

*Three traps measured rather than commented.* (i) The Haldane model at
`φ_H = π/2` with `μ = 0` has `M ≡ 0` for `C = 1` — `ε_a + ε_i ≡ 0` kills the
whole `A + C` half of the integrand and the particle-hole-symmetric `μ` kills
the rest — so every fixture here uses `φ_H = 1.2`; the blind spot has its own
gate. (ii) The checkerboard is an insulator only INDIRECTLY: `2s > Δ` makes it
a metal with a perfectly healthy direct gap, so `harper_energy` measures
`min_k ε_{unocc} − max_k ε_{occ}` and refuses otherwise. (iii) A half-integer
`y` offset on a bond that also crosses a cell boundary makes the `q`-column
Landau gauge non-periodic at odd `p` (an `e^{iπp}` defect); the supercell
builder refuses by name on the Hermiticity residual.

*What 8.1 certifies, and the blocker at 8.2.* The covariant machinery at `K = 0`,
`S = 1`, point orbitals — (16.3)–(16.6) and `𝒟` on the k stack — in the
resolvent form of the §16.2 star-product Lagrangian, not a line-by-line
transcription of (16.17)–(16.18) (whose general terms stay open 16.5(g)/(h)).
§8.6 step 2 needs `K_x[δP(k)]` on a complex real-space density, which the current
k-SCF cannot host (open 16.5(i), design §12 (the primitive-cell Fock)), and a non-orthogonal basis needs
the metric star terms: `star_product_magnetizability` refuses such a model at
the periodic susceptibility, and `periodic_susceptibility`'s refusal now names 8.1 passed / 8.2
blocked on the primitive-cell Fock.

*Prerequisites confirmed landed*: the d/dk Sternheimer state
(`dfpt::dk_sternheimer`), CONV-POS and its identity gate
`∂_kS = i(X† − X)` (`dfpt::field`; re-asserted here at ≤1e-14 on the synthetic
input), the Berry reference (`dfpt::berry`).
*Theory questions*: the projected position `r̂ = S⁻¹X` (16.5(a)) stays open —
§8.6 step 1 is exactly the rung on which it does not enter. The model velocity
(16.5(b)) is now settled for point orbitals by measurement: the covariant
`𝒟_βH = i∂_kH + [τ_β, H]` of (16.16), i.e. `∂_kH − i(X†H − HX)`, is what the
star product and the `M` evaluator both use and they agree to 1.6e-14; the design notes
§8.6's written `v = ∂_kH + i(X†H − HX)` has the opposite commutator sign
(recorded in the design notes, not silently corrected). `T^mag` under periodicity: not
reached (identically zero for point orbitals).
*Production entry points RE-CONFIRMED as typed refusals*, gated in the same
file: `--magnetizability` on a cell → `the periodic magnetism stages (design §8.4 … §8.6 …)`,
`direct_nmr_shieldings` → `the direct periodic NMR route`, `periodic_susceptibility` →
`The periodic susceptibility (design §8.6 …; §8.6 step 1 passed, 8.2 blocked on design §12 (the primitive-cell Fock))`,
and `orbital_magnetization(ModernTheory, Exact)` → `PBC orbital magnetization
(design §8.4)`. The projected modern-theory route evaluates the insulating
zero-field g-xTB reference on the full SCF grid, with the unfolded Gaussian
AO metric, position and local angular momentum. Its Fock momentum
derivative is that of the fixed-geometry SCF-grid interpolation. The
projected fixed-metric derivative treats occupied and empty manifolds as
blocks so internal degeneracies do not enter the denominators. Projected
orbital converse shielding uses the explicit nuclear PSO and the induced
exchange from the same SCF grid, with each momentum derivative differentiated
analytically. The local kinetic contribution includes the nuclear DSO term.
The self-circulation factor `H − ε` acts in the finite AO space. The Berry
factor `2(ε − μ)` uses the full Gaussian metric, including the complement
of the finite AO basis. This complement can be computed from the
antisymmetric Cartesian derivative of the Gaussian position connection
and its contraction with the inverse AO overlap.
The `G = 0` nuclear field component is omitted. The model has valence
orbital terms and requires an integer-filled insulating bulk reference.
[Ceresoli et al.](https://doi.org/10.1103/PhysRevB.74.024408),
[Thonhauser et al.](https://doi.org/10.1063/1.3216028).

**2. design §9.3 (the commensurate lab-frame spin spiral) — the commensurate LAB-FRAME spiral. Landed, with the one
remaining seam named and refused.** `spin::noncollinear::lab_frame_spiral_energy`,
`tests/spin_spiral_lab_frame.rs` (5 gates).

*The recorded blocker "the k-point SCF refuses open shells, so no spin-polarized
periodic reference exists to tilt" was wrong as written* (backlog item 1 above,
and three doc comments): that guard sits inside the open-shell branch of
`integrals/cycle_build.rs` and is conditioned on `options.kpoint_grid.is_some()`.
The Γ / BvK-supercell route (`kpoint_grid = None`) converges an open-shell
periodic molecule through the ordinary unrestricted driver —
`tests/pbc_forces_stress.rs` has been exercising a doublet OH cell all along —
and `run_noncollinear_scf` carries no periodicity guard. So the commensurate lab-frame spin spiral needed no new
integral machinery: the spinor SCF runs on the folded Γ overlap with the
laboratory-frame metric `S ⊗ 1₂`, which is the correct metric for a lab-frame
texture. The stale `cycle_build.rs:706-709` / `kscf.rs:408,426` line citations
are removed.

*Measured* (a 4-cell hydrogen chain at 4.8 bohr, one H per cell): `q_s = 0`,
`θ = 0` converges in 2 cycles on production's collinear branch with
`max |P^{αβ}| = 0.0` exactly and `max |m_A| = 1.000`;
`E(q_s + G) − E(q_s) = 0.000e0` Eh/cell (gate 1e-10) at `q_s = b₁/2`, and
`E(+q_s) = E(−q_s)` to **0.000e0**; a global `SU(2)` rotation about a tilted
axis moves the energy by **1.110e-16** Eh/cell (gate 1e-10) at
`max |m_A| = 0.949`, `max |P^{αβ}| = 0.474`, i.e. on a genuinely non-collinear
state; an incommensurate `q_s` is refused by name (the rotating-frame spin spiral, design §12 (the primitive-cell Fock)).

*The second recorded blocker is real, and is now a measurement rather than a
hypothesis.* `run_noncollinear_scf` imposes no moment-direction constraint. A
commensurate spiral is stationary inside its symmetry sector
`{T | R_z(q_s·T)}` and generally a saddle outside it, so an unconstrained SCF
started on it flows downhill on round-off. Measured on the same fixture: the
`q_s = 0` and `q_s = b₁/2` sectors are stable (generalized-translation residual
**7.2e-16** and **1.138e-15**), while `q_s = b₁/4` relaxes all the way into the
`b₁/2` antiferromagnet (residual **9.488e-1**, `max |P^{αβ}|` collapsing
0.49 → 9.2e-3, and the energy equal to the `b₁/2` value to 1.1e-16) after 2131
cycles. `SpiralEnergy::spiral_residual` reports it, a `WARNING [spiral]` line
carries it, and `SpiralEnergy::require_spiral_preserved` refuses by name
(noncollinear g-xTB, design §9.3 (the commensurate lab-frame spin spiral)) naming what is missing: a symmetry-PROJECTED
spinor SCF averaging the density over the generalized translations once per
cycle. Reading the relaxed number as `E(b₁/4)` would be exactly the "plausible
and wrong" outcome design §9.3 is shaped against.

**3. The rotating-frame spin spiral — unchanged, refused, naming design §12 (the primitive-cell Fock).** `spiral_energy` is now
the ROTATING-FRAME entry point only (its `RotatingFrameOverlap` argument is the
tell); it refuses at every `q_s` including `0`, names the primitive-cell Fock and the two k-SCF
lines that produce a real symmetric `P(T)`, and points at
`lab_frame_spiral_energy` for the lab frame.

**4. design §9.1 `χ_spin(A, A′)` and §9.2 `J^FC` — Verified, not re-implemented.**
Both landed before this change and both are complete on all three surfaces
(registry rows `spin-susceptibility`, `fermi-contact-couplings`). Re-run here:
60 `spin::` lib tests, 6 `magnetic::j_coupling`, 2 `formula::coulomb`, 8
`tests/spin_susceptibility.rs` (the finite-field UHF Richardson ratio **3.997**
in the [3.5, 4.5] window), 9 `tests/coulomb_integrals.rs`, 5
`tests/hyperfine.rs`, 10 `tests/magnetic_spin_scaffolding.rs` — all green. The
four design §9.1 gates (a)–(d) are present, including
`the_closed_shell_triplet_route_matches_uhf_from_rhf` (gate (d)); the uniform
Zeeman susceptibility keeps its collinear spin response refusal; SD / PSO / DSO keep theirs; the
H₂/HD `[experimental]` order of magnitude is reported against the literature
`¹J(HH) ≈ 280 Hz` / `¹J(HD) ≈ 43 Hz` with the ratio printed and not asserted.

**5. Registry.** Two new `NotWired` rows with concrete reasons
(`lab-frame-spin-spiral`, `pbc-magnetism-verification`); the census moves 3 → 5 and
the pinned id list moves with it. Both are library-only by design, not by
omission: §8.6 step 1 takes a synthetic input no surface caller could construct,
and the spiral's surface observable (the frozen magnon at arbitrary `q_s`)
needs the symmetry-projected SCF that item 2 refuses.
| — | **SD finite-field oracle + SD/PSO operator gates** — `spin::coupling` SD FD oracle on H2 UHF (Richardson) + SD Laplace/symmetry/rotation gates + PSO antisymmetry gate in `formula::coulomb`. | lib `spin::coupling` 18/18, `formula::coulomb` SD/PSO gates green. |
| — | **PBC NMR as typed deferral converse-NMR deferral on all surfaces** — `shielding::periodic_nmr_deferral` (NotImplemented converse NMR under PBC) at the entry + CLI fronting before SCF + `converse-nmr-shielding` NotWired row (census 5 → 6) + cli_matrix needle; molecular `--nmr-shielding` E2E on water (H +34.7 ppm, H-pair mirror symmetry). | shielding lib 12/12 incl. new periodic-deferral test; features 12/12; E2E exit 0. |
| — | **The excited-state Hessian RPA-singlet Hessian** — paired `(A−B)(A+B)` XY amplitude response (`canonical_rotation_rate`, transported gauge), assembly extension, theory §20.6.1; `--td-hessian` on CLI/Python/ASE + `td-hessian` registry row + matrix flag/needles + `hessian_state` kwarg; `genuine_cm` renamed `projected_cm`. | Reported: spike X^b 3.8e-8/Y^b 2.2e-8, gate-5 9.97e-8 ≤ 1e-6, asymmetry 9.3e-13, `response::` 222 passed. Main-session verification pending (blocked: another session's `response/generalized.rs` WIP breaks lib-test compilation; integration suites used instead). |
| — | **TDA-singlet higher roots via MINRES** — `amplitude_geometry_response_minres` (explicit Lanczos + small-dense Givens QR, split Jacobi preconditioner, true-residual reporting) + assembly wiring + `td1_scope` lift for TDA-singlet higher roots + root-following FD gates; theory §20.8. Lesson recorded: projecting lower roots out is wrong physics (`X_jᵀX^b` is perturbation theory, not gauge) — project only the root itself. | Gate 0 MINRES vs CG 2.3e-15 (7 steps); gate 2-H1 root-1 dD_s/dR Richardson-clean; gate 5-H1 root-1 d²ω worst 8.96e-8, all ratios 4.000. RPA higher roots still refused (paired MINRES twin pending). |
| — | **Triplet coupling-frozen leg via (P/2,P/2) spin embedding** — replaces the always-firing `the excited-state Hessian RPA triplet` refusal in the frozen pair legs (the W table is built for every reference, so the old code refused on all inputs incl. TDA triplet): spin-embedded `FrozenContext` + `(+D,−D)` spin-density Jets, `2·[t_a t_b u²]` bookkeeping identical to singlet. | TDA-triplet gate-5T + new RPA-triplet gate-5RT written; execution pending (blocked: same `generalized.rs` compilation break; background run killed by /tmp cleanup). |
| — | **Stability follow-into-the-basin mechanism** — initial_density / initial_spin_density / force_unrestricted SCF options (all default-off/bit-identical) + stability::stabilize (rotate along unstable eigenvector, re-converge, energy drop enforced, both signs tried) + --stab / --stab-follow + stability Python/ASE + stability registry row + matrix flags. UHF per-spin rotation; complex descent refused by name; Gamma/BvK cells supported structurally. Measured: stretched H2@4bohr 1 descent E −0.95940027 → −1.00389083 Eh (ExternalSpin → stable UHF); water/CH3 zero descents; Gamma water-in-box analyses. Contributors unusable this round (rate-limit → insufficient-balance → empty/cancelled returns); all implementation in the maintainers. | lib stabilize 3/3 + periodic-cell 1/1 green; stability integration 12/12 (no regressions); --features python check green. |
| — | **CLI display: S² + Gaussian-style multipoles** — `<S**2>` on every unrestricted run (independent-particle Wick contraction with number-variance term; thermal convention labeled); quadrupole/octupole/hexadecapole on one line each beside `dipole_au` (diagonal-first Gaussian order, Frobenius norms, header above `dipole_au`), higher ranks via `--multipole-rank` (engine already computes to rank 8 through `molecular_multipole`/API). | H₂O⁺ doublet S² = 0.7628; H atom 0.7500000000 (cli_commands); water quadrupole sane; multipole section asserts updated. |
| — | **Solvated high-order connections + CLI/docs hygiene** — `quadratic_jet` solvent predicate unifying kernel_jet/strain_frozen/third/fourth gates; CPCM-X cubic/quartic `_along` via `cpcmx_post::mixed_nuclear_derivatives`; anharmonic along-route (subspace triples) + open-shell CPCM-X routing; ASE `cpcmx_helpers`; python solvent/cpcmx kwargs + `.pyi` sync; FC `from_state` operators in both FD oracles; `--multipole-rank` + `<S²>`/multipole reports; grouped `--help` usage (all flags kept); `td-triplet` singular/plural both parse; `docs/interfaces.md` move (registry table + per-API I/O types) with features test repointed. CPCM-X hinge finding: coarse FD step straddles restoring-correction kinks → per-solvent step (2e-4 ALPB/CPCM, 5e-5 CPCM-X). | spin::coupling 18/18, j_coupling 6/6, features 12/12, cli_matrix help-agreement + cli_commands green, stability integration 12/12. CPCM-X re-run at h=5e-5 pending (27 min/run, background). |
| — | **the angular spin-orbit operator part 2 — `ζ` as a required input, and the Slater model rejected by measurement**. `spin::spin_orbit` rebuilt around `ZetaModel` / `ZetaSource` / `SpinOrbitParameters`: no default `ζ` anywhere, a caller-supplied table whose provenance string travels with the values and is printed beside every derived number (the CPCM-X obligation), an opt-in `UnscreenedHydrogenic` model that must be named and that prints "magnitudes are badly too large / only the ordering is meaningful", and a PER-ELEMENT refusal naming the element where a table has no entry — never a silent zero, which would report "no spin-orbit coupling on this element" as a result. `spin::slater` keeps a correct implementation of Slater's rules (useful wherever a valence-region `Z_eff` is the right object) but its `ζ` route is renamed `rejected_slater_zeta` and documented as rejected. The DMI refusal is rewritten: the symmetry obstruction is gone (SOC breaks the global spin rotation, so the antisymmetric exchange is admitted), what is missing is the driver, and the route is named — `D = [E(q) − E(−q)]/2` through `projected_lab_frame_spiral_energy` | **The measurement that decided it**: screened-hydrogenic `ζ` with Slater `Z_eff` gives **F 22.073 meV against Cl 12.385 meV — Decreasing** (Br 12.589, flat thereafter) down a group where the real trend rises steeply. Physical cause: Slater's `Z_eff` is a VALENCE-region screening while `ζ ∝ ⟨1/r³⟩` is CORE-dominated, so `Z_eff` grows slowly (**5.20, 6.10, 7.60** for F, Cl, Br — hand-checked against the rule's own arithmetic) while `n³` grows fast (**8, 27, 64**). This is why published effective-charge SOC parameters are a separately fitted table rather than a screening rule. The failure is kept as an asserted falsifier (`the_slater_zeta_model_stays_rejected_and_this_test_says_why`) which breaks if anyone reintroduces it as a default. Also fixed: a real bug the gate caught — `(ns, np)` is one Slater group spread over two shells, and "each other electron" was being subtracted once per shell, costing 0.35 (C 2p gave 3.6 against the rule's `6 − 3(0.35) − 2(0.85) = 3.25`). **Not yet verified**: the build host failed (host over-committed) before the post-fix run; the pre-fix measurements above stand and the hand-recomputation shows the fix does not change the qualitative finding |
| — | **the angular spin-orbit operator part 1 — the angular half of spin-orbit coupling, gated without any `ζ`**. `spin::angular`: `AngularMomentum` (`L⃗` per shell, built in the complex `\|l,m⟩` basis and transformed to the crate's real harmonics rather than written down there), `SpinOrbitShell` (`L⃗·S⃗` on the spinor space), `J⃗ = L⃗ + S⃗`, `lande_eigenvalue`, and `wigner`. Split from the `ζ` table on purpose: a later change of `ζ` scales every number below without invalidating any of them, and a reader can see which half is physics and which half is a borrowed constant. New public accessors `GeneratedSccPotential::{ao_angular_momenta, ao_shell_indices, overlap_matrix}` so the convention gate can be made from outside the crate. The earlier blanket SOC refusal is rewritten: the angular half is built, what remains is the `ζ` table with its provenance, and the refusal says so instead of standing as a stale claim | `tests/spin_orbit_angular.rs` 6/6. Lande eigenvalues and degeneracies exact for p/d/f, with the level-spacing ratios — the part no `ζ` can move — at **−0.500000000000000 / −0.666666666666666 / −0.749999999999999** against the rule's −1/2, −2/3, −3/4, and the weighted traces at 1.1e-16 to 1.1e-15. `[L·S, J²] = [L·S, J_z] = 0` to **2.2e-16 / 8.9e-16 / 3.6e-15**. `su(2)` algebra to 1.3e-15 and `L² = l(l+1)` to 3.6e-15 for l = 0..3, Hermiticity exactly 0. **The convention gate failed when first run, at 5.595e-1**, which is what it exists for: every other gate here is invariant under a basis change inside a shell and passed regardless — the same blind spot a winding gate has for a reflection. Localizing it per `(l, l')` block showed `(2,2)` passing at 1.185e-15 **vacuously** (one d centre ⇒ that block is the on-site overlap, proportional to the identity, invariant under any unitary), so the fixture gained a second sulfur. A `p`-ordering probe then read the crate's real harmonics straight off the production overlap — `(p_y, p_z, p_x)` with positive Cartesian signs, exactly `m = −1, 0, +1`, leakage **0.000e0** — confirming `L` itself. Running both rotation senses side by side settled the rest: `D = exp(+iθ n̂·L⃗)` agrees with the production integrals at **1.110e-15** across every block while the inverted sense is wrong by **4.007e-1**, and the wrong sense is kept as an asserted falsifier. The analytic derivation predicts the other sign and that disagreement is recorded as an open question in `wigner`'s docs rather than papered over; it does not touch `L⃗`, which is what `L⃗·S⃗` contracts and which the algebra gate and the `p` probe pin independently |
| — | **design §9.3 the symmetry-projected spinor SCF, and the angular spin-orbit operator / the Dzyaloshinskii-Moriya interaction refused by name**. `spin::noncollinear::SpiralSector` (the generalized-translation group `Ĝ_T = Π_T ⊗ U(q_s·T)` of a commensurate spiral, its Reynolds-average projector and its density residual), `run_noncollinear_scf_projected`, `projected_lab_frame_spiral_energy`. The registry row for `lab-frame-spin-spiral` named this as its blocker ("the missing piece is a SYMMETRY-PROJECTED spinor SCF") and that blocker is now removed; the row is rewritten to say so, with what remains being surface wiring rather than physics. Also `spin::spin_orbit`: typed `NotImplemented` refusals for SOC and DMI | `tests/spin_spiral_lab_frame.rs` 11/11. **The blocker, both sides measured in one run** at `q_s = b₁/4`, `θ = π/2`: unconstrained spiral residual **9.488e-1** (99.96% of the moment — it left the sector entirely) with `max\|P^ab\| = 9.213e-3` (collapsed nearly onto the collinear manifold) in 2131 cycles; projected **3.916e-16** (4.031e-16 relative) with `max\|P^ab\| = 4.898e-1` in **37 cycles**, and `require_spiral_preserved` now passes. The unconstrained energy is lower (−5.0079e-1 vs −4.9701e-1 Eh/cell), which is what escaping a saddle looks like and is why the lower number was never `E(q_s)`. **The direction gate**, built because every other gate here is invariant under a global spin rotation and so blind to a frame error: with a non-identity global rotation the requested axis is `n = [0.866025404, 0, 0.5]`, and the converged moments are perpendicular to it to **7.772e-16** and advance by the requested pitch `q_s·T` about it to **8.882e-16 rad**, at `max\|m₀ × m_A\| = 1.000000` (maximally non-collinear, so the gate is not testing a collinear object through a non-collinear entry point). Projector identities: group order 4, idempotence **0.000e0**, sector residual 5.551e-16 → **0.000e0**; the trivial `[1,1,1]` group is the identity map in **0 differing f64 words**, which is what licenses one shared SCF code path. **The angular spin-orbit operator / the Dzyaloshinskii-Moriya interaction refused**: `data/parameters` holds 153 distinct keys and none is a spin-orbit constant (`magnetic::periodic` records the same fact from the other side), so no `ξ_{A,l}` exists; borrowing an all-electron atomic `ξ` would import a constant from a different Hamiltonian and basis into a fitted minimal one, and fitting one here would extend the method rather than reimplement it. The DMI refusal leads with the symmetry argument — without SOC the only invariant spin bilinear is `S_i·S_j`, so `D⃗_{ij} = 0` identically and a DMI routine would return a column of zeros under a physical name — and points at the isotropic exchange, which is built |
| — | **Hybrid Wannier charge centres and their flow**. `dfpt::wannier` (`wannier_charge_centres`, `WannierChargeCentres`), `dfpt::report::wannier_flow_report`, `--wannier-flow` + 6 modifiers, `gxtb_rs.wannier_flow`, `GxTB.get_wannier_flow`, registry row `wannier-flow`. Built on the same `hall::OccupiedManifold` the plaquette Chern number uses, so the crystal, the §8.8 magnetic supercell and any synthetic model reach it with no new bridge and both routes read the same link overlaps; **the plaquette algebra is not touched**. The finite-mesh Wilson loop is replaced by its polar factor and the discarded `\|WᴴW − I\|` is reported; the eigenphases are taken through two commuting Hermitian solves (`U + Uᴴ`, then `i(Uᴴ − U)` restricted to each degenerate block) because the crate carries no general non-Hermitian eigensolver and `±θ` pairing is generic under time reversal | `tests/pbc_wannier_flow.rs` 7/7. **CROSS-ROUTE**: at `φ_plaquette = 1/3` the WCC winding and the Fukui–Hatsugai–Suzuki plaquette sum agree on the whole staircase — **C = −1, −2, 0, +2, +1** at fillings 1..5 of 6 — from two genuinely different algorithms. **Gauge invariance 1.110e-16** under a `k`-dependent unitary mixing of the occupied bands, injected through a wrapper manifold. Eigenphase sum vs determinant phase **≤ 4.441e-16**. Non-vacuity both ways: the winding fixture traverses **0.997** of a lattice vector, the trivial one has unrounded winding **exactly 0**. **Bond midpoint** on a real H₂ crystal: the σ-bonding centre sits **4.857e-17** of a lattice vector from the bond midpoint (drift across the flow 3.469e-17) — the only gate here that tests the position rather than a winding. Mesh-independent over 12×24 / 20×36 / 32×60. Unitarity defect measured 3.6e-2 to 1.0e-1. 5 typed refusals. CLI smoke end to end. **Two signs, both derived and each caught by a gate**: (a) the centre is `−arg det W/2π` because the link product is `e^{−iγ}` — which looks opposite to `berry.rs`'s polarization only because a polarization carries the electron's charge (`P^el = (−e/V)Σf x̄`), and the bond-midpoint gate measured the σ centre at `−x_bond` before it was corrected; (b) the Chern number is then the plain forward winding, which lattice Stokes makes an identity (the plaquette sum telescopes to a backward difference of the argument = a forward difference of the centres). The pre-fix cross-route measurement was `+1` vs `−1` at every one of five fillings |
| — | **Electronic Boltzmann transport in the constant relaxation time approximation**. `dfpt::boltzmann` (`boltzmann_transport`, `TransportChannel`, `TransportRequest`, `BoltzmannTransport`), `dfpt::report::transport_report`, `--transport` + 5 modifiers, `gxtb_rs.boltzmann_transport`, `GxTB.get_boltzmann_transport`, registry row `boltzmann-transport`. Not the phonon solver design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope — this is the closed-form electronic integral over band-derived quantities's analytic band velocities. `σ` and `κ_e` are divided by `τ` (CRTA makes `τ` an input; returning a `σ` would mean inventing a scattering time), while `S` and `L` are `τ`-free. `σ` is PSEUDO-inverted on its conducting subspace so a vacuum direction gets no thermopower rather than a floored division | `tests/pbc_boltzmann_transport.rs` 6/6. **Wiedemann–Franz** over 4000/2000/1000/500 K: `L` 3.260866 → 3.282585 → 3.288046 → **3.288989** vs `π²/3 = 3.289868` (**2.67e-4** relative), the approach asserted at every rung and the Fermi-window mesh occupancy (116 → 14 points) asserted so the ladder cannot descend into sampling noise. **Mott** `S → −(π²/3)kT d ln σ/dμ` with a RICHARDSON-arbitrated `μ` derivative: ratios 1.003110 → 1.000878 → **1.000225** at step ratios **3.9995 / 3.9999 / 3.9960**. **Activation** on a gapped chain **0.208908** Eh vs the measured `min(E_c−μ, μ−E_v) = 0.192630` Eh, not the full gap 0.393891. **Cubic isotropy 3.377e-14** on 5.528e-3. Null directions exactly zero; carrier residual ≤1.1e-16; Onsager defect **exactly 0.000e0**; range defect 0.000e0; 4 typed refusals. CLI smoke end to end: the ladder printed and written, doping moving `μ` into the conduction band (σ ×7, `L` 14.13 → 1.66), and all three refusals reached. **A defect this wave found and fixed**: the transport distribution first used the band-diagonal `Σ_n v_α v_β`, which is BASIS-DEPENDENT inside a degenerate multiplet; the cubic gate measured a **5.008e-5** anisotropy (0.9%) on an `O_h` crystal where the point group forbids any. Replaced by `tr_D(V_α V_β)` over band multiplets, sharing `effective_mass::band_velocity_matrices` rather than mirroring it, with `degenerate_fraction` (**5.784e-3** on the octahedron, 0 on a chain) reporting whether a fixture exercises it at all |
| — | **design §18.2 (band-derived quantities) — the effective mass tensor, including the degenerate multiplet**. `dfpt::effective_mass` (`effective_mass_at`, `BandMultiplet`, `EffectiveMassReport`), `dfpt::report::effective_mass_report`, `--effective-mass` + 4 modifiers, `gxtb_rs.effective_mass`, `GxTB.get_effective_mass`, registry row `effective-mass`. The difficulty band-derived quantities names is the degeneracy: `dk_sternheimer::band_energy_hessian` refuses inside a degenerate block (the eigenvectors are not differentiable there) and band edges sit at high-symmetry points, which is where bands are degenerate. Built by symmetrically orthogonalizing the pencil at `k₀ + q` into an ordinary Hermitian `K(q)` and applying second-order degenerate perturbation theory; one path covers `\|D\| = 1` and `\|D\| > 1`, and at `\|D\| = 1` it reduces algebraically to `band_energy_hessian` (verified term by term before it was written). A multiplet that splits at first order along an axis has its mass withheld there with the splitting measured; a multiplet whose `M^{αβ}` do not commute has no per-band 3×3 tensor and is reported as the eigenvalues of `M^{αα}` per axis with the commutator defect measured | `tests/pbc_effective_mass.rs` 8/8. Velocity vs Richardson `k` difference **6.324e-10** Eh·bohr (ratio **4.0032**, `Im(dE/dk)` 1.0e-15); mass vs the second difference **5.958e-7** (ratio **4.0443**, Hermiticity defect 1.878e-15); containment against `band_energy_hessian` **4.441e-16** on a scale of 9.720e-1; NON-VACUOUS degeneracy — the `T_1u` triplet of an `O_h` H₆ octahedron, with `band_energy_hessian` asserted to refuse, trace **1.272e-5** against a Richardson second difference of the multiplet energy sum (ratio **3.9457**); cubic isotropy at `Γ` **9.707e-13** on 8.148e-1; time reversal **8.604e-16**. The commutator defect is not decoration: the `T_1u` triplet commutes to **4.715e-14** and the `E_g` doublet — same axial spectrum by symmetry — only to **4.755**. the design notes's free-electron gate is not reachable in a minimal basis (a large empty box gives isolated atoms, so `m*` diverges); replaced by the measured direction, `d2E/dk2_xx` 0.99994 → 0.55322 as the chain stretches 2.9 → 4.4 bohr. CLI smoke end to end, all four refusals reached |
| — | **design §6 (periodic open-shell response) — the PBC electric field on a collinear OPEN-SHELL reference**. `dfpt::field_unrestricted` (`UnrestrictedFieldStack`, `unrestricted_dielectric_response`, `unrestricted_born_effective_charges`): per-spin `KPair` blocks on the `k` stack (each channel its own `BlochGroundState`, `BlochImages`, `KDerivative` stack and `Ω^σ_α(k)`, `f_max = 1`, stacked into one `SpinLayout::Unrestricted` `ResponseSystem`) and the coupled per-spin kernel (`ucphf_analytic_kernel_apply` over two real-space supercell densities). Supporting: `BlochGroundState::from_supercell_state_for_spin` + `ReferenceChannel` + `integrals::kpoint_realspace_blocks_of`; `berry::unrestricted_berry_polarization` (one Wilson loop per channel with `f = 1`, one ionic term, one AES term). The three report drivers route on the reference rather than on a flag, so `--dielectric-tensor`, `--born-charges --born-charges-source dfpt`, `--berry-polarization` and `--piezo` gain the open shell with no new spelling; `field.rs`'s own open-shell refusal becomes a REDIRECT and its `cli_matrix` expected row is deleted (a documented refusal nothing triggers is as much a bug as a missing one) | `tests/pbc_field_unrestricted.rs`. Containment (H2, 3.2 Å box, `[1,1,1]`, `force_unrestricted`): worst `\|Δα^cell\| = 2.343e-17` on a scale of 9.524 bohr³ (**2.460e-18 relative**), worst `\|Δε∞\| = 1.332e-18`, `\|Ω−Ωᴴ\|` 2.220e-16 both routes, `Im b(T)` exactly 0. Not bit-identity and not claimed as such (different kernel ⇒ different Krylov path); on the polar chain the difference is bounded by the two SCFs' own density difference, measured. Open shell: big-box H₃ radical (30 bohr cube) `α^cell_xx = 11.913130` vs molecular `11.885294` = **2.342e-3 relative**; `Z*` acoustic sum rule on the H₃ chain `[3,1,1]` **3.876e-8** e, measured not imposed; `Z*` against a Richardson-arbitrated central difference of the OPEN-SHELL Berry polarization **6.397e-5 e** (step ratio 4.2442, `1/N²` scaling 1.777 vs 1.778, `d/dk` drift 4.775e-4 e — seven times the gap). **This gate failed at 5.624e-3 e when built and caught a real defect**: `unrestricted_born_effective_charges` consumed the CLOSED-SHELL `DisplacementColumns` (one `F_R` from the total density) and projected it into both channels, dropping the spin-dependent explicit `R` derivative — the per-spin direct exchange at `P_s` and the spin-polarization channel, linear in `m = Tr_sh((P_α − P_β) S)` and opposite in the two channels. Both vanish at `P_α = P_β`, so the defect was invisible to every containment gate. Fixed by `SpinDisplacementColumns` over `analytic_spin_fock_geometry_derivatives` (the open-shell Hessian/gradient's own object, not a second assembly). Confirmations: the Berry reference moved by zero digits, and every containment number is bit-for-bit unchanged. The restricted route on the same family through the same ladder misses by **6.895e-4 e**, so the open-shell route is now ten times better on this fixture; the gate asserts design §6 gate (ii)'s 1e-4, not that weaker level. Refusals kept: finite `kT` at open-shell metallic DFPT (one chemical potential for two channels), closed-shell state into the unrestricted entry. The polar-chain containment number is **7.084e-10** at a tight SCF against **1.115e-6** at the production tolerances, with the two SCFs' own density difference measured at **7.395e-11** — i.e. the containment residual is the input difference, and the gate bounds it by that rather than by a tuned number |
| — | **design §8.8 (the commensurate-flux magnetic supercell) — finite `B` under PBC by commensurate flux, and §8.9's staircase**. `magnetic::commensurate`: `Φ₀ = 2πc`; `quantize_flux` / `FluxRequest` (exact-fraction and field spellings) with an incommensurate request refused by name and the nearest admissible fields + their `q` listed; the `q × 1` magnetic supercell over a general Bravais cell in fractional plane coordinates (Landau gauge, tied to design §8.8's symmetric pair phase by a measured diagonal-gauge identity); `crystal_magnetic_cell` over the MINIMUM-IMAGE family (not the raw torus blocks — the Peierls phase is a function of the displacement, and a torus representative gives a folded bond the wrong area); `MagneticManifold` implementing `dfpt::hall::OccupiedManifold`, with the plaquette algebra untouched except that the full manifold is now admitted so the TKNN sum rule can be measured. `PeierlsLattice::integer_blocks` shares one lattice description with the certified Harper reference. `dfpt::report::quantum_hall_report` + `--quantum-hall` / `gxtb_rs.quantum_hall` / `GxTB.get_quantum_hall`. Typed refusals: `periodic_magnetic_scf` (the self-consistent periodic magnetic SCF), `general_three_dimensional_field` (a general three-dimensional magnetic field), a one-cell in-plane torus | `tests/pbc_magnetic_supercell.rs` 13/13 + `tests/pbc_magnetic_crystal.rs`. Gate 1 `p = 0` bit for bit: identical `true`, worst `\|ΔH\|/\|ΔS\|` **0.000e0**, worst `\|ΔE\|` **0.000e0**. Gate 2: period 1 at **5.33e-15 / 7.11e-15** Eh on a unit-cell plaquette, and on a HALF-cell plaquette period 1 violated by **1.61e-1 / 1.21e0** while period 2 holds at **8.44e-15 / 9.99e-15** (correct physics, and what makes gate 2 non-vacuous). Gauge tie **0.000e0 rad** at 1/3, 1/4, 2/5, 3/7. Gate 4: vs the certified `harper_energy` **≤1.55e-15** at six fluxes; butterfly envelope `[−4.000000, 4.000000]`, `φ → 2−φ` symmetry **1.11e-14** over 54 columns. Gate 3 / §8.9 staircase at `φ_plaquette = 1/3`: `C = +1` and `C = −1` at the two gapped fillings (indirect gap `+1.267949`), `\|C − round\| ≤ 1.62e-16`, mesh-independent over 8/12/20/32 divisions, full manifold `C = 0` (raw **−4.46e-17**). Gate 5: refusal lists 1/3 (q = 3), 21/62, 20/59, 19/56 with fields in a.u. and tesla. Units: `Φ₀ = 861.022576587` vs `2πc` at **4.31e-12** relative. On a real g-xTB crystal (H₂, 3.2 Å box, `[2,2,1]`): gate 1 bitwise identical to the MINIMUM-IMAGE Bloch solve (**0.000e0**) and `5.274e-16` Eh against the raw torus solve (two labellings of one operator — which is why the bridge takes `BlochImages`); closed-shell staircase at `φ = 1/4` `C = +1, +2, −1, 0, +1, +2, −1` with the full manifold at **C = 0 (raw −3.09e-17)**; open-shell (H₃ doublet, 12 bands) `+1, +2, −1, 0, +1, +2, −1, 0, +1, −, −1` with **C = 0 (raw 1.99e-17)**, the one refused filling carrying a warning that names its 2.9e-4 Eh gap as unresolvable on a 6×6 mesh; spin-Zeeman ∓**1.376181e-2** Eh exactly (`|α+β| = 0.000e0`) and the two channels' orbital spectra differing by **2.434e-1** Eh after the rigid shift is removed. Bit parity 5/5 and thread determinism 2/2 unchanged |
| — | **Two fixes to the deferral-ledger audit itself, found while landing the periodic open-shell response / the commensurate-flux magnetic supercell**. (i) `error.rs`'s `is_stage_code` allowed 1–4 leading uppercase letters; design §8.9 names a finite electric field under PBC, whose head is five letters, so a refusal citing the stage the design notes created was rejected as malformed prose. The bound is widened to `1..=5` with the reason recorded at the site, and `LATERON` / `FIELDX-` are added to the negative examples so the widening is shown to cost no discrimination. (ii) **PRE-EXISTING**: `src/solvation/{cosmors,cpcmx_post,smd}.rs` construct typed deferrals (the CPCM-X restoration term, the open-shell frozen-kernel engine) and were never in `SOURCES`, so `every_not_implemented_source_is_scanned` — the walk that exists precisely because a hand-kept list rots — was red on them before this change touched anything. Added. Also added: `dfpt/field_unrestricted.rs`, `dfpt/ground_state.rs`, `magnetic/commensurate.rs`, `integrals/state_generation.rs`. The periodic finite-field refusal in `state_generation.rs` was an untyped `InvalidInput`; it is now `NotImplemented{stage: "a finite electric field under PBC"}` naming the electric-enthalpy functional that is missing and what is built, so the ledger is a type query there too | `cargo test --lib error::` green; `tests/pbc_magnetic_supercell.rs` reaches all three new deferrals (the self-consistent periodic magnetic SCF, a general three-dimensional magnetic field, a finite electric field under PBC) and asserts their stage strings |

| — | **Finite `q` in the generalized adapter, the NMR spectrum, the `dM/dR` surface, and the compliance audit's first nine findings**. (i) `dfpt::generalized::spectral::SpectralPropagator` carries a bra space (rows, at `k+q`) and a ket space (columns, at `k`) plus the transfer it was built for; `SpectralHierarchy::sector` matches the summed source transfer against it instead of demanding zero. The particle-number correction is skipped at finite `q` because it is identically zero there (a uniform `μ` shift couples only to the uniform density), and `is_uniform` is decided by content so a pair at zero transfer still receives it. design §20.3's `Response<Density, v(q)>` cell moves `Unreachable → Implemented`. (ii) `--nmr-spectrum` / `--nmr-broadening` / `--nmr-reference`: a LORENTZIAN (FWHM, not σ) spectrum whose axis is the absolute shielding unless referenced, with the all-or-nothing referencing rule. (iii) `--multipole-gradient N` — the CLI surface `molecular_multipole_gradient` never had, about the centre of mass, with the translational sum rule checked against its analytic value `n·sym[ê_a ⊗ M^(n−1)]` rather than against zero. (iv) **A defect the new flag exposed**: the molecular multipole and its gradient answered for a periodic cell — `Σ q rⁿ` is built from the position operator, which has no matrix elements on the BvK torus, so the printed number was a function of where the atoms sat in the cell. Guarded in the library so Python and ASE inherit it. (v) the periodic Γ analytic Hessian reported the periodic AES F_R finite-difference `F_R` rows as `Provenance::Analytic` with no warning; both `relaxed_total` report builders now apply `cubic_force`'s rule, and the two gates that asserted the relabelled verdict assert the correct one. (vi) two meta-gates were red at head (`error::not_implemented_stage_audit` listed a module that no longer refuses and missed five that do; `jet::kink_audit` had four genericized CPCM-X modules outside `SOURCES`, so seven branch points were audited by nothing). (vii) Audit these findings: the magnon cell claimed `Commensurate × Periodic × Implemented` at exactly the two axes its entry point refuses, the J-coupling cell named a function whose only in-crate mention was the registry's own compile-time reference, and nothing connected `coverage.rs` to `features.rs` — two assertions now do. (viii) Audit these findings: a registered `#[pyfunction]` with no stub (plus a new gate that scrapes the REGISTRATION list rather than the signature attributes), the one reasonless `#[ignore]`, and five tests that returned green when the parameter tree was missing. | Finite q: the `q = 0` path BIT-IDENTICAL to the previous uniform code over all four frequency × constraint combinations (`to_bits`); the 1D tight-binding chain's `χ₀(q)` against the Lindhard sum written out independently in the test, relative < 1e-12 at `q/2π` = 1/8, 1/4, 1/2, with the sign asserted (a metal's static response is negative — the first draft of the reference had it inverted, which the gate caught); the finite-q anti-Hermitian part measured at 1.2e-1 and asserted nonzero; rectangular band windows carried through the solve. CLI matrix default tier: 7633 invocations, 14 passed / 0 failed, including the three stale `EXPECTED` entries this change resolved (the staleness list had never been read, because the failure assert runs first). NMR spectrum: build/clippy/rustdoc clean plus three CLI probes (unreferenced axis, the one-element reference refused, both elements referenced). `obs_multipoles` 9/9 with the periodic guard in place. |
| — | **Standing defect recorded, not fixed: the covariant `d/dk` legs of the periodic Hellmann–Feynman `β`** (`dfpt::field_beta` gate 4). **Resolved: not a defect of the legs — the two routes differ by the interchange identity (23.15), a grid sum of total `k` derivatives; see the wave-112 row.** Surfaced by the first full `cargo test --lib` and measured at `HEAD` as well, in a tree built from `git archive HEAD`, with identical numbers — so it is a standing defect, not a regression, and the suite has been red without anyone running it. Distorted NaCl `[3,1,1]`: `|β| = 8.162741e3`; symmetric 2n+1 vs Hellmann–Feynman `4.301e3` (**5.269e-1 relative**); HF Kleinman asymmetry `6.452e3` (**7.904e-1 relative**); HF covariant leg `2.705e3`; interpolant defect `3.817e-13`. **The localization**: with the covariant `i s_F ∂_kU` pieces dropped from both routes the two assemblies agree to `5.995e-6` relative, so the defect is in those legs and not in the base tensor — and a static `β` must be Kleinman-symmetric, so the HF route's own 79 % asymmetry falsifies it without reference to the other route. **Nothing ships it**: `dfpt::field_beta` has no caller outside its own module and the production `--beta` refuses a periodic cell by name (`response::hyperpolarizability::periodic_beta_deferral`). The gate is `#[ignore]`d with the numbers in its reason rather than relaxed: widening the bound to 0.53 would turn a falsification into a green light. | Two independent falsifications, both measured: the 53 % route disagreement that vanishes (to 6.0e-6) when the covariant legs are removed, and the 79 % Kleinman asymmetry of the Hellmann–Feynman tensor alone. Re-measured at `HEAD` to establish that it predates this change. |

| — | **High-order nuclear derivatives: VPT2's fourth derivative named, the solvation reachability table, the three surfaces closed, the heavy-gate backlog's pair cache** — (1) VPT2 already consumed the analytic `2n+2` fourth nuclear derivative (`anharmonic::analytic_force_field` → `analytic_quartic_force_constants_along` on the mode patterns, since an earlier change); what was missing was the statement, so `AnharmonicOptions::analytic: bool` became `anharmonic::AnharmonicRoute` (`label`/`tag`/`parse`, the `phonon::cubic::CubicRoute` convention), carried as `CubicForceConstants::route` / `AnharmonicReport::route` and selectable as `--anharm-route` / `anharmonic(route=)` / `get_anharmonic(route=)` with `route` + `route_label` in the dict. (2) The (solvent model × derivative order) matrix measured by `tests/solvation_reachability.rs` and tabulated in `solvation::mod`'s rustdoc; the only gap is open-shell CPCM-X at orders 3/4, a typed `NotImplemented` naming arbitrary-order response. (3) `response::quartic_force::analytic_quartic_force_constants_block` + Python/ASE/registry/`docs/interfaces.md` rows; CLI `--cubic-tensor` / `--cubic-tensor-save` / `--quartic-cartesian` and `AnalyticCubicForceConstants::export_text`; `--quartic-block` repointed at the library. (4) design §12 (the heavy-gate backlog): `PairOverlapCache` (ordered-pair key, 512 MiB default budget, nothing evicted / admission stops) + per-quadruple Route-A seed memos in `quartic_force::quadruple_frozen`. Also classified two PRE-EXISTING unclassified CLI flags (`--td-triplet`, `--multipole-rank`) and fixed a PRE-EXISTING rustdoc failure (`dfpt/thermodynamic.rs` bracket link). | Bit-identity gated, and the gate earned its keep: the first cache key (unordered pair) passed on the tensor and failed on the open-shell `permutation_asymmetry`, whose samples are assembled in the reversed slot order — a mixed second derivative is a convolution enumerated in the Jet's multi-index order. With the ordered key: 729 tensor entries `to_bits`-equal on both shells, and a whole-tree probe byte-identical to the pristine checkout (cubic H2/H2O + Cartesian and pattern quartic). New Richardson-arbitrated VPT2 gate: ratios 3.9980–4.0014, relative gaps 3.3e-10…4.2e-8, fundamentals within 0.023 cm⁻¹. **The heavy-gate backlog probe (the entry stays open):** one frozen triple on the NaCl Γ cell **481.4 s** vs **1.63 s** on the same two atoms without a lattice (×295); `3N` legs 21.7 s, periodic analytic Hessian 111.6 s — the periodic density-Jet frozen functional is the cost. The pair cache cuts `materialize(RawOverlap)` 167 → 35 on water's full tensor and buys ~0.1 % of a triple (cold/warm 1.630 → 1.629 s), i.e. the raw-overlap materialization was never the bottleneck; the quartic seed memos, which sit on the frozen path, gave 254.6 → 237.3 s and 146.7 → 129.0 s. Green: build/check/clippy/rustdoc `-D warnings`, `features::` 12/12, `analytic_cubic` 7/7, `analytic_quartic` 4/4, `analytic_anharmonic` 4/4, `solvation_reachability` 2/2, `cli_commands` 5/5, `cli_matrix` consistency 3/3. |

| — | **The vibronic wave** — (1) `response::cubic_force::analytic_third_derivatives_along`: the mixed `(R, R, F)` third derivative, design §13's empty row, i.e. `∂²μ/∂R∂R`. (2) `anharmonic::intensities`: IR/Raman intensities beyond the double-harmonic approximation with the mechanical and electrical anharmonicities separable and named per band, fundamentals + overtones + combinations, and `∂³α/∂q³` a typed fifth-order energy derivatives refusal. (3) `response::excited_optimize`: excited-state geometry optimization with the root followed by its amplitude vector, crossings re-solved, adiabatic energy withheld by name when the ground minimum was not supplied. (4) `vibronic`: Duschinsky (Eckart-aligned, orthogonality measured) + multidimensional Franck–Condon by a recursion derived in the module docs from its generating function. Surfaces: `--anharm-intensities[-raman|-mu3]`, `--opt-excited K`, `--fc-spectrum` + three truncation knobs; three Python entry points, three ASE getters, three registry rows, three `docs/interfaces.md` rows, `cli_matrix` flags rows + expected needles + probes. | `(R,R,F)`: 25 elements Richardson-arbitrated, ratios 3.94–4.10, worst gap 2.5e-10 on 1.68e-1 (1.5e-9 relative); pure-nuclear routing BIT-identical to the directional cubic; refusals named by stage (the periodic electric-field response / the open-shell frozen-kernel engine mixed slots). Franck–Condon 5/5: Poisson limit 1.2e-13 relative over 395 lines, squeezed-vacuum `|⟨0|0⟩|²` and `⟨0|2⟩` to 12 digits with odd overtones exactly 0, self-transform orthogonality 8.9e-16 and `|⟨0|0⟩|² = 1`, sum rule 0.587 → 0.841 → 0.990 → 0.9999985 → 0.99999999999999 monotone. Anharmonic intensities: gates written; the Raman half is the expensive one (six `2n+2` quadruples per unordered mode pair). |

| — | **X-ray absorption** — `src/xafs.rs` + `tests/xafs.rs` (8 gates). (1) **XANES is a typed refusal, by design**: `xanes_refusal` = `NotImplemented` (a core basis for XANES) naming the absent core basis, on all three surfaces (`--xanes`, `gxtb_rs.xanes`, `GxTB.get_xanes`) and as a registry row (`xanes-refusal`). g-xTB is VALENCE-ONLY, so the initial state of a core-level transition does not exist and there is no `E0`; that is a model limitation, not a schedule item, and no route is built on a valence orbital relabelled as a core one. (2) **EXAFS** `χ(k)` from a single-scattering path expansion, molecular and periodic (one `pair_images` sweep, merged by element and radius), with `S0²` and the mean free path as required inputs and `σ²` from the crate's own analytic Hessian (mean-square relative displacement over the ECKART-PROJECTED modes) — never defaulted to zero. (3) **Provenance**: `ScatteringData::from_text` refuses a table with no `# provenance:` line; a missing element is Relativistic scattering phase shifts naming `Z`; no table ships with the crate. (4) The Hanning-windowed transform to `R`, house-style file. Periodic `σ²` is Periodic EXAFS Debye-Waller factors. Surfaces: 13 CLI flags, `exafs`/`xanes` Python, `get_exafs`/`get_xanes` ASE, 2 registry rows, 2 `docs/interfaces.md` rows, 2 surface-parity tests, design §11g, `cli_matrix` flags + 7 expected needles + 3 probes. | `σ²` vs the diatomic closed form `coth(ħω/2k_BT)/(2μω)` on HF: **3.772e-16** at 0/100/300 K, **5.612e-16** at 1000 K, **5.470e-16** at 3000 K; zero-point `4.5991554703e-3` Å²; classical-limit ratio 1.069295 at 6000 K. Periodic enumeration = the exact simple-cubic shells `[(3.0,6),(4.2426,12),(5.1962,8),(6.0,6)]`. Phase-free 2.5 Å shell → peak at **2.5000 Å**; degeneracy linearity worst abs(2χ₁ − χ₂) = **0.000e0**. Water (300 K vs 77 K) `σ²` = **4.836171e-3** vs **4.836151e-3** Å² — T-independent below ~1000 K because the O–H stretch is ≈ 5700 K; model behaviour, not a bug. Where a soft mode governs the pair the T dependence is the whole signal, and it is there: CO₂ from an O absorber, 10 → 2000 K, `σ²` **1.2148e-3 → 2.0720e-3** Å² (C shell, 1.16 Å) and **1.5743e-3 → 3.5186e-3** Å² (O···O shell, 2.32 Å) — the far shell larger and rising faster (×2.23 vs ×1.71) because the 667 cm⁻¹ bend moves the two oxygens against each other while barely stretching C–O; first-shell transform amplitude 5.0507 → 4.4685. NaCl Γ cell, 5 Å cutoff: 8 Cl at 3.4641 Å + 6 Na at 4.0000 Å. **CLI ordering verified by running the binary on 23 incomplete combinations**: every refusal ≤ 0.04 s vs 0.26 s for a complete water run. The smoke test caught a real ordering bug of the wave-43 kind — `--exafs-s02 0` reached `report_exafs`, printed the banner and paid for a full Hessian before the library said `0` is not a value; the range checks moved into `prepare_exafs`. Green: `cargo check --all-targets` and `--features python` under `-D warnings`. |

| — | **The Cotton-Mouton mixed pair** — the mixed anti-Hermitian x Hermitian second-order pair `U^(BF)`. (0) **Theory first**: §33.3 was a statement of results and is now a derivation (§33.3.0-§33.3.4). Key point, stated rather than inferred: `T^(ab)` is Hermitian for every pair, so Hermiticity is not what changes — the PARAMETRIZATION is. `X + X^H` is `2 Sym(X)` for a real `X` and `2i Anti(Y)` for `X = iY`, so the constrained and free halves of the occupied block swap, and the metric terms lose their `(a,b)`-symmetric partner because the field leg has no metric response. (1) `src/magnetic/mixed_pair.rs`: nine solves against the same anti-Hermitian operator, in §3.3 fixed-projector form (not (33.6) legacy form, which carries `U^F_vv`). (2) `hessian::cpscf::KernelSectors` splits the Hermitian kernel pair-local vs exchange, because the two reach `B` through different chains; `All` is addend-for-addend the old path. (3) The observable stays refused, stage advanced the Cotton-Mouton mixed pair -> the Cotton-Mouton hypermagnetizability, and every surface that pinned the old name updated. (4) `cotton_mouton` uhf default 1 -> 0 (refusal-only, so safe; `magnetizability` left alone). | The Cotton-Mouton mixed pair gate vs the Richardson-arbitrated `F`-difference of the analytic `P^B` (a difference of analytic densities, not energies): ratio **4.0006**, gap **9.322e-8** relative, element-wise **5.0e-7** of the matrix scale. Structural identities measured: normalization antisymmetry **3.509e-15**, density antisymmetry **2.244e-16**; worst CPSCF residual 2.3e-16 in 3 iterations. The lambda-chain probe theory §33.2 asks for: upper bound **1.827e-3** of the RHS, step independent — 3.5 orders above what the gate says the omission costs, because displacing shell charges rebuilds the whole unified-exchange input set and not lambda alone; reported as a bound, term stays out. Green: `-D warnings` check/clippy/rustdoc, `magnetic::` 138/138, `features::` 12/12, cli_matrix consistency 3/3. **Pre-existing reds closed**: `error::not_implemented_stage_audit` 2/4 -> 4/4 (sources stale both ways: two files no longer construct a deferral, eight that do were unlisted — including `xafs.rs` from batch 3). **Pre-existing red not mine and left**: `hessian::cpscf::smeared_guard_census` names `response/excited_hessian.rs` and `hessian/periodic/open_shell.rs`, neither in this diff. |

| — | **Frequency-dependent gamma on all three surfaces — THG, optical Kerr, dc-Kerr and the static tensor as one object (batch 4 item 2)** — `response::dynamic_hyperpolarizability`; CLI `--gamma [--gamma-process static/thg/kerr/dc-kerr] [--gamma-omega W] [--gamma-damping G]`, `gxtb_native.second_hyperpolarizability`, `GxTB.get_second_hyperpolarizability`, registry row `gamma`, parity gate `test_gamma_parity`, cli_matrix flags/expected rows, docs/interfaces.md. (0) **Theory first** (§24): nothing in the 2n+2 term table changes with frequency (every kernel is a derivative of the TIME-INDEPENDENT functional); the frequency enters only through which object is substituted, first order at `w_x`, second order at `w_x + w_y`. The paired equation sees `w` only as `w^2`, so the response is even and the twelve (slot, axis) legs collapse onto one per `|w|` group. The pairing identity `w_a + w_b = -(w_c + w_d)` is what makes a §6.3 pairing one frequency-consistent object, and it follows from the sum rule. (1) Damping is a reachable input that refuses at damped dynamic response (complex symmetric operator, needs COCG/QMR), before the SCF. (2) Kleinman at finite w is reported as dispersion; the intrinsic permutation symmetry is the gate. | Static limit **0 of 81 components differ in any bit** against the static route, in the same 9 solves (count asserted). THG pole located at `w_I/3` on the gate's water fixture (`w_I = 0.475696` Eh from the independent RPA spectrum): max|gamma| **31.3 -> 37.4 -> 55.8 -> 81.4 -> 96.5** at 20/50/80/95/99.5% of the pole, last admissible point **0.5%** below it. From the CLI on water.xyz (`w_I = 0.658062` Eh, pole at 0.219354): max|gamma| **9.72 (static) -> 9.88 (w=0.03) -> 24.3 (w=0.20, 91% of the pole)**, and w=0.219 refused naming the object. Kleinman dispersion **6.03e-16 -> 5.89e-4 -> 1.27e-1** across those three while the intrinsic residual stays **~1e-16**. Solves: static 9, THG 15, Kerr 15, dc-Kerr 21. `--gamma` measured cheap for cli_matrix: **0.034 s** (h2), **0.045 s** (water), **0.046 s** (THG), **0.047 s** to the open-shell refusal; every contradiction and every scope refusal fires in **0.017-0.053 s**, ahead of the SCF. **Three bugs the gates and the CLI smoke caught**: the missing `gamma = -E^(4)` sign (the static comparison failed by exactly 2x each component); `restricted_h_trilinear` computed in first-asked instead of sorted leg order (bit-symmetric only in exact arithmetic — 40/81 components off in their last ulps); and a resonance refusal that printed a false inequality (`9.194e-2 < 1.000e-2`) because one message covered both 'past the pole' and 'too close to it'. **A vacuous fixture caught by asserting non-vacuity**: H2 polarizes along one axis so every permutation gate on it was exactly zero; the fixture is water and every such gate now asserts a resolvable mixed-index component first. **And an open question, pinned by its law**: 'legs permuted with their frequencies' is two identities - input-leg swaps (structural in the assembly, a gate) and the input/OUTPUT-leg swap (the lossless overall permutation symmetry, which the 2n+2 assembly does not impose because slot 0 enters every pairing). Reported as one number, the second was printed under the word 'gate'. They are separate now, and the second is testable only on the Kerr arguments (slot 0 and slot 3 both at -w; THG and dc-Kerr give an exact zero, asserted as exact so 'untested' cannot read as 'passed'). Measured on water at the same arguments and the same tensor: output-leg **2.844e-8 -> 1.145e-7 -> 4.692e-7 -> 2.059e-6** at w = 0.005/0.01/0.02/0.04, ratios **4.025, 4.099, 4.388** on doubling, while the input-leg residual on those same runs stays at **7e-18 to 6e-17**. Corroborated from the CLI fixture (a different geometry): **2.967e-8 -> 7.185e-6** over w = 0.005 -> 0.08, ratios 4.00/3.99/3.96/3.83, with THG and dc-Kerr at ~1e-16 throughout. Suspect named: the even-in-w collapse identifies +w with -w, exact for Z = X + Y but not for the X/Y split the second-order pairs consume, and X - Y = O(w) enters a fourth-order quantity at O(w^2). The gate pins the law (ratio in [3.5, 4.5]), not a tolerance. |

| — | **The dc-Kerr oracle: the O(w^2) suspicion confirmed, located and costed (batch 5 item 1)** — Gate 8 in `response::dynamic_hyperpolarizability`: `gamma(-w; w, 0, 0)` against the second field difference of the analytic `alpha(w)`, an object outside the 2n+2 assembly. Arbitration posed as the difference sequence's own self-convergence on a held-fixed component, because a max-over-components taken afresh at each step is not smooth in h - the first posing read 3.498 where the arg-max switched, which was about the metric and not the physics. | Self-convergence **3.9963 at every frequency** (so the stencil is equally healthy throughout); gap to the Richardson extrapolant **1.741e-6 (w=0) -> 1.828e-4 (0.01) -> 7.318e-4 (0.02) -> 2.937e-3 (0.04)**, ratios **4.004 / 4.013** on doubling - a clean w^2 law. **The oracle shows the defect**: the dc-Kerr arguments exercise no output-leg swap, so an earlier change Kerr residual was a symptom of a general O(w^2) error, not a property of that pairing. **And it localises it**: alpha(w) is the first-order frequency machinery, so the paired solve is not the suspect - the assembly's use of its result is. Mechanism in theory 24.9: every leg is built from the contracted `Z = X + Y` (even in w) where the bilinear objects need the signed `U(+-w) = Z +- w Delta^-1 Z`, and `D = O(w)` enters a fourth-order quantity at O(w^2). Static exact, THG/dc-Kerr affected with no internal check that can see it, Kerr affected and exposed. The accuracy statement now travels in `warnings` with every finite-frequency result and is on the CLI help, both Python docstrings and docs/interfaces.md. Repair named and costed: Signed dynamic-response legs, gated by this oracle (2.9e-3 -> 1.7e-6 at w = 0.04). |
| — | **PERF an earlier change — the thread-pool ceiling, the pair-batch budget, and the NN-xTB attribution** (design §12 (the scaling survey) corrections, the thread-pool policy, NN-xTB performance). New: `src/threads.rs` (physical-core ceiling on the global rayon pool, installed from `cli::run_cli` and the `#[pymodule]` init, `RAYON_NUM_THREADS` untouched), `profiler::record_batch` (fold many externally timed intervals into one map update, so a per-edge loop can be profiled without a mutex per edge), `tests/nn_cost_probe.rs` (`#[ignore]`d NN cost probe), `profile_scope` coverage of `nn::model`'s forward and both reverse passes. Changed: `integrals::basis::build_overlap_matrices`' `per_pair` budget now counts `2 + 2·ncomp` staged blocks instead of a fixed 14 — the six-component model was right only with the q-vSZP basis response off, and with it on (the default) the stated 256 MiB bound was under-enforced by `≈0.43·nat`. Extended: `tests/thread_determinism.rs` now gates the molecular pipeline (water dimer + hydroxyl-radical doublet) as well as the periodic one. **Three measured "not a bottleneck" results are recorded as results**: the diagonalization (6 % of a 96-atom default run), the unified-exchange `3N` contraction loop (0.8 % in RAM, 19.4 % only under paging), and four of the five usual NN suspects (the CG table is already sparse, the harmonics already cached, the graph built once per geometry, the reverse pass cheaper than the forward) | Bit-identity gated, not asserted: `bitparity_snapshots` 5/5 and `thread_determinism` 4/4 after every change, plus the printed total quoted to the last digit on every measurement row (`-2445.739584562657` at all eight thread counts and on both sides of the batch change; `-1222.870098098391` at 48 atoms). `RUSTFLAGS='-D warnings' cargo build --release`, `cargo clippy --release --all-targets -- -D warnings` and `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --release` all clean. Measured (box shared with three other contributors; every row carries `/proc/loadavg`): 96 atoms default path, batch fix alone at a fixed 16 threads **1456.3 → 1313.1 MiB peak RSS (−9.8 %)**; thread policy **10.330 → 5.810 s wall and 50.82 → 26.16 s CPU (1.78× / 1.94×)**, 48 atoms 2.35× CPU. 192 atoms default **swaps**: 546 190 major page faults against 3 for `DIAG_NO_GRADIENT=1`, which is why that section's wall times are re-read as the pager. NN `faithful` 192 atoms, 5328 edges: radial MLP **87.2 %** of the forward, CG message 4.4 %, neighbour list + harmonics **0.07 %**; and `gxtb-rs energy --nn` costs **`14·nat` full SCF evaluations** in `nn::adjoint::loss_gradient_with`, measured as `calculator.calculate_with_generated_scf, calls = 1 → 85` at 6 atoms and `1 → 337` at 24 (`= 1 + 14·nat`, a count load cannot move), **0.25 s → 94.52 s at 24 atoms (378×)** with the printed total bit-identical because the untrained checkpoint's shifts are exactly zero |
| — | **PERF an earlier change — the ACP derivative family's `3N` factor removed as a rank-2 outer product** (design §12 (the scaling survey), NN-xTB performance, the load-contamination checklist). New: `integrals::aux_build::AcpProjectorDerivativePieces` (the family kept in the pieces it is generated in — direct blocks per (spec, shell, image) plus two component-independent response blocks and the two chain-scalar tables — `5·nproj·nao` against `3N·nproj·nao`), `GeneratedScfOptions::acp_projector_derivative_pieces` + `DIAG_ACP_PIECES`, `ElectronicState::acp_projector_derivative_pieces`, `Matrix::fill`, `basis::response_scalar_d{q,cn}_for_atom`, `tests/acp_derivative_pieces.rs`. Changed: `calculator::assembly` forms both ACP adjoints and contracts once; the materialized route is produced by the same replay, so the two cannot drift. Also: design §12 (NN-xTB performance) gains the radial-MLP anatomy (87.2 % of the NN forward pass, read off the code) and §12 the load-contamination checklist is a standing checklist for a shared machine | **Bit-identity gated at zero moved bits**, deliberately not response caching and streaming(iv)'s ≤1e-12 exception: `acp_derivative_pieces` 3/3 (water dimer 23 values, LiF chain 17, periodic cell 14), with `bitparity_snapshots` 5/5 and `thread_determinism` 4/4 alongside — all on LINUX. A later five-line change (skipping `MaterializeSink::reserve` on the pieces route, since `vec![Matrix::zeros(..); n]` clones and touches every page) has passed `cargo check --all-targets -D warnings` on WINDOWS only and is not certified. **The memory saving is unmeasured**: the one comparison taken (96 atoms, 1282.4 → 1227.6 MiB) predates that fix and is void, and its 192-atom row was OOM-killed at 6.2 GB anon-RSS (missing, not failed) |
| — | **Seven-crystal PBC sweep against experiment: two routing bugs and one refuted normative claim** — (1) `elastic::moduli::elastic_moduli_report` called the FINITE-DIFFERENCE `elastic_constants` unconditionally while `--elastic`/`--christoffel` had been on the analytic `2n+1` tensor since design §7, so one `--elastic --elastic-moduli` run printed a tensor and then a Born verdict from a different tensor. Now routes and names the route (`ElasticModuliReport::route`, a `source:` line, `result["route"]`, `ElasticOptions::finite_difference`, `--elastic-fd`, the `finite_difference=` kwarg on the native and ASE surfaces) and warns on a stressed reference. (2) `CalculationResult::dipole` filled `Σ q_A r_A` for a cell — the position operator, which is `i ∂/∂k` under PBC — and printed it in a.u. and Debye under the energy, returned it on the native surface and put it in ASE's `results['dipole']`. Now `Option<[f64;3]>`, `None` for any cell, with the CLI naming `--berry-polarization` / `--born-charges` instead, ASE omitting the key, and a periodic NN `dipole_weight` a typed refusal. (3) design §12 (the heavy-gate backlog) entry 3's "`--kpoints` does not reach the Γ-only stress path" is refuted and rewritten. | Bug 1: `tests/elastic_moduli_route.rs` — default tensor bitwise the analytic one, `finite_difference` tensor bitwise the cross gate's, both routes named, the two verdicts resolvably apart on the stressed He cell, base-stress warning emitted. Measured separation on Γ-only NaCl `a = 5.6 Å`: analytic `C11/C12/C44 = 58.463/99.404/+1.198` GPa (interchange asymmetry `8.674e-19` Eh/bohr³) vs FD `58.534/124.851/−11.542` GPa (symmetry deviation `5.241e-13`); Born eigenvalues `−40.941×2, +1.198×3, +257.271` (analytic) vs `−66.317×2, −11.542×3, +308.235` (FD, the numbers the design notes quoted). Bug 2: `tests/periodic_dipole_gauge.rs` — molecule keeps its dipole, cell returns `None`, energy gauge-invariant `≤1e-9` Eh, raw home-cell sum asserted to move (`8.460008` vs `4.884388` a.u. on the same crystal, energy identical to twelve digits). **Both gates are WRITTEN-NOT-VERIFIED as of this row: the build host became unavailable and its Windows fallback (application-control `os error 4551` on a build script in a fresh target dir) before either could be run, and the round was instructed to stop building. They must be run before merge.** The numbers they assert were all measured with the PRE-FIX binary, on the CLI, and are reproduced in the gate text. Claim 3: `p = +25.480301 → −1.872635 → −3.811281` GPa at `--kpoints` `1 1 1 / 2 2 2 / 3 3 3`, `E`/primitive cell `−622.499457 → −622.619509 → −622.627758` Eh. |

| — | **The Cotton-Mouton hypermagnetizability started: the eta oracle built and characterised before the assembly, plus a scoping result that removes a whole sector (batch 5 item 2)** — theory 33.1 records that of eta's two readings only the `F`-difference of `chi` has a route (the `B`-difference needs `alpha` on a complex finite-B SCF), so this is the only end-to-end oracle eta will ever have; it is now built, in `magnetic::cotton_mouton`'s tests, arbitrated by the difference sequence's own self-convergence on a held-fixed component. **Scoping**: the 2n+2 rule needs one second-order object per pairing, not both members (`pairing_term` takes `(variation, leg_k, leg_l)` and never the other member's solve), so taking `(BB|FF)` through its `(F,F)` member uses the existing `U^(FF)` and **no `U^(BB)` solve is required at all** - the Cotton-Mouton hypermagnetizability does not have to derive a third (anti x anti) sector. Recorded in theory 33 so it is not re-derived. | Self-convergence **3.9997**; reference tensor (water, London+T^mag, TracePairing) **|eta|max 6.300905e-4 a.u.** with the maximum a mixed component, **Delta_eta = -8.708559e-5**, eta_xxxx +2.192907e-4, eta_yyyy +9.167675e-7, eta_zzzz +2.647603e-5, eta_zzxx +2.963517e-4, eta_xzxz -1.403042e-4. (33.1)'s `ab` symmetry **1.134e-15** (measured by magnetizability, inherited here), `cd` symmetry exactly 0 (imposed by the stencil, asserted). The Cotton-Mouton mixed pair's three gates unchanged and green. The assembly of 33.2's term table over both pairings is the remaining the Cotton-Mouton hypermagnetizability work; eta stays a typed Cotton-Mouton hypermagnetizability refusal on all three surfaces meanwhile. |
| — | **The Cotton-Mouton mixed pair completed: the mixed second-order multiplier `eps~^(BF)_o`, and a correction to the scoping result (batch 5 item 2)** — `U^(BF)` alone does not finish the Cotton-Mouton mixed pair for the use the Cotton-Mouton hypermagnetizability makes of it: the pairing functional varies the full variational variable `x = (U_.o, f eps_o)`, and the `vo` half alone is the reduction theory 6.1 forbids. Derived in theory 33.3.5 as (33.7)–(33.10) in the mixed sector, where conjugating the one imaginary factor flips the sign of each `U^aH` and `eps^aH`. Built in two independent forms (the `lambda_B lambda_F` coefficient of `eps_o = V^H F V`, and the `oo` rows of `G^(BF) = 0`, which carries `Sigma~` in three places the first does not) and cross-checked against the gauge-invariant `W = 1/2 P F P`, which never mentions a multiplier. **Correction recorded in 33.3.6**: the per-pairing result removes the `U^(BB)` solve, it does not remove 33.2's two rows written with `P^(BB)` — in the bracket form those carry the pure-quadratic `P^(BB)_UU` block, free from the first-order amplitudes. All three pairings are now reachable from objects that exist. Next increment named with its oracle: `E^(BBF) = -d(chi)/dF`, a 2n+1 third derivative gated by the first `F`-difference of the analytic `chi`, whose every term exists except `F^(BB)_frozen` (its three halves derived in 33.4). | `max|eps~^(BF)_o|` **1.415963e-3** (non-vacuity, asserted first); antisymmetry **1.905e-14** (i.e. `eps^(BF) = i eps~` staying HERMITIAN); Hermitian-vs-row form gap **1.032e-14**; `W~^(BF)` antisymmetry **1.032e-15**; multiplier-vs-`1/2 P F P` gap **1.188e-15**. The third route earned its cost on the first run: it caught a sign in the last group of (33.9) (`eps~^B_o` is ANTIsymmetric, so that group subtracts its transpose) that the first two are structurally blind to — both were green at 1e-14 while it was wrong. The Cotton-Mouton mixed pair's three earlier gates and the Cotton-Mouton hypermagnetizability oracle unchanged and green; `eta` still a typed Cotton-Mouton hypermagnetizability refusal. |

### 2. Audit and compliances (one per checkpoint)

| Batch | Principal findings |
|---|---|
| An audit | FOEC evaluation count, nac latch ordering, imaginary_residue mismeasured |
| An audit | check.sh bitparity exit-code hole (all green even on failed) |
| An audit | check.sh itself failing on a rustdoc private link, CLI string `\` line-continuation corruption, **`total_cmp(...).is_lt()` does not latch NaN for a minimum**, boundaries / division by zero / finiteness of real parts, panic removal, the WS ±1 shell's reduced-basis assumption, **D^NA was carrying the split amplitude** (a physics judgement → corrected: D^NA is the limit of D^DD, so it is made consistent with it, and for α ≤ 0 the term itself is withheld) |
| A compliance review | image summation of the D4 SCC charge F_R (confirmed false alarm → tripwire ratcheted to 1e-6) |
| A compliance review | stale phonon/mod.rs, dynmat refusal wording, the q→0 smoothness gate deferral note, old function names in THEORY |
| A compliance review | the single-gate blind spot of Z_model at [1,1,1] (→ the [2,1,1] phonon-pattern FD identity), warning thresholds on the band route, ledger entry for the ALPB analytic row (the charge.alpb production FD row) |
| A compliance review | the stage-2 doc's false "analytic in every channel" (the periodic AES F_R inheritance now stated), the blind spot of gates with ±1 phases only (→ the [4,1,1] complex-phase inverse-transform gate), self-contradiction in mod.rs, R² not reported / ε warning deleted, five further items (cubic threshold, FOEC wording, refusal placement, WS non-degenerate gate, CRLF reversal), plus minor items |
| An audit | 0 unsafe, all gates green, both registry judgements re-derived independently. the sync test compared literal against literal (→ source extraction), no Jet-foundation entry in CHANGELOG/the development record, `third_order_kernel_channels` dead code, `powi` descending-power i64 wrap → i128, note on the value difference of `abs(−0.0)`, registry non-empty floor, import formatting (5 patches applied) |
| A compliance review | **check.sh does not run doctests** (nextest route → added a `cargo test --doc` stage), source extraction for the sync test not implemented, design §7's mistaken "½ under the tensor convention" (½ belongs to the engineering basis → corrected), the development record row, the Jet foundation missing from the CHANGELOG, stale doc in `response/mod.rs`, duplicated the design notes header, confirmed that `p_dependence`'s vanishing set includes `None` (operator terms), `Jet::taylor`'s visibility to be demoted in the Jet matrix builder, old doc in `hessian/mod.rs` (repaired). §11c DoD does not apply to the response-framework foundation and starts at the next checkpoint |
| A compliance review | antihermitian_silent_terms omitted the `None` operator terms and returned 13 (the design notes say 19) → fixed; sign inversion of the GIAO first-order phase in THEORY §14 (bra conjugation) → fixed; no derivative gate on the first Jet slice's γ2 leg (→ the generic charge value paths); no abs/max_f64 grep audit test (→ the generic charge value paths); features.rs verified the Rust-side entry against a literal and had the dc row's function name wrong (→ surface completion); surface-parity numeric comparison only partial (→ surface completion); python/tests outside the standard gates (→ check.sh pytest stage); no golden test pinning CLI output (→ surface completion); applied/total labels swapped in THEORY §12's tin-foil section → fixed; design.md's signed Jacobi form lands in the next commit; sign of ⟨L⟩, §6.2's 9 kinds, cancellation wording, confirmation of the n=6 prefactor, move the doctest stage outside SKIP_LINTS (fixed); the remaining minor items deferred to surface completion / the anti-Hermitian response sector hygiene |
| An audit | 0 unsafe, all gates green; the first Jet slice and generic q-vSZP value path legacy bodies confirmed byte-identical to their parents, operation sequences preserved, f64 zero-cost confirmed; the seed's strain convention carries no transpose; the CLI→library move preserves behaviour. derivatives.rs withhold not surfaced in warnings (applied), one-sidedness of the GCHANNEL placement guard (applied as a two-sided boundary in a C4-compatible form), the features.rs scraper counted comment lines (applied), trivial assert in the NotWired censorship check (applied). R1 = a compliance review, done; the potential clone in ElectricField::first_order (the anti-Hermitian response sector); `pub` widened too far (the anti-Hermitian response sector); cell guard on the existing ASE getters (surface completion); the 5 old functions in .pyi (surface completion); count 33→35 (fixed); R7 = done; validation/ gitignore (fixed); python/tests outside the gates (surface completion) |
| An audit | 0 unsafe, clippy and rustdoc clean, strict bit-parity 5/5 on Linux. `analytic_hessian` drops the CPSCF verdict by design and every §18 route built on it inherited no `converged` at all, so ASE reported `calc.converged is True` for a table built on a stalled solve (→ fixed: `ForceConstants` carries the verdict, the supercell Hessian uses `analytic_hessian_report`, five report types and three surfaces now carry it). `orbital_energy_gradients` had no numerical gate — the `K[dP/dR]` leg was entirely unmeasured and a frozen-density implementation would have passed (→ `tests/obs_orbital_response.rs`). `src/hessian/` had no `kT > 0` guard: after the Fermi-`W` fix the frozen leg was correct while the CPSCF leg still synthesised integer occupations, so the Hessian looked more trustworthy while still not being `d²A/dR²` (→ resolved by implementing the occupation response, not by refusing). the Vinet "converged" verdict counted iterations rather than the residual; three panics reachable from `pub fn` on user input; non-vacuity gaps in the magnetic/spin gates (`.max(1e-300)` floors turning a zero kernel from NaN-fail into pass) |

### 3. Superseded (old statement → current)

| Old | Current (the design notes) |
|---|---|
| the earlier plan's "occ(k) ↔ virt(k+q)" response | all band pairs (non-zero occupation difference, both directions) — design §2.2 |
| the earlier plan the model Born-charge definition "the per-q solver is not implemented" | withdrawn by the q-phased DFPT kernel — design §3 |
| the phonon work mode-2 "subtract the Z_model term and replace it" | the Gonze-Lee split reading (the external (Z*, ε) is used consistently both for the splitting and for the Γ D^NA) |
| the λ²/2 normalization `U_oo^{(FF)} = −½(U^{F†}U^F)_oo` | under the mixed-partial convention it is `−U^{Fᴴ}U^F` — design §4 |
| the frozen-part hybrid "frozen part is an FD hybrid" | fully analytic through Jets — design §1 |
| the design first draft §3, δpop's `e^{−iq·T}` | `e^{+iq·T}` (derived from CONV-ROWMOD, the phase sign of the dual population) |
| the design first draft §2.2, `\|f\|`-weighted metric with a sign flip | the signed occupation difference `g_mn` only |
| the design first draft §6, `X := −i∂_bS` | `X = +i∂_bS(k, k+b)\|_0` (with the ket phase, the ket phase of the Berry overlap) |
| the design first draft §4, the old second-order RHS | the fixed-virtual-projector form is the only implementation form; the old one is test-only |
| the design first draft §11b "CPCM-X needs no A⁻¹ derivative" | true at first order only; σ is made a Jet through JetLinearSolve |
| uniform Zeeman spin susceptibility | exactly zero for a gapped system; the deliverable is the local susceptibility χ_spin(A, A') — design §9.1 |
| the design first draft §5.3, E⁽⁴⁾ "the bracket + L_xx x^{(ab)}x^{(cd)}" | double counting (their sum ≡ the second-order equation); correctly it is the first-order-only terms + Σ_pairings ρ^{(cd)}(x^{(ab)}) — theory §6 |
| the design first draft §5.2, charge.first_offsite = 2 / AES undecided | fixed by the response-framework foundation registry audit at first_offsite = 1 (constant Fock) and AES = 2 (outside the third-order set) |
| the design §2.2, Jacobi preconditioner max(\|Δε\|, floor) | the signed sign(Δε)·max(\|Δε\|, floor), because that is what makes M = D positive in the g-metric on the antiresonant block (settled in the unified response solver; the design notes reflects it in the working tree) |
| the design first draft §5.3, the word "double counting" for E⁽⁴⁾ | correctly, the pairing contribution is lost through cancellation between the two terms |

### 4. Analytic-derivative ledger (current)

- **Class A (production FD rows, periodic and solvation)**: the periodic finite-difference rows periodic Hessian FdRow (H0aniso/AES/ACP), ~~the periodic AES F_R~~ (**closed, an earlier change**: analytic, G3 9.3e-12 … 8.9e-11 relative against the retired row's Richardson limit; the hard cutoffs its gates found are smoothed: a C⁴ switch on the AES short-range sum, the moment/band/ACP image caps at the overlap-screen radius), the ALPB analytic row charge.alpb F_R — **to be replaced by the Jet route in design §1 (the finite-difference row retirement)**.
- **Class B (new theory)**: ~~Raman~~ (**retired in commit 8262849** — `response::raman` is the production default, restricted to the closed-shell, zero-field, non-NN, non-solvated molecular route. PBC / open shell / finite field / `--nn` / solvation fall to the FD route through a typed refusal that prints its reason. The FD route is kept as a cross gate), elastic CPHF (**C(2) has the strain CPHF; C(3) is analytic since analytic third-order elastic constants: `Slot::Strain` in the mixed `2n+1` engine (`response::cubic_force::analytic_third_derivatives_along`) on the same six strain legs, reached by `--toec-route analytic` / `route="analytic"`, provenance `Analytic` because the strain carriers of `response::strain_response` carry no FD row anywhere. The stress-difference stencil stays as the cross gate (design §15(a)). C(4) is still FD-only and is now refused by name on the analytic flag (`response::quartic_force::strain_slot_refusal`, analytic fourth-order elastic constants): the `2n+2` assembly needs the second-order frozen strain objects `F^(εε)_frozen`, `S^(εε)`, `F^(ε)_P[X]` as AO matrices plus the second-order strain CPHF, and the frozen-kernel Jet builds those three for cartesian directions only — the original gap was found by a compliance review**), Grüneisen, cubic FC, **the APT field-difference fallback** (the analytic route covers closed shell, zero field and non-NN only; for open shell / finite field / `--nn` the production path is `vibrational::apt_from_field_gradients` — "APT complete" is true only of the analytic route), ~~β~~ (**retired in analytic production β** — `static_hyperpolarizability` routes internally to the symmetric 2n+1 (3 solves) whenever `analytic_beta_applies`. The move in production values is exactly the FD side's O(h²) truncation (water β_zzz 1.2e-5, H2S 3.7e-5, CLI water 4.9e-6, step-halving ratio 4.00 on all three fixtures). Kleinman asymmetry fell to 1.7e-16. The FD route is kept as a fallback and cross gate, and second-order response gate (c)'s reference was repointed at it), ALPB/CPCM Hessian, ~~the 14 NN adjoint classes~~ (**8 of 14 retired, design §11 (analytic NN parameter adjoints)** — `nn::adjoint_analytic` produces `∂E/∂Δp|_P` in closed form from one converged SCF for `h0_selfenergy`, `h0_selfenergy_cn`, `hubbard_derivs`, `repulsion_alpha`, `repulsion_zeff`, `increment`, `aes_dipole_scale`, `spin_scale`, all mechanism A. The route reuses the geometry gradient's own adjoint buffers (`shell_level_adjoint`, `denergy_dalpha`/`denergy_dzeff`, `aes_atomic_multipole_dipole_scale_adjoint`) with `∂/∂R` replaced by `∂/∂p`, and where the energy is exactly linear in the parameter vector (`γ3`, the spin coupling) it evaluates the production energy functional at `∂(vector)/∂p` — exact for a linear form, with the linearity certified by Euler's identity in its own test. Measured on water plus a methyl-radical doublet: ≤1.02e-7 relative against the step-halving arbitrated central difference, ratios 3.83–4.15, every class resolvably non-zero; `increment` — exact by construction — shows the same 1.4e-8…6.0e-8 spread, which locates the residual in the reference. `param_fit::finite_difference_gradient` is reused as the analytic NN parameter adjoints cross gate (`tests/nn_parameter_adjoint.rs`, 1.1e-14…6.5e-8 on five per-element arrays), never deleted, per §15(a) — **`param_fit` itself is still FD in production** (it differentiates a dataset loss w.r.t. arbitrary TSV entries, most of which no NN class covers; that remains its own Class-B entry). `Δp = 0` bit-identity re-gated through the new entry point. **Remaining: 6 classes.** `hubbard`, `shell_hubbard`, `fock_cscale` are mechanism A but reach the energy through the second-order `γ2` / third-order `τ` / MFX-exchange kernels, whose parameter adjoints are not published on the converged state — `∂γ/∂η` exists (`gxtb_effective_coulomb_gamma_deriv_eta_i`) and `η ∝ U`, so the `γ2` and `τ` legs are reachable, but the MFX-γ leg needs a new `∂γ_MFX/∂U` kernel. `qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi` (mechanism B) need `−Tr(W ∂S/∂p)` plus the EEQ / q-vSZP chains in the assembly layer, and `acp_projector_exponent` (mechanism C) needs `∂H_op/∂p`; **design §1 (the parameter-direction Jet seed)'s `ParameterJetSeed` overlay into `GxtbParameterView` has not landed** — `jet::seed::Direction::Param` is still a typed refusal — so the Jet route those four would take does not yet exist. All six stay on `nn::adjoint`'s exact full-SCF difference, and `nn::analytic_class` refuses them by name), param_fit — design §4/§5/§7/§11.
- **Class C (kept deliberately)**: verification oracles, frozen phonons, `--hessian-numerical`, the standalone-OFX fallback.
- **A known unreachable value/derivative mismatch (the generic q-vSZP value path, recorded only)**: the q-vSZP CN channel's value path branches to a constant at shifted ≤ 0 while the hand-written derivative branches at shifted ≤ 1e-14 — so in the 1e-14-wide window (0, 1e-14] the Jet returns a finite (huge) smooth derivative where the hand-written one returns zero. It is unreachable for physical CN ≥ 0; both files carry a note and the gates avoid the window.
- **Completed**: APT dμ/dR (4 analytic parts, field-FD cross check 3.76e-6), converse NMR (H0 anisotropy strain virial), the shape-descriptor gradient, the axis-parallel FD dead code → typed refusal plus a rotational-covariance gate).
- **Casida (full-TDDFT / `--td-full` = `TdMethod::Rpa`) coverage map, recorded** (status, not a delivery): energies TDA+RPA shipped (molecular closed-shell); gradients TDA+RPA shipped for closed-shell singlet and triplet molecules (`response::gradient`) plus UHF-TDA molecules — UHF-RPA gradient refused by name, periodic gradients refused (`--td-state` molecular-only; periodic TD reports energies + velocity-gauge `f_vel`). The analytic excited-state hessian (`response::excited_hessian`, an earlier change/27) is TDA lowest-singlet molecules only: the RPA Hessian needs the paired `(A−B)(A+B)` geometry response of both `X` and `Y` (theory §20.6 follow-up; `td1_scope` stage "the excited-state Hessian RPA"), the triplet Hessian the triplet arm of `operator_geometry_derivative` ("the excited-state Hessian triplet"), open shells per-spin CPHF legs, higher roots `IndefiniteStrategy::Minres`, periodic cells the finite-`q` kernel + periodic frozen-kernel Jet ("the excited-state Hessian periodic"). Frequencies and Herzberg–Teller inherit the TDA scope. No CLI/API surface exposes any excited-state Hessian yet (library-only). Forward plan: molecular RPA-singlet Hessian (paired XY response + B-geometry terms, gated by FD of the shipped RPA gradient) with `--td-hessian` on CLI/Python/features; PBC stays the typed finite-q excited states refusal through the same flag.

### 5. External parameter provenance (CPCM-X, recorded )

The CPCM-X reference implementation is at `reference/cpcmx/`
(grimme-lab/CPCM-X v1.1.0, **LGPL-3.0-or-later**, which GPLv3 may absorb — the
same route by which the ALPB tables were transcribed from xtb). It was obtained
to transcribe the non-electrostatic half of CPCM-X, which is two pieces, not
one: the COSMO-RS restoring free energy (`src/cpcmx/{crs,sac,profile,sigma_av,bonding}.f90`)
**and an SMD-style CDS term** (`src/cpcmx/smd.f90`).

**The constants are fitted to GFN2-xTB, not to g-xTB, and this is provisional.**
`src/cpcmx/initialize.f90:322` (`load_param`) carries internal parameters for
the method `"xtb"` alone — `xtb_water` / `xtb_other` for the COSMO-RS side and
`xtb_water_smd` (41 entries) / `xtb_other_smd` (58 entries) for the **SMD/CDS**
side — and every other method is `fatal_error("No internal parameter files
for ...")`. No g-xTB-fitted set ships. When this lands, the transfer must be
stated where a user will meet it: the module doc, the CLI help, `docs/`, and the
report output itself, marked `[experimental]`, with the `param_fit` refit path
left open. A number that came from another method looks exactly like a number
that was fitted to this one once it is in a TSV.

`DB/gtb/` ships 92 solvent COSMO surfaces generated with the standalone `gtb`
program (`src/cpcmx/qc_calc.f90:134` shells out to it), so the solvent
sigma-profiles can be g-xTB-consistent while the fitted constants are not —
the two halves of the provenance differ and should be reported separately.

Gate policy, chosen so a model-transfer error cannot be mistaken for an
implementation defect: the identities are hard gates (sigma-profile area and
charge conservation, the SAC self-consistency residual, the symmetry of the
hydrogen-bonding term, the ideal-mixing limit), while absolute Delta-G
comparisons against experiment or against xtb are reported and not gated.

#### 5.1 Addendum: the full model landed, in two modes

**Both halves of CPCM-X are now in the total energy, with analytic gradient
and Hessian, molecular, closed and open shell**, on the three surfaces
(`--cpcmx SOLVENT [--cpcmx-mode …]`, `gxtb_rs.calculate(cpcmx=, cpcmx_mode=)` and
the Hessian/frequency functions, `GxTB(cpcmx=, cpcmx_mode=)`).

* `post-scf` is the reference method: the SCF holds the conductor-limit core
  (`ε = 1e30`, `f = 1` exactly) and `solvation::cpcmx_post` adds
  `ΔG_res + ΔG_cc + ΔG_smd + ΔG_ss + ΔG_shift − ηRT + ω·N_ear` on the converged
  charges, with `dq/dR` (3N first-order CPSCF legs) in the gradient and, in
  the Hessian, `Σ_A v_A d²q_A/dR²` by the `(R, R, λ)` 2n+1 route (same day, a fixed shell potential `λ Σ_A v_A q_A` as the third
  perturbation (`PerturbationKind::ShellPotential`,
  `PerturbationId::ShellPotential`), one extra first-order solve `U^λ`, the
  frozen tuple from the cubic-force density-Jet functional on
  `(R_a, R_b, ∅)` with densities `(P^a, P^b, P^λ)` plus the λ-term's own
  overlap pieces (`triple_frozen_directions`). The pairwise second-order
  route (`3N(3N+1)/2` pair solves) is kept as the cross gate
  (`the_2n1_route_reproduces_the_pair_response_route`) and as the open-shell
  route (the unrestricted 2n+1 assembly accepts field tuples only, the open-shell frozen-kernel engine).
* `scf` (the default) is a **variational variant that the reference does not
  have**: `∂G_res/∂q` enters the SCF charge potential
  (`solvation::restoring_charge`, reverse-mode through the geometry-only
  linear maps `σ = M q`, `σ̄ = L M q`, so the per-cycle cost does not grow
  with the atom count), and `∂²G_res/∂q²` is supplied to the CPSCF kernel
  through `SolvationState::charge_kernel_action` — the shared solvation
  kernel used to obtain `K·δq` as `charge_potential(δq)`, which is exact only
  for a quadratic form. `docs/solvation.md` §0 states the difference; the two
  modes ship side by side so it can be measured.

Files transcribed into `data/parameters/solvation/cosmors/` for the SMD/CDS
term of every solvent (by `tools/import_numsa_smd.py`, which fits nothing):

| file | source | licence | unit |
|---|---|---|---|
| `smd_radii.tsv` | `numsa/src/numsa/data.f90:146` `vdw_rad_smd(88)`, the Å literals before `aatoau` | LGPL-3.0-or-later | Å; missing entries are upstream's 2.000 stub |
| `smd_descriptors.tsv` | `numsa/src/smd/init.f90` `init_smd_ot` call sites | LGPL-3.0-or-later | `n alpha beta gamma arom fclbr` |
| `smd_gtb_other.dat` | `cpcmx/DB/gtb/smd_ot`, verbatim (a provenance header prepended) | LGPL-3.0-or-later | cal/(mol Å²), Å |
| `smd_xtb_other.dat` | `cpcmx/DB/xtb/smd_ot`, verbatim (a provenance header prepended) | LGPL-3.0-or-later | as above |

Conventions copied from the reference driver, not unit slips: the SMD probe is
**0.4 bohr** (`cpcmx/app/main.f90:607` passes it unconverted into numsa, whose
`rad`/`probe` are bohr — `numsa/src/numsa/surface.f90:121`); the oxygen radius
increment `1.8·(0.43 − α)` is added in bohr (`cpcmx/src/cpcmx/smd.f90:98-101`);
the SMD SASA grid is numsa's `grid_size(8)` = 110 points. The report path
(`non_electrostatic_free_energy`) now uses the same probe and grid, so the
report and the total agree on the CDS term (`smd_complete` twin gate).

**Defects found and closed in this change**: the
wave-39 `geometry_dependent_energy` divided `ΔG_cc` by 627.509 although the
reference stores it in Hartree (`crs.f90:46`, `cpxcalc.f90:104`) — invisible to
every derivative gate, which differentiate the functional against itself, and
caught only by the report cross-gate `the_post_scf_non_electrostatic_energy_reproduces_the_report`;
the first draft of the full model omitted `ΔG_shift` and spelled the gas
constant differently from the transcription; `charge_potential` carried an
`expect`; a finite magnetic field would have returned before the post-SCF
legs (now refused by name). Provenance: recorded.

### 6. Lessons (to prevent recurrence;)

- **"No fitted parameter exists" and "no derivable substitute exists" are different claims, and the second one has to be measured.** g-xTB carries no spin-orbit constant, and the first instinct was to refuse outright; the project's actual rule — the CPCM-X precedent — is to ship a transplanted constant with its provenance rather than withhold the capability. So a derivable substitute was built: screened-hydrogenic `ζ` with `Z_eff` from Slater's rules, every step citable, nothing recited from memory. Then the gate that tested the one property claimed for it — that `Z_eff⁴/n³` reproduces the growth down a group — Failed: F 22.073 meV against Cl 12.385 meV, decreasing. The cause is physical and is the durable part: Slater's `Z_eff` is a VALENCE-region screening while `ζ ∝ ⟨1/r³⟩` is CORE-dominated, so `Z_eff` crawls (5.20, 6.10, 7.6) while `n³` sprints (8, 27, 64). That is why published SOC parameters are a separately fitted table and not a rule. Three lessons in one: gate the accuracy claim and not just the arithmetic; when a derivation fails, the reason is the deliverable and belongs in the record; and keep the failure as an asserted falsifier, because a rejection that is only a comment will be undone by the next person who thinks it looks like an oversight.
- **Split a borrowed constant from the algebra it multiplies, and gate the algebra first.** `H_SO = Σ ζ_{A,l} L⃗·S⃗` has a radial half that is a transplanted number and an angular half that is fixed algebra, and they have completely different standing. Gating `L⃗·S⃗` alone — Landé eigenvalues, degeneracies, the level-spacing ratios, `[L·S, J²] = [L·S, J_z] = 0`, the `su(2)` algebra — costs nothing and buys two things: a later change of `ζ` scales every result without invalidating a single derivation, and a reader can tell at a glance which half is physics. The corollary is the trap: every one of those statements is invariant under a unitary change of basis inside a shell, so an ordering or phase error is invisible to all of them and corrupts only the coupling to other atoms. It took a gate built against the production integrals — `L⃗` generates rotations, so a rotated molecule's overlap must be `Dᴴ S D` — to catch it (5.595e-1), and even that gate first passed vacuously on the d block because a single d centre makes it an on-site overlap proportional to the identity. Two fixes, both measurements: a second d atom, and running both rotation senses side by side so the convention is read off the crate rather than assumed.
- **A symmetry-broken state can be a saddle outside its own symmetry sector, and an unconstrained SCF will find that out for you.** design §9.3's commensurate lab-frame spiral was blocked for a wave on exactly this: seeded with the right texture, the spinor SCF at `q_s = b₁/4` slid out and converged 2131 cycles later to a different, lower state (generalized-translation residual 9.488e-1, i.e. 99.96% of the moment gone, and the transverse density collapsed to 9.2e-3). The energy it reported was real — it was just not `E(q_s)`. The fix is not a better guess or tighter damping but a projector: the spiral's symmetry is the generalized translation `Π_T ⊗ U(q_s·T)`, the energy is invariant under it, so the Reynolds average over that finite group projects onto the sector and the constrained SCF converges to the constrained stationary point — 3.916e-16 residual in 37 cycles. Rule: when a state is defined by a symmetry, constrain the iteration to that symmetry rather than hoping the basin holds it, and keep the unconstrained route so the escape stays measured.
- **A gate on a winding is blind to a constant offset, and a sign error hides exactly there.** Wannier charge centres had six gates — two independent routes to the Chern number agreeing on a whole five-filling staircase, gauge invariance at 1.1e-16, mesh independence, an eigenphase-sum identity, non-vacuity both ways — and every one of them passed with the Wannier centres at `−x` instead of `+x`. They all test a winding, and a winding does not change when every centre is reflected. The gate that found it measured the σ-bonding centre of an H₂ crystal against the bond midpoint, a position the fixture fixes and the code cannot know: 1.077e-1 off before, 4.857e-17 after. Rule: when a quantity has both a topological invariant and an absolute value, gate the absolute value too — the invariant will not tell you.
- **When two routes to one integer disagree only in sign, derive the convention instead of flipping it.** The WCC winding read `+1` where the certified plaquette sum read `−1` at every one of five fillings. Flipping a sign until a test passes is how a convention error becomes permanent. Two derivations settled it: the link product is `e^{−iγ}`, so a centre is minus the argument of the Wilson determinant (and `berry.rs`'s opposite-looking polarization sign is just the electron's charge, since a polarization is a charge-weighted position); and lattice Stokes telescopes the plaquette sum to a backward difference of that argument, which is a forward difference of the centres. With both derived, the Chern number is the plain forward winding — the textbook statement — and the agreement is an identity rather than a fit.
- **A band-diagonal quantity is basis-dependent inside a degenerate multiplet, and a symmetry gate is what exposes it.** The CRTA transport distribution was first written as `Σ_n v_{nα} v_{nβ}` — the textbook expression, correct for every simple band. Inside a degenerate multiplet the eigenvectors are an arbitrary basis of the degenerate subspace, so the band-diagonal velocity there is whatever the diagonalizer happened to return, and the sum is not an observable. The invariant is `tr_D(V_α V_β)`, which is also what a δ-function in energy actually integrates, since it cannot tell the members of a multiplet apart. Nothing in a chain fixture could see the difference (no degeneracies), and the Wiedemann–Franz and Mott gates both passed with the wrong expression. The `O_h` isotropy gate measured 0.9% anisotropy where the point group forbids any, and the trace took it to 3.4e-14. Rule: when a quantity is summed over bands, ask whether it survives a unitary mixing within a degenerate block — and keep at least one fixture whose symmetry group forbids the answer you would otherwise get.
- **A gate the design notes asks for can be unreachable because of the basis, and the accurate move is to measure what is there and say so.** design §18.2 (band-derived quantities) asks for "the free-electron limit on a large empty box" (`m* → 1`). g-xTB has a minimal atomic basis, so emptying the cell approaches isolated atoms, not an empty lattice: the inter-cell overlap decays, the band flattens and `m*` diverges. Measured, 0.99994 → 0.55322 in curvature as an H chain goes 2.9 → 4.4 bohr. Forcing that gate green would have meant tuning a box size until a coincidence appeared — and one did appear (`m* = 1.0001` at 2.9 bohr), which is exactly the trap. What replaced it are two statements a minimal basis can be held to and both are asserted: the `O_h` identity that a cubic cell gives an isotropic mass tensor for a non-degenerate band at `Γ` (9.707e-13), and the falsifiable direction that emptying the cell makes the band heavier. A gate is a claim about the code; when it is really a claim about the basis, say which.
- **A containment gate is blind to every term that vanishes on its own fixture.** The open-shell field stack of the periodic open-shell response passed containment at `2.460e-18` (`ε∞`) and `7.084e-10` (polar `Z*`) while consuming a CLOSED-SHELL `F_R` column set, because the spin-dependent part of `∂F^s/∂R` — the per-spin direct exchange at `P_s`, and the spin-polarization channel linear in `m = Tr_sh((P_α − P_β) S)` — is identically zero at `P_α = P_β`. Only the non-vacuous open-shell oracle saw it, at `5.624e-3 e`. When a containment gate and an absolute gate disagree, the containment gate is the one that proves nothing: read its residual as a bound on the terms that survive the containment limit, never on the ones that die in it. The corollary is a search rule that worked: a defect that must vanish at `α = β` lives in whatever carries a spin asymmetry, and the first place to look is whether an unrestricted assembly is reusing a restricted building block — here a `pub` type from the sibling module, which compiled and ran and was simply the wrong object.
- **A "non-vacuity" assertion can assert bad physics.** The spin selector of the quantum Hall driver was gated by "the `alpha` and `beta` channels must produce different Chern numbers", which failed — correctly. A Chern number is a TOPOLOGICAL invariant: two Hamiltonians connected by a deformation that does not close a gap carry the same one, and the spin-polarization potential separating the two channels of the H₃ doublet moves every band (the magnetic band gaps differ; the band energies differ by 2.434e-1 Eh) without closing anything. The integers coinciding is the expected answer. The gate now measures the bands, which is where the two channels genuinely differ, and records the integers' agreement as an observation rather than asserting it in either direction. Rule: before asserting that two numbers differ, ask what class of object each one is — an invariant is allowed to be invariant.
- **A Peierls phase is a function of the displacement, so a real-space block must be labelled by its own translation and not by its torus representative.** The first crystal bridge for the magnetic supercell took the raw cell-major `H(T)` family, in which a `[3,1,1]` torus stores the `−a₁` hopping in the `+2a₁` block. Folding that into a flux gives the bond the wrong enclosed area — a wrong field, with nothing downstream to notice, because the spectrum stays Hermitian and the Chern numbers stay integers. The fix is to take `BlochImages` (the minimum-image family, which relabels per AO pair and splits an exact tie in half, so at `N = 2` the `±a₁` halves carry opposite phases and Hermiticity survives), and to refuse outright a torus with a single cell along an in-plane axis, where every image folds onto `T = 0` and the flux would come out silently zero.
- **"Periodic in the flux quantum" is a statement about the elementary plaquette, not about the unit cell.** design §8.8 gate 2 says the spectrum at `p/q` equals the spectrum at `p/q + 1`. On the certified checkerboard — whose sublattice sits at a half-integer `x` offset, so the smallest loop of the hopping graph encloses half the cell — that is false by 1.6e-1 Eh, and the true period is 2 (measured to 8.4e-15). The gate was first written on that fixture and failed; the failure was the fixture, not the builder. Both statements are now gated: period 1 on a model whose sublattice sits at the cell origin, and period 2 on the half-cell one, which is what makes the first non-vacuous.
- **A Wilson-loop reference converges as `O(1/N²)`, so a clean Richardson ladder in the step proves nothing about the string length.** The open-shell `Z*` oracle at `N = 3` disagreed with the `d/dk` route by 2.243e-3 e with a displacement-step ratio of 4.2442 — textbook `O(h²)`, and entirely beside the point. `dfpt::field`'s own restricted gate already records the same thing ("a direct comparison at any affordable `N` measures the reference's discretization") and extrapolates in `N`; the open-shell gate now does too. Two ladders, two arbitrations: the step ratio into `[3.5, 4.5]`, and the `1/N²` scaling asserted before its limit is fitted.
- **The step at which a finite-difference oracle is arbitrated is the step where the signal is, not the smallest one available.** The same `Z*` oracle at `h = 0.02` bohr — the step the restricted route uses — measured a Richardson ratio of 0.4545: the two endpoints of the difference were closer together than the SCF's own stopping noise. Raising the ladder to `h = 0.16` put it at 4.2442. design §8.2 records the identical lesson for the finite-`B` magnetizability oracle; it is now recorded twice because it cost a full expensive run both times.
- **Two SCFs that reach the same fixed point by different routes stop at different points, and a "containment" gate is only as tight as that difference.** The unrestricted PBC field response, run on a closed-shell cell converged with `force_unrestricted`, reproduces the restricted `ε∞` to 2.46e-18 relative — but its `Z*` on a polar chain differed by 1.115e-6 at the production SCF tolerances (energy 1e-6, density 2e-5, residual 1e-5). Tightening the SCF to 1e-12/1e-10/1e-10 moved it to 7.084e-10, and the two SCFs' own converged densities differ by 7.395e-11 — i.e. the containment residual is the input difference, amplified by about ten. The gate now measures `max |P − (Pα+Pβ)|` and bounds the output difference by it, instead of carrying a tolerance nobody can justify.

- Silent divergence and NaN pass-through in iterative solvers → a general-point probe is mandatory, in the `!(x <= tol)` form.
- The blind spot of gating at a single parameter point (replication = 1, ±1 phases only) → at least two points, and a complex phase, are mandatory.
- The inversion-symmetry trap (charge flow vanishes in an ideal crystal) → use a distorted fixture plus a non-vacuity assert.
- The domain of a "free parameter" (an identity on the lattice does not extend off it; D^NA is the limit of D^DD) → a fix that changes the convention on one side only must be checked for continuity and limits.
- `total_cmp(...).is_lt()` does not latch NaN for a minimum (it does for a maximum).
- perl/Python patch accidents with `\` line continuation, backticks and trailing `\`.
- A scanner that finds a "call shape" by text search also finds the same string in **doc-comment prose** and in a **`fn` definition's signature** (`error.rs`'s `not_implemented(` audit misread `strain_response.rs`'s doc comment and `fn sector_not_implemented(` as calls, so the parenthesis balance ran off the end of the construct and reported an unrelated `"{:?}"` as a stage). Walk back to the start of the identifier, reject matches inside a `//` line or preceded by the token `fn`, and **pin both shapes in the scanner's own self-test**.
- When quoting a refusal message, **take the sector name and the stage name from the same single message** (two different refusals naming the same stage is routine, and mixing them leads to naming the wrong uncovered sector).
- A bisect moves **one** thing at a time, and the build environment counts as one thing. Strict bit-parity is judged on Linux only; a failure on Windows is a libm difference, not a regression.
- **One expression, one metric.** The SCF converges against the regularized overlap `S = S_raw + 1e-8·I`; raw moment integrals do not carry the shift. Molecular multipoles's first cut took its moments from the raw integrals and its net charge from `Tr(P·S)`, and five of eight tests went red by numbers that were all the same constant in disguise — `1.000e-8` exactly on the rank-0 identity, `N_el × 1e-8` on covariance. The fix was not a tolerance: take every quantity in one metric, report the leak the other metric would introduce, and derive the cross-route bounds from it. Two facts fell out that a tolerance would have hidden: the leak is 6.79e-8 e on water, and `Σ Z_ref − N = −4.98e-11` because the parameter tables' reference populations do not sum to an integer. A round number in a residual is a constant you have not named yet.
- **A rigid-body / acoustic subspace is identified by projection, never by a magnitude cut.** The molecular side already knew this (`RigidBodyTreatment` removes the subspace before the diagonalization, so the zeros are exact rather than "small"), but the periodic thermodynamics route was written with a `|ω| < floor` cut and the first real fixture produced an acoustic branch at **−43.9 cm⁻¹**. The failure mode is asymmetric and that is what makes it dangerous: a cut tight enough to be safe silently keeps three spurious near-zero modes with enormous entropy, and a cut wide enough to catch them silently eats the soft mode that was the reason for running the calculation. The projection needs the eigenvectors, which is a reason to expose them wherever a spectrum is exposed.
- **A derivative gate is blind to a transcription error in the functional it differentiates.** The wave-39 restoring free energy divided `ΔG_cc` by 627.509 (the reference keeps it in Hartree); its gradient and Hessian gates passed at Richardson ratio 4.00 because they compare the Jet against differences of the same Jet, and the charge-space gates passed for the same reason. What caught it was an audit reading the reference line, and what pins it now is a cross-gate against the ALREADY-GATED assembly of the same quantity (the report path, and the SCF state against the Jet functional at order zero). Rule: a new assembly of an existing quantity gets a cross-gate against the old one before its own derivative gates are trusted.
- **A test helper that rebuilds a `Molecule` drops the multiplicity and the cell.** `Molecule::new(atoms, charge)` carries neither, so a displaced OPEN-SHELL geometry rebuilt through it is silently computed as a closed shell. The symptom is a perfect impostor: on three separate open-shell fixtures (OH, distorted CH₃, Li₃) the central difference of the energy was Richardson-clean at ratio 4.0000 and disagreed with the analytic force by 26–44 %, while water — multiplicity 1, hence unaffected — agreed at 1.2e-11. It reads exactly like a production defect in the open-shell gradient, and it is not one; the crate's own `metallic_gradient.rs` gate, which builds its displaced geometries correctly, was passing the whole time. **Richardson arbitration cannot see this**: the wrong states form a perfectly smooth family of their own. The tell was the contrast — one fixture agreeing to 1e-11 while three disagree by tens of percent is a property of the fixtures, not of the derivative.
- **A finite difference on a system with several SCF solutions measures whichever branch the displaced points land on.** Separate from the above and also observed here: the OH radical's smeared SCF put the `±h` points on a different solution from the reference geometry, giving a smooth, Richardson-clean reference for a function that is not the one being differentiated. The defence is a fixture with one solution (the plan already records the `NO(²Π)` version of this for `β`), not a tighter tolerance.
- **`dA/dR ≠ dE/dR` is the measurement that makes a metallic gate non-vacuous, not an error.** On Li₃ at 3000 K the analytic force matches `dA/dR` to 2.5e-12 and misses `dE/dR` by 1.0e-3; on water at 3000 K the two references agree with each other because the gap makes `S_el` vanish (measured −6.7e-19). The size of that miss is the measure of how metallic the fixture is: a fixture where the two coincide cannot distinguish a correct Fermi-weighted `W` from the aufbau one.
- **An aufbau propagator is a silent wrong answer on a smeared state, and it was systemic.** `OccVirtResponsePropagator::from_converged_restricted` and `UcphfSystem::from_converged` synthesise `f = f_max` below the electron count at every temperature, so `--etemp` combined with any route built on one returns the cold response under an analytic label. The analytic Hessian was fixed by implementing the occupation channel (`hessian::metallic`); nine other production call sites are behind one shared guard.
- **A census whose scope is a hand-written list measures the list, not the tree.** The first census for that guard carried four `include_str!` paths and asserted a call-site count per file, and its own doc claimed that "adding a new unguarded route is visible". It was not: an audit and a compliance review independently found four production routes (the static polarizability, the TD excitation spectrum, the second-order field response, the strain density response) that had never been guarded at all — none of them was on the list, so the census stayed green. The sharpest symptom is worth remembering because it was visible from the outside all along: β refused at `kT > 0` while its own lower-order parent α answered. **Scan for the thing that creates the hazard** — here the constructor call — **walk the tree, and require an exemption to carry a reason and to still match a real call site.** `error::SOURCES` had already learned this and the census had cited it as its model while omitting the walking half.
- **A guard call being present is not proof that it fires.** A call placed after the propagator is built, or on a branch the entry point does not take, satisfies any source scan. The routes are therefore also checked by being called on a smeared state and required to refuse, with a non-vacuity leg showing the same calls still answer at integer filling.
- **An eigenvector's sign is not a number the code chooses, and "regenerate the golden" only moves the failure to the other platform.** `--molden`, `--orbitals-save` and `--response-save` all print MO coefficients, and LAPACK's sign for a non-degenerate eigenvector is an artefact of the arithmetic: measured on water, the same coefficient comes out `+8.5295719819140503e-1` under Linux and `-8.5295719819140525e-1` under MSVC, magnitudes agreeing to fifteen digits. Regenerating the goldens on Windows turned the Windows run green and the Linux run red — and Linux is the run that judges strict bit-parity. The fix is a deterministic gauge at the one choke point where eigenvectors leave the solver (`scf::fix_eigenvector_phase`: largest-magnitude coefficient positive, ties broken by lowest index). That this cannot change any physics is exact rather than approximate — `P = C f Cᴴ` gives `(−c_i)(−c_j) = c_i c_j`, so `P` is unchanged exactly and with it the Fock, every energy term and the SCF iteration path — but it was measured before being believed: strict bit-parity 5/5, and then the Linux-generated goldens pass unchanged on Windows, which is the cross-platform property that was missing all along. What the convention does not fix is a degenerate subspace, which is fixed only up to a rotation; that limit is written in the function's doc instead of being implied away.
- **A gate that truncates its own failure report makes the next run mandatory.** `check.sh`'s nextest branch piped its failures through `grep -A 4 | head -60`, and a four-failure run printed three — the fourth was past line 60, and the raw log lived only in a shell variable that died with the script. The same shape had already hidden two of five behind a `tail -60` in the wrapper. The cost is not cosmetic: recovering a single test name cost a two-hour re-run of information the gate had already computed. Fixed by writing the raw log to a file before summarising, and by printing nextest's own `FAIL [` roster — one line per failure, so it cannot be truncated by a bound chosen for readability.
- **A route that changes only the summation order still needs a gate of its own, and the gate is what finds the mistakes that are not summation order.** The streamed gradient (response caching and streaming(iv)) was designed to differ from the materialized one at round-off only, and its first eight-family pass came back at 6.9e-5 relative — not round-off. The cause was a wrong input, not a wrong contraction: the anisotropy builder takes the q-vSZP basis CN derivatives in `build_generated_cycle` and had been handed the general erf-CN derivatives in the streamed pass. Nothing about the sink was wrong; a `≤1e-12` parity gate against the materialized route is what made the difference between "agrees to round-off" and "agrees to five digits" visible, and the fix was found by reading the two call sites side by side. Two sub-lessons: (i) when a family is rebuilt post-hoc, the inputs must be taken from the same place the SCC build took them (here `coordination.basis_derivatives`, not `coordination.derivatives`), and the parity gate is the only thing that checks that; (ii) measure before building — the `DIAG_RSS` laps turned "16 families' worth" into a named list (`∂S`, `∂S̃`, `∂H0` at 152 MiB each; MFX-γ and BOCORR at 152 MiB each because they were stored AO-EXPANDED from shell/atom kernels; the ACP rows), which is what decided that all eight had to go and that `∂S̃` need not be built at all for a periodic gradient.
- **A derived-quantity surface that builds its own input silently inherits whichever route it happened to call, and "closed-form algebra" in the module header is a claim about the algebra, not about the input.** `elastic::moduli`'s header said "no SCF, no response solve, no finite difference", which is true of `derived_moduli` and false of `elastic_moduli_report`, the entry point every surface calls: it ran `elastic_constants`, the 12-SCF finite-difference cross gate, while `--elastic` and `--christoffel` had been on the analytic `2n+1` tensor for a whole track. One `--elastic --elastic-moduli` command line therefore printed `C44 = +1.198` GPa and, four lines later, a Born stability verdict built on `B44 = -11.542` GPa. Nothing was wrong with either tensor and the identity relating them was already gated; what was missing was that the derived surface picked a route at all. The rule: a report that computes its own input names the route it took, in the returned struct and in the printed lines, and a sibling surface that takes a different route by default is a defect even when both are correct objects.
- **The position operator is the one quantity where "report it anyway" is worse than refusing, and the giveaway is that the same physical system in two descriptions gives two numbers.** `CalculationResult::dipole` filled `Sum q_A r_A` for a periodic cell. Translating one basis atom by a lattice vector is the same crystal: the energy agreed to all twelve printed digits and the stress to every digit, while the printed `dipole_au` went from `8.460008` to `4.884388` a.u. The crate had already taken the correct position twice (the periodic TD zeroes the length-gauge moments and reports the velocity gauge; `magnetic::ecd` refuses a cell because "a rotatory strength built on a zeroed moment would be a silent zero"), and the ground-state report was simply never revisited. The test that finds this class of defect is not a tolerance against a reference — it is running the same system in two equivalent descriptions and requiring the reported property to agree.
- **A normative sentence about what a flag cannot reach ages badly, because flags move and sentences do not.** design §12 (the heavy-gate backlog) entry 3 recorded that `--kpoints` does not reach the Gamma-only stress path, and three finished features were therefore described as having "no result on a real crystal". `--kpoints` replaces the molecule with the explicit BvK supercell before any property driver runs, so it reaches every one of them; the measurement took two commands and inverted the sign of the pressure (`+25.480301` GPa at Gamma, `-1.872635` GPa at `2 2 2`). A claim of the form "X cannot be done" in a normative document carries the run that established it, or it is re-measured before it is quoted.

## Historical implementation audits

These records describe earlier working-tree snapshots. Their present-tense
statements and unfinished tasks are historical, not the current feature
inventory. Use [scope](guide.md#notes-scope-validation-and-conventions), [known issues](guide.md#known-numerical-test-failures) and
[the API matrix](interfaces.md#api-reference-every-feature-on-all-three-surfaces) for present behavior. Numerical evidence and audit
boundaries are retained here; a source census is not a full test pass.


<a id="numerical-derivative-audit"></a>

<a id="audit-numerical-derivative-audit-v042-incomplete"></a>

### Numerical derivative audit (v0.4.2, incomplete)

Source/call-site audit updated. A finite-difference symbol or comment
alone does not establish that a production route uses it. This record does
not replace numerical validation or certify all features.

| Location | Current routing | Action |
|---|---|---|
| `hessian/periodic/frozen_row.rs` | Default EEQ ACP/H0/AES production now uses analytic image product rules / Cartesian Taylor jets. Outer differences remain for general basis-charge/derivative overrides and as references | Default sector gates passed; fixed-charge extension and integrated regression underway. Iterated basis-charge response remains outstanding |
| `hessian/fock_geometry.rs` periodic AES | Analytic by default; `DIAG_PERIODIC_AES_FR_FD` explicitly selects the retired difference reference | Retain reference; do not count as default production FD |
| `hessian/moment.rs` `aes_component_potential_adjoint` | Difference used only by the old streaming wrapper, whose callers are tests; production calls `aes_frozen_density_hessian_analytic` | Label the old wrapper accurately; preserve an independent oracle |
| `hessian/frozen.rs` AES unit-component evaluations | Exact bilinear coefficient extraction, no displaced parameter or quotient by a step | Analytic algebra, not numerical differentiation |
| `hessian/frozen_total.rs` implicit solvation | ALPB and CPCM both call the analytic Jet/charge chain; nearby old FD comment is stale | Correct the comment; avoid incorrectly reopening a closed derivative gap |
| `phonon/gruneisen.rs` | Production differences force constants at three cell volumes | Needs mixed Cartesian/strain derivatives and mode/degeneracy treatment; remains outstanding |
| `elastic/third_order.rs` | Third-order analytic route exists; explicit stress-difference route retained. Fourth-order route differences stresses | Fourth-order analytic strain response remains outstanding |
| `elastic/piezo.rs`, `piezo_higher.rs` | Production strain differences, labeled in provenance | Remain outstanding |
| `nn/adjoint.rs` | Scalar-loss central-difference reference/fallback; `TrainOptions::gradient_routes` selects analytic energy and supported fixed-parameter force columns | Correct stale module documentation; do not describe all NN training as FD |
| `param_fit.rs` | General TSV parameter fitting still differentiates loss by central differences | Separate from NN analytic parameter derivatives; remains outstanding |

The full geometry-dependent NN force-loss chain is a separate issue from
whether the existing parameter derivatives are analytic. See
[NN training](nn-xtb.md#nn-xtb-training).

Acceptance for replacing a periodic row: nonzero periodic-image contribution,
closed/open-shell total-density cases, two or more reference step sizes,
symmetry and translational sum rule, and thread reproducibility. Tolerances
must be fixed before running the new comparison. Provenance changes only
when the production call site actually switches to a validated analytic path.

<a id="working-tree-transition"></a>

<a id="audit-session-status--uncommitted-working-tree"></a>

### Earlier working-tree transition

<a id="audit-how-to-build--verify"></a>

#### How to build / verify (Linux)

```sh
cargo build                      # lib + CLI binary  — GREEN
cargo check --tests              # test targets compile — GREEN
cargo check --features python    # PyO3 surface — GREEN
cargo test --lib features::      # registry/README/,.pyi agreement — 12/12
cargo test --test cli_commands   # CLI command layer — 5/5
cargo test --test stability      # design §17 integration — 12/12 (+1 ignored)
```

<a id="audit-what-is-in-this-tree-all-verified-unless-noted"></a>

#### What is in this tree (all verified unless noted)

<a id="audit-committed-in-the-recorded-stage"></a>

##### Committed in the recorded stage
- `56c8f36` SD finite-field oracle + SD/PSO operator gates.
- `7580a13` PBC NMR = typed deferral converse-NMR deferral on all surfaces.

<a id="audit-working-tree-uncommitted"></a>

##### Working tree (uncommitted)
1. **The excited-state Hessian RPA-singlet Hessian** — paired `(A−B)(A+B)` XY response
   (`canonical_rotation_rate`, transported gauge), assembly, theory §20.6.1;
   `--td-hessian K` CLI + `hessian_state` Python/ASE + registry row.
   Contributor gates: spike 3.8e-8/2.2e-8, d²ω 9.97e-8, asymmetry 9.3e-13.
   **Full-suite re-verification still owed** (was blocked by another
   session's `src/response/generalized.rs` WIP breaking lib-test
   compilation; that file is now compiling-clean but its own unit tests
   were never run here — they belong to the other session).
2. **TDA-singlet higher roots via MINRES** (`amplitude_geometry_response_minres`)
   + assembly + `td1_scope` lift + root-following FD gates.
   Gate 0 (MINRES == CG on root 0) 2.3e-15; gate 5-H1 root-1 d²ω 8.96e-8,
   ratios 4.000. Key lesson: project out only the root itself; lower roots
   keep their perturbative components (projecting them out is wrong physics).
3. **RPA-singlet higher roots via paired MINRES twin**
   (`rpa_amplitude_geometry_response_minres`, shared `finish_rpa_amplitude_response`
   tail with the CG route; routed from `rpa_amplitude_geometry_response(!lowest_root)`).
   Regression gate 2RPA (root 0 == CG) green 29 s. Higher-root RPA gate not yet
   written/run — next step.
4. **Triplet coupling-frozen leg via (P/2,P/2) spin embedding** — replaces the
   always-firing `the excited-state Hessian RPA triplet` refusal in the frozen pair legs. Micro-gates:
   sectors audible (exchange.direct −4.86e-2, spin +1.42e-2, total −3.45e-2),
   leg vs Richardson FD of the triplet coupling gradient: **ratio 4.000,
   embedded −3.449271e-2 vs FD −3.447135e-2 (Δ = 2.1e-6, h-independent)** —
   the FD reference re-converges the SCF (base density moves) while the frozen
   coefficient holds P fixed by design; the difference is the base-density
   response the full assembly carries in `coupling_density`. Floor 5e-6
   documented, not a loosened general tolerance.
   **TDA-triplet full gate-5T and RPA-triplet gate-5RT still failing/running** —
   remaining error O(0.1) constant, suspected in another triplet leg (bilinear/
   g-mixed factors). Not resolved; the two full triplet gates are the first
   thing to finish.
5. **Stability follow-into-the-basin** — `initial_density`/`initial_spin_density`/
   `force_unrestricted` SCF options (default-off, bit-identical);
   `stability::stabilize` + `--stab` / `--stab-follow` + `stability()` Python/ASE
   + registry row. Measured: stretched H2@4bohr 1 descent
   E −0.95940027 → −1.00389083 Eh → stable UHF; water/CH3 zero descents;
   Γ water-in-box analyses. Complex descent refused by name.
6. **CLI display** — `<S**2>` on every unrestricted run; Gaussian-style
   quadrupole/octupole/hexadecapole lines directly under `dipole_au`
   (header above), `--multipole-rank` up to 8.
7. **Solvated high-order connections** — `quadratic_jet` predicate, CPCM-X
   cubic/quartic `_along`, anharmonic along-route, ASE/python wiring,
   FC `from_state` basis fix. CPCM-X hinge: per-solvent FD step
   (5e-5) — both CPCM-X tests green (1734 s).
8. **Docs** — `docs/interfaces.md` (three-surface table + per-API input/output types),
   grouped `--help`, `docs/interfaces.md` / `docs/interfaces.md` / `docs/interfaces.md` updates,
   theory §20.6.1 + §20.8, the development record rows for every item above.

<a id="audit-known-not-done-hand-off-list"></a>

#### Known not done (hand-off list)
- TDA/RPA **triplet full Hessian gates** (5T / 5RT) — O(0.1) constant error,
  suspect the remaining triplet legs' scaling (`coupling_moved` 2× bilinear,
  `g_d` VSH slot, `bilinear_d_delta`). The spin-embedding micro-gates pass.
- RPA **higher-root** full gate (5-H1RPA analogue) — MINRES twin implemented,
  root-0 regression green, root-1 gate not written.
- UHF-TDA Hessian gate (`uhf_excited_state_hessian_matches_richardson_difference…`)
  — written, >60 min debug, never completed in this round.
- Heavy-tier CPCM-X/`analytic_cubic_periodic`-class long tests — CI release.
- `src/response/generalized.rs` + `src/response/thermodynamic.rs` are another
  session's WIP (untracked, wired into `mod.rs`); left untouched per user
  instruction. Their tests were never run here.

<a id="audit-packaging"></a>

#### Packaging
`gxtb-rs-v040-session-20260920.zip` at the workspace root — source tree
without `target/`, `.claude/`, `worktree-agent-*`.

## Performance and measurement records

Measurements identify their model, fixtures, threads and numerical gates.
Durations and peak RSS are evidence for those settings; timing differences
on a shared machine are not universal guarantees or accuracy improvements.

| Question | Evidence |
|---|---|
| How is scaling measured? | [Harness, complete baseline tables and implementation history](#scaling-measurements-and-implementation-history) |
| How do NN gradients/Hessians perform? | [Unified inference](#unified-nn-inference-performance), [local Hessian adjoints](#nn-xtb-hessian-the-frozen-part-by-local-second-order-adjoints), [fixed-centre blocks](#nn-xtb-hessian-fixed-centre-shell-pair-blocks-and-streamed-slopes) |
| What changed in fused integrals? | [H0](#h0-anisotropy-fused-valuecentre-pass), [overlap/ACP](#overlap-and-acp-fused-value--gradient--response-passes), [AES gauge reuse](#aes-derivative-gauge-reuse) |
| What did the frozen v0.4.2 binary measure? | [Snapshot re-measurement](#v042-snapshot-re-measurement) |
| What remains a design proposal? | [Block-sparse storage](#the-primitive-cell-fock-block-sparse-storage-and-the-1024-atom-target--design-for-review) |
| What was the open-shell force-training speedup? | [Matched BH9 probes](nn-xtb.md#open-shell-validation) |

The detailed chapters retain raw-log/JSON paths and reproduction commands.
Compare matched before/after fixtures and verify numerical invariants before
interpreting a speedup. The scaling harness uses nested end-to-end timings;
peak memory is process RSS, not isolated matrix storage. The smoke gate
checks the measurement contract rather than a machine-dependent time limit.

```bash
cargo run --release --example scaling_probe -- --sizes 32,64,128 \
  --stages scf,gradient --repeats 3 --buffer-budget-gib 2.0 --json scaling.json
```

See [complete measurement conventions](#scaling-measurements-and-implementation-history) before comparing
exponents, skipped memory-budget stages, periodic sizes or Hessian costs.
Known unresolved numerical gates are listed in [known issues](guide.md#known-numerical-test-failures).

## Scaling measurements and implementation history

Fixed measurement records follow. Use [the performance index](#performance-and-measurement-records) for navigation; none of these records establishes trained-model accuracy.

design §12 (the scaling measurement gate) says the scaling order is **measured, not claimed**. This directory
holds the harness output that makes that true: `tools/scaling_probe.rs` sweeps
self-generated fixtures over system size, records wall time, process CPU time,
peak resident set and AO count per stage, and fits

```
log(t) = a + p · log(N_atoms)
```

by least squares. The number that comes out is the empirical exponent `p`; this
file is where it is put next to the design §12 target.

`tests/scaling_smoke.rs` is the always-on gate. It deliberately asserts **no
timing threshold** — on a shared box that would be either vacuous or flaky — and
instead pins that the harness still measures what it claims (stages and sizes
present, timings finite and positive, `min ≤ median`, no stage silently failed,
every fit finite, the fitter exact on a synthetic power law) plus one physical
invariant: the SCF energy **per water monomer** converges with cluster size.

---

<a id="perf-running-the-probe"></a>

### Running the probe

```sh
cargo run --release --example scaling_probe -- \
    [--sizes 32,64,128,256] [--stages scf,gradient,stress,polarizability,hessian] \
    [--periodic] [--nacl-conventional] [--repeats 3] [--seed N] \
    [--parameters DIR] [--buffer-budget-gib 2.0] [--quiet] [--json out.json]
```

* **`--sizes`** — molecular: requested **atom counts**, rounded down to a whole
  number of water molecules (so `32` is 10 waters = 30 atoms). Periodic: the
  replication factor `n` of the `n×n×n` supercell.
* **`--stages`** — always executed in the canonical order
  `scf → gradient → stress → polarizability → hessian`, so the AO count (and
  with it the memory estimate that gates the expensive stages) is known before
  they are attempted.
* **`--repeats`** — timed repetitions; the reported wall time is their median.
  The minimum is reported alongside, and on a loaded box it is the more robust
  of the two.
* **`--buffer-budget-gib`** — a stage whose estimated `nao²` derivative-buffer
  footprint exceeds this is **skipped with a printed reason** rather than
  attempted. This is a guard against the OOM killer, not a measurement.
* **`--json`** — the full sweep including every individual repeat.

No external geometry file is read; both fixture families are built in-process, so
a run is reproducible from a bare checkout plus the seed:

* **molecular** — a water cluster on a cubic 6.5 bohr grid. The monomers are
  **rigid** (the bit-parity water geometry); only their orientation and centre
  are randomized, deterministically, from `--seed`. Rigidity is what makes the
  intramolecular energy per monomer size-independent, which is what lets the
  smoke test assert `E/N` convergence without a reference number.
* **periodic** — a rocksalt NaCl cell (`a = 10.6586 bohr`) replicated `n×n×n`
  through `gxtb_rs::periodic::supercell` and evaluated at Γ. The default is the
  **2-atom primitive** cell (2, 16, 54, 128, 250 atoms); `--nacl-conventional`
  switches to the 8-atom cubic cell (8, 64, 216 atoms).

<a id="perf-what-the-timings-include"></a>

#### What the timings include

Stage timings are **end-to-end and therefore nested**: `gradient`, `stress` and
`hessian` each run their own SCF. That is deliberate — the caller-visible cost of
asking for a gradient is the whole pipeline, and a difference of nested totals
would be dominated by SCF-iteration noise. `scf` is `generate_scf_state` alone.

<a id="perf-what-the-memory-numbers-mean"></a>

#### What the memory numbers mean

CPU time comes from `/proc/self/stat` (user+sys over all threads) and peak RSS
from `VmHWM` in `/proc/self/status`; both are **Linux-only** and are reported as
unavailable elsewhere, with the memory fits omitted. Before each stage the probe
resets `VmHWM` via `/proc/self/clear_refs` (`CLEAR_REFS_MM_HIWATER_RSS`), so the
per-stage peak is **the peak of that stage**, not a running maximum. When the
kernel refuses that write the probe says so and withholds the per-stage memory
fits rather than mislabelling a cumulative number. The `memory: process peak` row
is always the cumulative maximum across the whole sweep.

---

<a id="perf-baseline"></a>

### Baseline,

**These numbers are noisy and are not a performance contract.** They were taken
on a 16-thread Linux VM with **7 GB of RAM shared with three other
concurrent Rust builds** — the box was deliberately loaded. Absolute times drift
by a factor of ~2 between runs (compare the `scf` column of the two periodic
runs below, which measure the identical fixtures). The **exponents** are the
durable part: they are ratios, so the load cancels to first order, and the
residual column says how well the power law actually held.

Raw JSON: `baseline-2026-09-02.json` (molecular scf+gradient),
`baseline-2026-09-02-hessian.json`, `baseline-2026-09-02-periodic.json`
(scf+gradient), `baseline-2026-09-02-periodic-stress.json`. The sweep is split
across four invocations because a single one exceeds the interactive time budget
on the measurement host; each file is one `run_probe` call.

<a id="perf-molecular-water-cluster----sizes-3264128256---stages-scfgradient---repeats-2---buffer-budget-gib-35"></a>

#### Molecular water cluster — `--sizes 32,64,128,256 --stages scf,gradient --repeats 2 --buffer-budget-gib 3.5`

| requested | atoms | nao | waters | stage | wall median (s) | wall min (s) | CPU median (s) | peak RSS (MiB) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 32 | 30 | 60 | 10 | scf | 0.654 | 0.565 | 0.57 | 20.8 |
| 32 | 30 | 60 | 10 | gradient | 2.100 | 1.779 | 3.81 | 77.6 |
| 64 | 63 | 126 | 21 | scf | 2.198 | 1.666 | 5.27 | 76.5 |
| 64 | 63 | 126 | 21 | gradient | 9.800 | 9.484 | 17.39 | 445.9 |
| 128 | 126 | 252 | 42 | scf | 6.060 | 4.141 | 10.11 | 436.0 |
| 128 | 126 | 252 | 42 | gradient | 48.941 | 35.628 | 80.07 | 3403.0 |
| 256 | 255 | 510 | 85 | scf | 29.808 | 27.286 | 45.60 | 3244.9 |
| 256 | 255 | 510 | 85 | gradient | *skipped* | | | |

The 255-atom gradient is skipped by the buffer guard: `16 families × 3·255
coordinates × 510² doubles` estimates **23.72 GiB**, which is not a thing this
box can be asked to do. That skip is itself the scaling measurement gate finding for design §12 (response caching and streaming (iv)).

| quantity | points | exponent p | rms log residual | R² |
|---|---:|---:|---:|---:|
| time: scf | 4 | **1.753** | 0.134 | 0.991 |
| time: gradient | 3 | **2.193** | 0.041 | 0.999 |
| memory: scf | 4 | ~~**2.372**~~ see below | 0.201 | 0.989 |
| memory: gradient | 3 | **2.631** | 0.097 | 0.996 |

> **The `memory: scf` row is an artefact of this harness, measured
> (design §12 (the scaling survey)).** In a sweep over `--stages scf,gradient`, every `scf` VmHWM
> equals the PRECEDING size's `gradient` VmHWM (42.0 → 43.0, 682.7 → 668.7 MiB).
> `clear_refs` resets `VmHWM` to the current RSS, and glibc has not returned the
> gradient stage's heap, so the `scf` row is reporting the gradient's retained
> pages. A clean scf-only series, each size in its own process, gives **17.7 MiB
> at 24 atoms → 1831.5 MiB at 648 atoms, p = 1.45** (top pair 1.94) — `O(nao²)`,
> which is what the SCF actually holds. The number above is struck rather than
> replaced, because the flaw is in the harness and any row measured after a
> heavier stage in the same process may share it. The fix is to run each stage
> in its own process, or to reset the allocator between stages.
>
> The same measurement also retires the `O(N³)` reading of the `time: scf`
> curvature: `scf.generalized_eigen` is **5.4 %** of an SCF-only run at 648
> atoms and its own measured scaling is **`nao^1.68`**, because faer's EVD is
> parallel by default and is bandwidth-bound at these sizes.

The `scf` time row has real curvature: over the **top** decade alone
(126 → 255 atoms) the pairwise exponent is **2.26** in time, against the 1.75 of
the full four-point fit — the `nao²` matrices taking over as `nao` passes ~250,
which is what design §12 (SCF linear algebra) says will happen and explicitly keeps.

<a id="perf-molecular-analytic-hessian----sizes-152436---stages-scfhessian---repeats-1"></a>

#### Molecular analytic Hessian — `--sizes 15,24,36 --stages scf,hessian --repeats 1`

| requested | atoms | nao | waters | stage | wall median (s) | CPU median (s) | peak RSS (MiB) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 15 | 15 | 30 | 5 | scf | 0.248 | 0.81 | 17.2 |
| 15 | 15 | 30 | 5 | hessian | 9.133 | 39.03 | 29.0 |
| 24 | 24 | 48 | 8 | scf | 0.195 | 0.87 | 29.0 |
| 24 | 24 | 48 | 8 | hessian | 33.308 | 129.32 | 62.4 |
| 36 | 36 | 72 | 12 | scf | 1.238 | 4.91 | 54.7 |
| 36 | 36 | 72 | 12 | hessian | 260.015 | 666.94 | 171.0 |

| quantity | points | exponent p | rms log residual | R² |
|---|---:|---:|---:|---:|
| time: hessian | 3 | **3.797** | 0.237 | 0.970 |
| memory: hessian | 3 | **2.015** | 0.088 | 0.985 |
| time: scf | 3 | 1.774 | 0.521 | 0.597 |

The `scf` row here is **noise, not a measurement**: at 0.2–1.2 s the timings sit
in the load jitter of the box, which the R² of 0.597 correctly exposes. Use the
`scf` exponent from the larger molecular sweep above instead.

Cross-check over a disjoint, wider range (separate exploratory run, same binary
logic, `--repeats 1`): the Hessian took **63.33 s at 30 atoms** (nao 60) and
**1064.55 s at 63 atoms** (nao 126), a pairwise exponent of **3.80** — within
0.01 of the 15→36 atom fit. The Hessian is the stage that decides how far the
whole sweep can reach: extrapolating, 126 atoms is ~4 h and ~6 GiB of buffers.

<a id="perf-periodic-nacl-2-atom-primitive-cell-γ----periodic---sizes-123---repeats-1---buffer-budget-gib-30"></a>

#### Periodic NaCl (2-atom primitive cell, Γ) — `--periodic --sizes 1,2,3 --repeats 1 --buffer-budget-gib 3.0`

| n | atoms | nao | cells | stage | wall median (s) | CPU median (s) | peak RSS (MiB) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 2 | 13 | 1 | scf | 1.540 | 1.81 | 16.3 |
| 1 | 2 | 13 | 1 | gradient | 7.956 | 12.09 | 20.7 |
| 2 | 16 | 104 | 8 | scf | 8.174 | 10.58 | 24.7 |
| 2 | 16 | 104 | 8 | gradient | 36.759 | 106.12 | 84.8 |
| 3 | 54 | 351 | 27 | scf | 27.480 | 48.27 | 113.3 |
| 3 | 54 | 351 | 27 | gradient | 138.903 | 372.87 | 2045.5 |
| 1 | 2 | 13 | 1 | stress | 17.271 | 26.50 | 22.6 |
| 2 | 16 | 104 | 8 | stress | 89.171 | 219.12 | 88.5 |
| 3 | 54 | 351 | 27 | stress | 294.004 | 695.85 | 2059.0 |

(The stress rows come from the second invocation, whose own `scf` column read
1.859 / 3.175 / 16.333 s for the identical fixtures — that spread against the
first run's 1.540 / 8.174 / 27.480 s is the box load, and is the reason this
section carries a caveat rather than a threshold.)

| quantity | points | exponent p | rms log residual | R² | 16→54 atoms only |
|---|---:|---:|---:|---:|---:|
| time: scf | 3 | 0.867 | 0.070 | 0.997 | **1.00** |
| time: gradient | 3 | 0.854 | 0.128 | 0.988 | **1.09** |
| time: stress | 3 | 0.852 | 0.069 | 0.997 | **0.98** |
| memory: scf | 3 | 0.546 | 0.376 | 0.796 | 1.25 |
| memory: gradient | 3 | 1.317 | 0.693 | 0.870 | **2.62** |
| memory: stress | 3 | 1.293 | 0.690 | 0.867 | **2.59** |

The three-point fits are **pulled down by the n=1 point**: a 2-atom cell costs
1.5 s of SCF, essentially all of it fixed lattice-sum and setup overhead, which
flattens the log-log line. The last column is the pairwise exponent over
the two sizes where the work dominates the overhead, and it is the one to quote.

---

<a id="perf-re-measurement--after-the-first-p-4iv-landing"></a>

### Re-measurement, — after the first response caching and streaming(iv) landing

Same box, same fixtures, same seed; taken **after** the Jet matrix builder/the periodic and strain Jet seeds/the periodic electric-field response/the q-phased kernel/the periodic open-shell response and after the
first batch of design §12 (response caching and streaming (iv)) work reached the tree (the borrowed
`ThirdOrderFrozenRef` / `FrozenFirstOrderRef` assembly, the borrowed `∂S/∂R` in
`hessian::relaxed_total`, and the memory-fused metric term). The box was shared
with three other contributors in both runs, so **absolute seconds are not comparable
between and in either direction**; the exponents and the
peak-RSS column are.

Raw JSON: `baseline-2026-09-06-hessian.json`, `baseline-2026-09-06-periodic.json`,
`baseline-2026-09-06-periodic-stress.json`.

**The molecular `scf,gradient` sweep was not re-measured** — the build host
stopped accepting new sessions partway through this run, and two attempts at
`--sizes 32,64,128,256` were killed before the probe wrote its JSON. There is
therefore no `baseline-2026-09-06.json`, and the molecular row of the summary
table below still carries its value. This is a gap in the
measurement, not a result.

<a id="perf-peak-rss--before--after"></a>

#### Peak RSS — before → after

| sweep | stage | size | 09-02 peak RSS (MiB) | 09-06 peak RSS (MiB) |
|---|---|---:|---:|---:|
| Hessian | scf | 15 / 24 / 36 atoms | 17.2 / 29.0 / 54.7 | 17.1 / 29.4 / 54.2 |
| Hessian | hessian | 15 / 24 / 36 atoms | 29.0 / 62.4 / 171.0 | 29.4 / 64.9 / 170.3 |
| PBC | scf | 2 / 16 / 54 atoms | 16.3 / 24.7 / 113.3 | 16.0 / 24.4 / 110.9 |
| PBC | gradient | 2 / 16 / 54 atoms | 20.7 / 84.8 / 2045.5 | 20.2 / 83.4 / 2032.6 |
| PBC | stress | 2 / 16 / 54 atoms | 22.6 / 88.5 / 2059.0 | 22.0 / 88.5 / 2061.3 |

<a id="perf-exponents--before--after"></a>

#### Exponents — before → after

| quantity | 09-02 p | 09-06 p | note |
|---|---:|---:|---|
| memory: PBC gradient (16→54) | **2.62** | **2.62** | unchanged |
| memory: PBC stress (16→54) | **2.59** | **2.59** | unchanged |
| memory: PBC scf (16→54) | 1.25 | 1.24 | unchanged |
| memory: Hessian (3-pt fit) | 2.015 | 1.997 | unchanged |
| time: PBC scf (16→54) | 1.00 | 1.54 | load, not signal — see below |
| time: PBC gradient (16→54) | 1.09 | 1.24 | load, not signal |
| time: PBC stress (16→54) | 0.98 | 0.88 | load, not signal |
| time: Hessian (3-pt fit) | 3.797 (R² 0.970) | 2.854 (R² 0.920) | **artefact — see below** |

**The memory result is the real one, and it is negative.** Every memory
exponent is unchanged to three significant figures and every peak-RSS number is
within ~1 % of its value. The response caching and streaming(iv) work that has landed so far
removes *copying*, not *residency*: the Raman tuple clones were `60·N·nao²`
doubles of memcpy that were already being dropped sequentially, and the `∂S/∂R`
borrow removes one copy of one family out of the sixteen the state holds live.
Neither changes the peak, which is what the OOM killer reads. **The wall is
exactly where it was.**

**The Hessian time exponent did not improve.** The 3.797 → 2.854 drop is an
artefact of the small-size points getting *slower*, not the large one getting
faster: 15 atoms went 9.133 → 19.659 s and 24 atoms 33.308 → 40.405 s, while 36
atoms went 260.015 → 246.838 s. A fit whose low end rises and whose high end is
flat mechanically reports a smaller exponent; the R² falling from 0.970 to 0.920
is the fit itself saying the power law held less well. Quoting this as an order
reduction would be exactly the claim design §12 (the scaling measurement gate) forbids.

---

<a id="perf-re-measurement--the-streamed-periodic-gradient-spec-12-p-4iv"></a>

### Re-measurement, — the streamed periodic gradient (design §12 (response caching and streaming (iv)))

Same box, same fixtures, same seed, `--streamed` (a new probe switch that routes
the gradient stage through `gxtb_rs::calculator::streamed_periodic_gradient`).
The box was shared with nothing else this time, but only the exponents and the
peak-RSS column are compared across dates.

Raw JSON: `baseline-2026-09-14-streamed.json` (sizes 2, 3, 4; `--buffer-budget-gib 8`).

<a id="perf-peak-rss--materialized-09-06--streamed-09-14"></a>

#### Peak RSS — materialized (09-06) → streamed (09-14)

| Item | size | atoms | nao | materialized peak RSS (MiB) | streamed peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| gradient | 2 | 16 | 104 | 63.1 | **30.4** |
| gradient | 3 | 54 | 351 | 1410.6 | **159.3** |
| gradient | 4 | 128 | 832 | skipped (est. ~17 GB) | **853.2** |
| scf | 4 | 128 | 832 | — | 563.6 |

<a id="perf-exponents-16--128-three-points"></a>

#### Exponents (16 → 128, three points)

| quantity | materialized (16→54) | streamed (16→128) |
|---|---:|---:|
| memory: gradient | **2.62** | **1.59** (R² 0.990) |
| memory: scf | 1.25 (16→54) | 1.56 (16→128) |
| time: gradient | 1.09 | 1.08 (R² 0.997) |
| time: scf | 1.00 | 1.37 |

**The memory result is the real one, and it is positive this time.** The
gradient's memory exponent is now the SCF's own — the gradient stage no longer
holds anything `3N`-long. What was removed is not copying but residency: the
`DIAG_RSS` laps (a new diagnostic at every family boundary of the SCC build)
showed the 54-atom peak to be the final derivative pass and nothing else —
`∂S`/`∂S̃`/`∂H0` at 152 MiB each, the anisotropy, the ACP rows, and the
AO-expanded `γ_MFX` and BOCORR kernels at 152 MiB each. All eight families the
periodic closed-shell gradient reads are now contracted against their adjoints
as their blocks are produced (`integrals::derivative_sink`), and `∂S̃`, which
that gradient never reads, is not built.

**Wall time did not move**: 54 atoms 73.8 s → 78.5 s (CPU +6 %), 128 atoms
221.8 s. The streamed route computes each derivative integral once, as before;
the contraction replaces a trace over a stored matrix with a trace over the
block in hand.

**What is still `3N`-scaling** (measured as the ~200 MiB that the 128-atom
final pass adds on top of the SCF): the `nat²·3N` objects —
`h0_distance_derivatives` (never read by the periodic route) and the
per-component `pair_radii` clones inside the AES multipole derivatives —
~50 MB each at 128 atoms and ~24 GB each at 1000 atoms. They are the next item
under response caching and streaming(iv), ahead of the block sparsity of the primitive-cell Fock, because the target
 is a runnable ~1000-atom system.

<a id="perf-increment-3-later-the-same-day-the-nat²3n-objects"></a>

#### Increment 3 (later the same day): the `nat²·3N` objects

Removed by construction (`formula::PairDistanceDerivatives`,
`formula::AesMultipoleDerivative`; CHANGELOG). Measured at minimal points
only, one repeat each, box otherwise idle: probe only what a claim needs). Raw JSON: `inc3_periodic.json`,
`inc3_molecular.json` (local working files).

| Item | atoms | nao | peak RSS 09-14 streamed (MiB) | peak RSS after increment 3 (MiB) | wall (s) | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|
| gradient (NaCl, streamed) | 54 | 351 | 159.3 | **175.2** | 38.2 | 371 |
| gradient (NaCl, streamed) | 128 | 832 | 853.2 | **873.6** | 115.5 | 993 |
| scf (NaCl) | 128 | 832 | 563.6 | 541.2 | 23.0 | 135 |
| gradient (water, molecular) | 63 | 126 | 445.9 (09-02) | 335.0 | 2.3 | 14.3 |

**Reading**: the peak RSS did not move at these sizes, and that is expected —
at 128 atoms the two objects total ~100 MB, well inside the heap slack the
SCF stage frees before the gradient starts (glibc keeps freed pages resident;
`VmHWM` measures the high-water mark, not what is live). The claim is
structural: the types no longer exist, so a 1000-atom run will not allocate
the ~48 GB they would have been. Wall times are not comparable with 09-14
(that run was taken under load); CPU at 54 atoms is 371 s against ~395 s
(−6 %).


---

<a id="perf-spec-12-p-3-the-structure-factor-ewald-and-the-matrix-free-γ2"></a>

### design §12 (the Ewald structure-factor route),: the structure-factor Ewald and the matrix-free γ2

The reciprocal Ewald sum is separable, so a contracted quantity does not need
the pair loop: `E_recip = ½ Σ_G A_G |S(G)|²` and
`v_i = Σ_G A_G[cos(G·r_i)·Re S + sin(G·r_i)·Im S]` are `O(N·N_G)` where the
pair route is `O(N²·N_G)` (`periodic::ewald_matfree`). The shell-resolved SCC
kernel factorises on top of that — the Ewald half is ATOM-resolved, so it is
one atom-level application scattered back to the shells, and only the
short-range `γ_model − 1/r` half stays shell-pair sparse
(`integrals::PeriodicGamma2Operator`).

**Measured** (NaCl rocksalt supercells, 2 shells/atom, median of 3 after one
warm-up, box shared with other jobs; `cargo test --release --lib -- --ignored
p3_measure_the_gamma2_build`):

| atoms | nshell | `N_G` | dense build (ms) | operator build (ms) | 20 applications (ms) | dense 20 matvecs (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 330 | 10.0 | 6.3 | 45.5 | 0.03 |
| 54 | 108 | 608 | 45.7 | 15.7 | 19.5 | 0.50 |
| 128 | 256 | 940 | 167.4 | 27.7 | 19.3 | 3.36 |

**Reading.** `N_G` grows as `N^{1/2}` (330 → 608 → 940 over 16 → 54 → 128, i.e.
`p = 0.50`), which is the work-balanced `α = √π(N/V²)^{1/6}` at a volume
proportional to `N`. Over the same range the dense build fits `p ≈ 1.35` and
the operator build `p ≈ 0.71`; at 128 atoms the build is **6.0× cheaper**
(167.4 → 27.7 ms) and build-plus-20-applications **3.6×** (170.7 → 47.0 ms).
The 16-atom row is the wrong side of the crossover: 20 applications cost
45.5 ms there, which is rayon's per-application overhead on a problem too small
to fill the pool, not arithmetic.

**What is not gained yet.** The short-range entry count equals `nshell²` at
every size above (1024/11664/65536): the `γ_model − 1/r` tail is a power law
and its cutoff is 60 bohr, which at rocksalt density is ≈ 6·10³ atoms of
neighbours — so below roughly 6000 atoms the "sparse" rows are a full block and
the operator's SR memory is 1.5× the dense matrix's (12 B/entry against 8).
The unconditional win is the `O(N²·N_G)` Ewald build, which disappears at every
size. Shrinking the SR enumeration is neighbour lists's neighbour-list item.

The route is OPT-IN (`GeneratedScfOptions::periodic_matrix_free_ewald`,
`--matrix-free-ewald` on the probe) because the summation order changes: it is
Not bit-identical to the dense route, and it agrees with it to a measured
1.5e-13 relative (worst over the gates).

<a id="perf-end-to-end-and-why-it-does-not-move"></a>

#### End to end, and why it does not move

`--periodic --sizes 2,3,4 --stages scf --repeats 1`, the two routes run
Back to back twice so the box state is the same for both (an earlier
dense-then-matrix-free pair taken minutes apart differed by 60 %, which was
load, not code — hence the interleaving):

| atoms | dense wall (s) | matrix-free wall (s) | dense CPU (s) | matrix-free CPU (s) | dense VmHWM (MiB) | matrix-free VmHWM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1.725 / 1.817 | 1.744 / 1.770 | 13.19 / 14.18 | 13.43 / 13.82 | 23.5 / 23.7 | 23.9 / 23.9 |
| 54 | 7.574 / 8.754 | 6.999 / 7.192 | 55.35 / 58.30 | 52.08 / 53.62 | 106.6 / 107.2 | 107.5 / 107.3 |
| 128 | 27.877 / 29.564 | 26.464 / 27.905 | 165.91 / 172.49 | 158.71 / 161.06 | 520.8 / 522.4 | 522.2 / 524.1 |

The SCF electronic energy is identical to every printed digit on both routes at
all three sizes (128 atoms: `-3.7018125344e2`).

**Reading — the Ewald part is not the bottleneck at these sizes, so say so.**
The dense `γ_per` build is 167 ms at 128 atoms against a ~28 s SCF stage, i.e.
0.6 % of it; the rest is the `O(nao³)` diagonalisation and the Fock assembly
that the primitive-cell Fock/SCF linear algebra own. The two routes are therefore at parity end to end (the
matrix-free column is 1–6 % lower, inside the dense route's own 6 %
run-to-run scatter), and peak RSS does not move either — at 128 atoms the
`nshell²` kernel is ~0.5 MiB against a 520 MiB stage. The measured win is in
the kernel itself (the table above: 6.0× on the build), and it is a
Structural one for the sizes response caching and streaming(iv) is aiming at, not a wall-clock one at 128
atoms.

One change was needed to reach even parity: `charge.first_offsite` and
`charge.second_reference` both contract the kernel with the same SCF-invariant
reference vector on every iteration. Against a dense matrix that is an
`O(nshell²)` matvec; against the operator it is a full `O(N·N_G)`
structure-factor pass each, so the operator caches that contraction
(`PeriodicGamma2Operator::offsite_apply_reference`), leaving one charge-
dependent application per iteration instead of three.

---

<a id="perf-v042-the-periodic-phonon-hessian-and-the-usage-examples"></a>

### v0.4.2: the periodic phonon Hessian and the usage examples

The v0.4.1 ordinary usage run hit its 3600 s limit inside the phonon block
(CHANGELOG 0.4.1). This section is the measurement record of the work that
followed; the user-visible summary is the `[Unreleased]` CHANGELOG entry.
Every change below is bit-identical unless stated otherwise, and none of them
changed a tolerance, a step size, a cutoff or a convergence setting.

<a id="perf-initial-per-call-profile-v041-wheel"></a>

#### Initial per-call profile (v0.4.1 wheel)

Linux, release v0.4.1 wheel, Rayon 4 threads, one
process per call (time includes process start-up), RSS sampled from `VmHWM`
every 50 ms. Some runs overlapped compilation, so these are diagnostic
numbers, not controlled before/after figures. A 900 s timeout is incomplete,
not a pass. Reproduce with `tools/scripts/profile_usage.py --timeout 900`; the
harness requires a completed-call marker, not merely exit code 0 (a
`DIAG_DUMP_SCF_SETUP` run that exited before computing the energy was excluded
for that reason).

| Call | Seconds | Peak RSS (KiB) | Result |
|---|---:|---:|---|
| phonons | 900.073 | 148892 | timeout |
| band | 900.052 | 151124 | timeout |
| thermo | 900.023 | 144708 | timeout |
| gruneisen | 900.059 | 141612 | timeout |
| dielectric | 900.033 | 139064 | timeout |
| elastic | 195.462 | 192616 | exit 0 |
| eos | 441.071 | 203604 | returned; Vinet unconverged |
| relax | 900.051 | 196608 | timeout |

The phonon Hessian log before the timeout: shared `F_R` pass 147.62 s,
derivative gathering 211.69 s, Pulay contraction 94.32 s. Atom/shell charge
masks repeatedly contracted AO blocks that are exactly zero; the overlap
kernels now skip a pair only when both orientations are exactly zero (all 10
overlap tests pass, including the periodic finite-difference comparisons).
The first modified 16-atom phonon run still timed out (900.048 s, peak
279,796 KiB): shared `F_R` 130.85 s, gather 24.65 s, Pulay 91.59 s,
charge/spin 37.45 s, H0 base 122.19 s. The H0-anisotropy row rebuilt a full
SCF and every unrelated gradient buffer at each displacement; a geometry-only
operator rebuild now serves the fixed EEQ-basis path (periodic displaced-water
row parity: 2e-11 absolute, three displacements, nonzero row).

Ground state of the 16-atom NaCl cell on the same wheel: the energy-only SCF
took 4.27 s and rebuilding the final cycle with the gradient buffers 38.77 s
(call 43.45 s, process 44.02 s / 145,636 KiB).

<a id="perf-periodic-aes-f_r-potential-cache"></a>

#### Periodic AES `F_R` potential cache

`aes_fock_geometry_terms_periodic` rebuilt the coordinate-independent periodic
AES base and Fock potentials for every one of the 3N coordinates (96 Ewald
evaluations per 16-atom `F_R` build). `PeriodicAesShared` builds both once
from the state's multipoles, and a coordinate reuses them when the caller
passes the state's own multipoles (pointer equality; a transition-multipole
override keeps the per-coordinate build). 2-atom NaCl primitive-cell analytic
Hessian, all 36 entries compared as hex bits before and after: identical
(`H[0,0] bfa30eacc6c202aa`, `H[5,5] bfa30eacc6c200ab`). Controlled release run,
4 threads: before 125.047 s / 306 `formula.aes_periodic_potential` calls /
50,336 KiB, after 117.836 s / 296 calls / 49,488 KiB, same result hash. The
call delta is exactly the predicted −10; the 7.2 s wall delta is inside
machine noise (the Ewald evaluations total ~0.3 s), so no wall-time speedup is
claimed — the change is kept for the call count at larger sizes (16 atoms: 96
evaluations down to 2).

<a id="perf-ordered-parallel-overlap-contractions"></a>

#### Ordered-parallel overlap contractions

The raw overlap Hessian kernel (`overlap_*_second_derivative_contract_*`, the
shared Pulay contraction) evaluated its per-image integrals serially inside a
serial pair loop. Each PP/PC/CC channel now enumerates its pair images through
the shared screen, builds the integral blocks in parallel in item order
(ordered collect) and folds them serially in item order with the unchanged
accumulation bodies: the same blocks in the same order, no lock, no shared
mutable state, no thread-count dependence. Per-channel scopes
`overlap.contract.pp/pc/cc` were added. Release, 2-atom NaCl primitive-cell
analytic Hessian, `RUST_GXTB_PROFILE=1`; result hash `a331c06a788b0095` in
every run:

| Build | Threads | Wall (s) | Peak RSS (KiB) | CC (s) | PP (s) |
|---|---|---|---|---|---|
| before | 1 | 279.640 | 38864 | — | — |
| before | 2 | 181.634 | 46456 | — | — |
| before | 4 | 117.836 | 49488 | 26.2 | 11.6 |
| before | 8 | 100.576 | 54768 | — | — |
| PP+PC+CC parallel | 1 | 282.071 | 39824 | 24.5 | — |
| PP+PC+CC parallel | 4 | 95.982 | 51548 | 9.1 | 6.5 |
| PP+PC+CC parallel | 8 | 68.521 | 65268 | 7.2 | — |

Wall −23% at 4 threads and −32% at 8 threads against the same-thread
baseline; single-thread wall unchanged within noise. Memory grows only with
the thread count. Gates: the 10 `hessian::overlap` finite-difference gates and
`analytic_hessian_accepts_closed_shell_periodic_cell`.

<a id="perf-geometry-only-periodic-aes-rows"></a>

#### Geometry-only periodic AES rows

The periodic AES frozen Hessian took its semi-analytic row through full
displaced SCF states (12 SCF builds per Hessian) although the frozen-P row is
geometry-explicit and discards every displaced density. The row inputs
(shells, overlap and its derivatives) are split out of
`aes_frozen_multipoles` / `aes_frozen_gradient_row` into `AesFrozenRowInputs`,
supplied either from a full state (existing callers) or from a geometry-only
rebuild (`aes_geometry_row`: the same shell/CN/EEQ builders, band fold,
diagonal shift, streaming-aware band options and row assembly), under the
same `geometry_only_basis` guard as the ACP/H0 rows. 2-atom NaCl, hash
`a331c06a788b0095` in every run:

| Threads | Wall (s) | Peak RSS (KiB) | SCF states | `aes_periodic_potential` calls |
|---|---|---|---|---|
| 1 | 198.546 | 36,960 | 1 | 80 |
| 4 | 67.394 | 54,236 | 1 | 80 |
| 8 | 49.049 | 61,932 | 1 | 80 |

SCF builds 13 → 1; wall −46% at 4 threads (125.047 → 67.394 s) and −51% at 8
threads. Gates: the row-parity test covers the AES rows at the 2e-11 bar of
ACP/H0, `hessian::overlap` 10, `hessian::moment` 7, the periodic end-to-end
Hessian gate, strict bit-parity 5/5, `thread_determinism` 4/4.

<a id="perf-ordered-parallel-h0-pair-loop"></a>

#### Ordered-parallel H0 pair loop

`h0_periodic_frozen_density_hessian` (122 s of the 16-atom phonon profile)
walked (pair × image) serially. Per pair it now enumerates the included
images, builds the value / derivative / response blocks in parallel in item
order and replays the unchanged contraction and descriptor chain serially.
Hash unchanged; H0-base lap 8.70 → 7.04 s at 4 threads (the lap is ~10% of
the 2-atom proxy, so the wall did not move: 67.4 → 67.5 s; the gain
concentrates on larger cells). H0 FD gate 1.1e-6 as before.

<a id="perf-molecular-hessian"></a>

#### Molecular Hessian

Water tetramer (12 atoms), 4 threads: energy-only SCF 0.11 s,
energy+gradient 0.05–0.06 s (three orders of magnitude under the 60 s
normal-use budget, so nothing was changed there), analytic Hessian 3.16 s,
dominated by `hessian.frozen.aes.moment_second` (2.0 s, already
atom-parallel). Water 16-mer (48 atoms), hash `fc840e5ca892b4c2`: 106.7 s —
AES 45.4 s (`moment_second` 39.6 s), `F_R` 14.0 s, ACP 8.1 s, H0 anisotropy
6.1 s, 144 CPHF solves 5.2 s, H0 base 4.4 s, MFX/BOCORR/λ 3.2 s each, Pulay
3.1 s, charges+spin 2.9 s, pair channels 2.3 s.

- **Diagonal-power dedup.** The traceless quadrupole needs D2 of xx/yy/zz for
  the trace and for the three diagonal θ; the per-atom builder and the moment
  gatherer evaluated all three twice (13 pair-integral builds per atom instead
  of 10). Computed once now (the unused `AES_QUAD_DIAGONAL_POWERS` const is
  removed). 16-mer `moment_second` 39.6 → 29.5 s (−25%, predicted −23%), wall
  106.7 → 90.2 s; tetramer 2.03 → 1.58 s. Same hashes; 9 moment/AES FD gates,
  bit-parity 5/5, thread-determinism 4/4.
- **EEQ-BC second derivatives.** New `overlap.context.eeq_*` / `cn_loop`
  scopes showed the analytic EEQ-BC basis-charge second derivatives at 6.3 s
  of the 16-mer Hessian (an `O(ndof²·nat²)` loop over independent `a ≤ b`
  blocks). The blocks are now solved in parallel, each disjoint slot filled
  once in `(a, b)` order: 6.26 → 1.25 s at 4 threads, wall 90.2 → 85.6 s.
  Same hashes; eeqbc 15/15, state generation, dynamic basis, bit-parity 5/5.
- **Reverted experiments.** Ordered-parallel integral precompute inside
  `moment_second_derivative_contract_raw` was bit-identical but +5% wall
  (3.16 → 3.33 s): the outer per-atom loop already saturates the pool (12
  tasks on 4 threads). Parallelizing the MFX frozen Hessian's per-coordinate
  adjoint loop read +5% as well (its matmuls already use the pool). Nested
  parallelism pays only when the outer level under-subscribes the pool (the
  2-atom NaCl overlap case: 2 tasks), and is applied on that condition only.

<a id="perf-the-periodic-gradient-tabulated-shell-pair-kernels"></a>

#### The periodic gradient: tabulated shell-pair kernels

Rattled 16-atom NaCl (`make_nacl16.py` (a local working file, not distributed)), release CLI, 4 threads,
energy + gradient. The default route took 38.7 s against 4.4 s for the energy
alone (134.5 s CPU against 15.2 s); the assembly itself was 0.28 s, the rest
the derivative buffers. New attribution scopes split them:

| scope (before) | time | kind |
|---|---:|---|
| `band.deriv_integrals` (191,972 pair-images over both passes) | 29.2 s | CPU, summed over threads |
| `band.values` | 5.9 s | CPU |
| `band.deriv_scatter` (the 3N-component scatter) | 0.48 s | CPU |
| `acp.rows` / `acp.materialize` | 7.9 / 0.5 s | wall |
| `h0aniso.compute` / `h0aniso.merge` (46,816 items) | 4.0 / 0.1 s | wall |
| `aes_mult.derivatives` | 13.4 s | wall |

So the cost was integral evaluation, not the component scatter (folding the
images before the scatter, the first idea, would have saved under 0.5 s). The
per-function overlap route (`overlap_cgto` per Cartesian pair) re-forms every
1D integral and its exponential for each Cartesian pair, each primitive pair
and each coefficient set, although its value depends only on the primitive
pair, the axis and the two axis exponents. The tabulated kernels
(`overlap_blocks_shells_sets`, `overlap_grad_blocks_shells`,
`moment_grad_blocks_shells`) form each once and replay the per-function
arithmetic term for term, so the results are bit-identical (gated with
`to_bits`; the printed energy and gradient byte-identical before and after):

| scope | before | after |
|---|---:|---:|
| `band.deriv_integrals` (CPU) | 29.9 s | 4.6 s |
| `band.values` (CPU) | 6.1 s | 2.3 s |
| `acp.rows` (wall) | 7.7 s | 1.6 s |
| `aes_mult.derivatives` (wall) | 15.4 s | 9.2 s |
| **total wall** | **41.6 s** | **20.4 s** |

The AES derivative items still build each pair-image twice (one per gauge
atom); the gauge-shift identity would share them but is not bit-identical and
is left for a tolerance-gated change. The H0-anisotropy centre derivatives
(`h0_multipole_integral_grad_cgto` per Cartesian pair) are the next candidate
for the same tabulation.

<a id="perf-the-molecular-gradient-the-same-kernels"></a>

#### The molecular gradient: the same kernels

Imatinib (68 atoms, 179 AOs, the official-oracle geometry), release CLI,
energy + gradient. Single thread: 7.2 s, of which the SCC iterations 0.8 s,
the energy-only pass 1.3 s and the final pass with derivative buffers 5.9 s —
so the gradient costs about 3× the energy, all of it in the derivative
families: AES multipole derivatives 2.2 s, H0 anisotropy with derivatives
1.7 s, overlap with derivatives 0.95 s, ACP 0.57 s, and 0.52 s for the AO
multipoles the CLI prints. A multi-set moment kernel
(`moment_blocks_shells_sets`) and one `moment_1d_table` run per primitive pair
and axis in both moment kernels (instead of re-forming every shift power and
Gaussian moment per term) replace the per-function routes in the AES cache,
the AES response moments, the H0-anisotropy blocks and centre derivatives,
the AO multipoles and the Hessian's AES `F_R` blocks. Bit-identical (gated with
`to_bits`; imatinib, ferrocene, nickelocene, RhCl(PMe₃)₃, water and the
sildenafil analytic Hessian printed byte-identical). 4 threads:

| scope | before | after |
|---|---:|---:|
| `generated_scf.potential.aes.cache_build` | 193 ms | 73 ms |
| `multipole.ao_moment_integrals` | 243 ms | 110 ms |
| `generated_scf.setup.h0_anisotropy` (both passes) | 1015 ms | 518 ms |
| `aes_mult.deriv_compute` | 649 ms | 479 ms |
| **total wall** | **3.91 s** | **2.78 s** |

What remained was mostly materialization: `h0aniso.compute` (413 ms) and
`overlap.compute` (225 ms) build one small block per shell pair per
Cartesian component (the q-vSZP response makes every component nonzero), the
same `3N·n_ao²` families the streamed periodic gradient avoids. The next
section removes them. The molecular analytic Hessian is the largest molecular
cost measured (sildenafil, 63 atoms: 262 s at 4 threads); its profile is
below.

**Molecular analytic Hessian, sildenafil (63 atoms, 189 coordinates), release
CLI `--hessian-analytic`, 4 threads, 262.4 s wall, 925 MB peak (one profiled run):**

| scope | calls | time |
|---|---:|---:|
| `response.solve` (the CPSCF, one per coordinate) | 189 | 94.9 s |
| `hessian.frozen.aes.moment_second` | 1 | 88.2 s |
| `overlap.contract.cc` / `.pp` / `.pc` | 164 each | 35.6 / 21.3 / 14.7 s |
| `hessian.frozen.aes.pair_channels` | 1 | 6.2 s |
| `hessian.frozen.gather.charge_second` | 1 | 4.9 s |
| `generated_scf.total` (both SCFs) | 2 | 3.5 s |
| `overlap.context.eeq_second` | 2 | 3.2 s |

Three items are 97 % of the run (254.7 of 262.4 s). `aes.moment_second` evaluates, for every
atom, the density-contracted second derivative of ten moment operators
(`(r − R_A)^p`, `|p| ≤ 2`) as ten separate shell-pair passes and only then
combines them with the ten AES potential adjoints `v_{A,k}`; the result is
linear in the operator, so one pass over `Σ_p w_p (r − R_A)^p` with the
weights folded in beforehand (the per-primitive-pair 1D tables already hold
every order) is the obvious next step — a summation-order change, so gated at
≤1e-12 relative like the streamed gradient. The CPSCF runs 189 independent
single-right-hand-side solves; a block solve sharing each kernel application
across right-hand sides is the corresponding step there. Neither is done yet.

<a id="perf-the-molecular-gradient-without-its-3n-families"></a>

#### The molecular gradient without its `3N` families

The streamed gradient (design §12 (response caching and streaming (iv))) now covers molecules and is the
Default for an eligible molecular gradient, which
accepted a summation-order deviation of about 1e-12 relative). Two changes:

1. **Streaming.** The final SCC pass builds the value matrices only; every
   `calculate` leg registers the adjoint it would have traced, and the
   builders run once more into a contracting sink. Molecule-specific pieces:
   the molecular overlap builder writes `∂S`/`∂S̃` through the sink
   (`build_overlap_matrices_into`; the materialized wrapper is bit-identical),
   the EHT branch registers its `∂S̃` adjoint `P_μν·∂H_μν/∂S̃_μν` and keeps its
   distance and shell-level chains, and the molecular AES and implicit-solvation
   legs fold their charge potentials into the `∂S` adjoint like every other
   `dq/dR` consumer.
2. **Chain blocks.** The q-vSZP response enters every component as
   `s(c)·B` with `B` independent of `c` — rank one in the component index,
   the observation design §12 (the scaling survey) recorded for the ACP family. On a contracting
   sink the overlap, H0-anisotropy and ACP builders emit each response block
   (and, for the anisotropy, each atom-field derivative block) once; the sink
   traces it once and multiplies the accumulated trace by the `dq/dR`,
   `dCN/dR` or `∂F/∂R` row at the end. Per-component blocks are formed only
   for the direct centre derivative (at most six components per pair). The
   materializing sink keeps the per-component path, so the materialized
   families are unchanged bit for bit.

Release CLI, energy + gradient, 4 threads, wall time and peak RSS
(`/usr/bin/time`); the materialized route is `DIAG_MATERIALIZED_GRADIENT=1`:

| system | atoms | materialized | streamed | streamed + chain blocks |
|---|---:|---:|---:|---:|
| imatinib | 68 | 3.04 s, 796 MB | 2.70 s, 269 MB | **2.28 s, 70 MB** |
| sildenafil | 63 | 2.74 s, 557 MB | — | **2.06 s, 63 MB** |
| C₆₀ | 60 | 3.86 s, 1043 MB | 3.26 s, 344 MB | **2.74 s, 93 MB** |
| water 17-mer | 51 | 1.16 s, 261 MB | 1.13 s, 107 MB | **0.92 s, 40 MB** |
| ferrocene | 21 | 0.28 s, 46 MB | 0.28 s, 29 MB | **0.25 s, 25 MB** |

(The middle column is the recorded-run run, without chain blocks; run-to-run noise
of the materialized column is about 10 %: imatinib measured 3.38 s there.)
Imatinib profile, materialized → streamed + chains: `generated_scf.cycle`
2681 → 1402 ms, `overlap.merge` 226 → 7 ms, `h0aniso.merge` 104 → 7 ms,
`acp.materialize` 103 → 9 ms. What remains is integral work:
`aes_mult.deriv_compute` 0.5 s, `h0aniso.compute` 0.45 s (the value pass and
the contraction pass together), `overlap.compute` 0.25 s, `acp.rows` 0.17 s.

The energy is identical to the bit. The gradient is gated against the
materialized one at ≤ 1e-12 relative on displaced geometries
(`tests/streamed_molecular_gradient.rs`: caffeine 1.5e-14, in a field
4.2e-14, with ALPB 1.3e-14 and CPCM 1.9e-14 water, cisplatin 1.0e-14,
ferrocene 1.2e-15; the periodic gate 7.3e-15). On the optimized geometries
above the printed gradients differ by at most 1e-13 Eh/bohr absolute, in the
last printed digit.

<a id="perf-nn-xtb-training-loop"></a>

#### NN-xTB training loop

96 GMTKN55 training structures (ACONF, ALK8, WATER27, PCONF21, SCONF; up to
39 atoms), 77 reactions, `lite`, three analytic classes, 2 steps, 8 threads:

| build | wall | CPU |
|---|---:|---:|
| before (earlier binary: serial, buffered SCFs, 3 SCFs per structure per step) | 122.7 s | 574 s |
| energy-only SCFs, one SCF per structure per step, `parallel_structures = 1` | 17.4 s | 35 s |
| the same, structures in parallel (default) | **6.1 s** | 30 s |

The CPU drop (574 → 30 s) is the work removed: the `3N` derivative families
nobody read and two of the three SCFs; the wall drop beyond it is the
parallel structures. Values: the parallel knob changes none (bit-identical
gate); the energy-only SCFs move energies at the SCF tolerance (gated).

<a id="perf-profiler-overhead"></a>

#### Profiler overhead

The `drop(scope)` instrumentation does exactly the work an implicit scope end
would (one mutex section when enabled, a branch when disabled). Hessian probe,
4 threads: profiler on 95.982 s vs off 94.888 s (~1%, inside noise), CPU 314%
of 400%, peak RSS unchanged.

<a id="perf-usage-examples-after-these-changes"></a>

#### Usage examples after these changes

The 16-atom phonon, elasticity/EOS/relaxation and duplicate ASE examples are
`# expensive`; the ordinary examples use one hyper-Raman coordinate and a
demonstration 2×2×2 electronic k grid. The complete ordinary run on the first
modified wheel (before the geometry-only H0 and the magnetic-scalar changes):
10 passed, 6 expensive blocks skipped, 7 warnings, 58.08 s total; slowest
blocks nonlinear optics 33.72 s, bands/DOS 11.30 s, anharmonicity 8.13 s. This
does not validate the skipped calculations.

---

<a id="perf-stage--current-empirical-p--spec-12-target-p"></a>

### Stage → current empirical p → design §12 target p

| Item | current empirical p | design §12 target | verdict |
|---|---:|---|---|
| SCF, molecular (Γ) | **1.75** | Fock build `O(N·n_nbr)` (neighbour lists/the Ewald structure-factor route) on top of `O(N³)` diagonalization, which SCF linear algebra explicitly keeps | between the two regimes at N ≤ 255; diagonalization has not taken over yet |
| SCF, PBC supercell | **1.00** (16→54 atoms) | `O(N)` real-space assembly (neighbour lists/the primitive-cell Fock/the Ewald structure-factor route) | **already at target** over this range |
| gradient, molecular | **2.19** | `O(N·n_nbr)` after neighbour lists + response caching and streaming(iv) | not met; the `3N·nao²` buffers dominate |
| gradient, PBC | **1.09** (16→54) | `O(N)` | **at target** in time; see memory row |
| stress, PBC | **0.98** (16→54) | `O(N)` | **at target** in time |
| Hessian, molecular (analytic) | **3.80** | not separately targeted; response caching and streaming(i)/(ii)/(iii) reduce the *number* of response solves, response caching and streaming(iv) their memory | the dominant cost of the sweep, and the natural response caching and streaming benchmark |
| pair enumeration (repulsion, D4, CN, γ2 SR, τ3, AES SR, exchange softmin, EEQ, ACP) | folded into the `scf` rows; not separable today | **`O(N)` + cutoff, gate "N=50→2000, measured exponent ≤ 1.2"** | not separately instrumented — neighbour lists needs its own probe stage |
| memory, PBC real-space objects | **2.6** (gradient/stress, 16→54) | **`O(N)`** | not met; `F(T), S(T), P(T)` are still dense |
| memory, derivative buffers | **2.63** molecular gradient, **2.02** Hessian; **periodic gradient 2.62 → 1.59 with `--streamed` ** | **Response caching and streaming(iv): no `O(3N·nao²)` buffers** | **met for the periodic closed-shell gradient** (54 atoms 1410.6 → 159.3 MiB, 128 atoms 853 MiB where the materialized route was refused); the molecular route and the `nat²·3N` objects are next |
| diagonalization | inside every `scf` row | **`O(N³)` stays** (linear-scaling SCF is out of scope) | expected, not a defect |

<a id="perf-reading-the-memory-exponents"></a>

#### Reading the memory exponents

`3N · nao²` with `nao ∝ N` is `O(N³)` in principle; the measured 2.0–2.6 is below
that because at these sizes the buffers have not yet swamped the fixed and
`O(N²)` allocations. The calibration behind the probe's own budget guard comes
from the same data: the gradient's measured `VmHWM` increment over its SCF is
370 MiB at (63 atoms, nao 126) and 2957 MiB at (126 atoms, nao 252), i.e. **15.4
and 16.4 times** the `3·nat·nao²·8` base — hence `DERIVATIVE_BUFFER_FAMILIES = 16`
in `tools/scaling_probe.rs`, with a factor 2 on top for the Hessian.

<a id="perf-reproducing"></a>

### Reproducing

```sh
cargo run --release --example scaling_probe -- --sizes 32,64,128,256 \
    --stages scf,gradient --repeats 2 --buffer-budget-gib 3.5 \
    --json docs/perf/baseline-<date>.json
cargo run --release --example scaling_probe -- --sizes 15,24,36 \
    --stages scf,hessian --repeats 1 --json docs/perf/baseline-<date>-hessian.json
cargo run --release --example scaling_probe -- --periodic --sizes 1,2,3 \
    --stages scf,gradient --repeats 1 --buffer-budget-gib 3.0 \
    --json docs/perf/baseline-<date>-periodic.json
cargo run --release --example scaling_probe -- --periodic --sizes 1,2,3 \
    --stages scf,stress --repeats 1 --buffer-budget-gib 3.0 \
    --json docs/perf/baseline-<date>-periodic-stress.json
```

Raise `--buffer-budget-gib` on a larger machine to reach the sizes this baseline
had to skip; the printed skip message always names the estimate it rejected.


<a id="perf-unified-nn-inference"></a>

### Unified NN inference

See [the 4/256/3 inference report](#unified-nn-inference-performance) for the network-only
energy, gradient and full-output-Hessian benchmark, before/after results,
validation, and the still-open 10% target. Physical NN parameter-response costs
are separate from the network timer.

## Unified NN inference performance

Status: the 10% target was withdrawn. Continue
optimizing absolute time and memory, and report the NN/g-xTB ratio separately
for energy, energy + gradient, and Hessian in every benchmark. References to
the 10% target below describe historical measurements, not current acceptance criteria.
The target model is `unified`: 4 interactions, 256 channels, lmax = 3,
hidden_lmax = 3, correlation = 3, independent three-layer parameter heads
(readout width 128), including global heads. No model reduction, cutoff change,
precision reduction, or convergence relaxation is used to approach the target.

### Latest verified checkpoint: a recorded run (J + HVP integration)

This is the requested benchmark stopping point. Older sections below are history,
not measurements of this snapshot. Raw output, source/binary/geometry hashes,
commands and machine details are in a recorded run/.
The 10% target is **not met**. No new training or accuracy claim is made.

The wide-model molecular, closed-shell physical Hessian now uses the output
Jacobian plus the slope-contracted raw-output Hessian, with the bounded-map
second derivatives and SCF response connected. Narrow models retain the pair
route; `nuclear_derivatives` still exposes every output's full Hessian. This does
not add a periodic/open-shell physical NN Hessian. The existing frozen-Fock
regression was adapted to `NetworkPath` after its old call failed to compile.

The incoming channel-blocked W-tilde layout and generic SIMD product kernel are
retained. A direct regression checks `triple_rows` against individual updates,
bit for bit, including repeated output rows, negative/zero coefficients and
non-vector-width tails (widths 1, 3, 16, 31, 32, 64, 65, 256). An additional
attempt to batch the HVP product dispatch was **rejected**: it was bit-identical
but the paired median times were water 0.1050 -> 0.1001 s, caffeine 6.6346 ->
6.6294 s, and imatinib (24 directions only) 7.3817 -> 7.9707 s. That trial is
not in the production source; see the A/B record.

#### Current measured times

Release, full unified **4/256/3**, all element slots, **79,700,131 weights**,
nonzero heads, four Rayon threads, one warmup and median of three runs.
No build or second benchmark ran concurrently. Checkpoint loading/model
initialization is outside the timed calls. The external low-rate CCCBDB fetch
remained running. CPU, compiler and memory details are saved in
environment.txt.

The following is **network-only** wall time: prediction for energy,
forward + position VJP for gradient, and all output Jacobians plus
`sum_s mu_s H(x_s)` along all 3N directions for contracted Hessian. Physics
slopes are prepared outside these timers. This is not the full NN-xTB overhead.
Each row uses its own measured ordinary g-xTB baseline with tight SCF settings
(E 1e-12, density/residual 1e-10).

| Geometry | Stage | g-xTB (s) | Network (s) | Network / g-xTB |
|---|---|---:|---:|---:|
| Water, 3 atoms | Energy | 0.003236 | 0.009918 | 306.5% |
| Water | Energy + gradient | 0.007946 | 0.020924 | 263.3% |
| Water | Every output Hessian, 9 directions | 0.279569 | 0.075919 | 27.2% |
| Water | J + contracted Hessian, 9 directions | 0.276986 | 0.099072 | 35.8% |
| Caffeine, 24 atoms | Energy | 0.197750 | 0.044391 | 22.4% |
| Caffeine | Energy + gradient | 0.379158 | 0.115704 | 30.5% |
| Caffeine | J + contracted Hessian, 72 directions | 25.528230 | 6.759133 | 26.5% |
| Imatinib, 68 atoms | Energy | 1.032254 | 0.108583 | 10.5% |

The **full production energy + gradient** route (`consistent_calculate`, default
SCF settings equal for each baseline/NN pair) also includes parameter slopes
and the changed SCF. Its total-time difference is an end-to-end cost difference,
not an isolated network scope. These default-SCF baselines must not be mixed
with the tighter-SCF table above.

| Geometry | g-xTB (s) | NN-xTB total (s) | Additional (s) | Additional / g-xTB |
|---|---:|---:|---:|---:|
| Caffeine | 0.2994 | 0.4559 | 0.1565 | 52.2% |
| Imatinib | 2.2439 | 2.6010 | 0.3571 | 15.9% |

**Full physical water Hessian:** 0.193967 s in the staged run and 0.189895 s
in an independent `NN_PERF_STAGES=total` run. Both converged; maximum response
residual 2.36e-15 and antisymmetry 1.16e-13 Eh/bohr^2; 50 path slots and six
frozen pairs. However, the corresponding g-xTB baselines were 0.154809 and
0.282664 s. The raw `hessian_additional` label is merely total minus baseline:
it changes from +0.039159 to -0.092769 s. **Neither delta is an isolated NN cost
or evidence of satisfying 10%.** The two physical implementations have different
work, and this short baseline is variable. Both measurements are retained;
no preferred baseline is selected. See the independent repeat.

Process peak RSS (includes the model, SCF work, all selected stages and returned
outputs; not incremental NN allocations): water staged 694.7 MiB, caffeine
1697.3 MiB, imatinib energy 691.3 MiB, combined production-gradient probe
818.0 MiB. No swap was reported by these runs.

Caffeine's full physical NN-xTB Hessian and every-output pair Hessian were not
timed here. Imatinib's full 204-direction Hessian was not timed: the scratch
HVP A/B used only 24 directions. No extrapolation is presented as a measurement.
Water's earlier a recorded run full-output Hessian was 0.090 s versus 0.076 s here, but
these are separate runs, not a controlled isolated speedup for one patch.

#### Verification and reproduction

Current snapshot: **174 NN library tests passed, 0 failed, 10 ignored**; **7
periodic tests passed**. These are selected NN gates, not the entire Rust suite.
Train (`--lib --tests`) and Python (`--lib`) release clippy both passed with
`-D warnings`. The new physical contracted/pair comparison retains the 1e-8
relative bar and a non-vacuous curvature check; the wide-model consistent-force
finite-difference Hessian check retains 1e-6 relative. Existing raw HVP/pair,
thread-count, nonzero/saturated-model and periodic derivative gates passed.
Ignored benchmarks and unrelated filtered tests are not counted as passes.
Logs: NN tests,
periodic tests,
train clippy,
Python clippy.

Build `cargo test --release --features train --test nn_performance --test
nn_cost_probe --no-run`, then run one benchmark binary at a time with
`RAYON_NUM_THREADS=4`, `NN_PERF_PRESET=unified`, `NN_PERF_SPECIES=all`,
`NN_PERF_REPEATS=3`, `NN_PERF_XYZ=<geometry>` and the stages in
benchmark-manifest.json.
Select `nn_overhead --exact --ignored --nocapture --test-threads=1`; for the
cost-probe binary select `what_the_nn_xtb_gradient_costs_over_g_xtb` instead.
Use `NN_PERF_STAGES=total` for the isolated water physical-Hessian repeat.
Run without profiling or concurrent compilation. Exact invocations and hashes
are in that manifest and the repeat manifest.

At this cutoff, large-direction HVP storage, physical parameter-response work,
and remaining network sweeps are still optimization candidates. They are not
claimed solved by the current connection, and no further redesign is included
in these measurements.

### What changed (implementation history)

* Position-only reverse propagation omits weight cotangents and the full-size
  parameter-gradient allocation. The training reverse pass still accumulates
  every weight derivative. Prediction avoids unused MLP caches.
* Wide channel maps and radial MLP inputs are batched; wide dense forward and
  input-adjoint maps use faer. Narrow maps use scalar dots to avoid batch-height-dependent roundoff in the exact tiny-model fragment-separability gate. Wide-map sums
  can differ in roundoff; this is not a bit-identity claim. The `forward_rows`
  and row-VJP implementation is the incoming a recorded run work, retained here.
* Second-order NN Taylor coefficients batch atoms and angular components sharing
  a degree into one faer matrix product; residual maps also use dense products, and explicit second-order product/SiLU rules.
  Coefficients retain their Taylor factorial normalization.
* Full output Hessians seed N-1 independent atoms and reconstruct the last
  atom from exact translation invariance. Every output still has a full 3N by
  3N Hessian. Since a recorded run, atom-pair passes run sequentially and parallelize
  edges, products, readouts and degree maps inside each pass. There are no coordinate finite
  differences in this production path. Periodic cells are held fixed.
* Checkpoint loading builds the same validated layout without random weight
  initialization, since every parameter is overwritten by checkpoint bytes.
  New-model initialization and the v003/v004/v005 on-disk layouts are unchanged.
  `nn.checkpoint.{load,read,layout,weights}` separate the startup costs.

### Measurement contract

`tests/nn_performance.rs` is an ignored, opt-in release benchmark. Each stage
has one excluded warmup followed by the median of three repetitions. Run it
alone, without another build or benchmark. CPU: AMD Ryzen 7 260, Linux,
rustc 1.97.1, four Rayon threads. Dense kernels use sequential faer inside
outer Rayon work (inside each pair pass since a recorded run). The model seed is 2026; final head weights are nonzero
(seed 708, scale 0.02/sqrt(readout width)) with the production encoder
initialization. These are performance fixtures, not trained accuracy models.
The default uses the full element table (79,700,131 weights). The earlier
fixture-species mode has 7,872,163 weights for water and is available only via
`NN_PERF_SPECIES=fixture`; its numbers must not be presented as full-model
measurements.

Network energy time means prediction; network gradient time includes forward
and position VJP using actual physical parameter cotangents; network Hessian
time includes all bounded output Jacobians and Hessians. It does **not** include
SCF, physical parameter adjoints, or the physical mixed/parameter Hessian chain
rule. The setup cotangent uses the independent reference Jet adjoint; its time is
printed as `NN_PERF_REFERENCE_JET_ADJOINT_S` and is not production overhead.
Production uses the newly contracted B/C adjoint. The end-to-end gradient ratio
is measured separately by `nn_cost_probe::what_the_nn_xtb_gradient_costs_over_g_xtb`. Consequently
these numbers do not establish the total NN-xTB overhead. Ordinary g-xTB uses
energy/density/residual SCF tolerances 1e-12/1e-10/1e-10 in every stage; the
energy-only baseline omits unused derivative buffers. A nonconverged baseline
Hessian is refused. Peak RSS from `/usr/bin/time -v` covers the entire process,
including initialization, baseline physics, model, caches, and outputs; it is
not NN-only allocation or a per-stage memory measurement.

### Reproduction

```sh
cargo test --release --features train --test nn_performance --no-run
RAYON_NUM_THREADS=4 NN_PERF_PRESET=unified NN_PERF_REPEATS=3 \
  cargo test --release --features train --test nn_performance -- --ignored --nocapture --exact nn_overhead
RAYON_NUM_THREADS=4 NN_PERF_PRESET=unified NN_PERF_REPEATS=3 \
  NN_PERF_XYZ=data/parity_cases/caffeine.xyz NN_PERF_STAGES=energy,gradient \
  cargo test --release --features train --test nn_performance -- --ignored --nocapture --exact nn_overhead
```

For process RSS, invoke the executable printed by `--no-run` through
`/usr/bin/time -v` after building. Initialization is excluded from stage timers
but included in process RSS. Raw logs and binary/geometry hashes are stored in `nn-unified-20260928/`.
The recorded-run logs establish the incoming implementation state. Its saved release
rlib is also linked with the same final `nn_performance.rs` harness (rustc
--test --edition=2021 -C opt-level=3) for the paired before measurements.
The after harness uses the same link options and the rebuilt current rlib.
The original a recorded run one-shot zero-head probe remains separate from that paired
nonzero-head median comparison. Earlier fixture-species measurements are
development diagnostics, not full-element-model speedup claims.

### Validation and limitations

Tolerances are fixed in the tests: dense forward/adjoint and batched input
cotangents 2e-13*(1+abs(reference)), row-batched accumulated weight cotangents
1e-12*(1+abs(reference)); dense Taylor coefficient linear maps the
same; explicit nonlinear second-order rules 2e-12*(1+abs(reference)). A four-layer
lmax=3, 64-channel model additionally compares all output Hessians contracted
with nonzero cotangents against differences of the independent position VJP,
step 1e-4, tolerance 1e-7*(1+abs(reference)), and exact 1/4-thread agreement.
The 256-channel performance runs exercise full output tensors and enforce the
existing Jet/value drift bound. They do not constitute a full-size force-FD
or SCF Hessian validation across molecules.

Remaining work includes larger-molecule NN Hessian measurements and reducing
the repeated network evaluation for pair sweeps. Full NN-xTB physical adjoints
and SCF-response overhead require separate end-to-end optimization. No result
above certifies a trained model or claims the 10% target has been met.

### Incoming a recorded run validation

Read from `~/gxtb-logs/w460_115430/`: layers/model/driver had 31
passes, one failure (disconnected fragment prediction differed by 1 ULP), and
one ignored probe. The streamed/materialized nonzero-gradient comparison
passed on water and caffeine. Physical NN Hessian: five passes, three ignored.
Periodic network: six passes. Train-feature all-target clippy passed.
These results apply to the incoming snapshot, not the final code. The new
narrow-map scalar path addresses the fragment issue and preserves legacy
forward/input-cotangent sum order without relaxing either assertion. The
channel-map VJP also gathers existing residual cotangents before accumulation
and copies the resulting block back, instead of adding a separately summed
block afterwards; the latter reassociation caused the v003 position mismatch.
The incoming profile measured mech-A at 7.35 ms and contracted B/C at 32.34 ms
on caffeine; attributing the unexplained multi-second CLI cost to mech-A is
unsupported. Model startup/IO is profiled separately by the ignored `checkpoint_startup`
test (`NN_PERF_CHECKPOINT` selects an existing full unified checkpoint).

### Follow-up: fused edges and regression protection

The incoming per-atom fused edge implementation (wide models) is retained:
radial hidden activations are cached, the wide output matrix is evaluated with
sequential faer GEMMs inside rayon atom tasks, and edge cotangents are reduced
in fixed edge order. It avoids materializing every edge/path/channel weight
and lifted-feature cotangent at once. This is a change already present in the
working tree when this follow-up began, not a newly invented benchmark path.

A correctness hole in its joint reverse sweep was fixed: requesting weight
cotangents caused an early return before position cotangents were computed.
The public weight-only and position-only calls were unaffected, but the joint
internal call silently returned zero edge position contributions. The new
`fused_edges_preserve_joint_weight_and_position_reverse` test uses a four-layer,
32-channel, lmax=3 network with nonzero final heads. It compares the joint call
with both separate calls (exact equality), all weights/coordinates with the
materialized reference (2e-12*(1+abs(reference))), and all nine water coordinates
with energy-output finite differences (h=1e-4, 2e-8*(1+abs(reference))). Restoring
the original early return in a scratch copy makes this test fail with a zero
joint position gradient versus nonzero components up to 1.26e-4. The fixed
copy passes. This verifies that the regression gate detects the actual bug.

The wide-model nuclear Hessian radial MLP now propagates value and two distance
Taylor coefficients through three-column faer products, then composes with
the complete coordinate distance Jet. Diagonal second Taylor coefficients
carry the factor 1/2; mixed coefficients receive the corresponding factor 2
when composing. No Cartesian direction or global output is dropped. The
`radial_distance_chain_matches_full_coordinate_jets` gate checks every one of
28 coefficients against direct coordinate propagation, including mixed
coefficients and distances near the cutoff, at 2e-12*(1+abs(reference)). The
existing full-output Hessian/VJP and thread-count gates remain unchanged.

A development-only full-model water comparison measured 1.883 s versus 1.826 s
for all output nuclear derivatives; the largest scaled Hessian difference was
5.97e-19. This is a small improvement, not achievement of the 10% target. A
separate experiment dispatching SIMD once per edge did not improve alternating
measurements and was discarded. Diagnostic measurements are recorded in
`nn-unified-20260928/development-kernel-probes.json`; they are not total NN-xTB
costs. Final production timings and verification are recorded below.

#### Historical follow-up measurements (before a recorded run–a recorded run)

Full 4/256/3 model, all 103 element slots, 79,700,131 parameters, nonzero heads,
four threads; median of three measured runs after one warmup. Model loading is
excluded. The direct harness uses tighter SCF tolerances than the default-SCF
production probe below, so their baseline times must not be interchanged.

| Fixture / direct network stage | g-xTB (s) | NN network (s) | NN / g-xTB |
| --- | ---: | ---: | ---: |
| Water energy | 0.003256962 | 0.011060760 | 339.6% |
| Water energy + position VJP | 0.008700064 | 0.021834621 | 251.0% |
| Caffeine energy | 0.202519212 | 0.042148434 | 20.8% |
| Caffeine energy + position VJP | 0.388989953 | 0.110333001 | 28.4% |

The physical parameter-adjoint/SCF chain is not included in those NN columns.
The production probe measures it by subtracting the ordinary g-xTB calculation
from the complete consistent NN-xTB calculation with the same default options:

| Fixture | g-xTB E + gradient (s) | NN-xTB E + gradient (s) | Additional (s) | Additional / g-xTB |
| --- | ---: | ---: | ---: | ---: |
| Caffeine (24 atoms) | 0.3093 | 0.4343 | 0.1250 | 40.4% |
| Imatinib (68 atoms) | 2.1781 | 2.6121 | 0.4340 | 19.9% |

Process peak RSS: water direct harness 804.5 MiB, caffeine direct harness
715.6 MiB, and the combined production probe 796.8 MiB. These include model
initialization and physics, not only the NN working buffers. Raw logs are
`water-current.log`, `caffeine-current.log`, and
`gradient-production-current.log`; commands, binary and source hashes are in
`current-runs.json`. These energy/gradient measurements precede the final
Hessian-only monomial optimization; those code paths were not subsequently
changed.

The 10% target is **not met** in any reported energy/gradient fixture. The
incoming a recorded run production measurements (135% caffeine / 72% imatinib) used
an earlier implementation; they are historical context, not a controlled
paired speedup experiment.

#### Hessian bottleneck and follow-up

A scoped development probe attributes most water output-Hessian time to the
symmetric product: cumulative worker times over five calls were product
21.925 s, edges 4.768 s, channel GEMMs 0.549 s, head MLPs 0.113 s; radial MLPs
0.208 s are included in the edges. Worker times overlap and are not wall times.
Precontracting fixed U coefficients with element weights using faer was tested
but not adopted: its extra coefficient buffers bought only a small speed gain
in this fixture. The retained monomial change instead copies the first full
Jet factor, avoiding an unnecessary multiplication by the unit Jet, and keeps
all subsequent factors in their original order. Its regression covers all 28
coefficients, repeated factors, orders 1/2/3, and channel widths 3/32/256.

The retained radial + monomial changes measured 1.8835 -> 1.4763 s in the same
full-model development harness, with maximum scaled all-output Hessian
difference 5.97e-19. This is approximately 22% faster but remains far from the
10% target. Full production-harness Hessian timing is reported separately;
this development result does not include physical Hessian chain-rule work.

### Follow-up: the product plan and SIMD coordinate Jets

a recorded run (log `~/gxtb-logs/w467_*`), unified model, full element
table, nonzero heads, four threads.

* **What the symmetric product actually reads.** The ignored
  `unified_product_basis_statistics` test counted, per hidden layer:
  1846 listed monomials, 2582 entries, 1555 distinct `(M, τ)` pairs; the
  `L = 0`-only last layer lists 411 monomials for 94 entries. Most listed
  monomials are read by no coefficient. `ProductPlan` keeps the 913 (165)
  read monomials and their prefixes, each formed once per atom.
* **f64 route.** Forward values are bit-identical (same products, same
  entry order). Reverse: the plan's product DAG. Imatinib, per run:
  backward product 150 → 22 ms, forward product 64 → 14 ms.
* **Coordinate Jets (output Hessian).** Species weights precontracted once
  per call (`W̃ = U W_z`, faer), the Jet product and the Jet edge sweep on
  SIMD lanes across channels. Gates: see the CHANGELOG entry.

| measurement | g-xTB (s) | NN (s) | NN / g-xTB |
| --- | ---: | ---: | ---: |
| water network Hessian (`nn_performance`) | 0.1663 | 0.1343 | 80.8 % |
| water energy / E + position VJP | 0.0029 / 0.0075 | 0.0105 / 0.0219 | 360 % / 292 % |
| caffeine energy / E + position VJP | 0.1985 / 0.3914 | 0.0406 / 0.0945 | 20.4 % / 24.1 % |
| caffeine NN-xTB E + gradient, NN part (production probe) | 0.2993–0.3016 | 0.1229–0.1251 | 40.7–41.8 % |
| imatinib NN-xTB E + gradient, NN part (production probe) | 2.1042–2.1427 | 0.3747–0.4148 | 17.8–19.4 % |

Profile of the imatinib NN part per run (worker-cumulative scopes, profiled
run): backward edges 135 ms, forward message (incl. the per-target radial
last layer) 67 ms, contracted physics slopes 84 ms (ACP 41, q-vSZP 38),
channel maps 36 ms, product 36 ms, analytic adjoints and kernel legs 21 ms,
radial hidden 10 ms, readout 7 ms. Minor page faults per NN-xTB run: 5.9k
(imatinib), 3.3k (caffeine) — the first-touch cost of the materialized edge
blocks is gone.

Static bound, stated again: the unified forward pass is 2.4 GFLOP on
caffeine and 8.1 GFLOP on imatinib; at this machine's four-core AVX2 peak
(~256 GFLOP/s) forward + position VJP alone take ≥ 28 ms and ≥ 95 ms. The
caffeine 10 % budget (30 ms, which must also hold the physics adjoints: the
contracted slopes, analytic adjoints and kernel legs measure 21 ms) is
therefore below the network's arithmetic at peak; imatinib's
(214 ms) is above it only at near-peak efficiency in every kernel.

#### a recorded run: fewer and wider Hessian passes

Diagonal pair passes removed (their blocks read from off-diagonal pairs,
coefficient for coefficient) and intra-pass parallelism (edges per target,
products and readouts per atom, channel maps per degree). All gates pass.

| measurement | g-xTB (s) | NN (s) | NN / g-xTB |
| --- | ---: | ---: | ---: |
| water network Hessian (`nn_performance`) | 0.1759 | 0.0896 | 51.0 % |
| caffeine NN-xTB E + gradient, NN part | 0.3062 | 0.1306 | 42.6 % |
| imatinib NN-xTB E + gradient, NN part | 2.1378 | 0.3849 | 18.0 % |

One Hessian pair pass (`probe_hessian_pair_pass`, unified full-element
model): water 0.053 s (4 threads) / 0.109 s (1 thread); caffeine 0.82 / 2.23 s;
imatinib 2.95 / 8.34 s. Extrapolated to all `(N−1)(N−2)/2` passes on four
threads: caffeine ~141 s, imatinib ~4600 s (extrapolations, not runs). The
g-xTB analytic Hessian of caffeine is 28.9 s (design §12 (NN-xTB performance)), so the 10 %
budget is 2.9 s: the atom-pair Taylor route is ~50× over it and grows as
`N²` passes. At a recorded run the planned replacement (the design notes NN-xTB performance step 4) was the Jacobian by
forward tangents and the slope-contracted Hessian by `3N` Hessian-vector
products, `O(N)` passes of a few forward-pass costs each.

#### a recorded run–a recorded run: channel-blocked edge sweeps, grouped radial products, the Jacobian by tangents

* **Edge sweeps.** The message sweep and its reverse now run all of an
  edge's CG entries per block of 16 (AVX2) / 32 (AVX-512) channels, sorted
  so a run of one output slot (forward) or one path (reverse) accumulates in
  registers. Single-thread A/B on one unified edge (`edge_sweep_variants_timing`,
  353 entries, k = 256, best of 5 × 400): forward 15.4 → 11.2 µs, reverse
  27.6 → 24.6 µs per edge. Gate: `the_blocked_edge_kernels_are_the_per_entry_sweeps`
  (1e-13·(1+|ref|)).
* **Radial products per atom group.** One product per ≥ 64 edges instead of
  per atom. Worker-cumulative scopes, imatinib per run: forward radial last
  layer 143 ms, reverse recompute 137 ms, reverse radial cotangent 126 ms,
  reverse sweep 301 ms, forward sweep 92 ms (CPU time over four workers).
* End to end (a recorded run): imatinib NN part 0.333 s (15.8 %) and 0.399 s
  (18.9 %, profiled run); caffeine 0.129–0.134 s (43.5–45.7 %). Within the
  run-to-run spread of a recorded run/a recorded run; no paired claim is made.
* **Atom-pair Hessian passes** (a recorded run): the radial rows `(value, d/dr,
  d²/dr²/2)` of every edge are formed once per call (bit-identical to the
  per-pass rows); one pass on one thread: caffeine 2.23 → 1.91 s, imatinib
  8.34 → 7.52 s. Stage split of a caffeine pass: edges 57 %, product 14 %,
  channel maps 24 %, skip + readout 5 %. Water network Hessian 0.090 s
  (the g-xTB baseline of that run measured 0.279 s: 32 %; 0.176 s in
  a recorded run: 51 %).
* **The Jacobian by forward tangents** (`NnModel::output_tangents`, the design notes
  NN-xTB performance step 4): exact against the atom-pair route's Jacobian for every raw
  output and direction (worst 2.8e-18 scaled; gate in `nn::model::tangent`).

## NN-xTB Hessian: the frozen part by local second-order adjoints

design §12 (NN-xTB performance), item H1. Raw logs are in this directory (`gate.txt` the
per-sector gate, `nn_hessian.txt` the NN Hessian tests, `total-*.log` the
timings, `regression.txt` the regression set before the commit).

### What replaced what

The NN-xTB Hessian is `∂²L/∂c_a∂c_b|_{P,W} + Tr(P^(a)F^(b)) − Tr(W^(a)S^(b))`
(+ the network's own curvature), `c_a` the network's path: the nucleus moves
and every parameter slot follows. Until now the frozen part evaluated the
Whole frozen functional on `nat(nat+1)/2` atom-pair `Jet<6,2,28>` seeds whose
parameter increments move every slot — `O(N⁴)`, 300 whole-functional
evaluations on caffeine.

`response::strain_frozen::path_hessian` writes the frozen functional as a sum
of local terms and takes the path Hessian by the chain rule
`WᵀGW + Σ_d β_d ∂²d + Σ_k β_k ∂²u_k`:

| Term | Variables of its local Jet |
|---|---|
| `S`, `H0` shell-pair blocks (with `W`, `P`, the Mulliken and exchange `S` adjoints) | `R_B − R_A`; `(q_EEQ, CN^basis)` of both atoms; for `H0` the exponent scales, `CN^H0`, levels, level CN slopes and Wolfsberg entries of both shells |
| ACP projector–shell blocks | `R_shell − R_projector`; `(q_EEQ, CN^basis)`; the projector atom's exponent scale |
| AES moment blocks, both gauges | `R_B − R_A`; `(q_EEQ, CN^basis)` of both atoms |
| H0-anisotropy blocks | `R_B − R_A`; `(q_EEQ, CN^basis)`; both atoms' fields |
| charge family per shell and shell pair | the Mulliken shell (and atom) charges; `R_B − R_A`; `CN^H0`; `shell_hubbard`, `hubbard`, `hubbard_derivs`, `tb3_kshell` slots |
| repulsion, D4 pairs; D4 three-body triples | Mulliken atom charges, `CN^H0` / `CN^D4`, the repulsion slots; the triples' two difference vectors and three `CN^D4` |
| AES pair interaction | both atoms' multipoles (bilinear: `T_AB`), `R_B − R_A`, `CN^H0`, `aes_dipole_scale` |
| exchange kernels `γ`, `κ_BO` | `R_B − R_A`; `hubbard` or `fock_cscale` slots |
| coordination-number pairs | `R_j − R_i` and, for `CN^H0`, the covalent-radius slots |

The Mulliken charges, the AES multipoles and the anisotropy fields are
intermediates: their rows of `W = dV/dc` come from the terms that define
them, and those terms' curvature is weighted by the intermediates'
adjoints. The EEQ-BC charges are one node: the production `R`–`R` table
plus the χ channel `−λᵀ(∂_aA)δx_b − λᵀ(∂_aC)J_χ,b + (a↔b)`, `λ = A⁻¹β`,
`δx_b = −A⁻¹CJ_χ,b`, and the χ adjoint `−Cλ` in the slot curvature. The ACP
energy is bilinear in the projector overlap (`Σ_r 2w_r (∂b_r)ᵀP(∂b_r)`), and
the unified exchange is homogeneous quadratic in `S` and linear in its
kernels, so `E_SS` and `E_Sκ` are the exchange `S` adjoint with `S` or the
kernel tuple replaced by a path derivative (`2·3N` evaluations of
`kfock_unified_with_adjoint`).

### Gates

- `path_hessian::tests::the_path_route_is_the_pair_route_sector_by_sector`:
  every placeable slot of every path class moves (water 50, ethane 124,
  cisplatin 192 slots) with dense curvatures; each of the thirteen sectors
  these functionals carry against the atom-pair route; bar 1e-10 of the
  sector's largest entry, set before the run. Worst: 1.8e-14 (water
  `charge.second`); the two absent charge sectors are zero on both routes.
- `nn::hessian` tests, unchanged to every printed digit against the pair
  route's run: Romberg difference of the consistent gradient (trained-like
  1.121e-10, wide contracted 2.613e-9, saturated 8.645e-8), untrained
  network against the g-xTB production Hessian 4.593e-10, the contracted
  route against the atom-pair network route.

### Measured (release, Linux, unified model 4/256/3, all element slots, 4 threads)

| Molecule | g-xTB Hessian (s) | NN-xTB Hessian (s) | NN / g-xTB |
|---|---:|---:|---:|
| caffeine (24), pair route with static blocks | 15.45 | 97.18 | 6.29 |
| caffeine (24), path route | 15.14 | 19.89 | 1.31 |
| water (3), path route | 0.076 | 0.209 | 2.75 |

Caffeine per NN-xTB Hessian (scopes over the run's two calls, halved):
network second derivatives 9.95 s, frozen path route 3.75 s, path Fock
3.45 s, path CPHF 2.00 s, SCF 0.45 s.

Scaling: the local terms are `O(N²)` Jets (`O(N³)` for the D4 triples) and
the contractions `O(N³)`; `G` is dense over `V` (about `40 N` rows), which is
the memory to make sparse before the 1000-atom regime.

## Static-block default checkpoint (historical)

**This benchmark predates commit 4361142 (local second-order adjoints). It does
not measure that newer H1 implementation.** The exact measured source and binary
hashes are in the manifest.

Files changed at this checkpoint: `src/jet/builder.rs`,
`src/response/strain_frozen.rs`, `src/nn/hessian.rs` (default cache, prewarming,
independent reference tests); `src/jet/static_blocks.rs` (formatting of incoming
implementation); `tests/nn_cost_probe.rs`, `docs/design.md`,
`docs/development.md#unified-nn-inference-performance` (withdrawn 10% target); `tools/scripts/fetch_cccbdb.py`
and `tests/test_fetch_cccbdb.py` (corpus-root validation). Incoming H1c and
static-block code were preserved. No the fused integral passes/G2 change is included in these timings.

The default molecular Jet seed permits fixed-centre blocks, allocated lazily.
A test-only opt-out supplies the independent Taylor reference. Cells, a cache
over its 1 GiB budget and unsupported exponent-scale expansions keep the
original integral route. Moving centres do not use static integrals.

Verification: 175 NN tests (10 ignored), 42 Jet-builder tests, six molecular
frozen-functional tests, one open-shell frozen-functional test and seven
periodic NN tests passed; train release clippy passed. Each of the 28 Taylor
coefficients of every energy sector was compared with the independent path
at 2nd order on water, ethane and cisplatin, with nonzero parameter increments
and multiplicative chains. The per-sector/per-coefficient bar was
1e-12*(1+abs(reference)); the existing total-scaled bar was also retained.
Worst total-scaled discrepancies were 4.38e-16, 8.25e-16 and 6.53e-16.
Existing gates passed without loosening tolerances or regenerating snapshots.
See test results and adjacent logs.

### Historical benchmark

Release, full unified 4/256/3, 79,700,131 weights, nonzero heads, profiler enabled.
Water: one warmup + median of 3. Caffeine: one warmup + **one measured run**.
Other builds and benchmarks were not running. The low-rate CCCBDB fetch remained
active. Tight SCF settings match the existing `nn_performance` harness.

| Molecule | Threads | g-xTB Hessian s | Full NN-xTB Hessian s | Total/base | (Total-base)/base | Process peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| water | 4 | 0.073780 | 0.200175 | 2.713 | 171.3% | 668.8 |
| water | 8 | 0.076392 | 0.225907 | 2.957 | 195.7% | 677.1 |
| caffeine | 4 | 15.447815 | 97.176054 | 6.291 | 529.1% | 1714.6 |
| caffeine | 8 | 13.683212 | 74.485813 | 5.444 | 444.4% | 2002.9 |

All reports converged. Caffeine maximum response residual 9.71e-11,
antisymmetry 1.10e-11 Eh/bohr^2; 396 slots, 300 frozen pair evaluations.
Total minus baseline is an end-to-end cost difference, not an isolated NN timer.
It was withdrawn the 10% target; ratios remain part of benchmark reporting.

The earlier a recorded run 4-thread run
was 313.071 s for NN-xTB and 13.600 s for g-xTB. The combined incoming H1c and
static-block changes reduced the measured full NN time to 97.176 s (~3.22x);
this is a historical before/after, not an isolated same-binary A/B of either
change. Profile scopes in the logs include both warmup and measured calls and
must not be added or compared directly to a single timed run. The all-molecule
atom-pair algorithm still existed at this checkpoint; 4361142 supersedes it.

### CCCBDB resume repair

The resumed command mistakenly passed `raw/cccbdb` to `--output`, which expects
the corpus root, creating `raw/cccbdb/raw/cccbdb`. Both manifests and every saved
page hash were checked. All 169 nested pages duplicated the existing 591-page
corpus; neither copy was deleted. The primary manifest was backed up and the
fetch restarted with `--output ~/nn-corpus --spacing 15`. Progress
subsequently reached 619 pages. This is an in-progress raw evaluation-data
collection, not a completed or training-ready CCCBDB set. Two offline regression
tests reject the wrong leaf path before any network request and verify normal
root-based resumption. See resume record.

## NN-xTB Hessian: fixed-centre shell-pair blocks and streamed slopes

What changed, what was measured, and what this is not. Raw logs, the
binary and source hashes (`benchmark-manifest.json`) and the test commands
(`test-results.json`) are in this directory.

### The change

1. **Fixed-centre shell-pair blocks** (`src/jet/static_blocks.rs`, on by
   default). Every pair seed of the NN-xTB Hessian evaluates the whole frozen
   functional on one geometry. A shell pair whose two centres no seed
   direction moves has fixed primitive integrals: the block is a bilinear form
   in the two shells' contraction-coefficient Jets over the unit-coefficient
   primitive blocks, and those are built once per geometry and shared by
   every seed. Stored: the raw overlap, the H0-basis scaled overlap (the
   exponent scale kept as its second-order Taylor coefficients, valid for
   Jet order <= 2 at the unit scale), the AES moment powers 1..10 about
   either centre, the H0-anisotropy dipole powers, and the ACP projector
   rows (the diatomic-frame projector scaling is linear and pre-applied).
   Budget 1 GiB; over it, on a cell, or when a kernel refuses a pair, the
   builders take their own Taylor route. The values equal the Taylor route
   up to summation order, so the value-slot bit-identity assertions of the
   builder tests became numeric (value and derivative) comparisons; the
   unrelated bit tests stay.
2. **Streamed slopes for the contracted route** (`nn::hessian::network_slopes`).
   `μ = ∂E/∂x` comes from the streamed gradient's captured adjoints (the
   analytic classes from the traced state, the mechanism-B/C classes
   contracted), on a state converged at the same shifts and tolerances, where
   the streamed route serves the molecule; otherwise the previous hybrid
   route.

This is caching. The Hessian's frozen part is still `nat(nat+1)/2`
atom-pair evaluations of the whole frozen functional; replacing it with an
analytic `O(N³)` route is open work.

### Gates (all passed, `test-results.json`)

| Gate | Result |
|---|---|
| `nn::hessian::tests::the_static_blocks_are_the_taylor_route` (every Taylor coefficient, every placeable slot, pairs (0,1), (1,1), (0,nat-1); bar 1e-12 set before the run) | water 4.38e-16, ethane 8.25e-16, cisplatin 6.53e-16 |
| `nn::` library tests | 175 passed, 10 ignored |
| `jet::builder::tests::` | 42 passed |
| `response::strain_frozen::tests::molecular_` / `open_shell_` | 6 / 1 passed |
| `tests/nn_periodic.rs` | 7 passed |
| `tests/test_fetch_cccbdb.py` (the corpus-root guard of `tools/scripts/fetch_cccbdb.py`) | 2 passed |

### Measured (release, Linux, unified model 4/256/3, all element slots)

`hessian_total` from `tests/nn_performance.rs` (`nn_overhead`), one process
per row, nothing else building or benchmarking.

| Molecule | Threads | g-xTB Hessian (s) | NN-xTB Hessian (s) | NN / g-xTB | Peak RSS |
|---|---:|---:|---:|---:|---:|
| caffeine (24), before (same binary lineage) | 4 | 13.60 | 313.07 | 23.0 | 1.74 GB |
| caffeine (24) | 4 | 15.45 | 97.18 | 6.29 | 1.76 GB |
| caffeine (24) | 8 | 13.68 | 74.49 | 5.44 | 2.05 GB |
| water (3), median of 3 | 4 | 0.0738 | 0.2002 | 2.71 | 0.68 GB |
| water (3), median of 3 | 8 | 0.0764 | 0.2259 | 2.96 | 0.69 GB |

Caffeine at 4 threads: 3.2x on the NN-xTB Hessian. Water does not gain from
8 threads (the pair count is six). The residual antisymmetry before
symmetrization is unchanged (caffeine 9.71e-11, water 2.36e-15).

Where the caffeine NN-xTB Hessian still goes (4 threads, thread-summed CPU
seconds over the two Hessian calls of the run, `NN_PERF_ALL_SCOPES=1`): the
frozen evaluations `frozen.energy_full` 721 s over 600 evaluations, of which
AES 302 s (moments 182, interactions 120), ACP 131 s, exchange 106 s, S/H0
Jet matrices 78 s, H0 anisotropy 57 s, D4 44 s; network 17.7 s, path Fock
6.9 s, path CPHF 3.8 s.

## H0-anisotropy fused value+centre pass

### Files and scope

Implementation: `src/formula/overlap.rs` (`moment_blocks_and_grad_shells_sets`),
`src/integrals/h0_anisotropy.rs` (fused pair pass, A/B switch, gates, cost
probe). Report: this file and adjacent logs (`h0-fused-20260929/`); summary:
`CHANGELOG.md`. No overlap, ACP or G2 change is included.

Each shell pair with derivative buffers built two tabulated passes: the value
multi-set pass (base + q-vSZP response sets) and the centre-derivative pass.
A `moment_1d_table` entry depends only on the primitive pair, the axis and
`(i, j, q)` — never on the run widths — so the gradient-width table holds the
value entries bit for bit. The fused kernel builds that table once and runs
both contraction loops verbatim (same nesting, scales, association); the
spherical split and the batch-to-centre scatter are shared helpers, so the
legacy wrappers are unchanged. A `cfg(test)` switch restores the two legacy
passes for same-binary A/B (bit-identical either way).

### Validation

- New gate `fused_pair_blocks_match_separate_passes_bit_for_bit`: every shell
  pair of off-axis water plus a shifted-right (image-shape) variant, non-zero
  origin; `(raw, responses)` and all six centre blocks bit-equal, with a
  non-vacuity assert on active response sets.
- Passed: 2 h0-anisotropy unit gates, 5 streamed molecular-gradient tests
  (1e-12 bar vs materialized), 19 periodic-band tests, 26 periodic
  force/stress tests, `integrals::` lib suite 111 passed with 1 pre-existing
  failure (`roks` displaced-reference SCF non-convergence, fails on the base
  commit too). cargo check --lib --tests clean (no warnings); train-feature clippy not run for this change.
- No SCF tolerance, cutoff or acceptance bar was relaxed.

### Same-binary A/B benchmark

Release; default streamed E+G (`streamed_gradient`, derivative buffers on);
one warmup then median of three per mode, no profiler. Energies agree to the
bit in every run. Per-run logs in `h0-fused-20260929/`.

| Molecule | Threads | separate s | fused s | Reduction |
|---|---:|---:|---:|---:|
| caffeine (24 atoms) | 4 | 0.323497758 | 0.335177297 | -3.61% |
| caffeine | 8 | 0.332262332 | 0.331590736 | +0.20% |
| imatinib (68 atoms) | 4 | 2.257372446 | 2.215184866 | +1.87% |
| imatinib | 8 | 1.836948517 | 1.849888812 | -0.70% |

Caffeine sits inside run-to-run noise (earlier repeats: -0.53%, +1.96% at
4/8T). Imatinib at 4 threads is positive in all three repeats (+3.45%,
+1.68%, +1.87%), about 40–80 ms of E+G wall; at 8 threads the saving is
inside noise. The win is exact (bit-identical output) rather than large.

Reproduce with `cargo test --release --lib --no-run`, then run the library
test executable alone:

```text
RAYON_NUM_THREADS=4 GE_XYZ=data/parity_cases/caffeine.xyz <lib-test-binary> \
  integrals::h0_anisotropy::tests::h0_fused_production_cost \
  --exact --ignored --nocapture --test-threads=1
```

Repeat with eight threads and
`GE_XYZ=validation/official-v2.0.1/drug/dr47_imatinib.optimized.xyz`.

### Remaining work

Overlap (`overlap.compute`: raw/scaled value+derivative+response passes over
two bases) and ACP (`acp.rows`: value+derivative pass plus a separate
response pass) keep the same duplicated-table shape and are not touched here.

(Both were fused later the same day — see
[overlap and ACP fusion report](#overlap-and-acp-fused-value--gradient--response-passes); this note is
kept as the state at the time of this change.)

### Re-measured on the v0.4.2 zip binary

After the version bump and all four the fused integral passes fusions had landed, on the 0.4.2 test
binary (same-binary A/B, median of three, energies bit-equal): caffeine
0.392831909 -> 0.370402208 s (+5.71 %, 4 threads) and 0.389859113 ->
0.368910387 s (+5.37 %, 8); imatinib 2.313752733 -> 2.282417830 s (+1.35 %)
and 2.099725893 -> 2.069079804 s (+1.46 %). Raw logs:
v0.4.2 snapshot measurements.

## Overlap and ACP fused value + gradient + response passes

### Files and scope

Implementation (contributed; completed and gated here):
`src/formula/overlap.rs` (`overlap_grad_blocks_shells_sets`: the value, the
centre-`A` gradient and any extra coefficient sets from one
`overlap_1d_table`, with the kernel bit gate
`the_fused_overlap_grad_sets_kernel_matches_the_separate_kernels_bit_for_bit`),
`src/integrals/basis.rs` (`OverlapFamilyBlocks`, `raw_overlap_family`,
`scaled_overlap_family`, `overlap_response_requests`;
`build_overlap_matrices_into` uses them), `src/integrals/periodic_band.rs`
(the families on the band builder) and `src/integrals/aux_build.rs` (the ACP
projector rows: one fused call per projector image). Raw logs are in
`overlap-acp-fused-20260929/`; summary in `CHANGELOG.md`. AES gauge reuse and
the H0-anisotropy fused pass have their own reports; G2 is not included.

Before, every shell pair with derivative buffers ran up to three tabulated
passes over the same primitive pairs — the value (plus q-vSZP response sets),
the centre derivative, and the response sets again — and the ACP rows ran a
value+gradient pass and a separate response pass per projector image. The
table entries depend only on the primitive pair, the axis and the power, so
one gradient-width table serves all of them and the contraction loops run
verbatim: every block is bit-identical to the separate passes. A test-only
switch per family restores the separate passes for same-binary A/B.

### The bug found in the half-done fused overlap

The fused scaled family (the diatomic-frame overlap `S̃` the These is built on)
finished its centre-`A` derivative blocks with the value finish — the frame
at the current bond applied to the Cartesian derivative. The frame turns with
the bond, so `∂S̃/∂A` also carries the frame derivative; the separate route
(`scaled_spherical_block_derivs_wrt_a`) gets it from
`diatomic_frame_scaled_overlap_derivs` (the channel-projector form). Seen in
a recorded run, before the fix (logs `a recorded run-prefix-*`):

- the family bit gate: the water s–s scaled pair `d/dA` differs by one ulp
  (a different formula even where the frame term vanishes);
- cisplatin streamed gradient, atom 0 x: −1.32067e-2 (separate) vs
  −1.37545e-2 (fused), a 4 % error;
- periodic band finite differences: scaled overlap derivative 7.199e-4
  (analytic) vs 7.850e-4 (FD).

Fix: the finish of the separate route is factored out as
`aux_build::scaled_spherical_derivs_from_cartesian` and the fused family calls
it with the fused kernel's Cartesian value and gradient (bit-equal to the
separate kernels' by the kernel gate); the value keeps the value finish.
Also fixed on the way: the per-pair `raw` product shadowing the `raw` closure
in the fused kernel, the missing lifetimes of `overlap_response_requests`,
the periodic band builder reading its A/B switch after the pair closure had
captured it, two doc comments orphaned onto `thread_local!` items, and a
needless borrow in the H0-anisotropy fused pass (train clippy).

### Validation

- `integrals::basis::tests::fused_overlap_families_match_the_separate_passes_bit_for_bit`:
  every shell pair of off-axis water and of cisplatin, each right shell also
  shifted off its atom (the periodic-image shape), raw and scaled, q
  responses on: value, the three centre derivatives and the four response
  blocks equal to the bit; 1414 offsite families and 6032 response blocks
  compared (non-vacuity asserted).
- `the_fused_overlap_families_leave_the_streamed_gradient_bit_identical`:
  cisplatin energy and every gradient component equal to the bit; a counter
  proves the separate switch reached the builder.
- `integrals::aux_build::chunk_gates::the_fused_acp_pass_is_the_separate_passes_bit_for_bit`:
  water, cisplatin, NaCl cell; the base matrix and every word of the
  materialized and the contracted `∂B/∂R`.
- Suites after the fix (a recorded run): the kernel gate, `integrals::h0_anisotropy`
  (2), `integrals::aes_build` (2), `integrals::periodic_band` (19),
  `integrals::aux_build` (2), `integrals::tests` (25),
  `streamed_molecular_gradient` (5), `pbc_forces_stress` (26), `nn_periodic`
  (7): all pass. No tolerance, cutoff or bar was changed.

### Same-binary A/B benchmark (a recorded run)

Release; default streamed E+G (`streamed_gradient`, derivative buffers on);
one warmup then the median of three per mode; energies equal to the bit in
every run. Each probe switches one family, so its "separate" column includes
the other fused passes and the two families' savings are not additive. The
earlier a recorded run/a recorded run timings are void: the two runs overlapped on one build
tree.

| Molecule | Threads | overlap separate s | fused s | saving | ACP separate s | fused s | saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| caffeine (24 atoms) | 4 | 0.2847 | 0.2904 | −2.0 % | 0.2826 | 0.2636 | 6.7 % |
| caffeine | 8 | 0.2742 | 0.2685 | 2.1 % | 0.2942 | 0.2861 | 2.8 % |
| imatinib (68 atoms) | 4 | 1.9793 | 1.7959 | 9.3 % | 1.8212 | 1.8001 | 1.2 % |
| imatinib | 8 | 1.5635 | 1.5290 | 2.2 % | 1.7183 | 1.6028 | 6.7 % |

Run-to-run noise at these sizes is a few percent (the caffeine 4-thread
overlap row sits inside it; the load average was 2.4–3.6 during the runs).
The saving is exact — bit-identical output — rather than large.

Reproduce with `cargo test --release --features train --lib --no-run`, then
the library test executable alone:

```text
RAYON_NUM_THREADS=4 GE_XYZ=data/parity_cases/caffeine.xyz <lib-test-binary> \
  integrals::basis::tests::overlap_fused_production_cost --exact --ignored --nocapture --test-threads=1
RAYON_NUM_THREADS=4 GE_XYZ=data/parity_cases/caffeine.xyz <lib-test-binary> \
  integrals::aux_build::chunk_gates::acp_fused_production_cost --exact --ignored --nocapture --test-threads=1
```

and with eight threads and
`GE_XYZ=validation/official-v2.0.1/drug/dr47_imatinib.optimized.xyz`.

### Re-measured on the v0.4.2 zip binary

After the version bump and all four the fused integral passes fusions had landed, on the 0.4.2 test
binary (same-binary A/B, median of three, energies bit-equal): overlap
caffeine 0.363750785 -> 0.346276208 s (+4.80 %, 4 threads) and 0.381626091 ->
0.365995880 s (+4.10 %, 8); imatinib 2.413710193 -> 2.283534869 s (+5.39 %)
and 2.191512331 -> 2.044124270 s (+6.73 %). ACP caffeine 0.357611735 ->
0.346033985 s (+3.24 %, 4 threads) and 0.363237039 -> 0.376567105 s (-3.67 %,
8); imatinib 2.355800389 -> 2.188038783 s (+7.12 %) and 1.713561108 ->
1.764901241 s (-3.00 %, 8; the 8-thread cells sit inside the run noise of
these sizes). Raw logs:
v0.4.2 snapshot measurements.

## AES derivative gauge reuse

### Files and scope

Implementation: `src/integrals/aes_build.rs`. Regression tests and opt-in A/B
benchmark: `src/integrals/aes_build/tests.rs`. Report: this file and adjacent
audit logs; summary: `CHANGELOG.md`.
Base commit: **4361142**, with the previously unvalidated AES draft completed
and tested. Unrelated pending files were preserved. No G2, H0-anisotropy,
overlap or ACP optimization is included in this change.

The materialized and streamed production gradients both consume the AES atomic
multipole derivative builder. Its two consecutive gauge items for one shell
pair/image are now processed together. One left-origin integral pass includes
the overlap, dipoles and second moments; the right-origin quantities follow
from the exact binomial shift with delta = O_left - O_right. The coefficient
response moments use the same shift for all four left/right q/CN legs. Same-atom
Cartesian geometry legs remain zero while coefficient response is retained.
Merging remains in the original item order. Energy/value integrals and the
separate periodic strain-derivative machinery are unchanged.

Centre derivatives hold both origins independent and fixed. The moving-origin
contribution is scattered separately exactly once; differentiating delta again
in that scatter would double-count it. The right-origin derivative is
`-p_k M_(p-e_k)` at the right origin. This preserves the translation rule and
supports non-home periodic images, including same-atom images.

### Validation

- New two-gauge/independent-integral gate: all geometric components of nine
  moments and all enabled coefficient responses; water and cisplatin (s/p/d),
  q response enabled/disabled, non-home different-atom and same-shell images.
  Fixed bar: **2e-12*(1+abs(reference))**, with finite-value, translation-rule
  and non-vacuity assertions.
- New production gate: cisplatin energy bit-identical to the independent-gauge
  reference; gradient within the same fixed bar; 1/4-thread outputs bit-identical.
- Passed: 2 new gates, 25 existing integral tests, 175 NN tests, 5 streamed
  molecular-gradient tests, 26 periodic force/stress tests (including FD
  references), 7 periodic NN tests. **240 passed**; 10 NN tests and the new
  performance probe were ignored, not counted as passes. This is a selected
  relevant suite, not the entire repository suite.
- Train release clippy (`--lib --tests`, `-D warnings`) passed. Python release
  clippy result is recorded in `clippy-python.log`.

See test manifest and individual logs.
No SCF tolerance, cutoff, FD acceptance bar or numerical precision was relaxed.

### Same-binary A/B benchmark

Release; one excluded warmup then median of three per stage, no profiler, no
concurrent builds/benchmarks. An independent-gauge test-only switch uses two
integral evaluations with the same current pair-unit scheduling, isolating the
reuse change rather than comparing unrelated executables. The old and new
runs use identical SCF options and geometries. The low-rate CCCBDB fetch stayed
active. These are measurements on this PC, not hardware-independent guarantees.

NN-xTB uses full unified **4/256/3**, all **79,700,131 weights**, encoder seed
2026, nonzero final heads seed 708 at 0.02/sqrt(readout width). Initialization
is outside the timers. These are cost fixtures, not qualified trained models.

| Molecule | Threads | g-xTB before s | g-xTB after s | Reduction | NN-xTB total s | Additional s | Additional / new g-xTB |
|---|---:|---:|---:|---:|---:|---:|---:|
| caffeine (24 atoms) | 4 | 0.304668 | 0.273168 | 10.34% | 0.411171 | 0.138003 | 50.52% |
| imatinib (68 atoms) | 4 | 2.111254 | 1.980676 | 6.18% | 2.315458 | 0.334782 | 16.90% |
| caffeine | 8 | 0.282881 | 0.267782 | 5.34% | 0.396769 | 0.128987 | 48.17% |
| imatinib | 8 | 1.672242 | 1.570675 | 6.07% | 1.901759 | 0.331084 | 21.08% |

Times include energy **and** gradient. Additional = full NN-xTB time minus new
ordinary g-xTB time; it includes parameter response and changed SCF cost, not
only the neural-network timer. It was withdrawn the 10% target. Ratios remain
reported and may rise when the ordinary g-xTB denominator improves.

Process peak RSS, including the NN model and all sequential stages: caffeine
4/8 threads 730.2/789.3 MiB; imatinib 839.8/917.2 MiB. No swaps were reported.

Exact source/binary/geometry hashes and commands are in
benchmark-manifest.json.
Reproduce with `cargo test --release --features train --lib --no-run`, then run
the library test executable alone:

```text
RAYON_NUM_THREADS=4 GE_XYZ=data/parity_cases/caffeine.xyz <lib-test-binary> \
  integrals::aes_build::tests::paired_gauge_production_cost \
  --exact --ignored --nocapture --test-threads=1
```

Repeat with eight threads and
`GE_XYZ=validation/official-v2.0.1/drug/dr47_imatinib.optimized.xyz`.

### Remaining work

G2 is not implemented by this patch. Its per-atom/per-shell Mulliken second
matrices remain materialized, and the dense CC contraction remains unchanged.
Aggregating its charge adjoints must retain the first-derivative cross terms
of nonlinear charge energies and the diagnostic per-term decomposition.
The separate H0-anisotropy, overlap and ACP gradient work also remains.
The earlier [static-default benchmark](#static-block-default-checkpoint-historical) predates
4361142 and must not be presented as the current local-adjoint H1 performance.

(All three of the gradient pieces named above were fused later the same day —
see [H0 fusion report](#h0-anisotropy-fused-valuecentre-pass) and
[overlap and ACP fusion report](#overlap-and-acp-fused-value--gradient--response-passes); this note is
kept as the state at the time of this change.)

### Re-measured on the v0.4.2 zip binary

After the version bump and all four the fused integral passes fusions had landed, on the 0.4.2 test
binary (same-binary A/B, median of three, energies bit-equal): imatinib
2.368660791 -> 1.972130173 s (+16.75 %, 4 threads) and 1.929752838 ->
1.738202444 s (+9.93 %, 8); caffeine 0.325579709 -> 0.294209182 s (+9.64 %,
4) and 0.311711650 -> 0.307834709 s (+1.24 %, 8). One first-pass caffeine
4-thread cell measured -14.0 % (inverted against every earlier measurement
of this change) and was re-run; see the raw logs and the noise note in
v0.4.2 snapshot measurements. The caffeine AES saving is
not resolvable to better than a few percent on the measurement host; imatinib is.

## v0.4.2 snapshot re-measurement

The four the fused integral passes production-cost probes re-run on the bumped **0.4.2** test
binary (`cargo test --release --features train --lib --no-run`, executable
`gxtb_rs-09e391e8c3ea2bc2`), after the version bump and after all four fused
passes had landed. Same-binary A/B: one warmup, then the median of three per
mode, no profiler, `--test-threads=1`, fixed `RAYON_NUM_THREADS`; each probe
switches one family, so the savings are not additive. Energies are bit-equal
in every run (asserted inside each probe). Nothing else ran on the box except
the one AES caffeine cell noted below.

Reduction is `+` = faster (fused/paired), `-` = slower. Run-to-run noise at
these sizes is a few percent.

### H0-anisotropy fused (`integrals::h0_anisotropy::tests::h0_fused_production_cost`)

| Molecule | Threads | separate s | fused s | reduction |
|---|---:|---:|---:|---:|
| caffeine (24 atoms) | 4 | 0.392831909 | 0.370402208 | +5.71 % |
| caffeine | 8 | 0.389859113 | 0.368910387 | +5.37 % |
| imatinib (68 atoms) | 4 | 2.313752733 | 2.282417830 | +1.35 % |
| imatinib | 8 | 2.099725893 | 2.069079804 | +1.46 % |

### overlap fused (`integrals::basis::tests::overlap_fused_production_cost`)

| Molecule | Threads | separate s | fused s | reduction |
|---|---:|---:|---:|---:|
| caffeine | 4 | 0.363750785 | 0.346276208 | +4.80 % |
| caffeine | 8 | 0.381626091 | 0.365995880 | +4.10 % |
| imatinib | 4 | 2.413710193 | 2.283534869 | +5.39 % |
| imatinib | 8 | 2.191512331 | 2.044124270 | +6.73 % |

### ACP fused (`integrals::aux_build::chunk_gates::acp_fused_production_cost`)

| Molecule | Threads | separate s | fused s | reduction |
|---|---:|---:|---:|---:|
| caffeine | 4 | 0.357611735 | 0.346033985 | +3.24 % |
| caffeine | 8 | 0.363237039 | 0.376567105 | -3.67 % |
| imatinib | 4 | 2.355800389 | 2.188038783 | +7.12 % |
| imatinib | 8 | 1.713561108 | 1.764901241 | -3.00 % |

The 8-thread cells sit inside the run noise of these sizes (the same probe
measured +2.8 % / +6.7 % there earlier the same day,
[overlap and ACP fusion report](#overlap-and-acp-fused-value--gradient--response-passes)).

### AES gauge reuse (`integrals::aes_build::tests::paired_gauge_production_cost`)

"independent" = the test-only forced two-gauge route, "paired" = the
production default. NN-xTB total and the additional-over-new-g-xTB ratio ride
along in the raw logs.

| Molecule | Threads | independent s | paired s | reduction |
|---|---:|---:|---:|---:|
| caffeine | 4 | 0.325579709 * | 0.294209182 * | +9.64 % |
| caffeine | 8 | 0.311711650 * | 0.307834709 * | +1.24 % |
| imatinib | 4 | 2.368660791 | 1.972130173 | +16.75 % |
| imatinib | 8 | 1.929752838 | 1.738202444 | +9.93 % |

\* The first pass of both caffeine cells
(`v042-aesgauge-caffeine-{4t,8t}-firstpass.log`) measured 0.337072288 ->
0.384416427 (**-14.0 %**, inverted against every earlier measurement of the
same change: +10.3 % in [AES gauge reuse report](#aes-derivative-gauge-reuse)) and
0.334841541 -> 0.308705627 (+7.80 %). A same-parameters re-run minutes later
(`v042-aesgauge-caffeine-{4t,8t}-rerun.log`, CSV-line captures) gave the rows
above. The -14 % cell is run noise (a transient load on the box); the re-run
values are the ones to quote. The caffeine AES saving is not resolvable to
better than a few percent on the measurement host either way; imatinib is.

### Reproduce

```text
cargo test --release --features train --lib --no-run
RAYON_NUM_THREADS=4 GE_XYZ=data/parity_cases/caffeine.xyz <lib-test-binary> \
  integrals::h0_anisotropy::tests::h0_fused_production_cost \
  --exact --ignored --nocapture --test-threads=1
```

Repeat with eight threads, with
`GE_XYZ=validation/official-v2.0.1/drug/dr47_imatinib.optimized.xyz`, and
with the other three probes (`integrals::basis::tests::overlap_fused_production_cost`,
`integrals::aux_build::chunk_gates::acp_fused_production_cost`,
`integrals::aes_build::tests::paired_gauge_production_cost`).

## The primitive-cell Fock block-sparse storage and the 1024-atom target — design for review

Status: design, reviewed; nothing here is implemented yet.

**Decided** (the three asks of §0, all as
proposed):

1. **Route.** the dense-memory steps first. The block-sparse Γ storage (the block-sparse storage) is deferred
   until a system above ~3000 atoms is in scope. The original k-point the primitive-cell Fock
   (the primitive-cell k points) stays in the plan.
2. **Tolerance policy.**
   * the packed residual history (class B): ≤ 1e-12 Eh total energy and ≤ 1e-10 Eh/bohr gradient
     against the unchanged route. Off by default until its gate passes,
     switchable off, and forced off in every Richardson/the periodic AES F_R finite-difference
     gate.
   * the mixer-capacity cap (class C): gated on the final quantities (energy ≤ 1e-10 Eh at the
     SCF tolerance) and on the iteration count.
3. **Acceptance.** The 1024-atom acceptance includes the streamed gradient
   (ΣF ≤ 1e-10). The the gradient steps are part of the route and are designed after
   the dense-memory steps have been measured.

Related decision (same day): the adaptive image cap `√(36.8/μ_min) + 1`
applies to the S/H0 band cutoff (`periodic_band.rs`, 40 bohr today) as well
as to the AES moment images. For NaCl that is ~53 bohr, so expect ~2.3× the
band images by volume. The Γ-folded S, S̃ and H0 stay `nao²`, so the dense
counts below do not change; the band builder's time and its per-image
transients grow.

Numbers come
from `docs/perf/census-2026-09-24.json` (the memory census and its static
model), from the q-vSZP exponents in `data/parameters/qvszp_basis.tsv`, and
from exact minimum-image pair counts of the fixture. The measured element
sparsity at 54 / 128 / 250 atoms is in §2.3.

### 0. Summary and what is asked of the reviewer

**Finding 1: at 1024 atoms the fixture is not sparse.** The q-vSZP valence
shells are diffuse: the Na 3s / 3p primitives have exponents 0.0268 / 0.0264
bohr⁻², and a Na–Na overlap `exp(−μ r²)` with `μ = α/2` falls to 1e-10 only
at 41.5 bohr. The 1024-atom cell's largest minimum-image distance is 42.6
bohr. So the overlap range is as large as the cell. Under the conservative
primitive bound of §2, 65 % (τ = 1e-8) to 87 % (τ = 1e-16, the band
builder's current screen) of the atom-pair blocks of S, S̃ and H0 stay. The
measurement agrees (§2.3). At 250 atoms, S still reaches 6e-3 at 20–24 bohr,
and H0 follows S. P shows no decay out to 28 bohr: 92 % of its elements
exceed 1e-12, and F's fill is 82 %. Block-sparse storage therefore saves at
most 0.5–1.7 dense matrices (M) of the ~40–45 M that the energy-only SCF
holds at its peak after the bit-identical series (the bit-identical series). The storage pays from
about 3000 atoms up: 30–58 % fill at 3456 atoms, 13–27 % at 8192.

**Finding 2: the dense core stays dense either way.** A
diagonalization-based SCF keeps P, F, the mixer history, the exchange stage
and the eigensolver dense (§3). Those objects decide whether 1024 atoms fit,
and sparse storage does not touch them.

**Consequence.** For 1024 atoms on this VM the lever is a set of
**dense-core reductions** (the dense-memory steps of §6), not block-sparse storage. By
the projection (§7), recalibrated on this branch's measured series, the
energy-only SCF meets the ~26 M budget at the lower end after the packed residual history (class B).
At the upper end it is still ~2 M over after the mixer-capacity cap (class C). The streamed
gradient needs its own reductions (the gradient steps), which are designed after
the dense-memory steps have been measured. The primitive-cell Fock in its original the design notes scope
(primitive-cell `F(T)`, `S(T)`,
`P(T)` over images, for the k-point route: the primitive-cell k points) is unaffected by this finding
and stays valuable.

**Asks:**

1. Accept the change of route for the 1024 target: the dense-memory steps first; the
   block-sparse Γ storage (the block-sparse storage) deferred until a system above ~3000 atoms
   is in scope. Alternatively, keep the block-sparse storage as planned, knowing it saves ≤ 1.7
   M at 1024.
2. Choose the tolerance policy for the non-bit-identical the dense-memory steps (the packed residual history, class B; the mixer-capacity cap mixer capacity or precision, class
   C). The proposal: ≤ 1e-12 Eh total energy and ≤ 1e-10 Eh/bohr gradient
   against the unchanged route. Each stage is off by default until its gate
   passes and can be switched off, and every Richardson/the periodic AES F_R
   finite-difference gate forces it off. A mixer-history change moves the SCF
   path, not the fixed point, so class C is gated on the final quantities
   (energy ≤ 1e-10 Eh at the SCF tolerance) and on the iteration count.
3. Confirm the 1024 acceptance includes the streamed gradient (the ladder
   pass requires the sum of forces ≤ 1e-10). If it does, the gradient steps are
   part of the route, and they are the larger piece of work.

### 1. Target and budget

* **Acceptance:** rattled NaCl (0.05 bohr), Γ supercell, 1024 atoms,
  `nao = 6656`, energy + streamed gradient. VmHWM ≤ 9.0 GiB on the 11.68 GiB
  VM, run alone under `ladder_lock.sh` in a `MemoryMax=9.5G` scope.
* **Unit:** M = one dense `nao²` f64 matrix = 338 MiB at 1024 atoms, so the
  budget is 27.3 M. The binary, faer's per-thread GEMM pages (up to 16 × 32
  MiB, touched as used) and the small allocations take ~0.3–0.5 GiB, which
  leaves **~26 M** for matrices.
* A rattled supercell has no primitive cell, so the 1024-atom target is a Γ
  problem. The original the primitive-cell Fock scope (primitive-cell images for the k-point
  route; a prerequisite for Route A, the rotating-frame spin spiral and finite-q excited states) is the primitive-cell k points.

### 2. The sparsity model

#### 2.1 Static bound

A shell-pair block at distance r is bounded by its slowest primitive pair,
`exp(−μ r²)` with `μ = ab/(a+b)` from the smallest exponent of each shell.
This is the bound `aes_build::shell_pair_overlap_negligible` already uses.
The radius beyond which the bound is below τ:

| pair | μ (bohr⁻²) | τ = 1e-8 | 1e-10 | 1e-12 | 1e-16 |
|---|---|---|---|---|---|
| Na–Na | 0.0134 | 37.1 | 41.5 | 45.4 | 52.5 |
| Na–Cl | 0.0213 | 29.4 | 32.9 | 36.1 | 41.6 |
| Cl–Cl | 0.0515 | 18.9 | 21.1 | 23.2 | 26.7 |

Other elements, same-element radius at τ = 1e-10: H 25.8, C 24.3, N 25.4,
O 22.1, Mg 30.2, Si 26.6, Fe 49.8 bohr. The Na value is not exceptional.
Near 1000 atoms, q-vSZP overlaps reach a large part of any cell.

#### 2.2 Fill of the fixture

These are exact minimum-image atom-pair counts. They give the fraction of
atom-pair blocks the bound keeps; AO-pair fractions are the same within a few
percent, since Na and Cl both carry 3 shells.

| atoms | largest min-image distance (bohr) | τ = 1e-8 | 1e-10 | 1e-12 | 1e-16 |
|---|---|---|---|---|---|
| 128 | 21.3 | 1.00 | 1.00 | 1.00 | 1.00 |
| 250 | 26.6 | 0.92 | 0.97 | 1.00 | 1.00 |
| 432 | 32.0 | 0.85 | 0.91 | 0.95 | 0.98 |
| **1024** | **42.6** | **0.65** | **0.76** | **0.82** | **0.87** |
| 2000 | — | 0.38 | 0.50 | 0.63 | 0.78 |
| 3456 | — | 0.22 | 0.30 | 0.41 | 0.58 |
| 8192 | — | 0.09 | 0.13 | 0.17 | 0.27 |

The contracted values can sit below the bound. The diffuse Na 3s
primitive's raw coefficient is `0.90 − 0.77·q_eff` (before normalization),
so a positive effective charge shrinks it. A factor of 10 in the prefactor
moves the Na–Na radius from 41.5 to 39.3 bohr at τ = 1e-10, which still
covers 97–100 % of the Na–Na pairs at 1024 atoms. The EHT shell-polynomial
prefactor makes H0's tail decay more slowly than the Gaussian (which is why
the band cutoff is 40 bohr), so the bound does not apply to H0; §2.3
measures it.

#### 2.3 Measured

`jetdump sparsity_<n>` (a scratch probe on pure main 9235134; energy-only
SCF, derivative buffers off; ideal rocksalt lattice; run in a
4 GiB memory-capped scope) prints, for S, S̃, H0, F and P, the largest
`|M_μν|` per 4-bohr bin of minimum-image atom distance, and the fraction of
AO pairs above each threshold. 54 atoms: 16 s, 0.10 GiB. 128 atoms: 51 s,
0.49 GiB. 250 atoms: 181 s, 1.79 GiB.

Largest element per distance bin at 250 atoms (the 128-atom run agrees to
two digits wherever both have pairs):

| bin (bohr) | 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 |
|---|---|---|---|---|---|---|---|
| atom pairs | 250 | 4500 | 9500 | 16500 | 23000 | 8500 | 250 |
| S | 1.0 | 0.35 | 0.25 | 8.8e-2 | 3.9e-2 | 6.1e-3 | 1.1e-6 |
| S̃ | 1.0 | 0.67 | 0.51 | 0.17 | 7.1e-2 | 1.0e-2 | 8.7e-7 |
| H0 | 0.34 | 0.15 | 8.3e-2 | 3.2e-2 | 1.7e-2 | 3.4e-3 | 8.1e-7 |
| F | 0.86 | 0.32 | 0.10 | 3.2e-2 | 1.7e-2 | 2.6e-3 | 2.8e-4 |
| P | 2.0 | 0.12 | 6.5e-2 | 1.6e-2 | 3.1e-2 | 1.3e-2 | 6.5e-3 |

Fraction of AO pairs above τ at 250 atoms:

| | 1e-4 | 1e-6 | 1e-8 | 1e-10 | 1e-12 | 1e-14 |
|---|---|---|---|---|---|---|
| S | 0.27 | 0.44 | 0.51 | 0.54 | 0.58 | 0.60 |
| H0 | 0.23 | 0.42 | 0.49 | 0.52 | 0.55 | 0.58 |
| F | 0.28 | 0.65 | 0.74 | 0.74 | 0.82 | 0.96 |
| P | 0.55 | 0.71 | 0.74 | 0.76 | 0.92 | 1.00 |

Reading:

* **S, S̃ and H0 still reach 1e-2 at 20–24 bohr.** From 16–20 to 20–24
  bohr S falls by a factor ~6.4. At the Na–Na Gaussian rate (§2.1) it drops
  to ~1e-10 only at ~42 bohr, the edge of the 1024-atom cell. The 24–28 bohr
  bin at 250 atoms holds only the 250 most distant pairs; the sharp drop
  there (1.1e-6) fits Cl–Cl pairs (μ = 0.0515), not Na–Na.
* **The ~40 % of S below 1e-14 is symmetry, not decay.** The fraction of
  S elements below 1e-14 is already ~45 % at 54 atoms, where every pair lies
  within 16 bohr: in the ideal lattice many s–p and p–d components vanish.
  The rattled acceptance fixture (0.05 bohr) makes them small but nonzero.
  Block storage keeps them anyway, because a block is kept whole.
* **P does not decay over this range.** Its largest element is 1.6e-2 at
  12–16 bohr and 6.5e-3 at 24–28 bohr, and 92 % of its elements exceed 1e-12
  at 250 atoms. F is 82 % filled at 1e-12.

So the measurement is sparser than the bound nowhere that matters. At 1024
atoms, S, S̃ and These are ≥ 65 % filled at τ = 1e-8 and P and F are
effectively dense.

#### 2.4 Why the pattern is not sparse today either

The band builder's inclusion rule (`periodic_band::band_pair_image_included`,
the single-convention owner) always includes the home image of every
atom pair, whatever the distance: the exact molecular limit depends on it. A
Γ fold therefore computes all `nat²` pair blocks. A storage that keeps every
computed block (class A below) is dense for S, S̃ and H0 at Γ by
construction, and any saving needs a screen on home blocks (class B). By
§2.2 even that screen keeps 65–87 % at 1024.

### 3. The dense core

**Measured after this branch's eight bit-identical commits** (
128 atoms; memtrack and `scaling_probe`; the energy bits equal main's):

* The energy-only SCF VmHWM is 355 MiB at 128 atoms and 1310 MiB at 250
  (main: 502 / 1867), i.e. 67 / 65 M against main's 95 / 93 M.
* The SCF peak has **moved from the exchange stage to the
  diagonalization**. The live set there, in M at 128 atoms:
  * AES cache 15.8;
  * mixer histories (5 entries) 15 + 1 extrapolation;
  * diagonalization transients 9.1 (Cholesky factor 1, EVD 4.1, three faer
    copies 3, the occupied outer product 1);
  * geometry and cycle locals 6.6;
  * AO exchange kernels 3;
  * ACP 2.9;
  * SCF state 1;
  * small kernels 0.5.

  That is ~56 M scaling with nao², plus ~12 M of constant faer workspace
  (32 MiB buffers, negligible at 1024 atoms).
* the eigen-transient release targets the diagonalization transients. Otherwise the table below
  (the Fock-build phase, census model) and the measured phase shrink under
  the same items.

The components at the Fock-build phase (census model), after each planned
bit-identical item:

| object | M now | after the bit-identical series (§6) | why it stays |
|---|---|---|---|
| S, S̃, H0, anisotropy, `H_core` | 5 | 5 (4 after the unstored H_core) | geometry; ≥ 65 % filled (§2) |
| duplicates (ScfInput S / `H_core`, potential S) | 3 | 0 (H4 moves; item 12 shares the potential's S) | — |
| AO exchange kernels (+ clones, MFX overlap) | 7 | 0 (survey items) | shell-level after H7 |
| ACP projector (+ clone), Hamiltonian memo | 4.8 | 2.9 | projector is `nproj × nao` |
| AES moment cache | 15.6 | 9 → 0 (the per-cycle AES recompute) | recomputed per cycle in the per-cycle AES recompute |
| SCF state: P, next P, mixed F, Fock memo, Cholesky factor | 6 | 5 | dense eigensolver in and out |
| mixer history, capacity 6 (+2 extrapolation) | 17–20 | 14 (H5: F, D packed) | residual not bitwise antisymmetric |
| Fock-build transients (accumulator, AO λ, exchange stage) | 26.6 | ~9.3 (survey items) | `S·P`, `½S·P·S`, MFX Hadamard stages are dense |
| **sum** | **86–94** (components 91.1) | **41–49** (components 45.2) | |

### 4. The storage type (for the block-sparse storage, if kept)

`BlockSparse` stores shell-pair blocks under a pattern:

* rows by shell, a CSR-like list of the column shells present per row, each
  block contiguous (`ao_count(row) × ao_count(col)`), one allocation per
  matrix. No per-block `Matrix`: in the AES cache the census found 1–4
  million small allocations costing ~40 % on top of the data;
* a symmetric matrix stores the `row ≤ col` blocks once;
* one `Arc` pattern shared by S, S̃, H0, the anisotropy and `H_core`, which
  the band builder emits over the same pair set;
* `to_dense`, `add_to_dense(&mut Matrix, scale)`, `trace_dense(&Matrix)`,
  `mul_dense` / `dense_mul` (for `S·P`, `P·S`), each walking the blocks in
  the dense row-major order of the operation it replaces.

**Classes.**

* **A: storage only, bit-identical.** The pattern keeps every block the
  dense builder computes. A consumer skips only exactly-zero entries, which
  is bit-identical for finite data: an accumulator started at +0.0 never
  becomes −0.0, and `x + (±0.0) = x` for every other `x`. The gate asserts
  finiteness, since a NaN outside the pattern would no longer propagate.
  Gates: `to_bits` of every dense view, bit-parity strict, end-to-end dumps.
* **B: screened.** Tolerance gate ≤ 1e-12 Eh energy and ≤ 1e-10 gradient
  against the unscreened route at 16 / 54 / 128 atoms. Off by default,
  switchable, forced off by the FD gates.
* **C: convergence path.** Gated on the final quantities, never on bits.

### 5. Consumers and how each would be served

| consumer | reads | served by |
|---|---|---|
| SCF core (`integrals::scf_drivers`, `potential`, exchange stage, level shift, commutator) | S, `H_core`, kernels, P, F | ported |
| charge-potential Fock map (`scf::add_shell_potential_to_ao`) | S | ported (the term has S's pattern) |
| AES Fock and moment cache (`aes_build`) | moment blocks | ported: per shell pair already (H3a gives it this layout) |
| ACP (`aux_build`, the Hamiltonian memo) | projector overlap | ported: projectors are local |
| eigensolver | S (Cholesky), F | boundary: dense |
| streamed gradient (`calculator::streamed_gradient`, assembly legs) | adjoints × derivative families | ported; the families already arrive as blocks through `DerivativeSink` |
| materialized gradient, stress, Hessian, cubic/quartic, response, DFPT, phonons, magnetic, spin, properties (113 files read `.overlap`, 126 `.density`, 68 `.fock`) | dense S, S̃, H0, P, F | boundary: an accessor materializes the dense matrix on first use; none of these runs at 1000 atoms |
| Python / CLI surfaces | state fields | boundary; the surface commit belongs to main |

The public fields (`GeneratedScfState::{overlap, scaled_overlap, h0}`,
`ElectronicState::{overlap, h0_hamiltonian, ...}`) become accessors. Item 12
(sharing the duplicated state copies) moves every reader onto an
`Arc`/accessor seam first; that seam serves both the dense-memory steps and the first block-sparse step.

### 6. Staged plan

the dense-memory steps first. The block-sparse steps are optional at 1024; the primitive-cell k points is the
original the primitive-cell Fock scope.

| Item | content | class | gate |
|---|---|---|---|
| the bit-identical series | the bit-identical series (the bit-identical items of the performance survey) | A | `to_bits` per commit; dumps vs main |
| the eigen-transient release | diagonalization transients (`scf::GeneralizedEigenContext::eigen`): the left-solved copy, the transposed work copy and the orthogonalized Fock are released once the next one is formed; the eigenvector back-transform converts in place | A | SCF `to_bits` |
| the unstored H_core | `H_core` not stored: the SCF Fock starts from `H0 + aniso` each cycle (the same single addition, same operand order) | A | SCF `to_bits` |
| the per-cycle AES recompute | AES moment blocks recomputed per SCF cycle instead of cached (deterministic builder); time cost measured first | A | SCF / gradient `to_bits` |
| the exchange-stage fusion | exchange-stage fusion: form `P3` and `½S·P3` before `P2`/`Kbase`, accumulate `T` in place, write the Fock from `Kstage` into the accumulator | A | `to_bits` against the current stage (legacy copy in the test) |
| the packed residual history | packed antisymmetric residual history | B | ≤ 1e-12 Eh / ≤ 1e-10 gradient; off by default |
| the mixer-capacity cap | mixer capacity 4 (or f32 history) above a size threshold | C | final energy ≤ 1e-10 Eh, iteration count |
| the gradient reductions | streamed-gradient reductions: the final state trimmed to the contraction's reads; adjoints formed and streamed one family at a time; the assembly's full-adjoint exchange staged like the first reduction | A where possible | designed after the dense-memory steps are measured |
| the block-sparse storage | block-sparse Γ storage (class A), SCF core on it, home-block screen (class B) | A / B | as §4 |
| the primitive-cell k points | primitive-cell k-point the primitive-cell Fock (original scope) | new route | ≤ 1e-9 Eh/cell vs the supercell engine |

### 7. Projection at 1024 atoms

Energy-only SCF, in M (1 M = 338 MiB = 0.330 GiB at 1024 atoms). Both phases
are tracked, and the larger one binds. The diagonalization phase starts from
the measured ~56–61 M scaling part (128 atoms by memtrack, 250 atoms by
VmHWM less ~4 M of constants). The Fock-build phase starts from the census
model (52–58 M scaling after the eight commits).

| after | diagonalization phase | Fock-build phase | binding, GiB |
|---|---|---|---|
| main today (measured VmHWM 93–95 M) | — | 86–94 | 28.4–31.0 |
| this branch's eight commits (measured) | 56–61 | 52–58 | 18.5–20.1 |
| + H3a 6.6, H5 5–6, H7 3–4, item 12 1 (= the bit-identical series) | 40–45 | 36–42 | 13.2–14.9 |
| + the eigen-transient release (diagonalization transients) 3 | 37–42 | 36–42 | 12.2–13.9 |
| + the unstored H_core (`H_core`) 1 | 36–41 | 35–41 | 11.9–13.5 |
| + the per-cycle AES recompute (AES recomputed) 9.2 | 27–32 | 26–32 | 8.9–10.6 |
| + the exchange-stage fusion (exchange fusion) 2–3 | 27–32 | 23–30 | 8.9–10.6 |
| + the packed residual history (packed residual, class B) 2.5–3 | 24.5–29.5 | 21–27 | 8.1–9.7 |
| + the mixer-capacity cap (capacity 4, class C) 1.5–3 | 23–28 | 19–26 | 7.6–9.2 |
| the block-sparse storage in addition (§2 fill) | −0.5…−1.7 | −0.5…−1.7 | — |

Against the ~26 M left for matrices, the energy-only SCF fits at the lower
end after the packed residual history and is ~2 M over at the upper end after the mixer-capacity cap. The next
candidates are the ACP Hamiltonian memo (1 M, recomputable), the occupied
outer product's two `nao × nocc` blocks and their transpose (~1.5 M), and
the level-shifted diagonalization copy.

**Streamed gradient** (measured, 128 atoms, with the eight commits): the
stage VmHWM goes 1140 → 438 MiB (`scaling_probe`, run back to back with
main; CPU time equal: 2124 vs 2122 s), and the memtrack live peak goes
157 → 75 M (−52 %). The peak is now the
gradient's own generalized eigensolve inside `calculate_impl`: a second
Cholesky factor and the eigen transients beside the final state (13 M of
cycle locals, the AES cache, 6 stream adjoints). Scaling part ~63 M. After
the bit-identical series and the first three memory steps (~25 M) it is ~38 M ≈ 12.5 GiB at 1024, so the gradient steps must
find another ~12 M. The first candidates are reusing the SCF's
factorization and eigenvectors instead of solving again, and forming the
six stream adjoints one family at a time.

All of this is projection from 128 / 250 atoms. The 686-atom acceptance
ladder (VmHWM ≤ 9.0 GiB) becomes eligible once the bit-identical series is in: it needs K ≤ ~55
M, and the model gives ~44–49.

### 8. Files and owners

| Item | files | owner today |
|---|---|---|
| the bit-identical series | `formula/fock/kfock.rs`, `integrals/{aux_build,cycle_build,potential,scf_drivers,state_generation}.rs`, `calculator/assembly.rs`; H3a `aes_build.rs` storage (behind the periodic AES F_R accessor); H5 `src/accel`; H7 `potential.rs` + readers; item 12 `integrals/options.rs`, `calculator/mod.rs` + readers | perf (granted); accel after audit4-round2; H7 / item 12 readers in `hessian/*`, `response/kernel_jet/*`, `jet/*` listed for main |
| the eigen-transient release | `src/scf.rs` | perf |
| the unstored H_core | `integrals/cycle_build.rs`, `scf_drivers.rs`, `potential.rs` | perf |
| the per-cycle AES recompute | `integrals/aes_build.rs` (storage/recompute behind the accessor) | perf after the periodic AES F_R; main owns the image selection |
| the exchange-stage fusion | `formula/fock/kfock.rs` | perf |
| the packed residual and mixer-capacity steps | `src/accel`, `integrals/scf_drivers.rs` | perf (accel after audit4-round2) |
| the gradient steps | `calculator/streamed_gradient.rs`, `calculator/assembly.rs`, `integrals/state_generation.rs` | perf (streamed_gradient after the audit fix) |
| the block-sparse storage | new `integrals/block_sparse.rs`, `periodic_band.rs`, `h0_anisotropy.rs`, the SCF core | perf; `periodic_band.rs` inclusion rule is main's (the single-convention ownership work) |
| surfaces | `python.rs`, `python/**`, `cli.rs` | main |
| the primitive-cell k points | `integrals/kscf.rs`, `periodic/*` | main + perf |

### 9. Risks

* the per-cycle AES recompute trades memory for time: the AES moment build per cycle has to be
  measured before it is adopted. H3b (screening the nearest-image fallback
  blocks, class B) is the alternative.
* the packed residual history and the mixer-capacity cap change bits. Every existing bit-parity snapshot stays on the
  unchanged route and is not touched. Each change sits behind a size
  threshold or a switch, and the FD gates force it off.
* The eigensolver stays dense (`O(nao³)`). A sparse-P route (purification,
  divide and conquer) is out of scope: the survey measured divide
  and conquer as slower, with no memory gain.
* The §2 bound is conservative only for S. H0, F and P are measured (§2.3)
  in the ideal lattice up to 28 bohr, not bounded. The rattled fixture can
  only be denser, because its symmetry zeros become nonzero.

## v0.4.5: default-build checkpoint metadata fix

In v0.4.4, the standard Python editable installation built with only `python`.
It did not enable the optional `train` CLI. The shared Adam checkpoint
code called `CheckpointMetadata::remove` while that method was available only
with `train`, causing three E0599 errors. Default Rust builds were affected
by the same mismatch. Builds with `python,train` masked the defect.

v0.4.5 restores a unified inference/training installation. Dataset parsing,
the training CLI and its Python registration are always compiled. serde and
TOML are ordinary dependencies. The internal removal method is available to
all shared checkpoint code. The legacy `train` flag is accepted for command
compatibility but does not select a separate build. Checkpoint serialization
and inference behavior are preserved. A regression test exercises stale
denominator and EMA metadata removal without feature guards.

### Installation

```bash
python -m pip install -e .
gxtb-rs --help
gxtb-rs-train --help
cargo install --path . --locked
```

No extra feature arguments are needed with pip or native Rust installation.
Both install routes include inference and training.

### Model and validation

The frozen inference checkpoint remains the exact v0.4.4 model with 308 completed
updates, four layers, 256 channels and readout width 128. All four source parts,
their checksums and the concatenated GXNN SHA-256 are unchanged. No training is
restarted for this build fix. The [v0.4.4 evaluation](nn-xtb.md#v044-bundled-nn-xtb-inference) remains applicable;
see the [model card](nn-xtb.md#the-044-046-checkpoint-no-longer-bundled) for use and integrity details.

Validation covers the unified standard installation, strict Clippy and the
optimizer regression. Python 3.12 editable installation checks use the default
configuration and exercise both installed commands.

## v0.4.6: release build memory

Large release compilations can exhaust a small-memory machine when several
compiler processes or large LLVM optimization modules are active together.
The bundled inference checkpoint also contributes 250,726,492 bytes of
embedded constants. Reducing parallelism alone still exhausted the 4 GiB
validation limit. v0.4.6 therefore compiles the immutable bytes in the small
internal `gxtb-rs-bundled-model` crate, exporting statics instead of constants.
The numerical crate links those statics rather than processing their large
initializers alongside numerical optimization. The numerical algorithms and
exact model weights are preserved.

### Standard source installation

```bash
python -m pip install -e .
gxtb-rs --help
gxtb-rs-train --help

cargo build --release --locked -j 1
# Or install both native commands:
cargo install --path . --locked -j 1
```

Pip wheel and editable builds automatically pass `build.jobs=1` through
`tool.maturin.config`. Native Cargo commands require the shown `-j 1`, because
Cargo does not read build jobs from the package manifest. No dot-prefixed
configuration directory is needed or shipped.

The standard release profile retains `opt-level=3`, uses 64 codegen units,
and explicitly sets `lto=false`, `debug=0` and `incremental=false`. LTO is
disabled explicitly, including local thin LTO. The codegen split reduces the
size of each optimized module; one job prevents simultaneous crate builds.
These are compile-time controls, not model precision or runtime thread limits.
The asset crate uses optimization level 0 and one codegen unit; it contains
only immutable bytes, with no numerical kernels. It is an ordinary local
dependency included automatically in the source zip and Python sdist. There
is no additional installation step or feature selection. Publishing the Rust
packages to a registry requires publishing this dependency before `gxtb-rs`.
User-supplied Cargo profile overrides, rustc flags or job settings can change
the memory requirement. Cargo profiles embedded in a dependency are ignored
by a consuming workspace; that workspace must set its own build policy.

Settings follow the [Cargo profile reference](https://doc.rust-lang.org/cargo/reference/profiles.html),
[Cargo job configuration](https://doc.rust-lang.org/cargo/reference/config.html#buildjobs)
and [Maturin configuration](https://www.maturin.rs/config).

### Memory validation

An isolated Linux cgroup constrains the complete source-install process tree
to 4 GiB RAM with swap disabled. The build starts without target artifacts
and uses the delivered settings without environment profile or job overrides.
The cgroup peak includes all child processes and file cache, rather than only
the largest rustc process.

The Python 3.12 standard editable release installation completed with no OOM
events or kills. Its cgroup peak reached the 4,294,967,296-byte limit while
file cache was reclaimed. Both installed CLI entry points worked. Bundled
H2 inference returned -1.1645731498391083 Eh, matching the previous release
within 1e-12 Eh, with finite consistent NN forces. All eight Python packaging
checks passed. The limit is 4 GiB (about 4.3 GB), for the build process tree;
the operating system and unrelated applications need their own memory.
This is a measured Linux result, not a universal bound for every compiler,
platform or consuming workspace. The historical machine-readable build record is absent from this checkout.
The cgroup limit, peak, swap and OOM results are summarized above.

Native release compilation and both native CLI entry points also completed
under the same 4 GiB, swap-free limit. Eleven targeted Rust regressions passed,
including exact comparison of all 31,340,707 bundled parameters, checkpoint
serialization/Adam resume, stale optimizer metadata cleanup and attribution.
Strict release Clippy for the Python-enabled library passed with warnings
treated as errors. Compilation logs contained no warnings. The historical native verification file is absent from this checkout.
These checks do not claim that the full historical
test suite has no known failures; see [known issues](guide.md#known-numerical-test-failures).

### Model

The 308-update checkpoint, all four source parts and their checksums are
unchanged. Inference and training are included in the same installation.
The [v0.4.4 model evaluation](nn-xtb.md#v044-bundled-nn-xtb-inference) remains applicable.
