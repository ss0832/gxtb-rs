# Performance measurements and numerical checks

[Raw paired observations](scf-and-gradient.tsv) cover individual changes to
SCF-state generation and gradient assembly. Measurements were taken on an AMD
Ryzen 7 260 in WSL Ubuntu using Rust 1.97.1, opt-level 3, 64 codegen units,
no LTO, and the same offline-built dependencies within each pair. Runs with
process repeats used alternating binary order and one CPU. SCF defaults were
200 cycles and energy, density, and residual thresholds of 1e−10, 1e−8, and
1e−7, respectively. The DIIS comparison varied history size (1 or 6) and
initial level shift (0 or 0.05 hartree).

All runs used the runtime parameter tree whose manifest SHA-256 was
0673e4fcff366cf06e0ae41a050f69bb05e290ca1e39a1a6b8180ede36dcd998.
The water atom coordinates in bohr were O (0, 0, 0), H (1.43, 1.1, 0.1),
and H (−1.43, 1.1, 0). For multi-molecule systems, the centres were
(6.5 × (i mod 4), 6.5 × floor(i/4), 0). In geometry step s, each H centre
was shifted by 0.0001 × s bohr along x. The OH doublet used the first two
atoms of the water geometry. The methyl doublet used C (0.02, −0.01, 0.06),
H (2.05, 0.11, −0.04), H (−1.00, 1.76, 0.02), H (−1.06, −1.73, −0.01).
The periodic lattice rows were (8.5 + 6.5 × (size − 1), 0, 0),
(1.2, 24, 0), (0.3, 0.5, 25) in bohr. The k cases replicated this lattice
by 2 × 1 × 1 and used the corresponding mesh.

The allocator columns count Rust global allocator calls and requested bytes
inside the timed window. Peak RSS is for the process, including parameter
load and all four geometry steps, and is repeated on each step row. A blank
peak RSS indicates a profiling run without a resident-memory sample. State
digests mix the IEEE-754 bits of the final density, Fock, overlap, and
orbital energies. Gradient rows also include the analytic gradient, and the
spin-density rows include the full shell-spin derivative. The DIIS digest
also includes the SCF residual and energy histories.

The fixed-metric, home-density and DIIS pairs each isolate one change.
Their baselines came from intermediate development snapshots, some of
which share overlap storage. The final overlap movement comparison uses
the accepted implementation with ordinary matrix storage on both sides.
SCF-state generation timings end before total-energy assembly. Gradient
timings include SCF. The table contains focused before-and-after
measurements. End-to-end energy-only, Hessian, FC3 and FC4 comparisons
are tracked separately in the release plan.

[Open-shell spin-gradient references](open-shell-spin-gradient.tsv) give
all OH and methyl Cartesian derivatives with four independent centered
differences of the total, re-converged SCF energy. The SCF energy, density
and residual thresholds were 1e−12, 1e−10 and 1e−10. The final Richardson
reference uses the two smallest steps. The observed error was fitted to
a power law over all four step sizes for each component.

[CP-SCF occupation-index measurements](cpscf-occupations.tsv) cover the
restricted water molecule and the OH doublet at three geometries. For these
runs, step s displaces the H centres along z by 0.0001 × s bohr. The SCF
energy, density and residual thresholds were 1e−11, 1e−9 and 1e−9.
The geometry stage covers the public relaxed AO density derivative and the
Hessian stage covers the public analytic Cartesian Hessian. Each runs its
own SCF. Before and after runs agreed in all density and Hessian entries
and in the solver convergence records. The file gives allocation, time
and process peak RSS for these successful small cases.

[Quartic export measurements](quartic-export.tsv) compare the public
string-to-file and buffered writer paths within one fixed build. This
isolates memory and formatting for export. The synthetic dense tensor has
36 degrees of freedom and entries `((137 × i) mod 997 − 498) / 311` in
row-major order, where `i` is the flat index. Both paths write only entries
with absolute value greater than 0.2 hartree/bohr⁴. The library was built
with Rust 1.97.1, opt-level 0, 256 codegen units and no LTO. Each run used
one CPU. Three pairs alternated the first path. Timing includes formatting
and file writes through buffer flush or file close. The process peak RSS
includes the input tensor. Both paths wrote the same 42,540,338 bytes in
all three pairs with SHA-256
`3db75f27de9a88bd19f20a65e1b48768ce92c5e3f176a12e3e829ed6d9f6fb0d`.
This fixture measures export separately from force-constant construction.

[H₂ radial quartic comparison](h2-fc4-radial.tsv) uses a restricted
molecule with bond length 1.40 bohr along z. Each row gives the centered
second derivative of the analytic Hessian element for atom 2 along z.
Each displaced structure used its own converged SCF. The SCF thresholds
for energy, density, and residual were 1e−12, 1e−11, and 1e−10. Extrapolating
the last two rows gives 18.132609144097998 hartree/bohr⁴. The separate
analytic fourth derivative was 18.132609152981438 hartree/bohr⁴ with a
reported response residual of zero. The absolute discrepancy was
8.8834e−9 hartree/bohr⁴. This comparison covers the radial component.

[Rotated H₂ quartic comparison](h2-fc4-rotated.tsv) gives the 15 independent
Cartesian components for the second atom, with zero-based coordinates
3–5. The rotated bond unit vector is (0.36, 0.48, 0.8). The reference
rotates the fourth derivative of the central energy, using the analytic
gradient and Hessian and Richardson differences of the radial Hessian
at 0.004 and 0.002 bohr. The largest discrepancy is 3.7777e−9
hartree/bohr⁴. The analytic response converged with maximum residual
2.0843e−16. The reference tests derivative consistency within g-xTB
for the restricted H₂ calculation.

## End-to-end comparisons

Build [the probe](driver.rs) against the baseline and candidate libraries
with the same Rust compiler, optimization flags and dependencies. Compile
the candidate probe with `--cfg direct_tensor_writer` to exercise buffered
FC3 and FC4 output. Use the same canonical parameter directory for both
probes. Use the same CPU list and worker count in each pair. With no
`--workers` argument, Rayon runs with one worker. A separate
`--profile` run records stage call counts and timings. The probe writes
the full results as little-endian f64 in hartree and bohr-based units,
along with convergence and provenance.

```sh
python validation/performance/compare.py /path/to/before /path/to/after \
    data/parameters /path/to/new-results --cpu 7 --repeats 3 \
    --case energy h2 1 molecule 1 --case gradient h2 1 molecule 1 \
    --case hessian h2 1 gamma 1 --case hessian h2 1 k 2
```

The runner alternates binary order and saves process time, peak RSS and
full-precision output differences. It keeps the child log for a refused
or timed-out case. The molecular gradient uses the streamed route,
while the periodic gradient uses the materialized route. The energy
probe requests no derivative buffers and records only total energy. Its
upstream assembly still evaluates some direct gradient terms, as tracked
in the release plan. The force-constant cases retain the raw ordered
tensor and the thresholded text export for each run.

[End-to-end samples](end-to-end-opt0-samples.tsv) and
[numeric comparisons](end-to-end-opt0-comparisons.tsv) record three
alternating pairs for seven H₂ and two water-cluster cases. The baseline is the original
v0.4.10 source archive and the candidate is the performance snapshot.
The libraries used identical dependencies and Rust 1.97.1 arguments
with opt-level 0, 256 codegen units, and no LTO. Both used the same
canonical parameter directory. The processes ran on CPU 14 with one
worker. The molecular and Γ energy and gradient entries agree bit for
bit. All 36 molecular Hessian entries agree within 8.674e−19
hartree/bohr², with analytic provenance on both sides. The 2×1×1
k-grid energy also agrees bit for bit. Its 12 gradient components
agree within 1.388e−17 hartree/bohr. The gradient comparison reports
total-energy differences separately in hartree. Wall times come from
the non-optimized comparison. The four-water cluster has 12 atoms.
Its total energy agrees bit for bit, and its 36 gradient components
agree within 1.111e−16 hartree/bohr.

[Parallel samples](end-to-end-opt0-parallel-samples.tsv) and
[numeric comparisons](end-to-end-opt0-parallel-comparisons.tsv) use CPU
list 7,8,10–13 and six workers. For each of the three molecular FC3
pairs, all 216 values agree within 2.776e−17 hartree/bohr³ and the
printed numeric rows match byte for byte. The text header records the
observed change in the acoustic residual between libraries.

## References

- The shell spin contraction differentiates the overlap population of
  [Mulliken, J. Chem. Phys. 23, 1833 (1955)](https://doi.org/10.1063/1.1740588).
- The occupied–virtual response and moving-basis formulation follow
  [Gerratt and Mills, J. Chem. Phys. 49, 1719 (1968)](https://doi.org/10.1063/1.1670299).
- The image contribution in the periodic band Hessian uses the overlap and
  shell-level prefactor of extended Hückel theory, originating with
  [Hoffmann, J. Chem. Phys. 39, 1397 (1963)](https://doi.org/10.1063/1.1734456).
  The implementation differentiates the image-resolved g-xTB prefactor
  described in the band's module documentation.
- For third-order force constants, the variational 2n+1 construction uses
  first-order orbital response. See
  [Handy and Schaefer, J. Chem. Phys. 81, 5031 (1984)](https://doi.org/10.1063/1.447489).
- The variational construction of analytic cubic and quartic molecular
  force fields is discussed by [Ringholm et al., J. Chem. Phys. 140,
  034103 (2014)](https://doi.org/10.1063/1.4861003). The g-xTB fourth
  derivative is derived in [the theory notes](../../docs/theory.md).
- The Hessian comparisons use the centered stencil at two step sizes to
  cancel its leading quadratic step error, following [Richardson,
  Philos. Trans. R. Soc. A 210, 307–357
  (1911)](https://doi.org/10.1098/rsta.1911.0009).
