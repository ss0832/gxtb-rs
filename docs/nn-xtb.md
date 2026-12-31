# NN-xTB

Training workflow, data sources and selection, the implementation reference, evaluations, the v0.4.4 release record and the identity of the 0.4.4-0.4.6 checkpoint. A small trained model ships with the crate since 0.6.0 (`--nn bundled`, `nn_model="bundled"`); any other GXNN checkpoint is selected by path (`--nn model.gxnn`, `nn_model="model.gxnn"`).

Contents:

- [The bundled model](#the-bundled-model)
- [NN-xTB training](#nn-xtb-training)
- [NN-xTB data, sources and selection](#nn-xtb-data-sources-and-selection)
- [NN-xTB implementation reference](#nn-xtb-implementation-reference)
- [NN-xTB evaluation and numerical evidence](#nn-xtb-evaluation-and-numerical-evidence)
- [v0.4.4 release record](#v044-release-record)
- [v0.4.4: bundled NN-xTB inference](#v044-bundled-nn-xtb-inference)
- [The 0.4.4-0.4.6 checkpoint (not the bundled model)](#the-044-046-checkpoint-not-the-bundled-model)

## The bundled model

`bundled` names an NN-xTB model of 0.21 MB that ships with the crate, compiled
into the library, the two programs and the Python extension
(`data/nn/nn-xtb.gxnn`). It is off unless it is asked for:

```sh
gxtb-rs --nn bundled molecule.xyz
```

```python
gxtb_rs.single_point(numbers, positions_bohr, nn_model="bundled")
atoms.calc = GxTB(nn_model="bundled")
```

In Rust it is `gxtb_rs::nn::load_model("bundled")`. A file with that name is
`./bundled`.

**What it is for.** Relative energies of molecules that resemble its training
data. For kinds of reactions it has not seen it does not improve g-xTB on
average, and some kinds become much worse (tables below). Compare with g-xTB
without the model when a system is unusual. It was trained on molecules only,
and nothing here says how accurate it is for a crystal, a frequency or a
response property.

**What it is.** The network of the
[implementation reference](#nn-xtb-implementation-reference) with 16 channels and
a density head that reads atomic charges and spin moments, 52,172 parameters in
single precision. The training ([`fit`](#training-on-stored-responses-fit)) made
22 passes over the data with a shift penalty of 300, and the state after pass 15
ships. The rule was fixed before the errors were computed: the earliest of the
passes 5, 10, 15 and 22 whose error on the validation reactions is within
0.1 kcal/mol of the best, and the larger network (`lite`, 0.58 MB) only if it is
better by more than 0.1. The validation errors were 2.67, 2.51, 2.38 and
2.30 kcal/mol for the four passes, and 2.74, 2.57, 2.45 and 2.30 with `lite`;
g-xTB has 3.42.

**What it was trained on.** Reaction energies of GMTKN55 (without MOR41),
MGCDB84, W4-17, the NCI Atlas and further non-covalent sets; energies and forces
of 5,101 molecules of SPICE 2.0.1; a selection of RDB7 and one of MSR-ACC/TAE25.
Sources, selections and licences are in the
[data chapter](#nn-xtb-data-sources-and-selection), and the file names them in its
metadata (`gxtb-rs-train export`). Elements outside the training keep the
parameters of g-xTB, and the program says so.

### Measured errors of the bundled model

Every number is the mean absolute error in kcal/mol of energies from converged
SCF calculations, averaged over the reactions of a kind and then over the kinds.
A kind is one subset of a benchmark. The last four columns count kinds.

**Reactions like those of the training.** The shipped file, evaluated once on
reactions that took no part in the training or in the choice of the pass. Other
reactions of the same benchmarks were trained on. Four reactions were left out
because their structures also occur in the training.

| | kinds | reactions | g-xTB | model | better | worse by ≤0.5 | 0.5–1 | >1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Barrier heights | 8 | 22 | 3.52 | 1.84 | 6 | 1 | 0 | 1 |
| Atomization and bond energies | 7 | 27 | 3.87 | 3.39 | 4 | 2 | 0 | 1 |
| Ions and radicals | 9 | 22 | 6.22 | 4.98 | 6 | 1 | 1 | 1 |
| Non-covalent interactions | 39 | 1,714 | 1.11 | 0.74 | 34 | 3 | 1 | 1 |
| Conformers | 4 | 14 | 0.39 | 0.23 | 4 | 0 | 0 | 0 |
| Other reaction energies | 12 | 28 | 4.23 | 2.47 | 7 | 3 | 0 | 2 |
| SPICE conformers | 9 | 1,370 | 3.15 | 2.00 | 9 | 0 | 0 | 0 |
| **All** | 88 | 3,197 | 2.67 | 1.83 | 70 | 10 | 2 | 6 |

The kinds that became worse by more than 0.5. Each has very few reactions here:

| kind | reactions | g-xTB | model |
|---|---:|---:|---:|
| PA26, proton affinities | 3 | 1.42 | 3.30 |
| DARC, Diels-Alder reactions | 2 | 0.64 | 2.29 |
| TA13, radicals with closed shells | 1 | 0.13 | 1.70 |
| G2RC, reaction energies | 3 | 1.66 | 3.13 |
| HEAVYSB11, bonds of heavy elements | 1 | 3.82 | 5.18 |
| PX13, proton exchange in clusters | 1 | 2.40 | 3.42 |
| DIPCS10, double ionization | 1 | 1.57 | 2.34 |
| NBPRC, NH3/BH3 and PH3/BH3 reactions | 1 | 2.61 | 3.30 |

**Kinds of reactions that the training has not seen.** These numbers do *not*
belong to the shipped file. Two comparison networks of the same size were
trained without whole families of benchmarks and evaluated on them. The numbers
are those after pass 10 of 20. Pass 10 was picked on these same reactions, so
they are slightly favourable: after the last pass the average is 2.84 instead of
2.73. The shipped file is the state after pass 15 of 22, so it may be somewhat
worse on unseen kinds than this table. Clusters with water are counted apart,
because water, ions and dimers of the same sort were in the training from
another source.

| | kinds | reactions | g-xTB | model | better | worse by ≤0.5 | 0.5–1 | >1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Barrier heights | 9 | 182 | 3.38 | 3.56 | 3 | 4 | 0 | 2 |
| Atomization and bond energies | 8 | 238 | 5.51 | 5.75 | 1 | 5 | 1 | 1 |
| Ions and radicals | 11 | 193 | 7.36 | 7.60 | 1 | 7 | 3 | 0 |
| Non-covalent interactions | 41 | 4,946 | 1.20 | 1.28 | 11 | 29 | 1 | 0 |
| Conformers | 12 | 776 | 0.76 | 0.64 | 9 | 3 | 0 | 0 |
| **All of these** | 81 | 6,335 | 2.64 | 2.73 | 25 | 48 | 5 | 3 |
| Water clusters (7 kinds) | 7 | 105 | 5.26 | 2.79 | 7 | 0 | 0 | 0 |

The kinds that became worse by more than 0.5, and the noble-gas contacts:

| kind | reactions | g-xTB | model |
|---|---:|---:|---:|
| HNBrBDE18, N-Br bonds | 13 | 3.32 | 6.65 |
| PX13, proton exchange in clusters | 11 | 4.67 | 6.80 |
| INV24, inversion barriers | 19 | 2.82 | 4.15 |
| IP13, ionization potentials | 11 | 6.84 | 7.59 |
| G21EA, electron affinities | 21 | 9.85 | 10.53 |
| PA26, proton affinities | 22 | 3.42 | 4.03 |
| W4-17, atomization energies | 54 | 3.78 | 4.37 |
| XB18, halogen bonds | 6 | 1.27 | 1.84 |
| RG18, noble-gas contacts | 15 | 0.06 | 0.27 |

Not measured: how much the errors change with another random start of the
training.

## NN-xTB training

`gxtb-rs-train` learns environment-dependent shifts of the g-xTB parameters;
`gxtb-rs --nn model.gxnn` uses the checkpoint. The MACE network starts with
zero output heads and therefore zero corrections. Its bounded, smooth
parameter map retains energy/force consistency. v0.4.4-v0.4.6 shipped an opt-in
[experimental checkpoint](#v044-bundled-nn-xtb-inference) with 308 completed updates.
Since 0.6.0 a small trained model ships as [`bundled`](#the-bundled-model);
any other checkpoint is selected by path (`--nn model.gxnn`,
`nn_model="model.gxnn"`).

| Detailed chapter | Contents |
|---|---|
| [Data and sources](#nn-xtb-data-sources-and-selection) | Corpora, DES370K/BH9 references and licenses, stationary-force assumptions, splits and weakness screening |
| [Evaluation and evidence](#nn-xtb-evaluation-and-numerical-evidence) | Dataset-specific regressions, historical loss/Adam diagnostics, open-shell derivative gates and measured performance |
| [Implementation reference](#nn-xtb-implementation-reference) | MACE, dataset syntax, configuration, exact losses, optimizer/scheduler formulas, restart contracts and Hessian scope |

A prepared network forward pass belongs to the molecule and model that
produced it. Reloading a different checkpoint or editing the weights
refreshes both the predicted parameter shifts and the intermediate values
used for force differentiation.

### Workflow

```bash
cargo build --release -j 1 --bin gxtb-rs-train
target/release/gxtb-rs-train init train.toml
target/release/gxtb-rs-train dataset check --dataset data/nn-example/manifest.toml
target/release/gxtb-rs-train train --config train.toml
target/release/gxtb-rs-train eval --model model.gxnn --dataset validation.toml
target/release/gxtb-rs --nn model.gxnn data/water.xyz
```

The example has illustrative references; it demonstrates plumbing, not
predictive accuracy. Replace its data and numerical settings for a real run.
Training is included in standard Rust and pip installations. The Python
`gxtb-rs-train` command uses the same Rust implementation as the native binary.

`fit` is the faster way to train a molecular model; it is described
[below](#nn-xtb-fit).

**Frames** carry coordinates, charge, multiplicity and individual labels;
complete forces may be supplied without absolute energy. **Reactions** combine
structure energies with integer coefficients and a reference difference;
interaction energies use the same shape. Enabled losses require complete
labels. Record units, teacher methods and split provenance explicitly.

Combine manifests using a list in `[data] dataset` and supply independent
validation manifests. Batches draw successive windows from independently
shuffled frame and reaction streams; reaction batches also evaluate their
required structures. Use grouped external splits for accuracy claims. The
built-in reaction splitter can share structures and mainly serves debugging.

<a id="nn-xtb-fit"></a>

### Training on stored responses (`fit`)

```bash
gxtb-rs-train init-fit fit.toml
gxtb-rs-train fit --config fit.toml
gxtb-rs-train eval --model model.gxnn --dataset validation.toml
gxtb-rs-train compact --model model.gxnn --out small.gxnn
```

`train` converges one SCF per structure and optimizer step. `fit` converges one
SCF per structure, stores its energy and the slope of the energy with respect
to every shiftable parameter, and trains the network on

```text
E(B) = E(B0) + E_B(B0) · (B − B0) + O(|B − B0|²),
```

with `B` the bounded shifts and `B0` the shifts the SCF ran at (zero in the
first round). An epoch then costs network passes only, and the cost of a run
depends on the network size.

- **Store.** `[output] responses` names the file. An interrupted run resumes
  it, and runs with other networks or fit settings share it. A store written
  with other parameters, SCF settings or parameter classes is refused.
- **Re-anchoring.** After the first fit, `rounds` times, the responses are
  recomputed at the shifts of the current model and training continues at a
  lower rate. This removes the quadratic remainder.
- **Stopped runs.** After every epoch the state of the run is written beside the
  checkpoint (`model.state` for `model.gxnn`). `fit --config fit.toml --continue` goes on
  after the last whole epoch, in any round, and ends with the same weights bit
  for bit as a run that was not stopped. The file is refused when the data, the
  options or the initial weights are different, and is removed when the run is
  finished. Without the file, `--continue` starts at the beginning.
- **Forces.** Each force frame gives `force_directions` random unit
  directions, each a pair of displaced copies. Every copy takes the shifts of
  its own geometry, so the trained quantity is the force of the deployed
  model, at every network width and for open shells. `force_seed` draws the
  directions (default: `[model] seed`). Keep it when you change `[model] seed`
  to repeat a run from other initial weights: the store then holds every
  displaced copy already.
- **Classes.** `classes` restricts the correction to the named parameter
  classes; the other heads stay exactly zero. Leaving out
  `qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi` and
  `acp_projector_exponent` makes periodic forces and stress cost one SCF
  (§11.3).
- **Charge and spin.** `[model] density_head = true` (§1.3) adds the energy of
  the density head at the stored charges and moments of `B0`. The error of
  that is second order too. One store serves models with and without the head.
- **Subsets.** `subset_weights` multiplies the weight of the data sets whose
  name starts with a key. `[output] report` writes the error of every training
  and validation row for uncorrected g-xTB and for the model. The errors of the
  model, there and in the log, are estimates: they use the stored linear
  energies of the last round. `eval` measures them. With
  `--report rows.csv` it writes the measured error of every reaction, with the
  model and without it. A structure whose SCF does not converge is named, and it
  and its reactions enter no number.
- **Molecules only.** The corpus may hold closed and open shells. Periodic
  structures are refused; a trained model runs in cells.

The run ends with a comparison of stored and real SCF energies on
`check_structures` structures. Accuracy figures belong to `eval`, which
converges real SCFs and never reads a store.

### Recorded targeted run

This is the recorded weakness-correction setup, not a live status report.
The run was stopped ; its final saved training state and
the separately frozen release checkpoint are different artifacts.
Older production runs remain stopped; historical commands do not authorize
restarting them.

| Setting | Recorded policy |
|---|---|
| Architecture | Four layers, 256 channels, readout width 128; fresh initialization |
| Training set | 1,631 energy references and 2,815 force frames screened by baseline errors |
| Batch | 16 force structures / 32 energy references plus required structures |
| Objective | Equal coefficients for dimensionless force and energy task means |
| Optimizer | Epsilon-free AdamW, `adam_denominator = "log_rms"` |
| Learning rate | Initially `1e-5`; authenticated migration to `5e-4` after 152 completed updates |
| LR monitoring | Training-loss EMA; span/warmup/cooldown 30, sustained-stalling patience 30 |
| Held-out data | Complete original validation/test splits preserved |
| Holdout cadence | After the first update, every 100 steps and at the final step |
| Limit and early stop | 1,500 cumulative updates; the operator decides earlier stopping |
| Distillation | Disabled |

The isolated directory is
`~/nn-train/gxtb-weakness-256-readout128-4layer`.
Inspect its existing log without additional SCF or holdout work:

```powershell
tail -n 40 -f ~/nn-train/gxtb-weakness-256-readout128-4layer/train.log
```

Selection uses measured training residuals, without changing labels or
geometries. The source corpora include charged and open-shell systems.
[Data and sources](#nn-xtb-data-sources-and-selection) records thresholds, counts and SCF
refusals. Unfiltered validation remains the regression check against baseline
g-xTB. Improvement does not automatically stop the trainer.

### Objective and progress

```text
L = 0.5 mean_force_frames[mean_3N((F - F_ref)^2) / force_loss_scale^2]
  + 0.5 mean_energy_references[w_subset (DeltaE - DeltaE_ref)^2 / reaction_loss_scale^2]
```

Fixed training-only residual scales multiply both loss and derivatives.
Equal coefficients do not impose equal batch contributions or gradient norms.
WTMAD-2 weights depend on reference-energy scales; physical MADs retain Eh/bohr
and Eh. Predictions and labels are not rescaled to improve scores. The older
`structure_mean` objective uses another normalization and its scalar loss is
not directly comparable.

| Log field | Meaning |
|---|---|
| `train loss` | Objective of a changing batch; compare distributions and EMA |
| `force`, `reaction` | Physical MADs; percentages show weighted loss contributions |
| `holdout -` | No evaluation at that step, or no validation set |
| Holdout loss, MADs, WTMAD-2 | Full scheduled validation; compare like references and weight bases |
| Gradient norm / clip multiplier | Gradient magnitude before clipping / applied multiplier |
| Adaptive step norm | Adam update norm excluding decoupled weight decay |
| EMA, bad steps, cooldown | Decay monitor and effective next learning rate |
| `sat`, `worst` | Fraction past the map's warning threshold / largest absolute tanh argument and its parameter class |

Changing minibatches can fluctuate even at fixed weights. A single oscillation
does not prove instability. EMA monitoring judges sustained insufficient decay
without extra SCF work; refused/incomplete batches do not advance observations.
Epsilon-free arithmetic does not remove stochastic variation or SCF error.

Progress messages distinguish SCF, force derivatives, Adam completion and
holdout. A slow holdout can delay the next update while training remains active.
`eval_every = 0` disables every holdout, including the final one.
Optional `RUST_GXTB_PROFILE=1` prints native profiling on command exit.

### Checkpoints and transitions

The configured checkpoint is the latest completed update. `<stem>.best.gxnn`
records the best finite validation loss; that scalar alone does not qualify a
release. Preserve parent checkpoints, configs and copied executables first.

| Change | Explicit resume mechanism | State policy |
|---|---|---|
| Ordinary resume | `--resume model.gxnn` | Same contract; retain weights, Adam, schedule and samplers |
| Batch sizes only | `--resume-batch-frames OLD --resume-batch-reactions OLD` | Authenticate old sizes; retain optimizer, schedule and sampling positions |
| Monitoring only | `--resume-schedule-config original.toml` | Retain Adam, sampler and current rate; restart monitoring |
| Learning rate only | `--resume-learning-rate-config original.toml` | Retain exact moments, denominator encoding, bias count and sampler; restart monitoring |
| Objective/optimizer change | `--reset-optimizer` | Explicitly keep weights and sampler; reset Adam and loss-based schedule state |

These modes authenticate the original contract and refuse incompatible
simultaneous changes. Never alter a contract hash to force a resume. `steps`
on resume means **additional** updates: subtract completed parent updates from
the cumulative limit. The recorded rate migration preserved the full step-152
parent; its next checkpoint continued sampler positions 2432/4864 to 2448/4896.

### Accuracy and release

Compare candidate and baseline g-xTB with identical parameters, geometries,
references and SCF/evaluation routes. Inspect force and energy MAD by dataset,
disclose refusals and retain an independent test set. The maintainers selected the latest frozen checkpoint for v0.4.4 and explicitly
accepted aggregate WTMAD-2 degradation. Dataset regressions remain documented;
this release does not claim universal improvement or independent-test accuracy.

Historical comparisons are in [Evaluation and evidence](#nn-xtb-evaluation-and-numerical-evidence);
unresolved full-suite failures are in [known issues](guide.md#known-numerical-test-failures).
[v0.4.4](#v044-bundled-nn-xtb-inference) provides an inference-only checkpoint
usable through installed Rust and Python packages. Raw corpora and every
dot-prefixed directory stay outside distributions.

For baseline TSV fitting see [fitting](guide.md#parameter-adjustment-and-fitting), for inference flags see
[CLI usage](interfaces.md#command-line-usage), and for architecture, force derivatives, exact formulas
and Hessian limits use the [implementation reference](#nn-xtb-implementation-reference).

## NN-xTB data, sources and selection

The [training guide](#nn-xtb-training) owns the recorded architecture,
optimizer and stopping policy. This chapter owns labels, source methods,
licenses, splits and selection. Preparation-stage counts below describe their
named corpora; the [weakness screen](#weakness-screening) gives the selected pool.
Validation and test data are preserved in full and never enter screening.

Contents: [base corpora](#base-corpora), [DES370K and corrected BH9](#supplements),
[stationary force labels](#stationary-force-labels),
[measured weakness selection](#weakness-screening).


<a id="base-corpora"></a>

<a id="base-base-corpus-preparation-v042"></a>

### Base corpus preparation (v0.4.2)

`tools/scripts/prepare_nn_corpus.py --output <directory>` pins the source
revisions, keeps the downloaded bytes with their SHA256 hashes, records every
exclusion with its reason and writes Rust dataset manifests. Sources so far:
GMTKN55, BOTNet and the psi4 non-covalent databases. Current output
(regenerated from the pinned raw files): 1,344 reactions, 6,588
force frames, 844 non-covalent interaction energies in 94 complexes, 1,168
excluded records, 46 reaction groups. Coordinates are Å, forces
Eh/bohr, absolute DFT energies Eh; absolute energies are kept for provenance
only — they are not fitted as reaction energies and never stand in for a
missing label.

- GMTKN55 training manifest: 1,803 structures / 1,125 reactions / 30 elements.
  G21IP's single-species hydrogen reference does not fit the native reaction
  schema; it is excluded with that reason rather than given an invented
  species or energy.
- BOTNet training manifest: 1,300 structures with authentic energy and force
  labels. The public BOTNet test trajectories take precedence over duplicate
  training frames.
- All nine manifests (reactions, forces and non-covalent; train, validation,
  test) pass the Rust dataset checker (`gxtb-rs-train dataset check`, run
  on the regenerated output).

<a id="base-121-sources-none-of-them-is-distributed-with-gxtb-rs"></a>

#### 12.1 Sources (none of them is distributed with gxtb-rs)

The source set is the one the gfn2-rs NN-xTB corpus was built from (its
`THIRD_PARTY_NOTICES.md` §4), at the same pinned revisions where that notice
pins one. `tools/scripts/fetch_nn_corpus_sources.py --output <dir>` downloads the
bytes only (nothing is parsed or executed) into `<dir>/raw/` and records URL,
size, SHA256, licence and citation per file in `<dir>/raw/sources.json`;
`tools/scripts/fetch_cccbdb.py --output <dir>` does the same for NIST CCCBDB.

| source | what | revision / access | licence | citation |
|---|---|---|---|---|
| GMTKN55 | reaction energies and structures | `grimme-lab/GMTKN55` `8d485b37` (v1 head) | CC-BY-4.0 | Goerigk et al., PCCP 19, 32184 (2017), doi:10.1039/C7CP04913G; per-subset references in the tree |
| BOTNet datasets | ethanol, acac, 3BPA frames with DFT energies and forces | `davkovacs/BOTNet-datasets` `29e6d467` | MIT | Batatia et al., arXiv:2205.06643; Kovács et al., JCTC 17, 7696 (2021) |
| psi4 databases | S22, S22by5, S66, S66by8, NBC10, HBC6 interaction energies | `psi4/psi4` `b589d3c5`, `psi4/share/psi4/databases/` | LGPL-3.0 (files); values cited as facts | Jurečka et al., PCCP 8, 1985 (2006); Marshall et al., JCP 135, 194102 (2011); Řezáč et al., JCTC 7, 2427 (2011); Gráfová et al., JCTC 6, 2365 (2010); NBC10/HBC6 per file |
| MOR41 | metal-organic reaction energies | `grimme-lab/benchmark-MOR41` `089ca8ea` | none declared (cited facts) | Dohm et al., JCTC 14, 2596 (2018), doi:10.1021/acs.jctc.7b01183 |
| ACCDB (W4-17) | W4-17 geometries | `peverati/ACCDB` `bd1f6894` | GPL-3.0 | Morgante & Peverati, JCC 40, 839 (2019); Karton et al., JCC 38, 2063 (2017) |
| rMD17 | ethanol trajectory (cross-check), splits | figshare 12672038 | CC0 | Christensen & von Lilienfeld, MLST 1, 045018 (2020) |
| SPICE 2.0.1 | energies and gradients of drug-like molecules, dimers, ions, water clusters and amino acids at ωB97M-D3(BJ)/def2-TZVPPD | Zenodo 10975225 | CC0 | Eastman et al., Sci. Data 10, 11 (2023); JCTC 20, 8583 (2024) |
| RDB7 1.0.1 | electronic energies of reactants, transition states and products of 11,926 gas-phase reactions of H, C, N, O, CCSD(T)-F12a/cc-pVDZ-F12; a selection is used | Zenodo 6618262 | CC BY 4.0 | Spiekermann, Pattanaik, Green, Sci. Data 9, 417 (2022), doi:10.5281/zenodo.6618262 |
| MSR-ACC/TAE25 v3 | atomization energies of closed-shell molecules up to Cl, CCSD(T)/CBS (W1-F12); a selection is used | Zenodo 17629321 | CDLA-Permissive-2.0 | Ehlert et al., arXiv:2506.14492, doi:10.5281/zenodo.17629321 |
| NIST CCCBDB | calculated harmonic frequencies + same-level geometries (CCSD(T)/cc-pVTZ, B3LYP/6-31G*), experimental dipole list | release 22 (May 2022), <https://cccbdb.nist.gov/> | US-government factual data (SRD 101) | NIST CCCBDB, NIST Standard Reference Database 101 |

**BOTNet and rMD17 frames are left out of new training sets.** Their forces
come from other functionals and smaller basis sets than ωB97M-V/def2-TZVPPD,
which g-xTB reproduces. A network trained on them learns that difference, and
in the recorded run the 3BPA forces moved away from the reference. The NCI
Atlas and SPICE gradients take their place.
`tools/scripts/fold_nn_corpus.py` takes forces from those two only.

<a id="base-spice-sample"></a>

**The SPICE sample.** SPICE holds 2,008,628 conformations of 113,999 molecules.
`tools/scripts/prepare_nn_corpus_spice.py` takes few conformations of many molecules,
because the conformations of one molecule repeat the same bonds. `convert` makes a
first sample (at most 36 atoms), `extend` adds molecules of every subset in three
stages of equal composition. A later `extend --known <samples> --train-only` adds other
molecules and leaves the held-out sets as they are. `merge` joins them, because the trainer refuses a subset
name that occurs in two manifests. The training part of both:

| subset | molecules in SPICE | trained on | relative energies | force frames | atoms (min/median/max) | charged | median energy (kcal/mol) |
|---|---|---|---|---|---|---|---|
| PubChem | 28,039 (with B, Si) | 1,836 | 4,268 | 2,432 | 8/38/50 | 4 % | 33 |
| PubChem with B or Si | | 265 | 632 | 367 | 9/35/50 | 0 % | 26 |
| DES370K dimers | 3,490 | 1,578 | 3,721 | 2,143 | 2/19/34 | 34 % | 8 |
| DES370K monomers | 374 | 274 | 610 | 336 | 3/13/22 | 4 % | 14 |
| amino acid and ligand | 79,967 | 580 | 586 | 583 | 31/56/72 | 30 % | 7 |
| dipeptides | 677 | 414 | 828 | 414 | 29/44/60 | 40 % | 46 |
| ion pairs | 28 | 24 | 144 | 48 | 2/2/2 | 54 % | 30 |
| solvated PubChem | 1,397 | 108 | 108 | 108 | 64/98/110 | 8 % | 44 |
| solvated amino acids | 26 | 21 | 21 | 21 | 79/88/96 | 19 % | 77 |
| water cluster | 1 | 1 | 24 | 6 | 90/90/90 | 0 % | 43 |

Differences from SPICE that are on purpose:

- A molecule gives two or three energies, evenly over its energy-ordered
  conformations with the highest one included. The energies are therefore larger than those of a
  random conformation (PubChem: median 33 against 24 kcal/mol).
- Molecules with a net charge or with Li, B, Na, Mg, Si, P, K, Ca, Br or I are drawn
  first, for at most two fifths of a subset.
- Conformations with a gradient component above 0.2 Eh/bohr are left out (0.1 % of
  the dimers, 0.6 % of PubChem, 1 % of the ligand pairs).
- The ligand pairs have two or three conformations each and are 70 % of the
  molecules of SPICE. They are 11 % of the molecules here.

No molecule, and no bond-graph family, is in two of the training, validation and
test parts, and none of the training part is in the held-out reactions of the
other sources.

<a id="base-reaction-samples"></a>

**The RDB7 and TAE25 selections.** `tools/scripts/prepare_nn_corpus_reactions.py`
reads both deposits and writes manifests; neither they nor what is made of them are
part of this repository. Both contribute barriers, reaction energies and bond energies
that SPICE and GMTKN55 hold few of. Left out: whatever the reaction corpus holds in
any of its parts (885 reactions of RDB7, 83 molecules of TAE25), and species whose
single-reference energy is in doubt (a T1 diagnostic above 0.02; more than 3.5 % of
the atomization energy from the triples or a singlet-triplet gap below 0.05 Eh).

| source | usable (training / validation) | used | what the choice evens out |
|---|---|---|---|
| RDB7 | 5,929 / 614 reactions | 1,500 / 150, each with its barrier and its reaction energy | the bonds that break and form |
| TAE25 | 42,038 / 4,869 molecules | 2,500 / 250 | the bonds and the coordination of the elements |

A third of each is drawn at random. A tenth of the compositions is set aside for
validation, so isomers never stand on both sides.

**Download status.** Every file of the first six rows is on disk
(22 files, SHA256 in `raw/sources.json`). CCCBDB has no bulk download: the
fetcher selects each species through the site's own form flow, one request at
a time. The site answered a 2-second spacing with HTTP 429 after 26 pages; the
fetcher now spaces requests 15 s apart and obeys 429 by waiting `Retry-After`
and doubling its spacing (a third 429 in a row stops it; a bot-challenge page
stops it at once and is never worked around). At that rate the two cohorts
(846 neutral non-isotopologue molecules completed at CCSD(T)/cc-pVTZ, and the
B3LYP/6-31G* population) take most of a day; the run is resumable.

**Scope difference from gfn2-rs, stated.** gfn2-rs kept 292 CCSD(T)/cc-pVTZ
and 412 B3LYP/6-31G* species after dropping imaginary modes, isotopologues,
ions and mode-count/linearity inconsistencies, but did not publish which
species; the fetcher therefore takes the whole population those rules select
from (neutral, non-isotopologue, more than one atom, a completed calculation
at the level), and the conversion applies the remaining rules. A frequency
target has no dataset kind in gxtb-rs yet (`kind = "reaction" | "frame"`), so
the CCCBDB pages are kept raw until one exists.

<a id="base-122-conversion-status"></a>

#### 12.2 Conversion status

- **psi4** (`tools/scripts/psi4_database.py`, read through `ast`, never executed):
  844 dimers with a canonical reference — S22 22, S22by5 110, S66 66,
  S66by8 528, HBC6 118 — each as the reaction dimer − monomer A − monomer B
  with the monomers at the dimer geometry (psi4's unCP definition), written to
  `noncovalent/<split>/` by `prepare_nn_corpus.py` (94 complexes; the three
  manifests pass the Rust dataset checker). The split unit is the complex: a
  dissociation curve and its equilibrium point share one split.
  `prepare_nn_corpus.py` needs ASE for the BOTNet frames (run it with an
  environment that has it).
  **NBC10 is excluded**: its geometries are Z-matrix templates filled in a
  loop with `% vars()`, which cannot be read without executing the module.
- **v2 corpus** (`tools/scripts/prepare_nn_corpus_v2.py --raw <dir>/raw --output
  <dir2>`; the v1 script and its whole-subset split are kept for
  reproducibility): GMTKN55, MOR41, W4-17 and psi4 reactions, BOTNet and rMD17
  frames, 2,274 reactions and 8,545 force frames, 1,363 exclusions with
  reasons. All nine manifests pass `gxtb-rs-train dataset check`.
  - **MOR41**: parsed with the GMTKN55 `.res` grammar (reference
    DLPNO-CCSD(T)/CBS); no `.CHRG`/`.UHF` files, and every structure passes an
    electron-parity check against its multiplicity. 23 of 41 reactions are
    kept: the other 18 each contain a species of 44–74 atoms, above the
    40-atom limit (`--max-atoms`).
  - **W4-17**: the 203 total atomization energies of ACCDB's
    `DatasetEval.W4-17_kcal.csv`; the 140 molecules whose geometry matches a
    GMTKN55 W4-11 structure (same composition, sorted distances within
    2e-3 Å) are excluded with the GMTKN55 copy kept, leaving 63. The derived
    ACCDB sets in the same file (HAT707, BDE99, ISOMERIZATION20, SN13) are
    not converted.
  - **rMD17 ethanol**: the official `index_train_01` / `index_test_01` frames
    (PBE/def2-SVP; kcal/mol → Eh, kcal/mol/Å → Eh/bohr). Identical frames
    (1e-5 Å) are kept once, published tests first: 31 rMD17 frames were
    BOTNet ethanol frames (8 train, 23 test), 24 BOTNet frames are rMD17 test
    frames, and BOTNet's own files overlap by 1,019 frames.
  - **Split** (the paper's style: system-wise, stratified by subset,
    85/5/10): a group is the union of reactions sharing a geometry of ≥ 3
    heavy atoms, a psi4 complex, or the chemical family (bond-graph
    Weisfeiler–Lehman hash with charge and multiplicity) of their PRINCIPAL
    structure — the largest species: the dimer, the molecule of an
    atomization energy, the conformers of a conformer energy. 845 groups,
    the largest BUT14DIOL's 65 conformer energies; within each subset whole
    groups go to the split furthest below its target. Reactions
    1,954 / 94 / 226. Single-molecule conformer subsets (BUT14DIOL, MCONF,
    PCONF21, SCONF) are one group each and train-only. Frames: a published
    test file is test-only, every other file splits 85/5/10 per file
    (3,593 / 210 / 4,742).
  - **Leakage audit** (asserted by the script, reported in
    `provenance.json`): no geometry of ≥ 3 heavy atoms, no principal
    family and no frame in two splits. REPORTED, not grouped: 69 small
    geometries (< 3 heavy atoms, e.g. H2O, CH4) shared across splits, and
    71 validation / 178 test reactions that contain a family some training
    reaction also contains through a non-principal species (a reactant or a
    monomer) — grouping those would chain most of the corpus into one group.

Outstanding: per-record verification of the reference methods (recorded
per source, `method_verified` pending for GMTKN55 subsets), the NBC10
geometries, and a frequency dataset kind for the CCCBDB cohorts.

**Restart pilot (pre-MACE network, before v0.4.2's switch to MACE; its
checkpoint no longer loads).** A real-data RG18 run (three reactions, six
structures, 951 weights) checked the energy-training and restart plumbing: eight continuous
steps and four-plus-four resumed steps wrote byte-identical checkpoints
(SHA256 `0b12b0a5ab0e044efd403996ad2243ec261525b6cb5ffea751369be2c11c9812`).
It has no holdout and a negligible loss reduction; it is not a model to use.
No trained model has been qualified yet, and best-model selection on a
validation set is still to be validated.

---

<a id="supplements"></a>

### DES370K and corrected BH9

<a id="supp-sources-and-energy-references"></a>

#### Sources and energy references

<a id="supp-des370k"></a>

##### DES370K

Donchev, Taube, Decolvenaere et al., *Quantum chemical benchmark databases of
gold-standard dimer interaction energies*, Scientific Data 8, 55 (2021).
[Paper DOI: 10.1038/s41597-021-00833-x](https://doi.org/10.1038/s41597-021-00833-x).
Data were obtained from the authors' [Zenodo v1.0.0 deposit](https://zenodo.org/records/5676266),
[dataset DOI: 10.5281/zenodo.5676266](https://doi.org/10.5281/zenodo.5676266).

- `DES370K.zip`: 262,493,084 bytes; published MD5
  `b2b2bf8bc0dd436cfc1ab159d86421fd`, verified after download.
- Full raw data: 370,959 geometries and 3,691 molecular pairs.
- Reference column: **`cbs_CCSD(T)_all`**, in kcal/mol. The SNS-MP2 prediction
  column `nn_CCSD(T)_all` is not used as a teacher.
- Coordinates are Angstrom, as verified against `DES370K_meta.csv`.
- References use `E(dimer) - E(A) - E(B)`. Monomers are split at `natoms0`,
  retaining their dimer coordinates and individual charges. Closed-shell
  singlet electron parity is checked for both monomers and the dimer.
- Dataset license: DESRES data sets LICENSE agreement. Consult the authors'
  [dataset deposit](https://zenodo.org/records/5676266) for the supplied terms.
  The separate license text is absent from this checkout.

<a id="supp-bh9-official-2022-correction"></a>

##### BH9: official 2022 correction

Prasad, Pei, Edelmann, Otero-de-la-Roza and DiLabio, *BH9, a New Comprehensive
Benchmark Data Set for Barrier Heights and Reaction Energies: Assessment of
Density Functional Approximations and Basis Set Incompleteness Potentials*,
J. Chem. Theory Comput. 18, 151-166 (2022).
[Original paper DOI: 10.1021/acs.jctc.1c00694](https://doi.org/10.1021/acs.jctc.1c00694).

**Use the corrected references, not the original erroneous SI.**
[Correction DOI: 10.1021/acs.jctc.2c00362](https://doi.org/10.1021/acs.jctc.2c00362),
[corrected SI on ACS Figshare](https://acs.figshare.com/articles/dataset/19762743),
[SI DOI: 10.1021/acs.jctc.2c00362.s001](https://doi.org/10.1021/acs.jctc.2c00362.s001).

- `ct2c00362_si_001.zip`: 6,434,545 bytes; verified published MD5
  `f8bdf744fb15c6f885c134027adb1b4c`.
- 449 reactions in nine categories; forward barriers, reverse barriers and
  reaction energies, at DLPNO-CCSD(T)/CBS using the focal-point references.
- The literal DB grammar `molc coefficient charge multiplicity` is parsed
  without executing source code. Coordinates, charges, spin and coefficients
  are preserved. References are checked against `Reference.org`.
- `forward - reverse` agrees with reaction energy within 0.025 kcal/mol,
  allowing independent decimal rounding. Original labels remain unchanged.
- Corrected SI license: **CC BY-NC 4.0**. Preserve the authors, DOI and
  [license terms](https://creativecommons.org/licenses/by-nc/4.0/).
  Raw and converted training data are outside code distributions.

<a id="supp-force-labels"></a>

#### Force labels

At , BH9 reactants, products and transition states receive
**inferred stationary zero-force labels**. These are not published force
vectors and are not DLPNO-CCSD(T) gradient labels. Final geometries are
optimized and checked with vibrational calculations at
CAM-B3LYP-D3(BJ)/6-311++G**. A transition state is also a stationary point.
[Authors' public manuscript, geometry-generation sections](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/60ec6351338e92f5950a55bd/original/bh9-a-new-comprehensive-benchmark-dataset-for-barrier-heights-and-reaction-energies-assessment-of-density-functional-approximations-and-basis-set-incompleteness-potentials.pdf).

Optimization is finite precision and uses a different method from the energy
reference. The provenance field `bh9_force_origin` and frame comment
`stationary_zero_force_BH9` distinguish these assumptions from genuine MD forces.

DES370K monomers use **constrained optimization** of hydrogen-containing
bonds and angles; MD-derived configurations also contain internal deformation.
This does not establish zero forces in every Cartesian component. Its public
CSV has no force-vector columns. DES370K therefore contributes energy labels
only. MD origin alone is not a zero-force label. Genuine published MD forces
can be used after checking their methods, units and splits.

<a id="supp-selection-and-frozen-holdout-protection"></a>

#### Selection and frozen holdout protection

- Preserve the full raw archives and leave the original corpus unchanged.
- Select at most eight DES370K geometries per unordered SMILES/charge pair,
  using equally spaced quantiles of CCSD(T) interaction energy and geometry-ID
  tie breaks. This deterministic selection includes attractive, weak and
  repulsive configurations; it is not a uniform sample of all geometries.
- All 370,959 raw DES370K points pass the 40-atom cap. From 29,528 initial
  representatives, remove 64 overlapping frozen held-out molecular pairs and
  48 additional held-out family/geometry overlaps.
- Neutral, ion-neutral and ion-ion pairs use separate WTMAD subsets because
  their reference-energy scales differ substantially.
- The 40-atom cap excludes 156 whole BH9 reactions; retain 293 reactions.
  All three references for one reaction remain in the same split.
- Protect existing validation/test geometries, principal bond-graph families
  and monomer pairs. Groups overlapping only existing train stay train.
  Otherwise use the corpus-v2 identity/family definitions and whole-group
  deterministic 85/5/10 splitting.
- Retain the original small-reactant sharing exception. Deduplicate BH9 force
  geometries, assigning a shared small geometry to one force split with test
  priority. Eight existing geometries retain their old labels rather than
  receiving duplicate zero targets.

<a id="supp-original-augmented-pools"></a>

#### Original augmented pools

| Addition | Train | Validation | Test |
|---|---:|---:|---:|
| DES370K interaction energies | 25,136 | 1,432 | 2,848 |
| BH9 barriers and reaction energies | 753 | 42 | 84 |
| BH9 forward barriers and reaction energies selected for learning | 502 | 28 | 56 |
| BH9 inferred stationary forces, now included | 931 | 49 | 109 |
| Closed-shell component of those BH9 forces | 546 | 22 | 61 |

The initial augmented launch refused open-shell deployed-force gradients and
saved no update. The previous training stage therefore used
`BH9_forces_closed_shell`, retaining open-shell energy references. The full
`BH9_forces` manifests also contain open-shell forces:
train385/validation27/test48.
Selection hashes are recorded in `closed-shell-force-selection.json`.
The maintainers subsequently requested implementing the open-shell force gradient.
The implementation passed its derivative and regression gates,
as well as two-update actual-BH9 doublet probes at both model depths.
The later augmented force objective used the full `BH9_forces` manifests; weakness selection below applies to its training partition.

Original augmented pools: **4,688 training force frames and 27,592 energy
references**; validation 274 force frames and 1,554 energies. Test data are
not used for learning or model selection. Batches are **16 force frames and
32 energy references**, including the required reaction structures.
Validation is evaluated every 100 steps.

The Rust loader reports 85,599 training structure views and 4,890 validation
structure views across the combined manifests. These counts include repeated
geometries needed by different references, rather than unique geometries.

The original augmented data include neutral molecules, anions and cations:

| Total charge | Training structure views |
|---|---:|
| -2 | 7 |
| -1 | 5,443 |
| 0 | 68,327 |
| +1 | 11,462 |
| +2 | 360 |

There are 17,272 non-neutral structure views. The BH9 force pool includes
3 dianions, 92 monoanions and 73 monocations; these are distinct force frames.
Charge and spin multiplicity are separate labels. The network's global heads
receive total charge and multiplicity in addition to the pooled descriptor.

BH9 reverse barriers are excluded from the learning and model-selection
objective because `reverse = forward - reaction`, subject to published label
rounding. The largest discrepancy in the retained 293 reaction groups is
0.010000000000005116 kcal/mol. No reference is recomputed or rescaled.
`BH9_forward_reaction` manifests point to the original forward/reaction CSVs
and geometries. The complete original train/validation/test manifests retain
reverse barriers for separate evaluation, and all stationary force labels
remain included. Both remaining targets stay in their original reaction split.

<a id="supp-reproduction-and-checks"></a>

#### Reproduction and checks

[prepare_nn_supplements.py](../tools/scripts/prepare_nn_supplements.py) requires numpy
and ASE and reuses its sibling `prepare_nn_corpus_v2.py`. Source programs in
archives are never executed. Use a fresh output directory.

```bash
python tools/scripts/prepare_nn_supplements.py \
  --raw ~/nn-supplements/raw \
  --base ~/nn-corpus-v2 \
  --output ~/nn-supplements/corpus-v1 \
  --des-per-pair 8 --max-atoms 40
```

Output `provenance.json` records source SHA256s, references, split decisions,
exclusions and output hashes; `summary.json` records counts. All nine original
supplement manifests and three active closed-shell force manifests passed Rust
`gxtb-rs-train dataset check`. This verifies format, charge, multiplicity,
coefficients and labels; it does not certify SCF convergence or accuracy gains.

Create the nonredundant learning selection without modifying the full corpus:

```bash
python tools/scripts/prepare_bh9_training_selection.py \
  --source ~/nn-supplements/corpus-v1/BH9 \
  --output ~/nn-supplements/corpus-v1/BH9_forward_reaction
```

[The selection script](../tools/scripts/prepare_bh9_training_selection.py) uses the
Python standard library, refuses an existing output directory, checks reaction
group splits and rounded-label consistency, and records source hashes and the
full evaluation manifest paths. It excludes entire reverse subsets rather than
creating empty subsets that would alter WTMAD normalization.

Raw archives and the converted corpus live in `~/nn-supplements/`,
outside packaged source. Every dot-prefixed directory at every depth is excluded
from zip, Cargo and Python distributions.

<a id="stationary-force-labels"></a>

<a id="stationary-initial-stationary-force-sidecar-"></a>

### Initial stationary-force sidecar

`run1_train.toml` (a local working file, not distributed) now includes the training and validation manifests
from `~/nn-corpus-v2-stationary-forces`. They supplement the original
reaction, noncovalent and BOTNet/rMD17 datasets. Energy fitting remains disabled;
the stationary frames contain no absolute energy labels.

| Verified selection | Train | Validation | Test |
|---|---:|---:|---:|
| W4-11 closed-shell molecules | 75 | 5 | 10 |
| W4-17 closed-shell molecules | 52 | 9 | 23 |
| MB16-43 principal artificial molecules | 19 | 0 | 2 |
| S22 whole equilibrium dimers | 18 | 1 | 3 |
| Total | 164 | 15 | 38 |

The force pools are now 3,757 training frames, 225 validation frames and 4,780
test frames, including the original genuine-force frames. `batch_frames = 32`
draws from the combined pool, so it does not reserve thirty-two genuine-force frames
plus additional stationary frames. All use `force_weight = 1`. The separate
test manifest is for subsequent evaluation and is not loaded during training.

<a id="stationary-evidence-and-scope"></a>

#### Evidence and scope

- W4 molecular geometries: CCSD(T)/cc-pV(Q+d)Z optimization, documented by
  the original authors in [W4 Lambda, computational methods](https://arxiv.org/html/2312.09062v2#S2).
- MB16-43: reoptimization at TPSS-D3/def2-TZVP in
  [GMTKN55 Supporting Information, SI.1.1](https://www.chemie.uni-bonn.de/grimme/de/software/gmtkn/si_gmtkn55.pdf).
  Only principal 16-atom artificial molecules are selected, not their decomposition products.
- S22: equilibrium whole dimers, distinguished from the displaced S22x5
  geometries in the [authors' description of the extension](https://www.pnnl.gov/publications/comparative-study-selected-wave-function-and-density-functional-methods-noncovalent).
  Monomers extracted at the dimer geometry are not independently optimized.

These targets infer approximately zero forces at the optimization method.
They are not measured gradients at the method of the reaction-energy reference.
No reference-gradient calculation or new geometry optimization was performed.
Other subsets are left unverified; S66's interpolated distance minimum is not
treated as evidence that all Cartesian derivatives vanish.

Single atoms provide no force signal. The deployed-force path did not support
open-shell structures when this initial sidecar was prepared. Both are excluded from these extra
frames while remaining in the original reaction datasets.

<a id="stationary-reproduction-and-verification"></a>

#### Reproduction and verification

```sh
python3 tools/scripts/prepare_stationary_force_frames.py \
  --corpus ~/nn-corpus-v2 \
  --output ~/nn-corpus-v2-stationary-forces
```

Use a new output directory when regenerating; the script refuses to overwrite
one that exists. The sidecar `provenance.json` records each inclusion,
exclusion, evidence URL, geometry method, source hash and output hash.

Geometry fingerprints use the corpus-v2 convention: element-labelled pair
distances rounded to 1e-5 Angstrom, with charge and multiplicity. Identical
geometries are retained once, held-out data first (test, then validation, then
train). Genuine force references always take precedence over inferred ones.

Independent data verification confirmed that all 5,964 original corpus files
match their recorded hashes, added coordinates and charges are preserved,
every added force component is zero, there are no absolute energy labels,
and the sidecar has neither cross-split geometry duplicates nor duplicates of
the genuine force frames.

The Rust loader was updated to accept a frame with complete force labels and
no `energy=` tag. Completely unlabelled frames and malformed labels still fail,
and an enabled energy loss still refuses a frame without an energy reference.
The run launcher builds the current source and copies that binary to its own
run directory; a previously built binary cannot ingest the force-only sidecar.

The updated release binary passed `dataset check` on all three sidecar
manifests: 164 / 15 / 38 force references, no energy references, singlets only.
Rust tests passed for force-only ingestion and loss calculation, refusal of
completely unlabelled and partially force-labelled frames, malformed energy
and dipole labels, and the existing dataset-build round trip. The release
build, launcher syntax check and `git diff --check` also passed.

<a id="weakness-screening"></a>

### Weakness screening

<a id="screen-evidence-from-the-g-xtb-paper"></a>

#### Evidence from the g-xTB paper

Froitzheim, Mueller, Hansen and Grimme, *g-xTB: A General-Purpose Extended
Tight-Binding Electronic Structure Method for the Elements H to Lr (Z=1-103)*,
ChemRxiv (2025), Version 1,
[doi:10.26434/chemrxiv-2025-bjxvt](https://doi.org/10.26434/chemrxiv-2025-bjxvt).
Section 4.9, printed page 34, describes these limitations:

| Property | Reported issue |
|---|---|
| C-H stretching | Frequencies too high by 50-150 inverse centimeters |
| IR intensities and response derivatives | Basis limitations, particularly for complex electronic structures |
| Bonds involving second-row elements, using the paper's terminology | Short bonds associated with excessive short-range exchange |
| Carbon-rich pi stacking | Residual overbinding |
| Small-molecule NCI dissociation, including CO2 | Artificial basis-charge transfer; errors up to 3 kcal/mol |
| Non-classical carbocations | Excessive energetic penalty |
| Small or positive electron affinities | Underestimation associated with missing diffuse functions |
| Singlet-triplet excitation energies | Overestimation by about 0.2-0.3 eV |

Section 4.3 also identifies conformational energies as a remaining challenge;
Section 4.8.4 discusses gradient outliers from diffuse states and compressed
H-H contacts. These observations motivate targeted data selection. They do not
establish the sign or magnitude of each error in this Rust parameter set.
The [official repository](https://github.com/grimme-lab/g-xtb) describes changes
beyond the preprint. Direct residual measurements below determine selection
without waiting for another publication.

<a id="screen-what-the-network-can-correct"></a>

#### What the network can correct

The network shifts parameters of the g-xTB Hamiltonian by an amount that
depends on the elements and positions around an atom. It cannot add basis
functions, and its shifts are bounded and depend neither on the charge nor on
the spin of the system; the [density head](#13-the-density-head-charge-and-spin)
reads both. That decides which of the described limitations it can reach. The
column "Reach" is this project's judgement, not a statement of the paper.
MADs are in kcal/mol: the paper's (SI, g-xTB column) and the MAD of this
implementation over the reactions of the corpus' training and validation
splits, which are part of each set.

| Limitation | Source | Paper | Here | Reach | Trained on | Measured on |
|---|---|---:|---:|---|---|---|
| Ionic liquids underbound (IL16) | §4 | 4.80 | 5.23 | yes: one sign, neutral reference geometry | IL16, IHB100, Ionic43, SPICE dimers | IL16, IHB100 |
| Artificial charge transfer in complexes of small molecules | §4.9 | up to 3 | 1.06 (SH250), 0.67 (CO2Nitrogen16) | yes, through `eeqbc_chi` and `cn_covalent_radius` | SH250, D1200, CO2Nitrogen16, SPICE dimers | SH250, CO2Nitrogen16 |
| Carbene hydrogen bonds (CARBHB12) | SI | 2.38 | 1.53 | yes | CARBHB12, HB300 | CARBHB12 |
| π stacking overbound | §4.9 | 0.43 (S66) | 0.37 | yes, small | S66x8, D442, YMPJ519 | S66, S66x8 |
| Water and hydrated-ion clusters (WATER27) | SI | 7.41 | 6.55 | partly: neutral and protonated clusters are underbound by about 10 %, hydroxide clusters overbound by 4–9 | WATER27, Shields38, H2O6Bind8, FmH2O10, CE20 | WATER27, Shields38 |
| Halogen-rich dimers, ylides, bond energies (AL2X6, YBDE18, HEAVYSB11, ALKBDE10) | SI | 4.3–8.5 | 5.0–9.6 | yes where the element pair occurs in training | the same sets, MB16-43, W4-17 | the same sets by folds |
| Artificial molecules (MB16-43) | SI | 30.1 | 28.1 | partly: few examples of each environment | MB16-43 | MB16-43 |
| Barrier heights (BH76) | SI | 4.09 | 4.21 (mean −3.03) | partly: stretched bonds are distinguishable by geometry | BH76, BHPERI, CRBH20 | BH76, BHPERI |
| Conformational energies | §4.3 | 0.1–1.4 | 0.1–1.7 | partly: limited by the basis | Amino20x4, YMPJ519, Melatonin52, SPICE PubChem | ICONF, PCONF21, Amino20x4 |
| Bonds of second-row elements too short | §4.9 | – | – | yes, through the forces | atlas and SPICE gradients | force rows with P, S, Cl |
| C–H stretch 50–150 cm⁻¹ too high | §4.9 | – | – | partly: forces off the minimum carry the curvature | SPICE gradients | SPICE force rows |
| Non-classical carbocations | §4.9 | 1.59 (PArel) | 1.49 (PArel) | partly: only the density head sees the charge | PArel | PArel |
| Ionization energies (G21IP, DIPCS10) | SI | 10.7, 21.8 | 9.4, 26.1 | little: neutral and cation at one geometry get the same shifts, only the density head differs | G21IP, DIPCS10 | G21IP |
| Electron affinities (G21EA) | §4.9 | 8.59 | 9.89 (mean −9.57) | little: no diffuse functions, charge seen by the density head only | G21EA, EA13 | G21EA |
| Singlet–triplet gaps too large, low-spin bias | §4.9 | – | – | little: only `spin_scale` and the density head act on the spin | – | not measured |
| IR intensities, polarizability derivatives | §4.9 | – | – | no: minimal basis, and no such reference in training | – | not measured |
| Fullerene isomers (C60ISO) | SI | 8.60 | – | no: the reference method of the training differs from the benchmark values by 11.9 | – | not measured |

A subset that gets worse is reported with the ones that improve: the target of
the training is the sum over all of them.

<a id="screen-des370k-selection-using-measured-baseline-errors"></a>

#### DES370K selection using measured baseline errors

The original supplement contains 25,136 training energy references, compared
with 2,456 energy references from the other training sources. Matching counts
alone would not identify the affected chemistry. Instead, select chemistry and geometry
corresponding to a documented issue, then measure uncorrected g-xTB errors.

All 370,959 original DES370K rows were inspected by molecular composition.
**CO2 is absent**, so this source cannot supply the proposed CO2 dissociation
correction. DES370K also cannot supply intramolecular conformer, vibration,
electron-affinity or excited-state labels.

Only the existing training split is eligible. Of its 192 records whose two
SMILES strings each contain at least six aromatic carbons, 161 satisfy the
geometric stacking filter: inferred six-member C/N rings with bond distances
1.20-1.62 Angstrom, ring-plane RMS at most 0.15 Angstrom, normals within
30 degrees, plane separation 2.3-8.0 Angstrom and lateral offset at most
3.5 Angstrom. This reproducible geometric definition is a candidate filter,
not a reference-energy or force label.

Uncorrected g-xTB was evaluated on all 483 necessary structure views with
energy tolerance 1e-8 Hartree and exactly zero NN shifts. All converged.
Interaction energies use the original dimer minus its two monomers at the
dimer coordinates. No training updates or weight changes occurred.

Keep candidates with absolute interaction-energy residual at least
**0.25 kcal/mol**, a stated training-only selection threshold. This yields
**77 references from 21 molecular pairs**, comprising 40 attractive and
37 repulsive reference geometries. Six residuals are negative and 71 are
positive. Positive residuals mean insufficient attraction in the attractive
region or excessive repulsion in the repulsive region. The median absolute
residual is 0.772639 kcal/mol and the maximum is 4.155977 kcal/mol.
Both residual signs are useful correction targets; the preprint's sign is
not imposed on the current calculation. The other 84 candidates fail the
error criterion and are excluded from this proposed supplement.

The selected supplement contains 231 structure views, all neutral singlets,
with H, C, N, O, F, Cl and Br. Other training sources continue to supply charged
and open-shell systems. References, coordinates and coefficients are retained
unchanged. No DES370K zero-force targets are inferred. Every original DES370K
validation/test file was hash-verified unchanged, and the full raw archive and
original training corpus remain available. The Rust dataset checker passes.

The reproducible selection, measured residuals and selected manifest are local
artifacts in `des370k-weakness/` (a local working file, not distributed). They are excluded from code
distributions. See [supplement provenance](#supplements) for the
DES370K source, reference method and license.

This supplement addresses aromatic contact energetics. It does not by itself
correct every g-xTB limitation or demonstrate improved holdout accuracy.

<a id="screen-screening-the-other-training-datasets"></a>

#### Screening the other training datasets

Every other source is screened individually with zero NN shifts and the same
uncorrected parameter files. Use only existing training references; do not
use validation or test errors to select examples. Keep absolute interaction
energy errors of at least 0.25 kcal/mol, other energy errors of at least
1 kcal/mol, and per-frame mean absolute Cartesian force errors of at least
0.005 Hartree/bohr. These fixed screening thresholds identify correction
targets; they are not release acceptance tolerances.

The interaction criterion applies to the noncovalent corpus and GMTKN55
AHB21, CARBHB12, CHB6, HAL59, HEAVY28, IDISP, IL16, PNICO23, RG18, S66 and
WATER27. Other GMTKN55 references, MOR41, W4-17 and BH9 use the 1 kcal/mol
criterion. This is a measured-error screen, not an assumption that every
member of a benchmark has the same weakness.

| Training source | Original references or frames | Retained |
|---|---:|---:|
| Reaction corpus, including GMTKN55, MOR41 and W4-17 | 1,238 | 797 |
| Noncovalent corpus | 716 | 359 |
| DES370K representative pool | 25,136 | 77 |
| BH9 forward barriers and reaction energies | 502 | 398 |
| MD-derived reference forces | 3,593 | 2,769 |
| Previously audited stationary zero-force frames | 164 | 43 |
| BH9 stationary zero-force frames | 931 | 3 |

The resulting training set has **1,631 energy references and 2,815 force
frames**, with all structures needed to form each retained energy difference.
All 824 training frames from the two 3BPA sources are below the force-error
threshold and are excluded; the other five MD source partitions supply the
2,769 retained reference-force frames. The three retained BH9 force frames
include one doublet. BH9 stationary force targets remain inferred zeros at
the source's optimized geometries, not published high-level force vectors;
see [supplement provenance](#supplements).

All 2,456 non-DES training energy references are evaluable. Forces use energy
tolerance 1e-12 and density/residual tolerances at most 1e-10, preserving the
deployed-force requirements. Ten BH9 training structures fail unrestricted
SCF convergence at 500 cycles. Their errors are undefined, so they are
excluded with explicit refusal reasons, rather than classified as bad
predictions or replaced by zero predictions. All other screened structures
converge. See [KI-005](guide.md#ki-005-one-bh9-force-frame-is-refused-in-the-matched-baseline-evaluation).

Original training files are preserved. Selected energy rows retain their
reference values and integer coefficients; necessary XYZ files are copied
byte-for-byte. Selected force frames retain their original complete text
blocks, coordinates, charge, multiplicity and labels. Local selection audits
map new row/frame indices to original identifiers and store each residual,
threshold, source fingerprint and decision in `training-weakness/` (a local working file, not distributed).

The seven original validation manifests and their separate test counterparts
remain unchanged. All 14,033 referenced held-out files are fingerprinted
before screening and checked again afterward. No validation/test reference
is filtered, relabeled or moved into training. Healthy 3BPA and other cases
remain available for detecting regression. Per-dataset physical energy and
force MADs are the comparison with uncorrected g-xTB; a changed training
population and its WTMAD-2 weight basis make old and new scalar losses
unsuitable for direct comparison.

<a id="screen-additional-targeted-data-candidates"></a>

#### Additional targeted data candidates

The authors' [NCI Atlas](https://github.com/Honza-R/NCIAtlas) offers D442x10
dispersion curves, SH250x10 sigma-hole contacts and R739x5 repulsive contacts.
These should be screened by current baseline errors, rather than added
wholesale. Its [gradient data documentation](https://github.com/Honza-R/NCIAtlas/blob/main/gradient/README.md)
also provides actual Cartesian gradients for dimers and monomers at
omegaB97M-D3BJ/def2-TZVPPD. Convert gradients to forces with the opposite sign,
verify units against the files and record this teacher separately from the
CCSD(T)/CBS interaction energies. Their existence does not authorize zero
forces at dissociation-scan geometries.

For intramolecular conformers, the original MPCONF196 reference study is
Rezac, Bim, Gutten and Rulisek, *J. Chem. Theory Comput.* **14**, 1254-1266
(2018), [doi:10.1021/acs.jctc.7b01074](https://doi.org/10.1021/acs.jctc.7b01074).
These data and any new CO2 curves require separate split, source and label
audits before use. No additional dataset has been included or downloaded here.

## NN-xTB implementation reference

Use [the training guide](#nn-xtb-training) for workflow and the recorded run.
This reference retains the model, schema, exact numerical contracts and
worked examples. Dataset sources and prepared-pool counts are in
[data](#nn-xtb-data-sources-and-selection); measured validation is in [evidence](#nn-xtb-evaluation-and-numerical-evidence).

Contents: [MACE](#11-the-network-is-mace), [dataset syntax](#2-the-two-dataset-shapes),
[WTMAD-2](#4-wtmad-2), [loss](#5-the-objective), [configuration](#6-the-configuration-file),
[bounded shifts](#7-saturation), [checkpoints](#8-weights-out-and-in),
[balanced tasks](#90-equal-force-and-energy-task-weights),
[epsilon-free AdamW](#901-epsilon-free-adamw-with-stable-moment-ratios),
[EMA and LR migration](#902-learning-rate-decisions-from-training-loss-decay),
[worked example](#10-a-worked-example-end-to-end),
[Hessian limits](#11-limitations-by-name), [open-shell force derivatives](#open-shell-force-derivatives).


<a id="1-what-training-actually-does"></a>

### 1. What training actually does

Semi-empirical tight binding fixes one parameter set per element:
`pa_hubbard_parameter[6]` is one number for every carbon in every molecule.
NN-xTB
([Xia, Thie, Soon and Barca, *Nat. Commun.* **17**, 7302 (2026)](https://doi.org/10.1038/s41467-026-73184-z))
keeps the g-xTB functional form exactly as it is and learns a per-ATOM shift to
those parameters from the atom's environment, so a carbonyl carbon and a methyl
carbon no longer have to share a hardness.

The network emits an unbounded real `x` per (atom, parameter class). What
reaches the calculation is the bounded shift

```text
B(x) = s · tanh(c · x / s),   c = 1e-4,   |B| < s
```

with `s` the class's bound. Three things ride on that one expression:

* **bounding** — `|B| < s` keeps a parameter inside a physically sensible
  window no matter what the network emits, including during early training when
  it emits out-of-range values;
* **identity initialization** — the readout's last layer starts at exactly
  zero, so an untrained model predicts `x = 0`, so `B(0) = 0`, so the
  calculation is baseline g-xTB **bit for bit**. Training starts from a surface
  that is known to be correct and moves away from it;
* **smoothness** — `tanh` is `C^∞`, so the potential energy surface stays twice
  differentiable and the learned forces are consistent with the learned
  energies. This is why there is no `clamp` anywhere (see [§7](#7-saturation)).

The seventeen shiftable classes — fifteen per atom or per atom-shell, two
Global (one value per structure, §1.2) — their bounds and the rationale for
each are in `src/nn/registry.rs`; `gxtb-rs-train shifts` prints them for a
given model and structure.

<a id="11-the-network-is-mace"></a>

#### 1.1 The network is MACE

NN-xTB learns its shifts with MACE (Batatia, Kovács, Simm, Ortner and Csányi,
NeurIPS 2022), and so does this crate since v0.4.2 (`src/nn/model.rs`, the
product basis in `src/nn/symmetric.rs`). Per interaction layer:

```text
h̃_j  = W_up · h_j                                             (per degree)
A_i   = (1/n̄) Σ_j u(r_ij) R(r_ij) · (h̃_j ⊗ Y(r̂_ij))                   the A-basis (edge coupling)
m_i   = Σ_{ν,η} W_{z_i,ν,L,η,k} · B^{ν,L}_η(W_A · A_i)          the symmetric contraction
h_i'  = W_m · m_i + W^skip_{z_i} · h_i                         (residual block, every layer)
z_i    = scalars of h_i^(T)                                   final layer only
x_i,p  = MLP_p(z_i)                                          independent parameter heads
x_g    = MLP_g(Q, M, Σ_i z_i)                                global heads (§1.2)
```

Here `R(r)` is a biased MLP of the enveloped Bessel features. The scalar
`u(r)` also multiplies its complete contribution on each edge. Its triple
zero at the cutoff gives continuous energies, forces and Hessians as edges
leave the graph. The angular value used by the contraction is therefore
`u(r) Y(r̂)`, including its radial derivatives in forces and curvature.
Existing checkpoints retain all learned coefficients. Their predicted shifts
can change within the cutoff under this corrected edge weighting. The radial
polynomial follows Eq. (8) of Gasteiger, Groß and Günnemann. The angular
contraction follows Batatia et al. Applying the gate to the complete
biased message is the implementation choice in this crate.
[Directional Message Passing for Molecular Graphs](https://arxiv.org/html/2003.03123v2)
and [MACE](https://doi.org/10.52202/068431-0830).

`B^{ν,L}` are the generalized Clebsch–Gordan polynomials of degree `ν` in the
A-features (the `U` tensors of MACE), so one layer carries `(ν + 1)`-body
features; the weights of the contraction, the skip connection and the
embedding depend on the atom's element (one row per element of the model's
species list — by default the training set's elements — plus one row shared
by every other element). An atom of an element outside the training keeps the
parameters of g-xTB, and no other atom counts it among its neighbours: its row
was never trained, so a neighbour that read it would get arbitrary shifts. The
trained atoms get the shifts they have without it. The command line, Python and
ASE name such elements in a warning. The `U` tensors are computed, not transcribed: as
the null space of the O(3) equivariance constraint on the network's own real
harmonics, in a canonical basis, and their number for every `(ν, L)` is gated
against the irrep multiplicity from character theory. Every coupling keeps
natural parity, so the readout reads true scalars and a molecule and its
mirror image get the same shifts.

Features are kept `O(1)` through the layers by e3nn's conventions, as in MACE:
component-normalized edge harmonics, unit-gain edge couplings, the SiLU
second-moment gain in the radial MLP and fan-in initialization.

The capacity knobs are independent (`[model]` below): `channels`, `layers`,
`lmax` (edge harmonics and A-features), `hidden_lmax` (features passed between
layers), `correlation` (`ν`), the radial MLP's width and depth and the readout
width. Every weight matrix is initialized from `N(0, 1/fan_in)` of its own
fan-in (the contraction weights from `N(0, 1/N_basis)`), to keep initialization scales comparable as capacity changes; this does not
guarantee equal activation variance for correlated molecular environments. Weight magnitude
during training is controlled by AdamW's decoupled decay, the gradient-norm
clip and, on the outputs, the bounded map and its saturation diagnostics (§7).

New models read **only the final `L=0` features**. Each parameter class and
shell output has an independent MLP: `channels -> h -> h -> 1`, with SiLU
after the first two linear maps and no activation after the last. Parameters
are shared between atoms, but never between distinct heads. The final map
starts at zero, preserving the baseline at initialization. There are no
intermediate-layer readouts.

The attached reference paper's Methods (p. 10, Eqs. 18–20) specifies this
readout and gives the encoder sizes below. It is more specific than the
previous "only 4 x 150 is verified" description.

| preset | layers | channels | lmax | hidden_lmax | head hidden width |
|---|---:|---:|---:|---:|---:|
| `lite` | 2 | 32 | 2 | 1 | 16 |
| `medium` | 2 | 64 | 3 | 1 | 16 |
| `mace` | 2 | 128 | 3 | 1 | 16 |
| `unified` | 4 | 256 | 3 | 3 | 128 |
| `benchmark` | 4 | 150 | 2 | 2 | 128 |

`faithful` is a historical alias for `benchmark`, not a claim of complete
paper reproduction. This is a **g-xTB adaptation**: the paper uses GFN2-xTB,
atom/shell and pooled global heads, and a uniform clamp with a straight-through
estimator. This implementation has 15 per-atom/per-shell g-xTB classes, the
global heads of §1.2 on the two g-xTB counterparts of a subset of the paper's
global parameters, and class-specific smooth `tanh` bounds. Its forces use the
actual derivative of the smooth bounds. No paper accuracy is implied.

```toml
[model]
preset = "unified"
layers = 4
channels = 256
lmax = 3
readout_hidden = 128
```

Each of the three capacity fields overrides its preset independently.
`layers` and `channels` accept positive integers; `lmax` accepts 0–3, the
implemented spherical-harmonic/product-basis range. For `unified` and
`benchmark`, `hidden_lmax` follows an overridden `lmax` unless explicitly
specified. There is no four-layer cap. Changing the architecture creates a
new model; loading a checkpoint preserves the architecture it was trained
with. `grow` can preserve predictions while widening nested dimensions; it
does not change depth or readout mode, automatically expand trained element
coverage, or guarantee improved accuracy. New zero connections can delay
upstream gradients until subsequent optimizer steps.

<a id="12-global-heads-paper-eqs-17-and-21"></a>

#### 1.2 Global heads (paper Eqs. 17 and 21)

The paper predicts three scopes of parameters: atom-wise, atom-wise
shell-resolved and global — one value per geometry, from a separate
three-layer head fed by the sum-pooled final scalar features and the total
charge and spin multiplicity (Methods, Eq. 21; Supplementary Table II lists the
global parameters). This crate has the global scope too, on by default
(`[model] global_heads = true` in every preset):

```text
u    = (Q, M, z_1 + z_2 + … + z_N)          Q = total charge, M = 2S + 1
x_g  = MLP_g(u)                             one channels+2 -> h -> h -> 1 head per slot
```

`(Q, M)` lead the input so that growing `channels` appends columns instead of
moving them; the last layer starts at zero, so an untrained head predicts
baseline g-xTB exactly, like every other head.

| class | array | slots | what it scales | paper counterpart |
|---|---|---|---|---|
| `h0_kshell` | `pg_h0_kshell` | 4 (by `shell0`) | the H0 shell-pair (Wolfsberg) factor `W_ab = c·½(K_a + K_b)` | `k_ss, k_sp, k_pp, …` |
| `tb3_kshell` | `pg_tb3_kshell` | 4 (by `shell0`) | the third-order `γ3_s = Γ_A·K_l` | `K_s, K_p, K_d` in `Γ_{A,l} = K_l Γ_A` |

Both are multiplicative with a ±10% log-space bound, both are Fock-level (the
basis does not read them), and both have the full analytic chain the other
classes have: a closed-form `∂E/∂Δp` (linear-form identities on the production
EHT `H0` and third-order energy, molecular and periodic), a Route-A seed for
`∂²E/∂Δp∂R` and the Hessian, and the network's own position VJP and nuclear
Hessian through the pooled sum. The D4S globals of the paper (`s6`, `s8`,
`s9`, `a1`, `a2`) stay excluded by instruction; the remaining g-xTB global
tables (`pg_tb4_*`, `pg_h0_shpoly2`, `pg_fock_*`, the AES damping globals) are
not wired.

**What a global head costs — size consistency.** For two non-interacting
fragments the pooled input is `z_A + z_B`, so the global parameter of `A + B`
is neither `A`'s nor `B`'s and `E(A+B) ≠ E(A) + E(B)` in general. The per-atom
classes stay exactly separable (`distant_fragments_are_exactly_separable`);
the global ones are not, by construction, exactly as in the paper
(`the_global_heads_read_the_pooled_sum_and_q_m` gates the pooling itself).
The sum also grows with the structure, so on molecules much larger than the
training set a global head is extrapolating in the magnitude of its input;
`gxtb-rs-train shifts` shows how much of each global bound is spent.

**When the global heads are inactive.** Under a periodic cell (a sum over the
unit cell is not invariant under the choice of supercell) and on a structure
holding an element outside `covered_elements` (the pooled descriptor would
include an atom the model has no basis for). They then predict exactly zero —
the baseline parameter — and send no gradient; the CLI says which of the two
applies.

**Checkpoints.** `GXNNv005` records the flag; a `GXNNv004` file (written
before the global heads) loads as the same model without them, and weights
JSON version 3 likewise. Such a model trains and predicts exactly as before
(its default class list excludes the global classes); to add the heads, grow it
into an architecture with `global_heads = true` — the per-atom predictions are
kept bit for bit and the new heads start at zero.

<a id="13-the-density-head-charge-and-spin"></a>

#### 1.3 The density head: charge and spin

The heads of §1.1 read elements and positions, so a molecule and its ion get
the same shifts at one geometry. `[model] density_head = true` (off in every
preset) adds an energy that reads the atomic charges `q_A` and spin moments
`m_A` (`α − β` electrons) of the SCF, both Mulliken:

```text
E_den = Σ_A s tanh(c x_A / s)                      s = 0.05 Eh, c = 1e-4
x_A   = MLP(z_A, q_A, μ_A, Σ_B q_B w^q_n(Z_B) R_n(r_AB), Σ_B μ_B w^m_n(Z_B) R_n(r_AB))
μ     = sqrt(1 + m²) − 1
```

`z_A` are the final scalars, `R_n` the enveloped radial functions, `w` one
weight per element and function. The last layer starts at zero. The head adds
about 1,500 weights to a 16-channel model.

Three inputs were possible:

| Input | Separate molecules add up | Sees spin | Derivatives |
|---|---|---|---|
| total charge and multiplicity (the global heads of §1.2) | no: an ion changes a molecule at any distance | yes | none needed |
| charges of the electronegativity model, before the SCF | no for ions: that model spreads the charge over distant molecules | no | response of the charge model |
| **charges and moments of the SCF** | yes, beyond the 5 Å cutoff | yes | local potentials and a small kernel |

`E_den` is part of the functional the SCF minimizes. `∂E/∂q_A` enters both
Fock matrices as an atomic potential, `±∂E/∂m_A` the α and β one. The energy
stays stationary in the density, so the gradient needs no extra response
equation: it is the derivative at fixed populations, the network's chain
included, plus the overlap term every Mulliken potential has. `E_den` depends
on `m²` only; a closed shell has no spin potential.

What runs with it: energies, gradients and optimization (closed and open shell,
UKS and ROKS), solvation and external fields, static and dynamic
polarizabilities and excitation energies (the kernel is
`∂²E_den/∂(q, m)²`), Hessians, frequencies, IR and Raman. The Hessian is the
central difference of the analytic gradient (`6N` calculations). Refused by
name: quadratic and higher density response, excited-state gradients, finite-q
response, non-collinear spins, and an open shell in a magnetic field.

<a id="2-the-two-dataset-shapes"></a>

### 2. The two dataset shapes

Training data comes in two shapes, and they are not interchangeable.

<a id="21-frame-datasets--structures-with-their-own-references"></a>

#### 2.1 Frame datasets — structures with their own references

An extended-XYZ file. One frame per structure; the comment line carries the
references.

```text
3
energy=-76.4210 dipole="0.0 0.0 0.7431" charge=0 multiplicity=1
O  0.000000  0.000000  0.000000   0.001200 -0.000300  0.004100
H  0.000000  0.000000  0.957000  -0.000400  0.000100 -0.002000
H  0.926000  0.000000 -0.240000  -0.000800  0.000200 -0.002100
```

| where | what | unit |
|---|---|---|
| `energy=` | total energy | **Hartree** |
| columns 5–7 of each atom line | force (`-dE/dR`) | **Eh/bohr** |
| `dipole="x y z"` | dipole | a.u. |
| `polarizability="xx yy zz xy xz yz"` | static polarizability | a.u. (bohr³) |
| `magnetizability="xx yy zz xy xz yz"` | magnetizability | a.u. |
| `charge=`, `multiplicity=` | structure | — |
| atom coordinates | position | **Angstrom** |

The mixed convention (positions in Angstrom, everything else atomic) is the
extended-XYZ convention plus a Hartree-native code; it is unusual enough to be
worth stating twice. The two tensor tags take **six** components, not nine: a
symmetric rank-2 tensor has six independent entries, and writing nine invites a
file whose off-diagonal halves disagree.

An extended-XYZ frame can carry forces without an `energy=` label. It must
carry at least one reference, and every atom must have a force row when forces
are supplied. An enabled energy term still requires an energy reference;
force-only frames do not receive invented `energy=0` labels.

**A comment tag the objective does not know is an error.** `polarisability=`
(the British spelling) silently ignored would leave the frame training on one
reference fewer than its author intended, with no other symptom.

<a id="22-reaction-datasets--gmtkn55-shape"></a>

#### 2.2 Reaction datasets — GMTKN55 shape

Structures with no absolute reference at all, plus reactions that combine them.
This is the shape [WTMAD-2](#4-wtmad-2) is defined over.

```text
data/nn-example/
├── manifest.toml
├── ASSOC2/
│   ├── reactions.csv
│   └── structures/{h2o.xyz,h2o_dimer.xyz,hf.xyz,hf_dimer.xyz}
└── ISOM2/
    ├── reactions.csv
    └── structures/{hcn.xyz,hnc.xyz,hnco.xyz,hocn.xyz}
```

`manifest.toml`:

```toml
[dataset]
name = "nn-example"
kind = "reaction"          # or "frame"
energy_unit = "kcal/mol"   # reaction references only; default "hartree"
# frames = "frames.xyz"    # kind = "frame" only

[[subset]]
name = "ASSOC2"
structures = "ASSOC2/structures"
reactions = "ASSOC2/reactions.csv"

[[subset]]
name = "ISOM2"
structures = "ISOM2/structures"
reactions = "ISOM2/reactions.csv"
```

`ASSOC2/reactions.csv`:

```text
# system,coeff,system,coeff,...,ref_energy
h2o_dimer,-1,h2o,2,5.0
hf_dimer,-1,hf,2,4.6
```

Pairs of `(system, integer coefficient)` followed by the reference energy — an
Odd field count, at least three fields. `system` is the STEM of a file in the
subset's `structures` directory. Blank lines and `#` comments are ignored, and
a first line ending in `ref_energy` is treated as a header.

**The coefficients are integers, parsed as integers.** A CSV column read as
`f64` turns a mistyped `0.5` into a reaction that is silently half the one the
author meant, and no gate downstream can see it.

`energy_unit` is converted to Hartree once, at ingestion. Everything inside the
crate is Hartree; every report converts back for display and prints the unit.

Relative paths resolve against the manifest's own directory, so a dataset
directory can be moved or copied whole.

<a id="23-building-one"></a>

#### 2.3 Building one

```sh
# from an existing extended-XYZ file
gxtb-rs-train dataset build frames --extxyz labelled.xyz --out mydata --name mydata

# from a directory of .xyz plus a CSV of energies (`system,energy`)
gxtb-rs-train dataset build frames --xyz-dir structures --energies energies.csv \
                                   --out mydata --unit kcal/mol

# from a directory of .xyz plus a reactions CSV
gxtb-rs-train dataset build reactions --xyz-dir structures --reactions rxn.csv \
                                      --out mydata --subset MYSET --unit kcal/mol
```

`build` parses rather than copies, so a structure that would fail at training
time fails at build time, and then immediately re-loads and validates what it
wrote.

<a id="24-checking-one"></a>

#### 2.4 Checking one

```sh
gxtb-rs-train dataset check --dataset data/nn-example/manifest.toml
```

```text
dataset 'nn-example' (Reaction): 8 structures
  elements (5): H C N O F
  charges: 0 x8
  multiplicities: 1 x8
  per-structure references: none (reaction dataset)
  reactions, per subset:
  subset                         N_i   |dE|_avg,i (kcal/mol)      MAD_i (kcal/mol)   w_i
  ASSOC2                           2               4.800000                   -    2.5000
  ISOM2                            2              19.200000                   -    0.6250
  TOTAL: 4 reactions in 2 subsets, |dE|_avg,total = 12.000000 kcal/mol (COMPUTED from this dataset, not the GMTKN55 literature value)
dataset check: OK
```

Check the `w_i` column against the definition: `|dE|_avg,total` is the
`N_i`-weighted mean `(2·4.8 + 2·19.2)/4 = 12.0`, so `ASSOC2` weighs
`12.0/4.8 = 2.5` and `ISOM2` `12.0/19.2 = 0.625`. The small-reaction subset is
weighted up by four times the large one — which is the whole point of the
metric.

`check` validates every structure file, the element coverage, the charges and
multiplicities (including that their parities agree with the electron count —
an odd-electron species labelled a singlet would train the model against a
closed-shell calculation of a radical), the integer stoichiometry, and that
every reference is finite. A bad dataset is an error naming the offending row,
never a silently skipped one.

---

<a id="4-wtmad-2"></a>

### 4. WTMAD-2

GMTKN55's weighted mean absolute deviation, over the subsets of a reaction
dataset:

```text
              Σ_i N_i · (|ΔE|_avg,total / |ΔE|_avg,i) · MAD_i
WTMAD-2  =   ------------------------------------------------
                             Σ_i N_i

|ΔE|_avg,total = (Σ_i N_i · |ΔE|_avg,i) / (Σ_i N_i)
```

with `N_i` the number of reactions in subset `i`, `MAD_i` the mean absolute
deviation of the predicted reaction energies, and `|ΔE|_avg,i` the mean
absolute reference reaction energy of the subset.

Why it exists: a benchmark spanning many chemistries cannot be summarised by a
plain MAD. A subset whose reactions are hundreds of kcal/mol (atomisation
energies) would drown out one whose reactions are tenths (conformers), and a
model could look good on the average while being inaccurate on everything small.
The `|ΔE|_avg,total / |ΔE|_avg,i` factor puts them on the same footing.

**`|ΔE|_avg,total` is computed from your dataset**, never hardcoded. The
literature figure for the whole of GMTKN55 is 56.84 kcal/mol; writing that
number into the code would mis-weight every other dataset — including a subset
of GMTKN55, whose average is different by construction. The `dataset check`
output above prints the computed value.

Two uses:

* **as an eval metric** — `gxtb-rs-train eval` prints it for the model and for
  baseline g-xTB, so the number that matters is the pair;
* **as a training normalization** — `[train] normalization = "wtmad2"` scales
  each reaction's squared residual by its subset weight
  `w_i = |ΔE|_avg,total / |ΔE|_avg,i`.

Everything the weight depends on — `N_i` and `|ΔE|_avg,i` — is a property of
the reference data. None of it depends on the model's predictions. **That is
what makes it usable as a training normalization without touching a single
adjoint:** the loss picks up a constant factor per reaction and `∂L/∂Δp` picks
up the same constant, so the design §11 (analytic NN parameter adjoints and the analytic force-loss adjoint) chains are unchanged. The claim
is asserted, not assumed
(`src/nn/metrics/tests.rs::the_subset_weights_do_not_depend_on_the_predictions`
moves the predictions by orders of magnitude and compares the weights bit for
bit).

---

<a id="5-the-objective"></a>

### 5. The objective

```text
L = Σ_frames [ w_E (ΔE/N)² + w_F Σ|−g−f|²/3N + w_μ |Δμ|² + w_α ‖Δα‖_F² + w_χ ‖Δχ‖_F² ]
  + Σ_reactions w_r (Σ_k c_k E_k − ΔE_ref)²
  + λ_sat Σ_slots [ softplus(k(u−w))² + softplus(k(−u−w))² ] / k²
```

Every term is off at weight 0 and requires its own reference on every
structure; a weight without a reference is an error naming the frame.

| term | config key | unit of the MAD | reference tag | route to `∂L/∂Δp` |
|---|---|---|---|---|
| energy | `energy_weight` | Eh/atom | `energy=` | **analytic** (design §11 (analytic NN parameter adjoints)) |
| force (`force_target = "deployed"`, default) | `force_weight` | Eh/bohr | atom columns 5–7 | **analytic**: the deployed force `g = E_R + E_p p_R` (§5.3) |
| force (`force_target = "fixed_shift"`) | `force_weight` | Eh/bohr | atom columns 5–7 | analytic `E_Rp` tables; the fixed-shift component `E_R` only |
| reaction | `reaction_weight` | Eh | `reactions.csv` | **analytic** (analytic NN parameter adjoints) |
| dipole | `dipole_weight` | a.u. | `dipole=` | directed difference |
| polarizability | `polarizability_weight` | a.u. | `polarizability=` | directed difference |
| magnetizability | `magnetizability_weight` | a.u. | `magnetizability=` | **refused** (the imaginary response and magnetizability) |

<a id="51-which-route-each-term-takes-and-why-it-matters"></a>

#### 5.1 Which route each term takes, and why it matters

The energy, reaction and force terms reach the network through closed-form
adjoints: one SCF per structure per step, regardless of how many parameter
slots are trained, plus — for the deployed force term — One CPHF solve and one
network dual sweep (§5.3); the `fixed_shift` force target instead builds the
`E_Rp` tables with `3N` CPHF solves.

Without a force term every SCF of the loop is ENERGY-ONLY: the `3N`
geometry-derivative families a gradient needs — for a drug-sized molecule
about three quarters of an energy-plus-gradient run — are not built, because
neither the energy nor the closed-form `∂E/∂Δp` reads them. The energy-only
SCF converges to the same point as the buffered one up to the re-convergence
of the latter's final pass (`the_energy_only_route_matches_the_buffered_one`:
energy within 1e-10 relative, every analytic column within 1e-7 of its scale).
The structures of a step are converged in parallel (`parallel_structures`),
with the gradient accumulated in sample order, so that knob changes no value.

The dipole, polarizability and magnetizability terms have **no analytic
factor** in this crate — there is no `∂μ/∂Δp`, and `∂α/∂Δp` would be a third
derivative `(F, F, Δp)` that does not exist. A run that switches any of them on
therefore puts every class on the exact central difference over `Δp` of the
whole scalar loss: `2 × (number of parameter slots)` SCF solves per structure
per step. That is not an approximation of the loss — it is a directed
difference of a converged quantity, and it is exact to its truncation — but it
is expensive, and the run says which route it took:

```text
gxtb-rs-train: analytic gradient columns ["increment", "hubbard", "h0_selfenergy"]
gxtb-rs-train: no class needs the full-SCF difference
```

<a id="52-magnetizability-is-refused-by-name"></a>

#### 5.2 Magnetizability is refused, by name

`magnetizability_weight > 0` reaches `crate::magnetic::magnetizability`, which
in this build is a typed refusal:

```text
not implemented: the static magnetizability chi (the imaginary CPSCF exists in
shape, but chi needs the London-phased H0 chain and the declared T^mag
extension, and design §8.2 gate (iii) makes the finite-imaginary-field complex-SCF
oracle a shipping condition for the exchange sign)  [the imaginary response and magnetizability]
```

The term is wired — the weight, the reference tag, the residual and the MAD all
exist — so that it starts working with no change here the day the imaginary response and magnetizability lands.
Until then it refuses rather than inventing a number. An OPEN-SHELL frame with
a `magnetizability_weight` is a separate typed refusal naming the same stage.

<a id="53-a-note-on-the-force-term"></a>

#### 5.3 A note on the force term

All **15 parameter classes** have analytic `∂E/∂p` and analytic
`∂²E/∂p∂R` implementations (`nn::force_adjoint::FORCE_ADJOINT_CLASSES`).
The latter includes `hubbard`, `fock_cscale`, `aes_dipole_scale`, and the
open-shell `spin_scale`; older statements of 11/15 or nine missing classes
were stale.

**The deployed force (`force_target = "deployed"`, the default).** Write the
learned parameters as `p(R, θ)` with raw network outputs `x` and the bounded
map `p = p₀ + B(x)` (additive) or `p₀ e^{B(x)}` (multiplicative). The model's
gradient at inference is `g = E_R + E_x x_R`, and the force term compares that
with the reference. For `r = ∂L/∂g`:

```text
dL/dθ = Σ_k μ_k ∂x_k/∂θ + ∇_θ[E_x · (x_R r)]
μ_k   = d/dτ E_{x_k} along R → R + τ r, x → x + τ v,   v = x_R r
      = B'(x_k) μ^seed_k + (E_{x_k} / B'(x_k)) B''(x_k) v_k
μ^seed_k = ∂²L/∂s_k∂τ|_{P,W} + Tr(P^(τ) F^(s_k)) − Tr(W^(τ) S^(s_k))   (2n+1)
```

— one directional derivative of the slopes, not the `slots × 3N` table
`E_xR`. Per structure and step that is one path Fock, one CPHF solve along
`τ`, one row of the frozen path Hessian (local second-order adjoints with the
density legs, `path_hessian::frozen_path_row`) and one forward-over-reverse
sweep of the network for `∇_θ[E_x·(x_R r)]`
(`NnModel::tangent_weight_gradient`). Measured per structure (unified
model, 4 threads, `probe_deployed_force_cost`): the deployed point (tight
SCF, every class's slopes, `g`) and the gradient route are ethanol 0.30 +
1.26 s, acac 0.81 + 2.86 s, 3BPA 6.39 + 9.99 s, caffeine 4.54 + 7.38 s,
against 25.7 s (ethanol) and 321.7 s (acac) for the fixed-shift `E_Rp`
tables alone (3BPA's did not finish inside the probe's hour). The phase-1 SCF is converged at the
Hessian route's tolerances (density/residual 1e-10, energy 1e-12), which the
`W = ½PFP` identity behind `W^(τ)` needs. Gates: the frozen row against
whole-functional Jets (≤ 2.8e-15) and its legs against a Richardson
difference over `(P, W)` (≤ 2.6e-10); the network term against the
positional derivative of the ordinary weight gradient, every parameter
(≤ 1.0e-9); and `dL/dθ` end to end against a Richardson difference of the
deployed force loss over the weights (`nn::force_training`). Scope: the wide
network widths, molecular, closed shell, no field, no solvation; a dipole,
polarizability or magnetizability term in the same run is refused (their
columns are differences over `x`, which do not move `x_R`), and so is
`--verify-gradient` (it checks the fixed-shift columns). The holdout and
`eval` score the deployed force.

**The fixed-shift component (`force_target = "fixed_shift"`).** The previous
surrogate compares `E_R` alone, through the `E_Rp` tables (`3N` CPHF solves);
it remains for what the deployed route does not serve (the narrow widths,
periodic cells). `nn_force_correction_max` measures how far the two targets
differ at inference.

Analytic coverage does not override convergence or parameter-point guards.
`gradient_routes` still selects a difference if
`shift_invisible_to_the_geometry_cphf` flags the current shift table, or if
an enabled response-property loss has no analytic parameter factor. The
parameter-point exclusion list is currently **empty**: the previous
`cn_covalent_radius` / `eeqbc_chi` visibility defect has been fixed and is
covered by `the_geometry_cphf_sees_every_shift`.

<a id="54-two-loss-formulas-on-purpose"></a>

#### 5.4 Two loss formulas, on purpose

The reported loss adds every reaction once. The scalar each structure's adjoint
differentiates adds that structure's own frame terms plus the whole of every
reaction it takes part in — because `∂/∂Δp_k` of a reaction only sees structure
`k`, and splitting the residual between participants would give each of them a
fraction of its own gradient.

---

<a id="6-the-configuration-file"></a>

### 6. The configuration file

`gxtb-rs-train init train.toml` writes this with the comments intact. Unknown
keys are an error: `learning_rae = 1e-2` silently ignored runs at the default
rate and looks like it worked.

| key | default | meaning |
|---|---|---|
| `parameters` | `"data/parameters"` | the shipped g-xTB parameter TSVs |
| `[data] dataset` | — | a `manifest.toml` (frame or reaction) or a bare extended-XYZ file, or a list of them trained as one set (§6.2) |
| `[train] batch_frames` | `0` | labeled structures (frames) per step; `0` = every frame every step (§6.2) |
| `[train] batch_reactions` | `0` | reactions per step, with their structures; `0` = every reaction (§6.2) |
| `[data] validation_fraction` | `0.0` | held-out fraction; see [§9](#objective-and-progress). `0.0` means no holdout, and the run says so |
| `[train] eval_every` | `1` | evaluate the holdout every N steps; 0 never. Each pass is one SCF per held-out structure |
| `[model] preset` | `"lite"` | `lite`, `medium`, `mace`, `unified`, `benchmark` (`faithful` alias; §1.1). `lite`'s accuracy figures do not transfer |
| `[model] layers/lmax/hidden_lmax/correlation/channels/radial_basis/cutoff_angstrom/radial_hidden/radial_depth/readout_hidden` | from the preset | individual overrides (§1.1) |
| `[model] avg_neighbors` | the training set's mean | MACE's neighbour-sum normalization, fixed when the model is created and carried by the checkpoint |
| `[model] seed` | `2026` | every stochastic choice; a run reproduces from its config exactly |
| `[model] covered_elements` | the training set's elements | which elements the checkpoint may speak for, and the model's species rows. An atom outside gets a zero shift and baseline g-xTB, its neighbours do not read it, and its cotangent is not propagated |
| `[train] parallel_structures` | `0` | structures converged at once (0 = one per worker thread). The values do not depend on it (the gradient is accumulated in sample order either way); peak memory does |
| `[train] steps` | `100` | optimizer steps; each walks the full dataset (no minibatching) |
| `[train] learning_rate` | `1e-3` | AdamW |
| `[train] weight_decay` | `1e-4` | AdamW, decoupled |
| `[train] clip_norm` | `0.5` | gradient-norm clip; 0 disables. 0.5 is the clip of the paper's reference implementation (CodeOcean capsule 1479726, `train_unified.yaml`; the paper's text states no clip) |
| `[train] lr_schedule` | `"plateau"` | `"plateau"`: reduce on plateau (NN-xTB Methods); `"constant"`: keep `learning_rate` |
| `[train] lr_monitor` | `"auto"` | `"auto"`: holdout loss when available; `"train_ema"`: complete training-batch loss decay each step (§9.0.2) |
| `[train] lr_ema_span/warmup/cooldown` | `30/30/30` | EMA lag, initial observation warmup and steps between reductions; require `lr_monitor = "train_ema"` |
| `[train] lr_patience` | `10` | evaluations of the monitored loss without improvement before the rate is reduced (the holdout loss at the steps `eval_every` evaluates it; the training loss when there is no holdout) |
| `[train] lr_factor` | `0.5` | multiplier applied at a reduction |
| `[train] lr_min` | `1e-9` | the rate never goes below this |
| `[train] lr_threshold` | `1e-4` | relative improvement that counts (`loss < best·(1 − threshold)`, PyTorch `threshold_mode = "rel"`) |
| `[train] stop_at_min_lr` | `true` | end the run when the rate is at `lr_min` and the loss still does not improve (the paper's stopping rule) |
| `[train] classes` | every implemented class | which parameter classes to train; validated against the registry |
| `[train] losses` | `["energy"]`, unless a `*_weight` is set | shorthand for turning terms on at weight 1 |
| `[train] *_weight` | see [§5](#5-the-objective) | per-term weights |
| `[train] normalization` | `"none"` | `"none"` or `"wtmad2"` |
| `[train] saturation_warn` | `0.9` | where the saturation diagnostic starts, in units of `u = c·x/s` |
| `[train] saturation_penalty` | `0.0` | coefficient of the smooth barrier; 0 is off |
| `[train.bounds]` | the registry's | per-class bound overrides |
| `[train] report_every` | `10` | step report interval; 0 is silent |
| `[scf] energy_tolerance` | `1e-10` (template) | see below |
| `[scf] density_tolerance`, `max_cycles` | | |
| `[output] checkpoint` | — | the `.gxnn` file to write |
| `[output] weights` | none | an optional JSON export written alongside |

<a id="61-the-scf-tolerance-the-adjoints-need"></a>

#### 6.1 The SCF tolerance the adjoints need

The analytic NN parameter adjoints and the analytic force-loss adjoint chains are evaluated **at** the converged density, so
the density residual propagates linearly into `∂E/∂Δp`. At `1e-8` on a molecule
whose loss residuals are `1e-6` the adjoint is still dominated by signal; much
looser than that and the gradient is reading the SCF's leftovers. A looser
configuration is allowed — it is sometimes what a first exploratory run wants —
but the run says so:

```text
note: [scf] energy_tolerance = 1.0e-6 is looser than 1e-8. The analytic NN parameter adjoints and the analytic force-loss adjoint are evaluated AT the converged density... Pass
--verify-gradient to measure the analytic column against the exact difference
of the loss before spending the run
```

`gxtb-rs-train train --config train.toml --verify-gradient` does exactly that,
on the first structure, arbitrated by step halving:

```text
gradient verification on 'ASSOC2/h2o_dimer': the ANALYTIC dL/dx against the exact central
difference of the same scalar loss over dp, arbitrated by step halving
  class                          column scale     |a-D_h|   |a-D_h/2|       ratio  arbitrated   relative
  increment                       2.551929e-7   3.402e-11   8.505e-12       4.0000   1.418e-14   5.556e-8
  ...
```

A `ratio` near 4 says the difference is in its `O(h²)` regime and the
`arbitrated` column is the accurate comparison. A ratio far from 4 says the step
is too wide, or the SCF too loose, for the difference to be a reference at all
— and then the disagreement is the reference's, not the analytic route's.

This is design §11 (the NN property table)'s rule: training defaults to the analytic adjoints, and
the finite-difference verification is opt-in.

<a id="7-saturation"></a>

### 7. Saturation

`B(x) = s·tanh(c·x/s)` is `C^∞` on purpose. A `clamp` would put a kink exactly
where a saturated head sits, and the force at that geometry would be wrong on
one side of it — silently, because the energy would still look fine. **Nothing
in this tool clamps anything, and the map is never unbounded.**

What it does instead is measure. Writing `u = c·x/s` for the `tanh` argument
(`nn::bound::saturation_argument`), and `|u| > warn` for the predicate
(`nn::bound::is_saturated`):

* `|B|/s = tanh(|u|)` is the fraction of the bound the slot has spent;
* `sech²(u) = B'(x)/c` is what is left of its gradient.

At `u = 0.9` (the default `saturation_warn`) a slot has spent 72% of its bound
and has 49% of its gradient. **Every step line** carries the fraction of slots
past the threshold and the worst value, next to the losses
([§9](#objective-and-progress)), and the end of a run prints
the per-class table:

```text
gxtb-rs-train: saturation at the end of the run
  class                          slots   past |u|>warn   fraction   worst |u|   |B|/s
  h0_selfenergy                    12               1        8.3%      1.4300   0.892
  ...
  WARNING: the run ENDED SATURATED -- 4.9% of slots are past |u| > 0.90 and the
  worst is 1.430 (h0_selfenergy). Those heads have spent 89.2% of their bound
  and their gradient is down to sech^2 = 0.205 of its value at the origin, so
  they have largely stopped learning.
```

Three things you can do about it.

**1. The smooth barrier.** `[train] saturation_penalty = <λ>` adds

```text
λ · Σ_slots [ softplus(k(u−w))² + softplus(k(−u−w))² ] / k²,   k = 10
```

Two one-sided arms rather than one `softplus(|u| − w)`, because `|u|` has a
kink at the origin whose derivative jump is `4·softplus(−w)·logistic(−w)` —
about 0.33 at `w = 0.9`, which is not small and would sit exactly where most
slots are early in training. The two-arm form is `C^∞` everywhere and has
derivative exactly zero at `u = 0`. The sharpness `k = 10` is what makes it a
barrier rather than a broad pull: at `u = 0` it contributes `3e-10`, at
`u = 1.2w` it contributes `0.038`.

The barrier is dimensionless while the loss carries the objective's units, so
`λ` has to be scaled to the loss you are minimizing. Start at a value that
makes the printed `penalty` a few percent of the printed `loss`.

**2. Widen the class.** `[train.bounds] hubbard = 0.30` raises that class's
`s`. The map stays `C^∞` at any width; what changes is how far the network may
move the parameter, and **the shipped bound encodes a physical guard**.
`hubbard = 0.15` is "±16% in log space; positivity is structural"; at `1.5` the
hardness may move by a factor of four and the SCC energy's convexity is no
longer something the bound protects. The run echoes the old value, the new
value and the shipped rationale at start-up.

**3. Accept it.** A head that has spent its bound and stopped moving is
sometimes the correct answer: the class cannot help any further within the
window you gave it.

<a id="71-there-was-never-a-clamp"></a>

#### 7.1 There was never a clamp

For the avoidance of doubt: `nn::bound` has always been `B(x) = s·tanh(c·x/s)`
with `B'(x) = c·sech²(c·x/s)`. There is no `clamp` and no straight-through
estimator anywhere in this crate, and there never was — the module header has
carried the reason since it was written. Nothing above migrates anything; what
is new is the measurement, its per-step reporting, the optional barrier and the
per-class bound overrides.

`B''(x) = −2c²/s · tanh(u)·sech²(u)` exists
(`nn::bound::bounded_shift_second_derivative`, gated against a central
difference of `B'`) but **no production path calls it**. The force adjoint does
not need it: `∂²E/∂x∂R = (∂²E/∂p∂R)·B'(x)`, because `B` is a function of `x`
alone and does not know where the nuclei are. What would need it is a second
derivative with respect to the shift variables themselves — a second-order
optimizer over the raw outputs, or `∂²E/∂Δp²` (design §11 (the remaining force-adjoint classes)). Neither is
implemented here.

---

<a id="8-weights-out-and-in"></a>

### 8. Weights out and in

```sh
gxtb-rs-train export --model model.gxnn   --out weights.json
gxtb-rs-train import --weights weights.json --out model.gxnn
```

`export` writes the architecture, the element coverage, the class table with
each class's bound, the named tensors with their shapes, and the training
metadata. `import` is its exact inverse: `export → import → export` is
**byte-identical** and the imported model reproduces the original energies
exactly (not approximately — Rust's `f64` display is the shortest decimal that
round-trips, so decimal text is a lossless container).

The class table is checked on import, not trusted. Loading weights trained
against a different bound would rescale every shift of that class into a
smooth, plausible and wrong potential energy surface; the import refuses by
name instead.

<a id="81-the-checkpoint-format"></a>

#### 8.1 The checkpoint format

`.gxnn` is fixed-width little-endian: an 8-byte magic (`GXNNv005` for independent final heads and a global-head flag; `GXNNv007` the same with a density head, whose weights end the list; `GXNNv006` and `GXNNv008` are those two with `f32` weights), the
MACE architecture (§1.1, `avg_neighbors` included), the species list, the
covered elements, the raw `f64` bit patterns of every weight, and a small
sorted `key → value` metadata map (steps, final loss, normalization, dataset,
objective, crate version, and the AdamW state). `GXNNv001` / `GXNNv002` files
hold the pre-v0.4.2 two-body network, whose weights have no meaning in the MACE
layout; they remain refused by name (this pre-existing compatibility gap is
not solved here). **v003 MACE checkpoints remain supported**: they use the
original layer-summed readout, and are saved again as v003. The current
independent-head JSON schema is 4. Schemas 2 and 3 remain readable, and schema
2 retains the v003 architecture on export. GXNNv004 uses independent heads
and has no global heads.

The current edge cutoff changes the numerical predictions of some previously
trained models. On the legacy v003 water fixture, 59 of 90 parameter-shift
values and position-derivative components differ from v0.4.10. The maximum
absolute difference among the stored components is 2.81 × 10⁻⁵. The file
format and stored weights are unchanged.

`GXNNv006` is the compact form that `gxtb-rs-train compact` writes: the layout
of v005 with the weights as `f32` bit patterns and without the optimizer
state, half the size or less. Rounding happens once, and saving a compact
model compactly again leaves it unchanged. Inference still runs in double
precision. Training resumes from the full checkpoint, not from a compact one.

Size of a compact file by network and by the number of elements it has a row
for (`a_small_model_stays_small_over_every_element`). An element costs
`k + Σ_layers (basis·k + degrees·k²)` weights for `k` channels, and that is the
only part that grows with the elements:

| network | 2 elements | 10 | 40 | all 103 |
|---|---:|---:|---:|---:|
| 16 channels, 1 layer | 0.09 MB | 0.10 MB | 0.15 MB | 0.25 MB |
| 16 channels, 2 layers | 0.12 MB | 0.15 MB | 0.27 MB | 0.51 MB |
| `lite` (32) | 0.26 MB | 0.35 MB | 0.70 MB | 1.44 MB |
| `medium` (64) | 0.85 MB | 1.20 MB | 2.52 MB | 5.27 MB |
| `mace` (128) | 2.24 MB | 3.47 MB | 8.06 MB | 17.7 MB |

The checkpoint of 0.4.4 to 0.4.6 weighed about 250 MB.

<a id="82-resuming"></a>

#### 8.2 Resuming

```sh
gxtb-rs-train train --config train.toml --resume model.gxnn
```

restores weights, AdamW first and second moments, and the optimizer step when
those fields are present; a checkpoint without them starts a fresh optimizer. State is saved after each completed step. The architecture
comes from the checkpoint. A changed training contract (data, objective, SCF
settings, seed or bounds) is refused for an optimizer-state resume; `steps`
selects the additional steps to run. To change only the minibatch sizes,
set the new sizes in the config and authenticate the original contract with
both original sizes:

```sh
gxtb-rs-train train --config train.toml --resume model.gxnn \
  --resume-batch-frames 8 --resume-batch-reactions 16
```

The old contract must match after substituting these two sizes; changes to
data, learning rate, loss weights, seed, SCF settings or bounds still fail.
Weights, optimizer moments, schedule state and the independent frame/reaction
sampler positions continue. Checkpoints now store these positions explicitly;
older ones infer them from completed steps times the original batch sizes.
For a fixed total step budget, set `steps` to total minus completed steps.

<a id="83-inspecting-a-model"></a>

#### 8.3 Inspecting a model

```sh
gxtb-rs-train shifts --model model.gxnn data/water.xyz
```

prints, per atom and class, the raw `x`, the bounded `B(x)`, the bound `s`, the
`tanh` argument `u` and the spent fraction `|B|/s`, then the saturation table.

---

<a id="90-equal-force-and-energy-task-weights"></a>

#### 9.0 Equal force and energy task weights

`force_weight = reaction_weight = 1` alone does not equalize tasks under the
historical structure mean: units, reference counts and subset weights differ.
For force frames plus reaction/interaction-energy references, opt in with:

```toml
[train]
energy_weight = 0.0
force_weight = 1.0
reaction_weight = 1.0
loss_averaging = "force_energy_mean"
force_loss_scale = 0.007474234674425688
reaction_loss_scale = 0.005333829483574005
```

The resulting dimensionless objective is

```text
L = 0.5 mean_force_frames[mean_3N((F - F_ref)^2) / force_loss_scale^2]
  + 0.5 mean_energy_references[w_subset (DeltaE - DeltaE_ref)^2 / reaction_loss_scale^2]
```

The displayed scales were calibrated once from uncorrected g-xTB residuals
on a fixed training-only sample of 256 force frames and 512 energy references
(seed 2026). All 1,776 structure views and all references converged. The
existing reference-only WTMAD-2 subset basis is retained; no validation/test
predictions or errors enter calibration. These values belong to this corpus,
not to the library defaults. The calibration sample has baseline contributions
0.5/0.5 by construction. Other batches and later models can have different
numerical shares as their errors change. The coefficients remain fixed;
equal weighting does not impose equal gradient norms.

The same constants multiply the scalar and every cotangent, including the
deployed-force response and tangent paths. Independent finite differences
check both terms. Minibatch population factors still estimate the full task
means, so 16 force frames versus 32 energy references do not set the task ratio.
Holdout uses its own task counts and the same fixed training scales. A
`force_energy_mean` evaluation uses the same tight deployed-force SCF and
slopes-ready energy SCF routes as training, without evaluating adjoints.
This avoids comparing solver/reconvergence differences as objective changes;
the historical structure-mean evaluation routes remain unchanged. A
convergence drop is reported; a training batch retains its planned population
denominator, whereas evaluation averages the remaining references.

Changing this objective invalidates old Adam moments and loss-based best/
schedule metrics. Use `train --config ... --resume ... --reset-optimizer` to
keep weights and recorded shuffled-stream positions while resetting Adam and
the LR schedule. Preserve the original full checkpoint first. Resume without
that explicit flag still verifies the original contract. Steps in the new
phase count additional updates; reduce its configured limit by the completed
parent updates when enforcing a cumulative cap. Physical energies, forces,
reference labels, MADs and WTMAD-2 are unchanged; old and new scalar loss values
are not directly comparable.

<a id="901-epsilon-free-adamw-with-stable-moment-ratios"></a>

#### 9.0.1 Epsilon-free AdamW with stable moment ratios

`adam_denominator = "epsilon"` retains the historical AdamW implementation
and epsilon 1e-8. The opt-in `"log_rms"` mode implements the epsilon-free
update without directly squaring tiny gradients or dividing by a tiny RMS.
It keeps the Adam betas, bias correction and decoupled weight decay.
For each parameter, it stores

```text
q_t = m_t / sqrt(v_t)
ell_t = log(sqrt(z_t)),  z_t = v_t / beta2^t
z_t = z_(t-1) + (1-beta2) g_t^2 / beta2^t
adaptive_t = q_t sqrt(1-beta2^t) / (1-beta1^t)
```

The two square roots in the accumulator update are evaluated relative to
their larger logarithmic magnitude, using `hypot`. The ratio update uses
these bounded normalized values and `mul_add`; the bias correction uses
`expm1`. An all-zero history is represented as `q = 0, ell = -infinity` and
has zero adaptive motion, while weight decay still applies. A zero gradient
with nonzero history preserves the accumulator exactly and decays the ratio
by `beta1/sqrt(beta2)`. This avoids rounding drift from repeatedly adding a
small decay to a large negative logarithm.

For positive second moment, this is algebraically the epsilon-free AdamW
formula. It differs from the finite-epsilon update, particularly at very small
gradients. Metadata records `adam.denominator = log_rms` and
`adam.second_encoding = log_undecayed_rms_v1`; incompatible encodings are
refused unless the optimizer is explicitly reset. Existing epsilon-mode
checkpoints and their next updates retain their established representation.

An independent 160-digit decimal gradient-history reference checks the
actual Rust update body at ordinary, 1e-300, smallest-subnormal and near-MAX
gradients, including sign cancellation, mixed magnitudes and 1,000 zero
updates. The maximum observed parameter difference is 4.996e-16 (2.25 times
machine epsilon). Library tests also check scale invariance, zero-history
decay, moment encoding and bit-identical checkpoint resumption.
The independent history comparison passed on both Windows and Linux with
the same maximum observed error.

Stable arithmetic does not filter SCF error or stochastic gradient noise.
Changing training structures can change the loss even at fixed weights.
Assess fixed-weight/fixed-structure reevaluations and SCF tolerance dependence
separately from batch variation. The progress log reports the adaptive step
norm, excluding weight decay, as well as the gradient norm and clip multiplier.
These diagnostics reveal amplification of small gradients; they do not assert
improved model accuracy.

<a id="902-learning-rate-decisions-from-training-loss-decay"></a>

#### 9.0.2 Learning-rate decisions from training-loss decay

`lr_monitor = "train_ema"` monitors the loss of each complete training batch,
independently of `eval_every`. It performs no extra SCF calculations. The EMA
uses `alpha = 2 / (lr_ema_span + 1)` and compares its value with the value one
span of observations earlier. A relative decrease greater than `lr_threshold`
resets the non-improvement count; more than `lr_patience` consecutive
non-improvements reduces the next update's learning rate by `lr_factor`.
`lr_min` and `stop_at_min_lr` retain their usual meaning.

```toml
lr_schedule = "plateau"
lr_monitor = "train_ema"
lr_ema_span = 30
lr_ema_warmup = 30
lr_ema_cooldown = 30
lr_patience = 30
lr_threshold = 0.005
lr_factor = 0.5
lr_min = 1e-9
stop_at_min_lr = false
```

With these settings, comparisons start after 60 complete-batch observations;
a flat loss first reduces the rate at observation 90. A reduction starts a
30-observation cooldown. Batches with refused SCF structures do not enter the
EMA or advance its observation count. The log shows the EMA, observation
count, bad-step count, cooldown and effective next rate. An isolated batch's
oscillation is not itself a reduction criterion. This monitor detects
sustained loss-decay stalling; it does not measure floating-point rounding
error or prove improved held-out accuracy.

EMA value, lag history and counters are saved with the optimizer and restored
exactly. `lr_monitor = "auto"` remains the default and retains legacy contract
identities. To change only monitoring on an existing run, preserve its
original configuration and use
`--resume-schedule-config original.toml` together with `--resume`. This
authenticates the old numerical contract, retains weights, Adam moments,
update count, sampler positions and current learning rate, and resets only
the schedule's monitoring history. Dataset, objective, optimizer and batch
changes cannot be combined with this migration. This option does not start
or resume the stopped production runs automatically.

To change only the configured learning rate, put the desired `learning_rate`
in a new config and use `--resume-learning-rate-config original.toml` together
with `--resume`. The original checkpoint contract is reconstructed and
authenticated before Adam restoration. The moments, their denominator encoding,
bias-correction step and sampler positions stay exact; the configured and
effective rates become the requested value, and monitoring starts fresh.
Objective, batch, optimizer and monitoring-policy changes are refused in this
mode. Record both config files and the parent checkpoint. On resume, `steps`
counts additional updates, so subtract the completed count from any cumulative
run cap. No stopped run is automatically restarted by this option.

<a id="10-a-worked-example-end-to-end"></a>

### 10. A worked example, end to end

Everything below was run on the shipped example dataset with the current
binary (run a recorded run; the outputs are copied, with long lines
shortened where marked `...`).

```sh
cargo build --release -j 1 --bin gxtb-rs-train
./target/release/gxtb-rs-train dataset check --dataset data/nn-example/manifest.toml
```

```text
dataset 'nn-example' (Reaction): 8 structures
  elements (5): H C N O F
  charges: 0 x8
  multiplicities: 1 x8
  per-structure references: none (reaction dataset)
  reactions, per subset:
  subset                         N_i   |dE|_avg,i (kcal/mol)      MAD_i (kcal/mol)   w_i
  ASSOC2                           2               4.800000                   -    2.5000
  ISOM2                            2              19.200000                   -    0.6250
  TOTAL: 4 reactions in 2 subsets, |dE|_avg,total = 12.000000 kcal/mol (COMPUTED from this dataset, not the GMTKN55 literature value)
dataset check: OK
```

`train.toml` is the file `gxtb-rs-train init train.toml` writes, with only the
checkpoint path changed. Its active keys (the comments are omitted here):

```toml
parameters = "data/parameters"
[data]
dataset = "data/nn-example/manifest.toml"
validation_fraction = 0.34
[model]
preset = "lite"
global_heads = true
seed = 2026
[train]
steps = 20
learning_rate = 1e-2
weight_decay = 1e-4
clip_norm = 0.5
lr_schedule = "plateau"
lr_patience = 10
lr_factor = 0.5
lr_min = 1e-9
lr_threshold = 1e-4
stop_at_min_lr = true
report_every = 5
eval_every = 1
parallel_structures = 0
energy_weight = 0.0
force_weight = 0.0
dipole_weight = 0.0
polarizability_weight = 0.0
magnetizability_weight = 0.0
reaction_weight = 1.0
normalization = "wtmad2"
saturation_warn = 0.9
saturation_penalty = 0.0
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_cycles = 200
[output]
checkpoint = "model.gxnn"
```

No `classes` key, so every class the model predicts trains — all seventeen,
the two global ones included, each with an analytic gradient column.

```sh
./target/release/gxtb-rs-train train --config train.toml --verify-gradient
```

```text
gxtb-rs-train: 3 reactions training / 1 holdout over 8 shared structures, from data/nn-example/manifest.toml
gxtb-rs-train: holdout evaluated every 1 step(s); ...
gxtb-rs-train: avg_neighbors = 2.9655 (mean over the training structures)
gxtb-rs-train: training classes ["h0_selfenergy", "h0_selfenergy_cn", "hubbard", "shell_hubbard", "hubbard_derivs", "repulsion_alpha", "repulsion_zeff", "increment", "fock_cscale", "aes_dipole_scale", "spin_scale", "h0_kshell", "tb3_kshell", "qvszp_exponent_scale", "cn_covalent_radius", "eeqbc_chi", "acp_projector_exponent"]
gxtb-rs-train: analytic gradient columns [the same seventeen]
gxtb-rs-train: no class needs the full-SCF difference
gxtb-rs-train: objective reaction=1 | normalization wtmad2
gxtb-rs-train: learning rate 1.000e-2, reduced on plateau of the HOLDOUT loss (factor 0.5, patience 10 evaluations, relative threshold 1.0e-4, minimum 1.0e-9, stop at the minimum); gradient clip 0.5
gradient verification on 'ASSOC2/h2o_dimer': the ANALYTIC dL/dx against the exact central difference of the same scalar loss over dp, arbitrated by step halving
  class                          column scale     |a-D_h|   |a-D_h/2|       ratio  arbitrated   relative
  h0_selfenergy                   2.059359e-6   5.441e-10   1.361e-10      3.9992   3.800e-14   1.845e-8
  h0_selfenergy_cn                5.817858e-7   8.352e-11   2.088e-11      3.9995   3.712e-15   6.381e-9
  hubbard                         3.497233e-7    2.037e-9   5.094e-10      3.9988   1.992e-13   5.695e-7
  ...
  spin_scale                       0.000000e0     0.000e0     0.000e0         NaN     0.000e0    0.000e0
  h0_kshell                       2.972339e-7    2.324e-9   5.812e-10      3.9988   2.305e-13   7.756e-7
  tb3_kshell                      1.990445e-9   2.416e-13   6.040e-14      3.9999   2.034e-17   1.022e-8
  ...
  acp_projector_exponent          4.684604e-8   8.994e-11   2.249e-11      3.9987   9.385e-15   2.003e-7
  worst relative disagreement against the arbitrated reference: 7.756e-7 (h0_kshell).

gxtb-rs-train step     0: train loss 1.336267e-5 reaction 5.879e-3 Eh || holdout loss 8.686483e-7 | reaction MAD 1.6672e-3 Eh | WTMAD-2 1.0462 kcal/mol || sat 0.0% past |u|>0.90, worst 0.000 ((none))
gxtb-rs-train step     5: train loss 1.323767e-5 reaction 5.845e-3 Eh || holdout loss 8.586802e-7 | reaction MAD 1.6576e-3 Eh | WTMAD-2 1.0402 kcal/mol || sat 0.0% past |u|>0.90, worst 0.002 (h0_selfenergy_cn)
gxtb-rs-train step    10: train loss 1.271479e-5 reaction 5.714e-3 Eh || holdout loss 8.245265e-7 | reaction MAD 1.6243e-3 Eh | WTMAD-2 1.0193 kcal/mol || sat 0.0% past |u|>0.90, worst 0.009 (h0_selfenergy_cn)
gxtb-rs-train step    15: train loss 1.052743e-5 reaction 5.145e-3 Eh || holdout loss 7.195697e-7 | reaction MAD 1.5174e-3 Eh | WTMAD-2 0.9522 kcal/mol || sat 0.0% past |u|>0.90, worst 0.047 (h0_selfenergy_cn)
gxtb-rs-train step    19: train loss 5.292383e-6 reaction 3.971e-3 Eh || holdout loss 6.087566e-7 | reaction MAD 1.3957e-3 Eh | WTMAD-2 0.8758 kcal/mol || sat 0.0% past |u|>0.90, worst 0.163 (h0_selfenergy_cn)
gxtb-rs-train: loss 1.336267e-5 -> 5.292383e-6 (weighted) over 20 steps, a factor of 2.525
...
  no class is past |u| > 0.90; the bounded map is still in its linear regime
gxtb-rs-train: holdout loss 6.087566e-7 | reaction MAD 1.3957e-3 Eh | WTMAD-2 0.8758 kcal/mol | best 6.087566e-7 at step 19
gxtb-rs-train: checkpoint written to model.gxnn (73971 parameters, 5 covered elements)
```

```sh
./target/release/gxtb-rs-train eval --model model.gxnn \
                                    --dataset data/nn-example/manifest.toml
```

```text
  WTMAD-2, model:
  subset                         N_i   |dE|_avg,i (kcal/mol)      MAD_i (kcal/mol)   w_i
  ASSOC2                           2               4.800000            0.507144    2.5000
  ISOM2                            2              19.200000            2.845209    0.6250
  WTMAD-2 = 1.523058 kcal/mol (2.427147968e-3 Hartree)
  WTMAD-2, baseline:
  subset                         N_i   |dE|_avg,i (kcal/mol)      MAD_i (kcal/mol)   w_i
  ASSOC2                           2               4.800000            0.763649    2.5000
  ISOM2                            2              19.200000            5.293912    0.6250
  WTMAD-2 = 2.608908 kcal/mol (4.157560114e-3 Hartree)
```

Twenty steps on three of four reactions moved WTMAD-2 over the whole dataset
from 2.61 to 1.52 kcal/mol (the same run before the global heads, the 0.5
clip and the schedule — a recorded run — reached 1.85).

Read the run, not just the last number. The training loss fell 5 % in the
first ten steps and 58 % in the last ten — the heads' last layers start at
zero, so the layers below them receive a gradient only once those have moved
— and the holdout loss fell with it, by 30 % to its best at step 19. The
plateau schedule never reduced the rate (the checkpoint's
`adam.current_learning_rate` is still 1e-2): no stretch of more than 10
evaluations went without a relative improvement of 1e-4. Four reactions are far too little data to say more
than that. `spin_scale` has an exactly zero column because every structure
here is a closed-shell singlet, so the spin polarization it scales is absent,
not because anything is broken. The saturation column shows the bounded map
still in its linear regime (worst `|u| = 0.163`).

The global heads' outputs on water (`gxtb-rs-train shifts --model model.gxnn
data/water.xyz`, the global rows; `atom = all` because a global class is one
value per structure):

```text
  class                     atom  shell           raw x           B(x)    bound s         u    |B|/s
  h0_kshell                  all      0      7.435979e0    7.435842e-4     0.1000    0.0074   0.0074
  h0_kshell                  all      1      8.789179e0    8.788952e-4     0.1000    0.0088   0.0088
  h0_kshell                  all      2      0.000000e0     0.000000e0     0.1000    0.0000   0.0000
  h0_kshell                  all      3      0.000000e0     0.000000e0     0.1000    0.0000   0.0000
  tb3_kshell                 all      0     4.851614e-2    4.851614e-6     0.1000    0.0000   0.0000
  tb3_kshell                 all      1    -4.163370e-1   -4.163370e-5     0.1000   -0.0004   0.0004
  ...
```

Slots 2 and 3 are exactly zero: no shell with `shell0 = 2` or `3` occurs in
the training structures, so those heads never received a gradient and their
zero last layer never moved.

This is a demonstration that the machinery works end to end, and nothing more:
four reactions cannot validate anything, and the reference values are
illustrative.

```sh
./target/release/gxtb-rs --nn model.gxnn data/water.xyz
./target/release/gxtb-rs --nn model.gxnn data/water.xyz --hessian
```

```text
nn: global heads active (h0_kshell, tb3_kshell from Q, M and the pooled features; not size-consistent by construction)
nn: analytic NN-xTB Hessian (full 3N x 3N, network chain included): 47 parameter slots on the path, 6 frozen pair evaluations, 0.3 s, antisymmetry before symmetrization 3.68e-14 Eh/bohr^2
```

---

<a id="11-limitations-by-name"></a>

### 11. Limitations, by name

| what | why | stage |
|---|---|---|
| `magnetizability_weight` refuses | `crate::magnetic::magnetizability` is a typed refusal: χ needs the London-phased `H0` chain, the declared `T^mag` extension and the finite-imaginary-field oracle | the imaginary response and magnetizability (design §8.2) |
| dipole / polarizability terms use a directed difference | no `∂μ/∂Δp` or `∂α/∂Δp` exists | — |
| the deployed force loss of `train` serves the wide networks (≥ 32 channels), molecular and closed-shell | the narrow widths and an open shell train the fixed-shift force there (§5.3); `fit` trains the deployed force at every width and for open shells | — |
| `fit` and the deployed force loss are molecular | the slopes of the four basis and operator classes have no periodic closed form; a trained model runs under a cell (§11.3) | Periodic NN-xTB (design §11) |
| correlation order ≤ 3, `lmax` ≤ 3, positive depth | the compiled family of the product basis and the harmonics (MACE's defaults are inside it) | — |
| the second derivatives need whole occupations | §11.4: a smeared reference has no second derivative along the network's path; its energy, forces and stress work | — |
| the global heads are not size-consistent | the pooled input of two distant fragments is the sum of theirs (§1.2); the per-atom classes stay separable | by construction, as in the paper |
| the global heads are inactive under a cell | a unit-cell sum is not supercell-invariant, so under a cell `h0_kshell` and `tb3_kshell` stay at baseline | — |

<a id="111-the-complete-hessian-chain-paper-eq-25"></a>

#### 11.1 The complete Hessian chain (paper Eq. 25)

The reference paper explicitly gives the Hessian in Methods, Eq. (25).
With `E(R,p)` the SCF-relaxed energy, `p=p(R)`, `J=dp/dR` and
`H_p[a]=d²p_a/dR²`, its full Cartesian matrix is

```text
H = E_RR + E_Rp J + Jᵀ E_pR + Jᵀ E_pp J + Σ_a E_p[a] H_p[a].
```

The mixed terms are transposes of each other, not twice an arbitrary
unsymmetrized matrix. All physical partial derivatives must refer to the
same converged SCF state and include its electronic response. A fixed-density
`E_pp` cannot replace the relaxed block.

`NnModel::nuclear_derivatives` returns every raw output's full `3N × 3N`
tensor and Jacobian (coordinates in bohr), using second-order Taylor arithmetic,
including all MACE contractions and the independent heads. `.bounded()` applies
`B' x_RR + B'' x_R x_Rᵀ`. Its multiplicative-class outputs are **log shifts**;
for the physical parameter `p=p0 exp(B)`, the additional conversion is
`p_R=p B_R`, `p_RR=p (B_RR+B_R B_Rᵀ)`. These output tensors alone are not
the SCF energy Hessian. The existing numerical NN energy-Hessian route is not
relabelled analytic by this change.

<a id="112-the-analytic-nn-xtb-hessian-molecular"></a>

#### 11.2 The analytic NN-xTB Hessian (molecular)

`nn::consistent_analytic_hessian` — and `gxtb-rs --nn model.gxnn mol.xyz
--hessian` — assembles the whole `3N × 3N` matrix of §11.1 without a single
coordinate difference. It does not form `E_pp` as a separate block. Along the
network's path direction `c_a` (nucleus `a` moves and every parameter shift
follows, `Δp(R + t e_a) = Δp + t Δp_R + ½ t² Δp_RR`), the NN-xTB energy is an
ordinary function of `t`, and the non-stationary 2n+1 form over the frozen
Lagrangian gives

```text
H_ab = ∂²L/∂c_a∂c_b |_{P,W} + Tr(P^(c_a) F^(c_b)) − Tr(W^(c_a) S^(c_b))
```

which contains every term of Eq. (25) at once — `E_Rp J`, `Jᵀ E_pp J` and
`Σ E_p H_p` included — with one density response per coordinate:

* **frozen part** — the frozen functional on an atom-PAIR Route-A seed
  (`Jet<6, 2, 28>`), whose six Cartesian variables also carry every parameter
  slot's second-order Taylor increment (the network's exact nuclear Jacobian
  and Hessian through the bounded map; `exp(Δlog p) − 1` for the
  multiplicative classes). The second-order increment is where
  `E_p · p_RR` enters;
* **response part** — the first-order frozen Fock and metric along each path
  from the frozen kernel Jet (every seeded parameter channel in one
  evaluation), `3N` CPHF solves on those right-hand sides, and
  `W^(c) = ½[P^(c) F P + P (F^(c) + K[P^(c)]) P + P F P^(c)]`, which rests
  on `W = ½ P F P` — certified at the converged point, so this route
  converges the SCF to at least 1e-10 / 1e-10 / 1e-12 (density, residual,
  energy): at the single-point defaults caffeine violated it by 2.8e-6;
* `increment` (a per-atom energy offset) in closed form, `Σ_A Δp_RR,A`.

Every class takes part, the two global ones included (their Jacobian is dense
because their input is the pooled sum).

Gates (`src/nn/hessian.rs`, water, bars set before the runs):

| gate | bar | measured |
|---|---:|---:|
| path Fock `F^(c)` against the frozen functional's own derivative | 1e-9 | 5.0e-15 |
| untrained network against the production g-xTB analytic Hessian | 1e-7 | 4.6e-10 |
| trained-like network (largest `|u| = 0.5`) against the Romberg difference of the consistent gradient | 1e-6 | 1.1e-10 |
| saturated network (largest `|u| = 3`) against the same | 1e-6 | 8.6e-8 |

The network's share is resolvable in both comparisons (3.0e-2 and 0.69 of the
Hessian scale against the fixed-shift difference). The saturated gate first
ran against a one-level Richardson pair `(2e-3, 1e-3)` and measured 1.8e-5;
the probe `probe_saturated_step_convergence` showed that residual falling
×17–20 per halving of the pair, identically with and without the global heads,
i.e. the reference's own `O(h⁴)` truncation in the saturated regime, so both
difference gates use the two-level Romberg value of `(2e-3, 1e-3, 5e-4)`.
The bar did not move.

Cost of `--hessian`, measured with the release CLI on 2 threads of a shared
4-core machine (whole command, seconds):

| molecule | atoms | g-xTB | 16 channels, no density head | 16 channels, density head |
|---|---:|---:|---:|---:|
| water | 3 | 0.2 | 0.6 | 0.4 |
| ethanol | 9 | 3.9 | 2.5 | 3.7 |
| C8H14N2 | 24 | 96 | 50 | 81 |

The Hessian of NN-xTB costs about as much as that of g-xTB. The frozen part is
one local term per pair of shells or atoms and per triple of atoms, with the
network's derivatives contracted into it; the response is one set of coupled
equations per coordinate. A model with a density head adds the local terms of
the head and its kernel in those equations (§11.4). An open shell and a cell
differentiate the frozen functional along one direction at a time and cost more.

<a id="1121-ir-and-raman-spectra"></a>

##### IR and Raman spectra

`--nn model.gxnn --ir` and `--raman` (Python `vibrational_spectra(...,
nn_model=)`, ASE `get_vibrational_spectra`) take the modes from the Hessian
above and the property derivatives in closed form. The dipole's derivative is
`Tr(P^F F^(c)) − Tr(W^F S^(c))` plus the frozen part, with `F^(c)` along the
network's path; the polarizability's is the third derivative of the energy
along two fields and that path. A moving shift changes the atomic dipoles of
the frozen density as well, and that change is part of both. Molecules, closed
and open shell, models with and without a density head, in the gas phase, in
ALPB, in self-consistent CPCM-X and in a uniform field. With post-SCF CPCM-X
the Hessian is available and its intensities are refused: that energy is not
stationary in the density, and its restoring part is a derivative in the
strength of the restoring free energy, which these tensors do not have. A cell has its
intensities through `--crystal-ir`; its Raman tensor is refused.
`tests/nn_property_derivatives.rs` compares both derivatives with differences
of the property at displaced structures, and `tests/nn_environment.rs` does so
in each environment, together with the Hessians.

---

<a id="114-derivatives-along-the-path"></a>

#### 11.4 Derivatives along the network's path

`NnParameterShifts::following(model, molecule)` ties the shifts to the
structure. With them in the SCF options the energy is `E(R, x(R))`: the Taylor
seeds of the frozen functional, the first-order Fock matrices and the overlap
derivatives carry the network's own derivatives (exact up to fourth order), and
a calculation at another structure or in a strained cell predicts the shifts
again, also when a driver relaxed or strained the structure after the options
were made (`tests/nn_moved_structure.rs`; a frozen functional handed the shifts
of another structure stops with an error). The energy of a density head, `E_den(q, m; R)`, takes part in the same
way: in the SCF, in the response kernel, and through its own dependence on the
structure. The command line, Python and ASE always use shifts that follow.

| quantity | CLI | Python (`nn_model=`) | compared with |
|---|---|---|---|
| forces, stress of closed and open shells, also in cells | `--nn M`, `--stress`, `--opt`, `--cell-opt` | `single_point`, `periodic_single_point`, `optimize_periodic` | differences of the energy |
| Hessian, also of open shells and cells | `--hessian` | `hessian`, `frequencies` | differences of the gradient |
| third and fourth derivatives | `--cubic-along`, `--quartic-along` and their block and tensor forms | `analytic_cubic_force_constants`, `analytic_quartic_force_constants` and their block and tensor forms | differences of the Hessian |
| VPT2 fundamentals and anharmonic intensities | `--anharm`, `--anharm-intensities` | `anharmonic`, `anharmonic_intensities` | the route by differences |
| IR, Raman and hyper-Raman tensors | `--ir`, `--raman`, `--hyper-raman` | `vibrational_spectra`, `hyper_raman` | differences of the property |
| elastic constants, equation of state | `--elastic`, `--eos` | `elastic_constants`, `equation_of_state` | differences of the stress |
| elastic constants of third and fourth order | `--toec`, `--foec` | `third_order_elastic_constants`, `fourth_order_elastic_constants` | differences of the stress and of the third derivative |
| cubic and quartic force constants of a crystal | `--cubic-fc`, `--quartic-fc` | `cubic_force_constants`, `quartic_force_constants` and their directional forms | differences of the forces and of the third derivative |
| phonons and Grüneisen parameters | `--phonons`, `--gruneisen` | `phonons`, `gruneisen` | differences of forces and of the dynamical matrix |
| Born charges (both sources) | `--born-charges` | `born_charges` | differences of the charge model's dipole and of the Berry phase |
| piezoelectric tensor | `--piezo` | `piezoelectric_tensor` | differences of the Berry phase |

A polarizability, an excitation energy or a magnetic response at one structure
needs no derivative of the shifts. Those calculations take the shifts and the
density head as parts of the functional; section 11.5 lists them.

Refused by name, because the code holds the shifts fixed and the result would
be wrong: the gradient and Hessian of an excited state, the geometry
derivatives of the magnetizability and of the optical rotation, vibronic
couplings, the Raman tensor of a cell, and divide-and-conquer.

Accepted, with `WARNING [nn-xtb]`: results that no test has compared with an
independent calculation. They run through the same code as the compared ones,
but their values are likely to be wrong until such a test exists. The list is
`src/nn/unverified.rs`:

- circular dichroism, magnetic circular dichroism, optical activity, the
  Cotton-Mouton effect, the hypermagnetizability and the magnetoelectric response;
- hyperpolarizabilities at a frequency, and the first one of a crystal;
- the dielectric function at a finite wave vector, the static dielectric tensor
  with the ions, the infrared response of a crystal, electrostriction and the
  higher piezoelectric tensors;
- hyperfine and g tensors, spin susceptibilities and spin-spin couplings;
- two-component, spin-orbit and mixed-reference spin-flip calculations;
  core-level spectra; diffuse functions with two-electron integrals
  (`--ionic-*`, `--extended-*`); electron-phonon coupling; the
  non-analytic correction of phonons; transport and band topology; a periodic
  drive;
- in a solvent or an electric field: third and fourth derivatives,
  hyperpolarizabilities, excitations, the response at a frequency and the
  magnetic response. Energies, forces, Hessians, IR and Raman tensors and
  static polarizabilities are compared there.

`--diffuse` with a model ([diffuse response](diffuse-response.md)) prints a
warning of its own to the same effect.

The differences behind the comparisons are Richardson-extrapolated. In a cell
the image cutoffs give the energy small steps, for plain g-xTB as well, so the
tests compare the network's part there: the value with moving shifts minus
that with fixed shifts, against the same subtraction of the differences.

The network's envelope has a triple root at its cutoff (5 Å in every built-in
size), so energies, forces and Hessians are continuous when an atom enters it,
and third derivatives jump. Third and fourth derivatives, and what is built on
them, are those of the side the structure is on when a distance lies within the
range of the displacements of that cutoff.

<a id="115-linear-response"></a>

#### 11.5 Linear response with a model

These take `--nn` on the command line, `nn_model=` in Python and
`GxTB(nn_model=...)` in ASE, for closed and open shells and for models with and
without a density head:

- polarizabilities: static, at a frequency, damped, in a magnetic field; first
  and second hyperpolarizabilities;
- excitation energies in the Tamm–Dancoff approximation and in full (Casida),
  and the stability of the SCF solution. The Hessian of a density head enters
  the coupling matrix, its derivative in the spin moments for the spin-flipping
  channel as well;
- the magnetizability, nuclear shieldings and the spin susceptibility;
- the dielectric tensor, the Berry-phase polarization and the periodic first
  hyperpolarizability of an insulator;
- the whole dipole spectrum from one Krylov space and the quantum metric of a
  crystal's occupied bands ([numerics](molecular-response-numerics.md)).

The two routes to one number are compared in `tests/nn_linear_response.rs`:
static polarizabilities with the sum over the excitations and with energies in
finite fields, the lowest excitation of a two-orbital system with its closed
form, and the magnetizability with energies in finite magnetic fields. `tests/nn_response_values.rs`
compares the static hyperpolarizabilities with dipole moments in finite fields,
the nuclear shieldings with densities in finite magnetic fields, and the
dielectric tensor of a molecule in a box with its polarizability. Results
without such a comparison carry a warning (§11.4).

---

<a id="113-cells-forces-and-stress"></a>

#### 11.3 Cells: forces and stress

`gxtb-rs --nn model.gxnn` on a periodic structure gives the energy, the forces,
the stress (`--stress`) and relaxations at a fixed cell (`--opt`)
and of the cell (`--cell-opt`). In Python they are
`gxtb_native.periodic_single_point(..., nn_model=)` and
`optimize_periodic(..., nn_model=)`; the ASE calculator `GxTB(nn_model=...)`
has energy, forces and stress in a cell, so ASE's optimizers with a cell
filter, molecular dynamics, `ase.phonons` and strain–stress elastic constants
work on the NN-xTB energy.

Every derivative is that of the energy the same run reports. The shifts
`x(R, h)` move with the atoms and with the cell `h`:

```text
dE/dR   = ∂E/∂R|_x + Σ_k (∂E/∂x_k)(dx_k/dR)
V σ_ab  = ∂E/∂ε_ab|_x + Σ_k (∂E/∂x_k) Σ_edges (∂x_k/∂Δ)_a Δ_b
```

The network's part comes from one reverse sweep: an edge vector
`Δ = r_j + T − r_i` strains with the cell, so the same per-edge cotangents
give the forces and the strain response. The stress at fixed `x` is the
analytic periodic stress assembled from the shifted parameters.

`∂E/∂x` comes from the converged state for the eleven Fock-level classes. The
other four (`qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi`,
`acp_projector_exponent`) move the basis; their slopes are the first-order
coefficients of the frozen functional on the same state, as in a molecule. An
open-shell cell takes the first derivatives of the frozen functional along the
network's path instead. Energy, forces and stress therefore need one SCF in
every case. A class whose heads are silent (all-zero last maps,
`NnModel::class_is_rigid`) has an exactly zero chain and is skipped.

A k-point grid is the Born–von-Kármán supercell; the force is evaluated on
that supercell at Γ, which is the same energy. The global heads are inactive
under a cell (§1.2).

Drivers that displace or strain the structure (`--elastic`, `--phonons`,
`--eos`, `--born-charges`, `--piezo` and their relatives) predict the shifts
again at each structure (§11.4).

Gates (`tests/nn_periodic_force.rs`, a dense triclinic water cell, a random
network whose largest `tanh` argument is 0.7 in every class). Forces: each
component against a fourth-order difference of the NN-consistent energy, bar
2e-7 Eh/bohr. Stress: the strain response of the shifts, `Σ E_x dx/dε`,
against the difference of the NN energy minus the same difference at fixed
shifts, bar 1e-10 Eh/bohr³. The fixed-shift tensor itself is plain g-xTB's and
is compared with bar 6e-8: in this cell it differs from its own energy
difference by 2e-8 to 5e-8 with no model at all. Both run with the four
basis-moving classes silent and with every class active. The k-point grid is
compared with its supercell.

<a id="open-shell-force-derivatives"></a>

### Open-shell force derivatives

<a id="open-derivative-construction"></a>

#### Derivative construction

Let `x` be the network's raw outputs, `g = E_R + E_x x_R` the deployed energy
gradient, and `r = dL/dg` the force-loss cotangent. Define `v = x_R r` and
the joint path `R(t) = R + t r`, `x(t) = x + t v`. Then

```text
dL/dtheta = sum_k mu_k dx_k/dtheta + d/dtheta [E_x . v]
mu_k = d E_x,k / dt
```

The network tangent pass and its reverse sweep supply the second term.
The electronic part supplies `mu` through these steps:

1. Evaluate the first-order frozen alpha and beta Focks and shared overlap
   along the joint nuclear/parameter path. The parameter seeds include the
   additive per-atom `spin_scale` class.
2. Solve one coupled UCPHF system for `P_alpha'` and `P_beta'`, including
   the metric-density responses in both channels. Reject an unconverged
   solution before assembling the mixed derivative.
3. Differentiate the integer-occupation identities
   `W_sigma = P_sigma F_sigma P_sigma`. Thus

   ```text
   W_sigma' = P_sigma' F_sigma P_sigma
            + P_sigma (F_sigma' + K_sigma[P_alpha', P_beta']) P_sigma
            + P_sigma F_sigma P_sigma'
   ```

   The metric leg uses `W' = W_alpha' + W_beta'`. The reference identity
   is checked against the stored energy-weighted density before the solve.
4. Evaluate each seeded parameter's mixed row analytically with a
   second-order Taylor seed:

   ```text
   mu_seed,k = L_k,t |_(P,W)
             + Tr(P_alpha' F_alpha,k) + Tr(P_beta' F_beta,k)
             - Tr(W' S_k)
   ```

   The density Jets carry the response only on the path variable. They do
   not request a second-order SCF response. Multiplicative parameter
   coordinates use `exp(delta_log_parameter) - 1`, including the mixed
   curvature; additive coordinates use the increment directly.
5. Apply both derivatives of the smooth bounded map to recover the
   cotangent in raw network-output coordinates.

The existing closed-shell local-adjoint row remains in use for restricted
references. Independent unrestricted slot rows are evaluated in parallel and
collected in their original order. Each row now evaluates only the energy
sectors that read its parameter: a sector independent of the slot has an
identically zero mixed derivative even when the joint path moves geometry,
other parameters and both spin densities.

| Parameter classes | Evaluated sectors |
|---|---|
| H0 levels, CN level slopes, global H0 shell scaling | H0 |
| Repulsion exponents and effective charges | Repulsion |
| ACP projector exponents | ACP |
| Atomic/shell Hubbard parameters | Charge and exchange |
| Hubbard derivatives, global third-order shell scaling | Charge |
| Fock coefficient scaling | Exchange |
| Spin coupling scaling | Spin |
| AES dipole scaling | AES and anisotropy (conservative coverage) |
| Basis/descriptor parameters and unknown classes | Complete functional |

Only parameters proven independent of the overlap skip the additional
`-Tr(W' S_k)` matrix evaluation. Basis/descriptor parameters and unknown
classes retain it. The complete Taylor row remains available in a test-only
reference. Selection is used exclusively for derivatives: reported energies,
SCF, force values, objective weights and convergence criteria are unchanged.

<a id="open-supported-scope"></a>

#### Supported scope

The route requires molecular, gas-phase, integer-occupation SCF references
and independent final network heads supported by the contracted tangent
pass. Periodic cells, finite electric or magnetic fields, implicit
solvation, iterated basis charges and smeared occupations remain refused.
The unrestricted force-training route does not extend the separate public
NN analytic-Hessian API's scope.

## NN-xTB evaluation and numerical evidence

These are fixed historical evaluations and probes, not live training status.
Architectures, objectives and source populations differ between stages;
their scalar losses are not interchangeable. Old launch descriptions and PIDs
below are provenance, not commands to restart stopped models. The authoritative
recorded replacement policy is in [the training guide](#nn-xtb-training).

Use identical references and numerical routes to compare physical errors with
uncorrected g-xTB. Retain dataset-specific regressions and refused structures;
lower minibatch loss alone does not qualify a model.

Contents: [original dataset comparison](#original-dataset-comparison),
[loss and Adam diagnostics](#historical-loss-diagnostics),
[open-shell validation and performance](#open-shell-validation),
[initial run transitions](#initial-run-transitions), [augmented baseline](#augmented-baseline).


<a id="original-dataset-comparison"></a>

<a id="run1-run1-dataset-evaluation-against-uncorrected-g-xtb"></a>

### Run1 dataset evaluation against uncorrected g-xTB

<a id="run1-model-and-conditions"></a>

#### Model and conditions

The saved model at **log step 100, after 101 optimizer updates**, was fixed
and evaluated against uncorrected g-xTB on identical structures, references,
parameter files and SCF conditions. These are intermediate-model results.
The evaluated weights were trained with batches 16/32; later batch changes
and added datasets do not alter this frozen evaluation.

- Energy: 94 validation references, 39 subsets. Forces: 225 validation frames,
  10 source categories. No test references were used.
- Existing `gxtb-rs-train eval`, energy tolerance `1e-8 Eh`; every reference
  completed, with no skipped structures.
- Optimizer metadata was removed from the evaluation checkpoint. Header and
  weight bytes were verified unchanged by SHA256.
- Inference checkpoint SHA256:
  `b8035346d0a12a6b5e8b3428ab08e3027bfd0746975a920aa93c9b0b8786aab9`.

<a id="run1-evaluation-approach-from-gfn2-rs-documentation"></a>

#### Evaluation approach from gfn2-rs documentation

The local reference documents are `nn-xtb.md` and `whats-new-0.6.1.md` in
`~/qm_test/gfn2-rs_proto-0.6.1/docs/`. Their comparison format
motivated using the same references for baseline and NN, reporting individual
families, and examining absolute errors and reference scales. The gfn2-rs
documents record overall improvement alongside worsening noncovalent and
conformer results. gfn2-rs and g-xTB are different models; their numbers and
causes cannot be equated. The local reference copies are not distributed.

<a id="run1-overall-comparison"></a>

#### Overall comparison

Energy units are kcal/mol. MAD averages per-reference absolute errors.

| Metric | Uncorrected g-xTB | NN step 100 | Change |
|---|---:|---:|---:|
| Energy MAD (94 references) | 3.053005 | 3.230420 | +5.81% |
| Validation WTMAD-2 | 22.030086 | 25.981078 | +17.93% |
| Force MAD (225 frames, Eh/bohr) | 0.006189718 | 0.002942730 | -52.46% |

Fifteen of 39 energy subsets improved and 24 worsened. Each subset counts
once regardless of its sample count, so this fraction does not describe the
whole chemical space. The earlier log comparison, 21.4110 to 25.9811, used
the first updated model as its starting point. The actual uncorrected-model
comparison is **22.030086 to 25.981078**.

<a id="run1-energy-changes-by-subset"></a>

#### Energy changes by subset

S66by8 MAD increased from 0.268420 to 0.492603, an absolute increase of
0.224183 kcal/mol. Its WTMAD-2 contribution accounts for approximately
**52.9%** of the net 3.950992 increase. TAUT15 and G2RC also contribute
substantially, but each has only one validation reference and a small
reference-energy scale. MOR41, BHPERI and BH76 show larger absolute MAD
increases. MOR41 has only one validation reference; it cannot establish a
conclusion for transition metals in general.

Rows are ordered by contribution to the WTMAD-2 increase. Positive changes
mean worse accuracy. Contribution is `N_i / 94 * validation weight * delta MAD_i`.

| Subset | N | Baseline MAD | NN MAD | Delta MAD | WTMAD-2 change contribution |
|---|---:|---:|---:|---:|---:|
| psi4_S66by8 | 24 | 0.268420 | 0.492603 | +0.224183 | +2.090914 |
| GMTKN55_TAUT15 | 1 | 0.035796 | 0.354116 | +0.318320 | +0.699275 |
| GMTKN55_G2RC | 1 | 3.611684 | 5.141330 | +1.529646 | +0.693635 |
| GMTKN55_Amino20x4 | 4 | 0.591753 | 0.712644 | +0.120891 | +0.234873 |
| GMTKN55_BH76 | 4 | 0.320953 | 1.563507 | +1.242554 | +0.134334 |
| GMTKN55_PX13 | 1 | 5.257057 | 6.834650 | +1.577593 | +0.093947 |
| GMTKN55_HAL59 | 3 | 0.383140 | 0.510133 | +0.126993 | +0.065536 |
| GMTKN55_ISOL24 | 1 | 3.484686 | 3.825390 | +0.340704 | +0.051895 |
| GMTKN55_S66 | 3 | 0.411476 | 0.475047 | +0.063571 | +0.051231 |
| psi4_S66 | 3 | 0.413101 | 0.475663 | +0.062562 | +0.050431 |
| GMTKN55_ISO34 | 2 | 3.688896 | 4.102335 | +0.413439 | +0.050025 |
| MOR41_MOR41 | 1 | 3.835761 | 6.006016 | +2.170255 | +0.049696 |
| GMTKN55_BHPERI | 1 | 0.643488 | 2.586232 | +1.942744 | +0.048375 |
| GMTKN55_CARBHB12 | 1 | 2.852136 | 3.221284 | +0.369148 | +0.036613 |
| GMTKN55_CDIE20 | 1 | 0.692528 | 0.837951 | +0.145423 | +0.024366 |
| GMTKN55_ICONF | 2 | 3.964528 | 3.974886 | +0.010358 | +0.016649 |
| GMTKN55_W4-11 | 7 | 3.485121 | 4.450924 | +0.965803 | +0.014525 |
| GMTKN55_RG18 | 1 | 0.115997 | 0.118740 | +0.002743 | +0.011789 |
| GMTKN55_DIPCthe generic solvation value paths | 1 | 35.181636 | 39.403037 | +4.221401 | +0.006256 |
| GMTKN55_PA26 | 1 | 0.374029 | 1.256821 | +0.882792 | +0.004571 |
| GMTKN55_G21EA | 1 | 10.612455 | 10.702200 | +0.089745 | +0.003563 |
| GMTKN55_IL16 | 1 | 4.982463 | 5.344504 | +0.362041 | +0.003139 |
| GMTKN55_HEAVYSB11 | 1 | 11.760597 | 11.926923 | +0.166326 | +0.002663 |
| GMTKN55_AHB21 | 1 | 0.299896 | 0.322332 | +0.022436 | +0.002470 |
| GMTKN55_INV24 | 1 | 0.270541 | 0.270066 | -0.000475 | -0.000076 |
| GMTKN55_G21IP | 2 | 4.133764 | 4.080518 | -0.053246 | -0.000434 |
| GMTKN55_RSE43 | 2 | 1.021291 | 1.006907 | -0.014384 | -0.004903 |
| GMTKN55_MB16-43 | 2 | 27.726282 | 25.823462 | -1.902820 | -0.005706 |
| W4-17_W4-17 | 3 | 6.470239 | 4.586547 | -1.883692 | -0.009499 |
| GMTKN55_RC21 | 2 | 7.533245 | 7.327805 | -0.205440 | -0.009650 |
| GMTKN55_WATER27 | 1 | 10.678455 | 9.109927 | -1.568528 | -0.013495 |
| GMTKN55_YBDE18 | 1 | 11.898769 | 10.830897 | -1.067872 | -0.017562 |
| GMTKN55_FH51 | 3 | 6.188140 | 5.946997 | -0.241143 | -0.017626 |
| GMTKN55_BHROT27 | 1 | 0.765216 | 0.689365 | -0.075851 | -0.027466 |
| GMTKN55_PNICO23 | 1 | 0.630889 | 0.345321 | -0.285568 | -0.034511 |
| psi4_S22 | 1 | 0.774187 | 0.693524 | -0.080663 | -0.054171 |
| GMTKN55_NBPRC | 1 | 3.562331 | 0.862402 | -2.699929 | -0.054581 |
| psi4_S22by5 | 5 | 0.400324 | 0.386780 | -0.013544 | -0.104600 |
| GMTKN55_HEAVY28 | 1 | 0.437240 | 0.344038 | -0.093202 | -0.135492 |

<a id="run1-force-changes-by-source"></a>

#### Force changes by source

The overall force improvement is concentrated in acac and ethanol. Both
3BPA temperature groups worsened. Inferred stationary zero-force targets
are reported separately from genuine reference forces. The five W4-11
frames and the single stationary S22 frame worsened; W4-17 was almost unchanged.

Units are Eh/bohr. Cartesian-component errors are averaged within each
frame, then frame averages receive equal weight.

| Source | Frames | Baseline MAD | NN MAD | Change |
|---|---:|---:|---:|---:|
| BOTNet:dataset_3BPA/train_300K.xyz | 25 | 0.002295764 | 0.002776104 | +20.92% |
| BOTNet:dataset_3BPA/train_mixedT.xyz | 23 | 0.002450729 | 0.003039155 | +24.01% |
| BOTNet:dataset_acac/train_300K.xyz | 25 | 0.007413987 | 0.002722023 | -63.29% |
| BOTNet:dataset_acac/train_600K.xyz | 25 | 0.007267685 | 0.002792428 | -61.58% |
| BOTNet:dataset_ethanol/train.xyz | 49 | 0.007392865 | 0.002589898 | -64.97% |
| BOTNet:dataset_ethanol/train_eth_meth.xyz | 15 | 0.008165885 | 0.003497334 | -57.17% |
| rMD17:ethanol:train_01 | 48 | 0.007516347 | 0.002658787 | -64.63% |
| stationary:GMTKN55_W4-11 | 5 | 0.002814206 | 0.004610403 | +63.83% |
| stationary:W4-17_W4-17 | 9 | 0.005371045 | 0.005335134 | -0.67% |
| stationary:psi4_S22 | 1 | 0.003950182 | 0.006894836 | +74.54% |

<a id="run1-interpretation-and-limits"></a>

#### Interpretation and limits

The changes are not uniform: acac/ethanol forces improve while S66by8
interaction energies, 3BPA forces and some stationary forces worsen.
This does not identify whether architecture, data quality/coverage or loss
balance is the cause. Model selection should examine absolute degradation
and acceptable application errors, consistent with the maintainers' preference
to preserve the original model's accuracy. No numerical acceptance margin
has yet been specified.

- Twenty-three of 39 subsets contain a single validation reference.
- The 24 S66by8 points include different separations; they are not 24
  independent molecular families.
- Shared structures limit conclusions about entirely unseen chemistry.
- ACONF and SCONF are absent from this validation table.
- Structures excluded by the 40-atom cap are outside this evaluation.
- This is an intermediate model; final selection and unused-test evaluation
  remain necessary.

The logged WTMAD-2 recomputes scales from validation references, whereas
the training objective uses a shared train-plus-validation weight basis.
The main table uses validation scales. Auxiliary CSV columns also report
the common-basis contribution; those are not the logged WTMAD-2. Aggregates
from printed MAD values agree with Rust within 2e-5 kcal/mol rounding.

<a id="run1-local-reproduction-records"></a>

#### Local reproduction records

CSV tables, Rust logs, hashes and aggregate JSON remain in the local
`run1-dataset-eval/` (a local working file, not distributed). Evaluation scripts are
`evaluate_run1_subsets.py` (a local working file, not distributed) and `evaluate_run1_forces.py` (a local working file, not distributed).
Scratch directories are excluded from distributions. This document retains
the results, conditions and checkpoint hash needed to interpret the evaluation.

<a id="historical-loss-diagnostics"></a>

<a id="loss-nn-xtb-loss-and-optimizer-scale-diagnostics"></a>

### NN-xTB loss and optimizer scale diagnostics

These read-only diagnostics concern the original phase of the fresh five-layer model with
384 channels, readout width 192, 16 force frames and 32 energy references per
update. The training configuration and copied executable were not changed.
Stopping decisions remain with the operator.

The subsequent equal-task objective and its fixed training-only calibration
are documented in [NN training](#90-equal-force-and-energy-task-weights).
Its scalar loss uses a different normalization; the baseline loss shares below
describe the original objective. An opt-in epsilon-free log-RMS AdamW mode is
documented there as a separate optimizer-state representation.

<a id="loss-implemented-objective"></a>

#### Implemented objective

With the current weights of one, the scalar is

```text
L = [sum_force_frames mean_3N((F - F_ref)^2)
     + sum_energy_references w_subset (DeltaE - DeltaE_ref)^2] / N_structure_views
```

Force residuals are in Eh/bohr, and reaction/interaction-energy residuals are
in Eh. `w_subset` is the fixed reference-based WTMAD-2 subset weight. The
training objective uses weighted squared residuals; reported MAD and WTMAD-2
use absolute residuals. They are different functions of the same errors.
Weights of one do not establish equal task priority across different units,
reference counts and subset weights.

The minibatch estimates the full sums using separate frame and reaction
population factors. Both the loss and its accumulated weight gradient are
divided by the full number of training structure views, 85,599. Deployed-force
response seeds and the network tangent term carry the same frame population
factor. This inspection did not identify a missing minibatch factor in the
objective gradient.

DES370K contributes 25,136 of 27,592 training energy references, 91.10% of that
pool. This is a sampling proportion, not a loss or gradient share, since
errors and WTMAD-2 weights differ. Of 4,688 force frames, 1,095 (23.36%) carry
inferred stationary targets; the remaining 3,593 have genuine force labels.

<a id="loss-measured-baseline-loss-shares"></a>

#### Measured baseline loss shares

The uncorrected g-xTB baseline evaluated all 4,890 validation structure views,
274 force references and 1,554 energy references. A separate force-only pass
through the existing evaluator reproduced the full-set baseline force MAD
exactly, 5.416390804862154e-3 Eh/bohr, with no omitted force frames.

| Quantity | Value |
|---|---:|
| Sum of per-frame force mean squared errors | 1.558561019645814e-2 |
| Force contribution after division by 4,890 | 3.187241348968945e-6 |
| Reaction/interaction-energy contribution | 9.744095952100556e-6 |
| Total baseline loss | 1.293133730106950e-5 |
| Force share | 24.65% |
| Energy share | 75.35% |

These shares describe the baseline on this validation set. They are not
per-update training shares and do not measure the separate gradient norms.

An independent reevaluation of the first updated checkpoint reproduced the
original full holdout, with all references present. Relative to the baseline,
its force MAD improved by 0.0319%, energy MAD by 0.2364%, and scalar loss by
0.1395%. This is a small initial change; it does not establish later accuracy.

<a id="loss-saved-adam-moment-scale"></a>

#### Saved Adam moment scale

The checkpoint after 26 completed updates contains 101,265,571 parameters.
Saved first and second moments were read from one stable open file, without
loading their multi-GB hexadecimal vectors into memory. Sampling uses seed
1729 and up to 12 uniformly selected coordinates per named tensor. This is
tensor-stratified sampling, not a uniform sample over all parameters.

For each coordinate, the reported RMS is `sqrt(v / (1 - 0.999^step))`;
zero-moment coordinates are excluded from its quantiles and epsilon comparison.
The native Adam implementation uses `epsilon = 1e-8` and learning rate `1e-3`.

| Group | Sampled coordinates | Nonzero moments | Median nonzero RMS | Sampled nonzero RMS below epsilon |
|---|---:|---:|---:|---:|
| Embedding | 12 | 10 | 9.7373e-12 | 100% |
| Encoder interaction tensors | 1,248 | 1,214 | 1.8085e-13 | 100% |
| Atomic/global readout tensors | 2,135 | 1,769 | 4.0715e-12 | 95.14% |

For sampled encoder coordinates, the median absolute adaptive update term
is 3.3704e-6 times the learning rate, approximately 3.3704e-9 per update at
the current rate, excluding decoupled weight decay. The corresponding median
readout adaptive term is approximately 1.6947e-8 per update. These are sampled
coordinate medians, not whole-network update norms.

When RMS is far below epsilon, the adaptive denominator is controlled by
epsilon. A constant rescaling of the objective is then not cancelled by
Adam's adaptive normalization. The full-structure mean and the bounded
output map's initial derivative of 1e-4 can therefore interact with the
optimizer's numerical scale. This is a plausible cause of slow parameter
updates, supported by the measured moments; it is not proof that changing
epsilon alone will improve generalization. Zero-initialized output layers
also delay encoder learning at initialization, and unobserved species or
inactive channels can have exact zero moments.

<a id="loss-interpretation-and-next-comparison"></a>

#### Interpretation and next comparison

The evidence supports investigating the loss/optimizer scale before
attributing weak progress to insufficient network capacity or baseline model
quality alone. A useful controlled comparison keeps initialization, structures,
reference labels and architecture fixed and examines:

1. Per-task means and dimensionless residual scales, chosen from stated
   training targets or training-data statistics rather than fitted to holdout.
2. Adam epsilon relative to observed nonzero gradients, with the same bounded
   physical parameter shifts and explicit stability/accuracy checks.
3. Separate loss contributions and gradient/update norms, followed by the
   unchanged full holdout and dataset-specific regression comparisons.

Predictive energies, forces and reference labels must retain their original
definitions; optimizer/objective normalization is a training choice that must
be recorded. No scaling of reported predictions was introduced. Changing the
objective requires an explicit new training contract and an appropriate
optimizer-state policy. These diagnostics do not alter the active run.

The measured results, tensor layout, reproducible sampling script and evaluator
output are retained in the active run's `loss-audit/` directory; original
baseline and first-checkpoint reevaluation records remain in `baseline-stop/`.

<a id="loss-subsequent-objective-and-optimizer-transition"></a>

#### Subsequent objective and optimizer transition

The production run subsequently inherited its weights after 78 updates and
started a fresh epsilon-free AdamW state with equal normalized force/energy
coefficients. See [the definitions](#90-equal-force-and-energy-task-weights)
and the recorded transition evidence below.
In a fixed training-only 16-force/32-energy probe, repeated evaluation agreed
exactly and stricter SCF thresholds changed loss by only 3.01e-9 relative.
Both optimizer variants overshot at learning rate 1e-3. The epsilon-free
update at 1e-4 reduced both physical MADs and the scalar loss, so production
started at that rate with the original weights and retained sampler.
This establishes a locally stable update, not global accuracy improvement or
removal of stochastic batch variation. The earlier audit and its legacy
epsilon-mode moment interpretation remain historical measurements.

The maintainers subsequently requested an effective rate of 1e-5 for the continued
384/192 model and a parallel fresh five-layer 256/128 model at 1e-5. Keep all
data and fixed task scales; preserve the continued model's complete optimizer
state. The parallel runs are historical and remain stopped.
This rate reduction targets update size. It does not establish rounding error
as the cause of loss variation, and the two runs have different starting weights
and optimization histories.

<a id="open-shell-validation"></a>

### Open-shell validation and performance

<a id="open-validation-and-training-transition"></a>

#### Validation and training transition

The weight-gradient test compares analytic force-loss derivatives with a
Richardson finite difference along readout/global-head, interaction-block,
all-weight and spin-scale-only directions of a nonzero network on a water
cation doublet. The existing closed-shell test runs alongside it.
Finite differences are test references, not training ingredients.

Measured on the water cation doublet with nonzero network outputs:

| Weight direction | Analytic derivative | Relative error against Richardson |
|---|---:|---:|
| Readout and global heads | 7.5551224244e-1 | 1.39e-10 |
| Interaction blocks | 4.2045904445e-1 | 7.22e-9 |
| All weights | 1.3329169939e0 | 1.86e-9 |
| Spin scale only | -1.5285809076e-3 | 2.42e-8 |

The unchanged acceptance threshold is 1e-6 relative error, with a nonzero
reference required in every direction. The coupled response residual was
2.70e-11. Independently, the trace of the path Focks against alpha/beta density
directions and the mixed frozen-energy derivative both gave
-5.689504182983e-3, with zero measured difference. The first unrestricted run
had failed: its spin-scale seed was absent from the Fock channel even though
the energy channel carried it. The fix differentiates the exact linear
definition of the spin coupling; no fitted scaling factor was introduced.

The replacement trainer completed two updates on two actual six-atom BH9
doublets with each depth, using the full 38-species parameter layout.
These probes establish backend operation, not predictive improvement.
The historical comparison
used two freshly initialized models: four and five layers, both with
384 channels, readout width 128 and seed 2026. Both start with exactly zero
NN outputs; data splits, batches, learning rate and evaluation frequency are
shared. Preserve the current 256-channel full checkpoint and configuration.
The earlier proposal to use prediction-preserving `grow_from` is not the
chosen initialization for that depth comparison. Both runs were stopped at
saved complete checkpoints. A proposed 256-channel parallel
restart was superseded before launch: the final request is a single fresh
five-layer 384-channel model with 192-wide readout. BH9 forward and reaction
targets enter learning; original reverse targets remain available for full
evaluation. Full BH9 open-shell stationary-force data remain included.

The original checkpoint writer peaked at 7,363,096 KiB RSS for four layers
and 10,045,288 KiB for five. The optimizer metadata and entire file image
were duplicated in memory. The writer now streams the unchanged GXNN bytes
and exact hexadecimal Adam state. A nextest gate verifies the legacy bytes
and the next resumed Adam update. Repeating the same doublet probes checks
full-checkpoint byte identity and concurrent peak memory before launch.
Both concurrent probes passed. Their complete checkpoints were identical to
the original probes, and peak RSS was 2,345,076 KiB (four layers) and
3,188,600 KiB (five layers). The matched production runs started 
, using the full BH9 force data, including doublets. Each has
four Rayon threads, one concurrent structure, 16/32 batches and 1,500 intended
updates. Validation is evaluated at step 0, then every 100 steps and at the
final step; starting a run is not a completed or qualified trained model.

There is no fitted scaling of energies, forces or derivatives. The added
spin-path factor follows `K(s + delta_s) = K(s) * (1 + delta_s / s)` for
linear same-atom spin coupling. Machine-precision comparison tolerances
are separate test conditions; they do not modify any calculated value.
The training objective retains its documented reference-based WTMAD2
weights, mean-loss normalization, gradient clipping and plateau schedule.

The new mixed-row regression uses every active slot, nonzero rates for every
class and independent alpha/beta/weighted density legs at a shifted water
cation reference. It compares selected sectors with the complete functional
at `16 * EPSILON * max(abs(reference), 1e-12)` per slot; the spin-scale row
must be nonzero. The independent force-loss weight derivative and path-Fock
tests retain their original thresholds. Actual-BH9 benchmarks compare two
updates and the entire resulting GXNN file, including Adam state, with the
preserved pre-optimization implementation. Native training logs now report
force-frame progress, Adam completion and holdout progress before the combined
metric line; optional profiler output distinguishes UCPHF from mixed-row cost.

<a id="open-measured-optimization-results"></a>

#### Measured optimization results

The optimized trainer passed all 12 selected nextest cases: the four force
derivative/reference gates, checkpoint byte/Adam parity and seven existing
Fock/periodic-response regressions. This is a targeted result, not a new full
suite pass; the six previously documented full-suite failures remain listed
in [known issues](guide.md#known-numerical-test-failures).

Matched benchmarks used four Rayon threads, one 12-atom actual-BH9 force
frame per probe, two updates, four layers, 256 channels and readout width 128.
The open-shell frame was neutral doublet
`BH9_01775650d8e71b6c8b6906e2`; the closed-shell control was anion singlet
`BH9_690be2e6b3c5e150f2bd0ac7`. Compare each structure with its own preserved
baseline, not the open and closed timings with each other. Profiling was
enabled in both implementations.

| Measured quantity | Original | Optimized |
|---|---:|---:|
| Open-shell mixed row, mean per update | 6.421 s | 2.335 s |
| Open-shell electronic force derivative, mean per update | 6.541 s | 2.458 s |
| Open-shell complete two-update process, including checkpoint I/O | 24.32 s | 18.80 s |
| Open-shell peak RSS | 1,227,628 KiB | 1,227,260 KiB |
| Closed-shell complete two-update control | 15.67 s | 15.88 s |

The observed open-shell mixed-row speedup is 2.75 times and the complete
process speedup is 1.29 times on this fixture. The complete final GXNN files
for **both** structures, including every weight and Adam moment, are
byte-identical across implementations. Closed-shell timing varied slightly;
its derivative route was not optimized here. The selected sector optimization
does not reduce the model/optimizer memory floor, and its speedup is not an
accuracy improvement or a guarantee for every BH9 structure.

The selected production architecture also completed two updates on two
six-atom BH9 doublets with the full 38-species layout. Its peak RSS was
3,305,452 KiB, process wall time 101.42 s and exit code zero. That process
includes writing large checkpoints; it has no holdout and establishes
operation, not generalization. All three forward/reaction manifests passed
the Rust dataset checker. Benchmark logs, timings and exact file comparisons
are retained in `~/nn-train/spin-performance-256/`; the architecture
probe is in `~/nn-train/open-force-probe-384-readout192/`.

The single production run is
`~/nn-train/bh9-384-readout192-5layer/`, with fresh seed 2026,
zero initial output heads, 16/32 batches, four Rayon threads, one structure
in flight and 1,500 intended updates. It does not load old weights or Adam
state. The trainer SHA256 is
`5e82a93a56a7c11ac061751d470e02cfd698aaa7ab82edcf4ae149957a285c5e`.
Validation runs at step 0, then every 100 steps and at the final step.
The initial full holdout can remain slow; intermediate progress is logged.

Dataset methods, stationary-label assumptions and sources are recorded in
[the supplement dataset documentation](#supplements).

<a id="initial-run-transitions"></a>

### Initial run transitions (historical)

Run 1 was launched after 
to start training. The isolated run directory is `~/nn-train/run1`;
it holds `train.toml`, the copied binary and parameters, timestamped `train.log`,
`status`, and `trainer.pid`. The initial process ID was 8687, using eight Rayon
threads. The startup log confirmed 1,954 training reactions over 7,950 total
structures and 94 validation reactions over 475 total structures, including
the added stationary force frames, with the deployed-force and reaction
objective. This records launch, not successful completion of the 1,500 steps.

Startup verification: optimizer steps 0 and 1 were reported successfully.
The first validation reported loss `4.680794e-5`, force MAD
`6.1858e-3 Eh/bohr`, reaction MAD `4.8434e-3 Eh`, and WTMAD-2
`21.4110 kcal/mol`. Both `model.gxnn` and `model.best.gxnn` were saved in
the run directory (approximately 1.3 GiB each). The process remained active
after these reports. These are initial metrics, not the final trained accuracy.

```sh
tail -f ~/nn-train/run1/train.log
```

At , minibatches were doubled from 8 force frames / 16
reaction or interaction references to 16 / 32, with all required reaction
structures included. The previous trainer was stopped immediately after an
atomic checkpoint replacement at 33 completed updates. Its
checkpoint was retained as `model.batch8-16-step33.gxnn` (a hard link), together
with `train.batch8-16.toml` and `gxtb-rs-train.batch8-16`. The transition record
is `batch-transition.json` in the run directory.

Training resumed with trainer PID 9907. The startup contract
check authenticated the original dataset and numerical settings using the
old batch sizes; weights, AdamW moments, plateau state and sampling positions
were retained. Learning rate remains initially `1e-3`, the original plateau
schedule remains enabled, `parallel_structures = 4` and Rayon threads = 8.
The source config retains the total target of 1,500 updates, while the running
config sets `steps = 1467` (additional updates).

The first resumed report was global step 33 (34 completed
updates): training loss `2.001895e-5`, force MAD `3.356e-3 Eh/bohr`, reaction
MAD `2.876e-3 Eh`. The saved checkpoint independently confirms `adam.step=34`,
`batch_frames=16`, `batch_reactions=32`, learning rate `0.001`, and sampler
positions 280 / 560: the original 33 * 8 / 33 * 16 plus one new batch. This
verifies the transition, not an accuracy improvement between different
minibatches. The trainer remained active after saving. Batch migration,
AdamW resume equality and deterministic epoch sampling tests (four tests),
the release build and `git diff --check` all passed.

It was requested a second doubling to 32 force frames / 64 reaction or
interaction references. The 16/32 trainer was stopped after saving 102
completed updates. Its checkpoint, executable and config were retained under
`batch16-32-step102` names. Transition history is saved in
`batch-transition-step33.json` and `batch-transition-step102.json` in the run
directory, with `batch-transition.json` pointing to the latest transition.

The copied training executable was reused; no source rebuild or numerical
change accompanied the batch change. The resumed trainer PID is 20305, with
learning rate `0.001`, the original plateau schedule, four parallel structures
and eight Rayon threads. The running config requests 1,398 additional updates
to retain the 1,500-update total target. The original sampling positions 1,368
frames / 2,736 reactions were preserved. The first 32/64 report
was global step 102 (103 completed updates): loss `3.200019e-5`, force MAD
`3.130e-3 Eh/bohr`, reaction MAD `3.957e-3 Eh`. Its checkpoint confirms the new
batch sizes and sampling positions 1,400 / 2,800. There were no logged SCF-drop
or skipped-update events before this verification.

The loader uses the whole training pools, shuffling per epoch and taking
successive windows; it does not reuse a fixed small group. At 1,500 completed
updates, the three batch phases imply 46,104 frame draws (about 12.27 pool
equivalents over 3,757 frames) and 92,208 reaction draws (about 47.19 pool
equivalents over 1,954 references). The first force-pool traversal is expected
by 177 completed updates. These are nominal draws assuming the remaining run
completes; SCF-failed samples are omitted from that update if any occur.
Validation and test data remain separate from training.

The validation at global step 100 reported loss `2.6132128e-5`, against
`4.6807940e-5` initially, and updated `model.best.gxnn`. This is a comparison
over the same full holdout, before the second batch change. The v0.4.3 zip
remains unchanged; its archived configuration records the earlier 16/32
snapshot. The separate v0.4.3 nextest job continues alongside training.

<a id="augmented-baseline"></a>

### Augmented baseline and evaluation policy

The matched baseline evaluated all 4,890 structure views, 274 force references
and 1,554 energy references, using the original parameters, SCF tolerance
`1e-8 Eh` and the same train/validation WTMAD-2 weight basis:

| Validation metric | Uncorrected g-xTB |
|---|---:|
| Force MAD | 5.416390804862154e-3 Eh/bohr |
| Reaction/interaction-energy MAD | 2.939787450110310e-3 Eh |
| Weighted loss | 1.293133730106950e-5 |

The baseline uses identically zero NN weights and shifts; its positional
network derivative is zero. Independent open- and closed-shell checks confirm
the deployed/fixed-zero force identity at machine precision. Read-only
reevaluation supplies full-precision candidate metrics. All reference counts
must match; incomplete SCF evaluations do not qualify. Automatic early-stop
control is disabled. If stopping is instructed, preserve the selected
checkpoint and a full Adam checkpoint from a completed update before
terminating the copied trainer. Runtime records and evaluation logs are in
the run's `baseline-stop/` directory and `stopping-policy.json`. The separate
test evaluation and package qualification still gate v0.4.4.

## v0.4.4 release record

The maintainers selected the latest frozen inference weights and requested v0.4.4,
explicitly accepting WTMAD-2 degradation. Training was subsequently stopped.
The release uses **308 completed updates** (log step
307), not the later rolling checkpoint or the earliest best-loss checkpoint.
Selection records identify the artifact by update count and SHA-256.

[The release evaluation](#v044-bundled-nn-xtb-inference) owns the dataset tables, installation
commands and verified distribution evidence. [The model card](#the-044-046-checkpoint-not-the-bundled-model)
owns the exact model identity and inference-only state policy.
The checkpoint is experimental and opt-in. Complete original validation/test
splits remain retained; validation comparisons do not establish independent
new-test accuracy. An aggregate improvement is not a release gate for this
user-selected artifact.

The model must preserve exact weights, resolve through installed Rust/Python
packages outside a checkout, pass route-parity checks and travel with its
source and known limitations. Source archives, Cargo packages, Python source
distributions and wheels exclude every dot-prefixed directory at every depth.

### Distribution exclusions

The distribution excludes every directory whose name starts with a dot, at any depth,
from distributed codebases and packages. This includes `.scratch`, `.claude`,
`.git`, `.github`, `.cargo`, `.config` and similar directories. Apply the rule
to source ZIPs, Cargo packages, Python source distributions and wheels, and
inspect the actual archive entries before delivery. Dot-prefixed files at the
project root are not directories and are outside this directory-only rule.
Raw training corpora and evaluation scratch files remain separate from the
distributed source. The v0.4.3 zip had two dot-directory entries (`.cargo`
and `.github`); a filtered copy preserves all other frozen source bytes.

### Test failures and fixes for v0.4.4

The maintainers additionally requested that failures discovered by the full test run
be diagnosed and fixed where practical, with those fixes included in v0.4.4.
Keep the saved v0.4.3 zip immutable. Record the original failure, the fix and
the targeted retest; keep unresolved failures visible instead of relaxing
accuracy thresholds or hiding failing cases.

- `python/test_packaging.py::test_the_ase_module_imports_without_ase_installed`:
  the synthetic package stubbed `gxtb_native` but omitted the `gxtb_rs`
  extension now imported for the shared unit constant. Add a minimal extension
  stub with a deliberately nonphysical sentinel constant and remove it during
  cleanup. Preserve the assertions that ASE is absent and constructing its
  calculator raises the actionable install hint. All six standalone packaging
  tests pass after the fixture correction; the original v0.4.3 copy is retained
  in the archive.
- `error::not_implemented_stage_audit::every_not_implemented_source_is_scanned`:
  the v0.4.3 nextest run found five construction files missing from the audit
  source list: `nn/force_training.rs`, `nn/hessian.rs`, `nn/model/tangent.rs`,
  `response/spinor_polarizability.rs` and
  `response/strain_frozen/path_hessian.rs`. Add them to the existing list.
  All four existing tests pass when compiled directly from `src/error.rs`
  with `rustc --edition=2024 --test`; the audit now checks 90 construction
  sites. This targeted result is not a claim that the full nextest suite has
  passed. Log: `v043-nextest-run/error-audit-fixed.log` (a local working file, not distributed).
- `integrals::roks::tests::the_roks_gradient_is_the_derivative_of_the_roks_energy`:
  still unresolved. The integer reference and Richardson comparisons passed,
  but a displaced reference reached only `max |g| = 1.589e-10` after 300
  cycles against the requested `1e-10`, and was correctly refused as
  unconverged. Diagnose the optimizer convergence without weakening the
  derivative-accuracy gate or accepting an unconverged reference.
  A trial that continued occupation updates below the tolerance still
  stalled at 7.901e-10 on a displaced smeared reference; it was reverted.
  The failure remains unresolved and is not counted as a fix.
- `tests/analytic_cubic.rs::the_pair_overlap_cache_is_bit_identical`:
  the original run observed a last-bit difference, e.g. about `3.5e-18`
  for an entry of magnitude `1.9e-2`. The maintainers accepted agreement
  at machine precision. Rename the gate and check all tensor entries at
  `16 * f64::EPSILON * max(|Phi|)`; residuals account for subtraction and
  coordinate-sum rounding. Keep finite checks, cache accounting and the exact
  evaluation count. Apply the same tolerance to the budget comparison.
  The targeted nextest rerun is recorded in
  `v043-nextest-run/cubic-cache-fixed.log` (a local working file, not distributed): both tests passed. Largest
  cache differences were 3.469e-18 for the restricted fixture and 2.776e-17
  for the unrestricted fixture.

The frozen v0.4.3 full run finished with 2,639 tests,
2,629 passed, 10 failed, with 210 intentionally skipped tests. All 18 doctests
passed afterwards. The additional failures are:

- Solvated cubic constants: the coarse triple-energy finite difference
  disagreed by 1.716e-2; the reference step/convergence needs diagnosis.
- Three metallic DFPT tests and the band-diagonal electron-phonon vertex:
  the q-symmetry guard refused nearly zero density images. The absolute
  defects are tiny, but no guard has been relaxed; the density construction
  and cancellation scale need diagnosis.
- Frozen-Jet adapter comparison: a 2.776e-17 difference tripped an exact-zero
  assertion. The comparison now uses tensor-scaled machine precision, as
  authorized; its targeted rerun passed. Proven-zero channels retain
  their exact-zero assertions.
- Compact-crystal periodic TDA smoke test: symmetry produced two legitimate
  equal excitation energies, rejected by a strict-increasing assertion.
  Require positive nondecreasing energies and orthogonal amplitudes, in
  addition to the existing residual, normalization and finite-value checks.
  All seven Fock/periodic-response integration tests passed after these fixes.

Four of the ten failed baseline cases have passed targeted retests. The ROKS,
solvated cubic, three metallic DFPT and band-diagonal electron-phonon failures
remain unresolved. The updated full suite has not been rerun.
Measured symptoms, confirmed failure mechanisms, unconfirmed causes and
reproduction commands for all six are listed in
[the known-issues page](guide.md#known-numerical-test-failures).

Training-stage narratives are consolidated in the training chapters. Historical
launch records do not authorize restarting a stopped run. Installation and
model evaluation evidence are recorded on the release page.

## v0.4.4: bundled NN-xTB inference

> **Historical (0.4.4-0.4.6).** This is not the model that `bundled` names
> today; see [the bundled model](#the-bundled-model). The functions
> `load_bundled_model` / `load_bundled_model_with_metadata` were removed in
> 0.4.7; use `load_model("bundled")`.
> The checkpoint described here can still be used by path; see
> [the 0.4.4-0.4.6 checkpoint](#the-044-046-checkpoint-not-the-bundled-model).

The maintainers selected the latest frozen checkpoint with **308 completed optimizer
updates** (zero-based log step 307). It has four MACE layers, 256 channels
and readout width 128. Training was stopped separately; subsequent rolling
checkpoints are not distributed. WTMAD-2 degradation was explicitly accepted.
This is an opt-in experimental model, not a claim of general improvement.

[Model identity and SHA-256](#the-044-046-checkpoint-not-the-bundled-model),
[data methods, selection and licenses](#nn-xtb-data-sources-and-selection),
[objective and optimizer](#nn-xtb-training) and
[known numerical issues](guide.md#known-numerical-test-failures) accompany the release.

### Installed model (0.4.4-0.4.6)

Rust exposes `gxtb_rs::nn::load_bundled_model()` and
`load_bundled_model_with_metadata()`. The same inference bytes are embedded
in native binaries and Python extensions, requiring no download or cache.
Source weights are four ordered parts of at most 64 MiB. Both installed
interfaces read the identical concatenated byte stream automatically; the
manifest and optional assembly command are in the model card. Extracted
source files can be pushed to GitHub. The complete source zip belongs in
GitHub Releases rather than in the Git repository.

```bash
cargo install --path . --locked
GXTB_PARAMS=/path/to/parameters gxtb-rs --nn bundled molecule.xyz
pip install /path/to/gxtb_rs_python-0.4.4-cp39-abi3-linux_x86_64.whl
```

```python
import gxtb_rs
result = gxtb_rs.single_point([1, 1], [[0, 0, 0], [0, 0, 1.4]],
                            nn_model="bundled", gradient=True)
# Native coordinates are bohr. ASE uses Angstrom and supports the same selector:
from gxtb_rs import GxTB
calculator = GxTB(nn_model="bundled")
```

Baseline g-xTB is the default when no model is selected. An explicit GXNN
pathname loads custom weights. The native CLI needs the original baseline
TSV parameters through `--params` or `GXTB_PARAMS`; wheels include those TSVs.
Wheels carry all baseline and solvation parameter assets inside `gxtb_rs`;
packaging checks compare them byte-for-byte with the authoritative source tree.
Inference weights omit Adam, scheduler and sampler state and cannot resume
training with the previous optimizer history.

### Evaluation method

All 1,554 original validation energy references and 274 force frames enter
paired baseline/candidate evaluation. The training-only weakness screen does
not filter validation or test data. Energy structures use the same slopes-ready
SCF route as training, with energy tolerance 1e-8. Deployed forces use the full
NN coordinate chain and the training route's tightened SCF: energy 1e-12,
density/residual 1e-10. No force surrogate or prediction factor is used.

The balanced evaluator requires both tasks. A small real validation example
supplies the other task when evaluating a single dataset; only the requested
task's residual is reported. Those context examples change normalization
constants, not predictions, and are not counted as extra references. Force
summaries use complete baseline/candidate pairs; refusals remain visible.
Energy MAD is in kcal/mol. Force MAD is mean absolute Cartesian component
error per structure in Eh/bohr, averaged with equal frame weights.

WTMAD-2 uses this complete validation population's mean absolute reference
energies, not a train/validation mixed weight basis. It is a mixed-corpus
validation statistic rather than the standard full-GMTKN55 benchmark. These
are validation results; a separate independent-test evaluation is not claimed.
BH9 uses the configured forward-barrier/reaction-energy population. Original
reverse-barrier labels remain preserved for separate evaluation and are not
part of the 1,554 references scored here.

### Validation results

| Metric | Baseline g-xTB | Bundled NN-xTB |
|---|---:|---:|
| Energy MAD (kcal/mol) | 1.8447445 | 2.4465751 |
| Mixed-corpus validation WTMAD-2 (kcal/mol) | 2.5383456 | 4.0394977 |
| Matched force MAD (Eh/bohr) | 0.0054329818 | 0.0030507634 |

Energy scores cover all 1,554 references in 54 datasets. Force scores
cover 273/274 complete pairs in 11 sources.
26 energy datasets improve and 28 worsen;
5 force sources improve and 6 worsen.
These counts do not weigh datasets equally to the aggregate statistic.

The following force frames could not produce a complete comparison:

- `stationary:BH9-stationary-validation`, zero-based frame 47: both baseline
  and candidate SCFs failed the same tight convergence gate. The evaluator
  dropped this frame before constructing the force objective. Neither side
  has a force score; the matched comparison covers the other 48 BH9 frames.

No incomplete frame receives a zero error or contributes to the force aggregate.
Original validation data remain intact.

#### Energy datasets

Negative change means a smaller MAD; positive change means regression.

| Dataset | References | Baseline MAD | NN MAD | Change (kcal/mol) |
|---|---:|---:|---:|---:|
| BH9_typeIII_forward | 2 | 3.283997 | 0.4566116 | -2.827385 |
| BH9_typeIII_reaction | 2 | 4.388478 | 5.210928 | +0.8224502 |
| BH9_typeII_forward | 4 | 0.638176 | 0.8858289 | +0.2476529 |
| BH9_typeII_reaction | 4 | 3.154445 | 4.627809 | +1.473364 |
| BH9_typeIV_forward | 4 | 3.593803 | 6.514297 | +2.920495 |
| BH9_typeIV_reaction | 4 | 3.710038 | 7.126022 | +3.415984 |
| BH9_typeIX_forward | 1 | 4.348884 | 5.859058 | +1.510174 |
| BH9_typeIX_reaction | 1 | 8.099596 | 11.25505 | +3.155451 |
| BH9_typeI_forward | 2 | 1.118292 | 1.191255 | +0.07296248 |
| BH9_typeI_reaction | 2 | 1.746719 | 1.558031 | -0.1886876 |
| BH9_typeVI_forward | 1 | 6.890852 | 4.067478 | -2.823374 |
| BH9_typeVI_reaction | 1 | 12.60278 | 10.78792 | -1.81486 |
| DES370K_ion_ion | 16 | 11.20653 | 11.07526 | -0.131267 |
| DES370K_ion_neutral | 456 | 3.560649 | 4.05983 | +0.4991812 |
| DES370K_neutral | 960 | 0.7076951 | 1.438436 | +0.7307406 |
| GMTKN55_AHB21 | 1 | 0.2998956 | 0.1586217 | -0.1412739 |
| GMTKN55_Amino20x4 | 4 | 0.5917529 | 0.6904845 | +0.09873166 |
| GMTKN55_BH76 | 4 | 0.3209526 | 1.227515 | +0.9065621 |
| GMTKN55_BHPERI | 1 | 0.6434881 | 1.526515 | +0.8830267 |
| GMTKN55_BHROT27 | 1 | 0.7652156 | 0.7273814 | -0.03783418 |
| GMTKN55_CARBHB12 | 1 | 2.852136 | 2.973097 | +0.1209608 |
| GMTKN55_CDIE20 | 1 | 0.6925276 | 0.9327629 | +0.2402353 |
| GMTKN55_DIPCthe generic solvation value paths | 1 | 35.18164 | 38.47195 | +3.29031 |
| GMTKN55_FH51 | 3 | 6.18814 | 3.703448 | -2.484692 |
| GMTKN55_G21EA | 1 | 10.61246 | 6.89888 | -3.713576 |
| GMTKN55_G21IP | 2 | 4.133764 | 4.058075 | -0.07568834 |
| GMTKN55_G2RC | 1 | 3.611684 | 2.674851 | -0.9368323 |
| GMTKN55_HAL59 | 3 | 0.3831402 | 0.7207729 | +0.3376327 |
| GMTKN55_HEAVY28 | 1 | 0.4372402 | 0.3621016 | -0.07513862 |
| GMTKN55_HEAVYSB11 | 1 | 11.7606 | 11.8947 | +0.1340985 |
| GMTKN55_ICONF | 2 | 3.964528 | 3.36504 | -0.5994881 |
| GMTKN55_IL16 | 1 | 4.982463 | 5.323605 | +0.3411426 |
| GMTKN55_INV24 | 1 | 0.2705413 | 0.3601276 | +0.08958633 |
| GMTKN55_ISO34 | 2 | 3.688896 | 3.063614 | -0.6252825 |
| GMTKN55_ISOL24 | 1 | 3.484687 | 3.301283 | -0.1834037 |
| GMTKN55_MB16-43 | 2 | 27.72628 | 16.26803 | -11.45825 |
| GMTKN55_NBPRC | 1 | 3.562331 | 2.092952 | -1.469379 |
| GMTKN55_PA26 | 1 | 0.3740288 | 0.2605476 | -0.1134812 |
| GMTKN55_PNICO23 | 1 | 0.6308886 | 0.2586327 | -0.3722559 |
| GMTKN55_PX13 | 1 | 5.257057 | 0.552797 | -4.70426 |
| GMTKN55_RC21 | 2 | 7.533245 | 7.420372 | -0.1128722 |
| GMTKN55_RG18 | 1 | 0.1159966 | 0.1779024 | +0.06190584 |
| GMTKN55_RSE43 | 2 | 1.021291 | 0.8725559 | -0.148735 |
| GMTKN55_S66 | 3 | 0.411476 | 0.6435201 | +0.232044 |
| GMTKN55_TAUT15 | 1 | 0.03579553 | 1.637319 | +1.601523 |
| GMTKN55_W4-11 | 7 | 3.485121 | 4.059239 | +0.5741182 |
| GMTKN55_WATER27 | 1 | 10.67846 | 10.11853 | -0.5599291 |
| GMTKN55_YBDE18 | 1 | 11.89877 | 6.588461 | -5.310308 |
| MOR41_MOR41 | 1 | 3.83576 | 4.613434 | +0.7776738 |
| W4-17_W4-17 | 3 | 6.470239 | 4.056173 | -2.414065 |
| psi4_S22 | 1 | 0.7741869 | 0.449933 | -0.3242539 |
| psi4_S22by5 | 5 | 0.4003242 | 0.5635269 | +0.1632027 |
| psi4_S66 | 3 | 0.4131012 | 0.6436695 | +0.2305683 |
| psi4_S66by8 | 24 | 0.2684203 | 1.104799 | +0.8363786 |

#### Force sources

BH9 and other stationary zero-force targets are inferred labels; BOTNet/rMD17
carry genuine reference forces. They remain separate source categories.

| Source | Matched / original frames | Baseline MAD (Eh/bohr) | NN MAD (Eh/bohr) | Change (%) |
|---|---:|---:|---:|---:|
| BOTNet:dataset_3BPA/train_300K.xyz | 25 / 25 | 0.0022957591 | 0.0026233117 | +14.268 |
| BOTNet:dataset_3BPA/train_mixedT.xyz | 23 / 23 | 0.002450746 | 0.0028210474 | +15.11 |
| BOTNet:dataset_acac/train_300K.xyz | 25 / 25 | 0.0074140266 | 0.0027533189 | -62.863 |
| BOTNet:dataset_acac/train_600K.xyz | 25 / 25 | 0.0072677071 | 0.0028192169 | -61.209 |
| BOTNet:dataset_ethanol/train.xyz | 49 / 49 | 0.0073928624 | 0.002245151 | -69.631 |
| BOTNet:dataset_ethanol/train_eth_meth.xyz | 15 / 15 | 0.0081658838 | 0.0028056372 | -65.642 |
| rMD17:ethanol:train_01 | 48 / 48 | 0.007516346 | 0.0024308311 | -67.659 |
| stationary:BH9-stationary-validation | 48 / 49 | 0.0018857453 | 0.0044102136 | +133.87 |
| stationary:GMTKN55_W4-11 | 5 / 5 | 0.0028142087 | 0.0049678364 | +76.527 |
| stationary:W4-17_W4-17 | 9 / 9 | 0.005371049 | 0.005717425 | +6.4489 |
| stationary:psi4_S22 | 1 / 1 | 0.0039501817 | 0.0063150114 | +59.866 |

The historical machine-readable JSON and per-system energy and force CSV
files are absent from this checkout.
The previous log-step-300 holdout is a different checkpoint and is not used
as the release result.

## The 0.4.4-0.4.6 checkpoint (not the bundled model)

The 250 MB checkpoint described below was removed in 0.4.7 to keep the
distribution small. The `bundled` selector names
[another, much smaller model](#the-bundled-model) since 0.6.0. Any GXNN
checkpoint is selected by path (`gxtb-rs --nn model.gxnn`, Python `nn_model="model.gxnn"`,
ASE `GxTB(nn_model="model.gxnn")`, Rust `gxtb_rs::nn::load_model`). To use
this checkpoint, take `data/models/` from a 0.4.4-0.4.6 source archive and
assemble its four parts into one file:

```sh
python tools/scripts/assemble_nn_model.py --manifest data/models/gxtb-weakness.parts.json --output model.gxnn
```

The assembler checks every part and the concatenation against the manifest
(format `GXNN-concatenated-parts-v1`, model
`gxtb-weakness-4x256-readout128-updates308`, 250,726,492 bytes, SHA-256
`b7405addc1a222afd0c895bf9500b696077448b2c5c74a5f51963cf503c2beba`):

| Part | Bytes | SHA-256 |
|---|---:|---|
| `gxtb-weakness.001.gxnnpart` | 67,108,864 | `09b93395999721a043c3e92d9172b0b711196a4e6032a8fb15caf2926c7a72b0` |
| `gxtb-weakness.002.gxnnpart` | 67,108,864 | `4ec5bef430fd52e5954fa56fda1bdfc1a9d8ea74f50c144b8209ae2bb13c211a` |
| `gxtb-weakness.003.gxnnpart` | 67,108,864 | `a46c32d4439f3030c0e8fa90fff6210f93d9968affe50bba5dd63d418981a841` |
| `gxtb-weakness.004.gxnnpart` | 49,399,900 | `a9dca2c2447015350d9ad8ae9baf8826dfd51f4088e30aa9754756371602e202` |

The model card as it shipped with those releases follows.

v0.4.4 ships one opt-in, experimental inference checkpoint. Training was
stopped . The selected frozen checkpoint has **308
completed updates** (zero-based log step 307); subsequent rolling-checkpoint
updates are not used in this release. It is not claimed to improve every
dataset or the aggregate WTMAD-2.

| Property | Value |
|---|---|
| Source assets | `gxtb-weakness.001.gxnnpart` through `.004.gxnnpart` |
| Integrity manifest | `gxtb-weakness.parts.json` |
| Identity | `gxtb-weakness-4x256-readout128-updates308` |
| Architecture | MACE, 4 layers, 256 channels, readout width 128 |
| Parameters | 31,340,707, stored as little-endian f64 |
| Species and covered atomic numbers | 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 24, 25, 27, 28, 32, 34, 35, 42, 45, 46, 51, 52, 53, 77, 78, 82, 83 |
| Cutoff | 9.44862974648608 bohr |
| Neighbor normalization | 12.7301937699289 |
| Inference bytes | 250,726,492 |
| SHA-256 | `b7405addc1a222afd0c895bf9500b696077448b2c5c74a5f51963cf503c2beba` |
| Exact header/weights prefix SHA-256 | `83d65f1b9a6f1fa97a4f4991a65afeb5d5a41ce311f027a6bef44f010eead1c2` |

The inference artifact preserves the selected architecture, species, element
coverage and every weight bit. Adam moments, scheduler state and sampler
state are omitted. It cannot resume training with the previous optimizer
history. Full training checkpoints remain separate from distributions.

The source stores the unchanged GXNN byte stream in four ordered parts,
each at most 64 MiB, so every tracked file is below GitHub's 100 MiB limit.
The SHA-256 above describes their concatenation. The manifest also records
each part's size and SHA-256. No quantization or precision conversion is used.
The embedded loader streams across part boundaries without creating a second
contiguous checkpoint buffer. Keep all four parts when building from source.

Verify the parts with `python tools/scripts/assemble_nn_model.py`. For tools needing
a single custom checkpoint, add `--output /outside/repository/model.gxnn`;
existing output files are refused. The installed `bundled` selector needs
no assembly step. Publish the complete source zip as a release asset; push
the extracted source files to Git instead of committing the zip.

In 0.4.4-0.4.6 the Rust library embedded these assets, so both native installations and the
Python extension carried identical weights. The release used `gxtb-rs --nn bundled molecule.xyz`,
Rust `gxtb_rs::nn::load_bundled_model()` or Python
`gxtb_rs.single_point(numbers, positions_bohr, nn_model="bundled")`.
The internal crate in this directory compiles the four parts as immutable
statics to reduce build memory. It is linked automatically; keep its manifest,
`src/lib.rs` and all four parts in source distributions. The installed loader
does not access this directory or require external model files.
ASE accepts `GxTB(nn_model="bundled")`. Without this selection, baseline
g-xTB remains the default. A checkpoint pathname selects a custom model;
use `./bundled` if an actual file has the reserved name `bundled`.
The native CLI still requires the baseline TSV parameter set through
`--params` or `GXTB_PARAMS` outside the checkout. Python wheels include it.

[Training sources, label methods and licenses](#nn-xtb-data-sources-and-selection)
describe the original corpora and their weakness-screened training selection.
Validation and test data were retained in full; release comparisons are
validation results, with convergence exclusions reported explicitly.
See [the release evaluation](#v044-bundled-nn-xtb-inference) for dataset errors,
scope and installation evidence, and [known issues](guide.md#known-numerical-test-failures)
for unresolved numerical tests.
