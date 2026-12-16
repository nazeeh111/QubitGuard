# QubitGuard

**Can a small learned decoder beat correlated matching on simulated surface codes? This CPU study did not show an advantage.**

The larger CPU study did not establish a hybrid advantage. At the same nominal noise, the hybrid failed on **706 of 20,000 shared shots**, versus **705** for correlated matching. Switching to the hybrid corrected 82 outcomes and lost 83 on those same shots. After adjustment for the 364 primary paired comparisons, the study recommends correlated PyMatching for these measured conditions.

The opening example below is a teaching case, deliberately selected to show *how* the hybrid can change a logical prediction. It is not benchmark evidence.

**Check the saved examples with Python alone (Python 3.11+, no simulator packages):**

```sh
git clone https://github.com/nazeeh111/QubitGuard.git
cd QubitGuard
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-toggle.json
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-failure.json
```

**Same detector history. Different logical predictions.** In a deliberately selected simulated shot, all three recoveries satisfy the same 24 detector bits. Standard matching predicts `0`. Correlated matching and the FrameNet hybrid predict `1`, the simulated truth. [Inspect the saved shots](docs/presentation/README.md) · [Study results](docs/results.md)

[Replay both examples locally](#run-the-playground) · [Inspect the saved shots](docs/presentation/README.md) · [Study results](docs/results.md)

<picture>
  <source media="(max-width: 600px)" srcset="docs/presentation/logical-class-mobile.png">
  <img src="docs/presentation/logical-class.png" alt="Selected simulated d3 X-memory shot, seed75: all three recoveries satisfy detector parity. Standard matching predicts logical0 and fails; correlated matching and FrameNet predict the true logical1. The hybrid toggles the standard recovery with a closed odd-logical graph cycle.">
</picture>

FrameNet changes logical class by XORing a closed graph cycle without changing detector parity. [Raw shot JSON](docs/presentation/selected-toggle.json) · [Vector figure](docs/presentation/logical-class.svg)

## Check the two examples with Python alone

From a source checkout, inspect the saved records without installing simulator packages.

```sh
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-toggle.json
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-failure.json
```

The printed JSON names the FrameNet hybrid recovery `neural`. On the seed-75
shot it recomputes logical flips of 0, 1, and 1 for `standard`, `correlated`,
and `neural`, with simulated truth 1. That recovery changes **three edges**
and the logical class, keeping all detector bits unchanged. On the seed-4
shot all three logical flips are 1 while the simulated truth is 0, and
`parity_checked` is true.
[Follow the edge-by-edge calculation and compare paired outcomes](docs/shot-checks.md).

## Run the playground

Current source is the unreleased **0.1.1.dev0** generation. Identify the installed command with `qubitguard --version`; API metadata and the desktop runtime badge show the same generation. The original 0.1.0 release, studies, checkpoints and scientific verification records retain their original scope.

Clone the repository first. Python 3.13 and `uv` are recommended. The exact tested package versions are
recorded in `requirements-lock.txt`; platform behavior can differ.

```bash
git clone https://github.com/nazeeh111/QubitGuard.git
cd QubitGuard
uv venv --python 3.13 .venv
# On Linux, run this CPU-only install first:
# uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/qubitguard serve --port 8917
```

The commented Linux step avoids unnecessary CUDA dependencies. For Windows,
use `.venv/Scripts/python.exe` and `.venv/Scripts/qubitguard.exe` in place of
`.venv/bin/...`. A standard `python -m venv` plus `python -m pip` setup also works;
`uv` is optional. The reference training environment is macOS arm64; CI tests
Linux and macOS. Run commands from the cloned repository so the app can locate
its included web client, data and checkpoints.

Open **http://127.0.0.1:8917**. The server binds only to loopback. The included
checkpoints let you simulate and decode immediately; training is optional.
Use **Save shot** for a data-only copy of the displayed result. Edits to controls apply after the next successful simulation.

The playground opens on **Logical disagreement** (seed 75). Choose **All three fail** (seed 4) to replay the second teaching case. Each button loads the saved settings and freshly simulates the shot. The comparison shows detector parity, each predicted flip and the simulated truth. Use the distance, noise, profile, seed and memory-basis controls to run a custom shot. Step or play
the detector history; switch between lattice and space-time views and compare
the three decoder outcomes. A measurement-heavy profile and unseen noise
strengths expose distribution shift. Neural Z-memory output is explicitly
unavailable; both classical baselines remain functional.

On narrow screens, the benchmark chart and numerical table scroll horizontally.
Tab to either named view and use Left/Right Arrow. The detector-history slider
selects the displayed round; it changes the view, not the sampled shot.

For the uniform examples, `d3` means code distance 3 and `p` is the nominal
probability used for each of the modeled circuit-noise channels, not a measured
hardware error rate. A valid syndrome certificate checks detector parity; it
does not by itself mean the predicted logical outcome is correct.

Displayed physical fault locations are one Stim explanation of each sampled
DEM mechanism, not unique microscopic observations. Corrections are graphlike
DEM representatives. The neural branch predicts a logical-frame toggle, not a
local density-reducing pre-decoder. Its score is not calibrated confidence.

Useful exact replay examples: d3 uniform X, p=0.01 seed42 (random reference);
p=0.012 seed4 (logical failure despite valid syndrome certificates); p=0.007
seed75 (learned logical toggle agrees with correlated matching and repairs a
standard-matching mistake). The latter two are deliberately selected teaching
cases, not benchmark evidence. Full traces are in
[demo-examples.json](artifacts/demo-examples.json).

## Save one shot from the CLI

Use the same admitted simulator without starting a server or training a model:

```bash
.venv/bin/qubitguard verify --root "$PWD"
.venv/bin/qubitguard simulate --root "$PWD" --distance 3 \
  --noise 0.007 --seed 75 --profile uniform --basis x --out shot.json
.venv/bin/qubitguard inspect shot.json --replay --root "$PWD"
```

`shot.json` is a data-only `qubitguard.shot/v1` record with the producing software version and the existing simulator response: settings, syndrome, corrections, predictions, certificates, provenance and measured request timings. Exit 0 means the record was produced, even if a decoder's logical outcome failed. Invalid parameters or an existing output path exit 2; existing files are preserved. Omit `--out` to print JSON. The destination's parent must exist. A saved path appears only after the complete JSON has been written. Output files require a destination filesystem that supports hard links.

The [inspection command](docs/shot-checks.md) recomputes parity and logical verdicts. Add `--replay` to check scientific fields in a fresh run with the recorded model identity. Replay excludes latency. Keep the original pinned simulator environment where possible. Seeds can produce different shots across implementations, machines and call structures. Neural Z-memory output remains unavailable. A single shot and its timings are teaching/inspection evidence, not a benchmark, error-rate estimate or hardware observation.

A wheel contains the Python package, **not the full source release's web client, configurations, checkpoints or studies**. Keep the corresponding complete source archive and pass its extracted path with `--root` to `serve`, `simulate` and `verify`, including when invoking an installed command elsewhere. `serve` prints its actual root; it does not open a browser. Use `verify` first to check every entry in that root's current unsigned checksum list. This checks consistency, not authentication or a new execution of the original study. `train`, `run`, `evaluate`, `followup`, `latency` and `plot` retain their research-stage behavior; they are not required for this first run.

## Measured result

The compact hybrid does not establish an advantage over correlated matching
after adjustment for the 364 primary paired comparisons. At uniform p=0.007,
d3 failures are 706/20,000 for the hybrid and 705/20,000 for correlated matching.
The hybrid adds CPU cost and degrades at some shifted high-noise settings.
A larger readout also failed to improve its new independent test mixture.
These negative results, ablations and checkpoints are retained; correlated
PyMatching is the recommended decoder for these measured conditions.

## Evidence and scope

- 14 trained checkpoints: three initialization seeds at each of
  d3/d5/d7, four d3 controls, and one full-map readout revision.
- 60,000 training shots and 24,000 validation shots per distance; 10 epochs.
- 840,000 primary test shots across 42 exact circuit/noise settings, plus
  280,000 new independent shots for the readout follow-up.
- Strong matching baselines use the true test circuit's noise model.
- Wilson confidence intervals, paired comparisons, multiplicity adjustment,
  ablations, seed variation, training cost and complete CPU inference cost.
- Reusable NPZ data, exact Stim/DEM files, source/configuration fingerprints,
  checkpoint checksums and a full d3 bitwise retraining check.
- Tests independently reconstruct fault traces, syndrome parity and logical
  predictions. A valid syndrome certificate is distinct from logical success.

See the [original release](https://github.com/nazeeh111/QubitGuard/releases/latest), [technical report](docs/technical-report.pdf), its
[editable text](docs/technical-report.md), [model card](docs/model-card.md),
[data card](docs/data-card.md), [correctness review](docs/review-notes.md),
and [primary-source research](docs/research-foundations.md).
The [original scientific verification record](artifacts/verification.json) records
35 passing contracts, 322 reconciled result rows and 406 paired comparisons.
Additional publication integrity tests protect against missing and corrupted
release files; the [test workflow](https://github.com/nazeeh111/QubitGuard/actions/workflows/tests.yml) reports the current suite.
Exact numerical results live in [benchmark.csv](artifacts/benchmark.csv) and
[paired-comparisons.csv](artifacts/paired-comparisons.csv).

## Reproduce and extend

| Goal | Command | What it establishes |
| --- | --- | --- |
| Check the complete release | `qubitguard verify` | SHA-256 of every declared release file, including follow-up data and raw predictions; missing files fail |
| Check physics and inference | `python -m pytest -q` | Independent graph, leakage, statistics, replay and API contracts |
| Reconcile retained numerical claims | `python scripts/audit_results.py --root .` | Read-only reconciliation of all 322 rows and 406 paired comparisons; portable across tested platforms |
| Rerun original deep audit | `python scripts/verify_release.py --root .` | Full original-environment artifact/configuration audit; rewrites verification logs |
| Regenerate every primary dataset | `python scripts/replay_datasets.py --root .` | Exact circuit samples, truth and classical baselines against the retained primary data |
| Repeat fitting | `qubitguard run --root experiments/fresh --config "$PWD/configs/research-v1.yaml"` | A new fit/evaluation run in a fresh destination |

Prefix these commands with `.venv/bin/` as in the examples below. The manifest
checks the release as distributed, before regenerating files. A checksum file
provides integrity relative to a trusted checkout; it is not a signed identity.
The original deep audit intentionally enforces the original platform/version
fit signatures. Portable CI checks file integrity and runtime contracts without
claiming cross-platform bitwise training equivalence.

```bash
.venv/bin/python -m pytest -q
.venv/bin/qubitguard verify
.venv/bin/python scripts/audit_results.py
.venv/bin/python scripts/replay_datasets.py --root .
.venv/bin/qubitguard evaluate
.venv/bin/qubitguard latency
.venv/bin/qubitguard plot
```

**`evaluate` on supplied checkpoints requires the exact original training
environment**, including Torch version identity. A Linux `+cpu` wheel suffix
intentionally fails strict fit compatibility. Use `audit_results.py` to check
the published numbers portably, or train in a fresh root on your platform.
Evaluation reads the retained test shots and verifies model/configuration
compatibility. Repeating evaluation does not create a new independent study.
For a genuinely fresh experiment, preserve the supplied run and use a new root:

```bash
mkdir -p experiments/fresh
.venv/bin/qubitguard run --root experiments/fresh \
  --config "$PWD/configs/research-v1.yaml"
```

One selected fit can be run with `qubitguard train --distance 3 --variant
residual --seed 17`. Checkpoints resume only when configuration, relevant
source, dependencies and referenced data agree. They do not resume mid-epoch.
Changed experiments must use a fresh root. Incomplete checkpoint/summary pairs
are rejected rather than overwritten. Baseline and neural numerical outputs
are expected to replay in the pinned environment, but seeds alone do not
promise cross-platform bitwise equivalence.

The published experiment configuration fixes X memory, rounds=distance and
uniform training profiles. Unsupported edits to those scope fields fail
explicitly. `seed_policy` controls independent hashed stream namespaces.
The d3 ablation fits use one initialization each; full residual fits use three.

The targeted d3 full-map revision is in `experiments/fullmap-v2`. Its exact
executed source is retained separately from later loader/preservation helpers.
After a full primary run in a fresh root, `qubitguard followup --root ...`
repeats that protocol and refuses to overwrite existing follow-up artifacts.

On Linux, install a CPU PyTorch wheel before the lock file to avoid unnecessary
CUDA dependencies: `uv pip install torch==2.14.1 --index-url
https://download.pytorch.org/whl/cpu`. A platform/version change intentionally
invalidates fit-cache compatibility; use a fresh root for fitting.

## What is original here

FrameNet factors spatial and temporal convolutions, supplies detector-validity
masks, retains boundary information in its pooled readout, and learns residual
logical adjustments conditioned on matching predictions and declared noise.
The project independently implements the entire data/training/evaluation and
certificate pipeline. Its hypothesis is that compact temporal features and
mixed-noise training can recover matching mistakes at acceptable CPU cost.
The experiment tests that hypothesis; it does not assume it succeeds.

Convolutional surface-code decoding and neural-plus-matching are established
prior art; the [research foundations](docs/research-foundations.md) document
the relevant literature and differences in experimental scope.

## Layout

```text
src/qubitguard/   simulation, graph certificates, models, data, training,
                 paired statistics, evaluation, plots, local server and CLI
configs/         versioned numerical experiment specifications
web/             dependency-free interactive simulator client
artifacts/       checkpoints, fit histories, benchmark/raw predictions, audits
data/            reusable samples, exact circuits and detector error models
figures/         SVG, PNG and PDF scientific figures
tests/           physics, leakage, provenance, API and statistics contracts
docs/            report, model/data cards, references and correctness review
scripts/         replay, report generation and local launch helpers
```

## License and attribution

Original implementation, synthetic datasets and newly trained checkpoints:
[MIT](LICENSE). External dependencies retain their licenses. See
[license and artifact rights](LICENSE) and
[BibTeX references](docs/references.bib). The repository includes the complete
experiment artifacts without Git LFS or gated downloads. Scientific execution
records preserve the original local study; current GitHub Actions runs are
linked in the [test workflow](https://github.com/nazeeh111/QubitGuard/actions/workflows/tests.yml). See [release notes](CHANGELOG.md) for the publication
changes and [limitations and next experiments](docs/results.md#limitations-and-next-experiments)
for the unresolved research questions.

## Decoding contract

```mermaid
flowchart LR
  A[Exact noisy Stim circuit] --> S[Detector history]
  A --> T[True logical flip]
  S --> M[Standard and correlated matching]
  S --> G[Space-time grid plus validity mask]
  M --> C[Inference context]
  G --> N[FrameNet residual score]
  C --> N
  N --> R[Validation-selected residual bit]
  M --> P[Standard logical prediction]
  R --> X[Logical XOR]
  P --> X
  X --> Q[Final logical prediction]
  T --> E[Training target or held-out scoring only]
  Q --> E
```

The corresponding recovery satisfies detector parity exactly. When the neural
bit is one, XOR a verified closed odd-logical graph cycle with the standard
matching recovery. This changes the logical class without changing detector
parity. `tests/` independently checks that contract in both memory bases and
at all three distances.
