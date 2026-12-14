# Check one shot

A valid detector correction can predict the wrong logical bit. Start with
a data-only check of the two archived teaching shots. Python 3.11 or later
is sufficient in a source checkout.

```sh
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-toggle.json
PYTHONPATH=src python3 -S -m qubitguard.cli inspect docs/presentation/selected-failure.json
```

The first shot has six active detectors, **1, 2, 9, 12, 16, 20**, among 24.
The sampled mechanisms predict logical flip **1**. For each recovery, count
incidences of every detector modulo two. Boundary ends contribute no detector.
Then XOR the logical tag of every edge.

| Recovery at seed 75 | Edges | Changes from standard | Logical XOR vs standard | Flip | Matches truth |
|---|---:|---:|---:|---:|---|
| Standard | 4 | 0 | 0 | 0 | No |
| Correlated | 4 | 4 | 1 | 1 | Yes |
| Hybrid | 5 | 3 | 1 | 1 | Yes |

The hybrid removes the edge from detector 2 to the boundary. It adds
the 1–2 edge and the edge from 1 to the boundary. Both detectors have
two changed incidences and keep their parity. One of the changed edges
carries a logical flip. In the second recorded example, seed 4, all three
predict **1** while the simulated truth is **0**. Their detector checks pass.

The accounting follows the [Stim detector error model](https://github.com/quantumlib/Stim/blob/main/doc/file_format_dem_detector_error_model.md)
and [PyMatching fault IDs](https://pymatching.readthedocs.io/en/stable/api.html).
The reported changes are the symmetric difference of the two edge sets.
A detector error model can have multiple physical explanations.

## Save, inspect and replay

In the playground, choose **Save shot** after a successful simulation.
Changing controls leaves the displayed shot and download unchanged until
a complete response arrives. A partial response leaves the previous graph,
table and download available for another attempt. From a complete trusted source installation,
supply the file you downloaded or a CLI export.

```sh
qubitguard inspect qubitguard-d3-x-seed75.json
qubitguard inspect qubitguard-d3-x-seed75.json --replay --root "$PWD"
```

- **Inspect** reads up to 4 MiB of JSON, recomputes fault and correction
  parity, checks logical verdicts and applies the recorded residual threshold.
  It checks internal consistency. A self-consistent invention can pass.
  It cannot establish that an edge exists in a particular graph, validate
  physical coordinates or identify the checkpoint that produced a file.
- **Replay** generates a fresh circuit and shot from the recorded settings
  with the installed simulator and local model. It compares scientific
  fields, including graph edges, fault explanations and model metadata.
  It excludes latency. Use the original runtime and machine where possible.
  [Stim documents limits on seeded reproducibility](https://github.com/quantumlib/Stim/blob/main/doc/python_api_reference_vDev.md).
  A mismatch describes what did not reproduce, without attributing a cause.
- Exit 0 means the requested check completed. Exit 2 reports a refusal.
  A decoder choosing the wrong class is an ordinary result. Neither mode
  changes the file, loads checkpoint paths from JSON or trains a model.

If replay reports a missing simulator dependency, omit `--replay` to check
the file offline. For simulation, [install the pinned environment](../README.md)
and run the installed command without Python’s `-S` flag.

Current exports record the circuit digest, simulator, matching, NumPy and
PyTorch versions and the exact model and training-summary digests for X
memory. The original v1 examples predate the added provenance. Replay of a
legacy file reports this limit and the current identity separately. Z memory
has no neural prediction or checkpoint digest. Both generations require a
Stim version and the three named recovery entries. Partial runtime fields or
an additional decoder are refused because their claims cannot be checked.

Before decoding, the implementation reads the checkpoint and training
summary together. Both must match the release manifest when present.
It checks the declared name, seed, distance, variant, width, epoch, threshold
and training noise against the model bundle. With or without a manifest it
also checks the source and configuration signature, ordered training and
validation settings, split seeds, shot counts, generator and circuit hashes.
The original signature used the training runtime. The v1 summary omitted
a separate NumPy version, so this check tries the release pin (2.5.4) and
the installed version. It uses the recorded PyTorch version so a local
CPU build suffix does not invalidate the original signature. Checking a
portable pair cannot authenticate its source or verify omitted training
arrays. The cache uses the actual
content of both files. A mismatch returns HTTP 409. Restore the matching
pair and check the complete source with `qubitguard verify`. The checksum
list is unsigned. Use a trusted source tree, including when using
[PyTorch's weights-only loader](https://docs.pytorch.org/docs/stable/notes/serialization.html).

## Compare like with like

At d3, uniform X memory and p = 0.007, the hybrid and correlated matching
agree on 19,835 of the 20,000 recorded test shots. The 165 disagreements
contain **82** hybrid-only successes and **83** matching-only successes.
The resulting difference of 0.005 percentage points has a conservative
paired 95% interval of roughly −0.204 to +0.214 percentage points. The
logical-error difference alone hides most of the changed decisions.

Use **When does switching decoders help?** in the benchmark panel to
inspect each of the 42 operating points for hybrid training seed 17.
This is separate from the playground seed. See the [paired source](../artifacts/paired-comparisons.csv)
and [study limitations](results.md). No physical hardware was measured.
