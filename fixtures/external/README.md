# Offline NIR probes

Each synthetic trace has a pin with model revision, license, artifact SHA-256,
layer, shape, timestep, reset convention and trace SHA-256. The generator pins
LF-normalized manifest digests at nir-rs commit `f4a15858a152a1ade16ba3097208a462d8074dfb` and
checks exported NIR bytes against the corresponding source catalog before use.

- Petrut Bogdan's recurrent IF and the NIR Team's CNN use BSD-3-Clause.
  [Synfire catalog and notices](https://github.com/Limen-Neural/nir-rs/tree/f4a15858a152a1ade16ba3097208a462d8074dfb/tests/fixtures/synfire)
- NeuroCUDA's MLP and CNN use MIT, copyright 2026 NeuroCUDA. The digests
  identify the NIR 1.0.8 conversions of the pinned Hub checkpoints.
  [Hugging Face catalog and notices](https://github.com/Limen-Neural/nir-rs/tree/f4a15858a152a1ade16ba3097208a462d8074dfb/tests/fixtures/huggingface)

## Reproduce

From Plasticity Lab with Python 3.12, NumPy 2.3.5 and h5py 3.15.1 installed,
pass a local nir-rs checkout with the pinned catalogs and graphs. Omit `--check`
to regenerate. Both checking and regeneration require these dependencies. Downstream Rust consumers can replay the committed JSON without Python.

```sh
python3 fixtures/external/generate.py /path/to/nir-rs --check
```

## Discrete reference convention

The graphs specify parameters and wiring. This CPU reference uses one discrete
update per tick without physical time calibration. Start every sample with
zero voltage and feedback. Integrate resistance times current in float64,
fire at or above threshold and hard reset firing units to zero. The early
Synfire CNN export omits reset voltage, so zero is an explicit choice there.
Feed-forward layers advance within a tick. Hidden indices are zero-based in
C order. Empty lists preserve quiet ticks. Reproduction checks these derived
inputs under the stated conventions. Source-runtime parity is untested.

For sample index i from 0 through 7, the binary probe label is i modulo 2.
Indices 0–3 use `train`, 4–5 use `development` and 6–7 use `held_out`. IDs are local to a trace,
with corresponding IDs on both CNNs using identical synthetic events.

| Probe | Input and trace |
| --- | --- |
| synfire | A single unit pulse on channels 0–9 at tick i. Previous-tick feedback drives the recurrent projection. The 50 IF units fire in groups 0–9 through 40–49, wrapping every five ticks. Generation checks all 20 ticks. |
| mlp | Repeat a binary 28×28 image for 16 ticks. Rows 4–23 contain a three-column bar starting at 4 + floor(i/2) + 14 × label. Flatten row-major, apply both affine/IF pairs including biases and retain second-layer IF spikes on 256 channels. |
| synfire-cnn and neurocuda-cnn | Four binary 2×34×34 frames, polarity plane tick modulo 2, rows 8–23, three columns starting at 6 + floor(i/2) + 14 × label. Use the first convolution's weights, padding, stride and bias, then record first-layer IF spikes before pooling. |

LIM-1197, LIM-1198 and LIM-1193 own experiment stimuli, class pairs, event
binning, pooling, scoring and seed budgets. Probe labels can correlate with
timing or spike count, so use these inputs only to exercise the harness.
