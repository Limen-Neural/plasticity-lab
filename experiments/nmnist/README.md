# Paired N-MNIST frozen-feature experiment

LIM-1193 compares a single binary readout trained on frozen Synfire and
NeuroCUDA features. The sample manifest pins 112 recordings by archive path,
label and SHA-256. Digit 0 is negative and digit 1 is positive. Per label,
the lexicographically first 24 official Train IDs train the readout, the next
8 are development, and the first 24 official Test IDs are held out. The same
ordered IDs enter both models, interleaved 0 then 1. The recordings are from the
[CC BY 4.0 N-MNIST mirror](https://huggingface.co/datasets/Blackrose900/N-MNIST/tree/e3258ce36600068ff896b6df5a177d20d38d5163)
of [Orchard et al.'s event-camera dataset](https://www.garrickorchard.com/datasets/n-mnist).

Decode five-byte events and apply the 8,192 µs timestamp-overflow correction
at each y=240 marker, then discard markers. Accumulate counts without clipping
or normalization into 16 half-open 20 ms bins anchored at timestamp zero.
Discard events at or after 320 ms. The input is float32
`[tick, polarity, y, x] = [16, 2, 34, 34]`, with the encoded polarity bit
used directly as the plane index. Both reference models receive identical
tensors. Each sample starts with fresh membrane state.

| | Synfire | NeuroCUDA |
| --- | --- | --- |
| Artifact | `pabogdan/nmnistcnn:1.0.0` (BSD-3-Clause) | `Krishnav1234/neurocuda-cnn-nmnist-snn@1ee6ba2` (MIT) |
| Native CPU reference | Sinabs 3.1.2 `from_nir` | NeuroCUDA hub CNN reconstructed from source at `7eee3d6` and strict-loaded with the pinned Hub checkpoint |
| Membrane and emitted values | Zero initial voltage, MultiSpike counts, subtractive reset and threshold-negative lower clamp | Half-threshold initial voltage, at most one threshold-scaled spike per tick, subtractive reset |
| Output hook | Node `7`, final 2×2 stride-2 sum pool, `[16, 8, 4, 4]` | `pool3`, final 2×2 stride-2 average pool, `[16, 128, 4, 4]` |
| Equal-width mapping | All pooled channels | Pooled channels 0, 16, …, 112 in tensor order, fixed before scoring |

Both pools use zero padding width. The two native models retain their own
convolutions and intermediate pools. The generator separately computes each
prefix from digested NIR tensors using the model's native IF convention and
checks every pooled value against the native hook (relative tolerance 1e-6,
absolute tolerance 1e-7, exact positive mask). Only then does it map
positive values to one and flatten `[8, 4, 4]` in channel/row/column order.
There is no additional per-model scaling. The common readout receives 128
binary channels, so pooled multiplicity and graded amplitude cannot be retained.
The channel selection matches weight count without claiming that channels are
semantically aligned. Both pretrained classifier heads are outside the
readout mapping.

NeuroCUDA's NIR binary hard-reset IF representation cannot express native
half-threshold initialization, graded output or subtractive reset by itself.
Those semantics are supplied in the external prefix. The hub's 5D convenience
forward folds time into batch, so the reference calls its 4D forward once
per tick to preserve the temporal membrane path. The earlier synthetic probe's
zero-on-spike convention also differs from native Sinabs. This experiment
qualifies the selected CPU feature traces under the common event binning.
It gives no end-to-end ten-class or accelerator accuracy estimate.

## Readout and scoring

Use the unmodified [offline replay protocol](../README.md) with one LIF readout,
128 trainable weights, one pass over 48 training samples, 16 event ticks,
a two-tick reward delay and one payout step. Both models use seeds 7, 19, 42,
73 and 101, the same initialization, and all seven controls. Development and
held-out evaluation freeze plasticity per tick. Reward pulses follow protocol
v1, including its zero dopamine floor for negative pulses after reset.

The common input probability/amplitude was selected by maximizing the lower
of the two models' counts of neither-silent-nor-saturated development outputs
in the untrained condition. These counts used 80 outputs per model and candidate
and no label information. The scan used 0.02, 0.05, 0.10, 0.20, 0.40, 0.80
and gave model pairs (0, 0), (80, 0), (80, 6), (80, 40), (60, 80), (44, 70).
The final plan uses 0.40 for both models. Feature density differs despite
matching parameter counts and input gain.

Score held-out spike counts with oriented AUROC, where more spikes predict
digit 1 and ties score half. Keep silent and saturated trials in the metric.
Gain is paired by seed against the same model's untrained condition. Tables
report mean gain ± sample standard deviation across seeds. Silent and
saturated counts are across 240 held-out outputs per condition. Multiply
spikes per tick by 50 to obtain the rate in Hz at the experiment's bin width.

## Held-out results

### pabogdan/nmnistcnn

| Condition | AUROC | Gain vs baseline | Readout spikes/tick | Silent / saturated |
| --- | ---: | ---: | ---: | ---: |
| untrained | 0.0312 | +0.0000 ± 0.0000 | 0.9206 | 0 / 94 |
| aligned | 0.0625 | +0.0312 ± 0.0074 | 0.9727 | 0 / 135 |
| reversed | 0.0625 | +0.0312 ± 0.0074 | 0.9727 | 0 / 135 |
| shuffled | 0.0625 | +0.0312 ± 0.0074 | 0.9727 | 0 / 135 |
| shifted | 0.0625 | +0.0312 ± 0.0074 | 0.9727 | 0 / 135 |
| modulation_disabled | 0.0312 | +0.0000 ± 0.0000 | 0.9206 | 0 / 94 |
| final_reward_only | 0.0000 | -0.0312 ± 0.0074 | 0.9534 | 0 / 120 |

Held-out feature occupancy 0.4926. Aligned gains by seed +0.0312, +0.0417, +0.0312, +0.0312, +0.0208.

### Krishnav1234/neurocuda-cnn-nmnist-snn

| Condition | AUROC | Gain vs baseline | Readout spikes/tick | Silent / saturated |
| --- | ---: | ---: | ---: | ---: |
| untrained | 0.0000 | +0.0000 ± 0.0000 | 0.2094 | 0 / 0 |
| aligned | 0.0000 | +0.0000 ± 0.0000 | 0.4729 | 0 / 9 |
| reversed | 0.0000 | +0.0000 ± 0.0000 | 0.6865 | 0 / 115 |
| shuffled | 0.0000 | +0.0000 ± 0.0000 | 0.6250 | 0 / 83 |
| shifted | 0.0000 | +0.0000 ± 0.0000 | 0.4734 | 0 / 10 |
| modulation_disabled | 0.0000 | +0.0000 ± 0.0000 | 0.2094 | 0 / 0 |
| final_reward_only | 0.0000 | +0.0000 ± 0.0000 | 0.2945 | 0 / 0 |

Held-out feature occupancy 0.1047. Aligned gains by seed +0.0000, +0.0000, +0.0000, +0.0000, +0.0000.

Both models' readouts fired more for digit 0, which also occupied more of
the input channels. Held-out occupancy by digit was 0.5876 and 0.3977 for
Synfire and 0.1614 and 0.0481 for NeuroCUDA. Synfire's small gain remained
far below chance in the specified score direction and was replicated by
reversed, shuffled and shifted rewards with identical aggregate spike counts.
NeuroCUDA's aligned reward raised firing and changed weights without changing
the class ranking. Across the five seeds mean aligned L1 weight movement was
6.0895 for Synfire and 0.2204 for NeuroCUDA. Modulation-disabled readouts
matched the untrained baseline on the reported metrics. These results do
not show reward-specific discrimination under this binary projection and plan.

Each Synfire run checked 229,376 pooled reference values and each NeuroCUDA
run checked 3,670,016. Two independent CPU generations and replay runs produced
identical trace, pin and JSONL bytes. Across 70 records in each replay
pair, all 71,680 frozen evaluation ticks preserved plasticity. Training RNG
markers matched between trained conditions of each model. RNG draws depend on
the active features and can differ across models even with identical seeds.

| Artifact | SHA-256 |
| --- | --- |
| Synfire trace | `77991ed4127d675b4de388632d57bc29ff2e2f6a4097a6c57a3670817a292686` |
| NeuroCUDA trace | `297c05b1106cc91d0a738cabccbb4707921d9b24cc7930a75299bafe2969ca6b` |
| Synfire replay JSONL | `3a206ec4bc3ba18e01899fc59f153e4eb78d195ee5b901c68ae321494c565b62` |
| NeuroCUDA replay JSONL | `b7c9b4e748c8bd224789332ab42e32490ed0e3c595e3f186c14fa291145b4f05` |

## Reproduce
Run the focused decoder checks with the Python environment below using
`python -B -m unittest discover -s experiments/nmnist`. The summarizer
validates each replay against its model-specific committed pin.

From the repository root on Linux with Python 3.12 and `uv`, use a fresh
scratch directory. The script checks the source catalogs and model artifacts
against the existing [LIM-1189 pins](../../fixtures/external/README.md), checks
the NeuroCUDA Python source tree and Hub checkpoint, and verifies every recording before inference.
The downloaded inputs and generated outputs stay outside the crate.

```bash
set -euo pipefail
repo=$PWD
scratch=$(mktemp -d)
git clone https://github.com/Limen-Neural/nir-rs "$scratch/nir-rs"
git -C "$scratch/nir-rs" checkout --detach f4a15858a152a1ade16ba3097208a462d8074dfb
git clone https://github.com/Krishnav1/neurocuda "$scratch/neurocuda"
git -C "$scratch/neurocuda" checkout --detach 7eee3d69e269f233c5c64b436580c837becf6709
model=https://huggingface.co/Krishnav1234/neurocuda-cnn-nmnist-snn
curl -fLsS "$model/resolve/1ee6ba2f500a4584ef05a77b44016beea2491879/pytorch_model.bin" \
  -o "$scratch/pytorch_model.bin"
dataset=https://huggingface.co/datasets/Blackrose900/N-MNIST
revision=e3258ce36600068ff896b6df5a177d20d38d5163
jq -r '.[].id' experiments/nmnist/samples.json | while IFS= read -r id; do
  curl -fLsS --retry 3 --create-dirs "$dataset/resolve/$revision/$id" -o "$scratch/events/$id"
done

uv venv --python 3.12 "$scratch/venv"
python="$scratch/venv/bin/python"
uv pip install --python "$python" --index https://download.pytorch.org/whl/cpu torch==2.9.1
uv pip install --python "$python" numpy==2.3.5 h5py==3.15.1 sinabs==3.1.2 \
  nir==1.0.4 nirtorch==2.0.2 snntorch==0.9.4

cargo build --release --locked --manifest-path experiments/Cargo.toml
for run in first second; do
  (cd "$scratch" && "$python" -B "$repo/experiments/nmnist/generate_traces.py")
  mv "$scratch/traces" "$scratch/$run"
  for model in synfire neurocuda; do
    experiments/target/release/offline-replay experiments/nmnist/plan.json \
      "$scratch/$run/$model.json" > "$scratch/$run/$model.jsonl"
  done
done
diff -r "$scratch/first" "$scratch/second"
sha256sum "$scratch/first/"*.jsonl
(cd "$scratch/first" && python3 "$repo/experiments/nmnist/summarize.py")
```
