# Frozen NeuroCUDA MNIST readout (LIM-1198)

## Fixed before held-out replay

The question is whether delayed, label-aligned rewards improve ranking beyond
what the inputs, initialization or a different payout schedule already explain.
This is a descriptive experiment, not a test of NeuroCUDA's classifier.

- Use MNIST **t10k** only, not the 60k training set. For each of 0 vs 1 and
  3 vs 8 the second digit is positive. From zero-based index 5000 onward,
  take the first 112 examples of each digit in file order: 32 train, 16
  development, 64 held out per digit. The split is for the readout. No tuning
  or seed selection on either evaluation split. The pilot IDs and checkpoint
  training history aren't audited here; independence from them isn't assumed.
  [0-1.json](0-1.json) and [3-8.json](3-8.json) are the split manifests:
  each row has its `t10k-<index>`, split, binary label and 16 sparse ticks.
- Use the [pinned MLP conversion](../../fixtures/external/README.md) and the
  same `generate.py::mlp_spikes` CPU reference as the bar probe. Divide uint8
  pixels by 255 in float64, flatten 28×28 row-major, present the same vector
  on ticks 0–15. Apply fc1 → IF1 → fc2 → IF2 within each tick, biases included.
  Start voltages at zero per image, integrate resistance × current without leak,
  fire on ≥ threshold, reset firing units to zero. Keep all 256 IF2 channels;
  no fc3, backpropagation or extractor updates. Byte reproduction under this
  convention does not establish parity with the original Hub runtime.
- Use [protocol v1](../README.md) and [plan.json](plan.json), seeds 7, 19,
  42, 73 and 101. One pass in alternating negative/positive order by rank;
  separately reverse the entire training sequence, keeping evaluation fixed.
  Compare within pair, order and seed. Training ends each trace with quiet
  ticks 16–17 and payout at 18. Include aligned, reversed, modulation-disabled,
  one balanced permutation per seed (excluding aligned and reversed), shifted
  (tick 17), last-positive-only and untrained. The same seed reuses the shuffle
  stream across pairs and orders; these are not independent replicates.
- Rank by **higher** total readout spikes over the 16 held-out ticks, or total
  IF2 spikes for the raw baseline. ROC AUC is (positive wins + half the ties)
  / 4096 positive-negative comparisons. No sign flipping, threshold fitting,
  filtering of silent/saturated trials or pooling of pairs. Report each seed,
  total spikes by label and L1 weight change. Compare aligned AUC minus each
  control on matched rows. Record exact count-vector matches even if weights
  differ. High AUC alone is not evidence of learning. Cross-model inference
  and effect thresholds belong to LIM-1425.

## Regenerate traces (optional)

From the repository root, use the [nir-rs revision and Python dependencies](../../fixtures/external/README.md)
(Python 3.11 also works). Obtain the original LeCun, Cortes and Burges MNIST
files from the [CVDF mirror](https://github.com/cvdfoundation/mnist). The
[generator](../../fixtures/external/mnist.py) checks both compressed SHA-256s
and the NIR catalog and graph. Omit `--check` to regenerate.

```sh
(
  set -eu
  mnist_dir=$(mktemp -d)
  trap 'rm -rf "$mnist_dir"' EXIT
  for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "$mnist_dir/$file"
  done
  OPENBLAS_NUM_THREADS=1 python3 -B fixtures/external/mnist.py /path/to/nir-rs "$mnist_dir" --check
)
```

## Offline replay and results

The protocol and ID manifests were committed in `b7693e5809` before replay.
After [caching the locked crates](../README.md), run from the checkout root
with a POSIX shell and Python 3.11 (standard library only). No MNIST downloads or sibling
repositories are needed for replay.

```sh
cargo +1.88.0 build --locked --offline --release --manifest-path experiments/Cargo.toml
sh experiments/mnist/replay.sh
```

The command checks the decompressed [raw JSONL](replay.jsonl.gz) and
[per-seed CSV](scores.csv) byte for byte. Use `--write` to regenerate.
`gzip -dc experiments/mnist/replay.jsonl.gz` emits 140 unchanged
`plasticity-lab.replay.v1` records for LIM-1425 (SHA-256
`e8ad58a6c7ece9902f2c0fcb7e81bfcbece5743f9a6645cd44dc2ba831f959a0`).
Join by `pin.trace_sha256` → `trace_sha256`, seed and condition. The backward
pin hashes the temporary reordered trace. CSV `input_*` describes the IF2
baseline, `spikes_*` the readout; `_neg` and `_pos` are held-out totals, not
means. Weight change is over training. Frozen checks include development.

Mean held-out AUC across the five seeds (rounded to four decimals):

| Pair | Training order | Raw IF2 | Untrained | Disabled | Aligned | Reversed | Shuffled | Shifted | Final only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1 | forward | 0.0116 | 0.0350 | 0.0350 | 0.0347 | 0.0287 | 0.0330 | 0.0349 | 0.0463 |
| 0–1 | backward | 0.0116 | 0.0350 | 0.0350 | 0.0346 | 0.0289 | 0.0320 | 0.0346 | 0.0463 |
| 3–8 | forward | 0.3975 | 0.4172 | 0.4172 | 0.4648 | 0.4577 | 0.4614 | 0.4668 | 0.3984 |
| 3–8 | backward | 0.3975 | 0.4172 | 0.4172 | 0.4656 | 0.4566 | 0.4624 | 0.4659 | 0.3989 |

**No reliable positive ranking from aligned rewards.** Every aligned AUC
was below 0.5. On 0–1 the input counts already rank strongly in the opposite
direction (10,787 spikes for zeros vs 6,236 for ones); we did not invert the
score. Aligned beat shuffled slightly but not the untrained mean in either
order. On 3–8 the improvement over untrained was largely shared by shuffled
and reversed rewards. Shuffled matched all 128 aligned counts on seeds 7 and
42 forward and 7 and 19 backward despite different L1 changes. One shuffle
per seed is not a permutation test. These results do not establish that
label-aligned reward caused useful learning.

All 358,400 development and held-out ticks preserved plasticity bits. None
of 17,920 held-out trials was silent or saturated. Matching initialization,
input order and RNG markers checks replay, not learning.
