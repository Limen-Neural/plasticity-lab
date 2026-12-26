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
mkdir -p /tmp/mnist
for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "/tmp/mnist/$file"
done
OPENBLAS_NUM_THREADS=1 python3 -B fixtures/external/mnist.py /path/to/nir-rs /tmp/mnist --check
```
