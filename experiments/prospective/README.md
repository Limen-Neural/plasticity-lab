# Reproduce the LIM-1425 locked evaluation

The [frozen protocol](protocol.md) was pushed in `137ed3b` before feature
extraction or scoring. [Results](results.md) report the fresh evaluation.
The [retrospective comparison](../validity/README.md) remains a separate result.

From the repository root, build the replay binary with the repository's pinned
Rust toolchain. Prepare a scratch directory with the checkout and pinned
Python 3.12 packages specified by the [N-MNIST reproduction instructions](../nmnist/README.md).
Use their exact `nir-rs` and `neurocuda` revisions and checkpoint, plus the
two t10k files in the [MNIST instructions](../mnist/README.md). Place the
t10k files directly in scratch. The preparation step resolves both locked
N-MNIST test lists, downloads all selected events and verifies each checksum.

```bash
set -euo pipefail
repo=$PWD
scratch=/path/to/prepared/scratch
cargo build --release --locked --manifest-path experiments/Cargo.toml
(
  cd "$scratch"
  uv pip install --python venv/bin/python requests==2.34.2
  OPENBLAS_NUM_THREADS=1 venv/bin/python -B "$repo/experiments/prospective/prepare.py"
  sha256sum -c "$repo/experiments/prospective/inputs.sha256"
)
bash experiments/prospective/replay.sh "$scratch"
(
  cd "$scratch"
  sha256sum -c "$repo/experiments/prospective/replay.sha256"
  venv/bin/python -B "$repo/experiments/prospective/summarize.py"
)
```

The replay helper runs each condition set twice and compares raw JSONL bytes
before printing hashes of the deterministic gzip containers. Compressed
hashes are for gzip 1.12. Each scratch filename keys one benchmark and
training order. Permutation records retain the ordinary replay metadata,
plus the zero-based assignment index. The default two-argument replay
continues to emit the original seven conditions.
