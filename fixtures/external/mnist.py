# SPDX-License-Identifier: MIT OR Apache-2.0
"""Extract frozen IF2 traces from the original MNIST test IDX files."""

import argparse
import gzip
import io
import json
from pathlib import Path

import h5py
import numpy as np

from generate import encode, mlp_spikes, sha256, verified_artifact

DEST = Path(__file__).resolve().parents[2] / "experiments" / "mnist"
SPLITS = ["train"] * 32 + ["development"] * 16 + ["held_out"] * 64


def idx(path, digest, offset, shape):
    data = path.read_bytes()
    if sha256(data) != digest:
        raise ValueError(f"MNIST checksum mismatch: {path}")
    return np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=offset).reshape(shape)


def extract(nodes, images, labels, pair):
    indices = [np.flatnonzero(labels[5000:] == digit) + 5000 for digit in pair]
    for rank, split in enumerate(SPLITS):
        for label, rows in enumerate(indices):
            index = rows[rank]
            spikes = mlp_spikes(nodes, images[index] / 255.0)
            yield {"id": f"t10k-{index}", "split": split, "label": label,
                   "spikes": [np.flatnonzero(row).tolist() for row in spikes]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nir_repo", type=Path)
    parser.add_argument("mnist", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    images = idx(args.mnist / "t10k-images-idx3-ubyte.gz",
                 "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
                 16, (10000, 28, 28))
    labels = idx(args.mnist / "t10k-labels-idx1-ubyte.gz",
                 "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
                 8, (10000,))
    pin = json.loads(Path(__file__).with_name("mlp.pin.json").read_bytes())
    data, _, model, revision, _ = verified_artifact(
        args.nir_repo / "tests/fixtures/huggingface", pin["artifact"]
    )
    if (model, revision, sha256(data)) != (pin["model"], pin["revision"], pin["artifact_sha256"]):
        raise ValueError("MLP pin mismatch")
    with h5py.File(io.BytesIO(data)) as graph:
        # Load the frozen parameters once, not on every tick of every image.
        nodes = graph["node/nodes"]
        params = {
            layer: {key: nodes[layer][key][()] for key in keys}
            for prefix, keys in [("fc", ("weight", "bias")), ("if", ("r", "v_threshold", "v_reset"))]
            for layer in (prefix + "1", prefix + "2")
        }
    for pair in [(0, 1), (3, 8)]:
        name = f"{pair[0]}-{pair[1]}"
        samples = extract(params, images, labels, pair)
        trace = b'{"channels":256,"samples":[\n' + b',\n'.join(
            encode(sample).rstrip() for sample in samples
        ) + b'\n]}\n'
        pin["preprocessing"] = f"mnist-t10k-v1/{name}"
        pin["trace_sha256"] = sha256(trace)
        for suffix, content in [(".json", trace), (".pin.json", encode(pin))]:
            path = DEST / (name + suffix)
            if args.check:
                if path.read_bytes() != content:
                    raise ValueError(f"fixture mismatch: {path}")
            else:
                path.write_bytes(content)
            print(path.name, sha256(content))


if __name__ == "__main__":
    main()
