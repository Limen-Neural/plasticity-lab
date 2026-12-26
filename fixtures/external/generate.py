# SPDX-License-Identifier: MIT OR Apache-2.0
"""Reproduce checkout-only CPU spike probes from nir-rs Git objects."""

import argparse
import hashlib
import io
import json
import tomllib
from pathlib import Path

import h5py
import numpy as np

REVISION = "f4a15858a152a1ade16ba3097208a462d8074dfb"
SPLITS = ["train"] * 4 + ["development"] * 2 + ["held_out"] * 2


CATALOGS = {
    "synfire": "3a6a3b3a32615f682b8805c7fd44d904348f345987818ce2c6c44d860944f78a",
    "huggingface": "93a4d2f7674408da02d2332c0f055119963358be5cfd521f7a25b8421ef302f2",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fire(node, voltage, current):
    voltage += node["r"][()] * current
    fired = voltage >= node["v_threshold"][()]
    reset = node["v_reset"][()] if "v_reset" in node else 0.0
    voltage[:] = np.where(fired, reset, voltage)
    return fired.astype(np.float64)


def synfire(nodes, sample):
    voltage = np.zeros(50)
    previous = np.zeros(50)
    pulse = np.zeros(50)
    pulse[:10] = 1
    for tick in range(20):
        current = nodes["recurrent_synapses/weight"][()] @ previous
        if tick == sample:
            current += nodes["synapses/weight"][()] @ pulse
        previous = fire(nodes["neurons"], voltage, current)
        start = 10 * ((tick - sample) % 5)
        expected = [] if tick < sample else list(range(start, start + 10))
        if np.flatnonzero(previous).tolist() != expected:
            raise ValueError("unexpected Synfire phase")
        yield previous


def mlp(nodes, sample):
    image = np.zeros((28, 28))
    column = 4 + (sample // 2) + 14 * (sample % 2)
    image[4:24, column:column + 3] = 1
    return mlp_spikes(nodes, image)


def mlp_spikes(nodes, image):
    voltage = [np.zeros(256), np.zeros(256)]
    for _ in range(16):
        signal = image.ravel()
        for layer, state in enumerate(voltage, 1):
            affine = nodes[f"fc{layer}"]
            current = affine["weight"][()] @ signal + affine["bias"][()]
            signal = fire(nodes[f"if{layer}"], state, current)
        yield signal


def first_conv(nodes, sample):
    # Both CNN probes stop before pooling. Both use the same two-polarity input.
    conv, neuron = ("0", "1") if "0" in nodes else ("conv1", "if1")
    layer = nodes[conv]
    weight = layer["weight"][()]
    bias = layer["bias"][()][:, None, None]
    stride = int(layer["stride"][0])
    padding = int(layer["padding"][0])
    voltage = np.zeros(nodes[f"{neuron}/r"].shape)
    for tick in range(4):
        events = np.zeros((2, 34, 34))
        column = 6 + sample // 2 + 14 * (sample % 2)
        events[tick % 2, 8:24, column:column + 3] = 1
        padded = np.pad(events, ((0, 0), (padding, padding), (padding, padding)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5), axis=(1, 2))
        current = np.einsum("cxyij,ocij->oxy", windows[:, ::stride, ::stride], weight)
        yield fire(nodes[neuron], voltage, current + bias)


def encode(value):
    return (json.dumps(value, separators=(",", ":")) + "\n").encode("ascii")


def verified_artifact(folder, filename):
    directory = folder.name
    source = (folder / "MANIFEST.toml").read_bytes().replace(b"\r\n", b"\n")
    if sha256(source) != CATALOGS[directory]:
        raise ValueError(f"expected {directory} catalog from {REVISION}")
    catalog = tomllib.loads(source.decode())
    entry = next(item for item in catalog["fixture"] if item["file"] == filename)
    data = (folder / filename).read_bytes()
    if sha256(data) != entry["sha256"]:
        raise ValueError(f"artifact checksum mismatch for {filename}")
    if directory == "synfire":
        model, revision = entry["synfire_model"], entry["synfire_version"]
        license_id = entry["license"]
    else:
        model, revision = entry["hf_repo"], entry["hf_revision"]
        license_id = catalog["license"]
    return data, entry, model, revision, license_id


def generate(folder, filename, layer, reference):
    data, entry, model, revision, license_id = verified_artifact(folder, filename)
    samples = []
    with h5py.File(io.BytesIO(data)) as graph:
        nodes = graph["node/nodes"]
        shape = nodes[f"{layer}/r"].shape
        channels = nodes[f"{layer}/r"].size
        for index, split in enumerate(SPLITS):
            spikes = [np.flatnonzero(row).tolist() for row in reference(nodes, index)]
            samples.append({"id": f"probe-{index}", "split": split, "label": index % 2, "spikes": spikes})
    trace = encode({"channels": channels, "samples": samples})
    manifest = {
        "model": model,
        "revision": revision,
        "license": license_id,
        "nir_revision": REVISION,
        "artifact": filename,
        "artifact_sha256": entry["sha256"],
        "layer": layer,
        "shape": shape,
        "channels": channels,
        "ticks": len(samples[0]["spikes"]),
        "timestep": "one discrete update",
        "reset": "zero per sample and on spike",
        "preprocessing": "synthetic-v1/" + reference.__name__,
        "trace_sha256": sha256(trace),
    }
    return trace, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nir_repo", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = {}
    for name, directory, filename, layer, reference in [
        ("synfire", "synfire", "ifsynfire-0.1.0.nir", "neurons", synfire),
        ("mlp", "huggingface", "neurocuda_mlp_mnist.nir", "if2", mlp),
        ("synfire-cnn", "synfire", "nmnistcnn-1.0.0.nir", "1", first_conv),
        ("neurocuda-cnn", "huggingface", "neurocuda_cnn_nmnist.nir", "if1", first_conv),
    ]:
        trace, manifest = generate(
            args.nir_repo / "tests" / "fixtures" / directory, filename, layer, reference
        )
        files[f"{name}.json"] = trace
        files[f"{name}.pin.json"] = (json.dumps(manifest, indent=2) + "\n").encode("ascii")
    for filename, data in files.items():
        path = Path(__file__).with_name(filename)
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(f"fixture mismatch for {filename}")
        else:
            path.write_bytes(data)
        print(filename, sha256(data))


if __name__ == "__main__":
    main()
