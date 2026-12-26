# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate paired real-event traces after checking the two native CPU references."""

import argparse
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import nir
import numpy as np
import sinabs
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "fixtures" / "external"))
from generate import REVISION, encode, sha256, verified_artifact

NEUROCUDA_SOURCE = "7eee3d69e269f233c5c64b436580c837becf6709"
CHECKPOINT_SHA = "e15cb6123ecfdacdb2946d1debb5b92ac83ce1a803a95deb6d8c15fee3d73377"
TICKS = 16
BIN_US = 20_000


def frames(data):
    fields = np.frombuffer(data, np.uint8).reshape(-1, 5).astype(np.int32)
    x, y, high, mid, low = fields.T
    overflow = y == 240
    time = ((high & 127) << 16) | (mid << 8) | low
    time += np.cumsum(overflow) * 8192
    valid = ~overflow
    if np.any((x[valid] >= 34) | (y[valid] >= 34)):
        raise ValueError("event outside the N-MNIST sensor")
    keep = valid & (time < TICKS * BIN_US)
    result = np.zeros((TICKS, 2, 34, 34), dtype=np.float32)
    np.add.at(result, (time[keep] // BIN_US, high[keep] >> 7, y[keep], x[keep]), 1)
    return torch.from_numpy(result)


def tensor(node, key):
    return torch.from_numpy(node[key][()]).float()


def conv(node, signal):
    return F.conv2d(
        signal,
        tensor(node, "weight"),
        tensor(node, "bias"),
        tuple(node["stride"][()]),
        tuple(node["padding"][()]),
        tuple(node["dilation"][()]),
        int(node["groups"][()]),
    )


def integrate(current, threshold, synfire):
    voltage = torch.zeros_like(current[0])
    if not synfire:
        voltage += threshold * 0.5
    outputs = []
    for tick in current:
        voltage = voltage + tick
        if synfire:
            spikes = (voltage / threshold).floor().clamp_min(0)
            voltage = torch.maximum(voltage - spikes * threshold, -threshold)
            outputs.append(spikes)
        else:
            spikes = (voltage >= threshold) * threshold
            voltage = voltage - spikes
            outputs.append(spikes)
    return torch.stack(outputs)


def pooled_prefix(nodes, signal, synfire):
    stages = (
        [("0", "1", None), ("2", "3", "4"), ("5", "6", "7")]
        if synfire
        else [
            ("conv1", "if1", "pool1"),
            ("conv2", "if2", "pool2"),
            ("conv3", "if3", "pool3"),
        ]
    )
    for convolution, neuron, pool in stages:
        if not torch.all(tensor(nodes[neuron], "r") == 1):
            raise ValueError(f"unsupported resistance in {neuron}")
        signal = integrate(
            conv(nodes[convolution], signal),
            tensor(nodes[neuron], "v_threshold"),
            synfire,
        )
        if pool is not None:
            node = nodes[pool]
            size, stride, padding = (
                tuple(node[key][()]) for key in ("kernel_size", "stride", "padding")
            )
            signal = F.avg_pool2d(signal, size, stride, padding)
            if synfire:
                signal = signal * math.prod(size)
    return signal


def reference(model, signal, synfire):
    layer = model.get_submodule("7" if synfire else "pool3")
    outputs = []
    hook = layer.register_forward_hook(
        lambda _module, _args, value: outputs.append(value)
    )
    try:
        if synfire:
            model(signal)
        else:
            for module in (model.act1, model.act2, model.act3):
                module.reset()
            for frame in signal:
                model(frame.unsqueeze(0))
    finally:
        hook.remove()
    return torch.cat(outputs)


def build_neurocuda(source, checkpoint):
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    )
    if revision.strip() != NEUROCUDA_SOURCE:
        raise ValueError("unexpected NeuroCUDA source revision")
    if sha256(checkpoint.read_bytes()) != CHECKPOINT_SHA:
        raise ValueError("unexpected NeuroCUDA checkpoint")
    sys.path.insert(0, str(source.resolve()))
    from neurocuda.hub import _build_model

    model = _build_model("neurocuda/cnn-nmnist-snn", "cpu").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def generate(args, samples, synfire):
    name, catalog, artifact, layer = (
        ("synfire", "synfire", "nmnistcnn-1.0.0.nir", "7")
        if synfire
        else ("neurocuda", "huggingface", "neurocuda_cnn_nmnist.nir", "pool3")
    )
    data, entry, model, revision, license_id = verified_artifact(
        args.nir_repo / "tests" / "fixtures" / catalog, artifact
    )
    native = (
        build_neurocuda(args.neurocuda_repo, args.checkpoint) if not synfire else None
    )
    rows = []
    native_active = 0
    native_size = 0
    with h5py.File(io.BytesIO(data)) as graph:
        nodes = graph["node/nodes"]
        for sample in samples:
            if synfire:
                native = sinabs.from_nir(
                    nir.read(io.BytesIO(data)), batch_size=1
                ).eval()
            sample_id = sample["id"]
            raw = (args.events / sample_id).read_bytes()
            if sha256(raw) != sample["sha256"]:
                raise ValueError(f"event checksum mismatch for {sample_id}")
            signal = frames(raw)
            actual = pooled_prefix(nodes, signal, synfire)
            expected = reference(native, signal, synfire)
            shape = (TICKS, 8 if synfire else 128, 4, 4)
            if actual.shape != shape or expected.shape != shape:
                raise ValueError(f"{name} {sample_id}: unexpected native pool shape")
            if not torch.equal(actual > 0, expected > 0):
                raise ValueError(f"{name} {sample_id}: native pool activity mismatch")
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            native_active += int((actual > 0).sum())
            native_size += actual.numel()
            binary = (actual if synfire else actual[:, ::16]) > 0
            spikes = [row.flatten().nonzero().flatten().tolist() for row in binary]
            rows.append(
                {key: sample[key] for key in ("id", "split", "label")}
                | {"spikes": spikes}
            )
    trace = encode({"channels": 128, "samples": rows})
    pin = {
        "model": model,
        "revision": revision,
        "license": license_id,
        "nir_revision": REVISION,
        "artifact": artifact,
        "artifact_sha256": entry["sha256"],
        "layer": layer,
        "shape": [8, 4, 4],
        "channels": 128,
        "ticks": TICKS,
        "timestep": "20000 us event bin / one CPU inference step",
        "reset": "fresh sample; subtractive spike reset",
        "preprocessing": f"lim-1193-v1/{name}; see experiments/nmnist/README.md",
        "trace_sha256": sha256(trace),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{name}.json").write_bytes(trace)
    (args.output / f"{name}.pin.json").write_bytes(encode(pin))
    print(
        f"{name} matched {native_size} pooled values, {native_active} active; {sha256(trace)}"
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nir_repo", "neurocuda_repo", "checkpoint", "events", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    samples = json.loads((HERE / "samples.json").read_text())
    for synfire in (True, False):
        generate(args, samples, synfire)


if __name__ == "__main__":
    main()
