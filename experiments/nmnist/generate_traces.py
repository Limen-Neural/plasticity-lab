# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate paired real-event traces after checking the two native CPU references."""

import importlib
import io
import json
import math
import sys
from pathlib import Path

# These dependencies are installed only in the experiment environment.
h5py = importlib.import_module("h5py")
nir = importlib.import_module("nir")
np = importlib.import_module("numpy")
sinabs = importlib.import_module("sinabs")
torch = importlib.import_module("torch")
F = importlib.import_module("torch.nn.functional")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "fixtures" / "external"))
fixture = importlib.import_module("generate")
encode, sha256 = fixture.encode, fixture.sha256

NEUROCUDA_SOURCE_SHA = (
    "203692829b02d776fe292a9514f18fc4ca6176afd792e2cef7f4c0ad158e4a91"
)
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
            signal = pool_output(nodes[pool], signal, synfire)
    return signal


def pool_output(node, signal, synfire):
    size, stride, padding = (
        tuple(node[key][()]) for key in ("kernel_size", "stride", "padding")
    )
    pooled = F.avg_pool2d(signal, size, stride, padding)
    return pooled * math.prod(size) if synfire else pooled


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


def build_neurocuda():
    source = Path("neurocuda/neurocuda")
    digests = "".join(
        f"{file.relative_to(source).as_posix()}:{sha256(file.read_bytes())}\n"
        for file in sorted(source.rglob("*.py"))
    )
    if sha256(digests.encode()) != NEUROCUDA_SOURCE_SHA:
        raise ValueError("unexpected NeuroCUDA source files")
    checkpoint = Path("pytorch_model.bin").read_bytes()
    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("unexpected NeuroCUDA checkpoint")
    sys.path.insert(0, str(Path("neurocuda").resolve()))
    hub = importlib.import_module("neurocuda.hub")
    model = hub._build_model("neurocuda/cnn-nmnist-snn", "cpu").eval()
    model.load_state_dict(
        torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    )
    return model


def generate(samples, synfire):
    name, catalog, artifact, layer = (
        ("synfire", "synfire", "nmnistcnn-1.0.0.nir", "7")
        if synfire
        else ("neurocuda", "huggingface", "neurocuda_cnn_nmnist.nir", "pool3")
    )
    data, entry, model, revision, license_id = fixture.verified_artifact(
        Path("nir-rs") / "tests" / "fixtures" / catalog, artifact
    )
    rows, native_active, native_size = collect_samples(data, samples, synfire)
    trace = encode({"channels": 128, "samples": rows})
    pin = {
        "model": model,
        "revision": revision,
        "license": license_id,
        "nir_revision": fixture.REVISION,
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
    output = Path("traces")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.json").write_bytes(trace)
    (output / f"{name}.pin.json").write_bytes(encode(pin))
    print(
        f"{name} matched {native_size} pooled values, {native_active} active; {sha256(trace)}"
    )


def collect_samples(data, samples, synfire):
    native = None if synfire else build_neurocuda()
    rows = []
    active = size = 0
    with h5py.File(io.BytesIO(data)) as graph:
        nodes = graph["node/nodes"]
        for sample in samples:
            if synfire:
                native = sinabs.from_nir(
                    nir.read(io.BytesIO(data)), batch_size=1
                ).eval()
            row, pooled = checked_sample(nodes, native, sample, synfire)
            rows.append(row)
            active += int((pooled > 0).sum())
            size += pooled.numel()
    return rows, active, size


def checked_sample(nodes, native, sample, synfire):
    signal = verified_frames(sample)
    pooled = pooled_prefix(nodes, signal, synfire)
    check_pool(pooled, reference(native, signal, synfire), sample["id"], synfire)
    binary = (pooled if synfire else pooled[:, ::16]) > 0
    spikes = [row.flatten().nonzero().flatten().tolist() for row in binary]
    return {key: sample[key] for key in ("id", "split", "label")} | {
        "spikes": spikes
    }, pooled


def verified_frames(sample):
    sample_id = sample["id"]
    raw = (Path("events") / sample_id).read_bytes()
    if sha256(raw) != sample["sha256"]:
        raise ValueError(f"event checksum mismatch for {sample_id}")
    return frames(raw)


def check_pool(actual, expected, sample_id, synfire):
    shape = (TICKS, 8 if synfire else 128, 4, 4)
    if (actual.shape, expected.shape) != (shape, shape):
        raise ValueError(f"{sample_id}: unexpected native pool shape")
    if not torch.equal(actual > 0, expected > 0):
        raise ValueError(f"{sample_id}: native pool activity mismatch")
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    samples = json.loads((HERE / "samples.json").read_text())
    for synfire in (True, False):
        generate(samples, synfire)


if __name__ == "__main__":
    main()
