# SPDX-License-Identifier: MIT OR Apache-2.0
"""Resolve and verify the frozen split, then generate traces and assignments in scratch."""

from importlib import import_module
import io
import itertools
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fixtures" / "external"))
fixture = import_module("generate")
mnist = import_module("mnist")
np = import_module("numpy")

EXPERIMENTS = ROOT / "experiments"
HUB = "https://huggingface.co"
DATASET = "Blackrose900/N-MNIST"
REVISION = "e3258ce36600068ff896b6df5a177d20d38d5163"


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def download(url):
    require(url.startswith(f"{HUB}/"), "unexpected download origin")
    for attempt in range(5):
        try:
            with urlopen(url, timeout=60) as response:  # nosec B310 - pinned HTTPS origin
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 4:
                raise


def check_split(samples, old, hashes):
    held = [row["id"] for row in samples if row["split"] == "held_out"]
    seen = {row["id"] for row in old}
    require(not seen.intersection(held), "fresh holdout overlaps prior split")
    training = [row["id"] for row in samples if row["split"] != "held_out"]
    require(not {hashes[id_] for id_ in held}.intersection(hashes[id_] for id_ in training),
            "held-out bytes duplicate a training or development example")


def save_trace(name, pin, samples):
    trace = fixture.encode({"channels": pin["channels"], "samples": samples})
    Path(f"{name}.json").write_bytes(trace)
    Path(f"{name}.pin.json").write_bytes(fixture.encode(
        pin | {"trace_sha256": fixture.sha256(trace)}
    ))


def synthetic():
    trace, pin = fixture.generate(Path("nir-rs/tests/fixtures/synfire"),
                                  "ifsynfire-0.1.0.nir", "neurons", fixture.synfire)
    samples = json.loads(trace)["samples"][:6]
    data, *_ = fixture.verified_artifact(Path("nir-rs/tests/fixtures/synfire"),
                                        "ifsynfire-0.1.0.nir")
    with mnist.h5py.File(io.BytesIO(data)) as graph:
        for onset in range(8, 12):
            samples.append({"id": f"probe-{onset}", "split": "held_out", "label": onset % 2,
                            "spikes": [np.flatnonzero(row).tolist() for row in
                                       fixture.synfire(graph["node/nodes"], onset)]})
    save_trace("ring", pin, samples)


def mnist_digits():
    images, labels = mnist.load_mnist(Path("."))
    pin, params = mnist.load_model(Path("nir-rs"))
    for pair in ((0, 1), (3, 8)):
        prepare_mnist_pair(pair, images, labels, pin, params)


def prepare_mnist_pair(pair, images, labels, pin, params):
    name = f"{pair[0]}-{pair[1]}"
    old = load(EXPERIMENTS / "mnist" / f"{name}.json")["samples"]
    samples = [row for row in old if row["split"] != "held_out"]
    samples.extend(mnist_holdout(pair, images, labels, params))
    hashes = {row["id"]: fixture.sha256(images[int(row["id"][5:])].tobytes())
              for row in samples}
    check_split(samples, old, hashes)
    save_trace(name, pin | {"preprocessing": f"lim-1425/{name}; pinned IF2"}, samples)


def mnist_holdout(pair, images, labels, params):
    indices = [np.flatnonzero(labels[5000:] == digit)[112:176] + 5000 for digit in pair]
    for rows in zip(*indices, strict=True):
        for label, index in enumerate(rows):
            spikes = fixture.mlp_spikes(params, images[index] / 255.0)
            yield {"id": f"t10k-{index}", "split": "held_out", "label": label,
                            "spikes": [np.flatnonzero(row).tolist() for row in spikes]}


def test_catalog(label):
    entries = json.loads(download(f"{HUB}/api/datasets/{DATASET}/tree/{REVISION}/Test/{label}"))
    return sorted((row for row in entries if row["path"].endswith(".bin")),
                  key=lambda row: row["path"])


def checked_test_slice(label, old):
    catalog = test_catalog(label)
    require(len(catalog) >= 48, "incomplete N-MNIST catalog")
    prior = [row["id"] for row in old
             if row["split"] == "held_out" and row["label"] == label]
    require([row["path"] for row in catalog[:24]] == prior,
            "N-MNIST catalog differs from published prefix")
    return catalog[24:48]


def event_samples():
    old = load(EXPERIMENTS / "nmnist" / "samples.json")
    catalogs = [checked_test_slice(label, old) for label in (0, 1)]
    samples = [row for row in old if row["split"] != "held_out"]
    for pair in zip(*catalogs, strict=True):
        for label, row in enumerate(pair):
            samples.append({"id": row["path"], "split": "held_out", "label": label,
                            "sha256": row["lfs"]["oid"]})
    check_split(samples, old, {row["id"]: row["sha256"] for row in samples})
    return samples


def fetch_event(sample):
    path = Path("events") / sample["id"]
    if not path.exists():
        raw = download(f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/{sample['id']}")
        require(fixture.sha256(raw) == sample["sha256"], f"digest mismatch: {sample['id']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def nmnist_digits():
    sys.path.insert(0, str(EXPERIMENTS / "nmnist"))
    events = import_module("generate_traces")

    samples = event_samples()
    Path("nmnist-samples.json").write_bytes(fixture.encode(samples))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch_event, samples))
    events.torch.set_num_threads(1)
    events.torch.use_deterministic_algorithms(True)
    with events.torch.inference_mode():
        for model in (True, False):
            events.generate(samples, model)


def reward_assignments(name, n):
    # Reproduce the protocol's statistical draws.
    rng = random.Random(14252026)  # nosec B311
    subsets = (itertools.combinations(range(n), n // 2) if name == "ring" else
               (rng.sample(range(n), n // 2) for _ in range(999)))
    return [signed_rewards(n, set(subset)) for subset in subsets]


def signed_rewards(n, positive):
    return [1 if i in positive else -1 for i in range(n)]


def prepare_orders(name, source, plan_path):
    samples = load(source)["samples"]
    train = [row for row in samples if row["split"] == "train"]
    evaluation = [row for row in samples if row["split"] != "train"]
    assignments = reward_assignments(name, len(train))
    for order in ("forward", "backward"):
        base = f"{name}-{order}"
        plan = load(plan_path)
        training = train
        rewards = assignments
        if order == "backward":
            training = train[::-1]
            rewards = [row[::-1] for row in assignments]
            if "reward_events" in plan:
                plan["reward_events"].reverse()
        save_trace(base, load(source.with_suffix(".pin.json")), training + evaluation)
        Path(f"{base}.plan.json").write_bytes(fixture.encode(plan))
        Path(f"{base}.assignments.json").write_bytes(fixture.encode(rewards))


def main():
    require(sys.version_info[:2] == (3, 12), "use Python 3.12 for the locked draw stream")
    synthetic()
    mnist_digits()
    nmnist_digits()
    for name, source, plan in (
        ("ring", "ring.json", "synfire"),
        ("0-1", "0-1.json", "mnist"),
        ("3-8", "3-8.json", "mnist"),
        ("nmnist-synfire", "traces/synfire.json", "nmnist"),
        ("nmnist-neurocuda", "traces/neurocuda.json", "nmnist"),
    ):
        prepare_orders(name, Path(source), EXPERIMENTS / plan / "plan.json")


if __name__ == "__main__":
    main()
