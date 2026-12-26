# Spikenaut recurrent trace smoke replay

This checkout-only fixture covers the first slice of [LIM-1189](https://linear.app/rpd-34/issue/LIM-1189).
It tests Plasticity Lab's frozen evaluation on a sequence of external hidden spikes.
The source is the unpromoted exp-026 recurrent research variant. The test does
not exercise the shipped exp-025 bank, reproduce Spikenaut dynamics in Rust,
measure a learning effect, or qualify the downstream experiments.

## Provenance

- Repository revision `b9da69fe32bcb822190464a7769799590def8099`, as specified in
  LIM-1189. [Source bundle](https://github.com/rmems/Spikenaut-SNN/tree/b9da69fe32bcb822190464a7769799590def8099/dataset/merged_v2_rec_v1)
- Model-bank schema 1, entry `merged_v2_rec_v1`, numeric format `q8.8-fixed-point`.
  Feature map `spikenaut.feature-map.live-exp-025.v1` and output contract
  `spikenaut.output-contract.supervisor-v3.rm-1150`.
- The pinned repository declares MIT OR Apache-2.0. The retained fixture is
  a projection of hidden spike indices from its committed synthetic method
  input. It contains no source weights, readout scores, or training rows.
  [Source license declaration](https://github.com/rmems/Spikenaut-SNN/blob/b9da69fe32bcb822190464a7769799590def8099/README.md#license)
- All seven files listed in the pinned `bundle_digests.json` matched their
  SHA-256 values. The bundle files stay in the source checkout.

| File or artifact | SHA-256 |
| --- | --- |
| `bundle_digests.json` | `f243ba2a92d693582bc3ff21231ff95668ee3ec37310d001ba6f17fcc5f9e26a` |
| `model_bank.json` | `b0312805a1a1644c8083dc496f6ec1698a3f4d81e5be722ab6470127b77f6010` |
| `snn_model.json` | `3f33923f881bc9d8c9f2ad92e234d9233685720e425dfa2c3a6db491bd46d51b` |
| Projected training input digest from the bank manifest | `b1e601077100aabcc24021bcf86b8eeabbd9f5c1140623cdbc4ea08d946372da` |
| Synthetic method input `tools/fixtures/replay_frozen/telemetry.jsonl` | `f504e3f2c05d557dc3fac2bfb69f2f67f2140ba6d9ddda01e0c5ffe307c2cb5d` |
| [hidden-spikes.json](hidden-spikes.json) | `256963574955561d8b16d88569926ccfcf1c0419dfac47cc5f31f96e432a2c64` |

## Regenerate with the pinned Spikenaut checkout

Run from the root of the pinned Spikenaut-SNN checkout with Python 3.12
(verified with 3.12.3). The reference applies
frozen min-max preprocessing in file order, with `encode-zero` for missing
values, `k=4`, and inhibitory drive `0.05`. Each row advances one reference
tick on the model's nominal 1 ms grid. The synthetic rows have no observed
timestamps. Membrane state and previous-spike feedback reset together at each
episode boundary. Keep the five ticks of synthetic episode `gpu-000001`
(source lines 1–5, replay ticks 0–4), including its empty first tick.
Each retained list holds the zero-based indices of the 16 hidden units that
fired after winner selection.

```sh
python3 tools/verify_model_bank.py dataset/merged_v2_rec_v1/model_bank.json --select merged_v2_rec_v1
python3 tools/replay_frozen.py --bank-manifest dataset/merged_v2_rec_v1/model_bank.json --model-id merged_v2_rec_v1 --jsonl tools/fixtures/replay_frozen/telemetry.jsonl --split all --k 4 --i-drive 0.05 --missing-policy encode-zero --out-dir replay_out
```

Then run the following Python from the same directory and compare the digest
with the table. The projection uses LF line endings.

```python
import hashlib
import json
from pathlib import Path

bundle = Path("dataset/merged_v2_rec_v1")
for name, expected in json.loads((bundle / "bundle_digests.json").read_text()).items():
    actual = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
    if f"sha256:{actual}" != expected:
        raise ValueError(f"Bundle digest mismatch for {name}")

rows = [json.loads(line) for line in Path("replay_out/trace.jsonl").read_text().splitlines()]
spikes = [row["spikes"] for row in rows if row["session"] == "gpu-000001"]
data = ("[\n  " + ",\n  ".join(map(json.dumps, spikes)) + "\n]\n").encode("ascii")
Path("replay_out/hidden-spikes.json").write_bytes(data)
print(hashlib.sha256(data).hexdigest())
```

Once the regenerated digest matches the table, copy
`replay_out/hidden-spikes.json` to `fixtures/spikenaut/hidden-spikes.json`
in the Plasticity Lab checkout. Verify the copied file's SHA-256 against
the same table entry, then run the smoke test below.

## Run from Plasticity Lab

With Rust 1.88.0 installed and the locked dependencies cached, run:

```sh
cargo +1.88.0 test --locked --offline --test spikenaut_frozen_replay
cargo +1.88.0 package --locked --offline --list
```

The Rust test needs only this checkout. Each hidden spike becomes unit input
on its corresponding channel. Two fixed readouts observe channels 12 and 13.
Two fresh runs with seed 42 must each emit `[], [0], [1], [0], [1]`.
Every tick must advance the runtime clock and preserve the initial plasticity
bits, and both runs must end in identical runtime state.

The archive list should omit `fixtures/spikenaut/` and
`tests/spikenaut_frozen_replay.rs`. The harness and data are checkout-only.
[LIM-1207](https://linear.app/rpd-34/issue/LIM-1207) tracks the broader archive check.
