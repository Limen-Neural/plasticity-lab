# Seeded CPU sessions — provisional v0.4.0 baseline, 2026-12-28

[LIM-1628](https://linear.app/rpd-34/issue/LIM-1628) / [#10](https://github.com/Limen-Neural/plasticity-lab/issues/10).
The candidate used less median process CPU time in all four comparisons on this
cloud VM. Repeat on the final release SHA. This is not a GPU, desktop hardware,
source-model inference or learning-quality result.

## Results

Milliseconds per 4,000-step batch, median [Q1, Q3] over 20 samples per cell.
Quartiles use inclusive linear interpolation. Change is the ratio of unrounded
medians minus one. Spikes are **output events per batch**, identical across
versions and repeats, not the number of input events. Wins count pairs with
less CPU time for the candidate.

| Input | Phase | Spikes | Published 0.3.0 | Candidate 0.4.0 | Change | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic | Training | 15 | 29.409 [28.879, 31.452] | 22.193 [21.850, 22.526] | −24.54% | 19/20 |
| Synthetic | Frozen | 18,279 | 4.604 [4.507, 4.733] | 2.923 [2.890, 3.259] | −36.51% | 18/20 |
| Synfire | Training | 1,066 | 29.893 [29.174, 31.234] | 20.699 [20.017, 21.154] | −30.76% | 20/20 |
| Synfire | Frozen | 22,501 | 3.362 [3.284, 3.469] | 1.711 [1.688, 1.752] | −49.11% | 20/20 |

[Raw nanoseconds, steps and counts](release-cpu-v0.4.0-2026-12-28.csv) include
every warm-up and sample, including the three slower candidate runs. No
outliers removed. The middle halves do not overlap, but these are repeated
timings of one seed on one VM, not independent hardware or seed replications.
In particular, synthetic training was very sparse (15 of 64,000 possible
neuron-ticks); do not extrapolate it to dense training. Equal totals alone do
not establish identical spike timing or learned weights.

### Interpretation

These are **stack** changes, not an isolated speedup in Plasticity Lab.
The frozen wrapper in `src/evaluation.rs` did not change between the two
revisions. Neuromod 0.8 [computes the channel drive once per tick](https://github.com/Limen-Neural/neuromod/commit/f38642d52136852ed1ff7e863f88c342d95ce2a8)
instead of repeating the stimulus clamp and surprise calculation for each
of 16 neurons. It also [removes a per-step firing mask](https://github.com/Limen-Neural/neuromod/pull/197).
Both paths benefit from less shared work. Training also [reuses the eligibility
decay factor](https://github.com/Limen-Neural/neuromod/pull/198), but still
updates traces and renormalizes weights across 800 synapses per step. Frozen
steps skip that learning work. The absolute frozen difference was about
1.7 ms for either input, a larger percentage of the shorter Synfire batch.
These are plausible contributors, not measured per-change attribution.

## Run record

- Cloud KVM guest, AMD EPYC 9B45, 8 visible vCPUs, single-threaded consumers
  pinned to logical CPU 3. Debian 12, Linux 6.18.56, glibc 2.36, Python 3.11.2.
- Rust 1.100.1 (`20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5),
  Cargo 1.100.1 (`3acc79c0c`), `x86_64-unknown-linux-gnu`, release opt-level 3,
  LTO on, one codegen unit, no custom Rust flags. Default features; no critic.
- Independent workspaces and target directories, [same Rust source](../../experiments/release/main.rs).
  [Published lock](../../experiments/release/published/Cargo.lock): crates.io
  plasticity-lab 0.3.0 + neuromod 0.7.0. [Candidate lock](../../experiments/release/candidate/Cargo.lock):
  local plasticity-lab 0.4.0 at [`dc65dbd2b8792a591943460bf25af462efe2d485`](https://github.com/Limen-Neural/plasticity-lab/commit/dc65dbd2b8792a591943460bf25af462efe2d485)
  + crates.io neuromod 0.8.0. All other locked packages match, including rand 0.10.5.
- The [driver](../../experiments/release/run.sh) builds both before sampling.
  Each pair runs one fresh process per version sequentially, published first
  on odd pairs and candidate first on even pairs. Each process runs synthetic
  then Synfire, one discarded warm-up and one measured train/frozen pass per
  workload. Every pass starts from a fresh deterministic network.
- `cpu_time::ProcessTime` measures process CPU, not wall time. Separate clocks
  surround `run_session_with_rng` and `run_eval_with_rng` including batch
  admission, internal summaries and a result/state optimization barrier.
  Compilation, loading, hashing, input expansion, initialization, checks and
  output are outside the clocks. Training checks finite, nonzero aggregate
  weight movement. Frozen evaluation continues from the trained state with
  default modulators; weights, thresholds, decay rates and eligibility values
  must match bitwise before and after the batch.

## Fixed inputs

Both use 16 LIF neurons, no Izhikevich neurons and 50 channels. Initial and
base thresholds 0.4, weights uniform in `[0.01, 0.07)` from `StdRng` seed 19.
Default trainer and learning settings. Each phase starts its own `StdRng`
seed 42. One continuous batch per phase, no readout resets between probes.

- Synthetic: `StdRng` seed 7, dense uniform `[0, 0.3)` stimuli, first 4,000
  vectors for training with alternating −1/+1 rewards, next 4,000 held out.
- External: [pabogdan/ifsynfire 0.1.0 pin](../../fixtures/external/synfire.pin.json),
  BSD-3-Clause, [discrete NIR probe convention](../../fixtures/external/README.md).
  The harness checks the committed 50-channel spike JSON against SHA-256
  `9ac98fb5d6229b1db733041022946e50edf7d43f2e507e84b62a11ee4553735f`.
  Replay binary events including quiet ticks, in file order. Cycle probes 0–3
  50 times (37,000 input events); reward `2 × label − 1` on each probe's last
  tick, zero otherwise. Cycle held-out probes 6–7 100 times (27,000 input
  events). Exclude development probes. This times a readout of derived spikes
  from synthetic stimulation, not execution or validation of the source model.

## Reproduce

From the checkout containing the harness, use the recorded candidate source
(`src/` and root `Cargo.toml`) to repeat this comparison. For a new candidate,
record its SHA separately; a path dependency's lock entry does not pin source.
Use an available logical CPU and a new output filename. Only the initial Cargo
fetch needs registry access. The [summary](../../experiments/release/summarize.py)
requires positive integer `cpu_ns` values for every sample and warm-up before
printing results. It rejects mismatched step or spike counts rather than
comparing unequal work.
The [original run](https://github.com/Limen-Neural/plasticity-lab/tree/98eb3ab5bfa76c3e3167300237dfc7ad9177868e/experiments/release)
predates the split between the shell driver and CSV analysis.

```sh
for version in published candidate; do
  cargo fetch --locked --manifest-path experiments/release/$version/Cargo.toml
done
CARGO_NET_OFFLINE=true taskset -c 3 bash experiments/release/run.sh > /tmp/release-cpu.csv
python3 experiments/release/summarize.py < /tmp/release-cpu.csv
# Recompute this baseline without compiling or rerunning either consumer:
python3 experiments/release/summarize.py < docs/benchmarks/release-cpu-v0.4.0-2026-12-28.csv
```
