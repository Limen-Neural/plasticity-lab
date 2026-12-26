# Migrate from plasticity-lab 0.3 to 0.4

This guide targets the 0.4.0 release candidate. Use the 0.3 dependency set for
registry builds until plasticity-lab 0.4.0 appears on [crates.io](https://crates.io/crates/plasticity-lab/versions).
To try the candidate locally, point the `plasticity-lab` dependency at a checkout
of the candidate and keep the sibling dependencies on crates.io.

| plasticity-lab | Neuromod requirement | Limbic Critic with `critic` | Minimum Rust for plasticity-lab |
| --- | --- | --- | --- |
| 0.3.0 | 0.7 | 0.3 | 1.99.0 |
| 0.4.0 candidate | 0.8 | 0.4 | 1.88.0 |

[The v0.3.0 release manifest](https://github.com/Limen-Neural/plasticity-lab/blob/v0.3.0/Cargo.toml) declares Rust 1.99.0. The 0.4.0 candidate lowers the minimum to 1.88.0.

Registry Neuromod 0.8.0 requires Rust 1.88.0. Limbic Critic 0.4.0 declares
Rust 1.85. The combined candidate still requires Rust 1.88.0 with `critic`
enabled. The repository pins Rust 1.100.1 for development.

## Update Cargo dependencies together

After publication, use these registry dependencies for scalar-reward training.

```toml
[dependencies]
plasticity-lab = "0.4.0"
neuromod = "0.8"
```

If your application constructs a critic or uses a critic vector directly, enable
the bridge and add Limbic Critic.

```toml
[dependencies]
plasticity-lab = { version = "0.4.0", features = ["critic"] }
neuromod = "0.8"
limbic-critic = "0.4"
```

If your application supplies an RNG for seeded training, add or update its direct `rand = "0.10"` dependency.

Update the direct Neuromod dependency wherever you pass a `SpikingNetwork` or
`NeuroModulators` into plasticity-lab. Types from Neuromod 0.7 and 0.8 are
distinct Rust types even when Cargo resolves both versions. The same applies
to critic types from Limbic Critic 0.3 and 0.4. Refresh your lockfile and use
`cargo tree -d` to find any remaining duplicate versions.

## Update exhaustive Neuromod struct literals

If a struct literal stops compiling, supply the new fields explicitly or
use struct update syntax to fill them from the type's defaults. For example,
`..RmStdpConfig::default()` keeps weight renormalization enabled, and
`..LifNeuron::new()` leaves pinning and absolute refractory behavior disabled.
Keep your existing explicit field values and consult the upstream list of
source changes for other affected types. [Neuromod 0.8.0 changelog](https://github.com/Limen-Neural/neuromod/blob/v0.8.0/CHANGELOG.md#080---2026-12-14)

## Migrate binary checkpoints before upgrading

If your application stores a Neuromod 0.7 `SpikingNetwork` in bincode or
postcard, decode the entire checkpoint with the original 0.7 dependency and
serialization settings. Export the network separately in a self-describing
format that round-trips every value in your checkpoint, including any
non-finite floats. JSON cannot represent non-finite floats. If you also
migrate application fields, verify that their types and values round-trip.
Keep the original checkpoint until you have loaded and validated the
converted state with Neuromod 0.8. Added serialized fields can cause 0.8 to reject the old bytes or read later fields
in an enclosing record at the wrong offsets. See the [Neuromod 0.8.0 changelog](https://github.com/Limen-Neural/neuromod/blob/v0.8.0/CHANGELOG.md#080---2026-12-14).

For seeded training, preserve the caller-owned RNG state at the checkpoint
position and restore it with a compatible RNG implementation. Verify replay
against your own fixture after upgrading.

## Update explicit critic vector construction

Replace Limbic Critic 0.3 struct literals with the 0.4 constructor. The
positional order is **dopamine, serotonin, acetylcholine, norepinephrine**.

```rust
use limbic_critic::ModulatorVector;
use plasticity_lab::bridge::to_neuromodulators;

let vector = ModulatorVector::new(0.7, 0.3, 0.55, 0.2);
let modulators = to_neuromodulators(&vector);
assert_eq!(modulators.acetylcholine, 0.55);
assert_eq!(modulators.norepinephrine, 0.2);
```

Add a trailing `..` to downstream `ModulatorVector` destructuring patterns,
for example `let ModulatorVector { dopamine, .. } = vector;`. You can also read
public fields directly, such as `vector.dopamine`.

If your code already receives vectors from a critic, pass them through the
bridge or use `train_step_from_critic` with the matching critic version.
For explicit Neuromod values, pass `(&mut network, &stimuli, &modulators)` to
`train_step_with_modulators`. For seeded steps, call `train_step_with_modulators_and_rng` with the RNG as the last argument.
Scalar-reward callers can keep using `train_step` and `run_session`.
Held-out evaluation still uses the frozen `eval_step*` and `run_eval*` APIs.

## Run the examples

From the candidate checkout, run the default observer and the critic session
with the locked dependency graph and minimum compiler.

```sh
cargo +1.88.0 run --locked --example jsonl_session_observer
cargo +1.88.0 run --locked --features critic --example critic_driven_session
```
