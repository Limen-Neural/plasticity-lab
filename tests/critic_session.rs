// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "critic")]

//! Critic-driven session regression coverage (LIM-1052).
//!
//! The fixture is a pinned, in-repo deterministic trace: a rotating
//! three-group stimulus pattern over six channels plus a pinned sequence of
//! critic observations. A real [`TDCritic`] converts those observations into
//! `ModulatorVector`s, the `critic` bridge maps them onto
//! `NeuroModulators`, and the resulting session is compared bitwise against
//! the explicit-modulator path from the same initial network state, stimulus
//! trace, and RNG stream. Frozen evaluation then verifies the learned
//! plasticity state on a separate network instance.
//!
//! Bitwise comparisons use the critic's *actual* vector values: `f32::tanh`
//! is platform libm and may differ in the last ulp across targets, so the
//! decimal baseline in `PINNED_VECTORS` is checked with a `1e-6` tolerance
//! instead (see the fixture module documentation). The pinned constants are
//! recorded in `docs/benchmarks/critic-driven-session.md`; revisit that
//! record before changing any of them.

#[path = "../examples/critic_driven_session/fixture.rs"]
mod fixture;

use limbic_critic::{ModulatorVector, TDCritic};
use plasticity_lab::{PlasticityTrainer, TrainingConfig};
use rand::{SeedableRng, rngs::StdRng};

use fixture::{
    ALPHA, PINNED_TRACE, PINNED_VECTORS, SEED, critic_driven_session, explicit_modulators,
    frozen_readout, initial_network, next_pinned_vector, plasticity_bits, precondition_eligibility,
    weight_bits, zero_dopamine_control_session,
};
use neuromod::SpikingNetwork;

#[test]
fn td_critic_reproduces_the_pinned_modulator_vectors() {
    let mut critic = TDCritic::new(ALPHA).expect("alpha in (0, 1]");

    for (tick, expected) in PINNED_VECTORS.iter().enumerate() {
        let vector = next_pinned_vector(&mut critic, tick);
        let channels = [
            ("dopamine", vector.dopamine),
            ("serotonin", vector.serotonin),
            ("acetylcholine", vector.acetylcholine),
            ("norepinephrine", vector.norepinephrine),
        ];
        for ((name, actual), &expected_value) in channels.iter().zip(expected) {
            assert!(
                (actual - expected_value).abs() < 1e-6,
                "tick {tick}: {name} = {actual}, pinned {expected_value}"
            );
        }
    }
}

#[test]
fn critic_driven_session_replays_bitwise_through_the_explicit_modulator_path() {
    let (critic_network, critic_spikes, vectors) = critic_driven_session(SEED);

    // Explicit path: the same critic vector values copied field-by-field
    // into `NeuroModulators` (bypassing the bridge), stepped from the same
    // initial state with the same RNG stream. Bitwise agreement shows the
    // seeded explicit-modulator API is deterministic and that the bridge
    // conversion is 1:1 — independent of platform `tanh` rounding.
    let mut explicit_network = initial_network();
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    for (tick, vector) in vectors.iter().enumerate() {
        let spikes = trainer
            .train_step_with_modulators_and_rng(
                &mut explicit_network,
                &PINNED_TRACE[tick],
                &explicit_modulators(vector),
                &mut rng,
            )
            .expect("explicit-modulator step");
        assert_eq!(
            spikes, critic_spikes[tick],
            "tick {tick}: spike indices diverged between critic and explicit paths"
        );
    }

    assert_eq!(
        plasticity_bits(&critic_network),
        plasticity_bits(&explicit_network),
        "networks must agree bitwise after the critic and explicit sessions"
    );

    // The sessions actually learned: weights and thresholds drifted from the
    // pinned start. With per-step renormalization disabled in the fixture,
    // a weight can only move through reward-modulated STDP
    // (`apply_stdp` requires dopamine above its rewarding threshold), so the
    // weight assertion is discriminative; the zero-dopamine control in
    // `critic_reward_not_renormalization_drives_the_weight_updates` proves it.
    let initial = initial_network();
    assert!(
        critic_network
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(trained, start)| trained.weights != start.weights),
        "critic-driven session produced no weight updates"
    );
    assert!(
        critic_network
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(trained, start)| trained.threshold != start.threshold),
        "critic-driven session produced no threshold drift"
    );
}

#[test]
fn critic_reward_not_renormalization_drives_the_weight_updates() {
    // Control: the same pinned trace, seed, and critic vectors with dopamine
    // forced to zero. The fixture disables per-step renormalization, so
    // `apply_stdp` never calls `apply_weight_delta` — every weight must stay
    // bit-identical to the pinned start.
    let control = zero_dopamine_control_session(SEED);
    assert_eq!(
        weight_bits(&control),
        weight_bits(&initial_network()),
        "zero-dopamine control moved a weight: normalization or another \
         non-reward path is mutating weights"
    );

    // Discriminated session: the full critic drive on the identical fixture.
    // Any weight difference is therefore attributable to critic dopamine
    // driving R-STDP, not to normalization.
    let (critic_network, ..) = critic_driven_session(SEED);
    let control_bits = weight_bits(&control);
    assert_ne!(
        weight_bits(&critic_network),
        control_bits,
        "critic dopamine produced no weight change beyond the control"
    );
    assert_eq!(
        weight_bits(&initial_network()),
        control_bits,
        "pinned start and control must share identical weights"
    );
}

/// Expected encoded input timestamps for `PINNED_TRACE[0]` after one step:
/// channels 0–1 carry the post-increment step counter, the rest stay unset.
fn expected_input_spike_times(network: &SpikingNetwork) -> Vec<i64> {
    let mut times = vec![-1; network.num_channels];
    times[..2].fill(network.global_step);
    times
}

#[test]
fn train_step_from_critic_encodes_the_supplied_stimulus() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = initial_network();
    precondition_eligibility(&mut network);
    let vector = ModulatorVector::new(0.4, 0.1, 0.5, 0.2);

    let spikes = trainer
        .train_step_from_critic(&mut network, &PINNED_TRACE[0], &vector)
        .expect("critic entry point step");

    // The supplied stimulus was actually consumed, in two distinct senses.
    // Input timestamps: `encode_input_spikes` samples one Bernoulli draw
    // per channel with `|stimulus| > 0.01` (spiking iff
    // `random_range(0.0..1.0) < |stimulus|`, always true at amplitude 1.0),
    // so channels 0–1 carry timestamps and zero channels are never drawn.
    // LIF output: firing follows the deterministic stimulus drive through
    // the weights (`integrate_lif_bank` never reads the sampled
    // timestamps), so exactly the two LIF neurons fire regardless of the
    // draws. A zeroed or dropped stimulus would produce an empty spike
    // list and unset timestamps, so both assertions fail.
    assert_eq!(spikes, vec![0, 1], "expected first-tick LIF spikes");
    assert_eq!(
        network.input_spike_times,
        expected_input_spike_times(&network),
        "stimulus was not encoded as supplied"
    );
    assert_eq!(network.global_step, 1);
    assert!(
        (network.modulators.dopamine - 0.4).abs() < 1e-6,
        "entry point must install the converted dopamine"
    );
    assert!((network.modulators.serotonin - 0.1).abs() < 1e-6);
    assert!((network.modulators.acetylcholine - 0.5).abs() < 1e-6);
    assert!((network.modulators.norepinephrine - 0.2).abs() < 1e-6);
}

#[test]
fn train_step_from_critic_matches_the_explicit_modulator_path_from_the_same_state() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = initial_network();
    precondition_eligibility(&mut network);
    let vector = ModulatorVector::new(0.4, 0.1, 0.5, 0.2);

    let spikes = trainer
        .train_step_from_critic(&mut network, &PINNED_TRACE[0], &vector)
        .expect("critic entry point step");

    // Explicit path from the same preconditioned state: the same converted
    // vector through the seeded explicit-modulator API must reproduce the
    // entry-point step bitwise — same spikes, same input encoding, same
    // plasticity — since the tick-0 outcome does not depend on the draw
    // outcomes.
    let mut explicit_network = initial_network();
    precondition_eligibility(&mut explicit_network);
    let explicit_spikes = trainer
        .train_step_with_modulators_and_rng(
            &mut explicit_network,
            &PINNED_TRACE[0],
            &explicit_modulators(&vector),
            &mut StdRng::seed_from_u64(SEED),
        )
        .expect("explicit-modulator step");
    assert_eq!(explicit_spikes, spikes, "explicit path spiked differently");
    assert_eq!(
        serde_json::to_string(&network).expect("entry-point snapshot"),
        serde_json::to_string(&explicit_network).expect("explicit snapshot"),
        "entry-point and explicit-modulator steps diverged from the same state"
    );

    // Weights moved (deterministically, via the preconditioned traces;
    // renormalization is disabled, so only dopamine-driven R-STDP can move
    // them).
    let initial = initial_network();
    assert_ne!(
        weight_bits(&network),
        weight_bits(&initial),
        "train_step_from_critic produced no weight updates"
    );
}

#[test]
fn frozen_evaluation_preserves_learned_plasticity_on_a_separate_instance() {
    let (trained, ..) = critic_driven_session(SEED);

    let summary = frozen_readout(&trained).expect("frozen evaluation");

    assert_eq!(summary.steps_processed, 4);
    assert!(summary.total_spikes > 0);

    // Sanity: the session genuinely changed plasticity relative to the pinned
    // start, so the preserved state is a learned one.
    assert_ne!(
        plasticity_bits(&trained),
        plasticity_bits(&initial_network()),
        "training must differ from the pinned initial state"
    );
}
