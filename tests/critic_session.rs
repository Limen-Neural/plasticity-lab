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
    frozen_readout, initial_network, next_pinned_vector, plasticity_bits,
};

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
    // pinned start through critic dopamine driving R-STDP.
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
fn train_step_from_critic_applies_the_converted_vector_and_steps() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = initial_network();
    let vector = ModulatorVector::new(0.4, 0.1, 0.5, 0.2);

    let spikes = trainer
        .train_step_from_critic(&mut network, &PINNED_TRACE[0], &vector)
        .expect("critic entry point step");

    assert!(spikes.iter().all(|&index| index < network.neurons.len()));
    assert_eq!(network.global_step, 1);
    assert!(
        (network.modulators.dopamine - 0.4).abs() < 1e-6,
        "entry point must install the converted dopamine"
    );
    assert!((network.modulators.serotonin - 0.1).abs() < 1e-6);
    assert!((network.modulators.acetylcholine - 0.5).abs() < 1e-6);
    assert!((network.modulators.norepinephrine - 0.2).abs() < 1e-6);

    // The entry point drives real plasticity, not just dynamics.
    let initial = initial_network();
    assert!(
        network
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(stepped, start)| stepped.weights != start.weights),
        "train_step_from_critic produced no weight updates"
    );
}

#[test]
fn frozen_evaluation_preserves_learned_plasticity_on_a_separate_instance() {
    let (trained, _, _) = critic_driven_session(SEED);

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
