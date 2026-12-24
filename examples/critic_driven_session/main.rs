// SPDX-License-Identifier: MIT OR Apache-2.0

//! Critic-driven training session over a pinned deterministic trace (LIM-1052).
//!
//! A real `TDCritic` converts a pinned sequence of observations into
//! `ModulatorVector`s, the `critic` bridge maps them onto
//! `neuromod::NeuroModulators`, and [`PlasticityTrainer`] drives a training
//! session with them:
//!
//! 1. the seeded explicit-modulator path (`train_step_with_modulators_and_rng`)
//!    replays the same session from the same initial state, RNG stream, and
//!    converted modulator values, and must agree bitwise;
//! 2. the pinned decimal vector baseline is checked against the live critic
//!    within `1e-6` (platform `tanh` may differ in the last ulp);
//! 3. the `train_step_from_critic` entry point steps with a deterministic
//!    critic vector; its spike sampling comes from neuromod's thread-local
//!    RNG, so the plasticity proof is made deterministic by preconditioned
//!    eligibility traces;
//! 4. frozen evaluation (`run_eval_with_rng`) runs on a separate network
//!    instance and must preserve the learned plasticity state bit-for-bit.
//!
//! Run with: `cargo run --locked --all-features --example critic_driven_session`
//!
//! The pinned constants live in `fixture.rs` (shared with the regression
//! tests) and are recorded in `docs/benchmarks/critic-driven-session.md`.

use std::error::Error;

use limbic_critic::TDCritic;
use neuromod::SpikingNetwork;
use plasticity_lab::{PlasticityTrainer, TrainingConfig, to_neuromodulators};
use rand::{SeedableRng, rngs::StdRng};

mod fixture;

use fixture::{
    ALPHA, OBJECTIVES, PINNED_TRACE, PINNED_VECTORS, PinnedObservation, SEED,
    critic_driven_session, explicit_modulators, frozen_readout, initial_network, plasticity_bits,
    precondition_eligibility,
};

fn main() -> Result<(), Box<dyn Error>> {
    let (trained, vectors) = critic_session_report();
    assert_learning(&trained);
    replay_through_explicit_modulators(&trained, &vectors)?;
    entry_point_demo()?;
    let summary = frozen_readout(&trained)?;
    println!(
        "frozen evaluation: steps={}, total_spikes={}, plasticity preserved",
        summary.steps_processed, summary.total_spikes
    );
    println!("initial weights: {:?}", weights_of(&initial_network()));
    println!("final weights:   {:?}", weights_of(&trained));
    Ok(())
}

/// Runs the critic-driven session and prints the per-tick modulators and
/// spike indices.
fn critic_session_report() -> (SpikingNetwork, Vec<limbic_critic::ModulatorVector>) {
    let (network, spikes_per_tick, vectors) = critic_driven_session(SEED);
    println!("tick | dopamine   ach        spikes");
    for (tick, vector) in vectors.iter().enumerate() {
        let modulators = to_neuromodulators(vector);
        println!(
            "{tick:>4} | {:+.8} {:+.8} {:?}",
            modulators.dopamine, modulators.acetylcholine, spikes_per_tick[tick]
        );
    }
    (network, vectors)
}

/// The session must actually learn: weights and thresholds drift from the
/// pinned start. The fixture disables per-step renormalization, so a weight
/// can only move through reward-modulated STDP — the drift is attributable
/// to critic dopamine, not normalization.
fn assert_learning(trained: &SpikingNetwork) {
    let initial = initial_network();
    assert!(
        trained
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(trained, start)| trained.weights != start.weights),
        "critic-driven session produced no weight updates"
    );
    assert!(
        trained
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(trained, start)| trained.threshold != start.threshold),
        "critic-driven session produced no threshold drift"
    );
}

/// Replays the session through the explicit-modulator path: the same critic
/// vectors copied field-by-field into `NeuroModulators` (bypassing the
/// bridge), the same initial state and RNG stream. Bitwise agreement shows
/// the seeded path is deterministic and the bridge conversion is 1:1. The
/// pinned decimal baseline is then checked against the live critic within
/// `1e-6`.
fn replay_through_explicit_modulators(
    trained: &SpikingNetwork,
    vectors: &[limbic_critic::ModulatorVector],
) -> Result<(), Box<dyn Error>> {
    let mut replay = initial_network();
    let mut rng = StdRng::seed_from_u64(SEED); // NOSONAR: constant seed is the point — deterministic replay fixture
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    for (tick, vector) in vectors.iter().enumerate() {
        trainer.train_step_with_modulators_and_rng(
            &mut replay,
            &PINNED_TRACE[tick],
            &explicit_modulators(vector),
            &mut rng,
        )?;
    }
    assert_eq!(
        plasticity_bits(trained),
        plasticity_bits(&replay),
        "critic and explicit-modulator sessions diverged"
    );
    println!("critic path == explicit-modulator path (bitwise)");

    for (tick, vector) in vectors.iter().enumerate() {
        let [dopamine, serotonin, acetylcholine, norepinephrine] = PINNED_VECTORS[tick];
        assert!(
            (vector.dopamine - dopamine).abs() < 1e-6
                && (vector.serotonin - serotonin).abs() < 1e-6
                && (vector.acetylcholine - acetylcholine).abs() < 1e-6
                && (vector.norepinephrine - norepinephrine).abs() < 1e-6,
            "tick {tick}: live critic drifted from the pinned baseline"
        );
    }
    println!("pinned vector baseline within 1e-6 of the live critic");
    Ok(())
}

/// One step through `train_step_from_critic` with deterministic input: a
/// fresh critic advanced to tick 2, so the vector is the pinned one (the
/// session critic has already consumed the whole trace). The printed
/// indices are the LIF output spikes, which follow the deterministic
/// stimulus drive through the weights; neuromod's thread-local RNG only
/// samples the encoded input timestamps that STDP consumes, which are not
/// part of the printed output. The weight-drift proof below is made
/// deterministic by preconditioned eligibility traces (nonzero before the
/// step, converted under dopamine by a deterministic decay + update).
fn entry_point_demo() -> Result<(), Box<dyn Error>> {
    let mut critic = TDCritic::new(ALPHA)?;
    let mut vector = limbic_critic::ModulatorVector::default();
    for &objective in &OBJECTIVES[..=2] {
        vector = critic.assess(&PinnedObservation { objective });
    }

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = initial_network();
    precondition_eligibility(&mut network);
    let spikes = trainer.train_step_from_critic(&mut network, &PINNED_TRACE[2], &vector)?;
    assert!(spikes.iter().all(|&index| index < network.neurons.len()));
    assert_eq!(network.global_step, 1);
    let initial = initial_network();
    assert!(
        network
            .neurons
            .iter()
            .zip(&initial.neurons)
            .any(|(stepped, start)| stepped.weights != start.weights),
        "train_step_from_critic must drive plasticity, not just dynamics"
    );
    println!("train_step_from_critic spikes: {spikes:?}");
    Ok(())
}

/// Per-neuron weight rows, for the final report.
fn weights_of(network: &SpikingNetwork) -> Vec<Vec<f32>> {
    network.neurons.iter().map(|n| n.weights.clone()).collect()
}
