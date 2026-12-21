// SPDX-License-Identifier: MIT OR Apache-2.0

//! Critic-driven training session over a pinned deterministic trace (LIM-1052).
//!
//! A real [`TDCritic`] converts a pinned sequence of observations into
//! [`ModulatorVector`]s, the `critic` bridge maps them onto
//! `neuromod::NeuroModulators`, and [`PlasticityTrainer`] drives a training
//! session with them:
//!
//! 1. the seeded explicit-modulator path (`train_step_with_modulators_and_rng`)
//!    replays the same trace from the same initial state and RNG stream as the
//!    explicit-modulator comparison and must agree bitwise;
//! 2. the `train_step_from_critic` entry point steps with the critic vector
//!    directly;
//! 3. frozen evaluation (`run_eval_with_rng`) runs on a separate network
//!    instance and must preserve the learned plasticity state bit-for-bit.
//!
//! Run with: `cargo run --locked --all-features --example critic_driven_session`
//!
//! The pinned constants are recorded in
//! `docs/benchmarks/critic-driven-session.md`.

use limbic_critic::{Environment, TDCritic};
use neuromod::{NeuroModulators, RmStdpConfig, SpikingNetwork};
use plasticity_lab::{EvaluationExample, PlasticityTrainer, TrainingConfig, to_neuromodulators};
use rand::{SeedableRng, rngs::StdRng};

/// TDCritic EMA learning rate for the fixture.
const ALPHA: f32 = 0.5;

/// Pinned objective sequence driving the critic.
const OBJECTIVES: [f32; 8] = [0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0, 0.25];
const VOLATILITY: f32 = 0.1;
const STRESS: f32 = 0.2;

/// Pinned stimulus trace: two channels per group, groups rotating across six
/// channels with decaying amplitude.
const PINNED_TRACE: [[f32; 6]; 8] = [
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.8, 0.8, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.6, 0.6],
    [0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.7, 0.7, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
    [0.8, 0.8, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.6, 0.6, 0.0, 0.0],
];

/// Pinned `ModulatorVector` channels per tick:
/// `[dopamine, serotonin, acetylcholine, norepinephrine]`.
const PINNED_VECTORS: [[f32; 4]; 8] = [
    [0.0, 0.1, 0.0, 0.2],
    [0.244_918_66, 0.1, 0.462_117_17, 0.2],
    [0.358_357_37, 0.1, 0.462_117_17, 0.2],
    [0.185_333_19, 0.1, 0.0, 0.2],
    [-0.154_990_72, 0.1, 0.462_117_17, 0.2],
    [-0.316_835_02, 0.1, 0.462_117_17, 0.2],
    [-0.162_606_18, 0.1, 0.0, 0.2],
    [0.042_942_323, 0.1, 0.244_918_66, 0.2],
];

/// One fixture observation: a static `Environment` view of one tick.
struct PinnedObservation {
    objective: f32,
}

impl Environment for PinnedObservation {
    fn objective(&self) -> f32 {
        self.objective
    }

    fn volatility(&self) -> f32 {
        VOLATILITY
    }

    fn stress(&self) -> f32 {
        STRESS
    }
}

/// Pinned initial state: two LIF neurons, six channels, equal-share weights.
fn initial_network() -> SpikingNetwork {
    let mut network = SpikingNetwork::with_dimensions(2, 0, 6);
    network.set_rm_stdp_config(RmStdpConfig {
        tau_eligibility: 100.0,
        reward_lr: 8.0,
        ..RmStdpConfig::default()
    });
    for neuron in &mut network.neurons {
        neuron.weights.fill(0.5);
        neuron.threshold = 0.12;
    }
    network
}

/// Plasticity-controlled state as raw bits, for frozen-evaluation checks.
fn plasticity_bits(network: &SpikingNetwork) -> Vec<u32> {
    let mut bits = [
        network.modulators.dopamine,
        network.modulators.serotonin,
        network.modulators.acetylcholine,
        network.modulators.norepinephrine,
        network.stdp_config.tau_eligibility,
        network.stdp_config.reward_lr,
        network.stdp_config.w_min,
        network.stdp_config.w_max,
    ]
    .map(f32::to_bits)
    .to_vec();
    for neuron in &network.neurons {
        bits.extend([neuron.decay_rate, neuron.threshold, neuron.base_threshold].map(f32::to_bits));
        bits.extend(neuron.weights.iter().map(|w| w.to_bits()));
        bits.extend(
            neuron
                .eligibility
                .iter()
                .flat_map(|e| [e.value.to_bits(), e.tau.to_bits()]),
        );
    }
    bits
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Critic-driven session: a real TDCritic converts each pinned
    //    observation, the bridge maps it, and the seeded explicit-modulator
    //    API steps the network from a shared RNG stream.
    let mut critic = TDCritic::new(ALPHA)?;
    let mut network = initial_network();
    let initial_weights: Vec<Vec<f32>> =
        network.neurons.iter().map(|n| n.weights.clone()).collect();
    let mut rng = StdRng::seed_from_u64(0xC1A7);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());

    println!("tick | dopamine   ach        spikes");
    for (tick, &objective) in OBJECTIVES.iter().enumerate() {
        let vector = critic.assess(&PinnedObservation { objective });
        let modulators = to_neuromodulators(&vector);
        let spikes = trainer.train_step_with_modulators_and_rng(
            &mut network,
            &PINNED_TRACE[tick],
            &modulators,
            &mut rng,
        )?;
        println!(
            "{tick:>4} | {:+.8} {:+.8} {:?}",
            modulators.dopamine, modulators.acetylcholine, spikes
        );
    }
    assert!(
        network
            .neurons
            .iter()
            .zip(&initial_weights)
            .any(|(trained, start)| trained.weights != *start),
        "critic-driven session produced no weight updates"
    );

    // 2. Explicit-modulator comparison: the same pinned channels written as
    //    literal NeuroModulators must replay the identical session from the
    //    same initial state and RNG stream.
    let mut comparison = initial_network();
    let mut comparison_rng = StdRng::seed_from_u64(0xC1A7);
    for (tick, [dopamine, serotonin, acetylcholine, norepinephrine]) in
        PINNED_VECTORS.iter().enumerate()
    {
        trainer.train_step_with_modulators_and_rng(
            &mut comparison,
            &PINNED_TRACE[tick],
            &NeuroModulators {
                dopamine: *dopamine,
                serotonin: *serotonin,
                acetylcholine: *acetylcholine,
                norepinephrine: *norepinephrine,
            },
            &mut comparison_rng,
        )?;
    }
    assert_eq!(
        serde_json::to_string(&network)?,
        serde_json::to_string(&comparison)?,
        "critic and explicit-modulator sessions diverged"
    );
    println!("critic path == explicit-modulator path (bitwise)");

    // 3. Entry point: one step through `train_step_from_critic` with
    //    deterministic input.
    let mut entry_point = initial_network();
    let vector = critic.assess(&PinnedObservation {
        objective: OBJECTIVES[2],
    });
    let spikes = trainer.train_step_from_critic(&mut entry_point, &PINNED_TRACE[2], &vector)?;
    println!("train_step_from_critic spikes: {spikes:?}");

    // 4. Frozen evaluation on a separate instance: the learned plasticity
    //    state must survive held-out stepping bit-for-bit.
    let checkpoint = serde_json::to_vec(&network)?;
    let before_bits = plasticity_bits(&network);
    let mut evaluation: SpikingNetwork = serde_json::from_slice(&checkpoint)?;
    evaluation.reset();
    evaluation.modulators = network.modulators;
    for (target, source) in evaluation.neurons.iter_mut().zip(&network.neurons) {
        target.eligibility.clone_from(&source.eligibility);
    }
    assert_eq!(plasticity_bits(&evaluation), before_bits);
    let held_out: Vec<EvaluationExample> = (0..4)
        .map(|tick| EvaluationExample {
            stimuli: PINNED_TRACE[tick].to_vec(),
        })
        .collect();
    let mut eval_rng = StdRng::seed_from_u64(0xE7A1);
    let summary = trainer.run_eval_with_rng(
        &mut evaluation,
        &held_out,
        &NeuroModulators::default(),
        &mut eval_rng,
    )?;
    assert_eq!(plasticity_bits(&evaluation), before_bits);
    println!(
        "frozen evaluation: steps={}, total_spikes={}, plasticity preserved",
        summary.steps_processed, summary.total_spikes
    );

    let final_weights: Vec<Vec<f32>> = network.neurons.iter().map(|n| n.weights.clone()).collect();
    println!("initial weights: {initial_weights:?}");
    println!("final weights:   {final_weights:?}");
    Ok(())
}
