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
//! The pinned constants are recorded in
//! `docs/benchmarks/critic-driven-session.md`; revisit that record before
//! changing any of them.

use limbic_critic::{Environment, ModulatorVector, TDCritic};
use neuromod::{NeuroModulators, RmStdpConfig, SpikingNetwork};
use plasticity_lab::{
    EvaluationExample, EvaluationSummary, PlasticityTrainer, TrainingConfig, to_neuromodulators,
};
use rand::{SeedableRng, rngs::StdRng};

/// TDCritic EMA learning rate for the fixture.
const ALPHA: f32 = 0.5;

/// Pinned objective sequence. Serotonin reads a constant volatility and
/// norepinephrine a constant stress (see [`PinnedObservation`]).
const OBJECTIVES: [f32; 8] = [0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0, 0.25];
const VOLATILITY: f32 = 0.1;
const STRESS: f32 = 0.2;

/// Pinned `ModulatorVector` channels per tick:
/// `[dopamine, serotonin, acetylcholine, norepinephrine]`.
///
/// Computed once from `TDCritic::new(0.5)` over `OBJECTIVES` with
/// `dopamine = ema.tanh()`, `acetylcholine = |td_error|.tanh()`, and the
/// clamped auxiliary channels; these literals are the regression baseline.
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

/// Engine seed shared by both compared paths.
const SEED: u64 = 0xC1A7;

/// One fixture observation: a static `Environment` view of tick `tick`.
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

fn pinned_observation(tick: usize) -> PinnedObservation {
    PinnedObservation {
        objective: OBJECTIVES[tick],
    }
}

/// Reads the next pinned `ModulatorVector` from a real `TDCritic`.
fn next_pinned_vector(critic: &mut TDCritic, tick: usize) -> ModulatorVector {
    critic.assess(&pinned_observation(tick))
}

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

/// Plasticity-controlled state as raw bits: modulators, R-STDP config,
/// thresholds, decay, weights, and eligibility traces.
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

/// Replays the whole pinned trace through a real `TDCritic` and the bridge,
/// stepping with the seeded explicit-modulator API.
///
/// Returns the trained network and the per-tick spike indices.
fn critic_driven_session(seed: u64) -> (SpikingNetwork, Vec<Vec<usize>>) {
    let mut critic = TDCritic::new(ALPHA).expect("alpha in (0, 1]");
    let mut network = initial_network();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut spikes_per_tick = Vec::with_capacity(PINNED_TRACE.len());

    for (tick, stimuli) in PINNED_TRACE.iter().enumerate() {
        let vector = next_pinned_vector(&mut critic, tick);
        let spikes = trainer
            .train_step_with_modulators_and_rng(
                &mut network,
                stimuli,
                &to_neuromodulators(&vector),
                &mut rng,
            )
            .expect("critic-driven step");
        spikes_per_tick.push(spikes);
    }
    (network, spikes_per_tick)
}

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
fn critic_driven_session_matches_explicit_modulator_path_bitwise() {
    let (critic_network, critic_spikes) = critic_driven_session(SEED);

    // Explicit path: the same pinned channels written as literal
    // `NeuroModulators`, stepped from the same initial state with the same
    // RNG stream. No critic, no bridge.
    let mut explicit_network = initial_network();
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    for (tick, [dopamine, serotonin, acetylcholine, norepinephrine]) in
        PINNED_VECTORS.iter().enumerate()
    {
        let modulators = NeuroModulators {
            dopamine: *dopamine,
            serotonin: *serotonin,
            acetylcholine: *acetylcholine,
            norepinephrine: *norepinephrine,
        };
        let spikes = trainer
            .train_step_with_modulators_and_rng(
                &mut explicit_network,
                &PINNED_TRACE[tick],
                &modulators,
                &mut rng,
            )
            .expect("explicit-modulator step");
        assert_eq!(
            spikes, critic_spikes[tick],
            "tick {tick}: spike indices diverged between critic and explicit paths"
        );
    }

    assert_eq!(
        serde_json::to_string(&critic_network).expect("critic network snapshot"),
        serde_json::to_string(&explicit_network).expect("explicit network snapshot"),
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
    let (trained, _) = critic_driven_session(SEED);
    let checkpoint = serde_json::to_vec(&trained).expect("training checkpoint");
    let before_bits = plasticity_bits(&trained);

    // Separate network instance restored from the trained checkpoint.
    let mut evaluation: SpikingNetwork = serde_json::from_slice(&checkpoint).unwrap();
    // Start each readout with fresh runtime: reset clears traces/modulators,
    // then restore the checkpoint's persistent plasticity state bit-for-bit.
    evaluation.reset();
    evaluation.modulators = trained.modulators;
    for (target, source) in evaluation.neurons.iter_mut().zip(&trained.neurons) {
        target.eligibility.clone_from(&source.eligibility);
    }
    assert_eq!(
        plasticity_bits(&evaluation),
        before_bits,
        "restored instance must carry the learned plasticity state"
    );
    let step_before_eval = evaluation.global_step;

    let held_out: Vec<EvaluationExample> = (0..4)
        .map(|tick| EvaluationExample {
            stimuli: PINNED_TRACE[tick].to_vec(),
        })
        .collect();
    let mut rng = StdRng::seed_from_u64(0xE7A1);
    let summary: EvaluationSummary = PlasticityTrainer::new(TrainingConfig::default())
        .run_eval_with_rng(
            &mut evaluation,
            &held_out,
            &NeuroModulators::default(),
            &mut rng,
        )
        .expect("frozen evaluation");

    assert_eq!(summary.steps_processed, held_out.len());
    assert!(summary.total_spikes > 0, "readout must expose spikes");
    assert_eq!(
        plasticity_bits(&evaluation),
        before_bits,
        "frozen evaluation must preserve the learned plasticity bit-for-bit"
    );
    assert_eq!(
        evaluation.global_step,
        step_before_eval + held_out.len() as i64
    );

    // Sanity: the session genuinely changed plasticity relative to the pinned
    // start, so the preserved state is a learned one.
    assert_ne!(
        plasticity_bits(&trained),
        plasticity_bits(&initial_network()),
        "training must differ from the pinned initial state"
    );
}
