// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pinned deterministic fixture shared by `examples/critic_driven_session`
//! and `tests/critic_session.rs` (LIM-1052).
//!
//! The fixture is an interim, in-repo deterministic trace pending the
//! LIM-1189 harness: a rotating three-group stimulus pattern over six
//! channels plus a pinned sequence of critic observations. A real
//! [`TDCritic`] converts the observations into `ModulatorVector`s and the
//! `critic` bridge maps them onto `neuromod::NeuroModulators`.
//!
//! `PINNED_VECTORS` are decimal snapshots of the critic's `f32` outputs.
//! `f32::tanh` is platform libm and may differ in the last ulp across
//! targets, so comparisons against these literals use a `1e-6` tolerance;
//! bitwise replay comparisons use the critic's *actual* vector values.
//!
//! The pinned constants are recorded in
//! `docs/benchmarks/critic-driven-session.md`; revisit that record before
//! changing any of them.

#![allow(dead_code)]

use limbic_critic::{Environment, ModulatorVector, TDCritic};
use neuromod::{NeuroModulators, RmStdpConfig, SpikingNetwork};
use plasticity_lab::{PlasticityTrainer, TrainingConfig, to_neuromodulators};
use rand::{SeedableRng, rngs::StdRng};

#[path = "plasticity.rs"]
mod plasticity;

pub use plasticity::plasticity_bits;

/// TDCritic EMA learning rate for the fixture.
pub const ALPHA: f32 = 0.5;

/// Pinned objective sequence. Serotonin reads a constant volatility and
/// norepinephrine a constant stress (see [`PinnedObservation`]).
pub const OBJECTIVES: [f32; 8] = [0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0, 0.25];
pub const VOLATILITY: f32 = 0.1;
pub const STRESS: f32 = 0.2;

/// Pinned `ModulatorVector` channels per tick:
/// `[dopamine, serotonin, acetylcholine, norepinephrine]`.
///
/// Computed once from `TDCritic::new(0.5)` over `OBJECTIVES` with
/// `dopamine = ema.tanh()`, `acetylcholine = |td_error|.tanh()`, and the
/// clamped auxiliary channels; these literals are the regression baseline.
pub const PINNED_VECTORS: [[f32; 4]; 8] = [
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
pub const PINNED_TRACE: [[f32; 6]; 8] = [
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.8, 0.8, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.6, 0.6],
    [0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.7, 0.7, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
    [0.8, 0.8, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.6, 0.6, 0.0, 0.0],
];

/// Held-out readout trace: simultaneous cross-group activations at
/// amplitudes and group combinations the training trace never presents.
pub const HELD_OUT_TRACE: [[f32; 6]; 4] = [
    [0.4, 0.4, 0.4, 0.4, 0.0, 0.0],
    [0.0, 0.0, 0.3, 0.3, 0.3, 0.3],
    [0.35, 0.35, 0.0, 0.0, 0.35, 0.35],
    [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
];

/// Engine seed shared by the compared training paths.
pub const SEED: u64 = 0xC1A7;

/// Frozen-readout engine seed.
pub const EVAL_SEED: u64 = 0xE7A1;

/// One fixture observation: a static `Environment` view of tick `tick`.
pub struct PinnedObservation {
    pub objective: f32,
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

/// Reads the next pinned `ModulatorVector` from a real `TDCritic`.
pub fn next_pinned_vector(critic: &mut TDCritic, tick: usize) -> ModulatorVector {
    critic.assess(&PinnedObservation {
        objective: OBJECTIVES[tick],
    })
}

/// Builds the pinned initial state: two LIF neurons, six channels,
/// equal-share weights. Per-step L1 renormalization is disabled so the
/// only thing that can move a weight is reward-modulated STDP
/// (`apply_stdp` updates weights only when dopamine exceeds its
/// rewarding threshold); a zero-dopamine control therefore keeps every
/// weight bit-identical, which makes the session weight checks
/// discriminative.
pub fn initial_network() -> SpikingNetwork {
    let mut network = SpikingNetwork::with_dimensions(2, 0, 6);
    network.set_rm_stdp_config(RmStdpConfig {
        tau_eligibility: 100.0,
        reward_lr: 8.0,
        renormalize_weights: false,
        ..RmStdpConfig::default()
    });
    for neuron in &mut network.neurons {
        neuron.weights.fill(0.5);
        neuron.threshold = 0.12;
    }
    network
}

/// Copies a `ModulatorVector`'s channels into `NeuroModulators` without the
/// bridge. The bitwise comparison path uses this so equality tests the
/// bridge mapping itself, not platform transcendental rounding.
pub fn explicit_modulators(vector: &ModulatorVector) -> NeuroModulators {
    NeuroModulators {
        dopamine: vector.dopamine,
        serotonin: vector.serotonin,
        acetylcholine: vector.acetylcholine,
        norepinephrine: vector.norepinephrine,
    }
}

/// Runs a zero-dopamine control over the same pinned trace and RNG seed as
/// [`critic_driven_session`]: identical critic vectors with dopamine forced
/// to zero. With per-step renormalization disabled, nothing may move a
/// weight, so the control proves that any weight change in the critic
/// session comes from reward-modulated STDP, not normalization. Returns the
/// control network.
pub fn zero_dopamine_control_session(seed: u64) -> SpikingNetwork {
    let mut critic = TDCritic::new(ALPHA).expect("alpha in (0, 1]");
    let mut network = initial_network();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());

    for (tick, stimuli) in PINNED_TRACE.iter().enumerate() {
        let mut modulators = explicit_modulators(&next_pinned_vector(&mut critic, tick));
        modulators.dopamine = 0.0;
        trainer
            .train_step_with_modulators_and_rng(&mut network, stimuli, &modulators, &mut rng)
            .expect("zero-dopamine control step");
    }
    network
}

/// Pre-loads every eligibility trace with a known nonzero value so a single
/// step's weight update is deterministic: `apply_stdp`'s decay +
/// dopamine-driven conversion then moves weights regardless of which input
/// spikes the (possibly thread-local) RNG draws.
pub fn precondition_eligibility(network: &mut SpikingNetwork) {
    for neuron in &mut network.neurons {
        for trace in &mut neuron.eligibility {
            trace.value = 0.5;
        }
    }
}

/// Per-neuron weight rows as raw bits, for exact weight comparisons.
pub fn weight_bits(network: &SpikingNetwork) -> Vec<Vec<u32>> {
    network
        .neurons
        .iter()
        .map(|neuron| neuron.weights.iter().map(|w| w.to_bits()).collect())
        .collect()
}

/// Replays the whole pinned trace through a real `TDCritic` and the bridge,
/// stepping with the seeded explicit-modulator API.
///
/// Returns the trained network, the per-tick spike indices, and the actual
/// critic vectors (bitwise comparisons must use these, not the decimal
/// baseline — see the module documentation).
pub fn critic_driven_session(seed: u64) -> (SpikingNetwork, Vec<Vec<usize>>, Vec<ModulatorVector>) {
    let mut critic = TDCritic::new(ALPHA).expect("alpha in (0, 1]");
    let mut network = initial_network();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut spikes_per_tick = Vec::with_capacity(PINNED_TRACE.len());
    let mut vectors = Vec::with_capacity(PINNED_TRACE.len());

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
        vectors.push(vector);
    }
    (network, spikes_per_tick, vectors)
}

/// Runs one frozen held-out readout over `HELD_OUT_TRACE` on a
/// checkpoint-restored instance of `trained`, asserting the learned
/// plasticity state is preserved bit-for-bit. Returns the evaluation summary.
pub fn frozen_readout(
    trained: &SpikingNetwork,
) -> Result<plasticity_lab::EvaluationSummary, plasticity_lab::TrainerError> {
    let checkpoint = serde_json::to_vec(trained).expect("training checkpoint");
    let before_bits = plasticity_bits(trained);

    let mut evaluation: SpikingNetwork =
        serde_json::from_slice(&checkpoint).expect("checkpoint restore");
    // Checkpoint fidelity first: the deserialized instance must already
    // carry the trained plasticity state before anything resets it, so a
    // serialization defect surfaces here instead of being masked by values
    // copied from `trained`.
    assert_eq!(
        plasticity_bits(&evaluation),
        before_bits,
        "deserialized checkpoint must match the trained plasticity state"
    );
    assert_eq!(
        evaluation.global_step, trained.global_step,
        "deserialized checkpoint must match the trained step counter"
    );

    // Snapshot the deserialized instance's own persistent state, reset the
    // runtime, and restore from that snapshot — never from `trained`.
    let restored_modulators = evaluation.modulators;
    let restored_eligibility: Vec<Vec<neuromod::EligibilityTrace>> = evaluation
        .neurons
        .iter()
        .map(|neuron| neuron.eligibility.clone())
        .collect();
    evaluation.reset();
    evaluation.modulators = restored_modulators;
    for (target, source) in evaluation.neurons.iter_mut().zip(&restored_eligibility) {
        target.eligibility.clone_from(source);
    }
    assert_eq!(
        plasticity_bits(&evaluation),
        before_bits,
        "restored instance must carry the learned plasticity state"
    );
    let step_before_eval = evaluation.global_step;

    let held_out: Vec<plasticity_lab::EvaluationExample> = HELD_OUT_TRACE
        .iter()
        .map(|stimuli| plasticity_lab::EvaluationExample {
            stimuli: stimuli.to_vec(),
        })
        .collect();
    let mut rng = StdRng::seed_from_u64(EVAL_SEED);
    let summary = PlasticityTrainer::new(TrainingConfig::default()).run_eval_with_rng(
        &mut evaluation,
        &held_out,
        &NeuroModulators::default(),
        &mut rng,
    )?;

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
    Ok(summary)
}
