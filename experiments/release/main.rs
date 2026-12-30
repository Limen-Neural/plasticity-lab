// SPDX-License-Identifier: MIT OR Apache-2.0

use cpu_time::ProcessTime;
use neuromod::{NeuroModulators, SpikingNetwork};
use plasticity_lab::{EvaluationExample, PlasticityTrainer, TrainingConfig, TrainingExample};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::hint::black_box;

const CHANNELS: usize = 50;
const STEPS: usize = 4000;
// Public replay parameters, not security entropy. Both consumers use independent streams.
const STIMULUS_SEED: u64 = 7;
const WEIGHT_SEED: u64 = 19;
const SESSION_SEED: u64 = 42;

struct Workload {
    training: Vec<TrainingExample>,
    held_out: Vec<EvaluationExample>,
}

fn synthetic() -> Workload {
    let mut rng = StdRng::seed_from_u64(STIMULUS_SEED);
    let mut stimuli = || (0..CHANNELS).map(|_| rng.random_range(0.0..0.3)).collect();
    Workload {
        training: (0..STEPS)
            .map(|i| TrainingExample {
                stimuli: stimuli(),
                reward: if i % 2 == 0 { -1.0 } else { 1.0 },
            })
            .collect(),
        held_out: (0..STEPS)
            .map(|_| EvaluationExample { stimuli: stimuli() })
            .collect(),
    }
}

#[derive(Deserialize)]
struct Trace {
    channels: usize,
    samples: Vec<Sample>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Train,
    Development,
    HeldOut,
}

#[derive(Deserialize)]
struct Sample {
    split: Split,
    label: u8,
    spikes: Vec<Vec<usize>>,
}

fn encode(spikes: &[usize]) -> Vec<f32> {
    let mut stimuli = vec![0.0; CHANNELS];
    for &channel in spikes {
        stimuli[channel] = 1.0;
    }
    stimuli
}

fn training_ticks(sample: &Sample) -> impl Iterator<Item = TrainingExample> {
    sample.spikes.iter().enumerate().map(|(tick, spikes)| {
        let reward = if tick + 1 == sample.spikes.len() {
            2.0 * f32::from(sample.label) - 1.0
        } else {
            0.0
        };
        TrainingExample {
            stimuli: encode(spikes),
            reward,
        }
    })
}

fn synfire() -> Workload {
    let bytes = include_bytes!("../../fixtures/external/synfire.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "9ac98fb5d6229b1db733041022946e50edf7d43f2e507e84b62a11ee4553735f"
    );
    let trace: Trace = serde_json::from_slice(bytes).unwrap();
    assert_eq!(trace.channels, CHANNELS);
    let mut training = Vec::new();
    let mut held_out = Vec::new();
    for sample in &trace.samples {
        match sample.split {
            Split::Train => training.extend(training_ticks(sample)),
            Split::Development => continue,
            Split::HeldOut => {
                held_out.extend(sample.spikes.iter().map(|spikes| EvaluationExample {
                    stimuli: encode(spikes),
                }))
            }
        }
    }
    assert_eq!(STEPS % training.len(), 0);
    assert_eq!(STEPS % held_out.len(), 0);
    Workload {
        training: training.iter().cycle().take(STEPS).cloned().collect(),
        held_out: held_out.iter().cycle().take(STEPS).cloned().collect(),
    }
}

fn readout() -> SpikingNetwork {
    let mut net = SpikingNetwork::with_dimensions(16, 0, CHANNELS);
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    for neuron in &mut net.neurons {
        neuron.threshold = 0.4;
        neuron.base_threshold = 0.4;
        for w in &mut neuron.weights {
            *w = rng.random_range(0.01..0.07);
        }
    }
    net
}

fn plasticity_bits(net: &SpikingNetwork) -> Vec<u32> {
    let mut bits = Vec::new();
    for n in &net.neurons {
        bits.extend([n.threshold.to_bits(), n.decay_rate.to_bits()]);
        bits.extend(n.weights.iter().map(|w| w.to_bits()));
        bits.extend(n.eligibility.iter().map(|e| e.value.to_bits()));
    }
    bits
}

fn run(name: &str, data: &Workload, pass: &str) {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut net = readout();
    let mut rng = StdRng::seed_from_u64(SESSION_SEED);
    let start = ProcessTime::now();
    let train = trainer
        .run_session_with_rng(&mut net, &data.training, &mut rng)
        .unwrap();
    black_box((&train, &net));
    let train_ns = start.elapsed().as_nanos();

    assert_eq!(train.steps_processed, STEPS);
    assert!(train.weight_drifts.iter().flatten().all(|d| d.is_finite()));
    assert!(train.weight_drifts.iter().flatten().any(|&d| d != 0.0));
    let learned = plasticity_bits(&net);
    let modulators = NeuroModulators::default();
    let mut rng = StdRng::seed_from_u64(SESSION_SEED);
    let start = ProcessTime::now();
    let eval = trainer
        .run_eval_with_rng(&mut net, &data.held_out, &modulators, &mut rng)
        .unwrap();
    black_box((&eval, &net));
    let eval_ns = start.elapsed().as_nanos();

    assert_eq!(eval.steps_processed, STEPS);
    assert_eq!(plasticity_bits(&net), learned);
    println!(
        "{pass},{name},train,{STEPS},{},{train_ns}",
        train.total_spikes
    );
    println!(
        "{pass},{name},frozen,{STEPS},{},{eval_ns}",
        eval.total_spikes
    );
}

fn main() {
    for (name, data) in [("synthetic", synthetic()), ("synfire", synfire())] {
        run(name, &data, "warmup");
        run(name, &data, "sample");
    }
}
