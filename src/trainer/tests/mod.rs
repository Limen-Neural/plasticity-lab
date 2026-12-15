// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::config::{RewardMapping, TrainingConfig};
use crate::observer::{TrainingObserver, TrainingStepEvent};
use rand::{SeedableRng, rngs::StdRng};

mod observer;
mod preflight;
mod session;
mod step;

fn small_network() -> SpikingNetwork {
    SpikingNetwork::with_dimensions(4, 2, 8)
}

fn documented_learning_network() -> SpikingNetwork {
    let mut network = SpikingNetwork::with_dimensions(4, 2, 8);
    for neuron in &mut network.neurons {
        neuron.weights.fill(2.0 / network.num_channels as f32);
    }
    network
}

fn network_snapshot(network: &SpikingNetwork) -> String {
    serde_json::to_string(network).expect("serialize network snapshot")
}

/// Non-default weights, traces, step counter, modulators, and EMA so a
/// missed preflight (which would run sample 0) cannot match by accident.
fn seed_nonzero_network_state(network: &mut SpikingNetwork) {
    network.global_step = 17;
    network.modulators.dopamine = 0.42;
    network.modulators.norepinephrine = 0.37;
    network.modulators.serotonin = 0.21;
    network.modulators.acetylcholine = 0.18;
    for (i, value) in network.predictive_state.iter_mut().enumerate() {
        *value = 0.05 * (i as f32 + 1.0);
    }
    for (i, t) in network.input_spike_times.iter_mut().enumerate() {
        *t = i as i64;
    }
    for neuron in &mut network.neurons {
        neuron.membrane_potential = 0.01;
        neuron.last_spike_time = 3;
        neuron.weights.fill(0.2);
        for trace in &mut neuron.eligibility {
            trace.value = 0.3;
        }
    }
}

fn valid_example() -> TrainingExample {
    example(8, 0.25, 0.2)
}

fn example(stimuli_len: usize, fill: f32, reward: f32) -> TrainingExample {
    TrainingExample {
        stimuli: vec![fill; stimuli_len],
        reward,
    }
}

fn eligibility_values(network: &SpikingNetwork) -> Vec<Vec<f32>> {
    network
        .neurons
        .iter()
        .map(|n| n.eligibility.iter().map(|t| t.value).collect())
        .collect()
}

fn weight_values(network: &SpikingNetwork) -> Vec<Vec<f32>> {
    network.neurons.iter().map(|n| n.weights.clone()).collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
struct RecordingObserver {
    step_indices: Vec<usize>,
    rewards: Vec<f32>,
    spike_counts: Vec<usize>,
    running_totals: Vec<u64>,
    steps_processed: Vec<usize>,
    dopamine: Vec<f32>,
    norepinephrine: Vec<f32>,
}

impl TrainingObserver for RecordingObserver {
    type Error = &'static str;

    fn on_step(&mut self, event: TrainingStepEvent<'_>) -> Result<(), Self::Error> {
        self.step_indices.push(event.step_index);
        self.rewards.push(event.reward);
        self.spike_counts.push(event.spike_indices.len());
        self.running_totals.push(event.total_spikes);
        self.steps_processed.push(event.steps_processed);
        self.dopamine.push(event.modulators.dopamine);
        self.norepinephrine.push(event.modulators.norepinephrine);
        Ok(())
    }
}

struct FailAt {
    fail_at: usize,
    seen: Vec<usize>,
}

impl TrainingObserver for FailAt {
    type Error = &'static str;

    fn on_step(&mut self, event: TrainingStepEvent<'_>) -> Result<(), Self::Error> {
        self.seen.push(event.step_index);
        if event.step_index == self.fail_at {
            Err("injected observer failure")
        } else {
            Ok(())
        }
    }
}

fn subthreshold_batch() -> Vec<TrainingExample> {
    vec![
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.3,
        },
        TrainingExample {
            stimuli: vec![-0.008; 8],
            reward: -0.2,
        },
        TrainingExample {
            stimuli: vec![0.0; 8],
            reward: 0.0,
        },
    ]
}

fn assert_networks_match(a: &SpikingNetwork, b: &SpikingNetwork) {
    assert_eq!(a.get_thresholds(), b.get_thresholds());
    assert_eq!(a.modulators, b.modulators);
    assert_eq!(a.global_step, b.global_step);
    assert_eq!(a.neurons.len(), b.neurons.len());
    for (na, nb) in a.neurons.iter().zip(&b.neurons) {
        assert_eq!(na.weights, nb.weights);
    }
}

fn assert_summaries_match(a: &TrainingSummary, b: &TrainingSummary) {
    assert_eq!(a.steps_processed, b.steps_processed);
    assert_eq!(a.total_spikes, b.total_spikes);
    assert_eq!(a.per_neuron_spikes, b.per_neuron_spikes);
    assert_eq!(a.threshold_drifts, b.threshold_drifts);
    assert_eq!(a.weight_drifts, b.weight_drifts);
    assert_eq!(a.avg_reward, b.avg_reward);
}
