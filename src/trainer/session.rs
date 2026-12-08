// SPDX-License-Identifier: MIT OR Apache-2.0

//! Session inputs, summaries, and the shared per-batch tally.

use super::admission::admit_batch;
use super::error::TrainerError;
use neuromod::SpikingNetwork;

/// Summary metrics collected over a [`crate::PlasticityTrainer::run_session`] call.
///
/// Drifts are relative to network state at the start of the session.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct TrainingSummary {
    /// Number of training examples processed.
    pub steps_processed: usize,
    /// Total spike events across all steps.
    pub total_spikes: u64,
    /// Mean reward over the batch.
    pub avg_reward: f32,
    /// Per-neuron change in firing threshold (final − initial).
    pub threshold_drifts: Vec<f32>,
    /// Per-neuron, per-channel weight change (final − initial).
    pub weight_drifts: Vec<Vec<f32>>,
    /// Spike count per neuron over the session.
    pub per_neuron_spikes: Vec<u64>,
}

/// One input sample for a generic training session: stimuli plus scalar reward.
///
/// Encoding and reward shaping live outside this crate (`axon-encoder`,
/// `limbic-critic`, or application code).
#[derive(Debug, Clone)]
pub struct TrainingExample {
    /// Flat stimulus vector (length must match the network input size).
    pub stimuli: Vec<f32>,
    /// Scalar reward for this step (positive → dopamine-biased, negative →
    /// norepinephrine-biased / stress-arousal).
    pub reward: f32,
}

/// Running state of one batch replay: the summary plus the pre-session
/// snapshot that drift is measured against.
pub(crate) struct SessionTally {
    summary: TrainingSummary,
    initial_thresholds: Vec<f32>,
    initial_weights: Vec<Vec<f32>>,
    total_reward: f64,
    valid_reward_count: usize,
}

impl SessionTally {
    /// Snapshots `network` without validating any batch.
    pub(crate) fn begin(network: &SpikingNetwork) -> Self {
        Self {
            summary: TrainingSummary {
                per_neuron_spikes: vec![0; network.neurons.len()],
                ..TrainingSummary::default()
            },
            initial_thresholds: network.get_thresholds(),
            initial_weights: network.neurons.iter().map(|n| n.weights.clone()).collect(),
            total_reward: 0.0,
            valid_reward_count: 0,
        }
    }

    /// Running totals recorded so far.
    pub(crate) fn summary(&self) -> &TrainingSummary {
        &self.summary
    }

    /// Records one completed step.
    pub(crate) fn record(&mut self, example: &TrainingExample, spikes: &[usize]) {
        if example.reward.is_finite() {
            // Widen before summing: finite f32 rewards can overflow an f32 total.
            self.total_reward += f64::from(example.reward);
            self.valid_reward_count += 1;
        }
        self.summary.steps_processed += 1;
        record_step_spikes(&mut self.summary, spikes);
    }

    /// Fills in the mean reward and drifts against the starting snapshot.
    pub(crate) fn finish(mut self, network: &SpikingNetwork) -> TrainingSummary {
        self.summary.avg_reward = if self.valid_reward_count > 0 {
            (self.total_reward / self.valid_reward_count as f64) as f32
        } else {
            0.0
        };

        let final_thresholds = network.get_thresholds();
        for (i, neuron) in network.neurons.iter().enumerate() {
            self.summary
                .threshold_drifts
                .push(final_thresholds[i] - self.initial_thresholds[i]);
            self.summary.weight_drifts.push(
                neuron
                    .weights
                    .iter()
                    .zip(&self.initial_weights[i])
                    .map(|(w, w0)| w - w0)
                    .collect(),
            );
        }
        self.summary
    }
}

pub(super) fn start_session(
    network: &SpikingNetwork,
    data: &[TrainingExample],
) -> Result<SessionTally, TrainerError> {
    admit_batch(network, data)?;
    Ok(SessionTally::begin(network))
}

pub(super) fn record_step_spikes(summary: &mut TrainingSummary, spikes: &[usize]) {
    summary.total_spikes += spikes.len() as u64;
    for &idx in spikes {
        if let Some(count) = summary.per_neuron_spikes.get_mut(idx) {
            *count += 1;
        }
    }
}
