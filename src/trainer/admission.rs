// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch admission: validation that runs before any state mutates.

use super::error::{SampleInvariant, TrainerError};
use super::session::TrainingExample;
use neuromod::SpikingNetwork;

/// Validates the whole batch without mutating `network` or `self`.
///
/// Fails closed on the first violation so callers can report a single sample
/// index. Empty batches are a distinct error (no index to name).
pub(super) fn admit_batch(
    network: &SpikingNetwork,
    data: &[TrainingExample],
) -> Result<(), TrainerError> {
    if data.is_empty() {
        return Err(TrainerError::EmptyBatch);
    }

    for (index, example) in data.iter().enumerate() {
        require_finite_reward(example.reward, Some(index))?;
        if let Some(reason) = stimulus_invariant(network, &example.stimuli) {
            return Err(TrainerError::InvalidSample { index, reason });
        }
    }
    Ok(())
}

/// Returns the first violated admission invariant for `stimuli`, if any.
pub(crate) fn stimulus_invariant(
    network: &SpikingNetwork,
    stimuli: &[f32],
) -> Option<SampleInvariant> {
    if stimuli.len() != network.num_channels {
        return Some(SampleInvariant::StimulusLenMismatch {
            expected: network.num_channels,
            got: stimuli.len(),
        });
    }
    if let Some(channel) = stimuli.iter().position(|x| !x.is_finite()) {
        return Some(SampleInvariant::NonFiniteStimulus { channel });
    }
    None
}

#[cfg_attr(test, inline(never))]
pub(super) fn require_finite_reward(reward: f32, index: Option<usize>) -> Result<(), TrainerError> {
    if reward.is_finite() {
        Ok(())
    } else {
        Err(TrainerError::NonFiniteReward { index })
    }
}
