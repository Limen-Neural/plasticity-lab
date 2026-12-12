// SPDX-License-Identifier: MIT OR Apache-2.0

//! Admission invariants and trainer errors.

use neuromod::StepError;
use thiserror::Error;

/// Batch-admission invariant violated by one [`crate::TrainingExample`] or
/// [`crate::EvaluationExample`].
///
/// Produced by training and evaluation preflight passes *before* any network,
/// modulator, eligibility, RNG, or metric state mutates. Single-step APIs do
/// not run this structural batch check; scalar training steps independently
/// reject non-finite rewards before invoking the network.
///
/// `TrainingExample` has no sample IDs, so ordering is the batch slice order
/// (index `0` is the first example). `TrainingConfig` currently has no invalid
/// encodings (`use_reward_modulation` is a `bool`); there is therefore no
/// config-level rejection variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SampleInvariant {
    /// `stimuli.len()` did not match [`neuromod::SpikingNetwork::num_channels`].
    #[error("stimulus length mismatch: expected {expected}, got {got}")]
    StimulusLenMismatch { expected: usize, got: usize },
    /// A stimulus component was NaN or ±infinity.
    #[error("non-finite stimulus at channel {channel}")]
    NonFiniteStimulus { channel: usize },
}

/// Errors from training and held-out evaluation steps or sessions.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TrainerError {
    /// Underlying network step failed.
    #[error("network step failed: {0:?}")]
    Step(StepError),
    /// A scalar reward was NaN or positive/negative infinity.
    ///
    /// Direct step calls report `index: None`; batch APIs report the rejected
    /// sample's zero-based index. Rejection happens before network or RNG state
    /// changes, even when reward modulation is disabled.
    #[error("non-finite reward{suffix}", suffix = reward_index_suffix(.index))]
    NonFiniteReward { index: Option<usize> },
    /// `run_session` or `run_eval` was called with an empty batch.
    ///
    /// Empty is a batch-level condition (no sample index). The network, trainer
    /// config, and any caller-owned metrics are left untouched.
    #[error("empty batch")]
    EmptyBatch,
    /// A per-step observer returned an error after a successful network step.
    ///
    /// The network update for `step_index` has already been applied. No further
    /// example is processed (abort-before-next-step). `steps_processed` counts
    /// completed network steps, including the one whose observer then failed.
    #[error(
        "training observer failed at step {step_index} after {steps_processed} processed step(s): {cause}"
    )]
    Observer {
        /// 0-based index of the example whose observer call failed.
        step_index: usize,
        /// Number of successful network steps before aborting (includes the
        /// failing observer's step).
        steps_processed: usize,
        /// Display form of the observer's error.
        cause: String,
    },
    /// Preflight rejected the batch because sample `index` violated `reason`.
    ///
    /// No earlier sample has been applied; trainer and network state are unchanged.
    #[error("invalid sample {index}: {reason}")]
    InvalidSample {
        /// Zero-based index into the batch slice.
        index: usize,
        /// Which admission invariant failed.
        reason: SampleInvariant,
    },
}

#[cfg_attr(test, inline(never))]
fn reward_index_suffix(index: &Option<usize>) -> String {
    index
        .map(|index| format!(" at sample {index}"))
        .unwrap_or_default()
}

#[inline(never)]
pub(super) fn observer_abort(
    step_index: usize,
    steps_processed: usize,
    cause: String,
) -> TrainerError {
    TrainerError::Observer {
        step_index,
        steps_processed,
        cause,
    }
}
