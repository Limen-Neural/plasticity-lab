// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reward-modulated training loop ([`PlasticityTrainer`]) and its session entry points.

mod admission;
mod error;
mod session;

pub(crate) use admission::stimulus_invariant;
pub use error::{SampleInvariant, TrainerError};
#[cfg(test)]
pub(crate) use session::SessionTally;
pub use session::{TrainingExample, TrainingSummary};

use crate::config::TrainingConfig;
use crate::observer::{NoopObserver, TrainingObserver, TrainingStepEvent};
use admission::require_finite_reward;
use error::observer_abort;
use neuromod::{NeuroModulators, SpikingNetwork};
use rand::Rng;
use session::start_session;

/// Reward-modulated training loop over a [`SpikingNetwork`].
///
/// Applies scalar rewards to neuromodulators and steps the network. Domain-specific
/// logic (mining, trading, distillation) does not belong here. For critic-shaped
/// vectors under the `critic` feature, use `Self::train_step_from_critic`
/// or `crate::bridge` (plain code spans, not doc links — both only exist
/// with the `critic` feature enabled).
pub struct PlasticityTrainer {
    /// Active training configuration.
    pub config: TrainingConfig,
}

impl PlasticityTrainer {
    /// Creates a trainer with the given configuration.
    pub fn new(config: TrainingConfig) -> Self {
        Self { config }
    }

    /// Runs one training step with generic stimuli and an externally computed reward.
    ///
    /// When [`TrainingConfig::use_reward_modulation`] is `true` (default) and `reward`
    /// is finite, positive values increase dopamine and decrease norepinephrine;
    /// negative values do the opposite emphasis. Modulator values are clamped to
    /// `[0.0, 1.0]`. The exact deltas come from
    /// [`TrainingConfig::reward_mapping`]. Non-finite rewards (`NaN` and
    /// ±infinity) return [`TrainerError::NonFiniteReward`] before network or RNG
    /// state changes, even when reward modulation is disabled.
    ///
    /// Returns indices of neurons that spiked, or a [`TrainerError`].
    #[cfg_attr(test, inline(never))]
    pub fn train_step(
        &mut self,
        network: &mut SpikingNetwork,
        stimuli: &[f32],
        reward: f32,
    ) -> Result<Vec<usize>, TrainerError> {
        let modulators = self.admit_reward(network, reward)?;
        self.train_step_with_modulators(network, stimuli, &modulators)
    }

    /// Same as [`Self::train_step`], but drives neuromod's stochastic input
    /// encoding from a caller-supplied RNG.
    ///
    /// Use this when a session must be replayable: the same network state,
    /// config, stimuli, reward, and RNG stream produce identical spikes and
    /// plasticity updates. `train_step` keeps the convenience path that uses
    /// neuromod's thread-local RNG.
    ///
    /// # Examples
    ///
    /// ```
    /// use neuromod::SpikingNetwork;
    /// use plasticity_lab::{PlasticityTrainer, TrainingConfig};
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    /// let mut network = SpikingNetwork::with_dimensions(4, 2, 8);
    /// let mut rng = StdRng::seed_from_u64(42);
    /// let spikes = trainer
    ///     .train_step_with_rng(&mut network, &[0.25; 8], 0.2, &mut rng)
    ///     .unwrap();
    /// assert!(spikes.iter().all(|&i| i < 4));
    /// ```
    #[cfg_attr(test, inline(never))]
    pub fn train_step_with_rng<R: Rng + ?Sized>(
        &mut self,
        network: &mut SpikingNetwork,
        stimuli: &[f32],
        reward: f32,
        rng: &mut R,
    ) -> Result<Vec<usize>, TrainerError> {
        let modulators = self.admit_reward(network, reward)?;
        self.train_step_with_modulators_and_rng(network, stimuli, &modulators, rng)
    }

    /// Steps the network with explicit neuromodulators (e.g. from the limbic bridge).
    ///
    /// Does not apply scalar reward shaping; callers that already ran a critic
    /// should convert via `crate::to_neuromodulators` (`critic` feature; a
    /// plain code span, not a doc link — that item doesn't exist without the
    /// feature) and pass the result here.
    #[cfg_attr(test, inline(never))]
    pub fn train_step_with_modulators(
        &mut self,
        network: &mut SpikingNetwork,
        stimuli: &[f32],
        modulators: &NeuroModulators,
    ) -> Result<Vec<usize>, TrainerError> {
        network
            .step(stimuli, modulators)
            .map_err(TrainerError::Step)
    }

    /// Same as [`Self::train_step_with_modulators`], with a caller-supplied RNG.
    #[cfg_attr(test, inline(never))]
    pub fn train_step_with_modulators_and_rng<R: Rng + ?Sized>(
        &mut self,
        network: &mut SpikingNetwork,
        stimuli: &[f32],
        modulators: &NeuroModulators,
        rng: &mut R,
    ) -> Result<Vec<usize>, TrainerError> {
        network
            .step_with_rng(stimuli, modulators, rng)
            .map_err(TrainerError::Step)
    }

    /// Steps the network with a critic [`limbic_critic::ModulatorVector`].
    ///
    /// Converts via [`crate::bridge::to_neuromodulators`] then steps. Available only
    /// with the `critic` feature.
    #[cfg(feature = "critic")]
    #[cfg_attr(test, inline(never))]
    pub fn train_step_from_critic(
        &mut self,
        network: &mut SpikingNetwork,
        stimuli: &[f32],
        vector: &limbic_critic::ModulatorVector,
    ) -> Result<Vec<usize>, TrainerError> {
        self.train_step_with_modulators(
            network,
            stimuli,
            &crate::bridge::to_neuromodulators(vector),
        )
    }

    /// Replays a batch of generic training examples and returns aggregated metrics.
    ///
    /// Admission is atomic: every example is validated (dimensions, finite
    /// stimuli, finite reward) *before* the first `train_step`. A malformed
    /// sample at index `N` therefore cannot leave samples `0..N` applied.
    /// Examples are then processed in slice order, matching the historical
    /// sequential contract.
    ///
    /// This is the no-observer compatibility path: its step hook is a
    /// zero-sized, statically dispatched no-op, so it does not format or
    /// serialize telemetry or dynamically dispatch. For per-step callbacks see
    /// [`Self::run_session_with_observer`].
    ///
    /// # Errors
    ///
    /// - [`TrainerError::EmptyBatch`] if `data` is empty (no sample index).
    /// - [`TrainerError::NonFiniteReward`] if a reward is NaN or infinite.
    /// - [`TrainerError::InvalidSample`] if any example fails preflight; the
    ///   error names the first failing index and invariant. Network and trainer
    ///   state are unchanged.
    /// - [`TrainerError::Step`] if a network step fails after admission (for
    ///   example a `StepError` that cannot be seen from the example alone).
    #[cfg_attr(test, inline(never))]
    pub fn run_session(
        &mut self,
        network: &mut SpikingNetwork,
        data: &[TrainingExample],
    ) -> Result<TrainingSummary, TrainerError> {
        Self::replay_batch(
            network,
            data,
            |network, example| self.train_step(network, &example.stimuli, example.reward),
            &mut NoopObserver,
        )
    }

    /// Replays a batch using a caller-supplied RNG for every network step.
    ///
    /// Identical to [`Self::run_session`] except stochastic input spikes are
    /// drawn from `rng` instead of neuromod's thread-local generator. One RNG
    /// stream is used for the whole batch — it is not reseeded per example.
    /// A starting seed replays from the beginning; a mid-session resume needs
    /// that same generator already advanced through the prefix, not a fresh
    /// seed on a deserialized checkpoint.
    ///
    /// # Errors
    ///
    /// - [`TrainerError::EmptyBatch`] if `data` is empty.
    /// - [`TrainerError::NonFiniteReward`] if a reward is NaN or infinite.
    /// - [`TrainerError::InvalidSample`] if any stimulus has the wrong length
    ///   or contains a non-finite value.
    /// - [`TrainerError::Step`] if any network step fails.
    #[cfg_attr(test, inline(never))]
    pub fn run_session_with_rng<R: Rng + ?Sized>(
        &mut self,
        network: &mut SpikingNetwork,
        data: &[TrainingExample],
        rng: &mut R,
    ) -> Result<TrainingSummary, TrainerError> {
        Self::replay_batch(
            network,
            data,
            |network, example| {
                self.train_step_with_rng(network, &example.stimuli, example.reward, rng)
            },
            &mut NoopObserver,
        )
    }

    /// Rejects a non-finite `reward`, then maps it onto the network's modulators.
    fn admit_reward(
        &self,
        network: &SpikingNetwork,
        reward: f32,
    ) -> Result<NeuroModulators, TrainerError> {
        require_finite_reward(reward, None)?;
        Ok(self.modulators_for_reward(network, reward))
    }

    /// Computes the modulator vector `train_step` would pass into `network.step`.
    #[cfg_attr(test, inline(never))]
    fn modulators_for_reward(&self, network: &SpikingNetwork, reward: f32) -> NeuroModulators {
        let mut modulators: NeuroModulators = network.modulators;
        if !self.config.use_reward_modulation {
            return modulators;
        }

        let mapping = self.config.reward_mapping;
        // Positive reward shifts toward dopamine; negative toward norepinephrine
        // (stress/arousal). neuromod replaced the former cortisol field with
        // norepinephrine (see neuromod::NeuroModulators).
        let norepinephrine_gain = if reward > 0.0 {
            mapping.positive_norepinephrine_suppression()
        } else {
            mapping.negative_norepinephrine_gain()
        };
        modulators.dopamine =
            (modulators.dopamine + reward * mapping.dopamine_gain()).clamp(0.0, 1.0);
        modulators.norepinephrine =
            (modulators.norepinephrine - reward * norepinephrine_gain).clamp(0.0, 1.0);
        modulators
    }

    /// Admits `data`, then folds `step` over every example into a summary,
    /// notifying `observer` after each recorded step.
    fn replay_batch<F, O>(
        network: &mut SpikingNetwork,
        data: &[TrainingExample],
        mut step: F,
        observer: &mut O,
    ) -> Result<TrainingSummary, TrainerError>
    where
        F: FnMut(&mut SpikingNetwork, &TrainingExample) -> Result<Vec<usize>, TrainerError>,
        O: TrainingObserver,
    {
        let mut session = start_session(network, data)?;
        for (step_index, example) in data.iter().enumerate() {
            let spikes = step(network, example)?;
            session.record(example, &spikes);
            let summary = session.summary();
            let event = TrainingStepEvent {
                step_index,
                reward: example.reward,
                modulators: &network.modulators,
                spike_indices: &spikes,
                steps_processed: summary.steps_processed,
                total_spikes: summary.total_spikes,
            };
            observer.on_step(event).map_err(|cause| {
                observer_abort(step_index, summary.steps_processed, cause.to_string())
            })?;
        }
        Ok(session.finish(network))
    }

    /// Replays a batch like [`Self::run_session`], notifying `observer` after
    /// each successful network step.
    ///
    /// Exactly one [`TrainingStepEvent`] is delivered per completed step, in
    /// batch order. The event borrows spike indices and neuromodulator state;
    /// it does not expose mutable network access.
    ///
    /// If `observer` returns an error at step `N` (0-based), the session
    /// aborts before stepping example `N + 1`. The error reports `step_index`
    /// and the number of network steps that completed
    /// ([`TrainerError::Observer`]).
    ///
    /// The observer is a generic type parameter (monomorphized, not `dyn`), so
    /// a simple callback has no dynamic dispatch on the hot path. The
    /// no-observer [`Self::run_session`] path does not construct events.
    ///
    /// # Errors
    ///
    /// - [`TrainerError::EmptyBatch`] if `data` is empty (observer is not called).
    /// - [`TrainerError::NonFiniteReward`] or [`TrainerError::InvalidSample`] if
    ///   preflight rejects any example (observer is not called).
    /// - [`TrainerError::Step`] if a network step fails (observer is not called
    ///   for that failed step; earlier steps have already been observed).
    /// - [`TrainerError::Observer`] if `observer` returns an error.
    #[cfg_attr(test, inline(never))]
    pub fn run_session_with_observer<O: TrainingObserver>(
        &mut self,
        network: &mut SpikingNetwork,
        data: &[TrainingExample],
        observer: &mut O,
    ) -> Result<TrainingSummary, TrainerError> {
        Self::replay_batch(
            network,
            data,
            |network, example| self.train_step(network, &example.stimuli, example.reward),
            observer,
        )
    }
}

/// Deprecated alias for [`PlasticityTrainer`], also reachable via the full module path.
///
/// The crate-root alias (`plasticity_lab::SpikenautTrainer`) doesn't cover code that
/// imports via `plasticity_lab::trainer::SpikenautTrainer` directly — this re-export
/// closes that gap so both paths keep working during the migration window.
#[deprecated(
    note = "renamed to `PlasticityTrainer`; this alias will be removed in a future release"
)]
#[doc(hidden)]
pub use self::PlasticityTrainer as SpikenautTrainer;

#[cfg(test)]
mod tests;
