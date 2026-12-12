// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::trainer::session::record_step_spikes;

#[test]
fn run_session_empty_batch_errors() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    seed_nonzero_network_state(&mut network);
    let before = network_snapshot(&network);
    let config_before = trainer.config;

    let err = trainer
        .run_session(&mut network, &[])
        .expect_err("empty batch");
    assert!(matches!(err, TrainerError::EmptyBatch));
    assert_eq!(network_snapshot(&network), before);
    assert_eq!(trainer.config, config_before);
}

#[test]
fn run_session_reports_steps_and_avg_reward() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.25; 8],
            reward: 0.2,
        },
        TrainingExample {
            stimuli: vec![0.4; 8],
            reward: -0.1,
        },
    ];
    let summary = trainer.run_session(&mut network, &batch).expect("session");
    assert_eq!(summary.steps_processed, 2);
    assert!((summary.avg_reward - 0.05).abs() < 1e-5);
    assert_eq!(summary.threshold_drifts.len(), network.neurons.len());
}

fn assert_session_reward_mean(rewards: &[f32], expected: f32) {
    let batch: Vec<_> = rewards
        .iter()
        .map(|&reward| example(8, 0.0, reward))
        .collect();

    for use_reward_modulation in [false, true] {
        let mut trainer = PlasticityTrainer::new(TrainingConfig {
            use_reward_modulation,
            ..TrainingConfig::default()
        });
        let mut rng = StdRng::seed_from_u64(42);
        let mut observer = RecordingObserver::default();
        let summaries = [
            trainer.run_session(&mut small_network(), &batch).unwrap(),
            trainer
                .run_session_with_rng(&mut small_network(), &batch, &mut rng)
                .unwrap(),
            trainer
                .run_session_with_observer(&mut small_network(), &batch, &mut observer)
                .unwrap(),
        ];

        assert_eq!(
            summaries.each_ref().map(|summary| summary.avg_reward),
            [expected; 3],
            "ordinary, seeded, observer means; use_reward_modulation={use_reward_modulation}"
        );
        for summary in summaries {
            assert!(summary.avg_reward.is_finite());
            assert_eq!(summary.steps_processed, rewards.len());
        }
        assert_eq!(observer.rewards, rewards);
    }
}

#[test]
fn session_reward_mean_preserves_positive_max() {
    assert_session_reward_mean(&[f32::MAX, f32::MAX], f32::MAX);
}

#[test]
fn session_reward_mean_preserves_negative_max() {
    assert_session_reward_mean(&[-f32::MAX, -f32::MAX], -f32::MAX);
}

#[test]
fn session_reward_mean_cancels_extreme_rewards() {
    assert_session_reward_mean(&[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX], 0.0);
}

#[test]
fn session_reward_mean_preserves_mixed_sign_mean() {
    assert_session_reward_mean(&[1.0, -0.5, 0.25], 0.25);
}

#[test]
fn documented_nonzero_initialization_spikes_and_changes_weights() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = documented_learning_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.02],
            reward: 1.0,
        };
        8
    ];
    let mut rng = StdRng::seed_from_u64(0x5EED);

    let summary = trainer
        .run_session_with_rng(&mut network, &batch, &mut rng)
        .expect("documented learning session");

    assert!(
        summary.total_spikes > 0,
        "the documented network must spike"
    );
    assert!(
        summary
            .weight_drifts
            .iter()
            .flatten()
            .any(|delta| delta.abs() > 1e-5),
        "the documented network must show a measurable weight change"
    );
    assert!(
        network
            .neurons
            .iter()
            .flat_map(|neuron| neuron.weights.iter())
            .all(|weight| weight.is_finite())
    );
}

// neuromod's `SpikingNetwork::step` only consults RNG to decide, per channel,
// whether to stamp an input spike time — and only when `|stimulus| > 0.01`
// (see engine.rs). Below that magnitude, step() is a pure function of network
// state and inputs. These tests stay on that non-RNG path as a deterministic
// baseline. Above-threshold replay with a caller-injected RNG is covered in
// `crate::replay`.

#[test]
fn train_step_is_deterministic_for_subthreshold_stimuli() {
    let stimuli = vec![0.005; 8];

    let mut trainer_a = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_a = small_network();
    let spikes_a = trainer_a
        .train_step(&mut network_a, &stimuli, 0.4)
        .expect("step a");

    let mut trainer_b = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_b = small_network();
    let spikes_b = trainer_b
        .train_step(&mut network_b, &stimuli, 0.4)
        .expect("step b");

    assert_eq!(spikes_a, spikes_b);
    assert_eq!(network_a.get_thresholds(), network_b.get_thresholds());
    assert_eq!(network_a.modulators.dopamine, network_b.modulators.dopamine);
    assert_eq!(
        network_a.modulators.norepinephrine,
        network_b.modulators.norepinephrine
    );
}

#[test]
fn run_session_is_deterministic_for_subthreshold_stimuli() {
    let batch = vec![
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
    ];

    let mut trainer_a = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_a = small_network();
    let summary_a = trainer_a
        .run_session(&mut network_a, &batch)
        .expect("session a");

    let mut trainer_b = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_b = small_network();
    let summary_b = trainer_b
        .run_session(&mut network_b, &batch)
        .expect("session b");

    assert_eq!(summary_a.steps_processed, summary_b.steps_processed);
    assert_eq!(summary_a.total_spikes, summary_b.total_spikes);
    assert_eq!(summary_a.per_neuron_spikes, summary_b.per_neuron_spikes);
    assert_eq!(summary_a.threshold_drifts, summary_b.threshold_drifts);
    assert_eq!(summary_a.weight_drifts, summary_b.weight_drifts);
    assert_eq!(summary_a.avg_reward, summary_b.avg_reward);
}

#[test]
fn run_session_summary_shapes_match_network_topology() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.2; 8],
            reward: 0.1,
        },
        TrainingExample {
            stimuli: vec![0.3; 8],
            reward: 0.2,
        },
    ];
    let summary = trainer.run_session(&mut network, &batch).expect("session");

    assert_eq!(summary.per_neuron_spikes.len(), network.neurons.len());
    assert_eq!(summary.threshold_drifts.len(), network.neurons.len());
    assert_eq!(summary.weight_drifts.len(), network.neurons.len());
    for weights in &summary.weight_drifts {
        assert_eq!(weights.len(), network.num_channels);
    }
}

#[test]
fn run_session_total_spikes_matches_sum_of_per_neuron_spikes() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.5; 8],
            reward: 0.5,
        },
        TrainingExample {
            stimuli: vec![0.6; 8],
            reward: -0.4,
        },
        TrainingExample {
            stimuli: vec![0.1; 8],
            reward: 0.0,
        },
    ];
    let summary = trainer.run_session(&mut network, &batch).expect("session");

    let summed: u64 = summary.per_neuron_spikes.iter().sum();
    assert_eq!(summary.total_spikes, summed);
}

#[test]
fn run_session_rejects_nan_in_late_sample_atomically() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    seed_nonzero_network_state(&mut network);
    let before = network_snapshot(&network);
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.4,
        },
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: f32::NAN,
        },
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.2,
        },
    ];
    let err = trainer
        .run_session(&mut network, &batch)
        .expect_err("late non-finite reward");

    assert_eq!(err, TrainerError::NonFiniteReward { index: Some(1) });
    assert_eq!(network_snapshot(&network), before);
}

#[test]
fn record_step_spikes_ignores_out_of_range_indices() {
    let mut summary = TrainingSummary {
        per_neuron_spikes: vec![0, 0],
        ..TrainingSummary::default()
    };
    record_step_spikes(&mut summary, &[0, 99, 1]);
    assert_eq!(summary.total_spikes, 3);
    assert_eq!(summary.per_neuron_spikes, vec![1, 1]);
}
