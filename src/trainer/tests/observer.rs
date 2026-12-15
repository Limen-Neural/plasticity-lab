// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::trainer::error::observer_abort;

#[test]
fn observer_session_rejects_non_finite_reward_before_any_callback() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    seed_nonzero_network_state(&mut network);
    let before = network_snapshot(&network);
    let mut observer = RecordingObserver::default();
    observer
        .on_step(TrainingStepEvent {
            step_index: 0,
            reward: 0.4,
            modulators: &network.modulators,
            spike_indices: &[1],
            steps_processed: 1,
            total_spikes: 1,
        })
        .expect("record prior history");
    let history = observer.clone();

    for reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let batch = [valid_example(), example(8, 0.005, reward)];
        let err = trainer
            .run_session_with_observer(&mut network, &batch, &mut observer)
            .expect_err("observer session preflight");

        assert_eq!(err, TrainerError::NonFiniteReward { index: Some(1) });
        assert_eq!(observer, history);
        assert_eq!(network_snapshot(&network), before);
    }
}

#[test]
fn run_session_with_observer_event_count_and_order_match_summary() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = subthreshold_batch();
    let mut observer = RecordingObserver::default();

    let summary = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect("session");

    assert_eq!(summary.steps_processed, batch.len());
    assert_eq!(observer.step_indices, vec![0, 1, 2]);
    assert_eq!(observer.steps_processed, vec![1, 2, 3]);
    assert_eq!(observer.rewards.len(), summary.steps_processed);
    assert!((observer.rewards[0] - 0.3).abs() < 1e-5);
    assert!((observer.rewards[1] + 0.2).abs() < 1e-5);
    assert_eq!(observer.rewards[2], 0.0);
}

#[test]
fn run_session_with_observer_spike_totals_match_summary() {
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
    let mut observer = RecordingObserver::default();
    let summary = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect("session");

    let captured: u64 = observer.spike_counts.iter().map(|&n| n as u64).sum();
    assert_eq!(captured, summary.total_spikes);
    assert_eq!(
        observer.running_totals.last().copied().unwrap_or(0),
        summary.total_spikes
    );
    let summed: u64 = summary.per_neuron_spikes.iter().sum();
    assert_eq!(summary.total_spikes, summed);
}

#[test]
fn observer_failure_at_step_n_reports_index_and_does_not_see_n_plus_one() {
    let batch = subthreshold_batch();
    let fail_at = 1usize;

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let mut observer = FailAt {
        fail_at,
        seen: Vec::new(),
    };
    let err = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect_err("observer failure");

    match &err {
        TrainerError::Observer {
            step_index,
            steps_processed,
            cause,
        } => {
            assert_eq!(*step_index, fail_at);
            assert_eq!(*steps_processed, fail_at + 1);
            assert!(cause.contains("injected observer failure"));
        }
        other => panic!("expected Observer error, got {other:?}"),
    }
    let displayed = err.to_string();
    assert!(displayed.contains("step 1"));
    assert!(displayed.contains("injected observer failure"));
    assert_eq!(observer.seen, vec![0, 1]);
}

#[test]
fn observer_failure_at_step_n_stops_before_n_plus_one() {
    let batch = subthreshold_batch();
    let fail_at = 1usize;

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let mut observer = FailAt {
        fail_at,
        seen: Vec::new(),
    };
    trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect_err("observer failure");

    let mut prefix_trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut prefix_network = small_network();
    prefix_trainer
        .run_session(&mut prefix_network, &batch[..=fail_at])
        .expect("prefix session");
    assert_networks_match(&network, &prefix_network);

    let mut extra_trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut extra_network = small_network();
    extra_trainer
        .run_session(&mut extra_network, &batch[..=fail_at + 1])
        .expect("prefix plus one");
    assert_ne!(network.global_step, extra_network.global_step);
}

#[test]
fn run_session_matches_noop_observer_path() {
    let batch = subthreshold_batch();

    let mut trainer_a = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_a = small_network();
    let summary_a = trainer_a
        .run_session(&mut network_a, &batch)
        .expect("no observer");

    let mut trainer_b = PlasticityTrainer::new(TrainingConfig::default());
    let mut network_b = small_network();
    let mut observer = RecordingObserver::default();
    let summary_b = trainer_b
        .run_session_with_observer(&mut network_b, &batch, &mut observer)
        .expect("recording observer");

    assert_summaries_match(&summary_a, &summary_b);
    assert_networks_match(&network_a, &network_b);
    assert_eq!(observer.step_indices.len(), summary_a.steps_processed);
}

#[test]
fn run_session_with_closure_observer_records_step_indices() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = subthreshold_batch();
    let mut seen = Vec::new();
    let mut observer = |event: TrainingStepEvent<'_>| -> Result<(), &'static str> {
        seen.push(event.step_index);
        Ok(())
    };
    let summary = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect("closure observer session");
    assert_eq!(seen, vec![0, 1, 2]);
    assert_eq!(summary.steps_processed, 3);
}

#[test]
fn empty_batch_does_not_call_observer() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let mut observer = RecordingObserver::default();
    let err = trainer
        .run_session_with_observer(&mut network, &[], &mut observer)
        .expect_err("empty batch");
    assert!(matches!(err, TrainerError::EmptyBatch));
    assert!(observer.step_indices.is_empty());
}

#[test]
fn failed_preflight_does_not_emit_observer_event() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.1,
        },
        TrainingExample {
            stimuli: vec![0.005; 3],
            reward: 0.2,
        },
    ];
    let mut observer = RecordingObserver::default();
    let err = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect_err("input length mismatch");
    assert!(matches!(
        err,
        TrainerError::InvalidSample {
            index: 1,
            reason: SampleInvariant::StimulusLenMismatch {
                expected: 8,
                got: 3,
            }
        }
    ));
    assert!(observer.step_indices.is_empty());
}

#[test]
fn observer_sees_modulators_applied_by_the_step() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    network.modulators.dopamine = 0.5;
    network.modulators.norepinephrine = 0.5;
    let batch = vec![TrainingExample {
        stimuli: vec![0.005; 8],
        reward: 1.0,
    }];
    let mut observer = RecordingObserver::default();
    trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .expect("session");

    assert_eq!(observer.dopamine.len(), 1);
    assert!((observer.dopamine[0] - 0.6).abs() < 1e-5);
    assert!((observer.norepinephrine[0] - 0.45).abs() < 1e-5);
    assert!((network.modulators.dopamine - observer.dopamine[0]).abs() < 1e-5);
    assert!((network.modulators.norepinephrine - observer.norepinephrine[0]).abs() < 1e-5);
}

#[test]
fn observer_abort_preserves_step_index_and_cause() {
    let err = observer_abort(2, 3, "boom".to_string());
    match &err {
        TrainerError::Observer {
            step_index,
            steps_processed,
            cause,
        } => {
            assert_eq!(*step_index, 2);
            assert_eq!(*steps_processed, 3);
            assert_eq!(cause, "boom");
        }
        other => panic!("expected Observer error, got {other:?}"),
    }
    assert!(err.to_string().contains("step 2"));
}
