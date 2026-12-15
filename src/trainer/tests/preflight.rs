// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn batch_preflight_is_atomic_when_final_sample_is_invalid() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    seed_nonzero_network_state(&mut network);
    let before = network_snapshot(&network);
    let config_before = trainer.config;
    let global_step_before = network.global_step;
    let eligibility_before = eligibility_values(&network);
    let weights_before = weight_values(&network);

    let batch = vec![
        example(8, 0.4, 0.5),
        example(8, 0.6, -0.2),
        example(3, 0.3, 0.1),
    ];
    let err = trainer
        .run_session(&mut network, &batch)
        .expect_err("late malformed sample must reject the batch");

    assert_eq!(
        err,
        TrainerError::InvalidSample {
            index: 2,
            reason: SampleInvariant::StimulusLenMismatch {
                expected: 8,
                got: 3,
            },
        }
    );
    assert_eq!(
        err.to_string(),
        "invalid sample 2: stimulus length mismatch: expected 8, got 3"
    );
    assert_eq!(network.global_step, global_step_before);
    assert_eq!(eligibility_values(&network), eligibility_before);
    assert_eq!(weight_values(&network), weights_before);
    assert_eq!(network_snapshot(&network), before);
    assert_eq!(trainer.config, config_before);
}

#[test]
fn batch_preflight_reports_first_invalid_sample() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        valid_example(),
        TrainingExample {
            stimuli: vec![0.2; 5],
            reward: 0.1,
        },
        TrainingExample {
            stimuli: vec![f32::NAN; 8],
            reward: 0.1,
        },
    ];
    let err = trainer
        .run_session(&mut network, &batch)
        .expect_err("first invalid sample wins");
    assert!(matches!(
        err,
        TrainerError::InvalidSample {
            index: 1,
            reason: SampleInvariant::StimulusLenMismatch {
                expected: 8,
                got: 5
            },
        }
    ));
}

#[test]
fn batch_preflight_rejects_non_finite_stimulus() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    seed_nonzero_network_state(&mut network);
    let before = network_snapshot(&network);

    let mut stimuli = vec![0.2; 8];
    stimuli[4] = f32::INFINITY;
    let batch = vec![
        valid_example(),
        TrainingExample {
            stimuli,
            reward: 0.1,
        },
    ];
    let err = trainer
        .run_session(&mut network, &batch)
        .expect_err("non-finite stimulus");
    assert_eq!(
        err,
        TrainerError::InvalidSample {
            index: 1,
            reason: SampleInvariant::NonFiniteStimulus { channel: 4 },
        }
    );
    assert_eq!(network_snapshot(&network), before);
}

#[test]
fn batch_preflight_rejects_every_non_finite_reward_with_index() {
    for reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
        let mut network = small_network();
        seed_nonzero_network_state(&mut network);
        let before = network_snapshot(&network);

        let batch = vec![
            valid_example(),
            TrainingExample {
                stimuli: vec![0.2; 8],
                reward,
            },
        ];
        let err = trainer
            .run_session(&mut network, &batch)
            .expect_err("non-finite reward");
        assert_eq!(err, TrainerError::NonFiniteReward { index: Some(1) });
        assert_eq!(network_snapshot(&network), before);
    }
}

#[test]
fn seeded_batch_rejects_non_finite_reward_before_advancing_rng() {
    for reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
        let mut network = small_network();
        seed_nonzero_network_state(&mut network);
        let before = network_snapshot(&network);
        let batch = vec![valid_example(), example(8, 0.2, reward)];
        let mut rng = StdRng::seed_from_u64(91);
        let untouched_rng = StdRng::seed_from_u64(91);

        let err = trainer
            .run_session_with_rng(&mut network, &batch, &mut rng)
            .expect_err("preflight rejects before the first random draw");

        assert_eq!(err, TrainerError::NonFiniteReward { index: Some(1) });
        assert_eq!(network_snapshot(&network), before);
        assert_eq!(rng, untouched_rng);
    }
}

#[test]
fn valid_batch_preserves_sample_ordering_and_avg_reward() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let batch = vec![
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.4,
        },
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: -0.1,
        },
        TrainingExample {
            stimuli: vec![0.005; 8],
            reward: 0.0,
        },
    ];
    let summary = trainer
        .run_session(&mut network, &batch)
        .expect("valid batch");
    assert_eq!(summary.steps_processed, batch.len());
    assert!((summary.avg_reward - 0.1).abs() < 1e-5);
}
