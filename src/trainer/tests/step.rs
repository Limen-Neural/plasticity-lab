// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use neuromod::StepError;

#[test]
fn train_step_with_reward_modulation_succeeds() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let stimuli = vec![0.2; 8];
    let spikes = trainer
        .train_step(&mut network, &stimuli, 0.5)
        .expect("positive reward step");
    let _ = spikes;
    let _ = trainer
        .train_step(&mut network, &stimuli, -0.3)
        .expect("negative reward step");
}

#[test]
fn train_step_without_reward_modulation_succeeds() {
    let config = TrainingConfig {
        use_reward_modulation: false,
        ..TrainingConfig::default()
    };
    let mut trainer = PlasticityTrainer::new(config);
    let mut network = small_network();
    let stimuli = vec![0.2; 8];
    trainer
        .train_step(&mut network, &stimuli, 0.9)
        .expect("step with modulation disabled");
}

#[test]
fn train_step_rejects_every_non_finite_reward_before_mutation() {
    for reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut network = small_network();
        seed_nonzero_network_state(&mut network);
        let before = network_snapshot(&network);
        let mut trainer = PlasticityTrainer::new(TrainingConfig::default());

        let err = trainer
            .train_step(&mut network, &[0.2; 8], reward)
            .expect_err("non-finite reward");

        assert_eq!(err, TrainerError::NonFiniteReward { index: None });
        assert_eq!(network_snapshot(&network), before);
    }
}

#[test]
fn non_finite_reward_display_names_batch_index_when_available() {
    assert_eq!(
        TrainerError::NonFiniteReward { index: None }.to_string(),
        "non-finite reward"
    );
    assert_eq!(
        TrainerError::NonFiniteReward { index: Some(7) }.to_string(),
        "non-finite reward at sample 7"
    );
}

#[test]
fn seeded_train_step_rejects_non_finite_reward_before_advancing_rng() {
    for reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut network = small_network();
        seed_nonzero_network_state(&mut network);
        let before = network_snapshot(&network);
        let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
        let mut rng = StdRng::seed_from_u64(42);
        let untouched_rng = StdRng::seed_from_u64(42);

        let err = trainer
            .train_step_with_rng(&mut network, &[0.2; 8], reward, &mut rng)
            .expect_err("non-finite reward");

        assert_eq!(err, TrainerError::NonFiniteReward { index: None });
        assert_eq!(network_snapshot(&network), before);
        assert_eq!(rng, untouched_rng);
    }
}

#[test]
fn reward_modulation_disabled_still_rejects_non_finite_reward() {
    let config = TrainingConfig {
        use_reward_modulation: false,
        ..TrainingConfig::default()
    };
    let mut trainer = PlasticityTrainer::new(config);
    let mut network = small_network();
    let before = network_snapshot(&network);

    let err = trainer
        .train_step(&mut network, &[0.2; 8], f32::INFINITY)
        .expect_err("invalid environment input is independent of modulation policy");

    assert_eq!(err, TrainerError::NonFiniteReward { index: None });
    assert_eq!(network_snapshot(&network), before);
}

/// Applies one default-config scalar step from a 0.5/0.5 baseline and returns
/// the resulting `(dopamine, norepinephrine)`.
fn modulators_after_reward(reward: f32) -> (f32, f32) {
    let mut network = small_network();
    network.modulators.dopamine = 0.5;
    network.modulators.norepinephrine = 0.5;

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    trainer
        .train_step(&mut network, &[0.2; 8], reward)
        .expect("train_step");
    (
        network.modulators.dopamine,
        network.modulators.norepinephrine,
    )
}

#[test]
fn positive_reward_raises_dopamine_lowers_norepinephrine() {
    let (dopamine, norepinephrine) = modulators_after_reward(1.0);

    assert!((dopamine - 0.6).abs() < 1e-5);
    assert!((norepinephrine - 0.45).abs() < 1e-5);
}

#[test]
fn negative_reward_raises_norepinephrine_lowers_dopamine() {
    let (dopamine, norepinephrine) = modulators_after_reward(-1.0);

    // dopamine += reward * 0.1 → 0.5 - 0.1 = 0.4
    // norepinephrine -= reward * 0.2 → 0.5 - (-0.2) = 0.7
    assert!((dopamine - 0.4).abs() < 1e-5);
    assert!((norepinephrine - 0.7).abs() < 1e-5);
}

#[test]
fn custom_reward_mapping_controls_each_scalar_modulator_delta() {
    let mapping = RewardMapping::builder()
        .dopamine_gain(0.3)
        .positive_norepinephrine_suppression(0.4)
        .negative_norepinephrine_gain(0.5)
        .build()
        .expect("valid mapping");
    // Keep the v0.3.0 JSON literal independent of the current serializer.
    let config: TrainingConfig = serde_json::from_str(
        r#"{
            "use_reward_modulation": true,
            "reward_mapping": {
                "dopamine_gain": 0.3,
                "positive_norepinephrine_suppression": 0.4,
                "negative_norepinephrine_gain": 0.5
            }
        }"#,
    )
    .expect("v0.3.0 custom reward mapping");
    assert_eq!(
        config,
        TrainingConfig::default().with_reward_mapping(mapping)
    );

    for (reward, dopamine, norepinephrine) in [
        (0.5, 0.65, 0.3),
        (-0.5, 0.35, 0.75),
        (0.0, 0.5, 0.5),
        (f32::MAX, 1.0, 0.0),
        (f32::MIN, 0.0, 1.0),
    ] {
        let mut network = small_network();
        network.modulators = NeuroModulators {
            dopamine: 0.5,
            norepinephrine: 0.5,
            serotonin: 0.21,
            acetylcholine: 0.18,
        };
        let mut rng = StdRng::seed_from_u64(42);
        PlasticityTrainer::new(config)
            .train_step_with_rng(&mut network, &[0.005; 8], reward, &mut rng)
            .expect("finite reward");
        let mods = network.modulators;
        assert!((mods.dopamine - dopamine).abs() < 1e-5, "reward {reward}");
        assert!(
            (mods.norepinephrine - norepinephrine).abs() < 1e-5,
            "reward {reward}"
        );
        assert_eq!(mods.serotonin, 0.21);
        assert_eq!(mods.acetylcholine, 0.18);
    }
}

#[test]
fn train_step_with_modulators_applies_explicit_state() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let mods = NeuroModulators {
        dopamine: 0.9,
        serotonin: 0.1,
        acetylcholine: 0.5,
        norepinephrine: 0.3,
    };
    trainer
        .train_step_with_modulators(&mut network, &[0.2; 8], &mods)
        .expect("explicit modulators");
    assert!((network.modulators.dopamine - 0.9).abs() < 1e-5);
    assert!((network.modulators.norepinephrine - 0.3).abs() < 1e-5);
}

#[cfg(feature = "critic")]
#[test]
fn train_step_from_critic_uses_bridge() {
    use limbic_critic::ModulatorVector;

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let vector = ModulatorVector::new(0.65, 0.2, 0.4, 0.15);
    trainer
        .train_step_from_critic(&mut network, &[0.2; 8], &vector)
        .expect("from critic");
    assert!((network.modulators.dopamine - 0.65).abs() < 1e-5);
    assert!((network.modulators.serotonin - 0.2).abs() < 1e-5);
    assert!((network.modulators.acetylcholine - 0.4).abs() < 1e-5);
    assert!((network.modulators.norepinephrine - 0.15).abs() < 1e-5);
}

#[test]
#[allow(deprecated)]
fn spikenaut_trainer_module_path_alias_still_constructs() {
    let _trainer = crate::trainer::SpikenautTrainer::new(TrainingConfig::default());
}

#[test]
fn train_step_wraps_step_error_on_length_mismatch() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    assert_input_len_mismatch(
        trainer.train_step(&mut network, &[0.2; 3], 0.1),
        "single-step error is wrapped consistently",
    );
}

#[test]
fn explicit_modulator_step_wraps_step_error_on_length_mismatch() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    assert_input_len_mismatch(
        trainer.train_step_with_modulators(&mut network, &[0.2; 3], &NeuroModulators::default()),
        "explicit-modulator error is wrapped consistently",
    );
}

#[test]
fn seeded_explicit_modulator_step_wraps_step_error_on_length_mismatch() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    let mut rng = StdRng::seed_from_u64(3);
    assert_input_len_mismatch(
        trainer.train_step_with_modulators_and_rng(
            &mut network,
            &[0.2; 3],
            &NeuroModulators::default(),
            &mut rng,
        ),
        "seeded explicit-modulator error is wrapped consistently",
    );
}

#[cfg(feature = "critic")]
#[test]
fn critic_step_wraps_step_error_on_length_mismatch() {
    use limbic_critic::ModulatorVector;

    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = small_network();
    assert_input_len_mismatch(
        trainer.train_step_from_critic(&mut network, &[0.2; 3], &ModulatorVector::default()),
        "critic error is wrapped consistently",
    );
}

fn assert_input_len_mismatch(result: Result<Vec<usize>, TrainerError>, context: &str) {
    let err = result.expect_err(context);
    assert!(matches!(
        err,
        TrainerError::Step(StepError::InputLenMismatch {
            expected: 8,
            got: 3
        })
    ));
}
