// SPDX-License-Identifier: MIT OR Apache-2.0

use neuromod::{RmStdpConfig, SpikingNetwork};
use plasticity_lab::{PlasticityTrainer, RewardMapping, TrainingConfig, TrainingExample};
use rand::{RngExt, SeedableRng, rngs::SmallRng};

#[path = "../src/input.rs"]
mod input;
use input::{Dataset, Plan, Split};

fn training_ticks(data: &Dataset, plan: &Plan) -> Vec<TrainingExample> {
    let mut ticks = Vec::new();
    for sample in data.samples.iter().filter(|s| s.split == Split::Train) {
        for spikes in &sample.spikes {
            let mut stimuli = vec![0.0; data.pin.channels];
            for &channel in spikes {
                stimuli[channel] = plan.input_probability;
            }
            ticks.push(TrainingExample {
                stimuli,
                reward: 0.0,
            });
        }
        for delay in 0..=plan.delay_ticks {
            ticks.push(TrainingExample {
                stimuli: vec![0.0; data.pin.channels],
                reward: if delay == plan.delay_ticks {
                    2.0 * f32::from(sample.label) - 1.0
                } else {
                    0.0
                },
            });
        }
    }
    ticks
}

const INITIAL_WEIGHT: f32 = 0.04;

fn readout(channels: usize, plan: &Plan) -> SpikingNetwork {
    let mut network = SpikingNetwork::with_dimensions(1, 0, channels);
    network.set_rm_stdp_config(RmStdpConfig {
        reward_lr: plan.reward_lr,
        renormalize_weights: false,
        ..RmStdpConfig::default()
    });
    let neuron = &mut network.neurons[0];
    neuron.weights.fill(INITIAL_WEIGHT);
    neuron.base_threshold = plan.threshold;
    neuron.threshold = plan.threshold;
    network
}

fn next_draws(rng: &SmallRng) -> [u64; 4] {
    rng.clone().random()
}

#[test]
fn resume_during_synfire_reward_delay() {
    let data = Dataset::load(
        include_bytes!("../../fixtures/external/synfire.pin.json"),
        include_bytes!("../../fixtures/external/synfire.json"),
    )
    .unwrap();
    let plan = Plan::parse(include_bytes!("../probe.json")).unwrap();
    let ticks = training_ticks(&data, &plan);
    let config = TrainingConfig::default()
        .with_reward_mapping(RewardMapping::builder().dopamine_gain(1.0).build().unwrap());
    let initial_rng = SmallRng::seed_from_u64(plan.seeds[0]);
    let mut full = readout(data.pin.channels, &plan);
    let mut full_rng = initial_rng.clone();
    let mut trainer = PlasticityTrainer::new(config);
    let expected: Vec<_> = ticks
        .iter()
        .map(|tick| {
            trainer
                .train_step_with_rng(&mut full, &tick.stimuli, tick.reward, &mut full_rng)
                .unwrap()
        })
        .collect();

    // Stop inside the second delay. The immutable tick stream owns the pending payout.
    let payout = 2 * (data.pin.ticks + plan.delay_ticks + 1) - 1;
    let split = payout - 1;
    assert_eq!(ticks[split].reward, 0.0);
    assert_eq!(ticks[payout].reward, 1.0);
    let (snapshot, mut rng) = {
        let mut network = readout(data.pin.channels, &plan);
        let mut trainer = PlasticityTrainer::new(config);
        let mut rng = initial_rng.clone();
        let prefix = trainer
            .run_session_with_rng(&mut network, &ticks[..split], &mut rng)
            .unwrap();
        assert_eq!(prefix.steps_processed, split);
        assert_ne!(next_draws(&rng), next_draws(&initial_rng));
        assert!(
            network.neurons[0]
                .eligibility
                .iter()
                .any(|t| t.value.abs() > 0.0)
        );
        let state = (network, trainer.config, prefix.steps_processed);
        (serde_json::to_vec(&state).unwrap(), rng)
    };

    let (mut resumed, restored, cursor): (SpikingNetwork, TrainingConfig, usize) =
        serde_json::from_slice(&snapshot).unwrap();
    let mut trainer = PlasticityTrainer::new(restored);
    let before = resumed.neurons[0].weights.clone();
    let at_split = next_draws(&rng);
    assert!(expected[cursor..].iter().any(|spikes| !spikes.is_empty()));
    for (i, tick) in ticks.iter().enumerate().skip(cursor) {
        let spikes = trainer
            .train_step_with_rng(&mut resumed, &tick.stimuli, tick.reward, &mut rng)
            .unwrap();
        assert_eq!(spikes, expected[i], "tick {i}");
        if i == payout {
            assert!(
                resumed.neurons[0]
                    .weights
                    .iter()
                    .zip(&before)
                    .any(|(w, w0)| (w - w0).abs() > 1e-5)
            );
        }
    }
    assert_eq!(resumed.global_step, ticks.len() as i64);
    assert!(
        resumed.neurons[0]
            .weights
            .iter()
            .any(|w| (w - INITIAL_WEIGHT).abs() > 1e-5)
    );
    assert_ne!(next_draws(&rng), at_split);
    assert_eq!(
        serde_json::to_string(&resumed).unwrap(),
        serde_json::to_string(&full).unwrap()
    );
    assert_eq!(next_draws(&rng), next_draws(&full_rng));
}
