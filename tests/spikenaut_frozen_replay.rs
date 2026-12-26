// SPDX-License-Identifier: MIT OR Apache-2.0

use neuromod::{NeuroModulators, SpikingNetwork};
use plasticity_lab::{PlasticityTrainer, TrainingConfig};
use rand::{SeedableRng, rngs::StdRng};

#[path = "../examples/critic_driven_session/plasticity.rs"]
mod plasticity;

const CHANNELS: usize = 16;
const SEED: u64 = 42;
const EXPECTED: [&[usize]; 5] = [&[], &[0], &[1], &[0], &[1]];

// The two readouts respond to hidden channels 12 and 13 respectively.
// A unit input crosses threshold in one tick, and a quiet start stays quiet.
fn readout() -> SpikingNetwork {
    let mut network = SpikingNetwork::with_dimensions(2, 0, CHANNELS);
    for (neuron, channel) in network.neurons.iter_mut().zip([12, 13]) {
        neuron.weights.fill(0.0);
        neuron.weights[channel] = 1.0;
        neuron.decay_rate = 1.0;
        neuron.threshold = 0.25;
        neuron.base_threshold = 0.25;
        neuron.eligibility[channel].value = 0.625;
    }
    network
}

#[test]
fn spikenaut_trace_replays_in_frozen_evaluation() {
    let trace: Vec<Vec<usize>> =
        serde_json::from_str(include_str!("../fixtures/spikenaut/hidden-spikes.json"))
            .expect("pinned Spikenaut trace");
    assert_eq!(trace.len(), EXPECTED.len());
    let stimuli: Vec<_> = trace
        .iter()
        .map(|spikes| {
            let mut input = [0.0; CHANNELS];
            for &channel in spikes {
                assert!(channel < CHANNELS, "out-of-range hidden channel {channel}");
                assert_eq!(input[channel], 0.0, "duplicate hidden channel {channel}");
                input[channel] = 1.0;
            }
            input
        })
        .collect();

    let modulators = NeuroModulators {
        dopamine: 1.0,
        ..NeuroModulators::default()
    };
    let replay = || {
        let mut network = readout();
        let plasticity_before = plasticity::plasticity_bits(&network);
        let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
        let mut rng = StdRng::seed_from_u64(SEED);
        for (tick, (input, expected)) in stimuli.iter().zip(EXPECTED).enumerate() {
            let spikes = trainer
                .eval_step_with_rng(&mut network, input, &modulators, &mut rng)
                .expect("valid frozen-evaluation tick");
            assert_eq!(spikes, expected, "tick {tick}");
            assert_eq!(network.global_step, tick as i64 + 1);
            assert_eq!(plasticity::plasticity_bits(&network), plasticity_before);
        }
        serde_json::to_value(&network).expect("final runtime state")
    };

    assert_eq!(replay(), replay());
}
