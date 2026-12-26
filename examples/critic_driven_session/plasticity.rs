// SPDX-License-Identifier: MIT OR Apache-2.0

//! Plasticity-state bit comparison shared by the critic-driven example and
//! the integration test crates.

#![allow(dead_code)]

use neuromod::SpikingNetwork;

/// Plasticity-controlled state as raw bits: modulators, R-STDP config,
/// thresholds, decay, weights, and eligibility traces.
pub fn plasticity_bits(network: &SpikingNetwork) -> Vec<u32> {
    let mut bits = [
        network.modulators.dopamine,
        network.modulators.serotonin,
        network.modulators.acetylcholine,
        network.modulators.norepinephrine,
        network.stdp_config.tau_eligibility,
        network.stdp_config.reward_lr,
        network.stdp_config.w_min,
        network.stdp_config.w_max,
    ]
    .map(f32::to_bits)
    .to_vec();
    // The per-step weight-normalization policy: a change here alters what
    // the next training step does to weights without touching any of the
    // values above.
    bits.push(u32::from(network.stdp_config.renormalize_weights));
    for neuron in &network.neurons {
        bits.extend([neuron.decay_rate, neuron.threshold, neuron.base_threshold].map(f32::to_bits));
        bits.extend(neuron.weights.iter().map(|w| w.to_bits()));
        bits.extend(
            neuron
                .eligibility
                .iter()
                .flat_map(|e| [e.value.to_bits(), e.tau.to_bits()]),
        );
    }
    bits
}
