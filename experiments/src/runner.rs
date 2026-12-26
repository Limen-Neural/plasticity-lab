// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::input::{Dataset, Plan, Sample, Split};
use crate::plasticity::plasticity_bits;
use neuromod::{NeuroModulators, RmStdpConfig, SpikingNetwork};
use plasticity_lab::{PlasticityTrainer, RewardMapping, TrainingConfig};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{error::Error, io::Write};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Condition {
    Untrained,
    Aligned,
    Reversed,
    Shuffled,
    Shifted,
    ModulationDisabled,
    FinalRewardOnly,
}

const CONDITIONS: [Condition; 7] = [
    Condition::Untrained,
    Condition::Aligned,
    Condition::Reversed,
    Condition::Shuffled,
    Condition::Shifted,
    Condition::ModulationDisabled,
    Condition::FinalRewardOnly,
];

fn rewards(training: &[&Sample], condition: Condition, seed: u64) -> Vec<f32> {
    let mut values: Vec<_> = training
        .iter()
        .map(|s| 2.0 * f32::from(s.label) - 1.0)
        .collect();
    match condition {
        Condition::Reversed => values.iter_mut().for_each(|v| *v = -*v),
        Condition::Shuffled => {
            let mut rng = StdRng::seed_from_u64(seed ^ 0x5AFF);
            let aligned = values.clone();
            // A balanced training split always has at least two assignments.
            while values == aligned {
                values.shuffle(&mut rng);
            }
        }
        Condition::FinalRewardOnly => values[..training.len() - 1].fill(0.0),
        _ => {}
    }
    values
}

fn readout(channels: usize, plan: &Plan, seed: u64) -> SpikingNetwork {
    let mut net = SpikingNetwork::with_dimensions(1, 0, channels);
    net.set_rm_stdp_config(RmStdpConfig {
        reward_lr: plan.reward_lr,
        renormalize_weights: false,
        ..RmStdpConfig::default()
    });
    let neuron = &mut net.neurons[0];
    neuron.base_threshold = plan.threshold;
    neuron.threshold = plan.threshold;
    let mut init = StdRng::seed_from_u64(seed ^ 0x1A17);
    for weight in &mut neuron.weights {
        *weight = init.random_range(0.01..0.06);
    }
    net
}

#[derive(Serialize)]
struct Output<'a> {
    id: &'a str,
    split: Split,
    label: u8,
    input_count: usize,
    ticks: usize,
    spike_ticks: Vec<usize>,
    spike_count: usize,
    silent: bool,
    saturated: bool,
}

fn output(sample: &Sample, ticks: usize, spike_ticks: Vec<usize>) -> Output<'_> {
    let count = spike_ticks.len();
    Output {
        id: &sample.id,
        split: sample.split,
        label: sample.label,
        input_count: sample.spikes.iter().map(Vec::len).sum(),
        ticks,
        spike_ticks,
        spike_count: count,
        silent: count == 0,
        saturated: count == ticks,
    }
}

struct Session<'a> {
    net: SpikingNetwork,
    trainer: PlasticityTrainer,
    plan: &'a Plan,
    rng: StdRng,
    input: Vec<f32>,
    frozen_ticks_checked: usize,
}

impl<'a> Session<'a> {
    fn new(channels: usize, plan: &'a Plan, seed: u64, condition: Condition) -> Self {
        let trainer = PlasticityTrainer::new(TrainingConfig {
            use_reward_modulation: condition != Condition::ModulationDisabled,
            reward_mapping: RewardMapping::builder().dopamine_gain(1.0).build().unwrap(),
        });
        Self {
            net: readout(channels, plan, seed),
            trainer,
            plan,
            rng: StdRng::seed_from_u64(seed),
            input: vec![0.0; channels],
            frozen_ticks_checked: 0,
        }
    }

    fn encode(&mut self, channels: &[usize]) {
        self.input.fill(0.0);
        for &index in channels {
            self.input[index] = self.plan.input_probability;
        }
    }

    fn train<'s>(&mut self, sample: &'s Sample, reward: f32, payout: usize) -> Result<Output<'s>> {
        self.net.reset();
        let ticks = sample.spikes.len() + self.plan.delay_ticks + 1;
        let mut fired = Vec::new();
        for tick in 0..ticks {
            self.encode(sample.spikes.get(tick).map_or(&[], Vec::as_slice));
            let value = if tick == payout { reward } else { 0.0 };
            let spikes = self.trainer.train_step_with_rng(
                &mut self.net,
                &self.input,
                value,
                &mut self.rng,
            )?;
            if !spikes.is_empty() {
                fired.push(tick);
            }
            // Keep the pulse one tick wide even when it moves earlier.
            if tick == payout {
                self.net.modulators = NeuroModulators::default();
            }
        }
        Ok(output(sample, ticks, fired))
    }

    fn reset_runtime(&mut self) {
        let modulators = self.net.modulators;
        let eligibility = self.net.neurons[0].eligibility.clone();
        self.net.reset();
        self.net.modulators = modulators;
        self.net.neurons[0].eligibility = eligibility;
    }

    fn evaluate<'s>(&mut self, sample: &'s Sample, frozen: &[u32]) -> Result<Output<'s>> {
        self.reset_runtime();
        let mut fired = Vec::new();
        for (tick, row) in sample.spikes.iter().enumerate() {
            self.encode(row);
            let spikes = self.trainer.eval_step_with_rng(
                &mut self.net,
                &self.input,
                &NeuroModulators::default(),
                &mut self.rng,
            )?;
            if !spikes.is_empty() {
                fired.push(tick);
            }
            if plasticity_bits(&self.net) != frozen {
                return Err(format!("frozen state drift in {} at tick {tick}", sample.id).into());
            }
            self.frozen_ticks_checked += 1;
        }
        Ok(output(sample, sample.spikes.len(), fired))
    }
}

fn train_trials<'a>(
    session: &mut Session<'_>,
    data: &'a Dataset,
    condition: Condition,
    seed: u64,
) -> Result<(Vec<Output<'a>>, Vec<serde_json::Value>)> {
    let mut outputs = Vec::new();
    let training: Vec<_> = data
        .samples
        .iter()
        .filter(|s| s.split == Split::Train)
        .collect();

    let mut schedule = Vec::new();
    let shift = if condition == Condition::Shifted {
        session.plan.shift_ticks
    } else {
        0
    };
    let payout = data.pin.ticks + session.plan.delay_ticks - shift;
    if condition != Condition::Untrained {
        for (sample, reward) in training.iter().zip(rewards(&training, condition, seed)) {
            outputs.push(session.train(sample, reward, payout)?);
            schedule.push(json!({"id":sample.id,"tick":payout,"reward":reward}));
        }
    }
    Ok((outputs, schedule))
}

fn record(
    data: &Dataset,
    plan: &Plan,
    seed: u64,
    condition: Condition,
) -> Result<serde_json::Value> {
    let mut session = Session::new(data.pin.channels, plan, seed, condition);
    let initial = session.net.neurons[0].weights.clone();
    let initial_state = format!("{:x}", Sha256::digest(serde_json::to_vec(&session.net)?));
    let (mut outputs, schedule) = train_trials(&mut session, data, condition, seed)?;
    let training_rng_after = session.rng.random::<u64>();
    let weights = &session.net.neurons[0].weights;
    let delta: f64 = initial
        .iter()
        .zip(weights)
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum();
    if !delta.is_finite() {
        return Err("non-finite readout weights".into());
    }
    let frozen = plasticity_bits(&session.net);
    let evaluation_seed = seed ^ 0xE7A1_0000;
    session.rng = StdRng::seed_from_u64(evaluation_seed);
    for sample in data.samples.iter().filter(|s| s.split != Split::Train) {
        outputs.push(session.evaluate(sample, &frozen)?);
    }
    Ok(json!({
        "schema":"plasticity-lab.replay.v1", "pin":data.pin, "plan":plan,
        "seed":seed, "evaluation_seed":evaluation_seed, "condition":condition,
        "initial_state_sha256":initial_state,
        "training_rng_after":training_rng_after, "evaluation_rng_after":session.rng.random::<u64>(),
        "training_ids":data.samples.iter().filter(|s| s.split == Split::Train).map(|s| &s.id).collect::<Vec<_>>(),
        "reward_schedule":schedule, "weight_change_l1":delta,
        "frozen_ticks_checked": session.frozen_ticks_checked,
        "frozen_state_preserved": session.frozen_ticks_checked > 0 && plasticity_bits(&session.net) == frozen,
        "outputs":outputs,
    }))
}

pub fn run(data: &Dataset, plan: &Plan, writer: &mut impl Write) -> Result<()> {
    data.pin
        .ticks
        .checked_add(plan.delay_ticks)
        .and_then(|n| n.checked_add(1))
        .filter(|&ticks| i64::try_from(ticks).is_ok())
        .ok_or("trial duration overflow")?;
    for &seed in &plan.seeds {
        for condition in CONDITIONS {
            serde_json::to_writer(&mut *writer, &record(data, plan, seed, condition)?)?;
            writeln!(writer)?;
        }
    }
    Ok(())
}
