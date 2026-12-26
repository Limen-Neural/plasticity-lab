// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    model: String,
    revision: String,
    license: String,
    nir_revision: String,
    artifact: String,
    artifact_sha256: String,
    layer: String,
    shape: Vec<usize>,
    pub channels: usize,
    pub ticks: usize,
    timestep: String,
    reset: String,
    preprocessing: String,
    trace_sha256: String,
}

#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Development,
    HeldOut,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub id: String,
    pub split: Split,
    pub label: u8,
    pub spikes: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {
    channels: usize,
    samples: Vec<Sample>,
}

pub struct Dataset {
    pub pin: Pin,
    pub samples: Vec<Sample>,
}

impl Dataset {
    pub fn load(metadata: &[u8], data: &[u8]) -> Result<Self, String> {
        let pin: Pin = serde_json::from_slice(metadata).map_err(|e| e.to_string())?;
        if format!("{:x}", Sha256::digest(data)) != pin.trace_sha256 {
            return Err("trace SHA-256 mismatch".into());
        }
        let trace: Trace = serde_json::from_slice(data).map_err(|e| e.to_string())?;
        pin.validate(trace.channels)?;
        validate_samples(&trace.samples, pin.ticks, pin.channels)?;
        Ok(Self {
            pin,
            samples: trace.samples,
        })
    }
}

impl Pin {
    fn validate(&self, channels: usize) -> Result<(), String> {
        self.validate_dimensions(channels)?;
        self.validate_provenance()
    }

    fn validate_dimensions(&self, channels: usize) -> Result<(), String> {
        let dimensions = self
            .shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul);
        if self.shape.is_empty() || dimensions != Some(channels) {
            return Err("shape does not match trace channels".into());
        }
        if self.channels != channels || self.channels == 0 || self.ticks == 0 {
            return Err("invalid trace dimensions".into());
        }
        Ok(())
    }

    fn validate_provenance(&self) -> Result<(), String> {
        let missing = [
            &self.model,
            &self.revision,
            &self.license,
            &self.artifact,
            &self.layer,
            &self.timestep,
            &self.reset,
            &self.preprocessing,
        ]
        .iter()
        .any(|s| s.trim().is_empty());
        if missing || !hex_digest(&self.artifact_sha256, 64) || !hex_digest(&self.nir_revision, 40)
        {
            return Err("incomplete model provenance".into());
        }
        Ok(())
    }
}

fn validate_samples(samples: &[Sample], ticks: usize, channels: usize) -> Result<(), String> {
    let mut ids = HashSet::new();
    let mut counts = [[0usize; 2]; 3];
    for sample in samples {
        if sample.id.trim().is_empty() || !ids.insert(sample.id.as_str()) {
            return Err("blank or repeated sample ID across splits".into());
        }
        validate_sample(sample, ticks, channels)?;
        counts[sample.split as usize][sample.label as usize] += 1;
    }
    if counts.iter().flatten().any(|&n| n == 0) || counts[0][0] != counts[0][1] {
        return Err("need both labels in every split and balanced training".into());
    }
    Ok(())
}

fn validate_sample(sample: &Sample, ticks: usize, channels: usize) -> Result<(), String> {
    if sample.label > 1 || sample.spikes.len() != ticks {
        return Err(format!("invalid label or tick count for {}", sample.id));
    }
    if !sample.spikes.iter().all(|row| valid_spikes(row, channels)) {
        return Err(format!("invalid spike channels for {}", sample.id));
    }
    Ok(())
}

fn valid_spikes(row: &[usize], channels: usize) -> bool {
    row.windows(2).all(|pair| pair[0] < pair[1]) && row.last().is_none_or(|&ch| ch < channels)
}

fn hex_digest(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub seeds: Vec<u64>,
    pub delay_ticks: usize,
    pub shift_ticks: usize,
    pub input_probability: f32,
    pub threshold: f32,
    pub reward_lr: f32,
}

impl Plan {
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        let plan: Self = serde_json::from_slice(data).map_err(|e| e.to_string())?;
        if plan.seeds.is_empty()
            || plan.seeds.iter().collect::<HashSet<_>>().len() != plan.seeds.len()
        {
            return Err("expected distinct seeds".into());
        }
        if plan.shift_ticks == 0 || plan.shift_ticks > plan.delay_ticks {
            return Err("shift must fit inside reward delay".into());
        }
        plan.validate_readout()?;
        Ok(plan)
    }

    fn validate_readout(&self) -> Result<(), String> {
        if !(0.05..=0.50).contains(&self.threshold) {
            return Err("unpinned LIF threshold must be in [0.05, 0.50]".into());
        }
        let positive = [self.input_probability, self.reward_lr]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0);
        if !positive || self.input_probability <= 0.01 || self.input_probability > 1.0 {
            return Err("invalid readout configuration".into());
        }
        Ok(())
    }
}
