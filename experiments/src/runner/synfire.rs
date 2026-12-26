// SPDX-License-Identifier: MIT OR Apache-2.0

//! LIM-1197 reference and held-out phase checks on the pinned ring.

use super::*;
use serde_json::Value;
use std::fmt::Write as _;

const TRACE: &[u8] = include_bytes!("../../../fixtures/external/synfire.json");
const PIN: &[u8] = include_bytes!("../../../fixtures/external/synfire.pin.json");
const PLAN: &[u8] = include_bytes!("../../synfire/plan.json");

fn inputs() -> (Dataset, Plan) {
    let data = Dataset::load(PIN, TRACE).unwrap();
    let plan = Plan::parse(PLAN).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(TRACE)),
        "9ac98fb5d6229b1db733041022946e50edf7d43f2e507e84b62a11ee4553735f"
    );
    assert_eq!(plan.seeds, [7, 19, 42, 73, 101]);
    (data, plan)
}

fn reference(sample: &Sample, plan: &Plan, seed: u64, width: usize) -> Vec<usize> {
    let mut session = Session::new(50, plan, seed, Condition::Untrained);
    let weights = &mut session.net.neurons[0].weights;
    weights.fill(0.0);
    weights[..width].fill(0.1);
    let frozen = plasticity_bits(&session.net);
    let output = session.evaluate(sample, &frozen).unwrap();
    assert_eq!(session.frozen_ticks_checked, 20);
    assert!(!output.silent);
    assert_eq!(output.saturated, width == 50);
    output.spike_ticks
}

#[test]
fn propagation_matches_the_five_group_ring() {
    let (data, _) = inputs();
    assert_eq!(data.samples.len(), 8);
    for (onset, sample) in data.samples.iter().enumerate() {
        assert_eq!(sample.id, format!("probe-{onset}"));
        assert_eq!(sample.spikes.len(), 20);
        for (tick, spikes) in sample.spikes.iter().enumerate() {
            if tick < onset {
                assert!(spikes.is_empty());
            } else {
                let first = 10 * ((tick - onset) % 5);
                assert_eq!(*spikes, (first..first + 10).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn fixed_readouts_repeat_the_reference_ticks() {
    let (data, plan) = inputs();
    let pulse = &data.samples[0];
    for seed in [7, 19] {
        for _ in 0..2 {
            assert_eq!(reference(pulse, &plan, seed, 10), [0, 5, 10, 15]);
            assert_eq!(
                reference(pulse, &plan, seed, 50),
                (0..20).collect::<Vec<_>>()
            );
        }
    }
}

const RAW: &[u8] = include_bytes!("../../synfire/results.jsonl");
const REPORT: &str = include_str!("../../synfire/README.md");

fn replay_rows(data: &Dataset, plan: &Plan) -> Vec<Value> {
    let mut replay = Vec::new();
    run(data, plan, &mut replay).unwrap();
    assert!(
        replay == RAW,
        "replay differs from the recorded Synfire run"
    );
    let rows: Vec<Value> = std::str::from_utf8(RAW)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 35);
    rows
}

fn check_pairing(rows: &[Value], seed: u64) {
    let aligned = &rows[1];
    assert_eq!(aligned["condition"], "aligned");
    assert_eq!(rows[4]["condition"], "shifted");
    for (row, condition) in rows.iter().zip(CONDITIONS) {
        assert_eq!(row["condition"], json!(condition));
        assert_eq!(row["seed"], seed.to_string());
        for key in [
            "pin",
            "plan",
            "training_ids",
            "initial_state_sha256",
            "evaluation_rng_after",
        ] {
            assert_eq!(row[key], aligned[key], "{key}");
        }
        if condition != Condition::Untrained {
            assert_eq!(row["training_rng_after"], aligned["training_rng_after"]);
        }
        for output in row["outputs"].as_array().unwrap() {
            assert!(!output["silent"].as_bool().unwrap());
            assert!(!output["saturated"].as_bool().unwrap());
        }
        assert_eq!(row["frozen_ticks_checked"], 80);
        assert!(row["frozen_state_preserved"].as_bool().unwrap());
    }
    for (i, tick) in [9, 8, 11, 10].into_iter().enumerate() {
        let event = &aligned["reward_schedule"][i];
        let shifted = &rows[4]["reward_schedule"][i];
        assert_eq!(event["id"], format!("probe-{i}"));
        assert_eq!(event["reward"], json!([-1.0, 1.0, -1.0, 1.0][i]));
        assert_eq!(event["tick"], tick);
        assert_eq!(shifted["tick"], tick - 1);
        assert_eq!(event["id"], shifted["id"]);
        assert_eq!(event["reward"], shifted["reward"]);
    }
}

// Bin by the actual input group. Pre-pulse ticks have no phase.
fn counts(data: &Dataset, row: &Value) -> (i32, i32) {
    let mut hits = [0, 0];
    let mut opportunities = [0, 0];
    let outputs = row["outputs"].as_array().unwrap();
    for sample in data.samples.iter().filter(|s| s.split == Split::HeldOut) {
        let out = outputs.iter().find(|o| o["id"] == sample.id).unwrap();
        assert_eq!(out["split"], "held_out");
        let fired = out["spike_ticks"].as_array().unwrap();
        for (tick, group) in sample.spikes.iter().enumerate() {
            let Some(&first) = group.first() else {
                continue;
            };
            let bin = usize::from(first != 0);
            opportunities[bin] += 1;
            hits[bin] += i32::from(fired.contains(&json!(tick)));
        }
    }
    assert_eq!(opportunities, [6, 21]);
    (hits[0], hits[1])
}

#[test]
fn held_out_phase_scores() {
    let (data, plan) = inputs();
    let rows = replay_rows(&data, &plan);
    for (group, seed) in rows.as_chunks::<7>().0.iter().zip(&plan.seeds) {
        check_pairing(group, *seed);
    }
    let mut table = String::from("| Condition |");
    for seed in &plan.seeds {
        write!(table, " {seed} |").unwrap();
    }
    table.push_str(" Mean |\n| --- | --- | --- | --- | --- | --- | ---: |\n");
    let mut scores = Vec::new();
    for (index, condition) in CONDITIONS.iter().enumerate() {
        let mut numerators = Vec::new();
        write!(table, "| {} |", json!(condition).as_str().unwrap()).unwrap();
        for group in rows.as_chunks::<7>().0 {
            let (target, other) = counts(&data, &group[index]);
            let numerator = 7 * target - 2 * other;
            numerators.push(numerator);
            let score = f64::from(numerator) / 42.0;
            write!(table, " {target}/6 − {other}/21 = {score:.4} |").unwrap();
        }
        let mean = f64::from(numerators.iter().sum::<i32>()) / 210.0;
        writeln!(table, " {mean:.6} |").unwrap();
        scores.push(numerators);
    }
    let wins = scores[1]
        .iter()
        .zip(&scores[4])
        .filter(|(a, b)| a > b)
        .count();
    let passed = scores[1].iter().sum::<i32>() > 0 && wins >= 4;
    println!("{table}Aligned wins {wins}/5. Passed {passed}.");
    assert_eq!(wins, 0);
    assert!(!passed);
    assert!(REPORT.replace("\r\n", "\n").contains(&table));
}
