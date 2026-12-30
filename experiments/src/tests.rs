// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PIN: &[u8] = include_bytes!("../../fixtures/external/synfire.pin.json");
const TRACE: &[u8] = include_bytes!("../../fixtures/external/synfire.json");
const PLAN: &[u8] = include_bytes!("../probe.json");

fn repin(data: &[u8]) -> Vec<u8> {
    let mut pin: Value = serde_json::from_slice(PIN).unwrap();
    pin["trace_sha256"] = json!(format!("{:x}", Sha256::digest(data)));
    serde_json::to_vec(&pin).unwrap()
}

#[test]
fn rejects_changed_bytes_before_decoding() {
    let mut changed = TRACE.to_vec();
    changed.push(b' ');
    assert_eq!(
        Dataset::load(PIN, &changed).err().unwrap(),
        "trace SHA-256 mismatch"
    );
}

#[test]
fn rejects_invalid_structure_even_with_matching_checksum() {
    for bad in [b"{".as_slice(), b"null", b"[]"] {
        assert!(Dataset::load(&repin(bad), bad).is_err());
    }
    for (pointer, value) in [
        ("/channels", json!(49)),
        ("/samples/0/spikes", json!([])),
        ("/samples/0/spikes/0", json!([50])),
        ("/samples/0/spikes/0", json!([2, 2])),
        ("/samples/0/spikes/0", json!([2, 1])),
        ("/samples/0/spikes/0", json!([-1])),
        ("/samples/0/label", json!(3)),
        ("/samples/7/id", json!("probe-0")),
        ("/samples/0/split", json!("development")),
    ] {
        let mut trace: Value = serde_json::from_slice(TRACE).unwrap();
        *trace.pointer_mut(pointer).unwrap() = value;
        let bytes = serde_json::to_vec(&trace).unwrap();
        assert!(Dataset::load(&repin(&bytes), &bytes).is_err(), "{pointer}");
    }
}

#[test]
fn rejects_non_finite_values_in_trace_and_plan() {
    for token in ["NaN", "Infinity", "-Infinity", "1e999"] {
        let raw = std::str::from_utf8(TRACE)
            .unwrap()
            .replacen("[0,1,", &format!("[{token},1,"), 1);
        assert_ne!(raw.as_bytes(), TRACE);
        assert!(Dataset::load(&repin(raw.as_bytes()), raw.as_bytes()).is_err());
        let plan = std::str::from_utf8(PLAN).unwrap().replace("0.8", token);
        assert!(Plan::parse(plan.as_bytes()).is_err());
    }
}

#[test]
fn rejects_invalid_provenance_or_plan() {
    for key in ["license", "artifact_sha256", "nir_revision", "layer"] {
        let mut pin: Value = serde_json::from_slice(PIN).unwrap();
        pin[key] = json!("");
        assert!(Dataset::load(&serde_json::to_vec(&pin).unwrap(), TRACE).is_err());
    }
    for (key, value) in [
        ("seeds", json!([1, 1])),
        ("seeds", json!([1, "1"])),
        ("seeds", json!(["18446744073709551616"])),
        ("shift_ticks", json!(0)),
        ("shift_ticks", json!(3)),
        ("threshold", json!(0.049)),
        ("threshold", json!(0.51)),
        ("input_probability", json!(0.01)),
        ("input_probability", json!(1.1)),
    ] {
        let mut plan: Value = serde_json::from_slice(PLAN).unwrap();
        plan[key] = value;
        assert!(Plan::parse(&serde_json::to_vec(&plan).unwrap()).is_err());
    }
}

fn replay(dataset: &Dataset, plan: &Plan) -> Vec<u8> {
    let mut buf = Vec::new();
    runner::run(dataset, plan, &mut buf).unwrap();
    buf
}

fn records(bytes: &[u8]) -> Vec<Value> {
    serde_json::Deserializer::from_slice(bytes)
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

fn assigned(row: &Value) -> Vec<f64> {
    row["reward_schedule"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["reward"].as_f64().unwrap())
        .collect()
}

fn check_controls(rows: &[Value]) {
    let baseline = &rows[0];
    let aligned = &rows[1];
    assert_eq!(aligned["condition"], "aligned");
    for row in rows {
        for field in [
            "pin",
            "seed",
            "training_ids",
            "initial_state_sha256",
            "evaluation_rng_after",
        ] {
            assert_eq!(row[field], aligned[field], "{field}");
        }
        assert!(row["frozen_state_preserved"].as_bool().unwrap());
        assert_eq!(
            row["frozen_ticks_checked"],
            4 * row["pin"]["ticks"].as_u64().unwrap()
        );
    }
    for row in &rows[1..] {
        assert_eq!(row["training_rng_after"], aligned["training_rng_after"]);
    }
    assert!(aligned["weight_change_l1"].as_f64().unwrap() > 0.0);
    assert_eq!(assigned(aligned), [-1., 1., -1., 1.]);
    assert_eq!(assigned(&rows[2]), [1., -1., 1., -1.]);
    assert_ne!(assigned(&rows[3]), assigned(aligned));
    assert_ne!(assigned(&rows[3]), assigned(&rows[2]));
    assert_eq!(assigned(&rows[3]).iter().sum::<f64>(), 0.0);
    assert_eq!(assigned(&rows[4]), assigned(aligned));
    assert_eq!(
        rows[4]["reward_schedule"][0]["tick"].as_u64().unwrap() + 1,
        aligned["reward_schedule"][0]["tick"]
    );
    assert_eq!(rows[5]["weight_change_l1"], 0.0);
    assert_eq!(assigned(&rows[6]), [0., 0., 0., 1.]);
    assert!(baseline["reward_schedule"].as_array().unwrap().is_empty());
}

#[test]
fn every_probe_replays_identically_with_matched_controls() -> Result<(), Box<dyn std::error::Error>>
{
    let mut plan = Plan::parse(PLAN).unwrap();
    plan.seeds.truncate(2);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/external");
    for name in ["synfire", "mlp", "synfire-cnn", "neurocuda-cnn"] {
        let read = |suffix: &str| {
            let path = root.join(format!("{name}.{suffix}"));
            fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
        };
        let pin = read("pin.json")?;
        let trace = read("json")?;
        let dataset = Dataset::load(&pin, &trace)?;
        let bytes = replay(&dataset, &plan);
        assert_eq!(bytes, replay(&dataset, &plan));
        let rows = records(&bytes);
        assert_eq!(rows.len(), 14);
        assert_ne!(
            rows[0]["initial_state_sha256"],
            rows[7]["initial_state_sha256"]
        );
        for group in rows.as_chunks::<7>().0 {
            check_controls(group);
        }
    }
    Ok(())
}

#[test]
fn preserves_silent_and_saturated_rows() {
    let mut dataset = Dataset::load(PIN, TRACE).unwrap();
    let mut plan = Plan::parse(PLAN).unwrap();
    plan.seeds.truncate(1);
    plan.input_probability = 1.0;
    plan.threshold = 0.05;
    for row in &mut dataset.samples[7].spikes {
        row.clear();
    }
    let rows = records(&replay(&dataset, &plan));
    let trial = rows[0]["outputs"].as_array().unwrap();
    assert!(trial.last().unwrap()["silent"].as_bool().unwrap());
    assert!(!rows[1]["outputs"][0]["saturated"].as_bool().unwrap());
    // A full-length stimulus in a frozen trial can saturate every tick.
    let (source, target) = dataset.samples.split_at_mut(6);
    target[0].spikes.clone_from(&source[0].spikes);
    let rows = records(&replay(&dataset, &plan));
    assert!(rows[0]["outputs"][2]["saturated"].as_bool().unwrap());
}

const EVENTS: &[u8] = include_bytes!("../synfire-events.json");

#[test]
fn synfire_rewards_target_events_during_continuing_input() {
    let data = Dataset::load(PIN, TRACE).unwrap();
    let mut plan = Plan::parse(EVENTS).unwrap();
    let rows = records(&replay(&data, &plan));
    check_controls(&rows);
    for (i, event) in plan.reward_events.as_ref().unwrap().iter().enumerate() {
        let sample = &data.samples[i];
        let start = if sample.label == 1 { 0 } else { 20 };
        assert_eq!(
            sample.spikes[event.tick],
            (start..start + 10).collect::<Vec<_>>()
        );
        for (condition, delay) in [(1, 2), (4, 1)] {
            let payout = &rows[condition]["reward_schedule"][i];
            assert_eq!(payout["id"], sample.id);
            assert_eq!(payout["tick"], event.tick + delay);
            assert!(!sample.spikes[event.tick + delay].is_empty());
        }
    }
    // Same plan and input, but pay after the trace. A schedule-only change
    // would leave the learned weight deltas identical.
    plan.reward_events = None;
    let tail = records(&replay(&data, &plan));
    for i in [1, 4] {
        assert_eq!(
            rows[i]["initial_state_sha256"],
            tail[i]["initial_state_sha256"]
        );
        assert_eq!(rows[i]["training_rng_after"], tail[i]["training_rng_after"]);
        assert_ne!(rows[i]["weight_change_l1"], tail[i]["weight_change_l1"]);
    }
    assert_ne!(rows[1]["weight_change_l1"], rows[4]["weight_change_l1"]);
}

#[test]
fn mismatched_events_fail_before_output() {
    let data = Dataset::load(PIN, TRACE).unwrap();
    for (field, value) in [
        ("/reward_events", json!([])),
        ("/reward_events/0/id", json!("probe-7")),
        ("/reward_events/0/tick", json!(20)),
    ] {
        let mut source: Value = serde_json::from_slice(EVENTS).unwrap();
        *source.pointer_mut(field).unwrap() = value;
        let plan = Plan::parse(&serde_json::to_vec(&source).unwrap()).unwrap();
        let mut output = Vec::new();
        assert!(runner::run(&data, &plan, &mut output).is_err());
        assert!(output.is_empty());
    }
}

#[test]
fn shuffled_control_differs_from_both_fixed_assignments() {
    let mut plan = Plan::parse(PLAN).unwrap();
    plan.seeds = vec![16]; // The first accepted non-identity permutation used to be reversed.
    let data = Dataset::load(PIN, TRACE).unwrap();
    check_controls(&records(&replay(&data, &plan)));

    let mut trace: Value = serde_json::from_slice(TRACE).unwrap();
    trace["samples"].as_array_mut().unwrap().drain(..2);
    let bytes = serde_json::to_vec(&trace).unwrap();
    assert!(Dataset::load(&repin(&bytes), &bytes).is_err());
}

#[test]
fn cli_resolves_adjacent_pin_and_streams_json_lines() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let args = pico_args::Arguments::from_vec(vec![
        root.join("synfire-events.json").into_os_string(),
        root.join("../fixtures/external/synfire.json")
            .into_os_string(),
    ]);
    let mut output = Vec::new();
    run_cli(args, &mut output)?;
    let rows: Vec<Value> = std::str::from_utf8(&output)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(rows.len(), 7);
    check_controls(&rows);
    output.clear();
    assert!(run_cli(pico_args::Arguments::from_vec(vec![]), &mut output).is_err());
    assert!(output.is_empty());
    run_cli(
        pico_args::Arguments::from_vec(vec!["--help".into()]),
        &mut output,
    )?;
    assert_eq!(std::str::from_utf8(&output)?.trim(), USAGE);
    Ok(())
}

#[test]
fn oversized_channels_are_rejected_even_when_shape_and_digest_match() {
    for channels in [65_537, usize::MAX] {
        let mut trace: Value = serde_json::from_slice(TRACE).unwrap();
        trace["channels"] = json!(channels);
        let bytes = serde_json::to_vec(&trace).unwrap();
        let mut pin: Value = serde_json::from_slice(&repin(&bytes)).unwrap();
        pin["channels"] = json!(channels);
        pin["shape"] = json!([channels]);
        let err = Dataset::load(&serde_json::to_vec(&pin).unwrap(), &bytes)
            .err()
            .unwrap();
        assert_eq!(err, "invalid trace dimensions");
    }
}

#[test]
fn full_width_seeds_and_rng_markers_round_trip() {
    let data = Dataset::load(PIN, TRACE).unwrap();
    let mut plan = Plan::parse(PLAN).unwrap();
    plan.seeds = vec![1 << 53, (1 << 53) + 1, u64::MAX];
    let rows = records(&replay(&data, &plan));
    assert_eq!(rows.len(), 21);
    for (group, seed) in rows.as_chunks::<7>().0.iter().zip(&plan.seeds) {
        let row = &group[1];
        assert_eq!(row["seed"], seed.to_string());
        assert_eq!(row["evaluation_seed"], (seed ^ 0xE7A1_0000).to_string());
        for key in ["training_rng_after", "evaluation_rng_after"] {
            let text = row[key].as_str().unwrap();
            assert_eq!(text.parse::<u64>().unwrap().to_string(), text);
        }
        assert_eq!(row["plan"]["seeds"][1], "9007199254740993");
        let decoded = Plan::parse(&serde_json::to_vec(&row["plan"]).unwrap()).unwrap();
        assert_eq!(decoded.seeds, plan.seeds);
    }
}

#[test]
fn final_reward_tracks_last_positive_when_training_ends_negative() {
    let mut trace: Value = serde_json::from_slice(TRACE).unwrap();
    trace["samples"].as_array_mut().unwrap().swap(2, 3);
    let bytes = serde_json::to_vec(&trace).unwrap();
    let data = Dataset::load(&repin(&bytes), &bytes).unwrap();
    let mut plan = Plan::parse(PLAN).unwrap();
    plan.seeds.truncate(1);
    let rows = records(&replay(&data, &plan));
    let last = &rows[6];
    assert_eq!(last["condition"], "final_reward_only");
    assert_eq!(last["training_ids"], rows[1]["training_ids"]);
    assert_eq!(last["training_rng_after"], rows[1]["training_rng_after"]);
    assert_eq!(last["reward_schedule"][2]["id"], "probe-3");
    assert_eq!(assigned(last), [0., 0., 1., 0.]);
    assert!(last["weight_change_l1"].as_f64().unwrap() > 0.0);
}

#[test]
fn rejects_excessive_trial_duration_before_writing_results() {
    let data = Dataset::load(PIN, TRACE).unwrap();
    let mut plan = Plan::parse(PLAN).unwrap();
    for delay in [4096 - data.pin.ticks, 1_000_000_000, usize::MAX] {
        plan.delay_ticks = delay;
        let mut output = Vec::new();
        let error = runner::run(&data, &plan, &mut output).unwrap_err();
        assert_eq!(error.to_string(), "training trial exceeds 4096 ticks");
        assert!(output.is_empty());
    }
}

#[test]
fn explicit_assignments_preserve_aligned_replay_and_reject_unbalanced_input() {
    let data = Dataset::load(
        include_bytes!("../../fixtures/external/synfire.pin.json"),
        include_bytes!("../../fixtures/external/synfire.json"),
    )
    .unwrap();
    let plan = Plan::parse(include_bytes!("../synfire/plan.json")).unwrap();
    let mut output = Vec::new();
    let error = runner::run_assignments(&data, &plan, &[vec![1.0; 4]], &mut output).unwrap_err();
    assert!(error.to_string().contains("balanced"));
    assert!(output.is_empty());

    runner::run_assignments(&data, &plan, &[vec![-1.0, 1.0, -1.0, 1.0]], &mut output).unwrap();
    let rows = records(&output);
    assert_eq!(rows.len(), 8 * 5);
    for rows in rows.as_chunks::<8>().0 {
        let mut explicit = rows[7].clone();
        assert_eq!(explicit["condition"], "permutation");
        assert_eq!(explicit["assignment_index"], 0);
        explicit.as_object_mut().unwrap().remove("assignment_index");
        explicit["condition"] = json!("aligned");
        assert_eq!(explicit, rows[1]);
    }
}
