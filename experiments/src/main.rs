// SPDX-License-Identifier: MIT OR Apache-2.0

mod input;
#[path = "../../examples/critic_driven_session/plasticity.rs"]
mod plasticity;
mod runner;
#[cfg(test)]
mod tests;

use input::{Dataset, Plan};
use std::{
    env::args_os,
    fs,
    io::{self, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (plan, dataset) = load_inputs(args_os().skip(1).map(PathBuf::from).collect())?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    runner::run(&dataset, &plan, &mut output)?;
    output.flush()?;
    Ok(())
}

fn load_inputs(args: Vec<PathBuf>) -> Result<(Plan, Dataset), Box<dyn std::error::Error>> {
    let [plan_file, trace_file] = args.as_slice() else {
        return Err("usage: offline-replay PLAN.json TRACE.json".into());
    };
    let plan = Plan::parse(&fs::read(plan_file)?)?;
    let pin_file = trace_file.with_extension("pin.json");
    let dataset = Dataset::load(&fs::read(pin_file)?, &fs::read(trace_file)?)?;
    Ok((plan, dataset))
}
