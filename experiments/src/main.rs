// SPDX-License-Identifier: MIT OR Apache-2.0

mod input;
#[path = "../../examples/critic_driven_session/plasticity.rs"]
mod plasticity;
mod runner;
#[cfg(test)]
mod tests;

use input::{Dataset, Plan};
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [plan_file, trace_file] = args.as_slice() else {
        return Err("usage: offline-replay PLAN.json TRACE.json".into());
    };
    let plan = Plan::parse(&fs::read(plan_file)?)?;
    let pin_file = trace_file.with_extension("pin.json");
    let dataset = Dataset::load(&fs::read(pin_file)?, &fs::read(trace_file)?)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    runner::run(&dataset, &plan, &mut output)?;
    output.flush()?;
    Ok(())
}
