// SPDX-License-Identifier: MIT OR Apache-2.0

mod input;
#[path = "../../examples/critic_driven_session/plasticity.rs"]
mod plasticity;
mod runner;
#[cfg(test)]
mod tests;

use input::{Dataset, Plan};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};

const USAGE: &str = "usage: offline-replay PLAN.json TRACE.json";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_cli(
        pico_args::Arguments::from_env(),
        io::BufWriter::new(io::stdout().lock()),
    )
}

fn run_cli(
    mut args: pico_args::Arguments,
    mut output: impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    if args.contains(["-h", "--help"]) {
        writeln!(output, "{USAGE}")?;
        output.flush()?;
        return Ok(());
    }
    let (plan, dataset) = load_inputs(args.finish().into_iter().map(PathBuf::from).collect())?;
    runner::run(&dataset, &plan, &mut output)?;
    output.flush()?;
    Ok(())
}

fn load_inputs(args: Vec<PathBuf>) -> Result<(Plan, Dataset), Box<dyn std::error::Error>> {
    let [plan_file, trace_file] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let plan = Plan::parse(&fs::read(plan_file)?)?;
    let pin_file = trace_file.with_extension("pin.json");
    let dataset = Dataset::load(&fs::read(pin_file)?, &fs::read(trace_file)?)?;
    Ok((plan, dataset))
}
