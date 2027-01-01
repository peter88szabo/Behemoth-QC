//! Evaluate an elastic transport input independently of an SCF job.
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("Usage: behemoth-negf INPUT.json\nElastic Gaussian AO NEGF transport; JSON results to stdout.\nSee examples/transport/resonant_level.json");
        return Ok(());
    }
    anyhow::ensure!(
        args.len() == 1,
        "usage: behemoth-negf INPUT.json (or --help)"
    );
    let input: behemoth::transport::input::TransportInput =
        serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let result = input.evaluate()?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &result)?;
    println!();
    Ok(())
}
