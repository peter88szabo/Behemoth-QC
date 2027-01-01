//! Thin executable adapter. Chemistry lives in the library.

#[path = "commands/driver.rs"]
mod advanced;
#[path = "cli/dispatch.rs"]
mod dispatch;

fn main() -> std::process::ExitCode {
    match dispatch::run(std::env::args().skip(1).collect()) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("behemoth: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
