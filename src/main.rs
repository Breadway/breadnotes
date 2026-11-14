//! breadnotes: turn the laptop's combo jack into a practice-friendly
//! instrument input.
//!
//! The combo jack hears line-level sources as mono-on-left with a bias and
//! a noise floor; this tool captures that input, denoises it with a measured
//! stationary profile, routes it to the current output with low latency, and
//! tracks pitch for learning feedback.

mod analyze;
mod audio;
mod dsp;
mod monitor;
mod notes;
mod pitch;
mod play;
mod poly;
mod profile;
mod synth;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "breadnotes",
    about = "Practice-friendly instrument input from the headphone jack"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Route the jack input to an output with the denoise chain.
    Monitor {
        #[command(subcommand)]
        action: MonitorAction,
    },
    /// Measure the quiet-input noise profile used by the monitor gate.
    Profile {
        /// Seconds of quiet input to record.
        #[arg(long, default_value_t = 5)]
        seconds: u64,
    },
    /// Print live note names as you play.
    Notes,
    /// Detect note events in a wav file (offline check of the detector).
    Analyze { file: std::path::PathBuf },
    /// Play the jack input through the built-in synth instead of passing
    /// the keyboard's own audio through. Stops `monitor` first.
    Play { sink: Option<String> },
    /// Resynthesize a wav file offline (verifies the play driver).
    Render {
        input: std::path::PathBuf,
        output: std::path::PathBuf,
    },
    /// Detect chord events in a wav file (polyphonic check).
    Chords { file: std::path::PathBuf },
    /// Debug tuning aid: top template scores for one frame.
    #[command(hide = true)]
    Scores { file: std::path::PathBuf, time: f64 },
    /// Offline monitor-chain check: wav in, processed wav out.
    #[command(hide = true, name = "__mon")]
    Mon {
        input: std::path::PathBuf,
        output: std::path::PathBuf,
        #[arg(long, default_value_t = 12.0)]
        gain: f32,
    },
    /// Monitor worker. Not for manual use: spawned detached by `monitor on`.
    #[command(hide = true, name = "__run")]
    __Run {
        /// Source node name, or `-` for the server default.
        src: String,
        /// Sink node name, or `-` for the server default.
        sink: String,
        /// Makeup gain in dB.
        gain: f32,
    },
}

#[derive(Subcommand)]
enum MonitorAction {
    /// Start the background monitor (sink defaults to current output).
    On {
        sink: Option<String>,
        /// Makeup gain in dB applied after the noise gate.
        #[arg(long, default_value_t = 12.0)]
        gain: f32,
    },
    /// Stop the background monitor.
    Off,
    /// Show whether the monitor is running.
    Status,
    /// Stop, then start again.
    Restart {
        sink: Option<String>,
        #[arg(long, default_value_t = 12.0)]
        gain: f32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Monitor { action } => match action {
            MonitorAction::On { sink, gain } => monitor::cmd_on(sink, gain),
            MonitorAction::Off => monitor::cmd_off(),
            MonitorAction::Status => monitor::cmd_status(),
            MonitorAction::Restart { sink, gain } => {
                monitor::cmd_off()?;
                monitor::cmd_on(sink, gain)
            }
        },
        Command::Profile { seconds } => profile::cmd_profile(seconds),
        Command::Notes => notes::cmd_notes(),
        Command::Analyze { file } => analyze::cmd_analyze(&file),
        Command::Play { sink } => play::cmd_play(sink),
        Command::Render { input, output } => play::cmd_render(&input, &output),
        Command::Chords { file } => analyze::cmd_chords(&file),
        Command::Scores { file, time } => analyze::cmd_scores(&file, time),
        Command::Mon { input, output, gain } => monitor::run_offline(&input, &output, gain),
        Command::__Run { src, sink, gain } => monitor::run_worker(&src, &sink, gain),
    }
}
