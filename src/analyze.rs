//! `analyze` subcommand: note events from a wav file.
//!
//! Offline counterpart of `notes`, with proper energy segmentation instead
//! of the live stability heuristic. Used to verify detection quality on
//! known recordings before trusting the live display.

use anyhow::{Context, Result};
use std::path::Path;

use crate::pitch;

pub fn cmd_analyze(path: &Path) -> Result<()> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("reading {}", path.display()))?;
    let spec = reader.spec();
    let sr = spec.sample_rate;
    let channels = spec.channels as usize;
    let mono: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect::<Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Float, 32) => {
            reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?
        }
        (fmt, bits) => anyhow::bail!("unsupported wav format: {fmt:?}/{bits}"),
    };
    // Left channel carries the mic; downmix anything else by taking it.
    let mono: Vec<f32> = mono.chunks(channels.max(1)).map(|ch| ch[0]).collect();

    let events = pitch::segment_notes(&mono, sr, 25.0, 0.12, 0.08);
    if events.is_empty() {
        println!("no notes detected");
        return Ok(());
    }
    for e in &events {
        println!(
            "{:>7.2}-{:<7.2}s  {}  (midi {}, {:.1} Hz)",
            e.start,
            e.end,
            pitch::note_name(e.midi),
            e.midi,
            e.freq
        );
    }
    println!("{} note(s)", events.len());
    Ok(())
}
