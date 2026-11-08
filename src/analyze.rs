//! `analyze` subcommand: note events from a wav file.
//!
//! Offline counterpart of `notes`, with proper energy segmentation instead
//! of the live stability heuristic. Used to verify detection quality on
//! known recordings before trusting the live display.

use anyhow::Result;
use std::path::Path;

use crate::audio;
use crate::pitch;

pub fn cmd_analyze(path: &Path) -> Result<()> {
    let (mono, sr) = audio::load_mono_wav(path)?;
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
