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

pub fn cmd_chords(path: &Path) -> Result<()> {
    let (mono, sr) = audio::load_mono_wav(path)?;
    let events = crate::poly::segment_chords(&mono, sr, 1024, 0.15);
    if events.is_empty() {
        println!("no chords detected");
        return Ok(());
    }
    for e in &events {
        let notes: Vec<String> = e.midis.iter().map(|m| pitch::note_name(*m)).collect();
        println!(
            "{:>7.2}-{:<7.2}s  {:<24} {}",
            e.start,
            e.end,
            notes.join(" "),
            e.name.as_deref().unwrap_or("-")
        );
    }
    println!("{} event(s)", events.len());
    Ok(())
}

/// Debug tuning aid: top template scores for the frame at `time`.
pub fn cmd_scores(path: &Path, time: f64) -> Result<()> {
    let (mono, sr) = audio::load_mono_wav(path)?;
    let mut hp = crate::dsp::Biquad::highpass(75.0, 0.7071, sr as f32);
    let mono: Vec<f32> = mono.iter().map(|&x| hp.process(x)).collect();
    let off = (time * sr as f64) as usize;
    let frame = &mono[off..(off + crate::poly::POLY_FRAME).min(mono.len())];
    let mut det = crate::poly::PolyDetector::new(sr as f32);
    println!("top candidates at t={time:.2}s (partials: white/mag-dB):");
    for (midi, score, sup, prom, parts) in det.debug_frame(frame).into_iter().take(10) {
        let p: Vec<String> = parts
            .iter()
            .map(|&(w, m)| format!("{w:.1}/{m:.0}"))
            .collect();
        println!(
            "  midi {midi:>3} {:>4}  score {score:5.2}  support {sup}  prom {prom:.2}\n      {}",
            pitch::note_name(midi),
            p.join(" ")
        );
    }
    Ok(())
}
