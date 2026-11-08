//! `notes` subcommand: live note display for practice.
//!
//! Captures the jack input, runs YIN pitch tracking on overlapping frames,
//! and prints note names as they stabilize. Silence and the noise floor are
//! rejected by an energy gate plus a stability requirement (same pitch
//! across consecutive frames) instead of printing every wobble.

use anyhow::Result;

use crate::audio::Recorder;
use crate::pitch;

const FRAME: usize = pitch::YIN_FRAME;
const HOP: usize = 512;
const SR: u32 = crate::audio::RATE;
/// Frames below this rms are treated as silence (~-40 dBFS).
const GATE_RMS: f32 = 0.01;
/// Consecutive agreeing frames required before a note is announced.
const STABLE_N: usize = 3;

pub fn cmd_notes() -> Result<()> {
    let src = if Recorder::probe(crate::audio::JACK_SRC) {
        Some(crate::audio::JACK_SRC)
    } else {
        None
    };
    println!(
        "listening on {} (Ctrl-C to stop) ...",
        src.unwrap_or("<default source>")
    );
    let rec = Recorder::open(src)?;
    let mut ring = vec![0.0f32; FRAME];
    let mut block = vec![0.0f32; HOP];
    let mut pending: Option<i32> = None;
    let mut stable_count = 0usize;
    let mut current: Option<i32> = None;
    let t0 = std::time::Instant::now();

    loop {
        rec.read_mono(&mut block)?;
        ring.copy_within(HOP.., 0);
        ring[FRAME - HOP..].copy_from_slice(&block);

        let rms = (ring.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt();
        let midi = if rms < GATE_RMS {
            None
        } else {
            pitch::yin_pitch(&ring, SR).map(|f| pitch::freq_to_midi(f).round() as i32)
        };

        match midi {
            Some(m) if Some(m) == pending => {
                stable_count += 1;
            }
            Some(m) => {
                pending = Some(m);
                stable_count = 1;
            }
            None => {
                pending = None;
                stable_count = 0;
                if current.take().is_some() {
                    // Note ended; stay quiet until the next stable pitch.
                }
            }
        }
        if stable_count >= STABLE_N {
            if current != pending {
                current = pending;
                if let Some(m) = current {
                    println!(
                        "[{:>7.2}s] {}",
                        t0.elapsed().as_secs_f64(),
                        pitch::note_name(m)
                    );
                }
            }
        }
    }
}
