//! `profile` subcommand: measure the idle input's noise spectrum and save it.
//!
//! The user keeps the input quiet for a few seconds; we capture the left
//! channel, average its STFT magnitude (same transform the gate uses), and
//! persist the per-bin profile the monitor subtracts at runtime.

use anyhow::{Context, Result};

use crate::audio::Recorder;
use crate::dsp;
use crate::monitor::profile_path;

pub fn cmd_profile(seconds: u64) -> Result<()> {
    let src = if Recorder::probe(crate::audio::JACK_SRC) {
        Some(crate::audio::JACK_SRC)
    } else {
        None
    };
    println!(
        "recording {} s of quiet input from {} ...",
        seconds,
        src.unwrap_or("<default source>")
    );
    let rec = Recorder::open(src)?;
    let total = seconds as usize * crate::audio::RATE as usize;
    let mut samples = vec![0.0f32; total];
    rec.read_mono(&mut samples)
        .context("capturing quiet input")?;

    let profile = dsp::measure_profile(&samples);
    dsp::save_profile(&profile_path(), &profile)?;
    println!(
        "saved {} bins to {}",
        profile.len(),
        profile_path().display()
    );

    // Human-readable band summary: each band's share of the raw profile
    // power, anchored to the measured broadband rms so the numbers are real
    // dBFS.
    let total_rms =
        (samples.iter().map(|x| x * x).sum::<f32>() / samples.len().max(1) as f32).sqrt();
    let total_db = 20.0 * total_rms.max(1e-9).log10();
    // Map profile bins (linear, sr/N per bin) onto log bands, as power
    // shares anchored to the measured broadband rms.
    let edges: Vec<f64> = {
        let (lo, hi) = (20.0f64, 20_000.0f64);
        (0..=15)
            .map(|i| lo * (hi / lo).powf(i as f64 / 15.0))
            .collect()
    };
    let n = dsp::GATE_FFT_SIZE;
    let sr = crate::audio::RATE as f64;
    let bin_hz = sr / n as f64;
    let mut band_power = vec![0.0f64; 15];
    let mut total_power = 0.0f64;
    for (k, &mag) in profile.iter().enumerate() {
        let p = mag as f64 * mag as f64;
        total_power += p;
        let hz = k as f64 * bin_hz;
        for b in 0..15 {
            if hz >= edges[b] && hz < edges[b + 1] {
                band_power[b] += p;
                break;
            }
        }
    }
    println!("band floor (dBFS rms):");
    for b in 0..15 {
        let db = if total_power > 0.0 && band_power[b] > 0.0 {
            10.0 * (band_power[b] / total_power).log10() + total_db as f64
        } else {
            f64::NEG_INFINITY
        };
        println!("  {:>6.0}-{:<6.0} Hz  {:6.1}", edges[b], edges[b + 1], db);
    }
    Ok(())
}
