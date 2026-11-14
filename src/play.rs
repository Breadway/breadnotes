//! `play` mode and `render`: audio-triggered synthesis.
//!
//! The jack input is pitch-tracked in real time (YIN on overlapping
//! frames); stable pitches fire synth voices and silence releases them.
//! `play` does this live to the output. `render` runs the identical driver
//! over a wav file so detection + synthesis can be verified offline with
//! `analyze`.

use anyhow::{Context, Result};
use std::path::Path;

use crate::audio::{self, Block, Player, Recorder};
use crate::dsp::Biquad;
use crate::pitch;
use crate::poly::{self, PolyDetector};
use crate::synth::Synth;

const DET_FRAME: usize = poly::POLY_FRAME; // 4096
const DET_HOP: usize = 256;
const SR: u32 = audio::RATE;
/// Sustained input below this rms ends all notes (~-46 dBFS).
const OFF_RMS: f32 = 0.005;
/// Consecutive agreeing matches before voices change.
const STABLE_N: usize = 2;
/// Hops below OFF_RMS before release.
const SILENCE_HOPS: usize = 4;

fn velocity_from_rms(rms: f32) -> f32 {
    let db = 20.0 * rms.max(1e-6).log10();
    ((db + 48.0) / 36.0).clamp(0.08, 1.0)
}

pub struct Trigger {
    pub time: f64,
    pub label: String,
    pub midis: Vec<i32>,
    pub vel: f32,
    pub on: bool,
}

/// Block-wise audio -> synth driver. Each hop runs a chroma template match
/// over the trailing window; stable matches voice the synth (chord pitch
/// classes at their strongest octaves, singles at YIN-verified pitch) and
/// silence releases everything. Sample counter drives event timestamps.
pub struct Driver {
    hp: Biquad,
    ring: Vec<f32>,
    poly: PolyDetector,
    synth: Synth,
    sample_rate: f32,
    total: u64,
    pending_name: Option<String>,
    pending_pcs: Vec<u8>,
    stable: usize,
    sounding: Vec<i32>,
    sounding_name: String,
    silent_hops: usize,
    run_min_rms: f32,
    noise_rms: f32,
    events: Vec<Trigger>,
}

impl Driver {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            hp: Biquad::highpass(75.0, 0.7071, sample_rate),
            ring: vec![0.0; DET_FRAME],
            poly: PolyDetector::new(sample_rate),
            synth: Synth::new(sample_rate),
            sample_rate,
            total: 0,
            pending_name: None,
            pending_pcs: Vec::new(),
            stable: 0,
            sounding: Vec::new(),
            sounding_name: String::new(),
            silent_hops: 0,
            run_min_rms: f32::MAX,
            noise_rms: 0.0,
            events: Vec::new(),
        }
    }

    pub fn drain_events(&mut self) -> Vec<Trigger> {
        std::mem::take(&mut self.events)
    }

    fn time(&self) -> f64 {
        self.total as f64 / self.sample_rate as f64
    }

    /// Voice template pitch classes at their strongest octaves in the
    /// current frame. Returns sorted midis.
    fn voice_midis(&self, pcs: &[u8]) -> Vec<i32> {
        let mag = self.poly.last_mag();
        if mag.is_empty() {
            return Vec::new();
        }
        let peak = mag.iter().fold(0.0f32, |a, &b| a.max(b));
        let bin_hz = self.sample_rate / poly::POLY_FRAME as f32;
        let mut midis: Vec<i32> = Vec::new();
        for &pc in pcs {
            let mut best_midi = pc as i32 + 60;
            let mut best_mag = 0.0f32;
            for midi in (24..=96).filter(|m| m % 12 == pc as i32) {
                let f = 440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0);
                let b = (f / bin_hz).round() as isize;
                let mut m = 0.0f32;
                for k in (b - 1)..=(b + 1) {
                    if k >= 0 && (k as usize) < mag.len() {
                        m = m.max(mag[k as usize]);
                    }
                }
                if m > best_mag {
                    best_mag = m;
                    best_midi = midi;
                }
            }
            if best_mag > peak * 0.02 {
                midis.push(best_midi);
            }
        }
        midis.sort_unstable();
        midis.dedup();
        midis.truncate(poly::MAX_NOTES);
        midis
    }

    fn apply_set(&mut self, name: &str, midis: &[i32], vel: f32) {
        if midis == self.sounding.as_slice() && name == self.sounding_name {
            return;
        }
        for m in self.sounding.drain(..) {
            self.synth.note_off(m);
        }
        let mut added = Vec::new();
        for &m in midis {
            self.synth.note_on(m, vel);
            added.push(m);
        }
        self.events.push(Trigger {
            time: self.time(),
            label: name.to_string(),
            midis: added.clone(),
            vel,
            on: !added.is_empty(),
        });
        self.sounding = added;
        self.sounding_name = name.to_string();
    }

    fn all_off(&mut self) {
        for m in self.sounding.drain(..) {
            self.synth.note_off(m);
        }
        self.sounding_name.clear();
        self.pending_name = None;
        self.pending_pcs.clear();
        self.stable = 0;
    }

    fn detect_hop(&mut self, hop: &[f32]) {
        self.ring.copy_within(DET_HOP.., 0);
        self.ring[DET_FRAME - DET_HOP..].copy_from_slice(hop);
        let rms = (self.ring.iter().map(|x| x * x).sum::<f32>() / DET_FRAME as f32).sqrt();

        // Track the ambient floor (fast down, slow up) so silence is judged
        // against the noise actually present, not a fixed level. Chords need
        // a clear margin above it; without this, colored noise matches into
        // phantom chords during rests.
        if self.noise_rms <= 0.0 {
            self.noise_rms = rms.max(1e-6);
        } else if rms < self.noise_rms {
            self.noise_rms = 0.7 * self.noise_rms + 0.3 * rms;
        } else {
            self.noise_rms += 0.0005 * (rms - self.noise_rms);
        }

        if rms < OFF_RMS || rms < self.noise_rms * 1.8 {
            self.silent_hops += 1;
            if self.silent_hops >= SILENCE_HOPS {
                self.all_off();
            }
            return;
        }
        self.silent_hops = 0;

        let chroma = self.poly.frame_chroma(&self.ring);
        let matched = poly::match_chroma(&chroma);
        match matched {
            Some((name, pcs, _)) => {
                if self.pending_name.as_deref() == Some(name.as_str()) {
                    self.stable += 1;
                    self.run_min_rms = self.run_min_rms.min(rms);
                    // Same chord re-attacked: energy jump retriggers.
                    if rms > self.run_min_rms * 6.3 && self.stable >= STABLE_N {
                        let vel = velocity_from_rms(rms);
                        for &m in &self.sounding.clone() {
                            self.synth.note_on(m, vel);
                        }
                        self.run_min_rms = rms;
                    }
                } else {
                    self.pending_name = Some(name);
                    self.pending_pcs = pcs;
                    self.stable = 1;
                    self.run_min_rms = rms;
                }
                if self.stable >= STABLE_N {
                    let vel = velocity_from_rms(rms);
                    let midis = self.voice_midis(&self.pending_pcs.clone());
                    let mut name = self.pending_name.clone().unwrap_or_default();
                    // Single notes: the spectral match names a template
                    // octave, but the voiced note comes from YIN. Label the
                    // note the user actually hears, not "G#4 (G#2)".
                    if midis.len() == 1 {
                        name = pitch::note_name(midis[0]);
                    }
                    self.apply_set(&name, &midis, vel);
                }
            }
            None => {
                self.pending_name = None;
                self.pending_pcs.clear();
                self.stable = 0;
            }
        }
    }

    /// `input`/`output` are mono slices of equal length (any multiple of
    /// DET_HOP works; partial tails are held for the next call).
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        // Prefilter into a scratch buffer so `input` can be borrowed cleanly.
        let mut filt = vec![0.0f32; input.len()];
        for (i, &s) in input.iter().enumerate() {
            filt[i] = self.hp.process(s);
        }
        let mut done = 0;
        while done + DET_HOP <= filt.len() {
            self.detect_hop(&filt[done..done + DET_HOP]);
            self.total += DET_HOP as u64;
            let out = &mut output[done..done + DET_HOP];
            self.synth.render(out);
            done += DET_HOP;
        }
        // Leftover tail (< 1 hop): hold for next call, output silence.
        for s in output[done..].iter_mut() {
            *s = 0.0;
        }
    }
}

pub fn cmd_play(sink: Option<String>) -> Result<()> {
    // Playback replaces passthrough: stop the monitor worker first.
    let _ = crate::monitor::cmd_off();
    let src = if Recorder::probe(crate::audio::JACK_SRC) {
        Some(crate::audio::JACK_SRC)
    } else {
        None
    };
    println!(
        "playing from {} to {} (Ctrl-C to stop) ...",
        src.unwrap_or("<default source>"),
        sink.as_deref().unwrap_or("<default sink>")
    );
    let rec = Recorder::open(src)?;
    let play = Player::open(sink.as_deref())?;
    let mut driver = Driver::new(SR as f32);
    let mut input = Block::zeroed();
    let mut output = Block::zeroed();
    let mut mono_in = vec![0.0f32; audio::BLOCK_FRAMES];
    let mut mono_out = vec![0.0f32; audio::BLOCK_FRAMES];
    loop {
        rec.read_block(&mut input)?;
        for i in 0..audio::BLOCK_FRAMES {
            mono_in[i] = input.samples[2 * i];
        }
        driver.process(&mono_in, &mut mono_out);
        for t in driver.drain_events() {
            if t.on {
                let notes: Vec<String> = t.midis.iter().map(|m| pitch::note_name(*m)).collect();
                println!(
                    "[{:>7.2}s] {} ({}) (vel {:.2})",
                    t.time,
                    t.label,
                    notes.join(" "),
                    t.vel
                );
            }
        }
        for i in 0..audio::BLOCK_FRAMES {
            output.samples[2 * i] = mono_out[i];
            output.samples[2 * i + 1] = mono_out[i];
        }
        play.write_block(&output)?;
    }
}

/// Offline twin of `play`: resynthesize a wav file for verification.
pub fn cmd_render(input: &Path, output: &Path) -> Result<()> {
    let (samples, sr) = audio::load_mono_wav(input)?;
    let mut driver = Driver::new(sr as f32);
    let mut rendered = vec![0.0f32; samples.len()];
    // Driver consumes multiples of DET_HOP; process in chunks.
    let mut pos = 0;
    while pos + DET_HOP <= samples.len() {
        let end = (pos + DET_HOP * 32).min(samples.len() / DET_HOP * DET_HOP);
        let end = end - (end - pos) % DET_HOP;
        driver.process(&samples[pos..end], &mut rendered[pos..end]);
        pos = end;
    }
    // Tail stays silent (zeros).
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(output, spec)
        .with_context(|| format!("writing {}", output.display()))?;
    for &s in &rendered {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    writer.finalize()?;
    let ons = driver.drain_events().into_iter().filter(|e| e.on).count();
    println!(
        "rendered {} samples, {} note-ons -> {}",
        rendered.len(),
        ons,
        output.display()
    );
    Ok(())
}
