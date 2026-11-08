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
use crate::synth::Synth;

const DET_FRAME: usize = pitch::YIN_FRAME; // 2048
const DET_HOP: usize = 256;
const SR: u32 = audio::RATE;
/// Input at or above this rms opens a note (~-42 dBFS).
const ON_RMS: f32 = 0.008;
/// Sustained input below this rms ends the note (~-46 dBFS).
const OFF_RMS: f32 = 0.005;
/// Consecutive agreeing frames before a pitch fires.
const STABLE_N: usize = 4;
/// Hops below OFF_RMS before release.
const SILENCE_HOPS: usize = 4;

fn velocity_from_rms(rms: f32) -> f32 {
    let db = 20.0 * rms.max(1e-6).log10();
    ((db + 48.0) / 36.0).clamp(0.08, 1.0)
}

pub struct Trigger {
    pub time: f64,
    pub midi: i32,
    pub vel: f32,
    pub on: bool,
}

/// Block-wise audio -> synth driver. Feeds `input` (mono) through onset and
/// pitch tracking, updates the synth, renders into `output` (mono, same
/// length). Sample counter drives event timestamps.
pub struct Driver {
    hp: Biquad,
    ring: Vec<f32>,
    synth: Synth,
    sample_rate: f32,
    total: u64,
    pending: Option<i32>,
    stable: usize,
    sounding: Option<i32>,
    silent_hops: usize,
    run_min_rms: f32,
    attack_rms: f32,
    events: Vec<Trigger>,
}

impl Driver {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            hp: Biquad::highpass(75.0, 0.7071, sample_rate),
            ring: vec![0.0; DET_FRAME],
            synth: Synth::new(sample_rate),
            sample_rate,
            total: 0,
            pending: None,
            stable: 0,
            sounding: None,
            silent_hops: 0,
            run_min_rms: f32::MAX,
            attack_rms: 0.0,
            events: Vec::new(),
        }
    }

    pub fn drain_events(&mut self) -> Vec<Trigger> {
        std::mem::take(&mut self.events)
    }

    fn fire_on(&mut self, midi: i32, vel: f32) {
        if self.sounding == Some(midi) {
            return;
        }
        if let Some(old) = self.sounding.take() {
            self.synth.note_off(old);
            self.events.push(Trigger {
                time: self.total as f64 / self.sample_rate as f64,
                midi: old,
                vel: 0.0,
                on: false,
            });
        }
        self.synth.note_on(midi, vel);
        self.events.push(Trigger {
            time: self.total as f64 / self.sample_rate as f64,
            midi,
            vel,
            on: true,
        });
        self.sounding = Some(midi);
    }

    fn fire_off(&mut self) {
        if let Some(old) = self.sounding.take() {
            self.synth.note_off(old);
            self.events.push(Trigger {
                time: self.total as f64 / self.sample_rate as f64,
                midi: old,
                vel: 0.0,
                on: false,
            });
        }
        self.pending = None;
        self.stable = 0;
    }

    fn detect_hop(&mut self, hop: &[f32]) {
        self.ring.copy_within(DET_HOP.., 0);
        self.ring[DET_FRAME - DET_HOP..].copy_from_slice(hop);
        let rms = (self.ring.iter().map(|x| x * x).sum::<f32>() / DET_FRAME as f32).sqrt();

        if rms < OFF_RMS {
            self.silent_hops += 1;
            if self.silent_hops >= SILENCE_HOPS {
                self.fire_off();
            }
            return;
        }
        self.silent_hops = 0;

        let midi = if rms >= ON_RMS {
            pitch::yin_pitch(&self.ring, SR).map(|f| pitch::freq_to_midi(f).round() as i32)
        } else {
            None
        };
        match (midi, self.pending) {
            (Some(m), Some(p)) if m == p => {
                self.stable += 1;
                self.run_min_rms = self.run_min_rms.min(rms);
                // Same pitch re-attacked: energy jump retriggers.
                if rms > self.run_min_rms * 6.3 && self.stable >= STABLE_N {
                    let vel = velocity_from_rms(rms);
                    self.synth.note_on(m, vel);
                    self.events.push(Trigger {
                        time: self.total as f64 / self.sample_rate as f64,
                        midi: m,
                        vel,
                        on: true,
                    });
                    self.sounding = Some(m);
                    self.run_min_rms = rms;
                }
            }
            (Some(m), _) => {
                self.pending = Some(m);
                self.stable = 1;
                self.run_min_rms = rms;
                self.attack_rms = rms;
            }
            (None, _) => {
                self.pending = None;
                self.stable = 0;
            }
        }
        if self.stable >= STABLE_N {
            if let Some(m) = self.pending {
                let vel = velocity_from_rms(self.attack_rms.max(rms));
                self.fire_on(m, vel);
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
                println!(
                    "[{:>7.2}s] {} (vel {:.2})",
                    t.time,
                    pitch::note_name(t.midi),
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
