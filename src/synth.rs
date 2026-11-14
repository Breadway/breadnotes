//! Built-in polyphonic synthesizer.
//!
//! Piano-flavored additive voices: a fundamental plus decaying harmonics,
//! fast attack, frequency-dependent exponential decay (low notes ring
//! longer, like strings), and a short release on note-off. No samples, no
//! SoundFont, no dependencies — a few dozen lines that turn detected MIDI
//! pitches into something pleasant enough to practice against.

const HARMONICS: [(f32, f32); 5] = [
    (1.0, 1.0),
    (2.0, 0.35),
    (3.0, 0.16),
    (4.0, 0.08),
    (5.0, 0.04),
];
const ATTACK_SECS: f32 = 0.004;
const RELEASE_SECS: f32 = 0.06;
const RELEASE_CUTOFF_SECS: f32 = 0.5;

pub fn midi_to_freq(midi: i32) -> f32 {
    440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0)
}

struct Voice {
    midi: i32,
    freq: f32,
    phase: f32, // fundamental cycles, wraps at 1.0
    vel: f32,
    age: u64, // samples since note_on
    released_at: Option<u64>,
    sample_rate: f32,
}

impl Voice {
    fn decay_tau(&self) -> f32 {
        // Low notes ring longer. C3 ~= 1.3 s, C6 ~= 0.6 s.
        (440.0 / self.freq).powf(0.4) * 0.8
    }

    fn finished(&self) -> bool {
        if let Some(r) = self.released_at {
            let rt = self.age.saturating_sub(r) as f32 / self.sample_rate;
            return rt > RELEASE_CUTOFF_SECS;
        }
        // Unreleased but decayed 60+ dB: inaudible, reclaim the voice.
        self.age as f32 / self.sample_rate > 8.0 * self.decay_tau()
    }

    fn render(&mut self, out: &mut [f32]) {
        let tau = self.decay_tau();
        for s in out.iter_mut() {
            let t = self.age as f32 / self.sample_rate;
            let attack = (t / ATTACK_SECS).min(1.0);
            let base = attack * self.vel;
            let mut v = 0.0f32;
            for &(mult, amp) in &HARMONICS {
                // Higher harmonics die faster: the piano-like part.
                let dec = (-t * mult.powf(0.7) / tau).exp();
                let ph = (self.phase * mult) % 1.0;
                v += amp * dec * (2.0 * std::f32::consts::PI * ph).sin();
            }
            let mut a = base * v;
            if let Some(r) = self.released_at {
                let rt = self.age.saturating_sub(r) as f32 / self.sample_rate;
                a *= (-rt / RELEASE_SECS).exp();
            }
            *s += a;
            self.phase = (self.phase + self.freq / self.sample_rate) % 1.0;
            self.age += 1;
        }
    }
}

pub struct Synth {
    voices: Vec<Voice>,
    max_voices: usize,
    sample_rate: f32,
    /// Smoothed output gain. Voice count changes stepwise, so the gain is
    /// slewed per sample; an instant gain step is itself an audible click.
    gain: f32,
}

impl Synth {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            voices: Vec::new(),
            max_voices: 24,
            sample_rate,
            gain: 0.0,
        }
    }

    pub fn note_on(&mut self, midi: i32, vel: f32) {
        // Retrigger: release any live voice on the same pitch first.
        for v in self.voices.iter_mut().filter(|v| v.midi == midi) {
            if v.released_at.is_none() {
                v.released_at = Some(v.age);
            }
        }
        if self.voices.len() >= self.max_voices {
            // Steal a *released* voice only. Removing a sounding voice
            // mid-render is an instant amplitude drop, i.e. a click.
            let victim = self
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| v.released_at.is_some())
                .max_by_key(|(_, v)| v.age)
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    self.voices.remove(i);
                }
                None => return, // all sounding: drop the new note, stay clean
            }
        }
        self.voices.push(Voice {
            midi,
            freq: midi_to_freq(midi),
            phase: 0.0,
            vel: vel.clamp(0.0, 1.0),
            age: 0,
            released_at: None,
            sample_rate: self.sample_rate,
        });
    }

    pub fn note_off(&mut self, midi: i32) {
        for v in self.voices.iter_mut().filter(|v| v.midi == midi) {
            if v.released_at.is_none() {
                v.released_at = Some(v.age);
            }
        }
    }

    /// Render `out.len()` mono frames.
    ///
    /// Gain staging matters more than the oscillator here: raw voices sum to
    /// 3-5x full scale for a four-note chord, and the old single tanh both
    /// squashed the waveform (crest ~6 dB) and generated audible steps at
    /// loud points. Instead the sum is scaled by 1/voice count (amplitude
    /// preserving, so any chord peaks like one note) and that scale is
    /// slewed over ~5 ms, then clamped only as a safety net.
    pub fn render(&mut self, out: &mut [f32]) {
        for s in out.iter_mut() {
            *s = 0.0;
        }
        let active = self.voices.len().max(1) as f32;
        for v in self.voices.iter_mut() {
            v.render(out);
        }
        self.voices.retain(|v| !v.finished());
        let target = 0.55 / active;
        let k = 1.0 - (-1.0 / (0.005 * self.sample_rate)).exp();
        for s in out.iter_mut() {
            self.gain += k * (target - self.gain);
            *s = (*s * self.gain).clamp(-0.949, 0.949);
        }
    }
}
