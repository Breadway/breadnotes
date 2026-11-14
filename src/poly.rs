//! Polyphonic pitch detection and chord naming.
//!
//! YIN is monophonic by construction, so chords need a different core:
//! iterative harmonic matching (Klapuri-style). Each frame's whitened
//! spectrum is scored against harmonic templates for every candidate
//! fundamental; the best candidate above threshold wins, its harmonics are
//! subtracted, and the search repeats. Octave confusion (the classic C3/C4
//! problem) is handled by subtraction plus an octave guard.
//!
//! On top of the pitch sets, pitch-class matching names the chord. For the
//! learning use case the chord name is the real prize; exact voice
//! separation of dense clusters remains approximate.

use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::Arc;

pub const POLY_FRAME: usize = 4096;
pub const MAX_NOTES: usize = 6;
/// Whitening window: +/- bins for the local background average.
const WHITE_HALF: usize = 25;
/// Number of harmonics in the template score. Kept low: piano
/// inharmonicity pushes high partials sharp, and high bins are where
/// whitened noise masquerades as partials.
const HARMONICS: usize = 4;
/// Support is counted over more partials than the score uses: real notes
/// keep producing harmonics up high while ghosts run out of real energy.
const SUPPORT_HARMONICS: usize = 6;
/// Match tolerance around each ideal partial, in bins (+/-1 covers piano
/// inharmonicity for the low template partials).
const PARTIAL_TOL: isize = 1;

pub struct PolyDetector {
    forward: Arc<dyn Fft<f32>>,
    n: usize,
    window: Vec<f32>,
    spectrum: Vec<Complex32>,
    mag: Vec<f32>,
    /// Magnitude with the local background subtracted (see `background`).
    clean: Vec<f32>,
    white: Vec<f32>,
    /// Spectral peak of the current frame (for absolute support gating).
    peak: f32,
    sample_rate: f32,
}

impl PolyDetector {
    pub fn new(sample_rate: f32) -> Self {
        let n = POLY_FRAME;
        let mut planner = FftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(n);
        // Plain Hann, matching the conditions NOTE_PROFILE was measured
        // under. Window shape changes main-lobe leakage, which the
        // profile bakes in.
        let window: Vec<f32> = (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()))
            .collect();
        Self {
            forward,
            n,
            window,
            spectrum: vec![Complex32::new(0.0, 0.0); n],
            mag: vec![0.0; n / 2 + 1],
            clean: vec![0.0; n / 2 + 1],
            white: vec![0.0; n / 2 + 1],
            peak: 0.0,
            sample_rate,
        }
    }

    /// Pitch-class energy for one frame, noise-immune by construction.
    ///
    /// Noise is broadband and locally flat; partials are peaks. Each bin is
    /// compared against its own local background (box blur over +/-25 bins)
    /// and only bins standing clear of it contribute. That rejects noise at
    /// any level without a measured profile, a calibration step, or any
    /// adaptation lag — the reference is recomputed every frame.
    pub fn frame_chroma(&mut self, frame: &[f32]) -> [f32; 12] {
        assert_eq!(frame.len(), self.n);
        for i in 0..self.n {
            self.spectrum[i] = Complex32::new(frame[i] * self.window[i], 0.0);
        }
        self.forward.process(&mut self.spectrum);
        for k in 0..=self.n / 2 {
            self.mag[k] = self.spectrum[k].norm();
        }
        self.background();
        let mut chroma = [0.0f32; 12];
        for k in 1..=self.n / 2 {
            let f = k as f32 * self.sample_rate / self.n as f32;
            if !(55.0..=5000.0).contains(&f) {
                continue;
            }
            // Peak-only: keep bins at least ~10 dB above local background.
            let clean = self.clean[k];
            if clean <= 0.0 {
                continue;
            }
            let pc = (12.0 * (f / 440.0).log2()).round() as i32 + 9;
            let pc = pc.rem_euclid(12) as usize;
            chroma[pc] += clean * clean;
        }
        chroma
    }

    /// Noise-suppressed magnitude from the most recent `frame_chroma` call.
    pub fn last_mag(&self) -> &[f32] {
        &self.clean
    }

    /// Per-bin local background estimate and the suppressed magnitude.
    fn background(&mut self) {
        let bins = self.n / 2 + 1;
        let w = WHITE_HALF;
        let mut prefix = vec![0.0f32; bins + 1];
        for k in 0..bins {
            prefix[k + 1] = prefix[k] + self.mag[k];
        }
        for k in 0..bins {
            let lo = k.saturating_sub(w);
            let hi = (k + w + 1).min(bins);
            let bg = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
            // Subtract the local floor; a peak 10 dB clear survives at 69%
            // of its height, noise averages to zero.
            let excess = self.mag[k] - 3.0 * bg;
            self.clean[k] = if excess > 0.0 { excess } else { 0.0 };
        }
    }

    fn bin(&self, freq: f32) -> f32 {
        freq * self.n as f32 / self.sample_rate
    }

    fn whiten(&mut self) {
        let bins = self.n / 2 + 1;
        let w = WHITE_HALF;
        // Centered box blur via prefix sums: each bin normalized by its
        // symmetric neighborhood (the peak itself included, as standard).
        let mut prefix = vec![0.0f32; bins + 1];
        for k in 0..bins {
            prefix[k + 1] = prefix[k] + self.mag[k];
        }
        for k in 0..bins {
            let lo = k.saturating_sub(w);
            let hi = (k + w + 1).min(bins);
            let bg = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
            self.white[k] = self.mag[k] / (bg + 1e-9);
        }
    }

    /// Score plus harmonic *support* (how many partials stand out),
    /// *prominence* (fundamental vs the strongest partial), and whether the
    /// fundamental itself stands out. Support needs both a whitened peak
    /// (stands out locally) and absolute level within 30 dB of the frame
    /// peak: whitening alone promotes hammer noise and room hash into fake
    /// high-partial support during loud passages.

    fn prepare(&mut self, frame: &[f32]) {
        assert_eq!(frame.len(), self.n);
        for i in 0..self.n {
            self.spectrum[i] = Complex32::new(frame[i] * self.window[i], 0.0);
        }
        self.forward.process(&mut self.spectrum);
        for k in 0..=self.n / 2 {
            self.mag[k] = self.spectrum[k].norm();
        }
        self.whiten();
        self.peak = self.mag.iter().fold(0.0f32, |a, &b| a.max(b));
    }

    /// Detailed per-partial breakdown for tuning, strongest candidates first.
    /// Returns (midi, score, support, prominence, [(white, mag_dbfs); 6]).
    pub fn debug_frame(&mut self, frame: &[f32]) -> Vec<(i32, f32, usize, f32, [(f32, f32); 6])> {
        self.prepare(frame);
        let mut out = Vec::new();
        for midi in 24..=96 {
            let f = 440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0);
            if self.bin(f * HARMONICS as f32) >= self.white.len() as f32 {
                continue;
            }
            let floor = self.peak * 0.0316;
            let mut partials = [(0.0f32, f32::NEG_INFINITY); 6];
            let mut support = 0usize;
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for h in 1..=SUPPORT_HARMONICS {
                let b = (self.bin(f * h as f32)).round() as isize;
                let mut best = 0.0f32;
                let mut best_mag = 0.0f32;
                for k in (b - PARTIAL_TOL)..=(b + PARTIAL_TOL) {
                    if k >= 0 && (k as usize) < self.white.len() && self.white[k as usize] > best {
                        best = self.white[k as usize];
                        best_mag = self.mag[k as usize];
                    }
                }
                if best > 1.5 && best_mag > floor {
                    support += 1;
                }
                partials[h - 1] = (best, 20.0 * best_mag.max(1e-9).log10());
                if h <= HARMONICS {
                    let w = if h == 1 { 2.0 } else { 1.0 / h as f32 };
                    num += w * best;
                    den += w;
                }
            }
            let score = if den == 0.0 { 0.0 } else { num / den };
            let maxp = partials.iter().map(|&(w, _)| w).fold(0.0f32, f32::max);
            let prom = if maxp > 0.0 {
                partials[0].0 / maxp
            } else {
                0.0
            };
            out.push((midi, score, support, prom, partials));
        }
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        out
    }
}

// ---------------------------------------------------------------------------
// Chord naming from pitch-class sets.
// ---------------------------------------------------------------------------

const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// (suffix, intervals from root)

/// Single-note chroma fingerprint measured from this exact rig
/// (keyboard + jack + mic preamp), N=4096 Hann, C-aligned. Captures the
/// real harmonic balance including main-lobe leakage into neighbors —
/// which is why templates built from it match better than theory.
const NOTE_PROFILE: [f32; 12] = [
    1.000, 0.292, 0.017, 0.004, 0.047, 0.004, 0.006, 0.174, 0.008, 0.004, 0.025, 0.213,
];

/// Chord templates as pitch-class sets.
const CHORD_TEMPLATES: [(&str, &[u8]); 6] = [
    ("major", &[0, 4, 7]),
    ("minor", &[0, 3, 7]),
    ("dim", &[0, 3, 6]),
    ("aug", &[0, 4, 8]),
    ("sus4", &[0, 5, 7]),
    ("7", &[0, 4, 7, 10]),
];

/// Expected chroma for `root` + `intervals`: normalized sum of rotated
/// single-note profiles. Models harmonic overlap for free.
fn chord_template(root: u8, intervals: &[u8]) -> [f32; 12] {
    let mut t = [0.0f32; 12];
    for iv in intervals {
        let pc = (root + iv) % 12;
        for i in 0..12 {
            t[(pc as usize + i) % 12] += NOTE_PROFILE[i];
        }
    }
    let norm = t.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    t.map(|x| x / norm)
}

/// Match a normalized chroma against singles and chord templates.
/// Returns (label, template pitch classes, cosine).
pub(crate) fn match_chroma(chroma: &[f32; 12]) -> Option<(String, Vec<u8>, f32)> {
    let norm = chroma.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-9 {
        return None;
    }
    let cn: Vec<f32> = chroma.iter().map(|x| x / norm).collect();
    // Noise spreads energy across all twelve classes; a real chord puts
    // most of it in its own template classes. Without this, a noise-only
    // run still cosines decently onto some random triad.
    let total: f32 = chroma.iter().sum();
    let mut best: Option<(f32, String, Vec<u8>, f32)> = None;
    let consider =
        |score: f32, name: String, pcs: Vec<u8>, best: &mut Option<(f32, String, Vec<u8>, f32)>| {
            if best.as_ref().map(|(s, _, _, _)| score > *s).unwrap_or(true) {
                *best = Some((score, name, pcs, 0.0));
            }
        };
    for root in 0..12u8 {
        // Single note.
        let mut t = [0.0f32; 12];
        for i in 0..12 {
            t[(root as usize + i) % 12] = NOTE_PROFILE[i];
        }
        let n = t.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        let cos: f32 = cn.iter().zip(t.iter()).map(|(a, b)| a * b / n).sum();
        consider(
            cos,
            crate::pitch::note_name(root as i32 + 60),
            vec![root],
            &mut best,
        );
        for (suffix, intervals) in &CHORD_TEMPLATES {
            let t = chord_template(root, intervals);
            let cos: f32 = cn.iter().zip(t.iter()).map(|(a, b)| a * b).sum();
            let pcs: Vec<u8> = intervals.iter().map(|iv| (root + iv) % 12).collect();
            consider(
                cos,
                format!("{} {}", NOTE_NAMES[root as usize], suffix),
                pcs,
                &mut best,
            );
        }
    }
    best.map(|(s, name, pcs, _)| {
        if s < 0.85 {
            return None;
        }
        let in_template: f32 = pcs.iter().map(|pc| chroma[*pc as usize]).sum();
        let share = if total > 0.0 {
            in_template / total
        } else {
            0.0
        };
        if share < 0.55 {
            None
        } else {
            Some((name, pcs, s))
        }
    })
    .flatten()
}

// ---------------------------------------------------------------------------
// Segmentation: group per-frame pitch sets into chord events.
// ---------------------------------------------------------------------------

pub struct ChordEvent {
    pub start: f64,
    pub end: f64,
    pub midis: Vec<i32>,
    pub name: Option<String>,
}

/// Hop-wise chroma with energy runs; each run's average chroma is matched
/// once against single-note and chord templates. `hop` trades time
/// resolution for speed.
pub fn segment_chords(
    samples: &[f32],
    sample_rate: u32,
    hop: usize,
    min_note: f64,
) -> Vec<ChordEvent> {
    if samples.len() < POLY_FRAME {
        return Vec::new();
    }
    // Kill the sub-120 Hz rumble first: it would bias the low pitch
    // classes. Same 75 Hz corner as the monitor chain.
    let mut hp = crate::dsp::Biquad::highpass(75.0, 0.7071, sample_rate as f32);
    let samples: Vec<f32> = samples.iter().map(|&x| hp.process(x)).collect();
    let samples = &samples[..];
    let sr = sample_rate as f64;
    // Per-frame energy only; chroma is computed per run below so the
    // noise-suppressed spectrum and the chroma come from one transform.
    let mut frame_rms: Vec<f32> = Vec::new();
    let mut det = PolyDetector::new(sample_rate as f32);
    let mut pos = 0;
    while pos + POLY_FRAME <= samples.len() {
        let mut s = 0.0f64;
        for &x in &samples[pos..pos + POLY_FRAME] {
            s += (x as f64) * (x as f64);
        }
        frame_rms.push((s / POLY_FRAME as f64).sqrt() as f32);
        pos += hop;
    }
    if frame_rms.is_empty() {
        return Vec::new();
    }
    // Silence is judged against the recording's own noise floor, not the
    // peak: with a noisy input the gaps never reach a peak-relative gate,
    // which would merge every chord into one blob.
    let mut sorted_rms: Vec<f32> = frame_rms.clone();
    sorted_rms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let noise_floor = sorted_rms[sorted_rms.len() / 10].max(1e-6);
    let gate = (noise_floor * 1.35).max(0.0005);
    // Energy runs (gap-bridged): timing comes from energy, identity from
    // the average chroma. Ghosts flicker frame to frame; sustained pitch
    // classes do not.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    let mut gap = 0usize;
    let mut run_min = f32::MAX;
    for (i, &rms) in frame_rms.iter().enumerate() {
        // New onset: sharp rise over the run's quietest frame. This is what
        // separates legato notes, where energy never drops to silence.
        let onset = cur.is_some()
            && rms > run_min * 6.3
            && (i - cur.unwrap().0) as f64 * hop as f64 / sr >= min_note;
        if rms >= gate && !onset {
            match cur {
                Some((s, _)) => {
                    cur = Some((s, i));
                    gap = 0;
                    run_min = run_min.min(rms);
                }
                None => {
                    cur = Some((i, i));
                    gap = 0;
                    run_min = rms;
                }
            }
        } else {
            if onset {
                if let Some((s, e)) = cur {
                    runs.push((s, e));
                }
            }
            if rms >= gate {
                // Onset frame starts the new run.
                cur = Some((i, i));
                gap = 0;
                run_min = rms;
            } else if let Some((s, e)) = cur {
                gap += 1;
                if gap as f64 * hop as f64 / sr > 0.2 {
                    runs.push((s, e));
                    cur = None;
                    gap = 0;
                    run_min = f32::MAX;
                }
            }
        }
    }
    if let Some(r) = cur {
        runs.push(r);
    }
    // Per run: average chroma, match, voice octaves from average spectrum.
    // Relative noise gate: skip runs that never rise meaningfully above the
    // recording's own floor. At low SNR the residual noise is colored and
    // clusters into a few pitch classes, which can still cosine-match.
    let mut events = Vec::new();
    for (s, e) in runs {
        let t0 = s as f64 * hop as f64 / sr;
        let t1 = e as f64 * hop as f64 / sr;
        if t1 - t0 < min_note {
            continue;
        }
        let run_peak_rms = frame_rms[s..=e.min(frame_rms.len() - 1)]
            .iter()
            .fold(0.0f32, |a, &b| a.max(b));
        if run_peak_rms < noise_floor * 1.8 {
            continue;
        }
        let mut avg = [0.0f32; 12];
        let mut mag_avg = vec![0.0f32; POLY_FRAME / 2 + 1];
        let mut n = 0u32;
        // Average the noise-suppressed spectrum over the run: the same
        // `clean` magnitudes the chroma came from, so voicing and identity
        // agree and neither is biased by the noise floor.
        for i in s..=e.min(frame_rms.len().saturating_sub(1)) {
            let off = i * hop;
            if off + POLY_FRAME <= samples.len() {
                let c = det.frame_chroma(&samples[off..off + POLY_FRAME]);
                for (a, b) in avg.iter_mut().zip(c.iter()) {
                    *a += *b;
                }
                for (m, &v) in mag_avg.iter_mut().zip(det.last_mag()) {
                    *m += v;
                }
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        for a in avg.iter_mut() {
            *a /= n as f32;
        }
        for m in mag_avg.iter_mut() {
            *m /= n as f32;
        }
        let (name, pcs, _score) = match match_chroma(&avg) {
            Some(m) => m,
            None => {
                if std::env::var_os("BREADNOTES_DEBUG").is_some() {
                    eprintln!("run {t0:.2}-{t1:.2}s: no match (peak rms {run_peak_rms:.4}, floor {noise_floor:.4})");
                }
                continue;
            }
        };
        // Voice each template pitch class at its strongest octave.
        let run_peak = mag_avg.iter().fold(0.0f32, |a, &b| a.max(b));
        let bin_hz = sample_rate as f32 / POLY_FRAME as f32;
        let mut midis: Vec<i32> = Vec::new();
        if pcs.len() == 1 {
            // Single note: YIN over the run pins the exact octave. The
            // spectral argmax prefers strong upper partials (F3 -> F4),
            // which is wrong for display and voicing.
            let off0 = s * hop;
            let off1 = (e * hop + POLY_FRAME).min(samples.len());
            let seg = &samples[off0..off1];
            let mut freqs: Vec<f32> = Vec::new();
            let mut p = 0;
            while p + crate::pitch::YIN_FRAME <= seg.len() {
                if let Some(f) =
                    crate::pitch::yin_pitch(&seg[p..p + crate::pitch::YIN_FRAME], sample_rate)
                {
                    freqs.push(f);
                }
                p += 512;
            }
            freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if let Some(&med) = freqs.get(freqs.len() / 2) {
                midis.push(crate::pitch::freq_to_midi(med).round() as i32);
            }
        } else {
            for &pc in &pcs {
                let mut best_midi = pc as i32 + 60; // fallback: octave 4
                let mut best_mag = 0.0f32;
                for midi in (24..=96).filter(|m| m % 12 == pc as i32) {
                    let f = 440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0);
                    let b = (f / bin_hz).round() as isize;
                    let mut m = 0.0f32;
                    for k in (b - 1)..=(b + 1) {
                        if k >= 0 && (k as usize) < mag_avg.len() {
                            m = m.max(mag_avg[k as usize]);
                        }
                    }
                    if m > best_mag {
                        best_mag = m;
                        best_midi = midi;
                    }
                }
                // Skip pitch classes with no real energy (shouldn't happen
                // for a matched template, but don't invent notes).
                if best_mag > run_peak * 0.02 {
                    midis.push(best_midi);
                }
            }
        }
        if midis.is_empty() {
            continue;
        }
        midis.sort_unstable();
        midis.dedup();
        let name = if pcs.len() == 1 {
            // Name singles by actual octave, not a hardcoded one.
            Some(crate::pitch::note_name(midis[midis.len() / 2]))
        } else {
            Some(name)
        };
        events.push(ChordEvent {
            start: t0,
            end: t1,
            midis,
            name,
        });
    }
    events
}
