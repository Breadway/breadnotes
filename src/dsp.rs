//! DSP chain for the monitor path.
//!
//! Signal flow (mono after the input tap):
//!
//! ```text
//! left channel -> highpass 75 Hz -> lowpass 18 kHz -> spectral gate
//!               -> limiter -> dual mono out (L+R)
//! ```
//!
//! The spectral gate is a fixed-profile STFT subtractor: a noise magnitude
//! profile measured once from the idle input (`breadnotes profile`) is
//! subtracted per bin with smoothed gains. Stationary noise needs no
//! adaptation, so there is no tracking lag and no pumping on program
//! material. Algorithmic latency is one window minus one hop.

use anyhow::{Context, Result};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Second-order (12 dB/oct) biquads, RBJ cookbook, direct form I.
// ---------------------------------------------------------------------------

pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    fn new(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// Highpass, `freq` in Hz, `q` ~ 0.707 for Butterworth response.
    pub fn highpass(freq: f32, q: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * freq / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        Self::new(
            (1.0 + cos) / 2.0,
            -(1.0 + cos),
            (1.0 + cos) / 2.0,
            1.0 + alpha,
            -2.0 * cos,
            1.0 - alpha,
        )
    }

    /// Lowpass, `freq` in Hz, `q` ~ 0.707 for Butterworth response.
    pub fn lowpass(freq: f32, q: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * freq / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        Self::new(
            (1.0 - cos) / 2.0,
            1.0 - cos,
            (1.0 - cos) / 2.0,
            1.0 + alpha,
            -2.0 * cos,
            1.0 - alpha,
        )
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

// ---------------------------------------------------------------------------
// Fixed-profile spectral gate (STFT magnitude subtractor).
// ---------------------------------------------------------------------------

pub const GATE_FFT_SIZE: usize = 2048;
pub const GATE_HOP: usize = 1024;
const MARGIN: f32 = 1.2; // over-subtraction factor on the noise estimate
/// Local-background window for the spectral gate, in bins (~280 Hz each
/// side at 2048/48 kHz).
/// Learning rate for the silence-time noise estimate (per STFT hop).
const NOISE_LEARN: f32 = 0.10;
/// Decision-directed smoothing (~1 s at 21 ms per hop).
const DD_ALPHA: f32 = 0.98;
/// Consecutive silent frames required before the estimate is updated.
const SILENT_FRAMES: usize = 6;
const ATTACK_SMOOTH: f32 = 0.35; // gain smoothing when closing (fast)
const RELEASE_SMOOTH: f32 = 0.05; // gain smoothing when opening (slow)

pub struct SpectralGate {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    n: usize,
    hop: usize,
    window: Vec<f32>,
    /// Measured profile from an earlier session. Not used for gating any
    /// more (the gate reads the live background each frame); kept only so
    /// status can report whether a calibration exists.
    profile: Vec<f32>,
    /// Scratch: per-bin magnitude for the current frame.
    bg: Vec<f32>,
    /// Per-bin noise magnitude learned during silence.
    noise: Vec<f32>,
    /// Decision-directed SNR state: previous gain^2 and previous
    /// a posteriori SNR, per bin.
    prev_gain2: Vec<f32>,
    prev_gamma: Vec<f32>,
    /// Running minimum block rms, used to recognise silence.
    min_rms: f32,
    /// Consecutive silent frames; learning waits for a settled floor.
    silent_run: usize,
    min_gain: f32,
    frame: Vec<f32>,
    ola: Vec<f32>,
    gains: Vec<f32>,
    spectrum: Vec<Complex32>,
    pending: Vec<f32>,
    ready: VecDeque<f32>,
}

impl SpectralGate {
    pub fn new(profile: Vec<f32>, max_reduction_db: f32) -> Self {
        let n = GATE_FFT_SIZE;
        let hop = GATE_HOP;
        let mut planner = FftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        // sqrt-Hann at both analysis and synthesis gives perfect
        // reconstruction (product = Hann, 50% overlap sums to 1).
        let window: Vec<f32> = (0..n)
            .map(|i| {
                (0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())).sqrt()
            })
            .collect();
        let bins = n / 2 + 1;
        assert!(profile.is_empty() || profile.len() == bins);
        Self {
            forward,
            inverse,
            n,
            hop,
            window,
            bg: vec![0.0; bins],
            noise: profile.clone(),
            prev_gain2: vec![0.0; bins],
            prev_gamma: vec![1.0; bins],
            min_rms: 0.0,
            silent_run: 0,
            profile,
            min_gain: 10f32.powf(-max_reduction_db / 20.0),
            frame: vec![0.0; n],
            ola: vec![0.0; n],
            gains: vec![1.0; bins],
            spectrum: vec![Complex32::new(0.0, 0.0); n],
            pending: Vec::with_capacity(2 * hop),
            ready: VecDeque::with_capacity(2 * hop),
        }
    }


    /// True when a measured profile exists. Informational only: the gate
    /// adapts to the live noise floor, so a profile is never required.
    pub fn has_profile(&self) -> bool {
        !self.profile.is_empty()
    }

    fn step(&mut self) {
        let n = self.n;
        let hop = self.hop;
        let bins = n / 2 + 1;

        for i in 0..n {
            self.spectrum[i] = Complex32::new(self.frame[i] * self.window[i], 0.0);
        }
        self.forward.process(&mut self.spectrum);

        {
            // Local background via box blur over the current frame, the
            // same idea that makes chord detection noise-immune: noise is
            // locally flat, partials are peaks. Subtracting the local
            // background removes stationary noise at any level, instantly,
            // with no profile and no convergence period.
            // Neighbour-background estimation with a width that scales
            // with frequency. A fixed +/-16-bin window spans several
            // partials of a chord below ~300 Hz, inflating the median and
            // gating the fundamental away (E2 lost 19 dB relative to G3).
            // Proportional window keeps the estimate between harmonics.
            for k in 0..bins {
                self.bg[k] = self.spectrum[k].norm();
            }
            // Noise is learned from this input while it is silent, so the
            // estimate always matches the static actually present, and it
            // is a time average rather than a per-frame guess. Per-frame
            // background estimates are what produce "musical noise" -
            // isolated bins flickering in and out under sustained notes.
            let rms = (self.frame.iter().map(|x| x * x).sum::<f32>() / self.n as f32).sqrt();
            if self.min_rms <= 0.0 {
                self.min_rms = rms;
            } else if rms < self.min_rms {
                self.min_rms += 0.3 * (rms - self.min_rms);
            } else {
                self.min_rms += 0.0005 * (rms - self.min_rms);
            }
            // Learn only after sustained silence, and never let a loud bin
            // be absorbed. A momentary dip inside a held note used to be
            // classified as silence, the note was averaged into the noise
            // estimate, and subsequent frames subtracted it - audible as
            // the sound dropping out by 30+ dB mid-note.
            let silent = self.min_rms > 0.0 && rms < self.min_rms * 1.25;
            if silent {
                self.silent_run += 1;
            } else {
                self.silent_run = 0;
            }
            if self.silent_run >= SILENT_FRAMES {
                for k in 0..bins {
                    if self.bg[k] < self.noise[k] * 2.0 {
                        self.noise[k] += NOISE_LEARN * (self.bg[k] - self.noise[k]);
                    }
                }
            }
            for k in 0..bins {
                let mag = self.bg[k];
                // Decision-directed Wiener gain (Ephraim-Malah). The a
                // priori SNR blends the previous frame's gain with the
                // current observation, which suppresses stationary noise
                // strongly while avoiding the isolated-bin flicker that
                // plain subtraction produces and the shallow reduction a
                // plain Wiener gives at these over-subtraction factors.
                let floor = self.noise[k] * MARGIN + 1e-12;
                let gamma = (mag * mag) / (floor * floor);
                let xi = DD_ALPHA * self.prev_gain2[k] * self.prev_gamma[k]
                    + (1.0 - DD_ALPHA) * (gamma - 1.0).max(0.0);
                let target = (xi / (1.0 + xi)).clamp(self.min_gain, 1.0);
                self.prev_gain2[k] = target * target;
                self.prev_gamma[k] = gamma;
                let prev = self.gains[k];
                let smooth = if target < prev {
                    ATTACK_SMOOTH
                } else {
                    RELEASE_SMOOTH
                };
                let g = prev + smooth * (target - prev);
                self.gains[k] = g;
                self.spectrum[k] *= g;
                if k > 0 && k < n / 2 {
                    self.spectrum[n - k] *= g;
                }
            }
        }

        self.inverse.process(&mut self.spectrum);
        let scale = 1.0 / n as f32;
        for i in 0..n {
            self.ola[i] += self.spectrum[i].re * scale * self.window[i];
        }
        self.ready.extend(self.ola.drain(..hop));
        self.ola.resize(n, 0.0);
    }

    /// Push mono samples; pull exactly `out.len()` processed samples.
    /// Output lags input by (n - hop) samples after the initial fill.
    pub fn process_into(&mut self, input: &[f32], out: &mut [f32]) {
        self.pending.extend_from_slice(input);
        // Shift the frame by hop and append the newest hop of history.
        while self.pending.len() >= self.hop {
            let chunk: Vec<f32> = self.pending.drain(..self.hop).collect();
            self.frame.copy_within(self.hop.., 0);
            let base = self.n - self.hop;
            self.frame[base..].copy_from_slice(&chunk);
            self.step();
        }
        let mut filled = 0;
        while filled < out.len() {
            match self.ready.pop_front() {
                Some(s) => {
                    out[filled] = s;
                    filled += 1;
                }
                None => {
                    out[filled] = 0.0; // initial fill only
                    filled += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Noise profile measurement + persistence.
// ---------------------------------------------------------------------------

/// Mean per-bin magnitude spectrum of `samples` (mono), same STFT as the gate.
pub fn measure_profile(samples: &[f32]) -> Vec<f32> {
    let n = GATE_FFT_SIZE;
    let hop = GATE_HOP;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    // Same sqrt-Hann window the gate applies at analysis, so the profile
    // lives in exactly the units the gate compares against.
    let window: Vec<f32> = (0..n)
        .map(|i| (0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())).sqrt())
        .collect();
    let bins = n / 2 + 1;
    let mut acc = vec![0.0f32; bins];
    let mut count = 0u32;
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    let mut pos = 0;
    while pos + n <= samples.len() {
        for i in 0..n {
            buf[i] = Complex32::new(samples[pos + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..bins {
            acc[k] += buf[k].norm();
        }
        count += 1;
        pos += hop;
    }
    if count == 0 {
        return vec![0.0; bins];
    }
    acc.iter().map(|v| v / count as f32).collect()
}

/// On-disk format: u32 LE bin count, then f32 LE magnitudes.
pub fn save_profile(path: &Path, profile: &[f32]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = File::create(path)?;
    f.write_all(&(profile.len() as u32).to_le_bytes())?;
    for v in profile {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub fn load_profile(path: &Path) -> Result<Vec<f32>> {
    let mut f =
        File::open(path).with_context(|| format!("no noise profile at {}", path.display()))?;
    let mut len_buf = [0u8; 4];
    f.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len != GATE_FFT_SIZE / 2 + 1 {
        anyhow::bail!(
            "profile has {len} bins, gate expects {}",
            GATE_FFT_SIZE / 2 + 1
        );
    }
    let mut profile = vec![0.0f32; len];
    for v in profile.iter_mut() {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        *v = f32::from_le_bytes(b);
    }
    Ok(profile)
}

// ---------------------------------------------------------------------------
// Lookahead peak limiter.
// ---------------------------------------------------------------------------

/// Delays the signal by the lookahead window so gain reduction is already
/// in place when a peak arrives. Without the delay a limiter has to react
/// after the peak and clips or distorts it, which is why the old hard clamp
/// had to sit at -0.45 dBFS to stay safe.
pub struct Limiter {
    delay: Vec<f32>,
    pos: usize,
    gain: f32,
    attack: f32,
    release: f32,
    threshold: f32,
}

impl Limiter {
    pub fn new(
        sample_rate: f32,
        lookahead_ms: f32,
        attack_ms: f32,
        release_ms: f32,
        threshold: f32,
    ) -> Self {
        let n = ((sample_rate * lookahead_ms / 1000.0) as usize).max(1);
        Self {
            delay: vec![0.0; n],
            pos: 0,
            gain: 1.0,
            attack: 1.0 - (-1.0 / (attack_ms.max(0.01) * 0.001 * sample_rate)).exp(),
            release: 1.0 - (-1.0 / (release_ms.max(1.0) * 0.001 * sample_rate)).exp(),
            threshold,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let delayed = self.delay[self.pos];
        self.delay[self.pos] = x;
        self.pos += 1;
        if self.pos >= self.delay.len() {
            self.pos = 0;
        }
        let peak = x.abs();
        let target = if peak > self.threshold {
            self.threshold / peak
        } else {
            1.0
        };
        if target < self.gain {
            self.gain += self.attack * (target - self.gain);
        } else {
            self.gain += self.release * (target - self.gain);
        }
        delayed * self.gain
    }
}

// ---------------------------------------------------------------------------
// Full monitor chain: biquads -> gate -> makeup -> limiter, mono in, stereo out.
// ---------------------------------------------------------------------------

pub struct MonitorChain {
    hp: Biquad,
    lp: Biquad,
    gate: SpectralGate,
    limiter: Limiter,
    sample_rate: f32,
    /// Broadband gate state: input envelope, tracked ambient floor, and the
    /// applied VCA gain. Silence is muted outright rather than merely
    /// spectral-subtracted, which is what makes rests actually quiet.
    env: f32,
    floor_env: f32,
    vca: f32,
    /// Linear makeup gain applied after the gate. After, not before: the
    /// noise profile is measured in raw input units, so scaling earlier
    /// would invalidate it.
    makeup: f32,
    gain_db: f32,
}

impl MonitorChain {
    pub fn new(profile: Option<Vec<f32>>, sample_rate: f32, gain_db: f32) -> Self {
        let q = 0.7071;
        Self {
            hp: Biquad::highpass(45.0, q, sample_rate),
            lp: Biquad::lowpass(18_000.0, q, sample_rate),
            gate: SpectralGate::new(profile.unwrap_or_default(), 24.0),
            // 6 ms lookahead, 1 ms attack, 150 ms release, ceiling -1 dBFS.
            limiter: Limiter::new(sample_rate, 6.0, 1.0, 150.0, 0.891),
            sample_rate,
            makeup: 10f32.powf(gain_db / 20.0),
            gain_db,
            env: 0.0,
            floor_env: 0.0,
            vca: 0.0,
        }
    }

    pub fn gate_active(&self) -> bool {
        self.gate.has_profile()
    }

    /// Apply the monitor chain to a mono buffer (offline verification).
    pub fn process_mono(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut stereo = vec![0.0f32; samples.len() * 2];
        for (i, &s) in samples.iter().enumerate() {
            stereo[2 * i] = s;
            stereo[2 * i + 1] = s;
        }
        let mut out = vec![0.0f32; stereo.len()];
        self.process_block(&stereo, &mut out);
        out.chunks(2).map(|c| c[0]).collect()
    }

    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// `input`: interleaved stereo, left channel is the signal.
    /// `output`: interleaved stereo dual-mono, same frame count.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        assert!(input.len() % 2 == 0);
        let frames = input.len() / 2;
        let mut mono = vec![0.0f32; frames];
        for i in 0..frames {
            let s = input[2 * i]; // left channel carries the mic
            mono[i] = self.lp.process(self.hp.process(s));
        }
        let mut gated = vec![0.0f32; frames];
        self.gate.process_into(&mono, &mut gated);
        let sr: f32 = self.sample_rate;
        // Slower envelope than a peak follower: noise peaks fluctuate by
        // >10 dB frame to frame, so a fast envelope keeps tripping the gate
        // open on static. 20 ms attack / 60 ms release tracks note energy
        // while ignoring individual noise peaks.
        let a_att = 1.0 - (-1.0 / (0.020 * sr)).exp();
        let a_rel = 1.0 - (-1.0 / (0.060 * sr)).exp();
        let f_down = 1.0 - (-1.0 / (0.100 * sr)).exp();
        let f_up = 1.0 - (-1.0 / (20.0 * sr)).exp();
        let g_open = 1.0 - (-1.0 / (0.005 * sr)).exp();
        let g_close = 1.0 - (-1.0 / (0.150 * sr)).exp();
        for i in 0..frames {
            let s = gated[i];
            // Peak envelope, then a slowly-tracked ambient floor. The gate
            // opens only when the signal clears the floor by 6 dB.
            let ax = s.abs();
            if ax > self.env {
                self.env += a_att * (ax - self.env);
            } else {
                self.env += a_rel * (ax - self.env);
            }
            if self.floor_env <= 0.0 {
                self.floor_env = self.env;
            } else if self.env < self.floor_env {
                self.floor_env += f_down * (self.env - self.floor_env);
            } else {
                self.floor_env += f_up * (self.env - self.floor_env);
            }
            let target = if self.env > self.floor_env * 2.0 {
                1.0
            } else {
                0.0
            };
            if target > self.vca {
                self.vca += g_open * (target - self.vca);
            } else {
                self.vca += g_close * (target - self.vca);
            }
            let g = s * self.vca;
            let out = self.limiter.process(g * self.makeup);
            output[2 * i] = out;
            output[2 * i + 1] = out;
        }
    }
}
