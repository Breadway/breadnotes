//! Pitch tracking (YIN) and note naming.
//!
//! YIN (de Cheveigne and Kawahara, 2002) is a time-domain fundamental
//! estimator: squared-difference function, cumulative-mean normalization,
//! then the first dip below an absolute threshold with parabolic
//! interpolation. No FFT, no training data, and it handles the harmonic
//! content of a keyboard well. It is inherently monophonic: on chords it
//! reports the dominant pitch.

pub const YIN_FRAME: usize = 2048;
pub const YIN_THRESHOLD: f32 = 0.15;

/// Estimate the fundamental in Hz, or `None` if the frame looks unvoiced.
pub fn yin_pitch(frame: &[f32], sample_rate: u32) -> Option<f32> {
    let half = frame.len() / 2;
    if half < 16 {
        return None;
    }
    // Cheaper voiced check first: skip silence outright.
    let energy: f32 = frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32;
    if energy.sqrt() < 1e-4 {
        return None;
    }
    // 1. Squared difference function.
    let mut diff = vec![0.0f32; half];
    for tau in 1..half {
        let mut s = 0.0;
        for j in 0..half {
            let d = frame[j] - frame[j + tau];
            s += d * d;
        }
        diff[tau] = s;
    }
    // 2. Cumulative mean normalization.
    let mut cm = vec![1.0f32; half];
    let mut running = 0.0;
    for tau in 1..half {
        running += diff[tau];
        if running > 0.0 {
            cm[tau] = diff[tau] * tau as f32 / running;
        }
    }
    // 3. Absolute threshold: first dip below it, walk to the local minimum.
    // Constrain the search to 40 Hz .. 5 kHz.
    let tau_min = (sample_rate as f32 / 5000.0).ceil() as usize;
    let tau_max = (sample_rate as f32 / 40.0).floor() as usize;
    let tau_max = tau_max.min(half - 2);
    let mut best: Option<usize> = None;
    let mut tau = tau_min.max(2);
    while tau <= tau_max {
        if cm[tau] < YIN_THRESHOLD {
            let mut t = tau;
            while t + 1 <= tau_max && cm[t + 1] < cm[t] {
                t += 1;
            }
            best = Some(t);
            break;
        }
        tau += 1;
    }
    let t = best?;
    // 4. Parabolic interpolation around the minimum.
    if t == 0 || t + 1 >= half {
        return Some(sample_rate as f32 / t.max(1) as f32);
    }
    let (x0, x1, x2) = (cm[t - 1], cm[t], cm[t + 1]);
    let denom = x0 - 2.0 * x1 + x2;
    let refined = if denom.abs() < 1e-9 {
        t as f32
    } else {
        t as f32 + (x0 - x2) / (2.0 * denom)
    };
    if refined < 1.0 {
        return None;
    }
    Some(sample_rate as f32 / refined)
}

pub fn freq_to_midi(freq: f32) -> f32 {
    69.0 + 12.0 * (freq / 440.0).log2()
}

const NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Nearest note name for a MIDI number, e.g. 60 -> "C4".
pub fn note_name(midi: i32) -> String {
    let pc = midi.rem_euclid(12) as usize;
    let octave = midi.div_euclid(12) - 1;
    format!("{}{}", NAMES[pc], octave)
}

/// One detected note event.
pub struct NoteEvent {
    pub start: f64,
    pub end: f64,
    pub midi: i32,
    pub freq: f32,
}

/// Segment `samples` (mono, `sample_rate`) into note events.
///
/// Frames below an adaptive floor (peak frame energy minus 28 dB) are
/// silence. Every active frame gets a YIN pitch; consecutive frames with
/// the same rounded pitch form a run, split further on sharp energy
/// re-attacks (repeated notes). Runs shorter than `min_note` are dropped,
/// and each survivor is reported with its median pitch.
pub fn segment_notes(
    samples: &[f32],
    sample_rate: u32,
    _drop_db: f32,
    min_note: f64,
    _min_gap: f64,
) -> Vec<NoteEvent> {
    let sr = sample_rate as f64;
    let hop = 512usize;
    if samples.len() < YIN_FRAME {
        return Vec::new();
    }
    // Per-hop-frame energy + pitch.
    let mut frames: Vec<(f64, f32, Option<f32>)> = Vec::new(); // (time, rms, freq)
    let mut pos = 0;
    while pos + YIN_FRAME <= samples.len() {
        let mut s = 0.0f64;
        for &x in &samples[pos..pos + YIN_FRAME] {
            s += (x as f64) * (x as f64);
        }
        frames.push((pos as f64 / sr, (s / YIN_FRAME as f64).sqrt() as f32, None));
        pos += hop;
    }
    if frames.is_empty() {
        return Vec::new();
    }
    let peak = frames.iter().map(|(_, r, _)| *r).fold(0.0f32, f32::max);
    let floor = peak * 10f32.powf(-28.0 / 20.0);
    for i in 0..frames.len() {
        if frames[i].1 >= floor {
            let off = i * hop;
            if off + YIN_FRAME <= samples.len() {
                frames[i].2 = yin_pitch(&samples[off..off + YIN_FRAME], sample_rate);
            }
        }
    }
    // Group into runs of equal rounded pitch, splitting on re-attacks.
    let mut events = Vec::new();
    let mut run: Vec<usize> = Vec::new(); // frame indices
    let mut run_min_rms = f32::MAX;
    let flush = |run: &[usize], events: &mut Vec<NoteEvent>| {
        if run.is_empty() {
            return;
        }
        let start = frames[run[0]].0;
        let end = frames[*run.last().unwrap()].0;
        if end - start < min_note {
            return;
        }
        let mut freqs: Vec<f32> = run.iter().filter_map(|&i| frames[i].2).collect();
        if freqs.is_empty() {
            return;
        }
        freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = freqs[freqs.len() / 2];
        events.push(NoteEvent {
            start,
            end,
            midi: freq_to_midi(median).round() as i32,
            freq: median,
        });
    };
    for fi in 0..frames.len() {
        let (t, rms, freq) = frames[fi];
        let midi = freq.map(|f| freq_to_midi(f).round() as i32);
        let run_midi = run
            .first()
            .and_then(|&i| frames[i].2.map(|f| freq_to_midi(f).round() as i32));
        let reattack = !run.is_empty()
            && rms > run_min_rms * 6.3 // +16 dB over the run's quietest frame
            && (t - frames[run[0]].0) >= min_note;
        if midi.is_some() && midi == run_midi && !reattack {
            run.push(fi);
            run_min_rms = run_min_rms.min(rms);
        } else {
            flush(&run, &mut events);
            run.clear();
            run_min_rms = f32::MAX;
            if midi.is_some() {
                run.push(fi);
                run_min_rms = rms;
            }
        }
    }
    flush(&run, &mut events);
    events
}
