//! PulseAudio (PipeWire-pulse) blocking capture and playback.
//!
//! Uses the synchronous `pa_simple` API: one blocking stream per direction,
//! which maps cleanly onto the monitor thread model (read block, process,
//! write block). Device names are the same node names `parecord` uses, and
//! `None` means "server default", which is how the monitor follows the
//! current output without any profile or port juggling.

use anyhow::{Context, Result};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::sample::{Format, Spec};
use libpulse_binding::stream::Direction;
use libpulse_simple_binding::Simple;

/// Combo-jack mic input on this machine (ALC287, card hw:2).
pub const JACK_SRC: &str = "alsa_input.pci-0000_c1_00.6.HiFi__Mic2__source";

/// Frames per I/O block. 512 @ 48 kHz ~= 10.7 ms, matches the DSP hop.
pub const BLOCK_FRAMES: usize = 512;
pub const CHANNELS: usize = 2;
pub const RATE: u32 = 48_000;

fn spec() -> Spec {
    Spec {
        format: Format::FLOAT32NE,
        channels: CHANNELS as u8,
        rate: RATE,
    }
}

fn record_attr() -> BufferAttr {
    BufferAttr {
        maxlength: u32::MAX,
        tlength: u32::MAX,
        prebuf: u32::MAX,
        minreq: u32::MAX,
        // Request small fragments: BLOCK stereo-f32 frames in bytes.
        fragsize: (BLOCK_FRAMES * CHANNELS * 4) as u32,
    }
}

fn playback_attr() -> BufferAttr {
    BufferAttr {
        maxlength: u32::MAX,
        // ~20 ms target latency, one block minimum request, one block prebuffer.
        tlength: (BLOCK_FRAMES * CHANNELS * 4 * 2) as u32,
        prebuf: (BLOCK_FRAMES * CHANNELS * 4) as u32,
        minreq: (BLOCK_FRAMES * CHANNELS * 4) as u32,
        fragsize: u32::MAX,
    }
}

fn f32_to_bytes(samples: &[f32]) -> &[u8] {
    // SAFETY: f32 and u8 have compatible layout for a byte view of the same
    // allocation; length is scaled exactly and alignment only gets looser.
    unsafe {
        std::slice::from_raw_parts(
            samples.as_ptr() as *const u8,
            samples.len() * std::mem::size_of::<f32>(),
        )
    }
}

pub struct Block {
    pub samples: Vec<f32>,
}

impl Block {
    pub fn zeroed() -> Self {
        Self {
            samples: vec![0.0; BLOCK_FRAMES * CHANNELS],
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        f32_to_bytes(&self.samples)
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let len = self.samples.len() * std::mem::size_of::<f32>();
        let ptr = self.samples.as_mut_ptr() as *mut u8;
        // SAFETY: same allocation, exact byte length.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

/// Load any wav hound understands and return mono f32 (left channel).
pub fn load_mono_wav(path: &std::path::Path) -> Result<(Vec<f32>, u32)> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("reading {}", path.display()))?;
    let spec = reader.spec();
    let mono: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect::<Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Float, 32) => {
            reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?
        }
        (fmt, bits) => anyhow::bail!("unsupported wav format: {fmt:?}/{bits}"),
    };
    let channels = spec.channels as usize;
    let mono: Vec<f32> = mono.chunks(channels.max(1)).map(|ch| ch[0]).collect();
    Ok((mono, spec.sample_rate))
}

pub struct Recorder {
    inner: Simple,
}

impl Recorder {
    /// `device`: explicit node name, or `None` for the server default source.
    pub fn open(device: Option<&str>) -> Result<Self> {
        let inner = Simple::new(
            None,
            "breadnotes",
            Direction::Record,
            device,
            "breadnotes capture",
            &spec(),
            None,
            Some(&record_attr()),
        )
        .with_context(|| {
            format!(
                "opening capture stream on {:?}",
                device.unwrap_or("<default>")
            )
        })?;
        Ok(Self { inner })
    }

    /// Returns true if a capture stream can be opened on this device.
    pub fn probe(device: &str) -> bool {
        Self::open(Some(device)).is_ok()
    }

    pub fn read_block(&self, block: &mut Block) -> Result<()> {
        let bytes = block.as_bytes_mut();
        self.inner.read(bytes).context("capture read failed")?;
        Ok(())
    }

    /// Left channel only, deinterleaved.
    pub fn read_mono(&self, out: &mut [f32]) -> Result<()> {
        let mut block = Block::zeroed();
        // Fast path when the caller wants exactly one block.
        if out.len() == BLOCK_FRAMES {
            self.read_block(&mut block)?;
            for (i, s) in out.iter_mut().enumerate() {
                *s = block.samples[2 * i];
            }
            return Ok(());
        }
        let mut filled = 0;
        while filled < out.len() {
            self.read_block(&mut block)?;
            for i in 0..BLOCK_FRAMES {
                if filled == out.len() {
                    break;
                }
                out[filled] = block.samples[2 * i];
                filled += 1;
            }
        }
        Ok(())
    }
}

pub struct Player {
    inner: Simple,
}

impl Player {
    /// `device`: explicit sink name, or `None` for the server default sink.
    pub fn open(device: Option<&str>) -> Result<Self> {
        let inner = Simple::new(
            None,
            "breadnotes",
            Direction::Playback,
            device,
            "breadnotes monitor",
            &spec(),
            None,
            Some(&playback_attr()),
        )
        .with_context(|| {
            format!(
                "opening playback stream on {:?}",
                device.unwrap_or("<default>")
            )
        })?;
        Ok(Self { inner })
    }

    pub fn write_block(&self, block: &Block) -> Result<()> {
        self.inner
            .write(block.as_bytes())
            .context("playback write failed")?;
        Ok(())
    }
}
