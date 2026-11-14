//! `monitor` subcommand: background jack-to-output routing with the DSP chain.
//!
//! `on` spawns a detached child running the hidden `__run` worker (new
//! session via setsid, stdio pointed at the log file), records its pid, and
//! verifies it stays up. `off`/`status` work off the pidfile plus a
//! `/proc` cmdline check, so stale pidfiles can never fake a running state.
//! Starting also sweeps the legacy `jackmonitor` ffmpeg process, since both
//! would otherwise drive the output at once.

use anyhow::{Context, Result};
use std::fs;
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::audio::{self, Block, Player, Recorder};
use crate::dsp::{self, MonitorChain};

const LEGACY_MARKER: &str = "Filtered jack monitor";

fn runtime_dir() -> PathBuf {
    std::env::var("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"))
}

fn pid_path() -> PathBuf {
    runtime_dir().join("breadnotes.pid")
}
fn meta_path() -> PathBuf {
    runtime_dir().join("breadnotes.meta")
}
fn log_path() -> PathBuf {
    runtime_dir().join("breadnotes.log")
}

pub fn profile_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home)
        .join(".config")
        .join("breadnotes")
        .join("noise_profile.bin")
}

fn proc_state(pid: i32) -> Option<char> {
    // /proc/<pid>/stat: pid (comm) state ... — comm may contain spaces and
    // parens, so split after the last ')'.
    let raw = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = raw.rsplit_once(')')?.1.trim_start().to_string();
    after.chars().next()
}

/// True if the process exists and is not a zombie.
fn proc_alive(pid: i32) -> bool {
    !matches!(proc_state(pid), None | Some('Z'))
}

fn proc_cmdline(pid: i32) -> Option<String> {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    Some(
        raw.iter()
            .map(|&b| if b == 0 { b' ' } else { b })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|b| b as char)
            .collect(),
    )
}

/// Pids of live processes whose cmdline contains `marker`.
fn find_marker(marker: &str) -> Vec<i32> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|s| s.parse::<i32>().ok()) else {
            continue;
        };
        if pid == std::process::id() as i32 {
            continue;
        }
        if proc_cmdline(pid)
            .map(|c| c.contains(marker))
            .unwrap_or(false)
        {
            out.push(pid);
        }
    }
    out
}

fn signal(pid: i32, sig: libc::c_int) {
    // SAFETY: kill with a validated pid is side-effect free beyond signaling.
    unsafe {
        libc::kill(pid, sig);
    }
}

fn wait_gone(pid: i32, timeout: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        if !proc_alive(pid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    !proc_alive(pid)
}

/// Stop the legacy shell-based monitor if it is still around.
fn sweep_legacy() {
    for pid in find_marker(LEGACY_MARKER) {
        signal(pid, libc::SIGTERM);
    }
    std::thread::sleep(std::time::Duration::from_millis(500));
    for pid in find_marker(LEGACY_MARKER) {
        signal(pid, libc::SIGKILL);
    }
}

fn read_pidfile() -> Option<i32> {
    fs::read_to_string(pid_path())
        .ok()?
        .trim()
        .parse::<i32>()
        .ok()
}

fn self_running() -> Option<i32> {
    let pid = read_pidfile()?;
    if !proc_alive(pid) {
        return None;
    }
    let cmd = proc_cmdline(pid)?;
    if cmd.contains("breadnotes") {
        Some(pid)
    } else {
        None
    }
}

fn resolve_src() -> Option<String> {
    if Recorder::probe(audio::JACK_SRC) {
        Some(audio::JACK_SRC.to_string())
    } else {
        None
    }
}

pub fn cmd_on(sink: Option<String>, gain_db: f32) -> Result<()> {
    if let Some(pid) = self_running() {
        println!("already running (pid {pid}). Use `monitor restart` to restart it.");
        return Ok(());
    }
    let _ = fs::remove_file(pid_path());
    let _ = fs::remove_file(meta_path());
    sweep_legacy();

    let src = resolve_src();
    println!("input : {}", src.as_deref().unwrap_or("<default source>"));
    println!("output: {}", sink.as_deref().unwrap_or("<default sink>"));
    println!("gain  : {gain_db:+.1} dB");

    let log = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_path())
        .context("opening log file")?;
    let log_err = log.try_clone().context("cloning log handle")?;
    let exe = std::env::current_exe().context("locating own binary")?;
    let mut cmd = Command::new(exe);
    cmd.arg("__run")
        .arg(src.as_deref().unwrap_or("-"))
        .arg(sink.as_deref().unwrap_or("-"))
        .arg(format!("{gain_db}"))
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err);
    // SAFETY: setsid in the child between fork and exec; no locks held.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = cmd.spawn().context("spawning monitor worker")?;
    let pid = child.id() as i32;
    fs::write(pid_path(), pid.to_string()).context("writing pidfile")?;
    let mut meta = fs::File::create(meta_path()).context("writing metafile")?;
    writeln!(
        meta,
        "src={}\nsnk={}\ngain={gain_db:+.1} dB",
        src.as_deref().unwrap_or("-"),
        sink.as_deref().unwrap_or("-")
    )?;

    std::thread::sleep(std::time::Duration::from_secs(2));
    if proc_alive(pid) {
        println!("on (pid {pid}). Log: {}", log_path().display());
        Ok(())
    } else {
        let _ = fs::remove_file(pid_path());
        let _ = fs::remove_file(meta_path());
        anyhow::bail!("worker died on start. See {}", log_path().display());
    }
}

pub fn cmd_off() -> Result<()> {
    if let Some(pid) = self_running() {
        signal(pid, libc::SIGTERM);
        if !wait_gone(pid, std::time::Duration::from_secs(3)) {
            signal(pid, libc::SIGKILL);
        }
    }
    sweep_legacy();
    let _ = fs::remove_file(pid_path());
    let _ = fs::remove_file(meta_path());
    println!("off");
    Ok(())
}

pub fn cmd_status() -> Result<()> {
    match self_running() {
        Some(pid) => {
            println!("running (pid {pid})");
            if let Ok(meta) = fs::read_to_string(meta_path()) {
                print!("{meta}");
            }
            Ok(())
        }
        None => {
            println!("stopped");
            std::process::exit(1);
        }
    }
}

/// Worker body: capture -> DSP -> playback, in BLOCK-sized steps.
pub fn run_worker(src: &str, sink: &str, gain_db: f32) -> Result<()> {
    let src_opt = if src == "-" { None } else { Some(src) };
    let sink_opt = if sink == "-" { None } else { Some(sink) };
    let rec = Recorder::open(src_opt)?;
    let play = Player::open(sink_opt)?;
    let profile = dsp::load_profile(&profile_path()).ok();
    if profile.is_none() {
        eprintln!("breadnotes: no noise profile, gate in bypass (run `breadnotes profile`)");
    }
    let mut chain = MonitorChain::new(profile, audio::RATE as f32, gain_db);
    eprintln!(
        "breadnotes: worker up (gate {}, gain {:.1} dB)",
        if chain.gate_active() {
            "active"
        } else {
            "bypass"
        },
        chain.gain_db()
    );
    let mut input = Block::zeroed();
    let mut output = Block::zeroed();
    loop {
        rec.read_block(&mut input)?;
        chain.process_block(&input.samples, &mut output.samples);
        play.write_block(&output)?;
    }
}

/// Offline verification: run the monitor chain over a wav file.
/// Lets the gate/gain be measured without a live session.
pub fn run_offline(input: &std::path::Path, output: &std::path::Path, gain_db: f32) -> Result<()> {
    let (samples, sr) = crate::audio::load_mono_wav(input)?;
    let profile = dsp::load_profile(&profile_path()).ok();
    let mut chain = MonitorChain::new(profile, sr as f32, gain_db);
    let out = chain.process_mono(&samples);
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(output, spec)?;
    for &v in &out {
        w.write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    w.finalize()?;
    println!("wrote {} ({} samples, gain {gain_db:+.1} dB)", output.display(), out.len());
    Ok(())
}
