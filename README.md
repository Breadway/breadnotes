# breadnotes

Practice-friendly instrument input from the laptop's combo headphone jack.

The jack's mic contact hears line-level sources as mono-on-left with mic
bias and a noise floor. breadnotes captures that input, denoises it with a
measured stationary noise profile, routes it to the current output with low
latency, and tracks pitch for learning feedback. It replaces the earlier
`jackmonitor` shell script + ffmpeg pipeline with a single Rust binary.

## Commands

```
breadnotes monitor on [sink]   # background jack -> denoise -> output
breadnotes monitor off         # stop
breadnotes monitor status      # running pid + routing
breadnotes monitor restart     # off + on
breadnotes profile [--seconds N]  # measure the quiet-input noise profile
breadnotes notes               # live note names as you play (Ctrl-C stops)
breadnotes analyze <file.wav>  # offline note detection check
breadnotes play [sink]         # play the jack input through the built-in
                               # synth instead of passthrough (stops monitor)
breadnotes render <in.wav> <out.wav>  # offline resynthesis check
```

The monitor resolves the sink at start time (explicit name or server
default), so it follows Bluetooth/speakers/HDMI via a restart. The noise
profile lives at `~/.config/breadnotes/noise_profile.bin`; without one the
gate runs in bypass and says so in the log.

## Layout

- `audio.rs` - blocking PulseAudio (PipeWire-pulse) capture/playback
- `dsp.rs` - biquads, STFT spectral gate, profile persistence, monitor chain
- `pitch.rs` - YIN pitch tracking, note naming, energy segmentation
- `monitor.rs` - daemon management + worker loop
- `profile.rs` / `notes.rs` / `analyze.rs` - monitor support subcommands
- `synth.rs` - polyphonic additive synth voices (fast attack, decaying
  harmonics, release on note-off)
- `play.rs` - live audio-triggered `play` driver + offline `render` twin

## Roadmap

- `practice` mode: pick a scale, get hit/miss feedback per note
- chord roots (dominant pitch already works; true polyphony is a project)
- metronome + session logging
- global quantum option for the latency obsessed

## License

The project is licensed under the MIT License; see [LICENSE](LICENSE).

Third-party components and their licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
