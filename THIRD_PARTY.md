# Third-party components

* Rust crates pinned in `Cargo.lock`: `anyhow`, `clap`, `hound`, `rustfft`,
  `libc`, `libpulse-binding` and `libpulse-simple-binding`, under MIT and
  Apache-2.0 licences. The PulseAudio bindings link against the system
  `libpulse` library (LGPL-2.1-or-later), which is not bundled.
* `tests/fixtures/chords_*.wav` are synthetic chord audio fixtures generated
  for the offline chord detector tests. They contain no third-party audio
  recordings.
