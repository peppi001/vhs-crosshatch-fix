# VHS Crosshatch Fix

**0.2.0-alpha.1 — native Rust CPU port candidate, not a validated release.**

Phase-selective correction of periodic VHS luminance interference in PAL and NTSC tape-decode Y/C TBC files. A separate library API is intended for future integration into tape-decode-rs. No Python, NumPy, SciPy, CuPy, CUDA Toolkit or Python bundler is required to build or run this CPU candidate. The original implementation remains in Git history.

## Status

- PAL V5: FFT notch, horizontal harmonic subtraction, phase-tracked SOS filter and same-parity temporal stage ported to Rust.
- NTSC R3: R2 and residual phase-selective correction ported to Rust.
- CPU execution uses Rayon, RustFFT, and double-precision numerical primitives. Intermediate rounding and FFT operation order differ from the original; bit-exact equivalence and performance have **not** been established.
- Shared library, TBC adapter, CLI and egui desktop GUI.
- Native CUDA, asynchronous file I/O and Windows native chroma copy/offload are **not ported yet**. Chroma currently uses a bounded buffered copy. The `cuda` backend is explicitly rejected; `auto` selects CPU.
- CI builds Windows x64 and Linux x86-64 native candidates and runs synthetic tests. Real footage regression, GUI runtime and GPU tests are separate release gates.

## Build and run

Developers: install Rust using rustup. For Linux desktop builds, use the system development libraries listed in the workflow.

```sh
cargo test --release --no-default-features
cargo build --release
cargo run --release -- --help
cargo run --release -- recording.tbc --backend cpu
cargo run --release -- --gui
```

For a CLI-only build, use `cargo build --release --no-default-features`.

For users, extract the candidate binary archive from GitHub Actions. No Rust toolchain installation is intended. Linux GUI requires a compatible desktop and system graphics libraries. Without arguments the GUI opens. The CLI works with the same core library. Example on Windows:

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc"
.\vhs-crosshatch-fix.exe "recording.tbc" --backend cpu --output corrected.tbc
```

Linux:

```sh
./vhs-crosshatch-fix recording.tbc --backend cpu
```

Expected input triplet: `recording.tbc`, `recording_chroma.tbc`, `recording.tbc.json`. PAL/NTSC selection uses metadata. The output triplet is named `recording_CrosshatchFix*` by default. Luma is corrected; chroma and metadata are copied unchanged. Existing files are never intentionally overwritten; output is staged on the target filesystem. Cancellation is cooperative at field/copy boundaries.

Options: `--mode v4` disables the PAL temporal stage; `--ntsc-strength`, `--ntsc-residual`, and `--ntsc-coherent` retain the corresponding controls (coherent defaults to zero). Use only on affected recordings; keep original RF/TBC files.

## Integration architecture

`src/lib.rs`: format geometry, field metadata, options, reusable Corrector API, prepared fields and neighbor context. `src/pal.rs` and `src/ntsc.rs`: algorithm implementations. `src/dsp.rs`: shared numerical operations. `src/tbc.rs`: standalone application file adapter. GUI and CLI are application layers, not dependencies of the filtering API. A future tape-decode-rs adapter can supply decoded Y/C field buffers directly and manage the bounded temporal window without intermediate TBC files.

## Next release gates

1. Compare both Rust profiles against the previously accepted reference outputs using private local files; report exact-match fraction, maximum difference, RMS and protected-area differences.
2. Benchmark CPU and restore asynchronous I/O, native Windows copying, and robust cancellation under network I/O.
3. Add native CUDA backend: ahead-of-time compiled kernels, driver-only runtime where feasible, minimal FFT implementation/dependency, no CUDA JIT compiler bundled. Validate GPU versus CPU numerically and benchmark on physical hardware.
4. Test portable GUI/CLI on clean Windows and Linux systems, freeze dependencies with Cargo.lock, review licenses and package notices before release.

No video, RF, TBC test recordings or screenshots are stored in the repository. Tests generate synthetic signals at runtime. Source license not yet selected. Original Python reference: commit `1b2266093e2fcca632b5b8a91ec56d16489ad9bc`. No public release is created automatically.
