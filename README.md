# VHS Crosshatch Fix

Native CPU-only Rust correction of periodic VHS luminance interference in PAL and NTSC tape-decode Y/C TBC files.

## Usage

Run the executable without arguments to open the desktop GUI, or specify an input luma TBC:

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc"
.\vhs-crosshatch-fix.exe "recording.tbc" --output "corrected.tbc"
```

On Linux:

```sh
./vhs-crosshatch-fix recording.tbc
```

The expected input triplet is `recording.tbc`, `recording_chroma.tbc`, and `recording.tbc.json`. The output triplet is named `recording_CrosshatchFix*` by default. Luma is corrected; chroma and metadata are copied unchanged. Existing files are never intentionally overwritten. Cancellation is cooperative.

## Fixed profiles

The input JSON identifies the video system automatically. There are no algorithm-selection, strength, benchmark, or experimental optimization switches in the application.

- PAL: alpha.40 unified V6, one final quantization, packed notch and analysis, shared spatial and temporal FFTs, combined temporal response and sparse analysis. Up to 12 concurrent fields; pair cache and input prefetch are always enabled.
- NTSC: existing optimized R4 single-pass engine, default strengths 1.0 / 0.0 / 1.0, unchanged automatic scheduling.
- Both profiles use bounded asynchronous luma output. CPU worker count is automatic.

The alpha.40 PAL sparse and dense paths matched over 865,401,180 samples (2,436 fields); their normal luma outputs had identical SHA-256 hashes. This is a numerical regression result, not a universal picture-quality guarantee. The simplified application still requires PAL and NTSC regression testing before release.

## Build

```sh
cargo test --release --no-default-features
cargo build --release
cargo run --release -- --help
```

For a CLI-only build, use `cargo build --release --no-default-features`. The GUI requires a compatible desktop and system graphics libraries. No GPU runtime or Python is required.

## Architecture and development

The reusable library and TBC adapter are independent of the CLI and GUI. Both application front ends use the same geometry-based library and fixed streaming engine. The old PAL and NTSC algorithms and application comparison modes have been removed from the library and application. The previous implementations and development history remain available in Git history. Low-level numerical reference tests are retained where useful.

No video, RF, or TBC recordings are included. Keep original input files and apply correction only where needed.
