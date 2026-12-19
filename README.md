# VHS Crosshatch Fix

A native Rust application for correcting periodic VHS luminance interference in PAL and NTSC tape-decode Y/C TBC files. Processing runs entirely on the CPU.

## Usage

Start the executable without arguments to open the desktop GUI. Select the input luma TBC file and start correction.

On Windows:

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc"
```

On Linux:

```sh
./vhs-crosshatch-fix recording.tbc
```

The program automatically detects PAL or NTSC from the input JSON metadata. PAL defaults to detail-preserving correction. For severe interference, enable the optional PAL Extreme profile with `--pal-extreme` or the **PAL Extreme** checkbox in the GUI. This option is only available for PAL; NTSC correction is unchanged.

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc" --pal-extreme
```

```sh
./vhs-crosshatch-fix recording.tbc --pal-extreme
```

The input consists of three files:

- `recording.tbc`
- `recording_chroma.tbc`
- `recording.tbc.json`

The corresponding output files are:

- `recording_CrosshatchFix.tbc`
- `recording_CrosshatchFix_chroma.tbc`
- `recording_CrosshatchFix.tbc.json`

Only the luma samples are corrected. Chroma and JSON metadata are copied unchanged. Existing files are not overwritten. Processing can be cancelled.

The GUI runs the same executable as an isolated, console-free processing worker and communicates through pipes. Both interfaces access input and output files directly, including network paths, and report the same processing, input/output and filter timing diagnostics. The GUI retains the final luma throughput and supports saving the full diagnostic log.

To specify a different output filename, use `--output` or the GUI output file selector.

## Processing

- **PAL (default):** Detail-preserving, narrow two-dimensional notch at the fundamental interference frequency, with chroma-dependent weighting.
- **PAL Extreme:** Uses the same V5 processing stages as the `--crosshatch pal-extreme` profile in tape-decode-rs. Separate chroma gates, fixed and adaptive spatial correction, and motion-aware temporal filtering preserve detail around sharp edges. The adaptive stage uses double precision. No CUDA device is required.
- **NTSC:** Phase-selective crosshatch correction in a single pass.

Both formats use automatic CPU scheduling and bounded asynchronous input and output. No GPU runtime or Python installation is required.

## Build and test

```sh
cargo test --release --no-default-features
cargo build --release
```

The GUI requires a compatible desktop and system graphics libraries. For a CLI-only build, use `cargo build --release --no-default-features`.

Windows and Linux executable archives are built by GitHub Actions.

## Source layout

- `src/pal.rs`: PAL Detail and the adaptive stage of PAL Extreme.
- `src/pal32.rs` and `src/dsp32.rs`: PAL Extreme filtering and single-precision DSP.
- `src/ntsc.rs`: NTSC correction.
- `src/dsp.rs`: Shared numerical operations.
- `src/lib.rs`: Video geometry and correction interface.
- `src/tbc.rs`: TBC file handling and bounded field processing.
- `src/chroma_copy.rs`: Native companion-file copying.
- `src/main.rs`: Command-line interface.
- `src/gui.rs`: Desktop interface.

Keep original input files and apply correction only where needed. No video, RF, or TBC recordings are included in this repository.
