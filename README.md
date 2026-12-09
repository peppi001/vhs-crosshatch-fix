# VHS Crosshatch Fix

A native Rust application for correcting periodic VHS luminance interference in PAL and NTSC tape-decode Y/C TBC files. Processing runs entirely on the CPU.

## Usage

Start the executable without arguments to open the desktop GUI. Select the input luma TBC file and start correction. On Windows 11 24H2 and later, the packaged GUI opens without allocating a console window. On older Windows versions, the GUI detaches from its console at startup; a brief console flash may occur. Command-line processing remains attached to the existing terminal.

On Windows:

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc"
```

On Linux:

```sh
./vhs-crosshatch-fix recording.tbc
```

The program automatically detects PAL or NTSC from the input JSON metadata and applies the corresponding correction. No algorithm configuration is required.

The input consists of three files:

- `recording.tbc`
- `recording_chroma.tbc`
- `recording.tbc.json`

The corresponding output files are:

- `recording_CrosshatchFix.tbc`
- `recording_CrosshatchFix_chroma.tbc`
- `recording_CrosshatchFix.tbc.json`

Only the luma samples are corrected. Chroma and JSON metadata are copied unchanged. Chroma uses the operating system's native copy API (Windows CopyFileExW or Linux copy_file_range), with a buffered fallback when necessary. Compatible network servers and file systems may perform the copy internally without transferring the file contents through the client. The log reports the copy method and elapsed time, including the final flush; use of a native API alone does not prove that the server performed the copy. Existing files are not overwritten. Processing can be cancelled.

The GUI runs the same executable as an isolated, console-free processing worker and communicates through pipes. Both interfaces access input and output files directly, including network paths, and report the same processing, input/output and filter timing diagnostics. The GUI retains the final luma throughput and supports saving the full diagnostic log.

To specify a different output filename, use `--output` or the GUI output file selector.

## Processing

- **PAL:** Spatial and temporal crosshatch correction with motion-aware weighting.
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

- `src/pal.rs`: PAL correction.
- `src/ntsc.rs`: NTSC correction.
- `src/dsp.rs`: Shared numerical operations.
- `src/lib.rs`: Video geometry and correction interface.
- `src/tbc.rs`: TBC file handling and bounded field processing.
- `src/chroma_copy.rs`: Native companion-file copying.
- `src/main.rs`: Command-line interface.
- `src/gui.rs`: Desktop interface.

Keep original input files and apply correction only where needed. No video, RF, or TBC recordings are included in this repository.
