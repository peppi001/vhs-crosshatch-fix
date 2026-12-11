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

By default only luma samples are corrected; chroma and JSON metadata are copied unchanged. Optional chroma adjustment modifies the output chroma samples only when explicitly enabled. Existing files are not overwritten. Processing can be cancelled.

The GUI runs the same executable as an isolated, console-free processing worker and communicates through pipes. Both interfaces access input and output files directly, including network paths, and report the same processing, input/output and filter timing diagnostics. The GUI retains the final luma throughput and supports saving the full diagnostic log.

To specify a different output filename, use `--output` or the GUI output file selector.

## Experimental filter editor

Open **Filter Editor** after selecting a TBC input. Navigate individual fields, compare real original and corrected luma in split, side-by-side, or difference views, and independently enable and adjust six PAL harmonic notches (0.627, 1.254, 1.881, 2.508, 3.135 and 3.762 MHz). Only 1.254 MHz is enabled by default; additional bands use experimental starting parameters. The custom notches process the remaining luma in harmonic order and quantize once. They are not equivalent to the fixed, phase-tracked and temporal stages of PAL Extreme. Old single-notch JSON profiles are still accepted. Preview uses the same engine as the full job. PAL Extreme and NTSC have factory previews only. Save/load a custom PAL JSON profile or apply the settings to a full correction job. CLI: `vhs-crosshatch-fix recording.tbc --profile pal-profile.json`. The experimental editor includes a switchable burst-locked PAL/NTSC color preview using the original chroma TBC and metadata levels. Color decoding is preview-only, with grayscale fallback when burst lock is unavailable. The difference view is always luma-only. This lightweight single-field decoder is not intended to match a full-quality export decoder; video playback is not implemented.

## Optional luma noise reduction

Enable Luma noise reduction in the GUI or Filter Editor. The default is off. Motion-adaptive temporal filtering uses up to 3, 5, 7 or 9 same-parity crosshatch-corrected fields; scene changes and local motion suppress averaging. Optional small edge-aware spatial filtering and automatic noise estimation are available. The editor and full job share the same implementation. Chroma and JSON remain unchanged. Save/load a separate DNR JSON profile. CLI: `--noise-reduction` (defaults) or `--noise-profile noise-profile.json` (custom), optionally alongside `--profile` or `--pal-extreme`. This experimental DNR uses no motion compensation, and should be checked on moving detail before long runs.

## Optional chroma alignment and edge correction

Enable Chroma adjustment in the Filter Editor and use the color comparison view. Horizontal shift moves the chroma image relative to luma, with negative values moving color left. The adjustment interpolates samples with the same carrier phase to preserve hue. Optional bounded edge enhancement can reduce soft color transitions but is not a delayed-echo canceller. Both controls default to zero and the stage defaults to off. Original and corrected previews use their respective chroma signals. The same correction writes the output chroma TBC, preserving burst, blanking and protected rows. Save a separate JSON profile and use `--chroma-profile chroma-profile.json` for CLI processing.

The editor keeps the preview and navigation fixed above an independently scrollable, tabbed settings panel (Crosshatch, Noise reduction, Deringing, Chroma). Apply remains outside the settings scroll area.

## Optional luma deringing

The edge-local deringing stage runs after crosshatch and optional luma DNR. It matches a damped bipolar residual after strong isolated horizontal transitions, with configurable strength, ringing radius, edge threshold, detail protection and automatic local amplitude estimation. Optional pre-ringing correction fits a bounded bipolar template before isolated edges, with independent strength, delay and radius. Overlapping edge correction jointly estimates pre- and post-edge components within narrow gaps between opposite edges; ill-conditioned fits are skipped and edge cores are protected. The Two-sided text preset enables both options. Both default to off for backward compatibility. The optional Fine text / long rebound mode handles narrower foreground strokes and a later rebound, with independent positive/negative strengths, delay and decay length. The Text shadow preset starts at 13 PAL-equivalent samples and a 28-sample window. It conservatively skips competing strong edges. Existing JSON profiles retain the original behavior unless Fine text is enabled. It is experimental, defaults to off, and does not apply global low-pass filtering. The template is based on a measured PAL VHS ringing shape; the radius is scaled to NTSC sample rate. Save/load a separate JSON profile. CLI: `--deringing` or `--deringing-profile deringing-profile.json`. Verify results on representative details; unrelated ringing shapes may need different parameters.

## Processing

- **PAL (default):** Detail-preserving, narrow two-dimensional notch at the fundamental interference frequency, with chroma-dependent weighting.
- **PAL Extreme:** Stronger spatial and temporal correction with motion-aware weighting. Use only when needed; it can reduce fine picture detail.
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
