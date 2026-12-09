# VHS Crosshatch Fix

**0.1.0-alpha.2 — lean CUDA packaging candidate, not a released binary.**

Targeted correction of periodic VHS luminance interference in unfiltered time-base-corrected Y/C files from tape-decode. This is a specialist restoration tool, not a general-purpose VHS denoiser. Keep the original RF and TBC files.

## Features

- PAL V5 and NTSC R3 profiles, selected from the JSON metadata.
- 16-bit field-domain correction; chroma is copied unchanged to an independent file.
- CPU reference and NVIDIA CUDA acceleration; CUDA Fusion kernels and asynchronous I/O retained from the tested scripts.
- Windows native chroma copy via CopyFileExW (SMB offload is possible but not guaranteed).
- GUI and CLI use the same engine. The GUI launches a worker process, shows field/copy progress, saves logs and requests cooperative cancellation.
- Input files are not modified; existing output paths are rejected. Outputs are staged before publication. Keep the three output files together.

## Intended end-user use (once portable builds have passed validation)

Extract the portable folder; keep the executable and bundled libraries together. No Python installation is intended. Windows: double-click `vhs-crosshatch-fix.exe`. Linux: run `./vhs-crosshatch-fix` (may require executable permission). No arguments or `--gui` opens the GUI. Linux GUI requires a graphical desktop session and compatible system libraries. CUDA requires a supported NVIDIA GPU and compatible installed driver; no separate toolkit is intended for the bundled CUDA edition. CPU works without an NVIDIA GPU.

```sh
vhs-crosshatch-fix --help
vhs-crosshatch-fix recording.tbc --backend auto
vhs-crosshatch-fix recording.tbc --backend cuda --output corrected.tbc
vhs-crosshatch-fix recording.tbc --backend cpu
vhs-crosshatch-fix recording.tbc --verify-fields 50
vhs-crosshatch-fix recording.tbc --benchmark-fields 200 --warmup 12
```

On Windows use `vhs-crosshatch-fix.exe`, on Linux use `./vhs-crosshatch-fix` when invoking from the extracted directory.

Expected input: `recording.tbc`, `recording_chroma.tbc`, `recording.tbc.json`. Default output: `recording_CrosshatchFix.tbc`, `recording_CrosshatchFix_chroma.tbc`, `recording_CrosshatchFix.tbc.json`, beside the selected input path. Custom companions can be specified in CLI using `--chroma` and `--metadata`. `--backend auto` falls back to CPU if CUDA initialization fails, with an explicit log message; failures during processing stop the job. `--backend cuda` never silently falls back.

PAL: 1135 × 313 at 17.734375 MHz; NTSC: 910 × 262/263 at 14.318182 MHz, subject to metadata checks. RF input is not supported directly. NTSC R3 includes R2 plus adaptive phase-selective residual suppression. `--ntsc-residual 0` selects R2 behavior. `--ntsc-strength 0..1` controls NTSC strength; `--ntsc-coherent` defaults to 0 to protect line-coherent texture. PAL filtering remains V5 by default (`--mode v4` is available for diagnostics). Use only on affected recordings; clean material and motion require additional validation.

## Developer build

Build separately on Windows x64 and Linux x86-64; PyInstaller is not a cross-compiler. Use Python 3.13 and a clean virtual environment. For GUI development, Tk must be available. The dependency pins match the tested numerical versions.

```sh
python -m pip install -r requirements-build.txt
python app.py --help
python app.py --gui
python tests/smoke.py --command python app.py
python build.py
```

CUDA candidate build (developer-only until redistribution and hardware validation). Use a new virtual environment; the full CUDA Toolkit extra from alpha.1 must not be installed:

```sh
python -m pip install -r requirements-cuda.txt
python build.py --cuda
```

Alpha.2 packages only the CUDA runtime, NVRTC, cuFFT and nvJitLink wheels instead of the broad CuPy `[ctk]` extra. The default filters use custom kernels and FFTs, but actual GPU execution and optional library-based diagnostic paths need validation before release. If a CUDA feature needs an omitted library, do not silently substitute a different filter; report the missing dependency. Alpha.1's full bundle remains reproducible from commit `245bd7d2a4cf14f3a4798484591b0e80449dd91f`. Each build emits `BUNDLE-SIZE.txt` and logs its largest files. CPU and CUDA algorithm source is unchanged.

Build output: `dist/cpu/vhs-crosshatch-fix/` or `dist/cuda/vhs-crosshatch-fix/`. Portable one-directory bundles are deliberate: no installer and no repeated extraction of large CUDA libraries. Build on a sufficiently old Linux distribution for the intended glibc baseline. The workflow builds on native Windows and Ubuntu 22.04; alpha.1 passed the workflow and frozen CPU-path tests; alpha.2 and GPU execution require validation. CPU-path smoke tests do not validate CUDA kernels or NVRTC header discovery. For Windows double-click launches, the console may also be visible in this first build design.

## Release gate

See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md). The original PAL V5 and NTSC R3 mathematical kernels were retained. Regression testing uses private, existing input/reference files; no sample video, TBC files, or screenshots of third-party footage are included in this repository. A synthetic test is included. GPU driver/runtime compatibility, GUI cancellation under blocked SMB I/O, clean-machine binary startup, bundled CUDA JIT compilation and CPU/GPU agreement must be verified before release.

License: **not selected yet.** The owner must approve a source license and verify third-party redistribution rights before public distribution. No license grant is implied by this candidate. See the release checklist.

Local source verification results: [TEST_REPORT.md](TEST_REPORT.md). Run `xvfb-run -a python tests/gui_smoke.py` on a headless Linux development machine (Xvfb required only for this test). `tests/reference_check.py --help` describes the private fixture regression helper. The GitHub Actions workflow creates platform-specific candidate archives; CUDA artifact upload is opt-in via manual workflow dispatch after redistribution review, and no release is published automatically.
