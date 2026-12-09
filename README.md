# VHS Crosshatch Fix

**0.2.0-alpha.15 — CPU-only native Rust candidate, not a validated release.**

Phase-selective correction of periodic VHS luminance interference in PAL and NTSC tape-decode Y/C TBC files. A separate library API is intended for future integration into tape-decode-rs. CPU-only by design. No GPU compute runtime, Python environment or bundler is needed. The original implementation remains in Git history.

## Status

- PAL V5: FFT notch, horizontal harmonic subtraction, phase-tracked SOS filter and same-parity temporal stage ported to Rust.
- NTSC R4: experimental single-pass phase-selective correction is the default NTSC algorithm. The unchanged R3 two-pass engine remains available as a reference.
- CPU execution uses Rayon, RustFFT, and double-precision numerical primitives. Alpha.3 uses runtime-dispatched AVX Gaussian kernels on x86-64, a portable scalar fallback, and direct row-major vertical filtering; the original tap order and coefficients are retained. Synthetic tests compare against the alpha.2 scalar convolution. Real-footage performance and equivalence must still be measured. Intermediate rounding and FFT operation order differ from the original; bit-exact equivalence and performance have **not** been established.
- Shared library, TBC adapter, CLI and egui desktop GUI.
- CPU-only execution is the permanent design. `--threads N` selects the worker count (0 = automatic); `--benchmark-fields N --warmup N` measures the real streaming engine without output files. NTSC input prefetch is implemented; asynchronous output, PAL prefetch and Windows native chroma copy/offload remain to be ported; chroma currently uses a bounded buffered copy.
- CI builds Windows x64 and Linux x86-64 native candidates and runs synthetic tests. Real footage regression, CPU throughput and GUI runtime are separate release gates.

Alpha.4 adds bounded NTSC field-level scheduling on the same Rayon pool, with ordered output, a separate benchmark warm-up boundary and no nested splitting inside field workers. `--parallel-fields 0` selects up to eight concurrent fields automatically, `1` retains the previous scheduling, and explicit values are limited to the worker count and 16. PAL scheduling remains unchanged. Disabled coherent-mode filtering and unused single-mode energy calculations are skipped, and edge square roots are reused without changing the filter formulas. A synthetic test compares field-worker output with intra-field output exactly. CPU scaling and real-footage equivalence still need verification.

Alpha.5 extends SIMD convolution to all horizontal samples by padding each row with the original boundary convention. Row-major modulation, projection, edge calculation and NTSC correction avoid repeated per-sample division/remainder and reuse buffers for in-place operations. The exact filter arithmetic and f64 precision are retained. The test-only alpha.4 NTSC implementation remains a regression oracle; no recording is included. Real performance and reference footage validation are still required.

Alpha.6 uses contiguous NTSC luma/chroma batch reads and bounded input prefetch on a dedicated I/O thread for concurrent fields. The CPU engine and ordered output are unchanged. `--sync-io` disables prefetch while keeping contiguous batch reads for comparison. Benchmarks report read/unpack duration, consumer input wait and filter batch wall time (overlapping, not additive); measured inputs are never prefetched during warm-up. PAL and single-field scheduling retain the original input path. Synthetic tests cover batch order, samples, warm-up accounting and consumer error handling.

Alpha.7 adds an opt-in NTSC-only experimental FFT implementation of the same finite Gaussian FIR for long horizontal kernels (sigma >= 8). It uses the original coefficients and boundary extension, cached FFT plans and spectra, and reusable row scratch buffers. Short and vertical kernels still use direct FIR. Floating-point summation order differs; do not assume bit-exact output. The default engine remains unchanged. Use `--fft-gaussian` to benchmark and `--verify-fft-fields 50` to compare both outputs on private local input, reporting exact matches, maximum and RMS error in 16-bit sample units and protected-sample modifications. No video files are written by comparison or benchmark. Synthetic FFT tests cover boundary conditions, real/complex FIR tolerance and NTSC output differences.

Alpha.8 adds opt-in NTSC bounded complex magnitude via sqrt(re*re+im*im), still f64. The standard hypot-based path remains the default. Use `--fast-norm` with either FIR or FFT, and `--verify-fast-fields 50` (optionally with `--fft-gaussian`) to compare against direct FIR with standard magnitude. Concurrent NTSC benchmarks now report summed field elapsed times for chroma, R2 and R3 residual, excluding warm-up; these sums are not parallel wall-clock time or measured CPU time. Synthetic tests compare both fast magnitude and combined FFT/magnitude against the prior reference. The user's alpha.7 NTSC sample comparison reported zero differences across 50 fields; this is not proof of equivalence for all recordings.

Alpha.9 adds opt-in symmetric Gaussian FIR (`--symmetric-fir`), combining exactly equal coefficient pairs and using AVX/FMA where supported. The original weights and boundaries remain unchanged; the floating-point summation order differs. With `--fft-gaussian`, long horizontal kernels still use FFT and the remaining FIR kernels use the symmetric implementation. Unsupported CPUs fall back to direct FIR. The existing `--verify-fast-fields N` comparison uses original direct FIR and standard magnitude as the reference and applies the selected symmetric/FFT options plus fast magnitude to the candidate. Default processing remains unchanged. The alpha.8 combined experiment matched 47,866,000 samples exactly in the user's 200-field test; this does not establish equivalence for all input.

Alpha.10 introduces the single-pass NTSC R4 candidate. It analyzes the original luma once, shares the high-pass and edge/chroma estimates, computes one complex envelope per harmonic and one projection per phase mode, and blends strong and weak attenuation as p + (1-p)*r. It performs one final protected-area subtraction and rounding. Candidate Gaussian sigmas 14 and 12.5 are compromises between R2 and R3; no intermediate corrected field is analyzed. This is a new algorithm, not a bit-exact optimization of R3. Use `--ntsc-r3` for the preserved reference, `--verify-r4-fields N` to quantify differences, and distinct output names for visual comparison. The NTSC residual control now sets weak-mode sensitivity in R4. PAL V5 is unchanged. Synthetic regression checks include quarter-cycle interference in both directions, protected areas, flat fields and colorless edges. Picture quality and real throughput must be evaluated before release.

Alpha.11 corrects an R4 quality regression: use the R3 residual horizontal Gaussian sigmas (12 and 11), remove line-coherent content from the complex envelope for the alternating-mode projections, and compute a separate weak-mode magnitude denominator. The strong gate keeps its original magnitude reference and the optional coherent projection still uses the original envelope. One luma high-pass, one edge estimate, one harmonic envelope per harmonic and one final subtraction are retained. The change is not a second R2/R3 pass. A synthetic regression tests weak crosshatch on line-coherent texture and clean-texture preservation. Local numerical experiments on private reference footage supported the change, but Rust real-footage output and speed require validation. No footage is stored in this repository.

Alpha.12 preserves the accepted alpha.11 R4 math and adds opt-in `--fused-rows`. Horizontal modulation, boundary padding, FIR/FFT and scaling run in a single row-local buffer. Vertical phase projection uses a bounded modulated-row ring rather than a full-field rotated buffer. High-pass and alternating-envelope subtraction reuse the low-pass buffer. No coefficients, thresholds, boundaries or rounding policy are changed. `--verify-fused-fields N` compares fused and unfused R4 with identical numerical options and fails on any changed output sample or protected-sample modification. Synthetic tests compare both paths exactly. The user's alpha.11 direct FIR versus FFT/fast norm test matched all 107,219,840 samples on a 448-field clip. The best observed throughput was 49.510 fields/s with 20 workers and 6 concurrent fields; this hardware-specific result does not change automatic scheduling defaults. Alpha.12 throughput and real input equivalence remain unmeasured.

Alpha.13 makes the verified optimized R4 engine (FFT for long horizontal kernels, fast norm, fused rows) the default in the CLI and GUI for NTSC only. The original R4 numerical path remains available with `--reference-dsp`; explicit individual optimization flags select the requested subset as in earlier versions. R3 and PAL retain their original numerical paths, and the library's Options::default remains the reference path; applications can opt in via auto_r4. Automatic NTSC scheduling is now capped at five concurrent fields (explicit overrides remain available). This is a conservative default derived from one desktop CPU, not an autotuner. On the user's 448-field clip alpha.12 achieved 62.174 fields/s in the benchmark, 56.27 fields/s through luma output, and exact equality for all 107,219,840 samples in the fused/unfused comparison. Chroma copying and final publication are additional costs. Other hardware and recordings remain to be tested. No filter math changes in alpha.13.

Alpha.14 begins PAL performance optimization. PAL notch masks and FFT plans are cached per thread; FFT and SOS work buffers are reused within row processing. The numerical coefficients, arithmetic order and V5 temporal neighbor rules remain unchanged. Explicit `--parallel-fields 2..8` enables bounded PAL field batches with parallel independent preparation and parallel final correction after the required same-parity neighbors are ready. The window retains four past/future fields, preserves chronological output, skips duplicate neighbors and keeps warm-up boundaries. PAL defaults to one concurrent field pending real measurements; NTSC defaults are unchanged. A synthetic nine-field test compares serial and batched PAL V5 output exactly, including duplicates and dropout metadata. PAL prefetch and further temporal optimization are not included yet. The initial real PAL benchmark was 7.593 fields/s; alpha.14 real throughput and reference equivalence remain to be measured.

Alpha.15 adds PAL stage profiling (V2 notch, V3 harmonic, V4 phase/IIR, V5 preparation and V5 temporal finish), measured as summed elapsed per output field, including preparation that may have occurred during look-ahead before the timer. These are not wall-clock durations or CPU time. PAL can now opt into `--fft-gaussian` (long horizontal Gaussian FIR via FFT) and `--fused-rows` (row-local harmonic envelope calculation). PAL default math and scheduling are unchanged. `--verify-pal-fields N --fft-gaussian --fused-rows` compares the actual temporal pipeline against direct FIR, including neighbor look-ahead, using temporary reference storage that is automatically removed; it fails for any differing output sample. Use either flag individually to isolate differences. Synthetic checks require exact fused output and at most one LSB difference for FFT plus fused; real recordings must still be verified. Alpha.14 reached 10.883 fields/s with eight concurrent fields on the test desktop. No test media is uploaded.

Alpha.16 introduces optional `--pal-pair-cache` for PAL V5 with at least two concurrent fields. The symmetric motion/chroma similarity of each unordered field pair is computed once, retained only until both endpoints are past the output window, and reused in both directions. Neighbor validity and distance are applied in their original order, and chronological accumulation remains unchanged. The final correction uses row-local directional weights instead of allocating full-field weight arrays. PAL temporal-finish profiling includes newly computed pair work in measured batches; reuse of warm-up pair estimates is not counted again. The synthetic serial/batched regression includes the cache path with duplicate and dropout metadata. Alpha.15 achieved 13.062 fields/s with FFT and fused rows, matching all 71,051,000 tested output samples. The new path remains opt-in pending real measurements and `--verify-pal-fields` comparison. NTSC and PAL defaults remain unchanged.

Alpha.17 adds optional `--pal-fused-v4`: row-local V4 harmonic reference, demodulation, Gaussian convolution, prediction, forward/backward SOS and correction. The same f64 coefficients, FFT/FIR selection, edge padding, and arithmetic order are preserved. Entire zero-gate rows skip harmonic work; nonzero rows retain full horizontal context. The new synthetic test compares intermediate correction samples exactly for all three harmonics and both Gaussian modes, including zero-gate rows. The PAL comparison disables this flag in its reference. Alpha.16 reached 14.368 fields/s with all previous PAL optimizations and matched all 71,051,000 tested output samples. Alpha.17 remains opt-in until real output and speed are checked. No NTSC algorithm changes.

Alpha.18 introduces optional `--pal-fused-pairs` (requires `--pal-pair-cache`). The temporal motion/chroma differences and the vertical Gaussian use a nine-row ring; the horizontal Gaussian uses only the active video interval plus its complete 20-sample halo. Both filters preserve the original coefficients and tap order. Rows where both correction gates are zero can be omitted; final correction skips zero current gates. This removes the full-field difference and blur intermediates while retaining the symmetric similarity cache and chronological accumulation. Synthetic tests compare the computed similarities exactly, including reflected row boundaries and skipped rows, and compare complete temporal output against serial reference. Alpha.17 achieved 17.588 fields/s and matched all 71,051,000 tested samples. Alpha.18 speed and real equivalence remain unmeasured; PAL and NTSC defaults are unchanged.

## Build and run

Developers: install Rust using rustup. For Linux desktop builds, use the system development libraries listed in the workflow.

```sh
cargo test --release --no-default-features
cargo build --release
cargo run --release -- --help
cargo run --release -- recording.tbc --threads 0
cargo run --release -- --gui
```

For a CLI-only build, use `cargo build --release --no-default-features`.

For users, extract the candidate binary archive from GitHub Actions. No Rust toolchain installation is intended. Linux GUI requires a compatible desktop and system graphics libraries. Without arguments the GUI opens. The CLI works with the same core library. Example on Windows:

```powershell
.\vhs-crosshatch-fix.exe "recording.tbc"
.\vhs-crosshatch-fix.exe "recording.tbc" --threads 0 --output corrected.tbc
```

Linux:

```sh
./vhs-crosshatch-fix recording.tbc
./vhs-crosshatch-fix recording.tbc --benchmark-fields 200 --warmup 12 --threads 0
```

Expected input triplet: `recording.tbc`, `recording_chroma.tbc`, `recording.tbc.json`. PAL/NTSC selection uses metadata. The output triplet is named `recording_CrosshatchFix*` by default. Luma is corrected; chroma and metadata are copied unchanged. Existing files are never intentionally overwritten; output is staged on the target filesystem. Cancellation is cooperative at field/copy boundaries.

Options: `--mode v4` disables the PAL temporal stage; `--ntsc-strength`, `--ntsc-residual`, and `--ntsc-coherent` retain the corresponding controls (coherent defaults to zero). Use only on affected recordings; keep original RF/TBC files.

## Integration architecture

`src/lib.rs`: format geometry, field metadata, options, reusable Corrector API, prepared fields and neighbor context. `src/pal.rs` and `src/ntsc.rs`: algorithm implementations. `src/dsp.rs`: shared numerical operations. `src/tbc.rs`: standalone application file adapter. GUI and CLI are application layers, not dependencies of the filtering API. A future tape-decode-rs adapter can supply decoded Y/C field buffers directly and manage the bounded temporal window without intermediate TBC files.

## Next release gates

1. Compare both Rust profiles against the previously accepted reference outputs using private local files; report exact-match fraction, maximum difference, RMS and protected-area differences.
2. Benchmark CPU and restore asynchronous I/O, native Windows copying, and robust cancellation under network I/O.
3. Profile and optimize CPU hot paths: contiguous Gaussian kernels, reusable buffers, cached FFT plans, SIMD where numerically safe and bounded field-level scheduling. Aim for 50 PAL / 59.94 NTSC fields/s on modern desktop CPUs; these are targets, not measured throughput. Preserve correction quality and control memory use.
4. Test portable GUI/CLI on clean Windows and Linux systems, freeze dependencies with Cargo.lock, review licenses and package notices before release.

No video, RF, TBC test recordings or screenshots are stored in the repository. Tests generate synthetic signals at runtime. Source license not yet selected. Original Python reference: commit `1b2266093e2fcca632b5b8a91ec56d16489ad9bc`. No public release is created automatically.
