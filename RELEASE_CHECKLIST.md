# Release checklist

## Current scope

- Keep PAL V5 and NTSC R3 filter mathematics frozen until independently justified changes are proposed.
- English UI, CLI, documentation and source comments.
- Windows x64 and Linux x86-64 portable bundles; optional CPU-only download and CUDA-capable download.
- No copyrighted test footage in public source or release artifacts unless permission is obtained.

## Before publishing

- [ ] Repository owner selects license (MIT or BSD-3-Clause are candidates) and confirms distribution rights. Add LICENSE.
- [ ] Review exact CUDA wheel component licenses and NVIDIA redistributables. Retain required notices and terms. Do not redistribute components merely because they are installed by a dependency extra. Check all bundled licenses, including Python, NumPy, SciPy, CuPy, CUDA, Tcl/Tk, PyInstaller bootloader and transitive libraries.
- [ ] Run native build workflow on Windows and Linux; retain package inventory, exact build lock/versions and SHA-256 checksums.
- [ ] Test CPU and CUDA bundle on clean machines with no developer Python or CUDA Toolkit installed. Test GPU driver compatibility, NVRTC, headers, custom SOS, Gaussian and fusion kernels; confirm CPU-only startup with no GPU driver.
- [ ] Run PAL V5 and NTSC R3 private fixture regressions; compare Y, chroma and JSON with accepted reference hashes. Use CPU/GPU verify and check field boundaries, dropouts, full sample counts, moving footage and a clean control clip.
- [ ] Run GUI launch, path selection, GUI/CLI consistency, progress, cancellation, log export, Unicode/space paths, mapped drive/SMB and network interruption tests on both OSes.
- [ ] Verify CopyFileExW offload on a supporting SMB server and independent chroma output. Check disk-full and output collisions; document interrupted publication limitations.
- [ ] Benchmark long recordings with output writes and chroma copy separately; do not promise a fixed speed on untested GPUs.
- [ ] Verify glibc/desktop compatibility, document minimum OS/driver versions, sign Windows executable if desired; explain unsigned binary warning.
- [ ] Publish source and reviewed binary artifacts as a tagged prerelease, then stabilize after feedback. No automatic public release is enabled.

## Reference links

- PyInstaller platform notes: https://pyinstaller.org/en/stable/usage.html
- CuPy installation: https://docs.cupy.dev/en/stable/install.html
- NVIDIA CUDA EULA: https://docs.nvidia.com/cuda/eula/index.html
