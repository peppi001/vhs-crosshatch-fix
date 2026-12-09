# Local source validation — 0.1.0-alpha.1

Environment: Linux x86-64, Python 3.13, NumPy 2.3.5, SciPy 1.17.0; CPU execution. GUI tested in an Xvfb virtual graphical session. No CUDA device, CuPy, Windows host or working PyInstaller package index was available in this environment. No executable bundle was built here.

## Passed

- Source syntax and CLI `--help` / `--version`.
- Synthetic NTSC CLI processing (constant Y remains bit-identical), independent chroma and identical JSON, output collision refusal, and pre-requested cancellation.
- GUI source launch, metadata profile recognition, worker process execution, progress completion, output equality and cooperative cancellation before work begins.
- PAL V5: 23 fields, 8,170,865 Y samples. All three SHA-256 digests match the accepted V5 archive.
- NTSC R3: 58 fields, 13,881,140 Y samples. All three SHA-256 digests match the accepted R3 archive.
- Source diff: mathematical filtering functions and CUDA kernel source unchanged from the supplied R3 script; changes limited to launch arguments, automatic profile selection, backend selection, default paths, progress/cancellation and packaging/UI.

| Profile | Output | SHA-256 |
|---|---|---|
| PAL V5 | Y | `6d0e14cdb901664e931490d03227cd7150497ec0d228cb2f65697e0f11656382` |
| PAL V5 | Chroma | `a6765ccde8dc8c939c628c231816fc837db34688c85b970c2cc122ca40c11582` |
| PAL V5 | JSON | `ea30a1c948b5a4df20be93f4f1e0ccfd3c927cd93767f1c6c43022a3c8674c6a` |
| NTSC R3 | Y | `ac5bbd7981fe71c0d96ff2fd81dc76275d7ec310a17718744bc24910b8d8a9d1` |
| NTSC R3 | Chroma | `eb5842e0c1918064f117f475a3bee864790421a42364c4e528d65749fbaa38ef` |
| NTSC R3 | JSON | `a46053ea720654e6e196eaba97abf308b85ce8f816b3d1bc20542b9061473276` |

## Not validated

Frozen executable build or launch, native Windows GUI, CUDA runtime bundling and JIT, Linux glibc portability, frozen CPU/GPU equivalence, long-running GUI memory use, native Windows SMB copy, cancellation while a network operation is blocked, and public redistribution licensing. The proposed CI is unexecuted. Review the release checklist before publication. Test inputs and accepted archives were used locally only and are not shipped.
