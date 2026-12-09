"""Developer-only PyInstaller build. Run natively on each target OS."""
import argparse
import importlib.metadata as md
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cuda', action='store_true', help='Include CUDA wheels (review redistribution terms before publication)')
    a = p.parse_args()
    name = 'vhs-crosshatch-fix'
    kind = 'cuda' if a.cuda else 'cpu'
    datas, binaries, packages = [], [], []
    if a.cuda:
        md.version('cupy-cuda12x')
        packages.append('cupy-cuda12x')
        # A contaminated build environment would silently undo the size reduction.
        # Keep the full alpha.1 bundle available through its original commit.
        unused = {'nvidia-cublas-cu12', 'nvidia-cusolver-cu12',
                  'nvidia-cusparse-cu12', 'nvidia-curand-cu12'}
        installed = {d.metadata.get('Name','').lower().replace('_','-')
                     for d in md.distributions()}
        if installed & unused:
            raise RuntimeError('Lean CUDA build requires a clean environment; '
                               'unexpected packages: ' + ', '.join(sorted(installed & unused)))
        # Preserve wheel layout without placing hundreds of header paths on
        # the Windows command line. The generated .spec receives the lists.
        for d in md.distributions():
            package = d.metadata.get('Name','')
            if package.lower().startswith(('nvidia-', 'cuda-')):
                packages.append(package)
                for entry in d.files or ():
                    parts = entry.parts
                    if not parts or parts[0]!='nvidia' or '..' in parts: continue
                    f = Path(d.locate_file(entry))
                    if not f.is_file(): continue
                    dest=str(Path(*parts[:-1]))
                    if f.suffix in ('.dll','.pyd') or '.so' in f.name:
                        binaries.append((str(f),dest))
                    elif f.suffix in ('.h','.hpp','.cuh','.py','.json','.txt','.inl','.inc') or 'include' in parts:
                        datas.append((str(f),dest))
    specdir=ROOT/'build'; specdir.mkdir(exist_ok=True)
    spec=specdir/f'{name}-{kind}.spec'
    # CuPy uses JIT source inspection and dynamically imported CUDA bindings.
    # A candidate bundle needs both Python source and package data.
    spec.write_text(f"""from PyInstaller.utils.hooks import collect_all, copy_metadata
import sys
sys.setrecursionlimit(10000)
datas = {datas!r}
binaries = {binaries!r}
hiddenimports = []
for package in {(['cupy','cupyx','cuda'] if a.cuda else [])!r}:
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h
for distribution in {packages!r}:
    datas += copy_metadata(distribution)
a = Analysis([{str(ROOT/'app.py')!r}], pathex=[{str(ROOT)!r}],
             binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             runtime_hooks={([str(ROOT/'build_support'/'cuda_runtime.py')] if a.cuda else [])!r},
             excludes={([] if a.cuda else ['cupy','cupyx','cuda'])!r},
             noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name={name!r},
          console=True, debug=False, strip=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name={name!r})
""",encoding='utf-8')
    cmd=[sys.executable,'-m','PyInstaller','--noconfirm','--clean',
         '--distpath',str(ROOT/'dist'/kind),'--workpath',str(ROOT/'build'/kind),str(spec)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    output=ROOT/'dist'/kind/name
    print(f'Portable bundle: {output}')
    # Preserve dependency inventory and license notices for review.
    (output/'BUILD-PACKAGES.txt').write_text('\n'.join(sorted(f'{d.metadata.get("Name")}=={d.version}' for d in md.distributions()))+'\n',encoding='utf-8')
    notices=output/'third-party-notices'; notices.mkdir(exist_ok=True)
    for d in md.distributions():
        package=d.metadata.get('Name','unknown')
        for entry in d.files or ():
            if not any(part.lower().startswith(('license','licence','copying','notice')) for part in entry.parts): continue
            src=Path(d.locate_file(entry))
            if not src.is_file(): continue
            dest=notices/package/Path(*[part for part in entry.parts if part not in ('..','.')])
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(src.read_bytes())
    # Report actual uncompressed payload, including any unexpected duplicates.
    entries = sorted(((f.stat().st_size, f.relative_to(output).as_posix())
                      for f in output.rglob('*') if f.is_file()),
                     reverse=True)
    total = sum(size for size, _ in entries)
    report = [f'Total bundle payload: {total:,} bytes',
              'Bytes\tRelative path']
    report += [f'{size}\t{path}' for size, path in entries]
    (output/'BUNDLE-SIZE.txt').write_text('\n'.join(report)+'\n', encoding='utf-8')
    print(f'Total bundle payload: {total / 1024**2:.1f} MiB')
    print('Largest bundled files:')
    for size, path in entries[:25]:
        print(f'{size / 1024**2:10.1f} MiB  {path}')
    print('Dependency inventory and available notices collected; review before redistribution.')
    return 0


if __name__=='__main__':
    sys.exit(main())
