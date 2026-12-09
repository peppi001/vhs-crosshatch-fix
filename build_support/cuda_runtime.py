"""Frozen app runtime hook: make bundled NVIDIA wheel DLL directories visible."""
import os
import sys
from pathlib import Path

if getattr(sys, 'frozen', False):
    root = Path(sys._MEIPASS)
    # CuPy discovers wheel-provided headers and libraries under nvidia/.
    # Preserve the wheel layout; Windows also needs DLL search directories.
    if os.name == 'nt':
        handles = []
        for directory in sorted({p.parent for p in (root / 'nvidia').rglob('*.dll')}):
            handles.append(os.add_dll_directory(str(directory)))
        sys._vhs_cuda_dll_directories = handles
