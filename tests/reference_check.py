"""Compare a private accepted reference ZIP to a source or frozen CPU run.
No test footage is included in the repository.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--command',nargs='+',required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--chroma',type=Path)
    p.add_argument('--metadata',type=Path)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--reference-stem',required=True,help='Base member name inside accepted ZIP')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'corrected.tbc'
        cmd=args.command+[str(args.input),'--backend','cpu','--output',str(out)]
        if args.chroma: cmd+=['--chroma',str(args.chroma)]
        if args.metadata: cmd+=['--metadata',str(args.metadata)]
        subprocess.run(cmd,check=True)
        with zipfile.ZipFile(args.reference) as z:
            for ext in ('.tbc','_chroma.tbc','.tbc.json'):
                current=digest(out.with_name(out.stem+ext).read_bytes())
                expected=digest(z.read(args.reference_stem+ext))
                if current!=expected: raise AssertionError(f'{ext}: expected {expected}, got {current}')
                print(f'{ext}: SHA-256 match {current}')
    print('All three files match the accepted reference.')


if __name__=='__main__':
    main()
