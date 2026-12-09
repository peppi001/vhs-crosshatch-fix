"""Synthetic, redistribution-safe CLI smoke test for source or frozen binary."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--command',nargs='+',required=True)
    args=p.parse_args()
    cmd=args.command
    subprocess.run(cmd+['--version'],check=True)
    subprocess.run(cmd+['--help'],check=True,stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/'synthetic NTSC.tbc'
        c=base.with_name(base.stem+'_chroma.tbc')
        j=Path(str(base)+'.json')
        h,w,n=263,910,4
        y=np.full((n,h,w),30000,dtype='<u2')
        chroma=np.full_like(y,32767)
        y.tofile(base); chroma.tofile(c)
        meta={'videoParameters':{'system':'NTSC','fieldWidth':w,'fieldHeight':h,'sampleRate':14318181.81818182,'activeVideoStart':134,'activeVideoEnd':894,'numberOfSequentialFields':n},'fields':[{'isFirstField':i%2==0,'fieldPhaseID':i+1} for i in range(n)]}
        j.write_text(json.dumps(meta),encoding='utf-8')
        subprocess.run(cmd+[str(base),'--backend','cpu'],check=True)
        out=base.with_name(base.stem+'_CrosshatchFix.tbc')
        assert out.read_bytes()==base.read_bytes(), 'Constant synthetic Y must remain unchanged'
        assert out.with_name(out.stem+'_chroma.tbc').read_bytes()==c.read_bytes()
        assert Path(str(out)+'.json').read_bytes()==j.read_bytes()
        again=subprocess.run(cmd+[str(base),'--backend','cpu'],capture_output=True)
        assert again.returncode!=0, 'Existing output must not be overwritten'
        assert out.read_bytes()==base.read_bytes()
        # Pre-requested GUI cancellation must leave no output.
        cancel=Path(tmp)/'cancel'; cancel.touch()
        cancelled=Path(tmp)/'cancelled.tbc'
        result=subprocess.run(cmd+[str(base),'--backend','cpu','--output',str(cancelled),'--cancel-file',str(cancel)],capture_output=True)
        assert result.returncode==130 and not cancelled.exists(), 'Cancellation failed'
    print('Synthetic CLI smoke test passed.')


if __name__=='__main__':
    main()
