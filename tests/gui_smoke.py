"""Exercise the GUI/CLI boundary using synthetic files and a graphical session.
On headless Linux: xvfb-run -a python tests/gui_smoke.py
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gui import Application


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/'synthetic GUI NTSC.tbc'
        c=base.with_name(base.stem+'_chroma.tbc')
        j=Path(str(base)+'.json')
        n,h,w=6,263,910
        y=np.full((n,h,w),30000,dtype='<u2')
        chroma=np.full_like(y,32767)
        y.tofile(base); chroma.tofile(c)
        j.write_text(json.dumps({'videoParameters':{'system':'NTSC','fieldWidth':w,'fieldHeight':h,'sampleRate':14318181.81818182,'activeVideoStart':134,'activeVideoEnd':894,'numberOfSequentialFields':n},'fields':[{'isFirstField':i%2==0,'fieldPhaseID':i%4+1} for i in range(n)]}),encoding='utf-8')
        root=tk.Tk(); root.withdraw(); app=Application(root,'test')
        app.src.set(str(base)); app.backend.set('cpu'); app.update_input()
        assert 'NTSC R3' in app.profile.get()
        app.start()
        deadline=time.monotonic()+60
        while app.proc is not None and time.monotonic()<deadline:
            root.update(); time.sleep(.025)
        assert app.proc is None, 'GUI worker timeout'
        assert app.status.get()=='Completed successfully.',app.status.get()
        assert app.fields.get()==100 and app.chroma.get()==100
        out=Path(app.dst.get())
        assert out.read_bytes()==base.read_bytes()
        assert out.with_name(out.stem+'_chroma.tbc').read_bytes()==c.read_bytes()
        assert Path(str(out)+'.json').read_bytes()==j.read_bytes()
        # A cancellation request immediately after launch must be respected.
        app.dst.set(str(Path(tmp)/'cancelled.tbc')); app.start(); app.cancel()
        deadline=time.monotonic()+60
        while app.proc is not None and time.monotonic()<deadline:
            root.update(); time.sleep(.025)
        assert app.proc is None, 'Cancellation timeout'
        assert app.status.get().startswith('Cancelled.'),app.status.get()
        assert not Path(app.dst.get()).exists()
        root.destroy()
    print('GUI worker/progress/cancellation smoke test passed.')


if __name__=='__main__':
    main()
