"""Tk GUI for the same CLI engine. All filtering runs in a child process."""
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


class Application:
    def __init__(self, root, version):
        self.root = root
        self.proc = None
        self.cancel_dir = None
        self.events = queue.Queue()
        self.closing = False
        self.src = tk.StringVar()
        self.dst = tk.StringVar()
        self.profile = tk.StringVar(value='Select a luma TBC file')
        self.backend = tk.StringVar(value='auto')
        self.strength = tk.DoubleVar(value=1.0)
        self.residual = tk.DoubleVar(value=1.0)
        self.copy = tk.StringVar(value='auto')
        self.status = tk.StringVar(value='Ready')
        self.fields = tk.DoubleVar()
        self.chroma = tk.DoubleVar()
        root.title(f'VHS Crosshatch Fix {version}')
        root.geometry('820x680')
        root.minsize(650, 540)
        root.protocol('WM_DELETE_WINDOW', self.close)
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill='both', expand=True)
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(12, weight=1)
        ttk.Label(panel, text='VHS Crosshatch Fix', font=('TkDefaultFont', 18, 'bold')).grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(panel, text='PAL V5 / NTSC R3  •  TBC-domain luminance interference correction').grid(row=1, column=0, columnspan=3, sticky='w', pady=(0, 15))
        ttk.Label(panel, text='Input Y TBC').grid(row=2, column=0, sticky='w', padx=(0,8))
        self.input_entry = ttk.Entry(panel, textvariable=self.src)
        self.input_entry.grid(row=2, column=1, sticky='ew')
        self.open_button = ttk.Button(panel, text='Browse…', command=self.browse_input)
        self.open_button.grid(row=2, column=2, padx=(8,0))
        self.input_entry.bind('<FocusOut>', lambda _: self.update_input())
        self.input_entry.bind('<Return>', lambda _: self.update_input())
        ttk.Label(panel, textvariable=self.profile).grid(row=3, column=1, columnspan=2, sticky='w', pady=(4, 10))
        ttk.Label(panel, text='Output Y TBC').grid(row=4, column=0, sticky='w')
        self.output_entry = ttk.Entry(panel, textvariable=self.dst)
        self.output_entry.grid(row=4, column=1, sticky='ew')
        self.save_button = ttk.Button(panel, text='Browse…', command=self.browse_output)
        self.save_button.grid(row=4, column=2, padx=(8,0))
        options = ttk.LabelFrame(panel, text='Processing options', padding=10)
        options.grid(row=5, column=0, columnspan=3, sticky='ew', pady=12)
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text='Backend').grid(row=0, column=0, sticky='w', padx=(0,10))
        self.backend_box = ttk.Combobox(options, textvariable=self.backend, values=('auto','cuda','cpu'), state='readonly', width=12)
        self.backend_box.grid(row=0, column=1, sticky='w')
        ttk.Label(options, text='Chroma copy').grid(row=0, column=2, sticky='w', padx=(10,8))
        copies=('auto','windows','python') if os.name=='nt' else ('auto','python')
        self.copy_box=ttk.Combobox(options, textvariable=self.copy, values=copies, state='readonly', width=10)
        self.copy_box.grid(row=0, column=3, sticky='w')
        ttk.Label(options, text='NTSC strength (0–1)').grid(row=1,column=0,sticky='w',pady=(8,0))
        self.strength_box=ttk.Spinbox(options,from_=0,to=1,increment=.1,textvariable=self.strength,width=8)
        self.strength_box.grid(row=1,column=1,sticky='w',pady=(8,0))
        ttk.Label(options,text='NTSC residual (0–1)').grid(row=1,column=2,sticky='w',padx=(10,8),pady=(8,0))
        self.residual_box=ttk.Spinbox(options,from_=0,to=1,increment=.1,textvariable=self.residual,width=8)
        self.residual_box.grid(row=1,column=3,sticky='w',pady=(8,0))
        buttons=ttk.Frame(panel)
        buttons.grid(row=6,column=0,columnspan=3,sticky='ew',pady=(0,12))
        self.start_button=ttk.Button(buttons,text='Start correction',command=self.start)
        self.start_button.pack(side='left')
        self.cancel_button=ttk.Button(buttons,text='Cancel',command=self.cancel,state='disabled')
        self.cancel_button.pack(side='left',padx=8)
        ttk.Button(buttons,text='Save log…',command=self.save_log).pack(side='right')
        ttk.Label(panel,text='Luma correction').grid(row=7,column=0,sticky='w')
        ttk.Progressbar(panel,variable=self.fields,maximum=100).grid(row=7,column=1,columnspan=2,sticky='ew')
        ttk.Label(panel,text='Chroma copy').grid(row=8,column=0,sticky='w',pady=(6,0))
        ttk.Progressbar(panel,variable=self.chroma,maximum=100).grid(row=8,column=1,columnspan=2,sticky='ew',pady=(6,0))
        ttk.Label(panel,textvariable=self.status,wraplength=730).grid(row=9,column=0,columnspan=3,sticky='w',pady=8)
        ttk.Label(panel,text='Processing log').grid(row=11,column=0,columnspan=3,sticky='w')
        logpanel=ttk.Frame(panel)
        logpanel.grid(row=12,column=0,columnspan=3,sticky='nsew')
        self.log=tk.Text(logpanel,wrap='word',height=10,font=('TkFixedFont',10),state='disabled')
        scroll=ttk.Scrollbar(logpanel,command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        self.log.pack(side='left',fill='both',expand=True)
        self.editable=(self.input_entry,self.output_entry,self.open_button,self.save_button,self.strength_box,self.residual_box)
        self.root.after(100,self.poll)

    def browse_input(self):
        name=filedialog.askopenfilename(filetypes=[('TBC luma','*.tbc'),('All files','*')])
        if name:
            self.src.set(name); self.dst.set(''); self.update_input()

    def update_input(self):
        if not self.src.get().strip(): return
        p=Path(self.src.get().strip())
        if not self.dst.get().strip(): self.dst.set(str(p.with_name(p.stem+'_CrosshatchFix.tbc')))
        try:
            meta=json.loads(Path(str(p)+'.json').read_text(encoding='utf-8-sig'))['videoParameters']
            system=meta['system']; count=meta['numberOfSequentialFields']
            profile={'PAL':'PAL V5','NTSC':'NTSC R3'}.get(system,'Unsupported: '+str(system))
            self.profile.set(f'{profile}  |  {count:,} fields  |  {meta["fieldWidth"]} × {meta["fieldHeight"]}')
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.profile.set('Metadata unavailable: '+str(exc))

    def browse_output(self):
        old=Path(self.dst.get() or 'output.tbc')
        name=filedialog.asksaveasfilename(initialdir=str(old.parent),initialfile=old.name,defaultextension='.tbc',filetypes=[('TBC luma','*.tbc')])
        if name: self.dst.set(name)

    def append(self,line):
        self.log.configure(state='normal')
        self.log.insert('end',line+'\n')
        self.log.see('end'); self.log.configure(state='disabled')

    def save_log(self):
        name=filedialog.asksaveasfilename(defaultextension='.txt',filetypes=[('Text log','*.txt')])
        if name:
            try: Path(name).write_text(self.log.get('1.0','end-1c'),encoding='utf-8')
            except OSError as exc: messagebox.showerror('Save failed',str(exc))

    def set_running(self,running):
        for widget in self.editable: widget.configure(state='disabled' if running else 'normal')
        for widget in (self.backend_box,self.copy_box): widget.configure(state='disabled' if running else 'readonly')
        self.start_button.configure(state='disabled' if running else 'normal')
        self.cancel_button.configure(state='normal' if running else 'disabled')

    def start(self):
        if self.proc is not None: return
        self.update_input()
        try:
            if not self.src.get().strip() or not self.dst.get().strip(): raise ValueError('Select input and output files.')
            p=Path(self.src.get().strip()); out=Path(self.dst.get().strip())
            if p.suffix.lower()!='.tbc' or p.name.lower().endswith('_chroma.tbc'): raise ValueError('Select the luma TBC, not the chroma file.')
            for f in (p,p.with_name(p.stem+'_chroma.tbc'),Path(str(p)+'.json')):
                if not f.is_file(): raise ValueError(f'Missing input: {f}')
            if out.suffix.lower()!='.tbc': raise ValueError('Output must have a .tbc extension.')
            for f in (out,out.with_name(out.stem+'_chroma.tbc'),Path(str(out)+'.json')):
                if f.exists() or f.is_symlink(): raise ValueError(f'Will not overwrite: {f}')
            strength,residual=self.strength.get(),self.residual.get()
            if not (0<=strength<=1 and 0<=residual<=1): raise ValueError('NTSC strengths must be between 0 and 1.')
        except (ValueError,OSError,tk.TclError) as exc:
            messagebox.showerror('Invalid input',str(exc)); return
        self.cancel_dir=tempfile.TemporaryDirectory(prefix='crosshatch_cancel_')
        self.cancel_path=Path(self.cancel_dir.name)/'cancel'
        cmd=([sys.executable] if getattr(sys,'frozen',False) else [sys.executable,str(Path(__file__).with_name('app.py'))])
        cmd += [str(p.absolute()),'--output',str(out.absolute()),'--backend',self.backend.get(),'--chroma-copy',self.copy.get(),'--ntsc-strength',str(strength),'--ntsc-residual',str(residual),'--cancel-file',str(self.cancel_path)]
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
        try:
            self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,creationflags=flags,env=env)
        except OSError as exc:
            self.cancel_dir.cleanup(); self.cancel_dir=None
            messagebox.showerror('Launch failed',str(exc)); return
        self.fields.set(0); self.chroma.set(0); self.set_running(True)
        self.status.set('Starting processing…'); self.append('--- New correction job ---')
        def read_output(proc):
            try:
                for line in proc.stdout: self.events.put(('line',line.rstrip()))
            finally:
                proc.stdout.close(); self.events.put(('exit',proc.wait()))
        threading.Thread(target=read_output,args=(self.proc,),daemon=True).start()

    def cancel(self):
        if self.proc is None: return
        try:
            self.cancel_path.touch()
            self.cancel_button.configure(state='disabled')
            self.status.set('Cancellation requested. Waiting for the current I/O or CUDA operation to return.')
        except OSError as exc: messagebox.showerror('Cancel failed',str(exc))

    def poll(self):
        for _ in range(500):
            try: kind,data=self.events.get_nowait()
            except queue.Empty: break
            if kind=='line':
                self.append(data)
                if data.startswith(('Fields ','Copy chroma:')):
                    match=re.search(r'\(([\d.]+)%\)',data)
                    if match: (self.fields if data.startswith('Fields ') else self.chroma).set(float(match.group(1)))
                    if self.cancel_button.cget('state')!='disabled': self.status.set(data)
            else:
                self.proc=None
                if self.cancel_dir: self.cancel_dir.cleanup(); self.cancel_dir=None
                self.set_running(False)
                if data==0:
                    self.fields.set(100); self.chroma.set(100); self.status.set('Completed successfully.')
                elif data==130: self.status.set('Cancelled. No completed output was published.')
                else: self.status.set(f'Processing failed (exit code {data}). See log.')
                if self.closing: self.root.destroy(); return
        self.root.after(100,self.poll)

    def close(self):
        if self.proc is not None:
            if messagebox.askyesno('Cancel job?','Request cancellation and close after the worker stops?'):
                self.closing=True; self.cancel()
        else: self.root.destroy()


def launch(version):
    root=tk.Tk()
    Application(root,version)
    root.mainloop()
    return 0
