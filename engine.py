#!/usr/bin/env python3
"""VHS Crosshatch Fix: PAL V5 and NTSC R3.
Input: unfiltered tape-decode Y/C TBC. CPU reference retained.
"""
import argparse
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import os
import numpy as np
from scipy import ndimage as cpu_ndi, signal as cpu_signal, fft as cpu_fft
ndi, signal, fft = cpu_ndi, cpu_signal, cpu_fft
xp = np
backend = "cpu"
sos_cpu = False
sos_engine = "custom"
_sos_kernel = None
_sos_params = {}
gauss_engine = "custom"
_gauss_kernel = None
_gauss_weights = {}
fusion_engine = "custom"
_fused_kernels = {}

SYSTEM = "PAL"
FIELD_RATE = 50.0
F2 = 1.254
PHASE_LAG = 2
GATE_TOP, GATE_BOTTOM = 23, 310
PRESERVE_TOP, PRESERVE_BOTTOM = 22, 310
FS = 17.734375
H, W = 313, 1135
X0, X1 = 185, 1107
SIZE = H*W*2
x = np.arange(W)
t = x/FS
carrier = np.exp(-2j*np.pi*x/4).astype(np.complex64)
fade_x = np.clip((x-X0)/12,0,1)*np.clip((X1-x)/12,0,1)
rs,cs = slice(24,310),slice(X0,X1)
pad = ((24,24),(96,96))
nr,nc = 334,1114
fy = abs(fft.fftfreq(nr))[:,None]
fx = abs(fft.rfftfreq(nc)*FS)[None,:]
m1 = np.exp(-.5*((fx-1.26)/.23)**2-.5*((fy-.25)/.075)**2)
m2 = np.exp(-.5*((fx-2.51)/.24)**2-.5*((fy-.5)/.18)**2)
mask = (1-(1-.97*m1)*(1-.97*m2)).astype(np.float32)
wy = np.minimum(np.arange(286),np.arange(286)[::-1])
wx = np.minimum(np.arange(922),np.arange(922)[::-1])
fade2 = np.clip(wy/6,0,1)[:,None]*np.clip(wx/12,0,1)[None,:]
taper3 = np.zeros((H,W),np.float32)
taper3[22:285,X0:X1] = 1
taper3 = ndi.gaussian_filter(taper3,(1.2,3),mode='nearest')
taper3[:22]=0; taper3[285:]=0; taper3[:,:X0]=0; taper3[:,X1:]=0
bands3 = [(np.exp(-2j*np.pi*f/FS*x).astype(np.complex64),s,k,th) for f,s,k,th in [(1.26,13,.87,300),(2.51,9,.97,220),(.627,19,.35,300)]]
bands4 = [(h,s,k,signal.butter(3,[(h*1.254-.35)/(FS/2),(h*1.254+.35)/(FS/2)],btype='bandpass',output='sos')) for h,s,k in [(1,10,.45),(2,9,.95),(3,7,.90)]]
bands5 = [(1.881,9,.83),(3.135,8,.95)]


# Compute phase vectors on CPU as in the original; no low precision substitution.
_host_env4 = {f: np.exp(-2j*np.pi*f*t) for f in (FS/4,1.254)}
_host_ref4 = {h: np.exp(2j*np.pi*h*1.254*t) for h,_,_,_ in bands4}
_host_env5 = {f: np.exp(-2j*np.pi*f*t).astype(np.complex64) for f in (FS/4,1.254,1.881,3.135)}
_host_ref5 = {f: np.exp(2j*np.pi*f*t).astype(np.complex64) for f,_,_ in bands5}
_host = (carrier,fade_x,mask,fade2,taper3,bands3,bands4)
env4_carrier,ref4_carrier,env5_carrier,ref5_carrier = _host_env4,_host_ref4,_host_env5,_host_ref5


def configure_ntsc(p):
    """Experimental VHS NTSC profile; leave the validated PAL constants intact."""
    global SYSTEM, FIELD_RATE, F2, PHASE_LAG, GATE_TOP, GATE_BOTTOM
    global PRESERVE_TOP, PRESERVE_BOTTOM, FS, H, W, X0, X1, SIZE
    global x,t,carrier,fade_x,rs,cs,nr,nc,fy,fx,m1,m2,mask,wy,wx,fade2,taper3,bands3,bands4,bands5
    global _host_env4,_host_ref4,_host_env5,_host_ref5,_host
    W,H=p['fieldWidth'],p['fieldHeight']
    X0,X1=p['activeVideoStart'],p['activeVideoEnd']
    FS=float(p['sampleRate'])/1e6
    if W!=910 or H not in (262,263) or abs(FS*1e6-14318181.818)>5:
        raise ValueError(f'Unsupported NTSC TBC geometry/rate: {W}x{H}, {FS*1e6} Hz')
    if not all(isinstance(v,int) for v in (W,H,X0,X1)) or not (100<=X0<=200 and 800<=X1<=W and X1-X0>=650):
        raise ValueError(f'Unexpected NTSC active video boundaries: {X0}:{X1}')
    # Conservative vertical protection: preserve VBI/captions and last four lines.
    GATE_TOP=PRESERVE_TOP=24
    GATE_BOTTOM=PRESERVE_BOTTOM=H-4
    SYSTEM='NTSC'; FIELD_RATE=60000/1001
    # VHS NTSC color-under is 40 times horizontal line frequency.
    f0=40*(FS/W); F2=2*f0; PHASE_LAG=1
    SIZE=H*W*2
    x=np.arange(W); t=x/FS
    carrier=np.exp(-2j*np.pi*x/4).astype(np.complex64)
    fade_x=np.clip((x-X0)/12,0,1)*np.clip((X1-x)/12,0,1)
    rs,cs=slice(GATE_TOP,GATE_BOTTOM),slice(X0,X1)
    rh,rw=GATE_BOTTOM-GATE_TOP,X1-X0
    nr,nc=rh+48,rw+192
    fy=abs(cpu_fft.fftfreq(nr))[:,None]; fx=abs(cpu_fft.rfftfreq(nc)*FS)[None,:]
    # NTSC VHS shifts chroma by +/-90 degrees per line. Its second
    # harmonic alternates; fourth harmonic is line-coherent. Hypothesis
    # for leakage of the recorded color-under; must be checked on real RF/TBC.
    m1=np.exp(-.5*((fx-F2)/.23)**2-.5*((fy-.5)/.075)**2)
    m2=np.exp(-.5*((fx-4*f0)/.24)**2-.5*(fy/.075)**2)
    mask=(1-(1-.97*m1)*(1-.97*m2)).astype(np.float32)
    wy=np.minimum(np.arange(rh),np.arange(rh)[::-1]); wx=np.minimum(np.arange(rw),np.arange(rw)[::-1])
    fade2=np.clip(wy/6,0,1)[:,None]*np.clip(wx/12,0,1)[None,:]
    taper3=np.zeros((H,W),np.float32); taper3[rs,cs]=1
    taper3=cpu_ndi.gaussian_filter(taper3,(1.2,3),mode='nearest')
    taper3[:GATE_TOP]=0; taper3[GATE_BOTTOM:]=0; taper3[:,:X0]=0; taper3[:,X1:]=0
    bands3=[(np.exp(-2j*np.pi*f/FS*x).astype(np.complex64),s,k,th) for f,s,k,th in [(F2,13,.87,300),(4*f0,9,.97,220),(f0,19,.35,300)]]
    bands4=[(h,s,k,cpu_signal.butter(3,[(h*F2-.35)/(FS/2),(h*F2+.35)/(FS/2)],btype='bandpass',output='sos')) for h,s,k in [(1,10,.45),(2,9,.95),(3,7,.90)]]
    bands5=[(3*f0,9,.83),(5*f0,8,.95)]
    _host_env4={f:np.exp(-2j*np.pi*f*t) for f in (FS/4,F2)}
    _host_ref4={h:np.exp(2j*np.pi*h*F2*t) for h,_,_,_ in bands4}
    _host_env5={f:np.exp(-2j*np.pi*f*t).astype(np.complex64) for f in (FS/4,F2,*[b[0] for b in bands5])}
    _host_ref5={f:np.exp(2j*np.pi*f*t).astype(np.complex64) for f,_,_ in bands5}
    _host=(carrier,fade_x,mask,fade2,taper3,bands3,bands4)
    print(f'NTSC measured profile R3: {W}x{H}, active x={X0}:{X1}, rows={GATE_TOP}:{GATE_BOTTOM}, TBC {FS:.6f} MHz, color-under {f0*1000:.3f} kHz',file=sys.stderr,flush=True)


# NTSC profile measured on actual 75% VHS bars. Independent of PAL pipeline.
# Frequencies in MHz; vertical modes in cycles per field line.
NTSC_PROFILE = (
    (1, 17.0, ((0.0, .85, 180.), (.25, .85, 65.), (-.25, .85, 65.))),
    (2, 15.0, ((.5, .99, 80.), (0., .75, 160.))),
)
ntsc_strength=1.0
ntsc_coherent=0.0
ntsc_residual=1.0
_ntsc_refs={}

def ntsc_correct_r2(y,c,meta):
    # Horizontal narrowband complex demodulation, followed by a local
    # vertical phase-mode projection. No line averaging of the Y picture.
    a=y.astype(xp.float32)
    chroma=c.astype(xp.float32)-32767.
    ch=2*xp.abs(ndi.gaussian_filter1d(chroma*carrier,6,axis=-1))
    ch=ndi.gaussian_filter(ch,(1.2,5))
    def smoothstep(a):
        a=xp.clip(a,0,1); return a*a*(3-2*a)
    cg=smoothstep((ch-2500)/6500)
    # Suppress near genuine large horizontal/vertical luminance edges.
    lo=ndi.gaussian_filter(a,(.8,7.))
    dx=xp.abs(lo-xp.roll(lo,1,axis=1)); dy=xp.abs(lo-xp.roll(lo,1,axis=0))
    edge=ndi.maximum_filter(ndi.gaussian_filter(dx+dy,(1.,2.)),size=(3,9))
    eg=1/(1+(edge/420.)**2)
    coherent_edge=1/(1+(ndi.maximum_filter(edge,size=(1,41))/250.)**2)
    hp=a-ndi.gaussian_filter1d(a,14,axis=-1)
    corr=xp.zeros_like(a)
    for h,s,modes in NTSC_PROFILE:
        carr=_ntsc_refs[h]
        q=2*ndi.gaussian_filter1d(hp*carr,s,axis=-1)
        # A local magnitude reference discourages uncorrelated noise/texture.
        mag=ndi.gaussian_filter1d(xp.abs(q),2.2,axis=0)
        for mode,gain,threshold in modes:
            if mode==0. and ntsc_coherent==0.: continue
            rot=_ntsc_refs[('row',mode)]
            env=ndi.gaussian_filter1d(q*rot,2.2,axis=0)*xp.conj(rot)
            amp=xp.abs(env)
            coherence=amp/(mag+1e-6)
            gate=smoothstep((coherence-.50)/.35)*smoothstep((amp-threshold)/threshold)
            # Line-coherent leakage is less distinguishable from real texture.
            if mode==0.: gate*=coherent_edge*ntsc_coherent
            else: gate*=xp.sqrt(eg)
            corr+=gain*gate*(env*xp.conj(carr)).real
    gate=field_gate(cg,meta)
    # Taper the boundary; leave VBI, head switch and dropout rows unchanged.
    vertical=xp.minimum(xp.arange(H)-GATE_TOP,GATE_BOTTOM-1-xp.arange(H))
    gate*=xp.clip(vertical/5,0,1)[:,None]
    result=y.copy()
    r=u16(a-ntsc_strength*gate*corr)
    result[GATE_TOP:GATE_BOTTOM,X0:X1]=r[GATE_TOP:GATE_BOTTOM,X0:X1]
    return result


def ntsc_correct(y,c,meta):
    """R3: retain R2, then remove residual phase-selective leakage.

    The two possible quarter-cycle line modes are learned from each field;
    their polarity is not assumed from the decoder's field phase ID.
    Line-coherent texture is excluded from the residual coherence denominator.
    """
    base=ntsc_correct_r2(y,c,meta)
    if ntsc_strength==0 or ntsc_residual==0: return base
    a=base.astype(xp.float32)
    def smoothstep(v):
        v=xp.clip(v,0,1); return v*v*(3-2*v)
    ch=2*xp.abs(ndi.gaussian_filter1d((c.astype(xp.float32)-32767.)*carrier,6,axis=-1))
    ch=ndi.gaussian_filter(ch,(1.2,5))
    cg=smoothstep((ch-1800)/4500)
    lo=ndi.gaussian_filter(a,(.8,7.))
    dx=xp.abs(lo-xp.roll(lo,1,axis=1)); dy=xp.abs(lo-xp.roll(lo,1,axis=0))
    edge=ndi.maximum_filter(ndi.gaussian_filter(dx+dy,(1.,2.)),size=(3,9))
    eg=1/(1+(edge/650.)**2)
    hp=a-ndi.gaussian_filter1d(a,14,axis=-1)
    corr=xp.zeros_like(a)
    for h,s,modes in ((1,12.,(-.25,.25)),(2,11.,(.5,))):
        carr=_ntsc_refs[h]
        q=2*ndi.gaussian_filter1d(hp*carr,s,axis=-1)
        q=q-ndi.gaussian_filter1d(q,2.2,axis=0)
        mag=ndi.gaussian_filter1d(xp.abs(q),2.2,axis=0)
        envs=[]; energies=[]
        for mode in modes:
            rot=_ntsc_refs[('row',mode)]
            env=ndi.gaussian_filter1d(q*rot,2.2,axis=0)*xp.conj(rot)
            envs.append(env)
            energies.append(xp.mean((xp.abs(env)*cg)[GATE_TOP:GATE_BOTTOM,X0:X1]**2))
        for k,env in enumerate(envs):
            amp=xp.abs(env)
            coherence=amp/(mag+1e-6)
            gate=smoothstep((coherence-.35)/.40)*smoothstep((amp-22.)/65.)
            if len(modes)==2:
                # Reject the weak opposite line mode, without assuming polarity.
                ratio=energies[k]/(energies[1-k]+1e-6)
                gate*=smoothstep((ratio-.8)/.8)
            corr+=.98*gate*xp.sqrt(eg)*(env*xp.conj(carr)).real
    gate=field_gate(cg,meta)
    vertical=xp.minimum(xp.arange(H)-GATE_TOP,GATE_BOTTOM-1-xp.arange(H))
    gate*=xp.clip(vertical/5,0,1)[:,None]
    result=base.copy()
    r=u16(a-ntsc_strength*ntsc_residual*gate*corr)
    result[GATE_TOP:GATE_BOTTOM,X0:X1]=r[GATE_TOP:GATE_BOTTOM,X0:X1]
    return result


def set_backend(name,device=0,cpu_sos=False,engine="custom",gauss="custom"):
    _fused_kernels.clear()
    global gauss_engine, _gauss_kernel, _gauss_weights
    gauss_engine=gauss; _gauss_kernel=None; _gauss_weights={}
    global sos_engine, _sos_kernel, _sos_params
    sos_engine=engine; _sos_kernel=None; _sos_params={}
    global xp,ndi,signal,fft,backend,sos_cpu,carrier,fade_x,mask,fade2,taper3,bands3,bands4
    global env4_carrier,ref4_carrier,env5_carrier,ref5_carrier
    if name=='cuda':
        import cupy as cp
        from cupyx.scipy import ndimage, signal as csig, fft as cfft
        cp.cuda.Device(device).use()
        name_raw=cp.cuda.runtime.getDeviceProperties(device)['name']
        name_str=name_raw.decode(errors='replace') if isinstance(name_raw,bytes) else str(name_raw)
        print('CUDA device: '+name_str,file=sys.stderr,flush=True)
        xp,ndi,signal,fft=cp,ndimage,csig,cfft
    else:
        xp,ndi,signal,fft=np,cpu_ndi,cpu_signal,cpu_fft
    backend=name; sos_cpu=cpu_sos
    if name=='cuda':
        print('SOS engine: '+('CPU' if cpu_sos else sos_engine),file=sys.stderr,flush=True)
        print('Complex Gaussian engine: '+gauss_engine,file=sys.stderr,flush=True)
        print('V5 pointwise engine: '+fusion_engine,file=sys.stderr,flush=True)
    carrier,fade_x,mask,fade2,taper3=(xp.asarray(a) for a in _host[:5])
    bands3=[(xp.asarray(a),s,k,th) for a,s,k,th in _host[5]]
    bands4=[(h,s,k,xp.asarray(sos)) for h,s,k,sos in _host[6]]
    env4_carrier,ref4_carrier,env5_carrier,ref5_carrier=({k:xp.asarray(v) for k,v in d.items()} for d in (_host_env4,_host_ref4,_host_env5,_host_ref5))
    _ntsc_refs.clear()
    if SYSTEM=='NTSC':
        for h,_,modes in NTSC_PROFILE:
            _ntsc_refs[h]=xp.asarray(np.exp(-2j*np.pi*40*h*np.arange(W)/W).astype(np.complex64))
            for mode,_,_ in modes:
                _ntsc_refs[('row',mode)]=xp.asarray(np.exp(-2j*np.pi*mode*np.arange(H)).astype(np.complex64)[:,None])


def host_array(a):
    return xp.asnumpy(a) if backend=='cuda' else a


# One lane per independent PAL scanline, sample-major storage for coalesced
# accesses. Same odd extension, SOS initial state and forward/backward recurrence
# as scipy.signal.sosfiltfilt. Three biquads, binary64 throughout; FMA disabled.
SOS_SOURCE = r"""
__device__ __forceinline__ void filter_row(
    const double* a, double* work, double* out, const double* p,
    int rows, int n, int edge, int row) {
    const int m = n + 2*edge;
    double b0[3], b1[3], b2[3], a1[3], a2[3], z0[3], z1[3];
    const double first = 2.0*a[row] - a[edge*rows+row];
    #pragma unroll
    for (int j=0;j<3;j++) {
        b0[j]=p[j*8]; b1[j]=p[j*8+1]; b2[j]=p[j*8+2];
        a1[j]=p[j*8+4]; a2[j]=p[j*8+5];
        z0[j]=p[j*8+6]*first; z1[j]=p[j*8+7]*first;
    }
    double v=0.0;
    for (int k=0;k<m;k++) {
        if (k<edge) v=2.0*a[row]-a[(edge-k)*rows+row];
        else if (k>=edge+n) v=2.0*a[(n-1)*rows+row]-a[(2*n+edge-2-k)*rows+row];
        else v=a[(k-edge)*rows+row];
        #pragma unroll
        for (int j=0;j<3;j++) {
            double y=b0[j]*v+z0[j];
            z0[j]=(b1[j]*v-a1[j]*y)+z1[j];
            z1[j]=b2[j]*v-a2[j]*y;
            v=y;
        }
        work[k*rows+row]=v;
    }
    #pragma unroll
    for (int j=0;j<3;j++) { z0[j]=p[j*8+6]*v; z1[j]=p[j*8+7]*v; }
    for (int k=m-1;k>=0;k--) {
        v=work[k*rows+row];
        #pragma unroll
        for (int j=0;j<3;j++) {
            double y=b0[j]*v+z0[j];
            z0[j]=(b1[j]*v-a1[j]*y)+z1[j];
            z1[j]=b2[j]*v-a2[j]*y;
            v=y;
        }
        if (k>=edge && k<edge+n) out[(k-edge)*rows+row]=v;
    }
}
extern "C" __global__ void sos_rows(const double* a, double* work,
    double* out, const double* p, int rows, int n, int edge) {
    int row=blockDim.x*blockIdx.x+threadIdx.x;
    if(row<rows) filter_row(a,work,out,p,rows,n,edge,row);
}
"""


def _get_sos_params(sos):
    key=id(sos)
    if key not in _sos_params:
        h=host_array(sos)
        zi=cpu_signal.sosfilt_zi(h)
        edge=3*(2*len(h)+1-min(np.count_nonzero(h[:,2]==0),np.count_nonzero(h[:,5]==0)))
        _sos_params[key]=(xp.asarray(np.column_stack((h,zi)),dtype=xp.float64),edge)
    return _sos_params[key]


def sos_filter(sos,a):
    global _sos_kernel
    if backend=='cuda' and sos_cpu:
        return xp.asarray(cpu_signal.sosfiltfilt(host_array(sos),host_array(a),axis=-1))
    if backend!='cuda' or sos_engine=='cupy' or sos.shape!=(3,6) or a.ndim!=2 or a.dtype!=xp.float64:
        return signal.sosfiltfilt(sos,a,axis=-1)
    if _sos_kernel is None:
        _sos_kernel=xp.RawKernel(SOS_SOURCE,'sos_rows',options=('--fmad=false',))
    params,edge=_get_sos_params(sos)
    rows,n=a.shape
    if n<=edge: return signal.sosfiltfilt(sos,a,axis=-1)
    src=xp.ascontiguousarray(a.T)
    work=xp.empty((n+2*edge,rows),dtype=xp.float64)
    dst=xp.empty((n,rows),dtype=xp.float64)
    _sos_kernel(((rows+31)//32,),(32,),(src,work,dst,params,np.int32(rows),np.int32(n),np.int32(edge)))
    return dst.T


def u16(a):
    return xp.rint(xp.clip(a,0,65535)).astype('<u2')


def field_gate(g, meta):
    g[:GATE_TOP]=0; g[GATE_BOTTOM:]=0; g[:,:X0]=0; g[:,X1:]=0
    g *= fade_x
    for row in meta.get('dropOuts',{}).get('fieldLine',[]):
        g[max(0,row-2):row+2]=0
    return g


def v2(y,c):
    r = y[rs,cs].astype(xp.float32)
    chroma = c[rs,cs].astype(xp.float32)-32767
    a = ndi.gaussian_filter(abs(signal.hilbert(chroma,axis=-1)),(1.2,9))
    g = xp.clip((a-1000)/3000,0,1); g=g*g*(3-2*g)
    if SYSTEM=="NTSC":
        # Protect genuine line-coherent texture unless alternating second harmonic is present.
        q0=env4(y.astype(float),F2,9)
        q0=(2*q0-xp.roll(q0,PHASE_LAG,axis=0)-xp.roll(q0,-PHASE_LAG,axis=0))/4
        g=g*xp.clip((ndi.gaussian_filter(abs(q0),(1.4,6))[rs,cs]-850)/2300,0,1)
    f = fft.rfft2(xp.pad(r,pad,mode='reflect'))
    q = fft.irfft2(f*mask,s=(nr,nc))[24:-24,96:-96]
    out = y.copy(); out[rs,cs] = u16(r-q*g*fade2)
    return out


def v3(v,c):
    a = 2*abs(ndi.gaussian_filter((c.astype(xp.float32)-32767)*carrier,(1.,10),mode='nearest'))
    if SYSTEM=="NTSC":
        # NTSC chroma reverses phase between line-aligned scanlines;
        # smooth the magnitude, not the complex envelope across lines.
        a=2*ndi.gaussian_filter(abs(ndi.gaussian_filter((c.astype(xp.float32)-32767)*carrier,(0.,10),mode="nearest")),(1.,0),mode="nearest")
    z = v.astype(xp.float32); corr=xp.zeros_like(z)
    g = xp.clip((a-1500)/5500,0,1); g=g*g*(3-2*g)
    if SYSTEM=="NTSC":
        q0=env4(v.astype(float),F2,9)
        q0=(2*q0-xp.roll(q0,PHASE_LAG,axis=0)-xp.roll(q0,-PHASE_LAG,axis=0))/4
        g=g*xp.clip((ndi.gaussian_filter(abs(q0),(1.4,6))-850)/2300,0,1)
    for carr,s,k,th in bands3:
        env = ndi.gaussian_filter(z*carr,(0,s),mode='nearest')*2
        band = (env*xp.conj(carr)).real
        corr += band*g*xp.clip((abs(env)-th)/(th*2),0,1)*k
    return u16(z-.85*corr*taper3)


# Same order-0 symmetric Gaussian as scipy.ndimage.gaussian_filter1d:
# radius=int(4*sigma+0.5), half-sample symmetric (reflect) boundary.
# A tile plus halos is shared by real/imaginary lanes; no precision reduction.
GAUSS_SOURCE = r"""
extern "C" __global__ void complex_gauss(
    const double2* src, double2* dst, const double* w, int width, int radius) {
    extern __shared__ double2 tile[];
    int row=blockIdx.y;
    int base=blockIdx.x*blockDim.x;
    int tid=threadIdx.x;
    int count=blockDim.x+2*radius;
    for(int k=tid;k<count;k+=blockDim.x) {
        int x=base+k-radius;
        // General reflect mapping, including the partially filled final tile.
        int period=2*width;
        x=x%period; if(x<0) x+=period;
        if(x>=width) x=period-1-x;
        tile[k]=src[row*width+x];
    }
    __syncthreads();
    int x=base+tid;
    if(x>=width) return;
    int k=tid+radius;
    double re=tile[k].x*w[0], im=tile[k].y*w[0];
    for(int j=1;j<=radius;j++) {
        re+=(tile[k-j].x+tile[k+j].x)*w[j];
        im+=(tile[k-j].y+tile[k+j].y)*w[j];
    }
    dst[row*width+x]=make_double2(re,im);
}
"""


def gaussian_weights(s):
    radius=int(4*s+.5)
    x=np.arange(-radius,radius+1)
    w=np.exp(-.5/(s*s)*x**2)
    w/=w.sum()
    return np.ascontiguousarray(w[radius:])


def gauss4(a,s):
    global _gauss_kernel
    if backend!='cuda' or gauss_engine=='cupy' or a.ndim!=2 or a.dtype!=xp.complex128:
        return ndi.gaussian_filter1d(a,s,axis=-1)
    if _gauss_kernel is None:
        _gauss_kernel=xp.RawKernel(GAUSS_SOURCE,'complex_gauss',options=('--fmad=false',))
    if s not in _gauss_weights:
        _gauss_weights[s]=xp.asarray(gaussian_weights(s))
    w=_gauss_weights[s]; radius=int(w.size)-1
    rows,width=a.shape; block=128
    src=xp.ascontiguousarray(a); dst=xp.empty_like(src)
    _gauss_kernel(((width+block-1)//block,rows),(block,),
                  (src,dst,w,np.int32(width),np.int32(radius)),
                  shared_mem=(block+2*radius)*16)
    return dst


def env4(a,f,s):
    return 2*gauss4(a*env4_carrier[f],s)


def v4(y,c,v,meta):
    a = y.astype(float); z=v.astype(float)
    chrom = ndi.gaussian_filter(abs(env4(c.astype(float),FS/4,6)),(1.2,5))
    q = env4(a,F2,9); q=(2*q-xp.roll(q,PHASE_LAG,axis=0)-xp.roll(q,-PHASE_LAG,axis=0))/4
    amp = ndi.gaussian_filter(abs(q),(1.4,6))
    g = field_gate(xp.clip((chrom-3500)/8500,0,1)*xp.clip((amp-850)/2300,0,1),meta)
    total = xp.zeros_like(z)
    unit_phase = q/(abs(q)+1e-6)
    for h,s,k,sos in bands4:
        ref = ref4_carrier[h]*unit_phase**h
        coeff = 2*gauss4(z*xp.conj(ref),s)
        pred = sos_filter(sos,xp.real(coeff*ref))
        total += k*g*pred
    return u16(z-total)


def env5(a,f,s,highpass=None):
    if highpass is None:
        highpass = a-ndi.gaussian_filter1d(a,18,axis=-1)
    return 2*ndi.gaussian_filter1d(highpass*env5_carrier[f],s,axis=-1)


def read_field(f,i):
    f.seek(i*SIZE); b=f.read(SIZE)
    if len(b)!=SIZE: raise ValueError(f'Incomplete field {i+1}')
    return xp.asarray(np.frombuffer(b,dtype='<u2').reshape(H,W))


# Fused pointwise operations, with binary32 intermediates matching the V5
# arrays. Gaussian/SOS filters, temporal stencil and weights are unchanged.
# Disable contraction: the library path rounds after each elementary operation.
def fused_kernel(name, inputs, outputs, body):
    if name not in _fused_kernels:
        _fused_kernels[name] = xp.ElementwiseKernel(inputs, outputs, body,
                                                   'vhs_v5_'+name,
                                                   options=('--fmad=false',))
    return _fused_kernels[name]


def fused_enabled():
    return backend=='cuda' and fusion_engine=='custom'


def edge_magnitude(lo):
    if not fused_enabled():
        return abs(xp.gradient(lo,axis=-1))+.55*abs(xp.gradient(lo,axis=-2))
    kernel=fused_kernel('edge_magnitude', 'raw float32 a, int32 width, int32 height', 'float32 out', r"""
        const int col=i%width, row=i/width;
        float dx=col==0 ? a[i+1]-a[i] : (col==width-1 ? a[i]-a[i-1] : (a[i+1]-a[i-1])*0.5f);
        float dy=row==0 ? a[i+width]-a[i] : (row==height-1 ? a[i]-a[i-width] : (a[i+width]-a[i-width])*0.5f);
        out=fabsf(dx)+0.55f*fabsf(dy);
    """)
    rows,width=lo.shape
    return kernel(xp.ascontiguousarray(lo).ravel(),np.int32(width),np.int32(rows),size=rows*width).reshape(rows,width)


def fused_temporal_result(F,g,edgegate,es,pairs):
    # pairs retain the original iteration order: i-4, i-2, i+2, i+4.
    # Unused slots are never read in the kernel.
    inputs='float32 F, float32 g, float32 eg, complex64 e0, complex64 e1, complex64 c0, complex64 c1, int32 n'
    for j in range(4):
        inputs+=f', float32 b{j}, float32 v{j}, float32 s{j}, complex64 a{j}, complex64 d{j}'
    body='float wsum=0.8f; complex<float> num0=e0*0.8f, num1=e1*0.8f;\n'
    for j in range(4):
        body+=f'if(n>{j}) {{ float w=(b{j}*v{j})*s{j}; wsum+=w; num0+=w*a{j}; num1+=w*d{j}; }}\n'
    body+=r"""
        complex<float> p0=(e0-num0/wsum)*c0;
        complex<float> p1=(e1-num1/wsum)*c1;
        float corr=0.0f;
        corr+=((0.83f*g)*eg)*p0.real();
        corr+=((0.95f*g)*eg)*p1.real();
        float value=F-corr;
        out=(unsigned short)rintf(fminf(fmaxf(value,0.0f),65535.0f));
    """
    kernel=fused_kernel('temporal_result',inputs,'uint16 out',body)
    args=[F,g,edgegate,*es,ref5_carrier[bands5[0][0]],ref5_carrier[bands5[1][0]],np.int32(len(pairs))]
    for j in range(4):
        if j<len(pairs):
            other_es,base,valid,scale=pairs[j]
            args.extend((base,valid,np.float32(scale),*other_es))
        else:
            args.extend((F,F,np.float32(0),*es))
    return kernel(*args)


def temporal_pair(lo, ch, other_lo, other_ch, distance):
    # The absolute differences are symmetric; endpoint validity is applied later.
    err=ndi.gaussian_filter(abs(lo-other_lo),(1,5))
    cd=ndi.gaussian_filter(abs(ch-other_ch),(1,5))
    if fused_enabled():
        kernel=fused_kernel('pair_exp','float32 err, float32 cd, float32 scale','float32 out',r"""
            float a=err/scale, b=cd/3000.0f;
            out=expf(-(a*a)-(b*b));
        """)
        return kernel(err,cd,np.float32(1450 if distance==2 else 1150))
    return xp.exp(-(err/(1450 if distance==2 else 1150))**2-(cd/3000)**2)


def process(yf,cf,out,fields,mode,start=0,stop=None,offset=0,on_field=None,chunk_output=False):
    n=len(fields)
    if stop is None: stop=n
    out.seek(0 if chunk_output else (start+offset)*SIZE)
    if SYSTEM=='NTSC':
        for i in range(start,stop):
            y=read_field(yf,i+offset); c=read_field(cf,i+offset)
            result=ntsc_correct(y,c,fields[i])
            out.write(host_array(result).tobytes())
            if on_field is not None: on_field(i-start+1)
        return
    # Cache by field index, not access order. The temporal stencil is i +/- 4.
    # Evict only indices that cannot occur in any future stencil.
    # At most nine prepared fields are retained, and each is computed once.
    cache = {}
    pair_cache = {}
    def prepare_uncached(i):
        y=read_field(yf,i+offset); c=read_field(cf,i+offset)
        z=v4(y,c,v3(v2(y,c),c),fields[i])
        if mode=='v4': return (z,)
        F=z.astype(xp.float32)
        lo=ndi.gaussian_filter(F,(.65,5))
        ch=ndi.gaussian_filter(abs(env5(c.astype(xp.float32),FS/4,6)),(1.2,5))
        q=env5(y.astype(xp.float32),F2,9); q=(2*q-xp.roll(q,PHASE_LAG,axis=0)-xp.roll(q,-PHASE_LAG,axis=0))/4
        amp=ndi.gaussian_filter(abs(q),(1.4,6))
        g=field_gate(xp.clip((ch-4200)/7000,0,1)*xp.clip((amp-1000)/2200,0,1),fields[i])
        valid=xp.ones_like(g)
        for row in fields[i].get('dropOuts',{}).get('fieldLine',[]): valid[max(0,row-2):row+2]=0
        g*=valid
        edge=ndi.gaussian_filter(edge_magnitude(lo),(1,3))
        edgegate=1/(1+(edge/1900)**2)
        highpass = F-ndi.gaussian_filter1d(F,18,axis=-1)
        es=tuple(env5(F,f,s,highpass=highpass) for f,s,_ in bands5)
        return F,lo,ch,g,valid,edgegate,es
    def prepare(i):
        if i not in cache:
            cache[i] = prepare_uncached(i)
        return cache[i]
    for i in range(start,stop):
        for k in tuple(cache):
            if k < i-4:
                del cache[k]
        # Discard completed pairs; only retain a rolling temporal window.
        for pair in tuple(pair_cache):
            if pair[1] < i:
                del pair_cache[pair]
        cur=prepare(i)
        if mode=='v4': result=cur[0]
        else:
            F,lo,ch,g,valid,edgegate,es=cur
            weights=[]
            for k in (i-4,i-2,i+2,i+4):
                if not 0<=k<n: continue
                if fields[k]['isFirstField']!=fields[i]['isFirstField'] or fields[k].get('isDuplicateField') or fields[i].get('isDuplicateField'): continue
                other=prepare(k)
                pair=(min(i,k),max(i,k))
                if pair not in pair_cache:
                    pair_cache[pair]=temporal_pair(lo,ch,other[1],other[2],abs(k-i))
                base=pair_cache[pair]
                # Preserve directional validity (different dropout masks).
                scale=1 if abs(k-i)==2 else .65
                if fused_enabled():
                    weights.append((other[6],base,other[4],scale))
                else:
                    w=base*other[4]*scale
                    weights.append((other[6],w))
                if k<i:
                    del pair_cache[pair]
            if fused_enabled():
                result=fused_temporal_result(F,g,edgegate,es,weights)
            else:
                corr=xp.zeros_like(F)
                wsum=xp.ones_like(g)*.8
                for _,w in weights:
                    wsum+=w
                for b,(f,s,k) in enumerate(bands5):
                    e=es[b]; num=e*.8
                    for other_es,w in weights:
                        num+=w*other_es[b]
                    carr=ref5_carrier[f]
                    pred=(e-num/wsum)*carr
                    corr+=k*g*edgegate*pred.real
                result=u16(F-corr)
        out.write(host_array(result).tobytes())
        if on_field is not None: on_field(i-start+1)
    cache.clear()
    pair_cache.clear()


PROGRESS_INTERVAL = 5.0
_cancel_file = None
_last_cancel_check = 0.0


def check_cancel(force=False):
    """Cooperative cancellation; GUI sentinel is on the local filesystem."""
    global _last_cancel_check
    if _cancel_file is None:
        return
    now = time.monotonic()
    if force or now - _last_cancel_check >= .25:
        _last_cancel_check = now
        if _cancel_file.exists():
            raise KeyboardInterrupt



def duration(seconds):
    if seconds is None: return '--:--:--'
    h,rem=divmod(max(0,int(seconds+.5)),3600)
    m,s=divmod(rem,60)
    return f'{h:02d}:{m:02d}:{s:02d}'


class Reporter:
    def __init__(self,total,workers):
        self.total=total; self.workers=workers
        self.started=self.last_time=time.monotonic(); self.last_done=0
        self.tty=sys.stderr.isatty() and os.name!='nt'

    def show(self,done,active,force=False):
        check_cancel()
        now=time.monotonic(); interval=now-self.last_time
        if not force and interval<PROGRESS_INTERVAL: return
        elapsed=max(now-self.started,.001)
        avg=done/elapsed
        current=(done-self.last_done)/max(interval,.001) if interval>=.01 else avg
        eta=(self.total-done)/avg if avg>0 else None
        msg=(f'Fields {done}/{self.total} ({100*done/self.total:.2f}%) | '
             f'Now {current:.2f} fields/s | Avg {avg:.2f} fields/s | '
             f'Elapsed {duration(elapsed)} | ETA {duration(eta)} | '
             f'Workers {active}/{self.workers}')
        print(('\r\x1b[2K' if self.tty else '')+msg,file=sys.stderr,
              end='' if self.tty else '\n',flush=True)
        self.last_time=now; self.last_done=done

    def finish(self):
        if self.tty: print(file=sys.stderr,flush=True)


def copy_with_progress(src,dst,label):
    total=src.stat().st_size
    started=last=time.monotonic(); done=0; tty=sys.stderr.isatty() and os.name!='nt'
    def show():
        elapsed=max(time.monotonic()-started,.001); speed=done/elapsed
        eta=(total-done)/speed if speed>0 else None
        msg=(f'{label}: {done/1e9:.2f}/{total/1e9:.2f} GB '
             f'({100*done/max(total,1):.2f}%) | {speed/1e6:.1f} MB/s | '
             f'Elapsed {duration(elapsed)} | ETA {duration(eta)}')
        print(('\r\x1b[2K' if tty else '')+msg,file=sys.stderr,
              end='' if tty else '\n',flush=True)
    with src.open('rb') as sf,dst.open('xb') as df:
        show()
        while True:
            check_cancel()
            data=sf.read(8*1024*1024)
            if not data: break
            df.write(data); done+=len(data)
            now=time.monotonic()
            if now-last>=PROGRESS_INTERVAL:
                show(); last=now
        df.flush()
    show()
    if tty: print(file=sys.stderr,flush=True)


def copy_windows_native(src,dst,label):
    """Use Windows CopyFileExW, allowing the SMB redirector to offload copying.

    No hard link, no COPY_FILE_COPY_SYMLINK, no COPY_FILE_NO_OFFLOAD.
    Called only for a new file in the private staging directory.
    """
    import ctypes as ct
    from ctypes import wintypes as wt
    if os.name != 'nt':
        raise OSError('CopyFileExW is available only on Windows')
    progress_type=ct.WINFUNCTYPE(wt.DWORD,ct.c_longlong,ct.c_longlong,
                               ct.c_longlong,ct.c_longlong,wt.DWORD,wt.DWORD,
                               wt.HANDLE,wt.HANDLE,ct.c_void_p)
    copy=ct.WinDLL('kernel32',use_last_error=True).CopyFileExW
    copy.argtypes=[wt.LPCWSTR,wt.LPCWSTR,progress_type,ct.c_void_p,
                   ct.POINTER(wt.BOOL),wt.DWORD]
    copy.restype=wt.BOOL
    total=src.stat().st_size
    started=time.monotonic(); last=started; done=0; callback_error=[]
    def show():
        elapsed=max(time.monotonic()-started,.001)
        speed=done/elapsed
        eta=max(0,total-done)/speed if speed>0 else None
        print(f'{label}: {done/1e9:.2f}/{total/1e9:.2f} GB '
              f'({100*done/max(total,1):.2f}%) | {speed/1e6:.1f} MB/s | '
              f'Elapsed {duration(elapsed)} | ETA {duration(eta)}',
              file=sys.stderr,flush=True)
    @progress_type
    def progress(total_size,transferred,stream_size,stream_done,stream_number,
                 reason,source_handle,dest_handle,data):
        nonlocal done,last
        try:
            check_cancel()
            done=min(total,max(done,transferred))
            now=time.monotonic()
            if now-last>=PROGRESS_INTERVAL:
                show(); last=now
            return 0  # PROGRESS_CONTINUE
        except BaseException as exc:
            callback_error.append(exc)
            return 1  # PROGRESS_CANCEL (Windows deletes partial destination)
    print('Chroma copy engine: Windows CopyFileExW (SMB offload permitted)',
          file=sys.stderr,flush=True)
    show()
    cancelled=wt.BOOL(False)
    # FAIL_IF_EXISTS protects existing files; flags otherwise leave native
    # offload decisions to Windows and the SMB server.
    ok=copy(str(src),str(dst),progress,None,ct.byref(cancelled),0x00000001)
    error=ct.get_last_error() if not ok else 0
    if callback_error:
        raise callback_error[0]
    if not ok:
        raise OSError(f'CopyFileExW failed (WinError {error}): {ct.FormatError(error).strip()}')
    if dst.stat().st_size!=total or src.stat().st_size!=total:
        raise OSError('Chroma copy size mismatch')
    done=total
    show()


def copy_chroma(src,dst,engine='auto'):
    if engine=='auto':
        engine='windows' if os.name=='nt' else 'python'
    if engine=='windows':
        copy_windows_native(src,dst,'Copy chroma')
    elif engine=='python':
        print('Chroma copy engine: Python buffered copy',file=sys.stderr,flush=True)
        copy_with_progress(src,dst,'Copy chroma')
    else:
        raise ValueError(f'Unknown chroma copy engine: {engine}')
    if src.stat().st_size!=dst.stat().st_size:
        raise OSError('Chroma copy size mismatch')


def validate(y,c,j,experimental_ntsc=False):
    m=json.loads(j.read_text(encoding='utf-8-sig')); p=m['videoParameters']; fields=m['fields']
    if p.get('system')=='NTSC' and experimental_ntsc:
        configure_ntsc(p)
    expected={'system':SYSTEM,'fieldWidth':W,'fieldHeight':H,'activeVideoStart':X0,'activeVideoEnd':X1}
    for key,value in expected.items():
        if p.get(key)!=value: raise ValueError(f'Unsupported {key}: {p.get(key)!r}; expected {value!r} (PAL or explicitly enabled experimental NTSC geometry only)')
    if abs(float(p['sampleRate'])-FS*1e6)>1: raise ValueError('Unsupported TBC sample rate')
    n=len(fields)
    if n<1 or p['numberOfSequentialFields']!=n: raise ValueError('Inconsistent JSON field count')
    for f in (y,c):
        if f.stat().st_size!=n*SIZE: raise ValueError(f'File size does not match JSON: {f}')
    if any(not isinstance(f.get('isFirstField'),bool) for f in fields): raise ValueError('Missing field parity')
    return fields



def verify(y,c,fields,mode,limit,device,cpu_sos,start_field=0,engine="custom",gauss="custom"):
    count=min(limit,len(fields)-start_field)
    def run(name):
        set_backend(name,device,cpu_sos,engine,gauss)
        print(f'{name}: comparing {count} fields from index {start_field} (includes temporal context)',file=sys.stderr,flush=True)
        dest=io.BytesIO(); start=time.monotonic()
        with y.open('rb') as yf,c.open('rb') as cf:
            process(yf,cf,dest,fields,mode,start=start_field,stop=start_field+count,chunk_output=True,
                    on_field=lambda i: print(f'{name}: {i}/{count}',file=sys.stderr,flush=True) if i==1 or i%10==0 or i==count else None)
        elapsed=time.monotonic()-start
        print(f'{name}: {elapsed:.2f} s, {count/elapsed:.2f} fields/s (includes initial compilation for CUDA)',flush=True)
        return np.frombuffer(dest.getvalue(),dtype='<u2').reshape(count,H,W)
    ref=run('cpu'); actual=run('cuda')
    delta=actual.astype(np.int32)-ref.astype(np.int32); absolute=np.abs(delta)
    print(f'Compared {delta.size} samples')
    print(f'Exact matches: {100*np.mean(delta==0):.6f}%')
    print(f'Max absolute error: {absolute.max()} / 65535')
    print(f'Mean absolute error: {absolute.mean():.6f}; RMS: {np.sqrt(np.mean(delta.astype(np.float64)**2)):.6f}')
    print(f'Errors > 1: {np.count_nonzero(absolute>1)}; > 4: {np.count_nonzero(absolute>4)}; > 16: {np.count_nonzero(absolute>16)}')
    with y.open('rb') as yf:
        yf.seek(start_field*SIZE)
        raw=np.frombuffer(yf.read(count*SIZE),dtype='<u2').reshape(count,H,W)
    # No correction outside the spatial support of the original V5 stages.
    preserved=np.ones((H,W),dtype=bool); preserved[PRESERVE_TOP:PRESERVE_BOTTOM,X0:X1]=False
    changes=np.count_nonzero(actual[:,preserved]!=raw[:,preserved])
    print(f'Changes outside active correction area: {changes}')
    # Conservative guard, not a proof of perceptual equivalence for every tape.
    ok=changes==0 and absolute.max()<=4 and np.sqrt(np.mean(delta.astype(np.float64)**2))<=.25
    print('PASS: conservative numerical check' if ok else 'REVIEW REQUIRED: CUDA output differs beyond verification tolerance')
    return 0 if ok else 2


class BenchmarkSink:
    def seek(self, offset): pass
    def write(self, data): return len(data)


def benchmark(y,c,fields,mode,limit,warmup,start_field):
    count=min(limit,len(fields)-start_field-warmup)
    if count<1: raise ValueError('Not enough fields after warm-up; reduce --start-field or --warmup')
    total=warmup+count
    began=None
    def sync():
        if backend=='cuda': xp.cuda.get_current_stream().synchronize()
    def progress(i):
        nonlocal began
        if i==warmup:
            sync(); began=time.perf_counter()
            print('Warm-up complete.',flush=True)
        elif i>warmup and ((i-warmup)%20==0 or i==total):
            print(f'  {i-warmup}/{count}',flush=True)
    print(f'Benchmark: {backend} | start index {start_field} | warmup={warmup} | measured={count}',flush=True)
    with y.open('rb') as yf,c.open('rb') as cf:
        process(yf,cf,BenchmarkSink(),fields,mode,start=start_field,stop=start_field+total,chunk_output=True,on_field=progress)
    sync(); elapsed=time.perf_counter()-began
    print(f'{count} fields / {elapsed:.3f} s = {count/elapsed:.3f} fields/s',flush=True)
    print('Includes input reads; excludes output writes and chroma copy. No files written.',flush=True)
    return 0

# File I/O only; Fusion mathematical processing is unchanged.
import queue
import threading
from collections import OrderedDict

class PrefetchReader:
    def __init__(self,y,c,n,block,depth):
        self.y,self.c,self.n,self.block=y,c,n,block
        self.q=queue.Queue(depth); self.stop=threading.Event()
        self.error=None; self.cache=OrderedDict(); self.loaded=-1
        self.thread=threading.Thread(target=self._run,name='TBC read-ahead')
    def _run(self):
        try:
            with self.y.open('rb') as yf,self.c.open('rb') as cf:
                for first in range(0,self.n,self.block):
                    if self.stop.is_set(): return
                    length=min(self.block,self.n-first)*SIZE
                    yb,cb=yf.read(length),cf.read(length)
                    if len(yb)!=length or len(cb)!=length: raise OSError(f'Incomplete input block at field {first+1}')
                    while not self.stop.is_set():
                        try: self.q.put((first//self.block,yb,cb),timeout=.2); break
                        except queue.Full: pass
        except BaseException as e: self.error=e
    def get(self,index,channel):
        if not 0<=index<self.n: raise ValueError(f'Field index out of range: {index}')
        b,local=divmod(index,self.block)
        while self.loaded<b:
            if self.error is not None: raise RuntimeError('Read-ahead failed: '+str(self.error)) from self.error
            try: number,yb,cb=self.q.get(timeout=.2)
            except queue.Empty:
                if not self.thread.is_alive():
                    if self.error is not None: raise RuntimeError('Read-ahead failed: '+str(self.error)) from self.error
                    raise OSError('Read-ahead ended before requested field')
                continue
            if number!=self.loaded+1: raise RuntimeError('Read-ahead block order mismatch')
            self.loaded=number; self.cache[number]=(yb,cb)
            # Three recent blocks accommodate the i +/- 4 temporal stencil.
            while len(self.cache)>3: self.cache.popitem(last=False)
        if self.error is not None: raise RuntimeError('Read-ahead failed: '+str(self.error)) from self.error
        if b not in self.cache: raise RuntimeError('Read-ahead cache underrun')
        return self.cache[b][channel][local*SIZE:(local+1)*SIZE]
    def __enter__(self):
        self.thread.start(); return self
    def __exit__(self,typ,val,tb):
        self.stop.set(); self.thread.join()
        if typ is None and self.error is not None: raise RuntimeError('Read-ahead failed: '+str(self.error)) from self.error

class FieldInput:
    def __init__(self,reader,channel): self.reader,self.channel,self.pos=reader,channel,0
    def seek(self,pos):
        if pos%SIZE: raise ValueError('Unaligned field read')
        self.pos=pos
    def read(self,length):
        if length!=SIZE: raise ValueError('Unexpected field read length')
        data=self.reader.get(self.pos//SIZE,self.channel); self.pos+=length; return data

class AsyncWriter:
    def __init__(self,path,block,depth):
        self.path,self.block=path,block
        self.q=queue.Queue(depth); self.stop=threading.Event(); self.error=None
        self.pending=[]; self.submitted=self.written=0
        self.thread=threading.Thread(target=self._run,name='TBC output writer')
    def _run(self):
        try:
            with self.path.open('xb',buffering=0) as f:
                while not self.stop.is_set():
                    try: data=self.q.get(timeout=.2)
                    except queue.Empty: continue
                    if data is None: break
                    view=memoryview(data)
                    while view:
                        if self.stop.is_set(): return
                        size=f.write(view)
                        if not size: raise OSError('Short output write')
                        view=view[size:]
                    self.written+=len(data)//SIZE
                f.flush()
        except BaseException as e: self.error=e
    def check(self):
        if self.error is not None: raise RuntimeError('Output writer failed: '+str(self.error)) from self.error
    def _put(self,item):
        while True:
            self.check()
            if not self.thread.is_alive(): raise OSError('Output writer stopped unexpectedly')
            try: self.q.put(item,timeout=.2); return
            except queue.Full: pass
    def seek(self,pos):
        if pos!=0 or self.submitted: raise ValueError('Async writer supports sequential output only')
    def write(self,data):
        self.check()
        if len(data)!=SIZE: raise ValueError('Unexpected output field length')
        self.pending.append(data); self.submitted+=1
        if len(self.pending)>=self.block: self._flush_block()
        return len(data)
    def _flush_block(self):
        if self.pending:
            self._put(b''.join(self.pending)); self.pending.clear()
    def __enter__(self):
        self.thread.start(); return self
    def __exit__(self,typ,val,tb):
        try:
            if typ is None:
                self._flush_block(); self._put(None); self.thread.join(); self.check()
                if self.written!=self.submitted: raise OSError('Output writer field count mismatch')
        finally:
            self.stop.set(); self.thread.join()

def process_async(y,c,dest,fields,mode,block,depth):
    n=len(fields); reporter=Reporter(n,1)
    print(f'Async I/O: {block} fields/block | {depth} queued blocks per direction',file=sys.stderr,flush=True)
    with PrefetchReader(y,c,n,block,depth) as reader,AsyncWriter(dest,block,depth) as writer:
        reporter.show(0,1,force=True)
        def progress(count):
            writer.check(); reporter.show(count,1,force=count==1 or count==n)
        try: process(FieldInput(reader,0),FieldInput(reader,1),writer,fields,mode,on_field=progress)
        finally: reporter.finish()
        print(f'GPU/CPU processing complete. Draining writer: {writer.written}/{n} fields written...',file=sys.stderr,flush=True)
    print(f'Async I/O complete: {writer.written}/{n} fields written | {duration(time.monotonic()-reporter.started)} including writer drain',file=sys.stderr,flush=True)


def main(argv=None):
    global _cancel_file, _last_cancel_check
    global ntsc_strength, ntsc_coherent, ntsc_residual
    global fusion_engine
    ap=argparse.ArgumentParser(prog='vhs-crosshatch-fix',description=__doc__)
    ap.add_argument('luma',type=Path,help='Input Y .tbc file')
    ap.add_argument('-o','--output',type=Path,help='Output Y .tbc (default: input stem + _CrosshatchFix.tbc)')
    ap.add_argument('--chroma',type=Path,help='Input chroma (default: input stem + _chroma.tbc)')
    ap.add_argument('--metadata',type=Path,help='Input JSON (default: input .tbc.json)')
    ap.add_argument('--mode',choices=['v4','v5'],default='v5',help='V5 default; V4 disables temporal stage')
    ap.add_argument('--backend',choices=['auto','cuda','cpu'],default='auto',help='Auto detects CUDA or selects CPU; cuda requires a working GPU')
    ap.add_argument('--device',type=int,default=0,help='CUDA GPU index')
    ap.add_argument('--sos-engine',choices=['custom','cupy'],default='custom',help='Specialized FP64 kernel (default) or original CuPy filter')
    ap.add_argument('--gauss-engine',choices=['custom','cupy'],default='custom',help='Experimental fused FP64 complex Gaussian or original library filter')
    ap.add_argument('--fusion-engine',choices=['custom','cupy'],default='custom',help='Fused V5 pointwise kernels or original CuPy operations')
    ap.add_argument('--sos-cpu',action='store_true',help='Diagnostic hybrid mode: IIR SOS filtering on CPU')
    ap.add_argument('--verify-fields',type=int,help='Compare N fields (1-100) on CPU and CUDA; no output files')
    ap.add_argument('--benchmark-fields',type=int,help='Measure warmed processing speed; no output files')
    ap.add_argument('--warmup',type=int,default=12,help='Benchmark warm-up fields (default 12)')
    ap.add_argument('--start-field',type=int,default=0,help='Zero-based start index for verification or benchmark')
    ap.add_argument('--sync-io',action='store_true',help='Use original synchronous full-file I/O for comparison')
    ap.add_argument('--io-block-fields',type=int,default=32,help='Sequential I/O block size in fields (8..128, default 32)')
    ap.add_argument('--io-queue-blocks',type=int,default=4,help='Queued blocks per I/O direction (1..8, default 4)')
    ap.add_argument('--chroma-copy',choices=['auto','windows','python'],default='auto',help='Chroma copy engine: auto uses Windows CopyFileExW on Windows, buffered Python elsewhere; python forces old copy method')
    ap.add_argument('--experimental-ntsc',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--cancel-file',type=Path,help=argparse.SUPPRESS)
    ap.add_argument('--ntsc-strength',type=float,default=1.,help='NTSC overall correction multiplier (0..1)')
    ap.add_argument('--ntsc-coherent',type=float,default=0.,help='NTSC line-coherent correction multiplier (0..1); default 0 protects line-coherent texture')
    ap.add_argument("--ntsc-residual",type=float,default=1.,help="R3 residual correction (0..1); zero reproduces R2")
    args=ap.parse_args(argv)
    _cancel_file=args.cancel_file; _last_cancel_check=0.0
    if not 0<=args.ntsc_residual<=1: ap.error("NTSC residual strength must be in 0..1")
    ntsc_residual=args.ntsc_residual
    if not (0<=args.ntsc_strength<=1 and 0<=args.ntsc_coherent<=1): ap.error('NTSC strengths must be in 0..1')
    ntsc_strength=args.ntsc_strength; ntsc_coherent=args.ntsc_coherent
    if args.chroma_copy=='windows' and os.name!='nt': ap.error('--chroma-copy windows requires Windows')
    if not 8<=args.io_block_fields<=128: ap.error('--io-block-fields must be 8..128')
    if not 1<=args.io_queue_blocks<=8: ap.error('--io-queue-blocks must be 1..8')
    fusion_engine=args.fusion_engine
    if args.verify_fields is not None and not 1<=args.verify_fields<=100: ap.error('--verify-fields must be 1..100')
    if args.device<0: ap.error('--device must be nonnegative')
    if args.benchmark_fields is not None and args.benchmark_fields<1: ap.error('--benchmark-fields must be positive')
    if args.warmup<1 or args.start_field<0: ap.error('Invalid warmup/start-field')
    if args.verify_fields is not None and args.benchmark_fields is not None: ap.error('Choose verification or benchmark')
    if args.start_field and args.verify_fields is None and args.benchmark_fields is None: ap.error('--start-field is for verification/benchmark only')
    try:
        check_cancel(force=True)
        selected=args.luma.absolute()
        y=selected.resolve()
        if selected.suffix.lower()!='.tbc': raise ValueError('Input must be .tbc')
        c=(args.chroma or selected.with_name(selected.stem+'_chroma.tbc')).resolve()
        j=(args.metadata or Path(str(selected)+'.json')).resolve()
        fields=validate(y,c,j,True)
        print(f'Profile: {"PAL V5" if SYSTEM=="PAL" else "NTSC R3"}',file=sys.stderr,flush=True)
        if SYSTEM=='NTSC' and args.mode!='v5': raise ValueError('NTSC R3 is a separate profile; use --mode v5')
        if args.start_field>=len(fields): raise ValueError('Start field outside input')
        if args.verify_fields is not None:
            return verify(y,c,fields,args.mode,args.verify_fields,args.device,args.sos_cpu,args.start_field,args.sos_engine,args.gauss_engine)
        requested=args.backend
        if requested=='auto':
            try:
                set_backend('cuda',args.device,args.sos_cpu,args.sos_engine,args.gauss_engine)
                # Probe CUDA before any output is created. Do not silently retry
                # later failures during filtering or native kernel compilation.
                xp.cuda.get_current_stream().synchronize()
            except Exception as exc:
                print(f'CUDA unavailable during initialization: {exc}; using CPU.',file=sys.stderr,flush=True)
                set_backend('cpu',args.device,args.sos_cpu,args.sos_engine,args.gauss_engine)
        else:
            set_backend(requested,args.device,args.sos_cpu,args.sos_engine,args.gauss_engine)
        if args.benchmark_fields is not None:
            return benchmark(y,c,fields,args.mode,args.benchmark_fields,args.warmup,args.start_field)
        out=(args.output or selected.with_name(selected.stem+'_CrosshatchFix.tbc')).absolute()
        if out.suffix.lower()!='.tbc': raise ValueError('Output must be .tbc')
        targets=[out,out.with_name(out.stem+'_chroma.tbc'),Path(str(out)+'.json')]
        if len({y,c,j})!=3 or {p.resolve() for p in targets}&{y,c,j}: raise ValueError('Input/output paths must be distinct')
        for p in targets:
            if p.exists() or p.is_symlink(): raise FileExistsError(f'Will not overwrite: {p}')
        out.parent.mkdir(parents=True,exist_ok=True)
        needed=y.stat().st_size+c.stat().st_size+j.stat().st_size
        if shutil.disk_usage(out.parent).free<needed: raise OSError('Not enough free space for output triplet')
        print(f'{args.mode.upper()}: {len(fields)} fields | {len(fields)/FIELD_RATE:.2f} seconds {SYSTEM}',file=sys.stderr,flush=True)
        print(f'Progress update: every {PROGRESS_INTERVAL:g} seconds | Backend: {backend} | one process',file=sys.stderr,flush=True)
        if backend=='cuda': print('First CUDA field may include kernel compilation; subsequent fields reuse kernels.',file=sys.stderr,flush=True)
        print(f'Output directory: {out.parent}',file=sys.stderr,flush=True)
        print('Preparing temporary directory (no full-file preallocation)...',file=sys.stderr,flush=True)
        # Stage output on same filesystem; publish only after successful processing.
        with tempfile.TemporaryDirectory(prefix='.vhs_fix_',dir=out.parent) as tmp:
            staged=[Path(tmp)/p.name for p in targets]
            if args.sync_io:
                with y.open('rb') as yf,c.open('rb') as cf,staged[0].open('wb') as dest:
                    reporter=Reporter(len(fields),1)
                    reporter.show(0,1,force=True)
                    try:
                        process(yf,cf,dest,fields,args.mode,on_field=lambda count: reporter.show(count,0 if count==len(fields) else 1,force=count==1 or count==len(fields)))
                    finally:
                        reporter.finish()
            else:
                process_async(y,c,staged[0],fields,args.mode,args.io_block_fields,args.io_queue_blocks)
            if staged[0].stat().st_size!=y.stat().st_size: raise OSError('Output size mismatch')
            check_cancel(force=True)
            copy_chroma(c,staged[1],args.chroma_copy); shutil.copyfile(j,staged[2])
            check_cancel(force=True)
            print('Publishing output files...',file=sys.stderr,flush=True)
            published=[]
            try:
                for src,dst in zip(staged,targets):
                    try:
                        if os.name=='nt':
                            os.rename(src,dst); published.append(dst)
                            continue
                        os.link(src,dst); published.append(dst)
                    except FileExistsError: raise
                    except OSError:
                        # Exclusive copy fallback (e.g. exFAT, no hard links).
                        with dst.open('xb') as f:
                            published.append(dst)
                            with src.open('rb') as sf: shutil.copyfileobj(sf,f,1024*1024)
                    src.unlink()
            except BaseException:
                for p in published: p.unlink(missing_ok=True)
                raise
        print('Completed:'); print(*targets,sep='\n'); return 0
    except KeyboardInterrupt:
        print('\nCancelled.',file=sys.stderr); return 130
    except (OSError,ValueError,KeyError,TypeError,ImportError,RuntimeError) as e:
        print(f'Error: {e}',file=sys.stderr); return 1

if __name__=='__main__': sys.exit(main())
