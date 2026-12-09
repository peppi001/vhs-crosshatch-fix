//! Single-pass R4 phase-mode correction and preserved two-pass R3 reference.
use super::{valid_row,FieldMeta,Geometry,Options};
use crate::dsp::*;
use rayon::prelude::*;
use num_complex::Complex64 as C;
const R:Boundary=Boundary::Reflect;
use std::time::Instant;
// The NTSC inputs are bounded 16-bit samples and all intermediate
// amplitudes remain far inside the safe f64 squaring range.
#[inline]
fn amplitude(v:C,fast:bool)->f64{if fast{v.norm_sqr().sqrt()}else{v.norm()}}
fn amplitudes(a:&[C],fast:bool)->Vec<f64>{if fast{map(a,|v|v.norm_sqr().sqrt())}else{mag(a)}}
fn chroma(c:&[u16],s:Shape,fast:bool)->Vec<f64>{
    let a=map(c,|&v|v as f64-32767.0);
    blur(&amplitudes(&env(&a,&carrier(s.w,0.25),s,6.0,R),fast),s,1.2,5.0,R)
}
fn edges(a:&[f64],s:Shape)->Vec<f64>{
    let lo=blur(a,s,0.8,7.0,R);
    let mut delta=vec![0.0;s.len()];
    delta.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,dst)|{
        let row=&lo[r*s.w..(r+1)*s.w];
        let prev=(r+s.h-1)%s.h;
        let above=&lo[prev*s.w..(prev+1)*s.w];
        let mut left=row[s.w-1];
        for ((d,&v),&u) in dst.iter_mut().zip(row).zip(above){
            *d=(v-left).abs()+(v-u).abs();
            left=v;
        }
    });
    max_filter(&blur(&delta,s,1.0,2.0,R),s,1,4)
}
fn apply(y:&[u16],corr:&[f64],cg:&[f64],g:&Geometry,m:&FieldMeta,strength:f64)->Vec<u16>{
    let (top,bottom)=g.bounds();
    let mut out=y.to_vec();
    let w=g.width;
    let horizontal:Vec<_>=(g.x0..g.x1).map(|x|((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)).collect();
    out.par_chunks_mut(w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        let taper=((r-top).min(bottom-1-r) as f64/5.0).min(1.0);
        let c=&corr[r*w+g.x0..r*w+g.x1];
        let cg=&cg[r*w+g.x0..r*w+g.x1];
        for (((v,&weight),&cg),&c) in row[g.x0..g.x1].iter_mut().zip(&horizontal).zip(cg).zip(c){
            if weight!=0.0{*v=u16_round(*v as f64-strength*weight*cg*taper*c);}
        }
    });
    out
}
fn r2(y:&[u16],ch:&[f64],m:&FieldMeta,g:&Geometry,o:Options)->Vec<u16>{
    let s=g.shape();let a=real(y);
    let cg=map(ch,|v|smooth((v-2500.0)/6500.0));
    let edge=edges(&a,s);
    let eg=map(&edge,|v|(1.0/(1.0+(v/420.0).powi(2))).sqrt());
    let coherent=if o.ntsc_coherent==0.0 {None} else {Some(map(&max_filter(&edge,s,0,20),|v|1.0/(1.0+(v/250.0).powi(2))))};
    let hp=highpass(&a,s,14.0);
    let mut corr=vec![0.0;s.len()];
    let modes1=[(0.0,0.85,180.0),(0.25,0.85,65.0),(-0.25,0.85,65.0)];
    let modes2=[(0.5,0.99,80.0),(0.0,0.75,160.0)];
    for (h,sigma,modes) in [(1,17.0,&modes1[..]),(2,15.0,&modes2[..])] {
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=env(&hp,&carr,s,sigma,R);
        let mag=gaussian(&amplitudes(&q,o.fast_norm),s,2.2,true,R);
        for &(mode,gain,threshold) in modes {
            if mode==0.0&&o.ntsc_coherent==0.0{continue}
            let e=project(&q,s,mode);
            let edge_weight=if mode==0.0{coherent.as_ref().expect("enabled coherent mode")}else{&eg};
            corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
                let start=r*s.w;
                let es=&e[start..start+s.w];
                let mag=&mag[start..start+s.w];
                let edge=&edge_weight[start..start+s.w];
                for ((((v,&e),&mag),&edge),&phase) in row.iter_mut().zip(es).zip(mag).zip(edge).zip(&carr){
                    let amp=amplitude(e,o.fast_norm);
                    let mut w=smooth((amp/(mag+1e-6)-0.50)/0.35)*smooth((amp-threshold)/threshold);
                    w*=if mode==0.0{edge*o.ntsc_coherent}else{edge};
                    *v+=gain*w*(e*phase.conj()).re;
                }
            });
        }
    } apply(y,&corr,&cg,g,m,o.ntsc_strength)
}
#[cfg(test)]
pub(super) fn correct(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,o:Options)->Vec<u16>{
    correct_timed(y,c,m,g,o).0
}
pub(super) fn correct_timed(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,o:Options)->(Vec<u16>,[f64;3]){
    if o.ntsc_strength==0.0{return (y.to_vec(),[0.0;3])}
    let s=g.shape();
    let began=Instant::now();
    let ch=chroma(c,s,o.fast_norm);
    let chroma_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let base=r2(y,&ch,m,g,o);
    let r2_seconds=began.elapsed().as_secs_f64();
    if o.ntsc_residual==0.0{return (base,[chroma_seconds,r2_seconds,0.0])}
    let began=Instant::now();
    let a=real(&base);let cg=map(&ch,|v|smooth((v-1800.0)/4500.0));
    let eg=map(&edges(&a,s),|v|(1.0/(1.0+(v/650.0).powi(2))).sqrt());
    let hp=highpass(&a,s,14.0);let mut corr=vec![0.0;s.len()];
    let (top,bottom)=g.bounds();
    for (h,sigma,modes) in [(1,12.0,&[-0.25,0.25][..]),(2,11.0,&[0.5][..])] {
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=env(&hp,&carr,s,sigma,R);let q=zip(&q,&gaussian(&q,s,2.2,true,R),|a,b|*a-*b);
        let mag=gaussian(&amplitudes(&q,o.fast_norm),s,2.2,true,R);
        let es:Vec<Vec<C>>=modes.iter().map(|&mode|project(&q,s,mode)).collect();
        let energies:Vec<f64>=if modes.len()==2 {es.iter().map(|e|{
            let sum:f64=(top..bottom).map(|r|(g.x0..g.x1).map(|x|{let i=r*s.w+x;(amplitude(e[i],o.fast_norm)*cg[i]).powi(2)}).sum::<f64>()).sum();
            sum/((bottom-top)*(g.x1-g.x0)) as f64
        }).collect()} else {Vec::new()};
        for (k,e) in es.iter().enumerate(){
            let ratio=if modes.len()==2{smooth((energies[k]/(energies[1-k]+1e-6)-0.8)/0.8)}else{1.0};
            corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
                let start=r*s.w;
                let es=&e[start..start+s.w];
                let mag=&mag[start..start+s.w];
                let edge=&eg[start..start+s.w];
                for ((((v,&e),&mag),&edge),&phase) in row.iter_mut().zip(es).zip(mag).zip(edge).zip(&carr){
                    let amp=amplitude(e,o.fast_norm);
                    let w=smooth((amp/(mag+1e-6)-0.35)/0.40)*smooth((amp-22.0)/65.0)*ratio;
                    *v+=0.98*w*edge*(e*phase.conj()).re;
                }
            });
        }
    }
    let out=apply(&base,&corr,&cg,g,m,o.ntsc_strength*o.ntsc_residual);
    (out,[chroma_seconds,r2_seconds,began.elapsed().as_secs_f64()])
}

// R4: one analysis of the original luma, one envelope per harmonic,
// one projection per phase mode, and a single final subtraction.
// The strong and weak gates are blended as complementary attenuation,
// not as two full-strength estimates of the same interference.
pub(super) fn correct_r4(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,o:Options)->(Vec<u16>,[f64;3]){
    if o.ntsc_strength==0.0{return (y.to_vec(),[0.0;3])}
    let s=g.shape();
    let began=Instant::now();
    let ch=if o.fused_rows{
        let a=map(c,|&v|v as f64-32767.0);
        blur(&amplitudes(&env_fused(&a,&carrier(s.w,0.25),s,6.0,R),o.fast_norm),s,1.2,5.0,R)
    }else{chroma(c,s,o.fast_norm)};
    let chroma_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let a=real(y);
    let cg2=map(&ch,|v|smooth((v-2500.0)/6500.0));
    let cg3=map(&ch,|v|smooth((v-1800.0)/4500.0));
    let edge=edges(&a,s);
    let eg2=map(&edge,|v|(1.0/(1.0+(v/420.0).powi(2))).sqrt());
    let eg3=map(&edge,|v|(1.0/(1.0+(v/650.0).powi(2))).sqrt());
    let coherent=if o.ntsc_coherent==0.0{None}else{Some(map(&max_filter(&edge,s,0,20),|v|1.0/(1.0+(v/250.0).powi(2))))};
    let hp=if o.fused_rows{
        let mut low=gaussian(&a,s,14.0,false,R);
        low.par_iter_mut().with_min_len(parallel_min_len()).zip(a.par_iter()).for_each(|(v,&src)|*v=src-*v);
        low
    }else{highpass(&a,s,14.0)};
    let mut corr=vec![0.0;s.len()];
    let (top,bottom)=g.bounds();
    let modes1=[(0.25,0.85,65.0),(-0.25,0.85,65.0)];
    let modes2=[(0.5,0.99,80.0)];
    // Use the narrower horizontal envelopes from the R3 residual estimator.
    // They follow local changes in the interference more closely.
    for (h,sigma,modes,coherent_gain,coherent_threshold) in [
        (1,12.0,&modes1[..],0.85,180.0),
        (2,11.0,&modes2[..],0.75,160.0)
    ]{
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=if o.fused_rows{env_fused(&hp,&carr,s,sigma,R)}else{env(&hp,&carr,s,sigma,R)};
        let mag=gaussian(&amplitudes(&q,o.fast_norm),s,2.2,true,R);
        // Keep coherent texture out of the weak-mode confidence denominator.
        // Work in the shared envelope, never on a second corrected Y field.
        let baseline=gaussian(&q,s,2.2,true,R);
        let alternating=if o.fused_rows{
            let mut buf=baseline;
            buf.par_iter_mut().with_min_len(parallel_min_len()).zip(q.par_iter()).for_each(|(v,&src)|*v=src-*v);
            buf
        }else{zip(&q,&baseline,|a,b|*a-*b)};
        let weak_mag=gaussian(&amplitudes(&alternating,o.fast_norm),s,2.2,true,R);
        let es:Vec<Vec<C>>=modes.iter().map(|&(mode,_,_)|if o.fused_rows{project_fused(&alternating,s,mode)}else{project(&alternating,s,mode)}).collect();
        let energies:Vec<f64>=if modes.len()==2 && o.ntsc_residual>0.0 {
            es.iter().map(|e|{
                let sum:f64=(top..bottom).map(|r|(g.x0..g.x1).map(|x|{
                    let i=r*s.w+x;
                    (amplitude(e[i],o.fast_norm)*cg3[i]).powi(2)
                }).sum::<f64>()).sum();
                sum/((bottom-top)*(g.x1-g.x0)) as f64
            }).collect()
        }else{Vec::new()};
        for (k,e) in es.iter().enumerate(){
            let (_,gain,threshold)=modes[k];
            let ratio=if energies.len()==2{smooth((energies[k]/(energies[1-k]+1e-6)-0.8)/0.8)}else{1.0};
            corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
                if r<top||r>=bottom||!valid_row(m,r){return}
                let start=r*s.w;
                for x in g.x0..g.x1{
                    let i=start+x;
                    let amp=amplitude(e[i],o.fast_norm);
                    let purity=amp/(mag[i]+1e-6);
                    let strong=gain*cg2[i]*eg2[i]*smooth((purity-0.50)/0.35)*smooth((amp-threshold)/threshold);
                    let weak_purity=amp/(weak_mag[i]+1e-6);
                    let weak=0.98*cg3[i]*eg3[i]*smooth((weak_purity-0.35)/0.40)*smooth((amp-22.0)/65.0)*ratio*o.ntsc_residual;
                    // Cap each projected mode at a unit attenuation. The
                    // residual contribution acts only on the unremoved part
                    // of that mode, rather than subtracting it twice.
                    let weight=(strong+(1.0-strong)*weak).clamp(0.0,1.0);
                    row[x]+=weight*(e[i]*carr[x].conj()).re;
                }
            });
        }
        // Coherent (zero line-phase) correction is still opt-in. It has no
        // weak residual contribution, matching the old coherent policy.
        if let Some(ref coherent)=coherent{
            let e=if o.fused_rows{project_fused(&q,s,0.0)}else{project(&q,s,0.0)};
            corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
                if r<top||r>=bottom||!valid_row(m,r){return}
                let start=r*s.w;
                for x in g.x0..g.x1{
                    let i=start+x;
                    let amp=amplitude(e[i],o.fast_norm);
                    let w=coherent_gain*cg2[i]*coherent[i]*o.ntsc_coherent*
                        smooth((amp/(mag[i]+1e-6)-0.50)/0.35)*smooth((amp-coherent_threshold)/coherent_threshold);
                    row[x]+=w*(e[i]*carr[x].conj()).re;
                }
            });
        }
    }
    let analysis_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    // Chroma and edge gates have already been applied per mode. Preserve
    // the original active-area taper, dropout mask and ties-even rounding.
    let mut out=y.to_vec();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        let taper=((r-top).min(bottom-1-r) as f64/5.0).min(1.0);
        for x in g.x0..g.x1{
            let horizontal=((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0);
            if horizontal!=0.0{row[x]=u16_round(row[x] as f64-o.ntsc_strength*horizontal*taper*corr[r*s.w+x]);}
        }
    });
    (out,[chroma_seconds,analysis_seconds,began.elapsed().as_secs_f64()])
}

#[cfg(test)]
mod alpha4_reference {
use crate::{gate,FieldMeta,Geometry,Options};
use crate::dsp::*;
use rayon::prelude::*;
use num_complex::Complex64 as C;
const R:Boundary=Boundary::Reflect;
fn chroma(c:&[u16],s:Shape)->Vec<f64>{
    let a=map(c,|&v|v as f64-32767.0);
    blur(&mag(&env(&a,&carrier(s.w,0.25),s,6.0,R)),s,1.2,5.0,R)
}
fn edges(a:&[f64],s:Shape)->Vec<f64>{
    let lo=blur(a,s,0.8,7.0,R);
    let delta:Vec<_>=(0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|{
        let r=i/s.w;let x=i%s.w;
        (lo[i]-lo[r*s.w+(x+s.w-1)%s.w]).abs()+(lo[i]-lo[((r+s.h-1)%s.h)*s.w+x]).abs()
    }).collect();
    max_filter(&blur(&delta,s,1.0,2.0,R),s,1,4)
}
fn apply(y:&[u16],corr:&[f64],cg:&[f64],g:&Geometry,m:&FieldMeta,strength:f64)->Vec<u16>{
    let (top,bottom)=g.bounds();
    y.par_iter().with_min_len(parallel_min_len()).enumerate().map(|(i,&v)|{
        let r=i/g.width;let w=gate(g,m,i);
        if w==0.0{return v}
        let taper=((r-top).min(bottom-1-r) as f64/5.0).min(1.0);
        u16_round(v as f64-strength*w*cg[i]*taper*corr[i])
    }).collect()
}
fn r2(y:&[u16],ch:&[f64],m:&FieldMeta,g:&Geometry,o:Options)->Vec<u16>{
    let s=g.shape();let a=real(y);
    let cg=map(ch,|v|smooth((v-2500.0)/6500.0));
    let edge=edges(&a,s);
    let eg=map(&edge,|v|(1.0/(1.0+(v/420.0).powi(2))).sqrt());
    let coherent=if o.ntsc_coherent==0.0 {None} else {Some(map(&max_filter(&edge,s,0,20),|v|1.0/(1.0+(v/250.0).powi(2))))};
    let hp=highpass(&a,s,14.0);
    let mut corr=vec![0.0;s.len()];
    let modes1=[(0.0,0.85,180.0),(0.25,0.85,65.0),(-0.25,0.85,65.0)];
    let modes2=[(0.5,0.99,80.0),(0.0,0.75,160.0)];
    for (h,sigma,modes) in [(1,17.0,&modes1[..]),(2,15.0,&modes2[..])] {
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=env(&hp,&carr,s,sigma,R);
        let mag=gaussian(&mag(&q),s,2.2,true,R);
        for &(mode,gain,threshold) in modes {
            if mode==0.0&&o.ntsc_coherent==0.0{continue}
            let e=project(&q,s,mode);
            corr.par_iter_mut().with_min_len(parallel_min_len()).enumerate().for_each(|(i,v)|{
                let amp=e[i].norm();
                let mut w=smooth((amp/(mag[i]+1e-6)-0.50)/0.35)*smooth((amp-threshold)/threshold);
                w*=if mode==0.0{coherent.as_ref().expect("enabled coherent mode")[i]*o.ntsc_coherent}else{eg[i]};
                *v+=gain*w*(e[i]*carr[i%s.w].conj()).re;
            });
        }
    } apply(y,&corr,&cg,g,m,o.ntsc_strength)
}
pub(super) fn correct(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,o:Options)->Vec<u16>{
    if o.ntsc_strength==0.0{return y.to_vec()}
    let s=g.shape();let ch=chroma(c,s);let base=r2(y,&ch,m,g,o);
    if o.ntsc_residual==0.0{return base}
    let a=real(&base);let cg=map(&ch,|v|smooth((v-1800.0)/4500.0));
    let eg=map(&edges(&a,s),|v|(1.0/(1.0+(v/650.0).powi(2))).sqrt());
    let hp=highpass(&a,s,14.0);let mut corr=vec![0.0;s.len()];
    let (top,bottom)=g.bounds();
    for (h,sigma,modes) in [(1,12.0,&[-0.25,0.25][..]),(2,11.0,&[0.5][..])] {
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=env(&hp,&carr,s,sigma,R);let q=zip(&q,&gaussian(&q,s,2.2,true,R),|a,b|*a-*b);
        let mag=gaussian(&mag(&q),s,2.2,true,R);
        let es:Vec<Vec<C>>=modes.iter().map(|&mode|project(&q,s,mode)).collect();
        let energies:Vec<f64>=if modes.len()==2 {es.iter().map(|e|{
            let sum:f64=(top..bottom).map(|r|(g.x0..g.x1).map(|x|{let i=r*s.w+x;(e[i].norm()*cg[i]).powi(2)}).sum::<f64>()).sum();
            sum/((bottom-top)*(g.x1-g.x0)) as f64
        }).collect()} else {Vec::new()};
        for (k,e) in es.iter().enumerate(){
            let ratio=if modes.len()==2{smooth((energies[k]/(energies[1-k]+1e-6)-0.8)/0.8)}else{1.0};
            corr.par_iter_mut().with_min_len(parallel_min_len()).enumerate().for_each(|(i,v)|{
                let amp=e[i].norm();
                let w=smooth((amp/(mag[i]+1e-6)-0.35)/0.40)*smooth((amp-22.0)/65.0)*ratio;
                *v+=0.98*w*eg[i]*(e[i]*carr[i%s.w].conj()).re;
            });
        }
    }
    apply(&base,&corr,&cg,g,m,o.ntsc_strength*o.ntsc_residual)
}


}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::System;
    #[test]
    fn field_worker_is_bit_exact(){
        let g=Geometry{system:System::NTSC,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894};
        let y:Vec<_>=(0..g.samples()).map(|i|(28000+(i*71%3500)) as u16).collect();
        let c:Vec<_>=(0..g.samples()).map(|i|[43767,32767,21767,32767][i%4]).collect();
        let m=FieldMeta::default();
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for coherent in [0.0,0.5] {
            let o=Options{ntsc_coherent:coherent,..Options::default()};
            let expected=pool.install(||alpha4_reference::correct(&y,&c,&m,&g,o));
            assert_eq!(pool.install(||correct(&y,&c,&m,&g,o)),expected);
            let actual:Vec<_>=pool.install(||(0..2).into_par_iter().map(|_|field_worker(||correct(&y,&c,&m,&g,o))).collect());
            assert!(actual.iter().all(|v|v==&expected));
            let fft=pool.install(||with_fft_gaussian(true,||correct(&y,&c,&m,&g,o)));
            assert!(fft.iter().zip(&expected).all(|(&a,&b)|a.abs_diff(b)<=1));
            let fast=pool.install(||correct(&y,&c,&m,&g,Options{fast_norm:true,..o}));
            assert!(fast.iter().zip(&expected).all(|(&a,&b)|a.abs_diff(b)<=1));
            let combined=pool.install(||with_fft_gaussian(true,||correct(&y,&c,&m,&g,Options{fast_norm:true,..o})));
            assert!(combined.iter().zip(&expected).all(|(&a,&b)|a.abs_diff(b)<=1));
            for fft in [false,true]{
                let symmetric=pool.install(||with_symmetric_fir(true,||with_fft_gaussian(fft,||correct(&y,&c,&m,&g,Options{fast_norm:true,..o}))));
                assert!(symmetric.iter().zip(&expected).all(|(&a,&b)|a.abs_diff(b)<=1));
            }
        }
    }
}
