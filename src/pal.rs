//! PAL Detail and the double-precision adaptive pass of PAL Extreme.
use super::{valid_row,FieldMeta,Geometry};
use crate::dsp::*;
use num_complex::Complex64 as C;
type Real=f64;
use rayon::prelude::*;
use std::time::Instant;
#[inline]
fn magnitude(v:C)->Real{v.norm_sqr().sqrt()}
const FS:f64=17.734375;
const R:Boundary=Boundary::Reflect;
const N:Boundary=Boundary::Nearest;
const SOS:[[[Real;5];3];3]=[
[[0.0015101182233910517,0.0030202364467821034,0.0015101182233910517,-1.6181231205051385,0.7783429385944722],[1.0,0.0,-1.0,-1.5856523720801845,0.8590084523609527],[1.0,-2.0,1.0,-1.8054364315324796,0.9096105782122478]],
[[0.0015101182233910493,0.0030202364467820987,0.0015101182233910493,-1.1299622185723825,0.7783429385944725],[1.0,0.0,-1.0,-1.0207312784051608,0.8743533759820661],[1.0,-2.0,1.0,-1.3473222889339775,0.8936468898100084]],
[[0.0015101182233910498,0.0030202364467820995,0.0015101182233910498,-0.4224039442568371,0.7783429385944722],[1.0,0.0,-1.0,-0.24507628040610568,0.8810785970499448],[1.0,-2.0,1.0,-0.6401525800059648,0.8868257357033061]]];
const ZI:[[[Real;2];3];3]=[
[[0.036191041131291415,-0.02783431293715098],[-0.03770115935468247,-0.037701159354682455],[0.0,0.0]],
[[0.007806125623832542,-0.005741114389319634],[-0.009316243847223592,-0.009316243847223592],[0.0,0.0]],
[[0.002944708224398306,-0.0019572644849096916],[-0.004454826447789355,-0.004454826447789357],[0.0,0.0]]];
#[cfg(test)]
fn sos_row(row:&[Real],h:usize,v:&mut Vec<Real>){
    let edge=21;
    v.clear();
    for j in (1..=edge).rev(){v.push(2.0*row[0]-row[j]);}
    v.extend_from_slice(row);
    for j in 1..=edge{v.push(2.0*row[row.len()-1]-row[row.len()-1-j]);}
    for _ in 0..2 {
        let start=v[0];let mut z=ZI[h];for a in &mut z{a[0]*=start;a[1]*=start;}
        for a in v.iter_mut(){
            for (p,state) in SOS[h].iter().zip(&mut z){
                let y=p[0]**a+state[0];state[0]=p[1]**a-p[3]*y+state[1];state[1]=p[2]**a-p[4]*y;*a=y;
            }
        }
        v.reverse();
    }
}
fn phase_rows(ch:&[Real],m:&FieldMeta,g:&Geometry,threshold:Real)->Vec<bool>{
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let mut needed=vec![false;s.h];
    for r in top..bottom{
        if !valid_row(m,r){continue}
        if !ch[r*s.w+g.x0+1..r*s.w+g.x1].iter().any(|&v|v>threshold){continue}
        for delta in -6isize..=6{
            let y=index(r as isize+delta,s.h,R);
            needed[y]=true;
            needed[(y+2)%s.h]=true;
            needed[(y+s.h-2)%s.h]=true;
        }
    }
    needed
}
fn masked_envelope(mut out:Vec<C>,input:&[u16],s:Shape,cycles:f64,sigma:Real,needed:&[bool])->Vec<C>{
    let carr=carrier(s.w,cycles);
    let filter=ComplexRowFilter::new(s.w,sigma,R);
    out.resize(s.len(),C::default());
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate()
        .for_each_init(||(vec![C::default();s.w],filter.scratch()),|(row,scratch),(r,dst)|{
            if !needed[r]{dst.fill(C::default());return}
            for ((v,&a),&c) in row.iter_mut().zip(&input[r*s.w..(r+1)*s.w]).zip(&carr){*v=c*(a as Real);}
            filter.apply(row,dst,scratch);
            for v in dst{*v=*v*2.0;}
        });
    out
}
// Compute the original geometric gate once per column and validity once
// per row. The multiplication order is identical to the scalar reference.
fn weights_rows(mut out:Vec<Real>,ch:&[Real],amp:&[Real],m:&FieldMeta,g:&Geometry,ct:Real,cs:Real,at:Real,as_:Real)->Vec<Real>{
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let taper:Vec<Real>=(g.x0..g.x1).map(|x|
        ((x-g.x0) as Real/12.0).min(1.0)*((g.x1-x) as Real/12.0).min(1.0)
    ).collect();
    out.resize(s.len(),0.0);out.fill(0.0);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate()
        .skip(top).take(bottom-top).for_each(|(r,dst)|{
            if !valid_row(m,r){return}
            let start=r*s.w+g.x0;
            let end=r*s.w+g.x1;
            for (((v,&c),&a),&t) in dst[g.x0..g.x1].iter_mut().zip(&ch[start..end]).zip(&amp[start..end]).zip(&taper){
                *v=t*((c-ct)/cs).clamp(0.0,1.0)*((a-at)/as_).clamp(0.0,1.0);
            }
        });
    out
}
// Generate the line-mode amplitude and normalized phase together.
// The same magnitude feeds the Gaussian amplitude estimate and the
// phase denominator; no reciprocal multiplication or FMA is introduced.
fn phase_and_unit(mut amp:Vec<Real>,mut unit:Vec<C>,a:&[C],s:Shape)->(Vec<Real>,Vec<C>){
    amp.resize(s.len(),0.0);unit.resize(s.len(),C::default());
    amp.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).zip(unit.par_chunks_mut(s.w)).enumerate().for_each(|(r,(dst,phase))|{
        let center=&a[r*s.w..(r+1)*s.w];
        let f=(r+2)%s.h;let b=(r+s.h-2)%s.h;
        let forward=&a[f*s.w..(f+1)*s.w];
        let back=&a[b*s.w..(b+1)*s.w];
        for ((((v,u),&q),&f),&b) in dst.iter_mut().zip(phase).zip(center).zip(forward).zip(back){
            let q=(q*2.0-f-b)*0.25;
            *v=magnitude(q);
            *u=q/(*v+1e-6);
        }
    });
    (amp,unit)
}
// Finite Gaussian filtering with reflected boundaries.
 // Pack two real amplitude rows to avoid a separate complex transform
 // for each real row; the vertical FIR retains its original tap order.
fn analysis_blur_packed(mut out:Vec<Real>,tmp:&mut Vec<Real>,a:&[Real],s:Shape,sy:Real,sx:Real)->Vec<Real>{
    *tmp=gaussian(a,s,sy,true,R);
    let a=&*tmp;
    let filter=ComplexRowFilter::new_fft(s.w,sx,R);
    out.resize(s.len(),0.0);
    out.par_chunks_mut(2*s.w).with_min_len(parallel_min_len().max(4)).zip(a.par_chunks(2*s.w))
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],filter.scratch()),|(input,output,scratch),(dst,src)|{
            let (a,b)=src.split_at(s.w);
            for (x,v) in input.iter_mut().enumerate(){*v=C::new(a[x],b.get(x).copied().unwrap_or(0.0));}
            filter.apply(input,output,scratch);
            let (a,b)=dst.split_at_mut(s.w);
            for (v,z) in a.iter_mut().zip(output.iter()){*v=z.re;}
            for (v,z) in b.iter_mut().zip(output.iter()){*v=z.im;}
        });
    out
}
// Fuse chroma modulation, horizontal filtering and magnitude in a
// row-local loop; avoid a full-field complex chroma intermediate.
fn chroma_magnitude_rows(mut out:Vec<Real>,c:&[u16],s:Shape)->Vec<Real>{
    let carr=carrier(s.w,0.25);
    let filter=ComplexRowFilter::new_fft(s.w,6.0,R);
    out.resize(s.len(),0.0);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).zip(c.par_chunks(s.w))
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],filter.scratch()),
            |(row,e,scratch),(dst,src)|{
                for ((v,&a),&c) in row.iter_mut().zip(src).zip(&carr){*v=c*(a as Real);}
                filter.apply(row,e,scratch);
                for (v,&q) in dst.iter_mut().zip(e.iter()){*v=magnitude(q*2.0);}
            });
    out
}
// V4 always runs in double precision, including both SOS passes.
// Phase is measured on the original Y, but prediction uses rounded V3.
#[derive(Default)]
pub(super) struct AdaptiveScratch {
    raw:Vec<f64>,tmp:Vec<f64>,ch:Vec<f64>,amp:Vec<f64>,gate:Vec<f64>,
    envelope:Vec<C>,unit:Vec<C>,
}

// Each harmonic has independent feedback. Interleave the three recurrences
// without changing the order of the sections or the arithmetic in a lane.
fn sos_three(buf:&mut [[f64;3]]){
    let last=buf.len()-22;
    for j in 1..=21{
        for h in 0..3{
            buf[21-j][h]=2.0*buf[21][h]-buf[21+j][h];
            buf[last+j][h]=2.0*buf[last][h]-buf[last-j][h];
        }
    }
    for pass in 0..2{
        let mut state=ZI;
        let start=buf[if pass==0{0}else{buf.len()-1}];
        for h in 0..3{
            for z in &mut state[h]{z[0]*=start[h];z[1]*=start[h];}
        }
        let mut step=|a:&mut [f64;3]|{
            for section in 0..3{
                for h in 0..3{
                    let p=&SOS[h][section];
                    let z=&mut state[h][section];
                    let x=a[h];
                    let y=p[0]*x+z[0];
                    z[0]=p[1]*x-p[3]*y+z[1];
                    z[1]=p[2]*x-p[4]*y;
                    a[h]=y;
                }
            }
        };
        if pass==0{buf.iter_mut().for_each(&mut step);}else{buf.iter_mut().rev().for_each(&mut step);}
    }
}

pub(super) fn adaptive_pass(y:&[u16],c:&[u16],v:&mut [u16],m:&FieldMeta,g:&Geometry,w:&mut AdaptiveScratch){
    use std::mem::take;
    let s=g.shape();
    w.raw=chroma_magnitude_rows(take(&mut w.raw),c,s);
    w.ch=analysis_blur_packed(take(&mut w.ch),&mut w.tmp,&w.raw,s,1.2,5.0);
    let needed=phase_rows(&w.ch,m,g,3500.0);
    if !needed.iter().any(|&v|v){return}
    w.envelope=masked_envelope(take(&mut w.envelope),y,s,1.254/FS,9.0,&needed);
    (w.raw,w.unit)=phase_and_unit(take(&mut w.raw),take(&mut w.unit),&w.envelope,s);
    w.amp=analysis_blur_packed(take(&mut w.amp),&mut w.tmp,&w.raw,s,1.4,6.0);
    w.gate=weights_rows(take(&mut w.gate),&w.ch,&w.amp,m,g,3500.0,8500.0,850.0,2300.0);
    let (gate,unit)=(&w.gate,&w.unit);
    let bands=[(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)];
    let ac=bands.map(|(h,_,_)|carrier(s.w,h as f64*1.254/FS));
    let filters=bands.map(|(_,sigma,_)|ComplexRowFilter::new_fft(s.w,sigma,R));
    v.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(5)).enumerate().for_each_init(||{
        let scratch:[ComplexRowScratch;3]=std::array::from_fn(|i|filters[i].scratch());
        (vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
         vec![[0.0;3];s.w+42],scratch)
    },|(input,env,refs,buf,scratch),(r,row)|{
        let start=r*s.w;
        let pg=&gate[start..start+s.w];
        if pg.iter().all(|&v|v==0.0){return}

        for (h,&(order,_,_)) in bands.iter().enumerate(){
            for x in 0..s.w{
                refs[x]=ac[h][x].conj()*unit[start+x].powu(order);
                input[x]=refs[x].conj()*row[x] as f64;
            }
            filters[h].apply(input,env,&mut scratch[h]);
            for x in 0..s.w{buf[21+x][h]=(env[x]*refs[x]).re*2.0;}
        }
        sos_three(buf);
        for x in g.x0..g.x1{
            let mut total=0.0;
            for h in 0..3{total+=bands[h].2*pg[x]*buf[21+x][h];}
            row[x]=u16_round(row[x] as f64-total);
        }
    });
}

/// Detail-preserving PAL profile: only the fundamental and its two line-phase orientations.
pub(super) fn correct_detail(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry)->(Vec<u16>,[f64;3]){
    let s=g.shape();
    let began=Instant::now();
    let ch=analysis_blur_packed(Vec::new(),&mut Vec::new(),&chroma_magnitude_rows(Vec::new(),c,s),s,1.2,5.0);
    let analysis=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let crop=Shape{h:286,w:g.x1-g.x0};
    let mut a=Vec::with_capacity(crop.len());
    for r in 24..310{a.extend(y[r*s.w+g.x0..r*s.w+g.x1].iter().map(|&v|v as f64));}
    let residual=pal_detail_notch(&a,crop,FS);
    let notch=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let mut out=y.to_vec();
    for yy in 0..crop.h{
        let r=yy+24;
        if !valid_row(m,r){continue}
        for x in 0..crop.w{
            let i=yy*crop.w+x;
            let dst=r*s.w+g.x0+x;
            let fade=(yy.min(crop.h-1-yy) as f64/6.0).min(1.0)*(x.min(crop.w-1-x) as f64/12.0).min(1.0);
            let gate=smooth((ch[dst]-300.0)/1500.0)*fade;
            out[dst]=u16_round(a[i]-gate*residual[i]);
        }
    }
    (out,[analysis,notch,began.elapsed().as_secs_f64()])
}
#[cfg(test)]
mod exact_speed_tests {
    use super::*;
    #[test]
    fn interleaved_sos_matches_independent_passes(){
        let mut rows=vec![[0.0;3];1135+42];
        for (i,row) in rows[21..1156].iter_mut().enumerate(){
            for h in 0..3{row[h]=((i*97+h*431)%997) as f64-498.0;}
        }
        let original=rows.clone();
        sos_three(&mut rows);
        for h in 0..3{
            let input:Vec<_>=original[21..1156].iter().map(|r|r[h]).collect();
            let mut reference=Vec::new();
            sos_row(&input,h,&mut reference);
            for (r,&v) in rows.iter().zip(&reference){assert_eq!(r[h].to_bits(),v.to_bits());}
        }
    }
}
