//! PAL V5: FFT notch, horizontal harmonic subtraction, phase-tracked IIR,
//! and same-parity temporal correction. Coefficients from the accepted V5.
use super::{gate,valid_row,FieldMeta,Geometry};
use crate::dsp::*;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::time::Instant;
const FS:f64=17.734375;
const R:Boundary=Boundary::Reflect;
const N:Boundary=Boundary::Nearest;
const SOS:[[[f64;5];3];3]=[
[[0.0015101182233910517,0.0030202364467821034,0.0015101182233910517,-1.6181231205051385,0.7783429385944722],[1.0,0.0,-1.0,-1.5856523720801845,0.8590084523609527],[1.0,-2.0,1.0,-1.8054364315324796,0.9096105782122478]],
[[0.0015101182233910493,0.0030202364467820987,0.0015101182233910493,-1.1299622185723825,0.7783429385944725],[1.0,0.0,-1.0,-1.0207312784051608,0.8743533759820661],[1.0,-2.0,1.0,-1.3473222889339775,0.8936468898100084]],
[[0.0015101182233910498,0.0030202364467820995,0.0015101182233910498,-0.4224039442568371,0.7783429385944722],[1.0,0.0,-1.0,-0.24507628040610568,0.8810785970499448],[1.0,-2.0,1.0,-0.6401525800059648,0.8868257357033061]]];
const ZI:[[[f64;2];3];3]=[
[[0.036191041131291415,-0.02783431293715098],[-0.03770115935468247,-0.037701159354682455],[0.0,0.0]],
[[0.007806125623832542,-0.005741114389319634],[-0.009316243847223592,-0.009316243847223592],[0.0,0.0]],
[[0.002944708224398306,-0.0019572644849096916],[-0.004454826447789355,-0.004454826447789357],[0.0,0.0]]];
fn sos_row(row:&[f64],h:usize,v:&mut Vec<f64>){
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
fn sos(a:&[f64],s:Shape,h:usize)->Vec<f64>{
    let mut out=vec![0.0;s.len()];
    let edge=21;
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w).with_min_len(parallel_min_len()))
        .for_each_init(||Vec::with_capacity(s.w+2*edge),|v,(dst,row)|{
            sos_row(row,h,v);
            dst.copy_from_slice(&v[edge..edge+s.w]);
        });out
}
// Fuse the harmonic reference, demodulation, Gaussian, reconstruction and
// zero-phase SOS into row-local scratch. Preserve all horizontal context
// (including the inactive video interval) for every nonzero gate row.
fn v4_harmonic_rows(z:&[f64],unit:&[C],gate:&[f64],corr:&mut[f64],s:Shape,h:usize,sigma:f64,k:f64){
    let carr=carrier(s.w,h as f64*1.254/FS);
    let filter=ComplexRowFilter::new(s.w,sigma,R);
    corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate()
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],vec![0.0;s.w],Vec::with_capacity(s.w+42),filter.scratch()),
            |(refs,demod,coeff,pred,sos_buf,scratch),(r,dst)|{
                let start=r*s.w;
                let gates=&gate[start..start+s.w];
                // Finite 16-bit input and stable filters imply finite
                // predictions. Zero gate means no correction on this row.
                if gates.iter().all(|&v|v==0.0){return}
                let units=&unit[start..start+s.w];
                let signal=&z[start..start+s.w];
                for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(demod.iter_mut()).zip(units).zip(&carr).zip(signal){
                    *reference=phase.conj()*u.powu(h as u32);
                    *d=reference.conj()*a;
                }
                filter.apply(demod,coeff,scratch);
                for ((v,&a),&b) in pred.iter_mut().zip(coeff.iter()).zip(refs.iter()){
                    *v=(a*b).re*2.0;
                }
                sos_row(pred,h-1,sos_buf);
                for ((v,&g),&p) in dst.iter_mut().zip(gates).zip(&sos_buf[21..21+s.w]){
                    *v+=k*g*p;
                }
            });
}
// Each SIMD lane owns a separate row and all three independent SOS
// states. No fused multiply-add: keep the original scalar operation order.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx")]
unsafe fn sos_four_avx(v:&mut[[f64;4]],h:usize){
    use std::arch::x86_64::*;
    let p=SOS[h].map(|s|s.map(|x|_mm256_set1_pd(x)));
    for reverse in [false,true]{
        let first=if reverse{v.len()-1}else{0};
        let start=_mm256_loadu_pd(v[first].as_ptr());
        let mut state=ZI[h].map(|z|z.map(|x|_mm256_mul_pd(_mm256_set1_pd(x),start)));
        for j in 0..v.len(){
            let i=if reverse{v.len()-1-j}else{j};
            let mut a=_mm256_loadu_pd(v[i].as_ptr());
            for n in 0..3{
                let c=&p[n];let z=&mut state[n];
                let y=_mm256_add_pd(_mm256_mul_pd(c[0],a),z[0]);
                z[0]=_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(c[1],a),_mm256_mul_pd(c[3],y)),z[1]);
                z[1]=_mm256_sub_pd(_mm256_mul_pd(c[2],a),_mm256_mul_pd(c[4],y));
                a=y;
            }
            _mm256_storeu_pd(v[i].as_mut_ptr(),a);
        }
    }
}
fn avx_sos_available()->bool{
    #[cfg(target_arch="x86_64")]
    {std::arch::is_x86_feature_detected!("avx")}
    #[cfg(not(target_arch="x86_64"))]
    {false}
}
fn v4_harmonic_simd(z:&[f64],unit:&[C],gate:&[f64],corr:&mut[f64],s:Shape,h:usize,sigma:f64,k:f64){
    if !avx_sos_available(){
        v4_harmonic_rows(z,unit,gate,corr,s,h,sigma,k);
        return;
    }
    #[cfg(target_arch="x86_64")]
    {
        let carr=carrier(s.w,h as f64*1.254/FS);
        let filter=ComplexRowFilter::new(s.w,sigma,R);
        let edge=21;
        corr.par_chunks_mut(s.w*4).with_min_len(parallel_min_len()).enumerate()
            .for_each_init(||(
                vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
                vec![0.0;s.w],vec![[0.0;4];s.w+2*edge],filter.scratch()
            ),|(refs,demod,coeff,pred,packed,scratch),(group,dst)|{
                packed.fill([0.0;4]);
                let mut active=[false;4];
                for lane in 0..dst.len()/s.w{
                    let start=(group*4+lane)*s.w;
                    let gates=&gate[start..start+s.w];
                    if gates.iter().all(|&v|v==0.0){continue}
                    active[lane]=true;
                    let units=&unit[start..start+s.w];
                    let signal=&z[start..start+s.w];
                    for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(demod.iter_mut()).zip(units).zip(&carr).zip(signal){
                        *reference=phase.conj()*u.powu(h as u32);
                        *d=reference.conj()*a;
                    }
                    filter.apply(demod,coeff,scratch);
                    for ((v,&a),&b) in pred.iter_mut().zip(coeff.iter()).zip(refs.iter()){
                        *v=(a*b).re*2.0;
                    }
                    for j in 0..edge{packed[j][lane]=2.0*pred[0]-pred[edge-j];}
                    for x in 0..s.w{packed[edge+x][lane]=pred[x];}
                    for j in 1..=edge{packed[edge+s.w+j-1][lane]=2.0*pred[s.w-1]-pred[s.w-1-j];}
                }
                if !active.iter().any(|&v|v){return}
                // Runtime AVX detection above; each unaligned load/store
                // accesses one initialized four-f64 array.
                unsafe{sos_four_avx(packed,h-1);}
                for (lane,row) in dst.chunks_mut(s.w).enumerate(){
                    if !active[lane]{continue}
                    let start=(group*4+lane)*s.w;
                    for (x,v) in row.iter_mut().enumerate(){*v+=k*gate[start+x]*packed[edge+x][lane];}
                }
            });
    }
}
// Three independent harmonics of the same row occupy three AVX lanes.
// Each lane retains its own original SOS coefficients and initial state.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx")]
unsafe fn sos_harmonics_avx(v:&mut[[f64;4]]){
    use std::arch::x86_64::*;
    let p:[[__m256d;5];3]=std::array::from_fn(|section|
        std::array::from_fn(|k|_mm256_setr_pd(SOS[0][section][k],SOS[1][section][k],SOS[2][section][k],0.0)));
    let zi:[[__m256d;2];3]=std::array::from_fn(|section|
        std::array::from_fn(|k|_mm256_setr_pd(ZI[0][section][k],ZI[1][section][k],ZI[2][section][k],0.0)));
    for reverse in [false,true]{
        let first=if reverse{v.len()-1}else{0};
        let start=_mm256_loadu_pd(v[first].as_ptr());
        let mut state=zi.map(|z|z.map(|x|_mm256_mul_pd(x,start)));
        for j in 0..v.len(){
            let i=if reverse{v.len()-1-j}else{j};
            let mut a=_mm256_loadu_pd(v[i].as_ptr());
            for n in 0..3{
                let c=&p[n];let z=&mut state[n];
                let y=_mm256_add_pd(_mm256_mul_pd(c[0],a),z[0]);
                z[0]=_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(c[1],a),_mm256_mul_pd(c[3],y)),z[1]);
                z[1]=_mm256_sub_pd(_mm256_mul_pd(c[2],a),_mm256_mul_pd(c[4],y));
                a=y;
            }
            _mm256_storeu_pd(v[i].as_mut_ptr(),a);
        }
    }
}
fn v4_harmonics_rows(z:&[f64],unit:&[C],gate:&[f64],corr:&mut[f64],s:Shape){
    let harmonics=[(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)];
    if !avx_sos_available(){
        for (h,sigma,k) in harmonics{v4_harmonic_rows(z,unit,gate,corr,s,h,sigma,k);}
        return
    }
    #[cfg(target_arch="x86_64")]
    {
        let carr=harmonics.map(|(h,_,_)|carrier(s.w,h as f64*1.254/FS));
        let filters=harmonics.map(|(_,sigma,_)|ComplexRowFilter::new(s.w,sigma,R));
        let edge=21;
        corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate()
            .for_each_init(||{
                let scratch:[ComplexRowScratch;3]=std::array::from_fn(|h|filters[h].scratch());
                (vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
                 vec![0.0;s.w],vec![[0.0;4];s.w+2*edge],scratch)
            },|(refs,demod,coeff,pred,packed,scratch),(r,dst)|{
                let start=r*s.w;
                let gates=&gate[start..start+s.w];
                if gates.iter().all(|&v|v==0.0){return}
                let units=&unit[start..start+s.w];
                let signal=&z[start..start+s.w];
                for lane in 0..3{
                    let (h,_,_)=harmonics[lane];
                    for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(demod.iter_mut()).zip(units).zip(&carr[lane]).zip(signal){
                        *reference=phase.conj()*u.powu(h as u32);
                        *d=reference.conj()*a;
                    }
                    filters[lane].apply(demod,coeff,&mut scratch[lane]);
                    for ((v,&a),&b) in pred.iter_mut().zip(coeff.iter()).zip(refs.iter()){
                        *v=(a*b).re*2.0;
                    }
                    for j in 0..edge{packed[j][lane]=2.0*pred[0]-pred[edge-j];}
                    for x in 0..s.w{packed[edge+x][lane]=pred[x];}
                    for j in 1..=edge{packed[edge+s.w+j-1][lane]=2.0*pred[s.w-1]-pred[s.w-1-j];}
                }
                // Fourth lane stays zero. All three active lanes are
                // overwritten above, including the reflected halo.
                unsafe{sos_harmonics_avx(packed);}
                for ((v,&g),p) in dst.iter_mut().zip(gates).zip(&packed[edge..edge+s.w]){
                    // Preserve the original harmonic accumulation order.
                    *v+=harmonics[0].2*g*p[0];
                    *v+=harmonics[1].2*g*p[1];
                    *v+=harmonics[2].2*g*p[2];
                }
            });
    }
}
fn v2(y:&[u16],c:&[u16],g:&Geometry,half_notch:bool,fast:bool,packed_notch:bool)->Vec<u16>{
    let s=Shape{h:286,w:g.x1-g.x0};
    let crop=|a:&[u16],offset:f64|->Vec<f64>{(0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|a[(24+i/s.w)*g.width+g.x0+i%s.w] as f64-offset).collect()};
    let a=crop(y,0.0);let ch=crop(c,32767.0);
    let amp=blur(&hilbert_mag(&ch,s,fast),s,1.2,9.0,R);
    let q=if packed_notch{pal_notch_packed(&a,s,FS)}else if half_notch{pal_notch_half(&a,s,FS)}else{pal_notch(&a,s,FS)};
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).with_min_len(parallel_min_len()).enumerate().skip(24).take(s.h).for_each(|(r,row)|{
        let yy=r-24;
        for x in 0..s.w {
            let i=yy*s.w+x;let fade=(yy.min(s.h-1-yy) as f64/6.0).min(1.0)*(x.min(s.w-1-x) as f64/12.0).min(1.0);
            row[g.x0+x]=u16_round(a[i]-q[i]*smooth((amp[i]-1000.0)/3000.0)*fade);
        }
    });out
}
// PAL geometry is fixed by Corrector::new. Cache the exact original V3
// taper, including the same vertical-then-horizontal FIR arithmetic.
fn v3_taper(g:&Geometry)->&'static [f64]{
    static TAPER:std::sync::OnceLock<Vec<f64>>=std::sync::OnceLock::new();
    TAPER.get_or_init(||field_worker(||{
        let s=g.shape();
        let mask:Vec<f64>=(0..s.len()).map(|i|if (22..285).contains(&(i/s.w))&&(g.x0..g.x1).contains(&(i%s.w)){1.0}else{0.0}).collect();
        blur(&mask,s,1.2,3.0,N)
    })).as_slice()
}
#[inline]
fn magnitude(v:C,fast:bool)->f64{
    if fast{v.norm_sqr().sqrt()}else{v.norm()}
}
fn magnitudes(a:&[C],fast:bool)->Vec<f64>{
    if fast{map(a,|v|v.norm_sqr().sqrt())}else{mag(a)}
}
fn v3_rows(v:&[u16],ch:&[f64],g:&Geometry,fast:bool)->Vec<u16>{
    let s=g.shape();
    let harmonics=[(1.26,13.0,0.87,300.0),(2.51,9.0,0.97,220.0),(0.627,19.0,0.35,300.0)];
    let carriers=harmonics.map(|(f,_,_,_)|carrier(s.w,f/FS));
    let filters=harmonics.map(|(_,sigma,_,_)|ComplexRowFilter::new(s.w,sigma,N));
    let taper=v3_taper(g);
    let mut out=v.to_vec();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().skip(22).take(285-22)
        .for_each_init(||{
            let scratch:[ComplexRowScratch;3]=std::array::from_fn(|h|filters[h].scratch());
            (vec![C::default();s.w],vec![C::default();s.w],vec![0.0;s.w],vec![0.0;s.w],scratch)
        },|(modulated,e,corr,gates,scratch),(r,row)|{
            let start=r*s.w;
            for x in g.x0..g.x1{gates[x]=smooth((2.0*ch[start+x]-1500.0)/5500.0);}
            if gates[g.x0..g.x1].iter().all(|&x|x==0.0){return}
            corr.fill(0.0);
            let input=&v[start..start+s.w];
            for h in 0..3{
                let (_,_,k,th)=harmonics[h];
                let carr=&carriers[h];
                // Preserve the full horizontal context for each envelope.
                for ((d,&a),&phase) in modulated.iter_mut().zip(input).zip(carr){*d=phase*(a as f64);}
                filters[h].apply(modulated,e,&mut scratch[h]);
                for x in g.x0..g.x1{
                    let q=e[x]*2.0;
                    corr[x]+=(q*carr[x].conj()).re*gates[x]*((magnitude(q,fast)-th)/(th*2.0)).clamp(0.0,1.0)*k;
                }
            }
            for x in g.x0..g.x1{
                row[x]=u16_round(input[x] as f64-0.85*corr[x]*taper[start+x]*1.0);
            }
        });
    out
}
fn v3(v:&[u16],c:&[u16],g:&Geometry,fused:bool,fused_v3:bool,fast:bool,shared_chroma:Option<&[f64]>)->Vec<u16>{
    let s=g.shape();
    // The V4 envelope has a factor of two that the V3 demodulation
    // does not. Keep V3 thresholds and the original correction formula.
    // The smoothing and boundary treatment differ, so this is experimental.
    let ch=if let Some(chrom)=shared_chroma{
        map(chrom,|v|*v*0.5)
    }else{
        let a=map(c,|&v|v as f64-32767.0);
        magnitudes(&blur(&modulate(&a,&carrier(s.w,0.25),s),s,1.0,10.0,N),fast)
    };
    if fused_v3{return v3_rows(v,&ch,g,fast)}
    let z=real(v);let mut corr=vec![0.0;s.len()];
    for (f,sigma,k,th) in [(1.26,13.0,0.87,300.0),(2.51,9.0,0.97,220.0),(0.627,19.0,0.35,300.0)]{
        let carr=carrier(s.w,f/FS);let e=envelope(&z,&carr,s,sigma,N,fused);
        corr.par_iter_mut().with_min_len(parallel_min_len()).enumerate().for_each(|(i,a)|*a+=(e[i]*carr[i%s.w].conj()).re*smooth((2.0*ch[i]-1500.0)/5500.0)*((magnitude(e[i],fast)-th)/(th*2.0)).clamp(0.0,1.0)*k);
    }
    let mask:Vec<f64>=(0..s.len()).map(|i|if (22..285).contains(&(i/s.w))&&(g.x0..g.x1).contains(&(i%s.w)){1.0}else{0.0}).collect();
    let taper=blur(&mask,s,1.2,3.0,N);
    (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|u16_round(z[i]-0.85*corr[i]*taper[i]*mask[i])).collect()
}
// A row can receive a nonzero correction only if its geometric/dropout
// gate and its chroma confidence are nonzero. Expand by the exact
// vertical amplitude FIR radius (round(4*1.4)=6) and the circular
// line-mode lag (+/-2). Full horizontal rows retain their original halo.
fn phase_rows(ch:&[f64],m:&FieldMeta,g:&Geometry,threshold:f64)->Vec<bool>{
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
fn masked_envelope(input:&[u16],s:Shape,cycles:f64,sigma:f64,needed:&[bool])->Vec<C>{
    let carr=carrier(s.w,cycles);
    let filter=ComplexRowFilter::new(s.w,sigma,R);
    let mut out=vec![C::default();s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate()
        .for_each_init(||(vec![C::default();s.w],filter.scratch()),|(row,scratch),(r,dst)|{
            if !needed[r]{return}
            for ((v,&a),&c) in row.iter_mut().zip(&input[r*s.w..(r+1)*s.w]).zip(&carr){*v=c*(a as f64);}
            filter.apply(row,dst,scratch);
            for v in dst{*v=*v*2.0;}
        });
    out
}
// Compute the original geometric gate once per column and validity once
// per row. The multiplication order is identical to the scalar reference.
fn weights_rows(ch:&[f64],amp:&[f64],m:&FieldMeta,g:&Geometry,ct:f64,cs:f64,at:f64,as_:f64)->Vec<f64>{
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let taper:Vec<f64>=(g.x0..g.x1).map(|x|
        ((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)
    ).collect();
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate()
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
fn phase_and_unit(a:&[C],s:Shape,fast:bool)->(Vec<f64>,Vec<C>){
    let mut amp=vec![0.0;s.len()];
    let mut unit=vec![C::default();s.len()];
    amp.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(unit.par_chunks_mut(s.w)).enumerate().for_each(|(r,(dst,phase))|{
        let center=&a[r*s.w..(r+1)*s.w];
        let f=(r+2)%s.h;let b=(r+s.h-2)%s.h;
        let forward=&a[f*s.w..(f+1)*s.w];
        let back=&a[b*s.w..(b+1)*s.w];
        for ((((v,u),&q),&f),&b) in dst.iter_mut().zip(phase).zip(center).zip(forward).zip(back){
            let q=(q*2.0-f-b)*0.25;
            *v=magnitude(q,fast);
            *u=q/(*v+1e-6);
        }
    });
    (amp,unit)
}
fn gradient_rows(lo:&[f64],s:Shape)->Vec<f64>{
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,dst)|{
        let t=r.saturating_sub(1);let b=(r+1).min(s.h-1);
        let row=&lo[r*s.w..(r+1)*s.w];
        let top=&lo[t*s.w..(t+1)*s.w];
        let bottom=&lo[b*s.w..(b+1)*s.w];
        let dy=(b-t) as f64;
        for (x,v) in dst.iter_mut().enumerate(){
            let l=x.saturating_sub(1);let h=(x+1).min(s.w-1);
            *v=((row[h]-row[l])/(h-l) as f64).abs()+0.55*((bottom[x]-top[x])/dy).abs();
        }
    });
    out
}
fn chroma_v4(c:&[u16],s:Shape,fused:bool,fast:bool)->Vec<f64>{
    blur(&magnitudes(&envelope(&real(c),&carrier(s.w,0.25),s,6.0,R,fused),fast),s,1.2,5.0,R)
}
fn v4(y:&[u16],c:&[u16],v:&[u16],m:&FieldMeta,g:&Geometry,fused:bool,fused_v4:bool,simd_sos:bool,fast:bool,sparse:bool,fused_analysis:bool,shared:Option<&mut Option<(Vec<f64>,Vec<f64>)>>,shared_chroma:Option<Vec<f64>>,harmonic_simd:bool)->Vec<u16>{
    let s=g.shape();let a=real(y);let z=real(v);
    let chrom=shared_chroma.unwrap_or_else(||chroma_v4(c,s,fused,fast));
    let e=if sparse{
        let needed=phase_rows(&chrom,m,g,3500.0);
        if !needed.iter().any(|&v|v){return v.to_vec()}
        masked_envelope(y,s,1.254/FS,9.0,&needed)
    }else{envelope(&a,&carrier(s.w,1.254/FS),s,9.0,R,fused)};
    let (raw_amp,unit)=if fused_analysis{
        phase_and_unit(&e,s,fast)
    }else{
        let q=line_mode(&e,s,2);
        (magnitudes(&q,fast),map(&q,|v|*v/(magnitude(*v,fast)+1e-6)))
    };
    drop(e);
    let amp=blur(&raw_amp,s,1.4,6.0,R);
    drop(raw_amp);
    let gate:Vec<_>=if fused_analysis{weights_rows(&chrom,&amp,m,g,3500.0,8500.0,850.0,2300.0)}else{
        (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|gate(g,m,i)*((chrom[i]-3500.0)/8500.0).clamp(0.0,1.0)*((amp[i]-850.0)/2300.0).clamp(0.0,1.0)).collect()
    };
    // Experimental shared analysis: the V5 confidence uses the existing
    // V4 band-limited measurements instead of repeating raw-input
    // high-pass and envelope analysis. V4 itself is unchanged.
    if let Some(slot)=shared{*slot=Some((chrom,amp));}
    if fused_analysis&&gate.iter().all(|&v|v==0.0){return v.to_vec()}
    let mut corr=vec![0.0;s.len()];
    if harmonic_simd{
        v4_harmonics_rows(&z,&unit,&gate,&mut corr,s);
        return zip(&z,&corr,|a,b|u16_round(a-b))
    }
    for (h,sigma,k) in [(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)]{
        if simd_sos{
            v4_harmonic_simd(&z,&unit,&gate,&mut corr,s,h,sigma,k);
            continue;
        }
        if fused_v4{
            v4_harmonic_rows(&z,&unit,&gate,&mut corr,s,h,sigma,k);
            continue;
        }
        let carr=carrier(s.w,h as f64*1.254/FS);
        let refs:Vec<_>=unit.par_iter().with_min_len(parallel_min_len()).enumerate().map(|(i,v)|carr[i%s.w].conj()*v.powu(h as u32)).collect();
        let demod=zip(&z,&refs,|a,b|b.conj()**a);
        let coeff=gaussian(&demod,s,sigma,false,R);
        let pred=zip(&coeff,&refs,|a,b|(*a**b).re*2.0);
        let pred=sos(&pred,s,h-1);
        corr.par_iter_mut().with_min_len(parallel_min_len()).enumerate().for_each(|(i,v)|*v+=k*gate[i]*pred[i]);
    } zip(&z,&corr,|a,b|u16_round(a-b))
}
fn envelope(a:&[f64],c:&[C],s:Shape,sigma:f64,b:Boundary,fused:bool)->Vec<C>{
    if fused{env_fused(a,c,s,sigma,b)}else{env(a,c,s,sigma,b)}
}
// The V5 high-pass and its horizontal complex envelopes are independent
// by row. One shared high-pass can feed both temporal harmonics without
// materializing any full-field real or modulated intermediate.
struct V5RowScratch {
    hp:Vec<f64>,modulated:Vec<C>,packed:Vec<C>,packed_out:Vec<C>,
    low:ComplexRowScratch,first:ComplexRowScratch,second:Option<ComplexRowScratch>,
}
fn hp_envelope_rows<T:Copy+Into<f64>+Send+Sync>(input:&[T],s:Shape,first:(f64,f64),second:Option<(f64,f64)>,packed:bool,needed:Option<&[bool]>)->(Vec<C>,Vec<C>){
    assert_eq!(input.len(),s.len());
    assert!(needed.map_or(true,|v|v.len()==s.h));
    let wanted=|r:usize|needed.map_or(true,|v|v[r]);
    let low=ComplexRowFilter::new(s.w,18.0,R);
    let carr1=carrier(s.w,first.0);
    let filter1=ComplexRowFilter::new(s.w,first.1,R);
    let carr2=second.map(|(f,_)|carrier(s.w,f));
    let filter2=second.map(|(_,sigma)|ComplexRowFilter::new(s.w,sigma,R));
    let make_scratch=||V5RowScratch{
        hp:vec![0.0;s.w],modulated:vec![C::default();s.w],
        packed:if packed{vec![C::default();s.w]}else{Vec::new()},packed_out:if packed{vec![C::default();s.w]}else{Vec::new()},
        low:low.scratch(),first:filter1.scratch(),second:filter2.as_ref().map(|f|f.scratch())
    };
    let envelopes=|scratch:&mut V5RowScratch,dst1:&mut[C],dst2:Option<&mut[C]>|{
        for ((v,&a),&c) in scratch.modulated.iter_mut().zip(&scratch.hp).zip(&carr1){*v=c*a;}
        filter1.apply(&scratch.modulated,dst1,&mut scratch.first);
        for v in dst1{*v=*v*2.0;}
        if let Some(dst)=dst2{
            let carr=carr2.as_ref().expect("second carrier");
            let filter=filter2.as_ref().expect("second filter");
            for ((v,&a),&c) in scratch.modulated.iter_mut().zip(&scratch.hp).zip(carr){*v=c*a;}
            filter.apply(&scratch.modulated,dst,scratch.second.as_mut().expect("second scratch"));
            for v in dst{*v=*v*2.0;}
        }
    };
    let process=|scratch:&mut V5RowScratch,row:&[T],dst1:&mut[C],dst2:Option<&mut[C]>|{
        low.apply_real(row,&mut scratch.hp,&mut scratch.low);
        for (v,&a) in scratch.hp.iter_mut().zip(row){*v=a.into()-*v;}
        envelopes(scratch,dst1,dst2);
    };
    // A real linear convolution acts independently on the real and
    // imaginary parts of a complex row. Pack two distinct real input
    // rows, with the original reflected halo, into one transform.
    // The following harmonic envelopes still use their original
    // separate complex filters; no temporal or spatial mixing occurs.
    let process_pair=|scratch:&mut V5RowScratch,rows:&[T],dst1:&mut[C],mut dst2:Option<&mut[C]>|{
        if rows.len()==s.w{
            process(scratch,rows,dst1,dst2);
            return
        }
        let (a,b)=rows.split_at(s.w);
        for ((z,&x),&y) in scratch.packed.iter_mut().zip(a).zip(b){*z=C::new(x.into(),y.into());}
        low.apply(&scratch.packed,&mut scratch.packed_out,&mut scratch.low);
        for ((v,&x),z) in scratch.hp.iter_mut().zip(a).zip(&scratch.packed_out){*v=x.into()-z.re;}
        envelopes(scratch,&mut dst1[..s.w],dst2.as_deref_mut().map(|d|&mut d[..s.w]));
        for ((v,&x),z) in scratch.hp.iter_mut().zip(b).zip(&scratch.packed_out){*v=x.into()-z.im;}
        envelopes(scratch,&mut dst1[s.w..],dst2.map(|d|&mut d[s.w..]));
    };
    let mut a=vec![C::default();s.len()];
    let mut b=if second.is_some(){vec![C::default();s.len()]}else{Vec::new()};
    if packed{
        let width=2*s.w;
        if second.is_some(){
            a.par_chunks_mut(width).with_min_len(parallel_min_len()).zip(b.par_chunks_mut(width)).zip(input.par_chunks(width)).enumerate()
                .for_each_init(make_scratch,|scratch,(i,((a,b),rows))|{
                    if wanted(i*2)||(rows.len()>s.w&&wanted(i*2+1)){process_pair(scratch,rows,a,Some(b));}
                });
        }else{
            a.par_chunks_mut(width).with_min_len(parallel_min_len()).zip(input.par_chunks(width)).enumerate()
                .for_each_init(make_scratch,|scratch,(i,(a,rows))|{
                    if wanted(i*2)||(rows.len()>s.w&&wanted(i*2+1)){process_pair(scratch,rows,a,None);}
                });
        }
    }else if second.is_some(){
        a.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(b.par_chunks_mut(s.w)).zip(input.par_chunks(s.w)).enumerate()
            .for_each_init(make_scratch,|scratch,(i,((a,b),row))|{if wanted(i){process(scratch,row,a,Some(b));}});
    }else{
        a.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(input.par_chunks(s.w)).enumerate()
            .for_each_init(make_scratch,|scratch,(i,(a,row))|{if wanted(i){process(scratch,row,a,None);}});
    }
    (a,b)
}
fn line_mode_magnitude(a:&[C],s:Shape,lag:usize,fast:bool)->Vec<f64>{
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,dst)|{
        let center=&a[r*s.w..(r+1)*s.w];
        let f=(r+lag)%s.h;let b=(r+s.h-lag)%s.h;
        let forward=&a[f*s.w..(f+1)*s.w];
        let back=&a[b*s.w..(b+1)*s.w];
        for (((v,&q),&f),&b) in dst.iter_mut().zip(center).zip(forward).zip(back){
            *v=magnitude((q*2.0-f-b)*0.25,fast);
        }
    });
    out
}
pub struct Prepared {
    z:Vec<u16>, float_z:Option<Vec<f64>>, temporal:Option<Temporal>,
    pub(crate) stage_seconds:[f64;4],
}
struct Temporal {lo:Vec<f64>,ch:Vec<f64>,g:Vec<f64>,valid:Vec<f64>,edge:Vec<f64>,es:[Vec<C>;2]}
// V6 estimates a single spatial correction from a common floating-point
// notch residual. The fixed and phase-tracked estimates for overlapping
// harmonics share the correction budget instead of filtering each other's
// already quantized outputs. This is intentionally a new algorithm.
fn unified_spatial(base:&[f64],ch:&[f64],amp:&[f64],unit:&[C],m:&FieldMeta,g:&Geometry,fast:bool,shared_spatial:bool)->Vec<f64>{
    let s=g.shape();
    let phase_gate=weights_rows(ch,amp,m,g,3500.0,8500.0,850.0,2300.0);
    let taper=v3_taper(g);
    let fixed=[(0.627,19.0,0.35,300.0),(1.26,13.0,0.87,300.0),(2.51,9.0,0.97,220.0)];
    let adaptive=[(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)];
    let fc=fixed.map(|(f,_,_,_)|carrier(s.w,f/FS));
    let ac=adaptive.map(|(h,_,_)|carrier(s.w,h as f64*1.254/FS));
    let ff=fixed.map(|(_,sigma,_,_)|ComplexRowFilter::new(s.w,sigma,N));
    let multi=if shared_spatial{Some(MultiEnvelopePlan::<3>::new(s.w,fixed.map(|(f,sigma,_,_)|(f/FS,sigma))))}else{None};
    let af=adaptive.map(|(_,sigma,_)|ComplexRowFilter::new(s.w,sigma,R));
    let (top,bottom)=g.bounds();
    let mut out=base.to_vec();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().skip(top).take(bottom-top)
        .for_each_init(||{
            let fs:[ComplexRowScratch;3]=std::array::from_fn(|i|ff[i].scratch());
            let as_:[ComplexRowScratch;3]=std::array::from_fn(|i|af[i].scratch());
            (vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
             vec![0.0;s.w],vec![0.0;s.w],vec![0.0;s.w],vec![0.0;s.w],Vec::with_capacity(s.w+42),fs,as_,multi.as_ref().map(|p|p.scratch()))
        },|(modulated,e,refs,pred,corr,budget,confidence,sos_buf,fs,as_,multi_s),(r,dst)|{
            if !valid_row(m,r){return}
            let start=r*s.w;
            let input=&base[start..start+s.w];
            let u=&unit[start..start+s.w];
            let pg=&phase_gate[start..start+s.w];
            let fixed_active=(22..285).contains(&r);
            for x in g.x0..g.x1{
                confidence[x]=if fixed_active{
                    let geo=((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0);
                    0.85*geo*taper[start+x]*smooth((ch[start+x]-1500.0)/5500.0)
                }else{0.0};
            }
            let fixed_needed=confidence[g.x0..g.x1].iter().any(|&v|v>0.0);
            let phase_needed=pg[g.x0..g.x1].iter().any(|&v|v>0.0);
            if !fixed_needed&&!phase_needed{return}
            corr.fill(0.0);
            if fixed_needed{if let (Some(p),Some(scratch))=(&multi,multi_s.as_mut()){p.forward_row(input,scratch);}}
            // 0.627 MHz has only the fixed estimate. 1.26/2.51 MHz
            // also have a phase-tracked estimate; use complementary gains.
            for lane in 0..3{
                budget.fill(0.0);
                if fixed_needed{
                    let (_,_,k,th)=fixed[lane];
                    if let (Some(p),Some(scratch))=(&multi,multi_s.as_mut()){
                        p.nearest_band(lane,input,e,g.x0,g.x1,scratch);
                    }else{
                        for ((v,&a),&c) in modulated.iter_mut().zip(input).zip(&fc[lane]){*v=c*a;}
                        ff[lane].apply(modulated,e,&mut fs[lane]);
                    }
                    for x in g.x0..g.x1{
                        let q=e[x]*2.0;
                        let w=confidence[x]*((magnitude(q,fast)-th)/(th*2.0)).clamp(0.0,1.0)*k;
                        budget[x]=w;
                        corr[x]+=w*(q*fc[lane][x].conj()).re;
                    }
                }
                if lane==0||!phase_needed{continue}
                let h=lane-1;
                let (order,_,k)=adaptive[h];
                for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(modulated.iter_mut()).zip(u).zip(&ac[h]).zip(input){
                    *reference=phase.conj()*u.powu(order as u32);
                    *d=reference.conj()*a;
                }
                af[h].apply(modulated,e,&mut as_[h]);
                for ((v,&a),&b) in pred.iter_mut().zip(e.iter()).zip(refs.iter()){*v=(a*b).re*2.0;}
                sos_row(pred,h,sos_buf);
                for x in g.x0..g.x1{corr[x]+=(1.0-budget[x])*k*pg[x]*sos_buf[21+x];}
            }
            // Third phase-tracked harmonic has no overlapping fixed
            // estimate. Retain the original V4 filter and gain.
            if phase_needed{
                let h=2;let (order,_,k)=adaptive[h];
                for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(modulated.iter_mut()).zip(u).zip(&ac[h]).zip(input){
                    *reference=phase.conj()*u.powu(order as u32);*d=reference.conj()*a;
                }
                af[h].apply(modulated,e,&mut as_[h]);
                for ((v,&a),&b) in pred.iter_mut().zip(e.iter()).zip(refs.iter()){*v=(a*b).re*2.0;}
                sos_row(pred,h,sos_buf);
                for x in g.x0..g.x1{corr[x]+=k*pg[x]*sos_buf[21+x];}
            }
            for x in g.x0..g.x1{dst[x]=input[x]-corr[x];}
        });
    out
}
// Same finite Gaussian and reflected boundary as the V6 reference.
 // Pack two real amplitude rows to avoid a separate complex transform
 // for each real row; the vertical FIR retains its original tap order.
fn analysis_blur_packed(a:&[f64],s:Shape,sy:f64,sx:f64)->Vec<f64>{
    let a=gaussian(a,s,sy,true,R);
    let filter=ComplexRowFilter::new_fft(s.w,sx,R);
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(2*s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(2*s.w))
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
fn analysis_envelope(input:&[u16],s:Shape,cycles:f64,sigma:f64)->Vec<C>{
    let carr=carrier(s.w,cycles);
    let filter=ComplexRowFilter::new_fft(s.w,sigma,R);
    let mut out=vec![C::default();s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(input.par_chunks(s.w))
        .for_each_init(||(vec![C::default();s.w],filter.scratch()),|(row,scratch),(dst,input)|{
            for ((v,&a),&c) in row.iter_mut().zip(input).zip(&carr){*v=c*(a as f64);}
            filter.apply(row,dst,scratch);
            for v in dst{*v=*v*2.0;}
        });
    out
}
fn v6_analysis(y:&[u16],c:&[u16],s:Shape,fast:bool,packed:bool)->(Vec<f64>,Vec<f64>,Vec<C>){
    let ch=if packed{
        let e=analysis_envelope(c,s,0.25,6.0);
        analysis_blur_packed(&magnitudes(&e,fast),s,1.2,5.0)
    }else{chroma_v4(c,s,true,fast)};
    let e=if packed{analysis_envelope(y,s,1.254/FS,9.0)}else{envelope(&real(y),&carrier(s.w,1.254/FS),s,9.0,R,true)};
    let (raw_amp,unit)=phase_and_unit(&e,s,fast);
    drop(e);
    let amp=if packed{analysis_blur_packed(&raw_amp,s,1.4,6.0)}else{blur(&raw_amp,s,1.4,6.0,R)};
    (ch,amp,unit)
}
// Keep the original paired real high-pass. The two following band
// envelopes use one forward transform, with exact finite-kernel edge
// treatment. Only columns reachable by a temporal gate are required.
fn shared_temporal_envelopes(input:&[f64],s:Shape,top:usize,bottom:usize,x0:usize,x1:usize)->(Vec<C>,Vec<C>){
    let low=ComplexRowFilter::new(s.w,18.0,R);
    let dual=DualEnvelopePlan::new(s.w,[(1.881/FS,9.0),(3.135/FS,8.0)]);
    let mut a=vec![C::default();s.len()];let mut b=vec![C::default();s.len()];
    let width=2*s.w;
    a.par_chunks_mut(width).with_min_len(parallel_min_len()).zip(b.par_chunks_mut(width)).zip(input.par_chunks(width)).enumerate()
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],vec![0.0;s.w],low.scratch(),dual.scratch()),
            |(packed,filtered,hp,low_s,dual_s),(pair,((a,b),rows))|{
                let r=pair*2;
                if r>=bottom||r+rows.len()/s.w<=top{return}
                let (first,second)=rows.split_at(s.w);
                // The odd tail follows the same real Gaussian as the
                // original implementation, rather than a different filter.
                if second.is_empty(){
                    low.apply_real(first,hp,low_s);
                    for (v,&x) in hp.iter_mut().zip(first){*v=x-*v;}
                    if r>=top&&r<bottom{dual.apply(hp,a,b,x0,x1,dual_s);}
                    return
                }
                for ((z,&x),&y) in packed.iter_mut().zip(first).zip(second){*z=C::new(x,y);}
                low.apply(packed,filtered,low_s);
                if r>=top&&r<bottom{
                    for ((v,&x),z) in hp.iter_mut().zip(first).zip(filtered.iter()){*v=x-z.re;}
                    dual.apply(hp,&mut a[..s.w],&mut b[..s.w],x0,x1,dual_s);
                }
                if r+1>=top&&r+1<bottom{
                    for ((v,&x),z) in hp.iter_mut().zip(second).zip(filtered.iter()){*v=x-z.im;}
                    dual.apply(hp,&mut a[s.w..],&mut b[s.w..],x0,x1,dual_s);
                }
            });
    (a,b)
}
fn combined_temporal_envelopes(input:&[f64],s:Shape,top:usize,bottom:usize,x0:usize,x1:usize)->(Vec<C>,Vec<C>){
    let plan=CombinedTemporalPlan::new(s.w,x0,x1,[(1.881/FS,9.0),(3.135/FS,8.0)]);
    let mut a=vec![C::default();s.len()];let mut b=vec![C::default();s.len()];
    a.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(b.par_chunks_mut(s.w)).zip(input.par_chunks(s.w)).enumerate()
        .for_each_init(||plan.scratch(),|scratch,(r,((a,b),row))|{
            if r>=top&&r<bottom{plan.apply(row,a,b,scratch);}
        });
    (a,b)
}
// Fuse chroma modulation, horizontal filtering and magnitude in a
// row-local loop; avoid a full-field complex chroma intermediate.
fn chroma_magnitude_rows(c:&[u16],s:Shape,fast:bool)->Vec<f64>{
    let carr=carrier(s.w,0.25);
    let filter=ComplexRowFilter::new_fft(s.w,6.0,R);
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(c.par_chunks(s.w))
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],filter.scratch()),
            |(row,e,scratch),(dst,src)|{
                for ((v,&a),&c) in row.iter_mut().zip(src).zip(&carr){*v=c*(a as f64);}
                filter.apply(row,e,scratch);
                for (v,&q) in dst.iter_mut().zip(e.iter()){*v=magnitude(q*2.0,fast);}
            });
    out
}
// Both V6 phase-dependent gates are zero unless chroma exceeds 3500.
// Preserve every full phase row used by adaptive filtering, all rows
// contributing to the amplitude Gaussian (radius 6), and the +/-2
// line-mode neighbors. Chroma, fixed harmonics and temporal neighbor
// envelopes are never omitted on the basis of the current gate.
fn sparse_v6_analysis(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,fast:bool)->(Vec<f64>,Vec<f64>,Vec<C>){
    let s=g.shape();
    let ch=analysis_blur_packed(&chroma_magnitude_rows(c,s,fast),s,1.2,5.0);
    let needed=phase_rows(&ch,m,g,3500.0);
    if !needed.iter().any(|&v|v){
        return (ch,vec![0.0;s.len()],vec![C::default();s.len()]);
    }
    let e=masked_envelope(y,s,1.254/FS,9.0,&needed);
    let (raw_amp,unit)=phase_and_unit(&e,s,fast);
    drop(e);
    let amp=analysis_blur_packed(&raw_amp,s,1.4,6.0);
    (ch,amp,unit)
}
pub(super) fn prepare_v6(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,fast:bool,packed_analysis:bool,shared_temporal:bool,shared_spatial:bool,combined_temporal:bool,sparse_analysis:bool)->Prepared{
    let s=g.shape();
    let began=Instant::now();
    // One chroma confidence estimate for notch, spatial and temporal gates.
    let (ch,amp,unit)=if sparse_analysis{sparse_v6_analysis(y,c,m,g,fast)}else{v6_analysis(y,c,s,fast,packed_analysis)};
    let analysis_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let crop=Shape{h:286,w:g.x1-g.x0};
    let mut a=Vec::with_capacity(crop.len());
    for r in 24..310{a.extend(y[r*s.w+g.x0..r*s.w+g.x1].iter().map(|&v|v as f64));}
    let q=pal_notch_packed(&a,crop,FS);
    let mut base=real(y);
    let (top,bottom)=g.bounds();
    for yy in 0..crop.h{
        let r=yy+24;
        if r<top||r>=bottom||!valid_row(m,r){continue}
        for x in 0..crop.w{
            let i=yy*crop.w+x;let dst=r*s.w+g.x0+x;
            let fade=(yy.min(crop.h-1-yy) as f64/6.0).min(1.0)*(x.min(crop.w-1-x) as f64/12.0).min(1.0);
            base[dst]=a[i]-q[i]*smooth((ch[dst]-1000.0)/3000.0)*fade;
        }
    }
    let notch_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let spatial=unified_spatial(&base,&ch,&amp,&unit,m,g,fast,shared_spatial);
    drop(base);drop(unit);
    let spatial_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let lo=blur(&spatial,s,0.65,5.0,R);
    let weight=weights_rows(&ch,&amp,m,g,4200.0,7000.0,1000.0,2200.0);
    let mut valid=vec![0.0;s.len()];
    for (r,row) in valid.chunks_mut(s.w).enumerate(){if valid_row(m,r){row.fill(1.0);}}
    let edge=if weight.iter().all(|&v|v==0.0){vec![1.0;s.len()]}else{
        map(&blur(&gradient_rows(&lo,s),s,1.0,3.0,R),|v|1.0/(1.0+(v/1900.0).powi(2)))
    };
    // These are estimates of the remaining temporal harmonics on the
    // unquantized spatial signal. Keep all neighboring active rows.
    let needed:Vec<_>=(0..s.h).map(|r|r>=top&&r<bottom).collect();
    let (a,b)=if combined_temporal{combined_temporal_envelopes(&spatial,s,top,bottom,g.x0,g.x1)}else if shared_temporal{shared_temporal_envelopes(&spatial,s,top,bottom,g.x0,g.x1)}else{hp_envelope_rows(&spatial,s,(1.881/FS,9.0),Some((3.135/FS,8.0)),true,Some(&needed))};
    let temporal_seconds=began.elapsed().as_secs_f64();
    Prepared{z:y.to_vec(),float_z:Some(spatial),temporal:Some(Temporal{lo,ch,g:weight,valid,edge,es:[a,b]}),
        stage_seconds:[notch_seconds,analysis_seconds,spatial_seconds,temporal_seconds]}
}
pub(super) fn prepare(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,temporal:bool,fused:bool,fused_v4:bool,half_notch:bool,fused_v3:bool,fused_v5:bool,simd_sos:bool,fast:bool,packed_hp:bool,sparse:bool,fused_analysis:bool,shared_analysis:bool,shared_chroma:bool,packed_notch:bool,harmonic_simd:bool)->Prepared{
    let s=g.shape();
    let began=Instant::now();
    let z2=v2(y,c,g,half_notch,fast,packed_notch);
    let v2_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let chrom=if shared_chroma{Some(chroma_v4(c,s,fused,fast))}else{None};
    let z3=v3(&z2,c,g,fused,fused_v3,fast,chrom.as_deref());
    let v3_seconds=began.elapsed().as_secs_f64();
    drop(z2);
    let began=Instant::now();
    let mut shared=None;
    let z=v4(y,c,&z3,m,g,fused,fused_v4,simd_sos,fast,sparse,fused_analysis,if shared_analysis{Some(&mut shared)}else{None},chrom,harmonic_simd);
    let v4_seconds=began.elapsed().as_secs_f64();
    drop(z3);
    let mut stage_seconds=[v2_seconds,v3_seconds,v4_seconds,0.0];
    if !temporal{return Prepared{z,float_z:None,temporal:None,stage_seconds}}
    let began=Instant::now();
    let f=real(&z);let lo=blur(&f,s,0.65,5.0,R);
    let (ch,amp)=if let Some((ch,amp))=shared{(ch,amp)}else{
    let ch=if fused_v5{
        let (e,_)=hp_envelope_rows(c,s,(0.25,6.0),None,packed_hp,None);
        blur(&magnitudes(&e,fast),s,1.2,5.0,R)
    }else{blur(&magnitudes(&envelope(&highpass(&real(c),s,18.0),&carrier(s.w,0.25),s,6.0,R,fused),fast),s,1.2,5.0,R)};
    let amp=if sparse{
        let needed=phase_rows(&ch,m,g,4200.0);
        if needed.iter().any(|&v|v){
            let (e,_)=hp_envelope_rows(y,s,(1.254/FS,9.0),None,packed_hp,Some(&needed));
            blur(&line_mode_magnitude(&e,s,2,fast),s,1.4,6.0,R)
        }else{vec![0.0;s.len()]}
    }else if fused_v5{
        let (e,_)=hp_envelope_rows(y,s,(1.254/FS,9.0),None,packed_hp,None);
        blur(&line_mode_magnitude(&e,s,2,fast),s,1.4,6.0,R)
    }else{
        let q=line_mode(&envelope(&highpass(&real(y),s,18.0),&carrier(s.w,1.254/FS),s,9.0,R,fused),s,2);
        blur(&magnitudes(&q,fast),s,1.4,6.0,R)
    };
    (ch,amp)
    };
    let weight:Vec<f64>=if fused_analysis{weights_rows(&ch,&amp,m,g,4200.0,7000.0,1000.0,2200.0)}else{
        (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|gate(g,m,i)*((ch[i]-4200.0)/7000.0).clamp(0.0,1.0)*((amp[i]-1000.0)/2200.0).clamp(0.0,1.0)).collect()
    };
    let valid=if fused_analysis{
        let mut valid=vec![0.0;s.len()];
        for (r,row) in valid.chunks_mut(s.w).enumerate(){if valid_row(m,r){row.fill(1.0);}}
        valid
    }else{(0..s.len()).map(|i|if valid_row(m,i/s.w){1.0}else{0.0}).collect()};
    let edge=if (sparse||fused_analysis)&&weight.iter().all(|&v|v==0.0){vec![1.0;s.len()]}else{
    let gradient:Vec<_>=if fused_analysis{gradient_rows(&lo,s)}else{(0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|{
        let r=i/s.w;let x=i%s.w;let l=x.saturating_sub(1);let h=(x+1).min(s.w-1);
        let t=r.saturating_sub(1);let b=(r+1).min(s.h-1);
        ((lo[r*s.w+h]-lo[r*s.w+l])/(h-l) as f64).abs()+0.55*((lo[b*s.w+x]-lo[t*s.w+x])/(b-t) as f64).abs()
    }).collect()};
    map(&blur(&gradient,s,1.0,3.0,R),|v|1.0/(1.0+(v/1900.0).powi(2)))};
    let es=if fused_v5{
        // Neighbor envelopes are needed even when this field's own
        // gate is zero. Only globally inactive geometry rows are omitted.
        let (top,bottom)=g.bounds();
        let needed:Vec<_>=(0..s.h).map(|r|r>=top&&r<bottom).collect();
        let (a,b)=hp_envelope_rows(&z,s,(1.881/FS,9.0),Some((3.135/FS,8.0)),packed_hp,if sparse{Some(&needed)}else{None});
        [a,b]
    }else{
        let hp=highpass(&f,s,18.0);
        [envelope(&hp,&carrier(s.w,1.881/FS),s,9.0,R,fused),envelope(&hp,&carrier(s.w,3.135/FS),s,8.0,R,fused)]
    };
    stage_seconds[3]=began.elapsed().as_secs_f64();
    Prepared{z,float_z:None,temporal:Some(Temporal{lo,ch,g:weight,valid,edge,es}),stage_seconds}
}
pub(super) fn finish(p:&Prepared,neighbors:&[(&Prepared,usize)],g:&Geometry)->Vec<u16>{
    let Some(t)=&p.temporal else{return p.z.clone()};
    let s=g.shape();let mut weights=Vec::new();
    for &(n,d) in neighbors {
        let Some(n)=&n.temporal else{continue};
        let err=blur(&zip(&t.lo,&n.lo,|a,b|(a-b).abs()),s,1.0,5.0,R);
        let cd=blur(&zip(&t.ch,&n.ch,|a,b|(a-b).abs()),s,1.0,5.0,R);
        let scale=if d==2{1450.0}else{1150.0};let distance=if d==2{1.0}else{0.65};
        let w:Vec<_>=(0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|(-(err[i]/scale).powi(2)-(cd[i]/3000.0).powi(2)).exp()*n.valid[i]*distance).collect();
        weights.push((n,w));
    }
    let refs=[carrier(s.w,1.881/FS),carrier(s.w,3.135/FS)];
    (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|{
        let mut sum=0.8;for (_,w) in &weights{sum+=w[i];}
        let mut corr=0.0;
        for b in 0..2{
            let e=t.es[b][i];let mut num=e*0.8;
            for (n,w) in &weights{num+=n.es[b][i]*w[i];}
            corr+=[0.83,0.95][b]*t.g[i]*t.edge[i]*((e-num/sum)*refs[b][i%s.w].conj()).re;
        }
        u16_round(p.float_z.as_ref().map_or(p.z[i] as f64,|z|z[i])-corr)
    }).collect()
}

// Symmetric part of the temporal motion weight, independent of the
// direction-specific neighbor validity mask.
pub(super) fn pair_similarity(p:&Prepared,n:&Prepared,d:usize,g:&Geometry,fused:bool)->Vec<f64>{
    let t=p.temporal.as_ref().expect("temporal field");
    let n=n.temporal.as_ref().expect("temporal neighbor");
    let s=g.shape();
    if fused{
        let (top,bottom)=g.bounds();
        let scale=if d==2{1450.0}else{1150.0};
        return pal_similarity_rows(&t.lo,&n.lo,&t.ch,&n.ch,&t.g,&n.g,s,top,bottom,g.x0,g.x1,scale);
    }
    let err=blur(&zip(&t.lo,&n.lo,|a,b|(a-b).abs()),s,1.0,5.0,R);
    let cd=blur(&zip(&t.ch,&n.ch,|a,b|(a-b).abs()),s,1.0,5.0,R);
    let scale=if d==2{1450.0}else{1150.0};
    (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|
        (-(err[i]/scale).powi(2)-(cd[i]/3000.0).powi(2)).exp()
    ).collect()
}
// Use the symmetric similarity once per pair. Apply the neighbor mask and
// distance in the original order, and accumulate in chronological order.
// No directional weight image needs to be allocated.
pub(super) fn finish_cached(p:&Prepared,neighbors:&[(&Prepared,usize,&[f64])],g:&Geometry,fused:bool)->Vec<u16>{
    let Some(t)=&p.temporal else{return p.z.clone()};
    let s=g.shape();
    assert!(neighbors.len()<=4);
    let neighbors:Vec<_>=neighbors.iter().map(|(p,d,w)|(
        p.temporal.as_ref().expect("temporal neighbor"),
        if *d==2{1.0}else{0.65},*w
    )).collect();
    let refs=[carrier(s.w,1.881/FS),carrier(s.w,3.135/FS)];
    let mut out=p.z.clone();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
        for (x,v) in row.iter_mut().enumerate(){
            let i=r*s.w+x;
            // The fused pair estimator deliberately omits rows and samples
            // outside both gates. A zero current gate implies exact identity.
            if fused&&t.g[i]==0.0{if let Some(z)=&p.float_z{*v=u16_round(z[i]);}continue}
            let mut weights=[0.0;4];
            let mut sum=0.8;
            for (k,(n,d,w)) in neighbors.iter().enumerate(){
                weights[k]=w[i]*n.valid[i]*d;
                sum+=weights[k];
            }
            let mut corr=0.0;
            for b in 0..2{
                let e=t.es[b][i];let mut num=e*0.8;
                for (k,(n,_,_)) in neighbors.iter().enumerate(){num+=n.es[b][i]*weights[k];}
                corr+=[0.83,0.95][b]*t.g[i]*t.edge[i]*((e-num/sum)*refs[b][x].conj()).re;
            }
            *v=u16_round(p.float_z.as_ref().map_or(*v as f64,|z|z[i])-corr);
        }
    });
    out
}

#[cfg(test)]
mod v4_tests{
    use super::*;
    #[test]
    fn fused_v4_harmonics_match_full_field(){
        let s=Shape{h:9,w:1135};
        let z:Vec<f64>=(0..s.len()).map(|i|28000.0+(i*71%5000) as f64).collect();
        let unit:Vec<C>=(0..s.len()).map(|i|C::from_polar(0.9,(i*31%1000) as f64*0.02)).collect();
        let gate:Vec<f64>=(0..s.len()).map(|i|if i/s.w==2||i%s.w<185{0.0}else{(i%100) as f64/100.0}).collect();
        for fft in [false,true]{
            with_fft_gaussian(fft,||{
                let mut reference=vec![0.0;s.len()];
                let mut candidate=reference.clone();
                for (h,sigma,k) in [(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)]{
                    let carr=carrier(s.w,h as f64*1.254/FS);
                    let refs:Vec<_>=unit.iter().enumerate().map(|(i,v)|carr[i%s.w].conj()*v.powu(h as u32)).collect();
                    let demod=zip(&z,&refs,|a,b|b.conj()**a);
                    let coeff=gaussian(&demod,s,sigma,false,R);
                    let pred=zip(&coeff,&refs,|a,b|(*a**b).re*2.0);
                    let pred=sos(&pred,s,h-1);
                    for i in 0..s.len(){reference[i]+=k*gate[i]*pred[i];}
                    v4_harmonic_rows(&z,&unit,&gate,&mut candidate,s,h,sigma,k);
                    assert_eq!(reference,candidate);
                }
                assert!(reference.iter().any(|v|v.abs()>1.0));
            });
        }
    }
}

#[cfg(test)]
mod pair_row_tests{
    use super::*;
    #[test]
    fn fused_similarity_matches_full_blurs(){
        let s=Shape{h:33,w:1135};
        let a:Vec<_>=(0..s.len()).map(|i|(i*71%65536) as f64).collect();
        let b:Vec<_>=(0..s.len()).map(|i|(i*13%65536) as f64).collect();
        let c:Vec<_>=(0..s.len()).map(|i|(i*11%10000) as f64).collect();
        let d:Vec<_>=(0..s.len()).map(|i|(i*19%10000) as f64).collect();
        let ga:Vec<_>=(0..s.len()).map(|i|if i/s.w%5==0{0.0}else{1.0}).collect();
        let gb=ga.clone();
        let err=blur(&zip(&a,&b,|x,y|(x-y).abs()),s,1.0,5.0,R);
        let cd=blur(&zip(&c,&d,|x,y|(x-y).abs()),s,1.0,5.0,R);
        for scale in [1450.0,1150.0]{
            let actual=pal_similarity_rows(&a,&b,&c,&d,&ga,&gb,s,0,s.h,185,1107,scale);
            for r in 0..s.h{
                for x in 185..1107{
                    let i=r*s.w+x;
                    let expected=if ga[i]==0.0{0.0}else{(-(err[i]/scale).powi(2)-(cd[i]/3000.0).powi(2)).exp()};
                    assert_eq!(actual[i],expected);
                }
            }
        }
    }
}

#[cfg(test)]
mod v3_row_tests{
    use super::*;
    #[test]
    fn v3_rows_match_full_field(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|{
            let x=(i%s.w) as f64;
            (30000.0+1400.0*(std::f64::consts::TAU*1.26/FS*x).cos()+(i*71%300) as f64).round() as u16
        }).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|{
            if i/s.w<90{32767}else{[42767,32767,22767,32767][(i%s.w)%4]}
        }).collect();
        for fft in [false,true]{
            with_fft_gaussian(fft,||{
                let reference=v3(&y,&c,&g,true,false,false,None);
                let actual=v3(&y,&c,&g,true,true,false,None);
                assert_eq!(reference,actual);
                assert!(reference.iter().zip(&y).any(|(&a,&b)|a!=b));
            });
        }
    }
}

#[cfg(test)]
mod v5_row_tests{
    use super::*;
    #[test]
    fn v5_highpass_envelopes_match_reference(){
        let s=Shape{h:9,w:1135};
        let a:Vec<u16>=(0..s.len()).map(|i|(i*7919%65536) as u16).collect();
        for fft in [false,true]{
            with_fft_gaussian(fft,||{
                let hp=highpass(&real(&a),s,18.0);
                for (first,second) in [((0.25,6.0),None),((1.254/FS,9.0),None),((1.881/FS,9.0),Some((3.135/FS,8.0)))]{
                    let (p,q)=hp_envelope_rows(&a,s,first,second,false,None);
                    let expected=env(&hp,&carrier(s.w,first.0),s,first.1,R);
                    assert_eq!(p,expected);
                    assert_eq!(line_mode_magnitude(&p,s,2,false),mag(&line_mode(&expected,s,2)));
                    if let Some((f,sigma))=second{
                        assert_eq!(q,env(&hp,&carrier(s.w,f),s,sigma,R));
                    }else{assert!(q.is_empty());}
                }
            });
        }
    }
}

#[cfg(test)]
mod simd_sos_tests{
    use super::*;
    #[test]
    fn four_row_sos_matches_scalar(){
        let s=Shape{h:11,w:1135};
        let z:Vec<f64>=(0..s.len()).map(|i|28000.0+(i*71%5000) as f64).collect();
        let unit:Vec<C>=(0..s.len()).map(|i|C::from_polar(0.9,(i*31%1000) as f64*0.02)).collect();
        let gate:Vec<f64>=(0..s.len()).map(|i|if i/s.w==2||i%s.w<185{0.0}else{(i%100) as f64/100.0}).collect();
        for fft in [false,true]{
            with_fft_gaussian(fft,||{
                let mut reference=vec![0.0;s.len()];
                let mut actual=reference.clone();
                for (h,sigma,k) in [(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)]{
                    v4_harmonic_rows(&z,&unit,&gate,&mut reference,s,h,sigma,k);
                    v4_harmonic_simd(&z,&unit,&gate,&mut actual,s,h,sigma,k);
                    assert_eq!(reference,actual);
                }
                assert!(reference.iter().any(|v|v.abs()>1.0));
            });
        }
    }
}

#[cfg(test)]
mod pal_fast_norm_tests{
    use super::*;
    #[test]
    fn fast_norm_preserves_bounded_magnitude(){
        for i in 0..10000{
            let v=C::new((i*71%65536) as f64-32768.0,(i*391%65536) as f64-32768.0);
            let a=magnitude(v,false);let b=magnitude(v,true);
            assert!((a-b).abs()<=1e-10);
        }
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+1800.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|[42767,32767,22767,32767][(i%s.w)%4]).collect();
        let m=FieldMeta::default();
        with_fft_gaussian(true,||{
            let a=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,false,false,false,false,false,false,false,false);
            let b=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,true,false,false,false,false,false,false,false);
            let x=finish(&a,&[(&a,2)],&g);let y=finish(&b,&[(&b,2)],&g);
            assert!(x.iter().zip(y).all(|(&x,y)|x.abs_diff(y)<=1));
        });
    }
}

#[cfg(test)]
mod packed_hp_tests{
    use super::*;
    #[test]
    fn packed_highpass_preserves_both_rows_and_odd_tail(){
        let s=Shape{h:9,w:1135};
        let a:Vec<u16>=(0..s.len()).map(|i|(i*7919%65536) as u16).collect();
        with_fft_gaussian(true,||{
            for (first,second) in [((0.25,6.0),None),((1.254/FS,9.0),None),((1.881/FS,9.0),Some((3.135/FS,8.0)))]{
                let (p,q)=hp_envelope_rows(&a,s,first,second,false,None);
                let (r,t)=hp_envelope_rows(&a,s,first,second,true,None);
                assert_eq!(p.len(),r.len());assert_eq!(q.len(),t.len());
                for (x,y) in p.iter().zip(&r).chain(q.iter().zip(&t)){
                    assert!((*x-*y).norm()<1e-7,"Packed highpass error: {:?}",*x-*y);
                }
                let tail=(s.h-1)*s.w;
                assert_eq!(&p[tail..],&r[tail..]);
                if second.is_some(){assert_eq!(&q[tail..],&t[tail..]);}
            }
        });
    }
}

#[cfg(test)]
mod sparse_phase_tests{
    use super::*;
    #[test]
    fn sparse_phase_halo_preserves_active_rows(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(i*7919%65536) as u16).collect();
        let mut ch=vec![0.0;s.len()];
        for r in [23,100,309]{ch[r*s.w+200]=9000.0;}
        let m=FieldMeta::default();
        let needed=phase_rows(&ch,&m,&g,4200.0);
        assert!(needed.iter().filter(|&&v|v).count()<s.h);
        with_fft_gaussian(true,||{
            let full=env(&real(&y),&carrier(s.w,1.254/FS),s,9.0,R);
            let sparse=masked_envelope(&y,s,1.254/FS,9.0,&needed);
            let a=blur(&mag(&line_mode(&full,s,2)),s,1.4,6.0,R);
            let b=blur(&mag(&line_mode(&sparse,s,2)),s,1.4,6.0,R);
            for r in [23,100,309]{assert_eq!(&a[r*s.w..(r+1)*s.w],&b[r*s.w..(r+1)*s.w]);}
            let (full,_)=hp_envelope_rows(&y,s,(1.254/FS,9.0),None,true,None);
            let (sparse,_)=hp_envelope_rows(&y,s,(1.254/FS,9.0),None,true,Some(&needed));
            let a=blur(&line_mode_magnitude(&full,s,2,true),s,1.4,6.0,R);
            let b=blur(&line_mode_magnitude(&sparse,s,2,true),s,1.4,6.0,R);
            for r in [23,100,309]{assert_eq!(&a[r*s.w..(r+1)*s.w],&b[r*s.w..(r+1)*s.w]);}
        });
    }
}

#[cfg(test)]
mod fused_analysis_tests{
    use super::*;
    #[test]
    fn row_analysis_matches_reference(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let mut m=FieldMeta::default();
        m.dropouts.field_line.extend([23,120,309]);
        let ch:Vec<_>=(0..s.len()).map(|i|(i*71%16000) as f64).collect();
        let amp:Vec<_>=(0..s.len()).map(|i|(i*17%8000) as f64).collect();
        for (ct,cs,at,as_) in [(3500.0,8500.0,850.0,2300.0),(4200.0,7000.0,1000.0,2200.0)]{
            let expected:Vec<_>=(0..s.len()).map(|i|gate(&g,&m,i)*((ch[i]-ct)/cs).clamp(0.0,1.0)*((amp[i]-at)/as_).clamp(0.0,1.0)).collect();
            assert_eq!(expected,weights_rows(&ch,&amp,&m,&g,ct,cs,at,as_));
        }
        let e:Vec<_>=ch.iter().zip(&amp).map(|(&a,&b)|C::new(a,b)).collect();
        let q=line_mode(&e,s,2);
        for fast in [false,true]{
            let (a,u)=phase_and_unit(&e,s,fast);
            assert_eq!(a,magnitudes(&q,fast));
            assert_eq!(u,map(&q,|v|*v/(magnitude(*v,fast)+1e-6)));
        }
        let expected:Vec<_>=(0..s.len()).map(|i|{
            let r=i/s.w;let x=i%s.w;let l=x.saturating_sub(1);let h=(x+1).min(s.w-1);
            let t=r.saturating_sub(1);let b=(r+1).min(s.h-1);
            ((ch[r*s.w+h]-ch[r*s.w+l])/(h-l) as f64).abs()+0.55*((ch[b*s.w+x]-ch[t*s.w+x])/(b-t) as f64).abs()
        }).collect();
        assert_eq!(expected,gradient_rows(&ch,s));
    }
}

#[cfg(test)]
mod shared_analysis_tests{
    use super::*;
    #[test]
    fn shared_analysis_preserves_v4_and_temporal_geometry(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+1800.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|[42767,32767,22767,32767][(i%s.w)%4]).collect();
        let mut m=FieldMeta::default();
        m.dropouts.field_line.push(120);
        with_fft_gaussian(true,||{
            let a=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,true,true,false,true,false,false,false,false);
            let b=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,true,true,false,true,true,false,false,false);
            assert_eq!(a.z,b.z);
            let t=a.temporal.as_ref().unwrap();let u=b.temporal.as_ref().unwrap();
            assert_eq!(t.lo,u.lo);assert_eq!(t.valid,u.valid);assert_eq!(t.es,u.es);
            assert!(u.ch.iter().all(|v|v.is_finite()));
            assert!(u.g.iter().all(|&v|v.is_finite()&&(0.0..=1.0).contains(&v)));
            for i in 0..s.len(){if gate(&g,&m,i)==0.0{assert_eq!(u.g[i],0.0);}}
            let out=finish(&b,&[(&a,2)],&g);
            assert_eq!(out.len(),s.len());
            for i in 0..s.len(){if u.g[i]==0.0{assert_eq!(out[i],b.z[i]);}}
        });
    }
}

#[cfg(test)]
mod shared_chroma_tests{
    use super::*;
    #[test]
    fn shared_chroma_keeps_original_v4_estimate_and_temporal_geometry(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+1800.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|{
            let amp=1000+(i/s.w)*30;
            (32767i32+[amp as i32,0,-(amp as i32),0][(i%s.w)%4]) as u16
        }).collect();
        let m=FieldMeta::default();
        with_fft_gaussian(true,||{
            let chrom=chroma_v4(&c,s,true,true);
            let half=map(&chrom,|v|*v*0.5);
            let a=v3(&y,&c,&g,true,true,true,Some(&chrom));
            let b=v3_rows(&y,&half,&g,true);
            assert_eq!(a,b);
            for r in [0,21,285,312]{assert_eq!(&a[r*s.w..(r+1)*s.w],&y[r*s.w..(r+1)*s.w]);}
            let p=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,true,true,false,true,true,false,false,false);
            let q=prepare(&y,&c,&m,&g,true,true,true,true,true,true,false,true,true,false,true,true,true,false,false);
            assert_eq!(p.temporal.as_ref().unwrap().ch,chrom);
            assert_eq!(q.temporal.as_ref().unwrap().ch,chrom);
            assert_eq!(p.temporal.as_ref().unwrap().valid,q.temporal.as_ref().unwrap().valid);
            assert_eq!(q.z.len(),s.len());
        });
    }
}

#[cfg(test)]
mod harmonic_simd_tests{
    use super::*;
    #[test]
    fn three_harmonic_sos_matches_separate_rows(){
        let s=Shape{h:11,w:1135};
        let z:Vec<f64>=(0..s.len()).map(|i|28000.0+(i*71%5000) as f64).collect();
        let unit:Vec<C>=(0..s.len()).map(|i|C::from_polar(0.9,(i*31%1000) as f64*0.02)).collect();
        let gate:Vec<f64>=(0..s.len()).map(|i|if i/s.w==2||i%s.w<185{0.0}else{(i%100) as f64/100.0}).collect();
        for fft in [false,true]{
            with_fft_gaussian(fft,||{
                let mut reference=vec![0.0;s.len()];
                let mut actual=reference.clone();
                for (h,sigma,k) in [(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)]{
                    v4_harmonic_rows(&z,&unit,&gate,&mut reference,s,h,sigma,k);
                }
                v4_harmonics_rows(&z,&unit,&gate,&mut actual,s);
                assert_eq!(reference,actual);
                assert!(reference.iter().any(|v|v.abs()>1.0));
            });
        }
    }
}

#[cfg(test)]
mod unified_v6_tests{
    use super::*;
    #[test]
    fn unified_output_preserves_protected_samples_and_cached_finish(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+3500.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|[42767,32767,22767,32767][(i%s.w)%4]).collect();
        let mut m=FieldMeta::default();m.dropouts.field_line.push(120);
        with_fft_gaussian(true,||{
            let p=prepare_v6(&y,&c,&m,&g,true,false,false,false,false,false);
            let z=p.float_z.as_ref().unwrap();
            assert!(z.iter().all(|v|v.is_finite()));
            let sim=pair_similarity(&p,&p,2,&g,true);
            let a=finish(&p,&[(&p,2)],&g);
            let b=finish_cached(&p,&[(&p,2,&sim)],&g,true);
            assert_eq!(a,b);
            for i in 0..s.len(){if gate(&g,&m,i)==0.0{assert_eq!(a[i],y[i]);}}
            assert!(a.iter().zip(&y).any(|(a,b)|a!=b));
        });
    }
}

#[cfg(test)]
mod v6_packed_analysis_tests{
    use super::*;
    #[test]
    fn packed_analysis_retains_gaussian_and_odd_tail(){
        for s in [Shape{h:9,w:1135},Shape{h:10,w:1135}]{
            let a:Vec<f64>=(0..s.len()).map(|i|(i*7919%65536) as f64).collect();
            for (sy,sx) in [(1.2,5.0),(1.4,6.0)]{
                let b=blur(&a,s,sy,sx,R);
                let c=analysis_blur_packed(&a,s,sy,sx);
                assert!(b.iter().zip(&c).all(|(x,y)|(x-y).abs()<1e-7));
            }
            let y:Vec<u16>=a.iter().map(|&v|v as u16).collect();
            let c:Vec<u16>=(0..s.len()).map(|i|[42767,32767,22767,32767][(i%s.w)%4]).collect();
            with_fft_gaussian(true,||{
                let (ch,amp,u)=v6_analysis(&y,&c,s,true,false);
                let (ch2,amp2,u2)=v6_analysis(&y,&c,s,true,true);
                assert!(ch.iter().zip(&ch2).all(|(x,y)|(x-y).abs()<1e-7));
                assert!(amp.iter().zip(&amp2).all(|(x,y)|(x-y).abs()<1e-7));
                assert!(u.iter().zip(&u2).all(|(x,y)|(*x-*y).norm()<1e-8));
            });
        }
    }
}

#[cfg(test)]
mod shared_temporal_tests{
    use super::*;
    #[test]
    fn shared_temporal_matches_original_bands_at_edges_and_odd_tail(){
        for s in [Shape{h:9,w:1135},Shape{h:10,w:1135},Shape{h:5,w:127}]{
            let input:Vec<f64>=(0..s.len()).map(|i|(i*7919%65536) as f64+0.25*(i as f64).sin()).collect();
            with_fft_gaussian(true,||{
                let (a,b)=hp_envelope_rows(&input,s,(1.881/FS,9.0),Some((3.135/FS,8.0)),true,None);
                let (c,d)=shared_temporal_envelopes(&input,s,0,s.h,0,s.w);
                for (x,y) in a.iter().zip(&c).chain(b.iter().zip(&d)){
                    assert!((*x-*y).norm()<1e-6,"Shared temporal envelope error: {:?}",*x-*y);
                }
                let (c,d)=shared_temporal_envelopes(&input,s,1,s.h-1,12,s.w-8);
                for r in 1..s.h-1{
                    for x in 12..s.w-8{
                        let i=r*s.w+x;
                        assert!((a[i]-c[i]).norm()<1e-6);
                        assert!((b[i]-d[i]).norm()<1e-6);
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod shared_spatial_tests{
    use super::*;
    #[test]
    fn three_fixed_envelopes_match_nearest_reference(){
        let bands=[(0.627/FS,19.0),(1.26/FS,13.0),(2.51/FS,9.0)];
        for w in [127,1135]{
            let input:Vec<_>=(0..w).map(|x|(x*7919%65536) as f64+0.25*(x as f64).sin()).collect();
            with_fft_gaussian(true,||{
                let plan=MultiEnvelopePlan::<3>::new(w,bands);
                let mut scratch=plan.scratch();
                plan.forward_row(&input,&mut scratch);
                let mut actual=vec![C::default();w];
                let mut expected=actual.clone();
                for (i,(cycles,sigma)) in bands.into_iter().enumerate(){
                    let carr=carrier(w,cycles);
                    let modulated:Vec<_>=input.iter().zip(&carr).map(|(&v,&c)|c*v).collect();
                    let f=ComplexRowFilter::new(w,sigma,N);
                    f.apply(&modulated,&mut expected,&mut f.scratch());
                    plan.nearest_band(i,&input,&mut actual,0,w,&mut scratch);
                    assert!(actual.iter().zip(&expected).all(|(a,b)|(*a-*b).norm()<1e-6));
                }
            });
        }
    }
}

#[cfg(test)]
mod combined_temporal_tests{
    use super::*;
    #[test]
    fn combined_highpass_and_envelope_preserve_reflected_edges(){
        for s in [Shape{h:9,w:1135},Shape{h:10,w:1135},Shape{h:5,w:127},Shape{h:3,w:17}]{
            let input:Vec<f64>=(0..s.len()).map(|i|(i*7919%65536) as f64+0.25*(i as f64).sin()).collect();
            with_fft_gaussian(true,||{
                let (a,b)=hp_envelope_rows(&input,s,(1.881/FS,9.0),Some((3.135/FS,8.0)),true,None);
                let (c,d)=combined_temporal_envelopes(&input,s,0,s.h,0,s.w);
                for (x,y) in a.iter().zip(&c).chain(b.iter().zip(&d)){
                    assert!((*x-*y).norm()<1e-6,"Combined temporal envelope error: {:?}",*x-*y);
                }
                let x0=if s.w==1135{185}else{1};
                let x1=if s.w==1135{1107}else{s.w-1};
                let (c,d)=combined_temporal_envelopes(&input,s,1,s.h-1,x0,x1);
                for r in 1..s.h-1{for x in x0..x1{
                    let i=r*s.w+x;
                    assert!((a[i]-c[i]).norm()<1e-6);
                    assert!((b[i]-d[i]).norm()<1e-6);
                }}
            });
        }
    }
}

#[cfg(test)]
mod sparse_v6_tests{
    use super::*;
    #[test]
    fn sparse_analysis_preserves_all_consumed_phase_rows_and_gates(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+3500.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|{
            if (70..95).contains(&(i/s.w))||(220..235).contains(&(i/s.w)){[42767,32767,22767,32767][(i%s.w)%4]}else{32767}
        }).collect();
        let mut m=FieldMeta::default();m.dropouts.field_line.push(80);
        with_fft_gaussian(true,||{
            let (ch,amp,u)=v6_analysis(&y,&c,s,true,true);
            let (ch2,amp2,u2)=sparse_v6_analysis(&y,&c,&m,&g,true);
            assert_eq!(ch,ch2);
            let needed=phase_rows(&ch,&m,&g,3500.0);
            assert!(needed.iter().any(|&v|v));
            assert!(needed.iter().any(|&v|!v));
            for (ct,cs,at,as_) in [(3500.0,8500.0,850.0,2300.0),(4200.0,7000.0,1000.0,2200.0)]{
                let a=weights_rows(&ch,&amp,&m,&g,ct,cs,at,as_);
                let b=weights_rows(&ch2,&amp2,&m,&g,ct,cs,at,as_);
                assert!(a.iter().zip(&b).all(|(a,b)|(a-b).abs()<1e-10));
                for r in 0..s.h{
                    if a[r*s.w..(r+1)*s.w].iter().any(|&v|v>0.0){
                        assert_eq!(&u[r*s.w..(r+1)*s.w],&u2[r*s.w..(r+1)*s.w]);
                    }
                }
            }
            let a=prepare_v6(&y,&c,&m,&g,true,true,true,true,true,false);
            let b=prepare_v6(&y,&c,&m,&g,true,true,true,true,true,true);
            assert_eq!(finish(&a,&[],&g),finish(&b,&[],&g));
        });
    }
}
