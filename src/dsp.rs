//! Shared numerical primitives. Boundary conventions follow SciPy ndimage.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use rustfft::FftPlanner;
use std::ops::{Add, Mul};

#[derive(Clone, Copy)]
pub struct Shape { pub h: usize, pub w: usize }
impl Shape {
    pub fn len(self) -> usize { self.h * self.w }
    pub fn transpose(self) -> Self { Self { h: self.w, w: self.h } }
}
#[derive(Clone, Copy)]
pub enum Boundary { Reflect, Nearest, Mirror }
pub fn index(i: isize, n: usize, b: Boundary) -> usize {
    if n <= 1 { return 0; }
    let n = n as isize;
    match b {
        Boundary::Nearest => i.clamp(0, n-1) as usize,
        Boundary::Reflect => { let j=i.rem_euclid(2*n); if j<n {j as usize} else {(2*n-1-j) as usize} }
        Boundary::Mirror => { let j=i.rem_euclid(2*(n-1)); if j<n {j as usize} else {(2*(n-1)-j) as usize} }
    }
}
pub fn map<T: Sync, U: Send>(a: &[T], f: impl Fn(&T)->U + Sync + Send) -> Vec<U> { a.par_iter().map(f).collect() }
pub fn zip<T: Sync,U: Sync,V: Send>(a:&[T], b:&[U], f:impl Fn(&T,&U)->V+Sync+Send)->Vec<V> {
    a.par_iter().zip(b).map(|(x,y)|f(x,y)).collect()
}
pub fn transpose<T: Copy+Send+Sync>(a:&[T], s:Shape)->Vec<T> {
    (0..s.len()).into_par_iter().map(|i|a[(i%s.h)*s.w+i/s.h]).collect()
}
pub fn gaussian<T>(a:&[T], s:Shape, sigma:f64, vertical:bool, b:Boundary)->Vec<T>
where T: Copy+Default+Send+Sync+Add<Output=T>+Mul<f64,Output=T> {
    if sigma<=0.0 {return a.to_vec()}
    if vertical {return transpose(&gaussian(&transpose(a,s),s.transpose(),sigma,false,b),s.transpose())}
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum(); for v in &mut weights {*v/=sum;}
    let r=radius as usize;
    let lookup:Vec<Vec<usize>>=(0..s.w).map(|x|{
        if x>=r && x+r<s.w {Vec::new()} else {(-radius..=radius).map(|j|index(x as isize+j,s.w,b)).collect()}
    }).collect();
    let mut out=vec![T::default();s.len()];
    out.par_chunks_mut(s.w).zip(a.par_chunks(s.w)).for_each(|(dst,row)| {
        for (x,v) in dst.iter_mut().enumerate() {
            let mut sum=T::default();
            if x>=r && x+r<s.w {
                // Contiguous taps in the interior; identical left-to-right
                // accumulation, without indirect indexing for every tap.
                for (&sample,&k) in row[x-r..=x+r].iter().zip(&weights) {sum=sum+sample*k;}
            } else {
                for (&i,&k) in lookup[x].iter().zip(&weights) {sum=sum+row[i]*k;}
            }
            *v=sum;
        }
    }); out
}
pub fn blur<T>(a:&[T],s:Shape,sy:f64,sx:f64,b:Boundary)->Vec<T>
where T: Copy+Default+Send+Sync+Add<Output=T>+Mul<f64,Output=T> {
    gaussian(&gaussian(a,s,sy,true,b),s,sx,false,b)
}
pub fn max_filter(a:&[f64],s:Shape,hy:usize,hx:usize)->Vec<f64> {
    let horizontal=|a:&[f64],s:Shape,r:usize| -> Vec<f64> {
        (0..s.len()).into_par_iter().map(|i|{
            let x=i%s.w; let row=i/s.w*s.w;
            (x.saturating_sub(r)..=(x+r).min(s.w-1)).map(|j|a[row+j]).fold(f64::NEG_INFINITY,f64::max)
        }).collect()
    };
    let a=horizontal(a,s,hx); transpose(&horizontal(&transpose(&a,s),s.transpose(),hy),s.transpose())
}
pub fn smooth(v:f64)->f64 {let v=v.clamp(0.0,1.0); v*v*(3.0-2.0*v)}
pub fn u16_round(v:f64)->u16 {v.clamp(0.0,65535.0).round_ties_even() as u16}
pub fn real(a:&[u16])->Vec<f64>{map(a,|&v|v as f64)}
pub fn carrier(n:usize,cycles:f64)->Vec<C>{(0..n).map(|i|C::from_polar(1.0,-std::f64::consts::TAU*cycles*i as f64)).collect()}
pub fn modulate(a:&[f64],c:&[C],s:Shape)->Vec<C>{a.par_iter().enumerate().map(|(i,&v)|c[i%s.w]*v).collect()}
pub fn env(a:&[f64],c:&[C],s:Shape,sigma:f64,b:Boundary)->Vec<C>{
    map(&gaussian(&modulate(a,c,s),s,sigma,false,b),|v|*v*2.0)
}
pub fn mag(a:&[C])->Vec<f64>{map(a,|v|v.norm())}
pub fn highpass(a:&[f64],s:Shape,sigma:f64)->Vec<f64>{zip(a,&gaussian(a,s,sigma,false,Boundary::Reflect),|x,y|x-y)}
pub fn line_mode(a:&[C],s:Shape,lag:usize)->Vec<C>{
    a.par_iter().enumerate().map(|(i,&v)|{let r=i/s.w;let x=i%s.w;(v*2.0-a[((r+lag)%s.h)*s.w+x]-a[((r+s.h-lag)%s.h)*s.w+x])*0.25}).collect()
}
pub fn project(a:&[C],s:Shape,mode:f64)->Vec<C>{
    let rot=carrier(s.h,mode);
    let modulated:Vec<_>=a.par_iter().enumerate().map(|(i,v)|*v*rot[i/s.w]).collect();
    gaussian(&modulated,s,2.2,true,Boundary::Reflect).into_par_iter().enumerate().map(|(i,v)|v*rot[i/s.w].conj()).collect()
}
pub fn hilbert_mag(a:&[f64],s:Shape)->Vec<f64>{
    let mut plan=FftPlanner::<f64>::new();let forward=plan.plan_fft_forward(s.w);let inverse=plan.plan_fft_inverse(s.w);
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).zip(a.par_chunks(s.w)).for_each(|(dst,row)|{
        let mut v:Vec<_>=row.iter().map(|&x|C::new(x,0.0)).collect();forward.process(&mut v);
        for (i,x) in v.iter_mut().enumerate(){
            if i==0 || (s.w%2==0 && i==s.w/2) {} else if i<=(s.w-1)/2 {*x*=2.0} else {*x=C::default()}
        } inverse.process(&mut v);for (d,x) in dst.iter_mut().zip(v){*d=x.norm()/s.w as f64;}
    });out
}
fn fft2(a:&mut [C],s:Shape,inverse:bool){
    let mut plan=FftPlanner::<f64>::new();
    let row=if inverse{plan.plan_fft_inverse(s.w)}else{plan.plan_fft_forward(s.w)};
    let col=if inverse{plan.plan_fft_inverse(s.h)}else{plan.plan_fft_forward(s.h)};
    a.par_chunks_mut(s.w).for_each(|r|row.process(r));
    let mut t=transpose(a,s);t.par_chunks_mut(s.h).for_each(|r|col.process(r));a.copy_from_slice(&transpose(&t,s.transpose()));
}
pub fn pal_notch(a:&[f64],s:Shape,fs:f64)->Vec<f64>{
    let p=Shape{h:s.h+48,w:s.w+192};
    let mut v:Vec<_>=(0..p.len()).into_par_iter().map(|i| {
        let y=index((i/p.w) as isize-24,s.h,Boundary::Mirror);
        let x=index((i%p.w) as isize-96,s.w,Boundary::Mirror);C::new(a[y*s.w+x],0.0)
    }).collect();
    fft2(&mut v,p,false);
    v.par_iter_mut().enumerate().for_each(|(i,z)| {
        let y=i/p.w;let x=i%p.w;
        let fy=y.min(p.h-y) as f64/p.h as f64;
        let fx=x.min(p.w-x) as f64*fs/p.w as f64;
        let m1=(-0.5*((fx-1.26)/0.23).powi(2)-0.5*((fy-0.25)/0.075).powi(2)).exp();
        let m2=(-0.5*((fx-2.51)/0.24).powi(2)-0.5*((fy-0.5)/0.18).powi(2)).exp();
        *z*=1.0-(1.0-0.97*m1)*(1.0-0.97*m2);
    });fft2(&mut v,p,true);
    (0..s.len()).into_par_iter().map(|i|v[(i/s.w+24)*p.w+i%s.w+96].re/p.len() as f64).collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn boundaries(){assert_eq!(index(-1,5,Boundary::Reflect),0);assert_eq!(index(-1,5,Boundary::Mirror),1);assert_eq!(index(5,5,Boundary::Reflect),4);}
    #[test] fn constant_gauss(){let a=vec![42.0;30];let b=blur(&a,Shape{h:5,w:6},2.2,12.0,Boundary::Reflect);assert!(b.iter().all(|v|(v-42.0).abs()<1e-10));}
    #[test] fn phase_projection(){let s=Shape{h:48,w:4};let c=carrier(s.h,-0.25);let a:Vec<_>=(0..s.len()).map(|i|c[i/s.w]).collect();let p=project(&a,s,0.25);assert!((p[20*s.w]-a[20*s.w]).norm()<1e-10);}
}
