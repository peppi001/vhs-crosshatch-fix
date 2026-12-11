//! Optional post-crosshatch, same-parity luma noise reduction.
//! No recursive averaging: every reference is the original corrected field.
use crate::{Geometry,FieldMeta,valid_row};
use rayon::prelude::*;
use serde::{Deserialize,Serialize};
use anyhow::{ensure,Result};

#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoiseSettings {
    pub enabled:bool,
    pub temporal_strength:f64,
    pub spatial_strength:f64,
    pub motion_protection:f64,
    pub radius:usize,
    pub auto_noise:bool,
    pub noise_sigma:f64,
}
impl Default for NoiseSettings{
    fn default()->Self{Self{enabled:false,temporal_strength:0.5,spatial_strength:0.15,
        motion_protection:0.75,radius:2,auto_noise:true,noise_sigma:600.0}}
}
impl NoiseSettings{
    pub fn validate(&self)->Result<()>{
        for v in [self.temporal_strength,self.spatial_strength,self.motion_protection]{
            ensure!((0.0..=1.0).contains(&v),"Noise strengths must be between zero and one");
        }
        ensure!((1..=4).contains(&self.radius),"Noise radius must be 1–4");
        ensure!((50.0..=4000.0).contains(&self.noise_sigma),"Noise sigma must be 50–4000 ADC counts");
        Ok(())
    }
    pub fn from_json(s:&str)->Result<Self>{let p:Self=serde_json::from_str(s)?;p.validate()?;Ok(p)}
    pub fn active(&self)->bool{self.enabled&&(self.temporal_strength>0.0||self.spatial_strength>0.0)}
    pub(crate) fn reach(&self)->usize{if self.active()&&self.temporal_strength>0.0{2*self.radius}else{0}}
}
pub(crate) fn neighbors(meta:&[FieldMeta],i:usize,p:NoiseSettings)->Vec<usize>{
    if meta[i].is_duplicate_field{return Vec::new()}
    let reach=p.reach();
    (i.saturating_sub(reach)..=i.saturating_add(reach).min(meta.len()-1))
        .filter(|&j|j!=i&&i.abs_diff(j)%2==0&&meta[i].is_first_field==meta[j].is_first_field&&!meta[j].is_duplicate_field).collect()
}
fn estimate(y:&[u16],g:&Geometry,m:&FieldMeta)->f64{
    // Robust MAD of horizontal second differences. Reject strong curvature;
    // sqrt(6) accounts for the [1,-2,1] noise gain. Correlated VHS noise and
    // detailed scenes make this an estimate rather than a calibrated meter.
    let (top,bottom)=g.bounds();
    let mut v=Vec::new();
    for r in (top+1..bottom-1).step_by(3){
        if !valid_row(m,r){continue}
        for x in (g.x0+2..g.x1-2).step_by(5){
            let i=r*g.width+x;
            let d=(y[i-1] as f64-2.0*y[i] as f64+y[i+1] as f64).abs();
            if d<10000.0{v.push(d);}
        }
    }
    if v.is_empty(){return 600.0}
    let mid=v.len()/2;
    v.select_nth_unstable_by(mid,f64::total_cmp);
    (v[mid]/(0.67448975*6.0_f64.sqrt())).clamp(50.0,4000.0)
}
fn guide(y:&[u16],g:&Geometry)->Vec<f64>{
    // Separable 5-by-3 local mean for motion detection, never directly
    // substituted for the actual picture.
    let mut horizontal=vec![0.0;g.samples()];
    horizontal.par_chunks_mut(g.width).enumerate().for_each(|(r,row)|{
        for x in g.x0..g.x1{
            let lo=x.saturating_sub(2).max(g.x0);
            let hi=(x+2).min(g.x1-1);
            row[x]=y[r*g.width+lo..=r*g.width+hi].iter().map(|&v|v as f64).sum::<f64>()/(hi-lo+1) as f64;
        }
    });
    let (top,bottom)=g.bounds();
    let mut out=vec![0.0;g.samples()];
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,row)|{
        if r<top||r>=bottom{return}
        let a=r.saturating_sub(1).max(top);let b=(r+1).min(bottom-1);
        for x in g.x0..g.x1{
            row[x]=(a..=b).map(|k|horizontal[k*g.width+x]).sum::<f64>()/(b-a+1) as f64;
        }
    });
    out
}
fn fade(g:&Geometry,r:usize,x:usize)->f64{
    let (top,bottom)=g.bounds();
    ((r-top).min(bottom-1-r) as f64/6.0).min(1.0)*
        ((x-g.x0).min(g.x1-1-x) as f64/12.0).min(1.0)
}
fn quantize(v:f64)->u16{v.round_ties_even().clamp(0.0,65535.0) as u16}
pub(crate) fn correct(y:&[u16],m:&FieldMeta,refs:&[(&[u16],&FieldMeta)],g:&Geometry,p:NoiseSettings)->Vec<u16>{
    if !p.active(){return y.to_vec()}
    let sigma=if p.auto_noise{estimate(y,g,m)}else{p.noise_sigma};
    let (top,bottom)=g.bounds();
    let threshold=sigma*(4.5-2.5*p.motion_protection);
    let center=if p.temporal_strength>0.0&&!refs.is_empty(){guide(y,g)}else{Vec::new()};
    let guides:Vec<_>=if center.is_empty(){Vec::new()}else{
        refs.iter().filter_map(|&(other,meta)|{
            let q=guide(other,g);
            // Reject scene changes globally, then protect motion locally.
            let (mut changed,mut count)=(0usize,0usize);
            for r in (top+1..bottom-1).step_by(4){
                if !valid_row(m,r)||!valid_row(meta,r){continue}
                for x in (g.x0+8..g.x1-8).step_by(8){
                    let i=r*g.width+x;
                    changed+=usize::from((center[i]-q[i]).abs()>threshold.max(1800.0)*2.0);
                    count+=1;
                }
            }
            if count==0||changed*100>count*35{None}else{Some((other,meta,q))}
        }).collect()
    };
    let mut temporal:Vec<f64>=y.iter().map(|&v|v as f64).collect();
    if !guides.is_empty(){
        temporal.par_chunks_mut(g.width).enumerate().for_each(|(r,row)|{
            if r<top||r>=bottom||!valid_row(m,r){return}
            for x in g.x0..g.x1{
                let i=r*g.width+x;
                let v=y[i] as f64;
                let(mut sum,mut weight)=(v,1.0);
                for (other,meta,q) in &guides{
                    if !valid_row(meta,r){continue}
                    // Gate the mean difference AND the actual sample difference.
                    // A 3x3 maximum prevents borrowing across nearby moving edges.
                    let mut delta=0.0_f64;
                    for rr in r.saturating_sub(1).max(top)..=(r+1).min(bottom-1){
                        for xx in x.saturating_sub(2).max(g.x0)..=(x+2).min(g.x1-1){
                            let k=rr*g.width+xx;
                            delta=delta.max((center[k]-q[k]).abs());
                        }
                    }
                    let local=(1.0-delta/threshold.max(1.0)).clamp(0.0,1.0);
                    let diff=(other[i] as f64-v).abs();
                    let sample=(1.0-diff/(sigma*6.0)).clamp(0.0,1.0);
                    let w=local*local*sample;
                    sum+=w*other[i] as f64;weight+=w;
                }
                row[x]=v+p.temporal_strength*fade(g,r,x)*(sum/weight-v);
            }
        });
    }
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,row)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        for x in g.x0..g.x1{
            let i=r*g.width+x;
            let v=temporal[i];
            let mut value=v;
            if p.spatial_strength>0.0{
                let (mut sum,mut weight)=(v,1.0);
                // Small edge-aware neighborhood, with no cross-parity mixing.
                for (dr,dx) in [(0isize,-1isize),(0,1),(-1,0),(1,0),(0,-2),(0,2)]{
                    let Some(rr)=r.checked_add_signed(dr)else{continue};
                    let Some(xx)=x.checked_add_signed(dx)else{continue};
                    if rr<top||rr>=bottom||xx<g.x0||xx>=g.x1||!valid_row(m,rr){continue}
                    let a=temporal[rr*g.width+xx];
                    let w=(1.0-(a-v).abs()/(sigma*3.0)).clamp(0.0,1.0).powi(2);
                    sum+=w*a;weight+=w;
                }
                value+=p.spatial_strength*fade(g,r,x)*(sum/weight-v);
            }
            row[x]=quantize(value);
        }
    });
    out
}

#[cfg(test)]
mod tests{
    use super::*;
    fn geometry()->Geometry{Geometry{system:crate::System::NTSC,width:910,height:263,sample_rate:14318181.818,x0:134,x1:894}}
    #[test]
    fn bypass_static_noise_and_scene_cut(){
        let g=geometry();let m=FieldMeta::default();
        let mut state=1234567u32;
        let mut make=||->Vec<u16>{(0..g.samples()).map(|i|{
            state=state.wrapping_mul(1664525).wrapping_add(1013904223);
            let base=if i%g.width<500{25000}else{40000};
            (base+((state>>16)%1601) as i32-800) as u16
        }).collect()};
        let y=make();let a=make();let b=make();
        let refs=[(a.as_slice(),&m),(b.as_slice(),&m)];
        let mut p=NoiseSettings{enabled:true,temporal_strength:1.0,spatial_strength:0.0,auto_noise:false,noise_sigma:600.0,..Default::default()};
        assert_eq!(correct(&y,&m,&refs,&g,NoiseSettings::default()),y);
        let z=correct(&y,&m,&refs,&g,p);
        let mse=|v:&[u16]|(40..220).map(|r|(180..450).map(|x|(v[r*g.width+x] as f64-25000.0).powi(2)).sum::<f64>()).sum::<f64>();
        assert!(mse(&z)<mse(&y)*0.90);
        let cut=vec![52000;g.samples()];
        assert_eq!(correct(&y,&m,&[(&cut,&m)],&g,p),y);
        let (top,bottom)=g.bounds();
        for i in 0..g.samples(){let r=i/g.width;let x=i%g.width;if r<top||r>=bottom||x<=g.x0||x>=g.x1-1{assert_eq!(z[i],y[i]);}}
        p.temporal_strength=0.0;p.spatial_strength=1.0;
        assert!(mse(&correct(&y,&m,&[],&g,p))<mse(&y));
    }
}
