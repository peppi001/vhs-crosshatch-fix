//! Conservative, edge-local cancellation of the measured post-edge luma ringing.
//! Match a damped bipolar residual only after strong, isolated horizontal
//! transitions. No global low-pass, sharpening or recursive feedback.
use crate::{Geometry,FieldMeta,valid_row};
use anyhow::{ensure,Result};
use rayon::prelude::*;
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeringingSettings {
    pub enabled:bool,
    pub strength:f64,
    pub radius:usize,
    pub edge_threshold:f64,
    pub detail_protection:f64,
    pub auto_amplitude:bool,
    pub rebound_fraction:f64,
}
impl Default for DeringingSettings{
    fn default()->Self{Self{enabled:false,strength:0.85,radius:20,edge_threshold:4000.0,
        detail_protection:0.5,auto_amplitude:true,rebound_fraction:0.16}}
}
impl DeringingSettings{
    pub fn validate(&self)->Result<()>{
        ensure!((0.0..=1.0).contains(&self.strength),"Deringing strength must be 0–1");
        ensure!((12..=40).contains(&self.radius),"Deringing radius must be 12–40 samples at PAL rate");
        ensure!((1000.0..=20000.0).contains(&self.edge_threshold),"Invalid edge threshold");
        ensure!((0.0..=1.0).contains(&self.detail_protection),"Detail protection must be 0–1");
        ensure!((0.01..=0.30).contains(&self.rebound_fraction),"Invalid rebound amplitude");
        Ok(())
    }
    pub fn from_json(s:&str)->Result<Self>{let p:Self=serde_json::from_str(s)?;p.validate()?;Ok(p)}
    pub fn active(&self)->bool{self.enabled&&self.strength>0.0}
}
fn mean(a:&[f64])->f64{a.iter().sum::<f64>()/a.len() as f64}
fn span(a:&[f64])->f64{
    let (lo,hi)=a.iter().fold((f64::INFINITY,f64::NEG_INFINITY),|(lo,hi),&v|(lo.min(v),hi.max(v)));
    hi-lo
}
pub(crate) fn correct(y:&[u16],m:&FieldMeta,g:&Geometry,p:DeringingSettings)->Vec<u16>{
    if !p.active(){return y.to_vec()}
    // Settings are expressed in PAL-equivalent samples to preserve the
    // temporal scale at NTSC's lower sample rate.
    let radius=((p.radius as f64*g.sample_rate/17_734_375.0).round() as usize).max(10);
    let scale=radius as f64/20.0;
    let start=(5.0*scale).round().max(3.0) as usize;
    let peak_window=(8.0*scale).round().max(4.0) as usize;
    let gauss=|x:f64,mu:f64,sigma:f64|(-0.5*((x-mu)/sigma).powi(2)).exp();
    let template:Vec<f64>=(start..=radius).map(|t|{
        let x=t as f64/scale;
        (-gauss(x,8.0,1.8)+0.4*gauss(x,12.5,1.6)-0.18*gauss(x,16.0,1.4))
            *((t-start+1) as f64/(2.0*scale)).min(1.0)
            *((radius-t+1) as f64/(3.0*scale)).min(1.0)
    }).collect();
    let energy=template.iter().map(|q|q*q).sum::<f64>();
    let (top,bottom)=g.bounds();
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        // Preserve the vertical transition/blanking, protected dropout rows
        // and a generous horizontal margin around active video.
        if r<top+6||r>=bottom-6||!valid_row(m,r){return}
        let row=&y[r*g.width..(r+1)*g.width];
        let mut s=vec![0.0;g.width];
        for x in g.x0+1..g.x1-1{s[x]=(row[x-1] as f64+2.0*row[x] as f64+row[x+1] as f64)*0.25;}
        let mut d=vec![0.0;g.width];
        for x in g.x0+2..g.x1-2{d[x]=(s[x+1]-s[x-1])*0.5;}
        let margin=radius+8;
        let mut correction=vec![0.0_f64;g.width];
        let mut confidence=vec![0.0_f64;g.width];
        let min_coherence=0.20+0.30*p.detail_protection;
        let max_span=0.45-0.20*p.detail_protection;
        for x in g.x0+margin..g.x1-margin{
            let slope=d[x].abs();
            if slope<550.0||d[x-peak_window..=x+peak_window].iter().any(|v|v.abs()>slope){continue}
            // Break exact ties in favor of the first edge candidate.
            if d[x-peak_window..x].iter().any(|v|v.abs()==slope){continue}
            let left=&s[x-radius-6..=x-radius];
            let right=&s[x+radius+1..x+radius+8];
            let lo=mean(left);let hi=mean(right);
            let a=hi-lo;let amp=a.abs();
            if amp<p.edge_threshold||d[x]*a<=0.0||slope<amp*0.08{continue}
            if span(left)>amp*max_span||span(right)>amp*max_span{continue}
            if (s[x-start]-lo).abs()>amp*0.35||(s[x+start]-hi).abs()>amp*0.35{continue}
            let sign=a.signum();
            let (mut projection,mut residual_energy)=(0.0,0.0);
            let (mut positive,mut npositive)=(0.0,0usize);
            for (j,&q) in template.iter().enumerate(){
                let t=start+j;
                let v=(row[x+t] as f64-hi)*sign;
                projection+=v*q;residual_energy+=v*v;
                if (11.0..=14.0).contains(&(t as f64/scale)){positive+=v;npositive+=1;}
            }
            let estimate=projection/energy;
            if estimate<amp*0.035||estimate>amp*0.40||npositive==0||positive/(npositive as f64) < -amp*0.015{continue}
            let coherence=projection/(residual_energy*energy).sqrt().max(1e-12);
            if coherence<min_coherence{continue}
            let gate=((coherence-min_coherence)/0.25).clamp(0.0,1.0);
            let amplitude=if p.auto_amplitude{estimate.min(amp*0.25)}else{(amp*p.rebound_fraction).min(estimate*1.25)};
            for (j,&q) in template.iter().enumerate(){
                let ix=x+start+j;
                // Overlapping candidates never stack their corrections.
                if gate>confidence[ix]{
                    confidence[ix]=gate;
                    correction[ix]=p.strength*amplitude*gate*sign*q;
                }
            }
        }
        for x in g.x0..g.x1{
            if correction[x]!=0.0{dst[x]=(row[x] as f64-correction[x]).round_ties_even().clamp(0.0,65535.0) as u16;}
        }
    });
    out
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn bypass_clean_edge_and_cancel_bipolar_rebound(){
        let g=Geometry{system:crate::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let m=FieldMeta{dropouts:crate::Dropouts{field_line:vec![120]},..Default::default()};
        let p=DeringingSettings{enabled:true,..Default::default()};
        let clean:Vec<u16>=(0..g.samples()).map(|i|{
            let x=(i%g.width) as f64-500.0;
            (25000.0+20000.0*(0.5+0.5*(x/2.0).tanh())).round() as u16
        }).collect();
        let noisy:Vec<u16>=clean.iter().enumerate().map(|(i,&v)|{
            let t=(i%g.width) as f64-500.0;
            let gauss=|mu:f64,sigma:f64|(-0.5*((t-mu)/sigma).powi(2)).exp();
            (v as f64+3000.0*(-gauss(8.0,1.8)+0.4*gauss(12.5,1.6)-0.18*gauss(16.0,1.4))).round() as u16
        }).collect();
        assert_eq!(correct(&noisy,&m,&g,DeringingSettings::default()),noisy);
        assert_eq!(correct(&clean,&m,&g,p),clean);
        let out=correct(&noisy,&m,&g,p);
        let r=100*g.width;
        let mse=|v:&[u16]|(505..521).map(|x|(v[r+x] as f64-clean[r+x] as f64).powi(2)).sum::<f64>();
        assert!(mse(&out)<mse(&noisy)*0.6);
        for i in 0..g.samples(){let r=i/g.width;let x=i%g.width;if r<29||r>=304||x<505||x>520||!valid_row(&m,r){assert_eq!(out[i],noisy[i]);}}
        assert_eq!(DeringingSettings::from_json(&serde_json::to_string(&p).unwrap()).unwrap(),p);
    }
}
