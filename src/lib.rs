//! Native VHS crosshatch correction library; independent of CLI, GUI and TBC I/O.
mod chroma_copy;
mod preview_color;
mod chroma_adjust;
pub use chroma_adjust::ChromaSettings;
mod denoise;
mod deringing;
pub use deringing::DeringingSettings;
pub use denoise::NoiseSettings;
mod dsp;
mod ntsc;
mod pal;
pub mod tbc;
mod settings;
pub use settings::{PalBand,PalSettings,PAL_HARMONICS};
use dsp::Shape;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum System { PAL, NTSC }
#[derive(Clone, Debug)]
pub struct Geometry {
    pub system:System, pub width:usize, pub height:usize,
    pub sample_rate:f64, pub x0:usize, pub x1:usize
}
impl Geometry {
    pub fn validate(&self)->anyhow::Result<()> {
        use anyhow::ensure;
        match self.system {
            System::PAL=>ensure!(self.width==1135 && self.height==313 && (self.sample_rate-17734375.0).abs()<5.0 && self.x0==185 && self.x1==1107,"Unsupported PAL geometry"),
            System::NTSC=>ensure!(self.width==910 && (262..=263).contains(&self.height) && (self.sample_rate-14318181.818).abs()<5.0 && (100..=200).contains(&self.x0) && self.x1>=800 && self.x1<=self.width && self.x1-self.x0>=650,"Unsupported NTSC geometry")
        } Ok(())
    }
    fn shape(&self)->Shape {Shape{h:self.height,w:self.width}}
    fn bounds(&self)->(usize,usize){match self.system{System::PAL=>(23,310),System::NTSC=>(24,self.height-4)}}
    pub fn samples(&self)->usize {self.width*self.height}
    pub fn field_rate(&self)->f64 {match self.system{System::PAL=>50.0,System::NTSC=>60000.0/1001.0}}
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all="camelCase")]
pub struct Dropouts {#[serde(default)] pub field_line:Vec<usize>}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all="camelCase")]
pub struct FieldMeta {
    pub is_first_field:bool,
    #[serde(default)] pub is_duplicate_field:bool,
    #[serde(default, rename="dropOuts")] pub dropouts:Dropouts,
}
fn valid_row(meta:&FieldMeta,r:usize)->bool{
    !meta.dropouts.field_line.iter().any(|&v|r>=v.saturating_sub(2)&&r<v.saturating_add(2))
}
#[cfg(test)]
fn gate(g:&Geometry,m:&FieldMeta,i:usize)->f64{
    let r=i/g.width;let x=i%g.width;let (top,bottom)=g.bounds();
    if r<top||r>=bottom||x<g.x0||x>=g.x1||!valid_row(m,r){0.0}
    else {((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)}
}
pub struct Corrector {geometry:Geometry,pal_extreme:bool,pal_settings:Option<PalSettings>}
pub enum Prepared {Ntsc(Vec<u16>),PalDetail(Vec<u16>),Pal(pal::Prepared)}
impl Corrector {
    pub fn new(geometry:Geometry)->anyhow::Result<Self>{
        Self::with_pal_extreme(geometry,false)
    }
    pub fn with_pal_extreme(geometry:Geometry,pal_extreme:bool)->anyhow::Result<Self>{
        Self::with_settings(geometry,pal_extreme,None)
    }
    pub fn with_settings(geometry:Geometry,pal_extreme:bool,pal_settings:Option<PalSettings>)->anyhow::Result<Self>{
        geometry.validate()?;
        anyhow::ensure!(!pal_extreme||geometry.system==System::PAL,"--pal-extreme requires PAL input");
        if let Some(p)=pal_settings{
            anyhow::ensure!(geometry.system==System::PAL&&!pal_extreme,"Custom PAL settings require PAL Detail input");
            p.validate()?;
        }
        Ok(Self{geometry,pal_extreme,pal_settings})
    }
    pub fn geometry(&self)->&Geometry{&self.geometry}
    pub fn pal_extreme(&self)->bool{self.pal_extreme}
    /// Prepare a field once. PAL temporal context may reuse this result.
    pub fn prepare(&self,y:&[u16],c:&[u16],meta:&FieldMeta)->anyhow::Result<Prepared>{
        Ok(self.prepare_timed(y,c,meta)?.0)
    }
    pub(crate) fn prepare_timed(&self,y:&[u16],c:&[u16],meta:&FieldMeta)->anyhow::Result<(Prepared,[f64;3])>{
        anyhow::ensure!(y.len()==self.geometry.samples()&&c.len()==y.len(),"Invalid field length");
        Ok(dsp::with_fft_gaussian(true,||match self.geometry.system {
            System::NTSC=>{
                let (out,times)=ntsc::correct(y,c,meta,&self.geometry);
                (Prepared::Ntsc(out),times)
            },
            System::PAL if !self.pal_extreme=>{
                let (out,times)=pal::correct_detail(y,c,meta,&self.geometry,&self.pal_settings.unwrap_or_default());
                (Prepared::PalDetail(out),times)
            },
            System::PAL=>(Prepared::Pal(pal::prepare(y,c,meta,&self.geometry)),[0.0;3])
        }))
    }
    /// Neighbors must be same-parity, nonduplicate fields at distances 2 or 4.
    /// Caller supplies them in chronological order.
    pub fn finish(&self,field:&Prepared,neighbors:&[(&Prepared,usize)])->Vec<u16>{
        match field {
            Prepared::Ntsc(y)|Prepared::PalDetail(y)=>y.clone(),
            Prepared::Pal(p)=>{
                let neighbors:Vec<_>=neighbors.iter().filter_map(|(p,d)|match p{Prepared::Pal(v) if *d==2||*d==4=>Some((v,*d)),_=>None}).collect();
                pal::finish(p,&neighbors,&self.geometry)
            }
        }
    }
}
