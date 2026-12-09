//! Native VHS crosshatch correction library; independent of CLI, GUI and TBC I/O.
mod dsp;
mod ntsc;
mod pal;
pub mod tbc;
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
#[derive(Clone, Copy, Debug)]
pub struct Options {pub ntsc_strength:f64,pub ntsc_coherent:f64,pub ntsc_residual:f64,pub pal_temporal:bool,pub fft_gaussian:bool,pub fast_norm:bool,pub symmetric_fir:bool,pub ntsc_r3:bool,pub fused_rows:bool,pub auto_r4:bool,pub pal_pair_cache:bool,pub pal_fused_v4:bool,pub pal_fused_pairs:bool,pub pal_half_notch:bool,pub pal_fused_v3:bool,pub pal_fused_v5:bool,pub pal_simd_sos:bool,pub pal_packed_highpass:bool,pub pal_sparse_phase:bool,pub pal_pipeline:bool,pub pal_fused_analysis:bool,pub pal_shared_analysis:bool,pub pal_shared_chroma:bool,pub pal_prefetch:bool,pub pal_packed_notch:bool,pub pal_harmonic_simd:bool,pub pal_v6:bool,pub pal_v6_packed_analysis:bool,pub pal_v6_shared_temporal:bool,pub pal_v6_shared_spatial:bool,pub pal_v6_combined_temporal:bool,pub pal_v6_sparse_analysis:bool}
impl Default for Options {fn default()->Self {Self{ntsc_strength:1.0,ntsc_coherent:0.0,ntsc_residual:1.0,pal_temporal:true,fft_gaussian:false,fast_norm:false,symmetric_fir:false,ntsc_r3:false,fused_rows:false,auto_r4:false,pal_pair_cache:false,pal_fused_v4:false,pal_fused_pairs:false,pal_half_notch:false,pal_fused_v3:false,pal_fused_v5:false,pal_simd_sos:false,pal_packed_highpass:false,pal_sparse_phase:false,pal_pipeline:false,pal_fused_analysis:false,pal_shared_analysis:false,pal_shared_chroma:false,pal_prefetch:false,pal_packed_notch:false,pal_harmonic_simd:false,pal_v6:false,pal_v6_packed_analysis:false,pal_v6_shared_temporal:false,pal_v6_shared_spatial:false,pal_v6_combined_temporal:false,pal_v6_sparse_analysis:false}}}
impl Options {
    /// Resolve application defaults only for NTSC R4. Library defaults
    /// retain the original numerical reference for embedding and tests.
    pub fn resolved(mut self,system:System)->Self{
        if self.auto_r4 && system==System::NTSC && !self.ntsc_r3{
            self.fft_gaussian=true;
            self.fast_norm=true;
            self.fused_rows=true;
        }
        if self.pal_v6&&system==System::PAL{
            self.fft_gaussian=true;self.fast_norm=true;self.fused_rows=true;
            self.pal_half_notch=true;self.pal_packed_notch=true;
        }
        self.auto_r4=false;
        self
    }
    pub fn validate(&self)->anyhow::Result<()> {
    anyhow::ensure!([self.ntsc_strength,self.ntsc_coherent,self.ntsc_residual].iter().all(|v|(0.0..=1.0).contains(v)),"NTSC strengths must be in 0..1");Ok(())
}}
fn valid_row(meta:&FieldMeta,r:usize)->bool{
    !meta.dropouts.field_line.iter().any(|&v|r>=v.saturating_sub(2)&&r<v.saturating_add(2))
}
fn gate(g:&Geometry,m:&FieldMeta,i:usize)->f64{
    let r=i/g.width;let x=i%g.width;let (top,bottom)=g.bounds();
    if r<top||r>=bottom||x<g.x0||x>=g.x1||!valid_row(m,r){0.0}
    else {((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)}
}
pub struct Corrector {geometry:Geometry,options:Options}
pub enum Prepared {Ntsc(Vec<u16>),Pal(pal::Prepared)}
impl Corrector {
    pub fn new(geometry:Geometry,options:Options)->anyhow::Result<Self>{geometry.validate()?;let options=options.resolved(geometry.system);options.validate()?;anyhow::ensure!(!options.symmetric_fir||geometry.system==System::NTSC,"Symmetric FIR is currently NTSC-only");anyhow::ensure!(!options.fused_rows||!options.ntsc_r3,"Fused rows require single-pass R4");anyhow::ensure!(!options.pal_pair_cache||(geometry.system==System::PAL&&options.pal_temporal),"PAL pair cache requires PAL V5");anyhow::ensure!(!options.pal_fused_v4||geometry.system==System::PAL,"Fused V4 requires PAL");anyhow::ensure!(!options.pal_fused_pairs||options.pal_pair_cache,"Fused PAL pairs require PAL pair cache");anyhow::ensure!(!options.pal_half_notch||geometry.system==System::PAL,"Half-spectrum notch requires PAL");anyhow::ensure!(!options.pal_fused_v3||geometry.system==System::PAL,"Fused V3 requires PAL");anyhow::ensure!(!options.pal_fused_v5||(geometry.system==System::PAL&&options.pal_temporal),"Fused V5 requires PAL V5");anyhow::ensure!(!options.pal_simd_sos||(geometry.system==System::PAL&&options.pal_fused_v4),"SIMD SOS requires PAL fused V4");anyhow::ensure!(!options.pal_packed_highpass||(geometry.system==System::PAL&&options.pal_fused_v5&&options.fft_gaussian),"Packed highpass requires PAL fused V5 and FFT Gaussian");anyhow::ensure!(!options.pal_sparse_phase||(geometry.system==System::PAL&&options.pal_fused_v4&&options.pal_fused_v5&&options.fused_rows),"Sparse phase requires PAL fused rows, V4 and V5");anyhow::ensure!(!options.pal_pipeline||geometry.system==System::PAL,"PAL pipeline requires PAL");anyhow::ensure!(!options.pal_fused_analysis||geometry.system==System::PAL,"Fused analysis requires PAL");anyhow::ensure!(!options.pal_shared_analysis||(geometry.system==System::PAL&&options.pal_temporal&&!options.pal_sparse_phase),"Shared analysis requires PAL V5 without sparse phase");anyhow::ensure!(!options.pal_shared_chroma||options.pal_shared_analysis,"Shared chroma requires PAL shared analysis");anyhow::ensure!(!options.pal_prefetch||(geometry.system==System::PAL&&!options.pal_pipeline),"PAL prefetch requires PAL without overlapped DSP pipeline");anyhow::ensure!(!options.pal_packed_notch||options.pal_half_notch,"Packed notch requires PAL half-spectrum notch");anyhow::ensure!(!options.pal_harmonic_simd||(options.pal_fused_v4&&!options.pal_simd_sos),"Harmonic SIMD requires PAL fused V4 without four-row SIMD SOS");anyhow::ensure!(!options.pal_v6||(geometry.system==System::PAL&&options.pal_temporal&&!options.pal_shared_analysis&&!options.pal_shared_chroma&&!options.pal_fused_v3&&!options.pal_fused_v4&&!options.pal_fused_v5&&!options.pal_sparse_phase&&!options.pal_fused_analysis),"PAL V6 is a separate temporal engine; do not combine with legacy PAL spatial/analysis flags");anyhow::ensure!(!options.pal_v6_packed_analysis||options.pal_v6,"Packed analysis requires PAL V6");anyhow::ensure!(!options.pal_v6_shared_temporal||options.pal_v6,"Shared temporal FFT requires PAL V6");anyhow::ensure!(!options.pal_v6_shared_spatial||options.pal_v6,"Shared spatial FFT requires PAL V6");anyhow::ensure!(!options.pal_v6_combined_temporal||options.pal_v6_shared_temporal,"Combined temporal requires V6 shared temporal");anyhow::ensure!(!options.pal_v6_sparse_analysis||options.pal_v6_packed_analysis,"Sparse V6 analysis requires packed V6 analysis");Ok(Self{geometry,options})}
    pub fn geometry(&self)->&Geometry{&self.geometry}
    pub fn options(&self)->Options{self.options}
    /// Prepare a field once. PAL temporal context may reuse this result.
    pub fn prepare(&self,y:&[u16],c:&[u16],meta:&FieldMeta)->anyhow::Result<Prepared>{
        Ok(self.prepare_timed(y,c,meta)?.0)
    }
    pub(crate) fn prepare_timed(&self,y:&[u16],c:&[u16],meta:&FieldMeta)->anyhow::Result<(Prepared,[f64;3])>{
        anyhow::ensure!(y.len()==self.geometry.samples()&&c.len()==y.len(),"Invalid field length");
        Ok(match self.geometry.system {
            System::NTSC=>{
                let (out,times)=dsp::with_symmetric_fir(self.options.symmetric_fir,||dsp::with_fft_gaussian(self.options.fft_gaussian,||if self.options.ntsc_r3{ntsc::correct_timed(y,c,meta,&self.geometry,self.options)}else{ntsc::correct_r4(y,c,meta,&self.geometry,self.options)}));
                (Prepared::Ntsc(out),times)
            },
            System::PAL if self.options.pal_v6=>(Prepared::Pal(dsp::with_fft_gaussian(true,||pal::prepare_v6(y,c,meta,&self.geometry,self.options.fast_norm,self.options.pal_v6_packed_analysis,self.options.pal_v6_shared_temporal,self.options.pal_v6_shared_spatial,self.options.pal_v6_combined_temporal,self.options.pal_v6_sparse_analysis))),[0.0;3]),
            System::PAL=>(Prepared::Pal(dsp::with_fft_gaussian(self.options.fft_gaussian,||pal::prepare(y,c,meta,&self.geometry,self.options.pal_temporal,self.options.fused_rows,self.options.pal_fused_v4,self.options.pal_half_notch,self.options.pal_fused_v3,self.options.pal_fused_v5,self.options.pal_simd_sos,self.options.fast_norm,self.options.pal_packed_highpass,self.options.pal_sparse_phase,self.options.pal_fused_analysis,self.options.pal_shared_analysis,self.options.pal_shared_chroma,self.options.pal_packed_notch,self.options.pal_harmonic_simd))),[0.0;3])
        })
    }
    /// Neighbors must be same-parity, nonduplicate fields at distances 2 or 4.
    /// Caller supplies them in chronological order, as in the V5 reference.
    pub fn finish(&self,field:&Prepared,neighbors:&[(&Prepared,usize)])->Vec<u16>{
        match field {
            Prepared::Ntsc(y)=>y.clone(),
            Prepared::Pal(p)=>{let neighbors:Vec<_>=neighbors.iter().filter_map(|(p,d)|match p{Prepared::Pal(v) if *d==2||*d==4=>Some((v,*d)),_=>None}).collect();pal::finish(p,&neighbors,&self.geometry)}
        }
    }
}
