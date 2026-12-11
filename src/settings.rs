//! Validated, portable PAL detail-notch parameters.
use anyhow::{ensure,Result};
use serde::{Deserialize,Serialize};
#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PalSettings {
    pub center_mhz:f64,
    pub horizontal_width_mhz:f64,
    pub vertical_center:f64,
    pub vertical_width:f64,
    pub strength:f64,
    pub order:i32,
    pub chroma_threshold:f64,
    pub chroma_ramp:f64,
}
impl Default for PalSettings {
    fn default()->Self {Self{center_mhz:1.254,horizontal_width_mhz:0.14,
        vertical_center:0.25,vertical_width:0.035,strength:0.99,order:4,
        chroma_threshold:300.0,chroma_ramp:1500.0}}
}
impl PalSettings {
    pub fn validate(&self)->Result<()> {
        ensure!((0.2..=4.5).contains(&self.center_mhz),"Center frequency must be 0.2–4.5 MHz");
        ensure!((0.01..=0.5).contains(&self.horizontal_width_mhz),"Horizontal width must be 0.01–0.5 MHz");
        ensure!((0.0..=0.5).contains(&self.vertical_center),"Vertical center must be 0–0.5 cycles/line");
        ensure!((0.005..=0.2).contains(&self.vertical_width),"Vertical width must be 0.005–0.2 cycles/line");
        ensure!((0.0..=0.99).contains(&self.strength),"Strength must be 0–0.99");
        ensure!([2,4,6,8].contains(&self.order),"Order must be 2, 4, 6 or 8");
        ensure!((0.0..=15000.0).contains(&self.chroma_threshold),"Invalid chroma threshold");
        ensure!((1.0..=15000.0).contains(&self.chroma_ramp),"Invalid chroma ramp");
        Ok(())
    }
    pub fn from_json(json:&str)->Result<Self>{let p:Self=serde_json::from_str(json)?;p.validate()?;Ok(p)}
    pub(crate) fn mask_key(&self)->[u64;6]{[self.center_mhz.to_bits(),self.horizontal_width_mhz.to_bits(),
        self.vertical_center.to_bits(),self.vertical_width.to_bits(),self.strength.to_bits(),self.order as u64]}
}
