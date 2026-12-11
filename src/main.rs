use anyhow::{Result,bail};
use clap::Parser;
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}}};
use vhs_crosshatch_fix::{PalSettings,NoiseSettings,ChromaSettings,DeringingSettings,tbc::{self,Progress}};
#[cfg(feature="gui")] mod gui;
#[cfg(feature="gui")] mod editor;
mod report;
mod worker;

#[cfg(all(windows,feature="gui"))]
#[link(name="kernel32")]
unsafe extern "system" {
    fn FreeConsole() -> i32;
}

#[cfg(all(windows,feature="gui"))]
#[link(name="user32")]
unsafe extern "system" {
    fn MessageBoxW(window: *mut std::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
}

#[cfg(feature="gui")]
fn launch_gui() -> Result<()> {
    // Older Windows versions ignore the console allocation manifest.
    // Detach only when launching the desktop UI, never for CLI processing.
    #[cfg(windows)]
    unsafe { let _ = FreeConsole(); }
    let result = gui::launch(None);
    #[cfg(windows)]
    if let Err(error) = &result {
        let text: Vec<u16> = format!("{error:#}").encode_utf16().chain(Some(0)).collect();
        let caption: Vec<u16> = "VHS Crosshatch Fix".encode_utf16().chain(Some(0)).collect();
        // Both UTF-16 buffers are NUL-terminated and live through the call.
        unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), 0x10); }
    }
    result
}

#[derive(Parser,Debug)]
#[command(version,about="Native PAL and NTSC VHS TBC crosshatch correction")]
struct Cli{
    /// Input luma TBC (chroma and JSON are discovered automatically).
    input:Option<PathBuf>,
    /// Optional output luma TBC path.
    #[arg(short,long)] output:Option<PathBuf>,
    /// Use the stronger spatial and temporal PAL correction instead of the detail-preserving default.
    #[arg(long)] pal_extreme:bool,
    /// Load custom PAL Detail settings from a JSON profile.
    #[arg(long,requires="input",conflicts_with_all=["pal_extreme","profile_json"])] profile:Option<PathBuf>,
    #[arg(long,hide=true,requires="input",conflicts_with="pal_extreme")] profile_json:Option<String>,
    /// Enable default motion-adaptive luma noise reduction.
    #[arg(long,requires="input",conflicts_with_all=["noise_profile","noise_json"])] noise_reduction:bool,
    /// Load luma noise reduction settings from JSON.
    #[arg(long,requires="input",conflicts_with="noise_json")] noise_profile:Option<PathBuf>,
    #[arg(long,hide=true,requires="input")] noise_json:Option<String>,
    /// Load phase-preserving chroma alignment / edge correction settings.
    #[arg(long,requires="input",conflicts_with="chroma_json")] chroma_profile:Option<PathBuf>,
    #[arg(long,hide=true,requires="input")] chroma_json:Option<String>,
    /// Enable default edge-local luma deringing.
    #[arg(long,requires="input",conflicts_with_all=["deringing_profile","deringing_json"])] deringing:bool,
    /// Load custom luma deringing settings from JSON.
    #[arg(long,requires="input",conflicts_with="deringing_json")] deringing_profile:Option<PathBuf>,
    #[arg(long,hide=true,requires="input")] deringing_json:Option<String>,
}
fn run()->Result<()> {
    let a=Cli::parse();
    let Some(input)=a.input else {
        if a.pal_extreme {bail!("Specify a PAL TBC input with --pal-extreme, or select PAL Extreme in the GUI.");}
        #[cfg(feature="gui")] {return launch_gui();}
        #[cfg(not(feature="gui"))] {bail!("Specify a TBC input or use --help.");}
    };
    let profile=match (a.profile,a.profile_json){
        (Some(path),None)=>Some(PalSettings::from_json(&std::fs::read_to_string(path)?)?),
        (None,Some(json)) if worker::requested()=>Some(PalSettings::from_json(&json)?),
        (None,None)=>None,
        _=>bail!("Invalid profile arguments"),
    };
    let mut job=tbc::production_job_with_settings(input,a.output,a.pal_extreme,profile)?;
    job.noise=match (a.noise_profile,a.noise_json){
        (Some(path),None)=>NoiseSettings::from_json(&std::fs::read_to_string(path)?)?,
        (None,Some(json)) if worker::requested()=>NoiseSettings::from_json(&json)?,
        (None,None)=>NoiseSettings{enabled:a.noise_reduction,..Default::default()},
        _=>bail!("Invalid noise profile arguments"),
    };
    job.chroma_adjust=match (a.chroma_profile,a.chroma_json){
        (Some(path),None)=>ChromaSettings::from_json(&std::fs::read_to_string(path)?)?,
        (None,Some(json)) if worker::requested()=>ChromaSettings::from_json(&json)?,
        (None,None)=>ChromaSettings::default(),
        _=>bail!("Invalid chroma profile arguments"),
    };
    job.deringing=match (a.deringing_profile,a.deringing_json){
        (Some(path),None)=>DeringingSettings::from_json(&std::fs::read_to_string(path)?)?,
        (None,Some(json)) if worker::requested()=>DeringingSettings::from_json(&json)?,
        (None,None)=>DeringingSettings{enabled:a.deringing,..Default::default()},
        _=>bail!("Invalid deringing profile arguments"),
    };
    if worker::requested(){return worker::run(&job);}
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    eprintln!("CPU worker threads: {}",rayon::current_num_threads());
    if let Some(p)=job.pal_settings{eprintln!("Custom PAL settings: {}",serde_json::to_string(&p)?);}
    if job.noise.active(){eprintln!("Luma DNR: {}",serde_json::to_string(&job.noise)?);}
    if job.chroma_adjust.active(){eprintln!("Chroma adjustment: {}",serde_json::to_string(&job.chroma_adjust)?);}
    if job.deringing.active(){eprintln!("Luma deringing: {}",serde_json::to_string(&job.deringing)?);}
    let mut reporter=report::Reporter::new();
    tbc::run(&job,&stop,|p|{
        if let Some(line)=reporter.observe(&p){
            if matches!(p,Progress::Completed{..}){println!("{line}");}
            else{eprintln!("{line}");}
        }
    })?;Ok(())
}
fn main()->std::process::ExitCode {match run(){Ok(())=>std::process::ExitCode::SUCCESS,Err(e)=>{eprintln!("Error: {e:#}");std::process::ExitCode::from(if e.to_string()=="Cancelled"{130}else{1})}}}
