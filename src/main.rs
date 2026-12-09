use anyhow::{Result,bail};
use clap::{Parser,ValueEnum};
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Instant,Duration}};
use vhs_crosshatch_fix::{Options,tbc::{self,Job,Progress}};
#[cfg(feature="gui")] mod gui;

#[derive(Clone,Copy,Debug,ValueEnum)]
enum Backend{Auto,Cpu,Cuda}
#[derive(Clone,Copy,Debug,ValueEnum)]
enum Mode{V4,V5}
#[derive(Parser,Debug)]
#[command(version,about="Native VHS TBC crosshatch correction (Rust CPU port candidate)")]
struct Cli{
    input:Option<PathBuf>,
    #[arg(long)] gui:bool,
    #[arg(short,long)] output:Option<PathBuf>,
    #[arg(long)] chroma:Option<PathBuf>,
    #[arg(long)] metadata:Option<PathBuf>,
    #[arg(long,value_enum,default_value="auto")] backend:Backend,
    #[arg(long,value_enum,default_value="v5")] mode:Mode,
    #[arg(long,default_value_t=1.0)] ntsc_strength:f64,
    #[arg(long,default_value_t=0.0)] ntsc_coherent:f64,
    #[arg(long,default_value_t=1.0)] ntsc_residual:f64,
}
fn run()->Result<()> {
    let a=Cli::parse();
    if a.gui||a.input.is_none(){
        #[cfg(feature="gui")] {return gui::launch(a.input);}
        #[cfg(not(feature="gui"))] {bail!("GUI not built. Specify a TBC input or use --help.");}
    }
    if matches!(a.backend,Backend::Cuda){bail!("Native CUDA backend has not been ported yet. Use --backend cpu.")}
    let job=Job{input:a.input.unwrap(),output:a.output,chroma:a.chroma,metadata:a.metadata,options:Options{ntsc_strength:a.ntsc_strength,ntsc_coherent:a.ntsc_coherent,ntsc_residual:a.ntsc_residual,pal_temporal:matches!(a.mode,Mode::V5)}};
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    let mut last=Instant::now();
    tbc::run(&job,&stop,|p|match p{
        Progress::Started{geometry,fields}=>eprintln!("Profile: {:?} | {}x{} | {} fields | Backend: CPU (Rust)",geometry.system,geometry.width,geometry.height,fields),
        Progress::Fields{done,total,fields_per_second}=>{if done==1||done==total||last.elapsed()>=Duration::from_secs(5){
            eprintln!("Fields {done}/{total} ({:.2}%) | Avg {:.2} fields/s | ETA {:.0} s",100.0*done as f64/total as f64,fields_per_second,(total-done) as f64/fields_per_second);last=Instant::now();
        }},
        Progress::Chroma{done,total}=>{if done==0||done==total||last.elapsed()>=Duration::from_secs(5){eprintln!("Copy chroma: {done}/{total} ({:.2}%)",100.0*done as f64/total as f64);last=Instant::now();}},
        Progress::Completed{output}=>println!("Completed: {}",output.display()),
    })?;Ok(())
}
fn main()->std::process::ExitCode {match run(){Ok(())=>std::process::ExitCode::SUCCESS,Err(e)=>{eprintln!("Error: {e:#}");std::process::ExitCode::from(if e.to_string()=="Cancelled"{130}else{1})}}}
