use anyhow::{Result,bail};
use clap::Parser;
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Instant,Duration}};
use vhs_crosshatch_fix::tbc::{self,Progress};
#[cfg(feature="gui")] mod gui;

#[derive(Parser,Debug)]
#[command(version,about="Native PAL and NTSC VHS TBC crosshatch correction")]
struct Cli{
    /// Input luma TBC (chroma and JSON are discovered automatically).
    input:Option<PathBuf>,
    /// Optional output luma TBC path.
    #[arg(short,long)] output:Option<PathBuf>,
}
fn run()->Result<()> {
    let a=Cli::parse();
    let Some(input)=a.input else {
        #[cfg(feature="gui")] {return gui::launch(None);}
        #[cfg(not(feature="gui"))] {bail!("Specify a TBC input or use --help.");}
    };
    let job=tbc::production_job(input,a.output)?;
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    eprintln!("CPU worker threads: {}",rayon::current_num_threads());
    let mut last=Instant::now();
    let mut last_done=0usize;
    tbc::run_with_output_queue(&job,&stop,true,|p|match p{
        Progress::Started{geometry,fields}=>eprintln!("Profile: {:?} | {}x{} | {} fields | Backend: CPU (Rust)",geometry.system,geometry.width,geometry.height,fields),
        Progress::Fields{done,total,fields_per_second}=>{if done==1||done==total||last.elapsed()>=Duration::from_secs(5){
            let interval=last.elapsed().as_secs_f64().max(0.001);
            let now=(done-last_done) as f64/interval;
            eprintln!("Fields {done}/{total} ({:.2}%) | Now {:.2} fields/s | Avg {:.2} fields/s | ETA {:.0} s",100.0*done as f64/total as f64,now,fields_per_second,(total-done) as f64/fields_per_second);
            last=Instant::now();last_done=done;
        }},
        Progress::LumaProfile{seconds,write_seconds,queue_wait_seconds,drain_seconds,timing}=>{
            eprintln!("Luma processing: {:.3} s | Encode + buffered write/flush: {:.3} s | Read + unpack (batched): {:.3} s | Input wait: {:.3} s",seconds,write_seconds,timing.read_seconds,timing.wait_seconds);
            {
                eprintln!("Output queue send wait: {:.3} s | Final drain: {:.3} s | Writer time overlaps processing",queue_wait_seconds,drain_seconds);
            }
            if timing.fields>0&&timing.pal_stage_seconds.iter().any(|&v|v>0.0){
                eprintln!("PAL full-run stage times (summed elapsed, not wall time):");
                for (name,value) in (["Notch","Shared analysis","Unified spatial","Temporal preparation","Temporal finish"]).iter().zip(timing.pal_stage_seconds){
                    eprintln!("  {name}: {:.3} s | {:.2} ms/field",value,1000.0*value/timing.fields as f64);
                }
            }
        },
        Progress::Chroma{done,total}=>{if done==0||done==total||last.elapsed()>=Duration::from_secs(5){eprintln!("Copy chroma: {done}/{total} ({:.2}%)",100.0*done as f64/total as f64);last=Instant::now();}},
        Progress::Completed{output}=>println!("Completed: {}",output.display()),
    })?;Ok(())
}
fn main()->std::process::ExitCode {match run(){Ok(())=>std::process::ExitCode::SUCCESS,Err(e)=>{eprintln!("Error: {e:#}");std::process::ExitCode::from(if e.to_string()=="Cancelled"{130}else{1})}}}
