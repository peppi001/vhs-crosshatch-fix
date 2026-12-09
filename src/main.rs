use anyhow::{Result,bail};
use clap::Parser;
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Instant,Duration}};
use vhs_crosshatch_fix::tbc::{self,Progress};
#[cfg(feature="gui")] mod gui;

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
}
fn run()->Result<()> {
    let a=Cli::parse();
    let Some(input)=a.input else {
        #[cfg(feature="gui")] {return launch_gui();}
        #[cfg(not(feature="gui"))] {bail!("Specify a TBC input or use --help.");}
    };
    let job=tbc::production_job(input,a.output)?;
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    eprintln!("CPU worker threads: {}",rayon::current_num_threads());
    let mut last=Instant::now();
    let mut last_done=0usize;
    tbc::run(&job,&stop,|p|match p{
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
