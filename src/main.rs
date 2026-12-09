use anyhow::{Result,bail};
use clap::{Parser,ValueEnum};
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Instant,Duration}};
use vhs_crosshatch_fix::{Options,tbc::{self,Job,Progress}};
#[cfg(feature="gui")] mod gui;

#[derive(Clone,Copy,Debug,ValueEnum)]
enum Backend{Auto,Cpu}
#[derive(Clone,Copy,Debug,ValueEnum)]
enum Mode{V4,V5}
#[derive(Parser,Debug)]
#[command(version,about="Native CPU-only VHS TBC crosshatch correction")]
struct Cli{
    input:Option<PathBuf>,
    #[arg(long)] gui:bool,
    #[arg(short,long)] output:Option<PathBuf>,
    #[arg(long)] chroma:Option<PathBuf>,
    #[arg(long)] metadata:Option<PathBuf>,
    /// Compatibility option: both auto and cpu select the native CPU engine.
    #[arg(long,value_enum,default_value="cpu",hide=true)] backend:Backend,
    /// Worker threads (0 = automatic).
    #[arg(long,default_value_t=0)] threads:usize,
    /// Concurrent NTSC fields (0 = automatic, 1 = intra-field parallelism only; max 16).
    #[arg(long,default_value_t=0)] parallel_fields:usize,
    /// Disable NTSC batch prefetch for an I/O comparison.
    #[arg(long)] sync_io:bool,
    /// Benchmark N fields without writing output files.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..))] benchmark_fields:Option<u64>,
    /// Unmeasured warm-up fields before benchmarking.
    #[arg(long,default_value_t=12)] warmup:usize,
    #[arg(long,value_enum,default_value="v5")] mode:Mode,
    #[arg(long,default_value_t=1.0)] ntsc_strength:f64,
    #[arg(long,default_value_t=0.0)] ntsc_coherent:f64,
    #[arg(long,default_value_t=1.0)] ntsc_residual:f64,
}
fn run()->Result<()> {
    let a=Cli::parse();
    if a.threads>0 {
        rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global()?;
    }
    if a.gui||a.input.is_none(){
        if a.benchmark_fields.is_some(){bail!("Benchmark requires a TBC input.");}
        #[cfg(feature="gui")] {return gui::launch(a.input);}
        #[cfg(not(feature="gui"))] {bail!("GUI not built. Specify a TBC input or use --help.");}
    }
    let _=a.backend;
    let job=Job{input:a.input.unwrap(),output:a.output,chroma:a.chroma,metadata:a.metadata,parallel_fields:a.parallel_fields,sync_io:a.sync_io,options:Options{ntsc_strength:a.ntsc_strength,ntsc_coherent:a.ntsc_coherent,ntsc_residual:a.ntsc_residual,pal_temporal:matches!(a.mode,Mode::V5)}};
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    eprintln!("CPU worker threads: {}",rayon::current_num_threads());
    if let Some(n)=a.benchmark_fields {
        let n=usize::try_from(n)?;
        let b=tbc::benchmark(&job,&stop,n,a.warmup)?;
        println!("Concurrent fields: {}",b.parallel_fields);
        println!("Profile: {:?} | Warm-up: {} | Measured: {} fields | Elapsed: {:.3} s",b.system,b.warmup,b.fields,b.seconds);
        println!("Benchmark: {:.3} fields/s | {:.2}x real time (includes input reads; no output writes)",b.fields as f64/b.seconds,b.fields as f64/b.seconds/b.field_rate);
        if let Some(t)=b.io_timing {
            println!("Input pipeline: {}",if a.sync_io {"synchronous"} else {"prefetch"});
            println!("Read + unpack: {:.3} s | Input wait: {:.3} s | Filter batches: {:.3} s",t.read_seconds,t.wait_seconds,t.filter_seconds);
            println!("Read + unpack overlaps filtering in prefetch mode; these timings are not additive.");
        }
        return Ok(());
    }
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
