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
    /// Concurrent fields (0 = automatic, 1 = intra-field parallelism only; max 16 NTSC / 12 PAL).
    #[arg(long,default_value_t=0)] parallel_fields:usize,
    /// Disable NTSC batch prefetch for an I/O comparison.
    #[arg(long)] sync_io:bool,
    /// Overlap luma output with filtering using a bounded writer queue.
    #[arg(long,conflicts_with_all=["sync_io","benchmark_fields","verify_pal_fields","compare_pal_fields","verify_r4_fields","verify_fast_fields","verify_fft_fields","verify_fused_fields"])] async_write:bool,
    /// Use the original R4 numerical path instead of automatic optimization.
    #[arg(long,conflicts_with_all=["fft_gaussian","fast_norm","fused_rows","symmetric_fir"])] reference_dsp:bool,
    /// Row-local modulation (PAL experimental) and R4 vertical projection.
    #[arg(long)] fused_rows:bool,
    /// Compare fused R4 against the original R4 with the same numerical options.
    #[arg(long,conflicts_with_all=["benchmark_fields","verify_r4_fields","verify_fast_fields","verify_fft_fields","ntsc_r3"],value_parser=clap::value_parser!(u64).range(1..))] verify_fused_fields:Option<u64>,
    /// Use the preserved two-pass NTSC R3 reference instead of single-pass R4.
    #[arg(long)] ntsc_r3:bool,
    /// Compare R4 against R3 over N input fields, without writing output files.
    #[arg(long,conflicts_with_all=["benchmark_fields","verify_fast_fields","verify_fft_fields"],value_parser=clap::value_parser!(u64).range(1..))] verify_r4_fields:Option<u64>,
    /// FFT implementation of long Gaussian FIR filters (experimental for PAL).
    #[arg(long)] fft_gaussian:bool,
    /// Experimental bounded-input complex magnitude using sqrt(re*re+im*im).
    #[arg(long)] fast_norm:bool,
    /// Experimental symmetric Gaussian FIR with AVX/FMA (falls back to direct FIR).
    #[arg(long)] symmetric_fir:bool,
    /// Compare standard direct filtering with fast norm and selected Gaussian options over N fields.
    #[arg(long,conflicts_with_all=["benchmark_fields","verify_fft_fields"],value_parser=clap::value_parser!(u64).range(1..))] verify_fast_fields:Option<u64>,
    /// Cache symmetric PAL V5 pair similarities (requires multiple concurrent fields).
    #[arg(long)] pal_pair_cache:bool,
    /// Fuse PAL V4 harmonic demodulation, Gaussian and SOS by row.
    #[arg(long)] pal_fused_v4:bool,
    /// Row-local PAL temporal similarity (requires pair cache).
    #[arg(long,requires="pal_pair_cache")] pal_fused_pairs:bool,
    /// Experimental PAL V2 half-spectrum FFT notch.
    #[arg(long)] pal_half_notch:bool,
    /// Pack pairs of real rows for PAL V2 forward and inverse FFTs.
    #[arg(long,requires="pal_half_notch")] pal_packed_notch:bool,
    /// Compare only the packed notch against the same selected algorithm.
    #[arg(long,requires_all=["verify_pal_fields","pal_packed_notch"])] compare_packed_notch:bool,
    /// Row-local PAL V3 harmonic correction and cached active-area taper.
    #[arg(long)] pal_fused_v3:bool,
    /// Row-local PAL V5 high-pass and temporal envelopes.
    #[arg(long)] pal_fused_v5:bool,
    /// Four-row PAL IIR via AVX, with scalar fallback.
    #[arg(long,requires="pal_fused_v4")] pal_simd_sos:bool,
    /// Process all three V4 harmonics of each row with independent AVX SOS lanes.
    #[arg(long,requires="pal_fused_v4",conflicts_with="pal_simd_sos")] pal_harmonic_simd:bool,
    /// Compare only harmonic SIMD against the same selected algorithm.
    #[arg(long,requires_all=["verify_pal_fields","pal_harmonic_simd"],conflicts_with="compare_packed_notch")] compare_harmonic_simd:bool,
    /// Pack two independent real high-pass rows into one complex FFT.
    #[arg(long,requires_all=["pal_fused_v5","fft_gaussian"])] pal_packed_highpass:bool,
    /// Skip phase analysis outside provably zero chroma gates and their FIR halos.
    #[arg(long,requires_all=["fused_rows","pal_fused_v4","pal_fused_v5"])] pal_sparse_phase:bool,
    /// Overlap next PAL batch preparation and input reads with current finish.
    #[arg(long,conflicts_with="sync_io")] pal_pipeline:bool,
    /// Read the next raw PAL batch on a dedicated I/O thread.
    #[arg(long,conflicts_with_all=["sync_io","pal_pipeline"])] pal_prefetch:bool,
    /// Fuse PAL line-mode phase/magnitude and row-local confidence analysis.
    #[arg(long)] pal_fused_analysis:bool,
    /// Experimental unified PAL V6 with one final quantization.
    #[arg(long,conflicts_with_all=["pal_fused_v3","pal_fused_v4","pal_fused_v5","pal_shared_analysis","pal_shared_chroma","pal_sparse_phase","pal_fused_analysis","pal_simd_sos","pal_harmonic_simd","pal_packed_highpass","reference_dsp","verify_pal_fields"])] pal_v6:bool,
    /// Compare V6 to the optimized alpha.33 shared-chroma V5 instead of original V5.
    #[arg(long,requires_all=["pal_v6","compare_pal_fields"])] compare_v6_baseline:bool,
    /// Use short FFT Gaussian and paired real amplitude rows for V6 analysis.
    #[arg(long,requires="pal_v6")] pal_v6_packed_analysis:bool,
    /// Share the forward FFT of the two PAL V6 temporal bands.
    #[arg(long,requires="pal_v6")] pal_v6_shared_temporal:bool,
    /// Share the forward FFT of all three fixed spatial V6 harmonics.
    #[arg(long,requires="pal_v6")] pal_v6_shared_spatial:bool,
    /// Combine temporal high-pass and band envelopes into two FFT transfer functions.
    #[arg(long,requires="pal_v6_shared_temporal")] pal_v6_combined_temporal:bool,
    /// Fuse chroma magnitude and omit unused phase rows with exact halo.
    #[arg(long,requires="pal_v6_packed_analysis")] pal_v6_sparse_analysis:bool,
    /// Compare only sparse analysis against otherwise identical V6.
    #[arg(long,requires_all=["pal_v6_sparse_analysis","compare_pal_fields"],conflicts_with_all=["compare_v6_baseline","compare_v6_analysis","compare_v6_temporal","compare_v6_spatial","compare_v6_combined"])] compare_v6_sparse:bool,
    /// Compare only combined temporal FFT against otherwise identical V6.
    #[arg(long,requires_all=["pal_v6_combined_temporal","compare_pal_fields"],conflicts_with_all=["compare_v6_baseline","compare_v6_analysis","compare_v6_temporal","compare_v6_spatial"])] compare_v6_combined:bool,
    /// Compare only shared spatial FFT against otherwise identical V6.
    #[arg(long,requires_all=["pal_v6_shared_spatial","compare_pal_fields"],conflicts_with_all=["compare_v6_baseline","compare_v6_analysis","compare_v6_temporal"])] compare_v6_spatial:bool,
    /// Compare only shared temporal FFT against otherwise identical V6.
    #[arg(long,requires_all=["pal_v6_shared_temporal","compare_pal_fields"],conflicts_with_all=["compare_v6_baseline","compare_v6_analysis"])] compare_v6_temporal:bool,
    /// Compare only the new V6 analysis against alpha.35 V6.
    #[arg(long,requires_all=["pal_v6_packed_analysis","compare_pal_fields"],conflicts_with="compare_v6_baseline")] compare_v6_analysis:bool,
    /// Experimental reuse of V4 band-limited confidence in V5; not bit-exact.
    #[arg(long,conflicts_with="pal_sparse_phase")] pal_shared_analysis:bool,
    /// Experimental reuse of V4 chroma amplitude in V3.
    #[arg(long,requires="pal_shared_analysis")] pal_shared_chroma:bool,
    /// Report PAL algorithm differences without requiring bit-identical output.
    #[arg(long,conflicts_with_all=["verify_pal_fields","benchmark_fields","verify_r4_fields","verify_fast_fields","verify_fft_fields","verify_fused_fields","ntsc_r3"],value_parser=clap::value_parser!(u64).range(1..))] compare_pal_fields:Option<u64>,
    /// Compare selected PAL optimizations with direct FIR V5 over N fields.
    #[arg(long,conflicts_with_all=["benchmark_fields","verify_r4_fields","verify_fast_fields","verify_fft_fields","verify_fused_fields","ntsc_r3"],value_parser=clap::value_parser!(u64).range(1..))] verify_pal_fields:Option<u64>,
    /// Compare direct and FFT NTSC outputs over N fields, without writing files.
    #[arg(long,conflicts_with="benchmark_fields",value_parser=clap::value_parser!(u64).range(1..))] verify_fft_fields:Option<u64>,
    /// Benchmark N fields without writing output files.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..))] benchmark_fields:Option<u64>,
    /// Unmeasured warm-up fields before benchmarking.
    #[arg(long,default_value_t=12)] warmup:usize,
    /// Zero-based first field for benchmark warm-up or PAL comparison.
    #[arg(long,default_value_t=0)] start_field:usize,
    #[arg(long,value_enum,default_value="v5")] mode:Mode,
    #[arg(long,default_value_t=1.0)] ntsc_strength:f64,
    #[arg(long,default_value_t=0.0)] ntsc_coherent:f64,
    #[arg(long,default_value_t=1.0)] ntsc_residual:f64,
}
fn run()->Result<()> {
    let a=Cli::parse();
    anyhow::ensure!(a.start_field==0||a.benchmark_fields.is_some()||a.verify_pal_fields.is_some()||a.compare_pal_fields.is_some(),"--start-field requires benchmark or PAL comparison");
    if a.threads>0 {
        rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global()?;
    }
    if a.gui||a.input.is_none(){
        if a.benchmark_fields.is_some()||a.verify_fft_fields.is_some()||a.verify_fast_fields.is_some()||a.fft_gaussian||a.fast_norm||a.symmetric_fir||a.ntsc_r3||a.verify_r4_fields.is_some()||a.fused_rows||a.verify_fused_fields.is_some()||a.reference_dsp||a.verify_pal_fields.is_some()||a.pal_pair_cache||a.pal_fused_v4||a.pal_fused_pairs||a.pal_half_notch||a.pal_packed_notch||a.pal_fused_v3||a.pal_fused_v5||a.pal_simd_sos||a.pal_harmonic_simd||a.pal_packed_highpass||a.pal_sparse_phase||a.pal_pipeline||a.pal_prefetch||a.pal_fused_analysis||a.pal_shared_analysis||a.pal_shared_chroma||a.pal_v6||a.compare_pal_fields.is_some()||a.async_write{bail!("Benchmark and experimental FFT options require a CLI TBC input.");}
        #[cfg(feature="gui")] {return gui::launch(a.input);}
        #[cfg(not(feature="gui"))] {bail!("GUI not built. Specify a TBC input or use --help.");}
    }
    let _=a.backend;
    let job=Job{input:a.input.unwrap(),output:a.output,chroma:a.chroma,metadata:a.metadata,parallel_fields:a.parallel_fields,sync_io:a.sync_io,options:Options{ntsc_strength:a.ntsc_strength,ntsc_coherent:a.ntsc_coherent,ntsc_residual:a.ntsc_residual,pal_temporal:matches!(a.mode,Mode::V5),fft_gaussian:a.fft_gaussian,fast_norm:a.fast_norm,symmetric_fir:a.symmetric_fir,ntsc_r3:a.ntsc_r3,fused_rows:a.fused_rows,pal_pair_cache:a.pal_pair_cache,pal_fused_v4:a.pal_fused_v4,pal_fused_pairs:a.pal_fused_pairs,pal_half_notch:a.pal_half_notch,pal_fused_v3:a.pal_fused_v3,pal_fused_v5:a.pal_fused_v5,pal_simd_sos:a.pal_simd_sos,pal_packed_highpass:a.pal_packed_highpass,pal_sparse_phase:a.pal_sparse_phase,pal_pipeline:a.pal_pipeline,pal_fused_analysis:a.pal_fused_analysis,pal_shared_analysis:a.pal_shared_analysis,pal_shared_chroma:a.pal_shared_chroma,pal_prefetch:a.pal_prefetch,pal_packed_notch:a.pal_packed_notch,pal_harmonic_simd:a.pal_harmonic_simd,pal_v6:a.pal_v6,pal_v6_packed_analysis:a.pal_v6_packed_analysis,pal_v6_shared_temporal:a.pal_v6_shared_temporal,pal_v6_shared_spatial:a.pal_v6_shared_spatial,pal_v6_combined_temporal:a.pal_v6_combined_temporal,pal_v6_sparse_analysis:a.pal_v6_sparse_analysis,auto_r4:!a.reference_dsp&&!a.ntsc_r3&&!a.fft_gaussian&&!a.fast_norm&&!a.fused_rows&&!a.symmetric_fir}};
    let stop=Arc::new(AtomicBool::new(false));let handler=stop.clone();
    ctrlc::set_handler(move||{handler.store(true,Ordering::Relaxed);})?;
    eprintln!("CPU worker threads: {}",rayon::current_num_threads());
    if let Some(n)=a.verify_pal_fields.or(a.compare_pal_fields) {
        anyhow::ensure!(a.fft_gaussian||a.fused_rows||a.pal_pair_cache||a.pal_fused_v4||a.pal_half_notch||a.pal_fused_v3||a.pal_fused_v5||a.fast_norm||a.pal_pipeline||a.pal_prefetch||a.pal_fused_analysis||a.pal_shared_analysis||a.pal_v6,"Select at least one PAL optimization for comparison");
        anyhow::ensure!(!a.compare_pal_fields.is_some()||a.pal_shared_analysis||a.pal_v6,"Algorithm comparison requires shared analysis or PAL V6");
        let v=if a.compare_v6_sparse{tbc::compare_pal_v6_sparse(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_v6_combined{tbc::compare_pal_v6_combined(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_v6_spatial{tbc::compare_pal_v6_spatial(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_v6_temporal{tbc::compare_pal_v6_temporal(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_v6_analysis{tbc::compare_pal_v6_analysis(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_v6_baseline{tbc::compare_pal_v6_baseline(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_harmonic_simd{tbc::verify_pal_harmonic_range(&job,&stop,usize::try_from(n)?,a.start_field)?}else if a.compare_packed_notch{tbc::verify_pal_packed_range(&job,&stop,usize::try_from(n)?,a.start_field)?}else{tbc::verify_pal_range(&job,&stop,usize::try_from(n)?,a.start_field)?};
        println!("PAL comparison: {} fields | {} samples | Start field (zero-based): {}",v.fields,v.samples,a.start_field);
        let resolved=job.options.resolved(vhs_crosshatch_fix::System::PAL);
        println!("Reference: {} | Candidate: FFT={} Fused rows={} Pair cache={} Fused V4={} Fused pairs={} Half notch={} Fused V3={} Fused V5={} SIMD SOS={} Fast norm={} Packed highpass={} Sparse phase={} Pipeline={} Fused analysis={} Shared analysis={} Shared chroma={} Prefetch={} Packed notch={} Harmonic SIMD={} V6={} V6 packed analysis={} V6 shared temporal={} V6 shared spatial={} V6 combined temporal={} V6 sparse analysis={}",if a.compare_v6_sparse{"same V6 options, dense packed analysis"}else if a.compare_v6_combined{"same V6 options, separate high-pass and shared temporal bands"}else if a.compare_v6_spatial{"same V6 options, separate fixed spatial FFTs"}else if a.compare_v6_temporal{"same V6 options, separate temporal FFTs"}else if a.compare_v6_analysis{"alpha.35 V6 (same options, unpacked analysis)"}else if a.compare_v6_baseline{"alpha.33 optimized shared-chroma V5"}else if a.compare_harmonic_simd{"same options, separate harmonic SOS"}else if a.compare_packed_notch{"same options, unpacked notch"}else{"direct FIR"},resolved.fft_gaussian,resolved.fused_rows,resolved.pal_pair_cache,resolved.pal_fused_v4,resolved.pal_fused_pairs,resolved.pal_half_notch,resolved.pal_fused_v3,resolved.pal_fused_v5,resolved.pal_simd_sos,resolved.fast_norm,resolved.pal_packed_highpass,resolved.pal_sparse_phase,resolved.pal_pipeline,resolved.pal_fused_analysis,resolved.pal_shared_analysis,resolved.pal_shared_chroma,resolved.pal_prefetch,resolved.pal_packed_notch,resolved.pal_harmonic_simd,resolved.pal_v6,resolved.pal_v6_packed_analysis,resolved.pal_v6_shared_temporal,resolved.pal_v6_shared_spatial,resolved.pal_v6_combined_temporal,resolved.pal_v6_sparse_analysis);
        println!("Exact match: {:.8}% | Changed samples: {} | Max difference: {} LSB | RMS: {:.9} LSB",
            100.0*(v.samples-v.changed) as f64/v.samples.max(1) as f64,v.changed,v.max_difference,v.rms());
        for (name,stat) in ["Active valid video","Active dropout rows","Outside protected geometry"].iter().zip(v.pal_regions){
            println!("{name}: {} samples | Changed {} | Max {} LSB | RMS {:.9} LSB | Peak field/row/column (zero-based): {}/{}/{}",stat.samples,stat.changed,stat.max_difference,stat.rms(),stat.peak_field,stat.peak_row,stat.peak_column);
        }
        println!("Candidate protected samples changed from input: {}",v.protected_changes);
        if a.compare_pal_fields.is_some(){
            println!("Experimental algorithm comparison only; differences are not a quality pass. Inspect real output visually.");
        }else{anyhow::ensure!(v.changed==0,"PAL output differs from reference");}
        return Ok(());
    }
    if let Some(n)=a.verify_fused_fields {
        let v=tbc::verify_fused(&job,&stop,usize::try_from(n)?)?;
        println!("Fused R4 comparison: {} fields | {} samples",v.fields,v.samples);
        println!("Reference: original R4 | Candidate: fused rows (same numerical options)");
        println!("Exact match: {:.8}% | Changed samples: {} | Max difference: {} LSB | RMS: {:.9} LSB",
            100.0*(v.samples-v.changed) as f64/v.samples.max(1) as f64,v.changed,v.max_difference,v.rms());
        println!("Protected samples modified by candidate: {}",v.protected_changes);
        anyhow::ensure!(v.changed==0&&v.protected_changes==0,"Fused output differs from reference");
        return Ok(());
    }
    if let Some(n)=a.verify_r4_fields {
        let v=tbc::verify_r4(&job,&stop,usize::try_from(n)?)?;
        println!("R4 comparison: {} fields | {} samples",v.fields,v.samples);
        println!("Reference: two-pass R3 | Candidate: single-pass R4");
        println!("Exact match: {:.8}% | Changed samples: {} | Max difference: {} LSB | RMS: {:.9} LSB",
            100.0*(v.samples-v.changed) as f64/v.samples.max(1) as f64,v.changed,v.max_difference,v.rms());
        println!("Protected samples modified by candidate: {}",v.protected_changes);
        println!("Different algorithms: these metrics measure differences, not picture quality.");
        return Ok(());
    }
    if let Some(n)=a.verify_fft_fields.or(a.verify_fast_fields) {
        let fast=a.verify_fast_fields.is_some();
        let n=usize::try_from(n)?;
        let v=if fast{tbc::verify_fast(&job,&stop,n)?}else{tbc::verify_fft(&job,&stop,n)?};
        println!("{} comparison: {} fields | {} samples",if fast{"Fast norm"}else{"FFT"},v.fields,v.samples);
        let selected=job.options.resolved(vhs_crosshatch_fix::System::NTSC);
        if fast{println!("Reference: direct FIR + standard norm | Candidate: {} + fast norm | Symmetric FIR: {} | Fused rows: {}",if selected.fft_gaussian{"FFT"}else{"direct FIR"},selected.symmetric_fir,selected.fused_rows);}
        println!("Exact match: {:.8}% | Changed samples: {} | Max difference: {} LSB | RMS: {:.9} LSB",
            100.0*(v.samples-v.changed) as f64/v.samples.max(1) as f64,v.changed,v.max_difference,v.rms());
        println!("Protected samples modified by candidate: {}",v.protected_changes);
        return Ok(());
    }
    if let Some(n)=a.benchmark_fields {
        let n=usize::try_from(n)?;
        let b=tbc::benchmark_range(&job,&stop,n,a.warmup,a.start_field)?;
        println!("Concurrent fields: {}",b.parallel_fields);
        if b.options.pal_v6{println!("PAL algorithm: V6 unified (experimental, one final quantization)");println!("V6 packed analysis: {}",if b.options.pal_v6_packed_analysis{"on"}else{"off"});println!("V6 shared temporal: {}",if b.options.pal_v6_shared_temporal{"on"}else{"off"});println!("V6 shared spatial: {}",if b.options.pal_v6_shared_spatial{"on"}else{"off"});println!("V6 combined temporal: {}",if b.options.pal_v6_combined_temporal{"on"}else{"off"});println!("V6 sparse analysis: {}",if b.options.pal_v6_sparse_analysis{"on"}else{"off"});}
        println!("Measured field range (zero-based, inclusive): {}..{}",a.start_field+a.warmup,a.start_field+a.warmup+b.fields-1);
        if b.system==vhs_crosshatch_fix::System::NTSC{println!("NTSC algorithm: {}",if a.ntsc_r3{"R3 (two-pass reference)"}else{"R4 (single-pass)"});}
        println!("Gaussian engine: {}",if b.options.fft_gaussian {"FFT (long horizontal FIR)"} else {"direct FIR"});
        println!("Fused rows: {}",if b.options.fused_rows{"on"}else{"off"});
        if b.system==vhs_crosshatch_fix::System::PAL{println!("PAL pair cache: {}",if b.options.pal_pair_cache{"on"}else{"off"});println!("PAL fused V4: {}",if b.options.pal_fused_v4{"on"}else{"off"});println!("PAL fused pairs: {}",if b.options.pal_fused_pairs{"on"}else{"off"});println!("PAL half notch: {}",if b.options.pal_half_notch{"on"}else{"off"});println!("PAL fused V3: {}",if b.options.pal_fused_v3{"on"}else{"off"});println!("PAL fused V5: {}",if b.options.pal_fused_v5{"on"}else{"off"});println!("PAL SIMD SOS: {}",if b.options.pal_simd_sos{"requested (AVX when available)"}else{"off"});println!("PAL packed highpass: {}",if b.options.pal_packed_highpass{"on"}else{"off"});println!("PAL sparse phase: {}",if b.options.pal_sparse_phase{"on"}else{"off"});println!("PAL pipeline: {}",if b.options.pal_pipeline{"overlapped"}else{"batched"});println!("PAL fused analysis: {}",if b.options.pal_fused_analysis{"on"}else{"off"});println!("PAL shared analysis: {}",if b.options.pal_shared_analysis{"experimental"}else{"off"});println!("PAL shared chroma: {}",if b.options.pal_shared_chroma{"experimental"}else{"off"});println!("PAL input prefetch: {}",if b.options.pal_prefetch{"on"}else{"off"});println!("PAL packed notch: {}",if b.options.pal_packed_notch{"on"}else{"off"});println!("PAL harmonic SIMD: {}",if b.options.pal_harmonic_simd{"requested (AVX when available)"}else{"off"});}
        println!("Symmetric FIR: {}",if b.options.symmetric_fir{"requested (AVX/FMA when available)"}else{"off"});
        println!("Complex magnitude: {}",if b.options.fast_norm{"sqrt(re*re+im*im)"}else{"standard hypot"});
        println!("Profile: {:?} | Warm-up: {} | Measured: {} fields | Elapsed: {:.3} s",b.system,b.warmup,b.fields,b.seconds);
        println!("Benchmark: {:.3} fields/s | {:.2}x real time (includes input reads; no output writes)",b.fields as f64/b.seconds,b.fields as f64/b.seconds/b.field_rate);
        if let Some(t)=b.io_timing {
            if b.system==vhs_crosshatch_fix::System::PAL{
                if b.parallel_fields>1{
                    println!("PAL input read + unpack: {:.3} s | Input wait: {:.3} s | Overlapped DSP batches: {}",t.read_seconds,t.wait_seconds,t.pal_overlap_batches);
                    println!("Input time may overlap processing; excludes warm-up look-ahead.");
                }
                let sum=t.pal_stage_seconds.iter().sum::<f64>();
                println!("PAL stage times (summed elapsed for measured output fields, including prior look-ahead; not wall time):");
                for (name,seconds) in (if b.options.pal_v6{["Notch","Shared analysis","Unified spatial","Temporal preparation","Temporal finish"]}else{["V2 notch","V3 harmonic","V4 phase/IIR","V5 preparation","V5 temporal finish"]}).iter().zip(t.pal_stage_seconds){
                    println!("  {name}: {:.3} s | {:.2} ms/field | {:.1}%",seconds,1000.0*seconds/t.fields.max(1) as f64,100.0*seconds/sum.max(1e-12));
                }
                return Ok(());
            }
            println!("Input pipeline: {}",if a.sync_io {"synchronous"} else {"prefetch"});
            println!("Read + unpack: {:.3} s | Input wait: {:.3} s | Filter batches: {:.3} s",t.read_seconds,t.wait_seconds,t.filter_seconds);
            println!("Read + unpack overlaps filtering in prefetch mode; these timings are not additive.");
            let stage_sum=t.stage_seconds.iter().sum::<f64>();
            if stage_sum>0.0 {
                println!("NTSC stage times (summed field elapsed, not wall time):");
                let names=if a.ntsc_r3{["Chroma","R2","R3 residual"]}else{["Chroma","R4 unified analysis","Final correction"]};
                for (name,seconds) in names.iter().zip(t.stage_seconds){
                    println!("  {name}: {:.3} s | {:.2} ms/field | {:.1}%",seconds,1000.0*seconds/t.fields.max(1) as f64,100.0*seconds/stage_sum);
                }
            }
        }
        return Ok(());
    }
    let mut last=Instant::now();
    let mut last_done=0usize;
    if a.pal_v6{eprintln!("PAL algorithm: V6 unified (experimental, one final quantization)");eprintln!("V6 packed analysis: {}",if a.pal_v6_packed_analysis{"on"}else{"off"});eprintln!("V6 shared temporal: {}",if a.pal_v6_shared_temporal{"on"}else{"off"});eprintln!("V6 shared spatial: {}",if a.pal_v6_shared_spatial{"on"}else{"off"});eprintln!("V6 combined temporal: {}",if a.pal_v6_combined_temporal{"on"}else{"off"});eprintln!("V6 sparse analysis: {}",if a.pal_v6_sparse_analysis{"on"}else{"off"});}
    if a.pal_prefetch{eprintln!("PAL input: asynchronous (one future raw batch)");}
    eprintln!("Luma output: {}",if a.async_write{"asynchronous (24-field queue, 8 MiB buffer)"}else{"synchronous"});
    tbc::run_with_output_queue(&job,&stop,a.async_write,|p|match p{
        Progress::Started{geometry,fields}=>eprintln!("Profile: {:?} | {}x{} | {} fields | Backend: CPU (Rust)",geometry.system,geometry.width,geometry.height,fields),
        Progress::Fields{done,total,fields_per_second}=>{if done==1||done==total||last.elapsed()>=Duration::from_secs(5){
            let interval=last.elapsed().as_secs_f64().max(0.001);
            let now=(done-last_done) as f64/interval;
            eprintln!("Fields {done}/{total} ({:.2}%) | Now {:.2} fields/s | Avg {:.2} fields/s | ETA {:.0} s",100.0*done as f64/total as f64,now,fields_per_second,(total-done) as f64/fields_per_second);
            last=Instant::now();last_done=done;
        }},
        Progress::LumaProfile{seconds,write_seconds,queue_wait_seconds,drain_seconds,timing}=>{
            eprintln!("Luma processing: {:.3} s | Encode + buffered write/flush: {:.3} s | Read + unpack (batched): {:.3} s | Input wait: {:.3} s",seconds,write_seconds,timing.read_seconds,timing.wait_seconds);
            if a.async_write{
                eprintln!("Output queue send wait: {:.3} s | Final drain: {:.3} s | Writer time overlaps processing",queue_wait_seconds,drain_seconds);
            }
            if timing.fields>0&&timing.pal_stage_seconds.iter().any(|&v|v>0.0){
                eprintln!("PAL full-run stage times (summed elapsed, not wall time):");
                for (name,value) in (if a.pal_v6{["Notch","Shared analysis","Unified spatial","Temporal preparation","Temporal finish"]}else{["V2 notch","V3 harmonic","V4 phase/IIR","V5 preparation","V5 temporal finish"]}).iter().zip(timing.pal_stage_seconds){
                    eprintln!("  {name}: {:.3} s | {:.2} ms/field",value,1000.0*value/timing.fields as f64);
                }
            }
        },
        Progress::Chroma{done,total}=>{if done==0||done==total||last.elapsed()>=Duration::from_secs(5){eprintln!("Copy chroma: {done}/{total} ({:.2}%)",100.0*done as f64/total as f64);last=Instant::now();}},
        Progress::Completed{output}=>println!("Completed: {}",output.display()),
    })?;Ok(())
}
fn main()->std::process::ExitCode {match run(){Ok(())=>std::process::ExitCode::SUCCESS,Err(e)=>{eprintln!("Error: {e:#}");std::process::ExitCode::from(if e.to_string()=="Cancelled"{130}else{1})}}}
