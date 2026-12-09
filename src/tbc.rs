//! TBC input/output adapter. The filter library does not depend on file paths.
use crate::{Corrector,FieldMeta,Geometry,Options,Prepared,System};
use anyhow::{Context,Result,ensure};
use serde::Deserialize;
use rayon::prelude::*;
use std::{collections::{BTreeMap,BTreeSet},fs::{self,File},io::{BufReader,BufWriter,Read,Write,Seek,SeekFrom},path::{Path,PathBuf},sync::{atomic::{AtomicBool,Ordering},mpsc},time::{Duration,Instant}};

#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Video {system:System,field_width:usize,field_height:usize,sample_rate:f64,active_video_start:usize,active_video_end:usize,number_of_sequential_fields:usize}
#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Metadata {video_parameters:Video,fields:Vec<FieldMeta>}
#[derive(Clone,Debug)]
pub struct Job {pub input:PathBuf,pub chroma:Option<PathBuf>,pub metadata:Option<PathBuf>,pub output:Option<PathBuf>,pub options:Options,pub parallel_fields:usize,pub sync_io:bool}
#[derive(Clone,Debug)]
pub enum Progress {Started{geometry:Geometry,fields:usize},Fields{done:usize,total:usize,fields_per_second:f64},LumaProfile{seconds:f64,write_seconds:f64,queue_wait_seconds:f64,drain_seconds:f64,timing:IoTiming},Chroma{done:u64,total:u64},Completed{output:PathBuf}}
fn append(p:&Path,s:&str)->PathBuf{let mut name=p.as_os_str().to_os_string();name.push(s);PathBuf::from(name)}
fn sibling(p:&Path,s:&str)->PathBuf{
    let mut name=p.file_stem().unwrap_or_default().to_os_string();name.push(s);p.with_file_name(name)
}
pub fn default_output(p:&Path)->PathBuf{sibling(p,"_CrosshatchFix.tbc")}
fn companion(p:&Path)->PathBuf{sibling(p,"_chroma.tbc")}
fn load(path:&Path)->Result<(Geometry,Vec<FieldMeta>)>{
    let bytes=fs::read(path).with_context(||format!("Read metadata: {}",path.display()))?;
    let bytes=bytes.strip_prefix(&[0xef,0xbb,0xbf]).unwrap_or(&bytes);
    let m:Metadata=serde_json::from_slice(bytes).context("Invalid TBC JSON metadata")?;
    let p=m.video_parameters;
    let g=Geometry{system:p.system,width:p.field_width,height:p.field_height,sample_rate:p.sample_rate,x0:p.active_video_start,x1:p.active_video_end};
    g.validate()?;
    ensure!(!m.fields.is_empty()&&m.fields.len()==p.number_of_sequential_fields,"Inconsistent field count");
    Ok((g,m.fields))
}
pub fn inspect(input:&Path)->Result<(Geometry,usize)>{let (g,m)=load(&append(input,".json"))?;Ok((g,m.len()))}
/// Fixed application profiles. Development/reference options are not exposed
/// by the executable. Keep the numerical paths identical to alpha.40.
fn production_options(system:System,parallel:bool)->Options{
    match system{
        System::PAL=>Options{
            pal_v6:true,
            pal_v6_packed_analysis:true,
            pal_v6_shared_temporal:true,
            pal_v6_shared_spatial:true,
            pal_v6_combined_temporal:true,
            pal_v6_sparse_analysis:true,
            pal_pair_cache:parallel,
            pal_fused_pairs:parallel,
            pal_prefetch:parallel,
            ..Options::default()
        },
        System::NTSC=>Options{auto_r4:true,..Options::default()},
    }
}
/// Detect PAL or NTSC from the input JSON and construct the fixed application job.
pub fn production_job(input:PathBuf,output:Option<PathBuf>)->Result<Job>{
    let (geometry,_)=inspect(&input)?;
    let parallel=rayon::current_num_threads()>1;
    let parallel_fields=match geometry.system{System::PAL=>12,System::NTSC=>0};
    Ok(Job{input,output,chroma:None,metadata:None,options:production_options(geometry.system,parallel),
        parallel_fields,sync_io:false})
}
#[cfg(test)]
mod production_profile_tests{
    use super::*;
    #[test]
    fn fixed_pal_profile(){
        let o=production_options(System::PAL,true).resolved(System::PAL);
        assert!(o.pal_v6&&o.pal_v6_packed_analysis&&o.pal_v6_shared_temporal&&o.pal_v6_shared_spatial&&o.pal_v6_combined_temporal&&o.pal_v6_sparse_analysis);
        assert!(o.pal_pair_cache&&o.pal_fused_pairs&&o.pal_prefetch&&o.fft_gaussian&&o.fast_norm&&o.fused_rows&&o.pal_packed_notch);
        assert!(!o.pal_fused_v3&&!o.pal_fused_v4&&!o.pal_fused_v5&&!o.pal_pipeline&&!o.ntsc_r3);
        let serial=production_options(System::PAL,false);
        assert!(serial.pal_v6&&!serial.pal_pair_cache&&!serial.pal_fused_pairs&&!serial.pal_prefetch);
    }
    #[test]
    fn fixed_ntsc_profile(){
        let o=production_options(System::NTSC,true).resolved(System::NTSC);
        assert!(!o.ntsc_r3&&!o.pal_v6&&o.fft_gaussian&&o.fast_norm&&o.fused_rows&&!o.symmetric_fir);
        assert_eq!((o.ntsc_strength,o.ntsc_coherent,o.ntsc_residual),(1.0,0.0,1.0));
    }
}
fn read_field(f:&mut BufReader<File>,i:usize,n:usize)->Result<Vec<u16>>{
    f.seek(SeekFrom::Start((i as u64)*(n as u64)*2))?;
    let mut b=vec![0u8;n*2];f.read_exact(&mut b).with_context(||format!("Read field {}",i+1))?;
    Ok(b.chunks_exact(2).map(|p|u16::from_le_bytes([p[0],p[1]])).collect())
}
fn cancelled(stop:&AtomicBool)->Result<()>{ensure!(!stop.load(Ordering::Relaxed),"Cancelled");Ok(())}
fn output_exists(p:&Path)->bool{fs::symlink_metadata(p).is_ok()}
fn check_paths(input:&[PathBuf],targets:&[PathBuf])->Result<()>{
    let paths=input.iter().map(fs::canonicalize).collect::<std::io::Result<Vec<_>>>()?;
    ensure!(paths[0]!=paths[1]&&paths[0]!=paths[2]&&paths[1]!=paths[2],"Input files must be distinct");
    for p in targets{ensure!(!output_exists(p),"Will not overwrite: {}",p.display());}
    Ok(())
}
pub fn effective_parallel_fields(system:System,requested:usize)->usize{
    let workers=rayon::current_num_threads().max(1);
    if system==System::PAL {
        // PAL prepared fields are larger and retain temporal context.
        // Keep serial scheduling as the default until real benchmarks.
        if requested==0{return 1}
        return requested.min(workers).min(12).max(1)
    }
    if requested==0{workers.min(5)}else{requested.min(workers).min(16).max(1)}
}
// A batch contains only raw samples; at most one future batch is read
// while the current batch is processed. No extra CPU filtering threads.
type RawField=(Vec<u16>,Vec<u16>);
struct RawBatch {start:usize,fields:Vec<RawField>,read:Duration}
#[derive(Clone,Copy,Debug,Default)]
pub struct IoTiming {
    pub read_seconds:f64,
    pub wait_seconds:f64,
    pub filter_seconds:f64,
    pub stage_seconds:[f64;3],
    pub pal_stage_seconds:[f64;5],
    pub pal_overlap_batches:usize,
    pub fields:usize,
}
struct BatchReader {
    y:File,c:File,n:usize,next:usize,y_bytes:Vec<u8>,c_bytes:Vec<u8>,
}
impl BatchReader {
    fn new(job:&Job,chroma:&Path,n:usize,start:usize)->Result<Self>{
        let mut y=File::open(&job.input)?;
        let mut c=File::open(chroma)?;
        let offset=start as u64*n as u64*2;
        y.seek(SeekFrom::Start(offset))?;
        c.seek(SeekFrom::Start(offset))?;
        Ok(Self{y,c,n,next:start,y_bytes:Vec::new(),c_bytes:Vec::new()})
    }
    fn read(&mut self,count:usize,stop:&AtomicBool)->Result<RawBatch>{
        cancelled(stop)?;
        let started=Instant::now();
        let stride=self.n*2;
        let size=count*stride;
        self.y_bytes.resize(size,0);
        self.c_bytes.resize(size,0);
        self.y.read_exact(&mut self.y_bytes).with_context(||format!("Read luma batch at field {}",self.next+1))?;
        cancelled(stop)?;
        self.c.read_exact(&mut self.c_bytes).with_context(||format!("Read chroma batch at field {}",self.next+1))?;
        cancelled(stop)?;
        let fields=self.y_bytes.chunks_exact(stride).zip(self.c_bytes.chunks_exact(stride)).map(|(a,b)|{
            let decode=|s:&[u8]|s.chunks_exact(2).map(|p|u16::from_le_bytes([p[0],p[1]])).collect::<Vec<_>>();
            (decode(a),decode(b))
        }).collect();
        let start=self.next;
        self.next+=count;
        Ok(RawBatch{start,fields,read:started.elapsed()})
    }
}
fn filter_batch(engine:&Corrector,meta:&[FieldMeta],batch:RawBatch,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    let start=batch.start;
    timing.read_seconds+=batch.read.as_secs_f64();
    let began=Instant::now();
    let results:Vec<Result<(Vec<u16>,[f64;3])>>=batch.fields.into_par_iter().enumerate().map(|(i,(y,c))|{
        cancelled(stop)?;
        crate::dsp::field_worker(||{
            let (p,stages)=engine.prepare_timed(&y,&c,&meta[start+i])?;
            Ok((engine.finish(&p,&[]),stages))
        })
    }).collect();
    timing.filter_seconds+=began.elapsed().as_secs_f64();
    for (i,result) in results.into_iter().enumerate(){
        cancelled(stop)?;
        let (output,stages)=result?;
        for (sum,value) in timing.stage_seconds.iter_mut().zip(stages){*sum+=value;}
        consume(start+i,output)?;
        timing.fields+=1;
    }
    Ok(())
}
fn ntsc_phase(engine:&Corrector,job:&Job,chroma:&Path,meta:&[FieldMeta],start:usize,end:usize,parallel:usize,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    if start==end{return Ok(())}
    let mut reader=BatchReader::new(job,chroma,engine.geometry().samples(),start)?;
    if job.sync_io {
        while reader.next<end {
            let count=parallel.min(end-reader.next);
            let waited=Instant::now();
            let batch=reader.read(count,stop)?;
            timing.wait_seconds+=waited.elapsed().as_secs_f64();
            filter_batch(engine,meta,batch,stop,timing,&mut consume)?;
        }
        return Ok(())
    }
    std::thread::scope(|scope|->Result<()>{
        // Zero-capacity channel: one prepared batch may be held by the reader
        // and one by the consumer. Dropping the receiver unblocks a failed job.
        let (tx,rx)=mpsc::sync_channel::<RawBatch>(0);
        let handle=scope.spawn(move||->Result<()>{
            while reader.next<end {
                let count=parallel.min(end-reader.next);
                let batch=reader.read(count,stop)?;
                if tx.send(batch).is_err(){break}
            }
            Ok(())
        });
        let result=(||->Result<()>{
            let mut next=start;
            while next<end {
                cancelled(stop)?;
                let waited=Instant::now();
                let batch=rx.recv().context("Input reader stopped before completing the range")?;
                timing.wait_seconds+=waited.elapsed().as_secs_f64();
                ensure!(batch.start==next,"Input batches out of order");
                next+=batch.fields.len();
                filter_batch(engine,meta,batch,stop,timing,&mut consume)?;
            }
            Ok(())
        })();
        drop(rx);
        let reader_result=handle.join().map_err(|_|anyhow::anyhow!("Input reader panicked"))?;
        // Preserve the actual read error rather than a disconnected-channel
        // message. Consumer errors still stop publication in the caller.
        reader_result?;
        result
    })
}
// The original neighbor selection is shared by serial and batched PAL.
fn pal_neighbors(fields:&[FieldMeta],i:usize,temporal:bool)->Vec<usize>{
    if !temporal{return Vec::new()}
    [-4isize,-2,2,4].into_iter().filter_map(|d|i.checked_add_signed(d))
        .filter(|&k|k<fields.len()&&fields[k].is_first_field==fields[i].is_first_field&&!fields[k].is_duplicate_field&&!fields[i].is_duplicate_field).collect()
}
// Count preparation time for the measured output fields, even when a
// field was prepared early as temporal look-ahead. These sums are not
// wall-clock time, and exclude preparation of unused halo fields.
fn record_pal(timing:&mut IoTiming,p:&Prepared,finish_seconds:f64){
    if let Prepared::Pal(p)=p{
        for (sum,value) in timing.pal_stage_seconds[..4].iter_mut().zip(p.stage_seconds){*sum+=value;}
        timing.pal_stage_seconds[4]+=finish_seconds;
        timing.fields+=1;
    }
}
// Read and prepare a contiguous range in bounded chunks. The returned
// fields are not published to the current batch's immutable cache until
// its finish tasks have completed.
// The prefetch reader owns only raw samples, not prepared DSP fields.
// Its receive path validates the same batch boundaries as synchronous I/O.
enum PalSource {
    Direct(BatchReader),
    Prefetch{rx:mpsc::Receiver<RawBatch>,resume:Option<mpsc::Sender<()>>},
}
struct PalInput {next:usize,source:PalSource}
impl PalInput{
    fn begin_measured(&mut self)->Result<()>{
        if let PalSource::Prefetch{resume,..}=&mut self.source{
            if let Some(tx)=resume.take(){tx.send(()).context("PAL reader stopped before measured range")?;}
        }
        Ok(())
    }
    fn read(&mut self,count:usize,stop:&AtomicBool)->Result<RawBatch>{
        cancelled(stop)?;
        let batch=match &mut self.source{
            PalSource::Direct(reader)=>reader.read(count,stop)?,
            PalSource::Prefetch{rx,..}=>rx.recv().context("PAL input reader stopped before completing range")?,
        };
        ensure!(batch.start==self.next&&batch.fields.len()==count,"PAL input batches out of order");
        self.next+=count;
        Ok(batch)
    }
}
fn prepare_pal_until(engine:&Corrector,reader:&mut PalInput,fields:&[FieldMeta],needed:usize,parallel:usize,stop:&AtomicBool)->Result<(Vec<(usize,Prepared)>,f64,f64)>{
    let mut prepared=Vec::new();
    let mut read_seconds=0.0;
    let mut wait_seconds=0.0;
    while reader.next<needed{
        let count=parallel.min(needed-reader.next);
        let began=Instant::now();
        let batch=reader.read(count,stop)?;
        wait_seconds+=began.elapsed().as_secs_f64();
        read_seconds+=batch.read.as_secs_f64();
        let first=batch.start;
        let results:Vec<Result<Prepared>>=batch.fields.into_par_iter().enumerate().map(|(k,(y,c))|{
            cancelled(stop)?;
            crate::dsp::field_worker(||engine.prepare(&y,&c,&fields[first+k]))
        }).collect();
        for (k,p) in results.into_iter().enumerate(){prepared.push((first+k,p?));}
    }
    Ok((prepared,read_seconds,wait_seconds))
}
fn pal_batch_end(i:usize,end:usize,boundary:usize,parallel:usize)->usize{
    let next=i.saturating_add(parallel).min(end);
    if i<boundary&&boundary<next{boundary}else{next}
}
// Prepare independent PAL fields in bounded batches, retain the previous
// four fields and look ahead by four. Finish only after every required
// neighbor is ready, using precisely the original chronological order.
fn pal_range(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],start:usize,end:usize,batch_boundary:usize,parallel:usize,stop:&AtomicBool,timing:&mut IoTiming,consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    if start==end{return Ok(())}
    let halo=if engine.options().pal_temporal{4}else{0};
    let first=start.saturating_sub(halo);
    let mut reader=BatchReader::new(job,chroma,engine.geometry().samples(),first)?;
    if !engine.options().pal_prefetch{
        return pal_range_inner(engine,fields,start,end,batch_boundary,parallel,stop,timing,consume,PalInput{next:first,source:PalSource::Direct(reader)});
    }
    let warm_boundary=start<batch_boundary&&batch_boundary<end;
    std::thread::scope(|scope|->Result<()>{
        // A rendezvous channel allows one future raw batch to be held
        // by the reader while the current batch is filtered.
        let (tx,rx)=mpsc::sync_channel::<RawBatch>(0);
        let (resume_tx,resume_rx)=mpsc::channel::<()>();
        let handle=scope.spawn(move||->Result<()>{
            let mut i=start;
            while i<end{
                let next=pal_batch_end(i,end,batch_boundary,parallel);
                let needed=next.saturating_add(halo).min(fields.len());
                while reader.next<needed{
                    let count=parallel.min(needed-reader.next);
                    let batch=reader.read(count,stop)?;
                    if tx.send(batch).is_err(){return Ok(())}
                }
                // Do not prefetch the measured range before the final
                // warm-up output has started the benchmark clock.
                if warm_boundary&&next==batch_boundary&&resume_rx.recv().is_err(){return Ok(())}
                i=next;
            }
            Ok(())
        });
        let input=PalInput{next:first,source:PalSource::Prefetch{rx,resume:if warm_boundary{Some(resume_tx)}else{None}}};
        // Ownership of input ensures the channels close on all return paths.
        let result=pal_range_inner(engine,fields,start,end,batch_boundary,parallel,stop,timing,consume,input);
        let read_result=handle.join().map_err(|_|anyhow::anyhow!("PAL input reader panicked"))?;
        read_result?;
        result
    })
}
fn pal_range_inner(engine:&Corrector,fields:&[FieldMeta],start:usize,end:usize,batch_boundary:usize,parallel:usize,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>,mut reader:PalInput)->Result<()>{
    let temporal=engine.options().pal_temporal;
    let halo=if temporal{4}else{0};
    let mut cache:BTreeMap<usize,Prepared>=BTreeMap::new();
    let mut pairs:BTreeMap<(usize,usize),Vec<f64>>=BTreeMap::new();
    let mut i=start;
    while i<end{
        cancelled(stop)?;
        if i==batch_boundary{reader.begin_measured()?;}
        cache.retain(|&k,_|k>=i.saturating_sub(halo));
        pairs.retain(|&(_,b),_|b>=i);
        let next=pal_batch_end(i,end,batch_boundary,parallel);
        let needed=next.saturating_add(halo).min(fields.len());
        let (ready,read_seconds,wait_seconds)=prepare_pal_until(engine,&mut reader,fields,needed,parallel,stop)?;
        cache.extend(ready);
        if i>=batch_boundary{timing.read_seconds+=read_seconds;timing.wait_seconds+=wait_seconds;}
        // The finish task uses only the existing immutable prepared fields
        // and its own pair cache. The future prepare task owns the reader.
        // No extra filtering pool is created; Rayon steals work across both.
        let mut finish_batch=||->Result<Vec<Result<(Vec<u16>,f64)>>>{
        if engine.options().pal_pair_cache{
            let mut missing=BTreeSet::new();
            for k in i..next{
                for n in pal_neighbors(fields,k,temporal){
                    let key=(k.min(n),k.max(n));
                    if !pairs.contains_key(&key){missing.insert(key);}
                }
            }
            // Compute each unordered pair exactly once. Keep only the
            // pairs that may still be needed by a future output field.
            let results:Vec<Result<((usize,usize),Vec<f64>,f64)>>=missing.into_iter().collect::<Vec<_>>().into_par_iter().map(|(a,b)|{
                cancelled(stop)?;
                let (Prepared::Pal(p),Prepared::Pal(n))=(&cache[&a],&cache[&b]) else{unreachable!()};
                let began=Instant::now();
                let w=crate::dsp::field_worker(||crate::pal::pair_similarity(p,n,b-a,engine.geometry(),engine.options().pal_fused_pairs));
                Ok(((a,b),w,began.elapsed().as_secs_f64()))
            }).collect();
            for result in results{
                let (key,w,seconds)=result?;
                if i>=batch_boundary{timing.pal_stage_seconds[4]+=seconds;}
                pairs.insert(key,w);
            }
        }
        let outputs:Vec<Result<(Vec<u16>,f64)>>=(i..next).into_par_iter().map(|k|{
            cancelled(stop)?;
            let indices=pal_neighbors(fields,k,temporal);
            let neighbors:Vec<_>=indices.iter().map(|&n|(&cache[&n],k.abs_diff(n))).collect();
            let began=Instant::now();
            let out=crate::dsp::field_worker(||{
                if engine.options().pal_pair_cache{
                    let Prepared::Pal(p)=&cache[&k] else{unreachable!()};
                    let cached:Vec<_>=indices.iter().map(|&n|{
                        let Prepared::Pal(p)=&cache[&n] else{unreachable!()};
                        (p,k.abs_diff(n),pairs[&(k.min(n),k.max(n))].as_slice())
                    }).collect();
                    crate::pal::finish_cached(p,&cached,engine.geometry(),engine.options().pal_fused_pairs)
                }else{engine.finish(&cache[&k],&neighbors)}
            });
            Ok((out,began.elapsed().as_secs_f64()))
        }).collect();
        Ok(outputs)
        };
        // At most one extra prepared batch. Never start the measured
        // batch during the last warm-up batch (the existing four-field
        // temporal halo is the same in both scheduling modes).
        let future_end=pal_batch_end(next,end,batch_boundary,parallel);
        let future_needed=future_end.saturating_add(halo).min(fields.len());
        let overlap=engine.options().pal_pipeline&&next<end&&next!=batch_boundary&&reader.next<future_needed;
        let (outputs,future,future_read,future_wait)=if overlap{
            let (finished,prepared)=rayon::join(finish_batch,||prepare_pal_until(engine,&mut reader,fields,future_needed,parallel,stop));
            let (future,seconds,wait)=prepared?;
            let outputs=finished?;
            if i>=batch_boundary{timing.pal_overlap_batches+=1;}
            (outputs,future,seconds,wait)
        }else{(finish_batch()?,Vec::new(),0.0,0.0)};
        if i>=batch_boundary{timing.read_seconds+=future_read;timing.wait_seconds+=future_wait;}
        for (k,out) in outputs.into_iter().enumerate(){
            cancelled(stop)?;
            let (out,seconds)=out?;
            if i+k>=batch_boundary{record_pal(timing,&cache[&(i+k)],seconds);}
            consume(i+k,out)?;
        }
        cache.extend(future);
        i=next;
    }
    Ok(())
}
fn process_range(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],start:usize,end:usize,batch_boundary:usize,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    let geometry=engine.geometry();
    let n=geometry.samples();
    let parallel=effective_parallel_fields(geometry.system,job.parallel_fields);
    ensure!(!engine.options().pal_pair_cache||parallel>1,"PAL pair cache requires at least two concurrent fields");
    ensure!(!engine.options().pal_pipeline||(parallel>1&&!job.sync_io),"PAL pipeline requires at least two concurrent fields and no sync-io override");
    ensure!(!engine.options().pal_prefetch||(parallel>1&&!job.sync_io),"PAL prefetch requires at least two concurrent fields and no sync-io override");
    if geometry.system==System::PAL&&parallel>1{
        return pal_range(engine,job,chroma,fields,start,end,batch_boundary,parallel,stop,timing,consume);
    }
    if parallel>1 {
        // Keep the warm-up and measured phases separate: no measured input
        // can be prefetched or filtered before the benchmark clock starts.
        if start<batch_boundary && batch_boundary<end {
            let mut warm=IoTiming::default();
            ntsc_phase(engine,job,chroma,fields,start,batch_boundary,parallel,stop,&mut warm,&mut consume)?;
            ntsc_phase(engine,job,chroma,fields,batch_boundary,end,parallel,stop,timing,&mut consume)?;
        } else {
            ntsc_phase(engine,job,chroma,fields,start,end,parallel,stop,timing,&mut consume)?;
        }
        return Ok(())
    }
    let mut y=BufReader::new(File::open(&job.input)?);let mut c=BufReader::new(File::open(chroma)?);
    let mut cache:BTreeMap<usize,Prepared>=BTreeMap::new();
        for i in start..end {
            cancelled(stop)?;
            cache.retain(|&k,_|k>=i.saturating_sub(4));
            let indices=if geometry.system==System::PAL{pal_neighbors(fields,i,job.options.pal_temporal)}else{Vec::new()};
            for k in std::iter::once(i).chain(indices.iter().copied()){
                cancelled(stop)?;
                if let std::collections::btree_map::Entry::Vacant(slot)=cache.entry(k){
                    let a=read_field(&mut y,k,n)?;let b=read_field(&mut c,k,n)?;
                    slot.insert(engine.prepare(&a,&b,&fields[k])?);
                }
            }
            let neighbors:Vec<_>=indices.iter().map(|&k|(&cache[&k],i.abs_diff(k))).collect();
            let began=Instant::now();
            let corrected=engine.finish(&cache[&i],&neighbors);
            if i>=batch_boundary{record_pal(timing,&cache[&i],began.elapsed().as_secs_f64());}
            consume(i,corrected)?;
        }

    Ok(())
}
#[derive(Debug)]
pub struct Benchmark {pub system:System,pub fields:usize,pub warmup:usize,pub seconds:f64,pub field_rate:f64,pub parallel_fields:usize,pub io_timing:Option<IoTiming>,pub options:Options}
/// Benchmark the actual streaming engine, including input reads and PAL
/// look-ahead, but without producing any TBC output or copying chroma.
pub fn benchmark(job:&Job,stop:&AtomicBool,count:usize,warmup:usize)->Result<Benchmark>{
    benchmark_range(job,stop,count,warmup,0)
}
/// Start is the zero-based first warm-up field (or first measured field
/// when warmup is zero). Preserve original PAL temporal context.
pub fn benchmark_range(job:&Job,stop:&AtomicBool,count:usize,warmup:usize,start:usize)->Result<Benchmark>{
    cancelled(stop)?;
    let chroma=job.chroma.clone().unwrap_or_else(||companion(&job.input));
    let meta=job.metadata.clone().unwrap_or_else(||append(&job.input,".json"));
    let (geometry,fields)=load(&meta)?;
    let total=fields.len();
    let expected=(geometry.samples() as u64).checked_mul(total as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    let boundary=start.checked_add(warmup).context("Benchmark start overflow")?;
    ensure!(boundary<total&&count>0,"Not enough fields after start and warm-up");
    let count=count.min(total-boundary);
    let engine=Corrector::new(geometry.clone(),job.options)?;
    let mut started=Instant::now();
    let mut timing=IoTiming::default();
    process_range(&engine,job,&chroma,&fields,start,boundary+count,boundary,stop,&mut timing,|i,corrected|{
        std::hint::black_box(corrected);
        if warmup>0&&i+1==boundary{started=Instant::now();}
        Ok(())
    })?;
    Ok(Benchmark{system:geometry.system,fields:count,warmup,seconds:started.elapsed().as_secs_f64().max(1e-9),field_rate:geometry.field_rate(),parallel_fields:effective_parallel_fields(geometry.system,job.parallel_fields),io_timing:if timing.fields==count{Some(timing)}else{None},options:engine.options()})
}

#[derive(Clone,Copy,Debug,Default)]
pub struct FftComparison {
    pub fields:usize,
    pub samples:u64,
    pub changed:u64,
    pub max_difference:u16,
    pub squared_error:u128,
    pub protected_changes:u64,
    pub pal_regions:[PalDifference;3],
}
#[derive(Clone,Copy,Debug,Default)]
pub struct PalDifference{
    pub samples:u64,pub changed:u64,pub max_difference:u16,pub squared_error:u128,
    pub peak_field:usize,pub peak_row:usize,pub peak_column:usize,
}
impl PalDifference{
    pub fn rms(&self)->f64{(self.squared_error as f64/self.samples.max(1) as f64).sqrt()}
    fn add(&mut self,d:u16,field:usize,row:usize,column:usize){
        self.samples+=1;
        if d!=0{self.changed+=1;}
        self.squared_error+=(d as u128)*(d as u128);
        if d>self.max_difference{self.max_difference=d;self.peak_field=field;self.peak_row=row;self.peak_column=column;}
    }
}
impl FftComparison{
    fn merge(&mut self,other:Self){
        self.fields+=other.fields;
        self.samples+=other.samples;
        self.changed+=other.changed;
        self.max_difference=self.max_difference.max(other.max_difference);
        self.squared_error+=other.squared_error;
        self.protected_changes+=other.protected_changes;
    }
    pub fn rms(&self)->f64{(self.squared_error as f64/self.samples.max(1) as f64).sqrt()}
}
/// Compare both engines on the same real NTSC inputs without producing files.
/// This is intentionally a separate operation from throughput benchmarking.
// Use the full temporal pipeline in both passes, including the original
// look-ahead beyond the requested output range. Temporary storage keeps
// memory bounded; no user-visible output is published.
pub fn verify_pal(job:&Job,stop:&AtomicBool,count:usize)->Result<FftComparison>{
    verify_pal_range(job,stop,count,0)
}
pub fn verify_pal_range(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    verify_pal_range_impl(job,stop,count,start,false,false,false,false,false,false,false,false)
}
pub fn verify_pal_packed_range(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_packed_notch,"Packed notch comparison requires packed notch");
    verify_pal_range_impl(job,stop,count,start,true,false,false,false,false,false,false,false)
}
pub fn verify_pal_harmonic_range(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_harmonic_simd,"Harmonic SIMD comparison requires harmonic SIMD");
    verify_pal_range_impl(job,stop,count,start,false,true,false,false,false,false,false,false)
}
pub fn compare_pal_v6_baseline(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6,"V6 baseline comparison requires PAL V6");
    verify_pal_range_impl(job,stop,count,start,false,false,true,false,false,false,false,false)
}
pub fn compare_pal_v6_analysis(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6_packed_analysis,"Packed analysis comparison requires packed analysis");
    verify_pal_range_impl(job,stop,count,start,false,false,false,true,false,false,false,false)
}
pub fn compare_pal_v6_temporal(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6_shared_temporal,"Shared temporal comparison requires shared temporal FFT");
    verify_pal_range_impl(job,stop,count,start,false,false,false,false,true,false,false,false)
}
pub fn compare_pal_v6_spatial(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6_shared_spatial,"Shared spatial comparison requires shared spatial FFT");
    verify_pal_range_impl(job,stop,count,start,false,false,false,false,false,true,false,false)
}
pub fn compare_pal_v6_combined(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6_combined_temporal,"Combined temporal comparison requires combined temporal FFT");
    verify_pal_range_impl(job,stop,count,start,false,false,false,false,false,false,true,false)
}
pub fn compare_pal_v6_sparse(job:&Job,stop:&AtomicBool,count:usize,start:usize)->Result<FftComparison>{
    ensure!(job.options.pal_v6_sparse_analysis,"Sparse analysis comparison requires sparse analysis");
    verify_pal_range_impl(job,stop,count,start,false,false,false,false,false,false,false,true)
}
fn verify_pal_range_impl(job:&Job,stop:&AtomicBool,count:usize,start:usize,packed_only:bool,harmonic_only:bool,v6_baseline:bool,v6_analysis:bool,v6_temporal:bool,v6_spatial:bool,v6_combined:bool,v6_sparse:bool)->Result<FftComparison>{
    cancelled(stop)?;
    let chroma=job.chroma.clone().unwrap_or_else(||companion(&job.input));
    let meta=job.metadata.clone().unwrap_or_else(||append(&job.input,".json"));
    let (g,fields)=load(&meta)?;
    ensure!(g.system==System::PAL,"PAL comparison requires PAL input");
    ensure!(start<fields.len()&&count>0,"Comparison requires at least one field in range");
    let end=start.saturating_add(count).min(fields.len());
    let expected=(g.samples() as u64).checked_mul(fields.len() as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    let selected=job.options.resolved(System::PAL);
    let reference=Corrector::new(g.clone(),if packed_only{Options{pal_packed_notch:false,..selected}}else if harmonic_only{Options{pal_harmonic_simd:false,..selected}}else if v6_sparse{Options{pal_v6_sparse_analysis:false,..selected}}else if v6_combined{Options{pal_v6_combined_temporal:false,..selected}}else if v6_spatial{Options{pal_v6_shared_spatial:false,..selected}}else if v6_temporal{Options{pal_v6_shared_temporal:false,pal_v6_combined_temporal:false,..selected}}else if v6_analysis{Options{pal_v6_packed_analysis:false,pal_v6_sparse_analysis:false,..selected}}else if v6_baseline{Options{pal_v6:false,pal_v6_packed_analysis:false,pal_v6_shared_temporal:false,pal_v6_shared_spatial:false,pal_v6_combined_temporal:false,pal_v6_sparse_analysis:false,pal_fused_v3:true,pal_fused_v4:true,pal_fused_v5:true,pal_packed_highpass:true,pal_fused_analysis:true,pal_shared_analysis:true,pal_shared_chroma:true,..selected}}else{Options{fft_gaussian:false,fused_rows:false,pal_pair_cache:false,pal_fused_v4:false,pal_fused_pairs:false,pal_half_notch:false,pal_fused_v3:false,pal_fused_v5:false,pal_simd_sos:false,pal_packed_highpass:false,pal_sparse_phase:false,pal_pipeline:false,pal_fused_analysis:false,pal_shared_analysis:false,pal_shared_chroma:false,pal_prefetch:false,pal_packed_notch:false,pal_harmonic_simd:false,pal_v6:false,pal_v6_packed_analysis:false,pal_v6_shared_temporal:false,pal_v6_shared_spatial:false,pal_v6_combined_temporal:false,pal_v6_sparse_analysis:false,fast_norm:false,..selected}})?;
    let candidate=Corrector::new(g.clone(),selected)?;
    let mut temp=tempfile::tempfile()?;
    {
        let mut writer=BufWriter::with_capacity(g.samples()*2,&mut temp);
        process_range(&reference,job,&chroma,&fields,start,end,start,stop,&mut IoTiming::default(),|_,out|{
            let bytes:Vec<u8>=out.iter().flat_map(|x|x.to_le_bytes()).collect();
            writer.write_all(&bytes)?;
            Ok(())
        })?;
        writer.flush()?;
    }
    temp.seek(SeekFrom::Start(0))?;
    let mut reader=BufReader::with_capacity(g.samples()*2,temp);
    let mut bytes=vec![0u8;g.samples()*2];
    let mut total=FftComparison::default();
    let mut original=BufReader::new(File::open(&job.input)?);
    let (top,bottom)=g.bounds();
    process_range(&candidate,job,&chroma,&fields,start,end,start,stop,&mut IoTiming::default(),|field,out|{
        reader.read_exact(&mut bytes)?;
        let input=read_field(&mut original,field,g.samples())?;
        let valid:Vec<bool>=(0..g.height).map(|r|crate::valid_row(&fields[field],r)).collect();
        total.fields+=1;
        total.samples+=out.len() as u64;
        for (i,(p,&b)) in bytes.chunks_exact(2).zip(&out).enumerate(){
            let row=i/g.width;let x=i%g.width;
            let inside=row>=top&&row<bottom&&x>g.x0&&x<g.x1;
            let region=if !inside{2}else if !valid[row]{1}else{0};
            if region!=0&&b!=input[i]{total.protected_changes+=1;}
            let a=u16::from_le_bytes([p[0],p[1]]);
            let d=a.abs_diff(b);
            total.pal_regions[region].add(d,field,row,x);
            if d!=0{total.changed+=1;}
            total.max_difference=total.max_difference.max(d);
            total.squared_error+=(d as u128)*(d as u128);
        }
        Ok(())
    })?;
    Ok(total)
}
pub fn verify_fft(job:&Job,stop:&AtomicBool,count:usize)->Result<FftComparison>{
    let options=job.options.resolved(System::NTSC);
    compare_engines(job,stop,count,Options{fft_gaussian:false,..options},Options{fft_gaussian:true,..options})
}
pub fn verify_fast(job:&Job,stop:&AtomicBool,count:usize)->Result<FftComparison>{
    let options=job.options.resolved(System::NTSC);
    compare_engines(job,stop,count,Options{fft_gaussian:false,fast_norm:false,symmetric_fir:false,fused_rows:false,..options},Options{fast_norm:true,..options})
}
pub fn verify_fused(job:&Job,stop:&AtomicBool,count:usize)->Result<FftComparison>{
    let options=job.options.resolved(System::NTSC);
    compare_engines(job,stop,count,Options{ntsc_r3:false,fused_rows:false,..options},Options{ntsc_r3:false,fused_rows:true,..options})
}
pub fn verify_r4(job:&Job,stop:&AtomicBool,count:usize)->Result<FftComparison>{
    let options=job.options.resolved(System::NTSC);
    compare_engines(job,stop,count,Options{ntsc_r3:true,fft_gaussian:false,fast_norm:false,symmetric_fir:false,fused_rows:false,..options},Options{ntsc_r3:false,..options})
}
fn compare_engines(job:&Job,stop:&AtomicBool,count:usize,reference:Options,candidate:Options)->Result<FftComparison>{
    cancelled(stop)?;
    let chroma=job.chroma.clone().unwrap_or_else(||companion(&job.input));
    let meta=job.metadata.clone().unwrap_or_else(||append(&job.input,".json"));
    let (g,fields)=load(&meta)?;
    ensure!(g.system==System::NTSC,"Engine comparison requires NTSC input");
    let expected=(g.samples() as u64).checked_mul(fields.len() as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    let end=count.min(fields.len());
    ensure!(end>0,"Comparison requires at least one field");
    let direct=Corrector::new(g.clone(),reference)?;
    let fft=Corrector::new(g.clone(),candidate)?;
    let parallel=effective_parallel_fields(g.system,job.parallel_fields);
    let mut reader=BatchReader::new(job,&chroma,g.samples(),0)?;
    let mut total=FftComparison::default();
    while reader.next<end {
        let count=parallel.min(end-reader.next);
        let batch=reader.read(count,stop)?;
        let start=batch.start;
        let results:Vec<Result<FftComparison>>=batch.fields.into_par_iter().enumerate().map(|(i,(y,c))|{
            cancelled(stop)?;
            crate::dsp::field_worker(||{
                let m=&fields[start+i];
                let a=direct.finish(&direct.prepare(&y,&c,m)?,&[]);
                let b=fft.finish(&fft.prepare(&y,&c,m)?,&[]);
                let mut stat=FftComparison{fields:1,samples:y.len() as u64,..Default::default()};
                let (top,bottom)=g.bounds();
                for (i,(&a,&b)) in a.iter().zip(&b).enumerate(){
                    let d=a.abs_diff(b);
                    if d!=0{stat.changed+=1;}
                    stat.max_difference=stat.max_difference.max(d);
                    stat.squared_error+=(d as u128)*(d as u128);
                    if b!=y[i] {
                        let r=i/g.width;let x=i%g.width;
                        if r<top||r>=bottom||x<=g.x0||x>=g.x1||!crate::valid_row(m,r){stat.protected_changes+=1;}
                    }
                }
                Ok(stat)
            })
        }).collect();
        for r in results{total.merge(r?);}
    }
    Ok(total)
}
// The writer owns its buffer and receives fields in chronological order.
// No additional DSP pool is created. The channel bounds memory usage.
fn write_luma_queue<W:Write>(writer:W,rx:mpsc::Receiver<Vec<u16>>,stop:&AtomicBool)->Result<(usize,f64)>{
    let mut writer=BufWriter::with_capacity(8*1024*1024,writer);
    let mut bytes=Vec::new();
    let mut count=0usize;
    let mut seconds=0.0;
    for field in rx{
        cancelled(stop)?;
        let began=Instant::now();
        bytes.clear();
        bytes.reserve(field.len()*2);
        for v in field{bytes.extend_from_slice(&v.to_le_bytes());}
        writer.write_all(&bytes).context("Write queued luma field")?;
        seconds+=began.elapsed().as_secs_f64();
        count+=1;
    }
    cancelled(stop)?;
    let began=Instant::now();
    writer.flush().context("Flush queued luma output")?;
    seconds+=began.elapsed().as_secs_f64();
    Ok((count,seconds))
}
pub fn run(job:&Job,stop:&AtomicBool,progress:impl FnMut(Progress))->Result<PathBuf>{
    run_with_output_queue(job,stop,false,progress)
}
pub fn run_with_output_queue(job:&Job,stop:&AtomicBool,async_write:bool,mut progress:impl FnMut(Progress))->Result<PathBuf>{
    cancelled(stop)?;
    ensure!(job.input.extension().and_then(|v|v.to_str()).is_some_and(|v|v.eq_ignore_ascii_case("tbc")),"Select a luma .tbc file");
    let chroma=job.chroma.clone().unwrap_or_else(||companion(&job.input));
    let meta=job.metadata.clone().unwrap_or_else(||append(&job.input,".json"));
    let output=job.output.clone().unwrap_or_else(||default_output(&job.input));
    ensure!(output.extension().and_then(|v|v.to_str()).is_some_and(|v|v.eq_ignore_ascii_case("tbc")),"Output must have a .tbc extension");
    let targets=[output.clone(),companion(&output),append(&output,".json")];
    let inputs=[job.input.clone(),chroma.clone(),meta.clone()];
    check_paths(&inputs,&targets)?;
    let (geometry,fields)=load(&meta)?;
    let n=geometry.samples();let total=fields.len();
    let expected=(n as u64).checked_mul(total as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    let engine=Corrector::new(geometry.clone(),job.options)?;
    let parent=output.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut y_stage=tempfile::NamedTempFile::new_in(parent)?;
    let mut c_stage=tempfile::NamedTempFile::new_in(parent)?;
    let mut j_stage=tempfile::NamedTempFile::new_in(parent)?;
    progress(Progress::Started{geometry:geometry.clone(),fields:total});
    let started=Instant::now();
    let mut timing=IoTiming::default();
    let write_seconds;
    let mut queue_wait_seconds=0.0;
    let mut drain_seconds=0.0;
    if async_write{
        // At most 24 queued raw output fields plus the writer's buffer.
        // On consumer failure dropping the sender closes the channel;
        // on writer failure dropping the receiver unblocks the producer.
        write_seconds=std::thread::scope(|scope|->Result<f64>{
            let (tx,rx)=mpsc::sync_channel::<Vec<u16>>(24);
            let file=y_stage.as_file_mut();
            let handle=scope.spawn(move||write_luma_queue(file,rx,stop));
            let result=process_range(&engine,job,&chroma,&fields,0,total,0,stop,&mut timing,|i,corrected|{
                let began=Instant::now();
                let sent=tx.send(corrected);
                queue_wait_seconds+=began.elapsed().as_secs_f64();
                sent.context("Luma writer stopped")?;
                progress(Progress::Fields{done:i+1,total,fields_per_second:(i+1) as f64/started.elapsed().as_secs_f64().max(0.001)});
                Ok(())
            });
            drop(tx);
            let began=Instant::now();
            let written=handle.join().map_err(|_|anyhow::anyhow!("Luma writer panicked"))?;
            drain_seconds=began.elapsed().as_secs_f64();
            let (count,seconds)=written?;
            result?;
            ensure!(count==total,"Luma writer field count mismatch");
            Ok(seconds)
        })?;
    }else{
        let mut write_time=0.0;
        let mut writer=BufWriter::with_capacity(2*n,y_stage.as_file_mut());
        process_range(&engine,job,&chroma,&fields,0,total,0,stop,&mut timing,|i,corrected|{
            let began=Instant::now();
            let mut bytes=Vec::with_capacity(2*n);for v in corrected{bytes.extend_from_slice(&v.to_le_bytes());}
            writer.write_all(&bytes)?;
            write_time+=began.elapsed().as_secs_f64();
            progress(Progress::Fields{done:i+1,total,fields_per_second:(i+1) as f64/started.elapsed().as_secs_f64().max(0.001)});
            Ok(())
        })?;
        let began=Instant::now();
        writer.flush()?;
        write_time+=began.elapsed().as_secs_f64();
        write_seconds=write_time;
    }
    progress(Progress::LumaProfile{seconds:started.elapsed().as_secs_f64(),write_seconds,queue_wait_seconds,drain_seconds,timing});
    cancelled(stop)?;
    let mut src=BufReader::new(File::open(&chroma)?);let mut buf=vec![0u8;8*1024*1024];let mut done=0u64;
    progress(Progress::Chroma{done,total:expected});
    loop{
        cancelled(stop)?;let n=src.read(&mut buf)?;if n==0{break}
        c_stage.write_all(&buf[..n])?;done+=n as u64;progress(Progress::Chroma{done,total:expected});
    }
    ensure!(done==expected,"Chroma changed during processing");
    std::io::copy(&mut File::open(&meta)?,j_stage.as_file_mut())?;
    for p in [&y_stage,&c_stage,&j_stage]{p.as_file().sync_all()?;}
    cancelled(stop)?;
    // Publish only completed files, never overwrite. Roll back this job's
    // published companions if a later persist fails.
    let mut published=Vec::new();
    for (stage,target) in [c_stage,j_stage,y_stage].into_iter().zip([&targets[1],&targets[2],&targets[0]]){
        match stage.persist_noclobber(target){
            Ok(_)=>published.push(target),
            Err(e)=>{for p in published{let _=fs::remove_file(p);}return Err(e.error).context("Could not publish output without overwriting existing files");}
        }
    }
    progress(Progress::Completed{output:output.clone()});Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pal_batches_match_serial_temporal_output(){
        let dir=tempfile::tempdir().unwrap();
        let input=dir.path().join("input.tbc");
        let chroma=dir.path().join("input_chroma.tbc");
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let count=9;
        let mut y=File::create(&input).unwrap();
        let mut c=File::create(&chroma).unwrap();
        for i in 0..count{
            let ys:Vec<u16>=(0..g.samples()).map(|x|(28000+(x*71+i*123)%5000) as u16).collect();
            let cs:Vec<u16>=(0..g.samples()).map(|x|[43767,32767,21767,32767][(x%g.width+i)%4]).collect();
            for (f,s) in [(&mut y,ys),(&mut c,cs)]{
                let bytes:Vec<_>=s.iter().flat_map(|x|x.to_le_bytes()).collect();
                f.write_all(&bytes).unwrap();
            }
        }
        drop((y,c));
        let mut meta:Vec<_>=(0..count).map(|i|FieldMeta{is_first_field:i%2==0,..Default::default()}).collect();
        meta[3].is_duplicate_field=true;
        meta[4].dropouts.field_line.push(120);
        let stop=AtomicBool::new(false);
        let options=Options::default();
        let engine=Corrector::new(g,options).unwrap();
        let pool=rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let job=Job{input,chroma:Some(chroma.clone()),metadata:None,output:None,options,parallel_fields:1,sync_io:true};
        let mut reference=Vec::new();
        pool.install(||process_range(&engine,&job,&chroma,&meta,0,count,4,&stop,&mut IoTiming::default(),|i,v|{
            assert_eq!(i,reference.len());reference.push(v);Ok(())
        })).unwrap();
        let mut seen=0;
        pool.install(||process_range(&engine,&Job{parallel_fields:3,..job.clone()},&chroma,&meta,0,count,4,&stop,&mut IoTiming::default(),|i,v|{
            assert_eq!(i,seen);assert_eq!(v,reference[i]);seen+=1;Ok(())
        })).unwrap();
        assert_eq!(seen,count);
        let cached_options=Options{pal_pair_cache:true,..options};
        let cached_engine=Corrector::new(engine.geometry().clone(),cached_options).unwrap();
        let mut timing=IoTiming::default();
        seen=0;
        pool.install(||process_range(&cached_engine,&Job{parallel_fields:3,options:cached_options,..job.clone()},&chroma,&meta,0,count,4,&stop,&mut timing,|i,v|{
            assert_eq!(i,seen);assert_eq!(v,reference[i]);seen+=1;Ok(())
        })).unwrap();
        assert_eq!(seen,count);
        assert_eq!(timing.fields,count-4);
        let fused_options=Options{pal_fused_pairs:true,..cached_options};
        let fused_engine=Corrector::new(engine.geometry().clone(),fused_options).unwrap();
        seen=0;
        pool.install(||process_range(&fused_engine,&Job{parallel_fields:3,options:fused_options,..job.clone()},&chroma,&meta,0,count,4,&stop,&mut IoTiming::default(),|i,v|{
            assert_eq!(i,seen);assert_eq!(v,reference[i]);seen+=1;Ok(())
        })).unwrap();
        assert_eq!(seen,count);
        let mut range_timing=IoTiming::default();
        let mut seen_range=2;
        pool.install(||process_range(&fused_engine,&Job{parallel_fields:3,options:fused_options,..job.clone()},&chroma,&meta,2,7,3,&stop,&mut range_timing,|i,v|{
            assert_eq!(i,seen_range);assert_eq!(v,reference[i]);seen_range+=1;Ok(())
        })).unwrap();
        assert_eq!(seen_range,7);assert_eq!(range_timing.fields,4);
        let prefetch_options=Options{pal_prefetch:true,..fused_options};
        let prefetch_engine=Corrector::new(engine.geometry().clone(),prefetch_options).unwrap();
        let prefetch_job=Job{parallel_fields:3,options:prefetch_options,sync_io:false,..job.clone()};
        for (start,end,boundary) in [(0,count,0),(0,count,4),(2,8,3)]{
            let mut timing=IoTiming::default();
            let mut seen=start;
            pool.install(||process_range(&prefetch_engine,&prefetch_job,&chroma,&meta,start,end,boundary,&stop,&mut timing,|i,v|{
                assert_eq!(i,seen);assert_eq!(v,reference[i]);seen+=1;Ok(())
            })).unwrap();
            assert_eq!(seen,end);
            assert_eq!(timing.fields,end-boundary);
        }
        let failure=pool.install(||process_range(&prefetch_engine,&prefetch_job,&chroma,&meta,0,count,4,&stop,&mut IoTiming::default(),|_,_|anyhow::bail!("consumer error")));
        assert_eq!(failure.unwrap_err().to_string(),"consumer error");
        let pipeline_options=Options{pal_pipeline:true,..fused_options};
        let pipeline_engine=Corrector::new(engine.geometry().clone(),pipeline_options).unwrap();
        let pipeline_job=Job{parallel_fields:3,options:pipeline_options,sync_io:false,..job.clone()};
        for boundary in [0,4]{
            let mut timing=IoTiming::default();
            seen=0;
            pool.install(||process_range(&pipeline_engine,&pipeline_job,&chroma,&meta,0,count,boundary,&stop,&mut timing,|i,v|{
                assert_eq!(i,seen);assert_eq!(v,reference[i]);seen+=1;Ok(())
            })).unwrap();
            assert_eq!(seen,count);
            assert_eq!(timing.fields,count-boundary);
            if boundary==0{assert!(timing.pal_overlap_batches>0);}
        }
        let failure=pool.install(||process_range(&pipeline_engine,&pipeline_job,&chroma,&meta,0,count,0,&stop,&mut IoTiming::default(),|_,_|anyhow::bail!("consumer error")));
        assert_eq!(failure.unwrap_err().to_string(),"consumer error");
    }
    #[test]
    fn bounded_pipeline_preserves_order_and_warmup(){
        let dir=tempfile::tempdir().unwrap();
        let input=dir.path().join("input.tbc");
        let chroma=dir.path().join("input_chroma.tbc");
        let g=Geometry{system:System::NTSC,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894};
        let count=9;
        let mut y=File::create(&input).unwrap();
        let mut c=File::create(&chroma).unwrap();
        for i in 0..count {
            let samples:Vec<_>=(0..g.samples()).map(|x|((x+i*123)%65536) as u16).collect();
            let bytes:Vec<_>=samples.iter().flat_map(|x|x.to_le_bytes()).collect();
            y.write_all(&bytes).unwrap();
            c.write_all(&bytes).unwrap();
        }
        drop((y,c));
        let meta=vec![FieldMeta::default();count];
        let stop=AtomicBool::new(false);
        let options=Options{ntsc_strength:0.0,..Options::default()};
        let engine=Corrector::new(g.clone(),options).unwrap();
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for sync_io in [false,true] {
            let job=Job{input:input.clone(),chroma:Some(chroma.clone()),metadata:None,output:None,options,parallel_fields:3,sync_io};
            let mut timing=IoTiming::default();
            let mut seen=Vec::new();
            pool.install(||process_range(&engine,&job,&chroma,&meta,0,count,4,&stop,&mut timing,|i,v|{
                assert_eq!(v.len(),g.samples());
                assert!(v.iter().enumerate().all(|(x,&s)|s==((x+i*123)%65536) as u16));
                seen.push(i);Ok(())
            })).unwrap();
            assert_eq!(seen,(0..count).collect::<Vec<_>>());
            assert_eq!(timing.fields,count-4);
            let result=pool.install(||process_range(&engine,&job,&chroma,&meta,0,count,0,&stop,&mut IoTiming::default(),|_,_|anyhow::bail!("consumer error")));
            assert_eq!(result.unwrap_err().to_string(),"consumer error");
        }
    }
}

#[cfg(test)]
mod queued_writer_tests{
    use super::*;
    #[test]
    fn queued_writer_preserves_order_and_little_endian_bytes(){
        let stop=AtomicBool::new(false);
        let mut bytes=Vec::new();
        let fields=vec![vec![0u16,1,256,65535],vec![12345,54321,0,1]];
        let expected:Vec<u8>=fields.iter().flatten().flat_map(|v|v.to_le_bytes()).collect();
        let (tx,rx)=mpsc::sync_channel(2);
        for field in fields{tx.send(field).unwrap();}
        drop(tx);
        let (count,_)=write_luma_queue(&mut bytes,rx,&stop).unwrap();
        assert_eq!(count,2);
        assert_eq!(bytes,expected);
    }
    #[test]
    fn queued_writer_reports_flush_failure_and_cancel(){
        struct Broken;
        impl Write for Broken{
            fn write(&mut self,_:&[u8])->std::io::Result<usize>{Err(std::io::Error::other("test write error"))}
            fn flush(&mut self)->std::io::Result<()>{Ok(())}
        }
        let stop=AtomicBool::new(false);
        let (tx,rx)=mpsc::sync_channel(1);
        tx.send(vec![1u16,2]).unwrap();drop(tx);
        assert!(write_luma_queue(Broken,rx,&stop).is_err());
        let (tx,rx)=mpsc::sync_channel(1);
        tx.send(vec![1u16,2]).unwrap();drop(tx);
        stop.store(true,Ordering::Relaxed);
        assert!(write_luma_queue(Vec::<u8>::new(),rx,&stop).is_err());
    }
}
