//! TBC input/output adapter. The filter library does not depend on file paths.
use crate::{Corrector,FieldMeta,Geometry,Prepared,System,PalSettings,NoiseSettings,ChromaSettings,DeringingSettings};
use anyhow::{Context,Result,ensure};
use serde::Deserialize;
pub use crate::preview_color::ColorPreview;
use crate::preview_color::Levels;
use rayon::prelude::*;
use std::{collections::{BTreeMap,BTreeSet},fs::{self,File},io::{BufReader,BufWriter,Read,Write,Seek,SeekFrom},path::{Path,PathBuf},sync::{atomic::{AtomicBool,Ordering},mpsc},time::{Duration,Instant}};

#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Video {system:System,field_width:usize,field_height:usize,sample_rate:f64,active_video_start:usize,active_video_end:usize,number_of_sequential_fields:usize,#[serde(default)] black_16b_ire:Option<f64>,#[serde(default)] white_16b_ire:Option<f64>,#[serde(default)] colour_burst_start:Option<usize>,#[serde(default)] colour_burst_end:Option<usize>}
#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Metadata {video_parameters:Video,fields:Vec<FieldMeta>}
#[derive(Clone,Debug)]
pub struct Job {pub input:PathBuf,pub output:Option<PathBuf>,pub pal_extreme:bool,pub pal_settings:Option<PalSettings>,pub noise:NoiseSettings,pub chroma_adjust:ChromaSettings,pub deringing:DeringingSettings}
#[derive(Clone,Debug)]
pub enum Progress {Started{geometry:Geometry,fields:usize,pal_extreme:bool,pal_custom:bool},Fields{done:usize,total:usize,fields_per_second:f64},LumaProfile{seconds:f64,write_seconds:f64,queue_wait_seconds:f64,drain_seconds:f64,timing:IoTiming},Chroma{done:u64,total:u64},ChromaProfile{bytes:u64,seconds:f64,method:String},Completed{output:PathBuf}}
fn append(p:&Path,s:&str)->PathBuf{let mut name=p.as_os_str().to_os_string();name.push(s);PathBuf::from(name)}
fn sibling(p:&Path,s:&str)->PathBuf{
    let mut name=p.file_stem().unwrap_or_default().to_os_string();name.push(s);p.with_file_name(name)
}
pub fn default_output(p:&Path)->PathBuf{sibling(p,"_CrosshatchFix.tbc")}
fn companion(p:&Path)->PathBuf{sibling(p,"_chroma.tbc")}
fn load(path:&Path)->Result<(Geometry,Vec<FieldMeta>)>{let (g,m,_)=load_preview_metadata(path)?;Ok((g,m))}
fn load_preview_metadata(path:&Path)->Result<(Geometry,Vec<FieldMeta>,Levels)>{
    let bytes=fs::read(path).with_context(||format!("Read metadata: {}",path.display()))?;
    let bytes=bytes.strip_prefix(&[0xef,0xbb,0xbf]).unwrap_or(&bytes);
    let m:Metadata=serde_json::from_slice(bytes).context("Invalid TBC JSON metadata")?;
    let p=m.video_parameters;
    let g=Geometry{system:p.system,width:p.field_width,height:p.field_height,sample_rate:p.sample_rate,x0:p.active_video_start,x1:p.active_video_end};
    g.validate()?;
    ensure!(!m.fields.is_empty()&&m.fields.len()==p.number_of_sequential_fields,"Inconsistent field count");
    let (black,white)=match (p.black_16b_ire,p.white_16b_ire){
        (Some(b),Some(w)) if b.is_finite()&&w.is_finite()&&w>b=>(b,w),
        _=>(14745.6,59417.6),
    };
    let levels=Levels{black,white,burst_start:p.colour_burst_start,burst_end:p.colour_burst_end};
    Ok((g,m.fields,levels))
}
pub fn inspect(input:&Path)->Result<(Geometry,usize)>{let (g,m)=load(&append(input,".json"))?;Ok((g,m.len()))}

pub fn production_job(input:PathBuf,output:Option<PathBuf>)->Result<Job>{
    production_job_with_profile(input,output,false)
}
pub fn production_job_with_profile(input:PathBuf,output:Option<PathBuf>,pal_extreme:bool)->Result<Job>{
    production_job_with_settings(input,output,pal_extreme,None)
}
pub fn production_job_with_settings(input:PathBuf,output:Option<PathBuf>,pal_extreme:bool,pal_settings:Option<PalSettings>)->Result<Job>{
    let (geometry,_)=inspect(&input)?;
    Corrector::with_settings(geometry,pal_extreme,pal_settings)?;
    Ok(Job{input,output,pal_extreme,pal_settings,noise:NoiseSettings::default(),chroma_adjust:ChromaSettings::default(),deringing:DeringingSettings::default()})
}
/// Random-access preview using the exact production corrector and neighbor selection.
pub struct PreviewSource {input:PathBuf,chroma:PathBuf,geometry:Geometry,fields:Vec<FieldMeta>,levels:Levels}
pub struct Preview {pub width:usize,pub height:usize,pub original:Vec<u16>,pub corrected:Vec<u16>,pub color:Option<ColorPreview>,pub black:f64,pub white:f64}
impl PreviewSource {
    pub fn open(input:PathBuf)->Result<Self>{
        let chroma=companion(&input);
        let (geometry,fields,levels)=load_preview_metadata(&append(&input,".json"))?;
        let expected=(geometry.samples() as u64).checked_mul(fields.len() as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
        for p in [&input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
        Ok(Self{input,chroma,geometry,fields,levels})
    }
    pub fn geometry(&self)->&Geometry{&self.geometry}
    pub fn field_count(&self)->usize{self.fields.len()}
    pub fn render(&self,index:usize,pal_extreme:bool,pal_settings:Option<PalSettings>)->Result<Preview>{
        self.render_with_noise(index,pal_extreme,pal_settings,NoiseSettings::default())
    }
    pub fn render_with_noise(&self,index:usize,pal_extreme:bool,pal_settings:Option<PalSettings>,noise:NoiseSettings)->Result<Preview>{
        self.render_with_adjustments(index,pal_extreme,pal_settings,noise,ChromaSettings::default())
    }
    pub fn render_with_adjustments(&self,index:usize,pal_extreme:bool,pal_settings:Option<PalSettings>,noise:NoiseSettings,chroma_adjust:ChromaSettings)->Result<Preview>{
        self.render_with_deringing(index,pal_extreme,pal_settings,noise,chroma_adjust,DeringingSettings::default())
    }
    pub fn render_with_deringing(&self,index:usize,pal_extreme:bool,pal_settings:Option<PalSettings>,noise:NoiseSettings,chroma_adjust:ChromaSettings,deringing:DeringingSettings)->Result<Preview>{
        deringing.validate()?;
        chroma_adjust.validate()?;
        ensure!(index<self.fields.len(),"Field index out of range");
        noise.validate()?;
        let engine=Corrector::with_settings(self.geometry.clone(),pal_extreme,pal_settings)?;
        let job=Job{input:self.input.clone(),output:None,pal_extreme,pal_settings,noise,chroma_adjust,deringing};
        let stop=AtomicBool::new(false);
        let read=|i|{
            let mut reader=BatchReader::new(&job,&self.chroma,self.geometry.samples(),i)?;
            reader.read(1,&stop)?.fields.pop().context("Missing preview field")
        };
        let (y,c)=read(index)?;
        let crosshatch=|k:usize,y:&[u16],c:&[u16]|->Result<Vec<u16>>{
            let p=engine.prepare(y,c,&self.fields[k])?;
            let mut neighbors=Vec::new();
            if pal_extreme{
                for i in pal_neighbors(&self.fields,k){
                    let (ny,nc)=read(i)?;
                    neighbors.push((engine.prepare(&ny,&nc,&self.fields[i])?,k.abs_diff(i)));
                }
            }
            let refs:Vec<_>=neighbors.iter().map(|(p,d)|(p,*d)).collect();
            Ok(engine.finish(&p,&refs))
        };
        let mut corrected=crosshatch(index,&y,&c)?;
        if noise.active(){
            let indices=crate::denoise::neighbors(&self.fields,index,noise);
            let mut owned=Vec::new();
            for &k in &indices{
                let (ny,nc)=read(k)?;
                owned.push(crosshatch(k,&ny,&nc)?);
            }
            let refs:Vec<_>=indices.iter().zip(&owned).map(|(&k,v)|(v.as_slice(),&self.fields[k])).collect();
            corrected=crate::denoise::correct(&corrected,&self.fields[index],&refs,&self.geometry,noise);
        }
        let g=&self.geometry;
        let (top,bottom)=g.bounds();
        let crop=|samples:&[u16]|->Vec<u16>{(top..bottom).flat_map(|r|samples[r*g.width+g.x0..r*g.width+g.x1].iter().copied()).collect()};
        let original=crop(&y);
        if deringing.active(){corrected=crate::deringing::correct(&corrected,&self.fields[index],g,deringing);}
        let corrected=crop(&corrected);
        let mut color=crate::preview_color::decode(g,self.levels,&c,&original,&corrected);
        if chroma_adjust.active(){
            let adjusted=crate::chroma_adjust::correct(&c,&self.fields[index],g,chroma_adjust);
            let adjusted_color=crate::preview_color::decode(g,self.levels,&adjusted,&original,&corrected);
            color=match (color,adjusted_color){
                (Some(mut a),Some(b))=>{a.corrected_rgb=b.corrected_rgb;Some(a)},
                _=>None,
            };
        }
        Ok(Preview{width:g.x1-g.x0,height:bottom-top,original,corrected,color,black:self.levels.black,white:self.levels.white})
    }
}
fn cancelled(stop:&AtomicBool)->Result<()>{ensure!(!stop.load(Ordering::Relaxed),"Cancelled");Ok(())}
fn output_exists(p:&Path)->bool{fs::symlink_metadata(p).is_ok()}
fn check_paths(input:&[PathBuf],targets:&[PathBuf])->Result<()>{
    let paths=input.iter().map(fs::canonicalize).collect::<std::io::Result<Vec<_>>>()?;
    ensure!(paths[0]!=paths[1]&&paths[0]!=paths[2]&&paths[1]!=paths[2],"Input files must be distinct");
    for p in targets{ensure!(!output_exists(p),"Will not overwrite: {}",p.display());}
    Ok(())
}

fn effective_parallel_fields(system:System)->usize{
    let workers=rayon::current_num_threads().max(1);
    match system{System::PAL=>workers.min(12),System::NTSC=>workers.min(5)}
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
fn independent_phase(engine:&Corrector,job:&Job,chroma:&Path,meta:&[FieldMeta],start:usize,end:usize,parallel:usize,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    if start==end{return Ok(())}
    let mut reader=BatchReader::new(job,chroma,engine.geometry().samples(),start)?;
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
fn pal_neighbors(fields:&[FieldMeta],i:usize)->Vec<usize>{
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
// Read and prepare a bounded batch of PAL fields.
fn prepare_pal_until(engine:&Corrector,rx:&mpsc::Receiver<RawBatch>,next:&mut usize,fields:&[FieldMeta],needed:usize,parallel:usize,stop:&AtomicBool)->Result<(Vec<(usize,Prepared)>,f64,f64)>{
    let mut prepared=Vec::new();
    let mut read_seconds=0.0;
    let mut wait_seconds=0.0;
    while *next<needed{
        cancelled(stop)?;
        let count=parallel.min(needed-*next);
        let began=Instant::now();
        let batch=rx.recv().context("PAL input reader stopped before completing range")?;
        wait_seconds+=began.elapsed().as_secs_f64();
        ensure!(batch.start==*next&&batch.fields.len()==count,"PAL input batches out of order");
        *next+=count;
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

fn pal_range(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],parallel:usize,stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    let end=fields.len();
    let mut reader=BatchReader::new(job,chroma,engine.geometry().samples(),0)?;
    std::thread::scope(|scope|->Result<()>{
        let (tx,rx)=mpsc::sync_channel::<RawBatch>(0);
        let handle=scope.spawn(move||->Result<()>{
            let mut i=0usize;
            while i<end{
                let next=i.saturating_add(parallel).min(end);
                let needed=next.saturating_add(4).min(end);
                while reader.next<needed{
                    let count=parallel.min(needed-reader.next);
                    let batch=reader.read(count,stop)?;
                    if tx.send(batch).is_err(){return Ok(())}
                }
                i=next;
            }
            Ok(())
        });
        let result=(||->Result<()>{
            let mut cache:BTreeMap<usize,Prepared>=BTreeMap::new();
            let mut pairs:BTreeMap<(usize,usize),Vec<f64>>=BTreeMap::new();
            let mut i=0usize;
            let mut read_next=0usize;
            while i<end{
                cancelled(stop)?;
                cache.retain(|&k,_|k>=i.saturating_sub(4));
                pairs.retain(|&(_,b),_|b>=i);
                let next=i.saturating_add(parallel).min(end);
                let needed=next.saturating_add(4).min(end);
                let (ready,read_seconds,wait_seconds)=prepare_pal_until(engine,&rx,&mut read_next,fields,needed,parallel,stop)?;
                cache.extend(ready);
                timing.read_seconds+=read_seconds;
                timing.wait_seconds+=wait_seconds;
                let mut missing=BTreeSet::new();
                for k in i..next{
                    for n in pal_neighbors(fields,k){
                        let key=(k.min(n),k.max(n));
                        if !pairs.contains_key(&key){missing.insert(key);}
                    }
                }
                let results:Vec<Result<((usize,usize),Vec<f64>,f64)>>=missing.into_iter().collect::<Vec<_>>().into_par_iter().map(|(a,b)|{
                    cancelled(stop)?;
                    let (Prepared::Pal(p),Prepared::Pal(n))=(&cache[&a],&cache[&b]) else{unreachable!()};
                    let began=Instant::now();
                    let w=crate::dsp::field_worker(||crate::pal::pair_similarity(p,n,b-a,engine.geometry()));
                    Ok(((a,b),w,began.elapsed().as_secs_f64()))
                }).collect();
                for result in results{
                    let (key,w,seconds)=result?;
                    timing.pal_stage_seconds[4]+=seconds;
                    pairs.insert(key,w);
                }
                let outputs:Vec<Result<(Vec<u16>,f64)>>=(i..next).into_par_iter().map(|k|{
                    cancelled(stop)?;
                    let indices=pal_neighbors(fields,k);
                    let began=Instant::now();
                    let out=crate::dsp::field_worker(||{
                        let Prepared::Pal(p)=&cache[&k] else{unreachable!()};
                        let cached:Vec<_>=indices.iter().map(|&n|{
                            let Prepared::Pal(p)=&cache[&n] else{unreachable!()};
                            (p,k.abs_diff(n),pairs[&(k.min(n),k.max(n))].as_slice())
                        }).collect();
                        crate::pal::finish_cached(p,&cached,engine.geometry())
                    });
                    Ok((out,began.elapsed().as_secs_f64()))
                }).collect();
                for (k,out) in outputs.into_iter().enumerate(){
                    cancelled(stop)?;
                    let (out,seconds)=out?;
                    record_pal(timing,&cache[&(i+k)],seconds);
                    consume(i+k,out)?;
                }
                i=next;
            }
            Ok(())
        })();
        drop(rx);
        let read_result=handle.join().map_err(|_|anyhow::anyhow!("PAL input reader panicked"))?;
        read_result?;
        result
    })
}
fn crosshatch_process(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],stop:&AtomicBool,timing:&mut IoTiming,consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    let parallel=effective_parallel_fields(engine.geometry().system);
    match engine.geometry().system{
        System::PAL if engine.pal_extreme()=>pal_range(engine,job,chroma,fields,parallel,stop,timing,consume),
        System::PAL|System::NTSC=>independent_phase(engine,job,chroma,fields,0,fields.len(),parallel,stop,timing,consume)
    }
}
// Stream a bounded window of already crosshatch-corrected fields. No
// temporary intermediate TBC and no recursively denoised references.
fn process_with_noise(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    if !job.noise.active(){return crosshatch_process(engine,job,chroma,fields,stop,timing,consume)}
    let reach=job.noise.reach();
    let mut cache=BTreeMap::<usize,Vec<u16>>::new();
    let mut next=0usize;
    let emit=|i:usize,cache:&mut BTreeMap<usize,Vec<u16>>,consume:&mut dyn FnMut(usize,Vec<u16>)->Result<()>|->Result<()>{
        cancelled(stop)?;
        let indices=crate::denoise::neighbors(fields,i,job.noise);
        let refs:Vec<_>=indices.iter().map(|&k|(cache[&k].as_slice(),&fields[k])).collect();
        let out=crate::denoise::correct(&cache[&i],&fields[i],&refs,engine.geometry(),job.noise);
        consume(i,out)?;
        cache.retain(|&k,_|k>=(i+1).saturating_sub(reach));
        Ok(())
    };
    crosshatch_process(engine,job,chroma,fields,stop,timing,|i,v|{
        cache.insert(i,v);
        while next+reach<=i&&next<fields.len(){
            emit(next,&mut cache,&mut consume)?;
            next+=1;
        }
        Ok(())
    })?;
    while next<fields.len(){
        emit(next,&mut cache,&mut consume)?;
        next+=1;
    }
    Ok(())
}
fn process(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],stop:&AtomicBool,timing:&mut IoTiming,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    if !job.deringing.active(){return process_with_noise(engine,job,chroma,fields,stop,timing,consume)}
    process_with_noise(engine,job,chroma,fields,stop,timing,|i,v|{
        cancelled(stop)?;
        let out=crate::deringing::correct(&v,&fields[i],engine.geometry(),job.deringing);
        consume(i,out)
    })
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
pub fn run(job:&Job,stop:&AtomicBool,mut progress:impl FnMut(Progress))->Result<PathBuf>{
    cancelled(stop)?;
    job.noise.validate()?;
    job.chroma_adjust.validate()?;
    job.deringing.validate()?;
    ensure!(job.input.extension().and_then(|v|v.to_str()).is_some_and(|v|v.eq_ignore_ascii_case("tbc")),"Select a luma .tbc file");
    let chroma=companion(&job.input);
    let meta=append(&job.input,".json");
    let output=job.output.clone().unwrap_or_else(||default_output(&job.input));
    ensure!(output.extension().and_then(|v|v.to_str()).is_some_and(|v|v.eq_ignore_ascii_case("tbc")),"Output must have a .tbc extension");
    let targets=[output.clone(),companion(&output),append(&output,".json")];
    let inputs=[job.input.clone(),chroma.clone(),meta.clone()];
    check_paths(&inputs,&targets)?;
    let (geometry,fields)=load(&meta)?;
    let n=geometry.samples();let total=fields.len();
    let expected=(n as u64).checked_mul(total as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    let engine=Corrector::with_settings(geometry.clone(),job.pal_extreme,job.pal_settings)?;
    let parent=output.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut y_stage=tempfile::NamedTempFile::new_in(parent)?;
    let c_stage=tempfile::NamedTempFile::new_in(parent)?;
    let mut j_stage=tempfile::NamedTempFile::new_in(parent)?;
    progress(Progress::Started{geometry:geometry.clone(),fields:total,pal_extreme:job.pal_extreme,pal_custom:job.pal_settings.is_some()});
    let started=Instant::now();
    let mut timing=IoTiming::default();
    let write_seconds;
    let mut queue_wait_seconds=0.0;
    let mut drain_seconds=0.0;
    {
        // At most 24 queued raw output fields plus the writer's buffer.
        // On consumer failure dropping the sender closes the channel;
        // on writer failure dropping the receiver unblocks the producer.
        write_seconds=std::thread::scope(|scope|->Result<f64>{
            let (tx,rx)=mpsc::sync_channel::<Vec<u16>>(24);
            let file=y_stage.as_file_mut();
            let handle=scope.spawn(move||write_luma_queue(file,rx,stop));
            let result=process(&engine,job,&chroma,&fields,stop,&mut timing,|i,corrected|{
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
    }
    progress(Progress::LumaProfile{seconds:started.elapsed().as_secs_f64(),write_seconds,queue_wait_seconds,drain_seconds,timing});
    cancelled(stop)?;
    let copy_started=Instant::now();
    progress(Progress::Chroma{done:0,total:expected});
    let (c_stage,method)=if job.chroma_adjust.active(){
        let mut stage=c_stage;
        {
            let mut reader=BufReader::with_capacity(8*1024*1024,File::open(&chroma)?);
            let mut writer=BufWriter::with_capacity(8*1024*1024,stage.as_file_mut());
            let mut bytes=vec![0u8;n*2];
            for (i,m) in fields.iter().enumerate(){
                cancelled(stop)?;
                reader.read_exact(&mut bytes).context("Read chroma field")?;
                let src:Vec<u16>=bytes.chunks_exact(2).map(|v|u16::from_le_bytes([v[0],v[1]])).collect();
                let dst=crate::chroma_adjust::correct(&src,m,&geometry,job.chroma_adjust);
                for (b,v) in bytes.chunks_exact_mut(2).zip(dst){b.copy_from_slice(&v.to_le_bytes());}
                writer.write_all(&bytes).context("Write corrected chroma field")?;
                progress(Progress::Chroma{done:(i+1) as u64*n as u64*2,total:expected});
            }
            writer.flush()?;
        }
        stage.as_file().sync_all()?;
        (stage,"Phase-preserving chroma correction".to_string())
    }else{
        crate::chroma_copy::copy_chroma(&chroma,c_stage,expected,stop,|done|{
            progress(Progress::Chroma{done,total:expected});
        })?
    };
    progress(Progress::ChromaProfile{bytes:expected,seconds:copy_started.elapsed().as_secs_f64(),method});
    std::io::copy(&mut File::open(&meta)?,j_stage.as_file_mut())?;
    for p in [&y_stage,&j_stage]{p.as_file().sync_all()?;}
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


#[cfg(test)]
mod streaming_tests{
    use super::*;
    fn exercise(system:System,pal_extreme:bool,pal_settings:Option<PalSettings>,noise:NoiseSettings,chroma_adjust:ChromaSettings,deringing:DeringingSettings){
        let dir=tempfile::tempdir().unwrap();
        let input=dir.path().join("input.tbc");
        let chroma=companion(&input);
        let meta=append(&input,".json");
        let g=match system{
            System::PAL=>Geometry{system,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
            System::NTSC=>Geometry{system,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894},
        };
        let count=7usize;
        let mut y_bytes=Vec::new();
        let mut c_bytes=Vec::new();
        let mut metadata=Vec::new();
        for i in 0..count{
            for x in 0..g.samples(){
                let y=(28000+(x*71+i*123)%5000) as u16;
                let amp=if chroma_adjust.active()&&(x%g.width)<500{4000i32}else{11000};
                let c=(32767+[amp,0,-amp,0][(x%g.width+i)%4]) as u16;
                y_bytes.extend_from_slice(&y.to_le_bytes());
                c_bytes.extend_from_slice(&c.to_le_bytes());
            }
            metadata.push(serde_json::json!({"isFirstField":i%2==0,"isDuplicateField":i==3,
                "dropOuts":{"fieldLine":if i==4{vec![120]}else{Vec::<usize>::new()}}}));
        }
        let json=serde_json::to_vec(&serde_json::json!({"videoParameters":{
            "system":format!("{:?}",system),"fieldWidth":g.width,"fieldHeight":g.height,
            "sampleRate":g.sample_rate,"activeVideoStart":g.x0,"activeVideoEnd":g.x1,
            "numberOfSequentialFields":count},"fields":metadata})).unwrap();
        fs::write(&input,&y_bytes).unwrap();
        fs::write(&chroma,&c_bytes).unwrap();
        fs::write(&meta,&json).unwrap();
        let stop=AtomicBool::new(false);
        let mut reference=None;
        for workers in [1,3]{
            let out=dir.path().join(format!("out-{workers}.tbc"));
            let mut job=production_job_with_settings(input.clone(),Some(out.clone()),pal_extreme,pal_settings).unwrap();
            job.noise=noise;
            job.chroma_adjust=chroma_adjust;
            job.deringing=deringing;
            let pool=rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let mut seen=0usize;
            let result=pool.install(||run(&job,&stop,|p|{
                if let Progress::Fields{done,..}=p{seen+=1;assert_eq!(done,seen);}
            })).unwrap();
            assert_eq!(seen,count);
            assert_eq!(result,out);
            let actual_c=fs::read(companion(&out)).unwrap();
            if chroma_adjust.active(){
                let (_,meta)=load(&append(&input,".json")).unwrap();
                let mut expected_c=Vec::new();
                for (i,bytes) in c_bytes.chunks_exact(g.samples()*2).enumerate(){
                    let src:Vec<u16>=bytes.chunks_exact(2).map(|v|u16::from_le_bytes([v[0],v[1]])).collect();
                    let dst=crate::chroma_adjust::correct(&src,&meta[i],&g,chroma_adjust);
                    expected_c.extend(dst.iter().flat_map(|v|v.to_le_bytes()));
                }
                assert_eq!(actual_c,expected_c);
                assert_ne!(actual_c,c_bytes);
            }else{assert_eq!(actual_c,c_bytes);}
            assert_eq!(fs::read(append(&out,".json")).unwrap(),json);
            let actual=fs::read(&out).unwrap();
            assert_eq!(actual.len(),y_bytes.len());
            let preview=PreviewSource::open(input.clone()).unwrap();
            // Field 2 has valid same-parity temporal neighbors; field 3 is a duplicate.
            let p=preview.render_with_deringing(2,pal_extreme,pal_settings,noise,chroma_adjust,deringing).unwrap();
            let (top,bottom)=g.bounds();
            let mut expected=Vec::new();
            for r in top..bottom{for x in g.x0..g.x1{let i=(2*g.samples()+r*g.width+x)*2;expected.push(u16::from_le_bytes([actual[i],actual[i+1]]));}}
            assert_eq!(p.corrected,expected);
            if let Some(expected)=&reference{assert_eq!(&actual,expected);}
            else{reference=Some(actual);}
            assert!(run(&job,&stop,|_|{}).is_err(),"must not overwrite existing output");
        }
        assert_eq!(fs::read(&input).unwrap(),y_bytes);
        let cancelled_output=dir.path().join("cancelled.tbc");
        let job=production_job(input.clone(),Some(cancelled_output.clone())).unwrap();
        stop.store(true,Ordering::Relaxed);
        assert!(run(&job,&stop,|_|{}).is_err());
        assert!(!cancelled_output.exists());
        assert!(!companion(&cancelled_output).exists());
        assert!(!append(&cancelled_output,".json").exists());
    }
    #[test]
    fn pal_streaming_order_and_companions(){exercise(System::PAL,false,None,NoiseSettings::default(),ChromaSettings::default(),DeringingSettings::default());}
    #[test]
    fn pal_extreme_streaming_order_and_companions(){exercise(System::PAL,true,None,NoiseSettings::default(),ChromaSettings::default(),DeringingSettings::default());}
    #[test]
    fn custom_pal_preview_matches_full_job(){let mut p=PalSettings::default();p.bands[0].enabled=true;p.bands[0].strength=0.6;exercise(System::PAL,false,Some(p),NoiseSettings::default(),ChromaSettings::default(),DeringingSettings::default());}
    #[test]
    fn pal_dnr_preview_matches_streaming(){exercise(System::PAL,false,None,NoiseSettings{enabled:true,..Default::default()},ChromaSettings::default(),DeringingSettings::default());}
    #[test]
    fn ntsc_dnr_preview_matches_streaming(){exercise(System::NTSC,false,None,NoiseSettings{enabled:true,..Default::default()},ChromaSettings::default(),DeringingSettings::default());}
    #[test]
    fn chroma_adjustment_writes_corrected_companion(){exercise(System::PAL,false,None,NoiseSettings::default(),ChromaSettings{enabled:true,horizontal_shift:-9.25,edge_strength:0.4,..Default::default()},DeringingSettings::default());}
    #[test]
    fn deringing_preview_matches_streaming(){exercise(System::PAL,false,None,NoiseSettings{enabled:true,..Default::default()},ChromaSettings::default(),DeringingSettings{enabled:true,..Default::default()});}
    #[test]
    fn ntsc_streaming_order_and_companions(){exercise(System::NTSC,false,None,NoiseSettings::default(),ChromaSettings::default(),DeringingSettings::default());}
}
