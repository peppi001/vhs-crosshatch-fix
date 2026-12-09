//! TBC input/output adapter. The filter library does not depend on file paths.
use crate::{Corrector,FieldMeta,Geometry,Options,Prepared,System};
use anyhow::{Context,Result,ensure};
use serde::Deserialize;
use rayon::prelude::*;
use std::{collections::BTreeMap,fs::{self,File},io::{BufReader,BufWriter,Read,Write,Seek,SeekFrom},path::{Path,PathBuf},sync::atomic::{AtomicBool,Ordering},time::Instant};

#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Video {system:System,field_width:usize,field_height:usize,sample_rate:f64,active_video_start:usize,active_video_end:usize,number_of_sequential_fields:usize}
#[derive(Deserialize)]
#[serde(rename_all="camelCase")]
struct Metadata {video_parameters:Video,fields:Vec<FieldMeta>}
#[derive(Clone,Debug)]
pub struct Job {pub input:PathBuf,pub chroma:Option<PathBuf>,pub metadata:Option<PathBuf>,pub output:Option<PathBuf>,pub options:Options,pub parallel_fields:usize}
#[derive(Clone,Debug)]
pub enum Progress {Started{geometry:Geometry,fields:usize},Fields{done:usize,total:usize,fields_per_second:f64},Chroma{done:u64,total:u64},Completed{output:PathBuf}}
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
    if system!=System::NTSC{return 1}
    let workers=rayon::current_num_threads().max(1);
    if requested==0{workers.min(8)}else{requested.min(workers).min(16).max(1)}
}
fn process_range(engine:&Corrector,job:&Job,chroma:&Path,fields:&[FieldMeta],start:usize,end:usize,batch_boundary:usize,stop:&AtomicBool,mut consume:impl FnMut(usize,Vec<u16>)->Result<()>)->Result<()>{
    let geometry=engine.geometry();
    let n=geometry.samples();let total=fields.len();
    let mut y=BufReader::new(File::open(&job.input)?);let mut c=BufReader::new(File::open(chroma)?);
    let parallel=effective_parallel_fields(geometry.system,job.parallel_fields);
    if parallel>1 {
        // NTSC fields have no temporal dependency. Read a bounded batch,
        // compute independently on the existing pool, and consume in order.
        // Do not cross the warm-up boundary in a benchmark.
        let mut i=start;
        while i<end {
            cancelled(stop)?;
            let limit=if i<batch_boundary{end.min(batch_boundary)}else{end};
            let next=i.saturating_add(parallel).min(limit);
            let mut batch=Vec::with_capacity(next-i);
            for k in i..next {
                cancelled(stop)?;
                batch.push((k,read_field(&mut y,k,n)?,read_field(&mut c,k,n)?));
            }
            let results:Vec<Result<Vec<u16>>>=batch.into_par_iter().map(|(k,a,b)|{
                cancelled(stop)?;
                crate::dsp::field_worker(||{
                    let p=engine.prepare(&a,&b,&fields[k])?;
                    Ok(engine.finish(&p,&[]))
                })
            }).collect();
            for (k,result) in (i..next).zip(results){
                cancelled(stop)?;
                consume(k,result?)?;
            }
            i=next;
        }
        return Ok(());
    }
    let mut cache:BTreeMap<usize,Prepared>=BTreeMap::new();
        for i in start..end {
            cancelled(stop)?;
            cache.retain(|&k,_|k>=i.saturating_sub(4));
            let indices:Vec<_>=if geometry.system==System::PAL&&job.options.pal_temporal {
                [-4isize,-2,2,4].into_iter().filter_map(|d|i.checked_add_signed(d)).filter(|&k|k<total&&fields[k].is_first_field==fields[i].is_first_field&&!fields[k].is_duplicate_field&&!fields[i].is_duplicate_field).collect()
            } else {Vec::new()};
            for k in std::iter::once(i).chain(indices.iter().copied()){
                cancelled(stop)?;
                if let std::collections::btree_map::Entry::Vacant(slot)=cache.entry(k){
                    let a=read_field(&mut y,k,n)?;let b=read_field(&mut c,k,n)?;
                    slot.insert(engine.prepare(&a,&b,&fields[k])?);
                }
            }
            let neighbors:Vec<_>=indices.iter().map(|&k|(&cache[&k],i.abs_diff(k))).collect();
            let corrected=engine.finish(&cache[&i],&neighbors);
            consume(i,corrected)?;
        }

    Ok(())
}
#[derive(Debug)]
pub struct Benchmark {pub system:System,pub fields:usize,pub warmup:usize,pub seconds:f64,pub field_rate:f64,pub parallel_fields:usize}
/// Benchmark the actual streaming engine, including input reads and PAL
/// look-ahead, but without producing any TBC output or copying chroma.
pub fn benchmark(job:&Job,stop:&AtomicBool,count:usize,warmup:usize)->Result<Benchmark>{
    cancelled(stop)?;
    let chroma=job.chroma.clone().unwrap_or_else(||companion(&job.input));
    let meta=job.metadata.clone().unwrap_or_else(||append(&job.input,".json"));
    let (geometry,fields)=load(&meta)?;
    let total=fields.len();
    let expected=(geometry.samples() as u64).checked_mul(total as u64).and_then(|v|v.checked_mul(2)).context("TBC size overflow")?;
    for p in [&job.input,&chroma]{ensure!(fs::metadata(p)?.len()==expected,"File size does not match JSON: {}",p.display());}
    ensure!(warmup<total&&count>0,"Not enough fields after warm-up; reduce --warmup");
    let count=count.min(total-warmup);
    let engine=Corrector::new(geometry.clone(),job.options)?;
    let mut started=Instant::now();
    process_range(&engine,job,&chroma,&fields,0,warmup+count,warmup,stop,|i,corrected|{
        std::hint::black_box(corrected);
        if i+1==warmup{started=Instant::now();}
        Ok(())
    })?;
    Ok(Benchmark{system:geometry.system,fields:count,warmup,seconds:started.elapsed().as_secs_f64().max(1e-9),field_rate:geometry.field_rate(),parallel_fields:effective_parallel_fields(geometry.system,job.parallel_fields)})
}

pub fn run(job:&Job,stop:&AtomicBool,mut progress:impl FnMut(Progress))->Result<PathBuf>{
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
    {
        let mut writer=BufWriter::with_capacity(2*n,y_stage.as_file_mut());
        process_range(&engine,job,&chroma,&fields,0,total,0,stop,|i,corrected|{
            let mut bytes=Vec::with_capacity(2*n);for v in corrected{bytes.extend_from_slice(&v.to_le_bytes());}
            writer.write_all(&bytes)?;
            progress(Progress::Fields{done:i+1,total,fields_per_second:(i+1) as f64/started.elapsed().as_secs_f64().max(0.001)});
            Ok(())
        })?;
        writer.flush()?;
    }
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
