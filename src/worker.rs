//! Private pipe protocol for running the normal processing engine outside the desktop process.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{io::{self, BufWriter, Read, Write}, sync::{Arc, atomic::{AtomicBool, Ordering}}};
use vhs_crosshatch_fix::tbc::{self, Job, Progress};
use crate::report::{GuiThrottle, Reporter};

const WORKER_ENV: &str = "VHS_CROSSHATCH_GUI_WORKER";

pub fn requested() -> bool {
    std::env::var_os(WORKER_ENV).as_deref() == Some(std::ffi::OsStr::new("1"))
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Update {
    Started { system: String, fields: usize },
    Fields { done: usize, total: usize, fields_per_second: f64 },
    LumaProfile { fields: usize, seconds: f64 },
    Chroma { done: u64, total: u64 },
    Completed,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Event {
    pub line: Option<String>,
    pub update: Option<Update>,
}

fn event(p: Progress, line: Option<String>) -> Event {
    let update = match p {
        Progress::Started { geometry, fields, pal_extreme, pal_custom } => Update::Started { system: match geometry.system {
            vhs_crosshatch_fix::System::PAL if pal_extreme => "PAL Extreme".into(),
            vhs_crosshatch_fix::System::PAL if pal_custom => "PAL Custom".into(),
            vhs_crosshatch_fix::System::PAL => "PAL Detail".into(),
            vhs_crosshatch_fix::System::NTSC => "NTSC".into(),
        }, fields },
        Progress::Fields { done, total, fields_per_second } => Update::Fields { done, total, fields_per_second },
        Progress::LumaProfile { seconds, timing, .. } => Update::LumaProfile { fields: timing.fields, seconds },
        Progress::Chroma { done, total } => Update::Chroma { done, total },
        Progress::ChromaProfile { .. } => return Event { line, update: None },
        Progress::Completed { .. } => Update::Completed,
    };
    Event { line, update: Some(update) }
}

fn send(out: &mut impl Write, e: &Event) -> Result<()> {
    serde_json::to_writer(&mut *out, e)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

/// Executed by the same binary as CLI jobs, with no GUI initialization.
/// Closing the parent's control pipe requests cooperative cancellation.
pub fn run(job: &Job) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let cancel = stop.clone();
    std::thread::spawn(move || {
        let _ = io::stdin().read(&mut [0u8; 1]);
        cancel.store(true, Ordering::Relaxed);
    });
    let mut out = BufWriter::new(io::stdout().lock());
    send(&mut out, &Event {
        line: Some(format!("CPU worker threads: {}\nProcessing host: isolated CLI process (PID {})",
            rayon::current_num_threads(), std::process::id())),
        update: None,
    })?;
    if let Some(p)=job.pal_settings{send(&mut out,&Event{line:Some(format!("Custom PAL settings: {}",serde_json::to_string(&p)?)),update:None})?;}
    if job.noise.active(){send(&mut out,&Event{line:Some(format!("Luma DNR: {}",serde_json::to_string(&job.noise)?)),update:None})?;}
    if job.chroma_adjust.active(){send(&mut out,&Event{line:Some(format!("Chroma adjustment: {}",serde_json::to_string(&job.chroma_adjust)?)),update:None})?;}
    if job.deringing.active(){send(&mut out,&Event{line:Some(format!("Luma deringing: {}",serde_json::to_string(&job.deringing)?)),update:None})?;}
    let mut reporter = Reporter::new();
    let mut throttle = GuiThrottle::new();
    let mut pipe_error = None;
    let result = tbc::run(job, &stop, |p| {
        if pipe_error.is_some() { return; }
        let forward = throttle.should_forward(&p);
        let line = reporter.observe(&p);
        if forward || line.is_some() {
            if let Err(e) = send(&mut out, &event(p, line)) {
                pipe_error = Some(e);
                stop.store(true, Ordering::Relaxed);
            }
        }
    });
    if let Some(e) = pipe_error { return Err(e).context("GUI progress pipe failed"); }
    result?;
    Ok(())
}

#[cfg(feature = "gui")]
pub fn supervise(job: &Job, stop: &AtomicBool, mut receive: impl FnMut(Event) + Send) -> Result<std::path::PathBuf> {
    use std::{io::{BufRead, BufReader}, process::{Command, Stdio}, time::Duration};

    ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
    let output = job.output.clone().unwrap_or_else(|| tbc::default_output(&job.input));
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg(&job.input).arg("--output").arg(&output)
        .env(WORKER_ENV, "1")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if job.pal_extreme {cmd.arg("--pal-extreme");}
    if let Some(p)=job.pal_settings{cmd.arg("--profile-json").arg(serde_json::to_string(&p)?);}
    if job.noise.active(){cmd.arg("--noise-json").arg(serde_json::to_string(&job.noise)?);}
    if job.chroma_adjust.active(){cmd.arg("--chroma-json").arg(serde_json::to_string(&job.chroma_adjust)?);}
    if job.deringing.active(){cmd.arg("--deringing-json").arg(serde_json::to_string(&job.deringing)?);}
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS: no console and no
        // inherited idle/below-normal process priority.
        cmd.creation_flags(0x0800_0000 | 0x0000_0020);
    }
    let mut child = cmd.spawn().context("Start processing worker")?;
    let mut control = child.stdin.take();
    let stdout = child.stdout.take().expect("piped worker stdout");
    let mut stderr = child.stderr.take().expect("piped worker stderr");
    let (status, completed, errors) = std::thread::scope(|scope| {
        let reader = scope.spawn(move || -> Result<bool> {
            let mut completed = false;
            for line in BufReader::new(stdout).lines() {
                let e: Event = serde_json::from_str(&line?).context("Invalid worker progress message")?;
                if matches!(e.update.as_ref(), Some(Update::Completed)) { completed = true; }
                receive(e);
            }
            Ok(completed)
        });
        let error_reader = scope.spawn(move || -> io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes)?;
            Ok(bytes)
        });
        let status = loop {
            if stop.load(Ordering::Relaxed) {
                // EOF on stdin requests cancellation without killing the
                // process or bypassing temporary-file cleanup.
                drop(control.take());
            }
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                Err(e) => {
                    drop(control.take());
                    let _ = child.wait();
                    break Err(e);
                }
            }
        };
        drop(control.take());
        let completed = reader.join().map_err(|_| anyhow::anyhow!("Worker progress reader panicked")).and_then(|r| r);
        let errors = error_reader.join().map_err(|_| anyhow::anyhow!("Worker error reader panicked")).and_then(|r| Ok(r?));
        (status, completed, errors)
    });
    let status = status.context("Wait for processing worker")?;
    let errors = errors?;
    let message = String::from_utf8_lossy(&errors);
    if !status.success() {
        if status.code() == Some(130) { anyhow::bail!("Cancelled"); }
        anyhow::bail!("Processing worker exited ({status}): {}", message.trim());
    }
    ensure!(completed?, "Processing worker exited without completing the job");
    Ok(output)
}
