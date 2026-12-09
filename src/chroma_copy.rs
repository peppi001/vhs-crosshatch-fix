//! Native companion-file copying with a bounded buffered fallback.
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::NamedTempFile;

const BUFFER_SIZE: usize = 8 * 1024 * 1024;

fn cancelled(stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
    Ok(())
}

fn buffered(src: &mut File, dst: &mut File, mut done: u64, expected: u64,
    stop: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    src.seek(SeekFrom::Start(done))?;
    dst.seek(SeekFrom::Start(done))?;
    let mut buffer = vec![0u8; BUFFER_SIZE];
    while done < expected {
        cancelled(stop)?;
        let count = (expected - done).min(buffer.len() as u64) as usize;
        src.read_exact(&mut buffer[..count]).context("Read chroma data")?;
        cancelled(stop)?;
        dst.write_all(&buffer[..count]).context("Write chroma data")?;
        done += count as u64;
        progress(done);
    }
    cancelled(stop)
}

#[cfg(target_os = "linux")]
fn copy_platform(source: &Path, mut stage: NamedTempFile, expected: u64,
    stop: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<(NamedTempFile, String)> {
    use std::os::fd::AsRawFd;
    let mut src = File::open(source)?;
    let dst = stage.as_file_mut();
    let mut done = 0u64;
    let mut fallback = None;
    while done < expected {
        cancelled(stop)?;
        let count = (expected - done).min(64 * 1024 * 1024) as usize;
        // The descriptors are live, distinct files. Null offsets advance their
        // respective file positions. A short successful copy is handled below.
        let n = unsafe {
            libc::copy_file_range(src.as_raw_fd(), std::ptr::null_mut(),
                dst.as_raw_fd(), std::ptr::null_mut(), count, 0)
        };
        if n > 0 {
            done += n as u64;
            progress(done);
        } else if n == 0 {
            fallback = Some("short native copy".to_owned());
            break;
        } else {
            let error = std::io::Error::last_os_error();
            match error.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ENOSYS | libc::EXDEV | libc::EOPNOTSUPP | libc::EINVAL | libc::EPERM) => {
                    fallback = Some(error.to_string());
                    break;
                }
                _ => return Err(error).context("copy_file_range failed"),
            }
        }
    }
    let method = if let Some(reason) = fallback {
        // Preserve the copied prefix and resume at the exact byte offset.
        buffered(&mut src, dst, done, expected, stop, progress)?;
        format!("copy_file_range + buffered fallback ({reason})")
    } else {
        "copy_file_range (kernel copy; offload not verified)".to_owned()
    };
    Ok((stage, method))
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::{
        ffi::c_void,
        os::windows::ffi::OsStrExt,
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::AtomicU64,
        time::Duration,
    };
    type Handle = *mut c_void;
    type Callback = unsafe extern "system" fn(i64, i64, i64, i64, u32, u32,
        Handle, Handle, *mut c_void) -> u32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CopyFileExW(source: *const u16, destination: *const u16,
            callback: Option<Callback>, data: *mut c_void, cancel: *mut i32, flags: u32) -> i32;
    }

    struct State<'a> {
        stop: &'a AtomicBool,
        transferred: AtomicU64,
        abort: AtomicBool,
    }

    unsafe extern "system" fn callback(_: i64, transferred: i64, _: i64, _: i64,
        _: u32, _: u32, _: Handle, _: Handle, data: *mut c_void) -> u32 {
        // CopyFileExW owns no reference after it returns. Only atomic state is
        // touched by the callback; Rust progress reporting stays on its caller.
        let state = unsafe { &*data.cast::<State<'_>>() };
        state.transferred.fetch_max(transferred.max(0) as u64, Ordering::Relaxed);
        if state.stop.load(Ordering::Relaxed) || state.abort.load(Ordering::Relaxed) { 1 } else { 0 } // PROGRESS_CANCEL / CONTINUE
    }

    fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain(Some(0)).collect()
    }

    fn writable(path: &Path) -> std::io::Result<()> {
        // CopyFileExW copies attributes, including the source read-only bit.
        // Clear it on the private destination only so it remains removable.
        match fs::metadata(path) {
            Ok(m) => {
                let mut p = m.permissions();
                if p.readonly() { p.set_readonly(false); fs::set_permissions(path, p)?; }
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub(super) fn copy(source: &Path, stage: NamedTempFile, expected: u64,
        stop: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<(NamedTempFile, String)> {
        cancelled(stop)?;
        // Canonical Windows paths support Unicode, UNC paths and long paths.
        let src = wide(&fs::canonicalize(source)?);
        let dst = wide(&fs::canonicalize(stage.path())?);
        // The Windows copy API needs its own destination handle. Release our
        // handle but keep the temporary-path guard until publication or cleanup.
        let path = stage.into_temp_path();
        let state = State { stop, transferred: AtomicU64::new(0), abort: AtomicBool::new(false) };
        let mut last = 0u64;
        let mut progress_panic = None;
        let result = std::thread::scope(|scope| {
            let state = &state;
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let worker = scope.spawn(move || {
                // No NO_OFFLOAD flag: let Windows choose the supported
                // native copy mechanism, including SMB server-side copy.
                let ok = unsafe { CopyFileExW(src.as_ptr(), dst.as_ptr(), Some(callback),
                    (state as *const State<'_>).cast_mut().cast(), std::ptr::null_mut(), 0) };
                let result = if ok != 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) };
                let _ = tx.send(result);
            });
            let result = loop {
                let n = state.transferred.load(Ordering::Relaxed).min(expected);
                if n > last && progress_panic.is_none() {
                    last = n;
                    if let Err(panic) = catch_unwind(AssertUnwindSafe(|| progress(n))) {
                        progress_panic = Some(panic);
                        state.abort.store(true, Ordering::Relaxed);
                        // Request cancellation if reporting unexpectedly panics.
                        // The callback also observes the ordinary cancellation flag.
                        break Err(std::io::Error::other("Progress callback panicked"));
                    }
                }
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(r) => break r,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) =>
                        break Err(std::io::Error::other("Native copy worker stopped")),
                }
            };
            worker.join().map_err(|_| std::io::Error::other("Native copy worker panicked"))?;
            result
        });
        writable(path.as_ref())?;
        if let Some(panic) = progress_panic { std::panic::resume_unwind(panic); }
        cancelled(stop)?;
        let (file, method) = match result {
            Ok(()) => (
                fs::OpenOptions::new().read(true).write(true).open(&path)?,
                "CopyFileExW (native copy; SMB offload not verified)".to_owned()
            ),
            Err(error) => {
                // The native API may leave a partial destination or remove it.
                // Restart only our staged file, never a published output.
                let mut file = fs::OpenOptions::new().read(true).write(true)
                    .create(true).truncate(true).open(&path)?;
                let mut src = File::open(source)?;
                progress(0);
                buffered(&mut src, &mut file, 0, expected, stop, progress)?;
                (file, format!("Buffered fallback (CopyFileExW: {error})"))
            }
        };
        Ok((NamedTempFile::from_parts(file, path), method))
    }
}
#[cfg(windows)]
use windows::copy as copy_platform;

#[cfg(not(any(windows, target_os = "linux")))]
fn copy_platform(source: &Path, mut stage: NamedTempFile, expected: u64,
    stop: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<(NamedTempFile, String)> {
    buffered(&mut File::open(source)?, stage.as_file_mut(), 0, expected, stop, progress)?;
    Ok((stage, "Buffered copy".to_owned()))
}

pub(crate) fn copy_chroma(source: &Path, stage: NamedTempFile, expected: u64,
    stop: &AtomicBool, mut progress: impl FnMut(u64)) -> Result<(NamedTempFile, String)> {
    cancelled(stop)?;
    ensure!(fs::metadata(source)?.len() == expected, "Chroma changed before copying");
    let (stage, method) = copy_platform(source, stage, expected, stop, &mut progress)?;
    cancelled(stop)?;
    ensure!(stage.as_file().metadata()?.len() == expected && fs::metadata(source)?.len() == expected,
        "Chroma size mismatch after copying");
    stage.as_file().sync_all().context("Flush chroma output")?;
    cancelled(stop)?;
    progress(expected);
    cancelled(stop)?;
    Ok((stage, method))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_copy_preserves_bytes_and_independent_output() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("chroma-ű.tbc");
        let bytes: Vec<u8> = (0..BUFFER_SIZE + 193).map(|i| (i * 71 % 251) as u8).collect();
        fs::write(&input, &bytes).unwrap();
        let stop = AtomicBool::new(false);
        let mut last = 0;
        let (mut output, method) = copy_chroma(&input, NamedTempFile::new_in(dir.path()).unwrap(),
            bytes.len() as u64, &stop, |done| { assert!(done <= bytes.len() as u64); last = done; }).unwrap();
        assert_eq!(last, bytes.len() as u64);
        assert!(!method.is_empty());
        assert_eq!(fs::read(output.path()).unwrap(), bytes);
        output.as_file_mut().seek(SeekFrom::Start(0)).unwrap();
        output.as_file_mut().write_all(&[255]).unwrap();
        assert_eq!(fs::read(&input).unwrap(), bytes);
    }

    #[test]
    fn buffered_fallback_resumes_at_exact_offset() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input");
        let data = b"0123456789";
        fs::write(&input, data).unwrap();
        let mut stage = NamedTempFile::new_in(dir.path()).unwrap();
        stage.write_all(&data[..3]).unwrap();
        buffered(&mut File::open(&input).unwrap(), stage.as_file_mut(), 3,
            data.len() as u64, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert_eq!(fs::read(stage.path()).unwrap().as_slice(), data);
    }

    #[test]
    fn cancelled_copy_removes_staging_file() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input");
        fs::write(&input, vec![1u8; BUFFER_SIZE + 1]).unwrap();
        let stage = NamedTempFile::new_in(dir.path()).unwrap();
        let path = stage.path().to_owned();
        let stop = AtomicBool::new(false);
        let result = copy_chroma(&input, stage, (BUFFER_SIZE + 1) as u64, &stop, |_| {
            stop.store(true, Ordering::Relaxed);
        });
        assert!(result.is_err());
        assert!(!path.exists());
        assert_eq!(fs::metadata(input).unwrap().len(), (BUFFER_SIZE + 1) as u64);
    }
}
