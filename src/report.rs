//! Shared CLI and GUI diagnostics. Timing is supplied by the processing engine.
use std::{fmt::Write as _, time::{Duration, Instant}};
use vhs_crosshatch_fix::{tbc::{IoTiming, Progress}, System};

pub fn luma_summary(fields: usize, seconds: f64) -> String {
    format!("Luma average: {:.2} fields/s | {} fields | {:.3} s",
        fields as f64 / seconds.max(0.001), fields, seconds)
}

fn profile(system: Option<System>, pal_extreme:bool, seconds: f64, write_seconds: f64,
    queue_wait_seconds: f64, drain_seconds: f64, timing: &IoTiming) -> String {
    let mut log = format!(
        "Luma processing: {:.3} s | Encode + buffered write/flush: {:.3} s | Read + unpack (batched): {:.3} s | Input wait: {:.3} s\n",
        seconds, write_seconds, timing.read_seconds, timing.wait_seconds);
    let _ = writeln!(log,
        "Output queue send wait: {:.3} s | Final drain: {:.3} s | Writer time overlaps processing",
        queue_wait_seconds, drain_seconds);
    let _ = writeln!(log, "{}", luma_summary(timing.fields, seconds));
    if timing.fields > 0 {
        let (label, names, values): (&str, &[&str], &[f64]) = match system {
            Some(System::PAL) if !pal_extreme => ("PAL Detail", &["Chroma analysis", "Targeted notch", "Final correction"], &timing.stage_seconds),
            Some(System::PAL) => ("PAL Extreme", &["Notch", "Shared analysis", "Unified spatial",
                "Temporal preparation", "Temporal finish"], &timing.pal_stage_seconds),
            Some(System::NTSC) => ("NTSC", &["Chroma analysis", "Interference analysis",
                "Final correction"], &timing.stage_seconds),
            None => ("", &[], &[]),
        };
        if !names.is_empty() {
            let _ = writeln!(log, "{label} full-run stage times (summed elapsed, not wall time):");
            for (name, value) in names.iter().zip(values) {
                let _ = writeln!(log, "  {name}: {:.3} s | {:.2} ms/field",
                    value, 1000.0 * value / timing.fields as f64);
            }
        }
    }
    log.trim_end().to_owned()
}

pub struct Reporter {
    system: Option<System>,
    pal_extreme:bool,
    last: Instant,
    last_done: usize,
}

impl Reporter {
    pub fn new() -> Self {
        Self { system: None, pal_extreme:false, last: Instant::now(), last_done: 0 }
    }

    /// Keep diagnostic output at the same five-second cadence in both front ends.
    pub fn observe(&mut self, p: &Progress) -> Option<String> {
        self.observe_at(p, Instant::now())
    }

    fn observe_at(&mut self, p: &Progress, now: Instant) -> Option<String> {
        let elapsed = now.saturating_duration_since(self.last);
        let due = elapsed >= Duration::from_secs(5);
        match p {
            Progress::Started { geometry, fields, pal_extreme, pal_custom } => {
                self.pal_extreme=*pal_extreme;
                self.system = Some(geometry.system);
                self.last = now;
                self.last_done = 0;
                let label=match geometry.system {System::PAL if *pal_extreme=>"PAL Extreme",System::PAL if *pal_custom=>"PAL Custom",System::PAL=>"PAL Detail",System::NTSC=>"NTSC"};
                Some(format!("Profile: {} | {}x{} | {} fields | Backend: CPU (Rust)",
                    label, geometry.width, geometry.height, fields))
            }
            Progress::Fields { done, total, fields_per_second } if *done == 1 || done == total || due => {
                let rate = done.saturating_sub(self.last_done) as f64 / elapsed.as_secs_f64().max(0.001);
                self.last = now;
                self.last_done = *done;
                Some(format!("Fields {done}/{total} ({:.2}%) | Now {:.2} fields/s | Avg {:.2} fields/s | ETA {:.0} s",
                    100.0 * *done as f64 / (*total).max(1) as f64, rate, fields_per_second,
                    total.saturating_sub(*done) as f64 / fields_per_second.max(0.001)))
            }
            Progress::LumaProfile { seconds, write_seconds, queue_wait_seconds, drain_seconds, timing } =>
                Some(profile(self.system, self.pal_extreme, *seconds, *write_seconds, *queue_wait_seconds, *drain_seconds, timing)),
            Progress::Chroma { done, total } if *done == 0 || done == total || due => {
                self.last = now;
                Some(format!("Copy chroma: {done}/{total} ({:.2}%)",
                    100.0 * *done as f64 / (*total).max(1) as f64))
            }
            Progress::ChromaProfile { bytes, seconds, method } => Some(format!(
                "{}: {method} | {bytes} bytes | {seconds:.3} s (including flush) | {:.2} MiB/s",
                if method=="Phase-preserving chroma correction"{"Chroma correction"}else{"Chroma copy"},
                *bytes as f64 / (1024.0 * 1024.0) / seconds.max(0.001))),
            Progress::Completed { output } => Some(format!("Completed: {}", output.display())),
            _ => None,
        }
    }
}

/// Limit GUI traffic without changing the engine's per-field progress contract.
/// Always forward the start, end and summary of each phase.
pub struct GuiThrottle {
    last: Instant,
}

impl GuiThrottle {
    pub fn new() -> Self { Self { last: Instant::now() } }

    pub fn should_forward(&mut self, p: &Progress) -> bool {
        self.should_forward_at(p, Instant::now())
    }

    fn should_forward_at(&mut self, p: &Progress, now: Instant) -> bool {
        let mandatory = match p {
            Progress::Fields { done, total, .. } => *done == 1 || done == total,
            Progress::Chroma { done, total } => *done == 0 || done == total,
            _ => true,
        };
        if mandatory || now.saturating_duration_since(self.last) >= Duration::from_millis(500) {
            self.last = now;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fields(done: usize) -> Progress {
        Progress::Fields { done, total: 100, fields_per_second: 50.0 }
    }

    #[test]
    fn gui_throttles_intermediate_updates_but_keeps_boundaries() {
        let mut t = GuiThrottle::new();
        let now = t.last;
        assert!(t.should_forward_at(&fields(1), now));
        assert!(!t.should_forward_at(&fields(2), now + Duration::from_millis(499)));
        assert!(t.should_forward_at(&fields(26), now + Duration::from_millis(500)));
        assert!(!t.should_forward_at(&fields(27), now + Duration::from_millis(501)));
        assert!(t.should_forward_at(&fields(100), now + Duration::from_millis(502)));
        assert!(t.should_forward_at(&Progress::Chroma { done: 0, total: 100 }, now + Duration::from_millis(503)));
        assert!(t.should_forward_at(&Progress::Chroma { done: 100, total: 100 }, now + Duration::from_millis(504)));
    }

    #[test]
    fn report_keeps_first_and_last_progress_and_five_second_interval() {
        let mut r = Reporter::new();
        let now = r.last;
        assert!(r.observe_at(&fields(1), now).is_some());
        assert!(r.observe_at(&fields(2), now + Duration::from_millis(4999)).is_none());
        assert!(r.observe_at(&fields(50), now + Duration::from_secs(5)).is_some());
        assert!(r.observe_at(&fields(100), now + Duration::from_secs(6)).is_some());
    }

    #[test]
    fn report_includes_final_rate_and_all_stage_timings() {
        let t = IoTiming { fields: 100, read_seconds: 4.0, wait_seconds: 0.2,
            pal_stage_seconds: [1.0; 5], stage_seconds: [1.0; 3], ..Default::default() };
        for system in [System::PAL, System::NTSC] {
            let log = profile(Some(system), true, 2.0, 0.5, 0.01, 0.02, &t);
            assert!(log.contains("Luma average: 50.00 fields/s"));
            assert!(log.contains("Input wait: 0.200 s"));
            assert!(log.contains("Output queue send wait: 0.010 s"));
            assert!(log.contains("Final drain: 0.020 s"));
            assert!(log.contains("summed elapsed, not wall time"));
            assert!(log.contains(if system == System::PAL { "Temporal finish" } else { "Final correction" }));
        }
    }
}
