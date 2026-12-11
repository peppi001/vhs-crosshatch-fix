use std::{fs, io::{BufRead, BufReader}, path::{Path, PathBuf}, process::{Command, Stdio}};
use serde_json::{json, Value};

fn fixture(dir: &Path, system: &str, count: usize) -> PathBuf {
    let (w,h,rate,x0,x1) = if system == "PAL" {(1135,313,17734375.0,185,1107)}
        else {(910,263,14318181.81818182,134,894)};
    let input=dir.join("input.tbc");
    let mut y=Vec::new(); let mut c=Vec::new();
    for field in 0..count {
        for i in 0..w*h {
            y.extend_from_slice(&((28000+(i*71+field*123)%5000) as u16).to_le_bytes());
            c.extend_from_slice(&[43767u16,32767,21767,32767][(i%w+field)%4].to_le_bytes());
        }
    }
    fs::write(&input,y).unwrap();
    fs::write(dir.join("input_chroma.tbc"),c).unwrap();
    let fields: Vec<_>=(0..count).map(|i|json!({"isFirstField":i%2==0})).collect();
    fs::write(dir.join("input.tbc.json"),serde_json::to_vec(&json!({"videoParameters":{
        "system":system,"fieldWidth":w,"fieldHeight":h,"sampleRate":rate,
        "activeVideoStart":x0,"activeVideoEnd":x1,"numberOfSequentialFields":count},
        "fields":fields})).unwrap()).unwrap();
    input
}
fn command(input:&Path,output:&Path)->Command {
    let mut c=Command::new(env!("CARGO_BIN_EXE_vhs-crosshatch-fix"));
    c.arg(input).arg("--output").arg(output).env("RAYON_NUM_THREADS","3")
        .env_remove("VHS_CROSSHATCH_GUI_WORKER");
    c
}
#[test]
fn isolated_worker_matches_cli_and_reports_completion() {
    for (system,extreme,custom) in [("PAL",false,false),("PAL",true,false),("NTSC",false,false),("PAL",false,true)] {
        let dir=tempfile::tempdir().unwrap();
        let input=fixture(dir.path(),system,5);
        let cli=dir.path().join("cli.tbc");
        let gui=dir.path().join("gui.tbc");
        let mut settings=vhs_crosshatch_fix::PalSettings::default();
        settings.bands[0].enabled=true;settings.bands[0].strength=0.6;
        let json=serde_json::to_string(&settings).unwrap();
        let profile_path=dir.path().join("profile.json");
        fs::write(&profile_path,&json).unwrap();
        let mut a=command(&input,&cli);
        if custom{a.arg("--profile").arg(&profile_path);}
        if extreme{a.arg("--pal-extreme");}
        let a=a.output().unwrap();
        assert!(a.status.success(),"{}",String::from_utf8_lossy(&a.stderr));
        let mut worker=command(&input,&gui);
        if custom{worker.arg("--profile-json").arg(&json);}
        if extreme{worker.arg("--pal-extreme");}
        let mut b=worker.env("VHS_CROSSHATCH_GUI_WORKER","1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let control=b.stdin.take().unwrap();
        let b=b.wait_with_output().unwrap();
        drop(control);
        assert!(b.status.success(),"{}",String::from_utf8_lossy(&b.stderr));
        let events:Vec<Value>=String::from_utf8(b.stdout).unwrap().lines()
            .map(|line|serde_json::from_str(line).unwrap()).collect();
        let profile=if extreme{"PAL Extreme"}else if custom{"PAL Custom"}else if system=="PAL"{"PAL Detail"}else{"NTSC"};
        assert!(events.iter().any(|e|e["update"]["Started"]["system"]==profile));
        assert!(events.iter().any(|e|e["update"]=="Completed"));
        assert!(events.iter().any(|e|e["update"].get("LumaProfile").is_some()));
        for suffix in [".tbc","_chroma.tbc",".tbc.json"] {
            assert_eq!(fs::read(dir.path().join(format!("cli{suffix}"))).unwrap(),
                fs::read(dir.path().join(format!("gui{suffix}"))).unwrap());
        }
    }
}
#[test]
fn closing_worker_control_pipe_cancels_without_publishing() {
    let dir=tempfile::tempdir().unwrap();
    let input=fixture(dir.path(),"PAL",24);
    let output=dir.path().join("cancelled.tbc");
    let mut child=command(&input,&output).env("VHS_CROSSHATCH_GUI_WORKER","1")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let control=child.stdin.take().unwrap();
    let stdout=child.stdout.take().unwrap();
    let mut lines=BufReader::new(stdout).lines();
    let mut started=false;
    for line in lines.by_ref(){
        let e:Value=serde_json::from_str(&line.unwrap()).unwrap();
        if e["update"].get("Started").is_some(){started=true;break;}
    }
    assert!(started);
    drop(control);
    for line in lines {line.unwrap();}
    let result=child.wait_with_output().unwrap();
    assert_eq!(result.status.code(),Some(130),"{}",String::from_utf8_lossy(&result.stderr));
    for name in ["cancelled.tbc","cancelled_chroma.tbc","cancelled.tbc.json"] {
        assert!(!dir.path().join(name).exists());
    }
}
