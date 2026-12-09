use eframe::egui;
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering},mpsc},time::Duration};
use vhs_crosshatch_fix::{Options,tbc::{self,Job,Progress}};
enum Event{Progress(Progress),Finished(Result<PathBuf,String>)}
struct App {
    input:String,output:String,profile:String,options:Options,
    status:String,luma:f32,chroma:f32,log:String,
    worker:Option<mpsc::Receiver<Event>>,stop:Arc<AtomicBool>,
}
impl App {
    fn new(input:Option<PathBuf>)->Self{
        let mut a=Self{input:String::new(),output:String::new(),profile:String::new(),options:Options{auto_r4:true,..Options::default()},status:"Ready".into(),luma:0.0,chroma:0.0,log:String::new(),worker:None,stop:Arc::new(AtomicBool::new(false))};
        if let Some(p)=input{a.select(p);}a
    }
    fn select(&mut self,p:PathBuf){
        self.input=p.to_string_lossy().into_owned();self.output=tbc::default_output(&p).to_string_lossy().into_owned();
        self.profile=match tbc::inspect(&p){Ok((g,n))=>format!("{:?} | {} × {} | {} fields",g.system,g.width,g.height,n),Err(e)=>format!("Metadata: {e:#}")};
    }
    fn start(&mut self){
        if self.input.trim().is_empty(){self.status="Select an input file.".into();return}
        self.stop=Arc::new(AtomicBool::new(false));let stop=self.stop.clone();
        let job=Job{input:PathBuf::from(self.input.trim()),output:if self.output.trim().is_empty(){None}else{Some(PathBuf::from(self.output.trim()))},chroma:None,metadata:None,parallel_fields:0,sync_io:false,options:self.options};
        let (tx,rx)=mpsc::channel();self.worker=Some(rx);self.luma=0.0;self.chroma=0.0;self.status="Starting CPU correction…".into();
        std::thread::spawn(move||{
            let result=tbc::run(&job,&stop,|p|{let _=tx.send(Event::Progress(p));}).map_err(|e|format!("{e:#}"));
            let _=tx.send(Event::Finished(result));
        });
    }
    fn poll(&mut self){
        let Some(rx)=&self.worker else{return};
        let mut events=Vec::new();let mut disconnected=false;
        loop{match rx.try_recv(){Ok(e)=>events.push(e),Err(mpsc::TryRecvError::Empty)=>break,Err(mpsc::TryRecvError::Disconnected)=>{disconnected=true;break}}}
        let mut done=false;
        for e in events{match e{
            Event::Progress(Progress::Started{geometry,fields})=>{self.status=format!("{:?}: {fields} fields, CPU",geometry.system);self.log.push_str(&format!("{}\n",self.status));},
            Event::Progress(Progress::Fields{done,total,fields_per_second})=>{self.luma=done as f32/total as f32;self.status=format!("Fields {done}/{total} | {fields_per_second:.2} fields/s | ETA {:.0} s",(total-done) as f64/fields_per_second);},
            Event::Progress(Progress::LumaProfile{seconds,write_seconds,..})=>{self.log.push_str(&format!("Luma processing: {seconds:.3} s | Encode + write/flush: {write_seconds:.3} s\n"));},
            Event::Progress(Progress::Chroma{done,total})=>{self.chroma=done as f32/total.max(1) as f32;self.status=format!("Copy chroma: {:.1}%",100.0*self.chroma);},
            Event::Progress(Progress::Completed{..})=>{},
            Event::Finished(result)=>{done=true;self.status=match result{Ok(p)=>format!("Completed: {}",p.display()),Err(e)=>e};self.log.push_str(&format!("{}\n",self.status));},
        }}
        if done||disconnected{self.worker=None;if disconnected&&!done{self.status="Worker exited unexpectedly.".into();}}
    }
}
impl eframe::App for App{
    fn update(&mut self,ctx:&egui::Context,_:&mut eframe::Frame){
        self.poll();let busy=self.worker.is_some();
        if busy{ctx.request_repaint_after(Duration::from_millis(100));}
        egui::CentralPanel::default().show(ctx,|ui|{
            ui.heading("VHS Crosshatch Fix");ui.label(concat!("Version ",env!("CARGO_PKG_VERSION")," • Native Rust CPU candidate"));
            ui.separator();
            ui.add_enabled_ui(!busy,|ui|{
                ui.horizontal(|ui|{
                    ui.label("Input Y TBC");let response=ui.text_edit_singleline(&mut self.input);
                    if response.lost_focus()&&!self.input.trim().is_empty(){let p=PathBuf::from(self.input.trim());self.select(p);}
                    if ui.button("Browse…").clicked(){if let Some(p)=rfd::FileDialog::new().add_filter("TBC",&["tbc"]).pick_file(){self.select(p);}}
                });
                ui.label(&self.profile);
                ui.horizontal(|ui|{ui.label("Output Y TBC");ui.text_edit_singleline(&mut self.output);
                    if ui.button("Save as…").clicked(){if let Some(p)=rfd::FileDialog::new().add_filter("TBC",&["tbc"]).save_file(){self.output=p.to_string_lossy().into_owned();}}
                });
                ui.separator();ui.label(format!("Backend: CPU (Rayon, {} worker threads)",rayon::current_num_threads()));
                ui.checkbox(&mut self.options.pal_temporal,"PAL V5 temporal correction");
                ui.add(egui::Slider::new(&mut self.options.ntsc_strength,0.0..=1.0).text("NTSC strength"));
                ui.checkbox(&mut self.options.ntsc_r3,"NTSC R3 reference (two-pass)");
                ui.add_enabled_ui(!self.options.ntsc_r3,|ui|{
                    ui.checkbox(&mut self.options.auto_r4,"Optimized R4 CPU engine");
                });
                ui.label(if self.options.ntsc_r3{"NTSC: R3 reference"}else if self.options.auto_r4{"NTSC: R4 optimized single-pass"}else{"NTSC: R4 original DSP"});
                ui.add(egui::Slider::new(&mut self.options.ntsc_residual,0.0..=1.0).text(if self.options.ntsc_r3{"NTSC residual"}else{"NTSC weak-mode sensitivity"}));
                ui.add(egui::Slider::new(&mut self.options.ntsc_coherent,0.0..=1.0).text("NTSC coherent (optional)"));
                if ui.button("Start correction").clicked(){self.start();}
            });
            if ui.add_enabled(busy,egui::Button::new("Cancel")).clicked(){self.stop.store(true,Ordering::Relaxed);self.status="Cancellation requested…".into();}
            ui.separator();ui.label("Luma correction");ui.add(egui::ProgressBar::new(self.luma).show_percentage());
            ui.label("Chroma copy");ui.add(egui::ProgressBar::new(self.chroma).show_percentage());ui.label(&self.status);
            ui.separator();egui::ScrollArea::vertical().show(ui,|ui|{ui.monospace(&self.log);});
            if ui.button("Save log…").clicked(){if let Some(p)=rfd::FileDialog::new().set_file_name("crosshatch.log").save_file(){if let Err(e)=std::fs::write(p,&self.log){self.status=format!("Save log: {e}");}}}
        });
    }
}
pub fn launch(input:Option<PathBuf>)->anyhow::Result<()>{
    let options=eframe::NativeOptions{viewport:egui::ViewportBuilder::default().with_inner_size([850.0,650.0]),..Default::default()};
    eframe::run_native("VHS Crosshatch Fix",options,Box::new(move |_|Ok(Box::new(App::new(input))))).map_err(|e|anyhow::anyhow!("{e}"))
}
