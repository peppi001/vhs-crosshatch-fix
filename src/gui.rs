use eframe::egui;
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering},mpsc},time::Duration};
use vhs_crosshatch_fix::{tbc,System,PalSettings,NoiseSettings,ChromaSettings,DeringingSettings};
use crate::editor::Editor;
use crate::{report,worker::{self,Update}};
enum Event{Progress(worker::Event),Finished(Result<PathBuf,String>)}
struct App {
    input:String,selected_input:Option<PathBuf>,output:String,profile:String,pal_input:bool,pal_extreme:bool,custom:Option<PalSettings>,noise:NoiseSettings,chroma_adjust:ChromaSettings,deringing:DeringingSettings,editor:Option<Editor>,
    status:String,luma:f32,chroma:f32,log:String,luma_summary:String,
    worker:Option<mpsc::Receiver<Event>>,stop:Arc<AtomicBool>,
}
impl App {
    fn new(input:Option<PathBuf>)->Self{
        let mut a=Self{input:String::new(),selected_input:None,output:String::new(),profile:String::new(),pal_input:false,pal_extreme:false,custom:None,noise:NoiseSettings::default(),chroma_adjust:ChromaSettings::default(),deringing:DeringingSettings::default(),editor:None,status:"Ready".into(),luma:0.0,chroma:0.0,log:String::new(),luma_summary:String::new(),worker:None,stop:Arc::new(AtomicBool::new(false))};
        if let Some(p)=input{a.select(p);}a
    }
    fn select(&mut self,p:PathBuf){
        self.selected_input=Some(p.clone());
        self.input=p.to_string_lossy().into_owned();self.output=tbc::default_output(&p).to_string_lossy().into_owned();
        self.pal_input=false;
        self.custom=None;self.noise=NoiseSettings::default();self.chroma_adjust=ChromaSettings::default();self.deringing=DeringingSettings::default();self.editor=None;
        self.profile=match tbc::inspect(&p){Ok((g,n))=>{self.pal_input=g.system==System::PAL;format!("{:?} | {} × {} | {} fields",g.system,g.width,g.height,n)},Err(e)=>format!("Metadata: {e:#}")};
        if !self.pal_input{self.pal_extreme=false;}
    }
    fn start(&mut self){
        if self.input.trim().is_empty(){self.status="Select an input file.".into();return}
        self.stop=Arc::new(AtomicBool::new(false));let stop=self.stop.clone();
        let output=if self.output.trim().is_empty(){None}else{Some(PathBuf::from(self.output.trim()))};
        let mut job=match tbc::production_job_with_settings(PathBuf::from(self.input.trim()),output,self.pal_extreme,self.custom){
            Ok(job)=>job,Err(e)=>{self.status=format!("{e:#}");return;}
        };
        job.noise=self.noise;
        job.chroma_adjust=self.chroma_adjust;
        job.deringing=self.deringing;
        let (tx,rx)=mpsc::channel();self.worker=Some(rx);self.luma=0.0;self.chroma=0.0;self.status="Starting CPU correction…".into();
        self.luma_summary.clear();
        self.log.clear();
        std::thread::spawn(move||{
            let result=worker::supervise(&job,&stop,|p|{
                let _=tx.send(Event::Progress(p));
            }).map_err(|e|format!("{e:#}"));
            let _=tx.send(Event::Finished(result));
        });
    }
    fn poll(&mut self){
        let Some(rx)=&self.worker else{return};
        let mut events=Vec::new();let mut disconnected=false;
        loop{match rx.try_recv(){Ok(e)=>events.push(e),Err(mpsc::TryRecvError::Empty)=>break,Err(mpsc::TryRecvError::Disconnected)=>{disconnected=true;break}}}
        let mut done=false;
        for e in events{match e{
            Event::Progress(p)=>{
                if let Some(line)=p.line{self.log.push_str(&line);self.log.push('\n');}
                let Some(update)=p.update else{continue};
                match update{
                    Update::Started{system,fields}=>{self.status=format!("{system}: {fields} fields, CPU");},
                    Update::Fields{done,total,fields_per_second}=>{
                        self.luma=done as f32/total.max(1) as f32;
                        self.status=format!("Fields {done}/{total} | {fields_per_second:.2} fields/s | ETA {:.0} s",total.saturating_sub(done) as f64/fields_per_second.max(0.001));
                    },
                    Update::LumaProfile{fields,seconds}=>{
                        self.luma_summary=report::luma_summary(fields,seconds);
                    },
                    Update::Chroma{done,total}=>{self.chroma=done as f32/total.max(1) as f32;self.status=format!("Copy chroma: {:.1}%",100.0*self.chroma);},
                    Update::Completed=>{},
                }
            },
            Event::Finished(result)=>{
                done=true;
                match result{
                    Ok(p)=>self.status=format!("Completed: {}",p.display()),
                    Err(e)=>{self.status=e;self.log.push_str(&format!("Error: {}\n",self.status));}
                }
            },
        }}
        if done||disconnected{self.worker=None;if disconnected&&!done{self.status="Worker exited unexpectedly.".into();}}
    }
}
impl eframe::App for App{
    fn update(&mut self,ctx:&egui::Context,_:&mut eframe::Frame){
        self.poll();let busy=self.worker.is_some();
        if busy{ctx.request_repaint_after(Duration::from_millis(500));}
        egui::CentralPanel::default().show(ctx,|ui|{
            ui.heading("VHS Crosshatch Fix");ui.label(concat!("Version ",env!("CARGO_PKG_VERSION")," • Native Rust CPU"));
            ui.separator();
            ui.add_enabled_ui(!busy,|ui|{
                ui.horizontal(|ui|{
                    ui.label("Input Y TBC");let response=ui.text_edit_singleline(&mut self.input);
                    if response.lost_focus()&&!self.input.trim().is_empty(){let p=PathBuf::from(self.input.trim());if self.selected_input.as_ref()!=Some(&p){self.select(p);}}
                    if ui.button("Browse…").clicked(){if let Some(p)=rfd::FileDialog::new().add_filter("TBC",&["tbc"]).pick_file(){self.select(p);}}
                });
                ui.label(&self.profile);
                if ui.add_enabled(self.pal_input,egui::Checkbox::new(&mut self.pal_extreme,"PAL Extreme (stronger correction)"))
                    .on_hover_text("Use the original strong PAL correction. Unchecked: detail-preserving PAL default or custom settings.").changed(){self.custom=None;self.editor=None;}
                ui.horizontal(|ui|{
                    if ui.add_enabled(!self.input.trim().is_empty()&&self.editor.is_none(),egui::Button::new("Filter Editor…")).clicked(){
                        match Editor::open(PathBuf::from(self.input.trim()),self.pal_extreme,self.custom,self.noise,self.chroma_adjust,self.deringing){
                            Ok(e)=>self.editor=Some(e),Err(e)=>self.status=format!("{e:#}"),
                        }
                    }
                    if self.custom.is_some(){
                        ui.label("PAL Custom");
                        if ui.button("Use factory settings").clicked(){self.custom=None;self.editor=None;}
                    }
                });
                ui.checkbox(&mut self.noise.enabled,"Luma noise reduction").on_hover_text("Optional post-crosshatch denoising. Fine-tune in Filter Editor.");
                ui.checkbox(&mut self.deringing.enabled,"Luma deringing").on_hover_text("Optional edge-local ringing cancellation. Fine-tune in Filter Editor.");
                ui.checkbox(&mut self.chroma_adjust.enabled,"Chroma adjustment").on_hover_text("Optional color alignment and edge correction. Fine-tune in Filter Editor.");
                ui.horizontal(|ui|{ui.label("Output Y TBC");ui.text_edit_singleline(&mut self.output);
                    if ui.button("Save as…").clicked(){if let Some(p)=rfd::FileDialog::new().add_filter("TBC",&["tbc"]).save_file(){self.output=p.to_string_lossy().into_owned();}}
                });
                ui.separator();ui.label("Backend: CPU (isolated processing worker)");
                if ui.add_enabled(self.editor.is_none(),egui::Button::new("Start correction")).clicked(){self.start();}
            });
            if ui.add_enabled(busy,egui::Button::new("Cancel")).clicked(){self.stop.store(true,Ordering::Relaxed);self.status="Cancellation requested…".into();}
            ui.separator();ui.label("Luma correction");ui.add(egui::ProgressBar::new(self.luma).show_percentage());
            if !self.luma_summary.is_empty(){ui.label(&self.luma_summary);}
            ui.label(if self.chroma_adjust.active(){"Chroma correction"}else{"Chroma copy"});ui.add(egui::ProgressBar::new(self.chroma).show_percentage());ui.label(&self.status);
            ui.separator();egui::ScrollArea::vertical().show(ui,|ui|{ui.monospace(&self.log);});
            if ui.button("Save log…").clicked(){if let Some(p)=rfd::FileDialog::new().set_file_name("crosshatch.log").save_file(){if let Err(e)=std::fs::write(p,&self.log){self.status=format!("Save log: {e}");}}}
        });
        if let Some(editor)=self.editor.as_mut(){
            let action=editor.show(ctx);
            match action{
                crate::editor::Action::Keep=>{},
                crate::editor::Action::Close=>self.editor=None,
                crate::editor::Action::Apply(p,extreme,noise,chroma,deringing)=>{self.custom=p;self.pal_extreme=extreme;self.noise=noise;self.chroma_adjust=chroma;self.deringing=deringing;self.editor=None;},
            }
        }
    }
}
pub fn launch(input:Option<PathBuf>)->anyhow::Result<()>{
    let options=eframe::NativeOptions{viewport:egui::ViewportBuilder::default().with_inner_size([850.0,650.0]),..Default::default()};
    eframe::run_native("VHS Crosshatch Fix",options,Box::new(move |_|Ok(Box::new(App::new(input))))).map_err(|e|anyhow::anyhow!("{e}"))
}
