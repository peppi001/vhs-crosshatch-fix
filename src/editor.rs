//! Experimental asynchronous luma preview and PAL notch editor.
use eframe::egui;
use std::{path::PathBuf,sync::{Arc,mpsc}};
use vhs_crosshatch_fix::{PalSettings,NoiseSettings,ChromaSettings,DeringingSettings,PAL_HARMONICS,System,tbc::{Preview,PreviewSource}};
#[derive(Clone,Copy,PartialEq)]
struct Request {field:usize,settings:Option<PalSettings>,extreme:bool,noise:NoiseSettings,chroma:ChromaSettings,deringing:DeringingSettings}
#[derive(Clone,Copy,PartialEq,Eq)]
enum View {Original,Corrected,Split,Difference,SideBySide}
#[derive(Clone,Copy,PartialEq,Eq)]
enum SettingsTab {Crosshatch,Noise,Deringing,Chroma}
pub enum Action {Keep,Close,Apply(Option<PalSettings>,bool,NoiseSettings,ChromaSettings,DeringingSettings)}
pub struct Editor {
    source:Arc<PreviewSource>,request:Request,settings:PalSettings,
    pending:Option<mpsc::Receiver<(Request,Result<Preview,String>)>>,
    shown:Option<Request>,preview:Option<Preview>,textures:Option<[egui::TextureHandle;3]>,color_textures:Option<[egui::TextureHandle;2]>,
    view:View,split:f32,zoom:f32,preview_height:f32,show_color:bool,tab:SettingsTab,status:String,
}
impl Editor {
    pub fn open(path:PathBuf,extreme:bool,custom:Option<PalSettings>,noise:NoiseSettings,chroma:ChromaSettings,deringing:DeringingSettings)->anyhow::Result<Self>{
        let source=Arc::new(PreviewSource::open(path)?);
        let settings=custom.unwrap_or_default();
        let request=Request{field:0,settings:if source.geometry().system==System::PAL&&!extreme{Some(settings)}else{None},extreme,noise,chroma,deringing};
        Ok(Self{source,request,settings,pending:None,shown:None,preview:None,textures:None,color_textures:None,view:View::Split,split:0.5,zoom:1.0,preview_height:520.0,show_color:true,tab:SettingsTab::Crosshatch,status:String::new()})
    }
    fn editable(&self)->bool{self.source.geometry().system==System::PAL&&!self.request.extreme}
    fn update_textures(&mut self,ctx:&egui::Context,p:Preview){
        let size=[p.width,p.height];
        let to_gray=|v:u16|(((v as f64-p.black)/(p.white-p.black)*255.0).round().clamp(0.0,255.0)) as u8;
        let a:Vec<_>=p.original.iter().copied().map(to_gray).collect();
        let b:Vec<_>=p.corrected.iter().copied().map(to_gray).collect();
        let d:Vec<_>=p.original.iter().zip(&p.corrected).map(|(&a,&b)|(128.0+(a as f64-b as f64)*4.0*255.0/(p.white-p.black)).round().clamp(0.0,255.0) as u8).collect();
        self.textures=Some([
            ctx.load_texture("original",egui::ColorImage::from_gray(size,&a),egui::TextureOptions::NEAREST),
            ctx.load_texture("corrected",egui::ColorImage::from_gray(size,&b),egui::TextureOptions::NEAREST),
            ctx.load_texture("difference",egui::ColorImage::from_gray(size,&d),egui::TextureOptions::NEAREST),
        ]);
        self.color_textures=p.color.as_ref().map(|c|[
            ctx.load_texture("original_color",egui::ColorImage::from_rgb(size,&c.original_rgb),egui::TextureOptions::NEAREST),
            ctx.load_texture("corrected_color",egui::ColorImage::from_rgb(size,&c.corrected_rgb),egui::TextureOptions::NEAREST),
        ]);
        self.preview=Some(p);
    }
    fn poll(&mut self,ctx:&egui::Context){
        let result=self.pending.as_ref().map(|rx|rx.try_recv());
        match result{
            Some(Ok((request,result)))=>{
                self.pending=None;
                if request==self.request{
                    self.shown=Some(request);
                    match result{
                        Ok(p)=>{self.update_textures(ctx,p);self.status="Preview ready".into();},
                        Err(e)=>{self.status=e;self.textures=None;self.color_textures=None;self.preview=None;},
                    }
                }
            },
            Some(Err(mpsc::TryRecvError::Disconnected))=>{
                self.pending=None;self.shown=Some(self.request);self.status="Preview worker stopped".into();self.textures=None;self.color_textures=None;self.preview=None;
            },
            _=>{},
        }
        if self.pending.is_none()&&self.shown!=Some(self.request){
            let source=self.source.clone();let request=self.request;let ctx=ctx.clone();
            let (tx,rx)=mpsc::channel();
            self.pending=Some(rx);self.status="Calculating preview…".into();
            std::thread::spawn(move||{
                let result=source.render_with_deringing(request.field,request.extreme,request.settings,request.noise,request.chroma,request.deringing).map_err(|e|format!("{e:#}"));
                let _=tx.send((request,result));ctx.request_repaint();
            });
        }
        if self.pending.is_some(){ctx.request_repaint_after(std::time::Duration::from_millis(40));}
    }
    pub fn show(&mut self,ctx:&egui::Context)->Action{
        let mut open=true;let mut action=Action::Keep;
        let screen_height=(ctx.screen_rect().height()-60.0).max(320.0);
        // No outer scrolling: the image, navigation and Apply button stay
        // visible. The tab content has its own vertical scroll area.
        egui::Window::new("Advanced Filter Editor").open(&mut open)
            .default_size([1200.0,880.0_f32.min(screen_height)])
            .max_height(screen_height).vscroll(false).show(ctx,|ui|{
            let window_height=ui.available_height().min(screen_height).max(240.0);
            ui.set_min_height(window_height);
            let is_pal=self.source.geometry().system==System::PAL;
            ui.label("Real TBC preview • single field • nearest-neighbor pixels");
            ui.horizontal(|ui|{
                ui.checkbox(&mut self.show_color,"Color preview");
                ui.label(if !self.show_color{"Luma only"}else if self.color_textures.is_some(){"Burst-locked color (experimental)"}else{"No color lock / waiting for preview"});
            });
            if is_pal{
                ui.checkbox(&mut self.request.extreme,"Preview PAL Extreme (factory)")
                    .on_hover_text("Preview the factory Extreme algorithm; Apply settings also selects it for processing.");
            }
            ui.horizontal(|ui|{
                if ui.button("Previous").clicked(){self.request.field=self.request.field.saturating_sub(1);}
                if ui.button("Next").clicked(){self.request.field=(self.request.field+1).min(self.source.field_count()-1);}
                let max=self.source.field_count();
                let mut n=self.request.field+1;
                ui.add(egui::DragValue::new(&mut n).range(1..=max).prefix("Field "));
                self.request.field=n-1;
                ui.label(format!("/ {max}"));
            });
            // The seek bar uses the entire recording, while the field input
            // and Previous/Next retain exact single-field navigation.
            let max=self.source.field_count();
            let mut field=self.request.field+1;
            ui.scope(|ui|{
                ui.spacing_mut().slider_width=(ui.available_width()-8.0).max(40.0);
                ui.add_enabled(max>1,egui::Slider::new(&mut field,1..=max).show_value(false));
            });
            self.request.field=field-1;
            let rate=self.source.geometry().field_rate();
            let ms=(self.request.field as f64*1000.0/rate).round() as u64;
            let total_ms=(max as f64*1000.0/rate).round() as u64;
            let time=|ms:u64|format!("{:02}:{:02}:{:02}.{:03}",ms/3_600_000,ms/60_000%60,ms/1000%60,ms%1000);
            ui.label(format!("Position: {} / {}   |   Field {} / {}",time(ms),time(total_ms),field,max));
            ui.horizontal(|ui|{
                ui.selectable_value(&mut self.view,View::Original,"Original");
                ui.selectable_value(&mut self.view,View::Corrected,"Corrected");
                ui.selectable_value(&mut self.view,View::Split,"Split");
                ui.selectable_value(&mut self.view,View::Difference,"Difference ×4");
                ui.selectable_value(&mut self.view,View::SideBySide,"Side by side");
                ui.add(egui::Slider::new(&mut self.zoom,0.5..=4.0).text("Zoom"));
            });
            ui.horizontal(|ui|{
                if self.view==View::Split{ui.add(egui::Slider::new(&mut self.split,0.0..=1.0).text("Original / corrected"));}
                ui.add(egui::Slider::new(&mut self.preview_height,200.0..=1000.0).step_by(10.0).fixed_decimals(0).text("Preview height"));
            });
            // Always reserve one fixed-height status row, including errors.
            // Never insert/remove a widget when a preview request is pending.
            let status=if self.shown!=Some(self.request){
                if self.textures.is_some(){"Previous preview (updating…)"}else{"Calculating preview…"}
            }else{self.status.as_str()};
            let row_height=ui.text_style_height(&egui::TextStyle::Body);
            ui.add_sized([ui.available_width(),row_height],egui::Label::new(status).truncate())
                .on_hover_text(status);
            // Keep the viewport footprint identical before, during and after
            // rendering (including the first result and a failed request).
            let size=egui::vec2(640.0*self.zoom,480.0*self.zoom);
            // Keep the entire zoomed image in the scrollable content.
            // Use solid, permanently visible bars so no pixels are hidden
            // under a floating scrollbar. Reserve their space on both axes.
            let viewport_height=self.preview_height.min((ui.available_height().min(screen_height)-180.0).max(100.0));
            let viewport_width=ui.available_width().max(40.0);
            ui.scope(|ui|{
                ui.spacing_mut().scroll=egui::style::ScrollStyle::solid();
                ui.spacing_mut().scroll.bar_width=12.0;
                egui::ScrollArea::both().id_salt("preview_image")
                    .auto_shrink([false,false])
                    .max_width(viewport_width)
                    .min_scrolled_height(viewport_height)
                    .max_height(viewport_height)
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                    // Dragging the split divider must not pan the image.
                    // Mouse wheel and the two scrollbars remain enabled.
                    .drag_to_scroll(self.view!=View::Split)
                    .show(ui,|ui|{
                if let Some(t)=&self.textures{
                    let color=if self.show_color{self.color_textures.as_ref()}else{None};
                    let ids=[color.map_or(t[0].id(),|c|c[0].id()),color.map_or(t[1].id(),|c|c[1].id()),t[2].id()];
                    if self.view==View::SideBySide{
                        ui.horizontal(|ui|{ui.vertical(|ui|{ui.label("Original");ui.image((ids[0],size));});ui.vertical(|ui|{ui.label("Corrected");ui.image((ids[1],size));});});
                    }else if self.view==View::Split{
                        let (rect,response)=ui.allocate_exact_size(size,egui::Sense::click_and_drag());
                        if response.dragged()||response.clicked(){if let Some(pos)=response.interact_pointer_pos(){self.split=((pos.x-rect.left())/rect.width()).clamp(0.0,1.0);}}
                        let x=rect.left()+rect.width()*self.split;
                        let uv=egui::Rect::from_min_max(egui::pos2(0.0,0.0),egui::pos2(1.0,1.0));
                        ui.painter().image(ids[1],rect,uv,egui::Color32::WHITE);
                        let left=egui::Rect::from_min_max(rect.min,egui::pos2(x,rect.bottom()));
                        ui.painter().with_clip_rect(left.intersect(ui.clip_rect())).image(ids[0],rect,uv,egui::Color32::WHITE);
                        ui.painter().line_segment([egui::pos2(x,rect.top()),egui::pos2(x,rect.bottom())],egui::Stroke::new(1.5,egui::Color32::WHITE));
                    }else{
                        let i=match self.view{View::Original=>0,View::Difference=>2,_=>1};
                        ui.image((ids[i],size));
                    }
                }else if self.view==View::SideBySide{
                    ui.horizontal(|ui|{
                        ui.vertical(|ui|{ui.label("Original");ui.allocate_exact_size(size,egui::Sense::hover());});
                        ui.vertical(|ui|{ui.label("Corrected");ui.allocate_exact_size(size,egui::Sense::hover());});
                    });
                }else{
                    ui.allocate_exact_size(size,egui::Sense::hover());
                }
                    });
            });
            ui.separator();
            ui.horizontal(|ui|{
                ui.selectable_value(&mut self.tab,SettingsTab::Crosshatch,"Crosshatch");
                ui.selectable_value(&mut self.tab,SettingsTab::Noise,"Noise reduction");
                ui.selectable_value(&mut self.tab,SettingsTab::Deringing,"Deringing");
                ui.selectable_value(&mut self.tab,SettingsTab::Chroma,"Chroma");
            });
            let settings_height=(ui.available_height().min(screen_height)-36.0).max(64.0);
            egui::ScrollArea::vertical().id_salt(("settings_panel",self.tab as u8))
                .auto_shrink([false,false]).min_scrolled_height(settings_height).max_height(settings_height)
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                .show(ui,|ui|{
            if self.tab==SettingsTab::Crosshatch{
            if self.editable(){
                ui.heading("PAL harmonic filters");
                ui.label("Enable each notch independently. Factory Detail uses H2 only.");
                ui.label("Additional bands use experimental 2D notches, not the factory Extreme stages.");
                // Fixed column order and fixed widget sizes prevent layout jumps
                // when a band is disabled or the asynchronous preview changes.
                egui::ScrollArea::horizontal().id_salt("harmonic_controls").auto_shrink([false,true]).show(ui,|ui|{
                    egui::Grid::new("harmonic_grid").striped(true).spacing([12.0,6.0]).show(ui,|ui|{
                        ui.strong("Harmonic");
                        for (i,band) in self.settings.bands.iter_mut().enumerate(){
                            ui.push_id(("enable",i),|ui|{
                                ui.checkbox(&mut band.enabled,format!("H{}  {:.3} MHz",i+1,PAL_HARMONICS[i]));
                            });
                        }
                        ui.end_row();
                        for (row,label) in [
                            "Center (MHz)","Horizontal width (MHz)","Vertical center (cy/line)",
                            "Vertical width (cy/line)","Strength","Order","Chroma threshold","Chroma ramp"
                        ].iter().enumerate(){
                            ui.label(*label);
                            for (i,band) in self.settings.bands.iter_mut().enumerate(){
                                ui.push_id((row,i),|ui|{
                                    ui.add_enabled_ui(band.enabled,|ui|{
                                        ui.spacing_mut().slider_width=72.0;
                                        match row{
                                            0=>{ui.add(egui::Slider::new(&mut band.center_mhz,0.2..=4.5).fixed_decimals(3));},
                                            1=>{ui.add(egui::Slider::new(&mut band.horizontal_width_mhz,0.01..=0.5).fixed_decimals(3));},
                                            2=>{ui.add(egui::Slider::new(&mut band.vertical_center,0.0..=0.5).fixed_decimals(3));},
                                            3=>{ui.add(egui::Slider::new(&mut band.vertical_width,0.005..=0.2).fixed_decimals(3));},
                                            4=>{ui.add(egui::Slider::new(&mut band.strength,0.0..=0.99).fixed_decimals(3));},
                                            5=>{ui.horizontal(|ui|{for order in [2,4,6,8]{ui.selectable_value(&mut band.order,order,order.to_string());}});},
                                            6=>{ui.add(egui::Slider::new(&mut band.chroma_threshold,0.0..=15000.0).fixed_decimals(0));},
                                            _=>{ui.add(egui::Slider::new(&mut band.chroma_ramp,1.0..=15000.0).fixed_decimals(0));},
                                        }
                                    });
                                });
                            }
                            ui.end_row();
                        }
                    });
                });
                ui.horizontal(|ui|{
                    if ui.button("Enable all").clicked(){for b in &mut self.settings.bands{b.enabled=true;}}
                    if ui.button("Disable all").clicked(){for b in &mut self.settings.bands{b.enabled=false;}}
                });
                ui.horizontal(|ui|{
                    if ui.button("Reset to factory").clicked(){self.settings=PalSettings::default();}
                    if ui.button("Load JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().add_filter("JSON",&["json"]).pick_file(){
                        match std::fs::read_to_string(path).map_err(anyhow::Error::from).and_then(|s|PalSettings::from_json(&s)){
                            Ok(p)=>self.settings=p,Err(e)=>self.status=format!("Profile: {e:#}"),
                        }
                    }}
                    if ui.button("Save JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().set_file_name("pal-profile.json").save_file(){
                        match serde_json::to_string_pretty(&self.settings).map_err(anyhow::Error::from).and_then(|s|std::fs::write(path,s).map_err(anyhow::Error::from)){
                            Ok(())=>self.status="Profile saved".into(),Err(e)=>self.status=format!("Profile: {e:#}"),
                        }
                    }}
                });
            }else{
                ui.label("Factory crosshatch settings. Luma noise reduction is still adjustable.");
            }
            }else if self.tab==SettingsTab::Noise{
            ui.heading("Luma noise reduction");
            ui.checkbox(&mut self.request.noise.enabled,"Enable noise reduction (after crosshatch)");
            ui.add_enabled_ui(self.request.noise.enabled,|ui|{
                ui.add(egui::Slider::new(&mut self.request.noise.temporal_strength,0.0..=1.0).fixed_decimals(2).text("Temporal strength"));
                ui.add(egui::Slider::new(&mut self.request.noise.spatial_strength,0.0..=1.0).fixed_decimals(2).text("Spatial strength"));
                ui.add(egui::Slider::new(&mut self.request.noise.motion_protection,0.0..=1.0).fixed_decimals(2).text("Motion protection"));
                ui.horizontal(|ui|{
                    ui.label("Temporal window (same-parity fields)");
                    for radius in 1..=4{ui.selectable_value(&mut self.request.noise.radius,radius,(radius*2+1).to_string());}
                });
                ui.checkbox(&mut self.request.noise.auto_noise,"Automatic noise estimation");
                ui.add_enabled(!self.request.noise.auto_noise,egui::Slider::new(&mut self.request.noise.noise_sigma,50.0..=4000.0).fixed_decimals(0).text("Noise sigma (ADC counts)"));
            });
            ui.horizontal(|ui|{
                if ui.button("Reset DNR").clicked(){self.request.noise=NoiseSettings::default();}
                if ui.button("Load DNR JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().add_filter("JSON",&["json"]).pick_file(){
                    match std::fs::read_to_string(path).map_err(anyhow::Error::from).and_then(|s|NoiseSettings::from_json(&s)){
                        Ok(p)=>self.request.noise=p,Err(e)=>self.status=format!("Noise profile: {e:#}"),
                    }
                }}
                if ui.button("Save DNR JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().set_file_name("noise-profile.json").save_file(){
                    match serde_json::to_string_pretty(&self.request.noise).map_err(anyhow::Error::from).and_then(|s|std::fs::write(path,s).map_err(anyhow::Error::from)){
                        Ok(())=>self.status="Noise profile saved".into(),Err(e)=>self.status=format!("Noise profile: {e:#}"),
                    }
                }}
            });
            }else if self.tab==SettingsTab::Deringing{
            ui.heading("Luma deringing");
            ui.checkbox(&mut self.request.deringing.enabled,"Enable luma deringing (after DNR)");
            ui.add_enabled_ui(self.request.deringing.enabled,|ui|{
                ui.add(egui::Slider::new(&mut self.request.deringing.strength,0.0..=1.0).fixed_decimals(2).text("Deringing strength"));
                ui.add(egui::Slider::new(&mut self.request.deringing.radius,12..=40).text("Ringing radius (PAL-equivalent samples)"));
                ui.add(egui::Slider::new(&mut self.request.deringing.edge_threshold,1000.0..=20000.0).fixed_decimals(0).text("Edge threshold (ADC counts)"));
                ui.add(egui::Slider::new(&mut self.request.deringing.detail_protection,0.0..=1.0).fixed_decimals(2).text("Detail protection"));
                ui.checkbox(&mut self.request.deringing.auto_amplitude,"Automatic rebound amplitude");
                ui.add_enabled(!self.request.deringing.auto_amplitude,egui::Slider::new(&mut self.request.deringing.rebound_fraction,0.01..=0.30).fixed_decimals(2).text("Rebound / edge amplitude"));
                ui.separator();
                ui.checkbox(&mut self.request.deringing.fine_text,"Fine text / long rebound");
                ui.add_enabled_ui(self.request.deringing.fine_text||self.request.deringing.overlap,|ui|{
                    ui.add(egui::Slider::new(&mut self.request.deringing.positive_strength,0.0..=1.0).fixed_decimals(2).text("Positive rebound strength"));
                    ui.add(egui::Slider::new(&mut self.request.deringing.negative_strength,0.0..=1.0).fixed_decimals(2).text("Negative rebound strength"));
                    ui.add(egui::Slider::new(&mut self.request.deringing.rebound_delay,8.0..=24.0).step_by(0.25).fixed_decimals(2).text("Rebound delay (PAL samples)"));
                    ui.add(egui::Slider::new(&mut self.request.deringing.decay_length,16..=48).text("Decay length (PAL samples)"));
                });
                ui.separator();
                ui.heading("Pre-ringing / overlapping edges");
                ui.checkbox(&mut self.request.deringing.pre_ringing,"Enable pre-ringing correction");
                ui.checkbox(&mut self.request.deringing.overlap,"Overlapping edge correction")
                    .on_hover_text("Jointly fit the post- and pre-edge residuals in narrow gaps. Uses the positive, negative and pre-ringing strengths.");
                ui.add_enabled_ui(self.request.deringing.pre_ringing||self.request.deringing.overlap,|ui|{
                    ui.add(egui::Slider::new(&mut self.request.deringing.pre_strength,0.0..=1.0).fixed_decimals(2).text("Pre-ringing strength"));
                    ui.add(egui::Slider::new(&mut self.request.deringing.pre_delay,7.0..=22.0).step_by(0.25).fixed_decimals(2).text("Pre-ringing delay (PAL samples)"));
                    ui.add(egui::Slider::new(&mut self.request.deringing.pre_radius,16..=40).text("Pre-ringing radius (PAL samples)"));
                });
            });
            ui.horizontal(|ui|{
                if ui.button("Reset deringing").clicked(){self.request.deringing=DeringingSettings::default();}
                if ui.button("Text shadow preset").clicked(){self.request.deringing=DeringingSettings{enabled:true,fine_text:true,..Default::default()};}
                if ui.button("Two-sided text preset").clicked(){self.request.deringing=DeringingSettings{enabled:true,fine_text:true,pre_ringing:true,overlap:true,..Default::default()};}
                if ui.button("Load deringing JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().add_filter("JSON",&["json"]).pick_file(){
                    match std::fs::read_to_string(path).map_err(anyhow::Error::from).and_then(|s|DeringingSettings::from_json(&s)){
                        Ok(p)=>self.request.deringing=p,Err(e)=>self.status=format!("Deringing profile: {e:#}"),
                    }
                }}
                if ui.button("Save deringing JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().set_file_name("deringing-profile.json").save_file(){
                    match serde_json::to_string_pretty(&self.request.deringing).map_err(anyhow::Error::from).and_then(|s|std::fs::write(path,s).map_err(anyhow::Error::from)){
                        Ok(())=>self.status="Deringing profile saved".into(),Err(e)=>self.status=format!("Deringing profile: {e:#}"),
                    }
                }}
            });
            }else if self.tab==SettingsTab::Chroma{
            ui.heading("Chroma alignment / edge correction");
            ui.checkbox(&mut self.request.chroma.enabled,"Enable chroma adjustment");
            ui.add_enabled_ui(self.request.chroma.enabled,|ui|{
                ui.add(egui::Slider::new(&mut self.request.chroma.horizontal_shift,-64.0..=64.0).step_by(0.25).fixed_decimals(2).text("Horizontal shift (samples)"))
                    .on_hover_text("Negative moves color left; positive moves it right. Carrier phase is preserved.");
                let delay=self.request.chroma.horizontal_shift*1e6/self.source.geometry().sample_rate;
                ui.label(format!("Shift: {delay:+.3} us"));
                ui.add(egui::Slider::new(&mut self.request.chroma.edge_strength,0.0..=1.0).fixed_decimals(2).text("Color edge strength"))
                    .on_hover_text("Experimental bounded chroma edge enhancement. Does not remove a separate delayed echo.");
                ui.add(egui::Slider::new(&mut self.request.chroma.edge_radius_us,0.2..=2.0).fixed_decimals(2).text("Edge radius (us)"));
            });
            ui.horizontal(|ui|{
                if ui.button("Reset chroma").clicked(){self.request.chroma=ChromaSettings::default();}
                if ui.button("Load chroma JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().add_filter("JSON",&["json"]).pick_file(){
                    match std::fs::read_to_string(path).map_err(anyhow::Error::from).and_then(|s|ChromaSettings::from_json(&s)){
                        Ok(p)=>self.request.chroma=p,Err(e)=>self.status=format!("Chroma profile: {e:#}"),
                    }
                }}
                if ui.button("Save chroma JSON…").clicked(){if let Some(path)=rfd::FileDialog::new().set_file_name("chroma-profile.json").save_file(){
                    match serde_json::to_string_pretty(&self.request.chroma).map_err(anyhow::Error::from).and_then(|s|std::fs::write(path,s).map_err(anyhow::Error::from)){
                        Ok(())=>self.status="Chroma profile saved".into(),Err(e)=>self.status=format!("Chroma profile: {e:#}"),
                    }
                }}
            });
            }
            });
            // Keep the request synchronized even when the crosshatch tab
            // is not displayed (including an Extreme toggle in the header).
            self.request.settings=if self.editable(){Some(self.settings)}else{None};
            ui.separator();
            if ui.add_enabled(self.pending.is_none()&&self.shown==Some(self.request)&&self.textures.is_some(),egui::Button::new("Apply settings to processing")).clicked(){
                action=Action::Apply(self.request.settings,self.request.extreme,self.request.noise,self.request.chroma,self.request.deringing);
            }
        });
        if !open{return Action::Close}
        if matches!(action,Action::Keep){self.poll(ctx);}
        action
    }
}
