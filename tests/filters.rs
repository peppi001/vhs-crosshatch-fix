use vhs_crosshatch_fix::{Corrector,Geometry,System,Options,FieldMeta,Dropouts};
fn geometry(system:System)->Geometry{
    match system{
        System::PAL=>Geometry{system,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
        System::NTSC=>Geometry{system,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894},
    }
}
#[test]
fn pal_constant_is_unchanged(){
    let g=geometry(System::PAL);let n=g.samples();let y=vec![30000;n];let c=vec![32767;n];
    let engine=Corrector::new(g,Options::default()).unwrap();let m=FieldMeta::default();
    let p=engine.prepare(&y,&c,&m).unwrap();
    assert_eq!(engine.finish(&p,&[(&p,2)]),y);
}
#[test]
fn ntsc_quarter_cycle_is_suppressed_and_protected(){
    let g=geometry(System::NTSC);let n=g.samples();
    let y:Vec<u16>=(0..n).map(|i|{
        let r=i/g.width;let x=i%g.width;
        let phase=std::f64::consts::TAU*(40.0*x as f64/g.width as f64+r as f64*0.25);
        (30000.0+350.0*phase.cos()+250.0*(2.0*phase).cos()).round() as u16
    }).collect();
    let c:Vec<u16>=(0..n).map(|i|(32767.0+10000.0*(std::f64::consts::TAU*(i%g.width) as f64/4.0).cos()).round() as u16).collect();
    let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
    let engine=Corrector::new(g.clone(),Options::default()).unwrap();
    let p=engine.prepare(&y,&c,&m).unwrap();let out=engine.finish(&p,&[]);
    let rms=|a:&[u16]|{
        let mut sum=0.0;let mut n=0;
        for r in 50..110{for x in 220..750{sum+=(a[r*g.width+x] as f64-30000.0).powi(2);n+=1;}}
        (sum/n as f64).sqrt()
    };
    let before=rms(&y);let after=rms(&out);
    eprintln!("Synthetic NTSC interference RMS: {before:.2} -> {after:.2}");
    assert!(after<before*0.7,"NTSC correction failed");
    for i in 0..n{let r=i/g.width;let x=i%g.width;if r<24||r>=g.height-4||x<g.x0||x>=g.x1||(118..122).contains(&r){assert_eq!(y[i],out[i]);}}
}
#[test]
fn ntsc_disabled_is_identity(){
    let g=geometry(System::NTSC);let y:Vec<_>=(0..g.samples()).map(|i|(i%65536) as u16).collect();
    let c=vec![32767;y.len()];
    let engine=Corrector::new(g,Options{ntsc_strength:0.0,..Default::default()}).unwrap();
    assert_eq!(engine.finish(&engine.prepare(&y,&c,&FieldMeta::default()).unwrap(),&[]),y);
}
