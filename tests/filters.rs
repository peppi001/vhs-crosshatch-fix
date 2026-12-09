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

#[test]
fn r4_clean_and_colorless_signals_are_preserved(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let engine=Corrector::new(g.clone(),Options::default()).unwrap();
    let m=FieldMeta::default();
    let flat=vec![30000;n];
    assert_eq!(engine.finish(&engine.prepare(&flat,&c,&m).unwrap(),&[]),flat);
    let y:Vec<u16>=(0..n).map(|i|if i%g.width<g.width/2{24000}else{36000}).collect();
    let no_color=vec![32767;n];
    assert_eq!(engine.finish(&engine.prepare(&y,&no_color,&m).unwrap(),&[]),y);
}
#[test]
fn r4_suppresses_both_quarter_cycle_directions(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let m=FieldMeta::default();
    let engine=Corrector::new(g.clone(),Options::default()).unwrap();
    let reference=Corrector::new(g.clone(),Options{ntsc_r3:true,..Options::default()}).unwrap();
    for dir in [-1.0,1.0]{
        let y:Vec<u16>=(0..n).map(|i|{
            let phase=std::f64::consts::TAU*(40.0*(i%g.width) as f64/g.width as f64+dir*(i/g.width) as f64*0.25);
            (30000.0+350.0*phase.cos()+250.0*(2.0*phase).cos()).round() as u16
        }).collect();
        let rms=|a:&[u16]|{
            let mut sum=0.0;let mut n=0;
            for r in 50..110{for x in 220..750{sum+=(a[r*g.width+x] as f64-30000.0).powi(2);n+=1;}}
            (sum/n as f64).sqrt()
        };
        let r3=reference.finish(&reference.prepare(&y,&c,&m).unwrap(),&[]);
        let r4=engine.finish(&engine.prepare(&y,&c,&m).unwrap(),&[]);
        eprintln!("Synthetic direction {dir}: original {:.2}, R3 {:.2}, R4 {:.2} RMS",rms(&y),rms(&r3),rms(&r4));
        assert!(rms(&r4)<rms(&y)*0.7);
    }
}

#[test]
fn r4_weak_crosshatch_on_coherent_texture(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let clean:Vec<u16>=(0..n).map(|i|{
        let p=std::f64::consts::TAU*40.0*(i%g.width) as f64/g.width as f64;
        (30000.0+1000.0*p.cos()).round() as u16
    }).collect();
    let y:Vec<u16>=(0..n).map(|i|{
        let p=std::f64::consts::TAU*(40.0*(i%g.width) as f64/g.width as f64+(i/g.width) as f64*0.25);
        (clean[i] as f64+250.0*p.cos()).round() as u16
    }).collect();
    let engine=Corrector::new(g.clone(),Options::default()).unwrap();
    let m=FieldMeta::default();
    let out=engine.finish(&engine.prepare(&y,&c,&m).unwrap(),&[]);
    let clean_out=engine.finish(&engine.prepare(&clean,&c,&m).unwrap(),&[]);
    let rms=|a:&[u16]|{
        let mut sum=0.0;let mut n=0;
        for r in 50..110{for x in 220..750{let i=r*g.width+x;sum+=(a[i] as f64-clean[i] as f64).powi(2);n+=1;}}
        (sum/n as f64).sqrt()
    };
    eprintln!("Weak crosshatch over coherent texture: {:.2} -> {:.2} RMS; clean control {:.2}",rms(&y),rms(&out),rms(&clean_out));
    assert!(rms(&out)<rms(&y)*0.7);
    assert!(rms(&clean_out)<=1.0);
}

#[test]
fn r4_fused_matches_accepted_math(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let y:Vec<u16>=(0..n).map(|i|{
        let p=std::f64::consts::TAU*(40.0*(i%g.width) as f64/g.width as f64+(i/g.width) as f64*0.25);
        (30000.0+350.0*p.cos()+250.0*(2.0*p).cos()+(i*71%900) as f64).round() as u16
    }).collect();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
    for fft in [false,true]{
        let o=Options{fft_gaussian:fft,fast_norm:fft,ntsc_coherent:0.3,..Default::default()};
        let reference=Corrector::new(g.clone(),o).unwrap();
        let candidate=Corrector::new(g.clone(),Options{fused_rows:true,..o}).unwrap();
        assert_eq!(reference.finish(&reference.prepare(&y,&c,&m).unwrap(),&[]),candidate.finish(&candidate.prepare(&y,&c,&m).unwrap(),&[]));
    }
}

#[test]
fn application_defaults_resolve_by_system(){
    let o=Options{auto_r4:true,..Options::default()};
    let ntsc=Corrector::new(geometry(System::NTSC),o).unwrap().options();
    assert!(ntsc.fft_gaussian && ntsc.fast_norm && ntsc.fused_rows);
    assert!(!ntsc.symmetric_fir && !ntsc.auto_r4);
    let pal=Corrector::new(geometry(System::PAL),o).unwrap().options();
    assert!(!pal.fft_gaussian && !pal.fast_norm && !pal.fused_rows && pal.pal_temporal);
    let r3=Corrector::new(geometry(System::NTSC),Options{ntsc_r3:true,..o}).unwrap().options();
    assert!(r3.ntsc_r3 && !r3.fft_gaussian && !r3.fast_norm && !r3.fused_rows);
}

#[test]
fn pal_fused_envelope_preserves_output(){
    let g=geometry(System::PAL);
    let y:Vec<u16>=(0..g.samples()).map(|i|(28000+(i*71%5000)) as u16).collect();
    let c:Vec<u16>=(0..g.samples()).map(|i|[43767,32767,21767,32767][i%4]).collect();
    let m=FieldMeta::default();
    let r=Corrector::new(g.clone(),Options::default()).unwrap();
    let a=Corrector::new(g.clone(),Options{fused_rows:true,..Options::default()}).unwrap();
    let p=r.prepare(&y,&c,&m).unwrap();
    let q=a.prepare(&y,&c,&m).unwrap();
    assert_eq!(r.finish(&p,&[(&p,2)]),a.finish(&q,&[(&q,2)]));
    let b=Corrector::new(g,Options{fft_gaussian:true,fused_rows:true,..Options::default()}).unwrap();
    let q=b.prepare(&y,&c,&m).unwrap();
    let expected=r.finish(&p,&[(&p,2)]);
    let actual=b.finish(&q,&[(&q,2)]);
    assert!(expected.iter().zip(actual).all(|(&x,y)|x.abs_diff(y)<=1));
}
