use vhs_crosshatch_fix::{Corrector,Geometry,System,FieldMeta,Dropouts};
fn geometry(system:System)->Geometry{
    match system{
        System::PAL=>Geometry{system,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
        System::NTSC=>Geometry{system,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894},
    }
}
#[test]
fn pal_constant_is_unchanged(){
    let g=geometry(System::PAL);let n=g.samples();let y=vec![30000;n];let c=vec![32767;n];
    let engine=Corrector::new(g).unwrap();let m=FieldMeta::default();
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
    let engine=Corrector::new(g.clone()).unwrap();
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
fn ntsc_clean_and_colorless_signals_are_preserved(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let engine=Corrector::new(g.clone()).unwrap();
    let m=FieldMeta::default();
    let flat=vec![30000;n];
    assert_eq!(engine.finish(&engine.prepare(&flat,&c,&m).unwrap(),&[]),flat);
    let y:Vec<u16>=(0..n).map(|i|if i%g.width<g.width/2{24000}else{36000}).collect();
    let no_color=vec![32767;n];
    assert_eq!(engine.finish(&engine.prepare(&y,&no_color,&m).unwrap(),&[]),y);
}
#[test]
fn ntsc_suppresses_both_quarter_cycle_directions(){
    let g=geometry(System::NTSC);
    let n=g.samples();
    let c:Vec<u16>=(0..n).map(|i|[42767,32767,22767,32767][i%4]).collect();
    let m=FieldMeta::default();
    let engine=Corrector::new(g.clone()).unwrap();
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
        let out=engine.finish(&engine.prepare(&y,&c,&m).unwrap(),&[]);
        eprintln!("Synthetic direction {dir}: original {:.2}, corrected {:.2} RMS",rms(&y),rms(&out));
        assert!(rms(&out)<rms(&y)*0.7);
    }
}

#[test]
fn ntsc_weak_crosshatch_on_coherent_texture(){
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
    let engine=Corrector::new(g.clone()).unwrap();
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
fn rejects_invalid_geometry_and_field_lengths(){
    for system in [System::PAL,System::NTSC]{
        let g=geometry(system);
        let mut bad=g.clone();bad.width+=1;
        assert!(Corrector::new(bad).is_err());
        let engine=Corrector::new(g).unwrap();
        assert_eq!(engine.geometry().system,system);
        assert!(engine.prepare(&[0],&[0],&FieldMeta::default()).is_err());
    }
}

#[test]
fn pal_extreme_active_correction_preserves_protected_regions(){
    let g=geometry(System::PAL);
    let y:Vec<u16>=(0..g.samples()).map(|i|(28000+(i*71%5000)) as u16).collect();
    let c:Vec<u16>=(0..g.samples()).map(|i|[43767,32767,21767,32767][i%4]).collect();
    let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
    let engine=Corrector::with_pal_extreme(g.clone(),true).unwrap();
    let p=engine.prepare(&y,&c,&m).unwrap();
    let a=engine.finish(&p,&[(&p,2)]);
    let b=engine.finish(&p,&[(&p,2)]);
    assert_eq!(a,b);
    for i in 0..g.samples(){
        let r=i/g.width;let x=i%g.width;
        if r<23||r>=310||x<=g.x0||x>=g.x1||(118..122).contains(&r){assert_eq!(y[i],a[i]);}
    }
    assert!(a.iter().zip(&y).any(|(a,b)|a!=b));
}

#[test]
fn pal_detail_matches_python_reference(){
    let g=geometry(System::PAL);
    let y:Vec<u16>=(0..g.samples()).map(|i|(28000+(i*71)%5000+(i/g.width%4)*120) as u16).collect();
    let c:Vec<u16>=(0..g.samples()).map(|i|{
        let x=i%g.width;let r=i/g.width;
        (32767+[1i32,0,-1,0][x%4]*(200+(x*19+r*17)%12000) as i32) as u16
    }).collect();
    let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
    let engine=Corrector::new(g.clone()).unwrap();
    let p=engine.prepare(&y,&c,&m).unwrap();
    let out=engine.finish(&p,&[]);
    assert_eq!(out,engine.finish(&p,&[(&p,2)]));
    // FNV-1a of the complete little-endian output generated independently
    // using the approved NumPy/SciPy reference (ties-to-even quantization).
    let hash=out.iter().flat_map(|v|v.to_le_bytes()).fold(0xcbf29ce484222325u64,|h,b|(h^b as u64).wrapping_mul(0x100000001b3));
    assert_eq!(hash,0xe5f6aa631ab6b053);
    for i in 0..g.samples(){
        let r=i/g.width;let x=i%g.width;
        if r<=24||r>=309||x<=g.x0||x>=g.x1-1||(118..122).contains(&r){assert_eq!(out[i],y[i]);}
    }
    assert!(Corrector::with_pal_extreme(geometry(System::NTSC),true).is_err());
}

#[test]
fn pal_custom_settings_are_validated_and_factory_matches(){
    use vhs_crosshatch_fix::PalSettings;
    let g=geometry(System::PAL);let n=g.samples();
    let y:Vec<u16>=(0..n).map(|i|(28000+i*71%5000) as u16).collect();
    let c:Vec<u16>=(0..n).map(|i|[43767,32767,21767,32767][(i%g.width)%4]).collect();
    let m=FieldMeta::default();
    let run=|p|{let e=Corrector::with_settings(g.clone(),false,p).unwrap();e.finish(&e.prepare(&y,&c,&m).unwrap(),&[])};
    let p=PalSettings::default();
    assert_eq!(run(None),run(Some(p)));
    let mut off=p;for b in &mut off.bands{b.enabled=false;}
    assert_eq!(run(Some(off)),y);
    let mut zero=p;zero.bands[1].strength=0.0;assert_eq!(run(Some(zero)),y);
    let mut invalid=p;invalid.bands[1].vertical_width=0.0;
    assert!(Corrector::with_settings(g.clone(),false,Some(invalid)).is_err());
    assert!(Corrector::with_settings(g.clone(),true,Some(p)).is_err());
    assert!(Corrector::with_settings(geometry(System::NTSC),false,Some(p)).is_err());
    assert_eq!(PalSettings::from_json(&serde_json::to_string(&p).unwrap()).unwrap(),p);
}

#[test]
fn pal_harmonic_bands_are_independent_and_legacy_profiles_load(){
    use vhs_crosshatch_fix::{PalSettings,PAL_HARMONICS};
    let g=geometry(System::PAL);
    let p=PalSettings::default();
    let n=g.samples();
    let y:Vec<u16>=(0..n).map(|i|{
        let x=(i%g.width) as f64;let r=(i/g.width) as f64;
        let phase=|h:usize|std::f64::consts::TAU*(x*PAL_HARMONICS[h]/17.734375+r*p.bands[h].vertical_center);
        (30000.0+1000.0*phase(0).cos()+1000.0*phase(1).cos()).round() as u16
    }).collect();
    let c:Vec<u16>=(0..n).map(|i|[43767,32767,21767,32767][(i%g.width)%4]).collect();
    let run=|s|{let e=Corrector::with_settings(g.clone(),false,Some(s)).unwrap();
        e.finish(&e.prepare(&y,&c,&FieldMeta::default()).unwrap(),&[])};
    let mut h1=p;h1.bands[0].enabled=true;h1.bands[1].enabled=false;
    let mut both=p;both.bands[0].enabled=true;
    let a=run(h1);let b=run(p);let ab=run(both);
    let amplitude=|data:&[u16],h:usize|{
        let (mut re,mut im)=(0.0,0.0);
        for r in 60..240{for x in 260..1000{
            let phase=std::f64::consts::TAU*(x as f64*PAL_HARMONICS[h]/17.734375+r as f64*p.bands[h].vertical_center);
            let v=data[r*g.width+x] as f64-30000.0;
            re+=v*phase.cos();im+=v*phase.sin();
        }}
        re.hypot(im)
    };
    for h in 0..2{
        let original=amplitude(&y,h);
        let (enabled,disabled)=if h==0{(&a,&b)}else{(&b,&a)};
        assert!(amplitude(enabled,h)<original*0.25);
        assert!(amplitude(disabled,h)>original*0.85);
        assert!(amplitude(&ab,h)<original*0.25);
    }
    let legacy=r#"{"center_mhz":1.254,"horizontal_width_mhz":0.14,"vertical_center":0.25,"vertical_width":0.035,"strength":0.99,"order":4,"chroma_threshold":300.0,"chroma_ramp":1500.0}"#;
    assert_eq!(PalSettings::from_json(legacy).unwrap(),p);
    assert_eq!(PalSettings::from_json(&serde_json::to_string(&both).unwrap()).unwrap(),both);
}
