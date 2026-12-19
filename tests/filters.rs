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
        if r<22||r>=310||x<g.x0||x>=g.x1{assert_eq!(y[i],a[i]);}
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

// V5 reference samples around a bright vertical stroke.
#[test]
fn v5_reference_stroke(){
    let g=geometry(System::PAL);
    let engine=Corrector::with_pal_extreme(g.clone(),true).unwrap();
    let y:Vec<u16>=(0..g.samples()).map(|i|{
        let (r,x)=(i/g.width,i%g.width);
        let edge=if (945..951).contains(&x){18000}else{0};
        let signal=[5000,0,-5000,0][r%4]*[1,1,1,1,0,0,0,-1,-1,-1,-1,0,0,0][x%14];
        (25000+edge+((x*331+47*r)%1400) as i32+signal) as u16
    }).collect();
    let c:Vec<u16>=(0..g.samples()).map(|i|[47267,32767,18267,32767][(i%g.width)%4]).collect();
    let frames=[engine.finish(&engine.prepare(&y,&c,&FieldMeta::default()).unwrap(),&[])];
    let expected:[u16;208]=
[26222, 23527, 25312, 27536, 24173, 26613, 26973, 25757, 28105, 26942, 24713, 26507, 22972, 23530, 26075, 23812, 26575, 28668, 27172, 28819, 28243, 25788, 30345, 29071, 25205, 41403, 37644, 37273, 39327, 36047, 40312, 27805, 27762, 29842, 27552, 25913, 30106, 29291, 25585, 27225, 24886, 24829, 25020, 22255, 24843, 28109, 25119, 27205, 27107, 25516, 27347, 25802, 25601, 25875, 26022, 26151, 24983, 25417, 26078, 26762, 25748, 25627, 25135, 24664, 23198, 23880, 25152, 26769, 27021, 28304, 28927, 29013, 29055, 27966, 28218, 27659, 25877, 39885, 37495, 36280, 36760, 37501, 40728, 26034, 28452, 28264, 28712, 28998, 29284, 29382, 27768, 27240, 26309, 25071, 22857, 23445, 25081, 26124, 24234, 23444, 24462, 27334, 28160, 27722, 23740, 26815, 25472, 24529, 26911, 25861, 26218, 28557, 25105, 26979, 27787, 23761, 23744, 24397, 23473, 27097, 25449, 25861, 30094, 28120, 27480, 28552, 27361, 29207, 28369, 38639, 38318, 37976, 36591, 39167, 40388, 24891, 30767, 27943, 26950, 28746, 27172, 28126, 28893, 24619, 25705, 25621, 22278, 25254, 24784, 25063, 27977, 26560, 26408, 28298, 24317, 25883, 25898, 26498, 27247, 25629, 25367, 26633, 28909, 29683, 26380, 23622, 22579, 23570, 23437, 23882, 24220, 25497, 26198, 27970, 28720, 28934, 28088, 29097, 29741, 29073, 26908, 40602, 38107, 36859, 37137, 37428, 40160, 25221, 27643, 27405, 27616, 27835, 28650, 28245, 28536, 27802, 26597, 25730, 24145, 24562, 25215, 25915, 25272, 25979, 26433, 26546, 25059, 25025]
    ;
    for (i,&sample) in expected.iter().enumerate(){
        let actual=frames[0][(50+i/52)*g.width+920+i%52];
        assert!(actual.abs_diff(sample)<=4,"sample {i}: got {actual}, reference {sample}");
    }
}
