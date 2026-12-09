use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=windows/app.manifest");
    // Preserve the console subsystem so CMD and PowerShell wait for CLI jobs.
    // The manifest suppresses automatic console allocation on Windows 11 24H2+.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && env::var_os("CARGO_FEATURE_GUI").is_some()
    {
        let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("windows").join("app.manifest");
        println!("cargo:rustc-link-arg-bin=vhs-crosshatch-fix=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bin=vhs-crosshatch-fix=/MANIFESTINPUT:{}", manifest.display());
    }
}
