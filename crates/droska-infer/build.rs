use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/matvec_bf16.comp");

    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let spv_out = out_dir.join("matvec_bf16.spv");

    let status = Command::new("glslc")
        .args([
            "-fshader-stage=compute",
            "-O",
            "shaders/matvec_bf16.comp",
            "-o",
        ])
        .arg(&spv_out)
        .status()
        .expect("failed to invoke `glslc` (install shaderc / glslc to build with --features vulkan)");
    assert!(
        status.success(),
        "glslc failed compiling shaders/matvec_bf16.comp (exit {status})"
    );
}
