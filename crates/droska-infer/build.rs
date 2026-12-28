use std::env;
use std::path::PathBuf;
use std::process::Command;

const SHADERS: &[&str] = &[
    "fwht",
    "fwht_w8_rc_quant_act",
    "fwht_w8_rc_matvec",
    "fwht_w8_rc_matmat",
    "fwht_w8_rc_quant_act_experts",
    "fwht_w8_rc_expert_matvec",
    "fwht_w8_rc_expert_matmat",
    "fwht_w8_rc_matmat_coop",
    "bf16_matvec",
    "bf16_matmat",
    "bf16_expert_matvec",
    "bf16_expert_matmat",
    "fwht_w4_g64_matvec",
    "fwht_w4_g64_matmat",
    "fwht_w4_g64_expert_matvec",
    "fwht_w4_g64_expert_matmat",
    "w8_g64_matvec",
    "w8_g64_matmat",
    "w8_g64_expert_matvec",
    "w8_g64_expert_matmat",
    "embed_lookup",
    "rmsnorm_one_centered",
    "scale_silu",
    "hc_inject_weights",
    "hc_up_mix",
    "hc_inject_residual",
    "compact_rows",
    "ple_gate_and_norm",
    "ple_conv1d_update",
    "gdn_conv1d_silu",
    "gdn_l2norm_qk",
    "gdn_recurrence_and_norm",
    "qsa_prep_qkv",
    "qsa_indexer_update",
    "qsa_indexer_score",
    "qsa_indexer_topk",
    "qsa_attn",
    "moe_router_topk",
    "moe_group_tokens",
    "swiglu",
    "shared_expert_gate",
    "moe_combine",
];

fn main() {
    for name in SHADERS {
        println!("cargo:rerun-if-changed=shaders/{name}.comp");
    }

    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    for name in SHADERS {
        let src = format!("shaders/{name}.comp");
        let spv_out = out_dir.join(format!("{name}.spv"));
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-fshader-stage=compute", "-O"])
            .arg(&src)
            .arg("-o")
            .arg(&spv_out)
            .status()
            .unwrap_or_else(|e| {
                panic!("failed to invoke `glslc` for {src} (install shaderc/glslc): {e}")
            });
        assert!(
            status.success(),
            "glslc failed compiling {src} (exit {status})"
        );
    }
}
