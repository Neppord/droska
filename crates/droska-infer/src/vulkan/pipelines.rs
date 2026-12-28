//! Compiled Vulkan 1.3 BDA compute pipelines sharing one empty-set 128-byte push-constant layout.

use std::ffi::CString;
use std::sync::Arc;

use ash::vk;

use crate::error::InferError;

use super::cmd::CmdRecorder;
use super::device::{CoopMatrixInt8Config, VulkanContext, vk_err};

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

const PUSH_CONST_BYTES: u32 = 128;

#[inline]
fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    assert!(std::mem::size_of::<T>() <= PUSH_CONST_BYTES as usize);
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

fn build_shader_module(
    dev: &ash::Device,
    spv: &[u8],
    label: &str,
) -> Result<vk::ShaderModule, InferError> {
    assert!(spv.len().is_multiple_of(4), "SPIR-V {label} not 4B aligned");
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { dev.create_shader_module(&sm_info, None) }
        .map_err(|e| vk_err(&format!("create_shader_module({label})"), e))
}

fn build_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
    label: &str,
    spec: Option<&vk::SpecializationInfo<'_>>,
) -> Result<(vk::ShaderModule, vk::Pipeline), InferError> {
    let module = build_shader_module(dev, spv, label)?;
    let entry = CString::new("main").unwrap();
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    if let Some(info) = spec {
        stage = stage.specialization_info(info);
    }
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline =
        match unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) } {
            Ok(p) => p[0],
            Err((_, e)) => {
                unsafe { dev.destroy_shader_module(module, None) };
                return Err(vk_err(&format!("create_compute_pipelines({label})"), e));
            }
        };
    Ok((module, pipeline))
}

// Push-constant structs matching GLSL std430 push_constant layouts verbatim.
#[repr(C)]
#[derive(Clone, Copy)]
struct FwhtPush {
    src_addr: u64,
    dst_addr: u64,
    cols: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcQuantActPush {
    x_addr: u64,
    col_scale_addr: u64,
    q_out_addr: u64,
    sx_out_addr: u64,
    cols: u32,
    batch: u32,
    col_scale_stride: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcQuantActExpertsPush {
    x_addr: u64,
    col_scale_addr: u64,
    exp_ids_addr: u64,
    tok_idx_addr: u64,
    count_addr: u64,
    q_out_addr: u64,
    sx_out_addr: u64,
    cols: u32,
    num_pairs: u32,
    k_exp: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcMatvecPush {
    w_addr: u64,
    rs_addr: u64,
    qx_addr: u64,
    sx_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcMatmatPush {
    w_addr: u64,
    rs_addr: u64,
    qx_addr: u64,
    sx_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcExpertMatvecPush {
    w_addr: u64,
    rs_addr: u64,
    topk_ids_addr: u64,
    qx_addr: u64,
    sx_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    k_exp: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcExpertMatmatPush {
    w_addr: u64,
    rs_addr: u64,
    tile_work_addr: u64,
    qx_addr: u64,
    sx_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcMatmatCoopPush {
    w_addr: u64,
    rs_addr: u64,
    qx_addr: u64,
    sx_addr: u64,
    out_addr: u64,
    tile_work_addr: u64,
    rows: u32,
    cols: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16MatvecPush {
    w_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16MatmatPush {
    w_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16ExpertMatvecPush {
    w_addr: u64,
    topk_ids_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    k_exp: u32,
    gather_input: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16ExpertMatmatPush {
    w_addr: u64,
    tile_work_addr: u64,
    tok_idx_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitMatvecPush {
    scales_addr: u64,
    data_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitMatmatPush {
    scales_addr: u64,
    data_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitExpertMatvecPush {
    scales_addr: u64,
    data_addr: u64,
    topk_ids_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
    k_exp: u32,
    gather_input: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitExpertMatmatPush {
    scales_addr: u64,
    data_addr: u64,
    tile_work_addr: u64,
    tok_idx_addr: u64,
    x_addr: u64,
    out_addr: u64,
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedLookupPush {
    embed_addr: u64,
    token_ids_addr: u64,
    h_out_addr: u64,
    hidden: u32,
    hc_count: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsnormOneCenteredPush {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    g_len: u32,
    num_groups: u32,
    weight_groups: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleSiluPush {
    x_addr: u64,
    count: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcInjectWeightsPush {
    w_addr: u64,
    norm_addr: u64,
    out_addr: u64,
    hc_count: u32,
    hc_hidden: u32,
    batch: u32,
    inv_hc: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcUpMixPush {
    up_addr: u64,
    norm_addr: u64,
    out_addr: u64,
    hidden: u32,
    hc_count: u32,
    batch: u32,
    inv_hc: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcInjectResidualPush {
    h_addr: u64,
    sub_out_addr: u64,
    inject_w_addr: u64,
    next_norm_w_addr: u64,
    norm_out_addr: u64,
    hidden: u32,
    hc_count: u32,
    batch: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompactRowsPush {
    src_addr: u64,
    dst_addr: u64,
    src_idx_addr: u64,
    row_words: u32,
    num_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PleGateAndNormPush {
    key_raw_addr: u64,
    h_addr: u64,
    val_addr: u64,
    norm_key_addr: u64,
    norm_query_addr: u64,
    norm_conv_addr: u64,
    gated_out_addr: u64,
    conv_in_out_addr: u64,
    hidden: u32,
    hc_count: u32,
    batch: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PleConv1dUpdatePush {
    conv_in_addr: u64,
    gated_addr: u64,
    conv1d_t_addr: u64,
    h_addr: u64,
    slot_ranges_addr: u64,
    slot_ring_addrs_addr: u64,
    slot_ring_heads_addr: u64,
    hc_hidden: u32,
    k_size: u32,
    dilation: u32,
    state_len: u32,
    num_slots: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnConv1dSiluPush {
    qkv_addr: u64,
    conv1d_soa_addr: u64,
    slot_ranges_addr: u64,
    slot_state_addrs_addr: u64,
    conv_dim: u32,
    k_size: u32,
    num_slots: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnL2normQkPush {
    qkv_addr: u64,
    conv_dim: u32,
    n_kh: u32,
    k_head_dim: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnRecurrencePush {
    qkv_addr: u64,
    z_addr: u64,
    b_addr: u64,
    a_addr: u64,
    neg_exp_a_addr: u64,
    dt_bias_addr: u64,
    norm_w_addr: u64,
    out_addr: u64,
    slot_ranges_addr: u64,
    slot_rec_addrs_addr: u64,
    n_kh: u32,
    nv: u32,
    k_head_dim: u32,
    v_head_dim: u32,
    conv_dim: u32,
    num_slots: u32,
    gate_act: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaPrepQkvPush {
    qg_addr: u64,
    k_addr: u64,
    v_addr: u64,
    iqk_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    iq_norm_addr: u64,
    rope_inv_freq_addr: u64,
    token_pos_addr: u64,
    token_slot_addr: u64,
    slot_k_pt_addrs_addr: u64,
    slot_v_pt_addrs_addr: u64,
    q_out_addr: u64,
    gate_out_addr: u64,
    iq_out_addr: u64,
    meta_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaIndexerUpdatePush {
    iqk_addr: u64,
    index_k_norm_addr: u64,
    rope_inv_freq_addr: u64,
    slot_ranges_addr: u64,
    slot_meta_addr: u64,
    slot_tail_addrs_addr: u64,
    slot_comp_addrs_addr: u64,
    i_nq: u32,
    i_hd: u32,
    compress_ratio: u32,
    rope_half: u32,
    num_slots: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaIndexerScorePush {
    iq_addr: u64,
    token_slot_addr: u64,
    token_pos_addr: u64,
    slot_comp_addrs_addr: u64,
    scores_out_addr: u64,
    i_nq: u32,
    i_hd: u32,
    compress_ratio: u32,
    group_budget: u32,
    max_groups: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaIndexerTopkPush {
    scores_addr: u64,
    token_pos_addr: u64,
    sel_groups_out_addr: u64,
    compress_ratio: u32,
    group_budget: u32,
    max_groups: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaAttnPush {
    q_addr: u64,
    gate_addr: u64,
    sel_groups_addr: u64,
    token_pos_addr: u64,
    token_slot_addr: u64,
    slot_k_pt_addrs_addr: u64,
    slot_v_pt_addrs_addr: u64,
    out_addr: u64,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    compress_ratio: u32,
    group_budget: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouterTopkPush {
    router_addr: u64,
    routing_cfg_addr: u64,
    topk_ids_out_addr: u64,
    topk_w_out_addr: u64,
    num_experts: u32,
    k_exp: u32,
    norm_topk_prob: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeGroupTokensPush {
    topk_ids_addr: u64,
    sorted_tok_addr: u64,
    sorted_exp_addr: u64,
    pair_to_sorted_addr: u64,
    tile_work_addr: u64,
    total_active_addr: u64,
    indirect_gu_addr: u64,
    indirect_dn_addr: u64,
    num_experts: u32,
    total_pairs: u32,
    k_exp: u32,
    gu_gx: u32,
    dn_gx: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluPush {
    gate_addr: u64,
    up_addr: u64,
    count_addr: u64,
    out_addr: u64,
    dim: u32,
    num_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SharedExpertGatePush {
    w_addr: u64,
    x_addr: u64,
    out_addr: u64,
    hidden: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeCombinePush {
    sh_out_addr: u64,
    sh_scale_addr: u64,
    exp_out_addr: u64,
    topk_w_addr: u64,
    pair_to_sorted_addr: u64,
    sub_out_addr: u64,
    hidden: u32,
    k_exp: u32,
    batch: u32,
    _pad: u32,
}

pub struct VulkanPipelines {
    ctx: Arc<VulkanContext>,
    layout: vk::PipelineLayout,
    modules: Vec<vk::ShaderModule>,
    pipelines: Vec<vk::Pipeline>,
    pub coop_int8: Option<CoopMatrixInt8Config>,

    pub fwht: vk::Pipeline,
    pub rc_quant_act: vk::Pipeline,
    pub rc_matvec: vk::Pipeline,
    pub rc_matmat: vk::Pipeline,
    pub rc_quant_act_experts: vk::Pipeline,
    pub rc_expert_matvec: vk::Pipeline,
    pub rc_expert_matmat: vk::Pipeline,
    pub rc_matmat_coop: Option<vk::Pipeline>,

    pub bf16_matvec: vk::Pipeline,
    pub bf16_matmat: vk::Pipeline,
    pub bf16_expert_matvec: vk::Pipeline,
    pub bf16_expert_matmat: vk::Pipeline,

    pub w4_matvec: vk::Pipeline,
    pub w4_matmat: vk::Pipeline,
    pub w4_expert_matvec: vk::Pipeline,
    pub w4_expert_matmat: vk::Pipeline,

    pub w8_matvec: vk::Pipeline,
    pub w8_matmat: vk::Pipeline,
    pub w8_expert_matvec: vk::Pipeline,
    pub w8_expert_matmat: vk::Pipeline,

    pub embed_lookup: vk::Pipeline,
    pub rmsnorm_one_centered: vk::Pipeline,
    pub scale_silu: vk::Pipeline,
    pub hc_inject_weights: vk::Pipeline,
    pub hc_up_mix: vk::Pipeline,
    pub hc_inject_residual: vk::Pipeline,
    pub compact_rows: vk::Pipeline,

    pub ple_gate_and_norm: vk::Pipeline,
    pub ple_conv1d_update: vk::Pipeline,

    pub gdn_conv1d_silu: vk::Pipeline,
    pub gdn_l2norm_qk: vk::Pipeline,
    pub gdn_recurrence_and_norm: vk::Pipeline,

    pub qsa_prep_qkv: vk::Pipeline,
    pub qsa_indexer_update: vk::Pipeline,
    pub qsa_indexer_score: vk::Pipeline,
    pub qsa_indexer_topk: vk::Pipeline,
    pub qsa_attn: vk::Pipeline,

    pub moe_router_topk: vk::Pipeline,
    pub moe_group_tokens: vk::Pipeline,
    pub swiglu: vk::Pipeline,
    pub shared_expert_gate: vk::Pipeline,
    pub moe_combine: vk::Pipeline,
}

impl VulkanPipelines {
    pub fn new(ctx: Arc<VulkanContext>) -> Result<Self, InferError> {
        let dev = ctx.device();
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_CONST_BYTES);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let layout = unsafe { dev.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| vk_err("create_pipeline_layout", e))?;

        let specs: [(&str, &[u8]); 41] = [
            ("fwht", spv!("fwht")),
            ("fwht_w8_rc_quant_act", spv!("fwht_w8_rc_quant_act")),
            ("fwht_w8_rc_matvec", spv!("fwht_w8_rc_matvec")),
            ("fwht_w8_rc_matmat", spv!("fwht_w8_rc_matmat")),
            ("fwht_w8_rc_quant_act_experts", spv!("fwht_w8_rc_quant_act_experts")),
            ("fwht_w8_rc_expert_matvec", spv!("fwht_w8_rc_expert_matvec")),
            ("fwht_w8_rc_expert_matmat", spv!("fwht_w8_rc_expert_matmat")),
            ("bf16_matvec", spv!("bf16_matvec")),
            ("bf16_matmat", spv!("bf16_matmat")),
            ("bf16_expert_matvec", spv!("bf16_expert_matvec")),
            ("bf16_expert_matmat", spv!("bf16_expert_matmat")),
            ("fwht_w4_g64_matvec", spv!("fwht_w4_g64_matvec")),
            ("fwht_w4_g64_matmat", spv!("fwht_w4_g64_matmat")),
            ("fwht_w4_g64_expert_matvec", spv!("fwht_w4_g64_expert_matvec")),
            ("fwht_w4_g64_expert_matmat", spv!("fwht_w4_g64_expert_matmat")),
            ("w8_g64_matvec", spv!("w8_g64_matvec")),
            ("w8_g64_matmat", spv!("w8_g64_matmat")),
            ("w8_g64_expert_matvec", spv!("w8_g64_expert_matvec")),
            ("w8_g64_expert_matmat", spv!("w8_g64_expert_matmat")),
            ("embed_lookup", spv!("embed_lookup")),
            ("rmsnorm_one_centered", spv!("rmsnorm_one_centered")),
            ("scale_silu", spv!("scale_silu")),
            ("hc_inject_weights", spv!("hc_inject_weights")),
            ("hc_up_mix", spv!("hc_up_mix")),
            ("hc_inject_residual", spv!("hc_inject_residual")),
            ("compact_rows", spv!("compact_rows")),
            ("ple_gate_and_norm", spv!("ple_gate_and_norm")),
            ("ple_conv1d_update", spv!("ple_conv1d_update")),
            ("gdn_conv1d_silu", spv!("gdn_conv1d_silu")),
            ("gdn_l2norm_qk", spv!("gdn_l2norm_qk")),
            ("gdn_recurrence_and_norm", spv!("gdn_recurrence_and_norm")),
            ("qsa_prep_qkv", spv!("qsa_prep_qkv")),
            ("qsa_indexer_update", spv!("qsa_indexer_update")),
            ("qsa_indexer_score", spv!("qsa_indexer_score")),
            ("qsa_indexer_topk", spv!("qsa_indexer_topk")),
            ("qsa_attn", spv!("qsa_attn")),
            ("moe_router_topk", spv!("moe_router_topk")),
            ("moe_group_tokens", spv!("moe_group_tokens")),
            ("swiglu", spv!("swiglu")),
            ("shared_expert_gate", spv!("shared_expert_gate")),
            ("moe_combine", spv!("moe_combine")),
        ];

        let mut modules = Vec::with_capacity(specs.len() + 1);
        let mut pipelines = Vec::with_capacity(specs.len() + 1);
        let cleanup = |modules: Vec<vk::ShaderModule>, pipelines: Vec<vk::Pipeline>| unsafe {
            for p in pipelines {
                dev.destroy_pipeline(p, None);
            }
            for m in modules {
                dev.destroy_shader_module(m, None);
            }
            dev.destroy_pipeline_layout(layout, None);
        };

        for (name, spv) in specs {
            match build_pipeline(dev, layout, spv, name, None) {
                Ok((m, p)) => {
                    modules.push(m);
                    pipelines.push(p);
                }
                Err(err) => {
                    cleanup(modules, pipelines);
                    return Err(err);
                }
            }
        }

        let coop_int8 = ctx.capabilities.coop_int8;
        let rc_matmat_coop = if let Some(cfg) = coop_int8 {
            let data: [u32; 4] = [cfg.m, cfg.n, cfg.k, cfg.subgroup_size];
            let entries = [
                vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4),
                vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4),
                vk::SpecializationMapEntry::default().constant_id(2).offset(8).size(4),
                vk::SpecializationMapEntry::default().constant_id(3).offset(12).size(4),
            ];
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(&data))
            };
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(raw);
            match build_pipeline(
                dev,
                layout,
                spv!("fwht_w8_rc_matmat_coop"),
                "fwht_w8_rc_matmat_coop",
                Some(&spec),
            ) {
                Ok((m, p)) => {
                    modules.push(m);
                    pipelines.push(p);
                    Some(p)
                }
                Err(err) => {
                    cleanup(modules, pipelines);
                    return Err(err);
                }
            }
        } else {
            None
        };

        Ok(Self {
            ctx,
            layout,
            fwht: pipelines[0],
            rc_quant_act: pipelines[1],
            rc_matvec: pipelines[2],
            rc_matmat: pipelines[3],
            rc_quant_act_experts: pipelines[4],
            rc_expert_matvec: pipelines[5],
            rc_expert_matmat: pipelines[6],
            rc_matmat_coop,
            bf16_matvec: pipelines[7],
            bf16_matmat: pipelines[8],
            bf16_expert_matvec: pipelines[9],
            bf16_expert_matmat: pipelines[10],
            w4_matvec: pipelines[11],
            w4_matmat: pipelines[12],
            w4_expert_matvec: pipelines[13],
            w4_expert_matmat: pipelines[14],
            w8_matvec: pipelines[15],
            w8_matmat: pipelines[16],
            w8_expert_matvec: pipelines[17],
            w8_expert_matmat: pipelines[18],
            embed_lookup: pipelines[19],
            rmsnorm_one_centered: pipelines[20],
            scale_silu: pipelines[21],
            hc_inject_weights: pipelines[22],
            hc_up_mix: pipelines[23],
            hc_inject_residual: pipelines[24],
            compact_rows: pipelines[25],
            ple_gate_and_norm: pipelines[26],
            ple_conv1d_update: pipelines[27],
            gdn_conv1d_silu: pipelines[28],
            gdn_l2norm_qk: pipelines[29],
            gdn_recurrence_and_norm: pipelines[30],
            qsa_prep_qkv: pipelines[31],
            qsa_indexer_update: pipelines[32],
            qsa_indexer_score: pipelines[33],
            qsa_indexer_topk: pipelines[34],
            qsa_attn: pipelines[35],
            moe_router_topk: pipelines[36],
            moe_group_tokens: pipelines[37],
            swiglu: pipelines[38],
            shared_expert_gate: pipelines[39],
            moe_combine: pipelines[40],
            modules,
            pipelines,
            coop_int8,
        })
    }

    pub fn record_fwht(&self, cmd: &mut CmdRecorder, src_addr: u64, dst_addr: u64, cols: u32, batch: u32) {
        assert!(cols > 0 && cols.is_power_of_two() && cols <= 8192);
        let push = FwhtPush { src_addr, dst_addr, cols, batch };
        cmd.dispatch(self.layout, self.fwht, as_bytes(&push), batch, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_quant_act(
        &self,
        cmd: &mut CmdRecorder,
        x_addr: u64,
        col_scale_addr: u64,
        q_out_addr: u64,
        sx_out_addr: u64,
        cols: u32,
        batch: u32,
        col_scale_stride: u32,
    ) {
        assert!(cols > 0 && cols.is_multiple_of(4));
        let push = RcQuantActPush {
            x_addr,
            col_scale_addr,
            q_out_addr,
            sx_out_addr,
            cols,
            batch,
            col_scale_stride,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.rc_quant_act, as_bytes(&push), batch, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_quant_act_experts(
        &self,
        cmd: &mut CmdRecorder,
        x_addr: u64,
        col_scale_addr: u64,
        exp_ids_addr: u64,
        tok_idx_addr: u64,
        count_addr: u64,
        q_out_addr: u64,
        sx_out_addr: u64,
        cols: u32,
        num_pairs: u32,
        k_exp: u32,
        mode: u32,
    ) {
        assert!(cols > 0 && cols.is_multiple_of(4));
        let push = RcQuantActExpertsPush {
            x_addr,
            col_scale_addr,
            exp_ids_addr,
            tok_idx_addr,
            count_addr,
            q_out_addr,
            sx_out_addr,
            cols,
            num_pairs,
            k_exp,
            mode,
        };
        cmd.dispatch(self.layout, self.rc_quant_act_experts, as_bytes(&push), num_pairs, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_matvec(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        rs_addr: u64,
        qx_addr: u64,
        sx_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
    ) {
        let push = RcMatvecPush { w_addr, rs_addr, qx_addr, sx_addr, out_addr, rows, cols };
        cmd.dispatch(self.layout, self.rc_matvec, as_bytes(&push), rows, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_matmat(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        rs_addr: u64,
        qx_addr: u64,
        sx_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        batch: u32,
    ) {
        if let (Some(coop_pipe), Some(cfg)) = (self.rc_matmat_coop, self.coop_int8)
            && batch >= 8
            && cols.is_multiple_of(cfg.k)
        {
            let push = RcMatmatCoopPush {
                w_addr,
                rs_addr,
                qx_addr,
                sx_addr,
                out_addr,
                tile_work_addr: 0,
                rows,
                cols,
                batch,
                _pad: 0,
            };
            cmd.dispatch(
                self.layout,
                coop_pipe,
                as_bytes(&push),
                rows.div_ceil(cfg.m),
                batch.div_ceil(cfg.n),
                1,
            );
            return;
        }
        let push = RcMatmatPush {
            w_addr,
            rs_addr,
            qx_addr,
            sx_addr,
            out_addr,
            rows,
            cols,
            batch,
            _pad: 0,
        };
        cmd.dispatch(
            self.layout,
            self.rc_matmat,
            as_bytes(&push),
            rows.div_ceil(16),
            batch.div_ceil(8),
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_expert_matvec(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        rs_addr: u64,
        topk_ids_addr: u64,
        qx_addr: u64,
        sx_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        k_exp: u32,
    ) {
        let push = RcExpertMatvecPush {
            w_addr,
            rs_addr,
            topk_ids_addr,
            qx_addr,
            sx_addr,
            out_addr,
            rows,
            cols,
            k_exp,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.rc_expert_matvec, as_bytes(&push), rows, k_exp, 1);
    }

    pub fn expert_tile_gx(&self, rows: u32, is_fwht_w8_rc: bool) -> u32 {
        if is_fwht_w8_rc
            && let Some(cfg) = self.coop_int8
        {
            return rows.div_ceil(cfg.m);
        }
        rows.div_ceil(16)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rc_expert_matmat_indirect(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        rs_addr: u64,
        tile_work_addr: u64,
        qx_addr: u64,
        sx_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        indirect_buf: vk::Buffer,
        indirect_offset: u64,
    ) {
        if let (Some(coop_pipe), Some(cfg)) = (self.rc_matmat_coop, self.coop_int8)
            && cols.is_multiple_of(cfg.k)
        {
            let push = RcMatmatCoopPush {
                w_addr,
                rs_addr,
                qx_addr,
                sx_addr,
                out_addr,
                tile_work_addr,
                rows,
                cols,
                batch: 0,
                _pad: 0,
            };
            cmd.dispatch_indirect(
                self.layout,
                coop_pipe,
                as_bytes(&push),
                indirect_buf,
                indirect_offset,
            );
            return;
        }
        let push = RcExpertMatmatPush {
            w_addr,
            rs_addr,
            tile_work_addr,
            qx_addr,
            sx_addr,
            out_addr,
            rows,
            cols,
        };
        cmd.dispatch_indirect(
            self.layout,
            self.rc_expert_matmat,
            as_bytes(&push),
            indirect_buf,
            indirect_offset,
        );
    }

    pub fn record_bf16_matvec(&self, cmd: &mut CmdRecorder, w_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32) {
        assert!(cols.is_multiple_of(2));
        let push = Bf16MatvecPush { w_addr, x_addr, out_addr, rows, cols };
        cmd.dispatch(self.layout, self.bf16_matvec, as_bytes(&push), rows, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_bf16_matmat(&self, cmd: &mut CmdRecorder, w_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32, batch: u32) {
        assert!(cols.is_multiple_of(2));
        let push = Bf16MatmatPush { w_addr, x_addr, out_addr, rows, cols, batch, _pad: 0 };
        cmd.dispatch(self.layout, self.bf16_matmat, as_bytes(&push), rows.div_ceil(16), batch.div_ceil(8), 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_bf16_expert_matvec(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        topk_ids_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        k_exp: u32,
        gather_input: bool,
    ) {
        assert!(cols.is_multiple_of(2));
        let push = Bf16ExpertMatvecPush {
            w_addr,
            topk_ids_addr,
            x_addr,
            out_addr,
            rows,
            cols,
            k_exp,
            gather_input: u32::from(gather_input),
        };
        cmd.dispatch(self.layout, self.bf16_expert_matvec, as_bytes(&push), rows, k_exp, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_bf16_expert_matmat_indirect(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        tile_work_addr: u64,
        tok_idx_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        indirect_buf: vk::Buffer,
        indirect_offset: u64,
    ) {
        assert!(cols.is_multiple_of(2));
        let push = Bf16ExpertMatmatPush {
            w_addr,
            tile_work_addr,
            tok_idx_addr,
            x_addr,
            out_addr,
            rows,
            cols,
        };
        cmd.dispatch_indirect(self.layout, self.bf16_expert_matmat, as_bytes(&push), indirect_buf, indirect_offset);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w4_matvec(&self, cmd: &mut CmdRecorder, scales_addr: u64, nibbles_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32) {
        assert!(cols.is_multiple_of(64));
        let push = SplitMatvecPush { scales_addr, data_addr: nibbles_addr, x_addr, out_addr, rows, cols };
        cmd.dispatch(self.layout, self.w4_matvec, as_bytes(&push), rows, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w4_matmat(&self, cmd: &mut CmdRecorder, scales_addr: u64, nibbles_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32, batch: u32) {
        assert!(cols.is_multiple_of(64));
        let push = SplitMatmatPush { scales_addr, data_addr: nibbles_addr, x_addr, out_addr, rows, cols, batch, _pad: 0 };
        cmd.dispatch(self.layout, self.w4_matmat, as_bytes(&push), rows.div_ceil(16), batch.div_ceil(8), 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w4_expert_matvec(
        &self,
        cmd: &mut CmdRecorder,
        scales_addr: u64,
        nibbles_addr: u64,
        topk_ids_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        k_exp: u32,
        gather_input: bool,
    ) {
        assert!(cols.is_multiple_of(64));
        let push = SplitExpertMatvecPush {
            scales_addr,
            data_addr: nibbles_addr,
            topk_ids_addr,
            x_addr,
            out_addr,
            rows,
            cols,
            k_exp,
            gather_input: u32::from(gather_input),
        };
        cmd.dispatch(self.layout, self.w4_expert_matvec, as_bytes(&push), rows, k_exp, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w4_expert_matmat_indirect(
        &self,
        cmd: &mut CmdRecorder,
        scales_addr: u64,
        nibbles_addr: u64,
        tile_work_addr: u64,
        tok_idx_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        indirect_buf: vk::Buffer,
        indirect_offset: u64,
    ) {
        assert!(cols.is_multiple_of(64));
        let push = SplitExpertMatmatPush {
            scales_addr,
            data_addr: nibbles_addr,
            tile_work_addr,
            tok_idx_addr,
            x_addr,
            out_addr,
            rows,
            cols,
        };
        cmd.dispatch_indirect(self.layout, self.w4_expert_matmat, as_bytes(&push), indirect_buf, indirect_offset);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w8_matvec(&self, cmd: &mut CmdRecorder, scales_addr: u64, weights_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32) {
        assert!(cols.is_multiple_of(64));
        let push = SplitMatvecPush { scales_addr, data_addr: weights_addr, x_addr, out_addr, rows, cols };
        cmd.dispatch(self.layout, self.w8_matvec, as_bytes(&push), rows, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w8_matmat(&self, cmd: &mut CmdRecorder, scales_addr: u64, weights_addr: u64, x_addr: u64, out_addr: u64, rows: u32, cols: u32, batch: u32) {
        assert!(cols.is_multiple_of(64));
        let push = SplitMatmatPush { scales_addr, data_addr: weights_addr, x_addr, out_addr, rows, cols, batch, _pad: 0 };
        cmd.dispatch(self.layout, self.w8_matmat, as_bytes(&push), rows.div_ceil(16), batch.div_ceil(8), 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w8_expert_matvec(
        &self,
        cmd: &mut CmdRecorder,
        scales_addr: u64,
        weights_addr: u64,
        topk_ids_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        k_exp: u32,
        gather_input: bool,
    ) {
        assert!(cols.is_multiple_of(64));
        let push = SplitExpertMatvecPush {
            scales_addr,
            data_addr: weights_addr,
            topk_ids_addr,
            x_addr,
            out_addr,
            rows,
            cols,
            k_exp,
            gather_input: u32::from(gather_input),
        };
        cmd.dispatch(self.layout, self.w8_expert_matvec, as_bytes(&push), rows, k_exp, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_w8_expert_matmat_indirect(
        &self,
        cmd: &mut CmdRecorder,
        scales_addr: u64,
        weights_addr: u64,
        tile_work_addr: u64,
        tok_idx_addr: u64,
        x_addr: u64,
        out_addr: u64,
        rows: u32,
        cols: u32,
        indirect_buf: vk::Buffer,
        indirect_offset: u64,
    ) {
        assert!(cols.is_multiple_of(64));
        let push = SplitExpertMatmatPush {
            scales_addr,
            data_addr: weights_addr,
            tile_work_addr,
            tok_idx_addr,
            x_addr,
            out_addr,
            rows,
            cols,
        };
        cmd.dispatch_indirect(self.layout, self.w8_expert_matmat, as_bytes(&push), indirect_buf, indirect_offset);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_embed_lookup(
        &self,
        cmd: &mut CmdRecorder,
        embed_addr: u64,
        token_ids_addr: u64,
        h_out_addr: u64,
        hidden: u32,
        hc_count: u32,
        batch: u32,
    ) {
        let push = EmbedLookupPush {
            embed_addr,
            token_ids_addr,
            h_out_addr,
            hidden,
            hc_count,
            batch,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.embed_lookup, as_bytes(&push), hidden.div_ceil(256), batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_rmsnorm_one_centered(
        &self,
        cmd: &mut CmdRecorder,
        x_addr: u64,
        w_addr: u64,
        out_addr: u64,
        g_len: u32,
        num_groups: u32,
        weight_groups: u32,
        eps: f32,
    ) {
        let push = RmsnormOneCenteredPush {
            x_addr,
            w_addr,
            out_addr,
            g_len,
            num_groups,
            weight_groups,
            eps,
        };
        cmd.dispatch(self.layout, self.rmsnorm_one_centered, as_bytes(&push), num_groups, 1, 1);
    }

    pub fn record_scale_silu(&self, cmd: &mut CmdRecorder, x_addr: u64, count: u32, scale: f32) {
        let push = ScaleSiluPush { x_addr, count, scale };
        cmd.dispatch(self.layout, self.scale_silu, as_bytes(&push), count.div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hc_inject_weights(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        norm_addr: u64,
        out_addr: u64,
        hc_count: u32,
        hc_hidden: u32,
        batch: u32,
        inv_hc: f32,
    ) {
        let push = HcInjectWeightsPush {
            w_addr,
            norm_addr,
            out_addr,
            hc_count,
            hc_hidden,
            batch,
            inv_hc,
        };
        cmd.dispatch(self.layout, self.hc_inject_weights, as_bytes(&push), hc_count, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hc_up_mix(
        &self,
        cmd: &mut CmdRecorder,
        up_addr: u64,
        norm_addr: u64,
        out_addr: u64,
        hidden: u32,
        hc_count: u32,
        batch: u32,
        inv_hc: f32,
    ) {
        let push = HcUpMixPush { up_addr, norm_addr, out_addr, hidden, hc_count, batch, inv_hc };
        cmd.dispatch(self.layout, self.hc_up_mix, as_bytes(&push), hidden.div_ceil(256), batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hc_inject_residual(
        &self,
        cmd: &mut CmdRecorder,
        h_addr: u64,
        sub_out_addr: u64,
        inject_w_addr: u64,
        next_norm_w_addr: u64,
        norm_out_addr: u64,
        hidden: u32,
        hc_count: u32,
        batch: u32,
        eps: f32,
    ) {
        let push = HcInjectResidualPush {
            h_addr,
            sub_out_addr,
            inject_w_addr,
            next_norm_w_addr,
            norm_out_addr,
            hidden,
            hc_count,
            batch,
            eps,
        };
        cmd.dispatch(self.layout, self.hc_inject_residual, as_bytes(&push), hc_count, batch, 1);
    }

    pub fn record_compact_rows(
        &self,
        cmd: &mut CmdRecorder,
        src_addr: u64,
        dst_addr: u64,
        src_idx_addr: u64,
        row_words: u32,
        num_rows: u32,
    ) {
        let push = CompactRowsPush { src_addr, dst_addr, src_idx_addr, row_words, num_rows };
        cmd.dispatch(self.layout, self.compact_rows, as_bytes(&push), row_words.div_ceil(256), num_rows, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_ple_gate_and_norm(
        &self,
        cmd: &mut CmdRecorder,
        key_raw_addr: u64,
        h_addr: u64,
        val_addr: u64,
        norm_key_addr: u64,
        norm_query_addr: u64,
        norm_conv_addr: u64,
        gated_out_addr: u64,
        conv_in_out_addr: u64,
        hidden: u32,
        hc_count: u32,
        batch: u32,
        eps: f32,
    ) {
        let push = PleGateAndNormPush {
            key_raw_addr,
            h_addr,
            val_addr,
            norm_key_addr,
            norm_query_addr,
            norm_conv_addr,
            gated_out_addr,
            conv_in_out_addr,
            hidden,
            hc_count,
            batch,
            eps,
        };
        cmd.dispatch(self.layout, self.ple_gate_and_norm, as_bytes(&push), hc_count, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_ple_conv1d_update(
        &self,
        cmd: &mut CmdRecorder,
        conv_in_addr: u64,
        gated_addr: u64,
        conv1d_t_addr: u64,
        h_addr: u64,
        slot_ranges_addr: u64,
        slot_ring_addrs_addr: u64,
        slot_ring_heads_addr: u64,
        hc_hidden: u32,
        k_size: u32,
        dilation: u32,
        state_len: u32,
        num_slots: u32,
    ) {
        let push = PleConv1dUpdatePush {
            conv_in_addr,
            gated_addr,
            conv1d_t_addr,
            h_addr,
            slot_ranges_addr,
            slot_ring_addrs_addr,
            slot_ring_heads_addr,
            hc_hidden,
            k_size,
            dilation,
            state_len,
            num_slots,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.ple_conv1d_update, as_bytes(&push), hc_hidden.div_ceil(256), num_slots, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_gdn_conv1d_silu(
        &self,
        cmd: &mut CmdRecorder,
        qkv_addr: u64,
        conv1d_soa_addr: u64,
        slot_ranges_addr: u64,
        slot_state_addrs_addr: u64,
        conv_dim: u32,
        k_size: u32,
        num_slots: u32,
    ) {
        let push = GdnConv1dSiluPush {
            qkv_addr,
            conv1d_soa_addr,
            slot_ranges_addr,
            slot_state_addrs_addr,
            conv_dim,
            k_size,
            num_slots,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.gdn_conv1d_silu, as_bytes(&push), conv_dim.div_ceil(256), num_slots, 1);
    }

    pub fn record_gdn_l2norm_qk(
        &self,
        cmd: &mut CmdRecorder,
        qkv_addr: u64,
        conv_dim: u32,
        n_kh: u32,
        k_head_dim: u32,
        batch: u32,
    ) {
        let push = GdnL2normQkPush { qkv_addr, conv_dim, n_kh, k_head_dim, batch };
        cmd.dispatch(self.layout, self.gdn_l2norm_qk, as_bytes(&push), n_kh, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_gdn_recurrence_and_norm(
        &self,
        cmd: &mut CmdRecorder,
        qkv_addr: u64,
        z_addr: u64,
        b_addr: u64,
        a_addr: u64,
        neg_exp_a_addr: u64,
        dt_bias_addr: u64,
        norm_w_addr: u64,
        out_addr: u64,
        slot_ranges_addr: u64,
        slot_rec_addrs_addr: u64,
        n_kh: u32,
        nv: u32,
        k_head_dim: u32,
        v_head_dim: u32,
        conv_dim: u32,
        num_slots: u32,
        gate_act: u32,
        eps: f32,
    ) {
        let push = GdnRecurrencePush {
            qkv_addr,
            z_addr,
            b_addr,
            a_addr,
            neg_exp_a_addr,
            dt_bias_addr,
            norm_w_addr,
            out_addr,
            slot_ranges_addr,
            slot_rec_addrs_addr,
            n_kh,
            nv,
            k_head_dim,
            v_head_dim,
            conv_dim,
            num_slots,
            gate_act,
            eps,
        };
        cmd.dispatch(self.layout, self.gdn_recurrence_and_norm, as_bytes(&push), nv, num_slots, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_qsa_prep_qkv(
        &self,
        cmd: &mut CmdRecorder,
        qg_addr: u64,
        k_addr: u64,
        v_addr: u64,
        iqk_addr: u64,
        q_norm_addr: u64,
        k_norm_addr: u64,
        iq_norm_addr: u64,
        rope_inv_freq_addr: u64,
        token_pos_addr: u64,
        token_slot_addr: u64,
        slot_k_pt_addrs_addr: u64,
        slot_v_pt_addrs_addr: u64,
        q_out_addr: u64,
        gate_out_addr: u64,
        iq_out_addr: u64,
        meta_addr: u64,
        total_hw: u32,
        batch: u32,
    ) {
        let push = QsaPrepQkvPush {
            qg_addr,
            k_addr,
            v_addr,
            iqk_addr,
            q_norm_addr,
            k_norm_addr,
            iq_norm_addr,
            rope_inv_freq_addr,
            token_pos_addr,
            token_slot_addr,
            slot_k_pt_addrs_addr,
            slot_v_pt_addrs_addr,
            q_out_addr,
            gate_out_addr,
            iq_out_addr,
            meta_addr,
        };
        cmd.dispatch(self.layout, self.qsa_prep_qkv, as_bytes(&push), total_hw, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_qsa_indexer_update(
        &self,
        cmd: &mut CmdRecorder,
        iqk_addr: u64,
        index_k_norm_addr: u64,
        rope_inv_freq_addr: u64,
        slot_ranges_addr: u64,
        slot_meta_addr: u64,
        slot_tail_addrs_addr: u64,
        slot_comp_addrs_addr: u64,
        i_nq: u32,
        i_hd: u32,
        compress_ratio: u32,
        rope_half: u32,
        num_slots: u32,
        eps: f32,
    ) {
        let push = QsaIndexerUpdatePush {
            iqk_addr,
            index_k_norm_addr,
            rope_inv_freq_addr,
            slot_ranges_addr,
            slot_meta_addr,
            slot_tail_addrs_addr,
            slot_comp_addrs_addr,
            i_nq,
            i_hd,
            compress_ratio,
            rope_half,
            num_slots,
            eps,
        };
        cmd.dispatch(self.layout, self.qsa_indexer_update, as_bytes(&push), num_slots, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_qsa_indexer_score(
        &self,
        cmd: &mut CmdRecorder,
        iq_addr: u64,
        token_slot_addr: u64,
        token_pos_addr: u64,
        slot_comp_addrs_addr: u64,
        scores_out_addr: u64,
        i_nq: u32,
        i_hd: u32,
        compress_ratio: u32,
        group_budget: u32,
        max_groups: u32,
        batch: u32,
    ) {
        let push = QsaIndexerScorePush {
            iq_addr,
            token_slot_addr,
            token_pos_addr,
            slot_comp_addrs_addr,
            scores_out_addr,
            i_nq,
            i_hd,
            compress_ratio,
            group_budget,
            max_groups,
            batch,
        };
        cmd.dispatch(self.layout, self.qsa_indexer_score, as_bytes(&push), max_groups, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_qsa_indexer_topk(
        &self,
        cmd: &mut CmdRecorder,
        scores_addr: u64,
        token_pos_addr: u64,
        sel_groups_out_addr: u64,
        compress_ratio: u32,
        group_budget: u32,
        max_groups: u32,
        batch: u32,
    ) {
        let push = QsaIndexerTopkPush {
            scores_addr,
            token_pos_addr,
            sel_groups_out_addr,
            compress_ratio,
            group_budget,
            max_groups,
            batch,
        };
        cmd.dispatch(self.layout, self.qsa_indexer_topk, as_bytes(&push), batch, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_qsa_attn(
        &self,
        cmd: &mut CmdRecorder,
        q_addr: u64,
        gate_addr: u64,
        sel_groups_addr: u64,
        token_pos_addr: u64,
        token_slot_addr: u64,
        slot_k_pt_addrs_addr: u64,
        slot_v_pt_addrs_addr: u64,
        out_addr: u64,
        n_q: u32,
        n_kv: u32,
        head_dim: u32,
        compress_ratio: u32,
        group_budget: u32,
        batch: u32,
    ) {
        let push = QsaAttnPush {
            q_addr,
            gate_addr,
            sel_groups_addr,
            token_pos_addr,
            token_slot_addr,
            slot_k_pt_addrs_addr,
            slot_v_pt_addrs_addr,
            out_addr,
            n_q,
            n_kv,
            head_dim,
            compress_ratio,
            group_budget,
            batch,
        };
        cmd.dispatch(self.layout, self.qsa_attn, as_bytes(&push), n_q, batch, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_router_topk(
        &self,
        cmd: &mut CmdRecorder,
        router_addr: u64,
        routing_cfg_addr: u64,
        topk_ids_out_addr: u64,
        topk_w_out_addr: u64,
        num_experts: u32,
        k_exp: u32,
        norm_topk_prob: bool,
        batch: u32,
    ) {
        let push = MoeRouterTopkPush {
            router_addr,
            routing_cfg_addr,
            topk_ids_out_addr,
            topk_w_out_addr,
            num_experts,
            k_exp,
            norm_topk_prob: u32::from(norm_topk_prob),
            batch,
        };
        cmd.dispatch(self.layout, self.moe_router_topk, as_bytes(&push), batch, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_group_tokens(
        &self,
        cmd: &mut CmdRecorder,
        topk_ids_addr: u64,
        sorted_tok_addr: u64,
        sorted_exp_addr: u64,
        pair_to_sorted_addr: u64,
        tile_work_addr: u64,
        total_active_addr: u64,
        indirect_gu_addr: u64,
        indirect_dn_addr: u64,
        num_experts: u32,
        total_pairs: u32,
        k_exp: u32,
        gu_gx: u32,
        dn_gx: u32,
    ) {
        let push = MoeGroupTokensPush {
            topk_ids_addr,
            sorted_tok_addr,
            sorted_exp_addr,
            pair_to_sorted_addr,
            tile_work_addr,
            total_active_addr,
            indirect_gu_addr,
            indirect_dn_addr,
            num_experts,
            total_pairs,
            k_exp,
            gu_gx,
            dn_gx,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.moe_group_tokens, as_bytes(&push), 1, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_swiglu(
        &self,
        cmd: &mut CmdRecorder,
        gate_addr: u64,
        up_addr: u64,
        count_addr: u64,
        out_addr: u64,
        dim: u32,
        num_rows: u32,
    ) {
        let push = SwigluPush { gate_addr, up_addr, count_addr, out_addr, dim, num_rows };
        cmd.dispatch(self.layout, self.swiglu, as_bytes(&push), dim.div_ceil(256), num_rows, 1);
    }

    pub fn record_shared_expert_gate(
        &self,
        cmd: &mut CmdRecorder,
        w_addr: u64,
        x_addr: u64,
        out_addr: u64,
        hidden: u32,
        batch: u32,
    ) {
        let push = SharedExpertGatePush { w_addr, x_addr, out_addr, hidden, batch };
        cmd.dispatch(self.layout, self.shared_expert_gate, as_bytes(&push), batch, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_combine(
        &self,
        cmd: &mut CmdRecorder,
        sh_out_addr: u64,
        sh_scale_addr: u64,
        exp_out_addr: u64,
        topk_w_addr: u64,
        pair_to_sorted_addr: u64,
        sub_out_addr: u64,
        hidden: u32,
        k_exp: u32,
        batch: u32,
    ) {
        let push = MoeCombinePush {
            sh_out_addr,
            sh_scale_addr,
            exp_out_addr,
            topk_w_addr,
            pair_to_sorted_addr,
            sub_out_addr,
            hidden,
            k_exp,
            batch,
            _pad: 0,
        };
        cmd.dispatch(self.layout, self.moe_combine, as_bytes(&push), hidden.div_ceil(256), batch, 1);
    }
}

impl Drop for VulkanPipelines {
    fn drop(&mut self) {
        let dev = self.ctx.device();
        unsafe {
            let _ = dev.device_wait_idle();
            for p in self.pipelines.drain(..) {
                dev.destroy_pipeline(p, None);
            }
            for m in self.modules.drain(..) {
                dev.destroy_shader_module(m, None);
            }
            dev.destroy_pipeline_layout(self.layout, None);
        }
    }
}
