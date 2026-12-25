use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use droska_infer::autograd::{
    BackboneLoraConfig, BackboneLoraOptimizer, LayerAttnLora, Qwen4BackboneLora,
    expert_transpose_add, forward_hidden_at_positions_with_backbone_lora_into,
    forward_logits_batch_with_backbone_lora, forward_multi_slot_with_backbone_lora_into,
    linear_transpose_add, opd_accumulate_backbone_lora,
};
use droska_infer::lora::{LoraConfig, Qwen4LoraAdapter};
use droska_infer::merge::{MergeOutputFormat, merge_adapter_into_checkpoint};
use droska_infer::model::{Qwen4Model, SlotForwardItem};
use droska_infer::opd::{
    OpdLossMode, OpdTarget, ScoredOpdRollout, TokenTeacherScore, extract_topk_teacher_targets,
    opd_scalar_rkl_step_into, opd_topk_hybrid_kl_step_into, resolve_opd_target,
};
use droska_infer::ops::f32_to_bf16;
use droska_infer::quant::{
    ExpertWeight, FWHT_REG_D4_BLOCK_BYTES, FWHT_REG_D4_SUPER_BLOCK, FWHT_W4_BLOCK_BYTES,
    FWHT_W4_GROUP, FwhtRegD4Codebook, LinearWeight, W8_GROUP, fwht_f32, fwht_reg_d4_row_bytes,
    fwht_w4_row_bytes, has_avx512_vnni, matvec_w8_g64, matvec_w8_g64_seq, w8_row_bytes,
};
use droska_infer::safetensors::SafetensorsStore;
use droska_infer::train::LoraLinear;

fn make_temp_dir(label: &str) -> PathBuf {
    let mut rnd = [0u8; 4];
    getrandom::fill(&mut rnd).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "droska_opd_autograd_{label}_{}",
        u32::from_le_bytes(rnd)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        (((self.next_u64() & 0xFFFF) as f32) / 65535.0 - 0.5) * 2.0 * scale
    }
}

struct TensorBuilder {
    tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
        }
    }

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64, scale: f32) {
        let numel: usize = shape.iter().product();
        let mut rng = Rng::new(seed);
        let mut bytes = Vec::with_capacity(numel * 2);
        for _ in 0..numel {
            bytes.extend_from_slice(&f32_to_bf16(rng.next_f32(scale)).to_le_bytes());
        }
        self.tensors.insert(name.into(), ("BF16", shape, bytes));
    }

    fn add_w8_g64(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64, scale: f32) {
        let cols = *shape.last().unwrap();
        assert!(cols.is_multiple_of(W8_GROUP));
        let outer: usize = shape[..shape.len() - 1].iter().product();
        let n_groups = cols / W8_GROUP;
        let rb = w8_row_bytes(cols);
        let mut rng = Rng::new(seed);
        let mut bytes = Vec::with_capacity(outer * rb);
        for _ in 0..outer {
            for _ in 0..n_groups {
                let grp_scale = f32_to_bf16(scale / 127.0);
                bytes.extend_from_slice(&grp_scale.to_le_bytes());
                for _ in 0..W8_GROUP {
                    let q = ((rng.next_u64() % 201) as i32 - 100) as i8;
                    bytes.push(q as u8);
                }
            }
        }
        let mut stored_shape = shape;
        *stored_shape.last_mut().unwrap() = rb;
        self.tensors.insert(name.into(), ("U8", stored_shape, bytes));
    }

    fn add_i64(&mut self, name: impl Into<String>, data: &[i64]) {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .insert(name.into(), ("I64", vec![data.len()], bytes));
    }

    fn add_i8(&mut self, name: impl Into<String>, shape: Vec<usize>, data: &[i8]) {
        let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        self.tensors.insert(name.into(), ("I8", shape, bytes));
    }

    fn add_u8(&mut self, name: impl Into<String>, shape: Vec<usize>, bytes: Vec<u8>) {
        self.tensors.insert(name.into(), ("U8", shape, bytes));
    }

    fn write(self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blobs = Vec::new();
        for (name, (dtype, shape, data)) in self.tensors {
            let end = offset + data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
            blobs.extend_from_slice(&data);
        }
        let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + blobs.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&blobs);
        fs::write(path, file_bytes).unwrap();
    }
}

fn build_synth_qwen4(dir: &Path, use_w8: bool, dropped_attn_layers: &[usize]) {
    let vocab = 32usize;
    let hidden = if use_w8 { 64 } else { 8 };
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = if use_w8 { 64 } else { 4 };
    let n_layers = 4usize;

    let l_conv_k = 4usize;
    let l_nk = 2usize;
    let l_nv = 4usize;
    let l_dk = if use_w8 { 16 } else { 4 };
    let l_dv = if use_w8 { 16 } else { 4 };
    let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
    let val_dim = l_nv * l_dv;

    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = if use_w8 { 16 } else { 8 };
    let o_in = n_q * hd;
    let q_out = o_in * 2;
    let kv_out = n_kv * hd;
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = if use_w8 { 8 } else { 4 };
    let i_qk_out = (i_nq + i_kv) * i_hd;

    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = if use_w8 { 64 } else { 6 };
    let i_sh = if use_w8 { 64 } else { 6 };
    let ple_dim = 8usize;

    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "dropped_attn_layers": dropped_attn_layers,
            "rms_norm_eps": 1e-5,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 2,
            "eos_token_id": vocab - 1,
            "linear_conv_kernel_dim": l_conv_k,
            "linear_key_head_dim": l_dk,
            "linear_value_head_dim": l_dv,
            "linear_num_key_heads": l_nk,
            "linear_num_value_heads": l_nv,
            "output_gate_type": "sigmoid",
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": i_nq,
            "indexer_kv_heads": i_kv,
            "indexer_head_dim": i_hd,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 100u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };
    let w_scale = if use_w8 { 0.08 } else { 0.25 };

    let add_lin = |tb: &mut TensorBuilder, name: String, rows: usize, cols: usize, s: u64| {
        if use_w8 {
            tb.add_w8_g64(format!("{name}.w8_g64"), vec![rows, cols], s, w_scale);
        } else {
            tb.add_bf16(name, vec![rows, cols], s, w_scale);
        }
    };
    let add_exp =
        |tb: &mut TensorBuilder, name: String, ne: usize, rows: usize, cols: usize, s: u64| {
            if use_w8 {
                tb.add_w8_g64(format!("{name}.w8_g64"), vec![ne, rows, cols], s, w_scale);
            } else {
                tb.add_bf16(name, vec![ne, rows, cols], s, w_scale);
            }
        };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed(), 0.3);
    add_lin(&mut tb, "lm_head.weight".into(), vocab, hidden, next_seed());

    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed(), 0.2);
    add_lin(
        &mut tb,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        hc_lowrank,
        hc_hidden,
        next_seed(),
    );
    add_lin(
        &mut tb,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        hc_hidden,
        hc_lowrank,
        next_seed(),
    );

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let is_dropped = dropped_attn_layers.contains(&l);

        if l == 1 {
            tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, ple_dim], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, ple_dim], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed(), 0.2);
            tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &[7, 11, 13, 17]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &[0, 7, 18, 31]);
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
                vec![24, 2],
                next_seed(),
                0.3,
            );
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"),
                vec![24, 2],
                next_seed(),
                0.3,
            );
        }

        if !is_dropped {
            tb.add_bf16(format!("{lp}.attn_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed(), 0.2);
            add_lin(
                &mut tb,
                format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
                hc_lowrank,
                hc_hidden,
                next_seed(),
            );
            add_lin(
                &mut tb,
                format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
                hc_hidden,
                hc_lowrank,
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.attn_hyper_connection.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
                0.2,
            );

            if l < 3 {
                add_lin(&mut tb, format!("{lp}.linear_attn.in_proj_qkv.weight"), conv_dim, hidden, next_seed());
                add_lin(&mut tb, format!("{lp}.linear_attn.in_proj_z.weight"), val_dim, hidden, next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed(), 0.2);
                add_lin(&mut tb, format!("{lp}.linear_attn.out_proj.weight"), hidden, val_dim, next_seed());
            } else {
                add_lin(&mut tb, format!("{lp}.self_attn.q_proj.weight"), q_out, hidden, next_seed());
                add_lin(&mut tb, format!("{lp}.self_attn.k_proj.weight"), kv_out, hidden, next_seed());
                add_lin(&mut tb, format!("{lp}.self_attn.v_proj.weight"), kv_out, hidden, next_seed());
                add_lin(&mut tb, format!("{lp}.self_attn.o_proj.weight"), hidden, o_in, next_seed());
                tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![i_qk_out, hidden], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed(), 0.2);
                tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed(), 0.2);
            }
        }

        tb.add_bf16(format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed(), 0.2);
        add_lin(
            &mut tb,
            format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            hc_lowrank,
            hc_hidden,
            next_seed(),
        );
        add_lin(
            &mut tb,
            format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            hc_hidden,
            hc_lowrank,
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            vec![hc_count, hc_hidden],
            next_seed(),
            0.2,
        );

        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed(), 0.3);
        add_exp(&mut tb, format!("{lp}.mlp.experts.gate_up_proj"), n_exp, 2 * i_moe, hidden, next_seed());
        add_exp(&mut tb, format!("{lp}.mlp.experts.down_proj"), n_exp, hidden, i_moe, next_seed());
        add_lin(&mut tb, format!("{lp}.mlp.shared_expert.gate_proj.weight"), i_sh, hidden, next_seed());
        add_lin(&mut tb, format!("{lp}.mlp.shared_expert.up_proj.weight"), i_sh, hidden, next_seed());
        add_lin(&mut tb, format!("{lp}.mlp.shared_expert.down_proj.weight"), hidden, i_sh, next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed(), 0.2);
    }

    tb.write(&dir.join("model.safetensors"));
}

fn randomize_lora_b(adapter: &mut Qwen4BackboneLora, seed: u64, scale: f32) {
    let mut rng = Rng::new(seed);
    for m in adapter.collect_mut() {
        for v in &mut m.b {
            *v = rng.next_f32(scale);
        }
    }
}

fn build_teacher_targets_from_model(
    model: &Qwen4Model,
    token_ids: &[u32],
    score_positions: &[usize],
    k: usize,
) -> Vec<OpdTarget> {
    let vocab = model.config.lm_head_vocab_size;
    let mut cache = model.new_cache();
    let mut logits = vec![0.0_f32; token_ids.len() * vocab];
    model.forward_logits_batch_into(&mut cache, token_ids, &mut logits);

    score_positions
        .iter()
        .map(|&pos| {
            let row = &logits[pos * vocab..(pos + 1) * vocab];
            let target_tok = token_ids[pos + 1] as usize;
            let (log_z, log_tail_z, top_k_ids, top_k_logits) = extract_topk_teacher_targets(row, k);
            let target_logprob = (row[target_tok] as f64 - log_z) as f32;
            OpdTarget {
                position: pos,
                target_token: target_tok,
                target_logprob,
                log_z,
                log_tail_z,
                top_k_ids: top_k_ids.into_iter().map(|id| id as usize).collect(),
                top_k_logits,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn check_lora_fd(
    model: &Qwen4Model,
    adapter: &mut Qwen4BackboneLora,
    token_ids: &[u32],
    targets: &[OpdTarget],
    mode: OpdLossMode,
    label: &str,
    accessor: fn(&mut Qwen4BackboneLora) -> &mut LoraLinear,
    a_idx: usize,
    b_idx: usize,
) {
    let scale = (targets.len() as f32).recip();
    adapter.zero_grad();
    let _ = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, scale);
    let m = accessor(adapter);
    let g_a = m.grad_a[a_idx];
    let g_b = m.grad_b[b_idx];

    let eps = 2e-3_f32;
    let orig_a = accessor(adapter).a[a_idx];
    accessor(adapter).a[a_idx] = orig_a + eps;
    let fp_a = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, 0.0) * scale;
    accessor(adapter).a[a_idx] = orig_a - eps;
    let fm_a = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, 0.0) * scale;
    accessor(adapter).a[a_idx] = orig_a;
    let num_a = (fp_a - fm_a) / (2.0 * eps);

    let orig_b = accessor(adapter).b[b_idx];
    accessor(adapter).b[b_idx] = orig_b + eps;
    let fp_b = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, 0.0) * scale;
    accessor(adapter).b[b_idx] = orig_b - eps;
    let fm_b = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, 0.0) * scale;
    accessor(adapter).b[b_idx] = orig_b;
    let num_b = (fp_b - fm_b) / (2.0 * eps);

    assert!(
        (g_a - num_a).abs() < 1e-3,
        "{label} A[{a_idx}]: analytic={g_a} numeric={num_a} diff={}",
        (g_a - num_a).abs()
    );
    assert!(
        (g_b - num_b).abs() < 1e-3,
        "{label} B[{b_idx}]: analytic={g_b} numeric={num_b} diff={}",
        (g_b - num_b).abs()
    );
}

#[test]
fn transpose_matmuls_satisfy_adjoint_identity_for_all_four_weight_formats() {
    let dir = make_temp_dir("transpose_all_4");
    let rows = 8usize;
    let cols = FWHT_REG_D4_SUPER_BLOCK; // 256: valid for BF16, W8G64, FwhtW4G64, FwhtRegD4G32
    let n_exp = 2usize;

    let mut rng = Rng::new(777);
    let mut tb = TensorBuilder::new();
    tb.add_bf16("bf16", vec![rows, cols], 11, 0.25);
    tb.add_w8_g64("w8", vec![rows, cols], 12, 0.25);
    tb.add_bf16("exp_bf16", vec![n_exp, rows, cols], 13, 0.25);
    tb.add_w8_g64("exp_w8", vec![n_exp, rows, cols], 14, 0.25);

    let w4_rb = fwht_w4_row_bytes(cols);
    let mut w4_bytes = vec![0u8; rows * w4_rb];
    for r in 0..rows {
        for g in 0..(cols / FWHT_W4_GROUP) {
            let off = r * w4_rb + g * FWHT_W4_BLOCK_BYTES;
            let sc = f32_to_bf16(0.05).to_le_bytes();
            w4_bytes[off] = sc[0];
            w4_bytes[off + 1] = sc[1];
            for j in 0..32 {
                w4_bytes[off + 2 + j] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    tb.add_u8("w4", vec![rows, w4_rb], w4_bytes.clone());
    let mut exp_w4 = w4_bytes.clone();
    exp_w4.extend_from_slice(&w4_bytes);
    tb.add_u8("exp_w4", vec![n_exp, rows, w4_rb], exp_w4);

    let mut c_i8 = vec![0i8; 128 * 4];
    for v in &mut c_i8 {
        *v = ((rng.next_u64() % 17) as i32 - 8) as i8;
    }
    tb.add_i8("cb", vec![128, 4], &c_i8);
    let reg_rb = fwht_reg_d4_row_bytes(cols);
    let mut reg_bytes = vec![0u8; rows * reg_rb];
    for r in 0..rows {
        for sb in 0..(cols / FWHT_REG_D4_SUPER_BLOCK) {
            let off = r * reg_rb + sb * FWHT_REG_D4_BLOCK_BYTES;
            let sc = f32_to_bf16(0.25).to_le_bytes();
            reg_bytes[off] = sc[0];
            reg_bytes[off + 1] = sc[1];
            let sub_bits: u64 = 0x15_2A_0F_31_18_25;
            reg_bytes[off + 2..off + 8].copy_from_slice(&sub_bits.to_le_bytes()[..6]);
            for j in 0..64 {
                reg_bytes[off + 8 + j] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    tb.add_u8("reg", vec![rows, reg_rb], reg_bytes.clone());
    let mut exp_reg = reg_bytes.clone();
    exp_reg.extend_from_slice(&reg_bytes);
    tb.add_u8("exp_reg", vec![n_exp, rows, reg_rb], exp_reg);
    tb.write(&dir.join("model.safetensors"));

    let store = SafetensorsStore::open(&dir, |_| true).unwrap();
    let cb = std::sync::Arc::new(FwhtRegD4Codebook::from_i8(&c_i8, 0.5).unwrap());

    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32(1.0)).collect();
    let mut x_rot = vec![0.0_f32; cols];
    fwht_f32(&x, &mut x_rot);
    let y: Vec<f32> = (0..rows).map(|_| rng.next_f32(1.0)).collect();

    let w8_raw = store.u8_tensor("w8", &[rows, w8_row_bytes(cols)]).unwrap();
    let w8_no_r16 = LinearWeight::W8G64 {
        data: w8_raw.clone(),
        rows,
        cols,
    };
    let w8_with_r16 = LinearWeight::from_w8_g64(w8_raw, rows, cols);
    let lin_cases: Vec<(&str, LinearWeight)> = vec![
        ("bf16", LinearWeight::Bf16(store.bf16_tensor("bf16", &[rows, cols]).unwrap())),
        ("w8_no_r16", w8_no_r16),
        ("w8_with_r16", w8_with_r16),
        (
            "fwht_w4",
            LinearWeight::FwhtW4G64 {
                data: store.u8_tensor("w4", &[rows, w4_rb]).unwrap(),
                rows,
                cols,
            },
        ),
        (
            "fwht_reg_d4",
            LinearWeight::FwhtRegD4G32 {
                data: store.u8_tensor("reg", &[rows, reg_rb]).unwrap(),
                rows,
                cols,
                codebook: cb.clone(),
            },
        ),
    ];

    for (name, lw) in lin_cases {
        let mut out = vec![0.0_f32; rows];
        match &lw {
            LinearWeight::W8R16 { r16, rows, cols } => {
                let mut row_buf = vec![0.0_f32; *cols];
                for (r, slot) in out.iter_mut().enumerate().take(*rows) {
                    r16.decode_row(0, r, *cols, &mut row_buf);
                    *slot = row_buf.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                }
            }
            LinearWeight::W8G64 { data, rows, cols } => {
                matvec_w8_g64(data.bytes(), *rows, *cols, &x, &mut out);
            }
            _ if lw.is_fwht() => lw.matvec(&x_rot, &mut out),
            _ => lw.matvec(&x, &mut out),
        }
        let mut d_x = vec![0.0_f32; cols];
        linear_transpose_add(&lw, &y, &mut d_x);
        let lhs: f32 = y.iter().zip(&out).map(|(&a, &b)| a * b).sum();
        let rhs: f32 = d_x.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-4, "linear {name}: lhs={lhs} rhs={rhs}");
    }

    let ew8_raw = store
        .u8_tensor("exp_w8", &[n_exp, rows, w8_row_bytes(cols)])
        .unwrap();
    let exp_cases: Vec<(&str, ExpertWeight)> = vec![
        ("bf16", ExpertWeight::Bf16(store.bf16_tensor("exp_bf16", &[n_exp, rows, cols]).unwrap())),
        (
            "w8_no_r16",
            ExpertWeight::W8G64 {
                data: ew8_raw.clone(),
                num_experts: n_exp,
                rows,
                cols,
            },
        ),
        ("w8_with_r16", ExpertWeight::from_w8_g64(ew8_raw, n_exp, rows, cols)),
        (
            "fwht_w4",
            ExpertWeight::FwhtW4G64 {
                data: store.u8_tensor("exp_w4", &[n_exp, rows, w4_rb]).unwrap(),
                num_experts: n_exp,
                rows,
                cols,
            },
        ),
        (
            "fwht_reg_d4",
            ExpertWeight::FwhtRegD4G32 {
                data: store.u8_tensor("exp_reg", &[n_exp, rows, reg_rb]).unwrap(),
                num_experts: n_exp,
                rows,
                cols,
                codebook: cb,
            },
        ),
    ];

    for (name, ew) in exp_cases {
        let mut out = vec![0.0_f32; rows];
        match &ew {
            ExpertWeight::W8R16 { r16, rows, cols, .. } => {
                let mut row_buf = vec![0.0_f32; *cols];
                for (r, slot) in out.iter_mut().enumerate().take(*rows) {
                    r16.decode_row(1, r, *cols, &mut row_buf);
                    *slot = row_buf.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                }
            }
            ExpertWeight::W8G64 { data, rows, cols, .. } => {
                let rb = w8_row_bytes(*cols);
                matvec_w8_g64_seq(data.slice_bytes(rows * rb, rows * rb), *rows, *cols, &x, &mut out);
            }
            _ if ew.is_fwht() => ew.matvec_expert_seq(1, &x_rot, &mut out),
            _ => ew.matvec_expert_seq(1, &x, &mut out),
        }
        let mut d_x = vec![0.0_f32; cols];
        expert_transpose_add(&ew, 1, &y, &mut d_x);
        let lhs: f32 = y.iter().zip(&out).map(|(&a, &b)| a * b).sum();
        let rhs: f32 = d_x.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-4, "expert {name}: lhs={lhs} rhs={rhs}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn zero_lora_forward_matches_model_forward_logits_batch_into() {
    let cases: &[(&str, bool, &[usize])] = &[
        ("bf16_full", false, &[]),
        ("bf16_dropped", false, &[0, 3]),
        ("w8_full", true, &[]),
    ];
    let tokens = [3u32, 7, 1, 12, 5, 9];
    for &(label, use_w8, dropped) in cases {
        let dir = make_temp_dir(&format!("parity_{label}"));
        build_synth_qwen4(&dir, use_w8, dropped);
        let model = Qwen4Model::load(&dir).unwrap();
        let adapter = Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: 4,
                alpha: 8.0,
                seed: 9,
                include_routed_experts: true,
            },
        );
        let vocab = model.config.lm_head_vocab_size;
        let mut cache = model.new_cache();
        let mut ref_logits = vec![0.0_f32; tokens.len() * vocab];
        model.forward_logits_batch_into(&mut cache, &tokens, &mut ref_logits);

        let mut got_logits = vec![0.0_f32; tokens.len() * vocab];
        forward_logits_batch_with_backbone_lora(&model, &adapter, &tokens, &mut got_logits);

        let max_diff = ref_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-4, "{label}: max_diff={max_diff}");
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn finite_difference_gradients_match_every_lora_target_on_bf16_and_w8_and_dropped() {
    let tokens = [2u32, 5, 11, 4, 8, 13, 6];
    let score_positions = [1usize, 3, 5];
    let mode = OpdLossMode::TopKHybridKl {
        fkl_weight: 0.5,
        temperature: 1.1,
    };

    for &(label, use_w8, dropped) in &[
        ("bf16_full", false, &[][..]),
        ("bf16_dropped", false, &[0usize, 3][..]),
        ("w8_full", true, &[][..]),
    ] {
        let dir = make_temp_dir(&format!("fd_{label}"));
        build_synth_qwen4(&dir, use_w8, dropped);
        let model = Qwen4Model::load(&dir).unwrap();
        let mut adapter = Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 21,
                include_routed_experts: true,
            },
        );
        randomize_lora_b(&mut adapter, 33, 0.08);
        let targets = build_teacher_targets_from_model(&model, &tokens, &score_positions, 4);

        // Pick one routed expert that is definitely selected on at least one token (compute once).
        let mut active_exp = 0usize;
        for e in 0..model.config.num_experts {
            adapter.zero_grad();
            let _ = opd_accumulate_backbone_lora(&model, &mut adapter, &tokens, &targets, mode, 1.0);
            if adapter.layers[0].moe.experts_gate_up.as_ref().unwrap()[e]
                .grad_b
                .iter()
                .any(|&g| g.abs() > 1e-6)
            {
                active_exp = e;
                break;
            }
        }

        // Check every LoRA target block!
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/lm_head"), |a| &mut a.lm_head, 1, 3);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/final_hc.down"), |a| &mut a.final_hc.down, 2, 1);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/final_hc.up"), |a| &mut a.final_hc.up, 1, 2);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.mlp_hc.down"), |a| &mut a.layers[0].mlp_hc.down, 1, 0);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.mlp_hc.up"), |a| &mut a.layers[0].mlp_hc.up, 0, 3);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.moe.gate"), |a| &mut a.layers[0].moe.gate, 1, 2);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.moe.shared_gate"), |a| &mut a.layers[0].moe.shared_gate, 2, 1);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.moe.shared_up"), |a| &mut a.layers[0].moe.shared_up, 0, 2);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l0.moe.shared_down"), |a| &mut a.layers[0].moe.shared_down, 1, 1);

        // Routed expert check for active_exp
        let scale = (targets.len() as f32).recip();
        adapter.zero_grad();
        let _ = opd_accumulate_backbone_lora(&model, &mut adapter, &tokens, &targets, mode, scale);
        for (which, idx_a, idx_b) in [("gu", 1usize, 2usize), ("dn", 0usize, 1usize)] {
            let (ga, gb) = if which == "gu" {
                let m = &adapter.layers[0].moe.experts_gate_up.as_ref().unwrap()[active_exp];
                (m.grad_a[idx_a], m.grad_b[idx_b])
            } else {
                let m = &adapter.layers[0].moe.experts_down.as_ref().unwrap()[active_exp];
                (m.grad_a[idx_a], m.grad_b[idx_b])
            };
            let eps = 2e-3_f32;
            let eval_pert = |adapter: &mut Qwen4BackboneLora, is_a: bool, delta: f32| -> f32 {
                let m = if which == "gu" {
                    &mut adapter.layers[0].moe.experts_gate_up.as_mut().unwrap()[active_exp]
                } else {
                    &mut adapter.layers[0].moe.experts_down.as_mut().unwrap()[active_exp]
                };
                if is_a {
                    m.a[idx_a] += delta;
                } else {
                    m.b[idx_b] += delta;
                }
                let val = opd_accumulate_backbone_lora(&model, adapter, &tokens, &targets, mode, 0.0) * scale;
                let m = if which == "gu" {
                    &mut adapter.layers[0].moe.experts_gate_up.as_mut().unwrap()[active_exp]
                } else {
                    &mut adapter.layers[0].moe.experts_down.as_mut().unwrap()[active_exp]
                };
                if is_a {
                    m.a[idx_a] -= delta;
                } else {
                    m.b[idx_b] -= delta;
                }
                val
            };
            let num_a = (eval_pert(&mut adapter, true, eps) - eval_pert(&mut adapter, true, -eps)) / (2.0 * eps);
            let num_b = (eval_pert(&mut adapter, false, eps) - eval_pert(&mut adapter, false, -eps)) / (2.0 * eps);
            assert!((ga - num_a).abs() < 1e-3, "{label}/routed_{which} A: {ga} vs {num_a}");
            assert!((gb - num_b).abs() < 1e-3, "{label}/routed_{which} B: {gb} vs {num_b}");
        }

        // PLE (layer 1 is always present even when [0, 3] are dropped)
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l1.ple.key"), |a| &mut a.layers[1].ple.as_mut().unwrap().key_proj, 1, 2);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l1.ple.value"), |a| &mut a.layers[1].ple.as_mut().unwrap().value_proj, 0, 1);

        // GDN (layer 1 is always LinearAttention)
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l1.attn_hc.down"), |a| &mut a.layers[1].attn_hc.as_mut().unwrap().down, 1, 1);
        check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l1.attn_hc.up"), |a| &mut a.layers[1].attn_hc.as_mut().unwrap().up, 0, 2);
        check_lora_fd(
            &model,
            &mut adapter,
            &tokens,
            &targets,
            mode,
            &format!("{label}/l1.gdn.in_proj_qkv"),
            |a| match &mut a.layers[1].attn {
                LayerAttnLora::Linear(g) => &mut g.in_proj_qkv,
                _ => unreachable!(),
            },
            1,
            2,
        );
        check_lora_fd(
            &model,
            &mut adapter,
            &tokens,
            &targets,
            mode,
            &format!("{label}/l1.gdn.in_proj_z"),
            |a| match &mut a.layers[1].attn {
                LayerAttnLora::Linear(g) => &mut g.in_proj_z,
                _ => unreachable!(),
            },
            2,
            1,
        );
        check_lora_fd(
            &model,
            &mut adapter,
            &tokens,
            &targets,
            mode,
            &format!("{label}/l1.gdn.out_proj"),
            |a| match &mut a.layers[1].attn {
                LayerAttnLora::Linear(g) => &mut g.out_proj,
                _ => unreachable!(),
            },
            0,
            2,
        );

        // QSA (layer 3 when not dropped)
        if !dropped.contains(&3) {
            check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l3.attn_hc.down"), |a| &mut a.layers[3].attn_hc.as_mut().unwrap().down, 1, 0);
            check_lora_fd(&model, &mut adapter, &tokens, &targets, mode, &format!("{label}/l3.attn_hc.up"), |a| &mut a.layers[3].attn_hc.as_mut().unwrap().up, 1, 2);
            check_lora_fd(
                &model,
                &mut adapter,
                &tokens,
                &targets,
                mode,
                &format!("{label}/l3.qsa.q_proj"),
                |a| match &mut a.layers[3].attn {
                    LayerAttnLora::Full(q) => &mut q.q_proj,
                    _ => unreachable!(),
                },
                1,
                2,
            );
            check_lora_fd(
                &model,
                &mut adapter,
                &tokens,
                &targets,
                mode,
                &format!("{label}/l3.qsa.k_proj"),
                |a| match &mut a.layers[3].attn {
                    LayerAttnLora::Full(q) => &mut q.k_proj,
                    _ => unreachable!(),
                },
                0,
                3,
            );
            check_lora_fd(
                &model,
                &mut adapter,
                &tokens,
                &targets,
                mode,
                &format!("{label}/l3.qsa.v_proj"),
                |a| match &mut a.layers[3].attn {
                    LayerAttnLora::Full(q) => &mut q.v_proj,
                    _ => unreachable!(),
                },
                2,
                1,
            );
            check_lora_fd(
                &model,
                &mut adapter,
                &tokens,
                &targets,
                mode,
                &format!("{label}/l3.qsa.o_proj"),
                |a| match &mut a.layers[3].attn {
                    LayerAttnLora::Full(q) => &mut q.o_proj,
                    _ => unreachable!(),
                },
                1,
                1,
            );
        } else {
            assert!(adapter.layers[0].attn_hc.is_none());
            assert!(matches!(adapter.layers[0].attn, LayerAttnLora::None));
            assert!(adapter.layers[3].attn_hc.is_none());
            assert!(matches!(adapter.layers[3].attn, LayerAttnLora::None));
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn opd_distillation_converges_for_both_scalar_rkl_and_topk_hybrid() {
    let teacher_dir = make_temp_dir("conv_teacher");
    let student_dir = make_temp_dir("conv_student");
    build_synth_qwen4(&teacher_dir, false, &[]);
    build_synth_qwen4(&student_dir, false, &[0, 3]);

    let teacher = Qwen4Model::load(&teacher_dir).unwrap();
    let student = Qwen4Model::load(&student_dir).unwrap();
    let seq1 = [1u32, 4, 7, 10, 13, 16];
    let seq2 = [2u32, 8, 5, 14, 9];
    let t1 = build_teacher_targets_from_model(&teacher, &seq1, &[2, 3, 4], 6);
    let t2 = build_teacher_targets_from_model(&teacher, &seq2, &[1, 2, 3], 6);

    for &(label, mode) in &[
        ("scalar_rkl", OpdLossMode::ScalarReverseKl),
        (
            "topk_hybrid",
            OpdLossMode::TopKHybridKl {
                fkl_weight: 0.5,
                temperature: 1.0,
            },
        ),
    ] {
        let mut adapter = Qwen4BackboneLora::new(
            &student,
            BackboneLoraConfig {
                rank: 4,
                alpha: 8.0,
                seed: 55,
                include_routed_experts: false,
            },
        );
        let mut opt = BackboneLoraOptimizer::new(&adapter);

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..20 {
            opt.zero_grad(&mut adapter);
            let l1 = opt.accumulate_opd_sequence(&student, &mut adapter, &seq1, &t1, mode);
            let l2 = opt.accumulate_opd_sequence(&student, &mut adapter, &seq2, &t2, mode);
            let mean = 0.5 * (l1 + l2);
            if step == 0 {
                first_loss = mean;
            }
            last_loss = mean;
            let _ = opt.step(&mut adapter, 0.02, 1.0);
        }
        assert!(
            last_loss < first_loss * 0.5,
            "{label}: expected strong convergence, first={first_loss} last={last_loss}"
        );
    }

    let _ = fs::remove_dir_all(&teacher_dir);
    let _ = fs::remove_dir_all(&student_dir);
}

#[test]
fn drsklr02_save_load_roundtrip_is_bit_exact_and_validates_compatibility() {
    let dir = make_temp_dir("drsklr02");
    let other_dir = make_temp_dir("drsklr02_other");
    build_synth_qwen4(&dir, false, &[0]);
    build_synth_qwen4(&other_dir, false, &[3]);
    let model = Qwen4Model::load(&dir).unwrap();
    let other = Qwen4Model::load(&other_dir).unwrap();

    for &include_routed in &[false, true] {
        let mut adapter = Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: 3,
                alpha: 6.0,
                seed: 99,
                include_routed_experts: include_routed,
            },
        );
        randomize_lora_b(&mut adapter, 101, 0.05);
        let path = dir.join(format!("adapter_{include_routed}.drsklr02"));
        adapter.save_to_file(&path).unwrap();

        let loaded = Qwen4BackboneLora::load_from_file(&path, &model).unwrap();
        let tokens = [3u32, 6, 9, 12];
        let vocab = model.config.lm_head_vocab_size;
        let mut out_orig = vec![0.0_f32; tokens.len() * vocab];
        let mut out_load = vec![0.0_f32; tokens.len() * vocab];
        forward_logits_batch_with_backbone_lora(&model, &adapter, &tokens, &mut out_orig);
        forward_logits_batch_with_backbone_lora(&model, &loaded, &tokens, &mut out_load);

        for (i, (&a, &b)) in out_orig.iter().zip(&out_load).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at idx {i}: {a} vs {b}");
        }

        assert!(Qwen4BackboneLora::load_from_file(&path, &other).is_err());
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other_dir);
}

#[test]
fn train_opd_cli_smoke_test_scalar_rkl_and_topk_hybrid() {
    let teacher_dir = make_temp_dir("cli_teacher");
    let student_dir = make_temp_dir("cli_student");
    build_synth_qwen4(&teacher_dir, false, &[]);
    build_synth_qwen4(&student_dir, false, &[0, 3]);

    let teacher = Qwen4Model::load(&teacher_dir).unwrap();
    let student = Qwen4Model::load(&student_dir).unwrap();
    let tokens = vec![1u32, 4, 7, 10, 13];
    let assistant_mask = vec![false, false, true, true, true];
    let score_positions = vec![1usize, 2, 3];
    let t_targets = build_teacher_targets_from_model(&teacher, &tokens, &score_positions, 4);

    let student_lp = {
        let mut cache = student.new_cache();
        let vocab = student.config.lm_head_vocab_size;
        let mut logits = vec![0.0_f32; tokens.len() * vocab];
        student.forward_logits_batch_into(&mut cache, &tokens, &mut logits);
        score_positions
            .iter()
            .map(|&pos| {
                let row = &logits[pos * vocab..(pos + 1) * vocab];
                let (lz, _, _, _) = extract_topk_teacher_targets(row, 0);
                (row[tokens[pos + 1] as usize] as f64 - lz) as f32
            })
            .collect::<Vec<f32>>()
    };

    let rollout_scalar = ScoredOpdRollout {
        task_id: "smoke_scalar".into(),
        passed: true,
        token_ids: tokens.clone(),
        assistant_mask: assistant_mask.clone(),
        student_logprobs: student_lp.clone(),
        teacher_scores: t_targets
            .iter()
            .map(|t| TokenTeacherScore {
                position: t.position,
                target_token: t.target_token as u32,
                target_logprob: t.target_logprob,
                log_z: t.log_z,
                log_tail_z: None,
                top_k_ids: Vec::new(),
                top_k_logits: Vec::new(),
            })
            .collect(),
    };
    let rollout_topk = ScoredOpdRollout {
        task_id: "smoke_topk".into(),
        passed: true,
        token_ids: tokens,
        assistant_mask,
        student_logprobs: student_lp,
        teacher_scores: t_targets
            .iter()
            .map(|t| TokenTeacherScore {
                position: t.position,
                target_token: t.target_token as u32,
                target_logprob: t.target_logprob,
                log_z: t.log_z,
                log_tail_z: t.log_tail_z,
                top_k_ids: t.top_k_ids.iter().map(|&id| id as u32).collect(),
                top_k_logits: t.top_k_logits.clone(),
            })
            .collect(),
    };

    let jsonl_scalar = student_dir.join("scalar.jsonl");
    let jsonl_topk = student_dir.join("topk.jsonl");
    fs::write(&jsonl_scalar, format!("{}\n", serde_json::to_string(&rollout_scalar).unwrap())).unwrap();
    fs::write(&jsonl_topk, format!("{}\n", serde_json::to_string(&rollout_topk).unwrap())).unwrap();

    let out_scalar = student_dir.join("out_scalar.drsklr02");
    let out_topk = student_dir.join("out_topk.drsklr02");
    let bin = env!("CARGO_BIN_EXE_droska-infer");

    let status1 = Command::new(bin)
        .args([
            "train-opd",
            "--model-dir",
            student_dir.to_str().unwrap(),
            "--rollouts",
            jsonl_scalar.to_str().unwrap(),
            "--out-adapter",
            out_scalar.to_str().unwrap(),
            "--mode",
            "scalar-rkl",
            "--rank",
            "2",
            "--alpha",
            "4.0",
            "--lr",
            "1e-3",
            "--max-grad-norm",
            "1.0",
            "--steps",
            "2",
        ])
        .status()
        .unwrap();
    assert!(status1.success());
    let loaded1 = Qwen4BackboneLora::load_from_file(&out_scalar, &student).unwrap();
    assert!(loaded1.lm_head.b.iter().any(|&v| v != 0.0));

    let status2 = Command::new(bin)
        .args([
            "train-opd",
            "--model-dir",
            student_dir.to_str().unwrap(),
            "--rollouts",
            jsonl_topk.to_str().unwrap(),
            "--in-adapter",
            out_scalar.to_str().unwrap(),
            "--out-adapter",
            out_topk.to_str().unwrap(),
            "--mode",
            "topk-hybrid",
            "--fkl-weight",
            "0.5",
            "--temperature",
            "1.0",
            "--lr",
            "1e-3",
            "--max-grad-norm",
            "1.0",
            "--steps",
            "2",
        ])
        .status()
        .unwrap();
    assert!(status2.success());
    let _loaded2 = Qwen4BackboneLora::load_from_file(&out_topk, &student).unwrap();

    let _ = fs::remove_dir_all(&teacher_dir);
    let _ = fs::remove_dir_all(&student_dir);
}

fn build_synth_qwen4_aligned_bf16(dir: &Path, dropped_attn_layers: &[usize]) {
    // Reuse W8-compatible 64-aligned dimensions with BF16 weights and embedded ngram shards.
    let w8_dir = make_temp_dir("aligned_src");
    build_synth_qwen4(&w8_dir, true, dropped_attn_layers);
    let dummy_adapter = {
        let model = Qwen4Model::load(&w8_dir).unwrap();
        let adapter = Qwen4LoraAdapter::new(
            &model,
            LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 1,
            },
        );
        let p = w8_dir.join("zero.lora");
        adapter.save_to_file(&p).unwrap();
        p
    };
    let _ = merge_adapter_into_checkpoint(&w8_dir, &dummy_adapter, dir, MergeOutputFormat::Bf16)
        .unwrap();

    // Combine BF16 tensors from `dir` with ngram shards from `w8_dir` and drop `ple_base_snapshot`.
    let mut tb = TensorBuilder::new();
    for (path, only_ngram) in [
        (dir.join("model.safetensors"), false),
        (w8_dir.join("model.safetensors"), true),
    ] {
        let raw = fs::read(&path).unwrap();
        let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let base = 8 + hlen;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&raw[8..base]).unwrap();
        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            let is_ngram = name.contains(".ple.ple_embedding.ngram_embedding.shard_");
            if only_ngram != is_ngram {
                continue;
            }
            let dtype: &'static str = match val["dtype"].as_str().unwrap() {
                "BF16" => "BF16",
                "I64" => "I64",
                "I8" => "I8",
                "U8" => "U8",
                other => panic!("unexpected dtype {other}"),
            };
            let shape: Vec<usize> = val["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let off0 = val["data_offsets"][0].as_u64().unwrap() as usize;
            let off1 = val["data_offsets"][1].as_u64().unwrap() as usize;
            tb.tensors
                .insert(name, (dtype, shape, raw[base + off0..base + off1].to_vec()));
        }
    }
    tb.write(&dir.join("model.safetensors"));
    let mut cfg_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    cfg_val["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("ple_base_snapshot");
    fs::write(dir.join("config.json"), cfg_val.to_string()).unwrap();
    let _ = fs::remove_dir_all(&w8_dir);
}

fn write_dummy_sidecar_files(dir: &Path) {
    fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 31}"#).unwrap();
    fs::write(dir.join("tiktoken.model"), "YQ== 0\n").unwrap();
    fs::write(dir.join("tokenizer_config.json"), r#"{"added_tokens_decoder":{}}"#).unwrap();
}

#[test]
fn incremental_decode_cache_with_backbone_lora_matches_batch_forward() {
    let cases: &[(&str, bool, &[usize])] = &[
        ("bf16_full", false, &[]),
        ("bf16_dropped", false, &[0, 3]),
        ("w8_full", true, &[]),
        ("w8_dropped", true, &[0, 3]),
    ];
    let tokens = [2u32, 5, 9, 14, 3, 7, 11];

    for &(label, use_w8, dropped) in cases {
        let dir = make_temp_dir(&format!("inc_cache_{label}"));
        build_synth_qwen4(&dir, use_w8, dropped);
        let model = Qwen4Model::load(&dir).unwrap();
        let mut adapter = Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: 3,
                alpha: 6.0,
                seed: 41,
                include_routed_experts: true,
            },
        );
        randomize_lora_b(&mut adapter, 73, 0.08);

        let vocab = model.config.lm_head_vocab_size;
        let hidden = model.config.hidden_size;
        let mut ref_logits = vec![0.0_f32; tokens.len() * vocab];
        forward_logits_batch_with_backbone_lora(&model, &adapter, &tokens, &mut ref_logits);

        // Step-by-step / chunked incremental cache forward.
        let mut cache = model.new_cache();
        let mut inc_logits = Vec::with_capacity(tokens.len() * vocab);
        for chunk in [&tokens[..2], &tokens[2..4], &tokens[4..5], &tokens[5..]] {
            let mut chunk_out = vec![0.0_f32; chunk.len() * vocab];
            let mut items = [SlotForwardItem {
                cache: &mut cache,
                tokens: chunk,
                logits_start: 0,
            }];
            forward_multi_slot_with_backbone_lora_into(&model, &adapter, &mut items, &mut chunk_out);
            inc_logits.extend_from_slice(&chunk_out);
        }
        assert_eq!(cache.seq_len(), tokens.len());
        assert_eq!(cache.fed_tokens(), &tokens);
        let max_inc_diff = ref_logits
            .iter()
            .zip(&inc_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_inc_diff < 1e-4, "{label}: incremental diff={max_inc_diff}");

        // forward_hidden_at_positions_with_backbone_lora_into + lm_head + adapter.lm_head.
        let positions = [0usize, 2, 4, 6];
        let mut pos_cache = model.new_cache();
        let mut pos_hidden = vec![0.0_f32; positions.len() * hidden];
        forward_hidden_at_positions_with_backbone_lora_into(
            &model,
            &adapter,
            &mut pos_cache,
            &tokens,
            &positions,
            &mut pos_hidden,
        );
        for (i, &p) in positions.iter().enumerate() {
            let h_row = &pos_hidden[i * hidden..(i + 1) * hidden];
            let mut logits = vec![0.0_f32; vocab];
            model.logits_into(h_row, &mut logits);
            let _ = adapter.lm_head.forward_add(h_row, &mut logits);
            let diff = logits
                .iter()
                .zip(&ref_logits[p * vocab..(p + 1) * vocab])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(diff < 1e-4, "{label}: pos={p} diff={diff}");
        }

        // Multi-slot batching (2 slots with distinct lengths and logits_start).
        let tok_a = &tokens[..5];
        let tok_b = &tokens[1..6];
        let mut ref_b = vec![0.0_f32; tok_b.len() * vocab];
        forward_logits_batch_with_backbone_lora(&model, &adapter, tok_b, &mut ref_b);
        let mut ca = model.new_cache();
        let mut cb = model.new_cache();
        let mut multi_out = vec![0.0_f32; (2 + 3) * vocab];
        let mut items = [
            SlotForwardItem {
                cache: &mut ca,
                tokens: tok_a,
                logits_start: 3,
            },
            SlotForwardItem {
                cache: &mut cb,
                tokens: tok_b,
                logits_start: 2,
            },
        ];
        forward_multi_slot_with_backbone_lora_into(&model, &adapter, &mut items, &mut multi_out);
        let diff_a = multi_out[..2 * vocab]
            .iter()
            .zip(&ref_logits[3 * vocab..5 * vocab])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let diff_b = multi_out[2 * vocab..]
            .iter()
            .zip(&ref_b[2 * vocab..5 * vocab])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff_a < 1e-4 && diff_b < 1e-4, "{label}: multi diff_a={diff_a} diff_b={diff_b}");

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn merge_adapter_matches_backbone_lora_and_v1_for_bf16_and_w8_and_cli() {
    let tokens = [2u32, 6, 10, 14, 4];

    for &(label, base_w8, dropped) in &[
        ("w8_full", true, &[0usize; 0][..]),
        ("w8_dropped", true, &[0usize, 3][..]),
        ("bf16_dropped", false, &[2usize][..]),
    ] {
        let base_dir = make_temp_dir(&format!("merge_base_{label}"));
        if base_w8 {
            build_synth_qwen4(&base_dir, true, dropped);
        } else {
            build_synth_qwen4_aligned_bf16(&base_dir, dropped);
        }
        write_dummy_sidecar_files(&base_dir);
        let base = Qwen4Model::load(&base_dir).unwrap();
        let vocab = base.config.lm_head_vocab_size;

        // Train/randomize a non-zero DRSKLR02 adapter.
        let mut v2 = Qwen4BackboneLora::new(
            &base,
            BackboneLoraConfig {
                rank: 3,
                alpha: 6.0,
                seed: 29,
                include_routed_experts: true,
            },
        );
        randomize_lora_b(&mut v2, 31, 0.04);
        let v2_path = base_dir.join("v2.drsklr02");
        v2.save_to_file(&v2_path).unwrap();

        let mut ref_v2 = vec![0.0_f32; tokens.len() * vocab];
        forward_logits_batch_with_backbone_lora(&base, &v2, &tokens, &mut ref_v2);

        for &(fmt, tol) in &[
            (
                MergeOutputFormat::Bf16,
                if base_w8 { 5e-3_f32 } else { 1e-3_f32 },
            ),
            (MergeOutputFormat::W8, 5e-2_f32),
        ] {
            let out_dir = make_temp_dir(&format!("merge_out_{label}_{fmt:?}"));
            let summary =
                merge_adapter_into_checkpoint(&base_dir, &v2_path, &out_dir, fmt).unwrap();
            assert_eq!(summary.adapter_format, "DRSKLR02");
            assert!(summary.ple_base_snapshot.is_some());
            assert!(out_dir.join("generation_config.json").is_file());
            assert!(out_dir.join("tiktoken.model").is_file());
            assert!(out_dir.join("tokenizer_config.json").is_file());

            // Verify config.json quantization preset and preserved fields.
            let out_cfg: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(out_dir.join("config.json")).unwrap())
                    .unwrap();
            let tc = &out_cfg["text_config"];
            match fmt {
                MergeOutputFormat::Bf16 => assert!(tc.get("quantization").is_none()),
                MergeOutputFormat::W8 => assert_eq!(tc["quantization"]["preset"], "w8"),
                MergeOutputFormat::Preserve => {}
            }
            assert_eq!(tc["dropped_attn_layers"], serde_json::json!(dropped));
            assert_eq!(tc["ple_base_snapshot"], summary.ple_base_snapshot.unwrap());

            // Verify ngram shards were not duplicated into out_dir.
            let out_store = SafetensorsStore::open(&out_dir, |_| true).unwrap();
            assert!(!out_store.contains(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            ));

            let merged = Qwen4Model::load(&out_dir).unwrap();
            let mut cache = merged.new_cache();
            let mut got = vec![0.0_f32; tokens.len() * vocab];
            merged.forward_logits_batch_into(&mut cache, &tokens, &mut got);
            let max_diff = ref_v2
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < tol,
                "{label} {fmt:?}: max_diff={max_diff} >= tol={tol}"
            );
            let _ = fs::remove_dir_all(&out_dir);
        }

        // Verify merging an already-merged checkpoint (with ple_base_snapshot set) preserves it.
        let preserve_in = make_temp_dir(&format!("merge_pres_in_{label}"));
        let preserve_out = make_temp_dir(&format!("merge_pres_out_{label}"));
        let s1 = merge_adapter_into_checkpoint(
            &base_dir,
            &v2_path,
            &preserve_in,
            MergeOutputFormat::Preserve,
        )
        .unwrap();
        let s2 = merge_adapter_into_checkpoint(
            &preserve_in,
            &v2_path,
            &preserve_out,
            MergeOutputFormat::Preserve,
        )
        .unwrap();
        assert_eq!(s1.ple_base_snapshot, s2.ple_base_snapshot);
        let _ = fs::remove_dir_all(&preserve_in);
        let _ = fs::remove_dir_all(&preserve_out);

        // Also verify DRSKLR01 merge + CLI smoke test.
        let mut v1 = Qwen4LoraAdapter::new(
            &base,
            LoraConfig {
                rank: 3,
                alpha: 6.0,
                seed: 17,
            },
        );
        for (i, b) in v1.lm_head.b.iter_mut().enumerate() {
            *b = ((i as f32) * 0.29).sin() * 0.05;
        }
        let v1_path = base_dir.join("v1.drsklr01");
        v1.save_to_file(&v1_path).unwrap();

        let mut ref_v1 = vec![0.0_f32; tokens.len() * vocab];
        {
            let mut h_cache = base.new_cache();
            let hidden = base.config.hidden_size;
            let pos: Vec<usize> = (0..tokens.len()).collect();
            let mut h_all = vec![0.0_f32; tokens.len() * hidden];
            base.forward_hidden_at_positions_into(&mut h_cache, &tokens, &pos, &mut h_all);
            base.logits_batch_into(&h_all, tokens.len(), &mut ref_v1);
            for t in 0..tokens.len() {
                let _ = v1
                    .lm_head
                    .forward_add(&h_all[t * hidden..(t + 1) * hidden], &mut ref_v1[t * vocab..(t + 1) * vocab]);
            }
        }
        let cli_out = make_temp_dir(&format!("merge_cli_{label}"));
        let bin = env!("CARGO_BIN_EXE_droska-infer");
        let status = Command::new(bin)
            .args([
                "merge-adapter",
                "--model-dir",
                base_dir.to_str().unwrap(),
                "--adapter",
                v1_path.to_str().unwrap(),
                "--out-dir",
                cli_out.to_str().unwrap(),
                "--format",
                "bf16",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        let merged_v1 = Qwen4Model::load(&cli_out).unwrap();
        let mut c1 = merged_v1.new_cache();
        let mut got_v1 = vec![0.0_f32; tokens.len() * vocab];
        merged_v1.forward_logits_batch_into(&mut c1, &tokens, &mut got_v1);
        let v1_diff = ref_v1
            .iter()
            .zip(&got_v1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let v1_tol = if base_w8 { 5e-3_f32 } else { 1e-3_f32 };
        assert!(v1_diff < v1_tol, "{label} DRSKLR01 CLI merge diff={v1_diff} >= {v1_tol}");

        let _ = fs::remove_dir_all(&cli_out);
        let _ = fs::remove_dir_all(&base_dir);
    }

    // Verify FWHT tensors fail cleanly on merge/re-encode.
    let fwht_dir = make_temp_dir("merge_fwht_src");
    let fwht_out = make_temp_dir("merge_fwht_out");
    build_synth_qwen4(&fwht_dir, true, &[]);
    let model = Qwen4Model::load(&fwht_dir).unwrap();
    let v1 = Qwen4LoraAdapter::new(
        &model,
        LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 5,
        },
    );
    let v1_path = fwht_dir.join("v1.lora");
    v1.save_to_file(&v1_path).unwrap();
    let mut tb = TensorBuilder::new();
    let raw = fs::read(fwht_dir.join("model.safetensors")).unwrap();
    let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let base_off = 8 + hlen;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&raw[8..base_off]).unwrap();
    for (name, val) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype: &'static str = match val["dtype"].as_str().unwrap() {
            "BF16" => "BF16",
            "I64" => "I64",
            "I8" => "I8",
            "U8" => "U8",
            other => panic!("unexpected dtype {other}"),
        };
        let shape: Vec<usize> = val["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let off0 = val["data_offsets"][0].as_u64().unwrap() as usize;
        let off1 = val["data_offsets"][1].as_u64().unwrap() as usize;
        let key = if name == "lm_head.weight.w8_g64" {
            "lm_head.weight.fwht_w4_g64".to_owned()
        } else {
            name
        };
        tb.tensors
            .insert(key, (dtype, shape, raw[base_off + off0..base_off + off1].to_vec()));
    }
    tb.write(&fwht_dir.join("model.safetensors"));
    assert!(matches!(
        merge_adapter_into_checkpoint(&fwht_dir, &v1_path, &fwht_out, MergeOutputFormat::Preserve),
        Err(droska_infer::error::InferError::InvalidWeights(_))
    ));
    let _ = fs::remove_dir_all(&fwht_dir);
    let _ = fs::remove_dir_all(&fwht_out);
}

#[test]
fn load_for_training_skips_w8_r16_and_matches_load_gradients() {
    let dir = make_temp_dir("train_no_r16");
    build_synth_qwen4(&dir, true, &[]);
    let infer_model = Qwen4Model::load(&dir).unwrap();
    let train_model = Qwen4Model::load_for_training(&dir).unwrap();

    assert!(!train_model.has_w8_r16());
    if has_avx512_vnni() {
        assert!(infer_model.has_w8_r16());
    }

    let tokens = [2u32, 5, 11, 4, 8, 13, 6];
    let targets = build_teacher_targets_from_model(&infer_model, &tokens, &[1, 3, 5], 4);
    let mode = OpdLossMode::TopKHybridKl {
        fkl_weight: 0.5,
        temperature: 1.1,
    };

    let mut a_infer = Qwen4BackboneLora::new(
        &infer_model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 21,
            include_routed_experts: true,
        },
    );
    randomize_lora_b(&mut a_infer, 33, 0.08);
    let mut a_train = a_infer.clone();

    let scale = (targets.len() as f32).recip();
    let loss_infer = opd_accumulate_backbone_lora(&infer_model, &mut a_infer, &tokens, &targets, mode, scale);
    let loss_train = opd_accumulate_backbone_lora(&train_model, &mut a_train, &tokens, &targets, mode, scale);
    assert_eq!(loss_infer.to_bits(), loss_train.to_bits());

    for (mi, mt) in a_infer.collect_mut().into_iter().zip(a_train.collect_mut()) {
        assert_eq!(mi.grad_a.len(), mt.grad_a.len());
        assert_eq!(mi.grad_b.len(), mt.grad_b.len());
        for (i, (&gi, &gt)) in mi.grad_a.iter().zip(&mt.grad_a).enumerate() {
            assert_eq!(gi.to_bits(), gt.to_bits(), "grad_a mismatch at {i}: {gi} vs {gt}");
        }
        for (i, (&gi, &gt)) in mi.grad_b.iter().zip(&mt.grad_b).enumerate() {
            assert_eq!(gi.to_bits(), gt.to_bits(), "grad_b mismatch at {i}: {gi} vs {gt}");
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gdn_backward_across_checkpoint_boundary_matches_finite_difference() {
    let dir = make_temp_dir("gdn_ckpt_70");
    build_synth_qwen4(&dir, false, &[]);
    let model = Qwen4Model::load(&dir).unwrap();
    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 42,
            include_routed_experts: false,
        },
    );
    randomize_lora_b(&mut adapter, 77, 0.08);

    let t_len = 70usize;
    let tokens: Vec<u32> = (0..t_len).map(|i| ((i * 7 + 3) % model.config.vocab_size) as u32).collect();
    let score_positions = [5usize, 63, 64, 68];
    let targets = build_teacher_targets_from_model(&model, &tokens, &score_positions, 4);
    let mode = OpdLossMode::TopKHybridKl {
        fkl_weight: 0.5,
        temperature: 1.1,
    };

    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "gdn_ckpt_70/l1.gdn.in_proj_qkv",
        |a| match &mut a.layers[1].attn {
            LayerAttnLora::Linear(g) => &mut g.in_proj_qkv,
            _ => unreachable!(),
        },
        1,
        2,
    );
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "gdn_ckpt_70/l1.gdn.in_proj_z",
        |a| match &mut a.layers[1].attn {
            LayerAttnLora::Linear(g) => &mut g.in_proj_z,
            _ => unreachable!(),
        },
        2,
        1,
    );
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "gdn_ckpt_70/l1.gdn.out_proj",
        |a| match &mut a.layers[1].attn {
            LayerAttnLora::Linear(g) => &mut g.out_proj,
            _ => unreachable!(),
        },
        0,
        2,
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn topk_log_tail_z_accuracy_at_t2_and_subnormal_zero_nan() {
    // At T=1.0, top-K holds almost all mass (tail is ~1e-8); reconstructing tail from
    // `1 - sum_p_t1_k` loses ~8 digits of precision (or drops tail completely when smaller).
    // With exact FP64 `log_tail_z`, T=2.0 matches the exact partition KL and gradients.
    let mut teacher_logits = vec![-25.0_f32; 64];
    teacher_logits[0] = 0.0;
    teacher_logits[1] = -0.5;
    let (log_z, log_tail_z, ids_u32, top_k_logits) =
        extract_topk_teacher_targets(&teacher_logits, 2);
    let ids: Vec<usize> = ids_u32.into_iter().map(|v| v as usize).collect();
    let tail_count = teacher_logits.len() - ids.len();
    let expected_ltz = -25.0_f64 + (tail_count as f64).ln();
    assert!((log_tail_z.unwrap() - expected_ltz).abs() < 1e-12);

    let student_logits = vec![0.2_f32; 64];
    let mut is_topk = vec![false; 64];
    let mut grad_exact = vec![0.0_f32; 64];
    let loss_exact = opd_topk_hybrid_kl_step_into(
        &student_logits,
        &ids,
        &top_k_logits,
        log_z,
        log_tail_z,
        1.0,
        2.0,
        1.0,
        &mut is_topk,
        &mut grad_exact,
    );
    // Exact FP64 reference at T=2.0 for uniform-tail partition.
    let inv_t = 0.5_f64;
    let lzt_k = ((0.0_f64 * inv_t).exp() + (-0.5_f64 * inv_t).exp()).ln();
    let lzt_r = expected_ltz * inv_t + (1.0 - inv_t) * (tail_count as f64).ln();
    let lzt_m = lzt_k.max(lzt_r);
    let lzt = lzt_m + ((lzt_k - lzt_m).exp() + (lzt_r - lzt_m).exp()).ln();
    let pt0 = (0.0_f64 * inv_t - lzt).exp();
    let pt1 = (-0.5_f64 * inv_t - lzt).exp();
    let ptr = (lzt_r - lzt).exp();
    let ps_tok = 1.0 / 64.0_f64;
    let ps_r = (tail_count as f64) / 64.0_f64;
    let fkl_ref = pt0 * (pt0 / ps_tok).ln()
        + pt1 * (pt1 / ps_tok).ln()
        + ptr * (ptr / ps_r).ln();
    let loss_ref = (4.0 * fkl_ref) as f32;
    assert!(
        (loss_exact - loss_ref).abs() < 1e-5,
        "loss_exact={loss_exact} loss_ref={loss_ref}"
    );
    assert!(grad_exact.iter().all(|g| g.is_finite()));
    assert!(is_topk.iter().all(|&b| !b));

    // Legacy `None` reconstruction drops tail mass ~1e-9 (< 1e-12?) — actually check even
    // smaller tail (~1e-14) where `None` misses the tail completely at T=2.0!
    let mut teacher_tiny = vec![-36.0_f32; 64];
    teacher_tiny[0] = 0.0;
    let (lz_tiny, ltz_tiny, ids_tiny_u32, vals_tiny) =
        extract_topk_teacher_targets(&teacher_tiny, 1);
    let ids_tiny: Vec<usize> = ids_tiny_u32.into_iter().map(|v| v as usize).collect();
    let mut g_with = vec![0.0_f32; 64];
    let mut g_none = vec![0.0_f32; 64];
    let l_with = opd_topk_hybrid_kl_step_into(
        &student_logits,
        &ids_tiny,
        &vals_tiny,
        lz_tiny,
        ltz_tiny,
        1.0,
        2.0,
        1.0,
        &mut is_topk,
        &mut g_with,
    );
    let l_none = opd_topk_hybrid_kl_step_into(
        &student_logits,
        &ids_tiny,
        &vals_tiny,
        lz_tiny,
        None,
        1.0,
        2.0,
        1.0,
        &mut is_topk,
        &mut g_none,
    );
    assert!((l_with - l_none).abs() > 1e-5, "exact log_tail_z must preserve tiny tail at T=2.0");

    // Subnormal FP64 `p_s_r` (720 nats gap): zero NaNs and exact FD match!
    let sub_student = vec![720.0_f32, 0.0, 0.0, 0.0];
    let mut is_topk4 = vec![false; 4];
    let mut g_sub = vec![0.0_f32; 4];
    let l_sub = opd_topk_hybrid_kl_step_into(
        &sub_student,
        &[0],
        &[1.0],
        (1.0_f64.exp() + 3.0).ln(),
        Some(3.0_f64.ln()),
        1.0,
        1.0,
        1.0,
        &mut is_topk4,
        &mut g_sub,
    );
    assert!(l_sub.is_finite() && g_sub.iter().all(|g| g.is_finite()));
    let eps = 1e-2_f32;
    for i in 1..4 {
        let mut lp = sub_student.clone();
        let mut lm = sub_student.clone();
        lp[i] += eps;
        lm[i] -= eps;
        let mut dummy = vec![0.0_f32; 4];
        let fp = opd_topk_hybrid_kl_step_into(
            &lp, &[0], &[1.0], (1.0_f64.exp() + 3.0).ln(), Some(3.0_f64.ln()),
            1.0, 1.0, 1.0, &mut is_topk4, &mut dummy,
        );
        let fm = opd_topk_hybrid_kl_step_into(
            &lm, &[0], &[1.0], (1.0_f64.exp() + 3.0).ln(), Some(3.0_f64.ln()),
            1.0, 1.0, 1.0, &mut is_topk4, &mut dummy,
        );
        let num = (fp - fm) / (2.0 * eps);
        assert!((g_sub[i] - num).abs() < 1e-2, "subnormal idx={i}: {} vs {num}", g_sub[i]);
    }

    // Complete underflow `p_s_r == 0.0` (1000 nats gap): includes `p_t_r * (log_p_t_r - TAIL_FLOOR_LOG)`.
    let zero_student = vec![1000.0_f32, 0.0, 0.0, 0.0];
    let mut g_zero = vec![0.0_f32; 4];
    let log_z_t = (1.0_f64.exp() + 3.0).ln();
    let l_zero = opd_topk_hybrid_kl_step_into(
        &zero_student, &[0], &[1.0], log_z_t, Some(3.0_f64.ln()),
        1.0, 1.0, 1.0, &mut is_topk4, &mut g_zero,
    );
    let pt0_z = (1.0_f64 - log_z_t).exp();
    let ptr_z = (3.0_f64.ln() - log_z_t).exp();
    let expected_zero_loss = (pt0_z * (1.0_f64 - log_z_t) + ptr_z * (ptr_z.ln() - (-27.631_021_115_928_547))) as f32;
    assert!((l_zero - expected_zero_loss).abs() < 1e-4, "l_zero={l_zero} expected={expected_zero_loss}");
    assert!(g_zero.iter().all(|g| g.is_finite()));
}

#[test]
fn scalar_rkl_huber_and_cancellation_free_high_p_target() {
    // High p_target near 1.0 must stay accurate without `1.0 - p_target` cancellation.
    let logits = vec![40.0_f32, 0.0, 0.0, 0.0];
    let mut grad = vec![0.0_f32; 4];
    let loss = opd_scalar_rkl_step_into(&logits, 0, -5.0, 1.0, &mut grad);
    assert!(loss.is_finite() && loss > 0.0);
    assert!(grad[0].is_finite() && grad[0] > 0.0);
    let expected_one_minus_p = 3.0 * (-40.0_f64).exp();
    let expected_g0 = (5.0 * expected_one_minus_p) as f32;
    let rel = (grad[0] - expected_g0).abs() / expected_g0;
    assert!(rel < 1e-4, "grad[0]={} expected={expected_g0} rel={rel}", grad[0]);

    // Huber linear regime |d| > 20.
    let mut g_far = vec![0.0_f32; 4];
    let l_far = opd_scalar_rkl_step_into(&[2.0, 0.0, 0.0, 0.0], 0, -30.0, 1.0, &mut g_far);
    let s_lp = 2.0_f64 - (2.0_f64.exp() + 3.0).ln();
    let d = s_lp - (-30.0);
    assert!(d > 20.0);
    assert!((l_far - (20.0 * d - 200.0) as f32).abs() < 1e-4);
    assert!(g_far.iter().all(|g| g.is_finite()));
}

#[test]
fn kept_ids_renormalization_prevents_tail_leakage() {
    // Teacher vocab = 5: token 0 has huge logit 10.0 and is DROPPED by kept_ids=[1,2,3,4].
    // Top-K = [0, 1, 2] with logits [10.0, 2.0, 1.0]; tail = [3, 4] with logits [0.0, 0.0].
    let teacher_logits = vec![10.0_f32, 2.0, 1.0, 0.0, 0.0];
    let (log_z, log_tail_z, top_k_ids, top_k_logits) =
        extract_topk_teacher_targets(&teacher_logits, 3);
    let target_logprob = (teacher_logits[1] as f64 - log_z) as f32;
    let ts_exact = TokenTeacherScore {
        position: 0,
        target_token: 1,
        target_logprob,
        log_z,
        log_tail_z,
        top_k_ids,
        top_k_logits,
    };

    let map_kept = |gid: u32| if gid == 0 { None } else { Some(gid - 1) };
    let resolved = resolve_opd_target("t_kept", &ts_exact, true, map_kept).unwrap();
    let kept_k_lz = (2.0_f64.exp() + 1.0_f64.exp()).ln();
    let tail_lz = (2.0_f64).ln();
    let expected_lz = kept_k_lz.max(tail_lz) + ((kept_k_lz - kept_k_lz.max(tail_lz)).exp() + (tail_lz - kept_k_lz.max(tail_lz)).exp()).ln();
    assert!((resolved.log_z - expected_lz).abs() < 1e-12);
    assert!((resolved.log_tail_z.unwrap() - tail_lz).abs() < 1e-12);
    assert_eq!(resolved.top_k_ids, vec![0, 1]);
    let expected_tgt_lp = (2.0 - expected_lz) as f32;
    assert!((resolved.target_logprob - expected_tgt_lp).abs() < 1e-6);

    // Check legacy `log_tail_z: None` path does not leak dropped token 0 mass into tail.
    let mut ts_legacy = ts_exact.clone();
    ts_legacy.log_tail_z = None;
    let resolved_legacy = resolve_opd_target("t_legacy", &ts_legacy, true, map_kept).unwrap();
    assert!((resolved_legacy.log_z - expected_lz).abs() < 1e-5);
    assert!((resolved_legacy.log_tail_z.unwrap() - tail_lz).abs() < 1e-5);
}

#[test]
fn drsklr02_hardening_atomic_save_and_zero_accum_step() {
    let dir = make_temp_dir("drsklr02_harden");
    build_synth_qwen4(&dir, false, &[0]);
    let model = Qwen4Model::load(&dir).unwrap();
    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 7,
            include_routed_experts: true,
        },
    );
    randomize_lora_b(&mut adapter, 9, 0.05);

    // Atomic save leaves no sibling `.tmp` files.
    let valid_path = dir.join("ok.drsklr02");
    adapter.save_to_file(&valid_path).unwrap();
    let entries: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(entries.iter().all(|n| !n.ends_with(".tmp")), "leftover tmp files: {entries:?}");
    let raw_ok = fs::read(&valid_path).unwrap();

    // Truncated 51-byte header (< 52) rejected.
    let trunc_path = dir.join("trunc51.drsklr02");
    fs::write(&trunc_path, &raw_ok[..51]).unwrap();
    assert!(Qwen4BackboneLora::load_from_file(&trunc_path, &model).is_err());

    // Pre-alloc OOM header (`num_layers = u64::MAX`, `dropped_len = u64::MAX`) rejected cleanly.
    let oom_path = dir.join("oom.drsklr02");
    let mut oom_bytes = Vec::with_capacity(64);
    oom_bytes.extend_from_slice(b"DRSKLR02");
    oom_bytes.extend_from_slice(&2u32.to_le_bytes());
    oom_bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // num_layers
    oom_bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // hidden_size
    oom_bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // vocab
    oom_bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // dropped_len
    oom_bytes.extend_from_slice(&0u64.to_le_bytes()); // num_matrices
    fs::write(&oom_path, &oom_bytes).unwrap();
    assert!(Qwen4BackboneLora::load_from_file(&oom_path, &model).is_err());

    // Corrupt `dropped_len > num_layers` rejected before allocating.
    let bad_drop_path = dir.join("bad_drop.drsklr02");
    let mut bd = raw_ok.clone();
    let dropped_len_val = (model.config.num_hidden_layers + 10) as u64;
    bd[36..44].copy_from_slice(&dropped_len_val.to_le_bytes());
    fs::write(&bad_drop_path, &bd).unwrap();
    assert!(Qwen4BackboneLora::load_from_file(&bad_drop_path, &model).is_err());

    // Non-finite float in `a` or `b` rejected.
    let nan_path = dir.join("nan.drsklr02");
    let mut nan_bytes = raw_ok.clone();
    let first_name_off = 8 + 4 + 4 * 8 + 8 + 8; // header + 1 dropped idx + num_matrices
    let name_len = u64::from_le_bytes(nan_bytes[first_name_off..first_name_off + 8].try_into().unwrap()) as usize;
    let first_a_off = first_name_off + 8 + name_len + 3 * 8 + 4;
    nan_bytes[first_a_off..first_a_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&nan_path, &nan_bytes).unwrap();
    assert!(Qwen4BackboneLora::load_from_file(&nan_path, &model).is_err());

    // Heterogeneous rank across `experts_gate_up` rejected.
    let mut hetero = adapter.clone();
    let e1 = &mut hetero.layers[0].moe.experts_gate_up.as_mut().unwrap()[1];
    e1.rank = 3;
    e1.a = vec![0.0; e1.rank * e1.in_dim];
    e1.b = vec![0.0; e1.out_dim * e1.rank];
    let hetero_path = dir.join("hetero.drsklr02");
    hetero.save_to_file(&hetero_path).unwrap();
    assert!(Qwen4BackboneLora::load_from_file(&hetero_path, &model).is_err());

    // BackboneLoraOptimizer::step with accum_tokens == 0 returns 0.0 without stepping.
    let mut opt = BackboneLoraOptimizer::new(&adapter);
    let before_b = adapter.lm_head.b.clone();
    let gnorm = opt.step(&mut adapter, 0.1, 1.0);
    assert_eq!(gnorm, 0.0);
    assert_eq!(adapter.lm_head.b, before_b);
    assert!(opt.opt_b.iter().all(|s| s.step == 0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[should_panic(expected = "sorted non-decreasing")]
fn forward_hidden_at_positions_rejects_unsorted_positions_in_same_chunk() {
    let dir = make_temp_dir("unsorted_pos");
    build_synth_qwen4(&dir, false, &[0, 3]);
    let model = Qwen4Model::load(&dir).unwrap();
    let adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 5,
            include_routed_experts: false,
        },
    );
    let mut cache = model.new_cache();
    let mut out = vec![0.0_f32; 2 * model.config.hidden_size];
    let _ = fs::remove_dir_all(&dir);
    forward_hidden_at_positions_with_backbone_lora_into(
        &model,
        &adapter,
        &mut cache,
        &[1, 2, 3, 4],
        &[3, 1],
        &mut out,
    );
}

#[test]
fn train_opd_cli_validates_max_grad_norm_and_token_ids() {
    let dir = make_temp_dir("cli_validate");
    build_synth_qwen4(&dir, false, &[0, 3]);
    let bin = env!("CARGO_BIN_EXE_droska-infer");
    let out_p = dir.join("out.drsklr02");
    let ok_rollout = ScoredOpdRollout {
        task_id: "oob".into(),
        passed: false,
        token_ids: vec![1, 999, 3], // 999 >= vocab_size (32)
        assistant_mask: vec![false, false, true],
        student_logprobs: vec![-1.0],
        teacher_scores: vec![TokenTeacherScore {
            position: 1,
            target_token: 3,
            target_logprob: -1.0,
            log_z: 2.0,
            log_tail_z: None,
            top_k_ids: Vec::new(),
            top_k_logits: Vec::new(),
        }],
    };
    let jsonl = dir.join("oob.jsonl");
    fs::write(&jsonl, format!("{}\n", serde_json::to_string(&ok_rollout).unwrap())).unwrap();

    // Reject --max-grad-norm 0.0
    let st_zero = Command::new(bin)
        .args([
            "train-opd",
            "--model-dir", dir.to_str().unwrap(),
            "--rollouts", jsonl.to_str().unwrap(),
            "--out-adapter", out_p.to_str().unwrap(),
            "--mode", "scalar-rkl",
            "--max-grad-norm", "0.0",
        ])
        .status()
        .unwrap();
    assert!(!st_zero.success());

    // Reject token_ids >= vocab_size
    let st_oob = Command::new(bin)
        .args([
            "train-opd",
            "--model-dir", dir.to_str().unwrap(),
            "--rollouts", jsonl.to_str().unwrap(),
            "--out-adapter", out_p.to_str().unwrap(),
            "--mode", "scalar-rkl",
            "--max-grad-norm", "1.0",
        ])
        .status()
        .unwrap();
    assert!(!st_oob.success());

    let _ = fs::remove_dir_all(&dir);
}

fn build_synth_qwen4_multi_ple(dir: &Path) {
    let vocab = 32usize;
    let hidden = 8usize;
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 4usize;
    let n_layers = 4usize;
    let l_conv_k = 4usize;
    let l_nk = 2usize;
    let l_nv = 4usize;
    let l_dk = 4usize;
    let l_dv = 4usize;
    let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
    let val_dim = l_nv * l_dv;
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 8usize;
    let o_in = n_q * hd;
    let q_out = o_in * 2;
    let kv_out = n_kv * hd;
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = 4usize;
    let i_qk_out = (i_nq + i_kv) * i_hd;
    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 6usize;
    let i_sh = 6usize;
    let ple_dim = 8usize;

    // 1-indexed `ple_layer_ids: [2, 3]` -> 0-indexed layers 1 and 2 both have PLE with distinct ngram shards.
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "dropped_attn_layers": [],
            "rms_norm_eps": 1e-5,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2, 3],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 2,
            "eos_token_id": vocab - 1,
            "linear_conv_kernel_dim": l_conv_k,
            "linear_key_head_dim": l_dk,
            "linear_value_head_dim": l_dv,
            "linear_num_key_heads": l_nk,
            "linear_num_value_heads": l_nv,
            "output_gate_type": "sigmoid",
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": i_nq,
            "indexer_kv_heads": i_kv,
            "indexer_head_dim": i_hd,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 400u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed(), 0.3);
    tb.add_bf16("lm_head.weight", vec![vocab, hidden], next_seed(), 0.25);
    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed(), 0.2);
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_hidden], next_seed(), 0.25);
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_hidden, hc_lowrank], next_seed(), 0.25);

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        if l == 1 || l == 2 {
            tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, ple_dim], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, ple_dim], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed(), 0.2);
            // Identical multipliers/offsets so identical global row tags collide if a row cache is shared across layers.
            tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &[7, 11, 13, 17]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &[0, 7, 18, 31]);
            // Distinct shard seeds so layer 1 and layer 2 have completely different embedding rows.
            let shard_seed_base = if l == 1 { 10_000 } else { 90_000 };
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
                vec![24, 2],
                shard_seed_base,
                0.5,
            );
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"),
                vec![24, 2],
                shard_seed_base + 1,
                0.5,
            );
        }

        tb.add_bf16(format!("{lp}.attn_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed(), 0.2);
        tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.attn_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed(), 0.2);
        if l < 3 {
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![hidden, val_dim], next_seed(), 0.25);
        } else {
            tb.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![q_out, hidden], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![kv_out, hidden], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![kv_out, hidden], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, o_in], next_seed(), 0.25);
            tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![i_qk_out, hidden], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed(), 0.2);
            tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed(), 0.2);
        }

        tb.add_bf16(format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed(), 0.2);
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed(), 0.2);
        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed(), 0.3);
        tb.add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed(), 0.25);
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed(), 0.2);
    }

    tb.write(&dir.join("model.safetensors"));
}

#[test]
fn multi_ple_layers_have_isolated_row_caches_and_match_forward_and_fd() {
    let dir = make_temp_dir("multi_ple");
    build_synth_qwen4_multi_ple(&dir);
    let model = Qwen4Model::load(&dir).unwrap();
    assert_eq!(model.config.ple_layer_ids, vec![2, 3]);

    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 17,
            include_routed_experts: false,
        },
    );
    assert!(adapter.layers[1].ple.is_some());
    assert!(adapter.layers[2].ple.is_some());
    let tokens = [2u32, 5, 11, 4, 8, 13, 6];
    let vocab = model.config.lm_head_vocab_size;

    // Zero-LoRA forward parity against `Qwen4Model::forward_logits_batch_into`.
    let mut cache = model.new_cache();
    let mut ref_logits = vec![0.0_f32; tokens.len() * vocab];
    model.forward_logits_batch_into(&mut cache, &tokens, &mut ref_logits);
    let mut got_logits = vec![0.0_f32; tokens.len() * vocab];
    forward_logits_batch_with_backbone_lora(&model, &adapter, &tokens, &mut got_logits);
    let max_diff = ref_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-4, "multi-PLE forward max_diff={max_diff}");

    // Finite-difference parity on both PLE layers confirms zero cross-layer LocalPleRowCache poisoning.
    randomize_lora_b(&mut adapter, 33, 0.08);
    let targets = build_teacher_targets_from_model(&model, &tokens, &[1, 3, 5], 4);
    let mode = OpdLossMode::TopKHybridKl {
        fkl_weight: 0.5,
        temperature: 1.1,
    };
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "multi_ple/l1.ple.key",
        |a| &mut a.layers[1].ple.as_mut().unwrap().key_proj,
        1,
        2,
    );
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "multi_ple/l1.ple.value",
        |a| &mut a.layers[1].ple.as_mut().unwrap().value_proj,
        0,
        1,
    );
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "multi_ple/l2.ple.key",
        |a| &mut a.layers[2].ple.as_mut().unwrap().key_proj,
        1,
        2,
    );
    check_lora_fd(
        &model,
        &mut adapter,
        &tokens,
        &targets,
        mode,
        "multi_ple/l2.ple.value",
        |a| &mut a.layers[2].ple.as_mut().unwrap().value_proj,
        0,
        1,
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn optimizer_step_skips_non_finite_grads_preserving_weights_and_momentum() {
    use droska_infer::train::MuonAllState;

    let dir = make_temp_dir("opt_nonfinite");
    build_synth_qwen4(&dir, false, &[0, 3]);
    let model = Qwen4Model::load(&dir).unwrap();
    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 13,
            include_routed_experts: false,
        },
    );
    randomize_lora_b(&mut adapter, 29, 0.05);
    let mut opt = BackboneLoraOptimizer::new(&adapter);

    let tokens = [1u32, 4, 7, 10, 13];
    let targets = build_teacher_targets_from_model(&model, &tokens, &[1, 3], 4);
    let mode = OpdLossMode::TopKHybridKl {
        fkl_weight: 0.5,
        temperature: 1.0,
    };

    // Step 1 with real finite gradients so weights and momentum buffers are populated.
    let _ = opt.accumulate_opd_sequence(&model, &mut adapter, &tokens, &targets, mode);
    let gn1 = opt.step(&mut adapter, 0.02, 1.0);
    assert!(gn1.is_finite() && gn1 > 0.0);
    assert!(opt.opt_b.iter().all(|s| s.step == 1));

    let snapshot_weights = |a: &Qwen4BackboneLora| -> Vec<(Vec<u32>, Vec<u32>)> {
        let mut out = Vec::new();
        a.visit_named(|_, m| {
            out.push((
                m.a.iter().map(|v| v.to_bits()).collect(),
                m.b.iter().map(|v| v.to_bits()).collect(),
            ));
        });
        out
    };
    let snapshot_opt_a = |o: &BackboneLoraOptimizer| -> Vec<Vec<u32>> {
        o.opt_a
            .iter()
            .map(|s| match s {
                MuonAllState::Matrix2D { momentum_buf, .. }
                | MuonAllState::Diagonal1D { momentum_buf } => {
                    momentum_buf.iter().map(|v| v.to_bits()).collect()
                }
            })
            .collect()
    };
    let snapshot_opt_b = |o: &BackboneLoraOptimizer| -> Vec<(u64, Vec<u32>, Vec<u32>)> {
        o.opt_b
            .iter()
            .map(|s| {
                (
                    s.step,
                    s.m.iter().map(|v| v.to_bits()).collect(),
                    s.v.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect()
    };

    let w_before = snapshot_weights(&adapter);
    let a_mom_before = snapshot_opt_a(&opt);
    let b_state_before = snapshot_opt_b(&opt);

    for bad in [f32::NAN, f32::INFINITY] {
        opt.zero_grad(&mut adapter);
        adapter.lm_head.grad_b[0] = bad;
        opt.accum_tokens = 1;
        let gn = opt.step(&mut adapter, 0.02, 1.0);
        assert!(!gn.is_finite(), "expected non-finite grad_norm for {bad}, got {gn}");
        assert_eq!(opt.accum_tokens, 0);
        assert_eq!(snapshot_weights(&adapter), w_before);
        assert_eq!(snapshot_opt_a(&opt), a_mom_before);
        assert_eq!(snapshot_opt_b(&opt), b_state_before);
    }

    let _ = fs::remove_dir_all(&dir);
}
