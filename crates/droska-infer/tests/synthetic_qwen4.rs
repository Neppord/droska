use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use droska_infer::error::InferError;
use droska_infer::generate::{ChatSession, SamplingConfig, generate};
use droska_infer::hebbian::{HebbianConfig, HebbianDownAdapter};
use droska_infer::model::Qwen4Model;
use droska_infer::ops::{bf16_to_f32, f32_to_bf16};
use droska_infer::quant::{
    FWHT_REG_D4_BLOCK_BYTES, FWHT_REG_D4_SUPER_BLOCK, FWHT_W4_BLOCK_BYTES, FWHT_W4_GROUP,
    FwhtRegD4Codebook, fwht_f32, fwht_reg_d4_row_bytes, fwht_w4_row_bytes,
};
use droska_infer::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
mod common;

use droska_infer::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};

fn b64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i] as u32;
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if i + 1 < bytes.len() { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if i + 2 < bytes.len() { TABLE[(n & 63) as usize] as char } else { '=' });
        i += 3;
    }
    out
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

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64) {
        self.add_bf16_scaled(name, shape, seed, 1.0);
    }

    fn add_bf16_scaled(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        seed: u64,
        scale: f32,
    ) {
        let numel: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(numel * 2);
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..numel {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let raw = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let f = ((((raw & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.25) * scale;
            bytes.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
        }
        self.tensors.insert(name.into(), ("BF16", shape, bytes));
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

    fn add_bf16_raw(&mut self, name: impl Into<String>, shape: Vec<usize>, bytes: Vec<u8>) {
        self.tensors.insert(name.into(), ("BF16", shape, bytes));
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
        let hlen = (hdr_bytes.len() as u64).to_le_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + blobs.len());
        file_bytes.extend_from_slice(&hlen);
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&blobs);
        fs::write(path, file_bytes).unwrap();
    }
}

fn build_synthetic_checkpoint(dir: &Path) {
    build_synthetic_checkpoint_with_lm_head_scale(dir, 1.0);
}

fn build_synthetic_checkpoint_with_lm_head_scale(dir: &Path, lm_head_scale: f32) {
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
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = 4usize;
    let i_budget = 8usize;
    let i_comp = 4usize;

    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 6usize;
    let i_sh = 6usize;

    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rms_norm_eps": 1e-6,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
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
            "indexer_budget": i_budget,
            "indexer_compress_ratio": i_comp,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [vocab - 2, vocab - 1] }).to_string(),
    )
    .unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 1u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16_scaled("lm_head.weight", vec![vocab, hidden], next_seed(), lm_head_scale);

    // Final HC mixer
    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_hidden, hc_lowrank], next_seed());

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            tb.add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
        }

        if l == 1 {
            tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed());
            tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            let vocabs = [7_i64, 11, 13, 17];
            let offsets = [0_i64, 7, 18, 31];
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &vocabs);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &offsets);
            // Total 48 rows split across 2 shards of [24, 2]
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"), vec![24, 2], next_seed());
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"), vec![24, 2], next_seed());
        }

        if l < 3 {
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed());
            tb.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![hidden, val_dim], next_seed());
        } else {
            tb.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
        }

        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());
    }

    tb.write(&dir.join("model.safetensors"));
}

#[test]
fn synthetic_qwen4_forward_and_qsa_budget_crossing() {
    let dir = common::TestTempDir::new("model");
    build_synthetic_checkpoint(&dir);

    let model = Qwen4Model::load(&dir).unwrap();
    let mut cache_a = model.new_cache();
    let mut cache_b = model.new_cache();

    // Step across 12 tokens (including EOS=31 in the middle and crossing indexer_budget=8)
    let prompt = [1u32, 5, 12, 31, 7, 9, 2, 18, 22, 4, 15, 29];
    for &tok in &prompt {
        let mut trace_a = Vec::new();
        let mut trace_b = Vec::new();
        let ha = model.forward_hidden_traced(&mut cache_a, tok, |l, h| {
            assert_eq!(h.len(), 16);
            assert!(h.iter().all(|v| v.is_finite()), "non-finite layer {l} state");
            trace_a.push(h.to_vec());
        });
        let hb = model.forward_hidden_traced(&mut cache_b, tok, |_, h| {
            trace_b.push(h.to_vec());
        });
        assert_eq!(ha, hb);
        assert_eq!(trace_a, trace_b);

        let logits = model.logits(&ha);
        assert_eq!(logits.len(), 32);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    assert_eq!(cache_a.seq_len(), 12);

}

#[test]
fn synthetic_qwen4_generate_and_utf8_streaming() {
    let dir = common::TestTempDir::new("gen");
    build_synthetic_checkpoint(&dir);

    // Build a 32-token BPE vocab where tokens 0..29 cover ASCII + UTF-8 bytes
    let mut vocab_bytes: Vec<&[u8]> = vec![
        b" ", b"a", b"b", b"c", b"d", b"e", b"f", b"g", b"h", b"i", b"j", b"k", b"l", b"m",
        b"n", b"o", b"p", b"q", b"r", b"s", b"t", b"u", b"v", b"w", b"x", b"y", b"z",
        b"\xe2\x82", b"\xac", b"!",
    ];
    while vocab_bytes.len() < 30 {
        vocab_bytes.push(b"?");
    }
    let lines: Vec<String> = vocab_bytes
        .iter()
        .enumerate()
        .map(|(i, b)| format!("{} {i}", b64_encode(b)))
        .collect();
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "30": { "content": "<|im_end|>" },
                "31": { "content": "<|endoftext|>" }
            }
        })
        .to_string(),
    )
    .unwrap();

    let model = Qwen4Model::load(&dir).unwrap();
    let tok = Qwen4Tokenizer::load(&dir).unwrap();

    // Verify greedy determinism and streaming callback matches concatenated output
    let mut cache1 = model.new_cache();
    let mut cache2 = model.new_cache();
    let prompt_ids = tok.tokenize_segment("ab", false).unwrap();
    let mut streamed1 = String::new();
    let stats1 = generate(
        &model,
        &tok,
        &mut cache1,
        &prompt_ids,
        6,
        &SamplingConfig::greedy(),
        |chunk| streamed1.push_str(chunk),
    )
    .unwrap();
    let mut streamed2 = String::new();
    let stats2 = generate(
        &model,
        &tok,
        &mut cache2,
        &prompt_ids,
        6,
        &SamplingConfig::greedy(),
        |chunk| streamed2.push_str(chunk),
    )
    .unwrap();
    assert_eq!(streamed1, stats1.text);
    assert_eq!(stats1.generated_ids, stats2.generated_ids);
    assert!(stats1.generated_tokens <= 6);

    // Verify seeded top-k/top-p sampling repeatability
    let sampled_cfg = SamplingConfig {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.9,
        presence_penalty: 0.0,
        abort_on_loop: false,
        seed: Some(12345),
        compute_logprobs: false,
        prompt_lookup_draft: 4,
    };
    let mut sc1 = model.new_cache();
    let mut sc2 = model.new_cache();
    let s1 = generate(&model, &tok, &mut sc1, &prompt_ids, 4, &sampled_cfg, |_| {}).unwrap();
    let s2 = generate(&model, &tok, &mut sc2, &prompt_ids, 4, &sampled_cfg, |_| {}).unwrap();
    assert_eq!(s1.generated_ids, s2.generated_ids);

    // Multi-turn ChatSession cache parity vs fresh full-sequence prefill (crossing indexer_budget=8)
    let p1 = [1u32, 2, 3, 4, 5];
    let p2 = [6u32, 7, 8, 9, 10, 11];
    let mut session = ChatSession::new(&model, &tok, Some(99)).unwrap();
    session.append_tokens(&p1).unwrap();
    let turn = session
        .generate_turn(3, &SamplingConfig::greedy(), |_| {})
        .unwrap();
    session.append_tokens(&p2).unwrap();
    let sess_logits = session.last_logits().unwrap().to_vec();

    let mut all_tokens = Vec::new();
    all_tokens.extend_from_slice(&p1);
    all_tokens.extend_from_slice(&turn.generated_ids);
    if let Some(stop) = turn.stop_token {
        all_tokens.push(stop);
    }
    all_tokens.extend_from_slice(&p2);
    assert_eq!(session.total_tokens(), all_tokens.len());

    let mut ref_cache = model.new_cache();
    for &t in &all_tokens[..all_tokens.len() - 1] {
        let _ = model.forward_hidden(&mut ref_cache, t);
    }
    let ref_logits = model.forward_logits(&mut ref_cache, all_tokens[all_tokens.len() - 1]);
    let max_diff = sess_logits
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "max_diff={max_diff}");

    // max_new_tokens == 0 preserves last_logits
    let noop_turn = session
        .generate_turn(0, &SamplingConfig::greedy(), |_| {})
        .unwrap();
    assert!(noop_turn.generated_ids.is_empty());
    assert_eq!(session.last_logits().unwrap(), sess_logits.as_slice());

    // ChatSession::from_cache restores cache cleanly and produces bit-identical continuation logits
    let kv_path = dir.join("session_cache.bin");
    session.cache().save_to_file(&kv_path).unwrap();
    let restored_cache = model.load_cache_from_file(&kv_path).unwrap();
    let mut restored_session =
        ChatSession::from_cache(&model, &tok, restored_cache, Some(99)).unwrap();
    assert_eq!(restored_session.total_tokens(), session.total_tokens());
    let next_tail = [12u32, 13];
    session.append_tokens(&next_tail).unwrap();
    restored_session.append_tokens(&next_tail).unwrap();
    assert_eq!(
        session.last_logits().unwrap(),
        restored_session.last_logits().unwrap()
    );

    // ChatSession::append_tokens_with_hebbian + generate_turn_with_hebbian match direct forward_logits_with_hebbian
    let h_cfg = HebbianConfig::default();
    let mut h_sess = HebbianDownAdapter::new(&model, h_cfg);
    let mut h_ref = HebbianDownAdapter::new(&model, h_cfg);
    let mut h_session = ChatSession::new(&model, &tok, Some(1)).unwrap();
    h_session
        .append_tokens_with_hebbian(&p1, Some(&mut h_sess))
        .unwrap();
    let h_turn = h_session
        .generate_turn_with_hebbian(2, &SamplingConfig::greedy(), Some(&mut h_sess), |_| {})
        .unwrap();
    let mut h_ref_cache = model.new_cache();
    let mut h_ref_logits = Vec::new();
    for &t in &p1 {
        h_ref_logits = model.forward_logits_with_hebbian(&mut h_ref_cache, t, &mut h_ref);
    }
    let mut h_ref_gen = Vec::new();
    for _ in 0..2 {
        let next = droska_infer::generate::argmax_first(&h_ref_logits);
        h_ref_gen.push(next);
        h_ref_logits = model.forward_logits_with_hebbian(&mut h_ref_cache, next, &mut h_ref);
    }
    assert_eq!(h_turn.generated_ids, h_ref_gen);

    // generate_with_prefix_reuse reports full prompt_tokens and matches fresh generate
    let prefix_prompt = [1u32, 2, 3, 4];
    let full_prompt = [1u32, 2, 3, 4, 5, 6];
    let mut reuse_cache = model.new_cache();
    for &t in &prefix_prompt {
        let _ = model.forward_hidden(&mut reuse_cache, t);
    }
    let reused = droska_infer::generate::generate_with_prefix_reuse(
        &model,
        &tok,
        &mut reuse_cache,
        &full_prompt,
        3,
        &SamplingConfig::greedy(),
        |_| {},
    )
    .unwrap();
    let mut fresh_cache = model.new_cache();
    let fresh = generate(
        &model,
        &tok,
        &mut fresh_cache,
        &full_prompt,
        3,
        &SamplingConfig::greedy(),
        |_| {},
    )
    .unwrap();
    assert_eq!(reused.prompt_tokens, full_prompt.len());
    assert_eq!(reused.generated_ids, fresh.generated_ids);

}

#[test]
fn synthetic_qwen4_lora_sft_grpo_and_checkpoint() {
    use droska_infer::lora::{
        LoraConfig, LoraOptimizer, Qwen4LoraAdapter, grpo_step_lora, sft_step_lora,
    };

    let dir = common::TestTempDir::new("lora");
    build_synthetic_checkpoint(&dir);

    let model = Qwen4Model::load(&dir).unwrap();

    // 1. SFT loss decreases monotonically on masked sequence
    let mut adapter = Qwen4LoraAdapter::new(
        &model,
        LoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 7,
        },
    );
    let mut opt = LoraOptimizer::new(&adapter);
    let inputs = [1u32, 2, 3, 4];
    let targets = [u32::MAX, u32::MAX, 5, 6]; // mask prompt tokens

    let (loss0, _) = sft_step_lora(&model, &mut adapter, &mut opt, &inputs, &targets, u32::MAX, 0.05, 1.0);
    let mut last_loss = loss0;
    for _ in 0..15 {
        let (l, _) = sft_step_lora(&model, &mut adapter, &mut opt, &inputs, &targets, u32::MAX, 0.05, 1.0);
        last_loss = l;
    }
    assert!(
        last_loss < loss0 * 0.5,
        "expected SFT loss to drop: loss0={loss0} last_loss={last_loss}"
    );

    // 2. Binary DRSKKV01-style DRSKLR01 checkpoint save/load roundtrip + malformed rejection
    let ckpt_path = dir.join("lora_ckpt.bin");
    adapter.save_to_file(&ckpt_path).unwrap();
    let reloaded = Qwen4LoraAdapter::load_from_file(&ckpt_path).unwrap();
    assert_eq!(reloaded.lm_head.a, adapter.lm_head.a);
    assert_eq!(reloaded.lm_head.b, adapter.lm_head.b);

    let bad_lora = dir.join("lora_bad.bin");
    let raw_lora = fs::read(&ckpt_path).unwrap();
    fs::write(&bad_lora, &raw_lora[..raw_lora.len() - 4]).unwrap();
    assert!(Qwen4LoraAdapter::load_from_file(&bad_lora).is_err());

    // All-masked SFT skips optimizer step (weights unchanged)
    let a_before = adapter.lm_head.a.clone();
    let b_before = adapter.lm_head.b.clone();
    let (masked_loss, masked_gnorm) = sft_step_lora(
        &model,
        &mut adapter,
        &mut opt,
        &inputs,
        &[u32::MAX; 4],
        u32::MAX,
        0.05,
        1.0,
    );
    assert_eq!(masked_loss, 0.0);
    assert_eq!(masked_gnorm, 0.0);
    assert_eq!(adapter.lm_head.a, a_before);
    assert_eq!(adapter.lm_head.b, b_before);

    // 3. GRPO positive-advantage step increases trajectory log-probability
    let mut rl_adapter = Qwen4LoraAdapter::new(&model, LoraConfig::default());
    let mut rl_opt = LoraOptimizer::new(&rl_adapter);
    let prompt = [1u32, 2, 3];
    let gen_ids = [4u32, 5, 6];
    let old_lps = [-2.0_f32; 3];
    let (_, _, lp_before) = grpo_step_lora(
        &model,
        &mut rl_adapter,
        &mut rl_opt,
        &prompt,
        &gen_ids,
        &old_lps,
        &old_lps,
        1.0,
        0.2,
        0.01,
        0.05,
        1.0,
    );
    let (_, _, lp_after) = grpo_step_lora(
        &model,
        &mut rl_adapter,
        &mut rl_opt,
        &prompt,
        &gen_ids,
        &old_lps,
        &old_lps,
        1.0,
        0.2,
        0.01,
        0.05,
        1.0,
    );
    assert!(
        lp_after > lp_before,
        "expected positive-advantage GRPO step to increase logprob: before={lp_before} after={lp_after}"
    );

    // 4. DecodeCache save/load to disk produces bit-identical continuation logits
    let mut cache_orig = model.new_cache();
    for &t in &[1u32, 2, 3, 4, 5, 6] {
        let _ = model.forward_hidden(&mut cache_orig, t);
    }
    let kv_path = dir.join("kv_snapshot.bin");
    cache_orig.save_to_file(&kv_path).unwrap();
    let mut cache_reloaded = model.load_cache_from_file(&kv_path).unwrap();
    assert_eq!(cache_reloaded.seq_len(), cache_orig.seq_len());
    assert_eq!(cache_reloaded.fed_tokens(), cache_orig.fed_tokens());

    let logits_orig = model.forward_logits(&mut cache_orig, 7);
    let logits_reloaded = model.forward_logits(&mut cache_reloaded, 7);
    assert_eq!(logits_orig, logits_reloaded);

    // Malformed DRSKKV01 cache files are rejected cleanly without OOM or panic
    let valid_kv = fs::read(&kv_path).unwrap();
    let trunc_path = dir.join("kv_trunc.bin");
    fs::write(&trunc_path, &valid_kv[..valid_kv.len() - 4]).unwrap();
    assert!(model.load_cache_from_file(&trunc_path).is_err());

    let trailing_path = dir.join("kv_trailing.bin");
    let mut trailing = valid_kv.clone();
    trailing.push(0xAA);
    fs::write(&trailing_path, &trailing).unwrap();
    assert!(model.load_cache_from_file(&trailing_path).is_err());

    let huge_path = dir.join("kv_huge.bin");
    let mut huge = Vec::new();
    huge.extend_from_slice(b"DRSKKV01");
    huge.extend_from_slice(&1u32.to_le_bytes());
    huge.extend_from_slice(&1u64.to_le_bytes());
    huge.extend_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&huge_path, &huge).unwrap();
    assert!(model.load_cache_from_file(&huge_path).is_err());

    let mismatch_path = dir.join("kv_mismatch.bin");
    let mut mismatch = valid_kv.clone();
    // Overwrite `pos` (offset 12..20) to disagree with `fed_tokens.len()`
    mismatch[12..20].copy_from_slice(&999u64.to_le_bytes());
    fs::write(&mismatch_path, &mismatch).unwrap();
    assert!(model.load_cache_from_file(&mismatch_path).is_err());

}

#[test]
fn synthetic_qwen4_hebbian_down_proj_online_learning() {
    let dir = common::TestTempDir::new("hebbian");
    build_synthetic_checkpoint(&dir);

    let model = Qwen4Model::load(&dir).unwrap();

    // Adjoint identity: <lm_head @ x, v> == <x, lm_head^T @ v>.
    let x: Vec<f32> = (0..model.config.hidden_size)
        .map(|i| ((i as f32) * 0.37).sin())
        .collect();
    let v: Vec<f32> = (0..model.config.vocab_size)
        .map(|i| ((i as f32) * 0.19).cos())
        .collect();
    let lm_x = model.logits(&x);
    let mut lmt_v = vec![0.0_f32; model.config.hidden_size];
    model.lm_head_transpose_into(&v, &mut lmt_v);
    let lhs: f32 = lm_x.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
    let rhs: f32 = x.iter().zip(lmt_v.iter()).map(|(&a, &b)| a * b).sum();
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "lm_head transpose adjoint mismatch: lhs={lhs} rhs={rhs}"
    );

    // Baseline logits without Hebbian adapter (must stay invariant).
    let mut base_cache_before = model.new_cache();
    let _ = model.forward_hidden(&mut base_cache_before, 1);
    let base_logits_before = model.forward_logits(&mut base_cache_before, 2);

    let mut adapter = HebbianDownAdapter::new(
        &model,
        HebbianConfig {
            last_n_layers: 2,
            lr: 0.5,
            decay: 1.0,
            scale: 1.0,
            min_loss_threshold: 0.0,
            eps: 1e-5,
        },
    );
    assert_eq!(adapter.layers.len(), 2);

    // Online Hebbian adaptation on a repeated (1, 2 -> 9) pattern.
    let target_token = 9u32;
    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    let mut last_logits = Vec::new();
    for step in 0..50 {
        let mut cache = model.new_cache();
        let _ = model.forward_hidden_with_hebbian(&mut cache, 1, &mut adapter);
        let logits = model.forward_logits_with_hebbian(&mut cache, 2, &mut adapter);
        let loss = adapter.update_from_target_token(&model, &logits, target_token);
        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;
        last_logits = logits;
    }
    let argmax = last_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert!(
        last_loss < first_loss,
        "expected Hebbian online updates to reduce target loss: first={first_loss} last={last_loss}"
    );
    assert!(
        last_logits[target_token as usize] > base_logits_before[target_token as usize],
        "expected target logit to increase: before={} after={}",
        base_logits_before[target_token as usize],
        last_logits[target_token as usize]
    );
    assert_eq!(
        argmax, target_token,
        "expected target token {target_token} to become argmax, got {argmax} (last_loss={last_loss})"
    );

    // Base model weights remain untouched.
    let mut base_cache_after = model.new_cache();
    let _ = model.forward_hidden(&mut base_cache_after, 1);
    let base_logits_after = model.forward_logits(&mut base_cache_after, 2);
    assert_eq!(base_logits_before, base_logits_after);

    // Save & reload binary checkpoint produces bit-identical adapted logits.
    let ckpt_path = dir.join("hebbian_down.bin");
    adapter.save_to_file(&ckpt_path).unwrap();
    let mut reloaded = HebbianDownAdapter::load_from_file(&ckpt_path).unwrap();

    let mut c1 = model.new_cache();
    let _ = model.forward_hidden_with_hebbian(&mut c1, 1, &mut adapter);
    let logits_a = model.forward_logits_with_hebbian(&mut c1, 2, &mut adapter);

    let mut c2 = model.new_cache();
    let _ = model.forward_hidden_with_hebbian(&mut c2, 1, &mut reloaded);
    let logits_b = model.forward_logits_with_hebbian(&mut c2, 2, &mut reloaded);
    assert_eq!(logits_a, logits_b);

    // Cosine similarity tracks the running mean activation signature.
    let mean_h = adapter.layers[0].mean_h.clone();
    let neg_h: Vec<f32> = mean_h.iter().map(|&x| -x).collect();
    let sim_self = adapter.layers[0].cosine_similarity(&mean_h);
    let sim_neg = adapter.layers[0].cosine_similarity(&neg_h);
    assert!(sim_self > 0.99, "expected self similarity > 0.99, got {sim_self}");
    assert!(
        sim_neg < sim_self && sim_neg < -0.99,
        "expected negated similarity < -0.99, got {sim_neg}"
    );

    // Merging identical adapters preserves delta, mean_h, and update_count.
    let merged = HebbianDownAdapter::merge_disjoint(&[&adapter, &reloaded], &[0.5, 0.5]).unwrap();
    assert_eq!(merged.layers.len(), adapter.layers.len());
    for (m, a) in merged.layers.iter().zip(adapter.layers.iter()) {
        for (&mv, &av) in m.delta.iter().zip(a.delta.iter()) {
            assert!((mv - av).abs() < 1e-6);
        }
        for (&mv, &av) in m.mean_h.iter().zip(a.mean_h.iter()) {
            assert!((mv - av).abs() < 1e-6);
        }
        assert_eq!(m.update_count, a.update_count);
    }

}

#[test]
fn synthetic_qwen4_hebbian_converges_to_low_loss_at_realistic_logit_scale() {
    let dir = common::TestTempDir::new("hebbian_scaled");
    build_synthetic_checkpoint_with_lm_head_scale(&dir, 20.0);

    let model = Qwen4Model::load(&dir).unwrap();
    let mut adapter = HebbianDownAdapter::new(
        &model,
        HebbianConfig {
            last_n_layers: 2,
            lr: 0.1,
            decay: 1.0,
            scale: 1.0,
            min_loss_threshold: 0.0,
            eps: 1e-5,
        },
    );

    let target_token = 9u32;
    let mut first_loss = 0.0_f32;
    let mut loss_at_10 = 0.0_f32;
    let mut last_loss = 0.0_f32;
    let mut last_logits = Vec::new();
    for step in 0..50 {
        let mut cache = model.new_cache();
        let _ = model.forward_hidden_with_hebbian(&mut cache, 1, &mut adapter);
        let logits = model.forward_logits_with_hebbian(&mut cache, 2, &mut adapter);
        let loss = adapter.update_from_target_token(&model, &logits, target_token);
        if step == 0 {
            first_loss = loss;
        } else if step == 10 {
            loss_at_10 = loss;
        }
        last_loss = loss;
        last_logits = logits;
    }

    let argmax = last_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert!(
        loss_at_10 < 1.0,
        "expected rapid initial drop at realistic lm_head scale: first={first_loss} loss_at_10={loss_at_10}"
    );
    assert!(
        last_loss < loss_at_10 && last_loss < 0.75,
        "expected continued convergence without stalling: first={first_loss} loss_at_10={loss_at_10} last={last_loss}"
    );
    assert_eq!(
        argmax, target_token,
        "expected target token {target_token} to become argmax, got {argmax} (last_loss={last_loss})"
    );

}

#[test]
fn synthetic_qwen4_hebbian_gating_merge_and_checkpoint_validation() {
    let dir = common::TestTempDir::new("hebbian_edge");
    build_synthetic_checkpoint(&dir);

    let model = Qwen4Model::load(&dir).unwrap();

    // Surprise gating skips update and clears has_last_h.
    let mut gated = HebbianDownAdapter::new(
        &model,
        HebbianConfig {
            last_n_layers: 2,
            lr: 0.5,
            decay: 1.0,
            scale: 1.0,
            min_loss_threshold: 100.0,
            eps: 1e-5,
        },
    );
    let mut g_cache = model.new_cache();
    let _ = model.forward_hidden_with_hebbian(&mut g_cache, 1, &mut gated);
    let g_logits = model.forward_logits_with_hebbian(&mut g_cache, 2, &mut gated);
    let _ = gated.update_from_target_token(&model, &g_logits, 9);
    for layer in &gated.layers {
        assert_eq!(layer.update_count, 0);
        assert!(layer.delta.iter().all(|&v| v == 0.0));
    }
    let second_call = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gated.update_from_target_token(&model, &g_logits, 9)
    }));
    assert!(
        second_call.is_err(),
        "expected panic because surprise gating must clear has_last_h"
    );

    // Non-zero delta is applied even when update_count == 0.
    let mut base_cache = model.new_cache();
    let _ = model.forward_hidden(&mut base_cache, 1);
    let base_logits = model.forward_logits(&mut base_cache, 2);

    let mut manual = HebbianDownAdapter::new(&model, HebbianConfig::default());
    manual.layers[0].delta[0] = 2.0;
    assert_eq!(manual.layers[0].update_count, 0);
    let mut m_cache = model.new_cache();
    let _ = model.forward_hidden_with_hebbian(&mut m_cache, 1, &mut manual);
    let manual_logits = model.forward_logits_with_hebbian(&mut m_cache, 2, &mut manual);
    assert_ne!(manual_logits, base_logits);

    // Merging two distinct adapters with positive and signed weights.
    let cfg = HebbianConfig {
        last_n_layers: 2,
        lr: 0.5,
        decay: 1.0,
        scale: 1.0,
        min_loss_threshold: 0.0,
        eps: 1e-5,
    };
    let mut adapter_a = HebbianDownAdapter::new(&model, cfg);
    let mut adapter_b = HebbianDownAdapter::new(&model, cfg);
    for _ in 0..6 {
        let mut ca = model.new_cache();
        let _ = model.forward_hidden_with_hebbian(&mut ca, 1, &mut adapter_a);
        let la = model.forward_logits_with_hebbian(&mut ca, 2, &mut adapter_a);
        adapter_a.update_from_target_token(&model, &la, 9);

        let mut cb = model.new_cache();
        let _ = model.forward_hidden_with_hebbian(&mut cb, 3, &mut adapter_b);
        let lb = model.forward_logits_with_hebbian(&mut cb, 4, &mut adapter_b);
        adapter_b.update_from_target_token(&model, &lb, 11);
    }

    let merged_pos =
        HebbianDownAdapter::merge_disjoint(&[&adapter_a, &adapter_b], &[0.6, 0.4]).unwrap();
    for ((m, a), b) in merged_pos
        .layers
        .iter()
        .zip(adapter_a.layers.iter())
        .zip(adapter_b.layers.iter())
    {
        for ((&mv, &av), &bv) in m.delta.iter().zip(a.delta.iter()).zip(b.delta.iter()) {
            assert!((mv - (0.6 * av + 0.4 * bv)).abs() < 1e-6);
        }
        for ((&mv, &av), &bv) in m.mean_h.iter().zip(a.mean_h.iter()).zip(b.mean_h.iter()) {
            assert!((mv - (0.6 * av + 0.4 * bv)).abs() < 1e-6);
        }
        assert!(m.update_count > 0);
    }

    let merged_signed =
        HebbianDownAdapter::merge_disjoint(&[&adapter_a, &adapter_b], &[1.0, -1.0]).unwrap();
    for ((m, a), b) in merged_signed
        .layers
        .iter()
        .zip(adapter_a.layers.iter())
        .zip(adapter_b.layers.iter())
    {
        for ((&mv, &av), &bv) in m.delta.iter().zip(a.delta.iter()).zip(b.delta.iter()) {
            assert!((mv - (av - bv)).abs() < 1e-6);
        }
        assert!(m.mean_h.iter().all(|v| v.is_finite()));
        assert!(m.mean_h.iter().any(|&v| v != 0.0));
    }

    let mut diff_scale = HebbianDownAdapter::new(
        &model,
        HebbianConfig {
            scale: 2.0,
            ..cfg
        },
    );
    diff_scale.layers[0].delta[0] = 1.0;
    assert!(matches!(
        HebbianDownAdapter::merge_disjoint(&[&adapter_a, &diff_scale], &[0.5, 0.5]),
        Err(InferError::InvalidConfig(_))
    ));

    // Binary checkpoint validation rejects corrupt headers, lengths, duplicates, and NaNs.
    let valid_path = dir.join("valid_hebbian.bin");
    adapter_a.save_to_file(&valid_path).unwrap();
    let valid_bytes = fs::read(&valid_path).unwrap();

    let bad_path = dir.join("bad_hebbian.bin");
    let assert_rejected = |bytes: &[u8], label: &str| {
        fs::write(&bad_path, bytes).unwrap();
        assert!(
            HebbianDownAdapter::load_from_file(&bad_path).is_err(),
            "expected checkpoint validation failure for {label}"
        );
    };

    let mut bad_magic = valid_bytes.clone();
    bad_magic[0] = b'X';
    assert_rejected(&bad_magic, "bad magic");

    let mut bad_version = valid_bytes.clone();
    bad_version[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert_rejected(&bad_version, "unsupported version");

    let truncated = &valid_bytes[..valid_bytes.len() - 4];
    assert_rejected(truncated, "truncated file");

    let mut bad_delta_len = valid_bytes.clone();
    let orig_delta_len = u64::from_le_bytes(bad_delta_len[80..88].try_into().unwrap());
    bad_delta_len[80..88].copy_from_slice(&(orig_delta_len + 1).to_le_bytes());
    assert_rejected(&bad_delta_len, "delta_len mismatch");

    let mut dup_layer = valid_bytes.clone();
    let layer0_idx = dup_layer[48..56].to_vec();
    let hidden = u64::from_le_bytes(dup_layer[56..64].try_into().unwrap()) as usize;
    let inter = u64::from_le_bytes(dup_layer[64..72].try_into().unwrap()) as usize;
    let layer1_offset = 88 + hidden * inter * 4 + 8 + inter * 4;
    dup_layer[layer1_offset..layer1_offset + 8].copy_from_slice(&layer0_idx);
    assert_rejected(&dup_layer, "duplicate layer_idx");

    let mut nan_delta = valid_bytes;
    nan_delta[88..92].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_rejected(&nan_delta, "NaN in delta");

}

#[test]
#[ignore]
fn real_qwen4_forward_matches_pytorch_reference() {
    let snap = resolve_hf_snapshot(DEFAULT_MODEL_REPO).unwrap();
    let tok = Qwen4Tokenizer::load(&snap).unwrap();
    let model = Qwen4Model::load(&snap).unwrap();
    let mut cache = model.new_cache();

    let input_ids = [760u32, 6511, 314, 9338, 369]; // "The capital of France is"
    for &id in &input_ids[..input_ids.len() - 1] {
        let _ = model.forward_hidden(&mut cache, id);
    }

    let watched = [0usize, 1, 2, 3, 19, 39];
    let final_h = model.forward_hidden_traced(&mut cache, input_ids[input_ids.len() - 1], |l, h| {
        if watched.contains(&l) {
            let l2: f32 = h.iter().map(|&v| v * v).sum::<f32>().sqrt();
            eprintln!("Layer {:2}: l2={:.6}, first5={:?}", l, l2, &h[..5]);
        }
    });
    let final_l2: f32 = final_h.iter().map(|&v| v * v).sum::<f32>().sqrt();
    eprintln!("Final hidden: l2={:.6}, first5={:?}", final_l2, &final_h[..5]);

    let logits = model.logits(&final_h);
    let mut indexed: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    for &(id, logit) in indexed.iter().take(5) {
        let piece = tok.decode(&[id as u32]).unwrap();
        eprintln!("Top token: id={id} logit={logit:.5} piece={piece:?}");
    }

    assert_eq!(indexed[0].0, 11751);
    let rel_err = (final_l2 - 133.864_44_f32).abs() / 133.864_44_f32;
    assert!(rel_err < 0.02, "final_l2={final_l2} rel_err={rel_err}");
}

fn next_rand(s: &mut u64) -> f32 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    let raw = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((raw & 0xFFFF) as f32) / 65535.0
}

fn add_reg_d4_pair(
    tb_q: &mut TensorBuilder,
    tb_ref: &mut TensorBuilder,
    name: &str,
    outer_shape: &[usize],
    cols: usize,
    seed: u64,
    cb: &FwhtRegD4Codebook,
) {
    let total_rows: usize = outer_shape.iter().product();
    let rb = fwht_reg_d4_row_bytes(cols);
    let mut packed = vec![0u8; total_rows * rb];
    let mut ref_bytes = Vec::with_capacity(total_rows * cols * 2);
    let mut w_rot = vec![0.0_f32; cols];
    let mut w_orig = vec![0.0_f32; cols];
    let mut s = seed ^ 0xA5A5_5A5A_1234_5678;

    for r in 0..total_rows {
        for sb in 0..(cols / FWHT_REG_D4_SUPER_BLOCK) {
            let off = r * rb + sb * FWHT_REG_D4_BLOCK_BYTES;
            let s_bits = f32_to_bf16((next_rand(&mut s) * 0.12 + 0.01).max(1e-4));
            let s_super = bf16_to_f32(s_bits);
            packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());

            let mut sub_bits = 0u64;
            for sg in 0..8 {
                let q_sub = (next_rand(&mut s) * 63.0).round() as u64;
                sub_bits |= q_sub << (sg * 6);
                let sc_eff = s_super * (q_sub as f32) * cb.scale_over_63;
                for v in 0..8 {
                    let code = (next_rand(&mut s) * 255.0).round() as u8;
                    packed[off + 8 + sg * 8 + v] = code;
                    let base = sb * FWHT_REG_D4_SUPER_BLOCK + sg * 32 + v * 4;
                    for j in 0..4 {
                        w_rot[base + j] = cb.lut[(code as usize) * 4 + j] * sc_eff;
                    }
                }
            }
            packed[off + 2..off + 8].copy_from_slice(&sub_bits.to_le_bytes()[..6]);
        }
        fwht_f32(&w_rot, &mut w_orig);
        for &v in &w_orig {
            ref_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }

    let mut q_shape = outer_shape.to_vec();
    q_shape.push(rb);
    let mut r_shape = outer_shape.to_vec();
    r_shape.push(cols);
    tb_q.add_u8(format!("{name}.fwht_reg_d4_g32"), q_shape, packed);
    tb_ref.add_bf16_raw(name.to_string(), r_shape, ref_bytes);
}

fn add_w4_pair(
    tb_q: &mut TensorBuilder,
    tb_ref: &mut TensorBuilder,
    name: &str,
    outer_shape: &[usize],
    cols: usize,
    seed: u64,
) {
    let total_rows: usize = outer_shape.iter().product();
    let rb = fwht_w4_row_bytes(cols);
    let mut packed = vec![0u8; total_rows * rb];
    let mut ref_bytes = Vec::with_capacity(total_rows * cols * 2);
    let mut w_rot = vec![0.0_f32; cols];
    let mut w_orig = vec![0.0_f32; cols];
    let mut s = seed ^ 0x55AA_33CC_9876_5432;

    for r in 0..total_rows {
        for g in 0..(cols / FWHT_W4_GROUP) {
            let off = r * rb + g * FWHT_W4_BLOCK_BYTES;
            let s_bits = f32_to_bf16((next_rand(&mut s) * 0.04 + 0.004).max(1e-4));
            let scale = bf16_to_f32(s_bits);
            packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
            for j in 0..32 {
                let lo = ((next_rand(&mut s) - 0.5) * 14.0).round().clamp(-7.0, 7.0) as i32;
                let hi = ((next_rand(&mut s) - 0.5) * 14.0).round().clamp(-7.0, 7.0) as i32;
                packed[off + 2 + j] = ((lo + 8) as u8) | (((hi + 8) as u8) << 4);
                let base = g * FWHT_W4_GROUP;
                w_rot[base + j] = (lo as f32) * scale;
                w_rot[base + j + 32] = (hi as f32) * scale;
            }
        }
        fwht_f32(&w_rot, &mut w_orig);
        for &v in &w_orig {
            ref_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }

    let mut q_shape = outer_shape.to_vec();
    q_shape.push(rb);
    let mut r_shape = outer_shape.to_vec();
    r_shape.push(cols);
    tb_q.add_u8(format!("{name}.fwht_w4_g64"), q_shape, packed);
    tb_ref.add_bf16_raw(name.to_string(), r_shape, ref_bytes);
}

#[test]
fn compressed_fwht_dropped_attn_variable_experts_asymmetric_vocab_matches_dequantized_bf16() {
    let q_dir = common::TestTempDir::new("fwht_optb");
    let ref_dir = common::TestTempDir::new("fwht_ref_bf16");
    let ple_dir = common::TestTempDir::new("fwht_ple_base");

    let vocab = 32usize;
    let lm_vocab = 16usize;
    let kept_ids: Vec<i64> = vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31];
    let hidden = 256usize;
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 256usize;
    let n_layers = 4usize;
    let layer_num_experts = [3usize, 5, 4, 6];
    let dropped_attn = [3usize];

    let l_conv_k = 4usize;
    let l_nk = 2usize;
    let l_nv = 4usize;
    let l_dk = 64usize;
    let l_dv = 64usize;
    let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
    let val_dim = l_nv * l_dv;

    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = 32usize;
    let i_budget = 8usize;
    let i_comp = 4usize;

    let k_exp = 2usize;
    let i_moe = 256usize;
    let i_sh = 256usize;
    let ple_dim = 256usize;

    let cb_scale = 0.0193_f32;
    let mut cb_seed = 0x4242_1337_u64;
    let c_i8: Vec<i8> = (0..128 * 4)
        .map(|_| ((next_rand(&mut cb_seed) - 0.5) * 254.0).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let cb = FwhtRegD4Codebook::from_i8(&c_i8, cb_scale).unwrap();

    let text_cfg = serde_json::json!({
        "vocab_size": vocab,
        "lm_head_vocab_size": lm_vocab,
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "layer_types": ["linear_attention", "linear_attention", "full_attention", "full_attention"],
        "dropped_attn_layers": dropped_attn,
        "rms_norm_eps": 1e-6,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "ple_layer_ids": [2],
        "ple_base_snapshot": ple_dir.to_str().unwrap(),
        "ple_embed_dim": ple_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "split_ngram_parts": 2,
        "eos_token_id": 31,
        "linear_conv_kernel_dim": l_conv_k,
        "linear_key_head_dim": l_dk,
        "linear_value_head_dim": l_dv,
        "linear_num_key_heads": l_nk,
        "linear_num_value_heads": l_nv,
        "output_gate_type": "sigmoid",
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "partial_rotary_factor": 0.25,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.25 },
        "indexer_n_heads": i_nq,
        "indexer_kv_heads": i_kv,
        "indexer_head_dim": i_hd,
        "indexer_budget": i_budget,
        "indexer_compress_ratio": i_comp,
        "num_experts": 4,
        "layer_num_experts": layer_num_experts,
        "num_experts_per_tok": k_exp,
        "moe_intermediate_size": i_moe,
        "shared_expert_intermediate_size": i_sh,
        "quantization": { "codebook_scale": cb_scale }
    });
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text_cfg,
    });
    for d in [&q_dir, &ref_dir] {
        fs::write(d.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            d.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [vocab - 2, vocab - 1] }).to_string(),
        )
        .unwrap();
    }

    let mut tb_ple = TensorBuilder::new();
    let head_dim = ple_dim / ((3 - 1) * 2);
    tb_ple.add_bf16(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        vec![24, head_dim],
        9001,
    );
    tb_ple.add_bf16(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
        vec![24, head_dim],
        9002,
    );
    tb_ple.write(&ple_dir.join("model.safetensors"));

    let mut tb_q = TensorBuilder::new();
    let mut tb_ref = TensorBuilder::new();
    tb_q.add_i8("quant.fwht_reg_d4_k256.c_i8", vec![128, 4], &c_i8);

    let mut seed = 100u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    let add_both_bf16 =
        |tb_q: &mut TensorBuilder, tb_ref: &mut TensorBuilder, name: String, shape: Vec<usize>, sd: u64| {
            tb_q.add_bf16(name.clone(), shape.clone(), sd);
            tb_ref.add_bf16(name, shape, sd);
        };

    add_both_bf16(
        &mut tb_q,
        &mut tb_ref,
        "model.language_model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        next_seed(),
    );
    add_both_bf16(
        &mut tb_q,
        &mut tb_ref,
        "lm_head.weight".into(),
        vec![lm_vocab, hidden],
        next_seed(),
    );
    tb_q.add_i64("lm_head.kept_ids", &kept_ids);
    tb_ref.add_i64("lm_head.kept_ids", &kept_ids);

    add_both_bf16(
        &mut tb_q,
        &mut tb_ref,
        "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
        vec![hc_hidden],
        next_seed(),
    );
    add_both_bf16(
        &mut tb_q,
        &mut tb_ref,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        vec![hc_lowrank, hc_hidden],
        next_seed(),
    );
    add_both_bf16(
        &mut tb_q,
        &mut tb_ref,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        vec![hc_hidden, hc_lowrank],
        next_seed(),
    );

    for (l, &n_exp) in layer_num_experts.iter().enumerate() {
        let lp = format!("model.language_model.layers.{l}");
        let hc_names: &[&str] = if l == 3 {
            &["mlp_hyper_connection"]
        } else {
            &["attn_hyper_connection", "mlp_hyper_connection"]
        };
        for hc in hc_names {
            add_both_bf16(
                &mut tb_q,
                &mut tb_ref,
                format!("{lp}.{hc}.hc_norm.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            add_w4_pair(
                &mut tb_q,
                &mut tb_ref,
                &format!("{lp}.{hc}.input_mix_weight_down.weight"),
                &[hc_lowrank],
                hc_hidden,
                next_seed(),
            );
            add_w4_pair(
                &mut tb_q,
                &mut tb_ref,
                &format!("{lp}.{hc}.input_mix_weight_up.weight"),
                &[hc_hidden],
                hc_lowrank,
                next_seed(),
            );
            add_both_bf16(
                &mut tb_q,
                &mut tb_ref,
                format!("{lp}.{hc}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
            );
        }

        if l == 1 {
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, ple_dim], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.value_proj.weight"), vec![hidden, ple_dim], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed());
            tb_q.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            tb_ref.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            let vocabs = [7_i64, 11, 13, 17];
            let offsets = [0_i64, 7, 18, 31];
            tb_q.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &vocabs);
            tb_ref.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &vocabs);
            tb_q.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &offsets);
            tb_ref.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &offsets);
        }

        if l < 2 {
            add_reg_d4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.linear_attn.in_proj_qkv.weight"), &[conv_dim], hidden, next_seed(), &cb);
            add_reg_d4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.linear_attn.in_proj_z.weight"), &[val_dim], hidden, next_seed(), &cb);
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed());
            add_reg_d4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.linear_attn.out_proj.weight"), &[hidden], val_dim, next_seed(), &cb);
        } else if l == 2 {
            add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.self_attn.q_proj.weight"), &[n_q * hd * 2], hidden, next_seed());
            add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.self_attn.k_proj.weight"), &[n_kv * hd], hidden, next_seed());
            add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.self_attn.v_proj.weight"), &[n_kv * hd], hidden, next_seed());
            add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.self_attn.o_proj.weight"), &[hidden], n_q * hd, next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
            add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
        }

        add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
        add_reg_d4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.mlp.experts.gate_up_proj"), &[n_exp, 2 * i_moe], hidden, next_seed(), &cb);
        add_reg_d4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.mlp.experts.down_proj"), &[n_exp, hidden], i_moe, next_seed(), &cb);
        add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[i_sh], hidden, next_seed());
        add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.mlp.shared_expert.up_proj.weight"), &[i_sh], hidden, next_seed());
        add_w4_pair(&mut tb_q, &mut tb_ref, &format!("{lp}.mlp.shared_expert.down_proj.weight"), &[hidden], i_sh, next_seed());
        add_both_bf16(&mut tb_q, &mut tb_ref, format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());
    }

    tb_q.write(&q_dir.join("model.safetensors"));
    tb_ref.write(&ref_dir.join("model.safetensors"));

    let lines: Vec<String> = (0u8..30)
        .map(|i| format!("{} {i}", b64_encode(&[b'A' + i])))
        .collect();
    fs::write(q_dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        q_dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "30": { "content": "<|im_end|>" },
                "31": { "content": "<|endoftext|>" }
            }
        })
        .to_string(),
    )
    .unwrap();

    let model_q = Qwen4Model::load(&q_dir).unwrap();
    let model_ref = Qwen4Model::load(&ref_dir).unwrap();
    assert_eq!(model_q.kept_ids(), Some(&[0u32, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31][..]));
    assert_eq!(model_q.map_local_to_global(15), 31);

    let mut cache_q = model_q.new_cache();
    let mut cache_ref = model_ref.new_cache();
    for &tok in &[1u32, 7, 13] {
        let lq = model_q.forward_logits(&mut cache_q, tok);
        let lr = model_ref.forward_logits(&mut cache_ref, tok);
        assert_eq!(lq.len(), lm_vocab);
        assert_eq!(lr.len(), lm_vocab);
        let max_diff = lq
            .iter()
            .zip(lr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 2e-2, "tok={tok} max_diff={max_diff}");
        let arg_q = lq
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let arg_r = lr
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(arg_q, arg_r, "tok={tok} argmax mismatch {arg_q} vs {arg_r}");
    }

    // Round-trip DecodeCache containing AttnState::None on dropped layer 3.
    let cache_path = q_dir.join("cache.bin");
    cache_q.save_to_file(&cache_path).unwrap();
    let mut loaded_cache = model_q.load_cache_from_file(&cache_path).unwrap();
    assert_eq!(loaded_cache.seq_len(), 3);
    let next_orig = model_q.forward_logits(&mut cache_q, 9);
    let next_loaded = model_q.forward_logits(&mut loaded_cache, 9);
    assert_eq!(next_orig, next_loaded);

    // Ensure generate maps local_id -> global_id via kept_ids.
    let tok = Qwen4Tokenizer::load(&q_dir).unwrap();
    let mut gen_cache = model_q.new_cache();
    let stats = generate(
        &model_q,
        &tok,
        &mut gen_cache,
        &[1, 7],
        4,
        &SamplingConfig::greedy(),
        |_| {},
    )
    .unwrap();
    for &gid in &stats.generated_ids {
        assert!(
            kept_ids.contains(&(gid as i64)),
            "generated global id {gid} not in kept_ids"
        );
    }

    // Batched prefill (12 tokens crossing QSA indexer_budget=8) must match step-by-step forward.
    let prompt12 = [1u32, 5, 12, 31, 7, 9, 2, 18, 22, 4, 15, 29];
    let mut cache_seq = model_q.new_cache();
    let mut h_seq = vec![0.0_f32; hidden];
    for &t in &prompt12 {
        model_q.forward_hidden_into(&mut cache_seq, t, &mut h_seq);
    }
    let l_seq = model_q.logits(&h_seq);

    let mut cache_bat = model_q.new_cache();
    let mut h_bat = vec![0.0_f32; hidden];
    model_q.prefill_tokens_into(&mut cache_bat, &prompt12, &mut h_bat);
    let l_bat = model_q.logits(&h_bat);

    let max_h_diff = h_seq
        .iter()
        .zip(h_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_l_diff = l_seq
        .iter()
        .zip(l_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_h_diff < 1e-4, "prefill hidden diff={max_h_diff}");
    assert!(max_l_diff < 1e-4, "prefill logits diff={max_l_diff}");
    assert_eq!(cache_bat.seq_len(), prompt12.len());
    assert_eq!(cache_bat.fed_tokens(), &prompt12);

    // Next decoded token after batched prefill must also match sequential state.
    let next_seq = model_q.forward_logits(&mut cache_seq, 6);
    let next_bat = model_q.forward_logits(&mut cache_bat, 6);
    let max_next_diff = next_seq
        .iter()
        .zip(next_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_next_diff < 1e-4, "post-prefill decode diff={max_next_diff}");

    // Checkpoint restore and forward_logits_batch_into match sequential forward across indexer_budget=8.
    let mut seq_ref = model_q.new_cache();
    let vocab_out = model_q.config.lm_head_vocab_size;
    let mut seq_logits_all = vec![0.0_f32; prompt12.len() * vocab_out];
    for (t, &tok) in prompt12.iter().enumerate() {
        model_q.forward_logits_into(
            &mut seq_ref,
            tok,
            &mut seq_logits_all[t * vocab_out..(t + 1) * vocab_out],
        );
    }
    let mut bat_cache = model_q.new_cache();
    let mut ckpt = droska_infer::model::DecodeCacheCheckpoint::default();
    let mut bat_logits_prefix = vec![0.0_f32; 6 * vocab_out];
    model_q.forward_logits_batch_into(&mut bat_cache, &prompt12[..6], &mut bat_logits_prefix);
    bat_cache.save_checkpoint(&mut ckpt);
    let mut bat_logits_tail = vec![0.0_f32; 6 * vocab_out];
    model_q.forward_logits_batch_into(&mut bat_cache, &prompt12[6..], &mut bat_logits_tail);
    let max_batch_diff = seq_logits_all
        .iter()
        .zip(bat_logits_prefix.iter().chain(bat_logits_tail.iter()))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    // FP16 KV cache (1 ULP ≈ 2e-3 around |v| ≈ 2) can flip 1 ULP on ~1e-6 f32 accumulation
    // differences at a tie-to-even midpoint (e.g. v[pos=9, d=3] == 2.1748046875).
    assert!(max_batch_diff < 5e-4, "batch logits diff={max_batch_diff}");

    // Roll back to token 6 and replay tail differently then restore again.
    bat_cache.restore_checkpoint(&ckpt);
    assert_eq!(bat_cache.seq_len(), 6);
    assert_eq!(bat_cache.fed_tokens(), &prompt12[..6]);
    let mut bat_logits_replayed = vec![0.0_f32; 6 * vocab_out];
    model_q.forward_logits_batch_into(&mut bat_cache, &prompt12[6..], &mut bat_logits_replayed);
    assert_eq!(bat_logits_tail, bat_logits_replayed);

    // Prompt lookup decoding (K=4) must match non-speculative greedy token-for-token and cache state.
    let mut spec_prompt = vec![1u32, 5, 12, 31, 7, 9, 2, 18];
    let mut probe_cache = model_q.new_cache();
    let mut h_probe = vec![0.0_f32; hidden];
    model_q.prefill_tokens_into(&mut probe_cache, &spec_prompt, &mut h_probe);
    let mut p_logits = model_q.logits(&h_probe);
    let mut greedy_tail = Vec::new();
    for _ in 0..10 {
        let local = droska_infer::generate::argmax_first(&p_logits);
        let global = model_q.map_local_to_global(local);
        greedy_tail.push(global);
        p_logits = model_q.forward_logits(&mut probe_cache, global);
    }
    // Inject the first 6 generated tokens into the prompt so n=4 lookup triggers during generation.
    spec_prompt.extend_from_slice(&greedy_tail[..6]);
    let spec_cfg = SamplingConfig {
        prompt_lookup_draft: 4,
        ..SamplingConfig::greedy()
    };
    let nospec_cfg = SamplingConfig {
        prompt_lookup_draft: 0,
        ..SamplingConfig::greedy()
    };
    let mut sess_spec = ChatSession::new(&model_q, &tok, Some(1)).unwrap();
    let mut sess_nospec = ChatSession::new(&model_q, &tok, Some(1)).unwrap();
    sess_spec.append_tokens(&spec_prompt).unwrap();
    sess_nospec.append_tokens(&spec_prompt).unwrap();
    let turn_spec = sess_spec.generate_turn(10, &spec_cfg, |_| {}).unwrap();
    let turn_nospec = sess_nospec.generate_turn(10, &nospec_cfg, |_| {}).unwrap();
    assert_eq!(turn_spec.generated_ids, turn_nospec.generated_ids);
    assert_eq!(turn_spec.stop_token, turn_nospec.stop_token);
    assert_eq!(sess_spec.total_tokens(), sess_nospec.total_tokens());
    assert_eq!(sess_spec.cache().fed_tokens(), sess_nospec.cache().fed_tokens());
    let follow_spec = {
        sess_spec.append_tokens(&[4, 9]).unwrap();
        sess_spec.last_logits().unwrap().to_vec()
    };
    let follow_nospec = {
        sess_nospec.append_tokens(&[4, 9]).unwrap();
        sess_nospec.last_logits().unwrap().to_vec()
    };
    let max_follow_diff = follow_spec
        .iter()
        .zip(follow_nospec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_follow_diff < 1e-4,
        "post-speculative follow-up logits diff={max_follow_diff}"
    );

    // Standalone generate() with K=4 also matches K=0 exactly.
    let mut gc_spec = model_q.new_cache();
    let mut gc_nospec = model_q.new_cache();
    let gs_spec = generate(&model_q, &tok, &mut gc_spec, &spec_prompt, 10, &spec_cfg, |_| {}).unwrap();
    let gs_nospec = generate(&model_q, &tok, &mut gc_nospec, &spec_prompt, 10, &nospec_cfg, |_| {}).unwrap();
    assert_eq!(gs_spec.generated_ids, gs_nospec.generated_ids);
    assert_eq!(gc_spec.fed_tokens(), gc_nospec.fed_tokens());

    // Confirm a literal self-matching repeated sequence exercises draft proposals & acceptances.
    let rep_prompt = vec![1u32, 7, 15, 22, 3, 4, 8, 12];
    let mut seed_cache = model_q.new_cache();
    let mut h_seed = vec![0.0_f32; hidden];
    model_q.prefill_tokens_into(&mut seed_cache, &rep_prompt, &mut h_seed);
    let mut r_logits = model_q.logits(&h_seed);
    let mut forced_tail = Vec::new();
    for _ in 0..8 {
        let local = droska_infer::generate::argmax_first(&r_logits);
        let global = model_q.map_local_to_global(local);
        if model_q.gen_config.eos_token_ids.contains(&global) {
            break;
        }
        forced_tail.push(global);
        r_logits = model_q.forward_logits(&mut seed_cache, global);
    }
    if forced_tail.len() >= 4 {
        let mut trigger_prompt = rep_prompt;
        trigger_prompt.extend_from_slice(&forced_tail);
        let mut t_spec = model_q.new_cache();
        let mut t_nospec = model_q.new_cache();
        let ts = generate(&model_q, &tok, &mut t_spec, &trigger_prompt, 8, &spec_cfg, |_| {}).unwrap();
        let tn = generate(&model_q, &tok, &mut t_nospec, &trigger_prompt, 8, &nospec_cfg, |_| {}).unwrap();
        assert_eq!(ts.generated_ids, tn.generated_ids);
    }



}

fn log_softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
    let lse = max_v + sum_exp.ln();
    logits.iter().map(|&v| (v as f64) - lse).collect()
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k);
    idx
}

#[derive(serde::Deserialize)]
struct OptcParityRef {
    model_dir: String,
    system_prompt: String,
    user_prompt: String,
    tools: Vec<serde_json::Value>,
    prompt_ids: Vec<u32>,
    sorted_prompt_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
    num_steps: usize,
    lm_vocab: usize,
}

#[test]
#[ignore]
fn real_optc_forward_matches_pytorch_reference() {
    let parity_dir = std::env::var("DROSKA_OPTC_PARITY_DIR").unwrap_or_else(|_| {
        "/home/neppord/.gemini/antigravity-cli/brain/38eb859d-3091-44f6-85bb-d9e6c9f8914d/scratch"
            .to_owned()
    });
    let parity_path = Path::new(&parity_dir);
    let ref_json = fs::read_to_string(parity_path.join("optc_parity_ref.json")).unwrap();
    let parity: OptcParityRef = serde_json::from_str(&ref_json).unwrap();
    let raw_bytes = fs::read(parity_path.join("optc_parity_logits.bin")).unwrap();
    let expected_floats = parity.num_steps * parity.lm_vocab;
    assert_eq!(
        raw_bytes.len(),
        expected_floats * 4,
        "logits binary size mismatch"
    );
    let ref_logits: Vec<f32> = raw_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();

    let model_dir = Path::new(&parity.model_dir);
    let tok = Qwen4Tokenizer::load(model_dir).unwrap();
    let model = Qwen4Model::load(model_dir).unwrap();
    assert_eq!(model.config.lm_head_vocab_size, parity.lm_vocab);

    let msgs = [
        ChatMessage::system(parity.system_prompt.clone()),
        ChatMessage::user(parity.user_prompt.clone()),
    ];
    let rust_prompt_ids = tok
        .encode_chat(&msgs, &parity.tools, true, ReasoningEffort::High, true)
        .unwrap();
    assert_eq!(
        rust_prompt_ids.len(),
        parity.sorted_prompt_ids.len(),
        "sorted prompt token length mismatch"
    );
    if rust_prompt_ids != parity.sorted_prompt_ids {
        for (i, (r, p)) in rust_prompt_ids
            .iter()
            .zip(parity.sorted_prompt_ids.iter())
            .enumerate()
        {
            if r != p {
                panic!(
                    "sorted_prompt_ids diverged at idx {i}: rust={r} ({:?}) vs pt={p} ({:?})",
                    tok.decode(&[*r]),
                    tok.decode(&[*p])
                );
            }
        }
    }
    eprintln!(
        "[optc-parity] tokenizer EXACT match vs sorted encoding_qwen4.py ({} tokens)",
        rust_prompt_ids.len()
    );

    // Feed exact PyTorch prompt_ids used to generate optc_parity_logits.bin.
    let eval_ids = &parity.prompt_ids;

    let mut cache_seq = model.new_cache();
    let mut h_seq = vec![0.0_f32; model.config.hidden_size];
    for &id in eval_ids {
        model.forward_hidden_into(&mut cache_seq, id, &mut h_seq);
    }
    let logits_seq = model.logits(&h_seq);

    let mut cache_bat = model.new_cache();
    let mut h_bat = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut cache_bat, eval_ids, &mut h_bat);
    let logits_bat = model.logits(&h_bat);
    let bat_seq_diff = logits_seq
        .iter()
        .zip(logits_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("[optc-parity] batched vs sequential max_abs_diff={bat_seq_diff:.3e}");
    assert!(
        bat_seq_diff < 1e-3,
        "batched vs sequential diff {bat_seq_diff} >= 1e-3"
    );

    // Run 8 free greedy steps from a separate cache state (using batched prefill)
    let free_steps = parity.greedy_ids.len();
    let mut free_cache = model.new_cache();
    let mut h_free = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut free_cache, eval_ids, &mut h_free);
    let mut free_logits = model.logits(&h_free);
    let mut free_ids = Vec::with_capacity(free_steps);
    for step in 0..free_steps {
        let local_id = top_k_indices(&free_logits, 1)[0] as u32;
        let global_id = model.map_local_to_global(local_id);
        free_ids.push(global_id);
        if step + 1 < free_steps {
            free_logits = model.forward_logits(&mut free_cache, global_id);
        }
    }
    let greedy_prefix = free_ids
        .iter()
        .zip(parity.greedy_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "[optc-parity] free greedy prefix match={greedy_prefix}/{free_steps} | rust={free_ids:?} | pt={:?}",
        parity.greedy_ids
    );
    assert_eq!(greedy_prefix, free_steps, "free greedy token mismatch");

    // Teacher-forced logit parity across step 0 (prefill) + decode steps
    let mut step_logits = logits_bat;
    for step in 0..parity.num_steps {
        let pt_slice = &ref_logits[step * parity.lm_vocab..(step + 1) * parity.lm_vocab];
        let mut max_diff = 0.0_f32;
        let mut sum_diff = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&r, &p) in step_logits.iter().zip(pt_slice.iter()) {
            let d = (r - p).abs();
            if d > max_diff {
                max_diff = d;
            }
            sum_diff += d as f64;
            let rf = r as f64;
            let pf = p as f64;
            dot += rf * pf;
            na += rf * rf;
            nb += pf * pf;
        }
        let mean_diff = sum_diff / (parity.lm_vocab as f64);
        let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let lp_pt = log_softmax_f64(pt_slice);
        let lp_rust = log_softmax_f64(&step_logits);
        let kl: f64 = lp_pt
            .iter()
            .zip(lp_rust.iter())
            .map(|(&p, &r)| p.exp() * (p - r))
            .sum();
        let top5_pt = top_k_indices(pt_slice, 5);
        let top5_rust = top_k_indices(&step_logits, 5);
        let overlap = top5_pt.iter().filter(|id| top5_rust.contains(id)).count();
        let pt_g = model.map_local_to_global(top5_pt[0] as u32);
        let rust_g = model.map_local_to_global(top5_rust[0] as u32);
        eprintln!(
            "[optc-parity] step {step}: max_diff={max_diff:.5} mean_diff={mean_diff:.5} cos={cosine:.6} KL(pt||rs)={kl:.6} top1_pt=({}:{pt_g}) top1_rs=({}:{rust_g}) top5_overlap={overlap}/5",
            top5_pt[0], top5_rust[0]
        );
        assert!(cosine > 0.995, "step {step} cosine {cosine} <= 0.995");
        assert!(kl < 0.01, "step {step} KL {kl} >= 0.01");

        if step + 1 < parity.num_steps {
            let feed_gid = parity.greedy_ids[step];
            step_logits = model.forward_logits(&mut cache_bat, feed_gid);
        }
    }
}

#[test]
fn synthetic_qwen4_prefill_tail_skip_matches_single_token() {
    let dir = common::TestTempDir::new("prefill_tail_skip");
    let vocab = 32usize;
    let hidden = 8usize;
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 4usize;
    let n_layers = 6usize;
    let dropped_attn = [4usize, 5usize];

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
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = 4usize;
    let i_budget = 8usize;
    let i_comp = 4usize;

    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 6usize;
    let i_sh = 6usize;

    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention"
            ],
            "dropped_attn_layers": dropped_attn,
            "rms_norm_eps": 1e-6,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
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
            "indexer_budget": i_budget,
            "indexer_compress_ratio": i_comp,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [vocab - 2, vocab - 1] }).to_string(),
    )
    .unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 99u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("lm_head.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_hidden, hc_lowrank], next_seed());

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let is_dropped = dropped_attn.contains(&l);
        if !is_dropped {
            tb.add_bf16(format!("{lp}.attn_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
        }
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());

        if l == 1 {
            tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed());
            tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &[7, 11, 13, 17]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &[0, 7, 18, 31]);
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"), vec![24, 2], next_seed());
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"), vec![24, 2], next_seed());
        }

        if !is_dropped {
            if l < 3 {
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![hidden, val_dim], next_seed());
            } else {
                tb.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
            }
        }

        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());
    }

    tb.write(&dir.join("model.safetensors"));

    let model = Qwen4Model::load(&dir).unwrap();
    let prompt: Vec<u32> = (0..275).map(|i| (i * 7 + 3) % (vocab as u32)).collect();

    let mut seq_cache = model.new_cache();
    let mut seq_hidden = vec![0.0_f32; hidden];
    for &tok in &prompt {
        model.forward_hidden_into(&mut seq_cache, tok, &mut seq_hidden);
    }

    let mut bat_cache = model.new_cache();
    let mut bat_hidden = vec![0.0_f32; hidden];
    let mut progress_steps = Vec::new();
    model.prefill_tokens_with_progress_into(&mut bat_cache, &prompt, &mut bat_hidden, |done| {
        progress_steps.push(done);
    });
    assert_eq!(progress_steps, vec![256, 275]);

    let hidden_diff = seq_hidden
        .iter()
        .zip(bat_hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        hidden_diff < 1e-4,
        "prefill tail-skip hidden diff {hidden_diff} >= 1e-4"
    );

    let mut seq_logits = vec![0.0_f32; vocab];
    let mut bat_logits = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut seq_cache, 17, &mut seq_logits);
    model.forward_logits_into(&mut bat_cache, 17, &mut bat_logits);
    let logits_diff = seq_logits
        .iter()
        .zip(bat_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        logits_diff < 1e-4,
        "prefill tail-skip next-token logits diff {logits_diff} >= 1e-4"
    );

}

#[test]
fn synthetic_qwen4_w8_lm_head_forward_and_transpose() {
    use droska_infer::ops::f32_to_bf16;
    use droska_infer::quant::{W8_BLOCK_BYTES, W8_GROUP, w8_row_bytes};

    let dir = common::TestTempDir::new("w8_lmhead");
    let dir_ref = common::TestTempDir::new("w8_lmhead_ref");

    let hidden = 64usize;
    let vocab = 32usize;
    let hc_count = 4usize;
    let hc_lowrank = 16usize;
    let n_exp = 2usize;
    let i_moe = 16usize;
    let i_sh = 16usize;
    let cfg = serde_json::json!({
        "text_config": {
            "vocab_size": vocab,
            "lm_head_vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "dropped_attn_layers": [0],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 2,
            "output_gate_type": "sigmoid",
            "num_experts": n_exp,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 2,
            "indexer_budget": 16,
            "ple_layer_ids": [],
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 2,
            "split_ngram_parts": 1,
            "eos_token_id": 1
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(dir_ref.join("config.json"), cfg.to_string()).unwrap();
    let gen_cfg = serde_json::json!({ "eos_token_id": [1] }).to_string();
    fs::write(dir.join("generation_config.json"), &gen_cfg).unwrap();
    fs::write(dir_ref.join("generation_config.json"), &gen_cfg).unwrap();

    let mut seed = 42u64;
    let mut next_seed = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    let mut tb_w8 = TensorBuilder::new();
    let mut tb_ref = TensorBuilder::new();
    let mut add_both = |name: &str, shape: Vec<usize>, s: u64| {
        tb_w8.add_bf16(name.to_owned(), shape.clone(), s);
        tb_ref.add_bf16(name.to_owned(), shape, s);
    };
    add_both("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_count * hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_count * hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_count * hidden, hc_lowrank], next_seed());
    let lp = "model.language_model.layers.0";
    add_both(&format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), vec![hc_count * hidden, hc_lowrank], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
    add_both(&format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
    add_both(&format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());

    let rb = w8_row_bytes(hidden);
    let mut lm_packed = vec![0u8; vocab * rb];
    let mut lm_deq_bf16 = vec![0u8; vocab * hidden * 2];
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for r in 0..vocab {
        for g in 0..(hidden / W8_GROUP) {
            let mut vals = [0.0_f32; W8_GROUP];
            let mut max_abs = 0.0_f32;
            for v in &mut vals {
                *v = (next_rand(&mut rng) - 0.5) * 0.4;
                max_abs = max_abs.max(v.abs());
            }
            let sc_bf16 = f32_to_bf16((max_abs / 127.0).max(1e-12));
            let sc = f32::from_bits((sc_bf16 as u32) << 16);
            let off = r * rb + g * W8_BLOCK_BYTES;
            lm_packed[off..off + 2].copy_from_slice(&sc_bf16.to_le_bytes());
            for i in 0..W8_GROUP {
                let q = (vals[i] / sc).round().clamp(-127.0, 127.0) as i8;
                lm_packed[off + 2 + i] = q as u8;
                let d_bf16 = f32_to_bf16((q as f32) * sc);
                let b_off = (r * hidden + g * W8_GROUP + i) * 2;
                lm_deq_bf16[b_off..b_off + 2].copy_from_slice(&d_bf16.to_le_bytes());
            }
        }
    }
    tb_w8.add_u8("lm_head.weight.w8_g64", vec![vocab, rb], lm_packed);
    tb_ref.add_bf16_raw("lm_head.weight", vec![vocab, hidden], lm_deq_bf16);

    tb_w8.write(&dir.join("model.safetensors"));
    tb_ref.write(&dir_ref.join("model.safetensors"));

    let m_w8 = Qwen4Model::load(&dir).unwrap();
    let m_ref = Qwen4Model::load(&dir_ref).unwrap();

    let h: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
    let mut l_w8 = vec![0.0_f32; vocab];
    let mut l_ref = vec![0.0_f32; vocab];
    m_w8.logits_into(&h, &mut l_w8);
    m_ref.logits_into(&h, &mut l_ref);
    let diff = l_w8.iter().zip(&l_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(diff < 1e-2, "w8 lm_head logits_into diff={diff}");

    let mut c_w8 = m_w8.new_cache();
    let mut c_ref = m_ref.new_cache();
    let toks = [2u32, 5, 7, 11];
    let mut bl_w8 = vec![0.0_f32; toks.len() * vocab];
    let mut bl_ref = vec![0.0_f32; toks.len() * vocab];
    m_w8.forward_logits_batch_into(&mut c_w8, &toks, &mut bl_w8);
    m_ref.forward_logits_batch_into(&mut c_ref, &toks, &mut bl_ref);
    let bdiff = bl_w8.iter().zip(&bl_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(bdiff < 1e-2, "w8 lm_head batch logits diff={bdiff}");

    let v: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.29).cos()).collect();
    let mut t_w8 = vec![0.0_f32; hidden];
    let mut t_ref = vec![0.0_f32; hidden];
    m_w8.lm_head_transpose_into(&v, &mut t_w8);
    m_ref.lm_head_transpose_into(&v, &mut t_ref);
    let tdiff = t_w8.iter().zip(&t_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(tdiff < 1e-2, "w8 lm_head transpose diff={tdiff}");


}

fn build_multi_slot_test_model(dir: &Path, vocab: usize) -> (Qwen4Model, usize, usize) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();

    let hidden = 64usize;
    let hc_count = 4usize;
    let hc_lowrank = 16usize;
    let hc_hidden = hc_count * hidden;
    let l_conv_k = 4usize;
    let l_dk = 16usize;
    let l_dv = 16usize;
    let l_nk = 2usize;
    let l_nv = 4usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let i_nq = 2usize;
    let i_kv = 1usize;
    let i_hd = 16usize;
    let i_budget = 8usize;
    let i_comp = 2usize;
    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 16usize;
    let i_sh = 16usize;
    let n_layers = 4usize;
    let dropped_attn = [3usize];

    let cfg = serde_json::json!({
        "text_config": {
            "vocab_size": vocab,
            "lm_head_vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": ["linear_attention", "linear_attention", "full_attention", "full_attention"],
            "dropped_attn_layers": dropped_attn,
            "rms_norm_eps": 1e-6,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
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
            "indexer_budget": i_budget,
            "indexer_compress_ratio": i_comp,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [vocab - 2, vocab - 1] }).to_string(),
    )
    .unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 777u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("lm_head.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_hidden, hc_lowrank], next_seed());

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let is_dropped = dropped_attn.contains(&l);
        if !is_dropped {
            tb.add_bf16(format!("{lp}.attn_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
            tb.add_bf16(format!("{lp}.attn_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
        }
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
        tb.add_bf16(format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());

        if l == 1 {
            tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, 8], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed());
            tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[3, 7, 11]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &[0, 4, 8, 12]);
            tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &[4, 4, 4, 4]);
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"), vec![8, 2], next_seed());
            tb.add_bf16(format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"), vec![8, 2], next_seed());
        }

        if !is_dropped {
            if l < 2 {
                let kd = l_nk * l_dk;
                let vd = l_nv * l_dv;
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![kd * 2 + vd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![vd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![kd * 2 + vd, 1, l_conv_k], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![hidden, vd], next_seed());
            } else {
                tb.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
            }
        }

        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());
    }
    tb.write(&dir.join("model.safetensors"));
    (Qwen4Model::load(dir).unwrap(), vocab, hidden)
}

#[test]
fn synthetic_qwen4_multi_slot_matches_single_slot() {
    use droska_infer::model::SlotForwardItem;

    let dir = common::TestTempDir::new("multislot");
    let (model, vocab, _hidden) = build_multi_slot_test_model(&dir, 32);

    let seq0 = vec![1u32, 2, 3, 4, 5, 6]; // non-final prefill chunk (logits_start == 6)
    let seq1 = vec![7u32, 8, 9, 10, 11]; // final prefill chunk (logits_start == 4)
    let seq2 = vec![12u32]; // single-token decode (logits_start == 0)
    let seq3 = vec![13u32, 14, 15, 16, 17]; // 5-token PLD verify (logits_start == 0)

    // Reference single-slot execution (with distinct initial prefix on slots 2 & 3).
    let mut r0 = model.new_cache();
    let mut r1 = model.new_cache();
    let mut r2 = model.new_cache();
    let mut r3 = model.new_cache();
    let mut m0 = model.new_cache();
    let mut m1 = model.new_cache();
    let mut m2 = model.new_cache();
    let mut m3 = model.new_cache();

    let mut tmp = vec![0.0_f32; vocab];
    for &t in &[20u32, 21, 22] {
        model.forward_logits_into(&mut r2, t, &mut tmp);
        model.forward_logits_into(&mut m2, t, &mut tmp);
    }
    for &t in &[23u32, 24] {
        model.forward_logits_into(&mut r3, t, &mut tmp);
        model.forward_logits_into(&mut m3, t, &mut tmp);
    }

    for &t in &seq0 {
        model.forward_logits_into(&mut r0, t, &mut tmp);
    }
    let mut ref_logits_1 = vec![0.0_f32; vocab];
    for &t in &seq1 {
        model.forward_logits_into(&mut r1, t, &mut ref_logits_1);
    }
    let mut ref_logits_2 = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut r2, seq2[0], &mut ref_logits_2);
    let mut ref_logits_3 = vec![0.0_f32; seq3.len() * vocab];
    for (i, &t) in seq3.iter().enumerate() {
        model.forward_logits_into(&mut r3, t, &mut ref_logits_3[i * vocab..(i + 1) * vocab]);
    }

    // Multi-slot batched step combining all 4 heterogeneous slots in one forward call.
    let mut scratch = model.new_multi_slot_scratch(32);
    let mut out = vec![0.0_f32; (1 + 1 + seq3.len()) * vocab];
    {
        let mut items = vec![
            SlotForwardItem { cache: &mut m0, tokens: &seq0, logits_start: seq0.len() },
            SlotForwardItem { cache: &mut m1, tokens: &seq1, logits_start: seq1.len() - 1 },
            SlotForwardItem { cache: &mut m2, tokens: &seq2, logits_start: 0 },
            SlotForwardItem { cache: &mut m3, tokens: &seq3, logits_start: 0 },
        ];
        model.forward_multi_slot_into(&mut items, &mut scratch, &mut out);
    }

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
    };
    let d1 = max_diff(&out[0..vocab], &ref_logits_1);
    let d2 = max_diff(&out[vocab..2 * vocab], &ref_logits_2);
    let d3 = max_diff(&out[2 * vocab..], &ref_logits_3);
    assert!(d1 < 1e-4, "slot1 logits diff={d1}");
    assert!(d2 < 1e-4, "slot2 logits diff={d2}");
    assert!(d3 < 1e-4, "slot3 logits diff={d3}");

    // Follow-up single-token step verifies every slot's state (including slot0's tail-skipped prefix).
    for (r, m, tok, label) in [
        (&mut r0, &mut m0, 3u32, "slot0"),
        (&mut r1, &mut m1, 4u32, "slot1"),
        (&mut r2, &mut m2, 5u32, "slot2"),
        (&mut r3, &mut m3, 6u32, "slot3"),
    ] {
        let mut rl = vec![0.0_f32; vocab];
        let mut ml = vec![0.0_f32; vocab];
        model.forward_logits_into(r, tok, &mut rl);
        model.forward_logits_into(m, tok, &mut ml);
        let d = max_diff(&rl, &ml);
        assert!(d < 1e-4, "{label} follow-up diff={d}");
    }

}

#[test]
fn synthetic_qwen4_serve_four_concurrent_clients() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, start_server_with_model};

    let dir = common::TestTempDir::new("serve");
    let (model, _vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::load(&dir).unwrap();
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::new(model), Arc::new(tok), "127.0.0.1:0", 4).unwrap();

    let send_recv = |stream: &mut TcpStream, reader: &mut BufReader<TcpStream>, req: &ClientRequest| -> ServerEvent {
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            if matches!(
                ev,
                ServerEvent::Pong { .. }
                    | ServerEvent::Done { .. }
                    | ServerEvent::TurnError { .. }
                    | ServerEvent::Error { .. }
            ) {
                return ev;
            }
        }
    };

    let handles: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || {
                let mut stream = TcpStream::connect(addr).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                assert!(matches!(
                    send_recv(&mut stream, &mut reader, &ClientRequest::Ping),
                    ServerEvent::Pong { max_slots: 4 }
                ));
                let ev1 = send_recv(
                    &mut stream,
                    &mut reader,
                    &ClientRequest::StartTurn {
                        system: "abc".to_owned(),
                        history: Vec::new(),
                        user: format!("{}", (b'a' + (i as u8)) as char),
                        tools: Vec::new(),
                        effort: "off".to_owned(),
                        max_tokens: 4,
                        temperature: Some(0.0),
                        return_token_trace: false,
                        include_logprobs: false,
                        active_experts: None,
                        expert_mass_threshold: None,
                        min_active_experts: None,
                    },
                );
                assert!(matches!(
                    ev1,
                    ServerEvent::Done { .. } | ServerEvent::TurnError { .. }
                ), "client {i} ev1={ev1:?}");
                let ev2 = send_recv(
                    &mut stream,
                    &mut reader,
                    &ClientRequest::ContinueUser {
                        message: "def".to_owned(),
                    },
                );
                assert!(matches!(
                    ev2,
                    ServerEvent::Done { .. } | ServerEvent::TurnError { .. }
                ), "client {i} ev2={ev2:?}");
                if i < 3 {
                    let s = serde_json::to_string(&ClientRequest::Close).unwrap();
                    stream.write_all(s.as_bytes()).unwrap();
                    stream.write_all(b"\n").unwrap();
                    stream.flush().unwrap();
                }
                // Client 3 drops TCP abruptly without Close to verify slot release on EOF.
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    // 5th client must acquire a released slot without blocking.
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let ev = send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: "a".to_owned(),
            history: Vec::new(),
            user: "b".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 3,
            temperature: Some(0.0),
            return_token_trace: false,
            include_logprobs: false,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    assert!(matches!(
        ev,
        ServerEvent::Done { .. } | ServerEvent::TurnError { .. }
    ));

}

#[test]
fn synthetic_qwen4_serve_pp_priority_and_queue_accounting() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, start_server_with_model};

    let dir = common::TestTempDir::new("serve_pp_queue");
    let (model, _vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::load(&dir).unwrap();
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::new(model), Arc::new(tok), "127.0.0.1:0", 2).unwrap();

    let barrier = Arc::new(std::sync::Barrier::new(2));
    let handles: Vec<_> = (0..2)
        .map(|i| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut stream = TcpStream::connect(addr).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                // Long prompt (> 256 tokens) triggers multi-chunk PP; short prompt finishes PP faster
                // or waits behind the long prompt's PP chunks.
                let user = if i == 0 {
                    "abcdefgh".repeat(60)
                } else {
                    "x".to_owned()
                };
                let req = ClientRequest::StartTurn {
                    system: "sys".to_owned(),
                    history: Vec::new(),
                    user,
                    tools: Vec::new(),
                    effort: "off".to_owned(),
                    max_tokens: 4,
                    temperature: Some(0.0),
                    return_token_trace: false,
                    include_logprobs: false,
                    active_experts: None,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                };
                let payload = serde_json::to_string(&req).unwrap() + "\n";
                barrier.wait();
                stream.write_all(payload.as_bytes()).unwrap();
                stream.flush().unwrap();
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).unwrap();
                    assert!(n > 0, "server closed connection prematurely");
                    let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                    match ev {
                        ServerEvent::Done { stats, .. }
                        | ServerEvent::TurnError { stats, .. } => return stats,
                        ServerEvent::Error { message } => panic!("unexpected error: {message}"),
                        _ => {}
                    }
                }
            })
        })
        .collect();
    let stats: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (i, s) in stats.iter().enumerate() {
        assert!(s.pp_ms > 0.0, "client {i} pp_ms should be > 0, got {s:?}");
        assert!(s.tg_ms > 0.0, "client {i} tg_ms should be > 0, got {s:?}");
    }
    assert!(
        stats.iter().any(|s| s.queue_ms > 0.0),
        "expected at least one concurrent client to record queue_ms > 0: {stats:?}"
    );

}

#[cfg(unix)]
#[test]
fn synthetic_qwen4_serve_unix_socket_roundtrip() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, start_server_with_model_on_unix};

    let dir = common::TestTempDir::new("syn_unix");
    let sock_dir = common::TempSocketDir::new("u");
    let sock_path = sock_dir.join("infer.sock");
    let (model, _vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::load(&dir).unwrap();
    let (bound_path, _accept, _sched) =
        start_server_with_model_on_unix(Arc::new(model), Arc::new(tok), &sock_path, 2).unwrap();
    assert_eq!(bound_path, sock_path);

    let send_recv = |stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, req: &ClientRequest| -> ServerEvent {
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed unix connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            if matches!(
                ev,
                ServerEvent::Pong { .. }
                    | ServerEvent::Done { .. }
                    | ServerEvent::TurnError { .. }
                    | ServerEvent::Error { .. }
            ) {
                return ev;
            }
        }
    };

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    assert!(matches!(
        send_recv(&mut stream, &mut reader, &ClientRequest::Ping),
        ServerEvent::Pong { max_slots: 2 }
    ));
    let ev = send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "hello".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 4,
            temperature: Some(0.0),
            return_token_trace: false,
            include_logprobs: false,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    assert!(matches!(
        ev,
        ServerEvent::Done { .. } | ServerEvent::TurnError { .. }
    ));
    let close_s = serde_json::to_string(&ClientRequest::Close).unwrap();
    stream.write_all(close_s.as_bytes()).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();

}

#[cfg(unix)]
#[test]
fn synthetic_qwen4_serve_idle_continuation_preserves_max_tokens() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, start_server_with_model_on_unix};

    let dir = common::TestTempDir::new("syn_idle_cont");
    let sock_dir = common::TempSocketDir::new("ic");
    let sock_path = sock_dir.join("infer.sock");
    let (model, _vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::load(&dir).unwrap();
    let (_bound_path, _accept, _sched) =
        start_server_with_model_on_unix(Arc::new(model), Arc::new(tok), &sock_path, 1).unwrap();

    let send_recv = |stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, req: &ClientRequest| -> ServerEvent {
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed unix connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            if matches!(
                ev,
                ServerEvent::Pong { .. }
                    | ServerEvent::Done { .. }
                    | ServerEvent::TurnError { .. }
                    | ServerEvent::Error { .. }
            ) {
                return ev;
            }
        }
    };

    let assert_generated = |label: &str, ev: ServerEvent| match ev {
        ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
            assert!(
                stats.tg_tokens > 0,
                "{label}: expected tg_tokens > 0, got stats={stats:?}"
            );
        }
        other => panic!("{label}: expected Done/TurnError, got {other:?}"),
    };

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    assert_generated(
        "StartTurn",
        send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::StartTurn {
                system: "sys".to_owned(),
                history: Vec::new(),
                user: "hello".to_owned(),
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 4,
                temperature: Some(0.0),
                return_token_trace: false,
                include_logprobs: false,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
        ),
    );
    assert_generated(
        "ContinueToolResults",
        send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::ContinueToolResults {
                outputs: vec!["{\"ok\":true}".to_owned()],
                call_ids: Vec::new(),
            },
        ),
    );
    assert_generated(
        "ContinueUser",
        send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::ContinueUser {
                message: "retry".to_owned(),
            },
        ),
    );

    let close_s = serde_json::to_string(&ClientRequest::Close).unwrap();
    stream.write_all(close_s.as_bytes()).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();

}

#[test]
fn synthetic_qwen4_serve_multiturn_history_malformed_rollback_and_eos_norm() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, TurnErrorKind, start_server_with_model};
    use droska_infer::tokenizer::ToolCall;

    let dir = common::TestTempDir::new("syn_rollback");
    let (probe_model, vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let im_end = tok.special_token_id("<|im_end|>").unwrap();

    let history = vec![
        ChatMessage::user("first"),
        ChatMessage::assistant(
            Some("checking".to_owned()),
            Some("plan".to_owned()),
            vec![ToolCall {
                id: Some("c1".to_owned()),
                name: "read".to_owned(),
                arguments: serde_json::json!({ "path": "x" }),
            }],
        ),
        ChatMessage::tool("ok", Some("c1".to_owned())),
    ];
    let high_msgs = vec![
        ChatMessage::system("sys"),
        history[0].clone(),
        history[1].clone(),
        history[2].clone(),
        ChatMessage::user("second"),
    ];
    let expected_high_prompt = tok
        .encode_chat(&high_msgs, &[], true, ReasoningEffort::High, true)
        .unwrap();

    // Probe the first greedy token predicted for both High and Off prompts so we can put them
    // in `eos_token_ids` alongside `im_end`, forcing an immediate non-im_end EOS stop!
    let probe_first_tok = |prompt: &[u32]| -> u32 {
        let mut cache = probe_model.new_cache();
        let mut hidden = vec![0.0_f32; probe_model.config.hidden_size];
        let mut logits = vec![0.0_f32; vocab];
        probe_model.prefill_tokens_into(&mut cache, prompt, &mut hidden);
        probe_model.logits_into(&hidden, &mut logits);
        let local = droska_infer::generate::argmax_first(&logits);
        probe_model.map_local_to_global(local)
    };
    let high_eos = probe_first_tok(&expected_high_prompt);
    let off_prompt = tok
        .encode_chat(&[ChatMessage::system("sys"), ChatMessage::user("hi")], &[], true, ReasoningEffort::Off, true)
        .unwrap();
    let off_eos = probe_first_tok(&off_prompt);
    assert_ne!(high_eos, im_end);
    assert_ne!(off_eos, im_end);

    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [im_end, high_eos, off_eos] }).to_string(),
    )
    .unwrap();
    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let (addr, _accept, _sched) =
        start_server_with_model(model, Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();

    let send_recv = |stream: &mut TcpStream, reader: &mut BufReader<TcpStream>, req: &ClientRequest| -> ServerEvent {
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            if matches!(
                ev,
                ServerEvent::Pong { .. }
                    | ServerEvent::Done { .. }
                    | ServerEvent::TurnError { .. }
                    | ServerEvent::Error { .. }
            ) {
                return ev;
            }
        }
    };

    // 1. Multi-turn StartTurn with history + High effort: immediate EOS before </think> triggers
    //    Malformed + rollback, so the follow-up ContinueUser prepends [</think>, <|im_end|>].
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());

        let ev1 = send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::StartTurn {
                system: "sys".to_owned(),
                history: history.clone(),
                user: "second".to_owned(),
                tools: Vec::new(),
                effort: "high".to_owned(),
                max_tokens: 4,
                temperature: Some(0.0),
                return_token_trace: false,
                include_logprobs: false,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
        );
        match ev1 {
            ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                stats,
                ..
            } => {
                assert_eq!(stats.pp_tokens, expected_high_prompt.len());
                assert_eq!(stats.tg_tokens, 1);
            }
            other => panic!("expected Malformed TurnError, got {other:?}"),
        }

        let expected_retry_suffix = tok
            .encode_user_turn_suffix("retry", ReasoningEffort::High)
            .unwrap();
        let ev2 = send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::ContinueUser {
                message: "retry".to_owned(),
            },
        );
        match ev2 {
            ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                // Rollback close for High effort prepends [</think>, <|im_end|>] (2 tokens).
                assert_eq!(stats.pp_tokens, expected_retry_suffix.len() + 2);
            }
            other => panic!("expected Done or TurnError on retry, got {other:?}"),
        }
    }

    // 2. Off effort: immediate non-im_end EOS completes as Done (no rollback), and ContinueUser
    //    prefills only the normal user suffix (no extra rollback close tokens).
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());

        let ev1 = send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::StartTurn {
                system: "sys".to_owned(),
                history: Vec::new(),
                user: "hi".to_owned(),
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 4,
                temperature: Some(0.0),
                return_token_trace: false,
                include_logprobs: false,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
        );
        match ev1 {
            ServerEvent::Done { stats, .. } => {
                assert_eq!(stats.pp_tokens, off_prompt.len());
                assert_eq!(stats.tg_tokens, 1);
            }
            other => panic!("expected Done on Off effort EOS, got {other:?}"),
        }

        let expected_next_suffix = tok
            .encode_user_turn_suffix("next", ReasoningEffort::Off)
            .unwrap();
        let ev2 = send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::ContinueUser {
                message: "next".to_owned(),
            },
        );
        match ev2 {
            ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                assert_eq!(stats.pp_tokens, expected_next_suffix.len());
            }
            other => panic!("expected Done or TurnError on continuation, got {other:?}"),
        }
    }

}

#[test]
fn synthetic_qwen4_prefix_snapshot_and_serve_prefix_cache_bit_exact() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::model::{MultiSlotScratch, PrefixSnapshot, SlotForwardItem};
    use droska_infer::serve::{ClientRequest, ServerEvent, start_server_with_model};

    let dir = common::TestTempDir::new("syn_prefix_cache");
    let (model, vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let model = Arc::new(model);

    // 1. Direct DecodeCache full snapshot -> restore into both fresh and dirty caches is bit-exact.
    let prefix_toks: Vec<u32> = (0..37).map(|i| ((i * 17 + 5) % 256) as u32).collect();
    let suffix_toks: Vec<u32> = (0..19).map(|i| ((i * 29 + 11) % 256) as u32).collect();
    let mut ref_cache = model.new_cache();
    let mut scratch: MultiSlotScratch = model.new_multi_slot_scratch(256);
    let mut ref_logits = vec![0.0_f32; vocab];
    model.forward_multi_slot_into(
        &mut [SlotForwardItem {
            cache: &mut ref_cache,
            tokens: &prefix_toks,
            logits_start: prefix_toks.len(),
        }],
        &mut scratch,
        &mut [],
    );
    let mut snap = PrefixSnapshot::default();
    ref_cache.save_full_snapshot(&mut snap);
    assert_eq!(snap.seq_len(), prefix_toks.len());
    assert_eq!(snap.fed_tokens(), prefix_toks.as_slice());

    model.forward_multi_slot_into(
        &mut [SlotForwardItem {
            cache: &mut ref_cache,
            tokens: &suffix_toks,
            logits_start: suffix_toks.len() - 1,
        }],
        &mut scratch,
        &mut ref_logits,
    );

    // Restore into a brand-new cache AND into a dirty cache that previously ran different tokens.
    let mut fresh_cache = model.new_cache();
    fresh_cache.restore_full_snapshot(&snap);
    let mut fresh_logits = vec![0.0_f32; vocab];
    model.forward_multi_slot_into(
        &mut [SlotForwardItem {
            cache: &mut fresh_cache,
            tokens: &suffix_toks,
            logits_start: suffix_toks.len() - 1,
        }],
        &mut scratch,
        &mut fresh_logits,
    );
    assert_eq!(
        fresh_logits, ref_logits,
        "fresh cache restore_full_snapshot must be bit-exact"
    );

    let mut dirty_cache = model.new_cache();
    let junk: Vec<u32> = (0..64).map(|i| ((i * 7 + 3) % 256) as u32).collect();
    model.forward_multi_slot_into(
        &mut [SlotForwardItem {
            cache: &mut dirty_cache,
            tokens: &junk,
            logits_start: junk.len(),
        }],
        &mut scratch,
        &mut [],
    );
    dirty_cache.restore_full_snapshot(&snap);
    assert_eq!(dirty_cache.seq_len(), prefix_toks.len());
    assert_eq!(dirty_cache.fed_tokens(), prefix_toks.as_slice());
    let mut dirty_logits = vec![0.0_f32; vocab];
    model.forward_multi_slot_into(
        &mut [SlotForwardItem {
            cache: &mut dirty_cache,
            tokens: &suffix_toks,
            logits_start: suffix_toks.len() - 1,
        }],
        &mut scratch,
        &mut dirty_logits,
    );
    assert_eq!(
        dirty_logits, ref_logits,
        "recycled dirty cache restore_full_snapshot must be bit-exact"
    );

    // 2. End-to-end serve PrefixCache test: multi-chunk system+tools (>256 tok), sys_tools_end
    //    hits, history_end hits, incremental multi-turn hits, and bit-exact greedy output vs cold.
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file.",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        }
    })];
    // Long system prompt so sys_tools_end > 256 tokens (exercises multi-chunk boundary stop).
    let long_system = "Shared system instructions for solver. ".repeat(10);

    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();

    let run_start_turn = |req: &ClientRequest| -> (String, droska_infer::serve::TurnStats) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut chunks = String::new();
        let mut line = String::new();
        let stats = loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { text } => chunks.push_str(&text),
                ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                    break stats;
                }
                ServerEvent::Error { message } => panic!("unexpected server error: {message}"),
                _ => {}
            }
        };
        let close = serde_json::to_string(&ClientRequest::Close).unwrap();
        let _ = stream.write_all(close.as_bytes());
        let _ = stream.write_all(b"\n");
        let _ = stream.flush();
        (chunks, stats)
    };

    let run_cold_reference = |req: &ClientRequest| -> String {
        let (ref_addr, _ra, _rs) = start_server_with_model(
            Arc::clone(&model),
            Arc::clone(&tok),
            "127.0.0.1:0",
            1,
        )
        .unwrap();
        let mut stream = TcpStream::connect(ref_addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut chunks = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { text } => chunks.push_str(&text),
                ServerEvent::Done { .. } | ServerEvent::TurnError { .. } => break,
                ServerEvent::Error { message } => panic!("cold ref error: {message}"),
                _ => {}
            }
        }
        chunks
    };

    // Turn 1 (cold): populates sys_tools_end (> 256 tokens).
    let req1 = ClientRequest::StartTurn {
        system: long_system.clone(),
        history: Vec::new(),
        user: "task alpha".to_owned(),
        tools: tools.clone(),
        effort: "off".to_owned(),
        max_tokens: 6,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let enc1 = tok
        .encode_chat_with_boundaries(
            &[
                ChatMessage::system(long_system.clone()),
                ChatMessage::user("task alpha"),
            ],
            &tools,
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let sys_tools_end = enc1.message_ends[0];
    assert!(
        sys_tools_end > 256,
        "expected multi-chunk sys_tools_end > 256, got {sys_tools_end}"
    );

    let (out1, stats1) = run_start_turn(&req1);
    assert_eq!(stats1.pp_tokens, enc1.token_ids.len());
    assert_eq!(out1, run_cold_reference(&req1));

    // Turn 2 (warm hit on sys_tools_end): skips prefilling sys_tools_end, bit-exact match vs cold!
    let req2 = ClientRequest::StartTurn {
        system: long_system.clone(),
        history: Vec::new(),
        user: "task beta with different prompt".to_owned(),
        tools: tools.clone(),
        effort: "off".to_owned(),
        max_tokens: 6,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let enc2 = tok
        .encode_chat_with_boundaries(
            &[
                ChatMessage::system(long_system.clone()),
                ChatMessage::user("task beta with different prompt"),
            ],
            &tools,
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let (out2, stats2) = run_start_turn(&req2);
    assert_eq!(
        stats2.pp_tokens,
        enc2.token_ids.len() - sys_tools_end,
        "Turn 2 must skip sys_tools_end"
    );
    assert_eq!(
        out2,
        run_cold_reference(&req2),
        "Turn 2 warm sys_tools_end hit must be bit-exact with cold prefill"
    );

    // Turn 3 (multi-turn with history1): hits sys_tools_end, populates history1_end.
    let history1 = vec![
        ChatMessage::user("first q"),
        ChatMessage::assistant(Some("first a".to_owned()), None, Vec::new()),
    ];
    let req3 = ClientRequest::StartTurn {
        system: long_system.clone(),
        history: history1.clone(),
        user: "follow up A".to_owned(),
        tools: tools.clone(),
        effort: "off".to_owned(),
        max_tokens: 6,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let mut msgs3 = vec![ChatMessage::system(long_system.clone())];
    msgs3.extend(history1.clone());
    msgs3.push(ChatMessage::user("follow up A"));
    let enc3 = tok
        .encode_chat_with_boundaries(&msgs3, &tools, true, ReasoningEffort::Off, true)
        .unwrap();
    let history1_end = enc3.message_ends[2];
    let (out3, stats3) = run_start_turn(&req3);
    assert_eq!(stats3.pp_tokens, enc3.token_ids.len() - sys_tools_end);
    assert_eq!(out3, run_cold_reference(&req3));

    // Turn 4 (same history1, different user): hits history1_end directly!
    let req4 = ClientRequest::StartTurn {
        system: long_system.clone(),
        history: history1.clone(),
        user: "follow up B".to_owned(),
        tools: tools.clone(),
        effort: "off".to_owned(),
        max_tokens: 6,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let mut msgs4 = vec![ChatMessage::system(long_system.clone())];
    msgs4.extend(history1.clone());
    msgs4.push(ChatMessage::user("follow up B"));
    let enc4 = tok
        .encode_chat_with_boundaries(&msgs4, &tools, true, ReasoningEffort::Off, true)
        .unwrap();
    let (out4, stats4) = run_start_turn(&req4);
    assert_eq!(
        stats4.pp_tokens,
        enc4.token_ids.len() - history1_end,
        "Turn 4 must hit history1_end"
    );
    assert_eq!(
        out4,
        run_cold_reference(&req4),
        "Turn 4 warm history_end hit must be bit-exact with cold prefill"
    );

    // Turn 5 (extended multi-turn history2 = history1 + [u2, a2]): hits history1_end incrementally!
    let mut history2 = history1;
    history2.push(ChatMessage::user("follow up A"));
    history2.push(ChatMessage::assistant(Some("answer A".to_owned()), None, Vec::new()));
    let req5 = ClientRequest::StartTurn {
        system: long_system.clone(),
        history: history2.clone(),
        user: "follow up C".to_owned(),
        tools: tools.clone(),
        effort: "off".to_owned(),
        max_tokens: 6,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let mut msgs5 = vec![ChatMessage::system(long_system)];
    msgs5.extend(history2);
    msgs5.push(ChatMessage::user("follow up C"));
    let enc5 = tok
        .encode_chat_with_boundaries(&msgs5, &tools, true, ReasoningEffort::Off, true)
        .unwrap();
    let (out5, stats5) = run_start_turn(&req5);
    assert_eq!(
        stats5.pp_tokens,
        enc5.token_ids.len() - history1_end,
        "Turn 5 must hit Turn 3's cached history1_end boundary"
    );
    assert_eq!(
        out5,
        run_cold_reference(&req5),
        "Turn 5 incremental history hit must be bit-exact with cold prefill"
    );

    // 3. Concurrent cold burst with a brand-new shared system prompt: the second queued StartTurn
    //    lazily picks up the snapshot populated by the first request.
    let burst_sys = "Brand new concurrent burst system instructions. ".repeat(9);
    let burst_reqs: Vec<ClientRequest> = ["burst user one", "burst user two"]
        .iter()
        .map(|u| ClientRequest::StartTurn {
            system: burst_sys.clone(),
            history: Vec::new(),
            user: (*u).to_owned(),
            tools: tools.clone(),
            effort: "off".to_owned(),
            max_tokens: 5,
            temperature: Some(0.0),
            return_token_trace: false,
            include_logprobs: false,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        })
        .collect();
    let burst_full_lens: Vec<usize> = ["burst user one", "burst user two"]
        .iter()
        .map(|u| {
            tok.encode_chat_with_boundaries(
                &[ChatMessage::system(burst_sys.clone()), ChatMessage::user(*u)],
                &tools,
                true,
                ReasoningEffort::Off,
                true,
            )
            .unwrap()
            .token_ids
            .len()
        })
        .collect();
    let burst_sys_end = tok
        .encode_chat_with_boundaries(
            &[
                ChatMessage::system(burst_sys),
                ChatMessage::user("burst user one"),
            ],
            &tools,
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap()
        .message_ends[0];
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let handles: Vec<_> = burst_reqs
        .iter()
        .cloned()
        .map(|req| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut stream = TcpStream::connect(addr).unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let payload = serde_json::to_string(&req).unwrap() + "\n";
                barrier.wait();
                stream.write_all(payload.as_bytes()).unwrap();
                stream.flush().unwrap();
                let mut chunks = String::new();
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).unwrap();
                    assert!(n > 0);
                    let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                    match ev {
                        ServerEvent::Chunk { text } => chunks.push_str(&text),
                        ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                            return (chunks, stats);
                        }
                        ServerEvent::Error { message } => panic!("burst error: {message}"),
                        _ => {}
                    }
                }
            })
        })
        .collect();
    let burst_res: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let hit_count = burst_res
        .iter()
        .zip(burst_full_lens.iter())
        .filter(|((_, st), full)| st.pp_tokens == *full - burst_sys_end)
        .count();
    assert_eq!(
        hit_count, 1,
        "expected exactly one cold populate and one cache hit in 2-client burst: {burst_res:?}"
    );
    for (i, (out, _)) in burst_res.iter().enumerate() {
        assert_eq!(
            *out,
            run_cold_reference(&burst_reqs[i]),
            "burst client {i} output must be bit-exact with cold reference"
        );
    }

    // 4. ReloadAdapter must invalidate PrefixCache so subsequent StartTurns re-prefill cleanly.
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let payload =
            serde_json::to_string(&ClientRequest::ReloadAdapter { path: None }).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0);
        let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
        assert!(
            matches!(ev, ServerEvent::AdapterReloaded { path: None, .. }),
            "expected AdapterReloaded, got {ev:?}"
        );
    }
    let (post_reload_out, post_reload_stats) = run_start_turn(&burst_reqs[0]);
    assert_eq!(
        post_reload_stats.pp_tokens, burst_full_lens[0],
        "ReloadAdapter must clear PrefixCache so repeated StartTurn prefills full prompt"
    );
    assert_eq!(post_reload_out, run_cold_reference(&burst_reqs[0]));

}

#[test]
fn synthetic_qwen4_serve_mixed_pp_tg_bit_exact_and_no_tg_freeze() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::sync::mpsc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::serve::{ClientRequest, ServerEvent, TurnStats, start_server_with_model};

    let dir = common::TestTempDir::new("syn_mixed_pp_tg");
    let (model, _vocab, _hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let model = Arc::new(model);

    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 4).unwrap();

    let req_tg = ClientRequest::StartTurn {
        system: "tg_sys".to_owned(),
        history: Vec::new(),
        user: "decode stream".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 14,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    // Long multi-chunk prefill (~1,400 tokens -> >= 6 chunks of 256) with a distinct system prompt.
    let req_long_pp = ClientRequest::StartTurn {
        system: "long_pp_sys".to_owned(),
        history: Vec::new(),
        user: "0123456789abcdef".repeat(88),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 4,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    // Short 1-chunk prefill launched alongside the long PP to exercise SRPF + coalescing + mixed TG.
    let req_short_pp = ClientRequest::StartTurn {
        system: "short_pp_sys".to_owned(),
        history: Vec::new(),
        user: "quick".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 4,
        temperature: Some(0.0),
        return_token_trace: false,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };

    let run_solo_ref = |req: &ClientRequest| -> String {
        let (ref_addr, _ra, _rs) = start_server_with_model(
            Arc::clone(&model),
            Arc::clone(&tok),
            "127.0.0.1:0",
            1,
        )
        .unwrap();
        let mut stream = TcpStream::connect(ref_addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let payload = serde_json::to_string(req).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut chunks = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { text } => chunks.push_str(&text),
                ServerEvent::Done { .. } | ServerEvent::TurnError { .. } => break,
                ServerEvent::Error { message } => panic!("solo ref error: {message}"),
                _ => {}
            }
        }
        chunks
    };

    let ref_tg = run_solo_ref(&req_tg);
    let ref_long = run_solo_ref(&req_long_pp);
    let ref_short = run_solo_ref(&req_short_pp);

    let (first_chunk_tx, first_chunk_rx) = mpsc::channel::<()>();
    let req_tg_c = req_tg.clone();
    let tg_handle = std::thread::spawn(move || -> (String, TurnStats, usize) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let payload = serde_json::to_string(&req_tg_c).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut chunks = String::new();
        let mut chunk_events = 0usize;
        let mut line = String::new();
        let mut signaled = false;
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { text } => {
                    chunks.push_str(&text);
                    chunk_events += 1;
                    if !signaled {
                        signaled = true;
                        let _ = first_chunk_tx.send(());
                    }
                }
                ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                    return (chunks, stats, chunk_events);
                }
                ServerEvent::Error { message } => panic!("tg client error: {message}"),
                _ => {}
            }
        }
    });

    // Wait until the TG stream is actively decoding before firing the long + short prefills.
    first_chunk_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("TG stream must emit first chunk promptly");

    let run_client = |req: ClientRequest| {
        std::thread::spawn(move || -> (String, TurnStats) {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let payload = serde_json::to_string(&req).unwrap() + "\n";
            stream.write_all(payload.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut chunks = String::new();
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).unwrap();
                assert!(n > 0);
                let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                match ev {
                    ServerEvent::Chunk { text } => chunks.push_str(&text),
                    ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                        return (chunks, stats);
                    }
                    ServerEvent::Error { message } => panic!("pp client error: {message}"),
                    _ => {}
                }
            }
        })
    };

    let long_handle = run_client(req_long_pp);
    let short_handle = run_client(req_short_pp);

    let (out_tg, stats_tg, chunk_events) = tg_handle.join().unwrap();
    let (out_long, stats_long) = long_handle.join().unwrap();
    let (out_short, stats_short) = short_handle.join().unwrap();

    // 1. Mixed PP+TG must produce bit-exact identical output to unmixed solo execution.
    assert_eq!(out_tg, ref_tg, "mixed TG stream must match solo reference bit-exact");
    assert_eq!(out_long, ref_long, "mixed long PP must match solo reference bit-exact");
    assert_eq!(out_short, ref_short, "mixed short PP must match solo reference bit-exact");
    assert!(chunk_events > 0);
    assert!(stats_long.pp_ms > 0.0 && stats_short.pp_ms > 0.0);

    // 2. Under Sarathi mixed PP+TG, the active TG stream is admitted on EVERY step alongside the
    //    long prefill instead of freezing in `queue_ms` for the entire duration of `long_pp.pp_ms`.
    assert!(
        stats_tg.queue_ms < stats_long.pp_ms * 0.5,
        "TG stream should not freeze behind long PP: tg_stats={stats_tg:?} long_stats={stats_long:?}"
    );

}

#[test]
fn synthetic_qwen4_deferred_gdn_commit_and_adaptive_multi_order_pld() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::model::{SpecSlotForwardItem, SpecVerifyStash};
    use droska_infer::serve::{ClientRequest, ServerEvent, TurnStats, start_server_with_model};

    let dir = common::TestTempDir::new("syn_deferred_pld");
    let (model, vocab, hidden) = build_multi_slot_test_model(&dir, 264);
    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let model = Arc::new(model);

    // 1. Direct deferred speculative verify + commit across commit_len = 0, 1 (j=0), 2 (j=1),
    //    3 (j=2), and 5 (accept-all), crossing QSA indexer compression & budget boundaries.
    let prefix: Vec<u32> = (0..13).map(|i| ((i * 19 + 7) % 250) as u32).collect();
    let verify_seq = [41u32, 73, 12, 99, 18];
    let follow_toks = [64u32, 105];

    let mut base_cache = model.new_cache();
    let mut base_h = vec![0.0_f32; hidden];
    model.prefill_tokens_into(&mut base_cache, &prefix, &mut base_h);
    let mut base_ckpt = droska_infer::model::DecodeCacheCheckpoint::default();
    base_cache.save_checkpoint(&mut base_ckpt);

    // Non-speculative token-by-token reference for each prefix length `0..=5`.
    let mut ref_verify_logits = vec![0.0_f32; verify_seq.len() * vocab];
    {
        let mut c_ref = model.new_cache();
        model.prefill_tokens_into(&mut c_ref, &prefix, &mut base_h);
        for (i, &tok_id) in verify_seq.iter().enumerate() {
            model.forward_logits_into(
                &mut c_ref,
                tok_id,
                &mut ref_verify_logits[i * vocab..(i + 1) * vocab],
            );
        }
    }

    let mut stash = SpecVerifyStash::default();
    let mut spec_logits = vec![0.0_f32; verify_seq.len() * vocab];
    for &commit_len in &[0usize, 1, 2, 3, verify_seq.len()] {
        let mut c_spec = model.new_cache();
        model.prefill_tokens_into(&mut c_spec, &prefix, &mut base_h);
        let pos_before = c_spec.seq_len();
        model.forward_spec_verify_into(&mut c_spec, &verify_seq, &mut stash, &mut spec_logits);

        // Before commit, cache.seq_len() and fed_tokens() remain untouched.
        assert_eq!(c_spec.seq_len(), pos_before);
        assert_eq!(c_spec.fed_tokens(), prefix.as_slice());

        // Speculative verify batch logits match non-speculative token-by-token decode.
        let max_verify_diff = spec_logits
            .iter()
            .zip(&ref_verify_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_verify_diff < 1e-4,
            "verify logits diff={max_verify_diff} at commit_len={commit_len}"
        );

        // Commit `commit_len` tokens and verify exact state + follow-up logits vs token-by-token.
        model.commit_spec_verify(&mut c_spec, &stash, commit_len);
        assert_eq!(c_spec.seq_len(), prefix.len() + commit_len);
        let mut expected_fed = prefix.clone();
        expected_fed.extend_from_slice(&verify_seq[..commit_len]);
        assert_eq!(c_spec.fed_tokens(), expected_fed.as_slice());

        let mut c_ref = model.new_cache();
        model.prefill_tokens_into(&mut c_ref, &prefix, &mut base_h);
        let mut ref_tmp = vec![0.0_f32; vocab];
        for &tok_id in &verify_seq[..commit_len] {
            model.forward_logits_into(&mut c_ref, tok_id, &mut ref_tmp);
        }
        let mut got_follow = vec![0.0_f32; vocab];
        let mut ref_follow = vec![0.0_f32; vocab];
        for &ft in &follow_toks {
            model.forward_logits_into(&mut c_spec, ft, &mut got_follow);
            model.forward_logits_into(&mut c_ref, ft, &mut ref_follow);
            let max_diff = got_follow
                .iter()
                .zip(&ref_follow)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "post-commit follow-up diff={max_diff} commit_len={commit_len} tok={ft}"
            );
        }
    }

    // 2. Mixed multi-slot batch: slot 0 deferred (`spec_stash: Some`) + slot 1 committed (`None`).
    {
        let mut c0 = model.new_cache();
        let mut c1 = model.new_cache();
        let mut c1_ref = model.new_cache();
        model.prefill_tokens_into(&mut c0, &prefix, &mut base_h);
        model.prefill_tokens_into(&mut c1, &prefix[..9], &mut base_h);
        model.prefill_tokens_into(&mut c1_ref, &prefix[..9], &mut base_h);

        let mut scratch = model.new_multi_slot_scratch(32);
        let mut mix_stash = SpecVerifyStash::default();
        let s1_tok = 55u32;
        let mut mix_logits = vec![0.0_f32; (verify_seq.len() + 1) * vocab];
        let mut items = [
            SpecSlotForwardItem {
                cache: &mut c0,
                tokens: &verify_seq,
                logits_start: 0,
                spec_stash: Some(&mut mix_stash),
            },
            SpecSlotForwardItem {
                cache: &mut c1,
                tokens: std::slice::from_ref(&s1_tok),
                logits_start: 0,
                spec_stash: None,
            },
        ];
        model.forward_multi_slot_with_spec_into(&mut items, &mut scratch, &mut mix_logits);
        // Slot 1 committed immediately; slot 0 deferred until `commit_spec_verify`.
        assert_eq!(c0.seq_len(), prefix.len());
        assert_eq!(c1.seq_len(), 10);
        let mut ref_s1 = vec![0.0_f32; vocab];
        model.forward_logits_into(&mut c1_ref, s1_tok, &mut ref_s1);
        let s1_diff = mix_logits[verify_seq.len() * vocab..]
            .iter()
            .zip(&ref_s1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(s1_diff < 1e-4, "mixed slot 1 logits diff={s1_diff}");

        model.commit_spec_verify(&mut c0, &mix_stash, 2);
        assert_eq!(c0.seq_len(), prefix.len() + 2);
        let mut c0_ref = model.new_cache();
        model.prefill_tokens_into(&mut c0_ref, &prefix, &mut base_h);
        let mut tmp = vec![0.0_f32; vocab];
        for &tok_id in &verify_seq[..2] {
            model.forward_logits_into(&mut c0_ref, tok_id, &mut tmp);
        }
        let mut g0 = vec![0.0_f32; vocab];
        let mut r0 = vec![0.0_f32; vocab];
        model.forward_logits_into(&mut c0, 77, &mut g0);
        model.forward_logits_into(&mut c0_ref, 77, &mut r0);
        let d0 = g0.iter().zip(&r0).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(d0 < 1e-5, "mixed slot 0 post-commit diff={d0}");
    }

    // 3. Multi-order PLD (max_draft=6) matches PLD=0 bit-exact on greedy tokens & follow-up state,
    //    and triggers drafting automatically in `serve.rs` at S=1!
    let base_prompt = [65u32, 66, 67, 68, 69, 70, 71, 72];
    let mut probe = model.new_cache();
    let mut ph = vec![0.0_f32; hidden];
    model.prefill_tokens_into(&mut probe, &base_prompt, &mut ph);
    let mut pl = model.logits(&ph);
    let mut greedy_tail = Vec::new();
    for _ in 0..12 {
        let g = model.map_local_to_global(droska_infer::generate::argmax_first(&pl));
        if model.gen_config.eos_token_ids.contains(&g) {
            break;
        }
        greedy_tail.push(g);
        pl = model.forward_logits(&mut probe, g);
    }
    let mut pld_prompt = base_prompt.to_vec();
    pld_prompt.extend_from_slice(&greedy_tail);

    let cfg_pld6 = SamplingConfig {
        prompt_lookup_draft: 6,
        ..SamplingConfig::greedy()
    };
    let cfg_pld0 = SamplingConfig {
        prompt_lookup_draft: 0,
        ..SamplingConfig::greedy()
    };
    let mut g_cache_6 = model.new_cache();
    let mut g_cache_0 = model.new_cache();
    let res_6 = generate(&model, &tok, &mut g_cache_6, &pld_prompt, 14, &cfg_pld6, |_| {}).unwrap();
    let res_0 = generate(&model, &tok, &mut g_cache_0, &pld_prompt, 14, &cfg_pld0, |_| {}).unwrap();
    assert_eq!(res_6.generated_ids, res_0.generated_ids);
    assert_eq!(g_cache_6.fed_tokens(), g_cache_0.fed_tokens());
    assert_eq!(res_0.draft_steps, 0);

    let mut sess_6 = ChatSession::new(&model, &tok, Some(1)).unwrap();
    let mut sess_0 = ChatSession::new(&model, &tok, Some(1)).unwrap();
    sess_6.append_tokens(&pld_prompt).unwrap();
    sess_0.append_tokens(&pld_prompt).unwrap();
    let turn_6 = sess_6.generate_turn(14, &cfg_pld6, |_| {}).unwrap();
    let turn_0 = sess_0.generate_turn(14, &cfg_pld0, |_| {}).unwrap();
    assert_eq!(turn_6.generated_ids, turn_0.generated_ids);
    assert_eq!(sess_6.cache().fed_tokens(), sess_0.cache().fed_tokens());

    // 4. Verify `serve.rs` S=1 adaptive PLD matches non-speculative greedy output bit-exact.
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();
    // Seed a user prompt containing the model's own greedy continuation so S=1 adaptive PLD hits.
    let seed_msgs = [
        droska_infer::tokenizer::ChatMessage::system("sys"),
        droska_infer::tokenizer::ChatMessage::user("hello world"),
    ];
    let seed_ids = tok
        .encode_chat(&seed_msgs, &[], true, droska_infer::tokenizer::ReasoningEffort::Off, true)
        .unwrap();
    let mut sc = model.new_cache();
    let seed_gen = generate(&model, &tok, &mut sc, &seed_ids, 12, &cfg_pld0, |_| {}).unwrap();
    let seeded_user = format!("hello world {}{}", seed_gen.text, seed_gen.text);

    let req_msgs = [
        droska_infer::tokenizer::ChatMessage::system("sys"),
        droska_infer::tokenizer::ChatMessage::user(seeded_user.clone()),
    ];
    let req_ids = tok
        .encode_chat(&req_msgs, &[], true, droska_infer::tokenizer::ReasoningEffort::Off, true)
        .unwrap();
    let mut direct_c = model.new_cache();
    let direct_out = generate(&model, &tok, &mut direct_c, &req_ids, 16, &cfg_pld0, |_| {}).unwrap();

    let req = ClientRequest::StartTurn {
        system: "sys".to_owned(),
        history: Vec::new(),
        user: seeded_user,
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 16,
        temperature: Some(0.0),
        return_token_trace: true,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let payload = serde_json::to_string(&req).unwrap() + "\n";
    stream.write_all(payload.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut srv_text = String::new();
    let mut line = String::new();
    let srv_stats: TurnStats = loop {
        line.clear();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0);
        let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
        match ev {
            ServerEvent::Chunk { text } => srv_text.push_str(&text),
            ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => {
                break stats;
            }
            ServerEvent::Error { message } => panic!("serve error: {message}"),
            _ => {}
        }
    };
    assert_eq!(
        srv_text, direct_out.text,
        "serve S=1 adaptive PLD output must match PLD=0 bit-exact"
    );
    assert!(srv_stats.tg_tokens > 0);

}

#[test]
fn synthetic_qwen4_fused_lm_head_exact_topk_serve_and_generate_parity() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;

    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use droska_infer::generate::sample_next_token_with_buf;
    use droska_infer::lmhead_topk::{LmHeadTopkReq, LmHeadTopkScratch};
    use droska_infer::quant::{W8_BLOCK_BYTES, W8_GROUP, w8_row_bytes};
    use droska_infer::serve::{ClientRequest, ServerEvent, TurnStats, start_server_with_model};
    use droska_infer::tokenizer::{ChatMessage, ReasoningEffort};

    let dir_bf16 = common::TestTempDir::new("lmhead_topk_bf16");
    let dir_w8 = common::TestTempDir::new("lmhead_topk_w8");

    let hidden = 64usize;
    let vocab = 264usize;
    let hc_count = 4usize;
    let hc_lowrank = 16usize;
    let n_exp = 2usize;
    let i_moe = 16usize;
    let i_sh = 16usize;
    let cfg = serde_json::json!({
        "text_config": {
            "vocab_size": vocab,
            "lm_head_vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "dropped_attn_layers": [0],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 2,
            "output_gate_type": "sigmoid",
            "num_experts": n_exp,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 2,
            "indexer_budget": 16,
            "ple_layer_ids": [],
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 2,
            "split_ngram_parts": 1,
            "eos_token_id": 257
        }
    });
    let gen_cfg = serde_json::json!({ "eos_token_id": [257, 262] }).to_string();
    let mut tok_lines = Vec::new();
    for b in 0..=255u8 {
        tok_lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    let tok_cfg = serde_json::json!({
        "added_tokens_decoder": {
            "256": { "content": "<|im_start|>" },
            "257": { "content": "<|im_end|>" },
            "258": { "content": "<tool_call>" },
            "259": { "content": "</tool_call>" },
            "260": { "content": "<think>" },
            "261": { "content": "</think>" },
            "262": { "content": "<|endoftext|>" },
            "263": { "content": "<|pad|>" }
        }
    })
    .to_string();
    for d in [&dir_bf16, &dir_w8] {
        fs::write(d.join("config.json"), cfg.to_string()).unwrap();
        fs::write(d.join("generation_config.json"), &gen_cfg).unwrap();
        fs::write(d.join("tiktoken.model"), tok_lines.join("\n")).unwrap();
        fs::write(d.join("tokenizer_config.json"), &tok_cfg).unwrap();
    }

    let mut seed = 1337u64;
    let mut next_seed = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    let mut tb_bf = TensorBuilder::new();
    let mut tb_w8 = TensorBuilder::new();
    let mut add_both = |name: &str, shape: Vec<usize>, s: u64| {
        tb_bf.add_bf16(name.to_owned(), shape.clone(), s);
        tb_w8.add_bf16(name.to_owned(), shape, s);
    };
    add_both("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_count * hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_count * hidden], next_seed());
    add_both("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_count * hidden, hc_lowrank], next_seed());
    let lp = "model.language_model.layers.0";
    add_both(&format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), vec![hc_lowrank, hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), vec![hc_count * hidden, hc_lowrank], next_seed());
    add_both(&format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_count * hidden], next_seed());
    add_both(&format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
    add_both(&format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
    add_both(&format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
    add_both(&format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());

    let rb = w8_row_bytes(hidden);
    let mut lm_packed = vec![0u8; vocab * rb];
    let mut lm_bf16 = vec![0u8; vocab * hidden * 2];
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    for r in 0..vocab {
        for g in 0..(hidden / W8_GROUP) {
            let mut vals = [0.0_f32; W8_GROUP];
            let mut max_abs = 0.0_f32;
            for v in &mut vals {
                *v = (next_rand(&mut rng) - 0.5) * 0.4;
                max_abs = max_abs.max(v.abs());
            }
            let sc_bf16 = f32_to_bf16((max_abs / 127.0).max(1e-12));
            let sc = f32::from_bits((sc_bf16 as u32) << 16);
            let off = r * rb + g * W8_BLOCK_BYTES;
            lm_packed[off..off + 2].copy_from_slice(&sc_bf16.to_le_bytes());
            for i in 0..W8_GROUP {
                let q = (vals[i] / sc).round().clamp(-127.0, 127.0) as i8;
                lm_packed[off + 2 + i] = q as u8;
                let b_off = (r * hidden + g * W8_GROUP + i) * 2;
                lm_bf16[b_off..b_off + 2].copy_from_slice(&f32_to_bf16((q as f32) * sc).to_le_bytes());
            }
        }
    }
    tb_bf.add_bf16_raw("lm_head.weight", vec![vocab, hidden], lm_bf16);
    tb_w8.add_u8("lm_head.weight.w8_g64", vec![vocab, rb], lm_packed);
    tb_bf.write(&dir_bf16.join("model.safetensors"));
    tb_w8.write(&dir_w8.join("model.safetensors"));

    let tok = Arc::new(Qwen4Tokenizer::load(&dir_bf16).unwrap());

    // 1. BF16: compare `load` (exact top-K fused ON) vs `load_for_training` (exact top-K OFF -> full logits).
    let m_fast = Arc::new(Qwen4Model::load(&dir_bf16).unwrap());
    let m_full = Arc::new(Qwen4Model::load_for_training(&dir_bf16).unwrap());
    assert!(m_fast.has_lm_head_topk_index());
    assert!(!m_full.has_lm_head_topk_index());

    let prompt: Vec<u32> = b"def foo(x): return x + 1\ndef foo(x): return ".iter().map(|&b| b as u32).collect();
    let cfgs = [
        SamplingConfig::greedy(),
        SamplingConfig {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 1.5,
            abort_on_loop: false,
            seed: Some(777),
            compute_logprobs: false,
            prompt_lookup_draft: 0,
        },
        SamplingConfig {
            temperature: 0.8,
            top_k: 12,
            top_p: 0.9,
            presence_penalty: -1.25,
            abort_on_loop: false,
            seed: Some(999),
            compute_logprobs: false,
            prompt_lookup_draft: 0,
        },
        SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 1.5,
            abort_on_loop: false,
            seed: Some(123),
            compute_logprobs: false,
            prompt_lookup_draft: 4,
        },
    ];
    for cfg_s in &cfgs {
        let mut c_fast = m_fast.new_cache();
        let mut c_full = m_full.new_cache();
        let g_fast = generate(&m_fast, &tok, &mut c_fast, &prompt, 16, cfg_s, |_| {}).unwrap();
        let g_full = generate(&m_full, &tok, &mut c_full, &prompt, 16, cfg_s, |_| {}).unwrap();
        assert_eq!(g_fast.generated_ids, g_full.generated_ids, "generate mismatch for {cfg_s:?}");

        let mut s_fast = ChatSession::new(&m_fast, &tok, Some(55)).unwrap();
        let mut s_full = ChatSession::new(&m_full, &tok, Some(55)).unwrap();
        s_fast.append_tokens(&prompt).unwrap();
        s_full.append_tokens(&prompt).unwrap();
        let t_fast = s_fast.generate_turn(16, cfg_s, |_| {}).unwrap();
        let t_full = s_full.generate_turn(16, cfg_s, |_| {}).unwrap();
        assert_eq!(t_fast.generated_ids, t_full.generated_ids, "ChatSession mismatch for {cfg_s:?}");
    }

    // 2. Serve fused Stage-3 parity (greedy + PLD + logprobs fallback) vs full-logits `m_full`.
    let (addr_fast, _a1, _s1) =
        start_server_with_model(Arc::clone(&m_fast), Arc::clone(&tok), "127.0.0.1:0", 4).unwrap();
    let (addr_full, _a2, _s2) =
        start_server_with_model(Arc::clone(&m_full), Arc::clone(&tok), "127.0.0.1:0", 4).unwrap();
    let run_req = |addr: std::net::SocketAddr, include_logprobs: bool, temp: f32| -> (String, TurnStats) {
        let req = ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "hello world hello world".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 14,
            temperature: Some(temp),
            return_token_trace: true,
            include_logprobs,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        };
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        stream.write_all((serde_json::to_string(&req).unwrap() + "\n").as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut text = String::new();
        let mut line = String::new();
        let stats = loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            match serde_json::from_str::<ServerEvent>(line.trim()).unwrap() {
                ServerEvent::Chunk { text: ch } => text.push_str(&ch),
                ServerEvent::Done { stats, .. } | ServerEvent::TurnError { stats, .. } => break stats,
                ServerEvent::Error { message } => panic!("serve error: {message}"),
                _ => {}
            }
        };
        (text, stats)
    };
    let (tx_fast, st_fast) = run_req(addr_fast, false, 0.0);
    let (tx_full, st_full) = run_req(addr_full, false, 0.0);
    assert_eq!(tx_fast, tx_full, "serve fused greedy text mismatch");
    assert_eq!(st_fast.tg_tokens, st_full.tg_tokens);
    let (tx_fast_lp, _) = run_req(addr_fast, true, 0.0);
    let (tx_full_lp, _) = run_req(addr_full, true, 0.0);
    assert_eq!(tx_fast_lp, tx_full_lp, "serve include_logprobs fallback mismatch");

    // 3. W8 model: verify `lm_head_exact_topk_batch_into` + `generate` match full `forward_logits_into` bit-exact.
    let m_w8 = Qwen4Model::load(&dir_w8).unwrap();
    if m_w8.has_lm_head_topk_index() {
        let mut c_gen = m_w8.new_cache();
        let g_w8 = generate(&m_w8, &tok, &mut c_gen, &prompt, 12, &SamplingConfig::greedy(), |_| {}).unwrap();

        let mut c_ref = m_w8.new_cache();
        let mut h = vec![0.0_f32; hidden];
        let mut full_l = vec![0.0_f32; vocab];
        let mut cands = Vec::new();
        let mut rng_s = 1u64;
        m_w8.prefill_tokens_into(&mut c_ref, &prompt, &mut h);
        m_w8.logits_into(&h, &mut full_l);
        let mut ref_ids = Vec::new();
        let mut topk_scratch = LmHeadTopkScratch::default();
        for _ in 0..12 {
            let mut out = [Vec::new()];
            m_w8.lm_head_exact_topk_batch_into(
                &h,
                &[LmHeadTopkReq {
                    k: 20,
                    presence_penalty: 0.0,
                    seen_local_ids: &[],
                }],
                &mut topk_scratch,
                &mut out,
            );
            let local = sample_next_token_with_buf(&full_l, &SamplingConfig::greedy(), &mut rng_s, &mut cands);
            assert_eq!(out[0][0].0, local);
            assert_eq!(out[0][0].1.to_bits(), full_l[local as usize].to_bits());
            let global = m_w8.map_local_to_global(local);
            if m_w8.gen_config.eos_token_ids.contains(&global) {
                break;
            }
            ref_ids.push(global);
            if ref_ids.len() < 12 {
                m_w8.forward_hidden_into(&mut c_ref, global, &mut h);
                m_w8.logits_into(&h, &mut full_l);
            }
        }
        assert_eq!(g_w8.generated_ids, ref_ids, "W8 exact-topk generate mismatch");
    }

    // Verify ChatMessage/ReasoningEffort encode sanity in test model.
    let _ = tok.encode_chat(
        &[ChatMessage::user("hi")],
        &[],
        false,
        ReasoningEffort::Off,
        true,
    );


}

#[test]
fn synthetic_qwen4_paged_kv_cross_page_drskkv01_snapshot_and_spec_commit() {
    use droska_infer::model::{PrefixSnapshot, SpecSlotForwardItem, SpecVerifyStash};

    let dir = common::TestTempDir::new("paged_kv");
    let (model, vocab, hidden) = build_multi_slot_test_model(&dir, 264);

    // 1. Deferred speculative verify + commit crossing the 64-token page boundary (62 -> 67).
    let prefix62: Vec<u32> = (0..62).map(|i| ((i * 23 + 5) % 250) as u32).collect();
    let verify5 = [11u32, 29, 47, 83, 101];
    let follow = [71u32, 133];
    let mut h_tmp = vec![0.0_f32; hidden];
    let mut stash = SpecVerifyStash::default();
    let mut spec_logits = vec![0.0_f32; verify5.len() * vocab];
    for &commit_len in &[0usize, 2, 5] {
        let mut c_spec = model.new_cache();
        model.prefill_tokens_into(&mut c_spec, &prefix62, &mut h_tmp);
        model.forward_spec_verify_into(&mut c_spec, &verify5, &mut stash, &mut spec_logits);
        model.commit_spec_verify(&mut c_spec, &stash, commit_len);
        assert_eq!(c_spec.seq_len(), prefix62.len() + commit_len);

        let mut c_ref = model.new_cache();
        model.prefill_tokens_into(&mut c_ref, &prefix62, &mut h_tmp);
        let mut ref_tmp = vec![0.0_f32; vocab];
        for &tok_id in &verify5[..commit_len] {
            model.forward_logits_into(&mut c_ref, tok_id, &mut ref_tmp);
        }
        let mut got = vec![0.0_f32; vocab];
        let mut exp = vec![0.0_f32; vocab];
        for &ft in &follow {
            model.forward_logits_into(&mut c_spec, ft, &mut got);
            model.forward_logits_into(&mut c_ref, ft, &mut exp);
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(max_d < 1e-5, "cross-page spec commit_len={commit_len} diff={max_d}");
        }
    }

    // 2. DRSKKV01 save/load round-trip across >3 pages (195 tokens, non-multiple of 64).
    let long195: Vec<u32> = (0..195).map(|i| ((i * 37 + 13) % 250) as u32).collect();
    let mut c_orig = model.new_cache();
    model.prefill_tokens_into(&mut c_orig, &long195, &mut h_tmp);
    let kv_path = dir.join("paged_195.kv");
    c_orig.save_to_file(&kv_path).unwrap();
    let mut c_loaded = model.load_cache_from_file(&kv_path).unwrap();
    assert_eq!(c_loaded.seq_len(), 195);
    assert_eq!(c_loaded.fed_tokens(), long195.as_slice());
    let mut l_orig = vec![0.0_f32; vocab];
    let mut l_loaded = vec![0.0_f32; vocab];
    for &ft in &[17u32, 92, 203] {
        model.forward_logits_into(&mut c_orig, ft, &mut l_orig);
        model.forward_logits_into(&mut c_loaded, ft, &mut l_loaded);
        for (a, b) in l_orig.iter().zip(&l_loaded) {
            assert_eq!(a.to_bits(), b.to_bits(), "DRSKKV01 paged reload must be bit-exact");
        }
    }

    // 3. PrefixSnapshot CoW restore at pos=100 (partial page 1) into two concurrent slots
    //    diverging across page boundary 1 -> 2 in the SAME multi-slot forward batch!
    let prefix100: Vec<u32> = (0..100).map(|i| ((i * 17 + 3) % 250) as u32).collect();
    let suffix_a: Vec<u32> = (0..35).map(|i| ((i * 11 + 1) % 250) as u32).collect();
    let suffix_b: Vec<u32> = (0..35).map(|i| ((i * 29 + 9) % 250) as u32).collect();
    let mut c_base = model.new_cache();
    model.prefill_tokens_into(&mut c_base, &prefix100, &mut h_tmp);
    let mut snap = PrefixSnapshot::default();
    c_base.save_full_snapshot(&mut snap);

    let mut c_a = model.new_cache();
    let mut c_b = model.new_cache();
    c_a.restore_full_snapshot(&snap);
    c_b.restore_full_snapshot(&snap);

    let mut scratch = model.new_multi_slot_scratch(suffix_a.len() + suffix_b.len());
    let mut bat_logits = vec![0.0_f32; (suffix_a.len() + suffix_b.len()) * vocab];
    let mut items = [
        SpecSlotForwardItem {
            cache: &mut c_a,
            tokens: &suffix_a,
            logits_start: 0,
            spec_stash: None,
        },
        SpecSlotForwardItem {
            cache: &mut c_b,
            tokens: &suffix_b,
            logits_start: 0,
            spec_stash: None,
        },
    ];
    model.forward_multi_slot_with_spec_into(&mut items, &mut scratch, &mut bat_logits);

    // Reference from-scratch runs for A, B, and uncorrupted snapshot probe.
    let mut c_ref_a = model.new_cache();
    let mut seq_a = prefix100.clone();
    seq_a.extend_from_slice(&suffix_a);
    model.prefill_tokens_into(&mut c_ref_a, &seq_a, &mut h_tmp);
    let mut l_got_a = vec![0.0_f32; vocab];
    let mut l_ref_a = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut c_a, 88, &mut l_got_a);
    model.forward_logits_into(&mut c_ref_a, 88, &mut l_ref_a);
    let da = l_got_a.iter().zip(&l_ref_a).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(da < 1e-4, "CoW slot A post-diverge diff={da}");

    let mut c_ref_b = model.new_cache();
    let mut seq_b = prefix100.clone();
    seq_b.extend_from_slice(&suffix_b);
    model.prefill_tokens_into(&mut c_ref_b, &seq_b, &mut h_tmp);
    let mut l_got_b = vec![0.0_f32; vocab];
    let mut l_ref_b = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut c_b, 88, &mut l_got_b);
    model.forward_logits_into(&mut c_ref_b, 88, &mut l_ref_b);
    let db = l_got_b.iter().zip(&l_ref_b).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(db < 1e-4, "CoW slot B post-diverge diff={db}");

    // Snapshot itself must be completely untouched after both slots diverged!
    let mut c_snap_check = model.new_cache();
    c_snap_check.restore_full_snapshot(&snap);
    let mut l_snap = vec![0.0_f32; vocab];
    let mut l_base = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut c_snap_check, 44, &mut l_snap);
    model.forward_logits_into(&mut c_base, 44, &mut l_base);
    for (a, b) in l_snap.iter().zip(&l_base) {
        assert_eq!(a.to_bits(), b.to_bits(), "PrefixSnapshot CoW mutated original snapshot!");
    }

}

fn write_byte_tokenizer_files(dir: &Path) {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;

    let mut lines = Vec::new();
    for b in 0..=255u8 {
        lines.push(format!("{} {b}", BASE64.encode([b])));
    }
    fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<tool_call>" },
                "259": { "content": "</tool_call>" },
                "260": { "content": "<think>" },
                "261": { "content": "</think>" },
                "262": { "content": "<|endoftext|>" },
                "263": { "content": "<|pad|>" }
            }
        })
        .to_string(),
    )
    .unwrap();
}

/// Build a synthetic Qwen4 checkpoint (`hidden = 64` so `HotDraftHead` exercises `W4R32` VNNI!)
/// optionally containing all 31 native `mtp.*` tensors (and optional `ple_base_snapshot`).
fn build_synthetic_mtp_checkpoint(
    dir: &Path,
    include_mtp: bool,
    ple_base_snapshot: Option<&Path>,
    dropped_attn_layers: &[usize],
) {
    let vocab = 264usize;
    let hidden = 64usize;
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 16usize;
    let n_layers = 4usize;

    let l_conv_k = 4usize;
    let l_nk = 2usize;
    let l_nv = 4usize;
    let l_dk = 8usize;
    let l_dv = 8usize;
    let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
    let val_dim = l_nv * l_dv;

    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let i_nq = 4usize;
    let i_kv = 1usize;
    let i_hd = 16usize;
    let i_budget = 8usize;
    let i_comp = 4usize;

    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 16usize;
    let i_sh = 16usize;

    let mut text_cfg = serde_json::json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "dropped_attn_layers": dropped_attn_layers,
        "rms_norm_eps": 1e-6,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "ple_layer_ids": [],
        "ple_embed_dim": hidden,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "split_ngram_parts": 2,
        "eos_token_id": 262,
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
        "mtp": { "num_hidden_layers": 1, "rope_theta": 10000.0 },
        "indexer_n_heads": i_nq,
        "indexer_kv_heads": i_kv,
        "indexer_head_dim": i_hd,
        "indexer_budget": i_budget,
        "indexer_compress_ratio": i_comp,
        "num_experts": n_exp,
        "num_experts_per_tok": k_exp,
        "moe_intermediate_size": i_moe,
        "shared_expert_intermediate_size": i_sh,
    });
    if let Some(base) = ple_base_snapshot {
        text_cfg["ple_base_snapshot"] = serde_json::json!(base.to_string_lossy());
    }
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text_cfg,
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": [257, 262] }).to_string(),
    )
    .unwrap();
    write_byte_tokenizer_files(dir);

    let mut tb = TensorBuilder::new();
    let mut seed = 1001u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    // Scale embed & lm_head so argmax logits are confident (> 0.65 softmax probability) on a subset
    // of tokens, exercising BOTH D=1 acceptance, D=2 confidence-gated chaining, and rejections.
    let mut emb_bytes = Vec::with_capacity(vocab * hidden * 2);
    for t in 0..vocab {
        for d in 0..hidden {
            let v = if d == 0 {
                0.8_f32
            } else {
                let s = ((t * 131 + d * 17) % 97) as f32 / 97.0 - 0.5;
                s * 0.2
            };
            emb_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    tb.add_bf16_raw(
        "model.language_model.embed_tokens.weight",
        vec![vocab, hidden],
        emb_bytes,
    );

    // Craft `lm_head`: non-EOS token `b'a'` (97) has a strong positive bias along channel 0 so
    // target & MTP share high confidence (triggering D=2!), while other channels vary by state.
    let mut lm_bytes = Vec::with_capacity(vocab * hidden * 2);
    for t in 0..vocab {
        for d in 0..hidden {
            let v = if t == 97 && d == 0 {
                3.5_f32
            } else if (t == 257 || t == 262) && d == 0 {
                -3.0_f32
            } else {
                let s = ((t * 73 + d * 29 + 11) % 101) as f32 / 101.0 - 0.5;
                s * 0.6
            };
            lm_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    tb.add_bf16_raw("lm_head.weight", vec![vocab, hidden], lm_bytes);

    let final_hc_norm_seed = next_seed();
    let final_hc_down_seed = next_seed();
    let final_hc_up_seed = next_seed();
    tb.add_bf16_scaled(
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        vec![hc_hidden],
        final_hc_norm_seed,
        0.1,
    );
    tb.add_bf16_scaled(
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        vec![hc_lowrank, hc_hidden],
        final_hc_down_seed,
        0.1,
    );
    tb.add_bf16_scaled(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        vec![hc_hidden, hc_lowrank],
        final_hc_up_seed,
        0.1,
    );

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let is_dropped = dropped_attn_layers.contains(&l);
        if !is_dropped {
            tb.add_bf16_scaled(
                format!("{lp}.attn_hyper_connection.hc_norm.weight"),
                vec![hc_hidden],
                next_seed(),
                0.1,
            );
            tb.add_bf16_scaled(
                format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                next_seed(),
                0.1,
            );
            tb.add_bf16_scaled(
                format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                next_seed(),
                0.1,
            );
            tb.add_bf16_scaled(
                format!("{lp}.attn_hyper_connection.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
                0.1,
            );
            if l < 3 {
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_dim, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.in_proj_z.weight"),
                    vec![val_dim, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.in_proj_b.weight"),
                    vec![l_nv, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.in_proj_a.weight"),
                    vec![l_nv, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.conv1d.weight"),
                    vec![conv_dim, 1, l_conv_k],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed(), 0.1);
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.dt_bias"),
                    vec![l_nv],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.norm.weight"),
                    vec![l_dv],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.linear_attn.out_proj.weight"),
                    vec![hidden, val_dim],
                    next_seed(),
                    0.1,
                );
            } else {
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.q_proj.weight"),
                    vec![n_q * hd * 2, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![n_kv * hd, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![n_kv * hd, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.o_proj.weight"),
                    vec![hidden, n_q * hd],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed(), 0.1);
                tb.add_bf16_scaled(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed(), 0.1);
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                    vec![(i_nq + i_kv) * i_hd, hidden],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                    vec![i_hd],
                    next_seed(),
                    0.1,
                );
                tb.add_bf16_scaled(
                    format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                    vec![i_hd],
                    next_seed(),
                    0.1,
                );
            }
        }
        tb.add_bf16_scaled(
            format!("{lp}.mlp_hyper_connection.hc_norm.weight"),
            vec![hc_hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            vec![hc_lowrank, hc_hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            vec![hc_hidden, hc_lowrank],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            vec![hc_count, hc_hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed(), 0.1);
        tb.add_bf16_scaled(
            format!("{lp}.mlp.experts.gate_up_proj"),
            vec![n_exp, 2 * i_moe, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp.experts.down_proj"),
            vec![n_exp, hidden, i_moe],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            vec![hidden, i_sh],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, hidden],
            next_seed(),
            0.1,
        );
    }

    if include_mtp {
        // All 31 native Qwen4 `mtp.*` tensors: near-identity `fc_hidden` + small `fc_embedding`
        // so MTP aligns closely with target hidden channel 0 (driving both D=1 and D=2 acceptance!).
        tb.add_bf16_scaled("mtp.pre_fc_norm_embedding.weight", vec![hidden], next_seed(), 0.1);
        tb.add_bf16_scaled("mtp.pre_fc_norm_hidden.weight", vec![hc_hidden], next_seed(), 0.1);
        tb.add_bf16_scaled("mtp.fc_embedding.weight", vec![hidden, hidden], next_seed(), 0.1);

        let mut fc_h_bytes = Vec::with_capacity(hidden * hidden * 2);
        for r in 0..hidden {
            for c in 0..hidden {
                let v = if r == c { 0.9_f32 } else { 0.0_f32 };
                fc_h_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        tb.add_bf16_raw("mtp.fc_hidden.weight", vec![hidden, hidden], fc_h_bytes);

        // Reuse the same small mixer scale for `mtp.hyper_connection_mixer`.
        tb.add_bf16_scaled(
            "mtp.hyper_connection_mixer.hc_norm.weight",
            vec![hc_hidden],
            final_hc_norm_seed,
            0.1,
        );
        tb.add_bf16_scaled(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            vec![hc_lowrank, hc_hidden],
            final_hc_down_seed,
            0.1,
        );
        tb.add_bf16_scaled(
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            vec![hc_hidden, hc_lowrank],
            final_hc_up_seed,
            0.1,
        );

        let mp = "mtp.layers.0";
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            tb.add_bf16_scaled(format!("{mp}.{hc}.hc_norm.weight"), vec![hc_hidden], next_seed(), 0.1);
            tb.add_bf16_scaled(
                format!("{mp}.{hc}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                next_seed(),
                0.1,
            );
            tb.add_bf16_scaled(
                format!("{mp}.{hc}.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                next_seed(),
                0.1,
            );
            tb.add_bf16_scaled(
                format!("{mp}.{hc}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
                0.05,
            );
        }
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.q_proj.weight"),
            vec![n_q * hd * 2, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.k_proj.weight"),
            vec![n_kv * hd, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.v_proj.weight"),
            vec![n_kv * hd, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.o_proj.weight"),
            vec![hidden, n_q * hd],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(format!("{mp}.self_attn.q_norm.weight"), vec![hd], next_seed(), 0.1);
        tb.add_bf16_scaled(format!("{mp}.self_attn.k_norm.weight"), vec![hd], next_seed(), 0.1);
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.indexer.index_qk_proj.weight"),
            vec![(i_nq + i_kv) * i_hd, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.indexer.q_layernorm.weight"),
            vec![i_hd],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.self_attn.indexer.k_layernorm.weight"),
            vec![i_hd],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(format!("{mp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed(), 0.1);
        tb.add_bf16_scaled(
            format!("{mp}.mlp.experts.gate_up_proj"),
            vec![n_exp, 2 * i_moe, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.mlp.experts.down_proj"),
            vec![n_exp, hidden, i_moe],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.mlp.shared_expert.gate_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.mlp.shared_expert.up_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.mlp.shared_expert.down_proj.weight"),
            vec![hidden, i_sh],
            next_seed(),
            0.1,
        );
        tb.add_bf16_scaled(
            format!("{mp}.mlp.shared_expert_gate.weight"),
            vec![1, hidden],
            next_seed(),
            0.1,
        );
    }

    tb.write(&dir.join("model.safetensors"));
}

#[test]
fn synthetic_qwen4_mtp_greedy_parity_d1_d2_and_serve_lifecycle() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use droska_infer::model::{DecodeCacheCheckpoint, PrefixSnapshot};
    use droska_infer::serve::{ClientRequest, ServerEvent, TurnStats, start_server_with_model};

    let dir = common::TestTempDir::new("mtp_e2e");
    build_synthetic_mtp_checkpoint(&dir, true, None, &[]);
    let model = Arc::new(Qwen4Model::load(&dir).expect("load synthetic MTP model"));
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).expect("load tokenizer"));
    assert!(model.has_mtp(), "model with 31 mtp.* tensors must load MTP");

    // Non-speculative target greedy reference for a multi-turn sequence.
    let prompt_t1: Vec<u32> = vec![72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100];
    let prompt_t2: Vec<u32> = vec![33, 32, 110, 101, 120, 116, 32, 116, 117, 114, 110];
    let mut ref_cache = model.new_cache();
    let mut h_tmp = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut ref_cache, &prompt_t1, &mut h_tmp);
    let mut logits = model.logits(&h_tmp);
    let mut ref_t1 = Vec::new();
    for _ in 0..16 {
        let g = model.map_local_to_global(droska_infer::generate::argmax_first(&logits));
        if model.gen_config.eos_token_ids.contains(&g) {
            model.forward_hidden_into(&mut ref_cache, g, &mut h_tmp);
            break;
        }
        ref_t1.push(g);
        model.forward_logits_into(&mut ref_cache, g, &mut logits);
    }
    let ref_t1_fed = ref_cache.fed_tokens().to_vec();

    // Turn 2 reference continuation.
    model.prefill_tokens_into(&mut ref_cache, &prompt_t2, &mut h_tmp);
    model.logits_into(&h_tmp, &mut logits);
    let mut ref_t2 = Vec::new();
    for _ in 0..12 {
        let g = model.map_local_to_global(droska_infer::generate::argmax_first(&logits));
        if model.gen_config.eos_token_ids.contains(&g) {
            model.forward_hidden_into(&mut ref_cache, g, &mut h_tmp);
            break;
        }
        ref_t2.push(g);
        model.forward_logits_into(&mut ref_cache, g, &mut logits);
    }

    // 1. `generate()` with MTP active: 100% exact greedy parity + D=1/D=2 drafting & acceptance.
    let mut gen_cache = model.new_cache();
    let gen_out = generate(
        &model,
        &tok,
        &mut gen_cache,
        &prompt_t1,
        16,
        &SamplingConfig::greedy(),
        |_| {},
    )
    .unwrap();
    assert_eq!(gen_out.generated_ids, ref_t1, "generate() MTP greedy parity");
    assert!(gen_out.draft_steps > 0, "MTP must run draft steps");
    assert!(gen_out.draft_accepted > 0, "MTP must accept crafted drafts");
    assert!(
        gen_out.draft_proposed > gen_out.draft_steps,
        "confidence-gated D=2 chaining must trigger (proposed={} steps={})",
        gen_out.draft_proposed,
        gen_out.draft_steps
    );

    // 1b. PLD + MTP hybrid: PLD takes priority when a 3-gram matches, MTP handles non-matching steps.
    let mut pld_mtp_cache = model.new_cache();
    let pld_sampling = SamplingConfig {
        prompt_lookup_draft: 4,
        ..SamplingConfig::greedy()
    };
    let pld_out = generate(
        &model,
        &tok,
        &mut pld_mtp_cache,
        &prompt_t1,
        16,
        &pld_sampling,
        |_| {},
    )
    .unwrap();
    assert_eq!(pld_out.generated_ids, ref_t1, "generate() PLD+MTP greedy parity");
    assert!(pld_out.draft_steps > 0 && pld_out.draft_accepted > 0);

    // 2. `ChatSession` multi-turn with MTP active: 100% greedy parity across turns 1 & 2.
    let mut sess = ChatSession::new(&model, &tok, Some(1)).unwrap();
    sess.append_tokens(&prompt_t1).unwrap();
    let t1_out = sess.generate_turn(16, &SamplingConfig::greedy(), |_| {}).unwrap();
    assert_eq!(t1_out.generated_ids, ref_t1, "ChatSession turn 1 MTP parity");
    assert_eq!(sess.cache().fed_tokens(), ref_t1_fed.as_slice());
    assert!(t1_out.draft_steps > 0 && t1_out.draft_accepted > 0);
    sess.append_tokens(&prompt_t2).unwrap();
    let t2_out = sess.generate_turn(12, &SamplingConfig::greedy(), |_| {}).unwrap();
    assert_eq!(t2_out.generated_ids, ref_t2, "ChatSession turn 2 MTP parity");
    assert!(t2_out.draft_steps > 0 && t2_out.draft_accepted > 0);

    // 3. `DecodeCache` reset, checkpoint rollback, and `PrefixSnapshot` restore preserve/reset MtpCache cleanly.
    let mut ckpt = DecodeCacheCheckpoint::default();
    let mut snap = PrefixSnapshot::default();
    gen_cache.save_checkpoint(&mut ckpt);
    gen_cache.save_full_snapshot(&mut snap);
    let saved_pos = gen_cache.seq_len();
    let mut l_before = vec![0.0_f32; model.config.lm_head_vocab_size];
    model.forward_logits_into(&mut gen_cache, 65, &mut l_before);
    assert_eq!(gen_cache.seq_len(), saved_pos + 1);
    gen_cache.restore_checkpoint(&ckpt);
    assert_eq!(gen_cache.seq_len(), saved_pos);
    let mut l_after_ckpt = vec![0.0_f32; model.config.lm_head_vocab_size];
    model.forward_logits_into(&mut gen_cache, 65, &mut l_after_ckpt);
    assert_eq!(l_before, l_after_ckpt);

    let mut fresh_cache = model.new_cache();
    fresh_cache.restore_full_snapshot(&snap);
    let mut l_after_snap = vec![0.0_f32; model.config.lm_head_vocab_size];
    model.forward_logits_into(&mut fresh_cache, 65, &mut l_after_snap);
    assert_eq!(l_before, l_after_snap);

    fresh_cache.reset(model.config.eos_token_id);
    assert_eq!(fresh_cache.seq_len(), 0);
    let gen_after_reset = generate(
        &model,
        &tok,
        &mut fresh_cache,
        &prompt_t1,
        16,
        &SamplingConfig::greedy(),
        |_| {},
    )
    .unwrap();
    assert_eq!(gen_after_reset.generated_ids, ref_t1);

    // 4. `serve.rs` end-to-end: greedy S=1 MTP parity + sampled mode + ReloadAdapter clean reset.
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();
    let run_req = |req: &ClientRequest| -> (String, TurnStats, Vec<u32>, Vec<f32>) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let payload = serde_json::to_string(req).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut text = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { text: c } => text.push_str(&c),
                ServerEvent::Done { stats, token_trace, .. }
                | ServerEvent::TurnError { stats, token_trace, .. } => {
                    let (gids, lps) = token_trace
                        .map(|t| (t.generated_ids, t.generated_logprobs))
                        .unwrap_or_default();
                    return (text, stats, gids, lps);
                }
                ServerEvent::AdapterReloaded { .. } => {
                    return (
                        String::new(),
                        TurnStats {
                            pp_tokens: 0,
                            pp_ms: 0.0,
                            tg_tokens: 0,
                            tg_ms: 0.0,
                            queue_ms: 0.0,
                            draft_steps: 0,
                            draft_proposed: 0,
                            draft_accepted: 0,
                        },
                        Vec::new(),
                        Vec::new(),
                    );
                }
                ServerEvent::Error { message } => panic!("serve error: {message}"),
                _ => {}
            }
        }
    };

    // Exact non-speculative reference for `serve` greedy prompt.
    let srv_msgs = [
        ChatMessage::system("sys"),
        ChatMessage::user("alpha beta gamma"),
    ];
    let srv_prompt_ids = tok
        .encode_chat(&srv_msgs, &[], true, ReasoningEffort::Off, true)
        .unwrap();
    let mut srv_ref_cache = model.new_cache();
    let mut srv_ref_h = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut srv_ref_cache, &srv_prompt_ids, &mut srv_ref_h);
    let mut srv_ref_logits = model.logits(&srv_ref_h);
    let mut srv_ref_ids = Vec::new();
    for _ in 0..14 {
        let g = model.map_local_to_global(droska_infer::generate::argmax_first(&srv_ref_logits));
        if model.gen_config.eos_token_ids.contains(&g) {
            break;
        }
        srv_ref_ids.push(g);
        model.forward_logits_into(&mut srv_ref_cache, g, &mut srv_ref_logits);
    }

    let req_greedy = ClientRequest::StartTurn {
        system: "sys".to_owned(),
        history: Vec::new(),
        user: "alpha beta gamma".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 14,
        temperature: Some(0.0),
        return_token_trace: true,
        include_logprobs: true,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let (_txt, st_greedy, gids_greedy, lps_greedy) = run_req(&req_greedy);
    assert_eq!(gids_greedy, srv_ref_ids, "serve S=1 MTP greedy parity");
    assert_eq!(lps_greedy.len(), gids_greedy.len());
    assert!(lps_greedy.iter().all(|v| v.is_finite() && *v <= 0.0));
    assert!(st_greedy.draft_steps > 0 && st_greedy.draft_accepted > 0);

    // Second identical StartTurn exercises serve PrefixSnapshot cache hit + MtpCache restore.
    let (_txt_hit, st_hit, gids_hit, _) = run_req(&req_greedy);
    assert_eq!(gids_hit, srv_ref_ids, "serve PrefixSnapshot-hit MTP greedy parity");
    assert!(st_hit.draft_steps > 0 && st_hit.draft_accepted > 0);

    // Sampled mode through `serve` with MTP active (full logits via include_logprobs=true).
    let req_sampled = ClientRequest::StartTurn {
        system: "sys".to_owned(),
        history: Vec::new(),
        user: "delta epsilon zeta".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 12,
        temperature: Some(0.7),
        return_token_trace: true,
        include_logprobs: true,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let (_txt_s, st_sampled, gids_sampled, lps_sampled) = run_req(&req_sampled);
    assert!(!gids_sampled.is_empty());
    assert_eq!(lps_sampled.len(), gids_sampled.len());
    assert!(lps_sampled.iter().all(|v| v.is_finite() && *v <= 0.0));
    assert!(st_sampled.draft_steps > 0);

    // Fused M5A exact top-K (`include_logprobs: false`) + MTP in both greedy and sampled modes!
    assert!(model.has_lm_head_topk_index());
    let req_greedy_fused = ClientRequest::StartTurn {
        system: "sys".to_owned(),
        history: Vec::new(),
        user: "alpha beta gamma".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 14,
        temperature: Some(0.0),
        return_token_trace: true,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let (_txt_gf, st_gf, gids_gf, _) = run_req(&req_greedy_fused);
    assert_eq!(gids_gf, srv_ref_ids, "serve fused M5A + MTP greedy parity");
    assert!(st_gf.draft_steps > 0 && st_gf.draft_accepted > 0);

    let req_sampled_fused = ClientRequest::StartTurn {
        system: "sys".to_owned(),
        history: Vec::new(),
        user: "delta epsilon zeta".to_owned(),
        tools: Vec::new(),
        effort: "off".to_owned(),
        max_tokens: 12,
        temperature: Some(0.7),
        return_token_trace: true,
        include_logprobs: false,
        active_experts: None,
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let (_txt_sf, st_sf, gids_sf, _) = run_req(&req_sampled_fused);
    assert!(!gids_sf.is_empty());
    assert!(st_sf.draft_steps > 0);

    // ReloadAdapter(None) clears pooled caches/prefix cache cleanly; subsequent turn matches greedy exact.
    let _ = run_req(&ClientRequest::ReloadAdapter { path: None });
    let (_txt2, st_greedy2, gids_greedy2, _) = run_req(&req_greedy);
    assert_eq!(gids_greedy2, srv_ref_ids, "post-ReloadAdapter MTP greedy parity");
    assert!(st_greedy2.draft_steps > 0 && st_greedy2.draft_accepted > 0);

}

#[test]
fn synthetic_qwen4_mtp_ple_base_snapshot_fallback_and_pruned_skip() {
    let base_dir = common::TestTempDir::new("mtp_base");
    let full_w8_like_dir = common::TestTempDir::new("mtp_full_derived");
    let pruned_dir = common::TestTempDir::new("mtp_pruned_derived");

    build_synthetic_mtp_checkpoint(&base_dir, true, None, &[]);
    build_synthetic_mtp_checkpoint(&full_w8_like_dir, false, Some(&base_dir), &[]);
    build_synthetic_mtp_checkpoint(&pruned_dir, false, Some(&base_dir), &[0]);

    let full_model = Qwen4Model::load(&full_w8_like_dir).expect("load unpruned derived model");
    assert!(
        full_model.has_mtp(),
        "unpruned model without local mtp.* must load MTP from ple_base_snapshot"
    );

    let train_model =
        Qwen4Model::load_for_training(&full_w8_like_dir).expect("load_for_training");
    assert!(
        !train_model.has_mtp(),
        "load_for_training must skip MTP to keep zero training overhead"
    );

    let pruned_model = Qwen4Model::load(&pruned_dir).expect("load pruned derived model");
    assert!(
        !pruned_model.has_mtp(),
        "pruned/compressed checkpoint must NOT load MTP from ple_base_snapshot"
    );
}

fn build_synthetic_moe_routing_checkpoint(dir: &Path, vocab: usize) {
    let hidden = 8usize;
    let hc_count = 2usize;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = 4usize;
    let n_q = 2usize;
    let n_kv = 1usize;
    let hd = 4usize;
    let i_nq = 1usize;
    let i_kv = 1usize;
    let i_hd = 4usize;
    let n_exp = 8usize;
    let k_exp = 4usize;
    let i_moe = 4usize;
    let i_sh = 4usize;

    let eos_ids = if vocab >= 264 {
        vec![258usize, 256usize]
    } else {
        vec![vocab - 2, vocab - 1]
    };
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "layer_types": ["full_attention", "mlp_only"],
            "rms_norm_eps": 1e-6,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 1,
            "eos_token_id": eos_ids[0],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": i_nq,
            "indexer_kv_heads": i_kv,
            "indexer_head_dim": i_hd,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "norm_topk_prob": true,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": eos_ids }).to_string(),
    )
    .unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 420u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("lm_head.weight", vec![vocab, hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", vec![hc_lowrank, hc_hidden], next_seed());
    tb.add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", vec![hc_hidden, hc_lowrank], next_seed());

    for l in 0..2usize {
        let lp = format!("model.language_model.layers.{l}");
        if l == 0 {
            let hc = "attn_hyper_connection";
            tb.add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
            tb.add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
            tb.add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
        }
        let hc = "mlp_hyper_connection";
        tb.add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.{hc}.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank], next_seed());
        tb.add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh], next_seed());
        tb.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden], next_seed());
    }
    tb.write(&dir.join("model.safetensors"));
}

#[test]
fn moe_active_experts_single_batch_and_heterogeneous_multi_slot() {
    use droska_infer::model::{MoeRoutingConfig, SlotForwardItem};

    let dir = common::TestTempDir::new("moe_active_experts_multi");
    build_synthetic_moe_routing_checkpoint(&dir, 32);
    let model = Qwen4Model::load(&dir).unwrap();
    let vocab = model.config.lm_head_vocab_size;

    let tokens = [2u32, 5, 9, 13, 17];
    let def = MoeRoutingConfig::default();
    let r_full = MoeRoutingConfig {
        active_experts: Some(4),
        ..def
    };
    let r_two = MoeRoutingConfig {
        active_experts: Some(2),
        ..def
    };
    let r_dyn = MoeRoutingConfig {
        active_experts: None,
        expert_mass_threshold: Some(0.6),
        min_active_experts: Some(1),
    };

    // Validation rejects out-of-range settings.
    assert!(
        model
            .new_cache_with_routing(MoeRoutingConfig {
                active_experts: Some(5),
                ..def
            })
            .is_err()
    );

    // active_experts == Some(k) produces bit-exact logits to None.
    let mut c_def = model.new_cache_with_routing(def).unwrap();
    let mut c_full = model.new_cache_with_routing(r_full).unwrap();
    let mut l_def = vec![0.0_f32; tokens.len() * vocab];
    let mut l_full = vec![0.0_f32; tokens.len() * vocab];
    model.forward_logits_batch_into(&mut c_def, &tokens, &mut l_def);
    model.forward_logits_batch_into(&mut c_full, &tokens, &mut l_full);
    assert_eq!(l_def, l_full, "active_experts=Some(k) must match None bit-exact");

    // active_experts == Some(2): single-token decode, batched forward, and multi-slot agree and differ from r=4.
    let mut c_two_single = model.new_cache_with_routing(r_two).unwrap();
    let mut l_two_single = vec![0.0_f32; tokens.len() * vocab];
    for (i, &tok) in tokens.iter().enumerate() {
        model.forward_logits_into(&mut c_two_single, tok, &mut l_two_single[i * vocab..(i + 1) * vocab]);
    }
    let mut c_two_batch = model.new_cache_with_routing(r_two).unwrap();
    let mut l_two_batch = vec![0.0_f32; tokens.len() * vocab];
    model.forward_logits_batch_into(&mut c_two_batch, &tokens, &mut l_two_batch);
    let max_sb = l_two_single
        .iter()
        .zip(&l_two_batch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_sb < 1e-4, "single vs batch mismatch for r=2: {max_sb}");
    let diff_vs_full = l_def
        .iter()
        .zip(&l_two_batch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_vs_full > 1e-3, "r=2 must differ from r=4 (diff={diff_vs_full})");

    // Dynamic threshold independent reference.
    let mut c_dyn_ref = model.new_cache_with_routing(r_dyn).unwrap();
    let mut l_dyn_ref = vec![0.0_f32; tokens.len() * vocab];
    model.forward_logits_batch_into(&mut c_dyn_ref, &tokens, &mut l_dyn_ref);

    // Heterogeneous 3-slot batch with mixed logits_start (n_out < t_total) exercises
    // `b.moe_tok_routing` compaction before the tail `mlp_only` layer 1!
    let mut s0 = model.new_cache_with_routing(def).unwrap();
    let mut s1 = model.new_cache_with_routing(r_two).unwrap();
    let mut s2 = model.new_cache_with_routing(r_dyn).unwrap();
    let mut scratch = model.new_multi_slot_scratch(32);
    // Slot 0 outputs last 2 rows (logits_start=3), Slot 1 outputs 0 rows (logits_start=5),
    // Slot 2 outputs last 3 rows (logits_start=2) -> n_out = 5 < t_total = 15.
    let mut multi_out = vec![0.0_f32; 5 * vocab];
    let mut items = [
        SlotForwardItem {
            cache: &mut s0,
            tokens: &tokens,
            logits_start: 3,
        },
        SlotForwardItem {
            cache: &mut s1,
            tokens: &tokens,
            logits_start: 5,
        },
        SlotForwardItem {
            cache: &mut s2,
            tokens: &tokens,
            logits_start: 2,
        },
    ];
    model.forward_multi_slot_into(&mut items, &mut scratch, &mut multi_out);

    let max_s0 = multi_out[..2 * vocab]
        .iter()
        .zip(&l_def[3 * vocab..5 * vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_s2 = multi_out[2 * vocab..5 * vocab]
        .iter()
        .zip(&l_dyn_ref[2 * vocab..5 * vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_s0 < 1e-4, "heterogeneous slot 0 (default) mismatch: {max_s0}");
    assert!(max_s2 < 1e-4, "heterogeneous slot 2 (dynamic) mismatch: {max_s2}");

    // Follow-up single-token step on slot 1 confirms its deferred state used r=2 too.
    let mut s1_next = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut s1, 4, &mut s1_next);
    let mut ref_s1_next = vec![0.0_f32; vocab];
    model.forward_logits_into(&mut c_two_batch, 4, &mut ref_s1_next);
    let max_s1 = s1_next
        .iter()
        .zip(&ref_s1_next)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_s1 < 1e-4, "heterogeneous slot 1 (r=2) state mismatch: {max_s1}");
}

#[test]
fn serve_moe_active_experts_server_default_request_override_and_prefix_cache_isolation() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::time::Duration;

    use droska_infer::serve::{
        ClientRequest, MoeRoutingConfig, ServerEvent, start_server_with_model_and_routing,
    };

    let dir = common::TestTempDir::new("serve_moe_active_experts");
    build_synthetic_moe_routing_checkpoint(&dir, 264);
    write_byte_tokenizer_files(&dir);
    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

    // Invalid server default rejected before binding.
    assert!(
        start_server_with_model_and_routing(
            Arc::clone(&model),
            Arc::clone(&tok),
            "127.0.0.1:0",
            2,
            MoeRoutingConfig {
                active_experts: Some(5),
                ..MoeRoutingConfig::default()
            },
        )
        .is_err()
    );

    let srv_default = MoeRoutingConfig {
        active_experts: Some(2),
        expert_mass_threshold: None,
        min_active_experts: None,
    };
    let (addr, _accept, _sched) = start_server_with_model_and_routing(
        Arc::clone(&model),
        Arc::clone(&tok),
        "127.0.0.1:0",
        2,
        srv_default,
    )
    .unwrap();

    let send_one = |stream: &mut TcpStream, reader: &mut BufReader<TcpStream>, req: &ClientRequest| -> ServerEvent {
        let payload = serde_json::to_string(req).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { .. } | ServerEvent::Progress { .. } => continue,
                other => return other,
            }
        }
    };

    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let seq = vec![10u32, 20, 30, 40];
    let score_ref = |routing: MoeRoutingConfig| -> f32 {
        let mut c = model.new_cache_with_routing(routing).unwrap();
        let mut logits = vec![0.0_f32; seq.len() * model.config.lm_head_vocab_size];
        model.forward_logits_batch_into(&mut c, &seq, &mut logits);
        let row = &logits[2 * model.config.lm_head_vocab_size..3 * model.config.lm_head_vocab_size];
        let max_v = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        let sum_e: f64 = row.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
        ((row[seq[3] as usize] as f64 - max_v) - sum_e.ln()) as f32
    };

    // ScoreSequence inherits server default (r=2).
    match send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: vec![2],
            top_k: 0,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => {
            assert!((scores[0].target_logprob - score_ref(srv_default)).abs() < 1e-4);
        }
        other => panic!("expected SequenceScores (default r=2), got {other:?}"),
    }

    // ScoreSequence overrides server default back to full k=4.
    let r_four = MoeRoutingConfig {
        active_experts: Some(4),
        ..MoeRoutingConfig::default()
    };
    match send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: vec![2],
            top_k: 0,
            active_experts: Some(4),
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => {
            assert!((scores[0].target_logprob - score_ref(r_four)).abs() < 1e-4);
            assert!((score_ref(r_four) - score_ref(srv_default)).abs() > 1e-4);
        }
        other => panic!("expected SequenceScores (override r=4), got {other:?}"),
    }

    // Invalid per-request overrides return ServerEvent::Error without dropping the connection.
    for (ae, tau, min_r) in [
        (Some(0), None, None),
        (Some(5), None, None),
        (None, Some(0.0), None),
        (None, None, Some(2)),
    ] {
        let ev = send_one(
            &mut stream,
            &mut reader,
            &ClientRequest::StartTurn {
                system: "sys".to_owned(),
                history: Vec::new(),
                user: "bad".to_owned(),
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 2,
                temperature: Some(0.0),
                return_token_trace: false,
                include_logprobs: false,
                active_experts: ae,
                expert_mass_threshold: tau,
                min_active_experts: min_r,
            },
        );
        assert!(
            matches!(ev, ServerEvent::Error { .. }),
            "expected Error for ({ae:?}, {tau:?}, {min_r:?}), got {ev:?}"
        );
    }

    // PrefixCache isolation: long shared system (> 256 tok) cached under r=2 must NOT be reused for r=4.
    let long_sys = "shared prefix system prompt segment ".repeat(12);
    let enc = tok
        .encode_chat_with_boundaries(
            &[ChatMessage::system(long_sys.clone()), ChatMessage::user("alpha")],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    assert!(enc.message_ends[0] > 256);

    // 1. Inherited server default (r=2) populates prefix cache under r=2.
    let ev_r2 = send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: long_sys.clone(),
            history: Vec::new(),
            user: "alpha".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 4,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: false,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    let gen_r2 = match ev_r2 {
        ServerEvent::Done { token_trace, .. } | ServerEvent::TurnError { token_trace, .. } => {
            token_trace.unwrap().generated_ids
        }
        other => panic!("unexpected r=2 response: {other:?}"),
    };
    let mut ref_r2_cache = model.new_cache_with_routing(srv_default).unwrap();
    let mut ref_r2_logits = vec![0.0_f32; enc.token_ids.len() * model.config.lm_head_vocab_size];
    model.forward_logits_batch_into(&mut ref_r2_cache, &enc.token_ids, &mut ref_r2_logits);
    let last_r2 = &ref_r2_logits[(enc.token_ids.len() - 1) * model.config.lm_head_vocab_size..];
    let argmax_r2 = last_r2
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(gen_r2[0], argmax_r2, "inherited r=2 first token mismatch");

    // 2. Override to r=4 with identical prompt must NOT hit r=2 cache (pp_tokens == full prompt len).
    let ev_r4 = send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: long_sys.clone(),
            history: Vec::new(),
            user: "alpha".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 4,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: false,
            active_experts: Some(4),
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    let (stats_r4, gen_r4) = match ev_r4 {
        ServerEvent::Done {
            stats, token_trace, ..
        }
        | ServerEvent::TurnError {
            stats, token_trace, ..
        } => (stats, token_trace.unwrap().generated_ids),
        other => panic!("unexpected r=4 response: {other:?}"),
    };
    assert_eq!(
        stats_r4.pp_tokens,
        enc.token_ids.len(),
        "r=4 request must miss r=2 PrefixCache entry"
    );
    let mut ref_r4_cache = model.new_cache_with_routing(r_four).unwrap();
    let mut ref_r4_logits = vec![0.0_f32; enc.token_ids.len() * model.config.lm_head_vocab_size];
    model.forward_logits_batch_into(&mut ref_r4_cache, &enc.token_ids, &mut ref_r4_logits);
    let last_r4 = &ref_r4_logits[(enc.token_ids.len() - 1) * model.config.lm_head_vocab_size..];
    let argmax_r4 = last_r4
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(gen_r4[0], argmax_r4, "override r=4 first token mismatch");

    // 3. Dynamic threshold override also succeeds and matches cold reference.
    let r_dyn = MoeRoutingConfig {
        active_experts: None,
        expert_mass_threshold: Some(0.6),
        min_active_experts: Some(1),
    };
    let ev_dyn = send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: long_sys,
            history: Vec::new(),
            user: "alpha".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 4,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: false,
            active_experts: r_dyn.active_experts,
            expert_mass_threshold: r_dyn.expert_mass_threshold,
            min_active_experts: r_dyn.min_active_experts,
        },
    );
    let (stats_dyn, gen_dyn) = match ev_dyn {
        ServerEvent::Done {
            stats, token_trace, ..
        }
        | ServerEvent::TurnError {
            stats, token_trace, ..
        } => (stats, token_trace.unwrap().generated_ids),
        other => panic!("unexpected dynamic threshold response: {other:?}"),
    };
    assert_eq!(stats_dyn.pp_tokens, enc.token_ids.len());
    let mut ref_dyn_cache = model.new_cache_with_routing(r_dyn).unwrap();
    let mut ref_dyn_logits = vec![0.0_f32; enc.token_ids.len() * model.config.lm_head_vocab_size];
    model.forward_logits_batch_into(&mut ref_dyn_cache, &enc.token_ids, &mut ref_dyn_logits);
    let last_dyn = &ref_dyn_logits[(enc.token_ids.len() - 1) * model.config.lm_head_vocab_size..];
    let argmax_dyn = last_dyn
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(gen_dyn[0], argmax_dyn, "dynamic threshold first token mismatch");

    let _ = stream.write_all(b"{\"type\":\"close\"}\n");
    let _ = stream.flush();
}

fn add_fwht_w8_rc_pair(
    tb_q: &mut TensorBuilder,
    tb_ref: &mut TensorBuilder,
    name: &str,
    outer_shape: &[usize],
    cols: usize,
    seed: u64,
) {
    let total_rows: usize = outer_shape.iter().product();
    let num_experts = if outer_shape.len() == 2 {
        outer_shape[0]
    } else {
        1
    };
    let rows = outer_shape[outer_shape.len() - 1];
    let mut s = seed ^ 0xC0DE_5EED_8877_6655;
    let mut q_i8 = Vec::with_capacity(total_rows * cols);
    let mut rs_bytes = Vec::with_capacity(total_rows * 2);
    let mut cs_bytes = Vec::with_capacity(num_experts * cols * 2);
    let mut rs_f32 = Vec::with_capacity(total_rows);
    let mut cs_f32 = Vec::with_capacity(num_experts * cols);
    let mut ref_bytes = Vec::with_capacity(total_rows * cols * 2);
    let mut w_rot = vec![0.0_f32; cols];
    let mut w_orig = vec![0.0_f32; cols];

    for _ in 0..num_experts * cols {
        let bits = f32_to_bf16(0.85 + next_rand(&mut s) * 0.3);
        cs_bytes.extend_from_slice(&bits.to_le_bytes());
        cs_f32.push(bf16_to_f32(bits));
    }
    for e in 0..num_experts {
        let cs = &cs_f32[e * cols..(e + 1) * cols];
        for r in 0..rows {
            let bits = f32_to_bf16(0.0005 + next_rand(&mut s) * 0.002);
            rs_bytes.extend_from_slice(&bits.to_le_bytes());
            let rs = bf16_to_f32(bits);
            rs_f32.push(rs);
            for j in 0..cols {
                let q = (((next_rand(&mut s) - 0.5) * 240.0).round() as i32).clamp(-127, 127) as i8;
                q_i8.push(q);
                w_rot[j] = (q as f32) * (rs * cs[j]);
            }
            let _ = r;
            fwht_f32(&w_rot, &mut w_orig);
            for &v in &w_orig {
                ref_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
    }

    let mut q_shape = outer_shape.to_vec();
    q_shape.push(cols);
    let mut cs_shape = if outer_shape.len() == 2 {
        vec![num_experts, cols]
    } else {
        vec![cols]
    };
    tb_q.add_i8(format!("{name}.fwht_w8_rc"), q_shape.clone(), &q_i8);
    tb_q.add_bf16_raw(
        format!("{name}.fwht_w8_rc.row_scale"),
        outer_shape.to_vec(),
        rs_bytes,
    );
    tb_q.add_bf16_raw(
        format!("{name}.fwht_w8_rc.col_scale"),
        std::mem::take(&mut cs_shape),
        cs_bytes,
    );
    tb_ref.add_bf16_raw(name.to_string(), q_shape, ref_bytes);
}

#[test]
fn synthetic_qwen4_fwht_w8_rc_end_to_end_and_mixed_bundle() {
    let dir_full = common::TestTempDir::new("fwht_w8_rc_full");
    let dir_mixed = common::TestTempDir::new("fwht_w8_rc_mixed");
    let dir_ref_full = common::TestTempDir::new("fwht_w8_rc_ref_full");
    let dir_ref_mixed = common::TestTempDir::new("fwht_w8_rc_ref_mixed");

    let hidden = 64usize;
    let vocab = 264usize;
    let hc_count = 2usize;
    let hc_lowrank = 64usize;
    let n_exp = 4usize;
    let k_exp = 2usize;
    let i_moe = 64usize;
    let i_sh = 64usize;
    let cfg = serde_json::json!({
        "text_config": {
            "vocab_size": vocab,
            "lm_head_vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 1,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 2,
            "output_gate_type": "sigmoid",
            "num_experts": n_exp,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_compress_ratio": 2,
            "indexer_budget": 16,
            "ple_layer_ids": [],
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 2,
            "split_ngram_parts": 1,
            "eos_token_id": 258
        }
    });
    let gen_cfg = serde_json::json!({ "eos_token_id": [258] }).to_string();
    for d in [&dir_full, &dir_mixed, &dir_ref_full, &dir_ref_mixed] {
        fs::write(d.join("config.json"), cfg.to_string()).unwrap();
        fs::write(d.join("generation_config.json"), &gen_cfg).unwrap();
    }

    let build_pair = |dir_q: &Path, dir_r: &Path, w4_experts: bool| {
        let mut seed = 101u64;
        let next_seed = |s: &mut u64| {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s
        };
        let mut tb_q = TensorBuilder::new();
        let mut tb_r = TensorBuilder::new();
        let add_bf16_both = |tb_q: &mut TensorBuilder,
                             tb_r: &mut TensorBuilder,
                             seed: &mut u64,
                             name: &str,
                             shape: Vec<usize>| {
            let s = next_seed(seed);
            tb_q.add_bf16(name.to_owned(), shape.clone(), s);
            tb_r.add_bf16(name.to_owned(), shape, s);
        };
        let add_rc_both = |tb_q: &mut TensorBuilder,
                           tb_r: &mut TensorBuilder,
                           seed: &mut u64,
                           name: &str,
                           outer: &[usize],
                           cols: usize| {
            add_fwht_w8_rc_pair(tb_q, tb_r, name, outer, cols, next_seed(seed));
        };

        add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, "model.language_model.embed_tokens.weight", vec![vocab, hidden]);
        add_rc_both(&mut tb_q, &mut tb_r, &mut seed, "lm_head.weight", &[vocab], hidden);

        let hc_hidden = hc_count * hidden;
        add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, "model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden]);
        add_rc_both(&mut tb_q, &mut tb_r, &mut seed, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &[hc_lowrank], hc_hidden);
        add_rc_both(&mut tb_q, &mut tb_r, &mut seed, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &[hc_hidden], hc_lowrank);

        for l in 0..2 {
            let lp = format!("model.language_model.layers.{l}");
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.attn_hyper_connection.hc_norm.weight"), vec![hc_hidden]);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"), &[hc_lowrank], hc_hidden);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"), &[hc_hidden], hc_lowrank);
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.attn_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden]);
            if l == 0 {
                let p = format!("{lp}.linear_attn");
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.in_proj_qkv.weight"), &[64 * 3], hidden);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.in_proj_z.weight"), &[64], hidden);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.in_proj_b.weight"), vec![1, hidden]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.in_proj_a.weight"), vec![1, hidden]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.conv1d.weight"), vec![64 * 3, 1, 2]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.A_log"), vec![1]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.dt_bias"), vec![1]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.norm.weight"), vec![64]);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.out_proj.weight"), &[hidden], 64);
            } else {
                let p = format!("{lp}.self_attn");
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.q_proj.weight"), &[2 * 32 * 2], hidden);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.k_proj.weight"), &[32], hidden);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.v_proj.weight"), &[32], hidden);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.o_proj.weight"), &[hidden], 2 * 32);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.q_norm.weight"), vec![32]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.k_norm.weight"), vec![32]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.indexer.index_qk_proj.weight"), vec![(2 + 1) * 32, hidden]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.indexer.q_layernorm.weight"), vec![32]);
                add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{p}.indexer.k_layernorm.weight"), vec![32]);
            }
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.mlp_hyper_connection.hc_norm.weight"), vec![hc_hidden]);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), &[hc_lowrank], hc_hidden);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), &[hc_hidden], hc_lowrank);
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"), vec![hc_count, hc_hidden]);
            let mp = format!("{lp}.mlp");
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.gate.weight"), vec![n_exp, hidden]);
            if w4_experts {
                let s0 = next_seed(&mut seed);
                let s1 = next_seed(&mut seed);
                add_w4_pair(&mut tb_q, &mut tb_r, &format!("{mp}.experts.gate_up_proj"), &[n_exp, 2 * i_moe], hidden, s0);
                add_w4_pair(&mut tb_q, &mut tb_r, &format!("{mp}.experts.down_proj"), &[n_exp, hidden], i_moe, s1);
            } else {
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.experts.gate_up_proj"), &[n_exp, 2 * i_moe], hidden);
                add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.experts.down_proj"), &[n_exp, hidden], i_moe);
            }
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.shared_expert.gate_proj.weight"), &[i_sh], hidden);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.shared_expert.up_proj.weight"), &[i_sh], hidden);
            add_rc_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.shared_expert.down_proj.weight"), &[hidden], i_sh);
            add_bf16_both(&mut tb_q, &mut tb_r, &mut seed, &format!("{mp}.shared_expert_gate.weight"), vec![1, hidden]);
        }

        tb_q.write(&dir_q.join("model.safetensors"));
        tb_r.write(&dir_r.join("model.safetensors"));
    };

    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let (mut d, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        d / (na.sqrt() * nb.sqrt())
    };

    for (dir_q, dir_r, w4_experts, label) in [
        (&*dir_full, &*dir_ref_full, false, "full_rc"),
        (&*dir_mixed, &*dir_ref_mixed, true, "mixed_rc_w4"),
    ] {
        build_pair(dir_q, dir_r, w4_experts);
        assert!(!dir_q.join("model.w8_rc").exists());
        let m_cold = Qwen4Model::load(dir_q).unwrap();
        assert!(dir_q.join("model.w8_rc").exists(), "{label}: expected sidecar model.w8_rc");
        let m_warm = Qwen4Model::load(dir_q).unwrap();
        let m_train = Qwen4Model::load_for_training(dir_q).unwrap();
        let m_ref = Qwen4Model::load(dir_r).unwrap();

        let toks = [3u32, 7, 15, 42];
        let mut c_cold = m_cold.new_cache();
        let mut c_warm = m_warm.new_cache();
        let mut c_train = m_train.new_cache();
        let mut c_ref = m_ref.new_cache();

        let mut l_cold = vec![0.0_f32; toks.len() * vocab];
        let mut l_warm = vec![0.0_f32; toks.len() * vocab];
        let mut l_train = vec![0.0_f32; toks.len() * vocab];
        let mut l_ref = vec![0.0_f32; toks.len() * vocab];
        m_cold.forward_logits_batch_into(&mut c_cold, &toks, &mut l_cold);
        m_warm.forward_logits_batch_into(&mut c_warm, &toks, &mut l_warm);
        m_train.forward_logits_batch_into(&mut c_train, &toks, &mut l_train);
        m_ref.forward_logits_batch_into(&mut c_ref, &toks, &mut l_ref);

        assert_eq!(l_cold, l_warm, "{label}: cold vs warm sidecar mismatch");
        assert_eq!(l_cold, l_train, "{label}: vnni vs RawI8 training load mismatch");
        let x_chk: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut lq_chk = vec![0.0_f32; vocab];
        let mut lr_chk = vec![0.0_f32; vocab];
        m_warm.logits_into(&x_chk, &mut lq_chk);
        m_ref.logits_into(&x_chk, &mut lr_chk);
        let lm_cos = cos_sim(&lq_chk, &lr_chk);
        let cos = cos_sim(&l_cold, &l_ref);
        let mut tok_cos = Vec::new();
        for t in 0..toks.len() {
            tok_cos.push(cos_sim(&l_cold[t * vocab..(t + 1) * vocab], &l_ref[t * vocab..(t + 1) * vocab]));
        }
        eprintln!("[{label}] lm_head_cos={lm_cos:.6} full_cos={cos:.6} per_tok={tok_cos:?}");
        assert!(cos > 0.995, "{label}: cosine vs BF16 ref too low: {cos}");

        // Single-token vs batched parity (< 1e-4)
        let mut c_single = m_warm.new_cache();
        let mut l_single = vec![0.0_f32; toks.len() * vocab];
        for (i, &t) in toks.iter().enumerate() {
            m_warm.forward_logits_into(&mut c_single, t, &mut l_single[i * vocab..(i + 1) * vocab]);
        }
        let sb_diff = l_single
            .iter()
            .zip(l_warm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(sb_diff < 1e-4, "{label}: single vs batch diff {sb_diff}");

        // Multi-slot parity
        let mut c_ms0 = m_warm.new_cache();
        let mut c_ms1 = m_warm.new_cache();
        let mut ms_scratch = m_warm.new_multi_slot_scratch(16);
        let mut ms_logits = vec![0.0_f32; 2 * vocab];
        m_warm.forward_multi_slot_into(
            &mut [
                droska_infer::model::SlotForwardItem {
                    cache: &mut c_ms0,
                    tokens: &toks[..2],
                    logits_start: 1,
                },
                droska_infer::model::SlotForwardItem {
                    cache: &mut c_ms1,
                    tokens: &toks[..2],
                    logits_start: 1,
                },
            ],
            &mut ms_scratch,
            &mut ms_logits,
        );
        let ms_diff = ms_logits[..vocab]
            .iter()
            .zip(l_warm[vocab..2 * vocab].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(ms_diff < 1e-4, "{label}: multi-slot vs batch diff {ms_diff}");

        // lm_head_transpose_into adjoint identity: <W x, v> == <x, W^T v>
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
        let v: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut wx = vec![0.0_f32; vocab];
        let mut wtv = vec![0.0_f32; hidden];
        m_warm.logits_into(&x, &mut wx);
        m_warm.lm_head_transpose_into(&v, &mut wtv);
        let lhs: f32 = wx.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rhs: f32 = x.iter().zip(wtv.iter()).map(|(a, b)| a * b).sum();
        let rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-6);
        assert!(rel < 0.05, "{label}: lm_head transpose adjoint rel err {rel} (lhs={lhs} rhs={rhs})");
    }
}

#[cfg(feature = "vulkan")]
mod vulkan_tests {
    use super::*;
    use droska_infer::model::{
        DecodeCacheCheckpoint, MoeRoutingConfig, PrefixSnapshot, SlotForwardItem, SpecVerifyStash,
    };
    use droska_infer::quant::{W8_BLOCK_BYTES, W8_GROUP, w8_row_bytes};

    fn vk_cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        d / (na.sqrt() * nb.sqrt())
    }

    fn vk_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn vk_argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0
    }

    fn add_w8_g64_tensor(
        tb: &mut TensorBuilder,
        name: &str,
        outer_shape: &[usize],
        cols: usize,
        seed: u64,
    ) {
        let total_rows: usize = outer_shape.iter().product();
        let rb = w8_row_bytes(cols);
        let mut packed = vec![0u8; total_rows * rb];
        let mut s = seed ^ 0xA1B2_C3D4_E5F6_0718;
        for r in 0..total_rows {
            for g in 0..(cols / W8_GROUP) {
                let off = r * rb + g * W8_BLOCK_BYTES;
                let s_bits = f32_to_bf16((next_rand(&mut s) * 0.004 + 0.0005).max(1e-4));
                packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                for j in 0..W8_GROUP {
                    let q = ((next_rand(&mut s) - 0.5) * 240.0).round().clamp(-127.0, 127.0) as i8;
                    packed[off + 2 + j] = q as u8;
                }
            }
        }
        let mut q_shape = outer_shape.to_vec();
        q_shape.push(rb);
        tb.add_u8(format!("{name}.w8_g64"), q_shape, packed);
    }

    #[derive(Clone, Copy)]
    enum VkQuantMode {
        FullRc,
        MixedRcW4,
        FullW8G64,
        WithRegD4,
    }

    fn build_vk_pareto_checkpoint(dir: &Path, ple_dir: &Path, mode: VkQuantMode) {
        let vocab = 64usize;
        let lm_vocab = 32usize;
        let kept_ids: Vec<i64> = (0..lm_vocab).map(|i| (i * 2) as i64).collect();
        let base = if matches!(mode, VkQuantMode::WithRegD4) { 256usize } else { 64usize };
        let hidden = base;
        let hc_count = 2usize;
        let hc_hidden = hc_count * hidden;
        let hc_lowrank = base;
        let n_layers = 4usize;
        let layer_num_experts = [3usize, 5, 4, 6];
        let k_exp = 3usize;
        let i_moe = base;
        let i_sh = base;
        let ple_dim = 16usize;
        let n_q = 2usize;
        let n_kv = 1usize;
        let hd = base / 2;
        let i_nq = 2usize;
        let i_kv = 1usize;
        let i_hd = hd;
        let i_comp = 2usize;
        let i_budget = 8usize;
        let l_conv_k = 2usize;
        let l_nk = 1usize;
        let l_nv = 1usize;
        let l_dk = base;
        let l_dv = base;
        let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
        let val_dim = l_nv * l_dv;

        let cb_scale = 0.0193_f32;
        let mut cb_seed = 0x4242_1337_u64;
        let c_i8: Vec<i8> = (0..128 * 4)
            .map(|_| ((next_rand(&mut cb_seed) - 0.5) * 254.0).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let cb = FwhtRegD4Codebook::from_i8(&c_i8, cb_scale).unwrap();

        let text_cfg = serde_json::json!({
            "vocab_size": vocab,
            "lm_head_vocab_size": lm_vocab,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "layer_types": ["linear_attention", "linear_attention", "full_attention", "full_attention"],
            "dropped_attn_layers": [3],
            "rms_norm_eps": 1e-6,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_base_snapshot": ple_dir.to_str().unwrap(),
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 2,
            "eos_token_id": 62,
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
            "indexer_budget": i_budget,
            "indexer_compress_ratio": i_comp,
            "num_experts": 4,
            "layer_num_experts": layer_num_experts,
            "num_experts_per_tok": k_exp,
            "moe_intermediate_size": i_moe,
            "shared_expert_intermediate_size": i_sh,
            "quantization": { "codebook_scale": cb_scale }
        });
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": text_cfg
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [62] }).to_string(),
        )
        .unwrap();

        if !ple_dir.join("model.safetensors").exists() {
            let mut tb_ple = TensorBuilder::new();
            let head_dim = ple_dim / ((3 - 1) * 2);
            tb_ple.add_bf16(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                vec![24, head_dim],
                9001,
            );
            tb_ple.add_bf16(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                vec![24, head_dim],
                9002,
            );
            tb_ple.write(&ple_dir.join("model.safetensors"));
        }

        let mut tb = TensorBuilder::new();
        let mut dummy = TensorBuilder::new();
        let mut seed = 777u64;
        let mut next_seed = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };
        let add_lin = |tb: &mut TensorBuilder,
                       dummy: &mut TensorBuilder,
                       name: &str,
                       outer: &[usize],
                       cols: usize,
                       s: u64| match mode {
            VkQuantMode::FullRc | VkQuantMode::MixedRcW4 => {
                add_fwht_w8_rc_pair(tb, dummy, name, outer, cols, s);
            }
            VkQuantMode::FullW8G64 => {
                add_w8_g64_tensor(tb, name, outer, cols, s);
            }
            VkQuantMode::WithRegD4 => {
                add_reg_d4_pair(tb, dummy, name, outer, cols, s, &cb);
            }
        };
        let add_exp = |tb: &mut TensorBuilder,
                       dummy: &mut TensorBuilder,
                       name: &str,
                       outer: &[usize],
                       cols: usize,
                       s: u64| match mode {
            VkQuantMode::FullRc => {
                add_fwht_w8_rc_pair(tb, dummy, name, outer, cols, s);
            }
            VkQuantMode::MixedRcW4 => {
                add_w4_pair(tb, dummy, name, outer, cols, s);
            }
            VkQuantMode::FullW8G64 => {
                add_w8_g64_tensor(tb, name, outer, cols, s);
            }
            VkQuantMode::WithRegD4 => {
                add_reg_d4_pair(tb, dummy, name, outer, cols, s, &cb);
            }
        };

        tb.add_bf16("model.language_model.embed_tokens.weight", vec![vocab, hidden], next_seed());
        add_lin(&mut tb, &mut dummy, "lm_head.weight", &[lm_vocab], hidden, next_seed());
        tb.add_i64("lm_head.kept_ids", &kept_ids);

        tb.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_hidden], next_seed());
        add_lin(&mut tb, &mut dummy, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &[hc_lowrank], hc_hidden, next_seed());
        add_lin(&mut tb, &mut dummy, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &[hc_hidden], hc_lowrank, next_seed());

        for (l, &n_exp) in layer_num_experts.iter().enumerate() {
            let lp = format!("model.language_model.layers.{l}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                if hc == "attn_hyper_connection" && l == 3 {
                    continue;
                }
                tb.add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden], next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{lp}.{hc}.input_mix_weight_down.weight"), &[hc_lowrank], hc_hidden, next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{lp}.{hc}.input_mix_weight_up.weight"), &[hc_hidden], hc_lowrank, next_seed());
                tb.add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden], next_seed());
            }

            if l == 1 {
                tb.add_bf16(format!("{lp}.ple.key_proj.weight"), vec![hc_hidden, ple_dim], next_seed());
                tb.add_bf16(format!("{lp}.ple.value_proj.weight"), vec![hidden, ple_dim], next_seed());
                tb.add_bf16(format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], next_seed());
                tb.add_bf16(format!("{lp}.ple.norm_query.weight"), vec![hc_hidden], next_seed());
                tb.add_bf16(format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], next_seed());
                tb.add_bf16(format!("{lp}.ple.conv1d.weight"), vec![hc_hidden, 1, 4], next_seed());
                tb.add_i64(format!("{lp}.ple.ple_embedding.layer_multipliers"), &[101, 203, 307]);
                tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"), &[7, 11, 13, 17]);
                tb.add_i64(format!("{lp}.ple.ple_embedding.ngram_heads_offsets"), &[0, 7, 18, 31]);
            }

            if l < 2 {
                let p = format!("{lp}.linear_attn");
                add_lin(&mut tb, &mut dummy, &format!("{p}.in_proj_qkv.weight"), &[conv_dim], hidden, next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{p}.in_proj_z.weight"), &[val_dim], hidden, next_seed());
                tb.add_bf16(format!("{p}.in_proj_b.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{p}.in_proj_a.weight"), vec![l_nv, hidden], next_seed());
                tb.add_bf16(format!("{p}.conv1d.weight"), vec![conv_dim, 1, l_conv_k], next_seed());
                tb.add_bf16(format!("{p}.A_log"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{p}.dt_bias"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{p}.norm.weight"), vec![l_dv], next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{p}.out_proj.weight"), &[hidden], val_dim, next_seed());
            } else if l == 2 {
                let p = format!("{lp}.self_attn");
                add_lin(&mut tb, &mut dummy, &format!("{p}.q_proj.weight"), &[n_q * hd * 2], hidden, next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{p}.k_proj.weight"), &[n_kv * hd], hidden, next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{p}.v_proj.weight"), &[n_kv * hd], hidden, next_seed());
                add_lin(&mut tb, &mut dummy, &format!("{p}.o_proj.weight"), &[hidden], n_q * hd, next_seed());
                tb.add_bf16(format!("{p}.q_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{p}.k_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{p}.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden], next_seed());
                tb.add_bf16(format!("{p}.indexer.q_layernorm.weight"), vec![i_hd], next_seed());
                tb.add_bf16(format!("{p}.indexer.k_layernorm.weight"), vec![i_hd], next_seed());
            }

            let mp = format!("{lp}.mlp");
            tb.add_bf16(format!("{mp}.gate.weight"), vec![n_exp, hidden], next_seed());
            add_exp(&mut tb, &mut dummy, &format!("{mp}.experts.gate_up_proj"), &[n_exp, 2 * i_moe], hidden, next_seed());
            add_exp(&mut tb, &mut dummy, &format!("{mp}.experts.down_proj"), &[n_exp, hidden], i_moe, next_seed());
            add_lin(&mut tb, &mut dummy, &format!("{mp}.shared_expert.gate_proj.weight"), &[i_sh], hidden, next_seed());
            add_lin(&mut tb, &mut dummy, &format!("{mp}.shared_expert.up_proj.weight"), &[i_sh], hidden, next_seed());
            add_lin(&mut tb, &mut dummy, &format!("{mp}.shared_expert.down_proj.weight"), &[hidden], i_sh, next_seed());
            tb.add_bf16(format!("{mp}.shared_expert_gate.weight"), vec![1, hidden], next_seed());
        }
        tb.write(&dir.join("model.safetensors"));
    }

    #[test]
    fn vulkan_synthetic_qwen4_bf16_b1_and_sparse_qsa_parity() {
        let dir = common::TestTempDir::new("vk_bf16_sparse");
        build_synthetic_checkpoint(&dir);

        let m_cpu = Qwen4Model::load(&dir).unwrap();
        let m_gpu = Qwen4Model::load_vulkan_with_validation(&dir, "0", true).unwrap();
        let vocab = m_cpu.config.lm_head_vocab_size;

        // 16 tokens crosses indexer_budget=8 (compress_ratio=4 -> 4 groups > 2).
        let prompt = [1u32, 5, 12, 31, 7, 9, 2, 18, 22, 4, 15, 29, 3, 11, 20, 6];

        let mut c_cpu = m_cpu.new_cache();
        let mut c_gpu_seq = m_gpu.new_cache();
        let mut cpu_seq = vec![0.0_f32; prompt.len() * vocab];
        let mut gpu_seq = vec![0.0_f32; prompt.len() * vocab];
        for (i, &tok) in prompt.iter().enumerate() {
            m_cpu.forward_logits_into(&mut c_cpu, tok, &mut cpu_seq[i * vocab..(i + 1) * vocab]);
            m_gpu.forward_logits_into(&mut c_gpu_seq, tok, &mut gpu_seq[i * vocab..(i + 1) * vocab]);
        }

        let cos_seq = vk_cos_sim(&cpu_seq, &gpu_seq);
        let diff_seq = vk_max_abs_diff(&cpu_seq, &gpu_seq);
        assert!(cos_seq > 0.9999, "bf16 seq cos={cos_seq}");
        assert!(diff_seq < 5e-3, "bf16 seq diff={diff_seq}");

        let mut c_gpu_bat = m_gpu.new_cache();
        let mut gpu_bat = vec![0.0_f32; prompt.len() * vocab];
        m_gpu.forward_logits_batch_into(&mut c_gpu_bat, &prompt, &mut gpu_bat);
        let cos_bat = vk_cos_sim(&cpu_seq, &gpu_bat);
        let diff_bat = vk_max_abs_diff(&cpu_seq, &gpu_bat);
        assert!(cos_bat > 0.9999, "bf16 bat cos={cos_bat}");
        assert!(diff_bat < 5e-3, "bf16 bat diff={diff_bat}");

        // 4 greedy decode steps after sparse prefill must match CPU token-for-token.
        let mut last_cpu = cpu_seq[(prompt.len() - 1) * vocab..].to_vec();
        let mut last_gpu = gpu_bat[(prompt.len() - 1) * vocab..].to_vec();
        for step in 0..4 {
            let t_cpu = vk_argmax(&last_cpu) as u32;
            let t_gpu = vk_argmax(&last_gpu) as u32;
            assert_eq!(t_cpu, t_gpu, "bf16 greedy mismatch at step {step}");
            m_cpu.forward_logits_into(&mut c_cpu, t_cpu, &mut last_cpu);
            m_gpu.forward_logits_into(&mut c_gpu_bat, t_gpu, &mut last_gpu);
            assert!(vk_cos_sim(&last_cpu, &last_gpu) > 0.9999);
            assert!(vk_max_abs_diff(&last_cpu, &last_gpu) < 5e-3);
        }
        assert_eq!(m_gpu.vulkan_validation_error_count(), 0);
    }

    #[test]
    fn vulkan_synthetic_qwen4_fwht_w8_rc_w4_w8g64_pareto_drop_token_alpha_parity() {
        let ple_dir = common::TestTempDir::new("vk_pareto_ple");
        let dir_rc = common::TestTempDir::new("vk_pareto_rc");
        let dir_mix = common::TestTempDir::new("vk_pareto_mix");
        let dir_w8 = common::TestTempDir::new("vk_pareto_w8");
        let dir_d4 = common::TestTempDir::new("vk_pareto_d4");

        let prompt = [
            1u32, 7, 15, 22, 3, 9, 41, 12, 5, 28, 33, 60, 4, 19,
        ];
        let routings = [
            ("default", MoeRoutingConfig::default()),
            (
                "active_2",
                MoeRoutingConfig {
                    active_experts: Some(2),
                    expert_mass_threshold: None,
                    min_active_experts: None,
                },
            ),
            (
                "mass_065",
                MoeRoutingConfig {
                    active_experts: None,
                    expert_mass_threshold: Some(0.65),
                    min_active_experts: Some(1),
                },
            ),
        ];

        for (dir, mode, label) in [
            (&*dir_rc, VkQuantMode::FullRc, "full_rc"),
            (&*dir_mix, VkQuantMode::MixedRcW4, "mixed_rc_w4"),
            (&*dir_w8, VkQuantMode::FullW8G64, "full_w8g64"),
        ] {
            build_vk_pareto_checkpoint(dir, &ple_dir, mode);
            let m_cpu = if matches!(mode, VkQuantMode::FullW8G64) {
                // Exercise `.w8` (W8R16) sidecar generation and Vulkan `unpack_w8_r16_for_gpu`.
                let _ = Qwen4Model::load(dir).unwrap();
                // Compare FP32-activation Vulkan W8G64 kernels against exact FP32-activation CPU W8G64.
                Qwen4Model::load_for_training(dir).unwrap()
            } else {
                Qwen4Model::load(dir).unwrap()
            };
            let m_gpu = Qwen4Model::load_vulkan_with_validation(dir, "0", true).unwrap();
            let vocab = m_cpu.config.lm_head_vocab_size;
            assert_eq!(m_cpu.kept_ids(), m_gpu.kept_ids());
            let kept = m_gpu.kept_ids().unwrap();

            for (rlabel, rcfg) in routings {
                let mut c_cpu = m_cpu.new_cache_with_routing(rcfg).unwrap();
                let mut c_gpu_seq = m_gpu.new_cache_with_routing(rcfg).unwrap();
                let mut cpu_out = vec![0.0_f32; prompt.len() * vocab];
                let mut gpu_seq = vec![0.0_f32; prompt.len() * vocab];
                for (i, &tok) in prompt.iter().enumerate() {
                    m_cpu.forward_logits_into(&mut c_cpu, tok, &mut cpu_out[i * vocab..(i + 1) * vocab]);
                    m_gpu.forward_logits_into(&mut c_gpu_seq, tok, &mut gpu_seq[i * vocab..(i + 1) * vocab]);
                }

                let mut c_gpu_bat = m_gpu.new_cache_with_routing(rcfg).unwrap();
                let mut gpu_bat = vec![0.0_f32; prompt.len() * vocab];
                m_gpu.forward_logits_batch_into(&mut c_gpu_bat, &prompt, &mut gpu_bat);

                let cos_s = vk_cos_sim(&cpu_out, &gpu_seq);
                let cos_b = vk_cos_sim(&cpu_out, &gpu_bat);
                if matches!(mode, VkQuantMode::FullW8G64) {
                    assert!(cos_s > 0.9999, "{label}/{rlabel} seq cos={cos_s}");
                    assert!(cos_b > 0.9999, "{label}/{rlabel} bat cos={cos_b}");
                    assert!(
                        vk_max_abs_diff(&cpu_out, &gpu_seq) < 5e-3,
                        "{label}/{rlabel} seq diff too high"
                    );
                    assert!(
                        vk_max_abs_diff(&cpu_out, &gpu_bat) < 5e-3,
                        "{label}/{rlabel} bat diff too high"
                    );
                } else {
                    assert!(cos_s > 0.999, "{label}/{rlabel} seq cos={cos_s}");
                    assert!(cos_b > 0.999, "{label}/{rlabel} bat cos={cos_b}");
                }
                for t in 0..prompt.len() {
                    let lc = vk_argmax(&cpu_out[t * vocab..(t + 1) * vocab]);
                    let ls = vk_argmax(&gpu_seq[t * vocab..(t + 1) * vocab]);
                    let lb = vk_argmax(&gpu_bat[t * vocab..(t + 1) * vocab]);
                    assert_eq!(lc, ls, "{label}/{rlabel} seq greedy mismatch at t={t}");
                    assert_eq!(lc, lb, "{label}/{rlabel} bat greedy mismatch at t={t}");
                    let gid = m_gpu.map_local_to_global(lb as u32);
                    assert_eq!(gid, m_cpu.map_local_to_global(lc as u32));
                    assert!(kept.contains(&gid));
                }
            }
            assert_eq!(m_gpu.vulkan_validation_error_count(), 0, "{label} validation errors");
        }

        // FwhtRegD4G32 must be rejected cleanly on Vulkan with InvalidWeights.
        build_vk_pareto_checkpoint(&dir_d4, &ple_dir, VkQuantMode::WithRegD4);
        match Qwen4Model::load_vulkan_with_validation(&dir_d4, "0", true) {
            Err(InferError::InvalidWeights(_)) => {}
            Err(other) => panic!("expected InvalidWeights for FwhtRegD4G32, got {other:?}"),
            Ok(_) => panic!("expected error loading FwhtRegD4G32 on Vulkan"),
        }
    }

    #[test]
    fn vulkan_synthetic_qwen4_multi_slot_batched_prefix_checkpoint_parity() {
        let ple_dir = common::TestTempDir::new("vk_ms_ple");
        let dir = common::TestTempDir::new("vk_ms_mix");
        build_vk_pareto_checkpoint(&dir, &ple_dir, VkQuantMode::MixedRcW4);

        let m_cpu = Qwen4Model::load(&dir).unwrap();
        let m_gpu = Qwen4Model::load_vulkan_with_validation(&dir, "0", true).unwrap();
        let vocab = m_cpu.config.lm_head_vocab_size;

        // 1. S=8 mixed chunked prefill + single-token decode + per-slot MoeRoutingConfig.
        let slot_seqs: [Vec<u32>; 8] = [
            vec![1, 4, 9, 12, 15, 18],
            vec![2, 7, 11, 13, 17],
            vec![3, 8, 14, 21],
            vec![5, 10, 19],
            vec![6, 20],
            vec![23],
            vec![25, 27, 29, 31],
            vec![33, 35, 37],
        ];
        let slot_cfgs = [
            MoeRoutingConfig::default(),
            MoeRoutingConfig { active_experts: Some(2), expert_mass_threshold: None, min_active_experts: None },
            MoeRoutingConfig { active_experts: None, expert_mass_threshold: Some(0.65), min_active_experts: Some(1) },
            MoeRoutingConfig::default(),
            MoeRoutingConfig { active_experts: Some(1), expert_mass_threshold: None, min_active_experts: None },
            MoeRoutingConfig { active_experts: Some(2), expert_mass_threshold: Some(0.75), min_active_experts: Some(1) },
            MoeRoutingConfig::default(),
            MoeRoutingConfig { active_experts: None, expert_mass_threshold: Some(0.55), min_active_experts: Some(1) },
        ];
        let logits_starts = [3usize, 2, 1, 0, 1, 0, 2, 0];

        let mut cpu_caches: Vec<_> = slot_cfgs.iter().map(|&c| m_cpu.new_cache_with_routing(c).unwrap()).collect();
        let mut gpu_ms_caches: Vec<_> = slot_cfgs.iter().map(|&c| m_gpu.new_cache_with_routing(c).unwrap()).collect();
        let mut gpu_single_caches: Vec<_> = slot_cfgs.iter().map(|&c| m_gpu.new_cache_with_routing(c).unwrap()).collect();

        let mut cpu_expected = Vec::new();
        let mut gpu_single_expected = Vec::new();
        for s in 0..8 {
            let mut tmp_c = vec![0.0_f32; vocab];
            let mut tmp_g = vec![0.0_f32; vocab];
            for (i, &tok) in slot_seqs[s].iter().enumerate() {
                m_cpu.forward_logits_into(&mut cpu_caches[s], tok, &mut tmp_c);
                m_gpu.forward_logits_into(&mut gpu_single_caches[s], tok, &mut tmp_g);
                if i >= logits_starts[s] {
                    cpu_expected.extend_from_slice(&tmp_c);
                    gpu_single_expected.extend_from_slice(&tmp_g);
                }
            }
        }

        let mut ms_scratch = m_gpu.new_multi_slot_scratch(64);
        let mut gpu_ms_out = vec![0.0_f32; cpu_expected.len()];
        {
            let mut c_iter = gpu_ms_caches.iter_mut();
            let mut items: Vec<SlotForwardItem<'_>> = (0..8)
                .map(|s| SlotForwardItem {
                    cache: c_iter.next().unwrap(),
                    tokens: &slot_seqs[s],
                    logits_start: logits_starts[s],
                })
                .collect();
            m_gpu.forward_multi_slot_into(&mut items, &mut ms_scratch, &mut gpu_ms_out);
        }

        let cos_ms_cpu = vk_cos_sim(&cpu_expected, &gpu_ms_out);
        let cos_ms_single = vk_cos_sim(&gpu_single_expected, &gpu_ms_out);
        let diff_ms_cpu = vk_max_abs_diff(&cpu_expected, &gpu_ms_out);
        let diff_ms_single = vk_max_abs_diff(&gpu_single_expected, &gpu_ms_out);
        assert!(cos_ms_cpu > 0.999, "multi-slot vs cpu cos={cos_ms_cpu}");
        assert!(cos_ms_single > 0.999, "multi-slot vs single cos={cos_ms_single}");
        assert!(diff_ms_cpu < 5e-2, "multi-slot vs cpu diff={diff_ms_cpu}");
        assert!(diff_ms_single < 5e-2, "multi-slot vs single diff={diff_ms_single}");
        let n_rows = cpu_expected.len() / vocab;
        for row in 0..n_rows {
            let ac = vk_argmax(&cpu_expected[row * vocab..(row + 1) * vocab]);
            let a1 = vk_argmax(&gpu_single_expected[row * vocab..(row + 1) * vocab]);
            let am = vk_argmax(&gpu_ms_out[row * vocab..(row + 1) * vocab]);
            assert_eq!(ac, a1, "multi-slot cpu vs single argmax mismatch row={row}");
            assert_eq!(ac, am, "multi-slot cpu vs ms argmax mismatch row={row}");
        }

        // 2. PrefixSnapshot cross-slot save at pos=10 + CoW diverging continuations + restore check.
        let prefix10 = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19];
        let cont_a = [2u32, 4, 6, 8, 10, 12, 14, 16];
        let cont_b = [21u32, 23, 25, 27, 29, 31, 33, 35];

        let mut c_base = m_gpu.new_cache();
        let mut base_logits = vec![0.0_f32; prefix10.len() * vocab];
        m_gpu.forward_logits_batch_into(&mut c_base, &prefix10, &mut base_logits);
        let mut snap = PrefixSnapshot::default();
        c_base.save_full_snapshot(&mut snap);

        let mut c_a = m_gpu.new_cache();
        let mut c_b = m_gpu.new_cache();
        c_a.restore_full_snapshot(&snap);
        c_b.restore_full_snapshot(&snap);

        let mut out_a = vec![0.0_f32; cont_a.len() * vocab];
        let mut out_b = vec![0.0_f32; cont_b.len() * vocab];
        m_gpu.forward_logits_batch_into(&mut c_a, &cont_a, &mut out_a);
        m_gpu.forward_logits_batch_into(&mut c_b, &cont_b, &mut out_b);

        let mut ref_a = m_cpu.new_cache();
        let mut ref_b = m_cpu.new_cache();
        let mut dummy = vec![0.0_f32; prefix10.len() * vocab];
        m_cpu.forward_logits_batch_into(&mut ref_a, &prefix10, &mut dummy);
        m_cpu.forward_logits_batch_into(&mut ref_b, &prefix10, &mut dummy);
        let mut ref_out_a = vec![0.0_f32; cont_a.len() * vocab];
        let mut ref_out_b = vec![0.0_f32; cont_b.len() * vocab];
        m_cpu.forward_logits_batch_into(&mut ref_a, &cont_a, &mut ref_out_a);
        m_cpu.forward_logits_batch_into(&mut ref_b, &cont_b, &mut ref_out_b);

        assert!(vk_cos_sim(&ref_out_a, &out_a) > 0.999);
        assert!(vk_max_abs_diff(&ref_out_a, &out_a) < 5e-2);
        assert!(vk_cos_sim(&ref_out_b, &out_b) > 0.999);
        assert!(vk_max_abs_diff(&ref_out_b, &out_b) < 5e-2);
        for t in 0..cont_a.len() {
            assert_eq!(
                vk_argmax(&ref_out_a[t * vocab..(t + 1) * vocab]),
                vk_argmax(&out_a[t * vocab..(t + 1) * vocab]),
                "PrefixSnapshot cont_a argmax mismatch t={t}"
            );
            assert_eq!(
                vk_argmax(&ref_out_b[t * vocab..(t + 1) * vocab]),
                vk_argmax(&out_b[t * vocab..(t + 1) * vocab]),
                "PrefixSnapshot cont_b argmax mismatch t={t}"
            );
        }

        // Snapshot itself must remain uncorrupted by CoW writes in c_a / c_b.
        let mut c_re = m_gpu.new_cache();
        c_re.restore_full_snapshot(&snap);
        let mut out_re_a = vec![0.0_f32; cont_a.len() * vocab];
        m_gpu.forward_logits_batch_into(&mut c_re, &cont_a, &mut out_re_a);
        assert_eq!(out_a, out_re_a, "PrefixSnapshot CoW corrupted original snapshot");

        // 3. DecodeCacheCheckpoint save/restore rollback + replay.
        let mut ckpt = DecodeCacheCheckpoint::default();
        c_re.restore_full_snapshot(&snap);
        c_re.save_checkpoint(&mut ckpt);
        let mut play1 = vec![0.0_f32; 4 * vocab];
        m_gpu.forward_logits_batch_into(&mut c_re, &cont_a[..4], &mut play1);
        c_re.restore_checkpoint(&ckpt);
        assert_eq!(c_re.seq_len(), prefix10.len());
        let mut play2 = vec![0.0_f32; 4 * vocab];
        m_gpu.forward_logits_batch_into(&mut c_re, &cont_a[..4], &mut play2);
        assert_eq!(play1, play2, "DecodeCacheCheckpoint replay mismatch");

        // 4. forward_spec_verify_into + commit_spec_verify (partial commit=2 and full commit=5).
        let verify = [40u32, 42, 44, 46, 48];
        let follow = [50u32, 52];
        let mut stash = SpecVerifyStash::default();
        let mut spec_logits = vec![0.0_f32; verify.len() * vocab];
        for &commit_len in &[2usize, verify.len()] {
            let mut c_spec = m_gpu.new_cache();
            c_spec.restore_full_snapshot(&snap);
            m_gpu.forward_spec_verify_into(&mut c_spec, &verify, &mut stash, &mut spec_logits);
            assert_eq!(c_spec.seq_len(), prefix10.len());

            m_gpu.commit_spec_verify(&mut c_spec, &stash, commit_len);
            assert_eq!(c_spec.seq_len(), prefix10.len() + commit_len);

            let mut c_ref = m_cpu.new_cache();
            m_cpu.forward_logits_batch_into(&mut c_ref, &prefix10, &mut dummy);
            let mut ref_tmp = vec![0.0_f32; vocab];
            for &vt in &verify[..commit_len] {
                m_cpu.forward_logits_into(&mut c_ref, vt, &mut ref_tmp);
            }
            let mut got_f = vec![0.0_f32; vocab];
            let mut ref_f = vec![0.0_f32; vocab];
            for &ft in &follow {
                m_gpu.forward_logits_into(&mut c_spec, ft, &mut got_f);
                m_cpu.forward_logits_into(&mut c_ref, ft, &mut ref_f);
                assert!(
                    vk_cos_sim(&ref_f, &got_f) > 0.999,
                    "spec commit={commit_len} follow cos mismatch"
                );
                assert!(
                    vk_max_abs_diff(&ref_f, &got_f) < 5e-2,
                    "spec commit={commit_len} follow diff mismatch"
                );
                assert_eq!(
                    vk_argmax(&ref_f),
                    vk_argmax(&got_f),
                    "spec commit={commit_len} follow argmax mismatch"
                );
            }
        }

        assert_eq!(m_gpu.vulkan_validation_error_count(), 0);
    }

    #[test]
    fn vulkan_serve_two_replicas_concurrent_mixed_prefill_decode_parity() {
        use droska_infer::serve::{
            ClientRequest, MoeRoutingConfig, ServerEvent, start_server_with_models_and_routing,
        };
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpStream;
        use std::sync::Arc;
        use std::thread;
        use std::time::Duration;

        let dir = common::TestTempDir::new("vk_serve_2gpu0");
        build_synthetic_moe_routing_checkpoint(&dir, 264);
        write_byte_tokenizer_files(&dir);

        // Strictly pin both replicas to GPU0 (RADV) — never touch discrete Intel B70s.
        let replicas =
            Qwen4Model::load_vulkan_replicas_with_validation(&dir, &["0".into(), "0".into()], true)
                .unwrap();
        assert_eq!(replicas.len(), 2);
        let ref_model = Arc::new(Qwen4Model::load(&dir).unwrap());
        let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

        let (addr, _accept, _scheds) = start_server_with_models_and_routing(
            replicas.clone(),
            Arc::clone(&tok),
            "127.0.0.1:0",
            5,
            MoeRoutingConfig::default(),
        )
        .unwrap();

        let cases = [
            ("alpha short".to_owned(), "follow up a", Some(2usize)),
            ("beta medium prompt ".repeat(4), "follow up b", None),
            ("gamma long chunked prompt ".repeat(22), "follow up c", Some(2)),
            ("delta short".to_owned(), "follow up d", None),
            ("epsilon long chunked prompt ".repeat(20), "follow up e", Some(3)),
            ("zeta medium prompt ".repeat(5), "follow up f", None),
        ];

        let mut handles = Vec::new();
        for (idx, (user_msg, cont_msg, ae)) in cases.into_iter().enumerate() {
            let user_s = user_msg.to_owned();
            let cont_s = cont_msg.to_owned();
            let rm = Arc::clone(&ref_model);
            let tk = Arc::clone(&tok);
            handles.push(thread::spawn(move || {
                let mut stream = TcpStream::connect(addr).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());

                let mut send = |req: &ClientRequest| -> ServerEvent {
                    let payload = serde_json::to_string(req).unwrap() + "\n";
                    stream.write_all(payload.as_bytes()).unwrap();
                    stream.flush().unwrap();
                    let mut line = String::new();
                    loop {
                        line.clear();
                        let n = reader.read_line(&mut line).unwrap();
                        assert!(n > 0, "client {idx}: unexpected EOF");
                        let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                        match ev {
                            ServerEvent::Chunk { .. } | ServerEvent::Progress { .. } => continue,
                            other => return other,
                        }
                    }
                };

                match send(&ClientRequest::Ping) {
                    ServerEvent::Pong { max_slots } => assert_eq!(max_slots, 5),
                    other => panic!("client {idx}: expected Pong, got {other:?}"),
                }

                let routing = MoeRoutingConfig {
                    active_experts: ae,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                };
                let ev1 = send(&ClientRequest::StartTurn {
                    system: "multi-gpu test system ".repeat(8),
                    history: Vec::new(),
                    user: user_s.clone(),
                    tools: Vec::new(),
                    effort: "off".to_owned(),
                    max_tokens: 3,
                    temperature: Some(0.0),
                    return_token_trace: true,
                    include_logprobs: false,
                    active_experts: ae,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                });
                let (trace1, t1_keeps_kv) = match ev1 {
                    ServerEvent::Done { token_trace, .. } => (token_trace.unwrap(), true),
                    ServerEvent::TurnError {
                        token_trace, kind, ..
                    } => (
                        token_trace.unwrap(),
                        !matches!(
                            kind,
                            droska_infer::serve::TurnErrorKind::AbortedLoop
                                | droska_infer::serve::TurnErrorKind::Malformed
                        ),
                    ),
                    other => panic!("client {idx}: turn1 unexpected {other:?}"),
                };

                let mut c_ref = rm.new_cache_with_routing(routing).unwrap();
                let mut ref_logits = vec![0.0_f32; trace1.prompt_ids.len() * rm.config.lm_head_vocab_size];
                rm.forward_logits_batch_into(&mut c_ref, &trace1.prompt_ids, &mut ref_logits);
                let ref_first = vk_argmax(&ref_logits[(trace1.prompt_ids.len() - 1) * rm.config.lm_head_vocab_size..]) as u32;
                assert_eq!(trace1.generated_ids[0], ref_first, "client {idx}: turn1 first token mismatch");

                let ev2 = send(&ClientRequest::ContinueUser { message: cont_s });
                let trace2 = match ev2 {
                    ServerEvent::Done { token_trace, .. }
                    | ServerEvent::TurnError { token_trace, .. } => token_trace.unwrap(),
                    other => panic!("client {idx}: turn2 unexpected {other:?}"),
                };
                let mut full2 = Vec::new();
                if t1_keeps_kv {
                    full2.extend_from_slice(&trace1.prompt_ids);
                    full2.extend_from_slice(&trace1.generated_ids);
                }
                full2.extend_from_slice(&trace2.prompt_ids);
                let mut c_ref2 = rm.new_cache_with_routing(routing).unwrap();
                let mut ref_logits2 = vec![0.0_f32; full2.len() * rm.config.lm_head_vocab_size];
                rm.forward_logits_batch_into(&mut c_ref2, &full2, &mut ref_logits2);
                let ref_first2 = vk_argmax(&ref_logits2[(full2.len() - 1) * rm.config.lm_head_vocab_size..]) as u32;
                assert_eq!(trace2.generated_ids[0], ref_first2, "client {idx}: turn2 first token mismatch");

                let _ = tk;
                let _ = stream.write_all(b"{\"type\":\"close\"}\n");
                let _ = stream.flush();
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        for (wi, r) in replicas.iter().enumerate() {
            assert_eq!(r.vulkan_validation_error_count(), 0, "worker {wi} validation errors");
        }
    }
}

#[test]
fn serve_multi_worker_concurrent_sessions_prefix_affinity_score_and_reload() {
    use droska_infer::lora::{LoraConfig, Qwen4LoraAdapter};
    use droska_infer::serve::{
        ClientRequest, MoeRoutingConfig, ServerEvent, start_server_with_models_and_routing,
    };
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    let dir = common::TestTempDir::new("serve_multi_worker_cpu");
    build_synthetic_moe_routing_checkpoint(&dir, 264);
    write_byte_tokenizer_files(&dir);
    let m0 = Arc::new(Qwen4Model::load(&dir).unwrap());
    let m1 = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

    let (addr, _accept, _scheds) = start_server_with_models_and_routing(
        vec![Arc::clone(&m0), Arc::clone(&m1)],
        Arc::clone(&tok),
        "127.0.0.1:0",
        5,
        MoeRoutingConfig::default(),
    )
    .unwrap();

    let send_one = |stream: &mut TcpStream,
                    reader: &mut BufReader<TcpStream>,
                    req: &ClientRequest|
     -> ServerEvent {
        let payload = serde_json::to_string(req).unwrap() + "\n";
        stream.write_all(payload.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { .. } | ServerEvent::Progress { .. } => continue,
                other => return other,
            }
        }
    };

    let shared_sys = "shared multi-worker system prefix ".repeat(12);
    let mut handles = Vec::new();
    for idx in 0..6usize {
        let sys = shared_sys.clone();
        let rm = Arc::clone(&m0);
        handles.push(thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());

            let ping_ev = {
                let payload = serde_json::to_string(&ClientRequest::Ping).unwrap() + "\n";
                stream.write_all(payload.as_bytes()).unwrap();
                stream.flush().unwrap();
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                serde_json::from_str::<ServerEvent>(line.trim()).unwrap()
            };
            assert!(matches!(ping_ev, ServerEvent::Pong { max_slots: 5 }));

            let req1 = ClientRequest::StartTurn {
                system: sys,
                history: Vec::new(),
                user: format!("query-{idx}"),
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 3,
                temperature: Some(0.0),
                return_token_trace: true,
                include_logprobs: false,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            };
            let payload1 = serde_json::to_string(&req1).unwrap() + "\n";
            stream.write_all(payload1.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut line = String::new();
            let ev1 = loop {
                line.clear();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                if !matches!(ev, ServerEvent::Chunk { .. } | ServerEvent::Progress { .. }) {
                    break ev;
                }
            };
            let (t1, t1_keeps_kv) = match ev1 {
                ServerEvent::Done { token_trace, .. } => (token_trace.unwrap(), true),
                ServerEvent::TurnError {
                    token_trace, kind, ..
                } => (
                    token_trace.unwrap(),
                    !matches!(
                        kind,
                        droska_infer::serve::TurnErrorKind::AbortedLoop
                            | droska_infer::serve::TurnErrorKind::Malformed
                    ),
                ),
                other => panic!("client {idx} turn1 unexpected {other:?}"),
            };
            let mut c_ref = rm.new_cache();
            let vocab = rm.config.lm_head_vocab_size;
            let mut ref_logits = vec![0.0_f32; t1.prompt_ids.len() * vocab];
            rm.forward_logits_batch_into(&mut c_ref, &t1.prompt_ids, &mut ref_logits);
            let ref_id = droska_infer::generate::argmax_first(
                &ref_logits[(t1.prompt_ids.len() - 1) * vocab..],
            );
            assert_eq!(t1.generated_ids[0], ref_id, "client {idx} turn1 mismatch");

            let req2 = ClientRequest::ContinueUser {
                message: format!("follow-{idx}"),
            };
            let payload2 = serde_json::to_string(&req2).unwrap() + "\n";
            stream.write_all(payload2.as_bytes()).unwrap();
            stream.flush().unwrap();
            let ev2 = loop {
                line.clear();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
                if !matches!(ev, ServerEvent::Chunk { .. } | ServerEvent::Progress { .. }) {
                    break ev;
                }
            };
            let t2 = match ev2 {
                ServerEvent::Done { token_trace, .. }
                | ServerEvent::TurnError { token_trace, .. } => token_trace.unwrap(),
                other => panic!("client {idx} turn2 unexpected {other:?}"),
            };
            let mut full2 = Vec::new();
            if t1_keeps_kv {
                full2.extend_from_slice(&t1.prompt_ids);
                full2.extend_from_slice(&t1.generated_ids);
            }
            full2.extend_from_slice(&t2.prompt_ids);
            let mut c_ref2 = rm.new_cache();
            let mut ref_logits2 = vec![0.0_f32; full2.len() * vocab];
            rm.forward_logits_batch_into(&mut c_ref2, &full2, &mut ref_logits2);
            let ref_id2 = droska_infer::generate::argmax_first(
                &ref_logits2[(full2.len() - 1) * vocab..],
            );
            assert_eq!(t2.generated_ids[0], ref_id2, "client {idx} turn2 mismatch");

            let _ = stream.write_all(b"{\"type\":\"close\"}\n");
            let _ = stream.flush();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // ScoreSequence parity + ReloadAdapter (DRSKLR01) broadcast & clear across both workers.
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let seq = vec![10u32, 20, 30, 40];
    let vocab = m0.config.lm_head_vocab_size;
    let score_with_adapter = |ad: Option<&Qwen4LoraAdapter>| -> f32 {
        let mut c = m0.new_cache();
        let mut h = vec![0.0_f32; m0.config.hidden_size];
        for &tok_id in &seq[..3] {
            m0.forward_hidden_into(&mut c, tok_id, &mut h);
        }
        let mut row = vec![0.0_f32; vocab];
        m0.logits_into(&h, &mut row);
        if let Some(a) = ad {
            let _ = a.lm_head.forward_add(&h, &mut row);
        }
        let max_v = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        let sum_e: f64 = row.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
        ((row[seq[3] as usize] as f64 - max_v) - sum_e.ln()) as f32
    };
    let base_score = score_with_adapter(None);

    let mut adapter = Qwen4LoraAdapter::new(
        &m0,
        LoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 42,
        },
    );
    for (i, v) in adapter.lm_head.b.iter_mut().enumerate() {
        *v = ((i % 13) as f32 - 6.0) * 0.05;
    }
    let ad_path = dir.join("mw_v1.drsklr01");
    adapter.save_to_file(&ad_path).unwrap();
    let ad_score = score_with_adapter(Some(&adapter));
    assert!((ad_score - base_score).abs() > 1e-3);

    let ev_base = send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: vec![2],
            top_k: 0,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    match ev_base {
        ServerEvent::SequenceScores { scores, .. } => {
            assert!((scores[0].target_logprob - base_score).abs() < 1e-4);
        }
        other => panic!("expected SequenceScores (base), got {other:?}"),
    }

    match send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter {
            path: Some(ad_path.to_str().unwrap().to_owned()),
        },
    ) {
        ServerEvent::AdapterReloaded { format, .. } => {
            assert_eq!(format.as_deref(), Some("DRSKLR01"));
        }
        other => panic!("expected AdapterReloaded, got {other:?}"),
    }

    // Multiple ScoreSequence calls hit both workers via round-robin; all must reflect the adapter.
    for call in 0..4usize {
        match send_one(
            &mut stream,
            &mut reader,
            &ClientRequest::ScoreSequence {
                token_ids: seq.clone(),
                score_positions: vec![2],
                top_k: 0,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
        ) {
            ServerEvent::SequenceScores { scores, .. } => {
                assert!(
                    (scores[0].target_logprob - ad_score).abs() < 1e-4,
                    "call {call}: worker missing reloaded adapter"
                );
            }
            other => panic!("expected SequenceScores (adapter), got {other:?}"),
        }
    }

    match send_one(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter { path: None },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert!(path.is_none() && format.is_none());
        }
        other => panic!("expected AdapterReloaded clear, got {other:?}"),
    }
    for call in 0..4usize {
        match send_one(
            &mut stream,
            &mut reader,
            &ClientRequest::ScoreSequence {
                token_ids: seq.clone(),
                score_positions: vec![2],
                top_k: 0,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
        ) {
            ServerEvent::SequenceScores { scores, .. } => {
                assert!(
                    (scores[0].target_logprob - base_score).abs() < 1e-4,
                    "call {call}: worker did not clear adapter"
                );
            }
            other => panic!("expected SequenceScores (cleared), got {other:?}"),
        }
    }

    let _ = stream.write_all(b"{\"type\":\"close\"}\n");
    let _ = stream.flush();
}
