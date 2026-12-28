use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use droska_infer::autograd::{
    BackboneLoraConfig, Qwen4BackboneLora, forward_hidden_at_positions_with_backbone_lora_into,
    forward_logits_batch_with_backbone_lora,
};
use droska_infer::lora::{LoraConfig, Qwen4LoraAdapter};
use droska_infer::model::Qwen4Model;
use droska_infer::ops::f32_to_bf16;
use droska_infer::serve::{
    ClientRequest, ServerEvent, run_server_with_adapter, start_server_with_model,
};
use droska_infer::tokenizer::{Qwen4Tokenizer, ReasoningEffort};
mod common;

use droska_infer::train::log_softmax_at;

struct TensorBuilder {
    tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
        }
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

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64) {
        self.add_bf16_scaled(name, shape, seed, 1.0);
    }

    fn add_i64(&mut self, name: impl Into<String>, data: &[i64]) {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .insert(name.into(), ("I64", vec![data.len()], bytes));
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

fn write_byte_tokenizer(dir: &Path) {
    let mut lines = Vec::new();
    for b in 0u8..=255 {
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

fn build_synth_model(
    dir: &Path,
    vocab: usize,
    dropped_attn_layers: &[usize],
    kept_ids: Option<&[i64]>,
) {
    let lm_vocab = kept_ids.map_or(vocab, |ids| ids.len());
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

    let mut text_cfg = serde_json::json!({
        "vocab_size": vocab,
        "lm_head_vocab_size": lm_vocab,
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
        "eos_token_id": 257.min(vocab - 1),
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
    });
    if !dropped_attn_layers.is_empty() {
        text_cfg["dropped_attn_layers"] = serde_json::json!(dropped_attn_layers);
    }
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text_cfg,
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let eos_ids = if vocab >= 264 {
        vec![257usize, 262usize]
    } else {
        vec![vocab - 2, vocab - 1]
    };
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": eos_ids }).to_string(),
    )
    .unwrap();

    let mut tb = TensorBuilder::new();
    let mut seed = 10u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    tb.add_bf16(
        "model.language_model.embed_tokens.weight",
        vec![vocab, hidden],
        next_seed(),
    );
    tb.add_bf16_scaled("lm_head.weight", vec![lm_vocab, hidden], next_seed(), 4.0);
    if let Some(ids) = kept_ids {
        tb.add_i64("lm_head.kept_ids", ids);
    }

    tb.add_bf16(
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        vec![hc_hidden],
        next_seed(),
    );
    tb.add_bf16(
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        vec![hc_lowrank, hc_hidden],
        next_seed(),
    );
    tb.add_bf16(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        vec![hc_hidden, hc_lowrank],
        next_seed(),
    );

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let is_dropped = dropped_attn_layers.contains(&l);
        if !is_dropped {
            let hc = "attn_hyper_connection";
            tb.add_bf16(
                format!("{lp}.{hc}.hc_norm.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
            );
        }
        {
            let hc = "mlp_hyper_connection";
            tb.add_bf16(
                format!("{lp}.{hc}.hc_norm.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.{hc}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                next_seed(),
            );
        }

        if l == 1 {
            tb.add_bf16(
                format!("{lp}.ple.key_proj.weight"),
                vec![hc_hidden, 8],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.value_proj.weight"),
                vec![hidden, 8],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.norm_key.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.norm_query.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.norm_conv.weight"),
                vec![hc_hidden],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.conv1d.weight"),
                vec![hc_hidden, 1, 4],
                next_seed(),
            );
            tb.add_i64(
                format!("{lp}.ple.ple_embedding.layer_multipliers"),
                &[101, 203, 307],
            );
            tb.add_i64(
                format!("{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"),
                &[7_i64, 11, 13, 17],
            );
            tb.add_i64(
                format!("{lp}.ple.ple_embedding.ngram_heads_offsets"),
                &[0_i64, 7, 18, 31],
            );
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
                vec![24, 2],
                next_seed(),
            );
            tb.add_bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"),
                vec![24, 2],
                next_seed(),
            );
        }

        if !is_dropped {
            if l < 3 {
                tb.add_bf16(
                    format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_dim, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.linear_attn.in_proj_z.weight"),
                    vec![val_dim, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.linear_attn.in_proj_b.weight"),
                    vec![l_nv, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.linear_attn.in_proj_a.weight"),
                    vec![l_nv, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.linear_attn.conv1d.weight"),
                    vec![conv_dim, 1, l_conv_k],
                    next_seed(),
                );
                tb.add_bf16(format!("{lp}.linear_attn.A_log"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.dt_bias"), vec![l_nv], next_seed());
                tb.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![l_dv], next_seed());
                tb.add_bf16(
                    format!("{lp}.linear_attn.out_proj.weight"),
                    vec![hidden, val_dim],
                    next_seed(),
                );
            } else {
                tb.add_bf16(
                    format!("{lp}.self_attn.q_proj.weight"),
                    vec![n_q * hd * 2, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![n_kv * hd, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![n_kv * hd, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.self_attn.o_proj.weight"),
                    vec![hidden, n_q * hd],
                    next_seed(),
                );
                tb.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd], next_seed());
                tb.add_bf16(
                    format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                    vec![(i_nq + i_kv) * i_hd, hidden],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                    vec![i_hd],
                    next_seed(),
                );
                tb.add_bf16(
                    format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                    vec![i_hd],
                    next_seed(),
                );
            }
        }

        tb.add_bf16(
            format!("{lp}.mlp.gate.weight"),
            vec![n_exp, hidden],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.experts.gate_up_proj"),
            vec![n_exp, 2 * i_moe, hidden],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.experts.down_proj"),
            vec![n_exp, hidden, i_moe],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            vec![i_sh, hidden],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            vec![hidden, i_sh],
            next_seed(),
        );
        tb.add_bf16(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, hidden],
            next_seed(),
        );
    }

    tb.write(&dir.join("model.safetensors"));
}

fn send_recv(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    req: &ClientRequest,
) -> ServerEvent {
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
                | ServerEvent::SequenceScores { .. }
                | ServerEvent::AdapterReloaded { .. }
                | ServerEvent::TurnError { .. }
                | ServerEvent::Error { .. }
        ) {
            return ev;
        }
    }
}

fn send_close(stream: &mut TcpStream) {
    let s = serde_json::to_string(&ClientRequest::Close).unwrap();
    stream.write_all(s.as_bytes()).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();
}

fn reference_scores(
    logits: &[f32],
    target_local: usize,
    top_k: usize,
    model: &Qwen4Model,
) -> (f32, f64, Option<f64>, Vec<u32>, Vec<f32>) {
    let max_v = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |m, v| m.max(v as f64));
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
    let ln_sum_exp = sum_exp.ln();
    let log_z = max_v + ln_sum_exp;
    let target_lp = ((logits[target_local] as f64 - max_v) - ln_sum_exp) as f32;
    if top_k == 0 {
        return (target_lp, log_z, None, Vec::new(), Vec::new());
    }
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (model.map_local_to_global(i as u32), v))
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let log_tail_z = if top_k < pairs.len() {
        let tail = &pairs[top_k..];
        let tail_max = tail
            .iter()
            .fold(f64::NEG_INFINITY, |m, &(_, v)| m.max(v as f64));
        let tail_sum: f64 = tail.iter().map(|&(_, v)| ((v as f64) - tail_max).exp()).sum();
        Some(tail_max + tail_sum.ln())
    } else {
        None
    };
    pairs.truncate(top_k);
    (
        target_lp,
        log_z,
        log_tail_z,
        pairs.iter().map(|&(id, _)| id).collect(),
        pairs.iter().map(|&(_, v)| v).collect(),
    )
}

#[test]
fn multiturn_token_trace_matches_direct_model_logits() {
    let dir = common::TestTempDir::new("multiturn_trace");
    // Restrict lm_head via kept_ids to {b'a', b'b', b'c', <|im_end|>} so random sampling emits
    // non-EOS tokens and reliably terminates on <|im_end|> within a handful of tokens per turn.
    let kept_ids: [i64; 4] = [b'a' as i64, b'b' as i64, b'c' as i64, 257];
    build_synth_model(&dir, 264, &[], Some(&kept_ids));
    write_byte_tokenizer(&dir);

    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();

    // 1. Legacy mode (return_token_trace: false) omits token_trace.
    let mut stream_off = TcpStream::connect(addr).unwrap();
    let mut reader_off = BufReader::new(stream_off.try_clone().unwrap());
    let ev_off = send_recv(
        &mut stream_off,
        &mut reader_off,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "hi".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 64,
            temperature: Some(1.0),
            return_token_trace: false,
            include_logprobs: false,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    match ev_off {
        ServerEvent::Done { token_trace, .. } => assert_eq!(token_trace, None),
        other => panic!("expected Done, got {other:?}"),
    }
    send_close(&mut stream_off);

    // 2. Multi-turn StartTurn -> ContinueToolResults -> ContinueUser with trace + logprobs.
    let mut stream = TcpStream::connect(addr).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let im_end = 257u32;

    let ev1 = send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "ask".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 128,
            temperature: Some(1.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    let t1 = match ev1 {
        ServerEvent::Done { token_trace, .. } => token_trace.expect("trace 1"),
        other => panic!("expected Done for turn 1, got {other:?}"),
    };
    let ev2 = send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ContinueToolResults {
            outputs: vec!["ok".to_owned()],
            call_ids: vec![None],
        },
    );
    let t2 = match ev2 {
        ServerEvent::Done { token_trace, .. } => token_trace.expect("trace 2"),
        other => panic!("expected Done for turn 2, got {other:?}"),
    };
    let ev3 = send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ContinueUser {
            message: "next".to_owned(),
        },
    );
    let t3 = match ev3 {
        ServerEvent::Done { token_trace, .. } => token_trace.expect("trace 3"),
        other => panic!("expected Done for turn 3, got {other:?}"),
    };
    send_close(&mut stream);

    let expected_start = tok
        .encode_chat(
            &[
                droska_infer::tokenizer::ChatMessage::system("sys"),
                droska_infer::tokenizer::ChatMessage::user("ask"),
            ],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let expected_tool_suffix = tok
        .encode_tool_turns_suffix(&["ok"], ReasoningEffort::Off)
        .unwrap();
    let expected_user_suffix = tok
        .encode_user_turn_suffix("next", ReasoningEffort::Off)
        .unwrap();
    assert_eq!(t1.prompt_ids, expected_start);
    assert_eq!(t1.generated_ids.last().copied(), Some(im_end));
    assert_eq!(t2.prompt_ids, expected_tool_suffix);
    assert_eq!(t2.generated_ids.last().copied(), Some(im_end));
    assert_eq!(t3.prompt_ids, expected_user_suffix);
    assert_eq!(t3.generated_ids.last().copied(), Some(im_end));

    // Build concatenated rollout token_ids + assistant_mask + student_logprobs and verify against direct forward.
    let mut token_ids = Vec::new();
    let mut assistant_mask = Vec::new();
    let mut student_logprobs = Vec::new();
    for tr in [&t1, &t2, &t3] {
        assert_eq!(tr.generated_ids.len(), tr.generated_logprobs.len());
        token_ids.extend_from_slice(&tr.prompt_ids);
        assistant_mask.resize(assistant_mask.len() + tr.prompt_ids.len(), false);
        token_ids.extend_from_slice(&tr.generated_ids);
        assistant_mask.resize(assistant_mask.len() + tr.generated_ids.len(), true);
        student_logprobs.extend_from_slice(&tr.generated_logprobs);
    }
    let score_positions: Vec<usize> = (1..token_ids.len())
        .filter(|&i| assistant_mask[i])
        .map(|i| i - 1)
        .collect();
    assert_eq!(score_positions.len(), student_logprobs.len());

    let vocab = model.config.lm_head_vocab_size;
    let mut cache = model.new_cache();
    let mut direct_logits = vec![0.0_f32; token_ids.len() * vocab];
    model.forward_logits_batch_into(&mut cache, &token_ids, &mut direct_logits);

    for (idx, &pos) in score_positions.iter().enumerate() {
        let target_global = token_ids[pos + 1];
        let target_local = model.map_global_to_local(target_global).unwrap() as usize;
        let ref_lp = log_softmax_at(&direct_logits[pos * vocab..(pos + 1) * vocab], target_local);
        let diff = (student_logprobs[idx] - ref_lp).abs();
        assert!(
            diff < 1e-4,
            "turn trace logprob mismatch at pos={pos}: got={} ref={ref_lp} diff={diff}",
            student_logprobs[idx]
        );
    }

}

#[test]
fn score_sequence_matches_direct_model_full_and_dropped_attn() {
    struct Case {
        label: &'static str,
        dropped: &'static [usize],
        kept: Option<&'static [i64]>,
    }
    let cases = [
        Case {
            label: "full",
            dropped: &[],
            kept: None,
        },
        Case {
            label: "dropped_kept",
            dropped: &[3],
            kept: Some(&[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]),
        },
    ];

    for Case {
        label,
        dropped,
        kept,
    } in cases
    {
        let dir = common::TestTempDir::new(&format!("score_{label}"));
        build_synth_model(&dir, 32, dropped, kept);
        write_byte_tokenizer(&dir);

        let model = Arc::new(Qwen4Model::load(&dir).unwrap());
        let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
        let (addr, _accept, _sched) =
            start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 1)
                .unwrap();

        let mut stream = TcpStream::connect(addr).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());

        // Crosses PREFILL_CHUNK=256 boundary; all tokens exist in `kept` when set.
        let token_ids: Vec<u32> = (0..270)
            .map(|i| match kept {
                Some(ids) => ids[i % ids.len()] as u32,
                None => (i % 32) as u32,
            })
            .collect();
        // Intentionally unsorted score_positions.
        let score_positions = vec![268usize, 0, 255, 127, 256];

        let vocab = model.config.lm_head_vocab_size;
        let mut cache = model.new_cache();
        let mut direct_logits = vec![0.0_f32; token_ids.len() * vocab];
        model.forward_logits_batch_into(&mut cache, &token_ids, &mut direct_logits);

        for top_k in [0usize, 8, vocab] {
            let ev = send_recv(
                &mut stream,
                &mut reader,
                &ClientRequest::ScoreSequence {
                    token_ids: token_ids.clone(),
                    score_positions: score_positions.clone(),
                    top_k,
                    active_experts: None,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                },
            );
            let ServerEvent::SequenceScores {
                scores, pp_tokens, ..
            } = ev
            else {
                panic!("[{label}] expected SequenceScores, got {ev:?}");
            };
            assert_eq!(pp_tokens, 269);
            assert_eq!(scores.len(), score_positions.len());

            for (s, &pos) in scores.iter().zip(&score_positions) {
                assert_eq!(s.position, pos);
                let target = token_ids[pos + 1];
                assert_eq!(s.target_token, target);
                let target_local = model.map_global_to_local(target).unwrap() as usize;
                let (ref_lp, ref_log_z, ref_tail_z, ref_ids, ref_logits) = reference_scores(
                    &direct_logits[pos * vocab..(pos + 1) * vocab],
                    target_local,
                    top_k,
                    &model,
                );
                assert!(
                    (s.target_logprob - ref_lp).abs() < 1e-4,
                    "[{label}] top_k={top_k} pos={pos} lp got={} ref={ref_lp}",
                    s.target_logprob
                );
                assert!(
                    (s.log_z - ref_log_z).abs() < 1e-4,
                    "[{label}] top_k={top_k} pos={pos} log_z got={} ref={ref_log_z}",
                    s.log_z
                );
                match (s.log_tail_z, ref_tail_z) {
                    (None, None) => {}
                    (Some(g), Some(r)) => assert!(
                        (g - r).abs() < 1e-4,
                        "[{label}] top_k={top_k} pos={pos} log_tail_z got={g} ref={r}"
                    ),
                    (g, r) => panic!(
                        "[{label}] top_k={top_k} pos={pos} log_tail_z presence mismatch: got={g:?} ref={r:?}"
                    ),
                }
                assert_eq!(s.top_k_ids, ref_ids, "[{label}] top_k_ids mismatch at pos={pos}");
                assert_eq!(s.top_k_logits.len(), ref_logits.len());
                for (&g, &r) in s.top_k_logits.iter().zip(&ref_logits) {
                    assert!(
                        (g - r).abs() < 1e-4,
                        "[{label}] top_k_logit mismatch at pos={pos}: got={g} ref={r}"
                    );
                }
            }
        }

        // Validation: pos + 1 >= token_ids.len() returns Error.
        assert!(matches!(
            send_recv(
                &mut stream,
                &mut reader,
                &ClientRequest::ScoreSequence {
                    token_ids: token_ids[..4].to_vec(),
                    score_positions: vec![3],
                    top_k: 0,
                    active_experts: None,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                },
            ),
            ServerEvent::Error { .. }
        ));
        if kept.is_some() {
            // Validation: target token absent from kept_ids (token 1 is odd, excluded) returns Error.
            assert!(matches!(
                send_recv(
                    &mut stream,
                    &mut reader,
                    &ClientRequest::ScoreSequence {
                        token_ids: vec![0, 1],
                        score_positions: vec![0],
                        top_k: 0,
                        active_experts: None,
                        expert_mass_threshold: None,
                        min_active_experts: None,
                    },
                ),
                ServerEvent::Error { .. }
            ));
        }

        send_close(&mut stream);
    }
}

#[test]
fn reload_adapter_swaps_applies_delta_and_restores_base() {
    let dir = common::TestTempDir::new("reload_adapter");
    let kept_ids: [i64; 4] = [b'a' as i64, b'b' as i64, b'c' as i64, 257];
    build_synth_model(&dir, 264, &[], Some(&kept_ids));
    write_byte_tokenizer(&dir);

    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

    // Build a non-zero DRSKLR01 adapter so the logit delta is clearly measurable.
    let mut adapter = Qwen4LoraAdapter::new(
        &model,
        LoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 7,
        },
    );
    for (i, b) in adapter.lm_head.b.iter_mut().enumerate() {
        *b = ((i as f32) * 0.37).sin() * 2.5;
    }
    let lora_path = dir.join("test_v1.lora");
    adapter.save_to_file(&lora_path).unwrap();
    let lora_path_str = lora_path.to_str().unwrap().to_owned();

    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 1).unwrap();
    let mut stream = TcpStream::connect(addr).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let seq: Vec<u32> = vec![b'a' as u32, b'b' as u32, b'c' as u32, b'a' as u32, 257];
    let positions = vec![0usize, 1, 2, 3];

    let base_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected base SequenceScores, got {other:?}"),
    };

    // Load DRSKLR01 adapter.
    match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter {
            path: Some(lora_path_str.clone()),
        },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert_eq!(path.as_deref(), Some(lora_path_str.as_str()));
            assert_eq!(format.as_deref(), Some("DRSKLR01"));
        }
        other => panic!("expected AdapterReloaded, got {other:?}"),
    }

    let adapter_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected adapter SequenceScores, got {other:?}"),
    };

    // Verify adapter scores match direct forward_hidden + lm_head + adapter.lm_head.forward_add.
    let hidden = model.config.hidden_size;
    let vocab = model.config.lm_head_vocab_size;
    let mut cache = model.new_cache();
    let mut h_all = vec![0.0_f32; positions.len() * hidden];
    model.forward_hidden_at_positions_into(&mut cache, &seq[..4], &positions, &mut h_all);
    let mut any_changed = false;
    for (r, s) in adapter_scores.iter().enumerate() {
        let h_row = &h_all[r * hidden..(r + 1) * hidden];
        let mut logits = vec![0.0_f32; vocab];
        model.logits_into(h_row, &mut logits);
        let _ = adapter.lm_head.forward_add(h_row, &mut logits);
        let target_local = model.map_global_to_local(s.target_token).unwrap() as usize;
        let (ref_lp, ref_log_z, ref_tail_z, ref_ids, ref_logits) =
            reference_scores(&logits, target_local, 4, &model);
        assert!((s.target_logprob - ref_lp).abs() < 1e-4);
        assert!((s.log_z - ref_log_z).abs() < 1e-4);
        assert_eq!(s.log_tail_z, ref_tail_z);
        assert_eq!(s.top_k_ids, ref_ids);
        for (&g, &re) in s.top_k_logits.iter().zip(&ref_logits) {
            assert!((g - re).abs() < 1e-4);
        }
        if (s.target_logprob - base_scores[r].target_logprob).abs() > 1e-3 {
            any_changed = true;
        }
    }
    assert!(any_changed, "expected non-zero adapter to shift logits");

    // Verify generation turn also applies the active adapter (retry if immediate EOS).
    let gen_trace = (0..16)
        .find_map(|attempt| {
            let ev = send_recv(
                &mut stream,
                &mut reader,
                &ClientRequest::StartTurn {
                    system: "sys".to_owned(),
                    history: Vec::new(),
                    user: format!("hi{attempt}"),
                    tools: Vec::new(),
                    effort: "off".to_owned(),
                    max_tokens: 128,
                    temperature: Some(1.0),
                    return_token_trace: true,
                    include_logprobs: true,
                    active_experts: None,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                },
            );
            match ev {
                ServerEvent::Done { token_trace, .. } => {
                    let tr = token_trace.expect("gen trace");
                    (!tr.generated_ids.is_empty()).then_some(tr)
                }
                other => panic!("expected Done with adapter, got {other:?}"),
            }
        })
        .expect("expected at least one non-empty generated turn");
    let mut full_gen = gen_trace.prompt_ids.clone();
    full_gen.extend_from_slice(&gen_trace.generated_ids);
    let gen_pos: Vec<usize> = (0..gen_trace.generated_ids.len())
        .map(|i| gen_trace.prompt_ids.len() - 1 + i)
        .collect();
    let mut g_cache = model.new_cache();
    let mut g_hidden = vec![0.0_f32; gen_pos.len() * hidden];
    let p_end = gen_pos[gen_pos.len() - 1] + 1;
    model.forward_hidden_at_positions_into(&mut g_cache, &full_gen[..p_end], &gen_pos, &mut g_hidden);
    for (i, &target_tok) in gen_trace.generated_ids.iter().enumerate() {
        let h_row = &g_hidden[i * hidden..(i + 1) * hidden];
        let mut logits = vec![0.0_f32; vocab];
        model.logits_into(h_row, &mut logits);
        let _ = adapter.lm_head.forward_add(h_row, &mut logits);
        let target_local = model.map_global_to_local(target_tok).unwrap() as usize;
        let ref_lp = log_softmax_at(&logits, target_local);
        assert!(
            (gen_trace.generated_logprobs[i] - ref_lp).abs() < 1e-4,
            "adapter gen logprob mismatch at step {i}: got={} ref={ref_lp}",
            gen_trace.generated_logprobs[i]
        );
    }

    // Invalid reload returns Error and keeps existing adapter active.
    assert!(matches!(
        send_recv(
            &mut stream,
            &mut reader,
            &ClientRequest::ReloadAdapter {
                path: Some(dir.join("missing.lora").to_str().unwrap().to_owned()),
            },
        ),
        ServerEvent::Error { .. }
    ));
    let still_adapter_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected SequenceScores after failed reload, got {other:?}"),
    };
    assert_eq!(still_adapter_scores, adapter_scores);

    // Unload adapter -> exact restoration of base scores.
    match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter { path: None },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert_eq!(path, None);
            assert_eq!(format, None);
        }
        other => panic!("expected AdapterReloaded(None), got {other:?}"),
    }
    let restored_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq,
            score_positions: positions,
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected restored SequenceScores, got {other:?}"),
    };
    assert_eq!(restored_scores, base_scores);

    send_close(&mut stream);
}

#[test]
fn reload_and_startup_load_drsklr02_matches_direct_backbone_lora_forward() {
    let dir = common::TestTempDir::new("reload_v2");
    let kept_ids: [i64; 4] = [b'a' as i64, b'b' as i64, b'c' as i64, 257];
    build_synth_model(&dir, 264, &[], Some(&kept_ids));
    write_byte_tokenizer(&dir);

    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

    // Build a non-zero DRSKLR02 adapter across every backbone matrix + lm_head.
    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 19,
            include_routed_experts: true,
        },
    );
    for (idx, m) in adapter.collect_mut().into_iter().enumerate() {
        for (i, b) in m.b.iter_mut().enumerate() {
            *b = (((idx * 31 + i) as f32) * 0.27).sin() * 0.15;
        }
    }
    let v2_path = dir.join("test_v2.drsklr02");
    adapter.save_to_file(&v2_path).unwrap();
    let v2_path_str = v2_path.to_str().unwrap().to_owned();

    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 1).unwrap();
    let mut stream = TcpStream::connect(addr).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let seq: Vec<u32> = vec![b'a' as u32, b'b' as u32, b'c' as u32, b'a' as u32, 257];
    let positions = vec![0usize, 1, 2, 3];

    let base_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected base SequenceScores, got {other:?}"),
    };

    match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter {
            path: Some(v2_path_str.clone()),
        },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert_eq!(path.as_deref(), Some(v2_path_str.as_str()));
            assert_eq!(format.as_deref(), Some("DRSKLR02"));
        }
        other => panic!("expected AdapterReloaded DRSKLR02, got {other:?}"),
    }

    let v2_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected DRSKLR02 SequenceScores, got {other:?}"),
    };

    let vocab = model.config.lm_head_vocab_size;
    let hidden = model.config.hidden_size;
    let mut ref_logits = vec![0.0_f32; seq[..4].len() * vocab];
    forward_logits_batch_with_backbone_lora(&model, &adapter, &seq[..4], &mut ref_logits);
    let mut any_changed = false;
    for (r, s) in v2_scores.iter().enumerate() {
        let target_local = model.map_global_to_local(s.target_token).unwrap() as usize;
        let (ref_lp, ref_log_z, ref_tail_z, ref_ids, ref_top_logits) = reference_scores(
            &ref_logits[r * vocab..(r + 1) * vocab],
            target_local,
            4,
            &model,
        );
        assert!((s.target_logprob - ref_lp).abs() < 1e-4);
        assert!((s.log_z - ref_log_z).abs() < 1e-4);
        assert_eq!(s.log_tail_z, ref_tail_z);
        assert_eq!(s.top_k_ids, ref_ids);
        for (&g, &re) in s.top_k_logits.iter().zip(&ref_top_logits) {
            assert!((g - re).abs() < 1e-4);
        }
        if (s.target_logprob - base_scores[r].target_logprob).abs() > 1e-3 {
            any_changed = true;
        }
    }
    assert!(any_changed, "expected non-zero DRSKLR02 adapter to shift logits");

    // Multi-turn StartTurn + ContinueUser logprobs must match direct Qwen4BackboneLora forward.
    let turn1 = (0..16)
        .find_map(|attempt| {
            match send_recv(
                &mut stream,
                &mut reader,
                &ClientRequest::StartTurn {
                    system: "sys".to_owned(),
                    history: Vec::new(),
                    user: format!("u{attempt}"),
                    tools: Vec::new(),
                    effort: "off".to_owned(),
                    max_tokens: 128,
                    temperature: Some(1.0),
                    return_token_trace: true,
                    include_logprobs: true,
                    active_experts: None,
                    expert_mass_threshold: None,
                    min_active_experts: None,
                },
            ) {
                ServerEvent::Done { token_trace, .. } => {
                    let tr = token_trace.expect("turn1 trace");
                    (!tr.generated_ids.is_empty()).then_some(tr)
                }
                other => panic!("expected turn1 Done, got {other:?}"),
            }
        })
        .expect("expected non-empty turn1");

    let turn2 = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ContinueUser {
            message: "next".to_owned(),
        },
    ) {
        ServerEvent::Done { token_trace, .. } => token_trace.expect("turn2 trace"),
        other => panic!("expected turn2 Done, got {other:?}"),
    };

    let mut full_seq = turn1.prompt_ids.clone();
    full_seq.extend_from_slice(&turn1.generated_ids);
    let t1_pos: Vec<usize> = (0..turn1.generated_ids.len())
        .map(|i| turn1.prompt_ids.len() - 1 + i)
        .collect();
    full_seq.extend_from_slice(&turn2.prompt_ids);
    let t2_gen_start = full_seq.len();
    full_seq.extend_from_slice(&turn2.generated_ids);
    let t2_pos: Vec<usize> = (0..turn2.generated_ids.len())
        .map(|i| t2_gen_start - 1 + i)
        .collect();

    let mut all_pos = t1_pos.clone();
    all_pos.extend_from_slice(&t2_pos);
    let p_end = all_pos[all_pos.len() - 1] + 1;
    let mut g_cache = model.new_cache();
    let mut g_hidden = vec![0.0_f32; all_pos.len() * hidden];
    forward_hidden_at_positions_with_backbone_lora_into(
        &model,
        &adapter,
        &mut g_cache,
        &full_seq[..p_end],
        &all_pos,
        &mut g_hidden,
    );
    let mut row_idx = 0usize;
    for (i, &target_tok) in turn1.generated_ids.iter().enumerate() {
        let h_row = &g_hidden[row_idx * hidden..(row_idx + 1) * hidden];
        let mut logits = vec![0.0_f32; vocab];
        model.logits_into(h_row, &mut logits);
        let _ = adapter.lm_head.forward_add(h_row, &mut logits);
        let ref_lp = log_softmax_at(&logits, model.map_global_to_local(target_tok).unwrap() as usize);
        assert!(
            (turn1.generated_logprobs[i] - ref_lp).abs() < 1e-4,
            "turn1 logprob mismatch at {i}: got={} ref={ref_lp}",
            turn1.generated_logprobs[i]
        );
        row_idx += 1;
    }
    for (i, &target_tok) in turn2.generated_ids.iter().enumerate() {
        let h_row = &g_hidden[row_idx * hidden..(row_idx + 1) * hidden];
        let mut logits = vec![0.0_f32; vocab];
        model.logits_into(h_row, &mut logits);
        let _ = adapter.lm_head.forward_add(h_row, &mut logits);
        let ref_lp = log_softmax_at(&logits, model.map_global_to_local(target_tok).unwrap() as usize);
        assert!(
            (turn2.generated_logprobs[i] - ref_lp).abs() < 1e-4,
            "turn2 logprob mismatch at {i}: got={} ref={ref_lp}",
            turn2.generated_logprobs[i]
        );
        row_idx += 1;
    }

    // Unload adapter -> exact restoration of base scores.
    match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ReloadAdapter { path: None },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert_eq!(path, None);
            assert_eq!(format, None);
        }
        other => panic!("expected AdapterReloaded(None), got {other:?}"),
    }
    let restored_scores = match send_recv(
        &mut stream,
        &mut reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq.clone(),
            score_positions: positions.clone(),
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected restored SequenceScores, got {other:?}"),
    };
    assert_eq!(restored_scores, base_scores);
    send_close(&mut stream);

    // run_server_with_adapter rejects missing adapter before binding/printing READY.
    assert!(run_server_with_adapter(&dir, "127.0.0.1:0", 1, Some(&dir.join("missing.drsklr02"))).is_err());

    // CLI `--adapter` startup preload test via `droska-infer serve`.
    let bin = env!("CARGO_BIN_EXE_droska-infer");
    let mut child = std::process::Command::new(bin)
        .args([
            "serve",
            "--model-dir",
            dir.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--max-slots",
            "1",
            "--adapter",
            v2_path.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout_reader = BufReader::new(child.stdout.take().unwrap());
    let mut ready_line = String::new();
    stdout_reader.read_line(&mut ready_line).unwrap();
    let listen_addr = ready_line
        .trim()
        .strip_prefix("READY listen=")
        .and_then(|s| s.split_whitespace().next())
        .unwrap_or_else(|| panic!("unexpected READY line: {ready_line:?}"));
    let mut c_stream = TcpStream::connect(listen_addr).unwrap();
    let mut c_reader = BufReader::new(c_stream.try_clone().unwrap());
    let startup_scores = match send_recv(
        &mut c_stream,
        &mut c_reader,
        &ClientRequest::ScoreSequence {
            token_ids: seq,
            score_positions: positions,
            top_k: 4,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    ) {
        ServerEvent::SequenceScores { scores, .. } => scores,
        other => panic!("expected startup DRSKLR02 SequenceScores, got {other:?}"),
    };
    assert_eq!(startup_scores, v2_scores);
    send_close(&mut c_stream);
    let _ = child.kill();
    let _ = child.wait();

}

#[test]
fn turn_error_trace_eos_rollback_parity_and_stale_epoch_rejection() {
    use droska_infer::serve::TurnErrorKind;
    use droska_infer::tokenizer::ChatMessage;

    let dir = common::TestTempDir::new("turn_err_epoch");
    build_synth_model(&dir, 264, &[], None);
    write_byte_tokenizer(&dir);

    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());
    let im_end = tok.special_token_id("<|im_end|>").unwrap();
    let think_c = tok.special_token_id("</think>").unwrap();

    // Probe a High-effort prompt whose greedy first token != im_end so we can force Malformed EOS on turn 1.
    let probe_model = Qwen4Model::load(&dir).unwrap();
    let (user_high, prompt_high, first_tok) = (0..32)
        .find_map(|i| {
            let u = format!("hello{i}");
            let prompt = tok
                .encode_chat(
                    &[ChatMessage::system("sys"), ChatMessage::user(u.clone())],
                    &[],
                    true,
                    ReasoningEffort::High,
                    true,
                )
                .unwrap();
            let mut p_cache = probe_model.new_cache();
            let mut p_h = vec![0.0_f32; probe_model.config.hidden_size];
            let mut p_logits = vec![0.0_f32; probe_model.config.lm_head_vocab_size];
            probe_model.prefill_tokens_into(&mut p_cache, &prompt, &mut p_h);
            probe_model.logits_into(&p_h, &mut p_logits);
            let tok_id =
                probe_model.map_local_to_global(droska_infer::generate::argmax_first(&p_logits));
            (tok_id != im_end).then_some((u, prompt, tok_id))
        })
        .expect("found prompt with non-im_end greedy first token");
    assert_ne!(first_tok, im_end);

    let (user_off_eos, prompt_off_eos, off_eos_tok, off_eos_logits) = (0..32)
        .find_map(|i| {
            let u = format!("off_eos{i}");
            let prompt = tok
                .encode_chat(
                    &[ChatMessage::system("sys"), ChatMessage::user(u.clone())],
                    &[],
                    true,
                    ReasoningEffort::Off,
                    true,
                )
                .unwrap();
            let mut p_cache = probe_model.new_cache();
            let mut p_h = vec![0.0_f32; probe_model.config.hidden_size];
            let mut p_logits = vec![0.0_f32; probe_model.config.lm_head_vocab_size];
            probe_model.prefill_tokens_into(&mut p_cache, &prompt, &mut p_h);
            probe_model.logits_into(&p_h, &mut p_logits);
            let tok_id =
                probe_model.map_local_to_global(droska_infer::generate::argmax_first(&p_logits));
            (tok_id != im_end).then_some((u, prompt, tok_id, p_logits))
        })
        .expect("found Off prompt with non-im_end greedy first token");
    assert_ne!(off_eos_tok, im_end);

    let mut eos_ids = vec![im_end, first_tok];
    if off_eos_tok != first_tok {
        eos_ids.push(off_eos_tok);
    }
    fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({ "eos_token_id": eos_ids }).to_string(),
    )
    .unwrap();

    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 2).unwrap();

    let mut s1 = TcpStream::connect(addr).unwrap();
    let mut r1 = BufReader::new(s1.try_clone().unwrap());

    // 1. High-effort immediate secondary EOS -> Malformed TurnError carrying token_trace.
    let ev1 = send_recv(
        &mut s1,
        &mut r1,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: user_high,
            tools: Vec::new(),
            effort: "high".to_owned(),
            max_tokens: 4,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    match ev1 {
        ServerEvent::TurnError {
            kind: TurnErrorKind::Malformed,
            token_trace,
            ..
        } => {
            let tr = token_trace.expect("malformed trace");
            assert_eq!(tr.prompt_ids, prompt_high);
            assert!(tr.generated_ids.is_empty());
            assert!(tr.generated_logprobs.is_empty());
        }
        other => panic!("expected Malformed TurnError, got {other:?}"),
    }

    // 2. Retry after rollback preserves [prompt_high, </think>, im_end, retry_suffix] verbatim,
    //    and MaxTokens TurnError captures generated_ids + matching pre-sampling logprobs.
    let retry_suffix = tok
        .encode_user_turn_suffix("retry", ReasoningEffort::High)
        .unwrap();
    let mut expected_retry_prompt = prompt_high.clone();
    expected_retry_prompt.extend_from_slice(&[think_c, im_end]);
    expected_retry_prompt.extend_from_slice(&retry_suffix);
    let ev2 = send_recv(
        &mut s1,
        &mut r1,
        &ClientRequest::ContinueUser {
            message: "retry".to_owned(),
        },
    );
    let retry_trace = match ev2 {
        ServerEvent::Done { token_trace, .. } | ServerEvent::TurnError { token_trace, .. } => {
            token_trace.expect("retry trace")
        }
        other => panic!("expected Done/TurnError on retry, got {other:?}"),
    };
    assert_eq!(retry_trace.prompt_ids, expected_retry_prompt);
    assert_eq!(
        retry_trace.generated_ids.len(),
        retry_trace.generated_logprobs.len()
    );

    // 3a. Dedicated secondary-EOS-on-Done check (Off effort emits off_eos_tok != im_end, mapped to im_end logprob).
    let mut s2 = TcpStream::connect(addr).unwrap();
    let mut r2 = BufReader::new(s2.try_clone().unwrap());
    let ev_eos_done = send_recv(
        &mut s2,
        &mut r2,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: user_off_eos,
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 1,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    match ev_eos_done {
        ServerEvent::Done { token_trace, .. } => {
            let tr = token_trace.expect("off secondary-EOS done trace");
            assert_eq!(tr.prompt_ids, prompt_off_eos);
            assert_eq!(tr.generated_ids, vec![im_end]);
            let im_end_local = model.map_global_to_local(im_end).unwrap() as usize;
            let ref_lp = log_softmax_at(&off_eos_logits, im_end_local);
            assert!(
                (tr.generated_logprobs[0] - ref_lp).abs() < 1e-4,
                "secondary EOS mapped to im_end logprob mismatch: got={} ref={ref_lp}",
                tr.generated_logprobs[0]
            );
        }
        other => panic!("expected Done on secondary EOS, got {other:?}"),
    }

    // Build an adapter that deterministically forces `non_eos_tok` for the MaxTokens test.
    let non_eos_tok = (0u32..256).find(|t| !eos_ids.contains(t)).unwrap();
    let prompt_mt = tok
        .encode_chat(
            &[ChatMessage::system("sys"), ChatMessage::user("off_mt")],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let mut mt_cache = model.new_cache();
    let mut mt_h = vec![0.0_f32; model.config.hidden_size];
    let mut mt_logits = vec![0.0_f32; model.config.lm_head_vocab_size];
    model.prefill_tokens_into(&mut mt_cache, &prompt_mt, &mut mt_h);
    model.logits_into(&mt_h, &mut mt_logits);
    let mut adapter = Qwen4LoraAdapter::new(
        &model,
        LoraConfig {
            rank: 1,
            alpha: 1.0,
            seed: 5,
        },
    );
    adapter.lm_head.a.copy_from_slice(&mt_h);
    adapter.lm_head.b.fill(0.0);
    adapter.lm_head.b[non_eos_tok as usize] = 50.0;
    let lora_path = dir.join("push_away_eos.lora");
    adapter.save_to_file(&lora_path).unwrap();
    let _ = adapter.lm_head.forward_add(&mt_h, &mut mt_logits);

    // 4. ReloadAdapter increments adapter_epoch and rejects stale ContinueUser on s2.
    let mut s3 = TcpStream::connect(addr).unwrap();
    let mut r3 = BufReader::new(s3.try_clone().unwrap());
    assert!(matches!(
        send_recv(
            &mut s3,
            &mut r3,
            &ClientRequest::ReloadAdapter {
                path: Some(lora_path.to_str().unwrap().to_owned()),
            },
        ),
        ServerEvent::AdapterReloaded { .. }
    ));
    match send_recv(
        &mut s2,
        &mut r2,
        &ClientRequest::ContinueUser {
            message: "stale".to_owned(),
        },
    ) {
        ServerEvent::Error { message } => {
            assert!(message.contains("adapter reloaded"), "unexpected: {message}");
        }
        other => panic!("expected stale-epoch Error, got {other:?}"),
    }

    // 3b. Dedicated MaxTokens TurnError check (start fresh turn on s2 after reload; adapter emits non_eos_tok).
    let ev_mt = send_recv(
        &mut s2,
        &mut r2,
        &ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "off_mt".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 1,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
    );
    match ev_mt {
        ServerEvent::TurnError {
            kind: TurnErrorKind::MaxTokens,
            token_trace,
            ..
        } => {
            let tr = token_trace.expect("max_tokens trace");
            assert_eq!(tr.prompt_ids, prompt_mt);
            assert_eq!(tr.generated_ids, vec![non_eos_tok]);
            let local = model.map_global_to_local(non_eos_tok).unwrap() as usize;
            let ref_lp = log_softmax_at(&mt_logits, local);
            assert!(
                (tr.generated_logprobs[0] - ref_lp).abs() < 1e-4,
                "max_tokens logprob mismatch: got={} ref={ref_lp}",
                tr.generated_logprobs[0]
            );
        }
        other => panic!("expected MaxTokens TurnError, got {other:?}"),
    }

    send_close(&mut s1);
    send_close(&mut s2);
    send_close(&mut s3);
}

#[test]
fn prefix_cache_and_mixed_pp_tg_with_drsklr02_match_direct_forward() {
    use std::sync::Barrier;
    use std::thread;

    use droska_infer::serve::{TurnErrorKind, TurnStats, TurnTokenTrace};
    use droska_infer::tokenizer::ChatMessage;

    fn send_recv_turn(
        stream: &mut TcpStream,
        reader: &mut BufReader<TcpStream>,
        req: &ClientRequest,
        on_first_chunk: Option<impl FnOnce()>,
    ) -> (TurnStats, TurnTokenTrace) {
        let s = serde_json::to_string(req).unwrap();
        stream.write_all(s.as_bytes()).unwrap();
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();
        let mut fired = on_first_chunk;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed connection prematurely");
            let ev: ServerEvent = serde_json::from_str(line.trim()).unwrap();
            match ev {
                ServerEvent::Chunk { .. } => {
                    if let Some(cb) = fired.take() {
                        cb();
                    }
                }
                ServerEvent::Done {
                    stats, token_trace, ..
                }
                | ServerEvent::TurnError {
                    kind: TurnErrorKind::MaxTokens,
                    stats,
                    token_trace,
                    ..
                } => {
                    if let Some(cb) = fired.take() {
                        cb();
                    }
                    return (stats, token_trace.expect("expected token_trace"));
                }
                ServerEvent::Progress { .. } => {}
                other => panic!("unexpected server event: {other:?}"),
            }
        }
    }

    fn assert_v2_trace_exact(
        model: &Qwen4Model,
        adapter: &Qwen4BackboneLora,
        expected_prompt: &[u32],
        trace: &TurnTokenTrace,
        label: &str,
    ) {
        assert_eq!(trace.prompt_ids, expected_prompt, "[{label}] prompt_ids mismatch");
        assert!(!trace.generated_ids.is_empty(), "[{label}] expected non-empty generation");
        assert_eq!(
            trace.generated_ids.len(),
            trace.generated_logprobs.len(),
            "[{label}] generated_ids/logprobs length mismatch"
        );
        let vocab = model.config.lm_head_vocab_size;
        let mut full_seq = trace.prompt_ids.clone();
        full_seq.extend_from_slice(&trace.generated_ids);
        let p_len = trace.prompt_ids.len();
        let eval_len = p_len + trace.generated_ids.len() - 1;
        let mut ref_logits = vec![0.0_f32; eval_len * vocab];
        forward_logits_batch_with_backbone_lora(model, adapter, &full_seq[..eval_len], &mut ref_logits);
        for (i, &target_tok) in trace.generated_ids.iter().enumerate() {
            let pos = p_len - 1 + i;
            let target_local = model.map_global_to_local(target_tok).unwrap() as usize;
            let ref_lp = log_softmax_at(&ref_logits[pos * vocab..(pos + 1) * vocab], target_local);
            let got_lp = trace.generated_logprobs[i];
            let diff = (got_lp - ref_lp).abs();
            assert!(
                diff < 1e-5,
                "[{label}] logprob mismatch at step {i} (pos={pos}): got={got_lp} ref={ref_lp} diff={diff}"
            );
        }
    }

    let dir = common::TestTempDir::new("v2_prefix_mixed");
    build_synth_model(&dir, 264, &[], None);
    write_byte_tokenizer(&dir);

    let model = Arc::new(Qwen4Model::load(&dir).unwrap());
    let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

    let mut adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 23,
            include_routed_experts: true,
        },
    );
    for (idx, m) in adapter.collect_mut().into_iter().enumerate() {
        for (i, b) in m.b.iter_mut().enumerate() {
            *b = (((idx * 37 + i) as f32) * 0.23).sin() * 0.15;
        }
    }
    let v2_path = dir.join("test_v2_prefix_mixed.drsklr02");
    adapter.save_to_file(&v2_path).unwrap();
    let v2_path_str = v2_path.to_str().unwrap().to_owned();

    let (addr, _accept, _sched) =
        start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 4).unwrap();

    // Load DRSKLR02 on the server.
    let mut ctl = TcpStream::connect(addr).unwrap();
    ctl.set_nodelay(true).unwrap();
    let mut ctl_r = BufReader::new(ctl.try_clone().unwrap());
    match send_recv(
        &mut ctl,
        &mut ctl_r,
        &ClientRequest::ReloadAdapter {
            path: Some(v2_path_str.clone()),
        },
    ) {
        ServerEvent::AdapterReloaded { path, format } => {
            assert_eq!(path.as_deref(), Some(v2_path_str.as_str()));
            assert_eq!(format.as_deref(), Some("DRSKLR02"));
        }
        other => panic!("expected AdapterReloaded DRSKLR02, got {other:?}"),
    }

    // 1. PrefixCache hit + LoadedAdapter::LoraV2 + return_token_trace + include_logprobs.
    let system = "You are a helpful assistant.".to_owned();
    let history = vec![
        ChatMessage::user("first question"),
        ChatMessage::assistant(Some("first answer".to_owned()), None, Vec::new()),
    ];
    let mut msgs1 = vec![ChatMessage::system(system.clone())];
    msgs1.extend(history.clone());
    msgs1.push(ChatMessage::user("alpha task"));
    let enc1 = tok
        .encode_chat_with_boundaries(&msgs1, &[], true, ReasoningEffort::Off, true)
        .unwrap();
    let mut msgs2 = vec![ChatMessage::system(system.clone())];
    msgs2.extend(history.clone());
    msgs2.push(ChatMessage::user("beta different query"));
    let enc2 = tok
        .encode_chat_with_boundaries(&msgs2, &[], true, ReasoningEffort::Off, true)
        .unwrap();
    let sys_end = enc2.message_ends[0];
    let history_end = enc2.message_ends[history.len()];
    assert!(history_end > sys_end && history_end < enc2.token_ids.len());

    let (stats1, trace1) = send_recv_turn(
        &mut ctl,
        &mut ctl_r,
        &ClientRequest::StartTurn {
            system: system.clone(),
            history: history.clone(),
            user: "alpha task".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 8,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        None::<fn()>,
    );
    assert_eq!(stats1.pp_tokens, enc1.token_ids.len());
    assert_v2_trace_exact(&model, &adapter, &enc1.token_ids, &trace1, "prefix_cold");

    let (stats2, trace2) = send_recv_turn(
        &mut ctl,
        &mut ctl_r,
        &ClientRequest::StartTurn {
            system,
            history,
            user: "beta different query".to_owned(),
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 8,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        None::<fn()>,
    );
    assert_eq!(
        stats2.pp_tokens,
        enc2.token_ids.len() - history_end,
        "expected PrefixCache hit at history_end={history_end}"
    );
    assert!(stats2.pp_tokens < stats1.pp_tokens);
    assert!(stats2.pp_tokens < enc2.token_ids.len() - sys_end);
    assert_v2_trace_exact(&model, &adapter, &enc2.token_ids, &trace2, "prefix_hit");
    // Sanity-check that the active DRSKLR02 adapter measurably shifted logits relative to base.
    {
        let vocab = model.config.lm_head_vocab_size;
        let mut full_seq = trace2.prompt_ids.clone();
        full_seq.extend_from_slice(&trace2.generated_ids);
        let eval_len = full_seq.len() - 1;
        let mut base_cache = model.new_cache();
        let mut base_logits = vec![0.0_f32; eval_len * vocab];
        model.forward_logits_batch_into(&mut base_cache, &full_seq[..eval_len], &mut base_logits);
        let p_len = trace2.prompt_ids.len();
        let shifted = trace2.generated_ids.iter().enumerate().any(|(i, &tok_id)| {
            let pos = p_len - 1 + i;
            let local = model.map_global_to_local(tok_id).unwrap() as usize;
            let base_lp = log_softmax_at(&base_logits[pos * vocab..(pos + 1) * vocab], local);
            (trace2.generated_logprobs[i] - base_lp).abs() > 1e-4
        });
        assert!(shifted, "expected non-zero DRSKLR02 adapter delta on cached prefix turn");
    }
    send_close(&mut ctl);

    // 2. Mixed concurrent PP+TG under LoadedAdapter::LoraV2 with return_token_trace + include_logprobs.
    let tg_sys = "tg_stream_sys".to_owned();
    let tg_user = "start_tg_decoding".to_owned();
    let pp1_sys = "pp1_long_sys".to_owned();
    let pp1_user: String = (0..640).map(|i| (b'a' + (i % 26) as u8) as char).collect();
    let pp2_sys = "pp2_long_sys".to_owned();
    let pp2_user: String = (0..540).map(|i| (b'A' + (i % 26) as u8) as char).collect();

    let exp_tg = tok
        .encode_chat(
            &[ChatMessage::system(tg_sys.clone()), ChatMessage::user(tg_user.clone())],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let exp_pp1 = tok
        .encode_chat(
            &[ChatMessage::system(pp1_sys.clone()), ChatMessage::user(pp1_user.clone())],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    let exp_pp2 = tok
        .encode_chat(
            &[ChatMessage::system(pp2_sys.clone()), ChatMessage::user(pp2_user.clone())],
            &[],
            true,
            ReasoningEffort::Off,
            true,
        )
        .unwrap();
    assert!(exp_pp1.len() > 256 && exp_pp2.len() > 256);

    let mut tg_stream = TcpStream::connect(addr).unwrap();
    tg_stream.set_nodelay(true).unwrap();
    let mut tg_r = BufReader::new(tg_stream.try_clone().unwrap());

    let mut pp1_stream = TcpStream::connect(addr).unwrap();
    pp1_stream.set_nodelay(true).unwrap();
    let mut pp1_r = BufReader::new(pp1_stream.try_clone().unwrap());

    let mut pp2_stream = TcpStream::connect(addr).unwrap();
    pp2_stream.set_nodelay(true).unwrap();
    let mut pp2_r = BufReader::new(pp2_stream.try_clone().unwrap());

    let barrier = Arc::new(Barrier::new(3));
    let b_tg = Arc::clone(&barrier);
    let b_pp1 = Arc::clone(&barrier);
    let b_pp2 = Arc::clone(&barrier);

    let h_pp1 = thread::spawn(move || {
        b_pp1.wait();
        let (_, tr) = send_recv_turn(
            &mut pp1_stream,
            &mut pp1_r,
            &ClientRequest::StartTurn {
                system: pp1_sys,
                history: Vec::new(),
                user: pp1_user,
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 8,
                temperature: Some(0.0),
                return_token_trace: true,
                include_logprobs: true,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
            None::<fn()>,
        );
        send_close(&mut pp1_stream);
        tr
    });
    let h_pp2 = thread::spawn(move || {
        b_pp2.wait();
        let (_, tr) = send_recv_turn(
            &mut pp2_stream,
            &mut pp2_r,
            &ClientRequest::StartTurn {
                system: pp2_sys,
                history: Vec::new(),
                user: pp2_user,
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 8,
                temperature: Some(0.0),
                return_token_trace: true,
                include_logprobs: true,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            },
            None::<fn()>,
        );
        send_close(&mut pp2_stream);
        tr
    });

    // Wait until the TG stream emits its first chunk (so it is in ReadyToDecode), then release
    // both multi-chunk PP requests simultaneously to overlap PP+TG under LoraV2.
    let (_, tr_tg) = send_recv_turn(
        &mut tg_stream,
        &mut tg_r,
        &ClientRequest::StartTurn {
            system: tg_sys,
            history: Vec::new(),
            user: tg_user,
            tools: Vec::new(),
            effort: "off".to_owned(),
            max_tokens: 64,
            temperature: Some(0.0),
            return_token_trace: true,
            include_logprobs: true,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        Some(move || {
            b_tg.wait();
        }),
    );
    send_close(&mut tg_stream);
    let tr_pp1 = h_pp1.join().unwrap();
    let tr_pp2 = h_pp2.join().unwrap();

    assert!(tr_tg.generated_ids.len() >= 16, "tg stream stopped too early: {}", tr_tg.generated_ids.len());
    assert_v2_trace_exact(&model, &adapter, &exp_tg, &tr_tg, "mixed_tg");
    assert_v2_trace_exact(&model, &adapter, &exp_pp1, &tr_pp1, "mixed_pp1");
    assert_v2_trace_exact(&model, &adapter, &exp_pp2, &tr_pp2, "mixed_pp2");
}

#[test]
fn backbone_lora_zero_parity_with_moe_active_experts_and_threshold() {
    use droska_infer::autograd::forward_multi_slot_with_backbone_lora_into;
    use droska_infer::model::{MoeRoutingConfig, SlotForwardItem};

    let dir = common::TestTempDir::new("opd_serve_moe_routing_parity");
    build_synth_model(&dir, 32, &[], None);
    let model = Qwen4Model::load(&dir).unwrap();
    let adapter = Qwen4BackboneLora::new(
        &model,
        BackboneLoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 7,
            include_routed_experts: false,
        },
    );
    let vocab = model.config.lm_head_vocab_size;
    let hidden = model.config.hidden_size;
    let tokens = [3u32, 7, 11, 15, 19];

    for routing in [
        MoeRoutingConfig {
            active_experts: Some(1),
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        MoeRoutingConfig {
            active_experts: None,
            expert_mass_threshold: Some(0.65),
            min_active_experts: Some(1),
        },
    ] {
        // Multi-slot logits parity vs base model.
        let mut base_c = model.new_cache_with_routing(routing).unwrap();
        let mut lora_c = model.new_cache_with_routing(routing).unwrap();
        let mut base_logits = vec![0.0_f32; tokens.len() * vocab];
        let mut lora_logits = vec![0.0_f32; tokens.len() * vocab];
        model.forward_logits_batch_into(&mut base_c, &tokens, &mut base_logits);
        let mut items = [SlotForwardItem {
            cache: &mut lora_c,
            tokens: &tokens,
            logits_start: 0,
        }];
        forward_multi_slot_with_backbone_lora_into(&model, &adapter, &mut items, &mut lora_logits);
        let max_logits_diff = base_logits
            .iter()
            .zip(&lora_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_logits_diff < 1e-4,
            "zero-LoRA multi-slot parity mismatch for {routing:?}: {max_logits_diff}"
        );

        // Hidden-at-positions parity vs base model.
        let positions = [1usize, 3, 4];
        let mut base_hc = model.new_cache_with_routing(routing).unwrap();
        let mut lora_hc = model.new_cache_with_routing(routing).unwrap();
        let mut base_h = vec![0.0_f32; positions.len() * hidden];
        let mut lora_h = vec![0.0_f32; positions.len() * hidden];
        model.forward_hidden_at_positions_into(&mut base_hc, &tokens, &positions, &mut base_h);
        forward_hidden_at_positions_with_backbone_lora_into(
            &model,
            &adapter,
            &mut lora_hc,
            &tokens,
            &positions,
            &mut lora_h,
        );
        let max_h_diff = base_h
            .iter()
            .zip(&lora_h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_h_diff < 1e-4,
            "zero-LoRA hidden_at_positions parity mismatch for {routing:?}: {max_h_diff}"
        );
    }
}
