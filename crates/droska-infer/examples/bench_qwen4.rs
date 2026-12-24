use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use droska_infer::model::{Qwen4Model, SlotForwardItem};
use droska_infer::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};

const DEFAULT_MODEL_DIR: &str = "/data/virvel_miniswe_lmhead/packed_s17_drop8_v64k_w8";
const REF_PREFILL_LEN: usize = 64;
const REF_DECODE_STEPS: usize = 8;

fn make_prompt_tokens(tokenizer: &Qwen4Tokenizer, target_len: usize) -> Vec<u32> {
    let base_prompt = concat!(
        "You are solving a Python coding task in a repository.\n",
        "Inspect solution.py, implement the requested function cleanly, ",
        "verify edge cases with doctests and boundary inputs, and summarize the change.\n",
        "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n",
        "    \"\"\"Check if in given list of numbers, are any two numbers closer to each other\n",
        "    than given threshold.\n",
        "    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n",
        "    False\n",
        "    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n",
        "    True\n",
        "    \"\"\"\n",
        "    if len(numbers) < 2:\n",
        "        return False\n",
        "    sorted_nums = sorted(numbers)\n",
        "    for i in range(len(sorted_nums) - 1):\n",
        "        if sorted_nums[i + 1] - sorted_nums[i] < threshold:\n",
        "            return True\n",
        "    return False\n\n",
    );
    let mut text = String::new();
    while text.len() < target_len * 8 {
        text.push_str(base_prompt);
    }
    let msgs = [ChatMessage::user(text)];
    let mut ids = tokenizer
        .encode_chat(&msgs, &[], false, ReasoningEffort::Off, true)
        .expect("encode prompt");
    ids.truncate(target_len);
    assert_eq!(ids.len(), target_len, "prompt shorter than target_len");
    ids
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
    let lse = (max_v as f64) + sum_exp.ln();
    logits.iter().map(|&v| (v as f64 - lse) as f32).collect()
}

fn kl_divergence(ref_logits: &[f32], cur_logits: &[f32]) -> f64 {
    let lp = log_softmax(ref_logits);
    let lq = log_softmax(cur_logits);
    let mut kl = 0.0_f64;
    for (&pr, &qr) in lp.iter().zip(&lq) {
        let p = (pr as f64).exp();
        if p > 0.0 {
            kl += p * ((pr - qr) as f64);
        }
    }
    kl
}

fn collect_ref_run(model: &Qwen4Model, prompt: &[u32]) -> (Vec<u32>, Vec<Vec<f32>>) {
    let vocab = model.config.lm_head_vocab_size;
    let mut cache = model.new_cache();
    let mut h_last = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut cache, &prompt[..REF_PREFILL_LEN], &mut h_last);
    let mut cur_logits = model.logits(&h_last);
    let mut all_logits = Vec::with_capacity(REF_DECODE_STEPS + 1);
    let mut chosen = Vec::with_capacity(REF_DECODE_STEPS);
    all_logits.push(cur_logits.clone());

    for _ in 0..REF_DECODE_STEPS {
        let local = argmax(&cur_logits) as u32;
        let global = model.map_local_to_global(local);
        chosen.push(global);
        cur_logits.resize(vocab, 0.0);
        model.forward_logits_into(&mut cache, global, &mut cur_logits);
        all_logits.push(cur_logits.clone());
    }
    (chosen, all_logits)
}

fn dump_ref(model: &Qwen4Model, prompt: &[u32], path: &str) {
    let (chosen, all_logits) = collect_ref_run(model, prompt);
    let vocab = model.config.lm_head_vocab_size;
    let mut w = BufWriter::new(File::create(path).expect("create ref file"));
    w.write_all(&(vocab as u64).to_le_bytes()).unwrap();
    w.write_all(&(chosen.len() as u64).to_le_bytes()).unwrap();
    for &id in &chosen {
        w.write_all(&id.to_le_bytes()).unwrap();
    }
    for row in &all_logits {
        for &v in row {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
    println!("saved ref logits: {path} (vocab={vocab}, steps={}, greedy={chosen:?})", chosen.len());
}

fn check_ref(model: &Qwen4Model, prompt: &[u32], path: &str) {
    let mut r = BufReader::new(File::open(path).expect("open ref file"));
    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8).unwrap();
    let ref_vocab = u64::from_le_bytes(buf8) as usize;
    r.read_exact(&mut buf8).unwrap();
    let n_steps = u64::from_le_bytes(buf8) as usize;
    assert_eq!(ref_vocab, model.config.lm_head_vocab_size);
    assert_eq!(n_steps, REF_DECODE_STEPS);

    let mut ref_ids = vec![0u32; n_steps];
    let mut buf4 = [0u8; 4];
    for id in &mut ref_ids {
        r.read_exact(&mut buf4).unwrap();
        *id = u32::from_le_bytes(buf4);
    }
    let mut ref_logits = vec![vec![0.0_f32; ref_vocab]; n_steps + 1];
    for row in &mut ref_logits {
        for v in row.iter_mut() {
            r.read_exact(&mut buf4).unwrap();
            *v = f32::from_le_bytes(buf4);
        }
    }

    // Teacher-forced logit comparison at exact same tokens + greedy rollout match check.
    let mut cache = model.new_cache();
    let mut h_last = vec![0.0_f32; model.config.hidden_size];
    model.prefill_tokens_into(&mut cache, &prompt[..REF_PREFILL_LEN], &mut h_last);
    let mut cur = model.logits(&h_last);

    let mut max_abs_diff = 0.0_f32;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut top1_agree = 0usize;
    for step in 0..=n_steps {
        let diff = ref_logits[step]
            .iter()
            .zip(&cur)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        max_abs_diff = max_abs_diff.max(diff);
        let kl = kl_divergence(&ref_logits[step], &cur);
        sum_kl += kl;
        max_kl = max_kl.max(kl);
        if argmax(&ref_logits[step]) == argmax(&cur) {
            top1_agree += 1;
        }
        if step < n_steps {
            cur.resize(ref_vocab, 0.0);
            model.forward_logits_into(&mut cache, ref_ids[step], &mut cur);
        }
    }
    let mean_kl = sum_kl / ((n_steps + 1) as f64);

    let (got_ids, _) = collect_ref_run(model, prompt);
    let greedy_match = ref_ids
        .iter()
        .zip(&got_ids)
        .filter(|(a, b)| a == b)
        .count();

    println!(
        "PARITY: max_abs_diff={max_abs_diff:.5} mean_kl={mean_kl:.6} max_kl={max_kl:.6} top1_agree={top1_agree}/{} greedy_match={greedy_match}/{n_steps}",
        n_steps + 1
    );
    println!("  ref_ids={ref_ids:?}");
    println!("  got_ids={got_ids:?}");
}

fn bench_mode(model: &Qwen4Model, prompt: &[u32], mode: &str) {
    let vocab = model.config.lm_head_vocab_size;
    let hidden = model.config.hidden_size;
    let run_all = mode == "all" || mode == "baseline";

    // Warmup
    {
        let mut c = model.new_cache();
        let mut h = vec![0.0_f32; hidden];
        model.prefill_tokens_into(&mut c, &prompt[..64], &mut h);
        let mut l = vec![0.0_f32; vocab];
        model.forward_logits_into(&mut c, prompt[64], &mut l);
    }

    if run_all || mode == "pp1" || mode == "tg1" {
        let mut cache1 = model.new_cache();
        let mut h1 = vec![0.0_f32; hidden];
        let t0 = Instant::now();
        model.prefill_tokens_into(&mut cache1, &prompt[..512], &mut h1);
        let dt_pp1 = t0.elapsed().as_secs_f64();
        let pp1_tps = 512.0 / dt_pp1;
        let pp1_gbs = pp1_tps * (9.94 / 256.0);
        if run_all || mode == "pp1" {
            println!("  1-slot PP  (512 tok):     {dt_pp1:6.3} s | {pp1_tps:6.2} tok/s | ~{pp1_gbs:5.1} GB/s eff");
        }
        if run_all || mode == "tg1" {
            let mut logits1 = model.logits(&h1);
            let n_tok = if mode == "tg1" { 64 } else { 32 };
            let t0 = Instant::now();
            for _ in 0..n_tok {
                let local = argmax(&logits1) as u32;
                let global = model.map_local_to_global(local);
                model.forward_logits_into(&mut cache1, global, &mut logits1);
            }
            let dt_tg1 = t0.elapsed().as_secs_f64();
            let tg1_tps = (n_tok as f64) / dt_tg1;
            let tg1_gbs = tg1_tps * 2.769;
            println!("  1-slot TG  ({n_tok:2} tok):      {dt_tg1:6.3} s | {tg1_tps:6.2} tok/s | ~{tg1_gbs:5.1} GB/s eff");
        }
    }

    if run_all || mode == "pp4" || mode == "tg4" || mode == "pld" {
        let mut caches: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut scratch = model.new_multi_slot_scratch(256);
        let mut out_logits = vec![0.0_f32; 4 * vocab];
        let mut dummy_logits = Vec::new();
        let pp_steps = if mode == "pp4" { 512 } else { 256 };
        let t0 = Instant::now();
        for off in (0..pp_steps).step_by(64) {
            let is_final = off + 64 == pp_steps;
            let ls = if is_final { 63 } else { 64 };
            let out_slice = if is_final {
                &mut out_logits[..]
            } else {
                &mut dummy_logits[..]
            };
            let p_off = off % 256;
            let mut s_iter = caches.iter_mut();
            let c0 = s_iter.next().unwrap();
            let c1 = s_iter.next().unwrap();
            let c2 = s_iter.next().unwrap();
            let c3 = s_iter.next().unwrap();
            let mut items = [
                SlotForwardItem { cache: c0, tokens: &prompt[p_off..p_off + 64], logits_start: ls },
                SlotForwardItem { cache: c1, tokens: &prompt[p_off + 64..p_off + 128], logits_start: ls },
                SlotForwardItem { cache: c2, tokens: &prompt[p_off + 128..p_off + 192], logits_start: ls },
                SlotForwardItem { cache: c3, tokens: &prompt[p_off + 192..p_off + 256], logits_start: ls },
            ];
            model.forward_multi_slot_into(&mut items, &mut scratch, out_slice);
        }
        let dt_pp4 = t0.elapsed().as_secs_f64();
        let pp4_tot = (pp_steps * 4) as f64;
        let pp4_tps = pp4_tot / dt_pp4;
        let pp4_gbs = pp4_tps * (9.94 / 256.0);
        if run_all || mode == "pp4" {
            println!("  4-slot PP  (4x{pp_steps}={:4}):  {dt_pp4:6.3} s | {pp4_tps:6.2} tok/s | ~{pp4_gbs:5.1} GB/s eff", pp_steps * 4);
        }

        let mut last_toks = [
            model.map_local_to_global(argmax(&out_logits[0..vocab]) as u32),
            model.map_local_to_global(argmax(&out_logits[vocab..2 * vocab]) as u32),
            model.map_local_to_global(argmax(&out_logits[2 * vocab..3 * vocab]) as u32),
            model.map_local_to_global(argmax(&out_logits[3 * vocab..4 * vocab]) as u32),
        ];

        if run_all || mode == "tg4" {
            let n_steps = if mode == "tg4" { 48 } else { 24 };
            let t0 = Instant::now();
            for _ in 0..n_steps {
                let mut s_iter = caches.iter_mut();
                let c0 = s_iter.next().unwrap();
                let c1 = s_iter.next().unwrap();
                let c2 = s_iter.next().unwrap();
                let c3 = s_iter.next().unwrap();
                let mut items = [
                    SlotForwardItem { cache: c0, tokens: std::slice::from_ref(&last_toks[0]), logits_start: 0 },
                    SlotForwardItem { cache: c1, tokens: std::slice::from_ref(&last_toks[1]), logits_start: 0 },
                    SlotForwardItem { cache: c2, tokens: std::slice::from_ref(&last_toks[2]), logits_start: 0 },
                    SlotForwardItem { cache: c3, tokens: std::slice::from_ref(&last_toks[3]), logits_start: 0 },
                ];
                model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits);
                for s in 0..4 {
                    last_toks[s] = model.map_local_to_global(argmax(&out_logits[s * vocab..(s + 1) * vocab]) as u32);
                }
            }
            let dt_tg4_b4 = t0.elapsed().as_secs_f64();
            let tg4_b4_tps = ((n_steps * 4) as f64) / dt_tg4_b4;
            let tg4_b4_gbs = ((n_steps as f64) * 5.151) / dt_tg4_b4;
            println!("  4-slot TG  (B=4,{:3} tok): {dt_tg4_b4:6.3} s | {tg4_b4_tps:6.2} tok/s ({:.2}/slot) | ~{tg4_b4_gbs:5.1} GB/s eff", n_steps * 4, tg4_b4_tps / 4.0);
        }

        if run_all || mode == "pld" {
            let n_steps = if mode == "pld" { 32 } else { 16 };
            let mut out_b12 = vec![0.0_f32; 12 * vocab];
            let tok_seqs = [
                [last_toks[0], prompt[10], prompt[11]],
                [last_toks[1], prompt[20], prompt[21]],
                [last_toks[2], prompt[30], prompt[31]],
                [last_toks[3], prompt[40], prompt[41]],
            ];
            let t0 = Instant::now();
            for _ in 0..n_steps {
                let mut s_iter = caches.iter_mut();
                let c0 = s_iter.next().unwrap();
                let c1 = s_iter.next().unwrap();
                let c2 = s_iter.next().unwrap();
                let c3 = s_iter.next().unwrap();
                let mut items = [
                    SlotForwardItem { cache: c0, tokens: &tok_seqs[0], logits_start: 0 },
                    SlotForwardItem { cache: c1, tokens: &tok_seqs[1], logits_start: 0 },
                    SlotForwardItem { cache: c2, tokens: &tok_seqs[2], logits_start: 0 },
                    SlotForwardItem { cache: c3, tokens: &tok_seqs[3], logits_start: 0 },
                ];
                model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_b12);
            }
            let dt_tg4_b12 = t0.elapsed().as_secs_f64();
            let tg4_b12_tps = ((n_steps * 12) as f64) / dt_tg4_b12;
            let tg4_b12_gbs = ((n_steps as f64) * 8.304) / dt_tg4_b12;
            println!("  4-slot PLD (B=12,{:3} tok):{dt_tg4_b12:6.3} s | {tg4_b12_tps:6.2} tok/s ({:.2}/slot) | ~{tg4_b12_gbs:5.1} GB/s eff", n_steps * 12, tg4_b12_tps / 4.0);
        }
    }
}

fn bench32(model: &Qwen4Model, prompt: &[u32]) {
    const N_SLOTS: usize = 32;
    const CTX_LEN: usize = 1024;
    const CHUNK: usize = 256;

    let vocab = model.config.lm_head_vocab_size;
    let mut caches: Vec<_> = (0..N_SLOTS).map(|_| model.new_cache()).collect();
    let mut scratch = model.new_multi_slot_scratch(CHUNK);
    let mut out_logits = vec![0.0_f32; vocab];
    let mut empty_logits = Vec::new();
    let mut last_toks = [0u32; N_SLOTS];

    let t0 = Instant::now();
    for (si, cache) in caches.iter_mut().enumerate() {
        for off in (0..CTX_LEN).step_by(CHUNK) {
            let p_off = (si * 13 + off) % (prompt.len() - CHUNK + 1);
            let chunk = &prompt[p_off..p_off + CHUNK];
            let is_final = off + CHUNK == CTX_LEN;
            let mut items = [SlotForwardItem {
                cache,
                tokens: chunk,
                logits_start: if is_final { CHUNK - 1 } else { CHUNK },
            }];
            if is_final {
                model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits);
                last_toks[si] = model.map_local_to_global(argmax(&out_logits) as u32);
            } else {
                model.forward_multi_slot_into(&mut items, &mut scratch, &mut empty_logits);
            }
        }
    }
    let dt_pp32 = t0.elapsed().as_secs_f64();
    let pp32_tok = (N_SLOTS * CTX_LEN) as f64;
    let pp32_tps = pp32_tok / dt_pp32;
    let pp32_gbs = pp32_tps * (9.94 / 256.0);
    println!("  32-slot PP  (32x1024=32768): {dt_pp32:6.3} s | {pp32_tps:6.2} tok/s | ~{pp32_gbs:5.1} GB/s eff");

    // 32-slot TG (B=32, 16 steps = 512 tok)
    let tg_steps = 16usize;
    let mut out_b32 = vec![0.0_f32; N_SLOTS * vocab];
    let t0 = Instant::now();
    for _ in 0..tg_steps {
        let mut items: Vec<SlotForwardItem<'_>> = caches
            .iter_mut()
            .zip(last_toks.iter())
            .map(|(cache, tok)| SlotForwardItem {
                cache,
                tokens: std::slice::from_ref(tok),
                logits_start: 0,
            })
            .collect();
        model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_b32);
        for si in 0..N_SLOTS {
            last_toks[si] = model.map_local_to_global(argmax(&out_b32[si * vocab..(si + 1) * vocab]) as u32);
        }
    }
    let dt_tg32 = t0.elapsed().as_secs_f64();
    let tg32_tok = (tg_steps * N_SLOTS) as f64;
    let tg32_tps = tg32_tok / dt_tg32;
    println!("  32-slot TG  (B=32, 512 tok): {dt_tg32:6.3} s | {tg32_tps:6.2} tok/s ({:.2}/slot)", tg32_tps / N_SLOTS as f64);

    // 32-slot PLD (B=96, 12 steps = 1152 tok)
    let pld_steps = 12usize;
    let mut out_b96 = vec![0.0_f32; N_SLOTS * 3 * vocab];
    let tok_seqs: Vec<[u32; 3]> = (0..N_SLOTS)
        .map(|si| {
            let p_idx = (si * 17) % (prompt.len() - 2);
            [last_toks[si], prompt[p_idx], prompt[p_idx + 1]]
        })
        .collect();
    let t0 = Instant::now();
    for _ in 0..pld_steps {
        let mut items: Vec<SlotForwardItem<'_>> = caches
            .iter_mut()
            .zip(tok_seqs.iter())
            .map(|(cache, seq)| SlotForwardItem {
                cache,
                tokens: seq.as_slice(),
                logits_start: 0,
            })
            .collect();
        model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_b96);
    }
    let dt_pld32 = t0.elapsed().as_secs_f64();
    let pld32_tok = (pld_steps * N_SLOTS * 3) as f64;
    let pld32_tps = pld32_tok / dt_pld32;
    println!("  32-slot PLD (B=96,1152 tok): {dt_pld32:6.3} s | {pld32_tps:6.2} tok/s ({:.2}/slot)", pld32_tps / N_SLOTS as f64);
}

fn read_rss_gib() -> f64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<f64>()
        {
            return kb / (1024.0 * 1024.0);
        }
    }
    0.0
}

fn bench_sweep(model: &Qwen4Model, prompt: &[u32]) {
    const SLOT_COUNTS: &[usize] = &[1, 2, 4, 8, 16, 32, 48, 64];
    const CTX_LEN: usize = 128;
    const MAX_BATCH: usize = 256;

    let vocab = model.config.lm_head_vocab_size;
    let mut caches = Vec::with_capacity(64);
    let mut last_toks = Vec::with_capacity(64);
    let mut scratch = model.new_multi_slot_scratch(MAX_BATCH);
    let mut out_logits = vec![0.0_f32; MAX_BATCH * vocab];

    println!("  slots |   TG agg |  TG/slot | PLD3 agg | PLD3/slot |   VmRSS");
    println!("  ------|----------|----------|----------|-----------|--------");

    for &n_slots in SLOT_COUNTS {
        while caches.len() < n_slots {
            let si = caches.len();
            let mut cache = model.new_cache();
            let p_off = (si * 13) % (prompt.len() - CTX_LEN + 1);
            let chunk = &prompt[p_off..p_off + CTX_LEN];
            let mut items = [SlotForwardItem {
                cache: &mut cache,
                tokens: chunk,
                logits_start: CTX_LEN - 1,
            }];
            model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits[..vocab]);
            let tok = model.map_local_to_global(argmax(&out_logits[..vocab]) as u32);
            caches.push(cache);
            last_toks.push(tok);
        }

        let tg_steps = if n_slots <= 4 { 16 } else { 8 };
        let t0 = Instant::now();
        for _ in 0..tg_steps {
            let mut items: Vec<SlotForwardItem<'_>> = caches
                .iter_mut()
                .zip(last_toks.iter())
                .map(|(cache, tok)| SlotForwardItem {
                    cache,
                    tokens: std::slice::from_ref(tok),
                    logits_start: 0,
                })
                .collect();
            model.forward_multi_slot_into(
                &mut items,
                &mut scratch,
                &mut out_logits[..n_slots * vocab],
            );
            for (si, last_tok) in last_toks.iter_mut().enumerate() {
                *last_tok = model.map_local_to_global(
                    argmax(&out_logits[si * vocab..(si + 1) * vocab]) as u32,
                );
            }
        }
        let dt_tg = t0.elapsed().as_secs_f64();
        let tg_tps = ((tg_steps * n_slots) as f64) / dt_tg;

        let pld_steps = if n_slots <= 4 { 12 } else { 6 };
        let tok_seqs: Vec<[u32; 3]> = (0..n_slots)
            .map(|si| {
                let p_idx = (si * 17) % (prompt.len() - 2);
                [last_toks[si], prompt[p_idx], prompt[p_idx + 1]]
            })
            .collect();
        let t0 = Instant::now();
        for _ in 0..pld_steps {
            let mut items: Vec<SlotForwardItem<'_>> = caches
                .iter_mut()
                .zip(tok_seqs.iter())
                .map(|(cache, seq)| SlotForwardItem {
                    cache,
                    tokens: seq.as_slice(),
                    logits_start: 0,
                })
                .collect();
            model.forward_multi_slot_into(
                &mut items,
                &mut scratch,
                &mut out_logits[..n_slots * 3 * vocab],
            );
        }
        let dt_pld = t0.elapsed().as_secs_f64();
        let pld_tps = ((pld_steps * n_slots * 3) as f64) / dt_pld;
        let rss_gib = read_rss_gib();

        println!(
            "  {n_slots:5} | {tg_tps:8.2} | {:8.2} | {pld_tps:8.2} | {:9.2} | {rss_gib:5.1} G",
            tg_tps / n_slots as f64,
            pld_tps / n_slots as f64,
        );
    }
}

fn bench_sweep_tg(model: &Qwen4Model, prompt: &[u32]) {
    const SLOT_COUNTS: &[usize] = &[32, 48, 64, 96, 128];
    const CTX_LEN: usize = 128;
    const MAX_BATCH: usize = 256;
    const TG_STEPS: usize = 8;

    let vocab = model.config.lm_head_vocab_size;
    let mut caches = Vec::with_capacity(128);
    let mut last_toks = Vec::with_capacity(128);
    let mut scratch = model.new_multi_slot_scratch(MAX_BATCH);
    let mut out_logits = vec![0.0_f32; MAX_BATCH * vocab];

    println!("  slots |   TG agg |  TG/slot |  step ms |   VmRSS");
    println!("  ------|----------|----------|----------|--------");

    for &n_slots in SLOT_COUNTS {
        while caches.len() < n_slots {
            let si = caches.len();
            let mut cache = model.new_cache();
            let p_off = (si * 13) % (prompt.len() - CTX_LEN + 1);
            let chunk = &prompt[p_off..p_off + CTX_LEN];
            let mut items = [SlotForwardItem {
                cache: &mut cache,
                tokens: chunk,
                logits_start: CTX_LEN - 1,
            }];
            model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits[..vocab]);
            let tok = model.map_local_to_global(argmax(&out_logits[..vocab]) as u32);
            caches.push(cache);
            last_toks.push(tok);
        }

        let t0 = Instant::now();
        for _ in 0..TG_STEPS {
            let mut items: Vec<SlotForwardItem<'_>> = caches
                .iter_mut()
                .zip(last_toks.iter())
                .map(|(cache, tok)| SlotForwardItem {
                    cache,
                    tokens: std::slice::from_ref(tok),
                    logits_start: 0,
                })
                .collect();
            model.forward_multi_slot_into(
                &mut items,
                &mut scratch,
                &mut out_logits[..n_slots * vocab],
            );
            for (si, last_tok) in last_toks.iter_mut().enumerate() {
                *last_tok = model.map_local_to_global(
                    argmax(&out_logits[si * vocab..(si + 1) * vocab]) as u32,
                );
            }
        }
        let dt_tg = t0.elapsed().as_secs_f64();
        let tg_tps = ((TG_STEPS * n_slots) as f64) / dt_tg;
        let step_ms = (dt_tg * 1000.0) / (TG_STEPS as f64);
        let rss_gib = read_rss_gib();

        println!(
            "  {n_slots:5} | {tg_tps:8.2} | {:8.2} | {step_ms:8.1} | {rss_gib:5.1} G",
            tg_tps / n_slots as f64,
        );
    }
}

fn main() {
    droska_infer::pool::pin_current_to_core0();
    let args: Vec<String> = env::args().collect();
    let model_dir = args.get(1).map(String::as_str).unwrap_or(DEFAULT_MODEL_DIR);
    let mode = args.get(2).map(String::as_str).unwrap_or("all");

    let t0 = Instant::now();
    let tokenizer = Qwen4Tokenizer::load(Path::new(model_dir)).expect("load tokenizer");
    let model = Qwen4Model::load(Path::new(model_dir)).expect("load model");
    let load_s = t0.elapsed().as_secs_f64();
    println!("loaded {model_dir} in {load_s:.2}s");

    let prompt = make_prompt_tokens(&tokenizer, 512);
    match mode {
        "all" | "baseline" | "pp1" | "tg1" | "pp4" | "tg4" | "pld" => {
            println!("=== BENCH RESULTS ({mode}) ===");
            bench_mode(&model, &prompt, mode);
        }
        "bench32" => {
            println!("=== BENCH RESULTS (bench32) ===");
            bench32(&model, &prompt);
        }
        "sweep" => {
            println!("=== BENCH RESULTS (sweep) ===");
            bench_sweep(&model, &prompt);
        }
        "sweep-tg" => {
            println!("=== BENCH RESULTS (sweep-tg) ===");
            bench_sweep_tg(&model, &prompt);
        }
        "dump_ref" => {
            let path = args.get(3).expect("dump_ref requires <path>");
            dump_ref(&model, &prompt, path);
        }
        "check_ref" => {
            let path = args.get(3).expect("check_ref requires <path>");
            check_ref(&model, &prompt, path);
        }
        other => panic!("unknown mode: {other}"),
    }
}
