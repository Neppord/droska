//! Microbenchmark comparing `W8R16` vs `FwhtW8Rc` (and `FwhtW8Rc + FWHT`) on Qwen4 shapes.

use std::time::Instant;

use droska_infer::ops::f32_to_bf16;
use droska_infer::pool;
use droska_infer::quant::{
    FwhtW8RcVnniBuf, LinearWeight, W8_BLOCK_BYTES, W8_GROUP, W8R16Buf,
    decode_fwht_w8_rc_col_scales, fwht_f32_batch, pad_fwht_w8_rc_row_scales, w8_row_bytes,
};

fn lcg_next(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn make_w8r16(rows: usize, cols: usize, seed: &mut u64) -> (LinearWeight, usize) {
    let rb = w8_row_bytes(cols);
    let ng = cols / W8_GROUP;
    let mut raw = vec![0u8; rows * rb];
    for r in 0..rows {
        for g in 0..ng {
            let off = r * rb + g * W8_BLOCK_BYTES;
            raw[off..off + 2].copy_from_slice(&f32_to_bf16(0.01).to_le_bytes());
            for j in 0..W8_GROUP {
                raw[off + 2 + j] = (((lcg_next(seed) * 127.0).round() as i32).clamp(-127, 127) as i8) as u8;
            }
        }
    }
    let buf = W8R16Buf::from_w8_g64(&raw, 1, rows, cols);
    let bytes = buf.byte_len();
    (LinearWeight::from_w8_r16(buf, rows, cols), bytes)
}

fn make_fwht_w8_rc(rows: usize, cols: usize, seed: &mut u64) -> (LinearWeight, usize) {
    let mut raw_i8 = vec![0u8; rows * cols];
    for v in &mut raw_i8 {
        *v = (((lcg_next(seed) * 127.0).round() as i32).clamp(-127, 127) as i8) as u8;
    }
    let mut rs_b = Vec::with_capacity(rows * 2);
    for _ in 0..rows {
        rs_b.extend_from_slice(&f32_to_bf16(0.01).to_le_bytes());
    }
    let mut cs_b = Vec::with_capacity(cols * 2);
    for _ in 0..cols {
        cs_b.extend_from_slice(&f32_to_bf16(1.0).to_le_bytes());
    }
    let rs = pad_fwht_w8_rc_row_scales(&rs_b, 1, rows);
    let cs = decode_fwht_w8_rc_col_scales(&cs_b, 1, cols);
    let buf = FwhtW8RcVnniBuf::from_i8(&raw_i8, 1, rows, cols);
    let bytes = buf.byte_len() + rs.len() * 4 + cs.len() * 4;
    (LinearWeight::from_fwht_w8_rc_vnni(buf, rs, cs, rows, cols), bytes)
}

fn bench_median_us(mut f: impl FnMut(), warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    eprintln!(
        "threads={} avx512_vnni={}",
        pool::num_threads(),
        droska_infer::quant::has_avx512_vnni()
    );
    let shapes = [
        (2048usize, 2048usize),
        (1024, 2048),
        (2048, 512),
        (248_320, 2048),
    ];
    let batches = [1usize, 32, 48];
    let mut seed = 0x1234_5678_9ABC_DEF0_u64;

    println!(
        "{:<14} {:>3} {:>10} {:>10} {:>10} {:>8} {:>9} {:>9} {:>9} {:>9}",
        "shape", "B", "r16_us", "rc_us", "rc+fw_us", "spd_rc", "r16_GB/s", "rc_GB/s", "r16_GF/s", "rc_GF/s"
    );
    for &(rows, cols) in &shapes {
        let (w_r16, bytes_r16) = make_w8r16(rows, cols, &mut seed);
        let (w_rc, bytes_rc) = make_fwht_w8_rc(rows, cols, &mut seed);
        let iters = if rows > 10_000 { 7 } else { 31 };
        let warmup = if rows > 10_000 { 2 } else { 5 };
        for &b in &batches {
            let x: Vec<f32> = (0..b * cols).map(|_| lcg_next(&mut seed)).collect();
            let mut x_rot = vec![0.0_f32; b * cols];
            let mut out = vec![0.0_f32; b * rows];
            let r16_us = bench_median_us(|| w_r16.matmat(&x, b, &mut out), warmup, iters);
            let rc_us = bench_median_us(|| w_rc.matmat(&x, b, &mut out), warmup, iters);
            let rc_fw_us = bench_median_us(
                || {
                    fwht_f32_batch(&x, cols, b, &mut x_rot);
                    w_rc.matmat(&x_rot, b, &mut out);
                },
                warmup,
                iters,
            );
            let flops = 2.0 * (rows as f64) * (cols as f64) * (b as f64);
            let r16_gbs = (bytes_r16 as f64) / (r16_us * 1e3);
            let rc_gbs = (bytes_rc as f64) / (rc_us * 1e3);
            let r16_gfs = flops / (r16_us * 1e3);
            let rc_gfs = flops / (rc_us * 1e3);
            println!(
                "[{rows:>6},{cols:>4}] {b:>3} {r16_us:>10.1} {rc_us:>10.1} {rc_fw_us:>10.1} {:>7.2}x {r16_gbs:>9.1} {rc_gbs:>9.1} {r16_gfs:>9.1} {rc_gfs:>9.1}",
                r16_us / rc_us
            );
        }
    }
}
