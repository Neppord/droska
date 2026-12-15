use rayon::prelude::*;

use crate::config::GateActivation;
use crate::safetensors::Bf16Tensor;

/// Decode a single IEEE-754 BF16 value stored as `u16` into `f32`.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Encode an `f32` value as IEEE-754 BF16 using round-to-nearest-even.
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    if v.is_nan() {
        return ((v.to_bits() >> 16) as u16) | 0x0040;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Decode a slice of little-endian BF16 bytes into `out`.
#[inline]
pub fn decode_bf16_slice(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), out.len() * 2);
    let (chunks, _) = bytes.as_chunks::<2>();
    for (src, dst) in chunks.iter().zip(out.iter_mut()) {
        *dst = bf16_to_f32(u16::from_le_bytes(*src));
    }
}

/// Dot product of a little-endian BF16 row with an `f32` vector.
#[inline]
pub fn dot_bf16_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len(), x.len() * 2);

    let mut acc = [0.0_f32; 8];
    let (row_chunks, row_rem) = row_bytes.as_chunks::<32>();
    let (x_chunks, x_rem) = x.as_chunks::<16>();

    for (wb, xv) in row_chunks.iter().zip(x_chunks.iter()) {
        for i in 0..8 {
            let w0 = bf16_to_f32(u16::from_le_bytes([wb[i * 2], wb[i * 2 + 1]]));
            let w1 = bf16_to_f32(u16::from_le_bytes([wb[16 + i * 2], wb[16 + i * 2 + 1]]));
            acc[i] = w0.mul_add(xv[i], acc[i]);
            acc[i] = w1.mul_add(xv[8 + i], acc[i]);
        }
    }

    let mut sum = acc.iter().sum::<f32>();
    let (rem_pairs, _) = row_rem.as_chunks::<2>();
    for (wb, &xv) in rem_pairs.iter().zip(x_rem.iter()) {
        let w = bf16_to_f32(u16::from_le_bytes(*wb));
        sum = w.mul_add(xv, sum);
    }
    sum
}

/// Matrix-vector multiply `out = W @ x` for row-major little-endian BF16 `W[rows, cols]`.
pub fn matvec_bf16_bytes(w_bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w_bytes.len(), rows * cols * 2);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);

    let row_bytes = cols * 2;
    if rows * cols >= 65_536 && rows >= 32 {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_rows = (rows / (n_threads * 4)).clamp(16, 512);
        out.par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_row = chunk_idx * chunk_rows;
                let w_start = start_row * row_bytes;
                for (local_row, dst) in out_chunk.iter_mut().enumerate() {
                    let off = w_start + local_row * row_bytes;
                    *dst = dot_bf16_f32(&w_bytes[off..off + row_bytes], x);
                }
            });
    } else {
        for (row_idx, dst) in out.iter_mut().enumerate() {
            let off = row_idx * row_bytes;
            *dst = dot_bf16_f32(&w_bytes[off..off + row_bytes], x);
        }
    }
}

/// Matrix-vector multiply `out = w @ x` for a 2D BF16 tensor.
pub fn matvec_bf16(w: &Bf16Tensor, x: &[f32], out: &mut [f32]) {
    assert_eq!(w.shape.len(), 2);
    matvec_bf16_bytes(w.bytes(), w.shape[0], w.shape[1], x, out);
}

/// Qwen4 1-centered RMSNorm: `out = norm(x) * (1.0 + weight)`, optionally grouped.
pub fn rmsnorm_one_centered(
    x: &[f32],
    weight: &[f32],
    group_size: Option<usize>,
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());
    let g = group_size.unwrap_or(x.len());
    assert!(g > 0 && x.len().is_multiple_of(g));

    for ((xc, wc), oc) in x
        .chunks_exact(g)
        .zip(weight.chunks_exact(g))
        .zip(out.chunks_exact_mut(g))
    {
        let mean_sq = xc.iter().map(|&v| v * v).sum::<f32>() / (g as f32);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        for i in 0..g {
            oc[i] = (xc[i] * inv_rms) * (1.0 + wc[i]);
        }
    }
}

/// Qwen4 gated RMSNorm used by Gated DeltaNet: `x = norm(x) * weight * act(gate)` (not 1-centered).
pub fn rmsnorm_gated_in_place(
    x: &mut [f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    act: GateActivation,
) {
    assert_eq!(x.len(), gate.len());
    assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = (mean_sq + eps).sqrt().recip();
    for i in 0..x.len() {
        let g = match act {
            GateActivation::Sigmoid => sigmoid(gate[i]),
            GateActivation::Silu => silu(gate[i]),
        };
        x[i] = (x[i] * inv_rms) * weight[i] * g;
    }
}

/// L2 normalization in place: `x /= sqrt(sum(x^2) + eps)`.
#[inline]
pub fn l2norm_in_place(x: &mut [f32], eps: f32) {
    let sum_sq = x.iter().map(|&v| v * v).sum::<f32>();
    let inv = (sum_sq + eps).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn softmax_in_place(x: &mut [f32]) {
    let max_val = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv = sum.recip();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Precompute RoPE inverse frequencies for `rotary_dim`.
pub fn compute_rope_inv_freq(rotary_dim: usize, rope_theta: f64) -> Vec<f32> {
    assert!(rotary_dim.is_multiple_of(2));
    (0..rotary_dim / 2)
        .map(|i| (1.0 / rope_theta.powf((2 * i) as f64 / rotary_dim as f64)) as f32)
        .collect()
}

/// Compute RoPE `(cos, sin)` tables of length `inv_freq.len()` for sequence position `pos`.
#[inline]
pub fn compute_rope_cos_sin(pos: usize, inv_freq: &[f32], cos_out: &mut [f32], sin_out: &mut [f32]) {
    assert_eq!(inv_freq.len(), cos_out.len());
    assert_eq!(inv_freq.len(), sin_out.len());
    let p = pos as f32;
    for i in 0..inv_freq.len() {
        let (s, c) = (p * inv_freq[i]).sin_cos();
        sin_out[i] = s;
        cos_out[i] = c;
    }
}

/// Apply partial NeoX-style rotary embedding in place to the first `2 * cos.len()` elements of `vec`.
#[inline]
pub fn apply_partial_rope_in_place(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    assert_eq!(half, sin.len());
    assert!(vec.len() >= 2 * half);
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[half + i];
        vec[i] = x1 * cos[i] - x2 * sin[i];
        vec[half + i] = x2 * cos[i] + x1 * sin[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_rounding() {
        for &val in &[0.0_f32, -0.0, 1.0, -3.5, 0.125, 1024.0, -42.25] {
            assert_eq!(bf16_to_f32(f32_to_bf16(val)), val);
        }
        // Check nearest-even rounding on a fraction not exactly representable in bf16
        let pi = std::f32::consts::PI;
        let roundtrip = bf16_to_f32(f32_to_bf16(pi));
        assert!((roundtrip - pi).abs() < 0.02);
    }

    #[test]
    fn dot_and_matvec_seq_and_parallel() {
        // Sequential size with remainder past 16-element chunks (19 cols)
        let x: Vec<f32> = (0..19).map(|i| (i as f32 - 9.0) * 0.25).collect();
        let mut row_bytes = Vec::with_capacity(19 * 2);
        let mut expected = 0.0_f32;
        for (i, &xv) in x.iter().enumerate() {
            let w = bf16_to_f32(f32_to_bf16((i as f32) * 0.5 - 3.0));
            row_bytes.extend_from_slice(&f32_to_bf16(w).to_le_bytes());
            expected += w * xv;
        }
        let got = dot_bf16_f32(&row_bytes, &x);
        assert!((got - expected).abs() < 1e-4, "got={got} expected={expected}");

        // Parallel size (rows=96, cols=700 -> rows*cols=67_200 >= 65_536)
        let rows = 96;
        let cols = 700;
        let xv: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let mut w_bytes = Vec::with_capacity(rows * cols * 2);
        let mut exp_out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut sum = 0.0_f32;
            for (c, &xval) in xv.iter().enumerate() {
                let w = bf16_to_f32(f32_to_bf16((((r + c) % 17) as f32 - 8.0) * 0.05));
                w_bytes.extend_from_slice(&f32_to_bf16(w).to_le_bytes());
                sum += w * xval;
            }
            exp_out.push(sum);
        }
        let mut out = vec![0.0_f32; rows];
        matvec_bf16_bytes(&w_bytes, rows, cols, &xv, &mut out);
        for (r, (&o, &e)) in out.iter().zip(&exp_out).enumerate() {
            assert!((o - e).abs() < 1e-3, "row {r}: {o} != {e}");
        }
    }

    #[test]
    fn rmsnorm_one_centered_and_gated() {
        let x = [3.0_f32, 4.0, -3.0, -4.0];
        let w = [0.5_f32, -0.25, 0.0, 1.0];
        let mut out = [0.0_f32; 4];

        // Ungrouped: mean_sq = (9+16+9+16)/4 = 12.5
        rmsnorm_one_centered(&x, &w, None, 0.0, &mut out);
        let inv = (12.5_f32).sqrt().recip();
        assert!((out[0] - 3.0 * inv * 1.5).abs() < 1e-5);
        assert!((out[1] - 4.0 * inv * 0.75).abs() < 1e-5);

        // Grouped by 2: each group has mean_sq = 12.5 too, test asymmetric values
        let x2 = [3.0_f32, 3.0, 4.0, 4.0];
        rmsnorm_one_centered(&x2, &w, Some(2), 0.0, &mut out);
        assert!((out[0] - 1.5).abs() < 1e-5);
        assert!((out[2] - 1.0).abs() < 1e-5);

        // Gated RMSNorm is NOT 1-centered
        let mut gx = [2.0_f32, 2.0];
        let gate = [0.0_f32, 2.0];
        let gw = [1.5_f32, 0.5];
        rmsnorm_gated_in_place(&mut gx, &gate, &gw, 0.0, GateActivation::Sigmoid);
        assert!((gx[0] - 1.5 * 0.5).abs() < 1e-5);
        assert!((gx[1] - 0.5 * sigmoid(2.0)).abs() < 1e-5);

        let mut gx2 = [2.0_f32, 2.0];
        rmsnorm_gated_in_place(&mut gx2, &gate, &gw, 0.0, GateActivation::Silu);
        assert!((gx2[0]).abs() < 1e-6);
        assert!((gx2[1] - 0.5 * silu(2.0)).abs() < 1e-5);
    }

    #[test]
    fn l2norm_and_partial_rope() {
        let mut v = [3.0_f32, 4.0];
        l2norm_in_place(&mut v, 0.0);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);

        let inv_freq = compute_rope_inv_freq(4, 10000.0);
        let mut cos = [0.0_f32; 2];
        let mut sin = [0.0_f32; 2];
        compute_rope_cos_sin(3, &inv_freq, &mut cos, &mut sin);

        let mut q = [1.0_f32, 2.0, -0.5, 0.25, 7.0, 8.0, 9.0, 10.0];
        apply_partial_rope_in_place(&mut q, &cos, &sin);
        assert!((q[0] - (1.0 * cos[0] - (-0.5) * sin[0])).abs() < 1e-5);
        assert!((q[2] - ((-0.5) * cos[0] + 1.0 * sin[0])).abs() < 1e-5);
        // Untouched tail dims beyond rotary_dim = 4
        assert_eq!(&q[4..8], &[7.0, 8.0, 9.0, 10.0]);
    }
}
