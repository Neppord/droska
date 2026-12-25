use std::cell::RefCell;
use std::sync::Arc;

use memmap2::{Advice, Mmap, MmapOptions};
use crate::pool;

use crate::error::InferError;
use crate::ops::{bf16_to_f32, matvec_bf16};
#[cfg(target_arch = "x86_64")]
use crate::ops::has_avx512_bf16;
use crate::safetensors::{Bf16Tensor, RawBytesTensor};

/// Weights per `fwht_reg_d4_g32` super-block.
pub const FWHT_REG_D4_SUPER_BLOCK: usize = 256;
/// Weights per `fwht_reg_d4_g32` sub-group (each sub-group has one 6-bit scale).
pub const FWHT_REG_D4_SUB_GROUP: usize = 32;
/// Packed byte length of one `fwht_reg_d4_g32` super-block: 2B BF16 super-scale + 6B sub-scales + 64B codes.
pub const FWHT_REG_D4_BLOCK_BYTES: usize = 72;
/// Weights per `fwht_w4_g64` symmetric int4 group.
pub const FWHT_W4_GROUP: usize = 64;
/// Packed byte length of one `fwht_w4_g64` group: 2B BF16 scale + 32B split-32 nibbles.
pub const FWHT_W4_BLOCK_BYTES: usize = 34;
/// Weights per `w8_g64` symmetric int8 group (unrotated).
pub const W8_GROUP: usize = 64;
/// Packed byte length of one `w8_g64` group: 2B BF16 scale + 64B signed int8 weights.
pub const W8_BLOCK_BYTES: usize = 66;
/// Packed byte length of one 32-row x 64-col `w8_r16` VNNI block:
/// 16 quads x 2 halves x 64B (2048B) + 32x BF16 scales (64B) = 2112B (33 exact 64B cache lines).
pub const W8R16_BLOCK_BYTES: usize = 2112;

const PAR_WORK_THRESHOLD: usize = 65_536;

#[inline]
fn par_chunk_rows(rows: usize) -> usize {
    let target = pool::num_threads() * 8;
    let raw = rows.div_ceil(target);
    (raw.div_ceil(4) * 4).clamp(4, 64)
}

/// Apply an exact orthonormal Fast Walsh-Hadamard transform in place over a power-of-2 slice.
pub fn fwht_f32_in_place(buf: &mut [f32]) {
    let n = buf.len();
    assert!(
        n > 0 && n.is_power_of_two(),
        "FWHT requires non-zero power-of-2 length, got {n}"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F and n is a power of 2 >= 16.
            unsafe { fwht_f32_in_place_avx512(buf) };
            return;
        }
    }
    fwht_f32_in_place_scalar(buf);
}

/// Compute the exact orthonormal Fast Walsh-Hadamard transform of `input` into `out`.
pub fn fwht_f32(input: &[f32], out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    out.copy_from_slice(input);
    fwht_f32_in_place(out);
}

fn fwht_f32_in_place_scalar(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = 2 * h;
        let mut base = 0usize;
        while base < n {
            for i in 0..h {
                let a = buf[base + i];
                let b = buf[base + i + h];
                buf[base + i] = a + b;
                buf[base + i + h] = a - b;
            }
            base += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fwht_f32_in_place_avx512(buf: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = buf.len();
    let mut h = 1usize;
    while h < 16 {
        let step = 2 * h;
        let mut base = 0usize;
        while base < n {
            for i in 0..h {
                let a = buf[base + i];
                let b = buf[base + i + h];
                buf[base + i] = a + b;
                buf[base + i + h] = a - b;
            }
            base += step;
        }
        h = step;
    }

    let ptr = buf.as_mut_ptr();
    while h < n {
        let step = 2 * h;
        let mut base = 0usize;
        while base < n {
            let mut i = 0usize;
            while i < h {
                unsafe {
                    let pa = ptr.add(base + i);
                    let pb = ptr.add(base + i + h);
                    let a = _mm512_loadu_ps(pa);
                    let b = _mm512_loadu_ps(pb);
                    _mm512_storeu_ps(pa, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(pb, _mm512_sub_ps(a, b));
                }
                i += 16;
            }
            base += step;
        }
        h = step;
    }

    let inv_sqrt = _mm512_set1_ps(1.0 / (n as f32).sqrt());
    let mut i = 0usize;
    while i < n {
        unsafe {
            let p = ptr.add(i);
            let v = _mm512_loadu_ps(p);
            _mm512_storeu_ps(p, _mm512_mul_ps(v, inv_sqrt));
        }
        i += 16;
    }
}

/// Expanded signed antipodal LUT for `fwht_reg_d4_k256_q4k_g32`.
///
/// Code `0..128` indexes `+c_i8[c]`; code `128..256` indexes `-c_i8[c - 128]`.
#[repr(C, align(64))]
pub struct FwhtRegD4Codebook {
    pub lut: [f32; 256 * 4],
    pub scale_over_63: f32,
}

impl FwhtRegD4Codebook {
    /// Expand a `[128, 4]` `i8` antipodal codebook and scalar quantization scale into a `256 x 4` `f32` LUT.
    pub fn from_i8(c_i8: &[i8], scale: f32) -> Result<Self, InferError> {
        if c_i8.len() != 128 * 4 {
            return Err(InferError::ShapeMismatch(format!(
                "fwht_reg_d4_k256 codebook expected {} i8 elements, got {}",
                128 * 4,
                c_i8.len()
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "fwht_reg_d4_k256 codebook_scale must be finite and positive, got {scale}"
            )));
        }
        let mut lut = [0.0_f32; 256 * 4];
        for c in 0..128 {
            for j in 0..4 {
                let v = c_i8[c * 4 + j] as f32;
                lut[c * 4 + j] = v;
                lut[(128 + c) * 4 + j] = -v;
            }
        }
        Ok(Self {
            lut,
            scale_over_63: scale / 63.0,
        })
    }
}

#[inline]
pub fn fwht_reg_d4_row_bytes(cols: usize) -> usize {
    assert!(
        cols > 0 && cols.is_multiple_of(FWHT_REG_D4_SUPER_BLOCK),
        "fwht_reg_d4_g32 cols must be a multiple of {FWHT_REG_D4_SUPER_BLOCK}, got {cols}"
    );
    (cols / FWHT_REG_D4_SUPER_BLOCK) * FWHT_REG_D4_BLOCK_BYTES
}

#[inline]
pub fn fwht_w4_row_bytes(cols: usize) -> usize {
    assert!(
        cols > 0 && cols.is_multiple_of(FWHT_W4_GROUP),
        "fwht_w4_g64 cols must be a multiple of {FWHT_W4_GROUP}, got {cols}"
    );
    (cols / FWHT_W4_GROUP) * FWHT_W4_BLOCK_BYTES
}

#[inline]
pub fn w8_row_bytes(cols: usize) -> usize {
    assert!(
        cols > 0 && cols.is_multiple_of(W8_GROUP),
        "w8_g64 cols must be a multiple of {W8_GROUP}, got {cols}"
    );
    (cols / W8_GROUP) * W8_BLOCK_BYTES
}

#[inline(always)]
fn dot_fwht_reg_d4_g32_row_scalar(row: &[u8], x_rot: &[f32], cb: &FwhtRegD4Codebook) -> f32 {
    let lut = &cb.lut;
    let n_sb = x_rot.len() / FWHT_REG_D4_SUPER_BLOCK;
    let mut row_acc = 0.0_f32;
    for sb in 0..n_sb {
        let b = &row[sb * FWHT_REG_D4_BLOCK_BYTES..(sb + 1) * FWHT_REG_D4_BLOCK_BYTES];
        let s_super = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sub_bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        let codes = &b[8..72];
        let x_sb = &x_rot[sb * FWHT_REG_D4_SUPER_BLOCK..(sb + 1) * FWHT_REG_D4_SUPER_BLOCK];

        let mut sb_acc = 0.0_f32;
        for sg in 0..8 {
            let q_sub = ((sub_bits >> (sg * 6)) & 0x3f) as f32;
            let sg_codes = &codes[sg * 8..(sg + 1) * 8];
            let x_sg = &x_sb[sg * FWHT_REG_D4_SUB_GROUP..(sg + 1) * FWHT_REG_D4_SUB_GROUP];
            let mut sg_acc = 0.0_f32;
            for (v, &code) in sg_codes.iter().enumerate() {
                let c_off = (code as usize) * 4;
                let x_off = v * 4;
                sg_acc += lut[c_off] * x_sg[x_off]
                    + lut[c_off + 1] * x_sg[x_off + 1]
                    + lut[c_off + 2] * x_sg[x_off + 2]
                    + lut[c_off + 3] * x_sg[x_off + 3];
            }
            sb_acc += q_sub * sg_acc;
        }
        row_acc += s_super * sb_acc;
    }
    row_acc * cb.scale_over_63
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fwht_reg_d4_g32_row_avx2(row: &[u8], x_rot: &[f32], cb: &FwhtRegD4Codebook) -> f32 {
    use std::arch::x86_64::*;

    let lut_ptr = cb.lut.as_ptr();
    let x_ptr = x_rot.as_ptr();
    let n_sb = x_rot.len() / FWHT_REG_D4_SUPER_BLOCK;
    let mut row_acc = 0.0_f32;
    for sb in 0..n_sb {
        let b = &row[sb * FWHT_REG_D4_BLOCK_BYTES..(sb + 1) * FWHT_REG_D4_BLOCK_BYTES];
        let s_super = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sub_bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        let codes = &b[8..72];
        let mut sb_acc = 0.0_f32;
        for sg in 0..8 {
            let q_sub = ((sub_bits >> (sg * 6)) & 0x3f) as f32;
            let base_c = sg * 8;
            let x_sg = unsafe { x_ptr.add(sb * FWHT_REG_D4_SUPER_BLOCK + sg * FWHT_REG_D4_SUB_GROUP) };
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for p in 0..2 {
                let off = p * 4;
                unsafe {
                    let c0 = _mm_load_ps(lut_ptr.add((codes[base_c + off] as usize) * 4));
                    let c1 = _mm_load_ps(lut_ptr.add((codes[base_c + off + 1] as usize) * 4));
                    let c2 = _mm_load_ps(lut_ptr.add((codes[base_c + off + 2] as usize) * 4));
                    let c3 = _mm_load_ps(lut_ptr.add((codes[base_c + off + 3] as usize) * 4));
                    let w01 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c0), c1);
                    let w23 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c2), c3);
                    acc0 = _mm256_fmadd_ps(w01, _mm256_loadu_ps(x_sg.add(off * 4)), acc0);
                    acc1 = _mm256_fmadd_ps(w23, _mm256_loadu_ps(x_sg.add((off + 2) * 4)), acc1);
                }
            }
            let sum8 = _mm256_add_ps(acc0, acc1);
            let sum4 = _mm_add_ps(
                _mm256_castps256_ps128(sum8),
                _mm256_extractf128_ps::<1>(sum8),
            );
            let shuf = _mm_movehdup_ps(sum4);
            let s2 = _mm_add_ps(sum4, shuf);
            let s1 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
            sb_acc += q_sub * _mm_cvtss_f32(s1);
        }
        row_acc += s_super * sb_acc;
    }
    row_acc * cb.scale_over_63
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_fwht_reg_d4_g32_row_avx512(
    row: &[u8],
    x_rot: &[f32],
    cb: &FwhtRegD4Codebook,
) -> f32 {
    use std::arch::x86_64::*;

    let lut_ptr = cb.lut.as_ptr();
    let x_ptr = x_rot.as_ptr();
    let n_sb = x_rot.len() / FWHT_REG_D4_SUPER_BLOCK;
    let mut row_acc = 0.0_f32;
    for sb in 0..n_sb {
        let b = &row[sb * FWHT_REG_D4_BLOCK_BYTES..(sb + 1) * FWHT_REG_D4_BLOCK_BYTES];
        let s_super = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sub_bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        let codes = &b[8..72];
        let mut sb_acc = _mm512_setzero_ps();
        for sg in 0..8 {
            let q_sub = ((sub_bits >> (sg * 6)) & 0x3f) as f32;
            let base_c = sg * 8;
            let x_sg = unsafe { x_ptr.add(sb * FWHT_REG_D4_SUPER_BLOCK + sg * FWHT_REG_D4_SUB_GROUP) };
            let mut w0 = _mm512_castps128_ps512(unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c] as usize) * 4))
            });
            w0 = _mm512_insertf32x4::<1>(w0, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 1] as usize) * 4))
            });
            w0 = _mm512_insertf32x4::<2>(w0, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 2] as usize) * 4))
            });
            w0 = _mm512_insertf32x4::<3>(w0, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 3] as usize) * 4))
            });

            let mut w1 = _mm512_castps128_ps512(unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 4] as usize) * 4))
            });
            w1 = _mm512_insertf32x4::<1>(w1, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 5] as usize) * 4))
            });
            w1 = _mm512_insertf32x4::<2>(w1, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 6] as usize) * 4))
            });
            w1 = _mm512_insertf32x4::<3>(w1, unsafe {
                _mm_load_ps(lut_ptr.add((codes[base_c + 7] as usize) * 4))
            });

            let sg0 = _mm512_mul_ps(w0, unsafe { _mm512_loadu_ps(x_sg) });
            let sg_vec = _mm512_fmadd_ps(w1, unsafe { _mm512_loadu_ps(x_sg.add(16)) }, sg0);
            sb_acc = _mm512_fmadd_ps(_mm512_set1_ps(q_sub), sg_vec, sb_acc);
        }
        row_acc += s_super * _mm512_reduce_add_ps(sb_acc);
    }
    row_acc * cb.scale_over_63
}

#[derive(Clone, Copy)]
enum RegD4Kernel {
    Avx512,
    Avx2,
    Scalar,
}

#[inline]
fn select_reg_d4_kernel() -> RegD4Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return RegD4Kernel::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return RegD4Kernel::Avx2;
        }
    }
    RegD4Kernel::Scalar
}

#[inline]
fn dot_fwht_reg_d4_g32_row(
    kernel: RegD4Kernel,
    row: &[u8],
    x_rot: &[f32],
    cb: &FwhtRegD4Codebook,
) -> f32 {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        RegD4Kernel::Avx512 => unsafe { dot_fwht_reg_d4_g32_row_avx512(row, x_rot, cb) },
        #[cfg(target_arch = "x86_64")]
        RegD4Kernel::Avx2 => unsafe { dot_fwht_reg_d4_g32_row_avx2(row, x_rot, cb) },
        _ => dot_fwht_reg_d4_g32_row_scalar(row, x_rot, cb),
    }
}

/// Matrix-vector product `out = W_rot @ x_rot` for `fwht_reg_d4_g32` weights (single-threaded).
pub fn matvec_fwht_reg_d4_g32_seq(
    data: &[u8],
    rows: usize,
    cols: usize,
    cb: &FwhtRegD4Codebook,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = fwht_reg_d4_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    let kernel = select_reg_d4_kernel();
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_fwht_reg_d4_g32_row(kernel, &data[r * rb..(r + 1) * rb], x_rot, cb);
    }
}

/// Matrix-vector product `out = W_rot @ x_rot` for `fwht_reg_d4_g32` weights (Rayon-parallel for large matrices).
pub fn matvec_fwht_reg_d4_g32(
    data: &[u8],
    rows: usize,
    cols: usize,
    cb: &FwhtRegD4Codebook,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = fwht_reg_d4_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    if rows * cols < PAR_WORK_THRESHOLD {
        matvec_fwht_reg_d4_g32_seq(data, rows, cols, cb, x_rot, out);
        return;
    }
    let kernel = select_reg_d4_kernel();
    let chunk_rows = par_chunk_rows(rows);
    pool::par_chunks_mut(out, chunk_rows, |ci, chunk| {
        let row_start = ci * chunk_rows;
        for (i, o) in chunk.iter_mut().enumerate() {
            let r = row_start + i;
            *o = dot_fwht_reg_d4_g32_row(kernel, &data[r * rb..(r + 1) * rb], x_rot, cb);
        }
    });
}

#[inline(always)]
fn dot_fwht_w4_g64_row_scalar(row: &[u8], x_rot: &[f32]) -> f32 {
    let n_groups = x_rot.len() / FWHT_W4_GROUP;
    let mut acc = 0.0_f32;
    for g in 0..n_groups {
        let b = &row[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        let scale = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let nibbles = &b[2..34];
        let xg = &x_rot[g * FWHT_W4_GROUP..(g + 1) * FWHT_W4_GROUP];
        let mut g_acc = 0.0_f32;
        for j in 0..32 {
            let byte = nibbles[j];
            let lo = ((byte & 0x0f) as i32) - 8;
            let hi = ((byte >> 4) as i32) - 8;
            g_acc += (lo as f32) * xg[j] + (hi as f32) * xg[j + 32];
        }
        acc += scale * g_acc;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fwht_w4_g64_row_avx2(row: &[u8], x_rot: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_groups = x_rot.len() / FWHT_W4_GROUP;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let bias8 = _mm256_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();
    let x_ptr = x_rot.as_ptr();
    for g in 0..n_groups {
        let b = &row[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        let scale = _mm256_set1_ps(bf16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let packed = unsafe { _mm256_loadu_si256(b[2..34].as_ptr() as *const __m256i) };
        let lo_i8 = _mm256_sub_epi8(_mm256_and_si256(packed, mask_lo), bias8);
        let hi_i8 = _mm256_sub_epi8(
            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo),
            bias8,
        );

        let lo0 = _mm256_castsi256_si128(lo_i8);
        let lo1 = _mm256_extracti128_si256::<1>(lo_i8);
        let hi0 = _mm256_castsi256_si128(hi_i8);
        let hi1 = _mm256_extracti128_si256::<1>(hi_i8);

        let xg = unsafe { x_ptr.add(g * FWHT_W4_GROUP) };
        let mut g_acc = _mm256_setzero_ps();
        unsafe {
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),
                _mm256_loadu_ps(xg),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo0))),
                _mm256_loadu_ps(xg.add(8)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)),
                _mm256_loadu_ps(xg.add(16)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo1))),
                _mm256_loadu_ps(xg.add(24)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),
                _mm256_loadu_ps(xg.add(32)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi0))),
                _mm256_loadu_ps(xg.add(40)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)),
                _mm256_loadu_ps(xg.add(48)),
                g_acc,
            );
            g_acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi1))),
                _mm256_loadu_ps(xg.add(56)),
                g_acc,
            );
        }
        acc = _mm256_fmadd_ps(scale, g_acc, acc);
    }
    let sum4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s2 = _mm_add_ps(sum4, _mm_movehdup_ps(sum4));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2")]
unsafe fn dot_fwht_w4_g64_row_avx512(row: &[u8], x_rot: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_groups = x_rot.len() / FWHT_W4_GROUP;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let bias8 = _mm256_set1_epi8(8);
    let mut acc = _mm512_setzero_ps();
    let x_ptr = x_rot.as_ptr();
    for g in 0..n_groups {
        let b = &row[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        let scale = _mm512_set1_ps(bf16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let packed = unsafe { _mm256_loadu_si256(b[2..34].as_ptr() as *const __m256i) };
        let lo_i8 = _mm256_sub_epi8(_mm256_and_si256(packed, mask_lo), bias8);
        let hi_i8 = _mm256_sub_epi8(
            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo),
            bias8,
        );
        let xg = unsafe { x_ptr.add(g * FWHT_W4_GROUP) };
        let d0 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo_i8))),
            unsafe { _mm512_loadu_ps(xg) },
        );
        let d1 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(lo_i8))),
            unsafe { _mm512_loadu_ps(xg.add(16)) },
            d0,
        );
        let d2 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi_i8))),
            unsafe { _mm512_loadu_ps(xg.add(32)) },
            d1,
        );
        let d3 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(hi_i8))),
            unsafe { _mm512_loadu_ps(xg.add(48)) },
            d2,
        );
        acc = _mm512_fmadd_ps(scale, d3, acc);
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2")]
unsafe fn dot_fwht_w4_g64_4rows_avx512(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_rot: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let n_groups = x_rot.len() / FWHT_W4_GROUP;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let bias8 = _mm256_set1_epi8(8);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let x_ptr = x_rot.as_ptr();
    let rows = [r0, r1, r2, r3];

    for g in 0..n_groups {
        let xg = unsafe { x_ptr.add(g * FWHT_W4_GROUP) };
        let x0 = unsafe { _mm512_loadu_ps(xg) };
        let x1 = unsafe { _mm512_loadu_ps(xg.add(16)) };
        let x2 = unsafe { _mm512_loadu_ps(xg.add(32)) };
        let x3 = unsafe { _mm512_loadu_ps(xg.add(48)) };
        let g_off = g * FWHT_W4_BLOCK_BYTES;

        macro_rules! step_row {
            ($row:expr, $acc:ident) => {{
                let b = &$row[g_off..g_off + FWHT_W4_BLOCK_BYTES];
                let scale = _mm512_set1_ps(bf16_to_f32(u16::from_le_bytes([b[0], b[1]])));
                let packed = unsafe { _mm256_loadu_si256(b[2..34].as_ptr() as *const __m256i) };
                let lo_i8 = _mm256_sub_epi8(_mm256_and_si256(packed, mask_lo), bias8);
                let hi_i8 = _mm256_sub_epi8(
                    _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo),
                    bias8,
                );
                let d0 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo_i8))),
                    x0,
                );
                let d1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(lo_i8))),
                    x1,
                    d0,
                );
                let d2 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi_i8))),
                    x2,
                    d1,
                );
                let d3 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(hi_i8))),
                    x3,
                    d2,
                );
                $acc = _mm512_fmadd_ps(scale, d3, $acc);
            }};
        }

        step_row!(rows[0], acc0);
        step_row!(rows[1], acc1);
        step_row!(rows[2], acc2);
        step_row!(rows[3], acc3);
    }

    [
        _mm512_reduce_add_ps(acc0),
        _mm512_reduce_add_ps(acc1),
        _mm512_reduce_add_ps(acc2),
        _mm512_reduce_add_ps(acc3),
    ]
}

#[derive(Clone, Copy)]
enum W4Kernel {
    Avx512,
    Avx2,
    Scalar,
}

#[inline]
fn select_w4_kernel() -> W4Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return W4Kernel::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return W4Kernel::Avx2;
        }
    }
    W4Kernel::Scalar
}

fn matvec_fwht_w4_g64_rows(
    kernel: W4Kernel,
    data: &[u8],
    rb: usize,
    row_start: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        W4Kernel::Avx512 => {
            let mut i = 0usize;
            while i + 4 <= out.len() {
                let r = row_start + i;
                let vals = unsafe {
                    dot_fwht_w4_g64_4rows_avx512(
                        &data[r * rb..(r + 1) * rb],
                        &data[(r + 1) * rb..(r + 2) * rb],
                        &data[(r + 2) * rb..(r + 3) * rb],
                        &data[(r + 3) * rb..(r + 4) * rb],
                        x_rot,
                    )
                };
                out[i..i + 4].copy_from_slice(&vals);
                i += 4;
            }
            while i < out.len() {
                let r = row_start + i;
                out[i] = unsafe { dot_fwht_w4_g64_row_avx512(&data[r * rb..(r + 1) * rb], x_rot) };
                i += 1;
            }
        }
        #[cfg(target_arch = "x86_64")]
        W4Kernel::Avx2 => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = row_start + i;
                *o = unsafe { dot_fwht_w4_g64_row_avx2(&data[r * rb..(r + 1) * rb], x_rot) };
            }
        }
        _ => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = row_start + i;
                *o = dot_fwht_w4_g64_row_scalar(&data[r * rb..(r + 1) * rb], x_rot);
            }
        }
    }
}

/// Matrix-vector product `out = W_rot @ x_rot` for `fwht_w4_g64` weights (single-threaded).
pub fn matvec_fwht_w4_g64_seq(
    data: &[u8],
    rows: usize,
    cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = fwht_w4_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    let kernel = select_w4_kernel();
    matvec_fwht_w4_g64_rows(kernel, data, rb, 0, x_rot, out);
}

/// Matrix-vector product `out = W_rot @ x_rot` for `fwht_w4_g64` weights (Rayon-parallel for large matrices).
pub fn matvec_fwht_w4_g64(
    data: &[u8],
    rows: usize,
    cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = fwht_w4_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    if rows * cols < PAR_WORK_THRESHOLD {
        matvec_fwht_w4_g64_seq(data, rows, cols, x_rot, out);
        return;
    }
    let kernel = select_w4_kernel();
    let chunk_rows = par_chunk_rows(rows);
    pool::par_chunks_mut(out, chunk_rows, |ci, chunk| {
        matvec_fwht_w4_g64_rows(kernel, data, rb, ci * chunk_rows, x_rot, chunk);
    });
}

fn dot_w8_g64_row_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_groups = x.len() / W8_GROUP;
    let mut total = 0.0_f32;
    for g in 0..n_groups {
        let blk = &row[g * W8_BLOCK_BYTES..(g + 1) * W8_BLOCK_BYTES];
        let scale = bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let q = &blk[2..66];
        let base = g * W8_GROUP;
        let mut sum = 0.0_f32;
        for i in 0..W8_GROUP {
            sum += (q[i] as i8 as f32) * x[base + i];
        }
        total += sum * scale;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_w8_g64_row_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_groups = x.len() / W8_GROUP;
    let mut total = _mm256_setzero_ps();
    let x_ptr = x.as_ptr();
    for g in 0..n_groups {
        let blk = &row[g * W8_BLOCK_BYTES..(g + 1) * W8_BLOCK_BYTES];
        let scale = _mm256_set1_ps(bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let q_ptr = blk[2..66].as_ptr();
        let gx_ptr = unsafe { x_ptr.add(g * W8_GROUP) };
        let mut acc = _mm256_setzero_ps();
        for c in 0..8 {
            unsafe {
                let q8 = _mm_loadl_epi64(q_ptr.add(c * 8) as *const __m128i);
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                let xv = _mm256_loadu_ps(gx_ptr.add(c * 8));
                acc = _mm256_fmadd_ps(qf, xv, acc);
            }
        }
        total = _mm256_fmadd_ps(acc, scale, total);
    }
    let sum4 = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps::<1>(total));
    let s2 = _mm_add_ps(sum4, _mm_movehdup_ps(sum4));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
}

#[inline]
fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[inline]
pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Per-16-element dynamically quantized signed `int8` activation buffer for AVX-512 VNNI `w8_r16` kernels.
#[derive(Default)]
pub struct QuantAct16 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    /// Pre-multiplied `128 * sum_{i=0..15} q[i]` for each 16-element sub-group.
    pub sum128: Vec<i32>,
    pub batch: usize,
    pub cols: usize,
}

impl QuantAct16 {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn quantize(&mut self, x_batch: &[f32], batch: usize, cols: usize) {
        self.quantize_inner(x_batch, batch, cols, true);
    }

    pub(crate) fn quantize_seq(&mut self, x_batch: &[f32], batch: usize, cols: usize) {
        self.quantize_inner(x_batch, batch, cols, false);
    }

    fn quantize_inner(&mut self, x_batch: &[f32], batch: usize, cols: usize, parallel: bool) {
        assert!(cols.is_multiple_of(W8_GROUP) && cols > 0);
        assert_eq!(x_batch.len(), batch * cols);
        let n16 = cols / 16;
        self.batch = batch;
        self.cols = cols;
        self.q.resize(batch * cols, 0);
        self.d.resize(batch * n16, 0.0);
        self.sum128.resize(batch * n16, 0);
        if parallel && batch >= 2 && batch * cols >= 4_096 {
            let q_ptr = SendI8MutPtr(self.q.as_mut_ptr());
            let d_ptr = SendMutPtr(self.d.as_mut_ptr());
            let s_ptr = SendI32MutPtr(self.sum128.as_mut_ptr());
            pool::parallel_for_dynamic(batch, |t| {
                let x_row = &x_batch[t * cols..(t + 1) * cols];
                // SAFETY: Each `t` writes disjoint `[t * cols..]` / `[t * n16..]` slices.
                let (qt, dt, st) = unsafe {
                    (
                        std::slice::from_raw_parts_mut({ q_ptr }.0.add(t * cols), cols),
                        std::slice::from_raw_parts_mut({ d_ptr }.0.add(t * n16), n16),
                        std::slice::from_raw_parts_mut({ s_ptr }.0.add(t * n16), n16),
                    )
                };
                quantize_act16_row(x_row, qt, dt, st);
            });
        } else {
            for t in 0..batch {
                quantize_act16_row(
                    &x_batch[t * cols..(t + 1) * cols],
                    &mut self.q[t * cols..(t + 1) * cols],
                    &mut self.d[t * n16..(t + 1) * n16],
                    &mut self.sum128[t * n16..(t + 1) * n16],
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendI8MutPtr(*mut i8);
unsafe impl Send for SendI8MutPtr {}
unsafe impl Sync for SendI8MutPtr {}

#[derive(Clone, Copy)]
struct SendI32MutPtr(*mut i32);
unsafe impl Send for SendI32MutPtr {}
unsafe impl Sync for SendI32MutPtr {}

#[derive(Clone, Copy)]
struct SendU8MutPtr(*mut u8);
unsafe impl Send for SendU8MutPtr {}
unsafe impl Sync for SendU8MutPtr {}

/// Packed bytes per 64-weight group per token in a per-16 activation panel:
/// 4 sub-groups x (16B `i8` + 4B `neg_sum128` + 4B `d`) = 96B.
const ACT_PANEL_GROUP_BYTES: usize = 96;
const ACT_PANEL_MAX_P: usize = 4;

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct SendU32MutPtr(*mut u32);
#[cfg(target_arch = "x86_64")]
unsafe impl Send for SendU32MutPtr {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for SendU32MutPtr {}

/// Minimum batch size for AVX-512 BF16 (`vdpbf16ps`) K-tiled outer-product GEMM.
/// Below this threshold, DRAM-bound `B <= 12` decodes (`TG4`, `PLD4`, cold `E=256` experts) stay on
/// direct FP32 `matmat_rows_*` with zero activation packing or `16×16` weight transpose overhead.
const BF16_VDP_MIN_BATCH: usize = 16;
/// Minimum dense BF16 matrix dimensions for `vdpbf16ps` in `matmat_fused_par`.
/// Skips small control/router/projection matrices (`in_proj_a/b`, `mlp.gate`, `index_qk_proj`,
/// `hc.up`) so W8 models stay bit-exact on their remaining BF16 control weights; single
/// projections (`matmat_bf16_bytes`, including Layer-1 PLE, `o_proj`/`out_proj`, and `lm_head`)
/// stay on exact FP32 so both W8 and BF16 `check_ref` remain parity-clean.
#[cfg(target_arch = "x86_64")]
const BF16_VDP_MIN_ROWS: usize = 16;
#[cfg(target_arch = "x86_64")]
const BF16_VDP_MIN_COLS: usize = 512;
#[cfg(target_arch = "x86_64")]
const BF16_VDP_MIN_WEIGHTS: usize = 2_097_152;

#[cfg(target_arch = "x86_64")]
#[inline]
fn is_bf16_vdp_dense(rows: usize, cols: usize, batch: usize) -> bool {
    batch >= BF16_VDP_MIN_BATCH
        && rows >= BF16_VDP_MIN_ROWS
        && cols >= BF16_VDP_MIN_COLS
        && rows.saturating_mul(cols) >= BF16_VDP_MIN_WEIGHTS
        && has_avx512_bf16()
}

/// L1d K-tile width (in BF16 elements = 128 k-pairs): `32 rows * 256 * 2B = 16 KiB` fits in half of 32 KiB L1d.
#[cfg(target_arch = "x86_64")]
const BF16_K_TILE: usize = 256;
#[cfg(target_arch = "x86_64")]
const BF16_K_TILE_PAIRS: usize = BF16_K_TILE / 2;
/// Outer M-block cap: `512 * 32 * 4B = 64 KiB` contiguous L2 accumulator strip, reading `W` once for `M <= 512`.
#[cfg(target_arch = "x86_64")]
const BF16_M_BLK: usize = 512;

/// Packed BF16×2 (`x = x_hi + x_lo`, 15-bit mantissa) K-tiled activation panels for AVX-512 BF16 (`vdpbf16ps`) GEMM:
/// `[m_blk][k_tile][panel (width 8 or 4)][kp][hi[0..w], lo[0..w]]` of `u32` BF16 pairs.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Bf16ActBuf {
    cols: usize,
    batch: usize,
    panels: Vec<u32>,
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Bf16ExpertsActBuf {
    panels: Vec<u32>,
    /// Per-spec offset into `panels` (populated for specs with `n_tok >= BF16_VDP_MIN_BATCH`).
    spec_offs: Vec<usize>,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn bf16_m_blk_padded(m_len: usize) -> usize {
    let full8 = m_len / 8;
    let rem = m_len % 8;
    full8 * 8 + if rem >= 5 { 8 } else if rem > 0 { 4 } else { 0 }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn bf16_panels_u32_len(n_tok: usize, cols: usize) -> usize {
    let total_pairs = cols.div_ceil(2);
    let mut sum = 0usize;
    let mut m0 = 0usize;
    while m0 < n_tok {
        let m_len = (n_tok - m0).min(BF16_M_BLK);
        sum += bf16_m_blk_padded(m_len) * total_pairs * 2;
        m0 += m_len;
    }
    sum
}

#[inline]
fn par_chunk_rows_bf16(rows: usize) -> usize {
    let target = pool::num_threads() * 8;
    let raw = rows.div_ceil(target);
    if raw <= 32 {
        32
    } else {
        (raw.div_ceil(32) * 32).clamp(32, 128)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
unsafe fn load_cvt_32_f32_to_bf16_hilo_u32(
    src: *const f32,
    rem_k: usize,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    use std::mem::transmute;
    unsafe {
        let (x0, x1) = if rem_k >= 32 {
            (_mm512_loadu_ps(src), _mm512_loadu_ps(src.add(16)))
        } else {
            let lo_n = rem_k.min(16);
            let lo_mask = if lo_n == 16 { u16::MAX } else { (1u16 << lo_n) - 1 };
            let a = _mm512_maskz_loadu_ps(lo_mask, src);
            let hi_n = rem_k.saturating_sub(16);
            let b = if hi_n > 0 {
                _mm512_maskz_loadu_ps((1u16 << hi_n) - 1, src.add(16))
            } else {
                _mm512_setzero_ps()
            };
            (a, b)
        };
        let hi_i: __m512i = transmute(_mm512_cvtne2ps_pbh(x1, x0));
        let hi0_f32 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm512_castsi512_si256(hi_i),
        )));
        let hi1_f32 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm512_extracti64x4_epi64::<1>(hi_i),
        )));
        let lo_i: __m512i =
            transmute(_mm512_cvtne2ps_pbh(_mm512_sub_ps(x1, hi1_f32), _mm512_sub_ps(x0, hi0_f32)));
        (hi_i, lo_i)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
unsafe fn transpose_8x16_store_strided_avx512(
    v: &[std::arch::x86_64::__m512i; 8],
    perm: std::arch::x86_64::__m512i,
    dst: *mut u32,
    stride_u32: usize,
    rem_pairs: usize,
) {
    use std::arch::x86_64::*;

    let t0 = _mm512_unpacklo_epi32(v[0], v[1]);
    let t1 = _mm512_unpackhi_epi32(v[0], v[1]);
    let t2 = _mm512_unpacklo_epi32(v[2], v[3]);
    let t3 = _mm512_unpackhi_epi32(v[2], v[3]);
    let t4 = _mm512_unpacklo_epi32(v[4], v[5]);
    let t5 = _mm512_unpackhi_epi32(v[4], v[5]);
    let t6 = _mm512_unpacklo_epi32(v[6], v[7]);
    let t7 = _mm512_unpackhi_epi32(v[6], v[7]);

    let u = [
        _mm512_unpacklo_epi64(t0, t2),
        _mm512_unpackhi_epi64(t0, t2),
        _mm512_unpacklo_epi64(t1, t3),
        _mm512_unpackhi_epi64(t1, t3),
        _mm512_unpacklo_epi64(t4, t6),
        _mm512_unpackhi_epi64(t4, t6),
        _mm512_unpacklo_epi64(t5, t7),
        _mm512_unpackhi_epi64(t5, t7),
    ];

    for j in 0..4 {
        let lo = _mm512_permutexvar_epi64(perm, _mm512_shuffle_i32x4::<0x44>(u[j], u[4 + j]));
        if j < rem_pairs {
            unsafe {
                _mm256_storeu_si256(
                    dst.add(j * stride_u32) as *mut __m256i,
                    _mm512_castsi512_si256(lo),
                );
            }
        }
        if 4 + j < rem_pairs {
            unsafe {
                _mm256_storeu_si256(
                    dst.add((4 + j) * stride_u32) as *mut __m256i,
                    _mm512_extracti64x4_epi64::<1>(lo),
                );
            }
        }
        if 8 + j < rem_pairs {
            let hi = _mm512_permutexvar_epi64(perm, _mm512_shuffle_i32x4::<0xEE>(u[j], u[4 + j]));
            unsafe {
                _mm256_storeu_si256(
                    dst.add((8 + j) * stride_u32) as *mut __m256i,
                    _mm512_castsi512_si256(hi),
                );
            }
            if 12 + j < rem_pairs {
                unsafe {
                    _mm256_storeu_si256(
                        dst.add((12 + j) * stride_u32) as *mut __m256i,
                        _mm512_extracti64x4_epi64::<1>(hi),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
unsafe fn transpose_4x16_store_strided_avx512(
    v: &[std::arch::x86_64::__m512i; 4],
    dst: *mut u32,
    stride_u32: usize,
    rem_pairs: usize,
) {
    use std::arch::x86_64::*;

    let t0 = _mm512_unpacklo_epi32(v[0], v[1]);
    let t1 = _mm512_unpackhi_epi32(v[0], v[1]);
    let t2 = _mm512_unpacklo_epi32(v[2], v[3]);
    let t3 = _mm512_unpackhi_epi32(v[2], v[3]);

    let u = [
        _mm512_unpacklo_epi64(t0, t2),
        _mm512_unpackhi_epi64(t0, t2),
        _mm512_unpacklo_epi64(t1, t3),
        _mm512_unpackhi_epi64(t1, t3),
    ];

    for (j, &uj) in u.iter().enumerate() {
        if j < rem_pairs {
            unsafe {
                _mm_storeu_si128(
                    dst.add(j * stride_u32) as *mut __m128i,
                    _mm512_castsi512_si128(uj),
                );
            }
        }
        if 4 + j < rem_pairs {
            unsafe {
                _mm_storeu_si128(
                    dst.add((4 + j) * stride_u32) as *mut __m128i,
                    _mm512_extracti32x4_epi32::<1>(uj),
                );
            }
        }
        if 8 + j < rem_pairs {
            unsafe {
                _mm_storeu_si128(
                    dst.add((8 + j) * stride_u32) as *mut __m128i,
                    _mm512_extracti32x4_epi32::<2>(uj),
                );
            }
        }
        if 12 + j < rem_pairs {
            unsafe {
                _mm_storeu_si128(
                    dst.add((12 + j) * stride_u32) as *mut __m128i,
                    _mm512_extracti32x4_epi32::<3>(uj),
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn pack_x_panel8_ktile_avx512(
    x_base: *const f32,
    tok_idx: Option<&[usize]>,
    cols: usize,
    valid: usize,
    k0: usize,
    k_len: usize,
    dst: *mut u32,
) {
    use std::arch::x86_64::*;

    let perm = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    let mut c_off = 0usize;
    while c_off < k_len {
        let rem_k = (k_len - c_off).min(32);
        let kp_base = c_off / 2;
        let rem_pairs = rem_k.div_ceil(2);

        let mut vh = [_mm512_setzero_si512(); 8];
        let mut vl = [_mm512_setzero_si512(); 8];
        for m in 0..valid {
            let row = match tok_idx {
                Some(idx) => idx[m],
                None => m,
            };
            let (h, l) = unsafe {
                load_cvt_32_f32_to_bf16_hilo_u32(x_base.add(row * cols + k0 + c_off), rem_k)
            };
            vh[m] = h;
            vl[m] = l;
        }
        unsafe {
            transpose_8x16_store_strided_avx512(&vh, perm, dst.add(kp_base * 16), 16, rem_pairs);
            transpose_8x16_store_strided_avx512(
                &vl,
                perm,
                dst.add(kp_base * 16 + 8),
                16,
                rem_pairs,
            );
        }
        c_off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn pack_x_panel4_ktile_avx512(
    x_base: *const f32,
    tok_idx: Option<&[usize]>,
    cols: usize,
    valid: usize,
    k0: usize,
    k_len: usize,
    dst: *mut u32,
) {
    use std::arch::x86_64::*;

    let mut c_off = 0usize;
    while c_off < k_len {
        let rem_k = (k_len - c_off).min(32);
        let kp_base = c_off / 2;
        let rem_pairs = rem_k.div_ceil(2);

        let mut vh = [_mm512_setzero_si512(); 4];
        let mut vl = [_mm512_setzero_si512(); 4];
        for m in 0..valid {
            let row = match tok_idx {
                Some(idx) => idx[m],
                None => m,
            };
            let (h, l) = unsafe {
                load_cvt_32_f32_to_bf16_hilo_u32(x_base.add(row * cols + k0 + c_off), rem_k)
            };
            vh[m] = h;
            vl[m] = l;
        }
        unsafe {
            transpose_4x16_store_strided_avx512(&vh, dst.add(kp_base * 8), 8, rem_pairs);
            transpose_4x16_store_strided_avx512(&vl, dst.add(kp_base * 8 + 4), 8, rem_pairs);
        }
        c_off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
fn pack_x_panels_range_avx512(
    x_src: *const f32,
    tok_idx: Option<&[usize]>,
    n_tok: usize,
    cols: usize,
    dst_base: *mut u32,
    parallel: bool,
) {
    let n_k_tiles = cols.div_ceil(BF16_K_TILE);
    let total_pairs = cols.div_ceil(2);
    let mut m_blk_offs: [(usize, usize, usize); 8] = [(0, 0, 0); 8];
    let mut m_blks_vec: Vec<(usize, usize, usize)> = Vec::new();
    let mut n_m_blks = 0usize;
    let mut cur_u32 = 0usize;
    let mut m0 = 0usize;
    while m0 < n_tok {
        let m_len = (n_tok - m0).min(BF16_M_BLK);
        let padded = bf16_m_blk_padded(m_len);
        if n_m_blks < m_blk_offs.len() {
            m_blk_offs[n_m_blks] = (m0, m_len, cur_u32);
        } else {
            if m_blks_vec.is_empty() {
                m_blks_vec.extend_from_slice(&m_blk_offs);
            }
            m_blks_vec.push((m0, m_len, cur_u32));
        }
        n_m_blks += 1;
        cur_u32 += padded * total_pairs * 2;
        m0 += m_len;
    }
    let m_blks: &[(usize, usize, usize)] = if m_blks_vec.is_empty() {
        &m_blk_offs[..n_m_blks]
    } else {
        &m_blks_vec
    };

    let x_addr = x_src as usize;
    let dst_ptr = SendU32MutPtr(dst_base);
    let total_jobs = m_blks.len() * n_k_tiles;
    let run_job = |ji: usize| {
        let bi = ji / n_k_tiles;
        let kt = ji % n_k_tiles;
        let (m0, m_len, blk_off) = m_blks[bi];
        let padded = bf16_m_blk_padded(m_len);
        let k0 = kt * BF16_K_TILE;
        let k_len = (cols - k0).min(BF16_K_TILE);
        let k_pairs = k_len.div_ceil(2);
        let kt_off = blk_off + kt * BF16_K_TILE_PAIRS * padded * 2;
        let xp = x_addr as *const f32;
        let n_full8 = m_len / 8;
        for p in 0..n_full8 {
            let row_start = m0 + p * 8;
            // SAFETY: Disjoint `(bi, kt, p)` slice; caller checked `has_avx512_bf16()`.
            unsafe {
                let (base, sub_idx) = match tok_idx {
                    Some(idx) => (xp, Some(&idx[row_start..row_start + 8])),
                    None => (xp.add(row_start * cols), None),
                };
                pack_x_panel8_ktile_avx512(
                    base,
                    sub_idx,
                    cols,
                    8,
                    k0,
                    k_len,
                    { dst_ptr }.0.add(kt_off + p * 16 * k_pairs),
                );
            }
        }
        let rem = m_len - n_full8 * 8;
        let tail_start = m0 + n_full8 * 8;
        if rem >= 5 {
            unsafe {
                let (base, sub_idx) = match tok_idx {
                    Some(idx) => (xp, Some(&idx[tail_start..tail_start + rem])),
                    None => (xp.add(tail_start * cols), None),
                };
                pack_x_panel8_ktile_avx512(
                    base,
                    sub_idx,
                    cols,
                    rem,
                    k0,
                    k_len,
                    { dst_ptr }.0.add(kt_off + n_full8 * 16 * k_pairs),
                );
            }
        } else if rem > 0 {
            unsafe {
                let (base, sub_idx) = match tok_idx {
                    Some(idx) => (xp, Some(&idx[tail_start..tail_start + rem])),
                    None => (xp.add(tail_start * cols), None),
                };
                pack_x_panel4_ktile_avx512(
                    base,
                    sub_idx,
                    cols,
                    rem,
                    k0,
                    k_len,
                    { dst_ptr }.0.add(kt_off + n_full8 * 16 * k_pairs),
                );
            }
        }
    };

    if parallel && n_tok * cols >= 32_768 && total_jobs >= 2 {
        pool::parallel_for_dynamic(total_jobs, run_job);
    } else {
        for ji in 0..total_jobs {
            run_job(ji);
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Bf16ActBuf {
    fn pack(&mut self, x_batch: &[f32], batch: usize, cols: usize) {
        debug_assert_eq!(x_batch.len(), batch * cols);
        self.cols = cols;
        self.batch = batch;
        let need = bf16_panels_u32_len(batch, cols);
        self.panels.clear();
        self.panels.reserve(need);
        pack_x_panels_range_avx512(
            x_batch.as_ptr(),
            None,
            batch,
            cols,
            self.panels.spare_capacity_mut().as_mut_ptr() as *mut u32,
            true,
        );
        // SAFETY: `pack_x_panels_range_avx512` initialized every element in `0..need`.
        unsafe { self.panels.set_len(need) };
    }
}

#[cfg(target_arch = "x86_64")]
impl Bf16ExpertsActBuf {
    fn pack_specs(
        &mut self,
        x_all: &[f32],
        cols: usize,
        specs: &[(usize, usize, usize)],
        tok_indices: Option<&[usize]>,
    ) {
        self.spec_offs.clear();
        self.spec_offs.reserve(specs.len());
        let mut panels_total = 0usize;
        let mut vdp_toks = 0usize;
        let mut vdp_specs = 0usize;
        for &(_, _, n_tok) in specs {
            if n_tok >= BF16_VDP_MIN_BATCH {
                self.spec_offs.push(panels_total);
                panels_total += bf16_panels_u32_len(n_tok, cols);
                vdp_toks += n_tok;
                vdp_specs += 1;
            } else {
                self.spec_offs.push(0);
            }
        }
        self.panels.clear();
        self.panels.reserve(panels_total);

        let panels_ptr = SendU32MutPtr(self.panels.spare_capacity_mut().as_mut_ptr() as *mut u32);
        let x_addr = x_all.as_ptr() as usize;
        let offs = self.spec_offs.as_slice();
        let pack_one = |si: usize| {
            let (_, tok_off, n_tok) = specs[si];
            if n_tok >= BF16_VDP_MIN_BATCH {
                let xp = x_addr as *const f32;
                // SAFETY: Each spec with `n_tok >= BF16_VDP_MIN_BATCH` owns a disjoint `[offs[si]..]` range in `panels_ptr`.
                unsafe {
                    let (base, sub_idx) = match tok_indices {
                        Some(idx) => (xp, Some(&idx[tok_off..tok_off + n_tok])),
                        None => (xp.add(tok_off * cols), None),
                    };
                    pack_x_panels_range_avx512(
                        base,
                        sub_idx,
                        n_tok,
                        cols,
                        { panels_ptr }.0.add(offs[si]),
                        false,
                    );
                }
            }
        };

        if vdp_toks * cols >= 32_768 && vdp_specs >= 2 {
            pool::parallel_for_dynamic(specs.len(), pack_one);
        } else {
            for si in 0..specs.len() {
                pack_one(si);
            }
        }
        // SAFETY: Every element of `0..panels_total` was written via raw `*mut u32` stores above.
        unsafe {
            self.panels.set_len(panels_total);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn i512_to_bh(v: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512bh {
    // SAFETY: `__m512i` and `__m512bh` are identical 512-bit register representations.
    unsafe { std::mem::transmute::<std::arch::x86_64::__m512i, std::arch::x86_64::__m512bh>(v) }
}

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct AlignedWBuf([u32; BF16_K_TILE_PAIRS * 32]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
unsafe fn transpose_16x16_u32_store_avx512(
    r: &[std::arch::x86_64::__m512i; 16],
    dst: *mut u32,
    dst_stride_u32: usize,
    n_out_cols: usize,
) {
    use std::arch::x86_64::*;

    let t0 = _mm512_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm512_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm512_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm512_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm512_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm512_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm512_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm512_unpackhi_epi32(r[6], r[7]);
    let t8 = _mm512_unpacklo_epi32(r[8], r[9]);
    let t9 = _mm512_unpackhi_epi32(r[8], r[9]);
    let t10 = _mm512_unpacklo_epi32(r[10], r[11]);
    let t11 = _mm512_unpackhi_epi32(r[10], r[11]);
    let t12 = _mm512_unpacklo_epi32(r[12], r[13]);
    let t13 = _mm512_unpackhi_epi32(r[12], r[13]);
    let t14 = _mm512_unpacklo_epi32(r[14], r[15]);
    let t15 = _mm512_unpackhi_epi32(r[14], r[15]);

    let u = [
        _mm512_unpacklo_epi64(t0, t2),
        _mm512_unpackhi_epi64(t0, t2),
        _mm512_unpacklo_epi64(t1, t3),
        _mm512_unpackhi_epi64(t1, t3),
        _mm512_unpacklo_epi64(t4, t6),
        _mm512_unpackhi_epi64(t4, t6),
        _mm512_unpacklo_epi64(t5, t7),
        _mm512_unpackhi_epi64(t5, t7),
        _mm512_unpacklo_epi64(t8, t10),
        _mm512_unpackhi_epi64(t8, t10),
        _mm512_unpacklo_epi64(t9, t11),
        _mm512_unpackhi_epi64(t9, t11),
        _mm512_unpacklo_epi64(t12, t14),
        _mm512_unpackhi_epi64(t12, t14),
        _mm512_unpacklo_epi64(t13, t15),
        _mm512_unpackhi_epi64(t13, t15),
    ];

    for j in 0..4 {
        let vlo01 = _mm512_shuffle_i32x4::<0x44>(u[j], u[4 + j]);
        let vlo23 = _mm512_shuffle_i32x4::<0x44>(u[8 + j], u[12 + j]);
        if j < n_out_cols {
            unsafe {
                _mm512_store_si512(
                    dst.add(j * dst_stride_u32) as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(vlo01, vlo23),
                );
            }
        }
        if 4 + j < n_out_cols {
            unsafe {
                _mm512_store_si512(
                    dst.add((4 + j) * dst_stride_u32) as *mut __m512i,
                    _mm512_shuffle_i32x4::<0xDD>(vlo01, vlo23),
                );
            }
        }
        if 8 + j < n_out_cols {
            let vhi01 = _mm512_shuffle_i32x4::<0xEE>(u[j], u[4 + j]);
            let vhi23 = _mm512_shuffle_i32x4::<0xEE>(u[8 + j], u[12 + j]);
            unsafe {
                _mm512_store_si512(
                    dst.add((8 + j) * dst_stride_u32) as *mut __m512i,
                    _mm512_shuffle_i32x4::<0x88>(vhi01, vhi23),
                );
            }
            if 12 + j < n_out_cols {
                unsafe {
                    _mm512_store_si512(
                        dst.add((12 + j) * dst_stride_u32) as *mut __m512i,
                        _mm512_shuffle_i32x4::<0xDD>(vhi01, vhi23),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn pack_w_tile_16_avx512(
    w_base: *const u8,
    row_bytes: usize,
    n_r: usize,
    k0: usize,
    k_len: usize,
    dst: *mut u32,
    dst_stride_u32: usize,
) {
    use std::arch::x86_64::*;

    let mut c_off = 0usize;
    while c_off < k_len {
        let rem_k = (k_len - c_off).min(32);
        let kp_base = c_off / 2;
        let rem_pairs = rem_k.div_ceil(2);
        let mut rows_v = [_mm512_setzero_si512(); 16];
        let byte_off = (k0 + c_off) * 2;
        if rem_k == 32 && n_r == 16 {
            for (ri, slot) in rows_v.iter_mut().enumerate() {
                unsafe {
                    *slot = _mm512_loadu_si512(w_base.add(ri * row_bytes + byte_off) as *const __m512i);
                }
            }
        } else {
            let mask = if rem_k == 32 { u32::MAX } else { (1u32 << rem_k) - 1 };
            for (ri, slot) in rows_v.iter_mut().enumerate().take(n_r) {
                unsafe {
                    *slot = _mm512_maskz_loadu_epi16(
                        mask,
                        w_base.add(ri * row_bytes + byte_off) as *const i16,
                    );
                }
            }
        }
        unsafe {
            transpose_16x16_u32_store_avx512(
                &rows_v,
                dst.add(kp_base * dst_stride_u32),
                dst_stride_u32,
                rem_pairs,
            );
        }
        c_off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn bf16_gemm_32x8_kloop_avx512(
    w_tile: *const u32,
    x_panel: *const u32,
    k_pairs: usize,
    acc: *mut f32,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    use std::mem::transmute;

    let (mut c00, mut c10, mut c01, mut c11, mut c02, mut c12, mut c03, mut c13);
    let (mut c04, mut c14, mut c05, mut c15, mut c06, mut c16, mut c07, mut c17);
    if init_zero {
        c00 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps();
        c01 = _mm512_setzero_ps();
        c11 = _mm512_setzero_ps();
        c02 = _mm512_setzero_ps();
        c12 = _mm512_setzero_ps();
        c03 = _mm512_setzero_ps();
        c13 = _mm512_setzero_ps();
        c04 = _mm512_setzero_ps();
        c14 = _mm512_setzero_ps();
        c05 = _mm512_setzero_ps();
        c15 = _mm512_setzero_ps();
        c06 = _mm512_setzero_ps();
        c16 = _mm512_setzero_ps();
        c07 = _mm512_setzero_ps();
        c17 = _mm512_setzero_ps();
    } else {
        unsafe {
            c00 = _mm512_loadu_ps(acc);
            c10 = _mm512_loadu_ps(acc.add(16));
            c01 = _mm512_loadu_ps(acc.add(32));
            c11 = _mm512_loadu_ps(acc.add(48));
            c02 = _mm512_loadu_ps(acc.add(64));
            c12 = _mm512_loadu_ps(acc.add(80));
            c03 = _mm512_loadu_ps(acc.add(96));
            c13 = _mm512_loadu_ps(acc.add(112));
            c04 = _mm512_loadu_ps(acc.add(128));
            c14 = _mm512_loadu_ps(acc.add(144));
            c05 = _mm512_loadu_ps(acc.add(160));
            c15 = _mm512_loadu_ps(acc.add(176));
            c06 = _mm512_loadu_ps(acc.add(192));
            c16 = _mm512_loadu_ps(acc.add(208));
            c07 = _mm512_loadu_ps(acc.add(224));
            c17 = _mm512_loadu_ps(acc.add(240));
        }
    }

    let mut wp = w_tile;
    let mut xp = x_panel;
    let mut kp = 0usize;
    while kp < k_pairs {
        unsafe {
            let w0: __m512bh = transmute(_mm512_load_si512(wp as *const __m512i));
            let w1: __m512bh = transmute(_mm512_load_si512(wp.add(16) as *const __m512i));

            let x0h: __m512bh = transmute(_mm512_set1_epi32(*xp as i32));
            c00 = _mm512_dpbf16_ps(c00, w0, x0h);
            c10 = _mm512_dpbf16_ps(c10, w1, x0h);
            let x1h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(1) as i32));
            c01 = _mm512_dpbf16_ps(c01, w0, x1h);
            c11 = _mm512_dpbf16_ps(c11, w1, x1h);
            let x2h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(2) as i32));
            c02 = _mm512_dpbf16_ps(c02, w0, x2h);
            c12 = _mm512_dpbf16_ps(c12, w1, x2h);
            let x3h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(3) as i32));
            c03 = _mm512_dpbf16_ps(c03, w0, x3h);
            c13 = _mm512_dpbf16_ps(c13, w1, x3h);
            let x4h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(4) as i32));
            c04 = _mm512_dpbf16_ps(c04, w0, x4h);
            c14 = _mm512_dpbf16_ps(c14, w1, x4h);
            let x5h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(5) as i32));
            c05 = _mm512_dpbf16_ps(c05, w0, x5h);
            c15 = _mm512_dpbf16_ps(c15, w1, x5h);
            let x6h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(6) as i32));
            c06 = _mm512_dpbf16_ps(c06, w0, x6h);
            c16 = _mm512_dpbf16_ps(c16, w1, x6h);
            let x7h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(7) as i32));
            c07 = _mm512_dpbf16_ps(c07, w0, x7h);
            c17 = _mm512_dpbf16_ps(c17, w1, x7h);

            let x0l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(8) as i32));
            c00 = _mm512_dpbf16_ps(c00, w0, x0l);
            c10 = _mm512_dpbf16_ps(c10, w1, x0l);
            let x1l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(9) as i32));
            c01 = _mm512_dpbf16_ps(c01, w0, x1l);
            c11 = _mm512_dpbf16_ps(c11, w1, x1l);
            let x2l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(10) as i32));
            c02 = _mm512_dpbf16_ps(c02, w0, x2l);
            c12 = _mm512_dpbf16_ps(c12, w1, x2l);
            let x3l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(11) as i32));
            c03 = _mm512_dpbf16_ps(c03, w0, x3l);
            c13 = _mm512_dpbf16_ps(c13, w1, x3l);
            let x4l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(12) as i32));
            c04 = _mm512_dpbf16_ps(c04, w0, x4l);
            c14 = _mm512_dpbf16_ps(c14, w1, x4l);
            let x5l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(13) as i32));
            c05 = _mm512_dpbf16_ps(c05, w0, x5l);
            c15 = _mm512_dpbf16_ps(c15, w1, x5l);
            let x6l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(14) as i32));
            c06 = _mm512_dpbf16_ps(c06, w0, x6l);
            c16 = _mm512_dpbf16_ps(c16, w1, x6l);
            let x7l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(15) as i32));
            c07 = _mm512_dpbf16_ps(c07, w0, x7l);
            c17 = _mm512_dpbf16_ps(c17, w1, x7l);

            wp = wp.add(32);
            xp = xp.add(16);
        }
        kp += 1;
    }

    unsafe {
        _mm512_storeu_ps(acc, c00);
        _mm512_storeu_ps(acc.add(16), c10);
        _mm512_storeu_ps(acc.add(32), c01);
        _mm512_storeu_ps(acc.add(48), c11);
        _mm512_storeu_ps(acc.add(64), c02);
        _mm512_storeu_ps(acc.add(80), c12);
        _mm512_storeu_ps(acc.add(96), c03);
        _mm512_storeu_ps(acc.add(112), c13);
        _mm512_storeu_ps(acc.add(128), c04);
        _mm512_storeu_ps(acc.add(144), c14);
        _mm512_storeu_ps(acc.add(160), c05);
        _mm512_storeu_ps(acc.add(176), c15);
        _mm512_storeu_ps(acc.add(192), c06);
        _mm512_storeu_ps(acc.add(208), c16);
        _mm512_storeu_ps(acc.add(224), c07);
        _mm512_storeu_ps(acc.add(240), c17);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn bf16_gemm_32x4_kloop_avx512(
    w_tile: *const u32,
    x_panel: *const u32,
    k_pairs: usize,
    acc: *mut f32,
    init_zero: bool,
) {
    use std::arch::x86_64::*;
    use std::mem::transmute;

    let (mut c00, mut c10, mut c01, mut c11, mut c02, mut c12, mut c03, mut c13);
    if init_zero {
        c00 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps();
        c01 = _mm512_setzero_ps();
        c11 = _mm512_setzero_ps();
        c02 = _mm512_setzero_ps();
        c12 = _mm512_setzero_ps();
        c03 = _mm512_setzero_ps();
        c13 = _mm512_setzero_ps();
    } else {
        unsafe {
            c00 = _mm512_loadu_ps(acc);
            c10 = _mm512_loadu_ps(acc.add(16));
            c01 = _mm512_loadu_ps(acc.add(32));
            c11 = _mm512_loadu_ps(acc.add(48));
            c02 = _mm512_loadu_ps(acc.add(64));
            c12 = _mm512_loadu_ps(acc.add(80));
            c03 = _mm512_loadu_ps(acc.add(96));
            c13 = _mm512_loadu_ps(acc.add(112));
        }
    }

    let mut wp = w_tile;
    let mut xp = x_panel;
    let mut kp = 0usize;
    while kp < k_pairs {
        unsafe {
            let w0: __m512bh = transmute(_mm512_load_si512(wp as *const __m512i));
            let w1: __m512bh = transmute(_mm512_load_si512(wp.add(16) as *const __m512i));

            let x0h: __m512bh = transmute(_mm512_set1_epi32(*xp as i32));
            c00 = _mm512_dpbf16_ps(c00, w0, x0h);
            c10 = _mm512_dpbf16_ps(c10, w1, x0h);
            let x1h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(1) as i32));
            c01 = _mm512_dpbf16_ps(c01, w0, x1h);
            c11 = _mm512_dpbf16_ps(c11, w1, x1h);
            let x2h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(2) as i32));
            c02 = _mm512_dpbf16_ps(c02, w0, x2h);
            c12 = _mm512_dpbf16_ps(c12, w1, x2h);
            let x3h: __m512bh = transmute(_mm512_set1_epi32(*xp.add(3) as i32));
            c03 = _mm512_dpbf16_ps(c03, w0, x3h);
            c13 = _mm512_dpbf16_ps(c13, w1, x3h);

            let x0l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(4) as i32));
            c00 = _mm512_dpbf16_ps(c00, w0, x0l);
            c10 = _mm512_dpbf16_ps(c10, w1, x0l);
            let x1l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(5) as i32));
            c01 = _mm512_dpbf16_ps(c01, w0, x1l);
            c11 = _mm512_dpbf16_ps(c11, w1, x1l);
            let x2l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(6) as i32));
            c02 = _mm512_dpbf16_ps(c02, w0, x2l);
            c12 = _mm512_dpbf16_ps(c12, w1, x2l);
            let x3l: __m512bh = transmute(_mm512_set1_epi32(*xp.add(7) as i32));
            c03 = _mm512_dpbf16_ps(c03, w0, x3l);
            c13 = _mm512_dpbf16_ps(c13, w1, x3l);

            wp = wp.add(32);
            xp = xp.add(8);
        }
        kp += 1;
    }

    unsafe {
        _mm512_storeu_ps(acc, c00);
        _mm512_storeu_ps(acc.add(16), c10);
        _mm512_storeu_ps(acc.add(32), c01);
        _mm512_storeu_ps(acc.add(48), c11);
        _mm512_storeu_ps(acc.add(64), c02);
        _mm512_storeu_ps(acc.add(80), c12);
        _mm512_storeu_ps(acc.add(96), c03);
        _mm512_storeu_ps(acc.add(112), c13);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn bf16_gemm_16x8_kloop_avx512(
    w_tile: *const u32,
    x_panel: *const u32,
    k_pairs: usize,
    acc: *mut f32,
    init_zero: bool,
) {
    use std::arch::x86_64::*;

    let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7);
    if init_zero {
        c0 = _mm512_setzero_ps();
        c1 = _mm512_setzero_ps();
        c2 = _mm512_setzero_ps();
        c3 = _mm512_setzero_ps();
        c4 = _mm512_setzero_ps();
        c5 = _mm512_setzero_ps();
        c6 = _mm512_setzero_ps();
        c7 = _mm512_setzero_ps();
    } else {
        unsafe {
            c0 = _mm512_loadu_ps(acc);
            c1 = _mm512_loadu_ps(acc.add(16));
            c2 = _mm512_loadu_ps(acc.add(32));
            c3 = _mm512_loadu_ps(acc.add(48));
            c4 = _mm512_loadu_ps(acc.add(64));
            c5 = _mm512_loadu_ps(acc.add(80));
            c6 = _mm512_loadu_ps(acc.add(96));
            c7 = _mm512_loadu_ps(acc.add(112));
        }
    }

    let mut wp = w_tile;
    let mut xp = x_panel;
    let mut kp = 0usize;
    while kp < k_pairs {
        unsafe {
            let w0 = i512_to_bh(_mm512_load_si512(wp as *const __m512i));
            c0 = _mm512_dpbf16_ps(c0, w0, i512_to_bh(_mm512_set1_epi32(*xp as i32)));
            c1 = _mm512_dpbf16_ps(c1, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(1) as i32)));
            c2 = _mm512_dpbf16_ps(c2, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(2) as i32)));
            c3 = _mm512_dpbf16_ps(c3, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(3) as i32)));
            c4 = _mm512_dpbf16_ps(c4, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(4) as i32)));
            c5 = _mm512_dpbf16_ps(c5, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(5) as i32)));
            c6 = _mm512_dpbf16_ps(c6, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(6) as i32)));
            c7 = _mm512_dpbf16_ps(c7, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(7) as i32)));

            c0 = _mm512_dpbf16_ps(c0, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(8) as i32)));
            c1 = _mm512_dpbf16_ps(c1, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(9) as i32)));
            c2 = _mm512_dpbf16_ps(c2, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(10) as i32)));
            c3 = _mm512_dpbf16_ps(c3, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(11) as i32)));
            c4 = _mm512_dpbf16_ps(c4, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(12) as i32)));
            c5 = _mm512_dpbf16_ps(c5, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(13) as i32)));
            c6 = _mm512_dpbf16_ps(c6, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(14) as i32)));
            c7 = _mm512_dpbf16_ps(c7, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(15) as i32)));
            wp = wp.add(16);
            xp = xp.add(16);
        }
        kp += 1;
    }

    unsafe {
        _mm512_storeu_ps(acc, c0);
        _mm512_storeu_ps(acc.add(16), c1);
        _mm512_storeu_ps(acc.add(32), c2);
        _mm512_storeu_ps(acc.add(48), c3);
        _mm512_storeu_ps(acc.add(64), c4);
        _mm512_storeu_ps(acc.add(80), c5);
        _mm512_storeu_ps(acc.add(96), c6);
        _mm512_storeu_ps(acc.add(112), c7);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn bf16_gemm_16x4_kloop_avx512(
    w_tile: *const u32,
    x_panel: *const u32,
    k_pairs: usize,
    acc: *mut f32,
    init_zero: bool,
) {
    use std::arch::x86_64::*;

    let (mut c0, mut c1, mut c2, mut c3);
    if init_zero {
        c0 = _mm512_setzero_ps();
        c1 = _mm512_setzero_ps();
        c2 = _mm512_setzero_ps();
        c3 = _mm512_setzero_ps();
    } else {
        unsafe {
            c0 = _mm512_loadu_ps(acc);
            c1 = _mm512_loadu_ps(acc.add(16));
            c2 = _mm512_loadu_ps(acc.add(32));
            c3 = _mm512_loadu_ps(acc.add(48));
        }
    }

    let mut wp = w_tile;
    let mut xp = x_panel;
    let mut kp = 0usize;
    while kp < k_pairs {
        unsafe {
            let w0 = i512_to_bh(_mm512_load_si512(wp as *const __m512i));
            c0 = _mm512_dpbf16_ps(c0, w0, i512_to_bh(_mm512_set1_epi32(*xp as i32)));
            c1 = _mm512_dpbf16_ps(c1, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(1) as i32)));
            c2 = _mm512_dpbf16_ps(c2, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(2) as i32)));
            c3 = _mm512_dpbf16_ps(c3, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(3) as i32)));

            c0 = _mm512_dpbf16_ps(c0, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(4) as i32)));
            c1 = _mm512_dpbf16_ps(c1, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(5) as i32)));
            c2 = _mm512_dpbf16_ps(c2, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(6) as i32)));
            c3 = _mm512_dpbf16_ps(c3, w0, i512_to_bh(_mm512_set1_epi32(*xp.add(7) as i32)));
            wp = wp.add(16);
            xp = xp.add(8);
        }
        kp += 1;
    }

    unsafe {
        _mm512_storeu_ps(acc, c0);
        _mm512_storeu_ps(acc.add(16), c1);
        _mm512_storeu_ps(acc.add(32), c2);
        _mm512_storeu_ps(acc.add(48), c3);
    }
}

/// Inner AVX-512 BF16 outer-product K-tiled GEMM over `[row_start..row_start + n_rows)` using
/// pre-packed `x_panels` and caller-provided scratch `acc_ptr` (`>= bf16_m_blk_padded(min(batch, BF16_M_BLK)) * 32` floats).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[allow(clippy::too_many_arguments)]
unsafe fn bf16_gemm_panels_row_range_inner(
    w_bytes: &[u8],
    cols: usize,
    x_panels: &[u32],
    batch: usize,
    row_start: usize,
    n_rows: usize,
    out_raw: *mut f32,
    total_rows: usize,
    acc_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let row_bytes = cols * 2;
    let w_base = w_bytes.as_ptr();
    let x_base = x_panels.as_ptr();
    let n_k_tiles = cols.div_ceil(BF16_K_TILE);
    let total_pairs = cols.div_ceil(2);
    let mut w_buf = AlignedWBuf([0u32; BF16_K_TILE_PAIRS * 32]);

    let r_end = row_start + n_rows;
    let mut m0 = 0usize;
    let mut blk_u32_off = 0usize;
    while m0 < batch {
        let m_len = (batch - m0).min(BF16_M_BLK);
        let padded_m = bf16_m_blk_padded(m_len);
        let n_full8 = m_len / 8;
        let rem_m = m_len - n_full8 * 8;

        let mut r = row_start;
        while r + 32 <= r_end {
            for kt in 0..n_k_tiles {
                let k0 = kt * BF16_K_TILE;
                let k_len = (cols - k0).min(BF16_K_TILE);
                let k_pairs = k_len.div_ceil(2);
                unsafe {
                    pack_w_tile_16_avx512(
                        w_base.add(r * row_bytes),
                        row_bytes,
                        16,
                        k0,
                        k_len,
                        w_buf.0.as_mut_ptr(),
                        32,
                    );
                    pack_w_tile_16_avx512(
                        w_base.add((r + 16) * row_bytes),
                        row_bytes,
                        16,
                        k0,
                        k_len,
                        w_buf.0.as_mut_ptr().add(16),
                        32,
                    );
                }
                let kt_x_off = blk_u32_off + kt * BF16_K_TILE_PAIRS * padded_m * 2;
                let init_zero = kt == 0;
                for p in 0..n_full8 {
                    unsafe {
                        bf16_gemm_32x8_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + p * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(p * 8 * 32),
                            init_zero,
                        );
                    }
                }
                if rem_m >= 5 {
                    unsafe {
                        bf16_gemm_32x8_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + n_full8 * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(n_full8 * 8 * 32),
                            init_zero,
                        );
                    }
                } else if rem_m > 0 {
                    unsafe {
                        bf16_gemm_32x4_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + n_full8 * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(n_full8 * 8 * 32),
                            init_zero,
                        );
                    }
                }
            }
            for m in 0..m_len {
                unsafe {
                    let dst = out_raw.add((m0 + m) * total_rows + r);
                    let src = acc_ptr.add(m * 32);
                    _mm512_storeu_ps(dst, _mm512_loadu_ps(src));
                    _mm512_storeu_ps(dst.add(16), _mm512_loadu_ps(src.add(16)));
                }
            }
            r += 32;
        }

        while r < r_end {
            let n_r = (r_end - r).min(16);
            for kt in 0..n_k_tiles {
                let k0 = kt * BF16_K_TILE;
                let k_len = (cols - k0).min(BF16_K_TILE);
                let k_pairs = k_len.div_ceil(2);
                unsafe {
                    pack_w_tile_16_avx512(
                        w_base.add(r * row_bytes),
                        row_bytes,
                        n_r,
                        k0,
                        k_len,
                        w_buf.0.as_mut_ptr(),
                        16,
                    );
                }
                let kt_x_off = blk_u32_off + kt * BF16_K_TILE_PAIRS * padded_m * 2;
                let init_zero = kt == 0;
                for p in 0..n_full8 {
                    unsafe {
                        bf16_gemm_16x8_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + p * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(p * 8 * 16),
                            init_zero,
                        );
                    }
                }
                if rem_m >= 5 {
                    unsafe {
                        bf16_gemm_16x8_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + n_full8 * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(n_full8 * 8 * 16),
                            init_zero,
                        );
                    }
                } else if rem_m > 0 {
                    unsafe {
                        bf16_gemm_16x4_kloop_avx512(
                            w_buf.0.as_ptr(),
                            x_base.add(kt_x_off + n_full8 * 16 * k_pairs),
                            k_pairs,
                            acc_ptr.add(n_full8 * 8 * 16),
                            init_zero,
                        );
                    }
                }
            }
            if n_r == 16 {
                for m in 0..m_len {
                    unsafe {
                        _mm512_storeu_ps(
                            out_raw.add((m0 + m) * total_rows + r),
                            _mm512_loadu_ps(acc_ptr.add(m * 16)),
                        );
                    }
                }
            } else {
                let mask = (1u16 << n_r) - 1;
                for m in 0..m_len {
                    unsafe {
                        _mm512_mask_storeu_ps(
                            out_raw.add((m0 + m) * total_rows + r),
                            mask,
                            _mm512_loadu_ps(acc_ptr.add(m * 16)),
                        );
                    }
                }
            }
            r += n_r;
        }

        blk_u32_off += padded_m * total_pairs * 2;
        m0 += m_len;
    }
}

/// Outer-product K-tiled AVX-512 BF16 GEMM over `[row_start..row_start + n_rows)` using pre-packed `x_panels`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn bf16_gemm_panels_row_range_avx512(
    w_bytes: &[u8],
    cols: usize,
    x_panels: &[u32],
    batch: usize,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
    total_rows: usize,
) {
    BF16_ACC_TLS.with(|cell| {
        let mut acc_vec = cell.borrow_mut();
        let max_blk_padded = bf16_m_blk_padded(batch.min(BF16_M_BLK));
        let need_acc = max_blk_padded * 32;
        if acc_vec.len() < need_acc {
            acc_vec.resize(need_acc, 0.0);
        }
        // SAFETY: Caller verified `has_avx512_bf16()`, valid slices/bounds, and `acc_vec` has `>= need_acc`.
        unsafe {
            bf16_gemm_panels_row_range_inner(
                w_bytes,
                cols,
                x_panels,
                batch,
                row_start,
                n_rows,
                out_ptr.0,
                total_rows,
                acc_vec.as_mut_ptr(),
            );
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
fn bf16_gemm_actbuf_row_range_avx512(
    w_bytes: &[u8],
    act: &Bf16ActBuf,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
    total_rows: usize,
) {
    // SAFETY: Caller verified `has_avx512_bf16()` and packed `act.panels`.
    unsafe {
        bf16_gemm_panels_row_range_avx512(
            w_bytes,
            act.cols,
            &act.panels,
            act.batch,
            row_start,
            n_rows,
            out_ptr,
            total_rows,
        );
    }
}

/// Sequential AVX-512 BF16 GEMM (`vdpbf16ps`) over any `(batch, rows, cols)` shape.
#[cfg(target_arch = "x86_64")]
fn matmat_bf16_bytes_seq_avx512(
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    out_batch: &mut [f32],
) {
    assert_eq!(w_bytes.len(), rows * cols * 2);
    assert_eq!(x_batch.len(), batch * cols);
    assert_eq!(out_batch.len(), batch * rows);
    if rows == 0 || batch == 0 {
        return;
    }
    if cols == 0 {
        out_batch.fill(0.0);
        return;
    }
    let mut act = Bf16ActGuard::take(0);
    act.buf.pack(x_batch, batch, cols);
    bf16_gemm_actbuf_row_range_avx512(
        w_bytes,
        &act.buf,
        0,
        rows,
        SendMutPtr(out_batch.as_mut_ptr()),
        rows,
    );
}

#[derive(Clone, Copy)]
struct PanelDesc {
    byte_off: usize,
    width: usize,
    tok_off: usize,
    indexed: bool,
}

/// Transpose 4 token vectors of 16 `u32` quads (`[tok=0..4][q=0..16]`) into
/// 4 sequential vectors `[q=0..4][tok=0..4]`, `[q=4..8]`, `[q=8..12]`, `[q=12..16]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_4x16_u32_avx512(
    t0: std::arch::x86_64::__m512i,
    t1: std::arch::x86_64::__m512i,
    t2: std::arch::x86_64::__m512i,
    t3: std::arch::x86_64::__m512i,
) -> [std::arch::x86_64::__m512i; 4] {
    use std::arch::x86_64::*;
    let a0 = _mm512_unpacklo_epi32(t0, t1);
    let a1 = _mm512_unpackhi_epi32(t0, t1);
    let b0 = _mm512_unpacklo_epi32(t2, t3);
    let b1 = _mm512_unpackhi_epi32(t2, t3);
    let r0 = _mm512_unpacklo_epi64(a0, b0);
    let r1 = _mm512_unpackhi_epi64(a0, b0);
    let r2 = _mm512_unpacklo_epi64(a1, b1);
    let r3 = _mm512_unpackhi_epi64(a1, b1);
    let u0 = _mm512_shuffle_i32x4::<0x44>(r0, r1);
    let u1 = _mm512_shuffle_i32x4::<0xEE>(r0, r1);
    let u2 = _mm512_shuffle_i32x4::<0x44>(r2, r3);
    let u3 = _mm512_shuffle_i32x4::<0xEE>(r2, r3);
    [
        _mm512_shuffle_i32x4::<0x88>(u0, u2),
        _mm512_shuffle_i32x4::<0xDD>(u0, u2),
        _mm512_shuffle_i32x4::<0x88>(u1, u3),
        _mm512_shuffle_i32x4::<0xDD>(u1, u3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_4x4_ps(
    r0: std::arch::x86_64::__m128,
    r1: std::arch::x86_64::__m128,
    r2: std::arch::x86_64::__m128,
    r3: std::arch::x86_64::__m128,
) -> [std::arch::x86_64::__m128; 4] {
    use std::arch::x86_64::*;
    let t0 = _mm_unpacklo_ps(r0, r1);
    let t1 = _mm_unpackhi_ps(r0, r1);
    let t2 = _mm_unpacklo_ps(r2, r3);
    let t3 = _mm_unpackhi_ps(r2, r3);
    [
        _mm_movelh_ps(t0, t2),
        _mm_movehl_ps(t2, t0),
        _mm_movelh_ps(t1, t3),
        _mm_movehl_ps(t3, t1),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_4x4_epi32(
    r0: std::arch::x86_64::__m128i,
    r1: std::arch::x86_64::__m128i,
    r2: std::arch::x86_64::__m128i,
    r3: std::arch::x86_64::__m128i,
) -> [std::arch::x86_64::__m128i; 4] {
    use std::arch::x86_64::*;
    let t0 = _mm_unpacklo_epi32(r0, r1);
    let t1 = _mm_unpackhi_epi32(r0, r1);
    let t2 = _mm_unpacklo_epi32(r2, r3);
    let t3 = _mm_unpackhi_epi32(r2, r3);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

/// Quantize one 64-float block as four per-16 sub-groups in parallel:
/// returns `(q64: __m512i, sum128_4: __m128i, d_4: __m128)` with one 4-lane IEEE `vdivps`
/// and zero branches (100% bit-exact with scalar per-16 quantization).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn quantize_act16_group_avx512(
    gx: *const f32,
) -> (
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m128i,
    std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;

    let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
    let q_min = _mm512_set1_epi32(-127);
    let q_max = _mm512_set1_epi32(127);

    unsafe {
        let v0 = _mm512_loadu_ps(gx);
        let v1 = _mm512_loadu_ps(gx.add(16));
        let v2 = _mm512_loadu_ps(gx.add(32));
        let v3 = _mm512_loadu_ps(gx.add(48));

        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask));

        let m0_256 = _mm256_max_ps(
            _mm512_castps512_ps256(a0),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a0))),
        );
        let m1_256 = _mm256_max_ps(
            _mm512_castps512_ps256(a1),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a1))),
        );
        let m2_256 = _mm256_max_ps(
            _mm512_castps512_ps256(a2),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a2))),
        );
        let m3_256 = _mm256_max_ps(
            _mm512_castps512_ps256(a3),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a3))),
        );

        let m0 = _mm_max_ps(_mm256_castps256_ps128(m0_256), _mm256_extractf128_ps::<1>(m0_256));
        let m1 = _mm_max_ps(_mm256_castps256_ps128(m1_256), _mm256_extractf128_ps::<1>(m1_256));
        let m2 = _mm_max_ps(_mm256_castps256_ps128(m2_256), _mm256_extractf128_ps::<1>(m2_256));
        let m3 = _mm_max_ps(_mm256_castps256_ps128(m3_256), _mm256_extractf128_ps::<1>(m3_256));

        let [r0, r1, r2, r3] = transpose_4x4_ps(m0, m1, m2, m3);
        let amax4 = _mm_max_ps(_mm_max_ps(r0, r1), _mm_max_ps(r2, r3));

        let d4 = _mm_mul_ps(amax4, _mm_set1_ps(1.0_f32 / 127.0_f32));
        let nz = _mm_cmpgt_ps(amax4, _mm_setzero_ps());
        let inv4 = _mm_and_ps(nz, _mm_div_ps(_mm_set1_ps(127.0_f32), amax4));

        let inv0 = _mm512_broadcastss_ps(inv4);
        let inv1 = _mm512_broadcastss_ps(_mm_permute_ps::<0x55>(inv4));
        let inv2 = _mm512_broadcastss_ps(_mm_permute_ps::<0xAA>(inv4));
        let inv3 = _mm512_broadcastss_ps(_mm_permute_ps::<0xFF>(inv4));

        let q0 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, inv0)), q_min),
            q_max,
        );
        let q1 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, inv1)), q_min),
            q_max,
        );
        let q2 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v2, inv2)), q_min),
            q_max,
        );
        let q3 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v3, inv3)), q_min),
            q_max,
        );

        let mut q64 = _mm512_castsi128_si512(_mm512_cvtsepi32_epi8(q0));
        q64 = _mm512_inserti32x4::<1>(q64, _mm512_cvtsepi32_epi8(q1));
        q64 = _mm512_inserti32x4::<2>(q64, _mm512_cvtsepi32_epi8(q2));
        q64 = _mm512_inserti32x4::<3>(q64, _mm512_cvtsepi32_epi8(q3));

        let s0_256 =
            _mm256_add_epi32(_mm512_castsi512_si256(q0), _mm512_extracti64x4_epi64::<1>(q0));
        let s1_256 =
            _mm256_add_epi32(_mm512_castsi512_si256(q1), _mm512_extracti64x4_epi64::<1>(q1));
        let s2_256 =
            _mm256_add_epi32(_mm512_castsi512_si256(q2), _mm512_extracti64x4_epi64::<1>(q2));
        let s3_256 =
            _mm256_add_epi32(_mm512_castsi512_si256(q3), _mm512_extracti64x4_epi64::<1>(q3));

        let s0 =
            _mm_add_epi32(_mm256_castsi256_si128(s0_256), _mm256_extracti128_si256::<1>(s0_256));
        let s1 =
            _mm_add_epi32(_mm256_castsi256_si128(s1_256), _mm256_extracti128_si256::<1>(s1_256));
        let s2 =
            _mm_add_epi32(_mm256_castsi256_si128(s2_256), _mm256_extracti128_si256::<1>(s2_256));
        let s3 =
            _mm_add_epi32(_mm256_castsi256_si128(s3_256), _mm256_extracti128_si256::<1>(s3_256));

        let [sr0, sr1, sr2, sr3] = transpose_4x4_epi32(s0, s1, s2, s3);
        let sum4 = _mm_add_epi32(_mm_add_epi32(sr0, sr1), _mm_add_epi32(sr2, sr3));
        let s128_4 = _mm_slli_epi32::<7>(sum4);
        (q64, s128_4, d4)
    }
}

/// Write one 64-weight group for `P = 4` tokens purely in AVX-512/XMM registers (`384 B`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn write_panel_group16_p4_avx512(
    dst: *mut u8,
    q_vecs: [std::arch::x86_64::__m512i; 4],
    s_vecs: [std::arch::x86_64::__m128i; 4],
    d_vecs: [std::arch::x86_64::__m128; 4],
) {
    use std::arch::x86_64::*;

    let (q_t, s_t, d_t) = unsafe {
        (
            transpose_4x16_u32_avx512(q_vecs[0], q_vecs[1], q_vecs[2], q_vecs[3]),
            transpose_4x4_epi32(s_vecs[0], s_vecs[1], s_vecs[2], s_vecs[3]),
            transpose_4x4_ps(d_vecs[0], d_vecs[1], d_vecs[2], d_vecs[3]),
        )
    };
    let zero128 = _mm_setzero_si128();
    unsafe {
        for sub in 0..4 {
            let cur = dst.add(sub * 96);
            _mm512_storeu_si512(cur as *mut __m512i, q_t[sub]);
            _mm_storeu_si128(cur.add(64) as *mut __m128i, _mm_sub_epi32(zero128, s_t[sub]));
            _mm_storeu_ps(cur.add(80) as *mut f32, d_t[sub]);
        }
    }
}

/// Write one 64-weight group for `P in 1..=3` tokens into `dst` (`96 * P` bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn write_panel_group16_small_avx512(
    dst: *mut u8,
    p: usize,
    q_vecs: &[std::arch::x86_64::__m512i; ACT_PANEL_MAX_P],
    s_vecs: &[std::arch::x86_64::__m128i; ACT_PANEL_MAX_P],
    d_vecs: &[std::arch::x86_64::__m128; ACT_PANEL_MAX_P],
) {
    use std::arch::x86_64::*;

    let mut q_arr = [[0i32; 16]; ACT_PANEL_MAX_P];
    let mut s_arr = [[0i32; 4]; ACT_PANEL_MAX_P];
    let mut d_arr = [[0.0_f32; 4]; ACT_PANEL_MAX_P];
    unsafe {
        for s in 0..p {
            _mm512_storeu_si512(q_arr[s].as_mut_ptr() as *mut __m512i, q_vecs[s]);
            _mm_storeu_si128(s_arr[s].as_mut_ptr() as *mut __m128i, s_vecs[s]);
            _mm_storeu_ps(d_arr[s].as_mut_ptr(), d_vecs[s]);
        }
        let mut cur = dst;
        for sub in 0..4 {
            for qq in 0..4 {
                let q_idx = sub * 4 + qq;
                for row in q_arr.iter().take(p) {
                    std::ptr::write_unaligned(cur as *mut i32, row[q_idx]);
                    cur = cur.add(4);
                }
            }
            for s_row in s_arr.iter().take(p) {
                std::ptr::write_unaligned(cur as *mut i32, -s_row[sub]);
                cur = cur.add(4);
            }
            for d_row in d_arr.iter().take(p) {
                std::ptr::write_unaligned(cur as *mut f32, d_row[sub]);
                cur = cur.add(4);
            }
        }
    }
}

/// Packed token micro-panels (`width <= 4`) with sequential per-16 layout (`neg_sum128` pre-negated).
/// Each 64-weight block occupies `96 * P` contiguous bytes per panel so AVX-512 kernels walk one pointer
/// with zero `cols` stride, zero power-of-2 L1d conflicts, and zero per-chunk gather copies.
#[derive(Default)]
struct QuantAct16Panels {
    bytes: Vec<u8>,
    descs: Vec<PanelDesc>,
    spec_ranges: Vec<(usize, usize)>,
}

impl QuantAct16Panels {
    fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.descs.clear();
        self.spec_ranges.clear();
    }

    fn plan_tokens(&mut self, ng: usize, tok_off: usize, n_tok: usize, indexed: bool) -> (usize, usize) {
        debug_assert!(n_tok >= 2);
        let start = self.descs.len();
        let mut cur_off = self
            .descs
            .last()
            .map_or(0, |d| d.byte_off + ng * ACT_PANEL_GROUP_BYTES * d.width);
        let mut push_desc = |local_s: usize, width: usize| {
            self.descs.push(PanelDesc {
                byte_off: cur_off,
                width,
                tok_off: tok_off + local_s,
                indexed,
            });
            cur_off += ng * ACT_PANEL_GROUP_BYTES * width;
        };
        let mut s0 = 0usize;
        let mut rem = n_tok;
        while rem > 6 {
            push_desc(s0, ACT_PANEL_MAX_P);
            s0 += ACT_PANEL_MAX_P;
            rem -= ACT_PANEL_MAX_P;
        }
        match rem {
            0 => {}
            1..=4 => push_desc(s0, rem),
            5 => {
                push_desc(s0, 3);
                push_desc(s0 + 3, 2);
            }
            6 => {
                push_desc(s0, 3);
                push_desc(s0 + 3, 3);
            }
            _ => unreachable!(),
        }
        (start, self.descs.len() - start)
    }

    fn fill_planned(&mut self, src: &QuantAct16, tok_indices: &[usize]) {
        self.fill_planned_inner(src, tok_indices, true);
    }

    fn fill_planned_inner(&mut self, src: &QuantAct16, tok_indices: &[usize], parallel: bool) {
        let ng = src.cols / W8_GROUP;
        let total_bytes = self
            .descs
            .last()
            .map_or(0, |d| d.byte_off + ng * ACT_PANEL_GROUP_BYTES * d.width);
        if total_bytes == 0 {
            return;
        }
        self.bytes.reserve(total_bytes);
        let dst_base = SendU8MutPtr(self.bytes.spare_capacity_mut().as_mut_ptr() as *mut u8);
        let cols = src.cols;
        let n16 = ng * 4;
        let q_src = src.q.as_ptr() as usize;
        let d_src = src.d.as_ptr() as usize;
        let s_src = src.sum128.as_ptr() as usize;
        let descs = self.descs.as_slice();
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = has_avx512f();

        let write_panel_range = |di: usize, g_start: usize, g_end: usize| {
            let pd = descs[di];
            let p = pd.width;
            let mut toks = [0usize; ACT_PANEL_MAX_P];
            if pd.indexed {
                for (s, slot) in toks[..p].iter_mut().enumerate() {
                    *slot = tok_indices[pd.tok_off + s];
                }
            } else {
                for (s, slot) in toks[..p].iter_mut().enumerate() {
                    *slot = pd.tok_off + s;
                }
            }
            let qp = q_src as *const i8;
            let dp = d_src as *const f32;
            let sp = s_src as *const i32;
            let stride = ACT_PANEL_GROUP_BYTES * p;
            let base_dst = unsafe { { dst_base }.0.add(pd.byte_off) };

            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe {
                    pack_panel_range_from_act_avx512(
                        qp, dp, sp, cols, n16, &toks, p, g_start, g_end, base_dst,
                    );
                }
                return;
            }
            for g in g_start..g_end {
                let k_base = g * W8_GROUP;
                let mut dst = unsafe { base_dst.add(g * stride) };
                for sub in 0..4 {
                    let sub_idx = g * 4 + sub;
                    let sub_k = k_base + sub * 16;
                    unsafe {
                        for qq in 0..4 {
                            let x_off = sub_k + qq * 4;
                            for &tok in &toks[..p] {
                                let x4 = std::ptr::read_unaligned(
                                    qp.add(tok * cols + x_off) as *const i32,
                                );
                                std::ptr::write_unaligned(dst as *mut i32, x4);
                                dst = dst.add(4);
                            }
                        }
                        for &tok in &toks[..p] {
                            let neg_s128 = -*sp.add(tok * n16 + sub_idx);
                            std::ptr::write_unaligned(dst as *mut i32, neg_s128);
                            dst = dst.add(4);
                        }
                        for &tok in &toks[..p] {
                            let dv = *dp.add(tok * n16 + sub_idx);
                            std::ptr::write_unaligned(dst as *mut f32, dv);
                            dst = dst.add(4);
                        }
                    }
                }
            }
        };

        if parallel && total_bytes >= 16_384 {
            let n_threads = pool::num_threads();
            if descs.len() >= n_threads {
                pool::parallel_for_dynamic(descs.len(), |di| write_panel_range(di, 0, ng));
            } else if ng >= 8 {
                let g_splits = n_threads.div_ceil(descs.len()).clamp(2, ng / 4);
                pool::parallel_for_dynamic(descs.len() * g_splits, |ti| {
                    let di = ti / g_splits;
                    let gi = ti % g_splits;
                    let g_start = (gi * ng) / g_splits;
                    let g_end = ((gi + 1) * ng) / g_splits;
                    write_panel_range(di, g_start, g_end);
                });
            } else {
                for di in 0..descs.len() {
                    write_panel_range(di, 0, ng);
                }
            }
        } else {
            for di in 0..descs.len() {
                write_panel_range(di, 0, ng);
            }
        }
        // SAFETY: Every byte in `[0..total_bytes)` across all planned panels was initialized above.
        unsafe { self.bytes.set_len(total_bytes) };
    }

    /// Single-pass fused FP32 quantization + SIMD panel packing for contiguous batches (`batch >= 2`),
    /// eliminating the intermediate `QuantAct16` pass and saving one thread-pool barrier per projection.
    fn pack_f32_contiguous(&mut self, x_batch: &[f32], batch: usize, cols: usize) {
        self.pack_f32_inner(x_batch, batch, cols, None, true);
    }

    #[cfg(target_arch = "x86_64")]
    fn pack_f32_contiguous_seq(&mut self, x_batch: &[f32], batch: usize, cols: usize) {
        self.pack_f32_inner(x_batch, batch, cols, None, false);
    }

    #[cfg(target_arch = "x86_64")]
    fn pack_f32_indexed_seq(&mut self, x_all: &[f32], cols: usize, tok_indices: &[usize]) {
        self.pack_f32_inner(x_all, tok_indices.len(), cols, Some(tok_indices), false);
    }

    fn pack_f32_inner(
        &mut self,
        x_all: &[f32],
        batch: usize,
        cols: usize,
        tok_indices: Option<&[usize]>,
        parallel: bool,
    ) {
        assert!(cols.is_multiple_of(W8_GROUP) && cols > 0);
        if tok_indices.is_none() {
            assert_eq!(x_all.len(), batch * cols);
        }
        self.clear();
        let ng = cols / W8_GROUP;
        let _ = self.plan_tokens(ng, 0, batch, tok_indices.is_some());
        let total_bytes = self
            .descs
            .last()
            .map_or(0, |d| d.byte_off + ng * ACT_PANEL_GROUP_BYTES * d.width);
        if total_bytes == 0 {
            return;
        }
        self.bytes.reserve(total_bytes);
        let dst_base = SendU8MutPtr(self.bytes.spare_capacity_mut().as_mut_ptr() as *mut u8);
        let x_ptr_raw = x_all.as_ptr() as usize;
        let descs = self.descs.as_slice();
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = has_avx512f();

        let pack_range = |di: usize, g_start: usize, g_end: usize| {
            let pd = descs[di];
            let p = pd.width;
            let mut toks = [0usize; ACT_PANEL_MAX_P];
            if let Some(idxs) = tok_indices {
                for (s, slot) in toks[..p].iter_mut().enumerate() {
                    *slot = idxs[pd.tok_off + s];
                }
            } else {
                for (s, slot) in toks[..p].iter_mut().enumerate() {
                    *slot = pd.tok_off + s;
                }
            }
            let xp = x_ptr_raw as *const f32;
            let base_dst = unsafe { { dst_base }.0.add(pd.byte_off) };
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe {
                    pack_panel_range_from_f32_avx512(
                        xp, cols, &toks, p, g_start, g_end, base_dst,
                    );
                }
                return;
            }
            let stride = ACT_PANEL_GROUP_BYTES * p;
            let mut q_tmp = [[0i8; W8_GROUP]; ACT_PANEL_MAX_P];
            let mut neg_s_tmp = [[0i32; ACT_PANEL_MAX_P]; 4];
            let mut d_tmp = [[0.0_f32; ACT_PANEL_MAX_P]; 4];
            for g in g_start..g_end {
                for s in 0..p {
                    let row = unsafe {
                        std::slice::from_raw_parts(
                            xp.add(toks[s] * cols + g * W8_GROUP),
                            W8_GROUP,
                        )
                    };
                    let mut d4 = [0.0_f32; 4];
                    let mut s4 = [0i32; 4];
                    quantize_act16_row_scalar(row, &mut q_tmp[s], &mut d4, &mut s4);
                    for sub in 0..4 {
                        neg_s_tmp[sub][s] = -s4[sub];
                        d_tmp[sub][s] = d4[sub];
                    }
                }
                let mut dst = unsafe { base_dst.add(g * stride) };
                unsafe {
                    for sub in 0..4 {
                        for qq in 0..4 {
                            let x_off = sub * 16 + qq * 4;
                            for row in q_tmp.iter().take(p) {
                                let x4 = std::ptr::read_unaligned(
                                    row.as_ptr().add(x_off) as *const i32,
                                );
                                std::ptr::write_unaligned(dst as *mut i32, x4);
                                dst = dst.add(4);
                            }
                        }
                        std::ptr::copy_nonoverlapping(
                            neg_s_tmp[sub].as_ptr() as *const u8,
                            dst,
                            p * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            d_tmp[sub].as_ptr() as *const u8,
                            dst.add(p * 4),
                            p * 4,
                        );
                        dst = dst.add(p * 8);
                    }
                }
            }
        };

        if parallel && batch * cols >= 4_096 {
            let n_threads = pool::num_threads();
            if descs.len() >= n_threads {
                pool::parallel_for_dynamic(descs.len(), |di| pack_range(di, 0, ng));
            } else if ng >= 4 {
                let g_splits = n_threads.div_ceil(descs.len()).clamp(2, ng / 2);
                pool::parallel_for_dynamic(descs.len() * g_splits, |ti| {
                    let di = ti / g_splits;
                    let gi = ti % g_splits;
                    let g_start = (gi * ng) / g_splits;
                    let g_end = ((gi + 1) * ng) / g_splits;
                    pack_range(di, g_start, g_end);
                });
            } else {
                for di in 0..descs.len() {
                    pack_range(di, 0, ng);
                }
            }
        } else {
            for di in 0..descs.len() {
                pack_range(di, 0, ng);
            }
        }
        // SAFETY: Every byte in `[0..total_bytes)` across all planned panels was initialized above.
        unsafe { self.bytes.set_len(total_bytes) };
    }

    fn pack_contiguous(&mut self, src: &QuantAct16, t_start: usize, n_tok: usize) {
        self.clear();
        let ng = src.cols / W8_GROUP;
        let _ = self.plan_tokens(ng, t_start, n_tok, false);
        self.fill_planned(src, &[]);
    }

    #[cfg(target_arch = "x86_64")]
    fn pack_contiguous_seq(&mut self, src: &QuantAct16, t_start: usize, n_tok: usize) {
        self.clear();
        let ng = src.cols / W8_GROUP;
        let _ = self.plan_tokens(ng, t_start, n_tok, false);
        self.fill_planned_inner(src, &[], false);
    }

    #[cfg(target_arch = "x86_64")]
    fn pack_indexed_seq(&mut self, src: &QuantAct16, tok_indices: &[usize]) {
        self.clear();
        let ng = src.cols / W8_GROUP;
        let _ = self.plan_tokens(ng, 0, tok_indices.len(), true);
        self.fill_planned_inner(src, tok_indices, false);
    }

    fn pack_specs_contiguous(&mut self, src: &QuantAct16, specs: &[(usize, usize, usize)]) {
        self.clear();
        let ng = src.cols / W8_GROUP;
        self.spec_ranges.reserve(specs.len());
        for &(_, tok_off, n_tok) in specs {
            if n_tok >= 2 {
                let r = self.plan_tokens(ng, tok_off, n_tok, false);
                self.spec_ranges.push(r);
            } else {
                self.spec_ranges.push((0, 0));
            }
        }
        self.fill_planned(src, &[]);
    }

    fn pack_specs_indexed(
        &mut self,
        src: &QuantAct16,
        specs: &[(usize, usize, usize)],
        tok_indices: &[usize],
    ) {
        self.clear();
        let ng = src.cols / W8_GROUP;
        self.spec_ranges.reserve(specs.len());
        for &(_, tok_off, n_tok) in specs {
            if n_tok >= 2 {
                let r = self.plan_tokens(ng, tok_off, n_tok, true);
                self.spec_ranges.push(r);
            } else {
                self.spec_ranges.push((0, 0));
            }
        }
        self.fill_planned(src, tok_indices);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_panel_range_from_act_avx512(
    qp: *const i8,
    dp: *const f32,
    sp: *const i32,
    cols: usize,
    n16: usize,
    toks: &[usize; ACT_PANEL_MAX_P],
    p: usize,
    g_start: usize,
    g_end: usize,
    base_dst: *mut u8,
) {
    use std::arch::x86_64::*;

    let stride = ACT_PANEL_GROUP_BYTES * p;
    if p == 4 {
        let (t0, t1, t2, t3) = (toks[0], toks[1], toks[2], toks[3]);
        for g in g_start..g_end {
            let k_base = g * W8_GROUP;
            let sub0 = g * 4;
            unsafe {
                let q_vecs = [
                    _mm512_loadu_si512(qp.add(t0 * cols + k_base) as *const __m512i),
                    _mm512_loadu_si512(qp.add(t1 * cols + k_base) as *const __m512i),
                    _mm512_loadu_si512(qp.add(t2 * cols + k_base) as *const __m512i),
                    _mm512_loadu_si512(qp.add(t3 * cols + k_base) as *const __m512i),
                ];
                let s_vecs = [
                    _mm_loadu_si128(sp.add(t0 * n16 + sub0) as *const __m128i),
                    _mm_loadu_si128(sp.add(t1 * n16 + sub0) as *const __m128i),
                    _mm_loadu_si128(sp.add(t2 * n16 + sub0) as *const __m128i),
                    _mm_loadu_si128(sp.add(t3 * n16 + sub0) as *const __m128i),
                ];
                let d_vecs = [
                    _mm_loadu_ps(dp.add(t0 * n16 + sub0)),
                    _mm_loadu_ps(dp.add(t1 * n16 + sub0)),
                    _mm_loadu_ps(dp.add(t2 * n16 + sub0)),
                    _mm_loadu_ps(dp.add(t3 * n16 + sub0)),
                ];
                write_panel_group16_p4_avx512(base_dst.add(g * stride), q_vecs, s_vecs, d_vecs);
            }
        }
        return;
    }

    let zero512 = _mm512_setzero_si512();
    let zero128i = _mm_setzero_si128();
    let zero128f = _mm_setzero_ps();
    for g in g_start..g_end {
        let k_base = g * W8_GROUP;
        let sub0 = g * 4;
        let mut q_vecs = [zero512; ACT_PANEL_MAX_P];
        let mut s_vecs = [zero128i; ACT_PANEL_MAX_P];
        let mut d_vecs = [zero128f; ACT_PANEL_MAX_P];
        unsafe {
            for s in 0..p {
                let tok = toks[s];
                q_vecs[s] = _mm512_loadu_si512(qp.add(tok * cols + k_base) as *const __m512i);
                s_vecs[s] = _mm_loadu_si128(sp.add(tok * n16 + sub0) as *const __m128i);
                d_vecs[s] = _mm_loadu_ps(dp.add(tok * n16 + sub0));
            }
            write_panel_group16_small_avx512(
                base_dst.add(g * stride),
                p,
                &q_vecs,
                &s_vecs,
                &d_vecs,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_panel_range_from_f32_avx512(
    xp: *const f32,
    cols: usize,
    toks: &[usize; ACT_PANEL_MAX_P],
    p: usize,
    g_start: usize,
    g_end: usize,
    base_dst: *mut u8,
) {
    use std::arch::x86_64::*;

    let stride = ACT_PANEL_GROUP_BYTES * p;
    if p == 4 {
        let x0 = unsafe { xp.add(toks[0] * cols) };
        let x1 = unsafe { xp.add(toks[1] * cols) };
        let x2 = unsafe { xp.add(toks[2] * cols) };
        let x3 = unsafe { xp.add(toks[3] * cols) };
        for g in g_start..g_end {
            let k_base = g * W8_GROUP;
            unsafe {
                let (q0, s0, d0) = quantize_act16_group_avx512(x0.add(k_base));
                let (q1, s1, d1) = quantize_act16_group_avx512(x1.add(k_base));
                let (q2, s2, d2) = quantize_act16_group_avx512(x2.add(k_base));
                let (q3, s3, d3) = quantize_act16_group_avx512(x3.add(k_base));
                write_panel_group16_p4_avx512(
                    base_dst.add(g * stride),
                    [q0, q1, q2, q3],
                    [s0, s1, s2, s3],
                    [d0, d1, d2, d3],
                );
            }
        }
        return;
    }

    let zero512 = _mm512_setzero_si512();
    let zero128i = _mm_setzero_si128();
    let zero128f = _mm_setzero_ps();
    for g in g_start..g_end {
        let k_base = g * W8_GROUP;
        let mut q_vecs = [zero512; ACT_PANEL_MAX_P];
        let mut s_vecs = [zero128i; ACT_PANEL_MAX_P];
        let mut d_vecs = [zero128f; ACT_PANEL_MAX_P];
        unsafe {
            for s in 0..p {
                let (qv, sv, dv) =
                    quantize_act16_group_avx512(xp.add(toks[s] * cols + k_base));
                q_vecs[s] = qv;
                s_vecs[s] = sv;
                d_vecs[s] = dv;
            }
            write_panel_group16_small_avx512(
                base_dst.add(g * stride),
                p,
                &q_vecs,
                &s_vecs,
                &d_vecs,
            );
        }
    }
}

#[derive(Default)]
struct ActScratch {
    act: QuantAct16,
    panels: QuantAct16Panels,
}

impl ActScratch {
    fn new() -> Self {
        Self::default()
    }
}

#[derive(Default)]
struct FusedMoeTls {
    #[cfg(target_arch = "x86_64")]
    gu_panels: QuantAct16Panels,
    #[cfg(target_arch = "x86_64")]
    dn_act: QuantAct16,
    #[cfg(target_arch = "x86_64")]
    dn_panels: QuantAct16Panels,
    gu_buf: Vec<f32>,
    dn_in_buf: Vec<f32>,
    sh_up_buf: Vec<f32>,
    sh_out_buf: Vec<f32>,
    w_tile: Vec<f32>,
}

#[derive(Clone, Copy)]
enum FusedMoeTask {
    Shared {
        tok_start: usize,
        n_tok: usize,
    },
    Expert {
        exp_idx: usize,
        tok_off: usize,
        n_tok: usize,
    },
}

type ExpertTask = (usize, usize, usize, usize, usize, usize);

thread_local! {
    static ACT_SCRATCH_0: RefCell<ActScratch> = RefCell::new(ActScratch::new());
    static ACT_SCRATCH_1: RefCell<ActScratch> = RefCell::new(ActScratch::new());
    static W_TILE_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static EXPERT_TASKS_TLS: RefCell<Vec<ExpertTask>> = const { RefCell::new(Vec::new()) };
    static FUSED_TASKS_TLS: RefCell<Vec<(usize, usize, usize)>> =
        const { RefCell::new(Vec::new()) };
    static FUSED_MOE_TASKS_TLS: RefCell<Vec<FusedMoeTask>> = const { RefCell::new(Vec::new()) };
    static FUSED_MOE_TLS: RefCell<FusedMoeTls> = RefCell::new(FusedMoeTls::default());
    static HC_UP_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static BF16_ACT_0: RefCell<Bf16ActBuf> = RefCell::new(Bf16ActBuf::default());
    static BF16_ACT_1: RefCell<Bf16ActBuf> = RefCell::new(Bf16ActBuf::default());
    static BF16_EXPERTS_ACT: RefCell<Bf16ExpertsActBuf> =
        RefCell::new(Bf16ExpertsActBuf::default());
    static BF16_ACC_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
struct Bf16ActGuard {
    slot: u8,
    buf: Bf16ActBuf,
}

#[cfg(target_arch = "x86_64")]
impl Bf16ActGuard {
    fn take(slot: u8) -> Self {
        let buf = match slot {
            0 => BF16_ACT_0.with(|c| std::mem::take(&mut *c.borrow_mut())),
            1 => BF16_ACT_1.with(|c| std::mem::take(&mut *c.borrow_mut())),
            _ => Bf16ActBuf::default(),
        };
        Self { slot, buf }
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for Bf16ActGuard {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        match self.slot {
            0 => BF16_ACT_0.with(|c| *c.borrow_mut() = buf),
            1 => BF16_ACT_1.with(|c| *c.borrow_mut() = buf),
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
struct Bf16ExpertsActGuard(Bf16ExpertsActBuf);

#[cfg(target_arch = "x86_64")]
impl Bf16ExpertsActGuard {
    fn take() -> Self {
        Self(BF16_EXPERTS_ACT.with(|c| std::mem::take(&mut *c.borrow_mut())))
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for Bf16ExpertsActGuard {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.0);
        BF16_EXPERTS_ACT.with(|c| *c.borrow_mut() = buf);
    }
}

struct ActScratchGuard {
    slot: u8,
    act: QuantAct16,
    panels: QuantAct16Panels,
}

impl ActScratchGuard {
    fn take(slot: u8) -> Self {
        let scratch = match slot {
            0 => ACT_SCRATCH_0.with(|c| std::mem::take(&mut *c.borrow_mut())),
            1 => ACT_SCRATCH_1.with(|c| std::mem::take(&mut *c.borrow_mut())),
            _ => ActScratch::new(),
        };
        Self {
            slot,
            act: scratch.act,
            panels: scratch.panels,
        }
    }
}

impl Drop for ActScratchGuard {
    fn drop(&mut self) {
        let scratch = ActScratch {
            act: std::mem::take(&mut self.act),
            panels: std::mem::take(&mut self.panels),
        };
        match self.slot {
            0 => ACT_SCRATCH_0.with(|c| *c.borrow_mut() = scratch),
            1 => ACT_SCRATCH_1.with(|c| *c.borrow_mut() = scratch),
            _ => {}
        }
    }
}

#[inline]
pub fn quantize_act16_row(x: &[f32], q: &mut [i8], d: &mut [f32], sum128: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512f() {
        // SAFETY: Runtime check above guarantees AVX-512F.
        unsafe { quantize_act16_row_avx512(x, q, d, sum128) };
        return;
    }
    quantize_act16_row_scalar(x, q, d, sum128);
}

fn quantize_act16_row_scalar(x: &[f32], q: &mut [i8], d: &mut [f32], sum128: &mut [i32]) {
    let n16 = x.len() / 16;
    assert_eq!(q.len(), n16 * 16);
    assert_eq!(d.len(), n16);
    assert_eq!(sum128.len(), n16);
    for b in 0..n16 {
        let v = &x[b * 16..(b + 1) * 16];
        let mut amax = 0.0_f32;
        for &val in v {
            let a = val.abs();
            if a > amax {
                amax = a;
            }
        }
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        d[b] = amax / 127.0;
        let mut s = 0_i32;
        for i in 0..16 {
            let qi = (v[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
            q[b * 16 + i] = qi as i8;
            s += qi;
        }
        sum128[b] = s << 7;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn quantize_act16_row_avx512(x: &[f32], q: &mut [i8], d: &mut [f32], sum128: &mut [i32]) {
    use std::arch::x86_64::*;

    let ng = x.len() / W8_GROUP;
    debug_assert_eq!(q.len(), ng * W8_GROUP);
    debug_assert_eq!(d.len(), ng * 4);
    debug_assert_eq!(sum128.len(), ng * 4);

    let x_ptr = x.as_ptr();
    let q_ptr = q.as_mut_ptr();
    let d_ptr = d.as_mut_ptr();
    let s_ptr = sum128.as_mut_ptr();

    for g in 0..ng {
        unsafe {
            let (q64, s4, d4) = quantize_act16_group_avx512(x_ptr.add(g * W8_GROUP));
            _mm512_storeu_si512(q_ptr.add(g * W8_GROUP) as *mut __m512i, q64);
            _mm_storeu_ps(d_ptr.add(g * 4), d4);
            _mm_storeu_si128(s_ptr.add(g * 4) as *mut __m128i, s4);
        }
    }
}

/// Scalar `32x64` W8R16 block packer for one 32-row group (`[0..ng]`).
/// Layout per `2112B` block (33 cache lines, monotonic forward order):
/// - `q in 0..16`: `[q*128 .. q*128+64]` = rows `0..16` quad `q` (`w ^ 0x80`),
///   `[q*128+64 .. q*128+128]` = rows `16..32` quad `q` (`w ^ 0x80`).
/// - `[2048 .. 2080]`: 16x `u16` LE BF16 scales for rows `0..16`.
/// - `[2080 .. 2112]`: 16x `u16` LE BF16 scales for rows `16..32`.
unsafe fn pack_w8r16_group_scalar(
    src_e: *const u8,
    dst_g: *mut u8,
    rows: usize,
    r_base: usize,
    rb: usize,
    ng: usize,
) {
    for g in 0..ng {
        unsafe {
            let blk_dst = dst_g.add(g * W8R16_BLOCK_BYTES);
            let g_off = g * W8_BLOCK_BYTES;
            for r in 0..32 {
                let row_idx = r_base + r;
                let half = r >> 4;
                let lane = r & 15;
                if row_idx < rows {
                    let s_ptr = src_e.add(row_idx * rb + g_off);
                    let s_bits = std::ptr::read_unaligned(s_ptr as *const [u8; 2]);
                    std::ptr::write_unaligned(blk_dst.add(2048 + r * 2) as *mut [u8; 2], s_bits);
                    let q_src = s_ptr.add(2);
                    for q in 0..16 {
                        let w4 = u32::from_ne_bytes(std::ptr::read_unaligned(
                            q_src.add(q * 4) as *const [u8; 4],
                        ));
                        let u4 = w4 ^ 0x8080_8080;
                        std::ptr::write_unaligned(
                            blk_dst.add(q * 128 + half * 64 + lane * 4) as *mut [u8; 4],
                            u4.to_ne_bytes(),
                        );
                    }
                } else {
                    std::ptr::write_unaligned(blk_dst.add(2048 + r * 2) as *mut u16, 0);
                    for q in 0..16 {
                        std::ptr::write_unaligned(
                            blk_dst.add(q * 128 + half * 64 + lane * 4) as *mut u32,
                            0x8080_8080,
                        );
                    }
                }
            }
        }
    }
}

/// In-register `16x16` `u32` transpose of 16 AVX-512 vectors (`rows -> quads`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_16x16_u32_avx512(
    v: [std::arch::x86_64::__m512i; 16],
) -> [std::arch::x86_64::__m512i; 16] {
    use std::arch::x86_64::*;

    // Stage 1: 32-bit unpack pairs within 128-bit lanes.
    let mut t0 = [_mm512_setzero_si512(); 16];
    for k in 0..8 {
        t0[2 * k] = _mm512_unpacklo_epi32(v[2 * k], v[2 * k + 1]);
        t0[2 * k + 1] = _mm512_unpackhi_epi32(v[2 * k], v[2 * k + 1]);
    }
    // Stage 2: 64-bit unpack within 128-bit lanes.
    let mut t1 = [_mm512_setzero_si512(); 16];
    for j in 0..4 {
        t1[4 * j] = _mm512_unpacklo_epi64(t0[4 * j], t0[4 * j + 2]);
        t1[4 * j + 1] = _mm512_unpackhi_epi64(t0[4 * j], t0[4 * j + 2]);
        t1[4 * j + 2] = _mm512_unpacklo_epi64(t0[4 * j + 1], t0[4 * j + 3]);
        t1[4 * j + 3] = _mm512_unpackhi_epi64(t0[4 * j + 1], t0[4 * j + 3]);
    }
    // Stage 3 & 4: 128-bit lane shuffles across 4-row groups.
    let mut out = [_mm512_setzero_si512(); 16];
    for c in 0..4 {
        let a = t1[c];
        let b = t1[4 + c];
        let cc = t1[8 + c];
        let d = t1[12 + c];
        let u0 = _mm512_shuffle_i32x4::<0x44>(a, b);
        let u1 = _mm512_shuffle_i32x4::<0xEE>(a, b);
        let u2 = _mm512_shuffle_i32x4::<0x44>(cc, d);
        let u3 = _mm512_shuffle_i32x4::<0xEE>(cc, d);
        out[c] = _mm512_shuffle_i32x4::<0x88>(u0, u2);
        out[4 + c] = _mm512_shuffle_i32x4::<0xDD>(u0, u2);
        out[8 + c] = _mm512_shuffle_i32x4::<0x88>(u1, u3);
        out[12 + c] = _mm512_shuffle_i32x4::<0xDD>(u1, u3);
    }
    out
}

/// AVX-512 in-register `16x16` u32 transpose + 64B non-temporal stream store packer.
/// Requires `dst_g` to be 64-byte aligned (guaranteed by mmap + `W8R16_BLOCK_BYTES == 33 * 64`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pack_w8r16_group_avx512(
    src_e: *const u8,
    dst_g: *mut u8,
    rows: usize,
    r_base: usize,
    rb: usize,
    ng: usize,
) {
    use std::arch::x86_64::*;

    debug_assert!((dst_g as usize).is_multiple_of(64));
    let xor_mask = _mm512_set1_epi32(0x8080_8080_u32 as i32);
    let valid_lo = rows.saturating_sub(r_base).min(16);
    let valid_hi = rows.saturating_sub(r_base + 16).min(16);

    if valid_lo == 16 && valid_hi == 16 {
        let mut lo_ptrs = [std::ptr::null::<u8>(); 16];
        let mut hi_ptrs = [std::ptr::null::<u8>(); 16];
        for r in 0..16 {
            unsafe {
                lo_ptrs[r] = src_e.add((r_base + r) * rb);
                hi_ptrs[r] = src_e.add((r_base + 16 + r) * rb);
            }
        }
        for g in 0..ng {
            unsafe {
                let blk_dst = dst_g.add(g * W8R16_BLOCK_BYTES);
                let g_off = g * W8_BLOCK_BYTES;
                let mut scales = [0u16; 32];

                let mut v_lo = [_mm512_setzero_si512(); 16];
                for r in 0..16 {
                    let s_ptr = lo_ptrs[r].add(g_off);
                    scales[r] = std::ptr::read_unaligned(s_ptr as *const u16);
                    let w = _mm512_loadu_si512(s_ptr.add(2) as *const __m512i);
                    v_lo[r] = _mm512_xor_si512(w, xor_mask);
                }
                let out_lo = transpose_16x16_u32_avx512(v_lo);
                for (q, &vec) in out_lo.iter().enumerate() {
                    _mm512_stream_si512(blk_dst.add(q * 128) as *mut __m512i, vec);
                }

                let mut v_hi = [_mm512_setzero_si512(); 16];
                for r in 0..16 {
                    let s_ptr = hi_ptrs[r].add(g_off);
                    scales[16 + r] = std::ptr::read_unaligned(s_ptr as *const u16);
                    let w = _mm512_loadu_si512(s_ptr.add(2) as *const __m512i);
                    v_hi[r] = _mm512_xor_si512(w, xor_mask);
                }
                let out_hi = transpose_16x16_u32_avx512(v_hi);
                for (q, &vec) in out_hi.iter().enumerate() {
                    _mm512_stream_si512(blk_dst.add(q * 128 + 64) as *mut __m512i, vec);
                }

                let sv = _mm512_loadu_si512(scales.as_ptr() as *const __m512i);
                _mm512_stream_si512(blk_dst.add(2048) as *mut __m512i, sv);
            }
        }
        _mm_sfence();
        return;
    }

    for g in 0..ng {
        unsafe {
            let blk_dst = dst_g.add(g * W8R16_BLOCK_BYTES);
            let g_off = g * W8_BLOCK_BYTES;
            let mut scales = [0u16; 32];

            // Lower 16 rows (`r_base .. r_base + 16`).
            let mut v_lo = [xor_mask; 16];
            for r in 0..valid_lo {
                let s_ptr = src_e.add((r_base + r) * rb + g_off);
                scales[r] = std::ptr::read_unaligned(s_ptr as *const u16);
                let w = _mm512_loadu_si512(s_ptr.add(2) as *const __m512i);
                v_lo[r] = _mm512_xor_si512(w, xor_mask);
            }
            let out_lo = transpose_16x16_u32_avx512(v_lo);
            for (q, &vec) in out_lo.iter().enumerate() {
                _mm512_stream_si512(blk_dst.add(q * 128) as *mut __m512i, vec);
            }

            // Upper 16 rows (`r_base + 16 .. r_base + 32`).
            if valid_hi > 0 {
                let mut v_hi = [xor_mask; 16];
                for r in 0..valid_hi {
                    let s_ptr = src_e.add((r_base + 16 + r) * rb + g_off);
                    scales[16 + r] = std::ptr::read_unaligned(s_ptr as *const u16);
                    let w = _mm512_loadu_si512(s_ptr.add(2) as *const __m512i);
                    v_hi[r] = _mm512_xor_si512(w, xor_mask);
                }
                let out_hi = transpose_16x16_u32_avx512(v_hi);
                for (q, &vec) in out_hi.iter().enumerate() {
                    _mm512_stream_si512(blk_dst.add(q * 128 + 64) as *mut __m512i, vec);
                }
            } else {
                for q in 0..16 {
                    _mm512_stream_si512(blk_dst.add(q * 128 + 64) as *mut __m512i, xor_mask);
                }
            }

            let sv = _mm512_loadu_si512(scales.as_ptr() as *const __m512i);
            _mm512_stream_si512(blk_dst.add(2048) as *mut __m512i, sv);
        }
    }
    _mm_sfence();
}

/// Load-time 32-row interleaved unsigned-byte VNNI buffer (`w ^ 0x80` + packed BF16 scales).
#[derive(Clone)]
pub struct W8R16Buf {
    mmap: Arc<Mmap>,
    byte_len: usize,
    pub n_row_groups: usize,
    pub n_col_groups: usize,
}

impl W8R16Buf {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.mmap.as_ptr()
    }

    #[inline]
    pub fn expert_bytes(&self) -> usize {
        self.n_row_groups * self.n_col_groups * W8R16_BLOCK_BYTES
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Pack `[num_experts, rows, cols]` from row-major `w8_g64` bytes into anonymous hugepage-backed `w8_r16`.
    pub fn from_w8_g64(src: &[u8], num_experts: usize, rows: usize, cols: usize) -> Self {
        assert!(cols > 0 && cols.is_multiple_of(W8_GROUP));
        let ng = cols / W8_GROUP;
        let rb = ng * W8_BLOCK_BYTES;
        assert_eq!(src.len(), num_experts * rows * rb);
        let n_rg = rows.div_ceil(32);
        let total_groups = num_experts * n_rg;
        let group_bytes = ng * W8R16_BLOCK_BYTES;
        let byte_len = total_groups * group_bytes;

        let mut anon = MmapOptions::new()
            .len(byte_len.max(1))
            .map_anon()
            .expect("failed to mmap anonymous w8_r16 buffer");
        #[cfg(target_os = "linux")]
        let _ = anon.advise(Advice::HugePage);

        let dst_ptr = SendU8MutPtr(anon.as_mut_ptr());
        let src_ptr = src.as_ptr() as usize;
        let e_src_bytes = rows * rb;
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = has_avx512f() && (anon.as_ptr() as usize).is_multiple_of(64);

        let pack_group = |gi: usize| {
            let e = gi / n_rg;
            let rg = gi % n_rg;
            let r_base = rg * 32;
            let src_e = (src_ptr as *const u8).wrapping_add(e * e_src_bytes);
            let dst_g = { dst_ptr }.0.wrapping_add(gi * group_bytes);
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe { pack_w8r16_group_avx512(src_e, dst_g, rows, r_base, rb, ng) };
                return;
            }
            unsafe { pack_w8r16_group_scalar(src_e, dst_g, rows, r_base, rb, ng) };
        };

        if total_groups >= 8 && byte_len >= 131_072 {
            pool::parallel_for_dynamic(total_groups, pack_group);
        } else {
            for gi in 0..total_groups {
                pack_group(gi);
            }
        }

        let mmap = anon.make_read_only().expect("failed to protect w8_r16 mmap");
        Self {
            mmap: Arc::new(mmap),
            byte_len,
            n_row_groups: n_rg,
            n_col_groups: ng,
        }
    }

    /// Decode one row `(expert, row)` of `[num_experts, rows, cols]` from `32x64` BF16-scale
    /// `w8_r16` layout into `dst` (bit-exact with `decode_row_w8_g64`).
    pub fn decode_row(&self, expert: usize, row: usize, cols: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), cols);
        assert_eq!(cols, self.n_col_groups * W8_GROUP);
        let rg = row / 32;
        let local_r = row & 31;
        let half = local_r >> 4;
        let lane = local_r & 15;
        assert!(rg < self.n_row_groups);
        let gi = expert * self.n_row_groups + rg;
        let group_bytes = self.n_col_groups * W8R16_BLOCK_BYTES;
        let grp_off = gi * group_bytes;
        assert!(grp_off + group_bytes <= self.byte_len);
        // SAFETY: Bounds validated above (`grp_off + group_bytes <= self.byte_len`, `local_r < 32`).
        let base = unsafe { self.as_ptr().add(grp_off) };
        for g in 0..self.n_col_groups {
            unsafe {
                let blk = base.add(g * W8R16_BLOCK_BYTES);
                let sc = bf16_to_f32(u16::from_le_bytes(std::ptr::read_unaligned(
                    blk.add(2048 + local_r * 2) as *const [u8; 2],
                )));
                let dst_base = g * W8_GROUP;
                for q in 0..16 {
                    let u4 = std::ptr::read_unaligned(
                        blk.add(q * 128 + half * 64 + lane * 4) as *const [u8; 4],
                    );
                    let col_base = dst_base + q * 4;
                    for j in 0..4 {
                        dst[col_base + j] = ((u4[j] ^ 0x80) as i8 as f32) * sc;
                    }
                }
            }
        }
    }
}

/// Store `valid_rows` (`<= 32`) floats from `(acc0, acc1)` to `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_32_rows_avx512(
    dst: *mut f32,
    acc0: std::arch::x86_64::__m512,
    acc1: std::arch::x86_64::__m512,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        if valid_rows == 32 {
            _mm512_storeu_ps(dst, acc0);
            _mm512_storeu_ps(dst.add(16), acc1);
        } else if valid_rows >= 16 {
            _mm512_storeu_ps(dst, acc0);
            let rem = valid_rows - 16;
            if rem > 0 {
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), acc1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(16), rem);
            }
        } else {
            let mut tmp = [0.0_f32; 16];
            _mm512_storeu_ps(tmp.as_mut_ptr(), acc0);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_rows);
        }
    }
}

/// Software prefetch distance for single-use streaming W8R16 weights (`2` blocks = `4224 B` ahead per stream).
#[cfg(target_arch = "x86_64")]
const W8R16_PF_DIST: usize = 2 * W8R16_BLOCK_BYTES;

/// Issue `PREFETCHNTA` for the two weight lines at `blk + w_off` two blocks ahead, so single-use
/// streaming weights bypass/expire early from L3 instead of evicting V-Cache-resident GDN/KV state.
/// Uses `wrapping_add` (prefetches never fault, and may harmlessly run past the end of the buffer).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
unsafe fn w8r16_prefetch_nta_2lines(blk: *const u8, w_off: usize) {
    use std::arch::x86_64::*;
    let p = blk.wrapping_add(W8R16_PF_DIST + w_off) as *const i8;
    _mm_prefetch::<_MM_HINT_NTA>(p);
    _mm_prefetch::<_MM_HINT_NTA>(p.wrapping_add(64));
}

/// `PREFETCHNTA` for the BF16 scale line (`blk + 2048`) two blocks ahead.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
#[inline]
unsafe fn w8r16_prefetch_nta_scales(blk: *const u8) {
    use std::arch::x86_64::*;
    _mm_prefetch::<_MM_HINT_NTA>(blk.wrapping_add(W8R16_PF_DIST + 2048) as *const i8);
}

/// Direct single-token kernel for 64 output rows (4x16 = two adjacent `32x64` blocks),
/// sharing every activation load/broadcast across 4 `vpdpbusd` streams (~20 ZMMs, per-16 epilogue).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn w8r16_4groups_1tok_avx512(
    grp_a_ptr: *const u8,
    grp_b_ptr: *const u8,
    g_count: usize,
    q_ptr: *const i8,
    d_ptr: *const f32,
    s_ptr: *const i32,
    out_raw: *mut f32,
    row_start: usize,
) {
    use std::arch::x86_64::*;

    let mut blka = grp_a_ptr;
    let mut blkb = grp_b_ptr;
    let mut qp = q_ptr;
    let mut dp = d_ptr;
    let mut sp = s_ptr;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    for _ in 0..g_count {
        let mut t0 = _mm512_setzero_ps();
        let mut t1 = _mm512_setzero_ps();
        let mut t2 = _mm512_setzero_ps();
        let mut t3 = _mm512_setzero_ps();
        for sub in 0..4 {
            // Initialize accumulators with `-sum128` to eliminate 4 vector `vpsubd` ops per sub-group.
            let neg_s = unsafe { _mm512_set1_epi32(-*sp) };
            let mut p0 = neg_s;
            let mut p1 = neg_s;
            let mut p2 = neg_s;
            let mut p3 = neg_s;
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 128;
                unsafe {
                    w8r16_prefetch_nta_2lines(blka, w_off);
                    w8r16_prefetch_nta_2lines(blkb, w_off);
                }
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(qq * 4) as *const i32)
                });
                let wv0 = unsafe { _mm512_loadu_si512(blka.add(w_off) as *const __m512i) };
                let wv1 = unsafe { _mm512_loadu_si512(blka.add(w_off + 64) as *const __m512i) };
                let wv2 = unsafe { _mm512_loadu_si512(blkb.add(w_off) as *const __m512i) };
                let wv3 = unsafe { _mm512_loadu_si512(blkb.add(w_off + 64) as *const __m512i) };
                p0 = _mm512_dpbusd_epi32(p0, wv0, x4);
                p1 = _mm512_dpbusd_epi32(p1, wv1, x4);
                p2 = _mm512_dpbusd_epi32(p2, wv2, x4);
                p3 = _mm512_dpbusd_epi32(p3, wv3, x4);
            }
            let d_sub = unsafe { _mm512_set1_ps(*dp) };
            let diff0 = _mm512_cvtepi32_ps(p0);
            let diff1 = _mm512_cvtepi32_ps(p1);
            let diff2 = _mm512_cvtepi32_ps(p2);
            let diff3 = _mm512_cvtepi32_ps(p3);
            if sub == 0 {
                t0 = _mm512_mul_ps(diff0, d_sub);
                t1 = _mm512_mul_ps(diff1, d_sub);
                t2 = _mm512_mul_ps(diff2, d_sub);
                t3 = _mm512_mul_ps(diff3, d_sub);
            } else {
                t0 = _mm512_fmadd_ps(diff0, d_sub, t0);
                t1 = _mm512_fmadd_ps(diff1, d_sub, t1);
                t2 = _mm512_fmadd_ps(diff2, d_sub, t2);
                t3 = _mm512_fmadd_ps(diff3, d_sub, t3);
            }
            qp = unsafe { qp.add(16) };
            dp = unsafe { dp.add(1) };
            sp = unsafe { sp.add(1) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blka.add(2048) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blka.add(2080) as *const __m256i),
            )))
        };
        let sv2 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blkb.add(2048) as *const __m256i),
            )))
        };
        let sv3 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blkb.add(2080) as *const __m256i),
            )))
        };
        unsafe {
            w8r16_prefetch_nta_scales(blka);
            w8r16_prefetch_nta_scales(blkb);
        }
        acc0 = _mm512_fmadd_ps(t0, sv0, acc0);
        acc1 = _mm512_fmadd_ps(t1, sv1, acc1);
        acc2 = _mm512_fmadd_ps(t2, sv2, acc2);
        acc3 = _mm512_fmadd_ps(t3, sv3, acc3);
        blka = unsafe { blka.add(W8R16_BLOCK_BYTES) };
        blkb = unsafe { blkb.add(W8R16_BLOCK_BYTES) };
    }
    unsafe {
        let dst = out_raw.add(row_start);
        _mm512_storeu_ps(dst, acc0);
        _mm512_storeu_ps(dst.add(16), acc1);
        _mm512_storeu_ps(dst.add(32), acc2);
        _mm512_storeu_ps(dst.add(48), acc3);
    }
}

/// Direct single-token kernel for up to 32 output rows (one `32x64` monotonic block, per-16 epilogue).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn w8r16_2groups_1tok_avx512(
    grp_ptr: *const u8,
    g_count: usize,
    q_ptr: *const i8,
    d_ptr: *const f32,
    s_ptr: *const i32,
    out_raw: *mut f32,
    row_start: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;

    let mut blk = grp_ptr;
    let mut qp = q_ptr;
    let mut dp = d_ptr;
    let mut sp = s_ptr;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    for _ in 0..g_count {
        let mut t0 = _mm512_setzero_ps();
        let mut t1 = _mm512_setzero_ps();
        for sub in 0..4 {
            let neg_s = unsafe { _mm512_set1_epi32(-*sp) };
            let mut p0 = neg_s;
            let mut p1 = neg_s;
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 128;
                unsafe { w8r16_prefetch_nta_2lines(blk, w_off) };
                let wv0 = unsafe { _mm512_loadu_si512(blk.add(w_off) as *const __m512i) };
                let wv1 = unsafe { _mm512_loadu_si512(blk.add(w_off + 64) as *const __m512i) };
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(qq * 4) as *const i32)
                });
                p0 = _mm512_dpbusd_epi32(p0, wv0, x4);
                p1 = _mm512_dpbusd_epi32(p1, wv1, x4);
            }
            let d_sub = unsafe { _mm512_set1_ps(*dp) };
            let diff0 = _mm512_cvtepi32_ps(p0);
            let diff1 = _mm512_cvtepi32_ps(p1);
            if sub == 0 {
                t0 = _mm512_mul_ps(diff0, d_sub);
                t1 = _mm512_mul_ps(diff1, d_sub);
            } else {
                t0 = _mm512_fmadd_ps(diff0, d_sub, t0);
                t1 = _mm512_fmadd_ps(diff1, d_sub, t1);
            }
            qp = unsafe { qp.add(16) };
            dp = unsafe { dp.add(1) };
            sp = unsafe { sp.add(1) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(2048) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(2080) as *const __m256i),
            )))
        };
        unsafe { w8r16_prefetch_nta_scales(blk) };
        acc0 = _mm512_fmadd_ps(t0, sv0, acc0);
        acc1 = _mm512_fmadd_ps(t1, sv1, acc1);
        blk = unsafe { blk.add(W8R16_BLOCK_BYTES) };
    }
    unsafe { store_32_rows_avx512(out_raw.add(row_start), acc0, acc1, valid_rows) };
}

/// Process 32 output rows (one `32x64` monotonic block) against one packed `P`-wide per-16 panel (`P <= 4`),
/// sharing every activation broadcast across both 16-row halves (bit-exact, zero `vpsubd`, 27 ZMMs at `P = 4`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn w8r16_2groups_panel_gslice_avx512<const P: usize>(
    grp_ptr: *const u8,
    panel_ptr: *const u8,
    g_count: usize,
    acc0_inout: &mut [std::arch::x86_64::__m512; P],
    acc1_inout: &mut [std::arch::x86_64::__m512; P],
) {
    use std::arch::x86_64::*;

    let mut blk = grp_ptr;
    let mut pp = panel_ptr;
    for _ in 0..g_count {
        let mut t0 = [_mm512_setzero_ps(); P];
        let mut t1 = [_mm512_setzero_ps(); P];
        for sub in 0..4 {
            let neg_s_ptr = unsafe { pp.add(16 * P) };
            let mut p0 = [_mm512_setzero_si512(); P];
            let mut p1 = [_mm512_setzero_si512(); P];
            for s in 0..P {
                let ns = unsafe {
                    _mm512_set1_epi32(std::ptr::read_unaligned(neg_s_ptr.add(s * 4) as *const i32))
                };
                p0[s] = ns;
                p1[s] = ns;
            }
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 128;
                let wv0 = unsafe { _mm512_loadu_si512(blk.add(w_off) as *const __m512i) };
                let wv1 = unsafe { _mm512_loadu_si512(blk.add(w_off + 64) as *const __m512i) };
                for s in 0..P {
                    let x4 = unsafe {
                        _mm512_set1_epi32(std::ptr::read_unaligned(pp.add(s * 4) as *const i32))
                    };
                    p0[s] = _mm512_dpbusd_epi32(p0[s], wv0, x4);
                    p1[s] = _mm512_dpbusd_epi32(p1[s], wv1, x4);
                }
                pp = unsafe { pp.add(4 * P) };
            }
            let d_ptr = unsafe { pp.add(4 * P) };
            for s in 0..P {
                let d_sub = unsafe {
                    _mm512_set1_ps(std::ptr::read_unaligned(d_ptr.add(s * 4) as *const f32))
                };
                let diff0 = _mm512_cvtepi32_ps(p0[s]);
                let diff1 = _mm512_cvtepi32_ps(p1[s]);
                if sub == 0 {
                    t0[s] = _mm512_mul_ps(diff0, d_sub);
                    t1[s] = _mm512_mul_ps(diff1, d_sub);
                } else {
                    t0[s] = _mm512_fmadd_ps(diff0, d_sub, t0[s]);
                    t1[s] = _mm512_fmadd_ps(diff1, d_sub, t1[s]);
                }
            }
            pp = unsafe { pp.add(8 * P) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(2048) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(2080) as *const __m256i),
            )))
        };
        for s in 0..P {
            acc0_inout[s] = _mm512_fmadd_ps(t0[s], sv0, acc0_inout[s]);
            acc1_inout[s] = _mm512_fmadd_ps(t1[s], sv1, acc1_inout[s]);
        }
        blk = unsafe { blk.add(W8R16_BLOCK_BYTES) };
    }
}

/// L1d/L2 cache-blocked panel executor (100% bit-exact per-16):
/// - Outer `B_L2 = 256` tokens streams weights from DRAM/L3 exactly once for full `PREFILL_CHUNK = 256`
///   (`12.4 KiB` weights + `144 KiB` panels + `32 KiB` acc = `188 KiB << 1 MiB` L2).
/// - Inner `G_TILE = 6` col-groups (`384` K-channels) pins `6 x 2112 B = 12.4 KiB` weights cleanly in
///   32 KiB L1d alongside `2.25 KiB` active panel + `0.5 KiB` active acc (`15.1 KiB < 32 KiB` L1d).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn w8r16_2groups_exec_panels_avx512(
    grp_ptr: *const u8,
    ng: usize,
    panels_bytes: &[u8],
    descs: &[PanelDesc],
    out_raw: *mut f32,
    row_start: usize,
    total_rows: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    const B_L2: usize = 256;
    const G_TILE: usize = 6;

    let base_pp = panels_bytes.as_ptr();
    macro_rules! run_2g_panel {
        ($p:expr, $blk:expr, $pp:expr, $g_count:expr, $acc0_buf:expr, $acc1_buf:expr, $first:expr, $last:expr, $out_base:expr) => {{
            let mut acc0 = [_mm512_setzero_ps(); $p];
            let mut acc1 = [_mm512_setzero_ps(); $p];
            if !$first {
                for s in 0..$p {
                    acc0[s] = unsafe { _mm512_loadu_ps($acc0_buf[s].as_ptr() as *const f32) };
                    acc1[s] = unsafe { _mm512_loadu_ps($acc1_buf[s].as_ptr() as *const f32) };
                }
            }
            unsafe {
                w8r16_2groups_panel_gslice_avx512::<$p>($blk, $pp, $g_count, &mut acc0, &mut acc1)
            };
            if $last {
                for s in 0..$p {
                    unsafe {
                        store_32_rows_avx512(
                            $out_base.add(s * total_rows),
                            acc0[s],
                            acc1[s],
                            valid_rows,
                        );
                    }
                }
            } else {
                for s in 0..$p {
                    unsafe {
                        _mm512_storeu_ps($acc0_buf[s].as_mut_ptr() as *mut f32, acc0[s]);
                        _mm512_storeu_ps($acc1_buf[s].as_mut_ptr() as *mut f32, acc1[s]);
                    }
                }
            }
        }};
    }

    if descs.len() == 1 {
        let pd = descs[0];
        let pp = unsafe { base_pp.add(pd.byte_off) };
        let out_base = unsafe { out_raw.add(row_start) };
        let dummy: &mut [MaybeUninit<[f32; 16]>] = &mut [];
        match pd.width {
            1 => run_2g_panel!(1, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            2 => run_2g_panel!(2, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            3 => run_2g_panel!(3, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            4 => run_2g_panel!(4, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            _ => unreachable!(),
        }
        return;
    }

    let mut acc0_buf = [MaybeUninit::<[f32; 16]>::uninit(); B_L2];
    let mut acc1_buf = [MaybeUninit::<[f32; 16]>::uninit(); B_L2];
    let mut b0 = 0usize;
    let mut d0 = 0usize;
    while d0 < descs.len() {
        let mut d_end = d0;
        let mut nb = 0usize;
        while d_end < descs.len() && nb + descs[d_end].width <= B_L2 {
            nb += descs[d_end].width;
            d_end += 1;
        }
        let mut g0 = 0usize;
        while g0 < ng {
            let g_count = (ng - g0).min(G_TILE);
            let first = g0 == 0;
            let last = g0 + g_count == ng;
            let blk = unsafe { grp_ptr.add(g0 * W8R16_BLOCK_BYTES) };
            let mut s0 = 0usize;
            for pd in &descs[d0..d_end] {
                let p = pd.width;
                let pp = unsafe { base_pp.add(pd.byte_off + g0 * ACT_PANEL_GROUP_BYTES * p) };
                let out_base = unsafe { out_raw.add((b0 + s0) * total_rows + row_start) };
                match p {
                    1 => run_2g_panel!(1, blk, pp, g_count, &mut acc0_buf[s0..s0 + 1], &mut acc1_buf[s0..s0 + 1], first, last, out_base),
                    2 => run_2g_panel!(2, blk, pp, g_count, &mut acc0_buf[s0..s0 + 2], &mut acc1_buf[s0..s0 + 2], first, last, out_base),
                    3 => run_2g_panel!(3, blk, pp, g_count, &mut acc0_buf[s0..s0 + 3], &mut acc1_buf[s0..s0 + 3], first, last, out_base),
                    4 => run_2g_panel!(4, blk, pp, g_count, &mut acc0_buf[s0..s0 + 4], &mut acc1_buf[s0..s0 + 4], first, last, out_base),
                    _ => unreachable!(),
                }
                s0 += p;
            }
            g0 += g_count;
        }
        b0 += nb;
        d0 = d_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn w8r16_1tok_row_range_avx512(
    r16: &W8R16Buf,
    expert_idx: usize,
    cols: usize,
    act: &QuantAct16,
    tok_idx: usize,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
) {
    debug_assert!(row_start.is_multiple_of(32));
    let ng = r16.n_col_groups;
    let n16 = cols / 16;
    let group_bytes = ng * W8R16_BLOCK_BYTES;
    let base_ptr = unsafe { r16.as_ptr().add(expert_idx * r16.expert_bytes()) };
    let q_ptr = unsafe { act.q.as_ptr().add(tok_idx * cols) };
    let d_ptr = unsafe { act.d.as_ptr().add(tok_idx * n16) };
    let s_ptr = unsafe { act.sum128.as_ptr().add(tok_idx * n16) };
    let out_raw = out_ptr.0;
    let r_end = row_start + n_rows;

    let mut r = row_start;
    while r + 64 <= r_end {
        let rg = r / 32;
        unsafe {
            let ga = base_ptr.add(rg * group_bytes);
            let gb = ga.add(group_bytes);
            w8r16_4groups_1tok_avx512(ga, gb, ng, q_ptr, d_ptr, s_ptr, out_raw, r);
        }
        r += 64;
    }
    while r < r_end {
        let valid = (r_end - r).min(32);
        let rg = r / 32;
        unsafe {
            let g0 = base_ptr.add(rg * group_bytes);
            w8r16_2groups_1tok_avx512(g0, ng, q_ptr, d_ptr, s_ptr, out_raw, r, valid);
        }
        r += valid;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn w8r16_1tok_row_range_avx512_out0(
    r16: &W8R16Buf,
    expert_idx: usize,
    cols: usize,
    act: &QuantAct16,
    tok_idx: usize,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
) {
    debug_assert!(row_start.is_multiple_of(32));
    let ng = r16.n_col_groups;
    let n16 = cols / 16;
    let group_bytes = ng * W8R16_BLOCK_BYTES;
    let base_ptr = unsafe { r16.as_ptr().add(expert_idx * r16.expert_bytes()) };
    let q_ptr = unsafe { act.q.as_ptr().add(tok_idx * cols) };
    let d_ptr = unsafe { act.d.as_ptr().add(tok_idx * n16) };
    let s_ptr = unsafe { act.sum128.as_ptr().add(tok_idx * n16) };
    let out_raw = out_ptr.0;
    let r_end = row_start + n_rows;

    let mut r = row_start;
    while r + 64 <= r_end {
        let rg = r / 32;
        unsafe {
            let ga = base_ptr.add(rg * group_bytes);
            let gb = ga.add(group_bytes);
            w8r16_4groups_1tok_avx512(ga, gb, ng, q_ptr, d_ptr, s_ptr, out_raw, r - row_start);
        }
        r += 64;
    }
    while r < r_end {
        let valid = (r_end - r).min(32);
        let rg = r / 32;
        unsafe {
            let g0 = base_ptr.add(rg * group_bytes);
            w8r16_2groups_1tok_avx512(g0, ng, q_ptr, d_ptr, s_ptr, out_raw, r - row_start, valid);
        }
        r += valid;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn w8r16_panels_row_range_avx512(
    r16: &W8R16Buf,
    expert_idx: usize,
    total_rows: usize,
    panels_bytes: &[u8],
    descs: &[PanelDesc],
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
) {
    debug_assert!(row_start.is_multiple_of(32));
    let ng = r16.n_col_groups;
    let group_bytes = ng * W8R16_BLOCK_BYTES;
    let base_ptr = unsafe { r16.as_ptr().add(expert_idx * r16.expert_bytes()) };
    let out_raw = out_ptr.0;
    let r_end = row_start + n_rows;
    let mut r = row_start;

    while r < r_end {
        let valid = (r_end - r).min(32);
        let rg = r / 32;
        unsafe {
            w8r16_2groups_exec_panels_avx512(
                base_ptr.add(rg * group_bytes),
                ng,
                panels_bytes,
                descs,
                out_raw,
                r,
                total_rows,
                valid,
            );
        }
        r += valid;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn w8r16_panels_row_range_avx512_out0(
    r16: &W8R16Buf,
    expert_idx: usize,
    out_stride: usize,
    panels_bytes: &[u8],
    descs: &[PanelDesc],
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
) {
    debug_assert!(row_start.is_multiple_of(32));
    let ng = r16.n_col_groups;
    let group_bytes = ng * W8R16_BLOCK_BYTES;
    let base_ptr = unsafe { r16.as_ptr().add(expert_idx * r16.expert_bytes()) };
    let out_raw = out_ptr.0;
    let r_end = row_start + n_rows;
    let mut r = row_start;

    while r < r_end {
        let valid = (r_end - r).min(32);
        let rg = r / 32;
        unsafe {
            w8r16_2groups_exec_panels_avx512(
                base_ptr.add(rg * group_bytes),
                ng,
                panels_bytes,
                descs,
                out_raw,
                r - row_start,
                out_stride,
                valid,
            );
        }
        r += valid;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_w8_g64_row_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_groups = x.len() / W8_GROUP;
    assert!(row.len() >= n_groups * W8_BLOCK_BYTES);
    let r_ptr = row.as_ptr();
    let x_ptr = x.as_ptr();
    let mut total = _mm512_setzero_ps();
    for g in 0..n_groups {
        let off = g * W8_BLOCK_BYTES;
        if g + 2 < n_groups {
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(r_ptr.add(off + 2 * W8_BLOCK_BYTES) as *const i8);
            }
        }
        let s_bits = unsafe { u16::from_le_bytes(std::ptr::read_unaligned(r_ptr.add(off) as *const [u8; 2])) };
        let scale = _mm512_set1_ps(bf16_to_f32(s_bits));
        let q_ptr = unsafe { r_ptr.add(off + 2) };
        let gx_ptr = unsafe { x_ptr.add(g * W8_GROUP) };
        let mut acc = _mm512_setzero_ps();
        for c in 0..4 {
            unsafe {
                let q16 = _mm_loadu_si128(q_ptr.add(c * 16) as *const __m128i);
                let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16));
                let xv = _mm512_loadu_ps(gx_ptr.add(c * 16));
                acc = _mm512_fmadd_ps(qf, xv, acc);
            }
        }
        total = _mm512_fmadd_ps(acc, scale, total);
    }
    _mm512_reduce_add_ps(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_w8_g64_4rows_avx512(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let n_groups = x.len() / W8_GROUP;
    let need = n_groups * W8_BLOCK_BYTES;
    assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
    let r0_ptr = r0.as_ptr();
    let r1_ptr = r1.as_ptr();
    let r2_ptr = r2.as_ptr();
    let r3_ptr = r3.as_ptr();
    let x_ptr = x.as_ptr();

    let mut t0 = _mm512_setzero_ps();
    let mut t1 = _mm512_setzero_ps();
    let mut t2 = _mm512_setzero_ps();
    let mut t3 = _mm512_setzero_ps();
    for g in 0..n_groups {
        let off = g * W8_BLOCK_BYTES;
        if g + 2 < n_groups {
            let pf = off + 2 * W8_BLOCK_BYTES;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(r0_ptr.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r1_ptr.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r2_ptr.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r3_ptr.add(pf) as *const i8);
            }
        }
        let s0 = _mm512_set1_ps(bf16_to_f32(unsafe {
            u16::from_le_bytes(std::ptr::read_unaligned(r0_ptr.add(off) as *const [u8; 2]))
        }));
        let s1 = _mm512_set1_ps(bf16_to_f32(unsafe {
            u16::from_le_bytes(std::ptr::read_unaligned(r1_ptr.add(off) as *const [u8; 2]))
        }));
        let s2 = _mm512_set1_ps(bf16_to_f32(unsafe {
            u16::from_le_bytes(std::ptr::read_unaligned(r2_ptr.add(off) as *const [u8; 2]))
        }));
        let s3 = _mm512_set1_ps(bf16_to_f32(unsafe {
            u16::from_le_bytes(std::ptr::read_unaligned(r3_ptr.add(off) as *const [u8; 2]))
        }));
        let gx_ptr = unsafe { x_ptr.add(g * W8_GROUP) };
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        for c in 0..4 {
            unsafe {
                let q_off = off + 2 + c * 16;
                let xv = _mm512_loadu_ps(gx_ptr.add(c * 16));
                let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    r0_ptr.add(q_off) as *const __m128i,
                )));
                let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    r1_ptr.add(q_off) as *const __m128i,
                )));
                let q2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    r2_ptr.add(q_off) as *const __m128i,
                )));
                let q3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    r3_ptr.add(q_off) as *const __m128i,
                )));
                a0 = _mm512_fmadd_ps(q0, xv, a0);
                a1 = _mm512_fmadd_ps(q1, xv, a1);
                a2 = _mm512_fmadd_ps(q2, xv, a2);
                a3 = _mm512_fmadd_ps(q3, xv, a3);
            }
        }
        t0 = _mm512_fmadd_ps(a0, s0, t0);
        t1 = _mm512_fmadd_ps(a1, s1, t1);
        t2 = _mm512_fmadd_ps(a2, s2, t2);
        t3 = _mm512_fmadd_ps(a3, s3, t3);
    }
    [
        _mm512_reduce_add_ps(t0),
        _mm512_reduce_add_ps(t1),
        _mm512_reduce_add_ps(t2),
        _mm512_reduce_add_ps(t3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_w8_g64_4rows_xt_avx512<const N_T: usize>(
    r0: *const u8,
    r1: *const u8,
    r2: *const u8,
    r3: *const u8,
    n_groups: usize,
    x_ptrs: [*const f32; N_T],
) -> [[f32; 4]; N_T] {
    use std::arch::x86_64::*;

    let r_ptrs = [r0, r1, r2, r3];
    let mut tot = [[_mm512_setzero_ps(); N_T]; 4];
    for g in 0..n_groups {
        let off = g * W8_BLOCK_BYTES;
        if g + 2 < n_groups {
            let pf = off + 2 * W8_BLOCK_BYTES;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(r0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(r3.add(pf) as *const i8);
            }
        }
        let scales = [
            _mm512_set1_ps(bf16_to_f32(unsafe {
                u16::from_le_bytes(std::ptr::read_unaligned(r0.add(off) as *const [u8; 2]))
            })),
            _mm512_set1_ps(bf16_to_f32(unsafe {
                u16::from_le_bytes(std::ptr::read_unaligned(r1.add(off) as *const [u8; 2]))
            })),
            _mm512_set1_ps(bf16_to_f32(unsafe {
                u16::from_le_bytes(std::ptr::read_unaligned(r2.add(off) as *const [u8; 2]))
            })),
            _mm512_set1_ps(bf16_to_f32(unsafe {
                u16::from_le_bytes(std::ptr::read_unaligned(r3.add(off) as *const [u8; 2]))
            })),
        ];
        let x_base = g * W8_GROUP;
        for c in 0..4 {
            let q_off = off + 2 + c * 16;
            let mut xv = [_mm512_setzero_ps(); N_T];
            for ti in 0..N_T {
                xv[ti] = unsafe { _mm512_loadu_ps(x_ptrs[ti].add(x_base + c * 16)) };
            }
            for ri in 0..4 {
                let w = unsafe {
                    let q16 = _mm_loadu_si128(r_ptrs[ri].add(q_off) as *const __m128i);
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16)), scales[ri])
                };
                for ti in 0..N_T {
                    tot[ri][ti] = _mm512_fmadd_ps(w, xv[ti], tot[ri][ti]);
                }
            }
        }
    }
    let mut out = [[0.0_f32; 4]; N_T];
    for ti in 0..N_T {
        for ri in 0..4 {
            out[ti][ri] = _mm512_reduce_add_ps(tot[ri][ti]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_w8_g64_1row_xt_avx512<const N_T: usize>(
    r0: *const u8,
    n_groups: usize,
    x_ptrs: [*const f32; N_T],
) -> [f32; N_T] {
    use std::arch::x86_64::*;

    let mut tot = [_mm512_setzero_ps(); N_T];
    for g in 0..n_groups {
        let off = g * W8_BLOCK_BYTES;
        if g + 2 < n_groups {
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(r0.add(off + 2 * W8_BLOCK_BYTES) as *const i8);
            }
        }
        let s = _mm512_set1_ps(bf16_to_f32(unsafe {
            u16::from_le_bytes(std::ptr::read_unaligned(r0.add(off) as *const [u8; 2]))
        }));
        let x_base = g * W8_GROUP;
        for c in 0..4 {
            let q_off = off + 2 + c * 16;
            let w = unsafe {
                let q16 = _mm_loadu_si128(r0.add(q_off) as *const __m128i);
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16)), s)
            };
            for ti in 0..N_T {
                let xv = unsafe { _mm512_loadu_ps(x_ptrs[ti].add(x_base + c * 16)) };
                tot[ti] = _mm512_fmadd_ps(w, xv, tot[ti]);
            }
        }
    }
    let mut out = [0.0_f32; N_T];
    for ti in 0..N_T {
        out[ti] = _mm512_reduce_add_ps(tot[ti]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn matmat_w8_g64_row_range_avx512(
    data: &[u8],
    rb: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
    total_rows: usize,
) {
    matmat_w8_g64_row_range_avx512_inner(
        data,
        rb,
        cols,
        x_batch,
        None,
        batch,
        row_start,
        n_rows,
        out_ptr,
        total_rows,
    );
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn matmat_w8_g64_row_range_avx512_inner(
    data: &[u8],
    rb: usize,
    cols: usize,
    x_all: &[f32],
    tok_indices: Option<&[usize]>,
    batch: usize,
    row_start: usize,
    n_rows: usize,
    out_ptr: SendMutPtr,
    total_rows: usize,
) {
    assert!(cols.is_multiple_of(W8_GROUP));
    let n_groups = cols / W8_GROUP;
    assert_eq!(rb, n_groups * W8_BLOCK_BYTES);
    assert!(data.len() >= (row_start + n_rows) * rb);
    if let Some(idxs) = tok_indices {
        assert_eq!(idxs.len(), batch);
    } else {
        assert_eq!(x_all.len(), batch * cols);
    }
    let tok = |idx: usize| tok_indices.map_or(idx, |m| m[idx]);

    let r_end = row_start + n_rows;
    let base_ptr = data.as_ptr();
    let x_base = x_all.as_ptr();
    let out_raw = out_ptr.0;
    let mut r = row_start;
    while r + 4 <= r_end {
        let r0 = unsafe { base_ptr.add(r * rb) };
        let r1 = unsafe { base_ptr.add((r + 1) * rb) };
        let r2 = unsafe { base_ptr.add((r + 2) * rb) };
        let r3 = unsafe { base_ptr.add((r + 3) * rb) };
        let mut t = 0usize;
        while t + 4 <= batch {
            let x_ptrs = unsafe {
                [
                    x_base.add(tok(t) * cols),
                    x_base.add(tok(t + 1) * cols),
                    x_base.add(tok(t + 2) * cols),
                    x_base.add(tok(t + 3) * cols),
                ]
            };
            let vals = unsafe { dot_w8_g64_4rows_xt_avx512(r0, r1, r2, r3, n_groups, x_ptrs) };
            for (ti, v4) in vals.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        v4.as_ptr(),
                        out_raw.add((t + ti) * total_rows + r),
                        4,
                    );
                }
            }
            t += 4;
        }
        let rem = batch - t;
        if rem == 3 {
            let x_ptrs = unsafe {
                [
                    x_base.add(tok(t) * cols),
                    x_base.add(tok(t + 1) * cols),
                    x_base.add(tok(t + 2) * cols),
                ]
            };
            let vals = unsafe { dot_w8_g64_4rows_xt_avx512(r0, r1, r2, r3, n_groups, x_ptrs) };
            for (ti, v4) in vals.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        v4.as_ptr(),
                        out_raw.add((t + ti) * total_rows + r),
                        4,
                    );
                }
            }
        } else if rem == 2 {
            let x_ptrs = unsafe { [x_base.add(tok(t) * cols), x_base.add(tok(t + 1) * cols)] };
            let vals = unsafe { dot_w8_g64_4rows_xt_avx512(r0, r1, r2, r3, n_groups, x_ptrs) };
            for (ti, v4) in vals.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        v4.as_ptr(),
                        out_raw.add((t + ti) * total_rows + r),
                        4,
                    );
                }
            }
        } else if rem == 1 {
            let ti = tok(t);
            let v4 = unsafe {
                dot_w8_g64_4rows_avx512(
                    &data[r * rb..(r + 1) * rb],
                    &data[(r + 1) * rb..(r + 2) * rb],
                    &data[(r + 2) * rb..(r + 3) * rb],
                    &data[(r + 3) * rb..(r + 4) * rb],
                    &x_all[ti * cols..(ti + 1) * cols],
                )
            };
            unsafe {
                std::ptr::copy_nonoverlapping(v4.as_ptr(), out_raw.add(t * total_rows + r), 4);
            }
        }
        r += 4;
    }
    while r < r_end {
        let r0 = unsafe { base_ptr.add(r * rb) };
        let mut t = 0usize;
        while t + 4 <= batch {
            let x_ptrs = unsafe {
                [
                    x_base.add(tok(t) * cols),
                    x_base.add(tok(t + 1) * cols),
                    x_base.add(tok(t + 2) * cols),
                    x_base.add(tok(t + 3) * cols),
                ]
            };
            let vals = unsafe { dot_w8_g64_1row_xt_avx512(r0, n_groups, x_ptrs) };
            for (ti, &v) in vals.iter().enumerate() {
                unsafe {
                    *out_raw.add((t + ti) * total_rows + r) = v;
                }
            }
            t += 4;
        }
        let rem = batch - t;
        if rem == 3 {
            let x_ptrs = unsafe {
                [
                    x_base.add(tok(t) * cols),
                    x_base.add(tok(t + 1) * cols),
                    x_base.add(tok(t + 2) * cols),
                ]
            };
            let vals = unsafe { dot_w8_g64_1row_xt_avx512(r0, n_groups, x_ptrs) };
            for (ti, &v) in vals.iter().enumerate() {
                unsafe {
                    *out_raw.add((t + ti) * total_rows + r) = v;
                }
            }
        } else if rem == 2 {
            let x_ptrs = unsafe { [x_base.add(tok(t) * cols), x_base.add(tok(t + 1) * cols)] };
            let vals = unsafe { dot_w8_g64_1row_xt_avx512(r0, n_groups, x_ptrs) };
            for (ti, &v) in vals.iter().enumerate() {
                unsafe {
                    *out_raw.add((t + ti) * total_rows + r) = v;
                }
            }
        } else if rem == 1 {
            let ti = tok(t);
            let v = unsafe {
                dot_w8_g64_row_avx512(
                    &data[r * rb..(r + 1) * rb],
                    &x_all[ti * cols..(ti + 1) * cols],
                )
            };
            unsafe {
                *out_raw.add(t * total_rows + r) = v;
            }
        }
        r += 1;
    }
}

fn matvec_w8_g64_rows(
    kernel: W4Kernel,
    data: &[u8],
    rb: usize,
    row_start: usize,
    x: &[f32],
    out: &mut [f32],
) {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        W4Kernel::Avx512 => {
            let mut i = 0usize;
            while i + 4 <= out.len() {
                let r = row_start + i;
                let vals = unsafe {
                    dot_w8_g64_4rows_avx512(
                        &data[r * rb..(r + 1) * rb],
                        &data[(r + 1) * rb..(r + 2) * rb],
                        &data[(r + 2) * rb..(r + 3) * rb],
                        &data[(r + 3) * rb..(r + 4) * rb],
                        x,
                    )
                };
                out[i..i + 4].copy_from_slice(&vals);
                i += 4;
            }
            while i < out.len() {
                let r = row_start + i;
                out[i] = unsafe { dot_w8_g64_row_avx512(&data[r * rb..(r + 1) * rb], x) };
                i += 1;
            }
        }
        #[cfg(target_arch = "x86_64")]
        W4Kernel::Avx2 => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = row_start + i;
                *o = unsafe { dot_w8_g64_row_avx2(&data[r * rb..(r + 1) * rb], x) };
            }
        }
        _ => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = row_start + i;
                *o = dot_w8_g64_row_scalar(&data[r * rb..(r + 1) * rb], x);
            }
        }
    }
}

/// Matrix-vector product `out = W @ x` for unrotated `w8_g64` weights (single-threaded).
pub fn matvec_w8_g64_seq(data: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = w8_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    let kernel = select_w4_kernel();
    matvec_w8_g64_rows(kernel, data, rb, 0, x, out);
}

/// Matrix-vector product `out = W @ x` for unrotated `w8_g64` weights (Rayon-parallel for large matrices).
pub fn matvec_w8_g64(data: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    let rb = w8_row_bytes(cols);
    assert_eq!(data.len(), rows * rb);
    if rows * cols < PAR_WORK_THRESHOLD {
        matvec_w8_g64_seq(data, rows, cols, x, out);
        return;
    }
    let kernel = select_w4_kernel();
    let chunk_rows = par_chunk_rows(rows);
    pool::par_chunks_mut(out, chunk_rows, |ci, chunk| {
        matvec_w8_g64_rows(kernel, data, rb, ci * chunk_rows, x, chunk);
    });
}

/// Decode one unrotated `w8_g64` row into `cols` `f32` weights.
pub fn decode_row_w8_g64(row: &[u8], cols: usize, dst: &mut [f32]) {
    assert_eq!(dst.len(), cols);
    assert_eq!(row.len(), w8_row_bytes(cols));
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { decode_row_w8_g64_avx512(row, cols, dst) };
            return;
        }
    }
    decode_row_w8_g64_scalar(row, cols, dst);
}

fn decode_row_w8_g64_scalar(row: &[u8], cols: usize, dst: &mut [f32]) {
    let n_groups = cols / W8_GROUP;
    for g in 0..n_groups {
        let blk = &row[g * W8_BLOCK_BYTES..(g + 1) * W8_BLOCK_BYTES];
        let scale = bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let q = &blk[2..66];
        let base = g * W8_GROUP;
        for i in 0..W8_GROUP {
            dst[base + i] = (q[i] as i8 as f32) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode_row_w8_g64_avx512(row: &[u8], cols: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;

    let dst_ptr = dst.as_mut_ptr();
    let n_groups = cols / W8_GROUP;
    for g in 0..n_groups {
        let blk = &row[g * W8_BLOCK_BYTES..(g + 1) * W8_BLOCK_BYTES];
        let scale = _mm512_set1_ps(bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let q_ptr = blk[2..66].as_ptr();
        let d_ptr = unsafe { dst_ptr.add(g * W8_GROUP) };
        for c in 0..4 {
            unsafe {
                let q16 = _mm_loadu_si128(q_ptr.add(c * 16) as *const __m128i);
                let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16));
                _mm512_storeu_ps(d_ptr.add(c * 16), _mm512_mul_ps(qf, scale));
            }
        }
    }
}

/// Decode one `fwht_reg_d4_g32` row into `cols` rotated-domain `f32` weights.
pub fn decode_row_fwht_reg_d4_g32(
    row: &[u8],
    cols: usize,
    cb: &FwhtRegD4Codebook,
    dst: &mut [f32],
) {
    assert_eq!(dst.len(), cols);
    assert_eq!(row.len(), fwht_reg_d4_row_bytes(cols));
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { decode_row_fwht_reg_d4_g32_avx512(row, cols, cb, dst) };
            return;
        }
    }
    decode_row_fwht_reg_d4_g32_scalar(row, cols, cb, dst);
}

fn decode_row_fwht_reg_d4_g32_scalar(
    row: &[u8],
    cols: usize,
    cb: &FwhtRegD4Codebook,
    dst: &mut [f32],
) {
    let lut = &cb.lut;
    let n_sb = cols / FWHT_REG_D4_SUPER_BLOCK;
    for sb in 0..n_sb {
        let b = &row[sb * FWHT_REG_D4_BLOCK_BYTES..(sb + 1) * FWHT_REG_D4_BLOCK_BYTES];
        let s_super = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sub_bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        let codes = &b[8..72];
        for sg in 0..8 {
            let q_sub = ((sub_bits >> (sg * 6)) & 0x3f) as f32;
            let sc = s_super * q_sub * cb.scale_over_63;
            let base = sb * FWHT_REG_D4_SUPER_BLOCK + sg * FWHT_REG_D4_SUB_GROUP;
            for v in 0..8 {
                let c_off = (codes[sg * 8 + v] as usize) * 4;
                let d_off = base + v * 4;
                for j in 0..4 {
                    dst[d_off + j] = lut[c_off + j] * sc;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode_row_fwht_reg_d4_g32_avx512(
    row: &[u8],
    cols: usize,
    cb: &FwhtRegD4Codebook,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let lut_ptr = cb.lut.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let n_sb = cols / FWHT_REG_D4_SUPER_BLOCK;
    for sb in 0..n_sb {
        let b = &row[sb * FWHT_REG_D4_BLOCK_BYTES..(sb + 1) * FWHT_REG_D4_BLOCK_BYTES];
        let s_super = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * cb.scale_over_63;
        let sub_bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        let codes = &b[8..72];
        for sg in 0..8 {
            let q_sub = ((sub_bits >> (sg * 6)) & 0x3f) as f32;
            let sc = _mm512_set1_ps(s_super * q_sub);
            let base_c = sg * 8;
            let d_ptr = unsafe {
                dst_ptr.add(sb * FWHT_REG_D4_SUPER_BLOCK + sg * FWHT_REG_D4_SUB_GROUP)
            };
            unsafe {
                let mut w0 = _mm512_castps128_ps512(_mm_load_ps(
                    lut_ptr.add((codes[base_c] as usize) * 4),
                ));
                w0 = _mm512_insertf32x4::<1>(
                    w0,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 1] as usize) * 4)),
                );
                w0 = _mm512_insertf32x4::<2>(
                    w0,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 2] as usize) * 4)),
                );
                w0 = _mm512_insertf32x4::<3>(
                    w0,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 3] as usize) * 4)),
                );
                _mm512_storeu_ps(d_ptr, _mm512_mul_ps(w0, sc));

                let mut w1 = _mm512_castps128_ps512(_mm_load_ps(
                    lut_ptr.add((codes[base_c + 4] as usize) * 4),
                ));
                w1 = _mm512_insertf32x4::<1>(
                    w1,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 5] as usize) * 4)),
                );
                w1 = _mm512_insertf32x4::<2>(
                    w1,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 6] as usize) * 4)),
                );
                w1 = _mm512_insertf32x4::<3>(
                    w1,
                    _mm_load_ps(lut_ptr.add((codes[base_c + 7] as usize) * 4)),
                );
                _mm512_storeu_ps(d_ptr.add(16), _mm512_mul_ps(w1, sc));
            }
        }
    }
}

/// Decode one `fwht_w4_g64` row into `cols` rotated-domain `f32` weights.
pub fn decode_row_fwht_w4_g64(row: &[u8], cols: usize, dst: &mut [f32]) {
    assert_eq!(dst.len(), cols);
    assert_eq!(row.len(), fwht_w4_row_bytes(cols));
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + AVX-512BW + AVX2.
            unsafe { decode_row_fwht_w4_g64_avx512(row, cols, dst) };
            return;
        }
    }
    decode_row_fwht_w4_g64_scalar(row, cols, dst);
}

fn decode_row_fwht_w4_g64_scalar(row: &[u8], cols: usize, dst: &mut [f32]) {
    let n_groups = cols / FWHT_W4_GROUP;
    for g in 0..n_groups {
        let b = &row[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        let scale = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let nibbles = &b[2..34];
        let base = g * FWHT_W4_GROUP;
        for j in 0..32 {
            let byte = nibbles[j];
            let lo = ((byte & 0x0f) as i32) - 8;
            let hi = ((byte >> 4) as i32) - 8;
            dst[base + j] = (lo as f32) * scale;
            dst[base + j + 32] = (hi as f32) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2")]
unsafe fn decode_row_fwht_w4_g64_avx512(row: &[u8], cols: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0f);
    let bias8 = _mm256_set1_epi8(8);
    let dst_ptr = dst.as_mut_ptr();
    let n_groups = cols / FWHT_W4_GROUP;
    for g in 0..n_groups {
        let b = &row[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        let scale = _mm512_set1_ps(bf16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let packed = unsafe { _mm256_loadu_si256(b[2..34].as_ptr() as *const __m256i) };
        let lo_i8 = _mm256_sub_epi8(_mm256_and_si256(packed, mask_lo), bias8);
        let hi_i8 = _mm256_sub_epi8(
            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo),
            bias8,
        );
        let d_ptr = unsafe { dst_ptr.add(g * FWHT_W4_GROUP) };
        unsafe {
            _mm512_storeu_ps(
                d_ptr,
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo_i8))),
                    scale,
                ),
            );
            _mm512_storeu_ps(
                d_ptr.add(16),
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(lo_i8))),
                    scale,
                ),
            );
            _mm512_storeu_ps(
                d_ptr.add(32),
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi_i8))),
                    scale,
                ),
            );
            _mm512_storeu_ps(
                d_ptr.add(48),
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(hi_i8))),
                    scale,
                ),
            );
        }
    }
}

/// Decode one row of little-endian BF16 bytes into `cols` `f32` weights.
#[inline]
pub fn decode_row_bf16(row: &[u8], cols: usize, dst: &mut [f32]) {
    assert_eq!(row.len(), cols * 2);
    assert_eq!(dst.len(), cols);
    crate::ops::decode_bf16_slice(row, dst);
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Callers partition output rows into strictly disjoint index ranges across worker tasks.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_rows_f32_scalar(
    w_tile: &[f32],
    n_r: usize,
    cols: usize,
    x_batch: &[f32],
    tok_indices: Option<&[usize]>,
    batch: usize,
    out_ptr: SendMutPtr,
    row_start: usize,
    total_rows: usize,
) {
    for t in 0..batch {
        let ti = tok_indices.map_or(t, |m| m[t]);
        let xt = &x_batch[ti * cols..(ti + 1) * cols];
        for r in 0..n_r {
            let wr = &w_tile[r * cols..(r + 1) * cols];
            let acc: f32 = wr.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
            unsafe {
                *out_ptr.0.add(t * total_rows + row_start + r) = acc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gemm_rows_f32_avx512(
    w_tile: &[f32],
    n_r: usize,
    cols: usize,
    x_batch: &[f32],
    tok_indices: Option<&[usize]>,
    batch: usize,
    out_ptr: SendMutPtr,
    row_start: usize,
    total_rows: usize,
) {
    use std::arch::x86_64::*;

    let w_ptr = w_tile.as_ptr();
    let x_ptr = x_batch.as_ptr();
    let out_raw = out_ptr.0;
    let tok = |idx: usize| tok_indices.map_or(idx, |m| m[idx]);
    let mut t = 0usize;

    if n_r == 4 {
        while t + 4 <= batch {
            let x0p = unsafe { x_ptr.add(tok(t) * cols) };
            let x1p = unsafe { x_ptr.add(tok(t + 1) * cols) };
            let x2p = unsafe { x_ptr.add(tok(t + 2) * cols) };
            let x3p = unsafe { x_ptr.add(tok(t + 3) * cols) };
            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c02 = _mm512_setzero_ps();
            let mut c03 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c12 = _mm512_setzero_ps();
            let mut c13 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c22 = _mm512_setzero_ps();
            let mut c23 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c32 = _mm512_setzero_ps();
            let mut c33 = _mm512_setzero_ps();

            let mut k = 0usize;
            while k < cols {
                unsafe {
                    let x0 = _mm512_loadu_ps(x0p.add(k));
                    let x1 = _mm512_loadu_ps(x1p.add(k));
                    let x2 = _mm512_loadu_ps(x2p.add(k));
                    let x3 = _mm512_loadu_ps(x3p.add(k));

                    let w0 = _mm512_loadu_ps(w_ptr.add(k));
                    c00 = _mm512_fmadd_ps(w0, x0, c00);
                    c01 = _mm512_fmadd_ps(w0, x1, c01);
                    c02 = _mm512_fmadd_ps(w0, x2, c02);
                    c03 = _mm512_fmadd_ps(w0, x3, c03);

                    let w1 = _mm512_loadu_ps(w_ptr.add(cols + k));
                    c10 = _mm512_fmadd_ps(w1, x0, c10);
                    c11 = _mm512_fmadd_ps(w1, x1, c11);
                    c12 = _mm512_fmadd_ps(w1, x2, c12);
                    c13 = _mm512_fmadd_ps(w1, x3, c13);

                    let w2 = _mm512_loadu_ps(w_ptr.add(2 * cols + k));
                    c20 = _mm512_fmadd_ps(w2, x0, c20);
                    c21 = _mm512_fmadd_ps(w2, x1, c21);
                    c22 = _mm512_fmadd_ps(w2, x2, c22);
                    c23 = _mm512_fmadd_ps(w2, x3, c23);

                    let w3 = _mm512_loadu_ps(w_ptr.add(3 * cols + k));
                    c30 = _mm512_fmadd_ps(w3, x0, c30);
                    c31 = _mm512_fmadd_ps(w3, x1, c31);
                    c32 = _mm512_fmadd_ps(w3, x2, c32);
                    c33 = _mm512_fmadd_ps(w3, x3, c33);
                }
                k += 16;
            }

            let o0 = t * total_rows + row_start;
            let o1 = (t + 1) * total_rows + row_start;
            let o2 = (t + 2) * total_rows + row_start;
            let o3 = (t + 3) * total_rows + row_start;
            unsafe {
                *out_raw.add(o0) = _mm512_reduce_add_ps(c00);
                *out_raw.add(o0 + 1) = _mm512_reduce_add_ps(c10);
                *out_raw.add(o0 + 2) = _mm512_reduce_add_ps(c20);
                *out_raw.add(o0 + 3) = _mm512_reduce_add_ps(c30);

                *out_raw.add(o1) = _mm512_reduce_add_ps(c01);
                *out_raw.add(o1 + 1) = _mm512_reduce_add_ps(c11);
                *out_raw.add(o1 + 2) = _mm512_reduce_add_ps(c21);
                *out_raw.add(o1 + 3) = _mm512_reduce_add_ps(c31);

                *out_raw.add(o2) = _mm512_reduce_add_ps(c02);
                *out_raw.add(o2 + 1) = _mm512_reduce_add_ps(c12);
                *out_raw.add(o2 + 2) = _mm512_reduce_add_ps(c22);
                *out_raw.add(o2 + 3) = _mm512_reduce_add_ps(c32);

                *out_raw.add(o3) = _mm512_reduce_add_ps(c03);
                *out_raw.add(o3 + 1) = _mm512_reduce_add_ps(c13);
                *out_raw.add(o3 + 2) = _mm512_reduce_add_ps(c23);
                *out_raw.add(o3 + 3) = _mm512_reduce_add_ps(c33);
            }
            t += 4;
        }
        let rem = batch - t;
        if rem == 3 {
            let x0p = unsafe { x_ptr.add(tok(t) * cols) };
            let x1p = unsafe { x_ptr.add(tok(t + 1) * cols) };
            let x2p = unsafe { x_ptr.add(tok(t + 2) * cols) };
            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c02 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c12 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c22 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c32 = _mm512_setzero_ps();
            let mut k = 0usize;
            while k < cols {
                unsafe {
                    let x0 = _mm512_loadu_ps(x0p.add(k));
                    let x1 = _mm512_loadu_ps(x1p.add(k));
                    let x2 = _mm512_loadu_ps(x2p.add(k));
                    let w0 = _mm512_loadu_ps(w_ptr.add(k));
                    c00 = _mm512_fmadd_ps(w0, x0, c00);
                    c01 = _mm512_fmadd_ps(w0, x1, c01);
                    c02 = _mm512_fmadd_ps(w0, x2, c02);
                    let w1 = _mm512_loadu_ps(w_ptr.add(cols + k));
                    c10 = _mm512_fmadd_ps(w1, x0, c10);
                    c11 = _mm512_fmadd_ps(w1, x1, c11);
                    c12 = _mm512_fmadd_ps(w1, x2, c12);
                    let w2 = _mm512_loadu_ps(w_ptr.add(2 * cols + k));
                    c20 = _mm512_fmadd_ps(w2, x0, c20);
                    c21 = _mm512_fmadd_ps(w2, x1, c21);
                    c22 = _mm512_fmadd_ps(w2, x2, c22);
                    let w3 = _mm512_loadu_ps(w_ptr.add(3 * cols + k));
                    c30 = _mm512_fmadd_ps(w3, x0, c30);
                    c31 = _mm512_fmadd_ps(w3, x1, c31);
                    c32 = _mm512_fmadd_ps(w3, x2, c32);
                }
                k += 16;
            }
            let o0 = t * total_rows + row_start;
            let o1 = (t + 1) * total_rows + row_start;
            let o2 = (t + 2) * total_rows + row_start;
            unsafe {
                *out_raw.add(o0) = _mm512_reduce_add_ps(c00);
                *out_raw.add(o0 + 1) = _mm512_reduce_add_ps(c10);
                *out_raw.add(o0 + 2) = _mm512_reduce_add_ps(c20);
                *out_raw.add(o0 + 3) = _mm512_reduce_add_ps(c30);
                *out_raw.add(o1) = _mm512_reduce_add_ps(c01);
                *out_raw.add(o1 + 1) = _mm512_reduce_add_ps(c11);
                *out_raw.add(o1 + 2) = _mm512_reduce_add_ps(c21);
                *out_raw.add(o1 + 3) = _mm512_reduce_add_ps(c31);
                *out_raw.add(o2) = _mm512_reduce_add_ps(c02);
                *out_raw.add(o2 + 1) = _mm512_reduce_add_ps(c12);
                *out_raw.add(o2 + 2) = _mm512_reduce_add_ps(c22);
                *out_raw.add(o2 + 3) = _mm512_reduce_add_ps(c32);
            }
            return;
        } else if rem == 2 {
            let x0p = unsafe { x_ptr.add(tok(t) * cols) };
            let x1p = unsafe { x_ptr.add(tok(t + 1) * cols) };
            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut k = 0usize;
            while k < cols {
                unsafe {
                    let x0 = _mm512_loadu_ps(x0p.add(k));
                    let x1 = _mm512_loadu_ps(x1p.add(k));
                    let w0 = _mm512_loadu_ps(w_ptr.add(k));
                    c00 = _mm512_fmadd_ps(w0, x0, c00);
                    c01 = _mm512_fmadd_ps(w0, x1, c01);
                    let w1 = _mm512_loadu_ps(w_ptr.add(cols + k));
                    c10 = _mm512_fmadd_ps(w1, x0, c10);
                    c11 = _mm512_fmadd_ps(w1, x1, c11);
                    let w2 = _mm512_loadu_ps(w_ptr.add(2 * cols + k));
                    c20 = _mm512_fmadd_ps(w2, x0, c20);
                    c21 = _mm512_fmadd_ps(w2, x1, c21);
                    let w3 = _mm512_loadu_ps(w_ptr.add(3 * cols + k));
                    c30 = _mm512_fmadd_ps(w3, x0, c30);
                    c31 = _mm512_fmadd_ps(w3, x1, c31);
                }
                k += 16;
            }
            let o0 = t * total_rows + row_start;
            let o1 = (t + 1) * total_rows + row_start;
            unsafe {
                *out_raw.add(o0) = _mm512_reduce_add_ps(c00);
                *out_raw.add(o0 + 1) = _mm512_reduce_add_ps(c10);
                *out_raw.add(o0 + 2) = _mm512_reduce_add_ps(c20);
                *out_raw.add(o0 + 3) = _mm512_reduce_add_ps(c30);
                *out_raw.add(o1) = _mm512_reduce_add_ps(c01);
                *out_raw.add(o1 + 1) = _mm512_reduce_add_ps(c11);
                *out_raw.add(o1 + 2) = _mm512_reduce_add_ps(c21);
                *out_raw.add(o1 + 3) = _mm512_reduce_add_ps(c31);
            }
            return;
        } else if rem == 1 {
            let x0p = unsafe { x_ptr.add(tok(t) * cols) };
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let mut c2 = _mm512_setzero_ps();
            let mut c3 = _mm512_setzero_ps();
            let mut k = 0usize;
            while k < cols {
                unsafe {
                    let x0 = _mm512_loadu_ps(x0p.add(k));
                    c0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(k)), x0, c0);
                    c1 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(cols + k)), x0, c1);
                    c2 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(2 * cols + k)), x0, c2);
                    c3 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(3 * cols + k)), x0, c3);
                }
                k += 16;
            }
            let o0 = t * total_rows + row_start;
            unsafe {
                *out_raw.add(o0) = _mm512_reduce_add_ps(c0);
                *out_raw.add(o0 + 1) = _mm512_reduce_add_ps(c1);
                *out_raw.add(o0 + 2) = _mm512_reduce_add_ps(c2);
                *out_raw.add(o0 + 3) = _mm512_reduce_add_ps(c3);
            }
            return;
        }
    }

    while t < batch {
        let xtp = unsafe { x_ptr.add(tok(t) * cols) };
        for r in 0..n_r {
            let mut acc = _mm512_setzero_ps();
            let mut k = 0usize;
            while k < cols {
                unsafe {
                    acc = _mm512_fmadd_ps(
                        _mm512_loadu_ps(w_ptr.add(r * cols + k)),
                        _mm512_loadu_ps(xtp.add(k)),
                        acc,
                    );
                }
                k += 16;
            }
            unsafe {
                *out_raw.add(t * total_rows + row_start + r) = _mm512_reduce_add_ps(acc);
            }
        }
        t += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_rows_f32(
    w_tile: &[f32],
    n_r: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    out_ptr: SendMutPtr,
    row_start: usize,
    total_rows: usize,
) {
    gemm_rows_f32_inner(w_tile, n_r, cols, x_batch, None, batch, out_ptr, row_start, total_rows);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_rows_f32_inner(
    w_tile: &[f32],
    n_r: usize,
    cols: usize,
    x_batch: &[f32],
    tok_indices: Option<&[usize]>,
    batch: usize,
    out_ptr: SendMutPtr,
    row_start: usize,
    total_rows: usize,
) {
    debug_assert!((1..=4).contains(&n_r));
    #[cfg(target_arch = "x86_64")]
    {
        if cols.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check guarantees AVX-512F and cols is a multiple of 16.
            unsafe {
                gemm_rows_f32_avx512(
                    w_tile,
                    n_r,
                    cols,
                    x_batch,
                    tok_indices,
                    batch,
                    out_ptr,
                    row_start,
                    total_rows,
                );
            }
            return;
        }
    }
    gemm_rows_f32_scalar(
        w_tile,
        n_r,
        cols,
        x_batch,
        tok_indices,
        batch,
        out_ptr,
        row_start,
        total_rows,
    );
}

#[allow(clippy::too_many_arguments)]
fn matmat_rows_seq(
    data: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x_batch: &[f32],
    batch: usize,
    out_batch: &mut [f32],
    decode_row: impl Fn(&[u8], usize, &mut [f32]),
) {
    assert_eq!(data.len(), rows * row_bytes);
    assert_eq!(x_batch.len(), batch * cols);
    assert_eq!(out_batch.len(), batch * rows);
    let mut w_tile = vec![0.0_f32; 4 * cols];
    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
    let mut r = 0usize;
    while r < rows {
        let n_r = (rows - r).min(4);
        for ri in 0..n_r {
            let off = (r + ri) * row_bytes;
            decode_row(
                &data[off..off + row_bytes],
                cols,
                &mut w_tile[ri * cols..(ri + 1) * cols],
            );
        }
        gemm_rows_f32(&w_tile, n_r, cols, x_batch, batch, out_ptr, r, rows);
        r += n_r;
    }
}

#[allow(clippy::too_many_arguments)]
fn matmat_rows_par(
    data: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x_batch: &[f32],
    batch: usize,
    out_batch: &mut [f32],
    decode_row: impl Fn(&[u8], usize, &mut [f32]) + Sync,
) {
    assert_eq!(data.len(), rows * row_bytes);
    assert_eq!(x_batch.len(), batch * cols);
    assert_eq!(out_batch.len(), batch * rows);
    if rows * cols * batch < PAR_WORK_THRESHOLD || rows < 16 {
        matmat_rows_seq(data, rows, cols, row_bytes, x_batch, batch, out_batch, decode_row);
        return;
    }
    let chunk_rows = par_chunk_rows(rows);
    let n_chunks = rows.div_ceil(chunk_rows);
    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
    pool::parallel_for_dynamic(n_chunks, |ci| {
        W_TILE_TLS.with(|cell| {
            let mut w_tile = cell.borrow_mut();
            let need = 4 * cols;
            if w_tile.len() < need {
                w_tile.resize(need, 0.0);
            }
            let r_start = ci * chunk_rows;
            let r_end = (r_start + chunk_rows).min(rows);
            let mut r = r_start;
            while r < r_end {
                let n_r = (r_end - r).min(4);
                for ri in 0..n_r {
                    let off = (r + ri) * row_bytes;
                    decode_row(
                        &data[off..off + row_bytes],
                        cols,
                        &mut w_tile[ri * cols..(ri + 1) * cols],
                    );
                }
                gemm_rows_f32(&w_tile[..need], n_r, cols, x_batch, batch, out_ptr, r, rows);
                r += n_r;
            }
        });
    });
}

#[inline]
fn dot_f32_scalar(row: &[f32], x: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let (row_chunks, row_rem) = row.as_chunks::<16>();
    let (x_chunks, x_rem) = x.as_chunks::<16>();
    for (wv, xv) in row_chunks.iter().zip(x_chunks.iter()) {
        for i in 0..8 {
            acc[i] = wv[i].mul_add(xv[i], acc[i]);
            acc[i] = wv[8 + i].mul_add(xv[8 + i], acc[i]);
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for (&wv, &xv) in row_rem.iter().zip(x_rem.iter()) {
        sum = wv.mul_add(xv, sum);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(row: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = x.len();
    let w_ptr = row.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(i)), _mm256_loadu_ps(x_ptr.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(w_ptr.add(i + 8)),
                _mm256_loadu_ps(x_ptr.add(i + 8)),
                acc1,
            );
        }
        i += 16;
    }
    if i + 8 <= len {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(i)), _mm256_loadu_ps(x_ptr.add(i)), acc0);
        }
        i += 8;
    }
    let sum8 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum8);
    let lo = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    while i < len {
        unsafe {
            sum = (*row.get_unchecked(i)).mul_add(*x.get_unchecked(i), sum);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(row: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = x.len();
    let w_ptr = row.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i)), _mm512_loadu_ps(x_ptr.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(w_ptr.add(i + 16)),
                _mm512_loadu_ps(x_ptr.add(i + 16)),
                acc1,
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i)), _mm512_loadu_ps(x_ptr.add(i)), acc0);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        unsafe {
            sum = (*row.get_unchecked(i)).mul_add(*x.get_unchecked(i), sum);
        }
        i += 1;
    }
    sum
}

/// Fused 4-row FP32 matvec sharing `x` loads while preserving the exact 2-accumulator AVX-512
/// reduction order of `ops::dot_bf16_f32_avx512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_4rows_avx512(w_base: *const f32, cols: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let r0 = w_base;
    let r1 = unsafe { w_base.add(cols) };
    let r2 = unsafe { w_base.add(cols * 2) };
    let r3 = unsafe { w_base.add(cols * 3) };

    let mut a00 = _mm512_setzero_ps();
    let mut a01 = _mm512_setzero_ps();
    let mut a10 = _mm512_setzero_ps();
    let mut a11 = _mm512_setzero_ps();
    let mut a20 = _mm512_setzero_ps();
    let mut a21 = _mm512_setzero_ps();
    let mut a30 = _mm512_setzero_ps();
    let mut a31 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= cols {
        unsafe {
            let x0 = _mm512_loadu_ps(x_ptr.add(i));
            let x1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            a00 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(i)), x0, a00);
            a01 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(i + 16)), x1, a01);
            a10 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(i)), x0, a10);
            a11 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(i + 16)), x1, a11);
            a20 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(i)), x0, a20);
            a21 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(i + 16)), x1, a21);
            a30 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(i)), x0, a30);
            a31 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(i + 16)), x1, a31);
        }
        i += 32;
    }
    if i + 16 <= cols {
        unsafe {
            let x0 = _mm512_loadu_ps(x_ptr.add(i));
            a00 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(i)), x0, a00);
            a10 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(i)), x0, a10);
            a20 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(i)), x0, a20);
            a30 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(i)), x0, a30);
        }
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    let mut s1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
    let mut s2 = _mm512_reduce_add_ps(_mm512_add_ps(a20, a21));
    let mut s3 = _mm512_reduce_add_ps(_mm512_add_ps(a30, a31));
    while i < cols {
        unsafe {
            let xv = *x.get_unchecked(i);
            s0 = (*r0.add(i)).mul_add(xv, s0);
            s1 = (*r1.add(i)).mul_add(xv, s1);
            s2 = (*r2.add(i)).mul_add(xv, s2);
            s3 = (*r3.add(i)).mul_add(xv, s3);
        }
        i += 1;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

/// Matrix-vector multiply `out = W @ x` for pre-decoded row-major FP32 weights `[rows, cols]`.
/// Preserves the exact FMA reduction order of `ops::matvec_bf16_bytes` (bit-exact `0.0` parity).
pub fn matvec_f32(w_f32: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w_f32.len(), rows * cols);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);

    #[cfg(target_arch = "x86_64")]
    let isa = if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        2u8
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        1u8
    } else {
        0u8
    };

    let mut r = 0usize;
    #[cfg(target_arch = "x86_64")]
    if isa == 2 {
        while r + 4 <= rows {
            let mut tmp = [0.0_f32; 4];
            // SAFETY: `isa == 2` verified AVX-512F and `r + 4 <= rows`.
            unsafe {
                dot_f32_4rows_avx512(w_f32.as_ptr().add(r * cols), cols, x, &mut tmp);
            }
            out[r..r + 4].copy_from_slice(&tmp);
            r += 4;
        }
    }
    while r < rows {
        let row = &w_f32[r * cols..(r + 1) * cols];
        #[cfg(target_arch = "x86_64")]
        match isa {
            2 => {
                // SAFETY: `isa == 2` verified AVX-512F.
                out[r] = unsafe { dot_f32_avx512(row, x) };
                r += 1;
                continue;
            }
            1 => {
                // SAFETY: `isa == 1` verified AVX2 + FMA.
                out[r] = unsafe { dot_f32_avx2(row, x) };
                r += 1;
                continue;
            }
            _ => {}
        }
        out[r] = dot_f32_scalar(row, x);
        r += 1;
    }
}

/// Batched matrix-matrix multiply `out_batch = x_batch @ W^T` for pre-decoded row-major FP32 weights `[rows, cols]`.
pub fn matmat_f32(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    out_batch: &mut [f32],
) {
    if batch == 1 {
        matvec_f32(w_f32, rows, cols, x_batch, out_batch);
        return;
    }
    assert_eq!(w_f32.len(), rows * cols);
    assert_eq!(x_batch.len(), batch * cols);
    assert_eq!(out_batch.len(), batch * rows);
    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
    if rows < 16 && rows * cols * batch >= 262_144 && batch >= 8 {
        let chunk_t = (batch.div_ceil(pool::num_threads() * 2).div_ceil(4) * 4).clamp(4, 16);
        let n_chunks = batch.div_ceil(chunk_t);
        pool::parallel_for_dynamic(n_chunks, |ci| {
            let t0 = ci * chunk_t;
            let nb = (batch - t0).min(chunk_t);
            // SAFETY: Each chunk `ci` writes disjoint `[t0 * rows..(t0 + nb) * rows)`.
            let sub_out = SendMutPtr(unsafe { { out_ptr }.0.add(t0 * rows) });
            let sub_x = &x_batch[t0 * cols..(t0 + nb) * cols];
            let mut r = 0usize;
            while r < rows {
                let n_r = (rows - r).min(4);
                gemm_rows_f32(
                    &w_f32[r * cols..(r + n_r) * cols],
                    n_r,
                    cols,
                    sub_x,
                    nb,
                    sub_out,
                    r,
                    rows,
                );
                r += n_r;
            }
        });
        return;
    }
    if rows * cols * batch >= PAR_WORK_THRESHOLD && rows >= 16 {
        let chunk_rows = par_chunk_rows(rows);
        let n_chunks = rows.div_ceil(chunk_rows);
        pool::parallel_for_dynamic(n_chunks, |ci| {
            let r_start = ci * chunk_rows;
            let r_end = (r_start + chunk_rows).min(rows);
            let mut r = r_start;
            while r < r_end {
                let n_r = (r_end - r).min(4);
                gemm_rows_f32(
                    &w_f32[r * cols..(r + n_r) * cols],
                    n_r,
                    cols,
                    x_batch,
                    batch,
                    out_ptr,
                    r,
                    rows,
                );
                r += n_r;
            }
        });
        return;
    }
    let mut r = 0usize;
    while r < rows {
        let n_r = (rows - r).min(4);
        gemm_rows_f32(
            &w_f32[r * cols..(r + n_r) * cols],
            n_r,
            cols,
            x_batch,
            batch,
            out_ptr,
            r,
            rows,
        );
        r += n_r;
    }
}

/// Batched matrix-matrix multiply `out_batch = x_batch @ W^T` for BF16 byte weights.
pub fn matmat_bf16_bytes(
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    out_batch: &mut [f32],
) {
    if batch == 1 {
        crate::ops::matvec_bf16_bytes(w_bytes, rows, cols, x_batch, out_batch);
        return;
    }
    assert_eq!(w_bytes.len(), rows * cols * 2);
    assert_eq!(x_batch.len(), batch * cols);
    assert_eq!(out_batch.len(), batch * rows);
    if rows < 16 && rows * cols * batch >= 262_144 && batch >= 8 {
        let row_bytes = cols * 2;
        let mut w_dec = W_TILE_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let need = rows * cols;
        if w_dec.len() < need {
            w_dec.resize(need, 0.0);
        }
        for r in 0..rows {
            decode_row_bf16(
                &w_bytes[r * row_bytes..(r + 1) * row_bytes],
                cols,
                &mut w_dec[r * cols..(r + 1) * cols],
            );
        }
        matmat_f32(&w_dec[..need], rows, cols, x_batch, batch, out_batch);
        W_TILE_TLS.with(|c| *c.borrow_mut() = w_dec);
        return;
    }
    matmat_rows_par(
        w_bytes,
        rows,
        cols,
        cols * 2,
        x_batch,
        batch,
        out_batch,
        decode_row_bf16,
    );
}

/// Batched matrix-matrix multiply `out_batch = x_batch @ W^T` for a BF16 tensor `[rows, cols]`.
#[inline]
pub fn matmat_bf16(w: &Bf16Tensor, x_batch: &[f32], batch: usize, out_batch: &mut [f32]) {
    let rows = w.shape[0];
    let cols = w.shape[1];
    matmat_bf16_bytes(w.bytes(), rows, cols, x_batch, batch, out_batch);
}

/// Dense projection weight stored as BF16, repacked `w8_r16`, unrotated `w8_g64`, or FWHT-rotated quantized bytes.
#[derive(Clone)]
pub enum LinearWeight {
    Bf16(Bf16Tensor),
    W8R16 {
        r16: W8R16Buf,
        rows: usize,
        cols: usize,
    },
    W8G64 {
        data: RawBytesTensor,
        rows: usize,
        cols: usize,
    },
    FwhtW4G64 {
        data: RawBytesTensor,
        rows: usize,
        cols: usize,
    },
    FwhtRegD4G32 {
        data: RawBytesTensor,
        rows: usize,
        cols: usize,
        codebook: Arc<FwhtRegD4Codebook>,
    },
}

/// Choose chunk size (always a multiple of 32) for parallel W8R16 row dispatch.
/// Enforces `chunk_rows >= 32` so dense projections (`rows <= 2048`) stay on `2groups`,
/// and prefers multiples of 64 for single-token `matvec` when `rows >= n_threads * 128`
/// so all cores run the `4groups` (64-row) kernel with `>= 2` chunks/core.
#[inline]
fn par_chunk_rows_r16(rows: usize, for_1tok: bool) -> usize {
    let n_threads = pool::num_threads();
    if for_1tok && rows >= n_threads * 128 {
        let target = n_threads * 4;
        let raw = rows.div_ceil(target);
        (raw.div_ceil(64) * 64).clamp(64, 256)
    } else {
        let target = n_threads * 4;
        let raw = rows.div_ceil(target);
        (raw.div_ceil(32) * 32).clamp(32, 128)
    }
}

impl LinearWeight {
    /// Construct a `W8` linear weight, repacking into `w8_r16` VNNI layout and dropping the
    /// source `RawBytesTensor` mapping when AVX-512 VNNI is available.
    pub fn from_w8_g64(data: RawBytesTensor, rows: usize, cols: usize) -> Self {
        if has_avx512_vnni() {
            data.advise_sequential();
            data.advise_will_need();
            let r16 = W8R16Buf::from_w8_g64(data.bytes(), 1, rows, cols);
            data.advise_dont_need();
            drop(data);
            return Self::W8R16 { r16, rows, cols };
        }
        Self::W8G64 { data, rows, cols }
    }

    #[inline]
    pub fn is_w8_r16(&self) -> bool {
        matches!(self, Self::W8R16 { .. })
    }

    #[inline]
    pub fn is_fwht(&self) -> bool {
        matches!(self, Self::FwhtW4G64 { .. } | Self::FwhtRegD4G32 { .. })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape[0],
            Self::W8R16 { rows, .. }
            | Self::W8G64 { rows, .. }
            | Self::FwhtW4G64 { rows, .. }
            | Self::FwhtRegD4G32 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape[1],
            Self::W8R16 { cols, .. }
            | Self::W8G64 { cols, .. }
            | Self::FwhtW4G64 { cols, .. }
            | Self::FwhtRegD4G32 { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn matvec(&self, x_or_x_rot: &[f32], out: &mut [f32]) {
        match self {
            Self::Bf16(t) => matvec_bf16(t, x_or_x_rot, out),
            Self::W8R16 { r16, rows, cols } => {
                #[cfg(target_arch = "x86_64")]
                {
                    assert_eq!(x_or_x_rot.len(), *cols);
                    assert_eq!(out.len(), *rows);
                    let mut guard = ActScratchGuard::take(0);
                    guard.act.quantize(x_or_x_rot, 1, *cols);
                    let out_ptr = SendMutPtr(out.as_mut_ptr());
                    if *rows * *cols < PAR_WORK_THRESHOLD || *rows < 32 {
                        w8r16_1tok_row_range_avx512(
                            r16, 0, *cols, &guard.act, 0, 0, *rows, out_ptr,
                        );
                    } else {
                        let chunk_rows = par_chunk_rows_r16(*rows, true);
                        let n_chunks = rows.div_ceil(chunk_rows);
                        let act_ref = &guard.act;
                        pool::parallel_for_dynamic(n_chunks, |ci| {
                            let r_start = ci * chunk_rows;
                            let n_r = (*rows - r_start).min(chunk_rows);
                            w8r16_1tok_row_range_avx512(
                                r16, 0, *cols, act_ref, 0, r_start, n_r, out_ptr,
                            );
                        });
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (r16, rows, cols);
                    unreachable!("W8R16 requires x86_64 AVX-512 VNNI");
                }
            }
            Self::W8G64 { data, rows, cols } => {
                matvec_w8_g64(data.bytes(), *rows, *cols, x_or_x_rot, out)
            }
            Self::FwhtW4G64 { data, rows, cols } => {
                matvec_fwht_w4_g64(data.bytes(), *rows, *cols, x_or_x_rot, out)
            }
            Self::FwhtRegD4G32 {
                data,
                rows,
                cols,
                codebook,
            } => matvec_fwht_reg_d4_g32(data.bytes(), *rows, *cols, codebook, x_or_x_rot, out),
        }
    }

    /// Batched projection `out_batch[t] = W @ x_batch[t]` for `batch` tokens.
    #[inline]
    pub fn matmat(&self, x_batch: &[f32], batch: usize, out_batch: &mut [f32]) {
        if batch == 1 {
            self.matvec(x_batch, out_batch);
            return;
        }
        match self {
            Self::Bf16(t) => matmat_bf16(t, x_batch, batch, out_batch),
            Self::W8R16 { r16, rows, cols } => {
                #[cfg(target_arch = "x86_64")]
                {
                    assert_eq!(x_batch.len(), batch * *cols);
                    assert_eq!(out_batch.len(), batch * *rows);
                    let mut guard = ActScratchGuard::take(0);
                    guard.panels.pack_f32_contiguous(x_batch, batch, *cols);
                    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
                    let p_bytes = guard.panels.bytes.as_slice();
                    let p_descs = guard.panels.descs.as_slice();
                    if *rows * *cols * batch < PAR_WORK_THRESHOLD || *rows < 32 {
                        w8r16_panels_row_range_avx512(
                            r16, 0, *rows, p_bytes, p_descs, 0, *rows, out_ptr,
                        );
                    } else {
                        let n_threads = pool::num_threads();
                        let n_r32 = rows.div_ceil(32);
                        if n_r32 < n_threads && p_descs.len() >= 2 {
                            // Bit-exact batch-panel split (e.g. `hc.down` `[256, 8192]`): keeps all
                            // cores running `2groups` with identical K-reduction order and adjacent
                            // same-CCD L3 sharing on each 32-row weight strip.
                            let b_splits = n_threads.div_ceil(n_r32).min(p_descs.len());
                            let mut desc_tok_off = Vec::with_capacity(b_splits + 1);
                            let mut desc_idx_off = Vec::with_capacity(b_splits + 1);
                            let mut acc_tok = 0usize;
                            for bi in 0..b_splits {
                                let d_start = (bi * p_descs.len()) / b_splits;
                                let d_end = ((bi + 1) * p_descs.len()) / b_splits;
                                desc_idx_off.push(d_start);
                                desc_tok_off.push(acc_tok);
                                for pd in &p_descs[d_start..d_end] {
                                    acc_tok += pd.width;
                                }
                            }
                            desc_idx_off.push(p_descs.len());
                            desc_tok_off.push(acc_tok);
                            pool::parallel_for_dynamic(n_r32 * b_splits, |ti| {
                                let rg = ti / b_splits;
                                let bi = ti % b_splits;
                                let r_start = rg * 32;
                                let n_r = (*rows - r_start).min(32);
                                let d_start = desc_idx_off[bi];
                                let d_end = desc_idx_off[bi + 1];
                                let tok_start = desc_tok_off[bi];
                                let sub_out = SendMutPtr(unsafe {
                                    { out_ptr }.0.add(tok_start * *rows)
                                });
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    0,
                                    *rows,
                                    p_bytes,
                                    &p_descs[d_start..d_end],
                                    r_start,
                                    n_r,
                                    sub_out,
                                );
                            });
                        } else {
                            let chunk_rows = par_chunk_rows_r16(*rows, false);
                            let n_chunks = rows.div_ceil(chunk_rows);
                            pool::parallel_for_dynamic(n_chunks, |ci| {
                                let r_start = ci * chunk_rows;
                                let n_r = (*rows - r_start).min(chunk_rows);
                                w8r16_panels_row_range_avx512(
                                    r16, 0, *rows, p_bytes, p_descs, r_start, n_r, out_ptr,
                                );
                            });
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (r16, rows, cols);
                    unreachable!("W8R16 requires x86_64 AVX-512 VNNI");
                }
            }
            Self::W8G64 { data, rows, cols } => {
                #[cfg(target_arch = "x86_64")]
                if has_avx512f() {
                    let rb = w8_row_bytes(*cols);
                    assert_eq!(out_batch.len(), batch * *rows);
                    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
                    if *rows * *cols * batch < PAR_WORK_THRESHOLD || *rows < 16 {
                        matmat_w8_g64_row_range_avx512(
                            data.bytes(),
                            rb,
                            *cols,
                            x_batch,
                            batch,
                            0,
                            *rows,
                            out_ptr,
                            *rows,
                        );
                    } else {
                        let chunk_rows = par_chunk_rows(*rows);
                        let n_chunks = rows.div_ceil(chunk_rows);
                        pool::parallel_for_dynamic(n_chunks, |ci| {
                            let r_start = ci * chunk_rows;
                            let n_r = (*rows - r_start).min(chunk_rows);
                            matmat_w8_g64_row_range_avx512(
                                data.bytes(),
                                rb,
                                *cols,
                                x_batch,
                                batch,
                                r_start,
                                n_r,
                                out_ptr,
                                *rows,
                            );
                        });
                    }
                    return;
                }
                matmat_rows_par(
                    data.bytes(),
                    *rows,
                    *cols,
                    w8_row_bytes(*cols),
                    x_batch,
                    batch,
                    out_batch,
                    decode_row_w8_g64,
                );
            }
            Self::FwhtW4G64 { data, rows, cols } => matmat_rows_par(
                data.bytes(),
                *rows,
                *cols,
                fwht_w4_row_bytes(*cols),
                x_batch,
                batch,
                out_batch,
                decode_row_fwht_w4_g64,
            ),
            Self::FwhtRegD4G32 {
                data,
                rows,
                cols,
                codebook,
            } => {
                let cb = codebook.as_ref();
                matmat_rows_par(
                    data.bytes(),
                    *rows,
                    *cols,
                    fwht_reg_d4_row_bytes(*cols),
                    x_batch,
                    batch,
                    out_batch,
                    |row, c, dst| decode_row_fwht_reg_d4_g32(row, c, cb, dst),
                );
            }
        }
    }

    fn matvec_row_range(&self, x_or_x_rot: &[f32], row_start: usize, out_slice: &mut [f32]) {
        match self {
            Self::Bf16(t) => {
                let cols = t.shape[1];
                let rows = out_slice.len();
                let slice = t.slice_bytes(row_start * cols, rows * cols);
                crate::ops::matvec_bf16_bytes_seq(slice, rows, cols, x_or_x_rot, out_slice);
            }
            Self::W8R16 { .. } => {
                unreachable!("W8R16 handled directly in matvec_fused_par");
            }
            Self::W8G64 { data, cols, .. } => {
                let rb = w8_row_bytes(*cols);
                matvec_w8_g64_rows(select_w4_kernel(), data.bytes(), rb, row_start, x_or_x_rot, out_slice);
            }
            Self::FwhtW4G64 { data, cols, .. } => {
                let rb = fwht_w4_row_bytes(*cols);
                matvec_fwht_w4_g64_rows(select_w4_kernel(), data.bytes(), rb, row_start, x_or_x_rot, out_slice);
            }
            Self::FwhtRegD4G32 {
                data,
                cols,
                codebook,
                ..
            } => {
                let rb = fwht_reg_d4_row_bytes(*cols);
                let bytes = data.bytes();
                let kernel = select_reg_d4_kernel();
                for (i, o) in out_slice.iter_mut().enumerate() {
                    let r = row_start + i;
                    *o = dot_fwht_reg_d4_g32_row(kernel, &bytes[r * rb..(r + 1) * rb], x_or_x_rot, codebook);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmat_row_range(
        &self,
        x_batch: &[f32],
        batch: usize,
        row_start: usize,
        n_rows: usize,
        out_ptr: SendMutPtr,
        total_rows: usize,
        w_tile: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if let Self::W8G64 { data, cols, .. } = self
            && has_avx512f()
        {
            matmat_w8_g64_row_range_avx512(
                data.bytes(),
                w8_row_bytes(*cols),
                *cols,
                x_batch,
                batch,
                row_start,
                n_rows,
                out_ptr,
                total_rows,
            );
            return;
        }
        let (bytes, cols, row_bytes, kind): (&[u8], usize, usize, Option<&FwhtRegD4Codebook>) = match self {
            Self::Bf16(t) => (t.bytes(), t.shape[1], t.shape[1] * 2, None),
            Self::W8R16 { .. } => unreachable!("W8R16 handled directly in matmat_fused_par"),
            Self::W8G64 { data, cols, .. } => (data.bytes(), *cols, w8_row_bytes(*cols), None),
            Self::FwhtW4G64 { data, cols, .. } => (data.bytes(), *cols, fwht_w4_row_bytes(*cols), None),
            Self::FwhtRegD4G32 {
                data,
                cols,
                codebook,
                ..
            } => (data.bytes(), *cols, fwht_reg_d4_row_bytes(*cols), Some(codebook.as_ref())),
        };
        let r_end = row_start + n_rows;
        let mut r = row_start;
        while r < r_end {
            let n_r = (r_end - r).min(4);
            for ri in 0..n_r {
                let off = (r + ri) * row_bytes;
                let row = &bytes[off..off + row_bytes];
                let dst = &mut w_tile[ri * cols..(ri + 1) * cols];
                match self {
                    Self::Bf16(_) => decode_row_bf16(row, cols, dst),
                    Self::W8R16 { .. } => unreachable!(),
                    Self::W8G64 { .. } => decode_row_w8_g64(row, cols, dst),
                    Self::FwhtW4G64 { .. } => decode_row_fwht_w4_g64(row, cols, dst),
                    Self::FwhtRegD4G32 { .. } => {
                        decode_row_fwht_reg_d4_g32(row, cols, kind.unwrap(), dst)
                    }
                }
            }
            gemm_rows_f32(&w_tile[..4 * cols], n_r, cols, x_batch, batch, out_ptr, r, total_rows);
            r += n_r;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmat_row_range_out0(
        &self,
        x_batch: &[f32],
        batch: usize,
        row_start: usize,
        n_rows: usize,
        out_ptr: SendMutPtr,
        w_tile: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if let Self::W8G64 { data, cols, .. } = self
            && has_avx512f()
        {
            let rb = w8_row_bytes(*cols);
            matmat_w8_g64_row_range_avx512(
                &data.bytes()[row_start * rb..],
                rb,
                *cols,
                x_batch,
                batch,
                0,
                n_rows,
                out_ptr,
                n_rows,
            );
            return;
        }
        let (bytes, cols, row_bytes, kind): (&[u8], usize, usize, Option<&FwhtRegD4Codebook>) = match self {
            Self::Bf16(t) => (t.bytes(), t.shape[1], t.shape[1] * 2, None),
            Self::W8R16 { .. } => unreachable!("W8R16 handled directly in hc_up_fused_mix_par"),
            Self::W8G64 { data, cols, .. } => (data.bytes(), *cols, w8_row_bytes(*cols), None),
            Self::FwhtW4G64 { data, cols, .. } => (data.bytes(), *cols, fwht_w4_row_bytes(*cols), None),
            Self::FwhtRegD4G32 {
                data,
                cols,
                codebook,
                ..
            } => (data.bytes(), *cols, fwht_reg_d4_row_bytes(*cols), Some(codebook.as_ref())),
        };
        let r_end = row_start + n_rows;
        let mut r = row_start;
        while r < r_end {
            let n_r = (r_end - r).min(4);
            for ri in 0..n_r {
                let off = (r + ri) * row_bytes;
                let row = &bytes[off..off + row_bytes];
                let dst = &mut w_tile[ri * cols..(ri + 1) * cols];
                match self {
                    Self::Bf16(_) => decode_row_bf16(row, cols, dst),
                    Self::W8R16 { .. } => unreachable!(),
                    Self::W8G64 { .. } => decode_row_w8_g64(row, cols, dst),
                    Self::FwhtW4G64 { .. } => decode_row_fwht_w4_g64(row, cols, dst),
                    Self::FwhtRegD4G32 { .. } => {
                        decode_row_fwht_reg_d4_g32(row, cols, kind.unwrap(), dst)
                    }
                }
            }
            gemm_rows_f32(&w_tile[..4 * cols], n_r, cols, x_batch, batch, out_ptr, r - row_start, n_rows);
            r += n_r;
        }
    }
}

/// Borrowed arguments for fusing `hc.inject` (`inj_w`, `norm_all`, `hc_count`, `inj_out`) into `hc.down`.
pub type HcInjectArgs<'a> = (&'a [f32], &'a [f32], usize, &'a mut [f32]);

/// Fused Hyper-Connection `hc.down` (+ inline `* inv_hc` + `silu`) and `hc.inject` (`norm_all -> inj_out`)
/// in a single parallel dispatch, eliminating the separate `hc.inject` barrier, the `norm_all` L3/DRAM reload,
/// and the single-threaded `silu` pass over `down_out`.
#[allow(clippy::too_many_arguments)]
pub fn hc_down_and_inject_par(
    down: &LinearWeight,
    down_in: &[f32],
    batch: usize,
    inv_hc: f32,
    down_out: &mut [f32],
    inject: Option<HcInjectArgs<'_>>,
) {
    let rows = down.rows();
    let cols = down.cols();
    assert_eq!(down_in.len(), batch * cols);
    assert_eq!(down_out.len(), batch * rows);
    if let Some((w, norm, hc_c, out)) = &inject {
        assert_eq!(w.len(), *hc_c * cols);
        assert_eq!(norm.len(), batch * cols);
        assert_eq!(out.len(), batch * *hc_c);
    }
    if batch == 0 {
        return;
    }

    let finish_inject = |inj_out: &mut [f32]| {
        for v in inj_out.iter_mut() {
            *v *= inv_hc;
        }
        crate::ops::sigmoid_slice_in_place(inj_out);
        for v in inj_out.iter_mut() {
            *v *= 2.0;
        }
    };

    let mut inject = inject;
    if batch == 1 {
        let inline_silu = rows.is_multiple_of(16);
        let down_out_ptr = SendMutPtr(down_out.as_mut_ptr());
        let inj_meta = inject.as_mut().map(|(w, norm, hc_c, out)| {
            assert_eq!(w.len(), *hc_c * cols);
            assert_eq!(norm.len(), cols);
            assert_eq!(out.len(), *hc_c);
            (*w, *norm, *hc_c, SendMutPtr(out.as_mut_ptr()))
        });

        #[cfg(target_arch = "x86_64")]
        if let LinearWeight::W8R16 { r16, .. } = down {
            let mut guard = ActScratchGuard::take(0);
            guard.act.quantize_seq(down_in, 1, cols);
            if rows * cols < PAR_WORK_THRESHOLD || rows < 32 {
                w8r16_1tok_row_range_avx512(r16, 0, cols, &guard.act, 0, 0, rows, down_out_ptr);
                crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
                if let Some((inj_w, norm_all, hc_count, inj_out)) = inject {
                    matvec_f32(inj_w, hc_count, cols, norm_all, inj_out);
                    finish_inject(inj_out);
                }
                return;
            }
            let chunk_rows = par_chunk_rows_r16(rows, true);
            let n_down = rows.div_ceil(chunk_rows);
            let n_inj = usize::from(inj_meta.is_some());
            let act_ref = &guard.act;
            pool::parallel_for_dynamic(n_inj + n_down, |ti| {
                if ti < n_inj {
                    let (inj_w, norm_all, hc_count, inj_ptr) = inj_meta.unwrap();
                    // SAFETY: Task 0 exclusively owns `inj_out[..hc_count]`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(inj_ptr.0, hc_count) };
                    matvec_f32(inj_w, hc_count, cols, norm_all, dst);
                    finish_inject(dst);
                } else {
                    let ci = ti - n_inj;
                    let r_start = ci * chunk_rows;
                    let n_r = (rows - r_start).min(chunk_rows);
                    w8r16_1tok_row_range_avx512(
                        r16, 0, cols, act_ref, 0, r_start, n_r, down_out_ptr,
                    );
                    if inline_silu {
                        // SAFETY: Task owns disjoint `[r_start..r_start + n_r)`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut({ down_out_ptr }.0.add(r_start), n_r)
                        };
                        crate::ops::scale_silu_slice_in_place(dst, inv_hc);
                    }
                }
            });
            if !inline_silu {
                crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
            }
            return;
        }

        if rows * cols < PAR_WORK_THRESHOLD || rows < 16 {
            down.matvec_row_range(down_in, 0, down_out);
            crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
            if let Some((inj_w, norm_all, hc_count, inj_out)) = inject {
                matvec_f32(inj_w, hc_count, cols, norm_all, inj_out);
                finish_inject(inj_out);
            }
            return;
        }
        let chunk_rows = if inline_silu {
            (par_chunk_rows(rows).div_ceil(16) * 16).clamp(16, 64).min(rows)
        } else {
            par_chunk_rows(rows)
        };
        let n_down = rows.div_ceil(chunk_rows);
        let n_inj = usize::from(inj_meta.is_some());
        pool::parallel_for_dynamic(n_inj + n_down, |ti| {
            if ti < n_inj {
                let (inj_w, norm_all, hc_count, inj_ptr) = inj_meta.unwrap();
                // SAFETY: Task 0 exclusively owns `inj_out[..hc_count]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(inj_ptr.0, hc_count) };
                matvec_f32(inj_w, hc_count, cols, norm_all, dst);
                finish_inject(dst);
            } else {
                let ci = ti - n_inj;
                let r_start = ci * chunk_rows;
                let n_r = (rows - r_start).min(chunk_rows);
                // SAFETY: Each task owns disjoint `[r_start..r_start + n_r)`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ down_out_ptr }.0.add(r_start), n_r)
                };
                down.matvec_row_range(down_in, r_start, dst);
                if inline_silu {
                    crate::ops::scale_silu_slice_in_place(dst, inv_hc);
                }
            }
        });
        if !inline_silu {
            crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
        }
        return;
    }

    // Batched path (`batch >= 2`): fuse `hc.down` (+ inline `scale_silu_slice_in_place`) + `hc.inject`.
    let inline_silu = rows.is_multiple_of(16);
    let n_threads = pool::num_threads();
    let down_out_ptr = SendMutPtr(down_out.as_mut_ptr());
    let inj_meta = inject.as_mut().map(|(w, norm, hc_c, out)| {
        assert_eq!(w.len(), *hc_c * cols);
        assert_eq!(norm.len(), batch * cols);
        assert_eq!(out.len(), batch * *hc_c);
        (*w, *norm, *hc_c, SendMutPtr(out.as_mut_ptr()))
    });
    let inj_chunk_t = if batch >= 8 {
        (batch.div_ceil(n_threads * 2).div_ceil(4) * 4).clamp(4, 16)
    } else {
        batch
    };
    let n_inj = if inj_meta.is_some() {
        batch.div_ceil(inj_chunk_t)
    } else {
        0
    };
    let run_inj_chunk = |ci: usize| {
        let (inj_w, norm_all, hc_count, inj_ptr) = inj_meta.unwrap();
        let t0 = ci * inj_chunk_t;
        let nb = (batch - t0).min(inj_chunk_t);
        let sub_out = SendMutPtr(unsafe { inj_ptr.0.add(t0 * hc_count) });
        let sub_x = &norm_all[t0 * cols..(t0 + nb) * cols];
        let mut r = 0usize;
        while r < hc_count {
            let n_r = (hc_count - r).min(4);
            gemm_rows_f32(
                &inj_w[r * cols..(r + n_r) * cols],
                n_r,
                cols,
                sub_x,
                nb,
                sub_out,
                r,
                hc_count,
            );
            r += n_r;
        }
    };

    #[cfg(target_arch = "x86_64")]
    if let LinearWeight::W8R16 { r16, .. } = down {
        let mut guard = ActScratchGuard::take(0);
        guard.panels.pack_f32_contiguous(down_in, batch, cols);
        let p_bytes = guard.panels.bytes.as_slice();
        let p_descs = guard.panels.descs.as_slice();
        if rows * cols * batch < PAR_WORK_THRESHOLD || rows < 32 {
            w8r16_panels_row_range_avx512(r16, 0, rows, p_bytes, p_descs, 0, rows, down_out_ptr);
            crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
            if let Some((inj_w, norm_all, hc_count, inj_out)) = inject {
                matmat_f32(inj_w, hc_count, cols, norm_all, batch, inj_out);
                finish_inject(inj_out);
            }
            return;
        }
        let n_r32 = rows.div_ceil(32);
        if n_r32 < n_threads && p_descs.len() >= 2 {
            let b_splits = n_threads.div_ceil(n_r32).min(p_descs.len());
            let mut desc_tok_off = Vec::with_capacity(b_splits + 1);
            let mut desc_idx_off = Vec::with_capacity(b_splits + 1);
            let mut acc_tok = 0usize;
            for bi in 0..b_splits {
                let d_start = (bi * p_descs.len()) / b_splits;
                let d_end = ((bi + 1) * p_descs.len()) / b_splits;
                desc_idx_off.push(d_start);
                desc_tok_off.push(acc_tok);
                for pd in &p_descs[d_start..d_end] {
                    acc_tok += pd.width;
                }
            }
            desc_idx_off.push(p_descs.len());
            desc_tok_off.push(acc_tok);
            let n_down = n_r32 * b_splits;
            pool::parallel_for_dynamic(n_inj + n_down, |ti| {
                if ti < n_inj {
                    run_inj_chunk(ti);
                    return;
                }
                let di = ti - n_inj;
                let rg = di / b_splits;
                let bi = di % b_splits;
                let r_start = rg * 32;
                let n_r = (rows - r_start).min(32);
                let d_start = desc_idx_off[bi];
                let d_end = desc_idx_off[bi + 1];
                let tok_start = desc_tok_off[bi];
                let tok_end = desc_tok_off[bi + 1];
                let sub_out = SendMutPtr(unsafe { { down_out_ptr }.0.add(tok_start * rows) });
                w8r16_panels_row_range_avx512(
                    r16,
                    0,
                    rows,
                    p_bytes,
                    &p_descs[d_start..d_end],
                    r_start,
                    n_r,
                    sub_out,
                );
                if inline_silu {
                    for t in tok_start..tok_end {
                        // SAFETY: Task owns disjoint `[tok_start..tok_end) x [r_start..r_start+n_r)`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                { down_out_ptr }.0.add(t * rows + r_start),
                                n_r,
                            )
                        };
                        crate::ops::scale_silu_slice_in_place(dst, inv_hc);
                    }
                }
            });
        } else {
            let chunk_rows = par_chunk_rows_r16(rows, false);
            let n_down = rows.div_ceil(chunk_rows);
            pool::parallel_for_dynamic(n_inj + n_down, |ti| {
                if ti < n_inj {
                    run_inj_chunk(ti);
                    return;
                }
                let ci = ti - n_inj;
                let r_start = ci * chunk_rows;
                let n_r = (rows - r_start).min(chunk_rows);
                w8r16_panels_row_range_avx512(
                    r16, 0, rows, p_bytes, p_descs, r_start, n_r, down_out_ptr,
                );
                if inline_silu {
                    for t in 0..batch {
                        // SAFETY: Task owns disjoint `[r_start..r_start + n_r)` for every `t`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                { down_out_ptr }.0.add(t * rows + r_start),
                                n_r,
                            )
                        };
                        crate::ops::scale_silu_slice_in_place(dst, inv_hc);
                    }
                }
            });
        }
        if !inline_silu {
            crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
        }
        if let Some((_, _, _, inj_out)) = inject {
            finish_inject(inj_out);
        }
        return;
    }

    let need_tile = !(has_avx512f() && matches!(down, LinearWeight::W8G64 { .. }));
    if rows * cols * batch < PAR_WORK_THRESHOLD || rows < 16 {
        let mut w_tile = if need_tile {
            vec![0.0_f32; 4 * cols]
        } else {
            Vec::new()
        };
        down.matmat_row_range(down_in, batch, 0, rows, down_out_ptr, rows, &mut w_tile);
        crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
        if let Some((inj_w, norm_all, hc_count, inj_out)) = inject {
            matmat_f32(inj_w, hc_count, cols, norm_all, batch, inj_out);
            finish_inject(inj_out);
        }
        return;
    }
    let chunk_rows = if inline_silu {
        (par_chunk_rows(rows).div_ceil(16) * 16).clamp(16, 64).min(rows)
    } else {
        par_chunk_rows(rows)
    };
    let n_down = rows.div_ceil(chunk_rows);
    pool::parallel_for_dynamic(n_inj + n_down, |ti| {
        if ti < n_inj {
            run_inj_chunk(ti);
            return;
        }
        let ci = ti - n_inj;
        let r_start = ci * chunk_rows;
        let n_r = (rows - r_start).min(chunk_rows);
        if need_tile {
            W_TILE_TLS.with(|cell| {
                let mut w_tile = cell.borrow_mut();
                let need = 4 * cols;
                if w_tile.len() < need {
                    w_tile.resize(need, 0.0);
                }
                down.matmat_row_range(
                    down_in,
                    batch,
                    r_start,
                    n_r,
                    down_out_ptr,
                    rows,
                    &mut w_tile[..need],
                );
            });
        } else {
            down.matmat_row_range(down_in, batch, r_start, n_r, down_out_ptr, rows, &mut []);
        }
        if inline_silu {
            for t in 0..batch {
                // SAFETY: Task owns disjoint `[r_start..r_start + n_r)` for every `t`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ down_out_ptr }.0.add(t * rows + r_start), n_r)
                };
                crate::ops::scale_silu_slice_in_place(dst, inv_hc);
            }
        }
    });
    if !inline_silu {
        crate::ops::scale_silu_slice_in_place(down_out, inv_hc);
    }
    if let Some((_, _, _, inj_out)) = inject {
        finish_inject(inj_out);
    }
}

/// Fused Hyper-Connection `hc.up` + `sigmoid` + `hc_count`-stream weighted mix epilogue:
/// partitions output hidden channels `0..hidden` across worker threads (saturating all 16 cores
/// for every `batch >= 1`) and computes each channel slice's `hc.up` rows in an L1d-resident
/// buffer, eliminating the `[batch, hc_count * hidden]` `hc_up_all` DRAM traffic and epilogue barrier.
#[allow(clippy::too_many_arguments)]
pub fn hc_up_fused_mix_par(
    up: &LinearWeight,
    up_in: &[f32],
    norm_all: &[f32],
    batch: usize,
    hc_count: usize,
    hidden: usize,
    mixed_out: &mut [f32],
) {
    let cols = up.cols();
    let hc_hidden = hc_count * hidden;
    assert!(hc_count > 0);
    assert_eq!(up.rows(), hc_hidden);
    assert_eq!(up_in.len(), batch * cols);
    assert_eq!(norm_all.len(), batch * hc_hidden);
    assert_eq!(mixed_out.len(), batch * hidden);
    if batch == 0 || hidden == 0 {
        return;
    }
    let inv_hc = 1.0 / (hc_count as f32);

    let can_channel_split = !up.is_w8_r16() || hidden.is_multiple_of(32);
    if !can_channel_split {
        let mut up_all = vec![0.0_f32; batch * hc_hidden];
        up.matmat(up_in, batch, &mut up_all);
        if batch == 1 {
            crate::ops::sigmoid_slice_in_place(&mut up_all);
            mixed_out.fill(0.0);
            for c in 0..hc_count {
                let off = c * hidden;
                for d in 0..hidden {
                    mixed_out[d] += up_all[off + d] * norm_all[off + d];
                }
            }
            for v in mixed_out.iter_mut() {
                *v *= inv_hc;
            }
        } else {
            for t in 0..batch {
                let m = &mut mixed_out[t * hidden..(t + 1) * hidden];
                m.fill(0.0);
                for c in 0..hc_count {
                    let off = t * hc_hidden + c * hidden;
                    let u_s = &up_all[off..off + hidden];
                    let x_s = &norm_all[off..off + hidden];
                    if c + 1 == hc_count {
                        crate::ops::sigmoid_mul_add_scale_f32(m, u_s, x_s, inv_hc);
                    } else {
                        crate::ops::sigmoid_mul_add_f32(m, u_s, x_s);
                    }
                }
            }
        }
        return;
    }

    let chunk_d = if up.is_w8_r16() {
        if batch == 1 && hidden >= 1024 && hidden.is_multiple_of(64) {
            64
        } else {
            32
        }
    } else if hidden >= 16 {
        (hidden.div_ceil(pool::num_threads() * 4).div_ceil(16) * 16)
            .clamp(16, 64)
            .min(hidden)
    } else {
        hidden
    };
    let n_chunks = hidden.div_ceil(chunk_d);

    #[cfg(target_arch = "x86_64")]
    let guard_opt: Option<ActScratchGuard> = if up.is_w8_r16() {
        let mut g = ActScratchGuard::take(0);
        if batch == 1 {
            g.act.quantize_seq(up_in, 1, cols);
        } else {
            g.panels.pack_f32_contiguous(up_in, batch, cols);
        }
        Some(g)
    } else {
        None
    };

    #[cfg(target_arch = "x86_64")]
    let act_ref = guard_opt.as_ref().map(|g| &g.act);
    #[cfg(target_arch = "x86_64")]
    let panels_ref = guard_opt.as_ref().map(|g| &g.panels);
    let need_tile = !up.is_w8_r16() && batch >= 2 && !(has_avx512f() && matches!(up, LinearWeight::W8G64 { .. }));
    let mixed_ptr = SendMutPtr(mixed_out.as_mut_ptr());

    let run_chunk = |ci: usize| {
        let d_start = ci * chunk_d;
        let n_d = (hidden - d_start).min(chunk_d);
        HC_UP_TLS.with(|cell| {
            let mut u_buf = cell.borrow_mut();
            let u_need = batch * n_d;
            if u_buf.len() < u_need {
                u_buf.resize(u_need, 0.0);
            }
            let u_slice = &mut u_buf[..u_need];
            let u_ptr = SendMutPtr(u_slice.as_mut_ptr());

            if batch == 1 {
                // SAFETY: Each `ci` owns strictly disjoint `[d_start..d_start + n_d)`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ mixed_ptr }.0.add(d_start), n_d)
                };
                dst.fill(0.0);
                for c in 0..hc_count {
                    let w_row_start = c * hidden + d_start;
                    let done = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if let LinearWeight::W8R16 { r16, .. } = up {
                                w8r16_1tok_row_range_avx512_out0(
                                    r16,
                                    0,
                                    cols,
                                    act_ref.unwrap(),
                                    0,
                                    w_row_start,
                                    n_d,
                                    u_ptr,
                                );
                                true
                            } else {
                                false
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            false
                        }
                    };
                    if !done {
                        up.matvec_row_range(up_in, w_row_start, u_slice);
                    }
                    crate::ops::sigmoid_slice_in_place(u_slice);
                    let x_s = &norm_all[w_row_start..w_row_start + n_d];
                    for d in 0..n_d {
                        dst[d] += u_slice[d] * x_s[d];
                    }
                }
                for v in dst.iter_mut() {
                    *v *= inv_hc;
                }
            } else {
                for t in 0..batch {
                    // SAFETY: Each `ci` owns disjoint `[t * hidden + d_start.. + n_d)` across all `t`.
                    let m_t = unsafe {
                        std::slice::from_raw_parts_mut({ mixed_ptr }.0.add(t * hidden + d_start), n_d)
                    };
                    m_t.fill(0.0);
                }
                for c in 0..hc_count {
                    let w_row_start = c * hidden + d_start;
                    let done = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if let LinearWeight::W8R16 { r16, .. } = up {
                                let p = panels_ref.unwrap();
                                w8r16_panels_row_range_avx512_out0(
                                    r16,
                                    0,
                                    n_d,
                                    &p.bytes,
                                    &p.descs,
                                    w_row_start,
                                    n_d,
                                    u_ptr,
                                );
                                true
                            } else {
                                false
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            false
                        }
                    };
                    if !done {
                        if need_tile {
                            W_TILE_TLS.with(|wt_cell| {
                                let mut w_tile = wt_cell.borrow_mut();
                                let need = 4 * cols;
                                if w_tile.len() < need {
                                    w_tile.resize(need, 0.0);
                                }
                                up.matmat_row_range_out0(
                                    up_in,
                                    batch,
                                    w_row_start,
                                    n_d,
                                    u_ptr,
                                    &mut w_tile[..need],
                                );
                            });
                        } else {
                            up.matmat_row_range_out0(up_in, batch, w_row_start, n_d, u_ptr, &mut []);
                        }
                    }
                    let is_last = c + 1 == hc_count;
                    for t in 0..batch {
                        let u_t = &u_slice[t * n_d..(t + 1) * n_d];
                        let x_t = &norm_all[t * hc_hidden + w_row_start..t * hc_hidden + w_row_start + n_d];
                        // SAFETY: Each `ci` owns disjoint `[t * hidden + d_start.. + n_d)`.
                        let m_t = unsafe {
                            std::slice::from_raw_parts_mut(
                                { mixed_ptr }.0.add(t * hidden + d_start),
                                n_d,
                            )
                        };
                        if is_last {
                            crate::ops::sigmoid_mul_add_scale_f32(m_t, u_t, x_t, inv_hc);
                        } else {
                            crate::ops::sigmoid_mul_add_f32(m_t, u_t, x_t);
                        }
                    }
                }
            }
        });
    };

    if n_chunks == 1 || hc_hidden * cols * batch < PAR_WORK_THRESHOLD {
        for ci in 0..n_chunks {
            run_chunk(ci);
        }
    } else {
        pool::parallel_for_dynamic(n_chunks, run_chunk);
    }
}

/// Execute multiple sibling linear `matvec` projections in a single dispatch.
pub fn matvec_fused_par(items: &mut [(&LinearWeight, &[f32], &mut [f32])]) {
    matvec_fused_par_inner(items, None);
}

/// Execute multiple sibling linear `matvec` projections, reusing `prequant` whenever an item's
/// input slice matches `prequant_x` (eliminating redundant quantization across MoE projections).
pub fn matvec_fused_par_prequant(
    items: &mut [(&LinearWeight, &[f32], &mut [f32])],
    prequant_x: &[f32],
    prequant: &QuantAct16,
) {
    matvec_fused_par_inner(items, Some((prequant_x.as_ptr() as usize, prequant_x.len(), prequant)));
}

fn matvec_fused_par_inner(
    items: &mut [(&LinearWeight, &[f32], &mut [f32])],
    prequant: Option<(usize, usize, &QuantAct16)>,
) {
    const STACK_MAX: usize = 8;
    let n_items = items.len();
    let total_work: usize = items.iter().map(|(w, _, _)| w.rows() * w.cols()).sum();
    let any_r16 = items
        .iter()
        .any(|(w, _, _)| matches!(w, LinearWeight::W8R16 { .. }));
    if any_r16 {
        let mut g0: Option<ActScratchGuard> = None;
        let mut g1: Option<ActScratchGuard> = None;
        let mut extra_guards: Vec<ActScratchGuard> = Vec::new();
        let mut guard_count = 0usize;
        // `Some(usize::MAX)` references `prequant`; `Some(0)` -> `g0`, `Some(1)` -> `g1`, `Some(gi >= 2)` -> `extra_guards[gi - 2]`.
        let mut item_act_stack = [None::<usize>; STACK_MAX];
        let mut item_act_heap: Vec<Option<usize>> = if n_items > STACK_MAX {
            vec![None; n_items]
        } else {
            Vec::new()
        };
        let item_act: &mut [Option<usize>] = if n_items <= STACK_MAX {
            &mut item_act_stack[..n_items]
        } else {
            &mut item_act_heap
        };
        let mut seen_stack = [(0usize, 0usize, 0usize); STACK_MAX];
        let mut seen_len = 0usize;
        let mut seen_heap: Vec<(usize, usize, usize)> = Vec::new();
        for (i, (w, x, _)) in items.iter().enumerate() {
            if matches!(w, LinearWeight::W8R16 { .. }) {
                let key = (x.as_ptr() as usize, x.len());
                if let Some((pp, pl, _)) = prequant
                    && (pp, pl) == key
                {
                    item_act[i] = Some(usize::MAX);
                } else if let Some(&(_, _, gi)) = if n_items <= STACK_MAX {
                    seen_stack[..seen_len].iter().find(|&&(p, l, _)| (p, l) == key)
                } else {
                    seen_heap.iter().find(|&&(p, l, _)| (p, l) == key)
                } {
                    item_act[i] = Some(gi);
                } else {
                    let gi = guard_count;
                    guard_count += 1;
                    match gi {
                        0 => {
                            let g = g0.insert(ActScratchGuard::take(0));
                            g.act.quantize_seq(x, 1, w.cols());
                        }
                        1 => {
                            let g = g1.insert(ActScratchGuard::take(1));
                            g.act.quantize_seq(x, 1, w.cols());
                        }
                        _ => {
                            let mut g = ActScratchGuard {
                                slot: 255,
                                act: QuantAct16::new(),
                                panels: QuantAct16Panels::new(),
                            };
                            g.act.quantize_seq(x, 1, w.cols());
                            extra_guards.push(g);
                        }
                    }
                    if n_items <= STACK_MAX {
                        seen_stack[seen_len] = (key.0, key.1, gi);
                        seen_len += 1;
                    } else {
                        seen_heap.push((key.0, key.1, gi));
                    }
                    item_act[i] = Some(gi);
                }
            }
        }
        let total_rows: usize = items.iter().map(|(w, _, _)| w.rows()).sum();
        let chunk_rows = par_chunk_rows_r16(total_rows, true);
        type FusedItem<'a> = (&'a LinearWeight, &'a [f32], SendMutPtr, usize, Option<usize>);
        let mut meta_stack: [Option<FusedItem<'_>>; STACK_MAX] = [None; STACK_MAX];
        let mut meta_heap: Vec<FusedItem<'_>> = if n_items > STACK_MAX {
            Vec::with_capacity(n_items)
        } else {
            Vec::new()
        };
        for (i, ((w, x, out), &gi)) in items.iter_mut().zip(item_act.iter()).enumerate() {
            let rows = w.rows();
            assert_eq!(out.len(), rows);
            let entry = (*w, *x, SendMutPtr(out.as_mut_ptr()), rows, gi);
            if n_items <= STACK_MAX {
                meta_stack[i] = Some(entry);
            } else {
                meta_heap.push(entry);
            }
        }
        let get_meta = |idx: usize| -> FusedItem<'_> {
            if n_items <= STACK_MAX {
                meta_stack[idx].unwrap()
            } else {
                meta_heap[idx]
            }
        };
        let prequant_act = prequant.map(|(_, _, a)| a);
        let get_act = |idx: usize| -> &QuantAct16 {
            if idx == usize::MAX {
                prequant_act.unwrap()
            } else if idx == 0 {
                &g0.as_ref().unwrap().act
            } else if idx == 1 {
                &g1.as_ref().unwrap().act
            } else {
                &extra_guards[idx - 2].act
            }
        };
        if total_work < PAR_WORK_THRESHOLD {
            for idx in 0..n_items {
                let (w, x, out_ptr, rows, gi) = get_meta(idx);
                #[cfg(target_arch = "x86_64")]
                if let LinearWeight::W8R16 { r16, cols, .. } = w {
                    let act = get_act(gi.unwrap());
                    w8r16_1tok_row_range_avx512(r16, 0, *cols, act, 0, 0, rows, out_ptr);
                    continue;
                }
                let _ = (gi, &get_act);
                // SAFETY: Single-threaded loop owns `out_ptr[0..rows]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.0, rows) };
                w.matvec_row_range(x, 0, dst);
            }
            return;
        }
        let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        // Schedule slower BF16/non-W8R16 projections first to prevent tail barrier stalls.
        let non_r16_chunk = 32usize;
        for idx in 0..n_items {
            let (_, _, _, rows, gi) = get_meta(idx);
            if gi.is_none() {
                let mut r = 0usize;
                while r < rows {
                    let n_r = (rows - r).min(non_r16_chunk);
                    tasks.push((idx, r, n_r));
                    r += n_r;
                }
            }
        }
        for idx in 0..n_items {
            let (_, _, _, rows, gi) = get_meta(idx);
            if gi.is_some() {
                let mut r = 0usize;
                while r < rows {
                    let n_r = (rows - r).min(chunk_rows);
                    tasks.push((idx, r, n_r));
                    r += n_r;
                }
            }
        }
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (idx, row_start, n_rows) = tasks_ref[ti];
            let (w, x, out_ptr, _rows, gi) = get_meta(idx);
            #[cfg(target_arch = "x86_64")]
            if let LinearWeight::W8R16 { r16, cols, .. } = w {
                let act = get_act(gi.unwrap());
                w8r16_1tok_row_range_avx512(r16, 0, *cols, act, 0, row_start, n_rows, out_ptr);
                return;
            }
            let _ = (gi, &get_act);
            // SAFETY: Each task owns disjoint `[row_start..row_start + n_rows)`.
            let dst = unsafe { std::slice::from_raw_parts_mut({ out_ptr }.0.add(row_start), n_rows) };
            w.matvec_row_range(x, row_start, dst);
        });
        FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    if total_work < PAR_WORK_THRESHOLD {
        for (w, x, out) in items.iter_mut() {
            w.matvec_row_range(x, 0, out);
        }
        return;
    }
    let total_rows: usize = items.iter().map(|(w, _, _)| w.rows()).sum();
    let chunk_rows = par_chunk_rows(total_rows);
    type PlainFusedItem<'a> = (&'a LinearWeight, &'a [f32], SendMutPtr, usize);
    let mut meta_stack: [Option<PlainFusedItem<'_>>; STACK_MAX] = [None; STACK_MAX];
    let mut meta_heap: Vec<PlainFusedItem<'_>> = if n_items > STACK_MAX {
        Vec::with_capacity(n_items)
    } else {
        Vec::new()
    };
    for (i, (w, x, out)) in items.iter_mut().enumerate() {
        let rows = w.rows();
        assert_eq!(out.len(), rows);
        let entry = (*w, *x, SendMutPtr(out.as_mut_ptr()), rows);
        if n_items <= STACK_MAX {
            meta_stack[i] = Some(entry);
        } else {
            meta_heap.push(entry);
        }
    }
    let get_meta = |idx: usize| -> PlainFusedItem<'_> {
        if n_items <= STACK_MAX {
            meta_stack[idx].unwrap()
        } else {
            meta_heap[idx]
        }
    };
    let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for idx in 0..n_items {
        let (_, _, _, rows) = get_meta(idx);
        let mut r = 0usize;
        while r < rows {
            let n_r = (rows - r).min(chunk_rows);
            tasks.push((idx, r, n_r));
            r += n_r;
        }
    }
    let tasks_ref = tasks.as_slice();
    pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
        let (idx, row_start, n_rows) = tasks_ref[ti];
        let (w, x, out_ptr, _) = get_meta(idx);
        // SAFETY: Each task owns disjoint `[row_start..row_start + n_rows)`.
        let dst = unsafe { std::slice::from_raw_parts_mut({ out_ptr }.0.add(row_start), n_rows) };
        w.matvec_row_range(x, row_start, dst);
    });
    FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Execute multiple sibling linear `matmat` projections in a single dispatch.
pub fn matmat_fused_par(items: &mut [(&LinearWeight, &[f32], &mut [f32])], batch: usize) {
    matmat_fused_par_inner(items, batch, None);
}

/// Execute multiple sibling linear `matmat` projections, reusing `prequant` whenever an item's
/// input slice matches `prequant_x` (eliminating redundant quantization across MoE projections).
pub fn matmat_fused_par_prequant(
    items: &mut [(&LinearWeight, &[f32], &mut [f32])],
    batch: usize,
    prequant_x: &[f32],
    prequant: &QuantAct16,
) {
    matmat_fused_par_inner(
        items,
        batch,
        Some((prequant_x.as_ptr() as usize, prequant_x.len(), prequant)),
    );
}

fn matmat_fused_par_inner(
    items: &mut [(&LinearWeight, &[f32], &mut [f32])],
    batch: usize,
    prequant: Option<(usize, usize, &QuantAct16)>,
) {
    if batch == 1 {
        matvec_fused_par_inner(items, prequant);
        return;
    }
    let total_work: usize = items
        .iter()
        .map(|(w, _, _)| w.rows() * w.cols() * batch)
        .sum();
    let any_r16 = items
        .iter()
        .any(|(w, _, _)| matches!(w, LinearWeight::W8R16 { .. }));
    let is_bf16_fast = |w: &LinearWeight| -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            matches!(w, LinearWeight::Bf16(t) if is_bf16_vdp_dense(t.shape[0], t.shape[1], batch))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = w;
            false
        }
    };
    let any_bf16_fast = items.iter().any(|(w, _, _)| is_bf16_fast(w));

    if any_r16 || any_bf16_fast {
        let mut guards: Vec<ActScratchGuard> = Vec::new();
        let mut item_r16: Vec<Option<usize>> = Vec::with_capacity(items.len());
        let mut seen_r16: Vec<(usize, usize, usize)> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        let mut bf16_guards: Vec<Bf16ActGuard> = Vec::new();
        let mut item_bf16: Vec<Option<usize>> = Vec::with_capacity(items.len());
        let mut seen_bf16: Vec<(usize, usize, usize)> = Vec::new();
        for (w, x, _) in items.iter() {
            if matches!(w, LinearWeight::W8R16 { .. }) {
                let key = (x.as_ptr() as usize, x.len());
                if let Some(&(_, _, gi)) = seen_r16.iter().find(|&&(p, l, _)| (p, l) == key) {
                    item_r16.push(Some(gi));
                } else {
                    let gi = guards.len();
                    let mut g = if gi < 2 {
                        ActScratchGuard::take(gi as u8)
                    } else {
                        ActScratchGuard {
                            slot: 255,
                            act: QuantAct16::new(),
                            panels: QuantAct16Panels::new(),
                        }
                    };
                    if let Some((pp, pl, act)) = prequant
                        && (pp, pl) == key
                    {
                        g.panels.pack_contiguous(act, 0, batch);
                    } else {
                        g.panels.pack_f32_contiguous(x, batch, w.cols());
                    }
                    guards.push(g);
                    seen_r16.push((key.0, key.1, gi));
                    item_r16.push(Some(gi));
                }
                item_bf16.push(None);
            } else if is_bf16_fast(w) {
                item_r16.push(None);
                #[cfg(target_arch = "x86_64")]
                {
                    let key = (x.as_ptr() as usize, x.len());
                    if let Some(&(_, _, bi)) = seen_bf16.iter().find(|&&(p, l, _)| (p, l) == key) {
                        item_bf16.push(Some(bi));
                    } else {
                        let bi = bf16_guards.len();
                        let mut g = if bi < 2 {
                            Bf16ActGuard::take(bi as u8)
                        } else {
                            Bf16ActGuard {
                                slot: 255,
                                buf: Bf16ActBuf::default(),
                            }
                        };
                        g.buf.pack(x, batch, w.cols());
                        bf16_guards.push(g);
                        seen_bf16.push((key.0, key.1, bi));
                        item_bf16.push(Some(bi));
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = &mut seen_bf16;
                    item_bf16.push(None);
                }
            } else {
                item_r16.push(None);
                item_bf16.push(None);
            }
        }
        let need_tile = items
            .iter()
            .any(|(w, _, _)| !matches!(w, LinearWeight::W8R16 { .. }) && !is_bf16_fast(w));
        let max_cols = if need_tile {
            items
                .iter()
                .filter(|(w, _, _)| !matches!(w, LinearWeight::W8R16 { .. }) && !is_bf16_fast(w))
                .map(|(w, _, _)| w.cols())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        type FusedItem<'a> = (
            &'a LinearWeight,
            &'a [f32],
            SendMutPtr,
            usize,
            Option<usize>,
            Option<usize>,
        );
        let meta: Vec<FusedItem<'_>> = items
            .iter_mut()
            .zip(item_r16.iter())
            .zip(item_bf16.iter())
            .map(|(((w, x, out), &gi), &bi)| {
                let rows = w.rows();
                assert_eq!(out.len(), batch * rows);
                (*w, *x, SendMutPtr(out.as_mut_ptr()), rows, gi, bi)
            })
            .collect();
        if total_work < PAR_WORK_THRESHOLD {
            let mut w_tile = if need_tile {
                vec![0.0_f32; 4 * max_cols]
            } else {
                Vec::new()
            };
            for (w, x, out_ptr, rows, gi, bi) in meta {
                #[cfg(target_arch = "x86_64")]
                if let LinearWeight::W8R16 { r16, .. } = w {
                    let panels = &guards[gi.unwrap()].panels;
                    w8r16_panels_row_range_avx512(
                        r16,
                        0,
                        rows,
                        &panels.bytes,
                        &panels.descs,
                        0,
                        rows,
                        out_ptr,
                    );
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if let (LinearWeight::Bf16(t), Some(bi)) = (w, bi) {
                    bf16_gemm_actbuf_row_range_avx512(
                        t.bytes(),
                        &bf16_guards[bi].buf,
                        0,
                        rows,
                        out_ptr,
                        rows,
                    );
                    continue;
                }
                let _ = (gi, bi);
                w.matmat_row_range(x, batch, 0, rows, out_ptr, rows, &mut w_tile);
            }
            return;
        }
        let total_rows: usize = meta.iter().map(|(_, _, _, rows, _, _)| *rows).sum();
        let chunk_rows = if any_r16 {
            par_chunk_rows_r16(total_rows, false)
        } else {
            par_chunk_rows_bf16(total_rows)
        };
        let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        // Schedule slower non-W8R16/non-vdpbf16 projections first (with finer chunks) so they never
        // create tail barrier stalls behind faster VNNI / vdpbf16ps tasks.
        let slow_chunk = 32usize;
        for (idx, (_, _, _, rows, gi, bi)) in meta.iter().enumerate() {
            if gi.is_none() && bi.is_none() {
                let mut r = 0usize;
                while r < *rows {
                    let n_r = (*rows - r).min(slow_chunk);
                    tasks.push((idx, r, n_r));
                    r += n_r;
                }
            }
        }
        for (idx, (_, _, _, rows, gi, bi)) in meta.iter().enumerate() {
            if gi.is_some() || bi.is_some() {
                let mut r = 0usize;
                while r < *rows {
                    let n_r = (*rows - r).min(chunk_rows);
                    tasks.push((idx, r, n_r));
                    r += n_r;
                }
            }
        }
        let guards_ref = &guards;
        #[cfg(target_arch = "x86_64")]
        let bf16_guards_ref = &bf16_guards;
        let tasks_ref = tasks.as_slice();
        if need_tile {
            pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
                W_TILE_TLS.with(|cell| {
                    let mut w_tile = cell.borrow_mut();
                    let need = 4 * max_cols;
                    if w_tile.len() < need {
                        w_tile.resize(need, 0.0);
                    }
                    let (idx, row_start, n_rows) = tasks_ref[ti];
                    let (w, x, out_ptr, rows, gi, bi) = meta[idx];
                    #[cfg(target_arch = "x86_64")]
                    if let LinearWeight::W8R16 { r16, .. } = w {
                        let panels = &guards_ref[gi.unwrap()].panels;
                        w8r16_panels_row_range_avx512(
                            r16,
                            0,
                            rows,
                            &panels.bytes,
                            &panels.descs,
                            row_start,
                            n_rows,
                            out_ptr,
                        );
                        return;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if let (LinearWeight::Bf16(t), Some(bi)) = (w, bi) {
                        bf16_gemm_actbuf_row_range_avx512(
                            t.bytes(),
                            &bf16_guards_ref[bi].buf,
                            row_start,
                            n_rows,
                            out_ptr,
                            rows,
                        );
                        return;
                    }
                    let _ = (gi, bi);
                    w.matmat_row_range(x, batch, row_start, n_rows, out_ptr, rows, &mut w_tile[..need]);
                });
            });
        } else {
            pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
                let (idx, row_start, n_rows) = tasks_ref[ti];
                let (w, _x, out_ptr, rows, gi, bi) = meta[idx];
                #[cfg(target_arch = "x86_64")]
                if let LinearWeight::W8R16 { r16, .. } = w {
                    let panels = &guards_ref[gi.unwrap()].panels;
                    w8r16_panels_row_range_avx512(
                        r16,
                        0,
                        rows,
                        &panels.bytes,
                        &panels.descs,
                        row_start,
                        n_rows,
                        out_ptr,
                    );
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                if let (LinearWeight::Bf16(t), Some(bi)) = (w, bi) {
                    bf16_gemm_actbuf_row_range_avx512(
                        t.bytes(),
                        &bf16_guards_ref[bi].buf,
                        row_start,
                        n_rows,
                        out_ptr,
                        rows,
                    );
                    return;
                }
                let _ = (gi, bi, out_ptr, rows, row_start, n_rows);
            });
        }
        FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let need_tile = !(has_avx512f() && items.iter().all(|(w, _, _)| matches!(w, LinearWeight::W8G64 { .. })));
    if total_work < PAR_WORK_THRESHOLD {
        let max_cols = if need_tile {
            items.iter().map(|(w, _, _)| w.cols()).max().unwrap_or(0)
        } else {
            0
        };
        let mut w_tile = if need_tile {
            vec![0.0_f32; 4 * max_cols]
        } else {
            Vec::new()
        };
        for (w, x, out) in items.iter_mut() {
            let rows = w.rows();
            let ptr = SendMutPtr(out.as_mut_ptr());
            w.matmat_row_range(x, batch, 0, rows, ptr, rows, &mut w_tile);
        }
        return;
    }
    let total_rows: usize = items.iter().map(|(w, _, _)| w.rows()).sum();
    let chunk_rows = par_chunk_rows(total_rows);
    let max_cols = if need_tile {
        items.iter().map(|(w, _, _)| w.cols()).max().unwrap_or(0)
    } else {
        0
    };
    let meta: Vec<(&LinearWeight, &[f32], SendMutPtr, usize)> = items
        .iter_mut()
        .map(|(w, x, out)| {
            let rows = w.rows();
            assert_eq!(out.len(), batch * rows);
            (*w, *x, SendMutPtr(out.as_mut_ptr()), rows)
        })
        .collect();
    let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for (idx, (_, _, _, rows)) in meta.iter().enumerate() {
        let mut r = 0usize;
        while r < *rows {
            let n_r = (*rows - r).min(chunk_rows);
            tasks.push((idx, r, n_r));
            r += n_r;
        }
    }
    let tasks_ref = tasks.as_slice();
    if need_tile {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            W_TILE_TLS.with(|cell| {
                let mut w_tile = cell.borrow_mut();
                let need = 4 * max_cols;
                if w_tile.len() < need {
                    w_tile.resize(need, 0.0);
                }
                let (idx, row_start, n_rows) = tasks_ref[ti];
                let (w, x, out_ptr, rows) = meta[idx];
                w.matmat_row_range(x, batch, row_start, n_rows, out_ptr, rows, &mut w_tile[..need]);
            });
        });
    } else {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (idx, row_start, n_rows) = tasks_ref[ti];
            let (w, x, out_ptr, rows) = meta[idx];
            w.matmat_row_range(x, batch, row_start, n_rows, out_ptr, rows, &mut []);
        });
    }
    FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Fused MoE expert projection weight stored as BF16, repacked `w8_r16`, unrotated `w8_g64`, or FWHT-rotated quantized bytes.
#[derive(Clone)]
pub enum ExpertWeight {
    Bf16(Bf16Tensor),
    W8R16 {
        r16: W8R16Buf,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    W8G64 {
        data: RawBytesTensor,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    FwhtW4G64 {
        data: RawBytesTensor,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    FwhtRegD4G32 {
        data: RawBytesTensor,
        num_experts: usize,
        rows: usize,
        cols: usize,
        codebook: Arc<FwhtRegD4Codebook>,
    },
}

impl ExpertWeight {
    /// Construct a `W8` expert weight tensor, repacking into `w8_r16` VNNI layout and dropping
    /// the source `RawBytesTensor` mapping when AVX-512 VNNI is available.
    pub fn from_w8_g64(
        data: RawBytesTensor,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        if has_avx512_vnni() {
            data.advise_sequential();
            data.advise_will_need();
            let r16 = W8R16Buf::from_w8_g64(data.bytes(), num_experts, rows, cols);
            data.advise_dont_need();
            drop(data);
            return Self::W8R16 {
                r16,
                num_experts,
                rows,
                cols,
            };
        }
        Self::W8G64 {
            data,
            num_experts,
            rows,
            cols,
        }
    }

    #[inline]
    pub fn is_w8_r16(&self) -> bool {
        matches!(self, Self::W8R16 { .. })
    }

    #[inline]
    pub fn is_fwht(&self) -> bool {
        matches!(self, Self::FwhtW4G64 { .. } | Self::FwhtRegD4G32 { .. })
    }

    #[inline]
    pub fn matvec_expert_seq(&self, expert: usize, x_or_x_rot: &[f32], out: &mut [f32]) {
        match self {
            Self::Bf16(t) => {
                let rows = t.shape[1];
                let cols = t.shape[2];
                let slice = t.slice_bytes(expert * rows * cols, rows * cols);
                matvec_bf16_slice_seq(slice, rows, cols, x_or_x_rot, out);
            }
            Self::W8R16 {
                r16,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                #[cfg(target_arch = "x86_64")]
                {
                    let mut guard = ActScratchGuard::take(0);
                    guard.act.quantize(x_or_x_rot, 1, *cols);
                    w8r16_1tok_row_range_avx512(
                        r16,
                        expert,
                        *cols,
                        &guard.act,
                        0,
                        0,
                        *rows,
                        SendMutPtr(out.as_mut_ptr()),
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (r16, rows, cols);
                    unreachable!("W8R16 requires x86_64 AVX-512 VNNI");
                }
            }
            Self::W8G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = w8_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matvec_w8_g64_seq(slice, *rows, *cols, x_or_x_rot, out);
            }
            Self::FwhtW4G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_w4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matvec_fwht_w4_g64_seq(slice, *rows, *cols, x_or_x_rot, out);
            }
            Self::FwhtRegD4G32 {
                data,
                num_experts,
                rows,
                cols,
                codebook,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_reg_d4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matvec_fwht_reg_d4_g32_seq(slice, *rows, *cols, codebook, x_or_x_rot, out);
            }
        }
    }

    /// Single-threaded batched projection `out_batch[t] = W[expert] @ x_batch[t]`.
    #[inline]
    pub fn matmat_expert_seq(
        &self,
        expert: usize,
        x_batch: &[f32],
        batch: usize,
        out_batch: &mut [f32],
    ) {
        if batch == 1 {
            self.matvec_expert_seq(expert, x_batch, out_batch);
            return;
        }
        match self {
            Self::Bf16(t) => {
                let rows = t.shape[1];
                let cols = t.shape[2];
                let slice = t.slice_bytes(expert * rows * cols, rows * cols);
                #[cfg(target_arch = "x86_64")]
                if rows >= BF16_VDP_MIN_ROWS
                    && cols >= 32
                    && batch >= BF16_VDP_MIN_BATCH
                    && has_avx512_bf16()
                {
                    matmat_bf16_bytes_seq_avx512(slice, rows, cols, x_batch, batch, out_batch);
                    return;
                }
                matmat_rows_seq(slice, rows, cols, cols * 2, x_batch, batch, out_batch, decode_row_bf16);
            }
            Self::W8R16 {
                r16,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                #[cfg(target_arch = "x86_64")]
                {
                    let mut guard = ActScratchGuard::take(0);
                    guard.panels.pack_f32_contiguous(x_batch, batch, *cols);
                    w8r16_panels_row_range_avx512(
                        r16,
                        expert,
                        *rows,
                        &guard.panels.bytes,
                        &guard.panels.descs,
                        0,
                        *rows,
                        SendMutPtr(out_batch.as_mut_ptr()),
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (r16, rows, cols);
                    unreachable!("W8R16 requires x86_64 AVX-512 VNNI");
                }
            }
            Self::W8G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = w8_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                #[cfg(target_arch = "x86_64")]
                if has_avx512f() {
                    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
                    matmat_w8_g64_row_range_avx512(
                        slice,
                        rb,
                        *cols,
                        x_batch,
                        batch,
                        0,
                        *rows,
                        out_ptr,
                        *rows,
                    );
                    return;
                }
                matmat_rows_seq(
                    slice,
                    *rows,
                    *cols,
                    rb,
                    x_batch,
                    batch,
                    out_batch,
                    decode_row_w8_g64,
                );
            }
            Self::FwhtW4G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_w4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matmat_rows_seq(
                    slice,
                    *rows,
                    *cols,
                    rb,
                    x_batch,
                    batch,
                    out_batch,
                    decode_row_fwht_w4_g64,
                );
            }
            Self::FwhtRegD4G32 {
                data,
                num_experts,
                rows,
                cols,
                codebook,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_reg_d4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                let cb = codebook.as_ref();
                matmat_rows_seq(
                    slice,
                    *rows,
                    *cols,
                    rb,
                    x_batch,
                    batch,
                    out_batch,
                    |row, c, dst| decode_row_fwht_reg_d4_g32(row, c, cb, dst),
                );
            }
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape[1],
            Self::W8R16 { rows, .. }
            | Self::W8G64 { rows, .. }
            | Self::FwhtW4G64 { rows, .. }
            | Self::FwhtRegD4G32 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16(t) => t.shape[2],
            Self::W8R16 { cols, .. }
            | Self::W8G64 { cols, .. }
            | Self::FwhtW4G64 { cols, .. }
            | Self::FwhtRegD4G32 { cols, .. } => *cols,
        }
    }

    fn matvec_expert_row_range(
        &self,
        expert: usize,
        x_or_x_rot: &[f32],
        row_start: usize,
        out_slice: &mut [f32],
    ) {
        match self {
            Self::Bf16(t) => {
                let rows = t.shape[1];
                let cols = t.shape[2];
                let slice = t.slice_bytes((expert * rows + row_start) * cols, out_slice.len() * cols);
                crate::ops::matvec_bf16_bytes_seq(slice, out_slice.len(), cols, x_or_x_rot, out_slice);
            }
            Self::W8R16 { .. } => {
                unreachable!("W8R16 handled directly in matvec_experts_par");
            }
            Self::W8G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = w8_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matvec_w8_g64_rows(select_w4_kernel(), slice, rb, row_start, x_or_x_rot, out_slice);
            }
            Self::FwhtW4G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_w4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                matvec_fwht_w4_g64_rows(
                    select_w4_kernel(),
                    slice,
                    rb,
                    row_start,
                    x_or_x_rot,
                    out_slice,
                );
            }
            Self::FwhtRegD4G32 {
                data,
                num_experts,
                rows,
                cols,
                codebook,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_reg_d4_row_bytes(*cols);
                let e_bytes = rows * rb;
                let slice = data.slice_bytes(expert * e_bytes, e_bytes);
                let kernel = select_reg_d4_kernel();
                for (i, o) in out_slice.iter_mut().enumerate() {
                    let r = row_start + i;
                    *o = dot_fwht_reg_d4_g32_row(kernel, &slice[r * rb..(r + 1) * rb], x_or_x_rot, codebook);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmat_expert_row_range(
        &self,
        expert: usize,
        x_batch: &[f32],
        batch: usize,
        row_start: usize,
        n_rows: usize,
        out_ptr: SendMutPtr,
        total_rows: usize,
        w_tile: &mut [f32],
    ) {
        self.matmat_expert_row_range_indexed(
            expert, x_batch, None, batch, row_start, n_rows, out_ptr, total_rows, w_tile,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn matmat_expert_row_range_indexed(
        &self,
        expert: usize,
        x_all: &[f32],
        tok_indices: Option<&[usize]>,
        batch: usize,
        row_start: usize,
        n_rows: usize,
        out_ptr: SendMutPtr,
        total_rows: usize,
        w_tile: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if let Self::W8G64 {
            data,
            num_experts,
            rows,
            cols,
        } = self
            && has_avx512f()
        {
            assert!(expert < *num_experts);
            let rb = w8_row_bytes(*cols);
            let e_bytes = rows * rb;
            let slice = data.slice_bytes(expert * e_bytes, e_bytes);
            matmat_w8_g64_row_range_avx512_inner(
                slice,
                rb,
                *cols,
                x_all,
                tok_indices,
                batch,
                row_start,
                n_rows,
                out_ptr,
                total_rows,
            );
            return;
        }
        let (slice, cols, rb, cb_opt) = match self {
            Self::Bf16(t) => {
                let rows = t.shape[1];
                let cols = t.shape[2];
                (t.slice_bytes(expert * rows * cols, rows * cols), cols, cols * 2, None)
            }
            Self::W8R16 { .. } => {
                unreachable!("W8R16 handled directly in matmat_experts_par");
            }
            Self::W8G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = w8_row_bytes(*cols);
                let e_bytes = rows * rb;
                (data.slice_bytes(expert * e_bytes, e_bytes), *cols, rb, None)
            }
            Self::FwhtW4G64 {
                data,
                num_experts,
                rows,
                cols,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_w4_row_bytes(*cols);
                let e_bytes = rows * rb;
                (data.slice_bytes(expert * e_bytes, e_bytes), *cols, rb, None)
            }
            Self::FwhtRegD4G32 {
                data,
                num_experts,
                rows,
                cols,
                codebook,
            } => {
                assert!(expert < *num_experts);
                let rb = fwht_reg_d4_row_bytes(*cols);
                let e_bytes = rows * rb;
                (
                    data.slice_bytes(expert * e_bytes, e_bytes),
                    *cols,
                    rb,
                    Some(codebook.as_ref()),
                )
            }
        };
        let r_end = row_start + n_rows;
        let mut r = row_start;
        while r < r_end {
            let n_r = (r_end - r).min(4);
            for ri in 0..n_r {
                let off = (r + ri) * rb;
                let row = &slice[off..off + rb];
                let dst = &mut w_tile[ri * cols..(ri + 1) * cols];
                match self {
                    Self::Bf16(_) => decode_row_bf16(row, cols, dst),
                    Self::W8R16 { .. } => unreachable!(),
                    Self::W8G64 { .. } => decode_row_w8_g64(row, cols, dst),
                    Self::FwhtW4G64 { .. } => decode_row_fwht_w4_g64(row, cols, dst),
                    Self::FwhtRegD4G32 { .. } => {
                        decode_row_fwht_reg_d4_g32(row, cols, cb_opt.unwrap(), dst)
                    }
                }
            }
            gemm_rows_f32_inner(
                &w_tile[..4 * cols],
                n_r,
                cols,
                x_all,
                tok_indices,
                batch,
                out_ptr,
                r,
                total_rows,
            );
            r += n_r;
        }
    }
}

/// Run single-token projections across `topk` MoE experts sharing one input vector `x`
/// (with zero per-call heap allocations), writing contiguous `[topk.len(), rows]` into `out_all`.
pub fn matvec_experts_topk_par(
    weight: &ExpertWeight,
    topk: &[(usize, f32)],
    x: &[f32],
    prequant: Option<&QuantAct16>,
    out_all: &mut [f32],
) {
    if topk.is_empty() {
        return;
    }
    let rows = weight.rows();
    assert_eq!(out_all.len(), topk.len() * rows);
    let out_ptr = SendMutPtr(out_all.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 {
        r16: r16_buf,
        num_experts,
        cols,
        ..
    } = weight
    {
        let mut guard_opt: Option<ActScratchGuard> = None;
        let act_ref: &QuantAct16 = if let Some(pq) = prequant {
            pq
        } else {
            let guard = guard_opt.insert(ActScratchGuard::take(0));
            guard.act.quantize_seq(x, 1, *cols);
            &guard.act
        };
        let target = pool::num_threads() * 8;
        let n_splits = target.div_ceil(topk.len()).max(1);
        let raw_chunk = rows.div_ceil(n_splits);
        let chunk_rows = if rows >= 64 && raw_chunk > 32 {
            (raw_chunk.div_ceil(64) * 64).clamp(64, 256)
        } else {
            (raw_chunk.div_ceil(32) * 32).clamp(32, 256)
        };
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        for (ji, &(exp_idx, _)) in topk.iter().enumerate() {
            assert!(exp_idx < *num_experts);
            let mut r = 0usize;
            while r < rows {
                let n_r = (rows - r).min(chunk_rows);
                tasks.push((ji, exp_idx, 0, r, n_r, 0));
                r += n_r;
            }
        }
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (ji, exp_idx, _, r, n_r, _) = tasks_ref[ti];
            let sub_out = SendMutPtr(unsafe { { out_ptr }.0.add(ji * rows) });
            w8r16_1tok_row_range_avx512(r16_buf, exp_idx, *cols, act_ref, 0, r, n_r, sub_out);
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let _ = prequant;
    let target = pool::num_threads() * 8;
    let n_splits = target.div_ceil(topk.len()).max(1);
    let chunk_rows = (rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256);
    let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for (ji, _) in topk.iter().enumerate() {
        let mut r = 0usize;
        while r < rows {
            let n_r = (rows - r).min(chunk_rows);
            tasks.push((ji, r, n_r));
            r += n_r;
        }
    }
    let tasks_ref = tasks.as_slice();
    pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
        let (ji, r, n_r) = tasks_ref[ti];
        let exp_idx = topk[ji].0;
        // SAFETY: Each task owns disjoint `[ji * rows + r .. ji * rows + r + n_r)`.
        let chunk = unsafe { std::slice::from_raw_parts_mut({ out_ptr }.0.add(ji * rows + r), n_r) };
        weight.matvec_expert_row_range(exp_idx, x, r, chunk);
    });
    FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Fuse single-token `shared_down` and `topk` routed `experts_down` projections into ONE
/// parallel dispatch with zero per-call heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn matvec_experts_down_with_shared_par(
    exp_down: &ExpertWeight,
    topk: &[(usize, f32)],
    exp_in_all: &[f32],
    exp_in_stride: usize,
    exp_out_all: &mut [f32],
    sh_down: &LinearWeight,
    sh_in: &[f32],
    sh_out: &mut [f32],
) {
    let exp_rows = exp_down.rows();
    let exp_cols = exp_down.cols();
    let sh_rows = sh_down.rows();
    let sh_cols = sh_down.cols();
    assert_eq!(exp_out_all.len(), topk.len() * exp_rows);
    assert!(exp_in_stride >= exp_cols);
    assert!(
        topk.is_empty() || (topk.len() - 1) * exp_in_stride + exp_cols <= exp_in_all.len(),
        "exp_in_all too small for topk"
    );
    assert_eq!(sh_in.len(), sh_cols);
    assert_eq!(sh_out.len(), sh_rows);

    let exp_out_ptr = SendMutPtr(exp_out_all.as_mut_ptr());
    let sh_out_ptr = SendMutPtr(sh_out.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    let mut guard_exp: Option<ActScratchGuard> = None;
    #[cfg(not(target_arch = "x86_64"))]
    let guard_exp: Option<ActScratchGuard> = None;
    #[cfg(target_arch = "x86_64")]
    let mut guard_sh: Option<ActScratchGuard> = None;
    #[cfg(not(target_arch = "x86_64"))]
    let guard_sh: Option<ActScratchGuard> = None;
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 { num_experts, cols, .. } = exp_down {
        for &(exp_idx, _) in topk {
            assert!(exp_idx < *num_experts);
        }
        let g = guard_exp.insert(ActScratchGuard::take(0));
        let n = topk.len();
        let n16 = *cols / 16;
        g.act.batch = n;
        g.act.cols = *cols;
        g.act.q.resize(n * *cols, 0);
        g.act.d.resize(n * n16, 0.0);
        g.act.sum128.resize(n * n16, 0);
        if n >= 2 && n * *cols >= 32_768 {
            let q_ptr = SendI8MutPtr(g.act.q.as_mut_ptr());
            let d_ptr = SendMutPtr(g.act.d.as_mut_ptr());
            let s_ptr = SendI32MutPtr(g.act.sum128.as_mut_ptr());
            pool::parallel_for_dynamic(n, |ji| {
                let x_row = &exp_in_all[ji * exp_in_stride..ji * exp_in_stride + *cols];
                // SAFETY: Each `ji` writes disjoint `[ji * cols..]` / `[ji * n16..]` slices.
                unsafe {
                    let qt = std::slice::from_raw_parts_mut({ q_ptr }.0.add(ji * *cols), *cols);
                    let dt = std::slice::from_raw_parts_mut({ d_ptr }.0.add(ji * n16), n16);
                    let st = std::slice::from_raw_parts_mut({ s_ptr }.0.add(ji * n16), n16);
                    quantize_act16_row(x_row, qt, dt, st);
                }
            });
        } else {
            for ji in 0..n {
                let x_row = &exp_in_all[ji * exp_in_stride..ji * exp_in_stride + *cols];
                quantize_act16_row(
                    x_row,
                    &mut g.act.q[ji * *cols..(ji + 1) * *cols],
                    &mut g.act.d[ji * n16..(ji + 1) * n16],
                    &mut g.act.sum128[ji * n16..(ji + 1) * n16],
                );
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let LinearWeight::W8R16 { cols, .. } = sh_down {
        let g = guard_sh.insert(ActScratchGuard::take(1));
        g.act.quantize_seq(sh_in, 1, *cols);
    }

    let n_jobs = topk.len() + 1;
    let target = pool::num_threads() * 8;
    let n_splits = target.div_ceil(n_jobs).max(1);
    let exp_chunk = if exp_down.is_w8_r16() {
        let raw = exp_rows.div_ceil(n_splits);
        if exp_rows >= 64 && raw > 32 {
            (raw.div_ceil(64) * 64).clamp(64, 256)
        } else {
            (raw.div_ceil(32) * 32).clamp(32, 256)
        }
    } else {
        (exp_rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256)
    };
    let sh_chunk = if sh_down.is_w8_r16() {
        let raw = sh_rows.div_ceil(n_splits);
        if sh_rows >= 64 && raw > 32 {
            (raw.div_ceil(64) * 64).clamp(64, 256)
        } else {
            (raw.div_ceil(32) * 32).clamp(32, 256)
        }
    } else {
        (sh_rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256)
    };

    // `(ji, exp_idx, r, n_r, _, _)` with `ji == usize::MAX` tagging `sh_down`.
    let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    let push_sh = |tasks: &mut Vec<ExpertTask>| {
        let mut r = 0usize;
        while r < sh_rows {
            let n_r = (sh_rows - r).min(sh_chunk);
            tasks.push((usize::MAX, 0, r, n_r, 0, 0));
            r += n_r;
        }
    };
    let push_exp = |tasks: &mut Vec<ExpertTask>| {
        for (ji, &(exp_idx, _)) in topk.iter().enumerate() {
            let mut r = 0usize;
            while r < exp_rows {
                let n_r = (exp_rows - r).min(exp_chunk);
                tasks.push((ji, exp_idx, r, n_r, 0, 0));
                r += n_r;
            }
        }
    };
    // Schedule non-W8R16 tasks first if mixed so slower formats never stall tail barrier.
    if !sh_down.is_w8_r16() && exp_down.is_w8_r16() {
        push_sh(&mut tasks);
        push_exp(&mut tasks);
    } else {
        push_exp(&mut tasks);
        push_sh(&mut tasks);
    }

    let exp_act = guard_exp.as_ref().map(|g| &g.act);
    let sh_act = guard_sh.as_ref().map(|g| &g.act);
    let tasks_ref = tasks.as_slice();
    pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
        let (ji, exp_idx, r, n_r, _, _) = tasks_ref[ti];
        if ji == usize::MAX {
            #[cfg(target_arch = "x86_64")]
            if let LinearWeight::W8R16 { r16, cols, .. } = sh_down {
                w8r16_1tok_row_range_avx512(
                    r16,
                    0,
                    *cols,
                    sh_act.unwrap(),
                    0,
                    r,
                    n_r,
                    sh_out_ptr,
                );
                return;
            }
            let _ = sh_act;
            // SAFETY: Each task owns disjoint `[r..r + n_r)` in `sh_out`.
            let dst = unsafe { std::slice::from_raw_parts_mut({ sh_out_ptr }.0.add(r), n_r) };
            sh_down.matvec_row_range(sh_in, r, dst);
        } else {
            let sub_out = SendMutPtr(unsafe { { exp_out_ptr }.0.add(ji * exp_rows) });
            #[cfg(target_arch = "x86_64")]
            if let ExpertWeight::W8R16 { r16, cols, .. } = exp_down {
                w8r16_1tok_row_range_avx512(
                    r16,
                    exp_idx,
                    *cols,
                    exp_act.unwrap(),
                    ji,
                    r,
                    n_r,
                    sub_out,
                );
                return;
            }
            let _ = exp_act;
            let x_row = &exp_in_all[ji * exp_in_stride..ji * exp_in_stride + exp_cols];
            // SAFETY: Each task owns disjoint `[ji * exp_rows + r .. + n_r)`.
            let dst = unsafe { std::slice::from_raw_parts_mut(sub_out.0.add(r), n_r) };
            exp_down.matvec_expert_row_range(exp_idx, x_row, r, dst);
        }
    });
    EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Run single-token projections across multiple MoE experts with row splitting in one dispatch.
pub fn matvec_experts_par(weight: &ExpertWeight, jobs: &mut [(usize, &[f32], &mut [f32])]) {
    matvec_experts_par_inner(weight, jobs, None);
}

/// Run single-token projections across multiple MoE experts sharing one pre-quantized input vector.
pub fn matvec_experts_prequant_par(
    weight: &ExpertWeight,
    jobs: &mut [(usize, &[f32], &mut [f32])],
    prequant: &QuantAct16,
) {
    matvec_experts_par_inner(weight, jobs, Some(prequant));
}

fn matvec_experts_par_inner(
    weight: &ExpertWeight,
    jobs: &mut [(usize, &[f32], &mut [f32])],
    prequant: Option<&QuantAct16>,
) {
    if jobs.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 {
        r16: r16_buf,
        num_experts,
        rows,
        cols,
    } = weight
    {
        let mut guard_opt: Option<ActScratchGuard> = None;
        let share_x = prequant.is_some() || jobs.windows(2).all(|w| w[0].1.as_ptr() == w[1].1.as_ptr());
        let act_ref: &QuantAct16 = if let Some(pq) = prequant {
            pq
        } else {
            let guard = guard_opt.insert(ActScratchGuard::take(0));
            if share_x {
                guard.act.quantize(jobs[0].1, 1, *cols);
            } else {
                let n = jobs.len();
                let n16 = cols / 16;
                guard.act.batch = n;
                guard.act.cols = *cols;
                guard.act.q.resize(n * cols, 0);
                guard.act.d.resize(n * n16, 0.0);
                guard.act.sum128.resize(n * n16, 0);
                if n >= 2 && n * *cols >= 4_096 {
                    let q_ptr = SendI8MutPtr(guard.act.q.as_mut_ptr());
                    let d_ptr = SendMutPtr(guard.act.d.as_mut_ptr());
                    let s_ptr = SendI32MutPtr(guard.act.sum128.as_mut_ptr());
                    let x_ptrs: Vec<usize> = jobs.iter().map(|&(_, x, _)| x.as_ptr() as usize).collect();
                    pool::parallel_for_dynamic(n, |ji| {
                        // SAFETY: Each `ji` reads its own input slice and writes disjoint `[ji * cols..]` / `[ji * n16..]`.
                        unsafe {
                            let x_row = std::slice::from_raw_parts(x_ptrs[ji] as *const f32, *cols);
                            let qt = std::slice::from_raw_parts_mut({ q_ptr }.0.add(ji * *cols), *cols);
                            let dt = std::slice::from_raw_parts_mut({ d_ptr }.0.add(ji * n16), n16);
                            let st = std::slice::from_raw_parts_mut({ s_ptr }.0.add(ji * n16), n16);
                            quantize_act16_row(x_row, qt, dt, st);
                        }
                    });
                } else {
                    for (ji, &(_, x, _)) in jobs.iter().enumerate() {
                        quantize_act16_row(
                            x,
                            &mut guard.act.q[ji * cols..(ji + 1) * cols],
                            &mut guard.act.d[ji * n16..(ji + 1) * n16],
                            &mut guard.act.sum128[ji * n16..(ji + 1) * n16],
                        );
                    }
                }
            }
            &guard.act
        };
        let target = pool::num_threads() * 8;
        let n_splits = target.div_ceil(jobs.len()).max(1);
        let raw_chunk = rows.div_ceil(n_splits);
        let chunk_rows = if *rows >= 64 && raw_chunk > 32 {
            (raw_chunk.div_ceil(64) * 64).clamp(64, 256)
        } else {
            (raw_chunk.div_ceil(32) * 32).clamp(32, 256)
        };
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        let job_ptrs: Vec<SendMutPtr> = jobs
            .iter_mut()
            .enumerate()
            .map(|(ji, (exp_idx, _, out))| {
                assert!(*exp_idx < *num_experts);
                assert_eq!(out.len(), *rows);
                let out_ptr = SendMutPtr(out.as_mut_ptr());
                let mut r = 0usize;
                while r < *rows {
                    let n_r = (*rows - r).min(chunk_rows);
                    tasks.push((ji, *exp_idx, if share_x { 0 } else { ji }, r, n_r, 0));
                    r += n_r;
                }
                out_ptr
            })
            .collect();
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (ji, exp_idx, tok_idx, r, n_r, _) = tasks_ref[ti];
            w8r16_1tok_row_range_avx512(
                r16_buf,
                exp_idx,
                *cols,
                act_ref,
                tok_idx,
                r,
                n_r,
                job_ptrs[ji],
            );
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let _ = prequant;
    let rows = weight.rows();
    let target = pool::num_threads() * 8;
    let n_splits = target.div_ceil(jobs.len()).max(1);
    let chunk_rows = (rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256);
    let meta: Vec<(usize, &[f32], SendMutPtr)> = jobs
        .iter_mut()
        .map(|(exp_idx, x, out)| {
            assert_eq!(out.len(), rows);
            (*exp_idx, *x, SendMutPtr(out.as_mut_ptr()))
        })
        .collect();
    let mut tasks = FUSED_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for (ji, _) in meta.iter().enumerate() {
        let mut r = 0usize;
        while r < rows {
            let n_r = (rows - r).min(chunk_rows);
            tasks.push((ji, r, n_r));
            r += n_r;
        }
    }
    let tasks_ref = tasks.as_slice();
    pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
        let (ji, r, n_r) = tasks_ref[ti];
        let (exp_idx, x, out_ptr) = meta[ji];
        // SAFETY: Each task owns disjoint `[r..r + n_r)`.
        let chunk = unsafe { std::slice::from_raw_parts_mut({ out_ptr }.0.add(r), n_r) };
        weight.matvec_expert_row_range(exp_idx, x, r, chunk);
    });
    FUSED_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Run batched projections across active MoE experts in one load-balanced dispatch,
/// quantizing `x_all` (`x_count` tokens) once and indexing directly via `tok_indices` (zero gather copy).
pub fn matmat_experts_indexed_par(
    weight: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    x_all: &[f32],
    x_count: usize,
    tok_indices: &[usize],
    out_all: &mut [f32],
) {
    matmat_experts_indexed_par_inner(weight, specs, Some((x_all, x_count)), None, tok_indices, out_all);
}

/// Run batched projections across active MoE experts reusing a pre-quantized [`QuantAct16`] buffer
/// (eliminating double quantization of `x_all` per MoE layer).
pub fn matmat_experts_indexed_prequant_par(
    weight: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    act: &QuantAct16,
    tok_indices: &[usize],
    out_all: &mut [f32],
) {
    matmat_experts_indexed_par_inner(weight, specs, None, Some(act), tok_indices, out_all);
}

fn matmat_experts_indexed_par_inner(
    weight: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    x_opt: Option<(&[f32], usize)>,
    prequant: Option<&QuantAct16>,
    tok_indices: &[usize],
    out_all: &mut [f32],
) {
    if specs.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 {
        r16: r16_buf,
        num_experts,
        rows,
        cols,
    } = weight
    {
        let mut guard = ActScratchGuard::take(0);
        let act_ref: &QuantAct16 = if let Some(pq) = prequant {
            pq
        } else {
            let (x_all, x_count) = x_opt.unwrap();
            guard.act.quantize(x_all, x_count, *cols);
            &guard.act
        };
        guard.panels.pack_specs_indexed(act_ref, specs, tok_indices);
        let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
        let target = pool::num_threads() * 8;
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        for (si, &(exp_idx, tok_off, n_tok)) in specs.iter().enumerate() {
            assert!(exp_idx < *num_experts);
            let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
            assert!(tok_end <= tok_indices.len());
            assert!(tok_end * *rows <= out_all.len());
            for &t in &tok_indices[tok_off..tok_end] {
                assert!(t < act_ref.batch);
            }
            let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
            let raw_chunk = rows.div_ceil(n_splits);
            let chunk_rows = (raw_chunk.div_ceil(32) * 32).clamp(32, 256);
            let mut r = 0usize;
            while r < *rows {
                let n_r = (*rows - r).min(chunk_rows);
                tasks.push((si, exp_idx, tok_off, n_tok, r, n_r));
                r += n_r;
            }
        }
        tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
        let panels_ref = &guard.panels;
        let out_ptr = SendMutPtr(out_all.as_mut_ptr());
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (si, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let sub_out_ptr = SendMutPtr(unsafe { { out_ptr }.0.add(tok_off * *rows) });
            if n_tok == 1 {
                w8r16_1tok_row_range_avx512(
                    r16_buf,
                    exp_idx,
                    *cols,
                    act_ref,
                    tok_indices[tok_off],
                    row_start,
                    n_rows,
                    sub_out_ptr,
                );
            } else {
                let (p_start, p_len) = panels_ref.spec_ranges[si];
                w8r16_panels_row_range_avx512(
                    r16_buf,
                    exp_idx,
                    *rows,
                    &panels_ref.bytes,
                    &panels_ref.descs[p_start..p_start + p_len],
                    row_start,
                    n_rows,
                    sub_out_ptr,
                );
            }
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let (x_all, x_count) = x_opt.expect("non-w8_r16 matmat_experts_indexed_par requires x_all");
    let _ = prequant;
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::Bf16(t) = weight
        && t.shape[1] >= BF16_VDP_MIN_ROWS
        && t.shape[2] >= 32
        && specs.iter().any(|&(_, _, n)| n >= BF16_VDP_MIN_BATCH)
        && has_avx512_bf16()
    {
        let num_experts = t.shape[0];
        let rows = t.shape[1];
        let cols = t.shape[2];
        assert_eq!(x_all.len(), x_count * cols);
        let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
        let target = pool::num_threads() * 8;
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        for (si, &(exp_idx, tok_off, n_tok)) in specs.iter().enumerate() {
            assert!(exp_idx < num_experts);
            let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
            assert!(tok_end <= tok_indices.len());
            assert!(tok_end * rows <= out_all.len());
            for &tk in &tok_indices[tok_off..tok_end] {
                assert!(tk < x_count);
            }
            let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
            let raw_chunk = rows.div_ceil(n_splits);
            let chunk_rows = if n_tok >= BF16_VDP_MIN_BATCH {
                (raw_chunk.div_ceil(32) * 32).clamp(32, 256)
            } else {
                (raw_chunk.div_ceil(4) * 4).clamp(4, 256)
            };
            let mut r = 0usize;
            while r < rows {
                let n_r = (rows - r).min(chunk_rows);
                tasks.push((si, exp_idx, tok_off, n_tok, r, n_r));
                r += n_r;
            }
        }
        let mut guard = Bf16ExpertsActGuard::take();
        guard.0.pack_specs(x_all, cols, specs, Some(tok_indices));
        tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
        let act_ref = &guard.0;
        let out_ptr = SendMutPtr(out_all.as_mut_ptr());
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (si, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let sub_out_ptr = SendMutPtr(unsafe { { out_ptr }.0.add(tok_off * rows) });
            if n_tok >= BF16_VDP_MIN_BATCH {
                let w_slice = t.slice_bytes(exp_idx * rows * cols, rows * cols);
                let off = act_ref.spec_offs[si];
                let p_len = bf16_panels_u32_len(n_tok, cols);
                // SAFETY: `has_avx512_bf16()` verified above; bounds asserted above; disjoint `(tok_off, row_start..+n_rows)`.
                unsafe {
                    bf16_gemm_panels_row_range_avx512(
                        w_slice,
                        cols,
                        &act_ref.panels[off..off + p_len],
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                    );
                }
            } else if n_tok == 1 {
                let t0 = tok_indices[tok_off];
                let w_slice = t.slice_bytes(exp_idx * rows * cols, rows * cols);
                let rb = cols * 2;
                let w_sub = &w_slice[row_start * rb..(row_start + n_rows) * rb];
                // SAFETY: Disjoint `[row_start..row_start + n_rows)` slice for `tok_off`.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(sub_out_ptr.0.add(row_start), n_rows) };
                crate::ops::matvec_bf16_bytes_seq(
                    w_sub,
                    n_rows,
                    cols,
                    &x_all[t0 * cols..(t0 + 1) * cols],
                    dst,
                );
            } else {
                W_TILE_TLS.with(|cell| {
                    let mut w_tile = cell.borrow_mut();
                    let need = 4 * cols;
                    if w_tile.len() < need {
                        w_tile.resize(need, 0.0);
                    }
                    weight.matmat_expert_row_range_indexed(
                        exp_idx,
                        x_all,
                        Some(&tok_indices[tok_off..tok_off + n_tok]),
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                        &mut w_tile[..need],
                    );
                });
            }
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let rows = weight.rows();
    let cols = weight.cols();
    assert_eq!(x_all.len(), x_count * cols);
    let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
    let target = pool::num_threads() * 8;
    let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for &(exp_idx, tok_off, n_tok) in specs {
        let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
        assert!(tok_end <= tok_indices.len());
        assert!(tok_end * rows <= out_all.len());
        for &t in &tok_indices[tok_off..tok_end] {
            assert!(t < x_count);
        }
        let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
        let chunk_rows = (rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256);
        let mut r = 0usize;
        while r < rows {
            let n_r = (rows - r).min(chunk_rows);
            tasks.push((0, exp_idx, tok_off, n_tok, r, n_r));
            r += n_r;
        }
    }
    tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
    let out_ptr = SendMutPtr(out_all.as_mut_ptr());
    let need_tile = !(has_avx512f() && matches!(weight, ExpertWeight::W8G64 { .. }));
    let tasks_ref = tasks.as_slice();
    if need_tile {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            W_TILE_TLS.with(|cell| {
                let mut w_tile = cell.borrow_mut();
                let need = 4 * cols;
                if w_tile.len() < need {
                    w_tile.resize(need, 0.0);
                }
                let (_, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
                let p = out_ptr;
                if n_tok == 1 {
                    let t0 = tok_indices[tok_off];
                    let x_slice = &x_all[t0 * cols..(t0 + 1) * cols];
                    // SAFETY: Each task owns a strictly disjoint `[row_start..row_start + n_rows)` slice for this `tok_off`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut({ p }.0.add(tok_off * rows + row_start), n_rows)
                    };
                    weight.matvec_expert_row_range(exp_idx, x_slice, row_start, dst);
                } else {
                    let sub_out_ptr = SendMutPtr(unsafe { { p }.0.add(tok_off * rows) });
                    weight.matmat_expert_row_range_indexed(
                        exp_idx,
                        x_all,
                        Some(&tok_indices[tok_off..tok_off + n_tok]),
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                        &mut w_tile[..need],
                    );
                }
            });
        });
    } else {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (_, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let p = out_ptr;
            if n_tok == 1 {
                let t0 = tok_indices[tok_off];
                let x_slice = &x_all[t0 * cols..(t0 + 1) * cols];
                // SAFETY: Each task owns a strictly disjoint `[row_start..row_start + n_rows)` slice for this `tok_off`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ p }.0.add(tok_off * rows + row_start), n_rows)
                };
                weight.matvec_expert_row_range(exp_idx, x_slice, row_start, dst);
            } else {
                let sub_out_ptr = SendMutPtr(unsafe { { p }.0.add(tok_off * rows) });
                weight.matmat_expert_row_range_indexed(
                    exp_idx,
                    x_all,
                    Some(&tok_indices[tok_off..tok_off + n_tok]),
                    n_tok,
                    row_start,
                    n_rows,
                    sub_out_ptr,
                    rows,
                    &mut [],
                );
            }
        });
    }
    EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Fuse non-W8R16 router `gate.matmat(x_all, batch, router_out)` with `x_act.quantize(x_all, batch, cols)`
/// into a single parallel dispatch (saving one thread-pool barrier per MoE layer on W8 checkpoints).
pub fn matmat_router_and_quantize_x_par(
    gate: &LinearWeight,
    x_all: &[f32],
    batch: usize,
    router_out: &mut [f32],
    x_act: &mut QuantAct16,
) {
    let rows = gate.rows();
    let cols = gate.cols();
    assert_eq!(x_all.len(), batch * cols);
    assert_eq!(router_out.len(), batch * rows);
    if batch == 1 || gate.is_w8_r16() {
        x_act.quantize(x_all, batch, cols);
        if gate.is_w8_r16() {
            matmat_fused_par_prequant(&mut [(gate, x_all, router_out)], batch, x_all, x_act);
        } else {
            gate.matmat(x_all, batch, router_out);
        }
        return;
    }

    assert!(cols.is_multiple_of(W8_GROUP) && cols > 0);
    let n16 = cols / 16;
    x_act.batch = batch;
    x_act.cols = cols;
    x_act.q.resize(batch * cols, 0);
    x_act.d.resize(batch * n16, 0.0);
    x_act.sum128.resize(batch * n16, 0);

    let chunk_rows = par_chunk_rows(rows);
    let n_gate_tasks = rows.div_ceil(chunk_rows);
    let q_chunk = batch.div_ceil(pool::num_threads() * 2).clamp(1, 16);
    let n_q_tasks = batch.div_ceil(q_chunk);
    let total_tasks = n_gate_tasks + n_q_tasks;

    let out_ptr = SendMutPtr(router_out.as_mut_ptr());
    let q_ptr = SendI8MutPtr(x_act.q.as_mut_ptr());
    let d_ptr = SendMutPtr(x_act.d.as_mut_ptr());
    let s_ptr = SendI32MutPtr(x_act.sum128.as_mut_ptr());
    let need_tile = !(has_avx512f() && matches!(gate, LinearWeight::W8G64 { .. }));

    pool::parallel_for_dynamic(total_tasks, |ti| {
        if ti < n_gate_tasks {
            let r_start = ti * chunk_rows;
            let n_r = (rows - r_start).min(chunk_rows);
            if need_tile {
                W_TILE_TLS.with(|cell| {
                    let mut w_tile = cell.borrow_mut();
                    let need = 4 * cols;
                    if w_tile.len() < need {
                        w_tile.resize(need, 0.0);
                    }
                    gate.matmat_row_range(
                        x_all,
                        batch,
                        r_start,
                        n_r,
                        out_ptr,
                        rows,
                        &mut w_tile[..need],
                    );
                });
            } else {
                gate.matmat_row_range(x_all, batch, r_start, n_r, out_ptr, rows, &mut []);
            }
        } else {
            let qi = ti - n_gate_tasks;
            let t0 = qi * q_chunk;
            let t1 = (t0 + q_chunk).min(batch);
            for t in t0..t1 {
                let x_row = &x_all[t * cols..(t + 1) * cols];
                // SAFETY: Each `t` writes disjoint `[t * cols..]` / `[t * n16..]` slices.
                let (qt, dt, st) = unsafe {
                    (
                        std::slice::from_raw_parts_mut({ q_ptr }.0.add(t * cols), cols),
                        std::slice::from_raw_parts_mut({ d_ptr }.0.add(t * n16), n16),
                        std::slice::from_raw_parts_mut({ s_ptr }.0.add(t * n16), n16),
                    )
                };
                quantize_act16_row(x_row, qt, dt, st);
            }
        }
    });
}

/// Fuse batched `experts_down` and `shared_down` projections with fine-grained row splitting
/// into ONE parallel dispatch (used for low `E_active < 48` batches where all 16 cores stay saturated).
#[allow(clippy::too_many_arguments)]
pub fn matmat_experts_down_with_shared_par(
    exp_down: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    exp_in_all: &[f32],
    exp_out_all: &mut [f32],
    sh_down: &LinearWeight,
    sh_in_all: &[f32],
    t_len: usize,
    sh_out_all: &mut [f32],
) {
    let exp_rows = exp_down.rows();
    let exp_cols = exp_down.cols();
    let sh_rows = sh_down.rows();
    let sh_cols = sh_down.cols();
    assert_eq!(sh_in_all.len(), t_len * sh_cols);
    assert_eq!(sh_out_all.len(), t_len * sh_rows);
    if t_len == 0 && specs.is_empty() {
        return;
    }
    for &(exp_idx, tok_off, n_tok) in specs {
        let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
        assert!(tok_end * exp_cols <= exp_in_all.len());
        assert!(tok_end * exp_rows <= exp_out_all.len());
        if let ExpertWeight::W8R16 { num_experts, .. } = exp_down {
            assert!(exp_idx < *num_experts);
        } else if let ExpertWeight::Bf16(t) = exp_down {
            assert!(exp_idx < t.shape[0]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    let mut guard_exp: Option<ActScratchGuard> = None;
    #[cfg(not(target_arch = "x86_64"))]
    let guard_exp: Option<ActScratchGuard> = None;
    #[cfg(target_arch = "x86_64")]
    let mut guard_bf16_exp: Option<Bf16ExpertsActGuard> = None;
    #[cfg(target_arch = "x86_64")]
    let mut guard_sh: Option<ActScratchGuard> = None;
    #[cfg(not(target_arch = "x86_64"))]
    let guard_sh: Option<ActScratchGuard> = None;

    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 { cols, .. } = exp_down
        && !specs.is_empty()
    {
        let total_pairs = exp_in_all.len() / *cols;
        let g = guard_exp.insert(ActScratchGuard::take(0));
        g.act.quantize_inner(exp_in_all, total_pairs, *cols, total_pairs * *cols >= 32_768);
        g.panels.pack_specs_contiguous(&g.act, specs);
    } else if let ExpertWeight::Bf16(t) = exp_down
        && t.shape[1] >= BF16_VDP_MIN_ROWS
        && t.shape[2] >= 32
        && specs.iter().any(|&(_, _, n)| n >= BF16_VDP_MIN_BATCH)
        && has_avx512_bf16()
    {
        let g = guard_bf16_exp.insert(Bf16ExpertsActGuard::take());
        g.0.pack_specs(exp_in_all, exp_cols, specs, None);
    }
    #[cfg(target_arch = "x86_64")]
    if let LinearWeight::W8R16 { cols, .. } = sh_down
        && t_len > 0
    {
        let g = guard_sh.insert(ActScratchGuard::take(1));
        if t_len == 1 {
            g.act.quantize_seq(sh_in_all, 1, *cols);
        } else {
            g.panels.pack_f32_inner(sh_in_all, t_len, *cols, None, t_len * *cols >= 16_384);
        }
    }

    let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum::<usize>() + t_len;
    let target = pool::num_threads() * 8;
    // `(si, exp_idx, tok_off, n_tok, r, n_r)` with `si == usize::MAX` tagging `sh_down`.
    let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    #[cfg(target_arch = "x86_64")]
    let exp_bf16_vdp = guard_bf16_exp.is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let exp_bf16_vdp = false;
    for (si, &(exp_idx, tok_off, n_tok)) in specs.iter().enumerate() {
        let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
        let chunk_rows = if exp_down.is_w8_r16() || (exp_bf16_vdp && n_tok >= BF16_VDP_MIN_BATCH) {
            let raw = exp_rows.div_ceil(n_splits);
            (raw.div_ceil(32) * 32).clamp(32, 256)
        } else {
            (exp_rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256)
        };
        let mut r = 0usize;
        while r < exp_rows {
            let n_r = (exp_rows - r).min(chunk_rows);
            tasks.push((si, exp_idx, tok_off, n_tok, r, n_r));
            r += n_r;
        }
    }
    if t_len > 0 {
        let n_splits = (target * t_len).div_ceil(total_toks.max(1)).max(1);
        let chunk_rows = if sh_down.is_w8_r16() {
            let raw = sh_rows.div_ceil(n_splits);
            (raw.div_ceil(32) * 32).clamp(32, 256)
        } else {
            (sh_rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256)
        };
        let mut r = 0usize;
        while r < sh_rows {
            let n_r = (sh_rows - r).min(chunk_rows);
            tasks.push((usize::MAX, 0, 0, t_len, r, n_r));
            r += n_r;
        }
    }
    tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));

    let exp_out_ptr = SendMutPtr(exp_out_all.as_mut_ptr());
    let sh_out_ptr = SendMutPtr(sh_out_all.as_mut_ptr());
    let exp_need_tile =
        !exp_down.is_w8_r16() && !(has_avx512f() && matches!(exp_down, ExpertWeight::W8G64 { .. }));
    let sh_need_tile =
        !sh_down.is_w8_r16() && !(has_avx512f() && matches!(sh_down, LinearWeight::W8G64 { .. }));
    let need_tile = exp_need_tile || sh_need_tile;
    let max_cols = exp_cols.max(sh_cols);

    let exp_act = guard_exp.as_ref().map(|g| &g.act);
    let exp_panels = guard_exp.as_ref().map(|g| &g.panels);
    #[cfg(target_arch = "x86_64")]
    let exp_bf16_act = guard_bf16_exp.as_ref().map(|g| &g.0);
    let sh_act = guard_sh.as_ref().map(|g| &g.act);
    let sh_panels = guard_sh.as_ref().map(|g| &g.panels);
    let tasks_ref = tasks.as_slice();

    let run_task = |ti: usize, w_tile: &mut [f32]| {
        let (si, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
        if si == usize::MAX {
            #[cfg(target_arch = "x86_64")]
            if let LinearWeight::W8R16 { r16, cols, .. } = sh_down {
                if t_len == 1 {
                    w8r16_1tok_row_range_avx512(
                        r16,
                        0,
                        *cols,
                        sh_act.unwrap(),
                        0,
                        row_start,
                        n_rows,
                        sh_out_ptr,
                    );
                } else {
                    let p = sh_panels.unwrap();
                    w8r16_panels_row_range_avx512(
                        r16,
                        0,
                        sh_rows,
                        &p.bytes,
                        &p.descs,
                        row_start,
                        n_rows,
                        sh_out_ptr,
                    );
                }
                return;
            }
            let _ = (sh_act, sh_panels);
            if t_len == 1 {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ sh_out_ptr }.0.add(row_start), n_rows)
                };
                sh_down.matvec_row_range(sh_in_all, row_start, dst);
            } else {
                sh_down.matmat_row_range(
                    sh_in_all,
                    t_len,
                    row_start,
                    n_rows,
                    sh_out_ptr,
                    sh_rows,
                    if sh_need_tile {
                        &mut w_tile[..4 * sh_cols]
                    } else {
                        &mut []
                    },
                );
            }
        } else {
            let sub_out_ptr = SendMutPtr(unsafe { { exp_out_ptr }.0.add(tok_off * exp_rows) });
            #[cfg(target_arch = "x86_64")]
            if let ExpertWeight::W8R16 { r16, cols, .. } = exp_down {
                if n_tok == 1 {
                    w8r16_1tok_row_range_avx512(
                        r16,
                        exp_idx,
                        *cols,
                        exp_act.unwrap(),
                        tok_off,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                    );
                } else {
                    let p = exp_panels.unwrap();
                    let (p_start, p_len) = p.spec_ranges[si];
                    w8r16_panels_row_range_avx512(
                        r16,
                        exp_idx,
                        exp_rows,
                        &p.bytes,
                        &p.descs[p_start..p_start + p_len],
                        row_start,
                        n_rows,
                        sub_out_ptr,
                    );
                }
                return;
            } else if let (ExpertWeight::Bf16(t), Some(act_ref)) = (exp_down, exp_bf16_act)
                && n_tok >= BF16_VDP_MIN_BATCH
            {
                let w_slice = t.slice_bytes(exp_idx * exp_rows * exp_cols, exp_rows * exp_cols);
                let off = act_ref.spec_offs[si];
                let p_len = bf16_panels_u32_len(n_tok, exp_cols);
                // SAFETY: `has_avx512_bf16()` verified above; bounds asserted above; disjoint `(tok_off, row_start..+n_rows)`.
                unsafe {
                    bf16_gemm_panels_row_range_avx512(
                        w_slice,
                        exp_cols,
                        &act_ref.panels[off..off + p_len],
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        exp_rows,
                    );
                }
                return;
            }
            let _ = (exp_act, exp_panels);
            let x_slice = &exp_in_all[tok_off * exp_cols..(tok_off + n_tok) * exp_cols];
            if n_tok == 1 {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(sub_out_ptr.0.add(row_start), n_rows)
                };
                exp_down.matvec_expert_row_range(exp_idx, x_slice, row_start, dst);
            } else {
                exp_down.matmat_expert_row_range(
                    exp_idx,
                    x_slice,
                    n_tok,
                    row_start,
                    n_rows,
                    sub_out_ptr,
                    exp_rows,
                    if exp_need_tile {
                        &mut w_tile[..4 * exp_cols]
                    } else {
                        &mut []
                    },
                );
            }
        }
    };

    if need_tile {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            W_TILE_TLS.with(|cell| {
                let mut w_tile = cell.borrow_mut();
                let need = 4 * max_cols;
                if w_tile.len() < need {
                    w_tile.resize(need, 0.0);
                }
                run_task(ti, &mut w_tile[..need]);
            });
        });
    } else {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| run_task(ti, &mut []));
    }
    EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Expert-fused + shared-expert-fused MoE dispatch (`E_active >= 48`):
/// runs `shared_gate + shared_up + swiglu + shared_down + sh_scale` AND every active expert's
/// `gate_up + swiglu + down` inside ONE parallel dispatch using L1/L2-resident thread-local
/// intermediates (splitting outlier experts and shared chunks with `n_tok > 16` into balanced
/// tasks so all cores stay load-balanced with zero intermediate DRAM thrash).
#[allow(clippy::too_many_arguments)]
pub fn step_moe_fused_experts_and_shared_par(
    experts_gate_up: &ExpertWeight,
    experts_down: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    tok_indices: &[usize],
    x_all: &[f32],
    x_rot: Option<&[f32]>,
    x_act: Option<&QuantAct16>,
    t_len: usize,
    exp_out_all: &mut [f32],
    shared_gate: &LinearWeight,
    shared_up: &LinearWeight,
    shared_down: &LinearWeight,
    shared_expert_gate: &Bf16Tensor,
    sub_out_all: &mut [f32],
) {
    const MAX_FUSED_TOK: usize = 16;

    let h = experts_gate_up.cols();
    let i_moe = experts_down.cols();
    let i_sh = shared_down.cols();
    assert_eq!(experts_gate_up.rows(), 2 * i_moe);
    assert_eq!(experts_down.rows(), h);
    assert_eq!(shared_gate.rows(), i_sh);
    assert_eq!(shared_gate.cols(), h);
    assert_eq!(shared_up.rows(), i_sh);
    assert_eq!(shared_up.cols(), h);
    assert_eq!(shared_down.rows(), h);
    assert_eq!(x_all.len(), t_len * h);
    assert_eq!(sub_out_all.len(), t_len * h);
    assert_eq!(shared_expert_gate.bytes().len(), h * 2);
    if let Some(rot) = x_rot {
        assert_eq!(rot.len(), t_len * h);
    }
    if let Some(act) = x_act {
        assert!(act.batch >= t_len && act.cols == h);
    }
    if t_len == 0 {
        return;
    }
    for &(exp_idx, tok_off, n_tok) in specs {
        let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
        assert!(tok_end <= tok_indices.len());
        assert!(tok_end * h <= exp_out_all.len());
        for &t in &tok_indices[tok_off..tok_end] {
            assert!(t < t_len);
        }
        if let ExpertWeight::W8R16 { num_experts, .. } = experts_gate_up {
            assert!(exp_idx < *num_experts);
        }
        if let ExpertWeight::W8R16 { num_experts, .. } = experts_down {
            assert!(exp_idx < *num_experts);
        }
    }
    let _ = x_act;

    let dn_fwht = experts_down.is_fwht();
    let sh_dn_fwht = shared_down.is_fwht();
    let x_exp_gu = if experts_gate_up.is_fwht() {
        x_rot.expect("FWHT experts_gate_up requires x_rot")
    } else {
        x_all
    };
    let x_sh_gate = if shared_gate.is_fwht() {
        x_rot.expect("FWHT shared_gate requires x_rot")
    } else {
        x_all
    };
    let x_sh_up = if shared_up.is_fwht() {
        x_rot.expect("FWHT shared_up requires x_rot")
    } else {
        x_all
    };

    let mut tasks = FUSED_MOE_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();

    // Place shared-expert chunks first so all worker cores share the 3-6 MiB shared weights in L3.
    let n_sh_chunks = t_len.div_ceil(MAX_FUSED_TOK);
    let sh_base = t_len / n_sh_chunks;
    let sh_rem = t_len % n_sh_chunks;
    let mut sh_off = 0usize;
    for ci in 0..n_sh_chunks {
        let chunk_n = sh_base + usize::from(ci < sh_rem);
        tasks.push(FusedMoeTask::Shared {
            tok_start: sh_off,
            n_tok: chunk_n,
        });
        sh_off += chunk_n;
    }

    let expert_start = tasks.len();
    for &(exp_idx, tok_off, n_tok) in specs {
        if n_tok <= MAX_FUSED_TOK {
            tasks.push(FusedMoeTask::Expert {
                exp_idx,
                tok_off,
                n_tok,
            });
        } else {
            let n_chunks = n_tok.div_ceil(MAX_FUSED_TOK);
            let base = n_tok / n_chunks;
            let rem = n_tok % n_chunks;
            let mut off = 0usize;
            for ci in 0..n_chunks {
                let chunk_n = base + usize::from(ci < rem);
                tasks.push(FusedMoeTask::Expert {
                    exp_idx,
                    tok_off: tok_off + off,
                    n_tok: chunk_n,
                });
                off += chunk_n;
            }
        }
    }
    tasks[expert_start..].sort_unstable_by_key(|task| match *task {
        FusedMoeTask::Expert { exp_idx, n_tok, .. } => (std::cmp::Reverse(n_tok), exp_idx),
        FusedMoeTask::Shared { .. } => unreachable!(),
    });

    let exp_out_ptr = SendMutPtr(exp_out_all.as_mut_ptr());
    let sub_out_ptr = SendMutPtr(sub_out_all.as_mut_ptr());
    let sh_gate_bytes = shared_expert_gate.bytes();
    let tasks_ref = tasks.as_slice();

    pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
        FUSED_MOE_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            match tasks_ref[ti] {
                FusedMoeTask::Shared { tok_start, n_tok } => {
                    let sh_elems = n_tok * i_sh;
                    let out_elems = n_tok * h;
                    if tls.gu_buf.len() < sh_elems {
                        tls.gu_buf.resize(sh_elems, 0.0);
                    }
                    if tls.sh_up_buf.len() < sh_elems {
                        tls.sh_up_buf.resize(sh_elems, 0.0);
                    }
                    if tls.dn_in_buf.len() < sh_elems {
                        tls.dn_in_buf.resize(sh_elems, 0.0);
                    }
                    if tls.sh_out_buf.len() < out_elems {
                        tls.sh_out_buf.resize(out_elems, 0.0);
                    }
                    let tile_need = 4 * h.max(i_sh);
                    if tls.w_tile.len() < tile_need {
                        tls.w_tile.resize(tile_need, 0.0);
                    }
                    let tls = &mut *tls;

                    let gate_ptr = SendMutPtr(tls.gu_buf.as_mut_ptr());
                    let up_ptr = SendMutPtr(tls.sh_up_buf.as_mut_ptr());
                    let sh_out_tls_ptr = SendMutPtr(tls.sh_out_buf.as_mut_ptr());

                    // 1. shared_gate
                    let (gate_done, packed_gu_shared) = {
                        #[cfg(target_arch = "x86_64")]
                        if let LinearWeight::W8R16 { r16, cols, .. } = shared_gate {
                            let packed = if n_tok == 1 {
                                if let Some(act) = x_act {
                                    w8r16_1tok_row_range_avx512(
                                        r16, 0, *cols, act, tok_start, 0, i_sh, gate_ptr,
                                    );
                                } else {
                                    tls.dn_act.quantize_seq(
                                        &x_sh_gate[tok_start * h..(tok_start + 1) * h],
                                        1,
                                        *cols,
                                    );
                                    w8r16_1tok_row_range_avx512(
                                        r16, 0, *cols, &tls.dn_act, 0, 0, i_sh, gate_ptr,
                                    );
                                }
                                false
                            } else {
                                if let Some(act) = x_act {
                                    tls.gu_panels.pack_contiguous_seq(act, tok_start, n_tok);
                                } else {
                                    tls.gu_panels.pack_f32_contiguous_seq(
                                        &x_sh_gate[tok_start * h..(tok_start + n_tok) * h],
                                        n_tok,
                                        *cols,
                                    );
                                }
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    0,
                                    i_sh,
                                    &tls.gu_panels.bytes,
                                    &tls.gu_panels.descs,
                                    0,
                                    i_sh,
                                    gate_ptr,
                                );
                                true
                            };
                            (true, packed)
                        } else {
                            (false, false)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            (false, false)
                        }
                    };
                    if !gate_done {
                        let x_slice = &x_sh_gate[tok_start * h..(tok_start + n_tok) * h];
                        if n_tok == 1 {
                            shared_gate.matvec_row_range(x_slice, 0, &mut tls.gu_buf[..i_sh]);
                        } else {
                            shared_gate.matmat_row_range(
                                x_slice,
                                n_tok,
                                0,
                                i_sh,
                                gate_ptr,
                                i_sh,
                                &mut tls.w_tile[..4 * h],
                            );
                        }
                    }

                    // 2. shared_up (reuses `tls.gu_panels` directly when both gate & up are W8R16)
                    let up_done = {
                        #[cfg(target_arch = "x86_64")]
                        if let LinearWeight::W8R16 { r16, cols, .. } = shared_up {
                            if n_tok == 1 {
                                if let Some(act) = x_act {
                                    w8r16_1tok_row_range_avx512(
                                        r16, 0, *cols, act, tok_start, 0, i_sh, up_ptr,
                                    );
                                } else {
                                    tls.dn_act.quantize_seq(
                                        &x_sh_up[tok_start * h..(tok_start + 1) * h],
                                        1,
                                        *cols,
                                    );
                                    w8r16_1tok_row_range_avx512(
                                        r16, 0, *cols, &tls.dn_act, 0, 0, i_sh, up_ptr,
                                    );
                                }
                            } else {
                                if !packed_gu_shared {
                                    if let Some(act) = x_act {
                                        tls.gu_panels.pack_contiguous_seq(act, tok_start, n_tok);
                                    } else {
                                        tls.gu_panels.pack_f32_contiguous_seq(
                                            &x_sh_up[tok_start * h..(tok_start + n_tok) * h],
                                            n_tok,
                                            *cols,
                                        );
                                    }
                                }
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    0,
                                    i_sh,
                                    &tls.gu_panels.bytes,
                                    &tls.gu_panels.descs,
                                    0,
                                    i_sh,
                                    up_ptr,
                                );
                            }
                            true
                        } else {
                            false
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = packed_gu_shared;
                            false
                        }
                    };
                    if !up_done {
                        let x_slice = &x_sh_up[tok_start * h..(tok_start + n_tok) * h];
                        if n_tok == 1 {
                            shared_up.matvec_row_range(x_slice, 0, &mut tls.sh_up_buf[..i_sh]);
                        } else {
                            shared_up.matmat_row_range(
                                x_slice,
                                n_tok,
                                0,
                                i_sh,
                                up_ptr,
                                i_sh,
                                &mut tls.w_tile[..4 * h],
                            );
                        }
                    }

                    // 3. SwiGLU (+ optional FWHT)
                    crate::ops::swiglu_slice(
                        &tls.gu_buf[..sh_elems],
                        &tls.sh_up_buf[..sh_elems],
                        &mut tls.dn_in_buf[..sh_elems],
                    );
                    if sh_dn_fwht {
                        for k in 0..n_tok {
                            fwht_f32_in_place(&mut tls.dn_in_buf[k * i_sh..(k + 1) * i_sh]);
                        }
                    }

                    // 4. shared_down
                    let dn_done = {
                        #[cfg(target_arch = "x86_64")]
                        if let LinearWeight::W8R16 { r16, cols, .. } = shared_down {
                            if n_tok == 1 {
                                tls.dn_act.quantize_seq(&tls.dn_in_buf[..i_sh], 1, *cols);
                                w8r16_1tok_row_range_avx512(
                                    r16, 0, *cols, &tls.dn_act, 0, 0, h, sh_out_tls_ptr,
                                );
                            } else {
                                tls.dn_panels.pack_f32_contiguous_seq(
                                    &tls.dn_in_buf[..sh_elems],
                                    n_tok,
                                    *cols,
                                );
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    0,
                                    h,
                                    &tls.dn_panels.bytes,
                                    &tls.dn_panels.descs,
                                    0,
                                    h,
                                    sh_out_tls_ptr,
                                );
                            }
                            true
                        } else {
                            false
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            false
                        }
                    };
                    if !dn_done {
                        if n_tok == 1 {
                            shared_down.matvec_row_range(
                                &tls.dn_in_buf[..i_sh],
                                0,
                                &mut tls.sh_out_buf[..h],
                            );
                        } else {
                            shared_down.matmat_row_range(
                                &tls.dn_in_buf[..sh_elems],
                                n_tok,
                                0,
                                h,
                                sh_out_tls_ptr,
                                h,
                                &mut tls.w_tile[..4 * i_sh],
                            );
                        }
                    }

                    // 5. sh_scale + direct write to disjoint `sub_out_all[tok_start..tok_start+n_tok]`
                    for k in 0..n_tok {
                        let t = tok_start + k;
                        let sh_scale = crate::ops::sigmoid(crate::ops::dot_bf16_f32(
                            sh_gate_bytes,
                            &x_all[t * h..(t + 1) * h],
                        ));
                        let src = &tls.sh_out_buf[k * h..(k + 1) * h];
                        // SAFETY: Each `Shared` task owns strictly disjoint `[tok_start..tok_start + n_tok)`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut({ sub_out_ptr }.0.add(t * h), h)
                        };
                        for d in 0..h {
                            dst[d] = src[d] * sh_scale;
                        }
                    }
                }
                FusedMoeTask::Expert {
                    exp_idx,
                    tok_off,
                    n_tok,
                } => {
                    let gu_elems = n_tok * 2 * i_moe;
                    let dn_elems = n_tok * i_moe;
                    if tls.gu_buf.len() < gu_elems {
                        tls.gu_buf.resize(gu_elems, 0.0);
                    }
                    if tls.dn_in_buf.len() < dn_elems {
                        tls.dn_in_buf.resize(dn_elems, 0.0);
                    }
                    let tile_need = 4 * h.max(i_moe);
                    if tls.w_tile.len() < tile_need {
                        tls.w_tile.resize(tile_need, 0.0);
                    }
                    let tls = &mut *tls;
                    let tok_slice = &tok_indices[tok_off..tok_off + n_tok];
                    let gu_ptr = SendMutPtr(tls.gu_buf.as_mut_ptr());

                    // 1. experts_gate_up (indexed zero-copy gather -> TLS L1/L2 buffer)
                    let gu_done = {
                        #[cfg(target_arch = "x86_64")]
                        if let ExpertWeight::W8R16 {
                            r16,
                            num_experts,
                            rows,
                            cols,
                        } = experts_gate_up
                        {
                            assert!(exp_idx < *num_experts);
                            if n_tok == 1 {
                                if let Some(act) = x_act {
                                    w8r16_1tok_row_range_avx512(
                                        r16,
                                        exp_idx,
                                        *cols,
                                        act,
                                        tok_slice[0],
                                        0,
                                        *rows,
                                        gu_ptr,
                                    );
                                } else {
                                    let t0 = tok_slice[0];
                                    tls.dn_act.quantize_seq(
                                        &x_exp_gu[t0 * h..(t0 + 1) * h],
                                        1,
                                        *cols,
                                    );
                                    w8r16_1tok_row_range_avx512(
                                        r16,
                                        exp_idx,
                                        *cols,
                                        &tls.dn_act,
                                        0,
                                        0,
                                        *rows,
                                        gu_ptr,
                                    );
                                }
                            } else {
                                if let Some(act) = x_act {
                                    tls.gu_panels.pack_indexed_seq(act, tok_slice);
                                } else {
                                    tls.gu_panels.pack_f32_indexed_seq(x_exp_gu, *cols, tok_slice);
                                }
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    exp_idx,
                                    *rows,
                                    &tls.gu_panels.bytes,
                                    &tls.gu_panels.descs,
                                    0,
                                    *rows,
                                    gu_ptr,
                                );
                            }
                            true
                        } else {
                            false
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            false
                        }
                    };
                    if !gu_done {
                        if n_tok == 1 {
                            let t0 = tok_slice[0];
                            experts_gate_up.matvec_expert_row_range(
                                exp_idx,
                                &x_exp_gu[t0 * h..(t0 + 1) * h],
                                0,
                                &mut tls.gu_buf[..2 * i_moe],
                            );
                        } else {
                            experts_gate_up.matmat_expert_row_range_indexed(
                                exp_idx,
                                x_exp_gu,
                                Some(tok_slice),
                                n_tok,
                                0,
                                2 * i_moe,
                                gu_ptr,
                                2 * i_moe,
                                &mut tls.w_tile[..4 * h],
                            );
                        }
                    }

                    // 2. SwiGLU (+ optional FWHT) in L1/L2 TLS buffer
                    for k in 0..n_tok {
                        let gu_k = &tls.gu_buf[k * 2 * i_moe..(k + 1) * 2 * i_moe];
                        let dn_k = &mut tls.dn_in_buf[k * i_moe..(k + 1) * i_moe];
                        crate::ops::swiglu_slice(&gu_k[..i_moe], &gu_k[i_moe..], dn_k);
                        if dn_fwht {
                            fwht_f32_in_place(dn_k);
                        }
                    }

                    // 3. experts_down -> write directly to disjoint `exp_out_all[tok_off..tok_off+n_tok]`
                    let sub_exp_out_ptr = SendMutPtr(unsafe { { exp_out_ptr }.0.add(tok_off * h) });
                    let dn_done = {
                        #[cfg(target_arch = "x86_64")]
                        if let ExpertWeight::W8R16 {
                            r16,
                            num_experts,
                            rows,
                            cols,
                        } = experts_down
                        {
                            assert!(exp_idx < *num_experts);
                            if n_tok == 1 {
                                tls.dn_act.quantize_seq(&tls.dn_in_buf[..i_moe], 1, *cols);
                                w8r16_1tok_row_range_avx512(
                                    r16,
                                    exp_idx,
                                    *cols,
                                    &tls.dn_act,
                                    0,
                                    0,
                                    *rows,
                                    sub_exp_out_ptr,
                                );
                            } else {
                                tls.dn_panels.pack_f32_contiguous_seq(
                                    &tls.dn_in_buf[..dn_elems],
                                    n_tok,
                                    *cols,
                                );
                                w8r16_panels_row_range_avx512(
                                    r16,
                                    exp_idx,
                                    *rows,
                                    &tls.dn_panels.bytes,
                                    &tls.dn_panels.descs,
                                    0,
                                    *rows,
                                    sub_exp_out_ptr,
                                );
                            }
                            true
                        } else {
                            false
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            false
                        }
                    };
                    if !dn_done {
                        if n_tok == 1 {
                            // SAFETY: Each `Expert` task owns strictly disjoint `[tok_off * h..(tok_off + n_tok) * h)`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(sub_exp_out_ptr.0, h)
                            };
                            experts_down.matvec_expert_row_range(
                                exp_idx,
                                &tls.dn_in_buf[..i_moe],
                                0,
                                dst,
                            );
                        } else {
                            experts_down.matmat_expert_row_range(
                                exp_idx,
                                &tls.dn_in_buf[..dn_elems],
                                n_tok,
                                0,
                                h,
                                sub_exp_out_ptr,
                                h,
                                &mut tls.w_tile[..4 * i_moe],
                            );
                        }
                    }
                }
            }
        });
    });

    FUSED_MOE_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

/// Run batched projections across active MoE experts in one load-balanced Rayon dispatch.
/// Each entry in `specs` is `(exp_idx, tok_offset, n_tok)` referencing packed rows in `x_all`/`out_all`.
pub fn matmat_experts_par(
    weight: &ExpertWeight,
    specs: &[(usize, usize, usize)],
    x_all: &[f32],
    out_all: &mut [f32],
) {
    if specs.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::W8R16 {
        r16: r16_buf,
        num_experts,
        rows,
        cols,
    } = weight
    {
        let total_pairs = x_all.len() / *cols;
        let mut guard = ActScratchGuard::take(0);
        guard.act.quantize(x_all, total_pairs, *cols);
        guard.panels.pack_specs_contiguous(&guard.act, specs);
        let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
        let target = pool::num_threads() * 8;
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        for (si, &(exp_idx, tok_off, n_tok)) in specs.iter().enumerate() {
            assert!(exp_idx < *num_experts);
            let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
            assert!(tok_end <= total_pairs);
            assert!(tok_end * *rows <= out_all.len());
            let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
            let raw_chunk = rows.div_ceil(n_splits);
            let chunk_rows = (raw_chunk.div_ceil(32) * 32).clamp(32, 256);
            let mut r = 0usize;
            while r < *rows {
                let n_r = (*rows - r).min(chunk_rows);
                tasks.push((si, exp_idx, tok_off, n_tok, r, n_r));
                r += n_r;
            }
        }
        tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
        let act_ref = &guard.act;
        let panels_ref = &guard.panels;
        let out_ptr = SendMutPtr(out_all.as_mut_ptr());
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (si, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let sub_out_ptr = SendMutPtr(unsafe { { out_ptr }.0.add(tok_off * *rows) });
            if n_tok == 1 {
                w8r16_1tok_row_range_avx512(
                    r16_buf,
                    exp_idx,
                    *cols,
                    act_ref,
                    tok_off,
                    row_start,
                    n_rows,
                    sub_out_ptr,
                );
            } else {
                let (p_start, p_len) = panels_ref.spec_ranges[si];
                w8r16_panels_row_range_avx512(
                    r16_buf,
                    exp_idx,
                    *rows,
                    &panels_ref.bytes,
                    &panels_ref.descs[p_start..p_start + p_len],
                    row_start,
                    n_rows,
                    sub_out_ptr,
                );
            }
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let ExpertWeight::Bf16(t) = weight
        && t.shape[1] >= BF16_VDP_MIN_ROWS
        && t.shape[2] >= 32
        && specs.iter().any(|&(_, _, n)| n >= BF16_VDP_MIN_BATCH)
        && has_avx512_bf16()
    {
        let num_experts = t.shape[0];
        let rows = t.shape[1];
        let cols = t.shape[2];
        let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
        let target = pool::num_threads() * 8;
        let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        tasks.clear();
        for (si, &(exp_idx, tok_off, n_tok)) in specs.iter().enumerate() {
            assert!(exp_idx < num_experts);
            let tok_end = tok_off.checked_add(n_tok).expect("tok_off + n_tok overflow");
            assert!(tok_end * cols <= x_all.len());
            assert!(tok_end * rows <= out_all.len());
            let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
            let raw_chunk = rows.div_ceil(n_splits);
            let chunk_rows = if n_tok >= BF16_VDP_MIN_BATCH {
                (raw_chunk.div_ceil(32) * 32).clamp(32, 256)
            } else {
                (raw_chunk.div_ceil(4) * 4).clamp(4, 256)
            };
            let mut r = 0usize;
            while r < rows {
                let n_r = (rows - r).min(chunk_rows);
                tasks.push((si, exp_idx, tok_off, n_tok, r, n_r));
                r += n_r;
            }
        }
        let mut guard = Bf16ExpertsActGuard::take();
        guard.0.pack_specs(x_all, cols, specs, None);
        tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
        let act_ref = &guard.0;
        let out_ptr = SendMutPtr(out_all.as_mut_ptr());
        let tasks_ref = tasks.as_slice();
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (si, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let sub_out_ptr = SendMutPtr(unsafe { { out_ptr }.0.add(tok_off * rows) });
            if n_tok >= BF16_VDP_MIN_BATCH {
                let w_slice = t.slice_bytes(exp_idx * rows * cols, rows * cols);
                let off = act_ref.spec_offs[si];
                let p_len = bf16_panels_u32_len(n_tok, cols);
                // SAFETY: `has_avx512_bf16()` verified above; disjoint `(tok_off, row_start..+n_rows)`.
                unsafe {
                    bf16_gemm_panels_row_range_avx512(
                        w_slice,
                        cols,
                        &act_ref.panels[off..off + p_len],
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                    );
                }
            } else if n_tok == 1 {
                let w_slice = t.slice_bytes(exp_idx * rows * cols, rows * cols);
                let rb = cols * 2;
                let w_sub = &w_slice[row_start * rb..(row_start + n_rows) * rb];
                // SAFETY: Disjoint `[row_start..row_start + n_rows)` slice for `tok_off`.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(sub_out_ptr.0.add(row_start), n_rows) };
                crate::ops::matvec_bf16_bytes_seq(
                    w_sub,
                    n_rows,
                    cols,
                    &x_all[tok_off * cols..(tok_off + 1) * cols],
                    dst,
                );
            } else {
                W_TILE_TLS.with(|cell| {
                    let mut w_tile = cell.borrow_mut();
                    let need = 4 * cols;
                    if w_tile.len() < need {
                        w_tile.resize(need, 0.0);
                    }
                    weight.matmat_expert_row_range(
                        exp_idx,
                        &x_all[tok_off * cols..(tok_off + n_tok) * cols],
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                        &mut w_tile[..need],
                    );
                });
            }
        });
        EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
        return;
    }
    let rows = weight.rows();
    let cols = weight.cols();
    let total_toks: usize = specs.iter().map(|&(_, _, n)| n).sum();
    let target = pool::num_threads() * 8;
    let mut tasks = EXPERT_TASKS_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    tasks.clear();
    for &(exp_idx, tok_off, n_tok) in specs {
        let n_splits = (target * n_tok).div_ceil(total_toks.max(1)).max(1);
        let chunk_rows = (rows.div_ceil(n_splits).div_ceil(4) * 4).clamp(4, 256);
        let mut r = 0usize;
        while r < rows {
            let n_r = (rows - r).min(chunk_rows);
            tasks.push((0, exp_idx, tok_off, n_tok, r, n_r));
            r += n_r;
        }
    }
    tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.3 * t.5));
    let out_ptr = SendMutPtr(out_all.as_mut_ptr());
    let need_tile = !(has_avx512f() && matches!(weight, ExpertWeight::W8G64 { .. }));
    let tasks_ref = tasks.as_slice();
    if need_tile {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            W_TILE_TLS.with(|cell| {
                let mut w_tile = cell.borrow_mut();
                let need = 4 * cols;
                if w_tile.len() < need {
                    w_tile.resize(need, 0.0);
                }
                let (_, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
                let x_slice = &x_all[tok_off * cols..(tok_off + n_tok) * cols];
                let p = out_ptr;
                if n_tok == 1 {
                    // SAFETY: Each task owns a strictly disjoint `[row_start..row_start + n_rows)` slice for this `tok_off`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut({ p }.0.add(tok_off * rows + row_start), n_rows)
                    };
                    weight.matvec_expert_row_range(exp_idx, x_slice, row_start, dst);
                } else {
                    let sub_out_ptr = SendMutPtr(unsafe { { p }.0.add(tok_off * rows) });
                    weight.matmat_expert_row_range(
                        exp_idx,
                        x_slice,
                        n_tok,
                        row_start,
                        n_rows,
                        sub_out_ptr,
                        rows,
                        &mut w_tile[..need],
                    );
                }
            });
        });
    } else {
        pool::parallel_for_dynamic(tasks_ref.len(), |ti| {
            let (_, exp_idx, tok_off, n_tok, row_start, n_rows) = tasks_ref[ti];
            let x_slice = &x_all[tok_off * cols..(tok_off + n_tok) * cols];
            let p = out_ptr;
            if n_tok == 1 {
                // SAFETY: Each task owns a strictly disjoint `[row_start..row_start + n_rows)` slice for this `tok_off`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut({ p }.0.add(tok_off * rows + row_start), n_rows)
                };
                weight.matvec_expert_row_range(exp_idx, x_slice, row_start, dst);
            } else {
                let sub_out_ptr = SendMutPtr(unsafe { { p }.0.add(tok_off * rows) });
                weight.matmat_expert_row_range(
                    exp_idx,
                    x_slice,
                    n_tok,
                    row_start,
                    n_rows,
                    sub_out_ptr,
                    rows,
                    &mut [],
                );
            }
        });
    }
    EXPERT_TASKS_TLS.with(|c| *c.borrow_mut() = tasks);
}

#[inline]
fn matvec_bf16_slice_seq(w_bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    crate::ops::matvec_bf16_bytes_seq(w_bytes, rows, cols, x, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::f32_to_bf16;

    fn lcg_next(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as i32) - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn fwht_is_orthonormal_and_matches_scalar_vs_simd() {
        let mut seed = 0x1234_5678_9abc_def0_u64;
        for &n in &[16usize, 64, 256, 512, 2048] {
            let x: Vec<f32> = (0..n).map(|_| lcg_next(&mut seed)).collect();
            let mut scalar = x.clone();
            fwht_f32_in_place_scalar(&mut scalar);
            let mut fast = x.clone();
            fwht_f32_in_place(&mut fast);
            assert!(
                max_abs_diff(&scalar, &fast) < 1e-6,
                "n={n} scalar vs simd diff={}",
                max_abs_diff(&scalar, &fast)
            );
            let mut roundtrip = fast.clone();
            fwht_f32_in_place(&mut roundtrip);
            assert!(
                max_abs_diff(&x, &roundtrip) < 1e-5,
                "n={n} involution diff={}",
                max_abs_diff(&x, &roundtrip)
            );
            let norm_x: f32 = x.iter().map(|v| v * v).sum();
            let norm_y: f32 = fast.iter().map(|v| v * v).sum();
            assert!((norm_x - norm_y).abs() < 1e-3, "n={n} norm {norm_x} vs {norm_y}");
        }
    }

    #[test]
    fn fwht_reg_d4_g32_kernel_parity_and_simd_match() {
        let mut seed = 0xdead_beef_cafe_babe_u64;
        let rows = 80usize;
        let cols = 512usize;
        let rb = fwht_reg_d4_row_bytes(cols);
        let c_i8: Vec<i8> = (0..128 * 4)
            .map(|_| (lcg_next(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let cb_scale = 0.0193_f32;
        let cb = FwhtRegD4Codebook::from_i8(&c_i8, cb_scale).unwrap();

        let mut packed = vec![0u8; rows * rb];
        let mut w_rot_deq = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for sb in 0..(cols / FWHT_REG_D4_SUPER_BLOCK) {
                let off = r * rb + sb * FWHT_REG_D4_BLOCK_BYTES;
                let s_super_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.5 + 0.05).max(1e-4));
                let s_super = bf16_to_f32(s_super_bits);
                packed[off..off + 2].copy_from_slice(&s_super_bits.to_le_bytes());

                let mut sub_bits = 0u64;
                for sg in 0..8 {
                    let q_sub = ((lcg_next(&mut seed).abs() * 64.0) as u64).min(63);
                    sub_bits |= q_sub << (sg * 6);
                    let sc_eff = s_super * (q_sub as f32) * cb.scale_over_63;
                    for v in 0..8 {
                        let code = (lcg_next(&mut seed).abs() * 256.0) as u8;
                        packed[off + 8 + sg * 8 + v] = code;
                        let dst = r * cols + sb * 256 + sg * 32 + v * 4;
                        for j in 0..4 {
                            w_rot_deq[dst + j] = cb.lut[(code as usize) * 4 + j] * sc_eff;
                        }
                    }
                }
                packed[off + 2..off + 8].copy_from_slice(&sub_bits.to_le_bytes()[..6]);
            }
        }

        let x: Vec<f32> = (0..cols).map(|_| lcg_next(&mut seed)).collect();
        let mut x_rot = vec![0.0_f32; cols];
        fwht_f32(&x, &mut x_rot);

        let mut ref_out = vec![0.0_f32; rows];
        let mut w_row = vec![0.0_f32; cols];
        for r in 0..rows {
            fwht_f32(&w_rot_deq[r * cols..(r + 1) * cols], &mut w_row);
            ref_out[r] = w_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }

        let scalar_out: Vec<f32> = (0..rows)
            .map(|r| dot_fwht_reg_d4_g32_row_scalar(&packed[r * rb..(r + 1) * rb], &x_rot, &cb))
            .collect();
        let mut par_out = vec![0.0_f32; rows];
        matvec_fwht_reg_d4_g32(&packed, rows, cols, &cb, &x_rot, &mut par_out);

        assert!(max_abs_diff(&ref_out, &scalar_out) < 1e-4);
        assert!(max_abs_diff(&scalar_out, &par_out) < 1e-5);
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let avx2_out: Vec<f32> = (0..rows)
                    .map(|r| unsafe {
                        dot_fwht_reg_d4_g32_row_avx2(&packed[r * rb..(r + 1) * rb], &x_rot, &cb)
                    })
                    .collect();
                assert!(max_abs_diff(&scalar_out, &avx2_out) < 1e-5);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let avx512_out: Vec<f32> = (0..rows)
                    .map(|r| unsafe {
                        dot_fwht_reg_d4_g32_row_avx512(&packed[r * rb..(r + 1) * rb], &x_rot, &cb)
                    })
                    .collect();
                assert!(max_abs_diff(&scalar_out, &avx512_out) < 1e-5);
            }
        }
    }

    #[test]
    fn fwht_w4_g64_kernel_parity_and_simd_match() {
        let mut seed = 0xfeed_face_0123_4567_u64;
        let rows = 83usize;
        let cols = 512usize;
        let rb = fwht_w4_row_bytes(cols);

        let mut packed = vec![0u8; rows * rb];
        let mut w_rot_deq = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for g in 0..(cols / FWHT_W4_GROUP) {
                let off = r * rb + g * FWHT_W4_BLOCK_BYTES;
                let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.2 + 0.01).max(1e-4));
                let scale = bf16_to_f32(s_bits);
                packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                for j in 0..32 {
                    let lo = ((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7);
                    let hi = ((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7);
                    packed[off + 2 + j] = ((lo + 8) as u8) | (((hi + 8) as u8) << 4);
                    let base = r * cols + g * FWHT_W4_GROUP;
                    w_rot_deq[base + j] = (lo as f32) * scale;
                    w_rot_deq[base + j + 32] = (hi as f32) * scale;
                }
            }
        }

        let x: Vec<f32> = (0..cols).map(|_| lcg_next(&mut seed)).collect();
        let mut x_rot = vec![0.0_f32; cols];
        fwht_f32(&x, &mut x_rot);

        let mut ref_out = vec![0.0_f32; rows];
        let mut w_row = vec![0.0_f32; cols];
        for r in 0..rows {
            fwht_f32(&w_rot_deq[r * cols..(r + 1) * cols], &mut w_row);
            ref_out[r] = w_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }

        let scalar_out: Vec<f32> = (0..rows)
            .map(|r| dot_fwht_w4_g64_row_scalar(&packed[r * rb..(r + 1) * rb], &x_rot))
            .collect();
        let mut par_out = vec![0.0_f32; rows];
        matvec_fwht_w4_g64(&packed, rows, cols, &x_rot, &mut par_out);

        assert!(max_abs_diff(&ref_out, &scalar_out) < 1e-4);
        assert!(max_abs_diff(&scalar_out, &par_out) < 1e-5);
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let avx2_out: Vec<f32> = (0..rows)
                    .map(|r| unsafe {
                        dot_fwht_w4_g64_row_avx2(&packed[r * rb..(r + 1) * rb], &x_rot)
                    })
                    .collect();
                assert!(max_abs_diff(&scalar_out, &avx2_out) < 1e-5);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                let mut avx512_out = vec![0.0_f32; rows];
                matvec_fwht_w4_g64_rows(W4Kernel::Avx512, &packed, rb, 0, &x_rot, &mut avx512_out);
                assert!(max_abs_diff(&scalar_out, &avx512_out) < 1e-5);
            }
        }
    }

    #[test]
    fn w8_g64_kernel_parity_and_simd_match() {
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let rows = 83usize;
        let cols = 512usize;
        let rb = w8_row_bytes(cols);

        let mut packed = vec![0u8; rows * rb];
        let mut w_deq = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for g in 0..(cols / W8_GROUP) {
                let off = r * rb + g * W8_BLOCK_BYTES;
                let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.05 + 0.002).max(1e-4));
                let scale = bf16_to_f32(s_bits);
                packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                let base = r * cols + g * W8_GROUP;
                for i in 0..W8_GROUP {
                    let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                    packed[off + 2 + i] = q as u8;
                    w_deq[base + i] = (q as f32) * scale;
                }
            }
        }

        let x: Vec<f32> = (0..cols).map(|_| lcg_next(&mut seed)).collect();
        let ref_out: Vec<f32> = (0..rows)
            .map(|r| {
                w_deq[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();
        let scalar_out: Vec<f32> = (0..rows)
            .map(|r| dot_w8_g64_row_scalar(&packed[r * rb..(r + 1) * rb], &x))
            .collect();
        let mut par_out = vec![0.0_f32; rows];
        matvec_w8_g64(&packed, rows, cols, &x, &mut par_out);

        assert!(max_abs_diff(&ref_out, &scalar_out) < 1e-4);
        assert!(max_abs_diff(&scalar_out, &par_out) < 1e-4);

        let batch = 5usize;
        let x_batch: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed)).collect();
        let mut mm_out = vec![0.0_f32; batch * rows];
        matmat_rows_par(
            &packed,
            rows,
            cols,
            rb,
            &x_batch,
            batch,
            &mut mm_out,
            decode_row_w8_g64,
        );
        for t in 0..batch {
            let mut mv = vec![0.0_f32; rows];
            matvec_w8_g64(&packed, rows, cols, &x_batch[t * cols..(t + 1) * cols], &mut mv);
            assert!(max_abs_diff(&mv, &mm_out[t * rows..(t + 1) * rows]) < 1e-4);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let avx2_out: Vec<f32> = (0..rows)
                    .map(|r| unsafe { dot_w8_g64_row_avx2(&packed[r * rb..(r + 1) * rb], &x) })
                    .collect();
                assert!(max_abs_diff(&scalar_out, &avx2_out) < 1e-4);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut avx512_out = vec![0.0_f32; rows];
                matvec_w8_g64_rows(W4Kernel::Avx512, &packed, rb, 0, &x, &mut avx512_out);
                assert!(max_abs_diff(&scalar_out, &avx512_out) < 1e-4);

                for &b_sz in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 21] {
                    let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed)).collect();
                    let mut fused_out = vec![0.0_f32; b_sz * rows];
                    let ptr = SendMutPtr(fused_out.as_mut_ptr());
                    matmat_w8_g64_row_range_avx512(
                        &packed, rb, cols, &xb, b_sz, 0, rows, ptr, rows,
                    );
                    for t in 0..b_sz {
                        let ref_t: Vec<f32> = (0..rows)
                            .map(|r| {
                                dot_w8_g64_row_scalar(
                                    &packed[r * rb..(r + 1) * rb],
                                    &xb[t * cols..(t + 1) * cols],
                                )
                            })
                            .collect();
                        assert!(
                            max_abs_diff(&ref_t, &fused_out[t * rows..(t + 1) * rows]) < 1e-4,
                            "w8 fused matmat batch={b_sz} t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn w8_g64_linear_fused_and_experts_matmat_parity() {
        let mut seed = 0xabcd_ef01_2345_6789_u64;
        let rows = 83usize;
        let cols = 256usize;
        let rb = w8_row_bytes(cols);
        let num_experts = 3usize;
        let mut packed = vec![0u8; num_experts * rows * rb];
        for e in 0..num_experts {
            for r in 0..rows {
                for g in 0..(cols / W8_GROUP) {
                    let off = (e * rows + r) * rb + g * W8_BLOCK_BYTES;
                    let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.05 + 0.002).max(1e-4));
                    packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        packed[off + 2 + i] = q as u8;
                    }
                }
            }
        }

        let w0 = LinearWeight::from_w8_g64(
            RawBytesTensor::from_bytes_for_test(packed[..rows * rb].to_vec(), vec![rows, rb]),
            rows,
            cols,
        );
        let w1 = LinearWeight::from_w8_g64(
            RawBytesTensor::from_bytes_for_test(
                packed[rows * rb..2 * rows * rb].to_vec(),
                vec![rows, rb],
            ),
            rows,
            cols,
        );
        let exp = ExpertWeight::from_w8_g64(
            RawBytesTensor::from_bytes_for_test(packed.clone(), vec![num_experts, rows, rb]),
            num_experts,
            rows,
            cols,
        );

        for &b_sz in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 21] {
            let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed)).collect();
            let mut o0 = vec![0.0_f32; b_sz * rows];
            w0.matmat(&xb, b_sz, &mut o0);
            let mut fo0 = vec![0.0_f32; b_sz * rows];
            let mut fo1 = vec![0.0_f32; b_sz * rows];
            matmat_fused_par(&mut [(&w0, &xb, &mut fo0), (&w1, &xb, &mut fo1)], b_sz);

            for t in 0..b_sz {
                let r0: Vec<f32> = (0..rows)
                    .map(|r| {
                        dot_w8_g64_row_scalar(
                            &packed[r * rb..(r + 1) * rb],
                            &xb[t * cols..(t + 1) * cols],
                        )
                    })
                    .collect();
                let r1: Vec<f32> = (0..rows)
                    .map(|r| {
                        dot_w8_g64_row_scalar(
                            &packed[(rows + r) * rb..(rows + r + 1) * rb],
                            &xb[t * cols..(t + 1) * cols],
                        )
                    })
                    .collect();
                let diff_o0 = max_abs_diff(&r0, &o0[t * rows..(t + 1) * rows]);
                let diff_fo0 = max_abs_diff(&r0, &fo0[t * rows..(t + 1) * rows]);
                let diff_fo1 = max_abs_diff(&r1, &fo1[t * rows..(t + 1) * rows]);
                let n16 = cols / 16;
                let (mut xq, mut xd, mut xs) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                quantize_act16_row_scalar(&xb[t * cols..(t + 1) * cols], &mut xq, &mut xd, &mut xs);
                let x_deq: Vec<f32> = (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                let r0_q: Vec<f32> = (0..rows)
                    .map(|r| dot_w8_g64_row_scalar(&packed[r * rb..(r + 1) * rb], &x_deq))
                    .collect();
                let r1_q: Vec<f32> = (0..rows)
                    .map(|r| dot_w8_g64_row_scalar(&packed[(rows + r) * rb..(rows + r + 1) * rb], &x_deq))
                    .collect();
                assert!(
                    max_abs_diff(&r0_q, &o0[t * rows..(t + 1) * rows]) < 1e-4,
                    "r16 vs q8-ref b_sz={b_sz} t={t} diff={} (vs fp32 diff={diff_o0})",
                    max_abs_diff(&r0_q, &o0[t * rows..(t + 1) * rows])
                );
                assert!(
                    max_abs_diff(&r0_q, &fo0[t * rows..(t + 1) * rows]) < 1e-4,
                    "fo0 vs q8-ref b_sz={b_sz} t={t} diff={diff_fo0}"
                );
                assert!(
                    max_abs_diff(&r1_q, &fo1[t * rows..(t + 1) * rows]) < 1e-4,
                    "fo1 vs q8-ref b_sz={b_sz} t={t} diff={diff_fo1}"
                );
                assert!(diff_o0 < 0.5, "fp32 diff_o0={diff_o0}");
                assert!(diff_fo0 < 0.5, "fp32 diff_fo0={diff_fo0}");
                assert!(diff_fo1 < 0.5, "fp32 diff_fo1={diff_fo1}");
            }
        }

        // Heterogeneous expert batch sizes (1, 3, 7 tokens) in one matmat_experts_par dispatch.
        let specs = [(0usize, 0usize, 1usize), (1, 1, 3), (2, 4, 7)];
        let total_tok = 11usize;
        let x_all: Vec<f32> = (0..total_tok * cols).map(|_| lcg_next(&mut seed)).collect();
        let mut out_all = vec![0.0_f32; total_tok * rows];
        matmat_experts_par(&exp, &specs, &x_all, &mut out_all);
        for &(e, off, n) in &specs {
            for ti in 0..n {
                let t = off + ti;
                let ref_t: Vec<f32> = (0..rows)
                    .map(|r| {
                        dot_w8_g64_row_scalar(
                            &packed[(e * rows + r) * rb..(e * rows + r + 1) * rb],
                            &x_all[t * cols..(t + 1) * cols],
                        )
                    })
                    .collect();
                let n16 = cols / 16;
                let (mut xq, mut xd, mut xs) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                quantize_act16_row_scalar(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xd, &mut xs);
                let x_deq: Vec<f32> = (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                let ref_q: Vec<f32> = (0..rows)
                    .map(|r| dot_w8_g64_row_scalar(&packed[(e * rows + r) * rb..(e * rows + r + 1) * rb], &x_deq))
                    .collect();
                assert!(
                    max_abs_diff(&ref_q, &out_all[t * rows..(t + 1) * rows]) < 1e-4,
                    "expert={e} t={t} q8-ref diff={}",
                    max_abs_diff(&ref_q, &out_all[t * rows..(t + 1) * rows])
                );
                assert!(
                    max_abs_diff(&ref_t, &out_all[t * rows..(t + 1) * rows]) < 0.5,
                    "expert={e} t={t} fp32 diff={}",
                    max_abs_diff(&ref_t, &out_all[t * rows..(t + 1) * rows])
                );
            }
        }

        if exp.is_w8_r16() {
            let tok_indices: Vec<usize> = (0..total_tok).map(|i| (i * 3) % total_tok).collect();
            let mut out_idx = vec![0.0_f32; total_tok * rows];
            matmat_experts_indexed_par(&exp, &specs, &x_all, total_tok, &tok_indices, &mut out_idx);
            for &(e, off, n) in &specs {
                for ti in 0..n {
                    let p = off + ti;
                    let t = tok_indices[p];
                    let ref_t: Vec<f32> = (0..rows)
                        .map(|r| {
                            dot_w8_g64_row_scalar(
                                &packed[(e * rows + r) * rb..(e * rows + r + 1) * rb],
                                &x_all[t * cols..(t + 1) * cols],
                            )
                        })
                        .collect();
                    let n16 = cols / 16;
                    let (mut xq, mut xd, mut xs) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                    quantize_act16_row_scalar(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xd, &mut xs);
                    let x_deq: Vec<f32> = (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                    let ref_q: Vec<f32> = (0..rows)
                        .map(|r| dot_w8_g64_row_scalar(&packed[(e * rows + r) * rb..(e * rows + r + 1) * rb], &x_deq))
                        .collect();
                    assert!(
                        max_abs_diff(&ref_q, &out_idx[p * rows..(p + 1) * rows]) < 1e-4,
                        "indexed expert={e} p={p} q8-ref diff={}",
                        max_abs_diff(&ref_q, &out_idx[p * rows..(p + 1) * rows])
                    );
                    assert!(
                        max_abs_diff(&ref_t, &out_idx[p * rows..(p + 1) * rows]) < 0.5,
                        "indexed expert={e} p={p} fp32 diff={}",
                        max_abs_diff(&ref_t, &out_idx[p * rows..(p + 1) * rows])
                    );
                }
            }
        }
    }

    #[test]
    fn quantize_act16_scalar_matches_avx512() {
        let mut seed = 0x55aa_1234_9876_fedc_u64;
        let cols = 512usize;
        let mut x: Vec<f32> = (0..cols).map(|_| lcg_next(&mut seed) * 3.5).collect();
        x[64..96].fill(0.0);
        let n16 = cols / 16;
        let (mut qs, mut ds, mut ss) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
        quantize_act16_row_scalar(&x, &mut qs, &mut ds, &mut ss);
        #[cfg(target_arch = "x86_64")]
        if has_avx512f() {
            let (mut qa, mut da, mut sa) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
            unsafe { quantize_act16_row_avx512(&x, &mut qa, &mut da, &mut sa) };
            assert_eq!(qs, qa);
            assert_eq!(ss, sa);
            assert!(max_abs_diff(&ds, &da) < 1e-6);
        }
    }

    #[test]
    fn matmat_matches_matvec_for_all_weight_types() {
        let mut seed = 0x9988_7766_5544_3322_u64;
        let rows = 77usize;
        let cols = 256usize;
        let batch = 13usize;

        let x_batch: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed)).collect();

        // BF16 (both aligned cols=256 and unaligned cols=19)
        for &c in &[cols, 19usize] {
            let xb: Vec<f32> = (0..batch * c).map(|_| lcg_next(&mut seed)).collect();
            let mut wb = Vec::with_capacity(rows * c * 2);
            for _ in 0..(rows * c) {
                wb.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed)).to_le_bytes());
            }
            let mut out_mm = vec![0.0_f32; batch * rows];
            matmat_bf16_bytes(&wb, rows, c, &xb, batch, &mut out_mm);
            let mut out_mv = vec![0.0_f32; rows];
            for t in 0..batch {
                crate::ops::matvec_bf16_bytes(&wb, rows, c, &xb[t * c..(t + 1) * c], &mut out_mv);
                assert!(max_abs_diff(&out_mm[t * rows..(t + 1) * rows], &out_mv) < 1e-4);
            }
        }

        // FWHT W4 G64
        let rb_w4 = fwht_w4_row_bytes(cols);
        let mut packed_w4 = vec![0u8; rows * rb_w4];
        for r in 0..rows {
            for g in 0..(cols / FWHT_W4_GROUP) {
                let off = r * rb_w4 + g * FWHT_W4_BLOCK_BYTES;
                let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.2 + 0.01).max(1e-4));
                packed_w4[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                for j in 0..32 {
                    let lo = ((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7);
                    let hi = ((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7);
                    packed_w4[off + 2 + j] = ((lo + 8) as u8) | (((hi + 8) as u8) << 4);
                }
            }
        }
        let mut out_w4_mm = vec![0.0_f32; batch * rows];
        matmat_rows_par(
            &packed_w4,
            rows,
            cols,
            rb_w4,
            &x_batch,
            batch,
            &mut out_w4_mm,
            decode_row_fwht_w4_g64,
        );
        let mut out_mv = vec![0.0_f32; rows];
        for t in 0..batch {
            matvec_fwht_w4_g64(&packed_w4, rows, cols, &x_batch[t * cols..(t + 1) * cols], &mut out_mv);
            assert!(max_abs_diff(&out_w4_mm[t * rows..(t + 1) * rows], &out_mv) < 1e-4);
        }

        // FWHT REG D4 G32
        let c_i8: Vec<i8> = (0..128 * 4)
            .map(|_| (lcg_next(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let cb = FwhtRegD4Codebook::from_i8(&c_i8, 0.0193).unwrap();
        let rb_reg = fwht_reg_d4_row_bytes(cols);
        let mut packed_reg = vec![0u8; rows * rb_reg];
        for r in 0..rows {
            for sb in 0..(cols / FWHT_REG_D4_SUPER_BLOCK) {
                let off = r * rb_reg + sb * FWHT_REG_D4_BLOCK_BYTES;
                let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.5 + 0.05).max(1e-4));
                packed_reg[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                let mut sub_bits = 0u64;
                for sg in 0..8 {
                    let q_sub = ((lcg_next(&mut seed).abs() * 64.0) as u64).min(63);
                    sub_bits |= q_sub << (sg * 6);
                    for v in 0..8 {
                        packed_reg[off + 8 + sg * 8 + v] = (lcg_next(&mut seed).abs() * 256.0) as u8;
                    }
                }
                packed_reg[off + 2..off + 8].copy_from_slice(&sub_bits.to_le_bytes()[..6]);
            }
        }
        let mut out_reg_mm = vec![0.0_f32; batch * rows];
        matmat_rows_par(
            &packed_reg,
            rows,
            cols,
            rb_reg,
            &x_batch,
            batch,
            &mut out_reg_mm,
            |row, c, dst| decode_row_fwht_reg_d4_g32(row, c, &cb, dst),
        );
        for t in 0..batch {
            matvec_fwht_reg_d4_g32(
                &packed_reg,
                rows,
                cols,
                &cb,
                &x_batch[t * cols..(t + 1) * cols],
                &mut out_mv,
            );
            assert!(max_abs_diff(&out_reg_mm[t * rows..(t + 1) * rows], &out_mv) < 1e-4);
        }
    }

    #[test]
    fn w8r16_decode_row_matches_w8_g64_bit_exact() {
        let mut seed = 0x1357_9bdf_2468_ace0_u64;
        let num_experts = 3usize;
        let rows = 83usize;
        let cols = 256usize;
        let rb = w8_row_bytes(cols);
        let mut packed = vec![0u8; num_experts * rows * rb];
        for e in 0..num_experts {
            for r in 0..rows {
                for g in 0..(cols / W8_GROUP) {
                    let off = (e * rows + r) * rb + g * W8_BLOCK_BYTES;
                    let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.08 + 0.001).max(1e-4));
                    packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        packed[off + 2 + i] = q as u8;
                    }
                }
            }
        }
        let r16 = W8R16Buf::from_w8_g64(&packed, num_experts, rows, cols);
        let mut ref_row = vec![0.0_f32; cols];
        let mut got_row = vec![0.0_f32; cols];
        for e in 0..num_experts {
            for r in 0..rows {
                let off = (e * rows + r) * rb;
                decode_row_w8_g64(&packed[off..off + rb], cols, &mut ref_row);
                r16.decode_row(e, r, cols, &mut got_row);
                assert_eq!(
                    max_abs_diff(&ref_row, &got_row),
                    0.0,
                    "w8r16 decode_row mismatch at e={e} r={r}"
                );
            }
        }
    }

    #[test]
    fn hc_inject_predecoded_f32_matches_bf16_exact() {
        let mut seed = 0x2468_ace0_1357_9bdf_u64;
        for &(rows, cols) in &[(4usize, 8192usize), (2, 16), (3, 19)] {
            let mut w_bf16 = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                w_bf16.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed)).to_le_bytes());
            }
            // Pre-decode via the same bit-shift path as Bf16Tensor::to_f32_vec.
            let w_pre: Vec<f32> = w_bf16
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect();
            // Verify pre-decoded FP32 matches decode_row_bf16 to exact 0.0.
            let mut row_dec = vec![0.0_f32; cols];
            for r in 0..rows {
                decode_row_bf16(&w_bf16[r * cols * 2..(r + 1) * cols * 2], cols, &mut row_dec);
                assert_eq!(
                    max_abs_diff(&w_pre[r * cols..(r + 1) * cols], &row_dec),
                    0.0,
                    "predecoded row {r} differs from decode_row_bf16"
                );
            }
            // Verify batched matmat_f32 matches matmat_bf16_bytes to exact 0.0 across small & parallel batches.
            for &batch in &[2usize, 4, 8, 12, 17] {
                let x: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed)).collect();
                let mut out_bf16 = vec![0.0_f32; batch * rows];
                let mut out_f32 = vec![0.0_f32; batch * rows];
                matmat_bf16_bytes(&w_bf16, rows, cols, &x, batch, &mut out_bf16);
                matmat_f32(&w_pre, rows, cols, &x, batch, &mut out_f32);
                assert_eq!(
                    max_abs_diff(&out_bf16, &out_f32),
                    0.0,
                    "matmat_f32 mismatch for rows={rows} cols={cols} batch={batch}"
                );
            }
            // Verify single-token matvec_f32 matches ops::matvec_bf16_bytes to exact 0.0 (bit-exact).
            let x1: Vec<f32> = (0..cols).map(|_| lcg_next(&mut seed)).collect();
            let mut out_mv_bf16 = vec![0.0_f32; rows];
            let mut out_mv_f32 = vec![0.0_f32; rows];
            crate::ops::matvec_bf16_bytes(&w_bf16, rows, cols, &x1, &mut out_mv_bf16);
            matvec_f32(&w_pre, rows, cols, &x1, &mut out_mv_f32);
            assert_eq!(
                max_abs_diff(&out_mv_bf16, &out_mv_f32),
                0.0,
                "matvec_f32 vs matvec_bf16 diff={} for rows={rows} cols={cols}",
                max_abs_diff(&out_mv_bf16, &out_mv_f32)
            );
        }
    }

    #[test]
    fn w8r16_avx512_repack_matches_scalar_exact() {
        let mut seed = 0x3141_5926_5358_9793_u64;
        for &(num_experts, rows, cols) in &[
            (1usize, 1usize, 64usize),
            (1, 15, 128),
            (1, 16, 128),
            (1, 17, 192),
            (1, 31, 64),
            (1, 32, 256),
            (2, 33, 128),
            (2, 48, 256),
            (2, 64, 128),
            (3, 83, 256),
        ] {
            let ng = cols / W8_GROUP;
            let rb = ng * W8_BLOCK_BYTES;
            let mut src = vec![0u8; num_experts * rows * rb];
            for e in 0..num_experts {
                for r in 0..rows {
                    for g in 0..ng {
                        let off = (e * rows + r) * rb + g * W8_BLOCK_BYTES;
                        let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.1 + 0.001).max(1e-4));
                        src[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                        for i in 0..W8_GROUP {
                            let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127)
                                as i8;
                            src[off + 2 + i] = q as u8;
                        }
                    }
                }
            }
            let buf = W8R16Buf::from_w8_g64(&src, num_experts, rows, cols);
            let n_rg = rows.div_ceil(32);
            let group_bytes = ng * W8R16_BLOCK_BYTES;
            let mut scalar_ref = vec![0u8; num_experts * n_rg * group_bytes];
            for e in 0..num_experts {
                for rg in 0..n_rg {
                    let gi = e * n_rg + rg;
                    unsafe {
                        pack_w8r16_group_scalar(
                            src.as_ptr().add(e * rows * rb),
                            scalar_ref.as_mut_ptr().add(gi * group_bytes),
                            rows,
                            rg * 32,
                            rb,
                            ng,
                        );
                    }
                }
            }
            let got = unsafe { std::slice::from_raw_parts(buf.as_ptr(), buf.byte_len()) };
            assert_eq!(
                got,
                scalar_ref.as_slice(),
                "repack mismatch for experts={num_experts} rows={rows} cols={cols}"
            );
        }
    }

    #[test]
    fn w8r16_chunking_4groups_batch_split_and_bf16_first_fused_parity() {
        // Verify par_chunk_rows_r16 never falls back to 16 and prefers >= 64 for large S=1.
        for &rows in &[256usize, 512, 1024, 1280, 2048, 4096, 8192] {
            let c_mm = par_chunk_rows_r16(rows, false);
            let c_mv = par_chunk_rows_r16(rows, true);
            assert!(c_mm >= 32 && c_mm.is_multiple_of(32), "rows={rows} c_mm={c_mm}");
            assert!(c_mv >= 32 && c_mv.is_multiple_of(32), "rows={rows} c_mv={c_mv}");
        }
        assert!(par_chunk_rows_r16(2048, true).is_multiple_of(64));

        let mut seed = 0x2718_2818_2845_9045_u64;
        let make_w8 = |seed: &mut u64, rows: usize, cols: usize| -> (Vec<u8>, LinearWeight) {
            let rb = w8_row_bytes(cols);
            let mut packed = vec![0u8; rows * rb];
            for r in 0..rows {
                for g in 0..(cols / W8_GROUP) {
                    let off = r * rb + g * W8_BLOCK_BYTES;
                    let s_bits = f32_to_bf16((lcg_next(seed).abs() * 0.05 + 0.002).max(1e-4));
                    packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        let q =
                            ((lcg_next(seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        packed[off + 2 + i] = q as u8;
                    }
                }
            }
            let w = LinearWeight::from_w8_g64(
                RawBytesTensor::from_bytes_for_test(packed.clone(), vec![rows, rb]),
                rows,
                cols,
            );
            (packed, w)
        };

        // Test batch-panel split path (rows=256 < 16*32, cols=2048, B >= 5 -> all cores on 2groups)
        // AND large 4-group path (rows=576, cols=256) AND odd tail (rows=131, cols=512).
        for &(rows, cols) in &[(256usize, 2048usize), (576, 256), (131, 512)] {
            let rb = w8_row_bytes(cols);
            let (packed, w) = make_w8(&mut seed, rows, cols);
            for &b_sz in &[1usize, 2, 4, 13, 64] {
                let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed)).collect();
                let mut out = vec![0.0_f32; b_sz * rows];
                w.matmat(&xb, b_sz, &mut out);
                for t in 0..b_sz {
                    let n16 = cols / 16;
                    let (mut xq, mut xd, mut xs) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                    quantize_act16_row_scalar(
                        &xb[t * cols..(t + 1) * cols],
                        &mut xq,
                        &mut xd,
                        &mut xs,
                    );
                    let x_deq: Vec<f32> =
                        (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                    let ref_q: Vec<f32> = (0..rows)
                        .map(|r| dot_w8_g64_row_scalar(&packed[r * rb..(r + 1) * rb], &x_deq))
                        .collect();
                    let diff = max_abs_diff(&ref_q, &out[t * rows..(t + 1) * rows]);
                    assert!(
                        diff < 1e-4,
                        "rows={rows} cols={cols} b_sz={b_sz} t={t} diff={diff}"
                    );
                }
            }
        }

        // Test mixed BF16 + W8R16 fused dispatch (BF16-first scheduling) for both B=1 and B=5.
        let cols = 512usize;
        let bf_rows = 48usize;
        let w8_rows = 256usize;
        let (packed_w8, w_w8) = make_w8(&mut seed, w8_rows, cols);
        let mut bf_bytes = Vec::with_capacity(bf_rows * cols * 2);
        for _ in 0..(bf_rows * cols) {
            bf_bytes.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed) * 0.25).to_le_bytes());
        }
        let w_bf = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            bf_bytes.clone(),
            vec![bf_rows, cols],
        ));
        for &b_sz in &[1usize, 5] {
            let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed)).collect();
            let mut out_w8 = vec![0.0_f32; b_sz * w8_rows];
            let mut out_bf = vec![0.0_f32; b_sz * bf_rows];
            // Deliberately pass W8 first, BF16 second to verify internal BF16-first reordering works.
            matmat_fused_par(
                &mut [(&w_w8, &xb, &mut out_w8), (&w_bf, &xb, &mut out_bf)],
                b_sz,
            );
            let mut ref_bf = vec![0.0_f32; b_sz * bf_rows];
            matmat_bf16_bytes(&bf_bytes, bf_rows, cols, &xb, b_sz, &mut ref_bf);
            assert!(max_abs_diff(&ref_bf, &out_bf) < 1e-4);
            let rb = w8_row_bytes(cols);
            for t in 0..b_sz {
                let n16 = cols / 16;
                let (mut xq, mut xd, mut xs) = (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                quantize_act16_row_scalar(&xb[t * cols..(t + 1) * cols], &mut xq, &mut xd, &mut xs);
                let x_deq: Vec<f32> = (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                let ref_w8: Vec<f32> = (0..w8_rows)
                    .map(|r| dot_w8_g64_row_scalar(&packed_w8[r * rb..(r + 1) * rb], &x_deq))
                    .collect();
                assert!(max_abs_diff(&ref_w8, &out_w8[t * w8_rows..(t + 1) * w8_rows]) < 1e-4);
            }
        }
    }

    #[test]
    fn w8r16_l1_l2_blocking_fused_pack_and_prequant_b1_to_256_parity() {
        let mut seed = 0x1618_0339_8874_9895_u64;
        // Verify fused `pack_f32_contiguous` matches two-pass `quantize` + `pack_contiguous` byte-for-byte
        // across all panel widths P=2..=4 and multi-panel B up to 256.
        for &cols in &[64usize, 192, 1024] {
            for &b_sz in &[2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 32, 33, 48, 64, 129, 256] {
                let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed) * 2.0).collect();
                let mut act = QuantAct16::new();
                act.quantize(&xb, b_sz, cols);
                let mut p_two = QuantAct16Panels::new();
                p_two.pack_contiguous(&act, 0, b_sz);
                let mut p_fused = QuantAct16Panels::new();
                p_fused.pack_f32_contiguous(&xb, b_sz, cols);
                assert_eq!(
                    p_two.bytes, p_fused.bytes,
                    "fused pack mismatch cols={cols} b_sz={b_sz}"
                );
            }
        }

        // Verify 2-level L1/L2 blocked GEMM (B up to 256, odd rows, tail K ng not multiple of G_L2/G_TILE)
        // and prequant MoE/fused reuse match scalar quantized reference to < 1e-4.
        for &(rows, cols) in &[(67usize, 192usize), (131, 1088), (256, 1280)] {
            let rb = w8_row_bytes(cols);
            let mut packed = vec![0u8; rows * rb];
            for r in 0..rows {
                for g in 0..(cols / W8_GROUP) {
                    let off = r * rb + g * W8_BLOCK_BYTES;
                    let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.04 + 0.002).max(1e-4));
                    packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        let q =
                            ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        packed[off + 2 + i] = q as u8;
                    }
                }
            }
            let w = LinearWeight::from_w8_g64(
                RawBytesTensor::from_bytes_for_test(packed.clone(), vec![rows, rb]),
                rows,
                cols,
            );
            let exp = ExpertWeight::from_w8_g64(
                RawBytesTensor::from_bytes_for_test(packed.clone(), vec![1, rows, rb]),
                1,
                rows,
                cols,
            );
            for &b_sz in &[1usize, 2, 5, 6, 7, 8, 9, 12, 31, 32, 33, 64, 129, 256] {
                let xb: Vec<f32> = (0..b_sz * cols).map(|_| lcg_next(&mut seed)).collect();
                let mut out = vec![0.0_f32; b_sz * rows];
                w.matmat(&xb, b_sz, &mut out);

                let mut act = QuantAct16::new();
                act.quantize(&xb, b_sz, cols);
                let mut out_pq = vec![0.0_f32; b_sz * rows];
                matmat_fused_par_prequant(&mut [(&w, &xb, &mut out_pq)], b_sz, &xb, &act);
                assert_eq!(out, out_pq, "prequant fused mismatch rows={rows} cols={cols} b={b_sz}");

                if exp.is_w8_r16() {
                    let tok_indices: Vec<usize> = (0..b_sz).collect();
                    let specs = [(0usize, 0usize, b_sz)];
                    let mut out_exp = vec![0.0_f32; b_sz * rows];
                    matmat_experts_indexed_prequant_par(&exp, &specs, &act, &tok_indices, &mut out_exp);
                    assert_eq!(out, out_exp, "prequant expert mismatch rows={rows} cols={cols} b={b_sz}");
                }

                // Spot-check first, middle, and last tokens against exact scalar reference.
                let n16 = cols / 16;
                for &t in &[0usize, b_sz / 2, b_sz - 1] {
                    let (mut xq, mut xd, mut xs) =
                        (vec![0i8; cols], vec![0.0f32; n16], vec![0i32; n16]);
                    quantize_act16_row_scalar(
                        &xb[t * cols..(t + 1) * cols],
                        &mut xq,
                        &mut xd,
                        &mut xs,
                    );
                    let x_deq: Vec<f32> =
                        (0..cols).map(|i| (xq[i] as f32) * xd[i / 16]).collect();
                    let ref_q: Vec<f32> = (0..rows)
                        .map(|r| dot_w8_g64_row_scalar(&packed[r * rb..(r + 1) * rb], &x_deq))
                        .collect();
                    let diff = max_abs_diff(&ref_q, &out[t * rows..(t + 1) * rows]);
                    assert!(
                        diff < 1e-4,
                        "rows={rows} cols={cols} b_sz={b_sz} t={t} diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn bf16_indexed_experts_and_router_quantize_match_gathered_exact() {
        let mut seed = 0xfeed_face_cafe_1010_u64;
        let num_experts = 6usize;
        let rows = 96usize;
        let cols = 128usize;

        let mut exp_bytes = Vec::with_capacity(num_experts * rows * cols * 2);
        for _ in 0..(num_experts * rows * cols) {
            let bits = f32_to_bf16(lcg_next(&mut seed) * 0.25);
            exp_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let exp = ExpertWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            exp_bytes,
            vec![num_experts, rows, cols],
        ));

        let x_count = 32usize;
        let x_all: Vec<f32> = (0..x_count * cols).map(|_| lcg_next(&mut seed)).collect();
        // Mix of n_tok = 1, 2, 3, 4, 7, 19 (including outlier > 16) with non-monotonic token indices.
        let tok_lists: [Vec<usize>; 6] = [
            vec![5],
            vec![19, 3],
            vec![0, 31, 14],
            vec![7, 2, 28, 11],
            vec![1, 4, 9, 12, 18, 22, 30],
            (0..19).map(|i| (i * 7 + 3) % x_count).collect(),
        ];
        let mut specs = Vec::new();
        let mut tok_indices = Vec::new();
        let mut x_gathered = Vec::new();
        let mut off = 0usize;
        for (e, list) in tok_lists.iter().enumerate() {
            specs.push((e, off, list.len()));
            for &t in list {
                tok_indices.push(t);
                x_gathered.extend_from_slice(&x_all[t * cols..(t + 1) * cols]);
            }
            off += list.len();
        }
        let total_pairs = tok_indices.len();
        let mut out_gathered = vec![0.0_f32; total_pairs * rows];
        let mut out_indexed = vec![0.0_f32; total_pairs * rows];
        matmat_experts_par(&exp, &specs, &x_gathered, &mut out_gathered);
        matmat_experts_indexed_par(&exp, &specs, &x_all, x_count, &tok_indices, &mut out_indexed);
        assert_eq!(
            out_gathered, out_indexed,
            "BF16 indexed expert gather must match gathered matmat_experts_par bit-exact"
        );

        // Verify fused router + x_act quantize matches separate calls bit-exact.
        let gate_rows = 64usize;
        let mut gate_bytes = Vec::with_capacity(gate_rows * cols * 2);
        for _ in 0..(gate_rows * cols) {
            let bits = f32_to_bf16(lcg_next(&mut seed) * 0.25);
            gate_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let gate = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            gate_bytes,
            vec![gate_rows, cols],
        ));
        let mut r_sep = vec![0.0_f32; x_count * gate_rows];
        let mut r_fused = vec![0.0_f32; x_count * gate_rows];
        let mut act_sep = QuantAct16::new();
        let mut act_fused = QuantAct16::new();
        gate.matmat(&x_all, x_count, &mut r_sep);
        act_sep.quantize(&x_all, x_count, cols);
        matmat_router_and_quantize_x_par(&gate, &x_all, x_count, &mut r_fused, &mut act_fused);
        assert_eq!(r_sep, r_fused, "fused router matmat mismatch");
        assert_eq!(act_sep.q, act_fused.q, "fused quantize q mismatch");
        assert_eq!(act_sep.d, act_fused.d, "fused quantize d mismatch");
        assert_eq!(act_sep.sum128, act_fused.sum128, "fused quantize sum128 mismatch");

        // Regression test for W8G64 (`need_tile == false` on AVX-512) in `matmat_experts_down_with_shared_par`.
        let rb = w8_row_bytes(cols);
        let mut w8_exp_bytes = vec![0u8; 2 * rows * rb];
        let mut w8_sh_bytes = vec![0u8; rows * rb];
        for buf in [&mut w8_exp_bytes, &mut w8_sh_bytes] {
            for r in 0..(buf.len() / rb) {
                for g in 0..(cols / W8_GROUP) {
                    let off = r * rb + g * W8_BLOCK_BYTES;
                    let s_bits = f32_to_bf16((lcg_next(&mut seed).abs() * 0.01 + 0.002).max(1e-4));
                    buf[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        buf[off + 2 + i] = q as u8;
                    }
                }
            }
        }
        let exp_w8g64 = ExpertWeight::W8G64 {
            data: RawBytesTensor::from_bytes_for_test(w8_exp_bytes, vec![2, rows, rb]),
            num_experts: 2,
            rows,
            cols,
        };
        let sh_w8g64 = LinearWeight::W8G64 {
            data: RawBytesTensor::from_bytes_for_test(w8_sh_bytes, vec![rows, rb]),
            rows,
            cols,
        };
        let t_w8 = 4usize;
        let specs_w8 = [(0usize, 0usize, 2usize), (1usize, 2usize, 2usize)];
        let exp_in_w8: Vec<f32> = (0..4 * cols).map(|_| lcg_next(&mut seed)).collect();
        let sh_in_w8: Vec<f32> = (0..t_w8 * cols).map(|_| lcg_next(&mut seed)).collect();
        let mut exp_out_sep = vec![0.0_f32; 4 * rows];
        let mut sh_out_sep = vec![0.0_f32; t_w8 * rows];
        matmat_experts_par(&exp_w8g64, &specs_w8, &exp_in_w8, &mut exp_out_sep);
        sh_w8g64.matmat(&sh_in_w8, t_w8, &mut sh_out_sep);
        let mut exp_out_fused = vec![0.0_f32; 4 * rows];
        let mut sh_out_fused = vec![0.0_f32; t_w8 * rows];
        matmat_experts_down_with_shared_par(
            &exp_w8g64,
            &specs_w8,
            &exp_in_w8,
            &mut exp_out_fused,
            &sh_w8g64,
            &sh_in_w8,
            t_w8,
            &mut sh_out_fused,
        );
        assert_eq!(exp_out_sep, exp_out_fused, "W8G64 fused experts_down mismatch");
        assert_eq!(sh_out_sep, sh_out_fused, "W8G64 fused shared_down mismatch");

        // Also verify `matmat_experts_down_with_shared_par` on BF16 (mixing `n_tok = 1, 2..15, 19 >= 16`)
        // matches `matmat_experts_par` + `sh_down.matmat` bit-for-bit.
        let mut sh_bf_bytes = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            sh_bf_bytes.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed) * 0.25).to_le_bytes());
        }
        let sh_bf = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            sh_bf_bytes,
            vec![rows, cols],
        ));
        let mut sh_bf_sep = vec![0.0_f32; x_count * rows];
        sh_bf.matmat(&x_all, x_count, &mut sh_bf_sep);
        let mut exp_bf_fused = vec![0.0_f32; total_pairs * rows];
        let mut sh_bf_fused = vec![0.0_f32; x_count * rows];
        matmat_experts_down_with_shared_par(
            &exp,
            &specs,
            &x_gathered,
            &mut exp_bf_fused,
            &sh_bf,
            &x_all,
            x_count,
            &mut sh_bf_fused,
        );
        assert_eq!(out_gathered, exp_bf_fused, "BF16 fused experts_down must match matmat_experts_par bit-exact");
        assert_eq!(sh_bf_sep, sh_bf_fused, "BF16 fused shared_down must match matmat bit-exact");
    }

    fn bf16_gemm_scalar_ref(
        w_bytes: &[u8],
        rows: usize,
        cols: usize,
        x_batch: &[f32],
        batch: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; batch * rows];
        let rb = cols * 2;
        for t in 0..batch {
            let xt = &x_batch[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wr = &w_bytes[r * rb..(r + 1) * rb];
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    let w = bf16_to_f32(u16::from_le_bytes([wr[c * 2], wr[c * 2 + 1]]));
                    acc += w * xt[c];
                }
                out[t * rows + r] = acc;
            }
        }
        out
    }

    #[test]
    fn avx512_bf16_vdpbf16_gemm_matches_scalar_across_odd_shapes() {
        let mut seed = 0x51a7_2233_4455_6677_u64;
        let shapes = [
            // Odd M, N, K covering skinny (N < 16), small-M (2..7), panel-8 & panel-4 tails,
            // multi-K-tile (K > 256), and multi-M-block (M > 512).
            (1usize, 1usize, 1usize),
            (3, 5, 7),
            (4, 4, 33),
            (13, 4, 259),
            (2, 17, 35),
            (5, 31, 63),
            (7, 33, 65),
            (8, 32, 256),
            (9, 49, 257),
            (12, 65, 255),
            (13, 77, 513),
            (17, 67, 131),
            (29, 99, 300),
            (65, 131, 515),
            (520, 35, 260),
        ];

        for &(m, n, k) in &shapes {
            let x_batch: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut seed) * 0.5).collect();
            let mut w_bytes = Vec::with_capacity(n * k * 2);
            for _ in 0..(n * k) {
                w_bytes.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed) * 0.25).to_le_bytes());
            }

            let ref_fp32 = bf16_gemm_scalar_ref(&w_bytes, n, k, &x_batch, m);

            let mut out_par = vec![0.0_f32; m * n];
            matmat_bf16_bytes(&w_bytes, n, k, &x_batch, m, &mut out_par);
            let d_fp32 = max_abs_diff(&out_par, &ref_fp32);
            assert!(
                d_fp32 < 1e-4,
                "matmat_bf16_bytes M={m} N={n} K={k}: fp32 diff={d_fp32}"
            );

            #[cfg(target_arch = "x86_64")]
            if has_avx512_bf16() {
                // Directly test 2-term BF16x2 vdpbf16ps sequential + forced outer-product panel path!
                let mut out_seq = vec![0.0_f32; m * n];
                matmat_bf16_bytes_seq_avx512(&w_bytes, n, k, &x_batch, m, &mut out_seq);
                let d_seq = max_abs_diff(&out_seq, &ref_fp32);
                assert!(
                    d_seq < 1e-4,
                    "vdpbf16 seq M={m} N={n} K={k}: fp32-ref diff={d_seq}"
                );

                // Test the K-tiled outer-product panels path directly across odd small M, N, K!
                let mut act = Bf16ActBuf::default();
                act.pack(&x_batch, m, k);
                let mut out_panels = vec![0.0_f32; m * n];
                bf16_gemm_actbuf_row_range_avx512(
                    &w_bytes,
                    &act,
                    0,
                    n,
                    SendMutPtr(out_panels.as_mut_ptr()),
                    n,
                );
                let d_panels = max_abs_diff(&out_panels, &ref_fp32);
                assert!(
                    d_panels < 1e-4,
                    "vdpbf16 panels M={m} N={n} K={k}: fp32-ref diff={d_panels}"
                );
            }
        }

        // Verify `matmat_bf16_bytes` stays exact FP32 (bit-exact with `matmat_rows_par`) even on
        // large shapes (`rows * cols >= 2_097_152, cols >= 512, batch >= 16`), since `vdpbf16ps`
        // is routed strictly through `matmat_fused_par` and `matmat_experts_par` / `expert_seq`.
        let (big_m, big_n, big_k) = (17usize, 4097usize, 513usize);
        let big_x: Vec<f32> = (0..big_m * big_k).map(|_| lcg_next(&mut seed) * 0.5).collect();
        let mut big_w = Vec::with_capacity(big_n * big_k * 2);
        for _ in 0..(big_n * big_k) {
            big_w.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed) * 0.25).to_le_bytes());
        }
        let mut big_got = vec![0.0_f32; big_m * big_n];
        let mut big_ref = vec![0.0_f32; big_m * big_n];
        matmat_bf16_bytes(&big_w, big_n, big_k, &big_x, big_m, &mut big_got);
        matmat_rows_par(
            &big_w,
            big_n,
            big_k,
            big_k * 2,
            &big_x,
            big_m,
            &mut big_ref,
            decode_row_bf16,
        );
        assert_eq!(
            max_abs_diff(&big_got, &big_ref),
            0.0,
            "matmat_bf16_bytes M={big_m} N={big_n} K={big_k} must stay bit-exact FP32"
        );
    }

    #[test]
    fn avx512_bf16_fused_and_experts_matmat_parity() {
        let mut seed = 0x1357_9bdf_2468_ace0_u64;
        let rows0 = 77usize;
        let rows1 = 43usize;
        let cols = 261usize;
        let make_bf16 = |r: usize, c: usize, s: &mut u64| -> Vec<u8> {
            let mut b = Vec::with_capacity(r * c * 2);
            for _ in 0..(r * c) {
                b.extend_from_slice(&f32_to_bf16(lcg_next(s) * 0.25).to_le_bytes());
            }
            b
        };

        let w0_bytes = make_bf16(rows0, cols, &mut seed);
        let w1_bytes = make_bf16(rows1, cols, &mut seed);
        let w0 = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            w0_bytes.clone(),
            vec![rows0, cols],
        ));
        let w1 = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            w1_bytes.clone(),
            vec![rows1, cols],
        ));

        for &batch in &[1usize, 2, 5, 7, 8, 13, 21] {
            let xb: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed) * 0.5).collect();
            let mut o0 = vec![0.0_f32; batch * rows0];
            let mut o1 = vec![0.0_f32; batch * rows1];
            matmat_fused_par(&mut [(&w0, &xb, &mut o0), (&w1, &xb, &mut o1)], batch);

            let ref0 = bf16_gemm_scalar_ref(&w0_bytes, rows0, cols, &xb, batch);
            let ref1 = bf16_gemm_scalar_ref(&w1_bytes, rows1, cols, &xb, batch);
            assert!(max_abs_diff(&o0, &ref0) < 1e-4, "fused w0 batch={batch}");
            assert!(max_abs_diff(&o1, &ref1) < 1e-4, "fused w1 batch={batch}");
        }

        // Mixed `matmat_fused_par` with one large BF16 matrix (`vdpbf16ps`) and one small control
        // BF16 matrix (exact FP32 `w_tile`) sharing `x` at `batch = 17`.
        let (f_big_r, f_sml_r, f_cols, f_batch) = (4097usize, 77usize, 513usize, 17usize);
        let fb_bytes = make_bf16(f_big_r, f_cols, &mut seed);
        let fs_bytes = make_bf16(f_sml_r, f_cols, &mut seed);
        let fb_w = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            fb_bytes.clone(),
            vec![f_big_r, f_cols],
        ));
        let fs_w = LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            fs_bytes.clone(),
            vec![f_sml_r, f_cols],
        ));
        let fx: Vec<f32> = (0..f_batch * f_cols)
            .map(|_| lcg_next(&mut seed) * 0.5)
            .collect();
        let mut fo_big = vec![0.0_f32; f_batch * f_big_r];
        let mut fo_sml = vec![0.0_f32; f_batch * f_sml_r];
        matmat_fused_par(&mut [(&fb_w, &fx, &mut fo_big), (&fs_w, &fx, &mut fo_sml)], f_batch);
        let mut ref_fb = vec![0.0_f32; f_batch * f_big_r];
        let mut ref_fs = vec![0.0_f32; f_batch * f_sml_r];
        matmat_rows_par(
            &fb_bytes,
            f_big_r,
            f_cols,
            f_cols * 2,
            &fx,
            f_batch,
            &mut ref_fb,
            decode_row_bf16,
        );
        matmat_rows_par(
            &fs_bytes,
            f_sml_r,
            f_cols,
            f_cols * 2,
            &fx,
            f_batch,
            &mut ref_fs,
            decode_row_bf16,
        );
        assert!(max_abs_diff(&fo_big, &ref_fb) < 1e-4, "fused mixed big");
        assert_eq!(max_abs_diff(&fo_sml, &ref_fs), 0.0, "fused mixed small must stay bit-exact");

        // BF16 MoE experts with heterogeneous counts: 1 (matvec), 2/5/8/13 (FP32 tile), 17 (vdpbf16ps panels)
        let num_experts = 6usize;
        let e_rows = 67usize;
        let e_cols = 259usize;
        let e_bytes = make_bf16(num_experts * e_rows, e_cols, &mut seed);
        let exp = ExpertWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            e_bytes.clone(),
            vec![num_experts, e_rows, e_cols],
        ));
        let specs = [
            (0usize, 0usize, 1usize),
            (1, 1, 2),
            (2, 3, 5),
            (3, 8, 8),
            (4, 16, 13),
            (5, 29, 17),
        ];
        let total_tok = 46usize;
        let x_all: Vec<f32> = (0..total_tok * e_cols)
            .map(|_| lcg_next(&mut seed) * 0.5)
            .collect();
        let mut out_all = vec![0.0_f32; total_tok * e_rows];
        matmat_experts_par(&exp, &specs, &x_all, &mut out_all);

        let e_stride = e_rows * e_cols * 2;
        for &(e, off, n) in &specs {
            let w_e = &e_bytes[e * e_stride..(e + 1) * e_stride];
            let x_e = &x_all[off * e_cols..(off + n) * e_cols];
            let ref_e = bf16_gemm_scalar_ref(w_e, e_rows, e_cols, x_e, n);
            let got_e = &out_all[off * e_rows..(off + n) * e_rows];
            assert!(
                max_abs_diff(got_e, &ref_e) < 1e-4,
                "bf16 experts e={e} n={n} diff={}",
                max_abs_diff(got_e, &ref_e)
            );

            let mut seq_e = vec![0.0_f32; n * e_rows];
            exp.matmat_expert_seq(e, x_e, n, &mut seq_e);
            assert!(
                max_abs_diff(&seq_e, &ref_e) < 1e-4,
                "bf16 expert_seq e={e} n={n} diff={}",
                max_abs_diff(&seq_e, &ref_e)
            );
        }
    }
}
