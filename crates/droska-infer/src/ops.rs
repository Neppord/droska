use crate::pool;

use crate::config::GateActivation;
use crate::safetensors::Bf16Tensor;

/// Returns `true` when the host CPU supports AVX-512 BF16 (`vdpbf16ps` / `vcvtne2ps2bf16`).
#[inline]
pub fn has_avx512_bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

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

/// Encode an `f32` value as IEEE-754 F16 (`u16`) with clamping to `[-65504, 65504]` and round-to-nearest-even.
#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let clamped = v.clamp(-65504.0, 65504.0);
    let u = clamped.to_bits();
    let s = ((u >> 16) & 0x8000) as u16;
    let a = u & 0x7fff_ffff;
    if a > 0x7f80_0000 {
        return s | 0x7e00;
    }
    if a >= 0x3880_0000 {
        let rounded = a.wrapping_add(0x0fff + ((a >> 13) & 1));
        return s | ((((rounded >> 23) - 112) << 10) | ((rounded >> 13) & 0x3ff)) as u16;
    }
    let e = a >> 23;
    if e < 102 {
        return s;
    }
    let m = (a & 0x7f_ffff) | 0x80_0000;
    let sh = 126 - e;
    let n = (m + (1 << (sh - 1)) - 1 + ((m >> sh) & 1)) >> sh;
    s | (n as u16)
}

/// Decode an IEEE-754 F16 (`u16`) value into `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits as u32) & 0x8000) << 16;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x03ff) as u32;
    let u = if e == 0 {
        if m == 0 {
            s
        } else {
            let f = (m as f32) * 5.9604645e-8_f32;
            f.to_bits() | s
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(u)
}

/// Convert a slice of `f32` values to IEEE-754 F16 (`u16`) clamped to `[-65504, 65504]` (AVX-512F + F16C accelerated).
#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            unsafe { f32_slice_to_f16_avx512(src, dst) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn f32_slice_to_f16_avx512(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let len = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let min_v = _mm512_set1_ps(-65504.0);
    let max_v = _mm512_set1_ps(65504.0);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let v = _mm512_loadu_ps(s_ptr.add(i));
            let clamped = _mm512_min_ps(_mm512_max_ps(v, min_v), max_v);
            let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(clamped);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, h);
        }
        i += 16;
    }
    while i < len {
        unsafe {
            *d_ptr.add(i) = f32_to_f16(*s_ptr.add(i));
        }
        i += 1;
    }
}

/// Dot product of an `f32` query vector with an `f16` (`u16`) key vector (AVX-512F + F16C accelerated).
#[inline]
pub fn dot_f16_f32(q: &[f32], k_f16: &[u16]) -> f32 {
    assert_eq!(q.len(), k_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            return unsafe { dot_f16_f32_avx512(q, k_f16) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX2 + FMA + F16C.
            return unsafe { dot_f16_f32_f16c(q, k_f16) };
        }
    }
    q.iter()
        .zip(k_f16.iter())
        .map(|(&qv, &kv)| qv * f16_to_f32(kv))
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn dot_f16_f32_avx512(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = q.len();
    let q_ptr = q.as_ptr();
    let k_ptr = k_f16.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let k0 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
            let q0 = _mm512_loadu_ps(q_ptr.add(i));
            acc0 = _mm512_fmadd_ps(q0, k0, acc0);

            let k1 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i + 16) as *const __m256i));
            let q1 = _mm512_loadu_ps(q_ptr.add(i + 16));
            acc1 = _mm512_fmadd_ps(q1, k1, acc1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let k0 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
            let q0 = _mm512_loadu_ps(q_ptr.add(i));
            acc0 = _mm512_fmadd_ps(q0, k0, acc0);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        unsafe {
            sum = (*q.get_unchecked(i)).mul_add(f16_to_f32(*k_f16.get_unchecked(i)), sum);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_f32_f16c(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let len = q.len();
    let q_ptr = q.as_ptr();
    let k_ptr = k_f16.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);

            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 8) as *const __m128i));
            let q1 = _mm256_loadu_ps(q_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(q1, k1, acc1);
        }
        i += 16;
    }
    if i + 8 <= len {
        unsafe {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);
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
            sum = (*q.get_unchecked(i)).mul_add(f16_to_f32(*k_f16.get_unchecked(i)), sum);
        }
        i += 1;
    }
    sum
}

/// Fused `out[d] += weight * f16_to_f32(v_f16[d])` (AVX-512F + F16C accelerated).
#[inline]
pub fn axpy_f16_f32(out: &mut [f32], weight: f32, v_f16: &[u16]) {
    assert_eq!(out.len(), v_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            unsafe { axpy_f16_f32_avx512(out, weight, v_f16) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX2 + FMA + F16C.
            unsafe { axpy_f16_f32_f16c(out, weight, v_f16) };
            return;
        }
    }
    for (o, &v) in out.iter_mut().zip(v_f16.iter()) {
        *o += weight * f16_to_f32(v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn axpy_f16_f32_avx512(out: &mut [f32], weight: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let len = out.len();
    let o_ptr = out.as_mut_ptr();
    let v_ptr = v_f16.as_ptr();
    let w_vec = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let vv0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
            let ov0 = _mm512_loadu_ps(o_ptr.add(i));
            _mm512_storeu_ps(o_ptr.add(i), _mm512_fmadd_ps(w_vec, vv0, ov0));

            let vv1 = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i + 16) as *const __m256i));
            let ov1 = _mm512_loadu_ps(o_ptr.add(i + 16));
            _mm512_storeu_ps(o_ptr.add(i + 16), _mm512_fmadd_ps(w_vec, vv1, ov1));
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let vv = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
            let ov = _mm512_loadu_ps(o_ptr.add(i));
            _mm512_storeu_ps(o_ptr.add(i), _mm512_fmadd_ps(w_vec, vv, ov));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            *o_ptr.add(i) += weight * f16_to_f32(*v_f16.get_unchecked(i));
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_f32_f16c(out: &mut [f32], weight: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let len = out.len();
    let o_ptr = out.as_mut_ptr();
    let v_ptr = v_f16.as_ptr();
    let w_vec = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let vv = _mm256_cvtph_ps(_mm_loadu_si128(v_ptr.add(i) as *const __m128i));
            let ov = _mm256_loadu_ps(o_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(w_vec, vv, ov));
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *o_ptr.add(i) += weight * f16_to_f32(*v_f16.get_unchecked(i));
        }
        i += 1;
    }
}

/// Software `PREFETCHNTA` distance (bytes ahead per row) for streaming BF16 weight rows.
#[cfg(target_arch = "x86_64")]
const BF16_PF_DIST: usize = 256;

/// Decode a slice of little-endian BF16 bytes into `out`.
#[inline]
pub fn decode_bf16_slice(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if out.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + AVX-512BW.
            unsafe { decode_bf16_slice_avx512(bytes, out) };
            return;
        }
    }
    let (chunks, _) = bytes.as_chunks::<2>();
    for (src, dst) in chunks.iter().zip(out.iter_mut()) {
        *dst = bf16_to_f32(u16::from_le_bytes(*src));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn decode_bf16_slice_avx512(bytes: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let len = out.len();
    let s_ptr = bytes.as_ptr();
    let d_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(s_ptr.add(i * 2) as *const __m256i),
            )));
            let v1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(s_ptr.add((i + 16) * 2) as *const __m256i),
            )));
            _mm512_storeu_ps(d_ptr.add(i), v0);
            _mm512_storeu_ps(d_ptr.add(i + 16), v1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(s_ptr.add(i * 2) as *const __m256i),
            )));
            _mm512_storeu_ps(d_ptr.add(i), v0);
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let bits = u16::from_le_bytes([*s_ptr.add(i * 2), *s_ptr.add(i * 2 + 1)]);
            *d_ptr.add(i) = bf16_to_f32(bits);
        }
        i += 1;
    }
}

/// Fused `out[d] += weight * bf16_to_f32(row_bytes[d])` (AVX2 + FMA accelerated).
#[inline]
pub fn axpy_bf16_f32(out: &mut [f32], weight: f32, row_bytes: &[u8]) {
    assert_eq!(row_bytes.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above guarantees AVX2 + FMA are supported.
            unsafe { axpy_bf16_f32_avx2(out, weight, row_bytes) };
            return;
        }
    }
    axpy_bf16_f32_scalar(out, weight, row_bytes);
}

#[inline]
fn axpy_bf16_f32_scalar(out: &mut [f32], weight: f32, row_bytes: &[u8]) {
    let (chunks, _) = row_bytes.as_chunks::<2>();
    for (o, wb) in out.iter_mut().zip(chunks.iter()) {
        *o = weight.mul_add(bf16_to_f32(u16::from_le_bytes(*wb)), *o);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_bf16_f32_avx2(out: &mut [f32], weight: f32, row_bytes: &[u8]) {
    use std::arch::x86_64::*;

    let len = out.len();
    let o_ptr = out.as_mut_ptr();
    let w_ptr = row_bytes.as_ptr();
    let w_vec = _mm256_set1_ps(weight);
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` ensures 32 bytes in `w_ptr` and 16 f32s in `o_ptr`.
        unsafe {
            let v_raw0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
            let v_u32_0 = _mm256_cvtepu16_epi32(v_raw0);
            let v_f32_0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v_u32_0));
            let o_f32_0 = _mm256_loadu_ps(o_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(w_vec, v_f32_0, o_f32_0));

            let v_raw1 = _mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i);
            let v_u32_1 = _mm256_cvtepu16_epi32(v_raw1);
            let v_f32_1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v_u32_1));
            let o_f32_1 = _mm256_loadu_ps(o_ptr.add(i + 8));
            _mm256_storeu_ps(o_ptr.add(i + 8), _mm256_fmadd_ps(w_vec, v_f32_1, o_f32_1));
        }
        i += 16;
    }
    if i + 8 <= len {
        // SAFETY: `i + 8 <= len` ensures 16 bytes in `w_ptr` and 8 f32s in `o_ptr`.
        unsafe {
            let v_raw0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
            let v_u32_0 = _mm256_cvtepu16_epi32(v_raw0);
            let v_f32_0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v_u32_0));
            let o_f32_0 = _mm256_loadu_ps(o_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(w_vec, v_f32_0, o_f32_0));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len` ensures 2 bytes at `w_ptr + i * 2` and 1 f32 at `o_ptr + i`.
        unsafe {
            let bits = u16::from_le_bytes([*w_ptr.add(i * 2), *w_ptr.add(i * 2 + 1)]);
            *o_ptr.add(i) = weight.mul_add(bf16_to_f32(bits), *o_ptr.add(i));
        }
        i += 1;
    }
}

/// Dot product of a little-endian BF16 row with an `f32` vector.
#[inline]
pub fn dot_bf16_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len(), x.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + AVX-512BW are supported.
            return unsafe { dot_bf16_f32_avx512(row_bytes, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above guarantees AVX2 + FMA are supported.
            return unsafe { dot_bf16_f32_avx2(row_bytes, x) };
        }
    }
    dot_bf16_f32_scalar(row_bytes, x)
}

#[inline]
fn dot_bf16_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = x.len();
    let w_ptr = row_bytes.as_ptr();
    let x_ptr = x.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` ensures 32 bytes in `w_ptr` and 16 f32s in `x_ptr`.
        unsafe {
            let w_raw0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
            let w_u32_0 = _mm256_cvtepu16_epi32(w_raw0);
            let w_f32_0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(w_u32_0));
            let x_f32_0 = _mm256_loadu_ps(x_ptr.add(i));
            acc0 = _mm256_fmadd_ps(w_f32_0, x_f32_0, acc0);

            let w_raw1 = _mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i);
            let w_u32_1 = _mm256_cvtepu16_epi32(w_raw1);
            let w_f32_1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(w_u32_1));
            let x_f32_1 = _mm256_loadu_ps(x_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(w_f32_1, x_f32_1, acc1);
        }
        i += 16;
    }

    if i + 8 <= len {
        unsafe {
            let w_raw0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
            let w_u32_0 = _mm256_cvtepu16_epi32(w_raw0);
            let w_f32_0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(w_u32_0));
            let x_f32_0 = _mm256_loadu_ps(x_ptr.add(i));
            acc0 = _mm256_fmadd_ps(w_f32_0, x_f32_0, acc0);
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
        // SAFETY: `i < len` guarantees `i * 2 + 1 < row_bytes.len()` and `i < x.len()`.
        unsafe {
            let w = bf16_to_f32(u16::from_le_bytes([
                *row_bytes.get_unchecked(i * 2),
                *row_bytes.get_unchecked(i * 2 + 1),
            ]));
            sum = w.mul_add(*x.get_unchecked(i), sum);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_bf16_f32_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = x.len();
    let w_ptr = row_bytes.as_ptr();
    let x_ptr = x.as_ptr();

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` ensures 64 bytes in `w_ptr` and 32 f32s in `x_ptr`.
        unsafe {
            _mm_prefetch::<_MM_HINT_NTA>(w_ptr.wrapping_add(i * 2 + BF16_PF_DIST) as *const i8);
            let w_raw0 = _mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i);
            let w_u32_0 = _mm512_cvtepu16_epi32(w_raw0);
            let w_f32_0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(w_u32_0));
            let x_f32_0 = _mm512_loadu_ps(x_ptr.add(i));
            acc0 = _mm512_fmadd_ps(w_f32_0, x_f32_0, acc0);

            let w_raw1 = _mm256_loadu_si256(w_ptr.add((i + 16) * 2) as *const __m256i);
            let w_u32_1 = _mm512_cvtepu16_epi32(w_raw1);
            let w_f32_1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(w_u32_1));
            let x_f32_1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            acc1 = _mm512_fmadd_ps(w_f32_1, x_f32_1, acc1);
        }
        i += 32;
    }

    if i + 16 <= len {
        unsafe {
            let w_raw0 = _mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i);
            let w_u32_0 = _mm512_cvtepu16_epi32(w_raw0);
            let w_f32_0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(w_u32_0));
            let x_f32_0 = _mm512_loadu_ps(x_ptr.add(i));
            acc0 = _mm512_fmadd_ps(w_f32_0, x_f32_0, acc0);
        }
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));

    while i < len {
        // SAFETY: `i < len` guarantees `i * 2 + 1 < row_bytes.len()` and `i < x.len()`.
        unsafe {
            let w = bf16_to_f32(u16::from_le_bytes([
                *row_bytes.get_unchecked(i * 2),
                *row_bytes.get_unchecked(i * 2 + 1),
            ]));
            sum = w.mul_add(*x.get_unchecked(i), sum);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_bf16_f32_4rows_avx512(
    w_base: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;

    let len = x.len();
    let x_ptr = x.as_ptr();
    let r0 = w_base;
    let r1 = unsafe { w_base.add(row_bytes) };
    let r2 = unsafe { w_base.add(row_bytes * 2) };
    let r3 = unsafe { w_base.add(row_bytes * 3) };

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= len {
        unsafe {
            if i & 31 == 0 {
                // One `PREFETCHNTA` per 64 B line per row: single-use streaming BF16 weights
                // (`lm_head`, MoE experts) must not evict V-Cache-resident GDN/KV state.
                let off = i * 2 + BF16_PF_DIST;
                _mm_prefetch::<_MM_HINT_NTA>(r0.wrapping_add(off) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(r1.wrapping_add(off) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(r2.wrapping_add(off) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(r3.wrapping_add(off) as *const i8);
            }
            let xv = _mm512_loadu_ps(x_ptr.add(i));

            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(r0.add(i * 2) as *const __m256i),
            )));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);

            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(r1.add(i * 2) as *const __m256i),
            )));
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);

            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(r2.add(i * 2) as *const __m256i),
            )));
            acc2 = _mm512_fmadd_ps(w2, xv, acc2);

            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(r3.add(i * 2) as *const __m256i),
            )));
            acc3 = _mm512_fmadd_ps(w3, xv, acc3);
        }
        i += 16;
    }

    let mut s0 = _mm512_reduce_add_ps(acc0);
    let mut s1 = _mm512_reduce_add_ps(acc1);
    let mut s2 = _mm512_reduce_add_ps(acc2);
    let mut s3 = _mm512_reduce_add_ps(acc3);

    while i < len {
        unsafe {
            let xv = *x.get_unchecked(i);
            let w0 = bf16_to_f32(u16::from_le_bytes([*r0.add(i * 2), *r0.add(i * 2 + 1)]));
            let w1 = bf16_to_f32(u16::from_le_bytes([*r1.add(i * 2), *r1.add(i * 2 + 1)]));
            let w2 = bf16_to_f32(u16::from_le_bytes([*r2.add(i * 2), *r2.add(i * 2 + 1)]));
            let w3 = bf16_to_f32(u16::from_le_bytes([*r3.add(i * 2), *r3.add(i * 2 + 1)]));
            s0 = w0.mul_add(xv, s0);
            s1 = w1.mul_add(xv, s1);
            s2 = w2.mul_add(xv, s2);
            s3 = w3.mul_add(xv, s3);
        }
        i += 1;
    }

    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

/// Sequential matrix-vector multiply `out = W @ x` for row-major little-endian BF16 `W[rows, cols]`.
/// Intended for callers that are already parallelized at a coarser level (e.g. across MoE experts).
pub fn matvec_bf16_bytes_seq(w_bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w_bytes.len(), rows * cols * 2);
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
    #[cfg(not(target_arch = "x86_64"))]
    let isa = 0u8;

    let row_bytes = cols * 2;
    let mut row_idx = 0usize;
    #[cfg(target_arch = "x86_64")]
    if isa == 2 {
        while row_idx + 4 <= rows {
            let mut tmp = [0.0_f32; 4];
            // SAFETY: `isa == 2` verified AVX-512F + AVX-512BW, and `row_idx + 4 <= rows`.
            unsafe {
                dot_bf16_f32_4rows_avx512(
                    w_bytes.as_ptr().add(row_idx * row_bytes),
                    row_bytes,
                    x,
                    &mut tmp,
                );
            }
            out[row_idx..row_idx + 4].copy_from_slice(&tmp);
            row_idx += 4;
        }
    }
    while row_idx < rows {
        let off = row_idx * row_bytes;
        let row = &w_bytes[off..off + row_bytes];
        #[cfg(target_arch = "x86_64")]
        match isa {
            2 => {
                // SAFETY: `isa == 2` verified AVX-512F + AVX-512BW above.
                out[row_idx] = unsafe { dot_bf16_f32_avx512(row, x) };
                row_idx += 1;
                continue;
            }
            1 => {
                // SAFETY: `isa == 1` verified AVX2 + FMA above.
                out[row_idx] = unsafe { dot_bf16_f32_avx2(row, x) };
                row_idx += 1;
                continue;
            }
            _ => {}
        }
        out[row_idx] = dot_bf16_f32_scalar(row, x);
        row_idx += 1;
    }
}

/// Matrix-vector multiply `out = W @ x` for row-major little-endian BF16 `W[rows, cols]`.
pub fn matvec_bf16_bytes(w_bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w_bytes.len(), rows * cols * 2);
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
    #[cfg(not(target_arch = "x86_64"))]
    let isa = 0u8;

    let row_bytes = cols * 2;
    if rows * cols >= 65_536 && rows >= 32 {
        let n_threads = pool::num_threads();
        let chunk_rows = (rows.div_ceil(n_threads * 2).div_ceil(4) * 4).clamp(16, 512);
        pool::par_chunks_mut(out, chunk_rows, |chunk_idx, out_chunk| {
                let start_row = chunk_idx * chunk_rows;
                let w_start = start_row * row_bytes;
                let n = out_chunk.len();
                let mut local_row = 0usize;
                #[cfg(target_arch = "x86_64")]
                if isa == 2 {
                    while local_row + 4 <= n {
                        let off = w_start + local_row * row_bytes;
                        let mut tmp = [0.0_f32; 4];
                        // SAFETY: `isa == 2` verified AVX-512F + AVX-512BW, and `local_row + 4 <= n`.
                        unsafe {
                            dot_bf16_f32_4rows_avx512(
                                w_bytes.as_ptr().add(off),
                                row_bytes,
                                x,
                                &mut tmp,
                            );
                        }
                        out_chunk[local_row..local_row + 4].copy_from_slice(&tmp);
                        local_row += 4;
                    }
                }
                while local_row < n {
                    let off = w_start + local_row * row_bytes;
                    let row = &w_bytes[off..off + row_bytes];
                    #[cfg(target_arch = "x86_64")]
                    match isa {
                        2 => {
                            // SAFETY: `isa == 2` verified AVX-512F + AVX-512BW above.
                            out_chunk[local_row] = unsafe { dot_bf16_f32_avx512(row, x) };
                            local_row += 1;
                            continue;
                        }
                        1 => {
                            // SAFETY: `isa == 1` verified AVX2 + FMA above.
                            out_chunk[local_row] = unsafe { dot_bf16_f32_avx2(row, x) };
                            local_row += 1;
                            continue;
                        }
                        _ => {}
                    }
                    out_chunk[local_row] = dot_bf16_f32_scalar(row, x);
                    local_row += 1;
                }
            });
    } else {
        for (row_idx, dst) in out.iter_mut().enumerate() {
            let off = row_idx * row_bytes;
            let row = &w_bytes[off..off + row_bytes];
            #[cfg(target_arch = "x86_64")]
            match isa {
                2 => {
                    // SAFETY: `isa == 2` verified AVX-512F + AVX-512BW above.
                    *dst = unsafe { dot_bf16_f32_avx512(row, x) };
                    continue;
                }
                1 => {
                    // SAFETY: `isa == 1` verified AVX2 + FMA above.
                    *dst = unsafe { dot_bf16_f32_avx2(row, x) };
                    continue;
                }
                _ => {}
            }
            *dst = dot_bf16_f32_scalar(row, x);
        }
    }
}

/// Matrix-vector multiply `out = w @ x` for a 2D BF16 tensor.
pub fn matvec_bf16(w: &Bf16Tensor, x: &[f32], out: &mut [f32]) {
    assert_eq!(w.shape.len(), 2);
    matvec_bf16_bytes(w.bytes(), w.shape[0], w.shape[1], x, out);
}

/// Dot product of a single FP16 key vector with 8 FP32 query vectors (`kv_groups == 8`).
/// Loads and converts `k_f16` once instead of 8 times.
#[inline]
pub fn dot_f16_f32_8q(q_base: &[f32], hd: usize, k_f16: &[u16], out: &mut [f32; 8]) {
    debug_assert_eq!(q_base.len(), 8 * hd);
    debug_assert_eq!(k_f16.len(), hd);
    #[cfg(target_arch = "x86_64")]
    {
        if hd >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            unsafe { dot_f16_f32_8q_avx512(q_base.as_ptr(), hd, k_f16.as_ptr(), out) };
            return;
        }
    }
    for (g, o) in out.iter_mut().enumerate() {
        *o = dot_f16_f32(&q_base[g * hd..(g + 1) * hd], k_f16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn dot_f16_f32_8q_avx512(
    q_ptr: *const f32,
    hd: usize,
    k_ptr: *const u16,
    out: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut a4 = _mm512_setzero_ps();
    let mut a5 = _mm512_setzero_ps();
    let mut a6 = _mm512_setzero_ps();
    let mut a7 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= hd {
        unsafe {
            let kv = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(i)), kv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(hd + i)), kv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(2 * hd + i)), kv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(3 * hd + i)), kv, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(4 * hd + i)), kv, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(5 * hd + i)), kv, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(6 * hd + i)), kv, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(7 * hd + i)), kv, a7);
        }
        i += 16;
    }
    let mut sums = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
        _mm512_reduce_add_ps(a4),
        _mm512_reduce_add_ps(a5),
        _mm512_reduce_add_ps(a6),
        _mm512_reduce_add_ps(a7),
    ];
    while i < hd {
        let kv = f16_to_f32(unsafe { *k_ptr.add(i) });
        for (g, s) in sums.iter_mut().enumerate() {
            *s = unsafe { *q_ptr.add(g * hd + i) }.mul_add(kv, *s);
        }
        i += 1;
    }
    *out = sums;
}

/// Fused 8-head `out[g * hd + d] += weights[g] * f16_to_f32(v_f16[d])` loading `v_f16` once.
#[inline]
pub fn axpy_f16_f32_8q(out_base: &mut [f32], hd: usize, weights: &[f32; 8], v_f16: &[u16]) {
    debug_assert_eq!(out_base.len(), 8 * hd);
    debug_assert_eq!(v_f16.len(), hd);
    #[cfg(target_arch = "x86_64")]
    {
        if hd >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            unsafe { axpy_f16_f32_8q_avx512(out_base.as_mut_ptr(), hd, weights, v_f16.as_ptr()) };
            return;
        }
    }
    for (g, &w) in weights.iter().enumerate() {
        axpy_f16_f32(&mut out_base[g * hd..(g + 1) * hd], w, v_f16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn axpy_f16_f32_8q_avx512(
    out_ptr: *mut f32,
    hd: usize,
    weights: &[f32; 8],
    v_ptr: *const u16,
) {
    use std::arch::x86_64::*;

    let w0 = _mm512_set1_ps(weights[0]);
    let w1 = _mm512_set1_ps(weights[1]);
    let w2 = _mm512_set1_ps(weights[2]);
    let w3 = _mm512_set1_ps(weights[3]);
    let w4 = _mm512_set1_ps(weights[4]);
    let w5 = _mm512_set1_ps(weights[5]);
    let w6 = _mm512_set1_ps(weights[6]);
    let w7 = _mm512_set1_ps(weights[7]);
    let mut i = 0usize;
    while i + 16 <= hd {
        unsafe {
            let vv = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
            let p0 = out_ptr.add(i);
            let p1 = out_ptr.add(hd + i);
            let p2 = out_ptr.add(2 * hd + i);
            let p3 = out_ptr.add(3 * hd + i);
            let p4 = out_ptr.add(4 * hd + i);
            let p5 = out_ptr.add(5 * hd + i);
            let p6 = out_ptr.add(6 * hd + i);
            let p7 = out_ptr.add(7 * hd + i);
            _mm512_storeu_ps(p0, _mm512_fmadd_ps(w0, vv, _mm512_loadu_ps(p0)));
            _mm512_storeu_ps(p1, _mm512_fmadd_ps(w1, vv, _mm512_loadu_ps(p1)));
            _mm512_storeu_ps(p2, _mm512_fmadd_ps(w2, vv, _mm512_loadu_ps(p2)));
            _mm512_storeu_ps(p3, _mm512_fmadd_ps(w3, vv, _mm512_loadu_ps(p3)));
            _mm512_storeu_ps(p4, _mm512_fmadd_ps(w4, vv, _mm512_loadu_ps(p4)));
            _mm512_storeu_ps(p5, _mm512_fmadd_ps(w5, vv, _mm512_loadu_ps(p5)));
            _mm512_storeu_ps(p6, _mm512_fmadd_ps(w6, vv, _mm512_loadu_ps(p6)));
            _mm512_storeu_ps(p7, _mm512_fmadd_ps(w7, vv, _mm512_loadu_ps(p7)));
        }
        i += 16;
    }
    while i < hd {
        let vv = f16_to_f32(unsafe { *v_ptr.add(i) });
        for (g, &w) in weights.iter().enumerate() {
            unsafe { *out_ptr.add(g * hd + i) = w.mul_add(vv, *out_ptr.add(g * hd + i)) };
        }
        i += 1;
    }
}

/// Batch-score `m_q` consecutive 8-head GQA queries (`hd == 256`) against `sel` F16 key rows,
/// converting each key row once per 16-KV block when `m_q >= 2`.
/// Writes `scores[(m * 8 + g) * score_stride + idx]`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_dot_8q_block(
    q_base: &[f32],
    q_stride: usize,
    m_q: usize,
    k_cache: &[u16],
    kv_out: usize,
    kvh: usize,
    sel: &[usize],
    scale: f32,
    scores: &mut [f32],
    score_stride: usize,
) {
    const HD: usize = 256;
    if m_q == 0 || sel.is_empty() {
        return;
    }
    debug_assert!(q_base.len() >= (m_q - 1) * q_stride + 8 * HD);
    debug_assert!(score_stride >= sel.len());
    debug_assert!(scores.len() >= m_q * 8 * score_stride);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            if m_q == 1 {
                let mut dots = [0.0_f32; 8];
                let q_ptr = q_base.as_ptr();
                let k_ptr = k_cache.as_ptr();
                for (idx, &kt) in sel.iter().enumerate() {
                    // SAFETY: AVX-512F + F16C checked above; caller guarantees valid `kt` and `q_base`.
                    unsafe {
                        dot_f16_f32_8q_avx512(
                            q_ptr,
                            HD,
                            k_ptr.add(kt * kv_out + kvh * HD),
                            &mut dots,
                        );
                    }
                    for g in 0..8 {
                        scores[g * score_stride + idx] = dots[g] * scale;
                    }
                }
            } else {
                // SAFETY: Runtime check above guarantees AVX-512F + F16C.
                unsafe {
                    qsa_dot_8q_block_avx512(
                        q_base.as_ptr(),
                        q_stride,
                        m_q,
                        k_cache.as_ptr(),
                        kv_out,
                        kvh,
                        sel,
                        scale,
                        scores.as_mut_ptr(),
                        score_stride,
                    );
                }
            }
            return;
        }
    }
    for m in 0..m_q {
        for (idx, &kt) in sel.iter().enumerate() {
            let k_vec = &k_cache[kt * kv_out + kvh * HD..kt * kv_out + (kvh + 1) * HD];
            for g in 0..8 {
                let q_off = m * q_stride + g * HD;
                let q_vec = &q_base[q_off..q_off + HD];
                scores[(m * 8 + g) * score_stride + idx] = dot_f16_f32(q_vec, k_vec) * scale;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_dot_8q_block_avx512(
    q_base: *const f32,
    q_stride: usize,
    m_q: usize,
    k_cache: *const u16,
    kv_out: usize,
    kvh: usize,
    sel: &[usize],
    scale: f32,
    scores: *mut f32,
    score_stride: usize,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    const HD: usize = 256;
    const BLK: usize = 16;

    let mut k_blk_uninit = MaybeUninit::<[[f32; HD]; BLK]>::uninit();
    let k_blk_ptr = k_blk_uninit.as_mut_ptr() as *mut f32;
    let sl = sel.len();
    let mut b0 = 0usize;
    while b0 < sl {
        let b_len = (sl - b0).min(BLK);
        for j in 0..b_len {
            let kt = sel[b0 + j];
            let k_src = unsafe { k_cache.add(kt * kv_out + kvh * HD) };
            let k_dst = unsafe { k_blk_ptr.add(j * HD) };
            let mut d = 0usize;
            while d < HD {
                unsafe {
                    let kv = _mm512_cvtph_ps(_mm256_loadu_si256(k_src.add(d) as *const __m256i));
                    _mm512_storeu_ps(k_dst.add(d), kv);
                }
                d += 16;
            }
        }
        for m in 0..m_q {
            let q_ptr = unsafe { q_base.add(m * q_stride) };
            for j in 0..b_len {
                let k_row = unsafe { k_blk_ptr.add(j * HD) };
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let mut a4 = _mm512_setzero_ps();
                let mut a5 = _mm512_setzero_ps();
                let mut a6 = _mm512_setzero_ps();
                let mut a7 = _mm512_setzero_ps();
                let mut d = 0usize;
                while d < HD {
                    unsafe {
                        let kv = _mm512_loadu_ps(k_row.add(d));
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(d)), kv, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(HD + d)), kv, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(2 * HD + d)), kv, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(3 * HD + d)), kv, a3);
                        a4 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(4 * HD + d)), kv, a4);
                        a5 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(5 * HD + d)), kv, a5);
                        a6 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(6 * HD + d)), kv, a6);
                        a7 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(7 * HD + d)), kv, a7);
                    }
                    d += 16;
                }
                let s_base = (m * 8) * score_stride + b0 + j;
                unsafe {
                    *scores.add(s_base) = _mm512_reduce_add_ps(a0) * scale;
                    *scores.add(s_base + score_stride) = _mm512_reduce_add_ps(a1) * scale;
                    *scores.add(s_base + 2 * score_stride) = _mm512_reduce_add_ps(a2) * scale;
                    *scores.add(s_base + 3 * score_stride) = _mm512_reduce_add_ps(a3) * scale;
                    *scores.add(s_base + 4 * score_stride) = _mm512_reduce_add_ps(a4) * scale;
                    *scores.add(s_base + 5 * score_stride) = _mm512_reduce_add_ps(a5) * scale;
                    *scores.add(s_base + 6 * score_stride) = _mm512_reduce_add_ps(a6) * scale;
                    *scores.add(s_base + 7 * score_stride) = _mm512_reduce_add_ps(a7) * scale;
                }
            }
        }
        b0 += b_len;
    }
}

/// Register-tiled 8-head GQA value accumulation (`hd == 256`) over `m_q` query tokens and `sel` F16 V rows.
/// Processes 16 KV positions per block, skips exact-zero weight rows across all `(m, g)`, converts
/// each non-zero V row once into a conflict-free `[8][16][32]` L1d tile, and holds 16 ZMM accumulators
/// across the entire block (16× fewer L1d read-modify-writes and zero 4 KiB aliasing).
#[allow(clippy::too_many_arguments)]
pub fn qsa_v_accum_8q_block(
    out_base: &mut [f32],
    out_stride: usize,
    m_q: usize,
    scores: &[f32],
    score_stride: usize,
    v_cache: &[u16],
    kv_out: usize,
    kvh: usize,
    sel: &[usize],
) {
    const HD: usize = 256;
    if m_q == 0 {
        return;
    }
    debug_assert!(out_base.len() >= (m_q - 1) * out_stride + 8 * HD);
    debug_assert!(score_stride >= sel.len());
    debug_assert!(scores.len() >= m_q * 8 * score_stride);
    for m in 0..m_q {
        out_base[m * out_stride..m * out_stride + 8 * HD].fill(0.0);
    }
    if sel.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check above guarantees AVX-512F + F16C.
            unsafe {
                qsa_v_accum_8q_block_avx512(
                    out_base.as_mut_ptr(),
                    out_stride,
                    m_q,
                    scores.as_ptr(),
                    score_stride,
                    v_cache.as_ptr(),
                    kv_out,
                    kvh,
                    sel,
                );
            }
            return;
        }
    }
    for m in 0..m_q {
        for (idx, &kt) in sel.iter().enumerate() {
            let v_vec = &v_cache[kt * kv_out + kvh * HD..kt * kv_out + (kvh + 1) * HD];
            for g in 0..8 {
                let w = scores[(m * 8 + g) * score_stride + idx];
                if w.to_bits() != 0 {
                    let out_off = m * out_stride + g * HD;
                    axpy_f16_f32(&mut out_base[out_off..out_off + HD], w, v_vec);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_v_accum_8q_block_avx512(
    out_base: *mut f32,
    out_stride: usize,
    m_q: usize,
    scores: *const f32,
    score_stride: usize,
    v_cache: *const u16,
    kv_out: usize,
    kvh: usize,
    sel: &[usize],
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    const HD: usize = 256;
    const BLK: usize = 16;

    // `[d_tile = 0..8][j_nz = 0..16][0..32]` = 16 KiB, contiguous per `d_tile`.
    let mut v_tiled_uninit = MaybeUninit::<[[[f32; 32]; BLK]; 8]>::uninit();
    let v_tiled_ptr = v_tiled_uninit.as_mut_ptr() as *mut f32;
    let mut nz_js = [0usize; BLK];
    let mut w_nz = [[0.0_f32; 8]; BLK];

    let sl = sel.len();
    let mut b0 = 0usize;
    while b0 < sl {
        let b_len = (sl - b0).min(BLK);
        let mut n_nz = 0usize;
        for j in 0..b_len {
            let mut any_nz = false;
            let col = b0 + j;
            for m in 0..m_q {
                let s_base = m * 8 * score_stride + col;
                for g in 0..8 {
                    if unsafe { (*scores.add(s_base + g * score_stride)).to_bits() } != 0 {
                        any_nz = true;
                        break;
                    }
                }
                if any_nz {
                    break;
                }
            }
            if any_nz {
                nz_js[n_nz] = j;
                n_nz += 1;
            }
        }
        if n_nz == 0 {
            b0 += b_len;
            continue;
        }
        for (j_nz, &j) in nz_js[..n_nz].iter().enumerate() {
            let kt = sel[b0 + j];
            let v_src = unsafe { v_cache.add(kt * kv_out + kvh * HD) };
            for dt in 0..8 {
                let d0 = dt * 32;
                let dst = unsafe { v_tiled_ptr.add((dt * BLK + j_nz) * 32) };
                unsafe {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_src.add(d0) as *const __m256i));
                    let v1 =
                        _mm512_cvtph_ps(_mm256_loadu_si256(v_src.add(d0 + 16) as *const __m256i));
                    _mm512_storeu_ps(dst, v0);
                    _mm512_storeu_ps(dst.add(16), v1);
                }
            }
        }
        for m in 0..m_q {
            let mut m_nz = false;
            for (j_nz, &j) in nz_js[..n_nz].iter().enumerate() {
                let s_base = m * 8 * score_stride + b0 + j;
                let mut row_w = [0.0_f32; 8];
                for (g, rw) in row_w.iter_mut().enumerate() {
                    let w = unsafe { *scores.add(s_base + g * score_stride) };
                    *rw = w;
                    if w.to_bits() != 0 {
                        m_nz = true;
                    }
                }
                w_nz[j_nz] = row_w;
            }
            if !m_nz {
                continue;
            }
            let out_m = unsafe { out_base.add(m * out_stride) };
            for dt in 0..8 {
                let d0 = dt * 32;
                let tile_base = unsafe { v_tiled_ptr.add(dt * BLK * 32) };
                let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31);
                let (mut a40, mut a41, mut a50, mut a51, mut a60, mut a61, mut a70, mut a71);
                unsafe {
                    a00 = _mm512_loadu_ps(out_m.add(d0));
                    a01 = _mm512_loadu_ps(out_m.add(d0 + 16));
                    a10 = _mm512_loadu_ps(out_m.add(HD + d0));
                    a11 = _mm512_loadu_ps(out_m.add(HD + d0 + 16));
                    a20 = _mm512_loadu_ps(out_m.add(2 * HD + d0));
                    a21 = _mm512_loadu_ps(out_m.add(2 * HD + d0 + 16));
                    a30 = _mm512_loadu_ps(out_m.add(3 * HD + d0));
                    a31 = _mm512_loadu_ps(out_m.add(3 * HD + d0 + 16));
                    a40 = _mm512_loadu_ps(out_m.add(4 * HD + d0));
                    a41 = _mm512_loadu_ps(out_m.add(4 * HD + d0 + 16));
                    a50 = _mm512_loadu_ps(out_m.add(5 * HD + d0));
                    a51 = _mm512_loadu_ps(out_m.add(5 * HD + d0 + 16));
                    a60 = _mm512_loadu_ps(out_m.add(6 * HD + d0));
                    a61 = _mm512_loadu_ps(out_m.add(6 * HD + d0 + 16));
                    a70 = _mm512_loadu_ps(out_m.add(7 * HD + d0));
                    a71 = _mm512_loadu_ps(out_m.add(7 * HD + d0 + 16));
                }
                for (j_nz, rw) in w_nz[..n_nz].iter().enumerate() {
                    let vp = unsafe { tile_base.add(j_nz * 32) };
                    let (v0, v1) = unsafe { (_mm512_loadu_ps(vp), _mm512_loadu_ps(vp.add(16))) };
                    let w0 = _mm512_set1_ps(rw[0]);
                    a00 = _mm512_fmadd_ps(w0, v0, a00);
                    a01 = _mm512_fmadd_ps(w0, v1, a01);
                    let w1 = _mm512_set1_ps(rw[1]);
                    a10 = _mm512_fmadd_ps(w1, v0, a10);
                    a11 = _mm512_fmadd_ps(w1, v1, a11);
                    let w2 = _mm512_set1_ps(rw[2]);
                    a20 = _mm512_fmadd_ps(w2, v0, a20);
                    a21 = _mm512_fmadd_ps(w2, v1, a21);
                    let w3 = _mm512_set1_ps(rw[3]);
                    a30 = _mm512_fmadd_ps(w3, v0, a30);
                    a31 = _mm512_fmadd_ps(w3, v1, a31);
                    let w4 = _mm512_set1_ps(rw[4]);
                    a40 = _mm512_fmadd_ps(w4, v0, a40);
                    a41 = _mm512_fmadd_ps(w4, v1, a41);
                    let w5 = _mm512_set1_ps(rw[5]);
                    a50 = _mm512_fmadd_ps(w5, v0, a50);
                    a51 = _mm512_fmadd_ps(w5, v1, a51);
                    let w6 = _mm512_set1_ps(rw[6]);
                    a60 = _mm512_fmadd_ps(w6, v0, a60);
                    a61 = _mm512_fmadd_ps(w6, v1, a61);
                    let w7 = _mm512_set1_ps(rw[7]);
                    a70 = _mm512_fmadd_ps(w7, v0, a70);
                    a71 = _mm512_fmadd_ps(w7, v1, a71);
                }
                unsafe {
                    _mm512_storeu_ps(out_m.add(d0), a00);
                    _mm512_storeu_ps(out_m.add(d0 + 16), a01);
                    _mm512_storeu_ps(out_m.add(HD + d0), a10);
                    _mm512_storeu_ps(out_m.add(HD + d0 + 16), a11);
                    _mm512_storeu_ps(out_m.add(2 * HD + d0), a20);
                    _mm512_storeu_ps(out_m.add(2 * HD + d0 + 16), a21);
                    _mm512_storeu_ps(out_m.add(3 * HD + d0), a30);
                    _mm512_storeu_ps(out_m.add(3 * HD + d0 + 16), a31);
                    _mm512_storeu_ps(out_m.add(4 * HD + d0), a40);
                    _mm512_storeu_ps(out_m.add(4 * HD + d0 + 16), a41);
                    _mm512_storeu_ps(out_m.add(5 * HD + d0), a50);
                    _mm512_storeu_ps(out_m.add(5 * HD + d0 + 16), a51);
                    _mm512_storeu_ps(out_m.add(6 * HD + d0), a60);
                    _mm512_storeu_ps(out_m.add(6 * HD + d0 + 16), a61);
                    _mm512_storeu_ps(out_m.add(7 * HD + d0), a70);
                    _mm512_storeu_ps(out_m.add(7 * HD + d0 + 16), a71);
                }
            }
        }
        b0 += b_len;
    }
}

/// Vectorized `dst[i] += weight * src[i]`.
#[inline]
pub fn axpy_f32(dst: &mut [f32], weight: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { axpy_f32_avx512(dst, weight, src) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += weight * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_f32_avx512(dst: &mut [f32], weight: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let wv = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            _mm512_storeu_ps(
                dp.add(i),
                _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(dp.add(i))),
            );
            _mm512_storeu_ps(
                dp.add(i + 16),
                _mm512_fmadd_ps(
                    wv,
                    _mm512_loadu_ps(sp.add(i + 16)),
                    _mm512_loadu_ps(dp.add(i + 16)),
                ),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            _mm512_storeu_ps(
                dp.add(i),
                _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(dp.add(i))),
            );
        }
        i += 16;
    }
    while i < len {
        unsafe { *dp.add(i) = weight.mul_add(*sp.add(i), *dp.add(i)) };
        i += 1;
    }
}

/// Vectorized `out[i] = base[i] + sub[i] * w`.
#[inline]
pub fn add_scaled_f32(out: &mut [f32], base: &[f32], sub: &[f32], w: f32) {
    debug_assert_eq!(out.len(), base.len());
    debug_assert_eq!(out.len(), sub.len());
    #[cfg(target_arch = "x86_64")]
    {
        if out.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { add_scaled_f32_avx512(out, base, sub, w) };
            return;
        }
    }
    for ((o, &b), &s) in out.iter_mut().zip(base.iter()).zip(sub.iter()) {
        *o = b + s * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_scaled_f32_avx512(out: &mut [f32], base: &[f32], sub: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let len = out.len();
    let op = out.as_mut_ptr();
    let bp = base.as_ptr();
    let sp = sub.as_ptr();
    let wv = _mm512_set1_ps(w);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            _mm512_storeu_ps(
                op.add(i),
                _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(bp.add(i))),
            );
            _mm512_storeu_ps(
                op.add(i + 16),
                _mm512_fmadd_ps(
                    wv,
                    _mm512_loadu_ps(sp.add(i + 16)),
                    _mm512_loadu_ps(bp.add(i + 16)),
                ),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            _mm512_storeu_ps(
                op.add(i),
                _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(bp.add(i))),
            );
        }
        i += 16;
    }
    while i < len {
        unsafe { *op.add(i) = w.mul_add(*sp.add(i), *bp.add(i)) };
        i += 1;
    }
}

/// Fused element-wise `dst[i] += a[i] * b[i]`.
#[inline]
pub fn mul_add_vec_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { mul_add_vec_f32_avx512(dst, a, b) };
            return;
        }
    }
    for ((d, &av), &bv) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d += av * bv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mul_add_vec_f32_avx512(dst: &mut [f32], a: &[f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            _mm512_storeu_ps(
                dp.add(i),
                _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i)),
                    _mm512_loadu_ps(bp.add(i)),
                    _mm512_loadu_ps(dp.add(i)),
                ),
            );
            _mm512_storeu_ps(
                dp.add(i + 16),
                _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 16)),
                    _mm512_loadu_ps(bp.add(i + 16)),
                    _mm512_loadu_ps(dp.add(i + 16)),
                ),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            _mm512_storeu_ps(
                dp.add(i),
                _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i)),
                    _mm512_loadu_ps(bp.add(i)),
                    _mm512_loadu_ps(dp.add(i)),
                ),
            );
        }
        i += 16;
    }
    while i < len {
        unsafe { *dp.add(i) = (*ap.add(i)).mul_add(*bp.add(i), *dp.add(i)) };
        i += 1;
    }
}

/// Sum of `max(0.0, dot(q[h], k))` over 4 indexer query heads.
#[inline]
pub fn indexer_score_4q(q_base: &[f32], hd: usize, k: &[f32]) -> f32 {
    debug_assert_eq!(q_base.len(), 4 * hd);
    debug_assert_eq!(k.len(), hd);
    #[cfg(target_arch = "x86_64")]
    {
        if hd >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            return unsafe { indexer_score_4q_avx512(q_base.as_ptr(), hd, k.as_ptr()) };
        }
    }
    let mut sum = 0.0_f32;
    for h in 0..4 {
        let dot: f32 = q_base[h * hd..(h + 1) * hd]
            .iter()
            .zip(k.iter())
            .map(|(&qv, &kv)| qv * kv)
            .sum();
        sum += dot.max(0.0);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn indexer_score_4q_avx512(q_ptr: *const f32, hd: usize, k_ptr: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= hd {
        unsafe {
            let kv = _mm512_loadu_ps(k_ptr.add(i));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(i)), kv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(hd + i)), kv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(2 * hd + i)), kv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(3 * hd + i)), kv, a3);
        }
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    while i < hd {
        let kv = unsafe { *k_ptr.add(i) };
        unsafe {
            s0 = (*q_ptr.add(i)).mul_add(kv, s0);
            s1 = (*q_ptr.add(hd + i)).mul_add(kv, s1);
            s2 = (*q_ptr.add(2 * hd + i)).mul_add(kv, s2);
            s3 = (*q_ptr.add(3 * hd + i)).mul_add(kv, s3);
        }
        i += 1;
    }
    s0.max(0.0) + s1.max(0.0) + s2.max(0.0) + s3.max(0.0)
}

/// Apply `out[d] *= sigmoid(gate[d])` in place without temporary buffers.
#[inline]
pub fn mul_sigmoid_in_place(out: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(out.len(), gate.len());
    #[cfg(target_arch = "x86_64")]
    {
        if out.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { mul_sigmoid_in_place_avx512(out, gate) };
            return;
        }
    }
    for (o, &g) in out.iter_mut().zip(gate.iter()) {
        *o *= sigmoid(g);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mul_sigmoid_in_place_avx512(out: &mut [f32], gate: &[f32]) {
    use std::arch::x86_64::*;
    let len = out.len();
    let op = out.as_mut_ptr();
    let gp = gate.as_ptr();
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let g0 = _mm512_loadu_ps(gp.add(i));
            let g1 = _mm512_loadu_ps(gp.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(g0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(g1, neg_zero));
            let s0 = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e0));
            let s1 = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e1));
            _mm512_storeu_ps(op.add(i), _mm512_mul_ps(_mm512_loadu_ps(op.add(i)), s0));
            _mm512_storeu_ps(
                op.add(i + 16),
                _mm512_mul_ps(_mm512_loadu_ps(op.add(i + 16)), s1),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let g = _mm512_loadu_ps(gp.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(g, neg_zero));
            let s = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e));
            _mm512_storeu_ps(op.add(i), _mm512_mul_ps(_mm512_loadu_ps(op.add(i)), s));
        }
        i += 16;
    }
    while i < len {
        unsafe { *op.add(i) *= sigmoid(*gp.add(i)) };
        i += 1;
    }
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

    #[cfg(target_arch = "x86_64")]
    if g >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime check above guarantees AVX-512F.
        unsafe { rmsnorm_one_centered_avx512(x, weight, g, eps, out) };
        return;
    }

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rmsnorm_one_centered_avx512(
    x: &[f32],
    weight: &[f32],
    g: usize,
    eps: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let inv_g = (g as f32).recip();
    for ((xc, wc), oc) in x
        .chunks_exact(g)
        .zip(weight.chunks_exact(g))
        .zip(out.chunks_exact_mut(g))
    {
        let xp = xc.as_ptr();
        let wp = wc.as_ptr();
        let op = oc.as_mut_ptr();
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= g {
            unsafe {
                let v0 = _mm512_loadu_ps(xp.add(i));
                let v1 = _mm512_loadu_ps(xp.add(i + 16));
                s0 = _mm512_fmadd_ps(v0, v0, s0);
                s1 = _mm512_fmadd_ps(v1, v1, s1);
            }
            i += 32;
        }
        if i + 16 <= g {
            unsafe {
                let v0 = _mm512_loadu_ps(xp.add(i));
                s0 = _mm512_fmadd_ps(v0, v0, s0);
            }
            i += 16;
        }
        let mut sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        while i < g {
            let v = unsafe { *xp.add(i) };
            sum_sq = v.mul_add(v, sum_sq);
            i += 1;
        }
        let inv_rms = (sum_sq * inv_g + eps).sqrt().recip();
        let inv_v = _mm512_set1_ps(inv_rms);
        let mut i = 0usize;
        while i + 32 <= g {
            unsafe {
                let x0 = _mm512_loadu_ps(xp.add(i));
                let w0 = _mm512_loadu_ps(wp.add(i));
                _mm512_storeu_ps(
                    op.add(i),
                    _mm512_mul_ps(_mm512_mul_ps(x0, inv_v), _mm512_add_ps(one, w0)),
                );
                let x1 = _mm512_loadu_ps(xp.add(i + 16));
                let w1 = _mm512_loadu_ps(wp.add(i + 16));
                _mm512_storeu_ps(
                    op.add(i + 16),
                    _mm512_mul_ps(_mm512_mul_ps(x1, inv_v), _mm512_add_ps(one, w1)),
                );
            }
            i += 32;
        }
        if i + 16 <= g {
            unsafe {
                let x0 = _mm512_loadu_ps(xp.add(i));
                let w0 = _mm512_loadu_ps(wp.add(i));
                _mm512_storeu_ps(
                    op.add(i),
                    _mm512_mul_ps(_mm512_mul_ps(x0, inv_v), _mm512_add_ps(one, w0)),
                );
            }
            i += 16;
        }
        while i < g {
            unsafe {
                *op.add(i) = (*xp.add(i) * inv_rms) * (1.0 + *wp.add(i));
            }
            i += 1;
        }
    }
}

/// Fused Hyper-Connection residual injection and 1-centered RMSNorm for one `[hidden]` stream:
/// `h_stream[i] += inj_w * sub_out[i]` (in-place) and
/// `norm_out[i] = (h_stream[i] * inv_rms) * (1.0 + norm_w[i])`.
/// Preserves the exact 2-accumulator AVX-512 FP32 reduction order of `rmsnorm_one_centered`
/// and exact FMA residual update of `axpy_f32` (`0.00000` bit-exact parity).
pub fn axpy_and_rmsnorm_one_centered_in_place(
    h_stream: &mut [f32],
    inj_w: f32,
    sub_out: &[f32],
    norm_w: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    let g = h_stream.len();
    assert_eq!(sub_out.len(), g);
    assert_eq!(norm_w.len(), g);
    assert_eq!(norm_out.len(), g);
    if g == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if g >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime check above guarantees AVX-512F and equal slice lengths >= 16.
        unsafe {
            axpy_and_rmsnorm_one_centered_in_place_avx512(
                h_stream, inj_w, sub_out, norm_w, eps, norm_out,
            );
        }
        return;
    }

    let mut sum_sq = 0.0_f32;
    for (h, &s) in h_stream.iter_mut().zip(sub_out.iter()) {
        let v = *h + inj_w * s;
        *h = v;
        sum_sq += v * v;
    }
    let inv_rms = (sum_sq / (g as f32) + eps).sqrt().recip();
    for i in 0..g {
        norm_out[i] = (h_stream[i] * inv_rms) * (1.0 + norm_w[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_and_rmsnorm_one_centered_in_place_avx512(
    h_stream: &mut [f32],
    inj_w: f32,
    sub_out: &[f32],
    norm_w: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let g = h_stream.len();
    let hp = h_stream.as_mut_ptr();
    let sp = sub_out.as_ptr();
    let wp = norm_w.as_ptr();
    let op = norm_out.as_mut_ptr();
    let wv = _mm512_set1_ps(inj_w);
    let one = _mm512_set1_ps(1.0);
    let inv_g = (g as f32).recip();

    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= g {
        unsafe {
            let v0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(hp.add(i)));
            let v1 = _mm512_fmadd_ps(
                wv,
                _mm512_loadu_ps(sp.add(i + 16)),
                _mm512_loadu_ps(hp.add(i + 16)),
            );
            _mm512_storeu_ps(hp.add(i), v0);
            _mm512_storeu_ps(hp.add(i + 16), v1);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
        }
        i += 32;
    }
    if i + 16 <= g {
        unsafe {
            let v0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(hp.add(i)));
            _mm512_storeu_ps(hp.add(i), v0);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
        }
        i += 16;
    }
    let mut sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    while i < g {
        unsafe {
            let v = inj_w.mul_add(*sp.add(i), *hp.add(i));
            *hp.add(i) = v;
            sum_sq = v.mul_add(v, sum_sq);
        }
        i += 1;
    }
    let inv_rms = (sum_sq * inv_g + eps).sqrt().recip();
    let inv_v = _mm512_set1_ps(inv_rms);
    let mut i = 0usize;
    while i + 32 <= g {
        unsafe {
            let x0 = _mm512_loadu_ps(hp.add(i));
            let w0 = _mm512_loadu_ps(wp.add(i));
            _mm512_storeu_ps(
                op.add(i),
                _mm512_mul_ps(_mm512_mul_ps(x0, inv_v), _mm512_add_ps(one, w0)),
            );
            let x1 = _mm512_loadu_ps(hp.add(i + 16));
            let w1 = _mm512_loadu_ps(wp.add(i + 16));
            _mm512_storeu_ps(
                op.add(i + 16),
                _mm512_mul_ps(_mm512_mul_ps(x1, inv_v), _mm512_add_ps(one, w1)),
            );
        }
        i += 32;
    }
    if i + 16 <= g {
        unsafe {
            let x0 = _mm512_loadu_ps(hp.add(i));
            let w0 = _mm512_loadu_ps(wp.add(i));
            _mm512_storeu_ps(
                op.add(i),
                _mm512_mul_ps(_mm512_mul_ps(x0, inv_v), _mm512_add_ps(one, w0)),
            );
        }
        i += 16;
    }
    while i < g {
        unsafe {
            *op.add(i) = (*hp.add(i) * inv_rms) * (1.0 + *wp.add(i));
        }
        i += 1;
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
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime check above guarantees AVX-512F.
        unsafe { rmsnorm_gated_in_place_avx512(x, gate, weight, eps, act) };
        return;
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rmsnorm_gated_in_place_avx512(
    x: &mut [f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    act: GateActivation,
) {
    use std::arch::x86_64::*;
    let len = x.len();
    let xp = x.as_mut_ptr();
    let gp = gate.as_ptr();
    let wp = weight.as_ptr();
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(xp.add(i));
            let v1 = _mm512_loadu_ps(xp.add(i + 16));
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(xp.add(i));
            s0 = _mm512_fmadd_ps(v0, v0, s0);
        }
        i += 16;
    }
    let mut sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    while i < len {
        let v = unsafe { *xp.add(i) };
        sum_sq = v.mul_add(v, sum_sq);
        i += 1;
    }
    let inv_rms = (sum_sq / (len as f32) + eps).sqrt().recip();
    let inv_v = _mm512_set1_ps(inv_rms);
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let is_silu = matches!(act, GateActivation::Silu);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let x0 = _mm512_loadu_ps(xp.add(i));
            let x1 = _mm512_loadu_ps(xp.add(i + 16));
            let w0 = _mm512_loadu_ps(wp.add(i));
            let w1 = _mm512_loadu_ps(wp.add(i + 16));
            let g0 = _mm512_loadu_ps(gp.add(i));
            let g1 = _mm512_loadu_ps(gp.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(g0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(g1, neg_zero));
            let d0 = _mm512_add_ps(one, e0);
            let d1 = _mm512_add_ps(one, e1);
            let a0 = if is_silu {
                div_nr_f32x16_avx512(g0, d0)
            } else {
                rcp_nr_f32x16_avx512(d0)
            };
            let a1 = if is_silu {
                div_nr_f32x16_avx512(g1, d1)
            } else {
                rcp_nr_f32x16_avx512(d1)
            };
            let r0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x0, inv_v), w0), a0);
            let r1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x1, inv_v), w1), a1);
            _mm512_storeu_ps(xp.add(i), r0);
            _mm512_storeu_ps(xp.add(i + 16), r1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let xv = _mm512_loadu_ps(xp.add(i));
            let wv = _mm512_loadu_ps(wp.add(i));
            let gv = _mm512_loadu_ps(gp.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(gv, neg_zero));
            let d = _mm512_add_ps(one, e);
            let g_act = if is_silu {
                div_nr_f32x16_avx512(gv, d)
            } else {
                rcp_nr_f32x16_avx512(d)
            };
            let res = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(xv, inv_v), wv), g_act);
            _mm512_storeu_ps(xp.add(i), res);
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let gv = *gp.add(i);
            let g_act = if is_silu { silu(gv) } else { sigmoid(gv) };
            *xp.add(i) = (*xp.add(i) * inv_rms) * *wp.add(i) * g_act;
        }
        i += 1;
    }
}

/// L2 normalization in place: `x /= sqrt(sum(x^2) + eps)`.
#[inline]
pub fn l2norm_in_place(x: &mut [f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime check above guarantees AVX-512F.
        unsafe { l2norm_in_place_avx512(x, eps) };
        return;
    }
    let sum_sq = x.iter().map(|&v| v * v).sum::<f32>();
    let inv = (sum_sq + eps).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2norm_in_place_avx512(x: &mut [f32], eps: f32) {
    use std::arch::x86_64::*;
    let len = x.len();
    let xp = x.as_mut_ptr();
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(xp.add(i));
            let v1 = _mm512_loadu_ps(xp.add(i + 16));
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(xp.add(i));
            s0 = _mm512_fmadd_ps(v0, v0, s0);
        }
        i += 16;
    }
    let mut sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    while i < len {
        let v = unsafe { *xp.add(i) };
        sum_sq = v.mul_add(v, sum_sq);
        i += 1;
    }
    let inv = (sum_sq + eps).sqrt().recip();
    let inv_v = _mm512_set1_ps(inv);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            _mm512_storeu_ps(xp.add(i), _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), inv_v));
        }
        i += 16;
    }
    while i < len {
        unsafe { *xp.add(i) *= inv };
        i += 1;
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

/// Pipelined exact-rounded reciprocal `1.0 / d` via `vrcp14ps` + FMA Newton-Raphson.
/// Caller guarantees `d` is finite and `>= 1.0` (e.g., `1.0 + exp(...)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn rcp_nr_f32x16_avx512(d: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let y0 = _mm512_rcp14_ps(d);
    let r0 = _mm512_fnmadd_ps(d, y0, one);
    let y1 = _mm512_fmadd_ps(y0, r0, y0);
    // Second residual refinement guarantees exact IEEE-754 nearest rounding.
    let r1 = _mm512_fnmadd_ps(d, y1, one);
    _mm512_fmadd_ps(y1, r1, y1)
}

/// Pipelined exact-rounded quotient `num / d` via `vrcp14ps` + Markstein FMA refinement.
/// Matches IEEE-754 `_mm512_div_ps(num, d)` to `<= 0.5 ULP` while staying fully pipelined.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn div_nr_f32x16_avx512(
    num: std::arch::x86_64::__m512,
    d: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let y0 = _mm512_rcp14_ps(d);
    let r0 = _mm512_fnmadd_ps(d, y0, one);
    let y1 = _mm512_fmadd_ps(y0, r0, y0);
    let q0 = _mm512_mul_ps(num, y1);
    let rem = _mm512_fnmadd_ps(q0, d, num);
    _mm512_fmadd_ps(rem, y1, q0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn exp_f32x16_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(0.693_359_4);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4);

    let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, x));

    let c6 = _mm512_set1_ps(1.0 / 720.0);
    let c5 = _mm512_set1_ps(1.0 / 120.0);
    let c4 = _mm512_set1_ps(1.0 / 24.0);
    let c3 = _mm512_set1_ps(1.0 / 6.0);
    let c2 = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);

    let mut p = _mm512_fmadd_ps(c6, r, c5);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);

    _mm512_scalef_ps(p, k)
}

/// Apply `sigmoid` element-wise in place (AVX-512F vectorized when available).
#[inline]
pub fn sigmoid_slice_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { sigmoid_slice_in_place_avx512(x) };
            return;
        }
    }
    for v in x.iter_mut() {
        *v = sigmoid(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sigmoid_slice_in_place_avx512(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let ptr = x.as_mut_ptr();
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(ptr.add(i));
            let v1 = _mm512_loadu_ps(ptr.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(v0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(v1, neg_zero));
            _mm512_storeu_ps(ptr.add(i), rcp_nr_f32x16_avx512(_mm512_add_ps(one, e0)));
            _mm512_storeu_ps(ptr.add(i + 16), rcp_nr_f32x16_avx512(_mm512_add_ps(one, e1)));
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(v, neg_zero));
            _mm512_storeu_ps(ptr.add(i), rcp_nr_f32x16_avx512(_mm512_add_ps(one, e)));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let p = ptr.add(i);
            *p = sigmoid(*p);
        }
        i += 1;
    }
}

/// Apply `silu` element-wise in place (AVX-512F vectorized when available).
#[inline]
pub fn silu_slice_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { silu_slice_in_place_avx512(x) };
            return;
        }
    }
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// Apply `silu` to one 16-lane AVX-512 vector (exact match to `silu_slice_in_place_avx512`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn silu_f32x16_avx512(
    v: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let neg_v = _mm512_castsi512_ps(_mm512_xor_epi32(
        _mm512_castps_si512(v),
        _mm512_set1_epi32(i32::MIN),
    ));
    unsafe {
        let e = exp_f32x16_avx512(neg_v);
        div_nr_f32x16_avx512(v, _mm512_add_ps(one, e))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn silu_slice_in_place_avx512(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let ptr = x.as_mut_ptr();
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_loadu_ps(ptr.add(i));
            let v1 = _mm512_loadu_ps(ptr.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(v0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(v1, neg_zero));
            _mm512_storeu_ps(ptr.add(i), div_nr_f32x16_avx512(v0, _mm512_add_ps(one, e0)));
            _mm512_storeu_ps(
                ptr.add(i + 16),
                div_nr_f32x16_avx512(v1, _mm512_add_ps(one, e1)),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(v, neg_zero));
            _mm512_storeu_ps(ptr.add(i), div_nr_f32x16_avx512(v, _mm512_add_ps(one, e)));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let p = ptr.add(i);
            *p = silu(*p);
        }
        i += 1;
    }
}

/// Apply `x[i] = silu(x[i] * scale)` element-wise in place (bit-exact with `* scale` + `silu_slice_in_place`).
#[inline]
pub fn scale_silu_slice_in_place(x: &mut [f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { scale_silu_slice_in_place_avx512(x, scale) };
            return;
        }
    }
    for v in x.iter_mut() {
        *v = silu(*v * scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_silu_slice_in_place_avx512(x: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let len = x.len();
    let ptr = x.as_mut_ptr();
    let scale_v = _mm512_set1_ps(scale);
    let one = _mm512_set1_ps(1.0);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let v0 = _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), scale_v);
            let v1 = _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 16)), scale_v);
            let e0 = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(v0),
                sign_mask,
            )));
            let e1 = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(v1),
                sign_mask,
            )));
            _mm512_storeu_ps(ptr.add(i), div_nr_f32x16_avx512(v0, _mm512_add_ps(one, e0)));
            _mm512_storeu_ps(
                ptr.add(i + 16),
                div_nr_f32x16_avx512(v1, _mm512_add_ps(one, e1)),
            );
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let v = _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), scale_v);
            let e = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(v),
                sign_mask,
            )));
            _mm512_storeu_ps(ptr.add(i), div_nr_f32x16_avx512(v, _mm512_add_ps(one, e)));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let p = ptr.add(i);
            *p = silu(*p * scale);
        }
        i += 1;
    }
}

/// Fused HC up epilogue: `dst[i] += sigmoid(u[i]) * x[i]` (bit-exact with `sigmoid_slice_in_place` + `mul_add_vec_f32`).
#[inline]
pub fn sigmoid_mul_add_f32(dst: &mut [f32], u: &[f32], x: &[f32]) {
    assert_eq!(dst.len(), u.len());
    assert_eq!(dst.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { sigmoid_mul_add_f32_avx512(dst, u, x, None) };
            return;
        }
    }
    for ((d, &uv), &xv) in dst.iter_mut().zip(u.iter()).zip(x.iter()) {
        *d += sigmoid(uv) * xv;
    }
}

/// Final-stream fused HC up epilogue: `dst[i] = (dst[i] + sigmoid(u[i]) * x[i]) * scale`
/// (bit-exact with `sigmoid_slice_in_place` + `mul_add_vec_f32` + `* scale`).
#[inline]
pub fn sigmoid_mul_add_scale_f32(dst: &mut [f32], u: &[f32], x: &[f32], scale: f32) {
    assert_eq!(dst.len(), u.len());
    assert_eq!(dst.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { sigmoid_mul_add_f32_avx512(dst, u, x, Some(scale)) };
            return;
        }
    }
    for ((d, &uv), &xv) in dst.iter_mut().zip(u.iter()).zip(x.iter()) {
        *d = (*d + sigmoid(uv) * xv) * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sigmoid_mul_add_f32_avx512(
    dst: &mut [f32],
    u: &[f32],
    x: &[f32],
    scale: Option<f32>,
) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let up = u.as_ptr();
    let xp = x.as_ptr();
    let one = _mm512_set1_ps(1.0);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let scale_v = scale.map(|s| _mm512_set1_ps(s));
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let u0 = _mm512_loadu_ps(up.add(i));
            let u1 = _mm512_loadu_ps(up.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(u0),
                sign_mask,
            )));
            let e1 = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(u1),
                sign_mask,
            )));
            let s0 = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e0));
            let s1 = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e1));
            let mut r0 = _mm512_fmadd_ps(s0, _mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(dp.add(i)));
            let mut r1 = _mm512_fmadd_ps(
                s1,
                _mm512_loadu_ps(xp.add(i + 16)),
                _mm512_loadu_ps(dp.add(i + 16)),
            );
            if let Some(sv) = scale_v {
                r0 = _mm512_mul_ps(r0, sv);
                r1 = _mm512_mul_ps(r1, sv);
            }
            _mm512_storeu_ps(dp.add(i), r0);
            _mm512_storeu_ps(dp.add(i + 16), r1);
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let u0 = _mm512_loadu_ps(up.add(i));
            let e0 = exp_f32x16_avx512(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(u0),
                sign_mask,
            )));
            let s0 = rcp_nr_f32x16_avx512(_mm512_add_ps(one, e0));
            let mut r0 = _mm512_fmadd_ps(s0, _mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(dp.add(i)));
            if let Some(sv) = scale_v {
                r0 = _mm512_mul_ps(r0, sv);
            }
            _mm512_storeu_ps(dp.add(i), r0);
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let mut r = sigmoid(*up.add(i)).mul_add(*xp.add(i), *dp.add(i));
            if let Some(s) = scale {
                r *= s;
            }
            *dp.add(i) = r;
        }
        i += 1;
    }
}

/// Compute `out[i] = silu(gate[i]) * up[i]` element-wise (AVX-512F vectorized when available).
#[inline]
pub fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if gate.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { swiglu_slice_avx512(gate, up, out) };
            return;
        }
    }
    for ((o, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *o = silu(g) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn swiglu_slice_avx512(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let g0 = _mm512_loadu_ps(g_ptr.add(i));
            let g1 = _mm512_loadu_ps(g_ptr.add(i + 16));
            let u0 = _mm512_loadu_ps(u_ptr.add(i));
            let u1 = _mm512_loadu_ps(u_ptr.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(g0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(g1, neg_zero));
            let s0 = div_nr_f32x16_avx512(g0, _mm512_add_ps(one, e0));
            let s1 = div_nr_f32x16_avx512(g1, _mm512_add_ps(one, e1));
            _mm512_storeu_ps(o_ptr.add(i), _mm512_mul_ps(s0, u0));
            _mm512_storeu_ps(o_ptr.add(i + 16), _mm512_mul_ps(s1, u1));
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let g = _mm512_loadu_ps(g_ptr.add(i));
            let u = _mm512_loadu_ps(u_ptr.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(g, neg_zero));
            let s = div_nr_f32x16_avx512(g, _mm512_add_ps(one, e));
            _mm512_storeu_ps(o_ptr.add(i), _mm512_mul_ps(s, u));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            *o_ptr.add(i) = silu(*g_ptr.add(i)) * *u_ptr.add(i);
        }
        i += 1;
    }
}

/// Compute `gate[i] = silu(gate[i]) * up[i]` element-wise in place (AVX-512F vectorized when available).
#[inline]
pub fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if gate.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { swiglu_in_place_avx512(gate, up) };
            return;
        }
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn swiglu_in_place_avx512(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let g_ptr = gate.as_mut_ptr();
    let u_ptr = up.as_ptr();
    let one = _mm512_set1_ps(1.0);
    let neg_zero = _mm512_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let g0 = _mm512_loadu_ps(g_ptr.add(i));
            let g1 = _mm512_loadu_ps(g_ptr.add(i + 16));
            let u0 = _mm512_loadu_ps(u_ptr.add(i));
            let u1 = _mm512_loadu_ps(u_ptr.add(i + 16));
            let e0 = exp_f32x16_avx512(_mm512_xor_ps(g0, neg_zero));
            let e1 = exp_f32x16_avx512(_mm512_xor_ps(g1, neg_zero));
            let s0 = div_nr_f32x16_avx512(g0, _mm512_add_ps(one, e0));
            let s1 = div_nr_f32x16_avx512(g1, _mm512_add_ps(one, e1));
            _mm512_storeu_ps(g_ptr.add(i), _mm512_mul_ps(s0, u0));
            _mm512_storeu_ps(g_ptr.add(i + 16), _mm512_mul_ps(s1, u1));
        }
        i += 32;
    }
    if i + 16 <= len {
        unsafe {
            let g = _mm512_loadu_ps(g_ptr.add(i));
            let u = _mm512_loadu_ps(u_ptr.add(i));
            let e = exp_f32x16_avx512(_mm512_xor_ps(g, neg_zero));
            let s = div_nr_f32x16_avx512(g, _mm512_add_ps(one, e));
            _mm512_storeu_ps(g_ptr.add(i), _mm512_mul_ps(s, u));
        }
        i += 16;
    }
    while i < len {
        unsafe {
            let p = g_ptr.add(i);
            *p = silu(*p) * *u_ptr.add(i);
        }
        i += 1;
    }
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
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime check above guarantees AVX-512F.
        unsafe { softmax_in_place_avx512(x) };
        return;
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn softmax_in_place_avx512(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let ptr = x.as_mut_ptr();
    let mut mv = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe { mv = _mm512_max_ps(mv, _mm512_loadu_ps(ptr.add(i))) };
        i += 16;
    }
    let mut max_val = _mm512_reduce_max_ps(mv);
    while i < len {
        max_val = max_val.max(unsafe { *ptr.add(i) });
        i += 1;
    }
    let max_v = _mm512_set1_ps(max_val);
    let mut sum_v = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let e = exp_f32x16_avx512(_mm512_sub_ps(_mm512_loadu_ps(ptr.add(i)), max_v));
            _mm512_storeu_ps(ptr.add(i), e);
            sum_v = _mm512_add_ps(sum_v, e);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(sum_v);
    while i < len {
        unsafe {
            let e = (*ptr.add(i) - max_val).exp();
            *ptr.add(i) = e;
            sum += e;
        }
        i += 1;
    }
    let inv = sum.recip();
    let inv_v = _mm512_set1_ps(inv);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe { _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), inv_v)) };
        i += 16;
    }
    while i < len {
        unsafe { *ptr.add(i) *= inv };
        i += 1;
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

    #[test]
    fn axpy_bf16_f32_matches_scalar() {
        for &len in &[1usize, 7, 15, 16, 17, 37] {
            let init_out: Vec<f32> = (0..len).map(|i| (i as f32) * 0.125 - 1.5).collect();
            let mut row_bytes = Vec::with_capacity(len * 2);
            for i in 0..len {
                let w = ((i as f32) - (len as f32) * 0.5) * 0.3;
                row_bytes.extend_from_slice(&f32_to_bf16(w).to_le_bytes());
            }
            for &weight in &[0.75_f32, -1.25_f32] {
                let mut got = init_out.clone();
                let mut expected = init_out.clone();
                axpy_bf16_f32(&mut got, weight, &row_bytes);
                axpy_bf16_f32_scalar(&mut expected, weight, &row_bytes);
                for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-5,
                        "len={len} weight={weight} i={i}: got={g} expected={e}"
                    );
                }
            }
        }
    }

    #[test]
    fn f32_slice_to_f16_matches_scalar() {
        let vals = [
            0.0_f32, -0.0, 1.0, -1.0, 0.125, std::f32::consts::PI, -42.75, 1e-6, -1e-6, 1e-5, 5e-8,
            -5e-8, 65504.0, -65504.0, 70000.0, -90000.0, 1234.5, -0.00024414063, 7.5,
        ];
        for &len in &[1usize, 7, 15, 16, 17, 19] {
            let src = &vals[..len];
            let mut got = vec![0u16; len];
            f32_slice_to_f16(src, &mut got);
            for (i, (&s, &g)) in src.iter().zip(got.iter()).enumerate() {
                let e = f32_to_f16(s);
                assert_eq!(g, e, "len={len} i={i} src={s}: got={g:#06x} expected={e:#06x}");
            }
        }
    }

    #[test]
    fn dot_and_axpy_f16_f32_match_scalar() {
        for &len in &[1usize, 7, 16, 32, 64, 256] {
            let q: Vec<f32> = (0..len).map(|i| ((i as f32) - (len as f32) * 0.5) * 0.03).collect();
            let k_f16: Vec<u16> = (0..len).map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.11)).collect();
            let expected_dot: f32 = q.iter().zip(&k_f16).map(|(&qv, &kv)| qv * f16_to_f32(kv)).sum();
            let got_dot = dot_f16_f32(&q, &k_f16);
            assert!((got_dot - expected_dot).abs() < 1e-4, "len={len}: got={got_dot} expected={expected_dot}");

            let mut got_axpy = q.clone();
            let mut exp_axpy = q.clone();
            let w = -0.37_f32;
            axpy_f16_f32(&mut got_axpy, w, &k_f16);
            for (o, &v) in exp_axpy.iter_mut().zip(&k_f16) {
                *o += w * f16_to_f32(v);
            }
            for (i, (&g, &e)) in got_axpy.iter().zip(&exp_axpy).enumerate() {
                assert!((g - e).abs() < 1e-5, "len={len} i={i}: got={g} expected={e}");
            }
        }
    }

    #[test]
    fn simd_sigmoid_silu_swiglu_match_scalar() {
        let mut input: Vec<f32> = (0..67).map(|i| -20.0 + (i as f32) * (40.0 / 66.0)).collect();
        input.extend_from_slice(&[-100.0, -87.0, 0.0, 88.0, 100.0]);
        let up: Vec<f32> = input.iter().enumerate().map(|(i, _)| (i as f32) * 0.05 - 1.5).collect();

        let mut got_sig = input.clone();
        sigmoid_slice_in_place(&mut got_sig);
        for (i, (&x, &g)) in input.iter().zip(&got_sig).enumerate() {
            let e = sigmoid(x);
            assert!((g - e).abs() < 1e-6, "sigmoid i={i} x={x}: got={g} expected={e}");
        }

        let mut got_silu = input.clone();
        silu_slice_in_place(&mut got_silu);
        for (i, (&x, &g)) in input.iter().zip(&got_silu).enumerate() {
            let e = silu(x);
            assert!((g - e).abs() < 1e-6, "silu i={i} x={x}: got={g} expected={e}");
        }

        let mut got_sw = vec![0.0_f32; input.len()];
        swiglu_slice(&input, &up, &mut got_sw);
        for (i, ((&x, &u), &g)) in input.iter().zip(&up).zip(&got_sw).enumerate() {
            let e = silu(x) * u;
            assert!((g - e).abs() < 1e-6, "swiglu i={i} x={x} u={u}: got={g} expected={e}");
        }

        let mut got_sw_ip = input.clone();
        swiglu_in_place(&mut got_sw_ip, &up);
        assert_eq!(got_sw_ip, got_sw);
    }

    #[test]
    fn fast_activations_rcp_nr_and_scalef_match_scalar() {
        for &len in &[1usize, 15, 16, 17, 31, 32, 33, 47, 48, 49, 67, 131] {
            let x: Vec<f32> = (0..len)
                .map(|i| {
                    if i == 0 {
                        -100.0
                    } else if i == len - 1 && len > 1 {
                        100.0
                    } else {
                        -18.0 + (i as f32) * (36.0 / (len.max(2) as f32))
                    }
                })
                .collect();
            let u: Vec<f32> = (0..len)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.13)
                .collect();
            let w: Vec<f32> = (0..len)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.09)
                .collect();

            let mut got_sig = x.clone();
            sigmoid_slice_in_place(&mut got_sig);
            for (i, (&xv, &g)) in x.iter().zip(&got_sig).enumerate() {
                let e = sigmoid(xv);
                assert!((g - e).abs() < 1e-6, "sigmoid len={len} i={i} x={xv}: {g} vs {e}");
            }

            let mut got_silu = x.clone();
            silu_slice_in_place(&mut got_silu);
            for (i, (&xv, &g)) in x.iter().zip(&got_silu).enumerate() {
                let e = silu(xv);
                assert!((g - e).abs() < 1e-5, "silu len={len} i={i} x={xv}: {g} vs {e}");
            }

            let mut got_sw = vec![0.0_f32; len];
            swiglu_slice(&x, &u, &mut got_sw);
            let mut got_sw_ip = x.clone();
            swiglu_in_place(&mut got_sw_ip, &u);
            assert_eq!(got_sw, got_sw_ip);
            for (i, ((&xv, &uv), &g)) in x.iter().zip(&u).zip(&got_sw).enumerate() {
                let e = silu(xv) * uv;
                assert!((g - e).abs() < 1e-5, "swiglu len={len} i={i}: {g} vs {e}");
            }

            let mut got_ms = u.clone();
            mul_sigmoid_in_place(&mut got_ms, &x);
            for (i, ((&uv, &xv), &g)) in u.iter().zip(&x).zip(&got_ms).enumerate() {
                let e = uv * sigmoid(xv);
                assert!((g - e).abs() < 1e-5, "mul_sigmoid len={len} i={i}: {g} vs {e}");
            }

            let msq = u.iter().map(|v| v * v).sum::<f32>() / (len as f32);
            let inv = (msq + 1e-6).sqrt().recip();
            for act in [GateActivation::Sigmoid, GateActivation::Silu] {
                let mut got_rn = u.clone();
                rmsnorm_gated_in_place(&mut got_rn, &x, &w, 1e-6, act);
                for i in 0..len {
                    let ga = match act {
                        GateActivation::Sigmoid => sigmoid(x[i]),
                        GateActivation::Silu => silu(x[i]),
                    };
                    let e = (u[i] * inv) * w[i] * ga;
                    assert!(
                        (got_rn[i] - e).abs() < 1e-5,
                        "rmsnorm_gated {act:?} len={len} i={i}: {} vs {e}",
                        got_rn[i]
                    );
                }
            }
        }
    }

    #[test]
    fn wave_c_simd_helpers_match_scalar() {
        let hd = 35usize;
        let q: Vec<f32> = (0..8 * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let k_f16: Vec<u16> = (0..hd).map(|i| f32_to_f16(((i % 17) as f32 - 8.0) * 0.1)).collect();
        let mut got_dots = [0.0_f32; 8];
        dot_f16_f32_8q(&q, hd, &k_f16, &mut got_dots);
        for (g, &got) in got_dots.iter().enumerate() {
            let exp = dot_f16_f32(&q[g * hd..(g + 1) * hd], &k_f16);
            assert!((got - exp).abs() < 1e-4, "g={g}: {got} != {exp}");
        }

        let weights = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
        let mut got_out = q.clone();
        let mut exp_out = q.clone();
        axpy_f16_f32_8q(&mut got_out, hd, &weights, &k_f16);
        for (g, &w) in weights.iter().enumerate() {
            axpy_f16_f32(&mut exp_out[g * hd..(g + 1) * hd], w, &k_f16);
        }
        for (i, (&g, &e)) in got_out.iter().zip(&exp_out).enumerate() {
            assert!((g - e).abs() < 1e-5, "axpy8 i={i}: {g} != {e}");
        }

        let mut x = q[..67].to_vec();
        let w: Vec<f32> = (0..67).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let gate: Vec<f32> = (0..67).map(|i| ((i % 13) as f32 - 6.0) * 0.3).collect();
        let mut norm_out = vec![0.0_f32; 67];
        rmsnorm_one_centered(&x, &w, None, 1e-6, &mut norm_out);
        let msq: f32 = x.iter().map(|v| v * v).sum::<f32>() / 67.0;
        let inv = (msq + 1e-6).sqrt().recip();
        for i in 0..67 {
            let exp = (x[i] * inv) * (1.0 + w[i]);
            assert!((norm_out[i] - exp).abs() < 1e-5);
        }

        let mut gx = x.clone();
        rmsnorm_gated_in_place(&mut gx, &gate, &w, 1e-6, GateActivation::Silu);
        for i in 0..67 {
            let exp = (x[i] * inv) * w[i] * silu(gate[i]);
            assert!((gx[i] - exp).abs() < 1e-5);
        }

        let mut sm = gate.clone();
        softmax_in_place(&mut sm);
        let max_v = gate.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = gate.iter().map(|v| (v - max_v).exp()).collect();
        let s: f32 = exps.iter().sum();
        for i in 0..67 {
            assert!((sm[i] - exps[i] / s).abs() < 1e-5);
        }

        l2norm_in_place(&mut x, 1e-6);
        let ssq: f32 = q[..67].iter().map(|v| v * v).sum();
        let linv = (ssq + 1e-6).sqrt().recip();
        assert!((x[10] - q[10] * linv).abs() < 1e-5);

        let iq_score = indexer_score_4q(&q[..4 * hd], hd, &q[4 * hd..5 * hd]);
        let mut exp_iq = 0.0_f32;
        for h in 0..4 {
            let d: f32 = q[h * hd..(h + 1) * hd]
                .iter()
                .zip(&q[4 * hd..5 * hd])
                .map(|(&a, &b)| a * b)
                .sum();
            exp_iq += d.max(0.0);
        }
        assert!((iq_score - exp_iq).abs() < 1e-4);

        let mut ms = gate.clone();
        mul_sigmoid_in_place(&mut ms, &w);
        for i in 0..67 {
            assert!((ms[i] - gate[i] * sigmoid(w[i])).abs() < 1e-5);
        }

        let mut dst = vec![1.0_f32; 67];
        axpy_f32(&mut dst, -0.5, &w);
        mul_add_vec_f32(&mut dst, &gate, &w);
        let mut out_sc = vec![0.0_f32; 67];
        add_scaled_f32(&mut out_sc, &dst, &w, 2.0);
        for i in 0..67 {
            let exp = (1.0 - 0.5 * w[i] + gate[i] * w[i]) + 2.0 * w[i];
            assert!((out_sc[i] - exp).abs() < 1e-5);
        }
    }

    #[test]
    fn qsa_block_8q_kernels_match_scalar() {
        const HD: usize = 256;
        const N_KV: usize = 2;
        const KV_OUT: usize = N_KV * HD;
        const T_KV: usize = 37;
        let sel: Vec<usize> = (0..T_KV).filter(|i| i % 2 == 0 || *i > 20).collect();
        let sl = sel.len();
        let mut k_cache = vec![0u16; T_KV * KV_OUT];
        let mut v_cache = vec![0u16; T_KV * KV_OUT];
        for (i, (kc, vc)) in k_cache.iter_mut().zip(v_cache.iter_mut()).enumerate() {
            *kc = f32_to_f16(((i % 29) as f32 - 14.0) * 0.05);
            *vc = f32_to_f16(((i % 31) as f32 - 15.0) * 0.04);
        }
        for &m_q in &[1usize, 4, 8] {
            let q_stride = 16 * HD;
            let mut q_buf = vec![0.0_f32; m_q * q_stride];
            for (i, v) in q_buf.iter_mut().enumerate() {
                *v = ((i % 23) as f32 - 11.0) * 0.07;
            }
            let scale = (HD as f32).sqrt().recip();
            let kvh = 1usize;
            let mut scores_got = vec![0.0_f32; m_q * 8 * sl];
            qsa_dot_8q_block(
                &q_buf[kvh * 8 * HD..],
                q_stride,
                m_q,
                &k_cache,
                KV_OUT,
                kvh,
                &sel,
                scale,
                &mut scores_got,
                sl,
            );
            for m in 0..m_q {
                for g in 0..8 {
                    let q_off = m * q_stride + (kvh * 8 + g) * HD;
                    let q_vec = &q_buf[q_off..q_off + HD];
                    for (idx, &kt) in sel.iter().enumerate() {
                        let k_vec = &k_cache[kt * KV_OUT + kvh * HD..kt * KV_OUT + (kvh + 1) * HD];
                        let exp = dot_f16_f32(q_vec, k_vec) * scale;
                        let got = scores_got[(m * 8 + g) * sl + idx];
                        assert!((got - exp).abs() < 1e-4, "dot m_q={m_q} m={m} g={g} idx={idx}: {got} vs {exp}");
                    }
                }
            }

            // Force exact-zero weights across an entire block and individual heads.
            let mut w_buf = scores_got.clone();
            for m in 0..m_q {
                for g in 0..8 {
                    for (idx, val) in w_buf[(m * 8 + g) * sl..(m * 8 + g + 1) * sl]
                        .iter_mut()
                        .enumerate()
                    {
                        if idx < 16 || idx % 5 == 0 {
                            *val = 0.0;
                        }
                    }
                    softmax_in_place(&mut w_buf[(m * 8 + g) * sl..(m * 8 + g + 1) * sl]);
                    for (idx, val) in w_buf[(m * 8 + g) * sl..(m * 8 + g + 1) * sl]
                        .iter_mut()
                        .enumerate()
                    {
                        if idx < 16 {
                            *val = 0.0;
                        }
                    }
                }
            }
            let out_stride = 16 * HD;
            let mut out_got = vec![123.0_f32; m_q * out_stride];
            qsa_v_accum_8q_block(
                &mut out_got[kvh * 8 * HD..],
                out_stride,
                m_q,
                &w_buf,
                sl,
                &v_cache,
                KV_OUT,
                kvh,
                &sel,
            );
            for m in 0..m_q {
                for g in 0..8 {
                    let mut exp_h = vec![0.0_f32; HD];
                    for (idx, &kt) in sel.iter().enumerate() {
                        let w = w_buf[(m * 8 + g) * sl + idx];
                        let v_vec = &v_cache[kt * KV_OUT + kvh * HD..kt * KV_OUT + (kvh + 1) * HD];
                        axpy_f16_f32(&mut exp_h, w, v_vec);
                    }
                    let got_h = &out_got[m * out_stride + (kvh * 8 + g) * HD..][..HD];
                    for (d, (&g_v, &e_v)) in got_h.iter().zip(&exp_h).enumerate() {
                        assert!((g_v - e_v).abs() < 1e-4, "v_accum m_q={m_q} m={m} g={g} d={d}: {g_v} vs {e_v}");
                    }
                }
            }
        }
    }

    #[test]
    fn fused_hc_ops_match_unfused_bit_exact() {
        let mut seed = 0x11_cafe_f00d_u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((seed >> 40) as i32) - (1 << 23);
            (bits as f32) / ((1 << 23) as f32)
        };
        for &len in &[1usize, 7, 15, 16, 17, 32, 48, 63, 64, 128, 256] {
            let h_init: Vec<f32> = (0..len).map(|_| next() * 2.0).collect();
            let sub: Vec<f32> = (0..len).map(|_| next() * 0.5).collect();
            let norm_w: Vec<f32> = (0..len).map(|_| next() * 0.3).collect();
            let inj_w = 1.375_f32;
            let eps = 1e-6_f32;

            // 1. axpy_and_rmsnorm_one_centered_in_place vs axpy_f32 + rmsnorm_one_centered
            let mut h_ref = h_init.clone();
            let mut n_ref = vec![0.0_f32; len];
            axpy_f32(&mut h_ref, inj_w, &sub);
            rmsnorm_one_centered(&h_ref, &norm_w, None, eps, &mut n_ref);

            let mut h_got = h_init.clone();
            let mut n_got = vec![0.0_f32; len];
            axpy_and_rmsnorm_one_centered_in_place(&mut h_got, inj_w, &sub, &norm_w, eps, &mut n_got);
            assert_eq!(h_ref, h_got, "fused axpy+rmsnorm h mismatch len={len}");
            assert_eq!(n_ref, n_got, "fused axpy+rmsnorm norm mismatch len={len}");

            // 2. scale_silu_slice_in_place vs * scale + silu_slice_in_place
            let mut s_ref = h_init.clone();
            for v in &mut s_ref {
                *v *= 0.25;
            }
            silu_slice_in_place(&mut s_ref);
            let mut s_got = h_init.clone();
            scale_silu_slice_in_place(&mut s_got, 0.25);
            assert_eq!(s_ref, s_got, "scale_silu mismatch len={len}");

            // 3. sigmoid_mul_add_f32 + sigmoid_mul_add_scale_f32 vs sigmoid + mul_add_vec_f32 + * scale
            let mut u_sig = sub.clone();
            sigmoid_slice_in_place(&mut u_sig);
            let mut m_ref = norm_w.clone();
            mul_add_vec_f32(&mut m_ref, &u_sig, &h_init);
            let mut m_got = norm_w.clone();
            sigmoid_mul_add_f32(&mut m_got, &sub, &h_init);
            assert_eq!(m_ref, m_got, "sigmoid_mul_add mismatch len={len}");

            for v in &mut m_ref {
                *v *= 0.25;
            }
            let mut ms_got = norm_w.clone();
            sigmoid_mul_add_scale_f32(&mut ms_got, &sub, &h_init, 0.25);
            assert_eq!(m_ref, ms_got, "sigmoid_mul_add_scale mismatch len={len}");
        }
    }
}
