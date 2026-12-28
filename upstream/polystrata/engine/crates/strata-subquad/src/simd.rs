//! Hardware-agnostic SIMD kernels (`x86_64` AVX2+FMA+F16C, `aarch64` NEON, and portable pure-Rust fallback):
//! - IEEE-754 FP16 <-> FP32 conversion
//! - SplitMix64 Rademacher sign generation & zero-padded power-of-two Fast Walsh-Hadamard Transform (FWHT)
//! - WHT-INT4 & symmetric INT8 quantization, dot products, and value AXPY for arbitrary (even, odd, non-power-of-two) dimensions
//! - Prototype + bounding-box envelope upper-bound page/cluster scoring
//! - Exact FP32 online LSE merge

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let odd_bit = (m >> shift) & 1;
        let rounded = (m + half_bit - 1 + odd_bit) >> shift;
        return sign | (rounded as u16);
    }
    let odd_bit = (mant >> 13) & 1;
    let rounded_mant = mant + 0x0000_0FFF + odd_bit;
    if (rounded_mant & 0x0080_0000) != 0 {
        let next_exp = new_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("f16c") {
            unsafe { f16_slice_to_f32_f16c(src, dst) };
            return;
        }
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = f16_to_f32(*s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f16_slice_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), f);
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = f16_to_f32(*src.get_unchecked(i));
        i += 1;
    }
}

/// Deterministic SplitMix64 PRNG returning +/-1.0f Rademacher signs.
pub fn generate_rademacher_signs(dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(if (z & 1) == 0 { 1.0 } else { -1.0 });
    }
    out
}

/// Zero-padded power-of-two orthonormal forward WHT lift:
/// Given `src` of arbitrary length `D <= P` (where `P = dst.len() == signs.len()` is a power of two),
/// embeds `src` into `R^P` (`dst[0..D] = src, dst[D..P] = 0`) and computes `y = (1/sqrt(P)) * H_P * (signs * E(src))`.
/// Preserves exact Euclidean inner products: `<U E(q), U E(k)> == <q, k>` for ANY dimension `D`!
pub fn wht_forward_padded(src: &[f32], signs: &[f32], dst: &mut [f32]) {
    let p = dst.len();
    let d = src.len();
    debug_assert!(d <= p && p.is_power_of_two() && signs.len() == p);

    for i in 0..d {
        dst[i] = src[i] * signs[i];
    }
    if d < p {
        dst[d..p].fill(0.0);
    }

    let norm = 1.0 / (p as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    {
        if p >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { fwht_inplace_avx2(dst, norm) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if p >= 4 {
            unsafe { fwht_inplace_neon(dst, norm) };
            return;
        }
    }
    fwht_power2_scalar(dst, norm);
}

/// Inverse of `wht_forward_padded`: given `src_rot` of power-of-two length `P`,
/// computes `z = signs * ((1/sqrt(P)) * H_P * src_rot)` into `scratch_p[0..P]` and writes `z[0..D]` to `dst[0..D]`.
pub fn wht_inverse_padded(src_rot: &[f32], signs: &[f32], scratch_p: &mut [f32], dst: &mut [f32]) {
    let p = src_rot.len();
    let d = dst.len();
    debug_assert!(d <= p && p.is_power_of_two() && signs.len() == p && scratch_p.len() >= p);

    let buf = &mut scratch_p[..p];
    buf.copy_from_slice(src_rot);
    let norm = 1.0 / (p as f32).sqrt();

    #[cfg(target_arch = "x86_64")]
    {
        if p >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { fwht_inplace_avx2(buf, norm) };
            for i in 0..d {
                dst[i] = buf[i] * signs[i];
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if p >= 4 {
            unsafe { fwht_inplace_neon(buf, norm) };
            for i in 0..d {
                dst[i] = buf[i] * signs[i];
            }
            return;
        }
    }
    fwht_power2_scalar(buf, norm);
    for i in 0..d {
        dst[i] = buf[i] * signs[i];
    }
}

fn fwht_power2_scalar(buf: &mut [f32], norm: f32) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        for base in (0..n).step_by(step) {
            for j in 0..h {
                let u = buf[base + j];
                let v = buf[base + j + h];
                buf[base + j] = u + v;
                buf[base + j + h] = u - v;
            }
        }
        h = step;
    }
    for x in buf.iter_mut() {
        *x *= norm;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_inplace_avx2(buf: &mut [f32], norm: f32) {
    use std::arch::x86_64::*;
    let n = buf.len();
    let sign_alt1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let sign_alt2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
    let sign_alt4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);

    for i in (0..n).step_by(8) {
        let x = _mm256_loadu_ps(buf.as_ptr().add(i));
        let evens1 = _mm256_moveldup_ps(x);
        let odds1 = _mm256_movehdup_ps(x);
        let y1 = _mm256_add_ps(evens1, _mm256_mul_ps(odds1, sign_alt1));

        let lo2 = _mm256_shuffle_ps(y1, y1, 0b01_00_01_00);
        let hi2 = _mm256_shuffle_ps(y1, y1, 0b11_10_11_10);
        let y2 = _mm256_add_ps(lo2, _mm256_mul_ps(hi2, sign_alt2));

        let lo4 = _mm256_permute2f128_ps(y2, y2, 0x00);
        let hi4 = _mm256_permute2f128_ps(y2, y2, 0x11);
        let y4 = _mm256_add_ps(lo4, _mm256_mul_ps(hi4, sign_alt4));

        _mm256_storeu_ps(buf.as_mut_ptr().add(i), y4);
    }

    let mut h = 8usize;
    while h < n {
        let step = h << 1;
        for base in (0..n).step_by(step) {
            for j in (0..h).step_by(8) {
                let u = _mm256_loadu_ps(buf.as_ptr().add(base + j));
                let v = _mm256_loadu_ps(buf.as_ptr().add(base + j + h));
                _mm256_storeu_ps(buf.as_mut_ptr().add(base + j), _mm256_add_ps(u, v));
                _mm256_storeu_ps(buf.as_mut_ptr().add(base + j + h), _mm256_sub_ps(u, v));
            }
        }
        h = step;
    }

    let vnorm = _mm256_set1_ps(norm);
    for i in (0..n).step_by(8) {
        let y = _mm256_mul_ps(_mm256_loadu_ps(buf.as_ptr().add(i)), vnorm);
        _mm256_storeu_ps(buf.as_mut_ptr().add(i), y);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn fwht_inplace_neon(buf: &mut [f32], norm: f32) {
    use std::arch::aarch64::*;
    let n = buf.len();
    for i in (0..n).step_by(4) {
        let x0 = *buf.get_unchecked(i);
        let x1 = *buf.get_unchecked(i + 1);
        let x2 = *buf.get_unchecked(i + 2);
        let x3 = *buf.get_unchecked(i + 3);
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        *buf.get_unchecked_mut(i) = a0 + a2;
        *buf.get_unchecked_mut(i + 1) = a1 + a3;
        *buf.get_unchecked_mut(i + 2) = a0 - a2;
        *buf.get_unchecked_mut(i + 3) = a1 - a3;
    }
    let mut h = 4usize;
    while h < n {
        let step = h << 1;
        for base in (0..n).step_by(step) {
            for j in (0..h).step_by(4) {
                let u = vld1q_f32(buf.as_ptr().add(base + j));
                let v = vld1q_f32(buf.as_ptr().add(base + j + h));
                vst1q_f32(buf.as_mut_ptr().add(base + j), vaddq_f32(u, v));
                vst1q_f32(buf.as_mut_ptr().add(base + j + h), vsubq_f32(u, v));
            }
        }
        h = step;
    }
    let vnorm = vdupq_n_f32(norm);
    for i in (0..n).step_by(4) {
        let y = vmulq_f32(vld1q_f32(buf.as_ptr().add(i)), vnorm);
        vst1q_f32(buf.as_mut_ptr().add(i), y);
    }
}

/// Fast FP32 dot product (`sum_i a[i] * b[i]`).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let n = a.len();
        let mut i = 0;
        while i + 4 <= n {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Upper-bound score of one page/cluster summary against query `q_idx` and pre-weighted `q_box`:
/// `proto_scale * dot(q_idx, proto) + sum_i (max(q_box[i], 0) * bmax[i] + min(q_box[i], 0) * bmin[i])`.
#[inline]
pub fn score_summary_with_box_f32(
    q_idx: &[f32],
    q_box_pos: &[f32],
    q_box_neg: &[f32],
    proto: &[f32],
    bmin: &[f32],
    bmax: &[f32],
    proto_scale: f32,
) -> f32 {
    debug_assert_eq!(q_idx.len(), proto.len());
    debug_assert_eq!(q_box_pos.len(), bmax.len());
    debug_assert_eq!(q_box_neg.len(), bmin.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe {
                score_summary_box_avx2(q_idx, q_box_pos, q_box_neg, proto, bmin, bmax, proto_scale)
            };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe {
            score_summary_box_neon(q_idx, q_box_pos, q_box_neg, proto, bmin, bmax, proto_scale)
        };
    }
    #[allow(unreachable_code)]
    {
        let mut dot_p = 0.0f32;
        let mut box_s = 0.0f32;
        for i in 0..q_idx.len() {
            dot_p += q_idx[i] * proto[i];
            box_s += q_box_pos[i] * bmax[i] + q_box_neg[i] * bmin[i];
        }
        dot_p * proto_scale + box_s
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_summary_box_avx2(
    q_idx: &[f32],
    q_box_pos: &[f32],
    q_box_neg: &[f32],
    proto: &[f32],
    bmin: &[f32],
    bmax: &[f32],
    proto_scale: f32,
) -> f32 {
    use std::arch::x86_64::*;
    let n = q_idx.len();
    let mut acc_p = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vq = _mm256_loadu_ps(q_idx.as_ptr().add(i));
        let vp = _mm256_loadu_ps(proto.as_ptr().add(i));
        acc_p = _mm256_fmadd_ps(vq, vp, acc_p);

        let vqp = _mm256_loadu_ps(q_box_pos.as_ptr().add(i));
        let vqn = _mm256_loadu_ps(q_box_neg.as_ptr().add(i));
        let vmax = _mm256_loadu_ps(bmax.as_ptr().add(i));
        let vmin = _mm256_loadu_ps(bmin.as_ptr().add(i));
        acc_b = _mm256_fmadd_ps(vqp, vmax, acc_b);
        acc_b = _mm256_fmadd_ps(vqn, vmin, acc_b);
        i += 8;
    }
    let mut dp = hsum256_ps(acc_p);
    let mut bs = hsum256_ps(acc_b);
    while i < n {
        dp += *q_idx.get_unchecked(i) * *proto.get_unchecked(i);
        bs += *q_box_pos.get_unchecked(i) * *bmax.get_unchecked(i)
            + *q_box_neg.get_unchecked(i) * *bmin.get_unchecked(i);
        i += 1;
    }
    dp * proto_scale + bs
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn score_summary_box_neon(
    q_idx: &[f32],
    q_box_pos: &[f32],
    q_box_neg: &[f32],
    proto: &[f32],
    bmin: &[f32],
    bmax: &[f32],
    proto_scale: f32,
) -> f32 {
    use std::arch::aarch64::*;
    let n = q_idx.len();
    let mut acc_p = vdupq_n_f32(0.0);
    let mut acc_b = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        acc_p = vfmaq_f32(acc_p, vld1q_f32(q_idx.as_ptr().add(i)), vld1q_f32(proto.as_ptr().add(i)));
        acc_b = vfmaq_f32(acc_b, vld1q_f32(q_box_pos.as_ptr().add(i)), vld1q_f32(bmax.as_ptr().add(i)));
        acc_b = vfmaq_f32(acc_b, vld1q_f32(q_box_neg.as_ptr().add(i)), vld1q_f32(bmin.as_ptr().add(i)));
        i += 4;
    }
    let mut dp = vaddvq_f32(acc_p);
    let mut bs = vaddvq_f32(acc_b);
    while i < n {
        dp += *q_idx.get_unchecked(i) * *proto.get_unchecked(i);
        bs += *q_box_pos.get_unchecked(i) * *bmax.get_unchecked(i)
            + *q_box_neg.get_unchecked(i) * *bmin.get_unchecked(i);
        i += 1;
    }
    dp * proto_scale + bs
}

/// Symmetric per-vector INT8 quantization (`[-127, 127]` + FP32 scale).
pub fn quantize_int8(src: &[f32], dst_q: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst_q.len());
    let mut amax = 0.0f32;
    for &x in src {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax <= 0.0 || !amax.is_finite() {
        dst_q.fill(0);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    for (s, d) in src.iter().zip(dst_q.iter_mut()) {
        *d = (s * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

pub fn dequantize_int8(src_q: &[i8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(src_q.len(), dst.len());
    for (q, d) in src_q.iter().zip(dst.iter_mut()) {
        *d = (*q as f32) * scale;
    }
}

#[inline]
pub fn dot_f32_i8(q: &[f32], k_i8: &[i8], k_scale: f32) -> f32 {
    debug_assert_eq!(q.len(), k_i8.len());
    if k_scale == 0.0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_i8_avx2(q, k_i8) * k_scale };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        acc += q[i] * (k_i8[i] as f32);
    }
    acc * k_scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_avx2(q: &[f32], k_i8: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let k64 = std::ptr::read_unaligned(k_i8.as_ptr().add(i) as *const i64);
        let k128 = _mm_cvtsi64_si128(k64);
        let ki32 = _mm256_cvtepi8_epi32(k128);
        let kf32 = _mm256_cvtepi32_ps(ki32);
        let vq = _mm256_loadu_ps(q.as_ptr().add(i));
        acc = _mm256_fmadd_ps(vq, kf32, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *q.get_unchecked(i) * (*k_i8.get_unchecked(i) as f32);
        i += 1;
    }
    sum
}

#[inline]
pub fn axpy_i8_to_f32(weight: f32, v_i8: &[i8], v_scale: f32, out: &mut [f32]) {
    debug_assert_eq!(v_i8.len(), out.len());
    let eff = weight * v_scale;
    if eff == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { axpy_i8_to_f32_avx2(eff, v_i8, out) };
            return;
        }
    }
    for i in 0..out.len() {
        out[i] += eff * (v_i8[i] as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_to_f32_avx2(eff: f32, v_i8: &[i8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let veff = _mm256_set1_ps(eff);
    let mut i = 0usize;
    while i + 8 <= n {
        let v64 = std::ptr::read_unaligned(v_i8.as_ptr().add(i) as *const i64);
        let v128 = _mm_cvtsi64_si128(v64);
        let vi32 = _mm256_cvtepi8_epi32(v128);
        let vf32 = _mm256_cvtepi32_ps(vi32);
        let cur = _mm256_loadu_ps(out.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(veff, vf32, cur));
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) += eff * (*v_i8.get_unchecked(i) as f32);
        i += 1;
    }
}

/// Zero-padded power-of-two WHT-INT4 quantization (`src` length `D`, `signs` & `scratch_p` length `P = next_pow2(D)`,
/// `dst_packed` length `P / 2`). Works on ANY dimension `D >= 1` (even, odd, or non-power-of-two)!
pub fn quantize_wht4(
    src: &[f32],
    signs: &[f32],
    scratch_p: &mut [f32],
    dst_packed: &mut [u8],
) -> f32 {
    let p = signs.len();
    debug_assert!(p.is_power_of_two() && p >= 2);
    debug_assert_eq!(dst_packed.len(), p / 2);
    wht_forward_padded(src, signs, &mut scratch_p[..p]);

    let mut amax = 0.0f32;
    for &y in scratch_p[..p].iter() {
        let a = y.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax <= 0.0 || !amax.is_finite() {
        dst_packed.fill(0x88);
        return 0.0;
    }
    let scale = amax / 7.0;
    let inv = 7.0 / amax;
    for j in 0..(p / 2) {
        let q0 = (scratch_p[2 * j] * inv).round().clamp(-7.0, 7.0) as i8;
        let q1 = (scratch_p[2 * j + 1] * inv).round().clamp(-7.0, 7.0) as i8;
        let u0 = (q0 + 8) as u8;
        let u1 = (q1 + 8) as u8;
        dst_packed[j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
    }
    scale
}

pub fn dequantize_wht4(
    src_packed: &[u8],
    scale: f32,
    signs: &[f32],
    scratch_p: &mut [f32],
    scratch_inv: &mut [f32],
    dst: &mut [f32],
) {
    let p = signs.len();
    debug_assert_eq!(src_packed.len(), p / 2);
    if scale == 0.0 {
        dst.fill(0.0);
        return;
    }
    for j in 0..(p / 2) {
        let b = src_packed[j];
        let q0 = ((b & 0x0F) as i32) - 8;
        let q1 = (((b >> 4) & 0x0F) as i32) - 8;
        scratch_p[2 * j] = (q0 as f32) * scale;
        scratch_p[2 * j + 1] = (q1 as f32) * scale;
    }
    wht_inverse_padded(&scratch_p[..p], signs, &mut scratch_inv[..p], dst);
}

/// Orthogonal rotated-domain dot product: `dot(q, k) == dot(U E(q), U E(k))`.
/// `q_rot` has length `P = k_packed.len() * 2`.
#[inline]
pub fn dot_f32_wht4_rotated(q_rot: &[f32], k_packed: &[u8], k_scale: f32) -> f32 {
    debug_assert_eq!(q_rot.len(), k_packed.len() * 2);
    if k_scale == 0.0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_wht4_avx2(q_rot, k_packed) * k_scale };
        }
    }
    let mut acc = 0.0f32;
    for j in 0..k_packed.len() {
        let b = k_packed[j];
        let q0 = (((b & 0x0F) as i32) - 8) as f32;
        let q1 = ((((b >> 4) & 0x0F) as i32) - 8) as f32;
        acc += q_rot[2 * j] * q0 + q_rot[2 * j + 1] * q1;
    }
    acc * k_scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_wht4_avx2(q_rot: &[f32], k_packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let bytes = k_packed.len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi32(8);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= bytes {
        let raw64 = std::ptr::read_unaligned(k_packed.as_ptr().add(j) as *const i64);
        let v8 = _mm_cvtsi64_si128(raw64);
        let lo = _mm_and_si128(v8, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16(v8, 4), mask_lo);
        let interleaved = _mm_unpacklo_epi8(lo, hi);
        let i32_a = _mm256_sub_epi32(_mm256_cvtepu8_epi32(interleaved), bias8);
        let i32_b = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved, 8)), bias8);

        let qf_a = _mm256_loadu_ps(q_rot.as_ptr().add(2 * j));
        let qf_b = _mm256_loadu_ps(q_rot.as_ptr().add(2 * j + 8));
        acc0 = _mm256_fmadd_ps(qf_a, _mm256_cvtepi32_ps(i32_a), acc0);
        acc1 = _mm256_fmadd_ps(qf_b, _mm256_cvtepi32_ps(i32_b), acc1);
        j += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while j < bytes {
        let b = *k_packed.get_unchecked(j);
        let q0 = (((b & 0x0F) as i32) - 8) as f32;
        let q1 = ((((b >> 4) & 0x0F) as i32) - 8) as f32;
        sum += *q_rot.get_unchecked(2 * j) * q0 + *q_rot.get_unchecked(2 * j + 1) * q1;
        j += 1;
    }
    sum
}

/// Accumulate `out_rot += (weight * v_scale) * unpack(v_packed)` in rotated power-of-two WHT space (`P_v`).
#[inline]
pub fn axpy_wht4_rotated(weight: f32, v_packed: &[u8], v_scale: f32, out_rot: &mut [f32]) {
    debug_assert_eq!(out_rot.len(), v_packed.len() * 2);
    let eff = weight * v_scale;
    if eff == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { axpy_wht4_avx2(eff, v_packed, out_rot) };
            return;
        }
    }
    for j in 0..v_packed.len() {
        let b = v_packed[j];
        let v0 = (((b & 0x0F) as i32) - 8) as f32;
        let v1 = ((((b >> 4) & 0x0F) as i32) - 8) as f32;
        out_rot[2 * j] += eff * v0;
        out_rot[2 * j + 1] += eff * v1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_wht4_avx2(eff: f32, v_packed: &[u8], out_rot: &mut [f32]) {
    use std::arch::x86_64::*;
    let bytes = v_packed.len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm256_set1_epi32(8);
    let veff = _mm256_set1_ps(eff);
    let mut j = 0usize;
    while j + 8 <= bytes {
        let raw64 = std::ptr::read_unaligned(v_packed.as_ptr().add(j) as *const i64);
        let v8 = _mm_cvtsi64_si128(raw64);
        let lo = _mm_and_si128(v8, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16(v8, 4), mask_lo);
        let interleaved = _mm_unpacklo_epi8(lo, hi);
        let i32_a = _mm256_sub_epi32(_mm256_cvtepu8_epi32(interleaved), bias8);
        let i32_b = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved, 8)), bias8);

        let cur_a = _mm256_loadu_ps(out_rot.as_ptr().add(2 * j));
        let cur_b = _mm256_loadu_ps(out_rot.as_ptr().add(2 * j + 8));
        _mm256_storeu_ps(
            out_rot.as_mut_ptr().add(2 * j),
            _mm256_fmadd_ps(veff, _mm256_cvtepi32_ps(i32_a), cur_a),
        );
        _mm256_storeu_ps(
            out_rot.as_mut_ptr().add(2 * j + 8),
            _mm256_fmadd_ps(veff, _mm256_cvtepi32_ps(i32_b), cur_b),
        );
        j += 8;
    }
    while j < bytes {
        let b = *v_packed.get_unchecked(j);
        let v0 = (((b & 0x0F) as i32) - 8) as f32;
        let v1 = ((((b >> 4) & 0x0F) as i32) - 8) as f32;
        *out_rot.get_unchecked_mut(2 * j) += eff * v0;
        *out_rot.get_unchecked_mut(2 * j + 1) += eff * v1;
        j += 1;
    }
}

#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f32_f16_avx2(q, k_f16) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        acc += q[i] * f16_to_f32(k_f16[i]);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let kh = _mm_loadu_si128(k_f16.as_ptr().add(i) as *const __m128i);
        let kf = _mm256_cvtph_ps(kh);
        let vq = _mm256_loadu_ps(q.as_ptr().add(i));
        acc = _mm256_fmadd_ps(vq, kf, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *q.get_unchecked(i) * f16_to_f32(*k_f16.get_unchecked(i));
        i += 1;
    }
    sum
}

#[inline]
pub fn axpy_f16_to_f32(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    debug_assert_eq!(v_f16.len(), out.len());
    if weight == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy_f16_to_f32_avx2(weight, v_f16, out) };
            return;
        }
    }
    for i in 0..out.len() {
        out[i] += weight * f16_to_f32(v_f16[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_to_f32_avx2(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let vh = _mm_loadu_si128(v_f16.as_ptr().add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(vh);
        let cur = _mm256_loadu_ps(out.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, vf, cur));
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) += weight * f16_to_f32(*v_f16.get_unchecked(i));
        i += 1;
    }
}

#[inline]
pub fn apply_softcap(score: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (score / softcap).tanh()
    } else {
        score
    }
}

/// Exact FP32 online log-sum-exp merge of `(out_a, lse_a)` and `(out_b, lse_b)`,
/// handling `-INFINITY` cleanly without NaNs.
pub fn online_lse_merge_in_place(out_a: &mut [f32], lse_a: &mut f32, out_b: &[f32], lse_b: f32) {
    debug_assert_eq!(out_a.len(), out_b.len());
    let a_ok = lse_a.is_finite();
    let b_ok = lse_b.is_finite();
    if !b_ok {
        if !a_ok {
            out_a.fill(0.0);
            *lse_a = f32::NEG_INFINITY;
        }
        return;
    }
    if !a_ok {
        out_a.copy_from_slice(out_b);
        *lse_a = lse_b;
        return;
    }
    let m = (*lse_a).max(lse_b);
    let ea = (*lse_a - m).exp();
    let eb = (lse_b - m).exp();
    let denom = ea + eb;
    if denom <= 0.0 {
        out_a.fill(0.0);
        *lse_a = f32::NEG_INFINITY;
        return;
    }
    let wa = ea / denom;
    let wb = eb / denom;
    for (a, &b) in out_a.iter_mut().zip(out_b.iter()) {
        *a = (*a) * wa + b * wb;
    }
    *lse_a = m + denom.ln();
}
