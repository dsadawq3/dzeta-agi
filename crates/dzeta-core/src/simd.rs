//! AVX2/FMA kernels with scalar fallbacks.
//!
//! Only the biggest inner products get intrinsics: every call site is on an
//! O(candidates x dim) path. The scalar path is always available and is what
//! `--features scalar-simd` selects (used to check that the numeric drift
//! between kernels cannot flip generation decisions).
//!
//! Lane order in the AVX path mirrors the reference's hand-written loops, so
//! results track the C++ build closer than a plain auto-vectorized loop.

use crate::cx::{conjugate_multiply, Cx};

/// Hot-path enablement: AVX2+FMA when the CPU has them and the feature is on.
#[inline]
pub fn avx2_enabled() -> bool {
    if cfg!(feature = "scalar-simd") {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `sum (re^2 + im^2)` in ascending order.
pub fn norm_sq_complex(values: &[Cx]) -> f64 {
    let mut norm = 0.0;
    for value in values {
        norm += value.re * value.re + value.im * value.im;
    }
    norm
}

/// `sum value^2` in ascending order.
pub fn norm_sq_real(values: &[f64]) -> f64 {
    let mut norm = 0.0;
    for value in values {
        norm += value * value;
    }
    norm
}

/// `sum value * weight`.
pub fn dot_real(left: &[f64], right: &[f64]) -> f64 {
    let count = left.len().min(right.len());
    let mut dot = 0.0;
    for i in 0..count {
        dot += left[i] * right[i];
    }
    dot
}

/// `sum conj(left) * right`, sequential accumulation.
pub fn conj_dot(left: &[Cx], right: &[Cx]) -> Cx {
    let count = left.len().min(right.len());
    if count == 0 {
        return Cx::ZERO;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() && count >= 4 {
            // SAFETY: guarded by runtime feature detection.
            return unsafe { conj_dot_avx2(left, right, count) };
        }
    }
    let mut dot = Cx::ZERO;
    for i in 0..count {
        dot += conjugate_multiply(left[i], right[i]);
    }
    dot
}

/// AVX2 variant of [`conj_dot`]. The two lane accumulators hold
/// `re*re + im*im` and `-(re*im - im*re)` respectively, so the imaginary part
/// is negated on the way out.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conj_dot_avx2(left: &[Cx], right: &[Cx], count: usize) -> Cx {
    use std::arch::x86_64::*;
    unsafe {
        let left_ptr = left.as_ptr() as *const f64;
        let right_ptr = right.as_ptr() as *const f64;
        let total = count * 2;
        let mut acc_real0 = _mm256_setzero_pd();
        let mut acc_real1 = _mm256_setzero_pd();
        let mut acc_imag0 = _mm256_setzero_pd();
        let mut acc_imag1 = _mm256_setzero_pd();
        let sign_mask = _mm256_set_pd(-1.0, 1.0, -1.0, 1.0);

        let mut i = 0usize;
        while i + 8 <= total {
            let l0 = _mm256_loadu_pd(left_ptr.add(i));
            let r0 = _mm256_loadu_pd(right_ptr.add(i));
            let l1 = _mm256_loadu_pd(left_ptr.add(i + 4));
            let r1 = _mm256_loadu_pd(right_ptr.add(i + 4));

            acc_real0 = _mm256_fmadd_pd(l0, r0, acc_real0);
            acc_real1 = _mm256_fmadd_pd(l1, r1, acc_real1);

            let r_swap0 = _mm256_permute_pd(r0, 0b0101);
            let r_swap1 = _mm256_permute_pd(r1, 0b0101);
            acc_imag0 = _mm256_fmadd_pd(_mm256_mul_pd(l0, sign_mask), r_swap0, acc_imag0);
            acc_imag1 = _mm256_fmadd_pd(_mm256_mul_pd(l1, sign_mask), r_swap1, acc_imag1);
            i += 8;
        }
        acc_real0 = _mm256_add_pd(acc_real0, acc_real1);
        acc_imag0 = _mm256_add_pd(acc_imag0, acc_imag1);

        let mut real_lanes = [0.0f64; 4];
        let mut imag_lanes = [0.0f64; 4];
        _mm256_storeu_pd(real_lanes.as_mut_ptr(), acc_real0);
        _mm256_storeu_pd(imag_lanes.as_mut_ptr(), acc_imag0);
        let mut real_sum = real_lanes[0] + real_lanes[1] + real_lanes[2] + real_lanes[3];
        let mut imag_neg = imag_lanes[0] + imag_lanes[1] + imag_lanes[2] + imag_lanes[3];

        let mut c = i / 2;
        while c < count {
            let l = left[c];
            let r = right[c];
            real_sum += l.re * r.re + l.im * r.im;
            imag_neg += -(l.re * r.im - l.im * r.re);
            c += 1;
        }
        Cx::new(real_sum, -imag_neg)
    }
}

/// `|sum conj(left) * right|` clamped to `[0, 1]`.
///
/// Mirrors the reference's AVX2 branch when available: the real and imaginary
/// accumulators are formed lane-wise and summed as `sqrt(re^2 + im^2)`.
pub fn normalized_complex_similarity(left: &[Cx], right: &[Cx]) -> f64 {
    let count = left.len().min(right.len());
    if count == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() && count * 2 >= 8 {
            // SAFETY: guarded by runtime feature detection.
            return unsafe { normalized_complex_similarity_avx2(left, right, count) };
        }
    }
    let dot = conj_dot(&left[..count], &right[..count]);
    dot.abs().clamp(0.0, 1.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn normalized_complex_similarity_avx2(left: &[Cx], right: &[Cx], count: usize) -> f64 {
    unsafe {
    use std::arch::x86_64::*;
    let left_ptr = left.as_ptr() as *const f64;
    let right_ptr = right.as_ptr() as *const f64;
    let total = count * 2;
    let mut acc_rr_ii0 = _mm256_setzero_pd();
    let mut acc_rr_ii1 = _mm256_setzero_pd();
    let mut acc_ri_ir0 = _mm256_setzero_pd();
    let mut acc_ri_ir1 = _mm256_setzero_pd();
    let sign_mask = _mm256_set_pd(-1.0, 1.0, -1.0, 1.0);

    let mut i = 0usize;
    while i + 8 <= total {
        let l0 = _mm256_loadu_pd(left_ptr.add(i));
        let r0 = _mm256_loadu_pd(right_ptr.add(i));
        let l1 = _mm256_loadu_pd(left_ptr.add(i + 4));
        let r1 = _mm256_loadu_pd(right_ptr.add(i + 4));

        acc_rr_ii0 = _mm256_fmadd_pd(l0, r0, acc_rr_ii0);
        acc_rr_ii1 = _mm256_fmadd_pd(l1, r1, acc_rr_ii1);

        let r_swap0 = _mm256_permute_pd(r0, 0b0101);
        let r_swap1 = _mm256_permute_pd(r1, 0b0101);

        acc_ri_ir0 = _mm256_fmadd_pd(_mm256_mul_pd(l0, sign_mask), r_swap0, acc_ri_ir0);
        acc_ri_ir1 = _mm256_fmadd_pd(_mm256_mul_pd(l1, sign_mask), r_swap1, acc_ri_ir1);
        i += 8;
    }
    acc_rr_ii0 = _mm256_add_pd(acc_rr_ii0, acc_rr_ii1);
    acc_ri_ir0 = _mm256_add_pd(acc_ri_ir0, acc_ri_ir1);

    while i + 4 <= total {
        let l = _mm256_loadu_pd(left_ptr.add(i));
        let r = _mm256_loadu_pd(right_ptr.add(i));
        acc_rr_ii0 = _mm256_fmadd_pd(l, r, acc_rr_ii0);
        let r_swap = _mm256_permute_pd(r, 0b0101);
        acc_ri_ir0 = _mm256_fmadd_pd(_mm256_mul_pd(l, sign_mask), r_swap, acc_ri_ir0);
        i += 4;
    }

    let mut real_lanes = [0.0f64; 4];
    let mut imag_lanes = [0.0f64; 4];
    _mm256_storeu_pd(real_lanes.as_mut_ptr(), acc_rr_ii0);
    _mm256_storeu_pd(imag_lanes.as_mut_ptr(), acc_ri_ir0);

    let mut real_sum =
        real_lanes[0] + real_lanes[1] + real_lanes[2] + real_lanes[3];
    let mut imag_sum =
        imag_lanes[0] + imag_lanes[1] + imag_lanes[2] + imag_lanes[3];

    let mut c = i / 2;
    while c < count {
        let l = left[c];
        let r = right[c];
        real_sum += l.re * r.re + l.im * r.im;
        imag_sum += l.re * r.im - l.im * r.re;
        c += 1;
    }
    (real_sum * real_sum + imag_sum * imag_sum).sqrt().clamp(0.0, 1.0)
    }
}

/// Dot product of two unit-normalized real vectors, clamped to `[-1, 1]`.
pub fn normalized_cosine(left: &[f64], right: &[f64]) -> f64 {
    let count = left.len().min(right.len());
    if count == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() && count >= 8 {
            // SAFETY: guarded by runtime feature detection.
            return unsafe { normalized_cosine_avx2(left, right, count) };
        }
    }
    let dot = dot_real(&left[..count], &right[..count]);
    dot.clamp(-1.0, 1.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn normalized_cosine_avx2(left: &[f64], right: &[f64], count: usize) -> f64 {
    unsafe {
    use std::arch::x86_64::*;
    let left_ptr = left.as_ptr();
    let right_ptr = right.as_ptr();
    let mut dot0 = _mm256_setzero_pd();
    let mut dot1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= count {
        let l0 = _mm256_loadu_pd(left_ptr.add(i));
        let r0 = _mm256_loadu_pd(right_ptr.add(i));
        let l1 = _mm256_loadu_pd(left_ptr.add(i + 4));
        let r1 = _mm256_loadu_pd(right_ptr.add(i + 4));
        dot0 = _mm256_fmadd_pd(l0, r0, dot0);
        dot1 = _mm256_fmadd_pd(l1, r1, dot1);
        i += 8;
    }
    dot0 = _mm256_add_pd(dot0, dot1);
    while i + 4 <= count {
        let l = _mm256_loadu_pd(left_ptr.add(i));
        let r = _mm256_loadu_pd(right_ptr.add(i));
        dot0 = _mm256_fmadd_pd(l, r, dot0);
        i += 4;
    }
    let mut lanes = [0.0f64; 4];
    _mm256_storeu_pd(lanes.as_mut_ptr(), dot0);
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < count {
        sum += left[i] * right[i];
        i += 1;
    }
    sum.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(count: usize) -> (Vec<Cx>, Vec<Cx>, Vec<f64>, Vec<f64>) {
        let left: Vec<Cx> = (0..count)
            .map(|i| Cx::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect();
        let right: Vec<Cx> = (0..count)
            .map(|i| Cx::new((i as f64 * 0.23).cos(), (i as f64 * 0.71).sin()))
            .collect();
        let real_left: Vec<f64> = (0..count).map(|i| (i as f64 * 0.31).sin()).collect();
        let real_right: Vec<f64> = (0..count).map(|i| (i as f64 * 0.57).cos()).collect();
        (left, right, real_left, real_right)
    }

    #[test]
    fn avx_and_scalar_agree_within_tolerance() {
        let (left, right, real_left, real_right) = sample(2048);
        let avx_complex = normalized_complex_similarity(&left, &right);
        let avx_cosine = normalized_cosine(&real_left, &real_right);

        let scalar_complex = conj_dot(&left, &right).abs().clamp(0.0, 1.0);
        let scalar_cosine = dot_real(&real_left, &real_right).clamp(-1.0, 1.0);

        assert!((avx_complex - scalar_complex).abs() < 1e-12);
        assert!((avx_cosine - scalar_cosine).abs() < 1e-12);
    }

    #[test]
    fn self_similarity_is_one() {
        let (left, _, real_left, _) = sample(64);
        assert!((normalized_complex_similarity(&left, &left) - 1.0).abs() < 1e-12);
        assert!((normalized_cosine(&real_left, &real_left) - 1.0).abs() < 1e-12);
    }
}
