/// Z.1 — kvquant.rs
///
/// Rust-side row quantizers for the quantized KV cache, ported bit-exactly
/// from ggml's reference implementations (ggml-quants.c):
///   quantize_row_q8_0_ref / quantize_row_q4_0_ref
/// plus the IEEE-754 round-to-nearest-even f32→f16 conversion ggml gets from
/// hardware F16C. Bit-exactness matters: ggml's mul_mat vec_dot kernels
/// dequantize these bytes, so any deviation would silently change attention.
///
/// Why Rust-side quantization at all: the persistent decode graph is static,
/// so the per-token K/V write into the real cache slot (whose offset changes
/// every step) happens outside the graph via ggml_backend_tensor_set — which
/// needs bytes already in the cache's storage format.
/// Block size (elements) shared by Q8_0 and Q4_0.
pub const QK_Q: usize = 32;
/// sizeof(block_q8_0): ggml_half d + int8_t qs[32].
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// sizeof(block_q4_0): ggml_half d + uint8_t qs[16].
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Row size in bytes for a quantized/F16/F32 row of `n` values.
pub fn row_bytes(ggml_type: i32, n: usize) -> usize {
    match ggml_type {
        8 => (n.div_ceil(QK_Q)) * Q8_0_BLOCK_BYTES,
        2 => (n.div_ceil(QK_Q)) * Q4_0_BLOCK_BYTES,
        1 => n * 2,
        _ => n * 4,
    }
}

/// IEEE-754 binary16, round-to-nearest-even — matches ggml's F16C path
/// (`_cvtss_sh`) and its scalar fallback (`(ggml_fp16_internal_t)f`).
pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf stays inf; NaN collapses to the canonical quiet NaN (hardware
        // F16C behaviour). KV values and quant scales never hit this.
        return if mant == 0 { sign | 0x7c00 } else { sign | 0x7e00 };
    }

    // Re-bias exponent from f32 (127) to f16 (15).
    let new_exp = exp - 127 + 15;

    if new_exp >= 0x1f {
        // Overflow → ±inf (round-to-nearest policy).
        return sign | 0x7c00;
    }

    if new_exp <= 0 {
        // Subnormal or underflow to zero.
        if new_exp < -10 {
            return sign;
        }
        let mant_v = mant | 0x0080_0000; // restore implicit leading 1
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let mut m = mant_v >> shift;
        let rem = mant_v & ((1 << shift) - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1; // round-to-nearest-even; may carry into 0x400 (min normal) — still correct
        }
        return sign | m as u16;
    }

    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut mv = m;
    let mut e = new_exp as u32;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        mv += 1;
        if mv == 0x400 {
            mv = 0;
            e += 1;
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e << 10) as u16) | mv as u16

}

/// binary16 → f32 (exact; used by tests to check round-trip error bounds).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize.
            let mut e: i32 = -1;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e += 1;
            }
            sign | (((127 - 15 - e) as u32) << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// quantize_row_q8_0_ref — 34-byte blocks: f16 scale d, then 32 i8 values.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(QK_Q), "q8_0 row must be a multiple of {QK_Q}");
    assert!(out.len() >= x.len() / QK_Q * Q8_0_BLOCK_BYTES);
    for (bi, blk) in x.as_chunks::<QK_Q>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / ((1 << 7) - 1) as f32;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let base = bi * Q8_0_BLOCK_BYTES;
        out[base..base + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (j, &v) in blk.iter().enumerate() {
            out[base + 2 + j] = (v * id).round() as i8 as u8;
        }
    }
}

/// quantize_row_q4_0_ref — 18-byte blocks: f16 scale d, then 16 packed
/// nibble pairs (low nibble = first half of the block, high = second).
pub fn quantize_row_q4_0(x: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(QK_Q), "q4_0 row must be a multiple of {QK_Q}");
    assert!(out.len() >= x.len() / QK_Q * Q4_0_BLOCK_BYTES);
    for (bi, blk) in x.as_chunks::<QK_Q>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if amax < a {
                amax = a;
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let base = bi * Q4_0_BLOCK_BYTES;
        out[base..base + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..QK_Q / 2 {
            let x0 = blk[j] * id;
            let x1 = blk[j + QK_Q / 2] * id;
            let xi0 = ((x0 + 8.5) as i8).min(15) as u8;
            let xi1 = ((x1 + 8.5) as i8).min(15) as u8;
            out[base + 2 + j] = xi0 | (xi1 << 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in a realistic activation range.
    fn lcg_row(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) & 0xffff) as f32 / 32768.0 - 1.0
            })
            .collect()
    }

    extern "C" {
        #[link_name = "ggml_quantize_chunk"]
        fn ggml_quantize_chunk(
            ty: i32,
            src: *const f32,
            dst: *mut u8,
            start: i64,
            nrows: i64,
            n_per_row: i64,
            imatrix: *const f32,
        ) -> usize;
    }

    #[test]
    fn q8_0_matches_ggml_reference_bit_exact() {
        for n in [32, 128, 1024] {
            let x = lcg_row(n, 7);
            let mut mine = vec![0u8; n / 32 * Q8_0_BLOCK_BYTES];
            quantize_row_q8_0(&x, &mut mine);
            let mut theirs = vec![0xAAu8; mine.len() + 64];
            unsafe {
                ggml_quantize_chunk(8, x.as_ptr(), theirs.as_mut_ptr(), 0, 1, n as i64, std::ptr::null());
            }
            assert_eq!(mine, theirs[..mine.len()], "q8_0 mismatch at n={n}");
        }
    }

    #[test]
    fn q4_0_matches_ggml_reference_bit_exact() {
        for n in [32, 128, 1024] {
            let x = lcg_row(n, 11);
            let mut mine = vec![0u8; n / 32 * Q4_0_BLOCK_BYTES];
            quantize_row_q4_0(&x, &mut mine);
            let mut theirs = vec![0xAAu8; mine.len() + 64];
            unsafe {
                ggml_quantize_chunk(2, x.as_ptr(), theirs.as_mut_ptr(), 0, 1, n as i64, std::ptr::null());
            }
            assert_eq!(mine, theirs[..mine.len()], "q4_0 mismatch at n={n}");
        }
    }

    #[test]
    fn q8_0_round_trip_error_bounded() {
        let x = lcg_row(256, 3);
        let mut q = vec![0u8; 256 / 32 * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0(&x, &mut q);
        for (bi, blk) in x.as_chunks::<32>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([q[bi * 34], q[bi * 34 + 1]]));
            for (j, &v) in blk.iter().enumerate() {
                let deq = d * q[bi * 34 + 2 + j] as i8 as f32;
                let bound = d / 2.0 + d * 0.032 + 1e-6;
                assert!(
                    (deq - v).abs() <= bound,
                    "q8_0 err {} > {} at {}/{}",
                    (deq - v).abs(),
                    bound,
                    bi,
                    j
                );
            }
        }
    }

    #[test]
    fn q4_0_round_trip_error_bounded() {
        let x = lcg_row(256, 5);
        let mut q = vec![0u8; 256 / 32 * Q4_0_BLOCK_BYTES];
        quantize_row_q4_0(&x, &mut q);
        for (bi, blk) in x.as_chunks::<32>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([q[bi * 18], q[bi * 18 + 1]]));
            for j in 0..16 {
                let lo = q[bi * 18 + 2 + j] & 0x0f;
                let hi = q[bi * 18 + 2 + j] >> 4;
                let deq_lo = d * (lo as f32 - 8.0);
                let deq_hi = d * (hi as f32 - 8.0);
                let bound = d.abs() * 1.01 + 1e-6;
                assert!((deq_lo - blk[j]).abs() <= bound, "q4_0 lo err at {}/{}", bi, j);
                assert!((deq_hi - blk[j + 16]).abs() <= bound, "q4_0 hi err at {}/{}", bi, j);
            }
        }
    }

    #[test]
    fn f16_conversion_edges() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // rounds to inf
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(2.9e-8), 0x0000); // below 2^-25 rounds to zero
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000); // exact halfway, RNE to even
        assert_eq!(f32_to_f16(6.0e-8), 0x0001); // above halfway → smallest subnormal
        assert_eq!(f32_to_f16(1023.0 * 2f32.powi(-24)), 0x03ff); // largest subnormal
        assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400); // smallest normal
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0001), 5.9604645e-8); // 2^-24
        assert_eq!(f16_to_f32(f32_to_f16(1234.5)), 1234.0); // halfway tie → RNE to even
        assert_eq!(f16_to_f32(f32_to_f16(1234.0)), 1234.0);
    }

    #[test]
    fn f16_round_trip_relative_error_bounded() {
        for x in lcg_row(512, 13).into_iter().map(|v| v * 100.0) {
            if x == 0.0 {
                continue;
            }
            let h = f32_to_f16(x);
            let back = f16_to_f32(h);
            let rel = ((back - x) / x).abs();
            assert!(rel <= 2f32.powi(-11) * 1.01, "rel err {rel} for {x}");
        }
    }
}
