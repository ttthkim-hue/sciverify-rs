//! Zero-dependency FIPS 180-4 SHA-256 implementation for cryptographic artifact receipts.
//!
//! Uses runtime-dispatched x86/x86_64 hardware SHA-NI (`sha` + `ssse3` + `sse4.1`)
//! when available outside Kani model checking, with a portable scalar fallback.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[inline(always)]
fn compress_block_scalar(h: &mut [u32; 8], chunk: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = 4 * i;
        w[i] = u32::from_be_bytes([chunk[j], chunk[j + 1], chunk[j + 2], chunk[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(kani)))]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn compress_blocks_shani(h: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b_u64 as i64, 0x0405_0607_0001_0203_u64 as i64);

    // Load H[0..8] and swizzle into Intel SHA-NI lanes:
    //   state0 = [f, e, b, a], state1 = [h, g, d, c]
    let tmp = _mm_loadu_si128(h.as_ptr() as *const __m128i);
    let mut state1 = _mm_loadu_si128(h.as_ptr().add(4) as *const __m128i);
    let tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    let mut state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    let mut offset = 0usize;
    while offset + 64 <= blocks.len() {
        let abef_save = state0;
        let cdgh_save = state1;
        let p = blocks.as_ptr().add(offset);

        let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(p as *const __m128i), shuf_mask);
        let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(16) as *const __m128i), shuf_mask);
        let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(32) as *const __m128i), shuf_mask);
        let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(48) as *const __m128i), shuf_mask);

        // Rounds 0..3
        let mut msg = _mm_add_epi32(msg0, _mm_loadu_si128(K.as_ptr() as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4..7
        msg = _mm_add_epi32(msg1, _mm_loadu_si128(K.as_ptr().add(4) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 8..11
        msg = _mm_add_epi32(msg2, _mm_loadu_si128(K.as_ptr().add(8) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 12..15
        msg = _mm_add_epi32(msg3, _mm_loadu_si128(K.as_ptr().add(12) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        let mut t = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, t);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 16..51 (unrolled 4-round steps via macro)
        macro_rules! round_quad {
            ($k_idx:expr, $m0:ident, $m1:ident, $m2:ident, $m3:ident) => {
                msg = _mm_add_epi32($m0, _mm_loadu_si128(K.as_ptr().add($k_idx) as *const __m128i));
                state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                t = _mm_alignr_epi8($m0, $m3, 4);
                $m1 = _mm_add_epi32($m1, t);
                $m1 = _mm_sha256msg2_epu32($m1, $m0);
                msg = _mm_shuffle_epi32(msg, 0x0E);
                state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
                $m3 = _mm_sha256msg1_epu32($m3, $m0);
            };
        }

        round_quad!(16, msg0, msg1, msg2, msg3);
        round_quad!(20, msg1, msg2, msg3, msg0);
        round_quad!(24, msg2, msg3, msg0, msg1);
        round_quad!(28, msg3, msg0, msg1, msg2);
        round_quad!(32, msg0, msg1, msg2, msg3);
        round_quad!(36, msg1, msg2, msg3, msg0);
        round_quad!(40, msg2, msg3, msg0, msg1);
        round_quad!(44, msg3, msg0, msg1, msg2);
        round_quad!(48, msg0, msg1, msg2, msg3);

        // Rounds 52..55
        msg = _mm_add_epi32(msg1, _mm_loadu_si128(K.as_ptr().add(52) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        t = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, t);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56..59
        msg = _mm_add_epi32(msg2, _mm_loadu_si128(K.as_ptr().add(56) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        t = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, t);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60..63
        msg = _mm_add_epi32(msg3, _mm_loadu_si128(K.as_ptr().add(60) as *const __m128i));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
        offset += 64;
    }

    // Swizzle back to H[0..8]: [a, b, c, d] and [e, f, g, h]
    let tmp = _mm_shuffle_epi32(state0, 0xB1); // [e, f, a, b]
    let s1 = _mm_shuffle_epi32(state1, 0x1B); // [c, d, g, h]
    let h03 = _mm_alignr_epi8(s1, tmp, 8); // [a, b, c, d]
    let h47 = _mm_blend_epi16(tmp, s1, 0xF0); // [e, f, g, h]
    _mm_storeu_si128(h.as_mut_ptr() as *mut __m128i, h03);
    _mm_storeu_si128(h.as_mut_ptr().add(4) as *mut __m128i, h47);
}

#[inline(always)]
fn has_shani() -> bool {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(kani)))]
    {
        return std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse4.1");
    }
    #[cfg(not(all(any(target_arch = "x86", target_arch = "x86_64"), not(kani))))]
    {
        false
    }
}

/// Return the active SHA-256 backend selected at runtime on this CPU.
pub fn sha256_backend_name() -> &'static str {
    if has_shani() {
        "x86_64-sha-ni"
    } else {
        "scalar-portable"
    }
}

/// Compute exact FIPS 180-4 tail block length (`64` or `128`) for remainder `rem_len < 64`.
#[inline]
pub fn sha256_tail_block_len(rem_len: usize) -> usize {
    if rem_len + 9 <= 64 {
        64
    } else {
        128
    }
}

fn sha256_bytes_scalar(data: &[u8]) -> [u8; 32] {
    let mut h = H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let chunks = data.chunks_exact(64);
    let rem = chunks.remainder();
    for chunk in chunks {
        compress_block_scalar(&mut h, chunk);
    }

    let mut tail = [0u8; 128];
    let rem_len = rem.len();
    tail[..rem_len].copy_from_slice(rem);
    tail[rem_len] = 0x80;
    let total_tail = sha256_tail_block_len(rem_len);
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    compress_block_scalar(&mut h, &tail[..64]);
    if total_tail == 128 {
        compress_block_scalar(&mut h, &tail[64..128]);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compute the 32-byte SHA-256 digest of `data` with zero heap allocation.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(kani)))]
    {
        if has_shani() {
            let mut h = H0;
            let bit_len = (data.len() as u64).wrapping_mul(8);
            let full_len = (data.len() / 64) * 64;
            let rem = &data[full_len..];
            let mut tail = [0u8; 128];
            let rem_len = rem.len();
            tail[..rem_len].copy_from_slice(rem);
            tail[rem_len] = 0x80;
            let total_tail = sha256_tail_block_len(rem_len);
            tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
            unsafe {
                if full_len > 0 {
                    compress_blocks_shani(&mut h, &data[..full_len]);
                }
                compress_blocks_shani(&mut h, &tail[..total_tail]);
            }
            let mut out = [0u8; 32];
            for (i, word) in h.iter().enumerate() {
                out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
            }
            return out;
        }
    }
    sha256_bytes_scalar(data)
}

/// Compute lowercase hex-encoded SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fips_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_shani_matches_scalar_exhaustively() {
        let mut buf = Vec::with_capacity(1_048_576);
        for i in 0..1_048_576usize {
            buf.push(((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8);
        }
        for len in 0..=255usize {
            assert_eq!(
                sha256_bytes(&buf[..len]),
                sha256_bytes_scalar(&buf[..len]),
                "SHA-256 mismatch at len={}",
                len
            );
        }
        for len in [4095usize, 4096, 4097, 65535, 65536, 65537, 1_048_576] {
            assert_eq!(
                sha256_bytes(&buf[..len]),
                sha256_bytes_scalar(&buf[..len]),
                "SHA-256 mismatch at len={}",
                len
            );
        }
    }
}
