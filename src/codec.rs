//! Block coders for `f32` (1D, 2D, 3D) and `f64` (2D), in both lossy and reversible modes,
//! plus `fwd_pad` boundary extrapolation for partial 2D blocks.

use crate::bitstream::{BitRead, BitWrite};
use crate::{
    BLOCK_1D_LEN, BLOCK_3D_LEN, BLOCK_LEN, Block, Block1d, Block3d, BlockDouble, Settings,
    power_of_two, power_of_two_f64, x86_f32_to_i32, x86_f64_to_i64,
};

/// Bits of an `f32` exponent, and its bias.
const EXPONENT_BITS_F32: u32 = 8;
const EXPONENT_BIAS_F32: i32 = 127;
const INT_PRECISION_F32: u32 = 32;
const PBITS_F32: u32 = 5;
const NEGABINARY_MASK_32: u32 = 0xaaaa_aaaa;

/// Bits of an `f64` exponent, and its bias.
const EXPONENT_BITS_F64: u32 = 11;
const EXPONENT_BIAS_F64: i32 = 1023;
const INT_PRECISION_F64: u32 = 64;
const PBITS_F64: u32 = 6;
const NEGABINARY_MASK_64: u64 = 0xaaaa_aaaa_aaaa_aaaa;

/// 1D sequency permutation (`perm_1`).
const SEQUENCY_ORDER_1D: [usize; BLOCK_1D_LEN] = [0, 1, 2, 3];

/// 2D sequency permutation (`perm_2`): by `i + j`, then `i² + j²`, then `(i, j)` descending.
const SEQUENCY_ORDER_2D: [usize; BLOCK_LEN] =
    [0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15];

/// 3D sequency permutation (`perm_3`): by `i + j + k`, then `i² + j² + k²`, then `(i, j, k)`
/// descending, matching `src/share/perm.c` in zfp.
const SEQUENCY_ORDER_3D: [usize; BLOCK_3D_LEN] = build_sequency_order_3d();

const fn build_sequency_order_3d() -> [usize; BLOCK_3D_LEN] {
    let mut keys = [0u32; BLOCK_3D_LEN];
    let mut order = [0usize; BLOCK_3D_LEN];
    let mut idx = 0;
    while idx < BLOCK_3D_LEN {
        let i = (idx & 3) as u32;
        let j = ((idx >> 2) & 3) as u32;
        let k = ((idx >> 4) & 3) as u32;
        let sum = i + j + k;
        let norm = i * i + j * j + k * k;
        // Pack (sum, norm, 3 - i, 3 - j, 3 - k) into an ascending sort key.
        keys[idx] = (sum << 16) | (norm << 8) | ((3 - i) << 4) | ((3 - j) << 2) | (3 - k);
        order[idx] = idx;
        idx += 1;
    }
    // Insertion sort over the 64 entries at compile time.
    let mut a = 1;
    while a < BLOCK_3D_LEN {
        let key = keys[a];
        let val = order[a];
        let mut b = a;
        while b > 0 && keys[b - 1] > key {
            keys[b] = keys[b - 1];
            order[b] = order[b - 1];
            b -= 1;
        }
        keys[b] = key;
        order[b] = val;
        a += 1;
    }
    order
}

// ============================================================================
// Public-crate entry points for 1D, 2D, 3D f32 and 2D f64
// ============================================================================

/// Codes a 2D `f32` block into `stream` and returns the bits written.
pub(crate) fn encode_block<W: BitWrite>(settings: &Settings, stream: &mut W, block: &Block) -> u32 {
    if settings.is_reversible() {
        return encode_block_reversible_f32::<W, BLOCK_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_2D,
            rev_forward_transform_2d_i32,
        );
    }
    encode_block_lossy_f32::<W, BLOCK_LEN>(
        settings,
        stream,
        block,
        2,
        &SEQUENCY_ORDER_2D,
        forward_transform_2d_i32,
        true,
    )
}

/// Decodes a 2D `f32` block from `stream` into `block` and returns the bits read.
pub(crate) fn decode_block<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut Block,
) -> u32 {
    if settings.is_reversible() {
        return decode_block_reversible_f32::<R, BLOCK_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_2D,
            rev_inverse_transform_2d_i32,
        );
    }
    decode_block_lossy_f32::<R, BLOCK_LEN>(
        settings,
        stream,
        block,
        2,
        &SEQUENCY_ORDER_2D,
        inverse_transform_2d_i32,
        true,
    )
}

/// Codes a 1D `f32` block (`zfp_encode_block_float_1`) and returns the bits written.
pub(crate) fn encode_block_1d<W: BitWrite>(
    settings: &Settings,
    stream: &mut W,
    block: &Block1d,
) -> u32 {
    if settings.is_reversible() {
        return encode_block_reversible_f32::<W, BLOCK_1D_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_1D,
            rev_forward_transform_1d_i32,
        );
    }
    encode_block_lossy_f32::<W, BLOCK_1D_LEN>(
        settings,
        stream,
        block,
        1,
        &SEQUENCY_ORDER_1D,
        forward_transform_1d_i32,
        false,
    )
}

/// Decodes a 1D `f32` block (`zfp_decode_block_float_1`) and returns the bits read.
pub(crate) fn decode_block_1d<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut Block1d,
) -> u32 {
    if settings.is_reversible() {
        return decode_block_reversible_f32::<R, BLOCK_1D_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_1D,
            rev_inverse_transform_1d_i32,
        );
    }
    decode_block_lossy_f32::<R, BLOCK_1D_LEN>(
        settings,
        stream,
        block,
        1,
        &SEQUENCY_ORDER_1D,
        inverse_transform_1d_i32,
        false,
    )
}

/// Codes a 3D `f32` block (`zfp_encode_block_float_3`) and returns the bits written.
pub(crate) fn encode_block_3d<W: BitWrite>(
    settings: &Settings,
    stream: &mut W,
    block: &Block3d,
) -> u32 {
    if settings.is_reversible() {
        return encode_block_reversible_f32::<W, BLOCK_3D_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_3D,
            rev_forward_transform_3d_i32,
        );
    }
    encode_block_lossy_f32::<W, BLOCK_3D_LEN>(
        settings,
        stream,
        block,
        3,
        &SEQUENCY_ORDER_3D,
        forward_transform_3d_i32,
        false,
    )
}

/// Decodes a 3D `f32` block (`zfp_decode_block_float_3`) and returns the bits read.
pub(crate) fn decode_block_3d<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut Block3d,
) -> u32 {
    if settings.is_reversible() {
        return decode_block_reversible_f32::<R, BLOCK_3D_LEN>(
            settings,
            stream,
            block,
            &SEQUENCY_ORDER_3D,
            rev_inverse_transform_3d_i32,
        );
    }
    decode_block_lossy_f32::<R, BLOCK_3D_LEN>(
        settings,
        stream,
        block,
        3,
        &SEQUENCY_ORDER_3D,
        inverse_transform_3d_i32,
        false,
    )
}

/// Codes a 2D `f64` block (`zfp_encode_block_double_2`) and returns the bits written.
pub(crate) fn encode_block_double<W: BitWrite>(
    settings: &Settings,
    stream: &mut W,
    block: &BlockDouble,
) -> u32 {
    if settings.is_reversible() {
        return encode_block_reversible_f64(settings, stream, block);
    }
    encode_block_lossy_f64(settings, stream, block)
}

/// Decodes a 2D `f64` block (`zfp_decode_block_double_2`) and returns the bits read.
pub(crate) fn decode_block_double<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut BlockDouble,
) -> u32 {
    if settings.is_reversible() {
        return decode_block_reversible_f64(settings, stream, block);
    }
    decode_block_lossy_f64(settings, stream, block)
}

// ============================================================================
// Partial 2D block boundary extrapolation (`fwd_pad`)
// ============================================================================

/// Extrapolates a partial 1D line of `n` (`1..=3`) values spaced by `stride` into a full
/// 4-element line using symmetric reflection (`fwd_pad`), avoiding out-of-range float
/// arithmetic while annihilating high-frequency transform coefficients.
#[inline]
pub(crate) fn fwd_pad_line(block: &mut Block, start: usize, n: usize, stride: usize) {
    match n {
        1 => {
            let v0 = block[start];
            block[start + stride] = v0;
            block[start + 2 * stride] = v0;
            block[start + 3 * stride] = v0;
        }
        2 => {
            block[start + 2 * stride] = block[start + stride];
            block[start + 3 * stride] = block[start];
        }
        3 => {
            block[start + 3 * stride] = block[start + stride];
        }
        _ => {}
    }
}

/// Gathers an `nx` × `ny` (`1 <= nx, ny <= 4`) strided patch from `field` into a 4 × 4
/// [`Block`] and pads partial rows and columns with [`fwd_pad_line`].
pub(crate) fn gather_partial_2d(
    field: &[f32],
    base: usize,
    nx: usize,
    ny: usize,
    stride_x: usize,
    stride_y: usize,
) -> Block {
    let mut block = [0.0f32; BLOCK_LEN];
    for dy in 0..ny {
        let row_offset = base + dy * stride_y;
        for dx in 0..nx {
            block[dy * 4 + dx] = field[row_offset + dx * stride_x];
        }
        if nx < 4 {
            fwd_pad_line(&mut block, dy * 4, nx, 1);
        }
    }
    if ny < 4 {
        for dx in 0..4 {
            fwd_pad_line(&mut block, dx, ny, 4);
        }
    }
    block
}

// ============================================================================
// Lossy f32 coder (1D, 2D, 3D)
// ============================================================================

fn encode_block_lossy_f32<W: BitWrite, const N: usize>(
    settings: &Settings,
    stream: &mut W,
    block: &[f32; N],
    dimensions: i32,
    perm: &[usize; N],
    transform: fn(&mut [i32; N]),
    use_swar_16x32: bool,
) -> u32 {
    let header_bits = 1 + EXPONENT_BITS_F32;
    if settings.max_bits < header_bits {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits.min(settings.max_bits), 1);
    }

    let max_exponent = block_exponent_f32(block);
    let prec = precision(max_exponent, settings, dimensions);
    let biased_exponent = if prec == 0 {
        0
    } else {
        (max_exponent + EXPONENT_BIAS_F32) as u32
    };

    if biased_exponent == 0 {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits, 1);
    }

    stream.write_bits(u64::from(2 * biased_exponent + 1), header_bits);

    let scale = power_of_two(30 - max_exponent);
    let mut ints = block.map(|value| x86_f32_to_i32(scale * value));
    transform(&mut ints);
    let coefficients = perm.map(|at| to_negabinary_32(ints[at]));

    let min_bits = settings.min_bits.saturating_sub(header_bits);
    let max_bits = settings.max_bits - header_bits;
    let lowest = INT_PRECISION_F32.saturating_sub(prec);

    let bits = if use_swar_16x32 && N == BLOCK_LEN {
        let mut coeff16 = [0u32; BLOCK_LEN];
        coeff16.copy_from_slice(&coefficients);
        let planes16 = transpose_16x32(&coeff16);
        let planes64 = planes16.map(u64::from);
        if is_rate_limited(N, max_bits, prec) {
            encode_plane_slice_limited(
                stream,
                N as u32,
                max_bits,
                lowest,
                INT_PRECISION_F32,
                &planes64,
            )
        } else {
            encode_plane_slice(stream, N as u32, lowest, INT_PRECISION_F32, &planes64)
        }
    } else {
        let planes64: [u64; 32] =
            core::array::from_fn(|p| extract_bit_plane_32(&coefficients, p as u32));
        if is_rate_limited(N, max_bits, prec) {
            encode_plane_slice_limited(
                stream,
                N as u32,
                max_bits,
                lowest,
                INT_PRECISION_F32,
                &planes64,
            )
        } else {
            encode_plane_slice(stream, N as u32, lowest, INT_PRECISION_F32, &planes64)
        }
    };

    header_bits + pad_to_min_bits(stream, min_bits, bits)
}

fn decode_block_lossy_f32<R: BitRead, const N: usize>(
    settings: &Settings,
    stream: &mut R,
    block: &mut [f32; N],
    dimensions: i32,
    perm: &[usize; N],
    inv_transform: fn(&mut [i32; N]),
    use_swar_16x32: bool,
) -> u32 {
    let header_bits = 1 + EXPONENT_BITS_F32;
    if settings.max_bits < header_bits {
        let _ = stream.read_bit();
        *block = [0.0; N];
        return skip_to_min_bits(stream, settings.min_bits.min(settings.max_bits), 1);
    }

    if !stream.read_bit() {
        *block = [0.0; N];
        return skip_to_min_bits(stream, settings.min_bits, 1);
    }

    let max_exponent = stream.read_bits(EXPONENT_BITS_F32) as i32 - EXPONENT_BIAS_F32;
    let prec = precision(max_exponent, settings, dimensions);
    let min_bits = settings.min_bits.saturating_sub(header_bits);
    let max_bits = settings.max_bits - header_bits;
    let lowest = INT_PRECISION_F32.saturating_sub(prec);

    let mut planes64 = [0u64; 32];
    let mut bits = if is_rate_limited(N, max_bits, prec) {
        decode_plane_slice_limited(
            stream,
            N as u32,
            max_bits,
            lowest,
            INT_PRECISION_F32,
            &mut planes64,
        )
    } else {
        decode_plane_slice(stream, N as u32, lowest, INT_PRECISION_F32, &mut planes64)
    };
    bits = skip_to_min_bits(stream, min_bits, bits);

    let mut ints = [0i32; N];
    if use_swar_16x32 && N == BLOCK_LEN {
        let planes16 = planes64.map(|p| p as u16);
        let coeff16 = transpose_32x16(&planes16);
        for (&coefficient, &at) in coeff16.iter().zip(perm) {
            ints[at] = from_negabinary_32(coefficient);
        }
    } else {
        let mut coefficients = [0u32; N];
        for p in lowest..INT_PRECISION_F32 {
            deposit_bit_plane_32(&mut coefficients, p, planes64[p as usize]);
        }
        for (&coefficient, &at) in coefficients.iter().zip(perm) {
            ints[at] = from_negabinary_32(coefficient);
        }
    }

    inv_transform(&mut ints);
    let scale = power_of_two(max_exponent - 30);
    *block = ints.map(|int| scale * int as f32);
    header_bits + bits
}

// ============================================================================
// Lossy 2D f64 coder
// ============================================================================

fn encode_block_lossy_f64<W: BitWrite>(
    settings: &Settings,
    stream: &mut W,
    block: &BlockDouble,
) -> u32 {
    let header_bits = 1 + EXPONENT_BITS_F64;
    if settings.max_bits < header_bits {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits.min(settings.max_bits), 1);
    }

    let max_exponent = block_exponent_f64(block);
    let prec = precision(max_exponent, settings, 2);
    let biased_exponent = if prec == 0 {
        0
    } else {
        (max_exponent + EXPONENT_BIAS_F64) as u32
    };

    if biased_exponent == 0 {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits, 1);
    }

    stream.write_bits(u64::from(2 * biased_exponent + 1), header_bits);

    let scale = power_of_two_f64(62 - max_exponent);
    let mut ints = block.map(|value| x86_f64_to_i64(scale * value));
    forward_transform_2d_i64(&mut ints);
    let coefficients = SEQUENCY_ORDER_2D.map(|at| to_negabinary_64(ints[at]));

    let min_bits = settings.min_bits.saturating_sub(header_bits);
    let max_bits = settings.max_bits - header_bits;
    let lowest = INT_PRECISION_F64.saturating_sub(prec);
    let planes64 = transpose_16x64(&coefficients);

    let bits = if is_rate_limited(BLOCK_LEN, max_bits, prec) {
        encode_plane_slice_limited(
            stream,
            BLOCK_LEN as u32,
            max_bits,
            lowest,
            INT_PRECISION_F64,
            &planes64,
        )
    } else {
        encode_plane_slice(
            stream,
            BLOCK_LEN as u32,
            lowest,
            INT_PRECISION_F64,
            &planes64,
        )
    };

    header_bits + pad_to_min_bits(stream, min_bits, bits)
}

fn decode_block_lossy_f64<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut BlockDouble,
) -> u32 {
    let header_bits = 1 + EXPONENT_BITS_F64;
    if settings.max_bits < header_bits {
        let _ = stream.read_bit();
        *block = [0.0; BLOCK_LEN];
        return skip_to_min_bits(stream, settings.min_bits.min(settings.max_bits), 1);
    }

    if !stream.read_bit() {
        *block = [0.0; BLOCK_LEN];
        return skip_to_min_bits(stream, settings.min_bits, 1);
    }

    let max_exponent = stream.read_bits(EXPONENT_BITS_F64) as i32 - EXPONENT_BIAS_F64;
    let prec = precision(max_exponent, settings, 2);
    let min_bits = settings.min_bits.saturating_sub(header_bits);
    let max_bits = settings.max_bits - header_bits;
    let lowest = INT_PRECISION_F64.saturating_sub(prec);

    let mut planes64 = [0u64; 64];
    let mut bits = if is_rate_limited(BLOCK_LEN, max_bits, prec) {
        decode_plane_slice_limited(
            stream,
            BLOCK_LEN as u32,
            max_bits,
            lowest,
            INT_PRECISION_F64,
            &mut planes64,
        )
    } else {
        decode_plane_slice(
            stream,
            BLOCK_LEN as u32,
            lowest,
            INT_PRECISION_F64,
            &mut planes64,
        )
    };
    bits = skip_to_min_bits(stream, min_bits, bits);

    let coeff64 = transpose_64x16(&planes64);
    let mut ints = [0i64; BLOCK_LEN];
    for (&coefficient, &at) in coeff64.iter().zip(&SEQUENCY_ORDER_2D) {
        ints[at] = from_negabinary_64(coefficient);
    }
    inverse_transform_2d_i64(&mut ints);

    let scale = power_of_two_f64(max_exponent - 62);
    *block = ints.map(|int| scale * int as f64);
    header_bits + bits
}

// ============================================================================
// Reversible (bit-exact lossless) f32 and f64 coders
// ============================================================================

/// Bijective sign-magnitude <-> ordered signed-integer involution on 32-bit IEEE-754 floats.
/// `+0.0` (`0x0000_0000`) maps to `0`, `-0.0` (`0x8000_0000`) maps to `-1`, and every
/// `NaN`, infinity, and subnormal bit pattern round-trips bit-for-bit when applied twice.
#[inline]
fn ieee_f32_involution(bits: u32) -> u32 {
    let mask = ((bits as i32) >> 31) as u32 & 0x7fff_ffff;
    bits ^ mask
}

/// Bijective sign-magnitude <-> ordered signed-integer involution on 64-bit IEEE-754 doubles.
#[inline]
fn ieee_f64_involution(bits: u64) -> u64 {
    let mask = ((bits as i64) >> 63) as u64 & 0x7fff_ffff_ffff_ffff;
    bits ^ mask
}

fn try_lossless_bfp_f32<const N: usize>(block: &[f32; N]) -> Option<(u32, [i32; N])> {
    if block
        .iter()
        .any(|v| !v.is_finite() || (v.to_bits() == 0x8000_0000))
    {
        return None;
    }
    let max_exponent = block_exponent_f32(block);
    if max_exponent <= -EXPONENT_BIAS_F32 {
        return None;
    }
    let biased = (max_exponent + EXPONENT_BIAS_F32) as u32;
    let scale_fwd = power_of_two(30 - max_exponent);
    let scale_inv = power_of_two(max_exponent - 30);
    let ints = block.map(|v| x86_f32_to_i32(scale_fwd * v));
    for (&orig, &q) in block.iter().zip(&ints) {
        if (scale_inv * q as f32).to_bits() != orig.to_bits() {
            return None;
        }
    }
    Some((biased, ints))
}

fn try_lossless_bfp_f64(block: &BlockDouble) -> Option<(u32, [i64; BLOCK_LEN])> {
    if block
        .iter()
        .any(|v| !v.is_finite() || (v.to_bits() == 0x8000_0000_0000_0000))
    {
        return None;
    }
    let max_exponent = block_exponent_f64(block);
    if max_exponent <= -EXPONENT_BIAS_F64 {
        return None;
    }
    let biased = (max_exponent + EXPONENT_BIAS_F64) as u32;
    let scale_fwd = power_of_two_f64(62 - max_exponent);
    let scale_inv = power_of_two_f64(max_exponent - 62);
    let ints = block.map(|v| x86_f64_to_i64(scale_fwd * v));
    for (&orig, &q) in block.iter().zip(&ints) {
        if (scale_inv * q as f64).to_bits() != orig.to_bits() {
            return None;
        }
    }
    Some((biased, ints))
}

fn encode_block_reversible_f32<W: BitWrite, const N: usize>(
    settings: &Settings,
    stream: &mut W,
    block: &[f32; N],
    perm: &[usize; N],
    rev_transform: fn(&mut [i32; N]),
) -> u32 {
    // Only an all-+0.0 block takes the single-bit zero shortcut (`-0.0` is preserved!).
    if block.iter().all(|v| v.to_bits() == 0) {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits, 1);
    }

    stream.write_bit(true);
    let (header_bits, mut ints) =
        if let Some((biased_exponent, bfp_ints)) = try_lossless_bfp_f32(block) {
            stream.write_bit(true);
            stream.write_bits(u64::from(biased_exponent), EXPONENT_BITS_F32);
            (1 + 1 + EXPONENT_BITS_F32, bfp_ints)
        } else {
            stream.write_bit(false);
            let punned = block.map(|v| ieee_f32_involution(v.to_bits()) as i32);
            (2, punned)
        };

    rev_transform(&mut ints);
    let coefficients = perm.map(|at| to_negabinary_32(ints[at]));
    let or_all = coefficients.iter().fold(0u32, |acc, &c| acc | c);
    debug_assert!(or_all != 0);
    let lowest = or_all
        .trailing_zeros()
        .max(INT_PRECISION_F32.saturating_sub(settings.max_precision));
    let prec = INT_PRECISION_F32 - lowest;
    stream.write_bits(u64::from(lowest), PBITS_F32);
    let used_header = header_bits + PBITS_F32;

    let planes64: [u64; 32] = if N == BLOCK_LEN {
        let mut coeff16 = [0u32; BLOCK_LEN];
        coeff16.copy_from_slice(&coefficients);
        transpose_16x32(&coeff16).map(u64::from)
    } else {
        core::array::from_fn(|p| extract_bit_plane_32(&coefficients, p as u32))
    };

    let max_plane_bits = settings.max_bits.saturating_sub(used_header);
    let plane_bits = if is_rate_limited(N, max_plane_bits, prec) {
        encode_plane_slice_limited(
            stream,
            N as u32,
            max_plane_bits,
            lowest,
            INT_PRECISION_F32,
            &planes64,
        )
    } else {
        encode_plane_slice(stream, N as u32, lowest, INT_PRECISION_F32, &planes64)
    };
    let total = used_header + plane_bits;
    pad_to_min_bits(stream, settings.min_bits, total)
}

fn decode_block_reversible_f32<R: BitRead, const N: usize>(
    settings: &Settings,
    stream: &mut R,
    block: &mut [f32; N],
    perm: &[usize; N],
    rev_inv_transform: fn(&mut [i32; N]),
) -> u32 {
    if !stream.read_bit() {
        *block = [0.0; N];
        return skip_to_min_bits(stream, settings.min_bits, 1);
    }

    let is_bfp = stream.read_bit();
    let (header_bits, max_exponent) = if is_bfp {
        let exp = stream.read_bits(EXPONENT_BITS_F32) as i32 - EXPONENT_BIAS_F32;
        (1 + 1 + EXPONENT_BITS_F32, exp)
    } else {
        (2, 0)
    };

    let lowest = (stream.read_bits(PBITS_F32) as u32)
        .max(INT_PRECISION_F32.saturating_sub(settings.max_precision));
    let prec = INT_PRECISION_F32 - lowest;
    let used_header = header_bits + PBITS_F32;
    let max_plane_bits = settings.max_bits.saturating_sub(used_header);

    let mut planes64 = [0u64; 32];
    let plane_bits = if is_rate_limited(N, max_plane_bits, prec) {
        decode_plane_slice_limited(
            stream,
            N as u32,
            max_plane_bits,
            lowest,
            INT_PRECISION_F32,
            &mut planes64,
        )
    } else {
        decode_plane_slice(stream, N as u32, lowest, INT_PRECISION_F32, &mut planes64)
    };
    let total = skip_to_min_bits(stream, settings.min_bits, used_header + plane_bits);

    let mut ints = [0i32; N];
    if N == BLOCK_LEN {
        let planes16 = planes64.map(|p| p as u16);
        let coeff16 = transpose_32x16(&planes16);
        for (&coefficient, &at) in coeff16.iter().zip(perm) {
            ints[at] = from_negabinary_32(coefficient);
        }
    } else {
        let mut coefficients = [0u32; N];
        for p in lowest..INT_PRECISION_F32 {
            deposit_bit_plane_32(&mut coefficients, p, planes64[p as usize]);
        }
        for (&coefficient, &at) in coefficients.iter().zip(perm) {
            ints[at] = from_negabinary_32(coefficient);
        }
    }

    rev_inv_transform(&mut ints);
    if is_bfp {
        let scale = power_of_two(max_exponent - 30);
        *block = ints.map(|q| scale * q as f32);
    } else {
        *block = ints.map(|q| f32::from_bits(ieee_f32_involution(q as u32)));
    }
    total
}

fn encode_block_reversible_f64<W: BitWrite>(
    settings: &Settings,
    stream: &mut W,
    block: &BlockDouble,
) -> u32 {
    if block.iter().all(|v| v.to_bits() == 0) {
        stream.write_bit(false);
        return pad_to_min_bits(stream, settings.min_bits, 1);
    }

    stream.write_bit(true);
    let (header_bits, mut ints) =
        if let Some((biased_exponent, bfp_ints)) = try_lossless_bfp_f64(block) {
            stream.write_bit(true);
            stream.write_bits(u64::from(biased_exponent), EXPONENT_BITS_F64);
            (1 + 1 + EXPONENT_BITS_F64, bfp_ints)
        } else {
            stream.write_bit(false);
            let punned = block.map(|v| ieee_f64_involution(v.to_bits()) as i64);
            (2, punned)
        };

    rev_forward_transform_2d_i64(&mut ints);
    let coefficients = SEQUENCY_ORDER_2D.map(|at| to_negabinary_64(ints[at]));
    let or_all = coefficients.iter().fold(0u64, |acc, &c| acc | c);
    debug_assert!(or_all != 0);
    let lowest = or_all
        .trailing_zeros()
        .max(INT_PRECISION_F64.saturating_sub(settings.max_precision));
    let prec = INT_PRECISION_F64 - lowest;
    stream.write_bits(u64::from(lowest), PBITS_F64);
    let used_header = header_bits + PBITS_F64;

    let planes64 = transpose_16x64(&coefficients);
    let max_plane_bits = settings.max_bits.saturating_sub(used_header);
    let plane_bits = if is_rate_limited(BLOCK_LEN, max_plane_bits, prec) {
        encode_plane_slice_limited(
            stream,
            BLOCK_LEN as u32,
            max_plane_bits,
            lowest,
            INT_PRECISION_F64,
            &planes64,
        )
    } else {
        encode_plane_slice(
            stream,
            BLOCK_LEN as u32,
            lowest,
            INT_PRECISION_F64,
            &planes64,
        )
    };
    pad_to_min_bits(stream, settings.min_bits, used_header + plane_bits)
}

fn decode_block_reversible_f64<R: BitRead>(
    settings: &Settings,
    stream: &mut R,
    block: &mut BlockDouble,
) -> u32 {
    if !stream.read_bit() {
        *block = [0.0; BLOCK_LEN];
        return skip_to_min_bits(stream, settings.min_bits, 1);
    }

    let is_bfp = stream.read_bit();
    let (header_bits, max_exponent) = if is_bfp {
        let exp = stream.read_bits(EXPONENT_BITS_F64) as i32 - EXPONENT_BIAS_F64;
        (1 + 1 + EXPONENT_BITS_F64, exp)
    } else {
        (2, 0)
    };

    let lowest = (stream.read_bits(PBITS_F64) as u32)
        .max(INT_PRECISION_F64.saturating_sub(settings.max_precision));
    let prec = INT_PRECISION_F64 - lowest;
    let used_header = header_bits + PBITS_F64;
    let max_plane_bits = settings.max_bits.saturating_sub(used_header);

    let mut planes64 = [0u64; 64];
    let plane_bits = if is_rate_limited(BLOCK_LEN, max_plane_bits, prec) {
        decode_plane_slice_limited(
            stream,
            BLOCK_LEN as u32,
            max_plane_bits,
            lowest,
            INT_PRECISION_F64,
            &mut planes64,
        )
    } else {
        decode_plane_slice(
            stream,
            BLOCK_LEN as u32,
            lowest,
            INT_PRECISION_F64,
            &mut planes64,
        )
    };
    let total = skip_to_min_bits(stream, settings.min_bits, used_header + plane_bits);

    let coeff64 = transpose_64x16(&planes64);
    let mut ints = [0i64; BLOCK_LEN];
    for (&coefficient, &at) in coeff64.iter().zip(&SEQUENCY_ORDER_2D) {
        ints[at] = from_negabinary_64(coefficient);
    }

    rev_inverse_transform_2d_i64(&mut ints);
    if is_bfp {
        let scale = power_of_two_f64(max_exponent - 62);
        *block = ints.map(|q| scale * q as f64);
    } else {
        *block = ints.map(|q| f64::from_bits(ieee_f64_involution(q as u64)));
    }
    total
}

// ============================================================================
// Exponents, precision, and padding helpers
// ============================================================================

#[inline]
fn pad_to_min_bits<W: BitWrite>(stream: &mut W, min_bits: u32, bits: u32) -> u32 {
    if min_bits > bits {
        stream.pad(min_bits - bits);
        min_bits
    } else {
        bits
    }
}

#[inline]
fn skip_to_min_bits<R: BitRead>(stream: &mut R, min_bits: u32, bits: u32) -> u32 {
    if min_bits > bits {
        stream.skip(min_bits - bits);
        min_bits
    } else {
        bits
    }
}

/// The bit planes to code for a `dimensions`-D block whose largest exponent is `max_exponent`
/// (`MIN(maxprec, MAX(0, maxexp - minexp + 2 * dims + 2))`).
#[inline]
fn precision(max_exponent: i32, settings: &Settings, dimensions: i32) -> u32 {
    let planes = (max_exponent - settings.min_exponent + 2 * dimensions + 2).max(0) as u32;
    settings.max_precision.min(planes)
}

fn block_exponent_f32<const N: usize>(block: &[f32; N]) -> i32 {
    let max = block
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, |max, value| if max < value { value } else { max });
    if max > 0.0 {
        match max.to_bits() >> 23 {
            0xff => 0,
            biased => (biased as i32 - 126).max(1 - EXPONENT_BIAS_F32),
        }
    } else {
        -EXPONENT_BIAS_F32
    }
}

fn block_exponent_f64(block: &BlockDouble) -> i32 {
    let max = block
        .iter()
        .map(|value| value.abs())
        .fold(0.0f64, |max, value| if max < value { value } else { max });
    if max > 0.0 {
        match max.to_bits() >> 52 {
            0x7ff => 0,
            biased => (biased as i32 - 1022).max(1 - EXPONENT_BIAS_F64),
        }
    } else {
        -EXPONENT_BIAS_F64
    }
}

#[inline]
fn is_rate_limited(len: usize, max_bits: u32, prec: u32) -> bool {
    (prec + 1).saturating_mul(len as u32).saturating_sub(1) > max_bits
}

#[inline]
fn to_negabinary_32(value: i32) -> u32 {
    (value as u32).wrapping_add(NEGABINARY_MASK_32) ^ NEGABINARY_MASK_32
}

#[inline]
fn from_negabinary_32(value: u32) -> i32 {
    (value ^ NEGABINARY_MASK_32).wrapping_sub(NEGABINARY_MASK_32) as i32
}

#[inline]
fn to_negabinary_64(value: i64) -> u64 {
    (value as u64).wrapping_add(NEGABINARY_MASK_64) ^ NEGABINARY_MASK_64
}

#[inline]
fn from_negabinary_64(value: u64) -> i64 {
    (value ^ NEGABINARY_MASK_64).wrapping_sub(NEGABINARY_MASK_64) as i64
}

// ============================================================================
// Lossy and reversible lifting transforms (1D, 2D, 3D i32 and 2D i64)
// ============================================================================

fn forward_transform_1d_i32(ints: &mut [i32; BLOCK_1D_LEN]) {
    forward_lift_i32(ints, 0, 1);
}

fn inverse_transform_1d_i32(ints: &mut [i32; BLOCK_1D_LEN]) {
    inverse_lift_i32(ints, 0, 1);
}

fn forward_transform_2d_i32(ints: &mut [i32; BLOCK_LEN]) {
    for row in 0..4 {
        forward_lift_i32(ints, 4 * row, 1);
    }
    for column in 0..4 {
        forward_lift_i32(ints, column, 4);
    }
}

fn inverse_transform_2d_i32(ints: &mut [i32; BLOCK_LEN]) {
    for column in 0..4 {
        inverse_lift_i32(ints, column, 4);
    }
    for row in 0..4 {
        inverse_lift_i32(ints, 4 * row, 1);
    }
}

fn forward_transform_3d_i32(ints: &mut [i32; BLOCK_3D_LEN]) {
    for z in 0..4 {
        for y in 0..4 {
            forward_lift_i32(ints, 16 * z + 4 * y, 1);
        }
    }
    for z in 0..4 {
        for x in 0..4 {
            forward_lift_i32(ints, 16 * z + x, 4);
        }
    }
    for y in 0..4 {
        for x in 0..4 {
            forward_lift_i32(ints, 4 * y + x, 16);
        }
    }
}

fn inverse_transform_3d_i32(ints: &mut [i32; BLOCK_3D_LEN]) {
    for y in 0..4 {
        for x in 0..4 {
            inverse_lift_i32(ints, 4 * y + x, 16);
        }
    }
    for z in 0..4 {
        for x in 0..4 {
            inverse_lift_i32(ints, 16 * z + x, 4);
        }
    }
    for z in 0..4 {
        for y in 0..4 {
            inverse_lift_i32(ints, 16 * z + 4 * y, 1);
        }
    }
}

fn forward_transform_2d_i64(ints: &mut [i64; BLOCK_LEN]) {
    for row in 0..4 {
        forward_lift_i64(ints, 4 * row, 1);
    }
    for column in 0..4 {
        forward_lift_i64(ints, column, 4);
    }
}

fn inverse_transform_2d_i64(ints: &mut [i64; BLOCK_LEN]) {
    for column in 0..4 {
        inverse_lift_i64(ints, column, 4);
    }
    for row in 0..4 {
        inverse_lift_i64(ints, 4 * row, 1);
    }
}

fn rev_forward_transform_1d_i32(ints: &mut [i32; BLOCK_1D_LEN]) {
    rev_forward_lift_i32(ints, 0, 1);
}

fn rev_inverse_transform_1d_i32(ints: &mut [i32; BLOCK_1D_LEN]) {
    rev_inverse_lift_i32(ints, 0, 1);
}

fn rev_forward_transform_2d_i32(ints: &mut [i32; BLOCK_LEN]) {
    for row in 0..4 {
        rev_forward_lift_i32(ints, 4 * row, 1);
    }
    for column in 0..4 {
        rev_forward_lift_i32(ints, column, 4);
    }
}

fn rev_inverse_transform_2d_i32(ints: &mut [i32; BLOCK_LEN]) {
    for column in 0..4 {
        rev_inverse_lift_i32(ints, column, 4);
    }
    for row in 0..4 {
        rev_inverse_lift_i32(ints, 4 * row, 1);
    }
}

fn rev_forward_transform_3d_i32(ints: &mut [i32; BLOCK_3D_LEN]) {
    for z in 0..4 {
        for y in 0..4 {
            rev_forward_lift_i32(ints, 16 * z + 4 * y, 1);
        }
    }
    for z in 0..4 {
        for x in 0..4 {
            rev_forward_lift_i32(ints, 16 * z + x, 4);
        }
    }
    for y in 0..4 {
        for x in 0..4 {
            rev_forward_lift_i32(ints, 4 * y + x, 16);
        }
    }
}

fn rev_inverse_transform_3d_i32(ints: &mut [i32; BLOCK_3D_LEN]) {
    for y in 0..4 {
        for x in 0..4 {
            rev_inverse_lift_i32(ints, 4 * y + x, 16);
        }
    }
    for z in 0..4 {
        for x in 0..4 {
            rev_inverse_lift_i32(ints, 16 * z + x, 4);
        }
    }
    for z in 0..4 {
        for y in 0..4 {
            rev_inverse_lift_i32(ints, 16 * z + 4 * y, 1);
        }
    }
}

fn rev_forward_transform_2d_i64(ints: &mut [i64; BLOCK_LEN]) {
    for row in 0..4 {
        rev_forward_lift_i64(ints, 4 * row, 1);
    }
    for column in 0..4 {
        rev_forward_lift_i64(ints, column, 4);
    }
}

fn rev_inverse_transform_2d_i64(ints: &mut [i64; BLOCK_LEN]) {
    for column in 0..4 {
        rev_inverse_lift_i64(ints, column, 4);
    }
    for row in 0..4 {
        rev_inverse_lift_i64(ints, 4 * row, 1);
    }
}

#[inline]
fn forward_lift_i32<const N: usize>(ints: &mut [i32; N], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    x = x.wrapping_add(w) >> 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y) >> 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z) >> 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y) >> 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

#[inline]
fn inverse_lift_i32<const N: usize>(ints: &mut [i32; N], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    w = (w << 1).wrapping_sub(y);
    z = z.wrapping_add(x);
    x = (x << 1).wrapping_sub(z);
    y = y.wrapping_add(z);
    z = (z << 1).wrapping_sub(y);
    w = w.wrapping_add(x);
    x = (x << 1).wrapping_sub(w);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

#[inline]
fn forward_lift_i64(ints: &mut [i64; BLOCK_LEN], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    x = x.wrapping_add(w) >> 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y) >> 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z) >> 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y) >> 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

#[inline]
fn inverse_lift_i64(ints: &mut [i64; BLOCK_LEN], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    w = (w << 1).wrapping_sub(y);
    z = z.wrapping_add(x);
    x = (x << 1).wrapping_sub(z);
    y = y.wrapping_add(z);
    z = (z << 1).wrapping_sub(y);
    w = w.wrapping_add(x);
    x = (x << 1).wrapping_sub(w);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

/// Strictly bijective modulo `2^32` reversible forward lifting (`rev_fwd_lift`).
#[inline]
fn rev_forward_lift_i32<const N: usize>(ints: &mut [i32; N], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    w = w.wrapping_sub(x);
    x = x.wrapping_add(w >> 1);
    y = y.wrapping_sub(z);
    z = z.wrapping_add(y >> 1);
    z = z.wrapping_sub(x);
    x = x.wrapping_add(z >> 1);
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

/// Exact inverse of [`rev_forward_lift_i32`] (`rev_inv_lift`).
#[inline]
fn rev_inverse_lift_i32<const N: usize>(ints: &mut [i32; N], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    x = x.wrapping_sub(z >> 1);
    z = z.wrapping_add(x);
    z = z.wrapping_sub(y >> 1);
    y = y.wrapping_add(z);
    x = x.wrapping_sub(w >> 1);
    w = w.wrapping_add(x);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

#[inline]
fn rev_forward_lift_i64(ints: &mut [i64; BLOCK_LEN], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    w = w.wrapping_sub(x);
    x = x.wrapping_add(w >> 1);
    y = y.wrapping_sub(z);
    z = z.wrapping_add(y >> 1);
    z = z.wrapping_sub(x);
    x = x.wrapping_add(z >> 1);
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

#[inline]
fn rev_inverse_lift_i64(ints: &mut [i64; BLOCK_LEN], start: usize, stride: usize) {
    let at = [
        start,
        start + stride,
        start + 2 * stride,
        start + 3 * stride,
    ];
    let [mut x, mut y, mut z, mut w] = at.map(|i| ints[i]);
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    x = x.wrapping_sub(z >> 1);
    z = z.wrapping_add(x);
    z = z.wrapping_sub(y >> 1);
    y = y.wrapping_add(z);
    x = x.wrapping_sub(w >> 1);
    w = w.wrapping_add(x);
    for (i, value) in at.into_iter().zip([x, y, z, w]) {
        ints[i] = value;
    }
}

// ============================================================================
// SWAR 16x32 (and 16x64) bit-matrix transposes
// ============================================================================

/// Four-stage 64-bit SWAR butterfly transposing 16 `u32` coefficients into 32 `u16` bit
/// planes (`planes[p]` holds `(coeffs[i] >> p) & 1` at bit `i`).
#[inline]
pub(crate) fn transpose_16x32(coeffs: &[u32; 16]) -> [u16; 32] {
    let mut w: [u64; 8] =
        core::array::from_fn(|r| u64::from(coeffs[2 * r]) | (u64::from(coeffs[2 * r + 1]) << 32));

    // Stage 1: swap w2 <-> b3 (distance 4 words, shift 8).
    for r in 0..4 {
        let t = ((w[r] >> 8) ^ w[r + 4]) & 0x00ff_00ff_00ff_00ff;
        w[r + 4] ^= t;
        w[r] ^= t << 8;
    }
    // Stage 2: swap w1 <-> b2 (distance 2 words, shift 4).
    for base in [0, 4] {
        for r in base..base + 2 {
            let t = ((w[r] >> 4) ^ w[r + 2]) & 0x0f0f_0f0f_0f0f_0f0f;
            w[r + 2] ^= t;
            w[r] ^= t << 4;
        }
    }
    // Stage 3: swap w0 <-> b1 (distance 1 word, shift 2).
    for r in [0, 2, 4, 6] {
        let t = ((w[r] >> 2) ^ w[r + 1]) & 0x3333_3333_3333_3333;
        w[r + 1] ^= t;
        w[r] ^= t << 2;
    }
    // Stage 4: intra-word delta-swap b5 <-> b0 (shift 31) and unpack 16-bit lanes.
    let mut planes = [0u16; 32];
    for (m, &word) in w.iter().enumerate() {
        let t = ((word >> 31) ^ word) & 0x0000_0000_aaaa_aaaa;
        let x = word ^ t ^ (t << 31);
        planes[2 * m] = x as u16;
        planes[16 + 2 * m] = (x >> 16) as u16;
        planes[2 * m + 1] = (x >> 32) as u16;
        planes[16 + 2 * m + 1] = (x >> 48) as u16;
    }
    planes
}

/// Inverse four-stage 64-bit SWAR butterfly transposing 32 `u16` bit planes back into 16
/// `u32` coefficients.
#[inline]
pub(crate) fn transpose_32x16(planes: &[u16; 32]) -> [u32; 16] {
    let mut w: [u64; 8] = core::array::from_fn(|m| {
        let word = u64::from(planes[2 * m])
            | (u64::from(planes[16 + 2 * m]) << 16)
            | (u64::from(planes[2 * m + 1]) << 32)
            | (u64::from(planes[16 + 2 * m + 1]) << 48);
        let t = ((word >> 31) ^ word) & 0x0000_0000_aaaa_aaaa;
        word ^ t ^ (t << 31)
    });

    for r in [0, 2, 4, 6] {
        let t = ((w[r] >> 2) ^ w[r + 1]) & 0x3333_3333_3333_3333;
        w[r + 1] ^= t;
        w[r] ^= t << 2;
    }
    for base in [0, 4] {
        for r in base..base + 2 {
            let t = ((w[r] >> 4) ^ w[r + 2]) & 0x0f0f_0f0f_0f0f_0f0f;
            w[r + 2] ^= t;
            w[r] ^= t << 4;
        }
    }
    for r in 0..4 {
        let t = ((w[r] >> 8) ^ w[r + 4]) & 0x00ff_00ff_00ff_00ff;
        w[r + 4] ^= t;
        w[r] ^= t << 8;
    }

    let mut coeffs = [0u32; 16];
    for (r, &word) in w.iter().enumerate() {
        coeffs[2 * r] = word as u32;
        coeffs[2 * r + 1] = (word >> 32) as u32;
    }
    coeffs
}

/// Transposes 16 `u64` coefficients into 64 bit planes via two SWAR 16x32 halves.
#[inline]
fn transpose_16x64(coeffs: &[u64; 16]) -> [u64; 64] {
    let lo_coeffs = coeffs.map(|c| c as u32);
    let hi_coeffs = coeffs.map(|c| (c >> 32) as u32);
    let lo_planes = transpose_16x32(&lo_coeffs);
    let hi_planes = transpose_16x32(&hi_coeffs);
    let mut planes = [0u64; 64];
    for p in 0..32 {
        planes[p] = u64::from(lo_planes[p]);
        planes[32 + p] = u64::from(hi_planes[p]);
    }
    planes
}

/// Transposes 64 bit planes into 16 `u64` coefficients via two SWAR 32x16 halves.
#[inline]
fn transpose_64x16(planes: &[u64; 64]) -> [u64; 16] {
    let lo_planes: [u16; 32] = core::array::from_fn(|p| planes[p] as u16);
    let hi_planes: [u16; 32] = core::array::from_fn(|p| planes[32 + p] as u16);
    let lo_coeffs = transpose_32x16(&lo_planes);
    let hi_coeffs = transpose_32x16(&hi_planes);
    core::array::from_fn(|i| u64::from(lo_coeffs[i]) | (u64::from(hi_coeffs[i]) << 32))
}

#[inline]
fn extract_bit_plane_32<const N: usize>(coefficients: &[u32; N], plane: u32) -> u64 {
    coefficients
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &value)| {
            bits | u64::from((value >> plane) & 1) << i
        })
}

#[inline]
fn deposit_bit_plane_32<const N: usize>(coefficients: &mut [u32; N], plane: u32, mut bits: u64) {
    let mut i = 0;
    while bits != 0 {
        coefficients[i] |= ((bits & 1) as u32) << plane;
        bits >>= 1;
        i += 1;
    }
}

// ============================================================================
// Embedded bit-plane run-coding (`trailing_zeros()` accelerated)
// ============================================================================

/// Codes planes `[lowest..highest)` (from `highest - 1` down to `lowest`) with a `max_bits`
/// budget, using `trailing_zeros()` to emit zero runs in one `write_bits` call.
fn encode_plane_slice_limited<W: BitWrite>(
    stream: &mut W,
    len: u32,
    max_bits: u32,
    lowest: u32,
    highest: u32,
    planes: &[u64],
) -> u32 {
    let mut bits = max_bits;
    let mut significant = 0;
    for plane in (lowest..highest).rev() {
        if bits == 0 {
            break;
        }
        let mut x = planes[plane as usize];
        let verbatim = significant.min(bits);
        bits -= verbatim;
        x = stream.write_bits(x, verbatim);

        while bits != 0 && significant < len {
            bits -= 1;
            if x == 0 {
                stream.write_bit(false);
                break;
            }
            let k = x.trailing_zeros();
            if significant + k == len - 1 {
                // Only the final coefficient at `len - 1` is set: group-test `1` + `k` zeros
                // (no trailing `1` bit is emitted for `len - 1`).
                let zeros = k.min(bits);
                bits -= zeros;
                stream.write_bits(1, 1 + zeros);
                significant += 1 + zeros;
                break;
            }
            if bits > k {
                // Emit group-test `1`, `k` zero bits, and terminating `1` bit at once.
                bits -= k + 1;
                stream.write_bits((1u64 << (k + 1)) | 1, k + 2);
                x >>= k + 1;
                significant += k + 1;
            } else {
                // Budget runs out during the zero run before the `1` bit.
                stream.write_bits(1, 1 + bits);
                bits = 0;
                break;
            }
        }
    }
    max_bits - bits
}

/// Codes planes `[lowest..highest)` without a bit limit, using `trailing_zeros()` to emit
/// each run of insignificant zeros and its framing bits in a single `write_bits` call.
fn encode_plane_slice<W: BitWrite>(
    stream: &mut W,
    len: u32,
    lowest: u32,
    highest: u32,
    planes: &[u64],
) -> u32 {
    let start = stream.write_position();
    let mut significant = 0;
    for plane in (lowest..highest).rev() {
        let mut x = stream.write_bits(planes[plane as usize], significant);
        while significant < len {
            if x == 0 {
                stream.write_bit(false);
                break;
            }
            let k = x.trailing_zeros();
            if significant + k == len - 1 {
                stream.write_bits(1, k + 1);
                significant = len;
                break;
            }
            stream.write_bits((1u64 << (k + 1)) | 1, k + 2);
            x >>= k + 1;
            significant += k + 1;
        }
    }
    (stream.write_position() - start) as u32
}

/// Decodes what [`encode_plane_slice_limited`] writes.
fn decode_plane_slice_limited<R: BitRead>(
    stream: &mut R,
    len: u32,
    max_bits: u32,
    lowest: u32,
    highest: u32,
    planes: &mut [u64],
) -> u32 {
    let mut bits = max_bits;
    let mut significant = 0;
    for plane in (lowest..highest).rev() {
        if bits == 0 {
            break;
        }
        let verbatim = significant.min(bits);
        bits -= verbatim;
        let mut x = stream.read_bits(verbatim);

        while bits != 0 && significant < len {
            bits -= 1;
            if !stream.read_bit() {
                break;
            }
            while bits != 0 && significant < len - 1 {
                bits -= 1;
                if stream.read_bit() {
                    break;
                }
                significant += 1;
            }
            x += 1u64 << significant;
            significant += 1;
        }
        planes[plane as usize] = x;
    }
    max_bits - bits
}

/// Decodes what [`encode_plane_slice`] writes.
fn decode_plane_slice<R: BitRead>(
    stream: &mut R,
    len: u32,
    lowest: u32,
    highest: u32,
    planes: &mut [u64],
) -> u32 {
    let start = stream.read_position();
    let mut significant = 0;
    for plane in (lowest..highest).rev() {
        let mut x = stream.read_bits(significant);
        while significant < len && stream.read_bit() {
            while significant < len - 1 && !stream.read_bit() {
                significant += 1;
            }
            x += 1u64 << significant;
            significant += 1;
        }
        planes[plane as usize] = x;
    }
    (stream.read_position() - start) as u32
}
