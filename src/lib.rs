//! ZFP compression of floating-point and integer blocks and multidimensional fields in pure,
//! safe `#![no_std]` Rust: a native port of the block and field coder of the
//! [zfp](https://github.com/LLNL/zfp) library v1.0.1, by Peter Lindstrom and others at
//! Lawrence Livermore National Laboratory.
//!
//! zfp compresses multidimensional fields of scalars in independent blocks of `4^d` values
//! (`4` in 1D, `4 × 4` in 2D, `4 × 4 × 4` in 3D, and `4 × 4 × 4 × 4` in 4D). Floating-point
//! blocks store a shared block exponent, decorrelate quantized integers with a separable
//! lifting transform across active axes, map signed coefficients to negabinary, and emit bit
//! planes from most significant to least significant: up to a fixed bit budget, a fixed number
//! of bit planes, a fixed absolute error tolerance, or bit-for-bit losslessly in reversible
//! mode. Integer blocks (`i32` and `i64`) apply zfp's reversible lifting transform directly to
//! negabinary bit planes for both lossless reversible coding and fixed-rate or fixed-precision
//! truncation. For 2D `f32` lossy modes, the bits this crate writes are zfp's, bit for bit.
//!
//! - [`Settings`] chooses the mode: [`Settings::fixed_rate`], [`Settings::fixed_rate_for`],
//!   [`Settings::fixed_precision`], [`Settings::fixed_accuracy`], [`Settings::reversible`], or
//!   [`Settings::new`].
//!
//! - Block coders cover 1D–4D `f32` ([`Block1d`], [`Block`], [`Block3d`], [`Block4d`]), 1D–3D
//!   `f64` ([`BlockDouble1d`], [`BlockDouble`], [`BlockDouble3d`]), 1D–3D `i32`
//!   ([`BlockInt1d`], [`BlockInt2d`], [`BlockInt3d`]), and 2D `i64` ([`BlockLong2d`]), both
//!   one block at a time on a [`BitStream`] or zero-copy [`BitReader`] and in batch slices.
//!
//! - [`compress_field_2d`], [`decompress_field_2d`], [`compress_field_3d`], and
//!   [`decompress_field_3d`] code strided 2D and 3D `f32` fields with `fwd_pad` boundary
//!   extrapolation for partial edge blocks, while [`compress_field_3d_with_header`] and
//!   [`decompress_field_3d_with_header`] read and write self-describing `.zfp` 3D streams.
//!
//! - [`Header`], [`write_header`], [`read_header`], and [`read_header_slice`] read and write
//!   zfp's full stream headers (`ZFP_HEADER_FULL`).
//!
//! ```
//! use zfp_nrp::{Block, Settings};
//!
//! let settings = Settings::fixed_accuracy(1e-3);
//! let block: Block = core::array::from_fn(|k| (k as f32 * 0.37).sin());
//!
//! let bytes = settings.compress(&[block]);
//! let back = settings.decompress(&bytes, 1);
//! assert!(block.iter().zip(&back[0]).all(|(a, b)| (a - b).abs() <= 1e-3));
//! ```

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(test)]
extern crate std;

mod bitstream;
mod codec;
mod header;

use alloc::{vec, vec::Vec};
use core::fmt;

pub use bitstream::{BitReader, BitStream};
pub use header::{
    CODEC_VERSION, Dimensions, HEADER_LONG_BITS, HEADER_SHORT_BITS, Header, ScalarType,
    read_header, read_header_slice, write_header,
};

/// The fewest bits a block can take (`ZFP_MIN_BITS`).
pub const MIN_BITS: u32 = 1;

/// The most bits a block can take (`ZFP_MAX_BITS`).
pub const MAX_BITS: u32 = 16_658;

/// The most bit planes that can be coded (`ZFP_MAX_PREC`).
pub const MAX_PRECISION: u32 = 64;

/// The lowest exponent of a bit that can be coded in lossy modes (`ZFP_MIN_EXP`).
pub const MIN_EXPONENT: i32 = -1074;

/// The values in a 1D block: 4.
pub const BLOCK_1D_LEN: usize = 4;

/// The values in a 2D block: 4 × 4.
pub const BLOCK_LEN: usize = 16;

/// The values in a 3D block: 4 × 4 × 4.
pub const BLOCK_3D_LEN: usize = 64;

/// The values in a 4D block: 4 × 4 × 4 × 4.
pub const BLOCK_4D_LEN: usize = 256;

/// A 1D block of 4 `f32` values.
pub type Block1d = [f32; BLOCK_1D_LEN];

/// A 2D block of 4 × 4 `f32` values, row by row.
pub type Block = [f32; BLOCK_LEN];

/// A 3D block of 4 × 4 × 4 `f32` values, `x` fastest, then `y`, then `z`.
pub type Block3d = [f32; BLOCK_3D_LEN];

/// A 4D block of 4 × 4 × 4 × 4 `f32` values, `x` fastest, then `y`, `z`, and `w`.
pub type Block4d = [f32; BLOCK_4D_LEN];

/// A 1D block of 4 `f64` values.
pub type BlockDouble1d = [f64; BLOCK_1D_LEN];

/// A 2D block of 4 × 4 `f64` values, row by row.
pub type BlockDouble = [f64; BLOCK_LEN];

/// A 3D block of 4 × 4 × 4 `f64` values, `x` fastest, then `y`, then `z`.
pub type BlockDouble3d = [f64; BLOCK_3D_LEN];

/// A 1D block of 4 `i32` values.
pub type BlockInt1d = [i32; BLOCK_1D_LEN];

/// A 2D block of 4 × 4 `i32` values, row by row.
pub type BlockInt2d = [i32; BLOCK_LEN];

/// A 3D block of 4 × 4 × 4 `i32` values, `x` fastest, then `y`, then `z`.
pub type BlockInt3d = [i32; BLOCK_3D_LEN];

/// A 2D block of 4 × 4 `i64` values, row by row.
pub type BlockLong2d = [i64; BLOCK_LEN];

/// The most bits a stream header can take (`ZFP_HEADER_MAX_BITS`).
const HEADER_MAX_BITS: usize = HEADER_LONG_BITS;

/// The values a 2D block of `f32`s holds, for [`Settings::fixed_rate`].
const VALUES_PER_BLOCK: u32 = BLOCK_LEN as u32;

/// Why a checked decompression, field operation, or stream header operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The input slice contains fewer bits than required to decode the requested header or
    /// blocks.
    InputTooShort,
    /// The block count, field dimensions, or computed stream size overflow `usize` or
    /// allocation bounds.
    SizeOverflow,
    /// A stream header did not begin with zfp's `'z'`, `'f'`, `'p'` 24-bit magic signature.
    InvalidMagic,
    /// A stream header specified a zfp codec version other than [`CODEC_VERSION`].
    UnsupportedVersion(u8),
    /// A stream header's field metadata or mode parameters were out of range or malformed.
    InvalidHeader,
    /// A strided field slice or stride configuration does not cover the requested dimensions.
    InvalidFieldLayout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooShort => f.write_str("compressed zfp input is shorter than required"),
            Self::SizeOverflow => f.write_str("zfp dimensions or stream length overflow usize"),
            Self::InvalidMagic => f.write_str("invalid zfp stream magic (expected 'zfp')"),
            Self::UnsupportedVersion(v) => {
                write!(
                    f,
                    "unsupported zfp codec version {v} (expected {CODEC_VERSION})"
                )
            }
            Self::InvalidHeader => f.write_str("invalid zfp stream header metadata or mode"),
            Self::InvalidFieldLayout => {
                f.write_str("field slice length or strides do not match dimensions")
            }
        }
    }
}

impl core::error::Error for Error {}

/// How blocks are coded: the bits a block may take, the bit planes coded, and the lowest
/// exponent of a bit coded (`zfp_stream`, without its bit stream).
///
/// Each constructor sets one of zfp's modes, so every value of this type is a valid setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    pub(crate) min_bits: u32,
    pub(crate) max_bits: u32,
    pub(crate) max_precision: u32,
    pub(crate) min_exponent: i32,
}

impl Default for Settings {
    fn default() -> Self {
        Self::new()
    }
}

impl Settings {
    /// zfp's defaults (`zfp_stream_open`): every limit at its widest, which codes blocks
    /// nearly losslessly.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_bits: MIN_BITS,
            max_bits: MAX_BITS,
            max_precision: MAX_PRECISION,
            min_exponent: MIN_EXPONENT,
        }
    }

    /// Reversible (bit-exact lossless) mode (`zfp_stream_set_reversible`): preserves every
    /// floating-point and integer bit pattern, including `-0.0`, subnormals, infinities, and
    /// `NaN`s.
    #[must_use]
    pub const fn reversible() -> Self {
        Self {
            min_bits: MIN_BITS,
            max_bits: MAX_BITS,
            max_precision: MAX_PRECISION,
            min_exponent: MIN_EXPONENT - 1,
        }
    }

    /// Fixed-rate mode (`zfp_stream_set_rate` for floats in two dimensions, unaligned): every
    /// block takes `rate` bits per value, rounded to a whole number of bits per block and at
    /// least 9.
    ///
    /// A rate that is not a number, or too large for a block, is converted as zfp converts
    /// it on x86-64.
    #[must_use]
    pub fn fixed_rate(rate: f64) -> Self {
        let bits = x86_f64_to_u32(floor_f64(f64::from(VALUES_PER_BLOCK) * rate + 0.5)).max(9);
        Self {
            min_bits: bits,
            max_bits: bits,
            ..Self::new()
        }
    }

    /// Fixed-rate mode for a given [`ScalarType`] and dimensionality (`1..=4`, unaligned
    /// `zfp_stream_set_rate`), clamping `dimensions` into `1..=4`.
    #[must_use]
    pub fn fixed_rate_for(scalar_type: ScalarType, dimensions: u32, rate: f64) -> Self {
        let dims = dimensions.clamp(1, 4);
        let values = 1u32 << (2 * dims);
        let min_rate = scalar_type.min_rate_bits();
        let bits = x86_f64_to_u32(floor_f64(f64::from(values) * rate + 0.5))
            .max(min_rate)
            .min(MAX_BITS);
        Self {
            min_bits: bits,
            max_bits: bits,
            ..Self::new()
        }
    }

    /// Fixed-precision mode (`zfp_stream_set_precision`): `precision` bit planes per block,
    /// at most 64; 0 codes them all.
    #[must_use]
    pub fn fixed_precision(precision: u32) -> Self {
        let max_precision = match precision {
            0 => MAX_PRECISION,
            p => p.min(MAX_PRECISION),
        };
        Self {
            max_precision,
            ..Self::new()
        }
    }

    /// Fixed-accuracy mode (`zfp_stream_set_accuracy`): no value off by more than
    /// `tolerance`. zfp codes down to the largest power of two no larger than it; a
    /// tolerance of zero or less (or not a number) codes as finely as it can.
    #[must_use]
    pub fn fixed_accuracy(tolerance: f64) -> Self {
        let min_exponent = if tolerance > 0.0 {
            frexp_exponent(tolerance) - 1
        } else {
            MIN_EXPONENT
        };
        Self {
            min_exponent,
            ..Self::new()
        }
    }

    pub(crate) const fn from_raw_params(
        min_bits: u32,
        max_bits: u32,
        max_precision: u32,
        min_exponent: i32,
    ) -> Self {
        Self {
            min_bits,
            max_bits,
            max_precision,
            min_exponent,
        }
    }

    /// Whether this configuration uses zfp's bit-exact lossless reversible mode
    /// (`min_exponent < MIN_EXPONENT`).
    #[must_use]
    pub const fn is_reversible(&self) -> bool {
        self.min_exponent < MIN_EXPONENT
    }

    /// The fewest bits a block takes; shorter blocks are padded with zeros.
    #[must_use]
    pub const fn min_bits(&self) -> u32 {
        self.min_bits
    }

    /// The most bits a block takes.
    #[must_use]
    pub const fn max_bits(&self) -> u32 {
        self.max_bits
    }

    /// The most bit planes coded.
    #[must_use]
    pub const fn max_precision(&self) -> u32 {
        self.max_precision
    }

    /// The lowest exponent of a bit coded.
    #[must_use]
    pub const fn min_exponent(&self) -> i32 {
        self.min_exponent
    }

    #[inline]
    fn f32_max_block_bits(&self, dimensions: u32) -> u32 {
        let values = 1u32 << (2 * dimensions);
        let extra = if self.is_reversible() { 6 } else { 0 };
        (9 + extra + values - 1 + values * self.max_precision.min(32))
            .min(self.max_bits)
            .max(self.min_bits)
    }

    #[inline]
    fn max_bytes_for_blocks(blocks: usize, max_block_bits: u32) -> usize {
        Self::checked_max_bytes_for_blocks(blocks as u128, max_block_bits).unwrap_or(0)
    }

    #[inline]
    fn checked_max_bytes_for_blocks(blocks: u128, max_block_bits: u32) -> Option<usize> {
        let bits = (HEADER_MAX_BITS as u128)
            .checked_add(blocks.checked_mul(u128::from(max_block_bits))?)?;
        let words = bits.checked_add(63)? / 64;
        let bytes = words.checked_mul(8)?;
        usize::try_from(bytes).ok()
    }

    /// The most bytes a field of `width` × `height` `f32` values can take
    /// (`zfp_stream_maximum_size`), a multiple of eight.
    ///
    /// As in zfp, a field with a width but no height counts as one-dimensional, and a field
    /// with no width takes nothing.
    #[must_use]
    pub fn max_stream_len(&self, width: usize, height: usize) -> usize {
        let (dimensions, blocks) = match (width, height) {
            (0, _) => return 0,
            (w, 0) => (1, w.div_ceil(4)),
            (w, h) => (2, w.div_ceil(4).wrapping_mul(h.div_ceil(4))),
        };
        let block_bits = self.f32_max_block_bits(dimensions);
        let bits = HEADER_MAX_BITS.wrapping_add(blocks.wrapping_mul(block_bits as usize));
        (bits.wrapping_add(63) & !63) / 8
    }

    /// Checked version of [`max_stream_len`](Self::max_stream_len) that returns `None` if the
    /// block count, bit count, or byte length would overflow `usize`.
    #[must_use]
    pub fn checked_max_stream_len(&self, width: usize, height: usize) -> Option<usize> {
        let (dimensions, blocks) = match (width, height) {
            (0, _) => return Some(0),
            (w, 0) => (1, w.div_ceil(4) as u128),
            (w, h) => (
                2,
                (w.div_ceil(4) as u128).checked_mul(h.div_ceil(4) as u128)?,
            ),
        };
        Self::checked_max_bytes_for_blocks(blocks, self.f32_max_block_bits(dimensions))
    }

    /// The most bytes a 3D `f32` field of `nx` × `ny` × `nz` values can take
    /// (`zfp_stream_maximum_size`), a multiple of eight.
    ///
    /// Following zfp's dimension convention, trailing zero extents reduce dimensionality
    /// (`nz == 0` falls back to 2D, `ny == 0` to 1D), and `nx == 0` returns `0`.
    #[must_use]
    pub fn max_stream_len_3d(&self, nx: usize, ny: usize, nz: usize) -> usize {
        self.max_stream_len_4d(nx, ny, nz, 0)
    }

    /// Checked version of [`max_stream_len_3d`](Self::max_stream_len_3d) returning `None` on
    /// `usize` overflow.
    #[must_use]
    pub fn checked_max_stream_len_3d(&self, nx: usize, ny: usize, nz: usize) -> Option<usize> {
        self.checked_max_stream_len_4d(nx, ny, nz, 0)
    }

    /// The most bytes a 4D `f32` field of `nx` × `ny` × `nz` × `nw` values can take
    /// (`zfp_stream_maximum_size`), a multiple of eight.
    ///
    /// Following zfp's dimension convention, trailing zero extents reduce dimensionality
    /// (`nw == 0` -> 3D, `nz == 0` -> 2D, `ny == 0` -> 1D), and `nx == 0` returns `0`.
    #[must_use]
    pub fn max_stream_len_4d(&self, nx: usize, ny: usize, nz: usize, nw: usize) -> usize {
        let (dimensions, blocks) = match (nx, ny, nz, nw) {
            (0, _, _, _) => return 0,
            (x, 0, _, _) => (1, x.div_ceil(4)),
            (x, y, 0, _) => (2, x.div_ceil(4).wrapping_mul(y.div_ceil(4))),
            (x, y, z, 0) => (
                3,
                x.div_ceil(4)
                    .wrapping_mul(y.div_ceil(4))
                    .wrapping_mul(z.div_ceil(4)),
            ),
            (x, y, z, w) => (
                4,
                x.div_ceil(4)
                    .wrapping_mul(y.div_ceil(4))
                    .wrapping_mul(z.div_ceil(4))
                    .wrapping_mul(w.div_ceil(4)),
            ),
        };
        let block_bits = self.f32_max_block_bits(dimensions);
        let bits = HEADER_MAX_BITS.wrapping_add(blocks.wrapping_mul(block_bits as usize));
        (bits.wrapping_add(63) & !63) / 8
    }

    /// Checked version of [`max_stream_len_4d`](Self::max_stream_len_4d) returning `None` if
    /// the block count, bit count, or byte length would overflow `usize`.
    #[must_use]
    pub fn checked_max_stream_len_4d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        nw: usize,
    ) -> Option<usize> {
        let (dimensions, blocks) = match (nx, ny, nz, nw) {
            (0, _, _, _) => return Some(0),
            (x, 0, _, _) => (1, x.div_ceil(4) as u128),
            (x, y, 0, _) => (
                2,
                (x.div_ceil(4) as u128).checked_mul(y.div_ceil(4) as u128)?,
            ),
            (x, y, z, 0) => (
                3,
                (x.div_ceil(4) as u128)
                    .checked_mul(y.div_ceil(4) as u128)?
                    .checked_mul(z.div_ceil(4) as u128)?,
            ),
            (x, y, z, w) => (
                4,
                (x.div_ceil(4) as u128)
                    .checked_mul(y.div_ceil(4) as u128)?
                    .checked_mul(z.div_ceil(4) as u128)?
                    .checked_mul(w.div_ceil(4) as u128)?,
            ),
        };
        Self::checked_max_bytes_for_blocks(blocks, self.f32_max_block_bits(dimensions))
    }

    // ------------------------------------------------------------------------
    // 2D f32 block coder (primary API)
    // ------------------------------------------------------------------------

    /// Codes a 2D `f32` `block` into `stream` (`zfp_encode_block_float_2`). Returns the bits
    /// written.
    pub fn encode_block(&self, stream: &mut BitStream, block: &Block) -> usize {
        codec::encode_block(self, stream, block) as usize
    }

    /// Decodes a 2D `f32` block from `stream` (`zfp_decode_block_float_2`), with the settings
    /// it was coded with. Returns the bits read.
    ///
    /// Any bits decode to some block, as in zfp; past the end of the stream, zeros are read.
    pub fn decode_block(&self, stream: &mut BitStream, block: &mut Block) -> usize {
        codec::decode_block(self, stream, block) as usize
    }

    /// Decodes a 2D `f32` block from a zero-copy [`BitReader`] (`zfp_decode_block_float_2`).
    /// Returns the bits read.
    pub fn decode_block_slice(&self, reader: &mut BitReader<'_>, block: &mut Block) -> usize {
        codec::decode_block(self, reader, block) as usize
    }

    /// Codes `blocks` one after another and returns the stream's bytes, in whole 64-bit
    /// words, little-endian.
    #[must_use]
    pub fn compress(&self, blocks: &[Block]) -> Vec<u8> {
        let words = self
            .checked_max_stream_len(blocks.len().saturating_mul(4), 4)
            .map_or(0, |b| b / 8);
        let mut stream = BitStream::with_capacity(words);
        for block in blocks {
            self.encode_block(&mut stream, block);
        }
        stream.flush();
        stream.to_bytes()
    }

    /// Clears `out` and codes `blocks` directly into `out` as little-endian 64-bit words,
    /// reusing `out`'s existing heap allocation without an intermediate word buffer.
    pub fn compress_into(&self, blocks: &[Block], out: &mut Vec<u8>) {
        out.clear();
        if blocks.is_empty() {
            return;
        }
        if let Some(max_bytes) = self.checked_max_stream_len(blocks.len().saturating_mul(4), 4) {
            out.reserve(max_bytes);
        }
        let mut writer = bitstream::ByteVecWriter::new(out);
        for block in blocks {
            codec::encode_block(self, &mut writer, block);
        }
        writer.flush();
    }

    /// Decodes `count` blocks from `bytes`, as [`compress`](Self::compress) makes them.
    ///
    /// Reading past `bytes` yields zeros, matching [`decode_block`](Self::decode_block). Use
    /// [`try_decompress`](Self::try_decompress) when `bytes` or `count` is untrusted.
    #[must_use]
    pub fn decompress(&self, bytes: &[u8], count: usize) -> Vec<Block> {
        let mut blocks = vec![[0.0; BLOCK_LEN]; count];
        self.decompress_into(bytes, &mut blocks);
        blocks
    }

    /// Decodes `out.len()` blocks from `bytes` directly into `out` without allocating.
    pub fn decompress_into(&self, bytes: &[u8], out: &mut [Block]) {
        let mut reader = BitReader::new(bytes);
        for block in out {
            self.decode_block_slice(&mut reader, block);
        }
    }

    /// Validated version of [`decompress`](Self::decompress) that checks bounds before
    /// allocating and verifies that `bytes` holds every bit read while decoding `count`
    /// blocks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] if `count` blocks cannot fit in memory or `usize` bit
    /// math overflows, or [`Error::InputTooShort`] if `bytes` has fewer bits than `count`
    /// blocks require.
    pub fn try_decompress(&self, bytes: &[u8], count: usize) -> Result<Vec<Block>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_LEN],
            |reader, block| {
                self.decode_block_slice(reader, block);
            },
        )
    }

    // ------------------------------------------------------------------------
    // 1D, 3D, and 4D f32 block coders
    // ------------------------------------------------------------------------

    /// Codes a 1D `f32` block (`zfp_encode_block_float_1`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_1d(&self, stream: &mut BitStream, block: &Block1d) -> usize {
        codec::encode_block_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `f32` block (`zfp_decode_block_float_1`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_1d(&self, stream: &mut BitStream, block: &mut Block1d) -> usize {
        codec::decode_block_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `f32` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_1d_slice(&self, reader: &mut BitReader<'_>, block: &mut Block1d) -> usize {
        codec::decode_block_1d(self, reader, block) as usize
    }

    /// Compresses a slice of 1D `f32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_1d(&self, blocks: &[Block1d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f32_max_block_bits(1),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_1d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 1D `f32` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_1d(&self, bytes: &[u8], count: usize) -> Vec<Block1d> {
        let mut blocks = vec![[0.0; BLOCK_1D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_1d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 1D `f32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_1d(&self, bytes: &[u8], count: usize) -> Result<Vec<Block1d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_1D_LEN],
            |reader, block| {
                self.decode_block_1d_slice(reader, block);
            },
        )
    }

    /// Codes a 3D `f32` block (`zfp_encode_block_float_3`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_3d(&self, stream: &mut BitStream, block: &Block3d) -> usize {
        codec::encode_block_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `f32` block (`zfp_decode_block_float_3`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_3d(&self, stream: &mut BitStream, block: &mut Block3d) -> usize {
        codec::decode_block_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `f32` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_3d_slice(&self, reader: &mut BitReader<'_>, block: &mut Block3d) -> usize {
        codec::decode_block_3d(self, reader, block) as usize
    }

    /// Compresses a slice of 3D `f32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_3d(&self, blocks: &[Block3d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f32_max_block_bits(3),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_3d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 3D `f32` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_3d(&self, bytes: &[u8], count: usize) -> Vec<Block3d> {
        let mut blocks = vec![[0.0; BLOCK_3D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_3d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 3D `f32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_3d(&self, bytes: &[u8], count: usize) -> Result<Vec<Block3d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_3D_LEN],
            |reader, block| {
                self.decode_block_3d_slice(reader, block);
            },
        )
    }

    /// Codes a 4D `f32` block (`zfp_encode_block_float_4`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_4d(&self, stream: &mut BitStream, block: &Block4d) -> usize {
        codec::encode_block_4d(self, stream, block) as usize
    }

    /// Decodes a 4D `f32` block (`zfp_decode_block_float_4`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_4d(&self, stream: &mut BitStream, block: &mut Block4d) -> usize {
        codec::decode_block_4d(self, stream, block) as usize
    }

    /// Decodes a 4D `f32` block from a zero-copy [`BitReader`] (`zfp_decode_block_float_4`).
    /// Returns the bits read.
    pub fn decode_block_4d_from(&self, reader: &mut BitReader<'_>, block: &mut Block4d) -> usize {
        codec::decode_block_4d(self, reader, block) as usize
    }

    /// Alias for [`decode_block_4d_from`](Self::decode_block_4d_from) matching the `_slice`
    /// naming of 1D–3D block decoders.
    pub fn decode_block_4d_slice(&self, reader: &mut BitReader<'_>, block: &mut Block4d) -> usize {
        self.decode_block_4d_from(reader, block)
    }

    /// Compresses a slice of 4D `f32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_4d(&self, blocks: &[Block4d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f32_max_block_bits(4),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_4d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 4D `f32` blocks from `bytes`, reading zeros past the end of `bytes`.
    /// Use [`try_decompress_4d`](Self::try_decompress_4d) when `bytes` or `count` is
    /// untrusted.
    #[must_use]
    pub fn decompress_4d(&self, bytes: &[u8], count: usize) -> Vec<Block4d> {
        let mut blocks = vec![[0.0; BLOCK_4D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_4d_from(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 4D `f32` blocks from `bytes`, validating allocation bounds and input
    /// bit length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_4d(&self, bytes: &[u8], count: usize) -> Result<Vec<Block4d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_4D_LEN],
            |reader, block| {
                self.decode_block_4d_from(reader, block);
            },
        )
    }

    // ------------------------------------------------------------------------
    // 1D, 2D, and 3D f64 block coders
    // ------------------------------------------------------------------------

    #[inline]
    fn f64_max_block_bits(&self, dimensions: u32) -> u32 {
        let values = 1u32 << (2 * dimensions);
        let extra = if self.is_reversible() { 7 } else { 0 };
        (12 + extra + values - 1 + values * self.max_precision.min(64))
            .min(self.max_bits)
            .max(self.min_bits)
    }

    /// Codes a 1D `f64` block (`zfp_encode_block_double_1`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_f64_1d(&self, stream: &mut BitStream, block: &BlockDouble1d) -> usize {
        codec::encode_block_f64_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `f64` block (`zfp_decode_block_double_1`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_f64_1d(&self, stream: &mut BitStream, block: &mut BlockDouble1d) -> usize {
        codec::decode_block_f64_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `f64` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_f64_1d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockDouble1d,
    ) -> usize {
        codec::decode_block_f64_1d(self, reader, block) as usize
    }

    /// Compresses a slice of 1D `f64` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_f64_1d(&self, blocks: &[BlockDouble1d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f64_max_block_bits(1),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_f64_1d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 1D `f64` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_f64_1d(&self, bytes: &[u8], count: usize) -> Vec<BlockDouble1d> {
        let mut blocks = vec![[0.0; BLOCK_1D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_f64_1d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 1D `f64` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_f64_1d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockDouble1d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_1D_LEN],
            |reader, block| {
                self.decode_block_f64_1d_slice(reader, block);
            },
        )
    }

    /// Codes a 2D `f64` block (`zfp_encode_block_double_2`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_double(&self, stream: &mut BitStream, block: &BlockDouble) -> usize {
        codec::encode_block_double(self, stream, block) as usize
    }

    /// Decodes a 2D `f64` block (`zfp_decode_block_double_2`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_double(&self, stream: &mut BitStream, block: &mut BlockDouble) -> usize {
        codec::decode_block_double(self, stream, block) as usize
    }

    /// Decodes a 2D `f64` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_double_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockDouble,
    ) -> usize {
        codec::decode_block_double(self, reader, block) as usize
    }

    /// Compresses a slice of 2D `f64` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_double(&self, blocks: &[BlockDouble]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f64_max_block_bits(2),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_double(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 2D `f64` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_double(&self, bytes: &[u8], count: usize) -> Vec<BlockDouble> {
        let mut blocks = vec![[0.0; BLOCK_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_double_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 2D `f64` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_double(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockDouble>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_LEN],
            |reader, block| {
                self.decode_block_double_slice(reader, block);
            },
        )
    }

    /// Codes a 3D `f64` block (`zfp_encode_block_double_3`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_f64_3d(&self, stream: &mut BitStream, block: &BlockDouble3d) -> usize {
        codec::encode_block_f64_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `f64` block (`zfp_decode_block_double_3`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_f64_3d(&self, stream: &mut BitStream, block: &mut BlockDouble3d) -> usize {
        codec::decode_block_f64_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `f64` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_f64_3d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockDouble3d,
    ) -> usize {
        codec::decode_block_f64_3d(self, reader, block) as usize
    }

    /// Compresses a slice of 3D `f64` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_f64_3d(&self, blocks: &[BlockDouble3d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.f64_max_block_bits(3),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_f64_3d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 3D `f64` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_f64_3d(&self, bytes: &[u8], count: usize) -> Vec<BlockDouble3d> {
        let mut blocks = vec![[0.0; BLOCK_3D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_f64_3d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 3D `f64` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_f64_3d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockDouble3d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0.0; BLOCK_3D_LEN],
            |reader, block| {
                self.decode_block_f64_3d_slice(reader, block);
            },
        )
    }

    // ------------------------------------------------------------------------
    // Integer block coders (`i32` 1D/2D/3D and `i64` 2D)
    // ------------------------------------------------------------------------

    #[inline]
    fn int_max_block_bits(&self, dimensions: u32, int_bits: u32, pbits: u32) -> u32 {
        let values = 1u32 << (2 * dimensions);
        let extra = if self.is_reversible() { 1 + pbits } else { 0 };
        (extra + values - 1 + values * self.max_precision.min(int_bits))
            .min(self.max_bits)
            .max(self.min_bits)
    }

    /// Codes a 1D `i32` block (`zfp_encode_block_int32_1`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_i32_1d(&self, stream: &mut BitStream, block: &BlockInt1d) -> usize {
        codec::encode_block_i32_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `i32` block (`zfp_decode_block_int32_1`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_i32_1d(&self, stream: &mut BitStream, block: &mut BlockInt1d) -> usize {
        codec::decode_block_i32_1d(self, stream, block) as usize
    }

    /// Decodes a 1D `i32` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_i32_1d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockInt1d,
    ) -> usize {
        codec::decode_block_i32_1d(self, reader, block) as usize
    }

    /// Compresses a slice of 1D `i32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_i32_1d(&self, blocks: &[BlockInt1d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.int_max_block_bits(1, 32, 5),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_i32_1d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 1D `i32` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_i32_1d(&self, bytes: &[u8], count: usize) -> Vec<BlockInt1d> {
        let mut blocks = vec![[0; BLOCK_1D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_i32_1d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 1D `i32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_i32_1d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockInt1d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0; BLOCK_1D_LEN],
            |reader, block| {
                self.decode_block_i32_1d_slice(reader, block);
            },
        )
    }

    /// Codes a 2D `i32` block (`zfp_encode_block_int32_2`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_i32_2d(&self, stream: &mut BitStream, block: &BlockInt2d) -> usize {
        codec::encode_block_i32_2d(self, stream, block) as usize
    }

    /// Decodes a 2D `i32` block (`zfp_decode_block_int32_2`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_i32_2d(&self, stream: &mut BitStream, block: &mut BlockInt2d) -> usize {
        codec::decode_block_i32_2d(self, stream, block) as usize
    }

    /// Decodes a 2D `i32` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_i32_2d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockInt2d,
    ) -> usize {
        codec::decode_block_i32_2d(self, reader, block) as usize
    }

    /// Compresses a slice of 2D `i32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_i32_2d(&self, blocks: &[BlockInt2d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.int_max_block_bits(2, 32, 5),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_i32_2d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 2D `i32` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_i32_2d(&self, bytes: &[u8], count: usize) -> Vec<BlockInt2d> {
        let mut blocks = vec![[0; BLOCK_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_i32_2d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 2D `i32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_i32_2d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockInt2d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0; BLOCK_LEN],
            |reader, block| {
                self.decode_block_i32_2d_slice(reader, block);
            },
        )
    }

    /// Codes a 3D `i32` block (`zfp_encode_block_int32_3`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_i32_3d(&self, stream: &mut BitStream, block: &BlockInt3d) -> usize {
        codec::encode_block_i32_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `i32` block (`zfp_decode_block_int32_3`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_i32_3d(&self, stream: &mut BitStream, block: &mut BlockInt3d) -> usize {
        codec::decode_block_i32_3d(self, stream, block) as usize
    }

    /// Decodes a 3D `i32` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_i32_3d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockInt3d,
    ) -> usize {
        codec::decode_block_i32_3d(self, reader, block) as usize
    }

    /// Compresses a slice of 3D `i32` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_i32_3d(&self, blocks: &[BlockInt3d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.int_max_block_bits(3, 32, 5),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_i32_3d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 3D `i32` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_i32_3d(&self, bytes: &[u8], count: usize) -> Vec<BlockInt3d> {
        let mut blocks = vec![[0; BLOCK_3D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_i32_3d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 3D `i32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_i32_3d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockInt3d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0; BLOCK_3D_LEN],
            |reader, block| {
                self.decode_block_i32_3d_slice(reader, block);
            },
        )
    }

    /// Codes a 2D `i64` block (`zfp_encode_block_int64_2`) into `stream`. Returns the bits
    /// written.
    pub fn encode_block_i64_2d(&self, stream: &mut BitStream, block: &BlockLong2d) -> usize {
        codec::encode_block_i64_2d(self, stream, block) as usize
    }

    /// Decodes a 2D `i64` block (`zfp_decode_block_int64_2`) from `stream`. Returns the bits
    /// read.
    pub fn decode_block_i64_2d(&self, stream: &mut BitStream, block: &mut BlockLong2d) -> usize {
        codec::decode_block_i64_2d(self, stream, block) as usize
    }

    /// Decodes a 2D `i64` block from a zero-copy [`BitReader`]. Returns the bits read.
    pub fn decode_block_i64_2d_slice(
        &self,
        reader: &mut BitReader<'_>,
        block: &mut BlockLong2d,
    ) -> usize {
        codec::decode_block_i64_2d(self, reader, block) as usize
    }

    /// Compresses a slice of 2D `i64` blocks into little-endian 64-bit word bytes.
    #[must_use]
    pub fn compress_i64_2d(&self, blocks: &[BlockLong2d]) -> Vec<u8> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::max_bytes_for_blocks(
            blocks.len(),
            self.int_max_block_bits(2, 64, 6),
        ));
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_i64_2d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 2D `i64` blocks from `bytes`, reading zeros past the end of `bytes`.
    #[must_use]
    pub fn decompress_i64_2d(&self, bytes: &[u8], count: usize) -> Vec<BlockLong2d> {
        let mut blocks = vec![[0; BLOCK_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_i64_2d_slice(&mut reader, block);
        }
        blocks
    }

    /// Decodes `count` 2D `i64` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_i64_2d(
        &self,
        bytes: &[u8],
        count: usize,
    ) -> Result<Vec<BlockLong2d>, Error> {
        try_decompress_blocks(
            self.min_bits,
            bytes,
            count,
            [0; BLOCK_LEN],
            |reader, block| {
                self.decode_block_i64_2d_slice(reader, block);
            },
        )
    }

    // ------------------------------------------------------------------------
    // Strided whole-2D and whole-3D field f32 compression & decompression
    // ------------------------------------------------------------------------

    /// Compresses a `width` × `height` 2D `f32` field with element strides `(stride_x, stride_y)`
    /// (for a contiguous row-major slice, `stride_x = 1` and `stride_y = width`), extrapolating
    /// partial edge blocks when `width` or `height` is not a multiple of 4.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFieldLayout`] if `field` does not cover all strided indices or
    /// if a non-trivial axis has zero stride, or [`Error::SizeOverflow`] if dimensions or
    /// stream size overflow `usize`.
    pub fn compress_field_2d(
        &self,
        field: &[f32],
        width: usize,
        height: usize,
        stride_x: usize,
        stride_y: usize,
    ) -> Result<Vec<u8>, Error> {
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        validate_field_2d_layout(field.len(), width, height, stride_x, stride_y)?;
        let max_bytes = self
            .checked_max_stream_len(width, height)
            .ok_or(Error::SizeOverflow)?;
        let mut out = Vec::with_capacity(max_bytes);
        let mut writer = bitstream::ByteVecWriter::new(&mut out);

        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);
        for by in 0..blocks_y {
            let y0 = by * 4;
            let ny = (height - y0).min(4);
            for bx in 0..blocks_x {
                let x0 = bx * 4;
                let nx = (width - x0).min(4);
                let base = y0 * stride_y + x0 * stride_x;
                let block = if nx == 4 && ny == 4 {
                    let mut full = [0.0f32; BLOCK_LEN];
                    for dy in 0..4 {
                        let row = base + dy * stride_y;
                        for dx in 0..4 {
                            full[dy * 4 + dx] = field[row + dx * stride_x];
                        }
                    }
                    full
                } else {
                    codec::gather_partial_2d(field, base, nx, ny, stride_x, stride_y)
                };
                codec::encode_block(self, &mut writer, &block);
            }
        }
        writer.flush();
        Ok(out)
    }

    /// Decompresses a `width` × `height` 2D `f32` field produced by
    /// [`compress_field_2d`](Self::compress_field_2d) into `out` with strides
    /// `(stride_x, stride_y)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFieldLayout`] if `out` or the strides are invalid or overlap,
    /// [`Error::SizeOverflow`] on dimension overflow, or [`Error::InputTooShort`] if `bytes`
    /// is truncated.
    pub fn decompress_field_2d(
        &self,
        bytes: &[u8],
        out: &mut [f32],
        width: usize,
        height: usize,
        stride_x: usize,
        stride_y: usize,
    ) -> Result<(), Error> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        validate_field_2d_layout(out.len(), width, height, stride_x, stride_y)?;
        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);
        let total_blocks = (blocks_x as u128)
            .checked_mul(blocks_y as u128)
            .ok_or(Error::SizeOverflow)?;
        let min_required_bits = total_blocks
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let available_bits = (bytes.len() as u128) * 8;
        if available_bits < min_required_bits {
            return Err(Error::InputTooShort);
        }

        let mut reader = BitReader::new(bytes);
        let mut block = [0.0f32; BLOCK_LEN];
        for by in 0..blocks_y {
            let y0 = by * 4;
            let ny = (height - y0).min(4);
            for bx in 0..blocks_x {
                let x0 = bx * 4;
                let nx = (width - x0).min(4);
                self.decode_block_slice(&mut reader, &mut block);
                let base = y0 * stride_y + x0 * stride_x;
                for dy in 0..ny {
                    let row = base + dy * stride_y;
                    for dx in 0..nx {
                        out[row + dx * stride_x] = block[dy * 4 + dx];
                    }
                }
            }
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(())
    }

    /// Compresses an `nx` × `ny` × `nz` 3D `f32` volume with element strides
    /// `(stride_x, stride_y, stride_z)` (for a contiguous `x`-fastest volume,
    /// `stride_x = 1`, `stride_y = nx`, `stride_z = nx * ny`), extrapolating partial boundary
    /// blocks along X, Y, and Z via zfp's `fwd_pad`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFieldLayout`] if `field` or the strides do not cover the
    /// requested volume, or [`Error::SizeOverflow`] if dimensions or stream size overflow
    /// `usize`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_field_3d(
        &self,
        field: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        stride_x: usize,
        stride_y: usize,
        stride_z: usize,
    ) -> Result<Vec<u8>, Error> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Ok(Vec::new());
        }
        validate_field_3d_layout(field.len(), nx, ny, nz, stride_x, stride_y, stride_z)?;
        let max_bytes = self
            .checked_max_stream_len_3d(nx, ny, nz)
            .ok_or(Error::SizeOverflow)?;
        let mut out = Vec::with_capacity(max_bytes);
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        self.encode_field_3d_blocks(&mut writer, field, nx, ny, nz, stride_x, stride_y, stride_z);
        writer.flush();
        Ok(out)
    }

    /// Decompresses an `nx` × `ny` × `nz` 3D `f32` volume produced by
    /// [`compress_field_3d`](Self::compress_field_3d) into `out` with strides
    /// `(stride_x, stride_y, stride_z)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFieldLayout`] if `out` or the strides are invalid,
    /// [`Error::SizeOverflow`] on dimension overflow, or [`Error::InputTooShort`] if `bytes`
    /// is truncated.
    #[allow(clippy::too_many_arguments)]
    pub fn decompress_field_3d(
        &self,
        bytes: &[u8],
        out: &mut [f32],
        nx: usize,
        ny: usize,
        nz: usize,
        stride_x: usize,
        stride_y: usize,
        stride_z: usize,
    ) -> Result<(), Error> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Ok(());
        }
        validate_field_3d_layout(out.len(), nx, ny, nz, stride_x, stride_y, stride_z)?;
        let mut reader = BitReader::new(bytes);
        self.decode_field_3d_from_reader(&mut reader, out, nx, ny, nz, stride_x, stride_y, stride_z)
    }

    /// Compresses a contiguous `nx` × `ny` × `nz` (`x`-fastest) `f32` volume preceded by a
    /// full `.zfp` [`Header`] (`ZFP_HEADER_FULL`), producing a self-describing zfp stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidHeader`] if `nx`, `ny`, or `nz` is `0` or exceeds zfp's 16-bit
    /// 3D header limit (`65_536`) or if `self` cannot be represented in a zfp header,
    /// [`Error::InvalidFieldLayout`] if `field.len() != nx * ny * nz`, or
    /// [`Error::SizeOverflow`] on `usize` overflow.
    pub fn compress_field_3d_with_header(
        &self,
        field: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Result<Vec<u8>, Error> {
        let header = Header::new(ScalarType::Float, Dimensions::D3(nx, ny, nz), *self);
        let plane = nx.checked_mul(ny).ok_or(Error::SizeOverflow)?;
        let total_len = plane.checked_mul(nz).ok_or(Error::SizeOverflow)?;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(Error::InvalidHeader);
        }
        if field.len() != total_len {
            return Err(Error::InvalidFieldLayout);
        }
        let max_bytes = self
            .checked_max_stream_len_3d(nx, ny, nz)
            .ok_or(Error::SizeOverflow)?;
        let mut out = Vec::with_capacity(max_bytes);
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        header::write_header_to(&mut writer, &header)?;
        self.encode_field_3d_blocks(&mut writer, field, nx, ny, nz, 1, nx, plane);
        writer.flush();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_field_3d_blocks<W: bitstream::BitWrite>(
        &self,
        writer: &mut W,
        field: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        stride_x: usize,
        stride_y: usize,
        stride_z: usize,
    ) {
        let blocks_x = nx.div_ceil(4);
        let blocks_y = ny.div_ceil(4);
        let blocks_z = nz.div_ceil(4);
        for bz in 0..blocks_z {
            let z0 = bz * 4;
            let cz = (nz - z0).min(4);
            for by in 0..blocks_y {
                let y0 = by * 4;
                let cy = (ny - y0).min(4);
                for bx in 0..blocks_x {
                    let x0 = bx * 4;
                    let cx = (nx - x0).min(4);
                    let base = z0 * stride_z + y0 * stride_y + x0 * stride_x;
                    let block = if cx == 4 && cy == 4 && cz == 4 {
                        let mut full = [0.0f32; BLOCK_3D_LEN];
                        for dz in 0..4 {
                            let slice = base + dz * stride_z;
                            for dy in 0..4 {
                                let row = slice + dy * stride_y;
                                let dst = dz * 16 + dy * 4;
                                for dx in 0..4 {
                                    full[dst + dx] = field[row + dx * stride_x];
                                }
                            }
                        }
                        full
                    } else {
                        codec::gather_partial_3d(
                            field, base, cx, cy, cz, stride_x, stride_y, stride_z,
                        )
                    };
                    codec::encode_block_3d(self, writer, &block);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_field_3d_from_reader(
        &self,
        reader: &mut BitReader<'_>,
        out: &mut [f32],
        nx: usize,
        ny: usize,
        nz: usize,
        stride_x: usize,
        stride_y: usize,
        stride_z: usize,
    ) -> Result<(), Error> {
        let blocks_x = nx.div_ceil(4);
        let blocks_y = ny.div_ceil(4);
        let blocks_z = nz.div_ceil(4);
        let total_blocks = (blocks_x as u128)
            .checked_mul(blocks_y as u128)
            .and_then(|xy| xy.checked_mul(blocks_z as u128))
            .ok_or(Error::SizeOverflow)?;
        let min_required_bits = total_blocks
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let start_bits = u128::from(reader.read_position());
        let available_bits = (reader.as_bytes().len() as u128) * 8;
        if available_bits < start_bits.saturating_add(min_required_bits) {
            return Err(Error::InputTooShort);
        }

        let mut block = [0.0f32; BLOCK_3D_LEN];
        for bz in 0..blocks_z {
            let z0 = bz * 4;
            let cz = (nz - z0).min(4);
            for by in 0..blocks_y {
                let y0 = by * 4;
                let cy = (ny - y0).min(4);
                for bx in 0..blocks_x {
                    let x0 = bx * 4;
                    let cx = (nx - x0).min(4);
                    self.decode_block_3d_slice(reader, &mut block);
                    let base = z0 * stride_z + y0 * stride_y + x0 * stride_x;
                    for dz in 0..cz {
                        let slice = base + dz * stride_z;
                        for dy in 0..cy {
                            let row = slice + dy * stride_y;
                            let src = dz * 16 + dy * 4;
                            for dx in 0..cx {
                                out[row + dx * stride_x] = block[src + dx];
                            }
                        }
                    }
                }
            }
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(())
    }
}

fn try_decompress_blocks<T: Copy>(
    min_bits: u32,
    bytes: &[u8],
    count: usize,
    zero_block: T,
    mut decode_one: impl FnMut(&mut BitReader<'_>, &mut T),
) -> Result<Vec<T>, Error> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let min_required_bits = (count as u128)
        .checked_mul(u128::from(min_bits))
        .ok_or(Error::SizeOverflow)?;
    let available_bits = (bytes.len() as u128) * 8;
    if available_bits < min_required_bits {
        return Err(Error::InputTooShort);
    }
    count
        .checked_mul(size_of::<T>())
        .filter(|&byte_size| isize::try_from(byte_size).is_ok())
        .ok_or(Error::SizeOverflow)?;

    let mut blocks = vec![zero_block; count];
    let mut reader = BitReader::new(bytes);
    for block in &mut blocks {
        decode_one(&mut reader, block);
    }
    if u128::from(reader.read_position()) > available_bits {
        return Err(Error::InputTooShort);
    }
    Ok(blocks)
}

/// Compresses a strided `width` × `height` 2D `f32` field with `settings`; see
/// [`Settings::compress_field_2d`].
///
/// # Errors
///
/// Returns [`Error::InvalidFieldLayout`] or [`Error::SizeOverflow`].
pub fn compress_field_2d(
    settings: &Settings,
    field: &[f32],
    width: usize,
    height: usize,
    stride_x: usize,
    stride_y: usize,
) -> Result<Vec<u8>, Error> {
    settings.compress_field_2d(field, width, height, stride_x, stride_y)
}

/// Decompresses a strided `width` × `height` 2D `f32` field with `settings`; see
/// [`Settings::decompress_field_2d`].
///
/// # Errors
///
/// Returns [`Error::InvalidFieldLayout`], [`Error::SizeOverflow`], or
/// [`Error::InputTooShort`].
pub fn decompress_field_2d(
    settings: &Settings,
    bytes: &[u8],
    out: &mut [f32],
    width: usize,
    height: usize,
    stride_x: usize,
    stride_y: usize,
) -> Result<(), Error> {
    settings.decompress_field_2d(bytes, out, width, height, stride_x, stride_y)
}

/// Compresses a strided `nx` × `ny` × `nz` 3D `f32` volume with `settings`; see
/// [`Settings::compress_field_3d`].
///
/// # Errors
///
/// Returns [`Error::InvalidFieldLayout`] or [`Error::SizeOverflow`].
#[allow(clippy::too_many_arguments)]
pub fn compress_field_3d(
    settings: &Settings,
    field: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    stride_x: usize,
    stride_y: usize,
    stride_z: usize,
) -> Result<Vec<u8>, Error> {
    settings.compress_field_3d(field, nx, ny, nz, stride_x, stride_y, stride_z)
}

/// Decompresses a strided `nx` × `ny` × `nz` 3D `f32` volume with `settings`; see
/// [`Settings::decompress_field_3d`].
///
/// # Errors
///
/// Returns [`Error::InvalidFieldLayout`], [`Error::SizeOverflow`], or
/// [`Error::InputTooShort`].
#[allow(clippy::too_many_arguments)]
pub fn decompress_field_3d(
    settings: &Settings,
    bytes: &[u8],
    out: &mut [f32],
    nx: usize,
    ny: usize,
    nz: usize,
    stride_x: usize,
    stride_y: usize,
    stride_z: usize,
) -> Result<(), Error> {
    settings.decompress_field_3d(bytes, out, nx, ny, nz, stride_x, stride_y, stride_z)
}

/// Compresses a contiguous `nx` × `ny` × `nz` (`x`-fastest) 3D `f32` volume preceded by a
/// self-describing `.zfp` [`Header`]; see [`Settings::compress_field_3d_with_header`].
///
/// # Errors
///
/// Returns [`Error::InvalidHeader`], [`Error::InvalidFieldLayout`], or
/// [`Error::SizeOverflow`].
pub fn compress_field_3d_with_header(
    settings: &Settings,
    field: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<Vec<u8>, Error> {
    settings.compress_field_3d_with_header(field, nx, ny, nz)
}

/// Reads a full `.zfp` [`Header`] from `bytes` and decompresses the 3D `f32` volume that
/// immediately follows it into a contiguous `x`-fastest `Vec<f32>`.
///
/// # Errors
///
/// Returns [`Error::InputTooShort`], [`Error::InvalidMagic`], [`Error::UnsupportedVersion`],
/// [`Error::InvalidHeader`] (including if the header is not a 3D [`ScalarType::Float`]
/// stream), or [`Error::SizeOverflow`].
pub fn decompress_field_3d_with_header(bytes: &[u8]) -> Result<(Header, Vec<f32>), Error> {
    let mut reader = BitReader::new(bytes);
    let header = read_header_slice(&mut reader)?;
    if header.scalar_type != ScalarType::Float {
        return Err(Error::InvalidHeader);
    }
    let Dimensions::D3(nx, ny, nz) = header.dimensions else {
        return Err(Error::InvalidHeader);
    };

    let blocks_x = nx.div_ceil(4);
    let blocks_y = ny.div_ceil(4);
    let blocks_z = nz.div_ceil(4);
    let total_blocks = (blocks_x as u128)
        .checked_mul(blocks_y as u128)
        .and_then(|xy| xy.checked_mul(blocks_z as u128))
        .ok_or(Error::SizeOverflow)?;
    let min_required_bits = total_blocks
        .checked_mul(u128::from(header.settings.min_bits))
        .ok_or(Error::SizeOverflow)?;
    let available_bits = (bytes.len() as u128) * 8;
    let start_bits = u128::from(reader.read_position());
    if available_bits < start_bits.saturating_add(min_required_bits) {
        return Err(Error::InputTooShort);
    }

    let plane = nx.checked_mul(ny).ok_or(Error::SizeOverflow)?;
    let total_len = plane.checked_mul(nz).ok_or(Error::SizeOverflow)?;
    total_len
        .checked_mul(size_of::<f32>())
        .filter(|&byte_size| isize::try_from(byte_size).is_ok())
        .ok_or(Error::SizeOverflow)?;

    let mut out = vec![0.0f32; total_len];
    header
        .settings
        .decode_field_3d_from_reader(&mut reader, &mut out, nx, ny, nz, 1, nx, plane)?;
    Ok((header, out))
}

fn validate_field_2d_layout(
    slice_len: usize,
    width: usize,
    height: usize,
    stride_x: usize,
    stride_y: usize,
) -> Result<(), Error> {
    if (width > 1 && stride_x == 0) || (height > 1 && stride_y == 0) {
        return Err(Error::InvalidFieldLayout);
    }
    if width > 1 && height > 1 && stride_x == stride_y {
        return Err(Error::InvalidFieldLayout);
    }
    let max_x = (width - 1)
        .checked_mul(stride_x)
        .ok_or(Error::SizeOverflow)?;
    let max_y = (height - 1)
        .checked_mul(stride_y)
        .ok_or(Error::SizeOverflow)?;
    let max_index = max_x.checked_add(max_y).ok_or(Error::SizeOverflow)?;
    if max_index >= slice_len {
        return Err(Error::InvalidFieldLayout);
    }
    Ok(())
}

fn validate_field_3d_layout(
    slice_len: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    stride_x: usize,
    stride_y: usize,
    stride_z: usize,
) -> Result<(), Error> {
    if (nx > 1 && stride_x == 0) || (ny > 1 && stride_y == 0) || (nz > 1 && stride_z == 0) {
        return Err(Error::InvalidFieldLayout);
    }
    if (nx > 1 && ny > 1 && stride_x == stride_y)
        || (nx > 1 && nz > 1 && stride_x == stride_z)
        || (ny > 1 && nz > 1 && stride_y == stride_z)
    {
        return Err(Error::InvalidFieldLayout);
    }
    let max_x = (nx - 1).checked_mul(stride_x).ok_or(Error::SizeOverflow)?;
    let max_y = (ny - 1).checked_mul(stride_y).ok_or(Error::SizeOverflow)?;
    let max_z = (nz - 1).checked_mul(stride_z).ok_or(Error::SizeOverflow)?;
    let max_index = max_x
        .checked_add(max_y)
        .and_then(|xy| xy.checked_add(max_z))
        .ok_or(Error::SizeOverflow)?;
    if max_index >= slice_len {
        return Err(Error::InvalidFieldLayout);
    }
    Ok(())
}

/// Pure IEEE-754 `floor(value)` in `u64` bit arithmetic for `#![no_std]`.
#[inline]
fn floor_f64(value: f64) -> f64 {
    let bits = value.to_bits();
    let sign = bits >> 63 != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & ((1u64 << 52) - 1);

    if biased_exp == 0x7ff || (biased_exp == 0 && mantissa == 0) {
        // Infinity, NaN, +0.0, or -0.0.
        return value;
    }
    if biased_exp < 1023 {
        // 0 < |value| < 1.0 (including non-zero subnormals).
        return if sign { -1.0 } else { 0.0 };
    }
    let exp = biased_exp - 1023;
    if exp >= 52 {
        // |value| >= 2^52 has no fractional bits.
        return value;
    }
    let frac_bits = (52 - exp) as u32;
    let frac_mask = (1u64 << frac_bits) - 1;
    if bits & frac_mask == 0 {
        return value;
    }
    if sign {
        f64::from_bits(bits.wrapping_add(1u64 << frac_bits) & !frac_mask)
    } else {
        f64::from_bits(bits & !frac_mask)
    }
}

/// `(uint)` of a double as x86-64 computes it: through a 64-bit integer, keeping the low 32
/// bits. Out-of-range values and `NaN` become that integer's minimum, as the instruction gives.
fn x86_f64_to_u32(value: f64) -> u32 {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0; // 2^63
    let wide = if (-LIMIT..LIMIT).contains(&value) {
        value as i64
    } else {
        i64::MIN
    };
    wide as u32
}

/// `(int32)` of a float as x86-64 computes it: out-of-range values and `NaN` become
/// `i32::MIN`, where Rust's `as` would saturate.
#[inline]
pub(crate) fn x86_f32_to_i32(value: f32) -> i32 {
    const LIMIT: f32 = 2_147_483_648.0; // 2^31
    if (-LIMIT..LIMIT).contains(&value) {
        value as i32
    } else {
        i32::MIN
    }
}

/// `(int64)` of a double as x86-64 computes it: out-of-range values and `NaN` become
/// `i64::MIN`.
#[inline]
pub(crate) fn x86_f64_to_i64(value: f64) -> i64 {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0; // 2^63
    if (-LIMIT..LIMIT).contains(&value) {
        value as i64
    } else {
        i64::MIN
    }
}

/// The exponent `frexp` gives a positive double, as the C library computes it (0 for
/// infinity).
fn frexp_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & ((1 << 52) - 1);
    match biased {
        0x7ff => 0,
        0 if mantissa == 0 => 0,
        // Subnormal: normalise by the position of the top set bit.
        0 => -1010 - mantissa.leading_zeros() as i32,
        _ => biased - 1022,
    }
}

/// `ldexpf(1, k)`: 2^k as a float, as the C library rounds it (infinity above the range,
/// zero below the smallest subnormal).
#[inline]
pub(crate) fn power_of_two(k: i32) -> f32 {
    match k {
        128.. => f32::INFINITY,
        -126..=127 => f32::from_bits(((k + 127) as u32) << 23),
        -149..=-127 => f32::from_bits(1 << (k + 149)),
        _ => 0.0,
    }
}

/// `ldexp(1.0, k)`: 2^k as a double, as the C library rounds it.
#[inline]
pub(crate) fn power_of_two_f64(k: i32) -> f64 {
    match k {
        1024.. => f64::INFINITY,
        -1022..=1023 => f64::from_bits(((k + 1023) as u64) << 52),
        -1074..=-1023 => f64::from_bits(1u64 << (k + 1074)),
        _ => 0.0,
    }
}

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// The Guide's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../docs/guide.md")]
struct GuideDoctests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_f64_matches_std_floor() {
        let cases = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            0.999_999_999_999_999_9,
            -0.000_000_000_000_000_1,
            1.0,
            -1.0,
            1.5,
            -1.5,
            2.25,
            -2.25,
            3.75,
            -3.75,
            5e-324,
            -5e-324,
            1e-308,
            -1e-308,
            4_503_599_627_370_495.5,  // 2^52 - 0.5
            -4_503_599_627_370_495.5, // -(2^52 - 0.5)
            4_503_599_627_370_496.0,  // 2^52
            -4_503_599_627_370_496.0, // -2^52
            1e100,
            -1e100,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for x in cases {
            assert_eq!(floor_f64(x).to_bits(), x.floor().to_bits(), "x = {x}");
        }
        assert!(floor_f64(f64::NAN).is_nan());
    }

    #[test]
    fn frexp_matches_the_c_library() {
        for value in [1.0f64, 0.75, 3.0, 1e-300, 1e300] {
            let mantissa = value / 2f64.powi(frexp_exponent(value));
            assert!((0.5..1.0).contains(&mantissa), "{value}");
        }
        assert_eq!(frexp_exponent(5e-324), -1073);
        assert_eq!(frexp_exponent(1e-310), -1029);
        assert_eq!(frexp_exponent(f64::INFINITY), 0);
        assert_eq!(frexp_exponent(f64::MAX), 1024);
    }

    #[test]
    fn powers_of_two_round_as_ldexpf() {
        assert_eq!(power_of_two(0).to_bits(), 1.0f32.to_bits());
        assert_eq!(power_of_two(-149).to_bits(), 1);
        assert_eq!(power_of_two(-150).to_bits(), 0.0f32.to_bits());
        assert_eq!(power_of_two(128).to_bits(), f32::INFINITY.to_bits());
    }

    #[test]
    fn modes_set_zfps_limits() {
        assert_eq!(Settings::fixed_rate(8.0).max_bits(), 128);
        assert_eq!(Settings::fixed_rate(f64::NAN).max_bits(), 9);
        assert_eq!(Settings::fixed_precision(0).max_precision(), 64);
        assert_eq!(Settings::fixed_accuracy(0.125).min_exponent(), -3);
        assert_eq!(Settings::fixed_accuracy(-1.0), Settings::new());
        assert!(Settings::reversible().is_reversible());
        assert!(!Settings::new().is_reversible());
    }

    #[test]
    fn blocks_round_trip() {
        let block: Block = core::array::from_fn(|k| k as f32 - 7.5);
        for settings in [
            Settings::new(),
            Settings::fixed_precision(32),
            Settings::reversible(),
        ] {
            let decoded = settings.decompress(&settings.compress(&[block]), 1)[0];
            assert_eq!(decoded.map(f32::to_bits), block.map(f32::to_bits));
        }
    }

    #[test]
    fn perm_4d_is_bijection_ordered_by_total_degree() {
        let mut seen = [false; BLOCK_4D_LEN];
        let mut prev_degree = 0usize;
        for &idx in &codec::PERM_4D {
            assert!(!seen[idx], "duplicate index {idx}");
            seen[idx] = true;
            let degree = (idx & 3) + ((idx >> 2) & 3) + ((idx >> 4) & 3) + ((idx >> 6) & 3);
            assert!(degree >= prev_degree);
            prev_degree = degree;
        }
        assert_eq!(codec::PERM_4D[0], 0);
        assert_eq!(&codec::PERM_4D[1..5], &[1, 4, 16, 64]);
        assert_eq!(codec::PERM_4D[255], 255);
    }

    #[test]
    fn swar_transpose_16x32_is_exact_and_invertible() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..256 {
            let coeffs: [u32; 16] = core::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u32
            });
            let planes = codec::transpose_16x32(&coeffs);
            for (p, &plane) in planes.iter().enumerate() {
                for (i, &c) in coeffs.iter().enumerate() {
                    let expected = ((c >> p) & 1) as u16;
                    assert_eq!((plane >> i) & 1, expected, "plane {p}, coeff {i}");
                }
            }
            let back = codec::transpose_32x16(&planes);
            assert_eq!(back, coeffs);
        }
    }
}
