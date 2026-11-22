//! ZFP compression of floating-point blocks in pure, safe `#![no_std]` Rust: a native port of
//! the block coder of the [zfp](https://github.com/LLNL/zfp) library v1.0.1, by Peter
//! Lindstrom and others at Lawrence Livermore National Laboratory.
//!
//! zfp compresses multidimensional fields of floating-point values in independent blocks of
//! `4^d` scalars (`4` in 1D, `4 × 4` in 2D, `4 × 4 × 4` in 3D). Each block is stored with the
//! exponent of its largest value, then as integers decorrelated by a lifting transform, then
//! one bit plane at a time from the most significant down: as many bits as a fixed rate
//! allows, as many planes as a fixed precision asks for, down to a fixed error tolerance, or
//! losslessly in reversible mode. For 2D `f32` lossy modes, the bits this crate writes are
//! zfp's, bit for bit.
//!
//! - [`Settings`] chooses the mode: [`Settings::fixed_rate`], [`Settings::fixed_precision`],
//!   [`Settings::fixed_accuracy`], [`Settings::reversible`], or [`Settings::new`].
//!
//! - [`Settings::compress`], [`Settings::decompress`], and [`Settings::try_decompress`] code a
//!   run of blocks to bytes and back, with [`Settings::compress_into`] and
//!   [`Settings::decompress_into`] reusing caller buffers.
//!
//! - [`Settings::compress_field_2d`] and [`Settings::decompress_field_2d`] code arbitrary
//!   `width × height` strided 2D `f32` fields with boundary extrapolation for partial blocks.
//!
//! - [`Header`], [`write_header`], and [`read_header`] read and write zfp's self-describing
//!   stream headers.
//!
//! - [`Settings::encode_block`], [`Settings::decode_block`], and
//!   [`Settings::decode_block_slice`] code one block at a time on a [`BitStream`] or zero-copy
//!   [`BitReader`], alongside 1D ([`Block1d`]), 3D ([`Block3d`]), and 2D `f64`
//!   ([`BlockDouble`]) block coders.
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

/// A 1D block of 4 `f32` values.
pub type Block1d = [f32; BLOCK_1D_LEN];

/// A 2D block of 4 × 4 `f32` values, row by row.
pub type Block = [f32; BLOCK_LEN];

/// A 3D block of 4 × 4 × 4 `f32` values, `x` fastest, then `y`, then `z`.
pub type Block3d = [f32; BLOCK_3D_LEN];

/// A 2D block of 4 × 4 `f64` values, row by row.
pub type BlockDouble = [f64; BLOCK_LEN];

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
    /// floating-point bit pattern, including `-0.0`, subnormals, infinities, and `NaN`s.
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
        let values = 1u32 << (2 * dimensions);
        let extra = if self.is_reversible() { 6 } else { 0 };
        // A sign/non-zero bit and 8 exponent bits (plus 6 bits in reversible mode), then the
        // bit planes and their group tests.
        let block_bits = (9 + extra + values - 1 + values * self.max_precision.min(32))
            .min(self.max_bits)
            .max(self.min_bits);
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
        let values = 1u32 << (2 * dimensions);
        let extra = if self.is_reversible() { 6 } else { 0 };
        let block_bits = (9 + extra + values - 1 + values * self.max_precision.min(32))
            .min(self.max_bits)
            .max(self.min_bits);
        let bits =
            (HEADER_MAX_BITS as u128).checked_add(blocks.checked_mul(u128::from(block_bits))?)?;
        let words = bits.checked_add(63)? / 64;
        let bytes = words.checked_mul(8)?;
        usize::try_from(bytes).ok()
    }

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
        if count == 0 {
            return Ok(Vec::new());
        }
        let min_required_bits = (count as u128)
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let available_bits = (bytes.len() as u128) * 8;
        if available_bits < min_required_bits {
            return Err(Error::InputTooShort);
        }
        count
            .checked_mul(size_of::<Block>())
            .filter(|&byte_size| isize::try_from(byte_size).is_ok())
            .ok_or(Error::SizeOverflow)?;

        let mut blocks = vec![[0.0; BLOCK_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_slice(&mut reader, block);
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(blocks)
    }

    // ------------------------------------------------------------------------
    // 1D f32, 3D f32, and 2D f64 block coders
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
        let mut out = Vec::new();
        if let Some(max_bytes) = self.checked_max_stream_len(blocks.len().saturating_mul(4), 0) {
            out.reserve(max_bytes);
        }
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_1d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 1D `f32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_1d(&self, bytes: &[u8], count: usize) -> Result<Vec<Block1d>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let min_required_bits = (count as u128)
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let available_bits = (bytes.len() as u128) * 8;
        if available_bits < min_required_bits {
            return Err(Error::InputTooShort);
        }
        count
            .checked_mul(size_of::<Block1d>())
            .filter(|&byte_size| isize::try_from(byte_size).is_ok())
            .ok_or(Error::SizeOverflow)?;
        let mut blocks = vec![[0.0; BLOCK_1D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_1d_slice(&mut reader, block);
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(blocks)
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
        let extra = if self.is_reversible() { 6 } else { 0 };
        let block_bits = (9 + extra + 63 + 64 * self.max_precision.min(32))
            .min(self.max_bits)
            .max(self.min_bits);
        let reserve_bytes = blocks
            .len()
            .checked_mul(block_bits as usize)
            .and_then(|b| b.checked_add(HEADER_MAX_BITS + 63))
            .map_or(0, |b| (b & !63) / 8);
        let mut out = Vec::with_capacity(reserve_bytes);
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_3d(self, &mut writer, block);
        }
        writer.flush();
        out
    }

    /// Decodes `count` 3D `f32` blocks from `bytes`, validating input length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SizeOverflow`] or [`Error::InputTooShort`].
    pub fn try_decompress_3d(&self, bytes: &[u8], count: usize) -> Result<Vec<Block3d>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let min_required_bits = (count as u128)
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let available_bits = (bytes.len() as u128) * 8;
        if available_bits < min_required_bits {
            return Err(Error::InputTooShort);
        }
        count
            .checked_mul(size_of::<Block3d>())
            .filter(|&byte_size| isize::try_from(byte_size).is_ok())
            .ok_or(Error::SizeOverflow)?;
        let mut blocks = vec![[0.0; BLOCK_3D_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_3d_slice(&mut reader, block);
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(blocks)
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
        let extra = if self.is_reversible() { 7 } else { 0 };
        let block_bits = (12 + extra + 15 + 16 * self.max_precision.min(64))
            .min(self.max_bits)
            .max(self.min_bits);
        let reserve_bytes = blocks
            .len()
            .checked_mul(block_bits as usize)
            .and_then(|b| b.checked_add(HEADER_MAX_BITS + 63))
            .map_or(0, |b| (b & !63) / 8);
        let mut out = Vec::with_capacity(reserve_bytes);
        let mut writer = bitstream::ByteVecWriter::new(&mut out);
        for block in blocks {
            codec::encode_block_double(self, &mut writer, block);
        }
        writer.flush();
        out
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
        if count == 0 {
            return Ok(Vec::new());
        }
        let min_required_bits = (count as u128)
            .checked_mul(u128::from(self.min_bits))
            .ok_or(Error::SizeOverflow)?;
        let available_bits = (bytes.len() as u128) * 8;
        if available_bits < min_required_bits {
            return Err(Error::InputTooShort);
        }
        count
            .checked_mul(size_of::<BlockDouble>())
            .filter(|&byte_size| isize::try_from(byte_size).is_ok())
            .ok_or(Error::SizeOverflow)?;
        let mut blocks = vec![[0.0; BLOCK_LEN]; count];
        let mut reader = BitReader::new(bytes);
        for block in &mut blocks {
            self.decode_block_double_slice(&mut reader, block);
        }
        if u128::from(reader.read_position()) > available_bits {
            return Err(Error::InputTooShort);
        }
        Ok(blocks)
    }

    // ------------------------------------------------------------------------
    // Strided whole-2D-field f32 compression & decompression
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
