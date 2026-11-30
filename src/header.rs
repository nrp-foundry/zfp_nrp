//! ZFP full stream headers (`ZFP_HEADER_FULL`): 24-bit `'z'`, `'f'`, `'p'` magic + 8-bit
//! codec version + 52-bit field metadata + 12-bit short or 64-bit long mode parameters.

use crate::bitstream::{BitRead, BitWrite};
use crate::{
    BitReader, BitStream, Error, MAX_BITS, MAX_PRECISION, MIN_BITS, MIN_EXPONENT, Settings,
};

/// The zfp codec version (`ZFP_CODEC`) implemented by this crate (`5` for zfp 0.5.x–1.0.x).
pub const CODEC_VERSION: u8 = 5;

/// Bits in a short full zfp stream header (`32 + 52 + 12`).
pub const HEADER_SHORT_BITS: usize = 96;

/// Bits in a long full zfp stream header (`32 + 52 + 64`, `ZFP_HEADER_MAX_BITS`).
pub const HEADER_LONG_BITS: usize = 148;

const MAGIC_24: u64 = (b'z' as u64) | ((b'f' as u64) << 8) | ((b'p' as u64) << 16);

const MODE_SHORT_BITS: u32 = 12;
const MODE_SHORT_ESCAPE: u64 = (1 << MODE_SHORT_BITS) - 1; // 0xfff = 4095
const MODE_LONG_EXTRA_BITS: u32 = 52;
const SHORT_MAX_EXP: i32 = 845;
const LONG_EXP_BIAS: i32 = 16_495;

/// Element scalar type recorded in a zfp stream [`Header`] (`zfp_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// 32-bit signed integer (`zfp_type_int32`).
    Int32,
    /// 64-bit signed integer (`zfp_type_int64`).
    Int64,
    /// 32-bit IEEE-754 float (`zfp_type_float`).
    Float,
    /// 64-bit IEEE-754 double (`zfp_type_double`).
    Double,
}

impl ScalarType {
    pub(crate) const fn to_code(self) -> u64 {
        match self {
            Self::Int32 => 0,
            Self::Int64 => 1,
            Self::Float => 2,
            Self::Double => 3,
        }
    }

    const fn from_code(code: u64) -> Self {
        match code & 3 {
            0 => Self::Int32,
            1 => Self::Int64,
            2 => Self::Float,
            _ => Self::Double,
        }
    }

    /// Minimum header bits needed to store a non-zero block for this scalar type in fixed-rate
    /// mode (`1 + exponent_bits` for floating-point types, `0` for integers).
    pub(crate) const fn min_rate_bits(self) -> u32 {
        match self {
            Self::Int32 | Self::Int64 => 1,
            Self::Float => 9,
            Self::Double => 12,
        }
    }
}

/// Array dimensionality and extents (`nx`, `ny`, `nz`, `nw`) recorded in a zfp stream
/// [`Header`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dimensions {
    /// 1D array of length `nx` (`1 <= nx <= 2^48`).
    D1(usize),
    /// 2D array of size `nx` × `ny` (`1 <= nx, ny <= 2^24`).
    D2(usize, usize),
    /// 3D array of size `nx` × `ny` × `nz` (`1 <= nx, ny, nz <= 2^16`).
    D3(usize, usize, usize),
    /// 4D array of size `nx` × `ny` × `nz` × `nw` (`1 <= nx, ny, nz, nw <= 2^12`).
    D4(usize, usize, usize, usize),
}

impl Dimensions {
    /// Number of active dimensions (`1..=4`).
    #[must_use]
    pub const fn rank(&self) -> u32 {
        match self {
            Self::D1(_) => 1,
            Self::D2(_, _) => 2,
            Self::D3(_, _, _) => 3,
            Self::D4(_, _, _, _) => 4,
        }
    }
}

/// Self-describing zfp stream header (`ZFP_HEADER_FULL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Header {
    /// Scalar type of the compressed array.
    pub scalar_type: ScalarType,
    /// Dimensionality and extents of the compressed array.
    pub dimensions: Dimensions,
    /// Compression mode and limits.
    pub settings: Settings,
}

impl Header {
    /// Creates a new stream header description.
    #[must_use]
    pub const fn new(scalar_type: ScalarType, dimensions: Dimensions, settings: Settings) -> Self {
        Self {
            scalar_type,
            dimensions,
            settings,
        }
    }

    /// Writes this header to `stream` (`zfp_write_header` with `ZFP_HEADER_FULL`), returning
    /// the number of bits written ([`HEADER_SHORT_BITS`] or [`HEADER_LONG_BITS`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidHeader`] if any dimension in [`Self::dimensions`] is `0` or
    /// exceeds zfp's 52-bit metadata field limits, or if `settings.min_exponent()` is outside
    /// the 15-bit biased exponent range.
    pub fn write(&self, stream: &mut BitStream) -> Result<usize, Error> {
        write_header(stream, self)
    }

    /// Reads a full zfp stream header from `stream` (`zfp_read_header` with `ZFP_HEADER_FULL`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InputTooShort`], [`Error::InvalidMagic`],
    /// [`Error::UnsupportedVersion`], [`Error::InvalidHeader`], or [`Error::SizeOverflow`].
    pub fn read(stream: &mut BitStream) -> Result<Self, Error> {
        read_header(stream)
    }

    /// Reads a full zfp stream header from a zero-copy [`BitReader`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InputTooShort`], [`Error::InvalidMagic`],
    /// [`Error::UnsupportedVersion`], [`Error::InvalidHeader`], or [`Error::SizeOverflow`].
    pub fn read_slice(reader: &mut BitReader<'_>) -> Result<Self, Error> {
        read_header_slice(reader)
    }
}

/// Writes `header` to `stream` (`zfp_write_header` with `ZFP_HEADER_FULL`), returning the bits
/// written (`96` for short mode, `148` for long mode).
///
/// # Errors
///
/// Returns [`Error::InvalidHeader`] if `header.dimensions` contains a zero or out-of-range
/// extent, or if `header.settings` cannot be encoded in zfp's mode representation.
pub fn write_header(stream: &mut BitStream, header: &Header) -> Result<usize, Error> {
    write_header_to(stream, header)
}

pub(crate) fn write_header_to<W: BitWrite>(
    stream: &mut W,
    header: &Header,
) -> Result<usize, Error> {
    let meta = encode_metadata(header.scalar_type, header.dimensions)?;
    let (mode_low12, mode_high52) = encode_mode(&header.settings)?;

    // 32-bit magic + codec version ('z', 'f', 'p', CODEC_VERSION).
    let magic_word = MAGIC_24 | (u64::from(CODEC_VERSION) << 24);
    stream.write_bits(magic_word, 32);
    // 52-bit field metadata.
    stream.write_bits(meta, 52);
    // 12-bit short mode, or 12-bit escape + 52-bit long mode (64 bits total).
    stream.write_bits(mode_low12, MODE_SHORT_BITS);
    if let Some(high52) = mode_high52 {
        stream.write_bits(high52, MODE_LONG_EXTRA_BITS);
        Ok(HEADER_LONG_BITS)
    } else {
        Ok(HEADER_SHORT_BITS)
    }
}

/// Reads a full zfp header from `stream` (`zfp_read_header` with `ZFP_HEADER_FULL`).
///
/// # Errors
///
/// Returns [`Error::InputTooShort`] if `stream` does not hold enough stored words for the
/// header, [`Error::InvalidMagic`] if the 24-bit `'z'`, `'f'`, `'p'` signature is missing,
/// [`Error::UnsupportedVersion`] if the 8-bit codec version is not [`CODEC_VERSION`],
/// [`Error::InvalidHeader`] if the mode parameters are invalid, or [`Error::SizeOverflow`] if
/// a 1D extent exceeds `usize::MAX` on a 32-bit target.
pub fn read_header(stream: &mut BitStream) -> Result<Header, Error> {
    let total_bits = (stream.words().len() as u128) * 64;
    read_header_impl(stream, total_bits)
}

/// Reads a full zfp header from a zero-copy [`BitReader`].
///
/// # Errors
///
/// Same error conditions as [`read_header`], checked against `reader.as_bytes().len() * 8`.
pub fn read_header_slice(reader: &mut BitReader<'_>) -> Result<Header, Error> {
    let total_bits = (reader.as_bytes().len() as u128) * 8;
    read_header_impl(reader, total_bits)
}

fn read_header_impl<R: BitRead>(reader: &mut R, available_bits: u128) -> Result<Header, Error> {
    let start = u128::from(reader.read_position());
    if available_bits < start + 32 {
        return Err(Error::InputTooShort);
    }

    let magic = reader.read_bits(24);
    if magic != MAGIC_24 {
        return Err(Error::InvalidMagic);
    }
    let version = reader.read_bits(8) as u8;
    if version != CODEC_VERSION {
        return Err(Error::UnsupportedVersion(version));
    }

    if available_bits < start + HEADER_SHORT_BITS as u128 {
        return Err(Error::InputTooShort);
    }
    let meta = reader.read_bits(52);
    let (scalar_type, dimensions) = decode_metadata(meta)?;

    let mode12 = reader.read_bits(MODE_SHORT_BITS);
    let settings = if mode12 < MODE_SHORT_ESCAPE {
        decode_short_mode(mode12)
    } else {
        if available_bits < start + HEADER_LONG_BITS as u128 {
            return Err(Error::InputTooShort);
        }
        let high52 = reader.read_bits(MODE_LONG_EXTRA_BITS);
        decode_long_mode(high52)?
    };

    Ok(Header {
        scalar_type,
        dimensions,
        settings,
    })
}

fn encode_metadata(scalar_type: ScalarType, dimensions: Dimensions) -> Result<u64, Error> {
    let (dims_minus_1, packed_dims) = match dimensions {
        Dimensions::D1(nx) => {
            if nx == 0 {
                return Err(Error::InvalidHeader);
            }
            let x = (nx as u64) - 1;
            if (x >> 48) != 0 {
                return Err(Error::InvalidHeader);
            }
            (0u64, x)
        }
        Dimensions::D2(nx, ny) => {
            if nx == 0 || ny == 0 {
                return Err(Error::InvalidHeader);
            }
            let (x, y) = ((nx as u64) - 1, (ny as u64) - 1);
            if (x >> 24) != 0 || (y >> 24) != 0 {
                return Err(Error::InvalidHeader);
            }
            (1u64, x | (y << 24))
        }
        Dimensions::D3(nx, ny, nz) => {
            if nx == 0 || ny == 0 || nz == 0 {
                return Err(Error::InvalidHeader);
            }
            let (x, y, z) = ((nx as u64) - 1, (ny as u64) - 1, (nz as u64) - 1);
            if (x >> 16) != 0 || (y >> 16) != 0 || (z >> 16) != 0 {
                return Err(Error::InvalidHeader);
            }
            (2u64, x | (y << 16) | (z << 32))
        }
        Dimensions::D4(nx, ny, nz, nw) => {
            if nx == 0 || ny == 0 || nz == 0 || nw == 0 {
                return Err(Error::InvalidHeader);
            }
            let (x, y, z, w) = (
                (nx as u64) - 1,
                (ny as u64) - 1,
                (nz as u64) - 1,
                (nw as u64) - 1,
            );
            if (x >> 12) != 0 || (y >> 12) != 0 || (z >> 12) != 0 || (w >> 12) != 0 {
                return Err(Error::InvalidHeader);
            }
            (3u64, x | (y << 12) | (z << 24) | (w << 36))
        }
    };
    Ok(scalar_type.to_code() | (dims_minus_1 << 2) | (packed_dims << 4))
}

fn decode_metadata(meta: u64) -> Result<(ScalarType, Dimensions), Error> {
    let scalar_type = ScalarType::from_code(meta & 0x3);
    let dims = ((meta >> 2) & 0x3) + 1;
    let raw = meta >> 4;
    let dimensions = match dims {
        1 => {
            let nx_u64 = (raw & ((1u64 << 48) - 1)) + 1;
            let nx = usize::try_from(nx_u64).map_err(|_| Error::SizeOverflow)?;
            Dimensions::D1(nx)
        }
        2 => {
            let nx = usize::try_from((raw & 0xff_ffff) + 1).map_err(|_| Error::SizeOverflow)?;
            let ny =
                usize::try_from(((raw >> 24) & 0xff_ffff) + 1).map_err(|_| Error::SizeOverflow)?;
            Dimensions::D2(nx, ny)
        }
        3 => {
            let nx = ((raw & 0xffff) + 1) as usize;
            let ny = (((raw >> 16) & 0xffff) + 1) as usize;
            let nz = (((raw >> 32) & 0xffff) + 1) as usize;
            Dimensions::D3(nx, ny, nz)
        }
        _ => {
            let nx = ((raw & 0xfff) + 1) as usize;
            let ny = (((raw >> 12) & 0xfff) + 1) as usize;
            let nz = (((raw >> 24) & 0xfff) + 1) as usize;
            let nw = (((raw >> 36) & 0xfff) + 1) as usize;
            Dimensions::D4(nx, ny, nz, nw)
        }
    };
    Ok((scalar_type, dimensions))
}

/// Encodes `settings` as either `(short_12bit, None)` (`zfp_stream_mode <= ZFP_MODE_SHORT_MAX`)
/// or `(0xfff, Some(high_52bit))` (64-bit expert mode).
fn encode_mode(settings: &Settings) -> Result<(u64, Option<u64>), Error> {
    let min_bits = settings.min_bits();
    let max_bits = settings.max_bits();
    let max_prec = settings.max_precision();
    let min_exp = settings.min_exponent();

    // 1. Short fixed-rate: min_bits == max_bits in 1..=2048, max_prec == 64, min_exp == -1074.
    if min_bits == max_bits
        && (1..=2048).contains(&max_bits)
        && max_prec == MAX_PRECISION
        && min_exp == MIN_EXPONENT
    {
        return Ok((u64::from(max_bits - 1), None));
    }

    // 2. Short reversible / fixed-precision / defaults / fixed-accuracy.
    if min_bits == MIN_BITS && max_bits == MAX_BITS && (1..=MAX_PRECISION).contains(&max_prec) {
        if min_exp == MIN_EXPONENT - 1 {
            // Reversible (with precision 1..=64; 64 is standard Settings::reversible()).
            return Ok((2048 + u64::from(max_prec - 1), None));
        }
        if min_exp == MIN_EXPONENT {
            // Fixed-precision 1..=64 (64 is Settings::new()).
            return Ok((2112 + u64::from(max_prec - 1), None));
        }
        if max_prec == MAX_PRECISION && ((MIN_EXPONENT + 1)..=SHORT_MAX_EXP).contains(&min_exp) {
            let code = 2176 + (min_exp - (MIN_EXPONENT + 1)) as u64;
            return Ok((code, None));
        }
    }

    // 3. Long 64-bit expert mode: 12-bit 0xfff prefix + 52 bits (15 minexp + 7 maxprec + 15 maxbits + 15 minbits).
    let biased_exp = min_exp + LONG_EXP_BIAS;
    if !(0..=0x7fff).contains(&biased_exp)
        || max_prec > MAX_PRECISION
        || max_bits > 0x7fff
        || min_bits > max_bits
    {
        return Err(Error::InvalidHeader);
    }
    let high52 = (biased_exp as u64)
        | (u64::from(max_prec) << 15)
        | (u64::from(max_bits) << 22)
        | (u64::from(min_bits) << 37);
    Ok((MODE_SHORT_ESCAPE, Some(high52)))
}

fn decode_short_mode(mode12: u64) -> Settings {
    if mode12 < 2048 {
        let bits = (mode12 as u32) + 1;
        Settings::from_raw_params(bits, bits, MAX_PRECISION, MIN_EXPONENT)
    } else if mode12 < 2112 {
        let prec = (mode12 - 2048) as u32 + 1;
        Settings::from_raw_params(MIN_BITS, MAX_BITS, prec, MIN_EXPONENT - 1)
    } else if mode12 < 2176 {
        let prec = (mode12 - 2112) as u32 + 1;
        Settings::from_raw_params(MIN_BITS, MAX_BITS, prec, MIN_EXPONENT)
    } else {
        let min_exp = (mode12 as i32 - 2176) + (MIN_EXPONENT + 1);
        Settings::from_raw_params(MIN_BITS, MAX_BITS, MAX_PRECISION, min_exp)
    }
}

fn decode_long_mode(high52: u64) -> Result<Settings, Error> {
    let min_exp = ((high52 & 0x7fff) as i32) - LONG_EXP_BIAS;
    let max_prec = ((high52 >> 15) & 0x7f) as u32;
    let max_bits = ((high52 >> 22) & 0x7fff) as u32;
    let min_bits = ((high52 >> 37) & 0x7fff) as u32;
    if !(1..=MAX_PRECISION).contains(&max_prec)
        || !(MIN_BITS..=MAX_BITS).contains(&max_bits)
        || min_bits > max_bits
    {
        return Err(Error::InvalidHeader);
    }
    Ok(Settings::from_raw_params(
        min_bits.max(MIN_BITS),
        max_bits,
        max_prec,
        min_exp,
    ))
}
