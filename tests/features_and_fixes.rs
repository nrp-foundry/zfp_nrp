//! Integration tests for bug fixes, safety guards, `no_std`-compatible APIs, stream headers,
//! 1D/3D/`f64` block coders, reversible mode, and strided 2D field compression.

use std::collections::HashSet;
use std::error::Error as StdError;

use zfp_nrp::{
    BLOCK_1D_LEN, BLOCK_3D_LEN, BLOCK_LEN, BitReader, BitStream, Block, Block1d, Block3d,
    BlockDouble, CODEC_VERSION, Dimensions, Error, HEADER_LONG_BITS, HEADER_SHORT_BITS, Header,
    ScalarType, Settings, compress_field_2d, decompress_field_2d, read_header, read_header_slice,
    write_header,
};

#[test]
fn golden_modes_match_compress_into_and_bit_reader() {
    let blocks: Vec<Block> = (0..17)
        .map(|b| core::array::from_fn(|k| ((b * 16 + k) as f32 * 0.23).cos() * 42.0))
        .collect();
    let modes = [
        Settings::new(),
        Settings::fixed_rate(8.0),
        Settings::fixed_precision(18),
        Settings::fixed_accuracy(1e-4),
        Settings::reversible(),
    ];

    let mut reusable = Vec::new();
    for settings in modes {
        let bytes = settings.compress(&blocks);
        settings.compress_into(&blocks, &mut reusable);
        assert_eq!(reusable, bytes);

        // Capacity of `compress_into` on a fresh Vec should be bounded by 4 * blocks.len(),
        // not 16 * blocks.len().
        let mut fresh = Vec::new();
        settings.compress_into(&blocks, &mut fresh);
        let expected_max = settings.max_stream_len(4 * blocks.len(), 4);
        assert!(fresh.capacity() <= expected_max * 2);

        let via_decompress = settings.decompress(&bytes, blocks.len());
        let via_try = settings.try_decompress(&bytes, blocks.len()).unwrap();
        assert_eq!(
            via_decompress
                .iter()
                .map(|b| b.map(f32::to_bits))
                .collect::<Vec<_>>(),
            via_try
                .iter()
                .map(|b| b.map(f32::to_bits))
                .collect::<Vec<_>>()
        );
    }

    // Reusing `compress_into` for a smaller slice and then an empty slice clears previous data.
    Settings::fixed_rate(8.0).compress_into(&blocks[..2], &mut reusable);
    assert_eq!(reusable.len(), 32);
    Settings::fixed_rate(8.0).compress_into(&[], &mut reusable);
    assert_eq!(reusable, [] as [u8; 0]);
    assert_eq!(Settings::new().compress(&[]), [] as [u8; 0]);
}

#[test]
fn bitstream_to_bytes_after_eof_read_or_huge_seek_does_not_panic_or_oom() {
    let mut stream = BitStream::new(vec![0x0123_4567_89ab_cdef]);
    assert_eq!(stream.read_bits(64), 0x0123_4567_89ab_cdef);
    assert_eq!(stream.read_bits(64), 0);
    assert_eq!(stream.read_bits(64), 0);
    // `next` is now 3 while `words.len()` is 1; previously panicked with slice OOB!
    assert_eq!(stream.to_bytes(), 0x0123_4567_89ab_cdefu64.to_le_bytes());

    stream.seek(1_000_000_000_000);
    assert_eq!(stream.to_bytes(), 0x0123_4567_89ab_cdefu64.to_le_bytes());
}

#[test]
fn bitstream_write_after_seek_past_end_zero_fills_gap() {
    let mut stream = BitStream::with_capacity(4);
    stream.write_bits(0xaaaa_aaaa_aaaa_aaaa, 64);
    // Seek to word 3 (bit 192), leaving words 1 and 2 unwritten.
    stream.seek(192);
    stream.write_bits(0x5555_5555_5555_5555, 64);
    assert_eq!(
        stream.words(),
        &[0xaaaa_aaaa_aaaa_aaaa, 0, 0, 0x5555_5555_5555_5555]
    );
    assert_eq!(stream.byte_len(), 32);
}

#[test]
fn bitstream_read_position_while_writing_first_word_does_not_underflow() {
    let mut stream = BitStream::default();
    stream.write_bit(true);
    stream.write_bits(0b101, 3);
    assert_eq!(stream.write_position(), 4);
    // Previously `0 * 64 - 4` panicked with subtraction underflow!
    assert_eq!(stream.read_position(), 0);
}

#[test]
#[should_panic(expected = "cannot read more than 64 bits")]
fn bitstream_read_bits_over_64_panics() {
    let mut stream = BitStream::new(vec![0]);
    let _ = stream.read_bits(65);
}

#[test]
#[should_panic(expected = "cannot write more than 64 bits")]
fn bitstream_write_bits_over_64_panics() {
    let mut stream = BitStream::new(vec![0]);
    stream.write_bits(0, 65);
}

#[test]
#[should_panic(expected = "cannot read more than 64 bits")]
fn bitreader_read_bits_over_64_panics() {
    let mut reader = BitReader::new(&[0u8; 8]);
    let _ = reader.read_bits(65);
}

#[test]
fn bitstream_and_bitreader_overflow_boundaries() {
    let mut stream = BitStream::default();
    stream.seek(u64::MAX);
    assert_eq!(stream.read_position(), u64::MAX);
    let expected_bytes = usize::try_from(((u64::MAX / 64) + 1) * 8).unwrap_or(usize::MAX);
    assert_eq!(stream.byte_len(), expected_bytes);
    assert!(!stream.read_bit());
    assert_eq!(stream.read_position(), u64::MAX);
    stream.skip(u32::MAX);
    assert_eq!(stream.read_position(), u64::MAX);

    let mut reader = BitReader::new(&[0xff; 16]);
    reader.seek(u64::MAX - 5);
    assert_eq!(reader.read_position(), u64::MAX - 5);
    assert_eq!(reader.read_bits(5), 0);
    assert_eq!(reader.read_position(), u64::MAX);
    reader.skip(100);
    assert_eq!(reader.read_position(), u64::MAX);
}

#[test]
fn bitstream_from_bytes_ignores_huge_min_words_allocation() {
    let stream = BitStream::from_bytes(&[1, 2, 3, 4, 5], usize::MAX);
    assert_eq!(stream.words().len(), 1);
    let mut s = stream;
    assert_eq!(s.read_bits(40), 0x0005_0403_0201);
    assert_eq!(s.read_bits(64), 0);
}

#[test]
fn word_chunked_pad_matches_bit_by_bit_writing() {
    for initial_bits in [0u32, 1, 7, 31, 63, 64, 65] {
        for pad_len in [0u32, 1, 5, 63, 64, 65, 128, 193, 500] {
            let mut bulk = BitStream::new(vec![u64::MAX; 16]);
            let mut slow = BitStream::new(vec![u64::MAX; 16]);

            for b in 0..initial_bits {
                bulk.write_bit(b % 2 == 0);
                slow.write_bit(b % 2 == 0);
            }
            bulk.pad(pad_len);
            for _ in 0..pad_len {
                slow.write_bit(false);
            }
            bulk.write_bits(0xdead_beef, 32);
            slow.write_bits(0xdead_beef, 32);
            assert_eq!(bulk.flush(), slow.flush());
            assert_eq!(bulk.to_bytes(), slow.to_bytes());
        }
    }
}

#[test]
fn bitreader_matches_bitstream_on_partial_slices() {
    for len in 0..=25 {
        let bytes: Vec<u8> = (0..len)
            .map(|i| (i as u8).wrapping_mul(37) ^ 0xa5)
            .collect();
        let mut stream = BitStream::from_bytes(&bytes, 8);
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.as_bytes(), bytes.as_slice());

        for step in [1u32, 0, 7, 13, 64, 3, 29, 64, 19] {
            if step == 1 {
                assert_eq!(reader.read_bit(), stream.read_bit());
            } else {
                assert_eq!(reader.read_bits(step), stream.read_bits(step));
            }
            assert_eq!(reader.read_position(), stream.read_position());
        }
        reader.seek(11);
        stream.seek(11);
        assert_eq!(reader.read_bits(37), stream.read_bits(37));
        reader.rewind();
        assert_eq!(reader.read_position(), 0);
    }
}

#[test]
fn settings_hash_error_display_and_checked_bounds() {
    let mut set = HashSet::new();
    set.insert(Settings::new());
    set.insert(Settings::fixed_rate(8.0));
    set.insert(Settings::reversible());
    assert_eq!(set.len(), 3);
    assert!(set.contains(&Settings::default()));

    let s = Settings::fixed_rate(8.0);
    assert_eq!(s.checked_max_stream_len(0, 100), Some(0));
    assert_eq!(
        s.checked_max_stream_len(64, 64),
        Some(s.max_stream_len(64, 64))
    );
    assert_eq!(s.checked_max_stream_len(usize::MAX, usize::MAX), None);
    assert_eq!(s.checked_max_stream_len(usize::MAX, 4), None);

    // `try_decompress` catches empty, mid-block truncated, and overflow counts.
    assert_eq!(s.try_decompress(&[], 0).unwrap().len(), 0);
    assert_eq!(s.try_decompress(&[], 1), Err(Error::InputTooShort));
    assert_eq!(
        Settings::new().try_decompress(&[0xff], 1),
        Err(Error::InputTooShort)
    );
    assert!(s.try_decompress(&[0u8; 16], usize::MAX).is_err());

    let errors = [
        Error::InputTooShort,
        Error::SizeOverflow,
        Error::InvalidMagic,
        Error::UnsupportedVersion(99),
        Error::InvalidHeader,
        Error::InvalidFieldLayout,
    ];
    for err in errors {
        assert_ne!(err.to_string(), "");
        assert!(err.source().is_none());
    }
}

#[test]
fn header_short_and_long_round_trip() {
    let cases = [
        (
            Header::new(
                ScalarType::Float,
                Dimensions::D2(100, 200),
                Settings::fixed_rate(8.0),
            ),
            HEADER_SHORT_BITS,
        ),
        (
            Header::new(
                ScalarType::Double,
                Dimensions::D3(64, 32, 16),
                Settings::fixed_precision(24),
            ),
            HEADER_SHORT_BITS,
        ),
        (
            Header::new(
                ScalarType::Int32,
                Dimensions::D1(1_000_000),
                Settings::fixed_accuracy(1e-3),
            ),
            HEADER_SHORT_BITS,
        ),
        (
            Header::new(
                ScalarType::Int64,
                Dimensions::D4(4, 8, 12, 16),
                Settings::reversible(),
            ),
            HEADER_SHORT_BITS,
        ),
        (
            Header::new(ScalarType::Float, Dimensions::D2(16, 16), Settings::new()),
            HEADER_SHORT_BITS,
        ),
        // Long 64-bit mode: 4D Double at 48 bits/value -> 12,288 bits/block (> 2048).
        (
            Header::new(
                ScalarType::Double,
                Dimensions::D4(4, 4, 4, 4),
                Settings::fixed_rate_for(ScalarType::Double, 4, 48.0),
            ),
            HEADER_LONG_BITS,
        ),
        // Long 64-bit mode: huge tolerance -> min_exponent > 845.
        (
            Header::new(
                ScalarType::Double,
                Dimensions::D2(8, 8),
                Settings::fixed_accuracy(1e260),
            ),
            HEADER_LONG_BITS,
        ),
    ];

    for (idx, (header, expected_bits)) in cases.into_iter().enumerate() {
        let mut stream = BitStream::with_capacity(4);
        let written = header.write(&mut stream).unwrap();
        assert_eq!(written, expected_bits, "case {idx}");
        let block: Block = core::array::from_fn(|k| k as f32 * 0.5);
        header.settings.encode_block(&mut stream, &block);
        stream.flush();

        let bytes = stream.to_bytes();
        assert_eq!(&bytes[..4], &[b'z', b'f', b'p', CODEC_VERSION]);

        let mut read_stream = BitStream::from_bytes(&bytes, 0);
        let decoded_header = read_header(&mut read_stream).unwrap();
        assert_eq!(decoded_header, header, "case {idx}");
        let mut decoded_block = [0.0; BLOCK_LEN];
        decoded_header
            .settings
            .decode_block(&mut read_stream, &mut decoded_block);

        let mut reader = BitReader::new(&bytes);
        let from_slice = Header::read_slice(&mut reader).unwrap();
        assert_eq!(from_slice, header, "case {idx}");
        let mut slice_block = [0.0; BLOCK_LEN];
        from_slice
            .settings
            .decode_block_slice(&mut reader, &mut slice_block);
        assert_eq!(
            decoded_block.map(f32::to_bits),
            slice_block.map(f32::to_bits)
        );
    }
}

#[test]
fn header_rejects_invalid_inputs() {
    assert_eq!(Dimensions::D1(4).rank(), 1);
    assert_eq!(Dimensions::D2(4, 4).rank(), 2);
    assert_eq!(Dimensions::D3(4, 4, 4).rank(), 3);
    assert_eq!(Dimensions::D4(4, 4, 4, 4).rank(), 4);

    let mut s = BitStream::default();
    assert_eq!(
        write_header(
            &mut s,
            &Header::new(ScalarType::Float, Dimensions::D2(0, 4), Settings::new())
        ),
        Err(Error::InvalidHeader)
    );
    assert_eq!(
        write_header(
            &mut s,
            &Header::new(
                ScalarType::Float,
                Dimensions::D3(1 << 17, 4, 4),
                Settings::new()
            )
        ),
        Err(Error::InvalidHeader)
    );
    assert_eq!(
        read_header_slice(&mut BitReader::new(b"zf")),
        Err(Error::InputTooShort)
    );
    assert_eq!(
        read_header_slice(&mut BitReader::new(&[
            b'b', b'a', b'd', 5, 0, 0, 0, 0, 0, 0, 0, 0
        ])),
        Err(Error::InvalidMagic)
    );
    assert_eq!(
        read_header_slice(&mut BitReader::new(&[
            b'z', b'f', b'p', 4, 0, 0, 0, 0, 0, 0, 0, 0
        ])),
        Err(Error::UnsupportedVersion(4))
    );
    assert_eq!(
        read_header_slice(&mut BitReader::new(&[
            b'z',
            b'f',
            b'p',
            CODEC_VERSION,
            0,
            0
        ])),
        Err(Error::InputTooShort)
    );
}

#[test]
fn blocks_1d_3d_and_double_2d_lossy_and_reversible() {
    // 1D f32
    let blocks_1d: Vec<Block1d> = (0..12)
        .map(|b| core::array::from_fn(|i| ((b * 4 + i) as f32 * 0.15).sin() * 10.0))
        .collect();
    let acc_1d = Settings::fixed_accuracy(1e-3);
    let bytes_1d = acc_1d.compress_1d(&blocks_1d);
    let dec_1d = acc_1d
        .try_decompress_1d(&bytes_1d, blocks_1d.len())
        .unwrap();
    for (orig, dec) in blocks_1d.iter().zip(&dec_1d) {
        for (a, b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-3, "1d diff: {a} vs {b}");
        }
    }
    let rate_1d = Settings::fixed_rate_for(ScalarType::Float, 1, 16.0);
    let mut s1 = BitStream::with_capacity(4);
    assert_eq!(rate_1d.encode_block_1d(&mut s1, &blocks_1d[0]), 64);
    s1.flush();
    s1.rewind();
    let mut b1 = [0.0; BLOCK_1D_LEN];
    assert_eq!(rate_1d.decode_block_1d(&mut s1, &mut b1), 64);

    // 3D f32
    let blocks_3d: Vec<Block3d> = (0..5)
        .map(|b| {
            core::array::from_fn(|idx| {
                let (x, y, z) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3);
                (b as f32) + x as f32 * 0.25 + y as f32 * 0.5 - z as f32 * 0.125
            })
        })
        .collect();
    let acc_3d = Settings::fixed_accuracy(1e-4);
    let bytes_3d = acc_3d.compress_3d(&blocks_3d);
    let dec_3d = acc_3d
        .try_decompress_3d(&bytes_3d, blocks_3d.len())
        .unwrap();
    for (orig, dec) in blocks_3d.iter().zip(&dec_3d) {
        for (a, b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-4, "3d diff: {a} vs {b}");
        }
    }
    let mut s3 = BitStream::with_capacity(64);
    let written_3d = Settings::reversible().encode_block_3d(&mut s3, &blocks_3d[1]);
    s3.flush();
    s3.rewind();
    let mut b3 = [0.0; BLOCK_3D_LEN];
    assert_eq!(
        Settings::reversible().decode_block_3d(&mut s3, &mut b3),
        written_3d
    );
    assert_eq!(b3.map(f32::to_bits), blocks_3d[1].map(f32::to_bits));

    // 2D f64
    let blocks_f64: Vec<BlockDouble> = (0..8)
        .map(|b| core::array::from_fn(|k| ((b * 16 + k) as f64 * 0.11).sin() * 1e6))
        .collect();
    let acc_f64 = Settings::fixed_accuracy(1e-6);
    let bytes_f64 = acc_f64.compress_double(&blocks_f64);
    let dec_f64 = acc_f64
        .try_decompress_double(&bytes_f64, blocks_f64.len())
        .unwrap();
    for (orig, dec) in blocks_f64.iter().zip(&dec_f64) {
        for (a, b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-6, "f64 diff: {a} vs {b}");
        }
    }
    let mut sd = BitStream::with_capacity(32);
    let rate_f64 = Settings::fixed_rate_for(ScalarType::Double, 2, 16.0);
    assert_eq!(rate_f64.encode_block_double(&mut sd, &blocks_f64[0]), 256);
    sd.rewind();
    let mut bd = [0.0; BLOCK_LEN];
    assert_eq!(rate_f64.decode_block_double(&mut sd, &mut bd), 256);
}

#[test]
fn reversible_mode_is_bit_exact_across_special_ieee_values() {
    let rev = Settings::reversible();

    // 1. All +0.0 takes 1 bit.
    let mut s = BitStream::with_capacity(2);
    assert_eq!(rev.encode_block(&mut s, &[0.0; BLOCK_LEN]), 1);

    // 2. Signed zeros, subnormals, infinities, NaNs with custom payloads, and huge dynamic range.
    let special_f32: Block = [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-38,
        -1e38,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_1234),
        core::f32::consts::PI,
        -core::f32::consts::E,
    ];
    let smooth_f32: Block = core::array::from_fn(|k| 100.0 + k as f32 * 0.25);

    // Smooth BFP block compresses well below 512 raw bits while remaining bit-exact.
    let mut smooth_stream = BitStream::with_capacity(16);
    let smooth_bits = rev.encode_block(&mut smooth_stream, &smooth_f32);
    assert!(smooth_bits < 256, "smooth_bits = {smooth_bits}");

    let encoded = rev.compress(&[[0.0; 16], smooth_f32, special_f32]);
    let decoded = rev.try_decompress(&encoded, 3).unwrap();
    assert_eq!(decoded[0].map(f32::to_bits), [0u32; 16]);
    assert_eq!(decoded[1].map(f32::to_bits), smooth_f32.map(f32::to_bits));
    assert_eq!(decoded[2].map(f32::to_bits), special_f32.map(f32::to_bits));

    // Also verify 1D f32, 3D f32, and 2D f64 reversible with special values!
    let special_1d: Block1d = [
        -0.0,
        f32::from_bits(0x7fc0_beef),
        f32::INFINITY,
        f32::from_bits(3),
    ];
    let dec_1d = rev
        .try_decompress_1d(&rev.compress_1d(&[special_1d]), 1)
        .unwrap()[0];
    assert_eq!(dec_1d.map(f32::to_bits), special_1d.map(f32::to_bits));

    let special_3d: Block3d = core::array::from_fn(|i| special_f32[i % 16]);
    let dec_3d = rev
        .try_decompress_3d(&rev.compress_3d(&[special_3d]), 1)
        .unwrap()[0];
    assert_eq!(dec_3d.map(f32::to_bits), special_3d.map(f32::to_bits));

    let special_f64: BlockDouble = [
        0.0,
        -0.0,
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::MIN_POSITIVE,
        1e-300,
        -1e300,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_1234_5678),
        f64::from_bits(0xfff8_abcd_0000_0001),
        core::f64::consts::PI,
        -core::f64::consts::SQRT_2,
        42.125,
    ];
    let smooth_f64: BlockDouble = core::array::from_fn(|k| 10.0 + k as f64 * 0.125);
    let dec_f64 = rev
        .try_decompress_double(&rev.compress_double(&[smooth_f64, special_f64]), 2)
        .unwrap();
    assert_eq!(dec_f64[0].map(f64::to_bits), smooth_f64.map(f64::to_bits));
    assert_eq!(dec_f64[1].map(f64::to_bits), special_f64.map(f64::to_bits));
}

#[test]
fn strided_2d_field_partial_blocks_and_layouts() {
    // Arbitrary unaligned dimensions (not multiples of 4) in lossy & reversible modes.
    for &(w, h) in &[
        (1, 1),
        (1, 5),
        (3, 1),
        (2, 2),
        (3, 7),
        (5, 9),
        (7, 11),
        (13, 6),
    ] {
        let field: Vec<f32> = (0..w * h)
            .map(|idx| {
                let (x, y) = (idx % w, idx / w);
                (x as f32 * 0.3).sin() + (y as f32 * 0.2).cos() * 5.0
            })
            .collect();

        // Accuracy mode
        let acc = Settings::fixed_accuracy(1e-3);
        let bytes = compress_field_2d(&acc, &field, w, h, 1, w).unwrap();
        let mut out = vec![-999.0f32; w * h];
        decompress_field_2d(&acc, &bytes, &mut out, w, h, 1, w).unwrap();
        for (a, b) in field.iter().zip(&out) {
            assert!((a - b).abs() <= 1e-3, "{w}x{h}: {a} vs {b}");
        }

        // Reversible mode (bit-exact!)
        let rev = Settings::reversible();
        let rev_bytes = rev.compress_field_2d(&field, w, h, 1, w).unwrap();
        let mut rev_out = vec![0.0f32; w * h];
        rev.decompress_field_2d(&rev_bytes, &mut rev_out, w, h, 1, w)
            .unwrap();
        assert_eq!(
            rev_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            field.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // Interleaved RGBA (4 channels, stride_x = 4, stride_y = 4 * width) on 7 x 5 image:
    // compress channel 1 (green) without disturbing channels 0, 2, 3!
    let (w, h) = (7, 5);
    let mut rgba: Vec<f32> = (0..w * h * 4).map(|i| i as f32 * 0.125).collect();
    let rev = Settings::reversible();
    let green_bytes = rev.compress_field_2d(&rgba[1..], w, h, 4, 4 * w).unwrap();
    let mut dst = vec![-1.0f32; w * h * 4];
    rev.decompress_field_2d(&green_bytes, &mut dst[1..], w, h, 4, 4 * w)
        .unwrap();
    for pixel in 0..w * h {
        assert_eq!(dst[pixel * 4].to_bits(), (-1.0f32).to_bits());
        assert_eq!(dst[pixel * 4 + 1].to_bits(), rgba[pixel * 4 + 1].to_bits());
        assert_eq!(dst[pixel * 4 + 2].to_bits(), (-1.0f32).to_bits());
        assert_eq!(dst[pixel * 4 + 3].to_bits(), (-1.0f32).to_bits());
    }
    rgba[0] = 0.0;

    // Column-major layout (stride_x = height, stride_y = 1) on 6 x 5 matrix.
    let (cw, ch) = (6, 5);
    let col_major: Vec<f32> = (0..cw * ch).map(|i| (i as f32).sqrt()).collect();
    let col_bytes = rev.compress_field_2d(&col_major, cw, ch, ch, 1).unwrap();
    let mut col_out = vec![0.0f32; cw * ch];
    rev.decompress_field_2d(&col_bytes, &mut col_out, cw, ch, ch, 1)
        .unwrap();
    assert_eq!(col_out, col_major);

    // Empty fields and invalid layouts.
    assert_eq!(
        rev.compress_field_2d(&[], 0, 10, 1, 0).unwrap(),
        [] as [u8; 0]
    );
    let mut empty_out: [f32; 0] = [];
    rev.decompress_field_2d(&[], &mut empty_out, 5, 0, 1, 5)
        .unwrap();
    assert_eq!(
        rev.compress_field_2d(&[0.0; 5], 3, 3, 1, 3),
        Err(Error::InvalidFieldLayout)
    );
    assert_eq!(
        rev.compress_field_2d(&[0.0; 16], 3, 3, 0, 3),
        Err(Error::InvalidFieldLayout)
    );
    assert_eq!(
        rev.compress_field_2d(&[0.0; 16], 2, 2, 1, 1),
        Err(Error::InvalidFieldLayout)
    );
    assert_eq!(
        Settings::fixed_rate(8.0).decompress_field_2d(&[0u8; 4], &mut [0.0; 16], 4, 4, 1, 4),
        Err(Error::InputTooShort)
    );
}
