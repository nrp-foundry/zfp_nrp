//! Integration tests for 4D `f32`, 1D & 3D `f64`, 1D/2D/3D `i32` & 2D `i64` integer coders,
//! and strided 3D field compression with and without `.zfp` headers.

use zfp_nrp::{
    BLOCK_1D_LEN, BLOCK_3D_LEN, BLOCK_4D_LEN, BLOCK_LEN, BitReader, BitStream, Block4d,
    BlockDouble1d, BlockDouble3d, BlockInt1d, BlockInt2d, BlockInt3d, BlockLong2d, Dimensions,
    Error, HEADER_LONG_BITS, HEADER_SHORT_BITS, Header, ScalarType, Settings, compress_field_3d,
    compress_field_3d_with_header, decompress_field_3d, decompress_field_3d_with_header,
    write_header,
};

#[test]
fn block_4d_f32_lossy_and_reversible_all_modes() {
    let blocks: Vec<Block4d> = (0..4)
        .map(|b| {
            core::array::from_fn(|idx| {
                let (x, y, z, w) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3, (idx >> 6) & 3);
                let phase = (b as f32) * 0.7 + x as f32 * 0.21 + y as f32 * 0.17 - z as f32 * 0.13
                    + w as f32 * 0.09;
                phase.sin() * 25.0 + (x + y + z + w) as f32 * 0.5
            })
        })
        .collect();

    let acc = Settings::fixed_accuracy(1e-3);
    let acc_bytes = acc.compress_4d(&blocks);
    assert!(acc_bytes.len() <= acc.max_stream_len_4d(16, 4, 4, 4));
    let dec_acc = acc.try_decompress_4d(&acc_bytes, blocks.len()).unwrap();
    let dec_unchecked = acc.decompress_4d(&acc_bytes, blocks.len());
    for ((orig, dec), unchk) in blocks.iter().zip(&dec_acc).zip(&dec_unchecked) {
        assert_eq!(dec.map(f32::to_bits), unchk.map(f32::to_bits));
        for (&a, &b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-3, "4D accuracy diff: {a} vs {b}");
        }
    }

    let rate = Settings::fixed_rate_for(ScalarType::Float, 4, 8.0);
    assert_eq!(rate.max_bits(), 2048);
    let mut stream = BitStream::with_capacity(64);
    assert_eq!(rate.encode_block_4d(&mut stream, &blocks[0]), 2048);
    stream.flush();
    stream.rewind();
    let mut single = [0.0f32; BLOCK_4D_LEN];
    assert_eq!(rate.decode_block_4d(&mut stream, &mut single), 2048);

    let stream_bytes = stream.to_bytes();
    let mut reader = BitReader::new(&stream_bytes);
    let mut from_reader = [0.0f32; BLOCK_4D_LEN];
    assert_eq!(
        rate.decode_block_4d_from(&mut reader, &mut from_reader),
        2048
    );
    assert_eq!(single.map(f32::to_bits), from_reader.map(f32::to_bits));

    let mut sparse_last = [0.0f32; BLOCK_4D_LEN];
    sparse_last[255] = 16.0;
    let mut sparse_mid = [0.0f32; BLOCK_4D_LEN];
    sparse_mid[197] = -8.25;
    let prec = Settings::fixed_precision(28);
    let sparse_bytes = prec.compress_4d(&[[0.0; BLOCK_4D_LEN], sparse_mid, sparse_last]);
    let sparse_dec = prec.try_decompress_4d(&sparse_bytes, 3).unwrap();
    assert_eq!(sparse_dec[0].map(f32::to_bits), [0u32; BLOCK_4D_LEN]);
    for (a, b) in sparse_mid.iter().zip(&sparse_dec[1]) {
        assert!((a - b).abs() <= 1e-5);
    }
    for (a, b) in sparse_last.iter().zip(&sparse_dec[2]) {
        assert!((a - b).abs() <= 1e-5);
    }

    let rev = Settings::reversible();
    let special_4d: Block4d = core::array::from_fn(|i| match i % 8 {
        0 => 0.0,
        1 => -0.0,
        2 => f32::from_bits(1 + i as u32),
        3 => f32::INFINITY,
        4 => f32::NEG_INFINITY,
        5 => f32::from_bits(0x7fc0_0100 | i as u32),
        6 => f32::MAX,
        _ => -(i as f32) * 0.375,
    });
    let rev_bytes = rev.compress_4d(&[[0.0; BLOCK_4D_LEN], blocks[1], special_4d]);
    let rev_dec = rev.try_decompress_4d(&rev_bytes, 3).unwrap();
    assert_eq!(rev_dec[0].map(f32::to_bits), [0u32; BLOCK_4D_LEN]);
    assert_eq!(rev_dec[1].map(f32::to_bits), blocks[1].map(f32::to_bits));
    assert_eq!(rev_dec[2].map(f32::to_bits), special_4d.map(f32::to_bits));

    assert_eq!(acc.max_stream_len_4d(0, 8, 8, 8), 0);
    assert_eq!(
        acc.max_stream_len_4d(17, 0, 0, 0),
        acc.max_stream_len(17, 0)
    );
    assert_eq!(
        acc.max_stream_len_4d(17, 13, 0, 0),
        acc.max_stream_len(17, 13)
    );
    assert_eq!(
        acc.max_stream_len_4d(8, 8, 8, 0),
        acc.max_stream_len_3d(8, 8, 8)
    );
    assert_eq!(
        acc.checked_max_stream_len_4d(8, 12, 5, 9),
        Some(acc.max_stream_len_4d(8, 12, 5, 9))
    );
    assert_eq!(
        acc.checked_max_stream_len_4d(usize::MAX, usize::MAX, 4, 4),
        None
    );
    assert_eq!(acc.try_decompress_4d(&[], 1), Err(Error::InputTooShort));
}

#[test]
fn block_f64_1d_and_3d_all_modes() {
    let blocks_1d: Vec<BlockDouble1d> = (0..10)
        .map(|b| core::array::from_fn(|i| ((b * 4 + i) as f64 * 0.19).cos() * 1_000.0))
        .collect();
    let blocks_3d: Vec<BlockDouble3d> = (0..4usize)
        .map(|b| {
            core::array::from_fn(|idx| {
                let (x, y, z) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3);
                (b as f64) * 10.0 + x as f64 * 0.125 - y as f64 * 0.25 + (z as f64 * 0.3).sin()
            })
        })
        .collect();

    let rate_1d = Settings::fixed_rate_for(ScalarType::Double, 1, 16.0);
    let mut s1 = BitStream::with_capacity(4);
    assert_eq!(rate_1d.encode_block_f64_1d(&mut s1, &blocks_1d[0]), 64);
    s1.flush();
    s1.rewind();
    let mut d1 = [0.0; BLOCK_1D_LEN];
    assert_eq!(rate_1d.decode_block_f64_1d(&mut s1, &mut d1), 64);

    let rate_3d = Settings::fixed_rate_for(ScalarType::Double, 3, 12.0);
    let mut s3 = BitStream::with_capacity(32);
    assert_eq!(rate_3d.encode_block_f64_3d(&mut s3, &blocks_3d[0]), 768);
    s3.flush();
    s3.rewind();
    let mut d3 = [0.0; BLOCK_3D_LEN];
    assert_eq!(rate_3d.decode_block_f64_3d(&mut s3, &mut d3), 768);

    let acc = Settings::fixed_accuracy(1e-8);
    let bytes_1d = acc.compress_f64_1d(&blocks_1d);
    let dec_1d = acc
        .try_decompress_f64_1d(&bytes_1d, blocks_1d.len())
        .unwrap();
    assert_eq!(
        dec_1d
            .iter()
            .map(|b| b.map(f64::to_bits))
            .collect::<Vec<_>>(),
        acc.decompress_f64_1d(&bytes_1d, blocks_1d.len())
            .iter()
            .map(|b| b.map(f64::to_bits))
            .collect::<Vec<_>>()
    );
    for (orig, dec) in blocks_1d.iter().zip(&dec_1d) {
        for (&a, &b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-8, "f64 1d diff: {a} vs {b}");
        }
    }

    let prec = Settings::fixed_precision(40);
    let dec_3d_prec = prec
        .try_decompress_f64_3d(&prec.compress_f64_3d(&blocks_3d), blocks_3d.len())
        .unwrap();
    for (orig, dec) in blocks_3d.iter().zip(&dec_3d_prec) {
        for (&a, &b) in orig.iter().zip(dec) {
            assert!((a - b).abs() <= 1e-7, "f64 3d prec diff: {a} vs {b}");
        }
    }

    let bytes_3d_acc = acc.compress_f64_3d(&blocks_3d);
    let dec_3d_acc = acc
        .try_decompress_f64_3d(&bytes_3d_acc, blocks_3d.len())
        .unwrap();
    assert_eq!(
        dec_3d_acc
            .iter()
            .map(|b| b.map(f64::to_bits))
            .collect::<Vec<_>>(),
        acc.decompress_f64_3d(&bytes_3d_acc, blocks_3d.len())
            .iter()
            .map(|b| b.map(f64::to_bits))
            .collect::<Vec<_>>()
    );

    let rev = Settings::reversible();
    let special_1d: BlockDouble1d = [
        -0.0,
        f64::from_bits(1),
        f64::from_bits(0x7ff8_0000_dead_beef),
        f64::NEG_INFINITY,
    ];
    let rev_1d = rev
        .try_decompress_f64_1d(
            &rev.compress_f64_1d(&[[0.0; 4], blocks_1d[0], special_1d]),
            3,
        )
        .unwrap();
    assert_eq!(rev_1d[0].map(f64::to_bits), [0u64; 4]);
    assert_eq!(rev_1d[1].map(f64::to_bits), blocks_1d[0].map(f64::to_bits));
    assert_eq!(rev_1d[2].map(f64::to_bits), special_1d.map(f64::to_bits));

    let special_3d: BlockDouble3d = core::array::from_fn(|i| special_1d[i & 3]);
    let rev_3d = rev
        .try_decompress_f64_3d(
            &rev.compress_f64_3d(&[[0.0; 64], blocks_3d[1], special_3d]),
            3,
        )
        .unwrap();
    assert_eq!(rev_3d[0].map(f64::to_bits), [0u64; 64]);
    assert_eq!(rev_3d[1].map(f64::to_bits), blocks_3d[1].map(f64::to_bits));
    assert_eq!(rev_3d[2].map(f64::to_bits), special_3d.map(f64::to_bits));
}

#[test]
fn integer_block_coders_lossless_modes() {
    let i32_1d_smooth: BlockInt1d = [10_000, 10_004, 10_008, 10_012];
    let i32_1d_extremes: BlockInt1d = [i32::MIN, -1, 0, i32::MAX];

    let i32_2d_smooth: BlockInt2d =
        core::array::from_fn(|k| 100_000 + (k % 4) as i32 * 10 + (k / 4) as i32 * 20);
    let i32_2d_extremes: BlockInt2d = core::array::from_fn(|k| match k % 4 {
        0 => i32::MIN + k as i32,
        1 => i32::MAX - k as i32,
        2 => -(k as i32),
        _ => 0,
    });

    let i32_3d_smooth: BlockInt3d = core::array::from_fn(|idx| {
        let (x, y, z) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3);
        50_000 + x as i32 * 8 + y as i32 * 12 - z as i32 * 4
    });
    let i32_3d_extremes: BlockInt3d = core::array::from_fn(|k| i32_2d_extremes[k % 16]);

    let i64_2d_smooth: BlockLong2d = core::array::from_fn(|k| {
        1_000_000_000_000i64 + (k % 4) as i64 * 100 + (k / 4) as i64 * 250
    });
    let i64_2d_extremes: BlockLong2d = core::array::from_fn(|k| match k % 4 {
        0 => i64::MIN + k as i64,
        1 => i64::MAX - k as i64,
        2 => -1,
        _ => 0,
    });

    for mode in [Settings::reversible(), Settings::new()] {
        let b1 = mode.compress_i32_1d(&[[0; 4], i32_1d_smooth, i32_1d_extremes]);
        assert_eq!(
            mode.try_decompress_i32_1d(&b1, 3).unwrap(),
            vec![[0; 4], i32_1d_smooth, i32_1d_extremes]
        );
        assert_eq!(
            mode.decompress_i32_1d(&b1, 3),
            vec![[0; 4], i32_1d_smooth, i32_1d_extremes]
        );

        let b2 = mode.compress_i32_2d(&[[0; 16], i32_2d_smooth, i32_2d_extremes]);
        assert_eq!(
            mode.try_decompress_i32_2d(&b2, 3).unwrap(),
            vec![[0; 16], i32_2d_smooth, i32_2d_extremes]
        );
        assert_eq!(
            mode.decompress_i32_2d(&b2, 3),
            vec![[0; 16], i32_2d_smooth, i32_2d_extremes]
        );

        let b3 = mode.compress_i32_3d(&[[0; 64], i32_3d_smooth, i32_3d_extremes]);
        assert_eq!(
            mode.try_decompress_i32_3d(&b3, 3).unwrap(),
            vec![[0; 64], i32_3d_smooth, i32_3d_extremes]
        );
        assert_eq!(
            mode.decompress_i32_3d(&b3, 3),
            vec![[0; 64], i32_3d_smooth, i32_3d_extremes]
        );

        let bl2 = mode.compress_i64_2d(&[[0; 16], i64_2d_smooth, i64_2d_extremes]);
        assert_eq!(
            mode.try_decompress_i64_2d(&bl2, 3).unwrap(),
            vec![[0; 16], i64_2d_smooth, i64_2d_extremes]
        );
        assert_eq!(
            mode.decompress_i64_2d(&bl2, 3),
            vec![[0; 16], i64_2d_smooth, i64_2d_extremes]
        );
    }

    let mut rev_stream = BitStream::with_capacity(2);
    assert_eq!(
        Settings::reversible().encode_block_i32_2d(&mut rev_stream, &[0; BLOCK_LEN]),
        1
    );
    assert_eq!(
        Settings::reversible().encode_block_i64_2d(&mut rev_stream, &[0; BLOCK_LEN]),
        1
    );
}

#[test]
fn integer_block_coders_fixed_rate_and_precision() {
    let i32_1d_smooth: BlockInt1d = [10_000, 10_004, 10_008, 10_012];
    let i32_2d_smooth: BlockInt2d =
        core::array::from_fn(|k| 100_000 + (k % 4) as i32 * 10 + (k / 4) as i32 * 20);
    let i32_3d_smooth: BlockInt3d = core::array::from_fn(|idx| {
        let (x, y, z) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3);
        50_000 + x as i32 * 8 + y as i32 * 12 - z as i32 * 4
    });
    let i64_2d_smooth: BlockLong2d = core::array::from_fn(|k| {
        1_000_000_000_000i64 + (k % 4) as i64 * 100 + (k / 4) as i64 * 250
    });

    let rate_i32_2d = Settings::fixed_rate_for(ScalarType::Int32, 2, 16.0);
    let mut s = BitStream::with_capacity(8);
    assert_eq!(rate_i32_2d.encode_block_i32_2d(&mut s, &i32_2d_smooth), 256);
    s.flush();
    s.rewind();
    let mut dec_rate_i32 = [0i32; BLOCK_LEN];
    assert_eq!(
        rate_i32_2d.decode_block_i32_2d(&mut s, &mut dec_rate_i32),
        256
    );
    for (&a, &b) in i32_2d_smooth.iter().zip(&dec_rate_i32) {
        assert!((a - b).abs() <= 4, "i32 2d rate diff: {a} vs {b}");
    }

    let prec_i32_3d = Settings::fixed_precision(28);
    let mut s3 = BitStream::with_capacity(32);
    let written_3d = prec_i32_3d.encode_block_i32_3d(&mut s3, &i32_3d_smooth);
    s3.flush();
    s3.rewind();
    let mut dec_prec_3d = [0i32; BLOCK_3D_LEN];
    assert_eq!(
        prec_i32_3d.decode_block_i32_3d(&mut s3, &mut dec_prec_3d),
        written_3d
    );
    for (&a, &b) in i32_3d_smooth.iter().zip(&dec_prec_3d) {
        assert!((a - b).abs() <= 64, "i32 3d prec diff: {a} vs {b}");
    }

    let prec_i64_2d = Settings::fixed_precision(58);
    let mut sl = BitStream::with_capacity(32);
    let written_l2 = prec_i64_2d.encode_block_i64_2d(&mut sl, &i64_2d_smooth);
    sl.flush();
    sl.rewind();
    let mut dec_prec_l2 = [0i64; BLOCK_LEN];
    assert_eq!(
        prec_i64_2d.decode_block_i64_2d(&mut sl, &mut dec_prec_l2),
        written_l2
    );
    for (&a, &b) in i64_2d_smooth.iter().zip(&dec_prec_l2) {
        assert!((a - b).abs() <= 256, "i64 2d prec diff: {a} vs {b}");
    }

    let rate_i32_1d = Settings::fixed_rate_for(ScalarType::Int32, 1, 24.0);
    let mut s1 = BitStream::with_capacity(4);
    assert_eq!(rate_i32_1d.encode_block_i32_1d(&mut s1, &i32_1d_smooth), 96);
    s1.flush();
    s1.rewind();
    let mut dec_rate_1d = [0i32; BLOCK_1D_LEN];
    assert_eq!(
        rate_i32_1d.decode_block_i32_1d(&mut s1, &mut dec_rate_1d),
        96
    );
}

#[test]
fn strided_3d_fields_and_headers_round_trip() {
    for &(nx, ny, nz) in &[
        (1, 1, 1),
        (3, 2, 1),
        (1, 5, 3),
        (5, 6, 7),
        (9, 5, 11),
        (8, 8, 8),
    ] {
        let vol: Vec<f32> = (0..nx * ny * nz)
            .map(|idx| {
                let x = idx % nx;
                let y = (idx / nx) % ny;
                let z = idx / (nx * ny);
                (x as f32 * 0.25).sin() + (y as f32 * 0.3).cos() - (z as f32 * 0.15)
            })
            .collect();

        let acc = Settings::fixed_accuracy(1e-3);
        let with_hdr = compress_field_3d_with_header(&acc, &vol, nx, ny, nz).unwrap();
        let (hdr, dec_vol) = decompress_field_3d_with_header(&with_hdr).unwrap();
        assert_eq!(hdr.scalar_type, ScalarType::Float);
        assert_eq!(hdr.dimensions, Dimensions::D3(nx, ny, nz));
        assert_eq!(hdr.settings, acc);
        assert_eq!(dec_vol.len(), vol.len());
        for (&a, &b) in vol.iter().zip(&dec_vol) {
            assert!((a - b).abs() <= 1e-3, "{nx}x{ny}x{nz}: {a} vs {b}");
        }

        let rev = Settings::reversible();
        let raw_bytes = compress_field_3d(&rev, &vol, nx, ny, nz, 1, nx, nx * ny).unwrap();
        let mut raw_out = vec![-1.0f32; vol.len()];
        decompress_field_3d(&rev, &raw_bytes, &mut raw_out, nx, ny, nz, 1, nx, nx * ny).unwrap();
        assert_eq!(
            raw_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vol.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let rev_hdr_bytes = rev.compress_field_3d_with_header(&vol, nx, ny, nz).unwrap();
        let (rev_hdr, rev_hdr_out) = decompress_field_3d_with_header(&rev_hdr_bytes).unwrap();
        assert_eq!(rev_hdr.settings, rev);
        assert_eq!(
            rev_hdr_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vol.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    let long_rate = Settings::fixed_rate_for(ScalarType::Float, 3, 40.0);
    let mut hs = BitStream::with_capacity(4);
    assert_eq!(
        write_header(
            &mut hs,
            &Header::new(ScalarType::Float, Dimensions::D3(5, 5, 5), long_rate)
        )
        .unwrap(),
        HEADER_LONG_BITS
    );
    let small_vol: Vec<f32> = (0..125).map(|i| i as f32 * 0.5).collect();
    let long_stream = compress_field_3d_with_header(&long_rate, &small_vol, 5, 5, 5).unwrap();
    let (decoded_long_hdr, decoded_long_vol) =
        decompress_field_3d_with_header(&long_stream).unwrap();
    assert_eq!(decoded_long_hdr.settings, long_rate);
    assert_eq!(decoded_long_vol, small_vol);

    let mut hs_short = BitStream::with_capacity(4);
    assert_eq!(
        write_header(
            &mut hs_short,
            &Header::new(
                ScalarType::Float,
                Dimensions::D3(5, 5, 5),
                Settings::reversible()
            )
        )
        .unwrap(),
        HEADER_SHORT_BITS
    );
}

#[test]
fn strided_3d_interleaved_and_error_cases() {
    let (nx, ny, nz) = (6, 5, 3);
    let rgba_vol: Vec<f32> = (0..nx * ny * nz * 4).map(|i| i as f32 * 0.25).collect();
    let rev = Settings::reversible();
    let ch2 = rev
        .compress_field_3d(&rgba_vol[2..], nx, ny, nz, 4, 4 * nx, 4 * nx * ny)
        .unwrap();
    let mut dst_rgba = vec![-42.0f32; rgba_vol.len()];
    rev.decompress_field_3d(&ch2, &mut dst_rgba[2..], nx, ny, nz, 4, 4 * nx, 4 * nx * ny)
        .unwrap();
    for voxel in 0..nx * ny * nz {
        assert_eq!(dst_rgba[voxel * 4].to_bits(), (-42.0f32).to_bits());
        assert_eq!(dst_rgba[voxel * 4 + 1].to_bits(), (-42.0f32).to_bits());
        assert_eq!(
            dst_rgba[voxel * 4 + 2].to_bits(),
            rgba_vol[voxel * 4 + 2].to_bits()
        );
        assert_eq!(dst_rgba[voxel * 4 + 3].to_bits(), (-42.0f32).to_bits());
    }

    assert_eq!(
        rev.compress_field_3d(&[], 0, 4, 4, 1, 0, 0).unwrap(),
        [] as [u8; 0]
    );
    assert_eq!(
        rev.compress_field_3d(&[0.0; 10], 3, 3, 3, 1, 3, 9),
        Err(Error::InvalidFieldLayout)
    );
    assert_eq!(
        rev.compress_field_3d(&[0.0; 64], 3, 3, 3, 1, 1, 9),
        Err(Error::InvalidFieldLayout)
    );
    assert_eq!(
        compress_field_3d_with_header(&rev, &[], 0, 4, 4),
        Err(Error::InvalidHeader)
    );
    assert_eq!(
        compress_field_3d_with_header(&rev, &[0.0; 7], 2, 2, 2),
        Err(Error::InvalidFieldLayout)
    );

    let mut wrong_hdr_stream = BitStream::with_capacity(4);
    write_header(
        &mut wrong_hdr_stream,
        &Header::new(ScalarType::Double, Dimensions::D3(4, 4, 4), rev),
    )
    .unwrap();
    wrong_hdr_stream.flush();
    assert_eq!(
        decompress_field_3d_with_header(&wrong_hdr_stream.to_bytes()),
        Err(Error::InvalidHeader)
    );
}
