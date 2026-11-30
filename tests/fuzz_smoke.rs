//! Deterministic fuzz-smoke test feeding 600+ adversarial, truncated, bit-flipped,
//! header-spoofed, and pseudo-random inputs across all decoders and roundtrip invariants.

use zfp_nrp::{
    BitReader, BitStream, Block, Block1d, Block3d, Block4d, BlockDouble, BlockDouble1d,
    BlockDouble3d, BlockInt1d, BlockInt2d, BlockInt3d, BlockLong2d, CODEC_VERSION, Dimensions,
    Header, ScalarType, Settings, compress_field_3d_with_header, decompress_field_2d,
    decompress_field_3d, decompress_field_3d_with_header, read_header, read_header_slice,
    write_header,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

fn exercise_untrusted_bytes(data: &[u8], selector: u8) {
    let mut reader = BitReader::new(data);
    let _ = read_header_slice(&mut reader);
    let mut stream = BitStream::from_bytes(data, 0);
    let _ = read_header(&mut stream);
    let _ = decompress_field_3d_with_header(data);

    let settings = match selector & 3 {
        0 => Settings::fixed_rate_for(ScalarType::Float, 2, f64::from((selector >> 2) % 32 + 1)),
        1 => Settings::fixed_precision(u32::from((selector >> 2) % 64 + 1)),
        2 => Settings::fixed_accuracy(1e-3),
        _ => Settings::reversible(),
    };
    let count = usize::from((selector >> 4) & 3) + 1;

    let _ = settings.try_decompress_1d(data, count);
    let _ = settings.try_decompress(data, count);
    let _ = settings.try_decompress_3d(data, count);
    let _ = settings.try_decompress_4d(data, 1);
    let _ = settings.try_decompress_f64_1d(data, count);
    let _ = settings.try_decompress_double(data, count);
    let _ = settings.try_decompress_f64_3d(data, 1);
    let _ = settings.try_decompress_i32_1d(data, count);
    let _ = settings.try_decompress_i32_2d(data, count);
    let _ = settings.try_decompress_i32_3d(data, 1);
    let _ = settings.try_decompress_i64_2d(data, count);

    let mut out_2d = [0.0f32; 35];
    let _ = decompress_field_2d(&settings, data, &mut out_2d, 7, 5, 1, 7);
    let mut out_3d = [0.0f32; 45];
    let _ = decompress_field_3d(&settings, data, &mut out_3d, 5, 3, 3, 1, 5, 15);
}

#[test]
fn fuzz_smoke_adversarial_and_random_decodes() {
    let mut rng = Rng(0x5eed_cafe_d00d_beef);

    let mut spoof_huge_3d = BitStream::with_capacity(4);
    write_header(
        &mut spoof_huge_3d,
        &Header::new(
            ScalarType::Float,
            Dimensions::D3(65_536, 65_536, 65_536),
            Settings::reversible(),
        ),
    )
    .unwrap();
    spoof_huge_3d.flush();
    assert!(decompress_field_3d_with_header(&spoof_huge_3d.to_bytes()).is_err());

    let adversarial_seeds: &[&[u8]] = &[
        &[],
        &[0x00],
        &[0xff],
        &[0x00; 16],
        &[0xff; 64],
        &[0xaa; 128],
        &[b'z', b'f', b'p', CODEC_VERSION],
        &[
            b'z',
            b'f',
            b'p',
            CODEC_VERSION,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
        ],
        &[
            b'z',
            b'f',
            b'p',
            CODEC_VERSION,
            0xba,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
            0xff,
        ],
    ];
    for (i, &seed) in adversarial_seeds.iter().enumerate() {
        exercise_untrusted_bytes(seed, i as u8);
    }

    let base_vol: Vec<f32> = (0..5 * 5 * 5).map(|i| (i as f32 * 0.31).sin()).collect();
    let valid_zfp =
        compress_field_3d_with_header(&Settings::fixed_accuracy(1e-3), &base_vol, 5, 5, 5).unwrap();
    for cut in 0..=valid_zfp.len() {
        exercise_untrusted_bytes(&valid_zfp[..cut], cut as u8);
    }
    for case in 0..100u8 {
        let mut mutated = valid_zfp.clone();
        let flips = (rng.next_u32() % 6) + 1;
        for _ in 0..flips {
            let bit_idx = (rng.next_u32() as usize) % (mutated.len() * 8);
            mutated[bit_idx >> 3] ^= 1u8 << (bit_idx & 7);
        }
        exercise_untrusted_bytes(&mutated, case);
    }

    let mut buf = vec![0u8; 320];
    for iter in 0..450u16 {
        let len = (rng.next_u32() as usize % 320) + 1;
        rng.fill_bytes(&mut buf[..len]);
        if iter % 3 == 0 && len >= 4 {
            buf[0] = b'z';
            buf[1] = b'f';
            buf[2] = b'p';
            buf[3] = CODEC_VERSION;
        }
        exercise_untrusted_bytes(&buf[..len], iter as u8);
    }
}

#[test]
fn fuzz_smoke_reversible_roundtrip_matrix() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let rev = Settings::reversible();

    for _ in 0..100 {
        let b1: Block1d = core::array::from_fn(|_| f32::from_bits(rng.next_u32()));
        assert_eq!(
            rev.try_decompress_1d(&rev.compress_1d(&[b1]), 1).unwrap()[0].map(f32::to_bits),
            b1.map(f32::to_bits)
        );

        let b2: Block = core::array::from_fn(|_| f32::from_bits(rng.next_u32()));
        assert_eq!(
            rev.try_decompress(&rev.compress(&[b2]), 1).unwrap()[0].map(f32::to_bits),
            b2.map(f32::to_bits)
        );

        let b3: Block3d = core::array::from_fn(|_| f32::from_bits(rng.next_u32()));
        assert_eq!(
            rev.try_decompress_3d(&rev.compress_3d(&[b3]), 1).unwrap()[0].map(f32::to_bits),
            b3.map(f32::to_bits)
        );

        let b4: Block4d = core::array::from_fn(|_| f32::from_bits(rng.next_u32()));
        assert_eq!(
            rev.try_decompress_4d(&rev.compress_4d(&[b4]), 1).unwrap()[0].map(f32::to_bits),
            b4.map(f32::to_bits)
        );

        let bd1: BlockDouble1d = core::array::from_fn(|_| f64::from_bits(rng.next_u64()));
        assert_eq!(
            rev.try_decompress_f64_1d(&rev.compress_f64_1d(&[bd1]), 1)
                .unwrap()[0]
                .map(f64::to_bits),
            bd1.map(f64::to_bits)
        );

        let bd2: BlockDouble = core::array::from_fn(|_| f64::from_bits(rng.next_u64()));
        assert_eq!(
            rev.try_decompress_double(&rev.compress_double(&[bd2]), 1)
                .unwrap()[0]
                .map(f64::to_bits),
            bd2.map(f64::to_bits)
        );

        let bd3: BlockDouble3d = core::array::from_fn(|_| f64::from_bits(rng.next_u64()));
        assert_eq!(
            rev.try_decompress_f64_3d(&rev.compress_f64_3d(&[bd3]), 1)
                .unwrap()[0]
                .map(f64::to_bits),
            bd3.map(f64::to_bits)
        );

        let bi1: BlockInt1d = core::array::from_fn(|_| rng.next_u32() as i32);
        assert_eq!(
            rev.try_decompress_i32_1d(&rev.compress_i32_1d(&[bi1]), 1)
                .unwrap()[0],
            bi1
        );

        let bi2: BlockInt2d = core::array::from_fn(|_| rng.next_u32() as i32);
        assert_eq!(
            rev.try_decompress_i32_2d(&rev.compress_i32_2d(&[bi2]), 1)
                .unwrap()[0],
            bi2
        );

        let bi3: BlockInt3d = core::array::from_fn(|_| rng.next_u32() as i32);
        assert_eq!(
            rev.try_decompress_i32_3d(&rev.compress_i32_3d(&[bi3]), 1)
                .unwrap()[0],
            bi3
        );

        let bl2: BlockLong2d = core::array::from_fn(|_| rng.next_u64() as i64);
        assert_eq!(
            rev.try_decompress_i64_2d(&rev.compress_i64_2d(&[bl2]), 1)
                .unwrap()[0],
            bl2
        );
    }
}
