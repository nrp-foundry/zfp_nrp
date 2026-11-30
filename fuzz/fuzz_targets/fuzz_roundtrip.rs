#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use zfp_nrp::{
    BLOCK_1D_LEN, BLOCK_3D_LEN, BLOCK_4D_LEN, BLOCK_LEN, Block, Block1d, Block3d, Block4d,
    BlockDouble, BlockDouble1d, BlockDouble3d, BlockInt1d, BlockInt2d, BlockInt3d, BlockLong2d,
    ScalarType, Settings, compress_field_3d_with_header, decompress_field_3d_with_header,
};

fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    if bytes.is_empty() {
        return 0;
    }
    let mut out = [0u8; 4];
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = bytes[(idx * 4 + k) % bytes.len()];
    }
    u32::from_le_bytes(out)
}

fn read_u64(bytes: &[u8], idx: usize) -> u64 {
    u64::from(read_u32(bytes, idx * 2)) | (u64::from(read_u32(bytes, idx * 2 + 1)) << 32)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let rev = Settings::reversible();

    // 1. Reversible bit-exact roundtrip across arbitrary IEEE bit patterns & integers.
    let b1: Block1d = core::array::from_fn(|i| f32::from_bits(read_u32(data, i)));
    let d1 = rev.try_decompress_1d(&rev.compress_1d(&[b1]), 1).unwrap()[0];
    assert_eq!(d1.map(f32::to_bits), b1.map(f32::to_bits));

    let b2: Block = core::array::from_fn(|i| f32::from_bits(read_u32(data, i)));
    let d2 = rev.try_decompress(&rev.compress(&[b2]), 1).unwrap()[0];
    assert_eq!(d2.map(f32::to_bits), b2.map(f32::to_bits));

    let b3: Block3d = core::array::from_fn(|i| f32::from_bits(read_u32(data, i)));
    let d3 = rev.try_decompress_3d(&rev.compress_3d(&[b3]), 1).unwrap()[0];
    assert_eq!(d3.map(f32::to_bits), b3.map(f32::to_bits));

    let b4: Block4d = core::array::from_fn(|i| f32::from_bits(read_u32(data, i)));
    let d4 = rev.try_decompress_4d(&rev.compress_4d(&[b4]), 1).unwrap()[0];
    assert_eq!(d4.map(f32::to_bits), b4.map(f32::to_bits));

    let bd1: BlockDouble1d = core::array::from_fn(|i| f64::from_bits(read_u64(data, i)));
    let dd1 = rev
        .try_decompress_f64_1d(&rev.compress_f64_1d(&[bd1]), 1)
        .unwrap()[0];
    assert_eq!(dd1.map(f64::to_bits), bd1.map(f64::to_bits));

    let bd2: BlockDouble = core::array::from_fn(|i| f64::from_bits(read_u64(data, i)));
    let dd2 = rev
        .try_decompress_double(&rev.compress_double(&[bd2]), 1)
        .unwrap()[0];
    assert_eq!(dd2.map(f64::to_bits), bd2.map(f64::to_bits));

    let bd3: BlockDouble3d = core::array::from_fn(|i| f64::from_bits(read_u64(data, i)));
    let dd3 = rev
        .try_decompress_f64_3d(&rev.compress_f64_3d(&[bd3]), 1)
        .unwrap()[0];
    assert_eq!(dd3.map(f64::to_bits), bd3.map(f64::to_bits));

    let bi1: BlockInt1d = core::array::from_fn(|i| read_u32(data, i) as i32);
    assert_eq!(
        rev.try_decompress_i32_1d(&rev.compress_i32_1d(&[bi1]), 1)
            .unwrap()[0],
        bi1
    );

    let bi2: BlockInt2d = core::array::from_fn(|i| read_u32(data, i) as i32);
    assert_eq!(
        rev.try_decompress_i32_2d(&rev.compress_i32_2d(&[bi2]), 1)
            .unwrap()[0],
        bi2
    );

    let bi3: BlockInt3d = core::array::from_fn(|i| read_u32(data, i) as i32);
    assert_eq!(
        rev.try_decompress_i32_3d(&rev.compress_i32_3d(&[bi3]), 1)
            .unwrap()[0],
        bi3
    );

    let bl2: BlockLong2d = core::array::from_fn(|i| read_u64(data, i) as i64);
    assert_eq!(
        rev.try_decompress_i64_2d(&rev.compress_i64_2d(&[bl2]), 1)
            .unwrap()[0],
        bl2
    );

    // 2. Partial-block 3D field with `.zfp` header roundtrip.
    let nx = usize::from(data[0] % 7) + 1;
    let ny = usize::from(data[1] % 7) + 1;
    let nz = usize::from(data[2] % 6) + 1;
    let vol: Vec<f32> = (0..nx * ny * nz)
        .map(|i| f32::from_bits(read_u32(data, i)))
        .collect();
    let stream_bytes = compress_field_3d_with_header(&rev, &vol, nx, ny, nz).unwrap();
    let (_, back) = decompress_field_3d_with_header(&stream_bytes).unwrap();
    assert_eq!(
        back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vol.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 3. Fixed-rate bit budget invariant on 4D f32 (`256 * rate` bits).
    let rate_4d = Settings::fixed_rate_for(ScalarType::Float, 4, 4.0);
    let _ = (BLOCK_1D_LEN, BLOCK_LEN, BLOCK_3D_LEN, BLOCK_4D_LEN);
    assert_eq!(rate_4d.compress_4d(&[b4]).len(), 128);
});
