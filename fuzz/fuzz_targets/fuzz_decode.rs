#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use zfp_nrp::{
    BitReader, BitStream, ScalarType, Settings, decompress_field_2d, decompress_field_3d,
    decompress_field_3d_with_header, read_header, read_header_slice,
};

fuzz_target!(|data: &[u8]| {
    // 1. Self-describing header and 3D `.zfp` stream decoding on untrusted bytes.
    let mut reader = BitReader::new(data);
    let _ = read_header_slice(&mut reader);
    let mut stream = BitStream::from_bytes(data, 0);
    let _ = read_header(&mut stream);
    let _ = decompress_field_3d_with_header(data);

    if data.is_empty() {
        return;
    }

    let selector = data[0];
    let payload = &data[1..];
    let settings = match selector & 3 {
        0 => Settings::fixed_rate_for(ScalarType::Float, 2, f64::from((selector >> 2) % 32 + 1)),
        1 => Settings::fixed_precision(u32::from((selector >> 2) % 64 + 1)),
        2 => Settings::fixed_accuracy(1e-3),
        _ => Settings::reversible(),
    };
    let count = usize::from((selector >> 4) & 3) + 1;

    // 2. Checked block decoders across all dimensions and scalar types.
    let _ = settings.try_decompress_1d(payload, count);
    let _ = settings.try_decompress(payload, count);
    let _ = settings.try_decompress_3d(payload, count);
    let _ = settings.try_decompress_4d(payload, 1);
    let _ = settings.try_decompress_f64_1d(payload, count);
    let _ = settings.try_decompress_double(payload, count);
    let _ = settings.try_decompress_f64_3d(payload, 1);
    let _ = settings.try_decompress_i32_1d(payload, count);
    let _ = settings.try_decompress_i32_2d(payload, count);
    let _ = settings.try_decompress_i32_3d(payload, 1);
    let _ = settings.try_decompress_i64_2d(payload, count);

    // 3. Strided 2D & 3D partial-block field decoders.
    let mut out_2d = [0.0f32; 35];
    let _ = decompress_field_2d(&settings, payload, &mut out_2d, 7, 5, 1, 7);
    let mut out_3d = [0.0f32; 45];
    let _ = decompress_field_3d(&settings, payload, &mut out_3d, 5, 3, 3, 1, 5, 15);
});
