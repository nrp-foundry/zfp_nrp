//! End-to-end 3D volume, strided multi-channel field, and 4D/double/integer block example.
//!
//! ```sh
//! cargo run --release --example volume_3d
//! ```

use zfp_nrp::{
    BLOCK_4D_LEN, Block4d, BlockDouble3d, BlockInt3d, Dimensions, ScalarType, Settings,
    compress_field_3d, compress_field_3d_with_header, decompress_field_3d,
    decompress_field_3d_with_header,
};

/// Generates a smooth synthetic 3D scalar field (such as a pressure or temperature volume)
/// on an unaligned `(nx, ny, nz)` grid to exercise partial-block `fwd_pad` boundaries.
fn synthetic_volume(nx: usize, ny: usize, nz: usize) -> Vec<f32> {
    let mut vol = Vec::with_capacity(nx * ny * nz);
    for z in 0..nz {
        let fz = z as f32 / nz as f32;
        for y in 0..ny {
            let fy = y as f32 / ny as f32;
            for x in 0..nx {
                let fx = x as f32 / nx as f32;
                let wave = (fx * 6.0).sin() * (fy * 5.0).cos() * (fz * 4.0).cos();
                let radial = ((fx - 0.5).powi(2) + (fy - 0.5).powi(2) + (fz - 0.5).powi(2)).sqrt();
                vol.push(100.0 + 25.0 * wave - 12.0 * radial);
            }
        }
    }
    vol
}

fn error_stats(reference: &[f32], reconstructed: &[f32]) -> (f32, f64) {
    let mut max_err = 0.0f32;
    let mut sq_sum = 0.0f64;
    for (&a, &b) in reference.iter().zip(reconstructed) {
        let diff = (a - b).abs();
        max_err = max_err.max(diff);
        sq_sum += f64::from(diff) * f64::from(diff);
    }
    let rmse = (sq_sum / reference.len() as f64).sqrt();
    (max_err, rmse)
}

fn run_block_showcase() -> Result<(), zfp_nrp::Error> {
    let rev = Settings::reversible();
    let hyper_block: Block4d = core::array::from_fn(|idx| {
        let (x, y, z, w) = (idx & 3, (idx >> 2) & 3, (idx >> 4) & 3, (idx >> 6) & 3);
        (x + y + z + w) as f32 * 0.125
    });
    let hyper_stream = rev.compress_4d(&[hyper_block]);
    let decoded_hyper = rev.try_decompress_4d(&hyper_stream, 1)?[0];
    assert_eq!(
        decoded_hyper.map(f32::to_bits),
        hyper_block.map(f32::to_bits)
    );
    println!(
        "4D f32 block ({BLOCK_4D_LEN} values, {} B raw): {} B lossless reversible",
        size_of::<Block4d>(),
        hyper_stream.len()
    );

    let double_cube: BlockDouble3d =
        core::array::from_fn(|i| 1_000.0 + (i as f64 * 0.09).cos() * 0.5);
    let f64_settings = Settings::fixed_accuracy(1e-9);
    let double_stream = f64_settings.compress_f64_3d(&[double_cube]);
    let decoded_double_cube = f64_settings.try_decompress_f64_3d(&double_stream, 1)?[0];
    let max_f64_err = double_cube
        .iter()
        .zip(&decoded_double_cube)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "3D f64 block (64 values, 512 B raw): {} B at tol 1e-9 (max_err = {max_f64_err:.3e})",
        double_stream.len()
    );

    let int_cube: BlockInt3d = core::array::from_fn(|i| 50_000 + (i as i32) * 12);
    let int_stream = rev.compress_i32_3d(&[int_cube]);
    let decoded_int_cube = rev.try_decompress_i32_3d(&int_stream, 1)?[0];
    assert_eq!(decoded_int_cube, int_cube);
    println!(
        "3D i32 block (64 values, 256 B raw): {} B lossless reversible",
        int_stream.len()
    );
    Ok(())
}

fn main() -> Result<(), zfp_nrp::Error> {
    let (nx, ny, nz) = (37, 29, 19);
    let volume = synthetic_volume(nx, ny, nz);
    let raw_bytes = volume.len() * size_of::<f32>();
    println!(
        "3D f32 volume: {nx}x{ny}x{nz} ({} voxels, {raw_bytes} bytes)",
        volume.len()
    );

    let modes = [
        (
            "fixed rate (6 bpv)",
            Settings::fixed_rate_for(ScalarType::Float, 3, 6.0),
        ),
        ("fixed precision (16)", Settings::fixed_precision(16)),
        ("fixed accuracy (1e-3)", Settings::fixed_accuracy(1e-3)),
        ("reversible (lossless)", Settings::reversible()),
    ];

    for (label, settings) in modes {
        let zfp_bytes = compress_field_3d_with_header(&settings, &volume, nx, ny, nz)?;
        let (header, decoded) = decompress_field_3d_with_header(&zfp_bytes)?;
        assert_eq!(header.dimensions, Dimensions::D3(nx, ny, nz));
        assert_eq!(header.scalar_type, ScalarType::Float);

        let (max_err, rmse) = error_stats(&volume, &decoded);
        let ratio = raw_bytes as f64 / zfp_bytes.len() as f64;
        println!(
            "  {label:24} -> {:6} B ({ratio:5.2}x)   max_err = {max_err:.3e}   rmse = {rmse:.3e}",
            zfp_bytes.len(),
        );
    }

    let (vx, vy, vz) = (13, 11, 9);
    let velocity_xyz: Vec<f32> = (0..vx * vy * vz * 3)
        .map(|i| ((i as f32) * 0.07).sin() * 10.0)
        .collect();
    let (stride_x, stride_y, stride_z) = (3, 3 * vx, 3 * vx * vy);
    let acc = Settings::fixed_accuracy(5e-4);
    let vy_compressed = compress_field_3d(
        &acc,
        &velocity_xyz[1..],
        vx,
        vy,
        vz,
        stride_x,
        stride_y,
        stride_z,
    )?;
    let mut restored_xyz = vec![0.0f32; velocity_xyz.len()];
    decompress_field_3d(
        &acc,
        &vy_compressed,
        &mut restored_xyz[1..],
        vx,
        vy,
        vz,
        stride_x,
        stride_y,
        stride_z,
    )?;
    println!(
        "\nStrided 3D velocity Y-component ({vx}x{vy}x{vz}, stride 3): {} bytes compressed",
        vy_compressed.len()
    );

    run_block_showcase()
}
