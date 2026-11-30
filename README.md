# zfp_nrp

**ZFP compression of floating-point and integer blocks and fields in pure, safe `#![no_std]` Rust.**

**Overview** · [Guide](docs/guide.md) · [Verification](docs/verification.md) · [Performance](docs/performance.md)

---

`zfp_nrp` is a native Rust port of the block and field coder of the
[zfp](https://github.com/LLNL/zfp) library v1.0.1, by Lawrence Livermore National Laboratory.
It compresses 1D, 2D, 3D, and 4D blocks of `f32`, 1D–3D blocks of `f64`, 1D–3D blocks of `i32`,
2D blocks of `i64`, and strided 2D and 3D `f32` fields at a fixed rate, a fixed precision, a
fixed error tolerance, or bit-for-bit losslessly in reversible mode.

## Highlights

- **Bit-identical 2D `f32` lossy output.** Every 2D `f32` lossy block matches zfp's bit for bit
  across fixed-rate, fixed-precision, fixed-accuracy, and default modes, verified against
  recorded golden streams.

- **Complete dimensionality and scalar matrix.**
  - `f32`: 1D (`Block1d`), 2D (`Block`), 3D (`Block3d`), and 4D (`Block4d`)
  - `f64`: 1D (`BlockDouble1d`), 2D (`BlockDouble`), and 3D (`BlockDouble3d`)
  - `i32` & `i64`: 1D–3D `i32` (`BlockInt1d`, `BlockInt2d`, `BlockInt3d`) and 2D `i64`
    (`BlockLong2d`)
  - Strided 2D and 3D `f32` whole-field compression (`compress_field_2d`, `compress_field_3d`)
    with `fwd_pad` partial-block extrapolation and `.zfp` `Header` streams
    (`compress_field_3d_with_header`, `decompress_field_3d_with_header`).

- **Zero dependencies & `#![no_std]` + `alloc`.** Pure Rust with no C compiler or build script,
  verified on `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`.

- **No `unsafe` code.** Enforced by `#![forbid(unsafe_code)]` across the library, tests,
  examples, and fuzz targets.

## Installation

```toml
[dependencies]
zfp_nrp = "0.4"
```

## Quick start

### 2D `f32` blocks

```rust
use zfp_nrp::{Block, Settings};

// Eight bits per value: every 4 × 4 block takes exactly 128 bits (16 bytes).
let settings = Settings::fixed_rate(8.0);
let blocks: [Block; 2] = [
    core::array::from_fn(|k| k as f32 * 0.25),
    core::array::from_fn(|k| (k as f32).sqrt()),
];

let bytes = settings.compress(&blocks);
assert_eq!(bytes.len(), 32);

let decoded = settings.try_decompress(&bytes, blocks.len()).unwrap();
for (block, decoded) in blocks.iter().zip(&decoded) {
    assert!(block.iter().zip(decoded).all(|(a, b)| (a - b).abs() < 0.05));
}
```

### Self-describing 3D `.zfp` volumes

```rust
use zfp_nrp::{
    Dimensions, Settings, compress_field_3d_with_header, decompress_field_3d_with_header,
};

let (nx, ny, nz) = (17, 13, 9); // Non-multiples of 4 are padded automatically via `fwd_pad`.
let volume: Vec<f32> = (0..nx * ny * nz)
    .map(|i| ((i as f32) * 0.05).sin() * 10.0)
    .collect();

let settings = Settings::fixed_accuracy(1e-3);
let stream = compress_field_3d_with_header(&settings, &volume, nx, ny, nz).unwrap();

let (header, restored) = decompress_field_3d_with_header(&stream).unwrap();
assert_eq!(header.dimensions, Dimensions::D3(nx, ny, nz));
assert!(volume.iter().zip(&restored).all(|(a, b)| (a - b).abs() <= 1e-3));
```

For strided multi-channel volumes, 4D `f32` (`Block4d`), `f64` (`BlockDouble1d`, `BlockDouble`,
`BlockDouble3d`), integer blocks (`BlockInt1d`–`BlockInt3d`, `BlockLong2d`), reversible mode,
and zero-copy `BitReader` decoding, see the [Guide](docs/guide.md) and `examples/volume_3d.rs`.

## Licence

BSD 3-Clause, as zfp is; see [`LICENSE`](LICENSE), which keeps zfp's copyright notice.

Bug reports and contributions are welcome, above all any block that `zfp_nrp` codes or
decodes differently from zfp.
