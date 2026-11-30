# Guide

[Overview](../README.md) · **Guide** · [Verification](verification.md) · [Performance](performance.md)

---

- [How zfp codes a block](#how-zfp-codes-a-block)
- [Choosing a mode](#choosing-a-mode)
- [Block types and dimensions](#block-types-and-dimensions)
- [Strided 2D and 3D fields and headers](#strided-2d-and-3d-fields-and-headers)
- [Coding blocks one at a time](#coding-blocks-one-at-a-time)
- [Correspondence with zfp](#correspondence-with-zfp)
- [Differences from zfp](#differences-from-zfp)

## How zfp codes a block

A block holds `4^d` scalars (`4` in 1D, `4 × 4` in 2D, `4 × 4 × 4` in 3D, `4 × 4 × 4 × 4` in
4D). zfp stores a floating-point block in four steps:

1. **Common exponent.** The exponent of the largest magnitude is written once, and every
   value becomes a signed integer scaled by it.

2. **Decorrelation.** A separable lifting transform along each active axis leaves most
   coefficients of smooth data near zero.

3. **Reordering and negabinary mapping.** Coefficients are ordered from low to high total
   sequency (`perm_1`..`perm_4`) and mapped to negabinary so small magnitudes of either sign
   have few significant bits.

4. **Embedded bit planes.** Bit planes are run-coded from most significant to least
   significant, stopping as soon as the mode's bit, precision, or accuracy budget is met.

An all-`+0.0` (or all-`0` integer) block takes a single bit. Integer blocks skip the exponent
step and apply zfp's reversible lifting transform directly to negabinary bit planes.

## Choosing a mode

| Mode | Constructor | Each block takes | Use it for |
|---|---|---|---|
| Fixed rate (2D `f32`) | `Settings::fixed_rate(bits_per_value)` | Exactly `16 × rate` bits (at least 9) | Known size and O(1) random access |
| Fixed rate (any type/dim) | `Settings::fixed_rate_for(scalar, dims, rate)` | Exactly `4^dims × rate` bits | Fixed-rate 1D–4D floats, doubles, or integers |
| Fixed precision | `Settings::fixed_precision(planes)` | Up to `planes` bit planes | Bounded relative error (or integer plane truncation) |
| Fixed accuracy | `Settings::fixed_accuracy(tolerance)` | Bit planes down to `tolerance` | Bounded absolute error on floats/doubles |
| Reversible | `Settings::reversible()` | Lossless bit planes | Bit-exact lossless floats (including `-0.0`, `NaN`) & integers |
| Defaults | `Settings::new()` | Up to `MAX_BITS` (16,658 bits) | Near-lossless floats, lossless integers |

`Settings::max_stream_len`, `Settings::max_stream_len_3d`, and `Settings::max_stream_len_4d`
(along with their `checked_*` counterparts) return the upper-bound byte size of a compressed
`f32` field (`zfp_stream_maximum_size`).

## Block types and dimensions

| Scalar | 1D (`4`) | 2D (`16`) | 3D (`64`) | 4D (`256`) |
|---|---|---|---|---|
| `f32` | `Block1d` (`compress_1d`) | `Block` (`compress`) | `Block3d` (`compress_3d`) | `Block4d` (`compress_4d`) |
| `f64` | `BlockDouble1d` (`compress_f64_1d`) | `BlockDouble` (`compress_double`) | `BlockDouble3d` (`compress_f64_3d`) | — |
| `i32` | `BlockInt1d` (`compress_i32_1d`) | `BlockInt2d` (`compress_i32_2d`) | `BlockInt3d` (`compress_i32_3d`) | — |
| `i64` | — | `BlockLong2d` (`compress_i64_2d`) | — | — |

```rust
use zfp_nrp::{Block4d, BlockDouble3d, BlockInt2d, ScalarType, Settings};

// 4D f32 fixed-rate coding: 4 bits/value * 256 values = 1024 bits (128 bytes).
let rate_4d = Settings::fixed_rate_for(ScalarType::Float, 4, 4.0);
let b4: Block4d = core::array::from_fn(|i| (i as f32 * 0.05).cos());
let bytes_4d = rate_4d.compress_4d(&[b4]);
assert_eq!(bytes_4d.len(), 128);
let _ = rate_4d.try_decompress_4d(&bytes_4d, 1).unwrap();

// 3D f64 fixed-accuracy coding.
let acc_f64 = Settings::fixed_accuracy(1e-9);
let b_f64: BlockDouble3d = core::array::from_fn(|i| (i as f64 * 0.1).sin());
let dec_f64 = acc_f64
    .try_decompress_f64_3d(&acc_f64.compress_f64_3d(&[b_f64]), 1)
    .unwrap();
assert!(b_f64.iter().zip(&dec_f64[0]).all(|(a, b)| (a - b).abs() <= 1e-9));

// 2D i32 lossless reversible coding across the full i32 range.
let rev = Settings::reversible();
let b_i32: BlockInt2d = core::array::from_fn(|i| 10_000 + i as i32 * 3);
assert_eq!(rev.try_decompress_i32_2d(&rev.compress_i32_2d(&[b_i32]), 1).unwrap()[0], b_i32);
```

## Strided 2D and 3D fields and headers

`compress_field_2d` / `decompress_field_2d` and `compress_field_3d` / `decompress_field_3d`
compress whole 2D and 3D `f32` arrays of arbitrary extents and element strides (including
interleaved multi-channel buffers or column-major layouts), extrapolating partial boundary
blocks with zfp's symmetric `fwd_pad`.

To write or read a self-describing `.zfp` stream carrying `ZFP_HEADER_FULL` metadata, use
`compress_field_3d_with_header` and `decompress_field_3d_with_header`, or `Header` /
`write_header` / `read_header_slice` directly:

```rust
use zfp_nrp::{Settings, compress_field_3d, decompress_field_3d};

let (nx, ny, nz) = (9, 7, 5);
let field: Vec<f32> = (0..nx * ny * nz).map(|i| i as f32 * 0.125).collect();
let rev = Settings::reversible();

let bytes = compress_field_3d(&rev, &field, nx, ny, nz, 1, nx, nx * ny).unwrap();
let mut out = vec![0.0f32; field.len()];
decompress_field_3d(&rev, &bytes, &mut out, nx, ny, nz, 1, nx, nx * ny).unwrap();
assert_eq!(out, field);
```

## Coding blocks one at a time

To mix blocks with custom framing or random-access offsets, encode into a `BitStream` and
decode from either a `BitStream` or a zero-copy `BitReader`:

```rust
use zfp_nrp::{BitReader, BitStream, Block, Settings};

let settings = Settings::fixed_precision(16);
let block: Block = core::array::from_fn(|k| k as f32);

let mut stream = BitStream::with_capacity(settings.max_stream_len(4, 4) / 8);
let bits = settings.encode_block(&mut stream, &block);
stream.flush();

let bytes = stream.to_bytes();
let mut reader = BitReader::new(&bytes);
let mut decoded = [0.0; 16];
assert_eq!(settings.decode_block_slice(&mut reader, &mut decoded), bits);
```

## Correspondence with zfp

| zfp | `zfp_nrp` |
|---|---|
| `zfp_stream_open` | `Settings::new` |
| `zfp_stream_set_reversible` | `Settings::reversible` |
| `zfp_stream_set_rate` | `Settings::fixed_rate` / `Settings::fixed_rate_for` |
| `zfp_stream_set_precision` | `Settings::fixed_precision` |
| `zfp_stream_set_accuracy` | `Settings::fixed_accuracy` |
| `zfp_stream_maximum_size` | `Settings::max_stream_len` / `max_stream_len_3d` / `max_stream_len_4d` |
| `zfp_encode_block_float_1..4` | `Settings::encode_block_1d` / `encode_block` / `encode_block_3d` / `encode_block_4d` |
| `zfp_encode_block_double_1..3` | `Settings::encode_block_f64_1d` / `encode_block_double` / `encode_block_f64_3d` |
| `zfp_encode_block_int32_1..3` | `Settings::encode_block_i32_1d` / `encode_block_i32_2d` / `encode_block_i32_3d` |
| `zfp_encode_block_int64_2` | `Settings::encode_block_i64_2d` |
| `zfp_write_header` / `zfp_read_header` | `write_header` / `read_header` / `read_header_slice` |
| `bitstream.inl` (64-bit words) | `BitStream` / `BitReader` |

## Differences from zfp

- **Settings and stream are separate.** zfp's `zfp_stream` bundles parameters with a mutable
  stream pointer; here `Settings` is `Copy` and passed immutable alongside a `BitStream` or
  `BitReader`.

- **Memory safety past the end of a stream.** Reading past the end of a `BitStream` or
  `BitReader` yields zero bits rather than reading out-of-bounds memory, while `try_decompress*`
  and `decompress_field_*` return `Err(Error::InputTooShort)` if truncated.

- **Platform-independent out-of-range casts.** Out-of-range float-to-int conversions and `NaN`
  quantization match x86-64 semantics identically across ARM, WebAssembly, and x86 targets.
