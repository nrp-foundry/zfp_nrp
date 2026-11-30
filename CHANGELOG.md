# Changelog

## 0.4.0

- **More block shapes and types, and 3D fields.** Added 4D `f32` (`Block4d`), 1D and 3D `f64`
  (`BlockDouble1d`, `BlockDouble3d`), 1D to 3D `i32` (`BlockInt1d`, `BlockInt2d`,
  `BlockInt3d`) and 2D `i64` (`BlockLong2d`) block coders, strided 3D field compression
  (`compress_field_3d`, `decompress_field_3d`) with `.zfp` header variants, and
  `max_stream_len_3d` / `max_stream_len_4d`. Added the `volume_3d` example. Existing output
  is unchanged.

- **`#![no_std]` targets checked in CI, and fuzzing.** CI now builds with default features
  off for `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`. Added `cargo fuzz` targets
  (`fuzz/`) and a `fuzz_smoke` test, and docs.rs now builds with every feature.

- The repository moved to <https://github.com/nrp-foundry/zfp_nrp>.

## 0.3.0

- **1D/3D/`f64` block coders, reversible mode, `.zfp` headers and 2D field helpers.** Added 1D
  `f32` (`Block1d`), 3D `f32` (`Block3d`) and 2D `f64` (`BlockDouble`) block encoders and
  decoders, lossless `Settings::reversible()` mode, `.zfp` stream header reading and writing
  (`Header`, `ScalarType`), and strided whole-field `compress_field_2d` /
  `decompress_field_2d` with `fwd_pad` boundary extrapolation.

- **`#![no_std]`, zero-copy `BitReader` and fallible APIs.** The crate is now `#![no_std]`
  (using `core` and `alloc` only), and adds `BitReader<'a>` for zero-allocation decoding,
  `compress_into`, `decompress_into`, `try_decompress` and `checked_max_stream_len`.

- **SWAR bit-plane coding and `BitStream` fixes.** Replaced scalar bit-plane loops with SWAR
  16×32 bit-matrix transposes and `trailing_zeros` run coding, fixed `Settings::compress`
  over-allocating 4× capacity (`blocks.len() * 4` words instead of bytes), removed eager
  zero-padding in `BitStream::from_bytes`, and guarded `BitStream` seek/flush/position edge
  cases against panics.

- Output for 2D `f32` lossy modes is unchanged, checked against zfp 1.0.1 on 40,000 streams
  (768,433 blocks).

## 0.2.1

- **Stricter lints, enforced in CI.** `Cargo.toml` turns on clippy's pedantic group for every
  target, and forbids `unsafe` code in the tests, examples and benchmarks as well as the
  library. Functions whose result should not be ignored are marked `#[must_use]`.

- Output is unchanged, checked against zfp on 40,000 streams (768,433 blocks), and so is speed.

## 0.2.0

- **Breaking: an idiomatic API.** `ZfpStream` is now `Settings`, built by one constructor
  per mode (`fixed_rate`, `fixed_precision`, `fixed_accuracy`, `new`), so every value is a
  valid setting. Blocks are coded with `Settings::encode_block` and
  `Settings::decode_block`, which replace `encode_block_float_2` and
  `decode_block_float_2`, and `maximum_size` is now `max_stream_len`. The constants lose
  their `ZFP_` prefix (`MAX_PRECISION`, `MIN_EXPONENT`), `Block` names a 4 × 4 block, and
  `BitStream`'s methods have descriptive names (`read_position`, `seek`, `byte_len`).

- **Compressing many blocks at once.** `Settings::compress` and `Settings::decompress` code
  a slice of blocks to bytes and back.

- **Rewritten as idiomatic Rust.** The coder no longer mirrors zfp's C line by line. Its
  output is unchanged, checked against zfp on 11.5 million blocks. Encoding is 2% to 8%
  faster and decoding unchanged (see [Performance](docs/performance.md)).

- **Matching zfp on empty fields.** `max_stream_len` gives zfp's answer for a field with no
  width (0) or no height (counted as one-dimensional).

- **Documentation.** Every public item is documented, the README is a short overview, and
  the detail is in [Guide](docs/guide.md), [Verification](docs/verification.md) and
  [Performance](docs/performance.md).

## 0.1.0

- First release: the zfp block coder, moved out of
  [rustbcx](https://github.com/nrp-foundry/rustbcx), where it was private to the tinyexr
  port.
