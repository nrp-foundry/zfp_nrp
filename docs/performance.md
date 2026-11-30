# Performance

[Overview](../README.md) · [Guide](guide.md) · [Verification](verification.md) · **Performance**

---

`examples/bench.rs` codes 200,000 2D `f32` blocks of smooth synthetic data (12.8 MB of `f32`
values) in each mode and reports the best of nine runs, while `examples/volume_3d.rs`
demonstrates 3D `.zfp` volume compression, strided multi-channel fields, and 4D/double/integer
block coding:

```sh
cargo run --release --example bench
cargo run --release --example volume_3d
```

## Key Optimizations

- **64-bit SWAR bit-matrix transposes.** 2D (`16 × 32` and `16 × 64`), 3D (`64 × 32` and
  `64 × 64`), and 4D (`256 × 32`) blocks transpose negabinary coefficients into bit planes and
  back via four-stage 64-bit SWAR butterflies rather than scalar bit-by-bit loops.

- **`trailing_zeros()` run-length bit-plane coding.** Insignificant zero runs and their group
  test framing bits are emitted in a single `write_bits` / word-chunked `pad` operation rather
  than one branch per bit.

- **Zero-copy reading & direct byte writing.** `BitReader` decodes little-endian 64-bit words
  directly from `&[u8]` without allocating an intermediate `Vec<u64>`, and `compress_into` /
  `compress_field_2d` / `compress_field_3d` stream directly into the caller's `Vec<u8>`.

## Throughput

Measured on one core of an Intel Xeon at 2.1 GHz, built for generic x86-64 (`examples/bench.rs`):

| Mode | Encode | Decode |
|---|---|---|
| Fixed rate, 8 bits per value | 169 MB/s | 215 MB/s |
| Fixed precision, 20 bit planes | 159 MB/s | 195 MB/s |
| Fixed accuracy, 10⁻³ | 152 MB/s | 168 MB/s |
| Defaults (near-lossless) | 126 MB/s | 113 MB/s |
