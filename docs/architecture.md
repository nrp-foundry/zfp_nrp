# Architecture Overview — zfp_nrp

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Zero-dependency `#![no_std]` + `alloc` array compression crate consisting of `src/bitstream.rs` (bitplane word I/O), `src/codec.rs` (1D-4D block lifting transforms, negabinary embedded coding, and strided 2D/3D field coders), and `src/header.rs` (`.zfp` headers).

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

Zero external dependencies, `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` compatibility out of the box, lossless round-trip in reversible mode, and bit-for-bit parity with LLNL `zfp` v1.0.1.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
