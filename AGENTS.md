# zfp_nrp

> Pure, safe `#![no_std]` Rust port of LLNL `zfp` v1.0.1 1D-4D floating-point and integer block and strided-field compression (fixed-rate, fixed-precision, fixed-accuracy, and reversible lossless).

- **Stack:** Rust 2024 (MSRV 1.100, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero dependencies)
- **Single Source of Truth:** This file and `.agents/` govern all coding agents. Check `.agents/handoff.md` (if present) and any local `AGENTS.md` in subdirectories you touch.

## Commands

| Task | Command |
| :--- | :--- |
| Install | `cargo fetch` |
| Dev | `cargo test --lib` |
| Single Test | `cargo test --test golden <test_name> -- --nocapture` |
| Affected / Package Test | `cargo test --lib` |
| Full Test | `cargo test && cargo test --release` |
| Lint / Format | `cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo doc --no-deps` |
| Typecheck | `cargo check --target thumbv7em-none-eabihf && cargo check --target wasm32-unknown-unknown` |
| Build | `cargo build --release` |

## Boundaries

| Policy | Scope |
| :--- | :--- |
| **Do freely** | Read code, trace callers/graphs, run local tests/linters/builds, make focused edits on a feature branch, and execute approved plans continuously to completion without pausing between subtasks (recording reversible `[ASSUMPTION]` defaults for optional user override instead of stalling). |
| **Ask first** | *(Unless already covered by an approved plan)* Add/upgrade dependencies, alter public APIs or DB schemas, rename/delete shared modules, change CI/infra, edit `AGENTS.md` or `.agents/`, merge PRs, or do broad refactors. |
| **Never do** | Push directly to `main`, pass `--no-verify`, force-push shared branches, commit secrets/env files, run unapproved destructive resets (`reset --hard`, `DROP`), weaken checks/characterization tests, imitate quarantined legacy code, or guess past 2 failed bug hypotheses. |

## Task-Tier Routing

| Tier | Scope | Required Rigor |
| :--- | :--- | :--- |
| **Tier 1** | Localized fix / 1–2 files | Edit directly, run single test + lint, atomic commit, report concisely. No ceremony. |
| **Tier 2** | Multi-file feature or refactor | **Multi-Agent Default (`agent-orchestration`):** Conductor freezes contracts (`orchestrate plan`) → parallel disjoint-lease Workers → `orchestrate verify` + Fresh-Context Two-Stage Verifier, affected suite, `sync-docs` if public surface changed, Draft PR *(phase-isolated sequential fallback if single-agent runtime)*. |
| **Tier 3** | Schema, auth, infra, architecture | Explicit approval upfront + **Mandatory Multi-Agent Pipeline:** `spec-feature`/`threat-model` + Wave 0 contracts → parallel isolated Workers (or Clean-Room Specifier/Builder) → `orchestrate verify` + Fresh-Context Two-Stage Verifier, full suite, `sync-docs`, Draft PR, log ADR (`record-decision`). |

## Canonical Examples vs. Legacy Quarantine

| Pattern | Canonical Reference (Mirror This) |
| :--- | :--- |
| 1D-4D `f32`/`f64`/`i32`/`i64` block & field transform coder | [`src/codec.rs`](./src/codec.rs) |
| Word-level bitplane stream reader/writer | [`src/bitstream.rs`](./src/bitstream.rs) |
| `.zfp` metadata `Header` codec | [`src/header.rs`](./src/header.rs) |
| Bit-exact golden & multi-dimensionality test suites | [`tests/golden.rs`](./tests/golden.rs) · [`tests/dimensionality_and_types.rs`](./tests/dimensionality_and_types.rs) |

- **Legacy Quarantine (Do Not Imitate):** None (clean-room `#![forbid(unsafe_code)]` Rust 2024 port; keep `compare/` C/C++ reference harnesses strictly out of the published library crate).

## Known Landmines & Non-Obvious Rules

- **Bit-Identical Upstream Parity:** Output and damaged-input refusals must match LLNL `zfp` v1.0.1 bit-for-bit across fixed-rate, fixed-precision, fixed-accuracy, default, and reversible modes across golden corpora (`tests/`) and differential harnesses (`compare/`).
- **Strict `#![forbid(unsafe_code)]` & `#![no_std]`:** Enforced across library, tests, examples, and fuzz targets, and verified on `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`. Deliberate C-matching narrowing casts are explicitly allowed in `Cargo.toml`—never replace codec arithmetic blindly without re-running golden tests.
- **Crate & Feature Discipline:** Keep `[dependencies]` completely empty (`tinyexr_nrp` embeds `zfp_nrp` for `TINYEXR_USE_ZFP`), and never alter negabinary/decorrelating lifting shift arithmetic or bitplane truncation order in `src/codec.rs`.

## On-Demand Context Hub

- **Rules & Skills Catalog:** [`.agents/INDEX.md`](./.agents/INDEX.md) *(skills under `.agents/skills/` are auto-discovered natively; read `INDEX.md` for all installed core, stack, and domain packs)*
- **Project Docs:** [`docs/architecture.md`](./docs/architecture.md) · [`docs/assurance-ledger.md`](./docs/assurance-ledger.md) · [`docs/decisions/`](./docs/decisions/0000-template.md) · [`.github/pull_request_template.md`](./.github/pull_request_template.md)
