tensor4all fork of sarah-ek/gemm, MIT, upstream commit 86102c5

Playground for testing high performance matrix multiplication.

## What this fork changes

These crates are upstream `gemm` at commit `86102c5` (0.19.0) plus the changes
below, republished under `t4a-*` names. If you are deciding whether to depend on
this fork rather than upstream, this section lists every difference in behaviour
and public API as of `t4a-gemm-common` 0.21.0. `git diff 86102c5 HEAD` is the
authority; code not listed here is upstream's. Upstream has no commits after
`86102c5`, so the fork does not lag behind it.

Changes 1, 2, 3 and 5 apply on every target, not only on Apple Silicon:

### 1. A larger `kc` on every target

`kernel_kc` (`gemm-common/src/cache.rs:664-728`, with its `k`-independent part in
`kernel_kc_cap`), which `kernel_params` calls,
chooses how deep each `k` block is. Upstream takes `kc` from an L1 set-conflict formula with a floor of
512. The fork also raises it to `l2_cache_bytes / (sizeof * (8 * mr + nr))`, the
largest depth at which one `A` macropanel (at most `8 * mr` rows) and one `B`
micropanel fit in L2, still capped at `k`. The change is not behind any `cfg`.
It changes the blocking of every kernel on every target — x86 `avx512f`/`fma`,
NEON, scalar and SME, and `t4a-gemm-f16`, which calls the same function
(`gemm-f16/src/gemm.rs:380`) — whenever that bound exceeds upstream's `kc` and
`k` is deeper than upstream's `kc`.

- The same `kc` for every output shape: upstream's `block_params` skips `kernel_params` when
  `m <= 64 && n <= 64` and takes `kc = k.min(512)` there; the fork takes `kernel_kc` in that
  branch too (`gemm-common/src/gemm.rs:294-299`), so `kc` depends on `k`, the kernel and the
  caches, never on `m` or `n`. A window of a product computed on its own then rounds bit for
  bit as the same entries of the whole product, which a caller that splits a product into
  tiles across threads relies on (tensor4all/colmat-next-rs#45;
  `gemm/tests/shape_independent_blocking.rs`). With `k.min(512)` (upstream, and this fork
  before this change), a `40 x 3` slice of a `257 x 3 x 513` product differed from the whole
  product in `f32`, `f64`, `c32` and `c64` on an Apple M1 Pro.
- Why: every extra `k` chunk costs a microkernel call plus a read-modify-write
  pass over the block. On an Apple M5 Max that was about 0.16 us, roughly 20% of
  a `kc = 512` block with the `f64` SME kernel; `n = k = 2048` at 1 thread went
  from 352 to 422 GFLOP/s (commit `5615de0`).
- Not promised: it was measured on that host only. The same commit records
  `f32`/`c32`/`c64` (NEON kernels there) within +-2%; no x86 or non-Apple
  `aarch64` measurement of this change is recorded. Because the `k` sum is
  grouped into different chunks, results can differ from upstream's in rounding.

### 2. A per-thread packing buffer (with `std`)

Upstream allocates the packed-`rhs` / prepacked-`lhs` buffer on every call of
`gemm_basic_generic` that packs. With `std`, the fork moves it out of a thread-local slot
and hands it back on drop, so the next call on the same thread reuses it when it
is large enough (`PACK_BUF` and `PackBuffer`, `gemm-common/src/gemm.rs:59-132`).

- Why: tenferro-rs#2448 and #2472 measured two heap allocations per call for
  small factorization-sized products on `aarch64` (`gemm-f64/tests/alloc_count.rs`).
- The packing request is bounded by the matrix: the column block is clamped to
  `ceil(n / NR) * NR` (`block_params`, `gemm-common/src/gemm.rs:288-328`). Upstream (and this fork before
  `#17`) takes `nc` from the L3-derived blocking, and on a host that reports no L3 (Apple,
  `cache.rs`) the serial path falls back to `128 * NR` columns whatever `n` is, so a
  `60 x 300` product asked for ~4 MB of packed `rhs` where ~0.6 MB is written. The number of
  column blocks, the packing work and the results are unchanged; only the request shrinks.
- Bounded retention (#30): each thread retains up to the largest buffer it has needed up to a
  per-thread ceiling (`max(L3, L2, 32 MiB)`), replacing the retained buffer only when a larger
  request within the ceiling arrives. Buffers above L2 and within the ceiling are reused across
  calls (covering e.g. `2048 x 2048` `f64` / `c64` products, ~8–17 MB); requests above the
  ceiling are freed on drop and never evict a smaller retained buffer. A nested call on the same
  thread (a rayon worker that takes another product while it waits) allocates its own. Without
  `std` nothing changes. Each thread that has run a product keeps at most one pack buffer alive
  afterwards (bounded by the ceiling), in addition to the `L2_SLAB` upstream already keeps per
  thread.

### 3. `did_pack_lhs` sized by `ceil(min(m, mc) / MR)`, inline up to 64

Upstream allocates `mc / MR` flags per call, and again per worker thread. The
fork allocates `ceil(min(m, mc) / MR)` and stores up to 64 inline
(`DidPackLhs`, `gemm-common/src/gemm.rs:135-175`, used at `:800` and `:968`). No
arithmetic, packing decision or loop bound changes (commits `cb2d33c`, `71c9848`).

- Why: a small `k` makes the cache-derived `mc` large (5461 zeroed flags per
  `48 x 48` `f64` call on an 8 MiB L2), while sizing by `m` alone made the
  per-row-chunk `fill` quadratic for tall products (+18% at `1000000 x 32 x 32`).
- With changes 2 and 3, a warm call allocates nothing for the shapes
  `gemm-f64/tests/alloc_count.rs` checks: `f64`, `m`, `n`, `k` up to 96, with
  `Parallelism::None` and `Rayon(1)`. That is a test of those shapes, not a
  guarantee for every call.

### 4. Apple Silicon SME kernels (only on Apple `aarch64` with `apple-sme`)

Hand-written SME microkernels for `f64`, `f32`, `c32` and `c64`, behind a
measured size gate: a threshold table per element type on the shape `(m, n, k)`
(`gemm-common/src/sme_thresholds.rs`, applied by `__inject_sme_gate!` in
`gemm-common/src/gemm.rs`), so a large call takes SME and a small one takes the
NEON (`f32`/`f64`) or `neonfcma` (`c32`/`c64`) kernel.

They are compiled only under

    all(target_vendor = "apple", target_arch = "aarch64", feature = "apple-sme")

and the `apple-sme` feature is a no-op elsewhere: on any other target, or with
`--no-default-features`, no `_t4a_gemm_*_sme_ukr` symbol is built. At run time
the probe (`HasAppleSme`, `gemm-common/src/cache.rs`) also requires `FEAT_SME`,
`FEAT_SME_F64F64` (`f64`/`c64`) or `FEAT_SME_F32F32` (`f32`/`c32`),
`svl == 64` and macOS 26 or newer; otherwise the kernels below are used.

SME is an Armv9 feature, not an Apple one, but this implementation is
Apple-only on purpose: Linux SME and any non-Apple implementation have not been
validated, and saving and restoring `ZA` and the streaming-mode state across a
context switch, which the `k` loop depends on, is the OS's job and has only been
measured on Apple (macOS 26, M5 Max).

- Not promised: commit `5615de0` records a known gap on this path, about 20%
  slower at `n = 512..1024`, 6 threads, `k = 512`.

### 5. A caller-owned stack: `gemm_scratch` and `gemm_with_stack`

`gemm::gemm_with_stack` is `gemm` with one more argument, a `dyn_stack::MemStack`.
With `Parallelism::None` it takes the packed rhs, the prepacked lhs and the packed lhs
block from that stack, and touches neither `PACK_BUF` nor `L2_SLAB`, so a call allocates
nothing, a thread's first call and products larger than L2 included.
`gemm::gemm_scratch::<T>(m, n, k, parallelism)` gives the stack it needs (#21).

- The bound depends on `T`, `m`, `n`, `k` and the host's cache sizes, not on the strides. It
  assumes the rhs is packed and the lhs both prepacked and packed, takes both orientations
  (`gemm` transposes when `dst` is closer to row-major), and takes the largest bound of the
  kernels compiled for the target, the SME and NEON blockings included. So it is loose: a
  call uses one of the lhs buffers at most.
- The two entries share one code path (`gemm_basic_generic_with_stack`, with `None` for
  `gemm`), so `gemm_with_stack` gives bit-for-bit `gemm`'s result: the kernel, the blocking
  and the packing are the same, only where the packed operands live differs.
- A stack too short for the buffers a call takes panics in `MemStack::make_aligned_uninit`,
  before `dst` is written. `gemm_with_stack` does not check the stack against `gemm_scratch`
  up front: that is a second blocking computation on every call, which made an `f64`
  `8 x 8 x 8` call about 1.5 times as long. A call that takes no buffer (an empty product,
  `k == 0`, a matrix-vector product, some small products) does not look at the stack.
- `gemm` re-exports `dyn_stack` (`gemm::dyn_stack`), the version of `MemStack` and
  `StackReq` the two functions use.
- `gemm::gemm_scratch_bound::<T>(m, n, k, parallelism)` is an upper bound on `gemm_scratch`
  that is monotone in `m`, `n` and `k` and symmetric in `m` and `n`, computed in O(1) without
  the blocking. `gemm_scratch` itself is not monotone (the blocking changes branch above
  `64 x 64`, `mc` falls as `kc` rises, and `kernel_kc` cuts `k` into equal chunks: on an Apple
  M1 Pro, `f64` `1 x 64 x 8193` asks for 8.5 MB and `1 x 65 x 8193` for 4.7 MB), so a caller
  that sizes one stack for many products from the largest of them takes the bound. Each buffer
  is taken at `min(k, kernel_kc_cap)` times the rounded-up `m` or `n`, and capped by the
  largest value the blocking can choose for it, so the bound has a maximum, its value at
  `usize::MAX` in every dimension. Tests: `gemm/tests/scratch_bound.rs`.
- `Parallelism::Rayon`: `gemm_with_stack` is `gemm`, with the thread-local buffers of every
  worker, and `gemm_scratch` and `gemm_scratch_bound` are empty. `f16` is not supported (its kernels allocate their own
  buffers), and both functions panic for it.
- Why: colmat-next-rs's matrix product promises "allocates nothing beyond the stack you pass,
  from the first call" (tensor4all/colmat-next-rs#23), and runs its own threads with one
  `Parallelism::None` call per participant.
- Tests: `gemm/tests/with_stack.rs`. A first call on a fresh thread allocates nothing, for the
  four types, on shapes on both sides of the L2 size, of the SME gate and of the small-product
  blocking; and random shapes and layouts give bit-for-bit `gemm`'s result on a stack of
  exactly `gemm_scratch`. The process-wide one-time set-up (cache sizes, kernel selection, the
  SME probe) is done before the counted call, and every counted call is followed, in the same
  counted region, by one known allocation that must be counted. A stack of 0 or 16 bytes
  panics, and `dst` is compared bit for bit with its value before the call.

### 6. Public API differences

- Crate names are `t4a-gemm`, `t4a-gemm-common`, `t4a-gemm-f16`, `-f32`,
  `-f64`, `-c32` and `-c64`, at 0.21.x; the library names are upstream's
  (`gemm`, `gemm_common`, `gemm_f64`, ...), so with
  `gemm = { package = "t4a-gemm", ... }` the `use` paths do not change.
- `apple-sme` is a default feature of `t4a-gemm`, `-f32`, `-f64`, `-c32` and
  `-c64` (not `-f16`), and it enables `std`.
- `gemm_common::gemm_def!` and `gemm_common::gemm_cplx_def!` (both
  `#[macro_export]`) take two more arguments, the SME probe and the threshold
  table, so code that invokes them directly does not compile unchanged.
- New public items: `gemm_common::sme_thresholds` (every target) and
  `gemm_common::cache::HasAppleSme` (Apple `aarch64` with `apple-sme` only).
- `gemm_c32::microkernel` and `gemm_c64::microkernel` are `pub`; upstream keeps
  them private (`f32`/`f64` were already `pub`).
- `gemm::gemm_scratch`, `gemm::gemm_scratch_bound`, `gemm::gemm_with_stack` and
  `gemm::dyn_stack` (change 5); in `gemm-common`, `gemm::gemm_basic_generic_with_stack`,
  `gemm::gemm_scratch_generic`, `gemm::gemm_scratch_bound_generic`, `cache::kernel_kc_cap`
  and the re-export of `dyn_stack`; in each `gemm_def!`/`gemm_cplx_def!` module,
  `get_gemm_with_stack_fn`, `gemm_scratch` and `gemm_scratch_bound` next to `get_gemm_fn`,
  whose type is unchanged.
- `gemm::MixedRealGemmToF64`, `gemm::gemm_mixed`, `gemm::gemm_mixed_scratch` and
  `gemm::gemm_mixed_with_stack` (change 7).
- `gemm::MixedComplexGemmToC64`, `gemm::gemm_mixed_c64`, `gemm::gemm_mixed_c64_scratch`
  and `gemm::gemm_mixed_c64_with_stack` support `c64 x f64 -> c64` with real scales.
- `gemm::Fork`, `gemm::DomainSlot`, `gemm::TeamScratch`, `gemm::gemm_team`,
  `gemm::gemm_team_scratch` and `gemm::gemm_team_scratch_bound` (change 8). `gemm_common`
  re-exports the types `DomainSlot`, `Fork` and `TeamScratch`; the generic helper is
  `gemm_common::gemm::gemm_team_scratch_bound_generic`. Each `gemm_def!` / `gemm_cplx_def!`
  module generates `get_gemm_team_fn`, `gemm_team_scratch` and `gemm_team_scratch_bound`.

The benchmark harness (`gemm/benches/bench.rs`) is unchanged from upstream.

### 7. Mixed real input with f64 destination and arithmetic

`gemm_mixed` supports exactly `f32 x f32 -> f64` and `f32 x f64 -> f64`, with the sealed
`MixedRealGemmToF64` marker rejecting every other pair at compile time. Its scalar convention is the
same as `gemm`: `dst := alpha * dst + beta * lhs * rhs`, with `alpha` and `beta` in `f64`; old output
is not read when `read_dst` is false. Zero-depth calls apply only the old-output rule.

Each `f32` source value is converted exactly once per packed-panel instance. Products and partial
sums use `f64`, including across depth blocks; an `f32` product followed by widening is not the
operation. Depth blocking can change the summation order, so results are **not** block-size
independent and bitwise equality across execution routes or thread counts is not promised. Correctness
checks use an independent naive or extended-precision reference with a stated tolerance.

Mixed calls deliberately bypass homogeneous GEMV, horizontal and other early routes and reuse the
existing `f64` microkernels. The internal dynamic dispatcher rejects an unsupported pair before any
destination access; the public sealed API rejects one at compile time. No whole-matrix conversion
copy or per-pair microkernel is added, and no performance claim is made.

`gemm_mixed_scratch` and `gemm_mixed_with_stack` provide the corresponding caller-owned `f64`
packing storage contract. With `Parallelism::None`, a short stack panics before destination mutation;
with Rayon, the supplied stack is ignored. After process-wide kernel/cache initialization, a
caller-stack call allocates no per-call working memory; the first mixed call may perform that
initialization. The destination and inputs may have row-major, column-major, padded or reversed
strides; mixed dispatch does not swap `f32 x f64` into an unsupported `f64 x f32` transpose.

### 8. Team-driven parallel entry (`gemm_team`, `gemm_team_scratch`) and vectorised LHS pack

- **Vectorised LHS pack (#28):** when `lhs` has unit column stride and non-unit row stride
  (`src_cs == 1 && src_rs != 1`), `pack_lhs` uses a register transpose under `std` instead of
  scalar gather: NEON 4x4 `u32` on `aarch64` (`f32`, `MR % 4 == 0`), AVX2 8x8 `u32` / SSE2 4x4
  `u32` (`f32`) and AVX2 4x4 `u64` (`f64`, `c32`, `MR % 4 == 0`) on `x86` / `x86_64`. Every
  defined element in the packed buffer is byte-identical to `pack_generic`.
- **Team-driven parallel GEMM (#31, #46, NUMA workspace v1 spec §5):** `gemm::gemm_team`
  executes on caller-supplied participants via [`Fork`] and a per-participant domain map
  `&[DomainSlot]` (D6), using caller-supplied uninitialised `per_domain` and `member_storage(p)`
  buffers sized by `gemm::gemm_team_scratch::<T>(m, n, k, max_domain_width)` (or the O(1)
  monotone, symmetric upper bound `gemm::gemm_team_scratch_bound::<T>(m, n, k, max_domain_width)`
  when one workspace is sized once for many products up to `(m, n, k)`). Columns are split
  across L3 domains in proportion to domain width; members within a domain pack its RHS panel
  cooperatively, synchronise via flags inside `per_domain[d]` (D7), and pack their own LHS
  blocks into `member_storage(p)`. The entry never spawns threads, allocates, zero-fills caller
  storage, or touches `L2_SLAB` / `PACK_BUF`. Tests: `gemm/tests/team_gemm.rs`,
  `gemm/tests/team_scratch_bound.rs`.

### Which kernel a call takes

The order of the checks in `__select_gemm_fn!` (`gemm-common/src/gemm.rs:1559`,
`f32`/`f64`) and `__select_gemm_cplx_fn!` (`:1623`, `c32`/`c64`), which pick the kernel
for both `get_gemm_fn` and `get_gemm_with_stack_fn`. Only the two
Apple SME rows are the fork's; the rest is upstream's dispatch.

| Target | `f32`, `f64` | `c32`, `c64` |
|---|---|---|
| `x86`, `x86_64` | `avx512f` (only with the `x86-v4` feature), else `fma`, else `scalar` | `avx512f` (only with `x86-v4`), else `fma`, else `scalar_cplx` |
| `aarch64`, Apple, `apple-sme`, probe passes | size gate: SME or NEON | size gate: SME or `neonfcma`, with no separate FCMA check |
| `aarch64`, otherwise | AMX if `experimental-apple-amx` is on and the probe finds an M1/M2/M3 (then at every size), else NEON; `scalar` if NEON is not detected | `neonfcma` if NEON **and** FCMA are detected, else `scalar_cplx` |
| `wasm32` | `simd128` if detected, else `scalar` | `scalar_cplx` (there is no `wasm32` branch) |
| any other | `scalar` | `scalar_cplx` |

So a generic `aarch64` CPU without FCMA runs complex products on the scalar
kernel, and on an SME host a call below the gate stays on NEON even with AMX
compiled in. `t4a-gemm-f16` keeps upstream's dispatch; only `kc` (change 1)
differs there.

### What this fork does not promise

- Results bitwise identical to upstream's (change 1 regroups the `k` sum).
- The measured speed-ups anywhere but the Apple M5 Max they were measured on.
- SME on any target other than Apple `aarch64` with macOS 26 or newer.
- Zero allocation from `gemm` beyond the shapes `alloc_count.rs` checks; `gemm_with_stack`
  with `Parallelism::None` is the entry that allocates nothing (change 5).

### Verified hosts

- `aarch64-apple-darwin`, macOS 26.7, Apple M5 Max, rustc 1.96.0: build and the
  full test suite pass with default features (SME kernels executed) and with
  `--no-default-features --features std,rayon` (SME path compiled out).
- `x86_64` Linux and Windows: CI (`.github/workflows/run-tests.yml`, nightly on
  `ubuntu-latest` and `windows-latest`) runs the `t4a-gemm` package's tests
  only, not the per-type crates' (`alloc_count.rs`, `sme.rs`, `za_context.rs`).
- `x86_64-unknown-linux-gnu`, AMD Ryzen AI MAX+ 395, rustc 1.99.1, 2026-11-11:
  the tests of `t4a-gemm-common`, `-f16`, `-f32`, `-f64`, `-c32` and `-c64` pass
  (the SME microkernel tests are compiled out there; their reference comparisons
  run through the x86 kernels). The `t4a-gemm` package's own tests were not run
  on that host: its `diol` dev-dependency needs the fontconfig headers.
- `aarch64-unknown-linux-gnu`: `cargo check` only, never run.
