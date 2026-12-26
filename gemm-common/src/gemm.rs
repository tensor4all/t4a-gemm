use crate::{
    cache::{kernel_kc, kernel_params, DivCeil, KernelParams, CACHE_INFO},
    gemv, gevv,
    microkernel::{HMicroKernelFn, MicroKernelFn},
    pack_operands::PackOperand,
    simd::MixedSimd,
    Parallelism, Ptr,
};
use core::sync::atomic::{AtomicUsize, Ordering};
use dyn_stack::{DynStack, StackReq};
#[cfg(feature = "f16")]
use half::f16;
use num_traits::{One, Zero};

#[allow(non_camel_case_types)]
pub type c32 = num_complex::Complex32;
#[allow(non_camel_case_types)]
pub type c64 = num_complex::Complex64;

// https://rust-lang.github.io/hashbrown/src/crossbeam_utils/cache_padded.rs.html#128-130
pub const CACHELINE_ALIGN: usize = {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "powerpc64",
    ))]
    {
        128
    }
    #[cfg(any(
        target_arch = "arm",
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "riscv64",
    ))]
    {
        32
    }
    #[cfg(target_arch = "s390x")]
    {
        256
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "powerpc64",
        target_arch = "arm",
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "riscv64",
        target_arch = "s390x",
    )))]
    {
        64
    }
};

#[cfg(feature = "std")]
thread_local! {
    pub static L2_SLAB: core::cell::RefCell<dyn_stack::MemBuffer> = core::cell::RefCell::new(dyn_stack::MemBuffer::new(
        StackReq::new_aligned::<u8>(CACHE_INFO[1].cache_bytes, CACHELINE_ALIGN)
    ));

    /// The packed-rhs / prepacked-lhs buffer of the last `gemm_basic_generic` call on this
    /// thread, kept so that the next call of the same or a smaller size does not allocate.
    static PACK_BUF: core::cell::Cell<Option<dyn_stack::MemBuffer>> =
        const { core::cell::Cell::new(None) };
}

/// Owns the per-call packing buffer. Under `std` it is taken out of [`PACK_BUF`] and handed
/// back on drop.
///
/// The buffer is moved out of the slot rather than borrowed because `gemm_basic_generic` holds
/// it across `par_for_each`, and a rayon worker that blocks there can steal an unrelated job
/// that calls `gemm_basic_generic` again on the same thread. That nested call finds the slot
/// holding no buffer this call owns (empty, or the one a size miss put back) and takes or
/// allocates its own, so two live calls never share one: there is no `RefCell` to panic on and
/// no aliasing to reason about.
#[cfg(feature = "std")]
#[doc(hidden)]
pub struct PackBuffer(Option<dyn_stack::MemBuffer>);

#[cfg(feature = "std")]
impl PackBuffer {
    pub fn take(req: StackReq) -> Self {
        // `align_bytes() == 0` is dyn-stack's overflow marker; `MemBuffer::new` reports it.
        if req.align_bytes() != 0 {
            if let Ok(Some(mut buf)) = PACK_BUF.try_with(|slot| slot.take()) {
                if DynStack::new(&mut buf).can_hold(req) {
                    return Self(Some(buf));
                }
                // Put it back instead of dropping it: this call's buffer is allocated below, and
                // a size miss must not evict a buffer that a later, smaller call fits in.
                let _ = PACK_BUF.try_with(|slot| slot.set(Some(buf)));
            }
        }
        Self(Some(dyn_stack::MemBuffer::new(req)))
    }
}

#[cfg(feature = "std")]
impl core::ops::Deref for PackBuffer {
    type Target = [core::mem::MaybeUninit<u8>];
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().unwrap()
    }
}

#[cfg(feature = "std")]
impl core::ops::DerefMut for PackBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().unwrap()
    }
}

/// Minimum per-thread retention ceiling for [`PACK_BUF`] (32 MiB): covers large packed-RHS
/// buffers (such as 2048x2048 f64/c64 products) even on targets that report no L3 cache size
/// (Apple Silicon reports `L3 = 0`) or a small default L3.
#[cfg(feature = "std")]
const PACK_BUF_RETENTION_CAP_FLOOR: usize = 32 * 1024 * 1024;

/// Per-thread ceiling for [`PACK_BUF`] retention (t4a-gemm#30): one L3 cache size when larger
/// than the floor, at least L2, and at least [`PACK_BUF_RETENTION_CAP_FLOOR`].
#[cfg(feature = "std")]
#[inline]
pub(crate) fn pack_buf_retention_cap() -> usize {
    CACHE_INFO[2]
        .cache_bytes
        .max(CACHE_INFO[1].cache_bytes)
        .max(PACK_BUF_RETENTION_CAP_FLOOR)
}

#[cfg(feature = "std")]
impl Drop for PackBuffer {
    fn drop(&mut self) {
        let buf = self.0.take();
        // Retain up to the largest pack buffer this thread has needed, capped at
        // `pack_buf_retention_cap()` (t4a-gemm#30). Small buffers (<= L2) and large buffers up to
        // the ceiling are kept and reused across calls, replacing the retained buffer only when a
        // larger request within the ceiling arrives. Requests above the ceiling are freed on drop
        // and never evict a smaller retained buffer (`take` already puts a too-small buffer back).
        let cap = pack_buf_retention_cap();
        let keep = buf.filter(|b| b.len() <= cap);
        let _ = PACK_BUF.try_with(|slot| {
            let other = slot.take();
            slot.set(match (keep, other) {
                (Some(a), Some(b)) => Some(if a.len() >= b.len() { a } else { b }),
                (a, b) => a.or(b),
            });
        });
    }
}

/// Inline capacity of the `did_pack_lhs` flags, in entries (one byte each, one cache line).
///
/// The buffer needs `ceil(min(m, mc) / MR)` entries. On the small-product path of
/// `gemm_basic_generic` (`m <= 64 && n <= 64`) that is at most `m <= 64` whatever `MR` is, and
/// on the `kernel_params` path `mc <= 8 * MR` (`cache.rs`, the `auto_mc` clamp) bounds it by 8.
/// So the heap fallback is not reached by today's blocking parameters; it is there so that a
/// change to them costs an allocation and not a wrong answer.
const DID_PACK_LHS_INLINE: usize = 64;

/// `did_pack_lhs` storage: inline up to [`DID_PACK_LHS_INLINE`] entries, heap above.
struct DidPackLhs {
    inline: [bool; DID_PACK_LHS_INLINE],
    heap: alloc::vec::Vec<bool>,
    len: usize,
}

impl DidPackLhs {
    #[inline]
    fn new(len: usize) -> Self {
        Self {
            inline: [false; DID_PACK_LHS_INLINE],
            heap: if len > DID_PACK_LHS_INLINE {
                alloc::vec![false; len]
            } else {
                alloc::vec::Vec::new()
            },
            len,
        }
    }

    /// Exactly `len` flags, so `fill(false)` per row chunk touches `ceil(min(m, mc) / MR)`
    /// entries and never more.
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [bool] {
        if self.len > DID_PACK_LHS_INLINE {
            &mut self.heap
        } else {
            &mut self.inline[..self.len]
        }
    }
}

pub trait Conj: Copy {
    fn conj(self) -> Self;
}

#[cfg(feature = "f16")]
impl Conj for f16 {
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
}

impl Conj for f32 {
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
}
impl Conj for f64 {
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
}

impl Conj for c32 {
    #[inline(always)]
    fn conj(self) -> Self {
        c32 {
            re: self.re,
            im: -self.im,
        }
    }
}
impl Conj for c64 {
    #[inline(always)]
    fn conj(self) -> Self {
        c64 {
            re: self.re,
            im: -self.im,
        }
    }
}

pub const DEFAULT_THREADING_THRESHOLD: usize = 48 * 48 * 256;

// we REALLY want to pack the rhs on aarch64 since we can use mul_add_lane
#[cfg(target_arch = "aarch64")]
pub const DEFAULT_RHS_PACKING_THRESHOLD: usize = 2;
#[cfg(not(target_arch = "aarch64"))]
pub const DEFAULT_RHS_PACKING_THRESHOLD: usize = 128;

pub const DEFAULT_LHS_PACKING_THRESHOLD_SINGLE_THREAD: usize = 8;
pub const DEFAULT_LHS_PACKING_THRESHOLD_MULTI_THREAD: usize = 16;

static THREADING_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_THREADING_THRESHOLD);
static RHS_PACKING_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_RHS_PACKING_THRESHOLD);
static LHS_PACKING_THRESHOLD_SINGLE_THREAD: AtomicUsize =
    AtomicUsize::new(DEFAULT_LHS_PACKING_THRESHOLD_SINGLE_THREAD);
static LHS_PACKING_THRESHOLD_MULTI_THREAD: AtomicUsize =
    AtomicUsize::new(DEFAULT_LHS_PACKING_THRESHOLD_MULTI_THREAD);

#[inline]
pub fn get_threading_threshold() -> usize {
    THREADING_THRESHOLD.load(Ordering::Relaxed)
}
#[inline]
pub fn set_threading_threshold(value: usize) {
    THREADING_THRESHOLD.store(value, Ordering::Relaxed);
}

#[inline]
pub fn get_rhs_packing_threshold() -> usize {
    RHS_PACKING_THRESHOLD.load(Ordering::Relaxed)
}
#[inline]
pub fn set_rhs_packing_threshold(value: usize) {
    RHS_PACKING_THRESHOLD.store(value.min(256), Ordering::Relaxed);
}

#[inline]
pub fn get_lhs_packing_threshold_single_thread() -> usize {
    LHS_PACKING_THRESHOLD_SINGLE_THREAD.load(Ordering::Relaxed)
}
#[inline]
pub fn set_lhs_packing_threshold_single_thread(value: usize) {
    LHS_PACKING_THRESHOLD_SINGLE_THREAD.store(value.min(256), Ordering::Relaxed);
}

#[inline]
pub fn get_lhs_packing_threshold_multi_thread() -> usize {
    LHS_PACKING_THRESHOLD_MULTI_THREAD.load(Ordering::Relaxed)
}
#[inline]
pub fn set_lhs_packing_threshold_multi_thread(value: usize) {
    LHS_PACKING_THRESHOLD_MULTI_THREAD.store(value.min(256), Ordering::Relaxed);
}

#[cfg(feature = "rayon")]
pub fn par_for_each(n_threads: usize, func: impl Fn(usize) + Send + Sync) {
    fn inner(n_threads: usize, func: &(dyn Fn(usize) + Send + Sync)) {
        use rayon::prelude::*;
        (0..n_threads).into_par_iter().for_each(func);
    }

    inner(n_threads, &func)
}

/// The blocking of `gemm_basic_generic` for an `m x n x k` product with register blocks of
/// `MR x NR`: one function, so that the call and [`gemm_scratch_generic`] cannot disagree.
#[inline(always)]
fn block_params<T, const MR: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
    parallelism: Parallelism,
) -> KernelParams {
    let KernelParams { kc, mc, nc } = if m <= 64 && n <= 64 {
        // Skip the rest of `kernel_params` for small sizes, but never its `kc`. `kc` decides how
        // the `k` sum of every element is grouped, so it must be the same whatever `m` and `n`
        // are: a window of a product computed on its own must round as the same entries of the
        // whole product (tensor4all/colmat-next-rs#45; `gemm/tests/shape_independent_blocking.rs`).
        // `kernel_kc` already fits `kc` to the kernel and the caches, so this branch has nothing
        // left to decide about the depth. Do not cap it here (it was `k.min(512)`, which made a
        // <= 64 x 64 window of a product with `k > 512` round differently). Only `mc` and `nc`,
        // which do not change the grouping, are chosen here.
        let kc = kernel_kc(k, MR, NR, core::mem::size_of::<T>());
        let alloc = CACHE_INFO[1].cache_bytes / core::mem::size_of::<T>();
        let mc = (alloc / kc) / MR * MR;

        KernelParams {
            kc,
            mc,
            nc: n.msrv_next_multiple_of(NR),
        }
    } else {
        kernel_params(m, n, k, MR, NR, core::mem::size_of::<T>())
    };
    let nc = if nc > 0 {
        nc
    } else {
        match parallelism {
            Parallelism::None => 128 * NR,
            #[cfg(feature = "rayon")]
            Parallelism::Rayon(_) => n.msrv_next_multiple_of(NR),
        }
    };
    // A column block wider than the matrix only costs buffer: packing writes at most `n` columns
    // (`n_chunk = nc.min(n - col_outer)`) and the serial fallback above is `128 * NR` wide
    // whatever `n` is. Apple reports no L3, so every SME call took that fallback and asked for
    // `kc * 128 * NR` elements (3.99 MB for `60 x 300` f64) where `kc * ceil(n / NR) * NR` is
    // all that gets written. With `kernel_params` returning an `nc` that is already at most
    // `ceil(n / NR) * NR`, this is a no-op; a `Rayon` fallback is the same value too.
    let nc = nc.min(n.msrv_next_multiple_of(NR));
    KernelParams { kc, mc, nc }
}

/// The three buffers `gemm_basic_generic` takes from a caller's stack, in elements: the packed
/// rhs, the prepacked lhs and the packed lhs block (`L2_SLAB` on the thread-local path).
#[inline(always)]
fn stack_lens<const MR: usize, const NR: usize>(
    m: usize,
    KernelParams { kc, mc, nc }: KernelParams,
    do_pack_rhs: bool,
    do_prepack_lhs: bool,
) -> (usize, usize, usize) {
    let rhs = if do_pack_rhs { kc * NR * (nc / NR) } else { 0 };
    // `do_prepack_lhs` implies `m <= 2 * mc`
    let prepacked_lhs = if do_prepack_lhs {
        kc * MR * (m.min(2 * mc).msrv_next_multiple_of(MR) / MR)
    } else {
        0
    };
    // every row chunk is at most `min(m, mc)` rows: `ceil(min(m, mc) / MR)` panels
    let packed_lhs = if do_prepack_lhs {
        0
    } else {
        kc * MR * m.min(mc).msrv_div_ceil(MR)
    };
    (rhs, prepacked_lhs, packed_lhs)
}

/// An upper bound on the stack `gemm_basic_generic::<_, T, _, MR, NR, ..>` takes from its
/// caller for an `m x n x k` product with `Parallelism::None`, whatever the strides: it assumes
/// that the rhs is packed and that the lhs is both prepacked and packed, which no call does at
/// once. The early paths (`k == 0`, the horizontal kernel, `gevv`, `gemv`) take nothing.
pub fn gemm_scratch_generic<T, const MR: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
) -> StackReq {
    if m == 0 || n == 0 || k == 0 {
        return StackReq::EMPTY;
    }
    let params = block_params::<T, MR, NR>(m, n, k, Parallelism::None);
    let (rhs, _, _) = stack_lens::<MR, NR>(m, params, true, false);
    let (_, prepacked_lhs, _) = stack_lens::<MR, NR>(m, params, false, true);
    let (_, _, packed_lhs) = stack_lens::<MR, NR>(m, params, false, false);
    StackReq::new_aligned::<T>(rhs, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(prepacked_lhs, CACHELINE_ALIGN))
        .and(StackReq::new_aligned::<T>(packed_lhs, CACHELINE_ALIGN))
}

/// `x` rounded up to a multiple of `r`, saturating instead of overflowing; monotone in `x`.
#[inline(always)]
fn round_up_sat(x: usize, r: usize) -> usize {
    x.saturating_add(r - 1) / r * r
}

/// An upper bound on [`gemm_scratch_generic::<T, MR, NR>(m, n, k)`](gemm_scratch_generic) that
/// is monotone in `m`, `n` and `k` and is computed without the blocking (O(1), no
/// `kernel_params`).
///
/// [`gemm_scratch_generic`] is not monotone: `block_params` takes another branch above
/// `m, n <= 64`, `mc` falls as `kc` rises, and `kernel_kc` cuts `k` into chunks of equal size.
/// A caller that sizes one stack for several products, or a whole factorization, from its
/// largest product needs a bound that grows with the shape. This one takes each of the three
/// buffers at its largest:
///
/// - `kc <= min(k, KC)`, with `KC` = [`kernel_kc_cap`](crate::cache::kernel_kc_cap);
/// - the packed rhs, `kc * nc` elements with `nc <= ceil(n / NR) * NR`, is at most
///   `min(k, KC) * ceil(n / NR) * NR`, and never more than the largest `kc * nc` the blocking
///   chooses (`KC * max(ceil(64 / NR) * NR, 128 * NR)`, or the L3 size when it is larger);
/// - each lhs buffer is at most `min(k, KC) * ceil(m / MR) * MR`, and never more than
///   `KC * max(ceil(64 / MR) * MR, 16 * MR)` (`m <= 64` on the small-size branch, and
///   `mc <= 8 * MR` on the other).
///
/// Each part is monotone, so the sum is; the caps make its value at `usize::MAX` in every
/// dimension the largest value it takes, a constant of `T`, the kernel and the host's caches.
///
/// `kc_cap` is [`kernel_kc_cap(MR, NR, size_of::<T>())`](crate::cache::kernel_kc_cap), passed in so that a
/// caller can compute it once (the modules of `gemm_def!` and `gemm_cplx_def!` keep it in a
/// static); with it the bound is a few multiplications.
pub fn gemm_scratch_bound_generic<T, const MR: usize, const NR: usize>(
    kc_cap: usize,
    m: usize,
    n: usize,
    k: usize,
) -> StackReq {
    if m == 0 || n == 0 || k == 0 {
        return StackReq::EMPTY;
    }
    let sizeof = core::mem::size_of::<T>();
    let kc = kc_cap.min(k);
    let l3 = CACHE_INFO[2].cache_bytes / sizeof;
    let rhs_cap = kc_cap
        .saturating_mul(round_up_sat(64, NR).max(128 * NR))
        .max(l3);
    let lhs_cap = kc_cap.saturating_mul(round_up_sat(64, MR).max(16 * MR));
    let rhs = kc.saturating_mul(round_up_sat(n, NR)).min(rhs_cap);
    let lhs = kc.saturating_mul(round_up_sat(m, MR)).min(lhs_cap);
    StackReq::new_aligned::<T>(rhs, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(lhs, CACHELINE_ALIGN))
        .and(StackReq::new_aligned::<T>(lhs, CACHELINE_ALIGN))
}

/// Parallel execution driver supplied by the caller (e.g. a `threadteam` region) for the
/// team-driven GEMM entry (t4a-gemm#31, NUMA workspace v1 spec §5).
///
/// The kernel never spawns threads; it calls [`Fork::run`] and distributes work over
/// participants `0..self.width()`. Participants belonging to the same L3 domain must make
/// forward progress concurrently because cooperative RHS packing synchronises within each domain.
pub trait Fork {
    /// Number of participants (`>= 1`).
    fn width(&self) -> usize;

    /// Executes `f(p)` for each participant `p` in `0..self.width()`, returning once all
    /// participants have completed.
    fn run(&self, f: &(dyn Fn(usize) + Sync));
}

/// Per-participant L3-domain placement descriptor (NUMA workspace v1 spec D6).
///
/// Passed to team-driven GEMM entries as `&[DomainSlot]` of length `fork.width()`, indexed by
/// participant `p`. Participants of the same domain need not occupy contiguous indices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DomainSlot {
    /// Index into the caller's `per_domain` slice (`0..per_domain.len()`).
    pub domain: usize,
    /// This participant's rank within its domain (`0..width`).
    pub rank: usize,
    /// Number of participants sharing this domain (`>= 1`).
    pub width: usize,
}

/// Caller-supplied packing storage requirements for the team-driven GEMM entry:
/// - `per_domain`: one uninitialised buffer per L3 domain, holding its shared packed-RHS panel
///   and in-domain synchronisation flags (NUMA workspace v1 spec D4/D7).
/// - `per_member`: one uninitialised buffer per participant, holding its private packed-LHS block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TeamScratch {
    pub per_domain: StackReq,
    pub per_member: StackReq,
}

impl TeamScratch {
    /// Empty requirement (zero bytes, alignment 1).
    pub const EMPTY: Self = Self {
        per_domain: StackReq::EMPTY,
        per_member: StackReq::EMPTY,
    };

    /// Requirement large enough to satisfy either `self` or `other`.
    #[inline]
    pub fn or(self, other: Self) -> Self {
        Self {
            per_domain: self.per_domain.or(other.per_domain),
            per_member: self.per_member.or(other.per_member),
        }
    }
}

/// Shape-dependent caller storage query for
/// [`gemm_basic_generic_team::<_, T, _, MR, NR, ..>`](gemm_basic_generic_team).
///
/// `per_domain` covers the shared packed-RHS panel, in-domain synchronisation flags (when
/// `max_domain_width > 1`), and cache-line alignment slack. `per_member` covers one participant's
/// packed-LHS block and cache-line alignment slack.
pub fn gemm_team_scratch_generic<T, const MR: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
    max_domain_width: usize,
) -> TeamScratch {
    if m == 0 || n == 0 || k == 0 {
        return TeamScratch::EMPTY;
    }
    let params = block_params::<T, MR, NR>(m, n, k, Parallelism::None);
    let (rhs, _, packed_lhs) = stack_lens::<MR, NR>(m, params, true, false);
    let barrier_bytes = if max_domain_width > 1 {
        CACHELINE_ALIGN
    } else {
        0
    };
    let per_domain = StackReq::new_aligned::<u8>(CACHELINE_ALIGN + barrier_bytes, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(rhs, CACHELINE_ALIGN));
    let per_member = StackReq::new_aligned::<u8>(CACHELINE_ALIGN, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(packed_lhs, CACHELINE_ALIGN));
    TeamScratch {
        per_domain,
        per_member,
    }
}

/// The packed-LHS elements of [`gemm_team_scratch_bound_generic`] for a depth block of at most
/// `kc`, on an L2 cache of `l2_bytes` and `l2_assoc` ways; monotone in `kc` and `m`. The cache is
/// an argument so that the tests can reach geometries the host does not have.
fn team_packed_lhs_bound<const MR: usize, const NR: usize>(
    l2_bytes: usize,
    l2_assoc: usize,
    sizeof: usize,
    kc: usize,
    m: usize,
) -> usize {
    let l2_assoc = l2_assoc.max(2);
    let small = kc
        .saturating_mul(round_up_sat(m.min(64), MR))
        .min(l2_bytes / sizeof);
    let mut large = kc.saturating_mul(round_up_sat(m, MR).min(8 * MR));
    // `kernel_params` computes `(l2_assoc - 1 - rhs_ways).max(1)` LHS ways. Once
    // `rhs_ways >= l2_assoc` the subtraction wraps in release and the L2 limit on `mc` is gone.
    let way_bytes = l2_bytes / l2_assoc;
    let rhs_bytes = NR.saturating_mul(kc).saturating_mul(sizeof);
    if way_bytes != 0 && rhs_bytes.msrv_div_ceil(way_bytes) < l2_assoc {
        let l2_cap = ((l2_assoc - 2).max(1) as u128 * l2_bytes as u128
            / (l2_assoc as u128 * sizeof as u128)) as usize;
        large = large.min(l2_cap);
    }
    small.max(large)
}

/// An upper bound on
/// [`gemm_team_scratch_generic::<T, MR, NR>(m, n, k, max_domain_width)`](gemm_team_scratch_generic)
/// that is monotone in `m`, `n`, `k` and `max_domain_width`, computed in O(1) without the
/// blocking.
///
/// [`gemm_team_scratch_generic`] is not monotone: `block_params` changes branch above
/// `m, n <= 64`, `mc` falls as `kc` rises, and `kernel_kc` cuts `k` into chunks of equal size.
/// A caller that sizes one per-domain and per-member workspace for several products from their
/// largest dimensions uses this instead:
///
/// - `kc <= min(k, kc_cap)`, with `kc_cap` = [`kernel_kc_cap`](crate::cache::kernel_kc_cap);
/// - packed LHS (`per_member`): at most `min(kc * ceil(min(m, 64) / MR) * MR, L2 / sizeof)` on
///   the small-size branch (`m' <= 64 && n' <= 64`), and at most
///   `min(kc * min(ceil(m / MR) * MR, 8 * MR), ((l2_assoc - 2).max(1) * L2) / (l2_assoc * sizeof))`
///   on the `kernel_params` branch (no prepacked LHS in `gemm_team`). The L2 term of the latter is
///   dropped when the RHS micropanel `NR * kc * sizeof` needs `l2_assoc` ways or more:
///   `kernel_params` then underflows its count of LHS ways, and only `mc <= 8 * MR` limits the
///   block;
/// - packed RHS (`per_domain`): when `L3 == 0`, at most `kc * min(ceil(n / NR) * NR, 128 * NR)`;
///   when `L3 > 0`, the larger of `kc * ceil(min(n, 64) / NR) * NR` (small-size branch) and
///   `min(kc * ceil(n / NR) * NR, ((l3_assoc - 1) * L3 / l3_assoc) / sizeof)` (`kernel_params`
///   branch).
///
/// Every term is monotone in `m`, `n` and `k` and capped by a constant of `T`, the kernel and
/// the host's caches, reached at `(usize::MAX, usize::MAX, usize::MAX)`.
pub fn gemm_team_scratch_bound_generic<T, const MR: usize, const NR: usize>(
    kc_cap: usize,
    m: usize,
    n: usize,
    k: usize,
    max_domain_width: usize,
) -> TeamScratch {
    if m == 0 || n == 0 || k == 0 {
        return TeamScratch::EMPTY;
    }
    let sizeof = core::mem::size_of::<T>();
    let info = *CACHE_INFO;
    let kc = kc_cap.min(k);

    let packed_lhs =
        team_packed_lhs_bound::<MR, NR>(info[1].cache_bytes, info[1].associativity, sizeof, kc, m);

    let l3_bytes = info[2].cache_bytes;
    let rhs = if l3_bytes == 0 {
        kc.saturating_mul(round_up_sat(n, NR).min(128 * NR))
    } else {
        let l3_assoc = info[2].associativity.max(2);
        let rhs_l3_cap = ((((l3_assoc - 1) as u128 * l3_bytes as u128) / l3_assoc as u128)
            / sizeof as u128) as usize;
        let rhs_small = kc.saturating_mul(round_up_sat(n.min(64), NR));
        let rhs_large = kc.saturating_mul(round_up_sat(n, NR)).min(rhs_l3_cap);
        rhs_small.max(rhs_large)
    };

    let barrier_bytes = if max_domain_width > 1 {
        CACHELINE_ALIGN
    } else {
        0
    };
    let per_domain = StackReq::new_aligned::<u8>(CACHELINE_ALIGN + barrier_bytes, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(rhs, CACHELINE_ALIGN));
    let per_member = StackReq::new_aligned::<u8>(CACHELINE_ALIGN, CACHELINE_ALIGN)
        .and(StackReq::new_aligned::<T>(packed_lhs, CACHELINE_ALIGN));
    TeamScratch {
        per_domain,
        per_member,
    }
}

/// Aligns `ptr` up to `align` (a power of two) while preserving pointer provenance.
#[inline(always)]
fn align_up_ptr(ptr: *mut u8, align: usize) -> *mut u8 {
    let addr = ptr as usize;
    let aligned = (addr + (align - 1)) & !(align - 1);
    ptr.wrapping_add(aligned - addr)
}

/// Sense-reversing in-domain spin barrier kept inside the caller's `per_domain` storage (D7).
#[repr(C)]
struct DomainBarrier {
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl DomainBarrier {
    #[inline(always)]
    unsafe fn init(ptr: *mut Self) {
        ptr.write(Self {
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        });
    }

    #[inline(always)]
    fn wait(&self, width: usize, gen: &mut usize) {
        if width <= 1 {
            return;
        }
        let next_gen = gen.wrapping_add(1);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == width {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.store(next_gen, Ordering::Release);
        } else {
            while self.generation.load(Ordering::Acquire) != next_gen {
                core::hint::spin_loop();
            }
        }
        *gen = next_gen;
    }
}

/// `Sync` view of `&[*mut u8]` for passing per-domain pointers into `Fork::run`.
#[derive(Copy, Clone)]
struct SyncPtrSlice {
    ptr: *const *mut u8,
    len: usize,
}

unsafe impl Sync for SyncPtrSlice {}

impl SyncPtrSlice {
    #[inline(always)]
    unsafe fn get(self, index: usize) -> *mut u8 {
        debug_assert!(index < self.len);
        *self.ptr.add(index)
    }
}

/// Validates `fork`, `domains`, and `per_domain` without heap allocation.
fn validate_team_args(fork: &dyn Fork, domains: &[DomainSlot], per_domain: &[*mut u8]) {
    let width = fork.width();
    assert!(width > 0, "Fork::width() must be at least 1");
    assert_eq!(
        domains.len(),
        width,
        "domains length ({}) must equal fork.width() ({})",
        domains.len(),
        width
    );
    assert!(!per_domain.is_empty(), "per_domain must be non-empty");
    for (p, slot) in domains.iter().enumerate() {
        assert!(
            slot.domain < per_domain.len(),
            "participant {p} has domain {} >= per_domain.len() ({})",
            slot.domain,
            per_domain.len()
        );
        assert!(
            slot.width > 0 && slot.rank < slot.width,
            "participant {p} has invalid domain rank/width ({}/{})",
            slot.rank,
            slot.width
        );
    }
    #[cfg(debug_assertions)]
    {
        for (p, slot) in domains.iter().enumerate() {
            let mut count = 0usize;
            for (q, other) in domains.iter().enumerate() {
                if other.domain == slot.domain {
                    debug_assert_eq!(
                        other.width, slot.width,
                        "participants {p} and {q} disagree on domain {} width",
                        slot.domain
                    );
                    if q != p {
                        debug_assert_ne!(
                            other.rank, slot.rank,
                            "participants {p} and {q} share rank {} in domain {}",
                            slot.rank, slot.domain
                        );
                    }
                    count += 1;
                }
            }
            debug_assert_eq!(
                count, slot.width,
                "domain {} has {count} participants, expected width {}",
                slot.domain, slot.width
            );
        }
    }
}

/// Computes the column range `[col_start, col_end)` owned by `domain` (proportional to its
/// participant count, aligned to `NR` micro-panels) in `O(domains.len())` time and zero allocation.
#[inline]
fn domain_col_range(
    domain: usize,
    domain_width: usize,
    domains: &[DomainSlot],
    n: usize,
    n_tiles: usize,
    nr: usize,
) -> (usize, usize) {
    let total = domains.len();
    let mut prefix = 0usize;
    for s in domains {
        if s.domain < domain {
            prefix += 1;
        }
    }
    let tile_start = ((n_tiles as u128 * prefix as u128) / total as u128) as usize;
    let tile_end = ((n_tiles as u128 * (prefix + domain_width) as u128) / total as u128) as usize;
    ((tile_start * nr).min(n), (tile_end * nr).min(n))
}

/// # Safety
///
/// The pointers and strides describe valid `m x n`, `m x k` and `k x n` matrices, and `dst` is
/// not aliased by `lhs` or `rhs`.
// Kernel ABI: the pointer/stride arguments mirror the matrix layout; a struct would change the
// call ABI of every kernel entry point.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn gemm_basic_generic<
    S: MixedSimd<T, T, T, T>,
    T: Copy
        + Zero
        + One
        + Conj
        + Send
        + Sync
        + core::fmt::Debug
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + core::cmp::PartialEq
        + 'static
        + PackOperand<T>,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const MR_DIV_N: usize,
    const H_M: usize,
    const H_N: usize,
>(
    simd: S,
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const T,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const T,
    rhs_cs: isize,
    rhs_rs: isize,
    alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    mul_add: impl Copy + Fn(T, T, T) -> T,
    dispatcher: &[[MicroKernelFn<T>; NR]; MR_DIV_N],
    horizontal_dispatcher: &[[HMicroKernelFn<T>; H_N]; H_M],
    _requires_row_major_rhs: bool,
    parallelism: Parallelism,
) {
    gemm_basic_generic_with_stack::<S, T, N, MR, NR, MR_DIV_N, H_M, H_N>(
        simd,
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        read_dst,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        alpha,
        beta,
        conj_dst,
        conj_lhs,
        conj_rhs,
        mul_add,
        dispatcher,
        horizontal_dispatcher,
        _requires_row_major_rhs,
        parallelism,
        None,
    )
}

/// [`gemm_basic_generic`], with the packing buffers taken from `stack` when it is given and
/// `parallelism` is `Parallelism::None`: `stack` must then hold
/// [`gemm_scratch_generic::<T, MR, NR>(m, n, k)`](gemm_scratch_generic), and neither `PACK_BUF`
/// nor `L2_SLAB` is touched. Otherwise the buffers are the thread-locals (with `std`), as in
/// `gemm_basic_generic`.
///
/// # Safety
///
/// The same as `gemm_basic_generic`: the pointers and strides describe valid `m x n`, `m x k`
/// and `k x n` matrices, `dst` is not aliased by `lhs` or `rhs`, and, when `stack` is given
/// with `Parallelism::None`, it holds `gemm_scratch_generic::<T, MR, NR>(m, n, k)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn gemm_basic_generic_with_stack<
    S: MixedSimd<T, T, T, T>,
    T: Copy
        + Zero
        + One
        + Conj
        + Send
        + Sync
        + core::fmt::Debug
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + core::cmp::PartialEq
        + 'static
        + PackOperand<T>,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const MR_DIV_N: usize,
    const H_M: usize,
    const H_N: usize,
>(
    simd: S,
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const T,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const T,
    rhs_cs: isize,
    rhs_rs: isize,
    mut alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    mul_add: impl Copy + Fn(T, T, T) -> T,
    dispatcher: &[[MicroKernelFn<T>; NR]; MR_DIV_N],
    horizontal_dispatcher: &[[HMicroKernelFn<T>; H_N]; H_M],
    _requires_row_major_rhs: bool,
    parallelism: Parallelism,
    stack: Option<&mut dyn_stack::MemStack>,
) {
    if m == 0 || n == 0 {
        return;
    }
    if !read_dst {
        alpha.set_zero();
    }

    if k == 0 {
        // dst = alpha * conj?(dst)

        if alpha.is_zero() {
            for j in 0..n {
                for i in 0..m {
                    *dst.offset(i as isize * dst_rs + j as isize * dst_cs) = T::zero();
                }
            }
            return;
        }

        if alpha.is_one() && !conj_dst {
            return;
        }

        if conj_dst {
            for j in 0..n {
                for i in 0..m {
                    let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                    *dst = alpha * (*dst).conj();
                }
            }
        } else {
            for j in 0..n {
                for i in 0..m {
                    let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                    *dst = alpha * *dst;
                }
            }
        }
        return;
    }

    if (H_M > 0 && H_N > 0) && (!conj_dst && lhs_cs == 1 && rhs_rs == 1 && (m * n) <= 16 * 16) {
        let kc = 1024;
        let mut depth = 0;
        let mut conj_dst = conj_dst;
        while depth < k {
            let kb = Ord::min(kc, k - depth);
            let alpha_status = if alpha.is_zero() {
                0
            } else if alpha.is_one() {
                1
            } else {
                2
            };

            let mut col = 0;
            while col < n {
                let nb = Ord::min(H_N, n - col);

                let mut row = 0;
                while row < m {
                    let mb = Ord::min(H_M, m - row);

                    horizontal_dispatcher[mb - 1][nb - 1](
                        kb,
                        dst.wrapping_offset(dst_rs * row as isize + dst_cs * col as isize),
                        lhs.wrapping_offset(lhs_rs * row as isize + depth as isize),
                        rhs.wrapping_offset(rhs_cs * col as isize + depth as isize),
                        dst_cs,
                        dst_rs,
                        lhs_rs,
                        rhs_cs,
                        alpha,
                        beta,
                        alpha_status,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                    );

                    row += mb;
                }

                col += nb;
            }

            alpha = T::one();
            conj_dst = false;
            depth += kb;
        }

        return;
    }

    if !conj_dst && !conj_lhs && !conj_rhs {
        if k <= 2 {
            gevv::gevv(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta, mul_add,
            );
            return;
        }

        if n <= 1 && lhs_rs == 1 && dst_rs == 1 {
            gemv::mixed_gemv_colmajor(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta,
            );
            return;
        }
        if n <= 1 && lhs_cs == 1 && rhs_rs == 1 {
            gemv::mixed_gemv_rowmajor(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta,
            );
            return;
        }
        if m <= 1 && rhs_cs == 1 && dst_cs == 1 {
            gemv::mixed_gemv_colmajor(
                simd, n, m, k, dst, dst_rs, dst_cs, rhs, rhs_rs, rhs_cs, lhs, lhs_rs, lhs_cs,
                alpha, beta,
            );
            return;
        }
        if m <= 1 && rhs_rs == 1 && lhs_cs == 1 {
            gemv::mixed_gemv_rowmajor(
                simd, n, m, k, dst, dst_rs, dst_cs, rhs, rhs_rs, rhs_cs, lhs, lhs_rs, lhs_cs,
                alpha, beta,
            );
            return;
        }
    }

    gemm_blocked_generic_with_stack::<S, T, T, T, N, MR, NR, MR_DIV_N>(
        simd,
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        alpha,
        beta,
        conj_dst,
        conj_lhs,
        conj_rhs,
        dispatcher,
        _requires_row_major_rhs,
        parallelism,
        stack,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn gemm_blocked_generic_with_stack<
    S: MixedSimd<T, T, T, T>,
    Lhs: PackOperand<T>,
    Rhs: PackOperand<T>,
    T: Copy
        + Zero
        + One
        + Conj
        + Send
        + Sync
        + core::fmt::Debug
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + core::cmp::PartialEq
        + 'static
        + PackOperand<T>,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const MR_DIV_N: usize,
>(
    simd: S,
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    lhs: *const Lhs,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const Rhs,
    rhs_cs: isize,
    rhs_rs: isize,
    alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    dispatcher: &[[MicroKernelFn<T>; NR]; MR_DIV_N],
    _requires_row_major_rhs: bool,
    parallelism: Parallelism,
    stack: Option<&mut dyn_stack::MemStack>,
) {
    let params = block_params::<T, MR, NR>(m, n, k, parallelism);
    let KernelParams { kc, mc, nc } = params;

    let simd_align = CACHELINE_ALIGN;

    let packed_rhs_stride = kc * NR;
    let packed_lhs_stride = kc * MR;

    let dst = Ptr(dst);
    let lhs = Ptr(lhs as *mut Lhs);
    let rhs = Ptr(rhs as *mut Rhs);
    let pack_lhs_required = core::any::TypeId::of::<Lhs>() != core::any::TypeId::of::<T>();
    let pack_rhs_required = core::any::TypeId::of::<Rhs>() != core::any::TypeId::of::<T>();

    #[cfg(feature = "rayon")]
    let max_threads = match parallelism {
        Parallelism::None => 1,
        Parallelism::Rayon(n_threads) => {
            if n_threads == 0 {
                rayon::current_num_threads()
            } else {
                n_threads
            }
        }
    };

    #[cfg(feature = "rayon")]
    let threading_threshold = {
        use core::any::TypeId;
        let is_c32 = TypeId::of::<c32>() == TypeId::of::<T>();
        let is_c64 = TypeId::of::<c64>() == TypeId::of::<T>();
        if is_c32 {
            get_threading_threshold() / 4
        } else if is_c64 {
            get_threading_threshold() / 16
        } else {
            get_threading_threshold()
        }
    };

    #[cfg(target_arch = "aarch64")]
    let do_pack_rhs =
        pack_rhs_required || _requires_row_major_rhs || m > get_rhs_packing_threshold() * MR;

    // no need to pack if the lhs is already contiguous-ish
    #[cfg(not(target_arch = "aarch64"))]
    let do_pack_rhs = pack_rhs_required
        || (rhs_rs.unsigned_abs() != 1 && m > 2 * MR)
        || (rhs_rs.unsigned_abs() == 1 && m > get_rhs_packing_threshold() * MR);
    let do_prepack_lhs = m <= 2 * mc && ((!m.is_multiple_of(N)) || lhs_rs != 1);

    let pack_req = if do_pack_rhs || do_prepack_lhs {
        let rhs_req = StackReq::new_aligned::<T>(
            if do_pack_rhs {
                packed_rhs_stride * (nc / NR)
            } else {
                0
            },
            simd_align,
        );
        let lhs_req = StackReq::new_aligned::<T>(
            if do_prepack_lhs {
                packed_lhs_stride * (m.msrv_next_multiple_of(MR) / MR)
            } else {
                0
            },
            simd_align,
        );
        Some(rhs_req.and(lhs_req))
    } else {
        None
    };
    // With a caller's stack (`Parallelism::None` only), every buffer below comes from it, and
    // neither `PACK_BUF` nor `L2_SLAB` is touched.
    let stack = match parallelism {
        Parallelism::None => stack,
        #[cfg(feature = "rayon")]
        Parallelism::Rayon(_) => None,
    };
    let mut stack_packed_lhs = None;
    let stack_storage = stack.map(|stack| {
        let (rhs_len, prepacked_lhs_len, packed_lhs_len) =
            stack_lens::<MR, NR>(m, params, do_pack_rhs, do_prepack_lhs);
        let (rhs, stack) = stack.make_aligned_uninit::<T>(rhs_len, simd_align);
        let (prepacked_lhs, stack) = stack.make_aligned_uninit::<T>(prepacked_lhs_len, simd_align);
        let (packed_lhs, _) = stack.make_aligned_uninit::<T>(packed_lhs_len, simd_align);
        stack_packed_lhs = Some(Ptr(packed_lhs.as_mut_ptr() as *mut T));
        (
            rhs.as_mut_ptr() as *mut T,
            prepacked_lhs.as_mut_ptr() as *mut T,
        )
    });
    let pack_req = if stack_storage.is_some() {
        None
    } else {
        pack_req
    };

    #[cfg(feature = "std")]
    let mut mem = pack_req.map(PackBuffer::take);
    #[cfg(not(feature = "std"))]
    let mut mem = pack_req.map(dyn_stack::MemBuffer::new);

    #[cfg(not(feature = "std"))]
    let mut l2_slab = dyn_stack::MemBuffer::new(StackReq::new_aligned::<T>(
        if stack_packed_lhs.is_some() {
            0
        } else {
            packed_lhs_stride * (mc / MR)
        },
        simd_align,
    ));

    let mut packed_storage = mem.as_mut().map(|mem| {
        let stack = DynStack::new(mem);
        let (rhs, stack) = stack.make_aligned_uninit::<T>(
            if do_pack_rhs {
                packed_rhs_stride * (nc / NR)
            } else {
                0
            },
            simd_align,
        );

        (
            rhs,
            stack
                .make_aligned_uninit::<T>(
                    if do_prepack_lhs {
                        packed_lhs_stride * (m.msrv_next_multiple_of(MR) / MR)
                    } else {
                        0
                    },
                    simd_align,
                )
                .0,
        )
    });

    let (packed_rhs, prepacked_lhs) = packed_storage
        .as_mut()
        .map(|storage| {
            (
                storage.0.as_mut_ptr() as *mut T,
                storage.1.as_mut_ptr() as *mut T,
            )
        })
        .or(stack_storage)
        .unwrap_or((core::ptr::null_mut(), core::ptr::null_mut()));

    let packed_rhs = Ptr(packed_rhs);
    let prepacked_lhs = Ptr(prepacked_lhs);

    let packed_rhs_rs = if do_pack_rhs { NR as isize } else { rhs_rs };
    let packed_rhs_cs = if do_pack_rhs { 1 } else { rhs_cs };

    // `did_pack_lhs` is indexed by row mini-chunk: `i` runs `0..ceil(m_chunk / MR)` and
    // `m_chunk = mc.min(m - row_outer) <= min(m, mc)`, so `ceil(min(m, mc) / MR)` entries cover
    // every index. Both bounds matter and neither alone is enough: sizing by the cache-derived
    // `mc / MR` only over-allocates when `m < mc` (a small `k` makes `mc = L2 / (sizeof * kc)`
    // huge: 5461 zeroed bytes per 48x48 f64 call on an 8 MiB L2), while sizing by `m / MR` lets a
    // tall product clear a whole-matrix flag buffer on every row chunk, which is quadratic in
    // `m` because the buffer is refilled (`fill(false)`) inside the `row_outer` loop.
    let m_rows = m.min(mc);
    let mut did_pack_lhs = DidPackLhs::new(m_rows.msrv_div_ceil(MR));
    let did_pack_lhs = Ptr(did_pack_lhs.as_mut_slice() as *mut [bool]);

    let mut col_outer = 0;
    while col_outer != n {
        let n_chunk = nc.min(n - col_outer);

        let mut alpha = alpha;
        let mut conj_dst = conj_dst;

        let mut depth_outer = 0;
        while depth_outer != k {
            let k_chunk = kc.min(k - depth_outer);
            let alpha_status = if alpha.is_zero() {
                0
            } else if alpha.is_one() {
                1
            } else {
                2
            };

            let n_threads = match parallelism {
                Parallelism::None => 1,
                #[cfg(feature = "rayon")]
                Parallelism::Rayon(_) => {
                    let total_work = (m * n_chunk).saturating_mul(k_chunk);
                    if total_work < threading_threshold {
                        1
                    } else {
                        max_threads
                    }
                }
            };

            let packing_threshold = if n_threads == 1 {
                get_lhs_packing_threshold_single_thread()
            } else {
                get_lhs_packing_threshold_multi_thread()
            };

            if do_pack_rhs {
                if n_threads <= 1 {
                    // on aarch64 we want the registers to be fully initialized
                    // for use with neon/amx
                    #[cfg(target_arch = "aarch64")]
                    Rhs::pack_rhs::<S, N, NR>(
                        simd,
                        n_chunk,
                        k_chunk,
                        packed_rhs,
                        rhs.wrapping_offset(
                            depth_outer as isize * rhs_rs + col_outer as isize * rhs_cs,
                        ),
                        rhs_cs,
                        rhs_rs,
                        packed_rhs_stride,
                    );
                    #[cfg(not(target_arch = "aarch64"))]
                    Rhs::pack_rhs::<S, 1, NR>(
                        simd,
                        n_chunk,
                        k_chunk,
                        packed_rhs,
                        rhs.wrapping_offset(
                            depth_outer as isize * rhs_rs + col_outer as isize * rhs_cs,
                        ),
                        rhs_cs,
                        rhs_rs,
                        packed_rhs_stride,
                    );
                } else {
                    #[cfg(feature = "rayon")]
                    {
                        let n_tasks = n_chunk.msrv_div_ceil(NR);
                        let base = n_tasks / n_threads;
                        let rem = n_tasks % n_threads;

                        let tid_to_col_inner = |tid: usize| {
                            if tid == n_threads {
                                return n_chunk;
                            }

                            let col = if tid < rem {
                                NR * tid * (base + 1)
                            } else {
                                NR * (rem + tid * base)
                            };
                            col.min(n_chunk)
                        };

                        let func = |tid: usize| {
                            let col_inner = tid_to_col_inner(tid);
                            let ncols = tid_to_col_inner(tid + 1) - col_inner;
                            let j = col_inner / NR;

                            if ncols > 0 {
                                #[cfg(target_arch = "aarch64")]
                                Rhs::pack_rhs::<S, N, NR>(
                                    simd,
                                    ncols,
                                    k_chunk,
                                    packed_rhs.wrapping_add(j * packed_rhs_stride),
                                    rhs.wrapping_offset(
                                        depth_outer as isize * rhs_rs
                                            + (col_outer + col_inner) as isize * rhs_cs,
                                    ),
                                    rhs_cs,
                                    rhs_rs,
                                    packed_rhs_stride,
                                );
                                #[cfg(not(target_arch = "aarch64"))]
                                Rhs::pack_rhs::<S, 1, NR>(
                                    simd,
                                    ncols,
                                    k_chunk,
                                    packed_rhs.wrapping_add(j * packed_rhs_stride),
                                    rhs.wrapping_offset(
                                        depth_outer as isize * rhs_rs
                                            + (col_outer + col_inner) as isize * rhs_cs,
                                    ),
                                    rhs_cs,
                                    rhs_rs,
                                    packed_rhs_stride,
                                );
                            }
                        };
                        par_for_each(n_threads, func);
                    }

                    #[cfg(not(feature = "rayon"))]
                    {
                        unreachable!();
                    }
                }
            }
            if do_prepack_lhs {
                Lhs::pack_lhs::<S, N, MR>(
                    simd,
                    m,
                    k_chunk,
                    prepacked_lhs,
                    lhs.wrapping_offset(depth_outer as isize * lhs_cs),
                    lhs_cs,
                    lhs_rs,
                    packed_lhs_stride,
                );
            }

            let n_col_mini_chunks = n_chunk.div_ceil(NR);

            let mut n_jobs = 0;
            let mut row_outer = 0;
            while row_outer != m {
                let mut m_chunk = mc.min(m - row_outer);
                if m_chunk > N && !do_prepack_lhs {
                    m_chunk = m_chunk / N * N;
                }
                let n_row_mini_chunks = m_chunk.div_ceil(MR);
                n_jobs += n_col_mini_chunks * n_row_mini_chunks;
                row_outer += m_chunk;
            }

            let func = move |tid, packed_lhs: Ptr<T>| {
                // Same bound as the caller-owned buffer above: every row chunk is at most
                // `min(m, mc)`, so `ceil(min(m, mc) / MR)` entries cover the per-thread copy as
                // well, and they fit inline (see `DID_PACK_LHS_INLINE`), so a worker thread does
                // not allocate for them either.
                let mut did_pack_lhs_storage =
                    DidPackLhs::new(if tid > 0 { m_rows.msrv_div_ceil(MR) } else { 0 });
                let did_pack_lhs = if tid > 0 {
                    did_pack_lhs_storage.as_mut_slice()
                } else {
                    &mut *({ did_pack_lhs }.0)
                };

                let min_jobs_per_thread = n_jobs / n_threads;
                let rem = n_jobs - n_threads * min_jobs_per_thread;

                // thread `tid` takes min_jobs_per_thread or min_jobs_per_thread + 1
                let (job_start, job_end) = if tid < rem {
                    let start = tid * (min_jobs_per_thread + 1);
                    (start, start + min_jobs_per_thread + 1)
                } else {
                    // start = rem * (min_jobs_per_thread + 1) + (tid - rem) * min_jobs_per_thread;
                    let start = tid * min_jobs_per_thread + rem;
                    (start, start + min_jobs_per_thread)
                };

                let mut row_outer = 0;
                let mut job_id = 0;
                while row_outer != m {
                    let mut m_chunk = mc.min(m - row_outer);
                    if m_chunk > N && !do_prepack_lhs {
                        m_chunk = m_chunk / N * N;
                    }
                    let n_row_mini_chunks = m_chunk.div_ceil(MR);

                    let n_mini_jobs = n_col_mini_chunks * n_row_mini_chunks;

                    if job_id >= job_end {
                        return;
                    }
                    if job_id + n_mini_jobs < job_start {
                        row_outer += m_chunk;
                        job_id += n_mini_jobs;
                        continue;
                    }

                    let do_pack_lhs = !do_prepack_lhs
                        && (pack_lhs_required
                            || (m_chunk % N != 0)
                            || lhs_rs != 1
                            || n_chunk > packing_threshold * NR);
                    let packed_lhs_cs = if do_prepack_lhs || do_pack_lhs {
                        MR as isize
                    } else {
                        lhs_cs
                    };

                    let mut j = 0;
                    did_pack_lhs.fill(false);
                    while j < n_col_mini_chunks {
                        let mut i = 0;
                        while i < n_row_mini_chunks {
                            let col_inner = NR * j;
                            let n_chunk_inner = NR.min(n_chunk - col_inner);

                            let row_inner = MR * i;
                            let m_chunk_inner = MR.min(m_chunk - row_inner);

                            if job_id < job_start || job_id >= job_end {
                                job_id += 1;
                                i += 1;
                                continue;
                            }
                            job_id += 1;

                            let dst = dst.wrapping_offset(
                                (row_outer + row_inner) as isize * dst_rs
                                    + (col_outer + col_inner) as isize * dst_cs,
                            );

                            let func = dispatcher[m_chunk_inner.div_ceil(N) - 1][n_chunk_inner - 1];

                            if do_pack_lhs && !did_pack_lhs[i] {
                                Lhs::pack_lhs::<S, N, MR>(
                                    simd,
                                    m_chunk_inner,
                                    k_chunk,
                                    packed_lhs.wrapping_add(i * packed_lhs_stride),
                                    lhs.wrapping_offset(
                                        (row_outer + row_inner) as isize * lhs_rs
                                            + depth_outer as isize * lhs_cs,
                                    ),
                                    lhs_cs,
                                    lhs_rs,
                                    packed_lhs_stride,
                                );
                                did_pack_lhs[i] = true;
                            }

                            // SAFETY: every source type different from `T` is forced through
                            // packing above, so a direct source pointer is a valid `T` pointer.
                            func(
                                m_chunk_inner,
                                n_chunk_inner,
                                k_chunk,
                                dst.0,
                                if do_pack_lhs {
                                    packed_lhs.wrapping_add(i * packed_lhs_stride).0
                                } else if do_prepack_lhs {
                                    packed_lhs
                                        .wrapping_add((i + row_outer / MR) * packed_lhs_stride)
                                        .0
                                } else {
                                    lhs.wrapping_offset(
                                        (row_outer + row_inner) as isize * lhs_rs
                                            + depth_outer as isize * lhs_cs,
                                    )
                                    .0 as *const T
                                },
                                if do_pack_rhs {
                                    packed_rhs.wrapping_add(j * packed_rhs_stride).0
                                } else {
                                    rhs.wrapping_offset(
                                        depth_outer as isize * rhs_rs
                                            + (col_outer + col_inner) as isize * rhs_cs,
                                    )
                                    .0 as *const T
                                },
                                dst_cs,
                                dst_rs,
                                packed_lhs_cs,
                                packed_rhs_rs,
                                packed_rhs_cs,
                                alpha,
                                beta,
                                alpha_status,
                                conj_dst,
                                conj_lhs,
                                conj_rhs,
                                core::ptr::null(),
                            );
                            i += 1;
                        }
                        j += 1;
                    }

                    row_outer += m_chunk;
                }
            };

            if do_prepack_lhs {
                match parallelism {
                    Parallelism::None => func(0, prepacked_lhs),
                    #[cfg(feature = "rayon")]
                    Parallelism::Rayon(_) => {
                        if n_threads == 1 {
                            func(0, prepacked_lhs);
                        } else {
                            par_for_each(n_threads, |tid| func(tid, prepacked_lhs));
                        }
                    }
                }
            } else if let Some(packed_lhs) = stack_packed_lhs {
                // the caller's stack: `Parallelism::None`, one thread
                func(0, packed_lhs);
            } else {
                #[cfg(feature = "std")]
                let func = |tid: usize| {
                    L2_SLAB.with(|mem| {
                        let mut mem = mem.borrow_mut();
                        let stack = DynStack::new(&mut mem);
                        let (packed_lhs_storage, _) = stack
                            .make_aligned_uninit::<T>(packed_lhs_stride * (mc / MR), simd_align);
                        let packed_lhs = Ptr(packed_lhs_storage.as_mut_ptr() as *mut T);
                        func(tid, packed_lhs);
                    });
                };

                #[cfg(not(feature = "std"))]
                let mut func = |tid: usize| {
                    let stack = DynStack::new(&mut l2_slab);
                    let (packed_lhs_storage, _) =
                        stack.make_aligned_uninit::<T>(packed_lhs_stride * (mc / MR), simd_align);
                    let packed_lhs = Ptr(packed_lhs_storage.as_mut_ptr() as *mut T);
                    func(tid, packed_lhs);
                };

                match parallelism {
                    Parallelism::None => func(0),
                    #[cfg(feature = "rayon")]
                    Parallelism::Rayon(_) => {
                        if n_threads == 1 {
                            func(0);
                        } else {
                            par_for_each(n_threads, func);
                        }
                    }
                }
            }

            conj_dst = false;
            alpha.set_one();

            depth_outer += k_chunk;
        }
        col_outer += n_chunk;
    }
}

/// Team-driven parallel GEMM entry with caller-supplied per-domain and per-member packing storage
/// (t4a-gemm#31, NUMA workspace v1 spec §5).
///
/// The kernel never spawns threads, allocates on the heap, touches `L2_SLAB` or `PACK_BUF`, or
/// zero-fills caller storage. Each domain packs its own shared RHS panel cooperatively into
/// `per_domain[d]`, synchronises via flags stored inside `per_domain[d]` (D7), and each
/// participant obtains its private packed-LHS storage from `member_storage(p)` inside `fork.run`.
///
/// # Safety
///
/// In addition to the matrix pointer/stride safety requirements of [`gemm_basic_generic`]:
/// - Every `per_domain[d]` must point to at least `req.per_domain.size_bytes()` writable bytes,
///   disjoint from all other domain buffers, member buffers, and matrix buffers.
/// - For each participant `p` in `0..fork.width()`, `member_storage(p)` must return a pointer to
///   at least `req.per_member.size_bytes()` writable bytes, disjoint from all other participants'
///   member buffers, domain buffers, and matrix buffers.
/// - Here `req = gemm_team_scratch_generic::<T, MR, NR>(m, n, k, max_domain_width)` where
///   `max_domain_width` is at least the maximum `slot.width` in `domains`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn gemm_basic_generic_team<
    S: MixedSimd<T, T, T, T>,
    T: Copy
        + Zero
        + One
        + Conj
        + Send
        + Sync
        + core::fmt::Debug
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + core::cmp::PartialEq
        + 'static
        + PackOperand<T>,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const MR_DIV_N: usize,
    const H_M: usize,
    const H_N: usize,
>(
    simd: S,
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const T,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const T,
    rhs_cs: isize,
    rhs_rs: isize,
    mut alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    mul_add: impl Copy + Fn(T, T, T) -> T,
    dispatcher: &[[MicroKernelFn<T>; NR]; MR_DIV_N],
    horizontal_dispatcher: &[[HMicroKernelFn<T>; H_N]; H_M],
    _requires_row_major_rhs: bool,
    fork: &dyn Fork,
    domains: &[DomainSlot],
    per_domain: &[*mut u8],
    member_storage: &(dyn Fn(usize) -> *mut u8 + Sync),
) {
    validate_team_args(fork, domains, per_domain);

    if m == 0 || n == 0 {
        return;
    }
    if !read_dst {
        alpha.set_zero();
    }

    if k == 0 {
        if alpha.is_zero() {
            for j in 0..n {
                for i in 0..m {
                    *dst.offset(i as isize * dst_rs + j as isize * dst_cs) = T::zero();
                }
            }
            return;
        }
        if alpha.is_one() && !conj_dst {
            return;
        }
        if conj_dst {
            for j in 0..n {
                for i in 0..m {
                    let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                    *dst = alpha * (*dst).conj();
                }
            }
        } else {
            for j in 0..n {
                for i in 0..m {
                    let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                    *dst = alpha * *dst;
                }
            }
        }
        return;
    }

    if (H_M > 0 && H_N > 0) && (!conj_dst && lhs_cs == 1 && rhs_rs == 1 && (m * n) <= 16 * 16) {
        let kc = 1024;
        let mut depth = 0;
        let mut conj_dst = conj_dst;
        while depth < k {
            let kb = Ord::min(kc, k - depth);
            let alpha_status = if alpha.is_zero() {
                0
            } else if alpha.is_one() {
                1
            } else {
                2
            };

            let mut col = 0;
            while col < n {
                let nb = Ord::min(H_N, n - col);

                let mut row = 0;
                while row < m {
                    let mb = Ord::min(H_M, m - row);

                    horizontal_dispatcher[mb - 1][nb - 1](
                        kb,
                        dst.wrapping_offset(dst_rs * row as isize + dst_cs * col as isize),
                        lhs.wrapping_offset(lhs_rs * row as isize + depth as isize),
                        rhs.wrapping_offset(rhs_cs * col as isize + depth as isize),
                        dst_cs,
                        dst_rs,
                        lhs_rs,
                        rhs_cs,
                        alpha,
                        beta,
                        alpha_status,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                    );

                    row += mb;
                }

                col += nb;
            }

            alpha = T::one();
            conj_dst = false;
            depth += kb;
        }
        return;
    }

    if !conj_dst && !conj_lhs && !conj_rhs {
        if k <= 2 {
            gevv::gevv(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta, mul_add,
            );
            return;
        }

        if n <= 1 && lhs_rs == 1 && dst_rs == 1 {
            gemv::mixed_gemv_colmajor(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta,
            );
            return;
        }
        if n <= 1 && lhs_cs == 1 && rhs_rs == 1 {
            gemv::mixed_gemv_rowmajor(
                simd, m, n, k, dst, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta,
            );
            return;
        }
        if m <= 1 && rhs_cs == 1 && dst_cs == 1 {
            gemv::mixed_gemv_colmajor(
                simd, n, m, k, dst, dst_rs, dst_cs, rhs, rhs_rs, rhs_cs, lhs, lhs_rs, lhs_cs,
                alpha, beta,
            );
            return;
        }
        if m <= 1 && rhs_rs == 1 && lhs_cs == 1 {
            gemv::mixed_gemv_rowmajor(
                simd, n, m, k, dst, dst_rs, dst_cs, rhs, rhs_rs, rhs_cs, lhs, lhs_rs, lhs_cs,
                alpha, beta,
            );
            return;
        }
    }

    gemm_blocked_generic_team::<S, T, T, T, N, MR, NR, MR_DIV_N>(
        simd,
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        alpha,
        beta,
        conj_dst,
        conj_lhs,
        conj_rhs,
        dispatcher,
        _requires_row_major_rhs,
        fork,
        domains,
        per_domain,
        member_storage,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn gemm_blocked_generic_team<
    S: MixedSimd<T, T, T, T>,
    Lhs: PackOperand<T>,
    Rhs: PackOperand<T>,
    T: Copy
        + Zero
        + One
        + Conj
        + Send
        + Sync
        + core::fmt::Debug
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + core::cmp::PartialEq
        + 'static
        + PackOperand<T>,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const MR_DIV_N: usize,
>(
    simd: S,
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    lhs: *const Lhs,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const Rhs,
    rhs_cs: isize,
    rhs_rs: isize,
    alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    dispatcher: &[[MicroKernelFn<T>; NR]; MR_DIV_N],
    _requires_row_major_rhs: bool,
    fork: &dyn Fork,
    domains: &[DomainSlot],
    per_domain: &[*mut u8],
    member_storage: &(dyn Fn(usize) -> *mut u8 + Sync),
) {
    let params = block_params::<T, MR, NR>(m, n, k, Parallelism::None);
    let KernelParams { kc, mc, nc } = params;

    let packed_rhs_stride = kc * NR;
    let packed_lhs_stride = kc * MR;

    let dst = Ptr(dst);
    let lhs = Ptr(lhs as *mut Lhs);
    let rhs = Ptr(rhs as *mut Rhs);
    let pack_lhs_required = core::any::TypeId::of::<Lhs>() != core::any::TypeId::of::<T>();
    let pack_rhs_required = core::any::TypeId::of::<Rhs>() != core::any::TypeId::of::<T>();

    #[cfg(target_arch = "aarch64")]
    let do_pack_rhs =
        pack_rhs_required || _requires_row_major_rhs || m > get_rhs_packing_threshold() * MR;

    #[cfg(not(target_arch = "aarch64"))]
    let do_pack_rhs = pack_rhs_required
        || (rhs_rs.unsigned_abs() != 1 && m > 2 * MR)
        || (rhs_rs.unsigned_abs() == 1 && m > get_rhs_packing_threshold() * MR);

    // Match the row-chunk rounding of `gemm_blocked_generic_with_stack` (`do_prepack_lhs`) so
    // every microkernel call sees the exact same `(m_chunk_inner, n_chunk_inner, k_chunk)` and
    // summation order as `Parallelism::None`.
    let keep_unrounded_m_chunk = m <= 2 * mc && (!m.is_multiple_of(N) || lhs_rs != 1);

    let packed_rhs_rs = if do_pack_rhs { NR as isize } else { rhs_rs };
    let packed_rhs_cs = if do_pack_rhs { 1 } else { rhs_cs };

    let n_tiles = n.msrv_div_ceil(NR);
    let m_rows = m.min(mc);
    let domain_ptrs = SyncPtrSlice {
        ptr: per_domain.as_ptr(),
        len: per_domain.len(),
    };

    // Per-domain barrier headers live inside `per_domain[d]` (D7) and are initialised by domain
    // `d`'s `rank == 0` member so the leader never touches `per_domain[d]` (preserving NUMA
    // first-touch and per-domain write isolation). A tiny stack-local 1-byte readiness array
    // avoids a second `fork.run` dispatch for up to 256 domains; above 256 domains a zero-alloc
    // init pass handles initialisation before the compute pass.
    const STACK_DOMAIN_FLAGS: usize = 256;
    let use_stack_flags = per_domain.len() <= STACK_DOMAIN_FLAGS;
    let header_ready: [core::sync::atomic::AtomicU8; STACK_DOMAIN_FLAGS] =
        [const { core::sync::atomic::AtomicU8::new(0) }; STACK_DOMAIN_FLAGS];

    if do_pack_rhs && !use_stack_flags {
        fork.run(&|p| {
            let slot = domains[p];
            if slot.width > 1 && slot.rank == 0 {
                let (col_start, col_end) =
                    domain_col_range(slot.domain, slot.width, domains, n, n_tiles, NR);
                if col_start < col_end {
                    let base = align_up_ptr(domain_ptrs.get(slot.domain), CACHELINE_ALIGN);
                    DomainBarrier::init(base as *mut DomainBarrier);
                }
            }
        });
    }

    fork.run(&|p| {
        let slot = domains[p];
        let (domain_col_start, domain_col_end) =
            domain_col_range(slot.domain, slot.width, domains, n, n_tiles, NR);
        if domain_col_start >= domain_col_end {
            return;
        }

        let domain_width = slot.width;
        let rank = slot.rank;
        let packing_threshold = if domain_width == 1 {
            get_lhs_packing_threshold_single_thread()
        } else {
            get_lhs_packing_threshold_multi_thread()
        };

        let (barrier, packed_rhs) = if do_pack_rhs {
            let base = align_up_ptr(domain_ptrs.get(slot.domain), CACHELINE_ALIGN);
            if domain_width > 1 {
                let b_ptr = base as *mut DomainBarrier;
                if use_stack_flags {
                    if rank == 0 {
                        DomainBarrier::init(b_ptr);
                        header_ready[slot.domain].store(1, Ordering::Release);
                    } else {
                        while header_ready[slot.domain].load(Ordering::Acquire) == 0 {
                            core::hint::spin_loop();
                        }
                    }
                }
                (Some(&*b_ptr), Ptr(base.add(CACHELINE_ALIGN) as *mut T))
            } else {
                (None, Ptr(base as *mut T))
            }
        } else {
            (None, Ptr(core::ptr::null_mut()))
        };

        // `m_rows <= 64` (small branch) or `mc <= 8 * MR` (`kernel_params`), so
        // `m_rows.msrv_div_ceil(MR) <= DID_PACK_LHS_INLINE` and `DidPackLhs` stays inline.
        let mut did_pack_lhs_storage = DidPackLhs::new(m_rows.msrv_div_ceil(MR));
        let did_pack_lhs = did_pack_lhs_storage.as_mut_slice();
        let mut member_packed_lhs: Option<Ptr<T>> = None;

        let mut barrier_gen = 0usize;
        let mut first_rhs_pack = true;

        let mut col_outer = domain_col_start;
        while col_outer != domain_col_end {
            let n_chunk = nc.min(domain_col_end - col_outer);

            let mut alpha = alpha;
            let mut conj_dst = conj_dst;

            let mut depth_outer = 0;
            while depth_outer != k {
                let k_chunk = kc.min(k - depth_outer);
                let alpha_status = if alpha.is_zero() {
                    0
                } else if alpha.is_one() {
                    1
                } else {
                    2
                };

                if do_pack_rhs {
                    if !first_rhs_pack {
                        if let Some(b) = barrier {
                            b.wait(domain_width, &mut barrier_gen);
                        }
                    }
                    first_rhs_pack = false;

                    if domain_width <= 1 {
                        #[cfg(target_arch = "aarch64")]
                        Rhs::pack_rhs::<S, N, NR>(
                            simd,
                            n_chunk,
                            k_chunk,
                            packed_rhs,
                            rhs.wrapping_offset(
                                depth_outer as isize * rhs_rs + col_outer as isize * rhs_cs,
                            ),
                            rhs_cs,
                            rhs_rs,
                            packed_rhs_stride,
                        );
                        #[cfg(not(target_arch = "aarch64"))]
                        Rhs::pack_rhs::<S, 1, NR>(
                            simd,
                            n_chunk,
                            k_chunk,
                            packed_rhs,
                            rhs.wrapping_offset(
                                depth_outer as isize * rhs_rs + col_outer as isize * rhs_cs,
                            ),
                            rhs_cs,
                            rhs_rs,
                            packed_rhs_stride,
                        );
                    } else {
                        let n_tasks = n_chunk.msrv_div_ceil(NR);
                        let base = n_tasks / domain_width;
                        let rem = n_tasks % domain_width;

                        let rank_to_col_inner = |r: usize| {
                            if r == domain_width {
                                return n_chunk;
                            }
                            let col = if r < rem {
                                NR * r * (base + 1)
                            } else {
                                NR * (rem + r * base)
                            };
                            col.min(n_chunk)
                        };

                        let col_inner = rank_to_col_inner(rank);
                        let ncols = rank_to_col_inner(rank + 1) - col_inner;
                        let j = col_inner / NR;

                        if ncols > 0 {
                            #[cfg(target_arch = "aarch64")]
                            Rhs::pack_rhs::<S, N, NR>(
                                simd,
                                ncols,
                                k_chunk,
                                packed_rhs.wrapping_add(j * packed_rhs_stride),
                                rhs.wrapping_offset(
                                    depth_outer as isize * rhs_rs
                                        + (col_outer + col_inner) as isize * rhs_cs,
                                ),
                                rhs_cs,
                                rhs_rs,
                                packed_rhs_stride,
                            );
                            #[cfg(not(target_arch = "aarch64"))]
                            Rhs::pack_rhs::<S, 1, NR>(
                                simd,
                                ncols,
                                k_chunk,
                                packed_rhs.wrapping_add(j * packed_rhs_stride),
                                rhs.wrapping_offset(
                                    depth_outer as isize * rhs_rs
                                        + (col_outer + col_inner) as isize * rhs_cs,
                                ),
                                rhs_cs,
                                rhs_rs,
                                packed_rhs_stride,
                            );
                        }

                        if let Some(b) = barrier {
                            b.wait(domain_width, &mut barrier_gen);
                        }
                    }
                }

                let n_col_mini_chunks = n_chunk.msrv_div_ceil(NR);

                let mut n_jobs = 0;
                let mut row_outer = 0;
                while row_outer != m {
                    let mut m_chunk = mc.min(m - row_outer);
                    if m_chunk > N && !keep_unrounded_m_chunk {
                        m_chunk = m_chunk / N * N;
                    }
                    let n_row_mini_chunks = m_chunk.msrv_div_ceil(MR);
                    n_jobs += n_col_mini_chunks * n_row_mini_chunks;
                    row_outer += m_chunk;
                }

                let min_jobs_per_member = n_jobs / domain_width;
                let rem = n_jobs - domain_width * min_jobs_per_member;
                let (job_start, job_end) = if rank < rem {
                    let start = rank * (min_jobs_per_member + 1);
                    (start, start + min_jobs_per_member + 1)
                } else {
                    let start = rank * min_jobs_per_member + rem;
                    (start, start + min_jobs_per_member)
                };

                if job_start < job_end {
                    let mut row_outer = 0;
                    let mut job_id = 0;
                    while row_outer != m {
                        let mut m_chunk = mc.min(m - row_outer);
                        if m_chunk > N && !keep_unrounded_m_chunk {
                            m_chunk = m_chunk / N * N;
                        }
                        let n_row_mini_chunks = m_chunk.msrv_div_ceil(MR);
                        let n_mini_jobs = n_col_mini_chunks * n_row_mini_chunks;

                        if job_id >= job_end {
                            break;
                        }
                        if job_id + n_mini_jobs <= job_start {
                            row_outer += m_chunk;
                            job_id += n_mini_jobs;
                            continue;
                        }

                        let do_pack_lhs = pack_lhs_required
                            || keep_unrounded_m_chunk
                            || !m_chunk.is_multiple_of(N)
                            || lhs_rs != 1
                            || n_chunk > packing_threshold * NR;
                        let packed_lhs_cs = if do_pack_lhs { MR as isize } else { lhs_cs };
                        let packed_lhs = if do_pack_lhs {
                            *member_packed_lhs.get_or_insert_with(|| {
                                Ptr(align_up_ptr(member_storage(p), CACHELINE_ALIGN) as *mut T)
                            })
                        } else {
                            Ptr(core::ptr::null_mut())
                        };

                        let mut j = 0;
                        did_pack_lhs.fill(false);
                        while j < n_col_mini_chunks {
                            let mut i = 0;
                            while i < n_row_mini_chunks {
                                let col_inner = NR * j;
                                let n_chunk_inner = NR.min(n_chunk - col_inner);

                                let row_inner = MR * i;
                                let m_chunk_inner = MR.min(m_chunk - row_inner);

                                if job_id < job_start || job_id >= job_end {
                                    job_id += 1;
                                    i += 1;
                                    continue;
                                }
                                job_id += 1;

                                let dst = dst.wrapping_offset(
                                    (row_outer + row_inner) as isize * dst_rs
                                        + (col_outer + col_inner) as isize * dst_cs,
                                );

                                let func = dispatcher[m_chunk_inner.msrv_div_ceil(N) - 1]
                                    [n_chunk_inner - 1];

                                if do_pack_lhs && !did_pack_lhs[i] {
                                    Lhs::pack_lhs::<S, N, MR>(
                                        simd,
                                        m_chunk_inner,
                                        k_chunk,
                                        packed_lhs.wrapping_add(i * packed_lhs_stride),
                                        lhs.wrapping_offset(
                                            (row_outer + row_inner) as isize * lhs_rs
                                                + depth_outer as isize * lhs_cs,
                                        ),
                                        lhs_cs,
                                        lhs_rs,
                                        packed_lhs_stride,
                                    );
                                    did_pack_lhs[i] = true;
                                }

                                func(
                                    m_chunk_inner,
                                    n_chunk_inner,
                                    k_chunk,
                                    dst.0,
                                    if do_pack_lhs {
                                        packed_lhs.wrapping_add(i * packed_lhs_stride).0
                                    } else {
                                        lhs.wrapping_offset(
                                            (row_outer + row_inner) as isize * lhs_rs
                                                + depth_outer as isize * lhs_cs,
                                        )
                                        .0 as *const T
                                    },
                                    if do_pack_rhs {
                                        packed_rhs.wrapping_add(j * packed_rhs_stride).0
                                    } else {
                                        rhs.wrapping_offset(
                                            depth_outer as isize * rhs_rs
                                                + (col_outer + col_inner) as isize * rhs_cs,
                                        )
                                        .0 as *const T
                                    },
                                    dst_cs,
                                    dst_rs,
                                    packed_lhs_cs,
                                    packed_rhs_rs,
                                    packed_rhs_cs,
                                    alpha,
                                    beta,
                                    alpha_status,
                                    conj_dst,
                                    conj_lhs,
                                    conj_rhs,
                                    core::ptr::null(),
                                );
                                i += 1;
                            }
                            j += 1;
                        }

                        row_outer += m_chunk;
                    }
                }

                conj_dst = false;
                alpha.set_one();

                depth_outer += k_chunk;
            }
            col_outer += n_chunk;
        }
    });
}

// `crate::microkernel` must resolve in the invoking crate, which defines its own microkernel
// module; `$crate` would point at gemm-common instead.
#[allow(clippy::crate_in_macro_def)]
#[macro_export]
macro_rules! __inject_mod {
    ($module: ident, $ty: ident, $N: expr, $simd: ident, $requires_packed_rhs: expr) => {
        mod $module {
            use super::*;
            use crate::microkernel::$module::$ty::*;
            use $crate::simd::MixedSimd;
            const N: usize = $N;

            #[inline(never)]
            // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn gemm_basic(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $ty,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $ty,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $ty,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $ty,
                beta: $ty,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                parallelism: $crate::Parallelism,
            ) {
                gemm_basic_with_stack(
                    m,
                    n,
                    k,
                    dst,
                    dst_cs,
                    dst_rs,
                    read_dst,
                    lhs,
                    lhs_cs,
                    lhs_rs,
                    rhs,
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    conj_dst,
                    conj_lhs,
                    conj_rhs,
                    parallelism,
                    None,
                )
            }

            /// `gemm_basic`, with the packing buffers taken from `stack` when it is given and
            /// `parallelism` is `Parallelism::None` (see `gemm_basic_generic_with_stack`).
            #[inline(never)]
            // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn gemm_basic_with_stack(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $ty,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $ty,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $ty,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $ty,
                beta: $ty,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                parallelism: $crate::Parallelism,
                stack: Option<&mut $crate::dyn_stack::MemStack>,
            ) {
                $crate::gemm::gemm_basic_generic_with_stack::<
                    _,
                    $ty,
                    N,
                    { MR_DIV_N * N },
                    NR,
                    MR_DIV_N,
                    H_M,
                    H_N,
                >(
                    <$crate::simd::$simd as MixedSimd<$ty, $ty, $ty, $ty>>::try_new().unwrap(),
                    m,
                    n,
                    k,
                    dst,
                    dst_cs,
                    dst_rs,
                    read_dst,
                    lhs,
                    lhs_cs,
                    lhs_rs,
                    rhs,
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    conj_dst,
                    conj_lhs,
                    conj_rhs,
                    |a, b, c| a * b + c,
                    &UKR,
                    &H_UKR,
                    $requires_packed_rhs,
                    parallelism,
                    stack,
                );
            }

            /// An upper bound on the stack `gemm_basic` takes for `Parallelism::None`.
            pub fn gemm_scratch(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
                $crate::gemm::gemm_scratch_generic::<$ty, { MR_DIV_N * N }, NR>(m, n, k)
            }

            fn kc_cap() -> usize {
                const MR: usize = MR_DIV_N * N;
                // `kernel_kc_cap` is at least 512, so 0 means not computed yet
                static KC_CAP: ::core::sync::atomic::AtomicUsize =
                    ::core::sync::atomic::AtomicUsize::new(0);
                let mut kc_cap = KC_CAP.load(::core::sync::atomic::Ordering::Relaxed);
                if kc_cap == 0 {
                    kc_cap = $crate::cache::kernel_kc_cap(MR, NR, ::core::mem::size_of::<$ty>());
                    KC_CAP.store(kc_cap, ::core::sync::atomic::Ordering::Relaxed);
                }
                kc_cap
            }

            /// A bound on [`gemm_scratch`] that is monotone in `m`, `n` and `k`.
            pub fn gemm_scratch_bound(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
                $crate::gemm::gemm_scratch_bound_generic::<$ty, { MR_DIV_N * N }, NR>(
                    kc_cap(),
                    m,
                    n,
                    k,
                )
            }

            /// Team-driven parallel entry with caller-supplied per-domain and per-member storage.
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub unsafe fn gemm_basic_team(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $ty,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $ty,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $ty,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $ty,
                beta: $ty,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                fork: &dyn $crate::gemm::Fork,
                domains: &[$crate::gemm::DomainSlot],
                per_domain: &[*mut u8],
                member_storage: &(dyn Fn(usize) -> *mut u8 + Sync),
            ) {
                $crate::gemm::gemm_basic_generic_team::<
                    _,
                    $ty,
                    N,
                    { MR_DIV_N * N },
                    NR,
                    MR_DIV_N,
                    H_M,
                    H_N,
                >(
                    <$crate::simd::$simd as MixedSimd<$ty, $ty, $ty, $ty>>::try_new().unwrap(),
                    m,
                    n,
                    k,
                    dst,
                    dst_cs,
                    dst_rs,
                    read_dst,
                    lhs,
                    lhs_cs,
                    lhs_rs,
                    rhs,
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    conj_dst,
                    conj_lhs,
                    conj_rhs,
                    |a, b, c| a * b + c,
                    &UKR,
                    &H_UKR,
                    $requires_packed_rhs,
                    fork,
                    domains,
                    per_domain,
                    member_storage,
                );
            }

            /// Caller storage query for [`gemm_basic_team`].
            pub fn gemm_team_scratch(
                m: usize,
                n: usize,
                k: usize,
                max_domain_width: usize,
            ) -> $crate::gemm::TeamScratch {
                $crate::gemm::gemm_team_scratch_generic::<$ty, { MR_DIV_N * N }, NR>(
                    m,
                    n,
                    k,
                    max_domain_width,
                )
            }

            /// A bound on [`gemm_team_scratch`] that is monotone in `m`, `n`, `k` and
            /// `max_domain_width`.
            pub fn gemm_team_scratch_bound(
                m: usize,
                n: usize,
                k: usize,
                max_domain_width: usize,
            ) -> $crate::gemm::TeamScratch {
                $crate::gemm::gemm_team_scratch_bound_generic::<$ty, { MR_DIV_N * N }, NR>(
                    kc_cap(),
                    m,
                    n,
                    k,
                    max_domain_width,
                )
            }
        }
    };
}

// `crate::microkernel` must resolve in the invoking crate, which defines its own microkernel
// module; `$crate` would point at gemm-common instead.
#[allow(clippy::crate_in_macro_def)]
#[macro_export]
macro_rules! __inject_mod_cplx {
    ($module: ident, $ty: ident, $N: expr, $simd: ident) => {
        paste::paste! {
            mod [<$module _cplx>] {
                use super::*;
                use crate::microkernel::$module::$ty::*;
                use $crate::simd::MixedSimd;
                const N: usize = $N;

                #[inline(never)]
                // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
                #[allow(clippy::too_many_arguments)]
                pub unsafe fn gemm_basic_cplx(
                    m: usize,
                    n: usize,
                    k: usize,
                    dst: *mut num_complex::Complex<T>,
                    dst_cs: isize,
                    dst_rs: isize,
                    read_dst: bool,
                    lhs: *const num_complex::Complex<T>,
                    lhs_cs: isize,
                    lhs_rs: isize,
                    rhs: *const num_complex::Complex<T>,
                    rhs_cs: isize,
                    rhs_rs: isize,
                    alpha: num_complex::Complex<T>,
                    beta: num_complex::Complex<T>,
                    conj_dst: bool,
                    conj_lhs: bool,
                    conj_rhs: bool,
                    parallelism: $crate::Parallelism,
                ) {
                    gemm_basic_cplx_with_stack(
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        parallelism,
                        None,
                    )
                }

                /// `gemm_basic_cplx`, with the packing buffers taken from `stack` (see
                /// `gemm_basic_generic_with_stack`).
                #[inline(never)]
                // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
                #[allow(clippy::too_many_arguments)]
                pub unsafe fn gemm_basic_cplx_with_stack(
                    m: usize,
                    n: usize,
                    k: usize,
                    dst: *mut num_complex::Complex<T>,
                    dst_cs: isize,
                    dst_rs: isize,
                    read_dst: bool,
                    lhs: *const num_complex::Complex<T>,
                    lhs_cs: isize,
                    lhs_rs: isize,
                    rhs: *const num_complex::Complex<T>,
                    rhs_cs: isize,
                    rhs_rs: isize,
                    alpha: num_complex::Complex<T>,
                    beta: num_complex::Complex<T>,
                    conj_dst: bool,
                    conj_lhs: bool,
                    conj_rhs: bool,
                    parallelism: $crate::Parallelism,
                    stack: Option<&mut $crate::dyn_stack::MemStack>,
                    ) {
                    $crate::gemm::gemm_basic_generic_with_stack::<_, _, N, { CPLX_MR_DIV_N * N }, CPLX_NR, CPLX_MR_DIV_N, H_CPLX_M, H_CPLX_N>(
                        <$crate::simd::$simd as MixedSimd<T, T, T, T>>::try_new().unwrap(),
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        |a, b, c| a * b + c,
                        &CPLX_UKR,
                        &H_CPLX_UKR,
                        false,
                        parallelism,
                        stack,
                        );
                }

                /// An upper bound on the stack `gemm_basic_cplx` takes for `Parallelism::None`.
                pub fn gemm_scratch(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
                    $crate::gemm::gemm_scratch_generic::<num_complex::Complex<T>, { CPLX_MR_DIV_N * N }, CPLX_NR>(m, n, k)
                }

                fn kc_cap() -> usize {
                    const MR: usize = CPLX_MR_DIV_N * N;
                    // `kernel_kc_cap` is at least 512, so 0 means not computed yet
                    static KC_CAP: ::core::sync::atomic::AtomicUsize =
                        ::core::sync::atomic::AtomicUsize::new(0);
                    let mut kc_cap = KC_CAP.load(::core::sync::atomic::Ordering::Relaxed);
                    if kc_cap == 0 {
                        kc_cap = $crate::cache::kernel_kc_cap(
                            MR,
                            CPLX_NR,
                            ::core::mem::size_of::<num_complex::Complex<T>>(),
                        );
                        KC_CAP.store(kc_cap, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    kc_cap
                }

                /// A bound on [`gemm_scratch`] that is monotone in `m`, `n` and `k`.
                pub fn gemm_scratch_bound(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
                    $crate::gemm::gemm_scratch_bound_generic::<num_complex::Complex<T>, { CPLX_MR_DIV_N * N }, CPLX_NR>(kc_cap(), m, n, k)
                }

                /// Team-driven parallel entry with caller-supplied per-domain and per-member storage.
                #[allow(clippy::too_many_arguments)]
                #[inline(never)]
                pub unsafe fn gemm_basic_cplx_team(
                    m: usize,
                    n: usize,
                    k: usize,
                    dst: *mut num_complex::Complex<T>,
                    dst_cs: isize,
                    dst_rs: isize,
                    read_dst: bool,
                    lhs: *const num_complex::Complex<T>,
                    lhs_cs: isize,
                    lhs_rs: isize,
                    rhs: *const num_complex::Complex<T>,
                    rhs_cs: isize,
                    rhs_rs: isize,
                    alpha: num_complex::Complex<T>,
                    beta: num_complex::Complex<T>,
                    conj_dst: bool,
                    conj_lhs: bool,
                    conj_rhs: bool,
                    fork: &dyn $crate::gemm::Fork,
                    domains: &[$crate::gemm::DomainSlot],
                    per_domain: &[*mut u8],
                    member_storage: &(dyn Fn(usize) -> *mut u8 + Sync),
                ) {
                    $crate::gemm::gemm_basic_generic_team::<_, _, N, { CPLX_MR_DIV_N * N }, CPLX_NR, CPLX_MR_DIV_N, H_CPLX_M, H_CPLX_N>(
                        <$crate::simd::$simd as MixedSimd<T, T, T, T>>::try_new().unwrap(),
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        |a, b, c| a * b + c,
                        &CPLX_UKR,
                        &H_CPLX_UKR,
                        false,
                        fork,
                        domains,
                        per_domain,
                        member_storage,
                    );
                }

                /// Caller storage query for [`gemm_basic_cplx_team`].
                pub fn gemm_team_scratch(
                    m: usize,
                    n: usize,
                    k: usize,
                    max_domain_width: usize,
                ) -> $crate::gemm::TeamScratch {
                    $crate::gemm::gemm_team_scratch_generic::<num_complex::Complex<T>, { CPLX_MR_DIV_N * N }, CPLX_NR>(
                        m,
                        n,
                        k,
                        max_domain_width,
                    )
                }

                /// A bound on [`gemm_team_scratch`] that is monotone in `m`, `n`, `k` and
                /// `max_domain_width`.
                pub fn gemm_team_scratch_bound(
                    m: usize,
                    n: usize,
                    k: usize,
                    max_domain_width: usize,
                ) -> $crate::gemm::TeamScratch {
                    $crate::gemm::gemm_team_scratch_bound_generic::<num_complex::Complex<T>, { CPLX_MR_DIV_N * N }, CPLX_NR>(
                        kc_cap(),
                        m,
                        n,
                        k,
                        max_domain_width,
                    )
                }
            }
        }
    };
}

/// The size gate in front of the SME kernel: one `gemm_basic` that hands small calls to
/// the NEON kernels and large ones to SME.
///
/// `$elem` is the element type of the signature (the complex instantiations pass the
/// complex type, whose `gemm_basic` has the same shape), `$fallback` the NEON module to
/// fall back to, `$sme_thresholds` the per-element-type table from
/// [`crate::sme_thresholds`].
#[macro_export]
macro_rules! __inject_sme_gate {
    ($elem: ident, $fallback: ident, $sme_thresholds: expr) => {
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        mod sme_gate {
            use super::*;

            const THRESHOLDS: $crate::sme_thresholds::SmeThresholds = $sme_thresholds;

            #[inline(never)]
            // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn gemm_basic(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $elem,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $elem,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $elem,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $elem,
                beta: $elem,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                parallelism: $crate::Parallelism,
            ) {
                gemm_basic_with_stack(
                    m,
                    n,
                    k,
                    dst,
                    dst_cs,
                    dst_rs,
                    read_dst,
                    lhs,
                    lhs_cs,
                    lhs_rs,
                    rhs,
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    conj_dst,
                    conj_lhs,
                    conj_rhs,
                    parallelism,
                    None,
                )
            }

            #[inline(never)]
            // Microkernel ABI: the pointer/stride/flag arguments mirror the matrix layout.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn gemm_basic_with_stack(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $elem,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $elem,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $elem,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $elem,
                beta: $elem,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                parallelism: $crate::Parallelism,
                stack: Option<&mut $crate::dyn_stack::MemStack>,
            ) {
                // The two kernels take the same arguments; only the cost differs, and the
                // table in `sme_thresholds` says which one wins for this shape.
                if THRESHOLDS.wants_sme(m, n, k) {
                    super::sme::gemm_basic_with_stack(
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        parallelism,
                        stack,
                    )
                } else {
                    super::$fallback::gemm_basic_with_stack(
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        parallelism,
                        stack,
                    )
                }
            }

            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub unsafe fn gemm_basic_team(
                m: usize,
                n: usize,
                k: usize,
                dst: *mut $elem,
                dst_cs: isize,
                dst_rs: isize,
                read_dst: bool,
                lhs: *const $elem,
                lhs_cs: isize,
                lhs_rs: isize,
                rhs: *const $elem,
                rhs_cs: isize,
                rhs_rs: isize,
                alpha: $elem,
                beta: $elem,
                conj_dst: bool,
                conj_lhs: bool,
                conj_rhs: bool,
                fork: &dyn $crate::gemm::Fork,
                domains: &[$crate::gemm::DomainSlot],
                per_domain: &[*mut u8],
                member_storage: &(dyn Fn(usize) -> *mut u8 + Sync),
            ) {
                if THRESHOLDS.wants_sme(m, n, k) {
                    super::sme::gemm_basic_team(
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        fork,
                        domains,
                        per_domain,
                        member_storage,
                    )
                } else {
                    super::$fallback::gemm_basic_team(
                        m,
                        n,
                        k,
                        dst,
                        dst_cs,
                        dst_rs,
                        read_dst,
                        lhs,
                        lhs_cs,
                        lhs_rs,
                        rhs,
                        rhs_cs,
                        rhs_rs,
                        alpha,
                        beta,
                        conj_dst,
                        conj_lhs,
                        conj_rhs,
                        fork,
                        domains,
                        per_domain,
                        member_storage,
                    )
                }
            }
        }
    };
}

/// The kernel selection of `gemm_def!`: `$f` names the entry of each kernel module
/// (`gemm_basic`, or `gemm_basic_with_stack`), so both function pointers pick the same kernel.
#[doc(hidden)]
#[macro_export]
macro_rules! __select_gemm_fn {
    ($f: ident, $sme_gate: ident) => {{
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            #[cfg(feature = "x86-v4")]
            if $crate::feature_detected!("avx512f") {
                return avx512f::$f;
            }
            if $crate::feature_detected!("fma") {
                fma::$f
            } else {
                scalar::$f
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if $crate::feature_detected!("neon") {
                // Apple Silicon only: `HasAppleSme` and the kernel itself are
                // `target_vendor = "apple"` items, and other `aarch64` targets
                // have no SME kernel to dispatch to.
                #[cfg(all(
                    target_arch = "aarch64",
                    target_vendor = "apple",
                    feature = "apple-sme"
                ))]
                if $crate::cache::HasAppleSme::$sme_gate() {
                    return sme_gate::$f;
                }
                #[cfg(feature = "experimental-apple-amx")]
                if $crate::cache::HasAmx::get() {
                    return amx::$f;
                }
                neon::$f
            } else {
                scalar::$f
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            if $crate::feature_detected!("simd128") {
                simd128::$f
            } else {
                scalar::$f
            }
        }

        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32",
        )))]
        {
            scalar::$f
        }
    }};
}

/// The kernel selection of `gemm_cplx_def!`: `$f` names the entry of the `__inject_mod!`
/// modules, `$fc` that of the `__inject_mod_cplx!` ones.
#[doc(hidden)]
#[macro_export]
macro_rules! __select_gemm_cplx_fn {
    ($f: ident, $fc: ident, $sme_gate: ident) => {{
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            #[cfg(feature = "x86-v4")]
            if $crate::feature_detected!("avx512f") {
                return avx512f_cplx::$fc;
            }
            if $crate::feature_detected!("fma") {
                return fma_cplx::$fc;
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            // Apple Silicon only, like the `f64`/`f32` kernels above.
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            if $crate::cache::HasAppleSme::$sme_gate() {
                return sme_gate::$f;
            }
            if $crate::feature_detected!("neon") && $crate::feature_detected!("fcma") {
                return neonfcma::$f;
            }
        }

        scalar_cplx::$fc
    }};
}

#[macro_export]
macro_rules! gemm_def {
    // `$sme_gate` names the `HasAppleSme` probe that guards the SME microkernels: `get`
    // for the `f64` (`FMOPA za64.d`) kernel, `get_f32` for the `f32` (`FMOPA
    // za32.s`) one. `$sme_thresholds` is that element type's measured
    // [`gemm_common::sme_thresholds::SmeThresholds`] table.
    ($ty: tt, $multiplier: expr, $sme_gate: ident, $sme_thresholds: expr) => {
        type GemmTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut T,
            isize,
            isize,
            bool,
            *const T,
            isize,
            isize,
            *const T,
            isize,
            isize,
            T,
            T,
            bool,
            bool,
            bool,
            $crate::Parallelism,
        );

        type GemmWithStackTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut T,
            isize,
            isize,
            bool,
            *const T,
            isize,
            isize,
            *const T,
            isize,
            isize,
            T,
            T,
            bool,
            bool,
            bool,
            $crate::Parallelism,
            Option<&mut $crate::dyn_stack::MemStack>,
        );

        type GemmTeamTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut T,
            isize,
            isize,
            bool,
            *const T,
            isize,
            isize,
            *const T,
            isize,
            isize,
            T,
            T,
            bool,
            bool,
            bool,
            &dyn $crate::gemm::Fork,
            &[$crate::gemm::DomainSlot],
            &[*mut u8],
            &(dyn Fn(usize) -> *mut u8 + Sync),
        );

        #[inline]
        fn init_gemm_fn() -> GemmTy {
            $crate::__select_gemm_fn!(gemm_basic, $sme_gate)
        }

        #[inline]
        fn init_gemm_with_stack_fn() -> GemmWithStackTy {
            $crate::__select_gemm_fn!(gemm_basic_with_stack, $sme_gate)
        }

        #[inline]
        fn init_gemm_team_fn() -> GemmTeamTy {
            $crate::__select_gemm_fn!(gemm_basic_team, $sme_gate)
        }

        static GEMM_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        #[inline(never)]
        fn init_gemm_ptr() -> GemmTy {
            let gemm_fn = init_gemm_fn();
            GEMM_PTR.store(gemm_fn as *mut (), ::core::sync::atomic::Ordering::Relaxed);
            gemm_fn
        }

        #[inline(always)]
        pub fn get_gemm_fn() -> GemmTy {
            let mut gemm_fn = GEMM_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_ptr() as *mut ();
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        static GEMM_WITH_STACK_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        /// `get_gemm_fn`, for the entries that take a caller's stack: the same kernel.
        #[inline(always)]
        pub fn get_gemm_with_stack_fn() -> GemmWithStackTy {
            let mut gemm_fn = GEMM_WITH_STACK_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_with_stack_fn() as *mut ();
                GEMM_WITH_STACK_PTR.store(gemm_fn, ::core::sync::atomic::Ordering::Relaxed);
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        static GEMM_TEAM_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        /// `get_gemm_fn`, for the team-driven entry with caller-supplied packing memory.
        #[inline(always)]
        pub fn get_gemm_team_fn() -> GemmTeamTy {
            let mut gemm_fn = GEMM_TEAM_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_team_fn() as *mut ();
                GEMM_TEAM_PTR.store(gemm_fn, ::core::sync::atomic::Ordering::Relaxed);
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        /// Shape-dependent caller storage query for [`get_gemm_team_fn`]: the largest per-domain
        /// and per-member requirements across all kernels compiled for this target.
        pub fn gemm_team_scratch(
            m: usize,
            n: usize,
            k: usize,
            max_domain_width: usize,
        ) -> $crate::gemm::TeamScratch {
            #[allow(unused_mut)]
            let mut req = scalar::gemm_team_scratch(m, n, k, max_domain_width);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neon::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
            {
                req = req.or(amx::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(target_arch = "wasm32")]
            {
                req = req.or(simd128::gemm_team_scratch(m, n, k, max_domain_width));
            }
            req
        }

        /// A bound on [`gemm_team_scratch`] that is monotone in `m`, `n`, `k` and
        /// `max_domain_width`: the largest monotone bound of the kernels compiled for this target.
        pub fn gemm_team_scratch_bound(
            m: usize,
            n: usize,
            k: usize,
            max_domain_width: usize,
        ) -> $crate::gemm::TeamScratch {
            #[allow(unused_mut)]
            let mut req = scalar::gemm_team_scratch_bound(m, n, k, max_domain_width);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neon::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
            {
                req = req.or(amx::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(target_arch = "wasm32")]
            {
                req = req.or(simd128::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            req
        }

        /// An upper bound on the stack `get_gemm_fn()` takes for an `m x n x k` product with
        /// `Parallelism::None` and a caller's stack, whichever kernel it dispatches to and
        /// whatever the strides: the largest bound of the kernels compiled for this target.
        pub fn gemm_scratch(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
            #[allow(unused_mut)]
            let mut req = scalar::gemm_scratch(m, n, k);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma::gemm_scratch(m, n, k));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f::gemm_scratch(m, n, k));
            }
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neon::gemm_scratch(m, n, k));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_scratch(m, n, k));
            }
            #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
            {
                req = req.or(amx::gemm_scratch(m, n, k));
            }
            #[cfg(target_arch = "wasm32")]
            {
                req = req.or(simd128::gemm_scratch(m, n, k));
            }
            req
        }

        /// A bound on [`gemm_scratch`] that is monotone in `m`, `n` and `k`: the largest
        /// monotone bound of the kernels compiled for this target.
        pub fn gemm_scratch_bound(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
            #[allow(unused_mut)]
            let mut req = scalar::gemm_scratch_bound(m, n, k);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma::gemm_scratch_bound(m, n, k));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f::gemm_scratch_bound(m, n, k));
            }
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neon::gemm_scratch_bound(m, n, k));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_scratch_bound(m, n, k));
            }
            #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
            {
                req = req.or(amx::gemm_scratch_bound(m, n, k));
            }
            #[cfg(target_arch = "wasm32")]
            {
                req = req.or(simd128::gemm_scratch_bound(m, n, k));
            }
            req
        }

        $crate::__inject_mod!(scalar, $ty, 1, Scalar, false);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        $crate::__inject_mod!(fma, $ty, 4 * $multiplier, V3, false);
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        $crate::__inject_mod!(avx512f, $ty, 8 * $multiplier, V4, false);

        #[cfg(target_arch = "aarch64")]
        $crate::__inject_mod!(neon, $ty, 2 * $multiplier, Scalar, false);
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        $crate::__inject_mod!(sme, $ty, 8 * $multiplier, Scalar, true);
        $crate::__inject_sme_gate!($ty, neon, $sme_thresholds);
        #[cfg(target_arch = "aarch64")]
        #[cfg(feature = "experimental-apple-amx")]
        $crate::__inject_mod!(amx, $ty, 8 * $multiplier, Scalar, true);

        #[cfg(target_arch = "wasm32")]
        $crate::__inject_mod!(simd128, $ty, 2 * $multiplier, Scalar, false);
    };
}

#[macro_export]
macro_rules! gemm_cplx_def {
    // `$sme_gate` is the same per-element-type `HasAppleSme` probe as in `gemm_def!`, and
    // `$sme_thresholds` the matching `sme_thresholds` table.
    ($ty: tt, $cplx_ty: tt, $multiplier: expr, $sme_gate: ident, $sme_thresholds: expr) => {
        type GemmCplxTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut num_complex::Complex<T>,
            isize,
            isize,
            bool,
            *const num_complex::Complex<T>,
            isize,
            isize,
            *const num_complex::Complex<T>,
            isize,
            isize,
            num_complex::Complex<T>,
            num_complex::Complex<T>,
            bool,
            bool,
            bool,
            $crate::Parallelism,
        );

        type GemmCplxWithStackTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut num_complex::Complex<T>,
            isize,
            isize,
            bool,
            *const num_complex::Complex<T>,
            isize,
            isize,
            *const num_complex::Complex<T>,
            isize,
            isize,
            num_complex::Complex<T>,
            num_complex::Complex<T>,
            bool,
            bool,
            bool,
            $crate::Parallelism,
            Option<&mut $crate::dyn_stack::MemStack>,
        );

        type GemmCplxTeamTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut num_complex::Complex<T>,
            isize,
            isize,
            bool,
            *const num_complex::Complex<T>,
            isize,
            isize,
            *const num_complex::Complex<T>,
            isize,
            isize,
            num_complex::Complex<T>,
            num_complex::Complex<T>,
            bool,
            bool,
            bool,
            &dyn $crate::gemm::Fork,
            &[$crate::gemm::DomainSlot],
            &[*mut u8],
            &(dyn Fn(usize) -> *mut u8 + Sync),
        );

        fn init_gemm_cplx_fn() -> GemmCplxTy {
            $crate::__select_gemm_cplx_fn!(gemm_basic, gemm_basic_cplx, $sme_gate)
        }

        fn init_gemm_cplx_with_stack_fn() -> GemmCplxWithStackTy {
            $crate::__select_gemm_cplx_fn!(
                gemm_basic_with_stack,
                gemm_basic_cplx_with_stack,
                $sme_gate
            )
        }

        fn init_gemm_cplx_team_fn() -> GemmCplxTeamTy {
            $crate::__select_gemm_cplx_fn!(gemm_basic_team, gemm_basic_cplx_team, $sme_gate)
        }

        static GEMM_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        #[inline(never)]
        fn init_gemm_ptr() -> GemmCplxTy {
            let gemm_fn = init_gemm_cplx_fn();
            GEMM_PTR.store(gemm_fn as *mut (), ::core::sync::atomic::Ordering::Relaxed);
            gemm_fn
        }

        #[inline(always)]
        pub fn get_gemm_fn() -> GemmCplxTy {
            let mut gemm_fn = GEMM_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_ptr() as *mut ();
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        static GEMM_WITH_STACK_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        /// `get_gemm_fn`, for the entries that take a caller's stack: the same kernel.
        #[inline(always)]
        pub fn get_gemm_with_stack_fn() -> GemmCplxWithStackTy {
            let mut gemm_fn = GEMM_WITH_STACK_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_cplx_with_stack_fn() as *mut ();
                GEMM_WITH_STACK_PTR.store(gemm_fn, ::core::sync::atomic::Ordering::Relaxed);
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        static GEMM_TEAM_PTR: ::core::sync::atomic::AtomicPtr<()> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        /// `get_gemm_fn`, for the team-driven entry with caller-supplied packing memory.
        #[inline(always)]
        pub fn get_gemm_team_fn() -> GemmCplxTeamTy {
            let mut gemm_fn = GEMM_TEAM_PTR.load(::core::sync::atomic::Ordering::Relaxed);
            if gemm_fn.is_null() {
                gemm_fn = init_gemm_cplx_team_fn() as *mut ();
                GEMM_TEAM_PTR.store(gemm_fn, ::core::sync::atomic::Ordering::Relaxed);
            }
            unsafe { ::core::mem::transmute(gemm_fn) }
        }

        /// Shape-dependent caller storage query for [`get_gemm_team_fn`]: the largest per-domain
        /// and per-member requirements across all kernels compiled for this target.
        pub fn gemm_team_scratch(
            m: usize,
            n: usize,
            k: usize,
            max_domain_width: usize,
        ) -> $crate::gemm::TeamScratch {
            #[allow(unused_mut)]
            let mut req = scalar_cplx::gemm_team_scratch(m, n, k, max_domain_width);
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neonfcma::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma_cplx::gemm_team_scratch(m, n, k, max_domain_width));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f_cplx::gemm_team_scratch(m, n, k, max_domain_width));
            }
            req
        }

        /// A bound on [`gemm_team_scratch`] that is monotone in `m`, `n`, `k` and
        /// `max_domain_width`: the largest monotone bound of the kernels compiled for this target.
        pub fn gemm_team_scratch_bound(
            m: usize,
            n: usize,
            k: usize,
            max_domain_width: usize,
        ) -> $crate::gemm::TeamScratch {
            #[allow(unused_mut)]
            let mut req = scalar_cplx::gemm_team_scratch_bound(m, n, k, max_domain_width);
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neonfcma::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma_cplx::gemm_team_scratch_bound(m, n, k, max_domain_width));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f_cplx::gemm_team_scratch_bound(
                    m,
                    n,
                    k,
                    max_domain_width,
                ));
            }
            req
        }

        /// An upper bound on the stack `get_gemm_fn()` takes for an `m x n x k` product with
        /// `Parallelism::None` and a caller's stack, whichever kernel it dispatches to and
        /// whatever the strides: the largest bound of the kernels compiled for this target.
        pub fn gemm_scratch(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
            #[allow(unused_mut)]
            let mut req = scalar_cplx::gemm_scratch(m, n, k);
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neonfcma::gemm_scratch(m, n, k));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_scratch(m, n, k));
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma_cplx::gemm_scratch(m, n, k));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f_cplx::gemm_scratch(m, n, k));
            }
            req
        }

        /// A bound on [`gemm_scratch`] that is monotone in `m`, `n` and `k`: the largest
        /// monotone bound of the kernels compiled for this target.
        pub fn gemm_scratch_bound(m: usize, n: usize, k: usize) -> $crate::dyn_stack::StackReq {
            #[allow(unused_mut)]
            let mut req = scalar_cplx::gemm_scratch_bound(m, n, k);
            #[cfg(target_arch = "aarch64")]
            {
                req = req.or(neonfcma::gemm_scratch_bound(m, n, k));
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                feature = "apple-sme"
            ))]
            {
                req = req.or(sme::gemm_scratch_bound(m, n, k));
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                req = req.or(fma_cplx::gemm_scratch_bound(m, n, k));
            }
            #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
            {
                req = req.or(avx512f_cplx::gemm_scratch_bound(m, n, k));
            }
            req
        }

        $crate::__inject_mod_cplx!(scalar, $ty, 1, Scalar);

        #[cfg(target_arch = "aarch64")]
        $crate::__inject_mod!(neonfcma, $cplx_ty, 1 * $multiplier, Scalar, false);
        // A `Z` register holds `4 * $multiplier` complex elements (64 bytes).
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        $crate::__inject_mod!(sme, $cplx_ty, 4 * $multiplier, Scalar, true);
        $crate::__inject_sme_gate!($cplx_ty, neonfcma, $sme_thresholds);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        $crate::__inject_mod_cplx!(fma, $ty, 2 * $multiplier, V3);
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        $crate::__inject_mod_cplx!(avx512f, $ty, 4 * $multiplier, V4);
    };
}

#[cfg(all(test, feature = "std"))]
mod pack_buffer_tests {
    use super::*;

    #[test]
    fn pack_buffer_retains_above_l2_up_to_cap_and_drops_oversized() {
        std::thread::spawn(|| {
            let l2 = CACHE_INFO[1].cache_bytes;
            let cap = pack_buf_retention_cap();
            assert!(
                cap >= l2 && cap >= PACK_BUF_RETENTION_CAP_FLOOR,
                "cap={cap} must be at least L2 ({l2}) and floor ({PACK_BUF_RETENTION_CAP_FLOOR})"
            );

            // 1. Small buffer (below L2) is retained.
            let small_req = StackReq::new_aligned::<u8>(l2 / 4, CACHELINE_ALIGN);
            let small_ptr = {
                let buf = PackBuffer::take(small_req);
                buf.as_ptr() as usize
            };
            {
                let buf = PackBuffer::take(small_req);
                assert_eq!(buf.as_ptr() as usize, small_ptr, "small buffer was reused");
            }

            // 2. Large buffer above L2 and within the ceiling replaces the smaller buffer and is reused.
            let large_size = (l2 + 1024 * 1024).min(cap - CACHELINE_ALIGN);
            assert!(large_size > l2 && large_size <= cap);
            let large_req = StackReq::new_aligned::<u8>(large_size, CACHELINE_ALIGN);
            let large_ptr = {
                let buf = PackBuffer::take(large_req);
                buf.as_ptr() as usize
            };
            {
                let buf = PackBuffer::take(large_req);
                assert_eq!(
                    buf.as_ptr() as usize,
                    large_ptr,
                    "above-L2 buffer within cap must be reused on the next call"
                );
            }
            {
                let buf = PackBuffer::take(small_req);
                assert_eq!(
                    buf.as_ptr() as usize,
                    large_ptr,
                    "smaller request must reuse the larger retained buffer"
                );
            }

            // 3. Oversized buffer (> cap) is freed on drop and must not evict the retained buffer.
            let oversized_req =
                StackReq::new_aligned::<u8>(cap + 2 * CACHELINE_ALIGN, CACHELINE_ALIGN);
            let oversized_ptr = {
                let buf = PackBuffer::take(oversized_req);
                assert!(buf.len() > cap);
                buf.as_ptr() as usize
            };
            assert_ne!(oversized_ptr, large_ptr);
            {
                let buf = PackBuffer::take(large_req);
                assert_eq!(
                    buf.as_ptr() as usize,
                    large_ptr,
                    "oversized request must not be retained or evict the cached <=cap buffer"
                );
                assert!(buf.len() <= cap);
            }
        })
        .join()
        .unwrap();
    }
}

#[cfg(test)]
mod team_scratch_bound_generic_tests {
    use super::*;
    use crate::cache::kernel_kc_cap;

    fn req_holds(big: StackReq, small: StackReq) -> bool {
        big.align_bytes() != 0
            && big.size_bytes() >= small.size_bytes()
            && big.align_bytes() >= small.align_bytes()
    }

    fn team_holds(big: TeamScratch, small: TeamScratch) -> bool {
        req_holds(big.per_domain, small.per_domain) && req_holds(big.per_member, small.per_member)
    }

    fn check_kernel<T, const MR: usize, const NR: usize>() {
        let kc_cap = kernel_kc_cap(MR, NR, core::mem::size_of::<T>());
        let dims = [
            0usize,
            1,
            MR.saturating_sub(1),
            MR,
            MR + 1,
            NR.saturating_sub(1),
            NR,
            NR + 1,
            63,
            64,
            65,
            (8 * MR).saturating_sub(1),
            8 * MR,
            8 * MR + 1,
            (128 * NR).saturating_sub(1),
            128 * NR,
            128 * NR + 1,
            400,
            1000,
            4000,
        ];
        let depths = [
            0usize,
            1,
            2,
            64,
            511,
            512,
            513,
            kc_cap.saturating_sub(1),
            kc_cap,
            kc_cap + 1,
            2 * kc_cap - 1,
            2 * kc_cap,
            2 * kc_cap + 1,
        ];
        for &w in &[0usize, 1, 2, 4, 8] {
            let cap = gemm_team_scratch_bound_generic::<T, MR, NR>(
                kc_cap,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                w,
            );
            assert!(cap.per_domain.align_bytes() != 0);
            assert!(cap.per_member.align_bytes() != 0);
            for &m in &dims {
                for &n in &dims {
                    for &k in &depths {
                        let exact = gemm_team_scratch_generic::<T, MR, NR>(m, n, k, w);
                        let bound =
                            gemm_team_scratch_bound_generic::<T, MR, NR>(kc_cap, m, n, k, w);
                        assert!(
                            team_holds(bound, exact),
                            "MR={MR} NR={NR} w={w} ({m},{n},{k}): bound {bound:?} < exact {exact:?}"
                        );
                        assert!(
                            team_holds(cap, bound),
                            "MR={MR} NR={NR} w={w} ({m},{n},{k}): bound {bound:?} > cap {cap:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn generic_bound_covers_all_target_register_blockings() {
        // Scalar, x86 FMA, x86 AVX-512, aarch64 NEON, wasm simd128, Apple SME and AMX.
        check_kernel::<f64, 2, 4>();
        check_kernel::<f64, 8, 6>();
        check_kernel::<f64, 32, 6>();
        check_kernel::<f64, 8, 4>();
        check_kernel::<f64, 6, 4>();
        check_kernel::<f64, 16, 16>(); // SME and AMX

        check_kernel::<f32, 2, 4>();
        check_kernel::<f32, 16, 6>();
        check_kernel::<f32, 64, 6>();
        check_kernel::<f32, 16, 4>();
        check_kernel::<f32, 12, 4>();
        check_kernel::<f32, 16, 64>(); // SME
        check_kernel::<f32, 16, 32>(); // AMX

        // Complex: scalar, FMA, AVX-512, NEON/FCMA, SME.
        check_kernel::<c64, 2, 4>();
        check_kernel::<c64, 4, 6>();
        check_kernel::<c64, 16, 6>();
        check_kernel::<c64, 3, 4>();
        check_kernel::<c64, 8, 16>();

        check_kernel::<c32, 2, 4>();
        check_kernel::<c32, 8, 6>();
        check_kernel::<c32, 32, 6>();
        check_kernel::<c32, 6, 4>();
        check_kernel::<c32, 16, 32>();
    }

    /// The packed-LHS elements `gemm_team` asks for on the given L2 cache: `block_params` and
    /// `kernel_params` with the wrapping arithmetic of a release build. `None` where the blocking
    /// itself would divide by zero.
    fn release_packed_lhs<const MR: usize, const NR: usize>(
        l2_bytes: usize,
        l2_assoc: usize,
        sizeof: usize,
        kc: usize,
        m: usize,
        small_branch: bool,
    ) -> Option<usize> {
        let mc = if small_branch {
            (l2_bytes / sizeof / kc) / MR * MR
        } else {
            let rhs_ways = (NR * kc * sizeof).msrv_div_ceil(l2_bytes / l2_assoc);
            let lhs_ways = l2_assoc.wrapping_sub(1).wrapping_sub(rhs_ways).max(1);
            let auto_mc = lhs_ways.wrapping_mul(l2_bytes) / (l2_assoc * sizeof * kc) / MR * MR;
            if auto_mc == 0 {
                return None;
            }
            let m_iter = m.msrv_div_ceil(auto_mc);
            (m.msrv_div_ceil(m_iter * MR) * MR).min(8 * MR)
        };
        Some(kc * MR * m.min(mc).msrv_div_ceil(MR))
    }

    fn check_l2_geometry<const MR: usize, const NR: usize>(sizeof: usize) {
        for l2_bytes in [32 * 1024, 64 * 1024, 256 * 1024, 2 * 1024 * 1024] {
            for l2_assoc in [2, 4, 8, 16] {
                for m in [1, MR, 63, 64, 65, 8 * MR, 256, 1000] {
                    let mut prev = 0;
                    for kc in [1, 64, 256, 511, 512, 1024, 4096] {
                        let bound =
                            team_packed_lhs_bound::<MR, NR>(l2_bytes, l2_assoc, sizeof, kc, m);
                        assert!(
                            bound >= prev,
                            "fell in kc at {l2_bytes} {l2_assoc} {m} {kc}"
                        );
                        prev = bound;
                        for small in [true, false] {
                            if small && m > 64 {
                                continue;
                            }
                            if let Some(exact) = release_packed_lhs::<MR, NR>(
                                l2_bytes, l2_assoc, sizeof, kc, m, small,
                            ) {
                                assert!(
                                    bound >= exact,
                                    "MR={MR} NR={NR} L2={l2_bytes}/{l2_assoc} kc={kc} m={m} \
                                     small={small}: {bound} < {exact}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_lhs_bound_covers_underflowing_l2_geometries() {
        // c64 FMA on a 32 KiB 2-way L2 at kc = 512: the RHS micropanel takes three ways,
        // the blocking's subtraction wraps and `mc` is `8 * MR = 32` rows.
        let exact = release_packed_lhs::<4, 6>(32 * 1024, 2, 16, 512, 256, false);
        assert_eq!(exact, Some(512 * 32));
        assert!(team_packed_lhs_bound::<4, 6>(32 * 1024, 2, 16, 512, 256) >= 512 * 32);

        check_l2_geometry::<4, 6>(16);
        check_l2_geometry::<2, 4>(16);
        check_l2_geometry::<8, 6>(8);
        check_l2_geometry::<16, 6>(4);
        check_l2_geometry::<8, 16>(16);
    }
}
